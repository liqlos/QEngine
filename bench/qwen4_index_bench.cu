#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_profiler_api.h>
#include "common/env.h"
#include "common/idle_probe.cuh"
#include "common/qe_log.h"
#define QE_FLASH_DEV_TU
#include "models/qfn/engine.h"
#include "models/qfn/kernels.cuh"

[[noreturn]] void qe_fatal_cuda(int code, const char* file, int line) {
    std::fprintf(stderr, "%s:%d CUDA error %d\n", file, line, code);
    std::abort();
}
[[noreturn]] void qe_fatal_check() { std::abort(); }
void qe_wd_register(void (*)(const QeWdDev&)) {}

using namespace flash;
static_assert(IDX_R == 4 && IDX_TOPB == 512);

template<class T> T* allocate(size_t n) {
    T* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
    return p;
}

uint32_t mix_bits(uint32_t x) {
    x ^= x >> 16; x *= 0x85ebca6bu; x ^= x >> 13;
    x *= 0xc2b2ae35u; return x ^ (x >> 16);
}

uint32_t key_bits(size_t i, int pattern) {
    const uint32_t x = mix_bits(uint32_t(i) ^ uint32_t(i >> 32));
    constexpr uint32_t special[] = {
        0u, 0x80000000u, 0x7f800000u, 0xff800000u,
        0x7fc00001u, 0x7f800001u, 0xffc00001u, 0xff800001u,
        0x00000001u, 0x80000001u, 0x3f800000u, 0xbf800000u
    };
    switch (pattern) {
        case 0: return 0x3f000000u | (x & 0x007fffffu) | (x & 0x80000000u);
        case 1: return 0x3f800000u;
        case 2: return special[x % (sizeof(special) / sizeof(special[0]))];
        case 3: return x;
        default: return 0x3f800000u | (x & 0x0001ffffu);
    }
}

struct Probe {
    float *scores = nullptr, *scratch = nullptr;
    int *ids = nullptr, *counts = nullptr, *pos = nullptr;
    Xchg xc{};
    Plan plan{};
    static constexpr int MaxSeg = 131072 / IDX_SEG;
    unsigned *local = allocate<unsigned>(2 * kIdxSampleCap), *arrived = allocate<unsigned>(2);
    unsigned *cand = allocate<unsigned>(2 * MaxSeg * IDX_TOPB), *num = allocate<unsigned>(2 * MaxSeg);
    unsigned *done = allocate<unsigned>(2);
    int grid_cap = 0;
    explicit Probe(size_t n) {
        CUDA_CHECK(cudaMemset(arrived, 0, 2 * sizeof(unsigned)));
        CUDA_CHECK(cudaMemset(num, 0, 2 * MaxSeg * sizeof(unsigned)));
        CUDA_CHECK(cudaMemset(done, 0, 2 * sizeof(unsigned)));
        int blocks, sms;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, k_idx_select_seg, 512, 0));
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
        grid_cap = blocks * sms;
        CUDA_CHECK(cudaFuncSetAttribute(k_idx_local_seg1, cudaFuncAttributeMaxDynamicSharedMemorySize, 44 * IDX_TOPB * 4));
        scores = allocate<float>(n);
        scratch = allocate<float>(n);
        ids = allocate<int>(n);
        counts = allocate<int>(320);
        pos = allocate<int>(1);
        xc.seq = allocate<unsigned>(1);
        xc.done = allocate<unsigned>(1);
        plan.ngpu = 1; plan.rank = 0; plan.period = plan.own = 512; plan.own0 = 0;
        CUDA_CHECK(cudaFuncSetAttribute(k_idx_sel1s, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152 * 2));
    }
    ~Probe() {
        cudaFree(local); cudaFree(arrived); cudaFree(cand); cudaFree(num); cudaFree(done);
        cudaFree(xc.done); cudaFree(xc.seq); cudaFree(pos); cudaFree(counts);
        cudaFree(ids); cudaFree(scratch); cudaFree(scores);
    }
    void reset(int position) {
        const unsigned seq = 13, done = 0;
        CUDA_CHECK(cudaMemcpy(pos, &position, sizeof(position), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(xc.seq, &seq, sizeof(seq), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(xc.done, &done, sizeof(done), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(counts, 0x7f, 320 * sizeof(int)));
    }
    void launch(int arm, int rows, int stride) {
        if (arm == 0)
            k_idx_sel1s<<<rows, 1024, 49152 * 2>>>(scores, pos, plan, stride, xc, ids, counts, 49152);
        else if (arm == 3) {
            auto* pairs = reinterpret_cast<uint2*>(local);
            k_idx_admit_q35<<<(stride + 2047) / 2048, 512>>>(scores, pos, pairs, arrived);
            k_idx_sample_q35<true><<<1, 1024>>>(scores, stride, pos, xc, ids, counts, pairs, arrived);
        } else if (arm == 4) {
            const int seg = (stride + IDX_SEG - 1) / IDX_SEG;
            if (rows > 2 || seg * rows > grid_cap) std::abort();
            const int smem = seg > 44 ? IDX_SMALL : std::max(IDX_SMALL, seg * IDX_TOPB);
            k_idx_local_seg1<<<dim3(seg, rows), 512, smem * 4>>>(scores, pos, plan, stride, seg, cand, arrived, local, nullptr, seg > 44);
            k_idx_select_seg<<<dim3(seg, rows), 512>>>(scores, local, pos, plan, stride, seg, xc, ids, counts, num, done);
        } else
            k_idx_sample_q35<false><<<rows, 1024>>>(arm == 2 ? scratch : scores, stride, pos, xc,
                                             arm == 2 ? nullptr : ids, counts);
        CUDA_CHECK(cudaGetLastError());
    }
    bool counters(int rows, std::vector<int>& c) {
        unsigned ctr[2];
        CUDA_CHECK(cudaMemcpy(ctr, arrived, sizeof(ctr), cudaMemcpyDeviceToHost));
        if (ctr[0] || ctr[1]) {
            fprintf(stderr, "arrival counters %u %u\n", ctr[0], ctr[1]);
            return false;
        }
        unsigned seq, done;
        CUDA_CHECK(cudaMemcpy(&seq, xc.seq, sizeof(seq), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&done, xc.done, sizeof(done), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(c.data(), counts, rows * sizeof(int), cudaMemcpyDeviceToHost));
        if (seq != 14 || done != 0) {
            std::fprintf(stderr, "bad exchange counters seq=%u done=%u\n", seq, done);
            return false;
        }
        return true;
    }
    bool check(int rows, int stride, int position, int pattern) {
        const size_t n = size_t(rows) * stride;
        std::vector<uint32_t> input(n);
        for (size_t i = 0; i < n; ++i) input[i] = key_bits(i, pattern);
        CUDA_CHECK(cudaMemcpy(scores, input.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice));
        std::vector<int> refc(320), gotc(320), ref, got;
        reset(position);
        launch(0, rows, stride);
        if (!counters(rows, refc)) return false;
        int width = 0;
        for (int r = 0; r < rows; ++r) {
            const int visible = (position + r + 1) / IDX_R;
            const bool valid = visible <= IDX_TOPB ? refc[r] == -1 : refc[r] >= IDX_TOPB && refc[r] <= visible;
            if (!valid || refc[r] > stride) {
                std::fprintf(stderr, "invalid stock count row=%d count=%d\n", r, refc[r]); return false;
            }
            width = std::max(width, refc[r]);
        }
        ref.resize(size_t(rows) * width);
        got.resize(size_t(rows) * width);
        const size_t pitch = size_t(stride) * sizeof(int), compact = size_t(width) * sizeof(int);
        if (width) CUDA_CHECK(cudaMemcpy2D(ref.data(), compact, ids, pitch, compact, rows, cudaMemcpyDeviceToHost));
        for (int arm = 1; arm <= (rows <= 2 ? 4 : 2); ++arm) {
            if (arm == 3 && rows != 1) continue;
            if (arm == 2) CUDA_CHECK(cudaMemcpy(scratch, scores, n * sizeof(float), cudaMemcpyDeviceToDevice));
            reset(position);
            launch(arm, rows, stride);
            if (!counters(rows, gotc)) return false;
            for (int r = 0; r < rows; ++r) {
                if (refc[r] != gotc[r]) {
                    std::fprintf(stderr, "count mismatch arm=%d row=%d stock=%d got=%d\n", arm, r, refc[r], gotc[r]);
                    return false;
                }
            }
            if (width) CUDA_CHECK(cudaMemcpy2D(got.data(), compact, arm == 2 ? (void*)scratch : (void*)ids,
                                                pitch, compact, rows, cudaMemcpyDeviceToHost));
            for (int r = 0; r < rows; ++r) for (int j = 0; j < refc[r]; ++j) {
                const size_t i = size_t(r) * width + j;
                if (ref[i] != got[i]) {
                    std::fprintf(stderr, "ID mismatch arm=%d rows=%d stride=%d pos=%d pattern=%d row=%d j=%d stock=%d got=%d\n",
                                 arm, rows, stride, position, pattern, r, j, ref[i], got[i]);
                    return false;
                }
            }
        }
        return true;
    }
    void timing(int stride, int position, int rows, const char* profile = nullptr) {
        const int repeats = rows == 1 ? 256 : 12;
        const size_t n = size_t(rows) * stride;
        std::vector<uint32_t> input(n);
        for (size_t i = 0; i < n; ++i) input[i] = key_bits(i, 0);
        CUDA_CHECK(cudaMemcpy(scores, input.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice));
        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start)); CUDA_CHECK(cudaEventCreate(&stop));
        for (int arm : {0, 1, 3, 4}) {
            if (rows > 1 && arm > 1) continue;
            const char* name = arm == 0 ? "stock" : arm == 1 ? "sample" : arm == 3 ? "grid" : "segmented";
            if (profile && std::strcmp(name, profile)) continue;
            reset(position);
            launch(arm, rows, stride);
            CUDA_CHECK(cudaDeviceSynchronize());
            if (profile) {
                CUDA_CHECK(cudaProfilerStart());
                launch(arm, rows, stride);
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaProfilerStop());
                break;
            }
            CUDA_CHECK(cudaEventRecord(start));
            for (int j = 0; j < repeats; ++j) launch(arm, rows, stride);
            CUDA_CHECK(cudaEventRecord(stop)); CUDA_CHECK(cudaEventSynchronize(stop));
            float ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
            std::printf("timing pos=%d stride=%d rows=%d %s %.3f us/launch\n",
                        position, stride, rows, name, ms * 1000 / repeats);
        }
        CUDA_CHECK(cudaEventDestroy(start)); CUDA_CHECK(cudaEventDestroy(stop));
    }
};

int main(int argc, char** argv) {
    Probe p(size_t(320) * 131072);
    if (argc == 3 && !std::strcmp(argv[1], "--profile")) {
        const char* arm = argv[2];
        if (!std::strcmp(arm, "segmented") || !std::strcmp(arm, "grid")) p.timing(118784, 410000, 1, arm);
        else if (!std::strcmp(arm, "stock") || !std::strcmp(arm, "sample")) p.timing(118784, 410000, 320, arm);
        else return 2;
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--sanity")) {
        return p.check(1, 131072, 410477, 0) && p.check(1, 131072, 410477, 1) &&
               p.check(1, 131072, 2043, 4) && p.check(2, 32768, 131070, 3) &&
               p.check(33, 55296, 144999, 2) ? 0 : 1;
    }
    if (argc != 1) return 2;
    constexpr int strides[] = {32768, 32769, 49151, 49152, 49153, 131071, 131072};
    // The arrival counters live across calls, including overflow, no selection and native segments.
    for (int pattern : {0, 1, 2, 3, 4})
        if (!p.check(1, 131072, 410477, pattern) || !p.check(1, 131072, 2043, pattern) ||
            !p.check(1, 131072, 144999, pattern) || !p.check(2, 32768, 131070, pattern)) return 1;
    for (int rows : {1, 33, 320}) {
        for (int stride : strides) for (int pattern = 0; pattern < 5; ++pattern) {
            const int position = stride * IDX_R - rows;
            if (!p.check(rows, stride, position, pattern)) return 1;
        }
        for (int position : {2043, 2044, 2047, 2048, 2049, 2051, 2052})
            for (int pattern = 0; pattern < 5; ++pattern)
                if (!p.check(rows, 4096, position, pattern)) return 1;
    }
    std::puts("selector correctness passed");
    for (int rows : {1, 320}) {
        p.timing(55296, 145000, rows);
        p.timing(118784, 410000, rows);
    }
    return 0;
}
