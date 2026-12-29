#include <algorithm>
#include <cmath>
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
    fprintf(stderr, "%s:%d CUDA error %d\n", file, line, code);
    std::abort();
}
[[noreturn]] void qe_fatal_check() { std::abort(); }
void qe_wd_register(void (*)(const QeWdDev&)) {}

using namespace flash;
static_assert(NQ == 16 && NKV == 2 && HD == 256 && IDX_R == 4);
constexpr int Splits = 8, Words = NQ * (HD + 2), MaxSel = IDX_TOPB;
constexpr int Capacity = 410484 + 8192;

template<class T> T* alloc(size_t n) {
    T* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
    CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}

__device__ unsigned mix(unsigned x) {
    x ^= x >> 16; x *= 0x85ebca6bu; x ^= x >> 13; x *= 0xc2b2ae35u; return x ^ (x >> 16);
}

__global__ void fill(float* q, uint8_t* k, uint8_t* v, float* ks, float* vs) {
    const size_t step = (size_t)blockDim.x * gridDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < (size_t)Capacity * NKV * HD; i += step) {
        unsigned a = mix((unsigned)i + 337u), b = mix((unsigned)i + 1234567u);
        k[i] = (a & 128u) | ((a >> 8) % 127u);
        v[i] = ((b >> 16) & 128u) | ((b ^ (b >> 13)) % 127u);
        if (i < (NQ + 4) * HD) q[i] = (float(int(a & 16383u) - 8192)) * 0.000244140625f;
        if (i < (size_t)Capacity * NKV) {
            ks[i] = float((a & 255u) + 1) * 0.000071f;
            vs[i] = float(((b >> 8) & 255u) + 1) * 0.000066f;
        }
    }
}

struct Shape { int pos, selected; };
struct Probe {
    float* q = alloc<float>((NQ + 4) * HD);
    uint8_t* k = alloc<uint8_t>((size_t)Capacity * NKV * HD);
    uint8_t* v = alloc<uint8_t>((size_t)Capacity * NKV * HD);
    float* ks = alloc<float>((size_t)Capacity * NKV);
    float* vs = alloc<float>((size_t)Capacity * NKV);
    int* pos = alloc<int>(1);
    int* count = alloc<int>(1);
    int* sel = alloc<int>(MaxSel);
    bf16* out[2] = {alloc<bf16>(NQ * HD), alloc<bf16>(NQ * HD)};
    float* stock = alloc<float>((size_t)Splits * Words);
    float* groups = alloc<float>((size_t)Splits * 4 * Words);
    AttnDst a{}, b{};
    Xchg qx[2]{}, cx[2]{};
    Plan plan{};
    cudaStream_t stream{};

    Probe() {
        plan.ngpu = 1; plan.q1 = NQ; plan.period = plan.own = 512;
        for (int z = 0; z < Splits; ++z) {
            a.o[z] = stock + (size_t)z * Words;
            b.o[z] = groups + (size_t)z * 4 * Words;
        }
        for (int i = 0; i < 2; ++i) {
            qx[i].seq = alloc<unsigned>(1); qx[i].done = alloc<unsigned>(1);
            cx[i].seq = alloc<unsigned>(1); cx[i].done = alloc<unsigned>(1);
        }
        CUDA_CHECK(cudaStreamCreate(&stream));
        CUDA_CHECK(cudaFuncSetAttribute(k_qsa_dec<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)QD_SMEM));
        fill<<<4096, 256, 0, stream>>>(q, k, v, ks, vs);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void shape(Shape s) {
        std::vector<int> ids(MaxSel);
        if (s.selected >= 0) {
            int blocks = (s.pos + 1) / IDX_R;
            if (s.selected < 2 || blocks < s.selected) std::abort();
            for (int i = 0; i < s.selected; ++i)
                ids[i] = (int)((long long)i * (blocks - 1) / (s.selected - 1));
            CUDA_CHECK(cudaMemcpy(sel, ids.data(), s.selected * sizeof(int), cudaMemcpyHostToDevice));
        }
        CUDA_CHECK(cudaMemcpy(pos, &s.pos, sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(count, &s.selected, sizeof(int), cudaMemcpyHostToDevice));
    }

    void run(int arm, const int* rp = nullptr, const int* rb = nullptr, bool batched = false) {
        if (!arm) {
            k_qsa_dec<false><<<dim3(NKV, 1, Splits), 128, QD_SMEM, stream>>>(
                q, k, v, ks, vs, pos, a, plan, qx[0], sel, count, MaxSel, rp, rb);
            if (batched) {
                k_attn_merge<<<dim3(NQ, 1), HD, 0, stream>>>(a, Splits);
                k_qsa_comb2<<<dim3(NQ, 1), HD, 0, stream>>>(
                    a.o[0], 1, q, NQ * HD, out[0], NQ * HD, cx[0], plan, 0, false);
            } else {
                k_attn_mcomb1<<<dim3(NQ, 1), HD, 0, stream>>>(a, Splits, 1, q, NQ * HD, out[0],
                                                             NQ * HD, cx[0], plan, 0, false);
            }
        } else {
            sm86_qd_tiles<5><<<dim3(NKV, 4, Splits), 160, 0, stream>>>(
                q, k, v, ks, vs, pos, b, qx[1], sel, count, rp, rb);
            sm86_qd_end<2><<<dim3(NQ, 4), 256, 0, stream>>>(b, q, out[1], cx[1]);
        }
    }

    bool check(Shape s) {
        CUDA_CHECK(cudaMemset(stock, 0xaa, (size_t)Splits * Words * sizeof(float)));
        CUDA_CHECK(cudaMemset(groups, 0xbb, (size_t)Splits * 4 * Words * sizeof(float)));
        CUDA_CHECK(cudaMemset(out[0], 0xaa, NQ * HD * sizeof(bf16)));
        CUDA_CHECK(cudaMemset(out[1], 0xbb, NQ * HD * sizeof(bf16)));
        run(0); run(1);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<bf16> x(NQ * HD), y(NQ * HD);
        std::vector<float> amax(Splits * Words), bmax(Splits * 4 * Words);
        CUDA_CHECK(cudaMemcpy(x.data(), out[0], x.size() * sizeof(bf16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(y.data(), out[1], y.size() * sizeof(bf16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(amax.data(), stock, amax.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(bmax.data(), groups, bmax.size() * sizeof(float), cudaMemcpyDeviceToHost));
        size_t bad = 0, badmax = 0;
        for (int i = 0; i < NQ * HD; ++i)
            bad += std::memcmp(&x[i], &y[i], sizeof(bf16)) != 0;
        // The candidate stores four warp partials per split in a different layout.
        // Their maximum must match the stock split maximum bit for bit.
        for (int z = 0; z < Splits; ++z) for (int h = 0; h < NQ; ++h) {
            const float expected = amax[(size_t)z * Words + h * (HD + 2) + HD];
            float got = -INFINITY;
            for (int g = 0; g < 4; ++g) {
                size_t idx = (size_t)z * 4 * Words + 4 * NQ * HD + 2 * (h * 4 + g);
                got = fmaxf(got, bmax[idx]);
            }
            badmax += std::memcmp(&expected, &got, sizeof(float)) != 0;
        }
        unsigned seq[4], done[4];
        for (int i = 0; i < 2; ++i) {
            CUDA_CHECK(cudaMemcpy(seq + 2*i, qx[i].seq, sizeof(unsigned), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(seq + 2*i+1, cx[i].seq, sizeof(unsigned), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(done + 2*i, qx[i].done, sizeof(unsigned), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(done + 2*i+1, cx[i].done, sizeof(unsigned), cudaMemcpyDeviceToHost));
        }
        bool counters = seq[0] == seq[2] && seq[1] == seq[3] && !done[0] && !done[1] && !done[2] && !done[3];
        printf("CHECK pos=%d selected=%d bf16_diff=%zu split_max_diff=%zu counters=%s\n",
               s.pos, s.selected, bad, badmax, counters ? "ok" : "bad");
        return !bad && !badmax && counters;
    }

    bool replay_regions() {
        // Capture once per arm. Only the values at rp/rb change between replays.
        shape({32770, 512});
        int* rp = alloc<int>(1);
        int* rb = alloc<int>(1);
        cudaGraph_t graph[2];
        cudaGraphExec_t exec[2];
        for (int arm = 0; arm < 2; ++arm) {
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            run(arm, rp, rb, true);
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph[arm]));
            CUDA_CHECK(cudaGraphInstantiate(&exec[arm], graph[arm], 0));
        }
        std::vector<bf16> ref(NQ * HD), got(NQ * HD), first(NQ * HD);
        struct Region { int pos, base; };
        const Region cases[] = {{32770, 4096}, {32770, 8192}, {32771, 4096}, {32770, 4096}};
        bool ok = true;
        for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
            const Region c = cases[i];
            CUDA_CHECK(cudaMemcpyAsync(rp, &c.pos, sizeof(int), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(rb, &c.base, sizeof(int), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaGraphLaunch(exec[0], stream));
            CUDA_CHECK(cudaGraphLaunch(exec[1], stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaMemcpy(ref.data(), out[0], ref.size() * sizeof(bf16), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got.data(), out[1], got.size() * sizeof(bf16), cudaMemcpyDeviceToHost));
            size_t bad = 0;
            for (size_t j = 0; j < ref.size(); ++j) bad += std::memcmp(&ref[j], &got[j], sizeof(bf16)) != 0;
            if (i == 0) first = ref;
            bool changed = std::memcmp(first.data(), ref.data(), ref.size() * sizeof(bf16)) != 0;
            // A different region must affect the result; returning to the first must reproduce it.
            bool region_ok = i == 1 ? changed : (i == 3 ? !changed : true);
            printf("REPLAY pos=%d base=%d bf16_diff=%zu region_ok=%s\n",
                   c.pos, c.base, bad, region_ok ? "yes" : "no");
            ok = ok && !bad && region_ok;
        }
        for (int arm = 0; arm < 2; ++arm) {
            CUDA_CHECK(cudaGraphExecDestroy(exec[arm])); CUDA_CHECK(cudaGraphDestroy(graph[arm]));
        }
        CUDA_CHECK(cudaFree(rp)); CUDA_CHECK(cudaFree(rb));
        return ok;
    }

    void time(Shape s) {
        constexpr int Reps = 32, Rounds = 6;
        cudaGraph_t graph[2];
        cudaGraphExec_t exec[2];
        for (int arm = 0; arm < 2; ++arm) {
            for (int i = 0; i < 3; ++i) run(arm);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            for (int i = 0; i < Reps; ++i) run(arm);
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph[arm]));
            CUDA_CHECK(cudaGraphInstantiate(&exec[arm], graph[arm], 0));
        }
        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start)); CUDA_CHECK(cudaEventCreate(&stop));
        std::vector<float> times[2];
        for (int r = 0; r < Rounds; ++r) for (int arm : {0, 1, 1, 0}) {
            CUDA_CHECK(cudaEventRecord(start, stream));
            CUDA_CHECK(cudaGraphLaunch(exec[arm], stream));
            CUDA_CHECK(cudaEventRecord(stop, stream));
            CUDA_CHECK(cudaEventSynchronize(stop));
            float ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
            times[arm].push_back(ms * 1000.f / Reps);
        }
        for (auto& t : times) std::sort(t.begin(), t.end());
        float a = times[0][times[0].size()/2], b = times[1][times[1].size()/2];
        printf("TIME pos=%d selected=%d stock_us=%.3f cohort_us=%.3f speedup=%.3f\n", s.pos, s.selected, a, b, a/b);
        for (int i = 0; i < 2; ++i) {
            CUDA_CHECK(cudaGraphExecDestroy(exec[i])); CUDA_CHECK(cudaGraphDestroy(graph[i]));
        }
        CUDA_CHECK(cudaEventDestroy(start)); CUDA_CHECK(cudaEventDestroy(stop));
    }
};

int main(int argc, char** argv) {
    cudaDeviceProp prop{};
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev)); CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    if (prop.major != 8 || prop.minor != 6) {
        fprintf(stderr, "This probe requires SM86.\n"); return 2;
    }
    const Shape shapes[] = {{30,-1}, {2048,-1}, {32770,512}, {131074,512}, {410479,512}, {410480,512}};
    constexpr int N = sizeof(shapes) / sizeof(shapes[0]);
    bool profile = argc == 4 && !strcmp(argv[1], "--profile");
    int arm = profile && !strcmp(argv[2], "cohort") ? 1 : 0;
    int index = profile ? atoi(argv[3]) : 0;
    if (argc != 1 && (!profile || (strcmp(argv[2], "stock") && strcmp(argv[2], "cohort")) || index < 0 || index >= N)) {
        fprintf(stderr, "Usage: %s [--profile stock|cohort shape_index]\n", argv[0]); return 2;
    }
    Probe p;
    if (profile) {
        p.shape(shapes[index]);
        for (int i = 0; i < 3; ++i) p.run(arm);
        CUDA_CHECK(cudaStreamSynchronize(p.stream));
        CUDA_CHECK(cudaProfilerStart());
        p.run(arm);
        CUDA_CHECK(cudaStreamSynchronize(p.stream));
        CUDA_CHECK(cudaProfilerStop());
        return 0;
    }
    for (Shape s : shapes) {
        p.shape(s);
        if (!p.check(s)) return 1;
        p.time(s);
    }
    return p.replay_regions() ? 0 : 1;
}
