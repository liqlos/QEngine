#include <algorithm>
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
#ifdef TEST_Q35_RETAIN
constexpr int MaxRows = 512, MaxSel = IDX_TOPB, Region = 4096, Capacity = 524288 + Region, Stride = (Capacity - Region) / IDX_R;
constexpr char candidate[] = "retain";
#else
constexpr int MaxRows = 512, MaxSel = IDX_TOPB, Region = 4096, Capacity = 131072 + Region + MaxRows, Stride = MaxSel;
constexpr char candidate[] = "raw";
#endif
constexpr size_t Words = (size_t)NQ * (HD + 2);

template<class T> T* alloc(size_t n) {
    T* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
    CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}

__device__ unsigned mix(unsigned x) {
    x ^= x >> 16; x *= 0x85ebca6bu; x ^= x >> 13; x *= 0xc2b2ae35u; return x ^ (x >> 16);
}

__global__ void fill(float* q, float* gate, uint8_t* k, uint8_t* v, float* ks, float* vs, int* rb) {
    const size_t step = (size_t)blockDim.x * gridDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < (size_t)Capacity * NKV * HD; i += step) {
        unsigned a = mix((unsigned)i + 337u), b = mix((unsigned)i + 1234567u);
        k[i] = (a & 128u) | ((a >> 8) % 127u);
        v[i] = ((b >> 16) & 128u) | ((b ^ (b >> 13)) % 127u);
        if (i < (size_t)MaxRows * (NQ + 4) * HD) q[i] = (float(int(a & 16383u) - 8192)) * 0.000244140625f;
        if (i < (size_t)MaxRows * NQ * HD) gate[i] = (float(int(b & 16383u) - 8192)) * 0.000244140625f;
        if (i < (size_t)Capacity * NKV) {
            ks[i] = float((a & 255u) + 1) * 0.000071f;
            vs[i] = float(((b >> 8) & 255u) + 1) * 0.000066f;
        }
        if (i < MaxRows) rb[i] = Region;
    }
}

struct Shape { int pos, rows; bool selected; int limit = MaxSel; };
constexpr Shape shapes[] = {
    {31, 1, false}, {1022, 4, false}, {8190, 5, true}, {65534, 127, true},
    {65535, 128, true}, {65534, 129, true}, {131070, 511, true}, {131070, 512, true},
#ifdef TEST_Q35_RETAIN
    // Synthetic list boundary above the standard 512-block selection budget.
    {524159, 129, true, RP_CAP}, {524160, 128, true, RP_CAP + 1},
#endif
};

struct Probe {
    float* q = alloc<float>((size_t)MaxRows * (NQ + 4) * HD);
    float* gate = alloc<float>((size_t)MaxRows * NQ * HD);
    uint8_t* k = alloc<uint8_t>((size_t)Capacity * NKV * HD);
    uint8_t* v = alloc<uint8_t>((size_t)Capacity * NKV * HD);
    float* ks = alloc<float>((size_t)Capacity * NKV);
    float* vs = alloc<float>((size_t)Capacity * NKV);
    int* rb = alloc<int>(MaxRows);
    int* pos = alloc<int>(1);
    int* counts = alloc<int>(MaxRows);
    int* sel = alloc<int>((size_t)MaxRows * Stride);
    float* partial[2] = {alloc<float>(MaxRows * Words), alloc<float>(MaxRows * Words)};
    bf16* out[2] = {alloc<bf16>((size_t)MaxRows * NQ * HD), alloc<bf16>((size_t)MaxRows * NQ * HD)};
    AttnDst dst[2]{};
    Xchg xq[2]{}, xc[2]{};
    Plan plan{};
    cudaStream_t stream{};

    Probe() {
        plan.ngpu = 1; plan.rank = 0; plan.q0 = 0; plan.q1 = NQ;
        plan.period = plan.own = 512; plan.own0 = 0;
        for (int arm = 0; arm < 2; ++arm) {
            dst[arm].o[0] = partial[arm];
            xq[arm].seq = alloc<unsigned>(1); xq[arm].done = alloc<unsigned>(1);
            xc[arm].seq = alloc<unsigned>(1); xc[arm].done = alloc<unsigned>(1);
            xc[arm].scnt = nullptr;
        }
        CUDA_CHECK(cudaStreamCreate(&stream));
#ifdef TEST_Q35_RETAIN
        CUDA_CHECK(cudaFuncSetAttribute(k_qsa_rowp, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)QD_SMEM1));
        CUDA_CHECK(cudaFuncSetAttribute(k_qsa_rowp_retain, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)QSA_RETAIN_SMEM));
        CUDA_CHECK(cudaFuncSetAttribute(k_qsa_rowp, cudaFuncAttributePreferredSharedMemoryCarveout, (int)cudaSharedmemCarveoutMaxShared));
#else
        CUDA_CHECK(cudaFuncSetAttribute(k_qsa_rowp<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)QD_SMEM1));
        CUDA_CHECK(cudaFuncSetAttribute(k_qsa_rowp<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)QD_SMEM1));
        CUDA_CHECK(cudaFuncSetAttribute(k_qsa_rowp<false>, cudaFuncAttributePreferredSharedMemoryCarveout, (int)cudaSharedmemCarveoutMaxShared));
        CUDA_CHECK(cudaFuncSetAttribute(k_qsa_rowp<true>, cudaFuncAttributePreferredSharedMemoryCarveout, (int)cudaSharedmemCarveoutMaxShared));
#endif
        fill<<<4096, 256, 0, stream>>>(q, gate, k, v, ks, vs, rb);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void shape(Shape s) {
        CUDA_CHECK(cudaMemcpy(pos, &s.pos, sizeof(int), cudaMemcpyHostToDevice));
        if (!s.selected) return;
        std::vector<int> ids((size_t)s.rows * Stride), ns(s.rows);
        for (int t = 0; t < s.rows; ++t) {
            const int blocks = (s.pos + t + 1) / IDX_R;
            ns[t] = std::min(blocks, t % 3 == 1 ? s.limit - 32 : s.limit);
            for (int i = 0; i < ns[t]; ++i) {
                int lo = (int)((long long)i * blocks / ns[t]);
                int hi = (int)((long long)(i + 1) * blocks / ns[t]);
                ids[(size_t)t * Stride + i] = lo + (int)(mix_host(t, i) % (unsigned)(hi - lo));
            }
        }
        CUDA_CHECK(cudaMemcpy(sel, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(counts, ns.data(), ns.size() * sizeof(int), cudaMemcpyHostToDevice));
    }

    static unsigned mix_host(int t, int i) {
        unsigned x = (unsigned)(t * 719 + i * 313 + 19);
        x ^= x >> 16; x *= 0x85ebca6bu; return x ^ (x >> 13);
    }

    void attention(int arm, Shape s) {
        const int* ids = s.selected ? sel : nullptr;
#ifdef TEST_Q35_RETAIN
        if (arm == 0)
            k_qsa_rowp<<<dim3(NKV, (s.rows + 1) / 2), 128, QD_SMEM1, stream>>>(
                q, k, v, ks, vs, pos, dst[arm], plan, xq[arm], ids, counts, Stride, s.rows, rb, KvMap{}, true);
        else
            k_qsa_rowp_retain<<<dim3((s.rows + 1) / 2, NKV), 128, QSA_RETAIN_SMEM, stream>>>(
                q, k, v, ks, vs, pos, dst[arm],
#ifndef TEST_Q35_RETAIN_272
                plan,
#endif
                xq[arm], ids, counts, Stride, s.rows, rb);
#else
        if (arm == 0)
            k_qsa_rowp<false><<<dim3(NKV, (s.rows + 1) / 2), 128, QD_SMEM1, stream>>>(
                q, k, v, ks, vs, pos, dst[arm], plan, xq[arm], ids, counts, MaxSel, s.rows, rb, KvMap{}, false);
        else
            k_qsa_rowp<true><<<dim3(NKV, (s.rows + 1) / 2), 128, QD_SMEM1, stream>>>(
                q, k, v, ks, vs, pos, dst[arm], plan, xq[arm], ids, counts, MaxSel, s.rows, rb, KvMap{}, false);
#endif
    }

    void run(int arm, Shape s) {
        attention(arm, s);
        k_attn_mcomb1<<<dim3(NQ, s.rows), HD, 0, stream>>>(
            dst[arm], 1, s.rows, gate, NQ * HD, out[arm], NQ * HD, xc[arm], plan, 0, false);
    }

    bool check(Shape s) {
        const size_t nf = (size_t)s.rows * Words, nh = (size_t)s.rows * NQ * HD;
        for (int arm = 0; arm < 2; ++arm) {
            CUDA_CHECK(cudaMemsetAsync(partial[arm], 0xcd + arm, nf * sizeof(float), stream));
            CUDA_CHECK(cudaMemsetAsync(out[arm], 0xcd + arm, nh * sizeof(bf16), stream));
            run(arm, s);
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> a(nf), b(nf);
        std::vector<bf16> x(nh), y(nh);
        CUDA_CHECK(cudaMemcpy(a.data(), partial[0], nf * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(b.data(), partial[1], nf * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(x.data(), out[0], nh * sizeof(bf16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(y.data(), out[1], nh * sizeof(bf16), cudaMemcpyDeviceToHost));
        size_t fd = 0, hd = 0;
        for (size_t i = 0; i < nf; ++i) fd += memcmp(&a[i], &b[i], sizeof(float)) != 0;
        for (size_t i = 0; i < nh; ++i) hd += memcmp(&x[i], &y[i], sizeof(bf16)) != 0;
        printf("CHECK pos=%d rows=%d selected=%d fp32_diff=%zu bf16_diff=%zu\n", s.pos, s.rows, s.selected, fd, hd);
        return !fd && !hd;
    }

    void time(Shape s) {
        constexpr int Reps = 16, Rounds = 6;
        cudaGraph_t graph[2]; cudaGraphExec_t exec[2];
        for (int arm = 0; arm < 2; ++arm) {
            for (int i = 0; i < 3; ++i) attention(arm, s);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            for (int i = 0; i < Reps; ++i) attention(arm, s);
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
            float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
            times[arm].push_back(ms * 1000.f / Reps);
        }
        for (auto& t : times) std::sort(t.begin(), t.end());
        float a = times[0][times[0].size()/2], b = times[1][times[1].size()/2];
        printf("TIME pos=%d rows=%d selected=%d stock_us=%.3f %s_us=%.3f speedup=%.3f\n", s.pos, s.rows, s.selected, a, candidate, b, a/b);
        for (int i = 0; i < 2; ++i) { CUDA_CHECK(cudaGraphExecDestroy(exec[i])); CUDA_CHECK(cudaGraphDestroy(graph[i])); }
        CUDA_CHECK(cudaEventDestroy(start)); CUDA_CHECK(cudaEventDestroy(stop));
    }
};

int main(int argc, char** argv) {
    int dev = 0; cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDevice(&dev)); CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    if (prop.major != 8 || prop.minor != 6) { fprintf(stderr, "SM86 required.\n"); return 2; }
    constexpr int N = sizeof(shapes) / sizeof(shapes[0]);
    const bool profile = argc == 4 && !strcmp(argv[1], "--profile");
    int arm = profile && !strcmp(argv[2], candidate) ? 1 : 0;
    int index = profile ? atoi(argv[3]) : 0;
    if (argc != 1 && (!profile || (strcmp(argv[2], "stock") && strcmp(argv[2], candidate)) || index < 0 || index >= N)) {
        fprintf(stderr, "Usage: %s [--profile stock|%s shape_index]\n", argv[0], candidate); return 2;
    }
    Probe p;
    if (profile) {
        p.shape(shapes[index]);
        for (int i = 0; i < 3; ++i) p.attention(arm, shapes[index]);
        CUDA_CHECK(cudaStreamSynchronize(p.stream));
        CUDA_CHECK(cudaProfilerStart());
        p.attention(arm, shapes[index]);
        CUDA_CHECK(cudaStreamSynchronize(p.stream));
        CUDA_CHECK(cudaProfilerStop());
        return 0;
    }
    for (Shape s : shapes) {
        p.shape(s);
        if (!p.check(s)) return 1;
        p.time(s);
    }
    return 0;
}
