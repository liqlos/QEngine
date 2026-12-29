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
static_assert(H == 2048 && HC == 4 && LOWRANK == 256 && HCD_NP == 8);

template<class T> static T* device(size_t n) {
    T* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
    return p;
}

struct alignas(16) Input {
    float r[RW], y[H], inj[HC];
};
struct alignas(16) Output {
    float r[RW], ri[HC];
    bf16 x[H];
    __half xh[H];
};
struct ProbeLayer {
    HcW w;
    Input *seed, *in[2];
    Output* out[2];
};

__device__ static unsigned hash_word(unsigned x) {
    x ^= x >> 16; x *= 0x85ebca6bu; x ^= x >> 13; x *= 0xc2b2ae35u;
    return x ^ (x >> 16);
}

__global__ static void initialize(HcW w, Input* seed, unsigned layer) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int step = gridDim.x * blockDim.x;
    for (int i = tid; i < HCD_ROWS * RW / 16; i += step) {
        unsigned v = hash_word(unsigned(i) + layer * 104729u);
        const_cast<uint4*>(w.fd.q)[i] = make_uint4(v, hash_word(v), hash_word(v + 1), hash_word(v + 2));
    }
    for (int i = tid; i < HCD_ROWS * RW / 128; i += step) {
        unsigned v = hash_word(unsigned(i) + layer * 8191u);
        const_cast<bf16*>(w.fd.s)[i] = __float2bfloat16(0.0005f * (1 + v % 4));
    }
    for (int i = tid; i < HCU_TILES * (HCU_KS / 2) * 32; i += step) {
        unsigned v = hash_word(unsigned(i) + layer * 65537u + 37u);
        w.uq[i] = make_uint4(v, hash_word(v), hash_word(v + 1), hash_word(v + 2));
    }
    for (int i = tid; i < HCU_TILES * HCU_G * 16; i += step) {
        unsigned v = hash_word(unsigned(i) + layer * 131071u);
        w.us[i] = __float2half_rn(0.0005f * (1 + v % 4));
    }
    for (int i = tid; i < RW; i += step) {
        unsigned v = hash_word(unsigned(i) + layer * 3571u);
        w.norm[i] = __float2bfloat16(float(int(v % 201) - 100) * 0.001f);
        seed->r[i] = float(int(v % 2001) - 1000) * 0.0005f;
    }
    for (int i = tid; i < H; i += step) {
        unsigned v = hash_word(unsigned(i) + layer * 7919u + 7u);
        seed->y[i] = float(int(v % 2001) - 1000) * 0.0001f;
    }
    if (tid < HC) seed->inj[tid] = 0.25f + 0.17f * tid;
}

static void reset(const ProbeLayer& l, int arm, cudaStream_t s) {
    CUDA_CHECK(cudaMemcpyAsync(l.in[arm], l.seed, sizeof(Input), cudaMemcpyDeviceToDevice, s));
}

static void run(const ProbeLayer& l, int arm, float* p, __half* hh, cudaStream_t s,
                bool pending, __half* packed) {
    Input* in = l.in[arm];
    Output* out = l.out[arm];
    const HcW& w = l.w;
    const float* y = pending ? in->y : nullptr;
    if (!arm) {
        k_hcd_s<1><<<dim3(HCD_ROWS / 16, HC * HCD_GPS / HCD_GPW / 4), 128, 0, s>>>(
            w.fd.q, w.fd.s, in->r, p, 1, y, in->inj);
        k_hc_mid_dec<<<1, 512, 0, s>>>(p, in->r, hh, out->ri, in->inj, y, in->inj);
        k_hcu<1><<<(HCU_TILES + 7) / 8, 256, 0, s>>>(
            w.uq, w.us, nullptr, nullptr, in->r, w.norm, nullptr, out->x, out->xh, 1,
            in->y, hh, out->ri);
    } else {
        const auto down = pending ? k_hc_joined_down<true> : k_hc_joined_down<false>;
        down<<<HC * (HCD_ROWS / 16 + 1), 512, 0, s>>>(
            w.fd.q, w.fd.s, in->r, out->r, y, in->inj, out->ri, p);
        k_hcu_joined<<<H / 4, 128, 0, s>>>(w.uq, w.us, w.norm, out->r, p, out->ri,
                                           out->x, out->xh, in->y, in->inj, packed);
    }
}

static size_t differences(const void* a, const void* b, size_t bytes) {
    std::vector<unsigned char> x(bytes), y(bytes);
    CUDA_CHECK(cudaMemcpy(x.data(), a, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(y.data(), b, bytes, cudaMemcpyDeviceToHost));
    size_t n = 0;
    for (size_t i = 0; i < bytes; ++i) n += x[i] != y[i];
    return n;
}

int main(int argc, char** argv) {
    int layers = 48, iters = 30, profile = -1;
    bool pending = true;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--layers") && i + 1 < argc) layers = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--no-y")) pending = false;
        else if (!strcmp(argv[i], "--profile") && i + 1 < argc) {
            const char* arm = argv[++i];
            profile = !strcmp(arm, "stock") ? 0 : !strcmp(arm, "joined") ? 1 : -2;
        } else { fprintf(stderr, "usage: %s [--layers N] [--iters N] [--no-y] [--profile stock|joined]\n", argv[0]); return 2; }
    }
    if (layers < 1 || layers > 128 || iters < 1 || profile == -2) return 2;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 8 || prop.minor != 6) { fprintf(stderr, "SM86 required\n"); return 2; }
    cudaStream_t s;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    std::vector<ProbeLayer> ls(layers);
    float* p = device<float>(HC * HCD_NP * HCD_ROWS);
    __half* hh = device<__half>(LOWRANK);
    __half* packed = device<__half>(H * 8);
    for (int i = 0; i < layers; ++i) {
        ProbeLayer& l = ls[i];
        l.w.fd.q = device<uint4>(HCD_ROWS * RW / 16);
        l.w.fd.s = device<bf16>(HCD_ROWS * RW / 128);
        l.w.uq = device<uint4>(HCU_TILES * (HCU_KS / 2) * 32);
        l.w.us = device<__half>(HCU_TILES * HCU_G * 16);
        l.w.norm = device<bf16>(RW);
        l.seed = device<Input>(1);
        for (int arm = 0; arm < 2; ++arm) {
            l.in[arm] = device<Input>(1);
            l.out[arm] = device<Output>(1);
        }
        initialize<<<128, 256, 0, s>>>(l.w, l.seed, i);
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    size_t bad = 0;
    for (const ProbeLayer& l : ls) {
        for (int arm = 0; arm < 2; ++arm) { reset(l, arm, s); run(l, arm, p, hh, s, pending, packed); }
        CUDA_CHECK(cudaStreamSynchronize(s));
        Input* a = l.in[0]; Input* b = l.in[1];
        Output* o = l.out[0]; Output* j = l.out[1];
        size_t r = differences(a->r, j->r, sizeof(a->r));
        size_t y = differences(a->y, b->y, sizeof(a->y));
        size_t inj = differences(a->inj, b->inj, sizeof(a->inj));
        size_t ri = differences(o->ri, j->ri, sizeof(o->ri));
        size_t x = differences(o->x, j->x, sizeof(o->x));
        size_t xh = differences(o->xh, j->xh, sizeof(o->xh));
        bf16 src[H];
        __half tiles[H * 8];
        CUDA_CHECK(cudaMemcpy(src, o->x, sizeof(src), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(tiles, packed, sizeof(tiles), cudaMemcpyDeviceToHost));
        // Read the four uint4 fragments per 32 inputs in the order used by the projection.
        for (int g = 0; g < H / 32; ++g) for (int t = 0; t < 4; ++t)
            for (int i = 0; i < 8; ++i) {
                __half v = __float2half_rn(__bfloat162float(src[g * 32 + t * 2 + i / 2 * 8 + i % 2]));
                if (memcmp(&tiles[(g * 32 + t) * 8 + i], &v, sizeof(v))) return 1;
            }
        bad += r + y + inj + ri + x + xh;
        if (r + y + inj + ri + x + xh)
            fprintf(stderr, "DIFF R=%zu y=%zu inj=%zu ri=%zu x=%zu xh=%zu bytes\n", r, y, inj, ri, x, xh);
    }
    printf("CHECK layers=%d differing_bytes=%zu\n", layers, bad);
    if (bad) return 1;
    if (profile >= 0) {
        reset(ls[0], profile, s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        CUDA_CHECK(cudaProfilerStart());
        run(ls[0], profile, p, hh, s, pending, packed);
        CUDA_CHECK(cudaStreamSynchronize(s));
        CUDA_CHECK(cudaProfilerStop());
        return 0;
    }
    cudaGraph_t graph[2];
    cudaGraphExec_t exec[2];
    for (int arm = 0; arm < 2; ++arm) {
        CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        for (const ProbeLayer& l : ls) run(l, arm, p, hh, s, pending, packed);
        CUDA_CHECK(cudaStreamEndCapture(s, &graph[arm]));
        CUDA_CHECK(cudaGraphInstantiate(&exec[arm], graph[arm], 0));
    }
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start)); CUDA_CHECK(cudaEventCreate(&stop));
    std::vector<float> times[2];
    for (int i = -5; i < iters; ++i) {
        for (int k = 0; k < 2; ++k) {
            int arm = (i + 5 + k) & 1;
            for (const ProbeLayer& l : ls) reset(l, arm, s);
            CUDA_CHECK(cudaEventRecord(start, s));
            CUDA_CHECK(cudaGraphLaunch(exec[arm], s));
            CUDA_CHECK(cudaEventRecord(stop, s));
            CUDA_CHECK(cudaEventSynchronize(stop));
            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
            if (i >= 0) times[arm].push_back(ms * 1000.f / layers);
        }
    }
    for (int arm = 0; arm < 2; ++arm) {
        std::sort(times[arm].begin(), times[arm].end());
        printf("%s layers=%d median_us_per_read=%.3f min=%.3f max=%.3f\n",
               arm ? "joined" : "stock", layers, times[arm][iters / 2], times[arm].front(), times[arm].back());
        CUDA_CHECK(cudaGraphExecDestroy(exec[arm])); CUDA_CHECK(cudaGraphDestroy(graph[arm]));
    }
    CUDA_CHECK(cudaEventDestroy(start)); CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaStreamDestroy(s));
    return 0;
}
