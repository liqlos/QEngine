#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include "common/env.h"
#include "common/idle_probe.cuh"
#include "common/qe_log.h"
#define QE_FLASH_DEV_TU
#include "models/qfn/engine.h"
#include "models/qfn/kernels.cuh"

void qe_fatal_cuda(int code, const char* file, int line) {
    fprintf(stderr, "%s:%d CUDA error %d\n", file, line, code);
    std::abort();
}
void qe_fatal_check() { std::abort(); }
void qe_wd_register(void (*)(const QeWdDev&)) {}

namespace flash {
#if defined(TEST_Q35_GU16) || defined(TEST_Q35_COMPACT)
constexpr int Sm86MoeRows = 16;
#else
#include "moe_rows.cuh"
#endif

constexpr int Layers = 8, Rows = Sm86MoeRows, MaxJobs = NGRP * (Rows * TOPK + 1), Wf = 5;
constexpr size_t ActBytes = (size_t)MaxJobs * MAXM * GRP * 2, OutBytes = (size_t)Rows * H * 4;

template<class T> T* device(size_t n) {
    T* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
    CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}

template<class T> void upload(T* dst, const std::vector<T>& src) {
    CUDA_CHECK(cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
}

static size_t differ(const void* a, const void* b, size_t bytes) {
    std::vector<unsigned> x(bytes / 4), y(bytes / 4);
    CUDA_CHECK(cudaMemcpy(x.data(), a, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(y.data(), b, bytes, cudaMemcpyDeviceToHost));
    size_t n = 0;
    for (size_t i = 0; i < x.size(); ++i) n += x[i] != y[i];
    return n;
}

static size_t nonzero(const void* a, size_t bytes) {
    std::vector<unsigned> x(bytes / 4);
    CUDA_CHECK(cudaMemcpy(x.data(), a, bytes, cudaMemcpyDeviceToHost));
    return x.size() - std::count(x.begin(), x.end(), 0u);
}

static __global__ void random_words(unsigned* p, size_t n, unsigned seed) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        unsigned v = (unsigned)i * 2654435761u + seed;
        v ^= v >> 16; v *= 0x85ebca6bu; v ^= v >> 13; v *= 0xc2b2ae35u; v ^= v >> 16;
        p[i] = v;
    }
}

static __global__ void routed_scales(char* pool, int groups) {
    for (int g = blockIdx.x; g < groups; g += gridDim.x) {
        char* p = pool + g * GRP_BYTES;
        auto* gate = reinterpret_cast<__half*>(p + GG_Q);
        auto* down = reinterpret_cast<__half*>(p + GG_Q + GG_S + GD_Q);
        for (int i = threadIdx.x; i < (int)(GG_S / 2); i += blockDim.x) gate[i] = __float2half_rn(.0007f * (1 + (i * 31 + g * 17) % 71));
        for (int i = threadIdx.x; i < (int)(GD_S / 2); i += blockDim.x) down[i] = __float2half_rn(.0005f * (1 + (i * 37 + g * 13) % 67));
    }
}

static __global__ void shared_scales(char* pool, int groups) {
    for (int g = blockIdx.x; g < groups; g += gridDim.x) {
        char* p = pool + g * SH8_BYTES;
        auto* gate = reinterpret_cast<bf16*>(p + SH8_GQ);
        auto* down = reinterpret_cast<bf16*>(p + SH8_GQ + SH8_GS + SH8_DQ);
        for (int i = threadIdx.x; i < (int)(SH8_GS / 2); i += blockDim.x) gate[i] = __float2bfloat16(.00003f * (1 + (i * 31 + g * 17) % 71));
        for (int i = threadIdx.x; i < (int)(SH8_DS / 2); i += blockDim.x) down[i] = __float2bfloat16(.00002f * (1 + (i * 37 + g * 13) % 67));
    }
}

struct Step {
    MoeJob* jobs = device<MoeJob>(MaxJobs);
    int* count = device<int>(1);
    int* rows = device<int>((size_t)MaxJobs * (MAXM + 1));
    float* weight = device<float>((size_t)MaxJobs * MAXM);
    __half* input = device<__half>((size_t)Rows * H);
    char* shared[NGRP];
    int size = 0, deep = 0;

    void route(std::mt19937& rng, char* pool, char* tail, int m, int experts) {
        std::vector<std::vector<int>> hit(NE);
        std::vector<int> ids(experts);
        for (int i = 0; i < experts; ++i) ids[i] = (i * 73) % NE;
        for (int t = 0; t < m; ++t) {
            std::shuffle(ids.begin(), ids.end(), rng);
            for (int k = 0; k < TOPK; ++k) hit[ids[k]].push_back(t);
        }
        std::uniform_real_distribution<float> coeff(.01f, .6f), value(-.15f, .15f);
        std::vector<MoeJob> list(MaxJobs);
        std::vector<int> r((size_t)MaxJobs * (MAXM + 1));
        std::vector<float> w((size_t)MaxJobs * MAXM);
        std::vector<__half> x((size_t)Rows * H);
        for (auto& v : x) v = __float2half_rn(value(rng));
        size = deep = 0;
        auto add = [&](const MoeJob& job, const std::vector<int>& tokens, const std::vector<float>& c) {
            list[size] = job;
            r[(size_t)size * (MAXM + 1)] = (int)tokens.size();
            for (size_t i = 0; i < tokens.size(); ++i) {
                r[(size_t)size * (MAXM + 1) + 1 + i] = tokens[i];
                w[(size_t)size * MAXM + i] = c[i];
            }
            deep += tokens.size() > 8;
            ++size;
        };
        for (int e = 0; e < NE; ++e) {
            if (hit[e].empty()) continue;
            std::vector<float> c;
            for (size_t i = 0; i < hit[e].size(); ++i) c.push_back(coeff(rng));
            for (int g = 0; g < NGRP; ++g) {
                const char* p = pool + (size_t)(e * NGRP + g) * GRP_BYTES;
                MoeJob job{};
                job.gq = reinterpret_cast<const uint4*>(p);
                job.gs = reinterpret_cast<const __half*>(p + GG_Q);
                job.dq = reinterpret_cast<const uint4*>(p + GG_Q + GG_S);
                job.ds = reinterpret_cast<const __half*>(p + GG_Q + GG_S + GD_Q);
                add(job, hit[e], c);
            }
        }
        std::vector<int> all(m);
        std::vector<float> c(m);
        for (int t = 0; t < m; ++t) { all[t] = t; c[t] = coeff(rng); }
        for (int g = 0; g < NGRP; ++g) {
            shared[g] = tail + (size_t)g * SH8_BYTES;
            const char* p = shared[g];
            MoeJob job{};
            job.gq = reinterpret_cast<const uint4*>(reinterpret_cast<uintptr_t>(p) | 1);
            job.gs = reinterpret_cast<const __half*>(p + SH8_GQ);
            job.dq = reinterpret_cast<const uint4*>(p + SH8_GQ + SH8_GS);
            job.ds = reinterpret_cast<const __half*>(p + SH8_GQ + SH8_GS + SH8_DQ);
            add(job, all, c);
        }
        upload(jobs, list); upload(rows, r); upload(weight, w); upload(input, x);
        upload(count, std::vector<int>{size});
    }
};

struct Result {
    __half* act = device<__half>(ActBytes / 2);
    float* out = device<float>(OutBytes / 4);
    void clear() {
        CUDA_CHECK(cudaMemset(act, 0, ActBytes));
        CUDA_CHECK(cudaMemset(out, 0, OutBytes));
    }
};

static void gate(bool fast, const Step& s, Result& r, int m) {
    const int maxj = NGRP * (m * TOPK + 1);
    const dim3 grid(2 * GRP / 16, std::min(maxj, 320));
#ifdef TEST_Q35_GU16
    if (fast) {
        k_moe_gu_g<Wf, 2><<<grid, 128>>>(s.jobs, s.count, s.rows, s.weight, s.input, r.act);
        return;
    }
#elif !defined(TEST_Q35_COMPACT)
    if (fast) {
        sm86_shared_rows_launch(s.shared, s.input, m, 0);
        sm86_gate_rows_launch(s.jobs, s.count, s.rows, s.weight, s.input, r.act, maxj, m, 0);
        return;
    }
#endif
    k_moe_gu_g<Wf><<<grid, 128>>>(s.jobs, s.count, s.rows, s.weight, s.input, r.act);
}

static void down(bool fast, const Step& s, Result& r, int m) {
#ifdef TEST_Q35_COMPACT
    if (fast) {
        k_moe_dn_g<false, Wf, true><<<H / 16, 256>>>(s.jobs, s.count, s.rows, r.act, r.out, m);
        return;
    }
#elif !defined(TEST_Q35_GU16)
    if (fast) {
        sm86_down_rows_launch(s.jobs, s.count, s.rows, r.act, r.out, m, 0);
        return;
    }
#endif
    k_moe_dn_g<false, Wf><<<H / 16, 256>>>(s.jobs, s.count, s.rows, r.act, r.out, m);
}

static float median(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static int run(int repeats) {
    char* pool = device<char>((size_t)Layers * NE * NGRP * GRP_BYTES);
    char* tail = device<char>((size_t)Layers * NGRP * SH8_BYTES);
    random_words<<<4096, 256>>>(reinterpret_cast<unsigned*>(pool), (size_t)Layers * NE * NGRP * GRP_BYTES / 4, 11);
    random_words<<<4096, 256>>>(reinterpret_cast<unsigned*>(tail), (size_t)Layers * NGRP * SH8_BYTES / 4, 12);
    routed_scales<<<1024, 256>>>(pool, Layers * NE * NGRP);
    shared_scales<<<Layers * NGRP, 256>>>(tail, Layers * NGRP);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<Step> steps(Layers);
    Result stock, fast;
    cudaEvent_t begin, end;
    CUDA_CHECK(cudaEventCreate(&begin));
    CUDA_CHECK(cudaEventCreate(&end));
    std::mt19937 rng(1);
    size_t failed = 0;
    printf("rows,experts,one_warp,jobs,jobs_over_8_rows,checked_words,nonzero_words,different_words,stock_gate_us,fast_gate_us,stock_down_us,fast_down_us\n");
    for (int m = 9; m <= Rows; ++m)
        for (int experts : {TOPK + 2, 48, NE})
            for (int one = 0; one < 2; ++one) {
                CUDA_CHECK(cudaMemcpyToSymbol(g_moe_dn_1w, &one, 4));
                size_t words = 0, live = 0, bad = 0, jobs = 0, deep = 0;
                for (int l = 0; l < Layers; ++l) {
                    Step& s = steps[l];
                    s.route(rng, pool + (size_t)l * NE * NGRP * GRP_BYTES, tail + (size_t)l * NGRP * SH8_BYTES, m, experts);
                    stock.clear(); fast.clear();
                    gate(false, s, stock, m); down(false, s, stock, m);
                    gate(true, s, fast, m); down(true, s, fast, m);
                    CUDA_CHECK(cudaDeviceSynchronize());
                    bad += differ(stock.act, fast.act, ActBytes) + differ(stock.out, fast.out, OutBytes);
                    live += nonzero(stock.act, ActBytes) + nonzero(stock.out, (size_t)m * H * 4);
                    words += (ActBytes + OutBytes) / 4;
                    jobs += s.size; deep += s.deep;
                }
                std::vector<float> time[2][2];
                for (int i = 0; i < repeats; ++i)
                    for (int part = 0; part < 2; ++part)
                        for (int side : {0, 1, 1, 0}) {
                            CUDA_CHECK(cudaEventRecord(begin));
                            for (auto& s : steps) (part ? down : gate)(side, s, side ? fast : stock, m);
                            CUDA_CHECK(cudaEventRecord(end));
                            CUDA_CHECK(cudaEventSynchronize(end));
                            float ms = 0;
                            CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
                            time[part][side].push_back(ms * 1000 / Layers);
                        }
                printf("%d,%d,%d,%.1f,%.1f,%zu,%zu,%zu,%.3f,%.3f,%.3f,%.3f\n", m, experts, one, (double)jobs / Layers, (double)deep / Layers,
                       words, live, bad, median(time[0][0]), median(time[0][1]), median(time[1][0]), median(time[1][1]));
                fflush(stdout);
                failed += bad != 0 || live == 0;
            }
    return failed ? 1 : 0;
}
}

int main(int argc, char** argv) { return flash::run(argc > 1 ? std::max(1, atoi(argv[1])) : 25); }
