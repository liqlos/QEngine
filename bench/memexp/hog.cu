#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <thread>
#include <atomic>
#include <chrono>
#include <cuda_runtime.h>

__global__ void burn(float* p, size_t n, int iters) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float a = 1.0001f;
    for (int k = 0; k < iters; k++)
        for (size_t j = i; j < n; j += stride) {
            float v = p[j];
            v = v * a + 0.5f;
            v = v * a - 0.25f;
            p[j] = v;
        }
}

int main(int argc, char** argv) {
    int dev = argc > 1 ? atoi(argv[1]) : 0;
    cudaSetDevice(dev);
    std::vector<void*> blocks;
    const size_t blk = 32ull << 20;
    std::atomic<int> duty(0);
    std::atomic<long> target(0);
    std::atomic<long> have(0);
    std::thread creeper([&]() {
        cudaSetDevice(dev);
        while (true) {
            long want = target.load();
            if (want < 0) break;
            bool moved = false;
            if ((long)blocks.size() * (long)(blk >> 20) < want) {
                void* p = nullptr;
                if (cudaMalloc(&p, blk) == cudaSuccess) { cudaMemset(p, 1, blk); blocks.push_back(p); moved = true; }
                else (void)cudaGetLastError();
            } else if ((long)blocks.size() * (long)(blk >> 20) > want + (long)(blk >> 20) - 1) {
                cudaFree(blocks.back()); blocks.pop_back(); moved = true;
            }
            have.store((long)blocks.size() * (long)(blk >> 20));
            std::this_thread::sleep_for(std::chrono::milliseconds(moved ? 20 : 100));
        }
    });
    std::atomic<bool> quit(false);
    float* bp = nullptr;
    size_t bn = (256ull << 20) / sizeof(float);
    std::thread th([&]() {
        cudaSetDevice(dev);
        cudaStream_t s;
        cudaStreamCreate(&s);
        while (!quit.load()) {
            int d = duty.load();
            if (d <= 0 || !bp) { std::this_thread::sleep_for(std::chrono::milliseconds(50)); continue; }
            auto t0 = std::chrono::steady_clock::now();
            burn<<<1024, 256, 0, s>>>(bp, bn, 4);
            cudaStreamSynchronize(s);
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (d < 100) std::this_thread::sleep_for(std::chrono::microseconds((long)(ms * 1000.0 * (100 - d) / d)));
        }
    });
    char line[256];
    printf("ready\n");
    fflush(stdout);
    while (fgets(line, sizeof line, stdin)) {
        char cmd[64];
        long v = 0;
        if (sscanf(line, "%63s %ld", cmd, &v) < 1) continue;
        if (!strcmp(cmd, "mem")) {
            target.store(v);
            printf("target %ld\n", v);
        } else if (!strcmp(cmd, "stat")) {
            printf("have %ld\n", have.load());
        } else if (!strcmp(cmd, "burn")) {
            if (v > 0 && !bp) { cudaMalloc((void**)&bp, bn * sizeof(float)); cudaMemset(bp, 0, bn * sizeof(float)); }
            duty.store((int)v);
            printf("burn %ld\n", v);
        } else if (!strcmp(cmd, "quit")) break;
        fflush(stdout);
    }
    quit.store(true);
    th.join();
    target.store(-1);
    creeper.join();
    for (void* p : blocks) cudaFree(p);
    return 0;
}
