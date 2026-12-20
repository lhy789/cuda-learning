#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

// 练习区：每个线程传入一个值，只要求线程 0 返回整个 block 的和。
// 基础用例的 block 大小都是 32 的倍数，扩展用例还会出现不满的 warp。

__device__ float warpReduceSum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;  // 占位实现，运行测试时应当看到 FAIL
}

__device__ float blockReduceSum(float val) {
    // TODO: 用 Warp Shuffle 和共享内存实现 block 级规约。两阶段的
    int tid = threadIdx.x;

    float sum = 0.f;
    // 第一阶段：
    sum += warpReduceSum(val);

    __shared__ float warp_level_sums[32];

    const int laneid = tid % 32;
    const int warpid = tid / 32;
    if (laneid == 0) {
        warp_level_sums[warpid] = sum;
    }

    __syncthreads();
    // 第二阶段：
    float value = 0.f;
    if (warpid == 0) {
        value += warpReduceSum((laneid < (blockDim.x + 31) / 32) ? warp_level_sums[laneid] : 0.f);
    }

    return value;  // 占位实现，运行测试时应当看到 FAIL
}

// 以下为测试框架。尾部越界线程也要参与规约，以免跳过块内同步。
__global__ void testBlockReduce(const float *input, float *output, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = blockReduceSum(i < n ? input[i] : 0.0f);
    if (threadIdx.x == 0) {
        output[blockIdx.x] = sum;
    }
}

#define CUDA_CHECK(call)                                                                                       \
    do {                                                                                                       \
        cudaError_t err = (call);                                                                              \
        if (err != cudaSuccess) {                                                                              \
            std::fprintf(stderr, "%s:%d %s failed: %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                           \
        }                                                                                                      \
    } while (0)

bool runCase(const char *name, int threads, const std::vector<float> &input) {
    const int n = static_cast<int>(input.size());
    const int blocks = (n + threads - 1) / threads;
    std::vector<float> output(blocks);
    float *dInput, *dOutput;
    CUDA_CHECK(cudaMalloc(&dInput, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dOutput, blocks * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dInput, input.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    // 预填 NaN，漏写结果时即使期望值为 0 也会报错。
    CUDA_CHECK(cudaMemset(dOutput, 0xff, blocks * sizeof(float)));
    testBlockReduce<<<blocks, threads>>>(dInput, dOutput, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(output.data(), dOutput, blocks * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(dOutput));
    CUDA_CHECK(cudaFree(dInput));

    int errors = 0;
    for (int b = 0; b < blocks; ++b) {
        const int begin = b * threads;
        const int end = std::min(begin + threads, n);
        double expected = 0;
        for (int i = begin; i < end; ++i) {
            expected += input[i];
        }
        // 测试值均为 1/16 的整数倍，且绝对值不超过 64。
        // 最多 1024 项，任意加法顺序的部分和都能用 float 精确表示。
        if (output[b] != expected) {
            if (errors == 0) {
                std::printf("  block=%d input=[%d,%d) CPU=%.9g GPU=%.9g\n", b, begin, end, expected, output[b]);
            }
            ++errors;
        }
    }
    std::printf("[%s] %-8s threads=%4d n=%6d wrong_blocks=%d/%d\n", errors ? "FAIL" : "PASS", name, threads, n, errors,
                blocks);
    return errors == 0;
}

int main() {
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist(-1024, 1024);
    int passed = 0, total = 0;
    for (int threads : {32, 64, 96, 128, 256, 512, 1024, 1, 17, 33, 100, 255}) {
        if (threads == 32) std::puts("=== Full warps ===");
        if (threads == 1) std::puts("=== Extra: partial warp ===");

        passed += runCase("ones", threads, std::vector<float>(threads, 1.0f));
        passed += runCase("zeros", threads, std::vector<float>(threads, 0.0f));

        // 仅最后一个线程非零，检测是否遗漏最后一个 warp 或 lane。
        std::vector<float> last(threads, 0.0f);
        last.back() = -7.0f;
        passed += runCase("last", threads, last);

        // 多个 block 各有不同的和，最后一个 block 只有一个有效元素。
        std::vector<float> data(37 * threads + 1);
        for (float &x : data) x = dist(rng) / 16.0f;
        passed += runCase("random", threads, data);
        total += 4;
    }
    std::printf("Passed %d/%d cases\n", passed, total);
    return passed == total ? EXIT_SUCCESS : EXIT_FAILURE;
}
