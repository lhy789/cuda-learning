#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <cuda_runtime.h>

// 错误检查宏
#define CUDA_CHECK(call)                                                                                \
    do {                                                                                                \
        cudaError_t err = call;                                                                         \
        if (err != cudaSuccess) {                                                                       \
            fprintf(stderr, "CUDA error at %s:%d - %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(EXIT_FAILURE);                                                                         \
        }                                                                                               \
    } while (0)

// GPU Kernel
__global__ void dotProduct(const float *fpA, const float *fpB, double *fpC, int iN) {
    // 静态共享内存的数组长度必须是编译期常量
    extern __shared__ float fpShared[];
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // 最后一个 Block 中越界的线程贡献 0，并照常参与同步。
    fpShared[threadIdx.x] = idx < iN ? fpA[idx] * fpB[idx] : 0.0f;
    __syncthreads();

    // 规约
    for (int i = 1; i < blockDim.x; i *= 2) {
        if (threadIdx.x < blockDim.x / (2 * i)) {
            fpShared[threadIdx.x] += fpShared[threadIdx.x + blockDim.x / (2 * i)];  // 累加
        }
        __syncthreads();  // 很重要，一个层级的算完了，要同步！！
    }
    if (threadIdx.x == 0) {
        // 每个 Block 贡献一个部分和，用双精度降低跨块累加误差。
        atomicAdd(fpC, static_cast<double>(fpShared[0]));
    }
}

// CPU 基线，使用双精度乘法和累加作为验证参考。
double dotProductCPU(const float *a, const float *b, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += static_cast<double>(a[i]) * b[i];
    }
    return sum;
}

int main() {
    const int N = 1 << 24;  // 约 1600 万元素
    const size_t size = N * sizeof(float);
    printf("Vector size: %d elements (%.1f MiB per vector)\n", N, size / (1024.0 * 1024.0));

    // ========== 分配主机内存 ==========
    float *h_A = (float *)malloc(size);
    float *h_B = (float *)malloc(size);
    if (!h_A || !h_B) {
        fprintf(stderr, "Host allocation failed\n");
        free(h_A);
        free(h_B);
        return EXIT_FAILURE;
    }
    double h_C_gpu = 0.0;

    // 初始化数据
    for (int i = 0; i < N; i++) {
        h_A[i] = i / 2.00f;
        h_B[i] = i / 3.00f;
    }

    // ========== CPU 计算 ==========
    using Clock = std::chrono::steady_clock;
    const auto cpu_start = Clock::now();
    const double h_C_cpu = dotProductCPU(h_A, h_B, N);
    const double cpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - cpu_start).count();
    printf("CPU time: %.4f ms\n", cpu_ms);

    // ========== GPU 计算 ==========
    float *d_A, *d_B;
    double *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, size));
    CUDA_CHECK(cudaMalloc(&d_B, size));
    CUDA_CHECK(cudaMalloc(&d_C, sizeof(double)));

    constexpr int blockSize = 256;  // 二分归约要求线程数为 2 的幂
    const int gridSize = (N + blockSize - 1) / blockSize;
    const size_t sharedBytes = blockSize * sizeof(float);
    cudaEvent_t kernel_start, kernel_stop;
    CUDA_CHECK(cudaEventCreate(&kernel_start));
    CUDA_CHECK(cudaEventCreate(&kernel_stop));

    // 预热一次，避免首次加载 Kernel 的开销影响计时。
    CUDA_CHECK(cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_C, 0, sizeof(double)));
    dotProduct<<<gridSize, blockSize, sharedBytes>>>(d_A, d_B, d_C, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // 端到端计时包含输入传输、输出清零、计算和结果回传。
    const auto gpu_start = Clock::now();
    CUDA_CHECK(cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_C, 0, sizeof(double)));

    CUDA_CHECK(cudaEventRecord(kernel_start));
    dotProduct<<<gridSize, blockSize, sharedBytes>>>(d_A, d_B, d_C, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(kernel_stop));

    CUDA_CHECK(cudaMemcpy(&h_C_gpu, d_C, sizeof(double), cudaMemcpyDeviceToHost));
    const double gpu_total_ms = std::chrono::duration<double, std::milli>(Clock::now() - gpu_start).count();
    float kernel_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, kernel_start, kernel_stop));

    printf("GPU kernel time: %.4f ms\n", kernel_ms);
    printf("GPU total time (with memcpy): %.4f ms\n", gpu_total_ms);
    printf("Speedup (kernel only): %.1fx\n", cpu_ms / kernel_ms);
    printf("Speedup (end-to-end): %.1fx\n", cpu_ms / gpu_total_ms);

    // ========== 结果验证 ==========
    // 当前输入的点积很大，使用绝对误差和相对误差共同判断。
    const double abs_error = std::abs(h_C_gpu - h_C_cpu);
    const double reference = std::abs(h_C_cpu);
    const bool passed = std::isfinite(h_C_gpu) && abs_error <= 1e-6 + 1e-5 * reference;
    printf("CPU result: %.12e\nGPU result: %.12e\n", h_C_cpu, h_C_gpu);
    printf("Absolute error: %.6e\n", abs_error);
    if (reference > 0.0) {
        printf("Relative error: %.6e\n", abs_error / reference);
    }
    printf("Validation: %s\n", passed ? "PASS" : "FAIL");

    // ========== 计算有效带宽 ==========
    // 按两个输入向量和一个输出标量计，不计内部原子操作的额外流量。
    const double bandwidth_gb = (2.0 * size + sizeof(double)) / (kernel_ms * 1e6);
    printf("Effective bandwidth: %.2f GB/s\n", bandwidth_gb);

    // ========== 清理 ==========
    CUDA_CHECK(cudaEventDestroy(kernel_start));
    CUDA_CHECK(cudaEventDestroy(kernel_stop));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    free(h_A);
    free(h_B);
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
