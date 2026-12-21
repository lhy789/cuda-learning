#include "reduce.cuh"
#include <cuda_runtime.h>
#include <charconv>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

int positive(const char *s) {
    int value;
    auto end = s + strlen(s);
    auto result = std::from_chars(s, end, value);
    return result.ec == std::errc{} && result.ptr == end && value > 0 ? value : 0;
}

// 交替使用两个临时缓冲区，保留原始输入供多次测量。
float *reduce_all(float *input, float *a, float *b, int n, int block) {
    float *out = a;
    while (n > 1) {
        int count = launch_reduce(input, out, n, block);
        CHECK(cudaGetLastError());
        if (count <= 0 || count > 1 + (n - 1) / block) {
            fprintf(stderr, "Invalid output count %d for n=%d\n", count, n);
            exit(1);
        }
        n = count;
        input = out;
        out = out == a ? b : a;
    }
    return input;
}

bool verify(const char *stage, float *result, int n, double expected) {
    float actual;
    CHECK(cudaMemcpy(&actual, result, sizeof(float), cudaMemcpyDeviceToHost));
    double error = std::abs(actual - expected);
    bool ok = error <= 1e-5 * std::abs(expected) + 1e-5;
    printf("[%s] %s N=%d CPU=%.10g GPU=%.10g abs_error=%.6g\n",
           ok ? "PASS" : "FAIL", stage, n, expected, actual, error);
    return ok;
}

int main(int argc, char **argv) {
    int n = argc > 1 ? positive(argv[1]) : 1 << 27;
    int block = argc > 2 ? positive(argv[2]) : 256;
    int repeats = argc > 3 ? positive(argv[3]) : 50;
    if (argc > 4 || !n || !repeats || block < 2 || block > 1024 || (block & (block - 1))) {
        fprintf(stderr, "Usage: %s [N] [block: power of 2, 2..1024] [repeats]\n", argv[0]);
        return 2;
    }

    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("%s | %s | N=%d (%.3f MiB) block=%d warmup=5 repeats=%d\n",
           VERSION_NAME, prop.name, n, n * sizeof(float) / 1048576., block, repeats);

    int capacity = std::max(n, block * block + 1);
    size_t scratch = (1 + (capacity - 1) / block) * sizeof(float);
    float *input, *a, *b;
    CHECK(cudaMalloc(&input, capacity * sizeof(float)));
    CHECK(cudaMalloc(&a, scratch));
    CHECK(cudaMalloc(&b, scratch));

    // 小整数可精确求和，方便发现漏读尾部或重复累加。
    std::vector<float> data(capacity);
    bool passed = true;
    for (int size : {1, 2, block - 1, block, block + 1, block * block + 1}) {
        double expected = 0;
        for (int i = 0; i < size; ++i) {
            data[i] = i == size - 1 ? 17 : i % 7 - 3;
            expected += data[i];
        }
        CHECK(cudaMemcpy(input, data.data(), size * sizeof(float), cudaMemcpyHostToDevice));
        passed &= verify("boundary", reduce_all(input, a, b, size, block), size, expected);
    }

    std::mt19937 rng(42);
    double expected = 0;
    for (int i = 0; i < n; ++i) {
        data[i] = (rng() >> 8) * 0x1p-24f;
        expected += data[i];
    }
    CHECK(cudaMemcpy(input, data.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    float *result = nullptr;
    for (int i = 0; i < 5; ++i) result = reduce_all(input, a, b, n, block);
    passed &= verify("warmup", result, n, expected);
    if (!passed) return 1;

    if (n > 1) {
        cudaEvent_t start, stop;
        CHECK(cudaEventCreate(&start));
        CHECK(cudaEventCreate(&stop));
        CHECK(cudaEventRecord(start));
        for (int i = 0; i < repeats; ++i) result = reduce_all(input, a, b, n, block);
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        float ms;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        if (!verify("timed", result, n, expected)) return 1;
        ms /= repeats;
        printf("Mean %.6f ms | Effective bandwidth %.2f GB/s\n",
               ms, n * sizeof(float) / (ms * 1e6));
        CHECK(cudaEventDestroy(start));
        CHECK(cudaEventDestroy(stop));
    }
    CHECK(cudaFree(b));
    CHECK(cudaFree(a));
    CHECK(cudaFree(input));
}
