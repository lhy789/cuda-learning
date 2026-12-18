#include <cstdio>
#include <cstdlib>

#include <cuda_runtime.h>

__global__ void vectoradd(const float *a, const float *b, float *c, int N) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id < N) {
        c[id] = a[id] + b[id];
    }
}

int main() {
    int N = 1 << 20;

    size_t size = N * sizeof(float);

    float *h_a = (float *)malloc(size);
    float *h_b = (float *)malloc(size);
    float *h_c = (float *)malloc(size);
    for (int i = 0; i < N; i++) {
        h_a[i] = i / 2.0f;
        h_b[i] = i / 3.0f;
    }

    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, size);
    cudaMalloc(&d_b, size);
    cudaMalloc(&d_c, size);

    // 传数据到设备中
    cudaMemcpy(d_a, h_a, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, size, cudaMemcpyHostToDevice);

    int blockSize = 256;
    int gridSize = (N + blockSize - 1) / blockSize;

    vectoradd<<<gridSize, blockSize>>>(d_a, d_b, d_c, N);

    // 从设备中传到主机上
    cudaMemcpy(h_c, d_c, size, cudaMemcpyDeviceToHost);

    // 验证
    int flag = 0;
    for (int i = 0; i < N; i++) {
        if (fabs(h_c[i] - (h_a[i] + h_b[i])) > 1e-6) {
            printf("位置%d计算出错\n", i);
            flag = 1;
        }
    }
    if (flag == 0) {
        printf("计算正确\n");
    }

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    free(h_a);
    free(h_b);
    free(h_c);

    return 0;
}