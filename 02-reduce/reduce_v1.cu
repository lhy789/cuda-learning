#include "reduce.cuh"

// V1 消除 warp Divergence
__global__ void reduce_v1(float *input, float *output, int n) {
    extern __shared__ float smem[];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // 将全局内存数据加载到共享内存
    smem[tid] = (idx < n) ? input[idx] : 0.f;
    __syncthreads();

    for (int i = 1; i < blockDim.x; i *= 2) {
        int index = 2 * tid * i;
        if (index < blockDim.x) {
            smem[index] += smem[index + i];
        }
        __syncthreads();
    }
    if (tid == 0) {
        output[blockIdx.x] = smem[0];
    }
}

int launch_reduce(float *input, float *output, int n, int block) {
    int grid = 1 + (n - 1) / block;
    reduce_v1<<<grid, block, block * sizeof(float)>>>(input, output, n);
    return grid;
}
