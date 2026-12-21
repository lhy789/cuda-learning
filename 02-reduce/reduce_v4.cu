#include "reduce.cuh"

// V4 展开最后一个 Warp

// __device__ void warpReduce(volatile float *smem) {
//     int tid = threadIdx.x;
//     if (tid < 32) {
//         smem[tid] += smem[tid + 32];
//         smem[tid] += smem[tid + 16];
//         smem[tid] += smem[tid + 8];
//         smem[tid] += smem[tid + 4];
//         smem[tid] += smem[tid + 2];
//         smem[tid] += smem[tid + 1];
//     }
// }
// 要考虑Independent Thread Scheduling（独立线程调度）。
__device__ void warpReduce(volatile float *smem) {
    int tid = threadIdx.x;
    if (tid < 32) {
        smem[tid] += smem[tid + 32];
        __syncwarp();

        if (tid < 16) smem[tid] += smem[tid + 16];
        __syncwarp();

        if (tid < 8) smem[tid] += smem[tid + 8];
        __syncwarp();

        if (tid < 4) smem[tid] += smem[tid + 4];
        __syncwarp();

        if (tid < 2) smem[tid] += smem[tid + 2];
        __syncwarp();

        if (tid < 1) smem[tid] += smem[tid + 1];
    }
}

__global__ void reduce_v4(float *input, float *output, int n) {
    extern __shared__ float smem[];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x * 2 + threadIdx.x;

    // 将全局内存数据加载到共享内存, 并且边加载边计算
    float val = 0.0f;
    if (idx < n) val += input[idx];
    if (idx + blockDim.x < n) val += input[idx + blockDim.x];
    smem[tid] = val;
    __syncthreads();

    for (int i = blockDim.x / 2; i > 32; i >>= 1) {
        if (tid < i) smem[tid] += smem[tid + i];
        __syncthreads();
    }
    // 当 step <= 32 时只剩 1 个 Warp 在工作，可以直接展开循环，省去 __syncthreads() 的同步开销：
    warpReduce(smem);

    if (tid == 0) {
        output[blockIdx.x] = smem[0];
    }
}

int launch_reduce(float *input, float *output, int n, int block) {
    int grid = 1 + (n - 1) / (2 * block);
    reduce_v4<<<grid, block, block * sizeof(float)>>>(input, output, n);
    return grid;
}
