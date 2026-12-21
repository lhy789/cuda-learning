#include "reduce.cuh"

// V3 解决idle线程
__global__ void reduce_v3(float *input, float *output, int n) {
    extern __shared__ float smem[];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x * 2 + threadIdx.x;

    // 将全局内存数据加载到共享内存, 并且边加载边计算
    float val = 0.0f;
    if (idx < n) val += input[idx];
    if (idx + blockDim.x < n) val += input[idx + blockDim.x];
    smem[tid] = val;
    __syncthreads();

    for (int i = blockDim.x / 2; i > 0; i >>= 1) {
        if (tid < i) smem[tid] += smem[tid + i];
        __syncthreads();
    }
    if (tid == 0) {
        output[blockIdx.x] = smem[0];
    }
}

int launch_reduce(float *input, float *output, int n, int block) {
    int grid = 1 + (n - 1) / (2 * block);
    reduce_v3<<<grid, block, block * sizeof(float)>>>(input, output, n);
    return grid;
}

// V3：First Add During Load

// 每个线程加载两个相距 blockDim.x 的元素，在寄存器中完成第一次加法，
// 再将结果写入共享内存。保持合并访存的同时，将 Block 数量减半，
// 减少共享内存访问、线程同步以及调度开销，从而提升有效显存带宽。
// 用一次线程私有的寄存器加法，换取整个 Grid 中一半的 Block 规约工作量。