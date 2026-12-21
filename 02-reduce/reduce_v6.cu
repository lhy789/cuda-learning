// #include "reduce.cuh"

// // v6 使用Warp Shuffle 原语

// __global__ void reduce_v6(float *input, float *output, int n) {
//     __shared__ float smem[32];

//     int tid = threadIdx.x;
//     int gid = blockDim.x * blockIdx.x * 2 + threadIdx.x;

//     int warpid = tid / 32;
//     int laneid = tid % 32;

//     float val = 0.0f;
//     if (gid < n) val += input[gid];
//     if (gid + blockDim.x < n) val += input[gid + blockDim.x];

//     for (int i = 16; i > 0; i >>= 1) {
//         val += __shfl_down_sync(0xffffffff, val, i);
//     }

//     if (laneid == 0) {
//         smem[warpid] = val;
//     }

//     __syncthreads();

//     int warpCount = blockDim.x / 32;
//     if (warpid == 0) {
//         val = laneid < warpCount ? smem[laneid] : 0.0f;
//         for (int i = 16; i > 0; i >>= 1) {
//             val += __shfl_down_sync(0xffffffff, val, i);
//         }
//     }
//     if (tid == 0) {
//         output[blockIdx.x] = val;
//     }
// }

// int launch_reduce(float *input, float *output, int n, int block) {
//     int grid = 1 + (n - 1) / (2 * block);
//     reduce_v6<<<grid, block>>>(input, output, n);
//     return grid;
// }

#include "reduce.cuh"

// v6 使用Warp Shuffle 原语

__global__ void reduce_v6(float *input, float *output, int n) {
    extern __shared__ float smem[];

    int tid = threadIdx.x;
    int gid = blockDim.x * blockIdx.x * 2 + threadIdx.x;

    int warpid = tid / 32;
    int laneid = tid % 32;

    float val = 0.0f;
    if (gid < n) val += input[gid];
    if (gid + blockDim.x < n) val += input[gid + blockDim.x];

    for (int i = 16; i > 0; i >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, i);
    }

    if (laneid == 0) {
        smem[warpid] = val;
    }

    __syncthreads();

    int warpCount = blockDim.x / 32;
    if (warpid == 0) {
        val = laneid < warpCount ? smem[laneid] : 0.0f;
        for (int i = 16; i > 0; i >>= 1) {
            val += __shfl_down_sync(0xffffffff, val, i);
        }
    }
    if (tid == 0) {
        output[blockIdx.x] = val;
    }
}

int launch_reduce(float *input, float *output, int n, int block) {
    int grid = 1 + (n - 1) / (2 * block);
    reduce_v6<<<grid, block, block * sizeof(float)>>>(input, output, n);
    return grid;
}