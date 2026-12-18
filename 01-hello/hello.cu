#include <cstdio>
#include <cuda_runtime.h>

__global__ void hello()
{
    printf("Hello GPU, block: %d, thread: %d\n",
           blockIdx.x,
           threadIdx.x);
}


int main()
{
    printf("Hello CPU\n");

    hello<<<2, 4>>>();

    cudaError_t err = cudaDeviceSynchronize();

    if (err != cudaSuccess)
    {
        fprintf(stderr, "CUDA Error: %s\n",
                cudaGetErrorString(err));
        return 1;
    }

    return 0;
}