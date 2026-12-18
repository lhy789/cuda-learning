#include <cstdio>
#include <cuda_runtime.h>

__global__ void warpShuffleTest()
{
    int lane = threadIdx.x % warpSize;

    // Warp 中全部32个线程参与
    constexpr unsigned int MASK = 0xffffffff;

    // 每个线程拥有自己的数据
    int val = lane + 1;

    // 1. Warp 内广播：读取 Lane 0 的数据
    int broadcast = __shfl_sync(MASK, val, 0);

    // 2. 读取下一个 Lane 的数据
    int neighbor = __shfl_down_sync(MASK, val, 1);

    printf("Lane: %2d | val: %2d | broadcast: %2d | neighbor: %2d\n",
           lane, val, broadcast, neighbor);

    // 3. Warp 内规约求和
    int sum = val;

    for (int offset = 16; offset > 0; offset >>= 1)
    {
        sum += __shfl_down_sync(MASK, sum, offset);

        // 观察 Lane 0 的计算过程
        if (lane == 0)
        {
            printf("Reduce: offset = %2d, sum = %d\n",
                   offset, sum);
        }
    }

    // Lane 0 保存最终规约结果
    if (lane == 0)
    {
        printf("Warp Reduce Sum = %d\n", sum);
    }

    // 4. 将最终求和结果广播给所有线程
    int total = __shfl_sync(MASK, sum, 0);

    // 在 Lane 31 上打印接收到的总和
    if (lane == 31)
    {
        printf("Lane 31 received total = %d\n", total);
    }
}

int main()
{
    // 启动一个 Block，包含一个完整 Warp
    warpShuffleTest<<<1, 32>>>();

    cudaError_t err = cudaDeviceSynchronize();

    if (err != cudaSuccess)
    {
        fprintf(stderr, "CUDA Error: %s\n",
                cudaGetErrorString(err));
        return 1;
    }

    return 0;
}