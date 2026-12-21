#pragma once

// 每轮返回写入 output 的部分和数量，必须小于 n（n > 1）。
// input 只读，output 容量为 ceil(n / block)，使用默认流。
int launch_reduce(float *input, float *output, int n, int block);
