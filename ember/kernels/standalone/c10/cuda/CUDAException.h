#pragma once
#include <torch/extension.h>
#define C10_CUDA_KERNEL_LAUNCH_CHECK() \
    do { cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) ember::fail(__FILE__, __LINE__, "CUDA: ", cudaGetErrorString(e)); } while (0)
#define C10_CUDA_CHECK(call) \
    do { cudaError_t e = (call); if (e != cudaSuccess) ember::fail(__FILE__, __LINE__, "CUDA: ", cudaGetErrorString(e)); } while (0)
