#pragma once
#include <torch/extension.h>
namespace c10::cuda {
struct CUDAGuard {              // the tensor's device, and back
    int before = -1;
    explicit CUDAGuard(int device) {
        int now = -1;
        cudaGetDevice(&now);
        if (now != device) { before = now; cudaSetDevice(device); }
    }
    ~CUDAGuard() { if (before >= 0) cudaSetDevice(before); }
    CUDAGuard(const CUDAGuard&) = delete;
};
}
