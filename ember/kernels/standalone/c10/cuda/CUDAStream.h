#pragma once
#include <torch/extension.h>
namespace c10::cuda {
inline cudaStream_t getCurrentCUDAStream() { return ember::stream; }
}
