// A stand-in for PyTorch's header (BUILD_LOG Step 116): just what our .cu files use of it. Compiled against this, the kernels are one
// file for every PyTorch and Python version. The tensors come from ember/gpu/q4_marlin.py as plain structs, the stream as a number.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>

struct EmberTensor {            // nine numbers of 8 bytes, as _args in ember/gpu/q4_marlin.py writes them
    void* data;
    int64_t dim, type, device, contiguous;      // device: -1 = the CPU
    int64_t size[4];
};

namespace ember {
inline thread_local cudaStream_t stream = nullptr;
inline thread_local char error[256] = "";

struct Failed {};
template <class... T>
[[noreturn]] void fail(const char* file, int line, const T&... what) {
    const char* name = std::strrchr(file, '/');
    int n = std::snprintf(error, sizeof error, "%s:%d: ", name ? name + 1 : file, line);
    auto add = [&](const auto& v) {
        if (n >= (int)sizeof error) return;
        if constexpr (std::is_arithmetic_v<std::decay_t<decltype(v)>>) n += std::snprintf(error + n, sizeof error - n, "%lld", (long long)v);
        else n += std::snprintf(error + n, sizeof error - n, "%s", v);
    };
    (add(what), ...);
    throw Failed{};
}
}  // namespace ember
#define TORCH_CHECK(ok, ...) do { if (!(ok)) ember::fail(__FILE__, __LINE__, __VA_ARGS__); } while (0)

namespace torch {
enum Type : int32_t { kBFloat16, kFloat32, kInt64, kOther };

struct Tensor {
    EmberTensor t{};
    bool is_cuda() const { return t.device >= 0; }
    Type scalar_type() const { return (Type)t.type; }
    bool is_contiguous() const { return t.contiguous; }
    int64_t dim() const { return t.dim; }
    int64_t size(int64_t i) const { return t.size[i < 0 ? i + t.dim : i]; }
    int64_t numel() const { int64_t n = 1; for (int i = 0; i < t.dim; ++i) n *= t.size[i]; return n; }
    int device() const { return t.device; }
    void* data_ptr() const { return t.data; }
    template <class T> T* data_ptr() const { return static_cast<T*>(t.data); }
};
}  // namespace torch

namespace c10 {
template <class T>
struct optional {
    T value_{};
    bool has = false;
    optional() = default;
    optional(const T& v) : value_(v), has(true) {}
    bool has_value() const { return has; }
    explicit operator bool() const { return has; }
    const T& value() const { return value_; }
    const T& operator*() const { return value_; }
    const T* operator->() const { return &value_; }
};
}  // namespace c10

// The .cu file's list for Python is not needed here: exports.cu is the list.
struct EmberModule { template <class... T> void def(T&&...) {} };
#define PYBIND11_MODULE(name, m) [[maybe_unused]] static void ember_not_used(EmberModule& m)
