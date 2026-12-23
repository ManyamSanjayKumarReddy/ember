// The kernels as plain C functions (BUILD_LOG Step 116). Each returns null, or what went wrong.
#include <torch/extension.h>

using torch::Tensor;
void mm(Tensor x, Tensor xsum, Tensor wp, Tensor sp, c10::optional<Tensor> bias, Tensor out, int64_t cfg, int64_t split);
void mx_mm(Tensor x, Tensor q, Tensor e, Tensor b, Tensor y, Tensor tiles, Tensor from, Tensor to, Tensor p, double limit, int64_t cfg, bool glu);
void mx_mv(Tensor x, Tensor q, Tensor e, Tensor b, Tensor y, Tensor experts, Tensor p, double limit, int64_t top_k, bool glu);
void mx_sort(Tensor which, Tensor order, Tensor token, Tensor counts, Tensor first, int64_t top_k);

namespace {
template <class F>
const char* run(void* stream, F f) {
    ember::stream = static_cast<cudaStream_t>(stream);
    try { f(); } catch (const ember::Failed&) { return ember::error; }
    return nullptr;
}
Tensor of(const EmberTensor& t) { return Tensor{t}; }
}  // namespace

#define API extern "C" __attribute__((visibility("default"))) const char*

// t: the tensor arguments in order; mm's bias may have no data
API ember_mm(void* stream, const EmberTensor* t, int64_t cfg, int64_t split) {
    return run(stream, [&] {
        mm(of(t[0]), of(t[1]), of(t[2]), of(t[3]), t[4].data ? c10::optional<Tensor>(of(t[4])) : c10::optional<Tensor>(), of(t[5]), cfg, split);
    });
}
API ember_mx_mm(void* stream, const EmberTensor* t, double limit, int64_t cfg, int32_t glu) {
    return run(stream, [&] { mx_mm(of(t[0]), of(t[1]), of(t[2]), of(t[3]), of(t[4]), of(t[5]), of(t[6]), of(t[7]), of(t[8]), limit, cfg, glu); });
}
API ember_mx_mv(void* stream, const EmberTensor* t, double limit, int64_t top_k, int32_t glu) {
    return run(stream, [&] { mx_mv(of(t[0]), of(t[1]), of(t[2]), of(t[3]), of(t[4]), of(t[5]), of(t[6]), limit, top_k, glu); });
}
API ember_mx_sort(void* stream, const EmberTensor* t, int64_t top_k) {
    return run(stream, [&] { mx_sort(of(t[0]), of(t[1]), of(t[2]), of(t[3]), of(t[4]), top_k); });
}
