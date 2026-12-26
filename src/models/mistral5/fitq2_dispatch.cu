#include "models/mistral5/fitq2_dispatch.hpp"
#include <stdexcept>

namespace basalt_fitq2 {
static void checked(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

void run_grouped(int width, int hidden, const void* descs, const int32_t* ids, const unsigned long long* ptrs,
                 const int32_t* starts, const int32_t* groups, const int32_t* dst, const int32_t* tok,
                 int max_groups, int pairs, const float* x, void* scratch, float* out, cudaStream_t stream, float cap) {
    checked(launch_fitq2_expert_grouped_gateless_v8_dev(width, hidden, static_cast<const Fitq2GatelessDesc*>(descs),
            ids, ptrs, starts, groups, dst, tok, max_groups, pairs, x, scratch, out, stream, 0, cap));
}

size_t scratch_bytes(int cap, int width, int hidden) {
    return fitq2_grouped_scratch_bytes(cap, width, hidden);
}

void unpack(int u, int v, int width, int hidden, const void* const* blobs, uint16_t* const* up, uint16_t* const* down,
            int count, cudaStream_t stream) {
    const auto desc = make_gateless_desc(u, v, width, hidden);
    const size_t tail = desc.tail_off;
    const size_t down_tail = tail + 2 * width + 6 * hidden;
    checked(launch_fitq2_dequant_mat_f16_multi(u, width, hidden, 0, tail, tail + 2 * width,
            tail + 2 * (width + hidden), blobs, up, count, stream));
    checked(launch_fitq2_dequant_mat_f16_multi(v, hidden, width, desc.down_off, down_tail, down_tail + 2 * hidden,
            down_tail + 2 * (width + hidden), blobs, down, count, stream));
}
}
