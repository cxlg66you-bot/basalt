#pragma once
#include "basalt/kernels/cpu/fitq2_basalt_kernels.cuh"
#include <cuda_runtime.h>

namespace basalt_fitq2 {
void run_grouped(int width, int hidden, const void* descs, const int32_t* ids, const unsigned long long* ptrs,
                 const int32_t* starts, const int32_t* groups, const int32_t* dst, const int32_t* tok,
                 int max_groups, int pairs, const float* x, void* scratch, float* out, cudaStream_t stream, float cap);
void unpack(int u, int v, int width, int hidden, const void* const* blobs, uint16_t* const* up, uint16_t* const* down,
            int count, cudaStream_t stream);
size_t scratch_bytes(int cap, int width, int hidden);
}
