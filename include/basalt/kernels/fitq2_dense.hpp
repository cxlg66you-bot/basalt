#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace basalt::kernels::fitq2_dense {

void ensure_scratch(int device, int max_rows, int max_k, int max_n, int max_split_k);
void gemm_bf16_f32(const void* packed_mat, int basalt_type, int64_t rows, int64_t cols,
                   const uint16_t* x_bf16, int T, float* y, cudaStream_t stream, int split_k = 0);
void gemm_f32(const void* packed_mat, int basalt_type, int64_t rows, int64_t cols,
              const float* x, int T, float* y, cudaStream_t stream, int split_k = 0);

}  // namespace basalt::kernels::fitq2_dense
