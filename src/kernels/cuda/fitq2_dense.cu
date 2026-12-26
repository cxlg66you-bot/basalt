#include "basalt/kernels/fitq2_dense.hpp"
#include "basalt/kernels/cpu/fitq2_cpu.hpp"
#include "basalt/kernels/cpu/fitq2_fast_launch.cuh"

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <stdexcept>
#include <string>

namespace basalt::kernels::fitq2_dense {

void ensure_scratch(int device, int max_rows, int max_k, int max_n, int max_split_k) {
    fitq2_fast::ensure_scratch(device, max_rows, max_k, max_n, std::max(max_split_k, 16));
}

template <typename InT>
static void gemm_impl(const void* packed_mat, int basalt_type, int64_t rows, int64_t cols,
                      const InT* x, int T, float* y, cudaStream_t stream, int split_k) {
    if (T <= 0) return;
    if (!kernels::cpu::fitq2_supported(basalt_type)) {
        throw std::runtime_error("fitq2_dense: unsupported type " + std::to_string(basalt_type));
    }
    const int idx = basalt_type - kernels::cpu::kFitq2TypeBase;
    const fitq2::CodeMeta meta = fitq2::kCodeTable[idx];
    const int32_t cid = meta.code_id;
    const float unit = fitq2::bits_to_f32(meta.unit_bits);

    const int64_t N = rows;
    const int64_t K = cols;
    const int64_t M = T;
    if ((N % 128) != 0 || (K % 128) != 0) {
        throw std::runtime_error("fitq2_dense: N and K must be multiples of 128");
    }

    const uint8_t* base = static_cast<const uint8_t*>(packed_mat);
    const uint64_t tb = kernels::cpu::fitq2_trellis_bytes(basalt_type, K, N);
    const uint32_t* trellis_u32 = (cid == fitq2::CODE_PLAIN8) ? nullptr : reinterpret_cast<const uint32_t*>(base);
    const uint8_t* plain8_u8 = (cid == fitq2::CODE_PLAIN8) ? base : nullptr;
    const __half* suh_ptr = reinterpret_cast<const __half*>(base + tb);
    const __half* svh_ptr = reinterpret_cast<const __half*>(base + tb + 2u * (uint64_t) K);
    const float* srow_ptr = reinterpret_cast<const float*>(base + tb + 2u * (uint64_t) (K + N));

    int dev = 0;
    cudaGetDevice(&dev);
    fitq2_fast::launch_linear_fast<InT, float, __half>(
        dev, cid, unit, trellis_u32, plain8_u8,
        x, suh_ptr, svh_ptr, srow_ptr, y,
        M, N, K, split_k, stream);
}

void gemm_f32(const void* packed_mat, int basalt_type, int64_t rows, int64_t cols,
              const float* x, int T, float* y, cudaStream_t stream, int split_k) {
    gemm_impl<float>(packed_mat, basalt_type, rows, cols, x, T, y, stream, split_k);
}

void gemm_bf16_f32(const void* packed_mat, int basalt_type, int64_t rows, int64_t cols,
                   const uint16_t* x_bf16, int T, float* y, cudaStream_t stream, int split_k) {
    gemm_impl<__nv_bfloat16>(packed_mat, basalt_type, rows, cols, reinterpret_cast<const __nv_bfloat16*>(x_bf16), T, y, stream, split_k);
}

}  // namespace basalt::kernels::fitq2_dense
