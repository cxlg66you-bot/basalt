// src/models/dory2/kernels/loop_ops.hpp - see loop_ops.cu: the elementwise steps around a conditioned sublayer and a loop.
//
// Rows are [rows][n] f32; vectors are [n] f32, one value a channel, constant for a (loops, loop) pair. A value depends
// on its own row alone, so the bits are the same for any split of the rows into calls.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::dory2 {

/// x = scale * x + shift; act (optional) gets bf16(x).
void cond_affine(float* x, const float* scale, const float* shift, int rows, int n, cudaStream_t stream,
                 uint16_t* act = nullptr);

/// x = v * x; act (optional) gets bf16(x).
void mul_rows(float* x, const float* v, int rows, int n, cudaStream_t stream, uint16_t* act = nullptr);

/// x = max(x, 0)^2 (unless write_fp32 is false, when only act is written); act (optional) gets bf16(x).
void relu_squared(float* x, int rows, int n, cudaStream_t stream, uint16_t* act = nullptr, bool write_fp32 = true);

/// x = x + gate * y; a null gate is 1.
void gated_add(float* x, const float* y, const float* gate, int rows, int n, cudaStream_t stream);

/// out = a + b; act (optional) gets bf16(out).
void add_rows(const float* a, const float* b, float* out, int rows, int n, cudaStream_t stream,
              uint16_t* act = nullptr);

/// out1 = out2 = a + b (avoids a D2D copy for loop 0's loop_in and x).
void add_rows_dup(const float* a, const float* b, float* out1, float* out2, int rows, int n, cudaStream_t stream);

/// out = scale * normed + shift + mix * input; a null mix leaves the last term out. `normed` is the RMS norm of the loop's
/// input, `input` the input block's output; out may be `normed`.
void loop_entry(const float* normed, const float* input, const float* scale, const float* shift, const float* mix,
                float* out, int rows, int n, cudaStream_t stream);

/// Fused rms_norm(loop_in, entry_norm, eps) -> loop_entry into out.
void loop_entry_norm(const float* loop_in, const float* input, const float* entry_norm, const float* scale,
                     const float* shift, const float* mix, float eps, float* out, int rows, int n, cudaStream_t stream);

/// state = init_state + exit * (sigmoid(logits) * alpha * (x - init_state)). init_state may alias state.
void loop_exit(float* state, const float* x, const float* logits, const float* alpha, const float* exit, int rows, int n,
               cudaStream_t stream, const float* init_state = nullptr);

/// Fused rms_norm(x, norm_w, eps) -> (optional) scale * y + shift -> out_y (f32) and act (bf16).
void rms_norm_cond_pack(const float* x, const float* norm_w, const float* scale, const float* shift, float eps, int rows,
                        int n, float* out_y, uint16_t* act, cudaStream_t stream);

/// Fused previous-sublayer residual add (x += prev_gate * prev_y, null prev_gate = 1) + next-sublayer
/// rms_norm(x, next_norm, eps) + (optional) scale * y + shift -> next_y (f32) and act (bf16).
/// prev_y may alias next_y (each row is held in registers across the reduction when n == 3072).
void gated_add_rms_norm_cond(float* x, const float* prev_y, const float* prev_gate, const float* next_norm,
                             const float* scale, const float* shift, float eps, int rows, int n, float* next_y,
                             uint16_t* act, cudaStream_t stream);

}  // namespace basalt::models::dory2
