// include/basalt/models/qwen4exp/kernels/i8p_head.hpp - the int8 output head held as bit planes (i8p.cuh), its exact
// kernels and its two-stage verify head.
//
// The head is the pack's row-scaled int8 head (W8A8): a logit is (float) sum_k q[k] x[k] * s_x * s_row, the int32 sum
// exact, with x a column of the window's int8 activations (w8a8_quantize).  Every kernel here forms that sum exactly
// and applies prefill/i8_gemm's epilogue, so a logit is the same bits as the int8 head's.
//
// The two-stage head reads the top six bits of every code.  With u = q + 128 and the low two bits l in [0, 3] unknown,
// sum q x = 4 sum (u >> 2) x + sum l x - 128 sum x, and sum l x lies in [3 sum_{x<0} x, 3 sum_{x>0} x]: an exact
// integer interval for the sum, so (the epilogue being monotone in the sum) an exact interval for the logit.  A lower
// bound of the K-th largest lower edge is the column's threshold; the rows whose upper edge reaches it are scored
// exactly.  Every row of the exact top K is among them, so the K largest entries of the column, their order and their
// values are the exact head's; every other entry holds its upper edge, below the threshold and so below all K of them.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

/// The width the planes are built for (i8p::kIn).
bool i8p_supported(int n_in);
/// The int8 plane of n rows (codes [n][n_in], then the row scales) rewritten as bit planes, in place: the scales stay.
void i8p_pack(void* plane, int n_in, int64_t n, void* stream);
/// Every row exact: y[t * n_out + r] = row r . column t of the activations w8a8_quantize rounded for `x_key`.
void i8p_head(const void* planes, int n_in, int n_out, const void* x_key, int ncols, float* y, void* stream);
/// Exact head over the first `n_rows` rows of an `n_out`-row plane (`y[t * ld_y + r]`).
void i8p_head_slice(const void* planes, int n_in, int n_out, int n_rows, const void* x_key, int ncols, float* y,
                    int ld_y, void* stream);
/// The rows ids[0, n_rows) of the head (a negative id reads row 0): y[t * n_rows + i] = row ids[i] . column t, the
/// same bits, at most 8 columns.
void i8p_head_rows(const void* planes, int n_in, int n_out, const int32_t* ids, int n_rows, const void* x_key, int ncols,
                   float* y, void* stream);
/// Column t scores its own list ids[t * n_rows + i] (a negative id reads row 0): y[t * n_rows + i] is that row of
/// column t, the same bits as i8p_head_rows on that column alone. 1..8 columns.
void i8p_head_rows_cols(const void* planes, int n_in, int n_out, const int32_t* ids, int n_rows, const void* x_key,
                        int ncols, float* y, void* stream);
/// One list shared by every column plus one list per column, in one launch (the QSP bridge's core and dynamic
/// clusters): y_core[t * ld_core + i] and y_dyn[t * ld_dyn + i] hold the same bits as i8p_head_rows over core_ids and
/// i8p_head_rows_cols over dyn_ids[t * n_dyn + i] from the same plane.
void i8p_head_rows_core_dyn(const void* planes, int n_in, int n_out, const int32_t* core_ids, int n_core,
                            const int32_t* dyn_ids, int n_dyn, const void* x_key, int ncols, float* y_core, int ld_core,
                            float* y_dyn, int ld_dyn, void* stream);
/// i8p_head_rows from BF16 rows ([ncols][n_in] uint16 pairs): the activation plane is rounded to the same bits as
/// w8a8_quantize on the widened rows, inside the kernel (the tail's candidate rescore, no f32 copy or quantize launch).
void i8p_head_rows_bf16(const void* planes, int n_in, int n_out, const int32_t* ids, int n_rows, const uint16_t* x_bf16,
                        int ncols, float* y, void* stream);
/// i8p_head_rows_bf16 on the BF16 sum bf16(a + b) ([ncols][n_in] each): the tail's add and candidate rescore in one
/// launch, the same bits as d2_add_bf16 into a bf16 row then i8p_head_rows_bf16.
void i8p_head_rows_add_bf16(const void* planes, int n_in, int n_out, const int32_t* ids, int n_rows,
                            const uint16_t* a_bf16, const uint16_t* b_bf16, int ncols, float* y, void* stream);
/// The screened head's approximate logits alone (no exact pass): y[t * ld + i] is the midpoint of column t's lower
/// and upper edge at row i (the 6-bit planes read as i8p_vhead's screen reads them), a shortlist the tail rescores
/// exactly.  One pass over 3/4 of the head's weight bytes.
void i8p_screen_scores(const void* planes, int n_in, int n_out, const void* x_key, int ncols, float* y, int ld,
                       void* stream);

/// The two-stage head over 1..i8p_vhead_columns() columns.  `k` (device): the exact list's length, 1..kI8pKeepMax for
/// the verify window's sampler (the kernel keeps up to kI8pVheadListMax, the drafter's pass-1 shortlist); 0 scores every
/// row exactly.  `scratch`: i8p_vhead_scratch_bytes(), zeroed once before first use (each call leaves it zeroed).
/// The K largest entries of every column, their order and bits are the exact head's for any K <= the list's length.
size_t i8p_vhead_scratch_bytes();
int i8p_vhead_columns();
void i8p_vhead(const void* planes, int n_in, int n_out, const void* x_key, int ncols, float* y, const int* k,
               void* scratch, void* stream);
/// Screened two-stage head over the first `n_rows` rows of an `n_out`-row plane (`y[t * ld_y + r]`).
void i8p_vhead_slice(const void* planes, int n_in, int n_out, int n_rows, const void* x_key, int ncols, float* y,
                     int ld_y, const int* k, void* scratch, void* stream);
/// The widest exact list the two-stage head's sampler use keeps (the verify window), and the widest it keeps at all.
constexpr int kI8pKeepMax = 64;
constexpr int kI8pVheadListMax = 1024;

}  // namespace basalt::kernels
