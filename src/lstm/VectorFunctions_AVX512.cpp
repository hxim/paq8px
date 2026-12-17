#include "VectorFunctions_AVX512.hpp"

#ifdef X64_SIMD_AVAILABLE

#if (defined(__GNUC__) || defined(__clang__))
#define AVX512_TARGET __attribute__((target("avx512f")))
#else
#define AVX512_TARGET
#endif

// Static helper functions

// Lane mask for the next (up to) 16 floats when `remaining` floats are left.
// Lengths in the LSTM are multiples of 8, so the last block may be half full.
static inline __mmask16 tail_mask(size_t remaining) {
  return remaining >= 16 ? __mmask16(0xFFFF) : __mmask16((1u << remaining) - 1u);
}

// Same reduction as horizontal_sum() in VectorFunctions_AVX2.cpp.
AVX512_TARGET
static inline float horizontal_sum(__m256 sum_vec) {
  __m128 sum_high = _mm256_extractf128_ps(sum_vec, 1);
  __m128 sum_low = _mm256_castps256_ps128(sum_vec);
  __m128 sum128 = _mm_add_ps(sum_low, sum_high);
  sum128 = _mm_add_ps(sum128, _mm_movehl_ps(sum128, sum128));
  sum128 = _mm_add_ss(sum128, _mm_shuffle_ps(sum128, sum128, 0x55));
  return _mm_cvtss_f32(sum128);
}

// 8 floats from `lo` in the low half and 8 floats from `hi` in the high half.
AVX512_TARGET
static inline __m512 load_pair(const float* lo, const float* hi) {
  const __m512d v = _mm512_castpd256_pd512(_mm256_castps_pd(_mm256_loadu_ps(lo)));
  return _mm512_castpd_ps(_mm512_insertf64x4(v, _mm256_castps_pd(_mm256_loadu_ps(hi)), 1));
}

// The same 8 floats in both halves.
AVX512_TARGET
static inline __m512 load_twice(const float* p) {
  return _mm512_castpd_ps(_mm512_broadcast_f64x4(_mm256_castps_pd(_mm256_loadu_ps(p))));
}

// Reduces 16 row accumulators to their 16 row sums in one register, lane k = row k.
// Each row is reduced exactly like horizontal_sum(): with s[0..7] its 8 lanes,
//   a[k] = s[k] + s[k+4], b0 = a[0] + a[2], b1 = a[1] + a[3], sum = b0 + b1
// (float addition is commutative, so the operand order inside each add does not matter).
// Expected layout: lo_e holds row e (low half) and row e+4 (high half),
//                  hi_e holds row e+8 (low half) and row e+12 (high half), e = 0..3.
AVX512_TARGET
static inline __m512 reduce_16_rows(
  __m512 lo0, __m512 lo1, __m512 lo2, __m512 lo3,
  __m512 hi0, __m512 hi1, __m512 hi2, __m512 hi3)
{
  // Step 1: per 128-bit lane, a[0..3] of one row. Lanes of p_e: rows e, e+4, e+8, e+12.
  const __m512 p0 = _mm512_add_ps(_mm512_shuffle_f32x4(lo0, hi0, _MM_SHUFFLE(2, 0, 2, 0)), _mm512_shuffle_f32x4(lo0, hi0, _MM_SHUFFLE(3, 1, 3, 1)));
  const __m512 p1 = _mm512_add_ps(_mm512_shuffle_f32x4(lo1, hi1, _MM_SHUFFLE(2, 0, 2, 0)), _mm512_shuffle_f32x4(lo1, hi1, _MM_SHUFFLE(3, 1, 3, 1)));
  const __m512 p2 = _mm512_add_ps(_mm512_shuffle_f32x4(lo2, hi2, _MM_SHUFFLE(2, 0, 2, 0)), _mm512_shuffle_f32x4(lo2, hi2, _MM_SHUFFLE(3, 1, 3, 1)));
  const __m512 p3 = _mm512_add_ps(_mm512_shuffle_f32x4(lo3, hi3, _MM_SHUFFLE(2, 0, 2, 0)), _mm512_shuffle_f32x4(lo3, hi3, _MM_SHUFFLE(3, 1, 3, 1)));

  // Step 2: per 128-bit lane, (b0, b1) of p_e's row and (b0, b1) of p_{e+1}'s row.
  const __m512 q01 = _mm512_add_ps(_mm512_shuffle_ps(p0, p1, _MM_SHUFFLE(1, 0, 1, 0)), _mm512_shuffle_ps(p0, p1, _MM_SHUFFLE(3, 2, 3, 2)));
  const __m512 q23 = _mm512_add_ps(_mm512_shuffle_ps(p2, p3, _MM_SHUFFLE(1, 0, 1, 0)), _mm512_shuffle_ps(p2, p3, _MM_SHUFFLE(3, 2, 3, 2)));

  // Step 3: b0 + b1. Element e of 128-bit lane L comes from p_e's lane L, i.e. row 4*L + e.
  return _mm512_add_ps(_mm512_shuffle_ps(q01, q23, _MM_SHUFFLE(2, 0, 2, 0)), _mm512_shuffle_ps(q01, q23, _MM_SHUFFLE(3, 1, 3, 1)));
}

// Same as VectorFunctions_AVX2::DotProduct.
AVX512_TARGET
static float dot_product_8_lanes(const float* x1, const float* x2, size_t len) {
  __m256 sum = _mm256_setzero_ps();
  for (size_t i = 0; i < len; i += 8)
    sum = _mm256_add_ps(sum, _mm256_mul_ps(_mm256_loadu_ps(x1 + i), _mm256_loadu_ps(x2 + i)));
  return horizontal_sum(sum);
}

// 16-float block access. Full blocks (Tail = false) use plain unaligned 512-bit
// loads and stores; only the last, partial block of a loop (Tail = true) is masked.
// Every kernel runs its full blocks as BLOCK<false>(..., FULL_MASK) and then, if
// floats are left, one BLOCK<true>(..., tail_mask(remaining)).
static constexpr __mmask16 FULL_MASK = 0xFFFF;

template <bool Tail>
AVX512_TARGET
static ALWAYS_INLINE __m512 load16(const float* p, __mmask16 m) {
  if constexpr (Tail)
    return _mm512_maskz_loadu_ps(m, p);
  else {
    (void)m;
    return _mm512_loadu_ps(p);
  }
}

template <bool Tail>
AVX512_TARGET
static ALWAYS_INLINE void store16(float* p, __mmask16 m, __m512 v) {
  if constexpr (Tail)
    _mm512_mask_storeu_ps(p, m, v);
  else {
    (void)m;
    _mm512_storeu_ps(p, v);
  }
}

// Kernel bodies for one 16-float block

template <bool Tail>
AVX512_TARGET
static ALWAYS_INLINE void normalize_sigmoid_block(
  float* values, float* activations_out, const float* gamma, const float* beta,
  __m512 inv_var_vec, __mmask16 m)
{
  const __m512 c_half = _mm512_set1_ps(0.5f);
  const __m512 c_27 = _mm512_set1_ps(27.0f);
  const __m512 c_9 = _mm512_set1_ps(9.0f);
  const __m512 c_clip_lower = _mm512_set1_ps(SIGMOID_CLIP_MIN);
  const __m512 c_clip_upper = _mm512_set1_ps(SIGMOID_CLIP_MAX);

  __m512 pre_activation_vec = load16<Tail>(values, m);
  pre_activation_vec = _mm512_mul_ps(pre_activation_vec, inv_var_vec);
  store16<Tail>(values, m, pre_activation_vec);

  const __m512 gamma_vec = load16<Tail>(gamma, m);
  const __m512 beta_vec = load16<Tail>(beta, m);
  __m512 x = _mm512_mul_ps(pre_activation_vec, gamma_vec);
  x = _mm512_add_ps(x, beta_vec);

  // sigmoid

  x = _mm512_max_ps(x, c_clip_lower);
  x = _mm512_min_ps(x, c_clip_upper);

  const __m512 u = _mm512_mul_ps(x, c_half);
  const __m512 u2 = _mm512_mul_ps(u, u);

  const __m512 numer = _mm512_mul_ps(u, _mm512_add_ps(c_27, u2));
  const __m512 denom = _mm512_add_ps(c_27, _mm512_mul_ps(c_9, u2));
  const __m512 tanh_val = _mm512_div_ps(numer, denom);

  // sigmoid = 0.5 * (1 + tanh) = 0.5 + 0.5*tanh
  const __m512 result = _mm512_add_ps(c_half, _mm512_mul_ps(c_half, tanh_val));

  store16<Tail>(activations_out, m, result);
}

template <bool Tail>
AVX512_TARGET
static ALWAYS_INLINE void normalize_tanh_block(
  float* values, float* activations_out, const float* gamma, const float* beta,
  __m512 inv_var_vec, __mmask16 m)
{
  const __m512 c_27 = _mm512_set1_ps(27.0f);
  const __m512 c_9 = _mm512_set1_ps(9.0f);
  const __m512 c_clip_lower = _mm512_set1_ps(TANH_CLIP_MIN);
  const __m512 c_clip_upper = _mm512_set1_ps(TANH_CLIP_MAX);

  __m512 pre_activation_vec = load16<Tail>(values, m);
  pre_activation_vec = _mm512_mul_ps(pre_activation_vec, inv_var_vec);
  store16<Tail>(values, m, pre_activation_vec);

  const __m512 gamma_vec = load16<Tail>(gamma, m);
  const __m512 beta_vec = load16<Tail>(beta, m);
  __m512 x = _mm512_mul_ps(pre_activation_vec, gamma_vec);
  x = _mm512_add_ps(x, beta_vec);

  // tanh

  x = _mm512_max_ps(x, c_clip_lower);
  x = _mm512_min_ps(x, c_clip_upper);

  const __m512 x2 = _mm512_mul_ps(x, x);
  const __m512 numer = _mm512_mul_ps(x, _mm512_add_ps(c_27, x2));
  const __m512 denom = _mm512_add_ps(c_27, _mm512_mul_ps(c_9, x2));
  const __m512 result = _mm512_div_ps(numer, denom);

  store16<Tail>(activations_out, m, result);
}

// hidden += w[0] * e0 + w[stride] * e1 + ... + w[7 * stride] * e7, added one row at a time.
template <bool Tail>
AVX512_TARGET
static ALWAYS_INLINE void accumulate_8_rows_block(
  float* hidden_ptr, const float* w, size_t stride,
  __m512 e0, __m512 e1, __m512 e2, __m512 e3,
  __m512 e4, __m512 e5, __m512 e6, __m512 e7,
  __mmask16 m)
{
  __m512 hidden = load16<Tail>(hidden_ptr, m);

  // Accumulate the 8 output_weights rows in the same order as the AVX2 version
  hidden = _mm512_add_ps(hidden, _mm512_mul_ps(load16<Tail>(w, m), e0)); w += stride;
  hidden = _mm512_add_ps(hidden, _mm512_mul_ps(load16<Tail>(w, m), e1)); w += stride;
  hidden = _mm512_add_ps(hidden, _mm512_mul_ps(load16<Tail>(w, m), e2)); w += stride;
  hidden = _mm512_add_ps(hidden, _mm512_mul_ps(load16<Tail>(w, m), e3)); w += stride;
  hidden = _mm512_add_ps(hidden, _mm512_mul_ps(load16<Tail>(w, m), e4)); w += stride;
  hidden = _mm512_add_ps(hidden, _mm512_mul_ps(load16<Tail>(w, m), e5)); w += stride;
  hidden = _mm512_add_ps(hidden, _mm512_mul_ps(load16<Tail>(w, m), e6)); w += stride;
  hidden = _mm512_add_ps(hidden, _mm512_mul_ps(load16<Tail>(w, m), e7));

  store16<Tail>(hidden_ptr, m, hidden);
}

// Pointers are already offset to the block: per-cell arrays by i, per-timestep arrays by timestep_offset + i.
template <bool Tail>
AVX512_TARGET
static ALWAYS_INLINE void lstm_layer_gradients_block(
  bool not_first_timestep,
  float* gradient_from_next_timestep,
  float* hidden_gradient_accumulator,
  const float* tanh_state,
  const float* forget_gate_activations,
  const float* cell_candidate_activations,
  const float* output_gate_activations,
  float* output_gate_gradients,
  float* cell_state_gradient,
  float* cell_candidate_gradients,
  float* forget_gate_gradients,
  const float* last_cell_state,
  __mmask16 m)
{
  const __m512 ones = _mm512_set1_ps(1.0f);
  const __m512 zeros = _mm512_setzero_ps();

  __m512 stored_err = load16<Tail>(gradient_from_next_timestep, m);
  const __m512 hidden_err = load16<Tail>(hidden_gradient_accumulator, m);

  // gradient_from_next_timestep[i] += hidden_gradient_accumulator[i]
  stored_err = _mm512_add_ps(stored_err, hidden_err);
  store16<Tail>(gradient_from_next_timestep, m, stored_err);

  // hidden_gradient_accumulator[i] = 0.0f
  store16<Tail>(hidden_gradient_accumulator, m, zeros);

  // Load states from sequence_position offset
  const __m512 tanh_v = load16<Tail>(tanh_state, m);
  const __m512 forget_gate = load16<Tail>(forget_gate_activations, m);
  const __m512 cell_candidate = load16<Tail>(cell_candidate_activations, m);
  const __m512 output_gate = load16<Tail>(output_gate_activations, m);
  const __m512 input_gate = _mm512_sub_ps(ones, forget_gate);

  // output_gate_gradients[i] = tanh_v * gradient_from_next_timestep[i] * output * (1.0f - output)
  const __m512 one_minus_output = _mm512_sub_ps(ones, output_gate);
  __m512 og_err = _mm512_mul_ps(tanh_v, stored_err);
  og_err = _mm512_mul_ps(og_err, output_gate);
  og_err = _mm512_mul_ps(og_err, one_minus_output);
  store16<Tail>(output_gate_gradients, m, og_err);

  // cell_state_gradient[i] += gradient_from_next_timestep[i] * output * (1.0f - tanh_v * tanh_v)
  __m512 state_err = load16<Tail>(cell_state_gradient, m);
  const __m512 tanh_sq = _mm512_mul_ps(tanh_v, tanh_v);
  const __m512 one_minus_tanh_sq = _mm512_sub_ps(ones, tanh_sq);
  __m512 temp = _mm512_mul_ps(stored_err, output_gate);
  temp = _mm512_mul_ps(temp, one_minus_tanh_sq);
  state_err = _mm512_add_ps(state_err, temp);

  // cell_candidate_gradients[i] = cell_state_gradient[i] * input_gate * (1.0f - inputv * inputv)
  const __m512 inputv_sq = _mm512_mul_ps(cell_candidate, cell_candidate);
  const __m512 one_minus_inputv_sq = _mm512_sub_ps(ones, inputv_sq);
  __m512 ig_err = _mm512_mul_ps(state_err, input_gate);
  ig_err = _mm512_mul_ps(ig_err, one_minus_inputv_sq);
  store16<Tail>(cell_candidate_gradients, m, ig_err);

  // forget_gate_gradients[i] = (last_cell_state[idx] - inputv) * cell_state_gradient[i] * forget * input_gate
  const __m512 last_st = load16<Tail>(last_cell_state, m);
  __m512 fg_err = _mm512_sub_ps(last_st, cell_candidate);
  fg_err = _mm512_mul_ps(fg_err, state_err);
  fg_err = _mm512_mul_ps(fg_err, forget_gate);
  fg_err = _mm512_mul_ps(fg_err, input_gate);
  store16<Tail>(forget_gate_gradients, m, fg_err);

  if (not_first_timestep) { // sequence_position > 0
    state_err = _mm512_mul_ps(state_err, forget_gate);
    store16<Tail>(gradient_from_next_timestep, m, zeros);
  }

  store16<Tail>(cell_state_gradient, m, state_err);
}

// grad_store[0..15] += sum over k of gradients[k] * w[k * stride] (summed first, then added).
template <bool Tail>
AVX512_TARGET
static ALWAYS_INLINE void backpropagate_block(
  const float* w, size_t stride, const float* gradients, size_t len, float* grad_store, __mmask16 m)
{
  __m512 sum = _mm512_setzero_ps();
  for (size_t k = 0; k < len; k++) {
    const __m512 g = _mm512_set1_ps(gradients[k]);
    sum = _mm512_add_ps(sum, _mm512_mul_ps(g, load16<Tail>(w, m)));
    w += stride;
  }
  store16<Tail>(grad_store, m, _mm512_add_ps(load16<Tail>(grad_store, m), sum));
}

// row_k[0..15] += src[0..15] * e_k for 4 rows.
template <bool Tail>
AVX512_TARGET
static ALWAYS_INLINE void add_scaled_4_rows_block(
  float* row0, float* row1, float* row2, float* row3, const float* src,
  __m512 e0, __m512 e1, __m512 e2, __m512 e3, __mmask16 m)
{
  const __m512 s = load16<Tail>(src, m);
  store16<Tail>(row0, m, _mm512_add_ps(load16<Tail>(row0, m), _mm512_mul_ps(s, e0)));
  store16<Tail>(row1, m, _mm512_add_ps(load16<Tail>(row1, m), _mm512_mul_ps(s, e1)));
  store16<Tail>(row2, m, _mm512_add_ps(load16<Tail>(row2, m), _mm512_mul_ps(s, e2)));
  store16<Tail>(row3, m, _mm512_add_ps(load16<Tail>(row3, m), _mm512_mul_ps(s, e3)));
}

// dst[0..15] += src[0..15]
template <bool Tail>
AVX512_TARGET
static ALWAYS_INLINE void add_block(float* dst, const float* src, __mmask16 m) {
  store16<Tail>(dst, m, _mm512_add_ps(load16<Tail>(dst, m), load16<Tail>(src, m)));
}

// Member implementations
// Arrays are 32-byte aligned and many rows start at 32-byte boundaries only,
// so 512-bit accesses are unaligned (loadu/storeu or masked).

AVX512_TARGET
void VectorFunctions_AVX512::Copy(float* dst, const float* src, size_t num_floats) {
  size_t i = 0;
  for (; i + 16 <= num_floats; i += 16)
    store16<false>(dst + i, FULL_MASK, load16<false>(src + i, FULL_MASK));
  if (i < num_floats) {
    const __mmask16 m = tail_mask(num_floats - i);
    store16<true>(dst + i, m, load16<true>(src + i, m));
  }
}

AVX512_TARGET
void VectorFunctions_AVX512::Zero(float* dst, size_t num_floats) {
  const __m512 zeroes = _mm512_setzero_ps();
  size_t i = 0;
  for (; i + 16 <= num_floats; i += 16)
    store16<false>(dst + i, FULL_MASK, zeroes);
  if (i < num_floats)
    store16<true>(dst + i, tail_mask(num_floats - i), zeroes);
}

AVX512_TARGET
void VectorFunctions_AVX512::MatVec(
  const float* x,
  const float* matrix,
  size_t rows,
  size_t len,
  float* out)
{
  // Two rows per register (one row in the low half, another in the high half): every
  // row keeps the 8-lane accumulator and summation order of DotProduct, and
  // reduce_16_rows() reduces it like horizontal_sum(), so the results are
  // bit-identical to the AVX2 path. 16 rows per pass give eight dependency chains
  // and one transposed reduction + one store instead of 16 scalar reductions.
  size_t r = 0;
  for (; r + 16 <= rows; r += 16) {
    const float* w = &matrix[r * len];
    const size_t s4 = 4 * len;
    __m512 lo0 = _mm512_setzero_ps(), lo1 = _mm512_setzero_ps(), lo2 = _mm512_setzero_ps(), lo3 = _mm512_setzero_ps();
    __m512 hi0 = _mm512_setzero_ps(), hi1 = _mm512_setzero_ps(), hi2 = _mm512_setzero_ps(), hi3 = _mm512_setzero_ps();

    for (size_t i = 0; i < len; i += 8) {
      const __m512 xv = load_twice(x + i);
      const float* w0 = w + i;          // row 0
      const float* w8 = w0 + 2 * s4;    // row 8
      lo0 = _mm512_add_ps(lo0, _mm512_mul_ps(xv, load_pair(w0,           w0 + s4)));
      lo1 = _mm512_add_ps(lo1, _mm512_mul_ps(xv, load_pair(w0 + len,     w0 + s4 + len)));
      lo2 = _mm512_add_ps(lo2, _mm512_mul_ps(xv, load_pair(w0 + 2 * len, w0 + s4 + 2 * len)));
      lo3 = _mm512_add_ps(lo3, _mm512_mul_ps(xv, load_pair(w0 + 3 * len, w0 + s4 + 3 * len)));
      hi0 = _mm512_add_ps(hi0, _mm512_mul_ps(xv, load_pair(w8,           w8 + s4)));
      hi1 = _mm512_add_ps(hi1, _mm512_mul_ps(xv, load_pair(w8 + len,     w8 + s4 + len)));
      hi2 = _mm512_add_ps(hi2, _mm512_mul_ps(xv, load_pair(w8 + 2 * len, w8 + s4 + 2 * len)));
      hi3 = _mm512_add_ps(hi3, _mm512_mul_ps(xv, load_pair(w8 + 3 * len, w8 + s4 + 3 * len)));
    }

    _mm512_storeu_ps(out + r, reduce_16_rows(lo0, lo1, lo2, lo3, hi0, hi1, hi2, hi3));
  }
  if (r + 8 <= rows) {
    // 8 remaining rows (e.g. hidden_size = 200 = 12*16 + 8): same scheme, upper 8 lanes unused.
    const float* w = &matrix[r * len];
    const size_t s4 = 4 * len;
    __m512 lo0 = _mm512_setzero_ps(), lo1 = _mm512_setzero_ps(), lo2 = _mm512_setzero_ps(), lo3 = _mm512_setzero_ps();

    for (size_t i = 0; i < len; i += 8) {
      const __m512 xv = load_twice(x + i);
      const float* w0 = w + i;
      lo0 = _mm512_add_ps(lo0, _mm512_mul_ps(xv, load_pair(w0,           w0 + s4)));
      lo1 = _mm512_add_ps(lo1, _mm512_mul_ps(xv, load_pair(w0 + len,     w0 + s4 + len)));
      lo2 = _mm512_add_ps(lo2, _mm512_mul_ps(xv, load_pair(w0 + 2 * len, w0 + s4 + 2 * len)));
      lo3 = _mm512_add_ps(lo3, _mm512_mul_ps(xv, load_pair(w0 + 3 * len, w0 + s4 + 3 * len)));
    }

    const __m512 z = _mm512_setzero_ps();
    _mm512_mask_storeu_ps(out + r, __mmask16(0x00FF), reduce_16_rows(lo0, lo1, lo2, lo3, z, z, z, z));
    r += 8;
  }
  for (; r < rows; r++)
    out[r] = dot_product_8_lanes(x, &matrix[r * len], len);
}

AVX512_TARGET
void VectorFunctions_AVX512::NormalizeThenActivate_Sigmoid(
  size_t array_length,
  float* to_be_normalized_values,
  float* activations_out,
  float* gamma,
  float* beta,
  float rms_scale)
{
  const __m512 inv_var_vec = _mm512_set1_ps(rms_scale);
  size_t i = 0;
  for (; i + 16 <= array_length; i += 16)
    normalize_sigmoid_block<false>(to_be_normalized_values + i, activations_out + i, gamma + i, beta + i, inv_var_vec, FULL_MASK);
  if (i < array_length)
    normalize_sigmoid_block<true>(to_be_normalized_values + i, activations_out + i, gamma + i, beta + i, inv_var_vec, tail_mask(array_length - i));
}

AVX512_TARGET
void VectorFunctions_AVX512::NormalizeThenActivate_Tanh(
  size_t array_length,
  float* to_be_normalized_values,
  float* activations_out,
  float* gamma,
  float* beta,
  float rms_scale)
{
  const __m512 inv_var_vec = _mm512_set1_ps(rms_scale);
  size_t i = 0;
  for (; i + 16 <= array_length; i += 16)
    normalize_tanh_block<false>(to_be_normalized_values + i, activations_out + i, gamma + i, beta + i, inv_var_vec, FULL_MASK);
  if (i < array_length)
    normalize_tanh_block<true>(to_be_normalized_values + i, activations_out + i, gamma + i, beta + i, inv_var_vec, tail_mask(array_length - i));
}

AVX512_TARGET
void VectorFunctions_AVX512::AccumulateLstmGradients(
  size_t hidden_size,
  size_t concatenated_hidden_size,
  size_t vocabulary_size,
  size_t layer_id,
  float* error_on_output,
  float* hidden_gradient_accumulator,
  float* output_weights)
{
  size_t output_layer_offset = layer_id * hidden_size; // layer_id * 200

  for (size_t i = 0; i < vocabulary_size; i += 8) {   // 256 iterations, 8 at a time
    const __m512 e0 = _mm512_set1_ps(error_on_output[i + 0]);
    const __m512 e1 = _mm512_set1_ps(error_on_output[i + 1]);
    const __m512 e2 = _mm512_set1_ps(error_on_output[i + 2]);
    const __m512 e3 = _mm512_set1_ps(error_on_output[i + 3]);
    const __m512 e4 = _mm512_set1_ps(error_on_output[i + 4]);
    const __m512 e5 = _mm512_set1_ps(error_on_output[i + 5]);
    const __m512 e6 = _mm512_set1_ps(error_on_output[i + 6]);
    const __m512 e7 = _mm512_set1_ps(error_on_output[i + 7]);

    const float* w = &output_weights[output_layer_offset];
    size_t j = 0;
    for (; j + 16 <= hidden_size; j += 16) // 200 floats, 16 at a time
      accumulate_8_rows_block<false>(&hidden_gradient_accumulator[j], w + j, concatenated_hidden_size, e0, e1, e2, e3, e4, e5, e6, e7, FULL_MASK);
    if (j < hidden_size)
      accumulate_8_rows_block<true>(&hidden_gradient_accumulator[j], w + j, concatenated_hidden_size, e0, e1, e2, e3, e4, e5, e6, e7, tail_mask(hidden_size - j));

    output_layer_offset += concatenated_hidden_size * 8;
  }
}

AVX512_TARGET
void VectorFunctions_AVX512::AccumulateLstmLayerGradients(
  size_t hidden_size,
  size_t timestep_offset,
  float* gradient_from_next_timestep,
  float* hidden_gradient_accumulator,
  float* tanh_state,
  float* forget_gate_activations,
  float* cell_candidate_activations,
  float* output_gate_activations,
  float* output_gate_gradients,
  float* cell_state_gradient,
  float* cell_candidate_gradients,
  float* forget_gate_gradients,
  float* last_cell_state)
{
  const bool not_first_timestep = timestep_offset > 0;
  size_t i = 0;
  for (; i + 16 <= hidden_size; i += 16) {
    const size_t idx = timestep_offset + i;
    lstm_layer_gradients_block<false>(not_first_timestep,
      &gradient_from_next_timestep[i], &hidden_gradient_accumulator[i],
      &tanh_state[idx], &forget_gate_activations[idx], &cell_candidate_activations[idx], &output_gate_activations[idx],
      &output_gate_gradients[i], &cell_state_gradient[i], &cell_candidate_gradients[i], &forget_gate_gradients[i],
      &last_cell_state[idx], FULL_MASK);
  }
  if (i < hidden_size) {
    const size_t idx = timestep_offset + i;
    lstm_layer_gradients_block<true>(not_first_timestep,
      &gradient_from_next_timestep[i], &hidden_gradient_accumulator[i],
      &tanh_state[idx], &forget_gate_activations[idx], &cell_candidate_activations[idx], &output_gate_activations[idx],
      &output_gate_gradients[i], &cell_state_gradient[i], &cell_candidate_gradients[i], &forget_gate_gradients[i],
      &last_cell_state[idx], tail_mask(hidden_size - i));
  }
}

AVX512_TARGET
void VectorFunctions_AVX512::BackpropagateErrors(
  size_t len,                       // hidden_size (200)
  size_t base_offset,               // 0 for temporal, hidden_size for spatial
  size_t component_input_dim,       // Layer 0: 200, Layer 1: 400
  float* weights,                   // Weight matrix
  float* pre_activation_gradients,  // Current layer errors
  float* grad_store)                // Where to accumulate gradients
{
  size_t i = 0;
  for (; i + 64 <= len; i += 64) {
    __m512 sum0 = _mm512_setzero_ps();
    __m512 sum1 = _mm512_setzero_ps();
    __m512 sum2 = _mm512_setzero_ps();
    __m512 sum3 = _mm512_setzero_ps();

    const float* w = &weights[base_offset + i];
    for (size_t k = 0; k < len; k++) {
      const __m512 g = _mm512_set1_ps(pre_activation_gradients[k]);
      sum0 = _mm512_add_ps(sum0, _mm512_mul_ps(g, _mm512_loadu_ps(w)));
      sum1 = _mm512_add_ps(sum1, _mm512_mul_ps(g, _mm512_loadu_ps(w + 16)));
      sum2 = _mm512_add_ps(sum2, _mm512_mul_ps(g, _mm512_loadu_ps(w + 32)));
      sum3 = _mm512_add_ps(sum3, _mm512_mul_ps(g, _mm512_loadu_ps(w + 48)));
      w += component_input_dim;
    }

    // for better precision calculate the sum then add to the existing grads
    _mm512_storeu_ps(&grad_store[i], _mm512_add_ps(_mm512_loadu_ps(&grad_store[i]), sum0));
    _mm512_storeu_ps(&grad_store[i + 16], _mm512_add_ps(_mm512_loadu_ps(&grad_store[i + 16]), sum1));
    _mm512_storeu_ps(&grad_store[i + 32], _mm512_add_ps(_mm512_loadu_ps(&grad_store[i + 32]), sum2));
    _mm512_storeu_ps(&grad_store[i + 48], _mm512_add_ps(_mm512_loadu_ps(&grad_store[i + 48]), sum3));
  }
  for (; i + 16 <= len; i += 16)
    backpropagate_block<false>(&weights[base_offset + i], component_input_dim, pre_activation_gradients, len, &grad_store[i], FULL_MASK);
  if (i < len)
    backpropagate_block<true>(&weights[base_offset + i], component_input_dim, pre_activation_gradients, len, &grad_store[i], tail_mask(len - i));
}

AVX512_TARGET
void VectorFunctions_AVX512::AccumulateLayerGradients(
  const size_t hidden_size,
  const size_t vocabulary_size,
  const size_t component_input_dim,
  const float* input,
  const float* pre_activation_gradients,
  float* embedding_ptr,
  float* weight_gradients)
{
  for (size_t i = 0; i < hidden_size; i += 4) {
    const float e0 = pre_activation_gradients[i + 0];
    const float e1 = pre_activation_gradients[i + 1];
    const float e2 = pre_activation_gradients[i + 2];
    const float e3 = pre_activation_gradients[i + 3];

    // Update symbol_embeddings gradient
    size_t emb_offset = i * vocabulary_size;
    embedding_ptr[emb_offset] += e0; emb_offset += vocabulary_size;
    embedding_ptr[emb_offset] += e1; emb_offset += vocabulary_size;
    embedding_ptr[emb_offset] += e2; emb_offset += vocabulary_size;
    embedding_ptr[emb_offset] += e3;

    const __m512 error_vec0 = _mm512_set1_ps(e0);
    const __m512 error_vec1 = _mm512_set1_ps(e1);
    const __m512 error_vec2 = _mm512_set1_ps(e2);
    const __m512 error_vec3 = _mm512_set1_ps(e3);

    // Update hidden state weight gradients
    float* row0 = &weight_gradients[i * component_input_dim];
    float* row1 = row0 + component_input_dim;
    float* row2 = row1 + component_input_dim;
    float* row3 = row2 + component_input_dim;
    size_t j = 0;
    for (; j + 16 <= component_input_dim; j += 16)
      add_scaled_4_rows_block<false>(row0 + j, row1 + j, row2 + j, row3 + j, input + j, error_vec0, error_vec1, error_vec2, error_vec3, FULL_MASK);
    if (j < component_input_dim)
      add_scaled_4_rows_block<true>(row0 + j, row1 + j, row2 + j, row3 + j, input + j, error_vec0, error_vec1, error_vec2, error_vec3, tail_mask(component_input_dim - j));
  }
}

AVX512_TARGET
void VectorFunctions_AVX512::AccumulateOutputLayerGradients(
  size_t previous_output_offset,
  float* error_on_output,
  float* output_weight_gradients,
  float* output_bias_gradients,
  const float* hidden_ptr,
  const size_t vocabulary_size,
  const size_t concatenated_hidden_size,
  const size_t input_symbol)
{
  // Update bias
  size_t b = 0;
  for (; b + 16 <= vocabulary_size; b += 16)
    add_block<false>(&output_bias_gradients[b], &error_on_output[b], FULL_MASK);
  if (b < vocabulary_size)
    add_block<true>(&output_bias_gradients[b], &error_on_output[b], tail_mask(vocabulary_size - b));

  // Update output layer weights
  for (size_t i = 0; i < vocabulary_size; i += 4) {
    const __m512 error_vec0 = _mm512_set1_ps(error_on_output[i + 0]);
    const __m512 error_vec1 = _mm512_set1_ps(error_on_output[i + 1]);
    const __m512 error_vec2 = _mm512_set1_ps(error_on_output[i + 2]);
    const __m512 error_vec3 = _mm512_set1_ps(error_on_output[i + 3]);

    float* row0 = &output_weight_gradients[i * concatenated_hidden_size];
    float* row1 = row0 + concatenated_hidden_size;
    float* row2 = row1 + concatenated_hidden_size;
    float* row3 = row2 + concatenated_hidden_size;
    size_t j = 0;
    for (; j + 16 <= concatenated_hidden_size; j += 16)
      add_scaled_4_rows_block<false>(row0 + j, row1 + j, row2 + j, row3 + j, hidden_ptr + j, error_vec0, error_vec1, error_vec2, error_vec3, FULL_MASK);
    if (j < concatenated_hidden_size)
      add_scaled_4_rows_block<true>(row0 + j, row1 + j, row2 + j, row3 + j, hidden_ptr + j, error_vec0, error_vec1, error_vec2, error_vec3, tail_mask(concatenated_hidden_size - j));
  }
}

#endif
