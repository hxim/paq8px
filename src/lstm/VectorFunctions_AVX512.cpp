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

AVX512_TARGET
static inline __m256 low_half(__m512 v) {
  return _mm512_castps512_ps256(v);
}

AVX512_TARGET
static inline __m256 high_half(__m512 v) {
  return _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1));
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

// Same as VectorFunctions_AVX2::DotProduct.
AVX512_TARGET
static float dot_product_8_lanes(const float* x1, const float* x2, size_t len) {
  __m256 sum = _mm256_setzero_ps();
  for (size_t i = 0; i < len; i += 8)
    sum = _mm256_add_ps(sum, _mm256_mul_ps(_mm256_loadu_ps(x1 + i), _mm256_loadu_ps(x2 + i)));
  return horizontal_sum(sum);
}

// Member implementations
// Arrays are 32-byte aligned and many rows start at 32-byte boundaries only,
// so 512-bit accesses are unaligned (loadu/storeu or masked).

AVX512_TARGET
void VectorFunctions_AVX512::Copy(float* dst, const float* src, size_t num_floats) {
  for (size_t i = 0; i < num_floats; i += 16) {
    const __mmask16 m = tail_mask(num_floats - i);
    _mm512_mask_storeu_ps(dst + i, m, _mm512_maskz_loadu_ps(m, src + i));
  }
}

AVX512_TARGET
void VectorFunctions_AVX512::Zero(float* dst, size_t num_floats) {
  const __m512 zeroes = _mm512_setzero_ps();
  for (size_t i = 0; i < num_floats; i += 16)
    _mm512_mask_storeu_ps(dst + i, tail_mask(num_floats - i), zeroes);
}

AVX512_TARGET
void VectorFunctions_AVX512::MatVec(
  const float* x,
  const float* matrix,
  size_t rows,
  size_t len,
  float* out)
{
  // Two rows per register (row A in the low half, row B in the high half): every
  // row keeps the 8-lane accumulator and summation order of DotProduct, so the
  // results are bit-identical. Eight rows per pass give four dependency chains.
  size_t r = 0;
  for (; r + 8 <= rows; r += 8) {
    const float* w0 = &matrix[r * len];
    const float* w1 = w0 + len;
    const float* w2 = w1 + len;
    const float* w3 = w2 + len;
    const float* w4 = w3 + len;
    const float* w5 = w4 + len;
    const float* w6 = w5 + len;
    const float* w7 = w6 + len;
    __m512 sum01 = _mm512_setzero_ps();
    __m512 sum23 = _mm512_setzero_ps();
    __m512 sum45 = _mm512_setzero_ps();
    __m512 sum67 = _mm512_setzero_ps();

    for (size_t i = 0; i < len; i += 8) {
      const __m512 xv = load_twice(x + i);
      sum01 = _mm512_add_ps(sum01, _mm512_mul_ps(xv, load_pair(w0 + i, w1 + i)));
      sum23 = _mm512_add_ps(sum23, _mm512_mul_ps(xv, load_pair(w2 + i, w3 + i)));
      sum45 = _mm512_add_ps(sum45, _mm512_mul_ps(xv, load_pair(w4 + i, w5 + i)));
      sum67 = _mm512_add_ps(sum67, _mm512_mul_ps(xv, load_pair(w6 + i, w7 + i)));
    }

    out[r + 0] = horizontal_sum(low_half(sum01));
    out[r + 1] = horizontal_sum(high_half(sum01));
    out[r + 2] = horizontal_sum(low_half(sum23));
    out[r + 3] = horizontal_sum(high_half(sum23));
    out[r + 4] = horizontal_sum(low_half(sum45));
    out[r + 5] = horizontal_sum(high_half(sum45));
    out[r + 6] = horizontal_sum(low_half(sum67));
    out[r + 7] = horizontal_sum(high_half(sum67));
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
  const __m512 c_half = _mm512_set1_ps(0.5f);
  const __m512 c_27 = _mm512_set1_ps(27.0f);
  const __m512 c_9 = _mm512_set1_ps(9.0f);
  const __m512 c_clip_lower = _mm512_set1_ps(SIGMOID_CLIP_MIN);
  const __m512 c_clip_upper = _mm512_set1_ps(SIGMOID_CLIP_MAX);
  const __m512 inv_var_vec = _mm512_set1_ps(rms_scale);

  for (size_t i = 0; i < array_length; i += 16) {
    const __mmask16 m = tail_mask(array_length - i);

    __m512 pre_activation_vec = _mm512_maskz_loadu_ps(m, to_be_normalized_values + i);
    pre_activation_vec = _mm512_mul_ps(pre_activation_vec, inv_var_vec);
    _mm512_mask_storeu_ps(to_be_normalized_values + i, m, pre_activation_vec);

    const __m512 gamma_vec = _mm512_maskz_loadu_ps(m, gamma + i);
    const __m512 beta_vec = _mm512_maskz_loadu_ps(m, beta + i);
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

    _mm512_mask_storeu_ps(activations_out + i, m, result);
  }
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
  const __m512 c_27 = _mm512_set1_ps(27.0f);
  const __m512 c_9 = _mm512_set1_ps(9.0f);
  const __m512 c_clip_lower = _mm512_set1_ps(TANH_CLIP_MIN);
  const __m512 c_clip_upper = _mm512_set1_ps(TANH_CLIP_MAX);
  const __m512 inv_var_vec = _mm512_set1_ps(rms_scale);

  for (size_t i = 0; i < array_length; i += 16) {
    const __mmask16 m = tail_mask(array_length - i);

    __m512 pre_activation_vec = _mm512_maskz_loadu_ps(m, to_be_normalized_values + i);
    pre_activation_vec = _mm512_mul_ps(pre_activation_vec, inv_var_vec);
    _mm512_mask_storeu_ps(to_be_normalized_values + i, m, pre_activation_vec);

    const __m512 gamma_vec = _mm512_maskz_loadu_ps(m, gamma + i);
    const __m512 beta_vec = _mm512_maskz_loadu_ps(m, beta + i);
    __m512 x = _mm512_mul_ps(pre_activation_vec, gamma_vec);
    x = _mm512_add_ps(x, beta_vec);

    // tanh

    x = _mm512_max_ps(x, c_clip_lower);
    x = _mm512_min_ps(x, c_clip_upper);

    const __m512 x2 = _mm512_mul_ps(x, x);
    const __m512 numer = _mm512_mul_ps(x, _mm512_add_ps(c_27, x2));
    const __m512 denom = _mm512_add_ps(c_27, _mm512_mul_ps(c_9, x2));
    const __m512 result = _mm512_div_ps(numer, denom);

    _mm512_mask_storeu_ps(activations_out + i, m, result);
  }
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
    const __m512 error_vec0 = _mm512_set1_ps(error_on_output[i + 0]);
    const __m512 error_vec1 = _mm512_set1_ps(error_on_output[i + 1]);
    const __m512 error_vec2 = _mm512_set1_ps(error_on_output[i + 2]);
    const __m512 error_vec3 = _mm512_set1_ps(error_on_output[i + 3]);
    const __m512 error_vec4 = _mm512_set1_ps(error_on_output[i + 4]);
    const __m512 error_vec5 = _mm512_set1_ps(error_on_output[i + 5]);
    const __m512 error_vec6 = _mm512_set1_ps(error_on_output[i + 6]);
    const __m512 error_vec7 = _mm512_set1_ps(error_on_output[i + 7]);

    for (size_t j = 0; j < hidden_size; j += 16) { // 200 iterations, 16 at a time
      const __mmask16 m = tail_mask(hidden_size - j);
      size_t base_offset = output_layer_offset + j;

      __m512 hidden = _mm512_maskz_loadu_ps(m, &hidden_gradient_accumulator[j]);

      // Accumulate the 8 output_weights rows in the same order as the AVX2 version
      hidden = _mm512_add_ps(hidden, _mm512_mul_ps(_mm512_maskz_loadu_ps(m, &output_weights[base_offset]), error_vec0)); base_offset += concatenated_hidden_size;
      hidden = _mm512_add_ps(hidden, _mm512_mul_ps(_mm512_maskz_loadu_ps(m, &output_weights[base_offset]), error_vec1)); base_offset += concatenated_hidden_size;
      hidden = _mm512_add_ps(hidden, _mm512_mul_ps(_mm512_maskz_loadu_ps(m, &output_weights[base_offset]), error_vec2)); base_offset += concatenated_hidden_size;
      hidden = _mm512_add_ps(hidden, _mm512_mul_ps(_mm512_maskz_loadu_ps(m, &output_weights[base_offset]), error_vec3)); base_offset += concatenated_hidden_size;
      hidden = _mm512_add_ps(hidden, _mm512_mul_ps(_mm512_maskz_loadu_ps(m, &output_weights[base_offset]), error_vec4)); base_offset += concatenated_hidden_size;
      hidden = _mm512_add_ps(hidden, _mm512_mul_ps(_mm512_maskz_loadu_ps(m, &output_weights[base_offset]), error_vec5)); base_offset += concatenated_hidden_size;
      hidden = _mm512_add_ps(hidden, _mm512_mul_ps(_mm512_maskz_loadu_ps(m, &output_weights[base_offset]), error_vec6)); base_offset += concatenated_hidden_size;
      hidden = _mm512_add_ps(hidden, _mm512_mul_ps(_mm512_maskz_loadu_ps(m, &output_weights[base_offset]), error_vec7));

      _mm512_mask_storeu_ps(&hidden_gradient_accumulator[j], m, hidden);
    }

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
  const __m512 ones = _mm512_set1_ps(1.0f);
  const __m512 zeros = _mm512_setzero_ps();

  for (size_t i = 0; i < hidden_size; i += 16) {
    const __mmask16 m = tail_mask(hidden_size - i);

    __m512 stored_err = _mm512_maskz_loadu_ps(m, &gradient_from_next_timestep[i]);
    const __m512 hidden_err = _mm512_maskz_loadu_ps(m, &hidden_gradient_accumulator[i]);

    // gradient_from_next_timestep[i] += hidden_gradient_accumulator[i]
    stored_err = _mm512_add_ps(stored_err, hidden_err);
    _mm512_mask_storeu_ps(&gradient_from_next_timestep[i], m, stored_err);

    // hidden_gradient_accumulator[i] = 0.0f
    _mm512_mask_storeu_ps(&hidden_gradient_accumulator[i], m, zeros);

    // Load states from sequence_position offset
    const size_t idx = timestep_offset + i;
    const __m512 tanh_v = _mm512_maskz_loadu_ps(m, &tanh_state[idx]);
    const __m512 forget_gate = _mm512_maskz_loadu_ps(m, &forget_gate_activations[idx]);
    const __m512 cell_candidate = _mm512_maskz_loadu_ps(m, &cell_candidate_activations[idx]);
    const __m512 output_gate = _mm512_maskz_loadu_ps(m, &output_gate_activations[idx]);
    const __m512 input_gate = _mm512_sub_ps(ones, forget_gate);

    // output_gate_gradients[i] = tanh_v * gradient_from_next_timestep[i] * output * (1.0f - output)
    const __m512 one_minus_output = _mm512_sub_ps(ones, output_gate);
    __m512 og_err = _mm512_mul_ps(tanh_v, stored_err);
    og_err = _mm512_mul_ps(og_err, output_gate);
    og_err = _mm512_mul_ps(og_err, one_minus_output);
    _mm512_mask_storeu_ps(&output_gate_gradients[i], m, og_err);

    // cell_state_gradient[i] += gradient_from_next_timestep[i] * output * (1.0f - tanh_v * tanh_v)
    __m512 state_err = _mm512_maskz_loadu_ps(m, &cell_state_gradient[i]);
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
    _mm512_mask_storeu_ps(&cell_candidate_gradients[i], m, ig_err);

    // forget_gate_gradients[i] = (last_cell_state[idx] - inputv) * cell_state_gradient[i] * forget * input_gate
    const __m512 last_st = _mm512_maskz_loadu_ps(m, &last_cell_state[idx]);
    __m512 fg_err = _mm512_sub_ps(last_st, cell_candidate);
    fg_err = _mm512_mul_ps(fg_err, state_err);
    fg_err = _mm512_mul_ps(fg_err, forget_gate);
    fg_err = _mm512_mul_ps(fg_err, input_gate);
    _mm512_mask_storeu_ps(&forget_gate_gradients[i], m, fg_err);

    if (timestep_offset > 0) { // sequence_position > 0
      state_err = _mm512_mul_ps(state_err, forget_gate);
      _mm512_mask_storeu_ps(&gradient_from_next_timestep[i], m, zeros);
    }

    _mm512_mask_storeu_ps(&cell_state_gradient[i], m, state_err);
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
  for (; i < len; i += 16) {
    const __mmask16 m = tail_mask(len - i);
    __m512 sum = _mm512_setzero_ps();

    const float* w = &weights[base_offset + i];
    for (size_t k = 0; k < len; k++) {
      const __m512 g = _mm512_set1_ps(pre_activation_gradients[k]);
      sum = _mm512_add_ps(sum, _mm512_mul_ps(g, _mm512_maskz_loadu_ps(m, w)));
      w += component_input_dim;
    }

    _mm512_mask_storeu_ps(&grad_store[i], m, _mm512_add_ps(_mm512_maskz_loadu_ps(m, &grad_store[i]), sum));
  }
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
    for (size_t j = 0; j < component_input_dim; j += 16) {
      const __mmask16 m = tail_mask(component_input_dim - j);
      const __m512 inp = _mm512_maskz_loadu_ps(m, &input[j]);
      _mm512_mask_storeu_ps(&row0[j], m, _mm512_add_ps(_mm512_maskz_loadu_ps(m, &row0[j]), _mm512_mul_ps(inp, error_vec0)));
      _mm512_mask_storeu_ps(&row1[j], m, _mm512_add_ps(_mm512_maskz_loadu_ps(m, &row1[j]), _mm512_mul_ps(inp, error_vec1)));
      _mm512_mask_storeu_ps(&row2[j], m, _mm512_add_ps(_mm512_maskz_loadu_ps(m, &row2[j]), _mm512_mul_ps(inp, error_vec2)));
      _mm512_mask_storeu_ps(&row3[j], m, _mm512_add_ps(_mm512_maskz_loadu_ps(m, &row3[j]), _mm512_mul_ps(inp, error_vec3)));
    }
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
  for (size_t i = 0; i < vocabulary_size; i += 16) {
    const __mmask16 m = tail_mask(vocabulary_size - i);
    const __m512 bias = _mm512_maskz_loadu_ps(m, &output_bias_gradients[i]);
    _mm512_mask_storeu_ps(&output_bias_gradients[i], m, _mm512_add_ps(bias, _mm512_maskz_loadu_ps(m, &error_on_output[i])));
  }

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
    for (size_t j = 0; j < concatenated_hidden_size; j += 16) {
      const __mmask16 m = tail_mask(concatenated_hidden_size - j);
      const __m512 hidden = _mm512_maskz_loadu_ps(m, &hidden_ptr[j]);
      _mm512_mask_storeu_ps(&row0[j], m, _mm512_add_ps(_mm512_maskz_loadu_ps(m, &row0[j]), _mm512_mul_ps(hidden, error_vec0)));
      _mm512_mask_storeu_ps(&row1[j], m, _mm512_add_ps(_mm512_maskz_loadu_ps(m, &row1[j]), _mm512_mul_ps(hidden, error_vec1)));
      _mm512_mask_storeu_ps(&row2[j], m, _mm512_add_ps(_mm512_maskz_loadu_ps(m, &row2[j]), _mm512_mul_ps(hidden, error_vec2)));
      _mm512_mask_storeu_ps(&row3[j], m, _mm512_add_ps(_mm512_maskz_loadu_ps(m, &row3[j]), _mm512_mul_ps(hidden, error_vec3)));
    }
  }
}

#endif
