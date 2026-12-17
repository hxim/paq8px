#include <cmath>
#include "Adam_AVX512.hpp"

#ifdef X64_SIMD_AVAILABLE

#if (defined(__GNUC__) || defined(__clang__))
#define AVX512_TARGET __attribute__((target("avx512f")))
#else
#define AVX512_TARGET
#endif

// Lane mask for the next (up to) 16 floats when `remaining` floats are left.
static inline __mmask16 tail_mask(size_t remaining) {
  return remaining >= 16 ? __mmask16(0xFFFF) : __mmask16((1u << remaining) - 1u);
}

AVX512_TARGET
void Adam_AVX512::Optimize(float lr_scale, float beta2)
{
  const __m512 vec_zero = _mm512_setzero_ps();
  const __m512 vec_beta2 = _mm512_set1_ps(beta2);
  const __m512 vec_eps = _mm512_set1_ps(eps);
  const __m512 vec_beta2_complement = _mm512_set1_ps(1.f - beta2);

  const __m512 vec_lr = _mm512_set1_ps(base_lr * lr_scale);

  for (size_t i = 0; i < length; i += 16) {
    const __mmask16 m = tail_mask(length - i);
    const __m512 vec_gi = _mm512_maskz_loadu_ps(m, &g[i]);
    __m512 vec_vi = _mm512_maskz_loadu_ps(m, &v[i]);

    // v = beta2 * v + (1 - beta2) * g^2
    vec_vi = _mm512_mul_ps(vec_vi, vec_beta2);
    const __m512 vec_gi_sq = _mm512_mul_ps(vec_gi, vec_gi);
    const __m512 vec_term = _mm512_mul_ps(vec_gi_sq, vec_beta2_complement);
    vec_vi = _mm512_add_ps(vec_vi, vec_term);
    _mm512_mask_storeu_ps(&v[i], m, vec_vi);

    // scaled_gradient = g / (sqrt(v) + eps)
    const __m512 vec_sqrt = _mm512_sqrt_ps(vec_vi);
    const __m512 vec_denom = _mm512_add_ps(vec_sqrt, vec_eps);
    const __m512 vec_scaled_grad = _mm512_div_ps(vec_gi, vec_denom);
    _mm512_mask_storeu_ps(&g[i], m, vec_zero);

    // w = w - lr * scaled_gradient
    __m512 vec_wi = _mm512_maskz_loadu_ps(m, &w[i]);
    const __m512 vec_update = _mm512_mul_ps(vec_lr, vec_scaled_grad);
    vec_wi = _mm512_sub_ps(vec_wi, vec_update);
    _mm512_mask_storeu_ps(&w[i], m, vec_wi);
  }
}

AVX512_TARGET
void Adam_AVX512::Rescale(float scale)
{
  const __m512 vec_scale = _mm512_set1_ps(scale);

  for (size_t i = 0; i < length; i += 16) {
    const __mmask16 m = tail_mask(length - i);
    const __m512 vec_vi = _mm512_maskz_loadu_ps(m, &v[i]);
    _mm512_mask_storeu_ps(&v[i], m, _mm512_mul_ps(vec_vi, vec_scale));
  }
}

#endif
