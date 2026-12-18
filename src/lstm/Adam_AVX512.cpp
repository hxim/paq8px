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

static constexpr __mmask16 FULL_MASK = 0xFFFF;

// Full 16-float blocks (Tail = false) use plain unaligned loads/stores;
// only the last, partial block (Tail = true) is masked.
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

template <bool Tail>
AVX512_TARGET
static ALWAYS_INLINE void optimize_block(
  float* g, float* v, float* w,
  __m512 vec_beta2, __m512 vec_beta2_complement, __m512 vec_eps, __m512 vec_lr,
  __mmask16 m)
{
  const __m512 vec_gi = load16<Tail>(g, m);
  __m512 vec_vi = load16<Tail>(v, m);

  // v = beta2 * v + (1 - beta2) * g^2
  vec_vi = _mm512_mul_ps(vec_vi, vec_beta2);
  const __m512 vec_gi_sq = _mm512_mul_ps(vec_gi, vec_gi);
  const __m512 vec_term = _mm512_mul_ps(vec_gi_sq, vec_beta2_complement);
  vec_vi = _mm512_add_ps(vec_vi, vec_term);
  store16<Tail>(v, m, vec_vi);

  // scaled_gradient = g / (sqrt(v) + eps)
  const __m512 vec_sqrt = _mm512_sqrt_ps(vec_vi);
  const __m512 vec_denom = _mm512_add_ps(vec_sqrt, vec_eps);
  const __m512 vec_scaled_grad = _mm512_div_ps(vec_gi, vec_denom);
  store16<Tail>(g, m, _mm512_setzero_ps());

  // w = w - lr * scaled_gradient
  __m512 vec_wi = load16<Tail>(w, m);
  const __m512 vec_update = _mm512_mul_ps(vec_lr, vec_scaled_grad);
  vec_wi = _mm512_sub_ps(vec_wi, vec_update);
  store16<Tail>(w, m, vec_wi);
}

AVX512_TARGET
void Adam_AVX512::Optimize(float lr_scale, float beta2)
{
  const __m512 vec_beta2 = _mm512_set1_ps(beta2);
  const __m512 vec_eps = _mm512_set1_ps(eps);
  const __m512 vec_beta2_complement = _mm512_set1_ps(1.f - beta2);

  const __m512 vec_lr = _mm512_set1_ps(base_lr * lr_scale);

  size_t i = 0;
  for (; i + 16 <= length; i += 16)
    optimize_block<false>(&g[i], &v[i], &w[i], vec_beta2, vec_beta2_complement, vec_eps, vec_lr, FULL_MASK);
  if (i < length)
    optimize_block<true>(&g[i], &v[i], &w[i], vec_beta2, vec_beta2_complement, vec_eps, vec_lr, tail_mask(length - i));
}

AVX512_TARGET
void Adam_AVX512::Rescale(float scale)
{
  const __m512 vec_scale = _mm512_set1_ps(scale);

  size_t i = 0;
  for (; i + 16 <= length; i += 16)
    store16<false>(&v[i], FULL_MASK, _mm512_mul_ps(load16<false>(&v[i], FULL_MASK), vec_scale));
  if (i < length) {
    const __mmask16 m = tail_mask(length - i);
    store16<true>(&v[i], m, _mm512_mul_ps(load16<true>(&v[i], m), vec_scale));
  }
}

#endif
