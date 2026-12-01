#include "SimilarityEmaFunctions_AVX2.hpp"

#ifdef X64_SIMD_AVAILABLE

#include <immintrin.h> // AVX2
#ifdef _MSC_VER
#include <intrin.h>    // _BitScanForward
#endif

// Process 16 uint16 EMA values per iteration using AVX2, entirely in 16-bit lanes.
//
// Fixed-point layout: 8.8 - see the SSE4.1 file for the full derivation.
//
// EMA update in 16-bit lanes:
//   new = (r * (64 - alpha) + (d << 8) * alpha) >> 6
//       = 4 * alpha * d + floor(r * (64 - alpha) / 64)          ((d << 8) * alpha is divisible by 64)
//       = 4 * alpha * d + mulhi_epu16(r, (64 - alpha) * 1024)    (r * (64 - alpha) * 1024 / 65536)
// This is exact for every r in 0..65535 and alpha in 1..64. The result never exceeds 65535 (it is a
// weighted average of r and d << 8, rounded down), so the 16-bit sum does not wrap.
//
// Top-2 search in two steps:
// 1) While updating, keep only the per-lane minimum of each block of BLOCK_SIZE values (one min per
//    vector, no branches).
// 2) Afterwards, run the sequential top-2 update of the scalar version, but only on the candidates:
//    the values below the current second-best score that are also not above the second smallest of
//    all the (block, lane) minima - an upper bound of the second-best score, since these minima are
//    distinct values of the buffer. Blocks whose minima rule out any candidate are skipped, so
//    usually only a few vectors are visited.
// The sequential scan (strict <, the longest period - lowest index - first) keeps the two smallest
// (score, index) pairs in lexicographic order. Every value left out is larger than the second-best
// score, so it can not change the result: the output equals the scalar version's.

namespace {

constexpr size_t BLOCK_SIZE = 256;                     // values per block; multiple of 16
constexpr size_t MAX_BLOCKS = 65536 / BLOCK_SIZE;      // count <= 65536 (16-bit indices)

inline uint32_t lowest_set_bit(const uint32_t x) {
#ifdef _MSC_VER
  unsigned long index;
  _BitScanForward(&index, x);
  return (uint32_t)index;
#else
  return (uint32_t)__builtin_ctz(x);
#endif
}

// The smallest and the second smallest value among the 16 lanes of (m0, m1),
// where m0 <= m1 lane-wise holds the two smallest values seen in each lane.
#if (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2")))
#endif
inline void merge_two_smallest(__m128i& a0, __m128i& a1, const __m128i b0, const __m128i b1) {
  a1 = _mm_min_epu16(_mm_min_epu16(a1, b1), _mm_max_epu16(a0, b0));
  a0 = _mm_min_epu16(a0, b0);
}

#if (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2")))
#endif
inline uint32_t second_smallest(const __m256i m0, const __m256i m1) {
  __m128i a0 = _mm256_castsi256_si128(m0);
  __m128i a1 = _mm256_castsi256_si128(m1);
  merge_two_smallest(a0, a1, _mm256_extracti128_si256(m0, 1), _mm256_extracti128_si256(m1, 1));
  merge_two_smallest(a0, a1, _mm_shuffle_epi32(a0, 0x4E), _mm_shuffle_epi32(a1, 0x4E)); // swap 64-bit halves
  merge_two_smallest(a0, a1, _mm_shuffle_epi32(a0, 0xB1), _mm_shuffle_epi32(a1, 0xB1)); // swap 32-bit pairs
  merge_two_smallest(a0, a1, _mm_srli_epi32(a0, 16), _mm_srli_epi32(a1, 16));           // swap 16-bit pairs
  return (uint32_t)_mm_extract_epi16(a1, 0);
}

// Step 2 of the top-2 search (see above) for one EMA buffer.
#if (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2")))
#endif
void find_top2(
  const uint16_t* ema_buf,
  const size_t count,
  const __m256i* block_min, // per-lane minima of each block
  uint32_t* match_index,
  uint32_t* match_score) {

  match_index[0] = 0;
  match_index[1] = 0;
  match_score[0] = UINT16_MAX;
  match_score[1] = UINT16_MAX;

  const size_t num_blocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;

  // limit: the second smallest of all the (block, lane) minima (>= the second-best score)
  __m256i m0 = _mm256_set1_epi16(-1);
  __m256i m1 = m0;
  for (size_t b = 0; b < num_blocks; b++) {
    const __m256i x = _mm256_load_si256(block_min + b);
    m1 = _mm256_min_epu16(m1, _mm256_max_epu16(m0, x));
    m0 = _mm256_min_epu16(m0, x);
  }
  const uint32_t limit = second_smallest(m0, m1);

  for (size_t b = 0; b < num_blocks; b++) {
    if (match_score[1] == 0)
      return; // nothing can beat the second-best any more
    // candidates: r <= threshold, i.e. r < match_score[1] and r <= limit
    uint32_t threshold = match_score[1] - 1 < limit ? match_score[1] - 1 : limit;
    __m256i vthreshold = _mm256_set1_epi16((int16_t)threshold);

    const __m256i bmin = _mm256_load_si256(block_min + b);
    const __m256i bcand = _mm256_cmpeq_epi16(_mm256_min_epu16(bmin, vthreshold), bmin); // bmin <= threshold (unsigned)
    if (_mm256_testz_si256(bcand, bcand))
      continue;

    const size_t end = (b + 1) * BLOCK_SIZE < count ? (b + 1) * BLOCK_SIZE : count;
    for (size_t i = b * BLOCK_SIZE; i < end; i += 16) {
      const __m256i x = _mm256_load_si256((const __m256i*)(ema_buf + i));
      const __m256i cand = _mm256_cmpeq_epi16(_mm256_min_epu16(x, vthreshold), x); // x <= threshold (unsigned)
      if (_mm256_testz_si256(cand, cand))
        continue;
      uint32_t mask = (uint32_t)_mm256_movemask_epi8(cand) & 0x55555555u; // one bit per 16-bit lane
      do {
        // --- Scalar top-2 update, in index order ---
        // Iterates longest-to-shortest; on equal scores, longer periods win ties.
        const uint32_t idx = (uint32_t)i + (lowest_set_bit(mask) >> 1);
        mask &= mask - 1;
        const uint32_t r = ema_buf[idx];
        if (r < match_score[1]) {
          if (r < match_score[0]) {
            match_index[1] = match_index[0];
            match_score[1] = match_score[0];
            match_index[0] = idx;
            match_score[0] = r;
          }
          else {
            match_index[1] = idx;
            match_score[1] = r;
          }
        }
      } while (mask != 0);
      if (match_score[1] == 0)
        return;
      threshold = match_score[1] - 1 < limit ? match_score[1] - 1 : limit;
      vthreshold = _mm256_set1_epi16((int16_t)threshold);
    }
  }
}

// Updates 16 EMA values of both buffers at index i, and the per-lane block minima.
#if (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2")))
#endif
inline void update_16(
  uint16_t* ema_buf1, uint16_t* ema_buf2, const uint8_t* history_buffer_ptr, const size_t i,
  const __m128i vc1_bytes, const __m256i va1, const __m256i vb1, const __m256i va2, const __m256i vb2,
  __m256i& min1, __m256i& min2) {
  // --- Load predictors and compute rabs ---
  // rabs is computed as abs_epi8(sub_epi8(pred, c1)), then zero-extended to 16-bit.
  // This mirrors: abs(int8_t(x1 - x2)); abs_epi8 on 0x80 (-128) yields 128 unsigned.
  const __m128i pred_bytes = _mm_loadu_si128((const __m128i*)(history_buffer_ptr + i));
  const __m128i abs_bytes = _mm_abs_epi8(_mm_sub_epi8(pred_bytes, vc1_bytes)); // 0..128
  const __m256i d = _mm256_cvtepu8_epi16(abs_bytes);

  // --- Update EMA1 and EMA2: new = 4 * alpha * d + mulhi(r, (64 - alpha) * 1024) ---
  const __m256i r1 = _mm256_load_si256((const __m256i*)(ema_buf1 + i));
  const __m256i r2 = _mm256_load_si256((const __m256i*)(ema_buf2 + i));
  const __m256i new_ema1 = _mm256_add_epi16(_mm256_mullo_epi16(d, va1), _mm256_mulhi_epu16(r1, vb1));
  const __m256i new_ema2 = _mm256_add_epi16(_mm256_mullo_epi16(d, va2), _mm256_mulhi_epu16(r2, vb2));
  _mm256_store_si256((__m256i*)(ema_buf1 + i), new_ema1);
  _mm256_store_si256((__m256i*)(ema_buf2 + i), new_ema2);

  // --- Per-lane block minima for the top-2 search ---
  min1 = _mm256_min_epu16(min1, new_ema1);
  min2 = _mm256_min_epu16(min2, new_ema2);
}

} // namespace

#if (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2")))
#endif
void SimilarityEmaFunctions_AVX2::update_and_find(
  uint16_t* ema_buf1,
  uint16_t* ema_buf2,
  const uint8_t* history_buffer_ptr,
  const size_t count,
  const uint8_t c1,
  const uint32_t ema_alpha1,
  const uint32_t ema_alpha2,
  uint32_t* match_index1,
  uint32_t* match_index2,
  uint32_t* match_score1,
  uint32_t* match_score2
) {
  assert(count % 16 == 0 && count <= 65536);
  assert(ema_alpha1 >= 1 && ema_alpha1 <= 64 && ema_alpha2 >= 1 && ema_alpha2 <= 64);

  const __m128i vc1_bytes = _mm_set1_epi8((int8_t)c1);

  const __m256i va1 = _mm256_set1_epi16((int16_t)(4 * ema_alpha1));           // weight of d
  const __m256i vb1 = _mm256_set1_epi16((int16_t)((64 - ema_alpha1) * 1024)); // weight of r, 0.16 fixed-point
  const __m256i va2 = _mm256_set1_epi16((int16_t)(4 * ema_alpha2));
  const __m256i vb2 = _mm256_set1_epi16((int16_t)((64 - ema_alpha2) * 1024));

  __m256i block_min1[MAX_BLOCKS];
  __m256i block_min2[MAX_BLOCKS];

  // Full blocks have a fixed trip count; the last block may be partial.
  const size_t num_blocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
  for (size_t b = 0; b < num_blocks; b++) {
    __m256i min1 = _mm256_set1_epi16(-1);
    __m256i min2 = min1;
    const size_t block_start = b * BLOCK_SIZE;
    const size_t block_length = count - block_start < BLOCK_SIZE ? count - block_start : BLOCK_SIZE;
    if (block_length == BLOCK_SIZE) {
      for (size_t k = 0; k < BLOCK_SIZE; k += 16)
        update_16(ema_buf1, ema_buf2, history_buffer_ptr, block_start + k, vc1_bytes, va1, vb1, va2, vb2, min1, min2);
    }
    else {
      for (size_t k = 0; k < block_length; k += 16)
        update_16(ema_buf1, ema_buf2, history_buffer_ptr, block_start + k, vc1_bytes, va1, vb1, va2, vb2, min1, min2);
    }
    block_min1[b] = min1;
    block_min2[b] = min2;
  }

  find_top2(ema_buf1, count, block_min1, match_index1, match_score1);
  find_top2(ema_buf2, count, block_min2, match_index2, match_score2);
}
#endif
