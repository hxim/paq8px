#include "SimilarityEmaFunctions_Scalar.hpp"
#include "../Utils.hpp"

// Scalar EMA update with ring-buffer index masking (warmup and rare wrap case).
// Fixed-point note: diff (0..128) is shifted left 8 to form the 8.8 fixed-point current sample (0..32768).
// Overflow check: max intermediate = 32768 * 64 = 2'097'152 < 2^21, fits in uint32.
void SimilarityEmaFunctions_Scalar::update_with_wrapping(
  uint16_t* ema_buf, // 8.8 fixed-point: value = stored / 256.0
  const uint8_t* history_buffer_ptr,
  const size_t buf_base,
  const size_t buffer_mask,
  const size_t count,
  const size_t ema_start,
  const uint8_t c1,
  const uint32_t ema_alpha,
  uint32_t* match_index,
  uint32_t* match_score) {

  match_index[0] = 0; // index of the period with the lowest EMA score
  match_index[1] = 0; // index of the period with the second-lowest EMA score
  match_score[0] = UINT16_MAX;
  match_score[1] = UINT16_MAX;

  const uint32_t ema_one_minus_alpha = 64 - ema_alpha; // (1 - alpha) in fixed-point, denominator 64

  for (size_t i = 0; i < count; i++) {

    uint8_t pred = history_buffer_ptr[(buf_base + i) & buffer_mask];
    uint32_t diff = rabs(pred, c1); // 0..128
    uint32_t current = diff << 8;               // 8.8 fixed-point, 0..32768
    size_t ema_idx = ema_start + i;
    uint32_t r = ema_buf[ema_idx];
    r = ((r * ema_one_minus_alpha) + (current * ema_alpha)) >> 6; // divide by 64 to renormalize
    ema_buf[ema_idx] = static_cast<uint16_t>(r);

    // Note: iterating longest-to-shortest means on equal scores, longer periods win
    //       this way we'll start at the beginning of a sequence, not at the end
    if (r < match_score[1]) {
      if (r < match_score[0]) {
        match_index[1] = match_index[0];
        match_index[0] = ema_idx;
        match_score[1] = match_score[0];
        match_score[0] = r;
      }
      else {
        match_index[1] = ema_idx;
        match_score[1] = r;
      }
    }
  }
}


namespace {

constexpr size_t BLOCK_SIZE = 128;                     // values per block
constexpr size_t MAX_BLOCKS = 65536 / BLOCK_SIZE;      // count <= 65536

// One EMA step in 16-bit arithmetic (the form the compiler can vectorize):
//   (r * (64 - alpha) + (diff << 8) * alpha) >> 6  ==  4 * alpha * diff + ((r * (64 - alpha) * 1024) >> 16)
// exactly, for every r in 0..65535 and alpha in 1..64 ((diff << 8) * alpha is divisible by 64).
inline uint16_t ema_step(const uint16_t r, const uint8_t diff, const uint16_t weight_diff, const uint16_t weight_r) {
  const uint16_t r_part = static_cast<uint16_t>((static_cast<uint32_t>(r) * weight_r) >> 16);
  return static_cast<uint16_t>(weight_diff * diff + r_part);
}

inline void top2_step(const uint32_t idx, const uint32_t r, uint32_t* match_index, uint32_t* match_score) {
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
}

// The top-2 search over the updated buffer, visiting only the blocks that can hold one of the two
// lowest scores: a block is skipped when its minimum is above the second smallest block minimum
// (an upper bound of the second-best score), or not below the current second-best score.
// The visited blocks are scanned in index order with the sequential top-2 update (strict <, the
// longest period - lowest index - first), so the result is the same as that of a full scan.
void find_top2(
  const uint16_t* ema_buf,
  const size_t count,
  const uint16_t* block_min,
  uint32_t* match_index,
  uint32_t* match_score) {

  const size_t num_blocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;

  // limit: the second smallest block minimum
  uint32_t min0 = UINT16_MAX;
  uint32_t limit = UINT16_MAX;
  for (size_t b = 0; b < num_blocks; b++) {
    const uint32_t m = block_min[b];
    if (m < limit) {
      if (m < min0) {
        limit = min0;
        min0 = m;
      }
      else {
        limit = m;
      }
    }
  }

  match_index[0] = 0; // index of the period with the lowest EMA score
  match_index[1] = 0; // index of the period with the second-lowest EMA score
  match_score[0] = UINT16_MAX;
  match_score[1] = UINT16_MAX;

  for (size_t b = 0; b < num_blocks; b++) {
    if (block_min[b] > limit || block_min[b] >= match_score[1])
      continue;
    const size_t end = (b + 1) * BLOCK_SIZE < count ? (b + 1) * BLOCK_SIZE : count;
    for (size_t i = b * BLOCK_SIZE; i < end; i++)
      top2_step(static_cast<uint32_t>(i), ema_buf[i], match_index, match_score);
  }
}

} // namespace

// Scalar EMA update for two buffers over a contiguous block (no ring-buffer masking).
// Processes slow and fast EMA buffers in a single pass for cache efficiency.
// The update loop has no branches (it vectorizes) and records the minimum of each block of
// BLOCK_SIZE values; find_top2 then visits only the blocks that can hold the top-2.
// See update_with_wrapping for the fixed-point layout.
void SimilarityEmaFunctions_Scalar::update_and_find(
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
)
{
  assert(count <= 65536);
  assert(ema_alpha1 >= 1 && ema_alpha1 <= 64 && ema_alpha2 >= 1 && ema_alpha2 <= 64);

  const uint16_t weight_diff1 = static_cast<uint16_t>(4 * ema_alpha1);           // 4 * alpha
  const uint16_t weight_r1 = static_cast<uint16_t>((64 - ema_alpha1) * 1024);    // (1 - alpha), 0.16 fixed-point
  const uint16_t weight_diff2 = static_cast<uint16_t>(4 * ema_alpha2);
  const uint16_t weight_r2 = static_cast<uint16_t>((64 - ema_alpha2) * 1024);

  uint16_t block_min1[MAX_BLOCKS];
  uint16_t block_min2[MAX_BLOCKS];

  const size_t num_blocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
  for (size_t b = 0; b < num_blocks; b++) {
    const size_t end = (b + 1) * BLOCK_SIZE < count ? (b + 1) * BLOCK_SIZE : count;
    uint16_t min1 = UINT16_MAX;
    uint16_t min2 = UINT16_MAX;
    for (size_t i = b * BLOCK_SIZE; i < end; i++) {
      const int8_t signed_diff = static_cast<int8_t>(static_cast<uint8_t>(history_buffer_ptr[i] - c1));
      const uint8_t diff = static_cast<uint8_t>(signed_diff < 0 ? -signed_diff : signed_diff); // rabs: 0..128
      const uint16_t r1 = ema_step(ema_buf1[i], diff, weight_diff1, weight_r1);
      const uint16_t r2 = ema_step(ema_buf2[i], diff, weight_diff2, weight_r2);
      ema_buf1[i] = r1;
      ema_buf2[i] = r2;
      min1 = r1 < min1 ? r1 : min1;
      min2 = r2 < min2 ? r2 : min2;
    }
    block_min1[b] = min1;
    block_min2[b] = min2;
  }

  find_top2(ema_buf1, count, block_min1, match_index1, match_score1);
  find_top2(ema_buf2, count, block_min2, match_index2, match_score2);
}
