#include "SparseMatchModel.hpp"

SparseMatchModel::SparseMatchModel(const Shared* const sh, const uint64_t size) : shared(sh),
  table(size / sizeof(uint32_t)),
  mapL{ sh,nLSM,17,64 },  /* LargeStationaryMap: Contexts, HashMaskBits, Scale */
  maps{ /* StationaryMap: BitsOfContext, InputBits, Scale=64, Rate=16  */
    {sh,17,4}, {sh,8,1}, {sh,19,1}
  },
  hashBits(ilog2(uint32_t(size / sizeof(uint32_t))))
{
  assert(isPowerOf2(size));
}

void SparseMatchModel::update() {
  // update sparse hashes
  INJECT_SHARED_blockType
  const bool isText = isTEXT(blockType);
  const uint32_t first = isText ? 0 : 1;
  const uint32_t last = first + numHashes;   // exclusive: 0..1 for TEXT, 1..2 for BIN

  INJECT_SHARED_buf
  for (uint32_t i = first; i < last; i++) {
    uint64_t hash = i;
    for (uint32_t j = 0, k = sparse[i].offset + 1; j < sparse[i].minLen; j++, k++) {
      hash = combine64(hash, static_cast<uint8_t>(buf(k) & sparse[i].bitMask));
    }
    hashes[i] = finalize64(hash, hashBits);
  }
  // extend current match, if available
  if( length != 0 ) {
    index++;
    if( length < MaxLen ) {
      length++;
    }
  }
  // or find a new match
  else {
    for (uint32_t i = first; i < last; i++) {   // match search
      index = table[hashes[i]];
      if( index > 0 ) {
        uint32_t offset = sparse[i].offset + 1;
        while( length < sparse[i].minLen && ((buf(offset) ^ buf[index - offset]) & sparse[i].bitMask) == 0 ) {
          length++;
          offset++;
        }
        if( length >= sparse[i].minLen ) {
          length -= (sparse[i].minLen - 1);
          hashIndex = i;
          break;
        }
      }
      length = index = 0;
    }
  }
  // update position information in hashtable
  INJECT_SHARED_pos
    for (uint32_t i = first; i < last; i++) {   // table update
    table[hashes[i]] = pos;
  }

  INJECT_SHARED_c1
  expectedByte = length != 0 ? buf[index] : 0;
  if( valid ) {
    INJECT_SHARED_y
    iCtx8 += y;
    iCtx16 += c1;
  }
  valid = length > 1; // only predict after at least one byte following the match
  if( valid ) {
    INJECT_SHARED_c0
    INJECT_SHARED_c4
    mapL.set(hash(expectedByte, c0, c4 &0xffff, ilog2(length + 1) * (numHashes + 1) + hashIndex));
    const uint32_t c1ExpectedByte = (c1 << 8) | expectedByte;
    maps[0].set(c1ExpectedByte);
    iCtx8 = c1ExpectedByte;
    iCtx16 = c1ExpectedByte;
    maps[1].set(iCtx8());
    maps[2].set(iCtx16());
  }
}

void SparseMatchModel::mix(Mixer &m) {
  INJECT_SHARED_c0
  INJECT_SHARED_bpos
  const uint8_t b = c0 << (8 - bpos);
  if( bpos == 0 ) {
    update();
  } else if( valid ) {
    INJECT_SHARED_c1
    INJECT_SHARED_c4
    mapL.set(hash(expectedByte, c0, c4 & 0xffff, ilog2(length + 1) * (numHashes + 1) + hashIndex));
    if( bpos == 4 ) {
      maps[0].set(0x10000 | ((expectedByte ^ uint8_t(c0 << 4)) << 8) | c1);
    }
    INJECT_SHARED_y
    iCtx8 += y;
    iCtx8 = (bpos << 16) | (c1 << 8) | (expectedByte ^ b);
    maps[1].set(iCtx8());
    maps[2].set((bpos << 16) | (iCtx16() ^ uint32_t(b | (b << 8))));
  }

  // check if next bit matches the prediction, accounting for the required bitmask
  if( length > 0 && (((expectedByte ^ b) & sparse[hashIndex].bitMask) >> (8 - bpos)) != 0 ) {
    length = 0;
  }

  if( valid ) {
    if( length > 1 && ((sparse[hashIndex].bitMask >> (7 - bpos)) & 1) > 0 ) {
      const int expectedBit = (expectedByte >> (7 - bpos)) & 1;
      const int sign = 2 * expectedBit - 1;
      m.add(sign * (min(length - 1, 64) << 4)); // +/- 16..1024
      m.add(sign * (1 << min(length - 2, 3)) * min(length - 1, 8) << 4); // +/- 16..1024
      m.add(sign * 512);
    } else {
      m.add(0);
      m.add(0);
      m.add(0);
    }
    mapL.mix(m);
    for( int i = 0; i < nSM; i++ ) {
      maps[i].mix(m);
    }
  } else {
    for( int i = 0; i < MIXERINPUTS; i++ ) {
      m.add(0);
    }
  }
}
