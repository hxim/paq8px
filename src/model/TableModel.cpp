#include "TableModel.hpp"

// minimum of two integers of possibly different types (min() of Utils is ambiguous for mixed types)
template<typename A, typename B> static inline uint32_t tmin(const A a, const B b) {
  return static_cast<uint32_t>(static_cast<int64_t>(a) < static_cast<int64_t>(b) ? a : b);
}

static constexpr double pow10tab[19] = {
  1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18
};

static bool isDigit(const uint8_t c) { return c >= '0' && c <= '9'; }
static bool isLetter(const uint8_t c) { return (c | 0x20) >= 'a' && (c | 0x20) <= 'z'; }

TableModel::TableModel(const Shared* const sh, const uint64_t size) :
  shared(sh), cm(sh, size, nCM, 64),
  dmaps{ {sh, 16, 1}, {sh, 16, 1}, {sh, 16, 1}, {sh, 16, 1}, {sh, 16, 1}, {sh, 16, 1} } {
  for (int k = 0; k < nSep; k++) {
    sepFieldStart(k, 0) = 0;
  }
}

uint8_t TableModel::sepChar(const int k) {
  static const uint8_t s[nSep] = {'\t', ',', ';', '|', ' '};
  return s[k];
}

// start position of field f of the current line when the line is split by separator sepIdx
uint32_t &TableModel::sepFieldStart(const int sepIdx, const uint32_t field) {
  return sepFieldStarts[static_cast<uint64_t>(sepIdx) * (MAXFIELDS + 1) + field];
}

// index of a column in the per-column arrays that have an entry for every field of every schema
uint32_t TableModel::streamSlot(const int schemaIdx, const uint32_t field) {
  return static_cast<uint32_t>(schemaIdx) * (MAXFIELDS + 1) + (field < MAXFIELDS ? field : MAXFIELDS);
}

// index of a column in the hashed per-column arrays (4096 entries)
uint32_t TableModel::columnSlot(const int schemaIdx, const uint32_t field) const {
  const Schema &sc = schemas[schemaIdx];
  return finalize64(hash(sc.sepIdx, sc.nFields, tmin(field, static_cast<uint32_t>(MAXFIELDS))), 12);
}

//////////////////////////// line parsing and schemas ////////////////////////////

/**
 * Updates the separator counts and field start positions of the current line with byte c1 (at pos-1).
 * @return true when c1 ended the line
 */
bool TableModel::parseByte(const uint8_t c1, const uint32_t pos) {
  if (c1 == '\n') {
    if (curSchema >= 0 && curField != 0xffffffff && pos - 1 >= curFieldStart) {
      // end of the last field of the line
      updateNumStats(curSchema, curField, curFieldStart, tmin(pos - 1 - curFieldStart, 255));
      streamAppend(streamSlot(curSchema, curField), SYM_END);
    }
    endOfLine(pos - 1);
    for (int k = 0; k < nSep; k++) {
      sepCount[k] = 0;
      sepFieldStart(k, 0) = pos;
    }
    lineStart = pos;
    inQuote = false;
    lastWasSpace = true;
    lineHasToken = false;
    headShape = 0;
    return true;
  }

  if (c1 == '"') {
    inQuote = !inQuote;
  }
  if (sepCount[SPACE_SEP] < 2) {
    // character classes of the first two space-separated fields (for the ragged schema)
    const uint8_t cls = isDigit(c1) ? '0' : (c1 >= 'A' && c1 <= 'Z') ? 'A' : (c1 >= 'a' && c1 <= 'z') ? 'a' : c1;
    headShape = combine64(headShape, cls);
  }
  if (!inQuote) {
    for (int k = 0; k < SPACE_SEP; k++) {
      if (c1 == sepChar(k) && sepCount[k] < MAXFIELDS) {
        sepCount[k]++;
        sepFieldStart(k, sepCount[k]) = pos;
      }
    }
    // a run of spaces after a token is a separator; the region of the next field starts at its first space
    if (c1 == ' ') {
      if (!lastWasSpace && lineHasToken && sepCount[SPACE_SEP] < MAXFIELDS) {
        sepCount[SPACE_SEP]++;
        sepFieldStart(SPACE_SEP, sepCount[SPACE_SEP]) = pos - 1;
      }
      lastWasSpace = true;
    } else {
      lastWasSpace = false;
      lineHasToken = true;
    }
  }
  return false;
}

int TableModel::findSchema(const int sepIdx, const uint32_t n) const {
  for (int s = 0; s < NSCHEMA; s++) {
    if (schemas[s].used && schemas[s].sepIdx == sepIdx && schemas[s].nFields == n) {
      return s;
    }
  }
  return -1;
}

// allocates a schema slot (the least recently used one when all slots are taken)
int TableModel::allocSchema(const int sepIdx, const uint32_t n) {
  int best = 0;
  for (int s = 0; s < NSCHEMA; s++) {
    if (!schemas[s].used) {
      best = s;
      break;
    }
    if (schemas[s].lastUse < schemas[best].lastUse) {
      best = s;
    }
  }
  // unlink references to the evicted schema
  for (int s = 0; s < NSCHEMA; s++) {
    if (schemas[s].nextDiff == best) {
      schemas[s].nextDiff = -1;
    }
  }
  if (prevSchema == best) {
    prevSchema = -1;
  }
  Schema &sc = schemas[best];
  sc.used = true;
  sc.sepIdx = static_cast<uint8_t>(sepIdx);
  sc.nFields = n;
  sc.hits = 0;
  sc.nextDiff = -1;
  sc.lastRunLen = 0;
  sc.newest = 0;
  for (int i = 0; i < NLINES; i++) {
    sc.lines[i].valid = false;
  }
  return best;
}

/**
 * Chooses the separator of the line that has just ended.
 * A separator is accepted when its count equals its count in the previous line, or when its
 * (separator, count) schema is known (for spaces: and it occurred in runs of lines before).
 * Space-separated lines with varying counts are accepted as "ragged" when the shape of their first two
 * fields equals that of the previous line.
 * @param schema the schema of the line if it was already looked up, otherwise -1
 * @param key the field count of the schema (or RAGGED)
 * @return the separator index, or -1 when the line is not part of a table
 */
int TableModel::chooseSeparator(int &schema, uint32_t &key) const {
  schema = -1;
  key = 0;
  for (int k = 0; k < nSep; k++) {
    const uint32_t c = sepCount[k];
    if (c == 0) {
      continue;
    }
    if (c == prevSepCount[k]) {
      key = c;
      return k;
    }
    const int s = findSchema(k, c);
    if (s >= 0 && schemas[s].hits >= 2 && (k != SPACE_SEP || schemas[s].lastRunLen >= 2 || s == prevSchema)) {
      schema = s;
      key = c;
      return k;
    }
  }
  if (sepCount[SPACE_SEP] >= 2 && headShape == prevHeadShape) {
    key = RAGGED;
    return SPACE_SEP;
  }
  return -1;
}

// remembers the field positions of the line that has just ended as the newest line of its schema
void TableModel::storeLine(const int schema, const int sepIdx, const uint32_t nlPos) {
  Schema &sc = schemas[schema];
  sc.hits++;
  sc.lastUse = lineCounter;
  sc.newest = (sc.newest + 1) % NLINES;
  LineRec &l = sc.lines[sc.newest];
  l.nFields = sepCount[sepIdx];
  for (uint32_t f = 0; f <= l.nFields && f <= MAXFIELDS; f++) {
    l.fstart[f] = sepFieldStart(sepIdx, f);
  }
  l.lineEnd = nlPos;
  l.valid = true;
}

// remembers the line that has just ended for the key-row lookup, indexed by the values of its first fields
void TableModel::storeRingLine(const int sepIdx, const uint32_t nlPos) {
  const uint32_t n = sepCount[sepIdx];
  RingLine &r = ring[lineCounter % NRING];
  r.nFields = tmin(n, RINGFIELDS);
  for (uint32_t f = 0; f <= r.nFields; f++) {
    r.fstart[f] = sepFieldStart(sepIdx, f);
  }
  r.lineEnd = r.nFields == n ? nlPos : sepFieldStart(sepIdx, r.nFields + 1) - 1;
  r.lineNo = lineCounter;
  r.sepIdx = static_cast<uint8_t>(sepIdx);
  const uint32_t adj = sepIdx == SPACE_SEP ? 0 : 1;
  for (uint32_t kf = 0; kf < NKEY && kf < n; kf++) {
    const uint32_t start = sepFieldStart(sepIdx, kf);
    const uint64_t key = hash(sepIdx, kf, regionHash(start, sepFieldStart(sepIdx, kf + 1) - adj - start));
    keyTable[finalize64(key, 16)] = lineCounter + 1;
  }
}

void TableModel::endOfLine(const uint32_t nlPos) {
  int sch;
  uint32_t key;
  const int sepIdx = chooseSeparator(sch, key);
  prevHeadShape = headShape;
  if (sepIdx >= 0) {
    if (sch < 0) {
      sch = findSchema(sepIdx, key);
    }
    if (sch < 0) {
      sch = allocSchema(sepIdx, key);
    }
    storeLine(sch, sepIdx, nlPos);
    if (sepCount[sepIdx] >= 1) {
      storeRingLine(sepIdx, nlPos);
    }
    // schema transitions
    if (prevSchema >= 0 && prevSchema != sch) {
      schemas[prevSchema].nextDiff = sch;
      schemas[prevSchema].lastRunLen = runLen;
      runLen = 1;
    } else if (prevSchema == sch) {
      runLen++;
    } else {
      runLen = 1;
    }
    prevSchema = sch;
  } else {
    if (prevSchema >= 0) {
      schemas[prevSchema].nextDiff = -1;
      schemas[prevSchema].lastRunLen = runLen;
    }
    prevSchema = -1;
    runLen = 0;
  }
  for (int k = 0; k < nSep; k++) {
    prevSepCount[k] = sepCount[k];
  }
  lineCounter++;

  // predict the schema of the next line: the same schema, except after a single line of a schema that
  // also occurred as a single line before: then the schema that followed it last time
  curSchema = -1;
  if (prevSchema >= 0) {
    const Schema &sc = schemas[prevSchema];
    curSchema = runLen == 1 && sc.lastRunLen == 1 && sc.nextDiff >= 0 ? sc.nextDiff : prevSchema;
  }
}

/**
 * Region of field f in line l. For non-space separators the field starts right after the separator,
 * for space-separated lines the region of field f > 0 starts at the first space of the preceding run
 * (so right-aligned padding belongs to the field and fixed-width columns stay aligned).
 */
void TableModel::fieldRegion(const LineRec &l, const int sepIdx, const uint32_t f, uint32_t &start, uint32_t &len,
                             bool &valid) const {
  valid = l.valid && f <= l.nFields;
  if (!valid) {
    start = len = 0;
    return;
  }
  start = l.fstart[f];
  const uint32_t end = f < l.nFields ? l.fstart[f + 1] - (sepIdx == SPACE_SEP ? 0 : 1) : l.lineEnd;
  len = tmin(end - start, 255);
}

// hash of a field value, and its shape: integer/fraction digits, decimal point, sign, letters, leading spaces
uint64_t TableModel::fieldValueHash(const uint32_t start, const uint32_t len, uint32_t &shape) const {
  INJECT_SHARED_buf
  uint64_t h = 0;
  int iD = 0, fD = 0, lead = 0;
  bool dot = false, sign = false, letter = false, tok = false;
  const uint32_t n = len < 32 ? len : 32;
  for (uint32_t i = 0; i < n; i++) {
    const uint8_t c = buf[start + i];
    h = combine64(h, c);
    if (c == ' ' && !tok) {
      lead++;
      continue;
    }
    tok = true;
    if (isDigit(c)) {
      if (dot) {
        fD++;
      } else {
        iD++;
      }
    } else if (c == '.') {
      dot = true;
    } else if (c == '-' || c == '+') {
      sign = true;
    } else {
      letter = true;
    }
  }
  h = combine64(h, len);
  shape = tmin(iD, 15) | tmin(fD, 7) << 4 | dot << 7 | sign << 8 | letter << 9 | tmin(lead, 7) << 10;
  return h;
}

uint64_t TableModel::regionHash(const uint32_t start, const uint32_t len) const {
  INJECT_SHARED_buf
  uint64_t h = 0;
  const uint32_t n = len < 48 ? len : 48;
  for (uint32_t i = 0; i < n; i++) {
    h = combine64(h, buf[start + i]);
  }
  return combine64(h, len);
}

// the byte at position fpos of a region; SYM_END | terminator at its end; SYM_BEYOND after it
uint32_t TableModel::regionSym(const uint32_t start, const uint32_t len, const bool valid, const uint32_t fpos) const {
  INJECT_SHARED_buf
  if (!valid) {
    return SYM_NONE;
  }
  if (fpos < len) {
    return buf[start + fpos];
  }
  return fpos == len ? SYM_END | buf[start + len] : SYM_BEYOND;
}

//////////////////////////// fields ////////////////////////////

// the current field has ended: it becomes the left neighbour of the next field
void TableModel::endField(const uint32_t nextFieldStart, const int sepIdx) {
  streamAppend(streamSlot(curSchema, curField), SYM_END);
  lStart = curFieldStart;
  lLen = tmin(nextFieldStart - curFieldStart - (sepIdx == SPACE_SEP ? 0 : 1), 255);
  lValid = true;
  updateNumStats(curSchema, curField, lStart, lLen);
  const bool eq = aValid && aboveMatch && lLen == aLen;
  rowEq = ((rowEq << 1) | eq) & 0xf;
  if (curField == 0) {
    rowEq |= eq << 4;
  }
}

void TableModel::startField(const uint32_t field, const uint32_t fieldStart) {
  curField = field;
  curFieldStart = fieldStart;
  prefixHash = 0;
  aValid = a2Valid = false;
  aboveValHash = above2ValHash = 0;
  aboveShape = 0;
  if (curSchema >= 0) {
    const Schema &sc = schemas[curSchema];
    fieldRegion(sc.lines[sc.newest], sc.sepIdx, curField, aStart, aLen, aValid);
    fieldRegion(sc.lines[(sc.newest + NLINES - 1) % NLINES], sc.sepIdx, curField, a2Start, a2Len, a2Valid);
    uint32_t above2Shape;
    if (aValid) {
      aboveValHash = fieldValueHash(aStart, aLen, aboveShape);
    }
    if (a2Valid) {
      above2ValHash = fieldValueHash(a2Start, a2Len, above2Shape);
    }
  }
  intDigits = fracDigits = leadSpaces = 0;
  dotSeen = signSeen = letterSeen = otherSeen = digitSeen = false;
  aboveMatch = leftMatch = true;
  predOk = true;
  setupCandidates();
}

void TableModel::updateFieldShape(const uint8_t c1) {
  if (c1 == ' ' && !digitSeen && !letterSeen && !dotSeen && !signSeen) {
    leadSpaces++;
  } else if (isDigit(c1)) {
    digitSeen = true;
    if (dotSeen) {
      fracDigits++;
    } else {
      intDigits++;
    }
  } else if (c1 == '.' || c1 == ',') {
    dotSeen = true;
  } else if (c1 == '-' || c1 == '+') {
    signSeen = true;
  } else if (isLetter(c1)) {
    letterSeen = true;
  } else if (c1 != '"') { // quotes are not counted
    otherSeen = true;
  }
}

// does the field so far (ending with c1 at pos-1) still equal the beginning of the above / left field?
void TableModel::updateMatch(const uint32_t pos, const uint8_t c1) {
  INJECT_SHARED_buf
  if (pos == 0 || pos - 1 < curFieldStart) {
    return;
  }
  const uint32_t j = pos - 1 - curFieldStart;
  aboveMatch = aboveMatch && aValid && j < aLen && buf[aStart + j] == c1;
  leftMatch = leftMatch && lValid && j < lLen && buf[lStart + j] == c1;
}

//////////////////////////// candidates ////////////////////////////

void TableModel::setupCandidates() {
  for (int c = 0; c < NCAND; c++) {
    candValid[c] = false;
    candMatch[c] = true;
    candDiff[c] = 0;
  }
  if (curSchema < 0) {
    return;
  }
  const Schema &sc = schemas[curSchema];
  const int sepIdx = sc.sepIdx;
  const uint32_t adj = sepIdx == SPACE_SEP ? 0 : 1;

  // fields k-1, k-2, k-3 of the current line
  for (uint32_t d = 1; d <= 3; d++) {
    if (curField >= d) {
      const int c = C_LEFT1 + static_cast<int>(d) - 1;
      const uint32_t f = curField - d;
      candStart[c] = sepFieldStart(sepIdx, f);
      candLen[c] = tmin(sepFieldStart(sepIdx, f + 1) - adj - candStart[c], 255);
      candValid[c] = true;
    }
  }

  // fields of the lines above
  const LineRec &a = sc.lines[sc.newest];
  const LineRec &a2 = sc.lines[(sc.newest + NLINES - 1) % NLINES];
  fieldRegion(a, sepIdx, curField, candStart[C_ABOVE], candLen[C_ABOVE], candValid[C_ABOVE]);
  if (curField >= 1) {
    fieldRegion(a, sepIdx, curField - 1, candStart[C_ABOVE_LEFT], candLen[C_ABOVE_LEFT], candValid[C_ABOVE_LEFT]);
  }
  fieldRegion(a, sepIdx, curField + 1, candStart[C_ABOVE_RIGHT], candLen[C_ABOVE_RIGHT], candValid[C_ABOVE_RIGHT]);
  fieldRegion(a2, sepIdx, curField, candStart[C_ABOVE2], candLen[C_ABOVE2], candValid[C_ABOVE2]);
  if (curField >= 2) {
    fieldRegion(a, sepIdx, curField - 2, candStart[C_ABOVE_LEFT2], candLen[C_ABOVE_LEFT2], candValid[C_ABOVE_LEFT2]);
  }

  setupKeyCandidates(sepIdx, adj);
  refSlot = columnSlot(curSchema, curField) * NCAND;

  // numeric predictions are rendered in the format of the field above
  for (int vi = 0; vi < NVIRT; vi++) {
    vpredOk[vi] = false;
  }
  vpredSlot = 0xffffffff;
  if (candValid[C_ABOVE]) {
    NumInfo tA;
    CompInfo cA;
    if (parseNum(candStart[C_ABOVE], candLen[C_ABOVE], tA)) {
      setupNumericPredictions(tA);
    } else if (parseComp(candStart[C_ABOVE], candLen[C_ABOVE], cA)) {
      setupCompositePredictions(cA);
    }
  }
}

/**
 * Key-row lookup. When field kf (0..NKEY-1) of the current line has ended, the most recent line with the
 * same value in field kf is looked up; field k of that line is a candidate for every later field k.
 */
void TableModel::setupKeyCandidates(const int sepIdx, const uint32_t adj) {
  if (curField >= 1 && curField <= NKEY) {
    const uint32_t kf = curField - 1;
    keyLine[kf] = -1;
    const uint32_t start = sepFieldStart(sepIdx, kf);
    const uint64_t key = hash(sepIdx, kf, regionHash(start, sepFieldStart(sepIdx, kf + 1) - adj - start));
    const uint32_t v = keyTable[finalize64(key, 16)];
    if (v != 0) {
      const uint32_t ln = v - 1;
      const RingLine &r = ring[ln % NRING];
      // keys other than the first field are ignored when they just point to the previous line
      const bool usable = kf == 0 || ln + 1 != lineCounter;
      if (r.lineNo == ln && lineCounter - ln <= NRING && r.sepIdx == sepIdx && usable) {
        keyLine[kf] = static_cast<int>(ln % NRING);
      }
    }
  }
  for (uint32_t kf = 0; kf < NKEY; kf++) {
    if (keyLine[kf] < 0 || curField <= kf) {
      continue;
    }
    const RingLine &r = ring[keyLine[kf]];
    if (curField <= r.nFields) {
      const int c = C_KEY + static_cast<int>(kf);
      candStart[c] = r.fstart[curField];
      const uint32_t end = curField < r.nFields ? r.fstart[curField + 1] - adj : r.lineEnd;
      candLen[c] = tmin(end - candStart[c], 255);
      candValid[c] = true;
    }
  }
}

/**
 * Updates the candidates with byte c1 at position j of the current field: the "still equal" flag, the
 * digit-wise difference, and the adaptive score of the candidate in this column.
 */
void TableModel::scoreCandidates(const uint32_t j, const uint8_t c1) {
  for (int c = 0; c < NCAND; c++) {
    if (!candValid[c]) {
      continue;
    }
    const uint8_t b = j < candLen[c] ? candAt(c, j) : 0;
    const bool hit = j < candLen[c] && b == c1;
    candMatch[c] = candMatch[c] && hit;
    if (candDiff[c] != DIFF_MISMATCH) {
      const bool d1 = isDigit(c1), d2 = isDigit(b);
      if (d1 && d2) {
        const int d = candDiff[c] * 10 + (c1 - b);
        candDiff[c] = static_cast<int8_t>(d > 3 ? 3 : d < -3 ? -3 : d);
      } else if (d1 != d2 || c1 != b) {
        // padding space vs digit: right-aligned numbers of different length; otherwise a structural mismatch
        if (c1 == ' ' && d2) {
          candDiff[c] = -3;
        } else if (b == ' ' && d1) {
          candDiff[c] = 3;
        } else {
          candDiff[c] = DIFF_MISMATCH;
        }
      }
    }
    uint16_t &score = refScore[refSlot + c];
    if (hit) {
      score += (65535 - score) >> 5;
    } else {
      score -= score >> 5;
    }
  }
}

uint8_t TableModel::candAt(const int c, const uint32_t j) const {
  return c >= NREAL ? vbuf[c - NREAL][j] : shared->buf[candStart[c] + j];
}

// the byte that terminates candidate c
uint8_t TableModel::candTerm(const int c) const {
  return c >= NREAL ? vbuf[c - NREAL][candLen[c]] : shared->buf[candStart[c] + candLen[c]];
}

// the byte of candidate c at position fpos (or SYM_*)
uint32_t TableModel::candSym(const int c, const uint32_t fpos) const {
  if (c < 0) {
    return SYM_NONE;
  }
  if (fpos < candLen[c]) {
    return candAt(c, fpos);
  }
  return fpos == candLen[c] ? SYM_END | candTerm(c) : SYM_BEYOND;
}

// the valid candidates in [from, to) with the highest and second highest score in this column
int TableModel::bestCandidate(const int from, const int to, int &second) const {
  int best = -1;
  second = -1;
  for (int c = from; c < to; c++) {
    if (!candValid[c]) {
      continue;
    }
    if (best < 0 || refScore[refSlot + c] > refScore[refSlot + best]) {
      second = best;
      best = c;
    } else if (second < 0 || refScore[refSlot + c] > refScore[refSlot + second]) {
      second = c;
    }
  }
  return best;
}

//////////////////////////// numbers ////////////////////////////

double TableModel::NumInfo::v() const {
  const double x = static_cast<double>(m) / pow10tab[d];
  return neg ? -x : x;
}

// number = [spaces][quote/bracket/$][sign]digits[.digits][suffix without digits]
bool TableModel::parseNum(const uint32_t start, const uint32_t len, NumInfo &ni) const {
  INJECT_SHARED_buf
  ni = NumInfo();
  if (len == 0 || len > 48) {
    return false;
  }
  uint32_t i = 0;
  while (i < len && buf[start + i] == ' ') {
    i++;
  }
  ni.lead = i;
  while (i < len) {
    const uint8_t c = buf[start + i];
    if (c != '"' && c != '\'' && c != '(' && c != '[' && c != '$') {
      break;
    }
    i++;
  }
  ni.numStart = i;
  if (i < len && (buf[start + i] == '-' || buf[start + i] == '+')) {
    ni.neg = buf[start + i] == '-';
    i++;
  }
  int digits = 0, frac = 0;
  uint32_t intD = 0;
  bool dot = false, firstZero = false;
  // ',' is a decimal mark only when it is not the field separator
  const uint8_t sepCh = curSchema >= 0 ? sepChar(schemas[curSchema].sepIdx) : 0;
  for (; i < len; i++) {
    const uint8_t c = buf[start + i];
    if (isDigit(c)) {
      if (digits >= 18) {
        return false;
      }
      if (!dot && intD == 0 && c == '0') {
        firstZero = true;
      }
      ni.m = ni.m * 10 + (c - '0');
      digits++;
      if (dot) {
        frac++;
      } else {
        intD++;
      }
    } else if (!dot && (c == '.' || (c == ',' && sepCh != ','))) {
      dot = true;
      ni.dec = c;
    } else {
      break;
    }
  }
  if (digits == 0) {
    return false;
  }
  ni.numLen = i - ni.numStart;
  for (uint32_t k = i; k < len; k++) {
    if (isDigit(buf[start + k])) {
      return false;
    }
  }
  if (len - i > 8) {
    return false;
  }
  ni.d = frac;
  ni.intDigits = intD;
  ni.zeroPad = firstZero && intD >= 2;
  ni.start = start;
  ni.len = len;
  ni.ok = true;
  return true;
}

// renders value v in the format of the template field t into numeric prediction vi
bool TableModel::render(const double v, const NumInfo &t, const int vi) {
  INJECT_SHARED_buf
  const double sc = v * pow10tab[t.d];
  if (!(sc > -9e17 && sc < 9e17)) {
    return false;
  }
  int64_t q = llround(sc);
  const bool neg = q < 0;
  if (neg) {
    q = -q;
  }
  char dig[24]; // digits in reverse order
  int n = 0;
  do {
    dig[n++] = static_cast<char>('0' + q % 10);
    q /= 10;
  } while (q > 0 || n <= t.d);

  uint8_t num[40];
  uint32_t nl = 0;
  if (neg) {
    num[nl++] = '-';
  }
  const int intLen = n - t.d;
  if (t.zeroPad) {
    for (int k = intLen; k < static_cast<int>(t.intDigits); k++) {
      num[nl++] = '0';
    }
  }
  for (int k = n - 1; k >= t.d; k--) {
    num[nl++] = static_cast<uint8_t>(dig[k]);
  }
  if (t.d > 0) {
    num[nl++] = t.dec;
    for (int k = t.d - 1; k >= 0; k--) {
      num[nl++] = static_cast<uint8_t>(dig[k]);
    }
  }

  // padding keeps the right alignment of the template
  uint32_t pad = 0;
  if (t.lead > 0) {
    const int64_t want = static_cast<int64_t>(t.lead) + t.numLen - nl;
    pad = want < 1 ? 1 : static_cast<uint32_t>(want);
  }
  const uint32_t prefLen = t.numStart - t.lead;
  const uint32_t sufStart = t.numStart + t.numLen;
  const uint32_t total = pad + prefLen + nl + (t.len - sufStart);
  if (total > VLEN) {
    return false;
  }
  uint8_t *o = vbuf[vi];
  uint32_t k = 0;
  for (uint32_t x = 0; x < pad; x++) {
    o[k++] = ' ';
  }
  for (uint32_t x = 0; x < prefLen; x++) {
    o[k++] = buf[t.start + t.lead + x];
  }
  for (uint32_t x = 0; x < nl; x++) {
    o[k++] = num[x];
  }
  for (uint32_t x = sufStart; x < t.len; x++) {
    o[k++] = buf[t.start + x];
  }
  o[k] = buf[t.start + t.len]; // the terminating byte of the template
  candStart[NREAL + vi] = 0;
  candLen[NREAL + vi] = k;
  candValid[NREAL + vi] = true;
  return true;
}

// renders a prediction and remembers its value for the error statistics
bool TableModel::renderPrediction(const double v, const NumInfo &t, const int vi) {
  vpred[vi] = v;
  vpredOk[vi] = render(v, t, vi);
  return vpredOk[vi];
}

void TableModel::setupNumericPredictions(const NumInfo &tA) {
  NumInfo tA2, tL, tAL, tL2, tAL2;
  const double A = tA.v();
  const bool okA2 = candValid[C_ABOVE2] && parseNum(candStart[C_ABOVE2], candLen[C_ABOVE2], tA2);
  const bool okL = candValid[C_LEFT1] && parseNum(candStart[C_LEFT1], candLen[C_LEFT1], tL);
  const bool okAL = candValid[C_ABOVE_LEFT] && parseNum(candStart[C_ABOVE_LEFT], candLen[C_ABOVE_LEFT], tAL);
  if (okA2) {
    renderPrediction(2 * A - tA2.v(), tA, V_TREND);
  }
  if (okL && okAL) {
    const double L = tL.v(), AL = tAL.v();
    if (AL != 0) {
      renderPrediction(A * L / AL, tA, V_PROPORTIONAL);
    }
    renderPrediction(A + L - AL, tA, V_ADDITIVE);
  }
  const uint32_t slot = refSlot / NCAND;
  if (colEmaOk[slot]) {
    renderPrediction(colEma[slot], tA, V_AVERAGE);
  }
  if (okL && colRatioOk[slot]) {
    renderPrediction(tL.v() * colRatio[slot], tA, V_RATIO);
  }
  const bool okL2 = candValid[C_LEFT2] && parseNum(candStart[C_LEFT2], candLen[C_LEFT2], tL2);
  const bool okAL2 = candValid[C_ABOVE_LEFT2] && parseNum(candStart[C_ABOVE_LEFT2], candLen[C_ABOVE_LEFT2], tAL2);
  if (okL2 && okAL2 && tAL2.v() != 0) {
    renderPrediction(A * tL2.v() / tAL2.v(), tA, V_PROPORTIONAL2);
  }
  if (okL && okL2) {
    const double L = tL.v(), L2 = tL2.v();
    renderPrediction(L + L2, tA, V_SUM);
    renderPrediction(L - L2, tA, V_DIFFERENCE);
    renderPrediction(L * L2, tA, V_PRODUCT);
    renderPrediction(2 * L - L2, tA, V_ROW_TREND);
    if (L2 != 0) {
      renderPrediction(L * L / L2, tA, V_ROW_GROWTH);
    }
  }
  if (okA2) {
    renderPrediction(A + (A - tA2.v()) * 0.5, tA, V_DAMPED_TREND);
  }

  // the best exact cross-column formula
  formStreak = 0;
  if (curField <= MAXFIELDS) {
    const Formula *F = &formulas[static_cast<uint64_t>(streamSlot(curSchema, curField)) * NFORM];
    int bk = -1;
    for (int k = 0; k < NFORM; k++) {
      if (F[k].op != OP_NONE && (bk < 0 || F[k].streak > F[bk].streak)) {
        bk = k;
      }
    }
    double fv;
    if (bk >= 0 && F[bk].streak >= 1 && formulaValue(F[bk], curField, fv) && render(fv, tA, V_FORMULA)) {
      formStreak = F[bk].streak;
    }
  }

  // error-aware combinations
  const uint32_t base = slot * NBASEV;
  double ws = 0, acc = 0;
  int bestI = -1;
  float bestE = 0;
  for (int vi = 0; vi < NBASEV; vi++) {
    if (!vpredOk[vi] || !errOk[base + vi]) {
      continue;
    }
    const double e = errEma[base + vi] + 1e-9 * (1 + (A < 0 ? -A : A));
    const double w = 1.0 / (e * e);
    ws += w;
    acc += w * vpred[vi];
    if (bestI < 0 || errEma[base + vi] < bestE) {
      bestI = vi;
      bestE = errEma[base + vi];
    }
  }
  if (ws > 0) {
    renderPrediction(acc / ws, tA, V_WEIGHTED);
  }
  if (bestI >= 0) {
    renderPrediction(vpred[bestI], tA, V_LOWEST_ERROR);
  }
  vpredSlot = slot;
}

void TableModel::setupCompositePredictions(const CompInfo &cA) {
  CompInfo cA2;
  const uint32_t slot = refSlot / NCAND;
  if (candValid[C_ABOVE2] && parseComp(candStart[C_ABOVE2], candLen[C_ABOVE2], cA2) && cA2.n == cA.n) {
    renderComp(2 * cA.val - cA2.val, cA, V_TREND);
  }
  if (compDeltaOk[slot] && compN[slot] == cA.n && compDelta[slot] > -1e18 && compDelta[slot] < 1e18) {
    renderComp(cA.val + llround(compDelta[slot]), cA, V_PROPORTIONAL);
  }
  renderComp(cA.val + 1, cA, V_ADDITIVE);
}

/**
 * A field has ended: updates the statistics of its column (prediction errors, moving average, ratio to the
 * left field, average increment of dates/times), the formulas and the value map of the row.
 */
void TableModel::updateNumStats(const int schemaIdx, const uint32_t field, const uint32_t start, const uint32_t len) {
  const uint32_t slot = columnSlot(schemaIdx, field);
  NumInfo fin;
  if (parseNum(start, len, fin)) {
    const double v = fin.v();
    if (field <= MAXFIELDS) {
      updateFormulas(schemaIdx, field, v, fin.d);
      rowVal[field] = v;
      rowValLine[field] = lineCounter + 1;
      int64_t kv;
      if (valKey(v, kv)) {
        vmapPut(kv, field);
      }
    }
    if (vpredSlot == slot) {
      const uint32_t base = slot * NBASEV;
      for (int vi = 0; vi < NBASEV; vi++) {
        if (!vpredOk[vi]) {
          continue;
        }
        const float e = static_cast<float>(vpred[vi] > v ? vpred[vi] - v : v - vpred[vi]);
        if (errOk[base + vi]) {
          errEma[base + vi] += (e - errEma[base + vi]) * 0.15f;
        } else {
          errEma[base + vi] = e;
          errOk[base + vi] = 1;
        }
      }
      vpredSlot = 0xffffffff;
    }
    if (colEmaOk[slot]) {
      colEma[slot] += (v - colEma[slot]) * 0.25;
    } else {
      colEma[slot] = v;
      colEmaOk[slot] = 1;
    }
    if (prevValOk && prevVal != 0) {
      const double r = v / prevVal;
      if (colRatioOk[slot]) {
        colRatio[slot] += (r - colRatio[slot]) * 0.25;
      } else {
        colRatio[slot] = r;
        colRatioOk[slot] = 1;
      }
    }
    prevValOk = true;
    prevVal = v;
  } else {
    prevValOk = false;
    CompInfo ci;
    if (parseComp(start, len, ci)) {
      if (compN[slot] == ci.n) {
        const double d = static_cast<double>(ci.val - compVal[slot]);
        if (compDeltaOk[slot]) {
          compDelta[slot] += (d - compDelta[slot]) * 0.2;
        } else {
          compDelta[slot] = d;
          compDeltaOk[slot] = 1;
        }
      } else {
        compDeltaOk[slot] = 0;
      }
      compVal[slot] = ci.val;
      compN[slot] = static_cast<uint8_t>(ci.n);
    }
  }
}

// composite number = [prefix without digits] digits (separator digits)+ [suffix without digits]
bool TableModel::parseComp(const uint32_t start, const uint32_t len, CompInfo &ci) const {
  INJECT_SHARED_buf
  ci = CompInfo();
  if (len < 3 || len > 48) {
    return false;
  }
  uint32_t i = 0;
  while (i < len && !isDigit(buf[start + i])) {
    i++;
  }
  if (i > 8 || i == len) {
    return false;
  }

  // split into digit groups
  bool special = false; // at least one ':' '-' or '/' separator
  int n = 0;
  uint8_t sepBefore[MAXGROUPS]{}; // single-character separator before a group (0: none or longer)
  while (i < len) {
    if (n == MAXGROUPS) {
      return false;
    }
    ci.gStart[n] = i;
    while (i < len && isDigit(buf[start + i])) {
      i++;
    }
    ci.gLen[n] = i - ci.gStart[n];
    if (ci.gLen[n] > 9) {
      return false;
    }
    n++;
    const uint32_t s0 = i;
    while (i < len && !isDigit(buf[start + i])) {
      i++;
    }
    if (i == len) { // suffix
      if (len - s0 > 8) {
        return false;
      }
      break;
    }
    if (i - s0 > 6) {
      return false;
    }
    for (uint32_t k = s0; k < i; k++) {
      const uint8_t c = buf[start + k];
      if (c == ':' || c == '-' || c == '/') {
        special = true;
      }
    }
    if (n < MAXGROUPS) {
      sepBefore[n] = i - s0 == 1 ? buf[start + s0] : 0;
    }
  }
  if (n < 2 || !special) {
    return false;
  }
  ci.n = n;

  // default radix: 10^width; zero padding
  for (int g = 0; g < n; g++) {
    int64_t r = 1;
    for (uint32_t k = 0; k < ci.gLen[g]; k++) {
      r *= 10;
    }
    ci.radix[g] = r;
    const bool lead0 = ci.gLen[g] >= 2 && buf[start + ci.gStart[g]] == '0';
    const bool dashOrDot = sepBefore[g] == '-' || sepBefore[g] == '.' || sepBefore[g] == ',' ||
                           (g + 1 < n && sepBefore[g + 1] == '-');
    ci.pad[g] = ci.gLen[g] >= 2 && (lead0 || dashOrDot);
  }

  // ':' chains, from the right: groups of width >= 3 at the end are fractions (radix 10^width), then
  // the 2-digit groups are seconds (60), minutes (60), hours (24); a chain of two 2-digit groups is hh:mm
  for (int g = n - 1; g >= 0;) {
    const bool inChain = sepBefore[g] == ':' || (g + 1 < n && sepBefore[g + 1] == ':');
    if (!inChain) {
      g--;
      continue;
    }
    int lo = g;
    while (lo > 0 && sepBefore[lo] == ':') {
      lo--;
    }
    int k = g;
    while (k >= lo && ci.gLen[k] >= 3) {
      k--;
    }
    int n2 = 0;
    for (int q = k; q >= lo && ci.gLen[q] == 2 && n2 < 3; q--) {
      n2++;
    }
    // (names like rad1..rad16 are macros in <dlgs.h>)
    static const int64_t radixHhMmSs[3] = {60, 60, 24}, radixHhMm[2] = {60, 24};
    const int64_t *chainRadix = n2 == 2 ? radixHhMm : radixHhMmSs;
    for (int r = 0; r < 3 && k >= lo; r++, k--) {
      if (ci.gLen[k] != 2) {
        break;
      }
      ci.radix[k] = chainRadix[r];
      ci.pad[k] = true;
    }
    g = lo - 1;
  }

  // date parts: 1-2 digit groups outside of time chains next to '-' '/' '.' when there is a 4-digit year
  bool hasYear = false;
  for (int g = 0; g < n; g++) {
    if (ci.gLen[g] == 4) {
      hasYear = true;
    }
  }
  if (hasYear) {
    for (int g = 0; g < n; g++) {
      if (ci.gLen[g] > 2 || ci.radix[g] == 60 || ci.radix[g] == 24) {
        continue;
      }
      const uint8_t sb = sepBefore[g], sa = g + 1 < n ? sepBefore[g + 1] : 0;
      if (sb == '-' || sb == '/' || sb == '.' || sa == '-' || sa == '/' || sa == '.') {
        ci.radix[g] = 32;
      }
    }
  }

  // the mixed-radix value is kept below 2^61 so that 2*a-b and a+delta cannot overflow
  constexpr int64_t LIM = INT64_C(1) << 61;
  int64_t v = 0;
  for (int g = 0; g < n; g++) {
    int64_t x = 0;
    for (uint32_t k = 0; k < ci.gLen[g]; k++) {
      x = x * 10 + (buf[start + ci.gStart[g] + k] - '0');
    }
    if (g > 0 && x >= ci.radix[g]) {
      return false;
    }
    if (v > (LIM - x) / ci.radix[g]) {
      return false;
    }
    v = v * ci.radix[g] + x;
  }
  ci.val = v;
  ci.start = start;
  ci.len = len;
  ci.ok = true;
  return true;
}

// renders a mixed-radix value in the format of the template field t into numeric prediction vi
bool TableModel::renderComp(int64_t v, const CompInfo &t, const int vi) {
  INJECT_SHARED_buf
  if (v < 0) {
    return false;
  }
  int64_t g[MAXGROUPS];
  for (int k = t.n - 1; k > 0; k--) {
    g[k] = v % t.radix[k];
    v /= t.radix[k];
  }
  if (v > 999999999) {
    return false;
  }
  g[0] = v;
  uint8_t *o = vbuf[vi];
  uint32_t p = 0;
  for (uint32_t x = 0; x < t.gStart[0]; x++) {
    o[p++] = buf[t.start + x];
  }
  for (int k = 0; k < t.n; k++) {
    char d[24]; // digits in reverse order
    int nd = 0;
    int64_t x = g[k];
    do {
      d[nd++] = static_cast<char>('0' + x % 10);
      x /= 10;
    } while (x > 0);
    if (t.pad[k]) {
      while (nd < static_cast<int>(t.gLen[k])) {
        d[nd++] = '0';
      }
    }
    if (p + nd + 8 > VLEN) {
      return false;
    }
    while (nd > 0) {
      o[p++] = static_cast<uint8_t>(d[--nd]);
    }
    // the separator (or suffix) after the group, copied from the template
    const uint32_t sepEnd = k + 1 < t.n ? t.gStart[k + 1] : t.len;
    for (uint32_t x2 = t.gStart[k] + t.gLen[k]; x2 < sepEnd; x2++) {
      if (p >= VLEN) {
        return false;
      }
      o[p++] = buf[t.start + x2];
    }
  }
  o[p] = buf[t.start + t.len]; // the terminating byte of the template
  candStart[NREAL + vi] = 0;
  candLen[NREAL + vi] = p;
  candValid[NREAL + vi] = true;
  return true;
}

//////////////////////////// formulas ////////////////////////////

// key of a value in the row value map (values are compared with 3 decimals)
bool TableModel::valKey(const double v, int64_t &k) {
  const double x = v * 1000.0;
  if (!(x > -9e15 && x < 9e15)) {
    return false;
  }
  k = llround(x);
  return true;
}

void TableModel::vmapPut(const int64_t k, const uint32_t field) {
  uint32_t h = static_cast<uint32_t>(hash(static_cast<uint64_t>(k)) >> (64 - VMAPBITS));
  for (int probe = 0; probe < 8; probe++, h = (h + 1) & ((1u << VMAPBITS) - 1)) {
    VEntry &e = vmap[h];
    if (e.line != lineCounter + 1 || e.key == k) {
      e.key = k;
      e.line = lineCounter + 1;
      e.field = static_cast<uint16_t>(field);
      return;
    }
  }
}

// the most recent field of the current row with value key k (or -1)
int TableModel::vmapGet(const int64_t k) const {
  uint32_t h = static_cast<uint32_t>(hash(static_cast<uint64_t>(k)) >> (64 - VMAPBITS));
  for (int probe = 0; probe < 8; probe++, h = (h + 1) & ((1u << VMAPBITS) - 1)) {
    const VEntry &e = vmap[h];
    if (e.line != lineCounter + 1) {
      return -1;
    }
    if (e.key == k) {
      return e.field;
    }
  }
  return -1;
}

bool TableModel::rowValueKnown(const uint32_t field) const {
  return rowValLine[field] == lineCounter + 1;
}

// the value of formula f for field 'field' of the current row (false when a term is unknown)
bool TableModel::formulaValue(const Formula &f, const uint32_t field, double &v) const {
  if (f.op == OP_NONE) {
    return false;
  }
  const uint32_t a = field - f.da, b = field - f.db, d = field - f.dd;
  if (static_cast<uint32_t>(f.da) > field || !rowValueKnown(a)) {
    return false;
  }
  if (f.op == OP_COPY) {
    v = rowVal[a];
    return true;
  }
  if (static_cast<uint32_t>(f.db) > field || !rowValueKnown(b)) {
    return false;
  }
  switch (f.op) {
    case OP_SUB:
      v = rowVal[a] - rowVal[b];
      return true;
    case OP_ADD:
      v = rowVal[a] + rowVal[b];
      return true;
    case OP_PERCENT:
      if (rowVal[b] == 0) {
        return false;
      }
      v = 100.0 * rowVal[a] / rowVal[b];
      return true;
    case OP_SUB3:
    case OP_ADD3:
      if (static_cast<uint32_t>(f.dd) > field || !rowValueKnown(d)) {
        return false;
      }
      v = f.op == OP_SUB3 ? rowVal[a] - rowVal[b] - rowVal[d] : rowVal[a] + rowVal[b] + rowVal[d];
      return true;
    default:
      return false;
  }
}

/**
 * Field 'field' of the current row has value v: updates the streaks of the formulas of its column, and
 * searches for a new formula when none of them held for at least 3 rows.
 */
void TableModel::updateFormulas(const int schemaIdx, const uint32_t field, const double v, const int decimals) {
  if (field > MAXFIELDS) {
    return;
  }
  Formula *F = &formulas[static_cast<uint64_t>(streamSlot(schemaIdx, field)) * NFORM];
  const double absV = v < 0 ? -v : v;
  const double tol = 0.5 * (decimals > 0 ? 1.0 / pow10tab[decimals < 18 ? decimals : 18] : 1.0) + 1e-9 * absV;
  int bestStreak = 0;
  for (int k = 0; k < NFORM; k++) {
    double e;
    if (!formulaValue(F[k], field, e)) {
      if (F[k].op != OP_NONE) {
        F[k].streak = 0;
      }
      continue;
    }
    const double d = e - v;
    if (d < tol && d > -tol) {
      if (F[k].streak < 255) {
        F[k].streak++;
      }
    } else {
      F[k].streak = 0;
    }
    if (F[k].streak > bestStreak) {
      bestStreak = F[k].streak;
    }
  }
  if (bestStreak < 3 && v != 0) {
    searchFormula(F, field, v, decimals, tol);
  }
}

/**
 * Searches a formula for value v of field 'field' among the earlier fields of the current row, and stores
 * it in place of the weakest formula of the column (unless all of them held for at least 3 rows).
 * 1) c = a, c = a-b, c = a+b with a, b among the previous FWIN fields
 * 2) for values with at least 4 digits: c = a, a-b, a+b with a anywhere earlier in the row (via the row
 *    value map) and b among the previous FWIN fields
 * 3) for values with at least 3 digits: c = a-b-d, a+b+d with b, d among the previous FWIN3 fields
 * 4) for decimal values: c = 100*a/b with a, b among the previous FWIN fields
 */
bool TableModel::searchFormula(Formula *F, const uint32_t field, const double v, const int decimals, const double tol) {
  auto equal = [tol](const double x, const double y) { const double d = x - y; return d < tol && d > -tol; };
  auto insert = [&](const uint8_t op, const uint32_t a, const uint32_t b = 0, const uint32_t d = 0) {
    const int da = static_cast<int>(field - a);
    const int db = b == 0 && op == OP_COPY ? 0 : static_cast<int>(field - b);
    const int dd = d == 0 && op != OP_SUB3 && op != OP_ADD3 ? 0 : static_cast<int>(field - d);
    for (int k = 0; k < NFORM; k++) {
      if (F[k].op == op && F[k].da == da && F[k].db == db && F[k].dd == dd) {
        return; // already known
      }
    }
    int w = 0;
    for (int k = 1; k < NFORM; k++) {
      if (F[k].streak < F[w].streak) {
        w = k;
      }
    }
    if (F[w].streak >= 3) {
      return;
    }
    F[w].op = op;
    F[w].da = static_cast<int16_t>(da);
    F[w].db = static_cast<int16_t>(db);
    F[w].dd = static_cast<int16_t>(dd);
    F[w].streak = 1;
  };
  const uint32_t lo = field > FWIN ? field - FWIN : 0;

  // 1) near
  for (uint32_t a = field; a-- > lo;) {
    if (!rowValueKnown(a)) {
      continue;
    }
    const double va = rowVal[a];
    if (equal(va, v)) {
      insert(OP_COPY, a);
      return true;
    }
    for (uint32_t b = field; b-- > lo;) {
      if (b == a || !rowValueKnown(b) || rowVal[b] == 0) {
        continue;
      }
      const double vb = rowVal[b];
      if (equal(va - vb, v)) {
        insert(OP_SUB, a, b);
        return true;
      }
      if (b < a && equal(va + vb, v)) {
        insert(OP_ADD, a, b);
        return true;
      }
    }
  }

  // 2) far: a anywhere earlier in the row
  const bool fourDigits = v >= 1000 || v <= -1000;
  int64_t kv;
  if (fourDigits && valKey(v, kv)) {
    const int a0 = vmapGet(kv);
    if (a0 >= 0 && static_cast<uint32_t>(a0) < lo) {
      insert(OP_COPY, static_cast<uint32_t>(a0));
      return true;
    }
    for (uint32_t b = field; b-- > lo;) {
      if (!rowValueKnown(b) || rowVal[b] == 0) {
        continue;
      }
      int64_t kb;
      if (!valKey(rowVal[b], kb)) {
        continue;
      }
      for (int op = OP_SUB; op <= OP_ADD; op++) {
        const int a = vmapGet(op == OP_SUB ? kv + kb : kv - kb); // c = a-b: a = c+b; c = a+b: a = c-b
        if (a >= 0 && static_cast<uint32_t>(a) < lo && (rowVal[a] >= 1000 || rowVal[a] <= -1000)) {
          insert(static_cast<uint8_t>(op), static_cast<uint32_t>(a), b);
          return true;
        }
      }
    }
  }

  // 3) three terms
  const bool threeDigits = v >= 100 || v <= -100;
  if (threeDigits && valKey(v, kv)) {
    const uint32_t lo3 = field > FWIN3 ? field - FWIN3 : 0;
    for (uint32_t b = field; b-- > lo3;) {
      if (!rowValueKnown(b) || rowVal[b] == 0) {
        continue;
      }
      int64_t kb;
      if (!valKey(rowVal[b], kb)) {
        continue;
      }
      for (uint32_t d = b; d-- > lo3;) {
        if (!rowValueKnown(d) || rowVal[d] == 0) {
          continue;
        }
        int64_t kd;
        if (!valKey(rowVal[d], kd)) {
          continue;
        }
        for (int op = OP_SUB3; op <= OP_ADD3; op++) {
          const int a = vmapGet(op == OP_SUB3 ? kv + kb + kd : kv - kb - kd);
          const uint32_t ua = static_cast<uint32_t>(a);
          const bool termsOk = a >= 0 && (rowVal[a] >= 100 || rowVal[a] <= -100) && ua < field && ua != b && ua != d;
          if (termsOk && (op == OP_SUB3 || ua < d)) {
            insert(static_cast<uint8_t>(op), ua, b, d);
            return true;
          }
        }
      }
    }
  }

  // 4) percentages
  if (decimals > 0) {
    for (uint32_t a = field; a-- > lo;) {
      if (!rowValueKnown(a)) {
        continue;
      }
      for (uint32_t b = field; b-- > lo;) {
        if (b == a || !rowValueKnown(b) || rowVal[b] == 0) {
          continue;
        }
        if (equal(100.0 * rowVal[a] / rowVal[b], v)) {
          insert(OP_PERCENT, a, b);
          return true;
        }
      }
    }
  }
  return false;
}

//////////////////////////// column streams ////////////////////////////

// appends sym (a byte or SYM_END) to the stream of a column, and remembers it as the follower of the old state
void TableModel::streamAppend(const uint32_t slot, const uint32_t sym) {
  const uint64_t h = hash(colStream[slot]);
  // entry: 8-bit check | following byte (0 stands for end of field)
  follow[h >> (64 - FOLLOWBITS)] = static_cast<uint16_t>(((h >> 32) & 0xff) << 8 | (sym >= SYM_END ? 0 : sym));
  colStream[slot] = colStream[slot] * 546 + sym + 1;
}

// the byte that followed the current state of the column stream (| SYM_BEYOND when a byte of the field
// so far was mispredicted)
void TableModel::streamPredict() {
  const uint64_t h = hash(colStream[streamSlot(curSchema, curField)]);
  const uint16_t e = follow[h >> (64 - FOLLOWBITS)];
  predSym = SYM_NONE;
  if ((e >> 8) == ((h >> 32) & 0xff)) {
    predSym = (e & 0xff) == 0 ? SYM_END : (e & 0xff);
  }
  if (!predOk && predSym < SYM_END) {
    predSym |= SYM_BEYOND;
  }
}

//////////////////////////// mixing ////////////////////////////

void TableModel::setContexts(const uint8_t c1, const uint32_t pos) {
  INJECT_SHARED_buf
  const uint8_t RH = CM_USE_RUN_STATS | CM_USE_BYTE_HISTORY;
  for (int k = 0; k < NDM; k++) {
    expConf[k] = 0;
  }
  if (curSchema < 0) {
    cm.skipn(RH, nCM);
    return;
  }

  const Schema &sc = schemas[curSchema];
  const uint32_t fpos = tmin(pos - curFieldStart, 255u);
  const uint64_t colId = hash(sc.sepIdx, sc.nFields, tmin(curField, static_cast<uint32_t>(MAXFIELDS)));
  colSel = finalize64(colId, 8);
  const uint8_t c1class = isDigit(c1) ? 1 : c1 == ' ' ? 2 : c1 == '.' ? 3 : c1 == '-' ? 4 : isLetter(c1) ? 5 : 6;

  const uint32_t aboveByte = regionSym(aStart, aLen, aValid, fpos);
  const uint32_t above2Byte = regionSym(a2Start, a2Len, a2Valid, fpos);
  const uint32_t leftByte = regionSym(lStart, lLen, lValid, fpos);
  const uint32_t mflags = static_cast<uint32_t>(aboveMatch) | static_cast<uint32_t>(leftMatch) << 1;
  // right-aligned view of the field above, assuming the current field will be as long as the left field
  uint32_t aboveRA = SYM_NONE;
  if (aValid && lValid && aLen + fpos >= lLen) {
    const uint32_t j = aLen + fpos - lLen;
    aboveRA = j < aLen ? buf[aStart + j] : j == aLen ? SYM_END : SYM_BEYOND;
  }

  // the best candidates
  int second;
  const int best = bestCandidate(0, NCAND, second);
  const uint32_t bB = candSym(best, fpos), sB = candSym(second, fpos);
  const uint32_t bM = best >= 0 && candMatch[best], sM = second >= 0 && candMatch[second];
  const uint32_t bestPair = static_cast<uint32_t>(best) << 3 | static_cast<uint32_t>(second);
  const int dA = candValid[C_ABOVE] ? candDiff[C_ABOVE] : DIFF_NONE;
  const int dL = candValid[C_LEFT1] ? candDiff[C_LEFT1] : DIFF_NONE;
  const int dB = best >= 0 ? candDiff[best] : DIFF_NONE;

  // the key rows: the one found via the first field, and the best one found via the other key fields
  int unused;
  const int bestKey = bestCandidate(C_KEY + 1, NREAL, unused);
  const uint32_t kB = candSym(candValid[C_KEY] ? C_KEY : -1, fpos);
  const uint32_t kM = candValid[C_KEY] && candMatch[C_KEY];
  const uint32_t k2B = candSym(bestKey, fpos);
  const uint32_t k2M = bestKey >= 0 && candMatch[bestKey];

  // the best numeric predictions
  int sv;
  const int bv = bestCandidate(NREAL, NCAND, sv);
  const uint32_t vB = candSym(bv, fpos), vB2 = candSym(sv, fpos);
  const uint32_t vM = bv >= 0 && candMatch[bv], vM2 = sv >= 0 && candMatch[sv];
  const uint32_t bestNumericPair = static_cast<uint32_t>(bv) << 5 | static_cast<uint32_t>(sv);
  const int vD = bv >= 0 ? candDiff[bv] : DIFF_NONE;

  // the formula
  const int fc = NREAL + V_FORMULA;
  const uint32_t streakBucket = formStreak == 0 ? 0 : formStreak < 3 ? 1 : formStreak < 8 ? 2 : formStreak < 32 ? 3 : 4;

  streamPredict();

  uint64_t i = 0;
  cm.set(RH, hash(i++, aboveValHash, prefixHash));
  cm.set(RH, hash(i++, colId, above2Byte, aboveByte, fpos));
  cm.set(RH, hash(i++, curFeat, aboveShape, aboveByte));
  cm.set(RH, hash(i++, aboveValHash, above2ValHash, prefixHash));
  cm.set(RH, hash(i++, colId, leftByte, aboveByte, mflags, fpos));
  cm.set(RH, hash(i++, colId, aboveRA, leftByte, mflags, lLen));
  cm.set(RH, hash(i++, bB, sB, bM | sM << 1, bestPair, c1));
  cm.set(RH, hash(i++, colId, dB, bB, best, fpos));
  cm.set(RH, hash(i++, dL, leftByte, dA, aboveByte, c1class));
  cm.set(RH, hash(i++, colId, kB, kM, aboveByte, aboveMatch, fpos));
  cm.set(RH, hash(i++, colId, k2B, k2M, bestKey, kB, kM, fpos));
  cm.set(RH, hash(i++, colId, kB, kM, prefixHash));
  if (candValid[fc]) {
    cm.set(RH, hash(i, candSym(fc, fpos), candMatch[fc], candDiff[fc], streakBucket, tmin(fpos, 8)));
  } else {
    cm.skip(RH);
  }
  i++;
  cm.set(RH, hash(i++, colId, predSym, predOk));
  cm.set(RH, hash(i++, vB, vB2, vM | vM2 << 1, bestNumericPair, c1class));
  cm.set(RH, hash(i++, colId, vD, dA, vB, aboveByte));
  // the numeric predictions one by one (except those that are useful only via the best/weighted selections)
  for (int vi = 0; vi < NVIRT; vi++) {
    if (vi == V_AVERAGE || vi == V_DIFFERENCE || vi == V_PRODUCT || vi == V_FORMULA) {
      continue;
    }
    const int c = NREAL + vi;
    if (candValid[c]) {
      cm.set(RH, hash(i, colId, candSym(c, fpos), candMatch[c], candDiff[c], fpos));
    } else {
      cm.skip(RH);
    }
    i++;
  }
  assert(i == nCM);

  // expected bytes and their confidence for the bit-level direct maps
  auto setExpected = [&](const int k, const uint32_t sym, const uint32_t conf) {
    if (sym < SYM_END) {
      expByte[k] = sym;
      expConf[k] = 1 | conf << 1;
    }
  };
  const uint32_t diffBucket = vD == 0 ? 0 : vD == DIFF_MISMATCH || vD == DIFF_NONE ? 3 : vD == 3 || vD == -3 ? 2 : 1;
  setExpected(DM_ABOVE, aboveByte, static_cast<uint32_t>(aboveMatch) | tmin(fpos, 3) << 1);
  setExpected(DM_BEST, bB, bM | (best >= 0 ? (static_cast<uint32_t>(best) * 5) & 7 : 0) << 1);
  setExpected(DM_NUMERIC, vB, vM | diffBucket << 1);
  if (candValid[fc]) {
    setExpected(DM_FORMULA, candSym(fc, fpos), static_cast<uint32_t>(candMatch[fc]) | tmin(streakBucket, 3) << 1);
  }
  setExpected(DM_LEFT, leftByte, static_cast<uint32_t>(leftMatch) | tmin(fpos, 3) << 1);
  setExpected(DM_KEY, kB, kM | static_cast<uint32_t>(aboveMatch) << 1);
}

// bit-level direct maps: (expected byte XOR the bits of the current byte seen so far, bit position, confidence)
void TableModel::mixDirectMaps(Mixer &m) {
  INJECT_SHARED_c0
  INJECT_SHARED_bpos
  const uint32_t partial = (static_cast<uint32_t>(c0) << (8 - bpos)) & 0xff;
  for (int k = 0; k < NDM; k++) {
    uint32_t ctx = static_cast<uint32_t>(bpos) << 8;
    if (expConf[k] != 0) {
      ctx |= ((expByte[k] ^ partial) & 0xff) | expConf[k] << 11;
    }
    dmaps[k].set(ctx);
    dmaps[k].mix(m);
  }
}

// mixer contexts: kind of the above byte, position in the field, match flags; and the column
void TableModel::setMixerContexts(Mixer &m) {
  if (curSchema < 0) {
    m.set(0, MIXCTX_FIELD);
    m.set(0, MIXCTX_COLUMN);
    return;
  }
  INJECT_SHARED_pos
  INJECT_SHARED_buf
  const uint32_t fpos = pos - curFieldStart;
  uint32_t aboveKind = 3;
  if (aValid && fpos < aLen) {
    const uint8_t b = buf[aStart + fpos];
    aboveKind = isDigit(b) ? 0 : b == ' ' ? 1 : 2;
  }
  const uint32_t mflags = static_cast<uint32_t>(aboveMatch) | static_cast<uint32_t>(leftMatch) << 1;
  m.set(1 + ((aboveKind * 16 + tmin(fpos, 15)) * 4 + mflags), MIXCTX_FIELD);
  m.set(colSel, MIXCTX_COLUMN);
}

void TableModel::mix(Mixer &m) {
  INJECT_SHARED_bpos
  if (bpos == 0) {
    INJECT_SHARED_c1
    INJECT_SHARED_pos
    const bool newLine = parseByte(c1, pos);

    // the field of the current line according to the predicted schema
    const bool active = curSchema >= 0;
    const int sepIdx = active ? schemas[curSchema].sepIdx : 0;
    const uint32_t field = active ? sepCount[sepIdx] : 0;
    const uint32_t fieldStart = active ? sepFieldStart(sepIdx, field) : lineStart;

    if (newLine || field != curField) {
      lValid = false;
      if (!newLine && curField != 0xffffffff && active) {
        endField(fieldStart, sepIdx);
      }
      if (newLine) {
        rowEq = 0;
        prevValOk = false;
        for (int kf = 0; kf < NKEY; kf++) {
          keyLine[kf] = -1;
        }
      }
      startField(field, fieldStart);
      // in space-separated lines the region of a field starts with the space just seen
      if (!newLine && active && sepIdx == SPACE_SEP && field > 0 && fieldStart == pos - 1) {
        prefixHash = combine64(prefixHash, c1);
        leadSpaces = 1;
        updateMatch(pos, c1);
        streamAppend(streamSlot(curSchema, curField), c1);
        scoreCandidates(0, c1);
      }
    } else {
      prefixHash = combine64(prefixHash, c1);
      updateMatch(pos, c1);
      if (active && curField != 0xffffffff) {
        if (predSym != c1) {
          predOk = false;
        }
        streamAppend(streamSlot(curSchema, curField), c1);
      }
      if (active && pos - 1 >= curFieldStart) {
        scoreCandidates(pos - 1 - curFieldStart, c1);
      }
      updateFieldShape(c1);
    }
    curFeat = tmin(intDigits, 15) | tmin(fracDigits, 7) << 4 | dotSeen << 7 | signSeen << 8 | letterSeen << 9 |
              tmin(leadSpaces, 7) << 10 | otherSeen << 13;

    setContexts(c1, pos);
  }
  cm.mix(m);
  mixDirectMaps(m);
  setMixerContexts(m);
}
