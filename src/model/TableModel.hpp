#pragma once

#include "../Array.hpp"
#include "../ContextMap2.hpp"
#include "../Shared.hpp"
#include "../StationaryMap.hpp"
#include <cmath>
#include <cstdint>

/**
 * Model for delimiter-separated tabular text: csv, tsv, space-aligned tables, server logs, etc.
 *
 * Table detection is streaming, there is no header or block info:
 *  - In every line the field separator candidates (TAB , ; | and runs of spaces) are counted outside of
 *    double quotes, and the field start positions are recorded for every candidate.
 *  - At the end of a line a separator is accepted when its count equals its count in the previous line, or
 *    when the (separator, field count) pair is a known "schema" that has been seen at least twice.
 *    Space-separated lines with a varying field count (log messages) share one "ragged" schema when the
 *    character classes of their first two fields match the previous line.
 *  - Schemas are kept in a small LRU table. Each schema remembers its last two lines (field start
 *    positions) and the schema that followed it, so files where different tables alternate (like nci:
 *    atom blocks, bond blocks, header lines) are handled.
 *  - At the start of a line its schema is predicted, the line is parsed into fields with the separator of
 *    that schema, and every field is aligned to the same field of the previous line(s) of that schema.
 *    For space-separated lines the run of spaces before a field belongs to the field, so right-aligned
 *    columns stay aligned.
 *
 * Candidate fields: for the current field several "candidate" fields are tracked: fields k-1..k-3 of the
 * current row, fields k, k-1, k+1, k-2 of the line above, field k two lines above, and field k of the most
 * recent line whose field 0..5 had the same value as in the current line ("key-row lookup", e.g. the
 * previous request of the same IP in a web log, or the previous line of the same process id).
 * For every candidate the model tracks whether the current field is still equal to it, and a digit-wise
 * running difference (current - candidate, clipped to +-3). Each column learns which candidates predict its
 * bytes best (adaptive scores); the best ones are used in contexts.
 *
 * Numeric predictions ("virtual candidates"): when the field above is a number
 * ([spaces][quote/bracket][sign]digits[.|,digits][suffix]) predictions are computed from the field above
 * (A), two above (A2), the left fields (L, L2) and the above-left fields (AL, AL2):
 *   2A-A2, A*L/AL, A+L-AL, the column's moving average, L*(column/left ratio), A*L2/AL2, L+L2, L-L2, L*L2,
 *   2L-L2, L*L/L2, A+(A-A2)/2, an inverse-squared-error weighted average of these, and the one with the
 *   lowest recent error in the column.
 * Each prediction is rendered as a string in the format of the field above (decimals, decimal mark,
 * right-alignment padding, zero padding, prefix and suffix) and then used like any other candidate field.
 *
 * Dates, times, timestamps ("composite numbers"): 2..8 digit groups joined by separators where at least one
 * separator is ':', '-' or '/' (12:02:34.610893, [03/Feb/2003:03:07:23, 20171223-22:15:29:606, 2023-10-12).
 * The groups form a mixed-radix value: in ':' chains (from the right) fractions have radix 10^width,
 * seconds and minutes 60, hours 24 (two-group chains are hh:mm); day/month groups next to a year have
 * radix 32; other groups 10^width. Predictions: above + (above - two above), above + the column's average
 * increment, above + 1. They are rendered back with carries, zero padding and the separators of the field
 * above.
 *
 * Exact cross-column formulas: for every column up to 3 formulas are learned online
 * (c = a, a-b, a+b, 100*a/b, a-b-d, a+b+d where a, b, d are earlier fields of the same row), each with a
 * streak counter of consecutive rows where it held. A new formula is searched when the column has no
 * formula that held for at least 3 rows: first among the previous 80 fields, then (for values with at
 * least 4 digits) with the first term anywhere earlier in the row using a value -> field map of the row,
 * then three-term formulas. The value of the best formula is a numeric prediction with its own context.
 *
 * Column streams: the bytes of every column (its values in consecutive rows) are hashed into a forgetting
 * hash; a table remembers which byte followed a given hash state in any column. So a column whose recent
 * history equals the history of another column seen earlier in the row (duplicate columns, mostly-zero
 * columns) is predicted from that column.
 *
 * Bit-level direct maps (similar to RecordModel): for the byte predicted by the field above, by the best
 * candidate, by the best numeric prediction, by the formula, by the left field and by the key row, a
 * StationaryMap is indexed by (predicted byte XOR the bits of the current byte seen so far, bit position,
 * confidence).
 */
class TableModel {
private:
  static constexpr int nCM = 27;

  // separators
  static constexpr int nSep = 5;                  // TAB , ; | and runs of SPACE
  static constexpr int SPACE_SEP = nSep - 1;      // index of the space separator
  static constexpr int MAXFIELDS = 8192;          // fields per line that are tracked
  static constexpr uint32_t RAGGED = 0x80000000u; // schema key (field count) of the "ragged" space-separated schema

  // schemas
  static constexpr int NSCHEMA = 16;
  static constexpr int NLINES = 2;                // lines remembered per schema

  // candidate fields
  static constexpr int NKEY = 6;                  // key fields for the key-row lookup: fields 0..5
  static constexpr int C_LEFT1 = 0;               // field k-1 of the current line
  static constexpr int C_LEFT2 = 1;               // field k-2
  static constexpr int C_LEFT3 = 2;               // field k-3
  static constexpr int C_ABOVE = 3;               // field k of the line above
  static constexpr int C_ABOVE_LEFT = 4;          // field k-1 of the line above
  static constexpr int C_ABOVE_RIGHT = 5;         // field k+1 of the line above
  static constexpr int C_ABOVE2 = 6;              // field k two lines above
  static constexpr int C_ABOVE_LEFT2 = 7;         // field k-2 of the line above
  static constexpr int C_KEY = 8;                 // field k of the key rows found via key fields 0..NKEY-1
  static constexpr int NREAL = C_KEY + NKEY;      // candidates that are regions of the input buffer

  // numeric predictions ("virtual candidates", candidate index = NREAL + prediction index)
  static constexpr int V_TREND = 0;               // 2A-A2 (dates/times: above + (above - two above))
  static constexpr int V_PROPORTIONAL = 1;        // A*L/AL (dates/times: above + average increment)
  static constexpr int V_ADDITIVE = 2;            // A+L-AL (dates/times: above + 1)
  static constexpr int V_AVERAGE = 3;             // moving average of the column
  static constexpr int V_RATIO = 4;               // L * average ratio of the column to its left neighbour
  static constexpr int V_PROPORTIONAL2 = 5;       // A*L2/AL2
  static constexpr int V_SUM = 6;                 // L+L2
  static constexpr int V_DIFFERENCE = 7;          // L-L2
  static constexpr int V_PRODUCT = 8;             // L*L2
  static constexpr int V_ROW_TREND = 9;           // 2L-L2
  static constexpr int V_ROW_GROWTH = 10;         // L*L/L2
  static constexpr int V_DAMPED_TREND = 11;       // A+(A-A2)/2
  static constexpr int V_WEIGHTED = 12;           // inverse-squared-error weighted average of the above
  static constexpr int V_LOWEST_ERROR = 13;       // the prediction with the lowest recent error
  static constexpr int V_FORMULA = 14;            // exact cross-column formula
  static constexpr int NBASEV = 12;               // predictions taking part in the error-aware combinations
  static constexpr int NVIRT = 15;
  static constexpr int NCAND = NREAL + NVIRT;
  static constexpr int VLEN = 64;                 // max length of a rendered prediction

  // symbols for "the byte at position fpos" of a field
  static constexpr uint32_t SYM_END = 0x100;      // end of field (| the terminating byte)
  static constexpr uint32_t SYM_BEYOND = 0x200;   // after the end of the field
  static constexpr uint32_t SYM_NONE = 0x300;     // there is no such field

  // candidate digit-wise difference: values -3..3, and
  static constexpr int DIFF_MISMATCH = 100;       // the structure of the fields differs
  static constexpr int DIFF_NONE = 101;           // no candidate

  // key-row lookup
  static constexpr int NRING = 1024;              // recent lines that can be found by key
  static constexpr int RINGFIELDS = 64;           // fields remembered per recent line

  // composite numbers
  static constexpr int MAXGROUPS = 8;

  // formulas
  static constexpr int NFORM = 3;                 // formulas per column
  static constexpr int FWIN = 80;                 // fields searched for the terms of a formula
  static constexpr int FWIN3 = 24;                // fields searched for the 2nd and 3rd terms of 3-term formulas
  enum FormulaOp : uint8_t { OP_NONE, OP_COPY, OP_SUB, OP_ADD, OP_PERCENT, OP_SUB3, OP_ADD3 };

  // column streams
  static constexpr int FOLLOWBITS = 22;

  // value -> field map of the current row
  static constexpr int VMAPBITS = 15;

  // bit-level direct maps
  static constexpr int NDM = 6;
  enum DirectMap { DM_ABOVE, DM_BEST, DM_NUMERIC, DM_FORMULA, DM_LEFT, DM_KEY };

  // mixer contexts
  static constexpr int MIXCTX_FIELD = 1 + 4 * 16 * 4; // 0: inactive; else kind of above byte, position, match flags
  static constexpr int MIXCTX_COLUMN = 256;           // hashed column

  struct LineRec {
    Array<uint32_t> fstart {MAXFIELDS + 1};       // start positions of the fields
    uint32_t nFields = 0;                         // number of separators in the line
    uint32_t lineEnd = 0;                         // position of the terminating '\n'
    bool valid = false;
  };

  struct Schema {
    uint8_t sepIdx = 0;
    uint32_t nFields = 0;                         // number of separators per line (or RAGGED)
    uint32_t hits = 0;                            // lines seen with this schema
    uint32_t lastUse = 0;                         // line number of the last line with this schema
    int nextDiff = -1;                            // the last different schema that followed this one
    uint32_t lastRunLen = 0;                      // length of the last run of consecutive lines with this schema
    LineRec lines[NLINES];
    uint32_t newest = 0;                          // index into lines[] of the most recent line
    bool used = false;
  };

  struct RingLine {                               // a recent line for the key-row lookup
    uint32_t fstart[RINGFIELDS + 1];
    uint32_t nFields = 0, lineEnd = 0, lineNo = 0xffffffff;
    uint8_t sepIdx = 0;
  };

  struct NumInfo {                                // a parsed number
    bool ok = false;
    int64_t m = 0;                                // digits as an integer
    int d = 0;                                    // number of decimals
    uint8_t dec = '.';                            // decimal mark
    bool neg = false;
    uint32_t start = 0, len = 0;                  // the field region
    uint32_t lead = 0;                            // leading spaces
    uint32_t numStart = 0, numLen = 0;            // sign..last digit, relative to the region start
    uint32_t intDigits = 0;
    bool zeroPad = false;                         // integer part is zero padded (like 007)
    double v() const;
  };

  struct CompInfo {                               // a parsed composite number (date, time, timestamp)
    bool ok = false;
    int n = 0;                                    // number of digit groups
    uint32_t start = 0, len = 0;                  // the field region
    uint32_t gStart[MAXGROUPS]{}, gLen[MAXGROUPS]{}; // digit groups, relative to the region start
    int64_t radix[MAXGROUPS]{};
    bool pad[MAXGROUPS]{};                        // the group is zero padded
    int64_t val = 0;                              // mixed-radix value
  };

  struct Formula {                                // c = op(a, b, d); da, db, dd: distance of a, b, d to c
    int16_t da = 0, db = 0, dd = 0;
    uint8_t op = OP_NONE;
    uint8_t streak = 0;                           // consecutive rows the formula held
  };

  struct VEntry { int64_t key; uint32_t line; uint16_t field; };

  const Shared * const shared;
  ContextMap2 cm;
  StationaryMap dmaps[NDM];

  // line parsing: separator counts and field start positions for every separator candidate
  Array<uint32_t> sepFieldStarts {static_cast<uint64_t>(nSep) * (MAXFIELDS + 1)};
  uint32_t sepCount[nSep]{};
  uint32_t prevSepCount[nSep]{};
  uint32_t lineStart = 0;
  uint32_t lineCounter = 0;
  bool inQuote = false;
  bool lastWasSpace = true;                       // true at line start: leading spaces are not separators
  bool lineHasToken = false;
  uint64_t headShape = 0, prevHeadShape = 1;      // character classes of the first two space-separated fields

  // schemas
  Schema schemas[NSCHEMA];
  int prevSchema = -1;                            // schema of the previous line
  uint32_t runLen = 0;                            // consecutive lines with prevSchema
  int curSchema = -1;                             // predicted schema of the current line

  // current field
  uint32_t curField = 0xffffffff;
  uint32_t curFieldStart = 0;
  uint64_t prefixHash = 0;                        // hash of the bytes of the field so far
  uint32_t curFeat = 0;                           // shape of the field so far (see fieldShape())
  int intDigits = 0, fracDigits = 0, leadSpaces = 0;
  bool dotSeen = false, signSeen = false, letterSeen = false, otherSeen = false, digitSeen = false;

  // the same field in the lines above, the left neighbour field
  uint32_t aStart = 0, aLen = 0;
  bool aValid = false;
  uint32_t a2Start = 0, a2Len = 0;
  bool a2Valid = false;
  uint64_t aboveValHash = 0, above2ValHash = 0;
  uint32_t aboveShape = 0;
  uint32_t lStart = 0, lLen = 0;
  bool lValid = false;
  bool aboveMatch = false, leftMatch = false;     // the field so far equals the beginning of the above/left field
  uint32_t rowEq = 0;                             // which of the previous fields of this row equalled the field above

  // candidate fields
  uint32_t candStart[NCAND]{}, candLen[NCAND]{};
  bool candValid[NCAND]{};
  bool candMatch[NCAND]{};                        // the field so far equals the beginning of the candidate
  int8_t candDiff[NCAND]{};                       // digit-wise difference: current - candidate (or DIFF_*)
  Array<uint16_t> refScore {4096 * NCAND};        // per column: how well the candidates predict the bytes
  uint32_t refSlot = 0;                           // index of the current column in refScore

  // key-row lookup
  RingLine ring[NRING];
  Array<uint32_t> keyTable {1 << 16};             // hash(key field, value) -> line number + 1
  int keyLine[NKEY]{-1, -1, -1, -1, -1, -1};      // ring index of the line found via key field k (or -1)

  // numeric predictions
  uint8_t vbuf[NVIRT][VLEN + 1]{};                // rendered predictions (+ the terminating byte)
  double vpred[NVIRT]{};
  bool vpredOk[NVIRT]{};
  uint32_t vpredSlot = 0xffffffff;                // column of the predictions in vpred
  Array<float> errEma {4096 * NBASEV};            // per column: average absolute error of the predictions
  Array<uint8_t> errOk {4096 * NBASEV};
  Array<double> colEma {4096}, colRatio {4096};   // per column: moving average, average ratio to the left field
  Array<uint8_t> colEmaOk {4096}, colRatioOk {4096};
  bool prevValOk = false;                         // value of the previous field of this row
  double prevVal = 0;

  // composite numbers: per column the last value, the number of groups, the average increment
  Array<int64_t> compVal {4096};
  Array<double> compDelta {4096};
  Array<uint8_t> compN {4096}, compDeltaOk {4096};

  // formulas
  Array<Formula> formulas {static_cast<uint64_t>(NSCHEMA) * (MAXFIELDS + 1) * NFORM};
  Array<double> rowVal {MAXFIELDS + 1};           // numeric values of the fields of the current row
  Array<uint32_t> rowValLine {MAXFIELDS + 1};     // line number + 1 of the values in rowVal
  Array<VEntry> vmap {UINT64_C(1) << VMAPBITS};   // value -> field map of the current row
  uint32_t formStreak = 0;                        // streak of the formula predicting the current field

  // column streams
  Array<uint64_t> colStream {static_cast<uint64_t>(NSCHEMA) * (MAXFIELDS + 1)};
  Array<uint16_t> follow {UINT64_C(1) << FOLLOWBITS}; // stream hash -> 8-bit check | next byte (0: end of field)
  uint32_t predSym = SYM_NONE;                    // the byte predicted by the column stream
  bool predOk = true;                             // all bytes of the field so far were predicted correctly

  // bit-level direct maps, mixer contexts
  uint32_t expByte[NDM]{}, expConf[NDM]{};
  uint32_t colSel = 0;

  static uint8_t sepChar(int k);
  uint32_t &sepFieldStart(int sepIdx, uint32_t field);
  static uint32_t streamSlot(int schemaIdx, uint32_t field);
  uint32_t columnSlot(int schemaIdx, uint32_t field) const;

  // line parsing and schemas
  bool parseByte(uint8_t c1, uint32_t pos);
  int chooseSeparator(int &schema, uint32_t &key) const;
  int findSchema(int sepIdx, uint32_t n) const;
  int allocSchema(int sepIdx, uint32_t n);
  void storeLine(int schema, int sepIdx, uint32_t nlPos);
  void storeRingLine(int sepIdx, uint32_t nlPos);
  void endOfLine(uint32_t nlPos);
  void fieldRegion(const LineRec &l, int sepIdx, uint32_t f, uint32_t &start, uint32_t &len, bool &valid) const;
  uint64_t fieldValueHash(uint32_t start, uint32_t len, uint32_t &shape) const;
  uint64_t regionHash(uint32_t start, uint32_t len) const;
  uint32_t regionSym(uint32_t start, uint32_t len, bool valid, uint32_t fpos) const;

  // fields
  void endField(uint32_t nextFieldStart, int sepIdx);
  void startField(uint32_t field, uint32_t fieldStart);
  void updateFieldShape(uint8_t c1);
  void updateMatch(uint32_t pos, uint8_t c1);

  // candidates
  void setupCandidates();
  void setupKeyCandidates(int sepIdx, uint32_t adj);
  void scoreCandidates(uint32_t j, uint8_t c1);
  uint8_t candAt(int c, uint32_t j) const;
  uint8_t candTerm(int c) const;
  uint32_t candSym(int c, uint32_t fpos) const;
  int bestCandidate(int from, int to, int &second) const;

  // numbers
  bool parseNum(uint32_t start, uint32_t len, NumInfo &ni) const;
  bool render(double v, const NumInfo &t, int vi);
  bool renderPrediction(double v, const NumInfo &t, int vi);
  void setupNumericPredictions(const NumInfo &tA);
  void setupCompositePredictions(const CompInfo &cA);
  void updateNumStats(int schemaIdx, uint32_t field, uint32_t start, uint32_t len);
  bool parseComp(uint32_t start, uint32_t len, CompInfo &ci) const;
  bool renderComp(int64_t v, const CompInfo &t, int vi);

  // formulas
  static bool valKey(double v, int64_t &k);
  void vmapPut(int64_t k, uint32_t field);
  int vmapGet(int64_t k) const;
  bool rowValueKnown(uint32_t field) const;
  bool formulaValue(const Formula &f, uint32_t field, double &v) const;
  void updateFormulas(int schemaIdx, uint32_t field, double v, int decimals);
  bool searchFormula(Formula *F, uint32_t field, double v, int decimals, double tol);

  // column streams
  void streamAppend(uint32_t slot, uint32_t sym);
  void streamPredict();

  // mixing
  void setContexts(uint8_t c1, uint32_t pos);
  void mixDirectMaps(Mixer &m);
  void setMixerContexts(Mixer &m);

public:
  static constexpr int MIXERINPUTS =
    nCM * (ContextMap2::MIXERINPUTS + ContextMap2::MIXERINPUTS_RUN_STATS + ContextMap2::MIXERINPUTS_BYTE_HISTORY) +
    NDM * StationaryMap::MIXERINPUTS;
  static constexpr int MIXERCONTEXTS = MIXCTX_FIELD + MIXCTX_COLUMN;
  static constexpr int MIXERCONTEXTSETS = 2;

  TableModel(const Shared* const sh, uint64_t size);
  void mix(Mixer &m);
};
