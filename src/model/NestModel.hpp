#pragma once

#include "../Shared.hpp"
#include "../ContextMap2.hpp"

/**
 * Models nested structures: parentheses, brackets, braces, angle brackets (tags) and quotes.
 *
 * Maintains a stack of open groups. Each group remembers what preceded its opener ("pre": the adjacent word or the
 * item index in the parent group), a hash of its own content (nested groups collapsed into a single token), the
 * number of separators (,;|tab) at its level and its last few bytes. The last bytes are also kept with whitespace runs
 * (including newlines and indentation) collapsed into a single space and without resetting at line ends, since
 * a line break in prose or a bracket continued on the next line in code is just whitespace. From these come contexts
 * that can "see through" nested groups and predict the content and the closing of a group. Each group is also
 * aligned with the previous closed group that had the same "pre", and the byte at the same offset in that group (or
 * its closer) is used as an expected byte - this predicts recurring structures like "[notice]", "key=\"value\"" or
 * "printf(\"...\")".
 *
 * Quote characters serve multiple purposes (apostrophes, inch marks, escaped quotes, lisp quotes, multi-paragraph
 * quotations), so simple heuristics decide whether they open or close a group or are just ordinary characters:
 * - an apostrophe after a letter is not an opener; when a single-quoted group is open, a ' after a letter is
 *   resolved by the next byte (a letter follows: apostrophe, otherwise: closing quote)
 * - a ' after sentence punctuation (,.!?;:) closes the nearest quote
 * - a " after a letter that doesn't close an open " is an ordinary character (e.g. an inch mark)
 * - quotes of the other kind inside a quoted group are ordinary characters (directional quotes excepted)
 * - a ' followed by a bracket or whitespace was not an opening quote
 * - a character escaped by a backslash is an ordinary character
 * - quotes and tags are forgotten at a blank line or when they were open for too long
 * - closing brackets only match within the top few groups and can't close a group outside of a "string"
 * - directional quotes (U+201C/U+201D, U+2018/U+2019, U+00AB/U+00BB), backquotes and &quot; &lt; &gt; are recognized
 *
 * Further contexts combine the nesting state with the indentation of the current and the previous line, and with
 * character class histories (vowel/consonant/digit/punctuation shapes, the current letter sequence and the
 * punctuation seen in the current sentence).
 */
class NestModel {
private:
  static constexpr int nCM = 11;
  static constexpr int STACK_SIZE = 32;

  struct Group {
    uint32_t openPos;     // position of the opener
    uint32_t pre;         // hash of what preceded the opener
    uint32_t content;     // hash of the content at this level (nested groups collapsed)
    uint32_t tail;        // last 4 bytes at this level (nested groups collapsed into their closing char)
    uint32_t wsTail;      // the same, but whitespace runs (including newlines) collapsed into a single space, not reset at line ends
    uint16_t len;         // length of content at this level
    uint16_t items;       // number of separators at this level
    uint32_t refPos;      // content start of the previous closed group with the same pre (0: none)
    uint16_t refLen;      // its length in bytes
    uint8_t miss;         // number of bytes that differed from the reference group so far
    uint8_t type;         // 0: base (line), 1: ( 2: [ 3: { 4: < 5: " 6: ' (also for ` and directional quotes)
  };
  static constexpr int REF_BITS = 16;
  static constexpr uint32_t REF_MAX_DIST = (1u << 20) - (1u << 16); // must fit in the buffer at all levels
  Array<uint32_t> refStart{1 << REF_BITS}; // content start of the last closed group by pre
  Array<uint16_t> refLength{1 << REF_BITS}; // length of the last closed group by pre

  const Shared * const shared;
  ContextMap2 cm;
  Group stack[STACK_SIZE]{};
  int depth = 0;            // index of top group (0 = base level)
  uint32_t wordHash = 0;    // hash of the current alphanumeric word
  uint32_t lastWordHash = 0;// hash of the last completed word
  uint32_t wordEndPos = 0;  // position after the last completed word
  // the most recently closed group
  uint32_t closedContent = 0, closedPos = 0;
  uint8_t closedType = 0;
  // character class history (inherited from the original NestModel)
  uint32_t classHist = 0;   // classes of the last 5 bytes
  uint32_t classRuns = 0;   // sequence of class changes
  uint32_t lastClass = 0;   // class of the previous byte
  // indentation of the current and the previous line
  uint32_t indent = 0, prevIndent = 0;
  bool inIndent = true;
  uint32_t letterHash = 0;  // hash of the current/last letter sequence
  uint32_t punct = 0;       // punctuation signature since the start of sentence
  uint32_t sinceSpecial = 0;// bytes since the last non-alphanumeric byte
  bool pendingQuote = false; // a ' that is either an apostrophe or a closing quote (decided by the next byte)

  void push(int type, uint32_t pos, uint8_t prevByte);
  void pop(int index, uint32_t pos, uint8_t closer);
  void addContent(uint8_t c);
  int findOpen(int type, int maxSearch) const;
  int findQuote(int maxSearch) const;
  void update(uint32_t c4, uint32_t c8, uint32_t pos);
  void updateClasses(uint8_t c);

public:
  static constexpr int MIXERINPUTS = nCM * (ContextMap2::MIXERINPUTS + ContextMap2::MIXERINPUTS_RUN_STATS); // 55
  static constexpr int MIXERCONTEXTS = 0;
  static constexpr int MIXERCONTEXTSETS = 0;
  explicit NestModel(const Shared* const sh, uint64_t size);
  void mix(Mixer &m);
};
