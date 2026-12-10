#pragma once

#include "../Shared.hpp"
#include "../ContextMap2.hpp"
#include "../LargeIndirectContext.hpp"
#include <cstdint>
#include <cctype>

/**
 * Used by @ref WordModel.
 */
class WordModelInfo {
private:
  static constexpr uint32_t wPosBits = 16;
  static constexpr int maxWordLen = 45;
  static constexpr int maxLineMatch = 16;
  static constexpr int maxLastUpper = 63;
  static constexpr int maxLastLetter = 16;
  Shared * const shared;
  ContextMap2 &cm;
  LargeIndirectContext<uint16_t> &iCtxLarge;
  Array<uint32_t> wordPositions {1 << wPosBits}; /**< last positions of whole words/numbers */
  Array<uint16_t> checksums {1 << wPosBits}; /**< checksums for whole words/numbers */
  uint32_t c4 {}; /**< last 4 processed characters */
  uint8_t c {}; /**< last char */
  uint8_t pC {}; /**< previous char */
  uint8_t ppC {}; /**< char before the previous char (converted to lower case) */
  bool isTextBlock{}, isNewline{}, isNewlinePc{};
  bool isLetter {}, isLetterPc {}, isLetterPpC {};
  uint8_t opened {}; /**< "(", "[", "{", "<", opening QUOTE, opening APOSTROPHE (or 0 when none of them) */
  uint8_t wordLen0 {}; /**< length of word0 */
  uint8_t wordLen1 {}; /**< length of word1 */
  uint8_t exprLen0 {}; /**< length of expr0 */
  uint64_t line0 {}, line1 {};
  uint64_t firstWord {}; /**< hash of line content, hash of first word on line */
  uint64_t word0 {}, word1 {}, word2 {}, word3 {}, word4 {}; /**< wordToken hashes, word0 is the partially processed ("current") word */
  uint64_t expr0 {}, expr1 {}, expr2 {}, expr3 {}, expr4 {}; /**< wordToken hashes for expressions */
  uint64_t keyword0 {}, gapToken0 {}, gapToken1 {}, currentToken {}; /**< hashes */
  uint16_t w {}; /**< finalized hash of last partially processed word */
  uint16_t chk {}; /**< checksum of last partially processed word */
  int firstChar {}; /**< category of first character of the current line (or -1 when in first column) */
  int lineMatch {}; /**< the length of match of the current line vs the previous line */
  uint32_t nl1 {}, nl2 {}, nl3{}, nl4{}; /**< current newline position, previous newline positions */
  uint64_t groups {}; /**< 8 last character categories */
  uint64_t text0 {}; /**< uninterrupted stream of letters */
  uint32_t lastLetter {}, lastUpper {}, wordGap {};
  uint32_t mask {}, expr0Chars {}, mask2 {}, f4 {};

  /**
   * Aligns the current line to a reference line (the line above, or two lines above).
   * Characters advance the aligned position by one; a separator (non-alphanumeric character) re-synchronizes it
   * to the next occurrence of the same separator in the reference line after the start of the aligned field.
   * This keeps columns aligned after variable-width fields.
   */
  struct LineAligner {
    uint32_t ap = 0;          /**< aligned position (in the reference line) of the last processed character */
    uint32_t fieldStart = 0;  /**< start of the aligned field in the reference line */
    uint32_t matchLen = 0;    /**< number of consecutive characters that matched the reference line */
    bool sepFound = false;    /**< the last processed character was a separator that was found in the reference line */
  };
  static constexpr uint32_t maxSepSearch = 256;
  LineAligner al1, al2;       /**< aligners to the line above and two lines above */
  uint32_t curFieldStart {};  /**< start position of the current field (in the current line) */
  uint32_t fieldIdx {};       /**< number of non-empty fields so far in the current line */
  uint64_t curFieldHash {};   /**< hash of the current field so far */
  uint64_t aboveFieldHash {}; /**< hash of the aligned field in the line above (0: none) */
  int fieldDiff {};           /**< digit-wise running difference of the current field and the aligned field above: -4..4 (clipped), 5: structure differs */

  /**
   * Key line: the most recent line that began with the same first word (like "Subject:" in a mail header).
   */
  static constexpr int firstWordLineBits = 16;
  Array<uint32_t> firstWordLines {1 << firstWordLineBits}; /**< first word -> start of the most recent line that began with it */
  uint32_t keyLineStart {};   /**< start of the key line of the current line (0: none) */
  uint32_t keyMatch {};       /**< number of consecutive chars that matched the key line (in the same column) */
  bool keyLookupDone {};
  void alignerStart(LineAligner &a, uint32_t refStart);
  void alignerUpdate(LineAligner &a, uint8_t c1, bool isSep, uint32_t refStart, uint32_t refEnd);

public:
  static constexpr int nCM1 = 19 + 6; // pdf / non_pdf contexts
  static constexpr int nCM2_TEXT = 46; // common contexts (text content)
  static constexpr int nCM2_BIN = 46 - 13; // common contexts (binary content)
  WordModelInfo(Shared* const sh, ContextMap2 &contextmap, LargeIndirectContext<uint16_t> &iCtxLarge);

  uint32_t fixedLineLength {};

  /**
    * Zero the contents.
    */
  void reset();
  void shiftWords();
  void killWords();

  /**
    * \note: The pdf model also uses this function, therefore only @ref c1 may be referenced, @ref c4, @ref c8, etc. should not
    * @param isExtendedChar
    */
  void setParams(bool isTextBlock);
  void processChar(bool isExtendedChar, int injectedChar = -1); // injectedChar >= 0: process this char instead of c1
  void lineModelPredict();
  void lineModelSkip();
  void predict(uint8_t pdfTextParserState);
};
