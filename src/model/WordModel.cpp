#include "WordModel.hpp"
#include "../CharacterNames.hpp"

namespace {
  constexpr uint32_t pdfKernSpaceThreshold = 100; /**< TJ kerning (1/1000 text space units) above which a word gap is assumed */
  constexpr uint32_t pdfMaxLookBack = 32;

  inline bool isPdfWhitespace(const uint8_t b) {
    // PDF spec (ISO 32000-1, Table 1) lists six whitespace characters:
    return b == SPACE || b == TAB || b == NEW_LINE || b == CARRIAGE_RETURN || b == FORM_FEED || b == 0;
  }

  /**
   * Called at the first character of a PDF string: buf(1) is that character, buf(2) is the "(" that opened the string.
   * Returns the separator to feed to the pdf word model before that character:
   *  - NEW_LINE for the first string of a TJ array: "[("
   *  - SPACE when the string is preceded by a kerning value that moves the next glyph to the right by more
   *    than the threshold: "-250(". (TJ numbers are subtracted from the advance, so only negative values open a gap.)
   *  - 0 otherwise
   */
  template<typename Buf>
  uint8_t pdfStringSeparator(const Buf &buf, const bool isInArray) {
    if (!isInArray) {
      return 0;
    }
    uint32_t k = 3; // buf(3): the byte before "("
    while (k <= pdfMaxLookBack && isPdfWhitespace(buf(k))) {
      k++;
    }
    if (k > pdfMaxLookBack) {
      return 0;
    }
    if (buf(k) == '[') {
      return NEW_LINE;
    }
    // parse a number backwards: [+-]digits[.digits] (the fraction is ignored, large values saturate)
    uint32_t value = 0, mul = 1, nDigits = 0;
    bool seenPoint = false;
    for (; k <= pdfMaxLookBack; k++) {
      const uint8_t b = buf(k);
      if (b >= '0' && b <= '9') {
        if (mul < 1000000) {
          value += (b - '0') * mul;
          mul *= 10;
        } else {
          value = 999999;
        }
        nDigits++;
      } else if (b == '.' && !seenPoint) {
        seenPoint = true; // the digits so far were the fraction
        value = 0;
        mul = 1;
      } else {
        break;
      }
    }
    if (nDigits == 0 || k > pdfMaxLookBack) {
      return 0;
    }
    const bool isNegative = buf(k) == '-';
    if (isNegative || buf(k) == '+') {
      k++;
    }
    if (k <= pdfMaxLookBack) { // the number must be a separate token
      const uint8_t b = buf(k);
      if (!(isPdfWhitespace(b) || b == ')' || b == '[' || b == '>')) {
        return 0;
      }
    }
    return isNegative && value > pdfKernSpaceThreshold ? SPACE : 0;
  }
}

WordModel::WordModel(Shared* const sh, const uint64_t size) :
  shared(sh),
  cm(sh, size, nCM1 + nCM2_TEXT, 64),
  iCtxLarge(18,8),
  infoNormal(sh, cm, iCtxLarge), infoPdf(sh, cm, iCtxLarge), pdfTextParserState(0)
{}

void WordModel::reset() {
  infoNormal.reset();
  infoPdf.reset();
}

void WordModel::setParam(uint32_t fixedLineLength) {
  infoNormal.fixedLineLength = fixedLineLength;
}

void WordModel::setCmScale(int cmScale) {
  cm.setScale(cmScale);
}

void WordModel::mix(Mixer &m) {
  INJECT_SHARED_bpos
  if( bpos == 0 ) {
    //extract text from pdf
    INJECT_SHARED_c4
    const uint8_t c1 = c4;
    if( c4 == 0x0a42540a /* "\nBT\n" */) {
      pdfTextParserState = 1; // Begin Text
    } else if( c4 == 0x0a45540a /* "\nET\n" */) {
      pdfTextParserState = 0;
    } // end Text
    bool doPdfProcess = true;
    if( pdfTextParserState != 0 ) {
      const uint8_t pC = c4 >> 8;
      if( pC != '\\' ) {
        if( c1 == '[' ) {
          pdfTextParserState |= 2;
        } //array begins
        else if( c1 == ']' ) {
          pdfTextParserState &= (255 - 2);
        } else if( c1 == '(' ) {
          pdfTextParserState |= 4;
          doPdfProcess = false;
        } //signal: start text extraction from the next char
        else if( c1 == ')' ) {
          pdfTextParserState &= (255 - 4);
        } //signal: start pdf gap processing
      }
    }

    INJECT_SHARED_blockType
    const bool isTextBlock = isTEXT(blockType);

    const bool isPdfText = (pdfTextParserState & 4) != 0;
    if( isPdfText ) {
      infoPdf.setParams(isTextBlock);
      //predict the chars after "(", but the "(" must not be processed
      if( doPdfProcess ) {
        //printf("%c",c1); //debug: print the extracted pdf text
        const bool isExtendedChar = false;
        const uint8_t pC = c4 >> 8;
        const uint8_t ppC = c4 >> 16;
        if( pC == '(' && ppC != '\\' ) { // first char of a string: restore the word gap / line break the kerning or the TJ array implies
          INJECT_SHARED_buf
          const uint8_t separator = pdfStringSeparator(buf, (pdfTextParserState & 2) != 0);
          if( separator != 0 ) {
            infoPdf.processChar(isExtendedChar, separator);
          }
        }
        infoPdf.processChar(isExtendedChar);
      }
      infoPdf.predict(pdfTextParserState); // can be anything - it has almost no influence
      infoPdf.lineModelSkip();
    } else {
      infoNormal.setParams(isTextBlock);
      const bool isExtendedChar = isTextBlock && c1 >= 128;
      infoNormal.processChar(isExtendedChar);
      infoNormal.predict(pdfTextParserState);
      infoNormal.lineModelPredict();
    }
  }
  cm.mix(m);

  const int order = max(0, cm.order - (nCM1 + nCM2_TEXT - 31)); //0-31
  assert(0 <= order && order <= 31);
  m.set((order >> 1) << 3 | bpos, 16 * 8);
  shared->State.WordModel.order = order;
}
