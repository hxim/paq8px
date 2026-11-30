#include "WordModelInfo.hpp"
#include "../CharacterNames.hpp"

WordModelInfo::WordModelInfo(Shared* const sh, ContextMap2 &contextmap, LargeIndirectContext<uint16_t>& iCtxLarge) : shared(sh), cm(contextmap), iCtxLarge(iCtxLarge) {
  reset();
}

void WordModelInfo::setParams(bool isTextBlock) {
  this->isTextBlock = isTextBlock;
}

void WordModelInfo::reset() {
  memset(&wordPositions[0], 0, (1 << wPosBits) * sizeof(uint32_t));
  memset(&checksums[0], 0, (1 << wPosBits) * sizeof(uint16_t));
  c4 = 0;
  c = pC = ppC = 0;
  isLetter = isLetterPc = isLetterPpC = false;
  isTextBlock = isNewline = isNewlinePc = false;
  opened = wordLen0 = wordLen1 = exprLen0 = 0;
  line0 = line1 = firstWord = 0;
  word0 = word1 = word2 = word3 = word4 = 0;
  expr0 = expr1 = expr2 = expr3 = expr4 = 0;
  keyword0 = gapToken0 = gapToken1 = 0;
  w = chk = 0;
  firstChar = lineMatch = nl1 = nl2 = 0;
  groups = text0 = 0;
  lastLetter = lastUpper = wordGap = 0;
  mask = expr0Chars = mask2 = f4 = 0;
  lastUpper = maxLastUpper;
  lastLetter = wordGap = maxLastLetter;
  firstChar = lineMatch = -1;
}

void WordModelInfo::shiftWords() {
  word4 = word3;
  word3 = word2;
  word2 = word1;
  word1 = word0;
  wordLen1 = wordLen0;
}

void WordModelInfo::killWords() {
  word4 = word3 = word2 = word1 = 0;
  gapToken1 = 0; //not really necessary - tiny gain
}

void WordModelInfo::processChar(const bool isExtendedChar, const int injectedChar) {
  //shift history
  ppC = pC;
  pC = c;
  isLetterPpC = isLetterPc;
  isLetterPc = isLetter;
  const uint8_t c1 = injectedChar >= 0 ? static_cast<uint8_t>(injectedChar) : shared->State.c1;
  c4 = c4 << 8 | c1;
  c = c1;
  if( c >= 'A' && c <= 'Z' ) {
    c += 'a' - 'A';
    lastUpper = 0;
  }

  isLetter = (c >= 'a' && c <= 'z') || isExtendedChar;
  const bool isNumber =
    (c >= '0' && c <= '9') || (pC >= '0' && pC <= '9' && c == '.' /* decimal point (english) or thousand separator (misc) */);

  isNewlinePc = isNewline;

  if (fixedLineLength == 0) {
    isNewline = isTextBlock ? c == NEW_LINE || c == 0 : c == 0;
  } else {
    INJECT_SHARED_blockPos
    isNewline = blockPos % fixedLineLength == 0;
  }
  lastUpper = min(lastUpper + 1, maxLastUpper);
  lastLetter = min(lastLetter + 1, maxLastLetter);

  mask2 <<= 8;

  if (isTextBlock) {
    iCtxLarge.set(currentToken, c);
  }

  if (isLetter || isNumber) {
    if( wordLen0 == 0 ) { // the beginning of a new word
      if( pC == NEW_LINE && lastLetter == 3 && ppC == '+' ) {
        // correct hyphenation with "+" (book1 from Calgary)
        // (undo some of the recent context changes)
        word0 = word1;
        word1 = word2;
        word2 = word3;
        word3 = word4 = 0;
        wordLen0 = wordLen1;
      } else {
        wordGap = lastLetter;
        gapToken1 = gapToken0;
        if( pC == QUOTE || (pC == APOSTROPHE && !isLetterPpC)) {
          opened = pC;
        }
      }
      gapToken0 = 0;
      mask2 = 0;
    }
    lastLetter = 0;
    word0 = combine64(word0, c);
    currentToken = word0;
    w = static_cast<uint16_t>(finalize64(word0, wPosBits));
    chk = checksum16(word0, wPosBits);
    text0 = (text0 << 8 | c) & 0xffffffffff; // last 5 alphanumeric chars (other chars are ignored)
    wordLen0 = min(wordLen0 + 1, maxWordLen);
    //last letter types
    if( isLetter ) {
      if( c == 'e' ) {
        mask2 |= c; // vowel/e // separating 'a' is also ok
      } else if( c == 'a' || c == 'i' || c == 'o' || c == 'u' ) {
        mask2 |= 'a'; // vowel
      } else if( c >= 'b' && c <= 'z' ) {
        if( c == 'y' ) {
          mask2 |= 'y'; // y
        } else if( pC == 't' && c == 'h' ) {
          mask2 = ((mask2 >> 8) & 0x00ffff00) | 't';
        } // consonant/th
        else {
          mask2 |= 'b'; // consonant
        }
      } else {
        mask2 |= 128; // extended_char: c>=128
      }
    } else { // isNumber
      if( c == '.' ) {
        mask2 |= '.'; // decimal point or thousand separator
      } else {
        mask2 |= c == '0' ? '0' : '1'; // number
      }
    }
  } else { //it's not a letter/number
    gapToken0 = combine64(gapToken0, isNewline ? static_cast<uint8_t>(SPACE) : c1);
    currentToken = gapToken0;
    if( isNewline && pC == '+' && isLetterPpC ) {
    } //calgary/book1 hyphenation - don't shift again
    else if( c == '?' || pC == '!' || pC == '.' ) {
      killWords(); //end of sentence (probably)
    } else if( c == pC ) {
    } //don't shift when anything repeats
    else if((c == SPACE || isNewline) && (pC == SPACE || isNewlinePc)) {
    } //ignore repeating whitespace
    else {
      shiftWords();
    }
    if( wordLen0 != 0 ) { //beginning of a new non-word token
      INJECT_SHARED_pos
      wordPositions[w] = pos;
      checksums[w] = chk;
      w = 0;
      chk = 0;

      if( c == ':' || c == '=' ) {
        keyword0 = word0; // enwik, world95.txt, html/xml
      }
      if( firstWord == 0 ) {
        firstWord = word0;
      }

      word0 = 0;
      wordLen0 = 0;
      mask2 = 0;
    }

    if( c1 == '.' || c1 == '!' || c1 == '?' ) {
      mask2 |= '!';
    } else if( c1 == ',' || c1 == ';' || c1 == ':' ) {
      mask2 |= ',';
    } else if( c1 == '(' || c1 == '{' || c1 == '[' || c1 == '<' ) {
      mask2 |= '(';
      opened = c1;
    } else if( c1 == ')' || c1 == '}' || c1 == ']' || c1 == '>' ) {
      mask2 |= ')';
      opened = 0;
    } else if( c1 == QUOTE || c1 == APOSTROPHE ) {
      mask2 |= c1;
      opened = 0;
    } else {
      mask2 |= c1; //0, SPACE, NEW_LINE, /\+=%$- etc.
    }
  }

  //const uint8_t characterGroup = shared->State.Text.characterGroup;
  uint8_t g = c1;
  if( g >= 128 ) {
    //utf8 code points (weak context)
    if((g & 0xf8) == 0xf0 ) {
      g = 1;
    } else if((g & 0xf0) == 0xe0 ) {
      g = 2;
    } else if((g & 0xe0) == 0xc0 ) {
      g = 3;
    } else if((g & 0xc0) == 0x80 ) {
      g = 4;
      //the rest of the values
    } else if( g == 0xff ) {
      g = 5;
    } else {
      g = c1 & 0xf0;
    }
  } else if( g >= '0' && g <= '9' ) {
    g = '0';
  } else if( g >= 'a' && g <= 'z' ) {
    g = 'a';
  } else if( g >= 'A' && g <= 'Z' ) {
    g = 'A';
  } else if( g < 32 && !isNewline ) {
    g = 6;
  }
  groups = groups << 8 | g;

  // Expressions (pure words separated by single spaces)
  //
  // Remarks: (1) formatted text files may contain SPACE+NEW_LINE (dickens) or NEW_LINE+SPACE (world95.txt)
  // or just a NEW_LINE instead of a SPACE. (2) quotes and apostrophes are ignored during processing
  if( isLetter ) {
    expr0Chars = expr0Chars << 8 | c; // last 4 consecutive letters
    expr0 = combine64(expr0, c);
    exprLen0 = min(exprLen0 + 1, maxWordLen);
  } else {
    expr0Chars = 0;
    exprLen0 = 0;
    if((c == SPACE || isNewline) && (isLetterPc || pC == APOSTROPHE || pC == QUOTE)) {
      expr4 = expr3;
      expr3 = expr2;
      expr2 = expr1;
      expr1 = expr0;
      expr0 = 0;
    } else if( c == APOSTROPHE || c == QUOTE || (isNewline && pC == SPACE) || (c == SPACE && isNewlinePc)) {
      //ignore
    } else {
      expr4 = expr3 = expr2 = expr1 = expr0 = 0;
    }
  }
}

void WordModelInfo::alignerStart(LineAligner &a, const uint32_t refStart) {
  a.ap = refStart - 1; // the aligned position of the newline before the reference line
  a.fieldStart = refStart;
  a.matchLen = 0;
  a.sepFound = false;
}

void WordModelInfo::alignerUpdate(LineAligner &a, const uint8_t c1, const bool isSep, const uint32_t refStart, const uint32_t refEnd) {
  INJECT_SHARED_buf
  uint32_t newAp = a.ap + 1;
  a.sepFound = false;
  if (isSep) {
    const uint32_t searchEnd = std::min<uint32_t>(refEnd, a.fieldStart + maxSepSearch);
    uint32_t q = a.fieldStart;
    while (q < searchEnd && buf[q] != c1) {
      q++;
    }
    if (q < searchEnd) {
      newAp = q;
      a.fieldStart = q + 1;
      a.sepFound = true;
    }
  }
  const bool matched = newAp >= refStart && newAp < refEnd && buf[newAp] == c1;
  a.matchLen = matched ? std::min<uint32_t>(a.matchLen + 1, 255) : 0;
  a.ap = newAp;
}

void WordModelInfo::lineModelPredict() {
  const uint8_t RH = CM_USE_RUN_STATS | CM_USE_BYTE_HISTORY;
  uint64_t i = 1024 * (1 + (isTextBlock << 1 | (fixedLineLength == 0)));
  INJECT_SHARED_pos
  INJECT_SHARED_c1
  INJECT_SHARED_buf
  if( isNewline ) { // a new line has just started (or: zero in asciiz or in binary data, or a new fixed-length record)
    nl4 = nl3;
    nl3 = nl2;
    nl2 = nl1;
    nl1 = pos;
    firstChar = -1;
    firstWord = 0;
    line1 = line0;
    line0 = 0;
  }
  line0 = combine64(line0, c1);
  cm.set(RH, hash(++i, line0)); // the content of the line so far

  const uint32_t col = pos - nl1;
  if( col == 1 ) {
    firstChar = groups & 0xff;
  }
  const uint8_t cAbove = buf[nl2 + col]; // N
  const uint8_t pCAbove = buf[nl2 + col - 1]; // NW
  const uint8_t cAbove2 = buf[nl3 + col]; // NN
  const uint8_t cAbove3 = buf[nl4 + col]; // NNN
  const uint32_t lineLength = nl1 - nl2;
  const uint32_t lineLength2 = nl2 - nl3;
  const uint32_t lineLength3 = nl3 - nl4;

  const bool isNewLineStart = col == 0 && nl2 > 0;
  const bool isPrevCharMatchAbove = c1 == pCAbove && col != 0 && nl2 != 0;
  const uint32_t aboveCtx = cAbove << 1 | uint32_t(isPrevCharMatchAbove);
  if (isNewLineStart) {
    lineMatch = 0; //first char not yet known = nothing to match
  }
  else if(lineMatch >= 0 && isPrevCharMatchAbove) {
    lineMatch = min(lineMatch + 1, maxLineMatch); //match continues
  }
  else {
    lineMatch = -1; //match does not continue
  }

  // the current line vs the previous line(s) in the same column (word lists, fixed-length lines)
  if( lineMatch >= 0 ) {
    cm.set(RH, hash(++i, cAbove, lineMatch));
  }
  else {
    cm.skip(RH);
    i++;
  }
  if( col < lineLength ) {
    cm.set(RH, hash(++i, aboveCtx << 8 | c1));
    cm.set(RH, hash(++i, aboveCtx << 8 | c1, col));
  }
  else {
    cm.skipn(RH, 2);
    i += 2;
  }
  cm.set(RH, hash(++i, lineLength, col, aboveCtx << 8 | c1)); // english_mc
  if( col < lineLength && col < lineLength2 && col < lineLength3 ) {
    cm.set(RH, hash(++i, groups & 0xffff, cAbove, cAbove2, cAbove3)); // silesia/nci
  }
  else {
    cm.skip(RH);
    i++;
  }

  // line content based on the previous line content (nci, q.wk3)
  if( lineLength > 1 /* same as line1 != 0 */ ) {
    const uint32_t cx = isTextBlock ? groups & 0xff : c1;
    cm.set(RH, hash(++i, line1, col << 8 | cx));
    cm.set(RH, hash(++i, line1, line0));
  }
  else {
    cm.skipn(RH, 2);
    i += 2;
  }

  // line content per column (and NEW_LINE in some extent)
  cm.set(RH, hash(++i, static_cast<uint64_t>(col << 1 | (c1 == SPACE)))); // after space vs after other char in this column // world95.txt
  cm.set(RH, hash(++i, col << 8 | c1));
  cm.set(RH, hash(++i, col, mask & 0x1ff));
  cm.set(RH, hash(++i, col, lineLength)); // the length of the previous line may foretell the content of columns
  cm.set(RH, hash(++i, col << 8 | firstChar, static_cast<uint64_t>(lastUpper < col) << 8 | (groups & 0xff))); // book1 book2 news

  // content of lines, paragraphs
  cm.set(RH, hash(++i, nl1)); //chars occurring in this paragraph (order 0)
  cm.set(RH, hash(++i, nl1, c)); //chars occurring in this paragraph (order 1)
  cm.set(RH, hash(++i, firstChar)); //chars occurring in a paragraph that began with firstChar (order 0)
  cm.set(RH, hash(++i, firstChar, c)); //chars occurring in a paragraph that began with firstChar (order 1)
  cm.set(RH, hash(++i, firstWord)); //chars occurring in a paragraph that began with firstWord (order 0)
  cm.set(RH, hash(++i, firstWord, c)); //chars occurring in a paragraph that began with firstWord (order 1)

  // the current line vs the most recent line that began with the same first word (in the same column)
  if (isTextBlock) {
    if (isNewline) {
      keyLineStart = keyMatch = 0;
      keyLookupDone = false;
    } else if (keyLineStart != 0) {
      const uint8_t k = buf[keyLineStart + col - 1]; // the char of the key line in the column of c1
      if (k == NEW_LINE) {
        keyLineStart = 0; // the key line has ended
      } else {
        keyMatch = k == c1 ? std::min<uint32_t>(keyMatch + 1, 255) : 0;
      }
    }
    if (!keyLookupDone && firstWord != 0) {
      keyLookupDone = true;
      uint32_t &lineStart = firstWordLines[finalize64(firstWord, firstWordLineBits)];
      if (lineStart != 0 && lineStart < nl1 && pos - lineStart < (shared->buf.size() >> 1)) {
        keyLineStart = lineStart;
        keyMatch = 0;
      }
      lineStart = nl1;
    }
    if (keyLineStart != 0) {
      cm.set(RH, hash(++i, buf[keyLineStart + col], std::min<uint32_t>(keyMatch, 15), c1));
    } else {
      cm.skip(RH);
      i++;
    }
  } else {
    cm.skip(RH);
    i++;
  }

  // fields of the current line aligned to the fields of the line(s) above at separators (variable-length structures)
  if (isTextBlock) {
    const bool hasAbove1 = nl1 > nl2;
    const bool hasAbove2 = nl2 > nl3;
    if (isNewline) {
      alignerStart(al1, nl2);
      alignerStart(al2, nl3);
      curFieldStart = pos;
      fieldIdx = 0;
      curFieldHash = 0;
      aboveFieldHash = 0;
      fieldDiff = 0;
    } else {
      const bool isDecimalPoint = c1 == '.' && pC >= '0' && pC <= '9'; // numbers with a decimal point are single fields
      const bool isSep = !((c1 >= '0' && c1 <= '9') || (c >= 'a' && c <= 'z') || c1 >= 128 || isDecimalPoint);
      if (hasAbove1) {
        alignerUpdate(al1, c1, isSep, nl2, nl1);
      }
      if (hasAbove2) {
        alignerUpdate(al2, c1, isSep, nl3, nl2);
      }
      if (isSep) {
        if (pos - 1 > curFieldStart) { // a non-empty field has just ended
          fieldIdx++;
        }
        curFieldStart = pos;
        curFieldHash = 0;
        fieldDiff = 0;
        // hash of the aligned field in the line above
        aboveFieldHash = 0;
        if (hasAbove1 && al1.sepFound) {
          for (uint32_t q = al1.fieldStart, n = 0; q < nl1 && n < 32; q++, n++) {
            const uint8_t b = buf[q];
            if (!((b >= '0' && b <= '9') || ((b | 0x20) >= 'a' && (b | 0x20) <= 'z') || b >= 128)) {
              break;
            }
            aboveFieldHash = combine64(aboveFieldHash, b);
          }
          aboveFieldHash++;
        }
      } else {
        curFieldHash = combine64(curFieldHash, c1);
        if (fieldDiff != 5) {
          const uint8_t a = hasAbove1 && al1.ap >= nl2 && al1.ap < nl1 ? buf[al1.ap] : 0;
          if (c1 >= '0' && c1 <= '9' && a >= '0' && a <= '9') {
            fieldDiff = std::max(-4, std::min(4, fieldDiff * 10 + (c1 - a)));
          } else if (c1 != a) {
            fieldDiff = 5;
          }
        }
      }
    }

    const uint32_t cA1 = hasAbove1 && al1.ap + 1 >= nl2 && al1.ap + 1 < nl1 ? buf[al1.ap + 1] : 256; // aligned char above
    const uint32_t cA2 = hasAbove2 && al2.ap + 1 >= nl3 && al2.ap + 1 < nl2 ? buf[al2.ap + 1] : 256; // aligned char two lines above
    if (cA1 != 256) {
      // the rest of the aligned field above: length, all nines (carry)
      uint32_t tailLen = 0;
      bool tailAll9 = true;
      for (uint32_t q = al1.ap + 2; q < nl1 && tailLen < 8; q++) {
        const uint8_t b = buf[q];
        if (!((b >= '0' && b <= '9') || ((b | 0x20) >= 'a' && (b | 0x20) <= 'z') || b >= 128)) {
          break;
        }
        tailAll9 &= b == '9';
        tailLen++;
      }
      const uint32_t tailCtx = std::min<uint32_t>(tailLen, 3) << 1 | static_cast<uint32_t>(tailAll9);
      cm.set(RH, hash(++i, cA1, cA2, std::min<uint32_t>(al1.matchLen, 3), std::min<uint32_t>(al2.matchLen, 3)));
      cm.set(RH, hash(++i, std::min<uint32_t>(fieldIdx, 63), cA1, fieldDiff + 4, tailCtx)); // counters, dates, numbers close to the one above
      cm.set(RH, hash(++i, cA1, fieldDiff + 4, tailCtx, c1));
    } else {
      cm.skipn(RH, 3);
      i += 3;
    }
    if (aboveFieldHash != 0) {
      cm.set(RH, hash(++i, aboveFieldHash, curFieldHash)); // the field value above predicts the field value
    } else {
      cm.skip(RH);
      i++;
    }
    cm.set(RH, hash(++i, std::min<uint32_t>(fieldIdx, 255), curFieldHash)); // the values of a column
  } else {
    cm.skipn(RH, 5);
    i += 5;
  }
  assert(i == 1024 * (1 + (isTextBlock << 1 | (fixedLineLength == 0))) + nCM1);
}

void WordModelInfo::lineModelSkip() {
  const uint8_t RH = CM_USE_RUN_STATS | CM_USE_BYTE_HISTORY;
  cm.skipn(RH, nCM1);
}

void WordModelInfo::predict(const uint8_t pdfTextParserState) {
  INJECT_SHARED_pos
  const uint32_t lastPos = checksums[w] != chk ? 0 : wordPositions[w]; //last occurrence (position) of a whole word or number
  const uint32_t dist = lastPos == 0 ? 0 : min(llog(pos - lastPos + 120) >> 4, 20);
  const bool word0MayEndNow = lastPos != 0;
  const uint8_t mayBeCaps = static_cast<const uint8_t>(uint8_t(c4 >> 8) >= 'A' && uint8_t(c4 >> 8) <= 'Z' && uint8_t(c4) >= 'A' && uint8_t(c4) <= 'Z');
                                                       
  const uint8_t RH = CM_USE_RUN_STATS | CM_USE_BYTE_HISTORY;
  uint64_t i = 0;

  cm.set(RH, hash(++i, text0)); //strong
  
  // expressions in normal text
  if( isTextBlock ) {
    cm.set(RH, hash(++i, expr0, expr1, expr2, expr3, expr4));
    cm.set(RH, hash(++i, expr0, expr1, expr2));
  } else {
    i += 2;
  }

  // sections introduced by keywords (enwik world95.txt html/xml)
  cm.set(RH, hash(++i, gapToken0, keyword0)); // chars occurring in a section introduced by "keyword:" or "keyword=" (order 0 and variable order for the gap)
  cm.set(RH, hash(++i, word0, c, keyword0)); // tokens occurring in a section introduced by "keyword:" or "keyword=" (order 1 and variable order for a word)

  cm.set(RH, hash(++i, word0, dist));
  cm.set(RH, hash(++i, word1, gapToken0, dist));

  cm.set(RH, hash(++i, pos >> 10, word0)); //word/number tokens and characters occurring in this 1K block

  // Simple word morphology (order 1-4)

  const uint32_t wmeMbc = static_cast<uint32_t>(word0MayEndNow) << 1 | mayBeCaps;
  const uint32_t wl = min(wordLen0, 6);
  const uint32_t wlWmeMbc = wl << 2 | wmeMbc;
  cm.set(RH, hash(++i, wlWmeMbc, mask2 /*last 1-4 char types*/));

  if( exprLen0 >= 1 ) {
    const uint32_t wlWmeMbc = min(exprLen0, 1 + 3) << 2 | wmeMbc;
    cm.set(RH, hash(++i, wlWmeMbc, c));
  } else {
    cm.skip(RH);
    i++;
  }

  if( exprLen0 >= 2 ) {
    const uint32_t wlWmeMbc = min(exprLen0, 2 + 3) << 2 | wmeMbc;
    cm.set(RH, hash(++i, wlWmeMbc, expr0Chars & 0xffff));
  } else {
    cm.skip(RH);
    i++;
  }

  if( exprLen0 >= 3 ) {
    const uint32_t wlWmeMbc = min(exprLen0, 3 + 3) << 2 | wmeMbc;
    cm.set(RH, hash(++i, wlWmeMbc, expr0Chars & 0xffffff));
  } else {
    cm.skip(RH);
    i++;
  }

  if( exprLen0 >= 4 ) {
    const uint32_t wlWmeMbc = min(exprLen0, 4 + 3) << 2 | wmeMbc;
    cm.set(RH, hash(++i, wlWmeMbc, expr0Chars));
  } else {
    cm.skip(RH);
    i++;
  }

  cm.set(RH, hash(++i, word0, pdfTextParserState));

  cm.set(RH, hash(++i, word0, gapToken0)); // stronger
  cm.set(RH, hash(++i, c, word0, gapToken1)); // stronger
  cm.set(RH, hash(++i, c, gapToken0, word1)); // stronger //french texts need that "c"
  cm.set(RH, hash(++i, word0, word1)); // stronger
  cm.set(RH, hash(++i, word0, word1, word2)); // weaker
  cm.set(RH, hash(++i, gapToken0, word1, gapToken1, word2)); // stronger
  cm.set(RH, hash(++i, word0, word1, gapToken1, word2)); // weaker
  cm.set(RH, hash(++i, word0, word1, gapToken1)); // weaker

  const uint8_t c1 = c4 & 0xff;
  if( isTextBlock ) {
    cm.set(RH, hash(++i, word0, c1, word2));
    cm.set(RH, hash(++i, word0, c1, word3));
    cm.set(RH, hash(++i, word0, c1, word4));
    cm.set(RH, hash(++i, word0, c1, word1, word4));
    cm.set(RH, hash(++i, word0, c1, word1, word3));
    cm.set(RH, hash(++i, word0, c1, word2, word3));
  } else {
    i += 6;
  }

  const uint8_t g = groups & 0xff;
  cm.set(RH, hash(++i, opened, wlWmeMbc, g, pdfTextParserState));
  cm.set(RH, hash(++i, opened, c, static_cast<uint64_t>(dist != 0), pdfTextParserState));
  cm.set(RH, hash(++i, opened, word0)); // book1, book2, dickens, enwik


  cm.set(RH, hash(++i, groups));
  cm.set(RH, hash(++i, groups, c));
  cm.set(RH, hash(++i, groups, c4 & 0x0000ffff));

  f4 = (f4 << 4) | (c1 == ' ' ? 0 : c1 >> 4);
  cm.set(RH, hash(++i, f4 & 0x0fff));
  cm.set(RH, hash(++i, f4));

  int fl = 0;
  if( c1 != 0 ) {
    if( isalpha(c1) != 0 ) {
      fl = 1;
    } else if( ispunct(c1) != 0 ) {
      fl = 2;
    } else if( isspace(c1) != 0 ) {
      fl = 3;
    } else if(c1 == 0xff ) {
      fl = 4;
    } else if(c1 < 16 ) {
      fl = 5;
    } else if(c1 < 64 ) {
      fl = 6;
    } else {
      fl = 7;
    }
  }
  mask = (mask << 3) | fl;

  cm.set(RH, hash(++i, mask));
  cm.set(RH, hash(++i, mask, c1));
  cm.set(RH, hash(++i, mask, c4 & 0x00ffff00));
  cm.set(RH, hash(++i, mask & 0x1ff, f4 & 0x00fff0)); // for some binary files

  if( isTextBlock ) {
    cm.set(RH, hash(++i, word0, c1, llog(wordGap), mask & 0x01ff,
                (static_cast<uint32_t>(wordLen1 > 3) << 2) |
                (static_cast<uint32_t>(lastUpper < lastLetter + wordLen1) << 1) |
                (static_cast<uint32_t>(lastUpper < wordLen0 + wordLen1 + wordGap)))); //weak

    // indirect contexts
    const uint8_t R_ = CM_USE_RUN_STATS;
    uint16_t htoken = iCtxLarge.get(currentToken); //2-byte history
    cm.set(R_, hash(++i, wlWmeMbc << 8 | htoken));
    cm.set(R_, hash(++i, wlWmeMbc << 8 | (htoken & 0xff), c));
    cm.set(R_, hash(++i, wlWmeMbc << 8 | (htoken & 0xff), c4 & 0xffff));
    cm.set(R_, hash(++i, (htoken & 0xff) , (uint32_t)groups, groups >> 32)); // nci
    cm.set(R_, hash(++i, htoken, (uint32_t)groups));
  } else {
    i += 6;
  }

  assert(int(i) == nCM2_TEXT);
}
