#include "NestModel.hpp"

static ALWAYS_INLINE bool isWordChar(const uint8_t c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c >= 0x80;
}

static ALWAYS_INLINE bool isSpaceChar(const uint8_t c) {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

static ALWAYS_INLINE bool isSentencePunct(const uint8_t c) {
  return c == '.' || c == ',' || c == '!' || c == '?' || c == ';' || c == ':';
}

static constexpr int SYM_OPEN_DQ = 256, SYM_CLOSE_DQ = 257, SYM_OPEN_SQ = 258, SYM_CLOSE_SQ = 259;
static constexpr uint8_t OPENER_CHAR[7] = {0, '(', '[', '{', '<', '"', '\''};
static constexpr uint8_t T_PAREN = 1, T_BRACKET = 2, T_BRACE = 3, T_ANGLE = 4, T_DQUOTE = 5, T_SQUOTE = 6;

NestModel::NestModel(const Shared* const sh, const uint64_t size) : shared(sh), cm(sh, size, nCM, 64) {}

void NestModel::addContent(const uint8_t c) {
  Group &g = stack[depth];
  g.content = (g.content + c + 1) * 0x9E3779B1u;
  g.tail = g.tail << 8 | c;
  if (!isSpaceChar(c)) {
    g.wsTail = g.wsTail << 8 | c;
  } else if ((g.wsTail & 0xff) != ' ') {
    g.wsTail = g.wsTail << 8 | ' ';
  }
  if (g.len < 0xffff) {
    g.len++;
  }
  if (c == ',' || c == ';' || c == '|' || c == '\t') {
    if (g.items < 0xffff) {
      g.items++;
    }
  }
}

void NestModel::push(const int type, const uint32_t pos, const uint8_t prevByte) {
  if (depth == STACK_SIZE - 1) { // drop the oldest group
    memmove(&stack[1], &stack[2], sizeof(Group) * (STACK_SIZE - 2));
    depth--;
  }
  depth++;
  Group &g = stack[depth];
  g.openPos = pos;
  // what precedes the opener: an adjacent word (like in "foo(" or "key=\"") or else the item index in the parent group (like a column)
  const uint32_t parentItems = stack[depth - 1].items;
  const bool wordIsAdjacent = wordEndPos + 1 >= pos;
  g.pre = static_cast<uint32_t>(hash(type, prevByte, wordIsAdjacent ? lastWordHash : parentItems + 1, wordIsAdjacent) >> 32);
  g.content = 0;
  g.tail = 0;
  g.wsTail = stack[depth - 1].wsTail << 8 | OPENER_CHAR[type]; // continues from the parent level
  g.len = 0;
  g.items = 0;
  g.type = static_cast<uint8_t>(type);
  const uint32_t key = g.pre >> (32 - REF_BITS);
  g.refPos = refStart[key];
  g.refLen = refLength[key];
  g.miss = 0;
}

void NestModel::pop(const int index, const uint32_t pos, const uint8_t closer) {
  assert(index >= 1 && index <= depth);
  const Group &g = stack[index];
  closedType = g.type;
  closedContent = g.len < 16 ? g.content : (0x10000u | g.len >> 4);
  closedPos = pos;
  const uint32_t key = g.pre >> (32 - REF_BITS);
  const uint32_t rawLen = pos - 1 - g.openPos;
  refStart[key] = g.openPos;
  refLength[key] = static_cast<uint16_t>(rawLen < 0xffff ? rawLen : 0xffff);
  depth = index - 1;
  addContent(closer);
}

// find the open group of the given type near the top of the stack
// brackets can't close a group opened outside of a double-quoted string
int NestModel::findOpen(const int type, const int maxSearch) const {
  const int limit = depth > maxSearch ? depth - maxSearch : 0;
  for (int i = depth; i > limit; i--) {
    const uint8_t t = stack[i].type;
    if (t == type) {
      return i;
    }
    if (t == T_DQUOTE) {
      break;
    }
  }
  return 0;
}

// find the nearest open quote (of any kind) near the top of the stack
int NestModel::findQuote(const int maxSearch) const {
  const int limit = depth > maxSearch ? depth - maxSearch : 0;
  for (int i = depth; i > limit; i--) {
    if (stack[i].type >= T_DQUOTE) {
      return i;
    }
  }
  return 0;
}

// character classes for the class history contexts
// (letter case and individual punctuation characters are covered by CharGroupModel)
enum CharClass : uint32_t {
  CC_OTHER = 0,     // other symbols and control characters
  CC_VOWEL = 1,     // a e i o u (either case)
  CC_CONSONANT = 2, // other ASCII letters
  CC_SPACE = 3,     // whitespace
  CC_DIGIT = 4,
  CC_UTF8 = 5,      // bytes of multi-byte UTF-8 characters
  CC_JOINER = 6,    // ' and -: joining parts of a word
  CC_PUNCT = 7      // . , ; : ! ?
};
static constexpr int CLASS_BITS = 3;

static ALWAYS_INLINE uint32_t charClass(const uint8_t c) {
  const uint8_t lc = c | 0x20; // lowercase for letters
  if (lc == 'a' || lc == 'e' || lc == 'i' || lc == 'o' || lc == 'u') return CC_VOWEL;
  if (lc >= 'a' && lc <= 'z') return CC_CONSONANT;
  if (c >= '0' && c <= '9') return CC_DIGIT;
  if (c >= 0x80) return CC_UTF8;
  if (c == ' ' || c == '\n' || c == '\t' || c == '\r') return CC_SPACE;
  if (c == '\'' || c == '-') return CC_JOINER;
  if (c == '.' || c == ',' || c == ';' || c == ':' || c == '!' || c == '?') return CC_PUNCT;
  return CC_OTHER;
}

static ALWAYS_INLINE bool isLetterClass(const uint32_t cls) {
  return cls == CC_VOWEL || cls == CC_CONSONANT || cls == CC_UTF8;
}

void NestModel::updateClasses(const uint8_t c) {
  constexpr uint32_t histMask = (1u << (5 * CLASS_BITS)) - 1; // last 5 classes
  const uint32_t cls = charClass(c);
  if (isLetterClass(cls)) {
    if (!isLetterClass(lastClass)) {
      letterHash = 0;
    }
    letterHash = letterHash * 273 * 16 + (cls == CC_UTF8 ? c : c | 0x20) + 1; // max 8 chars
  } else if (!isLetterClass(lastClass)) {
    letterHash = 0;
  }
  classHist = (classHist << CLASS_BITS | cls) & histMask;
  if (cls != lastClass) {
    classRuns = (classRuns << CLASS_BITS | cls) & histMask;
    lastClass = cls;
  }
  if (isLetterClass(cls) || cls == CC_DIGIT) {
    sinceSpecial++;
  } else {
    sinceSpecial = 0;
  }
  // punctuation seen since the start of the sentence (or since a colon): an order-insensitive multiset hash
  if (c == '.' || c == '!' || c == '?' || c == '\n') {
    punct = 0;
  } else if (c == ':') {
    punct = 1;
  } else if (c > ' ' && c < 0x7f && !isWordChar(c)) {
    punct += (c + 1) * 0x9E3779B1u;
  }
}

void NestModel::update(const uint32_t c4, const uint32_t c8, const uint32_t pos) {
  const uint8_t c = c4 & 0xff;
  updateClasses(c);

  // indentation
  if (c == '\n') {
    if (!inIndent) {
      prevIndent = indent;
    }
    indent = 0;
    inIndent = true;
  } else if (inIndent) {
    if (c == ' ' || c == '\t') {
      if (indent < 255) {
        indent++;
      }
    } else if (c != '\r') {
      inIndent = false;
    }
  }

  // compare the new byte with the reference group
  if (depth > 0) {
    Group &g = stack[depth];
    const uint32_t o = pos - 1 - g.openPos;
    if (g.refPos != 0 && o <= g.refLen && g.miss < 255 && pos - g.refPos < REF_MAX_DIST) {
      if (shared->buf[g.refPos + o] != c) {
        g.miss++;
      }
    }
  }

  // a pending ' is a closing quote when it is not followed by a letter
  if (pendingQuote) {
    pendingQuote = false;
    if (!isWordChar(c) && depth > 0 && stack[depth].type == T_SQUOTE) {
      pop(depth, pos - 1, '\'');
    }
  }

  if (depth > 0) {
    const Group &g = stack[depth];
    // a single quote directly followed by a bracket or whitespace was not an opening quote (e.g. lisp quote, ' ')
    if (g.type == T_SQUOTE && g.len == 0 && (c == '(' || c == '[' || c == '{' || isSpaceChar(c))) {
      depth--;
    }
    // forget quotes and tags that were open for too long
    else if (g.type >= T_ANGLE && pos - g.openPos > 4096) {
      depth--;
    }
  }

  // word tracking
  if (isWordChar(c)) {
    wordHash = wordHash * 273 * 16 + c + 1; // max 8 chars
  } else if (wordHash != 0) {
    lastWordHash = wordHash;
    wordHash = 0;
    wordEndPos = pos;
  }

  // recognize multi-byte quotes and tags: these replace the byte to be processed (sym) and the byte preceding it (prev)
  int sym = c;
  uint8_t prev = (c4 >> 8) & 0xff;
  const uint8_t prev2 = (c4 >> 16) & 0xff;
  if (c >= 0x80) {
    if (prev == 0x80 && prev2 == 0xE2) { // UTF-8 general punctuation
      if (c == 0x9C) sym = SYM_OPEN_DQ; // left double quotation mark
      else if (c == 0x9D) sym = SYM_CLOSE_DQ; // right double quotation mark
      else if (c == 0x98) sym = SYM_OPEN_SQ; // left single quotation mark
      else if (c == 0x99) sym = SYM_CLOSE_SQ; // right single quotation mark (or apostrophe)
      prev = c4 >> 24;
    } else if (prev == 0xC2) {
      if (c == 0xAB) sym = SYM_OPEN_DQ; // left-pointing double angle quotation mark
      else if (c == 0xBB) sym = SYM_CLOSE_DQ; // right-pointing double angle quotation mark
      prev = (c4 >> 16) & 0xff;
    }
  } else if (c == ';') {
    if (c4 == 0x266C743B) { // &lt;
      sym = '<';
      prev = c8 & 0xff;
    } else if (c4 == 0x2667743B) { // &gt;
      sym = '>';
      prev = c8 & 0xff;
    } else if (c4 == 0x756F743B && (c8 & 0xffff) == 0x2671) { // &quot;
      sym = '"';
      prev = (c8 >> 16) & 0xff;
    }
  }

  const bool escaped = sym == c && prev == '\\' && prev2 != '\\';
  const uint8_t top = stack[depth].type;
  int idx = 0;
  if (!escaped) {
    switch (sym) {
      case '(': push(T_PAREN, pos, prev); return;
      case '[': push(T_BRACKET, pos, prev); return;
      case '{': push(T_BRACE, pos, prev); return;
      case '<': push(T_ANGLE, pos, prev); return;
      case ')': idx = findOpen(T_PAREN, 4); break;
      case ']': idx = findOpen(T_BRACKET, 4); break;
      case '}': idx = findOpen(T_BRACE, 4); break;
      case '>': idx = findOpen(T_ANGLE, 2); break;
      case '"': {
        if (top == T_SQUOTE) { // a double quote inside a single-quoted string
          break;
        }
        if (top == T_DQUOTE) {
          idx = depth;
        } else {
          idx = findOpen(T_DQUOTE, 3);
          if (idx == 0 || isSpaceChar(prev)) {
            idx = 0;
            if (!isWordChar(prev)) {
              push(T_DQUOTE, pos, prev);
              return;
            }
          }
        }
        break;
      }
      case '\'': {
        if (isSentencePunct(prev)) { // ,' or !' etc. is a closing quote
          idx = findQuote(3);
          break;
        }
        if (top == T_DQUOTE) { // apostrophe inside a double-quoted string
          break;
        }
        if (top == T_SQUOTE) {
          if (isWordChar(prev)) { // apostrophe or closing quote? decide later
            pendingQuote = true;
          } else if (isSpaceChar(prev)) { // probably a new quote: the previous one was lost
            depth--;
            push(T_SQUOTE, pos, prev);
            return;
          } else {
            idx = depth;
          }
        } else if (!isWordChar(prev)) {
          push(T_SQUOTE, pos, prev);
          return;
        }
        break;
      }
      case '`': {
        if (top == T_DQUOTE) {
          break;
        }
        if (top == T_SQUOTE && !isSpaceChar(prev)) {
          idx = depth;
        } else if (!isWordChar(prev)) {
          push(T_SQUOTE, pos, prev);
          return;
        }
        break;
      }
      case SYM_OPEN_DQ: push(T_DQUOTE, pos, prev); return;
      case SYM_CLOSE_DQ: idx = findOpen(T_DQUOTE, 3); break;
      case SYM_OPEN_SQ: push(T_SQUOTE, pos, prev); return;
      case SYM_CLOSE_SQ: {
        if (isSentencePunct(prev)) {
          idx = findQuote(3);
        } else if (top == T_SQUOTE) {
          if (isWordChar(prev)) { // apostrophe or closing quote? decide later
            pendingQuote = true;
          } else {
            idx = depth;
          }
        }
        break;
      }
      default:
        break;
    }
  }
  if (idx != 0) {
    pop(idx, pos, c);
    return;
  }

  addContent(c);

  if (c == '\n') {
    if (prev == '\n' || (prev == '\r' && prev2 == '\n')) { // blank line: forget open quotes and tags
      for (int i = 1; i <= depth; i++) {
        if (stack[i].type >= T_ANGLE) {
          depth = i - 1;
          break;
        }
      }
    }
    if (depth == 0) { // new line at base level
      Group &g = stack[0];
      g.openPos = pos;
      g.content = 0;
      g.tail = 0;
      g.len = 0;
      g.items = 0;
    }
  }
}

void NestModel::mix(Mixer &m) {
  INJECT_SHARED_bpos
  if (bpos == 0) {
    INJECT_SHARED_c4
    INJECT_SHARED_c8
    INJECT_SHARED_pos
    const uint8_t c1 = c4 & 0xff;
    update(c4, c8, pos);

    const Group &g = stack[depth];
    const uint32_t t = g.type;
    const uint32_t len = g.len;
    const uint32_t lenQ = len < 4 ? len : len < 8 ? 4 : len < 16 ? 5 : len < 32 ? 6 : 7;
    const uint32_t items = g.items < 3 ? g.items : 3;
    uint32_t sig = t;
    if (depth >= 1) sig |= stack[depth - 1].type << 3;
    if (depth >= 2) sig |= stack[depth - 2].type << 6;
    const uint32_t d = depth < 7 ? depth : 7;
    const uint32_t since = pos - closedPos;

    // expected byte from the reference group
    uint32_t expected = 257;
    if (depth > 0 && g.refPos != 0 && pos - g.refPos < REF_MAX_DIST) {
      const uint32_t o = pos - g.openPos;
      expected = o <= g.refLen ? shared->buf[g.refPos + o] : 256;
    }
    const uint32_t miss = g.miss < 3 ? g.miss : 3;
    uint32_t nestSig = sig;
    if (depth >= 3) nestSig |= stack[depth - 3].type << 9;

    const uint32_t d15 = depth < 15 ? depth : 15;
    const uint8_t R_ = CM_USE_RUN_STATS;

    uint64_t i = 0;

    // position in the current group and its closing
    cm.set(R_, hash(++i, t, d, lenQ, items, c1));
    // indentation vs. nesting depth
    cm.set(R_, inIndent ? hash(256, d15, t, indent, prevIndent) : hash(257, d15, t, indent, c1));
    ++i;
    // the last bytes at the current level (nested groups are collapsed)
    cm.set(R_, hash(++i, sig, g.items, g.tail & 0xffffff));
    // the same with whitespace runs and line breaks collapsed into a single space
    cm.set(R_, hash(++i, sig, g.wsTail));
    // just after a group was closed: the closed group and the bytes since; otherwise what preceded the current group
    if (since < 4) {
      cm.set(R_, hash(++i, closedType, closedContent, since, since == 0 ? 0 : c4 & (0xffffffffu >> (32 - 8 * since))));
    } else {
      cm.set(R_, hash(++i, t, g.pre, c4 & 0xffff));
    }
    // order-2 within the nesting signature
    cm.set(R_, hash(++i, sig, d, c4 & 0xffff));
    // byte expected from the previous group with the same pre
    cm.set(R_, hash(++i, t, expected, miss));
    // character class contexts
    cm.set(R_, hash(++i, nestSig, letterHash, ilog2(sinceSpecial + 1)));
    cm.set(R_, hash(++i, classHist, c1));
    cm.set(R_, hash(++i, classRuns, t));
    cm.set(R_, hash(++i, punct, sig));

    assert(int(i) == nCM);
  }
  cm.mix(m);
}
