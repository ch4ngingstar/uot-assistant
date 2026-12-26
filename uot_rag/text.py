"""Text utilities for mixed Arabic / English documents.

Two levels of normalisation are used:
* clean_text()      - for storage and display: fixes PDF artefacts but keeps the
                      text readable (diacritics and letter forms are kept).
* normalize_for_search() / tokenize() - aggressive form used only by the
                      keyword (BM25) retriever so that spelling variants match.
"""
import re
import unicodedata

AR_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
TATWEEL = "ـ"
ARABIC_CHAR = re.compile(r"[؀-ۿ]")
LATIN_CHAR = re.compile(r"[A-Za-z]")
TOKEN = re.compile(r"[ء-ي٠-٩]+|[a-z0-9]+")
BIDI_MARKS = re.compile(r"[‎‏‪-‮⁦-⁩﻿]")

# --- PDF text-quality signals ---------------------------------------------------
# Letters such as U+063B-U+063F almost never occur in Arabic text; they appear when a
# PDF font has a wrong ToUnicode table (glyphs mapped to neighbouring code points).
RARE_LETTERS = re.compile(r"[ػ-ؿ]")
# Lam-alef ligatures extracted in reversed order ("لا" -> "ال"): "اال", "األ", "اإل"...
REVERSED_LIG = re.compile(r"ا[اأإآ]ل|ال(?=ت\b)")
AR_WORD = re.compile(r"[ء-ي]+")

AR_PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال")
AR_SUFFIXES = ("ات", "ون", "ين", "ها", "يه", "هم", "كم", "ه")  # "ه" = normalised ة

STOPWORDS = {
    # Arabic function words
    "في", "من", "على", "الى", "إلى", "عن", "مع", "هذا", "هذه", "ذلك", "التي", "الذي",
    "او", "أو", "ثم", "كما", "قد", "لا", "ما", "هل", "كل", "بين", "وفي", "و", "ان", "أن",
    "إن", "كان", "عند", "لكل", "هو", "هي", "تم", "حيث", "ايضا", "اي",
    # English function words
    "the", "a", "an", "of", "and", "or", "to", "in", "on", "for", "is", "are", "was",
    "be", "by", "with", "as", "at", "it", "this", "that", "from", "what", "which", "who",
    "how", "do", "does", "can", "i", "my", "me", "you", "your", "about", "there", "any",
}


def clean_text(text: str) -> str:
    """Repair common extraction artefacts while keeping the text human readable."""
    # NFKC maps Arabic presentation forms (U+FB50-U+FEFF) emitted by many PDF
    # generators back to the normal letters, and fixes ligatures like "ﬁ".
    text = unicodedata.normalize("NFKC", text)
    text = text.replace(TATWEEL, "")
    text = BIDI_MARKS.sub("", text.replace(" ", " "))
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_for_search(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = AR_DIACRITICS.sub("", text).replace(TATWEEL, "")
    text = re.sub("[إأآٱ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    # Arabic-Indic digits -> ASCII so "٢٠٢٤" matches "2024"
    text = text.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    return text


def _light_stem(tok: str) -> str:
    if not ARABIC_CHAR.match(tok):
        # very light English stemming: plural "s"
        return tok[:-1] if len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss") else tok
    for p in AR_PREFIXES:
        if tok.startswith(p) and len(tok) - len(p) >= 3:
            tok = tok[len(p):]
            break
    for s in AR_SUFFIXES:
        if tok.endswith(s) and len(tok) - len(s) >= 3:
            tok = tok[: -len(s)]
            break
    return tok


def tokenize(text: str) -> list[str]:
    """Tokens for BM25: normalised, stop-words removed, lightly stemmed."""
    toks = TOKEN.findall(normalize_for_search(text))
    return [_light_stem(t) for t in toks if t not in STOPWORDS and len(t) > 1]


# Anything that is not Arabic, Latin, digits, punctuation or whitespace. Broken font
# tables often map Arabic glyphs into unrelated blocks (e.g. Canadian syllabics).
FOREIGN = re.compile(r"[^؀-ۿݐ-ݿࢠ-ࣿ\s -~ -ɏ"
                     r"̀-ӿ"            # combining marks, Greek, Cyrillic (maths / symbols)
                     r" -⯿"            # punctuation, currency, arrows, maths, boxes, dingbats
                     r"-"            # private use: Symbol / Wingdings bullets
                     r"ﭐ-﷿ﹰ-﻿＀-￯]")
# In visually-ordered (reversed) Arabic text, sentence-final punctuation shows up
# at the START of lines instead of the end.
LINE_START_PUNCT = re.compile(r"^\s*[.،:؛]\s*[ء-ي]", re.M)
LINE_END_PUNCT = re.compile(r"[ء-ي]\s*[.،:؛]\s*$", re.M)


def text_quality(text: str) -> dict:
    """Per-1000-Arabic-letter rates of the extraction faults above."""
    ar = max(len(ARABIC_CHAR.findall(text)), 1)
    letters = ar + len(LATIN_CHAR.findall(text))
    starts, ends = len(LINE_START_PUNCT.findall(text)), len(LINE_END_PUNCT.findall(text))
    return {"arabic_chars": ar,
            # foreign glyphs are measured against all letters so English documents
            # with a little Arabic are not flagged by a few odd symbols
            "rare_per_k": len(RARE_LETTERS.findall(text)) * 1000 / ar
                          + len(FOREIGN.findall(text)) * 1000 / letters,
            "lig_per_k": len(REVERSED_LIG.findall(text)) * 1000 / ar,
            "reversed": starts >= 5 and starts > 2 * ends}


_LIG_PAIRS = (("ال", "لا"), ("أل", "لأ"), ("إل", "لإ"), ("آل", "لآ"))
_PREFIX = set("وبفكل")


def _lig_variants(word: str) -> list[str]:
    """All spellings obtained by un-reversing non-initial alef+lam pairs."""
    variants = {word}
    for i in range(1, len(word) - 1):
        if i == 1 and word[0] in _PREFIX and word[1:3] == "ال":  # و+ال definite article
            continue
        for bad, good in _LIG_PAIRS:
            if word[i:i + 2] == bad:
                variants |= {v[:i] + good + v[i + 2:] for v in list(variants) if v[i:i + 2] == bad}
    return list(variants)


def repair_lam_alef(text: str, vocab: dict[str, int]) -> str:
    """Repair reversed lam-alef ligatures ("المؤهالت" -> "المؤهلات").

    The same letters can be legitimate ("سؤال"), so each candidate spelling is
    looked up in a vocabulary built from cleanly-extracted documents and the most
    frequent one wins. Unknown words starting with "اال"/"األ" are always broken."""
    def fix(m: re.Match) -> str:
        w = m.group(0)
        cands = _lig_variants(w)
        if len(cands) == 1:
            return w
        best = max(cands, key=lambda c: (vocab.get(c, 0), c != w and w.startswith(("اال", "األ", "اإل"))))
        if vocab.get(best, 0) == 0 and not w.startswith(("اال", "األ", "اإل")):
            return w
        return best
    return AR_WORD.sub(fix, text)


def ar_bigrams(text: str):
    """Adjacent Arabic word pairs within each line (normalised spelling)."""
    for line in text.splitlines():
        words = AR_WORD.findall(normalize_for_search(line))
        yield from zip(words, words[1:])


def is_visually_ordered(text: str, bigrams: dict) -> bool:
    """True if the Arabic words of the text run in reversed (visual) order.

    Word pairs are looked up in a bigram table learned from cleanly-ordered
    text: reversed text matches the table far better backwards than forwards."""
    fwd = rev = 0
    for a, b in ar_bigrams(text):
        fwd += bigrams.get((a, b), 0) > 0
        rev += bigrams.get((b, a), 0) > 0
    return rev >= 20 and rev > 2 * fwd


def reverse_visual_lines(text: str) -> str:
    """Restore logical order: reverse the word order of every Arabic-dominant line."""
    out = []
    for line in text.splitlines():
        if len(ARABIC_CHAR.findall(line)) > len(LATIN_CHAR.findall(line)):
            # bracket glyphs are already mirrored in visual-order PDFs, so only words move
            line = " ".join(reversed(line.split()))
        out.append(line)
    return "\n".join(out)


def detect_language(text: str) -> str:
    ar = len(ARABIC_CHAR.findall(text))
    en = len(LATIN_CHAR.findall(text))
    return "ar" if ar >= en else "en"
