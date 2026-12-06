"""Text side of the pipeline: normalisation, the character vocabulary, and encoding.

Owner: Data & Features Lead. SHARED CONTRACT: training, evaluation, the Whisper
baseline and serving all use these functions. Changing VOCAB or normalize()
invalidates trained checkpoints and changes every WER number, so tell the group first.

Why characters? A CTC model outputs one symbol per audio frame. Predicting letters
(about 30 symbols) works with a small dataset and can spell drug names it has
never seen, which a fixed word list cannot.
"""

from __future__ import annotations

import re
import unicodedata

# Index 0 is the CTC "blank" (models/rnn_ctc.py uses blank=0). Then space, a-z, apostrophe.
BLANK = "<blank>"
VOCAB: list[str] = [BLANK, " "] + [chr(c) for c in range(ord("a"), ord("z") + 1)] + ["'"]
CHAR_TO_ID: dict[str, int] = {ch: i for i, ch in enumerate(VOCAB)}

_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
         "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
         "seventeen", "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_SCALES = [(10**9, "billion"), (10**6, "million"), (1000, "thousand"), (100, "hundred")]


def number_to_words(n: int) -> str:
    """12 -> "twelve", 105 -> "one hundred five". Used so "2" and "two" score the same."""
    if n < 20:
        return _ONES[n]
    if n < 100:
        tens, ones = divmod(n, 10)  # divmod(45, 10) gives tens = 4, ones = 5
        if ones == 0:
            return _TENS[tens]  # 40 -> "forty"
        else:
            return _TENS[tens] + " " + _ONES[ones]  # 45 -> "forty five"
    for value, name in _SCALES:
        if n >= value:
            high, rest = divmod(n, value)  # 1250 with value 1000 gives high = 1, rest = 250
            words = number_to_words(high) + " " + name
            if rest == 0:
                return words
            else:
                return words + " " + number_to_words(rest)
    return str(n)  # unreachable


def _verbalise_number(match: re.Match) -> str:
    text = match.group(0).replace(",", "")
    if "." in text:  # 1.5 -> "one point five"
        whole, frac = text.split(".", 1)  # "1.5" gives whole = "1", frac = "5"
        # Read each digit after the point on its own: ".25" -> "two five".
        digit_words = []
        for d in frac:
            if d.isdigit():
                digit_words.append(_ONES[int(d)])
        digits = " ".join(digit_words)
        return f" {number_to_words(int(whole or 0))} point {digits} "
    return f" {number_to_words(int(text))} "


# Dosage units, written out so "15mg" and "fifteen milligrams" score the same.
_UNITS = {"mg": "milligram", "ml": "millilitre", "kg": "kilogram", "mcg": "microgram", "g": "gram"}
# A number, optional space, then a unit as a whole word: "15mg", "2.5 ml". Not a lone "g".
_UNIT_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(" + "|".join(_UNITS) + r")\b")


# Single letters joined by dots: "b.p.", "p.m", "i.v." -> "bp", "pm", "iv". Without this,
# Whisper's "B.P." becomes two words "b p" and is scored wrong against the transcript's "BP".
_DOTTED_RE = re.compile(r"\b[a-z](?:\.[a-z])+\.?")


def _expand_unit(match: re.Match) -> str:
    number = match.group(1)  # e.g. "15"
    unit = match.group(2)    # e.g. "mg"
    if number == "1":
        word = _UNITS[unit]        # 1 milligram
    else:
        word = _UNITS[unit] + "s"  # 2 milligrams
    return f"{number} {word}"


def _remove_dots(match: re.Match) -> str:
    """Join a dotted abbreviation: "b.p." -> "bp"."""
    return match.group(0).replace(".", "")


def normalize(text: str) -> str:
    """Bring a transcript (or a model output) into one standard form before training or scoring.

    "Patient took 2 Tablets, café-style!" -> "patient took two tablets cafe style"

    Steps: strip accents, lowercase, join dotted letters (b.p. -> bp),
    dosage units -> words, numbers -> words,
    every other symbol -> space, collapse spaces.
    TODO(data lead): common clinical abbreviations, each with a test.
    """
    text = unicodedata.normalize("NFKD", text)
    # NFKD splits "é" into "e" plus an accent mark; now drop the accent marks.  café -> cafe
    kept_chars = []
    for ch in text:
        if not unicodedata.combining(ch):
            kept_chars.append(ch)
    text = "".join(kept_chars)
    text = text.lower().replace("’", "'")
    text = _DOTTED_RE.sub(_remove_dots, text)        # b.p. -> bp
    text = _UNIT_RE.sub(_expand_unit, text)          # 15mg -> 15 milligrams (before numbers)
    text = re.sub(r"\d[\d,]*(?:\.\d+)?", _verbalise_number, text)
    text = re.sub(r"[^a-z' ]+", " ", text)          # hyphens, punctuation, symbols -> space
    text = re.sub(r"(^|\s)'+|'+(\s|$)", r"\1\2", text)  # drop quote marks, keep "don't"
    return " ".join(text.split())


def encode(text: str) -> list[int]:
    """Normalise, then turn each character into its id in VOCAB."""
    ids = []
    for ch in normalize(text):
        if ch in CHAR_TO_ID:
            ids.append(CHAR_TO_ID[ch])
    return ids


def decode_ids(ids) -> str:
    """Ids back to text, skipping the blank. (Collapsing CTC repeats is decode.py's job.)"""
    chars = []
    for i in ids:
        if 0 < i < len(VOCAB):  # 0 is the blank; ids past the end of VOCAB are skipped
            chars.append(VOCAB[i])
    return "".join(chars)
