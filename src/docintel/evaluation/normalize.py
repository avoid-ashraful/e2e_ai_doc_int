"""Text normalisation and tokenisation shared by the frozen reference and the scorer.

Both sides of every comparison (reference native text, pipeline extraction) go through exactly
these functions, so the rules below ARE the matching rules. They are repeated in
`reference/README.md`; `NORMALISATION_VERSION` is recorded in the manifest and must be bumped
whenever a rule changes (which invalidates the frozen token file).

Rules, in order (`normalise_text`):
 1. Unicode NFKC (folds ligatures such as U+FB01 "fi", full-width forms, no-break and en/em spaces,
    superscript digits, the ellipsis character).
 2. Soft hyphens (U+00AD), zero-width characters and BOM are deleted; other control characters
    (except newline/tab/form feed) become a space.
 3. Quotes: every single-quote-like character -> "'", every double-quote-like character -> '"'.
 4. Dashes: hyphen, non-breaking hyphen, figure dash, en dash, em dash, horizontal bar and the
    minus sign -> "-".
 5. Case: `str.casefold()` (comparison is case-insensitive).
 6. Whitespace between a currency sign and a digit, and between a digit and "%", is removed
    ("£ 65bn" == "£65bn", "2.4 %" == "2.4%").

Tokenisation (`tokenise`), applied to the normalised text:
 * Numeric tokens are found first. A numeric token is an optional sign, an optional currency
   sign (£ $ €), digits with optional thousands commas, an optional decimal part and an optional
   scale suffix (% bn m k tn), not glued to a preceding letter/digit and not followed by a letter.
   A number wrapped alone in parentheses keeps them, because in accounts "(567)" means negative:
   "(567)" != "567". Thousands commas are KEPT in the strict form ("1,234" != "1234" != "1.234");
   `numeric_value_form` gives the lenient form with commas removed. A sign directly after a digit
   or letter is a range/compound hyphen, not a minus ("2024-25" -> "2024", "25").
 * A footnote marker glued to a word ("Group72", "(Restated)73") is split off: two or more letters
   followed by 1-3 digits at the end of a token -> the word plus a numeric token.
 * Word tokens are the remaining maximal runs of letters/digits (internal apostrophes kept:
   "treasury's") that contain at least one letter. Hyphens, slashes, dots, "@" and all other
   punctuation separate tokens and are never part of one ("non-budget" -> "non", "budget";
   an e-mail address becomes its dot/@-separated parts). Remaining digit-only runs are numeric.
 * Line-break hyphenation: "frag-<whitespace>ment" is joined into one word only when the joined
   word is in the supplied vocabulary AND at least one fragment is not itself a vocabulary word
   (so "Interna-/tional" joins, "day-to-/day" and "non-/compliance" do not).
 * A lone dash used as a nil value in a table is punctuation and produces no token.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

NORMALISATION_VERSION = "1"

_DELETE = dict.fromkeys(map(ord, "\u00ad\u200b\u200c\u200d\u2060\ufeff"))
_SINGLE_QUOTES = "\u2018\u2019\u201a\u201b\u2032\u02bc\u0060\u00b4"
_DOUBLE_QUOTES = "\u201c\u201d\u201e\u201f\u2033\u00ab\u00bb"
_DASHES = "\u2010\u2011\u2012\u2013\u2014\u2015\u2212\u2043\ufe58\ufe63\uff0d"
_FOLD = {ord(c): "'" for c in _SINGLE_QUOTES}
_FOLD.update({ord(c): '"' for c in _DOUBLE_QUOTES})
_FOLD.update({ord(c): "-" for c in _DASHES})

_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0e-\x1f\x7f]")
_CURRENCY_SPACE_RE = re.compile(r"([£$€])[ \t]+(?=\d)")
_PERCENT_SPACE_RE = re.compile(r"(?<=\d)[ \t]+%")

_NUM_CORE = r"[-+]?[£$€]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:%|bn|tn|m|k)?(?![a-z0-9])"
_NUM_RE = re.compile(
    r"(?<![a-z0-9])(?<![a-z0-9][-+])(?:\((?P<paren>" + _NUM_CORE + r")\)|(?P<bare>" + _NUM_CORE + r"))"
)
# a sign that follows a digit/letter is a hyphen: retry the number without the sign
_NUM_NOSIGN_RE = re.compile(
    r"(?<![a-z0-9])(?P<bare>[£$€]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:%|bn|tn|m|k)?)(?![a-z0-9])"
)
_FOOTNOTE_GLUE_RE = re.compile(r"(?<![a-z0-9'])([a-z]{2,})(\d{1,3})(?![a-z0-9])")
_WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)*")
_HYPHEN_BREAK_RE = re.compile(r"([a-z]+)-[ \t]*\n\s*([a-z]+)|([a-z]+)-[ \t]+([a-z]+)")


def normalise_text(text: str) -> str:
    """Rules 1-6 of the module docstring. Newlines are preserved."""
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_DELETE)
    text = _CTRL_RE.sub(" ", text)
    text = text.translate(_FOLD)
    text = text.casefold()
    text = _CURRENCY_SPACE_RE.sub(r"\1", text)
    text = _PERCENT_SPACE_RE.sub("%", text)
    return text


@dataclass(frozen=True)
class Tokens:
    words: list[str]
    numbers: list[str]


def _dehyphenate(text: str, vocabulary: frozenset[str] | set[str] | None) -> str:
    if not vocabulary:
        return text

    def repl(m: re.Match[str]) -> str:
        a, b = (m.group(1), m.group(2)) if m.group(1) is not None else (m.group(3), m.group(4))
        joined = a + b
        if joined in vocabulary and (a not in vocabulary or b not in vocabulary):
            return joined
        return m.group(0)

    return _HYPHEN_BREAK_RE.sub(repl, text)


def tokenise(text: str, vocabulary: frozenset[str] | set[str] | None = None) -> Tokens:
    """Normalise `text` and split it into word tokens and (strict-form) numeric tokens."""
    norm = _dehyphenate(normalise_text(text), vocabulary)
    norm = _FOOTNOTE_GLUE_RE.sub(r"\1 \2", norm)
    numbers: list[str] = []

    def take(m: re.Match[str]) -> str:
        if m.group("paren") is not None:
            numbers.append("(" + m.group("paren") + ")")
        else:
            numbers.append(m.group("bare"))
        return " "

    rest = _NUM_RE.sub(take, norm)

    def take_nosign(m: re.Match[str]) -> str:
        numbers.append(m.group("bare"))
        return " "

    rest = _NUM_NOSIGN_RE.sub(take_nosign, rest)
    words: list[str] = []
    for piece in _WORD_RE.findall(rest):
        piece = piece.strip("'")
        if not piece:
            continue
        if any(ch.isalpha() for ch in piece):
            words.append(piece)
        else:
            numbers.append(piece.replace("'", ""))
    return Tokens(words=words, numbers=numbers)


def numeric_value_form(token: str) -> str:
    """Lenient form of a numeric token: thousands commas removed, leading '+' dropped."""
    return token.replace(",", "").replace("+", "")


def word_vocabulary(pages_words: Iterable[Iterable[str]]) -> frozenset[str]:
    vocab: set[str] = set()
    for words in pages_words:
        vocab.update(w for w in words if w.isalpha())
    return frozenset(vocab)


_VALUE_RE = re.compile(r"^\(?\s*([-+]?)\s*[£$€]?\s*((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(%|bn|tn|m|k)?\s*\)?$")


def parse_number(text: str | None) -> str | None:
    """Normalised decimal string of a printed number: "(1,234)" -> "-1234", "2.4%" -> "2.4",
    "£65bn" -> "65" (scale suffix and currency are NOT applied; they are compared as units).
    Returns None when the text is not a single number."""
    if text is None:
        return None
    t = normalise_text(str(text)).strip()
    m = _VALUE_RE.match(t)
    if not m:
        return None
    negative = (t.startswith("(") and t.endswith(")")) != (m.group(1) == "-")
    digits = m.group(2).replace(",", "")
    if "." in digits:
        digits = digits.rstrip("0").rstrip(".") if digits.rstrip("0").rstrip(".") else "0"
        # keep printed precision out of equality: 2.40 == 2.4
    digits = digits.lstrip("0") or "0"
    if digits.startswith("."):
        digits = "0" + digits
    if negative and digits.strip("0.") != "":
        digits = "-" + digits
    return digits


def multiset(tokens: Iterable[str]) -> Counter[str]:
    return Counter(tokens)


def label_key(text: str | None) -> str:
    """Key used to compare row labels / column headers: word and number tokens joined by spaces."""
    if not text:
        return ""
    norm = _FOOTNOTE_GLUE_RE.sub(r"\1 \2", normalise_text(text))
    return " ".join(_WORD_RE.findall(norm.replace("'", "")))
