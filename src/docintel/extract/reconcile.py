"""Reconciliation of independent readings of the same piece of the page.

Rules (documented behaviour, covered by tests):

1. Readings are compared token by token after normalisation: whitespace is ignored, typographic
   variants of dashes/quotes are unified, and for tokens WITHOUT digits or currency symbols
   punctuation is ignored (case is NOT ignored: "SoCTE" != "SOCTE"). Tokens WITH digits or currency symbols ("critical" tokens) are
   compared exactly apart from whitespace, so "(1,234)" != "1,234" and "1,234" != "1.234".
2. If every reader that produced a reading agrees, the piece is verified.
3. Where readers differ, each position is decided by majority vote. Without a majority the
   reading of the first `tiebreak` reader that has one is taken (extraction passes the vision
   LLM, the most accurate single reader on the pages it is used for); otherwise the primary
   reader wins, except that a reading with a currency symbol beats one that shows a letter in
   its place (the known "£m" -> "Em" confusion).
4. A disagreement on a critical token ALWAYS sets `uncertain` - even when a majority exists.
   A disagreement on an ordinary word sets `uncertain` unless at least three readers took part
   and a strict majority agreed.
5. A token only one reader saw is kept only where the caller allows single-reader additions
   (table cells left empty by the primary reader); it is then uncertain, and the cell is filled
   from one reader only (tiebreak readers first). Elsewhere it is not
   added to the text but is named in the note.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher

_DASHES = dict.fromkeys(map(ord, "‐‑‒–—―−﹘﹣－"), "-")
_QUOTES = {ord("‘"): "'", ord("’"): "'", ord("“"): '"', ord("”"): '"', ord("`"): "'"}
_TRANS = {**_DASHES, **_QUOTES, ord("…"): "..."}
_CRITICAL = re.compile(r"[\d£$€¥]")
_PUNCT = re.compile(r"[^\w]+", re.UNICODE)


def clean(token: str) -> str:
    return unicodedata.normalize("NFKC", token).translate(_TRANS)


def is_critical(token: str) -> bool:
    return bool(_CRITICAL.search(token))


def key(token: str) -> str:
    """Comparison key of one token ('' = carries no comparable content, e.g. a bullet)."""
    t = clean(token)
    if is_critical(t):
        return t
    k = _PUNCT.sub("", t)
    if k:
        return k
    return "-" if t and set(t) <= {"-"} else ""


def tokens(text: str) -> list[str]:
    return text.split()


def joined_key(toks: list[str]) -> str:
    return "".join(key(t) for t in toks)


@dataclass
class Reconciled:
    tokens: list[str]
    verified: bool
    uncertain: bool
    note: str | None
    differing: list[dict] = field(default_factory=list)  # [{"at": i, engine: token, ...}]
    confirmations: int = 0  # readers (besides the primary) that agree on the final text

    @property
    def text(self) -> str:
        return " ".join(self.tokens)


def _currency_swap(a: str, b: str) -> str | None:
    """Return whichever of two tokens has a currency symbol where the other shows a letter."""
    if len(a) == len(b):
        for x, y in ((a, b), (b, a)):
            if any(cx in "£$€" and cy.isalpha() for cx, cy in zip(x, y, strict=True)) and all(
                cx == cy or (cx in "£$€" and cy.isalpha()) for cx, cy in zip(x, y, strict=True)
            ):
                return x
    return None


def _align(primary: list[str], other: list[str]) -> tuple[list[str | None], list[tuple[int, str]]]:
    """Map `other` onto the positions of `primary`.

    Returns (aligned, insertions): aligned[i] is the other reader's token at primary position i
    (None = no reading there); insertions are (position, token) the other reader has in addition."""
    pk, ok = [key(t) for t in primary], [key(t) for t in other]
    aligned: list[str | None] = [None] * len(primary)
    inserts: list[tuple[int, str]] = []
    sm = SequenceMatcher(a=pk, b=ok, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for d in range(i2 - i1):
                aligned[i1 + d] = other[j1 + d]
        elif tag == "replace":
            if "".join(pk[i1:i2]) == "".join(ok[j1:j2]):  # same characters, split differently
                for d in range(i2 - i1):
                    aligned[i1 + d] = primary[i1 + d]
            elif i2 - i1 == j2 - j1:
                for d in range(i2 - i1):
                    aligned[i1 + d] = other[j1 + d]
            elif i2 - i1 < j2 - j1:
                # the other reader has more tokens for the same stretch ("789" against "7 & 9"):
                # the surplus belongs to the last position, so the whole stretch competes as one
                n = i2 - i1
                for d in range(n - 1):
                    aligned[i1 + d] = other[j1 + d]
                aligned[i2 - 1] = " ".join(other[j1 + n - 1 : j2])
            else:  # the other reader has fewer tokens: pair greedily, the rest are gaps
                for d in range(j2 - j1):
                    aligned[i1 + d] = other[j1 + d]
        elif tag == "insert":
            for j in range(j1, j2):
                if ok[j]:
                    inserts.append((i1, other[j]))
    return aligned, inserts


def reconcile(
    readings: dict[str, list[str] | None],
    *,
    primary: str,
    allow_single_reader_fill: bool = False,
    surface_priority: tuple[str, ...] = (),
    tiebreak: tuple[str, ...] = (),
) -> Reconciled:
    """Reconcile token readings of one unit or cell. `readings[engine]` is the engine's token
    list, or None when that engine did not look at this piece (it then takes no part)."""
    present = {e: list(t) for e, t in readings.items() if t is not None}
    base = present.get(primary, [])
    others = {e: t for e, t in present.items() if e != primary}
    if not others:
        return Reconciled(base, verified=False, uncertain=False, note=None)
    base_key = joined_key(base)
    if all(joined_key(t) == base_key for t in others.values()):
        return Reconciled(base, verified=True, uncertain=False, note=None, confirmations=len(others))

    n_readers = len(present)
    order = (primary, *[e for e in surface_priority if e != primary], *[e for e in others if e not in surface_priority])
    aligned: dict[str, list[str | None]] = {}
    inserts: dict[str, list[tuple[int, str]]] = {}
    for e, toks in others.items():
        aligned[e], inserts[e] = _align(base, toks)

    chosen_at: list[str] = list(base)
    before: list[list[str]] = [[] for _ in range(len(base) + 1)]  # before[p] = additions ahead of base[p]
    differing: list[dict] = []
    uncertain = False
    notes: list[str] = []

    for i, tok in enumerate(base):
        if not key(tok):
            continue
        cands = {primary: tok}
        for e in others:
            a = aligned[e][i]
            if a is not None:
                cands[e] = a
        keys = {e: key(t) for e, t in cands.items()}
        if len(cands) == 1:
            if is_critical(tok):  # nobody else read this number at all
                uncertain = True
                differing.append({"at": i, primary: tok, "unconfirmed": True})
                notes.append(f"only {primary} read {tok!r}")
            continue
        if len(set(keys.values())) == 1:
            continue
        votes = Counter(keys.values())
        top, n = votes.most_common(1)[0]
        majority = n * 2 > len(cands) and n >= 2
        if majority:
            chosen = next(cands[e] for e in order if e in cands and keys[e] == top)
        else:
            chosen = next((cands[e] for e in tiebreak if e in cands), tok)
            if chosen is tok:
                for e in others:
                    if e in cands:
                        swap = _currency_swap(clean(tok), clean(cands[e]))
                        if swap is not None and swap != clean(tok):
                            chosen = cands[e]
                            break
        critical = any(is_critical(t) for t in cands.values())
        if critical or not (majority and n_readers >= 3):
            uncertain = True
        differing.append({"at": i, **cands, "chosen": chosen, "majority": majority})
        notes.append(" vs ".join(f"{e}={cands[e]!r}" for e in order if e in cands))
        chosen_at[i] = chosen

    # tokens the primary reader did not see
    extra: dict[tuple[int, str], list[tuple[str, str]]] = {}
    for e, ins in inserts.items():
        for pos, tok in ins:
            if key(tok):
                extra.setdefault((pos, key(tok)), []).append((e, tok))
    # an empty piece is filled from ONE reader's reading (tiebreak readers first), never from a mix
    fill_from = next((e for e in (*tiebreak, *order) if any(key(t) for _p, t in inserts.get(e, []))), None)
    for (pos, _k), seen in sorted(extra.items(), key=lambda kv: kv[0][0]):
        engines = sorted({e for e, _ in seen})
        tok = next(t for e in order for (e2, t) in seen if e2 == e)
        keep = len(engines) >= 2 or (allow_single_reader_fill and not base and fill_from in engines)
        differing.append({"at": pos, "added_by": engines, "token": tok, "kept": keep})
        if keep:
            before[pos].append(tok)
            if len(engines) < len(others) or len(engines) < 2 or is_critical(tok):
                uncertain = True
            notes.append(f"{'+'.join(engines)} only: {tok!r} (kept)")
        else:
            # one reader saw something extra; if two or more others agree on the whole piece it is noise
            others_agree = n_readers >= 3 and sum(1 for t in others.values() if joined_key(t) == base_key) >= 1
            if not others_agree:
                uncertain = True
            notes.append(f"{'+'.join(engines)} only: {tok!r} (not added)")

    out: list[str] = []
    for i in range(len(base)):
        out.extend(before[i])
        out.append(chosen_at[i])
    out.extend(before[len(base)])
    final_key = joined_key(out)
    confirmations = sum(1 for t in others.values() if joined_key(t) == final_key)
    note = "; ".join(notes) if notes else None
    if note and len(note) > 600:
        note = note[:600] + f" ... ({len(notes)} differences in all)"
    return Reconciled(
        out, verified=False, uncertain=uncertain, note=note, differing=differing, confirmations=confirmations
    )
