"""Vision-LLM page reader: an additional, independent reading of a page image.

The model is asked to TRANSCRIBE (never summarise, never compute, mark what it cannot read) into
a fixed JSON structure. Its reading has no coordinates, so it is aligned to the OCR-based units by
token sequence; for tables whose rows carry the same number of cells as our grid the comparison
is cell by cell. A VLM reading never overwrites anything by itself - it is one more vote in
`reconcile`.
"""

from __future__ import annotations

import io
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from itertools import pairwise
from typing import Any

from PIL import Image

from .models import Unit
from .reconcile import is_critical, key, tokens

VLM_DPI = 200
PROMPT_VERSION = "v3"

SYSTEM = (
    "You are a meticulous transcription engine. You copy what is printed on a page image exactly, "
    "character for character. You never summarise, paraphrase, correct, complete, translate, "
    "calculate or infer. If something is not legible you say so instead of guessing."
)

PROMPT = """Transcribe everything printed on this page image, in natural reading order.

Return `blocks`, one per layout element, each with a `type`:
- heading, paragraph, list_item, caption, footnote, page_header, page_footer, other: put the exact text in `text`
  (join wrapped lines with a single space; keep punctuation, capitalisation, currency symbols, superscript
  reference marks and numbers exactly as printed). Leave `rows` and `items` empty.
- table: put the table in `rows` - one entry per printed row INCLUDING every header row, top to bottom.
  Each row is the list of its cells left to right. EVERY row must have the same number of cells as the table has
  columns: use "" for an empty cell, and repeat nothing. Copy each cell exactly as printed: keep parentheses,
  minus signs, thousands separators, decimal points, percent signs and dashes ("-" or "–" printed in a cell is a
  value: copy it). A label wrapped over several lines is one cell. Put a title printed directly above the table
  in its own heading/caption block, not in the table. Leave `text` empty.
- figure (charts, diagrams, infographics, org charts): put the figure's own title in `text` (or ""), and every
  piece of text inside it in `items`. For a value printed with its label (a data label, a big number with a
  description under it, a legend entry, an axis tick) use one item with `value` and `label`. Text without a
  value goes in `label` with `value` "". Never estimate values from bar heights or line positions - only copy
  printed text.

Rules:
- Include page headers, page footers and printed page numbers.
- If the page content is rotated, read it in its upright orientation.
- Do not add anything that is not printed. Do not describe pictures. Do not merge or reorder table columns.
- If any text is illegible or cut off, transcribe what is certain, write [illegible] at that spot, and describe
  the spot in `unreadable`. Otherwise leave `unreadable` empty.
- If the page has no text at all, return empty `blocks`."""

SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["blocks", "unreadable"],
    "properties": {
        "blocks": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["type", "text", "rows", "items"],
                "properties": {
                    "type": {
                        "type": "string",
                        "enum": [
                            "heading",
                            "paragraph",
                            "list_item",
                            "caption",
                            "footnote",
                            "page_header",
                            "page_footer",
                            "table",
                            "figure",
                            "other",
                        ],
                    },
                    "text": {"type": "string"},
                    "rows": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["value", "label"],
                            "properties": {"value": {"type": "string"}, "label": {"type": "string"}},
                        },
                    },
                },
            },
        },
        "unreadable": {"type": "array", "items": {"type": "string"}},
    },
}


def page_image_for_vlm(upright: Image.Image, dpi: int) -> bytes:
    factor = min(1.0, VLM_DPI / dpi)
    img = upright
    if factor < 1.0:
        img = upright.resize(
            (round(upright.size[0] * factor), round(upright.size[1] * factor)), Image.Resampling.LANCZOS
        )
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def read_page(llm, upright: Image.Image, dpi: int) -> tuple[dict, dict]:
    """Returns (reading, call info). Raises docintel.llm.LLMError on failure."""
    result = llm.complete(
        system=SYSTEM, prompt=PROMPT, images=[page_image_for_vlm(upright, dpi)], json_schema=SCHEMA, max_tokens=32000
    )
    info = {
        "provider": result.provider,
        "model": result.model,
        "cached": result.cached,
        "duration_ms": result.duration_ms,
        "usage": result.usage,
        "prompt_version": PROMPT_VERSION,
    }
    return result.data, info


# --------------------------------------------------------------------------------------------
# alignment
# --------------------------------------------------------------------------------------------
@dataclass
class _Tok:
    text: str
    key: str
    ref: tuple  # ours: (unit_idx, cell_index | None) ; vlm: (block_idx, row | None, col | None)
    mate: int | None = None  # index of the aligned token on the other side


@dataclass
class VlmAlignment:
    unit_tokens: dict[int, list[str] | None] = field(default_factory=dict)  # non-table units
    cell_tokens: dict[tuple[int, int], list[str] | None] = field(default_factory=dict)  # (unit, cell index)
    table_modes: dict[int, str] = field(default_factory=dict)
    extra: list[dict] = field(default_factory=list)  # VLM-only runs: {"type", "text"}
    figure_readings: list[str] = field(default_factory=list)
    table_rows: dict[int, list[list[str]]] = field(default_factory=dict)  # VLM rows of the table matched to a unit
    table_rowmap: dict[int, dict[int, int]] = field(default_factory=dict)  # our row -> VLM row
    table_cols_identical: dict[int, bool] = field(default_factory=dict)  # VLM columns map 1:1 onto ours
    item_matched: set[int] = field(default_factory=set)  # chart-text units paired with a VLM figure item
    stats: dict = field(default_factory=dict)


def _vlm_stream(reading: dict) -> list[_Tok]:
    out: list[_Tok] = []
    for bi, block in enumerate(reading.get("blocks", [])):
        for t in tokens(block.get("text") or ""):
            out.append(_Tok(t, key(t), (bi, None, None)))
        for ri, row in enumerate(block.get("rows") or []):
            for ci, cell in enumerate(row):
                for t in tokens(cell):
                    out.append(_Tok(t, key(t), (bi, ri, ci)))
        for ii, item in enumerate(block.get("items") or []):
            for part in ("value", "label"):
                for t in tokens(item.get(part) or ""):
                    out.append(_Tok(t, key(t), (bi, -1 - ii, part)))
    return [t for t in out if t.key]


def _our_stream(units: list[Unit]) -> list[_Tok]:
    out: list[_Tok] = []
    for ui, u in enumerate(units):
        if u.table is not None:
            for ci, c in enumerate(u.table.cells):
                for t in tokens(c.text):
                    out.append(_Tok(t, key(t), (ui, ci)))
        elif u.kind != "figure":
            for t in tokens(u.text):
                out.append(_Tok(t, key(t), (ui, None)))
    return [t for t in out if t.key]


def _match_pass(a: list[_Tok], b: list[_Tok], ai: list[int], bi: list[int], min_block: int) -> None:
    """Align the still-unmatched tokens a[ai] / b[bi]; accept equal runs of >= min_block tokens and
    one-for-one replacements sandwiched between accepted runs (those are disagreements)."""
    if not ai or not bi:
        return
    sm = SequenceMatcher(a=[a[i].key for i in ai], b=[b[j].key for j in bi], autojunk=False)
    ops = sm.get_opcodes()
    ok = [tag == "equal" and (i2 - i1) >= min_block for tag, i1, i2, _j1, _j2 in ops]
    for n, (tag, i1, i2, j1, j2) in enumerate(ops):
        if ok[n]:
            for d in range(i2 - i1):
                a[ai[i1 + d]].mate, b[bi[j1 + d]].mate = bi[j1 + d], ai[i1 + d]
        elif tag == "replace" and (i2 - i1) == (j2 - j1) and (i2 - i1) <= 3:
            left, right = n > 0 and ok[n - 1], n + 1 < len(ops) and ok[n + 1]
            if left and right:
                for d in range(i2 - i1):
                    a[ai[i1 + d]].mate, b[bi[j1 + d]].mate = bi[j1 + d], ai[i1 + d]


def _match_figure_items(units: list[Unit], ours: list[_Tok], theirs: list[_Tok]) -> set[int]:
    """Pair chart-text units with the VLM's figure items by content, not by position.

    Text scattered over a chart has no reliable order, and labels repeat ("Trade and other
    receivables" twice with different values), so sequence alignment can pair a label with the
    wrong item's numbers. A unit and an item are paired only when they are each other's unambiguous
    best match; the tokens are then mated in OUR order. Returns the unit indexes paired."""
    unit_toks: dict[int, list[int]] = {}
    for i, t in enumerate(ours):
        if t.ref[1] is None and units[t.ref[0]].kind == "chart_text":
            unit_toks.setdefault(t.ref[0], []).append(i)
    item_toks: dict[tuple, list[int]] = {}
    for j, t in enumerate(theirs):
        if t.ref[1] is not None and t.ref[1] < 0:
            item_toks.setdefault(t.ref[:2], []).append(j)
    scores: list[tuple[float, int, tuple]] = []
    for ui, a in unit_toks.items():
        ca = Counter(ours[i].key for i in a)
        for ref, b in item_toks.items():
            common = sum((ca & Counter(theirs[j].key for j in b)).values())
            if common:
                scores.append((common / max(len(a), len(b)), ui, ref))
    best_u: dict[int, list[float]] = {}
    best_i: dict[tuple, list[float]] = {}
    for s, ui, ref in scores:
        best_u.setdefault(ui, []).append(s)
        best_i.setdefault(ref, []).append(s)
    matched: set[int] = set()
    for s, ui, ref in scores:
        su, si = sorted(best_u[ui], reverse=True), sorted(best_i[ref], reverse=True)
        if s < 0.6 or s < su[0] or s < si[0] or su[1:2] == [s] or si[1:2] == [s]:
            continue
        a, b = unit_toks[ui], list(item_toks[ref])
        left: list[int] = []
        for i in a:
            j = next((j for j in b if theirs[j].key == ours[i].key), None)
            if j is None:
                left.append(i)
            else:
                b.remove(j)
                ours[i].mate, theirs[j].mate = j, i
        if len(left) == len(b):
            for i, j in zip(left, b, strict=True):
                ours[i].mate, theirs[j].mate = j, i
        matched.add(ui)
    return matched


def align(units: list[Unit], reading: dict) -> VlmAlignment:
    ours, theirs = _our_stream(units), _vlm_stream(reading)
    item_matched = _match_figure_items(units, ours, theirs)
    for min_block in (3, 2, 2, 1):
        ai = [i for i, t in enumerate(ours) if t.mate is None]
        bi = [j for j, t in enumerate(theirs) if t.mate is None]
        _match_pass(ours, theirs, ai, bi, min_block)
    # last pass: leftover tokens that are nearly the same string (a one-character misreading of a
    # scattered chart label, say) are paired so the difference is reported as a disagreement
    free_b = [j for j, t in enumerate(theirs) if t.mate is None and len(t.key) >= 3]
    for i, t in enumerate(ours):
        if t.mate is not None or len(t.key) < 3:
            continue
        scored = sorted(
            ((SequenceMatcher(None, t.key, theirs[j].key).ratio(), j) for j in free_b
             if theirs[j].mate is None and abs(len(theirs[j].key) - len(t.key)) <= 1),
            reverse=True,
        )  # fmt: skip
        if scored and scored[0][0] >= 0.8 and (len(scored) == 1 or scored[1][0] < scored[0][0]):
            j = scored[0][1]
            t.mate, theirs[j].mate = j, i
    res = VlmAlignment(item_matched=item_matched)
    blocks = reading.get("blocks", [])

    by_unit: dict[int, list[_Tok]] = {}
    for t in ours:
        by_unit.setdefault(t.ref[0], []).append(t)
    consumed: set[int] = set()  # vlm token indexes accounted for by a cell-wise table comparison

    for ui, u in enumerate(units):
        toks = by_unit.get(ui, [])
        if u.table is None:
            if u.kind == "figure":
                continue
            if not toks:
                res.unit_tokens[ui] = None
                continue
            mated = [theirs[t.mate].text for t in toks if t.mate is not None]
            res.unit_tokens[ui] = mated if len(mated) >= 0.5 * len(toks) else None
            continue
        # ---- table: find the VLM table block and row mapping
        table = u.table
        votes: dict[int, int] = {}
        for t in toks:
            if t.mate is not None and theirs[t.mate].ref[1] is not None and theirs[t.mate].ref[1] >= 0:
                votes[theirs[t.mate].ref[0]] = votes.get(theirs[t.mate].ref[0], 0) + 1
        cell_index = {(c.row, c.col): i for i, c in enumerate(table.cells)}
        if not votes:
            for i in range(len(table.cells)):
                res.cell_tokens[(ui, i)] = None
            res.table_modes[ui] = "not_found"
            continue
        vb = max(votes, key=votes.get)  # type: ignore[arg-type]
        vrows = blocks[vb].get("rows") or []
        res.table_rows[ui] = vrows
        row_votes: dict[int, dict[int, int]] = {}
        for t in toks:
            if t.mate is None:
                continue
            ref = theirs[t.mate].ref
            if ref[0] == vb and ref[1] is not None and ref[1] >= 0:
                row = table.cells[t.ref[1]].row
                row_votes.setdefault(row, {})
                row_votes[row][ref[1]] = row_votes[row].get(ref[1], 0) + 1
        row_map = {r: max(v, key=v.get) for r, v in row_votes.items()}  # type: ignore[arg-type]
        # a VLM row may serve one of our rows only (keep the strongest claim)
        claimed: dict[int, int] = {}
        for r, vr in sorted(row_map.items(), key=lambda kv: -row_votes[kv[0]][kv[1]]):
            if vr in claimed.values():
                continue
            claimed[r] = vr
        grid = table.grid()
        cellwise_rows = 0
        vtok_at: dict[tuple[int, int, int], list[int]] = {}
        for j, t in enumerate(theirs):
            if t.ref[0] == vb and t.ref[1] is not None and t.ref[1] >= 0:
                vtok_at.setdefault(t.ref, []).append(j)
        # column correspondence (the VLM may split or merge columns differently from our grid):
        # every aligned token pair votes "VLM column c' is our column c"
        col_votes: dict[int, dict[int, int]] = {}
        for t in toks:
            if t.mate is None:
                continue
            ref = theirs[t.mate].ref
            cell = table.cells[t.ref[1]]
            in_block = ref[0] == vb and ref[1] is not None and ref[1] >= 0
            if in_block and claimed.get(cell.row) == ref[1] and cell.col_span == 1:
                col_votes.setdefault(ref[2], {})
                col_votes[ref[2]][cell.col] = col_votes[ref[2]].get(cell.col, 0) + 1
        n_vcols = max((len(r) for r in vrows), default=0)
        col_map: dict[int, int] = {vc: max(v, key=v.get) for vc, v in col_votes.items()}  # type: ignore[arg-type]
        known = sorted(col_map)
        for lo, hi in pairwise(known):  # fill gaps that can only be read one way
            if hi - lo > 1 and col_map[hi] - col_map[lo] == hi - lo:
                for vc in range(lo + 1, hi):
                    col_map[vc] = col_map[lo] + (vc - lo)
        if known and known[-1] < n_vcols - 1 and (n_vcols - 1 - known[-1]) == (table.n_cols - 1 - col_map[known[-1]]):
            for vc in range(known[-1] + 1, n_vcols):
                col_map[vc] = col_map[known[-1]] + (vc - known[-1])
        if known and known[0] > 0 and known[0] == col_map[known[0]]:
            for vc in range(known[0]):
                col_map[vc] = vc
        ordered_cols = [col_map[vc] for vc in sorted(col_map)]
        monotonic = all(x <= y for x, y in pairwise(ordered_cols))
        res.table_rowmap[ui] = dict(claimed)
        res.table_cols_identical[ui] = n_vcols == table.n_cols and all(col_map.get(k) == k for k in range(n_vcols))
        vcols_of: dict[int, list[int]] = {}
        for vc in sorted(col_map):
            vcols_of.setdefault(col_map[vc], []).append(vc)

        def vlm_cell(vr: int, col: int, vcols_of=vcols_of, vrows=vrows) -> list[str]:
            out: list[str] = []
            for vc in vcols_of.get(col, []):
                if vc < len(vrows[vr]):
                    out.extend(tokens(vrows[vr][vc]))
            return out

        for r in range(table.n_rows):
            vr = claimed.get(r)
            row_cells = [c for c in grid[r] if c is not None and c.row == r]
            spans = any(c.col_span > 1 or c.row_span > 1 for c in grid[r] if c is not None)
            if vr is not None and monotonic and col_map and not spans:
                same = sum(
                    1 for c in row_cells
                    if c.text.strip() and "".join(key(x) for x in tokens(c.text)) == "".join(key(x) for x in vlm_cell(vr, c.col))
                )  # fmt: skip
                filled = sum(1 for c in row_cells if c.text.strip())
                unmapped = [vc for vc in range(len(vrows[vr])) if vc not in col_map and vrows[vr][vc].strip()]
                if filled and same >= 0.5 * filled and not unmapped:
                    for c in row_cells:
                        res.cell_tokens[(ui, cell_index[(c.row, c.col)])] = vlm_cell(vr, c.col)
                        for vc in vcols_of.get(c.col, []):
                            consumed.update(vtok_at.get((vb, vr, vc), []))
                    cellwise_rows += 1
                    continue
            for c in row_cells:  # token mode for this row
                ci = cell_index[(c.row, c.col)]
                mine = [t for t in toks if t.ref[1] == ci]
                mated = [theirs[t.mate].text for t in mine if t.mate is not None]
                res.cell_tokens[(ui, ci)] = mated if mine and len(mated) == len(mine) else None
        res.table_modes[ui] = (
            f"cellwise {cellwise_rows}/{table.n_rows} rows (vlm block {vb}, {n_vcols} vlm cols -> {table.n_cols})"
        )

    # ---- VLM-only text (not aligned to anything of ours)
    our_free = {}
    for t in ours:
        if t.mate is None:
            our_free[t.key] = our_free.get(t.key, 0) + 1
    our_free_joined = "".join(t.key for t in ours if t.mate is None)
    runs: dict[tuple, list[_Tok]] = {}
    for j, t in enumerate(theirs):
        if t.mate is None and j not in consumed:
            runs.setdefault((t.ref[0], t.ref[1]), []).append(t)
    our_keys = {t.key for t in ours}
    not_promoted = 0
    for (bi_, sub), run in runs.items():
        if sub is not None and sub < 0:
            # A figure item. The model tends to describe charts (one item per data point with the
            # series name repeated, "X axis" ...), so leftover item text becomes a unit only when
            # it is clearly text we do not have: a value we read nowhere on the page, or a number
            # inside a label that we read nowhere. Everything else stays in the figure's `vlm`
            # reading (and the figure is flagged), visible but not presented as printed text.
            new = [t for t in run if t.key not in our_keys]
            has_value = any(t.ref[2] == "value" for t in run)
            if has_value:
                promote = any(t.ref[2] == "value" for t in new)
            else:  # a label without a value: only a number we read nowhere on the page is taken
                unseen = len(new)
                new = [t for t in new if is_critical(t.text)]
                promote = bool(new)
                if promote and unseen > len(new):
                    not_promoted += 1
            if promote and any(any(ch.isalnum() for ch in t.text) for t in new):
                res.extra.append({"type": "figure", "text": " ".join(t.text for t in new)})
            elif new:
                not_promoted += 1
            continue
        fresh = []
        for t in run:
            if our_free.get(t.key, 0) > 0:  # we have this token too, merely unaligned: not new content
                our_free[t.key] -= 1
            else:
                fresh.append(t)
        if fresh and "".join(t.key for t in fresh) in our_free_joined:
            continue  # the same characters, merely split into words differently
        if any(any(ch.isalnum() for ch in t.text) for t in fresh):
            res.extra.append({"type": blocks[bi_].get("type", "other"), "text": " ".join(t.text for t in fresh)})
    for block in blocks:
        if block.get("type") == "figure":
            lines = [block.get("text") or ""] if block.get("text") else []
            for it in block.get("items") or []:
                v, lab = (it.get("value") or "").strip(), (it.get("label") or "").strip()
                lines.append(f"{v} - {lab}" if v and lab else (v or lab))
            res.figure_readings.append("\n".join(lines))
    n_ours = len(ours)
    res.stats = {
        "our_tokens": n_ours,
        "vlm_tokens": len(theirs),
        "aligned": sum(1 for t in ours if t.mate is not None),
        "vlm_only_runs": len(res.extra),
        "figure_items_not_promoted": not_promoted,
        "unreadable": reading.get("unreadable") or [],
    }
    return res
