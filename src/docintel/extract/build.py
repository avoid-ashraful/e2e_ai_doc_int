"""Turn layout regions + word boxes into units and table grids.

Docling decides WHERE things are and WHAT they are (labels, reading order, table structure); the
text of every unit and cell is rebuilt here from the word boxes, so each primary word ends up in
exactly one unit or cell - or is reported."""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import pairwise

from . import geometry as geo
from .docling_engine import LayoutItem
from .models import BBox, Cell, Table, Unit, Word

KIND_OF = {
    "title": "heading",
    "section_header": "heading",
    "text": "paragraph",
    "paragraph": "paragraph",
    "list_item": "list_item",
    "caption": "caption",
    "footnote": "footnote",
    "page_header": "page_header",
    "page_footer": "page_footer",
    "picture": "figure",
    "chart": "figure",
    "table": "table",
    "document_index": "table",
}


def visual_rows(words: list[Word]) -> list[list[Word]]:
    """Group words into visual rows (top to bottom), each sorted left to right (upright boxes)."""
    if not words:
        return []
    ws = sorted(words, key=lambda w: (w.ubox[1] + w.ubox[3]) / 2)
    rows: list[list[Word]] = []
    for w in ws:
        cy = (w.ubox[1] + w.ubox[3]) / 2
        h = w.ubox[3] - w.ubox[1]
        if rows:
            last = rows[-1]
            ly = statistics.fmean((x.ubox[1] + x.ubox[3]) / 2 for x in last)
            lh = statistics.fmean(x.ubox[3] - x.ubox[1] for x in last)
            if abs(cy - ly) <= 0.5 * max(min(h, lh), 1.0):
                last.append(w)
                continue
        rows.append([w])
    for r in rows:
        r.sort(key=lambda w: w.ubox[0])
    return rows


def text_of(words: list[Word], sep: str = " ") -> str:
    return sep.join(" ".join(w.text for w in row) for row in visual_rows(words))


def ordered(words: list[Word]) -> list[Word]:
    return [w for row in visual_rows(words) for w in row]


def displayed_box(words: list[Word]) -> BBox | None:
    return geo.union([w.bbox for w in words])


@dataclass
class _Block:
    words: list[Word]

    @property
    def box(self) -> BBox:
        return geo.union([w.ubox for w in self.words])  # type: ignore[return-value]


def text_blocks(words: list[Word]) -> list[_Block]:
    """Cluster loose words (inside a figure, or outside every region) into blocks: words on one
    row that sit close together form a line; lines stacked closely with horizontal overlap form a
    block. This keeps each infographic value together with the label printed under it."""
    lines: list[_Block] = []
    for row in visual_rows(words):
        cur: list[Word] = []
        for w in row:
            if cur:
                h = max(cur[-1].ubox[3] - cur[-1].ubox[1], w.ubox[3] - w.ubox[1])
                if w.ubox[0] - cur[-1].ubox[2] > 1.2 * h:
                    lines.append(_Block(cur))
                    cur = []
            cur.append(w)
        if cur:
            lines.append(_Block(cur))
    blocks: list[_Block] = []
    for ln in sorted(lines, key=lambda b: (b.box[1], b.box[0])):
        lb = ln.box
        lh = lb[3] - lb[1]
        target = None
        for b in blocks:
            bb = b.box
            last_h = max(w.ubox[3] - w.ubox[1] for w in visual_rows(b.words)[-1])
            gap = lb[1] - bb[3]
            overlap = min(lb[2], bb[2]) - max(lb[0], bb[0])
            narrow = min(lb[2] - lb[0], bb[2] - bb[0])
            if -0.5 * lh <= gap <= 1.4 * max(lh, last_h) and narrow > 0 and overlap >= 0.5 * narrow:
                target = b
                break
        if target is None:
            blocks.append(_Block(list(ln.words)))
        else:
            target.words.extend(ln.words)
    return blocks


def _block_text(block: _Block) -> tuple[str, dict]:
    """Text of a figure text block. When the first line is set clearly larger than the rest it is
    a value with its label: the two are kept on separate lines and exposed as a pair."""
    rows = visual_rows(block.words)
    if len(rows) >= 2:
        h0 = statistics.fmean(w.ubox[3] - w.ubox[1] for w in rows[0])
        rest = statistics.fmean(w.ubox[3] - w.ubox[1] for r in rows[1:] for w in r)
        if h0 >= 1.3 * rest:
            value = " ".join(w.text for w in rows[0])
            label = " ".join(w.text for r in rows[1:] for w in r)
            return f"{value}\n{label}", {"pair": {"value": value, "label": label}}
    return " ".join(w.text for r in rows for w in r), {}


# --------------------------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------------------------
class TableGeometry:
    """Row / column bands of a structure-model grid, used to place words that no cell box holds."""

    def __init__(self, item: LayoutItem):
        self.item = item
        self.rows: dict[int, list[float]] = {}
        self.cols: dict[int, list[float]] = {}
        for c in item.cells:
            if c.bbox is None:
                continue
            if c.row_span == 1:
                r = self.rows.setdefault(c.row, [c.bbox[1], c.bbox[3]])
                r[0], r[1] = min(r[0], c.bbox[1]), max(r[1], c.bbox[3])
            if c.col_span == 1:
                k = self.cols.setdefault(c.col, [c.bbox[0], c.bbox[2]])
                k[0], k[1] = min(k[0], c.bbox[0]), max(k[1], c.bbox[2])

    @staticmethod
    def _nearest(bands: dict[int, list[float]], v: float) -> int | None:
        best, dist = None, float("inf")
        for i, (lo, hi) in bands.items():
            d = 0.0 if lo <= v <= hi else min(abs(v - lo), abs(v - hi))
            if d < dist:
                best, dist = i, d
        return best

    def locate(self, box: BBox) -> tuple[int, int] | None:
        """(row, col) of the grid position holding the centre of `box` (upright points)."""
        cx, cy = geo.center(box)
        for c in self.item.cells:
            if c.bbox is not None and geo.contains_point(c.bbox, cx, cy, 0.5):
                return c.row, c.col
        r, k = self._nearest(self.rows, cy), self._nearest(self.cols, cx)
        if r is None or k is None:
            return None
        return r, k


def _columns_consistent(item: LayoutItem) -> bool:
    """Within every row the structure model's column order must follow the cells' positions."""
    rows: dict[int, list] = {}
    for c in item.cells:
        if c.bbox is not None and c.col_span == 1:
            rows.setdefault(c.row, []).append(c)
    for cells in rows.values():
        cells.sort(key=lambda c: c.col)
        xs = [(c.bbox[0] + c.bbox[2]) / 2 for c in cells]
        if any(b <= a for a, b in pairwise(xs)) or len({c.col for c in cells}) != len(cells):
            return False
    return True


def check_columns(item: LayoutItem) -> str | None:
    """Verify the structure model's column indexes against geometry; when they contradict it,
    re-derive the columns from the cells' horizontal extents. Returns None (consistent),
    'repaired' (indexes rebuilt from geometry) or 'inconsistent' (could not be rebuilt)."""
    if _columns_consistent(item):
        return None
    single = sorted((c for c in item.cells if c.bbox is not None and c.col_span == 1), key=lambda c: c.bbox[0])
    bands: list[list[float]] = []
    member: dict[int, int] = {}
    for c in single:
        lo, hi = c.bbox[0], c.bbox[2]
        if bands:
            blo, bhi = bands[-1]
            overlap = min(hi, bhi) - max(lo, blo)
            if overlap > 0.5 * min(hi - lo, bhi - blo):
                bands[-1] = [min(lo, blo), max(hi, bhi)]
                member[id(c)] = len(bands) - 1
                continue
        bands.append([lo, hi])
        member[id(c)] = len(bands) - 1
    if len(bands) != item.n_cols:
        return "inconsistent"
    taken: set[tuple[int, int]] = set()
    plan: list[tuple[object, int]] = []
    for c in item.cells:
        if c.bbox is None:
            return "inconsistent"
        if id(c) in member:
            col = member[id(c)]
        else:  # spanning cell: starts at the band nearest to its left edge
            col = min(range(len(bands)), key=lambda k: abs(bands[k][0] - c.bbox[0]))
            if col + c.col_span > item.n_cols:
                return "inconsistent"
        for r in range(c.row, c.row + c.row_span):
            for k in range(col, col + c.col_span):
                if (r, k) in taken:
                    return "inconsistent"
                taken.add((r, k))
        plan.append((c, col))
    for c, col in plan:
        c.col = col  # type: ignore[attr-defined]
    return "repaired" if _columns_consistent(item) else "inconsistent"


def build_table(item: LayoutItem, words: list[Word]) -> tuple[Table, TableGeometry, list[Word]]:
    """Grid from the structure model, text from the word boxes. Returns the words it could not place."""
    column_check = check_columns(item)
    geom = TableGeometry(item)
    origin: dict[tuple[int, int], Cell] = {}
    cover: dict[tuple[int, int], Cell] = {}
    for lc in item.cells:
        cell = Cell(
            row=lc.row, col=lc.col, text="", row_span=lc.row_span, col_span=lc.col_span,
            is_col_header=lc.is_col_header, is_row_header=lc.is_row_header,
        )  # fmt: skip
        cell.readings["_layout_text"] = lc.text
        origin[(lc.row, lc.col)] = cell
        for r in range(lc.row, lc.row + lc.row_span):
            for k in range(lc.col, lc.col + lc.col_span):
                cover.setdefault((r, k), cell)
    for r in range(item.n_rows):
        for k in range(item.n_cols):
            if (r, k) not in cover:
                cell = Cell(row=r, col=k, text="")
                origin[(r, k)] = cover[(r, k)] = cell
    placed: dict[int, list[Word]] = {}
    lost: list[Word] = []
    for w in words:
        pos = geom.locate(w.ubox)
        if pos is None or pos not in cover:
            lost.append(w)
            continue
        placed.setdefault(id(cover[pos]), []).append(w)
    cells = sorted(origin.values(), key=lambda c: (c.row, c.col))
    for c in cells:
        ws = ordered(placed.get(id(c), []))
        c.text = " ".join(w.text for w in ws)
        c.word_idx = [w.idx for w in ws]
        c.bbox = displayed_box(ws)
        c.readings.pop("_layout_text", None)
    table = Table(n_rows=item.n_rows, n_cols=item.n_cols, cells=cells)
    if column_check:
        table.meta["column_check"] = column_check
    degenerate = item.n_rows * item.n_cols <= 1 and len(words) > 3
    if words and (degenerate or len(lost) > 0.15 * len(words)):
        # the structure model failed on this table: no word may be lost, so the grid is rebuilt
        # from the word positions alone and marked as such
        fallback = grid_from_words(item, words)
        if fallback is not None:
            table, geom = fallback
            table.meta["structure"] = "rebuilt_from_word_positions"
            table.meta["structure_model_grid"] = f"{item.n_rows}x{item.n_cols}, {len(lost)} of {len(words)} words unplaced"
            lost = []
    return table, geom, lost


def grid_from_words(item: LayoutItem, words: list[Word]) -> tuple[Table, TableGeometry] | None:
    """A table grid from geometry only: visual rows, and columns separated by vertical whitespace
    that (nearly) every row leaves free. Every word lands in exactly one cell. Spanning cells are
    not recognised (their words fall into the columns they sit over)."""
    rows = visual_rows(words)
    if not rows:
        return None
    h = statistics.median(w.ubox[3] - w.ubox[1] for w in words)
    segments: list[list[tuple[float, float, list[Word]]]] = []  # per row: runs of words set close together
    for row in rows:
        segs: list[tuple[float, float, list[Word]]] = []
        for w in row:
            if segs and w.ubox[0] - segs[-1][1] <= 0.8 * h:
                segs[-1] = (segs[-1][0], max(segs[-1][1], w.ubox[2]), [*segs[-1][2], w])
            else:
                segs.append((w.ubox[0], w.ubox[2], [w]))
        segments.append(segs)
    xs = sorted({x for segs in segments for lo, hi, _ in segs for x in (lo, hi)})
    allowed = int(0.12 * len(rows))  # a few rows (titles, spanning headers) may cross a separator
    seps: list[tuple[float, float]] = []
    for a, b in pairwise(xs):
        mid = (a + b) / 2
        covering = sum(1 for segs in segments if any(lo <= mid <= hi for lo, hi, _ in segs))
        if covering <= allowed:
            if seps and abs(seps[-1][1] - a) < 1e-6:
                seps[-1] = (seps[-1][0], b)
            else:
                seps.append((a, b))
    cuts = [(lo + hi) / 2 for lo, hi in seps if hi - lo >= 0.5 * h]
    n_cols = len(cuts) + 1

    def col_of(x: float) -> int:
        return sum(1 for c in cuts if x > c)

    cell_words: dict[tuple[int, int], list[Word]] = {}
    for ri, segs in enumerate(segments):
        for lo, hi, ws in segs:
            if col_of(lo) == col_of(hi):
                cell_words.setdefault((ri, col_of((lo + hi) / 2)), []).extend(ws)
            else:  # the run crosses a separator: place word by word
                for w in ws:
                    cell_words.setdefault((ri, col_of((w.ubox[0] + w.ubox[2]) / 2)), []).append(w)
    from .docling_engine import LayoutCell
    from .docling_engine import LayoutItem as _Item

    synth = _Item(label=item.label, bbox=item.bbox, text="", n_rows=len(rows), n_cols=n_cols)
    cells: list[Cell] = []
    for ri in range(len(rows)):
        for ci in range(n_cols):
            ws = ordered(cell_words.get((ri, ci), []))
            cell = Cell(row=ri, col=ci, text=" ".join(w.text for w in ws), word_idx=[w.idx for w in ws])
            cell.bbox = displayed_box(ws)
            cells.append(cell)
            if ws:
                synth.cells.append(LayoutCell(ri, ci, 1, 1, False, False, geo.union([w.ubox for w in ws]), cell.text))
    return Table(n_rows=len(rows), n_cols=n_cols, cells=cells), TableGeometry(synth)


# --------------------------------------------------------------------------------------------
# page
# --------------------------------------------------------------------------------------------
@dataclass
class BuiltPage:
    units: list[Unit]
    geoms: dict[int, TableGeometry]  # unit index -> table geometry
    uboxes: dict[int, BBox]  # unit index -> region box in upright points
    unassigned: list[Word]


def build_units(items: list[LayoutItem], words: list[Word], *, to_displayed) -> BuiltPage:
    """`to_displayed(upright_box) -> displayed_box` converts region boxes for storage."""
    tables = [i for i, it in enumerate(items) if it.label in ("table", "document_index") and it.bbox]
    pictures = [i for i, it in enumerate(items) if it.label in ("picture", "chart") and it.bbox]

    def in_picture(i: int) -> bool:
        # text that sits inside a figure belongs to the figure (whatever the layout model called it),
        # so that values stay grouped with their labels; captions and page furniture keep their role
        it = items[i]
        if it.caption_of is not None or it.label in ("caption", "footnote", "page_header", "page_footer"):
            return False
        return it.parent is not None or any(geo.coverage(it.bbox, items[p].bbox) >= 0.8 for p in pictures)  # type: ignore[arg-type]

    texts = [
        i for i, it in enumerate(items) if it.bbox and i not in tables and i not in pictures and not in_picture(i)
    ]

    assigned: dict[int, list[Word]] = {}
    loose: list[Word] = []
    for w in words:
        cx, cy = geo.center(w.ubox)
        home = None
        cands = [i for i in tables if geo.contains_point(items[i].bbox, cx, cy, 1.5)]  # type: ignore[arg-type]
        if not cands:
            cands = [i for i in texts if geo.contains_point(items[i].bbox, cx, cy, 1.0)]  # type: ignore[arg-type]
        if not cands:
            cands = [i for i in pictures if geo.contains_point(items[i].bbox, cx, cy, 1.0)]  # type: ignore[arg-type]
        if cands:
            home = min(cands, key=lambda i: geo.area(items[i].bbox))  # type: ignore[arg-type]
        if home is None:
            loose.append(w)
        else:
            assigned.setdefault(home, []).append(w)

    # entries are (unit, upright box, table geometry); parents are held as objects until the end
    entries: list[tuple[Unit, BBox | None, TableGeometry | None]] = []
    unit_of_item: dict[int, Unit] = {}
    unassigned: list[Word] = []

    def block_units(ws: list[Word], kind: str, parent: Unit | None) -> list[tuple[Unit, BBox | None, None]]:
        out = []
        for block in text_blocks(ws):
            text, meta = _block_text(block) if kind == "chart_text" else (" ".join(w.text for w in ordered(block.words)), {})
            bw = ordered(block.words)
            k = kind
            if kind == "other" and (len(bw) >= 5 or len(visual_rows(bw)) >= 2):
                k = "paragraph"  # running text the layout model did not box
            u = Unit(kind=k, text=text, bbox=displayed_box(bw), word_idx=[w.idx for w in bw], meta=meta)
            u.meta["_parent"] = parent
            out.append((u, block.box, None))
        return out

    for i, it in enumerate(items):
        ws = assigned.get(i, [])
        if i in tables:
            table, geom, lost = build_table(it, ws)
            unassigned.extend(lost)
            table.bbox = to_displayed(it.bbox)
            u = Unit(kind="table", text="", bbox=table.bbox, table=table,
                     word_idx=[x for c in table.cells for x in c.word_idx])  # fmt: skip
            entries.append((u, it.bbox, geom))
            unit_of_item[i] = u
        elif i in pictures:
            u = Unit(kind="figure", text="", bbox=to_displayed(it.bbox))
            entries.append((u, it.bbox, None))
            unit_of_item[i] = u
            entries.extend(block_units(ws, "chart_text", u))
        elif i in texts:
            if not ws:
                continue  # a region without any readable word
            ow = ordered(ws)
            kind = KIND_OF.get(it.label, "other")
            u = Unit(kind=kind, text=" ".join(w.text for w in ow), bbox=displayed_box(ow), word_idx=[w.idx for w in ow])
            if kind == "heading":
                u.heading_level = 1 if it.label == "title" else None
                u.meta["font_pt"] = round(statistics.median(w.ubox[3] - w.ubox[1] for w in ow), 2)
            u.meta["layout_label"] = it.label
            u.meta["_caption_of_item"] = it.caption_of
            entries.append((u, geo.union([w.ubox for w in ow]), None))
            unit_of_item[i] = u
    for u, _b, _g in entries:
        target = u.meta.pop("_caption_of_item", None)
        if target is not None and target in unit_of_item:
            u.meta["_parent"] = unit_of_item[target]

    # words outside every region: place each block where it reads (same column, just above the
    # next region below it; else just after the region above it; else at the end)
    def same_column(a: BBox, b: BBox) -> bool:
        overlap = min(a[2], b[2]) - max(a[0], b[0])
        return overlap >= 0.5 * min(a[2] - a[0], b[2] - b[0]) > 0

    for entry in sorted(block_units(loose, "other", None), key=lambda e: (e[1][1], e[1][0])):  # type: ignore[index]
        box = entry[1]
        top = [
            (n, e) for n, e in enumerate(entries)
            if e[1] is not None and e[0].meta.get("_parent") is None and e[0].kind not in ("page_header", "page_footer")
            and same_column(box, e[1])  # type: ignore[arg-type]
        ]  # fmt: skip
        below = [(n, e) for n, e in top if e[1][1] >= box[3] - 2.0]  # type: ignore[index]
        above = [(n, e) for n, e in top if e[1][3] <= box[1] + 2.0]  # type: ignore[index]
        if below:
            pos = min(below, key=lambda ne: ne[1][1][1])[0]  # type: ignore[index]
        elif above:
            pos = max(above, key=lambda ne: ne[1][1][3])[0] + 1  # type: ignore[index]
            while pos < len(entries) and entries[pos][0].meta.get("_parent") is not None:
                pos += 1  # stay behind the children of the unit above
        else:
            pos = len(entries)
        entries.insert(pos, entry)

    units = [e[0] for e in entries]
    index_of = {id(u): n for n, u in enumerate(units)}
    for u in units:
        parent = u.meta.pop("_parent", None)
        u.parent = index_of.get(id(parent)) if parent is not None else None
    uboxes = {n: e[1] for n, e in enumerate(entries) if e[1] is not None}
    geoms = {n: e[2] for n, e in enumerate(entries) if e[2] is not None}
    return BuiltPage(units, geoms, uboxes, unassigned)


def merge_same_line(page: BuiltPage) -> None:
    """Join consecutive one-line 'paragraph'/'other' fragments that sit on the same visual line
    (the layout model sometimes emits one region per word for sparse text)."""
    units = page.units
    i = 0
    while i + 1 < len(units):
        a, b = units[i], units[i + 1]
        ba, bb = page.uboxes.get(i), page.uboxes.get(i + 1)
        if (
            a.kind == b.kind and a.kind in ("paragraph", "other") and a.parent == b.parent
            and ba is not None and bb is not None and a.table is None and "pair" not in a.meta and "pair" not in b.meta
        ):  # fmt: skip
            ha, hb = ba[3] - ba[1], bb[3] - bb[1]
            same_row = abs((ba[1] + ba[3]) / 2 - (bb[1] + bb[3]) / 2) <= 0.4 * min(ha, hb)
            gap = bb[0] - ba[2]
            if same_row and max(ha, hb) <= 1.6 * min(ha, hb) and 0 <= gap <= 1.5 * max(ha, hb):
                a.text = f"{a.text} {b.text}"
                a.word_idx += b.word_idx
                a.bbox = geo.union([x for x in (a.bbox, b.bbox) if x])
                page.uboxes[i] = geo.union([ba, bb])  # type: ignore[assignment]
                del units[i + 1]
                # shift index-keyed maps and parent links above the removed position
                page.uboxes = {(k if k <= i else k - 1): v for k, v in page.uboxes.items() if k != i + 1}
                page.geoms = {(k if k <= i else k - 1): v for k, v in page.geoms.items()}
                for u in units:
                    if u.parent is not None and u.parent > i:
                        u.parent -= 1
                continue
        i += 1


# --------------------------------------------------------------------------------------------
# column headers: arrangement cross-check against the vision LLM
# --------------------------------------------------------------------------------------------
def _hkey(text: str) -> str:
    from .reconcile import joined_key, tokens

    return joined_key(tokens(text))


def _loose(text: str) -> str:
    return "".join(ch for ch in _hkey(text).casefold() if ch.isalnum())


def vlm_column_paths(vlm_header: list[list[str]]) -> list[str]:
    """Column header paths of the vision LLM's header rows; in every row but the last a label
    extends over the empty cells that follow it (how a spanning group label is transcribed)."""
    n = len(vlm_header[0])
    paths: list[list[str]] = [[] for _ in range(n)]
    for r, row in enumerate(vlm_header):
        last = ""
        for c in range(n):
            text = row[c].strip()
            if text:
                last = text
            elif r < len(vlm_header) - 1:
                text = last
            if text:
                paths[c].append(text)
    return [" | ".join(p) for p in paths]


def header_agrees(table: Table, header_rows: int, vlm_header: list[list[str]]) -> bool:
    """Is every column's header path the same in our grid and in the vision LLM's header rows?
    Only the ARRANGEMENT is judged: small differences in the text itself (a footnote marker one
    reader missed) are the business of the cell-by-cell reconciliation, not of this check."""
    from .tables import column_labels

    if len(vlm_header) != header_rows or any(len(r) != table.n_cols for r in vlm_header):
        return False
    keep = table.header_rows
    table.header_rows = header_rows
    try:
        ours = column_labels(table)
    finally:
        table.header_rows = keep
    for mine, theirs in zip(ours, vlm_column_paths(vlm_header), strict=True):
        a, b = _loose(mine), _loose(theirs)
        if a != b and SequenceMatcher(None, a, b).ratio() < 0.9:
            return False
    return True


def rearrange_header(
    table: Table, header_rows: int, vlm_header: list[list[str]], by_idx: dict[int, Word], primary: str
) -> bool:
    """Re-assign the header WORDS (as read by OCR) to header cells following the vision LLM's
    arrangement of the header.

    Used when the structure model's header disagrees with the vision LLM's although the column
    count is the same - typically a group label ("Outturn") printed above several sub-headers that
    the structure model merged into one of them. Nothing is taken from the LLM except which cell
    a word belongs to: every LLM header cell must be spelled out by consecutive OCR words lying
    over its columns, and every OCR header word must be used exactly once; otherwise nothing is
    changed and False is returned. A group label followed by empty cells in an upper header row
    spans those cells."""
    if not vlm_header or len(vlm_header) != header_rows or any(len(r) != table.n_cols for r in vlm_header):
        return False
    bands: dict[int, tuple[float, float]] = {}
    for c in table.cells:
        if c.row >= header_rows and c.col_span == 1:
            for w in (by_idx[i] for i in c.word_idx if i in by_idx):
                lo, hi = bands.get(c.col, (w.ubox[0], w.ubox[2]))
                bands[c.col] = (min(lo, w.ubox[0]), max(hi, w.ubox[2]))
    if len(bands) < table.n_cols:
        return False
    old = [c for c in table.cells if c.row < header_rows]
    words = [by_idx[i] for c in old for i in c.word_idx if i in by_idx]
    if not words or sum(len(c.word_idx) for c in old) != len(words):
        return False

    def home(w: Word) -> int:
        x = (w.ubox[0] + w.ubox[2]) / 2
        return min(bands, key=lambda k: 0.0 if bands[k][0] <= x <= bands[k][1] else min(abs(x - bands[k][0]), abs(x - bands[k][1])))

    homes = {w.idx: home(w) for w in words}
    used: set[int] = set()
    new_cells: list[Cell] = []
    covered: set[tuple[int, int]] = set()
    for r, row in enumerate(vlm_header):
        c = 0
        while c < table.n_cols:
            if (r, c) in covered:
                c += 1
                continue
            text = row[c].strip()
            span = 1
            if text and r < header_rows - 1:  # a group label spans the empty cells that follow it
                while c + span < table.n_cols and not row[c + span].strip() and (r, c + span) not in covered:
                    span += 1
            cell = Cell(row=r, col=c, text="", col_span=span, is_col_header=True)
            if text:
                target = _hkey(text)
                cands = ordered([w for w in words if w.idx not in used and c <= homes[w.idx] < c + span])
                keys = [_hkey(w.text) for w in cands]
                found = None
                for i in range(len(cands)):
                    acc = ""
                    for j in range(i, len(cands)):
                        acc += keys[j]
                        if acc == target or (target.startswith(acc) and target[len(acc) :].isdigit() and len(target) - len(acc) <= 3
                                             and (j + 1 == len(cands) or not target.startswith(acc + keys[j + 1]))):  # fmt: skip
                            found = cands[i : j + 1]
                            break
                        if not target.startswith(acc):
                            break
                    if found:
                        break
                if not found:
                    return False
                used.update(w.idx for w in found)
                cell.text = " ".join(w.text for w in found)
                cell.word_idx = [w.idx for w in found]
                cell.bbox = displayed_box(found)
                cell.readings = {primary: cell.text, "vlm": text, "_header_arrangement": "vlm"}
            for k in range(c, c + span):
                covered.add((r, k))
            new_cells.append(cell)
            c += span
    if len(used) != len(words):
        return False
    table.cells = sorted([*new_cells, *[c for c in table.cells if c.row >= header_rows]], key=lambda c: (c.row, c.col))
    return True
