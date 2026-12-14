"""Table semantics on top of a cell grid: numeric normalisation, header paths, unit scale,
markdown rendering and cross-page continuation linking."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

from .models import Cell, PageExtraction, Table
from .reconcile import clean

DASH_ONLY = re.compile(r"^[-\u2010-\u2015\u2212]+$")
_NUM = re.compile(
    r"""^(?P<open>\()?\s*
        (?P<sign>[-+\u2212\u2013])?\s*
        (?P<cur>[£$€¥])?\s*
        (?P<sign2>[-+\u2212\u2013])?
        (?P<int>\d{1,3}(?:,\d{3})+|\d+)?
        (?P<frac>\.\d+)?
        \s*(?P<suffix>%|bn|m|k|p|pp|bps|x)?
        \s*(?P<close>\))?$""",
    re.VERBOSE | re.IGNORECASE,
)
_SCALE_PATTERNS = [
    r"£\s?0{3}(?:['’]?s)?",
    r"£\s?['’]000",
    r"£\s?(?:m|mn|bn|k|tn)\b",
    r"£\s?(?:million|billion|thousand|trillion)s?\b",
    r"[$€]\s?0{3}(?:['’]?s)?",
    r"[$€]\s?(?:m|mn|bn|k)\b",
    r"[$€]\s?(?:million|billion|thousand)s?\b",
    r"\b(?:USD|GBP|EUR)\s?(?:m|bn|000|million|billion|thousand)s?\b",
]
_SCALE = re.compile("|".join(f"(?:{p})" for p in _SCALE_PATTERNS), re.IGNORECASE)
_NOTE_HEADER = re.compile(r"^(?:notes?|ref(?:erence)?|note ref(?:erence)?)\.?$", re.IGNORECASE)
_CONTINUED = re.compile(r"\b(?:continued|cont['’]?d|cont\.)", re.IGNORECASE)


def is_dash(text: str) -> bool:
    return bool(DASH_ONLY.match(text.strip()))


def parse_numeric(text: str) -> str | None:
    """Normalise a printed number to a plain decimal string, or None if `text` is not a number.

    "(1,234)" -> "-1234"; "-4" -> "-4"; "1,234.50" -> "1234.50"; "12.5%" -> "12.5" (the % stays
    in the cell text); "£2.26bn" -> "2.26" (scale stays in the text). A lone dash is NOT handled
    here (see `dash_value`)."""
    t = clean(text).strip().replace("\u00a0", " ")
    if not t or not any(ch.isdigit() for ch in t):
        return None
    m = _NUM.match(t)
    if not m or (m.group("int") is None and m.group("frac") is None):
        return None
    if bool(m.group("open")) != bool(m.group("close")):
        return None  # unbalanced parenthesis: not a trustworthy number
    digits = (m.group("int") or "0").replace(",", "") + (m.group("frac") or "")
    negative = bool(m.group("open")) or (m.group("sign") or m.group("sign2") or "") in ("-", "\u2212", "\u2013")
    try:
        value = Decimal(digits)
    except InvalidOperation:
        return None
    if negative and value != 0:
        return "-" + digits
    return digits


def find_unit_scale(*texts: str | None) -> str | None:
    """First unit-scale expression (as printed) found in the given texts."""
    for t in texts:
        if not t:
            continue
        m = _SCALE.search(clean(t))
        if m:
            return m.group(0).strip()
    return None


def _txt(c: Cell | None) -> str:
    return c.text.strip() if c is not None else ""


def detect_header_rows(table: Table) -> int:
    """Leading rows that are column headers. A row counts when the structure model flagged all of
    its cells as headers, or when it holds no value (number or dash) and has text beyond the first
    column. A row with text in the first column only is a group heading inside the body."""
    grid = table.grid()
    n = 0
    for row in grid:
        cells = [(k, c) for k, c in enumerate(row) if c is not None and c.text.strip()]
        if not cells:
            break
        flagged = all(c.is_col_header for _, c in cells)
        beyond_first = [c for k, c in cells if k > 0 and c.col > 0]  # a full-width cell is not a column header
        has_value = any(parse_numeric(c.text) is not None or is_dash(c.text) for c in beyond_first)
        if flagged and (beyond_first or n == 0) or (beyond_first and not has_value):
            n += 1
        else:
            break
    return min(n, max(0, table.n_rows - 1))


def column_labels(table: Table) -> list[str]:
    """Full header path per column: header cells covering the column, top to bottom, ' | '-joined."""
    grid = table.grid()
    labels: list[str] = []
    for col in range(table.n_cols):
        parts: list[str] = []
        for r in range(table.header_rows):
            t = _txt(grid[r][col])
            if t and (not parts or parts[-1] != t):
                parts.append(t)
        labels.append(" | ".join(parts))
    return labels


def annotate(table: Table, *, context_texts: tuple[str | None, ...] = (), inherited_cols: list[str] | None = None) -> None:
    """Fill header_rows, col/row labels, numeric values, unit scale and markdown in place."""
    table.header_rows = detect_header_rows(table)
    grid = table.grid()
    col_labels = column_labels(table)
    if inherited_cols and len(inherited_cols) == table.n_cols and not any(col_labels):
        col_labels = list(inherited_cols)
        table.meta["col_labels_inherited"] = True
    table.meta["col_labels"] = col_labels

    # label columns: the leading run of columns that hold text rather than values
    body = grid[table.header_rows :]
    label_cols = 1
    for col in range(1, table.n_cols):
        vals = [_txt(r[col]) for r in body if _txt(r[col])]
        if vals and sum(1 for v in vals if parse_numeric(v) is None and not is_dash(v)) > 0.7 * len(vals):
            if _NOTE_HEADER.match(col_labels[col].split(" | ")[-1].strip()):
                break
            label_cols += 1
        else:
            break
    if table.n_cols > 1 and label_cols >= table.n_cols:
        label_cols = 1
    note_cols = [c for c in range(table.n_cols) if _NOTE_HEADER.match(col_labels[c].split(" | ")[-1].strip())]
    table.meta["label_columns"] = list(range(label_cols))
    table.meta["note_columns"] = note_cols

    # is the "dash means nil" convention clear? (dashes sit in columns that otherwise hold numbers)
    value_cols = [c for c in range(label_cols, table.n_cols) if c not in note_cols]
    dash_cols, numeric_cols = set(), set()
    for r in body:
        for c in value_cols:
            t = _txt(r[c])
            if is_dash(t):
                dash_cols.add(c)
            elif parse_numeric(t) is not None:
                numeric_cols.add(c)
    dash_is_zero = bool(dash_cols) and dash_cols <= numeric_cols
    table.meta["dash_is_zero"] = dash_is_zero

    section: str | None = None
    for ri in range(table.header_rows, table.n_rows):
        row = grid[ri]
        label_parts = []
        for c in range(label_cols):
            t = _txt(row[c])
            if t and t not in label_parts:
                label_parts.append(t)
        label = " ".join(label_parts)
        has_values = any(_txt(row[c]) for c in range(label_cols, table.n_cols))
        group = None
        if label and not has_values:
            section = label  # a group heading row inside the table
        elif section and label:
            group = section
        for c in range(table.n_cols):
            cell = row[c]
            if cell is None or cell.row != ri or cell.col != c:
                continue
            # row_label is the row's own printed label. The group heading the row sits under is
            # an inference (a "Total assets" row follows the "Current assets" group without
            # belonging to it), so it is kept apart, in readings["_row_group"].
            cell.row_label = label or None
            if group:
                cell.readings["_row_group"] = group
            else:
                cell.readings.pop("_row_group", None)
            cell.col_label = col_labels[c] or None
            if c < label_cols:
                cell.is_row_header = True
                continue
            if c in note_cols:
                continue  # note references are identifiers, not values
            t = cell.text.strip()
            if is_dash(t):
                cell.numeric_value = "0" if dash_is_zero else None
            else:
                cell.numeric_value = parse_numeric(t)
    for ri in range(table.header_rows):
        for c in range(table.n_cols):
            cell = grid[ri][c]
            if cell is not None and cell.row == ri and cell.col == c:
                cell.is_col_header = True
                cell.col_label = col_labels[c] or None

    header_text = " ".join(_txt(c) for row in grid[: table.header_rows] for c in row if c is not None)
    table.unit_scale = find_unit_scale(header_text, table.title, *context_texts) or table.unit_scale
    table.markdown = to_markdown(table)


def _md(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def to_markdown(table: Table) -> str:
    """Faithful pipe-table rendering: one header line built from the full column paths, then every
    body row with the cell text exactly as read. A spanning cell is written once, in its first
    position."""
    grid = table.grid()
    col_labels = table.meta.get("col_labels") or column_labels(table)
    lines: list[str] = []
    if table.title:
        lines.append(f"**{_md(table.title)}**" + (f" ({table.unit_scale})" if table.unit_scale else ""))
        lines.append("")
    if any(col_labels):
        lines.append("| " + " | ".join(_md(lbl.replace(" | ", " / ")) for lbl in col_labels) + " |")
    else:
        lines.append("| " + " | ".join("" for _ in range(table.n_cols)) + " |")
    lines.append("|" + "|".join(" --- " for _ in range(table.n_cols)) + "|")
    for ri in range(table.header_rows, table.n_rows):
        out = []
        for c in range(table.n_cols):
            cell = grid[ri][c]
            out.append(_md(cell.text) if cell is not None and cell.row == ri and cell.col == c else "")
        lines.append("| " + " | ".join(out) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------
# cross-page continuation
# --------------------------------------------------------------------------------------------
def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", clean(s).casefold())


def _header_signature(table: Table) -> list[str]:
    return [_norm(x) for x in (table.meta.get("col_labels") or [])]


def continuation_reason(prev: Table, nxt: Table, *, nxt_is_first: bool, nxt_title: str | None) -> str | None:
    """Why `nxt` (first table on the following page) continues `prev` (last table on the page
    before), or None if it does not."""
    if prev.n_cols != nxt.n_cols:
        return None
    if not nxt_is_first:
        return None
    marked = bool(nxt_title and _CONTINUED.search(nxt_title))
    same_title = bool(nxt_title and prev.title and _norm(_CONTINUED.sub("", nxt_title)) == _norm(prev.title))
    new_title = bool(nxt_title) and not marked and not same_title
    ph, nh = _header_signature(prev), _header_signature(nxt)
    if nxt.header_rows == 0 or not any(nh):
        return None if new_title else "no header of its own, same column count, directly follows"
    if ph == nh and any(ph):
        if marked:
            return "same column headers, title marked continued"
        if same_title:
            return "same column headers, same title"
        if not new_title:
            return "same column headers, no new title"
    return None


def link_continuations(pages: list[PageExtraction], table_id_of) -> int:
    """Link tables that continue across consecutive pages. `table_id_of(page, table)` gives ids.
    Returns the number of links made. Idempotent."""
    by_no = {p.page_no: p for p in pages}
    for p in pages:
        for t in p.tables:
            t.logical_table_id = table_id_of(p, t)
            t.continues_from = t.continues_to = None
            t.meta.pop("continuation_reason", None)
    links = 0
    for no in sorted(by_no):
        cur, nxt_page = by_no[no], by_no.get(no + 1)
        if nxt_page is None or not cur.tables or not nxt_page.tables:
            continue
        prev_t = cur.tables[-1]
        if not _is_last_content(cur, prev_t):
            continue
        nxt_t = nxt_page.tables[0]
        first, title = _first_content(nxt_page, nxt_t)
        reason = continuation_reason(prev_t, nxt_t, nxt_is_first=first, nxt_title=title)
        if reason is None:
            continue
        prev_t.continues_to = table_id_of(nxt_page, nxt_t)
        nxt_t.continues_from = table_id_of(cur, prev_t)
        nxt_t.logical_table_id = prev_t.logical_table_id
        nxt_t.meta["continuation_reason"] = reason
        if not nxt_t.title and prev_t.title:
            nxt_t.title = prev_t.title
            nxt_t.meta["title_inherited"] = True
        if not nxt_t.unit_scale and prev_t.unit_scale:
            nxt_t.unit_scale = prev_t.unit_scale
            nxt_t.meta["unit_scale_inherited"] = True
        if not any(nxt_t.meta.get("col_labels") or []):
            annotate(nxt_t, inherited_cols=prev_t.meta.get("col_labels"))
        else:
            nxt_t.markdown = to_markdown(nxt_t)
        links += 1
    return links


_FURNITURE = ("page_header", "page_footer", "footnote")


def _is_last_content(page: PageExtraction, table: Table) -> bool:
    """True when nothing but footnotes / page furniture follows the table on its page."""
    seen = False
    for u in page.units:
        if u.table is table:
            seen = True
            continue
        if seen and u.kind not in _FURNITURE and u.parent is None and u.text.strip():
            if u.kind == "paragraph" and len(u.text) < 200:
                continue  # a short source/explanatory line under the table
            return False
    return seen


def _first_content(page: PageExtraction, table: Table) -> tuple[bool, str | None]:
    """(table is the first content of its page apart from furniture and headings, heading text)."""
    titles: list[str] = []
    for u in page.units:
        if u.table is table:
            return True, (" ".join(titles) or None)
        if u.kind in _FURNITURE:
            continue
        if u.kind in ("heading", "caption"):
            titles.append(u.text)
            continue
        return False, None
    return False, None
