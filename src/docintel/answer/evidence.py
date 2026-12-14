"""Evidence gathering from the persisted index and its rendering for the model.

Everything is read from the database (chunks, FTS, vectors, table cells). Tables are re-rendered
from `table_cells` so that every value is addressable by a short reference; the references are
resolved back to stored ids by `Registry` - the model never sees or supplies page numbers, boxes
or labels as citation data.

References shown to the model
    T<n>            a table            T<n>.r<row>c<col>  one cell of it
    U<n>            a text unit (paragraph, heading, footnote, caption, figure text)
    E<seq>          an email message (see context.render_conversation)
"""

from __future__ import annotations

import re
import sqlite3
import threading
from dataclasses import dataclass, field
from typing import Any

from .. import db
from ..index import find_cells, load_evidence, normalise_label, retrieve
from ..index.retrieval import Evidence

RRF_K = 60
_RETRIEVE_LOCK = threading.Lock()  # one embedding model per process; keep its use serial
_CELL_REF = re.compile(r"^(T\d+)\.r(\d+)c(\d+)$")
_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_LOOKUP_STOP = frozenset(["a", "an", "and", "as", "at", "by", "for", "from", "in", "of", "on", "or", "the", "to", "with", "total", "statement", "table"])


@dataclass
class Plan:
    queries: list[str] = field(default_factory=list)
    lookups: list[dict[str, str]] = field(default_factory=list)  # table, row, column
    pages: list[int] = field(default_factory=list)  # physical pages; negative counts from the end (-1 = last)

    def to_dict(self) -> dict[str, Any]:
        return {"queries": self.queries, "lookups": self.lookups, "pages": self.pages}


@dataclass
class Item:
    """One chunk given to the model."""

    chunk_id: str
    kind: str
    page_start: int | None
    page_end: int | None
    text: str
    context_text: str
    scores: dict[str, Any]
    origin: str
    rank: int = 0
    rendered: str = ""
    seq: int = 0  # position of the chunk in the source (reading order)

    def to_dict(self) -> dict[str, Any]:
        return {"chunk_id": self.chunk_id, "rank": self.rank, "kind": self.kind, "page_start": self.page_start,
                "page_end": self.page_end, "text": self.text, "context_text": self.context_text,
                "scores": self.scores, "origin": self.origin, "rendered": self.rendered}  # fmt: skip


class Registry:
    """Short reference <-> stored id, for one answer."""

    def __init__(self) -> None:
        self.tables: dict[str, str] = {}  # T1 -> table_id
        self.units: dict[str, str] = {}  # U1 -> unit_id
        self._table_alias: dict[str, str] = {}
        self._unit_alias: dict[str, str] = {}
        self.chunk_ids: set[str] = set()  # chunks actually shown

    def table_ref(self, table_id: str) -> str:
        if table_id not in self._table_alias:
            alias = f"T{len(self.tables) + 1}"
            self.tables[alias], self._table_alias[table_id] = table_id, alias
        return self._table_alias[table_id]

    def unit_ref(self, unit_id: str) -> str:
        if unit_id not in self._unit_alias:
            alias = f"U{len(self.units) + 1}"
            self.units[alias], self._unit_alias[unit_id] = unit_id, alias
        return self._unit_alias[unit_id]

    def resolve(self, ref: str) -> tuple[str, str] | None:
        """('cell'|'unit'|'email', stored id or seq) for a reference; None if it is not one we issued.
        Stored ids themselves are accepted too (they are still checked against the evidence)."""
        ref = (ref or "").strip().strip("[]")
        m = _CELL_REF.match(ref)
        if m:
            table_id = self.tables.get(m.group(1))
            return ("cell", f"{table_id}:r{int(m.group(2))}c{int(m.group(3))}") if table_id else None
        if ref in self.units:
            return "unit", self.units[ref]
        if re.fullmatch(r"E\d+", ref):
            return "email", ref[1:]
        if re.search(r":t\d+:r\d+c\d+$", ref):
            return "cell", ref
        if re.search(r":u\d+$", ref):
            return "unit", ref
        return None


# --------------------------------------------------------------------------- rendering


def _one_line(text: str | None) -> str:
    return " ".join((text or "").split())


def render_table(conn: sqlite3.Connection, table_id: str, reg: Registry) -> str:
    t = conn.execute("SELECT * FROM tables WHERE table_id = ?", (table_id,)).fetchone()
    if t is None:
        return ""
    alias = reg.table_ref(table_id)
    cells = conn.execute("SELECT * FROM table_cells WHERE table_id = ? ORDER BY row_idx, col_idx", (table_id,)).fetchall()
    col_labels: dict[int, str] = {}
    for c in cells:
        if not c["is_col_header"] and not c["is_row_header"] and (c["col_label"] or "").strip():
            col_labels.setdefault(c["col_idx"], _one_line(c["col_label"]))
    carried_from = None
    head_id = t["logical_table_id"]
    if head_id and head_id != table_id:
        for h in conn.execute(
            "SELECT col_idx, col_label FROM table_cells WHERE table_id = ? AND col_label IS NOT NULL AND TRIM(col_label) <> ''"
            " ORDER BY is_col_header, row_idx", (head_id,)):  # fmt: skip
            if h["col_idx"] not in col_labels:
                col_labels[h["col_idx"]] = _one_line(h["col_label"])
                carried_from = head_id
    head = [(f'[{alias}] TABLE "{_one_line(t["title"]) or "(untitled)"}" | physical page {t["page_no"]}'
            f" | unit scale as printed: {t['unit_scale'] or 'not stated'}")]  # fmt: skip
    if head_id and head_id != table_id:
        first = conn.execute("SELECT title, page_no FROM tables WHERE table_id = ?", (head_id,)).fetchone()
        if first:
            head.append(f'  continuation fragment of the table "{_one_line(first["title"])}" that starts on physical page '
                        f"{first['page_no']}" + ("; column headers carried over from its first fragment" if carried_from else ""))  # fmt: skip
    elif t["continues_to"]:
        head.append("  this table continues on a later page (other fragments are separate tables)")
    # A row can have more than one label column. Only the first is the row's name; the others are shown
    # as cells too (marked "label column"), so nothing printed in the table is hidden from the model.
    first_label = {}
    for c in cells:
        if c["is_row_header"] and not c["is_col_header"]:
            first_label[c["row_idx"]] = min(first_label.get(c["row_idx"], c["col_idx"]), c["col_idx"])

    def shown(c: sqlite3.Row) -> bool:
        if c["is_col_header"] or not c["text"].strip():
            return False
        return not c["is_row_header"] or c["col_idx"] != first_label.get(c["row_idx"])

    for c in cells:
        if shown(c) and c["is_row_header"] and (c["col_label"] or "").strip():
            col_labels.setdefault(c["col_idx"], _one_line(c["col_label"]))
    body_cols = sorted({c["col_idx"] for c in cells if shown(c)})
    head.append("  columns: " + "; ".join(f"c{i} = {col_labels.get(i) or '(no header)'}" for i in body_cols))
    lines: list[str] = []
    rows: dict[int, list[sqlite3.Row]] = {}
    for c in cells:
        rows.setdefault(c["row_idx"], []).append(c)
    for r, rc in sorted(rows.items()):
        if all(c["is_col_header"] for c in rc):
            continue
        label = next((_one_line(c["row_label"]) for c in rc if not c["is_row_header"] and not c["is_col_header"] and c["row_label"]), "")
        label = label or " ".join(_one_line(c["text"]) for c in rc if c["is_row_header"])
        vals = [f"c{c['col_idx']}={_one_line(c['text'])}{' ?' if c['uncertain'] else ''}"
                f"{' (label column)' if c['is_row_header'] else ''}" for c in rc if shown(c)]  # fmt: skip
        lines.append(f"  r{r} | {label} | " + " | ".join(vals) if vals else f"  r{r} | {label}")
    return "\n".join(head + lines)


def render_chunk(conn: sqlite3.Connection, ev: Evidence, reg: Registry) -> str:
    """Model-facing text of one chunk: its primary units in reading order."""
    pages = f"physical page {ev.page_start}" if ev.page_start == ev.page_end else f"physical pages {ev.page_start}-{ev.page_end}"
    section = " > ".join(ev.section_path[-3:]) if ev.section_path else ""
    out = [f"--- {ev.kind.upper()} | {pages}" + (f" | section: {section}" if section else "")]
    primary = [u for u in ev.units if u["role"] == "primary"]
    for u in primary:
        row = conn.execute("SELECT kind, text, table_id, page_no, uncertain FROM units WHERE unit_id = ?", (u["unit_id"],)).fetchone()
        if row is None:
            continue
        if row["kind"] == "table" and row["table_id"] and conn.execute(
                "SELECT 1 FROM table_cells WHERE table_id = ? LIMIT 1", (row["table_id"],)).fetchone():  # fmt: skip
            out.append(render_table(conn, row["table_id"], reg))
            continue
        text = _one_line(row["text"])
        if not text:
            continue
        flag = " (? extraction flagged this reading as uncertain)" if row["uncertain"] else ""
        page = f", p.{row['page_no']}" if ev.page_start != ev.page_end else ""
        out.append(f"[{reg.unit_ref(u['unit_id'])}] ({row['kind']}{page}){flag} {text}")
    reg.chunk_ids.add(ev.chunk_id)
    return "\n".join(out)


# --------------------------------------------------------------------------- gathering


def _tokens(text: str | None) -> list[str]:
    return [t.lower() for t in _WORD.findall(text or "")]


def lookup_tables(conn: sqlite3.Connection, source_id: str, lookup: dict[str, str], *, top: int = 2) -> list[tuple[str, float]]:
    """Chunks of the tables that hold a row matching the lookup, best first.
    Row match: the phrase as a whole, else all of its content words. Ranking: overlap of the
    table-name words with the table's title / headings, exact row label, column words present."""
    row, column, table = lookup.get("row") or "", lookup.get("column") or "", lookup.get("table") or ""
    if not normalise_label(row):
        return []
    hits = find_cells(conn, source_id, row_terms=[row], limit=400)
    if not hits:
        words = [w for w in _tokens(row) if w not in _LOOKUP_STOP]
        hits = find_cells(conn, source_id, row_terms=words, limit=400) if words else []
    name_words = {w for w in _tokens(table) if w not in _LOOKUP_STOP}
    col_words = {w for w in _tokens(column) if w not in _LOOKUP_STOP}
    by_chunk: dict[str, dict[str, Any]] = {}
    for h in hits:
        if not h["chunk_id"]:
            continue
        b = by_chunk.setdefault(h["chunk_id"], {"exact": False, "cols": set(), "title": h["table_title"] or ""})
        b["exact"] = b["exact"] or h["row_label_exact"]
        b["cols"].update(_tokens(h["col_label"]))
    scored: list[tuple[str, float]] = []
    for cid, b in by_chunk.items():
        c = conn.execute("SELECT context_text, substr(text, 1, 400) AS head, section_path FROM chunks WHERE chunk_id = ?", (cid,)).fetchone()
        name_hay = set(_tokens(b["title"]) + _tokens(c["context_text"]) + _tokens(c["head"]))
        score = 0.0
        if name_words:
            score += 2.0 * len(name_words & name_hay) / len(name_words)
        if col_words:
            score += len(col_words & b["cols"]) / len(col_words)
        score += 1.0 if b["exact"] else 0.0
        scored.append((cid, score))
    scored.sort(key=lambda x: (-x[1], x[0]))
    best = scored[0][1] if scored else 0.0
    return [x for x in scored[:top] if x[1] >= 0.6 * best]


def page_chunks(conn: sqlite3.Connection, source_id: str, page: int) -> list[str]:
    """Every chunk that covers a physical page (including page furniture), in reading order."""
    count = conn.execute(
        "SELECT MAX(page_count) FROM documents WHERE source_id = ?", (source_id,)).fetchone()[0] or 0  # fmt: skip
    if page < 0:
        page = count + 1 + page
    if page < 1:
        return []
    return [r[0] for r in conn.execute(
        "SELECT chunk_id FROM chunks WHERE source_id = ? AND page_start <= ? AND page_end >= ? AND kind <> 'email_message'"
        " ORDER BY seq", (source_id, page, page))]  # fmt: skip


def gather(
    conn: sqlite3.Connection,
    source_id: str,
    question: str,
    plan: Plan,
    reg: Registry,
    *,
    budget_chars: int = 60000,
    max_chunks: int = 22,
    per_query_k: int = 8,
    include_question: bool = True,
    figure_neighbours_for: int = 10,
) -> list[Item]:
    """Bounded evidence set: pages asked for explicitly, tables found by exact row lookup, then the
    hybrid hits of every query fused by reciprocal rank; fragments of a continued table and the
    footnotes printed on a table's page travel with the table. Chunks already shown are skipped."""
    scores: dict[str, dict[str, Any]] = {}
    forced: list[tuple[str, str]] = []  # (chunk_id, origin)

    def note(cid: str, key: str, value: Any) -> dict[str, Any]:
        s = scores.setdefault(cid, {"fused": 0.0})
        s.setdefault(key, value)
        return s

    for p in plan.pages:
        for cid in page_chunks(conn, source_id, p):
            forced.append((cid, "page_requested"))
            note(cid, "page_requested", p)
    for lk in plan.lookups:
        for cid, score in lookup_tables(conn, source_id, lk):
            forced.append((cid, "table_lookup"))
            note(cid, "table_lookup", round(score, 3))
            note(cid, "lookup", f"{lk.get('table', '')} / {lk.get('row', '')} / {lk.get('column', '')}")
    queries = ([question] if include_question else []) + [q for q in plan.queries if q.strip()]
    siblings: dict[str, list[str]] = {}
    for q in dict.fromkeys(queries):
        with _RETRIEVE_LOCK:
            hits = retrieve(conn, q, source_id=source_id, k=per_query_k, expand_tables=True)
        for ev in hits:
            if ev.kind == "email_message":
                continue
            if ev.origin == "hit":
                s = note(ev.chunk_id, "query", q)
                s["fused"] += 1.0 / (RRF_K + (ev.rank or per_query_k))
                s.setdefault("best_rank", ev.rank)
                s.setdefault("bm25", ev.scores.get("bm25"))
                s.setdefault("vector", ev.scores.get("vector"))
                s["queries_hit"] = s.get("queries_hit", 0) + 1
            elif ev.expanded_from:
                siblings.setdefault(ev.expanded_from, []).append(ev.chunk_id)

    ordered: list[tuple[str, str]] = []
    seen: set[str] = set(reg.chunk_ids)
    for cid, origin in forced:
        if cid not in seen:
            seen.add(cid)
            ordered.append((cid, origin))
    for cid in sorted((c for c in scores if scores[c]["fused"] > 0), key=lambda c: (-scores[c]["fused"], c)):
        if cid not in seen:
            seen.add(cid)
            ordered.append((cid, "hit"))

    loaded = load_evidence(conn, [c for c, _ in ordered])
    items: list[Item] = []
    used = 0

    def add(ev: Evidence, origin: str) -> bool:
        nonlocal used
        if ev.chunk_id in reg.chunk_ids or len(items) >= max_chunks:
            return False
        probe = Registry()
        size = len(render_chunk(conn, ev, probe))
        if items and used + size > budget_chars:
            return False
        rendered = render_chunk(conn, ev, reg)
        used += len(rendered)
        seq = conn.execute("SELECT seq FROM chunks WHERE chunk_id = ?", (ev.chunk_id,)).fetchone()
        items.append(Item(ev.chunk_id, ev.kind, ev.page_start, ev.page_end, ev.text, ev.context_text,
                          scores.get(ev.chunk_id, {"fused": None}), origin, len(items) + 1, rendered,
                          seq["seq"] if seq else 0))  # fmt: skip
        return True

    for cid, origin in ordered:
        ev = loaded.get(cid)
        if ev is None or not add(ev, origin):
            continue
        if ev.kind in ("narrative", "figure") and len(items) <= figure_neighbours_for:
            # small figure panels (KPI circles, callouts) printed on the same page as a hit carry values
            # that the surrounding text only labels; they travel with it
            pages = [p for p in dict.fromkeys((ev.page_start, ev.page_end)) if p]
            fig_ids = [r[0] for p in pages for r in conn.execute(
                "SELECT chunk_id FROM chunks WHERE source_id = ? AND kind = 'figure' AND page_start <= ? AND page_end >= ?"
                " AND length(text) <= 1500 ORDER BY seq", (source_id, p, p))]  # fmt: skip
            for xid, x in load_evidence(conn, [f for f in dict.fromkeys(fig_ids) if f not in reg.chunk_ids]).items():
                scores.setdefault(xid, {"fused": None, "added_with": cid})
                add(x, "figure_on_hit_page")
        if ev.kind != "table":
            continue
        extra_ids = [s for s in (ev.meta.get("sibling_chunk_ids") or []) if s != cid][:4] + siblings.get(cid, [])
        pages = {p for p in (ev.page_start, ev.page_end) if p}
        for p in sorted(pages):
            extra_ids += [r[0] for r in conn.execute(
                "SELECT chunk_id FROM chunks WHERE source_id = ? AND kind = 'footnotes' AND page_start <= ? AND page_end >= ?",
                (source_id, p, p))]  # fmt: skip
        extras = load_evidence(conn, [x for x in dict.fromkeys(extra_ids) if x not in reg.chunk_ids])
        for xid, x in extras.items():
            scores.setdefault(xid, {"fused": None, "added_with": cid})
            add(x, "footnotes_of_table_page" if x.kind == "footnotes" else "table_sibling")
    return items


def email_items(conn: sqlite3.Connection, source_id: str, start_rank: int) -> list[Item]:
    """The email-message chunks (always given to the model as the conversation block)."""
    out: list[Item] = []
    for r in conn.execute("SELECT * FROM chunks WHERE source_id = ? AND kind = 'email_message' ORDER BY seq", (source_id,)):
        out.append(Item(r["chunk_id"], r["kind"], r["page_start"], r["page_end"], r["text"], r["context_text"] or "",
                        {"note": "email conversation is always part of the context"}, "email_context",
                        start_rank + len(out) + 1, ""))  # fmt: skip
    return out


def document_summary(conn: sqlite3.Connection, source_id: str) -> str:
    rows = conn.execute(
        "SELECT filename, content_type, status, page_count FROM documents WHERE source_id = ? ORDER BY part_index", (source_id,)
    ).fetchall()
    if not rows:
        return "No attachment is stored for this email."
    return "\n".join(
        f"- attachment {r['filename'] or '(unnamed)'}: status {r['status']}, {r['page_count'] or 'unknown number of'} physical pages"
        for r in rows
    )


def unj(value: str | None, default: Any = None) -> Any:
    return db.unj(value, default)
