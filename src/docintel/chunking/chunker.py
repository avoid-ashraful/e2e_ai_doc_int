"""Structure-driven chunking (R04).

Rules, in one place
-------------------
* A chunk is built from whole extracted units; a unit is never split and never dropped. Every unit
  of the source is `primary` in exactly one chunk. `context` rows in `chunk_units` mark repeated
  context (a parent heading on a continuation chunk, the first fragment of a continued table whose
  headers are carried over) and are never owned content.
* Narrative: a run of consecutive heading / paragraph / list_item / other units that share one
  `section_path`. A heading opens a run and travels with the content it introduces; consecutive
  headings stack onto the same run. A run is split only at unit boundaries once it would exceed
  `soft_chars` (default 1,600). Page breaks do not end a run: page headers, page footers, footnotes
  and text-less figures are out-of-flow.
* A heading (or stack of headings) directly followed by a table or figure becomes part of that
  table/figure chunk, so it is never stranded on its own. Headings with nothing after them at the
  end of a document form their own chunk, flagged `heading_only`.
* Table: one chunk per table unit. `text` = the table markdown plus one line per body row in which
  every value is bound to its row label and column header path. `context_text` = document, section,
  title, unit scale, page and - for a continuation fragment - the logical table title and the
  carried-over column headers. Fragments of one logical table are chained with prev/next and list
  all sibling chunk ids in `meta_json`.
* Figure: the figure unit plus every unit linked to it by `parent_unit_id` (captions, chart text).
  Runs of chart text with no figure link on one page also form a figure chunk.
* Any unit with a resolvable `parent_unit_id` joins the chunk of its parent (footnote -> paragraph,
  caption / scale note -> table). Footnotes with no link: one `footnotes` chunk per page.
* Page headers and footers: one `page_furniture` chunk per page (stored and mapped, not eligible).
* Email: one chunk per conversation message with its chronology in `context_text` and `meta_json`.
* `chunk_id = ids.chunk_id(source_id, revision_id, ordered primary unit ids)`;
  `content_sha256 = sha256(text + "\\n" + context_text)`.

Re-running
----------
`chunk_source` replaces the source's chunks in ONE transaction. A chunk whose id and content hash
are unchanged keeps its row and its index entries. For a chunk that disappears or whose content
changed, the `chunk_fts` and `chunk_vectors` entries are deleted in the same transaction, so the
index census then reports it as missing (never as silently stale) until `index_source` runs.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from .. import db, ids, receipts

FURNITURE_KINDS = frozenset({"page_header", "page_footer"})
ANCHOR_KINDS = frozenset({"table", "figure", "heading", "email_message"})  # never attached to a parent
CHUNKER_VERSION = "1"
LINEARISED_MARKER = "Values by row and column header:"  # separates the markdown from the per-row lines


@dataclass(frozen=True)
class ChunkConfig:
    soft_chars: int = 1600  # a narrative run is split at the unit boundary before exceeding this
    hard_factor: float = 1.5  # a short tail may be merged back up to soft_chars * hard_factor
    min_tail_chars: int = 200  # tails shorter than this are merged into the previous piece
    col_label_max: int = 90  # column header length cap inside the linearised table lines

    @classmethod
    def from_env(cls) -> ChunkConfig:
        return cls(soft_chars=int(os.environ.get("DOCINTEL_CHUNK_SOFT_CHARS", "1600")))


@dataclass
class ChunkResult:
    source_id: str
    status: str = "ok"  # ok | failed
    units: int = 0
    chunks: int = 0
    primary_links: int = 0
    context_links: int = 0
    by_kind: dict[str, int] = field(default_factory=dict)
    eligible: int = 0
    ineligible: int = 0
    created: int = 0
    changed: int = 0
    unchanged: int = 0
    removed: int = 0
    failures: list[dict[str, Any]] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def is_eligible(kind: str, text: str) -> tuple[bool, str]:
    """THE eligibility rule for retrieval ranking. Returns (eligible, reason).

    A chunk is eligible unless (a) it is page furniture - running headers, footers and printed page
    numbers repeat on every page and would swamp both rankings - or (b) its text has no letter or
    digit at all (e.g. a figure for which extraction produced no text).

    Ineligible chunks are still stored, mapped to their units and given index entries, so the by-ID
    census covers every chunk; `retrieve` leaves them out of the rankings unless asked.
    """
    if kind == "page_furniture":
        return False, "page furniture (running header / footer / page number)"
    if not any(ch.isalnum() for ch in text):
        return False, "no text content"
    return True, "content"


def content_sha256(text: str, context_text: str | None) -> str:
    return hashlib.sha256((text + "\n" + (context_text or "")).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- in-memory model


@dataclass
class U:
    id: str
    kind: str
    text: str
    page_no: int | None
    seq: int
    section: list[str]
    parent: str | None
    table_id: str | None
    uncertain: bool
    level: int | None
    revision: str
    document_id: str | None
    message_pk: str | None

    @property
    def pos(self) -> tuple[int, int, str]:
        return (self.page_no if self.page_no is not None else 0, self.seq, self.id)


@dataclass
class Block:
    kind: str
    units: list[U]  # flow units, in reading order (attached units are added when rendering)
    section: list[str] | None = None
    carried_headings: list[U] = field(default_factory=list)  # context only (continuation pieces)
    part: tuple[int, int] = (1, 1)
    chain: str | None = None  # blocks sharing a chain key are linked prev/next in order
    heading_only: bool = False
    page_no: int | None = None


@dataclass
class Draft:
    kind: str
    primary: list[U]
    text: str
    context_lines: list[str]
    section: list[str] | None
    order: tuple[Any, ...]
    document_id: str | None = None
    email_id: str | None = None
    table_id: str | None = None
    logical_table_id: str | None = None
    context_unit_ids: list[str] = field(default_factory=list)
    chain: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    chunk_id: str = ""
    prev_id: str | None = None
    next_id: str | None = None

    @property
    def context_text(self) -> str:
        return "\n".join(line for line in self.context_lines if line)


def _clean(s: str | None) -> str:
    return " ".join((s or "").split())


def _section(raw: str | None) -> list[str]:
    if not raw:
        return []
    try:
        value = json.loads(raw)
    except ValueError:
        return []
    return [str(x) for x in value] if isinstance(value, list) else []


def _load_units(conn: sqlite3.Connection, source_id: str) -> list[U]:
    rows = conn.execute(
        "SELECT unit_id, kind, text, page_no, seq, section_path, parent_unit_id, table_id, uncertain, heading_level,"
        " revision_id, document_id, message_pk FROM units WHERE source_id = ?",
        (source_id,),
    )
    return [
        U(r["unit_id"], r["kind"], r["text"] or "", r["page_no"], r["seq"], _section(r["section_path"]),
          r["parent_unit_id"], r["table_id"], bool(r["uncertain"]), r["heading_level"], r["revision_id"],
          r["document_id"], r["message_pk"])
        for r in rows
    ]  # fmt: skip


def _pages(units: list[U]) -> list[int]:
    return sorted({u.page_no for u in units if u.page_no is not None})


def _page_label(pages: list[int]) -> str:
    if not pages:
        return ""
    return f"Page: {pages[0]}" if pages[0] == pages[-1] else f"Pages: {pages[0]}-{pages[-1]}"


# --------------------------------------------------------------------------- document flow -> blocks


def _resolve_attachments(units: list[U]) -> dict[str, list[U]]:
    """root unit id -> units that hang off it via parent_unit_id (transitively), in reading order."""
    by_id = {u.id: u for u in units}
    attached: dict[str, list[U]] = defaultdict(list)
    for u in sorted(units, key=lambda x: x.pos):
        if not u.parent or u.kind in ANCHOR_KINDS or u.kind in FURNITURE_KINDS:
            continue
        seen, root = {u.id}, by_id.get(u.parent)
        while (root is not None and root.kind not in ANCHOR_KINDS and root.parent and root.parent not in seen
               and root.parent in by_id):  # fmt: skip
            seen.add(root.id)
            root = by_id[root.parent]
        if root is None or root.id in seen or root.kind in FURNITURE_KINDS:
            continue  # unresolvable link: the unit stays in the normal flow
        attached[root.id].append(u)
    return attached


def _split_run(headings: list[U], body: list[U], cfg: ChunkConfig) -> list[list[U]]:
    """Split one section run at unit boundaries. Headings always stay with the first body unit."""
    pieces: list[list[U]] = []
    cur: list[U] = list(headings)
    cur_len = sum(len(h.text) for h in headings)
    n_body = 0
    for b in body:
        if n_body and cur_len + len(b.text) > cfg.soft_chars:
            carry: list[U] = []
            if n_body > 1 and cur[-1].text.rstrip().endswith(":"):
                carry = [cur.pop()]  # keep a lead-in line ("...as follows:") with what it introduces
            pieces.append(cur)
            cur, cur_len, n_body = list(carry), sum(len(c.text) for c in carry), len(carry)
        cur.append(b)
        cur_len += len(b.text)
        n_body += 1
    pieces.append(cur)
    if len(pieces) > 1:
        tail = sum(len(x.text) for x in pieces[-1])
        prev = sum(len(x.text) for x in pieces[-2])
        if tail < cfg.min_tail_chars and prev + tail <= cfg.soft_chars * cfg.hard_factor:
            pieces[-2].extend(pieces.pop())
    return pieces


def _document_blocks(units: list[U], attached: dict[str, list[U]], cfg: ChunkConfig) -> list[Block]:
    attached_ids = {a.id for group in attached.values() for a in group}
    blocks: list[Block] = []
    furniture: dict[int | None, list[U]] = defaultdict(list)
    footnotes: dict[int | None, list[U]] = defaultdict(list)
    heads: list[U] = []
    body: list[U] = []
    body_path: list[str] | None = None
    run_no = 0
    orphan_chart: list[U] = []

    def close_run() -> None:
        nonlocal heads, body, body_path, run_no
        if body:
            run_no += 1
            pieces = _split_run(heads, body, cfg)
            for i, piece in enumerate(pieces, 1):
                blocks.append(Block("narrative", piece, section=body_path, part=(i, len(pieces)),
                                    carried_headings=list(heads) if i > 1 else [],
                                    chain=f"run:{run_no}" if len(pieces) > 1 else None))  # fmt: skip
        elif heads:
            blocks.append(Block("narrative", list(heads), section=heads[-1].section + [_clean(heads[-1].text)],
                                heading_only=True))  # fmt: skip
        heads, body, body_path = [], [], None

    def take_lead() -> list[U]:
        """Headings waiting for content are handed to the table/figure that follows them."""
        nonlocal heads
        if heads and not body:
            lead, heads = heads, []
            return lead
        close_run()
        return []

    def close_chart() -> None:
        nonlocal orphan_chart
        if orphan_chart:
            lead = take_lead()
            blocks.append(Block("figure", lead + orphan_chart, section=orphan_chart[0].section))
            orphan_chart = []

    for u in sorted(units, key=lambda x: x.pos):
        if u.id in attached_ids:
            continue
        if u.kind in FURNITURE_KINDS:
            furniture[u.page_no].append(u)
            continue
        if u.kind == "footnote":
            footnotes[u.page_no].append(u)
            continue
        if u.kind == "chart_text":
            if orphan_chart and orphan_chart[-1].page_no != u.page_no:
                close_chart()
            orphan_chart.append(u)
            continue
        if u.kind == "figure" and not _clean(u.text) and not any(_clean(a.text) for a in attached.get(u.id, [])):
            blocks.append(Block("figure", [u], section=u.section))  # text-less picture: out of flow
            continue
        close_chart()
        if u.kind in ("table", "figure"):
            lead = take_lead()
            blocks.append(Block(u.kind, lead + [u], section=u.section))
        elif u.kind == "heading":
            if body:
                close_run()
            heads.append(u)
        else:  # paragraph, list_item, other, unlinked caption, and any kind not known here
            if body and u.section != body_path:
                close_run()
            if not body:
                body_path = u.section
            body.append(u)
    close_chart()
    close_run()

    for page_no, group in footnotes.items():
        blocks.append(Block("footnotes", group, section=group[0].section, page_no=page_no))
    for page_no, group in furniture.items():
        blocks.append(Block("page_furniture", group, section=[], page_no=page_no))
    blocks.sort(key=lambda b: b.units[0].pos)
    return blocks


# --------------------------------------------------------------------------- rendering


def _render_unit(u: U) -> str:
    text = u.text.strip()
    if not text:
        return ""
    if u.kind == "heading":
        return f"{'#' * max(1, min(u.level or 1, 6))} {_clean(text)}"
    if u.kind == "list_item":
        return text if text[:1] in "-•*–" else f"- {text}"
    if u.kind == "footnote":
        return f"[footnote] {text}"
    if u.kind == "caption":
        return f"Caption: {text}"
    return text


def _render_flow(units: list[U], attached: dict[str, list[U]]) -> tuple[list[U], list[str]]:
    """Primary units in text order (each flow unit followed by what is attached to it) and their text."""
    primary: list[U] = []
    parts: list[str] = []
    for u in units:
        for x in [u, *attached.get(u.id, [])]:
            primary.append(x)
            rendered = _render_unit(x)
            if rendered:
                parts.append(rendered)
    return primary, parts


class _Tables:
    """Table rows and cells of one source, read once."""

    def __init__(self, conn: sqlite3.Connection, source_id: str) -> None:
        self.by_id: dict[str, sqlite3.Row] = {}
        self.by_unit: dict[str, sqlite3.Row] = {}
        self.cells: dict[str, list[sqlite3.Row]] = defaultdict(list)
        for r in conn.execute(
            "SELECT t.* FROM tables t JOIN documents d USING (document_id) WHERE d.source_id = ?", (source_id,)
        ):
            self.by_id[r["table_id"]] = r
            self.by_unit[r["unit_id"]] = r
        for c in conn.execute(
            "SELECT c.* FROM table_cells c JOIN tables t USING (table_id) JOIN documents d USING (document_id)"
            " WHERE d.source_id = ? ORDER BY c.table_id, c.row_idx, c.col_idx",
            (source_id,),
        ):
            self.cells[c["table_id"]].append(c)

    def for_unit(self, u: U) -> sqlite3.Row | None:
        return self.by_unit.get(u.id) or (self.by_id.get(u.table_id) if u.table_id else None)

    def col_headers(self, table_id: str) -> dict[int, str]:
        """col_idx -> full column header path, from the cells (body cells first, then header cells)."""
        out: dict[int, str] = {}
        cells = self.cells.get(table_id, [])
        for want_header in (0, 1):
            for c in cells:
                label = _clean(c["col_label"])
                if bool(c["is_col_header"]) == bool(want_header) and label and c["col_idx"] not in out:
                    out[c["col_idx"]] = label
        if not out:
            row = self.by_id.get(table_id)
            labels = db.unj(row["meta_json"], {}).get("col_labels") if row is not None and row["meta_json"] else None
            if isinstance(labels, list):
                out = {i: _clean(str(x)) for i, x in enumerate(labels) if _clean(str(x))}
        return out

    def linearise(self, table_id: str, carried: dict[int, str], cfg: ChunkConfig) -> tuple[list[str], list[str]]:
        """One line per body row: 'row label | column path: value; column path: value'.
        Returns (lines, row labels)."""
        rows: dict[int, list[sqlite3.Row]] = defaultdict(list)
        for c in self.cells.get(table_id, []):
            if not c["is_col_header"]:
                rows[c["row_idx"]].append(c)
        lines: list[str] = []
        labels: list[str] = []
        for row_idx in sorted(rows):
            cells = rows[row_idx]
            label = next((_clean(c["row_label"]) for c in cells if _clean(c["row_label"])), "")
            if not label:
                label = " / ".join(_clean(c["text"]) for c in cells if c["is_row_header"] and _clean(c["text"]))
            pairs = []
            for c in cells:
                value = _clean(c["text"])
                if c["is_row_header"] or not value:
                    continue
                col = _clean(c["col_label"]).replace(" | ", " ") or carried.get(c["col_idx"], "").replace(" | ", " ")
                col = col or f"column {c['col_idx'] + 1}"
                if len(col) > cfg.col_label_max:
                    col = col[: cfg.col_label_max - 1].rstrip() + "…"
                pairs.append(f"{col}: {value}")
            if label and label not in labels:
                labels.append(label)
            if label and pairs:
                lines.append(f"{label} | " + "; ".join(pairs))
            elif pairs:
                lines.append("; ".join(pairs))
            elif label:
                lines.append(label)
        return lines, labels


def _base_meta(kind: str, primary: list[U], text: str) -> dict[str, Any]:
    eligible, reason = is_eligible(kind, text)
    return {
        "chunker_version": CHUNKER_VERSION,
        "eligible": eligible,
        "eligible_reason": reason,
        "primary_unit_ids": [u.id for u in primary],
        "unit_kinds": dict(sorted(Counter(u.kind for u in primary).items())),
        "uncertain_units": [u.id for u in primary if u.uncertain],
        "pages": _pages(primary),
        "char_count": len(text),
    }


def _doc_line(doc: sqlite3.Row | None) -> str:
    if doc is None:
        return ""
    return f"Document: {doc['filename'] or doc['document_id']}"


def _section_line(section: list[str] | None) -> str:
    return "Section: " + " > ".join(section) if section else ""


def _draft_block(block: Block, attached: dict[str, list[U]], tables: _Tables, doc: sqlite3.Row | None,
                 printed: dict[int, str], cfg: ChunkConfig, order: tuple[Any, ...]) -> Draft:  # fmt: skip
    document_id = doc["document_id"] if doc is not None else None
    if block.kind == "table":
        return _draft_table(block, attached, tables, doc, cfg, order)

    primary, parts = _render_flow(block.units, attached)
    pages = _pages(primary)
    context = [_doc_line(doc), _section_line(block.section)]
    meta_extra: dict[str, Any] = {}
    context_unit_ids: list[str] = []
    if block.kind == "narrative":
        text = "\n\n".join(parts)
        context.append(_page_label(pages))
        if block.part[1] > 1:
            context.append(f"Part {block.part[0]} of {block.part[1]} of this section (split at paragraph boundaries).")
            meta_extra["part"] = {"index": block.part[0], "of": block.part[1]}
        if block.carried_headings:
            context_unit_ids = [h.id for h in block.carried_headings]
            meta_extra["carried_heading_unit_ids"] = context_unit_ids
        if block.heading_only:
            meta_extra["heading_only"] = True
        meta_extra["heading_unit_ids"] = [u.id for u in primary if u.kind == "heading"]
    elif block.kind == "figure":
        text = "\n".join(parts)
        context.append(_page_label(pages))
        figure = next((u for u in block.units if u.kind == "figure"), None)
        meta_extra["figure_unit_id"] = figure.id if figure else None
        captions = [_clean(u.text) for u in primary if u.kind == "caption" and _clean(u.text)]
        context.append("Figure / chart: caption, labels and values printed in the figure, in reading order.")
        meta_extra["captions"] = captions
    elif block.kind == "footnotes":
        text = "\n".join(parts)
        context.append(_page_label(pages))
        context.append("Footnotes printed at the foot of this page; the markers in the page text refer to them.")
    else:  # page_furniture
        text = "\n".join(_clean(u.text) for u in primary if _clean(u.text))
        label = printed.get(block.page_no) if block.page_no is not None else None
        context.append(_page_label(pages))
        context.append("Running page header / footer text (page furniture, not document content)."
                       + (f" Printed page label: {label}." if label else ""))  # fmt: skip
        meta_extra["printed_label"] = label
    meta = _base_meta(block.kind, primary, text) | meta_extra
    return Draft(block.kind, primary, text, context, block.section, order, document_id=document_id,
                 context_unit_ids=context_unit_ids, chain=block.chain, meta=meta)  # fmt: skip


def _draft_table(block: Block, attached: dict[str, list[U]], tables: _Tables, doc: sqlite3.Row | None,
                 cfg: ChunkConfig, order: tuple[Any, ...]) -> Draft:  # fmt: skip
    unit = next(u for u in block.units if u.kind == "table")
    lead = [u for u in block.units if u is not unit]
    row = tables.for_unit(unit)
    table_id = row["table_id"] if row is not None else unit.table_id
    logical_id = (row["logical_table_id"] if row is not None else None) or table_id
    primary_lead, lead_parts = _render_flow(lead, attached)
    extras = attached.get(unit.id, [])
    primary = [*primary_lead, unit, *extras]

    markdown = unit.text.strip() or ((row["markdown"] or "").strip() if row is not None else "")
    own_cols = tables.col_headers(table_id) if table_id else {}
    first = tables.by_id.get(logical_id) if logical_id and logical_id != table_id else None
    carried = tables.col_headers(logical_id) if first is not None else {}
    lines, row_labels = tables.linearise(table_id, carried, cfg) if table_id else ([], [])
    parts = list(lead_parts)
    if markdown:
        parts.append(markdown)
    parts += [r for r in (_render_unit(x) for x in extras) if r]
    if lines:
        parts.append(LINEARISED_MARKER + "\n" + "\n".join(lines))
    text = "\n\n".join(parts)

    pages = _pages(primary)
    title = _clean(row["title"]) if row is not None else ""
    scale = _clean(row["unit_scale"]) if row is not None else ""
    context = [_doc_line(doc), _section_line(block.section)]
    if title:
        context.append(f"Table: {title}")
    if scale:
        context.append(f"Unit scale: {scale}")
    context.append(_page_label(pages))
    if row is not None:
        context.append(f"Table size: {row['n_rows']} rows x {row['n_cols']} columns, {row['header_rows']} header row(s)")
    cells = tables.cells.get(table_id, []) if table_id else []
    meta = _base_meta("table", primary, text) | {
        "table_title": title or None,
        "unit_scale": scale or None,
        "n_rows": row["n_rows"] if row is not None else None,
        "n_cols": row["n_cols"] if row is not None else None,
        "header_rows": row["header_rows"] if row is not None else None,
        "col_headers": [own_cols[i] for i in sorted(own_cols)] or [carried[i] for i in sorted(carried)],
        "row_labels": row_labels,
        "cell_count": len(cells),
        "uncertain_cells": [c["cell_id"] for c in cells if c["uncertain"]],
        "continues_from": row["continues_from"] if row is not None else None,
        "continues_to": row["continues_to"] if row is not None else None,
        "lead_heading_unit_ids": [u.id for u in primary_lead if u.kind == "heading"],
        "carried_col_headers": [carried[i] for i in sorted(carried)],
    }
    if row is None:
        meta["warnings"] = ["table unit has no row in `tables`; chunked from the unit text only"]
    return Draft("table", primary, text, context, block.section, order,
                 document_id=doc["document_id"] if doc is not None else None, table_id=table_id,
                 logical_table_id=logical_id, chain=f"table:{logical_id}", meta=meta)  # fmt: skip


def _finish_table_fragments(drafts: list[Draft], tables: _Tables) -> None:
    """Fragment numbering, logical title, carried headers and sibling ids for continued tables."""
    groups: dict[str, list[Draft]] = defaultdict(list)
    for d in drafts:
        if d.kind == "table" and d.logical_table_id:
            groups[d.logical_table_id].append(d)
    for logical_id, group in groups.items():
        group.sort(key=lambda d: d.order)
        head = tables.by_id.get(logical_id)
        logical_title = _clean(head["title"]) if head is not None else ""
        logical_title = logical_title or next((d.meta.get("table_title") for d in group if d.meta.get("table_title")), "")
        head_draft = next((d for d in group if d.table_id == logical_id), group[0])
        pages = [p for d in group for p in d.meta["pages"]]
        for i, d in enumerate(group, 1):
            d.meta["fragment"] = {"index": i, "of": len(group)}
            d.meta["sibling_chunk_ids"] = [x.chunk_id for x in group]
            d.meta["logical_table_title"] = logical_title or None
            if len(group) == 1:
                continue
            named = f' "{logical_title}"' if logical_title else ""
            d.context_lines.append(
                f"Continued table: fragment {i} of {len(group)} of one logical table{named} printed across pages "
                + ", ".join(str(p) for p in sorted(set(pages))) + "."
            )
            if i > 1:
                carried = d.meta.get("carried_col_headers") or head_draft.meta.get("col_headers") or []
                if carried:
                    d.context_lines.append(
                        f"Column headers carried over from page {head_draft.meta['pages'][0] if head_draft.meta['pages'] else '?'}: "
                        + "; ".join(carried)
                    )
                if head_draft is not d:
                    head_unit = next((u.id for u in head_draft.primary if u.kind == "table"), None)
                    if head_unit and head_unit not in d.context_unit_ids:
                        d.context_unit_ids.append(head_unit)


def _email_drafts(conn: sqlite3.Connection, units: list[U]) -> list[Draft]:
    by_message: dict[str, list[U]] = defaultdict(list)
    for u in sorted(units, key=lambda x: (x.message_pk or "", x.seq, x.id)):
        by_message[u.message_pk or u.id].append(u)
    drafts: list[Draft] = []
    for key, group in by_message.items():
        m = conn.execute("SELECT * FROM email_messages WHERE message_pk = ?", (key,)).fetchone()
        text = "\n\n".join(u.text.strip() for u in group if u.text.strip())
        meta = _base_meta("email_message", group, text)
        context: list[str] = []
        email_id = None
        seq = 0
        if m is None:
            meta["warnings"] = ["no email_messages row for this unit; chronology unknown"]
            context.append("Email message (position in the conversation unknown).")
        else:
            email_id, seq = m["email_id"], m["seq"]
            total = conn.execute("SELECT COUNT(*) FROM email_messages WHERE email_id = ?", (email_id,)).fetchone()[0]
            later = [r[0] for r in conn.execute(
                "SELECT message_pk FROM email_messages WHERE email_id = ? AND seq > ? ORDER BY seq", (email_id, seq))]  # fmt: skip
            if m["is_latest"]:
                standing = "This is the LATEST message; where messages conflict, it supersedes the earlier ones."
            else:
                standing = (f"This is an EARLIER message; {len(later)} later message(s) follow and supersede it"
                            " where they conflict.")  # fmt: skip
            context += [
                f"Email conversation: message {seq} of {total} in chronological order (1 = oldest). {standing}",
                f"From: {m['sender'] or 'unknown'}",
                f"To: {m['recipients'] or 'unknown'}",
                f"Sent: {m['sent_raw'] or 'unknown'} (UTC {m['sent_utc'] or 'unknown'})",
                f"Subject: {m['subject'] or ''}",
            ]
            meta["email"] = {
                "message_pk": key, "seq": seq, "of": total, "is_latest": bool(m["is_latest"]),
                "sender": m["sender"], "recipients": m["recipients"], "sent_raw": m["sent_raw"],
                "sent_utc": m["sent_utc"], "subject": m["subject"], "superseded_by": later,
            }  # fmt: skip
        drafts.append(Draft("email_message", group, text, context, None, (0, "", seq, key), email_id=email_id, meta=meta))
    return drafts


# --------------------------------------------------------------------------- build, persist, verify


def build_drafts(conn: sqlite3.Connection, source_id: str, cfg: ChunkConfig) -> tuple[list[Draft], list[dict[str, Any]]]:
    """Pure read: every chunk the source should have, plus units that could not be chunked."""
    units = _load_units(conn, source_id)
    failures: list[dict[str, Any]] = []
    drafts: list[Draft] = []

    emails = [u for u in units if u.kind == "email_message" or (u.message_pk and not u.document_id)]
    email_ids = {u.id for u in emails}
    try:
        drafts += _email_drafts(conn, emails)
    except Exception as exc:  # noqa: BLE001 - recorded per unit below
        failures += [{"unit_id": u.id, "code": "chunk_error", "message": f"email chunking failed: {type(exc).__name__}: {exc}"}
                     for u in emails]  # fmt: skip

    tables = _Tables(conn, source_id)
    docs = {r["document_id"]: r for r in conn.execute("SELECT document_id, filename, part_index FROM documents WHERE source_id = ?", (source_id,))}  # fmt: skip
    by_doc: dict[str | None, list[U]] = defaultdict(list)
    for u in units:
        if u.id not in email_ids:
            by_doc[u.document_id].append(u)
    for doc_id in sorted(by_doc, key=lambda d: (docs[d]["part_index"] if d in docs else 10**9, d or "")):
        doc_units = by_doc[doc_id]
        doc = docs.get(doc_id) if doc_id else None
        doc_rank = (1, doc["part_index"] if doc is not None else 10**9, doc_id or "")
        printed = {r["page_no"]: r["printed_label"] for r in conn.execute(
            "SELECT page_no, printed_label FROM pages WHERE document_id = ?", (doc_id,))} if doc_id else {}  # fmt: skip
        try:
            attached = _resolve_attachments(doc_units)
            blocks = _document_blocks(doc_units, attached, cfg)
        except Exception as exc:  # noqa: BLE001
            failures += [{"unit_id": u.id, "code": "chunk_error", "page_no": u.page_no, "document_id": doc_id,
                          "message": f"document flow could not be built: {type(exc).__name__}: {exc}"} for u in doc_units]  # fmt: skip
            continue
        for block in blocks:
            order = (*doc_rank, *block.units[0].pos)
            try:
                draft = _draft_block(block, attached, tables, doc, printed, cfg, order)
                if draft.chain:
                    draft.chain = f"{doc_id}:{draft.chain}"
                drafts.append(draft)
            except Exception as exc:  # noqa: BLE001
                members = [x for u in block.units for x in (u, *attached.get(u.id, []))]
                failures += [{"unit_id": u.id, "code": "chunk_error", "page_no": u.page_no, "document_id": doc_id,
                              "message": f"{block.kind} chunk could not be built: {type(exc).__name__}: {exc}"}
                             for u in members]  # fmt: skip

    # every unit exactly once
    owner: dict[str, int] = {}
    for d in drafts:
        for u in d.primary:
            owner[u.id] = owner.get(u.id, 0) + 1
    failed_ids = {f["unit_id"] for f in failures}
    for u in units:
        n = owner.get(u.id, 0)
        if n == 0 and u.id not in failed_ids:
            failures.append({"unit_id": u.id, "code": "unit_not_chunked", "page_no": u.page_no,
                             "document_id": u.document_id, "message": f"{u.kind} unit was not assigned to any chunk"})  # fmt: skip
        elif n > 1:
            raise RuntimeError(f"chunker bug: unit {u.id} assigned to {n} chunks")

    drafts.sort(key=lambda d: d.order)
    for d in drafts:
        d.chunk_id = ids.chunk_id(source_id, d.primary[0].revision, [u.id for u in d.primary])
    chains: dict[str, list[Draft]] = defaultdict(list)
    for d in drafts:
        if d.chain:
            chains[d.chain].append(d)
    for chain in chains.values():
        for a, b in itertools.pairwise(chain):
            a.next_id, b.prev_id = b.chunk_id, a.chunk_id
    _finish_table_fragments(drafts, tables)
    return drafts, failures


def _delete_in(conn: sqlite3.Connection, sql: str, values: list[str]) -> None:
    for i in range(0, len(values), 400):
        batch = values[i : i + 400]
        conn.execute(sql.format(marks=",".join("?" * len(batch))), batch)


def _persist(conn: sqlite3.Connection, source_id: str, drafts: list[Draft]) -> dict[str, int]:
    rows = []
    for seq, d in enumerate(drafts, 1):
        context = d.context_text
        rows.append({
            "chunk_id": d.chunk_id, "source_id": source_id, "document_id": d.document_id, "email_id": d.email_id,
            "revision_id": d.primary[0].revision, "kind": d.kind, "seq": seq, "text": d.text, "context_text": context,
            "section_path": db.j(d.section) if d.section is not None else None,
            "page_start": d.meta["pages"][0] if d.meta["pages"] else None,
            "page_end": d.meta["pages"][-1] if d.meta["pages"] else None,
            "table_id": d.table_id, "logical_table_id": d.logical_table_id, "prev_chunk_id": d.prev_id,
            "next_chunk_id": d.next_id, "content_sha256": content_sha256(d.text, context), "meta_json": db.j(d.meta),
        })  # fmt: skip
    new = {r["chunk_id"]: r["content_sha256"] for r in rows}
    with db.transaction(conn):
        old = {r[0]: r[1] for r in conn.execute("SELECT chunk_id, content_sha256 FROM chunks WHERE source_id = ?", (source_id,))}
        removed = sorted(set(old) - set(new))
        changed = sorted(c for c in new if c in old and old[c] != new[c])
        invalid = removed + changed
        if invalid:
            _delete_in(conn, "DELETE FROM chunk_fts WHERE chunk_id IN ({marks})", invalid)
            _delete_in(conn, "DELETE FROM chunk_vectors WHERE chunk_id IN ({marks})", invalid)
        conn.execute("DELETE FROM chunk_units WHERE chunk_id IN (SELECT chunk_id FROM chunks WHERE source_id = ?)", (source_id,))
        conn.execute("DELETE FROM chunk_units WHERE unit_id IN (SELECT unit_id FROM units WHERE source_id = ?)", (source_id,))
        if removed:
            _delete_in(conn, "DELETE FROM chunks WHERE chunk_id IN ({marks})", removed)
        for r in rows:
            db.upsert(conn, "chunks", r, "chunk_id")
        for d in drafts:
            primary_ids = {u.id for u in d.primary}
            conn.executemany("INSERT INTO chunk_units (chunk_id, unit_id, role) VALUES (?, ?, 'primary')",
                             [(d.chunk_id, u.id) for u in d.primary])  # fmt: skip
            conn.executemany("INSERT OR IGNORE INTO chunk_units (chunk_id, unit_id, role) VALUES (?, ?, 'context')",
                             [(d.chunk_id, uid) for uid in d.context_unit_ids if uid not in primary_ids])  # fmt: skip
    return {"created": len(set(new) - set(old)), "changed": len(changed), "removed": len(removed),
            "unchanged": len(new) - len(set(new) - set(old)) - len(changed)}  # fmt: skip


def verify_chunks(conn: sqlite3.Connection, source_id: str) -> dict[str, Any]:
    """Re-read the committed rows and check every chunking invariant. Nothing here is from memory."""
    one = lambda sql: conn.execute(sql, {"s": source_id}).fetchone()[0]
    col = lambda sql: [r[0] for r in conn.execute(sql, {"s": source_id})]
    out: dict[str, Any] = {
        "units": one("SELECT COUNT(*) FROM units WHERE source_id = :s"),
        "chunks": one("SELECT COUNT(*) FROM chunks WHERE source_id = :s"),
        "primary_links": one("SELECT COUNT(*) FROM chunk_units cu JOIN chunks c USING (chunk_id)"
                             " WHERE c.source_id = :s AND cu.role = 'primary'"),
        "context_links": one("SELECT COUNT(*) FROM chunk_units cu JOIN chunks c USING (chunk_id)"
                             " WHERE c.source_id = :s AND cu.role = 'context'"),
        "units_without_primary_chunk": col(
            "SELECT u.unit_id FROM units u LEFT JOIN chunk_units cu ON cu.unit_id = u.unit_id AND cu.role = 'primary'"
            " WHERE u.source_id = :s AND cu.unit_id IS NULL ORDER BY u.unit_id"),
        "units_with_several_primary_chunks": col(
            "SELECT cu.unit_id FROM chunk_units cu JOIN units u USING (unit_id) WHERE u.source_id = :s"
            " AND cu.role = 'primary' GROUP BY cu.unit_id HAVING COUNT(*) > 1"),
        "chunks_without_primary_unit": col(
            "SELECT c.chunk_id FROM chunks c WHERE c.source_id = :s AND NOT EXISTS (SELECT 1 FROM chunk_units cu"
            " WHERE cu.chunk_id = c.chunk_id AND cu.role = 'primary') ORDER BY c.chunk_id"),
        "links_across_sources": col(
            "SELECT cu.chunk_id || ' -> ' || cu.unit_id FROM chunk_units cu JOIN chunks c USING (chunk_id)"
            " JOIN units u USING (unit_id) WHERE (c.source_id = :s OR u.source_id = :s) AND c.source_id <> u.source_id"),
        "dangling_neighbours": col(
            "SELECT c.chunk_id FROM chunks c WHERE c.source_id = :s AND ((c.prev_chunk_id IS NOT NULL AND"
            " c.prev_chunk_id NOT IN (SELECT chunk_id FROM chunks)) OR (c.next_chunk_id IS NOT NULL AND"
            " c.next_chunk_id NOT IN (SELECT chunk_id FROM chunks)))"),
    }  # fmt: skip
    bad_hash, bad_id, bad_members = [], [], []
    linked: dict[str, set[str]] = defaultdict(set)
    for r in conn.execute("SELECT cu.chunk_id, cu.unit_id FROM chunk_units cu JOIN chunks c USING (chunk_id)"
                          " WHERE c.source_id = ? AND cu.role = 'primary'", (source_id,)):  # fmt: skip
        linked[r[0]].add(r[1])
    by_kind: Counter[str] = Counter()
    eligible = 0
    for c in conn.execute("SELECT chunk_id, kind, revision_id, text, context_text, content_sha256, meta_json FROM chunks"
                          " WHERE source_id = ?", (source_id,)):  # fmt: skip
        meta = db.unj(c["meta_json"], {})
        by_kind[c["kind"]] += 1
        eligible += bool(meta.get("eligible"))
        if content_sha256(c["text"], c["context_text"]) != c["content_sha256"]:
            bad_hash.append(c["chunk_id"])
        primary = meta.get("primary_unit_ids") or []
        if ids.chunk_id(source_id, c["revision_id"], primary) != c["chunk_id"]:
            bad_id.append(c["chunk_id"])
        if set(primary) != linked.get(c["chunk_id"], set()):
            bad_members.append(c["chunk_id"])
    out.update(content_hash_mismatch=bad_hash, chunk_id_mismatch=bad_id, primary_list_mismatch=bad_members,
               by_kind=dict(sorted(by_kind.items())), eligible=eligible, ineligible=out["chunks"] - eligible)  # fmt: skip
    problems = [f"{k}: {len(v)} (e.g. {v[0]})" for k, v in out.items() if isinstance(v, list) and v]
    if out["units"] != out["primary_links"]:
        problems.append(f"units ({out['units']}) and primary chunk links ({out['primary_links']}) differ")
    out["problems"] = problems
    out["ok"] = not problems
    return out


def chunk_source(conn: sqlite3.Connection, source_id: str, *, run_id: str | None = None,
                 config: ChunkConfig | None = None) -> ChunkResult:  # fmt: skip
    """Build and atomically replace the chunks of one source, then verify by re-reading the database."""
    cfg = config or ChunkConfig.from_env()
    result = ChunkResult(source_id=source_id)
    with receipts.stage(conn, "chunk", run_id=run_id, source_id=source_id) as r:
        r.detail["config"] = {"soft_chars": cfg.soft_chars, "hard_factor": cfg.hard_factor,
                              "min_tail_chars": cfg.min_tail_chars, "chunker_version": CHUNKER_VERSION}  # fmt: skip
        r.detail["rerun_rule"] = ("chunks replaced in one transaction; index entries of removed or changed chunks"
                                  " deleted in the same transaction (census then reports them missing)")  # fmt: skip
        if conn.execute("SELECT 1 FROM sources WHERE source_id = ?", (source_id,)).fetchone() is None:
            raise ValueError(f"source {source_id} not found")
        drafts, failures = build_drafts(conn, source_id, cfg)
        changes = _persist(conn, source_id, drafts)
        check = verify_chunks(conn, source_id)  # after commit, from the database
        known = {f["unit_id"] for f in failures}
        for unit_id in check["units_without_primary_chunk"]:
            if unit_id not in known:
                failures.append({"unit_id": unit_id, "code": "unit_not_chunked",
                                 "message": "unit has no primary chunk after commit"})  # fmt: skip
        for f in failures:
            receipts.record_failure(conn, stage="chunk", code=f["code"], message=f["message"], run_id=run_id,
                                    source_id=source_id, document_id=f.get("document_id"), page_no=f.get("page_no"),
                                    unit_id=f["unit_id"])  # fmt: skip
        problems = list(check["problems"])
        if check["units"] == 0:
            problems.append("source has no units to chunk")
        if failures:
            problems.insert(0, f"{len(failures)} unit(s) could not be chunked (e.g. {failures[0]['unit_id']})")
        result.units, result.chunks = check["units"], check["chunks"]
        result.primary_links, result.context_links = check["primary_links"], check["context_links"]
        result.by_kind, result.eligible, result.ineligible = check["by_kind"], check["eligible"], check["ineligible"]
        result.created, result.changed = changes["created"], changes["changed"]
        result.unchanged, result.removed = changes["unchanged"], changes["removed"]
        result.failures, result.problems = failures, problems
        r.counts.update(units=check["units"], chunks=check["chunks"], primary_links=check["primary_links"],
                        context_links=check["context_links"], eligible=check["eligible"],
                        ineligible=check["ineligible"], units_failed=len(failures), **changes,
                        **{f"chunks_{k}": v for k, v in check["by_kind"].items()})  # fmt: skip
        r.detail["verification"] = {k: (v[:50] if isinstance(v, list) else v) for k, v in check.items()}
        r.detail["failed_unit_ids"] = [f["unit_id"] for f in failures][:500]
        if problems:
            result.status = r.status = "failed"
            r.error = "; ".join(problems[:6])
    return result
