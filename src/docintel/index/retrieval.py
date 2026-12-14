"""Hybrid retrieval over the persisted index, and exact table-cell lookup.

`retrieve`: FTS5 BM25 and cosine similarity over the stored vectors each produce a ranking; the two
are fused with reciprocal rank fusion (score = sum of 1 / (RRF_K + rank)); the top `k` are returned
and then expanded - a hit on one fragment of a table that continues across pages brings in the
other fragments, and (optionally) a split section brings in its neighbouring part. Expansions and
force-included email messages are marked by `origin` and do not displace ranked hits.

Everything is read from the database on every call; nothing is kept in process memory except the
embedding model.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from .. import db
from ..config import get_settings
from . import embed as emb

RRF_K = 60
_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)  # what the unicode61 tokenizer keeps: letters and digits
_GROUPED = re.compile(r"^\d{1,3}(,\d{3})+(\.\d+)?$")
_PLAIN = re.compile(r"^\d{4,}(\.\d+)?$")
_STOPWORDS = frozenset(
    ["a", "an", "and", "are", "as", "at", "be", "been", "by", "did", "do", "does", "for", "from", "had", "has", "have", "how", "in", "into", "is", "it", "its", "of", "on", "or", "per", "that", "the", "their", "then", "there", "these", "this", "those", "to", "was", "were", "what", "when", "where", "which", "who", "whom", "why", "will", "with", "would"]
)


@dataclass
class Evidence:
    chunk_id: str
    source_id: str
    kind: str
    text: str
    context_text: str
    page_start: int | None
    page_end: int | None
    document_id: str | None
    email_id: str | None
    table_id: str | None
    logical_table_id: str | None
    section_path: list[str]
    scores: dict[str, Any] = field(default_factory=dict)  # bm25, bm25_rank, vector, vector_rank, fused
    meta: dict[str, Any] = field(default_factory=dict)  # chunk meta_json (incl. meta["email"] chronology)
    units: list[dict[str, Any]] = field(default_factory=list)  # unit_id, role, kind, page_no, bbox, uncertain
    rank: int | None = None  # position among the ranked hits; None for expansions
    origin: str = "hit"  # hit | table_sibling | neighbour | email_forced
    expanded_from: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- lexical query


def build_match_query(text: str) -> str:
    """A safe FTS5 MATCH expression for free text: each whitespace-separated term becomes a quoted
    phrase of the tokens unicode61 would produce, and the phrases are OR-ed.

    unicode61 splits on everything that is not a letter or digit, so "28,873" is stored as the
    adjacent tokens 28 873 and "2024-25" as 2024 25. Quoting the term as a phrase ("28 873",
    "2024 25") therefore matches the number or period exactly as printed, never its parts
    scattered around the chunk. A number typed without separators also searches its
    comma-grouped form and vice versa. Only letters and digits ever reach the expression, so
    quotes, parentheses and FTS operators in user text cannot change its structure.
    """
    phrases: list[str] = []
    stop: list[str] = []

    def add(target: list[str], tokens: list[str]) -> None:
        phrase = '"' + " ".join(tokens) + '"'
        if phrase not in phrases and phrase not in stop:
            target.append(phrase)

    for raw in text.split():
        tokens = [t.lower() for t in _TOKEN.findall(raw)]
        if not tokens:
            continue
        if len(tokens) == 1 and tokens[0] in _STOPWORDS:
            add(stop, tokens)
            continue
        add(phrases, tokens)
        bare = raw.strip("()[]{}<>\"'“”‘’.;:!?£$€%+-")
        if _GROUPED.match(bare):
            add(phrases, _TOKEN.findall(bare.replace(",", "")))
        elif _PLAIN.match(bare) and not (len(bare) == 4 and 1900 <= int(bare) <= 2100):  # a year is not grouped
            whole, _, frac = bare.partition(".")
            add(phrases, _TOKEN.findall(f"{int(whole):,}" + (f".{frac}" if frac else "")))
    return " OR ".join(phrases or stop)


# --------------------------------------------------------------------------- shared loading


def _filters(source_id: str | None, kinds: Sequence[str] | None, page_from: int | None, page_to: int | None,
             include_ineligible: bool) -> tuple[str, list[Any]]:  # fmt: skip
    where, args = ["1=1"], []
    if source_id is not None:
        where.append("c.source_id = ?")
        args.append(source_id)
    if kinds:
        where.append(f"c.kind IN ({','.join('?' * len(kinds))})")
        args += list(kinds)
    if page_from is not None:
        where.append("c.page_end >= ?")
        args.append(page_from)
    if page_to is not None:
        where.append("c.page_start <= ?")
        args.append(page_to)
    if not include_ineligible:
        where.append("COALESCE(json_extract(c.meta_json, '$.eligible'), 1) = 1")
    return " AND ".join(where), args


def load_evidence(conn: sqlite3.Connection, chunk_ids: Iterable[str]) -> dict[str, Evidence]:
    """Evidence objects (without scores) for stored chunks, with their units and bounding boxes."""
    wanted = list(dict.fromkeys(chunk_ids))
    out: dict[str, Evidence] = {}
    for i in range(0, len(wanted), 400):
        batch = wanted[i : i + 400]
        marks = ",".join("?" * len(batch))
        for c in conn.execute(f"SELECT * FROM chunks WHERE chunk_id IN ({marks})", batch):
            out[c["chunk_id"]] = Evidence(
                chunk_id=c["chunk_id"], source_id=c["source_id"], kind=c["kind"], text=c["text"],
                context_text=c["context_text"] or "", page_start=c["page_start"], page_end=c["page_end"],
                document_id=c["document_id"], email_id=c["email_id"], table_id=c["table_id"],
                logical_table_id=c["logical_table_id"], section_path=db.unj(c["section_path"], []) or [],
                meta=db.unj(c["meta_json"], {}) or {},
            )  # fmt: skip
        for u in conn.execute(
            "SELECT cu.chunk_id, cu.role, u.unit_id, u.kind, u.page_no, u.bbox, u.uncertain FROM chunk_units cu"
            f" JOIN units u USING (unit_id) WHERE cu.chunk_id IN ({marks}) ORDER BY u.page_no, u.seq, u.unit_id",
            batch,
        ):
            if u["chunk_id"] in out:
                out[u["chunk_id"]].units.append({
                    "unit_id": u["unit_id"], "role": u["role"], "kind": u["kind"], "page_no": u["page_no"],
                    "bbox": db.unj(u["bbox"]), "uncertain": bool(u["uncertain"]),
                })  # fmt: skip
    for ev in out.values():
        order = {uid: n for n, uid in enumerate(ev.meta.get("primary_unit_ids") or [])}
        ev.units.sort(key=lambda x: (x["role"] != "primary", order.get(x["unit_id"], len(order))))
    return out


# --------------------------------------------------------------------------- retrieve


def _lexical(conn: sqlite3.Connection, query: str, where: str, args: list[Any], limit: int) -> list[tuple[str, float]]:
    match = build_match_query(query)
    if not match:
        return []
    rows = conn.execute(
        "SELECT chunk_fts.chunk_id AS chunk_id, bm25(chunk_fts, 0.0, 1.0, 0.5) AS score FROM chunk_fts"
        f" JOIN chunks c ON c.chunk_id = chunk_fts.chunk_id WHERE chunk_fts MATCH ? AND {where}"
        " ORDER BY score, chunk_fts.chunk_id LIMIT ?",
        [match, *args, limit],
    ).fetchall()
    return [(r["chunk_id"], float(r["score"])) for r in rows]


def _semantic(conn: sqlite3.Connection, query: str, where: str, args: list[Any], limit: int,
              embedder: emb.Embedder) -> list[tuple[str, float]]:  # fmt: skip
    rows = conn.execute(
        "SELECT v.chunk_id, v.vector, v.dim FROM chunk_vectors v JOIN chunks c ON c.chunk_id = v.chunk_id"
        f" WHERE v.model = ? AND v.content_sha256 = c.content_sha256 AND v.dim = ? AND {where}",
        [embedder.name, embedder.dim, *args],
    ).fetchall()
    if not rows:
        return []
    matrix = np.vstack([emb.from_blob(r["vector"], r["dim"]) for r in rows])
    sims = matrix @ embedder.embed_query(query)
    top = np.argsort(-sims, kind="stable")[:limit]
    return [(rows[i]["chunk_id"], float(sims[i])) for i in top]


def retrieve(
    conn: sqlite3.Connection,
    query: str,
    *,
    source_id: str | None,
    k: int = 12,
    kinds: Sequence[str] | None = None,
    page_from: int | None = None,
    page_to: int | None = None,
    include_email: bool = False,
    expand_tables: bool = True,
    expand_neighbours: bool = False,
    include_ineligible: bool = False,
    mode: str = "hybrid",
    candidates: int | None = None,
    embedder: emb.Embedder | None = None,
) -> list[Evidence]:
    """Ranked evidence for a question.

    source_id=None searches every source. `kinds` and the page range filter the ranked hits.
    `include_email=True` appends every email-message chunk of the searched source(s) that was not
    already a hit, in chronological order (origin 'email_forced'), because questions usually depend
    on the instructions in the email. `mode` is 'hybrid' (default), 'lexical' or 'semantic'. If the
    embedding model cannot be loaded in hybrid mode the lexical ranking is returned alone and every
    Evidence says so in `scores["semantic"]`. Vectors that are stale or from another model are
    never used.
    """
    if mode not in ("hybrid", "lexical", "semantic"):
        raise ValueError("mode must be hybrid, lexical or semantic")
    limit = candidates or max(4 * k, 40)
    where, args = _filters(source_id, kinds, page_from, page_to, include_ineligible)
    lexical = _lexical(conn, query, where, args, limit) if mode != "semantic" else []
    semantic: list[tuple[str, float]] = []
    semantic_note = "not used" if mode == "lexical" else "ok"
    if mode != "lexical":
        try:
            embedder = embedder or emb.get_embedder(get_settings().embed_model)
            semantic = _semantic(conn, query, where, args, limit, embedder)
        except Exception as exc:
            if mode == "semantic":
                raise
            semantic_note = f"unavailable: {type(exc).__name__}: {exc}"

    scores: dict[str, dict[str, Any]] = {}
    for rank, (cid, score) in enumerate(lexical, 1):
        scores.setdefault(cid, {})["bm25"], scores[cid]["bm25_rank"] = score, rank
    for rank, (cid, score) in enumerate(semantic, 1):
        scores.setdefault(cid, {})["vector"], scores[cid]["vector_rank"] = score, rank
    for s in scores.values():
        s["fused"] = sum(1.0 / (RRF_K + s[key]) for key in ("bm25_rank", "vector_rank") if s.get(key))
    ranked = sorted(scores, key=lambda c: (-scores[c]["fused"], scores[c].get("bm25_rank") or 10**9, c))[: max(k, 0)]

    def blank(note: str = "") -> dict[str, Any]:
        return {"bm25": None, "bm25_rank": None, "vector": None, "vector_rank": None, "fused": None,
                "semantic": semantic_note, "note": note}  # fmt: skip

    hits = load_evidence(conn, ranked)
    extra_ids: list[tuple[str, str, str | None]] = []  # (chunk_id, origin, expanded_from)
    for cid in ranked:
        ev = hits.get(cid)
        if ev is None:
            continue
        if expand_tables and ev.kind == "table":
            extra_ids += [(s, "table_sibling", cid) for s in ev.meta.get("sibling_chunk_ids") or [] if s != cid]
        if expand_neighbours:
            row = conn.execute("SELECT prev_chunk_id, next_chunk_id FROM chunks WHERE chunk_id = ?", (cid,)).fetchone()
            extra_ids += [(n, "neighbour", cid) for n in (row["prev_chunk_id"], row["next_chunk_id"]) if n]
    if include_email:
        sources = [source_id] if source_id is not None else list(dict.fromkeys(ev.source_id for ev in hits.values()))
        for sid in sources:
            extra_ids += [(r[0], "email_forced", None) for r in conn.execute(
                "SELECT chunk_id FROM chunks WHERE source_id = ? AND kind = 'email_message' ORDER BY seq", (sid,))]  # fmt: skip
    extras = load_evidence(conn, [x[0] for x in extra_ids if x[0] not in hits])

    out: list[Evidence] = []
    seen: set[str] = set()
    for rank, cid in enumerate(ranked, 1):
        ev = hits.get(cid)
        if ev is None:
            continue
        ev.rank, ev.scores = rank, blank() | scores[cid]
        out.append(ev)
        seen.add(cid)
        for xid, origin, parent in extra_ids:
            if parent == cid and xid in extras and xid not in seen:
                x = extras[xid]
                x.origin, x.expanded_from, x.scores = origin, cid, blank(f"added with {cid}") | scores.get(xid, {})
                out.append(x)
                seen.add(xid)
    for xid, origin, _ in extra_ids:
        if origin == "email_forced" and xid in extras and xid not in seen:
            x = extras[xid]
            x.origin, x.scores = origin, blank("email message always included") | scores.get(xid, {})
            out.append(x)
            seen.add(xid)
    return out


# --------------------------------------------------------------------------- exact cell lookup


def normalise_label(s: str | None) -> str:
    """Lower-case, punctuation and whitespace collapsed to single spaces ('2024-25' -> '2024 25')."""
    return " ".join(t.lower() for t in _TOKEN.findall(s or ""))


def _terms(value: str | Sequence[str] | None) -> list[str]:
    if value is None:
        return []
    items = [value] if isinstance(value, str) else list(value)
    return [t for t in (normalise_label(x) for x in items) if t]


def _has(label: str, term: str) -> bool:
    """`term` occurs in `label` starting at a word boundary (so 'asset' finds 'assets', '25' does not find '2025')."""
    return f" {term}" in f" {label}"


def find_cells(
    conn: sqlite3.Connection,
    source_id: str,
    *,
    row_terms: str | Sequence[str] | None,
    col_terms: str | Sequence[str] | None = None,
    page: int | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Exact structured lookup of table body cells.

    Every term in `row_terms` must occur in the cell's row label and every term in `col_terms` in
    its column label, compared case-, whitespace- and punctuation-insensitively. A cell of a
    continuation fragment that has no column label of its own takes the label of the same column in
    the first fragment of its logical table (`col_label_carried_from` names that table). Column-header and
    row-header cells are not returned (they are the labels). Cells whose row label equals the row
    terms exactly come first, then page / table / row / column order.
    """
    rows_t, cols_t = _terms(row_terms), _terms(col_terms)
    if not rows_t and not cols_t:
        raise ValueError("give at least one row term or column term")
    sql = (
        "SELECT c.cell_id, c.table_id, c.row_idx, c.col_idx, c.text, c.numeric_value, c.row_label, c.col_label,"
        " c.bbox, c.uncertain, t.title, t.unit_scale, t.page_no, t.document_id, t.logical_table_id, t.unit_id"
        " FROM table_cells c JOIN tables t USING (table_id) JOIN documents d ON d.document_id = t.document_id"
        " WHERE d.source_id = ? AND c.is_col_header = 0 AND c.is_row_header = 0"
    )
    args: list[Any] = [source_id]
    if page is not None:
        sql += " AND t.page_no = ?"
        args.append(page)
    sql += " ORDER BY t.page_no, c.table_id, c.row_idx, c.col_idx"
    owner = {r["table_id"]: r["chunk_id"] for r in conn.execute(
        "SELECT table_id, chunk_id FROM chunks WHERE source_id = ? AND table_id IS NOT NULL", (source_id,))}  # fmt: skip
    carried: dict[str, dict[int, str]] = {}

    def head_labels(logical_id: str) -> dict[int, str]:
        """Column labels of the first fragment of a continued table, by column index."""
        if logical_id not in carried:
            carried[logical_id] = {}
            for h in conn.execute(
                "SELECT col_idx, col_label FROM table_cells WHERE table_id = ? AND col_label IS NOT NULL"
                " AND TRIM(col_label) <> '' ORDER BY is_col_header, row_idx",
                (logical_id,),
            ):
                carried[logical_id].setdefault(h["col_idx"], h["col_label"])
        return carried[logical_id]

    exact_row = " ".join(rows_t)
    found: list[tuple[int, dict[str, Any]]] = []
    for r in conn.execute(sql, args):
        col_text, carried_from = r["col_label"], None
        if not (col_text or "").strip() and r["logical_table_id"] and r["logical_table_id"] != r["table_id"]:
            col_text = head_labels(r["logical_table_id"]).get(r["col_idx"])
            carried_from = r["logical_table_id"] if col_text else None
        row_label, col_label = normalise_label(r["row_label"]), normalise_label(col_text)
        if not all(_has(row_label, t) for t in rows_t) or not all(_has(col_label, t) for t in cols_t):
            continue
        exact = bool(rows_t) and row_label == exact_row
        found.append((0 if exact else 1, {
            "cell_id": r["cell_id"], "table_id": r["table_id"], "logical_table_id": r["logical_table_id"],
            "chunk_id": owner.get(r["table_id"]), "document_id": r["document_id"], "page": r["page_no"],
            "row_idx": r["row_idx"], "col_idx": r["col_idx"], "row_label": r["row_label"], "col_label": col_text,
            "col_label_carried_from": carried_from,
            "text": r["text"], "numeric_value": r["numeric_value"], "table_title": r["title"],
            "unit_scale": r["unit_scale"], "bbox": db.unj(r["bbox"]), "uncertain": bool(r["uncertain"]),
            "table_unit_id": r["unit_id"], "row_label_exact": exact,
        }))  # fmt: skip
    found.sort(key=lambda x: x[0])
    return [cell for _, cell in found[: max(limit, 0)]]
