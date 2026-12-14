"""Read-only queries behind the web screens. Everything here reads what is stored; nothing is
inferred. A stage is reported as done only when a receipt (or the rows themselves) say so."""

from __future__ import annotations

import json
import math
import re
import sqlite3
from typing import Any
from urllib.parse import urlencode

STAGES = ("intake", "scan", "extract", "chunk", "store_verify", "index")
PER_DOCUMENT_STAGES = ("scan", "extract")
_SEVERITY = {"failed": 4, "held": 3, "not_run": 2, "ok": 1, "skipped": 0}


# --------------------------------------------------------------------------- small helpers


def jload(value: Any, default: Any = None) -> Any:
    """Parse stored JSON without ever raising: bad or missing JSON becomes `default`."""
    if value is None or value == "":
        return default
    if not isinstance(value, str | bytes | bytearray):
        return value
    try:
        return json.loads(value)
    except (ValueError, TypeError):
        return default


def as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list | tuple):
        return list(value)
    return [value]


def as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def rows(conn: sqlite3.Connection, sql: str, args: Any = ()) -> list[dict[str, Any]]:
    return [dict(r) for r in conn.execute(sql, args)]


def one(conn: sqlite3.Connection, sql: str, args: Any = ()) -> dict[str, Any] | None:
    r = conn.execute(sql, args).fetchone()
    return dict(r) if r is not None else None


def scalar(conn: sqlite3.Connection, sql: str, args: Any = ()) -> Any:
    r = conn.execute(sql, args).fetchone()
    return r[0] if r is not None else None


def safe_filename(name: str | None, fallback: str) -> str:
    """A download name with no path, control or shell-hostile characters."""
    base = (name or "").replace("\\", "/").rsplit("/", 1)[-1]
    base = re.sub(r"[^\w.\- ()]+", "_", base, flags=re.ASCII).strip(". ")
    return base[:150] or fallback


def slug(value: Any) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", str(value or "")).strip("-")


# --------------------------------------------------------------------------- inbox


def list_sources(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    out = rows(
        conn,
        "SELECT s.source_id, s.channel, s.sha256, s.size_bytes, s.received_at, s.delivery_count,"
        " s.last_delivered_at, e.subject, e.from_addr, e.date_utc"
        " FROM sources s LEFT JOIN emails e ON e.source_id = s.source_id ORDER BY s.received_at DESC",
    )
    for s in out:
        sid = s["source_id"]
        s["documents"] = rows(
            conn,
            "SELECT document_id, filename, content_type, size_bytes, status, status_reason, page_count"
            " FROM documents WHERE source_id = ? ORDER BY part_index",
            (sid,),
        )
        s["run"] = latest_run(conn, sid)
        s["messages"] = scalar(
            conn,
            "SELECT COUNT(*) FROM email_messages m JOIN emails e USING (email_id) WHERE e.source_id = ?",
            (sid,),
        )
        s["answers"] = scalar(conn, "SELECT COUNT(*) FROM answers WHERE source_id = ?", (sid,))
        s["failures"] = scalar(conn, "SELECT COUNT(*) FROM failures WHERE source_id = ?", (sid,))
    return out


def orphan_runs(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Runs that never produced a stored source (e.g. intake rejected the message)."""
    out = rows(conn, "SELECT * FROM runs WHERE source_id IS NULL ORDER BY started_at DESC LIMIT 20")
    for r in out:
        r["config"] = as_dict(jload(r.get("config_json"), {}))
        r["receipts"] = receipts_for(conn, run_id=r["run_id"])
    return out


def latest_run(conn: sqlite3.Connection, source_id: str) -> dict[str, Any] | None:
    r = one(conn, "SELECT * FROM runs WHERE source_id = ? ORDER BY started_at DESC LIMIT 1", (source_id,))
    if r:
        r["config"] = as_dict(jload(r.get("config_json"), {}))
        r["outcome"] = as_dict(r["config"].get("outcome"))
    return r


def source_ids(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    return rows(
        conn,
        "SELECT s.source_id, e.subject, s.received_at FROM sources s LEFT JOIN emails e"
        " ON e.source_id = s.source_id ORDER BY s.received_at DESC",
    )


# --------------------------------------------------------------------------- receipts / timeline


def receipts_for(
    conn: sqlite3.Connection, *, run_id: str | None = None, source_id: str | None = None
) -> list[dict[str, Any]]:
    if run_id:
        where, args = "run_id = ?", (run_id,)
    else:
        where, args = "source_id = ?", (source_id,)
    out = rows(conn, f"SELECT * FROM stage_receipts WHERE {where} ORDER BY receipt_id", args)
    for r in out:
        r["counts"] = as_dict(jload(r.pop("counts_json", None), {}))
        r["detail"] = as_dict(jload(r.pop("detail_json", None), {}))
    # receipts written by a per-document stage do not always carry source_id
    return out


def timeline(conn: sqlite3.Connection, source_id: str, documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One entry per pipeline stage, built only from stage_receipts. For per-document stages
    there is one line per document. `effective` is the most recent receipt that actually did the
    work (not a 'skipped' one); `latest` is the most recent receipt of any status."""
    doc_ids = [d["document_id"] for d in documents]
    marks = ",".join("?" for _ in doc_ids) or "NULL"
    all_receipts = rows(
        conn,
        f"SELECT * FROM stage_receipts WHERE source_id = ? OR document_id IN ({marks}) ORDER BY receipt_id",
        (source_id, *doc_ids),
    )
    for r in all_receipts:
        r["counts"] = as_dict(jload(r.pop("counts_json", None), {}))
        r["detail"] = as_dict(jload(r.pop("detail_json", None), {}))
    names = {d["document_id"]: d.get("filename") or d["document_id"] for d in documents}
    out = []
    for stage in STAGES:
        mine = [r for r in all_receipts if r["stage"] == stage]
        lines = []
        if stage in PER_DOCUMENT_STAGES:
            keys: list[str | None] = list(doc_ids)
            keys += [k for k in dict.fromkeys(r["document_id"] for r in mine) if k not in doc_ids]
        else:
            keys = [None]
        for key in keys:
            sel = [r for r in mine if (r["document_id"] == key or stage not in PER_DOCUMENT_STAGES)]
            latest = sel[-1] if sel else None
            effective = next((r for r in reversed(sel) if r["status"] != "skipped"), None)
            shown = effective or latest
            lines.append({
                "document_id": key,
                "label": names.get(key, key) if key else None,
                "latest": latest,
                "effective": effective,
                "status": shown["status"] if shown else "not_run",
                "runs": len(sel),
            })  # fmt: skip
        status = max((ln["status"] for ln in lines), key=lambda s: _SEVERITY.get(s, 2), default="not_run")
        if not lines:
            status = "not_run"
        out.append({"stage": stage, "status": status, "lines": lines})
    return out


# --------------------------------------------------------------------------- source / email


def get_source(conn: sqlite3.Connection, source_id: str) -> dict[str, Any] | None:
    src = one(
        conn,
        "SELECT source_id, channel, sha256, size_bytes, received_at, delivery_count, last_delivered_at"
        " FROM sources WHERE source_id = ?",
        (source_id,),
    )
    if src is None:
        return None
    email = one(conn, "SELECT * FROM emails WHERE source_id = ?", (source_id,))
    messages: list[dict[str, Any]] = []
    if email:
        email["to_list"] = [str(x) for x in as_list(jload(email.get("to_addrs"), []))]
        email["cc_list"] = [str(x) for x in as_list(jload(email.get("cc_addrs"), []))]
        email["headers"] = [h for h in as_list(jload(email.get("headers_json"), [])) if isinstance(h, list) and len(h) == 2]
        email["mime"] = flatten_mime(jload(email.get("mime_tree"), None))
        email["mime_meta"] = {
            k: v for k, v in as_dict(jload(email.get("mime_tree"), {})).items()
            if k in ("body_text_origin", "message_defects") and v
        }  # fmt: skip
        messages = rows(conn, "SELECT * FROM email_messages WHERE email_id = ? ORDER BY seq", (email["email_id"],))
        for m in messages:
            m["stored"] = unit_storage(
                conn, [u["unit_id"] for u in rows(conn, "SELECT unit_id FROM units WHERE message_pk = ? ORDER BY seq", (m["message_pk"],))]
            )  # fmt: skip
    documents = rows(
        conn,
        "SELECT document_id, source_id, part_index, filename, content_type, transfer_encoding, sha256,"
        " size_bytes, status, status_reason, page_count, revision_id FROM documents WHERE source_id = ?"
        " ORDER BY part_index",
        (source_id,),
    )
    for d in documents:
        d["scans"] = rows(conn, "SELECT * FROM scans WHERE document_id = ? ORDER BY scan_id DESC", (d["document_id"],))
        for s in d["scans"]:
            detail = as_dict(jload(s.get("detail"), {}))
            s["detail_obj"] = detail
            s["limits"] = as_dict(jload(s.get("limits_json"), {}))
            s["findings"] = [f for f in as_list(as_dict(detail.get("precheck")).get("findings")) if isinstance(f, dict)]
            s["detail_text"] = s.get("detail") if not detail else None
        d["pages_stored"] = scalar(conn, "SELECT COUNT(*) FROM pages WHERE document_id = ?", (d["document_id"],))
    return {"source": src, "email": email, "messages": messages, "documents": documents}


def flatten_mime(node: Any, depth: int = 0) -> list[dict[str, Any]]:
    """The stored MIME tree as an indented list. Unknown shapes produce an empty list, not an error."""
    if not isinstance(node, dict):
        return []
    line = {
        "depth": depth,
        "index": node.get("index"),
        "content_type": node.get("content_type"),
        "role": node.get("role"),
        "filename": node.get("filename"),
        "disposition": node.get("disposition"),
        "charset": node.get("charset"),
        "transfer_encoding": node.get("transfer_encoding"),
        "size": node.get("size"),
        "sha256": node.get("sha256"),
        "defects": as_list(node.get("defects")) + as_list(node.get("incomplete")),
    }
    out = [line]
    for child in as_list(node.get("children")):
        out += flatten_mime(child, depth + 1)
    return out


# --------------------------------------------------------------------------- storage mapping


def index_state(conn: sqlite3.Connection, chunk_ids: list[str]) -> dict[str, dict[str, Any]]:
    """For each chunk: is it in the lexical index, is it in the vector index, is the vector stale."""
    state: dict[str, dict[str, Any]] = {c: {"fts": 0, "vector": False, "stale": False, "model": None} for c in chunk_ids}
    ids_ = list(state)
    for i in range(0, len(ids_), 400):
        part = ids_[i : i + 400]
        marks = ",".join("?" for _ in part)
        for r in conn.execute(f"SELECT chunk_id, COUNT(*) FROM chunk_fts WHERE chunk_id IN ({marks}) GROUP BY chunk_id", part):
            state[r[0]]["fts"] = r[1]
        for r in conn.execute(
            f"SELECT v.chunk_id, v.model, v.content_sha256 = c.content_sha256 FROM chunk_vectors v"
            f" JOIN chunks c USING (chunk_id) WHERE v.chunk_id IN ({marks})",
            part,
        ):
            state[r[0]].update(vector=True, model=r[1], stale=not r[2])
    return state


def unit_storage(conn: sqlite3.Connection, unit_ids: list[str]) -> dict[str, list[dict[str, Any]]]:
    """unit_id -> the chunk links that hold it (primary first), each with its index state."""
    out: dict[str, list[dict[str, Any]]] = {u: [] for u in unit_ids}
    links: list[dict[str, Any]] = []
    for i in range(0, len(unit_ids), 400):
        part = unit_ids[i : i + 400]
        marks = ",".join("?" for _ in part)
        links += rows(
            conn,
            f"SELECT cu.unit_id, cu.role, c.chunk_id, c.kind, c.seq, c.page_start, c.page_end FROM chunk_units cu"
            f" JOIN chunks c USING (chunk_id) WHERE cu.unit_id IN ({marks}) ORDER BY cu.role DESC, c.seq",
            part,
        )
    state = index_state(conn, list({ln["chunk_id"] for ln in links}))
    for ln in links:
        ln["index"] = state.get(ln["chunk_id"], {})
        out.setdefault(ln["unit_id"], []).append(ln)
    return out


def conservation(conn: sqlite3.Connection, source_id: str, documents: list[dict[str, Any]]) -> dict[str, Any]:
    """Document-level conservation numbers, all re-counted from the rows."""
    docs = []
    for d in documents:
        did = d["document_id"]
        by_status = {r[0]: r[1] for r in conn.execute("SELECT status, COUNT(*) FROM pages WHERE document_id = ? GROUP BY status", (did,))}
        stored = sum(by_status.values())
        accounted = by_status.get("extracted", 0) + by_status.get("blank", 0)
        docs.append({
            "document_id": did,
            "filename": d.get("filename"),
            "status": d.get("status"),
            "page_count": d.get("page_count"),
            "pages_stored": stored,
            "pages_accounted": accounted,
            "pages_failed": by_status.get("failed", 0),
            "pages_blank": by_status.get("blank", 0),
            "pages_missing": max((d.get("page_count") or 0) - stored, 0),
            "pages_ok": d.get("page_count") is not None and accounted == d.get("page_count"),
            "units": scalar(conn, "SELECT COUNT(*) FROM units WHERE document_id = ?", (did,)),
            "uncertain_units": scalar(conn, "SELECT COUNT(*) FROM units WHERE document_id = ? AND uncertain = 1", (did,)),
            "tables": scalar(conn, "SELECT COUNT(*) FROM tables WHERE document_id = ?", (did,)),
            "cells": scalar(conn, "SELECT COUNT(*) FROM table_cells c JOIN tables t USING (table_id) WHERE t.document_id = ?", (did,)),
            "uncertain_cells": scalar(
                conn, "SELECT COUNT(*) FROM table_cells c JOIN tables t USING (table_id) WHERE t.document_id = ? AND c.uncertain = 1", (did,)
            ),
        })  # fmt: skip
    units = scalar(conn, "SELECT COUNT(*) FROM units WHERE source_id = ?", (source_id,)) or 0
    primary = scalar(
        conn,
        "SELECT COUNT(DISTINCT cu.unit_id) FROM chunk_units cu JOIN units u USING (unit_id)"
        " WHERE u.source_id = ? AND cu.role = 'primary'",
        (source_id,),
    ) or 0  # fmt: skip
    chunk_rows = rows(conn, "SELECT chunk_id FROM chunks WHERE source_id = ?", (source_id,))
    state = index_state(conn, [c["chunk_id"] for c in chunk_rows])
    chunks = len(chunk_rows)
    out = {
        "documents": docs,
        "units": units,
        "units_email": scalar(conn, "SELECT COUNT(*) FROM units WHERE source_id = ? AND message_pk IS NOT NULL", (source_id,)) or 0,
        "units_primary": primary,
        "units_unmapped": units - primary,
        "chunks": chunks,
        "chunks_fts": sum(1 for s in state.values() if s["fts"]),
        "chunks_vector": sum(1 for s in state.values() if s["vector"]),
        "chunks_stale": sum(1 for s in state.values() if s["stale"]),
        "failures": scalar(conn, "SELECT COUNT(*) FROM failures WHERE source_id = ?", (source_id,)) or 0,
        "chunked": chunks > 0,
    }
    out["indexed"] = out["chunks_fts"] > 0 or out["chunks_vector"] > 0
    out["chunk_ok"] = out["chunked"] and out["units_unmapped"] == 0
    out["index_ok"] = (
        out["chunked"] and out["chunks_fts"] == chunks and out["chunks_vector"] == chunks and not out["chunks_stale"]
    )
    return out


def census_summary(census: Any) -> list[tuple[str, Any, bool]]:
    """Flatten any census dict into (key, value-or-count, is_problem) without knowing its shape."""
    bad_words = ("missing", "stale", "orphan", "extra", "mismatch", "duplicate", "unindexed", "problem")
    out: list[tuple[str, Any, bool]] = []

    def walk(node: Any, prefix: str) -> None:
        if not isinstance(node, dict):
            return
        for key, value in node.items():
            name = f"{prefix}{key}"
            low = str(key).lower()
            if isinstance(value, dict):
                walk(value, name + ".")
                continue
            shown = len(value) if isinstance(value, list | tuple | set) else value
            bad = False
            if any(w in low for w in bad_words):
                bad = bool(shown) and shown is not False
            elif low in ("ok", "clean", "consistent", "reconciled"):
                bad = value is False
            if isinstance(shown, str | int | float | bool) or shown is None:
                out.append((name, shown, bad))

    walk(census, "")
    return out[:60]


# --------------------------------------------------------------------------- document viewer


def page_nav(conn: sqlite3.Connection, document: dict[str, Any]) -> list[dict[str, Any]]:
    """Every physical page 1..N (N = documents.page_count, or the highest stored page). A page
    with no row is reported as 'missing', never left out."""
    did = document["document_id"]
    stored = {r["page_no"]: dict(r) for r in conn.execute("SELECT page_no, status, unit_count, content_rotation, printed_label FROM pages WHERE document_id = ?", (did,))}
    unc = {r[0]: (r[1], r[2] or 0) for r in conn.execute("SELECT page_no, COUNT(*), SUM(uncertain) FROM units WHERE document_id = ? GROUP BY page_no", (did,))}
    tabs = {r[0]: r[1] for r in conn.execute("SELECT page_no, COUNT(*) FROM tables WHERE document_id = ? GROUP BY page_no", (did,))}
    fails = {r[0]: r[1] for r in conn.execute("SELECT page_no, COUNT(*) FROM failures WHERE document_id = ? AND page_no IS NOT NULL GROUP BY page_no", (did,))}
    last = max([document.get("page_count") or 0, *stored.keys()], default=0)
    out = []
    for n in range(1, last + 1):
        p = stored.get(n)
        out.append({
            "page_no": n,
            "status": p["status"] if p else "missing",
            "printed_label": p["printed_label"] if p else None,
            "rotated": bool(p and p["content_rotation"]),
            "units": unc.get(n, (0, 0))[0],
            "uncertain": unc.get(n, (0, 0))[1],
            "tables": tabs.get(n, 0),
            "failures": fails.get(n, 0),
        })  # fmt: skip
    return out


def table_grid(table: dict[str, Any], cells: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Lay stored cells out as HTML rows honouring row/col spans. A grid position that no stored
    cell covers is emitted as an explicit `missing` cell so a hole is visible."""
    n_rows = max([table.get("n_rows") or 0, *[c["row_idx"] + max(c["row_span"] or 1, 1) for c in cells]], default=0)
    n_cols = max([table.get("n_cols") or 0, *[c["col_idx"] + max(c["col_span"] or 1, 1) for c in cells]], default=0)
    n_rows, n_cols = min(n_rows, 2000), min(n_cols, 200)
    occupied: set[tuple[int, int]] = set()
    by_pos: dict[tuple[int, int], dict[str, Any]] = {}
    for c in cells:
        by_pos.setdefault((c["row_idx"], c["col_idx"]), c)
    grid: list[list[dict[str, Any]]] = []
    for r in range(n_rows):
        row: list[dict[str, Any]] = []
        for col in range(n_cols):
            cell = by_pos.get((r, col))
            if (r, col) in occupied:
                if cell is not None:  # a stored cell hidden under another cell's span: still show it
                    row.append({**cell, "row_span": 1, "col_span": 1, "overlap": True})
                continue
            if cell is None:
                row.append({"missing": True, "row_span": 1, "col_span": 1, "row_idx": r, "col_idx": col})
                continue
            rs = max(cell["row_span"] or 1, 1)
            cs = max(cell["col_span"] or 1, 1)
            for dr in range(rs):
                for dc in range(cs):
                    if (dr, dc) != (0, 0):
                        occupied.add((r + dr, col + dc))
            row.append(cell)
        grid.append(row)
    return grid


def load_table(conn: sqlite3.Connection, table: dict[str, Any]) -> dict[str, Any]:
    cells = rows(conn, "SELECT * FROM table_cells WHERE table_id = ? ORDER BY row_idx, col_idx", (table["table_id"],))
    for c in cells:
        c["readings_obj"] = as_dict(jload(c.get("readings"), {}))
    table["meta"] = as_dict(jload(table.get("meta_json"), {}))
    table["cells_stored"] = len(cells)
    table["cells_uncertain"] = sum(1 for c in cells if c["uncertain"])
    table["grid"] = table_grid(table, cells)
    table["cells_missing"] = sum(1 for row in table["grid"] for c in row if c.get("missing"))
    for key in ("continues_from", "continues_to"):
        ref = table.get(key)
        table[key + "_row"] = one(conn, "SELECT table_id, page_no, document_id FROM tables WHERE table_id = ?", (ref,)) if ref else None
    lid = table.get("logical_table_id")
    table["fragments"] = scalar(conn, "SELECT COUNT(*) FROM tables WHERE logical_table_id = ?", (lid,)) if lid else 1
    return table


def page_detail(conn: sqlite3.Connection, source_id: str, document: dict[str, Any], page_no: int) -> dict[str, Any]:
    did = document["document_id"]
    page = one(conn, "SELECT * FROM pages WHERE document_id = ? AND page_no = ?", (did, page_no))
    units = rows(conn, "SELECT * FROM units WHERE document_id = ? AND page_no = ? ORDER BY seq, unit_id", (did, page_no))
    tables = {
        t["table_id"]: load_table(conn, t)
        for t in rows(conn, "SELECT * FROM tables WHERE document_id = ? AND page_no = ? ORDER BY table_id", (did, page_no))
    }
    storage = unit_storage(conn, [u["unit_id"] for u in units])
    used_tables: set[str] = set()
    for u in units:
        u["bbox_list"] = bbox_of(u.get("bbox"))
        u["section"] = [str(s) for s in as_list(jload(u.get("section_path"), []))]
        readings = as_dict(jload(u.get("readings"), {}))
        u["engine_readings"] = {k: v for k, v in readings.items() if not str(k).startswith("_")}
        u["reading_meta"] = {str(k).lstrip("_"): v for k, v in readings.items() if str(k).startswith("_")}
        u["chunks"] = storage.get(u["unit_id"], [])
        u["primary"] = [c for c in u["chunks"] if c["role"] == "primary"]
        u["table"] = tables.get(u.get("table_id") or "")
        if u["table"]:
            used_tables.add(u["table"]["table_id"])
    failures = rows(conn, "SELECT * FROM failures WHERE document_id = ? AND page_no = ? ORDER BY failure_id", (did, page_no))
    meta = as_dict(jload(page.get("meta_json"), {})) if page else {}
    chunk_ids = {c["chunk_id"] for u in units for c in u["chunks"]}
    primary_chunks = {c["chunk_id"]: c for u in units for c in u["primary"]}
    summary = {
        "units": len(units),
        "unit_count_recorded": page.get("unit_count") if page else None,
        "uncertain": sum(1 for u in units if u["uncertain"]),
        "no_bbox": sum(1 for u in units if not u["bbox_list"]),
        "with_primary": sum(1 for u in units if len(u["primary"]) == 1),
        "multi_primary": sum(1 for u in units if len(u["primary"]) > 1),
        "chunks": len(chunk_ids),
        "primary_chunks": len(primary_chunks),
        "chunks_fts": sum(1 for c in primary_chunks.values() if c["index"].get("fts")),
        "chunks_vector": sum(1 for c in primary_chunks.values() if c["index"].get("vector")),
        "chunks_stale": sum(1 for c in primary_chunks.values() if c["index"].get("stale")),
        "failures": len(failures),
        "tables": len(tables),
        "cells": sum(t["cells_stored"] for t in tables.values()),
        "cells_uncertain": sum(t["cells_uncertain"] for t in tables.values()),
    }
    summary["unmapped"] = summary["units"] - summary["with_primary"] - summary["multi_primary"]
    cons = as_dict(meta.get("conservation"))
    agreement = as_dict(meta.get("ocr_agreement"))
    return {
        "page": page,
        "page_no": page_no,
        "units": units,
        "orphan_tables": [t for tid, t in tables.items() if tid not in used_tables],
        "failures": failures,
        "meta": meta,
        "meta_view": {
            "engines": [str(e) for e in as_list(meta.get("engines"))],
            "primary_engine": meta.get("primary_engine"),
            "second_engine": meta.get("second_engine"),
            "vlm_used": as_dict(meta.get("vlm")).get("used"),
            "vlm_reasons": [str(x) for x in as_list(as_dict(meta.get("vlm")).get("reasons"))],
            "agreement_rate": agreement.get("agreement_rate"),
            "words_assigned": cons.get("assigned"),
            "words_unassigned": cons.get("unassigned"),
            "words_duplicated": cons.get("duplicated"),
            "word_counts": as_dict(meta.get("word_counts")),
        },
        "summary": summary,
    }


def bbox_of(value: Any) -> list[float] | None:
    b = jload(value, None)
    if not isinstance(b, list | tuple) or len(b) != 4:
        return None
    try:
        x0, y0, x1, y1 = (float(v) for v in b)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
        return None
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)]


def logical_table(conn: sqlite3.Connection, table_id: str) -> dict[str, Any] | None:
    """All fragments of the logical table that `table_id` belongs to, in page order. Fragments are
    found through logical_table_id and, as a cross-check, by walking the continues_from/to chain."""
    start = one(conn, "SELECT * FROM tables WHERE table_id = ?", (table_id,))
    if start is None:
        start = one(conn, "SELECT * FROM tables WHERE logical_table_id = ? ORDER BY page_no, table_id LIMIT 1", (table_id,))
    if start is None:
        return None
    found: dict[str, dict[str, Any]] = {start["table_id"]: start}
    lid = start.get("logical_table_id")
    if lid:
        for t in rows(conn, "SELECT * FROM tables WHERE logical_table_id = ?", (lid,)):
            found.setdefault(t["table_id"], t)
    queue = list(found.values())
    by_link = set(found) if not lid else set()
    while queue and len(found) < 500:
        t = queue.pop()
        linked = [t.get("continues_from"), t.get("continues_to")]
        linked += [r["table_id"] for r in rows(conn, "SELECT table_id FROM tables WHERE continues_from = ? OR continues_to = ?", (t["table_id"], t["table_id"]))]
        for ref in linked:
            if ref and ref not in found:
                nxt = one(conn, "SELECT * FROM tables WHERE table_id = ?", (ref,))
                if nxt:
                    found[ref] = nxt
                    by_link.add(ref)
                    queue.append(nxt)
    fragments = sorted(found.values(), key=lambda t: (t["page_no"], t["table_id"]))
    for t in fragments:
        load_table(conn, t)
    widths = {max((sum(c["col_span"] or 1 for c in row) for row in t["grid"]), default=0) for t in fragments}
    first = fragments[0]
    return {
        "logical_table_id": lid or first["table_id"],
        "document_id": first["document_id"],
        "fragments": fragments,
        "same_columns": len(widths) == 1,
        "n_cols": max(widths, default=0),
        "title": next((t["title"] for t in fragments if t.get("title")), None),
        "unit_scale": next((t["unit_scale"] for t in fragments if t.get("unit_scale")), None),
        "rows": sum(len(t["grid"]) for t in fragments),
        "cells": sum(t["cells_stored"] for t in fragments),
        "cells_uncertain": sum(t["cells_uncertain"] for t in fragments),
        "linked_outside_logical_id": sorted(by_link - {start["table_id"]}) if lid else [],
    }


def list_tables(conn: sqlite3.Connection, source_id: str) -> list[dict[str, Any]]:
    out = rows(
        conn,
        "SELECT t.table_id, t.document_id, t.page_no, t.title, t.unit_scale, t.n_rows, t.n_cols, t.header_rows,"
        " t.logical_table_id, t.continues_from, t.continues_to, d.filename,"
        " (SELECT COUNT(*) FROM table_cells c WHERE c.table_id = t.table_id) AS cells,"
        " (SELECT COUNT(*) FROM table_cells c WHERE c.table_id = t.table_id AND c.uncertain = 1) AS uncertain_cells"
        " FROM tables t JOIN documents d USING (document_id) WHERE d.source_id = ? ORDER BY d.part_index, t.page_no, t.table_id",
        (source_id,),
    )
    pages = {t["table_id"]: t["page_no"] for t in out}
    sizes: dict[str, int] = {}
    for t in out:
        if t["logical_table_id"]:
            sizes[t["logical_table_id"]] = sizes.get(t["logical_table_id"], 0) + 1
    for t in out:
        t["from_page"] = pages.get(t["continues_from"] or "")
        t["to_page"] = pages.get(t["continues_to"] or "")
        t["fragments"] = sizes.get(t["logical_table_id"] or "", 1)
    return out


# --------------------------------------------------------------------------- chunks


def list_chunks(
    conn: sqlite3.Connection, source_id: str, *, kind: str = "", page: int | None = None, q: str = "",
    state: str = "", limit: int = 100, offset: int = 0,
) -> dict[str, Any]:  # fmt: skip
    where, args = ["c.source_id = ?"], [source_id]
    if kind:
        where.append("c.kind = ?")
        args.append(kind)
    if page is not None:
        where.append("c.page_start <= ? AND COALESCE(c.page_end, c.page_start) >= ?")
        args += [page, page]
    if q:
        where.append("(c.text LIKE ? ESCAPE '\\' OR c.context_text LIKE ? ESCAPE '\\' OR c.chunk_id = ?)")
        like = "%" + q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        args += [like, like, q]
    if state == "no_fts":
        where.append("c.chunk_id NOT IN (SELECT chunk_id FROM chunk_fts)")
    elif state == "no_vector":
        where.append("c.chunk_id NOT IN (SELECT chunk_id FROM chunk_vectors)")
    sql_where = " AND ".join(where)
    total = scalar(conn, f"SELECT COUNT(*) FROM chunks c WHERE {sql_where}", args) or 0
    items = rows(
        conn,
        f"SELECT c.chunk_id, c.kind, c.seq, c.page_start, c.page_end, c.table_id, c.logical_table_id, c.section_path,"
        f" LENGTH(c.text) AS chars, SUBSTR(c.text, 1, 260) AS preview,"
        f" (SELECT COUNT(*) FROM chunk_units cu WHERE cu.chunk_id = c.chunk_id AND cu.role = 'primary') AS primary_units,"
        f" (SELECT COUNT(*) FROM chunk_units cu WHERE cu.chunk_id = c.chunk_id AND cu.role = 'context') AS context_units"
        f" FROM chunks c WHERE {sql_where} ORDER BY c.seq, c.chunk_id LIMIT ? OFFSET ?",
        [*args, limit, offset],
    )
    st = index_state(conn, [c["chunk_id"] for c in items])
    for c in items:
        c["index"] = st.get(c["chunk_id"], {})
        c["section"] = [str(s) for s in as_list(jload(c.get("section_path"), []))]
    kinds = rows(conn, "SELECT kind, COUNT(*) AS n FROM chunks WHERE source_id = ? GROUP BY kind ORDER BY kind", (source_id,))
    return {"total": total, "items": items, "kinds": kinds, "limit": limit, "offset": offset}


def get_chunk(conn: sqlite3.Connection, source_id: str, chunk_id: str) -> dict[str, Any] | None:
    c = one(conn, "SELECT * FROM chunks WHERE chunk_id = ? AND source_id = ?", (chunk_id, source_id))
    if c is None:
        return None
    c["section"] = [str(s) for s in as_list(jload(c.get("section_path"), []))]
    c["meta"] = as_dict(jload(c.get("meta_json"), {}))
    c["index"] = index_state(conn, [chunk_id]).get(chunk_id, {})
    c["units"] = rows(
        conn,
        "SELECT cu.role, u.unit_id, u.kind, u.page_no, u.document_id, u.message_pk, u.seq, u.uncertain,"
        " SUBSTR(u.text, 1, 400) AS preview, LENGTH(u.text) AS chars FROM chunk_units cu JOIN units u USING (unit_id)"
        " WHERE cu.chunk_id = ? ORDER BY cu.role DESC, u.page_no, u.seq",
        (chunk_id,),
    )
    for key in ("prev_chunk_id", "next_chunk_id"):
        ref = c.get(key)
        c[key.replace("_chunk_id", "")] = (
            one(conn, "SELECT chunk_id, kind, seq, page_start, page_end, SUBSTR(text, 1, 200) AS preview FROM chunks WHERE chunk_id = ?", (ref,))
            or {"chunk_id": ref, "dangling": True}
        ) if ref else None  # fmt: skip
    return c


# --------------------------------------------------------------------------- failures


def list_failures(conn: sqlite3.Connection, source_id: str) -> list[dict[str, Any]]:
    return rows(
        conn,
        "SELECT f.*, d.filename FROM failures f LEFT JOIN documents d ON d.document_id = f.document_id"
        " WHERE f.source_id = ? OR f.document_id IN (SELECT document_id FROM documents WHERE source_id = ?)"
        " ORDER BY f.stage, f.document_id, f.page_no, f.failure_id",
        (source_id, source_id),
    )


# --------------------------------------------------------------------------- answers


def _num(value: Any) -> Any:
    return value if isinstance(value, int | float | str) and not isinstance(value, bool) else None


def resolve_citation(conn: sqlite3.Connection, source_id: str, cit: dict[str, Any], docs: list[str]) -> dict[str, Any]:
    """Fill a citation's document / page / bbox from the stored rows it points at, so the link and
    the crop always use what is in the database. `resolved` says which row was found."""
    out = dict(cit)
    out["source"] = str(cit.get("source") or ("email" if cit.get("message_seq") is not None else "pdf"))
    doc = page = None
    bbox = bbox_of(cit.get("bbox"))
    resolved = None
    cell_id, unit_id, table_id, chunk_id = (cit.get(k) for k in ("cell_id", "unit_id", "table_id", "chunk_id"))
    if isinstance(cell_id, str):
        r = one(conn, "SELECT c.bbox, c.row_label, c.col_label, c.text, c.uncertain, t.document_id, t.page_no, t.table_id, t.unit_id"
                      " FROM table_cells c JOIN tables t USING (table_id) JOIN documents d USING (document_id)"
                      " WHERE c.cell_id = ? AND d.source_id = ?", (cell_id, source_id))  # fmt: skip
        if r:
            doc, page, resolved = r["document_id"], r["page_no"], "cell"
            bbox = bbox_of(r["bbox"]) or bbox
            out.setdefault("row_label", r["row_label"])
            out.setdefault("col_label", r["col_label"])
            out["table_id"] = out.get("table_id") or r["table_id"]
            out["unit_id"] = out.get("unit_id") or r["unit_id"]
            out["stored_text"] = r["text"]
            out["stored_uncertain"] = bool(r["uncertain"])
    if resolved is None and isinstance(unit_id, str):
        r = one(conn, "SELECT bbox, document_id, page_no, uncertain, message_pk FROM units WHERE unit_id = ? AND source_id = ?", (unit_id, source_id))
        if r:
            doc, page, resolved = r["document_id"], r["page_no"], "unit"
            bbox = bbox or bbox_of(r["bbox"])
            out["stored_uncertain"] = bool(r["uncertain"])
    if resolved is None and isinstance(table_id, str):
        r = one(conn, "SELECT t.bbox, t.document_id, t.page_no, t.unit_id FROM tables t JOIN documents d USING (document_id)"
                      " WHERE t.table_id = ? AND d.source_id = ?", (table_id, source_id))  # fmt: skip
        if r:
            doc, page, resolved = r["document_id"], r["page_no"], "table"
            bbox = bbox or bbox_of(r["bbox"])
            out["unit_id"] = out.get("unit_id") or r["unit_id"]
    if resolved is None and isinstance(chunk_id, str):
        r = one(conn, "SELECT document_id, page_start FROM chunks WHERE chunk_id = ? AND source_id = ?", (chunk_id, source_id))
        if r and r["document_id"]:
            doc, page, resolved = r["document_id"], r["page_start"], "chunk"
    cited_page = cit.get("page_no")
    if isinstance(cited_page, int) and not isinstance(cited_page, bool):
        out["page_mismatch"] = page is not None and resolved in ("cell", "unit", "table") and page != cited_page
        page = cited_page if page is None or resolved == "chunk" else page
    if doc is None and len(docs) == 1 and out["source"] != "email":
        doc = docs[0]
    out.update(document_id=doc, page=page, bbox_list=bbox, resolved=resolved, view_qs=None, crop_qs=None)
    if doc and page and out["source"] != "email":
        view = {"doc": doc, "page": page}
        if isinstance(out.get("unit_id"), str):
            view["unit"] = out["unit_id"]
        if resolved == "cell":
            view["cell"] = cell_id
        out["view_qs"] = urlencode(view)
        if bbox:
            out["crop_qs"] = urlencode({"doc": doc, "page": page, "bbox": ",".join(str(v) for v in bbox), "w": 560})
    if out["source"] == "email":
        seq = cit.get("message_seq")
        m = one(conn, "SELECT m.seq, m.sender, m.sent_raw, m.sent_utc, m.is_latest FROM email_messages m JOIN emails e USING (email_id)"
                      " WHERE e.source_id = ? AND m.seq = ?", (source_id, seq)) if isinstance(seq, int) else None  # fmt: skip
        out["message"] = m
    return out


def normalise_answer(conn: sqlite3.Connection, row: dict[str, Any]) -> dict[str, Any]:
    """Turn a stored `answers` row into a shape the template can render without any key checks."""
    sid = row["source_id"]
    docs = [r["document_id"] for r in rows(conn, "SELECT document_id FROM documents WHERE source_id = ? ORDER BY part_index", (sid,))]
    a = dict(row)
    a["anchor"] = "ans-" + slug(row.get("answer_id"))
    claims = []
    for i, c in enumerate(as_list(jload(row.get("claims_json"), []))):
        if not isinstance(c, dict):
            claims.append({"claim_id": f"#{i + 1}", "text": "(empty claim entry)" if c is None else str(c), "kind": "", "citations": [], "calculation": None,
                           "verification": {"status": "", "checks": []}, "malformed": True})  # fmt: skip
            continue
        calc = c.get("calculation") if isinstance(c.get("calculation"), dict) else None
        if calc:
            calc = {
                "formula": calc.get("formula"),
                "result": calc.get("result"),
                "operands": [o if isinstance(o, dict) else {"label": str(o)} for o in as_list(calc.get("operands"))],
            }
        ver = as_dict(c.get("verification"))
        claims.append({
            "claim_id": c.get("claim_id") or f"#{i + 1}",
            "text": c.get("text"),
            "kind": str(c.get("kind") or ""),
            "value": c.get("value"),
            "unit": c.get("unit"),
            "period": c.get("period"),
            "scope": c.get("scope"),
            "citations": [resolve_citation(conn, sid, x, docs) for x in as_list(c.get("citations")) if isinstance(x, dict)],
            "calculation": calc,
            "verification": {
                "status": str(ver.get("status") or ""),
                "checks": [k if isinstance(k, dict) else {"name": str(k)} for k in as_list(ver.get("checks"))],
            },
        })  # fmt: skip
    a["claims"] = claims
    evidence = []
    for e in as_list(jload(row.get("evidence_json"), [])):
        if not isinstance(e, dict):
            continue
        ev = dict(e)
        ev["scores"] = e.get("scores") if isinstance(e.get("scores"), dict) else ({"score": e.get("scores")} if e.get("scores") is not None else {})
        ev["known"] = bool(e.get("chunk_id")) and scalar(conn, "SELECT 1 FROM chunks WHERE chunk_id = ? AND source_id = ?", (e.get("chunk_id"), sid)) == 1
        evidence.append(ev)
    a["evidence"] = evidence
    ver = jload(row.get("verification_json"), {})
    ver = ver if isinstance(ver, dict) else {"checks": as_list(ver)}
    a["verification"] = {
        "status": str(ver.get("status") or ""),
        "summary": ver.get("summary"),
        "checks": [k if isinstance(k, dict) else {"name": str(k)} for k in as_list(ver.get("checks"))],
    }
    usage = jload(row.get("usage_json"), {})
    a["usage"] = usage if isinstance(usage, dict) else {"usage": usage}
    a["raw_json_error"] = [
        k for k in ("claims_json", "evidence_json", "verification_json", "usage_json")
        if row.get(k) and jload(row.get(k), None) is None
    ]  # fmt: skip
    return a


def answers_view(conn: sqlite3.Connection, source_id: str) -> dict[str, Any]:
    questions = rows(conn, "SELECT * FROM questions WHERE source_id = ? ORDER BY origin, label, created_at", (source_id,))

    def label_key(q: dict[str, Any]) -> tuple[int, int, str]:
        m = re.search(r"\d+", q.get("label") or "")
        return (0 if q.get("origin") == "email" else 1, int(m.group()) if m else 10**6, q.get("created_at") or "")

    questions.sort(key=label_key)
    answers = rows(conn, "SELECT * FROM answers WHERE source_id = ? ORDER BY created_at DESC, answer_id", (source_id,))
    by_q: dict[str, list[dict[str, Any]]] = {}
    loose: dict[str, list[dict[str, Any]]] = {}
    known = {q["question_id"] for q in questions}
    for a in answers:
        if a.get("question_id") in known:
            by_q.setdefault(a["question_id"], []).append(a)
        else:
            loose.setdefault(" ".join((a.get("question_text") or "").split()), []).append(a)
    for q in questions:
        mine = by_q.get(q["question_id"], [])
        q["answer"] = normalise_answer(conn, mine[0]) if mine else None
        q["earlier"] = len(mine) - 1 if mine else 0
    others = [
        {"text": group[0].get("question_text"), "answer": normalise_answer(conn, group[0]), "earlier": len(group) - 1}
        for group in loose.values()
    ]
    return {
        "email_questions": [q for q in questions if q.get("origin") == "email"],
        "user_questions": [q for q in questions if q.get("origin") != "email"],
        "others": others,
        "answers_total": len(answers),
    }


def recent_answers(conn: sqlite3.Connection, limit: int = 15) -> list[dict[str, Any]]:
    out = []
    for a in rows(conn, "SELECT a.*, e.subject FROM answers a LEFT JOIN emails e ON e.source_id = a.source_id ORDER BY a.created_at DESC LIMIT ?", (limit,)):
        subject = a.pop("subject", None)
        n = normalise_answer(conn, a)
        n["subject"] = subject
        out.append(n)
    return out
