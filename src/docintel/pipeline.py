"""The connected chain: intake -> scan -> extract -> chunk -> store_verify -> index.

Every stage is gated on what the previous stage actually left in the database, and a run is
'complete' only when every receipt is ok (or a verified skip) and the index census is clean.
A missing or raising stage makes the run 'failed' with a receipt naming the stage.
"""

from __future__ import annotations

import importlib
import json
import sqlite3
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.table import Table

from . import db, receipts
from .config import PIPELINE_VERSION, get_settings

STAGES = ("intake", "scan", "extract", "chunk", "store_verify", "index")
PAST_GATE = ("admitted", "extracted", "unsupported")  # document statuses that passed a clean scan
_BAD = {"failed": 3, "held": 2, "ok": 1, "skipped": 0}

app = typer.Typer(add_completion=False, help="Run and inspect the pipeline.")


def make_console() -> Console:
    """Wide output when not attached to a terminal, so hashes are not folded in logs."""
    probe = Console()
    return probe if probe.is_terminal else Console(width=200)


console = make_console()


@dataclass
class RunResult:
    run_id: str
    source_id: str | None
    status: str  # complete | held | failed | stopped
    duplicate: bool = False
    document_ids: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    stopped_after: str | None = None
    receipts: list[dict[str, Any]] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return self.status == "complete"


# --------------------------------------------------------------------------- helpers


def _new_run_id() -> str:
    return f"run_{datetime.now(UTC):%Y%m%dT%H%M%S}_{uuid.uuid4().hex[:8]}"


def _max_receipt(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT COALESCE(MAX(receipt_id), 0) FROM stage_receipts").fetchone()[0]


def _own_receipts(conn: sqlite3.Connection, mark: int, stage: str, document_id: str | None) -> list[sqlite3.Row]:
    sql = "SELECT receipt_id, status, error FROM stage_receipts WHERE receipt_id > ? AND stage = ?"
    args: list[Any] = [mark, stage]
    if document_id is not None:
        sql += " AND (document_id = ? OR document_id IS NULL)"
        args.append(document_id)
    return conn.execute(sql, args).fetchall()


def _note(
    conn: sqlite3.Connection,
    stage: str,
    status: str,
    *,
    run_id: str,
    source_id: str | None,
    document_id: str | None = None,
    error: str | None = None,
    counts: dict[str, Any] | None = None,
    detail: dict[str, Any] | None = None,
) -> None:
    """A receipt written by the pipeline itself (skips, and stages that left no receipt of their own)."""
    with receipts.stage(conn, stage, run_id=run_id, source_id=source_id, document_id=document_id) as r:
        r.status, r.error = status, error
        r.counts.update(counts or {})
        r.detail.update({"recorded_by": "pipeline", **(detail or {})})


def _external(
    conn: sqlite3.Connection,
    stage: str,
    load: Callable[[], Callable[..., Any]],
    call: Callable[[Callable[..., Any]], Any],
    *,
    run_id: str,
    source_id: str,
    document_id: str | None = None,
) -> tuple[str, Any]:
    """Run a stage owned by another module. Returns (receipt status, result). Never raises."""
    mark = _max_receipt(conn)
    try:
        fn = load()
    except Exception as exc:  # noqa: BLE001 - a missing stage is a visible failure, not a crash
        _note(conn, stage, "failed", run_id=run_id, source_id=source_id, document_id=document_id,
              error=f"stage '{stage}' is not available: {type(exc).__name__}: {exc}")  # fmt: skip
        return "failed", None
    result: Any = None
    raised: str | None = None
    try:
        result = call(fn)
    except Exception as exc:  # noqa: BLE001
        raised = f"{type(exc).__name__}: {exc}"
    if conn.in_transaction:
        conn.execute("ROLLBACK")
    conn.execute(
        "UPDATE stage_receipts SET run_id = ? WHERE receipt_id > ? AND run_id IS NULL AND stage = ?"
        " AND (source_id = ? OR source_id IS NULL)",
        (run_id, mark, stage, source_id),
    )
    own = _own_receipts(conn, mark, stage, document_id)
    if raised is not None:
        if not any(r["status"] == "failed" for r in own):
            _note(conn, stage, "failed", run_id=run_id, source_id=source_id, document_id=document_id,
                  error=f"stage '{stage}' raised: {raised}")  # fmt: skip
        return "failed", None
    if not own:
        _note(conn, stage, "ok", run_id=run_id, source_id=source_id, document_id=document_id,
              detail={"note": "stage returned without writing a receipt", "result": repr(result)[:500]})  # fmt: skip
        return "ok", result
    return max((r["status"] for r in own), key=lambda s: _BAD.get(s, 3)), result


def _lazy(module: str, attr: str) -> Callable[[], Callable[..., Any]]:
    return lambda: getattr(importlib.import_module(module), attr)


def reconcile(conn: sqlite3.Connection, source_id: str) -> dict[str, Any]:
    """Unit <-> chunk reconciliation, re-read from the database."""
    q = lambda sql: [r[0] for r in conn.execute(sql, {"s": source_id})]
    no_primary = q(
        "SELECT u.unit_id FROM units u LEFT JOIN chunk_units cu ON cu.unit_id = u.unit_id AND cu.role = 'primary'"
        " WHERE u.source_id = :s AND cu.unit_id IS NULL ORDER BY u.unit_id"
    )
    multi_primary = q(
        "SELECT cu.unit_id FROM chunk_units cu JOIN units u USING (unit_id) WHERE u.source_id = :s"
        " AND cu.role = 'primary' GROUP BY cu.unit_id HAVING COUNT(*) > 1"
    )
    empty_chunks = q(
        "SELECT c.chunk_id FROM chunks c WHERE c.source_id = :s AND NOT EXISTS (SELECT 1 FROM chunk_units cu"
        " WHERE cu.chunk_id = c.chunk_id AND cu.role = 'primary') ORDER BY c.chunk_id"
    )
    cross_source = q(
        "SELECT cu.chunk_id || ' -> ' || cu.unit_id FROM chunk_units cu JOIN chunks c USING (chunk_id)"
        " JOIN units u USING (unit_id) WHERE (c.source_id = :s OR u.source_id = :s) AND c.source_id <> u.source_id"
    )
    dangling = q(
        "SELECT c.chunk_id FROM chunks c WHERE c.source_id = :s AND ((c.prev_chunk_id IS NOT NULL AND c.prev_chunk_id"
        " NOT IN (SELECT chunk_id FROM chunks)) OR (c.next_chunk_id IS NOT NULL AND c.next_chunk_id NOT IN"
        " (SELECT chunk_id FROM chunks)))"
    )
    one = lambda sql: conn.execute(sql, {"s": source_id}).fetchone()[0]
    out: dict[str, Any] = {
        "units": one("SELECT COUNT(*) FROM units WHERE source_id = :s"),
        "chunks": one("SELECT COUNT(*) FROM chunks WHERE source_id = :s"),
        "primary_links": one(
            "SELECT COUNT(*) FROM chunk_units cu JOIN chunks c USING (chunk_id) WHERE c.source_id = :s"
            " AND cu.role = 'primary'"
        ),
        "context_links": one(
            "SELECT COUNT(*) FROM chunk_units cu JOIN chunks c USING (chunk_id) WHERE c.source_id = :s"
            " AND cu.role = 'context'"
        ),
        "units_without_primary_chunk": no_primary,
        "units_with_several_primary_chunks": multi_primary,
        "chunks_without_primary_unit": empty_chunks,
        "links_across_sources": cross_source,
        "chunks_with_dangling_neighbour": dangling,
    }
    mismatches = []
    for key in ("units_without_primary_chunk", "units_with_several_primary_chunks", "chunks_without_primary_unit",
                "links_across_sources", "chunks_with_dangling_neighbour"):  # fmt: skip
        if out[key]:
            mismatches.append(f"{key}: {len(out[key])} (e.g. {out[key][0]})")
    if out["units"] != out["primary_links"]:
        mismatches.append(f"units ({out['units']}) and primary chunk links ({out['primary_links']}) differ")
    out["mismatches"] = mismatches
    out["ok"] = not mismatches
    return out


def store_verify(conn: sqlite3.Connection, source_id: str, *, run_id: str | None = None) -> dict[str, Any]:
    """Original-byte readback plus unit/chunk reconciliation. Receipt is 'failed' on any mismatch."""
    from .intake import verify_readback

    with receipts.stage(conn, "store_verify", run_id=run_id, source_id=source_id) as r:
        readback = verify_readback(conn, source_id)
        recon = reconcile(conn, source_id)
        problems = list(readback["mismatches"]) + list(recon["mismatches"])
        r.counts.update(readback["counts"])
        r.counts.update(primary_links=recon["primary_links"], context_links=recon["context_links"])
        r.detail.update(
            readback={k: readback.get(k) for k in ("source", "documents", "separate_connection")},
            reconciliation={k: (v[:50] if isinstance(v, list) else v) for k, v in recon.items()},
        )
        if problems:
            r.status = "failed"
            r.error = "; ".join(problems[:6])
            for p in problems[:50]:
                receipts.record_failure(conn, stage="store_verify", code="store_mismatch", message=p,
                                        run_id=run_id, source_id=source_id)  # fmt: skip
        return {"ok": not problems, "problems": problems, "readback": readback, "reconciliation": recon}


def index_census(conn: sqlite3.Connection, source_id: str) -> dict[str, Any]:
    """The pipeline's own census of persisted chunks vs lexical and vector index entries, by ID."""
    chunks = {r[0]: r[1] for r in conn.execute("SELECT chunk_id, content_sha256 FROM chunks WHERE source_id = ?", (source_id,))}
    all_chunks = {r[0] for r in conn.execute("SELECT chunk_id FROM chunks")}
    fts: dict[str, int] = {}
    for (cid,) in conn.execute("SELECT chunk_id FROM chunk_fts"):
        fts[cid] = fts.get(cid, 0) + 1
    vectors = {r[0]: r[1] for r in conn.execute("SELECT chunk_id, content_sha256 FROM chunk_vectors")}
    out = {
        "chunks": len(chunks),
        "fts_entries": sum(1 for c in chunks if c in fts),
        "vector_entries": sum(1 for c in chunks if c in vectors),
        "missing_fts": sorted(c for c in chunks if c not in fts),
        "duplicate_fts": sorted(c for c in chunks if fts.get(c, 0) > 1),
        "missing_vectors": sorted(c for c in chunks if c not in vectors),
        "stale_vectors": sorted(c for c, sha in chunks.items() if c in vectors and vectors[c] != sha),
        "orphan_fts": sorted(c for c in fts if c not in all_chunks),
        "orphan_vectors": sorted(c for c in vectors if c not in all_chunks),
    }
    problems = [f"{k}: {len(v)} (e.g. {v[0]})" for k, v in out.items() if isinstance(v, list) and v]
    summary = {k: (len(v) if isinstance(v, list) else v) for k, v in out.items()}
    return {"ok": not problems, "problems": problems, "summary": summary, "detail": out}


_CENSUS_BAD_WORDS = ("missing", "stale", "orphan", "extra", "mismatch", "duplicate", "unindexed")
_CENSUS_OK_KEYS = ("ok", "clean", "consistent", "reconciled")


def census_problems(census: Any, prefix: str = "") -> list[str]:
    """Read another module's census dict without knowing its exact shape: any non-empty
    missing/stale/orphan/... entry, or an explicit ok=False, is a problem."""
    problems: list[str] = []
    if not isinstance(census, dict):
        return [f"index census returned {type(census).__name__}, expected a dict"]
    for key, value in census.items():
        name = f"{prefix}{key}"
        low = str(key).lower()
        if isinstance(value, dict):
            problems += census_problems(value, name + ".")
        elif low in _CENSUS_OK_KEYS:
            if value is False:
                problems.append(f"{name} is False")
        elif any(word in low for word in _CENSUS_BAD_WORDS):
            if isinstance(value, list | tuple | set) and len(value):
                problems.append(f"{name}: {len(value)}")
            elif isinstance(value, bool) and value:
                problems.append(f"{name} is True")
            elif isinstance(value, int | float) and not isinstance(value, bool) and value > 0:
                problems.append(f"{name}: {value}")
    return problems


# --------------------------------------------------------------------------- the run


def begin_run(
    conn: sqlite3.Connection,
    raw: bytes,
    *,
    channel: str,
    run_id: str | None = None,
    options: dict[str, Any] | None = None,
) -> tuple[str, Any]:
    """Create the run and perform intake. Returns (run_id, IngestResult | None). After this returns
    an IngestResult the message is durably stored (this is the point at which SMTP may reply 250)."""
    run_id = run_id or _new_run_id()
    s = get_settings()
    config = {
        "channel": channel,
        "options": options or {},
        "data_dir": str(s.data_dir),
        "render_dpi": s.render_dpi,
        "embed_model": s.embed_model,
        "llm_provider": s.llm_provider,
        "max_scan_bytes": s.max_scan_bytes,
    }
    db.upsert(conn, "runs", {
        "run_id": run_id, "source_id": None, "started_at": db.utcnow(), "finished_at": None,
        "status": "running", "pipeline_version": PIPELINE_VERSION, "config_json": db.j(config),
    }, "run_id")  # fmt: skip
    try:
        from .intake import ingest_eml

        ingest = ingest_eml(conn, raw, channel=channel, run_id=run_id)
    except Exception as exc:  # noqa: BLE001 - the failed intake receipt is already written
        _finish(conn, run_id, None, "failed", [f"intake: {type(exc).__name__}: {exc}"], None)
        return run_id, None
    conn.execute("UPDATE runs SET source_id = ? WHERE run_id = ?", (ingest.source_id, run_id))
    return run_id, ingest


def _finish(
    conn: sqlite3.Connection,
    run_id: str,
    source_id: str | None,
    status: str,
    reasons: list[str],
    stopped_after: str | None,
    duplicate: bool = False,
    document_ids: list[str] | None = None,
) -> RunResult:
    if conn.in_transaction:
        conn.execute("ROLLBACK")
    row = conn.execute("SELECT config_json FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    config = db.unj(row["config_json"], {}) if row else {}
    config["outcome"] = {"reasons": reasons, "stopped_after": stopped_after, "duplicate_delivery": duplicate}
    conn.execute(
        "UPDATE runs SET status = ?, finished_at = ?, config_json = ?, source_id = COALESCE(source_id, ?)"
        " WHERE run_id = ?",
        (status, db.utcnow(), db.j(config), source_id, run_id),
    )
    return RunResult(
        run_id=run_id, source_id=source_id, status=status, duplicate=duplicate,
        document_ids=document_ids or [], reasons=reasons, stopped_after=stopped_after,
        receipts=load_receipts(conn, run_id=run_id),
    )  # fmt: skip


def process_source(
    conn: sqlite3.Connection,
    run_id: str,
    ingest: Any,
    *,
    stop_after: str | None = None,
    force: bool = False,
    keep_going: bool = False,
) -> RunResult:
    """Everything after intake. `keep_going` continues past a failed stage (the run stays 'failed')."""
    sid = ingest.source_id
    failed: list[str] = []
    held: list[str] = []
    notes: list[str] = []
    changed = not ingest.duplicate  # anything new upstream forbids skipping downstream stages

    def done(stopped: str | None = None) -> RunResult:
        bad = conn.execute(
            "SELECT stage, status, COALESCE(document_id, '') AS d FROM stage_receipts WHERE run_id = ?"
            " AND status IN ('failed', 'held')",
            (run_id,),
        ).fetchall()
        for b in bad:
            target = failed if b["status"] == "failed" else held
            label = f"{b['stage']} {b['d']}".strip()
            if not any(label in t for t in target):
                target.append(f"{label}: receipt status {b['status']}")
        if failed:
            status = "failed"
        elif held:
            status = "held"
        elif stopped:
            status = "stopped"
        else:
            status = "complete"
        return _finish(conn, run_id, sid, status, failed + held + notes, stopped, ingest.duplicate,
                       list(ingest.document_ids))  # fmt: skip

    def docs() -> list[sqlite3.Row]:
        return conn.execute(
            "SELECT document_id, filename, sha256, status, status_reason, page_count FROM documents"
            " WHERE source_id = ? ORDER BY part_index",
            (sid,),
        ).fetchall()

    try:
        if stop_after == "intake":
            return done("intake")

        # ---- scan: every attachment, before anything parses it
        from .security import scan_document

        for d in docs():
            last = conn.execute(
                "SELECT scan_id, result, sha256, scanner_version, signature_db, finished_at FROM scans"
                " WHERE document_id = ? ORDER BY scan_id DESC LIMIT 1",
                (d["document_id"],),
            ).fetchone()
            if (not force and d["status"] in PAST_GATE and last is not None and last["result"] == "clean"
                    and last["sha256"] == d["sha256"]):  # fmt: skip
                _note(conn, "scan", "skipped", run_id=run_id, source_id=sid, document_id=d["document_id"], detail={
                    "reason": "already scanned clean with the same sha256; use --force to scan again",
                    "scan_id": last["scan_id"], "result": last["result"], "sha256": last["sha256"],
                    "scanner_version": last["scanner_version"], "signature_db": last["signature_db"],
                    "scanned_at": last["finished_at"], "document_status": d["status"],
                })  # fmt: skip
                continue
            changed = True
            status, _ = _external(conn, "scan", lambda: scan_document,
                                  lambda fn, doc_id=d["document_id"]: fn(conn, doc_id, run_id=run_id),
                                  run_id=run_id, source_id=sid, document_id=d["document_id"])  # fmt: skip
            if status == "failed" and conn.execute(
                "SELECT status FROM documents WHERE document_id = ?", (d["document_id"],)
            ).fetchone()[0] in PAST_GATE:
                # the scan itself crashed: the document must not stay eligible on an old verdict
                conn.execute(
                    "UPDATE documents SET status = 'held', status_reason = ? WHERE document_id = ?",
                    ("scan stage failed; no current verdict", d["document_id"]),
                )
        eligible = []
        for d in docs():
            if d["status"] in PAST_GATE:
                eligible.append(d["document_id"])
            else:
                held.append(f"scan {d['document_id']} ({d['filename']}): {d['status']} - {d['status_reason']}")
        if stop_after == "scan":
            return done("scan")

        # ---- extract: only documents that passed the gate
        for d in docs():
            if d["document_id"] not in eligible:
                continue
            if not force and d["status"] in ("extracted", "unsupported"):
                n_pages = conn.execute("SELECT COUNT(*) FROM pages WHERE document_id = ?", (d["document_id"],)).fetchone()[0]
                n_units = conn.execute("SELECT COUNT(*) FROM units WHERE document_id = ?", (d["document_id"],)).fetchone()[0]
                _note(conn, "extract", "skipped", run_id=run_id, source_id=sid, document_id=d["document_id"],
                      counts={"page_count": d["page_count"], "pages": n_pages, "units": n_units},
                      detail={"reason": f"document already {d['status']}; use --force to extract again",
                              "document_status": d["status"]})  # fmt: skip
                if d["status"] == "unsupported":
                    # still not extracted: a repeat delivery must not turn a hold into "complete"
                    held.append(f"extract {d['document_id']} ({d['filename']}): unsupported - {d['status_reason']}")
                continue
            changed = True
            status, _ = _external(
                conn, "extract", _lazy("docintel.extract", "extract_document"),
                lambda fn, doc_id=d["document_id"]: fn(conn, doc_id, force=force, run_id=run_id),
                run_id=run_id, source_id=sid, document_id=d["document_id"],
            )  # fmt: skip
            now = conn.execute(
                "SELECT status, status_reason FROM documents WHERE document_id = ?", (d["document_id"],)
            ).fetchone()
            if now["status"] == "unsupported":
                notes.append(f"extract {d['document_id']} ({d['filename']}): unsupported type, stored but not extracted")
            elif now["status"] != "extracted" or status == "failed":
                failed.append(f"extract {d['document_id']} ({d['filename']}): document status {now['status']}"
                              f" - {now['status_reason'] or 'stage receipt ' + status}")  # fmt: skip
        if failed and not keep_going:
            return done()
        if stop_after == "extract":
            return done("extract")

        # ---- chunk
        recon = reconcile(conn, sid)
        if not force and not changed and recon["ok"] and recon["chunks"] > 0:
            _note(conn, "chunk", "skipped", run_id=run_id, source_id=sid,
                  counts={k: recon[k] for k in ("units", "chunks", "primary_links", "context_links")},
                  detail={"reason": "nothing upstream changed and every unit already has exactly one primary chunk"})  # fmt: skip
        else:
            changed = True
            status, _ = _external(conn, "chunk", _lazy("docintel.chunking", "chunk_source"),
                                  lambda fn: fn(conn, sid, run_id=run_id), run_id=run_id, source_id=sid)  # fmt: skip
            if status == "failed":
                failed.append("chunk: stage failed")
        if failed and not keep_going:
            return done()
        if stop_after == "chunk":
            return done("chunk")

        # ---- store_verify: always executed, never skipped
        verdict = store_verify(conn, sid, run_id=run_id)
        if not verdict["ok"]:
            failed.append("store_verify: " + "; ".join(verdict["problems"][:3]))
        if failed and not keep_going:
            return done()
        if stop_after == "store_verify":
            return done("store_verify")

        # ---- index, then the census (always re-read)
        own = index_census(conn, sid)
        if not force and not changed and own["ok"] and own["summary"]["chunks"] > 0:
            _note(conn, "index", "skipped", run_id=run_id, source_id=sid, counts=own["summary"],
                  detail={"reason": "nothing upstream changed and every chunk is already indexed (census re-read now)"})  # fmt: skip
        else:
            status, _ = _external(conn, "index", _lazy("docintel.index", "index_source"),
                                  lambda fn: fn(conn, sid, run_id=run_id), run_id=run_id, source_id=sid)  # fmt: skip
            if status == "failed":
                failed.append("index: stage failed")
            own = index_census(conn, sid)
        problems = list(own["problems"])
        module_census: Any = None
        try:
            module_census = _lazy("docintel.index", "census")()(conn, sid)
            problems += [f"index.census: {p}" for p in census_problems(module_census)]
        except Exception as exc:  # noqa: BLE001
            problems.append(f"index.census unavailable: {type(exc).__name__}: {exc}")
        if problems:
            _note(conn, "index", "failed", run_id=run_id, source_id=sid, counts=own["summary"],
                  error="index census not clean: " + "; ".join(problems[:6]),
                  detail={"census_problems": problems[:100]})  # fmt: skip
            failed.append("index census: " + "; ".join(problems[:3]))
        return done()
    except BaseException as exc:
        failed.append(f"pipeline interrupted: {type(exc).__name__}: {exc}")
        done()
        raise


def run_eml(
    conn: sqlite3.Connection,
    raw: bytes,
    *,
    channel: str,
    run_id: str | None = None,
    stop_after: str | None = None,
    force: bool = False,
    keep_going: bool = False,
) -> RunResult:
    if stop_after is not None and stop_after not in STAGES:
        raise ValueError(f"stop_after must be one of {', '.join(STAGES)}")
    run_id, ingest = begin_run(conn, raw, channel=channel, run_id=run_id,
                               options={"stop_after": stop_after, "force": force, "keep_going": keep_going})  # fmt: skip
    if ingest is None:
        row = conn.execute("SELECT config_json FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        reasons = db.unj(row["config_json"], {}).get("outcome", {}).get("reasons", [])
        return RunResult(run_id=run_id, source_id=None, status="failed", reasons=reasons,
                         receipts=load_receipts(conn, run_id=run_id))  # fmt: skip
    return process_source(conn, run_id, ingest, stop_after=stop_after, force=force, keep_going=keep_going)


# --------------------------------------------------------------------------- reading back / display


def load_receipts(conn: sqlite3.Connection, *, run_id: str | None = None, source_id: str | None = None) -> list[dict[str, Any]]:
    where, args = ("run_id = ?", [run_id]) if run_id else ("source_id = ?", [source_id])
    out = []
    for r in conn.execute(f"SELECT * FROM stage_receipts WHERE {where} ORDER BY receipt_id", args):
        d = dict(r)
        d["counts"] = db.unj(d.pop("counts_json"), {})
        d["detail"] = db.unj(d.pop("detail_json"), {})
        out.append(d)
    return out


def _facts(r: dict[str, Any]) -> str:
    c, d = r["counts"], r["detail"]
    parts: list[str] = []
    if r["stage"] == "intake":
        parts.append(f"eml sha256 {d.get('sha256')}")
        parts.append(f"{d.get('size_bytes', 0):,} bytes via {d.get('channel')}")
        if d.get("duplicate"):
            parts.append(f"DUPLICATE delivery #{c.get('delivery_count')} - no new rows")
        parts.append(f"messages {c.get('email_messages')}, attachments {c.get('documents')}, email units {c.get('units_email')}")
        for a in d.get("attachments") or []:
            parts.append(f"attachment {a.get('filename')}: sha256 {a.get('sha256')}, {a.get('size_bytes', 0):,} bytes")
    elif r["stage"] == "scan":
        parts.append(f"result {d.get('result')} -> document {d.get('document_status')}")
        parts.append(f"ClamAV {d.get('scanner_version')}, signatures {d.get('signature_db')}")
        if d.get("sha256"):
            parts.append(f"scanned sha256 {d['sha256']}")
        if d.get("signature_name"):
            parts.append(f"signature {d['signature_name']}")
        if d.get("findings"):
            parts.append("findings: " + "; ".join(f["message"] for f in d["findings"]))
    else:
        scalars = [f"{k} {v}" for k, v in c.items() if isinstance(v, int | float | str) and v not in ("", None)]
        if scalars:
            parts.append(", ".join(scalars[:14]))
    reason = d.get("reason")
    if reason and r["stage"] != "scan" or (r["stage"] == "scan" and reason and r["status"] != "ok"):
        parts.append(str(reason))
    if r.get("error") and r["error"] != reason:
        parts.append(f"error: {r['error']}")
    return "\n".join(parts)


_STATUS_STYLE = {"ok": "green", "complete": "green", "skipped": "cyan", "held": "yellow", "stopped": "yellow",
                 "failed": "red", "running": "magenta"}  # fmt: skip


def _styled(status: str) -> str:
    return f"[{_STATUS_STYLE.get(status, 'white')}]{status}[/]"


def print_report(conn: sqlite3.Connection, source_id: str, run_id: str | None = None, out: Console | None = None) -> None:
    """Everything shown here is read from the database now - nothing is carried over in memory."""
    from .intake import source_counts

    out = out or console
    src = conn.execute(
        "SELECT source_id, channel, sha256, size_bytes, received_at, delivery_count, last_delivered_at FROM sources"
        " WHERE source_id = ?",
        (source_id,),
    ).fetchone()
    if src is None:
        out.print(f"[red]source {source_id} not found[/red]")
        return
    em = conn.execute("SELECT * FROM emails WHERE source_id = ?", (source_id,)).fetchone()
    t = Table(title="Source email (as stored)", show_header=False, title_justify="left")
    t.add_column("k", style="bold")
    t.add_column("v", overflow="fold")
    for k, v in [
        ("source_id", src["source_id"]),
        ("eml sha256", src["sha256"]),
        ("eml size", f"{src['size_bytes']:,} bytes"),
        ("channel / received", f"{src['channel']} / {src['received_at']}"),
        ("deliveries", f"{src['delivery_count']} (last {src['last_delivered_at']})"),
        ("message-id", em["message_id"]),
        ("subject", em["subject"]),
        ("from", em["from_addr"]),
        ("to", ", ".join(db.unj(em["to_addrs"], []))),
        ("cc", ", ".join(db.unj(em["cc_addrs"], [])) or "-"),
        ("date", f"{em['date_raw']}  (UTC {em['date_utc']})"),
        ("in-reply-to / references", f"{em['in_reply_to'] or '-'} / {em['references_hdr'] or '-'}"),
    ]:
        t.add_row(k, str(v))
    out.print(t)

    t = Table(title="Conversation (chronological, 1 = oldest)", title_justify="left")
    for col in ("seq", "latest", "sender", "recipients", "sent (as written)", "sent UTC", "subject", "body chars", "offsets"):
        t.add_column(col, overflow="fold")
    for m in conn.execute("SELECT * FROM email_messages WHERE email_id = ? ORDER BY seq", (em["email_id"],)):
        t.add_row(str(m["seq"]), "yes" if m["is_latest"] else "", m["sender"] or "-", m["recipients"] or "-",
                  m["sent_raw"] or "-", m["sent_utc"] or "unknown", m["subject"] or "-", str(len(m["body"])),
                  f"{m['char_start']}-{m['char_end']}")  # fmt: skip
    out.print(t)

    t = Table(title="Attachments", title_justify="left")
    for col in ("document_id", "part", "filename / type", "size", "sha256 (decoded bytes)", "status", "pages", "last scan"):
        t.add_column(col, overflow="fold")
    for d in conn.execute(
        "SELECT document_id, part_index, filename, content_type, size_bytes, sha256, status, status_reason, page_count"
        " FROM documents WHERE source_id = ? ORDER BY part_index",
        (source_id,),
    ):
        s = conn.execute(
            "SELECT result, scanner, scanner_version, signature_db, signature_name, finished_at FROM scans"
            " WHERE document_id = ? ORDER BY scan_id DESC LIMIT 1",
            (d["document_id"],),
        ).fetchone()
        scan = "never scanned" if s is None else (
            f"{s['result']}{' (' + s['signature_name'] + ')' if s['signature_name'] else ''}\n{s['scanner']} "
            f"{s['scanner_version']}\nsignatures {s['signature_db']}\n{s['finished_at']}"
        )
        status = _styled(d["status"]) if d["status"] in _STATUS_STYLE else d["status"]
        if d["status_reason"]:
            status += f"\n{d['status_reason']}"
        t.add_row(d["document_id"], str(d["part_index"]), f"{d['filename']}\n{d['content_type']}",
                  f"{d['size_bytes']:,}", d["sha256"], status,
                  "-" if d["page_count"] is None else str(d["page_count"]), scan)  # fmt: skip
    out.print(t)

    run = None
    if run_id:
        run = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    if run is None:
        run = conn.execute(
            "SELECT * FROM runs WHERE source_id = ? ORDER BY started_at DESC LIMIT 1", (source_id,)
        ).fetchone()
    if run is not None:
        t = Table(title=f"Stage receipts for {run['run_id']}", title_justify="left", show_lines=True)
        for col in ("stage", "document", "status", "elapsed ms", "what the receipt records"):
            t.add_column(col, overflow="fold")
        total = 0
        for r in load_receipts(conn, run_id=run["run_id"]):
            total += r["duration_ms"] or 0
            t.add_row(r["stage"], r["document_id"] or "-", _styled(r["status"]), str(r["duration_ms"]), _facts(r))
        out.print(t)
        outcome = db.unj(run["config_json"], {}).get("outcome", {})
        line = f"run {run['run_id']}: {_styled(run['status'])}  (started {run['started_at']}, finished {run['finished_at']}, stage time {total} ms)"
        out.print(line)
        if run["status"] == "stopped":
            out.print(f"  stopped after '{outcome.get('stopped_after')}' on request - later stages were NOT run; this is not a complete run")
        if run["status"] == "running":
            out.print("  run never finished (process interrupted?) - not complete")
        for reason in outcome.get("reasons") or []:
            out.print(f"  - {reason}", markup=False)
    else:
        out.print("no pipeline run recorded for this source")

    counts = source_counts(conn, source_id)
    t = Table(title="Rows in the database for this source (counted now)", title_justify="left")
    names = list(counts)
    half = (len(names) + 1) // 2
    for col in ("table", "rows", "table ", "rows "):
        t.add_column(col)
    for i in range(half):
        right = names[i + half] if i + half < len(names) else None
        t.add_row(names[i], f"{counts[names[i]]:,}", right or "", f"{counts[right]:,}" if right else "")
    out.print(t)


def _exit_code(status: str) -> int:
    return {"complete": 0, "stopped": 0, "held": 2}.get(status, 1)


@app.command("run")
def run_cmd(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True, help="An .eml file.")],
    stop_after: str | None = typer.Option(None, "--stop-after", help=f"Stop after a stage: {', '.join(STAGES)}."),
    force: bool = typer.Option(False, "--force", help="Re-run stages even if their results already exist."),
    keep_going: bool = typer.Option(False, "--keep-going", help="Continue past a failed stage (the run stays failed)."),
    channel: str = typer.Option("eml_file", "--channel", help="Recorded intake channel."),
) -> None:
    """Run the whole chain on one email file and print the stage receipts."""
    if stop_after is not None and stop_after not in STAGES:
        console.print(f"[red]--stop-after must be one of: {', '.join(STAGES)}[/red]")
        raise typer.Exit(64)
    raw = path.read_bytes()
    conn = db.connect()
    t0 = time.monotonic()
    console.print(f"database: {get_settings().db_path}")
    result = run_eml(conn, raw, channel=channel, stop_after=stop_after, force=force, keep_going=keep_going)
    if result.source_id is None:
        console.print(f"[red]intake failed - nothing was stored[/red]: {'; '.join(result.reasons)}", markup=True)
        raise typer.Exit(1)
    print_report(conn, result.source_id, result.run_id)
    console.print(f"wall time {time.monotonic() - t0:.1f}s")
    raise typer.Exit(_exit_code(result.status))


@app.command("status")
def status_cmd(source_id: str | None = typer.Argument(None, help="Source to show; omit to list all sources.")) -> None:
    """Show what is durably stored (read from the database in this fresh process)."""
    conn = db.connect()
    console.print(f"database: {get_settings().db_path}")
    if source_id:
        if conn.execute("SELECT 1 FROM sources WHERE source_id = ?", (source_id,)).fetchone() is None:
            console.print(f"[red]source {source_id} not found[/red]")
            raise typer.Exit(1)
        print_report(conn, source_id)
        return
    t = Table(title="Sources", title_justify="left")
    for col in ("source_id", "subject", "received", "deliveries", "attachments (status)", "last run", "run status"):
        t.add_column(col, overflow="fold")
    rows = conn.execute(
        "SELECT s.source_id, s.received_at, s.delivery_count, e.subject FROM sources s LEFT JOIN emails e"
        " USING (source_id) ORDER BY s.received_at"
    ).fetchall()
    for s in rows:
        docs = conn.execute(
            "SELECT filename, status FROM documents WHERE source_id = ? ORDER BY part_index", (s["source_id"],)
        ).fetchall()
        run = conn.execute(
            "SELECT run_id, status FROM runs WHERE source_id = ? ORDER BY started_at DESC LIMIT 1", (s["source_id"],)
        ).fetchone()
        t.add_row(s["source_id"], s["subject"] or "-", s["received_at"], str(s["delivery_count"]),
                  "\n".join(f"{d['filename']} ({d['status']})" for d in docs) or "-",
                  run["run_id"] if run else "-", _styled(run["status"]) if run else "-")  # fmt: skip
    console.print(t)
    if not rows:
        console.print("no sources stored yet - run: docintel run <file.eml>")


@app.command("receipts")
def receipts_cmd(
    source_id: str,
    as_json: bool = typer.Option(False, "--json", help="Print every receipt for the source as JSON."),
) -> None:
    """All stage receipts recorded for a source, across runs."""
    conn = db.connect()
    rows = load_receipts(conn, source_id=source_id)
    if as_json:
        runs = [dict(r) for r in conn.execute("SELECT * FROM runs WHERE source_id = ? ORDER BY started_at", (source_id,))]
        for r in runs:
            r["config"] = db.unj(r.pop("config_json"), {})
        typer.echo(json.dumps({"source_id": source_id, "runs": runs, "receipts": rows}, indent=2, ensure_ascii=False))
        return
    t = Table(title=f"Receipts for {source_id}", title_justify="left", show_lines=True)
    for col in ("id", "run", "stage", "document", "status", "ms", "what the receipt records"):
        t.add_column(col, overflow="fold")
    for r in rows:
        t.add_row(str(r["receipt_id"]), r["run_id"] or "-", r["stage"], r["document_id"] or "-", _styled(r["status"]),
                  str(r["duration_ms"]), _facts(r))  # fmt: skip
    console.print(t)
