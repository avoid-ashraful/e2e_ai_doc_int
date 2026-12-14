"""Lexical (FTS5) and semantic (vector) index over the stored chunks, and the by-ID census.

Population rule: EVERY chunk of the source gets exactly one `chunk_fts` row and one `chunk_vectors`
row, including chunks that `docintel.chunking.is_eligible` marks ineligible (page furniture,
text-less figures). Eligibility is applied when ranking (`retrieve`), not by leaving rows out, so
"persisted chunk ids == lexical ids == vector ids" can be checked without exceptions.

Incremental rule: a chunk is skipped when its FTS row already holds exactly its text and context
and its vector row carries the chunk's current `content_sha256` and the configured model. Entries
whose chunk no longer exists are removed. FTS rows are written in one transaction; vectors are
committed batch by batch so an interrupted build resumes where it stopped.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from typing import Any

from .. import db, receipts
from ..config import get_settings
from . import embed as emb

EMBED_BATCH_WINDOWS = 64


@dataclass
class IndexResult:
    source_id: str
    status: str = "ok"  # ok | failed
    model: str = ""
    dim: int | None = None
    chunks: int = 0
    eligible: int = 0
    ineligible: int = 0
    fts_written: int = 0
    fts_unchanged: int = 0
    embedded: int = 0  # chunks for which a vector was computed in this call
    vectors_unchanged: int = 0
    windows_embedded: int = 0
    removed_fts: int = 0
    removed_vectors: int = 0
    failed_chunk_ids: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    census: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def _fts_rows(conn: sqlite3.Connection) -> dict[str, list[sqlite3.Row]]:
    rows: dict[str, list[sqlite3.Row]] = {}
    for r in conn.execute("SELECT rowid, chunk_id, text, context_text FROM chunk_fts"):
        rows.setdefault(r["chunk_id"], []).append(r)
    return rows


def census(conn: sqlite3.Connection, source_id: str) -> dict[str, Any]:
    """Reconcile, by ID and re-read from the database now: the source's chunk ids vs `chunk_fts`
    ids vs `chunk_vectors` ids. Orphans (index entries whose chunk does not exist) are global,
    because an entry without a chunk cannot be attributed to a source."""
    model = get_settings().embed_model
    chunks = {r["chunk_id"]: r for r in conn.execute(
        "SELECT chunk_id, content_sha256, text, context_text, COALESCE(json_extract(meta_json, '$.eligible'), 1) AS eligible"
        " FROM chunks WHERE source_id = ?", (source_id,))}  # fmt: skip
    all_ids = {r[0] for r in conn.execute("SELECT chunk_id FROM chunks")}
    fts = _fts_rows(conn)
    vectors = {r["chunk_id"]: r for r in conn.execute("SELECT chunk_id, content_sha256, model, dim, length(vector) AS n FROM chunk_vectors")}  # fmt: skip
    eligible = [c for c, r in chunks.items() if r["eligible"]]
    out: dict[str, Any] = {
        "source_id": source_id,
        "model": model,
        "indexed_population": "all chunks (eligible and ineligible); eligibility is applied when ranking",
        "chunks": len(chunks),
        "eligible": len(eligible),
        "ineligible": len(chunks) - len(eligible),
        "fts_entries": sum(1 for c in chunks if c in fts),
        "vector_entries": sum(1 for c in chunks if c in vectors),
        "eligible_fts_entries": sum(1 for c in eligible if c in fts),
        "eligible_vector_entries": sum(1 for c in eligible if c in vectors),
        "missing_fts": sorted(c for c in chunks if c not in fts),
        "duplicate_fts": sorted(c for c in chunks if len(fts.get(c, [])) > 1),
        "stale_fts": sorted(
            c for c, r in chunks.items()
            if c in fts and (fts[c][0]["text"] != r["text"] or (fts[c][0]["context_text"] or "") != (r["context_text"] or ""))
        ),
        "missing_vectors": sorted(c for c in chunks if c not in vectors),
        "stale_vectors": sorted(c for c, r in chunks.items() if c in vectors and vectors[c]["content_sha256"] != r["content_sha256"]),
        "model_mismatch_vectors": sorted(c for c in chunks if c in vectors and vectors[c]["model"] != model),
        "malformed_vectors_mismatch": sorted(c for c in chunks if c in vectors and vectors[c]["n"] != 4 * vectors[c]["dim"]),
        "orphan_fts": sorted(c for c in fts if c not in all_ids),
        "orphan_vectors": sorted(c for c in vectors if c not in all_ids),
    }  # fmt: skip
    problems = [f"{k}: {len(v)} (e.g. {v[0]})" for k, v in out.items() if isinstance(v, list) and v]
    if not chunks:
        problems.append("the source has no chunks, so nothing is indexed")
    out["problems"] = problems
    out["ok"] = not problems
    return out


def _embed_chunks(embedder: emb.Embedder, jobs: list[tuple[str, list[str]]]) -> tuple[dict[str, Any], dict[str, str]]:
    """Embed the windows of several chunks in one call; on failure fall back to one chunk at a time
    so a single bad chunk is named instead of failing the batch."""
    import numpy as np

    def run(batch: list[tuple[str, list[str]]]) -> dict[str, Any]:
        flat = [w for _, ws in batch for w in ws]
        matrix = embedder.embed_passages(flat)
        if matrix.shape[0] != len(flat) or not np.isfinite(matrix).all():
            raise ValueError(f"embedder returned {matrix.shape[0]} vectors for {len(flat)} texts or non-finite values")
        out, i = {}, 0
        for chunk_id, ws in batch:
            out[chunk_id] = emb.pool(matrix[i : i + len(ws)])
            i += len(ws)
        return out

    try:
        return run(jobs), {}
    except Exception:  # noqa: BLE001 - retried per chunk below
        done: dict[str, Any] = {}
        failed: dict[str, str] = {}
        for job in jobs:
            try:
                done.update(run([job]))
            except Exception as exc:  # noqa: BLE001
                failed[job[0]] = f"{type(exc).__name__}: {exc}"
        return done, failed


def index_source(conn: sqlite3.Connection, source_id: str, *, run_id: str | None = None,
                 embedder: emb.Embedder | None = None, force: bool = False) -> IndexResult:  # fmt: skip
    """Bring the lexical and vector index of one source in line with its stored chunks."""
    settings = get_settings()
    result = IndexResult(source_id=source_id, model=embedder.name if embedder else settings.embed_model)
    with receipts.stage(conn, "index", run_id=run_id, source_id=source_id) as r:
        chunks = conn.execute(
            "SELECT chunk_id, kind, text, context_text, content_sha256, meta_json FROM chunks WHERE source_id = ?"
            " ORDER BY seq", (source_id,)).fetchall()  # fmt: skip
        all_ids = {row[0] for row in conn.execute("SELECT chunk_id FROM chunks")}
        fts = _fts_rows(conn)
        vectors = {row["chunk_id"]: row for row in conn.execute("SELECT chunk_id, content_sha256, model FROM chunk_vectors")}

        # ---- lexical: one row per chunk holding exactly its current text and context
        drop_rowids = [row["rowid"] for cid, rows in fts.items() if cid not in all_ids for row in rows]
        result.removed_fts = len(drop_rowids)
        write_fts = []
        for c in chunks:
            rows = fts.get(c["chunk_id"], [])
            same = (len(rows) == 1 and rows[0]["text"] == c["text"]
                    and (rows[0]["context_text"] or "") == (c["context_text"] or ""))  # fmt: skip
            if same and not force:
                result.fts_unchanged += 1
                continue
            drop_rowids += [row["rowid"] for row in rows]
            write_fts.append((c["chunk_id"], c["text"], c["context_text"] or ""))
        orphan_vectors = [cid for cid in vectors if cid not in all_ids]
        with db.transaction(conn):
            conn.executemany("DELETE FROM chunk_fts WHERE rowid = ?", [(x,) for x in drop_rowids])
            conn.executemany("INSERT INTO chunk_fts (chunk_id, text, context_text) VALUES (?, ?, ?)", write_fts)
            conn.executemany("DELETE FROM chunk_vectors WHERE chunk_id = ?", [(x,) for x in orphan_vectors])
        result.fts_written, result.removed_vectors = len(write_fts), len(orphan_vectors)

        # ---- semantic: only chunks whose vector is missing, stale, or from another model
        todo: list[tuple[str, list[str], str]] = []
        capped: list[str] = []
        multi = 0
        for c in chunks:
            have = vectors.get(c["chunk_id"])
            if (not force and have is not None and have["content_sha256"] == c["content_sha256"]
                    and have["model"] == result.model):  # fmt: skip
                result.vectors_unchanged += 1
                continue
            pieces, was_capped = emb.embedding_windows(c["kind"], c["text"], c["context_text"], db.unj(c["meta_json"], {}))
            multi += len(pieces) > 1
            if was_capped:
                capped.append(c["chunk_id"])
            todo.append((c["chunk_id"], pieces, c["content_sha256"]))
        failed: dict[str, str] = {}
        if todo:
            try:
                embedder = embedder or emb.get_embedder(result.model)
                result.dim = embedder.dim
            except Exception as exc:  # noqa: BLE001 - every pending chunk is reported as failed
                failed = {cid: f"embedding model unavailable: {type(exc).__name__}: {exc}" for cid, _, _ in todo}
                todo = []
        batch: list[tuple[str, list[str], str]] = []
        size = 0
        for job in [*todo, None]:
            if job is not None:
                batch.append(job)
                size += len(job[1])
            if batch and (job is None or size >= EMBED_BATCH_WINDOWS):
                assert embedder is not None
                done, bad = _embed_chunks(embedder, [(cid, ws) for cid, ws, _ in batch])
                failed.update(bad)
                sha = {cid: s for cid, _, s in batch}
                with db.transaction(conn):
                    for cid, vector in done.items():
                        db.upsert(conn, "chunk_vectors", {
                            "chunk_id": cid, "model": embedder.name, "dim": int(vector.shape[0]),
                            "vector": emb.to_blob(vector), "content_sha256": sha[cid], "indexed_at": db.utcnow(),
                        }, "chunk_id")  # fmt: skip
                result.embedded += len(done)
                result.windows_embedded += sum(len(ws) for cid, ws, _ in batch if cid in done)
                batch, size = [], 0

        # ---- census, re-read after the commits
        report = census(conn, source_id)
        result.census = report
        result.chunks, result.eligible, result.ineligible = report["chunks"], report["eligible"], report["ineligible"]
        result.failed_chunk_ids = sorted(failed)
        if result.dim is None:
            row = conn.execute(
                "SELECT v.dim FROM chunk_vectors v JOIN chunks c USING (chunk_id) WHERE c.source_id = ? LIMIT 1",
                (source_id,),
            ).fetchone()
            result.dim = row[0] if row else None
        r.counts.update(
            chunks=report["chunks"], eligible=report["eligible"], ineligible=report["ineligible"],
            fts_entries=report["fts_entries"], vector_entries=report["vector_entries"],
            fts_written=result.fts_written, fts_unchanged=result.fts_unchanged, embedded=result.embedded,
            vectors_unchanged=result.vectors_unchanged, windows_embedded=result.windows_embedded,
            multi_window_chunks=multi, window_capped=len(capped), removed_fts=result.removed_fts,
            removed_vectors=result.removed_vectors, embedding_failed=len(failed),
            **{k: len(v) for k, v in report.items() if isinstance(v, list) and k != "problems"},
        )  # fmt: skip
        r.detail.update(
            model=result.model, dim=result.dim, forced=force,
            embedding_rule=f"context+text (tables: descriptor) in windows of <= {emb.WINDOW_CHARS} chars, mean-pooled, L2-normalised",
            census={k: (v[:100] if isinstance(v, list) else v) for k, v in report.items()},
            window_capped_chunk_ids=capped[:200],
        )  # fmt: skip
        if failed:
            r.detail["embedding_failed_chunk_ids"] = sorted(failed)
            r.detail["embedding_errors"] = dict(list(failed.items())[:20])
            result.errors.append(f"embedding failed for {len(failed)} chunk(s): " + ", ".join(sorted(failed)[:5]))
            for cid, message in list(failed.items())[:500]:
                receipts.record_failure(conn, stage="index", code="embedding_failed", run_id=run_id, source_id=source_id,
                                        message=f"{cid}: {message}")  # fmt: skip
        if not report["ok"]:
            result.errors.append("census not clean: " + "; ".join(report["problems"][:6]))
        if result.errors:
            result.status = r.status = "failed"
            r.error = " | ".join(result.errors)
    return result
