"""Database side of extraction: gatekeeping, per-page atomic commits, resumability, receipts."""

from __future__ import annotations

import pickle
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import ids, receipts
from ..config import get_settings
from ..db import j, transaction, unj
from . import geometry as geo
from .models import PageExtraction
from .pipeline import (
    ExtractionError,
    ExtractOptions,
    ImageSource,
    PdfSource,
    _check_pages,
    finalize_pages,
    revision_for,
    run_pages,
)

STAGE = "extract"
ALLOWED_STATUS = ("admitted", "extracted")


class ExtractionRefused(RuntimeError):
    """The document may not be extracted (unknown, or not admitted by the security scan)."""


@dataclass
class ExtractResult:
    document_id: str
    status: str  # extracted | incomplete | failed | unsupported
    revision_id: str | None = None
    page_count: int = 0
    pages_extracted: int = 0
    pages_blank: int = 0
    pages_failed: int = 0
    pages_missing: int = 0
    pages_processed: int = 0
    pages_skipped: int = 0
    units: int = 0
    units_by_kind: dict[str, int] = field(default_factory=dict)
    tables: int = 0
    cells: int = 0
    linked_tables: int = 0
    uncertain_units: int = 0
    uncertain_cells: int = 0
    unassigned_words: int = 0
    failures: int = 0
    llm: dict[str, Any] = field(default_factory=dict)
    duration_s: float = 0.0
    message: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


# --------------------------------------------------------------------------------------------
# type detection
# --------------------------------------------------------------------------------------------
_OFFICE_EXT = {".docx", ".xlsx", ".pptx", ".html", ".htm", ".md", ".csv", ".txt"}


def detect_type(data: bytes, filename: str | None, content_type: str | None) -> str:
    """pdf | image | office | unsupported - decided by content first, then by name."""
    head = data[:16]
    ext = Path(filename or "").suffix.lower()
    if data.lstrip()[:5].startswith(b"%PDF-"):
        return "pdf"
    if head.startswith(b"\x89PNG\r\n\x1a\n") or head[:3] == b"\xff\xd8\xff" or head[:4] in (b"II*\x00", b"MM\x00*"):
        return "image"
    if head[:4] == b"PK\x03\x04" and ext in (".docx", ".xlsx", ".pptx"):
        return "office"
    if ext == ".pdf" or (content_type or "").lower() == "application/pdf":
        return "pdf"  # claims to be a PDF: let the PDF path fail it explicitly
    if ext in (".html", ".htm", ".md", ".csv", ".txt") and b"\x00" not in data[:4096]:
        return "office"
    return "unsupported"


# --------------------------------------------------------------------------------------------
# writing
# --------------------------------------------------------------------------------------------
def _page_cache_path(doc_sha: str, revision: str, page_no: int) -> Path:
    return get_settings().cache_dir / "extract" / doc_sha[:16] / revision / f"p{page_no:04d}.pkl"


def _save_cache(doc_sha: str, revision: str, page: PageExtraction) -> None:
    path = _page_cache_path(doc_sha, revision, page.page_no)
    path.parent.mkdir(parents=True, exist_ok=True)
    png, page.image_png = page.image_png, None
    try:
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(page))
        tmp.replace(path)
    finally:
        page.image_png = png


def _load_cache(doc_sha: str, revision: str, page_no: int) -> PageExtraction | None:
    path = _page_cache_path(doc_sha, revision, page_no)
    if not path.exists():
        return None
    try:
        page = pickle.loads(path.read_bytes())
    except Exception:  # noqa: BLE001 - an unreadable cache entry is simply recomputed
        return None
    return page if isinstance(page, PageExtraction) else None


def _delete_page_rows(conn: sqlite3.Connection, document_id: str, page_id: str) -> int:
    """Remove everything this stage wrote for a page. Chunks built on those units are stale by
    definition, so they are removed too (the chunk stage must run again)."""
    unit_ids = [r[0] for r in conn.execute("SELECT unit_id FROM units WHERE page_id=?", (page_id,))]
    stale = 0
    if unit_ids:
        marks = ",".join("?" for _ in unit_ids)
        chunk_ids = [
            r[0] for r in conn.execute(f"SELECT DISTINCT chunk_id FROM chunk_units WHERE unit_id IN ({marks})", unit_ids)
        ]
        for cid in chunk_ids:
            conn.execute("DELETE FROM chunk_fts WHERE chunk_id=?", (cid,))
            conn.execute("DELETE FROM chunk_vectors WHERE chunk_id=?", (cid,))
            conn.execute("DELETE FROM chunk_units WHERE chunk_id=?", (cid,))
            conn.execute("DELETE FROM chunks WHERE chunk_id=?", (cid,))
        stale = len(chunk_ids)
    conn.execute("UPDATE tables SET continues_from=NULL WHERE continues_from IN (SELECT table_id FROM tables WHERE page_id=?)", (page_id,))
    conn.execute("UPDATE tables SET continues_to=NULL WHERE continues_to IN (SELECT table_id FROM tables WHERE page_id=?)", (page_id,))
    conn.execute("DELETE FROM table_cells WHERE table_id IN (SELECT table_id FROM tables WHERE page_id=?)", (page_id,))
    conn.execute("DELETE FROM tables WHERE page_id=?", (page_id,))
    conn.execute("DELETE FROM units WHERE page_id=?", (page_id,))
    return stale


def assign_ids(document_id: str, page: PageExtraction) -> None:
    pid = ids.page_id(document_id, page.page_no)
    for n, t in enumerate(page.tables, start=1):
        t.n = n
        t.table_id = ids.table_id(pid, n)


def persist_page(
    conn: sqlite3.Connection,
    doc: sqlite3.Row,
    page: PageExtraction,
    revision: str,
    *,
    run_id: str | None = None,
    write_links: bool = True,
) -> int:
    """Write one page atomically (delete the page's previous rows, insert the new ones, replace
    its failure rows). Returns the number of stale chunks that were invalidated."""
    settings = get_settings()
    document_id, source_id = doc["document_id"], doc["source_id"]
    pid = ids.page_id(document_id, page.page_no)
    image_rel = None
    if page.image_png is not None:
        out = settings.pages_dir / document_id / f"p{page.page_no:04d}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(page.image_png)
        page.image_png = None
        page.meta["image_path"] = str(out.relative_to(settings.data_dir))
    image_rel = page.meta.get("image_path")
    assign_ids(document_id, page)
    unit_ids = [ids.unit_id(pid, seq) for seq in range(1, len(page.units) + 1)]
    meta = dict(page.meta)
    meta["headings"] = [
        {"seq": i + 1, "font_pt": u.meta.get("font_pt")} for i, u in enumerate(page.units) if u.kind == "heading"
    ]
    with transaction(conn):
        stale = _delete_page_rows(conn, document_id, pid)
        conn.execute("DELETE FROM failures WHERE document_id=? AND page_no=? AND stage=?", (document_id, page.page_no, STAGE))
        conn.execute(
            "INSERT INTO pages (page_id, document_id, page_no, width_pt, height_pt, pdf_rotation, content_rotation,"
            " printed_label, image_path, image_sha256, dpi, status, failure_reason, unit_count, meta_json, revision_id)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(page_id) DO UPDATE SET width_pt=excluded.width_pt,"
            " height_pt=excluded.height_pt, pdf_rotation=excluded.pdf_rotation, content_rotation=excluded.content_rotation,"
            " printed_label=excluded.printed_label, image_path=excluded.image_path, image_sha256=excluded.image_sha256,"
            " dpi=excluded.dpi, status=excluded.status, failure_reason=excluded.failure_reason,"
            " unit_count=excluded.unit_count, meta_json=excluded.meta_json, revision_id=excluded.revision_id",
            (
                pid, document_id, page.page_no, round(page.width_pt, 3), round(page.height_pt, 3), page.pdf_rotation,
                page.content_rotation, page.printed_label, image_rel, page.image_sha256, page.dpi or None, page.status,
                page.failure_reason, len(page.units), j(meta), revision,
            ),
        )  # fmt: skip
        for seq, u in enumerate(page.units, start=1):
            readings = dict(u.readings)
            for k in ("pair", "vlm_only", "no_text", "layout_label"):
                if k in u.meta:
                    readings[f"_{k}"] = u.meta[k]
            conn.execute(
                "INSERT INTO units (unit_id, source_id, document_id, page_id, page_no, message_pk, seq, kind, text, bbox,"
                " heading_level, section_path, parent_unit_id, table_id, readings, confidence, uncertain,"
                " uncertainty_note, revision_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    unit_ids[seq - 1], source_id, document_id, pid, page.page_no, None, seq, u.kind, u.text,
                    j(geo.rounded(u.bbox)) if u.bbox else None, u.heading_level, j(u.section_path),
                    unit_ids[u.parent] if u.parent is not None and 0 <= u.parent < len(unit_ids) else None,
                    u.table.table_id if u.table is not None else None, j(readings), u.confidence,
                    1 if u.uncertain else 0, u.note, revision,
                ),
            )  # fmt: skip
            if u.table is None:
                continue
            t = u.table
            conn.execute(
                "INSERT INTO tables (table_id, document_id, page_id, page_no, unit_id, title, unit_scale, n_rows, n_cols,"
                " header_rows, bbox, markdown, logical_table_id, continues_from, continues_to, meta_json)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    t.table_id, document_id, pid, page.page_no, unit_ids[seq - 1], t.title, t.unit_scale, t.n_rows,
                    t.n_cols, t.header_rows, j(geo.rounded(t.bbox)) if t.bbox else None, t.markdown,
                    t.logical_table_id or t.table_id, None, None, j(t.meta),
                ),
            )  # fmt: skip
            conn.executemany(
                "INSERT INTO table_cells (cell_id, table_id, row_idx, col_idx, row_span, col_span, is_col_header,"
                " is_row_header, text, numeric_value, row_label, col_label, bbox, readings, uncertain)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                [
                    (
                        ids.cell_id(t.table_id, c.row, c.col), t.table_id, c.row, c.col, c.row_span, c.col_span,
                        1 if c.is_col_header else 0, 1 if c.is_row_header else 0, c.text, c.numeric_value, c.row_label,
                        c.col_label, j(geo.rounded(c.bbox)) if c.bbox else None,
                        j({**c.readings, **({"_note": c.note} if c.note else {})}), 1 if c.uncertain else 0,
                    )
                    for c in t.cells
                ],
            )  # fmt: skip
        if write_links:
            _write_links(conn, page)
        for code, message in page.failures:
            receipts.record_failure(
                conn, stage=STAGE, code=code, message=message, run_id=run_id, source_id=source_id,
                document_id=document_id, page_no=page.page_no,
            )  # fmt: skip
    return stale


def _write_links(conn: sqlite3.Connection, page: PageExtraction) -> None:
    """Continuation links are written only when the table on the other side already exists."""
    for t in page.tables:
        for col, other in (("continues_from", t.continues_from), ("continues_to", t.continues_to)):
            if other and conn.execute("SELECT 1 FROM tables WHERE table_id=?", (other,)).fetchone():
                conn.execute(f"UPDATE tables SET {col}=? WHERE table_id=?", (other, t.table_id))
                back = "continues_to" if col == "continues_from" else "continues_from"
                conn.execute(f"UPDATE tables SET {back}=? WHERE table_id=?", (t.table_id, other))


def _fail_document(conn, doc, receipt, status: str, code: str, message: str, run_id) -> ExtractResult:
    with transaction(conn):
        conn.execute("DELETE FROM failures WHERE document_id=? AND stage=? AND page_no IS NULL", (doc["document_id"], STAGE))
        conn.execute(
            "UPDATE documents SET status=?, status_reason=? WHERE document_id=?", (status, message, doc["document_id"])
        )
        receipts.record_failure(
            conn, stage=STAGE, code=code, message=message, run_id=run_id, source_id=doc["source_id"],
            document_id=doc["document_id"],
        )  # fmt: skip
    receipt.status = "failed" if status == "failed" else "held"
    receipt.error = message
    row = conn.execute("SELECT status FROM documents WHERE document_id=?", (doc["document_id"],)).fetchone()
    receipt.counts = {"document_status": row["status"]}
    return ExtractResult(document_id=doc["document_id"], status=status, message=message, failures=1)


# --------------------------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------------------------
def extract_document(
    conn: sqlite3.Connection,
    document_id: str,
    *,
    pages: list[int] | None = None,
    force: bool = False,
    run_id: str | None = None,
    options: ExtractOptions | None = None,
) -> ExtractResult:
    """Extract a stored document into pages / units / tables / table_cells.

    Refuses (ExtractionRefused + failure row) unless documents.status is 'admitted' or 'extracted'.
    A document that cannot be opened or enumerated becomes 'failed'; an unknown type becomes
    'unsupported'. The document is marked 'extracted' only when every physical page is
    'extracted' or 'blank' at the current revision."""
    t0 = time.monotonic()
    doc = conn.execute("SELECT * FROM documents WHERE document_id=?", (document_id,)).fetchone()
    with receipts.stage(conn, STAGE, run_id=run_id, document_id=document_id,
                        source_id=doc["source_id"] if doc else None) as receipt:  # fmt: skip
        if doc is None:
            receipts.record_failure(conn, stage=STAGE, code="unknown_document", run_id=run_id, document_id=None,
                                    message=f"no such document: {document_id}")  # fmt: skip
            raise ExtractionRefused(f"no such document: {document_id}")
        if doc["status"] not in ALLOWED_STATUS:
            message = (
                f"document {document_id} has status '{doc['status']}'; extraction only accepts documents the "
                f"security scan admitted (status 'admitted' or 'extracted')"
            )
            receipts.record_failure(conn, stage=STAGE, code="not_admitted", message=message, run_id=run_id,
                                    source_id=doc["source_id"], document_id=document_id)  # fmt: skip
            raise ExtractionRefused(message)

        kind = detect_type(doc["bytes"], doc["filename"], doc["content_type"])
        if kind == "unsupported":
            return _fail_document(
                conn, doc, receipt, "unsupported", "unsupported_type",
                f"attachment type not supported for extraction (filename={doc['filename']!r}, "
                f"content_type={doc['content_type']!r}); stored but not extracted", run_id,
            )  # fmt: skip
        options = options or ExtractOptions.from_env()
        if kind == "office":
            from .office import extract_office

            options.vlm_pages = "none"
            revision = revision_for(options)
            try:
                result_pages = extract_office(doc["bytes"], doc["filename"] or "document")
            except ExtractionError as exc:
                return _fail_document(conn, doc, receipt, "failed", exc.code, str(exc), run_id)
            page_count, wanted, todo, cached = len(result_pages), [p.page_no for p in result_pages], [], result_pages
            source = None
        else:
            revision = revision_for(options)
            try:
                source = PdfSource(doc["bytes"], options.dpi) if kind == "pdf" else ImageSource(doc["bytes"], options.dpi)
                page_count = source.page_count
                wanted = _check_pages(pages, page_count)
            except ExtractionError as exc:
                if exc.code == "missing_page":
                    receipts.record_failure(conn, stage=STAGE, code=exc.code, message=str(exc), run_id=run_id,
                                            source_id=doc["source_id"], document_id=document_id)  # fmt: skip
                    raise
                return _fail_document(conn, doc, receipt, "failed", exc.code, str(exc), run_id)
            # resumability: a page already committed at this revision is not processed again
            done = {
                r["page_no"]: r["status"]
                for r in conn.execute("SELECT page_no, status, revision_id FROM pages WHERE document_id=?", (document_id,))
                if r["revision_id"] == revision
            }
            todo, cached = [], []
            for n in wanted:
                page = None
                if not force and done.get(n) in ("extracted", "blank"):
                    page = _load_cache(doc["sha256"], revision, n)
                if page is None:
                    todo.append(n)
                else:
                    cached.append(page)

        with transaction(conn):
            conn.execute("UPDATE documents SET page_count=? WHERE document_id=?", (page_count, document_id))

        stale_chunks = 0

        def commit(page: PageExtraction) -> None:
            nonlocal stale_chunks
            _save_cache(doc["sha256"], revision, page)
            stale_chunks += persist_page(conn, doc, page, revision, run_id=run_id, write_links=False)

        processed = run_pages(source, todo, options, on_page=commit) if todo else []
        if kind == "office":
            for p in cached:
                stale_chunks += persist_page(conn, doc, p, revision, run_id=run_id, write_links=False)

        # cross-page pass over every page of the document that is available at this revision
        everything = {p.page_no: p for p in cached + processed}
        if kind != "office":
            for r in conn.execute("SELECT page_no, revision_id FROM pages WHERE document_id=?", (document_id,)):
                if r["page_no"] not in everything and r["revision_id"] == revision:
                    other = _load_cache(doc["sha256"], revision, r["page_no"])
                    if other is not None:
                        everything[r["page_no"]] = other
        all_pages = [everything[n] for n in sorted(everything)]
        for p in all_pages:
            assign_ids(document_id, p)
        fin = finalize_pages(all_pages, table_id_of=lambda _p, t: t.table_id)
        for p in all_pages:
            if kind != "office":
                _save_cache(doc["sha256"], revision, p)
            stale_chunks += persist_page(conn, doc, p, revision, run_id=run_id, write_links=False)
        with transaction(conn):
            for p in all_pages:
                _write_links(conn, p)

        # ---- read back what is actually committed
        res = summarize(conn, document_id, revision)
        res.pages_processed, res.pages_skipped = len(processed), len(cached) if kind != "office" else 0
        res.linked_tables = fin["linked_tables"]
        res.duration_s = round(time.monotonic() - t0, 2)
        if options.llm is not None:
            res.llm = {"provider": options.llm.provider, "model": options.llm.default_model, **options.llm.usage.as_dict()}
        else:
            res.llm = {"provider": None, "note": "no LLM used"}
        complete = res.pages_extracted + res.pages_blank == page_count and res.pages_failed == 0
        with transaction(conn):
            if complete:
                conn.execute(
                    "UPDATE documents SET status='extracted', status_reason=NULL, revision_id=? WHERE document_id=?",
                    (revision, document_id),
                )
            else:
                reason = (
                    f"extraction incomplete at {revision}: {res.pages_extracted} extracted, {res.pages_blank} blank, "
                    f"{res.pages_failed} failed, {res.pages_missing} not yet processed of {page_count} pages"
                )
                conn.execute(
                    "UPDATE documents SET status='admitted', status_reason=?, revision_id=NULL WHERE document_id=?",
                    (reason, document_id),
                )
        res.status = "extracted" if complete else "incomplete"
        receipt.status = "ok" if complete else ("failed" if res.pages_failed else "held")
        receipt.counts = {
            k: getattr(res, k)
            for k in (
                "page_count", "pages_extracted", "pages_blank", "pages_failed", "pages_missing", "pages_processed",
                "pages_skipped", "units", "tables", "cells", "linked_tables", "uncertain_units", "uncertain_cells",
                "unassigned_words", "failures",
            )
        }  # fmt: skip
        receipt.detail = {
            "revision_id": revision, "config": options.config(), "units_by_kind": res.units_by_kind, "llm": res.llm,
            "stale_chunks_invalidated": stale_chunks, "finalize": fin, "document_status": res.status,
        }  # fmt: skip
        return res


def summarize(conn: sqlite3.Connection, document_id: str, revision: str | None = None) -> ExtractResult:
    """Counts re-read from the database (never from memory)."""
    doc = conn.execute("SELECT page_count, revision_id FROM documents WHERE document_id=?", (document_id,)).fetchone()
    res = ExtractResult(document_id=document_id, status="unknown", revision_id=revision or (doc["revision_id"] if doc else None))
    res.page_count = (doc["page_count"] or 0) if doc else 0
    statuses = {}
    for r in conn.execute("SELECT page_no, status, revision_id, meta_json FROM pages WHERE document_id=?", (document_id,)):
        if revision is not None and r["revision_id"] != revision:
            continue
        statuses[r["page_no"]] = r["status"]
        res.unassigned_words += (unj(r["meta_json"], {}).get("conservation") or {}).get("unassigned", 0)
    res.pages_extracted = sum(1 for s in statuses.values() if s == "extracted")
    res.pages_blank = sum(1 for s in statuses.values() if s == "blank")
    res.pages_failed = sum(1 for s in statuses.values() if s == "failed")
    res.pages_missing = max(0, res.page_count - len(statuses))
    for r in conn.execute("SELECT kind, COUNT(*) n, SUM(uncertain) u FROM units WHERE document_id=? GROUP BY kind", (document_id,)):
        res.units_by_kind[r["kind"]] = r["n"]
        res.units += r["n"]
        res.uncertain_units += r["u"] or 0
    res.tables = conn.execute("SELECT COUNT(*) FROM tables WHERE document_id=?", (document_id,)).fetchone()[0]
    row = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(c.uncertain),0) FROM table_cells c JOIN tables t USING (table_id) WHERE t.document_id=?",
        (document_id,),
    ).fetchone()
    res.cells, res.uncertain_cells = row[0], row[1]
    res.linked_tables = conn.execute(
        "SELECT COUNT(*) FROM tables WHERE document_id=? AND continues_from IS NOT NULL", (document_id,)
    ).fetchone()[0]
    res.failures = conn.execute(
        "SELECT COUNT(*) FROM failures WHERE document_id=? AND stage=?", (document_id, STAGE)
    ).fetchone()[0]
    return res
