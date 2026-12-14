"""Fixture store for the web UI tests: a real intake of a small message, then hand-written rows for
every later stage (pages, units, a table continued over two pages, chunks, index entries, an answer)."""

from __future__ import annotations

import hashlib
import json
import os
import struct
from email.message import EmailMessage
from pathlib import Path

os.environ["DJANGO_SETTINGS_MODULE"] = "docintel.web.settings"
os.environ.setdefault("DOCINTEL_WEB_SECRET", "test-only-secret-key-for-the-docintel-web-ui-tests-0123456789")

import django

django.setup()

from docintel import db, ids
from docintel.intake import ingest_eml
from docintel.security.fixtures import make_pdf

HOSTILE_HTML = '<html><body><p>Hello</p><script>alert("xss-marker")</script><img src=x onerror="steal()"></body></html>'
HOSTILE_NAME = '../../evil "report";x.pdf'
BODY = (
    "Please answer:\n1. What was total income <b>in 2025</b>?\n2. What is the change?\n\n"
    "-----Original Message-----\nFrom: Analyst <analyst@example.invalid>\nSent: 1 December 2026 10:00 UTC\n"
    "To: Lead <lead@example.invalid>\nSubject: Accounts\n\nOlder message <script>alert('quoted')</script>.\n"
)
REV = "rev_fixture00001"


def build_message(filename: str = HOSTILE_NAME) -> tuple[bytes, bytes]:
    pdf = make_pdf("docintel web fixture")
    msg = EmailMessage()
    msg["From"] = "Lead <lead@example.invalid>"
    msg["To"] = "Team <team@example.invalid>"
    msg["Cc"] = "Audit <audit@example.invalid>"
    msg["Subject"] = "RE: Accounts <i>review</i> & questions"
    msg["Date"] = "Thu, 03 Dec 2026 11:30:00 +0530"
    msg["Message-ID"] = "<web-fixture-1@example.invalid>"
    msg.set_content(BODY)
    msg.add_alternative(HOSTILE_HTML, subtype="html")
    msg.add_attachment(pdf, maintype="application", subtype="pdf", filename=filename)
    return msg.as_bytes(), pdf


def use_store(monkeypatch, tmp_path: Path):
    data = tmp_path / "data"
    monkeypatch.setenv("DOCINTEL_DATA_DIR", str(data))
    monkeypatch.setenv("DOCINTEL_DB", str(data / "web.sqlite3"))
    return db.connect()


def seed_intake(conn, filename: str = HOSTILE_NAME) -> dict:
    raw, pdf = build_message(filename)
    res = ingest_eml(conn, raw, channel="eml_file")
    return {"source_id": res.source_id, "email_id": res.email_id, "document_id": res.document_ids[0], "raw": raw, "pdf": pdf}


def _png(path: Path, width: int, height: int) -> None:
    from PIL import Image, ImageDraw

    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (width, height), "white")
    ImageDraw.Draw(im).rectangle((20, 20, width - 20, 60), outline="black")
    im.save(path, "PNG")


def seed_extraction(conn, ctx: dict, data_dir: Path) -> dict:
    """4 physical pages declared; 3 stored (page 4 has no row). Page 2 and 3 carry one logical table."""
    doc, sid = ctx["document_id"], ctx["source_id"]
    pages = {n: ids.page_id(doc, n) for n in (1, 2, 3)}
    t2, t3 = ids.table_id(pages[2], 1), ids.table_id(pages[3], 1)
    units = {
        "h1": (1, 1, "heading", "Statement of income <script>alert('unit')</script>", [72, 40, 400, 60], 0, None, None),
        "p1": (1, 2, "paragraph", "Total income rose in the year.", [72, 70, 500, 120], 1, "apple_vision='rose' vs tesseract='r0se'", None),
        "x1": (1, 3, "other", "read only by the vision model", None, 1, "no location on the page", None),
        "t2": (2, 1, "table", "| Item | 2025 | 2024 |", [72, 80, 540, 300], 0, None, t2),
        "t3": (3, 1, "table", "| Item | 2025 | 2024 |", [72, 80, 540, 200], 1, "1 of 6 cells uncertain", t3),
    }
    unit_ids = {k: ids.unit_id(pages[v[0]], v[1]) for k, v in units.items()}
    with db.transaction(conn):
        for n, pid in pages.items():
            rel = f"pages/{doc}/p{n:04d}.png"
            _png(data_dir / rel, 612, 792)
            db.upsert(conn, "pages", {
                "page_id": pid, "document_id": doc, "page_no": n, "width_pt": 612.0, "height_pt": 792.0,
                "pdf_rotation": 0, "content_rotation": 90 if n == 3 else 0, "printed_label": str(n + 10),
                "image_path": rel, "image_sha256": "0" * 64, "dpi": 72, "status": "blank" if n == 99 else "extracted",
                "unit_count": sum(1 for u in units.values() if u[0] == n),
                "meta_json": db.j({"engines": ["apple_vision", "tesseract"], "ocr_agreement": {"agreement_rate": 0.91},
                                   "conservation": {"assigned": 40, "unassigned": 2, "duplicated": 0},
                                   "word_counts": {"apple_vision": 42, "tesseract": 41, "items": 1}}),
                "revision_id": REV,
            }, "page_id")  # fmt: skip
        for key, (page_no, seq, kind, text, bbox, unc, note, table_id) in units.items():
            db.upsert(conn, "units", {
                "unit_id": unit_ids[key], "source_id": sid, "document_id": doc, "page_id": pages[page_no], "page_no": page_no,
                "seq": seq, "kind": kind, "text": text, "bbox": db.j(bbox) if bbox else None, "heading_level": 1 if kind == "heading" else None,
                "section_path": db.j(["Accounts", "Income"]), "table_id": table_id,
                "readings": db.j({"apple_vision": text, "tesseract": text.replace("o", "0"), "_support": "1/2"}),
                "confidence": 0.5 if unc else 1.0, "uncertain": unc, "uncertainty_note": note, "revision_id": REV,
            }, "unit_id")  # fmt: skip
        for tid, page_no, key, frm, to in ((t2, 2, "t2", None, t3), (t3, 3, "t3", t2, None)):
            db.upsert(conn, "tables", {
                "table_id": tid, "document_id": doc, "page_id": pages[page_no], "page_no": page_no, "unit_id": unit_ids[key],
                "title": "Income by source" if page_no == 2 else None, "unit_scale": "£000", "n_rows": 3, "n_cols": 3,
                "header_rows": 1, "bbox": db.j([72, 80, 540, 300]), "markdown": "| Item | 2025 | 2024 |",
                "logical_table_id": t2, "continues_from": None, "continues_to": None,
                "meta_json": db.j({"continuation_reason": "same column headers, no new title"}),
            }, "table_id")  # fmt: skip
        conn.execute("UPDATE tables SET continues_to = ? WHERE table_id = ?", (t3, t2))
        conn.execute("UPDATE tables SET continues_from = ? WHERE table_id = ?", (t2, t3))
        cells = {
            t2: [(0, 0, 1, 1, 1, "Item", None), (0, 1, 1, 2, 1, "Year <b>ended</b>", None),  # colspan 2 header
                 (1, 0, 1, 1, 0, "Total income", None), (1, 1, 1, 1, 0, "1,250", "1250"), (1, 2, 1, 1, 0, "(1,100)", "-1100"),
                 (2, 0, 1, 1, 0, "Grants", None), (2, 1, 1, 1, 0, "300", "300")],  # r2c2 deliberately not stored
            t3: [(0, 0, 1, 1, 1, "Item", None), (0, 1, 1, 1, 1, "2025", None), (0, 2, 1, 1, 1, "2024", None),
                 (1, 0, 1, 1, 0, "Fees", None), (1, 1, 1, 1, 0, "950", "950"), (1, 2, 1, 1, 0, "8O0", None),
                 (2, 0, 1, 1, 0, "Other", None), (2, 1, 1, 1, 0, "-", None), (2, 2, 1, 1, 0, "12", "12")],
        }  # fmt: skip
        for tid, rows in cells.items():
            for r, c, rs, cs, hdr, text, num in rows:
                db.upsert(conn, "table_cells", {
                    "cell_id": ids.cell_id(tid, r, c), "table_id": tid, "row_idx": r, "col_idx": c, "row_span": rs, "col_span": cs,
                    "is_col_header": hdr, "is_row_header": int(c == 0 and not hdr), "text": text, "numeric_value": num,
                    "row_label": None if hdr else next(x[5] for x in rows if x[0] == r and x[1] == 0),
                    "col_label": "2025" if c == 1 else "2024" if c == 2 else None,
                    "bbox": db.j([100 + 120 * c, 100 + 30 * r, 200 + 120 * c, 125 + 30 * r]),
                    "readings": db.j({"apple_vision": text, "tesseract": text}), "uncertain": int(text == "8O0"),
                }, "cell_id")  # fmt: skip
        conn.execute("UPDATE documents SET status = 'extracted', page_count = 4, revision_id = ? WHERE document_id = ?", (REV, doc))
        conn.execute(
            "INSERT INTO failures (source_id, document_id, page_no, stage, code, message, created_at) VALUES (?,?,?,?,?,?,?)",
            (sid, doc, 4, "extract", "page_render_failed", "page 4 could not be rendered <b>(fixture)</b>", db.utcnow()),
        )
        conn.execute(
            "INSERT INTO stage_receipts (run_id, source_id, document_id, stage, status, started_at, finished_at, duration_ms,"
            " counts_json, detail_json, error) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            ("run_fixture", sid, doc, "extract", "held", db.utcnow(), db.utcnow(), 1234,
             db.j({"pages_extracted": 3, "pages_missing": 1, "items": 5}), "{}", "1 page missing"),
        )  # fmt: skip
    return {**ctx, "pages": pages, "units": unit_ids, "t2": t2, "t3": t3}


def seed_chunks(conn, ctx: dict, *, index: bool = True) -> dict:
    """One chunk per unit, except the 'other' unit on page 1 which is left without a chunk. One
    chunk is left out of the vector index and one vector is stale."""
    sid = ctx["source_id"]
    units = conn.execute("SELECT unit_id, text, kind, page_no, document_id, table_id FROM units WHERE source_id = ? ORDER BY unit_id", (sid,)).fetchall()
    chunk_ids = []
    with db.transaction(conn):
        prev = None
        for n, u in enumerate(units, start=1):
            if u["kind"] == "other":
                continue
            cid = ids.chunk_id(sid, REV, [u["unit_id"]])
            kind = "email_message" if u["document_id"] is None else "table" if u["kind"] == "table" else "narrative"
            sha = hashlib.sha256(u["text"].encode()).hexdigest()
            db.upsert(conn, "chunks", {
                "chunk_id": cid, "source_id": sid, "document_id": u["document_id"], "email_id": None if u["document_id"] else ctx["email_id"],
                "revision_id": REV, "kind": kind, "seq": n, "text": u["text"], "context_text": "Accounts > Income",
                "section_path": db.j(["Accounts"]), "page_start": u["page_no"], "page_end": u["page_no"], "table_id": u["table_id"],
                "prev_chunk_id": prev, "next_chunk_id": None, "content_sha256": sha, "meta_json": db.j({"eligible": True}),
            }, "chunk_id")  # fmt: skip
            if prev:
                conn.execute("UPDATE chunks SET next_chunk_id = ? WHERE chunk_id = ?", (cid, prev))
            db.upsert(conn, "chunk_units", {"chunk_id": cid, "unit_id": u["unit_id"], "role": "primary"}, ("chunk_id", "unit_id"))
            if prev:
                first_unit = conn.execute("SELECT unit_id FROM chunk_units WHERE chunk_id = ?", (prev,)).fetchone()[0]
                db.upsert(conn, "chunk_units", {"chunk_id": cid, "unit_id": first_unit, "role": "context"}, ("chunk_id", "unit_id"))
            prev = cid
            chunk_ids.append(cid)
        if index:
            for i, cid in enumerate(chunk_ids):
                row = conn.execute("SELECT text, context_text, content_sha256 FROM chunks WHERE chunk_id = ?", (cid,)).fetchone()
                conn.execute("INSERT INTO chunk_fts (chunk_id, text, context_text) VALUES (?,?,?)", (cid, row["text"], row["context_text"]))
                if i == 0:
                    continue  # missing vector
                sha = "stale" if i == 1 else row["content_sha256"]
                db.upsert(conn, "chunk_vectors", {"chunk_id": cid, "model": "fixture", "dim": 2, "vector": struct.pack("<2f", 1.0, 0.0),
                                                  "content_sha256": sha, "indexed_at": db.utcnow()}, "chunk_id")  # fmt: skip
    return {**ctx, "chunks": chunk_ids}


def seed_answers(conn, ctx: dict) -> dict:
    sid, t2 = ctx["source_id"], ctx["t2"]
    q1 = ids.question_id(sid, "What was total income in 2025?")
    q2 = ids.question_id(sid, "What is the change?")
    cell = ids.cell_id(t2, 1, 1)
    claims = [
        {"claim_id": "c1", "text": "Total income was £1,250k <script>alert('claim')</script>", "kind": "reported", "value": "1250",
         "unit": "£000", "period": "2025", "scope": "group",
         "citations": [{"source": "pdf", "chunk_id": ctx["chunks"][-1], "unit_id": ctx["units"]["t2"], "page_no": 2, "printed_label": "12",
                        "table_id": t2, "cell_id": cell, "row_label": "Total income", "col_label": "2025",
                        "bbox": [220, 130, 320, 155], "quote": "1,250"}],
         "calculation": None, "verification": {"status": "verified", "checks": [{"name": "value_in_cell", "ok": True, "detail": "1,250"}]}},
        {"claim_id": "c2", "text": "Change is 150", "kind": "calculated", "value": 150, "unit": "£000", "period": None, "scope": None,
         "citations": [{"source": "pdf", "unit_id": ctx["units"]["p1"], "page_no": 1},
                       {"source": "email", "message_seq": 2, "message_date": "2026-12-03", "quote": "What is the change?"},
                       {"source": "pdf", "cell_id": "no-such-cell", "page_no": 7}],
         "calculation": {"formula": "a - b", "operands": [{"label": "2025", "value": 1250, "cell_id": cell}, {"label": "2024", "value": 1100}], "result": 150},
         "verification": {"status": "failed", "checks": [{"name": "recompute", "ok": False, "detail": "expected 150"}]}},
    ]  # fmt: skip
    evidence = [{"chunk_id": ctx["chunks"][-1], "rank": 1, "kind": "table", "page_start": 2, "page_end": 3,
                 "text": "| Item | 2025 |", "context_text": "Income by source", "scores": {"bm25": 3.2, "fused": 0.03, "items": 1}}]  # fmt: skip
    with db.transaction(conn):
        for qid, label, text in ((q1, "Q1", "What was total income in 2025?"), (q2, "Q2", "What is the change?")):
            db.upsert(conn, "questions", {"question_id": qid, "source_id": sid, "label": label, "text": text, "origin": "email",
                                          "message_pk": None, "created_at": db.utcnow()}, "question_id")  # fmt: skip
        db.upsert(conn, "answers", {
            "answer_id": f"{sid}:a:1", "source_id": sid, "question_id": q1, "question_text": "What was total income in 2025?",
            "status": "partially_supported", "answer_text": "Total income was £1,250k.", "claims_json": json.dumps(claims),
            "evidence_json": json.dumps(evidence),
            "verification_json": json.dumps({"status": "unverified", "summary": "1 of 2 claims verified", "checks": [{"name": "all_cited", "ok": True}]}),
            "provider": "fixture", "model": "none", "usage_json": json.dumps({"input_tokens": 10, "items": 2}), "duration_ms": 1500,
            "created_at": db.utcnow(),
        }, "answer_id")  # fmt: skip
        # a free-text answer whose stored JSON is damaged or oddly shaped: the page must still render
        db.upsert(conn, "answers", {
            "answer_id": f"{sid}:a:2", "source_id": sid, "question_id": None, "question_text": "Odd one?", "status": "failed",
            "answer_text": None, "claims_json": '[{"text": 5, "citations": "nope", "verification": []}, "just a string", null]',
            "evidence_json": "{not json", "verification_json": "[1, 2]", "provider": None, "model": None, "usage_json": '"text"',
            "duration_ms": None, "created_at": db.utcnow(),
        }, "answer_id")  # fmt: skip
    return {**ctx, "q1": q1, "q2": q2, "cell": cell}
