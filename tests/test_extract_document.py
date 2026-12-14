"""extract_document against a temporary store: refusal, corrupt input, unsupported type, and a
small generated PDF end to end (no LLM)."""

from __future__ import annotations

import hashlib
import io

import pytest

from docintel import db, ids
from docintel.extract import ExtractionRefused, extract_document
from docintel.extract.persist import detect_type
from docintel.extract.pipeline import ExtractionError, count_pdf_pages


@pytest.fixture
def conn(monkeypatch, tmp_path):
    monkeypatch.setenv("DOCINTEL_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("DOCINTEL_DB", raising=False)
    monkeypatch.setenv("DOCINTEL_VLM_PAGES", "none")
    monkeypatch.setenv("DOCINTEL_LLM_PROVIDER", "none")
    c = db.connect()
    yield c
    c.close()


def add_document(conn, data: bytes, *, filename="a.pdf", content_type="application/pdf", status="admitted") -> str:
    raw = b"raw email " + filename.encode() + hashlib.sha256(data).digest()
    sha, asha = hashlib.sha256(raw).hexdigest(), hashlib.sha256(data).hexdigest()
    sid, eid = ids.source_id(sha), ids.email_id(sha)
    did = ids.document_id(sha, 1, asha)
    now = db.utcnow()
    with db.transaction(conn):
        db.upsert(conn, "sources", {"source_id": sid, "channel": "eml_file", "sha256": sha, "size_bytes": len(raw), "raw": raw,
                                        "received_at": now, "delivery_count": 1, "last_delivered_at": now}, "source_id")  # fmt: skip
        db.upsert(conn, "emails", {"email_id": eid, "source_id": sid, "headers_json": "[]", "mime_tree": "{}"}, "email_id")
        db.upsert(conn, "documents", {"document_id": did, "source_id": sid, "email_id": eid, "part_index": 1, "filename": filename,
                                          "content_type": content_type, "sha256": asha, "size_bytes": len(data), "bytes": data,
                                          "status": status}, "document_id")  # fmt: skip
    return did


def failures(conn, did):
    return [(r["code"], r["page_no"]) for r in conn.execute("SELECT code, page_no FROM failures WHERE document_id=?", (did,))]


def status(conn, did):
    return conn.execute("SELECT status FROM documents WHERE document_id=?", (did,)).fetchone()["status"]


def text_pdf(pages: list[list[str]]) -> bytes:
    """A PDF with a native text layer, written with pypdfium2 (no extra dependency)."""
    import pypdfium2 as pdfium
    from pypdfium2 import raw

    pdf = pdfium.PdfDocument.new()
    font = raw.FPDFText_LoadStandardFont(pdf.raw, b"Helvetica")
    for lines in pages:
        page = pdf.new_page(595, 842)
        for n, line in enumerate(lines):
            obj = raw.FPDFPageObj_CreateTextObj(pdf.raw, font, 14)
            ws = (raw.FPDF_WCHAR * (len(line) + 1))(*[ord(ch) for ch in line], 0)
            raw.FPDFText_SetText(obj, ws)
            raw.FPDFPageObj_Transform(obj, 1, 0, 0, 1, 72, 760 - 24 * n)
            raw.FPDFPage_InsertObject(page.raw, obj)
        page.gen_content()
    buf = io.BytesIO()
    pdf.save(buf)
    return buf.getvalue()


@pytest.mark.parametrize("bad_status", ["received", "quarantined", "held", "failed", "unsupported"])
def test_refuses_documents_that_were_not_admitted(conn, bad_status):
    did = add_document(conn, b"%PDF-1.4 irrelevant", status=bad_status)
    with pytest.raises(ExtractionRefused):
        extract_document(conn, did)
    assert status(conn, did) == bad_status
    assert ("not_admitted", None) in failures(conn, did)
    assert conn.execute("SELECT COUNT(*) FROM pages WHERE document_id=?", (did,)).fetchone()[0] == 0


def test_unknown_document_is_refused(conn):
    with pytest.raises(ExtractionRefused):
        extract_document(conn, "doc_missing")


@pytest.mark.parametrize("data", [b"%PDF-1.7\nthis is not really a pdf\n%%EOF", b"%PDF-1.4\n" + b"\x00" * 2000])
def test_corrupt_pdf_fails_the_document(conn, data):
    did = add_document(conn, data)
    res = extract_document(conn, did)
    assert res.status == "failed"
    assert status(conn, did) == "failed"
    assert [c for c, _ in failures(conn, did)]
    assert conn.execute("SELECT COUNT(*) FROM pages WHERE document_id=?", (did,)).fetchone()[0] == 0


def test_truncated_pdf_never_ends_as_extracted(conn):
    good = text_pdf([["Hello world 123"], ["Second page 456"]])
    did = add_document(conn, good[: len(good) // 2])
    res = extract_document(conn, did)
    assert res.status == "failed" and status(conn, did) == "failed"


def test_count_pdf_pages_rejects_garbage():
    with pytest.raises(ExtractionError):
        count_pdf_pages(b"%PDF-1.7 nope")


def test_unsupported_type_is_recorded_not_dropped(conn):
    did = add_document(conn, b"PK\x03\x04 not an office file", filename="archive.zip", content_type="application/zip")
    res = extract_document(conn, did)
    assert res.status == "unsupported" and status(conn, did) == "unsupported"
    assert ("unsupported_type", None) in failures(conn, did)


def test_detect_type():
    assert detect_type(b"%PDF-1.7", "x.bin", None) == "pdf"
    assert detect_type(b"\x89PNG\r\n\x1a\n", None, None) == "image"
    assert detect_type(b"hello", "notes.txt", "text/plain") == "office"
    assert detect_type(b"MZ\x90", "setup.exe", "application/octet-stream") == "unsupported"


def test_native_text_pdf_end_to_end_resume_and_force(conn):
    did = add_document(conn, text_pdf([["Total assets 20,714", "Net liabilities (170,208)"], ["Second page 456"]]))
    res = extract_document(conn, did)
    assert res.status == "extracted", res.message
    assert (res.page_count, res.pages_extracted, res.pages_failed, res.unassigned_words) == (2, 2, 0, 0)
    assert status(conn, did) == "extracted"
    rows = conn.execute(
        "SELECT p.page_no, u.unit_id, u.text FROM units u JOIN pages p USING(page_id) "
        "WHERE u.document_id=? ORDER BY p.page_no, u.seq", (did,),
    ).fetchall()  # fmt: skip
    text = " ".join(r["text"] for r in rows)
    for token in ("20,714", "(170,208)", "456"):
        assert token in text
    meta = db.unj(conn.execute("SELECT meta_json FROM pages WHERE document_id=? AND page_no=1", (did,)).fetchone()[0])
    assert meta["vlm"]["used"] is False
    ids_before = [r["unit_id"] for r in rows]

    again = extract_document(conn, did)  # same revision: nothing is processed again
    assert again.status == "extracted" and again.pages_processed == 0 and again.pages_skipped == 2

    forced = extract_document(conn, did, force=True, pages=[2])
    assert forced.pages_processed == 1
    ids_after = [r["unit_id"] for r in conn.execute(
        "SELECT u.unit_id FROM units u JOIN pages p USING(page_id) WHERE u.document_id=? ORDER BY p.page_no, u.seq", (did,)
    )]  # fmt: skip
    assert ids_after == ids_before  # deterministic ids

    with pytest.raises(ExtractionError):
        extract_document(conn, did, pages=[3])
