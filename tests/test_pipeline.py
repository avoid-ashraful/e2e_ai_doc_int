from __future__ import annotations

import hashlib
import sys
import types

import pytest
from test_security_support import table_counts, use_tmp_store

from docintel import db, ids, pipeline
from docintel.security.fixtures import build_eml, eicar_bytes, make_pdf

THREAD = "Latest.\n\n-----Original Message-----\nFrom: A <a@example.invalid>\nSent: 1 December 2026 10:00 UTC\n\nOlder.\n"


@pytest.fixture
def conn(monkeypatch, tmp_path):
    c = use_tmp_store(monkeypatch, tmp_path, scanner_mode="smart")
    yield c
    c.close()


def install_fake_stages(monkeypatch, *, skip_unit=False, skip_vector=False, extract_fails=False, calls=None):
    """Stand-ins for the stages owned by other modules, writing real rows through the real schema."""
    calls = calls if calls is not None else []

    def extract_document(conn, document_id, *, pages=None, force=False, run_id=None):
        calls.append(("extract", document_id))
        doc = conn.execute("SELECT source_id, status FROM documents WHERE document_id = ?", (document_id,)).fetchone()
        if doc["status"] not in ("admitted", "extracted"):
            raise PermissionError("document is not admitted")
        if extract_fails:
            raise RuntimeError("renderer crashed (simulated)")
        rev, page = ids.revision_id("fake", 1), ids.page_id(document_id, 1)
        with db.transaction(conn):
            db.upsert(conn, "pages", {"page_id": page, "document_id": document_id, "page_no": 1,
                                      "status": "extracted", "unit_count": 1, "revision_id": rev}, "page_id")
            db.upsert(conn, "units", {"unit_id": ids.unit_id(page, 1), "source_id": doc["source_id"],
                                      "document_id": document_id, "page_id": page, "page_no": 1, "seq": 1,
                                      "kind": "paragraph", "text": "page text", "revision_id": rev}, "unit_id")
            conn.execute("UPDATE documents SET status = 'extracted', page_count = 1, revision_id = ? WHERE document_id = ?",
                         (rev, document_id))

    def chunk_source(conn, source_id, *, run_id=None):
        calls.append(("chunk", source_id))
        units = conn.execute("SELECT unit_id, text, revision_id FROM units WHERE source_id = ? ORDER BY unit_id",
                             (source_id,)).fetchall()
        with db.transaction(conn):
            conn.execute("DELETE FROM chunks WHERE source_id = ?", (source_id,))
            for n, u in enumerate(units[1:] if skip_unit else units, start=1):
                cid = ids.chunk_id(source_id, u["revision_id"], [u["unit_id"]])
                db.upsert(conn, "chunks", {"chunk_id": cid, "source_id": source_id, "revision_id": u["revision_id"],
                                           "kind": "narrative", "seq": n, "text": u["text"],
                                           "content_sha256": hashlib.sha256(u["text"].encode()).hexdigest()}, "chunk_id")
                db.upsert(conn, "chunk_units", {"chunk_id": cid, "unit_id": u["unit_id"], "role": "primary"},
                          ("chunk_id", "unit_id"))

    def index_source(conn, source_id, *, run_id=None):
        calls.append(("index", source_id))
        chunks = conn.execute("SELECT chunk_id, text, content_sha256 FROM chunks WHERE source_id = ? ORDER BY seq",
                              (source_id,)).fetchall()
        with db.transaction(conn):
            for n, c in enumerate(chunks):
                conn.execute("DELETE FROM chunk_fts WHERE chunk_id = ?", (c["chunk_id"],))
                conn.execute("INSERT INTO chunk_fts (chunk_id, text, context_text) VALUES (?,?,?)", (c["chunk_id"], c["text"], ""))
                if skip_vector and n == 0:
                    continue
                db.upsert(conn, "chunk_vectors", {"chunk_id": c["chunk_id"], "model": "fake", "dim": 1, "vector": b"\0\0\0\0",
                                                  "content_sha256": c["content_sha256"], "indexed_at": db.utcnow()}, "chunk_id")

    def census(conn, source_id):
        return {"chunks": conn.execute("SELECT COUNT(*) FROM chunks WHERE source_id = ?", (source_id,)).fetchone()[0],
                "missing_in_fts": [], "stale_vectors": [], "ok": True}

    for name, attrs in {
        "docintel.extract": {"extract_document": extract_document},
        "docintel.chunking": {"chunk_source": chunk_source},
        "docintel.index": {"index_source": index_source, "census": census},
    }.items():
        module = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(module, key, value)
        monkeypatch.setitem(sys.modules, name, module)
    return calls


def stages(result):
    return [(r["stage"], r["status"]) for r in result.receipts]


def clean_eml(subject="Clean"):
    return build_eml(subject, [("report.pdf", "application/pdf", make_pdf(subject))], body=THREAD)


def test_complete_run_then_safe_rerun(conn, monkeypatch):
    calls = install_fake_stages(monkeypatch)
    raw = clean_eml()
    first = pipeline.run_eml(conn, raw, channel="eml_file")
    assert first.status == "complete" and first.complete and not first.duplicate
    assert stages(first) == [("intake", "ok"), ("scan", "ok"), ("extract", "ok"), ("chunk", "ok"),
                             ("store_verify", "ok"), ("index", "ok")]  # fmt: skip
    run = conn.execute("SELECT * FROM runs WHERE run_id = ?", (first.run_id,)).fetchone()
    assert run["status"] == "complete" and run["source_id"] == first.source_id and run["finished_at"]
    verify = next(r for r in first.receipts if r["stage"] == "store_verify")
    assert verify["counts"]["units"] == 3 and verify["counts"]["chunks"] == 3 and verify["counts"]["primary_links"] == 3
    before, n_calls = table_counts(conn), len(calls)

    again = pipeline.run_eml(conn, raw, channel="eml_file")
    assert again.status == "complete" and again.duplicate
    assert stages(again) == [("intake", "ok"), ("scan", "skipped"), ("extract", "skipped"), ("chunk", "skipped"),
                             ("store_verify", "ok"), ("index", "skipped")]  # fmt: skip
    assert table_counts(conn) == before and len(calls) == n_calls
    assert conn.execute("SELECT delivery_count FROM sources").fetchone()[0] == 2

    forced = pipeline.run_eml(conn, raw, channel="eml_file", force=True)
    assert forced.status == "complete" and all(s == "ok" for _, s in stages(forced))
    assert {k: v for k, v in table_counts(conn).items() if k != "scans"} == {k: v for k, v in before.items() if k != "scans"}


def test_stop_after_scan_is_not_complete(conn, monkeypatch):
    calls = install_fake_stages(monkeypatch)
    res = pipeline.run_eml(conn, clean_eml(), channel="eml_file", stop_after="scan")
    assert res.status == "stopped" and res.stopped_after == "scan" and not res.complete
    assert stages(res) == [("intake", "ok"), ("scan", "ok")] and calls == []
    with pytest.raises(ValueError):
        pipeline.run_eml(conn, clean_eml(), channel="eml_file", stop_after="nonsense")


def test_quarantined_attachment_is_never_extracted_and_run_is_held(conn, monkeypatch):
    calls = install_fake_stages(monkeypatch)
    raw = build_eml("Mixed", [("eicar.com", "application/octet-stream", eicar_bytes()),
                              ("report.pdf", "application/pdf", make_pdf("mixed"))])  # fmt: skip
    res = pipeline.run_eml(conn, raw, channel="eml_file")
    assert res.status == "held" and not res.complete
    statuses = dict(conn.execute("SELECT filename, status FROM documents").fetchall())
    assert statuses == {"eicar.com": "quarantined", "report.pdf": "extracted"}
    bad = conn.execute("SELECT document_id FROM documents WHERE filename = 'eicar.com'").fetchone()[0]
    assert ("extract", bad) not in calls and [c for c in calls if c[0] == "extract"] != []
    assert conn.execute("SELECT COUNT(*) FROM units WHERE document_id = ?", (bad,)).fetchone()[0] == 0
    assert conn.execute("SELECT status FROM stage_receipts WHERE stage = 'scan' AND document_id = ?", (bad,)).fetchone()[0] == "held"
    assert any("quarantined" in r for r in res.reasons)

    only_bad = pipeline.run_eml(conn, build_eml("Bad only", [("e.com", "application/octet-stream", eicar_bytes())]),
                                channel="eml_file", stop_after="scan")  # fmt: skip
    assert only_bad.status == "held"


def test_missing_stage_module_fails_the_run_and_names_the_stage(conn, monkeypatch):
    install_fake_stages(monkeypatch)
    monkeypatch.setitem(sys.modules, "docintel.chunking", None)  # import now raises ImportError
    res = pipeline.run_eml(conn, clean_eml("No chunker"), channel="eml_file")
    assert res.status == "failed"
    assert stages(res) == [("intake", "ok"), ("scan", "ok"), ("extract", "ok"), ("chunk", "failed")]
    assert "stage 'chunk' is not available" in res.receipts[-1]["error"]
    assert conn.execute("SELECT status FROM runs WHERE run_id = ?", (res.run_id,)).fetchone()[0] == "failed"


def test_raising_stage_fails_the_run_and_can_be_retried(conn, monkeypatch):
    install_fake_stages(monkeypatch, extract_fails=True)
    raw = clean_eml("Retry")
    res = pipeline.run_eml(conn, raw, channel="eml_file")
    assert res.status == "failed" and stages(res)[-1] == ("extract", "failed")
    assert "renderer crashed" in res.receipts[-1]["error"]
    assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0
    install_fake_stages(monkeypatch)
    retry = pipeline.run_eml(conn, raw, channel="eml_file")
    assert retry.status == "complete" and retry.duplicate
    assert stages(retry) == [("intake", "ok"), ("scan", "skipped"), ("extract", "ok"), ("chunk", "ok"),
                             ("store_verify", "ok"), ("index", "ok")]  # fmt: skip


def test_unit_without_chunk_fails_store_verify(conn, monkeypatch):
    install_fake_stages(monkeypatch, skip_unit=True)
    res = pipeline.run_eml(conn, clean_eml("Lost unit"), channel="eml_file")
    assert res.status == "failed" and stages(res)[-1] == ("store_verify", "failed")
    assert "units_without_primary_chunk: 1" in res.receipts[-1]["error"]
    assert conn.execute("SELECT COUNT(*) FROM failures WHERE stage = 'store_verify'").fetchone()[0] >= 1


def test_chunk_missing_from_the_index_fails_the_census(conn, monkeypatch):
    install_fake_stages(monkeypatch, skip_vector=True)
    res = pipeline.run_eml(conn, clean_eml("Lost vector"), channel="eml_file")
    assert res.status == "failed" and stages(res)[-1] == ("index", "failed")
    assert "missing_vectors: 1" in res.receipts[-1]["error"]


def test_census_problem_reader():
    assert pipeline.census_problems({"chunks": 5, "missing_fts": [], "stale": 0, "ok": True}) == []
    found = pipeline.census_problems({"missing_fts": ["a"], "vectors": {"stale_ids": ["b", "c"]}, "ok": False})
    assert found == ["missing_fts: 1", "vectors.stale_ids: 2", "ok is False"]
    assert pipeline.census_problems(None)


def test_intake_failure_gives_a_failed_run_without_a_source(conn):
    res = pipeline.run_eml(conn, b"not an email", channel="eml_file")
    assert res.status == "failed" and res.source_id is None
    assert stages(res) == [("intake", "failed")]
    assert conn.execute("SELECT COUNT(*) FROM sources").fetchone()[0] == 0


def test_report_is_rendered_from_the_database(conn, monkeypatch):
    from rich.console import Console

    install_fake_stages(monkeypatch)
    res = pipeline.run_eml(conn, clean_eml("Report"), channel="eml_file")
    out = Console(record=True, width=220)
    pipeline.print_report(conn, res.source_id, out=out)
    text = out.export_text()
    sha = conn.execute("SELECT sha256 FROM sources").fetchone()[0]
    assert sha in text and "complete" in text and "9.9.9" in text and "store_verify" in text
