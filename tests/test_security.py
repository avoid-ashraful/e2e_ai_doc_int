from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest
from test_security_support import (
    FAKE_VERSION,
    REAL_SCANNER,
    fake_scanner,
    use_tmp_store,
)

from docintel import db
from docintel.intake import ingest_eml
from docintel.security import ScannerConfig, scan_document
from docintel.security.fixtures import build_eml, eicar_bytes, make_pdf
from docintel.security.precheck import structural_precheck


@pytest.fixture
def conn(monkeypatch, tmp_path):
    c = use_tmp_store(monkeypatch, tmp_path, scanner_mode=None)
    yield c
    c.close()


def stored(conn, name, ctype, data, subject=None):
    res = ingest_eml(conn, build_eml(subject or f"scan {name} {len(data)}", [(name, ctype, data)]), channel="eml_file")
    return res.document_ids[0]


def cfg(tmp_path, mode, **overrides):
    binary, dbdir = fake_scanner(tmp_path, mode)
    values = {"binary": binary, "db_dir": dbdir, "max_scan_bytes": 10_000_000, "timeout_s": 20.0}
    values.update(overrides)
    return ScannerConfig(**values)


def doc(conn, document_id):
    return conn.execute("SELECT status, status_reason FROM documents WHERE document_id = ?", (document_id,)).fetchone()


def test_clean_requires_exit_zero_and_ok_and_admits(conn, tmp_path):
    d = stored(conn, "ok.pdf", "application/pdf", make_pdf())
    res = scan_document(conn, d, config=cfg(tmp_path, "clean"))
    assert res.result == "clean" and res.status == "admitted" and res.admitted
    row = conn.execute("SELECT * FROM scans WHERE document_id = ?", (d,)).fetchone()
    assert row["result"] == "clean" and row["scanner"].startswith("ClamAV")
    assert row["scanner_version"] == "9.9.9" and row["signature_db"] == "12345 (Mon Dec 14 00:00:00 2026)"
    assert row["sha256"] == conn.execute("SELECT sha256 FROM documents WHERE document_id = ?", (d,)).fetchone()[0]
    limits, detail = db.unj(row["limits_json"]), db.unj(row["detail"])
    assert limits["alert_exceeds_max"] is True and limits["max_scan_bytes"] == 10_000_000
    assert detail["temp_file_sha256"] == row["sha256"] and detail["exit_code"] == 0
    assert "--alert-exceeds-max=yes" in detail["command"] and any(a.startswith("--database=") for a in detail["command"])
    assert detail["scanner_version_output"] == FAKE_VERSION and detail["precheck"]["is_pdf"]
    receipt = conn.execute("SELECT status FROM stage_receipts WHERE stage = 'scan'").fetchone()
    assert receipt["status"] == "ok" and doc(conn, d)["status_reason"] is None


def test_infected_is_quarantined_with_read_only_copy(conn, tmp_path):
    data = eicar_bytes()
    d = stored(conn, "eicar.com", "application/octet-stream", data)
    res = scan_document(conn, d, config=cfg(tmp_path, "infected"))
    assert res.result == "infected" and res.status == "quarantined" and res.signature_name == "Test.Fake.Signature"
    assert stat.S_IMODE(os.stat(res.quarantine_path).st_mode) == 0o400
    assert Path(res.quarantine_path).read_bytes() == data and res.sha256 in res.quarantine_path
    assert conn.execute("SELECT status FROM stage_receipts WHERE stage = 'scan'").fetchone()[0] == "held"
    assert conn.execute("SELECT code FROM failures").fetchone()[0] == "scan_infected"
    scan_document(conn, d, config=cfg(tmp_path, "infected"))  # scanning again is safe
    assert conn.execute("SELECT COUNT(*) FROM scans WHERE document_id = ?", (d,)).fetchone()[0] == 2


@pytest.mark.parametrize(
    ("mode", "expected", "fragment"),
    [
        ("no_verdict", "error", "without an OK verdict"),
        ("empty_file", "error", "without an OK verdict"),
        ("error", "error", "exit 2"),
        ("limit", "unscannable", "Limits.Exceeded"),
    ],
)
def test_anything_but_a_real_ok_is_held(conn, tmp_path, mode, expected, fragment):
    d = stored(conn, "x.pdf", "application/pdf", make_pdf(mode))
    res = scan_document(conn, d, config=cfg(tmp_path, mode))
    assert (res.result, res.status) == (expected, "held") and fragment in res.reason
    assert doc(conn, d)["status_reason"].startswith(expected)
    assert conn.execute("SELECT status FROM stage_receipts WHERE stage = 'scan'").fetchone()[0] in ("held", "failed")


def test_timeout_missing_binary_and_missing_database_are_held(conn, tmp_path):
    d = stored(conn, "x.pdf", "application/pdf", make_pdf())
    slow = scan_document(conn, d, config=cfg(tmp_path, "sleep", timeout_s=0.3))
    assert (slow.result, slow.status) == ("error", "held") and "timed out" in slow.reason
    missing = scan_document(conn, d, config=cfg(tmp_path, "clean", binary=str(tmp_path / "nope")))
    assert (missing.result, missing.status) == ("error", "held") and "not found" in missing.reason
    assert missing.scanner_version is None
    empty = tmp_path / "empty-db"
    empty.mkdir()
    nodb = scan_document(conn, d, config=cfg(tmp_path, "clean", db_dir=empty))
    assert (nodb.result, nodb.status) == ("error", "held") and "signature database" in nodb.reason
    gone = scan_document(conn, d, config=cfg(tmp_path, "clean", db_dir=tmp_path / "no-such-dir"))
    assert (gone.result, gone.status) == ("error", "held")
    stale = scan_document(conn, d, config=cfg(tmp_path, "clean", max_db_age_days=-1.0))
    assert (stale.result, stale.status) == ("error", "held") and "stale" in stale.reason
    assert conn.execute("SELECT COUNT(*) FROM scans").fetchone()[0] == 5
    assert conn.execute("SELECT COUNT(*) FROM scans WHERE result = 'clean'").fetchone()[0] == 0


def test_size_limit_zero_byte_and_truncated_files_are_held_even_if_scanner_says_ok(conn, tmp_path):
    big = stored(conn, "big.pdf", "application/pdf", make_pdf(pad_to=30_000))
    res = scan_document(conn, big, config=cfg(tmp_path, "clean", max_scan_bytes=10_000))
    assert (res.result, res.status) == ("unscannable", "held") and "max_scan_bytes" in res.reason
    zero = stored(conn, "zero.pdf", "application/pdf", b"")
    res = scan_document(conn, zero, config=cfg(tmp_path, "clean"))
    assert (res.result, res.status) == ("unscannable", "held") and "zero-byte" in res.reason
    pdf = make_pdf(pad_to=20_000)
    cut = stored(conn, "cut.pdf", "application/pdf", pdf[:10_000])
    res = scan_document(conn, cut, config=cfg(tmp_path, "clean"))
    assert (res.result, res.status) == ("unscannable", "held") and "%%EOF" in res.reason
    fake = stored(conn, "notes.pdf", "application/pdf", b"just some text, not a pdf")
    res = scan_document(conn, fake, config=cfg(tmp_path, "clean"))
    assert (res.result, res.status) == ("unscannable", "held") and "no %PDF header" in res.reason
    assert conn.execute("SELECT COUNT(*) FROM documents WHERE status = 'admitted'").fetchone()[0] == 0


def test_attachment_damaged_in_transit_is_held(conn, tmp_path):
    raw = build_eml("Cut", [("big.pdf", "application/pdf", make_pdf(pad_to=40_000))])
    res = ingest_eml(conn, raw[: len(raw) - 9_001], channel="smtp")
    out = scan_document(conn, res.document_ids[0], config=cfg(tmp_path, "clean"))
    assert out.status == "held" and out.result == "unscannable"


def test_stored_bytes_that_no_longer_match_their_hash_are_not_scanned(conn, tmp_path):
    d = stored(conn, "x.pdf", "application/pdf", make_pdf())
    conn.execute("UPDATE documents SET bytes = ? WHERE document_id = ?", (make_pdf("tampered"), d))
    res = scan_document(conn, d, config=cfg(tmp_path, "clean"))
    assert (res.result, res.status) == ("error", "held") and "do not match" in res.reason


def test_clean_rescan_keeps_extracted_status_but_bad_rescan_revokes_it(conn, tmp_path):
    d = stored(conn, "x.pdf", "application/pdf", make_pdf())
    scan_document(conn, d, config=cfg(tmp_path, "clean"))
    conn.execute("UPDATE documents SET status = 'extracted' WHERE document_id = ?", (d,))
    assert scan_document(conn, d, config=cfg(tmp_path, "clean")).status == "extracted"
    assert scan_document(conn, d, config=cfg(tmp_path, "infected")).status == "quarantined"


def test_structural_precheck_findings():
    pdf = make_pdf().replace(b"/Type /Catalog", b"/Type /Catalog /OpenAction 9 0 R /Names << /JavaScript 8 0 R >>")
    pre = structural_precheck(pdf, "application/pdf", "a.pdf")
    assert pre["is_pdf"] and pre["type_consistent"] and not pre["hold_reasons"]
    names = pre["pdf"]["active_content_names"]
    assert names["/JavaScript"] == 1 and names["/OpenAction"] == 1 and names["/Launch"] == 0
    assert {f["code"] for f in pre["findings"]} == {"pdf_active_content"}
    exe = structural_precheck(b"MZ" + b"\0" * 100, "image/png", "logo.png")
    assert exe["sniffed_type"] == "application/x-dosexec" and exe["type_consistent"] is False
    assert {f["code"] for f in exe["findings"]} == {"type_mismatch", "executable_content"}
    assert structural_precheck(b"", "application/pdf", "a.pdf")["hold_reasons"]


@pytest.mark.skipif(REAL_SCANNER is None, reason="real ClamAV with a signature database is not available")
def test_real_clamav_flags_the_test_file_and_passes_a_clean_pdf(conn):
    real = REAL_SCANNER
    assert "fake" not in real.binary
    bad = stored(conn, "eicar.com", "application/octet-stream", eicar_bytes())
    good = stored(conn, "ok.pdf", "application/pdf", make_pdf())
    r_bad = scan_document(conn, bad, config=real)
    r_good = scan_document(conn, good, config=real)
    assert (r_bad.result, r_bad.status) == ("infected", "quarantined") and "eicar" in r_bad.signature_name.lower()
    assert (r_good.result, r_good.status) == ("clean", "admitted")
