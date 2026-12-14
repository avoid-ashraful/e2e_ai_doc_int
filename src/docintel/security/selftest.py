"""Negative and positive controls for the security gate, run against a throwaway data directory
with the real scanner. Used by `docintel scan selftest`."""

from __future__ import annotations

import os
import shutil
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import db
from ..config import get_settings
from .clamav import ScannerConfig, probe
from .fixtures import build_eml, eicar_bytes, make_pdf
from .scan import scan_document


@dataclass
class Case:
    name: str
    expected_result: str
    expected_status: str
    actual_result: str = ""
    actual_status: str = ""
    note: str = ""
    extra_ok: bool = True

    @property
    def passed(self) -> bool:
        return (
            self.actual_result == self.expected_result
            and self.actual_status == self.expected_status
            and self.extra_ok
        )


def run_selftest(keep: bool = False) -> dict[str, Any]:
    from .. import pipeline  # lazy: pipeline imports this package
    from ..intake import ingest_eml

    real = get_settings()
    real_cfg = ScannerConfig.from_settings()
    info = probe(real_cfg)
    tmp = Path(tempfile.mkdtemp(prefix="docintel-selftest-"))
    saved = {k: os.environ.get(k) for k in ("DOCINTEL_DATA_DIR", "DOCINTEL_DB", "DOCINTEL_CLAMAV_DB")}
    os.environ["DOCINTEL_DATA_DIR"] = str(tmp)
    os.environ["DOCINTEL_DB"] = str(tmp / "selftest.sqlite3")
    os.environ["DOCINTEL_CLAMAV_DB"] = str(real.clamav_db_dir)  # the real signatures, read-only use
    cases: list[Case] = []
    conn = db.connect()
    try:
        def doc_status(document_id: str) -> str:
            return conn.execute("SELECT status FROM documents WHERE document_id = ?", (document_id,)).fetchone()[0]

        def ingest(subject: str, filename: str, ctype: str, data: bytes) -> str:
            res = ingest_eml(conn, build_eml(subject, [(filename, ctype, data)]), channel="eml_file")
            return res.document_ids[0]

        # (a) anti-malware test file inside a generated email, through the pipeline
        case = Case("a. EICAR test attachment in a generated .eml (full pipeline to the scan gate)", "infected", "quarantined")
        run = pipeline.run_eml(
            conn, build_eml("selftest eicar", [("eicar.com", "application/octet-stream", eicar_bytes())]),
            channel="eml_file", stop_after="scan",
        )  # fmt: skip
        doc_id = run.document_ids[0]
        scan = conn.execute(
            "SELECT result, signature_name, detail FROM scans WHERE document_id = ? ORDER BY scan_id DESC", (doc_id,)
        ).fetchone()
        qpath = db.unj(scan["detail"], {}).get("quarantine_path")
        mode = stat.S_IMODE(os.stat(qpath).st_mode) if qpath and os.path.exists(qpath) else None
        # the extraction stage, if it is installed, must refuse this document
        try:
            from ..extract import extract_document
        except ImportError:
            refusal = "extract module not installed, refusal not exercised"
        else:
            try:
                extract_document(conn, doc_id)
                refusal = "extract returned without raising"
            except Exception as exc:  # noqa: BLE001
                refusal = f"extract refused: {type(exc).__name__}"
            if conn.in_transaction:
                conn.execute("ROLLBACK")
        units = conn.execute("SELECT COUNT(*) FROM units WHERE document_id = ?", (doc_id,)).fetchone()[0]
        pages = conn.execute("SELECT COUNT(*) FROM pages WHERE document_id = ?", (doc_id,)).fetchone()[0]
        case.actual_result, case.actual_status = scan["result"], doc_status(doc_id)
        case.extra_ok = mode == 0o400 and run.status == "held" and units == 0 and pages == 0
        case.note = (
            f"signature {scan['signature_name']}; run status {run.status}; quarantine copy mode "
            f"{oct(mode) if mode is not None else 'MISSING'}; {refusal}; pages/units stored for it: {pages}/{units}"
        )
        cases.append(case)

        # (b) clean control
        case = Case("b. clean generated PDF control", "clean", "admitted")
        run = pipeline.run_eml(
            conn, build_eml("selftest clean", [("control.pdf", "application/pdf", make_pdf())]),
            channel="eml_file", stop_after="scan",
        )  # fmt: skip
        doc_id = run.document_ids[0]
        scan = conn.execute(
            "SELECT result, scanner_version, signature_db FROM scans WHERE document_id = ? ORDER BY scan_id DESC",
            (doc_id,),
        ).fetchone()
        case.actual_result, case.actual_status = scan["result"], doc_status(doc_id)
        case.note = f"ClamAV {scan['scanner_version']}, signatures {scan['signature_db']}"
        cases.append(case)

        def direct(name: str, exp_result: str, filename: str, ctype: str, data: bytes, cfg: ScannerConfig) -> None:
            c = Case(name, exp_result, "held")
            d = ingest(name, filename, ctype, data)
            r = scan_document(conn, d, config=cfg)
            c.actual_result, c.actual_status, c.note = r.result, doc_status(d), (r.reason or "")[:160]
            cases.append(c)

        direct("c1. scanner unavailable (binary does not exist)", "error", "c1.pdf", "application/pdf",
               make_pdf("c1"), ScannerConfig.from_settings(binary=str(tmp / "no-such-clamscan")))  # fmt: skip
        empty = tmp / "empty-signature-db"
        empty.mkdir()
        direct("c2. signature database missing (empty directory)", "error", "c2.pdf", "application/pdf",
               make_pdf("c2"), ScannerConfig.from_settings(db_dir=empty))  # fmt: skip
        direct("d1. attachment over max_scan_bytes (docintel limit)", "unscannable", "d1.pdf", "application/pdf",
               make_pdf("d1", pad_to=50_000), ScannerConfig.from_settings(max_scan_bytes=10_000))  # fmt: skip
        direct("d2. attachment over the scanner's own size limit (alert-exceeds-max)", "unscannable", "d2.pdf",
               "application/pdf", make_pdf("d2", pad_to=3_000_000),
               ScannerConfig.from_settings(clam_max_bytes=1_000_000))  # fmt: skip
        direct("e1. zero-byte attachment", "unscannable", "e1.pdf", "application/pdf", b"",
               ScannerConfig.from_settings())  # fmt: skip
        pdf = make_pdf("e2", pad_to=20_000)
        direct("e2. truncated PDF (cut before its %%EOF)", "unscannable", "e2.pdf", "application/pdf",
               pdf[: len(pdf) // 2], ScannerConfig.from_settings())  # fmt: skip
        direct("e3. scanner timeout", "error", "e3.pdf", "application/pdf", make_pdf("e3"),
               ScannerConfig.from_settings(timeout_s=0.01))  # fmt: skip

        admitted = conn.execute("SELECT COUNT(*) FROM documents WHERE status = 'admitted'").fetchone()[0]
        total = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        scans = conn.execute("SELECT COUNT(*) FROM scans").fetchone()[0]
    finally:
        conn.close()
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        if not keep:
            shutil.rmtree(tmp, ignore_errors=True)
    return {
        "cases": cases,
        "ok": all(c.passed for c in cases) and admitted == 1,
        "scanner": {
            "binary": real_cfg.binary,
            "engine": info.engine_version,
            "signature_db": info.signature_db,
            "problem": info.problem,
        },
        "documents_total": total,
        "documents_admitted": admitted,
        "scan_rows": scans,
        "data_dir": str(tmp),
        "kept": keep,
    }
