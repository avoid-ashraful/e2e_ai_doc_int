"""scan_document: the security gate between intake and extraction (R02).

Outcomes
    clean        exit 0 and a real "OK" from ClamAV for these exact bytes, and no structural hold
                 -> documents.status 'admitted'
    infected     a malware signature matched -> 'quarantined' (+ 0400 copy in the quarantine dir)
    unscannable  zero-byte, truncated/incomplete, over a size limit, scanner limit exceeded -> 'held'
    error        scanner or signatures missing/stale, timeout, scanner error, hash mismatch -> 'held'
A `scans` row is written every time. Nothing is ever clean by default.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import db, ids, receipts
from ..config import get_settings
from .clamav import SCANNER_NAME, ScannerConfig, probe, run_clamscan
from .precheck import structural_precheck

KEEP_STATUS_WHEN_CLEAN = ("extracted", "unsupported")  # a clean re-scan must not undo later stages


@dataclass
class ScanResult:
    document_id: str
    result: str  # clean | infected | error | unscannable
    status: str  # documents.status after the scan
    reason: str | None
    signature_name: str | None
    scanner: str
    scanner_version: str | None
    signature_db: str | None
    sha256: str
    size_bytes: int
    scan_id: int | None
    duration_ms: int
    quarantine_path: str | None = None

    @property
    def admitted(self) -> bool:
        return self.result == "clean"


def _quarantine(data: bytes, sha: str) -> str:
    qdir = get_settings().quarantine_dir
    qdir.mkdir(parents=True, exist_ok=True)
    os.chmod(qdir, 0o700)
    path = qdir / f"{sha}.quarantined"
    if path.exists() and ids.sha256_hex(path.read_bytes()) == sha:
        return str(path)
    if path.exists():
        os.chmod(path, 0o600)
        path.unlink()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o400)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.chmod(path, 0o400)
    return str(path)


def _mime_incomplete(conn: sqlite3.Connection, email_id: str, part_index: int) -> list[str]:
    row = conn.execute("SELECT mime_tree FROM emails WHERE email_id = ?", (email_id,)).fetchone()
    if row is None:
        return []
    try:
        tree = json.loads(row["mime_tree"])
    except (TypeError, ValueError):
        return ["MIME tree unreadable"]
    stack = [tree]
    while stack:
        node = stack.pop()
        if node.get("index") == part_index and "children" not in node:
            return list(node.get("incomplete") or [])
        stack.extend(node.get("children") or [])
    return []


def scan_document(
    conn: sqlite3.Connection,
    document_id: str,
    *,
    run_id: str | None = None,
    config: ScannerConfig | None = None,
) -> ScanResult:
    cfg = config or ScannerConfig.from_settings()
    doc = conn.execute(
        "SELECT document_id, source_id, email_id, part_index, filename, content_type, sha256, size_bytes,"
        " bytes, status FROM documents WHERE document_id = ?",
        (document_id,),
    ).fetchone()
    if doc is None:
        raise KeyError(f"document {document_id} not found")

    with receipts.stage(conn, "scan", run_id=run_id, source_id=doc["source_id"], document_id=document_id) as receipt:
        started, t0 = db.utcnow(), time.monotonic()
        data = bytes(doc["bytes"])
        actual_sha = ids.sha256_hex(data)
        timings: dict[str, int] = {}
        detail: dict[str, Any] = {"filename": doc["filename"], "recorded_sha256": doc["sha256"]}

        pre = structural_precheck(data, doc["content_type"], doc["filename"])
        mime_incomplete = _mime_incomplete(conn, doc["email_id"], doc["part_index"])
        hold_reasons = list(pre["hold_reasons"])
        if mime_incomplete:
            hold_reasons.append("MIME part incomplete or damaged in transit: " + ", ".join(mime_incomplete))
        detail["precheck"] = pre
        detail["mime_incomplete"] = mime_incomplete

        info = probe(cfg)
        detail["scanner_binary"] = cfg.binary
        detail["signature_db_dir"] = str(cfg.db_dir)
        detail["signature_db_files"] = info.db_files
        detail["scanner_version_output"] = info.raw_version
        if info.db_newest_mtime:
            detail["signature_db_age_days"] = round((time.time() - info.db_newest_mtime) / 86400, 2)

        result: str
        reason: str | None = None
        signature: str | None = None
        scanner_verdict: str | None = None

        if actual_sha != doc["sha256"] or len(data) != doc["size_bytes"]:
            result, reason = "error", "stored bytes do not match the recorded sha256/size; not scanned"
        elif len(data) == 0:
            result, reason = "unscannable", "zero-byte attachment"
        elif len(data) > cfg.max_scan_bytes:
            result = "unscannable"
            reason = f"attachment size {len(data)} exceeds max_scan_bytes {cfg.max_scan_bytes}; not scanned"
        elif not info.available:
            result, reason = "error", info.problem
        else:
            tmpdir = tempfile.mkdtemp(prefix="docintel-scan-")  # 0700, owner only
            try:
                t1 = time.monotonic()
                tmp = Path(tmpdir) / f"{actual_sha}.bin"
                fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, "wb") as fh:
                    fh.write(data)
                    fh.flush()
                    os.fsync(fh.fileno())
                temp_sha = ids.sha256_hex(tmp.read_bytes())
                timings["tempfile_ms"] = int((time.monotonic() - t1) * 1000)
                detail["temp_file_sha256"] = temp_sha
                if temp_sha != doc["sha256"]:
                    result, reason = "error", "temporary scan file does not match the recorded sha256; not scanned"
                else:
                    verdict = run_clamscan(cfg, tmp)
                    timings["clamscan_ms"] = verdict.duration_ms
                    scanner_verdict = verdict.verdict
                    detail["exit_code"] = verdict.exit_code
                    detail["raw_output"] = verdict.output.replace(tmpdir + os.sep, "")[-4000:]
                    detail["command"] = [a.replace(tmpdir + os.sep, "") for a in verdict.command]
                    if verdict.verdict == "clean":
                        if hold_reasons:
                            result = "unscannable"
                            reason = "; ".join(hold_reasons) + " (scanner itself reported no signature match)"
                        else:
                            result = "clean"
                    elif verdict.verdict == "infected":
                        result, reason, signature = "infected", verdict.reason, verdict.signature
                    elif verdict.verdict == "limit_exceeded":
                        result, reason, signature = "unscannable", verdict.reason, verdict.signature
                    else:
                        result, reason = "error", verdict.reason
            finally:
                shutil.rmtree(tmpdir, ignore_errors=True)
        if result != "clean" and result != "infected" and hold_reasons and reason not in hold_reasons:
            extra = [h for h in hold_reasons if h not in (reason or "")]
            if extra:
                reason = "; ".join([reason or "", *extra]).strip("; ")

        if result == "clean":
            new_status = doc["status"] if doc["status"] in KEEP_STATUS_WHEN_CLEAN else "admitted"
            status_reason = None
        elif result == "infected":
            new_status, status_reason = "quarantined", reason
        else:
            new_status, status_reason = "held", f"{result}: {reason}"

        quarantine_path = None
        if result == "infected":
            quarantine_path = _quarantine(data, actual_sha)
            detail["quarantine_path"] = quarantine_path
            detail["quarantine_mode"] = oct(os.stat(quarantine_path).st_mode & 0o777)

        detail.update(scanner_verdict=scanner_verdict, hold_reasons=hold_reasons, reason=reason)
        timings["total_ms"] = int((time.monotonic() - t0) * 1000)
        detail["timings"] = timings
        finished = db.utcnow()

        with db.transaction(conn):
            cur = conn.execute(
                "INSERT INTO scans (document_id, sha256, scanner, scanner_version, signature_db, result,"
                " signature_name, detail, limits_json, started_at, finished_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (document_id, actual_sha, SCANNER_NAME, info.engine_version, info.signature_db, result,
                 signature, db.j(detail), db.j(cfg.limits()), started, finished),
            )  # fmt: skip
            scan_id = cur.lastrowid
            if result == "clean" and new_status == doc["status"]:
                pass  # already past the gate; leave later-stage status untouched
            else:
                conn.execute(
                    "UPDATE documents SET status = ?, status_reason = ? WHERE document_id = ?",
                    (new_status, status_reason, document_id),
                )
            if result != "clean":
                receipts.record_failure(
                    conn, stage="scan", code=f"scan_{result}", message=reason or result, run_id=run_id,
                    source_id=doc["source_id"], document_id=document_id,
                )  # fmt: skip

        # re-read what was committed
        stored = conn.execute("SELECT result, sha256 FROM scans WHERE scan_id = ?", (scan_id,)).fetchone()
        now = conn.execute("SELECT status, status_reason FROM documents WHERE document_id = ?", (document_id,)).fetchone()
        if stored is None or stored["result"] != result:
            raise RuntimeError("scan row was not committed as written")
        if result != "clean" and now["status"] in ("admitted", "extracted"):
            raise RuntimeError("document is not clean but its status still allows processing")
        receipt.status = {"clean": "ok", "infected": "held", "unscannable": "held"}.get(result, "failed")
        receipt.error = None if result == "clean" else reason
        receipt.counts.update(
            scans_for_document=conn.execute(
                "SELECT COUNT(*) FROM scans WHERE document_id = ?", (document_id,)
            ).fetchone()[0],
            size_bytes=len(data),
        )
        receipt.detail.update(
            scan_id=scan_id, result=result, document_status=now["status"], reason=reason, sha256=actual_sha,
            filename=doc["filename"], scanner=SCANNER_NAME, scanner_version=info.engine_version,
            signature_db=info.signature_db, signature_name=signature, limits=cfg.limits(), timings=timings,
            findings=pre["findings"], quarantine_path=quarantine_path,
        )  # fmt: skip
        return ScanResult(
            document_id=document_id, result=result, status=now["status"], reason=reason,
            signature_name=signature, scanner=SCANNER_NAME, scanner_version=info.engine_version,
            signature_db=info.signature_db, sha256=actual_sha, size_bytes=len(data), scan_id=scan_id,
            duration_ms=timings["total_ms"], quarantine_path=quarantine_path,
        )  # fmt: skip
