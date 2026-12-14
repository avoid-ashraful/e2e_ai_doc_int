"""Shared helpers for the intake / security / pipeline tests (no tests in this file)."""

from __future__ import annotations

import os
import stat
from pathlib import Path

FAKE_VERSION = "ClamAV 9.9.9/12345/Mon Dec 14 00:00:00 2026"

_TAILS = {
    "clean": 'echo "$last: OK"; exit 0',
    "infected": 'echo "$last: Test.Fake.Signature FOUND"; exit 1',
    "no_verdict": "exit 0",
    "empty_file": 'echo "$last: Empty file"; exit 0',
    "error": 'echo "$last: Can\'t access file ERROR"; exit 2',
    "limit": 'echo "$last: Heuristics.Limits.Exceeded.MaxFileSize FOUND"; echo "$last: Virus(es) detected ERROR"; exit 2',
    "sleep": "sleep 5; echo \"$last: OK\"; exit 0",
    "smart": 'if grep -q "STANDARD-ANTIVIRUS-TEST" "$last"; then echo "$last: Test.Fake.Signature FOUND"; exit 1; fi; echo "$last: OK"; exit 0',
}


def fake_scanner(tmp_path: Path, mode: str) -> tuple[str, Path]:
    """A stand-in clamscan with a fixed behaviour, plus a non-empty signature directory."""
    script = tmp_path / f"fake-clamscan-{mode}"
    script.write_text(
        "#!/bin/sh\n"
        'for a in "$@"; do last="$a"; if [ "$a" = "--version" ]; then echo "' + FAKE_VERSION + '"; exit 0; fi; done\n'
        + _TAILS[mode]
        + "\n"
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    dbdir = tmp_path / "fake-signatures"
    dbdir.mkdir(exist_ok=True)
    (dbdir / "main.cvd").write_bytes(b"\0" * 4096)
    return str(script), dbdir


def use_tmp_store(monkeypatch, tmp_path: Path, scanner_mode: str | None = "smart"):
    """Point every setting at a throwaway directory and return a fresh connection."""
    from docintel import db

    data = tmp_path / "data"
    monkeypatch.setenv("DOCINTEL_DATA_DIR", str(data))
    monkeypatch.setenv("DOCINTEL_DB", str(data / "test.sqlite3"))
    if scanner_mode:
        binary, dbdir = fake_scanner(tmp_path, scanner_mode)
        monkeypatch.setenv("DOCINTEL_CLAMSCAN", binary)
        monkeypatch.setenv("DOCINTEL_CLAMAV_DB", str(dbdir))
    return db.connect()


def table_counts(conn) -> dict[str, int]:
    names = ["sources", "emails", "email_messages", "documents", "units", "scans", "chunks", "chunk_units"]
    return {n: conn.execute(f"SELECT COUNT(*) FROM {n}").fetchone()[0] for n in names}


def real_scanner_config():
    """The machine's real scanner settings, or None. Must be called before the store is redirected."""
    from docintel.security import ScannerConfig, probe

    if any(k in os.environ for k in ("DOCINTEL_DATA_DIR", "DOCINTEL_CLAMSCAN", "DOCINTEL_CLAMAV_DB")):
        return None
    cfg = ScannerConfig.from_settings()
    return cfg if probe(cfg).available else None


REAL_SCANNER = real_scanner_config()
