"""ClamAV command-line scanner wrapper. The scanner is invoked per file with an explicit signature
database and explicit limits; nothing here ever turns a missing or failed scan into 'clean'."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import get_settings

SCANNER_NAME = "ClamAV clamscan"
CLAMAV_HARD_MAX = 2000 * 1024 * 1024  # clamscan cannot take size limits of 2 GiB or more
_DB_SUFFIXES = (".cvd", ".cld")
_FALLBACK_BIN_DIRS = ("/opt/homebrew/bin", "/usr/local/bin", "/usr/bin")


def _find_binary(name: str, env_var: str) -> str:
    override = os.environ.get(env_var)
    if override:
        return override
    found = shutil.which(name)
    if found:
        return found
    for d in _FALLBACK_BIN_DIRS:
        candidate = Path(d) / name
        if candidate.exists():
            return str(candidate)
    return name


@dataclass(frozen=True)
class ScannerConfig:
    binary: str
    db_dir: Path
    max_scan_bytes: int  # our own limit: larger attachments are held without scanning
    timeout_s: float
    clam_max_bytes: int | None = None  # limit handed to clamscan; default = max_scan_bytes
    max_db_age_days: float | None = None  # hold when signatures are older than this (None = warn only)

    @classmethod
    def from_settings(cls, **overrides: Any) -> ScannerConfig:
        s = get_settings()
        age = os.environ.get("DOCINTEL_CLAMAV_MAX_DB_AGE_DAYS")
        values: dict[str, Any] = {
            "binary": _find_binary("clamscan", "DOCINTEL_CLAMSCAN"),
            "db_dir": s.clamav_db_dir,
            "max_scan_bytes": s.max_scan_bytes,
            "timeout_s": float(os.environ.get("DOCINTEL_SCAN_TIMEOUT", "900")),
            "max_db_age_days": float(age) if age else None,
        }
        values.update(overrides)
        return cls(**values)

    @property
    def effective_clam_max(self) -> int:
        return min(self.clam_max_bytes or self.max_scan_bytes, CLAMAV_HARD_MAX)

    def limits(self) -> dict[str, Any]:
        return {
            "max_scan_bytes": self.max_scan_bytes,
            "clamscan_max_filesize": self.effective_clam_max,
            "clamscan_max_scansize": self.effective_clam_max,
            "clamscan_max_scantime_ms": int(self.timeout_s * 1000),
            "alert_exceeds_max": True,
            "timeout_s": self.timeout_s,
            "max_db_age_days": self.max_db_age_days,
        }


@dataclass
class ScannerInfo:
    available: bool
    binary: str
    engine_version: str | None = None
    signature_version: str | None = None
    signature_date: str | None = None
    db_files: list[dict[str, Any]] | None = None
    db_newest_mtime: float | None = None
    problem: str | None = None  # why the scanner cannot be used, if it cannot
    raw_version: str | None = None

    @property
    def signature_db(self) -> str | None:
        if not self.signature_version:
            return None
        return f"{self.signature_version} ({self.signature_date})" if self.signature_date else self.signature_version


def binary_exists(binary: str) -> bool:
    return bool(shutil.which(binary)) or (os.path.isfile(binary) and os.access(binary, os.X_OK))


def database_files(db_dir: Path) -> list[dict[str, Any]]:
    if not db_dir.is_dir():
        return []
    out = []
    for p in sorted(db_dir.iterdir()):
        if p.suffix in _DB_SUFFIXES and p.is_file():
            st = p.stat()
            out.append({"name": p.name, "size": st.st_size, "mtime": st.st_mtime})
    return out


def probe(cfg: ScannerConfig) -> ScannerInfo:
    """Identify the scanner and its signature database; say precisely why it is unusable if it is."""
    info = ScannerInfo(available=False, binary=cfg.binary)
    if not binary_exists(cfg.binary):
        info.problem = f"scanner binary not found: {cfg.binary}"
        return info
    files = database_files(cfg.db_dir)
    info.db_files = files
    try:
        proc = subprocess.run(
            [cfg.binary, f"--database={cfg.db_dir}", "--version"],
            capture_output=True, text=True, timeout=60, check=False,
        )  # fmt: skip
    except (OSError, subprocess.TimeoutExpired) as exc:
        info.problem = f"scanner could not be executed: {exc}"
        return info
    info.raw_version = (proc.stdout or proc.stderr).strip()
    m = re.match(r"ClamAV\s+([^/\s]+)(?:/(\d+)/(.+))?", info.raw_version)
    if proc.returncode != 0 or not m:
        info.problem = f"scanner did not report a version (exit {proc.returncode}): {info.raw_version[:200]}"
        return info
    info.engine_version = m[1]
    info.signature_version, info.signature_date = m[2], (m[3].strip() if m[3] else None)
    if not cfg.db_dir.is_dir():
        info.problem = f"signature database directory missing: {cfg.db_dir}"
    elif not files or sum(f["size"] for f in files) < 1024:
        info.problem = f"signature database missing or empty in {cfg.db_dir} (run: docintel scan update-db)"
    elif not info.signature_version:
        info.problem = "scanner reports no signature database version"
    else:
        info.db_newest_mtime = max(f["mtime"] for f in files)
        age_days = (time.time() - info.db_newest_mtime) / 86400
        if cfg.max_db_age_days is not None and age_days > cfg.max_db_age_days:
            info.problem = f"signature database is stale ({age_days:.1f} days > {cfg.max_db_age_days} allowed)"
    info.available = info.problem is None
    return info


@dataclass
class ClamVerdict:
    verdict: str  # clean | infected | limit_exceeded | error | timeout
    signature: str | None
    exit_code: int | None
    output: str
    command: list[str]
    duration_ms: int
    reason: str | None = None


def run_clamscan(cfg: ScannerConfig, path: Path) -> ClamVerdict:
    """Scan one file. Only exit code 0 together with '<path>: OK' is clean."""
    limit = cfg.effective_clam_max
    cmd = [
        cfg.binary,
        f"--database={cfg.db_dir}",
        "--no-summary",
        "--stdout",
        f"--max-filesize={limit}",
        f"--max-scansize={limit}",
        f"--max-scantime={int(cfg.timeout_s * 1000)}",
        "--alert-exceeds-max=yes",
        str(path),
    ]
    t0 = time.monotonic()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=cfg.timeout_s, check=False)
    except subprocess.TimeoutExpired as exc:
        ms = int((time.monotonic() - t0) * 1000)
        partial = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        return ClamVerdict("timeout", None, None, partial, cmd, ms, f"scanner timed out after {cfg.timeout_s:g}s")
    except OSError as exc:
        ms = int((time.monotonic() - t0) * 1000)
        return ClamVerdict("error", None, None, "", cmd, ms, f"scanner could not be executed: {exc}")
    ms = int((time.monotonic() - t0) * 1000)
    output = ((proc.stdout or "") + (("\n[stderr]\n" + proc.stderr) if proc.stderr else "")).strip()
    prefix = f"{path}: "
    lines = [ln[len(prefix):].strip() for ln in (proc.stdout or "").splitlines() if ln.startswith(prefix)]
    found = [ln[: -len(" FOUND")].strip() for ln in lines if ln.endswith(" FOUND")]
    code = proc.returncode
    limits = [sig for sig in found if sig.startswith("Heuristics.Limits.Exceeded")]
    malware = [sig for sig in found if sig not in limits]
    if malware:  # a signature match is honoured whatever the exit code says
        return ClamVerdict("infected", malware[0], code, output, cmd, ms, f"malware signature matched: {', '.join(malware)}")
    if limits:
        return ClamVerdict(
            "limit_exceeded", limits[0], code, output, cmd, ms,
            f"scanner limit exceeded ({limits[0]}); the file was not fully scanned",
        )  # fmt: skip
    if code == 0 and lines == ["OK"]:
        return ClamVerdict("clean", None, code, output, cmd, ms)
    shown = "; ".join(lines) or "no result line"
    if code == 0:
        reason = f"scanner exited 0 without an OK verdict for the file ({shown})"
    elif code == 1:
        reason = "scanner exited 1 without naming a signature"
    else:
        reason = f"scanner error (exit {code}): {(shown if lines else output or shown)[:300]}"
    return ClamVerdict("error", None, code, output, cmd, ms, reason)


def certs_dir(binary: str) -> Path | None:
    """Directory with the root certificate used to verify the signature files of the database."""
    override = os.environ.get("DOCINTEL_CLAMAV_CERTS")
    candidates = [Path(override)] if override else []
    resolved = Path(shutil.which(binary) or binary)
    candidates.append(resolved.parent.parent / "etc" / "clamav" / "certs")
    candidates += [Path("/opt/homebrew/etc/clamav/certs"), Path("/usr/local/etc/clamav/certs"), Path("/etc/clamav/certs")]
    return next((c for c in candidates if c.is_dir() and any(c.iterdir())), None)


def update_database(db_dir: Path | None = None) -> dict[str, Any]:
    """Download / refresh signatures into the project-local directory using a generated config."""
    settings = get_settings()
    db_dir = Path(db_dir or settings.clamav_db_dir)
    db_dir.mkdir(parents=True, exist_ok=True)
    binary = _find_binary("freshclam", "DOCINTEL_FRESHCLAM")
    certs = certs_dir(binary)
    conf = db_dir.parent / "freshclam.conf"
    log = db_dir.parent / "freshclam.log"
    conf.write_text(
        "# generated by `docintel scan update-db` - project-local, safe to delete\n"
        f"DatabaseDirectory {db_dir}\n"
        f"UpdateLogFile {log}\n"
        "DatabaseMirror database.clamav.net\n"
        "Foreground yes\n"
        "ConnectTimeout 60\n"
        "ReceiveTimeout 600\n"
        + (f"CVDCertsDirectory {certs}\n" if certs else ""),
        encoding="utf-8",
    )
    if not binary_exists(binary):
        return {"ok": False, "error": f"freshclam not found ({binary}); install ClamAV: brew install clamav",
                "config": str(conf), "db_dir": str(db_dir)}  # fmt: skip
    cmd = [binary, f"--config-file={conf}", f"--datadir={db_dir}", "--stdout"]
    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", check=False)
    info = probe(ScannerConfig.from_settings(db_dir=db_dir))
    return {
        "ok": proc.returncode == 0 and info.available,
        "exit_code": proc.returncode,
        "command": cmd,
        "config": str(conf),
        "db_dir": str(db_dir),
        "output": (proc.stdout + proc.stderr).strip(),
        "duration_s": round(time.monotonic() - t0, 1),
        "engine_version": info.engine_version,
        "signature_db": info.signature_db,
        "db_files": info.db_files,
        "problem": info.problem,
    }
