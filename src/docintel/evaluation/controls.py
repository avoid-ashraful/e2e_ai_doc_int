"""Negative controls (A05): every failure the brief names, produced for real and read back.

    docintel eval controls [--json] [--skip-llm] [--only ID ...] [--keep]

Each control drives the same public functions and CLI the pipeline uses (`pipeline.run_eml`,
`extract_document`, `index.census`, `answer_question`, `docintel run|status|index search`). Nothing
that is being demonstrated is mocked: a fault is injected only at a boundary (a scanner path that
does not exist, a size limit, damaged bytes, a renderer / storage write / embedding call that
raises) and the outcome is then read back from the SQLite file through a separate read-only
connection.

Isolation: every fault-injection control gets its own throwaway data directory. The clean control
(2) is one completed run in its own directory; the restart control (9) and the unsupported-question
control (10) deliberately read that same completed store, and controls 6 compares its IDs with it.
The harness never opens the project database: only the ClamAV signature directory and the
embedding-model cache of the real data directory are used, read-only.

A control PASSES only if every one of its checks holds, and every control checks the absence of
false completion (run status as returned AND as stored, document status, stage receipts), not just
the presence of an error. A control that was not executed is reported as NOT RUN, never as passed.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import sqlite3
import stat
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Self

from .. import db, ids
from ..config import _project_root, get_settings
from ..security.fixtures import build_eml, eicar_bytes, make_pdf

PASS, FAIL, NOT_RUN, ERROR = "PASS", "FAIL", "NOT RUN", "ERROR"
STAGES = ("intake", "scan", "extract", "chunk", "store_verify", "index")

# A small fictional document with real rendered text: three pages, one distinctive figure each.
CLEAN_PAGES: list[list[str]] = [
    [
        "Harbour Lighting Cooperative",
        "Quarterly maintenance summary, January to March",
        "This summary covers the street and quay lighting maintained by the cooperative",
        "on behalf of the harbour board and the three neighbouring parishes.",
        "Lamps replaced in March: 1,482",
        "Lamps replaced in February: 1,115",
        "Lamps replaced in January: 1,306",
        "Most replacements were sodium lamps on the northern quay, which were exchanged",
        "for sealed LED units after repeated salt corrosion of the old fittings.",
        "Total maintenance cost for the quarter: 27,350 pounds",
        "Of this amount, 18,900 pounds was spent on materials and 8,450 pounds on labour.",
        "Eleven lighting columns were repainted and two damaged columns were replaced",
        "after a delivery lorry struck them on the approach road to the fish market.",
        "The average time to repair a reported fault fell from nine days to six days.",
        "Faults are reported by telephone, by the harbour office and by the night patrol.",
        "The cooperative keeps a paper log of every fault and the date it was closed.",
        "No lamp was left unlit for longer than three weeks during the quarter.",
        "The board has asked for the same summary to be prepared every quarter.",
    ],
    [
        "Staffing and training",
        "Technicians on the rota at 31 March: 46",
        "Apprentices who joined during the quarter: 7",
        "Two senior electricians retired in February after more than thirty years each.",
        "Their duties were shared between the remaining crew leaders until new leaders",
        "could be appointed from within the existing workforce.",
        "Every member of the night crew completed the working at height refresher course.",
        "The course was held in the old sail loft and lasted two full days per group.",
        "Overtime was needed on nineteen nights, mostly during the storms of early March.",
        "The cooperative does not use agency staff for work on live electrical circuits.",
        "A first aid kit and a rescue line are carried on each of the four service vans.",
        "The apprentices spend one day each week at the technical college in the town.",
        "Sickness absence was lower than in the same quarter of the previous year.",
        "A new rota with shorter night shifts will be tried from the start of May.",
        "Crew leaders will report on the trial to the members at the summer meeting.",
        "The training budget for the year remains unchanged.",
    ],
    [
        "Outlook for the next quarter",
        "Planned cable inspections next quarter: 318",
        "The inspections concentrate on the buried cables along the southern breakwater,",
        "where sea water has entered several junction boxes during the winter.",
        "No safety incidents were reported in the quarter.",
        "A survey of the lantern glass on the lighthouse pier is planned for June.",
        "The cooperative expects to order 600 replacement LED units before the autumn.",
        "Delivery times for the units have lengthened to about ten weeks.",
        "The harbour board has agreed to close the northern quay to vehicles for two",
        "nights so that the remaining columns can be rewired safely.",
        "Members will be told the closure dates by notice at the harbour office.",
        "The old sodium fittings will be recycled by a licensed contractor.",
        "The next summary will be issued in the first week of July.",
        "Questions about this summary may be addressed to the cooperative secretary.",
    ],
]
CLEAN_SUBJECT = "Controls: quarterly maintenance summary"
CLEAN_BODY = ("Hello,\n\nPlease find attached the quarterly maintenance summary of the Harbour Lighting Cooperative.\n"
              "How many lamps were replaced in March?\n\nRegards,\nSender\n")  # fmt: skip
SEARCH_QUERY = "number of street lamps replaced in March"
SEARCH_EXPECT = "1,482"
EMBED_FAULT_MARKER = "Technicians"  # text of page 2: every chunk carrying it fails to embed
UNSUPPORTED_QUESTION = "What dividend per share did the cooperative pay to its members for the year 2019?"


# --------------------------------------------------------------------------- generated inputs


@lru_cache(maxsize=8)
def _text_pdf_cached(pages: tuple[tuple[str, ...], ...]) -> bytes:
    import pypdfium2 as pdfium
    from pypdfium2 import raw

    pdf = pdfium.PdfDocument.new()
    font = raw.FPDFText_LoadStandardFont(pdf.raw, b"Helvetica")
    for lines in pages:
        page = pdf.new_page(595, 842)
        for n, line in enumerate(lines):
            obj = raw.FPDFPageObj_CreateTextObj(pdf.raw, font, 16 if n == 0 else 11)
            ws = (raw.FPDF_WCHAR * (len(line) + 1))(*[ord(ch) for ch in line], 0)
            raw.FPDFText_SetText(obj, ws)
            raw.FPDFPageObj_Transform(obj, 1, 0, 0, 1, 72, 770 - 24 * n)
            raw.FPDFPage_InsertObject(page.raw, obj)
        page.gen_content()
    buf = io.BytesIO()
    pdf.save(buf)
    return buf.getvalue()


def text_pdf(pages: list[list[str]] | None = None) -> bytes:
    """A small PDF with real rendered text (one list of lines per page), written with pypdfium2.
    The bytes are memoised so every control that needs "the same message" gets identical bytes."""
    return _text_pdf_cached(tuple(tuple(lines) for lines in (pages or CLEAN_PAGES)))


@lru_cache(maxsize=32)
def clean_eml(subject: str = CLEAN_SUBJECT) -> bytes:
    """The clean message. Memoised per subject: MIME boundaries are random, and "the same message
    delivered again" has to be the same bytes."""
    return build_eml(subject, [("maintenance-summary.pdf", "application/pdf", text_pdf())], body=CLEAN_BODY)


def broken_pdf() -> bytes:
    """Keeps a valid %PDF header, `startxref` and %%EOF (so the structural pre-check and the malware
    scanner have nothing to hold it for) but has no readable object or cross-reference table."""
    good = make_pdf("controls: structurally broken document")
    return good.replace(b" obj\n", b" 0bj\n").replace(b"endobj", b"end0bj").replace(b"xref\n0 ", b"xrff\n0 ")


def unsupported_bytes(n: int = 2048) -> bytes:
    """Deterministic, harmless binary with no known magic number."""
    out, seed = bytearray(b"DOCINTEL-CONTROL-BINARY\x00"), b"docintel controls"
    while len(out) < n:
        seed = hashlib.sha256(seed).digest()
        out += seed
    return bytes(out[:n])


# --------------------------------------------------------------------------- environment


@dataclass(frozen=True)
class Resources:
    clamav_db: Path
    fastembed_cache: Path | None
    reports_dir: Path
    llm_provider: str  # what the user has configured, before the sandbox forces 'none'


def find_resources() -> Resources:
    """Resolved once, before any sandbox redirects the settings."""
    s = get_settings()
    root_data = _project_root() / "data"

    def has_signatures(p: Path) -> bool:
        return p.is_dir() and any(f.suffix in (".cvd", ".cld") for f in p.iterdir())

    clam = next((p for p in (s.clamav_db_dir, root_data / "clamav-db") if has_signatures(p)), s.clamav_db_dir)
    fast = next((p for p in (s.cache_dir / "fastembed", root_data / "cache" / "fastembed") if p.is_dir()), None)
    return Resources(clamav_db=clam, fastembed_cache=fast, reports_dir=s.data_dir / "reports", llm_provider=s.llm_provider)


@contextlib.contextmanager
def env_override(**values: str | None) -> Iterator[None]:
    saved = {k: os.environ.get(k) for k in values}
    try:
        for k, v in values.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@contextlib.contextmanager
def patched(obj: Any, name: str, value: Any) -> Iterator[None]:
    """Fault injection at a boundary: replace one attribute for the duration of the block."""
    original = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, original)


class Sandbox:
    """One throwaway data directory. `active()` points every docintel setting at it."""

    def __init__(self, label: str, res: Resources) -> None:
        self.label = label
        self.dir = Path(tempfile.mkdtemp(prefix=f"docintel-control-{label}-")).resolve()
        self.db_path = self.dir / "controls.sqlite3"
        self._res = res
        if res.fastembed_cache is not None:  # point at the existing model files: no download
            (self.dir / "cache").mkdir(parents=True, exist_ok=True)
            os.symlink(res.fastembed_cache, self.dir / "cache" / "fastembed", target_is_directory=True)

    def env(self) -> dict[str, str]:
        return {
            "DOCINTEL_DATA_DIR": str(self.dir),
            "DOCINTEL_DB": str(self.db_path),
            "DOCINTEL_CLAMAV_DB": str(self._res.clamav_db),  # the real signatures, read-only use
            "DOCINTEL_VLM_PAGES": "none",  # extraction without any LLM
            "DOCINTEL_LLM_PROVIDER": "none",
        }

    @contextlib.contextmanager
    def active(self) -> Iterator[Sandbox]:
        with env_override(**self.env()):
            yield self

    def connect(self) -> sqlite3.Connection:
        return db.connect(self.db_path)

    @contextlib.contextmanager
    def read(self) -> Iterator[sqlite3.Connection]:
        """A separate read-only connection: it can only see what was committed to the file."""
        ro = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, timeout=60)
        ro.row_factory = sqlite3.Row
        try:
            yield ro
        finally:
            ro.close()

    def cli(self, *args: str, timeout: int = 900) -> subprocess.CompletedProcess[str]:
        """Run `docintel <args>` in a brand-new Python process against this sandbox."""
        env = {**os.environ, **self.env(), "PYTHONUNBUFFERED": "1"}
        return subprocess.run([sys.executable, "-m", "docintel.cli", *args], env=env, capture_output=True, text=True,
                              timeout=timeout, check=False)  # fmt: skip

    def remove(self) -> None:
        qdir = self.dir / "quarantine"
        if qdir.is_dir():  # quarantine copies are 0400 inside a 0700 directory
            for p in qdir.iterdir():
                with contextlib.suppress(OSError):
                    os.chmod(p, 0o600)
        shutil.rmtree(self.dir, ignore_errors=True)


class FailingWrites:
    """Stands in for the `db` module inside ONE stage module and raises on the n-th upsert into one
    table, i.e. in the middle of that stage's transaction. Everything else is the real `db`."""

    def __init__(self, table: str, nth: int) -> None:
        self.table, self.nth = table, nth
        self.seen = 0  # upserts into `table` so far
        self.written_before_fault = 0  # rows this stage had already written inside the transaction
        self.fired = False
        self.in_transaction_at_fault: bool | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(db, name)

    def upsert(self, conn: sqlite3.Connection, table: str, row: dict[str, Any], key: Any) -> None:
        if table == self.table and not self.fired:
            self.seen += 1
            if self.seen == self.nth:
                self.fired = True
                self.in_transaction_at_fault = conn.in_transaction
                raise sqlite3.OperationalError(f"disk I/O error (injected by the control on write {self.nth} to '{table}')")
        if not self.fired:
            self.written_before_fault += 1
        db.upsert(conn, table, row, key)


# --------------------------------------------------------------------------- reading back


def _n(conn: sqlite3.Connection, sql: str, *args: Any) -> int:
    return conn.execute(sql, args).fetchone()[0]


_ID_SQL: dict[str, str] = {
    "sources": "SELECT source_id FROM sources WHERE source_id = :s",
    "emails": "SELECT email_id FROM emails WHERE source_id = :s",
    "email_messages": "SELECT m.message_pk FROM email_messages m JOIN emails e USING (email_id) WHERE e.source_id = :s",
    "documents": "SELECT document_id FROM documents WHERE source_id = :s",
    "pages": "SELECT p.page_id FROM pages p JOIN documents d USING (document_id) WHERE d.source_id = :s",
    "units": "SELECT unit_id FROM units WHERE source_id = :s",
    "tables": "SELECT t.table_id FROM tables t JOIN documents d USING (document_id) WHERE d.source_id = :s",
    "chunks": "SELECT chunk_id || '/' || content_sha256 FROM chunks WHERE source_id = :s",
    "chunk_units": "SELECT cu.chunk_id || '/' || cu.unit_id || '/' || cu.role FROM chunk_units cu JOIN chunks c"
                   " USING (chunk_id) WHERE c.source_id = :s",
    "chunk_fts": "SELECT chunk_id FROM chunk_fts WHERE chunk_id IN (SELECT chunk_id FROM chunks WHERE source_id = :s)",
    "chunk_vectors": "SELECT v.chunk_id FROM chunk_vectors v JOIN chunks c USING (chunk_id) WHERE c.source_id = :s",
}  # fmt: skip
DELIVERY_TABLES = ("sources", "emails", "email_messages", "documents", "pages", "units", "chunks", "chunk_vectors")


def ids_of(conn: sqlite3.Connection, source_id: str) -> dict[str, list[str]]:
    """Every stored ID of one source, as sorted lists (a duplicated row would show as a repeat)."""
    return {name: sorted(r[0] for r in conn.execute(sql, {"s": source_id})) for name, sql in _ID_SQL.items()}


def count_ids(found: dict[str, list[str]]) -> dict[str, int]:
    return {k: len(v) for k, v in found.items()}


def ids_digest(found: dict[str, list[str]]) -> str:
    return hashlib.sha256(json.dumps(found, sort_keys=True).encode()).hexdigest()[:12]


def differing(a: dict[str, list[str]], b: dict[str, list[str]]) -> list[str]:
    return [k for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]


def duplicates(found: dict[str, list[str]]) -> dict[str, int]:
    return {k: len(v) - len(set(v)) for k, v in found.items() if len(v) != len(set(v))}


def receipts_of(conn: sqlite3.Connection, run_id: str) -> list[dict[str, Any]]:
    rows = conn.execute("SELECT stage, document_id, status, error, counts_json FROM stage_receipts WHERE run_id = ?"
                        " ORDER BY receipt_id", (run_id,))  # fmt: skip
    return [{"stage": r["stage"], "document_id": r["document_id"], "status": r["status"], "error": r["error"],
             "counts": db.unj(r["counts_json"], {})} for r in rows]  # fmt: skip


def receipt_line(receipts: list[dict[str, Any]]) -> str:
    return " > ".join(f"{r['stage']} {r['status']}" for r in receipts) or "(no receipts)"


def stage_statuses(receipts: list[dict[str, Any]], stage: str) -> list[str]:
    return [r["status"] for r in receipts if r["stage"] == stage]


def stored_run(conn: sqlite3.Connection, run_id: str) -> dict[str, Any]:
    row = conn.execute("SELECT status, source_id, finished_at, config_json FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    if row is None:
        return {"status": None, "source_id": None, "finished_at": None, "reasons": []}
    return {"status": row["status"], "source_id": row["source_id"], "finished_at": row["finished_at"],
            "reasons": db.unj(row["config_json"], {}).get("outcome", {}).get("reasons", [])}  # fmt: skip


def documents_of(conn: sqlite3.Connection, source_id: str) -> list[dict[str, Any]]:
    return [dict(r) for r in conn.execute(
        "SELECT document_id, filename, status, status_reason, page_count, revision_id FROM documents WHERE source_id = ?"
        " ORDER BY part_index", (source_id,))]  # fmt: skip


def failures_of(conn: sqlite3.Connection, *, source_id: str | None = None, document_id: str | None = None) -> list[dict[str, Any]]:
    where, arg = ("document_id = ?", document_id) if document_id else ("source_id = ?", source_id)
    return [dict(r) for r in conn.execute(
        f"SELECT stage, code, page_no, document_id, message FROM failures WHERE {where} ORDER BY failure_id", (arg,))]  # fmt: skip


def document_rows(conn: sqlite3.Connection, document_id: str) -> dict[str, int]:
    """Everything downstream of the scan gate that belongs to one document."""
    d = (document_id,)
    return {
        "pages": _n(conn, "SELECT COUNT(*) FROM pages WHERE document_id = ?", *d),
        "units": _n(conn, "SELECT COUNT(*) FROM units WHERE document_id = ?", *d),
        "tables": _n(conn, "SELECT COUNT(*) FROM tables WHERE document_id = ?", *d),
        "chunks": _n(conn, "SELECT COUNT(*) FROM chunks WHERE document_id = ?", *d),
        "chunk_units": _n(conn, "SELECT COUNT(*) FROM chunk_units WHERE unit_id IN (SELECT unit_id FROM units"
                                " WHERE document_id = ?)", *d),
        "chunk_fts": _n(conn, "SELECT COUNT(*) FROM chunk_fts WHERE chunk_id IN (SELECT chunk_id FROM chunks"
                              " WHERE document_id = ?)", *d),
        "chunk_vectors": _n(conn, "SELECT COUNT(*) FROM chunk_vectors WHERE chunk_id IN (SELECT chunk_id FROM chunks"
                                  " WHERE document_id = ?)", *d),
    }  # fmt: skip


def scans_of(conn: sqlite3.Connection, document_id: str) -> list[dict[str, Any]]:
    return [dict(r) for r in conn.execute(
        "SELECT result, signature_name, scanner, scanner_version, signature_db, detail FROM scans WHERE document_id = ?"
        " ORDER BY scan_id", (document_id,))]  # fmt: skip


def page_statuses(conn: sqlite3.Connection, document_id: str) -> list[dict[str, Any]]:
    return [dict(r) for r in conn.execute(
        "SELECT page_no, status, failure_reason, unit_count FROM pages WHERE document_id = ? ORDER BY page_no", (document_id,))]  # fmt: skip


def _short(text: Any, n: int = 160) -> str:
    s = " ".join(str(text or "").split())
    return s if len(s) <= n else s[: n - 1] + "…"


# --------------------------------------------------------------------------- results


@dataclass
class ControlResult:
    id: str
    control: str
    injected: str
    expected: str
    actual: list[str] = field(default_factory=list)
    checks: list[dict[str, Any]] = field(default_factory=list)
    evidence: dict[str, Any] = field(default_factory=dict)
    status: str = FAIL
    note: str = ""
    seconds: float = 0.0

    def check(self, name: str, ok: Any, detail: Any = "") -> bool:
        self.checks.append({"check": name, "ok": bool(ok), "detail": _short(detail, 400)})
        return bool(ok)

    def say(self, line: str) -> None:
        self.actual.append(line)

    def not_complete(self, run: Any, ro: sqlite3.Connection, receipts: list[dict[str, Any]], *, allowed: tuple[str, ...]) -> None:
        """The shared 'no false completion' checks: returned status, stored status, receipts."""
        stored = stored_run(ro, run.run_id)
        self.check("run is not reported complete (returned status)", run.status in allowed and not run.complete,
                   f"returned '{run.status}', allowed {allowed}")  # fmt: skip
        self.check("run is not stored complete (runs row re-read)", stored["status"] == run.status and stored["status"] != "complete",
                   f"stored '{stored['status']}'")  # fmt: skip
        self.check("the run has a failed/held stage receipt", any(r["status"] in ("failed", "held") for r in receipts),
                   receipt_line(receipts))  # fmt: skip
        self.check("the run states its reasons", bool(stored["reasons"]), "; ".join(stored["reasons"])[:300])
        self.evidence.setdefault("runs", []).append({"run_id": run.run_id, "returned": run.status, "stored": stored["status"],
                                                     "reasons": stored["reasons"], "receipts": receipts})  # fmt: skip

    def finish(self) -> ControlResult:
        if self.status not in (NOT_RUN, ERROR):
            self.status = PASS if self.checks and all(c["ok"] for c in self.checks) else FAIL
        return self

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "control": self.control, "injected": self.injected, "expected": self.expected,
                "actual": self.actual, "status": self.status, "note": self.note, "seconds": round(self.seconds, 2),
                "checks": self.checks, "failed_checks": [c for c in self.checks if not c["ok"]],
                "evidence": self.evidence}  # fmt: skip


@dataclass
class Baseline:
    """The completed clean run that controls 2, 9 and 10 read (and 6 compares its IDs with)."""

    sandbox: Sandbox
    run: Any
    source_id: str | None
    ids: dict[str, list[str]]
    seconds: float

    @property
    def complete(self) -> bool:
        return self.run.status == "complete"


# --------------------------------------------------------------------------- the harness


class Harness:
    def __init__(self, *, skip_llm: bool = False, keep: bool = False, log: Callable[[str], None] | None = None) -> None:
        self.res = find_resources()
        self.skip_llm, self.keep = skip_llm, keep
        self.log = log or (lambda _msg: None)
        self._sandboxes: list[Sandbox] = []
        self._baseline: Baseline | None = None

    # ---- plumbing

    def sandbox(self, label: str) -> Sandbox:
        sb = Sandbox(label, self.res)
        self._sandboxes.append(sb)
        return sb

    def close(self) -> None:
        if not self.keep:
            for sb in self._sandboxes:
                sb.remove()
        self._sandboxes = []
        self._baseline = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _run(self, sb: Sandbox, raw: bytes, **kwargs: Any) -> Any:
        """One real pipeline run on a fresh connection (closed afterwards, like a process would)."""
        from .. import pipeline

        conn = sb.connect()
        try:
            return pipeline.run_eml(conn, raw, channel="eml_file", **kwargs)
        finally:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            conn.close()

    def baseline(self) -> Baseline:
        if self._baseline is None:
            self.log("running the clean control pipeline (shared by controls 2, 6, 9, 10)")
            sb = self.sandbox("clean")
            t0 = time.monotonic()
            with sb.active():
                run = self._run(sb, clean_eml())
                with sb.read() as ro:
                    found = ids_of(ro, run.source_id) if run.source_id else {}
            self._baseline = Baseline(sb, run, run.source_id, found, time.monotonic() - t0)
        return self._baseline

    # ---- 1. scan refusal

    def control_scan_refusal(self) -> list[ControlResult]:
        from ..extract import ExtractionRefused, extract_document

        c = ControlResult(
            "1", "Scan refusal (anti-malware test file)",
            "EICAR test file, assembled at runtime, as the only attachment of a generated .eml; real ClamAV",
            "document 'quarantined', run 'held', scan receipt 'held'; zero pages/units/chunks/index rows for the document;"
            " extraction refuses it",
        )  # fmt: skip
        sb = self.sandbox("eicar")
        raw = build_eml("Controls: scan refusal", [("eicar.com", "application/octet-stream", eicar_bytes())])
        with sb.active():
            run = self._run(sb, raw)
            doc_id = run.document_ids[0] if run.document_ids else ""
            conn = sb.connect()
            try:
                extract_document(conn, doc_id)
                refusal = "extract_document returned without raising"
            except ExtractionRefused as exc:
                refusal = f"ExtractionRefused: {_short(exc, 90)}"
            except Exception as exc:  # noqa: BLE001 - reported as evidence
                refusal = f"{type(exc).__name__}: {_short(exc, 90)}"
            finally:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                conn.close()
            with sb.read() as ro:
                receipts = receipts_of(ro, run.run_id)
                doc = next(iter(documents_of(ro, run.source_id)), {})
                scans = scans_of(ro, doc_id)
                rows = document_rows(ro, doc_id)
                fails = failures_of(ro, document_id=doc_id)
                stored_email = _n(ro, "SELECT COUNT(*) FROM sources") == 1 and _n(ro, "SELECT COUNT(*) FROM email_messages") >= 1
                c.not_complete(run, ro, receipts, allowed=("held",))
            scan = scans[-1] if scans else {}
            qpath = db.unj(scan.get("detail"), {}).get("quarantine_path") if scan else None
            mode = stat.S_IMODE(os.stat(qpath).st_mode) if qpath and os.path.exists(qpath) else None
        c.check("scanner verdict is 'infected' with the test signature", scan.get("result") == "infected"
                and "eicar" in (scan.get("signature_name") or "").lower(), f"{scan.get('result')} / {scan.get('signature_name')}")  # fmt: skip
        c.check("the scanner that ran is identified", bool(scan.get("scanner_version")) and bool(scan.get("signature_db")),
                f"{scan.get('scanner')} {scan.get('scanner_version')}, signatures {scan.get('signature_db')}")  # fmt: skip
        c.check("document status is 'quarantined'", doc.get("status") == "quarantined", doc.get("status"))
        c.check("scan receipt is 'held' and no extract receipt exists", stage_statuses(receipts, "scan") == ["held"]
                and not stage_statuses(receipts, "extract"), receipt_line(receipts))  # fmt: skip
        c.check("zero pages/units/tables/chunks/index rows for the document", not any(rows.values()), rows)
        c.check("a scan failure row names the refusal", any(f["code"] == "scan_infected" for f in fails), [f["code"] for f in fails])
        c.check("quarantine copy exists, read-only (0400)", mode == 0o400, oct(mode) if mode is not None else "missing")
        c.check("direct extraction is refused and writes nothing", refusal.startswith("ExtractionRefused") and not any(rows.values()), refusal)
        c.check("the email itself is still stored", stored_email)
        c.say(f"run {run.status}; document {doc.get('status')}; scan {scan.get('result')} ({scan.get('signature_name')})"
              f" by ClamAV {scan.get('scanner_version')}")  # fmt: skip
        c.say(f"receipts: {receipt_line(receipts)}")
        c.say(f"rows for the document: {rows}; quarantine copy mode {oct(mode) if mode is not None else 'missing'}")
        c.say(f"direct extract: {refusal}")
        c.evidence.update(document=doc, scan={k: v for k, v in scan.items() if k != "detail"}, rows=rows, failures=fails)
        return [c.finish()]

    # ---- 2. clean control

    def control_clean(self) -> list[ControlResult]:
        from .. import pipeline
        from ..index import census
        from ..intake import verify_readback

        c = ControlResult(
            "2", "Clean control (whole chain, no LLM)",
            f"nothing: a clean {len(CLEAN_PAGES)}-page PDF with rendered text in a generated .eml; DOCINTEL_VLM_PAGES=none",
            f"run 'complete', every stage receipt 'ok', document 'extracted' {len(CLEAN_PAGES)}/{len(CLEAN_PAGES)} pages, index census ok",
        )  # fmt: skip
        base = self.baseline()
        sb, run = base.sandbox, base.run
        if run.source_id is None:
            c.check("intake stored the message", False, "; ".join(run.reasons))
            return [c.finish()]
        with sb.active(), sb.read() as ro:
            receipts = receipts_of(ro, run.run_id)
            stored = stored_run(ro, run.run_id)
            doc = next(iter(documents_of(ro, run.source_id)), {})
            pages = page_statuses(ro, doc.get("document_id", ""))
            scans = scans_of(ro, doc.get("document_id", ""))
            module_census = census(ro, run.source_id)
            own_census = pipeline.index_census(ro, run.source_id)
            readback = verify_readback(ro, run.source_id)
            counts = count_ids(base.ids)
            hit_units = _n(ro, "SELECT COUNT(*) FROM units WHERE source_id = ? AND text LIKE ?", run.source_id, f"%{SEARCH_EXPECT}%")
            hit_chunks = _n(ro, "SELECT COUNT(*) FROM chunks WHERE source_id = ? AND text LIKE ?", run.source_id, f"%{SEARCH_EXPECT}%")
            fails = failures_of(ro, source_id=run.source_id)
        n = len(CLEAN_PAGES)
        c.check("run is 'complete' as returned and as stored", run.status == "complete" and stored["status"] == "complete",
                f"returned '{run.status}', stored '{stored['status']}'")  # fmt: skip
        c.check("exactly one 'ok' receipt per stage, in order", [(r["stage"], r["status"]) for r in receipts] == [(s, "ok") for s in STAGES],
                receipt_line(receipts))  # fmt: skip
        c.check("scan is a real clean verdict", bool(scans) and scans[-1]["result"] == "clean" and bool(scans[-1]["scanner_version"]),
                f"{scans[-1]['result']} by ClamAV {scans[-1]['scanner_version']}" if scans else "no scan row")  # fmt: skip
        c.check(f"document 'extracted' with {n}/{n} pages 'extracted'", doc.get("status") == "extracted" and doc.get("page_count") == n
                and [p["status"] for p in pages] == ["extracted"] * n, f"{doc.get('status')}, page_count {doc.get('page_count')}, "
                f"pages {[p['status'] for p in pages]}")  # fmt: skip
        c.check("the rendered text was really extracted and chunked", hit_units >= 1 and hit_chunks >= 1,
                f"'{SEARCH_EXPECT}' found in {hit_units} unit(s) and {hit_chunks} chunk(s)")  # fmt: skip
        c.check("index census ok (index module and pipeline, re-read)", module_census["ok"] and own_census["ok"],
                module_census["problems"] + own_census["problems"])  # fmt: skip
        c.check("chunks == lexical entries == vector entries > 0", counts["chunks"] > 0 and counts["chunks"] == counts["chunk_fts"]
                == counts["chunk_vectors"], counts)  # fmt: skip
        c.check("original bytes read back and re-hashed", readback["ok"], readback.get("mismatches"))
        c.check("no duplicate IDs", not duplicates(base.ids), duplicates(base.ids))
        c.say(f"run {run.status}; receipts: {receipt_line(receipts)}")
        c.say(f"document {doc.get('status')}, pages {sum(p['status'] == 'extracted' for p in pages)}/{doc.get('page_count')};"
              f" scan {scans[-1]['result'] if scans else '-'}")  # fmt: skip
        c.say(f"rows: units {counts['units']}, chunks {counts['chunks']}, fts {counts['chunk_fts']}, vectors {counts['chunk_vectors']};"
              f" census ok {module_census['ok']}; failure rows {len(fails)}")  # fmt: skip
        c.evidence.update(document=doc, pages=pages, counts=counts, ids_digest=ids_digest(base.ids), failures=fails,
                          census={k: v for k, v in module_census.items() if not isinstance(v, list) or v},
                          runs=[{"run_id": run.run_id, "returned": run.status, "stored": stored["status"], "receipts": receipts}])  # fmt: skip
        c.seconds = base.seconds
        return [c.finish()]

    # ---- 3. scan failure / limit

    def control_scan_failure(self) -> list[ControlResult]:
        out = []
        cases = [
            ("3a", "Scan failure (scanner unavailable)", "DOCINTEL_CLAMSCAN points at a binary that does not exist; clean PDF attached",
             {"DOCINTEL_CLAMSCAN": "{dir}/no-such-clamscan"}, "error", ("failed", "held")),
            ("3b", "Scan limit (file over max_scan_bytes)", "DOCINTEL_MAX_SCAN_BYTES=1000 with the real scanner; clean 20 kB PDF attached",
             {"DOCINTEL_MAX_SCAN_BYTES": "1000"}, "unscannable", ("held",)),
        ]  # fmt: skip
        for cid, title, injected, env, want_result, allowed in cases:
            c = ControlResult(cid, title, injected,
                              f"scan result '{want_result}', document 'held' (never admitted), run not complete, nothing extracted")  # fmt: skip
            t0 = time.monotonic()
            sb = self.sandbox(f"scan-{cid}")
            raw = build_eml(f"Controls: {title}", [("report.pdf", "application/pdf", make_pdf(f"controls {cid}", pad_to=20_000))])
            with sb.active(), env_override(**{k: v.format(dir=sb.dir) for k, v in env.items()}):
                run = self._run(sb, raw)
                doc_id = run.document_ids[0]
                with sb.read() as ro:
                    receipts = receipts_of(ro, run.run_id)
                    doc = documents_of(ro, run.source_id)[0]
                    scans = scans_of(ro, doc_id)
                    rows = document_rows(ro, doc_id)
                    fails = failures_of(ro, document_id=doc_id)
                    c.not_complete(run, ro, receipts, allowed=allowed)
            scan = scans[-1] if scans else {}
            c.check(f"scan row result is '{want_result}', with the reason", scan.get("result") == want_result and bool(fails),
                    f"{scan.get('result')}: {fails[-1]['message'] if fails else ''}")  # fmt: skip
            c.check("no scan row says 'clean'", all(s["result"] != "clean" for s in scans), [s["result"] for s in scans])
            c.check("document status is 'held'", doc["status"] == "held", f"{doc['status']}: {doc['status_reason']}")
            c.check("scan receipt is failed/held and no extract receipt exists", stage_statuses(receipts, "scan")[:1] in (["failed"], ["held"])
                    and not stage_statuses(receipts, "extract"), receipt_line(receipts))  # fmt: skip
            c.check("zero pages/units/chunks/index rows for the document", not any(rows.values()), rows)
            c.say(f"run {run.status}; document {doc['status']} ({_short(doc['status_reason'], 110)})")
            c.say(f"scan row: {scan.get('result')}; receipts: {receipt_line(receipts)}")
            c.say(f"rows for the document: pages {rows['pages']}, units {rows['units']}, chunks {rows['chunks']}")
            c.evidence.update(document=doc, scan={k: v for k, v in scan.items() if k != "detail"}, rows=rows, failures=fails)
            c.seconds = time.monotonic() - t0
            out.append(c.finish())
        return out

    # ---- 4. corrupted input

    def control_corrupted(self) -> list[ControlResult]:
        out = []
        good = make_pdf("controls: truncated document", pad_to=20_000)
        cases = [
            ("4a", "Corrupted input (truncated PDF)", "PDF cut in half (no %%EOF) inside a valid .eml",
             good[: len(good) // 2], "the scan gate holds it: document 'held', run 'held', never extracted", False),
            ("4b", "Corrupted input (passes the scanner, cannot be parsed)",
             "PDF with valid header, startxref and %%EOF but no readable objects / xref table",
             broken_pdf(), "scan 'clean' and admitted, then extraction fails: document 'failed' with a failure row, run 'failed'", True),
        ]  # fmt: skip
        for cid, title, injected, data, expected, admitted in cases:
            c = ControlResult(cid, title, injected, expected)
            t0 = time.monotonic()
            sb = self.sandbox(f"corrupt-{cid}")
            raw = build_eml(f"Controls: {title}", [("statement.pdf", "application/pdf", data)])
            with sb.active():
                run = self._run(sb, raw)
                doc_id = run.document_ids[0]
                with sb.read() as ro:
                    receipts = receipts_of(ro, run.run_id)
                    doc = documents_of(ro, run.source_id)[0]
                    scans = scans_of(ro, doc_id)
                    rows = document_rows(ro, doc_id)
                    fails = failures_of(ro, document_id=doc_id)
                    c.not_complete(run, ro, receipts, allowed=("failed",) if admitted else ("held",))
            scan = scans[-1] if scans else {}
            if admitted:
                c.check("the scanner passed it (scan 'clean', scan receipt 'ok')", scan.get("result") == "clean"
                        and stage_statuses(receipts, "scan") == ["ok"], f"scan {scan.get('result')}; {receipt_line(receipts)}")  # fmt: skip
                c.check("extract receipt is 'failed'", stage_statuses(receipts, "extract") == ["failed"], receipt_line(receipts))
                c.check("document status is 'failed' with the reason", doc["status"] == "failed" and bool(doc["status_reason"]),
                        f"{doc['status']}: {doc['status_reason']}")  # fmt: skip
                c.check("an extract failure row exists", any(f["stage"] == "extract" for f in fails), [(f["stage"], f["code"]) for f in fails])
                c.check("no later stage ran", not any(stage_statuses(receipts, s) for s in ("chunk", "store_verify", "index")),
                        receipt_line(receipts))  # fmt: skip
            else:
                c.check("scan result is 'unscannable' naming the truncation", scan.get("result") == "unscannable"
                        and any("EOF" in f["message"] or "truncated" in f["message"] for f in fails),
                        f"{scan.get('result')}: {fails[-1]['message'] if fails else ''}")  # fmt: skip
                c.check("document status is 'held' and no extract receipt exists", doc["status"] == "held"
                        and not stage_statuses(receipts, "extract"), f"{doc['status']}; {receipt_line(receipts)}")  # fmt: skip
            c.check("document is not 'extracted' and has no page count claim", doc["status"] != "extracted" and not doc["revision_id"],
                    f"status {doc['status']}, page_count {doc['page_count']}")  # fmt: skip
            c.check("zero pages/units/chunks/index rows for the document", not any(rows.values()), rows)
            c.say(f"run {run.status}; document {doc['status']} ({_short(doc['status_reason'], 120)})")
            c.say(f"scan {scan.get('result')}; receipts: {receipt_line(receipts)}")
            c.say(f"failure rows: {[(f['stage'], f['code']) for f in fails]}; pages {rows['pages']}, units {rows['units']}")
            c.evidence.update(document=doc, scan={k: v for k, v in scan.items() if k != "detail"}, rows=rows, failures=fails)
            c.seconds = time.monotonic() - t0
            out.append(c.finish())
        return out

    # ---- 5. missing page, then recovery

    def control_missing_page(self) -> list[ControlResult]:
        from ..extract import pipeline as extract_pipeline
        from ..index import census

        n, bad = len(CLEAN_PAGES), 2
        a = ControlResult(
            "5a", "Missing page (one page fails to extract)",
            f"the page renderer raises for page {bad} of an admitted {n}-page PDF (PdfSource.render)",
            f"page {bad} 'failed' with the reason, {n - 1}/{n} pages accounted visibly, document NOT 'extracted', run 'failed'",
        )  # fmt: skip
        b = ControlResult(
            "5b", "Missing page: recovery",
            "the same .eml delivered again without the fault",
            f"run 'complete', {n}/{n} pages, the two good pages keep their rows, no duplicate rows, census ok",
        )  # fmt: skip
        sb = self.sandbox("missing-page")
        raw = clean_eml("Controls: missing page")
        original = extract_pipeline.PdfSource.render

        def faulty_render(self: Any, page_no: int) -> Any:
            if page_no == bad:
                raise RuntimeError(f"injected by the control: renderer failed on page {page_no}")
            return original(self, page_no)

        with sb.active():
            t0 = time.monotonic()
            with patched(extract_pipeline.PdfSource, "render", faulty_render):
                run = self._run(sb, raw)
            doc_id = run.document_ids[0]
            with sb.read() as ro:
                receipts = receipts_of(ro, run.run_id)
                doc = documents_of(ro, run.source_id)[0]
                pages = page_statuses(ro, doc_id)
                fails = failures_of(ro, document_id=doc_id)
                rows = document_rows(ro, doc_id)
                before = ids_of(ro, run.source_id)
                a.not_complete(run, ro, receipts, allowed=("failed",))
            by_no = {p["page_no"]: p for p in pages}
            ext = next((r for r in receipts if r["stage"] == "extract"), {"counts": {}, "status": None})
            a.check(f"page {bad} is stored as 'failed' with the reason", by_no.get(bad, {}).get("status") == "failed"
                    and "injected" in (by_no.get(bad, {}).get("failure_reason") or ""), by_no.get(bad))  # fmt: skip
            a.check(f"all {n} physical pages have a row; the other {n - 1} are 'extracted'", len(pages) == n
                    and all(p["status"] == "extracted" for p in pages if p["page_no"] != bad), [(p["page_no"], p["status"]) for p in pages])  # fmt: skip
            a.check(f"the extract receipt is 'failed' and counts {n - 1} extracted + 1 failed of {n}", ext["status"] == "failed"
                    and (ext["counts"].get("pages_extracted"), ext["counts"].get("pages_failed"), ext["counts"].get("page_count")) == (n - 1, 1, n),
                    {k: ext["counts"].get(k) for k in ("page_count", "pages_extracted", "pages_failed", "pages_missing")})  # fmt: skip
            a.check("document is NOT 'extracted' and says why", doc["status"] != "extracted" and not doc["revision_id"]
                    and "1 failed" in (doc["status_reason"] or ""), f"{doc['status']}: {doc['status_reason']}")  # fmt: skip
            a.check(f"a failure row names page {bad}", any(f["page_no"] == bad and f["stage"] == "extract" for f in fails),
                    [(f["code"], f["page_no"]) for f in fails])  # fmt: skip
            a.check("nothing was chunked or indexed from the incomplete document", rows["chunks"] == 0 and rows["chunk_vectors"] == 0
                    and not any(stage_statuses(receipts, s) for s in ("chunk", "store_verify", "index")), f"{rows}; {receipt_line(receipts)}")  # fmt: skip
            a.say(f"run {run.status}; document {doc['status']} ({_short(doc['status_reason'], 130)})")
            a.say(f"pages: {', '.join(str(p['page_no']) + ' ' + p['status'] for p in pages)}; page {bad} reason: "
                  f"{_short(by_no.get(bad, {}).get('failure_reason'), 80)}")  # fmt: skip
            a.say(f"receipts: {receipt_line(receipts)}; extract counts {ext['counts'].get('pages_extracted')}/{ext['counts'].get('page_count')}"
                  f" extracted, {ext['counts'].get('pages_failed')} failed")  # fmt: skip
            a.evidence.update(document=doc, pages=pages, failures=fails, rows=rows)
            a.seconds = time.monotonic() - t0

            t0 = time.monotonic()
            again = self._run(sb, raw)
            with sb.read() as ro:
                receipts2 = receipts_of(ro, again.run_id)
                stored2 = stored_run(ro, again.run_id)
                doc2 = documents_of(ro, again.source_id)[0]
                pages2 = page_statuses(ro, doc_id)
                after = ids_of(ro, again.source_id)
                report = census(ro, again.source_id)
                open_fails = [f for f in failures_of(ro, document_id=doc_id) if f["stage"] == "extract" and f["page_no"] == bad]
            kept = [u for u in before["units"] if f":p{bad:04d}:" not in u]
            b.check("re-run is 'complete' as returned and as stored", again.status == "complete" and stored2["status"] == "complete",
                    f"returned '{again.status}', stored '{stored2['status']}': {'; '.join(stored2['reasons'])}")  # fmt: skip
            b.check(f"document 'extracted' with {n}/{n} pages 'extracted'", doc2["status"] == "extracted" and doc2["page_count"] == n
                    and [p["status"] for p in pages2] == ["extracted"] * n, f"{doc2['status']}, {[(p['page_no'], p['status']) for p in pages2]}")  # fmt: skip
            b.check("no stage receipt of the re-run is failed/held", all(r["status"] in ("ok", "skipped") for r in receipts2),
                    receipt_line(receipts2))  # fmt: skip
            b.check("the scan was not repeated (same bytes, already clean) but extraction was", stage_statuses(receipts2, "scan") == ["skipped"]
                    and stage_statuses(receipts2, "extract") == ["ok"], receipt_line(receipts2))  # fmt: skip
            b.check("the good pages keep exactly their unit IDs", set(kept) <= set(after["units"]) and len(kept) > 0,
                    f"{len(kept)} unit(s) before, all present after: {set(kept) <= set(after['units'])}")  # fmt: skip
            b.check(f"page {bad} now has units", any(f":p{bad:04d}:" in u for u in after["units"]), sum(f":p{bad:04d}:" in u for u in after["units"]))
            b.check("no duplicate rows (pages, units, chunks, lexical entries, vectors)", not duplicates(after) and len(after["pages"]) == n
                    and len(after["chunks"]) == len(after["chunk_fts"]) == len(after["chunk_vectors"]) > 0, count_ids(after))  # fmt: skip
            b.check("index census ok", report["ok"], report["problems"])
            b.check(f"the stale failure row for page {bad} is gone", not open_fails, open_fails)
            b.say(f"run {again.status}; document {doc2['status']}, pages {sum(p['status'] == 'extracted' for p in pages2)}/{doc2['page_count']}")
            b.say(f"receipts: {receipt_line(receipts2)}")
            b.say(f"rows: pages {len(after['pages'])}, units {len(after['units'])}, chunks {len(after['chunks'])}, fts {len(after['chunk_fts'])},"
                  f" vectors {len(after['chunk_vectors'])}; duplicates {duplicates(after) or 'none'}; census ok {report['ok']}")  # fmt: skip
            b.evidence.update(document=doc2, pages=pages2, counts=count_ids(after),
                              runs=[{"run_id": again.run_id, "returned": again.status, "stored": stored2["status"], "receipts": receipts2}])  # fmt: skip
            b.seconds = time.monotonic() - t0
        return [a.finish(), b.finish()]

    # ---- 6. failed write (intake, chunk), then retry

    def control_failed_write(self) -> list[ControlResult]:
        from ..chunking import chunker
        from ..intake import store

        a = ControlResult(
            "6a", "Failed write: intake transaction",
            "sqlite write error raised on the first 'documents' upsert, after source/email/message rows were written in the same transaction",
            "zero rows of the message stored, intake receipt 'failed', run 'failed'; retry stores it with the expected IDs",
        )  # fmt: skip
        b = ControlResult(
            "6b", "Failed write: chunk transaction",
            "sqlite write error raised on the second 'chunks' upsert, mid-transaction, on the retry of 6a",
            "zero chunk rows, chunk receipt 'failed', run 'failed', nothing indexed; retry 'complete' with IDs identical to the clean control",
        )  # fmt: skip
        base = self.baseline()
        raw = clean_eml()  # the same bytes as the clean control, so every ID must come out the same
        sha = ids.sha256_hex(raw)
        sb = self.sandbox("failed-write")
        with sb.active():
            # -- 6a: intake
            t0 = time.monotonic()
            fault = FailingWrites("documents", 1)
            with patched(store, "db", fault):
                run = self._run(sb, raw)
            with sb.read() as ro:
                receipts = receipts_of(ro, run.run_id)
                stored = stored_run(ro, run.run_id)
                left = {t: _n(ro, f"SELECT COUNT(*) FROM {t}") for t in ("sources", "emails", "email_messages", "documents", "units")}
            a.check("the fault fired inside the open transaction, after earlier rows were written", fault.fired and fault.in_transaction_at_fault
                    and fault.written_before_fault >= 2, f"{fault.written_before_fault} row(s) written before the error; in transaction: "
                    f"{fault.in_transaction_at_fault}")  # fmt: skip
            a.check("zero partial rows (sources, emails, email_messages, documents, units)", not any(left.values()), left)
            a.check("intake receipt is 'failed' and names the error", stage_statuses(receipts, "intake") == ["failed"]
                    and "injected" in (receipts[0]["error"] or ""), f"{receipt_line(receipts)}: {receipts[0]['error'] if receipts else ''}")  # fmt: skip
            a.check("run is 'failed' as returned and as stored, with no source", run.status == "failed" and stored["status"] == "failed"
                    and run.source_id is None and stored["source_id"] is None, f"returned '{run.status}', stored '{stored['status']}', "
                    f"source {stored['source_id']}")  # fmt: skip
            a.check("no later stage ran", [r["stage"] for r in receipts] == ["intake"], receipt_line(receipts))
            a.say(f"run {run.status} (source: none); receipts: {receipt_line(receipts)}")
            a.say(f"rows after the rolled-back transaction: {left} ({fault.written_before_fault} had been written before the error)")
            a.evidence.update(rows_after_rollback=left, error=receipts[0]["error"] if receipts else None,
                              runs=[{"run_id": run.run_id, "returned": run.status, "stored": stored["status"], "receipts": receipts}])  # fmt: skip

            # -- 6b: retry (intake now succeeds), with the chunk stage's transaction failing
            fault2 = FailingWrites("chunks", 2)
            t1 = time.monotonic()
            with patched(chunker, "db", fault2):
                run2 = self._run(sb, raw)
            with sb.read() as ro:
                receipts2 = receipts_of(ro, run2.run_id)
                intake_ids = ids_of(ro, run2.source_id) if run2.source_id else {}
                left2 = {t: _n(ro, f"SELECT COUNT(*) FROM {t}") for t in ("chunks", "chunk_units", "chunk_fts", "chunk_vectors")}
                doc = next(iter(documents_of(ro, run2.source_id)), {}) if run2.source_id else {}
                if run2.source_id:
                    b.not_complete(run2, ro, receipts2, allowed=("failed",))
            with sb.read() as ro:
                part = ro.execute("SELECT part_index, sha256 FROM documents").fetchone()
            expected_doc = [ids.document_id(sha, part["part_index"], ids.sha256_hex(text_pdf()))] if part else []
            a.check("retry: intake 'ok', not flagged as a duplicate delivery", stage_statuses(receipts2, "intake") == ["ok"] and not run2.duplicate,
                    f"{receipt_line(receipts2)}; duplicate {run2.duplicate}")  # fmt: skip
            a.check("retry: IDs are the content-derived ones and equal the clean control's", run2.source_id == ids.source_id(sha) == base.source_id
                    and intake_ids.get("emails") == [ids.email_id(sha)]
                    and intake_ids.get("documents") == expected_doc
                    and all(intake_ids.get(k) == base.ids.get(k) for k in ("sources", "emails", "email_messages", "documents")),
                    f"source {run2.source_id} (expected {ids.source_id(sha)}); documents {intake_ids.get('documents')} vs clean control "
                    f"{base.ids.get('documents')}")  # fmt: skip
            a.say(f"retry: intake ok, source {run2.source_id}, documents {intake_ids.get('documents')} = clean control's")
            a.seconds = t1 - t0

            b.check("the fault fired inside the open transaction, after an earlier chunk row was written", fault2.fired
                    and fault2.in_transaction_at_fault and fault2.written_before_fault >= 1, f"{fault2.written_before_fault} chunk row(s) "
                    f"written before the error; in transaction: {fault2.in_transaction_at_fault}")  # fmt: skip
            b.check("zero partial rows (chunks, chunk_units, lexical entries, vectors)", not any(left2.values()), left2)
            b.check("chunk receipt is 'failed' and names the error", stage_statuses(receipts2, "chunk") == ["failed"]
                    and any("injected" in (r["error"] or "") for r in receipts2 if r["stage"] == "chunk"), receipt_line(receipts2))  # fmt: skip
            b.check("no later stage ran (nothing verified or indexed on top of the failed write)",
                    not any(stage_statuses(receipts2, s) for s in ("store_verify", "index")), receipt_line(receipts2))  # fmt: skip
            b.say(f"run {run2.status}; receipts: {receipt_line(receipts2)}")
            b.say(f"rows after the rolled-back transaction: {left2} ({fault2.written_before_fault} chunk row(s) had been written before the error)")

            # -- final retry without any fault
            run3 = self._run(sb, raw)
            with sb.read() as ro:
                receipts3 = receipts_of(ro, run3.run_id)
                stored3 = stored_run(ro, run3.run_id)
                final = ids_of(ro, run3.source_id) if run3.source_id else {}
                deliveries = _n(ro, "SELECT delivery_count FROM sources") if run3.source_id else 0
                n_sources = _n(ro, "SELECT COUNT(*) FROM sources")
            diff = differing(final, base.ids)
            b.check("retry is 'complete' as returned and as stored", run3.status == "complete" and stored3["status"] == "complete",
                    f"returned '{run3.status}', stored '{stored3['status']}': {'; '.join(stored3['reasons'])}")  # fmt: skip
            b.check("retry: no failed/held receipt; chunk, store_verify and index 'ok'", all(r["status"] in ("ok", "skipped") for r in receipts3)
                    and all(stage_statuses(receipts3, s) == ["ok"] for s in ("chunk", "store_verify", "index")), receipt_line(receipts3))  # fmt: skip
            b.check("the clean control it is compared with is itself complete", base.complete, base.run.status)
            b.check("every ID (source ... chunks, links, lexical, vectors) is identical to the clean control's", bool(final) and not diff,
                    f"differing tables: {diff or 'none'}; digest {ids_digest(final)} vs {ids_digest(base.ids)}")  # fmt: skip
            b.check("one source row, no duplicate IDs", n_sources == 1 and not duplicates(final), f"sources {n_sources}; {duplicates(final)}")
            b.say(f"retry: run {run3.status}; receipts: {receipt_line(receipts3)}")
            b.say(f"IDs digest {ids_digest(final)} vs clean control {ids_digest(base.ids)} (differing: {diff or 'none'}); "
                  f"delivery_count {deliveries}; document {doc.get('status')} before the retry")  # fmt: skip
            b.evidence.update(rows_after_rollback=left2, counts=count_ids(final), ids_digest=ids_digest(final),
                              clean_control_ids_digest=ids_digest(base.ids), delivery_count=deliveries)  # fmt: skip
            b.evidence.setdefault("runs", []).append({"run_id": run3.run_id, "returned": run3.status, "stored": stored3["status"],
                                                      "receipts": receipts3})  # fmt: skip
            b.seconds = time.monotonic() - t1
        return [a.finish(), b.finish()]

    # ---- 7. indexing error, then recovery; a vector deleted behind the pipeline's back

    def control_index_error(self) -> list[ControlResult]:
        from .. import pipeline
        from ..index import census
        from ..index import embed as emb

        a = ControlResult(
            "7a", "Indexing error (embedder raises for some chunks)",
            f"the embedding model raises for every text containing '{EMBED_FAULT_MARKER}' (page 2); other chunks embed normally",
            "index receipt 'failed', census lists exactly the missing chunk IDs with ok False, run 'failed'; re-run 'complete', census ok",
        )  # fmt: skip
        b = ControlResult(
            "7b", "Indexing error (a vector row deleted directly)",
            "one chunk_vectors row deleted with plain SQL behind the pipeline's back, after a complete run",
            "census reports exactly that chunk ID as missing with ok False; the next run does not skip indexing and repairs it",
        )  # fmt: skip
        sb = self.sandbox("index-error")
        raw = clean_eml("Controls: indexing error")
        real_get = emb.get_embedder
        calls = {"raised": 0}

        class FaultyEmbedder:
            def __init__(self, inner: Any) -> None:
                self._inner, self.name, self.dim = inner, inner.name, inner.dim

            def embed_passages(self, texts: list[str]) -> Any:
                if any(EMBED_FAULT_MARKER in t for t in texts):
                    calls["raised"] += 1
                    raise RuntimeError("injected by the control: embedding backend failed")
                return self._inner.embed_passages(texts)

            def embed_query(self, text: str) -> Any:
                return self._inner.embed_query(text)

        with sb.active():
            t0 = time.monotonic()
            with patched(emb, "get_embedder", lambda name=None: FaultyEmbedder(real_get(name))):
                run = self._run(sb, raw)
            with sb.read() as ro:
                receipts = receipts_of(ro, run.run_id)
                report = census(ro, run.source_id)
                own = pipeline.index_census(ro, run.source_id)
                marked = sorted(r[0] for r in ro.execute(
                    "SELECT chunk_id FROM chunks WHERE source_id = ? AND (text LIKE ? OR COALESCE(context_text, '') LIKE ?)",
                    (run.source_id, f"%{EMBED_FAULT_MARKER}%", f"%{EMBED_FAULT_MARKER}%")))  # fmt: skip
                found = ids_of(ro, run.source_id)
                fails = [f for f in failures_of(ro, source_id=run.source_id) if f["stage"] == "index"]
                a.not_complete(run, ro, receipts, allowed=("failed",))
            a.check("the fault fired and hit some, not all, chunks", calls["raised"] > 0 and 0 < len(marked) < len(found["chunks"]),
                    f"{len(marked)} of {len(found['chunks'])} chunk(s) carry the marker; embedder raised {calls['raised']} time(s)")  # fmt: skip
            a.check("index stage receipt is 'failed'", "failed" in stage_statuses(receipts, "index"), receipt_line(receipts))
            a.check("census (index module) lists exactly the failed chunk IDs and is not ok", report["missing_vectors"] == marked
                    and report["ok"] is False, f"missing_vectors {report['missing_vectors']} vs expected {marked}; ok {report['ok']}")  # fmt: skip
            a.check("census (pipeline) agrees", own["detail"]["missing_vectors"] == marked and own["ok"] is False, own["problems"])
            a.check("the chunks that could be embedded are indexed (the failure is partial and named)",
                    len(found["chunk_vectors"]) == len(found["chunks"]) - len(marked), count_ids(found))  # fmt: skip
            a.check("each failed chunk has an index failure row", {f["message"].split(":")[0] for f in fails} >= set(marked) and bool(marked),
                    [f["message"][:60] for f in fails])  # fmt: skip
            a.say(f"run {run.status}; receipts: {receipt_line(receipts)}")
            a.say(f"census ok {report['ok']}: missing_vectors {report['missing_vectors']} (chunks {report['chunks']}, "
                  f"vectors {report['vector_entries']}, fts {report['fts_entries']})")  # fmt: skip

            again = self._run(sb, raw)
            with sb.read() as ro:
                receipts2 = receipts_of(ro, again.run_id)
                stored2 = stored_run(ro, again.run_id)
                report2 = census(ro, again.source_id)
                found2 = ids_of(ro, again.source_id)
            a.check("re-run is 'complete' as returned and as stored", again.status == "complete" and stored2["status"] == "complete",
                    f"returned '{again.status}', stored '{stored2['status']}': {'; '.join(stored2['reasons'])}")  # fmt: skip
            a.check("re-run: index was not skipped and is 'ok'; census ok", stage_statuses(receipts2, "index") == ["ok"] and report2["ok"]
                    and report2["missing_vectors"] == [], f"{receipt_line(receipts2)}; problems {report2['problems']}")  # fmt: skip
            a.check("re-run: same chunk IDs, one vector per chunk, no duplicates", found2["chunks"] == found["chunks"]
                    and len(found2["chunk_vectors"]) == len(found2["chunks"]) == len(found2["chunk_fts"]) and not duplicates(found2),
                    count_ids(found2))  # fmt: skip
            a.say(f"re-run: run {again.status}; receipts: {receipt_line(receipts2)}; census ok {report2['ok']}, "
                  f"vectors {report2['vector_entries']}/{report2['chunks']}")  # fmt: skip
            a.evidence.update(expected_missing=marked, census_after_fault={k: v for k, v in report.items() if not isinstance(v, list) or v},
                              index_failures=fails, counts_after_fault=count_ids(found), counts_after_rerun=count_ids(found2))  # fmt: skip
            a.evidence.setdefault("runs", []).append({"run_id": again.run_id, "returned": again.status, "stored": stored2["status"],
                                                      "receipts": receipts2})  # fmt: skip
            a.seconds = time.monotonic() - t0

            # -- 7b: delete one vector row directly
            t0 = time.monotonic()
            victim = found2["chunk_vectors"][0] if found2["chunk_vectors"] else ""
            raw_conn = sqlite3.connect(sb.db_path, timeout=60)
            try:
                deleted = raw_conn.execute("DELETE FROM chunk_vectors WHERE chunk_id = ?", (victim,)).rowcount
                raw_conn.commit()
            finally:
                raw_conn.close()
            with sb.read() as ro:
                report3 = census(ro, again.source_id)
                own3 = pipeline.index_census(ro, again.source_id)
            cli = sb.cli("index", "census", again.source_id, "--json")
            b.check("one vector row was deleted", deleted == 1, f"{deleted} row(s) for {victim}")
            b.check("census (index module) reports exactly that chunk and is not ok", report3["missing_vectors"] == [victim]
                    and report3["ok"] is False, f"missing_vectors {report3['missing_vectors']}; ok {report3['ok']}")  # fmt: skip
            b.check("census (pipeline) agrees", own3["detail"]["missing_vectors"] == [victim] and own3["ok"] is False, own3["problems"])
            b.check("`docintel index census` in a new process exits 1 and names the chunk", cli.returncode == 1 and victim in cli.stdout,
                    f"exit {cli.returncode}; {_short(cli.stderr, 200) if cli.returncode not in (0, 1) else ''}")  # fmt: skip
            b.say(f"deleted vector of {victim}; census ok {report3['ok']}: missing_vectors {report3['missing_vectors']}; CLI census exit {cli.returncode}")
            third = self._run(sb, raw)
            with sb.read() as ro:
                receipts3 = receipts_of(ro, third.run_id)
                stored3 = stored_run(ro, third.run_id)
                report4 = census(ro, third.source_id)
            b.check("the next run does not skip the index stage on a stale 'already indexed' belief", stage_statuses(receipts3, "index") == ["ok"],
                    receipt_line(receipts3))  # fmt: skip
            b.check("the next run is 'complete' only with the census clean again", third.status == "complete" and stored3["status"] == "complete"
                    and report4["ok"] and report4["missing_vectors"] == [], f"run {third.status}; census problems {report4['problems']}")  # fmt: skip
            b.say(f"next run: {third.status}; receipts: {receipt_line(receipts3)}; census ok {report4['ok']}")
            b.evidence.update(deleted_chunk_id=victim, census_after_delete={k: v for k, v in report3.items() if not isinstance(v, list) or v},
                              runs=[{"run_id": third.run_id, "returned": third.status, "stored": stored3["status"], "receipts": receipts3}])  # fmt: skip
            b.seconds = time.monotonic() - t0
        return [a.finish(), b.finish()]

    # ---- 8. repeated delivery

    def control_repeated_delivery(self) -> list[ControlResult]:
        c = ControlResult(
            "8", "Repeated delivery (same .eml three times)",
            "identical bytes delivered twice in-process and a third time by `docintel run` in a new process",
            "delivery_count 1 -> 2 -> 3; row counts of sources/emails/email_messages/documents/pages/units/chunks/vectors unchanged; same IDs",
        )  # fmt: skip
        sb = self.sandbox("redelivery")
        raw = clean_eml("Controls: repeated delivery")
        eml_path = sb.dir / "delivery.eml"
        eml_path.write_bytes(raw)
        snaps: list[dict[str, Any]] = []

        def snapshot(label: str, run_id: str | None, source_id: str) -> None:
            with sb.read() as ro:
                found = ids_of(ro, source_id)
                run_row = ro.execute("SELECT run_id, status FROM runs WHERE source_id = ? ORDER BY started_at DESC LIMIT 1", (source_id,)).fetchone()
                rid = run_id or run_row["run_id"]
                snaps.append({
                    "label": label, "ids": found, "counts": count_ids(found),
                    "delivery_count": _n(ro, "SELECT delivery_count FROM sources WHERE source_id = ?", source_id),
                    "scans": _n(ro, "SELECT COUNT(*) FROM scans"), "runs": _n(ro, "SELECT COUNT(*) FROM runs"),
                    "run_status": stored_run(ro, rid)["status"], "receipts": receipts_of(ro, rid),
                    "sources_total": _n(ro, "SELECT COUNT(*) FROM sources"), "documents_total": _n(ro, "SELECT COUNT(*) FROM documents"),
                })  # fmt: skip

        with sb.active():
            first = self._run(sb, raw)
            if first.source_id is None:
                c.check("first delivery stored", False, "; ".join(first.reasons))
                return [c.finish()]
            snapshot("delivery 1", first.run_id, first.source_id)
            second = self._run(sb, raw)
            snapshot("delivery 2", second.run_id, first.source_id)
            cli = sb.cli("run", str(eml_path))
            snapshot("delivery 3 (new process, CLI)", None, first.source_id)
        s1, s2, s3 = snaps
        c.check("first delivery is a complete run", first.status == "complete" and s1["run_status"] == "complete" and not first.duplicate,
                f"{first.status}; {receipt_line(s1['receipts'])}")  # fmt: skip
        c.check("second delivery is recognised as a duplicate and completes", second.duplicate and second.status == "complete"
                and second.source_id == first.source_id, f"duplicate {second.duplicate}, {second.status}, source {second.source_id}")  # fmt: skip
        c.check("second delivery re-verified instead of re-processing", [(r["stage"], r["status"]) for r in s2["receipts"]]
                == [("intake", "ok"), ("scan", "skipped"), ("extract", "skipped"), ("chunk", "skipped"), ("store_verify", "ok"), ("index", "skipped")],
                receipt_line(s2["receipts"]))  # fmt: skip
        c.check("third delivery through the CLI in a new process exits 0 with a complete run", cli.returncode == 0 and s3["run_status"] == "complete"
                and s3["runs"] == 3, f"exit {cli.returncode}; latest run {s3['run_status']}; runs {s3['runs']}; {_short(cli.stderr[-300:], 200)}")  # fmt: skip
        c.check("delivery_count increments 1 -> 2 -> 3", [s["delivery_count"] for s in snaps] == [1, 2, 3], [s["delivery_count"] for s in snaps])
        c.check("row counts unchanged across deliveries", all({k: s["counts"][k] for k in DELIVERY_TABLES} == {k: s1["counts"][k] for k in DELIVERY_TABLES}
                for s in snaps) and all(s1["counts"][k] > 0 for k in DELIVERY_TABLES), {k: [s["counts"][k] for s in snaps] for k in DELIVERY_TABLES})  # fmt: skip
        c.check("every ID identical across deliveries (incl. chunk links and lexical entries)", s1["ids"] == s2["ids"] == s3["ids"],
                [ids_digest(s["ids"]) for s in snaps])  # fmt: skip
        c.check("still one source, one document; the attachment was scanned once", all(s["sources_total"] == 1 and s["documents_total"] == 1
                and s["scans"] == 1 for s in snaps), [(s["sources_total"], s["documents_total"], s["scans"]) for s in snaps])  # fmt: skip
        c.check("no duplicate IDs", not duplicates(s3["ids"]), duplicates(s3["ids"]))
        c.say(f"delivery_count {' -> '.join(str(s['delivery_count']) for s in snaps)}; run status {', '.join(str(s['run_status']) for s in snaps)}"
              f"; CLI exit {cli.returncode}")  # fmt: skip
        c.say("rows (1st/2nd/3rd): " + ", ".join(f"{k} {'/'.join(str(s['counts'][k]) for s in snaps)}" for k in DELIVERY_TABLES))
        c.say(f"IDs digest {' = '.join(ids_digest(s['ids']) for s in snaps)}; receipts of delivery 2: {receipt_line(s2['receipts'])}")
        c.evidence.update(deliveries=[{k: v for k, v in s.items() if k != "ids"} | {"ids_digest": ids_digest(s["ids"])} for s in snaps],
                          cli_exit=cli.returncode, cli_stdout_tail=cli.stdout[-1500:])  # fmt: skip
        return [c.finish()]

    # ---- 9. restart

    def control_restart(self) -> list[ControlResult]:
        c = ControlResult(
            "9", "Restart (retrieval from the on-disk store in a new process)",
            "nothing: after the clean control completed and its connection was closed, new Python processes run "
            "`docintel index search` and `docintel status`",
            f"the new process retrieves the chunk holding '{SEARCH_EXPECT}' from the stored index (semantic + lexical) and shows the run 'complete'",
        )  # fmt: skip
        base = self.baseline()
        sb = base.sandbox
        if not base.complete or base.source_id is None:
            c.check("a completed clean run exists to restart from", False, f"clean control run status: {base.run.status}")
            return [c.finish()]
        with sb.active(), sb.read() as ro:
            expected = sorted(r[0] for r in ro.execute("SELECT chunk_id FROM chunks WHERE source_id = ? AND kind <> 'email_message'"
                                                       " AND text LIKE ?", (base.source_id, f"%{SEARCH_EXPECT}%")))  # fmt: skip
        search = sb.cli("index", "search", SEARCH_QUERY, "--source", base.source_id, "--json", "-k", "5")
        status_all = sb.cli("status")
        status_one = sb.cli("status", base.source_id)
        hits: list[dict[str, Any]] = []
        with contextlib.suppress(ValueError):
            hits = json.loads(search.stdout)
        ranked = [h.get("chunk_id") for h in hits]
        rank = next((i + 1 for i, cid in enumerate(ranked) if cid in expected), None)
        top = hits[rank - 1] if rank else {}
        scores = top.get("scores") or {}
        c.check("the expected chunk exists in the stored corpus", len(expected) >= 1, expected)
        c.check("`docintel index search` (new process) exits 0 and returns results", search.returncode == 0 and bool(hits),
                f"exit {search.returncode}, {len(hits)} hit(s); {_short(search.stderr[-300:], 200) if search.returncode else ''}")  # fmt: skip
        c.check("the expected chunk is the top document hit (rank <= 2, the email chunk may precede it)", rank is not None and rank <= 2,
                f"rank {rank} of {len(ranked)}")  # fmt: skip
        c.check(f"the retrieved text carries the value '{SEARCH_EXPECT}'", SEARCH_EXPECT in (top.get("text") or ""), _short(top.get("text"), 120))
        c.check("both the vector and the lexical index answered from disk", scores.get("vector") is not None and scores.get("bm25") is not None
                and scores.get("semantic", "ok") == "ok", {k: scores.get(k) for k in ("fused", "bm25", "vector", "semantic")})  # fmt: skip
        c.check("`docintel status` (new process) lists the source with a complete run", status_all.returncode == 0
                and base.source_id in status_all.stdout and "complete" in status_all.stdout, f"exit {status_all.returncode}")  # fmt: skip
        c.check("`docintel status <source>` (new process) shows the stored receipts", status_one.returncode == 0
                and "store_verify" in status_one.stdout and base.run.run_id in status_one.stdout, f"exit {status_one.returncode}")  # fmt: skip
        c.say(f"search exit {search.returncode}: expected chunk {expected[0] if expected else '-'} at rank {rank} of {len(ranked)}; "
              f"cosine {round(scores.get('vector') or 0, 3)} (rank {scores.get('vector_rank')}), bm25 rank {scores.get('bm25_rank')}")  # fmt: skip
        c.say(f"retrieved text: {_short(top.get('text'), 110)}")
        c.say(f"status exit {status_all.returncode}: source listed {base.source_id in status_all.stdout}, 'complete' shown "
              f"{'complete' in status_all.stdout}")  # fmt: skip
        c.evidence.update(query=SEARCH_QUERY, expected_chunk_ids=expected, ranked_chunk_ids=ranked, top_scores=scores,
                          search_command=["docintel", "index", "search", SEARCH_QUERY, "--source", base.source_id, "--json", "-k", "5"],
                          status_stdout_tail=status_all.stdout[-1200:])  # fmt: skip
        return [c.finish()]

    # ---- 10. unsupported question

    def control_unsupported_question(self) -> list[ControlResult]:
        from ..answer import answer_question
        from ..llm import get_llm

        a = ControlResult(
            "10a", "Unsupported question (real LLM must abstain)",
            f"a question the stored email and PDF cannot answer: \"{UNSUPPORTED_QUESTION}\"",
            "answer status 'abstained', stored as such, no material claim and no fabricated value",
        )  # fmt: skip
        b = ControlResult(
            "10b", "Unsupported question (no LLM available)",
            "DOCINTEL_LLM_PROVIDER=none, same question",
            "answer status 'failed' stating that the LLM is unavailable; no claims; answer receipt 'failed'",
        )  # fmt: skip
        base = self.baseline()
        sb, sid = base.sandbox, base.source_id
        if not base.complete or sid is None:
            for c in (a, b):
                c.check("a completed clean run exists to ask against", False, f"clean control run status: {base.run.status}")
            return [a.finish(), b.finish()]

        def ask() -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
            conn = sb.connect()
            try:
                result = answer_question(conn, sid, UNSUPPORTED_QUESTION)
            finally:
                conn.close()
            with sb.read() as ro:
                row = ro.execute("SELECT status, answer_text, claims_json, provider, model, usage_json FROM answers WHERE answer_id = ?",
                                 (result["answer_id"],)).fetchone()  # fmt: skip
                rec = [dict(r) for r in ro.execute("SELECT status, error, detail_json FROM stage_receipts WHERE stage = 'answer'"
                                                   " ORDER BY receipt_id DESC LIMIT 1")]  # fmt: skip
            return result, (dict(row) if row else {}), rec

        with sb.active():
            # -- 10a: the real model
            t0 = time.monotonic()
            if self.skip_llm:
                a.status, a.note = NOT_RUN, "--skip-llm was given; the real-LLM abstention was not executed"
                a.say("NOT RUN (--skip-llm)")
            else:
                with env_override(DOCINTEL_LLM_PROVIDER=self.res.llm_provider):
                    llm = get_llm()
                    if llm is None:
                        a.status, a.note = NOT_RUN, f"no LLM provider is available (DOCINTEL_LLM_PROVIDER={self.res.llm_provider})"
                        a.say("NOT RUN (no LLM provider available)")
                    else:
                        result, row, rec = ask()
                        claims = db.unj(row.get("claims_json"), [])
                        usage = db.unj(row.get("usage_json"), {})
                        text = re.sub(r"\[(?:PDF|Email)[^\]]*\]", " ", row.get("answer_text") or "")
                        allowed_numbers = set(re.findall(r"\d[\d,.]*", UNSUPPORTED_QUESTION))
                        loose = [x for x in re.findall(r"\d[\d,.]*", text) if x.rstrip(".,") not in {y.rstrip(".,") for y in allowed_numbers}]
                        material = [k for k in claims if k.get("kind") != "abstention"]
                        a.check("a real model was called (not a cached or stubbed reply)", (usage.get("calls") or 0) >= 1 and bool(row.get("model")),
                                f"provider {row.get('provider')}, model {row.get('model')}, calls {usage.get('calls')}, cache hits "
                                f"{usage.get('cache_hits')}, cost ${usage.get('cost_usd')}")  # fmt: skip
                        a.check("answer status is 'abstained' as returned and as stored", result["status"] == "abstained"
                                and row.get("status") == "abstained", f"returned '{result['status']}', stored '{row.get('status')}'")  # fmt: skip
                        a.check("the answer says it is not supported", "not supported" in (row.get("answer_text") or "").lower(),
                                _short(row.get("answer_text"), 160))  # fmt: skip
                        a.check("no material claim is asserted", not material, [_short(k.get("text"), 80) for k in material])
                        a.check("no value appears that is not in the question itself", not loose, loose)
                        a.say(f"answer status {row.get('status')} ({row.get('provider')}:{row.get('model')}, {usage.get('calls')} call(s), "
                              f"${usage.get('cost_usd')}); claims {len(claims)}, material {len(material)}")  # fmt: skip
                        a.say(f"answer: {_short(row.get('answer_text'), 170)}")
                        a.evidence.update(answer_id=result["answer_id"], answer_text=row.get("answer_text"), claims=claims, usage=usage,
                                          provider=row.get("provider"), model=row.get("model"), answer_receipt=rec)  # fmt: skip
            a.seconds = time.monotonic() - t0

            # -- 10b: no provider (the sandbox already forces 'none'; stated again for clarity)
            t0 = time.monotonic()
            with env_override(DOCINTEL_LLM_PROVIDER="none"):
                result, row, rec = ask()
                with sb.read() as ro:
                    answer_fail = _n(ro, "SELECT COUNT(*) FROM failures WHERE stage = 'answer' AND code = 'answer_failed' AND source_id = ?", sid)
            claims = db.unj(row.get("claims_json"), [])
            text = row.get("answer_text") or ""
            b.check("answer status is 'failed' as returned and as stored", result["status"] == "failed" and row.get("status") == "failed",
                    f"returned '{result['status']}', stored '{row.get('status')}'")  # fmt: skip
            b.check("the stored text states the LLM is unavailable", "LLM unavailable" in text and text.startswith("No answer was produced"),
                    _short(text, 160))  # fmt: skip
            b.check("no claims, no provider, no model recorded", not claims and not row.get("provider") and not row.get("model"),
                    f"claims {len(claims)}, provider {row.get('provider')}, model {row.get('model')}")  # fmt: skip
            b.check("answer receipt is 'failed' and a failure row exists", bool(rec) and rec[0]["status"] == "failed" and answer_fail >= 1,
                    f"receipt {rec[0]['status'] if rec else None}: {rec[0]['error'] if rec else ''}; failure rows {answer_fail}")  # fmt: skip
            b.say(f"answer status {row.get('status')}; claims {len(claims)}; answer receipt {rec[0]['status'] if rec else '-'}")
            b.say(f"answer: {_short(text, 170)}")
            b.evidence.update(answer_id=result["answer_id"], answer_text=text, answer_receipt=rec)
            b.seconds = time.monotonic() - t0
        return [a.finish(), b.finish()]

    # ---- 11. unsupported attachment type

    def control_unsupported_attachment(self) -> list[ControlResult]:
        from ..index import census

        c = ControlResult(
            "11", "Unsupported attachment type (clean .bin)",
            "a clean 2 kB binary named telemetry.bin (application/octet-stream) as the only attachment; then the same .eml again",
            "document 'unsupported' with a failure row, email still stored and indexed, run NOT 'complete' on the first delivery and on re-delivery",
        )  # fmt: skip
        sb = self.sandbox("unsupported")
        raw = build_eml("Controls: unsupported attachment", [("telemetry.bin", "application/octet-stream", unsupported_bytes())],
                        body=CLEAN_BODY)  # fmt: skip
        with sb.active():
            run = self._run(sb, raw)
            doc_id = run.document_ids[0]
            with sb.read() as ro:
                receipts = receipts_of(ro, run.run_id)
                doc = documents_of(ro, run.source_id)[0]
                scans = scans_of(ro, doc_id)
                rows = document_rows(ro, doc_id)
                fails = failures_of(ro, document_id=doc_id)
                found = ids_of(ro, run.source_id)
                report = census(ro, run.source_id)
                c.not_complete(run, ro, receipts, allowed=("held", "failed"))
            again = self._run(sb, raw)
            with sb.read() as ro:
                receipts2 = receipts_of(ro, again.run_id)
                stored2 = stored_run(ro, again.run_id)
                doc2 = documents_of(ro, again.source_id)[0]
        c.check("the scanner passed it (scan 'clean')", bool(scans) and scans[-1]["result"] == "clean", scans[-1]["result"] if scans else None)
        c.check("document status is 'unsupported' with the reason", doc["status"] == "unsupported" and bool(doc["status_reason"]),
                f"{doc['status']}: {doc['status_reason']}")  # fmt: skip
        c.check("an 'unsupported_type' failure row exists", any(f["code"] == "unsupported_type" for f in fails), [f["code"] for f in fails])
        c.check("extract receipt is not 'ok'", stage_statuses(receipts, "extract") in (["held"], ["failed"]), receipt_line(receipts))
        c.check("zero pages/units/chunks/index rows for the document", not any(rows.values()), rows)
        c.check("the email is still stored, chunked and indexed", len(found["sources"]) == 1 and len(found["email_messages"]) >= 1
                and len(found["chunks"]) >= 1 and report["ok"], f"{count_ids(found)}; census ok {report['ok']}")  # fmt: skip
        c.check("re-delivery of the same .eml is not reported 'complete' either (the document is still not extracted)",
                again.status != "complete" and stored2["status"] != "complete" and doc2["status"] == "unsupported",
                f"second run returned '{again.status}', stored '{stored2['status']}', reasons {stored2['reasons']}; receipts: "
                f"{receipt_line(receipts2)}; document {doc2['status']}")  # fmt: skip
        c.say(f"run {run.status}; document {doc['status']} ({_short(doc['status_reason'], 100)})")
        c.say(f"receipts: {receipt_line(receipts)}; failure rows {[f['code'] for f in fails]}")
        c.say(f"email stored: messages {len(found['email_messages'])}, chunks {len(found['chunks'])}, census ok {report['ok']}")
        c.say(f"re-delivery: run {again.status}; receipts: {receipt_line(receipts2)}; reasons {stored2['reasons'] or 'none'}")
        c.evidence.update(document=doc, rows=rows, failures=fails, counts=count_ids(found))
        c.evidence.setdefault("runs", []).append({"run_id": again.run_id, "returned": again.status, "stored": stored2["status"],
                                                  "reasons": stored2["reasons"], "receipts": receipts2})  # fmt: skip
        return [c.finish()]


# (number, title, method name) - `--only` selects by number
CONTROLS: list[tuple[str, str, str]] = [
    ("1", "scan refusal", "control_scan_refusal"),
    ("2", "clean control", "control_clean"),
    ("3", "scan failure / limit", "control_scan_failure"),
    ("4", "corrupted input", "control_corrupted"),
    ("5", "missing page + recovery", "control_missing_page"),
    ("6", "failed write + retry", "control_failed_write"),
    ("7", "indexing error + recovery", "control_index_error"),
    ("8", "repeated delivery", "control_repeated_delivery"),
    ("9", "restart", "control_restart"),
    ("10", "unsupported question", "control_unsupported_question"),
    ("11", "unsupported attachment type", "control_unsupported_attachment"),
]


def run_controls(*, skip_llm: bool = False, only: list[str] | None = None, keep: bool = False,
                 log: Callable[[str], None] | None = None) -> dict[str, Any]:  # fmt: skip
    """Run the selected controls and return the report (also what `controls.json` holds)."""
    log = log or (lambda _msg: None)
    known = {n for n, _, _ in CONTROLS}
    wanted = [str(x).strip() for x in only] if only else None
    if wanted and (bad := [x for x in wanted if x not in known]):
        raise ValueError(f"unknown control(s) {bad}; choose from {sorted(known, key=int)}")
    started, t_all = db.utcnow(), time.monotonic()
    results: list[ControlResult] = []
    with Harness(skip_llm=skip_llm, keep=keep, log=log) as h:
        res = h.res
        for number, title, method in CONTROLS:
            if wanted and number not in wanted:
                continue
            log(f"control {number}: {title} ...")
            t0 = time.monotonic()
            try:
                rows = getattr(h, method)()
            except Exception as exc:  # noqa: BLE001 - a crashed control is a failed control, shown as such
                crashed = ControlResult(number, title, "-", "-", status=ERROR)
                crashed.say(f"the control crashed: {type(exc).__name__}: {_short(exc, 300)}")
                crashed.evidence["traceback"] = traceback.format_exc()[-4000:]
                crashed.check("control ran to the end", False, f"{type(exc).__name__}: {exc}")
                rows = [crashed]
            elapsed = time.monotonic() - t0
            for r in rows:
                r.seconds = r.seconds or elapsed / len(rows)
                log(f"  {r.id:<4} {r.status:<8} {r.control}  ({r.seconds:.1f}s)")
                for bad_check in (k for k in r.checks if not k["ok"]):
                    log(f"         failed check: {bad_check['check']} - {bad_check['detail']}")
            results += rows
        kept = [str(sb.dir) for sb in h._sandboxes] if keep else []
    tally = {s: sum(1 for r in results if r.status == s) for s in (PASS, FAIL, ERROR, NOT_RUN)}
    return {
        "report": "negative controls (A05)", "started_at": started, "finished_at": db.utcnow(),
        "seconds": round(time.monotonic() - t_all, 1), "skip_llm": skip_llm, "selected": wanted or "all",
        "ok": bool(results) and tally[FAIL] == 0 and tally[ERROR] == 0,
        "all_run_and_passed": bool(results) and tally[PASS] == len(results) and not wanted,
        "tally": tally, "not_run": [r.id for r in results if r.status == NOT_RUN],
        "failed": [r.id for r in results if r.status in (FAIL, ERROR)],
        "environment": {"clamav_signatures": str(res.clamav_db), "embedding_cache": str(res.fastembed_cache) if res.fastembed_cache else None,
                        "embed_model": get_settings().embed_model, "llm_provider_for_10a": res.llm_provider, "extraction_llm": "none",
                        "kept_data_dirs": kept},
        "controls": [r.to_dict() for r in results],
    }  # fmt: skip


def write_report(report: dict[str, Any], reports_dir: Path | None = None) -> Path:
    out = reports_dir or (get_settings().data_dir / "reports")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "controls.json"
    path.write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return path


_STYLE = {PASS: "green", FAIL: "red", ERROR: "red", NOT_RUN: "yellow"}


def print_table(report: dict[str, Any], console: Any = None) -> None:
    from rich.console import Console
    from rich.table import Table
    from rich.text import Text

    if console is None:
        probe = Console()
        console = probe if probe.is_terminal else Console(width=230)
    t = Table(title="Negative controls (A05) - every outcome below was read back from the SQLite file", title_justify="left",
              show_lines=True, expand=True)  # fmt: skip
    for col, ratio in (("#", None), ("control", 3), ("what was injected", 4), ("expected visible outcome", 5),
                       ("actual outcome (read back)", 9), ("result", None)):  # fmt: skip
        t.add_column(col, overflow="fold", ratio=ratio)
    for r in report["controls"]:
        actual = "\n".join(r["actual"])
        for k in r["failed_checks"]:
            actual += f"\nFAILED CHECK: {k['check']} - {k['detail']}"
        if r["note"]:
            actual += f"\n{r['note']}"
        t.add_row(r["id"], Text(r["control"]), Text(r["injected"]), Text(r["expected"]), Text(actual.strip()),
                  Text(r["status"], style=_STYLE.get(r["status"], "white")))  # fmt: skip
    console.print(t)
    tally = report["tally"]
    console.print(f"{len(report['controls'])} control row(s): {tally[PASS]} PASS, {tally[FAIL]} FAIL, {tally[ERROR]} ERROR, "
                  f"{tally[NOT_RUN]} NOT RUN  -  {report['seconds']}s", markup=False, highlight=False)  # fmt: skip
    if report["not_run"]:
        console.print(f"NOT RUN (not counted as passed): {', '.join(report['not_run'])}", markup=False, highlight=False)
    if report["failed"]:
        console.print(f"FAILED: {', '.join(report['failed'])}", markup=False, highlight=False)
