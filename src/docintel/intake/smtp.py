"""Local SMTP listener: the controlled incoming mailbox.

The message is stored durably (intake committed and re-read) BEFORE the server answers 250, and the
250 reply carries the sha256 of the bytes that were received. The rest of the pipeline then runs in
a single background worker. SMTP transport may legitimately alter message bytes (line endings,
dot-stuffing), so the recorded hash is of the bytes as received, and the attachment hash - computed
from the decoded MIME part - is the transport-independent one.
"""

from __future__ import annotations

import asyncio
import re
import smtplib
import threading
from concurrent.futures import ThreadPoolExecutor
from email import policy
from email.parser import BytesHeaderParser
from email.utils import getaddresses
from pathlib import Path
from typing import Any

from .. import db, ids

DEFAULT_MAX_BYTES = 200 * 1024 * 1024


class PipelineHandler:
    def __init__(self, *, stop_after: str | None = None, force: bool = False, on_event: Any = None) -> None:
        self.stop_after = stop_after
        self.force = force
        self.on_event = on_event or (lambda kind, payload: None)
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="docintel-pipeline")
        self.processed = threading.Event()
        self.results: list[Any] = []

    def _intake(self, raw: bytes) -> tuple[str, Any]:
        from .. import pipeline

        conn = db.connect()
        try:
            return pipeline.begin_run(conn, raw, channel="smtp", options={"stop_after": self.stop_after, "force": self.force})
        finally:
            conn.close()

    def _process(self, run_id: str, ingest: Any) -> None:
        from .. import pipeline

        conn = db.connect()
        try:
            result = pipeline.process_source(conn, run_id, ingest, stop_after=self.stop_after, force=self.force)
            self.results.append(result)
            self.on_event("processed", result)
        except Exception as exc:  # noqa: BLE001 - already recorded as a failed run
            self.on_event("error", exc)
        finally:
            conn.close()
            self.processed.set()

    async def handle_DATA(self, server: Any, session: Any, envelope: Any) -> str:
        raw = envelope.original_content or envelope.content
        if isinstance(raw, str):
            raw = raw.encode("utf-8", "surrogateescape")
        sha = ids.sha256_hex(raw)
        self.on_event("received", {"sha256": sha, "size": len(raw), "peer": session.peer,
                                   "mail_from": envelope.mail_from, "rcpt_tos": envelope.rcpt_tos})  # fmt: skip
        loop = asyncio.get_running_loop()
        try:
            run_id, ingest = await loop.run_in_executor(None, self._intake, raw)
        except Exception as exc:  # noqa: BLE001
            self.on_event("error", exc)
            return f"451 intake failed, nothing stored: {type(exc).__name__}"
        if ingest is None:
            self.on_event("rejected", {"run_id": run_id, "sha256": sha})
            self.processed.set()
            return f"554 message not accepted, nothing stored (run {run_id})"
        self.on_event("stored", ingest)
        self.worker.submit(self._process, run_id, ingest)
        return (
            f"250 OK stored source_id={ingest.source_id} sha256={sha} bytes={len(raw)}"
            f" duplicate={'yes' if ingest.duplicate else 'no'} run={run_id}"
        )


def start_server(handler: PipelineHandler, host: str, port: int, max_bytes: int = DEFAULT_MAX_BYTES) -> Any:
    from aiosmtpd.controller import Controller

    controller = Controller(handler, hostname=host, port=port, data_size_limit=max_bytes, ready_timeout=15)
    controller.start()
    return controller


def send_file(path: Path, host: str, port: int, mail_from: str | None = None, rcpt_to: list[str] | None = None) -> dict[str, Any]:
    """Deliver an .eml to an SMTP server. SMTP requires CRLF line endings, so a file with bare LF
    (or CR) line endings is converted on the wire and the server then receives different bytes;
    a CRLF file is sent unchanged (smtplib adds only dot-stuffing, which the server removes)."""
    raw = path.read_bytes()
    wire = re.sub(rb"\r\n|\n|\r", b"\r\n", raw)
    headers = BytesHeaderParser(policy=policy.compat32).parsebytes(raw, headersonly=True)
    if not mail_from:
        addrs = getaddresses([str(h) for h in headers.get_all("From", [])])
        mail_from = addrs[0][1] if addrs and addrs[0][1] else "sender@localhost"
    if not rcpt_to:
        fields = [str(h) for name in ("To", "Cc") for h in headers.get_all(name, [])]
        rcpt_to = [a for _, a in getaddresses(fields) if a] or ["inbox@localhost"]
    with smtplib.SMTP(host, port, timeout=900) as smtp:
        smtp.ehlo()
        advertised = int(smtp.esmtp_features.get("size") or 0)
        code, resp = smtp.mail(mail_from)
        if code != 250:
            raise smtplib.SMTPSenderRefused(code, resp, mail_from)
        for rcpt in rcpt_to:
            code, resp = smtp.rcpt(rcpt)
            if code not in (250, 251):
                raise smtplib.SMTPRecipientsRefused({rcpt: (code, resp)})
        code, resp = smtp.data(wire)
    reply = resp.decode("utf-8", "replace") if isinstance(resp, bytes) else str(resp)
    received_sha = None
    for token in reply.split():
        if token.startswith("sha256="):
            received_sha = token.split("=", 1)[1]
    return {
        "code": code, "reply": reply, "file_sha256": ids.sha256_hex(raw), "file_size": len(raw),
        "server_sha256": received_sha, "mail_from": mail_from, "rcpt_to": rcpt_to,
        "server_size_limit": advertised, "line_endings_converted": wire != raw,
        "wire_sha256": ids.sha256_hex(wire), "wire_size": len(wire),
    }  # fmt: skip
