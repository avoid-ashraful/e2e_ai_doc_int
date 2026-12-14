"""Durable intake: one transaction per delivered message, deterministic IDs, verified readback."""

from __future__ import annotations

import os
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import db, ids, receipts
from .dates import parse_sent
from .mime import ParsedEmail, parse_email
from .thread import split_body

EMAIL_REVISION = ids.revision_id("email", 1)

# (label, SQL counting the rows that belong to one source)
_COUNT_SQL: dict[str, str] = {
    "sources": "SELECT COUNT(*) FROM sources WHERE source_id = :s",
    "emails": "SELECT COUNT(*) FROM emails WHERE source_id = :s",
    "email_messages": "SELECT COUNT(*) FROM email_messages m JOIN emails e USING (email_id) WHERE e.source_id = :s",
    "documents": "SELECT COUNT(*) FROM documents WHERE source_id = :s",
    "scans": "SELECT COUNT(*) FROM scans x JOIN documents d USING (document_id) WHERE d.source_id = :s",
    "pages": "SELECT COUNT(*) FROM pages p JOIN documents d USING (document_id) WHERE d.source_id = :s",
    "units": "SELECT COUNT(*) FROM units WHERE source_id = :s",
    "units_email": "SELECT COUNT(*) FROM units WHERE source_id = :s AND message_pk IS NOT NULL",
    "units_document": "SELECT COUNT(*) FROM units WHERE source_id = :s AND document_id IS NOT NULL",
    "tables": "SELECT COUNT(*) FROM tables t JOIN documents d USING (document_id) WHERE d.source_id = :s",
    "table_cells": "SELECT COUNT(*) FROM table_cells c JOIN tables t USING (table_id)"
    " JOIN documents d USING (document_id) WHERE d.source_id = :s",
    "chunks": "SELECT COUNT(*) FROM chunks WHERE source_id = :s",
    "chunk_units": "SELECT COUNT(*) FROM chunk_units cu JOIN chunks c USING (chunk_id) WHERE c.source_id = :s",
    "chunk_fts": "SELECT COUNT(*) FROM chunk_fts WHERE chunk_id IN (SELECT chunk_id FROM chunks WHERE source_id = :s)",
    "chunk_vectors": "SELECT COUNT(*) FROM chunk_vectors v JOIN chunks c USING (chunk_id) WHERE c.source_id = :s",
    "questions": "SELECT COUNT(*) FROM questions WHERE source_id = :s",
    "answers": "SELECT COUNT(*) FROM answers WHERE source_id = :s",
    "failures": "SELECT COUNT(*) FROM failures WHERE source_id = :s",
    "stage_receipts": "SELECT COUNT(*) FROM stage_receipts WHERE source_id = :s",
}  # fmt: skip
INTAKE_TABLES = ("sources", "emails", "email_messages", "documents", "units_email")


@dataclass
class IngestResult:
    source_id: str
    email_id: str
    document_ids: list[str]
    duplicate: bool
    sha256: str = ""
    size_bytes: int = 0
    delivery_count: int = 1
    message_count: int = 0
    counts: dict[str, int] = field(default_factory=dict)


def source_counts(conn: sqlite3.Connection, source_id: str, tables: tuple[str, ...] | None = None) -> dict[str, int]:
    """Row counts per table for one source, read from the database now."""
    out = {}
    for name in tables or tuple(_COUNT_SQL):
        out[name] = conn.execute(_COUNT_SQL[name], {"s": source_id}).fetchone()[0]
    return out


def _unit_text(sender: str | None, sent_raw: str | None, sent_utc: str | None, recipients: str | None,
               subject: str | None, body: str) -> str:  # fmt: skip
    sent = sent_raw or ""
    if sent_utc:
        sent = f"{sent} [UTC {sent_utc}]".strip()
    head = [
        f"From: {sender or '(not stated)'}",
        f"Sent: {sent or '(not stated)'}",
        f"To: {recipients or '(not stated)'}",
        f"Subject: {subject or '(not stated)'}",
    ]
    return "\n".join(head) + "\n\n" + body


def build_rows(raw: bytes, channel: str) -> dict[str, Any]:
    """Parse the message and build every row to be stored. Pure: touches no database."""
    parsed: ParsedEmail = parse_email(raw)
    sha = ids.sha256_hex(raw)
    sid, eid = ids.source_id(sha), ids.email_id(sha)
    now = db.utcnow()

    source = {
        "source_id": sid, "channel": channel, "sha256": sha, "size_bytes": len(raw), "raw": raw,
        "received_at": now, "delivery_count": 1, "last_delivered_at": now,
    }  # fmt: skip
    email_row = {
        "email_id": eid, "source_id": sid, "message_id": parsed.message_id, "subject": parsed.subject,
        "from_addr": parsed.from_addr, "to_addrs": db.j(parsed.to_addrs), "cc_addrs": db.j(parsed.cc_addrs),
        "date_raw": parsed.date_raw, "date_utc": parsed.date_utc, "in_reply_to": parsed.in_reply_to,
        "references_hdr": parsed.references, "headers_json": db.j(parsed.headers),
        "body_text": parsed.body_text, "body_html": parsed.body_html, "mime_tree": db.j(parsed.mime_tree),
    }  # fmt: skip

    segments = split_body(parsed.body_text)  # newest first
    total = len(segments)
    messages, units, notes = [], [], []
    for pos, seg in enumerate(segments):
        seq = total - pos  # 1 = oldest
        latest = pos == 0
        if latest:
            sender, subject = parsed.from_addr, parsed.subject
            recipients = ", ".join(parsed.to_addrs) or None
            if parsed.cc_addrs:
                recipients = f"{recipients or ''}; Cc: {', '.join(parsed.cc_addrs)}".lstrip("; ")
            sent_raw, sent_utc = parsed.date_raw, parsed.date_utc
            note = "top-level message; headers from the RFC 822 header"
        else:
            sender, subject = seg.sender, seg.subject
            recipients = seg.recipients
            if seg.cc:
                recipients = f"{recipients or ''}; Cc: {seg.cc}".lstrip("; ")
            sent_raw = seg.sent_raw
            pd = parse_sent(sent_raw, parsed.date_offset_minutes)
            sent_utc = pd.utc
            note = f"quoted message delimited by {seg.style}; sent date: {pd.resolution}"
        start, end = seg.span
        pk = ids.message_pk(eid, seq)
        body = seg.body
        messages.append({
            "message_pk": pk, "email_id": eid, "seq": seq, "is_latest": int(latest), "sender": sender,
            "recipients": recipients, "sent_raw": sent_raw, "sent_utc": sent_utc, "subject": subject,
            "body": body, "char_start": start, "char_end": end,
        })  # fmt: skip
        units.append({
            "unit_id": ids.unit_id(pk, 1), "source_id": sid, "document_id": None, "page_id": None,
            "page_no": None, "message_pk": pk, "seq": seq, "kind": "email_message",
            "text": _unit_text(sender, sent_raw, sent_utc, recipients, subject, body),
            "readings": db.j({"intake": note}), "uncertain": 0, "revision_id": EMAIL_REVISION,
        })  # fmt: skip
        notes.append({"seq": seq, "message_pk": pk, "note": note, "sent_raw": sent_raw, "sent_utc": sent_utc})
    messages.sort(key=lambda m: m["seq"])
    units.sort(key=lambda u: u["seq"])

    documents = []
    for att in parsed.attachments:
        reason = None
        if att.incomplete:
            reason = "MIME part may be incomplete: " + ", ".join(att.incomplete)
        documents.append({
            "document_id": ids.document_id(sha, att.part_index, att.sha256), "source_id": sid,
            "email_id": eid, "part_index": att.part_index, "filename": att.filename,
            "content_type": att.content_type, "transfer_encoding": att.transfer_encoding,
            "sha256": att.sha256, "size_bytes": len(att.data), "bytes": att.data,
            "status": "received", "status_reason": reason,
        })  # fmt: skip
    return {
        "sha256": sha, "source_id": sid, "email_id": eid, "source": source, "email": email_row,
        "messages": messages, "units": units, "documents": documents, "notes": sorted(notes, key=lambda n: n["seq"]),
        "body_text_origin": parsed.body_text_origin,
    }  # fmt: skip


def _write_rows(conn: sqlite3.Connection, rows: dict[str, Any]) -> None:
    db.upsert(conn, "sources", rows["source"], "source_id")
    db.upsert(conn, "emails", rows["email"], "email_id")
    for m in rows["messages"]:
        db.upsert(conn, "email_messages", m, "message_pk")
    for d in rows["documents"]:
        db.upsert(conn, "documents", d, "document_id")
    for u in rows["units"]:
        db.upsert(conn, "units", u, "unit_id")


def _existing(conn: sqlite3.Connection, sha: str) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT s.source_id, e.email_id FROM sources s JOIN emails e USING (source_id) WHERE s.sha256 = ?",
        (sha,),
    ).fetchone()


def ingest_eml(conn: sqlite3.Connection, raw: bytes, *, channel: str, run_id: str | None = None) -> IngestResult:
    """Store one delivered message. Identical bytes delivered again only bump delivery_count.

    Everything for the message is written in ONE transaction: any failure leaves no rows.
    """
    raw = bytes(raw)
    sha = ids.sha256_hex(raw)
    sid, eid = ids.source_id(sha), ids.email_id(sha)
    with receipts.stage(conn, "intake", run_id=run_id, source_id=sid) as receipt:
        receipt.detail.update(sha256=sha, size_bytes=len(raw), channel=channel)
        rows = None if _existing(conn, sha) else build_rows(raw, channel)

        duplicate = False
        with db.transaction(conn):
            if _existing(conn, sha):  # re-checked under the write lock
                duplicate = True
                conn.execute(
                    "UPDATE sources SET delivery_count = delivery_count + 1, last_delivered_at = ?"
                    " WHERE sha256 = ?",
                    (db.utcnow(), sha),
                )
            else:
                _write_rows(conn, rows if rows is not None else build_rows(raw, channel))

        # a returned call is not a commit: re-read what is actually stored
        src = conn.execute(
            "SELECT sha256, size_bytes, delivery_count, channel, received_at FROM sources WHERE source_id = ?", (sid,)
        ).fetchone()
        if src is None or src["sha256"] != sha or src["size_bytes"] != len(raw):
            raise RuntimeError("intake committed but the source row could not be re-read intact")
        docs = conn.execute(
            "SELECT document_id, part_index, filename, content_type, sha256, size_bytes, status, status_reason"
            " FROM documents WHERE source_id = ? ORDER BY part_index",
            (sid,),
        ).fetchall()
        msgs = conn.execute(
            "SELECT seq, is_latest, sender, sent_raw, sent_utc FROM email_messages WHERE email_id = ? ORDER BY seq",
            (eid,),
        ).fetchall()
        counts = source_counts(conn, sid, INTAKE_TABLES)
        receipt.counts.update(counts)
        receipt.counts["delivery_count"] = src["delivery_count"]
        receipt.detail.update(
            duplicate=duplicate,
            first_channel=src["channel"],
            first_received_at=src["received_at"],
            attachments=[dict(d) for d in docs],
            messages=[dict(m) for m in msgs],
        )
        if rows is not None and not duplicate:
            receipt.detail["message_notes"] = rows["notes"]
            receipt.detail["body_text_origin"] = rows["body_text_origin"]
        return IngestResult(
            source_id=sid,
            email_id=eid,
            document_ids=[d["document_id"] for d in docs],
            duplicate=duplicate,
            sha256=sha,
            size_bytes=len(raw),
            delivery_count=src["delivery_count"],
            message_count=len(msgs),
            counts=counts,
        )


def _fresh_connection(conn: sqlite3.Connection) -> tuple[sqlite3.Connection, bool]:
    """A second, read-only connection to the same file: it can only see committed data."""
    path = next((r[2] for r in conn.execute("PRAGMA database_list") if r[1] == "main"), "")
    if not path:
        return conn, False
    fresh = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=60)
    fresh.row_factory = sqlite3.Row
    return fresh, True


def verify_readback(conn: sqlite3.Connection, source_id: str, *, reparse: bool = True) -> dict[str, Any]:
    """Re-read the stored BLOBs through a fresh read-only connection, re-hash them and compare with
    the recorded hashes and sizes. With `reparse`, the stored message is parsed again and every
    attachment must come out of its MIME part with the recorded hash."""
    fresh, separate = _fresh_connection(conn)
    try:
        mismatches: list[str] = []
        out: dict[str, Any] = {"source_id": source_id, "separate_connection": separate, "ok": False}
        row = fresh.execute(
            "SELECT sha256, size_bytes, raw, delivery_count, channel FROM sources WHERE source_id = ?", (source_id,)
        ).fetchone()
        if row is None:
            out["mismatches"] = [f"source {source_id} not found"]
            out["counts"] = source_counts(fresh, source_id)
            return out
        raw = bytes(row["raw"])
        actual = ids.sha256_hex(raw)
        out["source"] = {
            "recorded_sha256": row["sha256"], "readback_sha256": actual,
            "recorded_size": row["size_bytes"], "readback_size": len(raw),
            "match": actual == row["sha256"] and len(raw) == row["size_bytes"],
            "delivery_count": row["delivery_count"], "channel": row["channel"],
        }  # fmt: skip
        if not out["source"]["match"]:
            mismatches.append("source raw bytes do not match the recorded sha256/size")
        if ids.source_id(actual) != source_id:
            mismatches.append("source_id is not derived from the stored bytes")

        reparsed: dict[int, str] = {}
        if reparse:
            try:
                reparsed = {a.part_index: a.sha256 for a in parse_email(raw).attachments}
            except Exception as exc:  # noqa: BLE001
                mismatches.append(f"stored message could not be re-parsed: {exc}")
        docs = []
        cur = fresh.execute(
            "SELECT document_id, part_index, filename, sha256, size_bytes, bytes, status FROM documents"
            " WHERE source_id = ? ORDER BY part_index",
            (source_id,),
        )
        for d in cur:
            data = bytes(d["bytes"])
            got = ids.sha256_hex(data)
            entry = {
                "document_id": d["document_id"], "part_index": d["part_index"], "filename": d["filename"],
                "status": d["status"], "recorded_sha256": d["sha256"], "readback_sha256": got,
                "recorded_size": d["size_bytes"], "readback_size": len(data),
                "match": got == d["sha256"] and len(data) == d["size_bytes"],
            }  # fmt: skip
            if not entry["match"]:
                mismatches.append(f"document {d['document_id']} bytes do not match the recorded sha256/size")
            if ids.document_id(actual, d["part_index"], got) != d["document_id"]:
                mismatches.append(f"document {d['document_id']} id is not derived from the stored bytes")
            if reparse:
                entry["mime_part_sha256"] = reparsed.get(d["part_index"])
                entry["mime_part_match"] = entry["mime_part_sha256"] == got
                if not entry["mime_part_match"]:
                    mismatches.append(f"document {d['document_id']} differs from MIME part {d['part_index']}")
            docs.append(entry)
        if reparse and set(reparsed) != {d["part_index"] for d in docs}:
            mismatches.append("attachments in the stored message and document rows differ")
        out["documents"] = docs
        out["counts"] = source_counts(fresh, source_id)
        for table in ("sources", "emails"):
            if out["counts"][table] != 1:
                mismatches.append(f"expected exactly 1 row in {table}, found {out['counts'][table]}")
        if out["counts"]["email_messages"] < 1:
            mismatches.append("no email_messages rows")
        if out["counts"]["email_messages"] != out["counts"]["units_email"]:
            mismatches.append("email_messages and email units differ in number")
        out["mismatches"] = mismatches
        out["ok"] = not mismatches
        return out
    finally:
        if separate:
            fresh.close()


def _safe_name(name: str | None, fallback: str) -> str:
    base = os.path.basename((name or "").replace("\\", "/")).strip()
    base = re.sub(r"[^\w.\- ()]+", "_", base).strip(". ")
    return base or fallback


def export_original(conn: sqlite3.Connection, source_id: str, out_dir: Path | str) -> dict[str, Any]:
    """Write the stored message and attachments back to disk and hash the files that were written."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    row = conn.execute("SELECT sha256, raw FROM sources WHERE source_id = ?", (source_id,)).fetchone()
    if row is None:
        raise KeyError(f"source {source_id} not found")
    files = []

    def write(path: Path, data: bytes, recorded: str, kind: str) -> None:
        path.write_bytes(data)
        on_disk = ids.sha256_hex(path.read_bytes())
        files.append({
            "kind": kind, "path": str(path), "size": len(data), "recorded_sha256": recorded,
            "file_sha256": on_disk, "match": on_disk == recorded,
        })  # fmt: skip

    write(out / f"{source_id}.eml", bytes(row["raw"]), row["sha256"], "email")
    for d in conn.execute(
        "SELECT part_index, filename, sha256, bytes FROM documents WHERE source_id = ? ORDER BY part_index",
        (source_id,),
    ):
        name = f"{source_id}_part{d['part_index']:02d}_{_safe_name(d['filename'], 'attachment.bin')}"
        write(out / name, bytes(d["bytes"]), d["sha256"], "attachment")
    return {"source_id": source_id, "out_dir": str(out), "files": files, "ok": all(f["match"] for f in files)}
