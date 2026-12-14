"""The email conversation as standing context for every answer, and the governing instructions
(scope / period / comparative basis) that later messages set or withdraw."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime
from email.utils import parseaddr
from typing import Any

from ..llm import LLM, LLMError
from .calc import squash

_MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
_DATE_IN_TEXT = re.compile(r"\b(\d{1,2})\s+([A-Za-z]{3,9})\.?,?\s+(\d{4})\b")


@dataclass
class Message:
    message_pk: str
    seq: int
    total: int
    is_latest: bool
    sender: str
    recipients: str
    sent_raw: str
    sent_utc: str
    subject: str
    body: str
    unit_id: str | None = None
    chunk_id: str | None = None
    uncertain: bool = False

    @property
    def sender_name(self) -> str:
        name, addr = parseaddr(self.sender or "")
        return name or addr or (self.sender or "unknown sender")

    @property
    def display_date(self) -> str:
        """The date as the sender wrote it (their local date), e.g. '3 Dec 2026'; UTC date as fallback."""
        m = _DATE_IN_TEXT.search(self.sent_raw or "")
        if m and m.group(2)[:3].lower() in _MONTHS:
            return f"{int(m.group(1))} {m.group(2)[:3].title()} {m.group(3)}"
        try:
            d = datetime.fromisoformat(self.sent_utc)
            return f"{d.day} {d.strftime('%b')} {d.year} (UTC)"
        except (TypeError, ValueError):
            return self.sent_raw or "date unknown"

    @property
    def ref(self) -> str:
        return f"E{self.seq}"


@dataclass
class Directives:
    """Standing instructions in force after applying 'later overrides earlier'."""

    governing: list[dict[str, Any]] = field(default_factory=list)  # topic, instruction, message_seq, quote
    superseded: list[dict[str, Any]] = field(default_factory=list)  # instruction, message_seq, quote, superseded_by_seq
    column_preferences: list[dict[str, Any]] = field(default_factory=list)  # prefer_terms, avoid_terms, message_seq
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"governing": self.governing, "superseded": self.superseded,
                "column_preferences": self.column_preferences, "note": self.note}  # fmt: skip


def load_messages(conn: sqlite3.Connection, source_id: str) -> list[Message]:
    rows = conn.execute(
        "SELECT m.* FROM email_messages m JOIN emails e ON e.email_id = m.email_id WHERE e.source_id = ? ORDER BY m.seq",
        (source_id,),
    ).fetchall()
    out: list[Message] = []
    for r in rows:
        unit = conn.execute(
            "SELECT u.unit_id, u.uncertain, cu.chunk_id FROM units u LEFT JOIN chunk_units cu"
            " ON cu.unit_id = u.unit_id AND cu.role = 'primary' WHERE u.message_pk = ? ORDER BY u.seq LIMIT 1",
            (r["message_pk"],),
        ).fetchone()
        out.append(Message(
            message_pk=r["message_pk"], seq=r["seq"], total=len(rows), is_latest=bool(r["is_latest"]),
            sender=r["sender"] or "", recipients=r["recipients"] or "", sent_raw=r["sent_raw"] or "",
            sent_utc=r["sent_utc"] or "", subject=r["subject"] or "", body=r["body"] or "",
            unit_id=unit["unit_id"] if unit else None, chunk_id=unit["chunk_id"] if unit else None,
            uncertain=bool(unit["uncertain"]) if unit else False,
        ))  # fmt: skip
    return out


def render_conversation(messages: list[Message]) -> str:
    """The whole conversation, oldest first, each message addressable as E<seq>."""
    if not messages:
        return "(no email conversation is stored for this source)"
    parts = [
        (f"The conversation has {len(messages)} message(s), shown oldest first. RULE: where messages conflict, the "
        "LATER message overrides the earlier one; an instruction that a later message withdraws or replaces is no "
        "longer in force.")
    ]
    for m in messages:
        standing = "LATEST message" if m.is_latest else "earlier message"
        parts.append(
            f"[{m.ref}] message {m.seq} of {m.total} ({standing})\nFrom: {m.sender}\nTo: {m.recipients}\n"
            f"Sent: {m.display_date} (as written: {m.sent_raw}; UTC {m.sent_utc})\nSubject: {m.subject}\n---\n{m.body.strip()}"
        )
    return "\n\n".join(parts)


DIRECTIVES_SYSTEM = (
    "You read an email conversation and extract the standing instructions that govern how an attached "
    "document must be read (which entity / scope / basis, which period, which comparative figures, units, "
    "citation requirements). Later messages override earlier ones. Report only what the messages say; every "
    "quote must be copied verbatim from the message you attribute it to. Do not answer any question."
)

DIRECTIVES_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["governing", "superseded", "column_preferences"],
    "properties": {
        "governing": {
            "type": "array",
            "description": "Instructions still in force after applying later-overrides-earlier.",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["topic", "instruction", "message_seq", "quote"],
                "properties": {
                    "topic": {"type": "string", "description": "e.g. scope, period, comparatives, citations, deadline"},
                    "instruction": {"type": "string"},
                    "message_seq": {"type": "integer"},
                    "quote": {"type": "string", "description": "verbatim sentence from that message"},
                },
            },
        },
        "superseded": {
            "type": "array",
            "description": "Earlier instructions that a later message withdrew or replaced.",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["instruction", "message_seq", "quote", "superseded_by_seq"],
                "properties": {
                    "instruction": {"type": "string"},
                    "message_seq": {"type": "integer"},
                    "quote": {"type": "string"},
                    "superseded_by_seq": {"type": "integer"},
                },
            },
        },
        "column_preferences": {
            "type": "array",
            "description": (
                "When the governing instructions choose between alternative table columns / entities / bases, "
                "the shortest distinguishing header keywords for the alternative to USE and the one to AVOID."
            ),
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["prefer_terms", "avoid_terms", "message_seq"],
                "properties": {
                    "prefer_terms": {"type": "array", "items": {"type": "string"}},
                    "avoid_terms": {"type": "array", "items": {"type": "string"}},
                    "message_seq": {"type": "integer"},
                },
            },
        },
    },
}


def extract_directives(llm: LLM | None, messages: list[Message]) -> Directives:
    """One cached LLM call per conversation. Entries whose quote is not verbatim in the attributed
    message are dropped, so the deterministic scope check never rests on an invented instruction."""
    if not messages:
        return Directives(note="no email conversation stored")
    if llm is None:
        return Directives(note="LLM unavailable; governing instructions not extracted")
    try:
        res = llm.complete(
            system=DIRECTIVES_SYSTEM,
            prompt="EMAIL CONVERSATION\n" + render_conversation(messages)
            + "\n\nExtract the governing instructions, the superseded ones and any column preferences.",
            json_schema=DIRECTIVES_SCHEMA,
            max_tokens=3000,
        )
    except LLMError as exc:
        return Directives(note=f"governing instructions not extracted: {exc}")
    by_seq = {m.seq: m for m in messages}
    data = res.data or {}

    def quoted(entry: dict[str, Any]) -> bool:
        m = by_seq.get(entry.get("message_seq"))
        q = squash(entry.get("quote"))
        return bool(m and q and q in squash(m.body))

    out = Directives()
    dropped = 0
    for key, target in (("governing", out.governing), ("superseded", out.superseded)):
        for entry in data.get(key) or []:
            if quoted(entry):
                target.append(entry)
            else:
                dropped += 1
    for pref in data.get("column_preferences") or []:
        prefer = [t.strip() for t in pref.get("prefer_terms") or [] if t.strip()]
        avoid = [t.strip() for t in pref.get("avoid_terms") or [] if t.strip()]
        if prefer and avoid and pref.get("message_seq") in by_seq:
            out.column_preferences.append({"prefer_terms": prefer, "avoid_terms": avoid, "message_seq": pref["message_seq"]})
    if dropped:
        out.note = f"{dropped} extracted instruction(s) dropped: quote not found verbatim in the message"
    return out


def render_directives(d: Directives) -> str:
    if not d.governing and not d.superseded:
        return ""
    lines = ["GOVERNING INSTRUCTIONS (derived from the conversation; the messages above are authoritative)"]
    for g in d.governing:
        lines.append(f"- in force [{g['topic']}] (E{g['message_seq']}): {g['instruction']}")
    for s in d.superseded:
        lines.append(f"- WITHDRAWN (E{s['message_seq']}, superseded by E{s['superseded_by_seq']}): {s['instruction']}")
    return "\n".join(lines)
