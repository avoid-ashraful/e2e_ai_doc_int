"""Find the questions asked in the email conversation and store them in `questions`."""

from __future__ import annotations

import re
import sqlite3
from typing import Any

from .. import db, ids
from ..llm import LLM, LLMError, get_llm
from .calc import squash
from .context import Message, load_messages, render_conversation

_LABELLED = re.compile(r"^[ \t>]*(?P<label>Q\s?\d{1,3}|\d{1,3}|[a-z])\s?[.):]\s+(?P<text>\S.*)$", re.IGNORECASE)
_SENTENCE_Q = re.compile(r"[^.?!\n]*\?")

QUESTIONS_SYSTEM = (
    "You list the explicit questions and requests that an email conversation asks the recipient to answer. "
    "Copy each question's text verbatim from the message (without its label). Do not answer anything. "
    "Do not invent, merge, split or rephrase questions."
)

QUESTIONS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["questions"],
    "properties": {
        "questions": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["label", "text", "message_seq", "withdrawn"],
                "properties": {
                    "label": {"type": "string", "description": "label as printed, e.g. Q3; empty if none"},
                    "text": {"type": "string", "description": "full verbatim text of the question, without the label"},
                    "message_seq": {"type": "integer"},
                    "withdrawn": {"type": "boolean", "description": "true if a later message withdrew or already answered it"},
                },
            },
        }
    },
}


def _norm_label(raw: str) -> str:
    s = re.sub(r"\s+", "", raw).upper()
    return s if not s.isdigit() else f"Q{s}"


def regex_questions(messages: list[Message]) -> list[dict[str, Any]]:
    """Deterministic fallback. Labelled items ("Q1.", "1)", "2:") of the latest message that has
    any; an item runs until the next label or a blank line. If a message has no labelled item that
    reads as a question list, its sentences ending in '?' are used. Earlier messages are only
    consulted when the later ones contain no question at all."""
    for m in sorted(messages, key=lambda x: -x.seq):
        items: list[dict[str, Any]] = []
        current: dict[str, Any] | None = None
        for line in m.body.splitlines():
            hit = _LABELLED.match(line)
            if hit:
                current = {"label": _norm_label(hit.group("label")), "text": hit.group("text").strip(), "message_seq": m.seq}
                items.append(current)
            elif current is not None and line.strip():
                current["text"] += " " + line.strip()
            else:
                current = None
        labelled = [i for i in items if len(i["text"]) >= 8]
        if len(labelled) >= 2 or (len(labelled) == 1 and labelled[0]["text"].rstrip().endswith("?")):
            return _dedupe(labelled, m)
        plain = [
            {"label": "", "text": " ".join(s.split()), "message_seq": m.seq}
            for s in _SENTENCE_Q.findall(m.body)
            if len(s.split()) >= 3
        ]
        if plain:
            return _dedupe(plain, m)
    return []


def _dedupe(items: list[dict[str, Any]], m: Message) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for i in items:
        key = squash(i["text"])
        if key and key not in seen:
            seen.add(key)
            out.append({"label": i["label"] or None, "text": i["text"], "message_seq": m.seq,
                        "message_pk": m.message_pk, "method": "regex"})  # fmt: skip
    return out


def llm_questions(llm: LLM, messages: list[Message]) -> list[dict[str, Any]] | None:
    """LLM listing, accepted only if every returned question is verbatim in its message."""
    try:
        res = llm.complete(
            system=QUESTIONS_SYSTEM,
            prompt="EMAIL CONVERSATION\n" + render_conversation(messages)
            + "\n\nList every explicit question or request for the recipient to answer, with its printed label. "
            "Mark as withdrawn any question that a later message withdrew or already answered. "
            "When the conversation contains specific questions, a general request that only introduces or "
            "commissions them (for example 'please prepare the review' or 'could your team look at this') is "
            "an instruction for how to answer, not a question: do not list it.",
            json_schema=QUESTIONS_SCHEMA,
            max_tokens=4000,
        )
    except LLMError:
        return None
    by_seq = {m.seq: m for m in messages}
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for q in (res.data or {}).get("questions") or []:
        m = by_seq.get(q.get("message_seq"))
        text = " ".join(str(q.get("text") or "").split())
        text = re.sub(r"^(Q\s?\d{1,3}|\d{1,3})\s?[.):]\s+", "", text)
        if m is None or not text or squash(text) not in squash(m.body):
            return None  # not verbatim: do not trust this listing
        if q.get("withdrawn") or squash(text) in seen:
            continue
        seen.add(squash(text))
        label = _norm_label(q["label"]) if str(q.get("label") or "").strip() else None
        out.append({"label": label, "text": text, "message_seq": m.seq, "message_pk": m.message_pk, "method": "llm"})
    return out


def extract_questions(conn: sqlite3.Connection, source_id: str, *, llm: LLM | None = None,
                      use_llm: bool = True) -> list[dict[str, Any]]:  # fmt: skip
    """Questions asked in the conversation, upserted into `questions` (origin 'email').
    LLM listing when available and verifiably verbatim, otherwise the regex fallback."""
    messages = load_messages(conn, source_id)
    found: list[dict[str, Any]] | None = None
    if use_llm:
        llm = llm or get_llm()
        if llm is not None and messages:
            found = llm_questions(llm, messages)
    if not found:
        found = regex_questions(messages)
    now = db.utcnow()
    with db.transaction(conn):
        for q in found:
            q["question_id"] = ids.question_id(source_id, q["text"])
            q["source_id"] = source_id
            exists = conn.execute("SELECT created_at FROM questions WHERE question_id = ?", (q["question_id"],)).fetchone()
            db.upsert(conn, "questions", {
                "question_id": q["question_id"], "source_id": source_id, "label": q["label"], "text": q["text"],
                "origin": "email", "message_pk": q["message_pk"], "created_at": exists["created_at"] if exists else now,
            }, "question_id")  # fmt: skip
    stored = {r["question_id"] for r in conn.execute("SELECT question_id FROM questions WHERE source_id = ?", (source_id,))}
    return [q for q in found if q["question_id"] in stored]


def ensure_question(conn: sqlite3.Connection, source_id: str, text: str) -> str:
    """question_id for an ad-hoc question; reuses an email question with the same text."""
    qid = ids.question_id(source_id, text)
    with db.transaction(conn):
        if not conn.execute("SELECT 1 FROM questions WHERE question_id = ?", (qid,)).fetchone():
            db.upsert(conn, "questions", {
                "question_id": qid, "source_id": source_id, "label": None, "text": text, "origin": "user",
                "message_pk": None, "created_at": db.utcnow(),
            }, "question_id")  # fmt: skip
    return qid
