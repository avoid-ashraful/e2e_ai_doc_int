"""Readable reports and exports of stored answers (read from the database, nothing recomputed)."""

from __future__ import annotations

import sqlite3
from typing import Any

from .. import db


def load_answer(conn: sqlite3.Connection, answer_id: str) -> dict[str, Any] | None:
    row = conn.execute(
        "SELECT a.*, q.label FROM answers a LEFT JOIN questions q ON q.question_id = a.question_id WHERE a.answer_id = ?",
        (answer_id,),
    ).fetchone()
    return _shape(row) if row else None


def latest_answers(conn: sqlite3.Connection, source_id: str) -> list[dict[str, Any]]:
    """The most recent answer per question, email questions first in label order."""
    rows = conn.execute(
        "SELECT a.*, q.label, q.origin FROM answers a LEFT JOIN questions q ON q.question_id = a.question_id"
        " WHERE a.source_id = ? ORDER BY a.created_at DESC, a.answer_id DESC",
        (source_id,),
    ).fetchall()
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for r in rows:
        key = r["question_id"] or " ".join((r["question_text"] or "").split()).lower()
        if key not in seen:
            seen.add(key)
            out.append(_shape(r))

    def order(a: dict[str, Any]) -> tuple[int, int, str]:
        digits = "".join(ch for ch in (a.get("label") or "") if ch.isdigit())
        return (0 if a.get("label") else 1, int(digits) if digits else 0, a["created_at"])

    return sorted(out, key=order)


def _shape(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    return {
        "answer_id": d["answer_id"], "source_id": d["source_id"], "question_id": d["question_id"], "label": d.get("label"),
        "question_text": d["question_text"], "status": d["status"], "answer_text": d["answer_text"],
        "claims": db.unj(d["claims_json"], []) or [], "evidence": db.unj(d["evidence_json"], []) or [],
        "verification": db.unj(d["verification_json"], {}) or {}, "provider": d["provider"], "model": d["model"],
        "usage": db.unj(d["usage_json"], {}) or {}, "duration_ms": d["duration_ms"], "created_at": d["created_at"],
    }  # fmt: skip


def _mark(ok: bool | None) -> str:
    return "ok  " if ok else ("FAIL" if ok is False else "n/a ")


def _cite_line(c: dict[str, Any]) -> str:
    if c.get("source") == "email":
        return f"email message {c.get('message_seq')} ({c.get('message_date')}, {c.get('sender')}): \"{c.get('quote') or ''}\""
    if not c.get("resolved", True):
        return f"UNRESOLVED {c.get('ref')}: {c.get('error')}"
    if c.get("cell_id"):
        return (f"PDF physical page {c.get('page_no')} | cell {c['cell_id']} | row \"{c.get('row_label')}\" | col \"{c.get('col_label')}\""
                f" | printed {c.get('quote')!r} | bbox {c.get('bbox')}")  # fmt: skip
    return f"PDF physical page {c.get('page_no')} | unit {c.get('unit_id')} | \"{c.get('quote') or ''}\" | bbox {c.get('bbox')}"


def answer_markdown(a: dict[str, Any], *, evidence: bool = True, checks: bool = True) -> str:
    title = f"{a['label']}. " if a.get("label") else ""
    u = a.get("usage") or {}
    lines = [
        f"## {title}{a['question_text']}", "",
        (f"**Status:** {a['status']}  |  verification: {a['verification'].get('status')}  |  answer `{a['answer_id']}`  |  "
        f"{a.get('provider')}/{a.get('model')}  |  {a.get('duration_ms')} ms  |  LLM calls {u.get('calls', 0)}"
        f" (+{u.get('cache_hits', 0)} cached), tokens in/out {u.get('input_tokens', 0)}/{u.get('output_tokens', 0)},"
        f" cost ${u.get('cost_usd', 0)}"), "",
        a.get("answer_text") or "(no answer text)", "",
    ]  # fmt: skip
    if a["claims"]:
        lines += ["### Claims", "", "| # | kind | verification | value | unit | period | scope |", "|---|---|---|---|---|---|---|"]
        for c in a["claims"]:
            lines.append(f"| {c['claim_id']} | {c['kind']} | {c['verification']['status']} | {c.get('value') or ''} | {c.get('unit') or ''}"
                         f" | {c.get('period') or ''} | {c.get('scope') or ''} |")  # fmt: skip
        lines.append("")
        for c in a["claims"]:
            lines.append(f"**{c['claim_id']}** ({c['kind']}, {c['verification']['status']}): {c['text']}")
            calc = c.get("calculation")
            if calc:
                ops = ", ".join(f"{o.get('name')} = {o.get('value')} ({o.get('label')}; {o.get('cell_id') or o.get('unit_id')})"
                                for o in calc.get("operands") or [])  # fmt: skip
                lines.append(f"- calculation: `{calc.get('formula')}` = {calc.get('result')} "
                             f"(Decimal, {calc.get('rounding')}, {calc.get('decimals')} dp); operands: {ops}")  # fmt: skip
            for x in c["citations"]:
                lines.append(f"- cites: {_cite_line(x)}")
            if checks:
                for k in c["verification"]["checks"]:
                    lines.append(f"- [{_mark(k['ok'])}] {k['name']}: {k['detail']}")
            lines.append("")
    if checks:
        lines += ["### Answer-level checks", ""]
        lines += [f"- [{_mark(k['ok'])}] {k['name']}: {k['detail']}" for k in a["verification"].get("checks") or []]
        lines.append("")
    if evidence:
        lines += ["### Evidence given to the model", ""]
        for e in a["evidence"]:
            pages = "email" if not e.get("page_start") else (
                f"p.{e['page_start']}" if e["page_start"] == e.get("page_end") else f"p.{e['page_start']}-{e.get('page_end')}")
            first = " ".join((e.get("text") or "").split())[:110]
            lines.append(f"- #{e.get('rank')} {e.get('kind')} {pages} `{e.get('chunk_id')}` ({e.get('origin')}): {first}")
        lines.append("")
    return "\n".join(lines)


def export_markdown(conn: sqlite3.Connection, source_id: str) -> str:
    answers = latest_answers(conn, source_id)
    head = [f"# Answers for {source_id}", "", f"{len(answers)} question(s); the latest stored answer for each.", ""]
    return "\n".join(head + [answer_markdown(a, evidence=False, checks=False) for a in answers])


def usage_totals(answers: list[dict[str, Any]]) -> dict[str, Any]:
    keys = ("calls", "cache_hits", "input_tokens", "output_tokens", "cost_usd", "input_tokens_incl_cached",
            "output_tokens_incl_cached", "cost_usd_incl_cached")  # fmt: skip
    tot: dict[str, Any] = {k: 0 for k in keys}
    for a in answers:
        for k in keys:
            tot[k] += (a.get("usage") or {}).get(k, 0) or 0
    tot["cost_usd"], tot["cost_usd_incl_cached"] = round(tot["cost_usd"], 4), round(tot["cost_usd_incl_cached"], 4)
    tot["compute_ms_sum"] = sum(a.get("duration_ms") or 0 for a in answers)
    return tot
