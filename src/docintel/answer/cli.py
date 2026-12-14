"""`docintel answer ...` - find the questions, answer them, show and export stored answers. Every
command is a fresh process working on the on-disk database."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from .. import db
from ..config import get_settings
from . import report
from .engine import answer_all, answer_question
from .questions import extract_questions

app = typer.Typer(no_args_is_help=True, add_completion=False, help="Source-grounded answers with verification.")
_probe = Console()
console = _probe if _probe.is_terminal else Console(width=200)


def _conn():
    conn = db.connect()
    console.print(f"database: {get_settings().db_path}", markup=False)
    return conn


def _line(a: dict) -> str:
    u = a.get("usage") or {}
    n = {s: sum(1 for c in a.get("claims") or [] if c["verification"]["status"] == s) for s in ("verified", "unverified", "failed")}
    return (f"{(a.get('label') or '-'):<4} {a['status']:<20} claims {len(a.get('claims') or [])} (verified {n['verified']}, unverified "
            f"{n['unverified']}, failed {n['failed']})  {a['duration_ms'] / 1000:.1f}s  calls {u.get('calls', 0)}+{u.get('cache_hits', 0)} cached"
            f"  ${u.get('cost_usd', 0)}  {a.get('answer_id')}")  # fmt: skip


@app.command("questions")
def questions_cmd(
    source_id: str,
    no_llm: Annotated[bool, typer.Option("--no-llm", help="Use only the deterministic regex extraction.")] = False,
) -> None:
    """Find the questions asked in the email conversation and store them."""
    conn = _conn()
    found = extract_questions(conn, source_id, use_llm=not no_llm)
    for q in found:
        console.print(f"{q.get('label') or '-':<4} [{q['method']}] {q['text']}", markup=False)
    console.print(f"{len(found)} question(s) stored for {source_id}", markup=False)
    raise typer.Exit(0 if found else 1)


@app.command("ask")
def ask_cmd(source_id: str, question: str,
            full: Annotated[bool, typer.Option("--full", help="Print claims, checks and evidence too.")] = False) -> None:  # fmt: skip
    """Answer one question (same code path as the email questions) and store the answer."""
    conn = _conn()
    a = answer_question(conn, source_id, question)
    stored = report.load_answer(conn, a["answer_id"])
    console.print(_line(stored), markup=False)
    console.print(report.answer_markdown(stored) if full else stored["answer_text"], markup=False)
    raise typer.Exit(1 if stored["status"] == "failed" else 0)


@app.command("all")
def all_cmd(source_id: str,
            concurrency: Annotated[int | None, typer.Option("--concurrency", help="Answers computed at once.")] = None) -> None:  # fmt: skip
    """Answer every question found in the email (finds them first if needed)."""
    conn = _conn()
    t0 = time.monotonic()
    results = answer_all(conn, source_id, concurrency=concurrency)
    stored = [report.load_answer(conn, r["answer_id"]) for r in results]
    for a in stored:
        console.print(_line(a), markup=False)
    tot = report.usage_totals(stored)
    console.print(f"{len(stored)} answer(s) in {time.monotonic() - t0:.1f}s wall; LLM calls {tot['calls']} (+{tot['cache_hits']} cached), "
                  f"tokens in/out {tot['input_tokens']}/{tot['output_tokens']}, cost ${tot['cost_usd']} "
                  f"(cold-cache equivalent: in/out {tot['input_tokens_incl_cached']}/{tot['output_tokens_incl_cached']}, "
                  f"${tot['cost_usd_incl_cached']})", markup=False)  # fmt: skip
    raise typer.Exit(1 if not stored or any(a["status"] == "failed" for a in stored) else 0)


@app.command("show")
def show_cmd(target: Annotated[str, typer.Argument(help="An answer id, or a source id for its latest answers.")],
             evidence: Annotated[bool, typer.Option("--evidence/--no-evidence")] = True) -> None:  # fmt: skip
    """Readable report: answer, claims, checks and the evidence given to the model."""
    conn = _conn()
    answers = [a for a in [report.load_answer(conn, target)] if a] or report.latest_answers(conn, target)
    if not answers:
        console.print(f"no stored answer for {target}", markup=False)
        raise typer.Exit(1)
    for a in answers:
        console.print(report.answer_markdown(a, evidence=evidence), markup=False)


@app.command("export")
def export_cmd(source_id: str, out: Annotated[Path, typer.Option("--out", help="answers.md or answers.json")]) -> None:
    """Write the latest answer per question to Markdown or JSON."""
    conn = _conn()
    answers = report.latest_answers(conn, source_id)
    if out.suffix.lower() == ".json":
        out.write_text(json.dumps({"source_id": source_id, "usage_totals": report.usage_totals(answers), "answers": answers},
                                  indent=1, ensure_ascii=False) + "\n", encoding="utf-8")  # fmt: skip
    else:
        out.write_text(report.export_markdown(conn, source_id) + "\n", encoding="utf-8")
    console.print(f"wrote {len(answers)} answer(s) to {out}", markup=False)
