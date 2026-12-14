"""Source-grounded answering (R07): plan -> retrieve -> answer -> enrich -> verify -> repair ->
visual readback -> store.

The model plans the retrieval, then writes claims that cite evidence by reference. This module
runs the retrieval from the persisted index, fills every citation from the database, computes
every calculation with Decimal, verifies every claim deterministically, gives the model at most
one chance to repair failed claims, reads the cited regions back from the page images, and
stores the result with the evidence that was actually shown and the usage.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from .. import db, ids, receipts
from ..llm import LLM, LLMError, LLMResult, get_llm
from . import prompts, readback
from .context import (
    Directives,
    extract_directives,
    load_messages,
    render_conversation,
    render_directives,
)
from .evidence import Item, Plan, Registry, document_summary, email_items, gather
from .questions import ensure_question, extract_questions
from .verify import (
    _backing_numbers,
    build_claims,
    check,
    check_numbers,
    claim_status,
    failures_for_repair,
    unbacked_numbers,
    verify_claims,
)

_CITE_TAG = re.compile(r"\[(?:PDF|Email)[^\]]*\]")


def _env_flag(name: str, default: bool) -> bool:
    return os.environ.get(name, "1" if default else "0").strip().lower() not in ("0", "false", "no", "off")


class _Calls:
    """Records every model call of one answer (step, tokens, cost, cache hit)."""

    def __init__(self, llm: LLM) -> None:
        self.llm = llm
        self.steps: list[dict[str, Any]] = []
        self.model = ""

    def complete(self, step: str, **kwargs: Any) -> LLMResult:
        res = self.llm.complete(**kwargs)
        self.model = res.model
        self.steps.append({
            "step": step, "cached": res.cached, "model": res.model, "duration_ms": res.duration_ms,
            "input_tokens": int(res.usage.get("input_tokens_total", 0) or 0),
            "output_tokens": int(res.usage.get("output_tokens", 0) or 0),
            "cost_usd": round(float(res.usage.get("cost_usd", 0.0) or 0.0), 5),
        })  # fmt: skip
        return res

    def usage(self) -> dict[str, Any]:
        live = [s for s in self.steps if not s["cached"]]
        return {
            "calls": len(live), "cache_hits": len(self.steps) - len(live),
            "input_tokens": sum(s["input_tokens"] for s in live), "output_tokens": sum(s["output_tokens"] for s in live),
            "cost_usd": round(sum(s["cost_usd"] for s in live), 4),
            "llm_ms": sum(s["duration_ms"] for s in live),
            # what the same answer costs with a cold cache (cached steps keep their original figures)
            "input_tokens_incl_cached": sum(s["input_tokens"] for s in self.steps),
            "output_tokens_incl_cached": sum(s["output_tokens"] for s in self.steps),
            "cost_usd_incl_cached": round(sum(s["cost_usd"] for s in self.steps), 4),
            "steps": self.steps,
        }  # fmt: skip


# --------------------------------------------------------------------------- wording


ABSTAIN_LEAD = "Not supported: this question cannot be answered from the email conversation and the attachment."


def citation_tag(c: dict[str, Any]) -> str:
    """Inline citation built from database fields only."""
    if c.get("source") == "email":
        return f"Email {c.get('message_date')}, {c.get('sender')}"
    page = f"PDF p.{c.get('page_no')}"
    if c.get("printed_label"):
        page += f" (printed {c['printed_label']})"
    if c.get("cell_id"):
        parts = [page, " ".join(str(c.get("table_title") or "table").split()).replace("[", "(").replace("]", ")")]
        if c.get("row_label"):
            parts.append(f'row "{" ".join(c["row_label"].split())}"'.replace("[", "(").replace("]", ")"))
        if c.get("col_label"):
            parts.append(f'col "{" ".join(c["col_label"].split())}"'.replace("[", "(").replace("]", ")"))
        return ", ".join(parts)
    kind = {"chart_text": "figure text", "caption": "caption", "footnote": "footnote", "heading": "heading",
            "figure": "figure", "list_item": "list item", "page_footer": "page footer",
            "page_header": "page header"}.get(c.get("unit_kind") or "", "text")  # fmt: skip
    where = kind
    quote = " ".join((c.get("quote") or "").split()).replace("[", "(").replace("]", ")")
    if quote:  # the cited words locate the region on the page
        where += f' "{quote if len(quote) <= 70 else quote[:67].rstrip() + "..."}"'
    if c.get("section") and kind != "heading":
        where += f' under "{" ".join(c["section"].split())[:80]}"'.replace("[", "(").replace("]", ")")
    return f"{page}, {where}"


def claim_sentence(claim: dict[str, Any]) -> str:
    tags = list(dict.fromkeys(citation_tag(c) for c in claim["citations"] if c.get("resolved")))
    text = claim["text"].rstrip()
    return f"{text} [{'; '.join(tags)}]" if tags else text


def compose_answer(claims: list[dict[str, Any]], status: str, reason: str = "") -> str:
    verified = [c for c in claims if c["verification"]["status"] == "verified"]
    unverified = [c for c in claims if c["verification"]["status"] == "unverified"]
    failed = [c for c in claims if c["verification"]["status"] == "failed"]
    parts: list[str] = []
    if verified:
        parts.append(" ".join(claim_sentence(c) for c in verified))
    if unverified:
        parts.append("Not verified - extraction flagged the cited source reading as uncertain, so treat as unconfirmed: "
                     + " ".join(claim_sentence(c) for c in unverified))  # fmt: skip
    if failed:
        parts.append("One or more further statements failed verification against the stored source and are withheld "
                     "(they are listed with their failed checks under the claims).")  # fmt: skip
    if status == "abstained":
        parts.insert(0, ABSTAIN_LEAD + (f" {reason}" if reason else ""))
    return "\n\n".join(parts)


def overall_status(claims: list[dict[str, Any]]) -> str:
    material = [c for c in claims if c["kind"] != "abstention"]
    if not material:
        return "abstained"
    states = [c["verification"]["status"] for c in material]
    if all(s == "verified" for s in states):
        return "answered"
    if any(s in ("verified", "unverified") for s in states):
        return "partially_supported"
    return "abstained"  # nothing material survived verification


# --------------------------------------------------------------------------- compute


def _plan(calls: _Calls, conversation: str, directives: str, documents: str, question: str) -> Plan:
    res = calls.complete(
        "plan", system=prompts.PLAN_SYSTEM,
        prompt=f"EMAIL CONVERSATION\n{conversation}\n\n{directives}\n\nATTACHMENTS\n{documents}\n\nQUESTION\n{question}\n\nReturn the retrieval plan.",
        json_schema=prompts.PLAN_SCHEMA, max_tokens=2000,
    )  # fmt: skip
    d = res.data or {}
    return Plan(
        queries=[str(q).strip() for q in d.get("queries") or [] if str(q).strip()][:6],
        lookups=[{k: str(v or "") for k, v in lk.items()} for lk in d.get("lookups") or []][:10],
        pages=[int(p) for p in d.get("pages") or [] if isinstance(p, int) and p != 0][:4],
    )


def _evidence_text(items: list[Item]) -> str:
    """Evidence in document reading order (page, then position), so that parts of one page stay together."""
    ordered = sorted(items, key=lambda i: (i.page_start or 0, i.seq, i.rank))
    return "\n\n".join(i.rendered for i in ordered if i.rendered)


def figure_page_images(conn: sqlite3.Connection, items: list[Item]) -> tuple[list[int], list[bytes]]:
    """Whole-page images for the best-ranked pages whose evidence includes a figure (default 2 pages,
    DOCINTEL_ANSWER_PAGE_IMAGES; 0 disables). Text extracted from a chart or infographic loses the
    layout that ties a value to its label; the image restores it. Claims must still cite the
    extracted units, so everything stays verifiable against the stored text."""
    limit = int(os.environ.get("DOCINTEL_ANSWER_PAGE_IMAGES", "2") or 0)
    if limit <= 0:
        return [], []
    best: dict[int, int] = {}
    for it in items:
        if it.page_start and it.page_start == it.page_end:
            best[it.page_start] = min(best.get(it.page_start, 10**6), it.rank)
    figure_pages = {it.page_start for it in items if it.kind == "figure" and it.rendered.count("\n") >= 1}
    pages: list[int] = []
    images: list[bytes] = []
    for page in sorted(figure_pages & set(best), key=lambda p: best[p]):
        chunk = next(it.chunk_id for it in items if it.page_start == page and it.kind == "figure")
        doc = conn.execute("SELECT document_id FROM chunks WHERE chunk_id = ?", (chunk,)).fetchone()
        row = conn.execute("SELECT page_id FROM pages WHERE document_id = ? AND page_no = ?", (doc["document_id"], page)).fetchone() if doc else None
        img = readback.render_page(conn, row["page_id"]) if row else None
        if img:
            pages.append(page)
            images.append(img)
        if len(pages) >= limit:
            break
    return pages, images


def _failed(question: str, reason: str, t0: float, **extra: Any) -> dict[str, Any]:
    return {
        "question_text": question, "status": "failed", "answer_text": f"No answer was produced: {reason}",
        "claims": [], "evidence": extra.get("evidence", []),
        "verification": {"status": "failed", "summary": reason, "checks": [check("answer_produced", False, reason)]},
        "provider": extra.get("provider"), "model": extra.get("model"), "usage": extra.get("usage", {}),
        "duration_ms": int((time.monotonic() - t0) * 1000),
    }  # fmt: skip


def compute_answer(conn: sqlite3.Connection, source_id: str, question_text: str, *, llm: LLM | None = None) -> dict[str, Any]:
    """Everything except storing. Never raises for model problems: returns status 'failed' with the reason."""
    t0 = time.monotonic()
    question = " ".join(question_text.split())
    if conn.execute("SELECT 1 FROM sources WHERE source_id = ?", (source_id,)).fetchone() is None:
        return _failed(question, f"source {source_id} is not stored", t0)
    llm = llm or get_llm()
    if llm is None:
        return _failed(question, "LLM unavailable (no provider configured); answers are never fabricated without one", t0)
    calls = _Calls(llm)
    items: list[Item] = []
    pages_shown: list[int] = []
    try:
        messages = load_messages(conn, source_id)
        directives: Directives = extract_directives(_StepLLM(calls, "email_instructions"), messages)
        conversation, documents = render_conversation(messages), document_summary(conn, source_id)
        directive_text = render_directives(directives)
        reg = Registry()
        for m in messages:
            if m.chunk_id:
                reg.chunk_ids.add(m.chunk_id)
        plan = _plan(calls, conversation, directive_text, documents, question)
        has_document = conn.execute("SELECT 1 FROM chunks WHERE source_id = ? AND kind <> 'email_message' LIMIT 1", (source_id,)).fetchone()
        if has_document and (plan.queries or plan.lookups or plan.pages):
            items = gather(conn, source_id, question, plan, reg)

        def ask(step: str, suffix: str = "") -> dict[str, Any]:
            nonlocal pages_shown
            pages_shown, images = figure_page_images(conn, items)
            prompt = prompts.build_answer_prompt(conversation=conversation, directives=directive_text, documents=documents,
                                                 question=question, evidence=_evidence_text(items), page_images=pages_shown)  # fmt: skip
            return calls.complete(step, system=prompts.ANSWER_SYSTEM, prompt=prompt + suffix, images=images,
                                  json_schema=prompts.ANSWER_SCHEMA, max_tokens=8000).data or {}  # fmt: skip

        raw = ask("answer")
        follow_up = [str(q).strip() for q in raw.get("missing_evidence") or [] if str(q).strip()][:3]
        followed = False
        if follow_up and has_document:
            more = gather(conn, source_id, question, Plan(queries=follow_up), reg, budget_chars=25000, max_chunks=8,
                          include_question=False)  # fmt: skip
            if more:
                for it in more:
                    it.rank = len(items) + 1
                    it.origin = f"follow_up:{it.origin}"
                    items.append(it)
                followed = True
                raw = ask("answer_follow_up")

        def checked(raw_answer: dict[str, Any]) -> list[dict[str, Any]]:
            built = build_claims(conn, source_id, raw_answer.get("claims") or [], reg, messages)
            return verify_claims(built, question=question, shown_chunks=reg.chunk_ids, directives=directives)

        claims = checked(raw)
        repaired = False
        failures = failures_for_repair(claims)
        first_failures = failures
        if failures:
            suffix = ("\n\n" + prompts.REPAIR_INTRO + "\n\nPREVIOUS ANSWER (claims are numbered c1, c2, ... in order)\n"
                      + json.dumps(raw, ensure_ascii=False) + "\n\nFAILED CHECKS\n" + json.dumps(failures, ensure_ascii=False, indent=1))  # fmt: skip
            raw = ask("repair", suffix)
            claims = checked(raw)
            repaired = True

        readings: dict[str, dict[str, Any]] = {}
        resolve = uncertain_policy() == "readback"
        if _env_flag("DOCINTEL_ANSWER_READBACK", True):
            targets = readback.collect_targets(conn, claims, include_uncertain=resolve)
            if targets:
                readings = readback.read_targets(conn, _StepLLM(calls, "visual_readback"), targets)
                readback.apply_readback(claims, readings)
                if resolve:
                    _resolve_uncertain(claims, readback.confirmed_keys(readings, claims))
                for c in claims:
                    c["verification"]["status"] = claim_status(c["verification"]["checks"])
                check_numbers(claims, question)  # a claim that leaned on a sibling's value falls with it
    except LLMError as exc:
        return _failed(question, f"LLM call failed: {exc}", t0, provider=llm.provider, model=calls.model,
                       usage=calls.usage(), evidence=[i.to_dict() for i in items])  # fmt: skip

    status = overall_status(claims)
    reason = ""
    if status == "abstained" and any(c["kind"] != "abstention" for c in claims):
        reason = "No statement could be verified against the stored source, so no answer is given."
    answer_text = compose_answer(claims, status, reason)

    counts = {s: sum(1 for c in claims if c["verification"]["status"] == s) for s in ("verified", "unverified", "failed")}
    backing: set = set()
    for c in claims:
        if c["verification"]["status"] != "failed":  # withheld claims back nothing
            backing |= _backing_numbers(c, question)
    loose = unbacked_numbers(_CITE_TAG.sub(" ", answer_text), backing)
    answer_checks = [
        check("every_material_claim_verified", status == "answered" or (status == "abstained" and not reason),
              f"{counts['verified']} verified, {counts['unverified']} unverified, {counts['failed']} failed of {len(claims)} claim(s)"),
        check("answer_text_numbers_backed", not loose,
              "every number in the answer text is carried by a claim" if not loose else "numbers not carried by any claim: " + ", ".join(loose)),
        check("repair_round", None if not repaired else all(c["verification"]["status"] != "failed" for c in claims),
              "not needed" if not repaired else f"one repair round after {len(first_failures)} failed claim(s): "
              + "; ".join(f"{f['claim_id']}: {' | '.join(f['failed_checks'])}" for f in first_failures)[:1500]),
        check("follow_up_retrieval", None, "one follow-up retrieval round: " + "; ".join(follow_up) if followed else
              ("requested but nothing new was found: " + "; ".join(follow_up) if follow_up else "not requested")),
        check("visual_readback", None if not readings else not any(
            k["name"] == "visual_readback" and k["ok"] is False for c in claims for k in c["verification"]["checks"]),
            f"{len(readings)} cited region(s) read back from the page images without showing the expected value"
            if readings else "not run (no numeric citation with a stored location, or disabled)"),
    ]  # fmt: skip
    summary = {
        "answered": "Every material claim passed all deterministic checks.",
        "partially_supported": f"{counts['unverified']} claim(s) unverified and {counts['failed']} failed; the answer text separates them.",
        "abstained": reason or "The question is not supported by the conversation or the attachment.",
    }[status]
    shown = items + email_items(conn, source_id, len(items))
    return {
        "question_text": question, "status": status, "answer_text": answer_text, "claims": _public_claims(claims),
        "evidence": [i.to_dict() for i in shown],
        "verification": {
            "status": {"answered": "verified", "partially_supported": "partially_verified", "abstained": "abstained"}[status],
            "summary": summary, "checks": answer_checks, "claim_counts": counts, "plan": plan.to_dict(),
            "governing_instructions": directives.to_dict(), "model_outcome": raw.get("outcome"),
            "page_images_shown": pages_shown,
        },
        "provider": llm.provider, "model": calls.model, "usage": calls.usage(),
        "duration_ms": int((time.monotonic() - t0) * 1000),
    }  # fmt: skip


class _StepLLM:
    """Adapter so helper calls (email instructions, readback) are recorded with the answer's other calls."""

    def __init__(self, calls: _Calls, step: str) -> None:
        self._calls, self._step = calls, step

    def complete(self, **kwargs: Any) -> LLMResult:
        return self._calls.complete(self._step, **kwargs)


def uncertain_policy() -> str:
    """DOCINTEL_ANSWER_UNCERTAIN: 'readback' (default) or 'strict'.
    strict   - a claim citing a cell/unit that extraction flagged uncertain is always 'unverified'.
    readback - it is 'verified' only if an independent blind reading of the cited region of the page
               image reproduces the stored cell text (or the quoted words) exactly; the resolution is
               recorded as its own check. Without that confirmation it stays 'unverified'."""
    value = os.environ.get("DOCINTEL_ANSWER_UNCERTAIN", "readback").strip().lower()
    return value if value in ("strict", "readback") else "strict"


def _resolve_uncertain(claims: list[dict[str, Any]], confirmed: set[str]) -> None:
    """Policy 'readback' (see `uncertain_policy`). Never applied silently: the soft check is
    annotated and a separate check names the regions that were confirmed."""
    for claim in claims:
        shaky = [c for c in claim["citations"] if c.get("resolved") and c.get("uncertain")]
        if shaky and all((c.get("cell_id") or c.get("unit_id")) in confirmed for c in shaky):
            for k in claim["verification"]["checks"]:
                if k["name"] == "source_reading_certain" and k["ok"] is False:
                    k["ok"] = None
                    k["detail"] += " - resolved by an independent blind reading of the page image (policy: readback)"
            claim["verification"]["checks"].append(check(
                "uncertain_resolved_by_readback", True,
                "the blind page-image reading reproduces the stored text / quoted words of: "
                + ", ".join(c.get("cell_id") or c.get("unit_id") for c in shaky)))  # fmt: skip


_PRIVATE_CITATION_KEYS = ("stored_text",)


def _public_claims(claims: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Stored shape: email bodies are not duplicated into every citation."""
    for claim in claims:
        for c in claim["citations"]:
            if c.get("source") == "email":
                for k in _PRIVATE_CITATION_KEYS:
                    c.pop(k, None)
    return claims


def safe_compute(conn: sqlite3.Connection, source_id: str, question_text: str, *, llm: LLM | None = None) -> dict[str, Any]:
    """`compute_answer`, with any unexpected error turned into a stored 'failed' answer that names it
    (a crash must not look like a missing answer, and must not take other questions down with it)."""
    t0 = time.monotonic()
    try:
        return compute_answer(conn, source_id, question_text, llm=llm)
    except Exception as exc:  # noqa: BLE001 - recorded, never swallowed silently
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        return _failed(" ".join(question_text.split()), f"internal error: {type(exc).__name__}: {exc}", t0)


# --------------------------------------------------------------------------- store


def store_answer(conn: sqlite3.Connection, source_id: str, result: dict[str, Any], question_id: str | None) -> dict[str, Any]:
    """Insert one `answers` row (history is kept) and re-read it for the receipt."""
    created = db.utcnow()
    answer_id = "ans_" + ids.sha256_hex(f"{source_id}\x1f{result['question_text']}\x1f{created}\x1f{uuid.uuid4()}".encode())[:16]
    with receipts.stage(conn, "answer", source_id=source_id) as receipt:
        with db.transaction(conn):
            conn.execute(
                "INSERT INTO answers (answer_id, source_id, question_id, question_text, status, answer_text, claims_json,"
                " evidence_json, verification_json, provider, model, usage_json, duration_ms, created_at)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (answer_id, source_id, question_id, result["question_text"], result["status"], result["answer_text"],
                 db.j(result["claims"]), db.j(result["evidence"]), db.j(result["verification"]), result.get("provider"),
                 result.get("model"), db.j(result.get("usage") or {}), result["duration_ms"], created),
            )  # fmt: skip
        row = conn.execute("SELECT status, claims_json, evidence_json FROM answers WHERE answer_id = ?", (answer_id,)).fetchone()
        stored_claims = db.unj(row["claims_json"], []) if row else []
        receipt.counts = {
            "answers_stored": 1 if row else 0, "claims": len(stored_claims),
            "claims_verified": sum(1 for c in stored_claims if c["verification"]["status"] == "verified"),
            "claims_unverified": sum(1 for c in stored_claims if c["verification"]["status"] == "unverified"),
            "claims_failed": sum(1 for c in stored_claims if c["verification"]["status"] == "failed"),
            "evidence_chunks": len(db.unj(row["evidence_json"], [])) if row else 0,
            "llm_calls": (result.get("usage") or {}).get("calls", 0), "compute_ms": result["duration_ms"],
        }  # fmt: skip
        receipt.detail = {"answer_id": answer_id, "question_id": question_id, "answer_status": result["status"]}
        if row is None or result["status"] == "failed":
            receipt.status = "failed"
            receipt.error = result["verification"]["summary"]
            receipts.record_failure(conn, stage="answer", code="answer_failed", message=result["verification"]["summary"],
                                    source_id=source_id)  # fmt: skip
    return result | {"answer_id": answer_id, "source_id": source_id, "question_id": question_id, "created_at": created}


def answer_question(conn: sqlite3.Connection, source_id: str, question_text: str, *, question_id: str | None = None,
                    llm: LLM | None = None) -> dict[str, Any]:  # fmt: skip
    """Answer one question from the stored conversation and attachment, verify and store it."""
    if not (question_text or "").strip() and question_id:
        row = conn.execute("SELECT text FROM questions WHERE question_id = ?", (question_id,)).fetchone()
        question_text = row["text"] if row else ""
    if not (question_text or "").strip():
        raise ValueError("no question text given")
    result = safe_compute(conn, source_id, question_text, llm=llm)
    if question_id is None and conn.execute("SELECT 1 FROM sources WHERE source_id = ?", (source_id,)).fetchone():
        question_id = ensure_question(conn, source_id, result["question_text"])
    return store_answer(conn, source_id, result, question_id)


def _label_key(label: str | None) -> tuple[int, str]:
    m = re.search(r"\d+", label or "")
    return (int(m.group(0)) if m else 10**6, label or "")


def answer_all(conn: sqlite3.Connection, source_id: str, *, llm: LLM | None = None,
               concurrency: int | None = None) -> list[dict[str, Any]]:  # fmt: skip
    """Answer every question found in the email. Each answer is independent; up to `concurrency`
    are computed at once (each worker reads through its own connection), and each is stored as it
    completes."""
    questions = [dict(r) for r in conn.execute(
        "SELECT question_id, label, text FROM questions WHERE source_id = ? AND origin = 'email'", (source_id,))]  # fmt: skip
    if not questions:
        questions = extract_questions(conn, source_id, llm=llm)
    questions.sort(key=lambda q: _label_key(q.get("label")))
    workers = max(1, concurrency or int(os.environ.get("DOCINTEL_ANSWER_CONCURRENCY", "3")))
    db_file = next((r[2] for r in conn.execute("PRAGMA database_list") if r[1] == "main"), "")

    def work(q: dict[str, Any]) -> dict[str, Any]:
        own = db.connect(db_file)
        try:
            return safe_compute(own, source_id, q["text"], llm=llm)
        finally:
            own.close()

    out: list[dict[str, Any]] = []
    if workers == 1 or not db_file or len(questions) < 2:
        for q in questions:
            out.append(store_answer(conn, source_id, safe_compute(conn, source_id, q["text"], llm=llm), q["question_id"]) | {"label": q.get("label")})
        return out
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [(q, pool.submit(work, q)) for q in questions]
        for q, fut in futures:
            out.append(store_answer(conn, source_id, fut.result(), q["question_id"]) | {"label": q.get("label")})
    return out
