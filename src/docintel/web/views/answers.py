"""Answer screen, global ask page and the raw retrieval view. Answering runs in job threads; the
pages render what is stored in `questions` / `answers`."""

from __future__ import annotations

import sqlite3
from typing import Any

from django.http import Http404, HttpRequest, HttpResponse, HttpResponseBadRequest
from django.shortcuts import render
from django.urls import reverse
from django.views.decorators.http import (
    require_http_methods,
    require_POST,
    require_safe,
)

from ... import db
from .. import data
from ..jobs import Job
from .common import (
    REGISTRY,
    component,
    int_param,
    job_response,
    require_component,
    source_or_404,
    with_conn,
)

MAX_QUESTION_CHARS = 4000


def _start_answer_job(source_ids: list[str], mode: str, *, question_id: str | None = None, text: str = "") -> Job:
    """mode: all (every email question) | question (one stored question) | free (typed text) |
    extract (only find the questions in the email)."""

    def work(job: Job) -> dict[str, Any]:
        conn = db.connect()
        try:
            done: list[dict[str, Any]] = []
            for sid in source_ids:
                if mode == "extract":
                    found = require_component("docintel.answer", "extract_questions")(conn, sid)
                    done.append({"source_id": sid, "questions": len(found or [])})
                elif mode == "all":
                    res = require_component("docintel.answer", "answer_all")(conn, sid)
                    done.append({"source_id": sid, "answers": len(res or []),
                                 "statuses": [str((r or {}).get("status")) for r in (res or []) if isinstance(r, dict)]})  # fmt: skip
                else:
                    res = require_component("docintel.answer", "answer_question")(conn, sid, text, question_id=question_id)
                    res = res if isinstance(res, dict) else {}
                    done.append({"source_id": sid, "answer_id": res.get("answer_id"), "status": res.get("status")})
            return {"sources": done}
        finally:
            conn.close()

    titles = {"all": "Answer all questions in the email", "extract": "Find the questions in the email",
              "question": "Answer question", "free": "Answer question"}  # fmt: skip
    title = titles[mode] + (f": {text[:120]}" if text and mode != "all" else "")
    return REGISTRY.start(
        "questions" if mode == "extract" else "answer", title, work,
        source_id=source_ids[0] if len(source_ids) == 1 else None,
        params={"source_ids": source_ids, "mode": mode, "question_id": question_id},
    )  # fmt: skip


@require_safe
@with_conn
def answers(request: HttpRequest, conn: sqlite3.Connection, source_id: str) -> HttpResponse:
    src = source_or_404(conn, source_id)
    _, answer_err = component("docintel.answer")
    cons = data.conservation(conn, source_id, src["documents"])
    return render(request, "docintel_web/answers.html", {
        **src, "source_id": source_id, "view": data.answers_view(conn, source_id),
        "component_error": answer_err, "conservation": cons,
        "jobs": [j.to_dict() for j in REGISTRY.recent(source_id=source_id, kinds=("answer", "questions"), limit=6)],
        "nav": "answers",
    })  # fmt: skip


@require_POST
@with_conn
def answers_run(request: HttpRequest, conn: sqlite3.Connection, source_id: str) -> HttpResponse:
    source_or_404(conn, source_id)
    mode = request.POST.get("mode", "")
    back = reverse("answers", args=[source_id])
    busy = REGISTRY.running("answer", source_id) or REGISTRY.running("questions", source_id)
    if busy is not None:
        return HttpResponse(f"A job is already running for this source: {busy.title}. Wait for it to finish.", status=409, content_type="text/plain; charset=utf-8")
    if mode in ("all", "extract"):
        return job_response(request, _start_answer_job([source_id], mode), back)
    if mode == "question":
        q = data.one(conn, "SELECT question_id, text FROM questions WHERE question_id = ? AND source_id = ?",
                     (request.POST.get("question_id", ""), source_id))  # fmt: skip
        if q is None:
            raise Http404("question not found for this source")
        return job_response(request, _start_answer_job([source_id], "question", question_id=q["question_id"], text=q["text"]), back)
    if mode == "free":
        text = " ".join(request.POST.get("text", "").split())
        if not text:
            return HttpResponseBadRequest("Type a question first.")
        if len(text) > MAX_QUESTION_CHARS:
            return HttpResponseBadRequest(f"The question is longer than {MAX_QUESTION_CHARS} characters.")
        return job_response(request, _start_answer_job([source_id], "free", text=text), back)
    return HttpResponseBadRequest("unknown mode")


@require_http_methods(["GET", "POST"])
@with_conn
def ask(request: HttpRequest, conn: sqlite3.Connection) -> HttpResponse:
    sources = data.source_ids(conn)
    if request.method == "POST":
        text = " ".join(request.POST.get("text", "").split())
        chosen = request.POST.get("source", "")
        known = [s["source_id"] for s in sources]
        targets = known if chosen == "all" else [chosen] if chosen in known else []
        if not text or len(text) > MAX_QUESTION_CHARS:
            return HttpResponseBadRequest("Type a question (at most 4000 characters).")
        if not targets:
            return HttpResponseBadRequest("Choose a source that exists.")
        return job_response(request, _start_answer_job(targets, "free", text=text), reverse("ask"))
    _, answer_err = component("docintel.answer")
    return render(request, "docintel_web/ask.html", {
        "sources": sources, "component_error": answer_err, "recent": data.recent_answers(conn),
        "jobs": [j.to_dict() for j in REGISTRY.recent(kinds=("answer",), limit=6)],
        "selected": request.GET.get("source", ""), "nav": "ask",
    })  # fmt: skip


def _evidence_dict(ev: Any) -> dict[str, Any]:
    if hasattr(ev, "to_dict"):
        ev = ev.to_dict()
    elif not isinstance(ev, dict):
        ev = {k: v for k, v in vars(ev).items() if not k.startswith("_")} if hasattr(ev, "__dict__") else {"text": str(ev)}
    out = dict(ev) if isinstance(ev, dict) else {"text": str(ev)}
    scores = out.get("scores")
    out["scores"] = scores if isinstance(scores, dict) else ({"score": scores} if scores is not None else {})
    known = {"chunk_id", "rank", "kind", "page_start", "page_end", "text", "context_text", "scores", "source_id",
             "origin", "section_path", "document_id"}  # fmt: skip
    out["extra"] = {k: v for k, v in out.items() if k not in known and v not in (None, "", [], {})}
    out["section"] = [str(x) for x in data.as_list(out.get("section_path"))]
    return out


@require_safe
@with_conn
def search(request: HttpRequest, conn: sqlite3.Connection) -> HttpResponse:
    """Raw retrieval: exactly what index.retrieve returns for the query, no model involved."""
    sources = data.source_ids(conn)
    known = [s["source_id"] for s in sources]
    chosen = request.GET.get("source", "") or (known[0] if len(known) == 1 else "")
    q = request.GET.get("q", "").strip()[:MAX_QUESTION_CHARS]
    k = int_param(request, "k", 12, lo=1, hi=100) or 12
    groups: list[dict[str, Any]] = []
    error = None
    index_mod, err = component("docintel.index")
    if index_mod is None or not hasattr(index_mod, "retrieve"):
        error = err or "component unavailable: docintel.index.retrieve does not exist"
    elif q:
        targets = known if chosen == "all" else [chosen] if chosen in known else []
        if not targets:
            error = "Choose a source that exists."
        for sid in targets:
            group: dict[str, Any] = {"source_id": sid, "results": [], "error": None,
                                     "chunks": data.scalar(conn, "SELECT COUNT(*) FROM chunks WHERE source_id = ?", (sid,))}  # fmt: skip
            try:
                group["results"] = [_evidence_dict(e) for e in (index_mod.retrieve(conn, q, source_id=sid, k=k) or [])]
            except Exception as exc:  # noqa: BLE001 - shown as the error it is
                group["error"] = f"retrieve failed: {type(exc).__name__}: {exc}"
            groups.append(group)
    return render(request, "docintel_web/search.html", {
        "sources": sources, "selected": chosen, "q": q, "k": k, "groups": groups, "error": error,
        "component_error": err, "nav": "search",
    })  # fmt: skip
