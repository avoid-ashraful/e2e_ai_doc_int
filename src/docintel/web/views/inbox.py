"""Inbox, EML upload, and job polling."""

from __future__ import annotations

import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from django.conf import settings
from django.http import (
    Http404,
    HttpRequest,
    HttpResponse,
    HttpResponseBadRequest,
    JsonResponse,
)
from django.shortcuts import render
from django.template.loader import render_to_string
from django.urls import reverse
from django.views.decorators.http import require_POST, require_safe

from ... import db
from ...config import get_settings
from .. import data
from ..jobs import Job
from .common import REGISTRY, component, job_response, require_component, with_conn


@require_safe
@with_conn
def inbox(request: HttpRequest, conn: sqlite3.Connection) -> HttpResponse:
    s = get_settings()
    _, pipeline_err = component("docintel.pipeline")
    return render(request, "docintel_web/inbox.html", {
        "sources": data.list_sources(conn),
        "orphan_runs": data.orphan_runs(conn),
        "jobs": [j.to_dict() for j in REGISTRY.recent(kinds=("pipeline",), limit=5)],
        "focus_job": request.GET.get("job", ""),
        "db_path": _display_path(s.db_path),
        "max_upload_mb": settings.MAX_EML_BYTES // (1024 * 1024),
        "pipeline_error": pipeline_err,
        "nav": "inbox",
    })  # fmt: skip


def _display_path(path: Path) -> str:
    """Relative to the working directory when the file is under it, so the page does not show the
    operator's home directory; the full path otherwise."""
    try:
        return str(path.relative_to(Path.cwd()))
    except ValueError:
        return str(path)


def _run_id() -> str:
    return f"run_{datetime.now(UTC):%Y%m%dT%H%M%S}_{uuid.uuid4().hex[:8]}"


@require_POST
def upload(request: HttpRequest) -> HttpResponse:
    """Authorised EML intake: the uploaded bytes go to pipeline.run_eml unchanged, in a job thread."""
    f = request.FILES.get("eml")
    if f is None:
        return HttpResponseBadRequest("No file was uploaded (form field 'eml').")
    if f.size > settings.MAX_EML_BYTES:
        return HttpResponseBadRequest(f"The file is larger than the {settings.MAX_EML_BYTES // (1024 * 1024)} MB upload limit.")
    raw = f.read()
    if not raw:
        return HttpResponseBadRequest("The uploaded file is empty.")
    name = data.safe_filename(f.name, "upload.eml")
    run_id = _run_id()

    def work(job: Job) -> dict[str, Any]:
        run_eml = require_component("docintel.pipeline", "run_eml")
        conn = db.connect()
        try:
            res = run_eml(conn, raw, channel="web_upload", run_id=run_id)
        finally:
            conn.close()
        job.source_id = getattr(res, "source_id", None)
        return {
            "status": getattr(res, "status", None),
            "reasons": [str(r) for r in (getattr(res, "reasons", None) or [])],
            "duplicate": bool(getattr(res, "duplicate", False)),
            "stopped_after": getattr(res, "stopped_after", None),
        }

    job = REGISTRY.start("pipeline", f"Pipeline run for {name} ({len(raw):,} bytes)", work, run_id=run_id)
    return job_response(request, job, reverse("inbox"))


def _job_context(conn: sqlite3.Connection, job: Job) -> dict[str, Any]:
    ctx: dict[str, Any] = {"job": job.to_dict(), "trace": job.trace if settings.DEBUG else None}
    if job.kind == "pipeline" and job.run_id:
        run = data.one(conn, "SELECT run_id, source_id, status, started_at, finished_at FROM runs WHERE run_id = ?", (job.run_id,))
        receipts = data.receipts_for(conn, run_id=job.run_id)
        seen = {r["stage"] for r in receipts}
        pending = [s for s in data.STAGES if s not in seen]
        source_id = job.source_id or (run or {}).get("source_id")
        pages = None
        if source_id:
            pages = data.one(
                conn,
                "SELECT (SELECT COUNT(*) FROM pages p JOIN documents d USING (document_id) WHERE d.source_id = :s) AS stored,"
                " (SELECT SUM(page_count) FROM documents WHERE source_id = :s) AS expected",
                {"s": source_id},
            )
        ctx.update(run=run, receipts=receipts, source_id=source_id, pages=pages,
                   pending=pending if job.state == "running" else [],
                   not_reached=pending if job.state != "running" else [])  # fmt: skip
    elif job.kind in ("answer", "questions"):
        sids = job.params.get("source_ids") or ([job.source_id] if job.source_id else [])
        ctx["source_ids"] = sids
        ctx["source_id"] = job.source_id
        if sids:
            marks = ",".join("?" for _ in sids)
            ctx["answers_written"] = data.scalar(
                conn, f"SELECT COUNT(*) FROM answers WHERE source_id IN ({marks}) AND created_at >= ?", (*sids, job.started_at)
            )
            if job.params.get("mode") == "all":
                ctx["questions_total"] = data.scalar(
                    conn, f"SELECT COUNT(*) FROM questions WHERE source_id IN ({marks}) AND origin = 'email'", sids
                )
    return ctx


@require_safe
@with_conn
def job_status(request: HttpRequest, conn: sqlite3.Connection, job_id: str) -> HttpResponse:
    job = REGISTRY.get(job_id)
    if job is None:
        raise Http404("job not found (jobs are kept in memory and are lost when the server restarts)")
    ctx = _job_context(conn, job)
    html = render_to_string("docintel_web/_job.html", ctx, request=request)
    return JsonResponse({"job_id": job.job_id, "state": ctx["job"]["state"], "kind": job.kind, "source_id": ctx.get("source_id"), "html": html})
