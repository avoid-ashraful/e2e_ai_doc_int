"""Shared view plumbing: per-request connection, lazy component imports, small response helpers."""

from __future__ import annotations

import functools
import importlib
import sqlite3
from collections.abc import Callable
from typing import Any

from django.http import Http404, HttpRequest, HttpResponse, JsonResponse
from django.shortcuts import redirect
from django.utils.http import content_disposition_header

from ... import db
from .. import data
from ..jobs import ComponentUnavailable, JobRegistry

REGISTRY = JobRegistry()


def with_conn(view: Callable[..., HttpResponse]) -> Callable[..., HttpResponse]:
    """Open one connection for the request, make it read-only, close it afterwards."""

    @functools.wraps(view)
    def wrapper(request: HttpRequest, *args: Any, **kwargs: Any) -> HttpResponse:
        conn = db.connect()
        try:
            conn.execute("PRAGMA query_only = ON")
            return view(request, conn, *args, **kwargs)
        finally:
            conn.close()

    return wrapper


def component(module: str) -> tuple[Any, str | None]:
    """Import another pipeline package lazily. Returns (module, None) or (None, why not)."""
    try:
        return importlib.import_module(module), None
    except Exception as exc:  # noqa: BLE001 - any import-time failure means 'unavailable'
        return None, f"component unavailable: {module} could not be imported ({type(exc).__name__}: {exc})"


def require_component(module: str, attr: str) -> Any:
    mod, err = component(module)
    if mod is None:
        raise ComponentUnavailable(err)
    fn = getattr(mod, attr, None)
    if fn is None:
        raise ComponentUnavailable(f"component unavailable: {module}.{attr} does not exist")
    return fn


def source_or_404(conn: sqlite3.Connection, source_id: str) -> dict[str, Any]:
    src = data.get_source(conn, source_id)
    if src is None:
        raise Http404(f"source {source_id} not found")
    return src


def document_or_404(conn: sqlite3.Connection, source_id: str, document_id: str) -> dict[str, Any]:
    doc = data.one(
        conn,
        "SELECT document_id, source_id, part_index, filename, content_type, sha256, size_bytes, status,"
        " page_count, revision_id FROM documents WHERE document_id = ? AND source_id = ?",
        (document_id, source_id),
    )
    if doc is None:
        raise Http404("document not found in this source")
    return doc


def int_param(request: HttpRequest, name: str, default: int | None = None, lo: int = 0, hi: int = 10**7) -> int | None:
    raw = request.GET.get(name, "")
    try:
        return max(lo, min(int(raw), hi))
    except (TypeError, ValueError):
        return default


def wants_json(request: HttpRequest) -> bool:
    return request.headers.get("X-Requested-With") == "fetch" or "application/json" in request.headers.get("Accept", "")


def job_response(request: HttpRequest, job: Any, fallback_url: str) -> HttpResponse:
    if wants_json(request):
        return JsonResponse({"job_id": job.job_id, "state": job.state})
    sep = "&" if "?" in fallback_url else "?"
    return redirect(f"{fallback_url}{sep}job={job.job_id}")


def download(payload: bytes, filename: str, sha256: str | None = None) -> HttpResponse:
    """Bytes exactly as stored, always as an attachment with a neutral content type."""
    resp = HttpResponse(payload, content_type="application/octet-stream")
    resp["Content-Disposition"] = content_disposition_header(True, filename)
    resp["Content-Length"] = str(len(payload))
    if sha256:
        resp["X-Recorded-SHA256"] = sha256
    return resp
