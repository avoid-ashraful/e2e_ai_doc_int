"""URL map. Composite ids (they contain ':') travel as path segments or query parameters; every
view checks that the document / chunk / table belongs to the source in the URL."""

from __future__ import annotations

from pathlib import Path

from django.urls import path, re_path
from django.views.static import serve as static_serve

from .views import answers, inbox, source

STATIC_ROOT = Path(__file__).resolve().parent / "static"

urlpatterns = [
    path("", inbox.inbox, name="inbox"),
    path("upload", inbox.upload, name="upload"),
    path("jobs/<str:job_id>", inbox.job_status, name="job"),
    path("ask", answers.ask, name="ask"),
    path("search", answers.search, name="search"),
    path("source/<str:source_id>", source.source_admin, name="source"),
    path("source/<str:source_id>/raw.eml", source.raw_eml, name="raw_eml"),
    path("source/<str:source_id>/body.html.txt", source.body_html_source, name="body_html"),
    path("source/<str:source_id>/readback", source.readback, name="readback"),
    path("source/<str:source_id>/crop.png", source.crop, name="crop"),
    path("source/<str:source_id>/failures", source.failures, name="failures"),
    path("source/<str:source_id>/chunks", source.chunks, name="chunks"),
    path("source/<str:source_id>/tables", source.tables, name="tables"),
    path("source/<str:source_id>/table", source.logical_table, name="logical_table"),
    path("source/<str:source_id>/answers", answers.answers, name="answers"),
    path("source/<str:source_id>/answers/run", answers.answers_run, name="answers_run"),
    path("source/<str:source_id>/doc/<str:document_id>/bytes", source.document_bytes, name="document_bytes"),
    path("source/<str:source_id>/doc/<str:document_id>/page/<int:page_no>", source.page_fragment, name="page_fragment"),
    path("source/<str:source_id>/doc/<str:document_id>/page/<int:page_no>/image", source.page_image, name="page_image"),
    # Static files are served by the app itself so the demo works offline with DEBUG off.
    re_path(r"^static/(?P<path>.*)$", static_serve, {"document_root": STATIC_ROOT}),
]
