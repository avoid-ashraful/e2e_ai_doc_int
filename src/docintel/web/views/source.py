"""The admin (side-by-side) screen and its satellites: page fragments, images, crops, downloads,
readback, tables, chunks, failures."""

from __future__ import annotations

import math
import sqlite3
from typing import Any

from django.http import Http404, HttpRequest, HttpResponse, HttpResponseBadRequest
from django.shortcuts import render
from django.views.decorators.http import require_safe

from ... import db
from .. import data, imaging
from .common import (
    component,
    document_or_404,
    download,
    int_param,
    source_or_404,
    with_conn,
)

UNIT_KINDS = (
    "heading", "paragraph", "list_item", "table", "figure", "chart_text", "caption", "footnote",
    "page_header", "page_footer", "other",
)  # fmt: skip


def _pick_document(src: dict[str, Any], wanted: str | None) -> dict[str, Any] | None:
    docs = src["documents"]
    if wanted:
        for d in docs:
            if d["document_id"] == wanted:
                return d
        raise Http404("document not found in this source")
    return next((d for d in docs if d["pages_stored"]), docs[0] if docs else None)


def _page_context(conn: sqlite3.Connection, source_id: str, doc: dict[str, Any], page_no: int) -> dict[str, Any]:
    detail = data.page_detail(conn, source_id, doc, page_no)
    page = detail["page"]
    image: dict[str, Any] = {"recorded": bool(page and page.get("image_path")), "available": False}
    vb_w = (page or {}).get("width_pt") or 612.0
    vb_h = (page or {}).get("height_pt") or 792.0
    if page:
        path = imaging.resolve_image(page.get("image_path"))
        size = imaging.image_size(path) if path else None
        if path and size:
            dpi = page.get("dpi") or 0
            image.update(available=True, width_px=size[0], height_px=size[1])
            if dpi:
                vb_w, vb_h = round(size[0] * 72 / dpi, 2), round(size[1] * 72 / dpi, 2)
            else:
                vb_h = round(vb_w * size[1] / size[0], 2)
    kinds = [k for k in dict.fromkeys(u["kind"] for u in detail["units"])]
    last = max(doc.get("page_count") or 0, doc.get("pages_stored") or 0, page_no)
    chunked = bool(data.scalar(conn, "SELECT EXISTS (SELECT 1 FROM chunks WHERE source_id = ?)", (source_id,)))
    indexed = chunked and bool(
        data.scalar(conn, "SELECT EXISTS (SELECT 1 FROM chunk_vectors v JOIN chunks c USING (chunk_id) WHERE c.source_id = ?)", (source_id,))
        or data.scalar(conn, "SELECT EXISTS (SELECT 1 FROM chunk_fts f JOIN chunks c ON c.chunk_id = f.chunk_id WHERE c.source_id = ?)", (source_id,))
    )
    return {
        **detail,
        "chunked": chunked,
        "indexed": indexed,
        "source_id": source_id,
        "doc": doc,
        "image": image,
        "vb_w": vb_w,
        "vb_h": vb_h,
        "kinds_on_page": kinds,
        "prev_page": page_no - 1 if page_no > 1 else None,
        "next_page": page_no + 1 if page_no < last else None,
        "last_page": last,
    }


@require_safe
@with_conn
def source_admin(request: HttpRequest, conn: sqlite3.Connection, source_id: str) -> HttpResponse:
    src = source_or_404(conn, source_id)
    doc = _pick_document(src, request.GET.get("doc") or None)
    page_no = int_param(request, "page", 1, lo=1) or 1
    census = None
    census_raw: dict[str, Any] = {}
    census_error = None
    index_mod, err = component("docintel.index")
    if index_mod is None or not hasattr(index_mod, "census"):
        census_error = err or "component unavailable: docintel.index.census does not exist"
    else:
        try:
            census_raw = data.as_dict(index_mod.census(conn, source_id))
            census = data.census_summary(census_raw)
        except Exception as exc:  # noqa: BLE001 - shown on the page as the error it is
            census_error = f"index.census failed: {type(exc).__name__}: {exc}"
    ctx: dict[str, Any] = {
        **src,
        "source_id": source_id,
        "doc": doc,
        "timeline": data.timeline(conn, source_id, src["documents"]),
        "run": data.latest_run(conn, source_id),
        "conservation": data.conservation(conn, source_id, src["documents"]),
        "census": census,
        "census_raw": census_raw,
        "census_error": census_error,
        "pages": data.page_nav(conn, doc) if doc else [],
        "highlight_unit": request.GET.get("unit", ""),
        "highlight_cell": request.GET.get("cell", ""),
        "unit_kinds": UNIT_KINDS,
        "nav": "admin",
    }
    if doc:
        ctx["doc_cons"] = next((d for d in ctx["conservation"]["documents"] if d["document_id"] == doc["document_id"]), None)
        ctx["pg"] = _page_context(conn, source_id, doc, page_no)
    return render(request, "docintel_web/source.html", ctx)


@require_safe
@with_conn
def page_fragment(request: HttpRequest, conn: sqlite3.Connection, source_id: str, document_id: str, page_no: int) -> HttpResponse:
    doc = document_or_404(conn, source_id, document_id)
    doc["pages_stored"] = data.scalar(conn, "SELECT COUNT(*) FROM pages WHERE document_id = ?", (document_id,))
    if page_no < 1:
        raise Http404("page numbers start at 1")
    return render(request, "docintel_web/_page.html", {"pg": _page_context(conn, source_id, doc, page_no), "source_id": source_id})


@require_safe
@with_conn
def page_image(request: HttpRequest, conn: sqlite3.Connection, source_id: str, document_id: str, page_no: int) -> HttpResponse:
    """The stored page image: scaled JPEG for the viewer, or the PNG exactly as stored (?full=1)."""
    document_or_404(conn, source_id, document_id)
    page = data.one(conn, "SELECT image_path FROM pages WHERE document_id = ? AND page_no = ?", (document_id, page_no))
    path = imaging.resolve_image(page["image_path"]) if page else None
    if path is None:
        raise Http404("no stored image for this page")
    if request.GET.get("full") == "1":
        resp = HttpResponse(path.read_bytes(), content_type="image/png")
    else:
        try:
            resp = HttpResponse(imaging.scaled_jpeg(path, int_param(request, "w", 1400, lo=200, hi=3000) or 1400), content_type="image/jpeg")
        except Exception as exc:
            raise Http404(f"stored page image could not be read: {type(exc).__name__}") from exc
    resp["Cache-Control"] = "private, max-age=300"
    return resp


def _parse_bbox(text: str) -> list[float] | None:
    try:
        vals = [float(v) for v in text.split(",")]
    except ValueError:
        return None
    if len(vals) != 4 or any(not math.isfinite(v) or abs(v) > 1e6 for v in vals):
        return None
    return data.bbox_of(vals)


@require_safe
@with_conn
def crop(request: HttpRequest, conn: sqlite3.Connection, source_id: str) -> HttpResponse:
    """PNG crop of a cited region, cut from the stored page image. The region is given as
    `cell=<cell_id>`, `unit=<unit_id>` (bbox read from the row) or `doc=&page=&bbox=x0,y0,x1,y1`."""
    doc_id, page_no, bbox = request.GET.get("doc"), int_param(request, "page", None, lo=1), None
    if request.GET.get("bbox"):
        bbox = _parse_bbox(request.GET["bbox"])
        if bbox is None:
            return HttpResponseBadRequest("bbox must be four numbers: x0,y0,x1,y1 (PDF points)")
    if request.GET.get("cell"):
        r = data.one(conn, "SELECT c.bbox, t.document_id, t.page_no FROM table_cells c JOIN tables t USING (table_id)"
                           " WHERE c.cell_id = ?", (request.GET["cell"],))  # fmt: skip
        if r is None:
            raise Http404("cell not found")
        doc_id, page_no, bbox = r["document_id"], r["page_no"], bbox or data.bbox_of(r["bbox"])
    elif request.GET.get("unit"):
        r = data.one(conn, "SELECT bbox, document_id, page_no FROM units WHERE unit_id = ?", (request.GET["unit"],))
        if r is None or not r["document_id"]:
            raise Http404("unit not found on a document page")
        doc_id, page_no, bbox = r["document_id"], r["page_no"], bbox or data.bbox_of(r["bbox"])
    if not doc_id or not page_no:
        return HttpResponseBadRequest("give cell=, unit=, or doc= & page= & bbox=")
    document_or_404(conn, source_id, doc_id)
    if bbox is None:
        raise Http404("no bounding box is stored for this region")
    page = data.one(conn, "SELECT image_path, dpi FROM pages WHERE document_id = ? AND page_no = ?", (doc_id, page_no))
    path = imaging.resolve_image(page["image_path"]) if page else None
    if path is None:
        raise Http404("no stored image for this page")
    try:
        png = imaging.crop_png(
            path, bbox, page["dpi"],
            margin=float(int_param(request, "margin", 14, lo=0, hi=200) or 0),
            max_width=int_param(request, "w", 900, lo=100, hi=2400) or 900,
        )  # fmt: skip
    except ValueError as exc:
        raise Http404(str(exc)) from exc
    resp = HttpResponse(png, content_type="image/png")
    resp["Cache-Control"] = "private, max-age=300"
    return resp


# --------------------------------------------------------------------------- byte readback


@require_safe
@with_conn
def raw_eml(request: HttpRequest, conn: sqlite3.Connection, source_id: str) -> HttpResponse:
    row = conn.execute("SELECT raw, sha256 FROM sources WHERE source_id = ?", (source_id,)).fetchone()
    if row is None:
        raise Http404("source not found")
    return download(bytes(row["raw"]), data.safe_filename(f"{source_id}.eml", "message.eml"), row["sha256"])


@require_safe
@with_conn
def document_bytes(request: HttpRequest, conn: sqlite3.Connection, source_id: str, document_id: str) -> HttpResponse:
    row = conn.execute(
        "SELECT bytes, sha256, filename, part_index FROM documents WHERE document_id = ? AND source_id = ?",
        (document_id, source_id),
    ).fetchone()
    if row is None:
        raise Http404("document not found in this source")
    name = data.safe_filename(row["filename"], f"attachment_part{row['part_index']:02d}.bin")
    return download(bytes(row["bytes"]), name, row["sha256"])


@require_safe
@with_conn
def body_html_source(request: HttpRequest, conn: sqlite3.Connection, source_id: str) -> HttpResponse:
    """The HTML alternative of the message as a plain-text download. It is never rendered."""
    row = conn.execute("SELECT body_html FROM emails WHERE source_id = ?", (source_id,)).fetchone()
    if row is None or row["body_html"] is None:
        raise Http404("this message has no HTML body")
    return download(row["body_html"].encode("utf-8"), data.safe_filename(f"{source_id}_body.html.txt", "body.html.txt"))


@require_safe
@with_conn
def readback(request: HttpRequest, conn: sqlite3.Connection, source_id: str) -> HttpResponse:
    """Re-hash the stored BLOBs now and compare with the recorded hashes (HTML fragment)."""
    source_or_404(conn, source_id)
    intake, err = component("docintel.intake")
    ctx: dict[str, Any] = {"error": err, "rb": None}
    if intake is not None:
        try:
            ctx["rb"] = intake.verify_readback(conn, source_id)
            ctx["checked_at"] = db.utcnow()
        except Exception as exc:  # noqa: BLE001
            ctx["error"] = f"readback failed: {type(exc).__name__}: {exc}"
    return render(request, "docintel_web/_readback.html", ctx)


# --------------------------------------------------------------------------- tables / chunks / failures


@require_safe
@with_conn
def tables(request: HttpRequest, conn: sqlite3.Connection, source_id: str) -> HttpResponse:
    src = source_or_404(conn, source_id)
    items = data.list_tables(conn, source_id)
    only = request.GET.get("only", "")
    shown = [t for t in items if t["fragments"] > 1] if only == "multipage" else items
    return render(request, "docintel_web/tables.html", {
        **src, "source_id": source_id, "tables": shown, "total": len(items), "only": only,
        "multipage": sum(1 for t in items if t["fragments"] > 1),
        "logical_multipage": len({t["logical_table_id"] for t in items if t["fragments"] > 1}),
        "nav": "tables",
    })  # fmt: skip


@require_safe
@with_conn
def logical_table(request: HttpRequest, conn: sqlite3.Connection, source_id: str) -> HttpResponse:
    src = source_or_404(conn, source_id)
    lt = data.logical_table(conn, request.GET.get("id", ""))
    if lt is None or lt["document_id"] not in {d["document_id"] for d in src["documents"]}:
        raise Http404("table not found in this source")
    return render(request, "docintel_web/logical_table.html", {
        **src, "source_id": source_id, "lt": lt, "highlight_cell": request.GET.get("cell", ""), "nav": "tables",
    })  # fmt: skip


@require_safe
@with_conn
def chunks(request: HttpRequest, conn: sqlite3.Connection, source_id: str) -> HttpResponse:
    src = source_or_404(conn, source_id)
    f = {
        "kind": request.GET.get("kind", ""),
        "page": int_param(request, "page", None, lo=1),
        "q": request.GET.get("q", "").strip()[:200],
        "state": request.GET.get("state", ""),
    }
    offset = int_param(request, "offset", 0) or 0
    listing = data.list_chunks(conn, source_id, limit=100, offset=offset, **f)
    selected = None
    missing = None
    if request.GET.get("chunk"):
        selected = data.get_chunk(conn, source_id, request.GET["chunk"])
        missing = None if selected else request.GET["chunk"]
    return render(request, "docintel_web/chunks.html", {
        **src, "source_id": source_id, "listing": listing, "filters": f, "selected": selected,
        "missing_chunk": missing,
        "prev_offset": max(offset - 100, 0) if offset else None,
        "next_offset": offset + 100 if offset + 100 < listing["total"] else None,
        "shown_to": offset + len(listing["items"]),
        "page_filter": f["page"] if f["page"] is not None else "",
        "nav": "chunks",
    })  # fmt: skip


@require_safe
@with_conn
def failures(request: HttpRequest, conn: sqlite3.Connection, source_id: str) -> HttpResponse:
    src = source_or_404(conn, source_id)
    return render(request, "docintel_web/failures.html", {
        **src, "source_id": source_id, "failures": data.list_failures(conn, source_id), "nav": "failures",
    })  # fmt: skip
