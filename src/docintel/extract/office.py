"""Office / HTML / text attachments through Docling's native converters.

These formats carry real text, so there is one reading (`docling_native`) and no OCR. Page
numbers: slides for PPTX, sheets for XLSX (Docling reports them as pages); formats without pages
(DOCX, HTML, Markdown, CSV, TXT) are stored as a single page 1. `pages.meta_json.page_semantics`
says which applies."""

from __future__ import annotations

import io
from pathlib import Path

from . import tables as tbl
from .models import Cell, PageExtraction, Table, Unit
from .pipeline import ExtractionError

_KIND = {
    "title": "heading",
    "section_header": "heading",
    "text": "paragraph",
    "paragraph": "paragraph",
    "list_item": "list_item",
    "caption": "caption",
    "footnote": "footnote",
    "page_header": "page_header",
    "page_footer": "page_footer",
    "picture": "figure",
    "chart": "figure",
}
_SEMANTICS = {".pptx": "slide", ".xlsx": "sheet"}
ENGINE = "docling_native"


def _txt_pages(data: bytes) -> list[PageExtraction]:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    page = PageExtraction(page_no=1, width_pt=0.0, height_pt=0.0)
    for para in [p.strip() for p in text.replace("\r\n", "\n").split("\n\n")]:
        if para:
            page.units.append(Unit(kind="paragraph", text=para, readings={"native_text": para}, confidence=1.0))
    page.meta = {"engines": ["native_text"], "native": True, "page_semantics": "none (whole file as page 1)"}
    if not page.units:
        page.status = "blank"
        page.meta["blank_proof"] = {"reason": "text file without any non-whitespace character"}
    return [page]


def extract_office(data: bytes, filename: str) -> list[PageExtraction]:
    ext = Path(filename).suffix.lower()
    if ext == ".txt":
        return _txt_pages(data)
    from docling.datamodel.base_models import DocumentStream
    from docling.document_converter import DocumentConverter
    from docling_core.types.doc import PictureItem, TableItem
    from docling_core.types.doc.document import ContentLayer

    try:
        res = DocumentConverter().convert(DocumentStream(name=filename, stream=io.BytesIO(data)), raises_on_error=True)
    except Exception as exc:
        raise ExtractionError("unreadable_document", f"Docling cannot convert {filename!r}: {type(exc).__name__}: {exc}") from exc
    doc = res.document
    semantics = _SEMANTICS.get(ext, "none (whole file as page 1)")
    pages: dict[int, PageExtraction] = {}
    index: dict[tuple[int, str], int] = {}
    captions: list[tuple[int, str, str]] = []

    def page_for(no: int) -> PageExtraction:
        if no not in pages:
            size = doc.pages[no].size if no in doc.pages else None
            pages[no] = PageExtraction(
                page_no=no, width_pt=float(size.width) if size else 0.0, height_pt=float(size.height) if size else 0.0
            )
            pages[no].meta = {"engines": [ENGINE], "native": True, "page_semantics": semantics}
        return pages[no]

    for item, _lvl in doc.iterate_items(traverse_pictures=True, included_content_layers=set(ContentLayer)):
        prov = item.prov[0] if getattr(item, "prov", None) else None
        no = int(prov.page_no) if prov is not None and prov.page_no else 1
        page = page_for(no)
        label = str(getattr(item.label, "value", item.label))
        if isinstance(item, TableItem):
            cells = [
                Cell(
                    row=c.start_row_offset_idx, col=c.start_col_offset_idx, text=c.text or "",
                    row_span=max(1, c.end_row_offset_idx - c.start_row_offset_idx),
                    col_span=max(1, c.end_col_offset_idx - c.start_col_offset_idx),
                    is_col_header=bool(c.column_header), is_row_header=bool(c.row_header),
                    readings={ENGINE: c.text or ""},
                )
                for c in item.data.table_cells
            ]  # fmt: skip
            have = set()
            for c in cells:
                for r in range(c.row, c.row + c.row_span):
                    for k in range(c.col, c.col + c.col_span):
                        have.add((r, k))
            for r in range(item.data.num_rows):
                for k in range(item.data.num_cols):
                    if (r, k) not in have:
                        cells.append(Cell(row=r, col=k, text="", readings={ENGINE: ""}))
            cells.sort(key=lambda c: (c.row, c.col))
            table = Table(n_rows=item.data.num_rows, n_cols=item.data.num_cols, cells=cells)
            title = None
            for prev in reversed(page.units):
                if prev.kind in ("heading", "caption"):
                    title = prev.text
                break
            table.title = title
            tbl.annotate(table, context_texts=(title,))
            table.meta["engines"] = [ENGINE]
            unit = Unit(kind="table", text=table.markdown, table=table, confidence=1.0,
                        readings={"cells": len(cells), "engines": [ENGINE]})  # fmt: skip
        elif isinstance(item, PictureItem):
            unit = Unit(kind="figure", text="", readings={ENGINE: ""}, confidence=1.0)
        else:
            text = getattr(item, "text", "") or ""
            if not text.strip():
                continue
            unit = Unit(kind=_KIND.get(label, "other"), text=text, readings={ENGINE: text}, confidence=1.0)
            if unit.kind == "heading":
                level = 1 if label == "title" else int(getattr(item, "level", 1)) + 1
                unit.heading_level = level
                unit.meta["font_pt"] = float(100 - level)  # larger = higher level, for finalize_pages
        page.units.append(unit)
        index[(no, item.self_ref)] = len(page.units) - 1
        for ref in getattr(item, "captions", []) or []:
            captions.append((no, ref.cref, item.self_ref))
    for no, cap_ref, target_ref in captions:
        if (no, cap_ref) in index and (no, target_ref) in index:
            pages[no].units[index[(no, cap_ref)]].parent = index[(no, target_ref)]
    if not pages:
        page = page_for(1)
        page.status = "blank"
        page.meta["blank_proof"] = {"reason": "the converter found no content in the document"}
    for p in pages.values():
        p.meta["unit_kinds"] = {}
        for u in p.units:
            p.meta["unit_kinds"][u.kind] = p.meta["unit_kinds"].get(u.kind, 0) + 1
        p.meta["conservation"] = {"primary_words": 0, "assigned": 0, "unassigned": 0, "note": "native text, no OCR"}
    return [pages[n] for n in sorted(pages)]
