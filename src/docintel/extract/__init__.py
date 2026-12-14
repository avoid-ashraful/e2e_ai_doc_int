"""Document extraction stage (R03).

    extract_document(conn, document_id, *, pages=None, force=False, run_id=None) -> ExtractResult
    extract_pdf(pdf_bytes, *, pages=None, options=None) -> list[PageExtraction]     (no database)
    extract_image(image_bytes, *, options=None) -> list[PageExtraction]             (no database)

Heavy dependencies (Docling, Vision, torch) are imported lazily, on first use.
"""

from __future__ import annotations

from .models import Cell, PageExtraction, Table, Unit, Word

__all__ = [
    "Cell",
    "ExtractOptions",
    "ExtractResult",
    "ExtractionError",
    "ExtractionRefused",
    "PageExtraction",
    "Table",
    "Unit",
    "Word",
    "extract_document",
    "extract_image",
    "extract_pdf",
    "summarize",
]

_LAZY = {
    "extract_document": "persist",
    "ExtractResult": "persist",
    "ExtractionRefused": "persist",
    "summarize": "persist",
    "extract_pdf": "pipeline",
    "extract_image": "pipeline",
    "ExtractOptions": "pipeline",
    "ExtractionError": "pipeline",
}


def __getattr__(name: str):
    if name in _LAZY:
        from importlib import import_module

        return getattr(import_module(f".{_LAZY[name]}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
