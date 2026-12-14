"""Docling integration.

Docling supplies the layout model (region labels + reading order) and TableFormer (ACCURATE) for
table structure. The text itself is NOT read by Docling: our own word-level OCR (see `ocr.py`) is
injected through a small OCR plug-in so that TableFormer matches real word boxes to cells and the
same words can be used for the conservation check.

Docling runs single-file, single-threaded here (the models are GPU/CPU bound); one lock guards the
injection slot.
"""

from __future__ import annotations

import io
import threading
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, ClassVar

from PIL import Image

from .models import BBox, Word

_lock = threading.Lock()
_slot: dict[str, Any] = {}
_converter = None
_registered = False


@dataclass
class LayoutCell:
    row: int
    col: int
    row_span: int
    col_span: int
    is_col_header: bool
    is_row_header: bool
    bbox: BBox | None  # upright points
    text: str


@dataclass
class LayoutItem:
    label: str  # docling label value
    bbox: BBox | None  # upright points
    text: str
    level: int | None = None
    parent: int | None = None  # index of the enclosing picture / captioned item
    caption_of: int | None = None
    cells: list[LayoutCell] = field(default_factory=list)
    n_rows: int = 0
    n_cols: int = 0


def _register() -> None:
    global _registered
    if _registered:
        return
    from docling.datamodel.pipeline_options import OcrOptions
    from docling.models.base_ocr_model import BaseOcrModel
    from docling.models.factories import get_ocr_factory
    from docling_core.types.doc import BoundingBox, CoordOrigin
    from docling_core.types.doc.page import BoundingRectangle, TextCell

    class InjectedOcrOptions(OcrOptions):
        kind: ClassVar[str] = "docintel_injected"
        lang: list[str] = []  # noqa: RUF012 (pydantic field; copied per instance)
        canonicalize_lang: ClassVar[bool] = False

    class InjectedOcrModel(BaseOcrModel):
        """Hands Docling the words that docintel's own readers already produced."""

        def __init__(self, enabled, artifacts_path, options, accelerator_options):
            super().__init__(
                enabled=enabled, artifacts_path=artifacts_path, options=options, accelerator_options=accelerator_options
            )

        def __call__(self, conv_res, page_batch: Iterable):
            for page in page_batch:
                if self.enabled and page._backend is not None and page._backend.is_valid():
                    words: list[tuple[str, BBox, float]] = _slot.get("words", [])
                    cells = [
                        TextCell(
                            index=i,
                            text=text,
                            orig=text,
                            from_ocr=True,
                            confidence=conf,
                            rect=BoundingRectangle.from_bounding_box(
                                BoundingBox.from_tuple(coord=box, origin=CoordOrigin.TOPLEFT)
                            ),
                        )
                        for i, (text, box, conf) in enumerate(words)
                    ]
                    self.post_process_cells(cells, page, conv_res)
                yield page

        @classmethod
        def get_options_type(cls):
            return InjectedOcrOptions

    for factory in (get_ocr_factory(allow_external_plugins=False), get_ocr_factory(False)):
        if InjectedOcrOptions not in factory.classes:
            factory.register(InjectedOcrModel, "docintel", __name__)
    _slot["options_cls"] = InjectedOcrOptions
    _registered = True


def _get_converter():
    global _converter
    if _converter is not None:
        return _converter
    _register()
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (
        OcrMode,
        PdfPipelineOptions,
        TableFormerMode,
        TableStructureOptions,
    )
    from docling.document_converter import DocumentConverter, ImageFormatOption

    opts = PdfPipelineOptions()
    opts.do_ocr = True
    opts.ocr_options = _slot["options_cls"](mode=OcrMode.FULL_PAGE)
    opts.do_table_structure = True
    opts.table_structure_options = TableStructureOptions(do_cell_matching=True, mode=TableFormerMode.ACCURATE)
    opts.generate_page_images = False
    opts.generate_picture_images = False
    _converter = DocumentConverter(
        allowed_formats=[InputFormat.IMAGE],
        format_options={InputFormat.IMAGE: ImageFormatOption(pipeline_options=opts)},
    )
    return _converter


def docling_version() -> str:
    from importlib.metadata import version

    return version("docling")


def _bbox(prov, page_h: float) -> BBox | None:
    if prov is None:
        return None
    b = prov.bbox.to_top_left_origin(page_h) if hasattr(prov, "bbox") else prov.to_top_left_origin(page_h)
    return (float(b.l), float(b.t), float(b.r), float(b.b))


def analyze_layout(upright: Image.Image, dpi: int, words: list[Word]) -> list[LayoutItem]:
    """Run Docling layout + table structure on an upright page image.

    `words` supply the text (their `ubox`, upright points). Returns items in Docling reading order,
    with boxes in upright points."""
    from docling.datamodel.base_models import DocumentStream
    from docling_core.types.doc import PictureItem, TableItem
    from docling_core.types.doc.document import ContentLayer

    scale = dpi / 72.0
    buf = io.BytesIO()
    upright.save(buf, format="PNG", dpi=(dpi, dpi), compress_level=1)
    buf.seek(0)
    with _lock:
        conv = _get_converter()
        _slot["words"] = [(w.text, w.ubox, w.conf) for w in words]
        try:
            res = conv.convert(DocumentStream(name="page.png", stream=buf), raises_on_error=True)
        finally:
            _slot["words"] = []
    doc = res.document
    page = doc.pages[1]
    ph = float(page.size.height)
    # Docling page units for an image are pixels * 72 / image dpi; normalise defensively.
    k = (upright.size[1] / scale) / ph if ph else 1.0

    def fix(b: BBox | None) -> BBox | None:
        return None if b is None else (b[0] * k, b[1] * k, b[2] * k, b[3] * k)

    items: list[LayoutItem] = []
    index_of: dict[str, int] = {}
    layers = set(ContentLayer)  # body AND furniture (page headers / footers)
    for item, _level in doc.iterate_items(traverse_pictures=True, included_content_layers=layers):
        prov = item.prov[0] if getattr(item, "prov", None) else None
        label = str(getattr(item.label, "value", item.label))
        li = LayoutItem(label=label, bbox=fix(_bbox(prov, ph)), text=getattr(item, "text", "") or "")
        if hasattr(item, "level"):
            li.level = int(item.level)
        parent_ref = getattr(item.parent, "cref", None) if getattr(item, "parent", None) else None
        if parent_ref in index_of and items[index_of[parent_ref]].label in ("picture", "chart"):
            li.parent = index_of[parent_ref]
        if isinstance(item, TableItem):
            li.n_rows, li.n_cols = item.data.num_rows, item.data.num_cols
            for c in item.data.table_cells:
                li.cells.append(
                    LayoutCell(
                        row=c.start_row_offset_idx,
                        col=c.start_col_offset_idx,
                        row_span=max(1, c.end_row_offset_idx - c.start_row_offset_idx),
                        col_span=max(1, c.end_col_offset_idx - c.start_col_offset_idx),
                        is_col_header=bool(c.column_header),
                        is_row_header=bool(c.row_header),
                        bbox=fix(_bbox(c.bbox, ph)) if c.bbox is not None else None,
                        text=c.text or "",
                    )
                )
        index_of[item.self_ref] = len(items)
        items.append(li)
        if isinstance(item, TableItem | PictureItem):
            for ref in getattr(item, "captions", []) or []:
                _slot.setdefault("pending_captions", []).append((ref.cref, len(items) - 1))
    for cref, target in _slot.pop("pending_captions", []):
        if cref in index_of:
            items[index_of[cref]].caption_of = target
    return items
