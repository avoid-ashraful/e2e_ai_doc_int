"""Plain data carriers for the extraction stage (no database, no heavy imports)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

BBox = tuple[float, float, float, float]

UNIT_KINDS = (
    "heading",
    "paragraph",
    "list_item",
    "table",
    "figure",
    "chart_text",
    "caption",
    "footnote",
    "page_header",
    "page_footer",
    "other",
)


@dataclass
class Word:
    """One OCR/native word. `bbox` is in PDF points on the page as displayed (top-left origin).
    `ubox` is the same box in the upright (content-rotation corrected) coordinate system."""

    text: str
    bbox: BBox
    ubox: BBox
    conf: float
    engine: str
    line: int = -1  # index of the engine's text line this word came from
    orientation: int = 0  # clockwise degrees needed to make this word upright
    idx: int = -1
    alts: dict[str, str] = field(default_factory=dict)  # same engine, other scales: raw readings that differ
    disputed: bool = False  # the engine's own scale passes did not reach a majority


@dataclass
class Cell:
    row: int
    col: int
    text: str
    row_span: int = 1
    col_span: int = 1
    is_col_header: bool = False
    is_row_header: bool = False
    numeric_value: str | None = None
    row_label: str | None = None
    col_label: str | None = None
    bbox: BBox | None = None
    readings: dict[str, Any] = field(default_factory=dict)
    uncertain: bool = False
    note: str | None = None
    word_idx: list[int] = field(default_factory=list)


@dataclass
class Table:
    n_rows: int
    n_cols: int
    cells: list[Cell]
    header_rows: int = 0
    title: str | None = None
    unit_scale: str | None = None
    bbox: BBox | None = None
    markdown: str = ""
    logical_table_id: str | None = None
    continues_from: str | None = None
    continues_to: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    # filled when IDs are assigned
    table_id: str | None = None
    n: int = 0

    def grid(self) -> list[list[Cell | None]]:
        g: list[list[Cell | None]] = [[None] * self.n_cols for _ in range(self.n_rows)]
        for c in self.cells:
            for r in range(c.row, min(c.row + c.row_span, self.n_rows)):
                for k in range(c.col, min(c.col + c.col_span, self.n_cols)):
                    g[r][k] = c
        return g


@dataclass
class Unit:
    kind: str
    text: str
    bbox: BBox | None = None
    heading_level: int | None = None
    section_path: list[str] = field(default_factory=list)
    parent: int | None = None  # index (within the page's unit list) of the parent unit
    table: Table | None = None
    readings: dict[str, Any] = field(default_factory=dict)
    confidence: float | None = None
    uncertain: bool = False
    note: str | None = None
    word_idx: list[int] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class PageExtraction:
    page_no: int
    width_pt: float
    height_pt: float
    status: str = "extracted"  # extracted | blank | failed
    failure_reason: str | None = None
    pdf_rotation: int = 0
    content_rotation: int = 0
    printed_label: str | None = None
    image_png: bytes | None = None
    image_sha256: str | None = None
    dpi: int = 0
    units: list[Unit] = field(default_factory=list)
    words: list[Word] = field(default_factory=list)  # primary engine words (conservation basis)
    failures: list[tuple[str, str]] = field(default_factory=list)  # (code, message)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def tables(self) -> list[Table]:
        return [u.table for u in self.units if u.table is not None]
