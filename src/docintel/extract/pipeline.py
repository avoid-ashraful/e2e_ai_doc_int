"""DB-free extraction core: bytes in, `PageExtraction` objects out.

    extract_pdf(pdf_bytes)      -> list[PageExtraction]   (every physical page, finalised)
    extract_image(image_bytes)  -> list[PageExtraction]   (one page per frame)

Per page: render -> OCR (multi-pass, two engines) -> Docling layout + table structure -> units
and cell grids from the word boxes -> second-reader comparison -> optional vision-LLM reading ->
reconciliation -> table semantics -> conservation check. `finalize_pages` then does the work that
needs neighbouring pages: printed page labels, heading levels, section paths, table continuation.
"""

from __future__ import annotations

import hashlib
import io
import logging
import os
import re
import statistics
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any

from PIL import Image

from ..config import PIPELINE_VERSION, get_settings
from . import build, ocr, tables, vlm
from . import geometry as geo
from .models import Cell, PageExtraction, Unit, Word
from .reconcile import Reconciled, is_critical, joined_key, reconcile, tokens

EXTRACTOR_VERSION = "1.0.0"
BLANK_INK_THRESHOLD = 0.0005  # fraction of non-white pixels below which a page can be blank
_pdfium_lock = threading.Lock()


class ExtractionError(RuntimeError):
    """The document as a whole cannot be extracted (unreadable, truncated, inconsistent)."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass
class ExtractOptions:
    dpi: int = 300
    vlm_pages: str = "auto"  # auto | all | none
    second_reader: bool = True
    workers: int = 8
    llm: Any = None  # docintel.llm.LLM or None
    llm_resolved: bool = False

    @classmethod
    def from_env(cls) -> ExtractOptions:
        mode = os.environ.get("DOCINTEL_VLM_PAGES", "auto").strip().lower()
        if mode not in ("auto", "all", "none"):
            raise ValueError(f"DOCINTEL_VLM_PAGES must be auto | all | none, got '{mode}'")
        return cls(
            dpi=get_settings().render_dpi,
            vlm_pages=mode,
            workers=int(os.environ.get("DOCINTEL_EXTRACT_WORKERS", "8")),
        )

    def resolve_llm(self) -> None:
        if self.llm_resolved:
            return
        self.llm_resolved = True
        if self.llm is None and self.vlm_pages != "none":
            from ..llm import get_llm

            self.llm = get_llm()

    def config(self) -> dict:
        """Everything that changes the output: part of the revision id."""
        from .docling_engine import docling_version

        self.resolve_llm()
        return {
            "extractor": EXTRACTOR_VERSION,
            "dpi": self.dpi,
            "primary": "apple_vision" if ocr.vision_available() else "tesseract",
            "vision_scales": list(ocr.VISION_SCALES),
            "second_reader": self.second_reader,
            "docling": docling_version(),
            "table_structure": "tableformer_accurate",
            "vlm_pages": self.vlm_pages,
            "vlm": None if self.llm is None else f"{self.llm.provider}:{self.llm.default_model}:{vlm.PROMPT_VERSION}",
        }


def revision_for(options: ExtractOptions) -> str:
    from ..db import j
    from ..ids import revision_id

    return revision_id(PIPELINE_VERSION, j(options.config()))


# --------------------------------------------------------------------------------------------
# page sources
# --------------------------------------------------------------------------------------------
logging.getLogger("pypdf").setLevel(logging.ERROR)  # its per-object syntax warnings are not ours to report


def count_pdf_pages(pdf_bytes: bytes) -> tuple[int, list[dict]]:
    """Enumerate physical pages with two independent libraries. Any failure or disagreement is an
    ExtractionError: a document that cannot be fully enumerated is never partially 'extracted'."""
    import pypdf
    import pypdfium2 as pdfium

    if not pdf_bytes.lstrip()[:5].startswith(b"%PDF-"):
        raise ExtractionError("unreadable_pdf", "not a PDF: missing %PDF- header")
    try:
        with _pdfium_lock:
            doc = pdfium.PdfDocument(pdf_bytes)
            n_pdfium = len(doc)
            info = []
            for i in range(n_pdfium):
                page = doc[i]
                w, h = page.get_size()
                info.append({"width_pt": float(w), "height_pt": float(h), "pdf_rotation": int(page.get_rotation())})
                page.close()
            doc.close()
    except Exception as exc:
        raise ExtractionError("unreadable_pdf", f"pypdfium2 cannot open the PDF: {type(exc).__name__}: {exc}") from exc
    try:
        reader = pypdf.PdfReader(io.BytesIO(pdf_bytes), strict=True)
        n_pypdf = len(reader.pages)
        for p in reader.pages:  # force every page object to resolve
            _ = p.mediabox
    except Exception as exc:
        raise ExtractionError("unreadable_pdf", f"pypdf cannot read the PDF: {type(exc).__name__}: {exc}") from exc
    if n_pdfium != n_pypdf:
        raise ExtractionError(
            "page_count_mismatch", f"page enumeration disagrees: pypdfium2={n_pdfium}, pypdf={n_pypdf}"
        )
    if n_pdfium == 0:
        raise ExtractionError("unreadable_pdf", "the PDF has no pages")
    return n_pdfium, info


class PdfSource:
    kind = "pdf"

    def __init__(self, pdf_bytes: bytes, dpi: int):
        import pypdfium2 as pdfium

        self.page_count, self.info = count_pdf_pages(pdf_bytes)
        self.dpi = dpi
        self._doc = pdfium.PdfDocument(pdf_bytes)

    def page_dpi(self, page_no: int) -> int:
        return self.dpi

    def render(self, page_no: int) -> Image.Image:
        with _pdfium_lock:
            page = self._doc[page_no - 1]
            try:
                return page.render(scale=self.dpi / 72.0).to_pil().convert("RGB")
            finally:
                page.close()

    def native_words(self, page_no: int) -> list[tuple[str, tuple[float, float, float, float], int]]:
        """Words of the PDF text layer as (text, displayed box in points, line index); empty when
        the page has no usable text layer (or is /Rotate'd, where OCR is used instead)."""
        with _pdfium_lock:
            page = self._doc[page_no - 1]
            try:
                if page.get_rotation() != 0:
                    return []
                tp = page.get_textpage()
                n = tp.count_chars()
                if n <= 0:
                    return []
                text = tp.get_text_range(0, n)
                if len(text) != n:
                    return []
                _w, h = page.get_size()
                words, cur, boxes, line, last_mid = [], "", [], 0, None
                for i, ch in enumerate(text):
                    if ch.isspace() or ch in "￾\x00":
                        if cur:
                            words.append((cur, geo.union(boxes), line))
                            cur, boxes = "", []
                        continue
                    left, bottom, right, top = tp.get_charbox(i)
                    box = (left, h - top, right, h - bottom)
                    mid = (box[1] + box[3]) / 2
                    if not cur:
                        if last_mid is not None and abs(mid - last_mid) > 0.6 * max(box[3] - box[1], 1.0):
                            line += 1
                        last_mid = mid
                    cur += ch
                    boxes.append(box)
                if cur:
                    words.append((cur, geo.union(boxes), line))
                tp.close()
                return words
            finally:
                page.close()


class ImageSource:
    kind = "image"

    def __init__(self, image_bytes: bytes, default_dpi: int):
        try:
            img = Image.open(io.BytesIO(image_bytes))
            self._frames = []
            for i in range(getattr(img, "n_frames", 1)):
                img.seek(i)
                self._frames.append(img.convert("RGB").copy())
        except Exception as exc:
            raise ExtractionError("unreadable_image", f"cannot decode image: {type(exc).__name__}: {exc}") from exc
        dpi = img.info.get("dpi")
        try:
            self._dpi = round(float(dpi[0])) if dpi and float(dpi[0]) >= 50 else default_dpi
        except (TypeError, ValueError, IndexError):
            self._dpi = default_dpi
        self.page_count = len(self._frames)
        self.info = [
            {"width_pt": f.size[0] * 72.0 / self._dpi, "height_pt": f.size[1] * 72.0 / self._dpi, "pdf_rotation": 0}
            for f in self._frames
        ]

    def page_dpi(self, page_no: int) -> int:
        return self._dpi

    def render(self, page_no: int) -> Image.Image:
        return self._frames[page_no - 1]

    def native_words(self, page_no: int) -> list:
        return []


def ink_fraction(img: Image.Image) -> float:
    import numpy as np

    small = img.convert("L").resize((max(1, img.size[0] // 4), max(1, img.size[1] // 4)))
    return float((np.asarray(small) < 235).mean())


# --------------------------------------------------------------------------------------------
# one page
# --------------------------------------------------------------------------------------------
_LABEL = re.compile(r"^(?:\d{1,4}|[ivxlcdm]{1,7})$", re.IGNORECASE)


def _png(img: Image.Image, dpi: int) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", dpi=(dpi, dpi), compress_level=3)
    return buf.getvalue()


def _scale_alts(words: Iterable[Word]) -> dict[str, dict[str, str]]:
    return {w.text: dict(w.alts) for w in words if w.alts}


def _apply(atom: Unit | Cell, rec: Reconciled, raw: dict[str, list[str] | None], primary: str, words: list[Word]) -> None:
    atom.readings = {e: " ".join(t) for e, t in raw.items() if t is not None}
    alts = _scale_alts(words)
    if alts:
        atom.readings[f"{primary}_scales"] = alts
    disputed = [w.text for w in words if w.disputed]
    uncertain, note = rec.uncertain, rec.note
    if disputed and not rec.confirmations:
        uncertain = True
        extra = "the primary reader disagreed with itself across scales on: " + ", ".join(repr(x) for x in disputed[:8])
        note = f"{note}; {extra}" if note else extra
    atom.uncertain = bool(uncertain)
    atom.note = note
    readers = sum(1 for t in raw.values() if t is not None)
    if readers > 1:  # how many readers' full reading equals the final text
        atom.readings["_support"] = f"{rec.confirmations + (1 if rec.verified or joined_key(raw[primary] or []) == joined_key(rec.tokens) else 0)}/{readers}"
    pair = atom.meta.get("pair") if isinstance(atom, Unit) else None
    if pair and len(rec.tokens) == len(tokens(atom.text)):
        n = len(tokens(pair["value"]))
        pair["value"], pair["label"] = " ".join(rec.tokens[:n]), " ".join(rec.tokens[n:])
        atom.text = f"{pair['value']}\n{pair['label']}"
    else:
        if pair:
            atom.meta.pop("pair", None)
        atom.text = rec.text
    if isinstance(atom, Unit):
        confs = [w.conf for w in words]
        base = statistics.fmean(confs) if confs else 0.5
        atom.confidence = round(min(1.0, base) * (1.0 if not atom.uncertain else 0.5), 3)


def process_page(source, page_no: int, options: ExtractOptions) -> PageExtraction:
    """Extract one page. Never raises for page-level problems: they become status 'failed'."""
    info = source.info[page_no - 1]
    page = PageExtraction(
        page_no=page_no, width_pt=info["width_pt"], height_pt=info["height_pt"], pdf_rotation=info["pdf_rotation"]
    )
    t_start = time.monotonic()
    try:
        _process(source, page_no, options, page)
    except Exception as exc:  # noqa: BLE001 - a page must fail loudly, not take the run down
        page.status = "failed"
        page.failure_reason = f"{type(exc).__name__}: {exc}"
        page.failures.append(("page_failed", page.failure_reason))
        page.units = []
    page.meta.setdefault("timings_ms", {})["total"] = int((time.monotonic() - t_start) * 1000)
    return page


def _process(source, page_no: int, options: ExtractOptions, page: PageExtraction) -> None:
    from .docling_engine import analyze_layout

    timings: dict[str, int] = {}
    t = time.monotonic()
    dpi = source.page_dpi(page_no)
    img = source.render(page_no)
    page.dpi = dpi
    page.width_pt, page.height_pt = img.size[0] * 72.0 / dpi, img.size[1] * 72.0 / dpi
    page.image_png = _png(img, dpi)
    page.image_sha256 = hashlib.sha256(page.image_png).hexdigest()
    ink = ink_fraction(img)
    timings["render"] = int((time.monotonic() - t) * 1000)

    read = ocr.read_page(img, dpi, second_reader=options.second_reader)
    rotation = read.content_rotation
    page.content_rotation = rotation
    w_pt, h_pt = page.width_pt, page.height_pt

    native = source.native_words(page_no)
    if len(native) >= 3:
        primary = "native_text"
        words = [
            Word(text, box, geo.box_to_upright(box, w_pt, h_pt, rotation), 1.0, primary, line, 0, i)
            for i, (text, box, line) in enumerate(native)
        ]
        second_engine, second_words = read.primary_engine, read.words
    else:
        primary, words = read.primary_engine, read.words
        second_engine, second_words = read.second_engine, read.second_words
    page.words = words
    meta = page.meta
    meta.update(
        {
            "engines": [e for e in (primary, second_engine) if e],
            "primary_engine": primary,
            "second_engine": second_engine,
            "ink_fraction": round(ink, 5),
            "ocr": read.stats,
            "word_counts": {primary: len(words), **({second_engine: len(second_words)} if second_engine else {})},
        }
    )

    options.resolve_llm()
    llm = options.llm if options.vlm_pages != "none" else None
    upright = ocr.rotate_upright(img, rotation)

    if not words and not second_words:
        if ink < BLANK_INK_THRESHOLD:
            page.status = "blank"
            meta["blank_proof"] = {"ink_fraction": round(ink, 5), "readers_returned_nothing": meta["engines"]}
            meta["timings_ms"] = timings
            return
        # ink but no text from any OCR reader: only a visual reader can tell decoration from content
        if llm is None:
            page.status = "failed"
            page.failure_reason = (
                f"page has ink ({ink:.2%} of pixels) but no reader returned text, and no vision LLM "
                "is available to confirm that it carries no text"
            )
            page.failures.append(("unread_page", page.failure_reason))
            meta["timings_ms"] = timings
            return

    t = time.monotonic()
    items = analyze_layout(upright, dpi, words) if words else []
    timings["layout"] = int((time.monotonic() - t) * 1000)

    def to_displayed(ubox):
        return geo.box_to_displayed(ubox, w_pt, h_pt, rotation)

    built = build.build_units(items, words, to_displayed=to_displayed)
    build.merge_same_line(built)
    units = built.units
    by_idx = {w.idx: w for w in words}

    # ---- second reader: place each of its words on the unit / cell it falls in
    unit_second: dict[int, list[Word]] = {}
    cell_second: dict[tuple[int, int], list[Word]] = {}
    loose_second: list[Word] = []
    table_units = [i for i, u in enumerate(units) if u.table is not None]
    text_units = [i for i, u in enumerate(units) if u.table is None and u.kind != "figure" and i in built.uboxes]
    cell_pos = {i: {(c.row, c.col): n for n, c in enumerate(units[i].table.cells)} for i in table_units}
    cover = {i: units[i].table.grid() for i in table_units}
    for sw in second_words:
        cx, cy = geo.center(sw.ubox)
        hit = [i for i in table_units if geo.contains_point(built.uboxes[i], cx, cy, 1.5)]
        if hit:
            ui = min(hit, key=lambda i: geo.area(built.uboxes[i]))
            pos = built.geoms[ui].locate(sw.ubox)
            cell = cover[ui][pos[0]][pos[1]] if pos and pos[0] < len(cover[ui]) and pos[1] < len(cover[ui][0]) else None
            if cell is not None:
                cell_second.setdefault((ui, cell_pos[ui][(cell.row, cell.col)]), []).append(sw)
                continue
        hit = [i for i in text_units if geo.contains_point(built.uboxes[i], cx, cy, 1.5)]
        if hit:
            unit_second.setdefault(min(hit, key=lambda i: geo.area(built.uboxes[i])), []).append(sw)
        else:
            loose_second.append(sw)

    def raw_readings(vres: vlm.VlmAlignment | None):
        for ui, u in enumerate(units):
            if u.kind == "figure":
                continue
            if u.table is not None:
                for ci, c in enumerate(u.table.cells):
                    raw: dict[str, list[str] | None] = {primary: tokens(c.text0)}  # type: ignore[attr-defined]
                    if second_engine:
                        raw[second_engine] = [w.text for w in build.ordered(cell_second.get((ui, ci), []))]
                    if vres is not None:
                        raw["vlm"] = vres.cell_tokens.get((ui, ci))
                    yield ui, ci, c, raw
            else:
                raw = {primary: tokens(u.text0)}  # type: ignore[attr-defined]
                if second_engine:
                    raw[second_engine] = [w.text for w in build.ordered(unit_second.get(ui, []))]
                if vres is not None:
                    raw["vlm"] = vres.unit_tokens.get(ui)
                yield ui, None, u, raw

    for u in units:
        u.text0 = u.text  # type: ignore[attr-defined]
        if u.table is not None:
            for c in u.table.cells:
                c.text0 = c.text  # type: ignore[attr-defined]

    def run_reconcile(vres: vlm.VlmAlignment | None) -> dict:
        stats = Counter()
        for ui, ci, atom, raw in raw_readings(vres):
            # text scattered over a chart is aligned to the VLM reading by position unless the unit
            # was paired with a VLM figure item by content; a positional pairing may flag a
            # difference but must not decide the text
            positional = units[ui].kind == "chart_text" and (vres is None or ui not in vres.item_matched)
            rec = reconcile(
                raw, primary=primary,
                # empty cells may be filled from another reader only where the grid is trustworthy
                allow_single_reader_fill=ci is not None and not units[ui].table.meta.get("structure"),  # type: ignore[union-attr]
                surface_priority=() if positional else ("vlm",), tiebreak=() if positional else ("vlm",),
            )  # fmt: skip
            ws = [by_idx[i] for i in atom.word_idx if i in by_idx]
            _apply(atom, rec, raw, primary, ws)
            stats["atoms"] += 1
            stats["verified"] += int(rec.verified)
            stats["uncertain"] += int(atom.uncertain)
            stats["numeric_disagreements"] += sum(
                1 for d in rec.differing if any(isinstance(v, str) and is_critical(v) for v in d.values())
            )
        return dict(stats)

    pre = run_reconcile(None)
    meta["ocr_agreement"] = {
        **pre,
        "agreement_rate": round(pre.get("verified", 0) / pre["atoms"], 4) if pre.get("atoms") else None,
    }
    plausible_loose = [
        w.text for w in loose_second if w.conf >= 0.75 and sum(ch.isalnum() for ch in w.text) >= 3
    ]
    meta["second_reader_only"] = {"words": len(loose_second), "plausible": plausible_loose[:60]}

    # ---- vision LLM (additional independent reader)
    reasons: list[str] = []
    if options.vlm_pages == "all":
        reasons.append("all")
    elif options.vlm_pages == "auto":
        if any(u.table is not None for u in units):
            reasons.append("table")
        if any(u.kind in ("figure", "chart_text") for u in units):
            reasons.append("figure")
        if rotation != 0 or len(read.stats.get("passes", [])) > 1:
            reasons.append("rotated")
        if pre.get("uncertain", 0) > 0:
            reasons.append("ocr_disagreement")
        if len(plausible_loose) >= 3 or any(is_critical(x) for x in plausible_loose):
            reasons.append("second_reader_only_text")
        if not words:
            reasons.append("no_ocr_text")
    meta["vlm"] = {"mode": options.vlm_pages, "reasons": reasons, "used": False}
    vres = None
    if reasons and llm is None:
        meta["vlm"]["unavailable"] = "no LLM provider configured: OCR-only readings"
    elif reasons:
        t = time.monotonic()
        try:
            reading, call = vlm.read_page(llm, upright, dpi)
            vres = vlm.align(units, reading)
            meta["vlm"].update({"used": True, "call": call, "alignment": vres.stats, "tables": vres.table_modes})
        except Exception as exc:  # noqa: BLE001 - LLM failure degrades to OCR-only, visibly
            meta["vlm"]["error"] = f"{type(exc).__name__}: {exc}"
            page.failures.append(("vlm_failed", f"vision LLM reading failed, OCR-only readings kept: {exc}"))
        timings["vlm"] = int((time.monotonic() - t) * 1000)

    if vres is not None:
        post = run_reconcile(vres)
        meta["reconciled"] = post
        figures = [i for i, u in enumerate(units) if u.kind == "figure"]
        for n, fi in enumerate(figures):
            if n < len(vres.figure_readings):
                units[fi].readings["vlm"] = vres.figure_readings[n]
        for extra in vres.extra:
            kind = {"figure": "chart_text", "page_footer": "page_footer", "page_header": "page_header"}.get(
                extra["type"], "other"
            )
            parent = figures[0] if kind == "chart_text" and len(figures) == 1 else None
            units.append(
                Unit(
                    kind=kind, text=extra["text"], bbox=None, parent=parent, readings={"vlm": extra["text"]},
                    confidence=0.3, uncertain=True,
                    note="read only by the vision LLM: no OCR reading and no location on the page",
                    meta={"vlm_only": True, "vlm_block_type": extra["type"]},
                )
            )  # fmt: skip
        if vres.stats.get("unreadable"):
            page.failures.append(("vlm_unreadable", "vision LLM could not read: " + " | ".join(vres.stats["unreadable"])))

    if not units and not words:
        # ink, no OCR text, and the visual reader found nothing either: a graphic without text
        if vres is not None:
            units.append(Unit(kind="figure", text="", bbox=(0.0, 0.0, w_pt, h_pt), readings={"vlm": ""},
                              meta={"no_text": True}))  # fmt: skip
            meta["no_text_proof"] = {"ink_fraction": round(ink, 5), "ocr_readers": meta["engines"], "vlm": "no text"}
        else:
            page.status = "failed"
            page.failure_reason = "page has ink but no reader returned text and the vision LLM reading failed"
            page.failures.append(("unread_page", page.failure_reason))

    # ---- cells filled without a primary word take their box from the other reader's words
    for ui in table_units:
        for ci, c in enumerate(units[ui].table.cells):
            if c.bbox is None and c.text.strip() and cell_second.get((ui, ci)):
                c.bbox = geo.union([w.bbox for w in cell_second[(ui, ci)]])

    # ---- table semantics (after reconciliation, so labels and values use the final text)
    for ui in table_units:
        u = units[ui]
        table = u.table
        title, context = _table_context(units, ui)
        table.title = title
        header_note = None
        if vres is not None and vres.table_cols_identical.get(ui) and not table.meta.get("structure"):
            # cross-check the ARRANGEMENT of the column headers (which word sits in which header
            # cell) against the vision LLM's rows; the body was compared cell by cell above
            hr = tables.detect_header_rows(table)
            first_body = vres.table_rowmap[ui].get(hr)
            vrows = vres.table_rows.get(ui) or []
            if hr and first_body == hr and not build.header_agrees(table, hr, vrows[:hr]):
                if build.rearrange_header(table, hr, vrows[:hr], by_idx, primary):
                    table.meta["header_source"] = "ocr_words_arranged_as_read_by_vlm"
                else:
                    table.meta["header_source"] = "structure_model_disagrees_with_vlm"
                    header_note = (
                        "the column headers are arranged differently by the table-structure model and by the "
                        "vision LLM (see readings.vlm_header); column labels unverified"
                    )
                    for c in table.cells:
                        if c.row < hr:
                            c.uncertain = True
                            c.readings.setdefault("_note", header_note)
        tables.annotate(table, context_texts=tuple(context))
        table.meta["engines"] = meta["engines"] + (["vlm"] if vres is not None else [])
        if vres is not None:
            table.meta["vlm_alignment"] = vres.table_modes.get(ui)
        n_unc = sum(1 for c in table.cells if c.uncertain)
        table.meta["uncertain_cells"] = n_unc
        u.text = table.markdown
        u.readings = {"cells": len(table.cells), "uncertain_cells": n_unc, "engines": table.meta["engines"]}
        # units.uncertain on a table means the STRUCTURE is in doubt (set below); doubts about single
        # cells live in table_cells.uncertain and are counted in the note and in readings
        u.uncertain = False
        u.note = f"{n_unc} of {len(table.cells)} cells uncertain (see table_cells)" if n_unc else None
        u.confidence = round(1.0 - n_unc / max(1, len(table.cells)), 3)
        if table.meta.get("header_source"):
            u.readings["header_source"] = table.meta["header_source"]
        if header_note:
            u.readings["vlm_header"] = (vres.table_rows.get(ui) or [])[: table.header_rows] if vres is not None else None
            u.uncertain = True
            u.note = f"{u.note}; {header_note}" if u.note else header_note
        if table.meta.get("structure") == "rebuilt_from_word_positions":
            msg = (
                "the table-structure model failed on this table; rows and columns were rebuilt from word positions "
                "(no spans, header rows unverified)"
            )
            u.readings["structure"] = table.meta["structure"]
            if vres is not None and ui in vres.table_rows:
                u.readings["vlm_rows"] = vres.table_rows[ui]  # the vision LLM's own row/cell reading, for review
            page.failures.append(("table_structure_rebuilt", f"table {sum(1 for x in units[: ui + 1] if x.table)}: {msg}"))
            u.uncertain = True
            u.note = f"{u.note}; {msg}" if u.note else msg
        check = table.meta.get("column_check")
        if check:
            u.readings["column_check"] = check
            if check == "inconsistent":
                msg = "the table-structure model's column order contradicts the cell positions; column assignment unreliable"
                page.failures.append(("table_structure_inconsistent", f"table {sum(1 for x in units[: ui + 1] if x.table)}: {msg}"))
            else:
                msg = "column indexes of the table-structure model contradicted the cell positions and were rebuilt from geometry"
            u.uncertain = True
            u.note = f"{u.note}; {msg}" if u.note else msg

    # ---- figure units summarise their children (the children own the words)
    for fi, fu in enumerate(units):
        if fu.kind == "figure":
            kids = [k for k in units if k.parent == fi and k.kind == "chart_text"]
            lines = []
            for k in kids:
                pair = k.meta.get("pair")
                lines.append(f"{pair['value']} - {pair['label']}" if pair else k.text)
            # the child chart_text units own the words; the figure unit itself carries no text of
            # its own (so no word is stored twice) and keeps the joined view in its readings
            fu.text = ""
            fu.uncertain = any(k.uncertain for k in kids)
            if fu.uncertain:
                fu.note = "contains uncertain text (see child units)"
            unpromoted = vres.stats.get("figure_items_not_promoted", 0) if vres is not None else 0
            if unpromoted:
                msg = (
                    f"the vision LLM lists {unpromoted} figure item(s) with words OCR did not read; they may be "
                    "printed text or the model's own description, so they are kept in readings.vlm only"
                )
                fu.uncertain = True
                fu.note = f"{fu.note}; {msg}" if fu.note else msg
            fu.readings["_children_text"] = "\n".join(lines)
            fu.readings["_children"] = len(kids)

    # ---- conservation: every primary word must be owned by exactly one unit or cell
    owned: Counter[int] = Counter()
    for u in units:
        if u.table is not None:
            for c in u.table.cells:
                owned.update(c.word_idx)
        else:
            owned.update(u.word_idx)
    missing = [w for w in words if owned[w.idx] == 0]
    dupes = [w for w in words if owned[w.idx] > 1]
    for w in missing:
        page.failures.append(
            ("unassigned_text", f"word not assigned to any unit: {w.text!r} at {geo.rounded(w.bbox)}")
        )
    if dupes:
        page.failures.append(("duplicated_text", f"{len(dupes)} words owned by more than one unit: "
                              + ", ".join(repr(w.text) for w in dupes[:10])))  # fmt: skip
    meta["conservation"] = {"primary_words": len(words), "assigned": len(words) - len(missing),
                            "unassigned": len(missing), "duplicated": len(dupes)}  # fmt: skip

    # ---- printed page label candidates (decided across pages in finalize_pages)
    cands = []
    for u in units:
        if u.kind in ("page_footer", "page_header") or (u.kind in ("other", "paragraph") and len(u.text) <= 6):
            for tok in tokens(u.text):
                if not _LABEL.match(tok):
                    continue
                if u.bbox is None:  # furniture the vision LLM read but OCR did not locate
                    if u.kind in ("page_footer", "page_header"):
                        cands.append({"label": tok, "kind": u.kind, "edge_pt": None, "vlm_only": True})
                    continue
                edge = min(u.bbox[1], h_pt - u.bbox[3], u.bbox[0], w_pt - u.bbox[2])
                if edge <= 0.12 * max(w_pt, h_pt):
                    cands.append({"label": tok, "kind": u.kind, "edge_pt": round(edge, 1)})
    meta["label_candidates"] = cands

    for u in units:
        u.__dict__.pop("text0", None)
        if u.table is not None:
            for c in u.table.cells:
                c.__dict__.pop("text0", None)
    page.units = units
    meta["uncertain_units"] = sum(1 for u in units if u.uncertain)
    meta["uncertain_cells"] = sum(1 for u in units if u.table for c in u.table.cells if c.uncertain)
    meta["unit_kinds"] = dict(Counter(u.kind for u in units))
    meta["timings_ms"] = timings


def _table_context(units: list[Unit], ui: int) -> tuple[str | None, list[str]]:
    """Title of a table (its caption, else the nearest heading/caption/short line above it) and
    nearby short texts in which a unit scale may be printed."""
    for u in units:
        if u.parent == ui and u.kind == "caption":
            return u.text, [u.text]
    title, context = None, []
    for k in range(ui - 1, max(-1, ui - 5), -1):
        u = units[k]
        if u.kind in ("page_header", "page_footer"):
            continue
        if u.table is not None or u.kind in ("figure", "chart_text"):
            break
        if len(u.text) <= 200:
            context.append(u.text)
        if title is None and u.kind in ("heading", "caption") or title is None and u.kind in ("paragraph", "other") and len(u.text) <= 150 and k == ui - 1:
            title = u.text
        elif u.kind == "paragraph" and len(u.text) > 200:
            break
    return title, context


# --------------------------------------------------------------------------------------------
# document level
# --------------------------------------------------------------------------------------------
def _roman(s: str) -> int | None:
    vals = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}
    total, prev = 0, 0
    for ch in reversed(s.lower()):
        v = vals.get(ch)
        if v is None:
            return None
        total += -v if v < prev else v
        prev = max(prev, v)
    return total or None


def finalize_pages(pages: list[PageExtraction], table_id_of: Callable | None = None) -> dict:
    """Cross-page work. Safe to call repeatedly on the same objects."""
    pages = sorted(pages, key=lambda p: p.page_no)
    # ---- printed labels: the arabic label whose offset to the physical number is the commonest
    offsets: Counter[int] = Counter()
    for p in pages:
        for c in p.meta.get("label_candidates", []):
            if c["label"].isdigit():
                offsets[p.page_no - int(c["label"])] += 1
    common = offsets.most_common(1)[0][0] if offsets else None
    for p in pages:
        cands = p.meta.get("label_candidates", [])
        pick = None
        for c in cands:
            if c["label"].isdigit() and common is not None and p.page_no - int(c["label"]) == common:
                pick = c["label"]
                break
        if pick is None:
            furniture = [c for c in cands if c["kind"] in ("page_footer", "page_header")]
            romans = [c for c in furniture if not c["label"].isdigit() and _roman(c["label"])]
            if len(furniture) == 1:
                pick = furniture[0]["label"]
            elif romans:
                pick = romans[0]["label"]
        p.printed_label = pick

    # ---- heading levels from type size (largest = level 1), clustered across the document
    sizes = sorted({u.meta["font_pt"] for p in pages for u in p.units if u.kind == "heading" and "font_pt" in u.meta},
                   reverse=True)  # fmt: skip
    clusters: list[list[float]] = []
    for s in sizes:
        if clusters and s >= 0.88 * clusters[-1][0]:
            clusters[-1].append(s)
        else:
            clusters.append([s])
    level_of = {s: min(n + 1, 6) for n, cl in enumerate(clusters) for s in cl}
    # ---- section paths
    stack: list[tuple[int, str]] = []
    for p in pages:
        for u in p.units:
            if u.kind == "heading":
                level = level_of.get(u.meta.get("font_pt"), 3)
                u.heading_level = level
                while stack and stack[-1][0] >= level:
                    stack.pop()
                u.section_path = [t for _, t in stack]
                stack.append((level, u.text))
            elif u.kind in ("page_header", "page_footer"):
                u.section_path = []
            else:
                u.section_path = [t for _, t in stack]
    # ---- tables continuing across pages
    def default_id(p: PageExtraction, t) -> str:
        return f"p{p.page_no:04d}:t{p.tables.index(t) + 1:02d}"

    links = tables.link_continuations(pages, table_id_of or default_id)
    for p in pages:
        for u in p.units:
            if u.table is not None:
                u.text = u.table.markdown
    return {"label_offset": common, "heading_sizes": [c[0] for c in clusters], "linked_tables": links}


@dataclass
class DocumentExtraction:
    pages: list[PageExtraction]
    summary: dict = field(default_factory=dict)


def run_pages(
    source,
    page_nos: list[int],
    options: ExtractOptions,
    on_page: Callable[[PageExtraction], None] | None = None,
) -> list[PageExtraction]:
    """Process pages in a bounded thread pool; `on_page` is called (in the caller's thread) as
    each page completes."""
    out: list[PageExtraction] = []
    if not page_nos:
        return out
    options.resolve_llm()
    with ThreadPoolExecutor(max_workers=max(1, min(options.workers, len(page_nos)))) as pool:
        futures = [pool.submit(process_page, source, n, options) for n in page_nos]
        for fut in as_completed(futures):
            page = fut.result()
            out.append(page)
            if on_page is not None:
                on_page(page)
    return sorted(out, key=lambda p: p.page_no)


def extract_pdf(
    pdf_bytes: bytes, *, pages: list[int] | None = None, options: ExtractOptions | None = None
) -> list[PageExtraction]:
    """DB-free core for PDFs. Raises ExtractionError if the file cannot be opened/enumerated."""
    options = options or ExtractOptions.from_env()
    source = PdfSource(pdf_bytes, options.dpi)
    wanted = _check_pages(pages, source.page_count)
    result = run_pages(source, wanted, options)
    finalize_pages(result)
    return result


def extract_image(image_bytes: bytes, *, options: ExtractOptions | None = None) -> list[PageExtraction]:
    options = options or ExtractOptions.from_env()
    source = ImageSource(image_bytes, options.dpi)
    result = run_pages(source, list(range(1, source.page_count + 1)), options)
    finalize_pages(result)
    return result


def _check_pages(pages: list[int] | None, page_count: int) -> list[int]:
    if pages is None:
        return list(range(1, page_count + 1))
    bad = [p for p in pages if not 1 <= p <= page_count]
    if bad:
        raise ExtractionError("missing_page", f"requested pages {bad} do not exist (document has {page_count} pages)")
    return sorted(set(pages))
