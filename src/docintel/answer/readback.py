"""Visual readback: crop the cited region from the stored page image and ask the vision model to
read it, WITHOUT telling it the expected value. A disagreement fails the claim.

Cells: the crop covers the cell together with its row label and its column headers, and the cell
is outlined, so the model can see which row and column it is reading. Text units: the unit's box.
Pages whose content is rotated are turned upright before they are sent. All targets of one answer
are sent in as few calls as possible.
"""

from __future__ import annotations

import io
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import db
from ..config import get_settings
from ..llm import LLM, LLMError
from .calc import numbers_in, parse_printed, squash
from .verify import check

MAX_SIDE = 1568
BATCH = 10

READBACK_SYSTEM = (
    "You transcribe text from cropped images of a scanned document. Report exactly what is printed: keep digits, "
    "commas, decimal points, minus signs, parentheses, currency and percent signs as printed. Never correct, "
    "compute, round or guess. If the marked region is empty or unreadable, say so with readable=false."
)

READBACK_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["readings"],
    "properties": {
        "readings": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["image", "text", "readable"],
                "properties": {
                    "image": {"type": "integer", "description": "1-based index of the image"},
                    "text": {"type": "string", "description": "exact transcription"},
                    "readable": {"type": "boolean"},
                },
            },
        }
    },
}


@dataclass
class Target:
    key: str  # cell_id or unit_id
    kind: str  # cell | unit
    page_id: str
    focus: list[float]  # box to outline (cell) / transcribe (unit), PDF points
    region: list[float]  # box to crop
    expected: list[str]  # stored text(s) the reading is compared with - never sent to the model


def _union(boxes: list[list[float]]) -> list[float]:
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def cell_target(conn: sqlite3.Connection, cell_id: str) -> Target | None:
    c = conn.execute(
        "SELECT c.*, t.page_id FROM table_cells c JOIN tables t USING (table_id) WHERE c.cell_id = ?", (cell_id,)).fetchone()  # fmt: skip
    box = db.unj(c["bbox"]) if c else None
    if not c or not box:
        return None
    boxes = [box]
    for o in conn.execute(
        "SELECT bbox FROM table_cells WHERE table_id = ? AND bbox IS NOT NULL AND ((row_idx = ? AND is_row_header = 1)"
        " OR (is_col_header = 1 AND col_idx <= ? AND col_idx + col_span > ?))",
        (c["table_id"], c["row_idx"], c["col_idx"], c["col_idx"]),
    ):
        boxes.append(db.unj(o["bbox"]))
    return Target(cell_id, "cell", c["page_id"], box, _union(boxes), [c["text"]])


def unit_target(conn: sqlite3.Connection, unit_id: str) -> Target | None:
    u = conn.execute("SELECT page_id, bbox, text, parent_unit_id FROM units WHERE unit_id = ?", (unit_id,)).fetchone()
    box = db.unj(u["bbox"]) if u else None
    if u and not box and u["parent_unit_id"]:  # a label with no location of its own: read its figure / parent region
        parent = conn.execute("SELECT bbox FROM units WHERE unit_id = ?", (u["parent_unit_id"],)).fetchone()
        box = db.unj(parent["bbox"]) if parent else None
    if not u or not box or not u["page_id"]:
        return None
    return Target(unit_id, "unit", u["page_id"], box, box, [u["text"]])


def render_crop(conn: sqlite3.Connection, target: Target, *, data_dir: Path | None = None) -> bytes | None:
    """PNG of the target region (upright), the focus box outlined in red for cells."""
    from PIL import Image, ImageDraw

    p = conn.execute("SELECT image_path, dpi, width_pt, content_rotation FROM pages WHERE page_id = ?", (target.page_id,)).fetchone()
    if not p or not p["image_path"]:
        return None
    path = (data_dir or get_settings().data_dir) / p["image_path"]
    if not path.exists():
        return None
    with Image.open(path) as im:
        im = im.convert("RGB")
        scale = (p["dpi"] / 72.0) if p["dpi"] else (im.width / p["width_pt"] if p["width_pt"] else 1.0)
        margin = 10 if target.kind == "cell" else 6

        def px(box: list[float], pad: float) -> tuple[int, int, int, int]:
            return (max(0, int((box[0] - pad) * scale)), max(0, int((box[1] - pad) * scale)),
                    min(im.width, int((box[2] + pad) * scale) + 1), min(im.height, int((box[3] + pad) * scale) + 1))  # fmt: skip

        region = px(target.region, margin)
        if region[2] - region[0] < 4 or region[3] - region[1] < 4:
            return None
        if target.kind == "cell":
            draw = ImageDraw.Draw(im)
            draw.rectangle(px(target.focus, 2.5), outline=(230, 0, 0), width=max(2, int(scale * 0.8)))
        crop = im.crop(region)
    rotation = int(p["content_rotation"] or 0) % 360
    if rotation:
        crop = crop.rotate(-rotation, expand=True)  # clockwise degrees needed to make the content upright
    if max(crop.size) > MAX_SIDE:
        f = MAX_SIDE / max(crop.size)
        crop = crop.resize((max(1, int(crop.width * f)), max(1, int(crop.height * f))))
    buf = io.BytesIO()
    crop.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def render_page(conn: sqlite3.Connection, page_id: str, *, max_side: int = MAX_SIDE, data_dir: Path | None = None) -> bytes | None:
    """JPEG of a whole stored page, upright and downscaled - shown to the answering model so that it
    can see how the labels and values of a figure belong together."""
    from PIL import Image

    p = conn.execute("SELECT image_path, content_rotation FROM pages WHERE page_id = ?", (page_id,)).fetchone()
    if not p or not p["image_path"]:
        return None
    path = (data_dir or get_settings().data_dir) / p["image_path"]
    if not path.exists():
        return None
    with Image.open(path) as im:
        im = im.convert("RGB")
        rotation = int(p["content_rotation"] or 0) % 360
        if rotation:
            im = im.rotate(-rotation, expand=True)
        if max(im.size) > max_side:
            f = max_side / max(im.size)
            im = im.resize((max(1, int(im.width * f)), max(1, int(im.height * f))))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def collect_targets(conn: sqlite3.Connection, claims: list[dict[str, Any]], *, include_uncertain: bool = False) -> dict[str, Target]:
    """Regions to read back: every cited cell that carries a claim's value or an operand, every
    text unit from which a numeric value or operand was taken and - with `include_uncertain` -
    every cited unit that extraction flagged as an uncertain reading."""
    out: dict[str, Target] = {}
    for claim in claims:
        if claim["kind"] == "abstention" or claim["verification"]["status"] == "failed":
            continue
        numeric = parse_printed(claim.get("value")) is not None and claim.get("value_from") != "citation_page"
        operand_units = {o.get("unit_id") for o in (claim.get("calculation") or {}).get("operands") or [] if o.get("unit_id")}
        for c in claim["citations"]:
            if not c.get("resolved") or c.get("source") != "pdf":
                continue
            if c.get("cell_id"):
                if c["cell_id"] not in out and (numeric or claim["kind"] == "calculated" or claim.get("value")):
                    t = cell_target(conn, c["cell_id"])
                    if t:
                        out[c["cell_id"]] = t
            elif (c.get("unit_id") and c["unit_id"] not in out
                  and (numeric or c["unit_id"] in operand_units or (include_uncertain and c.get("uncertain")))):
                t = unit_target(conn, c["unit_id"])
                if t:
                    out[c["unit_id"]] = t
    return out


def read_targets(conn: sqlite3.Connection, llm: LLM, targets: dict[str, Target]) -> dict[str, dict[str, Any]]:
    """{key: {"text", "readable"} | {"error"}} - one model call per batch of images."""
    results: dict[str, dict[str, Any]] = {}
    ready: list[tuple[str, Target, bytes]] = []
    for key, t in targets.items():
        png = render_crop(conn, t)
        if png is None:
            results[key] = {"error": "no stored page image or location for this citation"}
        else:
            ready.append((key, t, png))
    for i in range(0, len(ready), BATCH):
        batch = ready[i:i + BATCH]
        lines = []
        for n, (_, t, _) in enumerate(batch, 1):
            lines.append(f"Image {n}: " + ("transcribe ONLY the text inside the red rectangle (one table cell)."
                                           if t.kind == "cell" else "transcribe ALL the text in the image."))  # fmt: skip
        try:
            res = llm.complete(system=READBACK_SYSTEM, prompt="\n".join(lines) + "\nReturn one reading per image.",
                               images=[png for _, _, png in batch], json_schema=READBACK_SCHEMA, max_tokens=4000)  # fmt: skip
        except LLMError as exc:
            for key, _, _ in batch:
                results[key] = {"error": f"readback call failed: {exc}"}
            continue
        by_index = {r.get("image"): r for r in (res.data or {}).get("readings") or []}
        for n, (key, _, _) in enumerate(batch, 1):
            r = by_index.get(n)
            results[key] = {"text": r["text"], "readable": bool(r["readable"])} if r else {"error": "no reading returned"}
    return results


def _agrees_cell(stored: str, reading: str) -> bool:
    a, b = parse_printed(stored), parse_printed(reading)
    if a is not None or b is not None:
        return a is not None and b is not None and a == b  # sign included: "(12)" != "12"
    return squash(stored) == squash(reading)


def apply_readback(claims: list[dict[str, Any]], readings: dict[str, dict[str, Any]]) -> None:
    """Add a `visual_readback` check to each claim that has read-back targets. A reading that
    disagrees with the stored text fails the claim; an unavailable reading is recorded, not failed."""
    for claim in claims:
        notes: list[str] = []
        verdicts: list[bool | None] = []
        value_dec = parse_printed(claim.get("value"))
        for c in claim["citations"]:
            key = c.get("cell_id") or c.get("unit_id")
            r = readings.get(key) if key else None
            if r is None:
                continue
            if "error" in r:
                verdicts.append(None)
                notes.append(f"{key}: {r['error']}")
                continue
            if c.get("cell_id"):
                ok = r["readable"] and _agrees_cell(c.get("stored_text") or "", r["text"])
                notes.append(f"{key}: page image read as {r['text']!r}, stored {c.get('stored_text')!r}")
            else:
                wanted = [abs(value_dec)] if value_dec is not None and claim["kind"] != "calculated" else []
                wanted += [abs(parse_printed(o["value"])) for o in (claim.get("calculation") or {}).get("operands") or []
                           if o.get("unit_id") == key and parse_printed(o.get("value")) is not None]  # fmt: skip
                seen = {abs(n) for n in numbers_in(r["text"])}
                in_quote = {abs(n) for n in numbers_in(c.get("quote"))}
                wanted = [w for w in wanted if w in in_quote or claim["kind"] == "calculated"]
                if not wanted:
                    if c.get("uncertain") and c.get("quote"):
                        same = r["readable"] and squash(c["quote"]) in squash(r["text"])
                        verdicts.append(True if same else None)
                        notes.append(f"{key}: quoted words {'reproduced' if same else 'NOT reproduced'} by the page image reading")
                    continue
                ok = r["readable"] and all(w in seen for w in wanted)
                notes.append(f"{key}: value {'found' if ok else 'NOT found'} in the page image reading")
            verdicts.append(bool(ok))
        if not verdicts:
            continue
        ok_all: bool | None = False if any(v is False for v in verdicts) else (True if any(v is True for v in verdicts) else None)
        claim["verification"]["checks"].append(check("visual_readback", ok_all, "; ".join(notes)))


def confirmed_keys(readings: dict[str, dict[str, Any]], claims: list[dict[str, Any]]) -> set[str]:
    """Cells whose blind page-image reading equals the stored text, and text units whose reading
    contains the claim's quoted words verbatim."""
    out: set[str] = set()
    for claim in claims:
        for c in claim["citations"]:
            key = c.get("cell_id") or c.get("unit_id") or ""
            r = readings.get(key)
            if not r or "error" in r or not r["readable"]:
                continue
            if c.get("cell_id"):
                if _agrees_cell(c.get("stored_text") or "", r["text"]):
                    out.add(key)
            elif c.get("quote") and squash(c["quote"]) in squash(r["text"]):
                out.add(key)
    return out
