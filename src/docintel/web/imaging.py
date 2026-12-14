"""Page images for the viewer and citation crops. Images are read from the data directory only,
through the path recorded in `pages.image_path`; bbox values are PDF points (top-left origin) and
are converted with pixel = point * dpi / 72."""

from __future__ import annotations

import io
from functools import lru_cache
from pathlib import Path

from ..config import get_settings


def resolve_image(image_path: str | None) -> Path | None:
    """The stored page image, or None if it is not recorded, missing, or outside the data dir."""
    if not image_path:
        return None
    data_dir = get_settings().data_dir
    try:
        path = (data_dir / image_path).resolve()
        path.relative_to(data_dir)
    except (ValueError, OSError):
        return None
    return path if path.is_file() else None


@lru_cache(maxsize=512)
def _size(path: str, mtime: float) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as im:
        return im.size


def image_size(path: Path) -> tuple[int, int] | None:
    try:
        return _size(str(path), path.stat().st_mtime)
    except Exception:  # noqa: BLE001 - an unreadable image is reported by the caller
        return None


@lru_cache(maxsize=48)
def _scaled(path: str, mtime: float, width: int) -> bytes:
    from PIL import Image

    with Image.open(path) as im:
        im = im.convert("RGB")
        if im.width > width:
            im = im.resize((width, max(1, round(im.height * width / im.width))), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=86)
        return buf.getvalue()


def scaled_jpeg(path: Path, width: int) -> bytes:
    width = max(200, min(int(width), 3000))
    return _scaled(str(path), path.stat().st_mtime, width)


@lru_cache(maxsize=256)
def _crop(path: str, mtime: float, bbox: tuple[float, float, float, float], dpi: int, margin: float, max_width: int) -> bytes:
    from PIL import Image, ImageDraw

    scale = dpi / 72.0
    with Image.open(path) as im:
        im = im.convert("RGB")
        x0, y0, x1, y1 = (v * scale for v in bbox)
        m = margin * scale
        left, top = max(0, int(x0 - m)), max(0, int(y0 - m))
        right, bottom = min(im.width, int(x1 + m) + 1), min(im.height, int(y1 + m) + 1)
        if right - left < 2 or bottom - top < 2:
            raise ValueError("bbox is outside the page image")
        crop = im.crop((left, top, right, bottom))
        draw = ImageDraw.Draw(crop)
        line = max(2, round(scale * 0.9))
        draw.rectangle(
            (x0 - left - line, y0 - top - line, x1 - left + line, y1 - top + line), outline=(214, 40, 40), width=line
        )
        if crop.width > max_width:
            crop = crop.resize((max_width, max(1, round(crop.height * max_width / crop.width))), Image.LANCZOS)
        buf = io.BytesIO()
        crop.save(buf, "PNG", optimize=False)
        return buf.getvalue()


def crop_png(path: Path, bbox: list[float], dpi: int | None, *, margin: float = 14.0, max_width: int = 900) -> bytes:
    """Cut `bbox` (PDF points) out of the page image with a margin and outline the box."""
    dpi = int(dpi or get_settings().render_dpi)
    margin = max(0.0, min(float(margin), 200.0))
    max_width = max(100, min(int(max_width), 2400))
    return _crop(str(path), path.stat().st_mtime, tuple(round(float(v), 2) for v in bbox), dpi, margin, max_width)  # type: ignore[arg-type]
