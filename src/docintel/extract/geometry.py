"""Coordinate helpers. Convention used everywhere:

* "displayed" = the page as rendered (the PDF /Rotate is already applied by the renderer),
  origin top-left, x right, y down.
* "upright"   = the displayed page turned clockwise by `content_rotation` degrees so that the
  dominant text reads left-to-right.

Stored bboxes are always displayed-page PDF points, so they can be drawn on the stored page image.
"""

from __future__ import annotations

from collections.abc import Iterable

BBox = tuple[float, float, float, float]


def norm_rotation(deg: float) -> int:
    return round(deg / 90.0) * 90 % 360


def upright_size(width: float, height: float, rotation: int) -> tuple[float, float]:
    return (height, width) if rotation in (90, 270) else (width, height)


def point_to_upright(x: float, y: float, width: float, height: float, rotation: int) -> tuple[float, float]:
    """Displayed point -> upright point, for a displayed page of width x height."""
    if rotation == 0:
        return x, y
    if rotation == 90:
        return height - y, x
    if rotation == 180:
        return width - x, height - y
    if rotation == 270:
        return y, width - x
    raise ValueError(f"rotation must be 0/90/180/270, got {rotation}")


def point_to_displayed(u: float, v: float, width: float, height: float, rotation: int) -> tuple[float, float]:
    """Upright point -> displayed point (`width`/`height` are those of the DISPLAYED page)."""
    if rotation == 0:
        return u, v
    if rotation == 90:
        return v, height - u
    if rotation == 180:
        return width - u, height - v
    if rotation == 270:
        return width - v, u
    raise ValueError(f"rotation must be 0/90/180/270, got {rotation}")


def _box(points: Iterable[tuple[float, float]]) -> BBox:
    xs, ys = zip(*points, strict=True)
    return (min(xs), min(ys), max(xs), max(ys))


def box_to_upright(b: BBox, width: float, height: float, rotation: int) -> BBox:
    return _box(
        [point_to_upright(b[0], b[1], width, height, rotation), point_to_upright(b[2], b[3], width, height, rotation)]
    )


def box_to_displayed(b: BBox, width: float, height: float, rotation: int) -> BBox:
    return _box(
        [
            point_to_displayed(b[0], b[1], width, height, rotation),
            point_to_displayed(b[2], b[3], width, height, rotation),
        ]
    )


def union(boxes: Iterable[BBox]) -> BBox | None:
    boxes = list(boxes)
    if not boxes:
        return None
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def area(b: BBox) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def intersection(a: BBox, b: BBox) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def coverage(inner: BBox, outer: BBox) -> float:
    """Fraction of `inner` that lies inside `outer`."""
    a = area(inner)
    return intersection(inner, outer) / a if a > 0 else 0.0


def center(b: BBox) -> tuple[float, float]:
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def contains_point(b: BBox, x: float, y: float, pad: float = 0.0) -> bool:
    return b[0] - pad <= x <= b[2] + pad and b[1] - pad <= y <= b[3] + pad


def rounded(b: BBox | None, nd: int = 2) -> list[float] | None:
    return None if b is None else [round(float(v), nd) for v in b]
