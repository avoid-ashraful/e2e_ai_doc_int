"""Template filters and tags. None of them marks stored content safe: every value still goes
through Django's autoescaping."""

from __future__ import annotations

import json
from typing import Any
from urllib.parse import urlencode

from django import template

from ..data import slug as _slug

register = template.Library()

_STATUS_CLASS = {
    # good
    "ok": "good", "complete": "good", "clean": "good", "admitted": "good", "extracted": "good",
    "answered": "good", "verified": "good", "done": "good", "match": "good", "true": "good",
    # needs attention
    "held": "warn", "skipped": "muted", "stopped": "warn", "partially_supported": "warn",
    "unverified": "warn", "received": "muted", "running": "run", "blank": "muted", "abstained": "warn",
    "unsupported": "warn", "not_run": "muted", "uncertain": "warn", "abstention": "warn",
    # bad
    "failed": "bad", "quarantined": "bad", "infected": "bad", "error": "bad", "unscannable": "bad",
    "missing": "bad", "mismatch": "bad", "false": "bad", "stale": "bad",
    # neutral kinds
    "reported": "info", "calculated": "calc", "email": "mail",
}  # fmt: skip


@register.filter
def status_class(value: Any) -> str:
    return _STATUS_CLASS.get(str(value).lower(), "muted")


@register.filter
def label(value: Any) -> str:
    """'partially_supported' -> 'partially supported'; None -> 'not run'."""
    if value is None or value == "":
        return "—"
    return str(value).replace("_", " ")


@register.filter
def ts(value: Any) -> str:
    """ISO-8601 -> 'YYYY-MM-DD HH:MM:SS UTC' (the stored value is shown unchanged if not ISO)."""
    if not value:
        return "—"
    s = str(value)
    if len(s) >= 19 and s[10] == "T":
        tail = s[19:]
        zone = "UTC" if tail.endswith(("+00:00", "Z")) or "+" not in tail and "-" not in tail else tail[-6:]
        return f"{s[:10]} {s[11:19]} {zone}"
    return s


@register.filter
def nbytes(value: Any) -> str:
    try:
        n = float(value)
    except (TypeError, ValueError):
        return "—"
    exact = f"{int(n):,} bytes"
    for unit in ("KB", "MB", "GB"):
        n /= 1024
        if n < 1024 or unit == "GB":
            return f"{n:,.1f} {unit} ({exact})" if int(float(value)) >= 1024 else exact
    return exact


@register.filter
def ms(value: Any) -> str:
    try:
        n = float(value)
    except (TypeError, ValueError):
        return "—"
    if n < 1000:
        return f"{n:.0f} ms"
    if n < 60_000:
        return f"{n / 1000:.1f} s"
    return f"{int(n // 60_000)} min {int(n % 60_000 // 1000)} s"


@register.filter
def short(value: Any, n: int = 12) -> str:
    s = "" if value is None else str(value)
    return s if len(s) <= int(n) else s[: int(n)] + "…"


@register.filter
def tail(value: Any, sep: str = ":") -> str:
    """Last component of a composite id: 'doc_x:p0001:u0003' -> 'u0003'."""
    s = "" if value is None else str(value)
    return s.rsplit(sep, 1)[-1]


@register.filter
def pairs(value: Any) -> list[tuple[str, Any]]:
    """Dict -> [(key, value)] in stored order. Safe for dicts that have a key called 'items'."""
    if not isinstance(value, dict):
        return []
    return [(str(k), v) for k, v in value.items()]


@register.filter
def compact(value: Any) -> str:
    """A scalar as text; lists and dicts as compact JSON (still autoescaped)."""
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, dict | list | tuple):
        return json.dumps(value, ensure_ascii=False, separators=(", ", ": "), default=str)
    return str(value)


@register.filter
def pretty(value: Any) -> str:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return value
    return json.dumps(value, ensure_ascii=False, indent=2, default=str)


@register.filter
def jsonattr(value: Any) -> str:
    """JSON for a data-* attribute (autoescaping makes it attribute-safe)."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


@register.filter
def slug(value: Any) -> str:
    return _slug(value)


@register.filter
def pct(value: Any) -> str:
    try:
        return f"{float(value) * 100:.1f}%"
    except (TypeError, ValueError):
        return "—"


@register.filter
def conf(value: Any) -> str:
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return "—"


@register.filter
def bw(bbox: Any) -> float:
    return round(bbox[2] - bbox[0], 2) if bbox else 0


@register.filter
def bh(bbox: Any) -> float:
    return round(bbox[3] - bbox[1], 2) if bbox else 0


@register.filter
def bbox_csv(bbox: Any) -> str:
    return ",".join(str(v) for v in bbox) if bbox else ""


@register.filter
def times(value: Any) -> range:
    try:
        return range(int(value))
    except (TypeError, ValueError):
        return range(0)


@register.filter
def cell_table(cell_id: Any) -> str:
    """'doc:p0001:t01:r3c2' -> 'doc:p0001:t01' (the table that owns a cell id)."""
    s = "" if cell_id is None else str(cell_id)
    return s.rsplit(":", 1)[0] if ":" in s else s


@register.simple_tag
def qs(**params: Any) -> str:
    """URL-encoded query string from keyword arguments; None and '' are left out."""
    return urlencode({k: v for k, v in params.items() if v is not None and v != ""})
