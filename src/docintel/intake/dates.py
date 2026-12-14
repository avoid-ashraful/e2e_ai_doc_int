"""Strict parsing of the date strings found in quoted email headers.

The raw string is always kept by the caller. A UTC instant is produced only when the string holds
a date, a time and a zone that can be resolved without guessing:

* numeric offsets, UTC/GMT/Z and a few unambiguous long zone names are used directly;
* zone abbreviations with one known meaning are used directly;
* abbreviations with several meanings (IST = India / Ireland / Israel, CST, BST ...) are resolved
  only if the offset of the enclosing message's own Date header is one of the candidates;
* anything else (no zone, unknown zone, ambiguous numeric date such as 03/04/2026) gives no UTC.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone

MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3, "apr": 4, "april": 4,
    "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9,
    "september": 9, "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}  # fmt: skip

# abbreviation -> every UTC offset (minutes) it is commonly used for
ZONE_ABBREVIATIONS: dict[str, tuple[int, ...]] = {
    "UTC": (0,), "GMT": (0,), "UT": (0,), "Z": (0,), "WET": (0,), "WEST": (60,),
    "IST": (330, 60, 120), "BST": (60, 360), "CET": (60,), "CEST": (120,), "EET": (120,),
    "EEST": (180,), "MSK": (180,), "EST": (-300, 600), "EDT": (-240,), "CST": (-360, 480, -300),
    "CDT": (-300,), "MST": (-420,), "MDT": (-360,), "PST": (-480,), "PDT": (-420,),
    "AKST": (-540,), "AKDT": (-480,), "HST": (-600,), "AST": (-240, 180), "BRT": (-180,),
    "ART": (-180,), "JST": (540,), "KST": (540,), "SGT": (480,), "HKT": (480,), "PHT": (480,),
    "AWST": (480,), "ACST": (570,), "AEST": (600,), "AEDT": (660,), "NZST": (720,), "NZDT": (780,),
    "PKT": (300,), "NPT": (345,), "ICT": (420,), "WIB": (420,), "GST": (240,), "SAST": (120,),
    "WAT": (60,), "EAT": (180,),
}  # fmt: skip

ZONE_LONG_NAMES: dict[str, int] = {
    "coordinated universal time": 0,
    "greenwich mean time": 0,
    "india standard time": 330,
    "pakistan standard time": 300,
    "japan standard time": 540,
    "singapore standard time": 480,
    "central european time": 60,
    "central european standard time": 60,
    "central european summer time": 120,
    "pacific standard time": -480,
    "pacific daylight time": -420,
    "mountain standard time": -420,
    "mountain daylight time": -360,
    "eastern daylight time": -240,
    "central daylight time": -300,
}

_WEEKDAY_RE = re.compile(
    r"\b(?:mon|tues?|wed(?:nes)?|thu(?:rs?)?|fri|sat(?:ur)?|sun)(?:day)?\b\.?", re.IGNORECASE
)
_MONTH = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_DATE_RES: list[tuple[str, re.Pattern[str]]] = [
    ("ymd", re.compile(r"(?<!\d)(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?!\d)")),
    ("dMy", re.compile(rf"(?<!\d)(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTH}\b\.?,?\s+(\d{{4}})(?!\d)", re.IGNORECASE)),
    ("Mdy", re.compile(rf"\b{_MONTH}\b\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})(?!\d)", re.IGNORECASE)),
    ("num", re.compile(r"(?<!\d)(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{4}|\d{2})(?!\d)")),
]  # fmt: skip
_TIME_RE = re.compile(
    r"(?<![\d:])(\d{1,2}):(\d{2})(?::(\d{2}))?(?:\.\d+)?\s*(a\.?m\.?|p\.?m\.?)?(?![\d:])", re.IGNORECASE
)
_OFFSET_RES = [
    re.compile(r"\(?\b(?:UTC|GMT)\s*([+-])\s*(\d{1,2})(?::?(\d{2}))?\)?", re.IGNORECASE),
    re.compile(r"(?<![\w])([+-])(\d{2}):?(\d{2})(?!\d)"),
]
_ABBR_RE = re.compile(r"\(?\b([A-Z]{1,5})\b\)?")
_FILLER_RE = re.compile(r"\b(?:at|on|um|a)\b|[\s,()\[\];.\-]", re.IGNORECASE)


@dataclass(frozen=True)
class ParsedDate:
    raw: str
    utc: str | None  # ISO-8601 UTC, only when the instant is known
    local: str | None  # ISO local date[/time] as written, without zone
    zone: str | None  # zone text as written
    offset_minutes: int | None
    resolution: str  # how the zone was (or was not) resolved

    @property
    def has_date(self) -> bool:
        return self.local is not None


def to_utc_iso(dt: datetime) -> str:
    return dt.astimezone(UTC).isoformat(timespec="seconds")


def _fail(raw: str, why: str) -> ParsedDate:
    return ParsedDate(raw, None, None, None, None, why)


def parse_sent(raw: str | None, context_offset_minutes: int | None = None) -> ParsedDate:
    """Parse a 'Sent:'/'Date:' value. Never raises; never guesses."""
    if not raw or not raw.strip():
        return _fail(raw or "", "empty")
    work = re.sub(r"(?<=\d)T(?=\d)", " ", raw.strip())

    date: tuple[int, int, int] | None = None
    for kind, rx in _DATE_RES:
        m = rx.search(work)
        if not m:
            continue
        if kind == "ymd":
            y, mo, d = int(m[1]), int(m[2]), int(m[3])
        elif kind == "dMy":
            d, mo, y = int(m[1]), MONTHS[m[2].lower()], int(m[3])
        elif kind == "Mdy":
            mo, d, y = MONTHS[m[1].lower()], int(m[2]), int(m[3])
        else:
            a, b, y = int(m[1]), int(m[2]), int(m[3])
            if y < 100:
                y += 2000
            if a > 12 >= b:
                d, mo = a, b
            elif b > 12 >= a:
                mo, d = a, b
            elif a == b:
                d = mo = a
            else:
                return _fail(raw, "ambiguous numeric date (day/month order unknown)")
        date = (y, mo, d)
        work = work[: m.start()] + " " + work[m.end() :]
        break
    if date is None:
        return _fail(raw, "no date recognised")

    hms: tuple[int, int, int] | None = None
    m = _TIME_RE.search(work)
    if m:
        hh, mm, ss = int(m[1]), int(m[2]), int(m[3] or 0)
        ampm = (m[4] or "").replace(".", "").lower()
        if ampm:
            if not 1 <= hh <= 12:
                return _fail(raw, "invalid 12-hour time")
            hh = hh % 12 + (12 if ampm == "pm" else 0)
        hms = (hh, mm, ss)
        work = work[: m.start()] + " " + work[m.end() :]

    work = _WEEKDAY_RE.sub(" ", work)

    zone: str | None = None
    offset: int | None = None
    resolution = "no zone in string"
    for rx in _OFFSET_RES:
        m = rx.search(work)
        if m:
            sign = -1 if m[1] == "-" else 1
            offset = sign * (int(m[2]) * 60 + int(m[3] or 0))
            zone = m[0].strip("() ")
            resolution = "numeric offset"
            work = work[: m.start()] + " " + work[m.end() :]
            break
    if offset is None:
        low = work.lower()
        for name, off in ZONE_LONG_NAMES.items():
            pos = low.find(name)
            if pos >= 0:
                zone, offset, resolution = work[pos : pos + len(name)], off, "zone name"
                work = work[:pos] + " " + work[pos + len(name) :]
                break
    if offset is None:
        m = _ABBR_RE.search(work)
        if m:
            zone = m[1]
            work = work[: m.start()] + " " + work[m.end() :]
            candidates = ZONE_ABBREVIATIONS.get(zone)
            if candidates is None:
                resolution = f"unknown zone abbreviation {zone}"
            elif len(candidates) == 1:
                offset, resolution = candidates[0], f"zone abbreviation {zone}"
            elif context_offset_minutes is not None and context_offset_minutes in candidates:
                offset = context_offset_minutes
                resolution = (
                    f"ambiguous zone abbreviation {zone} resolved to the top-level Date header offset"
                )
            else:
                resolution = f"ambiguous zone abbreviation {zone}, not resolved"

    if _FILLER_RE.sub("", work):
        return _fail(raw, "unrecognised text in date string")

    try:
        local_dt = datetime(*date, *(hms or (0, 0, 0)))
    except ValueError:
        return _fail(raw, "invalid calendar date or time")
    local = local_dt.isoformat(timespec="seconds") if hms else local_dt.date().isoformat()
    utc = None
    if hms is None:
        resolution = "date without time"
    elif offset is not None:
        utc = to_utc_iso(local_dt.replace(tzinfo=timezone(timedelta(minutes=offset))))
    return ParsedDate(raw, utc, local, zone, offset if utc else None, resolution)
