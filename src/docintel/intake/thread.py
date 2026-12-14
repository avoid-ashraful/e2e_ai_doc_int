"""Split an email body into the messages of its conversation (latest + quoted history).

Recognised, in any nesting:
* separator lines such as "-----Original Message-----", "----- Original Message -----",
  "---------- Forwarded message ---------", "Begin forwarded message:";
* Outlook-style header blocks (From: / Sent: or Date: / To: / Subject:) with or without a
  separator line, including a few non-English header names;
* attribution lines "On <date>, <name> wrote:" (possibly wrapped over several lines);
* ">"-prefixed quoted lines, with or without an attribution line, including bottom-posted and
  interleaved replies (quote depth, not position, decides which message a line belongs to).

Chronology is structural: a quoted message is always older than the message quoting it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .dates import parse_sent

MAX_DEPTH = 50

_QUOTE_RE = re.compile(r"^[ \t]{0,3}>")
_UNQUOTE_RE = re.compile(r"^[ \t]{0,3}> ?")
_RULE_RE = re.compile(r"^\s*[_\-=*]{5,}\s*$")
_ORIGINAL_RE = re.compile(
    r"^\s*(?:[-_=*]{2,}\s*(?:original message|forwarded message|original appointment|"
    r"ursprüngliche nachricht|message d'origine|mensaje original|messaggio originale|"
    r"oorspronkelijk bericht)\s*[-_=*]{2,}|begin forwarded message\s*:)\s*$",
    re.IGNORECASE,
)
_HEADER_NAMES = {
    "from": "from", "von": "from", "de": "from", "da": "from", "van": "from",
    "sent": "sent", "date": "sent", "gesendet": "sent", "datum": "sent", "envoyé": "sent",
    "enviado": "sent", "enviado el": "sent", "fecha": "sent", "inviato": "sent", "verzonden": "sent",
    "to": "to", "an": "to", "à": "to", "a": "to", "para": "to", "aan": "to",
    "cc": "cc", "bcc": "bcc",
    "subject": "subject", "betreff": "subject", "objet": "subject", "asunto": "subject",
    "oggetto": "subject", "onderwerp": "subject",
    "reply-to": "reply-to", "importance": "importance",
}  # fmt: skip
_HEADER_RE = re.compile(
    r"^\s*\*{0,2}(" + "|".join(sorted((re.escape(k) for k in _HEADER_NAMES), key=len, reverse=True))
    + r")\s*:\*{0,2}\s*(.*)$",
    re.IGNORECASE,
)
_ON_WROTE_RE = re.compile(r"^\s*On\s+(.{3,400}?)\s+wrote\s*:\s*$", re.IGNORECASE | re.DOTALL)


@dataclass
class Line:
    text: str
    start: int  # offsets of the ORIGINAL line in the body (quote prefix included, newline excluded)
    end: int


@dataclass
class Segment:
    """One message of the conversation, newest first in the list returned by `split_body`."""

    lines: list[Line] = field(default_factory=list)
    sender: str | None = None
    recipients: str | None = None
    cc: str | None = None
    sent_raw: str | None = None
    subject: str | None = None
    style: str = "top"  # how this message was delimited

    @property
    def body(self) -> str:
        return "\n".join(ln.text.rstrip() for ln in self._trimmed())

    def _trimmed(self) -> list[Line]:
        lines = self.lines
        a, b = 0, len(lines)
        while a < b and not lines[a].text.strip():
            a += 1
        while b > a and not lines[b - 1].text.strip():
            b -= 1
        return lines[a:b]

    @property
    def span(self) -> tuple[int | None, int | None]:
        t = self._trimmed()
        if not t:
            return None, None
        return min(ln.start for ln in t), max(ln.end for ln in t)


def _to_lines(text: str) -> list[Line]:
    out, pos = [], 0
    for raw in text.split("\n"):
        out.append(Line(raw, pos, pos + len(raw)))
        pos += len(raw) + 1
    return out


def _is_quoted(line: Line) -> bool:
    return bool(_QUOTE_RE.match(line.text))


def _unquote(lines: list[Line]) -> list[Line]:
    return [Line(_UNQUOTE_RE.sub("", ln.text, count=1), ln.start, ln.end) for ln in lines]


def _header_block(lines: list[Line], i: int) -> tuple[dict[str, str], int]:
    """Parse consecutive 'Name: value' lines starting at i. Returns (headers, index after block)."""
    headers: dict[str, str] = {}
    last: str | None = None
    n = len(lines)
    while i < n:
        text = lines[i].text
        m = _HEADER_RE.match(text)
        if m:
            last = _HEADER_NAMES[m[1].lower()]
            headers.setdefault(last, m[2].strip().strip("*").strip())
            i += 1
        elif last and text[:1] in (" ", "\t") and text.strip():
            headers[last] = (headers[last] + " " + text.strip()).strip()  # folded continuation
            i += 1
        elif not text.strip() and headers and i + 1 < n and _HEADER_RE.match(lines[i + 1].text):
            i += 1  # some clients leave a blank line between header lines
        else:
            break
    return headers, i


def _split_on_wrote(content: str) -> tuple[str | None, str | None]:
    """'<date>, <name> <addr>' -> (sent_raw, sender). The date is the longest parseable prefix."""
    content = " ".join(content.split())
    cuts = [m.start() for m in re.finditer(r"\s", content)]
    for cut in reversed(cuts):
        date_part = content[:cut].rstrip(" ,")
        if date_part and parse_sent(date_part).has_date:
            sender = content[cut:].strip(" ,")
            return date_part, sender or None
    if parse_sent(content).has_date:
        return content, None
    return None, content or None


def _find_separator(lines: list[Line]) -> tuple[int, int, dict[str, str], str] | None:
    """First separator among unquoted lines: (start index, first body index, headers, style)."""
    n = len(lines)
    for i, line in enumerate(lines):
        text = line.text
        if not text.strip() or _is_quoted(line):
            continue
        if _ORIGINAL_RE.match(text):
            k = i + 1
            while k < n and not lines[k].text.strip():
                k += 1
            headers, after = _header_block(lines, k)
            if not headers:
                after = i + 1
            return i, after, headers, "separator_line"
        m = _HEADER_RE.match(text)
        if m and _HEADER_NAMES[m[1].lower()] == "from":
            prev = lines[i - 1].text if i else ""
            if not prev.strip() or _RULE_RE.match(prev):
                headers, after = _header_block(lines, i)
                if "sent" in headers and ("to" in headers or "subject" in headers):
                    return i, after, headers, "header_block"
        if text.lstrip()[:3].lower() == "on ":
            for span in (1, 2, 3, 4):
                if i + span > n or any(_is_quoted(x) for x in lines[i : i + span]):
                    break
                joined = " ".join(x.text.strip() for x in lines[i : i + span])
                mw = _ON_WROTE_RE.match(joined)
                if mw:
                    sent_raw, sender = _split_on_wrote(mw[1])
                    headers = {}
                    if sent_raw:
                        headers["sent"] = sent_raw
                    if sender:
                        headers["from"] = sender
                    return i, i + span, headers, "on_wrote"
                if not lines[i + span - 1].text.strip():
                    break
    return None


def _apply(seg: Segment, headers: dict[str, str], style: str) -> None:
    seg.sender = headers.get("from") or None
    seg.recipients = headers.get("to") or None
    seg.cc = headers.get("cc") or None
    seg.sent_raw = headers.get("sent") or None
    seg.subject = headers.get("subject") or None
    seg.style = style


def _strip_trailing_rules(lines: list[Line]) -> list[Line]:
    end = len(lines)
    while end and (not lines[end - 1].text.strip() or _RULE_RE.match(lines[end - 1].text)):
        end -= 1
    return lines[:end]


def _quoted_region(lines: list[Line]) -> tuple[list[Line], list[Line]]:
    """Separate ">"-quoted lines (and blank lines between them) from unquoted lines."""
    quoted_idx = [i for i, ln in enumerate(lines) if _is_quoted(ln)]
    if not quoted_idx:
        return [], lines
    first, last = quoted_idx[0], quoted_idx[-1]
    quoted, rest = [], list(lines[:first])
    pending_blank: list[Line] = []
    for ln in lines[first : last + 1]:
        if _is_quoted(ln):
            quoted.extend(pending_blank)
            pending_blank = []
            quoted.append(ln)
        elif not ln.text.strip():
            pending_blank.append(ln)
        else:
            pending_blank = []
            rest.append(ln)  # interleaved / bottom-posted reply text of the newer message
    rest.extend(lines[last + 1 :])
    return quoted, rest


def _split(lines: list[Line], depth: int = 0) -> list[Segment]:
    # a fully quoted block is simply a message with its quote prefix on every line
    while lines and all(_is_quoted(ln) or not ln.text.strip() for ln in lines) and any(
        _is_quoted(ln) for ln in lines
    ):
        lines = _unquote(lines)
    if depth >= MAX_DEPTH:
        return [Segment(lines=lines)]

    sep = _find_separator(lines)
    if sep is None:
        quoted, rest = _quoted_region(lines)
        if not quoted:
            return [Segment(lines=lines)]
        older = _split(_unquote(quoted), depth + 1)
        older[0].style = "quote_prefix"
        return [Segment(lines=rest), *older]

    start, body_start, headers, style = sep
    head_lines = _strip_trailing_rules(lines[:start])
    after = lines[body_start:]
    if style == "on_wrote":
        quoted, rest = _quoted_region(after)
        if quoted:
            older = _split(_unquote(quoted), depth + 1)
            head_lines = head_lines + rest
        else:
            older = _split(after, depth + 1)
    else:
        older = _split(after, depth + 1)
    _apply(older[0], headers, style)
    return [Segment(lines=head_lines), *older]


def split_body(body_text: str) -> list[Segment]:
    """Return the conversation newest first. Always at least one segment (the top message)."""
    segments = _split(_to_lines(body_text or ""))
    head, rest = segments[0], segments[1:]
    # drop quoted "messages" that carry neither content nor headers (e.g. a trailing separator)
    rest = [s for s in rest if s.body or s.sender or s.sent_raw or s.subject]
    return [head, *rest]
