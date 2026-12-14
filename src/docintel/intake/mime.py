"""RFC 822 / MIME parsing with the standard library. Attachment bytes come from the MIME part and
from nowhere else."""

from __future__ import annotations

import email
import email.policy
import email.utils
from dataclasses import dataclass, field
from email.message import EmailMessage
from html.parser import HTMLParser
from typing import Any

from ..ids import sha256_hex
from .dates import to_utc_iso

# defects that mean the decoded bytes of a part cannot be trusted to be complete
_PART_INCOMPLETE = {
    "InvalidBase64PaddingDefect",
    "InvalidBase64CharactersDefect",
    "InvalidBase64LengthDefect",
}
_CONTAINER_INCOMPLETE = {
    "CloseBoundaryNotFoundDefect",
    "StartBoundaryNotFoundDefect",
    "MultipartInvariantViolationDefect",
}


class IntakeError(Exception):
    """The delivered bytes cannot be accepted as an email."""


@dataclass
class Attachment:
    part_index: int
    filename: str | None
    content_type: str
    transfer_encoding: str | None
    disposition: str | None
    data: bytes
    sha256: str
    incomplete: list[str] = field(default_factory=list)


@dataclass
class ParsedEmail:
    headers: list[list[str]]
    subject: str | None
    from_addr: str | None
    to_addrs: list[str]
    cc_addrs: list[str]
    date_raw: str | None
    date_utc: str | None
    date_offset_minutes: int | None
    message_id: str | None
    in_reply_to: str | None
    references: str | None
    body_text: str
    body_html: str | None
    body_text_origin: str  # text/plain | derived_from_html | none
    mime_tree: dict[str, Any]
    attachments: list[Attachment]


class _HTMLText(HTMLParser):
    _BLOCK = frozenset({"p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "hr", "table"})
    _SKIP = frozenset({"script", "style", "head", "title"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag in self._SKIP:
            self._skip += 1
        elif tag in self._BLOCK:
            self.out.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP:
            self._skip = max(0, self._skip - 1)
        elif tag in self._BLOCK:
            self.out.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.out.append(data)


def html_to_text(html: str) -> str:
    parser = _HTMLText()
    parser.feed(html)
    parser.close()
    lines = [" ".join(ln.split()) for ln in "".join(parser.out).split("\n")]
    out: list[str] = []
    for ln in lines:
        if ln or (out and out[-1]):
            out.append(ln)
    return "\n".join(out).strip() + "\n"


def _clean(value: Any) -> str | None:
    if value is None:
        return None
    return " ".join(str(value).split()) or None


def _header_value(msg: EmailMessage, name: str) -> str | None:
    try:
        return _clean(msg.get(name))
    except Exception:  # noqa: BLE001 - malformed header; fall back to the raw value
        for key, raw in msg.raw_items():
            if key.lower() == name.lower():
                return _clean(raw)
        return None


def _addresses(msg: EmailMessage, name: str) -> list[str]:
    try:
        values = [str(v) for v in msg.get_all(name, [])]
    except Exception:  # noqa: BLE001
        values = [str(raw) for key, raw in msg.raw_items() if key.lower() == name.lower()]
    out = []
    for display, addr in email.utils.getaddresses(values):
        if display and addr:
            out.append(f"{display} <{addr}>")
        elif addr or display:
            out.append(addr or display)
    return out


def _decode_text(part: EmailMessage) -> str:
    try:
        content = part.get_content()
    except Exception:  # noqa: BLE001 - unknown charset etc.; decode leniently below
        content = None
    if isinstance(content, str):
        return content
    payload = part.get_payload(decode=True) or b""
    charset = part.get_content_charset() or "utf-8"
    try:
        return payload.decode(charset, errors="replace")
    except LookupError:
        return payload.decode("utf-8", errors="replace")


def parse_email(raw: bytes) -> ParsedEmail:
    if not raw or not raw.strip():
        raise IntakeError("empty message")
    msg: EmailMessage = email.message_from_bytes(raw, policy=email.policy.default)  # type: ignore[assignment]
    raw_headers = list(msg.raw_items())
    if not raw_headers:
        raise IntakeError("no RFC 822 headers found - not an email message")

    headers: list[list[str]] = []
    for name, raw_value in raw_headers:
        try:
            value = str(msg.policy.header_fetch_parse(name, raw_value))
        except Exception:  # noqa: BLE001
            value = str(raw_value)
        headers.append([name, " ".join(value.split())])

    counter = 0
    text_parts: list[str] = []
    html_parts: list[str] = []
    attachments: list[Attachment] = []
    leaf_nodes: list[tuple[dict[str, Any], list[str]]] = []  # (node, ancestor container defects)

    def visit(part: EmailMessage, ancestor_defects: list[str]) -> dict[str, Any]:
        nonlocal counter
        index = counter
        counter += 1
        ctype = part.get_content_type()
        try:
            filename = part.get_filename()
        except Exception:  # noqa: BLE001
            filename = None
        try:
            disposition = part.get_content_disposition()
        except Exception:  # noqa: BLE001
            disposition = None
        cte = _clean(part.get("Content-Transfer-Encoding"))
        node: dict[str, Any] = {
            "index": index,
            "content_type": ctype,
            "filename": filename,
            "disposition": disposition,
            "transfer_encoding": cte.lower() if cte else None,
            "charset": part.get_content_charset(),
            "content_id": _clean(part.get("Content-ID")),
            "size": None,
            "sha256": None,
            "role": "container",
        }
        if part.is_multipart() and ctype != "message/rfc822":
            own = [type(d).__name__ for d in part.defects]
            node["defects"] = own
            inherited = ancestor_defects + [d for d in own if d in _CONTAINER_INCOMPLETE]
            node["children"] = [visit(child, inherited) for child in part.iter_parts()]
            return node

        if ctype == "message/rfc822":
            # an attached email: kept whole as one attachment (re-serialised by the parser)
            inner = part.get_payload(0) if part.is_multipart() else None
            data = inner.as_bytes() if inner is not None else (part.get_payload(decode=True) or b"")
            node["reserialised"] = True
        else:
            data = part.get_payload(decode=True) or b""
        defects = [type(d).__name__ for d in part.defects]
        node.update(size=len(data), sha256=sha256_hex(data), defects=defects)
        is_text = part.get_content_maintype() == "text"
        is_attachment = bool(filename) or disposition == "attachment" or not is_text
        if is_attachment:
            node["role"] = "attachment"
            attachments.append(
                Attachment(
                    part_index=index,
                    filename=filename,
                    content_type=ctype,
                    transfer_encoding=node["transfer_encoding"],
                    disposition=disposition,
                    data=data,
                    sha256=node["sha256"],
                    incomplete=[d for d in defects if d in _PART_INCOMPLETE],
                )
            )
        elif ctype == "text/html":
            node["role"] = "body_html"
            html_parts.append(_decode_text(part))
        elif ctype == "text/plain":
            node["role"] = "body_text"
            text_parts.append(_decode_text(part))
        else:
            node["role"] = "body_other"
            node["text"] = _decode_text(part)
        node["incomplete"] = [d for d in defects if d in _PART_INCOMPLETE]
        leaf_nodes.append((node, ancestor_defects))
        return node

    tree = visit(msg, [])

    # a message cut off before its closing boundary: the last part cannot be trusted as complete
    if leaf_nodes:
        last_node, inherited = leaf_nodes[-1]
        if inherited:
            last_node["incomplete"] = sorted(set(last_node["incomplete"]) | set(inherited))
            for att in attachments:
                if att.part_index == last_node["index"]:
                    att.incomplete = list(last_node["incomplete"])

    body_html = "\n".join(html_parts) if html_parts else None
    if text_parts:
        body_text, origin = "\n".join(text_parts), "text/plain"
    elif body_html:
        body_text, origin = html_to_text(body_html), "derived_from_html"
    else:
        body_text, origin = "", "none"
    body_text = body_text.replace("\r\n", "\n").replace("\r", "\n")
    tree["body_text_origin"] = origin
    tree["message_defects"] = [type(d).__name__ for d in msg.defects]

    date_raw = _header_value(msg, "Date")
    date_utc = None
    offset = None
    if date_raw:
        try:
            dt = email.utils.parsedate_to_datetime(date_raw)
        except (TypeError, ValueError):
            dt = None
        if dt is not None and dt.tzinfo is not None:
            date_utc = to_utc_iso(dt)
            delta = dt.utcoffset()
            offset = int(delta.total_seconds() // 60) if delta is not None else None

    froms = _addresses(msg, "From")
    return ParsedEmail(
        headers=headers,
        subject=_header_value(msg, "Subject"),
        from_addr=froms[0] if froms else _header_value(msg, "From"),
        to_addrs=_addresses(msg, "To"),
        cc_addrs=_addresses(msg, "Cc"),
        date_raw=date_raw,
        date_utc=date_utc,
        date_offset_minutes=offset,
        message_id=_header_value(msg, "Message-ID"),
        in_reply_to=_header_value(msg, "In-Reply-To"),
        references=_header_value(msg, "References"),
        body_text=body_text,
        body_html=body_html,
        body_text_origin=origin,
        mime_tree=tree,
        attachments=attachments,
    )
