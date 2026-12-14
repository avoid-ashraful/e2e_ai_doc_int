"""Cheap structural checks recorded with every scan. They never replace the malware scanner: they
can only add a reason to hold a file, never a reason to admit one."""

from __future__ import annotations

import os
from typing import Any

_MAGIC: list[tuple[bytes, str]] = [
    (b"%PDF-", "application/pdf"),
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
    (b"II*\x00", "image/tiff"),
    (b"MM\x00*", "image/tiff"),
    (b"PK\x03\x04", "application/zip"),
    (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1", "application/x-ole-storage"),
    (b"MZ", "application/x-dosexec"),
    (b"\x7fELF", "application/x-elf"),
    (b"\xcf\xfa\xed\xfe", "application/x-mach-binary"),
    (b"\xca\xfe\xba\xbe", "application/x-mach-binary"),
    (b"Rar!\x1a\x07", "application/x-rar"),
    (b"7z\xbc\xaf\x27\x1c", "application/x-7z-compressed"),
    (b"\x1f\x8b", "application/gzip"),
]
_ZIP_BASED = (
    "application/vnd.openxmlformats-officedocument",
    "application/vnd.oasis.opendocument",
    "application/zip",
    "application/x-zip-compressed",
    "application/epub+zip",
)
_PDF_ACTIVE = (b"/JavaScript", b"/OpenAction", b"/Launch", b"/EmbeddedFile", b"/RichMedia")
_EXECUTABLE = {"application/x-dosexec", "application/x-elf", "application/x-mach-binary"}


def sniff(data: bytes) -> str | None:
    head = data[:1024]
    for magic, kind in _MAGIC:
        if head.startswith(magic):
            return kind
    pos = head.find(b"%PDF-")  # PDF readers accept leading junk before the header
    if pos > 0:
        return "application/pdf"
    return None


def _count_name(data: bytes, name: bytes) -> int:
    """Occurrences of a PDF name token (not a prefix of a longer name)."""
    n, start = 0, 0
    while True:
        pos = data.find(name, start)
        if pos < 0:
            return n
        nxt = data[pos + len(name) : pos + len(name) + 1]
        if not nxt or not (nxt.isalnum() or nxt in b"_-."):
            n += 1
        start = pos + len(name)


def structural_precheck(data: bytes, content_type: str | None, filename: str | None) -> dict[str, Any]:
    declared = (content_type or "").lower() or None
    ext = os.path.splitext(filename or "")[1].lower()
    sniffed = sniff(data)
    declared_pdf = declared == "application/pdf" or ext == ".pdf"
    findings: list[dict[str, Any]] = []  # informational
    hold: list[str] = []  # reasons the file must not be admitted even if the scanner says clean

    out: dict[str, Any] = {
        "size": len(data),
        "declared_type": declared,
        "extension": ext or None,
        "sniffed_type": sniffed,
        "is_pdf": sniffed == "application/pdf",
    }
    if len(data) == 0:
        hold.append("zero-byte attachment")
    type_consistent: bool | None = None
    if sniffed and declared and declared not in ("application/octet-stream", "binary/octet-stream"):
        type_consistent = sniffed == declared or (
            sniffed == "application/zip" and declared.startswith(_ZIP_BASED)
        ) or (sniffed == "application/x-ole-storage" and declared.startswith(("application/msword", "application/vnd.ms-")))
        if not type_consistent:
            findings.append({"code": "type_mismatch", "message": f"declared {declared} but content looks like {sniffed}"})
    out["type_consistent"] = type_consistent
    if sniffed in _EXECUTABLE:
        findings.append({"code": "executable_content", "message": f"content is an executable ({sniffed})"})

    if data and declared_pdf and sniffed != "application/pdf":
        hold.append("declared as PDF but no %PDF header found (corrupt, truncated or mislabelled)")
    if sniffed == "application/pdf":
        header_at = data[:1024].find(b"%PDF-")
        eof_last = data.rfind(b"%%EOF")
        out["pdf"] = {
            "header_offset": header_at,
            "version": data[header_at + 5 : header_at + 8].decode("latin-1", "replace"),
            "eof_marker_count": data.count(b"%%EOF"),
            "last_eof_offset_from_end": (len(data) - eof_last) if eof_last >= 0 else None,
            "startxref_present": b"startxref" in data[-4096:],
        }
        if eof_last < 0 or len(data) - eof_last > 4096:
            hold.append("PDF has no %%EOF marker at its end (truncated or incomplete file)")
        if header_at > 0:
            findings.append({"code": "pdf_leading_bytes", "message": f"{header_at} bytes before the %PDF header"})
        active = {name.decode(): _count_name(data, name) for name in _PDF_ACTIVE}
        out["pdf"]["active_content_names"] = active
        out["pdf"]["note"] = (
            "counts are of plain name tokens in the raw bytes; names inside compressed object streams "
            "or written with #xx escapes are not visible to this check"
        )
        for name, count in active.items():
            if count:
                findings.append({"code": "pdf_active_content", "message": f"{name} occurs {count} time(s)"})
    out["findings"] = findings
    out["hold_reasons"] = hold
    return out
