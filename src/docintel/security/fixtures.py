"""Generated, harmless inputs for the security self-test and the test-suite. Nothing here is read
from disk: the anti-malware TEST string is assembled at runtime and never stored in the repository."""

from __future__ import annotations

import hashlib
from email.message import EmailMessage


def eicar_bytes() -> bytes:
    """The industry-standard 68-byte anti-malware test file (not malware; every scanner flags it)."""
    pieces = ["X5O!P%@AP[4", "\\PZX54(P^)7CC)7}$", "EICAR-", "STANDARD-", "ANTIVIRUS-", "TEST-FILE", "!$H+H*"]
    data = "".join(pieces).encode("ascii")
    assert len(data) == 68
    return data


def make_pdf(text: str = "docintel clean control", *, pad_to: int = 0) -> bytes:
    """A small, valid one-page PDF with a correct xref table. `pad_to` adds comment padding."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R"
            b" /Resources << /Font << /F1 5 0 R >> >> >>"
        ),
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    if pad_to:
        line = b"% padding padding padding padding padding padding padding padding\n"
        while len(out) < pad_to:
            out += line
    offsets = []
    for n, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{n} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode() + b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def build_eml(
    subject: str,
    attachments: list[tuple[str, str, bytes]] | None = None,
    *,
    body: str = "Please see the attached file.\n",
    sender: str = "Sender <sender@example.invalid>",
    to: str = "Receiver <receiver@example.invalid>",
    date: str = "Mon, 07 Dec 2026 09:00:00 +0000",
    message_id: str | None = None,
) -> bytes:
    """attachments: (filename, content type, bytes)."""
    msg = EmailMessage()
    msg["From"] = sender
    msg["To"] = to
    msg["Subject"] = subject
    msg["Date"] = date
    msg["Message-ID"] = message_id or f"<{hashlib.sha256(subject.encode()).hexdigest()[:16]}@example.invalid>"
    msg.set_content(body)
    for filename, ctype, data in attachments or []:
        maintype, _, subtype = ctype.partition("/")
        msg.add_attachment(data, maintype=maintype, subtype=subtype or "octet-stream", filename=filename)
    return msg.as_bytes()
