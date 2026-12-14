"""Build the test inputs used by the recorded demo. Nothing here is real correspondence.

Two emails are written to the output directory (default `data/demo/inputs`, which is git-ignored):

* `demo_finance_review.eml` - a three-message thread between fictional people with one PDF
  attachment. The PDF is made from seven pages of the publisher's HM Treasury Annual Report and
  Accounts 2024-25 (`reference/source/`, Open Government Licence v3.0). Every page is rendered to
  an image, so the attachment has no text layer (like a scan), and one page is turned 90 degrees.
  The pages were chosen because they hold tables that continue across a page break.
* `demo_infected.eml` - a one-page PDF plus the industry-standard anti-malware TEST file, which
  every scanner reports as infected. It is assembled at run time and is not malware.

Run:  uv run python demo/make_demo_data.py
"""

from __future__ import annotations

import io
import sys
from email.message import EmailMessage
from pathlib import Path

import pypdfium2 as pdfium

from docintel.security.fixtures import build_eml, eicar_bytes, make_pdf

ROOT = Path(__file__).resolve().parents[1]
SOURCE_PDF = ROOT / "reference" / "source" / "E03222296_HMT_Annual_Report__Accounts_2025_Accessible.pdf"

# Physical page numbers in the publisher's PDF. 94-95 and 200-202 hold tables split across pages.
PAGES = [94, 95, 169, 200, 201, 202, 254]
ROTATED = {169}  # delivered turned by 90 degrees, as a careless scan would be
RENDER_DPI = 200

LATEST = """\
Hi team,

Please prepare the review from the attached extract of the HM Treasury Annual Report and Accounts 2024-25 (Treasury_extract.pdf, 7 scanned pages). Give every figure in the unit the page prints it in and cite the page. My earlier request to round everything to the nearest GBP billion is withdrawn: use the exact printed figures.

Q1. What severance payment did Lord Harlech receive in 2024-25, and what was his entitlement?
Q2. What was the notional exposure of Pool Re's assets to interest rate risk at 31 March 2025 and at 31 March 2024? Calculate the change.
Q3. What amount and what percentage of Pool Re's assets bearing credit risk were rated AAA at 31 March 2025?
Q4. What was the total of Pool Re's financial liabilities by maturity at 31 March 2025, and how much of it falls due within 1 year?
Q5. How many staff did Pool Re employ at 31 March 2025?

If the extract does not contain an answer, say so rather than estimating.

Thanks,
Sam Carter
Finance Review Lead, Northwind Analytics
"""

REPLY = """\
Sam,

Happy to. Two things before we start: do you want group figures rounded, and should we cover the ministers' severance table as well as the Pool Re risk notes?

Regards,
Priya Nair
"""

FIRST = """\
Priya,

Could your team review the Treasury accounts extract this week? Please round every figure to the nearest GBP billion and keep the note to one page.

Sam
"""


def build_pdf() -> bytes:
    """Seven image-only pages: no text layer, so the pipeline has to read them by OCR."""
    doc = pdfium.PdfDocument(str(SOURCE_PDF))
    images = []
    for page_no in PAGES:
        image = doc[page_no - 1].render(scale=RENDER_DPI / 72).to_pil().convert("RGB")
        if page_no in ROTATED:
            image = image.rotate(90, expand=True)
        images.append(image)
    buf = io.BytesIO()
    images[0].save(buf, format="PDF", save_all=True, append_images=images[1:], resolution=RENDER_DPI)
    return buf.getvalue()


def build_thread_eml(pdf: bytes) -> bytes:
    body = (
        LATEST
        + "\n-----Original Message-----\n"
        + "From: Priya Nair <priya.nair@northwind.example>\n"
        + "Sent: Tuesday, 8 December 2026 14:00 GMT\n"
        + "To: Sam Carter <sam.carter@northwind.example>\n"
        + "Subject: RE: Treasury accounts extract review\n\n"
        + REPLY
        + "\n-----Original Message-----\n"
        + "From: Sam Carter <sam.carter@northwind.example>\n"
        + "Sent: Monday, 7 December 2026 10:00 GMT\n"
        + "To: Priya Nair <priya.nair@northwind.example>\n"
        + "Subject: Treasury accounts extract review\n\n"
        + FIRST
    )
    msg = EmailMessage()
    msg["From"] = "Sam Carter <sam.carter@northwind.example>"
    msg["To"] = "Priya Nair <priya.nair@northwind.example>"
    msg["Cc"] = "Review Desk <review-desk@northwind.example>"
    msg["Subject"] = "RE: Treasury accounts extract review"
    msg["Date"] = "Wed, 09 Dec 2026 11:30:00 +0000"
    msg["Message-ID"] = "<demo-finance-review-3@northwind.example>"
    msg["In-Reply-To"] = "<demo-finance-review-2@northwind.example>"
    msg.set_content(body)
    msg.add_attachment(pdf, maintype="application", subtype="pdf", filename="Treasury_extract.pdf")
    return msg.as_bytes()


def build_infected_eml() -> bytes:
    return build_eml(
        "Invoice attached (anti-malware test)",
        [
            ("cover_note.pdf", "application/pdf", make_pdf("Cover note for the demo")),
            ("invoice.com", "application/octet-stream", eicar_bytes()),
        ],
        body="Please open the attached invoice.\n",
        sender="Unknown Sender <billing@unknown.example>",
        to="Review Desk <review-desk@northwind.example>",
        date="Wed, 09 Dec 2026 12:05:00 +0000",
    )


def main(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf = build_pdf()
    for name, data in (
        ("demo_finance_review.eml", build_thread_eml(pdf)),
        ("demo_infected.eml", build_infected_eml()),
    ):
        (out_dir / name).write_bytes(data)
        print(f"{out_dir / name}  {len(data):,} bytes")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "demo" / "inputs")
