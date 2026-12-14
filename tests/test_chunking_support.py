"""Synthetic source used by the chunking and index tests (not a test module itself).

A 3-message email conversation plus a 5-page document written strictly against schema.sql:
narrative under headings that continues across a page break, a lead-in line with a list, a table
with two header levels that continues over three pages (the continuation fragments carry no header
cells of their own), a scale note linked to the table, a figure with caption and chart text, a
text-less picture, linked and unlinked footnotes, page headers and footers, an uncertain unit and
a trailing heading.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from docintel import db, ids

SRC_SHA = "ab" * 32
SOURCE_ID = ids.source_id(SRC_SHA)
EMAIL_ID = ids.email_id(SRC_SHA)
DOC_ID = ids.document_id(SRC_SHA, 1, "cd" * 32)
REV = ids.revision_id("synthetic", 1)
EMAIL_REV = ids.revision_id("intake", 1)

COLS = ["31 March 2025 | Core Department", "31 March 2025 | Departmental Group", "31 March 2024 | Departmental Group"]
TABLE_ROWS = {
    2: [("Property, plant and equipment", ["9", "38", "41"]), ("Total non-current assets", ["12,434", "19,252", "22,717"])],
    3: [("Cash and cash equivalents", ["1,021", "2,345", "2,001"]), ("Total assets", ["27,000", "28,873", "30,169"])],
    4: [("Total liabilities", ["(190,100)", "(192,343)", "(190,840)"]), ("Total assets less liabilities", ["(163,100)", "(163,470)", "(160,671)"])],
}  # fmt: skip


def para(n: int, topic: str, size: int = 520) -> str:
    base = f"Paragraph {n} about {topic}. "
    filler = f"The department reviewed {topic} carefully during the reporting year and recorded the outcome. "
    return (base + filler * 10)[:size].rstrip() + "."


class Builder:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn
        self.seq: dict[int, int] = {}
        self.units: dict[str, str] = {}  # name -> unit_id

    def unit(self, name: str, page: int, kind: str, text: str, section: list[str], *, level: int | None = None,
             parent: str | None = None, table_id: str | None = None, uncertain: int = 0) -> str:  # fmt: skip
        self.seq[page] = self.seq.get(page, 0) + 1
        page_id = ids.page_id(DOC_ID, page)
        unit_id = ids.unit_id(page_id, self.seq[page])
        y = 40.0 * self.seq[page]
        self.conn.execute(
            "INSERT INTO units (unit_id, source_id, document_id, page_id, page_no, seq, kind, text, bbox, heading_level,"
            " section_path, parent_unit_id, table_id, uncertain, revision_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (unit_id, SOURCE_ID, DOC_ID, page_id, page, self.seq[page], kind, text, db.j([50.0, y, 500.0, y + 30.0]),
             level, db.j(section), self.units[parent] if parent else None, table_id, uncertain, REV),
        )  # fmt: skip
        self.units[name] = unit_id
        return unit_id

    def table(self, name: str, page: int, section: list[str], *, title: str | None, logical: str, with_headers: bool,
              continues_from: str | None) -> str:  # fmt: skip
        page_id = ids.page_id(DOC_ID, page)
        table_id = ids.table_id(page_id, 1)
        rows = TABLE_ROWS[page]
        header = (
            "| £000 | " + " | ".join(c.replace(" | ", " / ") for c in COLS) + " |\n| --- | --- | --- | --- |\n"
            if with_headers else ""
        )  # fmt: skip
        markdown = header + "\n".join(f"| {label} | " + " | ".join(vals) + " |" for label, vals in rows)
        unit_id = self.unit(name, page, "table", markdown, section, table_id=table_id)
        n_header = 2 if with_headers else 0
        self.conn.execute(
            "INSERT INTO tables (table_id, document_id, page_id, page_no, unit_id, title, unit_scale, n_rows, n_cols,"
            " header_rows, markdown, logical_table_id, continues_from) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (table_id, DOC_ID, page_id, page, unit_id, title, "£000", len(rows) + n_header, 4, n_header, markdown,
             logical, continues_from),
        )  # fmt: skip

        def cell(r: int, c: int, text: str, **kw: object) -> None:
            row = {"cell_id": ids.cell_id(table_id, r, c), "table_id": table_id, "row_idx": r, "col_idx": c,
                   "text": text, "bbox": db.j([50.0 + 100 * c, 100.0 + 20 * r, 150.0 + 100 * c, 120.0 + 20 * r]), **kw}  # fmt: skip
            db.upsert(self.conn, "table_cells", row, "cell_id")

        r0 = 0
        if with_headers:
            for c, label in enumerate(COLS, 1):
                top, bottom = label.split(" | ")
                cell(0, c, top, is_col_header=1, col_label=label)
                cell(1, c, bottom, is_col_header=1, col_label=label)
            r0 = 2
        for i, (label, vals) in enumerate(rows):
            cell(r0 + i, 0, label, is_row_header=1, row_label=label)
            for c, value in enumerate(vals, 1):
                numeric = value.replace(",", "").replace("(", "-").replace(")", "")
                cell(r0 + i, c, value, row_label=label, col_label=COLS[c - 1] if with_headers else None,
                     numeric_value=numeric, uncertain=1 if (label, c) == ("Total liabilities", 1) else 0)  # fmt: skip
        return table_id


def build_source(conn: sqlite3.Connection) -> str:
    """Insert the synthetic source and return its source_id."""
    now = db.utcnow()
    with db.transaction(conn):
        conn.execute(
            "INSERT INTO sources (source_id, channel, sha256, size_bytes, raw, received_at, last_delivered_at)"
            " VALUES (?,?,?,?,?,?,?)", (SOURCE_ID, "eml_file", SRC_SHA, 3, b"raw", now, now))  # fmt: skip
        conn.execute(
            "INSERT INTO emails (email_id, source_id, subject, headers_json, mime_tree) VALUES (?,?,?,?,?)",
            (EMAIL_ID, SOURCE_ID, "RE: Review", "[]", "{}"))  # fmt: skip
        messages = [
            (1, 0, "Lead <lead@example.invalid>", "1 December 2026 10:00 IST", "2026-12-01T04:30:00+00:00",
             "Please use the Core Department figures for the review."),
            (2, 0, "Analyst <analyst@example.invalid>", "2 December 2026 14:00 IST", "2026-12-02T08:30:00+00:00",
             "Which scope should we use, Core or Group?"),
            (3, 1, "Lead <lead@example.invalid>", "Thu, 03 Dec 2026 11:30:00 +0530", "2026-12-03T06:00:00+00:00",
             ("Use the Departmental Group figures. My earlier request to use core-only figures is withdrawn."
             " The deadline is 8 December 2026.")),
        ]  # fmt: skip
        for seq, latest, sender, raw, utc, body in messages:
            pk = ids.message_pk(EMAIL_ID, seq)
            conn.execute(
                "INSERT INTO email_messages (message_pk, email_id, seq, is_latest, sender, recipients, sent_raw, sent_utc,"
                " subject, body) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (pk, EMAIL_ID, seq, latest, sender, "Team <team@example.invalid>", raw, utc, "RE: Review", body))  # fmt: skip
            conn.execute(
                "INSERT INTO units (unit_id, source_id, message_pk, seq, kind, text, revision_id) VALUES (?,?,?,?,?,?,?)",
                (ids.unit_id(pk, 1), SOURCE_ID, pk, seq, "email_message", f"From: {sender}\nSent: {raw}\n\n{body}", EMAIL_REV))  # fmt: skip
        conn.execute(
            "INSERT INTO documents (document_id, source_id, email_id, part_index, filename, content_type, sha256,"
            " size_bytes, bytes, status, page_count, revision_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (DOC_ID, SOURCE_ID, EMAIL_ID, 1, "Accounts.pdf", "application/pdf", "cd" * 32, 3, b"pdf", "extracted", 5, REV))  # fmt: skip
        for page in range(1, 6):
            conn.execute(
                "INSERT INTO pages (page_id, document_id, page_no, printed_label, status, revision_id) VALUES (?,?,?,?,?,?)",
                (ids.page_id(DOC_ID, page), DOC_ID, page, str(page + 10), "extracted", REV))  # fmt: skip

        b = Builder(conn)
        top = ["Annual Report"]
        overview = [*top, "Overview"]
        # ---- page 1
        b.unit("hdr1", 1, "page_header", "Performance Report", [])
        b.unit("h_top", 1, "heading", "Annual Report", [], level=1)
        b.unit("h_overview", 1, "heading", "Overview", top, level=2)
        b.unit("p1", 1, "paragraph", para(1, "economic stability"), overview)
        b.unit("p2", 1, "paragraph", para(2, "fiscal rules"), overview)
        b.unit("fn_unlinked", 1, "footnote", "1 Figures are provisional until laid before Parliament.", overview)
        b.unit("ftr1", 1, "page_footer", "Annual Report and Accounts 2024-25", [])
        b.unit("ftr1n", 1, "page_footer", "11", [])
        # ---- page 2: the Overview section continues, then the table starts
        b.unit("hdr2", 2, "page_header", "Performance Report", [])
        b.unit("p3", 2, "paragraph", para(3, "public investment"), overview)
        b.unit("pic", 2, "figure", "", overview)  # text-less picture in the middle of the run
        b.unit("p4", 2, "paragraph", para(4, "debt management", 300), overview, uncertain=1)
        b.unit("fn_linked", 2, "footnote", "2 Debt management figures exclude the Exchange Equalisation Account.",
               overview, parent="p4")  # fmt: skip
        b.unit("p_leadin", 2, "paragraph", "The priorities for the coming year are as follows:", overview)
        b.unit("li1", 2, "list_item", "Maintain sustainable public finances.", overview)
        b.unit("li2", 2, "list_item", "Support economic growth across the regions.", overview)
        sofp = [*top, "Statement of Financial Position"]
        b.unit("h_sofp", 2, "heading", "Statement of Financial Position", top, level=2)
        t1 = b.table("t1", 2, sofp, title="Statement of Financial Position as at 31 March 2025", logical="", with_headers=True,
                     continues_from=None)  # fmt: skip
        b.unit("t_note", 2, "caption", "All figures in £000", sofp, parent="t1")
        b.unit("ftr2", 2, "page_footer", "12", [])
        # ---- pages 3 and 4: continuation fragments without header rows
        b.unit("hdr3", 3, "page_header", "Financial Statements", [])
        t2 = b.table("t2", 3, sofp, title=None, logical=t1, with_headers=False, continues_from=t1)
        b.unit("ftr3", 3, "page_footer", "13", [])
        t3 = b.table("t3", 4, sofp, title=None, logical=t1, with_headers=False, continues_from=t2)
        conn.execute("UPDATE tables SET logical_table_id = ? WHERE table_id = ?", (t1, t1))
        conn.execute("UPDATE tables SET continues_to = ? WHERE table_id = ?", (t2, t1))
        conn.execute("UPDATE tables SET continues_to = ? WHERE table_id = ?", (t3, t2))
        # ---- page 4: figure with caption and chart text
        b.unit("p_after", 4, "paragraph", "The notes on pages 20 to 40 form part of these accounts.", sofp)
        b.unit("fig", 4, "figure", "", sofp)
        b.unit("fig_cap", 4, "caption", "Figure 2: Group total assets, 2023-24 and 2024-25", sofp, parent="fig")
        b.unit("fig_a", 4, "chart_text", "2024-25: £28.9bn", sofp, parent="fig")
        b.unit("fig_b", 4, "chart_text", "2023-24: £30.2bn", sofp, parent="fig")
        b.unit("ftr4", 4, "page_footer", "14", [])
        # ---- page 5
        contacts = [*top, "Contacts"]
        b.unit("h_contacts", 5, "heading", "Contacts", top, level=2)
        b.unit("p_contact", 5, "paragraph", "Public correspondence: public.enquiries@example.invalid", contacts)
        b.unit("h_end", 5, "heading", "Back cover", top, level=2)
        b.unit("ftr5", 5, "page_footer", "15", [])
    build_source.units = b.units  # name -> unit_id of the last build
    return SOURCE_ID


def fresh_db(path: Path) -> sqlite3.Connection:
    conn = db.connect(path)
    build_source(conn)
    return conn
