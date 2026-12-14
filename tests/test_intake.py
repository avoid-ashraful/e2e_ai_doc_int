from __future__ import annotations

from pathlib import Path

import pytest
from test_security_support import table_counts, use_tmp_store

from docintel import db, ids
from docintel.intake import (
    IntakeError,
    export_original,
    ingest_eml,
    parse_email,
    verify_readback,
)
from docintel.intake.dates import parse_sent
from docintel.intake.thread import split_body
from docintel.security.fixtures import build_eml, make_pdf

THREAD_ORIGINAL = """Hi team,

Use the Group figures. My earlier request is withdrawn.

Regards,
Lead

----- Original Message -----
From: Finance Analyst <analyst@example.invalid>
Sent: 2 December 2026 14:00 IST
To: Finance Review Lead <lead@example.invalid>
Subject: RE: Review

Which scope should we use?

----- Original Message -----
From: Finance Review Lead <lead@example.invalid>
Sent: 1 December 2026 10:00 IST
To: Finance Analyst <analyst@example.invalid>
Subject: Review

Please use the Core figures.
"""


@pytest.fixture
def conn(monkeypatch, tmp_path):
    c = use_tmp_store(monkeypatch, tmp_path)
    yield c
    c.close()


def messages(conn, source_id):
    return conn.execute(
        "SELECT m.* FROM email_messages m JOIN emails e USING (email_id) WHERE e.source_id = ? ORDER BY seq",
        (source_id,),
    ).fetchall()


def test_plain_email_is_one_message(conn):
    raw = build_eml("Hello", body="Just one message.\nNo history.\n")
    res = ingest_eml(conn, raw, channel="eml_file")
    assert not res.duplicate and res.document_ids == []
    assert res.sha256 == ids.sha256_hex(raw) and res.source_id == ids.source_id(res.sha256)
    (m,) = messages(conn, res.source_id)
    assert (m["seq"], m["is_latest"]) == (1, 1)
    assert m["sender"] == "Sender <sender@example.invalid>"
    assert m["sent_utc"] == "2026-12-07T09:00:00+00:00"
    em = conn.execute("SELECT * FROM emails").fetchone()
    assert em["subject"] == "Hello" and db.unj(em["to_addrs"]) == ["Receiver <receiver@example.invalid>"]
    assert [h[0] for h in db.unj(em["headers_json"])][:5] == ["From", "To", "Subject", "Date", "Message-ID"]
    assert bytes(conn.execute("SELECT raw FROM sources").fetchone()[0]) == raw
    unit = conn.execute("SELECT * FROM units").fetchone()
    assert unit["unit_id"] == ids.unit_id(m["message_pk"], 1) and unit["kind"] == "email_message"
    assert unit["document_id"] is None and unit["page_no"] is None
    assert unit["revision_id"] == ids.revision_id("email", 1)
    assert unit["text"].startswith("From: Sender <sender@example.invalid>\nSent: Mon, 07 Dec 2026 09:00:00 +0000")
    assert unit["text"].endswith("Just one message.\nNo history.")


def test_original_message_thread_is_chronological_with_resolved_zone(conn):
    raw = build_eml("RE: Review", body=THREAD_ORIGINAL, sender="Finance Review Lead <lead@example.invalid>",
                    date="Thu, 03 Dec 2026 11:30:00 +0530")  # fmt: skip
    res = ingest_eml(conn, raw, channel="eml_file")
    ms = messages(conn, res.source_id)
    assert [m["seq"] for m in ms] == [1, 2, 3] and [m["is_latest"] for m in ms] == [0, 0, 1]
    assert [m["sender"] for m in ms] == [
        "Finance Review Lead <lead@example.invalid>",
        "Finance Analyst <analyst@example.invalid>",
        "Finance Review Lead <lead@example.invalid>",
    ]
    assert [m["sent_raw"] for m in ms[:2]] == ["1 December 2026 10:00 IST", "2 December 2026 14:00 IST"]
    # IST is ambiguous; it is resolved because the top-level Date header is +05:30
    assert [m["sent_utc"] for m in ms] == [
        "2026-12-01T04:30:00+00:00", "2026-12-02T08:30:00+00:00", "2026-12-03T06:00:00+00:00",
    ]  # fmt: skip
    assert [m["subject"] for m in ms] == ["Review", "RE: Review", "RE: Review"]
    assert ms[0]["body"] == "Please use the Core figures."
    assert ms[1]["body"] == "Which scope should we use?"
    assert ms[2]["body"].startswith("Hi team,") and ms[2]["body"].endswith("Lead")
    assert "Original Message" not in ms[2]["body"]
    body_text = conn.execute("SELECT body_text FROM emails").fetchone()[0]
    for m in ms:
        assert body_text[m["char_start"] : m["char_end"]] == m["body"]
    assert conn.execute("SELECT COUNT(*) FROM units WHERE kind = 'email_message'").fetchone()[0] == 3


def test_ambiguous_zone_is_left_unresolved_when_header_offset_does_not_match(conn):
    raw = build_eml("RE: Review", body=THREAD_ORIGINAL, date="Thu, 03 Dec 2026 06:00:00 -0500")
    res = ingest_eml(conn, raw, channel="eml_file")
    ms = messages(conn, res.source_id)
    assert [m["sent_utc"] for m in ms[:2]] == [None, None]
    assert ms[0]["sent_raw"] == "1 December 2026 10:00 IST"


def test_outlook_header_block_without_separator_line():
    body = (
        "Thanks, approved.\n\n"
        "________________________________\n"
        "From: Jane Doe <jane@example.invalid>\n"
        "Sent: Tuesday, December 1, 2026 10:00 AM\n"
        "To: Bob Roe <bob@example.invalid>; Carol <carol@example.invalid>\n"
        "Cc: Dan <dan@example.invalid>\n"
        "Subject: Budget\n\n"
        "Can you approve the budget?\n"
    )
    top, quoted = split_body(body)
    assert top.body == "Thanks, approved."
    assert quoted.style == "header_block" and quoted.sender == "Jane Doe <jane@example.invalid>"
    assert quoted.recipients.startswith("Bob Roe") and quoted.cc == "Dan <dan@example.invalid>"
    assert quoted.sent_raw == "Tuesday, December 1, 2026 10:00 AM" and quoted.subject == "Budget"
    assert quoted.body == "Can you approve the budget?"
    assert parse_sent(quoted.sent_raw, 330).utc is None  # no zone written: not guessed


def test_on_wrote_with_nested_quotes():
    body = (
        "Third message.\n\n"
        "On Wed, 2 Dec 2026 at 14:00 +0000, Bob Roe <bob@example.invalid> wrote:\n"
        "> Second message.\n"
        ">\n"
        "> On Tue, Dec 1, 2026 at 10:00 AM Jane Doe <jane@example.invalid> wrote:\n"
        ">> First message,\n"
        ">> two lines.\n"
    )
    segs = split_body(body)
    assert [s.body for s in segs] == ["Third message.", "Second message.", "First message,\ntwo lines."]
    assert segs[1].sender == "Bob Roe <bob@example.invalid>" and segs[1].sent_raw == "Wed, 2 Dec 2026 at 14:00 +0000"
    assert parse_sent(segs[1].sent_raw).utc == "2026-12-02T14:00:00+00:00"
    assert segs[2].sender == "Jane Doe <jane@example.invalid>" and segs[2].sent_raw == "Tue, Dec 1, 2026 at 10:00 AM"
    start, end = segs[2].span
    assert body[start:end] == ">> First message,\n>> two lines."


def test_wrapped_on_wrote_and_bottom_posted_reply():
    body = (
        "On 1 Dec 2026, at 10:00, Jane Doe\n<jane@example.invalid> wrote:\n\n"
        "> What is the deadline?\n\n"
        "It is Friday.\n"
    )
    top, quoted = split_body(body)
    assert top.body == "It is Friday."
    assert quoted.body == "What is the deadline?" and quoted.sender == "Jane Doe <jane@example.invalid>"
    assert quoted.sent_raw == "1 Dec 2026, at 10:00"


def test_quote_prefix_without_attribution_and_forwarded_block():
    top, quoted = split_body("See below.\n\n> quoted line one\n> quoted line two\n")
    assert top.body == "See below." and quoted.body == "quoted line one\nquoted line two"
    assert quoted.sender is None and quoted.style == "quote_prefix"
    fwd = (
        "FYI\n\n---------- Forwarded message ---------\nFrom: A <a@example.invalid>\n"
        "Date: Tue, Dec 1, 2026 at 10:00 AM\nSubject: Hi\nTo: B <b@example.invalid>\n\nOriginal text.\n"
    )
    top, quoted = split_body(fwd)
    assert top.body == "FYI" and quoted.sender == "A <a@example.invalid>" and quoted.body == "Original text."
    assert len(split_body("-----Original Message-----\nFrom: x@example.invalid\n\nonly a forward\n")) == 2
    assert len(split_body("From: is a word I use.\nOn the other hand nothing is quoted here:\n")) == 1


@pytest.mark.parametrize(
    ("raw", "context", "expected"),
    [
        ("2 December 2026 14:00 IST", 330, "2026-12-02T08:30:00+00:00"),
        ("2 December 2026 14:00 IST", 60, "2026-12-02T13:00:00+00:00"),
        ("2 December 2026 14:00 IST", None, None),
        ("2 December 2026 14:00 IST", -300, None),
        ("Thu, 03 Dec 2026 11:30:00 +0530", None, "2026-12-03T06:00:00+00:00"),
        ("Wednesday, December 2, 2026 2:00 PM", 330, None),
        ("Wednesday, December 2, 2026 2:00 PM PDT", None, "2026-12-02T21:00:00+00:00"),
        ("2026-12-02T14:00:00Z", None, "2026-12-02T14:00:00+00:00"),
        ("2026-12-02 14:00 UTC+05:30", None, "2026-12-02T08:30:00+00:00"),
        ("02/12/2026 14:00 +0000", None, None),  # day/month order unknown
        ("13/12/2026 14:00 GMT", None, "2026-12-13T14:00:00+00:00"),
        ("2 December 2026 14:00 (India Standard Time)", None, "2026-12-02T08:30:00+00:00"),
        ("2 December 2026 14:00 XYZT", 330, None),
        ("2 December 2026", 330, None),
        ("sometime last week", 330, None),
    ],
)
def test_parse_sent(raw, context, expected):
    assert parse_sent(raw, context).utc == expected
    assert parse_sent(raw, context).raw == raw


def test_attachments_come_from_the_mime_parts(conn):
    pdf = make_pdf("attachment test")
    png = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 4
    raw = build_eml("With files", [("report.pdf", "application/pdf", pdf), ("logo.png", "image/png", png)])
    res = ingest_eml(conn, raw, channel="eml_file")
    rows = conn.execute("SELECT * FROM documents ORDER BY part_index").fetchall()
    assert [r["filename"] for r in rows] == ["report.pdf", "logo.png"]
    assert [bytes(r["bytes"]) for r in rows] == [pdf, png]
    assert [r["sha256"] for r in rows] == [ids.sha256_hex(pdf), ids.sha256_hex(png)]
    assert all(r["status"] == "received" and r["transfer_encoding"] == "base64" for r in rows)
    assert rows[0]["document_id"] == ids.document_id(res.sha256, rows[0]["part_index"], ids.sha256_hex(pdf))
    tree = db.unj(conn.execute("SELECT mime_tree FROM emails").fetchone()[0])
    leaves = {c["index"]: c for c in tree["children"]}
    assert leaves[rows[0]["part_index"]]["sha256"] == ids.sha256_hex(pdf)
    assert leaves[rows[0]["part_index"]]["size"] == len(pdf)
    assert tree["children"][0]["role"] == "body_text"
    rb = verify_readback(conn, res.source_id)
    assert rb["ok"] and rb["separate_connection"]
    assert all(d["match"] and d["mime_part_match"] for d in rb["documents"])
    assert rb["counts"]["documents"] == 2 and rb["counts"]["email_messages"] == 1


def test_duplicate_delivery_adds_no_rows(conn):
    raw = build_eml("Dup", [("a.pdf", "application/pdf", make_pdf())], body=THREAD_ORIGINAL)
    first = ingest_eml(conn, raw, channel="eml_file")
    before = table_counts(conn)
    again = ingest_eml(conn, raw, channel="smtp")
    assert again.duplicate and not first.duplicate
    assert (again.source_id, again.email_id, again.document_ids) == (first.source_id, first.email_id, first.document_ids)
    assert table_counts(conn) == before
    row = conn.execute("SELECT delivery_count, channel FROM sources").fetchone()
    assert (row["delivery_count"], row["channel"]) == (2, "eml_file")
    assert ingest_eml(conn, raw, channel="eml_file").delivery_count == 3


def test_failed_write_mid_transaction_leaves_no_rows(conn, monkeypatch):
    from docintel.intake import store

    raw = build_eml("Fails", [("a.pdf", "application/pdf", make_pdf())], body=THREAD_ORIGINAL)
    real_upsert = db.upsert

    def exploding(c, table, row, key):
        if table == "units":
            raise RuntimeError("disk full (simulated)")
        return real_upsert(c, table, row, key)

    monkeypatch.setattr(store.db, "upsert", exploding)
    with pytest.raises(RuntimeError, match="simulated"):
        ingest_eml(conn, raw, channel="eml_file")
    assert all(v == 0 for v in table_counts(conn).values())
    receipt = conn.execute("SELECT stage, status, error FROM stage_receipts").fetchone()
    assert (receipt["stage"], receipt["status"]) == ("intake", "failed") and "simulated" in receipt["error"]

    monkeypatch.setattr(store.db, "upsert", real_upsert)  # the retry then succeeds, as a first delivery
    res = ingest_eml(conn, raw, channel="eml_file")
    assert not res.duplicate and res.delivery_count == 1 and res.message_count == 3


def test_readback_detects_changed_bytes_and_export_round_trips(conn, tmp_path):
    pdf = make_pdf("export me")
    raw = build_eml("Export", [("../../evil name.pdf", "application/pdf", pdf)])
    res = ingest_eml(conn, raw, channel="eml_file")
    out = export_original(conn, res.source_id, tmp_path / "out")
    assert out["ok"] and len(out["files"]) == 2
    eml_file, att_file = (tmp_path / "out" / f"{res.source_id}.eml"), out["files"][1]["path"]
    assert eml_file.read_bytes() == raw
    assert Path(att_file).read_bytes() == pdf and (tmp_path / "out").samefile(att_file.rsplit("/", 1)[0])

    conn.execute("UPDATE documents SET bytes = ? WHERE document_id = ?", (pdf + b"x", res.document_ids[0]))
    rb = verify_readback(conn, res.source_id)
    assert not rb["ok"] and any("do not match" in m for m in rb["mismatches"])
    assert not verify_readback(conn, "src_missing")["ok"]


def test_not_an_email_is_rejected_and_nothing_is_stored(conn):
    for junk in (b"", b"\x00\x01\x02 this is not an email\n\nat all"):
        with pytest.raises(IntakeError):
            ingest_eml(conn, junk, channel="eml_file")
    assert all(v == 0 for v in table_counts(conn).values())
    assert conn.execute("SELECT COUNT(*) FROM stage_receipts WHERE status = 'failed'").fetchone()[0] == 2


def test_message_cut_off_in_transit_marks_the_attachment_incomplete(conn):
    raw = build_eml("Cut", [("big.pdf", "application/pdf", make_pdf(pad_to=40_000))])
    cut = raw[: len(raw) - 9_001]
    parsed = parse_email(cut)
    assert parsed.attachments[0].incomplete
    res = ingest_eml(conn, cut, channel="smtp")
    reason = conn.execute("SELECT status_reason FROM documents WHERE document_id = ?", (res.document_ids[0],)).fetchone()[0]
    assert "incomplete" in reason


def test_html_only_body_and_encoded_headers(conn):
    from email.message import EmailMessage

    msg = EmailMessage()
    msg["From"] = "Zoë Müller <zoe@example.invalid>"
    msg["To"] = "a@example.invalid, B <b@example.invalid>"
    msg["Cc"] = "c@example.invalid"
    msg["Subject"] = "Grüße – status"
    msg["Date"] = "Mon, 07 Dec 2026 09:00:00 +0100"
    msg.set_content("<html><body><p>Hello</p><p>World &amp; all</p><script>x()</script></body></html>", subtype="html")
    res = ingest_eml(conn, msg.as_bytes(), channel="eml_file")
    em = conn.execute("SELECT * FROM emails WHERE source_id = ?", (res.source_id,)).fetchone()
    assert em["subject"] == "Grüße – status" and em["from_addr"] == "Zoë Müller <zoe@example.invalid>"
    assert db.unj(em["to_addrs"]) == ["a@example.invalid", "B <b@example.invalid>"]
    assert db.unj(em["cc_addrs"]) == ["c@example.invalid"] and em["date_utc"] == "2026-12-07T08:00:00+00:00"
    assert "<p>Hello</p>" in em["body_html"] and em["body_text"].split() == ["Hello", "World", "&", "all"]
    assert db.unj(em["mime_tree"])["body_text_origin"] == "derived_from_html"
