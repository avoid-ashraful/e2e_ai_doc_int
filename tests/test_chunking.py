"""Chunking invariants on the synthetic source (tests/test_chunking_support.py)."""

from __future__ import annotations

import json

import pytest
from test_chunking_support import DOC_ID, SOURCE_ID, build_source, fresh_db

from docintel import ids
from docintel.chunking import (
    ChunkConfig,
    chunk_source,
    content_sha256,
    is_eligible,
    verify_chunks,
)


@pytest.fixture
def conn(tmp_path):
    c = fresh_db(tmp_path / "t.sqlite3")
    yield c
    c.close()


def chunks(conn, where="1=1", args=()):
    rows = conn.execute(f"SELECT * FROM chunks WHERE source_id = ? AND {where} ORDER BY seq", (SOURCE_ID, *args)).fetchall()
    return [dict(r) | {"meta": json.loads(r["meta_json"])} for r in rows]


def owner(conn, name):
    unit_id = build_source.units[name]
    row = conn.execute(
        "SELECT c.* FROM chunk_units cu JOIN chunks c USING (chunk_id) WHERE cu.unit_id = ? AND cu.role = 'primary'",
        (unit_id,),
    ).fetchall()
    assert len(row) == 1, f"{name} must be primary in exactly one chunk"
    return dict(row[0]) | {"meta": json.loads(row[0]["meta_json"])}


def test_every_unit_is_primary_in_exactly_one_chunk(conn):
    result = chunk_source(conn, SOURCE_ID, run_id="run_t")
    assert result.ok, result.problems
    n_units = conn.execute("SELECT COUNT(*) FROM units WHERE source_id = ?", (SOURCE_ID,)).fetchone()[0]
    per_unit = conn.execute(
        "SELECT u.unit_id, COUNT(cu.chunk_id) FROM units u LEFT JOIN chunk_units cu ON cu.unit_id = u.unit_id"
        " AND cu.role = 'primary' WHERE u.source_id = ? GROUP BY u.unit_id",
        (SOURCE_ID,),
    ).fetchall()
    assert len(per_unit) == n_units == result.units == result.primary_links
    assert all(n == 1 for _, n in per_unit)
    assert conn.execute(
        "SELECT COUNT(*) FROM chunks c WHERE NOT EXISTS (SELECT 1 FROM chunk_units cu WHERE cu.chunk_id = c.chunk_id"
        " AND cu.role = 'primary')"
    ).fetchone()[0] == 0
    assert result.by_kind == {"email_message": 3, "figure": 2, "footnotes": 1, "narrative": 5, "page_furniture": 5, "table": 3}
    check = verify_chunks(conn, SOURCE_ID)
    assert check["ok"] and check["chunks"] == 19
    receipt = conn.execute("SELECT * FROM stage_receipts WHERE stage = 'chunk'").fetchone()
    assert receipt["status"] == "ok" and receipt["run_id"] == "run_t"
    assert json.loads(receipt["counts_json"])["units"] == n_units
    assert conn.execute("SELECT COUNT(*) FROM failures").fetchone()[0] == 0


def test_ids_and_hashes_follow_the_contract_and_rerun_is_identical(conn):
    chunk_source(conn, SOURCE_ID)
    first = {c["chunk_id"]: (c["content_sha256"], c["seq"], c["text"], c["context_text"]) for c in chunks(conn)}
    links = conn.execute("SELECT chunk_id, unit_id, role FROM chunk_units ORDER BY 1, 2").fetchall()
    for c in chunks(conn):
        assert c["chunk_id"] == ids.chunk_id(SOURCE_ID, c["revision_id"], c["meta"]["primary_unit_ids"])
        assert c["content_sha256"] == content_sha256(c["text"], c["context_text"])
    again = chunk_source(conn, SOURCE_ID)
    assert (again.created, again.changed, again.removed, again.unchanged) == (0, 0, 0, len(first))
    assert {c["chunk_id"]: (c["content_sha256"], c["seq"], c["text"], c["context_text"]) for c in chunks(conn)} == first
    assert [tuple(r) for r in conn.execute("SELECT chunk_id, unit_id, role FROM chunk_units ORDER BY 1, 2")] == [tuple(r) for r in links]


def test_section_run_continues_across_the_page_break_and_is_split_at_unit_boundaries(conn):
    chunk_source(conn, SOURCE_ID)
    first, second = owner(conn, "p1"), owner(conn, "p4")
    assert first["chunk_id"] == owner(conn, "h_top")["chunk_id"] == owner(conn, "h_overview")["chunk_id"] == owner(conn, "p3")["chunk_id"]
    assert (first["page_start"], first["page_end"]) == (1, 2)  # page header/footer did not end the run
    assert first["text"].startswith("# Annual Report\n\n## Overview\n\nParagraph 1")
    assert first["next_chunk_id"] == second["chunk_id"] and second["prev_chunk_id"] == first["chunk_id"]
    assert second["meta"]["part"] == {"index": 2, "of": 2}
    assert json.loads(second["section_path"]) == ["Annual Report", "Overview"]
    assert "Section: Annual Report > Overview" in second["context_text"]
    # the continuation repeats its headings as context only, never as owned content
    context = {r[0] for r in conn.execute("SELECT unit_id FROM chunk_units WHERE chunk_id = ? AND role = 'context'", (second["chunk_id"],))}
    assert context == {build_source.units["h_top"], build_source.units["h_overview"]}
    assert "## Overview" not in second["text"]
    assert len(first["text"]) <= 1600 + 20


def test_lead_in_line_stays_with_the_list_it_introduces(conn):
    chunk_source(conn, SOURCE_ID, config=ChunkConfig(soft_chars=900, min_tail_chars=0))
    lead = owner(conn, "p_leadin")
    assert lead["chunk_id"] == owner(conn, "li1")["chunk_id"] == owner(conn, "li2")["chunk_id"]
    assert lead["chunk_id"] != owner(conn, "p4")["chunk_id"]
    assert verify_chunks(conn, SOURCE_ID)["ok"]


def test_heading_is_never_stranded(conn):
    chunk_source(conn, SOURCE_ID)
    for c in chunks(conn, "kind = 'narrative'"):
        last = c["meta"]["primary_unit_ids"][-1]
        kind = conn.execute("SELECT kind FROM units WHERE unit_id = ?", (last,)).fetchone()[0]
        assert kind != "heading" or c["meta"].get("heading_only"), c["text"]
    # a heading directly followed by a table travels with the table
    table = owner(conn, "h_sofp")
    assert table["kind"] == "table" and table["chunk_id"] == owner(conn, "t1")["chunk_id"]
    assert table["text"].startswith("## Statement of Financial Position")
    # nothing follows the last heading: it is its own flagged chunk, not appended to other content
    end = owner(conn, "h_end")
    assert end["meta"]["heading_only"] is True and end["meta"]["primary_unit_ids"] == [build_source.units["h_end"]]
    assert owner(conn, "h_contacts")["chunk_id"] == owner(conn, "p_contact")["chunk_id"]


def test_table_fragments_are_linked_and_values_keep_their_headers(conn):
    chunk_source(conn, SOURCE_ID)
    t1, t2, t3 = owner(conn, "t1"), owner(conn, "t2"), owner(conn, "t3")
    assert {t1["kind"], t2["kind"], t3["kind"]} == {"table"}
    assert t1["logical_table_id"] == t2["logical_table_id"] == t3["logical_table_id"] == t1["table_id"]
    assert (t1["prev_chunk_id"], t1["next_chunk_id"]) == (None, t2["chunk_id"])
    assert (t2["prev_chunk_id"], t2["next_chunk_id"]) == (t1["chunk_id"], t3["chunk_id"])
    assert (t3["prev_chunk_id"], t3["next_chunk_id"]) == (t2["chunk_id"], None)
    siblings = [t1["chunk_id"], t2["chunk_id"], t3["chunk_id"]]
    assert t1["meta"]["sibling_chunk_ids"] == t2["meta"]["sibling_chunk_ids"] == t3["meta"]["sibling_chunk_ids"] == siblings
    assert t2["meta"]["fragment"] == {"index": 2, "of": 3}
    # markdown and the linearised form are both owned text; each value is bound to row and column headers
    assert "| Total non-current assets | 12,434 | 19,252 | 22,717 |" in t1["text"]
    assert "Total non-current assets | 31 March 2025 Core Department: 12,434; 31 March 2025 Departmental Group: 19,252" in t1["text"]
    # the continuation fragment has no header cells: the first fragment's headers are carried
    assert "Total assets | 31 March 2025 Core Department: 27,000; 31 March 2025 Departmental Group: 28,873" in t2["text"]
    assert "Total assets less liabilities | " in t3["text"] and "31 March 2025 Departmental Group: (163,470)" in t3["text"]
    ctx = t2["context_text"]
    assert "Table: " not in ctx  # the fragment itself has no title ...
    assert 'fragment 2 of 3 of one logical table "Statement of Financial Position as at 31 March 2025"' in ctx
    assert "printed across pages 2, 3, 4" in ctx
    assert "Column headers carried over from page 2: 31 March 2025 | Core Department; 31 March 2025 | Departmental Group" in ctx
    assert "Unit scale: £000" in ctx and "Page: 3" in ctx
    assert "carried over" not in t1["context_text"] and "Table: Statement of Financial Position as at 31 March 2025" in t1["context_text"]
    assert "28,873" not in ctx  # context is never owned content
    context = [r[0] for r in conn.execute("SELECT unit_id FROM chunk_units WHERE chunk_id = ? AND role = 'context'", (t2["chunk_id"],))]
    assert context == [build_source.units["t1"]]
    # the scale note linked to the table by parent_unit_id sits in the table's chunk
    assert owner(conn, "t_note")["chunk_id"] == t1["chunk_id"] and "Caption: All figures in £000" in t1["text"]
    assert t3["meta"]["uncertain_cells"] == [ids.cell_id(t3["table_id"], 0, 1)]


def test_figure_caption_and_chart_text_form_one_chunk(conn):
    chunk_source(conn, SOURCE_ID)
    fig = owner(conn, "fig")
    assert fig["kind"] == "figure"
    assert {owner(conn, n)["chunk_id"] for n in ("fig_cap", "fig_a", "fig_b")} == {fig["chunk_id"]}
    assert fig["text"] == "Caption: Figure 2: Group total assets, 2023-24 and 2024-25\n2024-25: £28.9bn\n2023-24: £30.2bn"
    assert fig["meta"]["eligible"] is True
    picture = owner(conn, "pic")
    assert picture["kind"] == "figure" and picture["text"] == "" and picture["meta"]["eligible"] is False
    assert picture["meta"]["eligible_reason"] == "no text content"


def test_footnotes_and_page_furniture(conn):
    chunk_source(conn, SOURCE_ID)
    linked = owner(conn, "fn_linked")
    assert linked["kind"] == "narrative" and linked["chunk_id"] == owner(conn, "p4")["chunk_id"]
    assert "[footnote] 2 Debt management figures" in linked["text"]
    loose = owner(conn, "fn_unlinked")
    assert loose["kind"] == "footnotes" and (loose["page_start"], loose["page_end"]) == (1, 1)
    assert "Section: Annual Report > Overview" in loose["context_text"]
    furniture = chunks(conn, "kind = 'page_furniture'")
    assert [c["page_start"] for c in furniture] == [1, 2, 3, 4, 5]
    assert all(c["meta"]["eligible"] is False for c in furniture)
    page1 = furniture[0]
    assert page1["text"] == "Performance Report\nAnnual Report and Accounts 2024-25\n11"
    assert "Printed page label: 11" in page1["context_text"]
    assert is_eligible("page_furniture", "Performance Report") == (False, "page furniture (running header / footer / page number)")
    assert is_eligible("narrative", "text")[0] and not is_eligible("figure", " -- ")[0]


def test_email_chunks_carry_chronology(conn):
    chunk_source(conn, SOURCE_ID)
    emails = chunks(conn, "kind = 'email_message'")
    assert [c["meta"]["email"]["seq"] for c in emails] == [1, 2, 3] == [c["seq"] for c in emails]
    assert [c["meta"]["email"]["is_latest"] for c in emails] == [False, False, True]
    assert all(c["meta"]["email"]["of"] == 3 and c["email_id"] and c["document_id"] is None for c in emails)
    first, last = emails[0], emails[-1]
    assert first["meta"]["email"]["sent_utc"] == "2026-12-01T04:30:00+00:00"
    assert first["meta"]["email"]["sent_raw"] == "1 December 2026 10:00 IST"
    assert len(first["meta"]["email"]["superseded_by"]) == 2 and last["meta"]["email"]["superseded_by"] == []
    assert "message 1 of 3" in first["context_text"] and "EARLIER message" in first["context_text"]
    assert "message 3 of 3" in last["context_text"] and "LATEST message" in last["context_text"]
    assert "Sent: Thu, 03 Dec 2026 11:30:00 +0530 (UTC 2026-12-03T06:00:00+00:00)" in last["context_text"]
    assert "core-only figures is withdrawn" in last["text"]


def test_uncertain_units_propagate(conn):
    chunk_source(conn, SOURCE_ID)
    assert owner(conn, "p4")["meta"]["uncertain_units"] == [build_source.units["p4"]]
    assert owner(conn, "p1")["meta"]["uncertain_units"] == []


def test_rechunk_with_other_settings_replaces_chunks_without_leftovers(conn):
    chunk_source(conn, SOURCE_ID)
    before = {c["chunk_id"] for c in chunks(conn)}
    result = chunk_source(conn, SOURCE_ID, config=ChunkConfig(soft_chars=600))
    after = {c["chunk_id"] for c in chunks(conn)}
    assert result.ok and result.removed == len(before - after) > 0 and result.created == len(after - before) > 0
    assert verify_chunks(conn, SOURCE_ID)["ok"]
    assert conn.execute("SELECT COUNT(*) FROM chunk_units WHERE chunk_id NOT IN (SELECT chunk_id FROM chunks)").fetchone()[0] == 0


def test_unit_that_cannot_be_chunked_is_a_failure_not_a_silent_drop(conn):
    a, b = build_source.units["p1"], build_source.units["p2"]
    conn.execute("UPDATE units SET parent_unit_id = ? WHERE unit_id = ?", (b, a))
    conn.execute("UPDATE units SET parent_unit_id = ? WHERE unit_id = ?", (a, b))  # a link cycle
    result = chunk_source(conn, SOURCE_ID, run_id="run_bad")
    assert result.status == "failed" and not result.ok
    failed = {r["unit_id"]: r["code"] for r in conn.execute("SELECT unit_id, code FROM failures WHERE stage = 'chunk'")}
    assert failed == {a: "unit_not_chunked", b: "unit_not_chunked"}
    receipt = conn.execute("SELECT status, error, detail_json FROM stage_receipts WHERE stage = 'chunk'").fetchone()
    assert receipt["status"] == "failed" and "could not be chunked" in receipt["error"]
    assert set(json.loads(receipt["detail_json"])["failed_unit_ids"]) == {a, b}


def test_unknown_source_fails_with_a_receipt(conn):
    with pytest.raises(ValueError, match="not found"):
        chunk_source(conn, "src_missing")
    assert conn.execute("SELECT status FROM stage_receipts WHERE stage = 'chunk'").fetchone()[0] == "failed"


def test_document_id_is_recorded_on_document_chunks(conn):
    chunk_source(conn, SOURCE_ID)
    assert {c["document_id"] for c in chunks(conn, "kind <> 'email_message'")} == {DOC_ID}
