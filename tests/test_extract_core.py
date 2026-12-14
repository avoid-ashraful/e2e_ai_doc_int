"""Unit tests of the DB-free extraction rules: numbers, header paths, geometry, reconciliation,
continuation linking, VLM alignment."""

from __future__ import annotations

import pytest

from docintel.extract import geometry as geo
from docintel.extract import tables as tb
from docintel.extract import vlm
from docintel.extract.cli import parse_pages
from docintel.extract.models import Cell, PageExtraction, Table, Unit
from docintel.extract.reconcile import reconcile


# ---------------------------------------------------------------- number normalisation
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("(1,234)", "-1234"),
        ("1,234", "1234"),
        ("-4", "-4"),
        ("−4.5", "-4.5"),
        ("1,234.50", "1234.50"),
        ("12.5%", "12.5"),
        ("£2.26bn", "2.26"),
        ("(0.0)", "0.0"),
        ("(1,234", None),
        ("SoCTE", None),
        ("", None),
        ("–", None),
        ("7 & 9", None),
    ],
)
def test_parse_numeric(text, expected):
    assert tb.parse_numeric(text) == expected


def test_dash_is_a_value_not_a_number():
    assert tb.is_dash("–") and tb.is_dash("-") and not tb.is_dash("-4")


def test_find_unit_scale():
    assert tb.find_unit_scale(None, "In £m") == "£m"
    assert tb.find_unit_scale("Figure 2: Assets (£bn)") == "£bn"
    assert tb.find_unit_scale("Staff costs") is None


# ---------------------------------------------------------------- header paths
def statement_table() -> Table:
    cells = [
        Cell(0, 0, ""), Cell(0, 1, ""), Cell(0, 2, "2024-25", col_span=2), Cell(0, 4, "2023-24", col_span=2),
        Cell(1, 0, "In £m"), Cell(1, 1, "Note"), Cell(1, 2, "Core"), Cell(1, 3, "Group"),
        Cell(1, 4, "Core"), Cell(1, 5, "Group"),
        Cell(2, 0, "Current assets"), *[Cell(2, k, "") for k in range(1, 6)],
        Cell(3, 0, "Inventory"), Cell(3, 1, "7"), Cell(3, 2, "23"), Cell(3, 3, "(24)"),
        Cell(3, 4, "–"), Cell(3, 5, "1,128"),
        Cell(4, 0, "Total"), Cell(4, 1, ""), Cell(4, 2, "23"), Cell(4, 3, "(24)"), Cell(4, 4, "0"), Cell(4, 5, "1,128"),
    ]  # fmt: skip
    return Table(n_rows=5, n_cols=6, cells=cells)


def test_header_rows_and_column_paths():
    t = statement_table()
    tb.annotate(t)
    assert t.header_rows == 2
    assert tb.column_labels(t) == [
        "In £m", "Note", "2024-25 | Core", "2024-25 | Group", "2023-24 | Core", "2023-24 | Group",
    ]  # fmt: skip
    assert t.unit_scale == "£m"
    by = {(c.row, c.col): c for c in t.cells}
    assert by[(3, 3)].numeric_value == "-24"
    assert by[(3, 3)].col_label == "2024-25 | Group"
    assert by[(3, 3)].row_label == "Inventory" and by[(3, 3)].readings["_row_group"] == "Current assets"
    assert by[(2, 0)].row_label == "Current assets" and "_row_group" not in by[(2, 0)].readings
    assert by[(3, 5)].numeric_value == "1128"
    # the note column is a reference, never an amount
    assert by[(3, 1)].numeric_value is None and by[(3, 1)].text == "7"
    assert "| Inventory | 7 | 23 | (24) |" in t.markdown


def test_group_heading_row_is_not_a_header_row():
    t = Table(n_rows=3, n_cols=2, cells=[
        Cell(0, 0, "Item"), Cell(0, 1, "Amount"), Cell(1, 0, "Assets"), Cell(1, 1, ""), Cell(2, 0, "Cash"), Cell(2, 1, "5"),
    ])  # fmt: skip
    assert tb.detect_header_rows(t) == 1


# ---------------------------------------------------------------- rotation / bbox mapping
@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_box_round_trip(rotation):
    w, h = 595.0, 842.0
    box = (100.0, 200.0, 180.0, 230.0)
    up = geo.box_to_upright(box, w, h, rotation)
    back = geo.box_to_displayed(up, w, h, rotation)
    assert back == pytest.approx(box)
    uw, uh = geo.upright_size(w, h, rotation)
    assert 0 <= up[0] < up[2] <= uw and 0 <= up[1] < up[3] <= uh


def test_rotation_90_mapping_is_the_documented_one():
    # content_rotation 90 = turn the displayed page 90 degrees clockwise to read it; the displayed
    # bottom-left corner becomes the upright top-left corner
    w, h = 595.0, 842.0
    assert geo.point_to_upright(0, h, w, h, 90) == (0, 0)
    assert geo.point_to_displayed(0, 0, w, h, 90) == (0, h)
    assert geo.norm_rotation(88.7) == 90 and geo.norm_rotation(-90) == 270 and geo.norm_rotation(359) == 0


# ---------------------------------------------------------------- reconciliation rules
def test_all_readers_agree_is_verified():
    r = reconcile({"a": ["Total", "1,234"], "b": ["Total", "1,234"]}, primary="a")
    assert r.verified and not r.uncertain and r.text == "Total 1,234"


def test_punctuation_ignored_for_words_but_not_numbers_and_case_matters():
    assert reconcile({"a": ["assets."], "b": ["assets"]}, primary="a").verified
    assert reconcile({"a": ["1,234"], "b": ["1.234"]}, primary="a").uncertain
    assert reconcile({"a": ["(21)"], "b": ["21"]}, primary="a").uncertain
    assert reconcile({"a": ["SOCTE"], "b": ["SoCTE"]}, primary="a").uncertain


def test_numeric_disagreement_is_flagged_even_with_a_majority():
    r = reconcile({"a": ["(27)"], "b": ["(21)"], "c": ["(21)"]}, primary="a")
    assert r.text == "(21)" and r.uncertain and not r.verified
    assert "'(27)'" in r.note and "'(21)'" in r.note


def test_word_disagreement_outvoted_by_two_of_three_is_not_flagged():
    r = reconcile({"a": ["Treasury"], "b": ["Treasury"], "c": ["Treasurv"]}, primary="a")
    assert r.text == "Treasury" and not r.uncertain


def test_two_readers_disagreeing_keep_primary_and_flag():
    r = reconcile({"a": ["41"], "b": ["4]"]}, primary="a")
    assert r.text == "41" and r.uncertain


def test_tiebreak_reader_decides_without_majority_and_flags():
    r = reconcile({"a": ["71"], "b": ["a"], "vlm": ["11"]}, primary="a", tiebreak=("vlm",))
    assert r.text == "11" and r.uncertain
    r = reconcile({"a": ["71"], "b": ["a"], "vlm": ["11"]}, primary="a")
    assert r.text == "71" and r.uncertain


def test_currency_symbol_beats_letter():
    r = reconcile({"a": ["Em"], "b": ["£m"]}, primary="a")
    assert r.text == "£m" and r.uncertain


def test_split_differently_is_agreement():
    assert reconcile({"a": ["HM", "Treasury"], "b": ["HMTreasury"]}, primary="a").verified


def test_longer_reading_of_one_token_competes_as_a_whole():
    r = reconcile({"a": ["789"], "b": ["729"], "vlm": ["7", "&", "9"]}, primary="a", tiebreak=("vlm",))
    assert r.text == "7 & 9" and r.uncertain


def test_single_reader_token_not_added_to_text_but_named():
    r = reconcile({"a": ["Net", "assets"], "b": ["Net", "assets", "99"]}, primary="a")
    assert r.text == "Net assets" and r.uncertain and "99" in r.note


def test_empty_cell_filled_from_one_reader_only_and_flagged():
    r = reconcile(
        {"a": [], "b": ["_"], "vlm": ["–"]}, primary="a", allow_single_reader_fill=True, tiebreak=("vlm",)
    )
    assert r.text == "–" and r.uncertain
    r = reconcile({"a": [], "b": ["8"], "vlm": ["8"]}, primary="a", allow_single_reader_fill=True)
    assert r.text == "8" and r.uncertain  # the primary reader did not see it: stays flagged


def test_absent_reader_takes_no_part():
    r = reconcile({"a": ["12"], "b": None}, primary="a")
    assert r.text == "12" and not r.verified and not r.uncertain


def test_number_only_the_primary_read_is_flagged():
    r = reconcile({"a": ["Note", "12"], "b": ["Note"]}, primary="a")
    assert r.text == "Note 12" and r.uncertain


# ---------------------------------------------------------------- continuation linking
def simple_table(header: list[str] | None, rows: list[list[str]]) -> Table:
    cells: list[Cell] = []
    all_rows = ([header] if header else []) + rows
    for r, row in enumerate(all_rows):
        for c, text in enumerate(row):
            cells.append(Cell(r, c, text, is_col_header=bool(header) and r == 0))
    t = Table(n_rows=len(all_rows), n_cols=len(all_rows[0]), cells=cells)
    tb.annotate(t)
    return t


def page(no: int, units: list[Unit]) -> PageExtraction:
    return PageExtraction(page_no=no, width_pt=595, height_pt=842, units=units)


def tid(p: PageExtraction, t: Table) -> str:
    return f"p{p.page_no}:t{p.tables.index(t)}"


HEAD = ["Item", "2025", "2024"]


def test_continuation_same_headers_no_new_title():
    t1 = simple_table(HEAD, [["Cash", "1", "2"]])
    t1.title = "Note 7 Receivables"
    t2 = simple_table(HEAD, [["Loans", "3", "4"]])
    p1 = page(1, [Unit("heading", "Note 7 Receivables"), Unit("table", "", table=t1), Unit("page_footer", "1")])
    p2 = page(2, [Unit("page_header", "Accounts"), Unit("table", "", table=t2), Unit("paragraph", "After.")])
    assert tb.link_continuations([p1, p2], tid) == 1
    assert t1.continues_to == "p2:t0" and t2.continues_from == "p1:t0"
    assert t2.logical_table_id == t1.logical_table_id == "p1:t0"
    assert t2.title == "Note 7 Receivables" and t2.meta["title_inherited"]
    assert tb.link_continuations([p1, p2], tid) == 1  # idempotent


def test_headerless_continuation_inherits_column_labels():
    t1 = simple_table(HEAD, [["Cash", "1", "2"]])
    t2 = simple_table(None, [["Loans", "3", "4"], ["Other", "5", "6"]])
    p1 = page(1, [Unit("table", "", table=t1)])
    p2 = page(2, [Unit("table", "", table=t2)])
    assert tb.link_continuations([p1, p2], tid) == 1
    assert {c.col_label for c in t2.cells if c.col == 1} == {"2025"}


def test_no_link_when_text_follows_first_table_or_title_is_new_or_columns_differ():
    t1 = simple_table(HEAD, [["Cash", "1", "2"]])
    t2 = simple_table(HEAD, [["Loans", "3", "4"]])
    p1 = page(1, [Unit("table", "", table=t1), Unit("paragraph", "Commentary after the table. " * 10)])
    p2 = page(2, [Unit("table", "", table=t2)])
    assert tb.link_continuations([p1, p2], tid) == 0 and t2.continues_from is None

    t1.title = "Note 7 Receivables"
    p1 = page(1, [Unit("table", "", table=t1)])
    p2 = page(2, [Unit("heading", "Note 8 Cash"), Unit("table", "", table=t2)])
    assert tb.link_continuations([p1, p2], tid) == 0

    t3 = simple_table(["Item", "2025"], [["Loans", "3"]])
    assert tb.link_continuations([page(1, [Unit("table", "", table=t1)]), page(2, [Unit("table", "", table=t3)])], tid) == 0


def test_no_link_across_a_page_gap():
    t1, t2 = simple_table(HEAD, [["Cash", "1", "2"]]), simple_table(HEAD, [["Loans", "3", "4"]])
    assert tb.link_continuations([page(1, [Unit("table", "", table=t1)]), page(3, [Unit("table", "", table=t2)])], tid) == 0


# ---------------------------------------------------------------- VLM alignment
def test_vlm_cellwise_alignment_and_disagreement():
    t = simple_table(HEAD, [["Cash", "71", "2"], ["Loans", "3", "4"], ["Total", "74", "6"]])
    units = [Unit("heading", "Note 7"), Unit("table", "", table=t)]
    reading = {
        "blocks": [
            {"type": "heading", "text": "Note 7", "rows": [], "items": []},
            {"type": "table", "text": "", "items": [],
             "rows": [HEAD, ["Cash", "11", "2"], ["Loans", "3", "4"], ["Total", "74", "6"]]},
        ],
        "unreadable": [],
    }  # fmt: skip
    res = vlm.align(units, reading)
    assert res.unit_tokens[0] == ["Note", "7"]
    idx = {(c.row, c.col): i for i, c in enumerate(t.cells)}
    assert res.cell_tokens[(1, idx[(1, 1)])] == ["11"]
    assert res.cell_tokens[(1, idx[(2, 2)])] == ["4"]
    assert not res.extra


def test_chart_items_are_paired_by_content_not_position():
    units = [
        Unit("figure", ""),
        Unit("chart_text", "Trade and other receivables 2.7 (3.2)", parent=0),
        Unit("chart_text", "Loans and investment securities 1.1 (1.5)", parent=0),
        Unit("chart_text", "Loans and investment securities 6.5 (5.0)", parent=0),
    ]
    items = [
        {"value": "6.5 (5.0)", "label": "Loans and investment securities"},
        {"value": "1.1 (1.5)", "label": "Loans and investment securities"},
        {"value": "2.7 (3.2)", "label": "Trade and other receivables"},
    ]
    res = vlm.align(units, {"blocks": [{"type": "figure", "text": "", "rows": [], "items": items}], "unreadable": []})
    assert res.item_matched == {1, 2, 3}
    assert res.unit_tokens[2] == ["Loans", "and", "investment", "securities", "1.1", "(1.5)"]
    assert res.unit_tokens[3] == ["Loans", "and", "investment", "securities", "6.5", "(5.0)"]


def test_vlm_only_text_is_reported_as_extra():
    units = [Unit("paragraph", "Alpha beta gamma delta")]
    reading = {"blocks": [
        {"type": "paragraph", "text": "Alpha beta gamma delta", "rows": [], "items": []},
        {"type": "page_footer", "text": "143", "rows": [], "items": []},
    ], "unreadable": []}  # fmt: skip
    res = vlm.align(units, reading)
    assert [e["text"] for e in res.extra] == ["143"]


# ---------------------------------------------------------------- CLI page ranges
def test_parse_pages():
    assert parse_pages("7,100-102") == [7, 100, 101, 102]
    assert parse_pages(None) is None


# ---------------------------------------------------------------- table structure sanity
def test_column_order_contradicting_geometry_is_rebuilt():
    from docintel.extract.build import check_columns
    from docintel.extract.docling_engine import LayoutCell, LayoutItem

    def cell(row, col, x0, x1, text):
        return LayoutCell(row, col, 1, 1, row == 0, False, (x0, 10.0 + 20 * row, x1, 20.0 + 20 * row), text)

    good = [cell(0, 0, 10, 60, "Item"), cell(0, 1, 130, 180, "2025"), cell(1, 0, 10, 50, "Cash"), cell(1, 1, 150, 180, "7")]
    item = LayoutItem.__new__(LayoutItem)
    item.cells, item.n_rows, item.n_cols = good, 2, 2
    assert check_columns(item) is None

    # the structure model put the body's first column last
    bad = [cell(0, 0, 10, 60, "Item"), cell(0, 1, 130, 180, "2025"), cell(1, 1, 10, 50, "Cash"), cell(1, 0, 150, 180, "7")]
    item.cells = bad
    assert check_columns(item) == "repaired"
    assert {(c.row, c.col): c.text for c in bad} == {(0, 0): "Item", (0, 1): "2025", (1, 0): "Cash", (1, 1): "7"}


def test_header_words_rearranged_as_the_vlm_read_them():
    from docintel.extract.build import header_agrees, rearrange_header
    from docintel.extract.models import Word

    def word(i, text, x0, x1, y):
        box = (float(x0), float(y), float(x1), float(y) + 8)
        return Word(text=text, bbox=box, ubox=box, conf=1.0, engine="ocr", idx=i)

    # group labels "Outturn" (over columns 1-2) and "Estimate" (over column 3) were merged by the
    # structure model into the sub-header cells underneath them
    ws = [word(0, "Item", 10, 40, 30), word(1, "Outturn", 130, 170, 10), word(2, "Voted", 100, 130, 30),
          word(3, "Total", 180, 210, 30), word(4, "Estimate", 260, 300, 10), word(5, "Total", 270, 300, 30),
          word(6, "Cash", 10, 40, 50), word(7, "1", 120, 130, 50), word(8, "2", 200, 210, 50), word(9, "3", 290, 300, 50)]  # fmt: skip
    cells = [
        Cell(0, 0, ""), Cell(0, 1, ""), Cell(0, 2, ""), Cell(0, 3, ""),
        Cell(1, 0, "Item", word_idx=[0]), Cell(1, 1, "Voted", word_idx=[2]),
        Cell(1, 2, "Outturn Total", word_idx=[1, 3]), Cell(1, 3, "Estimate Total", word_idx=[4, 5]),
        Cell(2, 0, "Cash", word_idx=[6]), Cell(2, 1, "1", word_idx=[7]), Cell(2, 2, "2", word_idx=[8]),
        Cell(2, 3, "3", word_idx=[9]),
    ]  # fmt: skip
    t = Table(n_rows=3, n_cols=4, cells=cells)
    vlm_header = [["", "Outturn", "", "Estimate"], ["Item", "Voted", "Total", "Total"]]
    assert not header_agrees(t, 2, vlm_header)
    assert rearrange_header(t, 2, vlm_header, {w.idx: w for w in ws}, "ocr")
    tb.annotate(t)
    assert tb.column_labels(t) == ["Item", "Outturn | Voted", "Outturn | Total", "Estimate | Total"]
    assert sorted(i for c in t.cells for i in c.word_idx) == list(range(10))  # every word still owned once

    # a header word the LLM did not read: nothing is changed
    t2 = Table(n_rows=3, n_cols=4, cells=[Cell(c.row, c.col, c.text, word_idx=list(c.word_idx)) for c in cells])
    assert not rearrange_header(t2, 2, [["", "Outturn", "", ""], ["Item", "Voted", "Total", "Total"]], {w.idx: w for w in ws}, "ocr")
    assert [c.text for c in t2.cells] == [c.text for c in cells]
