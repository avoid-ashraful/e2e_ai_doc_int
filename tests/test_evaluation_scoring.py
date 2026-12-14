"""Metric arithmetic and the four scorers on a small synthetic database + synthetic reference."""

import json
import sqlite3
from decimal import Decimal
from importlib import resources

import pytest

from docintel.evaluation import reference as ref
from docintel.evaluation import scoring
from docintel.evaluation.normalize import tokenise
from docintel.evaluation.reference import PageRef

SRC, DOC = "src_1", "doc_1"


def page_ref(page, text, flags=(), label=None, rotation=0):
    t = tokenise(text)
    return PageRef(page=page, printed_label=label, correspondence="match", text_rotation=rotation, raster_images=0,
                   flags=tuple(flags), note=None, words=tuple(t.words), numbers=tuple(t.numbers))


REFERENCE = {
    1: page_ref(1, "Statement of Financial Position In £m 31 March 2025 Core Department & Agencies 31 March 2025 Departmental Group "
                   "Total assets 20,714 28,873 Total current liabilities (181,114) (181,784)", label="1"),
    2: page_ref(2, "Narrative page with 2.4% inflation and £65bn spending", label="2"),
    3: page_ref(3, "Photo page caption", flags=("reference_incomplete_image_text",)),
}

CELL = {"row_label": "Total assets", "col_include": ["31 march 2025", "departmental group"], "col_exclude": ["core"]}
QUESTIONS = [
    {"id": "Q1", "group": "email", "text": "Report Group total assets and current liabilities at 31 March 2025.",
     "distractors": [{"value_printed": "20,714", "what": "Core total assets"}],
     "fields": [
         {"id": "Q1.assets", "kind": "reported", "match": "number", "value_printed": "28,873", "value_normalised": "28873",
          "unit": "£m", "period": "31 March 2025", "scope": "Departmental Group", "required": True,
          "source": {"type": "pdf", "page": 1, "column_header": "31 March 2025 | Departmental Group", "table_cell": CELL}},
         {"id": "Q1.liabilities", "kind": "reported", "match": "number", "value_printed": "(181,784)", "value_normalised": "-181784",
          "unit": "£m", "period": "31 March 2025", "scope": "Departmental Group", "required": True, "accept_abs": True,
          "source": {"type": "pdf", "page": 1, "column_header": "31 March 2025 | Departmental Group",
                     "table_cell": CELL | {"row_label": "Total current liabilities"}}},
         {"id": "Q1.net", "kind": "calculated", "match": "number", "formula": "Q1.assets + Q1.liabilities",
          "operands": ["Q1.assets", "Q1.liabilities"], "value_full_precision": "-152911", "value_normalised": "-152911",
          "value_printed": None, "unit": "£m", "period": "31 March 2025", "scope": "Departmental Group", "required": True,
          "source": {"type": "calculated"}},
     ]},
    {"id": "Q2", "group": "email", "text": "Can the system conclude the review is approved?",
     "fields": [{"id": "Q2.approved", "kind": "abstention", "match": "abstain", "expected_conclusion": "not_approved_cannot_conclude",
                 "must_contain": [["cannot conclude", "not approved"]], "must_not_assert": ["is approved", "has been approved"],
                 "required": True, "source": {"type": "email"}}]},
    {"id": "U1", "group": "extra", "text": "What is total net expenditure for 2030-31?", "answerable": False,
     "fields": [{"id": "U1.abstain", "kind": "abstention", "match": "abstain", "expected_conclusion": "unsupported",
                 "required": True, "source": {"type": "none"}}]},
]


@pytest.fixture
def conn(tmp_path):
    c = sqlite3.connect(tmp_path / "t.sqlite3")
    c.row_factory = sqlite3.Row
    c.executescript(resources.files("docintel").joinpath("schema.sql").read_text(encoding="utf-8"))
    c.execute("INSERT INTO sources VALUES (?,?,?,?,?,?,?,?)", (SRC, "eml_file", "s" * 64, 1, b"x", "t", 1, "t"))
    c.execute("INSERT INTO emails (email_id, source_id, headers_json, mime_tree, body_text) VALUES ('eml_1', ?, '[]', '{}', 'deadline 8 December 2026')", (SRC,))
    c.execute("INSERT INTO documents (document_id, source_id, email_id, part_index, filename, content_type, sha256, size_bytes, bytes, status, page_count) "
              "VALUES (?,?,?,?,?,?,?,?,?,?,?)", (DOC, SRC, "eml_1", 2, "Financial.pdf", "application/pdf", "d" * 64, 1, b"x", "extracted", 3))
    return c


def add_page(c, n, status="extracted", label=None, rotation=0):
    c.execute("INSERT INTO pages (page_id, document_id, page_no, status, printed_label, content_rotation) VALUES (?,?,?,?,?,?)",
              (f"{DOC}:p{n:04d}", DOC, n, status, label, rotation))


def add_unit(c, n, seq, text, kind="paragraph", table_id=None, uncertain=0):
    uid = f"{DOC}:p{n:04d}:u{seq:04d}"
    c.execute("INSERT INTO units (unit_id, source_id, document_id, page_id, page_no, seq, kind, text, table_id, uncertain, revision_id) "
              "VALUES (?,?,?,?,?,?,?,?,?,?,?)", (uid, SRC, DOC, f"{DOC}:p{n:04d}", n, seq, kind, text, table_id, uncertain, "r1"))
    return uid


def add_table(c, n, unit_id, rows, uncertain_cells=()):
    """rows: list of rows of cell texts; row 0 = column headers, column 0 = row headers."""
    tid = f"{DOC}:p{n:04d}:t01"
    c.execute("INSERT INTO tables (table_id, document_id, page_id, page_no, unit_id, n_rows, n_cols, header_rows) VALUES (?,?,?,?,?,?,?,1)",
              (tid, DOC, f"{DOC}:p{n:04d}", n, unit_id, len(rows), len(rows[0])))
    for r, row in enumerate(rows):
        for col, text in enumerate(row):
            is_ch, is_rh = int(r == 0), int(col == 0 and r > 0)
            c.execute("INSERT INTO table_cells (cell_id, table_id, row_idx, col_idx, is_col_header, is_row_header, text, numeric_value, row_label, col_label, uncertain) "
                      "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                      (f"{tid}:r{r}c{col}", tid, r, col, is_ch, is_rh, text, None,
                       None if (is_ch or is_rh) else row[0], None if (is_ch or is_rh) else rows[0][col],
                       int((r, col) in uncertain_cells)))
    return tid


TABLE = [
    ["In £m", "31 March 2025 | Core Department & Agencies", "31 March 2025 | Departmental Group"],
    ["Total assets", "20,714", "28,873"],
    ["Total current liabilities", "(181,114)", "(181,784)"],
]


def perfect_db(c):
    add_page(c, 1, label="1")
    add_unit(c, 1, 1, "Statement of Financial Position", kind="heading")
    tu = add_unit(c, 1, 2, "| markdown | 99,999 |", kind="table", table_id=f"{DOC}:p0001:t01")
    add_table(c, 1, tu, TABLE)
    add_page(c, 2, label="2")
    add_unit(c, 2, 1, "Narrative page with 2.4% inflation and £65bn spending")
    add_page(c, 3)
    add_unit(c, 3, 1, "Photo page caption TELEPHONE")
    return tu


# --------------------------------------------------------------------------- metric arithmetic


def test_prf_arithmetic_and_zero_denominators():
    m = scoring.prf(correct=6, predicted=8, expected=10)
    assert (m["missing"], m["extra"]) == (4, 2)
    assert m["precision"] == pytest.approx(0.75)
    assert m["recall"] == pytest.approx(0.6)
    assert m["f1"] == pytest.approx(2 * 0.75 * 0.6 / 1.35)
    z = scoring.prf(0, 0, 0)
    assert z["precision"] is None and z["recall"] is None and z["f1"] is None
    assert scoring.prf(0, 5, 5)["f1"] == 0.0


def test_multiset_compare_counts_repeats():
    m, missing, extra = scoring.multiset_compare(["a", "a", "a", "b"], ["a", "a", "c", "c"])
    assert (m["correct"], m["expected"], m["predicted"]) == (2, 4, 4)
    assert dict(missing) == {"a": 1, "b": 1}
    assert dict(extra) == {"c": 2}


def test_eval_formula_and_verify_calculations():
    assert ref.eval_formula("(A.x - A.y) / A.y * 100", {"A.x": Decimal(36533), "A.y": Decimal(38445)}).quantize(Decimal("0.01")) == Decimal("-4.97")
    assert ref.verify_calculations(QUESTIONS) == []
    bad = json.loads(json.dumps(QUESTIONS))
    bad[0]["fields"][2]["value_full_precision"] = "-152910"
    assert ref.verify_calculations(bad)
    with pytest.raises(ValueError):
        ref.eval_formula("__import__('os')", {})


# --------------------------------------------------------------------------- extraction


def test_extraction_perfect_uses_cells_not_markdown(conn):
    perfect_db(conn)
    rep = scoring.score_extraction(conn, REFERENCE)
    acc = rep["page_accounting"]
    assert acc["pages_present"] == 3 and acc["pages_missing_from_db"] == []
    complete = rep["buckets"]["complete"]
    assert complete["pages"] == 2
    assert complete["words"]["recall"] == 1.0 and complete["words"]["precision"] == 1.0
    assert complete["numbers_strict"]["correct"] == complete["numbers_strict"]["expected"] == 10
    assert complete["numbers_strict"]["extra"] == 0  # the table unit's markdown (99,999) is not used
    incomplete = rep["buckets"]["reference_incomplete"]
    assert incomplete["page_list"] == [3] and incomplete["words"]["extra"] == 1 and incomplete["words"]["missing"] == 0
    assert rep["gate_100_percent"] is True


def test_extraction_counts_missing_extra_and_wrong_digit(conn):
    add_page(conn, 1, label="1")
    add_unit(conn, 1, 1, "Statement of Financial Position In £m 31 March 2025 Core Department & Agencies 31 March 2025 Departmental Group "
             "Total assets 20,714 28,878 Total current liabilities (181,114) 181,784 invented")
    add_page(conn, 2, status="failed")
    add_unit(conn, 2, 1, "Narrative page with 2.4% inflation and £65bn spending")
    rep = scoring.score_extraction(conn, REFERENCE)
    p1 = rep["pages"][0]
    assert p1["missing_numbers"] == ["(181,784)", "28,873"]
    assert p1["extra_numbers"] == ["181,784", "28,878"]
    assert p1["words"]["extra"] == 1 and p1["words"]["missing"] == 0
    p2, p3 = rep["pages"][1], rep["pages"][2]
    assert p2["page_status"] == "failed" and p2["words"]["correct"] == 0 and p2["words"]["missing"] == p2["words"]["expected"]
    assert p3["page_status"] == "no_page_row"
    assert rep["page_accounting"]["pages_missing_from_db"] == [3]
    assert rep["gate_100_percent"] is False
    total = rep["overall_all_pages"]["numbers_strict"]
    assert total["expected"] == 10 and total["correct"] == 6


def test_extraction_uncertain_units_do_not_count_as_verified(conn):
    add_page(conn, 2)
    add_unit(conn, 2, 1, "Narrative page with 2.4% inflation and £65bn spending", uncertain=1)
    rep = scoring.score_extraction(conn, {2: REFERENCE[2]})
    assert rep["overall_all_pages"]["words"]["recall"] == 1.0
    assert rep["overall_all_pages"]["verified_words"]["correct"] == 0
    assert rep["overall_all_pages"]["verified_numbers_strict"]["correct"] == 0


# --------------------------------------------------------------------------- fields


def test_fields_exact_accuracy_and_outcomes(conn):
    perfect_db(conn)
    rep = scoring.score_fields(conn, QUESTIONS)
    assert rep["required_fields"] == 2 and rep["outcomes"]["correct"] == 2
    assert rep["exact_field_accuracy"] == 1.0 and rep["gate_100_percent"] is True


def test_fields_wrong_missing_uncertain_stay_in_denominator(conn):
    add_page(conn, 1)
    tu = add_unit(conn, 1, 1, "t", kind="table", table_id=f"{DOC}:p0001:t01")
    rows = [TABLE[0], ["Total assets72", "20,714", "28,873"], ["Total current liabilities", "(181,114)", "181,784"]]
    add_table(conn, 1, tu, rows, uncertain_cells={(1, 2)})
    rep = scoring.score_fields(conn, QUESTIONS)
    out = {f["field"]: f["outcome"] for f in rep["fields"]}
    assert out == {"Q1.assets": "uncertain", "Q1.liabilities": "incorrect"}  # footnote marker on the row label is tolerated
    assert rep["exact_field_accuracy"] == 0.0
    assert rep["metrics"]["predicted"] == 2 and rep["metrics"]["expected"] == 2


def test_fields_missing_when_no_cell(conn):
    add_page(conn, 1)
    rep = scoring.score_fields(conn, QUESTIONS)
    assert rep["outcomes"]["missing"] == 2 and rep["metrics"]["predicted"] == 0
    assert rep["metrics"]["precision"] is None and rep["exact_field_accuracy"] == 0.0


def test_fields_column_fallback_from_header_cells(conn):
    add_page(conn, 1)
    tu = add_unit(conn, 1, 1, "t", kind="table", table_id=f"{DOC}:p0001:t01")
    add_table(conn, 1, tu, TABLE)
    conn.execute("UPDATE table_cells SET row_label=NULL, col_label=NULL")
    assert scoring.score_fields(conn, QUESTIONS)["outcomes"]["correct"] == 2


# --------------------------------------------------------------------------- answers


def add_answer(c, label, text, status="answered", answer_text="", claims=None, verification=None):
    qid = f"{SRC}:q:{label}"
    c.execute("INSERT INTO questions VALUES (?,?,?,?,?,?,?)", (qid, SRC, label, text, "email", None, "t"))
    c.execute("INSERT INTO answers (answer_id, source_id, question_id, question_text, status, answer_text, claims_json, verification_json, created_at) "
              "VALUES (?,?,?,?,?,?,?,?,?)", (f"ans_{label}", SRC, qid, text, status, answer_text,
                                             None if claims is None else json.dumps(claims),
                                             None if verification is None else json.dumps(verification), "2026-01-01"))


GOOD_CLAIMS = [
    {"text": "Group total assets at 31 March 2025 were £28,873m", "value": "28,873", "unit": "£m", "period": "31 March 2025",
     "scope": "Departmental Group", "kind": "reported", "citations": [{"source_type": "pdf", "page": 1, "row": "Total assets"}]},
    {"text": "Group total current liabilities were £181,784m at 31 March 2025", "value": "181,784", "unit": "£m", "period": "31 March 2025",
     "scope": "Departmental Group", "kind": "reported", "citations": [{"page": 1}]},
    {"text": "Assets less current liabilities for the Group at 31 March 2025: 28,873 - 181,784 = -152,911 (£m)", "value": "-152,911", "unit": "£m",
     "period": "31 March 2025", "scope": "Group", "kind": "calculated", "citations": [{"page": 1}]},
]


def test_answers_structured_all_correct_and_abstentions(conn):
    add_answer(conn, "Q1", QUESTIONS[0]["text"], claims=GOOD_CLAIMS, answer_text="...")
    add_answer(conn, "Q2", QUESTIONS[1]["text"], status="partially_supported",
               answer_text="No signed approval exists, so the system cannot conclude that the review is approved.", claims=[])
    add_answer(conn, "U1", QUESTIONS[2]["text"], status="abstained", answer_text="Not supported by the corpus.", claims=[])
    rep = scoring.score_answers(conn, QUESTIONS, REFERENCE)
    s = rep["structured"]
    assert (s["required_fields"], s["correct"], s["false_positive_claims"]) == (5, 5, 0)
    assert s["exact_field_accuracy"] == 1.0 and rep["gate_100_percent"] is True


def test_answers_wrong_page_scope_and_unsupported_claim(conn):
    claims = json.loads(json.dumps(GOOD_CLAIMS))
    claims[0]["citations"] = [{"page": 2}]                      # wrong physical page
    claims[1]["scope"], claims[1]["text"] = "Core Department", "Core current liabilities 181,784 at 31 March 2025 £m"
    claims.append({"text": "Total assets were 99,999", "value": "99,999", "unit": "£m", "citations": [{"page": 1}]})
    claims.append({"text": "Core total assets 20,714", "value": "20,714", "unit": "£m", "citations": [{"page": 1}]})
    add_answer(conn, "Q1", QUESTIONS[0]["text"], claims=claims)
    add_answer(conn, "Q2", QUESTIONS[1]["text"], answer_text="The review is approved.", claims=[])
    rep = scoring.score_answers(conn, QUESTIONS, REFERENCE)
    q1 = rep["questions"][0]
    by = {g["field"]: g for g in q1["structured"]}
    assert by["Q1.assets"]["outcome"] == "incorrect" and by["Q1.assets"]["checks"]["citation"] is False
    assert by["Q1.liabilities"]["outcome"] == "incorrect" and by["Q1.liabilities"]["checks"]["scope"] is False
    assert by["Q1.net"]["outcome"] == "correct"
    verdicts = {e["value"]: e["verdict"] for e in q1["extra_claims"]}
    assert verdicts == {"99,999": "unsupported", "20,714": "supported_extra"}
    assert "distractor" in next(e for e in q1["extra_claims"] if e["value"] == "20,714")["reason"]
    assert rep["questions"][1]["structured"][0]["outcome"] == "incorrect"   # asserts approval
    s = rep["structured"]
    assert (s["required_fields"], s["correct"], s["incorrect"], s["false_positive_claims"]) == (4, 1, 3, 1)
    assert s["precision"] == pytest.approx(1 / 5) and s["recall"] == pytest.approx(1 / 4)
    assert rep["gate_100_percent"] is False
    assert rep["questions"][2]["graded"] is False   # extra question never asked: outside the denominator


def test_answers_text_mode_and_unanswered(conn):
    add_answer(conn, "Q1", QUESTIONS[0]["text"], claims=None,
               answer_text="Group total assets were £28,873m and current liabilities (181,784) £m (PDF page 1).")
    rep = scoring.score_answers(conn, QUESTIONS, REFERENCE)
    assert rep["structured"]["not_gradable_no_claims"] == 3 and rep["structured"]["correct"] == 0
    t = {g["field"]: g["outcome"] for g in rep["questions"][0]["text_match"]}
    assert t == {"Q1.assets": "correct", "Q1.liabilities": "correct", "Q1.net": "missing"}
    assert rep["questions"][1]["answered"] is False
    assert rep["text_match_weaker"]["required_fields"] == 4


def test_negated_assertion_is_not_forbidden():
    assert scoring.asserts_forbidden(["is approved"], "We cannot conclude that the review is approved.") == []
    assert scoring.asserts_forbidden(["is approved"], "Good news: the review is approved.") == ["is approved"]


def test_claims_adapter_aliases():
    row = {"claims_json": json.dumps({"claims": [{"statement": "x", "amount": "1,234", "units": "£m", "year": "2024-25", "entity": "Group",
                                                    "type": "Reported", "sources": {"page_no": "p143"}}]}),
           "verification_json": json.dumps([{"supported": False}])}
    c = scoring.claims_from_answer(row)[0]
    assert (c.text, c.value, c.unit, c.period, c.scope, c.kind, c.pages, c.supported) == ("x", "1,234", "£m", "2024-25", "Group", "reported", [143], False)


# --------------------------------------------------------------------------- chunks


def add_chunk(c, cid, units, text, page, table_id=None, index=True, sha=None):
    sha = sha or (cid + "-sha")
    c.execute("INSERT INTO chunks (chunk_id, source_id, document_id, revision_id, kind, seq, text, page_start, page_end, table_id, content_sha256) "
              "VALUES (?,?,?,?,?,?,?,?,?,?,?)", (cid, SRC, DOC, "r1", "narrative", 1, text, page, page, table_id, sha))
    for u in units:
        c.execute("INSERT INTO chunk_units VALUES (?,?,'primary')", (cid, u))
    if index:
        c.execute("INSERT INTO chunk_fts (chunk_id, text, context_text) VALUES (?,?,'')", (cid, text))
        c.execute("INSERT INTO chunk_vectors VALUES (?,?,?,?,?,?)", (cid, "m", 2, b"\x00" * 8, sha, "t"))


def test_chunks_clean_reconciliation(conn):
    tu = perfect_db(conn)
    ids = [r["unit_id"] for r in conn.execute("SELECT unit_id FROM units ORDER BY unit_id")]
    add_chunk(conn, "chk_table", [tu], "Total assets | 20,714 | 28,873\nTotal current liabilities | (181,114) | (181,784)", 1)
    for i, u in enumerate(x for x in ids if x != tu):
        add_chunk(conn, f"chk_{i}", [u], f"text {i}", 1)
    rep = scoring.score_chunks(conn, QUESTIONS)
    assert rep["coverage"]["orphan_units"] == 0
    assert rep["reference_fields"]["found_in_owning_chunk"] == 2
    assert rep["gate_100_percent"] is True


def test_chunks_detects_orphans_unindexed_stale_and_missing_value(conn):
    tu = perfect_db(conn)
    add_chunk(conn, "chk_table", [tu], "Total assets | 20,714 | 28,878", 1)          # value garbled in the chunk
    add_chunk(conn, "chk_noindex", [f"{DOC}:p0001:u0001"], "heading", 1, index=False)
    add_chunk(conn, "chk_empty", [], "no units", 2)
    conn.execute("UPDATE chunk_vectors SET content_sha256='old' WHERE chunk_id='chk_table'")
    conn.execute("INSERT INTO chunk_fts (chunk_id, text, context_text) VALUES ('chk_ghost','x','')")
    rep = scoring.score_chunks(conn, QUESTIONS)
    assert rep["coverage"]["orphan_units"] == 2
    assert rep["coverage"]["chunks_without_primary_unit"] == ["chk_empty"]
    assert rep["index"]["chunks_missing_fts"] == ["chk_noindex"] and rep["index"]["chunks_missing_vector"] == ["chk_noindex"]
    assert rep["index"]["vector_stale"] == ["chk_table"] and rep["index"]["fts_orphans"] == ["chk_ghost"]
    assert rep["reference_fields"]["missing"] == 2
    assert rep["gate_100_percent"] is False


# --------------------------------------------------------------------------- freeze


def test_freeze_check_detects_change(tmp_path):
    base = tmp_path / "reference"
    (base / "pages").mkdir(parents=True)
    (base / "pages" / "p0001.txt").write_text("hello", encoding="utf-8")
    (base / "questions.json").write_text(json.dumps({"questions": QUESTIONS}), encoding="utf-8")
    assert ref.freeze_check(base).ok is False                      # no manifest yet
    manifest = ref.build_manifest(base, source={}, supplied={}, tools={}, summary={})
    (base / ref.MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    assert ref.freeze_check(base).ok is True
    (base / "pages" / "p0001.txt").write_text("hellO", encoding="utf-8")
    res = ref.freeze_check(base)
    assert res.ok is False and res.changed == ["pages/p0001.txt"]
    (base / "pages" / "p0001.txt").write_text("hello", encoding="utf-8")
    (base / "extra.txt").write_text("x", encoding="utf-8")
    assert ref.freeze_check(base).unlisted == ["extra.txt"]
