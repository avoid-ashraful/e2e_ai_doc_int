"""Answering and verification on the synthetic source, with a scripted fake LLM (no network).
Everything asserted here is deterministic: enrichment from the database, the checks, Decimal
calculations, status rules, the repair round and what is stored."""

from __future__ import annotations

import json
from decimal import Decimal

import pytest
from test_answer_support import (
    DIRECTIVES,
    FakeLLM,
    add_page_images,
    answer,
    claim,
    table_ref,
    unit_ref,
)
from test_chunking_support import DOC_ID, SOURCE_ID, fresh_db

from docintel import db, ids
from docintel.answer import (
    answer_all,
    answer_question,
    calc,
    extract_questions,
    readback,
    regex_questions,
    verify,
)
from docintel.answer.context import Directives, Message, load_messages
from docintel.answer.engine import ABSTAIN_LEAD, compose_answer, overall_status
from docintel.answer.evidence import Registry, render_table
from docintel.chunking import chunk_source
from docintel.config import get_settings
from docintel.evaluation.scoring import claims_from_answer
from docintel.index import HASH_MODEL, index_source

Q_ASSETS = "What are Group total assets at 31 March 2025?"


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCINTEL_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DOCINTEL_EMBED_MODEL", HASH_MODEL)
    monkeypatch.setenv("DOCINTEL_ANSWER_READBACK", "0")
    monkeypatch.delenv("DOCINTEL_DB", raising=False)
    monkeypatch.delenv("DOCINTEL_ANSWER_UNCERTAIN", raising=False)
    monkeypatch.setenv("DOCINTEL_LLM_CACHE", "0")  # scripted answers must not be replaced by cached ones
    return tmp_path


@pytest.fixture
def conn(env):
    c = fresh_db(get_settings().db_path)
    assert chunk_source(c, SOURCE_ID).ok
    assert index_source(c, SOURCE_ID).ok
    yield c
    c.close()


def cell(page: int, row: int, col: int) -> str:
    return ids.cell_id(ids.table_id(ids.page_id(DOC_ID, page), 1), row, col)


def total_assets(prompt: str, col: int = 2, **kw):
    """A reported claim for 'Total assets' (page 3 fragment, row 1) in the given column."""
    values = {1: "27,000", 2: "28,873", 3: "30,169"}
    defaults = {"value": values[col], "unit": "£000", "period": "31 March 2025" if col < 3 else "31 March 2024",
                "scope": "Departmental Group" if col > 1 else "Core Department"}  # fmt: skip
    defaults.update(kw)
    text = defaults.pop("text", f"Total assets were {defaults['value']} (£000).")
    return claim("reported", text, cites=[(f"{table_ref(prompt, 3)}.r1c{col}", "")], **defaults)


def checks_of(c: dict) -> dict[str, list]:
    out: dict[str, list] = {}
    for k in c["verification"]["checks"]:
        out.setdefault(k["name"], []).append(k["ok"])
    return out


def stored(conn, answer_id: str) -> dict:
    row = dict(conn.execute("SELECT * FROM answers WHERE answer_id = ?", (answer_id,)).fetchone())
    for k in ("claims_json", "evidence_json", "verification_json", "usage_json"):
        row[k[:-5]] = json.loads(row[k])
    return row


# ------------------------------------------------------------------ numbers and calculations


def test_parse_printed_keeps_sign_and_ignores_scale():
    assert calc.parse_printed("(1,234)") == Decimal(-1234)
    assert calc.parse_printed("−12.5") == Decimal("-12.5")
    assert calc.parse_printed("£65bn") == Decimal(65)
    assert calc.parse_printed("2.4%") == Decimal("2.4")
    assert calc.parse_printed("345-350") is None
    assert calc.parse_printed("n/a") is None
    assert calc.numbers_in("fell from (38,445) to 36,533 in 2024-25") == [Decimal(-38445), Decimal(36533), Decimal(2024), Decimal(25)]


def test_formula_is_evaluated_with_decimal_and_rounded_half_up():
    ops = {"cur": Decimal(36533), "prior": Decimal(38445)}
    assert calc.evaluate("cur - prior", ops) == Decimal(-1912)
    pct = calc.evaluate("(cur - prior) / prior * 100", ops)
    assert calc.round_half_up(pct, 2) == Decimal("-4.97")
    assert calc.round_half_up(pct, 1) == Decimal("-5.0")
    assert calc.round_half_up(Decimal("2.345"), 2) == Decimal("2.35")  # float rounding would give 2.34 or 2.35 by accident
    assert calc.round_half_up(Decimal("-2.345"), 2) == Decimal("-2.35")
    assert calc.round_half_up(Decimal("0.125"), 2) == Decimal("0.13")
    assert calc.evaluate("abs(a) + 0.1 + 0.2", {"a": Decimal(-1)}) == Decimal("1.3")  # no binary float error
    assert calc.format_number(Decimal(-163470), 0) == "-163,470"


@pytest.mark.parametrize("formula", ["__import__('os')", "a ** 2", "a if a else 1", "len(a)", "b + 1", "a.real", "a +", "a / 0"])
def test_formula_rejects_anything_but_arithmetic(formula):
    with pytest.raises(calc.CalcError):
        calc.evaluate(formula, {"a": Decimal(1)})


def test_units_and_periods_are_normalised_for_comparison():
    assert verify.canonical_unit("£m") == verify.canonical_unit("£ million") == "£m"
    assert verify.canonical_unit("£'000") == verify.canonical_unit("£000") == verify.canonical_unit("£ thousand") == "£000"
    assert verify.canonical_unit("£bn") == "£bn" and verify.canonical_unit("%") == "%" and verify.canonical_unit("FTE") is None
    assert verify.period_years("2024-25") == {2025} and verify.period_years("31 March 2024 (restated)") == {2024}
    assert verify.period_years("1999-2000") == {2000} and verify.period_years("Total") == set()
    assert verify.unit_near_value("TME was £65bn in the year", "£65bn") == "£bn"
    assert verify.unit_near_value("CPI inflation 2.4% in 2024-25", "2.4%") == "%"


# ------------------------------------------------------------------ question extraction


def _msgs(*bodies: str) -> list[Message]:
    return [Message(f"e:m{i:02d}", i, len(bodies), i == len(bodies), "A <a@x.invalid>", "", f"{i} December 2026", "", "s", b)
            for i, b in enumerate(bodies, 1)]  # fmt: skip


def test_regex_finds_labelled_questions_with_full_text():
    body = ("Hi,\n\nPlease answer:\n\nQ1. Confirm the period. What was superseded?\nQ2. Report total assets\n"
            "    for both years.\nQ3. What is the deadline?\n\nFor Q3, the deadline is Friday.\n\nRegards")
    found = regex_questions(_msgs("Could you confirm the scope?", body))
    assert [(q["label"], q["text"]) for q in found] == [
        ("Q1", "Confirm the period. What was superseded?"),
        ("Q2", "Report total assets for both years."),
        ("Q3", "What is the deadline?"),
    ]
    assert all(q["message_seq"] == 2 and q["method"] == "regex" for q in found)


def test_regex_handles_numbered_lists_and_plain_question_lines():
    numbered = regex_questions(_msgs("1) What is the total?\n2) Which page shows it?"))
    assert [(q["label"], q["text"]) for q in numbered] == [("Q1", "What is the total?"), ("Q2", "Which page shows it?")]
    plain = regex_questions(_msgs("Earlier: what is the scope?", "Thanks. What is the net figure? Also, who signed it?"))
    assert [q["text"] for q in plain] == ["What is the net figure?", "Also, who signed it?"]
    assert all(q["label"] is None for q in plain)
    # only when the later messages ask nothing is an earlier message consulted
    assert [q["text"] for q in regex_questions(_msgs("What is the scope?", "Noted, thanks."))] == ["What is the scope?"]


def test_extract_questions_stores_rows_and_falls_back_when_llm_is_not_verbatim(conn, env):
    found = extract_questions(conn, SOURCE_ID, use_llm=False)
    assert [q["text"] for q in found] == ["Which scope should we use, Core or Group?"]  # message 3 asks nothing
    good = FakeLLM(env, [], questions={"questions": [
        {"label": "", "text": "Which scope should we use, Core or Group?", "message_seq": 2, "withdrawn": False}]})
    assert extract_questions(conn, SOURCE_ID, llm=good)[0]["method"] == "llm"
    invented = FakeLLM(env, [], questions={"questions": [
        {"label": "Q1", "text": "What is the total budget for next year?", "message_seq": 3, "withdrawn": False}]})
    again = extract_questions(conn, SOURCE_ID, llm=invented)
    assert [q["method"] for q in again] == ["regex"]
    rows = conn.execute("SELECT question_id, origin, message_pk, text FROM questions WHERE source_id = ?", (SOURCE_ID,)).fetchall()
    assert len(rows) == 1 and rows[0]["origin"] == "email"  # upserted, not duplicated
    assert rows[0]["question_id"] == ids.question_id(SOURCE_ID, rows[0]["text"])


# ------------------------------------------------------------------ enrichment and the happy path


def test_citation_fields_come_from_the_database_not_the_model(conn, env):
    llm = FakeLLM(env, [lambda p: answer(total_assets(p))])
    res = answer_question(conn, SOURCE_ID, Q_ASSETS, llm=llm)
    row = stored(conn, res["answer_id"])
    assert row["status"] == "answered" and row["provider"] == "fake" and row["model"] == "fake-1"
    c = row["claims"][0]
    cit = c["citations"][0]
    assert cit["source"] == "pdf" and cit["cell_id"] == cell(3, 1, 2) and cit["page_no"] == 3 and cit["printed_label"] == "13"
    assert cit["table_id"] == ids.table_id(ids.page_id(DOC_ID, 3), 1) and cit["row_label"] == "Total assets"
    assert cit["col_label"] == "31 March 2025 | Departmental Group"  # carried over from the first fragment of the table
    assert cit["bbox"] == [250.0, 120.0, 350.0, 140.0] and cit["quote"] == "28,873"
    assert cit["chunk_id"] in {e["chunk_id"] for e in row["evidence"]}
    assert c["verification"]["status"] == "verified" and all(v is not False for vs in checks_of(c).values() for v in vs)
    assert checks_of(c)["scope_consistent"] == [True] and checks_of(c)["period_consistent"] == [True]
    assert '[PDF p.3 (printed 13), table, row "Total assets", col "31 March 2025 | Departmental Group"]' in row["answer_text"]
    assert llm.steps() == ["directives", "plan", "answer"]
    assert row["usage"]["calls"] == 3 and row["usage"]["input_tokens"] == 300 and row["usage"]["cost_usd"] == 0.03
    assert [e["kind"] for e in row["evidence"]].count("email_message") == 3  # the conversation is recorded as shown
    assert row["verification"]["governing_instructions"]["column_preferences"] == DIRECTIVES["column_preferences"]
    receipt = conn.execute("SELECT status, counts_json FROM stage_receipts WHERE stage = 'answer' ORDER BY receipt_id DESC").fetchone()
    assert receipt["status"] == "ok" and json.loads(receipt["counts_json"])["claims_verified"] == 1


def test_calculation_uses_cell_values_and_decimal_not_the_models_numbers(conn, env):
    def reply(p):
        t = table_ref(p, 3)
        return answer(claim(
            "calculated", "Group total assets changed by {result}% against the prior year.", unit="%",
            period="31 March 2025 vs 31 March 2024", scope="Departmental Group",
            calculation={"formula": "(cur - prior) / prior * 100", "decimals": 2, "operands": [
                {"name": "cur", "label": "Total assets 2025", "ref": f"{t}.r1c2", "value": "99,999"},  # ignored: the cell is read
                {"name": "prior", "label": "Total assets 2024", "ref": f"{t}.r1c3"}]}))

    res = answer_question(conn, SOURCE_ID, "By what percentage did Group total assets change?", llm=FakeLLM(env, [reply]))
    c = res["claims"][0]
    expected = ((Decimal(28873) - Decimal(30169)) / Decimal(30169) * 100).quantize(Decimal("0.01"), rounding="ROUND_HALF_UP")
    assert c["calculation"]["result"] == str(expected) == "-4.30" and c["value"] == "-4.30"
    assert [o["value"] for o in c["calculation"]["operands"]] == ["28873", "30169"]
    assert [o["cell_id"] for o in c["calculation"]["operands"]] == [cell(3, 1, 2), cell(3, 1, 3)]
    assert "changed by -4.30% against" in c["text"] and c["verification"]["status"] == "verified"
    assert checks_of(c)["calculation_recomputed"] == [True]
    assert {x["cell_id"] for x in c["citations"]} == {cell(3, 1, 2), cell(3, 1, 3)}  # operands become citations


def test_calculation_with_bad_formula_or_missing_operand_fails(conn, env):
    def reply(p):
        t = table_ref(p, 3)
        return answer(claim("calculated", "It is {result}.", calculation={"formula": "cur ** 2", "decimals": 0, "operands": [
            {"name": "cur", "label": "x", "ref": f"{t}.r1c2"}]}))

    res = answer_question(conn, SOURCE_ID, "Square it?", llm=FakeLLM(env, [reply, reply]))
    c = res["claims"][0]
    assert c["value"] is None and c["verification"]["status"] == "failed" and checks_of(c)["calculation_recomputed"] == [False]
    assert res["status"] == "abstained" and "[not computed]" not in res["answer_text"]  # the failed claim is withheld


# ------------------------------------------------------------------ deterministic checks


def run_one(conn, env, make_claim, question=Q_ASSETS, n_answers=2):
    """Answer with the same (bad) claim before and after the repair round; return the stored claim."""
    llm = FakeLLM(env, [lambda p: answer(make_claim(p))] * n_answers)
    res = answer_question(conn, SOURCE_ID, question, llm=llm)
    return res, res["claims"][0], llm


def test_wrong_value_fails(conn, env):
    res, c, _ = run_one(conn, env, lambda p: total_assets(p, value="28,837", text="Total assets were 28,837."))
    assert checks_of(c)["value_matches_source"] == [False] and c["verification"]["status"] == "failed"
    assert res["status"] == "abstained" and "28,837" not in res["answer_text"]


def test_dropped_parentheses_change_the_sign_and_fail(conn, env):
    def bad(p):
        return claim("reported", "Total liabilities were 192,343.", value="192,343", unit="£000", period="31 March 2025",
                     scope="Departmental Group", cites=[(f"{table_ref(p, 4)}.r0c2", "")])  # fmt: skip

    _, c, _ = run_one(conn, env, bad, "What are Group total liabilities?")
    assert checks_of(c)["value_matches_source"] == [False]


def test_wrong_unit_scale_fails(conn, env):
    _, c, _ = run_one(conn, env, lambda p: total_assets(p, unit="£m", text="Total assets were £28,873m."))
    assert checks_of(c)["unit_consistent"] == [False] and checks_of(c)["value_matches_source"] == [True]


def test_period_that_contradicts_the_column_fails(conn, env):
    _, c, _ = run_one(conn, env, lambda p: total_assets(p, period="31 March 2024"))
    assert checks_of(c)["period_consistent"] == [False]


def test_core_column_fails_when_the_latest_email_says_group(conn, env):
    # claim honestly labelled Core, but the governing instruction says Group and the question does not ask for Core
    _, c, _ = run_one(conn, env, lambda p: total_assets(p, col=1))
    assert checks_of(c)["scope_consistent"] == [False] and c["verification"]["status"] == "failed"
    # claim says Group while citing the Core column
    _, c2, _ = run_one(conn, env, lambda p: total_assets(p, col=1, scope="Departmental Group"))
    assert checks_of(c2)["scope_consistent"] == [False]
    assert "Core" in next(k["detail"] for k in c2["verification"]["checks"] if k["name"] == "scope_consistent")


def test_core_column_is_accepted_when_the_question_asks_for_core(conn, env):
    res, c, _ = run_one(conn, env, lambda p: total_assets(p, col=1), "What are the Core Department total assets?", n_answers=1)
    assert checks_of(c)["scope_consistent"] == [True] and res["status"] == "answered"


def test_without_governing_instruction_scope_is_not_checkable(conn, env):
    llm = FakeLLM(env, [lambda p: answer(total_assets(p, col=1))], directives={"governing": [], "superseded": [], "column_preferences": []})
    res = answer_question(conn, SOURCE_ID, Q_ASSETS, llm=llm)
    assert checks_of(res["claims"][0])["scope_consistent"] == [None] and res["status"] == "answered"


def test_instruction_with_invented_quote_is_dropped(conn, env):
    bad = {"governing": [{"topic": "scope", "instruction": "Use Core.", "message_seq": 3, "quote": "Always use the Core figures."}],
           "superseded": [], "column_preferences": []}  # fmt: skip
    llm = FakeLLM(env, [lambda p: answer(total_assets(p))], directives=bad)
    res = answer_question(conn, SOURCE_ID, Q_ASSETS, llm=llm)
    gov = stored(conn, res["answer_id"])["verification"]["governing_instructions"]
    assert gov["governing"] == [] and "dropped" in gov["note"]


def test_quote_must_be_verbatim_whitespace_insensitive(conn, env):
    def make(quote):
        return lambda p: claim("reported", "The notes form part of the accounts.",
                               cites=[(unit_ref(p, "The notes on pages 20 to 40"), quote)])  # fmt: skip

    res, c, _ = run_one(conn, env, make("The notes on pages 20 to 40\n  form part of   these accounts."), "Do the notes form part?", 1)
    assert checks_of(c)["quote_verbatim"] == [True] and res["status"] == "answered"
    assert c["citations"][0]["page_no"] == 4 and c["citations"][0]["unit_id"].endswith(":p0004:u0002")
    _, c2, _ = run_one(conn, env, make("The notes on pages 20 to 41 form part of these accounts."), "Do the notes form part?")
    assert checks_of(c2)["quote_verbatim"] == [False] and c2["verification"]["status"] == "failed"


def test_value_in_text_must_be_printed_in_the_quote_with_its_unit(conn, env):
    def fig(value, unit, quote="2024-25: £28.9bn"):
        return lambda p: claim("reported", f"Figure 2 shows {value} for 2024-25.", value=value, unit=unit, period="2024-25",
                               cites=[(unit_ref(p, "2024-25: £28.9bn"), quote)])  # fmt: skip

    res, c, _ = run_one(conn, env, fig("£28.9bn", "£bn"), "What does Figure 2 show?", 1)
    assert res["status"] == "answered" and checks_of(c)["unit_consistent"] == [True]
    _, c2, _ = run_one(conn, env, fig("£28.9bn", "£m"), "What does Figure 2 show?")
    assert checks_of(c2)["unit_consistent"] == [False]
    _, c3, _ = run_one(conn, env, fig("£29.8bn", "£bn"), "What does Figure 2 show?")
    assert checks_of(c3)["value_matches_source"] == [False]


def test_number_in_wording_that_no_source_backs_is_detected(conn, env):
    _, c, _ = run_one(conn, env, lambda p: total_assets(p, text="Total assets were 28,873 (£000), up 4.5% on last year."))
    assert checks_of(c)["numbers_backed"] == [False]
    assert "4.5" in next(k["detail"] for k in c["verification"]["checks"] if k["name"] == "numbers_backed")
    assert verify.unbacked_numbers("rose to 28,873 from 30,169", {Decimal(28873)}) == ["30,169"]
    assert verify.unbacked_numbers("liabilities of 192,343", {Decimal(192343)}) == []  # sign-insensitive


def test_reference_not_in_the_evidence_fails(conn, env):
    _, c, _ = run_one(conn, env, lambda p: claim("reported", "Total assets were 28,873.", value="28,873", unit="£000",
                                                 cites=[("T99.r1c2", "")]))  # fmt: skip
    assert checks_of(c)["ids_exist"] == [False] and c["citations"][0]["resolved"] is False
    # a real stored id that was never retrieved is rejected too (email-only plan -> no document evidence)
    llm = FakeLLM(env, [answer(claim("reported", "Total assets were 28,873.", value="28,873", unit="£000", period="31 March 2025",
                                     cites=[(cell(3, 1, 2), "")]))] * 2, plan={"queries": [], "lookups": [], "pages": []})  # fmt: skip
    res = answer_question(conn, SOURCE_ID, Q_ASSETS, llm=llm)
    assert checks_of(res["claims"][0])["cited_chunk_in_evidence"] == [False]


def test_cell_of_another_source_is_rejected(conn, env):
    reg = Registry()
    other = verify.enrich_citation(conn, "src_other", cell(3, 1, 2), "", reg, [])
    assert other["resolved"] is False and "not stored for this source" in other["error"]


# ------------------------------------------------------------------ uncertain readings and readback


def liabilities_core(p):
    return claim("reported", "Core total liabilities were (190,100) (£000).", value="(190,100)", unit="£000",
                 period="31 March 2025", scope="Core Department", cites=[(f"{table_ref(p, 4)}.r0c1", "")])  # fmt: skip


Q_CORE_LIAB = "What are the Core Department total liabilities?"


def test_uncertain_cell_makes_the_claim_unverified(conn, env, monkeypatch):
    monkeypatch.setenv("DOCINTEL_ANSWER_UNCERTAIN", "strict")
    llm = FakeLLM(env, [lambda p: answer(liabilities_core(p))])
    res = answer_question(conn, SOURCE_ID, Q_CORE_LIAB, llm=llm)
    c = res["claims"][0]
    assert checks_of(c)["source_reading_certain"] == [False] and c["verification"]["status"] == "unverified"
    assert res["status"] == "partially_supported" and "Not verified" in res["answer_text"]
    assert llm.steps() == ["directives", "plan", "answer"]  # an uncertain reading is not a repairable model error
    assert claims_from_answer(stored(conn, res["answer_id"]))[0].supported is False  # the grader does not accept it
    assert "? " in render_table(conn, ids.table_id(ids.page_id(DOC_ID, 4), 1), Registry())  # the model is told


@pytest.mark.parametrize(("policy", "reading", "status"), [
    ("strict", "(190,100)", "unverified"),     # confirmed by the page image, but policy keeps it unverified
    ("readback", "(190,100)", "verified"),     # blind reading equals the stored text -> resolved, recorded
    ("readback", "(190,700)", "failed"),       # blind reading disagrees -> the claim fails
    ("readback", "190,100", "failed"),         # sign lost in the reading counts as a disagreement
])  # fmt: skip
def test_visual_readback_policy(conn, env, monkeypatch, policy, reading, status):
    monkeypatch.setenv("DOCINTEL_ANSWER_READBACK", "1")
    monkeypatch.setenv("DOCINTEL_ANSWER_UNCERTAIN", policy)
    add_page_images(conn, env, DOC_ID, [2, 3, 4])
    llm = FakeLLM(env, [lambda p: answer(liabilities_core(p))], readback=lambda i, prompt: {"text": reading, "readable": True})
    res = answer_question(conn, SOURCE_ID, Q_CORE_LIAB, llm=llm)
    c = res["claims"][0]
    assert c["verification"]["status"] == status
    rb = llm.calls[-1]
    assert rb["step"] == "readback" and len(rb["images"]) == 1 and rb["images"][0][:8] == b"\x89PNG\r\n\x1a\n"
    assert "190" not in rb["prompt"]  # the expected value is never shown to the reader
    assert checks_of(c)["visual_readback"] == [reading == "(190,100)"]
    assert ("uncertain_resolved_by_readback" in checks_of(c)) == (status == "verified")


def test_readback_crop_covers_labels_and_turns_rotated_pages_upright(conn, env):
    import io

    from PIL import Image

    add_page_images(conn, env, DOC_ID, [3, 4], rotation={4: 90})
    upright = readback.cell_target(conn, cell(3, 1, 2))
    assert upright.focus == [250.0, 120.0, 350.0, 140.0]
    assert upright.region[0] == 50.0 and upright.region[2] == 350.0  # reaches left to the row label
    img = Image.open(io.BytesIO(readback.render_crop(conn, upright)))
    assert img.width > img.height
    rotated = Image.open(io.BytesIO(readback.render_crop(conn, readback.cell_target(conn, cell(4, 0, 1)))))
    assert rotated.height > rotated.width  # same landscape strip, rotated by the page's content rotation
    assert img.getpixel((img.width - 12, img.height // 2))[0] > 200 and any(
        img.getpixel((x, img.height // 2)) == (230, 0, 0) for x in range(img.width))  # the cell is outlined in red


# ------------------------------------------------------------------ abstention, repair, status, storage


def test_unanswerable_question_is_stored_as_abstained(conn, env):
    reply = answer(claim("abstention", "The material gives no figure for 2030-31; no forecast for that year is in the evidence."),
                   outcome="abstained")  # fmt: skip
    res = answer_question(conn, SOURCE_ID, "What will Group total assets be in 2030-31?", llm=FakeLLM(env, [reply]))
    row = stored(conn, res["answer_id"])
    assert row["status"] == "abstained" and row["answer_text"].startswith(ABSTAIN_LEAD)
    assert row["claims"][0]["kind"] == "abstention" and row["claims"][0]["value"] is None
    assert row["verification"]["status"] == "abstained"
    q = conn.execute("SELECT origin, label FROM questions WHERE question_id = ?", (row["question_id"],)).fetchone()
    assert q["origin"] == "user" and q["label"] is None


def test_abstention_may_not_carry_a_figure(conn, env):
    reply = answer(claim("abstention", "Not available; perhaps 31,000.", value="31,000"), outcome="abstained")
    res = answer_question(conn, SOURCE_ID, "What will total assets be next year?", llm=FakeLLM(env, [reply, reply]))
    assert checks_of(res["claims"][0])["abstention_has_no_value"] == [False]
    assert res["status"] == "abstained" and "31,000" not in res["answer_text"]


def test_email_claim_is_cited_to_the_message_and_cannot_invent(conn, env):
    ok = answer(claim("email", "Lead set the deadline as 8 December 2026 in the message of 3 Dec 2026.", value="8 December 2026",
                      cites=[("E3", "The deadline is 8 December 2026.")]))  # fmt: skip
    res = answer_question(conn, SOURCE_ID, "What is the deadline?", llm=FakeLLM(env, [ok], plan={"queries": [], "lookups": [], "pages": []}))
    cit = res["claims"][0]["citations"][0]
    assert res["status"] == "answered" and cit["source"] == "email" and cit["message_seq"] == 3
    assert cit["message_date"] == "3 Dec 2026" and cit["sender"] == "Lead" and "stored_text" not in cit
    assert "[Email 3 Dec 2026, Lead]" in res["answer_text"]
    bad = answer(claim("email", "The review is approved.", cites=[("E3", "The review has been approved.")]))
    res2 = answer_question(conn, SOURCE_ID, "Is the review approved?", llm=FakeLLM(env, [bad, bad], plan={"queries": [], "lookups": [], "pages": []}))
    assert res2["claims"][0]["verification"]["status"] == "failed" and res2["status"] == "abstained"
    assert "approved" not in res2["answer_text"].replace("cannot be answered", "")


def test_repair_round_fixes_a_failed_claim_once(conn, env):
    first = lambda p: answer(total_assets(p, value="28,837", text="Total assets were 28,837."))
    llm = FakeLLM(env, [first, lambda p: answer(total_assets(p))])
    res = answer_question(conn, SOURCE_ID, Q_ASSETS, llm=llm)
    assert llm.steps() == ["directives", "plan", "answer", "repair"]
    repair_prompt = llm.calls[-1]["prompt"]
    assert "value_matches_source" in repair_prompt and "28,837" in repair_prompt and '"claim_id": "c1"' in repair_prompt
    assert res["status"] == "answered" and res["claims"][0]["value"] == "28,873"
    rr = next(k for k in stored(conn, res["answer_id"])["verification"]["checks"] if k["name"] == "repair_round")
    assert rr["ok"] is True and "value_matches_source" in rr["detail"]


def test_only_one_repair_round_and_failed_claims_are_withheld(conn, env):
    good_and_bad = lambda p: answer(total_assets(p), total_assets(p, col=3, value="30,196", text="Prior year total assets were 30,196."))
    llm = FakeLLM(env, [good_and_bad, good_and_bad, good_and_bad])
    res = answer_question(conn, SOURCE_ID, "What are Group total assets in both years?", llm=llm)
    assert llm.steps().count("repair") == 1 and len(llm.answers) == 1  # third scripted answer never requested
    assert res["status"] == "partially_supported"
    assert [c["verification"]["status"] for c in res["claims"]] == ["verified", "failed"]
    assert "28,873" in res["answer_text"] and "30,196" not in res["answer_text"] and "failed verification" in res["answer_text"]
    text_check = next(k for k in res["verification"]["checks"] if k["name"] == "answer_text_numbers_backed")
    assert text_check["ok"] is True


def test_follow_up_retrieval_runs_at_most_once(conn, env):
    first = lambda p: answer(total_assets(p), missing=["public correspondence contact"])
    again = lambda p: answer(total_assets(p), missing=["something else entirely"])
    llm = FakeLLM(env, [first, again])
    res = answer_question(conn, SOURCE_ID, Q_ASSETS, llm=llm)
    assert llm.steps() == ["directives", "plan", "answer", "answer"]
    assert "public.enquiries@example.invalid" in llm.calls[-1]["prompt"] and "public.enquiries" not in llm.calls[-2]["prompt"]
    assert any(e["origin"].startswith("follow_up") for e in stored(conn, res["answer_id"])["evidence"])


def test_page_number_claims_take_the_page_from_the_stored_location(conn, env):
    plan = {"queries": [], "lookups": [], "pages": [-1]}
    reply = lambda p: answer(claim("reported", "The address public.enquiries@example.invalid is printed on physical page {page}.",
                                   value="999", value_from="citation_page",
                                   cites=[(unit_ref(p, "Public correspondence"), "Public correspondence: public.enquiries@example.invalid")]))  # fmt: skip
    res = answer_question(conn, SOURCE_ID, "Which page shows the public correspondence address?", llm=FakeLLM(env, [reply], plan=plan))
    c = res["claims"][0]
    assert c["value"] == "5" and c["unit"] == "physical page" and "physical page 5." in c["text"] and res["status"] == "answered"
    assert {e["page_start"] for e in res["evidence"] if e["origin"] == "page_requested"} == {5}


def test_status_rules():
    def c(kind, status):
        return {"kind": kind, "text": "t", "citations": [], "verification": {"status": status, "checks": []}}

    assert overall_status([c("reported", "verified"), c("abstention", "verified")]) == "answered"
    assert overall_status([c("reported", "verified"), c("reported", "unverified")]) == "partially_supported"
    assert overall_status([c("reported", "verified"), c("calculated", "failed")]) == "partially_supported"
    assert overall_status([c("abstention", "verified")]) == "abstained"
    assert overall_status([c("reported", "failed")]) == "abstained"
    assert overall_status([]) == "abstained"
    assert compose_answer([], "abstained").startswith(ABSTAIN_LEAD)


def test_llm_unavailable_is_a_stored_failure_not_an_answer(conn, env, monkeypatch):
    monkeypatch.setenv("DOCINTEL_LLM_PROVIDER", "none")
    res = answer_question(conn, SOURCE_ID, Q_ASSETS)
    row = stored(conn, res["answer_id"])
    assert row["status"] == "failed" and row["claims"] == [] and "LLM unavailable" in row["answer_text"]
    receipt = conn.execute("SELECT status, error FROM stage_receipts WHERE stage = 'answer' ORDER BY receipt_id DESC").fetchone()
    assert receipt["status"] == "failed" and "LLM unavailable" in receipt["error"]
    assert conn.execute("SELECT COUNT(*) FROM failures WHERE stage = 'answer'").fetchone()[0] == 1


def test_answer_all_answers_every_email_question_and_keeps_history(conn, env, monkeypatch):
    monkeypatch.setenv("DOCINTEL_LLM_CACHE", "1")
    extract_questions(conn, SOURCE_ID, use_llm=False)
    reply = answer(claim("email", "Lead said on 3 Dec 2026 to use the Departmental Group figures.",
                         cites=[("E3", "Use the Departmental Group figures.")]))  # fmt: skip
    llm = FakeLLM(env, [reply, reply], plan={"queries": [], "lookups": [], "pages": []})
    first = answer_all(conn, SOURCE_ID, llm=llm, concurrency=1)
    second = answer_all(conn, SOURCE_ID, llm=llm, concurrency=1)
    assert len(first) == len(second) == 1 and first[0]["answer_id"] != second[0]["answer_id"]
    rows = conn.execute("SELECT question_id, status FROM answers WHERE source_id = ? ORDER BY created_at", (SOURCE_ID,)).fetchall()
    assert len(rows) == 2 and {r["status"] for r in rows} == {"answered"} and len({r["question_id"] for r in rows}) == 1
    assert llm.steps().count("answer") == 1  # the second run is served from the LLM cache


def test_everything_is_readable_from_a_fresh_connection(conn, env):
    res = answer_question(conn, SOURCE_ID, Q_ASSETS, llm=FakeLLM(env, [lambda p: answer(total_assets(p))]))
    conn.close()
    fresh = db.connect(get_settings().db_path)
    try:
        from docintel.answer import report

        a = report.load_answer(fresh, res["answer_id"])
        md = report.answer_markdown(a)
        assert a["status"] == "answered" and "28,873" in md and "value_matches_source" in md and "Evidence given to the model" in md
        assert [x["answer_id"] for x in report.latest_answers(fresh, SOURCE_ID)] == [res["answer_id"]]
        graded = claims_from_answer(dict(fresh.execute("SELECT * FROM answers").fetchone()))
        assert graded[0].supported is True and graded[0].pages == [3] and graded[0].source_types == ["pdf"]
    finally:
        fresh.close()


def test_messages_and_directive_defaults(conn):
    msgs = load_messages(conn, SOURCE_ID)
    assert [m.ref for m in msgs] == ["E1", "E2", "E3"] and msgs[-1].is_latest and msgs[0].display_date == "1 Dec 2026"
    assert all(m.chunk_id and m.unit_id for m in msgs)
    assert Directives().to_dict()["column_preferences"] == []


# ------------------------------------------------------------------ sibling values and page images


def test_number_established_by_a_sibling_claim_is_backed_only_while_that_claim_stands(conn, env):
    def reply(prior_value):
        def make(p):
            cur = total_assets(p, text="Total assets were 28,873 (£000), against 30,169 a year earlier.")
            prior = total_assets(p, col=3, value=prior_value, text=f"Prior-year total assets were {prior_value} (£000).")
            return answer(cur, prior)
        return make

    res = answer_question(conn, SOURCE_ID, "Compare Group total assets for both years.", llm=FakeLLM(env, [reply("30,169")]))
    first = res["claims"][0]
    assert res["status"] == "answered" and checks_of(first)["numbers_backed"] == [True]
    assert "value of claim c2" in next(k["detail"] for k in first["verification"]["checks"] if k["name"] == "numbers_backed")
    # the sibling misreports its own cell -> it fails, and the sentence that leaned on its number fails with it
    bad = reply("30,196")
    res2 = answer_question(conn, SOURCE_ID, "Compare Group total assets for the two years.", llm=FakeLLM(env, [
        lambda p: answer(total_assets(p, text="Total assets were 28,873 (£000), against 30,196 a year earlier."), bad(p)["claims"][1]),
    ] * 2))  # fmt: skip
    assert [c["verification"]["status"] for c in res2["claims"]] == ["failed", "failed"]
    assert res2["status"] == "abstained" and "30,196" not in res2["answer_text"]


def test_page_image_is_shown_for_figure_evidence_but_values_still_need_a_reference(conn, env, monkeypatch):
    add_page_images(conn, env, DOC_ID, [4])
    plan = {"queries": ["Figure 2 Group total assets"], "lookups": [], "pages": []}

    def reply(p):
        assert "PAGE IMAGES" in p and "physical page(s) 4" in p
        return answer(claim("reported", "Figure 2 shows £28.9bn for 2024-25.", value="£28.9bn", unit="£bn", period="2024-25",
                            cites=[(unit_ref(p, "2024-25: £28.9bn"), "2024-25: £28.9bn")]))  # fmt: skip

    llm = FakeLLM(env, [reply], plan=plan)
    res = answer_question(conn, SOURCE_ID, "What does Figure 2 show for 2024-25?", llm=llm)
    call = next(c for c in llm.calls if c["step"] == "answer")
    assert len(call["images"]) == 1 and call["images"][0][:3] == b"\xff\xd8\xff"  # one JPEG page
    assert stored(conn, res["answer_id"])["verification"]["page_images_shown"] == [4] and res["status"] == "answered"
    monkeypatch.setenv("DOCINTEL_ANSWER_PAGE_IMAGES", "0")
    llm2 = FakeLLM(env, [lambda p: answer(claim("abstention", "Nothing."), outcome="abstained")], plan=plan)
    answer_question(conn, SOURCE_ID, "What does Figure 2 show for 2023-24?", llm=llm2)
    assert next(c for c in llm2.calls if c["step"] == "answer")["images"] == []


def test_year_span_in_wording_is_backed_by_the_year_it_ends_in(conn, env):
    ok = lambda p: answer(total_assets(p, text="For 2024-25, total assets were 28,873 (£000)."))
    res = answer_question(conn, SOURCE_ID, "What are Group total assets?", llm=FakeLLM(env, [ok]))
    assert res["status"] == "answered"  # the column is headed 31 March 2025
    bad = lambda p: answer(total_assets(p, text="For 2022-23, total assets were 28,873 (£000)."))
    res2 = answer_question(conn, SOURCE_ID, "What are the Group total assets?", llm=FakeLLM(env, [bad, bad]))
    assert checks_of(res2["claims"][0])["numbers_backed"] == [False]
