from docintel.evaluation.normalize import (
    label_key,
    normalise_text,
    numeric_value_form,
    parse_number,
    tokenise,
    word_vocabulary,
)


def test_unicode_folding_quotes_dashes_ligatures_soft_hyphen():
    text = "ﬁnancial Trea­sury’s “Group” 2024–25 − 0.9% x"
    assert normalise_text(text) == "financial treasury's \"group\" 2024-25 - 0.9% x"


def test_currency_and_percent_spacing():
    assert tokenise("£ 65bn and 2.4 %").numbers == ["£65bn", "2.4%"]


def test_numeric_tokens_keep_sign_brackets_commas_and_scale():
    t = tokenise("Total assets 28,873 (181,784) 2.4% £65bn £2.26bn -0.9% –0.9% 12.2")
    assert t.words == ["total", "assets"]
    assert t.numbers == ["28,873", "(181,784)", "2.4%", "£65bn", "£2.26bn", "-0.9%", "-0.9%", "12.2"]


def test_strict_numeric_distinguishes_comma_dot_and_brackets():
    a, b, c, d = (tokenise(s).numbers for s in ("1,234", "1.234", "1234", "(1,234)"))
    assert len({tuple(a), tuple(b), tuple(c), tuple(d)}) == 4
    assert numeric_value_form(a[0]) == numeric_value_form(c[0]) == "1234"
    assert numeric_value_form(b[0]) == "1.234"


def test_range_hyphen_is_not_a_minus_sign():
    assert sorted(tokenise("2024-25 and 2023–24").numbers) == ["2023", "2024", "24", "25"]
    assert tokenise("(2023-24 £30.2bn)").numbers == ["2023", "£30.2bn", "24"]


def test_bracketed_number_only_when_alone_in_brackets():
    assert tokenise("9.6 (14.1) target (335)").numbers == ["9.6", "(14.1)", "(335)"]


def test_footnote_marker_glued_to_word_is_split():
    t = tokenise("Group72 (Restated)73 SW1A 2HQ 1st")
    assert t.words == ["group", "restated", "sw1a", "2hq", "1st"]
    assert t.numbers == ["72", "73"]


def test_punctuation_separates_words_and_email_parts():
    t = tokenise("Email: public.enquiries@hmtreasury.gov.uk; non-budget, ‘Resource’")
    assert t.words == ["email", "public", "enquiries", "hmtreasury", "gov", "uk", "non", "budget", "resource"]
    assert t.numbers == []


def test_nil_dash_produces_no_token():
    assert tokenise("Taxation – 56 – 95").numbers == ["56", "95"]


def test_line_break_hyphenation_uses_vocabulary():
    vocab = word_vocabulary([["international", "day", "to", "today", "non", "compliance", "noncompliance"]])
    assert tokenise("Interna-\ntional day-to-\nday non-\ncompliance", vocab).words == [
        "international", "day", "to", "day", "non", "compliance"]
    assert tokenise("Interna-\ntional").words == ["interna", "tional"]  # no vocabulary: never joined


def test_case_insensitive_words():
    assert tokenise("HM Treasury").words == tokenise("hm TREASURY").words


def test_parse_number():
    assert parse_number("(1,234)") == "-1234"
    assert parse_number("28,873") == "28873"
    assert parse_number("-0.9%") == "-0.9"
    assert parse_number("−0.9%") == "-0.9"
    assert parse_number("£65bn") == "65"
    assert parse_number("2.40") == "2.4"
    assert parse_number("(0.0)") == "0"
    assert parse_number("–") is None
    assert parse_number("abc") is None
    assert parse_number("12 34") is None


def test_label_key():
    assert label_key("Total Budget and Non-budget") == "total budget and non budget"
    assert label_key("Departmental Group\n(Restated)73") == "departmental group restated 73"
    assert label_key("Taxpayers’ Equity") == "taxpayers equity"
