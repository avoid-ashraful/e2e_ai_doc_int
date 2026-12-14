"""Citation enrichment from the database and deterministic verification of every claim.

The model supplies references, quotes, a formula and its wording. Everything else in a stored
claim - page numbers, printed labels, row and column labels, boxes, table ids, cell texts, operand
values and calculation results - is filled here from the database, and every claim is then
checked against the stored rows. A check that fails is recorded; nothing is loosened to pass.
"""

from __future__ import annotations

import re
import sqlite3
from decimal import Decimal, InvalidOperation
from typing import Any

from .. import db
from .calc import (
    CalcError,
    evaluate,
    fold,
    format_number,
    numbers_in,
    parse_printed,
    plain,
    round_half_up,
    squash,
)
from .context import Directives, Message
from .evidence import Registry

_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_FY = re.compile(r"\b((?:19|20)\d{2})\s?[-/]\s?(\d{4}|\d{2})\b")
_YEAR = re.compile(r"\b((?:19|20)\d{2})\b")
_TERM_STOP = frozenset(["a", "an", "and", "of", "the", "for", "to", "in", "on", "at"])
HARD = "hard"  # a failed hard check fails the claim
SOFT = "soft"  # a failed soft check leaves the claim 'unverified'


def check(name: str, ok: bool | None, detail: str = "", severity: str = HARD) -> dict[str, Any]:
    return {"name": name, "ok": ok, "detail": detail, "severity": severity}


# --------------------------------------------------------------------------- units, periods, scope


def canonical_unit(text: str | None) -> str | None:
    """Printed scale of a monetary or percentage value: '£m', '£000', '£bn', '£tn', '£', '%'.
    None when the text names no such scale (counts, FTE, names...)."""
    t = fold(text).lower()
    if not t.strip():
        return None
    if "%" in t or re.search(r"\bper\s?cent\b|\bpercentage\b", t):
        return "%"
    compact = re.sub(r"\s+", "", t)
    if re.search(r"£'?0{3}|£k\b|\bthousands?\b|\b000s?\b", t) or re.search(r"£'?000", compact):
        return "£000"
    if re.search(r"£\s?bn\b|\bbillions?\b|\bbn\b", t):
        return "£bn"
    if re.search(r"£\s?tn\b|\btrillions?\b", t):
        return "£tn"
    if re.search(r"£\s?m\b|\bmillions?\b|\bgbp\s?m\b", t):
        return "£m"
    if "£" in t or re.search(r"\bgbp\b|\bpounds?\b", t):
        return "£"
    return None


def unit_near_value(quote: str, value: str) -> str | None:
    """Scale printed next to a value inside a quote ('£1.2bn', '2.4%', '£356.3 billion')."""
    q, v = fold(quote), fold(value).strip()
    core = re.sub(r"^[£$€(\s]+|[%)\s]+$|(?<=\d)\s?(?:bn|m|k|tn|million|billion|trillion|thousand)$", "", v, flags=re.IGNORECASE)
    i = q.find(core) if core else -1
    if i < 0:
        return None
    before, after = q[max(0, i - 2):i], q[i + len(core):i + len(core) + 10].lower()
    if re.match(r"\s?(%|per\s?cent)", after):
        return "%"
    money = "£" in before
    for pat, unit in ((r"\s?(bn|billion)\b", "£bn"), (r"\s?(tn|trillion)\b", "£tn"), (r"\s?(m|million)\b", "£m"),
                      (r"\s?(k|thousand)\b", "£000")):  # fmt: skip
        if re.match(pat, after) and (money or unit != "£m" or re.match(r"\s?million", after)):
            return unit
    return "£" if money else None


def period_years(text: str | None) -> set[int]:
    """End-years named by a period label: '2024-25' -> {2025}, '31 March 2024' -> {2024}."""
    t = fold(text)
    out: set[int] = set()
    for m in _FY.finditer(t):
        start, end = int(m.group(1)), m.group(2)
        out.add(int(end) if len(end) == 4 else (start // 100) * 100 + int(end) + (100 if int(end) < start % 100 else 0))
    for m in _YEAR.finditer(_FY.sub(" ", t)):
        out.add(int(m.group(1)))
    return out


def _tokens(text: str | None) -> set[str]:
    return {t.lower() for t in _WORD.findall(fold(text))}


def term_in(term: str, text: str | None) -> bool:
    """Every content word of `term` occurs in `text` (case- and punctuation-insensitive)."""
    words = _tokens(term) - _TERM_STOP
    return bool(words) and words <= _tokens(text)


def any_term(terms: list[str], text: str | None) -> bool:
    return any(term_in(t, text) for t in terms)


# --------------------------------------------------------------------------- enrichment


def _carried_col_label(conn: sqlite3.Connection, row: sqlite3.Row) -> tuple[str | None, bool]:
    label = row["col_label"]
    if (label or "").strip() or not row["logical_table_id"] or row["logical_table_id"] == row["table_id"]:
        return label, False
    h = conn.execute(
        "SELECT col_label FROM table_cells WHERE table_id = ? AND col_idx = ? AND col_label IS NOT NULL"
        " AND TRIM(col_label) <> '' ORDER BY is_col_header, row_idx LIMIT 1",
        (row["logical_table_id"], row["col_idx"]),
    ).fetchone()
    return (h["col_label"], True) if h else (label, False)


def load_cell(conn: sqlite3.Connection, cell_id: str) -> dict[str, Any] | None:
    row = conn.execute(
        "SELECT c.*, t.title, t.unit_scale, t.page_no, t.page_id, t.document_id, t.logical_table_id,"
        " t.unit_id AS table_unit_id, d.source_id, p.printed_label FROM table_cells c JOIN tables t USING (table_id)"
        " JOIN documents d ON d.document_id = t.document_id LEFT JOIN pages p ON p.page_id = t.page_id WHERE c.cell_id = ?",
        (cell_id,),
    ).fetchone()
    if row is None:
        return None
    col_label, carried = _carried_col_label(conn, row)
    chunk = conn.execute(
        "SELECT chunk_id FROM chunk_units WHERE unit_id = ? AND role = 'primary'", (row["table_unit_id"],)).fetchone()  # fmt: skip
    return dict(row) | {"col_label": col_label, "col_label_carried": carried, "chunk_id": chunk["chunk_id"] if chunk else None}


def load_unit(conn: sqlite3.Connection, unit_id: str) -> dict[str, Any] | None:
    row = conn.execute(
        "SELECT u.*, p.printed_label FROM units u LEFT JOIN pages p ON p.page_id = u.page_id WHERE u.unit_id = ?", (unit_id,)
    ).fetchone()
    if row is None:
        return None
    chunk = conn.execute("SELECT chunk_id FROM chunk_units WHERE unit_id = ? AND role = 'primary'", (unit_id,)).fetchone()
    return dict(row) | {"chunk_id": chunk["chunk_id"] if chunk else None}


def _blank_citation(ref: str) -> dict[str, Any]:
    return {"source": None, "ref": ref, "chunk_id": None, "unit_id": None, "page_no": None, "printed_label": None,
            "table_id": None, "cell_id": None, "row_label": None, "col_label": None, "bbox": None, "quote": None,
            "message_seq": None, "message_date": None, "resolved": False}  # fmt: skip


def enrich_citation(conn: sqlite3.Connection, source_id: str, ref: str, quote: str, reg: Registry,
                    messages: list[Message]) -> dict[str, Any]:  # fmt: skip
    """A stored-shape citation for a model reference; `resolved` False (with `error`) if it does not
    name a stored row of this source."""
    cit = _blank_citation(ref)
    target = reg.resolve(ref)
    if target is None:
        return cit | {"error": f"reference {ref!r} is not one of the references in the evidence"}
    kind, ident = target
    if kind == "email":
        m = next((m for m in messages if str(m.seq) == ident), None)
        if m is None:
            return cit | {"source": "email", "error": f"no email message {ident} in this conversation"}
        return cit | {
            "source": "email", "resolved": True, "chunk_id": m.chunk_id, "unit_id": m.unit_id, "quote": quote or None,
            "message_seq": m.seq, "message_date": m.display_date, "message_sent_utc": m.sent_utc,
            "sender": m.sender_name, "message_pk": m.message_pk, "uncertain": m.uncertain, "stored_text": m.body,
            "message_sent_raw": m.sent_raw,
        }
    if kind == "cell":
        c = load_cell(conn, ident)
        if c is None or c["source_id"] != source_id:
            return cit | {"source": "pdf", "cell_id": ident, "error": f"cell {ident} is not stored for this source"}
        if c["is_col_header"]:
            return cit | {"source": "pdf", "cell_id": ident, "error": "reference points at a column header, not a value cell"}
        return cit | {
            "source": "pdf", "resolved": True, "chunk_id": c["chunk_id"], "unit_id": c["table_unit_id"],
            "page_no": c["page_no"], "printed_label": c["printed_label"], "table_id": c["table_id"], "cell_id": ident,
            "row_label": c["row_label"], "col_label": c["col_label"], "bbox": db.unj(c["bbox"]), "quote": c["text"],
            "stored_text": c["text"], "numeric_value": c["numeric_value"], "uncertain": bool(c["uncertain"]),
            "table_title": c["title"], "unit_scale": c["unit_scale"], "unit_kind": "table_cell",
            "col_label_carried": c["col_label_carried"],
        }
    u = load_unit(conn, ident)
    if u is None or u["source_id"] != source_id:
        return cit | {"source": "pdf", "unit_id": ident, "error": f"unit {ident} is not stored for this source"}
    if u["message_pk"]:
        m = next((m for m in messages if m.message_pk == u["message_pk"]), None)
        if m is not None:
            return enrich_citation(conn, source_id, m.ref, quote, reg, messages)
    section = db.unj(u["section_path"], []) or []
    return cit | {
        "source": "pdf", "resolved": True, "chunk_id": u["chunk_id"], "unit_id": ident, "page_no": u["page_no"],
        "printed_label": u["printed_label"], "table_id": u["table_id"], "bbox": db.unj(u["bbox"]), "quote": quote or None,
        "stored_text": u["text"], "uncertain": bool(u["uncertain"]), "unit_kind": u["kind"],
        "section": section[-1] if section else None,
    }


def _decimal(text: str | None) -> Decimal | None:
    try:
        return None if text in (None, "") else Decimal(str(text))
    except InvalidOperation:
        return None


def build_claims(conn: sqlite3.Connection, source_id: str, raw_claims: list[dict[str, Any]], reg: Registry,
                 messages: list[Message]) -> list[dict[str, Any]]:  # fmt: skip
    """Stored-shape claims from the model's output: citations enriched from the database, operand
    values read from the cited cells, results computed with Decimal, placeholders filled."""
    claims: list[dict[str, Any]] = []
    for n, raw in enumerate(raw_claims, 1):
        kind = raw.get("kind") if raw.get("kind") in ("reported", "calculated", "email", "abstention") else "reported"
        citations: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()

        def cite(ref: str, quote: str = "", citations=citations, seen=seen) -> dict[str, Any]:
            c = enrich_citation(conn, source_id, ref, quote, reg, messages)
            key = (c.get("cell_id") or c.get("unit_id") or ref, squash(quote))
            if key not in seen:
                seen.add(key)
                citations.append(c)
            return c

        for c in raw.get("citations") or []:
            if str(c.get("ref") or "").strip():
                cite(str(c["ref"]), str(c.get("quote") or ""))
        value = str(raw.get("value") or "").strip() or None
        unit = str(raw.get("unit") or "").strip() or None
        calc_out: dict[str, Any] | None = None
        calc_error: str | None = None
        text = str(raw.get("text") or "").strip()
        if kind == "calculated":
            rc = raw.get("calculation") or {}
            operands: list[dict[str, Any]] = []
            values: dict[str, Decimal] = {}
            for o in rc.get("operands") or []:
                name = str(o.get("name") or "").strip()
                ref = str(o.get("ref") or "").strip()
                c = cite(ref, str(o.get("quote") or "")) if ref else _blank_citation("")
                dec: Decimal | None = None
                origin = ""
                if c.get("cell_id") and c.get("resolved"):
                    dec = _decimal(c.get("numeric_value"))
                    if dec is None:
                        dec = parse_printed(c.get("stored_text"))
                    origin = "cell"
                elif c.get("resolved"):
                    dec = parse_printed(str(o.get("value") or ""))
                    origin = "text"
                operands.append({
                    "name": name, "label": str(o.get("label") or name), "value": None if dec is None else plain(dec),
                    "cell_id": c.get("cell_id"), "unit_id": None if c.get("cell_id") else c.get("unit_id"),
                    "ref": ref, "origin": origin, "stated_value": str(o.get("value") or "") or None,
                    "printed": c.get("stored_text") if c.get("cell_id") else (str(o.get("value") or "") or None),
                })  # fmt: skip
                if dec is not None and name:
                    values[name] = dec
            formula = str(rc.get("formula") or "").strip()
            decimals = rc.get("decimals")
            decimals = int(decimals) if isinstance(decimals, int) and 0 <= decimals <= 10 else 2
            result: Decimal | None = None
            missing = [o["name"] or "?" for o in operands if o["value"] is None]
            if not operands:
                calc_error = "no operands given"
            elif missing:
                calc_error = f"operand(s) without a numeric source value: {', '.join(missing)}"
            else:
                try:
                    result = round_half_up(evaluate(formula, values), decimals)
                except CalcError as exc:
                    calc_error = str(exc)
            calc_out = {"formula": formula, "operands": operands, "result": None if result is None else plain(result),
                        "decimals": decimals, "rounding": "ROUND_HALF_UP", "error": calc_error}  # fmt: skip
            value = None if result is None else format_number(result, decimals)
            text = text.replace("{result}", value if value is not None else "[not computed]")
        elif raw.get("value_from") == "citation_page":
            page = next((c["page_no"] for c in citations if c.get("resolved") and c.get("page_no")), None)
            value, unit = (str(page) if page else None), "physical page"
        if "{page}" in text:
            page = next((c["page_no"] for c in citations if c.get("resolved") and c.get("page_no")), None)
            text = text.replace("{page}", str(page) if page else "[page not resolved]")
        claims.append({
            "claim_id": f"c{n}", "text": text, "kind": kind, "value": value, "unit": unit,
            "period": str(raw.get("period") or "").strip() or None, "scope": str(raw.get("scope") or "").strip() or None,
            "citations": citations, "calculation": calc_out,
            "value_from": raw.get("value_from") or "printed",
            "verification": {"status": "unverified", "checks": []},
        })  # fmt: skip
    return claims


# --------------------------------------------------------------------------- verification


def _backing_numbers(claim: dict[str, Any], question: str) -> set[Decimal]:
    pool: list[str | None] = [claim.get("value"), claim.get("unit"), claim.get("period"), claim.get("scope"), question]
    for c in claim["citations"]:
        pool += [c.get("quote"), c.get("row_label"), c.get("col_label"), c.get("table_title"), c.get("unit_scale"),
                 c.get("message_date"), c.get("message_sent_raw"), c.get("section")]  # fmt: skip
        if c.get("cell_id"):
            pool.append(c.get("stored_text"))
        if c.get("page_no"):
            pool.append(str(c["page_no"]))
    calc = claim.get("calculation") or {}
    for o in calc.get("operands") or []:
        pool += [o.get("value"), o.get("printed"), o.get("label")]
    pool += [calc.get("result"), calc.get("formula")]
    out: set[Decimal] = set()
    for p in pool:
        out.update(abs(n) for n in numbers_in(p))
    return out


def unbacked_numbers(text: str, backing: set[Decimal]) -> list[str]:
    """Numbers printed in `text` that none of the backing strings contain (sign-insensitive)."""
    return [format_number(n) for n in numbers_in(text) if abs(n) not in backing]


def verify_claim(claim: dict[str, Any], *, question: str, shown_chunks: set[str],
                 directives: Directives) -> dict[str, Any]:  # fmt: skip
    """Run every deterministic check on one enriched claim and set its verification status."""
    checks: list[dict[str, Any]] = []
    cits = claim["citations"]
    resolved = [c for c in cits if c.get("resolved")]
    kind = claim["kind"]
    value = claim.get("value")
    cells = [c for c in resolved if c.get("cell_id")]
    texts = [c for c in resolved if not c.get("cell_id")]

    # 1. citations exist and belong to this source
    if kind != "abstention" and not cits:
        checks.append(check("citations_present", False, "the claim cites nothing"))
    bad = [c for c in cits if not c.get("resolved")]
    if cits:
        checks.append(check("ids_exist", not bad, "; ".join(c.get("error", "unresolved") for c in bad)
                            or f"{len(resolved)} cited id(s) exist and belong to this source"))  # fmt: skip
    # 2. the cited chunk was in the evidence shown to the model
    outside = [c for c in resolved if c["source"] == "pdf" and c.get("chunk_id") not in shown_chunks]
    if resolved:
        checks.append(check("cited_chunk_in_evidence", not outside,
                            "; ".join(f"{c.get('cell_id') or c.get('unit_id')} is in chunk {c.get('chunk_id')}, which was not retrieved"
                                      for c in outside) or "every cited chunk was in the retrieved evidence"))  # fmt: skip
    # 3. quotes are verbatim
    for c in texts:
        q = squash(c.get("quote"))
        if not q:
            ok = kind in ("abstention", "calculated")
            checks.append(check("quote_verbatim", None if ok else False,
                                f"no quote given for {c['ref']}" + ("" if ok else "; a text citation needs the supporting words")))  # fmt: skip
        else:
            ok = q in squash(c.get("stored_text"))
            where = f"email message {c['message_seq']}" if c["source"] == "email" else f"unit {c['unit_id']}"
            checks.append(check("quote_verbatim", ok, f"quote {'occurs' if ok else 'does NOT occur'} verbatim in {where}"))
    # 4. value equals the source
    cell_hit: dict[str, Any] | None = None
    text_hit: dict[str, Any] | None = None
    if kind == "calculated":
        calc = claim.get("calculation") or {}
        ok = calc.get("result") is not None
        detail = (f"{calc.get('formula')} = {calc.get('result')} with " + ", ".join(
            f"{o['name']}={o['value']}" for o in calc.get("operands") or [])) if ok else str(calc.get("error"))
        checks.append(check("calculation_recomputed", ok, detail + (" (Decimal, ROUND_HALF_UP)" if ok else "")))
        for o in calc.get("operands") or []:
            if o.get("origin") == "text":
                src = next((c for c in texts if c.get("unit_id") == o.get("unit_id") or c.get("ref") == o.get("ref")), None)
                hay = (src or {}).get("stored_text") or ""
                dec = _decimal(o.get("value"))
                ok = dec is not None and any(abs(n) == abs(dec) for n in numbers_in(hay))
                checks.append(check("operand_in_source", ok, f"operand {o['name']}={o.get('stated_value')} "
                                    + ("is printed in" if ok else "is NOT printed in") + f" the cited text {o.get('ref')}"))  # fmt: skip
    elif claim.get("value_from") == "citation_page":
        checks.append(check("value_matches_source", value is not None,
                            f"physical page number {value} taken from the stored location of the cited unit" if value
                            else "no cited location to take the page number from"))  # fmt: skip
    elif value is not None and kind != "abstention":
        dec = parse_printed(value)
        cell_hit = next((c for c in cells if squash(c["stored_text"]) == squash(value)
                         or (dec is not None and _decimal(c.get("numeric_value")) == dec)), None)  # fmt: skip
        text_hit = None if cell_hit else next((c for c in texts if c.get("quote") and (
            squash(value) in squash(c["quote"]) or (dec is not None and any(n == dec for n in numbers_in(c["quote"]))))), None)
        if cell_hit:
            checks.append(check("value_matches_source", True,
                                f"value {value!r} equals cell {cell_hit['cell_id']} (stored text {cell_hit['stored_text']!r})"))
        elif text_hit:
            checks.append(check("value_matches_source", True, f"value {value!r} is printed in the quote from {text_hit['ref']}"))
        else:
            seen_cells = ", ".join(f"{c['ref']}={c['stored_text']!r}" for c in cells)
            checks.append(check("value_matches_source", False,
                                f"value {value!r} equals no cited cell ({seen_cells or 'none cited'}) and is not printed in any quote"))
    elif kind == "abstention" and value is not None and parse_printed(value) is not None:
        checks.append(check("abstention_has_no_value", False, "an abstention must not carry a figure"))

    numeric = value is not None and parse_printed(value) is not None and claim.get("value_from") != "citation_page"
    primary_cell = cell_hit if kind in ("reported", "email") else None
    # 5. unit
    if kind in ("reported", "email") and (numeric or (primary_cell is not None and claim.get("unit"))):
        said = canonical_unit(claim.get("unit")) or canonical_unit(value)
        if primary_cell is not None:
            local = [u for u in (canonical_unit(primary_cell["stored_text"]), canonical_unit(primary_cell.get("col_label")),
                                 canonical_unit(primary_cell.get("row_label"))) if u]  # fmt: skip
            table_unit = canonical_unit(primary_cell.get("unit_scale")) or canonical_unit(primary_cell.get("table_title"))
            expected = local or ([table_unit] if table_unit else [])
            if not expected:
                checks.append(check("unit_consistent", None, "the table states no unit scale; not checkable"))
            elif said in expected or (said == "£" and local and "£" in local):
                checks.append(check("unit_consistent", True, f"unit {claim.get('unit')!r} agrees with the printed scale {expected[0]}"))
            else:
                checks.append(check("unit_consistent", False, f"unit {claim.get('unit')!r} does not agree with the printed scale "
                                    f"{' / '.join(expected)} (table unit scale {primary_cell.get('unit_scale')!r})"))  # fmt: skip
        elif text_hit is not None:
            near = unit_near_value(text_hit.get("quote") or "", value)
            if near is None:
                checks.append(check("unit_consistent", None, "no unit is printed next to the value in the quote; not checkable"))
            else:
                checks.append(check("unit_consistent", said == near, f"unit {claim.get('unit')!r} vs {near!r} printed next to the value"))
    # 6. period and 7. scope against the cell's labels
    for c in ([primary_cell] if primary_cell else []) + [c for c in cells if kind == "calculated"]:
        label_years = period_years(c.get("col_label")) or period_years(c.get("row_label"))
        if kind != "calculated":
            if not label_years:
                checks.append(check("period_consistent", None, "the row/column labels name no period; not checkable"))
            else:
                said_years = period_years(claim.get("period"))
                ok = bool(said_years & label_years)
                checks.append(check("period_consistent", ok,
                                    f"period {claim.get('period')!r} vs column {c.get('col_label')!r}"
                                    + ("" if ok else " - they name different years" if said_years else " - the claim states no period")))  # fmt: skip
        label = " ".join(x for x in (c.get("col_label"), c.get("row_label"), c.get("table_title")) if x)
        verdict: tuple[bool | None, str] = (None, "no governing scope instruction applies to this cell's labels")
        for pref in directives.column_preferences:
            l_pref, l_avoid = any_term(pref["prefer_terms"], label), any_term(pref["avoid_terms"], label)
            s_pref, s_avoid = any_term(pref["prefer_terms"], claim.get("scope")), any_term(pref["avoid_terms"], claim.get("scope"))
            gov = f"email message {pref['message_seq']} says use {pref['prefer_terms']} not {pref['avoid_terms']}"
            if l_avoid and not l_pref:
                if kind != "calculated" and s_pref and not s_avoid:
                    verdict = (False, f"claim scope {claim.get('scope')!r} but the cited cell {c['ref']} is labelled {label!r}")
                elif any_term(pref["avoid_terms"], question):
                    verdict = (True, f"cell {c['ref']} is labelled {label!r}; the question itself asks for that scope ({gov})")
                else:
                    verdict = (False, f"cell {c['ref']} is labelled {label!r}, but {gov}")
                break
            if l_pref and not l_avoid:
                if kind != "calculated" and s_avoid and not s_pref:
                    verdict = (False, f"claim scope {claim.get('scope')!r} but the cited cell {c['ref']} is labelled {label!r}")
                    break
                verdict = (True, f"cell {c['ref']} label {label!r} matches the governing scope ({gov})")
        checks.append(check("scope_consistent", verdict[0], verdict[1]))
    # 8. extraction did not flag the cited reading as uncertain
    shaky = [c for c in resolved if c.get("uncertain")]
    if resolved:
        checks.append(check("source_reading_certain", not shaky,
                            "; ".join(f"{c.get('cell_id') or c.get('unit_id')} was flagged uncertain by extraction" for c in shaky)
                            or "no cited cell or unit is flagged uncertain by extraction", SOFT))  # fmt: skip
    claim["verification"] = {"status": claim_status(checks), "checks": checks}
    return claim


def claim_status(checks: list[dict[str, Any]]) -> str:
    if any(c["ok"] is False and c.get("severity", HARD) == HARD for c in checks):
        return "failed"
    if any(c["ok"] is False for c in checks):
        return "unverified"
    return "verified"


def check_numbers(claims: list[dict[str, Any]], question: str) -> None:
    """Every number in a claim's wording must be backed: by that claim's own value, operands, quotes,
    cited cells and labels - or by the value of ANOTHER claim of the same answer that has not failed
    (a sentence may compare its figure with one established by a sibling claim). Re-run whenever
    claim statuses change; the check is replaced, not accumulated."""
    for c in claims:
        c["verification"]["checks"] = [k for k in c["verification"]["checks"] if k["name"] != "numbers_backed"]
    alive = {c["claim_id"] for c in claims if claim_status(c["verification"]["checks"]) != "failed"}
    for c in claims:
        backing = _backing_numbers(c, question)
        # a period written as a year span ("2024-25") is the same label as the year it ends in, exactly as
        # in the period check: it is backed when that end-year is printed in the claim's sources
        wording = _FY.sub(
            lambda m, have=backing: " " if all(Decimal(y) in have for y in period_years(m.group(0))) else m.group(0),
            fold(c.get("text")))
        loose = [n for n in numbers_in(wording) if abs(n) not in backing]
        via: list[str] = []
        still: list[str] = []
        for n in loose:
            owner = next((o["claim_id"] for o in claims if o is not c and o["claim_id"] in alive and abs(n) in {
                abs(v) for v in numbers_in(o.get("value")) + numbers_in((o.get("calculation") or {}).get("result"))}), None)
            if owner:
                via.append(f"{format_number(n)} is the value of claim {owner}")
            else:
                still.append(format_number(n))
        if still:
            detail = "number(s) in the wording not backed by the claim's value, operands, quotes or cited cells: " + ", ".join(still)
        else:
            detail = "every number in the wording is backed by the claim's sources" + (f" ({'; '.join(via)})" if via else "")
        c["verification"]["checks"].append(check("numbers_backed", not still, detail))
        c["verification"]["status"] = claim_status(c["verification"]["checks"])


def verify_claims(claims: list[dict[str, Any]], *, question: str, shown_chunks: set[str],
                  directives: Directives) -> list[dict[str, Any]]:  # fmt: skip
    out = [verify_claim(c, question=question, shown_chunks=shown_chunks, directives=directives) for c in claims]
    check_numbers(out, question)
    return out


def failures_for_repair(claims: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"claim_id": c["claim_id"], "text": c["text"],
         "failed_checks": [f"{k['name']}: {k['detail']}" for k in c["verification"]["checks"]
                           if k["ok"] is False and k.get("severity", HARD) == HARD]}
        for c in claims if c["verification"]["status"] == "failed"
    ]  # fmt: skip
