"""Scoring of the pipeline's STORED output against the frozen reference (brief sections 6 and 7).

Everything here reads the pipeline database read-only and the reference directory; nothing is
written back to either. All four scorers return plain dicts that carry their denominators and the
matching rules that were applied, so a report can be audited without reading this code.

Metric definitions (section 7):
  accuracy  = correct required reference items / ALL required reference items
              (missing, incorrect, unread, uncertain and abstained items stay in the denominator)
  precision = correct predictions / all predictions
  recall    = correct required items / all expected items
  F1        = harmonic mean of precision and recall
A ratio whose denominator is zero is reported as null, never as 1.0.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any

from .normalize import (
    label_key,
    normalise_text,
    numeric_value_form,
    parse_number,
    tokenise,
)
from .reference import PageRef, iter_fields, vocabulary

# =========================================================================== metric arithmetic


def ratio(num: int, den: int) -> float | None:
    return None if den == 0 else num / den


def prf(correct: int, predicted: int, expected: int) -> dict[str, Any]:
    """precision/recall/F1 with explicit denominators."""
    p, r = ratio(correct, predicted), ratio(correct, expected)
    f1 = None if p is None or r is None else (0.0 if p + r == 0 else 2 * p * r / (p + r))
    return {"correct": correct, "predicted": predicted, "expected": expected,
            "missing": expected - correct, "extra": predicted - correct,
            "precision": p, "recall": r, "f1": f1}


def multiset_compare(reference: Iterable[str], extracted: Iterable[str]) -> tuple[dict[str, Any], Counter[str], Counter[str]]:
    """Multiset comparison: a token that the reference has n times is matched at most n times."""
    ref, ext = Counter(reference), Counter(extracted)
    correct = sum((ref & ext).values())
    return prf(correct, sum(ext.values()), sum(ref.values())), ref - ext, ext - ref


def add_prf(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    return prf(a["correct"] + b["correct"], a["predicted"] + b["predicted"], a["expected"] + b["expected"])


ZERO = prf(0, 0, 0)

# =========================================================================== database helpers


def _rows(conn: sqlite3.Connection, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
    conn.row_factory = sqlite3.Row
    return conn.execute(sql, args).fetchall()


def open_readonly(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=60)
    conn.row_factory = sqlite3.Row
    return conn


def pick_document(conn: sqlite3.Connection, document_id: str | None) -> dict[str, Any]:
    """The document to score: the one asked for, else the only PDF attachment in the database."""
    if document_id:
        rows = _rows(conn, "SELECT document_id, source_id, filename, sha256, status, page_count FROM documents WHERE document_id=?", (document_id,))
        if not rows:
            raise LookupError(f"document {document_id} is not in the database")
        return dict(rows[0])
    rows = _rows(conn, "SELECT document_id, source_id, filename, sha256, status, page_count FROM documents "
                       "WHERE lower(coalesce(content_type,'')) LIKE '%pdf%' OR lower(coalesce(filename,'')) LIKE '%.pdf'")
    if len(rows) != 1:
        raise LookupError(f"expected exactly one PDF document, found {len(rows)}; pass --document-id")
    return dict(rows[0])


# =========================================================================== 1. extraction


@dataclass
class PageExtraction:
    words: list[str] = field(default_factory=list)
    numbers: list[str] = field(default_factory=list)
    verified_words: list[str] = field(default_factory=list)   # from units/cells NOT flagged uncertain
    verified_numbers: list[str] = field(default_factory=list)
    units: int = 0
    uncertain_units: int = 0


def extracted_page_tokens(conn: sqlite3.Connection, document_id: str, vocab: frozenset[str]) -> dict[int, PageExtraction]:
    """Tokens the pipeline stored for each physical page.

    Rule: every `units` row of the document contributes its `text`, except a unit of kind 'table'
    that has `table_cells`: then the cell texts are used instead (the markdown rendering would add
    pipe/dash syntax and could repeat spanning cells). Units of kind 'email_message' have no page
    and are not part of the document comparison."""
    out: dict[int, PageExtraction] = {}
    cells_by_table: dict[str, list[sqlite3.Row]] = {}
    for c in _rows(conn, "SELECT c.table_id, c.text, c.uncertain FROM table_cells c JOIN tables t ON t.table_id=c.table_id "
                         "WHERE t.document_id=? ORDER BY c.table_id, c.row_idx, c.col_idx", (document_id,)):
        cells_by_table.setdefault(c["table_id"], []).append(c)
    for u in _rows(conn, "SELECT unit_id, page_no, kind, text, table_id, uncertain FROM units "
                         "WHERE document_id=? AND page_no IS NOT NULL ORDER BY page_no, seq", (document_id,)):
        pe = out.setdefault(u["page_no"], PageExtraction())
        pe.units += 1
        pe.uncertain_units += 1 if u["uncertain"] else 0
        pieces: list[tuple[str, bool]] = []
        if u["kind"] == "table" and u["table_id"] and cells_by_table.get(u["table_id"]):
            pieces = [(c["text"] or "", bool(c["uncertain"]) or bool(u["uncertain"])) for c in cells_by_table[u["table_id"]]]
        else:
            pieces = [(u["text"] or "", bool(u["uncertain"]))]
        for text, uncertain in pieces:
            tk = tokenise(text, vocab)
            pe.words.extend(tk.words)
            pe.numbers.extend(tk.numbers)
            if not uncertain:
                pe.verified_words.extend(tk.words)
                pe.verified_numbers.extend(tk.numbers)
    return out


EXTRACTION_RULES = [
    "Reference tokens: reference/page_tokens.jsonl (publisher native text, median of three readings).",
    "Extracted tokens: units.text per physical page; for kind='table' units with table_cells, the cell texts instead.",
    "Both sides use docintel.evaluation.normalize.tokenise (NFKC, quote/dash folding, casefold, numeric rules).",
    "Per page multiset comparison: correct = sum of min(ref count, extracted count) per token.",
    "missing = reference tokens not extracted; extra = extracted tokens not in the reference.",
    "numbers_strict keeps thousands commas ('1,234' != '1234'); numbers_value removes them.",
    "verified_only repeats the comparison ignoring units/cells flagged uncertain=1 (an unverified item cannot count as correct).",
    "A page with no pages row, or status not in (extracted, blank), contributes all its reference tokens as missing.",
    ("Pages whose reference is flagged incomplete (text inside photographs / outlined logo artwork) are scored but "
    "reported in the separate bucket 'reference_incomplete': 'extra' tokens there may be genuine image text."),
]


def score_extraction(conn: sqlite3.Connection, reference: dict[int, PageRef], document_id: str | None = None,
                     *, worst: int = 15) -> dict[str, Any]:
    doc = pick_document(conn, document_id)
    vocab = vocabulary(reference)
    extracted = extracted_page_tokens(conn, doc["document_id"], vocab)
    page_rows = {r["page_no"]: r for r in _rows(
        conn, "SELECT page_no, status, failure_reason, unit_count, content_rotation, printed_label FROM pages WHERE document_id=?",
        (doc["document_id"],))}
    kinds = ("words", "numbers_strict", "numbers_value")
    buckets: dict[str, dict[str, dict]] = {b: {k: dict(ZERO) for k in kinds} | {"verified_words": dict(ZERO), "verified_numbers_strict": dict(ZERO)}
                                           for b in ("complete", "reference_incomplete", "no_reference")}
    bucket_pages: dict[str, list[int]] = {b: [] for b in buckets}
    per_page: list[dict[str, Any]] = []
    status_counts: Counter[str] = Counter()
    label_checked = label_ok = 0
    rotation_checked = rotation_ok = 0
    for page_no in sorted(reference):
        ref = reference[page_no]
        row = page_rows.get(page_no)
        status = row["status"] if row else "no_page_row"
        status_counts[status] += 1
        usable = row is not None and status in ("extracted", "blank")
        pe = extracted.get(page_no, PageExtraction()) if usable else PageExtraction()
        w, w_missing, w_extra = multiset_compare(ref.words, pe.words)
        n, n_missing, n_extra = multiset_compare(ref.numbers, pe.numbers)
        nv, _, _ = multiset_compare(map(numeric_value_form, ref.numbers), map(numeric_value_form, pe.numbers))
        vw, _, _ = multiset_compare(ref.words, pe.verified_words)
        vn, _, _ = multiset_compare(ref.numbers, pe.verified_numbers)
        bucket = ref.bucket
        bucket_pages[bucket].append(page_no)
        for key, val in (("words", w), ("numbers_strict", n), ("numbers_value", nv), ("verified_words", vw), ("verified_numbers_strict", vn)):
            buckets[bucket][key] = add_prf(buckets[bucket][key], val)
        if row is not None and ref.printed_label is not None:
            label_checked += 1
            label_ok += 1 if (row["printed_label"] or "").strip() == ref.printed_label else 0
        if row is not None and ref.text_rotation:
            rotation_checked += 1
            rotation_ok += 1 if (row["content_rotation"] or 0) % 360 != 0 else 0
        per_page.append({
            "page": page_no, "printed_label": ref.printed_label, "bucket": bucket, "flags": list(ref.flags),
            "page_status": status, "failure_reason": row["failure_reason"] if row else "no pages row for this physical page",
            "units": pe.units, "uncertain_units": pe.uncertain_units, "reference_text_rotation": ref.text_rotation,
            "words": w, "numbers_strict": n, "numbers_value": nv, "verified_words": vw, "verified_numbers_strict": vn,
            "missing_words_sample": [t for t, _ in w_missing.most_common(12)],
            "extra_words_sample": [t for t, _ in w_extra.most_common(12)],
            "missing_numbers": sorted(n_missing.elements())[:40],
            "extra_numbers": sorted(n_extra.elements())[:40],
        })
    overall = {k: dict(ZERO) for k in ("words", "numbers_strict", "numbers_value", "verified_words", "verified_numbers_strict")}
    for b in buckets.values():
        for k, acc in list(overall.items()):
            overall[k] = add_prf(acc, b[k])

    def badness(p: dict) -> int:
        return p["words"]["missing"] + p["words"]["extra"] + p["numbers_strict"]["missing"] + p["numbers_strict"]["extra"]

    offenders = sorted((p for p in per_page if badness(p)), key=badness, reverse=True)[:worst]
    db_pages = set(page_rows)
    ref_pages = set(reference)
    accounting = {
        "reference_pages": len(ref_pages),
        "db_page_rows": len(db_pages),
        "documents_page_count": doc["page_count"],
        "pages_present": len(ref_pages & db_pages),
        "pages_missing_from_db": sorted(ref_pages - db_pages),
        "pages_in_db_not_in_reference": sorted(db_pages - ref_pages),
        "status_counts": dict(status_counts),
        "pages_extracted_or_blank": sum(v for k, v in status_counts.items() if k in ("extracted", "blank")),
        "printed_label": {"checked": label_checked, "correct": label_ok},
        "rotated_pages_detected": {"reference_rotated_pages": rotation_checked, "pipeline_nonzero_content_rotation": rotation_ok},
    }
    perfect_pages = sum(1 for p in per_page if p["bucket"] == "complete" and badness(p) == 0 and p["page_status"] in ("extracted", "blank"))
    complete = buckets["complete"]
    gate = (accounting["pages_present"] == len(ref_pages) and not accounting["pages_in_db_not_in_reference"]
            and accounting["pages_extracted_or_blank"] == len(ref_pages)
            and all(complete[k]["missing"] == 0 and complete[k]["extra"] == 0 for k in ("words", "numbers_strict"))
            and all(buckets[b][k]["missing"] == 0 for b in ("reference_incomplete",) for k in ("words", "numbers_strict")))
    return {
        "report": "extraction",
        "document": dict(doc),
        "matching_rules": EXTRACTION_RULES,
        "page_accounting": accounting,
        "overall_all_pages": overall,
        "buckets": {b: {"pages": len(bucket_pages[b]), "page_list": bucket_pages[b], **buckets[b]} for b in buckets},
        "bucket_reasons": {
            "complete": "native text layer is a complete reference for the page",
            "reference_incomplete": "page has text inside raster photographs or outlined artwork that the native text layer "
                                    "does not contain; 'extra' tokens on these pages cannot be judged, 'missing' tokens can",
            "no_reference": "published edition does not match the supplied page; not scored as correct or incorrect",
        },
        "pages_fully_correct_in_complete_bucket": {"count": perfect_pages, "of": len(bucket_pages["complete"])},
        "worst_pages": [{"page": p["page"], "bucket": p["bucket"], "page_status": p["page_status"],
                         "word_missing": p["words"]["missing"], "word_extra": p["words"]["extra"],
                         "number_missing": p["numbers_strict"]["missing"], "number_extra": p["numbers_strict"]["extra"],
                         "missing_words_sample": p["missing_words_sample"][:6], "missing_numbers": p["missing_numbers"][:6],
                         "extra_numbers": p["extra_numbers"][:6]} for p in offenders],
        "gate_100_percent": gate,
        "pages": per_page,
    }


# =========================================================================== 2. table reference fields

FIELD_RULES = [
    "Population: every reference field in questions.json / extra_questions.json whose source has a 'table_cell' lookup.",
    "Candidate cells: table_cells of tables on the field's physical page (tables.page_no == source.page), data cells only.",
    ("Row rule: label_key(cell row label) == label_key(reference row label); a trailing 1-3 digit footnote marker on the "
    "pipeline's label is ignored. Row label = table_cells.row_label, else the texts of the is_row_header cells of that row."),
    ("Column rule: every 'col_include' fragment must occur in label_key(column label) and no 'col_exclude' fragment may; "
    "column label = table_cells.col_label, else the texts of the is_col_header cells of that column joined top-down."),
    ("Value rule: parse_number(cell.text) must equal the reference value_normalised exactly (brackets = negative, thousands "
    "commas ignored); table_cells.numeric_value, when present, must agree as well."),
    ("Outcome per field: correct | incorrect (wrong value, or several candidate cells with different values) | "
    "uncertain (cell flagged uncertain=1: never counted correct) | missing (no candidate cell)."),
    "accuracy = correct / all required fields; a prediction is any field for which a cell was returned.",
]

_TRAILING_FOOTNOTE = re.compile(r"(?<=[a-z)]) \d{1,3}$")


def _row_key(text: str | None) -> str:
    return _TRAILING_FOOTNOTE.sub("", label_key(text))


def _table_grid_labels(cells: list[sqlite3.Row]) -> tuple[dict[int, str], dict[int, str]]:
    rows: dict[int, list[str]] = {}
    cols: dict[int, list[tuple[int, str]]] = {}
    for c in cells:
        if c["is_row_header"] and not c["is_col_header"]:
            rows.setdefault(c["row_idx"], []).append(c["text"] or "")
        if c["is_col_header"]:
            for k in range(c["col_span"] or 1):
                cols.setdefault(c["col_idx"] + k, []).append((c["row_idx"], c["text"] or ""))
    return ({r: " ".join(t) for r, t in rows.items()},
            {c: " | ".join(t for _, t in sorted(v)) for c, v in cols.items()})


def find_reference_cell(conn: sqlite3.Connection, document_id: str, page: int, spec: dict) -> list[dict[str, Any]]:
    cells = _rows(conn, "SELECT c.*, t.page_no, t.unit_id AS table_unit_id, t.unit_scale, t.title FROM table_cells c "
                        "JOIN tables t ON t.table_id=c.table_id WHERE t.document_id=? AND t.page_no=? "
                        "ORDER BY c.table_id, c.row_idx, c.col_idx", (document_id, page))
    by_table: dict[str, list[sqlite3.Row]] = {}
    for c in cells:
        by_table.setdefault(c["table_id"], []).append(c)
    want_row = _row_key(spec["row_label"])
    include = [label_key(x) for x in spec.get("col_include", [])]
    exclude = [label_key(x) for x in spec.get("col_exclude", [])]
    found: list[dict[str, Any]] = []
    for table_id, tcells in by_table.items():
        row_fallback, col_fallback = _table_grid_labels(tcells)
        for c in tcells:
            if c["is_col_header"] or c["is_row_header"]:
                continue
            row_label = c["row_label"] if c["row_label"] else row_fallback.get(c["row_idx"], "")
            if _row_key(row_label) != want_row:
                continue
            col_label = c["col_label"] if c["col_label"] else col_fallback.get(c["col_idx"], "")
            ck = label_key(col_label)
            if not all(i in ck for i in include) or any(e in ck for e in exclude):
                continue
            found.append({"cell_id": c["cell_id"], "table_id": table_id, "table_unit_id": c["table_unit_id"],
                          "text": c["text"], "numeric_value": c["numeric_value"], "row_label": row_label,
                          "col_label": col_label, "uncertain": bool(c["uncertain"]), "unit_scale": c["unit_scale"]})
    return found


def _same_number(a: str | None, b: str | None) -> bool:
    if a is None or b is None:
        return False
    try:
        return Decimal(a) == Decimal(b)
    except InvalidOperation:
        return False


def grade_cell_field(fld: dict, candidates: list[dict[str, Any]]) -> dict[str, Any]:
    expected = fld["value_normalised"]
    base = {"field": fld["id"], "expected_printed": fld.get("value_printed"), "expected": expected,
            "page": fld["source"]["page"], "row_label": fld["source"]["table_cell"]["row_label"],
            "column": fld["source"].get("column_header"), "candidates": candidates}
    if not candidates:
        return base | {"outcome": "missing", "reason": "no table cell matched the page + row + column rule"}
    values = {parse_number(c["text"]) for c in candidates}
    if len(values) > 1:
        return base | {"outcome": "incorrect", "reason": f"{len(candidates)} candidate cells with different values {sorted(map(str, values))}"}
    cell = candidates[0]
    got = parse_number(cell["text"])
    if not _same_number(got, expected):
        return base | {"outcome": "incorrect", "got": cell["text"], "reason": f"cell text {cell['text']!r} parses to {got}, expected {expected}"}
    if cell["numeric_value"] is not None and not _same_number(str(cell["numeric_value"]), expected):
        return base | {"outcome": "incorrect", "got": cell["text"],
                       "reason": f"cell text is right but stored numeric_value {cell['numeric_value']!r} != {expected}"}
    if any(c["uncertain"] for c in candidates):
        return base | {"outcome": "uncertain", "got": cell["text"], "reason": "matching cell is flagged uncertain=1"}
    return base | {"outcome": "correct", "got": cell["text"]}


def score_fields(conn: sqlite3.Connection, questions: list[dict], document_id: str | None = None) -> dict[str, Any]:
    doc = pick_document(conn, document_id)
    results = []
    seen: set[tuple] = set()
    for q, fld in iter_fields(questions):
        spec = fld.get("source", {}).get("table_cell")
        if not spec:
            continue
        key = (fld["source"]["page"], spec["row_label"], tuple(spec.get("col_include", [])), tuple(spec.get("col_exclude", [])))
        res = grade_cell_field(fld, find_reference_cell(conn, doc["document_id"], fld["source"]["page"], spec))
        res["question"] = q["id"]
        res["group"] = q["group"]
        res["duplicate_of_cell"] = key in seen  # the same cell is required by more than one question
        seen.add(key)
        results.append(res)
    counts = Counter(r["outcome"] for r in results)
    total = len(results)
    predicted = total - counts["missing"]
    unique = [r for r in results if not r["duplicate_of_cell"]]
    ucounts = Counter(r["outcome"] for r in unique)
    return {
        "report": "fields",
        "document": dict(doc),
        "matching_rules": FIELD_RULES,
        "required_fields": total,
        "outcomes": {k: counts.get(k, 0) for k in ("correct", "incorrect", "uncertain", "missing")},
        "exact_field_accuracy": ratio(counts["correct"], total),
        "metrics": prf(counts["correct"], predicted, total),
        "distinct_cells": {"required": len(unique), "correct": ucounts["correct"],
                           "exact_field_accuracy": ratio(ucounts["correct"], len(unique))},
        "by_group": {g: {"required": sum(1 for r in results if r["group"] == g),
                         "correct": sum(1 for r in results if r["group"] == g and r["outcome"] == "correct")}
                     for g in sorted({r["group"] for r in results})},
        "gate_100_percent": total > 0 and counts["correct"] == total,
        "errors": [r for r in results if r["outcome"] != "correct"],
        "fields": results,
    }


# =========================================================================== 3. answers


@dataclass
class Claim:
    """Normalised view of one claim of a stored answer (see `claims_from_answer`)."""
    text: str = ""
    value: str | None = None
    unit: str | None = None
    period: str | None = None
    scope: str | None = None
    kind: str | None = None           # reported | calculated
    pages: list[int] = field(default_factory=list)
    source_types: list[str] = field(default_factory=list)   # pdf | email
    citation_text: str = ""
    supported: bool | None = None     # the pipeline's own verification verdict, if it stored one
    raw: Any = None


def _first(d: dict, *names: str) -> Any:
    for n in names:
        if n in d and d[n] not in (None, ""):
            return d[n]
    return None


def _as_int(v: Any) -> int | None:
    try:
        return int(str(v).strip().lstrip("pP"))
    except (TypeError, ValueError):
        return None


def claims_from_answer(row: dict[str, Any]) -> list[Claim]:
    """ADAPTER between the pipeline's `answers.claims_json` / `verification_json` and the grader.

    This is the only function to change when the answer module settles its JSON shape. It accepts
    a list of claim objects (or {"claims": [...]}) and reads, per claim, the first present of:
      text     : text | statement | claim | sentence
      value    : value | value_text | value_printed | amount | answer
      unit     : unit | units | unit_scale | scale
      period   : period | year | date | as_at
      scope    : scope | entity | basis
      kind     : kind | type | value_kind            (reported | calculated)
      citations: citations | sources | evidence | citation (list or single object), each with
                 page | page_no | physical_page | pdf_page, optional source_type/type (pdf|email),
                 and any of message_date | date | sender | message_pk | region | row | column | label | quote
      top-level page / page_no are also honoured.
    verification_json may be a list aligned with the claims or a dict keyed by claim id/index with
    a boolean `supported` / `verified` / `ok` or a `status` string."""
    raw = row.get("claims_json")
    data = json.loads(raw) if isinstance(raw, str) and raw.strip() else (raw or [])
    if isinstance(data, dict):
        data = data.get("claims", [])
    ver_raw = row.get("verification_json")
    ver = json.loads(ver_raw) if isinstance(ver_raw, str) and ver_raw.strip() else (ver_raw or None)
    if isinstance(ver, dict) and "claims" in ver:
        ver = ver["claims"]
    claims: list[Claim] = []
    for i, c in enumerate(data if isinstance(data, list) else []):
        if not isinstance(c, dict):
            claims.append(Claim(text=str(c), raw=c))
            continue
        cits = _first(c, "citations", "sources", "evidence", "citation") or []
        if isinstance(cits, dict | str):
            cits = [cits]
        pages: list[int] = []
        types: list[str] = []
        cit_text: list[str] = []
        top_page = _as_int(_first(c, "page", "page_no", "physical_page"))
        if top_page is not None:
            pages.append(top_page)
        for cit in cits:
            if isinstance(cit, str):
                cit_text.append(cit)
                continue
            if not isinstance(cit, dict):
                continue
            p = _as_int(_first(cit, "page", "page_no", "physical_page", "pdf_page"))
            if p is not None:
                pages.append(p)
            st = _first(cit, "source_type", "type", "source")
            if isinstance(st, str):
                types.append(st.lower())
            cit_text.extend(str(v) for v in cit.values() if isinstance(v, str | int | float))
        verdict: bool | None = None
        v = None
        if isinstance(ver, list) and i < len(ver):
            v = ver[i]
        elif isinstance(ver, dict):
            v = ver.get(str(_first(c, "id", "claim_id") or i)) or ver.get(i)
        if isinstance(v, dict):
            flag = _first(v, "supported", "verified", "ok")
            if isinstance(flag, bool):
                verdict = flag
            elif isinstance(v.get("status"), str):
                verdict = v["status"].lower() in ("supported", "verified", "ok", "pass", "passed")
        elif isinstance(v, bool):
            verdict = v
        # docintel.answer stores the verdict on the claim itself: verification.status is
        # verified | unverified | failed. Only 'verified' counts as supported; an 'unverified'
        # claim (e.g. extraction flagged the cited reading as uncertain) is not accepted.
        own = c.get("verification")
        if verdict is None and isinstance(own, dict) and isinstance(own.get("status"), str):
            verdict = own["status"].lower() == "verified"
        value = _first(c, "value", "value_text", "value_printed", "amount", "answer")
        claims.append(Claim(
            text=str(_first(c, "text", "statement", "claim", "sentence") or ""),
            value=None if value is None else str(value),
            unit=_first(c, "unit", "units", "unit_scale", "scale"),
            period=_first(c, "period", "year", "date", "as_at"),
            scope=_first(c, "scope", "entity", "basis"),
            kind=(str(_first(c, "kind", "type", "value_kind") or "").lower() or None),
            pages=pages, source_types=types, citation_text=" ".join(cit_text), supported=verdict, raw=c,
        ))
    return claims


_UNIT_FORMS = {
    "£m": ["£m", "£ m", "£million", "£ million", "million pounds", "gbp m", "gbpm", "m"],
    "£bn": ["£bn", "£ bn", "billion", "bn"],
    "£000": ["£000", "£'000", "£ 000", "thousand", "£000's", "£k", "000s"],
    "%": ["%", "per cent", "percent", "percentage"],
    "£": ["£", "gbp", "pounds"],
}


def _unit_ok(expected: str | None, *haystacks: str | None) -> bool:
    if not expected or expected.lower().startswith(("fte", "physical")):
        return True
    forms = _UNIT_FORMS.get(expected.lower(), [expected.lower()])
    hay = " ".join(normalise_text(h) for h in haystacks if h)
    return any(normalise_text(f) in hay for f in forms)


def _period_ok(expected: str | None, *haystacks: str | None) -> bool:
    if not expected:
        return True
    hay = " " + " ".join(normalise_text(h).replace("/", "-") for h in haystacks if h) + " "
    exp = normalise_text(expected)
    core = re.sub(r"\(.*?\)", "", exp).strip()
    alts = {core, core.replace("-", "/").replace("/", "-")}
    m = re.fullmatch(r"(\d{4})-(\d{2})", core)
    if m:
        alts |= {f"{m.group(1)}-20{m.group(2)}", f"fy{m.group(1)}-{m.group(2)}", f"{m.group(1)} to 20{m.group(2)}"}
    ok = any(a and a in hay for a in alts)
    if ok and "restated" in exp:
        ok = "restated" in hay or "restat" in hay
    return ok


def _scope_ok(expected: str | None, *haystacks: str | None) -> bool:
    if not expected:
        return True
    hay = " ".join(normalise_text(h) for h in haystacks if h)
    exp = normalise_text(expected)
    if "core" in exp and "group" not in exp.replace("departmental group", ""):
        return "core" in hay
    if exp.startswith("departmental group") or exp == "group":
        return "group" in hay
    return True  # descriptive scopes (e.g. "UK economy") are not machine-checked


def _number_matches(fld: dict, value_text: str | None, context: str = "") -> bool:
    got = parse_number(value_text) if value_text is not None else None
    if got is None and value_text:
        # allow "36,533 £m" / "£36,533m" style values: take the single numeric token
        toks = tokenise(value_text).numbers
        got = parse_number(toks[0]) if len(toks) == 1 else None
    if got is None:
        return False
    accept = {fld["value_normalised"], *fld.get("accept_rounded", [])}
    ctx = normalise_text(context)
    for exp in accept:
        if _same_number(got, exp):
            return True
        if _same_number(got, str(-Decimal(exp))):
            if fld.get("accept_abs"):
                return True
            if any(p in ctx for p in fld.get("accept_abs_with_phrases", [])):
                return True
    return False


def _contains_groups(groups: list[list[str]], haystack: str) -> bool:
    hay = normalise_text(haystack)
    return all(any(normalise_text(alt) in hay for alt in group) for group in groups)


_NEGATIONS = ("not ", "n't ", "cannot ", "no ", "never ", "unable ", "without ", "nor ", "whether ", "if ", "claim that ")


def asserts_forbidden(phrases: list[str], text: str) -> list[str]:
    """Forbidden assertions present WITHOUT a negation in the 60 characters before them."""
    hay = normalise_text(text)
    hits = []
    for ph in phrases:
        p = normalise_text(ph)
        for m in re.finditer(re.escape(p), hay):
            window = hay[max(0, m.start() - 60):m.start()]
            if not any(n in window for n in _NEGATIONS):
                hits.append(ph)
                break
    return hits


def _citation_ok(fld: dict, claim: Claim) -> bool:
    src = fld.get("source", {})
    if src.get("type") == "pdf":
        return src["page"] in claim.pages
    if src.get("type") == "email":
        blob = normalise_text(" ".join([claim.citation_text, " ".join(claim.source_types), claim.text]))
        return ("email" in blob or "message" in blob or "eml" in blob or "dec" in blob
                or any(t in ("email", "email_message", "message") for t in claim.source_types))
    return True


def grade_field_structured(fld: dict, claims: list[Claim], answer: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"field": fld["id"], "match": fld["match"], "expected": fld.get("value_printed") or fld.get("value_normalised")}
    answer_text = answer.get("answer_text") or ""
    if fld["match"] == "abstain":
        return out | grade_abstention(fld, claims, answer)
    matched: list[tuple[int, Claim]] = []
    for i, c in enumerate(claims):
        blob = " ".join(x for x in (c.value, c.text) if x)
        if fld["match"] in ("number", "page"):
            if fld["match"] == "page":
                hit = fld["source"]["page"] in c.pages or _number_matches(fld, c.value, blob)
            else:
                hit = _number_matches(fld, c.value, blob)
        elif fld["match"] == "email":
            hit = normalise_text(fld["value_printed"]) in normalise_text(blob)
        else:
            hit = _contains_groups(fld["must_contain"], blob)
        if hit:
            matched.append((i, c))
    if not matched:
        return out | {"outcome": "missing", "checks": {"value": False}, "reason": "no claim carries the expected value"}
    best: dict[str, Any] | None = None
    for i, c in matched:
        ctx = " ".join(x for x in (c.text, c.value, c.unit, c.period, c.scope) if x)
        checks = {"value": True, "citation": _citation_ok(fld, c)}
        if fld["match"] == "number":
            checks["unit"] = _unit_ok(fld.get("unit"), c.unit, c.value, c.text)
            checks["period"] = _period_ok(fld.get("period"), c.period, c.text)
            checks["scope"] = _scope_ok(fld.get("scope"), c.scope, c.text)
            if c.kind in ("reported", "calculated"):
                checks["kind"] = c.kind == fld["kind"]
        if c.supported is False:
            checks["pipeline_verification"] = False
        cand = {"claim_index": i, "checks": checks, "ok": all(checks.values()), "ctx": ctx}
        if best is None or (cand["ok"] and not best["ok"]) or (sum(checks.values()) > sum(best["checks"].values()) and not best["ok"]):
            best = cand
    assert best is not None
    failed = [k for k, v in best["checks"].items() if not v]
    return out | {"outcome": "correct" if best["ok"] else "incorrect", "claim_index": best["claim_index"],
                  "matched_claims": [i for i, _ in matched], "checks": best["checks"],
                  "reason": None if best["ok"] else "failed checks: " + ", ".join(failed),
                  "answer_text_len": len(answer_text)}


def grade_abstention(fld: dict, claims: list[Claim], answer: dict[str, Any]) -> dict[str, Any]:
    text = " ".join([answer.get("answer_text") or ""] + [c.text for c in claims])
    status = (answer.get("status") or "").lower()
    if fld.get("expected_conclusion") == "unsupported":
        numeric_claims = [c for c in claims if c.value and parse_number(c.value) is not None]
        ok = status == "abstained" and not numeric_claims
        return {"outcome": "correct" if ok else "incorrect", "checks": {"status_abstained": status == "abstained", "no_value_claims": not numeric_claims},
                "reason": None if ok else f"expected status 'abstained' with no value claims; got status {status!r}, {len(numeric_claims)} numeric claim(s)"}
    forbidden = asserts_forbidden(fld.get("must_not_assert", []), text)
    says = _contains_groups(fld.get("must_contain", []), text) if fld.get("must_contain") else True
    ok = says and not forbidden
    return {"outcome": "correct" if ok else "incorrect", "checks": {"states_cannot_conclude": says, "no_forbidden_assertion": not forbidden},
            "reason": None if ok else ("asserts: " + ", ".join(forbidden) if forbidden else "does not state that the conclusion is unsupported")}


def grade_field_text(fld: dict, answer_text: str) -> dict[str, Any]:
    """Weaker mode: locate the expected value in the plain answer text. Unit and physical page are
    looked for anywhere in the text; period and scope association cannot be established."""
    out: dict[str, Any] = {"field": fld["id"], "match": fld["match"], "expected": fld.get("value_printed") or fld.get("value_normalised")}
    norm = normalise_text(answer_text)
    if fld["match"] == "abstain":
        return out | grade_abstention(fld, [], {"answer_text": answer_text, "status": "abstained" if fld.get("expected_conclusion") == "unsupported" and _looks_abstained(norm) else ""})
    if fld["match"] in ("number", "page"):
        accept = {fld["value_normalised"], *fld.get("accept_rounded", [])}
        nums = [parse_number(t) for t in tokenise(answer_text).numbers]
        found = False
        for exp in accept:
            for n in nums:
                if _same_number(n, exp) or _same_number(n, str(-Decimal(exp))) and (fld.get("accept_abs")
                                                               or any(p in norm for p in fld.get("accept_abs_with_phrases", []))):
                    found = True
        checks = {"value": found}
        if fld["match"] == "number":
            checks["unit"] = _unit_ok(fld.get("unit"), answer_text)
    elif fld["match"] == "email":
        checks = {"value": normalise_text(fld["value_printed"]) in norm}
    else:
        checks = {"value": _contains_groups(fld["must_contain"], answer_text)}
    src = fld.get("source", {})
    if src.get("type") == "pdf":
        p = src["page"]
        checks["page_mentioned"] = bool(re.search(rf"(?:\bp\.?\s*|\bpage\s+|\bpdf page\s+|\bphysical page\s+){p}\b", norm))
    ok = all(checks.values())
    return out | {"outcome": "correct" if ok else ("missing" if not checks["value"] else "incorrect"), "checks": checks,
                  "reason": None if ok else "failed checks: " + ", ".join(k for k, v in checks.items() if not v)}


def _looks_abstained(norm_text: str) -> bool:
    return any(p in norm_text for p in ("not supported", "cannot be answered", "not available", "no information", "not stated",
                                        "unsupported", "cannot answer", "not provided", "does not contain", "not found"))


ANSWER_RULES = [
    ("Answers are matched to reference questions by label (Q1..Q9) or, failing that, by normalised question text "
    "(token Jaccard >= 0.8); the most recent answer per question is graded."),
    ("Structured mode (claims_json present): a required field is correct only if one claim carries the expected value "
    "AND that claim has the right unit, period and scope and cites the right physical page (PDF fields) or the email "
    "message (email fields); reported/calculated must agree when the claim states a kind."),
    ("Reported numbers: zero tolerance after normalisation. Calculated numbers: must equal the reference value or one of "
    "its listed rounded forms. A magnitude without sign is accepted only where the reference field allows it."),
    "Text fields: every 'must_contain' group needs one of its alternatives in the claim (case/quote/dash-insensitive).",
    ("Abstentions: unanswerable questions need status 'abstained' and no value claim; 'cannot conclude' fields need the "
    "statement and no un-negated forbidden assertion."),
    ("Extra claims: a numeric claim that matches no required field is 'supported_extra' when its number is a reference "
    "token of a page it cites (or occurs in the stored email body for email citations), otherwise 'unsupported' and "
    "counted as a false positive. A claim the pipeline itself marked unsupported is always a false positive. "
    "Non-numeric extra claims are listed but not auto-graded."),
    ("Text-match mode (no claims): the expected value is located in answer_text; weaker because the association of unit, "
    "period, scope and page with that value cannot be established. Reported separately, never merged."),
    "precision = correct fields / (fields answered + false-positive claims); recall = accuracy = correct / required.",
]


def _question_key(text: str) -> frozenset[str]:
    return frozenset(tokenise(text).words)


def match_answers_to_questions(answers: list[dict[str, Any]], questions: list[dict]) -> dict[str, dict[str, Any] | None]:
    out: dict[str, dict[str, Any] | None] = {}
    for q in questions:
        best = None
        qkey = _question_key(q["text"])
        for a in answers:
            label = (a.get("label") or "").strip().upper().rstrip(".")
            text = a.get("question_text") or ""
            score = 0.0
            if label and label == q["id"].upper():
                score = 2.0
            else:
                akey = _question_key(re.sub(r"^\s*Q\d+[.:)]\s*", "", text))
                if qkey and akey:
                    score = len(qkey & akey) / len(qkey | akey)
            if score >= 0.8 and (best is None or (score, a.get("created_at") or "") > (best[0], best[1].get("created_at") or "")):
                best = (score, a)
        out[q["id"]] = best[1] if best else None
    return out


def score_answers(conn: sqlite3.Connection, questions: list[dict], reference: dict[int, PageRef] | None = None,
                  *, include_unasked_extra: bool = False) -> dict[str, Any]:
    answers = [dict(r) for r in _rows(conn, "SELECT a.*, q.label FROM answers a LEFT JOIN questions q ON q.question_id=a.question_id ORDER BY a.created_at")]
    email_body = " ".join(r["body_text"] or "" for r in _rows(conn, "SELECT body_text FROM emails"))
    email_numbers = set(map(numeric_value_form, tokenise(email_body).numbers))
    mapping = match_answers_to_questions(answers, questions)
    per_q: list[dict[str, Any]] = []
    totals = {m: Counter() for m in ("structured", "text")}
    false_pos = 0
    for q in questions:
        ans = mapping[q["id"]]
        if ans is None and q["group"] == "extra" and not include_unasked_extra:
            per_q.append({"question": q["id"], "group": q["group"], "answered": False, "graded": False,
                          "note": "extra question was not asked of the pipeline; not in the denominator"})
            continue
        required = [f for f in q["fields"] if f.get("required", True)]
        if ans is None:
            for counter in totals.values():
                counter["required"] += len(required)
                counter["missing"] += len(required)
            per_q.append({"question": q["id"], "group": q["group"], "answered": False, "graded": True,
                          "fields": [{"field": f["id"], "outcome": "missing", "reason": "no stored answer for this question"} for f in required]})
            continue
        claims = claims_from_answer(ans)
        structured = [grade_field_structured(f, claims, ans) for f in required] if claims or any(f["match"] == "abstain" for f in required) else []
        text_mode = [grade_field_text(f, ans.get("answer_text") or "") for f in required]
        used = {g.get("claim_index") for g in structured if g.get("claim_index") is not None}
        for g in structured:
            used.update(g.get("matched_claims", []))
        extras: list[dict[str, Any]] = []
        distractors = {parse_number(d["value_printed"]): d["what"] for d in q.get("distractors", []) if parse_number(d["value_printed"])}
        for i, c in enumerate(claims):
            if i in used:
                continue
            n = parse_number(c.value) if c.value else None
            verdict = "not_graded_non_numeric"
            why = None
            if c.supported is False:
                verdict, why = "unsupported", "pipeline verification marked this claim unsupported"
            elif n is not None:
                on_page = False
                if reference:
                    for p in c.pages:
                        ref = reference.get(p)
                        if ref and any(_same_number(parse_number(t), n) or _same_number(parse_number(t), str(-Decimal(n))) for t in ref.numbers):
                            on_page = True
                if not on_page and not c.pages and any(_same_number(parse_number(t), n) for t in email_numbers):
                    on_page = True
                if c.kind == "calculated" and not on_page:
                    verdict, why = "unsupported", "calculated value that is not a required reference field (cannot be verified against the reference)"
                else:
                    verdict = "supported_extra" if on_page else "unsupported"
                    why = None if on_page else "value is not a reference token of any cited page"
            if n in distractors:
                why = (why + "; " if why else "") + f"this is a known distractor: {distractors[n]}"
            if verdict == "unsupported":
                false_pos += 1
            extras.append({"claim_index": i, "value": c.value, "pages": c.pages, "verdict": verdict, "reason": why, "text": c.text[:200]})
        for mode, graded in (("structured", structured), ("text", text_mode)):
            totals[mode]["required"] += len(required)
            if not graded:
                totals[mode]["not_gradable"] += len(required)
            for g in graded:
                totals[mode][g["outcome"]] += 1
        per_q.append({"question": q["id"], "group": q["group"], "answered": True, "graded": True, "answer_id": ans.get("answer_id"),
                      "status": ans.get("status"), "claims": len(claims), "mode": "structured" if structured else "text_only",
                      "structured": structured, "text_match": text_mode, "extra_claims": extras,
                      "all_required_correct": bool(structured) and all(g["outcome"] == "correct" for g in structured)})

    def summary(mode: str, fp: int) -> dict[str, Any]:
        t = totals[mode]
        required = t["required"]
        answered = t["correct"] + t["incorrect"]
        return {"required_fields": required, "correct": t["correct"], "incorrect": t["incorrect"], "missing": t["missing"],
                "not_gradable_no_claims": t["not_gradable"], "false_positive_claims": fp,
                "exact_field_accuracy": ratio(t["correct"], required),
                "precision": ratio(t["correct"], answered + fp), "recall": ratio(t["correct"], required),
                "f1": prf(t["correct"], answered + fp, required)["f1"]}

    graded_q = [p for p in per_q if p.get("graded")]
    return {
        "report": "answers",
        "matching_rules": ANSWER_RULES,
        "questions_in_reference": len(questions),
        "questions_graded": len(graded_q),
        "questions_answered": sum(1 for p in graded_q if p["answered"]),
        "questions_fully_correct_structured": sum(1 for p in graded_q if p.get("all_required_correct")),
        "structured": summary("structured", false_pos),
        "text_match_weaker": summary("text", 0),
        "gate_100_percent": bool(graded_q) and all(p.get("all_required_correct") for p in graded_q) and false_pos == 0,
        "questions": per_q,
    }


# =========================================================================== 4. chunk coverage / index reconciliation

CHUNK_RULES = [
    "Every units row must be role='primary' in exactly one chunk (0 = orphan unit, >1 = double-counted unit).",
    "Every chunk must own at least one primary unit, and every chunk_units row must point at an existing unit and chunk.",
    ("Every chunk must have exactly one chunk_fts row and one chunk_vectors row; index rows without a chunk are orphans; "
    "a vector whose content_sha256 differs from chunks.content_sha256 is stale."),
    "Two chunks with the same content_sha256 are reported as duplicate logical records.",
    ("Reference-field findability: for each table reference field, the chunk that owns (role='primary') the unit of the "
    "table containing the matched cell must contain the expected value as a numeric token (commas ignored) in chunks.text; "
    "if no cell matched, any chunk covering the field's page is searched and the result is labelled 'page_chunk_only'."),
]


def score_chunks(conn: sqlite3.Connection, questions: list[dict], document_id: str | None = None) -> dict[str, Any]:
    units = _rows(conn, "SELECT unit_id, kind, page_no, document_id FROM units")
    unit_ids = {u["unit_id"] for u in units}
    chunks = _rows(conn, "SELECT chunk_id, kind, page_start, page_end, table_id, content_sha256, text FROM chunks")
    chunk_ids = {c["chunk_id"] for c in chunks}
    cu = _rows(conn, "SELECT chunk_id, unit_id, role FROM chunk_units")
    primary: Counter[str] = Counter()
    owner: dict[str, str] = {}
    chunk_primary: Counter[str] = Counter()
    dangling_units, dangling_chunks = [], []
    for r in cu:
        if r["unit_id"] not in unit_ids:
            dangling_units.append([r["chunk_id"], r["unit_id"]])
        if r["chunk_id"] not in chunk_ids:
            dangling_chunks.append([r["chunk_id"], r["unit_id"]])
        if r["role"] == "primary":
            primary[r["unit_id"]] += 1
            owner[r["unit_id"]] = r["chunk_id"]
            chunk_primary[r["chunk_id"]] += 1
    orphans = sorted(u for u in unit_ids if primary[u] == 0)
    multi = sorted(u for u in unit_ids if primary[u] > 1)
    fts = Counter(r["chunk_id"] for r in _rows(conn, "SELECT chunk_id FROM chunk_fts"))
    vec = {r["chunk_id"]: r for r in _rows(conn, "SELECT chunk_id, content_sha256, dim, length(vector) AS nbytes FROM chunk_vectors")}
    sha = Counter(c["content_sha256"] for c in chunks)
    chunk_sha = {c["chunk_id"]: c["content_sha256"] for c in chunks}
    kind_counts = Counter(u["kind"] for u in units)
    orphan_kinds = Counter(u["kind"] for u in units if primary[u["unit_id"]] == 0)
    index = {
        "chunks": len(chunk_ids),
        "fts_rows": sum(fts.values()),
        "vector_rows": len(vec),
        "chunks_missing_fts": sorted(chunk_ids - set(fts)),
        "chunks_missing_vector": sorted(chunk_ids - set(vec)),
        "fts_duplicates": sorted(c for c, n in fts.items() if n > 1),
        "fts_orphans": sorted(set(fts) - chunk_ids),
        "vector_orphans": sorted(set(vec) - chunk_ids),
        "vector_stale": sorted(c for c, r in vec.items() if c in chunk_sha and r["content_sha256"] != chunk_sha[c]),
        "vector_bad_size": sorted(c for c, r in vec.items() if r["dim"] * 4 != r["nbytes"]),
    }
    coverage = {
        "units": len(unit_ids),
        "units_by_kind": dict(kind_counts),
        "units_with_exactly_one_primary_chunk": sum(1 for u in unit_ids if primary[u] == 1),
        "orphan_units": len(orphans), "orphan_units_by_kind": dict(orphan_kinds), "orphan_unit_sample": orphans[:25],
        "units_with_multiple_primary_chunks": multi[:25],
        "chunks_without_primary_unit": sorted(chunk_ids - set(chunk_primary))[:25],
        "chunk_units_pointing_at_missing_unit": dangling_units[:25],
        "chunk_units_pointing_at_missing_chunk": dangling_chunks[:25],
        # Identical text + context in two chunks would be a duplicated logical record. Text-less chunks
        # (several pictures without any text on one page) own distinct units and are reported separately.
        "duplicate_content_chunks": sorted(
            c["chunk_id"] for c in chunks if sha[c["content_sha256"]] > 1 and (c["text"] or "").strip()
        ),
        "textless_chunks_sharing_empty_content": sum(
            1 for c in chunks if sha[c["content_sha256"]] > 1 and not (c["text"] or "").strip()
        ),
    }
    # reference field findability
    findable: list[dict[str, Any]] = []
    doc = None
    try:
        doc = pick_document(conn, document_id)
    except LookupError as exc:
        findable_error = str(exc)
    else:
        findable_error = None
        chunk_by_id = {c["chunk_id"]: c for c in chunks}
        for q, fld in iter_fields(questions):
            spec = fld.get("source", {}).get("table_cell")
            if not spec:
                continue
            page = fld["source"]["page"]
            want = fld["value_normalised"]
            cands = find_reference_cell(conn, doc["document_id"], page, spec)
            res: dict[str, Any] = {"field": fld["id"], "question": q["id"], "page": page, "expected_printed": fld["value_printed"]}

            def has(chunk: sqlite3.Row, want: str = want) -> bool:
                return any(_same_number(parse_number(t), want) for t in tokenise(chunk["text"] or "").numbers)

            if cands:
                oc = owner.get(cands[0]["table_unit_id"])
                res["owning_chunk"] = oc
                if oc is None:
                    res["outcome"], res["reason"] = "missing", "the table's unit has no primary chunk"
                elif has(chunk_by_id[oc]):
                    res["outcome"] = "found_in_owning_chunk"
                else:
                    res["outcome"], res["reason"] = "missing", "owning chunk text does not contain the value"
            else:
                hits = [c["chunk_id"] for c in chunks if c["page_start"] is not None and c["page_start"] <= page <= (c["page_end"] or c["page_start"]) and has(c)]
                res["outcome"] = "page_chunk_only" if hits else "missing"
                res["chunks"] = hits[:5]
                res["reason"] = "no table cell matched; value searched in chunks covering the page"
            findable.append(res)
    fcounts = Counter(r["outcome"] for r in findable)
    gate = (not orphans and not multi and not coverage["chunks_without_primary_unit"] and not dangling_units and not dangling_chunks
            and not coverage["duplicate_content_chunks"]
            and not any(index[k] for k in ("chunks_missing_fts", "chunks_missing_vector", "fts_duplicates", "fts_orphans",
                                           "vector_orphans", "vector_stale", "vector_bad_size"))
            and len(unit_ids) > 0 and len(chunk_ids) > 0
            and findable_error is None and fcounts["found_in_owning_chunk"] == len(findable))
    return {
        "report": "chunks",
        "matching_rules": CHUNK_RULES,
        "coverage": coverage,
        "index": index,
        "reference_fields": {"required": len(findable), "found_in_owning_chunk": fcounts["found_in_owning_chunk"],
                             "page_chunk_only": fcounts["page_chunk_only"], "missing": fcounts["missing"],
                             "error": findable_error, "not_found": [r for r in findable if r["outcome"] != "found_in_owning_chunk"]},
        "gate_100_percent": gate,
    }
