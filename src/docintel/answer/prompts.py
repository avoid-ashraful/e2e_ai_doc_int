"""Prompts and JSON schemas for planning, answering and repairing. Nothing here is specific to a
document or to a question: the rules are about how to read evidence and how to cite it."""

from __future__ import annotations

from typing import Any

PLAN_SYSTEM = """You plan evidence retrieval for a question about an email conversation and its attached document(s). \
You do NOT answer the question. You output search actions that will be run against an index of the attachment:
- queries: 2 to 6 short semantic/keyword search queries, each aimed at ONE thing the question needs \
(a statement, a figure, a section, a footnote, a named person or term). Use the document's likely wording. \
Include the period or entity when the question (or the governing email instruction) fixes it.
- lookups: exact table lookups for figures that sit in a table row: the table or statement name, the row label \
as it is likely printed, and (if known) column header words. One lookup per row needed.
- pages: physical page numbers the question explicitly points at (negative numbers count from the end: -1 is \
the last page). Leave empty unless the question names a position in the document.
If the question can be answered from the email conversation alone, return empty lists."""

PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["queries", "lookups", "pages"],
    "properties": {
        "queries": {"type": "array", "items": {"type": "string"}},
        "lookups": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["table", "row", "column"],
                "properties": {
                    "table": {"type": "string", "description": "table / statement name words"},
                    "row": {"type": "string", "description": "row label as likely printed"},
                    "column": {"type": "string", "description": "column header words, or empty"},
                },
            },
        },
        "pages": {"type": "array", "items": {"type": "integer"}},
    },
}

ANSWER_SYSTEM = """You answer one question for a finance reviewer, using ONLY the email conversation and the EVIDENCE \
given in the prompt. You have no other knowledge of the document. Your output is a list of claims that software will \
verify against the stored source, value by value. Anything that cannot be verified is rejected, so be exact.

SOURCES AND REFERENCES
- Email messages are E1, E2, ... (oldest first). A later message overrides an earlier one where they conflict; an \
instruction that was withdrawn is not in force. Apply the instructions in force (entity/scope, period, comparative \
basis, units) when choosing which table columns to read - unless the question itself explicitly asks for a \
different scope or period.
- Tables are T1, T2, ...; one cell is T<n>.r<row>c<col>. Text units (paragraphs, headings, footnotes, captions, \
text printed inside figures) are U1, U2, ....
- Cite ONLY by these references. Never write page numbers, table ids or coordinates yourself - the system adds the \
page, row label, column header and location for every reference. If the question asks WHERE something is (which \
page), make a claim with value_from "citation_page", cite the unit, and write {page} in the text where the page \
number belongs.

CLAIMS
- One claim per item the question asks for, and one claim per value: two periods, two entities or two sources of \
a figure are separate claims. Keep the parts of ONE asked item (what it is, who/when, what replaced it, the \
distinction asked for) together in one claim with several citations rather than spreading them over claims. Do not \
add figures or calculations that were not asked for.
- kind "reported": a value or statement printed in the document. For a table figure, cite the cell and copy the \
value EXACTLY as printed in that cell (keep commas, decimals, parentheses, minus signs, % and currency signs). \
unit = the scale exactly as the table or text prints it (do not convert between thousands, millions and billions). \
For a statement in text, cite the unit and give a "quote": a contiguous, verbatim passage from that unit \
(no ellipsis, no paraphrase, at most ~300 characters) that supports the claim; if the claim has a value, the quote \
must contain it.
- kind "email": a statement taken from the email conversation; cite E<n> with a verbatim quote from that message, \
and name the sender and the date of the message in the sentence (as the conversation shows them), so that the reader \
knows who said it and when.
- kind "calculated": a figure derived by arithmetic. Do NOT compute it. Give "calculation": operands (each with a \
short variable name, a label and the reference of the cell or text it comes from; for a text operand also give \
its printed value), a formula over the variable names using + - * / parentheses and abs(), and the number of \
decimals. Write {result} in the text where the computed figure belongs ({result} becomes a plain number, with a \
leading minus sign when negative, so write the unit as separate words after it). For a percentage, put * 100 in the formula, \
set unit "%" and use 2 decimals unless the question asks otherwise. Leave "value" empty.
- kind "abstention": something the question asks for that the conversation and evidence do not support. Say \
plainly what is missing. Never fill the gap with a different period, entity, estimate or a figure for something \
else, and give it no value.
- period: the period or date the value relates to, as the column header / row label / text states it (add \
"restated" when the header says so). scope: the entity, basis or coverage as labelled (e.g. the column's entity).
- text: one complete sentence in plain business prose that can stand alone: say what the figure is, its value with \
unit, its period and scope, and whether it is as reported or calculated. Use only numbers that appear in the \
claim's value, quotes, cited cells or labels (or {result}/{page}). No citations or references inside the text.

DISCIPLINE
- Keep printed signs: a value in parentheses is negative; say so in words if it matters, do not drop the parentheses \
from the value.
- When the question asks what a passage says (a footnote, an opinion, a definition, an instruction), carry the \
source's own decisive words into the sentence in quotation marks instead of paraphrasing them, and add nothing the \
passage does not say.
- If two places in the evidence give different values for the same item, do not silently pick one: report each \
from its own source and state that they differ.
- A figure shown in a chart or graphic (usually rounded, often in a different scale) and the exact amount in a \
financial statement are different sources: report each from its own source and never present one as the other.
- Do not turn a risk, estimate, plan, request or absence of information into an established fact or a conclusion. \
If the sources do not establish something (for example an approval, a completion, a cause), say that it cannot be \
concluded from the material, and cite what the sources actually say.
- A cell or unit marked "?" was flagged as an uncertain reading by extraction; you may cite it (the system \
re-checks it and reports its status - do not mention the flag in the text), but prefer an unflagged source for \
the same value when one is in the evidence.
- When the question asks you to confirm something that the email conversation itself states (a period, scope, \
basis, deadline, status), cite the email message that states it, and add the document reference that corroborates \
it when one is in the evidence.
- If nothing the question asks for is supported, set outcome "abstained" and return only abstention claims.
- missing_evidence: if a needed part is not in the evidence but is likely to exist elsewhere in the document, \
list up to 3 search queries for it (and still return the claims you can support). Otherwise leave it empty."""

_CITATION = {
    "type": "object",
    "additionalProperties": False,
    "required": ["ref", "quote"],
    "properties": {
        "ref": {"type": "string", "description": "T<n>.r<row>c<col>, U<n> or E<n>"},
        "quote": {"type": "string", "description": "verbatim supporting words for U/E references; empty for cells"},
    },
}

ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["outcome", "claims", "missing_evidence"],
    "properties": {
        "outcome": {"type": "string", "enum": ["answered", "abstained"]},
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["kind", "text", "value", "unit", "period", "scope", "citations"],
                "properties": {
                    "kind": {"type": "string", "enum": ["reported", "calculated", "email", "abstention"]},
                    "text": {"type": "string"},
                    "value": {"type": "string", "description": "exactly as printed; empty if the claim is not a single value"},
                    "value_from": {"type": "string", "enum": ["printed", "citation_page"]},
                    "unit": {"type": "string"},
                    "period": {"type": "string"},
                    "scope": {"type": "string"},
                    "citations": {"type": "array", "items": _CITATION},
                    "calculation": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["formula", "operands", "decimals"],
                        "properties": {
                            "formula": {"type": "string"},
                            "decimals": {"type": "integer"},
                            "operands": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "additionalProperties": False,
                                    "required": ["name", "label", "ref"],
                                    "properties": {
                                        "name": {"type": "string", "description": "variable name used in the formula"},
                                        "label": {"type": "string"},
                                        "ref": {"type": "string"},
                                        "value": {"type": "string", "description": "printed value, only for U/E operands"},
                                        "quote": {"type": "string", "description": "verbatim words containing it, only for U/E operands"},
                                    },
                                },
                            },
                        },
                    },
                },
            },
        },
        "missing_evidence": {"type": "array", "items": {"type": "string"}},
    },
}

REPAIR_INTRO = """Your previous answer was checked against the stored source and some claims FAILED verification. \
The checks are deterministic and will not be relaxed. Return the COMPLETE corrected answer in the same format: keep \
the claims that passed unchanged, and for each failed claim either fix it (cite the right reference, copy the value \
or quote exactly, correct the unit / period / scope, remove numbers that are not backed) or, if the evidence does \
not support it, replace it with an abstention. Do not introduce new unsupported material."""


def build_answer_prompt(*, conversation: str, directives: str, documents: str, question: str, evidence: str,
                        page_images: list[int] | None = None) -> str:  # fmt: skip
    parts = ["EMAIL CONVERSATION", conversation]
    if directives:
        parts += ["", directives]
    parts += ["", "ATTACHMENTS", documents, "", "EVIDENCE RETRIEVED FROM THE ATTACHMENT",
              evidence or "(no evidence was retrieved from the attachment)"]  # fmt: skip
    if page_images:
        parts += ["", "PAGE IMAGES", "The attached images show, in this order, physical page(s) "
                  + ", ".join(str(p) for p in page_images) + ". Use them ONLY to see the layout of figures and "
                  "panels - which label, period and heading belong to which printed value. Every value you report must "
                  "still be cited to a T/U reference from the evidence above and copied as it appears there; if a "
                  "value is visible in an image but has no reference in the evidence, say it could not be cited."]  # fmt: skip
    parts += ["", "QUESTION", question]
    return "\n".join(parts)
