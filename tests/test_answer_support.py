"""Shared helpers for the answer tests (not a test module): a scripted fake LLM and reference
lookups in the prompt it receives. The synthetic source comes from test_chunking_support."""

from __future__ import annotations

import io
import json
import re
from collections.abc import Callable
from typing import Any

from docintel import ids
from docintel import llm as L
from docintel.answer import prompts
from docintel.answer.context import DIRECTIVES_SYSTEM
from docintel.answer.questions import QUESTIONS_SYSTEM
from docintel.answer.readback import READBACK_SYSTEM

DIRECTIVES = {
    "governing": [{"topic": "scope", "instruction": "Use the Departmental Group figures.", "message_seq": 3,
                   "quote": "Use the Departmental Group figures."}],
    "superseded": [{"instruction": "Use the Core Department figures.", "message_seq": 1,
                    "quote": "Please use the Core Department figures for the review.", "superseded_by_seq": 3}],
    "column_preferences": [{"prefer_terms": ["Departmental Group", "Group"], "avoid_terms": ["Core"], "message_seq": 3}],
}  # fmt: skip
PLAN = {"queries": ["Statement of Financial Position total assets"],
        "lookups": [{"table": "Statement of Financial Position", "row": "Total assets", "column": "Departmental Group"},
                    {"table": "Statement of Financial Position", "row": "Total liabilities", "column": ""}],
        "pages": []}  # fmt: skip


def table_ref(prompt: str, page: int) -> str:
    """Alias (T<n>) of the table rendered for a physical page."""
    m = re.search(rf'\[(T\d+)\] TABLE "[^"]*" \| physical page {page} ', prompt)
    assert m, f"no table on page {page} in the prompt"
    return m.group(1)


def unit_ref(prompt: str, snippet: str) -> str:
    """Alias (U<n>) of the text unit whose rendered line contains `snippet`."""
    for line in prompt.splitlines():
        m = re.match(r"\[(U\d+)\] ", line)
        if m and snippet in line:
            return m.group(1)
    raise AssertionError(f"no unit containing {snippet!r} in the prompt")


def claim(kind: str, text: str, *, value: str = "", unit: str = "", period: str = "", scope: str = "",
          cites: list[tuple[str, str]] | None = None, **extra: Any) -> dict[str, Any]:  # fmt: skip
    return {"kind": kind, "text": text, "value": value, "unit": unit, "period": period, "scope": scope,
            "citations": [{"ref": r, "quote": q} for r, q in cites or []], **extra}  # fmt: skip


def answer(*claims: dict[str, Any], outcome: str = "answered", missing: list[str] | None = None) -> dict[str, Any]:
    return {"outcome": outcome, "claims": list(claims), "missing_evidence": missing or []}


class FakeLLM(L.LLM):
    """Routes on the system prompt. `answers` are consumed in order by the answer/repair calls; each
    may be a dict or a function of the prompt (to look up the references the prompt issued)."""

    provider = "fake"

    def __init__(self, tmp_path, answers: list[Any], *, plan: dict | None = None, directives: dict | None = None,
                 questions: dict | None = None, readback: Callable[[int, str], dict] | None = None) -> None:  # fmt: skip
        super().__init__(default_model="fake-1", cache_dir=tmp_path / "llm-cache")
        self.answers = list(answers)
        self.plan = PLAN if plan is None else plan
        self.directives = DIRECTIVES if directives is None else directives
        self.questions = questions
        self.readback = readback
        self.calls: list[dict[str, Any]] = []

    def _call(self, *, system, prompt, images, json_schema, max_tokens, model):
        step = {DIRECTIVES_SYSTEM: "directives", prompts.PLAN_SYSTEM: "plan", prompts.ANSWER_SYSTEM: "answer",
                QUESTIONS_SYSTEM: "questions", READBACK_SYSTEM: "readback"}[system]  # fmt: skip
        if step == "answer" and prompts.REPAIR_INTRO in prompt:
            step = "repair"
        self.calls.append({"step": step, "prompt": prompt, "images": images})
        if step == "directives":
            out = self.directives
        elif step == "plan":
            out = self.plan
        elif step == "questions":
            out = self.questions
        elif step == "readback":
            assert self.readback is not None, "unexpected readback call"
            out = {"readings": [self.readback(i, prompt) | {"image": i} for i in range(1, len(images) + 1)]}
        else:
            nxt = self.answers.pop(0)
            out = nxt(prompt) if callable(nxt) else nxt
        return json.dumps(out), out, {"input_tokens_total": 100, "output_tokens": 20, "cost_usd": 0.01}

    def steps(self) -> list[str]:
        return [c["step"] for c in self.calls]


def add_page_images(conn, data_dir, document_id: str, pages: list[int], *, rotation: dict[int, int] | None = None) -> None:
    """White page PNGs (612x792 pt at 72 dpi) so that crops can be rendered."""
    from PIL import Image

    for page in pages:
        rel = f"pages/{document_id}/p{page:04d}.png"
        path = data_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        Image.new("RGB", (612, 792), "white").save(buf, format="PNG")
        path.write_bytes(buf.getvalue())
        conn.execute("UPDATE pages SET image_path = ?, dpi = 72, width_pt = 612, height_pt = 792, content_rotation = ? WHERE page_id = ?",
                     (rel, (rotation or {}).get(page, 0), ids.page_id(document_id, page)))  # fmt: skip
