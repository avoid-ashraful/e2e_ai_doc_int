"""Loading, verifying and freezing the independent reference in `reference/`.

The reference is data, built once from the publisher's native-text PDF (see `build_reference.py`
and `reference/README.md`). Scoring code only ever READS it; `freeze_check()` proves that nothing
in it changed after `MANIFEST.json` was written.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal, getcontext
from pathlib import Path

from .normalize import word_vocabulary

MANIFEST_NAME = "MANIFEST.json"
getcontext().prec = 40


def reference_dir() -> Path:
    env = os.environ.get("DOCINTEL_REFERENCE_DIR")
    if env:
        return Path(env).resolve()
    return Path(__file__).resolve().parents[3] / "reference"


@dataclass(frozen=True)
class PageRef:
    page: int
    printed_label: str | None
    correspondence: str | None
    text_rotation: int
    raster_images: int
    flags: tuple[str, ...]
    note: str | None
    words: tuple[str, ...]
    numbers: tuple[str, ...]

    @property
    def bucket(self) -> str:
        """complete | reference_incomplete | no_reference"""
        if "no_reference_available" in self.flags:
            return "no_reference"
        if any(f.startswith("reference_incomplete") for f in self.flags):
            return "reference_incomplete"
        return "complete"


def load_page_tokens(ref_dir: Path | None = None) -> dict[int, PageRef]:
    path = (ref_dir or reference_dir()) / "page_tokens.jsonl"
    pages: dict[int, PageRef] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            pages[r["page"]] = PageRef(
                page=r["page"], printed_label=r.get("printed_label"), correspondence=r.get("correspondence"),
                text_rotation=r.get("text_rotation", 0), raster_images=r.get("raster_images", 0),
                flags=tuple(r.get("flags", [])), note=r.get("note"),
                words=tuple(r["words"]), numbers=tuple(r["numbers"]),
            )
    return pages


def vocabulary(pages: dict[int, PageRef]) -> frozenset[str]:
    return word_vocabulary(p.words for p in pages.values())


def load_questions(ref_dir: Path | None = None, *, include_extra: bool = True) -> list[dict]:
    base = ref_dir or reference_dir()
    out: list[dict] = []
    for name, group in (("questions.json", "email"), ("extra_questions.json", "extra")):
        if group == "extra" and not include_extra:
            continue
        path = base / name
        if not path.exists():
            continue
        for q in json.loads(path.read_text(encoding="utf-8"))["questions"]:
            q = dict(q)
            q["group"] = group
            out.append(q)
    return out


def iter_fields(questions: list[dict]) -> Iterator[tuple[dict, dict]]:
    for q in questions:
        for f in q["fields"]:
            yield q, f


# --------------------------------------------------------------------------- calculated fields

_ALLOWED_BINOPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
                   ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b}


def eval_formula(formula: str, values: dict[str, Decimal]) -> Decimal:
    """Evaluate `a.b - c.d / 100`-style formulas over field ids with Decimal arithmetic only."""
    names: dict[str, Decimal] = {}
    expr = formula
    for i, fid in enumerate(sorted(values, key=len, reverse=True)):
        placeholder = f"v{i}_"
        expr = expr.replace(fid, placeholder)
        names[placeholder] = values[fid]

    def ev(node: ast.AST) -> Decimal:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
            return _ALLOWED_BINOPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -ev(node.operand)
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
            return Decimal(str(node.value))
        if isinstance(node, ast.Name) and node.id in names:
            return names[node.id]
        raise ValueError(f"unsupported expression element in formula {formula!r}")

    return ev(ast.parse(expr, mode="eval"))


def verify_calculations(questions: list[dict]) -> list[str]:
    """Recompute every calculated field from its operands. Returns a list of problems (empty = ok)."""
    by_id = {f["id"]: f for _, f in iter_fields(questions)}
    problems: list[str] = []
    for fid, f in by_id.items():
        if f.get("kind") != "calculated":
            continue
        try:
            values = {op: Decimal(by_id[op]["value_normalised"]) for op in f["operands"]}
            got = eval_formula(f["formula"], values)
        except Exception as exc:  # noqa: BLE001 - reported, not swallowed
            problems.append(f"{fid}: cannot evaluate ({exc})")
            continue
        if got != Decimal(f["value_full_precision"]):
            problems.append(f"{fid}: formula gives {got}, reference stores {f['value_full_precision']}")
        target = f.get("must_equal_field")
        if target and got != Decimal(by_id[target]["value_normalised"]):
            problems.append(f"{fid}: {got} does not reconcile to {target}={by_id[target]['value_normalised']}")
    return problems


# --------------------------------------------------------------------------- manifest / freeze


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _reference_files(base: Path) -> list[Path]:
    return sorted(p for p in base.rglob("*")
                  if p.is_file() and p.name != MANIFEST_NAME and not p.name.startswith("."))


def build_manifest(base: Path, *, source: dict, supplied: dict, tools: dict, summary: dict) -> dict:
    files = [{"path": p.relative_to(base).as_posix(), "bytes": p.stat().st_size, "sha256": sha256_file(p)}
             for p in _reference_files(base)]
    return {
        "schema_version": 1,
        "frozen_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": source,
        "supplied_input": supplied,
        "tool_versions": tools,
        "summary": summary,
        "file_count": len(files),
        "files": files,
    }


@dataclass
class FreezeResult:
    ok: bool
    frozen_at: str | None
    checked: int = 0
    changed: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    unlisted: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


def freeze_check(ref_dir: Path | None = None) -> FreezeResult:
    base = ref_dir or reference_dir()
    manifest_path = base / MANIFEST_NAME
    if not manifest_path.exists():
        return FreezeResult(ok=False, frozen_at=None, problems=[f"{manifest_path} does not exist: reference is not frozen"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    res = FreezeResult(ok=True, frozen_at=manifest.get("frozen_at"))
    listed = {f["path"]: f for f in manifest["files"]}
    for rel, meta in listed.items():
        path = base / rel
        res.checked += 1
        if not path.exists():
            res.missing.append(rel)
        elif sha256_file(path) != meta["sha256"]:
            res.changed.append(rel)
    res.unlisted = [p.relative_to(base).as_posix() for p in _reference_files(base)
                    if p.relative_to(base).as_posix() not in listed]
    try:
        res.problems.extend(verify_calculations(load_questions(base)))
    except Exception as exc:  # noqa: BLE001
        res.problems.append(f"questions could not be loaded: {exc}")
    res.ok = not (res.changed or res.missing or res.unlisted or res.problems)
    return res
