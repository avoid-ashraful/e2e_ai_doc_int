"""Number handling and calculations for answers. The model never computes: it names operands and
a formula; this module evaluates the formula with `Decimal` and rounds half-up."""

from __future__ import annotations

import ast
import re
import unicodedata
from decimal import (
    ROUND_HALF_UP,
    Decimal,
    DivisionByZero,
    InvalidOperation,
    localcontext,
)

_DASHES = "‐‑‒–—−"
_NUM = re.compile(r"(?<![\w.])[-+]?\(?[-+]?\d[\d,]*(?:\.\d+)?\)?")
_PRINTED = re.compile(
    r"^(?P<open>\()?\s*(?P<sign>[-+])?\s*[£$€]?\s*(?P<sign2>[-+])?\s*(?P<num>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"\s*(?:%|bn|tn|m|k|million|billion|trillion|thousand|per\s*cent|percent)?\s*(?P<close>\))?$",
    re.IGNORECASE,
)


class CalcError(ValueError):
    """The formula or an operand cannot be evaluated."""


def fold(text: str | None) -> str:
    """Unicode-fold text for comparisons: NFKC, typographic dashes/quotes to ASCII."""
    s = unicodedata.normalize("NFKC", text or "")
    for d in _DASHES:
        s = s.replace(d, "-")
    return s.replace("‘", "'").replace("’", "'").replace("“", '"').replace("”", '"')


def squash(text: str | None) -> str:
    """Whitespace-insensitive, case-insensitive comparison key (verbatim otherwise)."""
    return re.sub(r"\s+", "", fold(text)).lower()


def parse_printed(text: str | None) -> Decimal | None:
    """Decimal value of ONE printed number: "(1,234)" -> -1234, "£65bn" -> 65, "2.4%" -> 2.4.
    Scale words and currency symbols are not applied (the unit is carried separately).
    Returns None when the text is not a single number."""
    if text is None:
        return None
    t = fold(str(text)).strip()
    m = _PRINTED.match(t)
    if not m or bool(m.group("open")) != bool(m.group("close")):
        return None
    try:
        value = Decimal(m.group("num").replace(",", ""))
    except InvalidOperation:
        return None
    negative = bool(m.group("open")) != ((m.group("sign") or m.group("sign2")) == "-")
    return -value if negative and value != 0 else value


def numbers_in(text: str | None) -> list[Decimal]:
    """Every number printed in a text, as magnitudes with sign applied ("(1,234)" -> -1234)."""
    out: list[Decimal] = []
    for m in _NUM.finditer(fold(text)):
        tok = m.group(0)
        if tok.count("(") != tok.count(")"):
            tok = tok.strip("()")
        v = parse_printed(tok.rstrip(","))
        if v is not None:
            out.append(v)
    return out


def same_number(a: Decimal | None, b: Decimal | None) -> bool:
    return a is not None and b is not None and a == b


_ALLOWED_BINOPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}


def evaluate(formula: str, operands: dict[str, Decimal]) -> Decimal:
    """Evaluate an arithmetic formula over named operands with Decimal arithmetic.
    Allowed: + - * /, parentheses, unary minus, numeric constants, abs(x). Anything else raises."""
    try:
        tree = ast.parse(fold(formula).strip(), mode="eval")
    except SyntaxError as exc:
        raise CalcError(f"formula is not a valid expression: {formula!r}") from exc

    def ev(node: ast.AST) -> Decimal:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float) and not isinstance(node.value, bool):
            return Decimal(str(node.value))
        if isinstance(node, ast.Name):
            if node.id not in operands:
                raise CalcError(f"formula uses '{node.id}', which is not a declared operand")
            return operands[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub | ast.UAdd):
            v = ev(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if right == 0:
                raise CalcError("division by zero")
            return left / right
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "abs"
                and len(node.args) == 1 and not node.keywords):  # fmt: skip
            return abs(ev(node.args[0]))
        raise CalcError(f"unsupported element in formula: {ast.dump(node)[:60]}")

    with localcontext() as ctx:
        ctx.prec = 50
        try:
            return +ev(tree)
        except (InvalidOperation, DivisionByZero) as exc:
            raise CalcError(f"arithmetic error: {exc}") from exc


def round_half_up(value: Decimal, decimals: int) -> Decimal:
    decimals = max(0, min(int(decimals), 10))
    return value.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)


def format_number(value: Decimal, decimals: int | None = None) -> str:
    """Thousands-grouped display with a leading minus for negatives; fixed decimals when given."""
    if decimals is not None:
        value = round_half_up(value, decimals)
    text = f"{value:,f}"
    if decimals is None and "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def plain(value: Decimal) -> str:
    text = f"{value:f}"
    return text
