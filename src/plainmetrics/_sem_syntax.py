"""Reading lavaan-style model syntax for :mod:`plainmetrics.sem`.

The supported subset:

- ``f =~ x1 + x2 + x3``  a latent variable (factor) measured by indicators,
- ``y ~ x1 + f``         a regression,
- ``x1 ~~ x2``           a (co)variance,
- ``1*x1``, ``0*x1``, ``NA*x1``   fix a parameter to a value, or free it,
- ``a*x1``               give a parameter a label (the same label twice makes the two equal),
- ``ind := a*b``         a defined parameter (for example an indirect effect),
- ``#`` and ``!`` start comments; statements end at a new line or ``;``.
"""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field

_NAME = re.compile(r"^[A-Za-z_.][A-Za-z0-9_.]*$")
_NUMBER = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")

SYNTAX_HELP = (
    "Write one statement per line (or separate them with ';'), for example:\n"
    "  visual =~ x1 + x2 + x3   # a factor measured by three items\n"
    "  dem65 ~ ind60 + dem60    # a regression\n"
    "  x1 ~~ x4                 # a residual covariance\n"
    "  ind := a*b               # a defined parameter, from labels such as dem60 ~ a*ind60"
)


class ModelSyntaxError(ValueError):
    """The model text could not be read. The message says which line and how to fix it."""


@dataclass
class Term:
    """One right-hand-side term, such as ``0.5*x2`` or ``a*x2``."""

    var: str
    fixed: float | None = None
    label: str | None = None
    free_forced: bool = False


@dataclass
class Statement:
    lhs: str
    op: str
    terms: list[Term]
    line: int


@dataclass
class Definition:
    name: str
    expr: str
    line: int
    func: Callable[[dict[str, float]], float] = field(repr=False, default=lambda v: float("nan"))
    names: list[str] = field(default_factory=list)


@dataclass
class ParsedModel:
    statements: list[Statement]
    definitions: list[Definition]


def _strip_comment(line: str) -> str:
    for mark in ("#", "!"):
        if mark in line:
            line = line.split(mark, 1)[0]
    return line


def _parse_term(raw: str, lineno: int, statement: str) -> Term:
    parts = [p.strip() for p in raw.split("*")]
    if any(p == "" for p in parts):
        raise ModelSyntaxError(
            f"Line {lineno} ({statement!r}): the term {raw.strip()!r} is incomplete. "
            "Write a modifier and a variable joined by '*', like 1*x1 or a*x1."
        )
    var = parts[-1]
    if not _NAME.match(var):
        raise ModelSyntaxError(
            f"Line {lineno} ({statement!r}): {var!r} is not a valid variable name. "
            "Names may use letters, digits, '_' and '.', and must not start with a digit."
        )
    term = Term(var=var)
    for mod in parts[:-1]:
        if _NUMBER.match(mod):
            term.fixed = float(mod)
        elif mod in ("NA", "na"):
            term.free_forced = True
        elif _NAME.match(mod):
            term.label = mod
        else:
            raise ModelSyntaxError(
                f"Line {lineno} ({statement!r}): the modifier {mod!r} is not supported. Use a number "
                "(fixed value, like 1*x1), NA (free it, like NA*x1) or a label (like a*x1). Group-wise "
                "modifiers such as c(a, b)*x1, start() and equal() are not supported."
            )
    return term


_OPS = ("=~", "~~", ":=", "<~", "~")


def parse(model: str) -> ParsedModel:
    """Parse model text into statements and defined parameters."""
    if not isinstance(model, str) or not model.strip():
        raise ModelSyntaxError("The model is empty. " + SYNTAX_HELP)
    statements: list[Statement] = []
    definitions: list[Definition] = []
    for lineno, line in enumerate(model.splitlines(), start=1):
        for piece in _strip_comment(line).split(";"):
            text = piece.strip()
            if not text:
                continue
            op = next((o for o in _OPS if o in text), None)
            if op is None:
                raise ModelSyntaxError(
                    f"Line {lineno} ({text!r}) has no operator. Use =~ (measured by), ~ (regressed on), "
                    "~~ (covaries with) or := (defined as).\n" + SYNTAX_HELP
                )
            if op == "<~":
                raise ModelSyntaxError(
                    f"Line {lineno} ({text!r}): formative composites (<~) are not supported in "
                    "covariance-based SEM here. For composites use PLS-SEM instead."
                )
            left, right = (s.strip() for s in text.split(op, 1))
            if op == ":=":
                if not _NAME.match(left):
                    raise ModelSyntaxError(
                        f"Line {lineno} ({text!r}): the name {left!r} of a defined parameter is not valid."
                    )
                definitions.append(_definition(left, right, lineno))
                continue
            if op == "~" and right.strip() in ("1",):
                raise ModelSyntaxError(
                    f"Line {lineno} ({text!r}): intercepts and means (~ 1) are not supported yet; the "
                    "model is fitted to the covariances only, as lavaan does by default."
                )
            if "|" in text:
                raise ModelSyntaxError(
                    f"Line {lineno} ({text!r}): thresholds (|) for ordinal items are not supported."
                )
            lhs_names = [s.strip() for s in left.split("+")]
            for name in lhs_names:
                if not _NAME.match(name):
                    raise ModelSyntaxError(
                        f"Line {lineno} ({text!r}): {name!r} on the left of {op} is not a valid name."
                    )
            if not right:
                raise ModelSyntaxError(f"Line {lineno} ({text!r}): nothing on the right of {op}.")
            terms = [_parse_term(t, lineno, text) for t in right.split("+")]
            for name in lhs_names:
                statements.append(Statement(lhs=name, op=op, terms=terms, line=lineno))
    if not statements:
        raise ModelSyntaxError("The model has no =~, ~ or ~~ statements. " + SYNTAX_HELP)
    return ParsedModel(statements=statements, definitions=definitions)


# ---------------------------------------------------------------------------------------------------
# Defined parameters: a small, safe arithmetic evaluator (no eval()).
# ---------------------------------------------------------------------------------------------------

_FUNCS: dict[str, Callable[[float], float]] = {
    "sqrt": math.sqrt,
    "exp": math.exp,
    "log": math.log,
    "abs": abs,
}


def _definition(name: str, expr: str, lineno: int) -> Definition:
    # lavaan (like R) writes powers as ^; Python writes them as **, with the same precedence.
    try:
        tree = ast.parse(expr.replace("^", "**"), mode="eval")
    except SyntaxError:
        raise ModelSyntaxError(
            f"Line {lineno}: the formula {expr!r} for {name!r} could not be read. Use labels, numbers, "
            "+ - * / ^ and brackets, like a*b or c + a*b."
        ) from None
    names: list[str] = []

    def check(node: ast.AST) -> None:
        if isinstance(node, ast.Expression):
            check(node.body)
        elif isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
        ):
            check(node.left)
            check(node.right)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            check(node.operand)
        elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            pass
        elif isinstance(node, ast.Name):
            if node.id not in names:
                names.append(node.id)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCS
            and len(node.args) == 1
        ):
            check(node.args[0])
        else:
            raise ModelSyntaxError(
                f"Line {lineno}: the formula {expr!r} for {name!r} uses something that is not supported. "
                "Use labels, numbers, + - * / ^, brackets and sqrt(), exp(), log(), abs()."
            )

    check(tree)

    def evaluate(node: ast.AST, values: dict[str, float]) -> float:
        if isinstance(node, ast.Expression):
            return evaluate(node.body, values)
        if isinstance(node, ast.BinOp):
            a = evaluate(node.left, values)
            b = evaluate(node.right, values)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.Div):
                return a / b if b != 0 else float("nan")
            return float(a**b) if not (a < 0 and b != int(b)) else float("nan")
        if isinstance(node, ast.UnaryOp):
            v = evaluate(node.operand, values)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.Constant):
            return float(node.value)  # type: ignore[arg-type]  # checked: int or float
        if isinstance(node, ast.Name):
            return float(values[node.id])
        assert isinstance(node, ast.Call) and isinstance(node.func, ast.Name)  # noqa: S101 - checked above
        try:
            return float(_FUNCS[node.func.id](evaluate(node.args[0], values)))
        except ValueError:
            return float("nan")

    return Definition(name=name, expr=expr, line=lineno, func=lambda v: evaluate(tree, v), names=names)
