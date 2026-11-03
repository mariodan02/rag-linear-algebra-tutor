"""The leaf parser: the single point where free-form text enters the CAS.

Everything else in a claim is structure --- the operator is a declared field, so
nothing has to be recognised (D14). Leaves are the exception: a scalar or a
matrix entry arrives as ``PYTHON_EXPR`` text, and this module is the only thing
that reads it.

Three defences, and the measurements that motivate each:

1. **A closed namespace.** ``parse_expr`` is called with ``auto_symbol`` removed,
   so an undeclared name raises instead of springing into existence. Measured:
   with ``auto_symbol`` active, ``no`` parses to ``n*o`` and ``det`` to a product
   of three symbols; SymPy's default namespace resolves ``N``, ``E``, ``I`` and
   ``beta`` to built-ins rather than to symbols.

2. **An AST whitelist.** ``parse_expr`` ultimately calls ``eval``. Measured
   against this parser: ``__import__('os')`` returns the module unless builtins
   are stripped, and ``().__class__`` reaches the type object even then. Leaf
   text comes from a language model, so it is untrusted input and the permitted
   node set is enumerated rather than blacklisted.

3. **An explicit refusal of ``^``.** In Python ``^`` is exclusive-or, so ``2^3``
   evaluates to ``1`` rather than ``8`` --- quietly, and only for integer
   operands, which is the worst possible shape for a bug. SymPy's
   ``convert_xor`` transformation would reinterpret it as a power, but then the
   same text means different things in different places. It is rejected instead,
   with a message naming the fix.

**A known limit, not closed.** The declared field constrains the *symbols* a
claim may use (``symbols.py`` attaches its assumptions) but not the *constants* a
leaf can construct: over ``RR`` a leaf may still write ``sqrt(-1)``, which is the
imaginary unit and lies outside the declared field. It is left open deliberately.
Refusing any leaf whose value carries ``I`` would also refuse a real number
written as a product of complex conjugates, and with ``evaluate=False`` such an
expression is not simplified before the check would see it --- so the guard would
reject correct work to catch a case that degrades safely anyway: a complex
constant where a rational one belongs produces a refutation, not a false
verification.

A leaf that cannot be read raises ``LeafParseError``; callers turn that into
ABSTAINED with ``UNPARSEABLE``. Refusing to read is not a claim about the
mathematics (D2).
"""

from __future__ import annotations

import ast
import keyword
import re
from collections.abc import Mapping, Sequence
from typing import Any

from sympy import (
    Abs,
    Add,
    Basic,
    Eq,
    Float,
    Ge,
    Gt,
    ImmutableMatrix,
    Integer,
    Le,
    Lt,
    Mul,
    Ne,
    Pow,
    Rational,
    acos,
    asin,
    atan,
    cos,
    exp,
    log,
    pi,
    sin,
    sqrt,
    tan,
)
from sympy.core.relational import Relational
from sympy.matrices.expressions.matexpr import MatrixExpr
from sympy.matrices.matrixbase import MatrixBase
from sympy.parsing.sympy_parser import auto_number, parse_expr, rationalize, repeated_decimals

from linalg_rag.verification.symbols import SymbolTable

__all__ = ["LeafParseError", "parse_leaf", "parse_matrix"]


class LeafParseError(Exception):
    """A leaf could not be read. Carries why, for the abstention record."""

    def __init__(self, message: str, *, leaf: str) -> None:
        super().__init__(message)
        self.leaf = leaf


# Transformations kept: numeric literals only. `auto_symbol` is dropped so
# undeclared names raise (defence 1). `factorial_notation` and `lambda_notation`
# are dropped because no claim kind in D15 needs them, and every transformation
# retained is one more way for text to mean something unexpected.
#
# `rationalize` is the exactness policy arriving at the door: `0.333` becomes
# 333/1000, not a binary float. Nothing is lost --- that is what the text said
# --- and everything downstream then compares exactly. Floating point is not
# merely imprecise but inconsistently so: `0.1 * 3 == 0.3` is false in binary
# and true over the rationals, and a verifier built on the first would refute
# correct work for reasons unrelated to linear algebra.
_TRANSFORMATIONS = (repeated_decimals, auto_number, rationalize)

# The only functions a leaf may call. Enumerated, and deliberately short: these
# are the ones the corpus's answers are written with. A norm is `sqrt(2)` and an
# angle is `acos(...)`, so without them those claims could not state their own
# answer -- a limitation found by wiring the dispatch, not by reading the code.
#
# Permitting calls at all is a relaxation of defence 2, so it is bounded twice
# over: the callee must be a bare name appearing in this table, and these names
# are reserved (`symbols.RESERVED_NAMES`) so a declaration cannot shadow one and
# smuggle something else into the position. `__import__('os')` and
# `().__class__` are still refused, and a test pins that.
_ALLOWED_FUNCTIONS: dict[str, Any] = {
    "sqrt": sqrt,
    "Abs": Abs,
    "exp": exp,
    "log": log,
    "sin": sin,
    "cos": cos,
    "tan": tan,
    "asin": asin,
    "acos": acos,
    "atan": atan,
}

# The transformations above emit these constructors, so they must resolve.
# `__builtins__` is emptied: without it Python injects the full builtins module
# into `eval`, and `__import__` becomes reachable. A leaf cannot *call* any of
# these itself --- `ast.Call` is not in the whitelist --- so they are reachable
# only as the parser's own output.
#
# `Add`/`Mul`/`Pow` and the relations are needed because parsing is done with
# `evaluate=False`; see `parse_leaf`.
_GLOBALS: dict[str, Any] = {
    "Integer": Integer,
    "Float": Float,
    "Rational": Rational,
    "Add": Add,
    "Mul": Mul,
    "Pow": Pow,
    "Eq": Eq,
    "Ne": Ne,
    "Lt": Lt,
    "Le": Le,
    "Gt": Gt,
    "Ge": Ge,
    # The one constant a leaf may name (D59). `ANGLE_VALUE` is dispatched by the
    # verifier and its answers are almost always multiples of pi, so without it
    # a whole claim kind could be checked but never *written*: the emission probe
    # found `pi/2` refused as an undeclared name. `E` and `I` stay out --- a
    # model writing `I` for an identity matrix or an index would silently get the
    # imaginary unit, which is the collision this namespace is closed against,
    # and neither is an answer any exercise here asks for.
    "pi": pi,
    **_ALLOWED_FUNCTIONS,
    "__builtins__": {},
}

# Enumerated, not blacklisted: anything not named here is refused.
_ALLOWED_NODES: frozenset[type[ast.AST]] = frozenset(
    {
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Name,
        ast.Load,
        ast.Constant,
        ast.Call,
        # Arithmetic only. No BitAnd/BitOr/BitXor: they are not arithmetic in
        # this domain and `^` in particular is the silent power/xor trap.
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.Pow,
        ast.USub,
        ast.UAdd,
        # Permitted so that the guards, not the tokeniser, report a leaf that
        # holds a tuple or a relation --- the diagnostic belongs to the guard.
        ast.Tuple,
        ast.Compare,
        ast.Eq,
        ast.NotEq,
        ast.Lt,
        ast.LtE,
        ast.Gt,
        ast.GtE,
    }
)


def _reject_xor(text: str) -> None:
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError:
        return  # the whitelist pass reports the syntax error with better context
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitXor):
            raise LeafParseError(
                "'^' is exclusive-or in this syntax, not exponentiation: '2^3' would "
                "evaluate to 1. Write '**' instead.",
                leaf=text,
            )


def _check_nodes(text: str) -> None:
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise LeafParseError(
            f"leaf is not a syntactically valid expression: {exc}", leaf=text
        ) from exc
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            callee = node.func
            if not isinstance(callee, ast.Name) or callee.id not in _ALLOWED_FUNCTIONS:
                name = getattr(callee, "id", type(callee).__name__)
                raise LeafParseError(
                    f"a leaf may only call {sorted(_ALLOWED_FUNCTIONS)}, not {name!r}. "
                    "Calls are permitted solely so that a norm or an angle can state "
                    "its own answer",
                    leaf=text,
                )
            if node.keywords:
                raise LeafParseError(
                    "a leaf calls these functions positionally; keyword arguments are "
                    "not part of the claim vocabulary",
                    leaf=text,
                )
        if type(node) not in _ALLOWED_NODES:
            raise LeafParseError(
                f"leaf uses {type(node).__name__}, which is not permitted in a claim leaf. "
                "Leaves are arithmetic over declared symbols: no attribute access, "
                "indexing, calls, comprehensions or conditionals.",
                leaf=text,
            )
        if isinstance(node, ast.Constant) and not isinstance(node.value, int | float):
            raise LeafParseError(
                f"leaf holds a {type(node.value).__name__} literal; only numbers are "
                "permitted (a boolean or a string is a claim-level value, not a leaf).",
                leaf=text,
            )


def _alias_keywords(text: str, namespace: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """Rename a declared name that is a Python keyword, so the leaf can be read (D135).

    The leaf syntax is Python's, where `lambda` is a keyword, and `lambda` is the
    name a model gives an eigenvalue: `-1 - lambda` was not even syntax, and every
    claim declaring it abstained as unparseable --- 78 of Qwen's claims in the
    RQ5 runs, 21 of Llama's. The declaration was legal and the leaf was not,
    which is a hole in the grammar, not a defect of the claim. Each such name is
    replaced, as a whole word, by an alias bound to the SAME declared symbol:
    the expression keeps the symbol `lambda`, and nothing downstream changes.
    """
    names = dict(namespace)
    for name in [n for n in namespace if keyword.iskeyword(n)]:
        alias = f"{name}_declared_"
        while alias in names:
            alias += "_"
        names[alias] = namespace[name]
        text = re.sub(rf"(?<![\w.]){re.escape(name)}(?!\w)", alias, text)
    return text, names


def parse_leaf(text: str, table: SymbolTable) -> Basic:
    """Read one leaf against ``table``, or raise ``LeafParseError``.

    The result is not yet trustworthy --- it still has to pass the guards in
    ``verification.guards``. This function establishes only that the text was
    readable at all and used nothing undeclared.
    """
    stripped = text.strip()
    if not stripped:
        raise LeafParseError("leaf is empty", leaf=text)

    stripped, namespace = _alias_keywords(stripped, table.namespace())
    _reject_xor(stripped)
    _check_nodes(stripped)

    try:
        result = parse_expr(
            stripped,
            local_dict=namespace,
            global_dict=_GLOBALS,
            transformations=_TRANSFORMATIONS,
            # The parser reads; it does not compute. With `evaluate=True` a leaf
            # of `9**9**9` is evaluated during parsing, which hangs the process
            # -- and a SIGALRM bound would not save it, because the work happens
            # inside CPython's integer power, where signals are not delivered
            # until it returns. Leaving the tree unevaluated moves every
            # computation behind the bounded simplification in `numeric`, where
            # an overrun becomes ABSTAINED/TIMEOUT instead of a hung run.
            evaluate=False,
        )
    except NameError as exc:
        # The closed namespace firing: this is defence 1, and it is the common
        # case for an operator name that a LaTeX parser would have silently
        # turned into a product of letters.
        raise LeafParseError(
            f"leaf uses an undeclared name ({exc}). Every symbol a claim uses must be "
            f"declared; declared here: {sorted(table.declared_names())}",
            leaf=text,
        ) from exc
    except LeafParseError:
        raise
    except Exception as exc:
        # Any parser failure is an abstention, never an error about the maths.
        raise LeafParseError(
            f"leaf could not be parsed: {type(exc).__name__}: {exc}", leaf=text
        ) from exc

    if isinstance(result, Relational):
        # With `evaluate=False` a comparison survives as a relation instead of
        # collapsing to a Python bool, so it is refused here by name.
        raise LeafParseError(
            "leaf holds a relation: a leaf must be a single expression, not a "
            "comparison. Relations are claim-level structure, not operands",
            leaf=text,
        )
    if not isinstance(result, Basic):
        # `(1, 2)` yields a Python tuple, `x == 1` a Python bool. Both are shapes
        # the guards report on, but they are not SymPy objects at all.
        raise LeafParseError(
            f"leaf parsed to {type(result).__name__}, not a symbolic expression: a leaf "
            "must be a single expression, not a tuple or a comparison",
            leaf=text,
        )
    return result


def parse_matrix(rows: Sequence[Sequence[str]], table: SymbolTable) -> ImmutableMatrix:
    """Assemble a matrix literal from a grid of leaves.

    This is how a matrix reaches the CAS: as structure the grammar states, with
    every entry an independently parsed leaf. Nothing here has to recognise a
    matrix *environment*, which is what a LaTeX parser gets wrong --- 232 spans
    lost their matrix entirely while still parsing (D14).

    Raggedness is refused rather than padded. A row of the wrong length means the
    generator lost track of the shape, and a silently padded matrix would be
    compared successfully against the wrong thing.
    """
    if not rows:
        raise LeafParseError("a matrix literal has at least one row", leaf="[]")
    widths = {len(row) for row in rows}
    if len(widths) != 1:
        raise LeafParseError(
            f"matrix rows have differing lengths {sorted(widths)}: a ragged grid is a "
            "lost shape, not a matrix",
            leaf=repr(rows),
        )
    if widths == {0}:
        raise LeafParseError("a matrix literal has at least one column", leaf=repr(rows))

    entries: list[list[Basic]] = []
    for i, row in enumerate(rows):
        parsed_row: list[Basic] = []
        for j, cell in enumerate(row):
            entry = parse_leaf(cell, table)
            if isinstance(entry, MatrixBase | MatrixExpr):
                raise LeafParseError(
                    f"entry ({i}, {j}) parsed to a matrix; entries are scalars, and a "
                    "nested matrix is a block structure the grammar does not declare",
                    leaf=cell,
                )
            parsed_row.append(entry)
        entries.append(parsed_row)
    # Immutable, for two reasons. SymPy's mutable `Matrix` is **not** a `Basic`
    # subclass, so it fails every `isinstance(expr, Basic)` check downstream ---
    # including the guards' own refusal of non-symbolic input. And a claim is an
    # artefact nobody should be able to edit in place, which is the same reason
    # every model in `types` is frozen.
    return ImmutableMatrix(entries)
