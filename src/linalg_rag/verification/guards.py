"""The four guards. Each one refuses a failure mode that was measured, not imagined.

A parse that raises is safe: it becomes ABSTAINED (D2). A parse that *succeeds*
with the wrong meaning becomes a VERIFIED or REFUTED that nothing backs, and
nothing downstream can detect it. These guards stand between the two, and each
corresponds to a defect counted while measuring ``parse_latex`` over the corpus
(D14):

``SYMBOL_CLOSURE``
    An operator name survived into the expression as a symbol --- 927 spans.
    ``\\det A`` read as ``A*det`` is the canonical case: four symbols where the
    notation means one determinant.

``RELATION_ARITY``
    Relations went missing --- 404 spans. ``\\lambda_1 = 2, \\lambda_2 = 3``
    parsed to the first equality alone, dropping the second without a word.

``PREMATURE_BOOLEAN``
    A relation collapsed to a constant --- 137 spans. ``AB \\neq BA`` evaluates
    to ``False`` when the symbols commute, so the CAS refutes a true statement.

``SHAPE_CONFORMITY``
    A matrix stopped being a matrix --- 232 spans.

Guards return violations rather than raising, because a claim may trip more than
one and the abstention record should name all of them. They never decide the
mathematics; they decide whether the *reading* is trustworthy enough to hand to
a decision procedure.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum

from sympy import Basic
from sympy.core.function import AppliedUndef
from sympy.core.relational import Relational
from sympy.logic.boolalg import BooleanAtom
from sympy.matrices.expressions.matexpr import MatrixExpr
from sympy.matrices.matrixbase import MatrixBase

from linalg_rag.types import AbstentionReason, FrozenModel
from linalg_rag.verification.symbols import SymbolTable

__all__ = [
    "ExpectedShape",
    "GuardName",
    "GuardViolation",
    "abstention_for",
    "check_premature_boolean",
    "check_relation_arity",
    "check_shape_conformity",
    "check_symbol_closure",
    "run_guards",
]


class GuardName(StrEnum):
    SYMBOL_CLOSURE = "symbol_closure"
    RELATION_ARITY = "relation_arity"
    PREMATURE_BOOLEAN = "premature_boolean"
    SHAPE_CONFORMITY = "shape_conformity"


class ExpectedShape(StrEnum):
    """What the claim field says this expression should be.

    ``VECTOR`` is separate from ``MATRIX`` even though a vector *is* a matrix
    with one row or one column. A claim field that wants a vector and receives a
    3x3 would otherwise pass the shape guard, and the mismatch would surface much
    later as an unhelpful dimension error inside a product --- or not at all.
    """

    SCALAR = "scalar"
    VECTOR = "vector"
    MATRIX = "matrix"
    ANY = "any"


class GuardViolation(FrozenModel):
    """One guard, fired, with enough detail to appear in an abstention record."""

    guard: GuardName
    detail: str


def _is_matrix(expr: Basic) -> bool:
    return isinstance(expr, MatrixBase | MatrixExpr)


def _not_symbolic(expr: object) -> GuardViolation | None:
    """Refuse anything that is not a SymPy object, before touching its API.

    The guards used to reach straight for ``free_symbols`` and ``atoms``, so a
    Python ``tuple``, ``int`` or ``None`` arriving here raised ``AttributeError``
    out of the guard --- an exception where a violation was expected, from the
    layer whose whole job is to make untrusted input safe to act on. Whatever
    produced a non-SymPy value has already gone wrong; the guards say so and let
    the caller abstain.
    """
    # `MatrixBase` is listed explicitly: SymPy's mutable `Matrix` is not a
    # `Basic` subclass, so checking `Basic` alone rejected every mutable matrix.
    if not isinstance(expr, Basic | MatrixBase):
        return GuardViolation(
            guard=GuardName.SHAPE_CONFORMITY,
            detail=(
                f"expected a symbolic expression, got {type(expr).__name__}. A leaf that "
                "parsed to a Python value is not something the CAS can decide about"
            ),
        )
    return None


def check_symbol_closure(expr: Basic, table: SymbolTable) -> GuardViolation | None:
    """Every free symbol was declared, and no undefined function appeared.

    The workhorse. With the leaf parser's closed namespace an undeclared name
    cannot normally survive, so a violation here means an expression reached the
    guards by some other route --- which is exactly when a check is worth having.
    """
    if (violation := _not_symbolic(expr)) is not None:
        return violation
    declared = table.declared_names()
    undeclared = sorted(str(s) for s in expr.free_symbols if str(s) not in declared)
    if undeclared:
        return GuardViolation(
            guard=GuardName.SYMBOL_CLOSURE,
            detail=(
                f"undeclared symbols {undeclared}; declared: {sorted(declared)}. "
                "An operator name read as a product of letters looks exactly like this."
            ),
        )
    applied = sorted({str(f.func) for f in expr.atoms(AppliedUndef)})
    if applied:
        return GuardViolation(
            guard=GuardName.SYMBOL_CLOSURE,
            detail=f"undefined functions applied: {applied}",
        )
    return None


def check_relation_arity(expr: Basic, *, expected: int) -> GuardViolation | None:
    """The expression holds exactly the number of relations the claim declares.

    A leaf declares zero: a leaf is a value, and a relation inside one means the
    generator put an assertion where an operand belongs.
    """
    if (violation := _not_symbolic(expr)) is not None:
        return violation
    # `atoms` includes the root, so a bare `Eq(x, 2)` counts as one.
    found = len(expr.atoms(Relational))
    if found != expected:
        return GuardViolation(
            guard=GuardName.RELATION_ARITY,
            detail=(
                f"expected {expected} relation(s), found {found}. A dropped relation is "
                "how a list of eigenvalue equalities silently becomes one equality."
            ),
        )
    return None


def check_premature_boolean(expr: Basic) -> GuardViolation | None:
    """The expression did not collapse to a constant truth value.

    ``Ne(A*B, B*A)`` is ``False`` for commutative symbols and stays symbolic for
    non-commutative ones. A Boolean arriving here means the reading, not the
    mathematics, decided the question.
    """
    if isinstance(expr, BooleanAtom | bool):
        return GuardViolation(
            guard=GuardName.PREMATURE_BOOLEAN,
            detail=(
                f"expression evaluated to the constant {expr!s} at construction. "
                "Commutative symbols standing in for matrices do this, and it refutes "
                "true statements about non-commuting products."
            ),
        )
    return None


def check_shape_conformity(expr: Basic, *, expected: ExpectedShape) -> GuardViolation | None:
    """What was parsed is the kind of object the claim field declares."""
    if (violation := _not_symbolic(expr)) is not None:
        return violation
    if expected is ExpectedShape.ANY:
        return None
    actual_matrix = _is_matrix(expr)

    if expected is ExpectedShape.SCALAR:
        if actual_matrix:
            return GuardViolation(
                guard=GuardName.SHAPE_CONFORMITY,
                detail=f"expected a scalar, parsed a matrix ({type(expr).__name__})",
            )
        return None

    if not actual_matrix:
        return GuardViolation(
            guard=GuardName.SHAPE_CONFORMITY,
            detail=f"expected a {expected.value}, parsed {type(expr).__name__}",
        )

    if expected is ExpectedShape.VECTOR:
        shape = getattr(expr, "shape", None)
        if shape is None or 1 not in shape:
            return GuardViolation(
                guard=GuardName.SHAPE_CONFORMITY,
                detail=(
                    f"expected a vector, parsed a matrix of shape {shape}. A vector has "
                    "one row or one column; orientation is pinned by the claim field, "
                    "not guessed here."
                ),
            )
    return None


def run_guards(
    expr: Basic,
    table: SymbolTable,
    *,
    expected_relations: int = 0,
    expected_shape: ExpectedShape = ExpectedShape.ANY,
) -> tuple[GuardViolation, ...]:
    """Run all four. Returns every violation, not just the first.

    An empty result does not mean the claim is true --- only that the reading is
    trustworthy enough to hand to a decision procedure.
    """
    violations = (
        check_premature_boolean(expr),
        check_symbol_closure(expr, table),
        check_relation_arity(expr, expected=expected_relations),
        check_shape_conformity(expr, expected=expected_shape),
    )
    return tuple(v for v in violations if v is not None)


def abstention_for(violations: Sequence[GuardViolation]) -> tuple[AbstentionReason, str]:
    """Turn violations into the reason and detail an ABSTAINED result carries.

    The guard names go in ``detail`` rather than into ``AbstentionReason``, so
    the abstention rate stays decomposable at reporting time without the enum
    growing a member per guard (D14).
    """
    if not violations:
        raise ValueError("abstention_for called with no violations")
    named = "; ".join(f"{v.guard.value}: {v.detail}" for v in violations)
    return AbstentionReason.UNPARSEABLE, named
