"""Do two methods reach the same answer? Asked of SymPy, and only where the question makes sense.

Two solutions of one question, each ending in a final step whose claims the
generator formalised. Their answers are compared **only when they are the same
kind of object about the same data**, and otherwise the comparison says it
could not be made: a rank against a determinant, or the rank of A against the
rank of the augmented matrix, would be a guess dressed as a check.

**What is comparable.** A claim kind that appears exactly once in each final
step (two `rank` claims in one step are two different ranks, and pairing them
would be positional), whose answer operand (`ANSWER_OPERAND`) is one this module
reads, and --- for the kinds that state a property of a matrix --- whose
`matrix` is the same matrix in both. Parametric answers must name the same
symbols: `k` in one and `h` in the other are two different questions as far as
SymPy can tell, so the pair is not compared rather than reported as different.

**Zero is asked, never assumed** (D33): `decide_zero` and `decide_zero_matrix`,
tri-state. An undecided difference is reported as undecided, never as agreement
or disagreement. Nothing here is a verdict on either method: each still carries
its own CAS and judge readings; this says only whether their answers coincide.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from sympy import Basic, ImmutableMatrix

from linalg_rag.types import ClaimKind
from linalg_rag.verification.numeric import decide_zero, decide_zero_matrix
from linalg_rag.verification.schema import (
    ANSWER_OPERAND,
    ClaimEnvelope,
    ClaimError,
    Operand,
    resolve_matrix,
    resolve_scalar,
)

__all__ = ["compare_finals"]

Agreement = Literal["agree", "disagree", "undecided", "not_comparable"]

#: Seconds per difference, the CAS budget the RQ3 config fixed (D34).
SECONDS = 10.0

#: Kinds whose answer is a property of `matrix`: compared only on the same matrix.
_ABOUT_A_MATRIX = frozenset(
    {
        ClaimKind.RANK,
        ClaimKind.NULLITY,
        ClaimKind.DETERMINANT_VALUE,
        ClaimKind.TRACE_VALUE,
        ClaimKind.INVERTIBILITY,
        ClaimKind.DIAGONALISABILITY,
        ClaimKind.MATRIX_INVERSE,
    }
)

#: The answer operands read here. Everything else (vectors, subspaces, solution
#: sets, eigenvalue multisets, equations of lines) is said to be not comparable.
_READ = frozenset(
    {
        Operand.INTEGER,
        Operand.SCALAR,
        Operand.TRUTH,
        Operand.LABEL,
        Operand.SECOND_MATRIX,
        Operand.PARAMETER_SET,
    }
)

#: Generic or ambiguous kinds: an `equality` can equate anything to anything, a
#: characteristic polynomial depends on what its variable is called, a dimension
#: on which subspace it measures. Not compared.
_NOT_COMPARED = frozenset(
    {
        ClaimKind.EQUALITY,
        ClaimKind.MATRIX_EQUALITY,
        ClaimKind.ROW_EQUIVALENCE,
        ClaimKind.CHARACTERISTIC_POLYNOMIAL,
        ClaimKind.DIMENSION,
        ClaimKind.ORTHOGONAL_SET,
        ClaimKind.MEMBERSHIP,
    }
)


def _envelope(claim: Mapping[str, Any]) -> ClaimEnvelope | None:
    try:
        return ClaimEnvelope.model_validate(json.loads(str(claim.get("expression") or "")))
    except (ValueError, TypeError):
        return None


def _by_kind(claims: Sequence[Mapping[str, Any]]) -> dict[ClaimKind, list[ClaimEnvelope]]:
    grouped: dict[ClaimKind, list[ClaimEnvelope]] = {}
    for claim in claims:
        envelope = _envelope(claim)
        if envelope is not None:
            grouped.setdefault(envelope.kind, []).append(envelope)
    return grouped


def _zero(difference: Basic) -> bool | None:
    if isinstance(difference, ImmutableMatrix):
        return decide_zero_matrix(difference, seconds=SECONDS)
    return decide_zero(difference, seconds=SECONDS)


def _same(a: Basic, b: Basic) -> bool | None:
    """Tri-state equality of two read values, asked as a difference."""
    if isinstance(a, ImmutableMatrix) != isinstance(b, ImmutableMatrix):
        return False
    if isinstance(a, ImmutableMatrix) and isinstance(b, ImmutableMatrix) and a.shape != b.shape:
        return False
    if not isinstance(a, ImmutableMatrix) and a.free_symbols != b.free_symbols:
        return None
    return _zero(a - b)


def _same_set(a: Sequence[Basic], b: Sequence[Basic]) -> bool | None:
    """Two finite sets of values, each element matched by a zero difference."""
    unknown = False
    for left, right in ((a, b), (b, a)):
        for value in left:
            found = [_same(value, other) for other in right]
            if True in found:
                continue
            if None in found:
                unknown = True
                continue
            return False
    return None if unknown else True


def _answer(envelope: ClaimEnvelope) -> Any:
    operand = ANSWER_OPERAND.get(envelope.kind)
    table = envelope.symbol_table()
    if operand is Operand.INTEGER:
        return envelope.integer
    if operand is Operand.TRUTH:
        return envelope.truth
    if operand is Operand.LABEL:
        return (envelope.label or "").strip().lower()
    if operand is Operand.SCALAR and envelope.scalar is not None:
        return resolve_scalar(envelope.scalar, table)
    if operand is Operand.SECOND_MATRIX and envelope.second_matrix is not None:
        return resolve_matrix(envelope.second_matrix, table)
    if operand is Operand.PARAMETER_SET and envelope.parameter_set is not None:
        return (envelope.parameter, [resolve_scalar(v, table) for v in envelope.parameter_set])
    return None


def _compare_pair(a: ClaimEnvelope, b: ClaimEnvelope) -> tuple[Agreement, str]:
    if a.kind in _ABOUT_A_MATRIX:
        if a.matrix is None or b.matrix is None:
            return "not_comparable", "one of the two does not say which matrix"
        same_matrix = _same(
            resolve_matrix(a.matrix, a.symbol_table()), resolve_matrix(b.matrix, b.symbol_table())
        )
        if same_matrix is not True:
            return "not_comparable", "the two answers are about different matrices"
    left, right = _answer(a), _answer(b)
    if left is None or right is None:
        return "not_comparable", "an answer the comparison does not read"
    operand = ANSWER_OPERAND.get(a.kind)
    if operand in (Operand.INTEGER, Operand.TRUTH, Operand.LABEL):
        return ("agree" if left == right else "disagree"), f"{left} / {right}"
    if operand is Operand.PARAMETER_SET:
        if left[0] != right[0]:
            return "not_comparable", "the two sweep different parameters"
        decided = _same_set(left[1], right[1])
    else:
        decided = _same(left, right)
    if decided is None:
        return "undecided", "SymPy could not decide whether the two answers coincide"
    return ("agree" if decided else "disagree"), f"{left} / {right}"


def compare_finals(
    first: Sequence[Mapping[str, Any]], second: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Compare the final claims of two methods; every pair the rule above admits.

    The overall outcome: `disagree` if any pair disagrees (at least one method is
    wrong), `agree` if every compared pair agrees, `undecided` if none disagrees
    and some could not be decided, `not_comparable` if no pair was admitted.
    """
    a, b = _by_kind(first), _by_kind(second)
    pairs = []
    for kind in sorted(set(a) & set(b), key=lambda k: k.value):
        if kind in _NOT_COMPARED or ANSWER_OPERAND.get(kind) not in _READ:
            continue
        if len(a[kind]) != 1 or len(b[kind]) != 1:
            continue
        try:
            outcome, detail = _compare_pair(a[kind][0], b[kind][0])
        except ClaimError as exc:
            outcome, detail = "not_comparable", str(exc)
        except Exception as exc:  # a budget overrun, or SymPy failing on a value
            outcome, detail = "undecided", f"{type(exc).__name__}: {exc}"
        pairs.append({"kind": kind.value, "outcome": outcome, "detail": detail})
    compared = [p["outcome"] for p in pairs if p["outcome"] != "not_comparable"]
    overall: Agreement
    if not compared:
        overall = "not_comparable"
    elif "disagree" in compared:
        overall = "disagree"
    elif "undecided" in compared:
        overall = "undecided"
    else:
        overall = "agree"
    return {"outcome": overall, "pairs": pairs}
