"""Routing a claim to the check that decides it.

Deliberately the dullest module in the package. Every decision worth making was
made in the checks; this reads ``kind``, resolves the operands the envelope
declared, and calls one function. Nothing here computes, compares or interprets,
because a router that reasons is a second place for the semantics to live.

Three refusals, in order, and all of them abstain rather than deciding:

* the **kind has no handler** --- ``UNSUPPORTED_CLAIM_KIND``. A partial verifier
  is meant to be visible in the abstention breakdown, not silently absent
  (D15), and ``supported_claim_kinds`` lets a caller ask in advance;
* the **claim cannot be read** --- ``UNPARSEABLE``. A claim that does not resolve
  is not a claim that is false (D2);
* an operand is **parametric** where the answer would depend on the parameter ---
  ``UNDECIDABLE`` (D17).

The three budgets --- tolerance, time, matrix size --- are threaded through from
the caller rather than defaulted here, so that the value that produced a result
is the one a run manifest records (D16).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

from sympy import Basic, Matrix, Symbol
from sympy.matrices.matrixbase import MatrixBase

from linalg_rag.types import AbstentionReason, ClaimKind, VerificationOutcome
from linalg_rag.verification.eigen import (
    check_characteristic_polynomial,
    check_diagonalisability,
    check_eigenvalues,
    check_eigenvectors,
)
from linalg_rag.verification.equations import check_equation_equivalence
from linalg_rag.verification.geometry import (
    AffineSubspace,
    ConicType,
    RelativePosition,
    check_conic_canonical_form,
    check_conic_type,
    check_distance_value,
    check_point_incidence,
    check_relative_position,
    check_same_object,
    intersection,
)
from linalg_rag.verification.matrices import (
    check_determinant,
    check_inverse,
    check_invertibility,
    check_linear_map_matrix,
    check_row_equivalence,
    check_trace,
)
from linalg_rag.verification.numeric import compare_matrices, compare_scalars
from linalg_rag.verification.orthogonality import (
    BilinearForm,
    check_angle_value,
    check_inner_product_value,
    check_norm_value,
    check_orthogonal_set,
)
from linalg_rag.verification.parameters import check_parameter_values
from linalg_rag.verification.schema import (
    ClaimEnvelope,
    ClaimError,
    resolve_matrix,
    resolve_object,
    resolve_scalar,
    resolve_subspace,
    resolve_vector,
    resolve_vectors,
)
from linalg_rag.verification.subspaces import (
    ParametricError,
    Subspace,
    check_dimension,
    check_independence,
    check_is_basis,
    check_membership,
    check_spans,
    check_subspace_equality,
)
from linalg_rag.verification.symbols import SymbolTable
from linalg_rag.verification.systems import check_nullity, check_rank, check_solution_set
from linalg_rag.verification.verdicts import Verdict, abstained, errored, refuted, verified

__all__ = ["Budgets", "supported_claim_kinds", "verify_claim", "verify_claims"]


class Budgets:
    """The three declared parameters, carried together.

    Grouped so a caller cannot pass two of the three and silently take a default
    for the last --- there are no defaults, and D16 says why.
    """

    def __init__(self, *, tolerance: float | None, seconds: float, max_entries: int) -> None:
        if seconds <= 0:
            raise ValueError(f"the time budget must be positive, got {seconds!r}")
        if max_entries < 1:
            raise ValueError(f"max_entries must be at least 1, got {max_entries!r}")
        if tolerance is not None and tolerance < 0:
            raise ValueError(f"tolerance must be non-negative, got {tolerance!r}")
        self.tolerance = tolerance
        self.seconds = seconds
        self.max_entries = max_entries


Handler = Callable[[ClaimEnvelope, SymbolTable, Budgets], Verdict]


def _as_affine(value: object) -> AffineSubspace:
    assert isinstance(value, AffineSubspace)
    return value


def _as_subspace(value: object) -> Subspace:
    assert isinstance(value, Subspace)
    return value


def _matrix(spec: object, table: SymbolTable) -> MatrixBase:
    return Matrix(resolve_matrix(spec, table))  # type: ignore[arg-type]


def _vector(spec: object, table: SymbolTable) -> MatrixBase:
    return Matrix(resolve_vector(spec, table))  # type: ignore[arg-type]


def _vectors(specs: object, table: SymbolTable) -> list[MatrixBase]:
    return [Matrix(v) for v in resolve_vectors(specs, table)]  # type: ignore[arg-type]


def _form(spec: object, table: SymbolTable) -> BilinearForm:
    try:
        return BilinearForm(_matrix(spec, table))
    except ValueError as exc:
        raise ClaimError(f"the declared bilinear form is unusable: {exc}") from exc


def _label(value: object, enum: type[RelativePosition] | type[ConicType]) -> object:
    try:
        return enum(value)  # type: ignore[arg-type]
    except ValueError as exc:
        allowed = sorted(member.value for member in enum)
        raise ClaimError(f"{value!r} is not one of {allowed}") from exc


# ---------------------------------------------------------------------------
# Handlers --- one line of routing each, no logic
# ---------------------------------------------------------------------------


def _invert(verdict: Verdict, subject: str) -> Verdict:
    """A verdict about equality, read as a verdict about inequality (D68).

    Only the two decided outcomes flip. An abstention stays an abstention --- if
    the CAS could not decide whether they are equal it cannot decide whether they
    differ --- and an error stays an error, because a fault in the instrument is
    not evidence about the claim.
    """
    if verdict.outcome is VerificationOutcome.VERIFIED:
        return refuted(f"{subject} equal, against a claim that they differ")
    if verdict.outcome is VerificationOutcome.REFUTED:
        return verified(f"{subject} not equal, as claimed")
    return verdict


def _equality(claim: ClaimEnvelope, table: SymbolTable, budgets: Budgets) -> Verdict:
    """Two scalars equal --- or, when the claim says so, *not* equal (D68).

    A reductio is an ordinary move in these solutions: deriving `0 = 3` is how a
    system is shown inconsistent, and the step is correct precisely *because* the
    equality fails. Read as an assertion of equality it made the CAS refute a
    sound derivation --- a false negative arriving through the vocabulary rather
    than through a wrong check, which is the fourth time that shape has appeared
    (D57, D59, D61, D66).
    """
    assert claim.scalar is not None and claim.second_scalar is not None
    verdict = compare_scalars(
        resolve_scalar(claim.scalar, table),
        resolve_scalar(claim.second_scalar, table),
        tolerance=budgets.tolerance,
        seconds=budgets.seconds,
    )
    return _invert(verdict, "the two scalars are") if claim.truth is False else verdict


def _row_equivalence(claim: ClaimEnvelope, table: SymbolTable, budgets: Budgets) -> Verdict:
    return check_row_equivalence(
        _matrix(claim.matrix, table),
        claimed=_matrix(claim.second_matrix, table),
        seconds=budgets.seconds,
    )


def _matrix_equality(claim: ClaimEnvelope, table: SymbolTable, budgets: Budgets) -> Verdict:
    """Two matrices equal, with no attempt to guess when the kind is wrong.

    **A detection was written here and withdrawn** (D68), because it was unsound
    and not merely imperfect. D66 gave elimination its own kind and the residue
    is small --- 5 of these against 37 `ROW_EQUIVALENCE` in the first 38 GAL
    items, where it had been 6 refuted out of 7 --- so the idea was to catch the
    leftovers by noticing that the two matrices were unequal but row-equivalent,
    and abstain rather than refute.

    It cannot work. **Every invertible n x n matrix reduces to the identity**, so
    any two of them are row-equivalent and the rule would have suppressed every
    genuine refutation between invertible matrices --- hiding real errors, which
    is the worst outcome available here. More generally, any row-equivalent B is
    reachable from A by row operations, so "mislabelled reduction" and "false
    equality between row-equivalent matrices" are **indistinguishable from the
    matrices alone**: the intent is not recoverable from the claim.

    So the residue stays visible as refutations, and `claims_gal.csv` (D65) is
    what lets analysis identify it.
    """
    return compare_matrices(
        _matrix(claim.matrix, table),
        _matrix(claim.second_matrix, table),
        tolerance=budgets.tolerance,
        seconds=budgets.seconds,
        max_entries=budgets.max_entries,
    )


def _determinant(claim: ClaimEnvelope, table: SymbolTable, budgets: Budgets) -> Verdict:
    assert claim.scalar is not None
    return check_determinant(
        _matrix(claim.matrix, table),
        claimed=resolve_scalar(claim.scalar, table),
        tolerance=budgets.tolerance,
        seconds=budgets.seconds,
    )


def _trace(claim: ClaimEnvelope, table: SymbolTable, budgets: Budgets) -> Verdict:
    assert claim.scalar is not None
    return check_trace(
        _matrix(claim.matrix, table),
        claimed=resolve_scalar(claim.scalar, table),
        tolerance=budgets.tolerance,
        seconds=budgets.seconds,
    )


def _rank(claim: ClaimEnvelope, table: SymbolTable, budgets: Budgets) -> Verdict:
    assert claim.integer is not None
    return check_rank(_matrix(claim.matrix, table), claimed=claim.integer, seconds=budgets.seconds)


def _nullity(claim: ClaimEnvelope, table: SymbolTable, budgets: Budgets) -> Verdict:
    assert claim.integer is not None
    return check_nullity(
        _matrix(claim.matrix, table), claimed=claim.integer, seconds=budgets.seconds
    )


def _dimension(claim: ClaimEnvelope, table: SymbolTable, budgets: Budgets) -> Verdict:
    assert claim.subspace is not None and claim.integer is not None
    return check_dimension(
        _as_subspace(resolve_subspace(claim.subspace, table)),
        claimed=claim.integer,
        seconds=budgets.seconds,
    )


def _char_poly(claim: ClaimEnvelope, table: SymbolTable, budgets: Budgets) -> Verdict:
    assert claim.scalar is not None
    polynomial = resolve_scalar(claim.scalar, table)
    variables = sorted(polynomial.free_symbols, key=str)
    if len(variables) != 1:
        raise ClaimError(
            "a characteristic polynomial is written in exactly one declared variable; "
            f"this one uses {[str(v) for v in variables]}"
        )
    return check_characteristic_polynomial(
        _matrix(claim.matrix, table),
        claimed=polynomial,
        variable=variables[0],
        tolerance=budgets.tolerance,
        seconds=budgets.seconds,
    )


def _eigenvalues(claim: ClaimEnvelope, table: SymbolTable, budgets: Budgets) -> Verdict:
    assert claim.eigenvalues is not None
    pairs: list[tuple[Basic, int]] = [
        (resolve_scalar(entry.value, table), entry.multiplicity) for entry in claim.eigenvalues
    ]
    return check_eigenvalues(
        _matrix(claim.matrix, table),
        claimed=pairs,
        field=claim.field,
        seconds=budgets.seconds,
    )


def _matrix_inverse(claim: ClaimEnvelope, table: SymbolTable, budgets: Budgets) -> Verdict:
    return check_inverse(
        _matrix(claim.matrix, table),
        claimed=_matrix(claim.second_matrix, table),
        tolerance=budgets.tolerance,
        seconds=budgets.seconds,
        max_entries=budgets.max_entries,
    )


def _inner_product(claim: ClaimEnvelope, table: SymbolTable, budgets: Budgets) -> Verdict:
    assert claim.scalar is not None
    vectors = _vectors(claim.vectors, table)
    if len(vectors) != 2:
        raise ClaimError(f"an inner product takes exactly two vectors, got {len(vectors)}")
    return check_inner_product_value(
        vectors[0],
        vectors[1],
        _form(claim.form, table),
        claimed=resolve_scalar(claim.scalar, table),
        tolerance=budgets.tolerance,
        seconds=budgets.seconds,
    )


def _norm(claim: ClaimEnvelope, table: SymbolTable, budgets: Budgets) -> Verdict:
    assert claim.scalar is not None
    return check_norm_value(
        _vector(claim.vector, table),
        _form(claim.form, table),
        claimed=resolve_scalar(claim.scalar, table),
        tolerance=budgets.tolerance,
        seconds=budgets.seconds,
    )


def _angle(claim: ClaimEnvelope, table: SymbolTable, budgets: Budgets) -> Verdict:
    assert claim.scalar is not None
    vectors = _vectors(claim.vectors, table)
    if len(vectors) != 2:
        raise ClaimError(f"an angle is between exactly two vectors, got {len(vectors)}")
    return check_angle_value(
        vectors[0],
        vectors[1],
        _form(claim.form, table),
        claimed=resolve_scalar(claim.scalar, table),
        as_cosine=claim.scalar_is == "cosine",
        tolerance=budgets.tolerance,
        seconds=budgets.seconds,
    )


def _distance(claim: ClaimEnvelope, table: SymbolTable, budgets: Budgets) -> Verdict:
    assert claim.object is not None and claim.second_object is not None
    assert claim.scalar is not None
    return check_distance_value(
        _as_affine(resolve_object(claim.object, table)),
        _as_affine(resolve_object(claim.second_object, table)),
        _form(claim.form, table),
        claimed=resolve_scalar(claim.scalar, table),
        tolerance=budgets.tolerance,
        seconds=budgets.seconds,
    )


def _map_matrix(claim: ClaimEnvelope, table: SymbolTable, budgets: Budgets) -> Verdict:
    domain = _vectors(claim.vectors, table)
    codomain = _vectors(claim.second_vectors, table)
    if not domain or not codomain:
        raise ClaimError("both bases must list at least one vector")
    return check_linear_map_matrix(
        _matrix(claim.matrix, table),
        domain_basis=Matrix.hstack(*domain),
        codomain_basis=Matrix.hstack(*codomain),
        claimed=_matrix(claim.second_matrix, table),
        tolerance=budgets.tolerance,
        seconds=budgets.seconds,
        max_entries=budgets.max_entries,
    )


def _independence(claim: ClaimEnvelope, table: SymbolTable, budgets: Budgets) -> Verdict:
    assert claim.truth is not None
    return check_independence(
        _vectors(claim.vectors, table),
        claimed_independent=claim.truth,
        seconds=budgets.seconds,
    )


def _basis(claim: ClaimEnvelope, table: SymbolTable, budgets: Budgets) -> Verdict:
    assert claim.subspace is not None
    return check_is_basis(
        _vectors(claim.vectors, table),
        _as_subspace(resolve_subspace(claim.subspace, table)),
        seconds=budgets.seconds,
    )


def _spans(claim: ClaimEnvelope, table: SymbolTable, budgets: Budgets) -> Verdict:
    assert claim.subspace is not None
    return check_spans(
        _vectors(claim.vectors, table),
        _as_subspace(resolve_subspace(claim.subspace, table)),
        seconds=budgets.seconds,
    )


def _subspace_equality(claim: ClaimEnvelope, table: SymbolTable, budgets: Budgets) -> Verdict:
    assert claim.subspace is not None and claim.second_subspace is not None
    return check_subspace_equality(
        _as_subspace(resolve_subspace(claim.subspace, table)),
        _as_subspace(resolve_subspace(claim.second_subspace, table)),
        seconds=budgets.seconds,
    )


def _membership(claim: ClaimEnvelope, table: SymbolTable, budgets: Budgets) -> Verdict:
    assert claim.subspace is not None and claim.truth is not None
    return check_membership(
        _vector(claim.vector, table),
        _as_subspace(resolve_subspace(claim.subspace, table)),
        claimed=claim.truth,
        seconds=budgets.seconds,
    )


def _invertibility(claim: ClaimEnvelope, table: SymbolTable, budgets: Budgets) -> Verdict:
    assert claim.truth is not None
    return check_invertibility(
        _matrix(claim.matrix, table), claimed=claim.truth, seconds=budgets.seconds
    )


def _diagonalisability(claim: ClaimEnvelope, table: SymbolTable, budgets: Budgets) -> Verdict:
    assert claim.truth is not None
    return check_diagonalisability(
        _matrix(claim.matrix, table),
        claimed=claim.truth,
        field=claim.field,
        seconds=budgets.seconds,
    )


def _eigenvectors(claim: ClaimEnvelope, table: SymbolTable, budgets: Budgets) -> Verdict:
    assert claim.scalar is not None
    return check_eigenvectors(
        _matrix(claim.matrix, table),
        resolve_scalar(claim.scalar, table),
        _vectors(claim.vectors, table),
        seconds=budgets.seconds,
    )


def _orthogonal_set(claim: ClaimEnvelope, table: SymbolTable, budgets: Budgets) -> Verdict:
    assert claim.truth is not None
    return check_orthogonal_set(
        _vectors(claim.vectors, table),
        _form(claim.form, table),
        claimed_orthonormal=claim.truth,
        seconds=budgets.seconds,
    )


def _equation_equivalence(claim: ClaimEnvelope, table: SymbolTable, budgets: Budgets) -> Verdict:
    assert claim.equations is not None
    if len(claim.equations) != 2:
        return abstained(
            AbstentionReason.UNPARSEABLE,
            f"equation_equivalence relates exactly two equations and this claim "
            f"carries {len(claim.equations)}",
        )
    first, second = (
        (resolve_scalar(pair[0], table), resolve_scalar(pair[1], table)) for pair in claim.equations
    )
    return check_equation_equivalence(
        first, second, table.scalar_symbols(), seconds=budgets.seconds
    )


def _solution_set(claim: ClaimEnvelope, table: SymbolTable, budgets: Budgets) -> Verdict:
    assert claim.solution is not None
    spec = claim.solution
    return check_solution_set(
        _matrix(claim.matrix, table),
        _vector(claim.vector, table),
        claimed_consistent=spec.is_consistent,
        particular=_vector(spec.particular, table) if spec.particular is not None else None,
        homogeneous=_vectors(spec.homogeneous, table),
        homogeneous_is_basis=spec.homogeneous_is_basis,
        seconds=budgets.seconds,
    )


def _same_object(claim: ClaimEnvelope, table: SymbolTable, budgets: Budgets) -> Verdict:
    assert claim.object is not None and claim.second_object is not None
    return check_same_object(
        _as_affine(resolve_object(claim.object, table)),
        _as_affine(resolve_object(claim.second_object, table)),
        seconds=budgets.seconds,
    )


def _incidence(claim: ClaimEnvelope, table: SymbolTable, budgets: Budgets) -> Verdict:
    assert claim.object is not None and claim.truth is not None
    return check_point_incidence(
        _vector(claim.vector, table),
        _as_affine(resolve_object(claim.object, table)),
        claimed_on=claim.truth,
        seconds=budgets.seconds,
    )


def _relative_position(claim: ClaimEnvelope, table: SymbolTable, budgets: Budgets) -> Verdict:
    assert claim.object is not None and claim.second_object is not None
    position = _label(claim.label, RelativePosition)
    return check_relative_position(
        _as_affine(resolve_object(claim.object, table)),
        _as_affine(resolve_object(claim.second_object, table)),
        claimed=position,  # type: ignore[arg-type]
        seconds=budgets.seconds,
    )


def _intersection(claim: ClaimEnvelope, table: SymbolTable, budgets: Budgets) -> Verdict:
    assert claim.object is not None and claim.second_object is not None
    assert claim.subspace is not None
    first = _as_affine(resolve_object(claim.object, table))
    second = _as_affine(resolve_object(claim.second_object, table))
    meeting = intersection(first, second, seconds=budgets.seconds)
    claimed = _as_subspace(resolve_subspace(claim.subspace, table))
    if meeting is None:
        return errored(
            "the two objects do not meet, so there is no intersection to compare against. "
            "Claim that they are parallel or skew instead"
        )
    return check_subspace_equality(meeting.direction, claimed, seconds=budgets.seconds)


def _conic(claim: ClaimEnvelope, table: SymbolTable, budgets: Budgets) -> Verdict:
    assert claim.coefficients is not None
    kind = _label(claim.label, ConicType)
    coefficients = [resolve_scalar(text, table) for text in claim.coefficients]
    return check_conic_type(
        coefficients,
        claimed=kind,  # type: ignore[arg-type]
        seconds=budgets.seconds,
    )


def _sole_symbol(vanishing: Sequence[Basic]) -> Symbol | None:
    """The one symbol the conditions are written in, when there is only one.

    D57 refuses to guess which symbol a parametric question sweeps over, and its
    reason is exact: an expression may carry several, and picking one would
    decide the question being answered. With exactly one there is nothing to
    pick --- so this returns it, and returns `None` the moment a choice exists.
    """
    symbols = {symbol for expression in vanishing for symbol in expression.free_symbols}
    if len(symbols) != 1:
        return None
    (only,) = symbols
    return only if isinstance(only, Symbol) else None


def _parameter_values(claim: ClaimEnvelope, table: SymbolTable, budgets: Budgets) -> Verdict:
    assert claim.vanishing is not None and claim.parameter_set is not None
    vanishing = [resolve_scalar(text, table) for text in claim.vanishing]

    if claim.parameter is None:
        # Omitted. Measured, not hypothetical: the emission probe has seen this
        # model name the conditions and the values correctly and leave the
        # parameter out, in every run since the kind was documented.
        inferred = _sole_symbol(vanishing)
        if inferred is None:
            return abstained(
                AbstentionReason.UNPARSEABLE,
                "`parameter` is omitted and the conditions do not name exactly one symbol, "
                "so which value the question sweeps over is a choice this claim did not "
                "make and the verifier will not make for it (D57)",
            )
        return check_parameter_values(
            vanishing,
            parameter=inferred,
            claimed=[resolve_scalar(text, table) for text in claim.parameter_set],
            field=claim.field,
            seconds=budgets.seconds,
        )

    parameter = resolve_scalar(claim.parameter, table)
    if not isinstance(parameter, Symbol):
        # A parameter that resolved to a number or an expression is not
        # something to solve for, and solving anyway would raise inside SymPy
        # and surface as an ERROR --- which outranks ABSTAINED under D3 and
        # would govern the whole step for what is a malformed claim.
        return abstained(
            AbstentionReason.UNPARSEABLE,
            f"`parameter` must name a declared symbol; {claim.parameter!r} resolved to {parameter}",
        )
    return check_parameter_values(
        vanishing,
        parameter=parameter,
        claimed=[resolve_scalar(text, table) for text in claim.parameter_set],
        field=claim.field,
        seconds=budgets.seconds,
    )


def _conic_canonical(claim: ClaimEnvelope, table: SymbolTable, budgets: Budgets) -> Verdict:
    assert claim.coefficients is not None and claim.second_coefficients is not None
    return check_conic_canonical_form(
        [resolve_scalar(text, table) for text in claim.coefficients],
        claimed=[resolve_scalar(text, table) for text in claim.second_coefficients],
        seconds=budgets.seconds,
    )


HANDLERS: Mapping[ClaimKind, Handler] = {
    ClaimKind.EQUALITY: _equality,
    ClaimKind.MATRIX_EQUALITY: _matrix_equality,
    ClaimKind.ROW_EQUIVALENCE: _row_equivalence,
    ClaimKind.DETERMINANT_VALUE: _determinant,
    ClaimKind.TRACE_VALUE: _trace,
    ClaimKind.RANK: _rank,
    ClaimKind.NULLITY: _nullity,
    ClaimKind.DIMENSION: _dimension,
    ClaimKind.CHARACTERISTIC_POLYNOMIAL: _char_poly,
    ClaimKind.EIGENVALUES: _eigenvalues,
    ClaimKind.MATRIX_INVERSE: _matrix_inverse,
    ClaimKind.INNER_PRODUCT_VALUE: _inner_product,
    ClaimKind.NORM_VALUE: _norm,
    ClaimKind.ANGLE_VALUE: _angle,
    ClaimKind.LINEAR_MAP_MATRIX: _map_matrix,
    ClaimKind.DISTANCE_VALUE: _distance,
    ClaimKind.LINEAR_INDEPENDENCE: _independence,
    ClaimKind.BASIS: _basis,
    ClaimKind.SPANS: _spans,
    ClaimKind.SUBSPACE_EQUALITY: _subspace_equality,
    ClaimKind.MEMBERSHIP: _membership,
    ClaimKind.INVERTIBILITY: _invertibility,
    ClaimKind.DIAGONALISABILITY: _diagonalisability,
    ClaimKind.EIGENVECTORS: _eigenvectors,
    ClaimKind.ORTHOGONAL_SET: _orthogonal_set,
    ClaimKind.EQUATION_EQUIVALENCE: _equation_equivalence,
    ClaimKind.SOLUTION_SET: _solution_set,
    ClaimKind.LINE_EQUATION: _same_object,
    ClaimKind.PLANE_EQUATION: _same_object,
    ClaimKind.POINT_INCIDENCE: _incidence,
    ClaimKind.RELATIVE_POSITION: _relative_position,
    ClaimKind.INTERSECTION: _intersection,
    ClaimKind.CONIC_CLASSIFICATION: _conic,
    ClaimKind.PARAMETER_VALUES: _parameter_values,
    ClaimKind.CONIC_CANONICAL_FORM: _conic_canonical,
}


def supported_claim_kinds() -> frozenset[ClaimKind]:
    """The kinds this dispatch can decide.

    Exposed so the harness and the agent can tell an unsupported kind from a
    refuted one *before* invoking, which is what
    ``protocols.VerificationTool`` requires.
    """
    return frozenset(HANDLERS)


def verify_claim(claim: ClaimEnvelope, budgets: Budgets) -> Verdict:
    """Decide one claim, or abstain with a reason."""
    handler = HANDLERS.get(claim.kind)
    if handler is None:
        return abstained(
            AbstentionReason.UNSUPPORTED_CLAIM_KIND,
            f"no check is registered for {claim.kind.value}; the claim may be perfectly "
            "correct and is simply outside what this instrument decides",
        )
    try:
        table = claim.symbol_table()
        return handler(claim, table, budgets)
    except ClaimError as exc:
        return abstained(AbstentionReason.UNPARSEABLE, str(exc))
    except ParametricError as exc:
        # Raised by a resolver rather than inside a check: a kernel or an image
        # cannot even be built from a parametric matrix (D17).
        return abstained(AbstentionReason.UNDECIDABLE, str(exc))
    except Exception as exc:
        return errored(f"the dispatch failed on {claim.kind.value}: {type(exc).__name__}: {exc}")


def verify_claims(claims: Sequence[ClaimEnvelope], budgets: Budgets) -> tuple[Verdict, ...]:
    """Decide several claims. Each stands alone; nothing is combined here.

    Combining is ``types.worst_outcome``'s job and belongs to the step, not to
    the router (D3).
    """
    return tuple(verify_claim(claim, budgets) for claim in claims)
