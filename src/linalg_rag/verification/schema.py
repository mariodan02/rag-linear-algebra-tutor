"""The claim envelope: what the generator writes, and how it becomes SymPy.

This is the form D14 decided on. The model does not write prose for a parser to
interpret; it fills in fields, and **the operator is one of them**. Everything
that made a LaTeX parser dangerous --- guessing that ``\\det`` is an operator,
that a comma separates two equations, that ``^`` means a power --- is gone
because nothing is being guessed.

Three layers, each refusing a different mistake:

1. **Structure** --- pydantic. A misspelled field name is refused by
   ``extra="forbid"`` rather than silently ignored, which is how a claim would
   otherwise arrive with its operand missing and be checked as if it had none.
2. **Shape per kind** --- ``REQUIRED_OPERANDS``. Each ``ClaimKind`` names exactly
   the operands it takes; anything missing or surplus is refused. A determinant
   claim carrying a subspace is not a determinant claim.
3. **Content** --- the leaf parser and the guards. Every scalar in here is text
   and goes through ``parse_leaf``, so the closed namespace and the AST whitelist
   apply to a claim exactly as they do to a bare expression.

**Resolution never guesses.** Anything it cannot turn into the object the kind
requires raises ``ClaimError``, which the caller turns into ABSTAINED. A claim
that does not parse is not a claim that is false (D2).
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import BeforeValidator, model_validator
from pydantic import Field as PydanticField
from sympy import Basic, ImmutableMatrix, Matrix

from linalg_rag.types import ClaimKind, FrozenModel
from linalg_rag.verification.guards import ExpectedShape, abstention_for, run_guards
from linalg_rag.verification.leaves import LeafParseError, parse_leaf, parse_matrix
from linalg_rag.verification.symbols import (
    AlgebraicField,
    SymbolDeclaration,
    SymbolTable,
    UnsupportedFieldError,
)

__all__ = [
    "ANSWER_OPERAND",
    "OPTIONAL_OPERANDS",
    "REQUIRED_OPERANDS",
    "ClaimEnvelope",
    "ClaimError",
    "LeafText",
    "ObjectSpec",
    "Operand",
    "SubspaceForm",
    "SubspaceSpec",
]


class ClaimError(Exception):
    """A claim could not be read into the objects its kind requires.

    Distinct from a claim being false. Callers map it to ABSTAINED with
    ``UNPARSEABLE``, never to REFUTED.
    """


# ---------------------------------------------------------------------------
# Operand specifications
# ---------------------------------------------------------------------------


def _leaf_text(value: object) -> object:
    """A leaf, accepting the one other JSON type that denotes the same value (D58).

    An integer is taken as its own decimal text: ``0`` and ``"0"`` are the same
    number, `parse_leaf` reads them into the same `Integer`, and refusing the
    first was refusing a correct claim over a notation --- which is what
    `ObjectSpec` already declines to do for parametric versus cartesian. The
    emission probe measured the cost: the model writes `"integer": 2` and
    ``"matrix": [["1","2"]]`` in one envelope, so it is being asked to change
    JSON convention halfway through a form, and the claims it lost that way were
    mathematically right.

    **Nothing here is inferred or repaired.** The operator is still a declared
    field (D14) and the value is unchanged; only its JSON type moved. That is
    what separates this from the repairs D48 forbids.

    Two types stay refused, and each for its own reason:

    * ``bool`` --- a subclass of ``int`` in Python, so it arrives here for free.
      ``True`` is not a number; it would become the symbol ``True`` and a claim
      would carry a truth value where a scalar belongs.
    * ``float`` --- exactness in this stack is a property of the *text*:
      `rationalize` turns ``"0.333"`` into ``333/1000`` at the door. A JSON
      float is already binary when it arrives, so accepting one would put a
      value nobody wrote inside a certification.
    """
    if isinstance(value, bool):
        raise ValueError(
            "a leaf may not be a boolean: it is not a number, and it would be read "
            "as a symbol. Use the `truth` operand for a truth value."
        )
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        raise ValueError(
            f"a leaf may not be a JSON float ({value!r}): exactness here belongs to the "
            "text, which `rationalize` reads over the rationals. Write it as a string "
            '--- "0.333" is 333/1000, while a float is already binary.'
        )
    return value


#: One leaf: text, or an integer read as its own decimal text (D58).
LeafText = Annotated[str, BeforeValidator(_leaf_text)]

# A vector is its column entries; a matrix is its rows. Both hold leaf *text*,
# which the resolver parses --- the claim never ships a parsed object, so the
# same defences apply here as anywhere else text enters.
VectorSpec = tuple[LeafText, ...]
#: One equation, as the two sides the step wrote. NOT a residual `lhs - rhs`:
#: asking the model to subtract is asking it to do algebra the claim exists to
#: check, and a slip there would be indistinguishable from a slip in the step.
EquationSpec = tuple[LeafText, LeafText]
MatrixSpec = tuple[tuple[LeafText, ...], ...]


class SubspaceForm(StrEnum):
    """How a subspace is described.

    The five forms D15 settled on. They exist so that ``BASIS`` and
    ``DIMENSION`` can talk about a kernel without a claim kind of their own.
    """

    SPAN = "span"
    KERNEL = "kernel"
    IMAGE = "image"
    SUM = "sum"
    INTERSECTION = "intersection"


class SubspaceSpec(FrozenModel):
    """A subspace, described in one of the five forms. Recursive for sum and
    intersection, so ``(U + W) ∩ V`` is expressible without new vocabulary."""

    form: SubspaceForm
    ambient_dim: int = PydanticField(ge=1)
    vectors: tuple[VectorSpec, ...] = ()
    matrix: MatrixSpec | None = None
    operands: tuple[SubspaceSpec, ...] = ()

    @model_validator(mode="after")
    def _check_form(self) -> Self:
        if self.form is SubspaceForm.SPAN:
            if self.matrix is not None or self.operands:
                raise ValueError("a span is described by vectors alone")
        elif self.form in (SubspaceForm.KERNEL, SubspaceForm.IMAGE):
            if self.matrix is None:
                raise ValueError(f"a {self.form.value} needs the matrix it is taken of")
            if self.vectors or self.operands:
                raise ValueError(f"a {self.form.value} is described by its matrix alone")
        else:
            if len(self.operands) != 2:
                raise ValueError(f"a {self.form.value} joins exactly two subspaces")
            if self.vectors or self.matrix is not None:
                raise ValueError(f"a {self.form.value} is described by its two operands")
            for operand in self.operands:
                if operand.ambient_dim != self.ambient_dim:
                    raise ValueError("operands must live in the same ambient space")
        return self


class ObjectSpec(FrozenModel):
    """A point, line or plane --- parametric or cartesian.

    Both descriptions are accepted because the exercises ask for each
    interchangeably, and they denote the same point set. Refusing one, or
    comparing coefficient lists, would refute a correct answer written the other
    way.
    """

    ambient_dim: int = PydanticField(ge=1)
    # Parametric: a base point and directions.
    point: VectorSpec | None = None
    directions: tuple[VectorSpec, ...] = ()
    # Cartesian: the solution set of matrix * x = rhs.
    matrix: MatrixSpec | None = None
    rhs: VectorSpec | None = None

    @model_validator(mode="after")
    def _exactly_one_description(self) -> Self:
        parametric = self.point is not None
        cartesian = self.matrix is not None or self.rhs is not None
        if parametric == cartesian:
            raise ValueError(
                "describe the object either parametrically (point and directions) or "
                "cartesianly (matrix and rhs), not both and not neither"
            )
        if cartesian and (self.matrix is None or self.rhs is None):
            raise ValueError("a cartesian description needs both a matrix and a right-hand side")
        if parametric and (self.matrix is not None or self.rhs is not None):
            raise ValueError("a parametric description takes no matrix")
        return self


class Operand(StrEnum):
    """The operand slots a claim can fill. Named once, so the per-kind table can
    refer to them and the envelope cannot grow a field nothing validates."""

    MATRIX = "matrix"
    SECOND_MATRIX = "second_matrix"
    VECTOR = "vector"
    VECTORS = "vectors"
    SECOND_VECTORS = "second_vectors"
    SUBSPACE = "subspace"
    SECOND_SUBSPACE = "second_subspace"
    OBJECT = "object"
    SECOND_OBJECT = "second_object"
    SCALAR = "scalar"
    SECOND_SCALAR = "second_scalar"
    INTEGER = "integer"
    TRUTH = "truth"
    EIGENVALUES = "eigenvalues"
    FORM = "form"
    COEFFICIENTS = "coefficients"
    SECOND_COEFFICIENTS = "second_coefficients"
    LABEL = "label"
    SOLUTION = "solution"
    PARAMETER = "parameter"
    VANISHING = "vanishing"
    PARAMETER_SET = "parameter_set"
    EQUATIONS = "equations"


class EigenvalueSpec(FrozenModel):
    """One eigenvalue and its algebraic multiplicity.

    A pair rather than a bare list, because dropping multiplicity would accept a
    wrong answer and D15 fixed that the multiset is what is claimed.
    """

    value: LeafText
    multiplicity: int = PydanticField(ge=1)


class SolutionSpec(FrozenModel):
    """A described solution set: solvable or not, one solution, and the rest.

    ``homogeneous_is_basis`` records whether the claim asserted independence as
    well as spanning --- "the solutions are p + span{...}" and "a basis of the
    solutions is {...}" are different assertions, and checking independence
    unconditionally would refute the first.
    """

    is_consistent: bool
    particular: VectorSpec | None = None
    homogeneous: tuple[VectorSpec, ...] = ()
    homogeneous_is_basis: bool = False

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if not self.is_consistent and (self.particular is not None or self.homogeneous):
            raise ValueError("a claim that the system has no solutions cannot also describe some")
        return self


# ---------------------------------------------------------------------------
# Which operands each kind takes
# ---------------------------------------------------------------------------

_O = Operand

#: Exactly the operands each kind requires. A kind absent from this table has no
#: dispatch yet and abstains with ``UNSUPPORTED_CLAIM_KIND`` --- which is
#: counted, so a partial verifier shows up in the abstention breakdown rather
#: than as a silent gap (D15).
REQUIRED_OPERANDS: dict[ClaimKind, frozenset[Operand]] = {
    # value claims
    ClaimKind.EQUALITY: frozenset({_O.SCALAR, _O.SECOND_SCALAR}),
    ClaimKind.EQUATION_EQUIVALENCE: frozenset({_O.EQUATIONS}),
    ClaimKind.MATRIX_EQUALITY: frozenset({_O.MATRIX, _O.SECOND_MATRIX}),
    ClaimKind.ROW_EQUIVALENCE: frozenset({_O.MATRIX, _O.SECOND_MATRIX}),
    ClaimKind.DETERMINANT_VALUE: frozenset({_O.MATRIX, _O.SCALAR}),
    ClaimKind.TRACE_VALUE: frozenset({_O.MATRIX, _O.SCALAR}),
    ClaimKind.RANK: frozenset({_O.MATRIX, _O.INTEGER}),
    ClaimKind.NULLITY: frozenset({_O.MATRIX, _O.INTEGER}),
    ClaimKind.DIMENSION: frozenset({_O.SUBSPACE, _O.INTEGER}),
    ClaimKind.CHARACTERISTIC_POLYNOMIAL: frozenset({_O.MATRIX, _O.SCALAR}),
    ClaimKind.EIGENVALUES: frozenset({_O.MATRIX, _O.EIGENVALUES}),
    ClaimKind.MATRIX_INVERSE: frozenset({_O.MATRIX, _O.SECOND_MATRIX}),
    ClaimKind.INNER_PRODUCT_VALUE: frozenset({_O.VECTORS, _O.FORM, _O.SCALAR}),
    ClaimKind.NORM_VALUE: frozenset({_O.VECTOR, _O.FORM, _O.SCALAR}),
    ClaimKind.ANGLE_VALUE: frozenset({_O.VECTORS, _O.FORM, _O.SCALAR}),
    ClaimKind.LINEAR_MAP_MATRIX: frozenset(
        {_O.MATRIX, _O.VECTORS, _O.SECOND_VECTORS, _O.SECOND_MATRIX}
    ),
    # property claims
    ClaimKind.LINEAR_INDEPENDENCE: frozenset({_O.VECTORS, _O.TRUTH}),
    ClaimKind.BASIS: frozenset({_O.VECTORS, _O.SUBSPACE}),
    ClaimKind.SPANS: frozenset({_O.VECTORS, _O.SUBSPACE}),
    ClaimKind.SUBSPACE_EQUALITY: frozenset({_O.SUBSPACE, _O.SECOND_SUBSPACE}),
    ClaimKind.MEMBERSHIP: frozenset({_O.VECTOR, _O.SUBSPACE, _O.TRUTH}),
    ClaimKind.INVERTIBILITY: frozenset({_O.MATRIX, _O.TRUTH}),
    ClaimKind.DIAGONALISABILITY: frozenset({_O.MATRIX, _O.TRUTH}),
    ClaimKind.EIGENVECTORS: frozenset({_O.MATRIX, _O.SCALAR, _O.VECTORS}),
    ClaimKind.ORTHOGONAL_SET: frozenset({_O.VECTORS, _O.FORM, _O.TRUTH}),
    ClaimKind.SOLUTION_SET: frozenset({_O.MATRIX, _O.VECTOR, _O.SOLUTION}),
    # geometry
    ClaimKind.LINE_EQUATION: frozenset({_O.OBJECT, _O.SECOND_OBJECT}),
    ClaimKind.PLANE_EQUATION: frozenset({_O.OBJECT, _O.SECOND_OBJECT}),
    ClaimKind.POINT_INCIDENCE: frozenset({_O.VECTOR, _O.OBJECT, _O.TRUTH}),
    ClaimKind.RELATIVE_POSITION: frozenset({_O.OBJECT, _O.SECOND_OBJECT, _O.LABEL}),
    ClaimKind.INTERSECTION: frozenset({_O.OBJECT, _O.SECOND_OBJECT, _O.SUBSPACE}),
    ClaimKind.DISTANCE_VALUE: frozenset({_O.OBJECT, _O.SECOND_OBJECT, _O.FORM, _O.SCALAR}),
    ClaimKind.CONIC_CLASSIFICATION: frozenset({_O.COEFFICIENTS, _O.LABEL}),
    ClaimKind.CONIC_CANONICAL_FORM: frozenset({_O.COEFFICIENTS, _O.SECOND_COEFFICIENTS}),
    # parametric questions. `PARAMETER` is optional rather than required --- see
    # `OPTIONAL_OPERANDS` for the one case where it may be left out.
    ClaimKind.PARAMETER_VALUES: frozenset({_O.VANISHING, _O.PARAMETER_SET}),
}


#: Operands a kind accepts without requiring. Kept apart from `REQUIRED_OPERANDS`
#: so the "surplus operand" check --- which is what catches a claim describing
#: something else --- still refuses everything neither required nor listed here.
#:
#: One entry, and it is an amendment to D57 rather than a convenience. The
#: emission probe measured a model that names `vanishing` and `parameter_set`
#: correctly and omits `parameter`, in every run since v6. D57 refuses to *guess*
#: the parameter, and the reason it gives is exact: "an expression may carry
#: several, and picking one would decide the question being answered". Where the
#: expressions carry exactly one symbol there is no picking and no question to
#: decide, so the refusal buys nothing and costs a claim.
OPTIONAL_OPERANDS: dict[ClaimKind, frozenset[Operand]] = {
    ClaimKind.PARAMETER_VALUES: frozenset({_O.PARAMETER}),
    # D68: an equality may be asserted FALSE. A solution proving a system
    # inconsistent derives `0 = 3` precisely to show it cannot hold, and without
    # this the claim says the opposite of the step --- so the CAS refuted a
    # correct derivation. Optional rather than required, and absent means
    # asserted true, so every claim written before this keeps its meaning.
    ClaimKind.EQUALITY: frozenset({_O.TRUTH}),
}


#: Kinds whose check asks whether two operands denote the same thing. Handing
#: them the *same* operand twice makes the question vacuous, which is what D60
#: refuses --- `MATRIX_INVERSE` is deliberately absent, since "A is its own
#: inverse" is a real assertion that is usually false.
#:
#: **Two added by D104, from the human audit.** `CONIC_CANONICAL_FORM` with the
#: same coefficients twice asserts "this conic is its own canonical form": when
#: the conic is canonical already it verifies having checked nothing, and when it
#: is not it refutes a step the model never formalised --- the audit found four,
#: all written for a step that merely rewrote the conic in matrix form.
#: `RELATIVE_POSITION` with the same object twice relates an object to itself,
#: which no step does. Both are an operand ECHOED into its counterpart, the
#: failure D60 names, whether the echo happens to verify or to refute.
#:
#: Deliberately still absent, each for a reason: `DISTANCE_VALUE` and
#: `INTERSECTION` carry a third operand (the distance, the claimed intersection)
#: that makes an identical pair a real assertion; and `LINEAR_MAP_MATRIX` is
#: vacuous only in conjunction with canonical bases, which a single pair cannot
#: express --- `_refuse_tautology` checks it separately.
TAUTOLOGY_PRONE: dict[ClaimKind, tuple[Operand, Operand]] = {
    ClaimKind.EQUALITY: (_O.SCALAR, _O.SECOND_SCALAR),
    ClaimKind.MATRIX_EQUALITY: (_O.MATRIX, _O.SECOND_MATRIX),
    ClaimKind.ROW_EQUIVALENCE: (_O.MATRIX, _O.SECOND_MATRIX),
    ClaimKind.SUBSPACE_EQUALITY: (_O.SUBSPACE, _O.SECOND_SUBSPACE),
    ClaimKind.LINE_EQUATION: (_O.OBJECT, _O.SECOND_OBJECT),
    ClaimKind.PLANE_EQUATION: (_O.OBJECT, _O.SECOND_OBJECT),
    ClaimKind.CONIC_CANONICAL_FORM: (_O.COEFFICIENTS, _O.SECOND_COEFFICIENTS),
    ClaimKind.RELATIVE_POSITION: (_O.OBJECT, _O.SECOND_OBJECT),
}


def _is_canonical_basis(vectors: object) -> bool:
    """Whether a declared basis is, syntactically, the standard one.

    Syntactic like the rest of the guard: leaves arrive as text (`LeafText`
    turns a JSON `1` into `"1"`), so the standard basis is recognised whatever
    spelling the model used for its integers, and anything else --- a scaled or
    reordered basis --- is left to the check, where it is a real assertion.
    """
    if not isinstance(vectors, tuple) or not vectors:
        return False
    size = len(vectors)
    return all(
        len(vector) == size
        and all(str(entry).strip() == ("1" if i == j else "0") for j, entry in enumerate(vector))
        for i, vector in enumerate(vectors)
    )


#: Which operand carries the value the claim *asserts* --- the thing an item was
#: asking for --- as opposed to the data it was given.
#:
#: This is what makes a benchmark reference comparable at all. §2.7.3 says CAS
#: checking presupposes an object "expressible as a formal mathematical entity
#: **with a reference counterpart**"; the counterpart is supplied by the
#: benchmark, and this table is what says which part of the claim it stands
#: against. Without it the harness verified a solution against itself.
#:
#: Declared once, in a table, rather than worked out per claim at run time ---
#: the same reason D14 gives for declaring the operator. A rule like "the last
#: operand" or "the scalar, if there is one" would be an inference, and would be
#: wrong for `EQUALITY` (two scalars) and for `EIGENVECTORS` (a scalar that is
#: the eigenvalue, not the answer).
#:
#: **Total over `ClaimKind`, with `None` written out.** `None` means the kind
#: asserts a *property of things it was given* and there is no value an item
#: could have asked for --- `SUBSPACE_EQUALITY` relates two subspaces, and both
#: are data. Those abstain, with that reason. A kind missing from the table would
#: abstain too, which is why `tests/test_verification_answers.py` asserts the
#: table is complete instead: a silently growing abstention rate is a number this
#: thesis reports.
ANSWER_OPERAND: dict[ClaimKind, Operand | None] = {
    # value claims: the asserted value is the answer
    ClaimKind.EQUALITY: _O.SECOND_SCALAR,
    ClaimKind.MATRIX_EQUALITY: _O.SECOND_MATRIX,
    # The matrix the step says the reduction arrives at.
    ClaimKind.ROW_EQUIVALENCE: _O.SECOND_MATRIX,
    ClaimKind.DETERMINANT_VALUE: _O.SCALAR,
    ClaimKind.TRACE_VALUE: _O.SCALAR,
    ClaimKind.RANK: _O.INTEGER,
    ClaimKind.NULLITY: _O.INTEGER,
    ClaimKind.DIMENSION: _O.INTEGER,
    ClaimKind.CHARACTERISTIC_POLYNOMIAL: _O.SCALAR,
    ClaimKind.EIGENVALUES: _O.EIGENVALUES,
    ClaimKind.MATRIX_INVERSE: _O.SECOND_MATRIX,
    ClaimKind.INNER_PRODUCT_VALUE: _O.SCALAR,
    ClaimKind.NORM_VALUE: _O.SCALAR,
    ClaimKind.ANGLE_VALUE: _O.SCALAR,
    ClaimKind.DISTANCE_VALUE: _O.SCALAR,
    # `matrix` is the map, `second_matrix` the representation being asserted.
    ClaimKind.LINEAR_MAP_MATRIX: _O.SECOND_MATRIX,
    # property claims: the answer is the truth value, or the object produced
    ClaimKind.LINEAR_INDEPENDENCE: _O.TRUTH,
    ClaimKind.INVERTIBILITY: _O.TRUTH,
    ClaimKind.DIAGONALISABILITY: _O.TRUTH,
    # NOT `truth`, which for this one kind is a *mode selector* rather than an
    # assertion: the prompt defines it as "orthonormal, not orthogonal", so a
    # step asserting mere orthogonality correctly carries `truth: false` (D70).
    # Nothing is refuted today either way --- `Operand.TRUTH` abstains against
    # every reference kind --- but it abstains saying the answer is "decidable,
    # just not symbolically; decide it with normalise_truth (D27)", and acting
    # on that would compare "is it orthonormal?" against an item asking "are
    # these orthogonal?". A latent wrong-kind comparison, deferred rather than
    # committed. There is no operand here a reference stands against, so the
    # join says that, as it does for `subspace_equality` below.
    ClaimKind.ORTHOGONAL_SET: None,
    ClaimKind.POINT_INCIDENCE: _O.TRUTH,
    ClaimKind.BASIS: _O.VECTORS,
    ClaimKind.SPANS: _O.VECTORS,
    ClaimKind.EIGENVECTORS: _O.VECTORS,
    ClaimKind.SOLUTION_SET: _O.SOLUTION,
    ClaimKind.INTERSECTION: _O.SUBSPACE,
    ClaimKind.LINE_EQUATION: _O.SECOND_OBJECT,
    ClaimKind.PLANE_EQUATION: _O.SECOND_OBJECT,
    ClaimKind.RELATIVE_POSITION: _O.LABEL,
    ClaimKind.CONIC_CLASSIFICATION: _O.LABEL,
    ClaimKind.CONIC_CANONICAL_FORM: _O.SECOND_COEFFICIENTS,
    # The asserted answer is the set of values, not the condition it satisfies.
    ClaimKind.PARAMETER_VALUES: _O.PARAMETER_SET,
    # The asserted answer is whether it belongs, which is what an item asking
    # "does v belong to W?" was asking for (D61).
    ClaimKind.MEMBERSHIP: _O.TRUTH,
    # No answer: both operands are data, and the claim asserts a relation
    # between them. An item cannot have asked "what is the answer" here.
    ClaimKind.SUBSPACE_EQUALITY: None,
    # Both equations are data and the claim relates them; an item cannot have
    # asked "what is the answer" here, any more than it could of a subspace
    # equality. The answer to "solve this" is `solution_set`'s.
    ClaimKind.EQUATION_EQUIVALENCE: None,
    # No dispatch at all, so nothing to take an answer from.
    ClaimKind.OTHER: None,
}


# ---------------------------------------------------------------------------
# The envelope
# ---------------------------------------------------------------------------


class ClaimEnvelope(FrozenModel):
    """One claim, as the generator writes it.

    Every operand is optional here and required by ``REQUIRED_OPERANDS`` per
    kind. That split is deliberate: the model is the *wire format* and stays one
    shape, while what a given kind means is a table that reads as a list of
    definitions instead of thirty-three classes.
    """

    kind: ClaimKind
    field: AlgebraicField
    symbols: tuple[SymbolDeclaration, ...] = ()

    matrix: MatrixSpec | None = None
    second_matrix: MatrixSpec | None = None
    vector: VectorSpec | None = None
    vectors: tuple[VectorSpec, ...] | None = None
    second_vectors: tuple[VectorSpec, ...] | None = None
    subspace: SubspaceSpec | None = None
    second_subspace: SubspaceSpec | None = None
    object: ObjectSpec | None = None
    second_object: ObjectSpec | None = None
    scalar: LeafText | None = None
    second_scalar: LeafText | None = None
    integer: int | None = None
    truth: bool | None = None
    eigenvalues: tuple[EigenvalueSpec, ...] | None = None
    form: MatrixSpec | None = None
    coefficients: VectorSpec | None = None
    second_coefficients: VectorSpec | None = None
    label: str | None = None
    solution: SolutionSpec | None = None

    #: The symbol a parametric question sweeps over, by name. Declared, not
    #: guessed from whichever symbol happens to be free: an expression may carry
    #: several, and picking one would decide the question being answered.
    parameter: str | None = None
    #: The expressions the condition reduces to, all of which must vanish.
    vanishing: tuple[LeafText, ...] | None = None
    #: The values claimed to be the condition's COMPLETE solution set.
    parameter_set: tuple[LeafText, ...] | None = None
    #: Exactly two equations, each as the pair the step wrote (D76).
    equations: tuple[EquationSpec, ...] | None = None

    #: Which quantity ``scalar`` carries on an ``ANGLE_VALUE`` claim (D77).
    #:
    #: **Not an operand**: it changes no operand's meaning, it says which unit
    #: the asserted number is in, so ``REQUIRED_OPERANDS`` neither requires nor
    #: forbids it. Absent means ``"angle"``, which is what every claim written
    #: before this field meant, so no past run changes.
    #:
    #: It exists because the corpus asserts the cosine. The exercise book writes
    #: `cos θ = -3/(sqrt(6) sqrt(14))` and stops there, so a model formalising
    #: that step faithfully put a cosine in a field that meant an angle and the
    #: CAS refuted a correct step --- five of the ten refuted `angle_value`
    #: claims on the first HPC GAL run. The prompt was not ambiguous: it said
    #: "angle" and gave `pi/2` as its example. The vocabulary simply had no way
    #: to say what the step said.
    #:
    #: Declared rather than guessed, and the guess was available: a scalar in
    #: [-1, 1] is *usually* a cosine. Reading it that way would decide the
    #: assertion instead of checking it, and would silently rewrite the claim of
    #: anyone who really did mean a small angle in radians --- the same reason
    #: D14 makes the operator a field.
    scalar_is: Literal["angle", "cosine"] | None = None

    #: Which of the item's sub-answers this claim answers, zero-based.
    #:
    #: **Not an operand**: it says nothing about the mathematics, only about
    #: which question is being answered, so `REQUIRED_OPERANDS` neither requires
    #: nor forbids it.
    #:
    #: Declared rather than inferred, which is the same rule D14 applies to the
    #: operator and D28 to the answer operand. Pairing used to be positional ---
    #: the n-th claim answers the n-th sub-answer --- which assumed the generator
    #: emits them in the benchmark's order, an assumption nobody had ever
    #: observed holding. When it failed the item was REFUTED, so a solution that
    #: answered everything correctly in another order was scored wrong for its
    #: ordering (D34).
    #:
    #: Required only where the pairing is ambiguous: with one claim and one
    #: sub-answer there is nothing to say. A missing declaration where it *is*
    #: ambiguous abstains rather than falling back to position, since a silent
    #: fallback would restore the assumption it exists to remove.
    sub_answer: int | None = PydanticField(default=None, ge=0)

    @model_validator(mode="after")
    def _check_operands(self) -> Self:
        required = REQUIRED_OPERANDS.get(self.kind)
        if required is None:
            # Unsupported kinds are allowed to exist as claims: the verifier
            # abstains on them and counts it. Refusing them here would turn a
            # measurable gap into a construction error.
            return self
        present = {operand for operand in Operand if getattr(self, operand.value, None) is not None}
        allowed = required | OPTIONAL_OPERANDS.get(self.kind, frozenset())
        missing = sorted(o.value for o in required - present)
        surplus = sorted(o.value for o in present - allowed)
        if missing:
            raise ValueError(f"{self.kind.value} requires {missing}, which the claim omits")
        if surplus:
            raise ValueError(
                f"{self.kind.value} does not take {surplus}; an operand a kind does not "
                "use is a sign the claim describes something else"
            )
        if self.scalar_is is not None and self.kind is not ClaimKind.ANGLE_VALUE:
            # Same rule as a surplus operand, for the same reason: a modifier a
            # kind does not read is a sign the claim means something else, and
            # accepting it silently would let a `norm_value` declare itself a
            # cosine and be checked as if it had not.
            raise ValueError(
                f"scalar_is is only meaningful on angle_value, not on {self.kind.value}"
            )
        return self._refuse_tautology()

    def _refuse_tautology(self) -> Self:
        """A claim that cannot fail certifies nothing, so it is refused (D60).

        Measured, not hypothetical: asked to formalise a step about the matrix
        of a linear map, the model fell back on ``MATRIX_EQUALITY`` with the
        *same* matrix in both operands. The CAS answered VERIFIED --- correctly,
        since X equals X --- and the step was reported as certified although
        nothing about it had been checked. That is "a VERIFIED that nothing
        backs", the failure this thesis exists to prevent, and it is worse than
        the wrong-kind case the admission criterion was built around: a
        refutation of a true step is at least visible as a refutation.

        Refused here rather than at check time, so it is counted as a malformed
        emission and the step abstains. **Syntactic** identity only, which is
        the conservative choice: `"2*3"` against `"6"` is a real assertion and
        stays allowed, while a model echoing one operand into the other is
        caught.
        """
        # Same shape, one operand instead of two: two identical equations are
        # trivially equivalent, so the claim cannot fail and certifies a step
        # nothing checked.
        if (
            self.kind is ClaimKind.EQUATION_EQUIVALENCE
            and self.equations is not None
            and len(self.equations) == 2
            and self.equations[0] == self.equations[1]
        ):
            raise ValueError(
                "equation_equivalence was given the same equation twice, so the "
                "claim cannot fail and would certify nothing. State the two "
                "equations the step actually relates, or declare it not formalisable."
            )
        # A conjunction a single pair cannot hold (D104). `matrix == second_matrix`
        # alone is a real assertion --- the matrix of A in two declared bases is
        # C^-1 A B, and saying it equals A is usually false --- but with BOTH bases
        # the standard one it reads "A equals A". The definitive GAL run carried
        # 49 of these and reported 32 VERIFIED, six in every hundred verified
        # claims, each certifying nothing.
        if (
            self.kind is ClaimKind.LINEAR_MAP_MATRIX
            and self.matrix is not None
            and self.matrix == self.second_matrix
            and _is_canonical_basis(self.vectors)
            and _is_canonical_basis(self.second_vectors)
        ):
            raise ValueError(
                "linear_map_matrix was given the same matrix twice with the standard basis "
                "on both sides, so it asserts A = A: the claim cannot fail and would "
                "certify nothing. State the map in the standard basis and the matrix "
                "the step computes in the declared bases, or declare it not formalisable."
            )
        pair = TAUTOLOGY_PRONE.get(self.kind)
        if pair is None:
            return self
        left, right = (getattr(self, operand.value) for operand in pair)
        if left is not None and left == right:
            raise ValueError(
                f"{self.kind.value} was given the same {pair[0].value} twice, so the claim "
                "cannot fail and would certify nothing. State the two sides the step "
                "actually relates, or declare the step not formalisable."
            )
        return self

    def symbol_table(self) -> SymbolTable:
        """The namespace this claim's leaves are read against."""
        try:
            return SymbolTable(self.symbols, field=self.field)
        except (UnsupportedFieldError, ValueError) as exc:
            raise ClaimError(f"the claim's symbol declarations are unusable: {exc}") from exc


# ---------------------------------------------------------------------------
# Resolution: specification to SymPy
# ---------------------------------------------------------------------------


def resolve_vector(spec: VectorSpec, table: SymbolTable) -> ImmutableMatrix:
    """A column vector from its entries."""
    if not spec:
        raise ClaimError("a vector needs at least one entry")
    try:
        return parse_matrix([[entry] for entry in spec], table)
    except LeafParseError as exc:
        raise ClaimError(f"a vector entry could not be read: {exc}") from exc


def resolve_matrix(spec: MatrixSpec, table: SymbolTable) -> ImmutableMatrix:
    try:
        return parse_matrix([list(row) for row in spec], table)
    except LeafParseError as exc:
        raise ClaimError(f"a matrix entry could not be read: {exc}") from exc


def resolve_scalar(text: str, table: SymbolTable) -> Basic:
    """Read one scalar leaf, and check the reading before returning it.

    **The guards run here because this is the only door.** Every scalar in every
    claim comes through this function, so gating it gates them all --- and until
    it did, the four guards D14 describes as checking every parse were reachable
    only from their own tests. A shape mismatch surfaced downstream as an ERROR
    from whichever check tripped over it, which outranks ABSTAINED under D3 and
    so governed the whole step.

    A violation is a `ClaimError`, which callers already map to ABSTAINED with
    `UNPARSEABLE` --- the same outcome `abstention_for` produces, reached through
    the plumbing that already exists.
    """
    try:
        parsed = parse_leaf(text, table)
    except LeafParseError as exc:
        raise ClaimError(f"a scalar could not be read: {exc}") from exc

    violations = run_guards(
        parsed, table, expected_relations=0, expected_shape=ExpectedShape.SCALAR
    )
    if violations:
        _, named = abstention_for(violations)
        raise ClaimError(f"the reading of {text!r} did not pass the guards: {named}")
    return parsed


def resolve_vectors(specs: Sequence[VectorSpec], table: SymbolTable) -> list[ImmutableMatrix]:
    return [resolve_vector(spec, table) for spec in specs]


def resolve_subspace(spec: SubspaceSpec, table: SymbolTable) -> object:
    """A ``Subspace``, whichever of the five forms described it.

    Imported here rather than at module scope to keep the schema importable
    without pulling in the whole checking stack --- the envelope is also read by
    code that only validates claims and never decides them.
    """
    from linalg_rag.verification.subspaces import (
        ParametricError,
        image_of,
        intersection_of,
        kernel_of,
        span_of,
        sum_of,
    )

    try:
        if spec.form is SubspaceForm.SPAN:
            return span_of(resolve_vectors(spec.vectors, table), spec.ambient_dim)
        if spec.form in (SubspaceForm.KERNEL, SubspaceForm.IMAGE):
            assert spec.matrix is not None  # guaranteed by the model validator
            matrix = resolve_matrix(spec.matrix, table)
            return kernel_of(matrix) if spec.form is SubspaceForm.KERNEL else image_of(matrix)
        left, right = (resolve_subspace(operand, table) for operand in spec.operands)
        joiner = sum_of if spec.form is SubspaceForm.SUM else intersection_of
        return joiner(left, right)  # type: ignore[arg-type]
    except ParametricError:
        raise
    except ValueError as exc:
        raise ClaimError(f"the subspace description is inconsistent: {exc}") from exc


def resolve_object(spec: ObjectSpec, table: SymbolTable) -> object:
    """An ``AffineSubspace`` from either description.

    A cartesian description of an empty solution set is a claim about an object
    that does not exist, which is a defect in the claim rather than a false
    statement about geometry.
    """
    from linalg_rag.verification.geometry import from_cartesian, from_parametric
    from linalg_rag.verification.subspaces import ParametricError

    try:
        if spec.point is not None:
            return from_parametric(
                Matrix(resolve_vector(spec.point, table)),
                [Matrix(v) for v in resolve_vectors(spec.directions, table)],
                spec.ambient_dim,
            )
        assert spec.matrix is not None and spec.rhs is not None
        resolved = from_cartesian(
            Matrix(resolve_matrix(spec.matrix, table)),
            Matrix(resolve_vector(spec.rhs, table)),
        )
    except ParametricError:
        raise
    except ValueError as exc:
        raise ClaimError(f"the object description is inconsistent: {exc}") from exc
    if resolved is None:
        raise ClaimError(
            "the cartesian description has no solutions, so it describes no line or plane"
        )
    return resolved
