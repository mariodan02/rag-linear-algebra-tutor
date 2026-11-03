"""Core data models shared by every pipeline stage.

Why these types exist, in terms of the research questions:

* ``ExtractedUnit`` / ``Chunk`` carry the boundary accounting that **RQ1**
  measures: whether structure-aware chunking beats a fixed-size baseline depends
  on being able to say, per chunk, which didactic units it preserved and which it
  cut in half.
* ``SolutionStep`` / ``VerificationResult`` encode the step-level (not
  answer-level) structure that **RQ2/RQ3** require: verified sub-results do not
  entail a verified composition, so verification attaches to steps.
* ``VerifiabilityStratum`` is attached to the evaluation item, not derived at
  reporting time, because correctness is reported per stratum and never
  aggregated across strata.
* Every produced artefact carries ``ComponentProvenance`` so a number in the
  thesis can be traced back to the component and model version that made it.

DESIGN: pydantic v2 models rather than stdlib dataclasses. These objects cross a
serialisation boundary constantly (JSONL result files, run manifests, configs
round-tripped for reproducibility), and validation-on-construction is what makes
the invariants below *enforced* rather than *documented* --- e.g. "severed and
contained unit sets are disjoint", "an ABSTAINED verification must carry a
reason". Dataclasses would have meant hand-written ``__post_init__`` validation
plus a separate (de)serialisation layer. Cost accepted: pydantic is a hard core
dependency and construction is slower than a dataclass.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

__all__ = [
    "DIDACTIC_PAIRS",
    "INDEX_EXCLUDED_ROLES",
    "AbstentionReason",
    "Chunk",
    "ClaimKind",
    "ClaimSyntax",
    "ComponentProvenance",
    "ContainedUnit",
    "ContentRef",
    "CorpusDerived",
    "EmbeddingVector",
    "EvaluationItem",
    "ExtractedUnit",
    "ExtractionReport",
    "FormalClaim",
    "FrozenModel",
    "Instrument",
    "RetrievalResult",
    "RetrievedChunk",
    "SeveranceSide",
    "SeveredUnit",
    "Solution",
    "SolutionStep",
    "SourceDocument",
    "StructuralRole",
    "ToolCall",
    "UnitLink",
    "UnitRelation",
    "VerifiabilityStratum",
    "VerificationOutcome",
    "VerificationResult",
    "validate_sha256",
    "worst_outcome",
]


# ---------------------------------------------------------------------------
# Base classes
# ---------------------------------------------------------------------------


class FrozenModel(BaseModel):
    """Frozen, strict base model --- the single one used across the package.

    ``extra="forbid"`` is load-bearing for the corpus-safety rule: a typo'd or
    smuggled-in field (say, ``problem_text`` on an ``EvaluationItem``) fails at
    construction instead of silently ending up in a versioned YAML file.
    ``frozen`` means an artefact cannot be mutated after the provenance
    describing it was recorded.

    Every model in the package inherits from this rather than repeating the
    config, so the two guarantees hold everywhere by construction instead of by
    remembering to restate them.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", use_enum_values=False)


_Model = FrozenModel  # internal alias, kept so this module reads unchanged


class CorpusDerived:
    """Marker for models whose instances may contain corpus text.

    ``linalg_rag.safety`` consults this marker to decide whether a write target
    must be checked against the versioned-directory guard. Any model that can
    hold verbatim textbook text must inherit from it.
    """

    __corpus_derived__ = True


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class StructuralRole(StrEnum):
    """Didactic role of a span of extracted text.

    How reliably the role is known depends on the source, which is why it always
    travels with ``role_confidence``: read from markup in an authored LaTeX
    source (confidence 1.0), inferred heuristically from layout in a rendered
    PDF. ``UNKNOWN`` is a first-class outcome, not a failure to be papered over.
    """

    DEFINITION = "definition"
    THEOREM = "theorem"
    PROOF = "proof"
    # The worked solution to an exercise, as distinct from the proof of a
    # theorem. They are the same LaTeX environment in the GAL exercise book ---
    # which states exercises in `exercise` and solves them in `proof` --- but
    # they sit at opposite ends of §2.7.3: a general proof is the NOT-verifiable
    # stratum, while a worked numerical solution is the most verifiable material
    # in the corpus. Collapsing them would have hidden 371 solutions behind a
    # label that reads as "outside symbolic reach" (D19).
    WORKED_SOLUTION = "worked_solution"
    EXAMPLE = "example"
    EXERCISE = "exercise"
    # The shared setup several exercises hang off: "Data la matrice A = ...",
    # followed by a) b) c). Distinct from EXERCISE because it asks nothing --- it
    # is context, and the sub-question is what gets solved and scored.
    #
    # Separated for the same kind of reason as WORKED_SOLUTION (D19): the GAL
    # exercise book has 100 `problem` environments and 476 `exercise` ones, and
    # mapping both to EXERCISE reported 576 exercises while destroying the
    # grouping that says which solution answers which question. An evaluation
    # item is the sub-question plus its context, and that is not recoverable once
    # the two are the same label.
    PROBLEM_STATEMENT = "problem_statement"
    PROSE = "prose"
    UNKNOWN = "unknown"


#: Structural roles that never enter the retrieval index (D45).
#:
#: The GAL exercise book is corpus *and* evaluation source, so its authored
#: solutions would otherwise sit in the index beside the problems they answer,
#: and an item scored under those conditions cannot distinguish solving from
#: retrieving. The exclusion is global: it does not depend on which item is being
#: evaluated, because a sub-question's answer is routinely restated inside its
#: siblings' solutions and a per-item rule would leak through them.
#:
#: `PROOF` is deliberately absent. A theorem's proof is material to reason from,
#: and the two are already separated at ingestion --- `proof` maps to
#: `WORKED_SOLUTION` under `EXERCISE_BOOK_ROLE_MAP` and to `PROOF` under
#: `DEFAULT_ROLE_MAP` --- so nothing here has to guess which one it is looking at.
INDEX_EXCLUDED_ROLES: frozenset[StructuralRole] = frozenset({StructuralRole.WORKED_SOLUTION})


#: The role pairs whose separation a chunker would have to avoid --- the
#: "didactic couple" Chapter 2 (2.3.2) says nobody treats as an evaluation
#: criterion in its own right.
#:
#: **Several patterns, not one**, because the two GAL books couple differently
#: and measuring only the first would have reported the wrong thing about the
#: second. The theory book states a theorem and proves it; the exercise book
#: states an exercise and *solves* it, in a `proof` environment that D19 maps to
#: `WORKED_SOLUTION`. Measuring only THEOREM->PROOF returns zero for the
#: exercise book, which holds 576 exercises and 371 solutions --- a figure that
#: reads as "no didactic couples here" and means the opposite.
DIDACTIC_PAIRS: tuple[tuple[StructuralRole, StructuralRole], ...] = (
    (StructuralRole.THEOREM, StructuralRole.PROOF),
    (StructuralRole.THEOREM, StructuralRole.WORKED_SOLUTION),
    (StructuralRole.EXERCISE, StructuralRole.WORKED_SOLUTION),
    (StructuralRole.PROBLEM_STATEMENT, StructuralRole.EXERCISE),
    (StructuralRole.PROBLEM_STATEMENT, StructuralRole.WORKED_SOLUTION),
    (StructuralRole.DEFINITION, StructuralRole.EXAMPLE),
    (StructuralRole.THEOREM, StructuralRole.EXAMPLE),
)

#: Read as *text order*, never as a claimed relation. D11 refuses to infer
#: `PROOF_OF` from adjacency --- only a `\\ref` yields a relation, at confidence
#: 1.0 --- and nothing here overturns that. A chunker may use the fact that two
#: units sit next to each other; it may not conclude that one proves the other.
#:
#: It lives here rather than in `scripts/corpus_stats.py`, which measured
#: couple adjacency first, because `chunking/unit_aware.py` now acts on the same
#: list and two copies would let the measurement and the chunker disagree about
#: what a couple is.


class UnitRelation(StrEnum):
    """Inferred relation between two structural units.

    RQ1 asks where chunking severs *composite* didactic units
    (theorem-proof, definition-theorem-example). Those composites only exist if
    the relations between units are represented explicitly.
    """

    PROOF_OF = "proof_of"
    EXAMPLE_OF = "example_of"
    EXERCISE_FOR = "exercise_for"
    CONTINUES = "continues"  # same unit split across pages/columns by extraction
    # An explicit cross-reference (\ref in a LaTeX source). Unlike the relations
    # above it says *that* two units are related without saying how, which is
    # exactly what the markup states and no more.
    REFERENCES = "references"


class SeveranceSide(StrEnum):
    """Which end of a structural unit a chunk boundary cut off.

    ``HEAD`` means the chunk starts inside the unit (the unit's opening is
    missing); ``TAIL`` means the chunk ends inside it; ``BOTH`` means the chunk
    is strictly interior to a unit larger than the chunk.
    """

    HEAD = "head"
    TAIL = "tail"
    BOTH = "both"


class VerifiabilityStratum(StrEnum):
    """Chapter 2, §2.7.3. Every evaluation item belongs to exactly one."""

    FULLY = "fully_verifiable"
    PARTIALLY = "partially_verifiable"
    NOT = "not_verifiable"


class Instrument(StrEnum):
    """How a correctness judgement was produced.

    Kept alongside the stratum because "certified by a CAS" and "judged by an
    LLM" are different kinds of measurement and must not be averaged together.
    """

    CAS = "cas"
    LLM_JUDGE = "llm_judge"
    HUMAN = "human"
    EXACT_MATCH = "exact_match"


class ClaimKind(StrEnum):
    """The decidable question a formal claim reduces to.

    The set was fixed against the corpus rather than assembled from §2.7.3's
    prose alone (see ``docs/DECISIONS.md`` D15). Two things that measurement
    changed:

    * the GAL course is only partly "compute a number". Most worked solutions
      ask the student to *exhibit an object* (a basis) or *decide a property*
      (independence, orthogonality, diagonalisability), and those have **no
      unique answer** --- any basis will do. Comparing them against a reference
      would refute correct work, so they are checked as properties instead. The
      two families are separated below because their verification differs in
      shape, not merely in difficulty;
    * the exercise book devotes two chapters to analytic geometry, which no
      earlier version of this enum represented at all.

    ``OTHER`` routes an unclassifiable claim to abstention rather than coercing
    it into a check that does not fit it.
    """

    # -- value claims: a reference or canonical value exists to compare against
    EQUALITY = "equality"
    MATRIX_EQUALITY = "matrix_equality"
    #: "A si riduce a B": the step every Gaussian elimination is made of (D66).
    #: Distinct from equality, and the distinction is the whole point --- the
    #: matrix before a row operation is *not* the one after it.
    ROW_EQUIVALENCE = "row_equivalence"
    DETERMINANT_VALUE = "determinant_value"
    TRACE_VALUE = "trace_value"
    RANK = "rank"
    NULLITY = "nullity"
    DIMENSION = "dimension"
    CHARACTERISTIC_POLYNOMIAL = "characteristic_polynomial"
    EIGENVALUES = "eigenvalues"
    MATRIX_INVERSE = "matrix_inverse"
    LINEAR_MAP_MATRIX = "linear_map_matrix"
    INNER_PRODUCT_VALUE = "inner_product_value"
    NORM_VALUE = "norm_value"
    DISTANCE_VALUE = "distance_value"
    ANGLE_VALUE = "angle_value"

    # -- property claims: the answer is not unique; the property is checked and
    # no reference is consulted. Comparing these to a reference is a bug.
    LINEAR_INDEPENDENCE = "linear_independence"
    BASIS = "basis"
    SPANS = "spans"
    SUBSPACE_EQUALITY = "subspace_equality"
    MEMBERSHIP = "membership"
    INVERTIBILITY = "invertibility"
    DIAGONALISABILITY = "diagonalisability"
    EIGENVECTORS = "eigenvectors"
    ORTHOGONAL_SET = "orthogonal_set"
    SOLUTION_SET = "solution_set"

    # -- analytic geometry (exercise book chapters 4-5)
    LINE_EQUATION = "line_equation"
    PLANE_EQUATION = "plane_equation"
    POINT_INCIDENCE = "point_incidence"
    RELATIVE_POSITION = "relative_position"
    INTERSECTION = "intersection"
    CONIC_CLASSIFICATION = "conic_classification"
    CONIC_CANONICAL_FORM = "conic_canonical_form"

    # -- parametric questions ("dire per quali valori di h ...")
    #
    # The complete answer to such a question is a SET, and until this kind
    # existed there was no way to assert one: a generator could only substitute
    # each value it had found and emit one ordinary claim per substitution.
    # Those claims are true, and none of them says "and no other value works",
    # so a solution finding one root of two verified on its single true claim.
    # See `verification/parameters.py`.
    PARAMETER_VALUES = "parameter_values"

    #: Two equations with the same solutions --- a STEP of solving, which
    #: `EQUALITY` reads as an identity and therefore abstains on, or refutes
    #: (D76).
    EQUATION_EQUIVALENCE = "equation_equivalence"
    OTHER = "other"


class ClaimSyntax(StrEnum):
    """Serialisation of ``FormalClaim.expression``.

    DECIDED: the generator emits ``CLAIM_JSON``. LaTeX was measured and rejected
    as an IR --- ``parse_latex`` does not merely fail on linear-algebra notation,
    it succeeds with the wrong semantics (``\\det A`` becomes a product of four
    symbols, ``A^{-1}`` a reciprocal, ``AB \\neq BA`` the constant ``False``).
    A raised exception is safe because it routes to ABSTAINED; a silent misparse
    manufactures a VERIFIED that nothing backs. The rationale and the measurement
    behind it are recorded in ``docs/DECISIONS.md``, D14.

    ``LATEX`` and ``SYMPY_SREPR`` were removed rather than left unused: an
    unusable member of this enum is an invitation to route a claim through a
    path that was measured not to work.
    """

    UNSPECIFIED = "unspecified"

    # The decided IR: a structured claim whose operator is a declared field
    # rather than a token a parser has to recognise, carrying its own symbol
    # declarations. Those declarations are what make it checkable that a parse
    # produced only the symbols it was supposed to.
    CLAIM_JSON = "claim_json"

    # Infix expression syntax, for claim leaves and for benchmark reference
    # answers that are natively infix (UGMathBench answers are `-x1+(-6)*x2`,
    # `35/2`, not LaTeX). Parsed against an explicit symbol table, never with a
    # bare ``sympify``: SymPy's default namespace silently resolves `N`, `E`,
    # `I` and `beta` to built-ins rather than to symbols.
    PYTHON_EXPR = "python_expr"


class VerificationOutcome(StrEnum):
    """Outcome of a verification attempt.

    ``ABSTAINED`` is not a polite failure: symbolic zero-equivalence is
    undecidable in general, and a timeout or an unparseable claim is *not*
    evidence of incorrectness. Collapsing ABSTAINED into "incorrect" would
    inflate the error rate attributed to the generator; collapsing it into
    "correct" would inflate reliability. It is reported separately.
    """

    VERIFIED = "verified"
    REFUTED = "refuted"
    ABSTAINED = "abstained"
    ERROR = "error"  # the tool itself failed (crash, OOM); not a claim about math


def worst_outcome(outcomes: Sequence[VerificationOutcome]) -> VerificationOutcome | None:
    """The outcome that governs a group: ``REFUTED > ERROR > ABSTAINED > VERIFIED``.

    A **settled methodological decision, not a placeholder** (D3). It applies
    wherever outcomes combine --- the entries of a compared matrix, the claims in
    a step, the steps in a solution --- and it lives here, beside
    ``VerificationOutcome``, so that every caller shares one implementation. A
    second copy that drifted would change reliability numbers without anyone
    editing a rule.

    One refuted claim refutes the group: it contains a false statement. An
    abstention dominates a verification, so a group is certified only when
    *every* member was decided --- a partly checked step is not a checked step.

    This deliberately makes abstention costly. The alternative rule (verified if
    any member verified and none refuted) inflates reliability by construction,
    because it reports as certified a group whose undecided parts were never
    measured. Changing it changes every reliability number in the thesis and
    needs an argument in the text, not just an edit here.

    Returns ``None`` for an empty group: nothing was measured, which is not the
    same as anything being verified.
    """
    if not outcomes:
        return None
    if VerificationOutcome.REFUTED in outcomes:
        return VerificationOutcome.REFUTED
    if VerificationOutcome.ERROR in outcomes:
        return VerificationOutcome.ERROR
    if VerificationOutcome.ABSTAINED in outcomes:
        return VerificationOutcome.ABSTAINED
    return VerificationOutcome.VERIFIED


class AbstentionReason(StrEnum):
    """Why a verification could not decide. Required whenever ABSTAINED."""

    UNDECIDABLE = "undecidable"  # no decision procedure / simplification exhausted
    TIMEOUT = "timeout"
    UNPARSEABLE = "unparseable"  # claim could not be read into the CAS
    UNSUPPORTED_CLAIM_KIND = "unsupported_claim_kind"
    NO_FORMAL_CLAIM = "no_formal_claim"  # step is prose only -> Validator's job
    MISSING_REFERENCE = "missing_reference"  # no reference value to check against


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------


class ComponentProvenance(_Model):
    """How a given artefact was produced.

    Every protocol method that yields a measurable output returns this alongside
    the output. Without it a number in ``results/`` cannot be attributed to a
    configuration, and per the repository conventions it then cannot enter the
    thesis.
    """

    component: str  # pipeline stage, e.g. "chunker", "retriever", "verifier"
    implementation: str  # fully-qualified class name of the concrete component
    config_hash: str  # hash of the resolved component config (see config.py)
    version: str | None = None  # implementation version, if it has one
    model_id: str | None = None  # provider-agnostic model identifier
    model_version: str | None = None  # pinned revision/snapshot, when exposed
    parameters: Mapping[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------

_SHA256_LEN = 64


def validate_sha256(value: str) -> str:
    """Normalise a SHA-256 hex digest, or raise.

    Shared by every place a digest is accepted --- model fields here and the
    corpus manifest parser --- so "what counts as a digest" is answered once. A
    digest that was typed rather than computed defeats the integrity check it
    exists to perform, and it must fail at the same point everywhere.
    """
    normalised = value.strip().lower()
    if len(normalised) != _SHA256_LEN or any(c not in "0123456789abcdef" for c in normalised):
        raise ValueError(f"not a SHA-256 hex digest: {value!r}")
    return normalised


class SourceDocument(_Model):
    """Provenance record for one corpus file. **Holds no corpus text.**

    This model is safe to serialise into a versioned path: it records where a
    file came from and how to check its integrity, never what it says. The
    absence of a text field is the point --- ``extra="forbid"`` prevents one from
    being bolted on later.

    ``relative_path`` is relative to the (gitignored, runtime-configured) data
    root so that manifests stay machine-independent.
    """

    document_id: str
    relative_path: str
    sha256: str
    # Optional, for the same reason `ExtractedUnit.page_start` is: **a LaTeX
    # source has no pages until it is compiled**, and both GAL textbooks arrive
    # as authored LaTeX. This field used to be required, which left callers
    # writing `entry.pages or 1` --- a fabricated page count on every document in
    # the corpus, and a fabricated page reference in every citation built from
    # one. `None` says "not paginated", which is the truth about the source.
    page_count: int | None = Field(default=None, ge=1)
    byte_size: int | None = Field(default=None, ge=0)

    # Bibliographic provenance. Recording the ISBN is what makes the corpus
    # reproducible for a reader who obtains the book independently.
    title: str | None = None
    authors: tuple[str, ...] = ()
    publisher: str | None = None
    edition: str | None = None
    year: int | None = None
    isbn: str | None = None
    language: str | None = None
    license_note: str | None = None

    @field_validator("sha256")
    @classmethod
    def _check_sha256(cls, value: str) -> str:
        return validate_sha256(value)

    @field_validator("relative_path")
    @classmethod
    def _check_relative(cls, value: str) -> str:
        if Path(value).is_absolute():
            raise ValueError(
                "relative_path must be relative to the data root; absolute paths leak "
                "machine-specific layout into versioned records"
            )
        return value


class UnitLink(_Model):
    """An *inferred* relation from one structural unit to another."""

    relation: UnitRelation
    target_unit_id: str
    confidence: float = Field(ge=0.0, le=1.0)


class ExtractedUnit(_Model, CorpusDerived):
    """A span of extracted text with its structural role.

    **How reliably the role is known depends on the source, and the model says
    so rather than assuming.** Read from markup in an authored LaTeX source ---
    a `\\begin{theorem}` is a fact, and `LatexExtractor` records confidence 1.0
    --- but inferred from layout in a source that arrives only as rendered PDF,
    where `PdfExtractor` recovers nothing and records 0.0. This docstring used to
    say the corpus *is* rendered PDF and the role is therefore always a
    heuristic; that stopped being true of the GAL sources once they turned out to
    carry authored markup.

    The uncertainty is modelled explicitly and in three parts:

    * ``role`` --- the argmax label, possibly ``UNKNOWN``;
    * ``role_confidence`` --- how much weight that label carries;
    * ``role_posterior`` --- the full distribution, when the detector produces
      one, so that a downstream analysis can be re-run under a different
      decision rule without re-extracting.

    ``inference_method`` records *which* heuristic assigned the label, because
    extraction fidelity is an experimental variable (§3.3) and confounds
    everything downstream.
    """

    unit_id: str
    document_id: str
    text: str

    # Offsets into the document's extracted character stream (not the PDF).
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)

    # Optional because page attribution is not always recoverable: a LaTeX
    # source has no pages until it is compiled. `None` states that honestly;
    # writing 1 as a placeholder would put a fabricated page reference into
    # every citation built from the unit.
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)

    role: StructuralRole
    role_confidence: float = Field(ge=0.0, le=1.0)
    role_posterior: Mapping[StructuralRole, float] | None = None
    inference_method: str

    links: tuple[UnitLink, ...] = ()

    # `\label` handles the source attaches to this unit, in source order.
    #
    # Persisted rather than recomputed. `LatexExtractor` already reads them ---
    # it needs them to resolve `\ref` into `links` --- and then discarded them,
    # so anything wanting to know which named result a unit *is* had to re-scan
    # the unit's text with a second regular expression. Two implementations of
    # one question is how they come to disagree. Empty for a source that has no
    # labels, which is every source that is not authored markup.
    labels: tuple[str, ...] = ()

    # Free-form extraction warnings, e.g. suspected column-merge, dropped glyph
    # runs, math-region fallback. Kept as strings: the taxonomy of extraction
    # failure modes is an empirical finding of §3.3, not something to fix now.
    flags: tuple[str, ...] = ()

    provenance: ComponentProvenance | None = None

    @model_validator(mode="after")
    def _check_spans(self) -> Self:
        if self.char_end < self.char_start:
            raise ValueError("char_end must not precede char_start")
        if (
            self.page_start is not None
            and self.page_end is not None
            and self.page_end < self.page_start
        ):
            raise ValueError("page_end must not precede page_start")
        return self

    @model_validator(mode="after")
    def _check_posterior(self) -> Self:
        if self.role_posterior is not None:
            total = sum(self.role_posterior.values())
            if not 0.99 <= total <= 1.01:
                raise ValueError(f"role_posterior must sum to 1.0, got {total!r}")
        return self

    def is_confidently(self, role: StructuralRole, *, threshold: float) -> bool:
        """Whether the unit carries ``role`` above an explicit threshold.

        DESIGN: no default threshold. Any cut-off is an experimental parameter
        and must come from a config, not from a library default that would
        silently become a hidden constant in a reported number.
        """
        return self.role is role and self.role_confidence >= threshold


class ExtractionReport(_Model):
    """Per-document extraction fidelity summary (thesis §3.3).

    Counts only --- no extracted text --- so it is safe to version. Fields are
    containers; nothing here is populated with an illustrative value anywhere in
    this codebase.
    """

    document_id: str
    units_extracted: int = Field(ge=0)
    characters_extracted: int = Field(ge=0)
    pages_with_no_text: tuple[int, ...] = ()
    units_by_role: Mapping[StructuralRole, int] = Field(default_factory=dict)
    unknown_role_fraction: float | None = Field(default=None, ge=0.0, le=1.0)
    warnings: tuple[str, ...] = ()
    provenance: ComponentProvenance


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------


class SeveredUnit(_Model):
    """Record of a structural unit that a chunk boundary cut through.

    This is the raw material of the RQ1 boundary analysis: "how often does
    strategy X cut a theorem away from its proof". It is recorded at chunking
    time because recomputing it later would require reconstructing the exact
    unit offsets a given strategy saw, which is precisely the thing that varies
    between strategies.
    """

    unit_id: str
    role: StructuralRole
    side: SeveranceSide
    retained_characters: int = Field(ge=0)
    unit_characters: int = Field(ge=1)

    @model_validator(mode="after")
    def _check_retained(self) -> Self:
        if self.retained_characters > self.unit_characters:
            raise ValueError("retained_characters cannot exceed unit_characters")
        return self

    @property
    def retained_fraction(self) -> float:
        return self.retained_characters / self.unit_characters


class ContainedUnit(_Model):
    """A structural unit lying wholly inside a chunk, with its role.

    The role is here for one reason: without it D45 cannot be enforced (D54). That
    decision keeps worked solutions out of the retrieval index, and a
    :class:`Retriever` is handed chunks, not units --- so whatever a chunk does
    not record about its own contents, the index cannot check.

    A chunk *inside* a solution reports it under ``severed_units``, which has
    carried a role all along. A chunk that *contains* a whole solution reports it
    here, and until this model existed that was a bare id: the commoner case was
    the invisible one. Two parallel tuples of ids and roles were considered and
    rejected --- lengths and order that must agree are a defect a model makes
    impossible.
    """

    unit_id: str
    role: StructuralRole


class Chunk(_Model, CorpusDerived):
    """A retrievable span of corpus text plus its boundary accounting.

    ``contained_units`` and ``severed_units`` are first-class fields, not
    derived-on-demand: RQ1 compares chunking strategies precisely on where they
    break definition-theorem-example and theorem-proof groupings, and that
    comparison must read the same numbers the retriever was actually built from.
    """

    chunk_id: str
    document_id: str
    text: str
    ordinal: int = Field(ge=0)  # position of the chunk within the document

    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)

    strategy: str  # human-readable strategy label, e.g. "fixed_size"
    contained_units: tuple[ContainedUnit, ...] = ()  # units wholly inside this chunk
    severed_units: tuple[SeveredUnit, ...] = ()  # units this chunk cuts through

    provenance: ComponentProvenance

    @model_validator(mode="after")
    def _check_disjoint(self) -> Self:
        contained = {c.unit_id for c in self.contained_units}
        severed = {s.unit_id for s in self.severed_units}
        overlap = contained & severed
        if overlap:
            raise ValueError(f"units cannot be both contained and severed: {sorted(overlap)}")
        if len(contained) != len(self.contained_units):
            raise ValueError("contained_units contains duplicate unit ids")
        if len(severed) != len(self.severed_units):
            raise ValueError("severed_units contains duplicate unit ids")
        if self.char_end < self.char_start:
            raise ValueError("char_end must not precede char_start")
        return self

    @property
    def n_characters(self) -> int:
        return self.char_end - self.char_start


# ---------------------------------------------------------------------------
# Evaluation items
# ---------------------------------------------------------------------------


class ContentRef(_Model):
    """A pointer to text held **outside** version control.

    Problem statements and reference solutions are derived from the book and
    regenerated from it (D47); only a pointer and an integrity checksum are
    versioned. A checksum of a text is not the
    text, so ``sha256`` is safe to commit and lets a run assert it read the same
    item the metadata describes.
    """

    relative_path: str  # relative to a runtime-configured, gitignored content root
    key: str | None = None  # key within the file, when it holds many items
    sha256: str | None = None

    @field_validator("relative_path")
    @classmethod
    def _check_relative(cls, value: str) -> str:
        if Path(value).is_absolute():
            raise ValueError("relative_path must be relative to the content root")
        if ".." in Path(value).parts:
            raise ValueError("relative_path must not escape the content root")
        return value

    @field_validator("sha256")
    @classmethod
    def _check_sha256(cls, value: str | None) -> str | None:
        return None if value is None else validate_sha256(value)

    def resolve(self, content_root: Path) -> Path:
        """Resolve against a runtime content root, refusing versioned locations.

        Reading is guarded as well as writing: if the content root has been
        pointed at a versioned directory, the corpus text is one ``git add`` away
        from being committed, and the failure should happen now.
        """
        from linalg_rag.safety import assert_not_versioned

        resolved = (content_root / self.relative_path).resolve()
        assert_not_versioned(resolved, reason="evaluation item content")
        return resolved


class EvaluationItem(_Model):
    """One evaluation item: **metadata only**, safe to version.

    Problem text and reference solution live behind ``problem_ref`` /
    ``reference_solution_ref`` and are loaded at runtime from a gitignored root.
    The verifiability stratum is a property of the item, fixed when the item is
    curated, because correctness is reported per stratum and the partition must
    not be able to shift between runs.
    """

    item_id: str
    topic: str  # curricular topic label, e.g. "eigenvalues"
    syllabus_refs: tuple[str, ...] = ()  # ids into eval_sets/syllabus/checklist.yaml
    stratum: VerifiabilityStratum

    problem_ref: ContentRef
    reference_solution_ref: ContentRef | None = None

    # Expected claim kinds, when known at curation time. Lets the harness assert
    # that a FULLY stratum item actually reduces to something the CAS can check.
    expected_claim_kinds: tuple[ClaimKind, ...] = ()

    provenance_note: str | None = None  # e.g. "past exam, 2019 session" (not text)
    difficulty: str | None = None

    @model_validator(mode="after")
    def _check_stratum_consistency(self) -> Self:
        if self.stratum is VerifiabilityStratum.NOT and self.expected_claim_kinds:
            raise ValueError(
                "an item in the NOT-verifiable stratum must not declare expected claim "
                "kinds: if it reduces to a decidable check it belongs in another stratum"
            )
        return self


# ---------------------------------------------------------------------------
# Solutions
# ---------------------------------------------------------------------------


class FormalClaim(_Model):
    """A machine-checkable assertion extracted from one solution step.

    Separating the claim from the prose is what makes step-level verification
    possible: the CAS certifies the *formalised* claim, never the prose that
    produced it (§2.7.3, partially-verifiable stratum).
    """

    claim_id: str
    kind: ClaimKind
    expression: str
    syntax: ClaimSyntax = ClaimSyntax.UNSPECIFIED
    # Prose assumptions carried from the problem statement that are **not**
    # formalised: "the matrix is real", "n > 2", context a reader needs.
    #
    # Kept deliberately, as prose the CAS never reads (D20).
    # The CAS never reads this. Once the IR was decided (D14) the machine-facing
    # assumptions -- the field and the symbol declarations -- moved inside the
    # CLAIM_JSON payload, where they are typed and where the guards can act on
    # them. Anything here is for the LLM judge and for human coding. Passing a
    # string from this field to the verifier would reintroduce exactly the
    # parse-the-prose problem the IR exists to remove.
    assumptions: tuple[str, ...] = ()


class SolutionStep(_Model, CorpusDerived):
    """One step of a solution, independently verifiable where possible.

    Step-level rather than answer-level structure is a hard design requirement
    (D5):
    perfect determinant accuracy coexists with eigenvalue collapse at the same
    dimension, so a correct final answer is not evidence that the derivation was
    correct, and a correct sub-result is not evidence that the composition is.

    A step with no ``claims`` is not a modelling failure --- it is a step that
    falls outside symbolic reach and must be routed to the ``Validator``.
    """

    step_index: int = Field(ge=0)
    statement: str  # the prose shown to the student
    claims: tuple[FormalClaim, ...] = ()
    depends_on: tuple[int, ...] = ()  # indices of steps this one builds on
    is_final: bool = False

    @model_validator(mode="after")
    def _check_dependencies(self) -> Self:
        for dep in self.depends_on:
            if dep >= self.step_index:
                raise ValueError(
                    f"step {self.step_index} depends on step {dep}: dependencies must "
                    "refer to earlier steps"
                )
        return self


class ToolCall(_Model):
    """One agent tool invocation, recorded for the RQ2 trace.

    RQ2 asks what a verify-and-regenerate configuration buys and at what latency
    cost; that question is unanswerable without a record of how many times the
    agent chose to retrieve or verify. Retrieval attribution (curricular
    alignment) reads the same trace.
    """

    sequence: int = Field(ge=0)  # position in the agent's trace
    tool_name: str
    arguments: Mapping[str, Any] = Field(default_factory=dict)
    latency_ms: float | None = Field(default=None, ge=0.0)
    succeeded: bool = True
    summary: str | None = None  # short, non-verbatim description of the result


class Solution(_Model, CorpusDerived):
    """A candidate solution: an ordered sequence of steps plus its agent trace.

    A *sequence of steps*, not an answer with working attached: verification is
    step-level, never answer-level (D5). A verified sub-result does not entail a
    verified composition, so there is no single place an answer could be checked.
    """

    solution_id: str
    item_id: str
    steps: tuple[SolutionStep, ...]
    tool_calls: tuple[ToolCall, ...] = ()
    retrieved_chunk_ids: tuple[str, ...] = ()  # basis for retrieval attribution
    regeneration_count: int = Field(default=0, ge=0)
    latency_ms: float | None = Field(default=None, ge=0.0)
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    provenance: ComponentProvenance

    @model_validator(mode="after")
    def _check_step_indices(self) -> Self:
        expected = list(range(len(self.steps)))
        actual = [s.step_index for s in self.steps]
        if actual != expected:
            raise ValueError(f"step indices must be contiguous from 0, got {actual}")
        return self

    @model_validator(mode="after")
    def _check_claim_ids_are_unique(self) -> Self:
        """A claim id identifies one claim in one solution, or it identifies
        nothing.

        DESIGN: this invariant was load-bearing long before it was checked.
        `VerificationResult.claim_id` is how an outcome finds its way back to the
        claim it came from, `solution_correctness` takes a
        ``Mapping[claim_id, outcome]``, and `final_claim_ids` selects the answer
        out of that mapping. Every one of those is a lookup by id.

        Unchecked, a duplicate did not raise --- it **erased an outcome**. Two
        claims sharing an id collapsed into one entry, the later overwriting the
        earlier, so a REFUTED claim followed by a VERIFIED one left a derivation
        reported as VERIFIED under D3's worst-outcome rule. That is a false
        certification produced by a bookkeeping detail, which is the failure this
        package exists to prevent, so the duplicate is refused at construction
        rather than discovered in a table.
        """
        seen: set[str] = set()
        for step in self.steps:
            for claim in step.claims:
                if claim.claim_id in seen:
                    raise ValueError(
                        f"claim id {claim.claim_id!r} appears more than once in solution "
                        f"{self.solution_id!r}. Ids are how a verification outcome finds "
                        "its claim again; a duplicate silently drops one outcome and can "
                        "report a refuted derivation as verified."
                    )
                seen.add(claim.claim_id)
        return self

    @property
    def final_step(self) -> SolutionStep | None:
        for step in reversed(self.steps):
            if step.is_final:
                return step
        return None


class VerificationResult(_Model):
    """Outcome of verifying one claim.

    DESIGN: ``__bool__`` deliberately raises. The whole point of the
    three-outcome model is that "could not decide" is distinguishable from
    "incorrect"; ``if result:`` would silently re-collapse it to a boolean and is
    exactly the bug this type exists to prevent. Callers must branch on
    ``outcome`` explicitly.
    """

    claim_id: str
    outcome: VerificationOutcome
    step_index: int | None = Field(default=None, ge=0)
    abstention_reason: AbstentionReason | None = None
    detail: str | None = None  # diagnostic message from the tool
    counterexample: str | None = None  # witness for a REFUTED claim, when available
    elapsed_ms: float | None = Field(default=None, ge=0.0)
    provenance: ComponentProvenance

    @model_validator(mode="after")
    def _check_abstention(self) -> Self:
        if self.outcome is VerificationOutcome.ABSTAINED and self.abstention_reason is None:
            raise ValueError(
                "an ABSTAINED result must state why it could not decide: an unexplained "
                "abstention is indistinguishable from a silent failure"
            )
        if self.outcome is not VerificationOutcome.ABSTAINED and self.abstention_reason is not None:
            raise ValueError("abstention_reason is only meaningful for ABSTAINED outcomes")
        if self.outcome is not VerificationOutcome.REFUTED and self.counterexample is not None:
            raise ValueError("counterexample is only meaningful for REFUTED outcomes")
        return self

    def __bool__(self) -> bool:  # pragma: no cover - defensive
        raise TypeError(
            "VerificationResult has no truth value: ABSTAINED is not False. "
            "Branch on `result.outcome` explicitly."
        )


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

EmbeddingVector = tuple[float, ...]


class RetrievedChunk(_Model):
    """One ranked retrieval hit.

    ``chunk`` is optional so that a result set can be logged by id alone: the
    chunk text is corpus-derived and must not be written into a versioned path.
    """

    chunk_id: str
    rank: int = Field(ge=0)
    score: float
    chunk: Chunk | None = None


class RetrievalResult(_Model):
    """A ranked result list plus enough metadata to reconstruct how it was made."""

    query: str
    hits: tuple[RetrievedChunk, ...]
    k: int = Field(ge=1)
    latency_ms: float | None = Field(default=None, ge=0.0)
    provenance: ComponentProvenance

    @model_validator(mode="after")
    def _check_ranks(self) -> Self:
        ranks = [hit.rank for hit in self.hits]
        if ranks != sorted(ranks):
            raise ValueError("hits must be ordered by ascending rank")
        return self

    def chunk_ids(self) -> Sequence[str]:
        return [hit.chunk_id for hit in self.hits]

    @property
    def __corpus_derived__(self) -> bool:
        """Whether this result actually carries corpus text --- computed, not fixed.

        `RetrievedChunk.chunk` is optional precisely so a result can be logged by
        id alone, so the same class is corpus-free in one instance and not in the
        next. `safety.carries_corpus_content` reads this marker with `getattr`
        and does not walk nested sequences --- a deliberate choice argued in its
        own docstring --- which left a result holding chunks invisible to the
        guard. A property answers per instance, which a class attribute cannot,
        and makes the shallow check exact here at no traversal cost.
        """
        return any(hit.chunk is not None for hit in self.hits)
