"""Benchmark reference answers, and which of them the CAS is allowed to see.

The gap this closes is not subtle. Both benchmark harnesses loaded their
reference answers and passed them to nothing: `evaluate_umath` read
``golden_answer``, `evaluate_ugmath` read ``answers``, and the verifier only ever
saw the claims the *generator* wrote about itself. A model emitting ``1 = 1`` as
its final claim scored VERIFIED. Whatever those runs would have measured, it was
not agreement with the benchmark.

**A reference answer is not a claim, and most of them are not expressions.**
That is the whole difficulty, and it is why routing lives here rather than in
each harness:

* U-MATH's ``golden_answer`` is a prose paragraph with inline ``$...$`` math,
  often several numbered sub-answers in one field, and its recurring shape is
  ``$problem$ = $answer$`` --- where the first span restates the *question*.
  Taking "the math in the field" would compare the problem text.
* UGMathBench ships a list of natively infix strings with a parallel
  ``answer_type`` per element. A large minority of those types are not
  expressions at all: multiple-choice labels, truth values, free text.

Two observations from the exports decided the design, and both are the kind that
would otherwise have been discovered as a wrong number:

1. ``'='`` and ``'0'`` occur as *values* of multiple-choice answers. Those are
   precisely the inputs D14 measured a parser mis-reading rather than refusing.
   A choice must never be handed to the CAS as an expression.
2. One item's ``answers`` and ``answer_types`` have **different lengths** in all
   three of its variants, while `UGMathItem` documents them as parallel. Zipping
   them --- the obvious implementation --- pairs a value with the wrong type from
   that point on, which routes it to the wrong instrument silently. So the
   adapter refuses instead.

**What the CAS decides here, and what it declines.** ``SCALAR``, ``RELATION``
and ``TUPLE`` are symbolic questions and are answered symbolically. ``CHOICE``
and ``TRUTH`` are decidable --- ``'A'`` against ``'A'`` is not hard --- but not
*symbolically*, and this module abstains on them rather than returning a verdict
the CAS did not produce. Counting a string match inside a CAS-certified figure
would inflate the fully-verifiable stratum with items the CAS never touched,
which is the one thing §2.7.3 exists to prevent. :func:`same_choice` and
:func:`normalise_truth` are exported so a harness can decide them under a
*different* instrument and report them in their own row (D1).

Nothing here parses LaTeX. A U-MATH span that is not already ASCII-infix is
marked ``OPAQUE`` with the reason named, because reducing it to a checkable
claim needs claim extraction on the reference side --- a model's job, and no
backend is registered.

**A known limit, left open deliberately.** An equation reference is compared as
the difference of its sides, exactly. So ``2*x1+2*x2+6*x3 = 0`` against
``x1+x2+3*x3 = 0`` --- the same solution set, a different expression ---
ABSTAINS. Whether a rescaled equation is the same answer is a didactic
convention, of exactly the kind D16 refuses to settle inside library code:
refuting would punish correct work for the constant it happened to choose, and
normalising to verify would fix the convention in a place nobody would look for
it. If a run wants those decided, the normalisation is a declared and reported
parameter, not a default.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from enum import StrEnum

from sympy import Basic, Integer

from linalg_rag.types import AbstentionReason, FrozenModel, VerificationOutcome, worst_outcome
from linalg_rag.verification.leaves import LeafParseError, parse_leaf
from linalg_rag.verification.numeric import compare_scalars
from linalg_rag.verification.schema import (
    ANSWER_OPERAND,
    ClaimEnvelope,
    ClaimError,
    Operand,
    resolve_matrix,
    resolve_scalar,
)
from linalg_rag.verification.symbols import SymbolTable
from linalg_rag.verification.verdicts import Verdict, abstained, refuted, render, verified

__all__ = [
    "MismatchedAnswerListsError",
    "ReferenceAnswer",
    "ReferenceKind",
    "adapt_ugmath",
    "adapt_umath",
    "check_claim_against_reference",
    "check_reference",
    "check_tuple_reference",
    "compare_unordered",
    "normalise_truth",
    "same_choice",
]


class MismatchedAnswerListsError(ValueError):
    """``answers`` and ``answer_types`` are not parallel for one variant.

    Raised rather than zipped. The shorter list would truncate the pairing and
    every element after the divergence would be routed by another element's
    type --- a numeric answer checked as a multiple choice, or worse a choice
    handed to the CAS. This is not hypothetical: it occurs in the export.
    """


class ReferenceKind(StrEnum):
    """What sort of thing a reference answer is, hence which instrument may
    decide it."""

    #: A single value: number, or an expression in the claim's declared symbols.
    SCALAR = "scalar"
    #: A relation between two sides (``2*x1 + 3*x2 = 0``). Compared as the
    #: difference of its sides, so it is not confused with a Boolean.
    RELATION = "relation"
    #: Several values written as one tuple. Compared elementwise --- never as a
    #: single string, which is what "must not reach the CAS as such" means.
    TUPLE = "tuple"
    #: A label or set of labels from a multiple-choice list. Decidable, not
    #: symbolically.
    CHOICE = "choice"
    #: A truth value, in any of the spellings the export uses.
    TRUTH = "truth"
    #: Not reducible to a checkable form here. Free text, or LaTeX that would
    #: need claim extraction. Always ABSTAINED, with the reason carried.
    OPAQUE = "opaque"


#: How UGMathBench's declared ``answer_type`` maps onto the kinds above. An
#: unknown type falls to ``OPAQUE`` on purpose: guessing ``SCALAR`` for a type
#: nobody has looked at is how a choice reaches the CAS.
UGMATH_TYPE_ROUTING: dict[str, ReferenceKind] = {
    "NV": ReferenceKind.SCALAR,  # numerical value
    "EX": ReferenceKind.SCALAR,  # expression
    "EQ": ReferenceKind.RELATION,  # equation
    "OL": ReferenceKind.TUPLE,  # ordered list
    "UOL": ReferenceKind.TUPLE,  # unordered list
    "MCS": ReferenceKind.CHOICE,  # multiple choice, single
    "MCM": ReferenceKind.CHOICE,  # multiple choice, multiple
    "TF": ReferenceKind.TRUTH,  # true / false
    "OE": ReferenceKind.OPAQUE,  # open ended, free text
}

#: The spellings of true and false the export actually contains. Written out
#: rather than inferred: `bool(value)` would read ``'F'`` and ``'no'`` as true,
#: and a case-folding rule alone would not relate ``'T'`` to ``'TRUE'``. A value
#: absent from here abstains --- the export also stores numbers under ``TF``,
#: and deciding those as truth values would be an invention.
_TRUTH_SPELLINGS: dict[str, bool] = {
    "true": True,
    "t": True,
    "yes": True,
    "y": True,
    "false": False,
    "f": False,
    "no": False,
    "n": False,
}

#: Ordered lists are unordered ones written with parentheses; both arrive as a
#: single bracketed string.
_BRACKETS = (("(", ")"), ("[", "]"), ("{", "}"))

_MATH_SPAN = re.compile(r"\$([^$]+)\$")
_NUMBERED = re.compile(r"(?m)^\s*\d+[.)]\s*")
#: What may be handed to the leaf parser without a LaTeX conversion: digits,
#: the usual arithmetic, and declared identifiers. Deliberately narrow --- the
#: point is to admit ``35/2`` and refuse ``\frac{3}{2}``, not to be clever.
_ASCII_INFIX = re.compile(r"^[A-Za-z0-9_+\-*/^().,= \t]+$")


class ReferenceAnswer(FrozenModel):
    """One reference sub-answer, routed but not yet parsed.

    Parsing is deferred to :func:`check_reference` because a reference has no
    symbol table of its own: ``-x1+(-6)*x2`` names symbols the benchmark never
    declares. They are resolved against the **claim's** table, which is the
    right reading --- if the reference cannot be written in the symbols the
    claim declared, the two are not talking about the same objects, and the
    existing symbol-closure guard says so instead of inventing names (D14).
    """

    raw: str
    declared_type: str | None = None
    kind: ReferenceKind
    #: Whether the components of a ``TUPLE`` have to appear in this order.
    #: ``UOL`` says they do not, and §2.7.3 requires the same freedom for
    #: eigenvalues --- "up to normalization and ordering". Ignored by every other
    #: kind.
    ordered: bool = True
    #: Why this is not CAS-checkable, when it is not. Carried into the verdict's
    #: ``detail`` so an abstention says which of several reasons produced it,
    #: without adding an `AbstentionReason` member (D14's convention).
    note: str | None = None


# ---------------------------------------------------------------------------
# Adapters
# ---------------------------------------------------------------------------


def adapt_ugmath(
    answers: Sequence[str],
    answer_types: Sequence[str],
) -> tuple[ReferenceAnswer, ...]:
    """Route one variant's sub-answers by their declared type.

    Refuses a length mismatch (see :class:`MismatchedAnswerListsError`).
    """
    if len(answers) != len(answer_types):
        raise MismatchedAnswerListsError(
            f"{len(answers)} answers against {len(answer_types)} answer types. They are "
            "documented as parallel and are not; pairing them positionally would route "
            "values by another value's type. Fix the export or the item, do not zip."
        )
    return tuple(
        ReferenceAnswer(
            raw=answer,
            declared_type=declared,
            kind=UGMATH_TYPE_ROUTING.get(declared, ReferenceKind.OPAQUE),
            ordered=declared != "UOL",
            note=(
                None
                if declared in UGMATH_TYPE_ROUTING
                else f"answer_type {declared!r} is not in the routing table"
            ),
        )
        for answer, declared in zip(answers, answer_types)
    )


def adapt_umath(golden_answer: str) -> tuple[ReferenceAnswer, ...]:
    """Segment a U-MATH ``golden_answer`` into sub-answers and route each.

    Three shapes, in the order they are recognised:

    * **numbered** --- ``1. $6$\\n2. $25{,}000$``. Split first, because the
      alternative (collecting every math span in the field) would flatten five
      answers into five unrelated values with nothing saying which was which.
    * **``$lhs$ = $rhs$``** --- the recurring form where the left span restates
      the problem. The **last** span is the answer; taking the first would
      compare the question.
    * **a single span**, possibly after a label (``Slope: $30$``).

    Whatever survives is checked for being ASCII-infix. LaTeX is *not* converted
    --- ``\\frac{3}{2}`` becomes ``OPAQUE``, because turning it into a claim is
    extraction work that needs a model, and feeding it to a LaTeX parser is what
    D14 measured going silently wrong.
    """
    text = golden_answer.strip()
    if not text:
        return (ReferenceAnswer(raw=golden_answer, kind=ReferenceKind.OPAQUE, note="empty"),)

    segments = _split_numbered(text)
    return tuple(_route_umath_segment(segment) for segment in segments)


def _split_numbered(text: str) -> list[str]:
    parts = _NUMBERED.split(text)
    # `split` leaves whatever preceded the first marker in parts[0]. That was
    # assumed to be the empty string when the field *is* a numbered list, and on
    # 17 of U-MATH's 150 items it is not: the field opens with a sentence ("The
    # solutions to the given equations are:") and it was surviving as
    # sub-answer 0. Every real answer then sat one position late, so the join
    # compared the model's first answer against a prose header and its second
    # against the reference for its first --- **decided, and wrong**. On this
    # item the model had all six sub-answers right and the run recorded the
    # answer as refuted.
    lead, rest = parts[0].strip(), [part.strip() for part in parts[1:] if part.strip()]
    if not rest:
        return [text]
    # Dropped only when it carries no mathematics. A leading span could itself
    # be an answer ("Slope: $30$"), and discarding that would misalign the list
    # in the other direction --- trading one silent shift for another.
    if lead and not _MATH_SPAN.search(lead):
        return rest
    segments = ([lead] if lead else []) + rest
    return segments if len(segments) > 1 else [text]


def _route_umath_segment(segment: str) -> ReferenceAnswer:
    spans = _MATH_SPAN.findall(segment)
    if not spans:
        return ReferenceAnswer(
            raw=segment,
            kind=ReferenceKind.OPAQUE,
            note="no math span: the answer is prose and needs claim extraction",
        )
    # The last span, never the first: `$expr$ = $value$` puts the problem on the
    # left, and `Slope: $30$` puts the label outside the math entirely.
    candidate = spans[-1].strip()
    if not _ASCII_INFIX.match(candidate):
        return ReferenceAnswer(
            raw=candidate,
            kind=ReferenceKind.OPAQUE,
            note="LaTeX notation: reducing it to a claim needs extraction, and parsing "
            "it as LaTeX is the failure mode D14 measured",
        )
    if "=" in candidate:
        return ReferenceAnswer(raw=candidate, kind=ReferenceKind.RELATION)
    return ReferenceAnswer(raw=candidate, kind=ReferenceKind.SCALAR)


# ---------------------------------------------------------------------------
# Non-symbolic comparisons, exported so a harness can report them separately
# ---------------------------------------------------------------------------


def normalise_truth(value: str) -> bool | None:
    """A truth value in any spelling the export uses, or ``None``.

    ``None`` means "this is not a truth value", which the export does produce:
    numbers are stored under ``TF``. Returning a bool for those would be an
    invention, and it would be scored.
    """
    return _TRUTH_SPELLINGS.get(value.strip().casefold())


def same_choice(claimed: str, reference: str) -> bool:
    """Whether two multiple-choice answers are the same choice.

    Whitespace and case are normalised; nothing else is. A multi-select answer
    (``'BCE'``) is compared as a **set of letters** so that ``'BCE'`` and
    ``'ECB'`` agree, which is what selecting the same options means --- but only
    when both sides are letters, since the export also stores whole words
    (``'LINEARLY_DEPENDENT'``) and ``'an acute angle'`` under the same type, and
    set-comparing those would make anagrams equal.
    """
    left, right = claimed.strip().casefold(), reference.strip().casefold()
    if left.isalpha() and right.isalpha() and len(left) > 1 and len(right) > 1:
        return set(left) == set(right)
    return left == right


# ---------------------------------------------------------------------------
# The symbolic check
# ---------------------------------------------------------------------------


def check_reference(
    reference: ReferenceAnswer,
    claimed: Basic,
    *,
    table: SymbolTable,
    tolerance: float | None,
    seconds: float,
) -> Verdict:
    """Decide ``claimed`` against ``reference``, or say why the CAS cannot.

    Only ``SCALAR``, ``RELATION`` and ``TUPLE`` are symbolic questions. The rest
    abstain here by design, with the reason named --- see the module docstring
    for why a string match must not be reported as a symbolic certification.
    """
    if reference.kind is ReferenceKind.OPAQUE:
        return abstained(
            AbstentionReason.UNPARSEABLE,
            "reference is not reducible to a checkable form: "
            f"{reference.note or 'no reason recorded'}",
        )
    if reference.kind in (ReferenceKind.CHOICE, ReferenceKind.TRUTH):
        return abstained(
            AbstentionReason.UNPARSEABLE,
            f"reference is a {reference.kind.value} ({render(reference.raw)}), which is "
            "decidable but not symbolically; decide it with same_choice/normalise_truth "
            "and report it under its own instrument, never inside a CAS figure",
        )
    if reference.kind is ReferenceKind.TUPLE:
        return abstained(
            AbstentionReason.UNPARSEABLE,
            "a tuple reference is compared elementwise against a tuple of claimed "
            "values; call check_tuple_reference, not this",
        )

    try:
        expected = _parse_reference(reference, table)
    except LeafParseError as exc:
        return abstained(AbstentionReason.UNPARSEABLE, f"reference could not be read: {exc}")

    if reference.kind is ReferenceKind.RELATION:
        claimed = _as_difference(claimed)
    return compare_scalars(claimed, expected, tolerance=tolerance, seconds=seconds)


def check_tuple_reference(
    reference: ReferenceAnswer,
    claimed: Sequence[Basic],
    *,
    table: SymbolTable,
    tolerance: float | None,
    seconds: float,
) -> Verdict:
    """Compare a tuple reference elementwise.

    A different cardinality is **REFUTED**, not abstained: two tuples of
    different lengths are decidedly not the same tuple, and abstaining would
    hide a real disagreement in the abstention rate.

    ``UOL`` (and eigenvalues, per §2.7.3) compare **up to ordering**; ``OL`` does
    not. The unordered case is not resolved greedily and then reported: see
    :func:`compare_unordered` for why the matching abstains rather than picking
    one whenever a pair could not be decided.
    """
    entries = _tuple_entries(reference.raw)
    if len(entries) != len(claimed):
        return refuted(
            f"the reference has {len(entries)} components and the claim has {len(claimed)}"
        )
    if not reference.ordered:
        return compare_unordered(
            claimed, entries, table=table, tolerance=tolerance, seconds=seconds
        )
    outcomes = []
    for entry, value in zip(entries, claimed):
        element = ReferenceAnswer(raw=entry, kind=ReferenceKind.SCALAR)
        outcomes.append(
            check_reference(element, value, table=table, tolerance=tolerance, seconds=seconds)
        )
    return _combine(outcomes)


def compare_unordered(
    claimed: Sequence[Basic],
    entries: Sequence[str],
    *,
    table: SymbolTable,
    tolerance: float | None,
    seconds: float,
) -> Verdict:
    """Match two collections up to ordering, abstaining rather than guessing.

    §2.7.3 requires eigenvalues to be compared "up to normalization and
    ordering", and an unordered answer list means the same thing. The obvious
    implementation --- greedily pair each reference element with the first
    claimed one that verifies --- is only sound while every pairwise question is
    *decided*. As soon as one comparison abstains, more than one matching is
    consistent with what is known, and committing to one would report an
    arbitrary choice as a result.

    So: pair what can be paired, and if any element is left over **while some
    comparison abstained**, abstain. Only when every comparison was decided is a
    leftover element evidence of disagreement, and then it refutes.
    """
    if len(entries) != len(claimed):
        return refuted(
            f"the reference has {len(entries)} components and the claim has {len(claimed)}"
        )

    unmatched = list(claimed)
    undecided = 0
    for entry in entries:
        element = ReferenceAnswer(raw=entry, kind=ReferenceKind.SCALAR)
        for position, value in enumerate(unmatched):
            verdict = check_reference(
                element, value, table=table, tolerance=tolerance, seconds=seconds
            )
            if verdict.outcome is VerificationOutcome.VERIFIED:
                del unmatched[position]
                break
            if verdict.outcome is not VerificationOutcome.REFUTED:
                undecided += 1
        else:
            if undecided:
                return abstained(
                    AbstentionReason.UNDECIDABLE,
                    f"{render(entry)} matched nothing, but {undecided} comparison(s) could "
                    "not be decided, so more than one pairing is consistent with what is known",
                )
            return refuted(f"nothing in the claim equals the reference component {render(entry)}")
    return verified(f"all {len(entries)} components matched, up to ordering")


def _combine(verdicts: Sequence[Verdict]) -> Verdict:
    """Reduce elementwise verdicts under D3: the worst one governs."""
    if not verdicts:
        return abstained(AbstentionReason.UNPARSEABLE, "the reference had no components")
    outcome = worst_outcome(tuple(v.outcome for v in verdicts))
    if outcome is None:  # pragma: no cover - `verdicts` is non-empty above
        return abstained(AbstentionReason.UNDECIDABLE, "no component produced an outcome")
    # The verdict that produced the governing outcome carries the explanation;
    # a summary that lost it would say "abstained" without saying on what.
    governing = next(v for v in verdicts if v.outcome is outcome)
    return Verdict(
        outcome=outcome,
        abstention_reason=governing.abstention_reason,
        detail=f"component: {governing.detail}",
    )


def _tuple_entries(raw: str) -> tuple[str, ...]:
    text = raw.strip()
    for opening, closing in _BRACKETS:
        if text.startswith(opening) and text.endswith(closing):
            text = text[1:-1]
            break
    return tuple(part.strip() for part in text.split(",") if part.strip())


def _parse_reference(reference: ReferenceAnswer, table: SymbolTable) -> Basic:
    if reference.kind is ReferenceKind.RELATION:
        return _parse_relation(reference.raw, table)
    return parse_leaf(reference.raw, table)


def _parse_relation(text: str, table: SymbolTable) -> Basic:
    left, separator, right = text.partition("=")
    if not separator:
        raise LeafParseError(f"a relation reference needs an '=': {render(text)}", leaf=text)
    return parse_leaf(left, table) - parse_leaf(right, table)


def _as_difference(expr: Basic) -> Basic:
    """A relation compared as ``lhs - rhs``, never as a Boolean.

    ``Eq(a, b)`` evaluating to ``False`` is exactly the collapse D14 measured on
    ``AB != BA``: a *true* statement refuted by a commutativity default. The
    difference carries the same information and cannot collapse.
    """
    if getattr(expr, "is_Relational", False):
        difference: Basic = expr.lhs - expr.rhs
        return difference
    return expr


# ---------------------------------------------------------------------------
# From a claim to the value it asserts, and from there to the reference
# ---------------------------------------------------------------------------


def check_claim_against_reference(
    envelope: ClaimEnvelope,
    reference: ReferenceAnswer,
    *,
    tolerance: float | None,
    seconds: float,
    max_entries: int,
) -> Verdict:
    """Compare what the claim *asserts* with what the benchmark says it is.

    This is the join §2.7.3 presupposes: the claim supplies "a formal
    mathematical entity", the benchmark supplies "a reference counterpart", and
    :data:`ANSWER_OPERAND` says which part of the claim the counterpart stands
    against. Note what it is *not* --- ``verify_claim`` asks whether the claim is
    internally true, which a claim can be while answering a different question.

    Incompatible pairings ABSTAIN rather than refute. If the reference is a
    scalar and the claim's answer is a subspace, the model may have answered
    something else or may have decomposed the solution differently, and those are
    not distinguishable from here; refuting would punish the second.
    """
    operand = ANSWER_OPERAND.get(envelope.kind)
    if operand is None:
        return abstained(
            AbstentionReason.UNSUPPORTED_CLAIM_KIND,
            f"{envelope.kind.value} asserts a property of the objects it was given; "
            "there is no value a benchmark reference could stand against",
        )
    value = getattr(envelope, operand.value, None)
    if value is None:
        return abstained(
            AbstentionReason.UNPARSEABLE,
            f"the claim declares kind {envelope.kind.value} but carries no {operand.value}",
        )

    try:
        table = envelope.symbol_table()
    except ClaimError as exc:
        return abstained(AbstentionReason.UNPARSEABLE, str(exc))

    try:
        return _compare_operand(
            operand,
            value,
            reference,
            table=table,
            tolerance=tolerance,
            seconds=seconds,
            max_entries=max_entries,
        )
    except ClaimError as exc:
        return abstained(AbstentionReason.UNPARSEABLE, f"the claim's answer is unreadable: {exc}")


def _incompatible(operand: Operand, reference: ReferenceAnswer) -> Verdict:
    return abstained(
        AbstentionReason.UNPARSEABLE,
        f"the claim's answer is a {operand.value} and the reference is a "
        f"{reference.kind.value}: the two do not describe the same sort of object, "
        "which is as likely to mean the solution was structured differently as that "
        "it answered the wrong question",
    )


def _compare_operand(
    operand: Operand,
    value: object,
    reference: ReferenceAnswer,
    *,
    table: SymbolTable,
    tolerance: float | None,
    seconds: float,
    max_entries: int,
) -> Verdict:
    scalarish = (ReferenceKind.SCALAR, ReferenceKind.RELATION)

    if operand in (Operand.SCALAR, Operand.SECOND_SCALAR):
        if reference.kind not in scalarish:
            return _incompatible(operand, reference)
        return check_reference(
            reference,
            resolve_scalar(str(value), table),
            table=table,
            tolerance=tolerance,
            seconds=seconds,
        )

    if operand is Operand.INTEGER:
        if reference.kind not in scalarish:
            return _incompatible(operand, reference)
        if not isinstance(value, int):
            return _incompatible(operand, reference)
        return check_reference(
            reference, Integer(value), table=table, tolerance=tolerance, seconds=seconds
        )

    if operand is Operand.EIGENVALUES:
        if reference.kind is not ReferenceKind.TUPLE:
            return _incompatible(operand, reference)
        # Up to ordering, always --- §2.7.3 fixes the equivalence for this
        # stratum, and the reference's own `ordered` flag does not override it.
        # Multiplicity is expanded because the claim states a multiset (D15).
        claimed = [
            resolve_scalar(spec.value, table)
            for spec in value  # type: ignore[attr-defined]
            for _ in range(spec.multiplicity)
        ]
        return compare_unordered(
            claimed,
            _tuple_entries(reference.raw),
            table=table,
            tolerance=tolerance,
            seconds=seconds,
        )

    if operand in (Operand.MATRIX, Operand.SECOND_MATRIX):
        if reference.kind is not ReferenceKind.TUPLE:
            return _incompatible(operand, reference)
        matrix = resolve_matrix(value, table)  # type: ignore[arg-type]
        entries = _tuple_entries(reference.raw)
        if matrix.rows != 1 and matrix.cols != 1:
            return _incompatible(operand, reference)
        flat = [matrix[i] for i in range(len(matrix))]
        if len(flat) != len(entries):
            return refuted(
                f"the reference has {len(entries)} components and the claimed "
                f"{operand.value} has {len(flat)}"
            )
        return check_tuple_reference(
            reference, flat, table=table, tolerance=tolerance, seconds=seconds
        )

    if operand is Operand.TRUTH:
        return abstained(
            AbstentionReason.UNPARSEABLE,
            "the claim's answer is a truth value, which is decidable but not "
            "symbolically; decide it with normalise_truth and report it under its own "
            "instrument (D27)",
        )

    if operand is Operand.LABEL:
        return abstained(
            AbstentionReason.UNPARSEABLE,
            "the claim's answer is a label, which is decidable but not symbolically; "
            "decide it with same_choice and report it under its own instrument (D27)",
        )

    return _incompatible(operand, reference)
