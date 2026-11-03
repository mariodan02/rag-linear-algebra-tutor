"""The set of parameter values for which a condition holds, checked as a set (D57).

**The defect this exists to close.** The exercise book asks "dire per quali
valori di *h* ..." in roughly forty items, and until this kind existed there was
no way to *assert* the answer. The only formalisation the grammar allowed was to
substitute each value found and emit one ordinary claim per substitution ---
``u(0) in V(0)``, ``u(-4/3) in V(-4/3)`` --- and both of those are true. Nothing
said "and no other value works", so a solution finding one root of two would
verify on its single true claim: a certification covering half the question,
which is the failure this thesis exists to prevent, arriving through a gap in the
grammar rather than through any check being wrong.

**It was latent, not live, and the distinction matters.** ``MEMBERSHIP`` is not
in ``generation.prompted.FORMALISABLE_KINDS`` either, so today's generator emits
no claim at all for such an item and it abstains --- correctly. What kept the
hole shut was D48's subset, which is a gate on *emission* and was never intended
to stand in for a missing piece of grammar. The moment either kind were added to
that subset the hole would open, and the fix belongs here rather than in the list
of kinds a prompt happens to document.

**What is asserted here.** The condition the student derived, reduced to
expressions that must vanish, together with the set of values claimed to be its
complete solution. The check solves and compares **sets**, so a missing value
refutes and a spurious one refutes.

**What this deliberately does not certify**, and why that is not a hole: the step
from "u belongs to V" to "these expressions vanish" is the content of an
*earlier* step, which carries its own claims. That is what step-level
verification is for (D3): if the reduction cannot be certified, the earlier step
does not verify and the solution's outcome is governed by the worst of them
anyway. Folding the reduction in here would make one claim assert two things and
lose which of them failed.

**Order is insignificant, multiplicity is not counted.** The answer to "for which
values" is a set: ``{0, -4/3}`` and ``{-4/3, 0}`` are the same answer, and a
value written twice is the same answer again. This is the same asymmetry §2.7.3
names for eigenvalues "up to ordering", with the difference that eigenvalues
carry multiplicity and a parameter set does not --- a value either satisfies the
condition or it does not.
"""

from __future__ import annotations

from collections.abc import Sequence

from sympy import Basic, Complexes, Rationals, Reals, Symbol, solveset
from sympy.sets.sets import Set

from linalg_rag.types import AbstentionReason
from linalg_rag.verification.numeric import decide_zero
from linalg_rag.verification.symbols import AlgebraicField
from linalg_rag.verification.timeouts import TimeLimitExceeded, time_limit
from linalg_rag.verification.verdicts import Verdict, abstained, errored, refuted, verified

__all__ = ["check_parameter_values"]


#: The domain each declared field is solved over. ``ZZ`` and ``GF`` are absent
#: rather than mapped: an integer-only or prime-field parameter sweep is not
#: something ``solveset`` expresses, and mapping either onto the rationals would
#: silently answer a different question.
_DOMAINS: dict[AlgebraicField, Set] = {
    AlgebraicField.QQ: Rationals,
    AlgebraicField.RR: Reals,
    AlgebraicField.CC: Complexes,
}


def _extra_symbols(expressions: Sequence[Basic], parameter: Symbol) -> list[str]:
    """Free symbols other than the parameter, which make the answer not a set.

    With a second symbol left in, "the values of h" is a family rather than a
    set, and solving would return a description parameterised by the other
    symbol. Refusing is the honest outcome: the claim says the answer is these
    values, and under a second unknown it is not.
    """
    found: set[str] = set()
    for expression in expressions:
        found.update(str(s) for s in expression.free_symbols)
    return sorted(found - {str(parameter)})


def check_parameter_values(
    vanishing: Sequence[Basic],
    *,
    parameter: Symbol,
    claimed: Sequence[Basic],
    field: AlgebraicField,
    seconds: float,
) -> Verdict:
    """Whether ``claimed`` is exactly the set of parameter values satisfying the condition.

    ``vanishing`` holds the expressions the condition reduces to; every one must
    be zero simultaneously, so the answer is the **intersection** of their
    solution sets. An empty ``vanishing`` is an error rather than a vacuously
    true condition that every value satisfies.
    """
    if not vanishing:
        return errored(
            "a parameter-values claim needs at least one expression that must vanish; "
            "with none, every value of the parameter satisfies the condition vacuously"
        )
    if (domain := _DOMAINS.get(field)) is None:
        supported = ", ".join(sorted(f.value for f in _DOMAINS))
        return abstained(
            AbstentionReason.UNDECIDABLE,
            f"solving for a parameter over {field.value} is not supported; the kind "
            f"expects one of {supported}",
        )
    if extra := _extra_symbols(vanishing, parameter):
        return abstained(
            AbstentionReason.UNDECIDABLE,
            f"the condition still carries {', '.join(extra)} besides {parameter}, so its "
            "solution is a family rather than a set of values",
        )

    try:
        with time_limit(seconds):
            solutions = solveset(vanishing[0], parameter, domain)
            for expression in vanishing[1:]:
                solutions = solutions.intersect(solveset(expression, parameter, domain))
    except TimeLimitExceeded:
        return abstained(
            AbstentionReason.TIMEOUT, f"solving for {parameter} exceeded the {seconds}s budget"
        )
    except Exception as exc:
        return errored(f"the CAS failed solving for {parameter}: {type(exc).__name__}: {exc}")

    return _compare(solutions, claimed, parameter=parameter, seconds=seconds)


def _compare(
    solutions: Set, claimed: Sequence[Basic], *, parameter: Symbol, seconds: float
) -> Verdict:
    """Set equality, with each direction reported separately when it fails.

    Both directions are asked because they fail for different reasons and a
    reader needs to know which: a value in the claim that does not solve is a
    *wrong* answer, while a solution the claim omits is an *incomplete* one ---
    and incompleteness is the defect this kind exists to catch.
    """
    if not solutions.is_FiniteSet:
        return abstained(
            AbstentionReason.UNDECIDABLE,
            f"the condition holds on {solutions}, which is not a finite set of values, "
            "so it cannot be compared against a listed answer",
        )

    actual = list(solutions)
    spurious = _absent_from(actual, claimed, seconds=seconds)
    missing = _absent_from(list(claimed), actual, seconds=seconds)
    if spurious is None or missing is None:
        return abstained(
            AbstentionReason.UNDECIDABLE,
            f"the CAS could not decide whether two of the values are equal, so the "
            f"claim {list(claimed)} cannot be compared against {actual}",
        )
    if spurious and missing:
        return refuted(
            f"the condition holds exactly for {parameter} in {actual}; the claim lists "
            f"{list(claimed)}, which omits {missing} and adds {spurious}"
        )
    if missing:
        return refuted(
            f"the claim lists {list(claimed)} but the condition also holds for {missing}: "
            "the answer is incomplete"
        )
    if spurious:
        return refuted(f"the condition does not hold for {spurious}")
    return verified(f"the condition holds exactly for {parameter} in {actual}, as claimed")


def _absent_from(
    haystack: Sequence[Basic], needles: Sequence[Basic], *, seconds: float
) -> list[Basic] | None:
    """Which of ``needles`` no value in ``haystack`` equals, or ``None`` if undecided.

    Equality is **decided**, never read off expression identity: ``-4/3`` and
    ``-(8/6)`` are the same value and different trees, so ``in`` over a list
    would report a correct answer as missing.

    ``None`` propagates to an abstention rather than counting an undecided pair
    as unequal. Counting it as unequal would REFUTE a claim that may well be
    right, which is the one outcome that must never be reached by a default (D2).
    """
    absent: list[Basic] = []
    for needle in needles:
        decisions = [decide_zero(needle - value, seconds=seconds) for value in haystack]
        if any(decision is True for decision in decisions):
            continue
        if any(decision is None for decision in decisions):
            return None
        absent.append(needle)
    return absent
