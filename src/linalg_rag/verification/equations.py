"""Equations, and the difference between an identity and a step of solving one.

`EQUALITY` asks whether two expressions are *the same*. Most of what a solution
writes is not that. "8z = 88, quindi z = 11" states two equations with the same
solutions, and neither is an identity: as identities both are false, and the CAS
answered accordingly --- abstaining on 89 GAL claims, and on `h**2 = -1`
**refuting a correct step**, which is the worst outcome there is.

This is the missing kind. It asserts that two equations have the same solution
set in the declared unknowns, which is what a step of solving actually claims.

**Three layers, and the order is the design.**

1. **Proportional residuals.** Write each equation as `lhs - rhs`. If the two
   residuals differ by a non-zero constant factor, the equations are equivalent
   --- exactly, with no solving. `8z - 88` and `z - 11` differ by 8. This is the
   common case and the only one decided cheaply.
2. **Both solution sets finite and equal.** Falls back to `solveset`, and only
   commits when both come back as explicit `FiniteSet`s.
3. **Otherwise, ABSTAIN.**

**Refutation is allowed only from layer 2, and only between two finite sets.**
`solveset` returns `ConditionSet` when it cannot solve, and an infinite set for
a parametric family; treating either as "the answers differ" would refute work
the CAS simply could not follow. That is the failure this kind exists to remove,
and reproducing it one layer down would be worse than not having the kind ---
the abstentions it replaces are at least honest.

Non-proportional equivalence is real (`x**2 = 1` and `x = 1 or x = -1`), so
layer 1 is sufficient and not necessary. Layer 2 catches what it can and layer 3
declines the rest.

**In more than one unknown** (D134). Layer 1 holds as it is: residuals that differ
by a non-zero constant have the same solutions whatever the number of unknowns,
so they verify. **Nothing in several unknowns refutes.** A rule that refuted two
non-proportional linear equations was written and withdrawn the same day: on
Nemotron's run it refuted 25 claims, and the ones read were all steps of
SUBSTITUTION --- `x1 + 2*x2 + 2*x3 = 1` against `x1 - 6 = 1`, equivalent only once
the step's own `x2 = -3 - x3` is used, which the claim does not carry. Refuting
those is refuting true steps, the worst outcome there is, so everything that is
not proportional abstains. The runs of September 2026 abstained on 241 of
GPT-5.2's 390 abstentions for the one-unknown rule alone, and on far fewer for
the other generators: the verifying half is what that measurement asked for.
"""

from __future__ import annotations

from collections.abc import Sequence

from sympy import FiniteSet, S, Symbol, simplify, solveset
from sympy.core.basic import Basic

from linalg_rag.types import AbstentionReason
from linalg_rag.verification.numeric import decide_zero
from linalg_rag.verification.timeouts import TimeLimitExceeded, time_limit
from linalg_rag.verification.verdicts import Verdict, abstained, errored, refuted, verified

__all__ = ["check_equation_equivalence"]


def _residual(equation: tuple[Basic, Basic]) -> Basic:
    left, right = equation
    return left - right


def _proportional(first: Basic, second: Basic, *, seconds: float) -> bool | None:
    """Do the residuals differ by a non-zero constant? ``None`` if undecidable.

    The ratio is simplified once and asked whether it is free of the unknowns
    and non-zero. A ratio that still mentions an unknown means the equations are
    not related by scaling, which is not the same as being inequivalent --- so
    this returns ``False`` and the caller falls through rather than refuting.
    """
    ratio = simplify(first / second)
    if ratio.free_symbols:
        return False
    vanishes = decide_zero(ratio, seconds=seconds)
    if vanishes is None:
        return None
    return not vanishes


def check_equation_equivalence(
    first: tuple[Basic, Basic],
    second: tuple[Basic, Basic],
    unknowns: Sequence[Symbol],
    *,
    seconds: float,
) -> Verdict:
    """Do the two equations have the same solutions in ``unknowns``?"""
    if not unknowns:
        return abstained(
            AbstentionReason.UNSUPPORTED_CLAIM_KIND,
            "equation equivalence needs at least one unknown; without one the claim "
            "is an identity, which is `equality`'s question",
        )
    try:
        with time_limit(seconds):
            left, right = _residual(first), _residual(second)

            if decide_zero(right, seconds=seconds):
                return abstained(
                    AbstentionReason.UNDECIDABLE,
                    "the second equation is `0 = 0`: it constrains nothing, so every "
                    "equation is 'equivalent' to it and the check would pass vacuously",
                )

            proportional = _proportional(left, right, seconds=seconds)
            if proportional:
                return verified(
                    "the two equations differ by a non-zero constant factor, so they "
                    "have the same solutions --- no solving required"
                )

            if len(unknowns) > 1:
                # A single equation in several unknowns has a family of
                # solutions, so there is no finite set to compare. Solving a
                # SYSTEM stays `solution_set`'s question.
                # Not proportional is NOT inequivalent here: the commonest such
                # claim is a step of substitution, equivalent only given another
                # equation of the solution that the claim does not carry.
                return abstained(
                    AbstentionReason.UNDECIDABLE,
                    f"in {len(unknowns)} unknowns, equivalence is decided only when the "
                    "two equations are proportional; these are not, and two equations "
                    "that differ may still be a correct step of substitution",
                )

            unknown = unknowns[0]
            first_set = solveset(left, unknown, domain=S.Complexes)
            second_set = solveset(right, unknown, domain=S.Complexes)

            if not (isinstance(first_set, FiniteSet) and isinstance(second_set, FiniteSet)):
                return abstained(
                    AbstentionReason.UNDECIDABLE,
                    f"SymPy did not return an explicit finite solution set for both "
                    f"equations ({first_set} and {second_set}), so 'the answers differ' "
                    "cannot be told apart from 'the solver could not follow'",
                )
            if first_set == second_set:
                return verified(f"both equations have the solutions {first_set}")
            return refuted(
                f"the equations do not have the same solutions: {first_set} against {second_set}"
            )
    except TimeLimitExceeded:
        return abstained(
            AbstentionReason.TIMEOUT,
            f"deciding equation equivalence exceeded {seconds}s",
        )
    except Exception as exc:  # pragma: no cover - SymPy's surface is wide
        return errored(f"the CAS failed deciding equation equivalence: {type(exc).__name__}: {exc}")
