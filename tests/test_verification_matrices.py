"""`check_row_equivalence`: the reduction step, which the grammar lacked (D66).

Elimination is most of what a linear algebra exercise does, and until this kind
existed the model formalised "applying R3 <- R3 - R2 gives M'" as an *equality*
--- asserting that the matrix before the operation equals the one after. The CAS
refuted it correctly, and the step was correct, so the refutation was a false
negative produced by a gap in the vocabulary.
"""

from __future__ import annotations

from sympy import Add, Matrix, Rational

from linalg_rag.types import VerificationOutcome
from linalg_rag.verification.matrices import check_row_equivalence

SECONDS = 10.0


class TestRowEquivalence:
    """D66: the step a linear algebra exercise is mostly made of."""

    def test_a_real_row_reduction_verifies(self) -> None:
        """The claim the CAS refuted on the first GAL run, which was correct all
        along: the model had called it an equality, and it is not one."""
        before = Matrix([[2, 1, -1, 3], [0, 1, -5, -5], [0, 0, 1, 0], [0, 0, 5, 0]])
        after = Matrix([[2, 1, -1, 3], [0, 1, 0, -5], [0, 0, 1, 0], [0, 0, 5, 0]])
        verdict = check_row_equivalence(before, claimed=after, seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_matrices_of_different_row_space_are_refuted(self) -> None:
        verdict = check_row_equivalence(
            Matrix([[1, 2], [3, 4]]), claimed=Matrix([[1, 2], [2, 4]]), seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.REFUTED
        assert "row-equivalent" in verdict.detail

    def test_a_shape_mismatch_errors_rather_than_refuting(self) -> None:
        """Comparing a coefficient matrix with its augmented form is a defect in
        the claim, not a false statement about elimination --- and the first run
        produced exactly that."""
        verdict = check_row_equivalence(
            Matrix([[1, 2, 2], [2, 2, 3], [0, 1, 1]]),
            claimed=Matrix([[1, 2, 2, 1], [2, 2, 3, -1], [0, 1, 1, -3]]),
            seconds=SECONDS,
        )
        assert verdict.outcome is VerificationOutcome.ERROR
        assert "preserve shape" in verdict.detail

    def test_it_is_not_the_same_question_as_equality(self) -> None:
        """The distinction the kind exists for: row-equivalent and unequal."""
        before = Matrix([[2, 0], [0, 2]])
        after = Matrix([[1, 0], [0, 1]])
        assert check_row_equivalence(before, claimed=after, seconds=SECONDS).outcome is (
            VerificationOutcome.VERIFIED
        )
        assert before != after


class TestTheRrefComparisonIsAskedAndNotReadOff:
    """D33 again, in the one place D66 had not applied it.

    The check compared the two reduced forms with ``==``, which is *structural*
    equality on SymPy expression trees. The leaf parser does not evaluate, so a
    matrix that came through it reduces to entries like ``-1/2 + 1/2``:
    mathematically zero, structurally an ``Add``, and unequal to the plain ``0``
    standing in the same cell of the other matrix. The check then refuted two
    matrices whose reduced forms were identical, and said so in as many words.

    On the first HPC GAL run this was 4 of the 15 refuted ``row_equivalence``
    claims, all of them correct elimination steps, and all in the two items a
    blind hand coding had independently marked correct.
    """

    def test_an_unevaluated_zero_does_not_refute(self) -> None:
        """The regression, built the way the parser builds it: the cancelling
        pair is left unevaluated, exactly as ``Rational(-1, 2) + Rational(1, 2)``
        arrives from ``rref`` on a parsed matrix."""
        half = Rational(1, 2)
        before = Matrix([[1, -half, 0], [0, 1, 0], [0, 0, 1]])
        after = Matrix([[1, Add(-half, half, evaluate=False), 0], [0, 1, 0], [0, 0, 1]])
        verdict = check_row_equivalence(before, claimed=after, seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_the_structural_comparison_would_have_refuted_it(self) -> None:
        """The falsification: the pair above must be one the old rule got wrong,
        or the test above passes for a reason that has nothing to do with the
        defect."""
        half = Rational(1, 2)
        before = Matrix([[1, -half, 0], [0, 1, 0], [0, 0, 1]])
        after = Matrix([[1, Add(-half, half, evaluate=False), 0], [0, 1, 0], [0, 0, 1]])
        assert before.rref()[0] != after.rref()[0], "the structural comparison now agrees"

    def test_a_genuine_difference_is_still_refuted(self) -> None:
        """And the other direction: asking the CAS must not turn the check into
        one that verifies everything. Two matrices of different rank are not row
        equivalent, and nothing about unevaluated entries changes that."""
        before = Matrix([[1, 0], [0, 1]])
        after = Matrix([[1, 0], [0, 0]])
        verdict = check_row_equivalence(before, claimed=after, seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.REFUTED
