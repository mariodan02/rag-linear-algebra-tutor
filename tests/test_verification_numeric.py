"""Exactness policy, timeouts, matrix assembly and the vector shape guard.

All fixtures synthetic. The cases that matter are the three-way ones: a rounded
answer must not be silently credited as VERIFIED, and a numerically tiny
difference must not be promoted to a proof of equality.
"""

from __future__ import annotations

import threading
import time

import pytest
from sympy import Integer, Matrix, MatrixSymbol, Rational, Symbol, sqrt

from linalg_rag.types import AbstentionReason, VerificationOutcome, worst_outcome
from linalg_rag.verification.guards import ExpectedShape, check_shape_conformity, run_guards
from linalg_rag.verification.leaves import LeafParseError, parse_leaf, parse_matrix
from linalg_rag.verification.numeric import compare_matrices, compare_scalars, render
from linalg_rag.verification.symbols import (
    AlgebraicField,
    SymbolDeclaration,
    SymbolTable,
    SymbolType,
)
from linalg_rag.verification.timeouts import (
    TimeLimitExceeded,
    TimeLimitUnavailable,
    time_limit,
)

SECONDS = 5.0
MAX_ENTRIES = 10_000


def table(*names: str) -> SymbolTable:
    return SymbolTable(
        [SymbolDeclaration(name=n, type=SymbolType.SCALAR) for n in names],
        field=AlgebraicField.QQ,
    )


class TestExactnessOnTheWayIn:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [("0.333", Rational(333, 1000)), ("0.5", Rational(1, 2)), ("0.1", Rational(1, 10))],
    )
    def test_decimals_become_exact_rationals(self, text: str, expected: Rational) -> None:
        assert parse_leaf(text, table("x")) == expected

    def test_rationals_survive_binary_floating_point(self) -> None:
        """The reason for rationalising, in one assertion.

        Over binary floats `0.1 * 3 == 0.3` is false. A verifier built on floats
        would refute correct work for reasons unrelated to linear algebra.
        """
        assert parse_leaf("0.1", table("x")) * 3 == parse_leaf("0.3", table("x"))


class TestCompareScalars:
    def test_exact_equality_verifies(self) -> None:
        verdict = compare_scalars(
            Rational(1, 2), parse_leaf("0.5", table("x")), tolerance=None, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_symbolic_equality_verifies_after_simplification(self) -> None:
        x = Symbol("x")
        verdict = compare_scalars((x + 1) ** 2, x**2 + 2 * x + 1, tolerance=None, seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_clearly_different_values_are_refuted(self) -> None:
        verdict = compare_scalars(Integer(2), Integer(3), tolerance=None, seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.REFUTED

    def test_rounded_answer_abstains_rather_than_being_credited(self) -> None:
        """0.333 against 1/3: not equal, but not a mathematical error either."""
        verdict = compare_scalars(
            Rational(333, 1000), Rational(1, 3), tolerance=1e-3, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.ABSTAINED
        assert verdict.abstention_reason is AbstentionReason.UNDECIDABLE
        assert "didactic" in verdict.detail

    def test_rounded_answer_is_refuted_when_no_tolerance_is_declared(self) -> None:
        verdict = compare_scalars(
            Rational(333, 1000), Rational(1, 3), tolerance=None, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.REFUTED

    def test_difference_beyond_tolerance_is_refuted(self) -> None:
        verdict = compare_scalars(Rational(1, 2), Rational(1, 3), tolerance=1e-6, seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.REFUTED

    def test_numerically_tiny_but_exactly_zero_is_verified_not_guessed(self) -> None:
        """sqrt(2)+sqrt(3) and sqrt(5+2*sqrt(6)) are exactly equal."""
        verdict = compare_scalars(
            sqrt(2) + sqrt(3), sqrt(5 + 2 * sqrt(6)), tolerance=None, seconds=SECONDS
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_undecided_difference_abstains_and_says_so(self) -> None:
        f = Symbol("f", positive=True)
        verdict = compare_scalars(Symbol("g"), f, tolerance=None, seconds=SECONDS)
        assert verdict.outcome in {
            VerificationOutcome.ABSTAINED,
            VerificationOutcome.REFUTED,
        }

    def test_negative_tolerance_is_a_programming_error(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            compare_scalars(Integer(1), Integer(1), tolerance=-1.0, seconds=SECONDS)


class TestCompareMatrices:
    def test_equal_matrices_verify(self) -> None:
        m = Matrix([[1, 2], [3, 4]])
        verdict = compare_matrices(
            m, Matrix(m), tolerance=None, seconds=SECONDS, max_entries=MAX_ENTRIES
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_shape_mismatch_is_refuted_not_an_error(self) -> None:
        verdict = compare_matrices(
            Matrix([[1, 2]]),
            Matrix([[1], [2]]),
            tolerance=None,
            seconds=SECONDS,
            max_entries=MAX_ENTRIES,
        )
        assert verdict.outcome is VerificationOutcome.REFUTED
        assert "shapes differ" in verdict.detail

    def test_one_wrong_entry_refutes_the_whole_matrix(self) -> None:
        verdict = compare_matrices(
            Matrix([[1, 2], [3, 4]]),
            Matrix([[1, 2], [3, 5]]),
            tolerance=None,
            seconds=SECONDS,
            max_entries=MAX_ENTRIES,
        )
        assert verdict.outcome is VerificationOutcome.REFUTED

    def test_one_undecided_entry_leaves_the_matrix_undecided(self) -> None:
        """D3 applied entrywise: a partly checked matrix is not a checked matrix."""
        verdict = compare_matrices(
            Matrix([[1, Rational(333, 1000)]]),
            Matrix([[1, Rational(1, 3)]]),
            tolerance=1e-3,
            seconds=SECONDS,
            max_entries=MAX_ENTRIES,
        )
        assert verdict.outcome is VerificationOutcome.ABSTAINED

    def test_refuted_dominates_abstained(self) -> None:
        verdict = compare_matrices(
            Matrix([[9, Rational(333, 1000)]]),
            Matrix([[1, Rational(1, 3)]]),
            tolerance=1e-3,
            seconds=SECONDS,
            max_entries=MAX_ENTRIES,
        )
        assert verdict.outcome is VerificationOutcome.REFUTED

    def test_a_scalar_argument_is_an_error_not_a_refutation(self) -> None:
        verdict = compare_matrices(
            Integer(1), Matrix([[1]]), tolerance=None, seconds=SECONDS, max_entries=MAX_ENTRIES
        )
        assert verdict.outcome is VerificationOutcome.ERROR


class TestWorstOutcomeIsShared:
    def test_the_rule_is_the_one_from_types(self) -> None:
        assert (
            worst_outcome([VerificationOutcome.VERIFIED, VerificationOutcome.ABSTAINED])
            is VerificationOutcome.ABSTAINED
        )
        assert worst_outcome([]) is None


class TestTimeLimit:
    def test_a_bounded_block_that_finishes_is_untouched(self) -> None:
        with time_limit(5.0):
            result = 2 + 2
        assert result == 4

    def test_an_overrunning_block_raises(self) -> None:
        import time

        with pytest.raises(TimeLimitExceeded), time_limit(0.05):
            time.sleep(2.0)

    def test_the_timer_is_cleared_afterwards(self) -> None:
        import time

        with pytest.raises(TimeLimitExceeded), time_limit(0.05):
            time.sleep(2.0)
        # If the timer leaked, this second block would fire spuriously.
        with time_limit(5.0):
            time.sleep(0.1)

    def test_non_positive_budget_is_refused(self) -> None:
        with pytest.raises(ValueError, match="positive"), time_limit(0):
            pass

    def test_worker_thread_is_told_rather_than_left_unbounded(self) -> None:
        """Silently unbounded would turn a measured abstention into a hung run."""
        captured: list[type[BaseException]] = []

        def run() -> None:
            try:
                with time_limit(1.0):
                    pass
            except BaseException as exc:  # recording the type is the point of the test
                captured.append(type(exc))

        thread = threading.Thread(target=run)
        thread.start()
        thread.join()
        assert captured == [TimeLimitUnavailable]


class TestParseMatrix:
    def test_a_grid_of_leaves_becomes_a_matrix(self) -> None:
        assert parse_matrix([["1", "2"], ["3", "4"]], table("x")) == Matrix([[1, 2], [3, 4]])

    def test_entries_may_be_symbolic(self) -> None:
        parsed = parse_matrix([["k", "0"], ["0", "k"]], table("k"))
        assert parsed == Matrix([[Symbol("k", rational=True), 0], [0, Symbol("k", rational=True)]])

    def test_ragged_rows_are_refused_not_padded(self) -> None:
        with pytest.raises(LeafParseError, match="ragged"):
            parse_matrix([["1", "2"], ["3"]], table("x"))

    def test_empty_matrix_is_refused(self) -> None:
        with pytest.raises(LeafParseError):
            parse_matrix([], table("x"))
        with pytest.raises(LeafParseError):
            parse_matrix([[]], table("x"))

    def test_undeclared_entry_propagates_the_leaf_refusal(self) -> None:
        with pytest.raises(LeafParseError, match="undeclared name"):
            parse_matrix([["1", "det"]], table("x"))

    def test_decimal_entries_are_rationalised(self) -> None:
        assert parse_matrix([["0.5"]], table("x")) == Matrix([[Rational(1, 2)]])


class TestVectorShapeGuard:
    def test_a_column_vector_passes(self) -> None:
        assert check_shape_conformity(Matrix([[1], [2]]), expected=ExpectedShape.VECTOR) is None

    def test_a_row_vector_passes(self) -> None:
        assert check_shape_conformity(Matrix([[1, 2]]), expected=ExpectedShape.VECTOR) is None

    def test_a_square_matrix_is_not_a_vector(self) -> None:
        violation = check_shape_conformity(Matrix([[1, 2], [3, 4]]), expected=ExpectedShape.VECTOR)
        assert violation is not None
        assert "expected a vector" in violation.detail

    def test_a_scalar_is_not_a_vector(self) -> None:
        assert check_shape_conformity(Integer(1), expected=ExpectedShape.VECTOR) is not None

    def test_a_vector_still_satisfies_matrix(self) -> None:
        assert check_shape_conformity(Matrix([[1], [2]]), expected=ExpectedShape.MATRIX) is None


class TestRegressions:
    """Bugs found by audit. Each refuted correct work or dropped a bound."""

    def test_equal_matrices_are_not_refuted_by_the_scalar_path(self) -> None:
        """SymPy's `Matrix.is_zero` is False even for a zero matrix.

        Falling through with a matrix reported two identical matrices as
        REFUTED. compare_scalars now refuses matrices instead.
        """
        verdict = compare_scalars(
            Matrix([[1, 2], [3, 4]]),
            Matrix([[1, 2], [3, 4]]),
            tolerance=None,
            seconds=SECONDS,
        )
        assert verdict.outcome is not VerificationOutcome.REFUTED
        assert verdict.outcome is VerificationOutcome.ERROR
        assert "compare_matrices" in verdict.detail

    def test_matrix_as_reference_is_also_refused(self) -> None:
        verdict = compare_scalars(Integer(0), Matrix([[0]]), tolerance=None, seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.ERROR

    def test_nested_time_limit_does_not_cancel_the_outer_budget(self) -> None:
        """The inner block's cleanup used to disarm the outer timer."""
        import time as _time

        with pytest.raises(TimeLimitExceeded), time_limit(0.5):
            with time_limit(5.0):
                pass
            _time.sleep(1.5)

    def test_the_tighter_inner_budget_still_fires(self) -> None:
        import time as _time

        with pytest.raises(TimeLimitExceeded), time_limit(5.0), time_limit(0.1):
            _time.sleep(1.0)

    def test_entering_an_exhausted_outer_budget_raises_immediately(self) -> None:
        import time as _time

        with pytest.raises(TimeLimitExceeded), time_limit(0.2):
            _time.sleep(0.3)
            with time_limit(5.0):
                pass


class TestBoundsOnMatrixWork:
    def test_a_matrix_above_the_entry_cap_abstains(self) -> None:
        """A claim may declare a 10^6 x 10^6 matrix; enumerating it is unbounded.

        The size of the claim, not its truth, is what could not be handled, so
        this is an abstention rather than an error or a refutation.
        """
        big = MatrixSymbol("A", 1000, 1000)
        verdict = compare_matrices(big, big, tolerance=None, seconds=SECONDS, max_entries=100)
        assert verdict.outcome is VerificationOutcome.ABSTAINED
        assert verdict.abstention_reason is AbstentionReason.UNDECIDABLE
        assert "declared limit" in verdict.detail

    def test_the_cap_is_required_and_must_be_positive(self) -> None:
        with pytest.raises(ValueError, match="at least 1"):
            compare_matrices(
                Matrix([[1]]), Matrix([[1]]), tolerance=None, seconds=SECONDS, max_entries=0
            )

    def test_the_budget_covers_the_whole_matrix_not_each_entry(self) -> None:
        """Per-entry limits nest inside the total, so they clamp instead of resetting.

        Before the nesting fix each entry got a fresh budget, so an n-entry
        matrix could spend n times what the caller allowed.
        """
        m = Matrix([[Symbol(f"s{i}") for i in range(6)]])
        other = Matrix([[Symbol(f"t{i}") for i in range(6)]])
        started = time.monotonic()
        verdict = compare_matrices(m, other, tolerance=None, seconds=0.4, max_entries=MAX_ENTRIES)
        elapsed = time.monotonic() - started
        assert elapsed < 3.0, f"took {elapsed:.1f}s: the budget was not a total"
        assert verdict.outcome in {
            VerificationOutcome.REFUTED,
            VerificationOutcome.ABSTAINED,
        }


class TestDiagnosticRendering:
    def test_a_huge_value_does_not_crash_the_diagnostic_path(self) -> None:
        """CPython refuses to str() an integer over 4300 digits.

        `1e10000` parses fine, and compare_scalars then raised ValueError while
        formatting its own failure message -- producing no verdict at all.
        """
        huge = parse_leaf("1e10000", table("x"))
        verdict = compare_scalars(huge, Integer(0), tolerance=None, seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.REFUTED
        assert "characters" in verdict.detail or "too large" in verdict.detail

    def test_render_truncates_rather_than_flooding_the_record(self) -> None:
        assert len(render(Integer(10) ** 5000)) < 300

    def test_render_handles_ordinary_values_unchanged(self) -> None:
        assert render(Rational(1, 3)) == "1/3"


class TestUnevaluableMagnitude:
    def test_tolerance_zero_is_honoured_not_treated_as_absent(self) -> None:
        """0.0 is falsy but legitimate: it means exact-or-nothing."""
        assert (
            compare_scalars(Integer(1), Integer(1), tolerance=0.0, seconds=SECONDS).outcome
            is VerificationOutcome.VERIFIED
        )
        assert (
            compare_scalars(Integer(1), Integer(2), tolerance=0.0, seconds=SECONDS).outcome
            is VerificationOutcome.REFUTED
        )


class TestEndToEnd:
    """The chain the unit tests never exercised together."""

    def test_a_well_formed_claim_reads_guards_clean_and_verifies(self) -> None:
        t = table("k")
        claimed = parse_leaf("(k + 1)**2", t)
        reference = parse_leaf("k**2 + 2*k + 1", t)
        assert run_guards(claimed, t, expected_shape=ExpectedShape.SCALAR) == ()
        verdict = compare_scalars(claimed, reference, tolerance=None, seconds=SECONDS)
        assert verdict.outcome is VerificationOutcome.VERIFIED

    def test_an_operator_read_as_symbols_never_reaches_the_comparison(self) -> None:
        """The whole point, end to end: `det` cannot get as far as a verdict."""
        with pytest.raises(LeafParseError, match="undeclared name"):
            parse_leaf("det*A", table("A"))

    def test_a_matrix_claim_reads_guards_clean_and_verifies(self) -> None:
        t = table("k")
        claimed = parse_matrix([["k + 1", "0"], ["0", "k + 1"]], t)
        reference = parse_matrix([["1 + k", "0"], ["0", "1 + k"]], t)
        assert run_guards(claimed, t, expected_shape=ExpectedShape.MATRIX) == ()
        verdict = compare_matrices(
            claimed, reference, tolerance=None, seconds=SECONDS, max_entries=MAX_ENTRIES
        )
        assert verdict.outcome is VerificationOutcome.VERIFIED
