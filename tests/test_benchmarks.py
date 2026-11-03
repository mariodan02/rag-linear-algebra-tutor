"""Benchmark harnesses: loading, double validation, variant consistency.

All fixtures are synthetic. The fake agent/verifier/judge below are scripted
stubs, not models: they exist so the harness's *bookkeeping* can be tested
without a model, and no number produced through them means anything.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import yaml

from linalg_rag.evaluation.benchmarks import (
    DoubleVerdict,
    MalformedBenchmarkError,
    compare_verdicts,
    count_image_items,
    evaluate_ugmath,
    evaluate_umath,
    load_ugmath,
    load_umath,
    summarise_ugmath,
    summarise_umath,
)
from linalg_rag.protocols import StepJudgement, ValidationReport
from linalg_rag.types import (
    ClaimKind,
    ComponentProvenance,
    FormalClaim,
    Solution,
    SolutionStep,
    VerificationOutcome,
    VerificationResult,
)

PROVENANCE = ComponentProvenance(
    component="test", implementation="tests.test_benchmarks", config_hash="0" * 64
)


# ---------------------------------------------------------------------------
# Synthetic CSV fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def umath_csv(tmp_path: Path) -> Path:
    path = tmp_path / "umath.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "uuid",
                "subject",
                "has_image",
                "image",
                "problem_statement",
                "golden_answer",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "uuid": "synthetic-1",
                "subject": "algebra",
                "has_image": "False",
                "image": "",
                "problem_statement": "Synthetic problem: state the placeholder property.",
                "golden_answer": "$1 = 1$",
            }
        )
        writer.writerow(
            {
                "uuid": "synthetic-2",
                "subject": "algebra",
                "has_image": "True",  # not answerable from text alone
                "image": "synthetic.png",
                "problem_statement": "Synthetic problem referring to a figure.",
                "golden_answer": "$2 = 2$",
            }
        )
    return path


def _ugmath_row(item_id: str, *, json_encoded: bool = True) -> dict[str, str]:
    answers = ["=", "-6"]
    types = ["MCS", "NV"]
    encode = (
        (lambda v: json.dumps(v))
        if json_encoded
        # The numpy repr pandas writes when the column is not encoded.
        else (lambda v: "[" + " ".join(repr(x) for x in v) + "]")
    )
    row = {
        "id": item_id,
        "subject": "Linear_algebra",
        "topic": "Matrices",
        "subtopic": "",
        "level": "2",
    }
    for n in (1, 2, 3):
        row[f"problem_v{n}"] = f"Synthetic problem {item_id}, rephrasing {n}."
        row[f"answer_v{n}"] = encode(answers)
        row[f"answer_type_v{n}"] = encode(types)
        row[f"options_v{n}"] = encode([])
    return row


@pytest.fixture
def ugmath_csv(tmp_path: Path) -> Path:
    path = tmp_path / "ugmath.csv"
    rows = [_ugmath_row("synthetic-a"), _ugmath_row("synthetic-b")]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


# ---------------------------------------------------------------------------
# Scripted stubs
# ---------------------------------------------------------------------------


class FakeAgent:
    """Emits a fixed two-step solution. Implements ``SolutionGenerator``.

    ``n_final_claims`` exists because the harness now pairs the final step's
    claims with the item's sub-answers by position (D28). The UGMathBench
    fixture below has two sub-answers, so a solution that answers it has two
    final claims; leaving the default of one is how a test exercises the
    count-mismatch path.
    """

    def __init__(
        self, *, fail_on: str | None = None, n_steps: int = 2, n_final_claims: int = 1
    ) -> None:
        self.fail_on = fail_on
        self.n_steps = n_steps
        self.n_final_claims = n_final_claims
        self.seen: list[str] = []

    def solve(self, problem, *, item_id=None, n_sub_answers=None):  # type: ignore[no-untyped-def]
        self.seen.append(problem)
        if self.fail_on is not None and self.fail_on in problem:
            raise RuntimeError("synthetic generation failure")
        steps = tuple(
            SolutionStep(
                step_index=i,
                statement=f"synthetic step {i}",
                claims=tuple(
                    FormalClaim(claim_id=f"c{i}-{j}", kind=ClaimKind.EQUALITY, expression="1 = 1")
                    for j in range(self.n_final_claims if i == self.n_steps - 1 else 1)
                ),
                is_final=(i == self.n_steps - 1),
            )
            for i in range(self.n_steps)
        )
        return Solution(
            solution_id=f"sol-{item_id or 'x'}",
            item_id=item_id or "x",
            steps=steps,
            provenance=PROVENANCE,
        )


class FakeVerifier:
    """Returns scripted outcomes, one per claim, cycling through a script.

    ``answer_script`` is separate because the two questions the harness asks are
    separate: whether each step is internally true, and whether the final answer
    matches the item's reference. A solution can pass one and fail the other, and
    a single script could not express that.
    """

    supported_claim_kinds = frozenset({ClaimKind.EQUALITY})

    def __init__(
        self,
        script: list[VerificationOutcome],
        answer_script: list[VerificationOutcome] | None = None,
    ) -> None:
        self.script = script
        self.answer_script = answer_script if answer_script is not None else script
        self.calls = 0
        self.answer_calls = 0

    def tool_spec(self):  # type: ignore[no-untyped-def]
        from linalg_rag.protocols import ToolSpec

        return ToolSpec(name="verify", description="synthetic", input_schema={})

    def invoke(self, arguments):  # type: ignore[no-untyped-def]
        raise NotImplementedError

    def verify(self, claim, *, context=None):  # type: ignore[no-untyped-def]
        outcome = self.script[self.calls % len(self.script)]
        self.calls += 1
        from linalg_rag.types import AbstentionReason

        return VerificationResult(
            claim_id=claim.claim_id,
            outcome=outcome,
            abstention_reason=(
                AbstentionReason.UNDECIDABLE if outcome is VerificationOutcome.ABSTAINED else None
            ),
            provenance=PROVENANCE,
        )

    def verify_step(self, step):  # type: ignore[no-untyped-def]
        return tuple(self.verify(claim) for claim in step.claims)

    def verify_answer(self, step, references):  # type: ignore[no-untyped-def]
        """Scripted, but it reproduces the one rule that is not scripted in the
        real verifier: a count mismatch between sub-answers and claims is
        REFUTED, so a harness test can exercise that path."""
        from linalg_rag.types import AbstentionReason

        if len(references) != len(step.claims):
            return (
                VerificationResult(
                    claim_id=step.claims[0].claim_id if step.claims else "none",
                    outcome=VerificationOutcome.REFUTED,
                    provenance=PROVENANCE,
                ),
            )
        results = []
        for claim in step.claims:
            outcome = self.answer_script[self.answer_calls % len(self.answer_script)]
            self.answer_calls += 1
            results.append(
                VerificationResult(
                    claim_id=claim.claim_id,
                    outcome=outcome,
                    abstention_reason=(
                        AbstentionReason.UNDECIDABLE
                        if outcome is VerificationOutcome.ABSTAINED
                        else None
                    ),
                    provenance=PROVENANCE,
                )
            )
        return tuple(results)


class FakeJudge:
    """Returns a fixed verdict for every step. Implements ``Validator``."""

    def __init__(self, verdict: bool | None) -> None:
        self.verdict = verdict

    def validate(self, item, solution, *, problem=None, evidence=None):  # type: ignore[no-untyped-def]
        return ValidationReport(
            item_id=item.item_id,
            solution_id=solution.solution_id,
            step_judgements=tuple(
                StepJudgement(step_index=s.step_index, is_sound=self.verdict)
                for s in solution.steps
            ),
            overall_is_sound=self.verdict,
            provenance=PROVENANCE,
        )


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


class TestLoading:
    def test_umath_excludes_image_items_by_default(self, umath_csv: Path) -> None:
        items = load_umath(umath_csv)

        assert [i.item_id for i in items] == ["synthetic-1"]
        assert count_image_items(umath_csv) == 1

    def test_umath_can_include_image_items_explicitly(self, umath_csv: Path) -> None:
        assert len(load_umath(umath_csv, include_image_items=True)) == 2

    def test_ugmath_loads_three_variants(self, ugmath_csv: Path) -> None:
        items = load_ugmath(ugmath_csv)

        assert len(items) == 2
        assert [v.variant for v in items[0].variants] == [1, 2, 3]
        assert len({v.problem for v in items[0].variants}) == 3

    def test_sub_answers_survive_the_csv_round_trip(self, ugmath_csv: Path) -> None:
        # The whole reason the preparation script JSON-encodes these columns.
        item = load_ugmath(ugmath_csv)[0]

        assert item.variants[0].answers == ("=", "-6")
        assert item.variants[0].n_sub_answers == 2

    def test_numpy_repr_columns_are_refused_not_silently_merged(self, tmp_path: Path) -> None:
        # "['=' '-6']" is valid Python that evaluates to ONE element, '=-6'.
        # Parsing it would halve every sub-answer count without raising.
        path = tmp_path / "bad.csv"
        row = _ugmath_row("synthetic-a", json_encoded=False)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)

        with pytest.raises(MalformedBenchmarkError, match="numpy repr"):
            load_ugmath(path)


# ---------------------------------------------------------------------------
# Phase 2 --- double validation
# ---------------------------------------------------------------------------


class TestCompareVerdicts:
    def test_judge_false_positive_is_the_rq3_cell(self) -> None:
        assert (
            compare_verdicts(True, VerificationOutcome.REFUTED)
            is DoubleVerdict.JUDGE_FALSE_POSITIVE
        )

    def test_judge_false_negative(self) -> None:
        assert (
            compare_verdicts(False, VerificationOutcome.VERIFIED)
            is DoubleVerdict.JUDGE_FALSE_NEGATIVE
        )

    def test_agreement_both_ways(self) -> None:
        assert compare_verdicts(True, VerificationOutcome.VERIFIED) is DoubleVerdict.AGREE_SOUND
        assert compare_verdicts(False, VerificationOutcome.REFUTED) is DoubleVerdict.AGREE_UNSOUND

    def test_abstention_is_not_a_disagreement(self) -> None:
        # The CAS did not decide, so the judge cannot be scored against it. This
        # is the "what falls outside symbolic reach" half of RQ3, not an error.
        for judge in (True, False, None):
            assert (
                compare_verdicts(judge, VerificationOutcome.ABSTAINED)
                is DoubleVerdict.OUTSIDE_SYMBOLIC_REACH
            )

    def test_missing_cas_result_is_outside_reach_not_agreement(self) -> None:
        assert compare_verdicts(True, None) is DoubleVerdict.OUTSIDE_SYMBOLIC_REACH


class TestUMathEvaluation:
    def test_an_unreachable_judge_costs_one_item_not_the_run(self, umath_csv: Path) -> None:
        """A real judge fails on one item --- a timeout, a server restart.

        The generator has been guarded since the beginning; the judge was not,
        because a scripted stub never failed. An unguarded call threw away every
        item already scored.
        """

        class _FailingJudge:
            def validate(self, item, solution, *, problem=None, evidence=None):  # type: ignore[no-untyped-def]
                raise TimeoutError("the judge went away")

        results = evaluate_umath(
            load_umath(umath_csv),
            FakeAgent(),
            FakeVerifier([VerificationOutcome.VERIFIED]),
            _FailingJudge(),
        )

        assert len(results) == 1
        row = results[0]
        # Undecided, not unsound: the instrument did not decide.
        assert row.judge_sound is None
        # And the CAS side of the same item is still there, which is the point.
        assert row.cas_verified == 2

    def test_what_the_judgement_cost_reaches_the_row(self, umath_csv: Path) -> None:
        """It was measured by the backend, carried by the report, and dropped here."""
        from linalg_rag.protocols import TokenUsage

        class _CostedJudge:
            def validate(self, item, solution, *, problem=None, evidence=None):  # type: ignore[no-untyped-def]
                return ValidationReport(
                    item_id=item.item_id,
                    solution_id=solution.solution_id,
                    step_judgements=tuple(
                        StepJudgement(step_index=s.step_index, is_sound=True)
                        for s in solution.steps
                    ),
                    overall_is_sound=True,
                    usage=TokenUsage(prompt_tokens=310, completion_tokens=64),
                    latency_ms=812.5,
                    provenance=PROVENANCE,
                )

        results = evaluate_umath(
            load_umath(umath_csv),
            FakeAgent(),
            FakeVerifier([VerificationOutcome.VERIFIED]),
            _CostedJudge(),
        )

        row = results[0]
        assert (row.judge_prompt_tokens, row.judge_completion_tokens) == (310, 64)
        assert row.judge_latency_ms == 812.5

    def test_records_both_instruments_separately(self, umath_csv: Path) -> None:
        results = evaluate_umath(
            load_umath(umath_csv),
            FakeAgent(),
            FakeVerifier([VerificationOutcome.VERIFIED]),
            FakeJudge(True),
        )

        assert len(results) == 1
        row = results[0]
        assert row.judge_sound is True
        assert row.cas_verified == 2
        assert row.item_verdict is DoubleVerdict.AGREE_SOUND

    def test_a_judge_false_positive_is_counted(self, umath_csv: Path) -> None:
        results = evaluate_umath(
            load_umath(umath_csv),
            FakeAgent(),
            FakeVerifier([VerificationOutcome.REFUTED]),
            FakeJudge(True),  # judge accepts what the CAS refutes
        )

        assert results[0].n_judge_false_positive == 2
        assert results[0].item_verdict is DoubleVerdict.JUDGE_FALSE_POSITIVE

    def test_one_bad_step_characterises_the_item(self, umath_csv: Path) -> None:
        # Step 0 verified, step 1 refuted: the item is a false positive even
        # though most steps were fine. That is what step-level means.
        results = evaluate_umath(
            load_umath(umath_csv),
            FakeAgent(),
            FakeVerifier([VerificationOutcome.VERIFIED, VerificationOutcome.REFUTED]),
            FakeJudge(True),
        )

        assert results[0].n_judge_false_positive == 1
        assert results[0].item_verdict is DoubleVerdict.JUDGE_FALSE_POSITIVE

    def test_abstention_is_reported_as_outside_reach(self, umath_csv: Path) -> None:
        results = evaluate_umath(
            load_umath(umath_csv),
            FakeAgent(),
            FakeVerifier([VerificationOutcome.ABSTAINED]),
            FakeJudge(True),
        )

        assert results[0].cas_abstained == 2
        assert results[0].n_judge_false_positive == 0
        assert results[0].item_verdict is DoubleVerdict.OUTSIDE_SYMBOLIC_REACH

    def test_generation_failure_does_not_end_the_run(self, umath_csv: Path) -> None:
        results = evaluate_umath(
            load_umath(umath_csv),
            FakeAgent(fail_on="Synthetic problem"),
            FakeVerifier([VerificationOutcome.VERIFIED]),
            FakeJudge(True),
        )

        assert results[0].error is not None
        assert results[0].item_verdict is DoubleVerdict.UNDECIDED

    def test_summary_counts_excluded_image_items(self, umath_csv: Path) -> None:
        results = evaluate_umath(
            load_umath(umath_csv),
            FakeAgent(),
            FakeVerifier([VerificationOutcome.VERIFIED]),
            FakeJudge(True),
        )
        summary = summarise_umath(results, excluded_image_items=count_image_items(umath_csv))

        assert summary["n_items_scored"] == 1
        assert summary["n_items_excluded_image"] == 1
        assert "accuracy" not in summary  # judge and CAS are never merged


# ---------------------------------------------------------------------------
# Phase 3 --- variant consistency
# ---------------------------------------------------------------------------


class TestUGMathEvaluation:
    def test_all_variants_are_solved(self, ugmath_csv: Path) -> None:
        agent = FakeAgent(n_final_claims=2)
        evaluate_ugmath(
            load_ugmath(ugmath_csv), agent, FakeVerifier([VerificationOutcome.VERIFIED])
        )

        assert len(agent.seen) == 6  # 2 items x 3 variants
        assert len(set(agent.seen)) == 6

    def test_effective_accuracy_requires_every_variant(self, ugmath_csv: Path) -> None:
        results = evaluate_ugmath(
            load_ugmath(ugmath_csv),
            FakeAgent(n_final_claims=2),
            FakeVerifier([VerificationOutcome.VERIFIED]),
        )

        assert all(r.effective_accuracy is True for r in results)
        assert all(r.n_verified == 3 for r in results)

    def test_one_failed_variant_defeats_effective_accuracy(self, ugmath_csv: Path) -> None:
        """v1 verified, v2 wrong, v3 verified: solved twice, mastery not shown.

        Scripted through the *answer* channel, with every step internally true.
        That is the case worth distinguishing --- a solution can assert true
        things all the way down and still not answer what was asked, and before
        the reference was wired the harness could not see the difference.
        """
        verifier = FakeVerifier(
            [VerificationOutcome.VERIFIED],
            answer_script=[
                VerificationOutcome.VERIFIED,  # v1, both sub-answers
                VerificationOutcome.VERIFIED,
                VerificationOutcome.VERIFIED,  # v2, second sub-answer wrong
                VerificationOutcome.REFUTED,
                VerificationOutcome.VERIFIED,  # v3, both sub-answers
                VerificationOutcome.VERIFIED,
            ],
        )
        results = evaluate_ugmath(
            load_ugmath(ugmath_csv)[:1], FakeAgent(n_final_claims=2), verifier
        )

        assert results[0].effective_accuracy is False
        assert results[0].consistent is False
        assert results[0].n_refuted == 1

    def test_an_abstained_variant_makes_the_item_undecided(self, ugmath_csv: Path) -> None:
        # Not False: an abstention is a limit of the verifier, and reporting it
        # as a system failure would attribute the CAS's blind spot to the model.
        verifier = FakeVerifier(
            [VerificationOutcome.VERIFIED],
            answer_script=[
                VerificationOutcome.VERIFIED,  # v1, sub-answer 1
                VerificationOutcome.ABSTAINED,  # v1, sub-answer 2
                VerificationOutcome.VERIFIED,  # v2
                VerificationOutcome.VERIFIED,
                VerificationOutcome.VERIFIED,  # v3
                VerificationOutcome.VERIFIED,
            ],
        )
        results = evaluate_ugmath(
            load_ugmath(ugmath_csv)[:1], FakeAgent(n_final_claims=2), verifier
        )

        assert results[0].effective_accuracy is None
        assert results[0].n_undecided == 1

    def test_summary_reports_three_counts_not_a_ratio(self, ugmath_csv: Path) -> None:
        results = evaluate_ugmath(
            load_ugmath(ugmath_csv),
            FakeAgent(n_final_claims=2),
            FakeVerifier([VerificationOutcome.VERIFIED]),
        )
        summary = summarise_ugmath(results)

        assert summary["n_effective"] == 2
        assert summary["n_not_effective"] == 0
        assert summary["n_undecided"] == 0
        # The ratio's denominator is a methodological choice, not a helper's.
        assert not any("accuracy" in key for key in summary)


# ---------------------------------------------------------------------------
# Results land under a manifest
# ---------------------------------------------------------------------------


class TestResultWriting:
    def test_results_are_written_beside_a_run_manifest(
        self, umath_csv: Path, tmp_path: Path
    ) -> None:
        from linalg_rag.config import ExperimentConfig
        from linalg_rag.manifest import (
            MANIFEST_FILENAME,
            GitState,
            ResultsWriter,
            build_run_manifest,
        )
        from linalg_rag.seeding import set_global_seeds

        config = ExperimentConfig(
            experiment_id="synthetic_bench",
            research_question="rq3",
            seed=0,
            allow_dirty_worktree=True,
            paths={"output_root": str(tmp_path / "out")},  # type: ignore[arg-type]
            evaluation={"eval_sets": ["synthetic"]},  # type: ignore[arg-type]
        )
        manifest = build_run_manifest(
            config, set_global_seeds(0), git_state=GitState(commit="0" * 40, dirty=False)
        )
        run_dir = tmp_path / "out" / "run"

        with ResultsWriter(run_dir, manifest) as writer:
            evaluate_umath(
                load_umath(umath_csv),
                FakeAgent(),
                FakeVerifier([VerificationOutcome.VERIFIED]),
                FakeJudge(True),
                writer=writer,
            )

        assert (run_dir / MANIFEST_FILENAME).is_file()
        with (run_dir / "results_umath.csv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert rows[0]["item_id"] == "synthetic-1"
        assert rows[0]["item_verdict"] == "agree_sound"

    def test_undecided_is_written_as_empty_never_zero(
        self, ugmath_csv: Path, tmp_path: Path
    ) -> None:
        from linalg_rag.config import ExperimentConfig
        from linalg_rag.manifest import GitState, ResultsWriter, build_run_manifest
        from linalg_rag.seeding import set_global_seeds

        config = ExperimentConfig(
            experiment_id="synthetic_bench",
            research_question="rq3",
            seed=0,
            allow_dirty_worktree=True,
            paths={"output_root": str(tmp_path / "out")},  # type: ignore[arg-type]
            evaluation={"eval_sets": ["synthetic"]},  # type: ignore[arg-type]
        )
        manifest = build_run_manifest(
            config, set_global_seeds(0), git_state=GitState(commit="0" * 40, dirty=False)
        )
        run_dir = tmp_path / "out" / "run2"

        with ResultsWriter(run_dir, manifest) as writer:
            evaluate_ugmath(
                load_ugmath(ugmath_csv)[:1],
                FakeAgent(n_final_claims=2),
                FakeVerifier([VerificationOutcome.ABSTAINED]),
                writer=writer,
            )

        with (run_dir / "results_ugmath.csv").open(encoding="utf-8") as handle:
            row = next(csv.DictReader(handle))
        assert row["effective_accuracy"] == ""  # undecided, not False and not 0
        assert row["n_undecided"] == "3"


# ---------------------------------------------------------------------------
# The RQ3 procedure, and where UGMathBench sits in it
# ---------------------------------------------------------------------------


def _rq3_context(tmp_path: Path, extras: dict[str, str]):  # type: ignore[no-untyped-def]
    """A `RunContext` wired with the scripted stubs, for driver-level tests."""
    from linalg_rag.config import ExperimentConfig
    from linalg_rag.experiments.run import RunContext
    from linalg_rag.manifest import GitState, ResultsWriter, build_run_manifest
    from linalg_rag.seeding import set_global_seeds

    config = ExperimentConfig(
        experiment_id="synthetic_rq3",
        research_question="rq3",
        seed=0,
        allow_dirty_worktree=True,
        paths={"output_root": str(tmp_path / "out")},  # type: ignore[arg-type]
        evaluation={"eval_sets": ["synthetic"]},  # type: ignore[arg-type]
        extras=extras,
    )
    seeds = set_global_seeds(0)
    manifest = build_run_manifest(config, seeds, git_state=GitState(commit="0" * 40, dirty=False))
    run_dir = tmp_path / "out" / "run"
    writer = ResultsWriter(run_dir, manifest)
    components = {
        "agent": FakeAgent(),
        "verifier": FakeVerifier([VerificationOutcome.VERIFIED]),
        "validator": FakeJudge(True),
    }
    return RunContext(
        config=config, manifest=manifest, seeds=seeds, writer=writer, components=components
    )


class TestTheRq3Procedure:
    """D22 decided where variant consistency belongs: reported beside U-MATH as
    generalisation evidence, with no research question of its own. These pin the
    consequences of that, which are otherwise invisible from the code."""

    def test_both_benchmarks_run_and_are_summarised_separately(
        self, umath_csv: Path, ugmath_csv: Path, tmp_path: Path
    ) -> None:
        """Separate files, not one merged figure: U-MATH answers RQ3 and
        UGMathBench corroborates it, and D1 forbids a number spanning two
        instruments."""
        from linalg_rag.evaluation.benchmarks import run_rq3

        context = _rq3_context(
            tmp_path, {"umath_csv": str(umath_csv), "ugmath_csv": str(ugmath_csv)}
        )
        with context.writer:
            run_rq3(context)

        assert (context.run_dir / "summary_umath.json").is_file()
        assert (context.run_dir / "summary_ugmath.json").is_file()
        merged = list(context.run_dir.glob("summary_combined*")) + list(
            context.run_dir.glob("summary_all*")
        )
        assert merged == []

    def test_ugmath_is_optional_and_its_absence_is_a_valid_rq3_run(
        self, umath_csv: Path, tmp_path: Path
    ) -> None:
        """UGMathBench is evidence, not the question. A run without it still
        answers RQ3, so omitting it must not be an error."""
        from linalg_rag.evaluation.benchmarks import run_rq3

        context = _rq3_context(tmp_path, {"umath_csv": str(umath_csv)})
        with context.writer:
            run_rq3(context)

        assert (context.run_dir / "summary_umath.json").is_file()
        assert not (context.run_dir / "summary_ugmath.json").exists()

    def test_a_ugmath_path_that_does_not_exist_still_raises(
        self, umath_csv: Path, tmp_path: Path
    ) -> None:
        """Optional means "may be omitted", not "may be wrong". A config naming a
        file that is not there is a mistake, and silently skipping it would drop
        the corroborating evidence from a run that asked for it."""
        from linalg_rag.evaluation.benchmarks import run_rq3

        context = _rq3_context(
            tmp_path,
            {"umath_csv": str(umath_csv), "ugmath_csv": str(tmp_path / "absent.csv")},
        )
        with pytest.raises(FileNotFoundError), context.writer:
            run_rq3(context)

    def test_only_one_procedure_is_registered_for_rq3(self) -> None:
        """`register_experiment` refuses a duplicate, so UGMathBench is called by
        the RQ3 procedure rather than registered on its own. If someone later
        decorates it too, the import fails and this says why."""
        import linalg_rag.evaluation.benchmarks as benchmarks
        from linalg_rag.experiments.run import _PROCEDURES

        assert _PROCEDURES["rq3"] is benchmarks.run_rq3


class TestTheCorrectnessReportIsWrittenEitherWay:
    """D35. A run with no curated stratification writes down that it has none.

    Silence is the failure mode: an absent file reads as "not applicable", and
    the stratified report is very much applicable --- it simply could not be
    produced without inventing a partition.
    """

    def _run(self, tmp_path: Path, extras: dict[str, str]):  # type: ignore[no-untyped-def]
        from linalg_rag.evaluation.benchmarks import run_rq3

        context = _rq3_context(tmp_path, extras)
        with context.writer:
            run_rq3(context)
        return context

    def test_an_unstratified_run_writes_the_refusal_and_its_reason(
        self, umath_csv: Path, tmp_path: Path
    ) -> None:
        context = self._run(tmp_path, {"umath_csv": str(umath_csv)})
        payload = json.loads(
            (context.run_dir / "correctness_umath.json").read_text(encoding="utf-8")
        )
        assert payload["report"] is None
        assert payload["n_items_unstratified"] > 0
        assert "curated stratification" in payload["reason"]
        assert not (context.run_dir / "correctness_umath.csv").exists()

    def test_a_curated_run_writes_a_report_with_both_instruments(
        self, umath_csv: Path, tmp_path: Path
    ) -> None:
        from linalg_rag.evaluation.benchmarks import load_umath

        strata_file = tmp_path / "strata.yaml"
        strata_file.write_text(
            yaml.safe_dump(
                {
                    "validated_by": "course instructor",
                    "validated_on": "2026-09-01",
                    "strata": {item.item_id: "fully_verifiable" for item in load_umath(umath_csv)},
                }
            ),
            encoding="utf-8",
        )
        context = self._run(
            tmp_path, {"umath_csv": str(umath_csv), "umath_strata": str(strata_file)}
        )
        payload = json.loads(
            (context.run_dir / "correctness_umath.json").read_text(encoding="utf-8")
        )
        rows = payload["report"]
        assert {row["instrument"] for row in rows} == {"cas", "llm_judge"}
        assert (context.run_dir / "correctness_umath.csv").is_file()

    def test_a_half_curated_file_writes_the_refusal_instead_of_ending_the_run(
        self, umath_csv: Path, tmp_path: Path
    ) -> None:
        """The refusal is right --- a partition nobody completed must not be
        reported --- but it has to be *written*. Letting it propagate left the run
        with results and no correctness file at all, indistinguishable from a
        crash, and killed the legs that had not run yet."""
        # A signed, non-empty file whose entries do not reach the items this run
        # scored --- the shape a curator leaves behind partway through.
        strata_file = tmp_path / "half.yaml"
        strata_file.write_text(
            yaml.safe_dump(
                {
                    "validated_by": "course instructor",
                    "validated_on": "2026-09-01",
                    "strata": {"an-item-from-another-batch": "fully_verifiable"},
                }
            ),
            encoding="utf-8",
        )
        context = self._run(
            tmp_path, {"umath_csv": str(umath_csv), "umath_strata": str(strata_file)}
        )
        payload = json.loads(
            (context.run_dir / "correctness_umath.json").read_text(encoding="utf-8")
        )
        assert payload["report"] is None
        assert "no curated stratum" in payload["reason"]
        assert payload["n_items_stratified"] < payload["n_items_scored"]
        assert not (context.run_dir / "correctness_umath.csv").exists()

    def test_the_two_benchmarks_get_separate_files(
        self, umath_csv: Path, ugmath_csv: Path, tmp_path: Path
    ) -> None:
        """D1 and D22 again, at the level the reports are written: there is no
        code path that produces a correctness figure spanning both."""
        context = self._run(tmp_path, {"umath_csv": str(umath_csv), "ugmath_csv": str(ugmath_csv)})
        assert (context.run_dir / "correctness_umath.json").is_file()
        assert (context.run_dir / "correctness_ugmath.json").is_file()


class TestTheUmathAnswerIsCheckedToo:
    """The reference join has to reach *both* harnesses. It was wired into the
    UGMathBench path first and not the U-MATH one, which left U-MATH still
    verifying a solution against itself --- the exact failure D28 exists to
    close, half-closed."""

    def test_the_answer_outcome_is_recorded(self, umath_csv: Path) -> None:
        results = evaluate_umath(
            load_umath(umath_csv),
            FakeAgent(),
            FakeVerifier([VerificationOutcome.VERIFIED]),
            FakeJudge(True),
        )
        assert results[0].answer_outcome is VerificationOutcome.VERIFIED

    def test_a_wrong_answer_does_not_touch_the_judge_versus_cas_counts(
        self, umath_csv: Path
    ) -> None:
        """D1: the step counts measure judge-versus-CAS disagreement on the
        derivation, and the answer measures agreement with the benchmark. A
        figure spanning the two would answer neither question."""
        results = evaluate_umath(
            load_umath(umath_csv),
            FakeAgent(),
            FakeVerifier(
                [VerificationOutcome.VERIFIED],
                answer_script=[VerificationOutcome.REFUTED],
            ),
            FakeJudge(True),
        )
        result = results[0]
        assert result.answer_outcome is VerificationOutcome.REFUTED
        assert result.cas_refuted == 0  # the derivation was not refuted
        assert result.cas_verified == result.n_steps
        assert result.item_verdict is DoubleVerdict.AGREE_SOUND

    def test_a_latex_golden_answer_does_not_silently_verify(self, tmp_path: Path) -> None:
        """Through the **real** verifier, not the scripted double: U-MATH's
        answers are LaTeX, D27 routes a non-ASCII-infix span to OPAQUE, and the
        outcome has to be an abstention. A scripted stub cannot show this ---
        it would return whatever the script said."""
        from linalg_rag.verification.sympy_tool import SympyVerifier

        path = tmp_path / "latex_answer.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "uuid",
                    "subject",
                    "has_image",
                    "image",
                    "problem_statement",
                    "golden_answer",
                ],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "uuid": "synthetic-3",
                    "subject": "algebra",
                    "has_image": "False",
                    "image": "",
                    "problem_statement": "Synthetic problem with a LaTeX answer.",
                    "golden_answer": r"$y$ = $\\frac{3}{2}$",
                }
            )
        results = evaluate_umath(
            load_umath(path),
            FakeAgent(),
            SympyVerifier(tolerance=None, seconds=5.0, max_entries=100),
            FakeJudge(True),
        )
        assert results[0].answer_outcome is VerificationOutcome.ABSTAINED

    def test_an_item_with_no_reference_at_all_records_none_not_abstained(self) -> None:
        """`None` and ABSTAINED are different facts: one says the CAS could not
        decide a question, the other that it was never given one. Collapsing them
        would inflate the abstention rate with items that had nothing to check.

        Reachable through UGMathBench, whose variants may carry no answers;
        `adapt_umath` always yields at least an OPAQUE reference, so U-MATH
        cannot produce it."""
        from linalg_rag.evaluation.benchmarks import _answer_outcome

        agent = FakeAgent()
        solution = agent.solve("synthetic", item_id="x")
        assert _answer_outcome(solution, FakeVerifier([VerificationOutcome.VERIFIED]), ()) is None

    def test_the_answer_column_is_written_to_the_results_file(
        self, umath_csv: Path, tmp_path: Path
    ) -> None:
        from linalg_rag.evaluation.benchmarks import UMATH_RESULT_COLUMNS

        assert "answer_outcome" in UMATH_RESULT_COLUMNS


class TestJudgementsCannotCollide:
    def test_two_judgements_on_the_same_step_are_refused(self) -> None:
        """`_evaluate_umath_item` indexes the judgements by `step_index`, and a
        dict built from a sequence with a repeated key keeps only the last
        entry: a judgement that flagged a step as unsound was silently erased
        by a later one on the same index. The report now refuses to exist."""
        with pytest.raises(ValueError, match="more than one judgement"):
            ValidationReport(
                item_id="i",
                solution_id="s",
                step_judgements=(
                    StepJudgement(step_index=0, is_sound=False),
                    StepJudgement(step_index=0, is_sound=True),
                ),
                provenance=PROVENANCE,
            )

    def test_distinct_steps_are_still_accepted(self) -> None:
        report = ValidationReport(
            item_id="i",
            solution_id="s",
            step_judgements=(
                StepJudgement(step_index=0, is_sound=False),
                StepJudgement(step_index=1, is_sound=True),
            ),
            provenance=PROVENANCE,
        )
        assert len(report.step_judgements) == 2


class TestTheDisagreementCanBeLookedAt:
    """D67: `n_judge_false_positive` is the cell RQ3 turns on, and it was an
    integer with nothing behind it.

    The same blindness D65 fixed for the GAL leg, on the leg that *answers* the
    research question. The first GAL run showed what it costs: six refutations
    that looked like the CAS catching errors the judge missed were all one
    missing claim kind (D66), and only the claims made that visible.
    """

    def _rows(self, umath_csv: Path, verifier_script: list[VerificationOutcome]):  # type: ignore[no-untyped-def]
        from linalg_rag.evaluation.benchmarks import _evaluate_umath_item

        (item,) = load_umath(umath_csv)
        _, rows = _evaluate_umath_item(
            item,
            FakeAgent(),
            FakeVerifier(verifier_script),
            FakeJudge(True),
            source_csv="raw/test.csv",
        )
        return rows

    def test_every_claim_gets_a_row_with_its_expression(self, umath_csv: Path) -> None:
        rows = self._rows(umath_csv, [VerificationOutcome.VERIFIED])
        assert rows
        assert all(r.benchmark == "umath" for r in rows)
        assert all(r.claim_id and r.expression for r in rows)

    def test_the_row_carries_both_verdicts_so_the_cell_is_selectable(self, umath_csv: Path) -> None:
        """A refuted claim on a step the judge called sound is the finding. The
        row holds both, so nobody has to recompute the comparison to find it."""
        rows = self._rows(umath_csv, [VerificationOutcome.REFUTED])
        refuted = [r for r in rows if r.outcome is VerificationOutcome.REFUTED]
        assert refuted
        assert all(r.judge_sound is True for r in refuted)
        assert any(r.double_verdict == DoubleVerdict.JUDGE_FALSE_POSITIVE.value for r in refuted)

    def test_an_abstention_keeps_its_reason(self, umath_csv: Path) -> None:
        rows = self._rows(umath_csv, [VerificationOutcome.ABSTAINED])
        abstained = [r for r in rows if r.outcome is VerificationOutcome.ABSTAINED]
        assert abstained and all(r.abstention_reason for r in abstained)

    def test_an_item_that_never_produced_a_solution_yields_no_rows(self, umath_csv: Path) -> None:
        """Nothing was asserted, so there is nothing to keep --- and inventing a
        row would put a claim in the record that no solution ever made."""
        from linalg_rag.evaluation.benchmarks import _evaluate_umath_item

        (item,) = load_umath(umath_csv)
        result, rows = _evaluate_umath_item(
            item,
            FakeAgent(fail_on="Synthetic problem"),
            FakeVerifier([VerificationOutcome.VERIFIED]),
            FakeJudge(True),
            source_csv="raw/test.csv",
        )
        assert result.error
        assert rows == []


class TestTheUgmathLegSurvivesBeingInterrupted:
    """D64, on the leg that needs it most and had it least.

    UGMathBench is 498 items times three variants --- roughly five times the GAL
    run's call count, and long enough to overrun a seven-hour partition slot. So
    an interruption is expected rather than exceptional, and until now the job
    that hit the wall clock discarded everything it had computed.

    Written per ITEM and not per variant, which matches what is being resumed:
    `effective_accuracy` is a fact about all of an item's variants together
    (D9), so half an item is not a partial result but no result.
    """

    def test_an_item_already_scored_is_not_asked_again(
        self, ugmath_csv: Path, tmp_path: Path
    ) -> None:
        checkpoint = tmp_path / "ck.jsonl"
        evaluate_ugmath(
            load_ugmath(ugmath_csv),
            FakeAgent(n_final_claims=2),
            FakeVerifier([VerificationOutcome.VERIFIED]),
            checkpoint=checkpoint,
        )
        again = FakeAgent(n_final_claims=2)
        results = evaluate_ugmath(
            load_ugmath(ugmath_csv),
            again,
            FakeVerifier([VerificationOutcome.VERIFIED]),
            checkpoint=checkpoint,
        )
        assert again.seen == [], "an item on the checkpoint was solved a second time"
        assert all(r.n_verified == 3 for r in results)

    def test_without_a_checkpoint_every_item_is_asked_again(
        self, ugmath_csv: Path, tmp_path: Path
    ) -> None:
        """The falsification: the assertion above must fail for the right
        reason, not because the fake agent records nothing."""
        evaluate_ugmath(
            load_ugmath(ugmath_csv),
            FakeAgent(n_final_claims=2),
            FakeVerifier([VerificationOutcome.VERIFIED]),
        )
        again = FakeAgent(n_final_claims=2)
        evaluate_ugmath(
            load_ugmath(ugmath_csv), again, FakeVerifier([VerificationOutcome.VERIFIED])
        )
        assert len(again.seen) == 6

    def test_an_item_the_endpoint_never_answered_is_asked_again(
        self, ugmath_csv: Path, tmp_path: Path
    ) -> None:
        """D69's rule here too: network noise is not a verdict, so it does not
        get to remove an item from a benchmark permanently."""
        checkpoint = tmp_path / "ck.jsonl"
        evaluate_ugmath(
            load_ugmath(ugmath_csv),
            FakeAgent(n_final_claims=2, fail_on="Synthetic problem"),
            FakeVerifier([VerificationOutcome.VERIFIED]),
            checkpoint=checkpoint,
        )
        again = FakeAgent(n_final_claims=2)
        results = evaluate_ugmath(
            load_ugmath(ugmath_csv),
            again,
            FakeVerifier([VerificationOutcome.VERIFIED]),
            checkpoint=checkpoint,
        )
        assert again.seen, "an errored item was treated as done"
        assert all(r.error is None for r in results)

    def test_a_truncated_last_line_is_dropped_rather_than_fatal(
        self, ugmath_csv: Path, tmp_path: Path
    ) -> None:
        """A checkpoint that refuses to load after the crash it exists for is no
        checkpoint."""
        checkpoint = tmp_path / "ck.jsonl"
        checkpoint.write_text('{"result": {"item_id": "ug1", "trunca', encoding="utf-8")
        results = evaluate_ugmath(
            load_ugmath(ugmath_csv),
            FakeAgent(n_final_claims=2),
            FakeVerifier([VerificationOutcome.VERIFIED]),
            checkpoint=checkpoint,
        )
        assert len(results) == 2

    def test_the_three_legs_do_not_share_a_checkpoint_name(self) -> None:
        """One configuration scores three eval sets (D51). A single filename
        would let one leg read another's lines, and every one of them would be
        dropped as unparseable --- silently, since that is exactly the rule that
        keeps a truncated line from being fatal."""
        from linalg_rag.evaluation import benchmarks

        source = Path(benchmarks.__file__).read_text(encoding="utf-8")
        assert ".checkpoint-umath-" in source
        assert ".checkpoint-ugmath-" in source


class TestTheUmathLegSurvivesBeingInterrupted:
    """D64, applied to the leg that answers RQ3 (D22).

    GAL got checkpointing first because it was the longer run. Then the GAL run
    itself measured why this leg needs it too: the endpoint dropped six of its
    312 items, one at item 9. U-MATH is hours of network calls with the same
    endpoint, and until now an interruption discarded all of it.
    """

    def test_an_item_already_scored_is_not_asked_again(
        self, umath_csv: Path, tmp_path: Path
    ) -> None:
        checkpoint = tmp_path / "ck.jsonl"
        evaluate_umath(
            load_umath(umath_csv),
            FakeAgent(),
            FakeVerifier([VerificationOutcome.VERIFIED]),
            FakeJudge(True),
            checkpoint=checkpoint,
        )
        again = FakeAgent()
        results = evaluate_umath(
            load_umath(umath_csv),
            again,
            FakeVerifier([VerificationOutcome.VERIFIED]),
            FakeJudge(True),
            checkpoint=checkpoint,
        )
        assert again.seen == []
        assert results[0].cas_verified == 2

    def test_an_item_the_endpoint_never_answered_is_asked_again(
        self, umath_csv: Path, tmp_path: Path
    ) -> None:
        """D69's rule, on this leg too: network noise is not a verdict, so it
        does not get to remove an item from a benchmark permanently."""
        checkpoint = tmp_path / "ck.jsonl"
        evaluate_umath(
            load_umath(umath_csv),
            FakeAgent(fail_on="Synthetic problem"),
            FakeVerifier([VerificationOutcome.VERIFIED]),
            FakeJudge(True),
            checkpoint=checkpoint,
        )
        again = FakeAgent()
        results = evaluate_umath(
            load_umath(umath_csv),
            again,
            FakeVerifier([VerificationOutcome.VERIFIED]),
            FakeJudge(True),
            checkpoint=checkpoint,
        )
        assert len(again.seen) == 1
        assert results[0].error is None

    def test_a_truncated_last_line_is_dropped_rather_than_fatal(
        self, umath_csv: Path, tmp_path: Path
    ) -> None:
        checkpoint = tmp_path / "ck.jsonl"
        checkpoint.write_text('{"result": {"item_id": "u1", "trunca', encoding="utf-8")
        agent = FakeAgent()
        evaluate_umath(
            load_umath(umath_csv),
            agent,
            FakeVerifier([VerificationOutcome.VERIFIED]),
            FakeJudge(True),
            checkpoint=checkpoint,
        )
        assert len(agent.seen) == 1

    def test_without_a_checkpoint_nothing_is_written(self, umath_csv: Path, tmp_path: Path) -> None:
        evaluate_umath(
            load_umath(umath_csv),
            FakeAgent(),
            FakeVerifier([VerificationOutcome.VERIFIED]),
            FakeJudge(True),
        )
        assert not list(tmp_path.glob("*.jsonl"))


class TestARefutationCarriesTheStepItCameFrom:
    """D67, completed. The claim alone cannot be classified.

    Measured, not argued: on 2026-09-06 all eight of the U-MATH run's
    `judge_false_positive` rows dissolved under hand audit --- three had dropped
    units (`1 = 4/3`, from a 1.5in : 2ft map scale), two were roundings the
    problem itself asked for ("to the nearest whole number"), one was an
    equation the CAS read as an identity. Every one of those is a property of
    the *step*, invisible in the claim.
    """

    def test_the_statement_reaches_the_row(self, umath_csv: Path) -> None:
        results = evaluate_umath(
            load_umath(umath_csv),
            FakeAgent(),
            FakeVerifier([VerificationOutcome.REFUTED]),
            FakeJudge(True),
        )
        assert results
        from linalg_rag.evaluation.benchmarks import BENCHMARK_CLAIM_COLUMNS

        assert "statement" in BENCHMARK_CLAIM_COLUMNS

    def test_it_survives_the_csv_write(self, umath_csv: Path, tmp_path: Path) -> None:
        """The audit reads the file, not the objects."""
        from linalg_rag.config import ExperimentConfig
        from linalg_rag.manifest import GitState, ResultsWriter, build_run_manifest
        from linalg_rag.seeding import set_global_seeds

        config = ExperimentConfig(
            experiment_id="synthetic_bench",
            research_question="rq3",
            seed=0,
            allow_dirty_worktree=True,
            paths={"output_root": str(tmp_path / "out")},  # type: ignore[arg-type]
            evaluation={"eval_sets": ["synthetic"]},  # type: ignore[arg-type]
        )
        manifest = build_run_manifest(
            config, set_global_seeds(0), git_state=GitState(commit="0" * 40, dirty=False)
        )
        run_dir = tmp_path / "out" / "run"
        with ResultsWriter(run_dir, manifest) as writer:
            evaluate_umath(
                load_umath(umath_csv),
                FakeAgent(),
                FakeVerifier([VerificationOutcome.REFUTED]),
                FakeJudge(True),
                writer=writer,
            )
        with (run_dir / "claims_umath.csv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert rows
        assert all(r["statement"].startswith("synthetic step") for r in rows)


def _writer(tmp_path: Path):  # type: ignore[no-untyped-def]
    """A writer over a scratch directory, for the three tests below."""
    from linalg_rag.config import ExperimentConfig
    from linalg_rag.manifest import GitState, ResultsWriter, build_run_manifest
    from linalg_rag.seeding import set_global_seeds

    config = ExperimentConfig(
        experiment_id="synthetic_bench",
        research_question="rq3",
        seed=0,
        allow_dirty_worktree=True,
        paths={"output_root": str(tmp_path / "out")},  # type: ignore[arg-type]
        evaluation={"eval_sets": ["synthetic"]},  # type: ignore[arg-type]
    )
    manifest = build_run_manifest(
        config, set_global_seeds(0), git_state=GitState(commit="0" * 40, dirty=False)
    )
    return ResultsWriter(tmp_path / "out" / "run", manifest)


class TestTheUgmathRefutationsCanBeLookedAt:
    """D88: the third leg keeps its evidence, as the other two already did.

    The first complete run of this leg refuted **1,198 variants of 1,488** and
    kept none of them. A count with nothing behind it cannot be audited (D24),
    shown, or told apart from a verifier defect --- which is D65's sentence,
    written for GAL, arriving here two months later. It matters most on this
    leg: U-MATH's eight refutations all dissolved once the rows existed.
    """

    def test_the_claims_file_is_written(self, ugmath_csv: Path, tmp_path: Path) -> None:
        with _writer(tmp_path) as writer:
            evaluate_ugmath(
                load_ugmath(ugmath_csv),
                FakeAgent(n_final_claims=2),
                FakeVerifier([VerificationOutcome.REFUTED]),
                writer=writer,
            )
        rows = list(
            csv.DictReader((tmp_path / "out" / "run" / "claims_ugmath.csv").open(encoding="utf-8"))
        )
        assert rows, "a refuted run wrote no claim rows"
        assert {r["benchmark"] for r in rows} == {"ugmath"}
        assert all(r["variant"] for r in rows), "a row that names no variant cannot be found again"

    def test_a_row_says_which_of_the_two_checks_produced_it(
        self, ugmath_csv: Path, tmp_path: Path
    ) -> None:
        """The distinction the run could not make: "the derivation asserts
        something false" and "the final answer is not the benchmark's" combine
        under D3 into one outcome, and afterwards nothing tells them apart."""
        with _writer(tmp_path) as writer:
            evaluate_ugmath(
                load_ugmath(ugmath_csv),
                FakeAgent(n_final_claims=2),
                FakeVerifier([VerificationOutcome.REFUTED]),
                writer=writer,
            )
        rows = list(
            csv.DictReader((tmp_path / "out" / "run" / "claims_ugmath.csv").open(encoding="utf-8"))
        )
        assert {r["check"] for r in rows} == {"step", "answer"}

    def test_the_outcome_is_the_one_the_result_row_reports(
        self, ugmath_csv: Path, tmp_path: Path
    ) -> None:
        """The evidence must describe the verdict that was reported, so the
        traversal that collects rows is the one that decides the variant ---
        not a second pass with slightly different rules."""
        with _writer(tmp_path) as writer:
            results = evaluate_ugmath(
                load_ugmath(ugmath_csv),
                FakeAgent(n_final_claims=2),
                FakeVerifier([VerificationOutcome.REFUTED]),
                writer=writer,
            )
        rows = list(
            csv.DictReader((tmp_path / "out" / "run" / "claims_ugmath.csv").open(encoding="utf-8"))
        )
        for result in results:
            outcomes = {r["outcome"] for r in rows if r["item_id"] == result.item_id}
            assert outcomes == {"refuted"}
            assert result.n_refuted == result.n_variants

    def test_a_checkpoint_without_claims_is_not_resumable(
        self, ugmath_csv: Path, tmp_path: Path
    ) -> None:
        """The checkpoint of the first full run is exactly such a file (496
        items). Resuming from it would produce a `claims_ugmath.csv` missing
        precisely the items already solved --- partial evidence that looks
        complete, which is worse than none."""
        checkpoint = tmp_path / "ck.jsonl"
        evaluate_ugmath(
            load_ugmath(ugmath_csv),
            FakeAgent(n_final_claims=2),
            FakeVerifier([VerificationOutcome.VERIFIED]),
            checkpoint=checkpoint,
        )
        stripped = "\n".join(
            json.dumps({"result": json.loads(line)["result"]})
            for line in checkpoint.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
        checkpoint.write_text(stripped + "\n", encoding="utf-8")

        again = FakeAgent(n_final_claims=2)
        evaluate_ugmath(
            load_ugmath(ugmath_csv),
            again,
            FakeVerifier([VerificationOutcome.VERIFIED]),
            checkpoint=checkpoint,
        )
        assert again.seen, "an item whose evidence was never kept was treated as done"


class TestAFailedGenerationIsNotFree:
    """The benchmark harnesses record a failed generation's spend too, and a
    UGMathBench item no longer sums only the variants that succeeded (D7)."""

    class _SpentFailure(RuntimeError):
        prompt_tokens = 100
        completion_tokens = 7
        latency_ms = 5.0

    class _AlwaysFails:
        def __init__(self, error: type[BaseException]) -> None:
            self.error = error

        def solve(self, problem, *, item_id=None, n_sub_answers=None):  # type: ignore[no-untyped-def]
            raise self.error("synthetic")

    def test_umath_records_the_spend(self, umath_csv: Path) -> None:
        results = evaluate_umath(
            load_umath(umath_csv),
            self._AlwaysFails(self._SpentFailure),
            FakeVerifier([VerificationOutcome.VERIFIED]),
            FakeJudge(True),
        )
        assert (results[0].generator_prompt_tokens, results[0].generator_completion_tokens) == (
            100,
            7,
        )
        assert results[0].latency_ms == 5.0

    def test_ugmath_sums_the_failed_variants(self, ugmath_csv: Path) -> None:
        results = evaluate_ugmath(
            load_ugmath(ugmath_csv)[:1],
            self._AlwaysFails(self._SpentFailure),
            FakeVerifier([VerificationOutcome.VERIFIED]),
        )
        assert results[0].generator_prompt_tokens == 300  # three variants
        assert results[0].generator_completion_tokens == 21

    def test_ugmath_with_a_failure_of_unknown_cost_is_unknown(self, ugmath_csv: Path) -> None:
        results = evaluate_ugmath(
            load_ugmath(ugmath_csv)[:1],
            self._AlwaysFails(RuntimeError),
            FakeVerifier([VerificationOutcome.VERIFIED]),
        )
        assert results[0].generator_prompt_tokens is None
