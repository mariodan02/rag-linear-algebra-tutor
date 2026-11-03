"""RQ3 over the course's own evaluation set.

Two things this harness has that the benchmark ones do not, and both are what
the tests below are about: it keeps the per-claim outcomes, so
`solution_correctness` can be called with the real thing rather than with
identifiers invented to fit a signature; and its items carry their stratum
already, so there is no separate stratification file and no refusal branch ---
an uncurated set never gets this far.

All fixtures are synthetic. The problem text written to `tmp_path` is invented,
never corpus material.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from linalg_rag.evaluation.gal_harness import (
    GAL_CLAIM_COLUMNS,
    GAL_RESULT_COLUMNS,
    GAL_STEP_COLUMNS,
    evaluate_gal,
    load_problem_text,
    summarise_gal,
)
from linalg_rag.protocols import StepJudgement, ValidationReport
from linalg_rag.types import (
    ClaimKind,
    ComponentProvenance,
    ContentRef,
    EvaluationItem,
    FormalClaim,
    Instrument,
    Solution,
    SolutionStep,
    VerifiabilityStratum,
    VerificationOutcome,
    VerificationResult,
)

PROVENANCE = ComponentProvenance(
    component="test", implementation="tests.test_gal_harness", config_hash="0" * 64
)
FULLY = VerifiabilityStratum.FULLY
NOT = VerifiabilityStratum.NOT


# ---------------------------------------------------------------------------
# Synthetic content root and stubs
# ---------------------------------------------------------------------------


@pytest.fixture
def content_root(tmp_path: Path) -> Path:
    """A content root outside version control, as a real run's would be."""
    root = tmp_path / "content"
    (root / "problems").mkdir(parents=True)
    for item_id in ("gal-1", "gal-2"):
        (root / "problems" / f"{item_id}.tex").write_text(
            f"Synthetic problem {item_id}: state the placeholder property.", encoding="utf-8"
        )
    return root


def item(item_id: str = "gal-1", *, stratum: VerifiabilityStratum = FULLY) -> EvaluationItem:
    return EvaluationItem(
        item_id=item_id,
        topic="synthetic",
        stratum=stratum,
        syllabus_refs=("theorem_synthetic",),
        problem_ref=ContentRef(relative_path=f"problems/{item_id}.tex"),
    )


class FakeAgent:
    """Two steps, the second final. ``fail`` makes generation raise."""

    def __init__(self, *, fail: bool = False, n_claims: int = 1) -> None:
        self.fail = fail
        self.n_claims = n_claims
        self.seen: list[str] = []

    def solve(self, problem, *, item_id=None, n_sub_answers=None):  # type: ignore[no-untyped-def]
        self.seen.append(problem)
        if self.fail:
            raise RuntimeError("synthetic generation failure")
        steps = tuple(
            SolutionStep(
                step_index=i,
                statement=f"synthetic step {i}",
                claims=tuple(
                    FormalClaim(
                        claim_id=f"{item_id}-c{i}-{j}", kind=ClaimKind.EQUALITY, expression="1 = 1"
                    )
                    # `min` so that n_claims=0 means a solution that
                    # formalises NOTHING --- the D73 case. Unchanged for
                    # every other value: 1 on the first step, n on the last.
                    for j in range(self.n_claims if i == 1 else min(1, self.n_claims))
                ),
                is_final=(i == 1),
            )
            for i in range(2)
        )
        return Solution(
            solution_id=f"sol-{item_id}", item_id=item_id or "x", steps=steps, provenance=PROVENANCE
        )


class FakeVerifier:
    """Scripted outcomes, one per claim, cycling."""

    supported_claim_kinds = frozenset({ClaimKind.EQUALITY})

    def __init__(self, script: list[VerificationOutcome]) -> None:
        self.script = script
        self.calls = 0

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
        raise AssertionError(
            "the GAL harness must not call verify_answer: the evaluation set stores no "
            "parsed reference answer, and pretending it does would compare a solution "
            "against prose"
        )


class FakeJudge:
    def __init__(self, sound: bool | None) -> None:
        self.sound = sound
        self.seen: list[str] = []

    def validate(self, item, solution, *, problem=None, evidence=None):  # type: ignore[no-untyped-def]
        self.seen.append(item.item_id)
        return ValidationReport(
            item_id=item.item_id,
            solution_id=solution.solution_id,
            overall_is_sound=self.sound,
            step_judgements=tuple(
                StepJudgement(step_index=s.step_index, is_sound=self.sound) for s in solution.steps
            ),
            rationale="synthetic",
            provenance=PROVENANCE,
        )


def run(content_root: Path, items, verifier=None, agent=None, judge=None):  # type: ignore[no-untyped-def]
    return evaluate_gal(
        items,
        agent or FakeAgent(),
        verifier or FakeVerifier([VerificationOutcome.VERIFIED]),
        judge or FakeJudge(True),
        content_root=content_root,
    )


# ---------------------------------------------------------------------------


class TestTheProblemTextComesFromOutsideGit:
    def test_the_ref_resolves_under_the_content_root(self, content_root: Path) -> None:
        """`load_gal_items` used to bake the content root into `relative_path`,
        which `ContentRef.resolve` then prepended again. Nothing had ever
        resolved a GAL ref, so the doubled path could not surface."""
        text = load_problem_text(item(), content_root)
        assert "Synthetic problem gal-1" in text

    def test_the_agent_is_given_the_text_not_the_path(self, content_root: Path) -> None:
        agent = FakeAgent()
        run(content_root, [item()], agent=agent)
        assert agent.seen and "Synthetic problem" in agent.seen[0]

    def test_an_unreadable_item_is_recorded_not_raised(self, content_root: Path) -> None:
        """One missing file must not end a run over the other 492. The text lives
        outside version control by design, so its absence is a fact about the
        machine rather than a result."""
        evaluation = run(content_root, [item("gal-missing")])
        (result,) = evaluation.results
        assert result.error is not None
        assert "unreadable" in result.error
        assert all(r.correct is None for r in evaluation.records)


class TestWhatCorrectMeansHere:
    def test_a_verified_final_claim_is_correct(self, content_root: Path) -> None:
        evaluation = run(content_root, [item()])
        cas = next(r for r in evaluation.records if r.instrument is Instrument.CAS)
        assert cas.correct is True

    def test_the_note_says_it_is_not_a_match_against_a_stored_answer(
        self, content_root: Path
    ) -> None:
        """The column is called `cas` on both this harness and the benchmark
        ones, and it means different things. Without the note a reader lines up
        two accuracies that answer different questions."""
        evaluation = run(content_root, [item()])
        cas = next(r for r in evaluation.records if r.instrument is Instrument.CAS)
        assert cas.note is not None
        assert "stored answer" in cas.note

    def test_no_reference_answer_is_ever_consulted(self, content_root: Path) -> None:
        """`FakeVerifier.verify_answer` raises. The GAL set has no parsed
        reference, so calling it would compare a solution against prose."""
        run(content_root, [item()])  # would raise AssertionError if called

    def test_an_abstained_final_claim_is_undecided_not_wrong(self, content_root: Path) -> None:
        evaluation = run(
            content_root, [item()], verifier=FakeVerifier([VerificationOutcome.ABSTAINED])
        )
        cas = next(r for r in evaluation.records if r.instrument is Instrument.CAS)
        assert cas.correct is None

    def test_a_right_answer_from_a_refuted_derivation_is_visible(self, content_root: Path) -> None:
        """D21. The first claim is refuted, the final one verified --- the shape
        the whole experiment exists to make visible."""
        evaluation = run(
            content_root,
            [item()],
            verifier=FakeVerifier([VerificationOutcome.REFUTED, VerificationOutcome.VERIFIED]),
        )
        (result,) = evaluation.results
        assert result.answer_outcome is VerificationOutcome.VERIFIED
        assert result.derivation_outcome is VerificationOutcome.REFUTED
        cas = next(r for r in evaluation.records if r.instrument is Instrument.CAS)
        assert cas.correct is True
        assert cas.derivation is VerificationOutcome.REFUTED


class TestBothInstrumentsAreRecorded:
    def test_two_records_per_item(self, content_root: Path) -> None:
        evaluation = run(content_root, [item("gal-1"), item("gal-2")])
        assert len(evaluation.records) == 4
        assert {r.instrument for r in evaluation.records} == {
            Instrument.CAS,
            Instrument.LLM_JUDGE,
        }

    def test_the_judge_row_has_no_derivation(self, content_root: Path) -> None:
        evaluation = run(
            content_root, [item()], verifier=FakeVerifier([VerificationOutcome.REFUTED])
        )
        judge = next(r for r in evaluation.records if r.instrument is Instrument.LLM_JUDGE)
        assert judge.derivation is None

    def test_an_unjudged_item_is_undecided(self, content_root: Path) -> None:
        evaluation = run(content_root, [item()], judge=FakeJudge(None))
        judge = next(r for r in evaluation.records if r.instrument is Instrument.LLM_JUDGE)
        assert judge.correct is None

    def test_an_unreachable_judge_costs_one_item_not_the_run(self, content_root: Path) -> None:
        """Same guard as the benchmark harness, asserted on this one too.

        The helper is shared, so this pins the wiring rather than the rule: a
        judge that raises must leave the CAS row of the same item standing.
        """

        class _FailingJudge:
            def validate(self, item, solution, *, problem=None, evidence=None):  # type: ignore[no-untyped-def]
                raise TimeoutError("the judge went away")

        evaluation = run(content_root, [item()], judge=_FailingJudge())
        judge = next(r for r in evaluation.records if r.instrument is Instrument.LLM_JUDGE)
        cas = next(r for r in evaluation.records if r.instrument is Instrument.CAS)
        assert judge.correct is None
        assert cas.correct is not None
        assert evaluation.results[0].judge_rationale is not None
        assert "judge unavailable" in evaluation.results[0].judge_rationale

    def test_a_refused_judge_reply_reaches_the_row(self, content_root: Path) -> None:
        """The raw reply a judge abstained on must reach the checkpoint row, or
        the abstention stays as unauditable as it was before it was kept."""

        class _RefusingJudge:
            def validate(self, item, solution, *, problem=None, evidence=None):  # type: ignore[no-untyped-def]
                return ValidationReport(
                    item_id=item.item_id,
                    solution_id=solution.solution_id,
                    rationale="judge abstained: a `steps` entry is not an object",
                    provenance=PROVENANCE,
                    raw_reply='{"steps": ["sound"]}',
                )

        refused = run(content_root, [item()], judge=_RefusingJudge()).results[0]
        assert refused.judge_raw_reply == '{"steps": ["sound"]}'
        assert run(content_root, [item()]).results[0].judge_raw_reply is None

    def test_generation_failure_is_undecided_under_both(self, content_root: Path) -> None:
        evaluation = run(content_root, [item()], agent=FakeAgent(fail=True))
        assert all(r.correct is None for r in evaluation.records)
        assert all(r.note and "not scored" in r.note for r in evaluation.records)


class TestTheStratumComesFromTheItem:
    def test_it_travels_onto_the_row_and_the_record(self, content_root: Path) -> None:
        """Reading a stratum back must not require re-opening the evaluation
        set: that is how a stratum and a number drift apart."""
        evaluation = run(content_root, [item(stratum=NOT)])
        assert evaluation.results[0].stratum is NOT
        assert all(r.stratum is NOT for r in evaluation.records)

    def test_two_strata_stay_in_separate_groups(self, content_root: Path) -> None:
        from linalg_rag.evaluation.aggregation import aggregate_correctness

        evaluation = run(content_root, [item("gal-1", stratum=FULLY), item("gal-2", stratum=NOT)])
        report = aggregate_correctness(list(evaluation.records))
        assert len(report) == 4  # two strata x two instruments


class TestTheSummary:
    def test_it_counts_per_stratum_and_reports_no_accuracy(self, content_root: Path) -> None:
        """A summary helper is exactly where a cross-stratum figure would
        reappear after `StratifiedCorrectnessReport` refused to compute one."""
        evaluation = run(content_root, [item("gal-1", stratum=FULLY), item("gal-2", stratum=NOT)])
        summary = summarise_gal(list(evaluation.results))
        assert summary["items_by_stratum"] == {"fully_verifiable": 1, "not_verifiable": 1}
        assert not [key for key in summary if "accuracy" in key]

    def test_it_records_how_many_items_carry_syllabus_refs(self, content_root: Path) -> None:
        """The ground truth D31 produced, carried into the run that had it."""
        evaluation = run(content_root, [item()])
        assert summarise_gal(list(evaluation.results))["n_items_with_syllabus_refs"] == 1


class TestTheDriver:
    def _context(self, tmp_path: Path, content_root: Path, extras: dict[str, str]):  # type: ignore[no-untyped-def]
        from linalg_rag.config import ExperimentConfig
        from linalg_rag.experiments.run import RunContext
        from linalg_rag.manifest import GitState, ResultsWriter, build_run_manifest
        from linalg_rag.seeding import set_global_seeds

        config = ExperimentConfig(
            experiment_id="synthetic_gal",
            research_question="rq3",
            seed=0,
            allow_dirty_worktree=True,
            paths={  # type: ignore[arg-type]
                "output_root": str(tmp_path / "out"),
                "content_root": str(content_root),
            },
            evaluation={"eval_sets": ["synthetic"]},  # type: ignore[arg-type]
            extras=extras,
        )
        seeds = set_global_seeds(0)
        manifest = build_run_manifest(
            config, seeds, git_state=GitState(commit="0" * 40, dirty=False)
        )
        writer = ResultsWriter(tmp_path / "out" / "run", manifest)
        return RunContext(
            config=config,
            manifest=manifest,
            seeds=seeds,
            writer=writer,
            components={
                "agent": FakeAgent(),
                "verifier": FakeVerifier([VerificationOutcome.VERIFIED]),
                "validator": FakeJudge(True),
            },
        )

    def write_items(self, tmp_path: Path, *, curated: bool, n: int = 1) -> Path:
        payload: dict[str, object] = {
            "items": [
                {
                    "item_id": f"gal-{i}",
                    "topic": "synthetic",
                    "stratum": "fully_verifiable" if curated else None,
                    "syllabus_refs": ["theorem_synthetic"],
                }
                for i in range(1, n + 1)
            ]
        }
        if curated:
            payload |= {"validated_by": "course instructor", "validated_on": "2026-09-01"}
        path = tmp_path / "items.yaml"
        path.write_text(yaml.safe_dump(payload), encoding="utf-8")
        return path

    def test_a_curated_set_produces_a_report(self, tmp_path: Path, content_root: Path) -> None:
        from linalg_rag.evaluation.gal_harness import run_gal_experiment

        items_path = self.write_items(tmp_path, curated=True)
        context = self._context(tmp_path, content_root, {"gal_items": str(items_path)})
        with context.writer:
            run_gal_experiment(context)

        payload = json.loads((context.run_dir / "correctness_gal.json").read_text(encoding="utf-8"))
        assert {row["instrument"] for row in payload["report"]} == {"cas", "llm_judge"}
        assert (context.run_dir / "results_gal.csv").is_file()
        assert (context.run_dir / "correctness_gal.csv").is_file()

    def test_an_uncurated_set_ends_the_run(self, tmp_path: Path, content_root: Path) -> None:
        """Unlike a benchmark, this evaluation set *is* the experiment: without
        a curated stratification there is nothing left to report, so it raises
        rather than writing a refusal artefact (D30, D35)."""
        from linalg_rag.evaluation.gal_evalset import GalEvalSetError
        from linalg_rag.evaluation.gal_harness import run_gal_experiment

        items_path = self.write_items(tmp_path, curated=False)
        context = self._context(tmp_path, content_root, {"gal_items": str(items_path)})
        with pytest.raises(GalEvalSetError), context.writer:
            run_gal_experiment(context)

    def test_rq3_runs_gal_alone_when_it_is_the_only_leg_named(
        self, tmp_path: Path, content_root: Path
    ) -> None:
        """D62. This used to assert the opposite --- that U-MATH raised first ---
        because the benchmark leg was mandatory, so reaching the course's own
        evaluation set meant paying for 150 benchmark items that write a refusal
        (D35) on the way. The GAL leg is still reached only *through* the RQ3
        procedure and is still not registered on its own; what changed is that
        it no longer needs a benchmark beside it.
        """
        from linalg_rag.evaluation.benchmarks import run_rq3

        items_path = self.write_items(tmp_path, curated=True)
        context = self._context(tmp_path, content_root, {"gal_items": str(items_path)})
        with context.writer:
            run_rq3(context)
            run = json.loads(context.writer.path("summary_run.json").read_text(encoding="utf-8"))
            gal_written = context.writer.path("summary_gal.json").is_file()
        assert run["legs_scored"] == ["gal"]
        assert run["answers_rq3"] is False
        assert "does not answer RQ3" in run["caveat"]
        assert gal_written

    def test_a_run_that_names_no_evaluation_set_is_refused(
        self, tmp_path: Path, content_root: Path
    ) -> None:
        """A run scoring nothing is a misconfiguration, not an empty result, so
        it fails before anything describes results that will never exist."""
        from linalg_rag.evaluation.benchmarks import run_rq3

        context = self._context(tmp_path, content_root, {})
        with pytest.raises(ValueError, match="names no evaluation set"), context.writer:
            run_rq3(context)

    def test_the_item_limit_reaches_the_summary_and_says_it_is_partial(
        self, tmp_path: Path, content_root: Path
    ) -> None:
        """The manifest alone is not enough: the summary is what a reader opens,
        and a ten-item smoke run must never read as a complete one."""
        from linalg_rag.evaluation.benchmarks import run_rq3

        # Two items and a limit of one: a cap that cuts nothing leaves the run
        # complete, which is the right reading and not what this pins.
        items_path = self.write_items(tmp_path, curated=True, n=2)
        context = self._context(
            tmp_path, content_root, {"gal_items": str(items_path), "item_limit": 1}
        )
        with context.writer:
            run_rq3(context)
            summary = json.loads(
                context.writer.path("summary_gal.json").read_text(encoding="utf-8")
            )
        assert summary["scope"]["item_limit"] == 1
        assert summary["scope"]["n_scored"] == 1
        assert summary["scope"]["n_available"] == 2
        assert summary["scope"]["complete"] is False

    def test_a_gal_path_that_does_not_exist_raises(
        self, tmp_path: Path, content_root: Path
    ) -> None:
        from linalg_rag.evaluation.gal_harness import run_gal_experiment

        context = self._context(
            tmp_path, content_root, {"gal_items": str(tmp_path / "absent.yaml")}
        )
        with pytest.raises(FileNotFoundError), context.writer:
            run_gal_experiment(context)


class TestTheResultColumnsAreStable:
    def test_every_field_is_a_column(self) -> None:
        """Column order derived from whichever row came first is not stable
        across runs, and a table regenerated in a different order is a needless
        diff in the thesis."""
        from linalg_rag.evaluation.gal_harness import GalResult

        assert tuple(GalResult.model_fields) == GAL_RESULT_COLUMNS


class TestAClaimTheVerifierNeverAnsweredIsNotDropped:
    """A gap through which a partly checked answer read as a checked one.

    `verify_step` promises one result per claim. A claim that got none used to be
    filtered out of `final_claim_ids` and left absent from `outcomes`, so the
    answer outcome was the worst over whatever *did* come back: two verified
    claims out of three certified the answer while the third was never decided.
    D3 forbids exactly that --- "a partly checked step is not a checked step" ---
    and the gap let it happen without touching the rule.

    Unreachable with `SympyVerifier`, which returns one result per claim. Kept
    because what it costs is a reliability figure that is too high, in the
    measurement this thesis is centrally about.
    """

    class SilentOnLastClaim:
        """A verdict for every claim but the last: the contract broken in the
        direction that flatters the result."""

        def verify(self, claim):  # type: ignore[no-untyped-def]
            raise AssertionError("unused")

        def verify_step(self, step):  # type: ignore[no-untyped-def]
            return tuple(
                VerificationResult(
                    claim_id=claim.claim_id,
                    outcome=VerificationOutcome.VERIFIED,
                    provenance=PROVENANCE,
                )
                for claim in step.claims[:-1]
            )

        def verify_answer(self, step, references):  # type: ignore[no-untyped-def]
            raise AssertionError("the GAL harness must not call verify_answer")

    def test_the_unanswered_claim_is_counted_not_dropped(self, content_root: Path) -> None:
        evaluation = run(
            content_root,
            [item()],
            agent=FakeAgent(n_claims=3),
            verifier=self.SilentOnLastClaim(),
        )
        # `FakeAgent` emits one claim in step 0 and three in the final step, and
        # this verifier drops the last of each: two unanswered out of four.
        result = evaluation.results[0]
        assert result.n_claims_unanswered == 2
        assert result.n_claims == 4, "a dropped claim used to shrink the denominator too"

    def test_the_answer_is_not_certified_on_a_partial_check(self, content_root: Path) -> None:
        """The consequence stated as an outcome rather than as a count: two
        verified claims and one never decided must not be VERIFIED."""
        evaluation = run(
            content_root,
            [item()],
            agent=FakeAgent(n_claims=3),
            verifier=self.SilentOnLastClaim(),
        )
        result = evaluation.results[0]
        assert result.answer_outcome is VerificationOutcome.ERROR
        cas = next(r for r in evaluation.records if r.instrument is Instrument.CAS)
        assert cas.correct is not True

    def test_a_verifier_honouring_its_contract_is_unaffected(self, content_root: Path) -> None:
        """The other half: a guard that reported a fault on every run would be
        worse than the gap it closes."""
        evaluation = run(content_root, [item()], agent=FakeAgent(n_claims=3))
        assert evaluation.results[0].n_claims_unanswered == 0
        assert evaluation.results[0].answer_outcome is VerificationOutcome.VERIFIED


class TestTheRunSurvivesBeingInterrupted:
    """A full GAL run is ~23 hours over ~3,400 network calls (D64).

    Without a checkpoint an interruption at item 300 discarded 300 items of
    work, and the endpoint's own error log shows it drops requests under load.
    """

    def test_an_item_already_scored_is_not_asked_again(
        self, tmp_path: Path, content_root: Path
    ) -> None:
        agent = FakeAgent()
        checkpoint = tmp_path / "ck.jsonl"
        first = evaluate_gal(
            [item("gal-1")],
            agent,
            FakeVerifier([VerificationOutcome.VERIFIED]),
            FakeJudge(True),
            content_root=content_root,
            checkpoint=checkpoint,
        )
        assert len(agent.seen) == 1

        # Same work, fresh generator: nothing should be asked of it.
        again = FakeAgent()
        second = evaluate_gal(
            [item("gal-1")],
            again,
            FakeVerifier([VerificationOutcome.VERIFIED]),
            FakeJudge(True),
            content_root=content_root,
            checkpoint=checkpoint,
        )
        assert again.seen == []
        assert second.results[0].item_id == first.results[0].item_id
        assert [r.correct for r in second.records] == [r.correct for r in first.records]

    def test_only_the_missing_items_are_scored_after_a_crash(
        self, tmp_path: Path, content_root: Path
    ) -> None:
        """The shape a real interruption leaves: some items done, the rest not."""
        checkpoint = tmp_path / "ck.jsonl"
        evaluate_gal(
            [item("gal-1")],
            FakeAgent(),
            FakeVerifier([VerificationOutcome.VERIFIED]),
            FakeJudge(True),
            content_root=content_root,
            checkpoint=checkpoint,
        )
        agent = FakeAgent()
        evaluation = evaluate_gal(
            [item("gal-1"), item("gal-2")],
            agent,
            FakeVerifier([VerificationOutcome.VERIFIED]),
            FakeJudge(True),
            content_root=content_root,
            checkpoint=checkpoint,
        )
        assert len(agent.seen) == 1  # only gal-2
        assert [r.item_id for r in evaluation.results] == ["gal-1", "gal-2"]

    def test_a_truncated_last_line_is_dropped_rather_than_fatal(
        self, tmp_path: Path, content_root: Path
    ) -> None:
        """A checkpoint is a recovery aid: refusing to start because the crash
        it exists for truncated its own last line would defeat the point."""
        checkpoint = tmp_path / "ck.jsonl"
        checkpoint.write_text('{"result": {"item_id": "gal-1", "trunca', encoding="utf-8")
        agent = FakeAgent()
        evaluation = evaluate_gal(
            [item("gal-1")],
            agent,
            FakeVerifier([VerificationOutcome.VERIFIED]),
            FakeJudge(True),
            content_root=content_root,
            checkpoint=checkpoint,
        )
        assert len(agent.seen) == 1
        assert evaluation.results[0].item_id == "gal-1"

    def test_an_item_the_endpoint_never_answered_is_asked_again(
        self, tmp_path: Path, content_root: Path
    ) -> None:
        """The first full GAL run lost `gal-p009-b` to a 120 s timeout.

        The bookkeeping was already right --- unscored, outside every rate (D2)
        --- but the item was *unrecoverable*: the checkpoint said done, so no
        resume would ask again and re-asking meant discarding 312 items. Network
        noise does not get to shrink the denominator permanently.
        """
        checkpoint = tmp_path / "ck.jsonl"
        evaluate_gal(
            [item("gal-1")],
            FakeAgent(fail=True),
            FakeVerifier([VerificationOutcome.VERIFIED]),
            FakeJudge(True),
            content_root=content_root,
            checkpoint=checkpoint,
        )

        agent = FakeAgent()
        evaluation = evaluate_gal(
            [item("gal-1")],
            agent,
            FakeVerifier([VerificationOutcome.VERIFIED]),
            FakeJudge(True),
            content_root=content_root,
            checkpoint=checkpoint,
        )
        assert len(agent.seen) == 1
        # And the retry's verdict is what the run carries, not the failure.
        assert evaluation.results[0].error is None
        assert evaluation.results[0].cas_verified == 2  # both steps, freshly asked

    def test_a_decided_item_is_never_displaced_by_a_later_failure(
        self, tmp_path: Path, content_root: Path
    ) -> None:
        """The other direction, held open on purpose: whichever order the two
        lines arrive in, the decided one wins. Otherwise a stray error line
        would throw away work that was actually done."""
        checkpoint = tmp_path / "ck.jsonl"
        evaluate_gal(
            [item("gal-1")],
            FakeAgent(),
            FakeVerifier([VerificationOutcome.VERIFIED]),
            FakeJudge(True),
            content_root=content_root,
            checkpoint=checkpoint,
        )
        with checkpoint.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "result": {
                            "item_id": "gal-1",
                            "stratum": "fully_verifiable",
                            "topic": "t",
                            "error": "BackendError: timed out",
                        },
                        "records": [],
                        "claims": [],
                    }
                )
                + "\n"
            )

        agent = FakeAgent()
        evaluation = evaluate_gal(
            [item("gal-1")],
            agent,
            FakeVerifier([VerificationOutcome.VERIFIED]),
            FakeJudge(True),
            content_root=content_root,
            checkpoint=checkpoint,
        )
        assert agent.seen == []
        assert evaluation.results[0].error is None

    def test_without_a_checkpoint_nothing_is_written_or_reused(
        self, tmp_path: Path, content_root: Path
    ) -> None:
        agent = FakeAgent()
        evaluate_gal(
            [item("gal-1")],
            agent,
            FakeVerifier([VerificationOutcome.VERIFIED]),
            FakeJudge(True),
            content_root=content_root,
        )
        assert not list(tmp_path.glob("*.jsonl"))


class TestARefutationCanBeLookedAt:
    """D65: `cas_refuted: 2` is a measurement; these rows are the evidence.

    RQ3's question is the disagreement between the judge and the CAS, so a run
    that counts refutations without keeping the claims cannot support the audit
    D24 mandates, cannot show an example, and cannot tell a real catch from a
    bug in the verifier.
    """

    def test_every_claim_gets_a_row_with_what_it_said(self, content_root: Path) -> None:
        evaluation = run(content_root, [item("gal-1")])
        assert evaluation.claim_rows
        row = evaluation.claim_rows[0]
        assert row.item_id == "gal-1"
        assert row.claim_id and row.kind == ClaimKind.EQUALITY.value
        assert row.expression == "1 = 1"
        assert row.outcome is VerificationOutcome.VERIFIED

    def test_the_refuted_claim_is_identifiable_and_carries_the_reason(
        self, content_root: Path
    ) -> None:
        """The row that matters: which claim, and what the verifier said."""
        evaluation = run(
            content_root,
            [item("gal-1")],
            verifier=FakeVerifier([VerificationOutcome.REFUTED]),
        )
        refuted = [r for r in evaluation.claim_rows if r.outcome is VerificationOutcome.REFUTED]
        assert refuted
        assert all(r.expression for r in refuted)

    def test_the_row_carries_the_step_the_claim_came_from(self, content_root: Path) -> None:
        """Without it a refutation cannot be classified, and classifying is the
        whole point of keeping it.

        The 2026-09-06 audit of this run's 47 refutations had to infer three of
        them from the problem text, because the claim alone does not say whether
        the model reasoned wrongly or formalised a right step wrongly --- and
        those are opposite findings. On U-MATH the same gap was worse: all eight
        `judge_false_positive` rows dissolved under audit, and the claim alone
        showed none of it.
        """
        evaluation = run(
            content_root,
            [item("gal-1")],
            verifier=FakeVerifier([VerificationOutcome.REFUTED]),
        )
        refuted = [r for r in evaluation.claim_rows if r.outcome is VerificationOutcome.REFUTED]
        assert refuted
        assert all(r.statement for r in refuted)
        assert all(r.statement.startswith("synthetic step") for r in refuted)

    def test_a_step_that_formalised_nothing_still_leaves_its_text(self, content_root: Path) -> None:
        """D73. The gap the 2026-09-06 audit hit, and it falls exactly where the
        judge is the only instrument there is.

        Fifteen of the first run's 312 items wrote a whole solution --- up to 13
        steps --- and formalised no claim at all. Three of the nine solutions the
        judge called unsound are among them, on the stratum where §2.7.3 says LLM
        validation and human coding are all there is. With claim rows alone their
        text is absent from the record, so D24's audit of the judge cannot be
        performed on them.
        """
        agent = FakeAgent(n_claims=0)
        evaluation = run(content_root, [item("gal-1")], agent=agent)
        assert evaluation.claim_rows == ()
        assert evaluation.step_rows
        assert all(r.statement for r in evaluation.step_rows)
        assert all(r.n_claims == 0 for r in evaluation.step_rows)

    def test_the_judges_per_step_verdict_is_kept(self, content_root: Path) -> None:
        """`ValidationReport.step_judgements` was computed and discarded: only
        `overall_is_sound` reached a row. "Step 8 does not follow from the
        preceding reasoning" lived in the rationale and nowhere in the data."""
        evaluation = run(content_root, [item("gal-1")], judge=FakeJudge(False))
        assert evaluation.step_rows
        assert all(r.judge_is_sound is False for r in evaluation.step_rows)

    def test_the_step_rows_are_written_and_survive_a_resume(
        self, tmp_path: Path, content_root: Path
    ) -> None:
        """They travel in the checkpoint too, or a resumed run loses the
        evidence for every item it did not re-score."""
        checkpoint = tmp_path / "ck.jsonl"
        first = evaluate_gal(
            [item("gal-1")],
            FakeAgent(),
            FakeVerifier([VerificationOutcome.VERIFIED]),
            FakeJudge(True),
            content_root=content_root,
            checkpoint=checkpoint,
        )
        second = evaluate_gal(
            [item("gal-1")],
            FakeAgent(),
            FakeVerifier([VerificationOutcome.VERIFIED]),
            FakeJudge(True),
            content_root=content_root,
            checkpoint=checkpoint,
        )
        assert second.step_rows == first.step_rows
        assert second.step_rows

    def test_the_statement_is_a_column_of_the_csv(self) -> None:
        """It has to survive the write, not merely exist on the model: the audit
        reads `claims_gal.csv`, not the objects."""
        assert "statement" in GAL_CLAIM_COLUMNS
        assert "statement" in GAL_STEP_COLUMNS
        assert "judge_is_sound" in GAL_STEP_COLUMNS

    def test_the_final_step_is_marked_so_an_answer_can_be_told_from_a_lemma(
        self, content_root: Path
    ) -> None:
        evaluation = run(content_root, [item("gal-1")])
        assert any(r.is_final for r in evaluation.claim_rows)
        assert any(not r.is_final for r in evaluation.claim_rows)

    def test_an_abstention_records_which_reason(self, content_root: Path) -> None:
        """The abstention rate is decomposable at reporting time only if the
        reason survives the run."""
        evaluation = run(
            content_root,
            [item("gal-1")],
            verifier=FakeVerifier([VerificationOutcome.ABSTAINED]),
        )
        rows = [r for r in evaluation.claim_rows if r.outcome is VerificationOutcome.ABSTAINED]
        assert rows and all(r.abstention_reason for r in rows)

    def test_the_claims_survive_a_resume(self, tmp_path: Path, content_root: Path) -> None:
        """Otherwise a resumed run would lose the evidence for exactly the items
        an interruption had already paid for."""
        checkpoint = tmp_path / "ck.jsonl"
        first = evaluate_gal(
            [item("gal-1")],
            FakeAgent(),
            FakeVerifier([VerificationOutcome.REFUTED]),
            FakeJudge(True),
            content_root=content_root,
            checkpoint=checkpoint,
        )
        second = evaluate_gal(
            [item("gal-1")],
            FakeAgent(),
            FakeVerifier([VerificationOutcome.REFUTED]),
            FakeJudge(True),
            content_root=content_root,
            checkpoint=checkpoint,
        )
        assert [r.claim_id for r in second.claim_rows] == [r.claim_id for r in first.claim_rows]
        assert [r.expression for r in second.claim_rows] == [r.expression for r in first.claim_rows]


class TestAFailedItemIsNotFree:
    """What a failed generation spent reaches the row (see
    `GenerationError`): an arm that fails more must not look cheaper."""

    class _SpentFailure(RuntimeError):
        prompt_tokens = 207_000
        completion_tokens = 900
        latency_ms = 31_000.0

    def test_the_spend_of_a_failed_generation_is_recorded(self, content_root: Path) -> None:
        class _Agent:
            def solve(self, problem, *, item_id=None, n_sub_answers=None):  # type: ignore[no-untyped-def]
                raise TestAFailedItemIsNotFree._SpentFailure("22 steps exceeds the cap of 20")

        evaluation = run(content_root, [item()], agent=_Agent())
        row = evaluation.results[0]
        assert row.error is not None and "exceeds the cap" in row.error
        assert (row.generator_prompt_tokens, row.generator_completion_tokens) == (207_000, 900)
        assert row.latency_ms == 31_000.0
        assert all(r.correct is None for r in evaluation.records)

    def test_a_failure_that_carries_nothing_stays_unknown(self, content_root: Path) -> None:
        evaluation = run(content_root, [item()], agent=FakeAgent(fail=True))
        assert evaluation.results[0].generator_prompt_tokens is None


class TestJudgingAgain:
    """D136. `apply_judgement` must give exactly what scoring the same solution
    with that judgement would have given, and leave the CAS where it was."""

    @staticmethod
    def _score(judge: Any):  # type: ignore[no-untyped-def]
        from linalg_rag.evaluation.gal_harness import score_solution, verify_solution

        solution = FakeAgent().solve("p", item_id="gal-1")
        verified = verify_solution(
            solution, FakeVerifier([VerificationOutcome.VERIFIED, VerificationOutcome.REFUTED])
        )
        return score_solution(item(), solution, verified, judge, problem="p")

    @pytest.mark.parametrize("first, then", [(None, True), (True, False), (None, None)])
    def test_it_equals_scoring_with_that_judgement(self, first, then) -> None:  # type: ignore[no-untyped-def]
        from linalg_rag.evaluation.gal_harness import apply_judgement

        again = self._score(FakeJudge(then))
        report = FakeJudge(then).validate(item(), FakeAgent().solve("p", item_id="gal-1"))
        patched = apply_judgement(self._score(FakeJudge(first)), report)
        assert patched[0] == again[0]
        assert patched[1] == again[1]
        assert patched[2] == again[2]
        assert patched[3] == again[3]

    def test_the_cas_is_not_touched(self) -> None:
        from linalg_rag.evaluation.gal_harness import apply_judgement

        before = self._score(FakeJudge(None))
        report = FakeJudge(True).validate(item(), FakeAgent().solve("p", item_id="gal-1"))
        after = apply_judgement(before, report)
        cas = [r for r in after[1] if r.instrument is Instrument.CAS]
        assert cas == [r for r in before[1] if r.instrument is Instrument.CAS]
        assert after[2] == before[2]
        assert (after[0].cas_verified, after[0].cas_refuted) == (
            before[0].cas_verified,
            before[0].cas_refuted,
        )
