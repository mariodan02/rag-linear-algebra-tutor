"""RQ3 end to end on scripted stubs: does the plumbing hold?

What this answers is narrow and worth answering anyway: config validation,
seeding, the run manifest, component construction, the verifier, the judge, the
harness and the results writer have never been exercised together, and the
cheapest time to find out they do not fit is before a real backend arrives.

**No number produced here means anything**, and the run says so in four places
rather than relying on this docstring: the kind is `scripted_stub`, every
provenance record carries `model_id="scripted-stub-not-a-model"`, the results go
under a separate root, and the manifest is stamped `citable: false`. The tests
below assert each of those, because a defence nobody checks is a comment.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from linalg_rag.config import ComponentConfig, ExperimentConfig
from linalg_rag.evaluation.benchmarks import run_rq3
from linalg_rag.experiments.run import RunContext
from linalg_rag.manifest import GitState, ResultsWriter, build_run_manifest
from linalg_rag.models.registry import build_component, registry_for
from linalg_rag.models.scripted_stub import NOT_A_MODEL, StubNotAllowedError
from linalg_rag.seeding import set_global_seeds

STUB = {"allow_scripted_stub": True}
BUDGETS = {"tolerance": None, "seconds": 10.0, "max_entries": 500}


def umath_csv(directory: Path) -> Path:
    path = directory / "umath.csv"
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
                "uuid": "smoke-1",
                "subject": "algebra",
                "has_image": "False",
                "image": "",
                "problem_statement": "Synthetic smoke problem.",
                "golden_answer": "$1$",
            }
        )
    return path


class TestTheOptInIsRequired:
    """The defence that stops a stub being selected by accident."""

    def test_the_agent_refuses_without_the_flag(self) -> None:
        with pytest.raises(StubNotAllowedError, match="allow_scripted_stub"):
            build_component("agent", ComponentConfig(kind="scripted_stub", params={}))

    def test_the_validator_refuses_without_the_flag(self) -> None:
        with pytest.raises(StubNotAllowedError, match="produces no evidence"):
            build_component("validator", ComponentConfig(kind="scripted_stub", params={}))

    def test_with_the_flag_they_build(self) -> None:
        assert build_component("agent", ComponentConfig(kind="scripted_stub", params=STUB))
        assert build_component("validator", ComponentConfig(kind="scripted_stub", params=STUB))

    def test_the_refusal_names_the_flag_rather_than_just_refusing(self) -> None:
        """A refusal nobody can act on gets worked around."""
        with pytest.raises(StubNotAllowedError) as caught:
            registry_for("agent").build(ComponentConfig(kind="scripted_stub", params={}))
        assert "allow_scripted_stub: true" in str(caught.value)


class TestEveryOutputSaysItIsNotAModel:
    def test_the_generator_stamps_its_provenance(self) -> None:
        agent = build_component("agent", ComponentConfig(kind="scripted_stub", params=STUB))
        solution = agent.solve("anything", item_id="x")  # type: ignore[union-attr]
        assert solution.provenance.model_id == NOT_A_MODEL

    def test_the_validator_stamps_its_provenance(self) -> None:
        from linalg_rag.types import ContentRef, EvaluationItem, VerifiabilityStratum

        agent = build_component("agent", ComponentConfig(kind="scripted_stub", params=STUB))
        judge = build_component("validator", ComponentConfig(kind="scripted_stub", params=STUB))
        item = EvaluationItem(
            item_id="x",
            topic="smoke",
            stratum=VerifiabilityStratum.FULLY,
            problem_ref=ContentRef(relative_path="smoke/x.tex"),
        )
        report = judge.validate(item, agent.solve("anything", item_id="x"))  # type: ignore[union-attr]
        assert report.provenance.model_id == NOT_A_MODEL


class TestTheRunHoldsTogether:
    def context(self, tmp_path: Path) -> RunContext:
        config = ExperimentConfig(
            experiment_id="rq3_smoke",
            research_question="rq3",
            seed=0,
            allow_dirty_worktree=True,
            # A separate root, so a stub run never lands beside a measurement.
            paths={"output_root": str(tmp_path / "_smoke")},  # type: ignore[arg-type]
            evaluation={"eval_sets": ["smoke"]},  # type: ignore[arg-type]
            extras={"umath_csv": str(umath_csv(tmp_path))},
            llm_backend={"kind": "scripted_stub", "params": STUB},  # type: ignore[arg-type]
            agent={"kind": "scripted_stub", "params": STUB},  # type: ignore[arg-type]
            validator={"kind": "scripted_stub", "params": STUB},  # type: ignore[arg-type]
            verifier={"kind": "sympy", "params": BUDGETS},  # type: ignore[arg-type]
        )
        seeds = set_global_seeds(config.seed)
        manifest = build_run_manifest(
            config,
            seeds,
            git_state=GitState(commit="0" * 40, dirty=False),
            notes=json.dumps(
                {
                    "citable": False,
                    "reason": (
                        "scripted stubs stand in for the generator and the judge; no "
                        "number in this run is evidence of anything"
                    ),
                }
            ),
        )
        writer = ResultsWriter(tmp_path / "_smoke" / "rq3_smoke" / manifest.run_id, manifest)
        components = {
            stage: build_component(stage, getattr(config, stage))
            for stage in ("agent", "validator", "verifier")
        }
        return RunContext(
            config=config, manifest=manifest, seeds=seeds, writer=writer, components=components
        )

    def test_the_whole_procedure_runs(self, tmp_path: Path) -> None:
        """Config, seeding, manifest, verifier, judge, harness and writer, once,
        together. Never exercised as a whole before."""
        context = self.context(tmp_path)
        with context.writer:
            run_rq3(context)
        assert (context.run_dir / "summary_umath.json").is_file()
        assert (context.run_dir / "results_umath.csv").is_file()

    def test_the_manifest_says_the_run_is_not_citable(self, tmp_path: Path) -> None:
        """The stamp that survives the results file being opened by someone who
        was not here when it was made."""
        context = self.context(tmp_path)
        with context.writer:
            run_rq3(context)
        from linalg_rag.manifest import MANIFEST_FILENAME

        recorded = json.loads((context.run_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
        assert json.loads(recorded["notes"])["citable"] is False

    def test_every_result_row_names_the_stub(self, tmp_path: Path) -> None:
        """Per-row, not just per-run: a row copied out of the CSV carries the
        warning with it."""
        context = self.context(tmp_path)
        with context.writer:
            run_rq3(context)
        with (context.run_dir / "results_umath.csv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert rows
        assert all(row["generator_model"] == NOT_A_MODEL for row in rows)

    def test_the_verifier_actually_read_the_claims(self, tmp_path: Path) -> None:
        """Otherwise the smoke run proves only that the harness survives claims
        nobody could read --- the stub emits real CLAIM_JSON so the reading path
        is exercised, and a rank claim it can decide is the point."""
        context = self.context(tmp_path)
        with context.writer:
            run_rq3(context)
        with (context.run_dir / "results_umath.csv").open(encoding="utf-8") as handle:
            row = next(csv.DictReader(handle))
        assert int(row["cas_verified"]) > 0, "the CAS decided nothing; the claims were unreadable"

    def test_the_smoke_run_produces_no_correctness_report(self, tmp_path: Path) -> None:
        """D35, at the place it matters most. The smoke run is where a plausible
        stratified table would be most tempting and least meaningful: no model
        produced these solutions and nobody curated a stratum for these items.
        What it writes instead is the refusal, with its reason."""
        context = self.context(tmp_path)
        with context.writer:
            run_rq3(context)
        payload = json.loads(
            (context.run_dir / "correctness_umath.json").read_text(encoding="utf-8")
        )
        assert payload["report"] is None
        assert "curated stratification" in payload["reason"]
        assert not (context.run_dir / "correctness_umath.csv").exists()
