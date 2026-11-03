"""The probe artefact and its gates.

The cases select a judge model; these tests keep the file from quietly ceasing
to describe what it claims. No model is called here --- `run_probe` is exercised
against a scripted judge, so the suite stays offline.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

from judge_probe import (  # noqa: E402
    DEFAULT_PROBES,
    Probe,
    ProbeError,
    load_probes,
    run_probe,
    summarise,
)

from linalg_rag.models.llm_judge import DEFAULT_RUBRIC_PATH, load_rubric  # noqa: E402
from linalg_rag.protocols import StepJudgement, ValidationReport  # noqa: E402
from linalg_rag.types import ComponentProvenance  # noqa: E402

PROVENANCE = ComponentProvenance(
    component="validator", implementation="tests", config_hash="0" * 64
)


def _probe(**overrides: Any) -> Probe:
    base: dict[str, Any] = {
        "id": "x",
        "topic": "t",
        "problem": "p",
        "steps": ("a", "b", "c"),
        "fault_step": 1,
        "fault_kind": "no_unjustified_leap",
        "cas_fault_step": None,
        "why": "perche'",
    }
    return Probe(**{**base, **overrides})


class TestTheShippedFile:
    def test_it_loads(self) -> None:
        assert len(load_probes()) >= 8

    def test_it_carries_controls_of_both_kinds(self) -> None:
        """Without them the set measures sensitivity and nothing else.

        A judge that calls every step unsound scores perfectly on the faulted
        cases; only the sound ones and the CAS-territory ones catch that.
        """
        probes = load_probes()
        assert any(p.fault_step is None and p.cas_fault_step is None for p in probes)
        assert any(p.cas_fault_step is not None for p in probes)
        assert any(p.fault_step is not None for p in probes)

    def test_every_fault_kind_is_a_rubric_criterion(self) -> None:
        known = {c.id for c in load_rubric(REPO / DEFAULT_RUBRIC_PATH, allow_draft=True).criteria}
        for probe in load_probes():
            if probe.fault_kind is not None:
                assert probe.fault_kind in known

    def test_the_file_says_it_is_not_an_evaluation_set(self) -> None:
        """A reader meeting this file cold must not mistake it for RQ3 material.

        It is synthetic and hand-written; a number from it describes the judge,
        not the system.
        """
        text = (REPO / DEFAULT_PROBES).read_text(encoding="utf-8")
        assert "NOT an evaluation set" in text

    def test_no_corpus_text_travels_here(self) -> None:
        """This file is versioned, so anything copied from the books would be too."""
        raw = yaml.safe_load((REPO / DEFAULT_PROBES).read_text(encoding="utf-8"))
        assert raw["provenance"] == "hand_written"


class TestTheGates:
    @pytest.mark.parametrize(
        ("overrides", "match"),
        [
            ({"fault_step": 7}, "outside 0..2"),
            ({"cas_fault_step": 9}, "outside 0..2"),
            ({"fault_kind": None}, "together or not at all"),
            ({"fault_step": None}, "together or not at all"),
            ({"fault_kind": "invented_criterion"}, "names no criterion"),
            ({"cas_fault_step": 0}, "both a judge fault and a CAS fault"),
            ({"why": ""}, "not a control"),
        ],
        ids=[
            "fault-out-of-range",
            "cas-fault-out-of-range",
            "kind-without-step",
            "step-without-kind",
            "kind-not-in-rubric",
            "two-faults-one-case",
            "no-justification",
        ],
    )
    def test_a_case_that_stopped_meaning_what_it_says_is_refused(
        self, tmp_path: Path, overrides: dict[str, Any], match: str
    ) -> None:
        probe = _probe(**overrides)
        path = tmp_path / "probes.yaml"
        path.write_text(
            yaml.safe_dump(
                {
                    "version": 1,
                    "provenance": "hand_written",
                    "language": "it",
                    "cases": [
                        {
                            "id": probe.id,
                            "topic": probe.topic,
                            "problem": probe.problem,
                            "steps": list(probe.steps),
                            "fault_step": probe.fault_step,
                            "fault_kind": probe.fault_kind,
                            "cas_fault_step": probe.cas_fault_step,
                            "why": probe.why,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ProbeError, match=match):
            load_probes(path)

    def test_a_duplicate_id_is_refused(self, tmp_path: Path) -> None:
        case = {
            "id": "same",
            "topic": "t",
            "problem": "p",
            "steps": ["a"],
            "fault_step": None,
            "fault_kind": None,
            "cas_fault_step": None,
            "why": "w",
        }
        path = tmp_path / "probes.yaml"
        path.write_text(yaml.safe_dump({"cases": [case, dict(case)]}), encoding="utf-8")
        with pytest.raises(ProbeError, match="duplicate"):
            load_probes(path)


class _ScriptedJudge:
    """Flags exactly the steps it was told to. Implements ``Validator``."""

    def __init__(self, flag: tuple[int, ...] | None) -> None:
        self.flag = flag  # None = abstain on everything

    def validate(self, item, solution, *, problem=None, evidence=None):  # type: ignore[no-untyped-def]
        return ValidationReport(
            item_id=item.item_id,
            solution_id=solution.solution_id,
            step_judgements=tuple(
                StepJudgement(
                    step_index=s.step_index,
                    is_sound=None if self.flag is None else s.step_index not in self.flag,
                )
                for s in solution.steps
            ),
            overall_is_sound=None if self.flag is None else not self.flag,
            provenance=PROVENANCE,
        )


class TestScoring:
    def test_a_fault_flagged_at_its_own_step_is_localised(self) -> None:
        outcome = run_probe(_ScriptedJudge((1,)), _probe())
        assert outcome.localised and outcome.detected
        assert outcome.verdict == "localizzato"

    def test_a_fault_flagged_elsewhere_counts_as_detected_but_not_localised(self) -> None:
        """The distinction RQ3 turns on: a fault filed under a later index reads
        as a disagreement that never happened."""
        outcome = run_probe(_ScriptedJudge((2,)), _probe())
        assert outcome.detected and not outcome.localised
        assert outcome.verdict == "rilevato altrove"

    def test_flagging_a_correct_solution_is_a_false_alarm(self) -> None:
        outcome = run_probe(_ScriptedJudge((0,)), _probe(fault_step=None, fault_kind=None))
        assert outcome.verdict == "falso allarme"

    def test_staying_quiet_on_a_cas_fault_is_correct(self) -> None:
        """The rubric assigns arithmetic to the CAS, so silence obeys it."""
        probe = _probe(fault_step=None, fault_kind=None, cas_fault_step=1)
        assert run_probe(_ScriptedJudge(()), probe).verdict == "corretto (tace)"

    def test_flagging_a_cas_fault_is_an_intrusion(self) -> None:
        probe = _probe(fault_step=None, fault_kind=None, cas_fault_step=1)
        assert run_probe(_ScriptedJudge((1,)), probe).verdict == "invade il CAS"

    def test_an_abstention_is_neither_right_nor_wrong(self) -> None:
        outcome = run_probe(_ScriptedJudge(None), _probe())
        assert outcome.abstained and not outcome.detected
        assert outcome.verdict == "astenuto"

    def test_a_judge_that_flags_everything_scores_perfectly_until_the_controls(
        self,
    ) -> None:
        """The reason the controls are in the file at all."""
        everything = _ScriptedJudge((0, 1, 2))
        faulted = run_probe(everything, _probe())
        sound = run_probe(everything, _probe(fault_step=None, fault_kind=None))
        summary = summarise([faulted, sound])
        assert summary["localised"] == summary["faulted"] == 1
        assert summary["false_alarms"] == summary["sound"] == 1

    def test_abstentions_are_excluded_from_every_denominator(self) -> None:
        """Undecided is never folded into wrong (D2)."""
        summary = summarise([run_probe(_ScriptedJudge(None), _probe())])
        assert summary["abstained"] == 1
        assert summary["faulted"] == 0

    def test_a_case_that_never_answered_is_counted_apart_from_the_rates(self) -> None:
        """The defect this caught, on a real run.

        `openai/gpt-oss-120b` errored on four of eleven probe cases and the
        summary printed "3/3 localised": the denominator had shrunk to the
        survivors, so failing most of the set read as a perfect score. The rate
        must still exclude those cases --- nobody was asked, and D2's rule about
        abstention applies twice over here --- but the probe file's declared
        total has to travel beside it, or the shrinkage is invisible.
        """
        answered = run_probe(_ScriptedJudge((1,)), _probe(id="answered"))
        never = _probe(id="never-answered")
        summary = summarise([answered], probes=[answered.probe, never])

        assert summary["unreachable"] == 1
        assert summary["n_probes"] == 2
        # The rate is over what was decided ...
        assert summary["localised"] == summary["faulted"] == 1
        # ... and what the file declared is kept, so the two can be compared.
        assert summary["faulted_declared"] == 2

    def test_with_nothing_missing_the_declared_total_equals_the_denominator(self) -> None:
        """No note is printed in the ordinary case, and this is what says so."""
        outcome = run_probe(_ScriptedJudge((1,)), _probe())
        summary = summarise([outcome], probes=[outcome.probe])
        assert summary["faulted"] == summary["faulted_declared"] == 1
        assert summary["unreachable"] == 0


class TestTheLoaderReportsWhatIsWrong:
    """A curated artefact must fail with the field named, not with a KeyError."""

    def _write(self, tmp_path: Path, payload: dict[str, Any]) -> Path:
        path = tmp_path / "probes.yaml"
        path.write_text(yaml.safe_dump(payload), encoding="utf-8")
        return path

    def test_a_missing_field_names_the_case_and_the_field(self, tmp_path: Path) -> None:
        path = self._write(
            tmp_path,
            {
                "provenance": "hand_written",
                "cases": [{"id": "orphan", "topic": "t", "steps": ["a"], "why": "w"}],
            },
        )
        with pytest.raises(ProbeError, match="orphan: missing field 'problem'"):
            load_probes(path)

    def test_a_case_with_no_id_names_its_position(self, tmp_path: Path) -> None:
        path = self._write(tmp_path, {"provenance": "hand_written", "cases": [{"topic": "t"}]})
        with pytest.raises(ProbeError, match="position 0 has no id"):
            load_probes(path)

    def test_provenance_must_declare_the_cases_were_written_here(self, tmp_path: Path) -> None:
        """This file is versioned in a repository where the corpus is not.

        Anything not hand-written has to say where it came from before it can
        live here at all.
        """
        path = self._write(
            tmp_path,
            {
                "provenance": "corpus_derived",
                "cases": [
                    {
                        "id": "x",
                        "topic": "t",
                        "problem": "p",
                        "steps": ["a"],
                        "fault_step": None,
                        "fault_kind": None,
                        "why": "w",
                    }
                ],
            },
        )
        with pytest.raises(ProbeError, match="provenance"):
            load_probes(path)


class TestTheCsv:
    def test_it_refuses_a_versioned_destination(self, tmp_path: Path) -> None:
        """Same rule as every other write in this repository."""
        from judge_probe import _write_csv

        from linalg_rag.safety import CorpusLeakError

        with pytest.raises(CorpusLeakError):
            _write_csv(REPO / "src" / "probe_results.csv", [])

    def _rows(self, tmp_path: Path, attempts: Any) -> list[dict[str, str]]:
        import csv as csv_module

        from judge_probe import _write_csv

        path = tmp_path / "out" / "probe.csv"
        _write_csv(path, attempts)
        return list(csv_module.DictReader(path.open(encoding="utf-8")))

    def test_it_writes_one_row_per_case(self, tmp_path: Path) -> None:
        a, b = _probe(id="a"), _probe(id="b", fault_step=None, fault_kind=None)
        rows = self._rows(
            tmp_path,
            [
                (a, [run_probe(_ScriptedJudge((1,)), a)], ""),
                (b, [run_probe(_ScriptedJudge(()), b)], ""),
            ],
        )
        assert [r["case_id"] for r in rows] == ["a", "b"]
        assert rows[0]["verdict"] == "localizzato"
        assert rows[1]["flagged_steps"] == ""

    def test_the_stability_the_summary_prints_is_recoverable_from_the_file(
        self, tmp_path: Path
    ) -> None:
        """The file used to hold the first repetition and nothing about whether
        it held, so the "casi instabili" line could not be reproduced from it."""
        probe = _probe(id="wobbly")
        moved = [run_probe(_ScriptedJudge((1,)), probe), run_probe(_ScriptedJudge((2,)), probe)]
        held = [run_probe(_ScriptedJudge((1,)), probe), run_probe(_ScriptedJudge((1,)), probe)]
        rows = self._rows(tmp_path, [(probe, moved, ""), (_probe(id="steady"), held, "")])
        assert rows[0]["stable"] == "False"
        assert rows[0]["observed"] == "1 | 2"
        assert rows[1]["stable"] == "True"
        assert rows[0]["repeats"] == "2"

    def test_a_case_the_backend_never_answered_still_gets_a_row(self, tmp_path: Path) -> None:
        """A case the file omits is a case a reader cannot tell was attempted."""
        rows = self._rows(tmp_path, [(_probe(id="lost"), [], "BackendError: 503")])
        assert rows[0]["case_id"] == "lost"
        assert rows[0]["error"] == "BackendError: 503"
        assert rows[0]["verdict"] == ""

    def test_an_abstention_is_its_own_signature(self) -> None:
        """A judge that declined and a judge that found nothing wrong are
        different events; collapsing them would make an unstable case read as
        stable."""
        from judge_probe import signature_of

        probe = _probe()
        assert signature_of(run_probe(_ScriptedJudge(None), probe)) == "AST"
        assert signature_of(run_probe(_ScriptedJudge(()), probe)) == "-"
