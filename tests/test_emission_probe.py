"""The emission probe artefact and its gates. No model is called here."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

from emission_probe import (  # noqa: E402  # noqa: E402
    Outcome,
    Probe,
    ProbeError,
    askable_kinds,
    load_probes,
    report_case,
    summarise,
)

from linalg_rag.generation.prompted import (  # noqa: E402
    CANDIDATE_BLOCKS,
    FORMALISABLE_KINDS,
)
from linalg_rag.types import ClaimKind  # noqa: E402


def _case(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": "x",
        "statement": "Calcolo det(A) e ottengo 5.",
        "expected_kind": "determinant_value",
        "why": "perche'",
    }
    return {**base, **overrides}


def _write(tmp_path: Path, cases: list[dict[str, Any]], **top: Any) -> Path:
    path = tmp_path / "probes.yaml"
    payload = {"version": 1, "provenance": "hand_written", "language": "it", "cases": cases}
    path.write_text(yaml.safe_dump({**payload, **top}), encoding="utf-8")
    return path


class TestTheShippedFile:
    def test_it_loads(self) -> None:
        assert len(load_probes()) >= 8

    def test_it_carries_the_control(self) -> None:
        """The declined cases are what catch a model that formalises everything.

        Without them the set rewards inventing claims for prose that asserts no
        quantity, which is the behaviour phase B exists to prevent.
        """
        probes = load_probes()
        assert any(p.should_decline for p in probes)
        assert any(not p.should_decline for p in probes)

    def test_every_expected_kind_is_one_the_prompt_documents(self) -> None:
        for probe in load_probes():
            if probe.expected_kind is not None:
                assert probe.expected_kind in FORMALISABLE_KINDS

    def test_a_plain_run_asks_exactly_the_admitted_subset(self) -> None:
        """Adding candidate cases must not change what a plain run measures.

        The baseline is what the widening will be read against, so a case from a
        block nobody turned on is skipped rather than run --- and nothing a plain
        run reports may concern a kind a scored run could not emit.
        """
        probes = load_probes()
        assert all(p.requires_block is None for p in probes)
        assert all(
            kind in FORMALISABLE_KINDS
            for p in probes
            for kind in [p.expected_kind, *(p.expected_by_sub or {}).values()]
            if kind is not None
        )

    def test_the_blocks_and_the_cases_agree_in_both_directions(self) -> None:
        """A block with no cases measures nothing, and a case naming no block is
        refused at load.

        Both directions, because an empty `CANDIDATE_BLOCKS` reads identically
        whether every block was emptied by admission --- which is what has
        happened three times --- or somebody dropped one that still had
        unmeasured kinds in it.
        """
        every = load_probes(blocks=sorted(CANDIDATE_BLOCKS))
        assert {p.requires_block for p in every} - {None} == set(CANDIDATE_BLOCKS)

    def test_every_block_carries_cases_and_a_refusal_control(self) -> None:
        """A block measured only on cases it should formalise is not measured.

        A model that fills in every form scores perfectly on those rows while
        inventing claims for prose --- the same hole the admitted subset's
        declined cases exist to close, and a new block reopens it.
        """
        for block in CANDIDATE_BLOCKS:
            cases = [p for p in load_probes(blocks=[block]) if p.requires_block == block]
            assert cases, block
            assert any(p.should_decline for p in cases), block
            assert any(not p.should_decline for p in cases), block

    def test_a_block_covers_every_kind_it_declares(self) -> None:
        """A block exists to answer "may these kinds be admitted?" --- one for
        which no case was written comes back with no evidence at all."""
        for block, kinds in CANDIDATE_BLOCKS.items():
            asked = {
                kind
                for probe in load_probes(blocks=[block])
                for kind in [probe.expected_kind, *(probe.expected_by_sub or {}).values()]
                if kind is not None
            }
            assert kinds <= asked, sorted(k.value for k in kinds - asked)


class TestTheGates:
    def test_a_kind_outside_the_declared_subset_is_refused(self, tmp_path: Path) -> None:
        """A case can only expect what the prompt actually asked for.

        Expecting a kind nobody described to the model measures our own
        omission and reads as the model's failure.
        """
        outside = next(k for k in ClaimKind if k not in askable_kinds(sorted(CANDIDATE_BLOCKS)))
        path = _write(tmp_path, [_case(expected_kind=outside.value)])
        with pytest.raises(ProbeError, match="no block asked for"):
            load_probes(path)

    def test_a_candidate_kind_is_refused_until_its_block_is_asked(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The gate that keeps the two subsets apart.

        A candidate case is only legitimate under a prompt that documents the
        block; without it the model was never told the shape, so the miss would
        be ours and would be counted as the model's.

        **The block is planted**: every shipped one has been emptied by
        admission, and a gate with no live case still has to be held up against
        something or nobody notices it breaking.
        """
        import emission_probe

        kind = ClaimKind.NORM_VALUE
        monkeypatch.setattr(emission_probe, "CANDIDATE_BLOCKS", {"planted": frozenset({kind})})
        path = _write(tmp_path, [_case(expected_kind=kind.value, requires_block="planted")])
        assert load_probes(path, blocks=["planted"])[0].expected_kind is kind
        # Without the block the case is skipped, not refused --- and with no
        # other case the file has nothing left to run.
        with pytest.raises(ProbeError, match="no cases"):
            load_probes(path)

    def test_a_block_nobody_defined_is_refused(self, tmp_path: Path) -> None:
        path = _write(tmp_path, [_case(requires_block="algebra_lineare_tutta")])
        with pytest.raises(ProbeError, match="names no candidate block"):
            load_probes(path)
        with pytest.raises(ProbeError, match="no candidate block named"):
            load_probes(_write(tmp_path, [_case()]), blocks=["inesistente"])

    @pytest.mark.parametrize(
        ("overrides", "match"),
        [
            ({"expected_kind": "non_esiste"}, "is not a ClaimKind"),
            ({"statement": ""}, "statement is missing"),
            ({"why": "   "}, "why is missing"),
        ],
        ids=["unknown-kind", "no-statement", "no-justification"],
    )
    def test_a_case_that_stopped_meaning_what_it_says_is_refused(
        self, tmp_path: Path, overrides: dict[str, Any], match: str
    ) -> None:
        with pytest.raises(ProbeError, match=match):
            load_probes(_write(tmp_path, [_case(**overrides)]))

    def test_a_duplicate_id_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ProbeError, match="duplicate"):
            load_probes(_write(tmp_path, [_case(), _case()]))

    def test_provenance_must_declare_the_steps_were_written_here(self, tmp_path: Path) -> None:
        path = _write(tmp_path, [_case()], provenance="corpus_derived")
        with pytest.raises(ProbeError, match="provenance"):
            load_probes(path)


class TestScoring:
    """The three rates are kept apart because they fail for different reasons."""

    def _probe(self, kind: str | None = "rank") -> Probe:
        return Probe(
            id="p",
            statement="s",
            expected_kind=ClaimKind(kind) if kind else None,
            why="w",
        )

    def _outcome(self, probe: Probe, **overrides: Any) -> Outcome:
        base: dict[str, Any] = {
            "probe": probe,
            "declined": False,
            "kind": ClaimKind.RANK,
            "well_formed": True,
            "cas_readable": True,
            "detail": "",
        }
        return Outcome(**{**base, **overrides})

    def test_a_valid_envelope_of_the_wrong_kind_is_not_a_success(self) -> None:
        """It would certify the wrong thing; a combined rate would hide it."""
        outcome = self._outcome(self._probe("rank"), kind=ClaimKind.NULLITY)
        summary = summarise([outcome])
        assert summary["well_formed"] == 1
        assert summary["right_kind"] == 0
        assert "kind sbagliato" in outcome.verdict

    def test_schema_acceptance_and_cas_acceptance_are_counted_apart(self) -> None:
        """The gap between them is where the leaf parser and its guards live."""
        outcome = self._outcome(self._probe("rank"), cas_readable=False)
        summary = summarise([outcome])
        assert summary["well_formed"] == 1 and summary["cas_readable"] == 0
        assert "CAS non lo legge" in outcome.verdict

    def test_inventing_a_claim_for_prose_is_the_control(self) -> None:
        outcome = self._outcome(self._probe(None))
        summary = summarise([outcome])
        assert summary["invented"] == 1
        assert outcome.verdict.startswith("INVENTA")

    def test_declining_prose_is_correct(self) -> None:
        outcome = self._outcome(self._probe(None), declined=True, kind=None, cas_readable=None)
        assert summarise([outcome])["declined_correctly"] == 1
        assert outcome.verdict == "declinato (giusto)"

    def test_declining_something_formalisable_is_counted_and_left_out_of_the_rates(
        self,
    ) -> None:
        """It never reached the emission path, so it cannot score for or against it."""
        outcome = self._outcome(self._probe("rank"), declined=True, kind=None, cas_readable=None)
        summary = summarise([outcome])
        assert summary["declined_when_it_should_not"] == 1
        assert summary["attempted"] == 0


class TestTheMultiAnswerPathIsScoredLikeTheOthers:
    """It used to skip the CAS entirely and report `cas_readable=None`.

    The rate then excluded the path that had just been enabled --- the one
    carrying most of U-MATH's checkable sub-answers --- so a claim the schema
    accepted and the leaf parser could not read would have passed unnoticed
    there while being caught everywhere else.
    """

    def _multi_probe(self) -> Probe:
        return Probe(
            id="m",
            statement="s",
            expected_kind=None,
            why="w",
            n_sub_answers=2,
            expected_by_sub={0: ClaimKind.DETERMINANT_VALUE, 1: ClaimKind.RANK},
        )

    def test_a_readable_pair_is_reported_as_read(self) -> None:
        outcome = Outcome(
            probe=self._multi_probe(),
            declined=False,
            kind=None,
            well_formed=True,
            cas_readable=True,
            detail="",
            emitted_by_sub={0: ClaimKind.DETERMINANT_VALUE, 1: ClaimKind.RANK},
        )
        assert summarise([outcome])["multi_cas_readable"] == 1
        assert outcome.verdict == "tutte, nell'ordine giusto"

    def test_the_right_order_is_not_enough_if_the_cas_cannot_read_them(self) -> None:
        """Two different failures, and only one of them is the model's."""
        outcome = Outcome(
            probe=self._multi_probe(),
            declined=False,
            kind=None,
            well_formed=True,
            cas_readable=False,
            detail="the leaf parser refused an entry",
            emitted_by_sub={0: ClaimKind.DETERMINANT_VALUE, 1: ClaimKind.RANK},
        )
        summary = summarise([outcome])
        assert summary["order_agrees"] == 1
        assert summary["multi_cas_readable"] == 0
        assert outcome.verdict == "ordine giusto, CAS non le legge"

    def test_a_wrong_order_is_still_reported_as_wrong_order(self) -> None:
        """The ordering failure is the one the multi cases exist for."""
        outcome = Outcome(
            probe=self._multi_probe(),
            declined=False,
            kind=None,
            well_formed=True,
            cas_readable=True,
            detail="",
            emitted_by_sub={0: ClaimKind.RANK, 1: ClaimKind.DETERMINANT_VALUE},
        )
        assert outcome.verdict.startswith("ORDINE SBAGLIATO")
        assert summarise([outcome])["order_agrees"] == 0

    def test_a_missing_claim_is_a_gap_and_not_a_wrong_order(self) -> None:
        """The two are opposite in consequence, so the verdict must not merge
        them: a claim that never arrived leaves its sub-answer unanswered, while
        a *misplaced* one lands under another question and can refute a correct
        answer --- the risk D34 exists to remove.

        This conflation was live: a run where the second claim came back
        malformed printed ORDINE SBAGLIATO and read as the declaration failing.
        """
        outcome = Outcome(
            probe=self._multi_probe(),
            declined=False,
            kind=None,
            well_formed=True,
            cas_readable=True,
            detail="",
            emitted_by_sub={0: ClaimKind.DETERMINANT_VALUE},
        )
        assert outcome.misplaced == ()
        assert outcome.verdict == "ordine giusto, 1/2 emesse"
        summary = summarise([outcome])
        assert summary["order_agrees"] == 1
        assert summary["multi_complete"] == 0


class TestTheCsvCarriesWhatTheSummaryPrints:
    def _rows(self, tmp_path: Path, attempts: Any) -> list[dict[str, str]]:
        import csv as csv_module

        from emission_probe import _write_csv

        path = tmp_path / "out" / "emission.csv"
        _write_csv(path, attempts)
        return list(csv_module.DictReader(path.open(encoding="utf-8")))

    def _probe(self, **overrides: Any) -> Probe:
        base: dict[str, Any] = {
            "id": "p",
            "statement": "s",
            "expected_kind": ClaimKind.RANK,
            "why": "w",
        }
        return Probe(**{**base, **overrides})

    def _outcome(self, probe: Probe, verdict_kind: ClaimKind | None) -> Outcome:
        return Outcome(
            probe=probe,
            declined=False,
            kind=verdict_kind,
            well_formed=verdict_kind is not None,
            cas_readable=True,
            detail="",
        )

    def test_stability_is_recoverable_from_the_file(self, tmp_path: Path) -> None:
        probe = self._probe(id="wobbly")
        moved = [self._outcome(probe, ClaimKind.RANK), self._outcome(probe, ClaimKind.NULLITY)]
        rows = self._rows(tmp_path, [(probe, moved, "")])
        assert rows[0]["stable"] == "False"
        assert rows[0]["repeats"] == "2"
        assert " | " in rows[0]["observed"]

    def test_a_case_the_backend_never_answered_still_gets_a_row(self, tmp_path: Path) -> None:
        rows = self._rows(tmp_path, [(self._probe(id="lost"), [], "BackendError: 503")])
        assert rows[0]["case_id"] == "lost" and rows[0]["error"] == "BackendError: 503"

    def test_a_multi_case_records_which_kind_went_to_which_index(self, tmp_path: Path) -> None:
        """The ordering is the assumption the multi cases exist to check, so the
        file has to carry it rather than only the verdict."""
        probe = self._probe(
            id="m",
            expected_kind=None,
            n_sub_answers=2,
            expected_by_sub={0: ClaimKind.DETERMINANT_VALUE, 1: ClaimKind.RANK},
        )
        outcome = Outcome(
            probe=probe,
            declined=False,
            kind=None,
            well_formed=True,
            cas_readable=True,
            detail="",
            emitted_by_sub={0: ClaimKind.DETERMINANT_VALUE, 1: ClaimKind.RANK},
        )
        rows = self._rows(tmp_path, [(probe, [outcome], "")])
        assert rows[0]["emitted_by_sub"] == "0:determinant_value 1:rank"
        assert rows[0]["n_sub_answers"] == "2"


class TestAnUnreachableBackendIsNotAModelFailure:
    """The conflation the generator's `unreachable` count exists to prevent.

    This file repeated it: a formalisation call that never returned was scored
    as a malformed emission, and on a decline case it read as the model having
    *invented* a claim --- `INVENTA None`. Nobody had been asked. A flaky
    endpoint made it visible; nothing in the suite would have.
    """

    def _outcome(self, probe: Probe) -> Outcome:
        return Outcome(
            probe=probe,
            declined=False,
            kind=None,
            well_formed=False,
            cas_readable=None,
            detail="backend unreachable: BackendError: 503",
            unreachable=True,
        )

    def test_the_verdict_says_so(self) -> None:
        probe = Probe(id="p", statement="s", expected_kind=ClaimKind.RANK, why="w")
        assert self._outcome(probe).verdict == "backend irraggiungibile"

    def test_a_decline_case_is_not_reported_as_having_invented_a_claim(self) -> None:
        probe = Probe(id="p", statement="s", expected_kind=None, why="w")
        outcome = self._outcome(probe)
        assert outcome.verdict == "backend irraggiungibile"
        assert summarise([outcome])["invented"] == 0

    def test_it_leaves_every_rate_and_is_counted_on_its_own(self) -> None:
        """The denominators must not quietly shrink either: a case nobody was
        asked about is reported, not dropped."""
        formalisable = Probe(id="a", statement="s", expected_kind=ClaimKind.RANK, why="w")
        declinable = Probe(id="b", statement="s", expected_kind=None, why="w")
        summary = summarise([self._outcome(formalisable), self._outcome(declinable)])
        assert summary["attempted"] == 0
        assert summary["formalisable"] == 0
        assert summary["declinable"] == 0
        assert summary["unreachable"] == 2


class TestALostCallIsNotAChangedMind:
    """`--repeat` asks whether a verdict held. A dropped call is not an answer.

    The second face of the conflation above, and it survived the first fix
    because it lives in the *stability* column rather than in a rate: an
    unreachable call carries a verdict of its own, so a case answered twice
    identically and dropped once came back "unstable". On the run that lost 30
    of 83 calls to HTTP 429 this reported 49 of 83 cases as unstable and made
    the column useless exactly when it mattered most.
    """

    @staticmethod
    def _answered(probe: Probe, kind: ClaimKind) -> Outcome:
        return Outcome(
            probe=probe,
            declined=False,
            kind=kind,
            well_formed=True,
            cas_readable=True,
            detail="",
        )

    @staticmethod
    def _lost(probe: Probe) -> Outcome:
        return Outcome(
            probe=probe,
            declined=False,
            kind=None,
            well_formed=False,
            cas_readable=None,
            detail="backend unreachable: BackendError: 429",
            unreachable=True,
        )

    def test_two_equal_answers_and_one_lost_call_are_stable(self) -> None:
        probe = Probe(id="p", statement="s", expected_kind=ClaimKind.RANK, why="w")
        repeats = [
            self._answered(probe, ClaimKind.RANK),
            self._answered(probe, ClaimKind.RANK),
            self._lost(probe),
        ]
        assert report_case(probe, repeats) is False

    def test_two_different_answers_are_still_unstable(self) -> None:
        """The falsification: the fix must not silence real instability, which
        is the one thing `--repeat` exists to see."""
        probe = Probe(id="p", statement="s", expected_kind=ClaimKind.RANK, why="w")
        repeats = [
            self._answered(probe, ClaimKind.RANK),
            self._answered(probe, ClaimKind.NULLITY),
            self._lost(probe),
        ]
        assert report_case(probe, repeats) is True

    def test_it_would_have_been_called_unstable_before(self) -> None:
        """And the positive that the old rule reported: same verdict twice, one
        loss. Reading the raw verdicts still separates them, so the test pins
        the difference rather than trusting the assertion above."""
        probe = Probe(id="p", statement="s", expected_kind=ClaimKind.RANK, why="w")
        repeats = [
            self._answered(probe, ClaimKind.RANK),
            self._answered(probe, ClaimKind.RANK),
            self._lost(probe),
        ]
        assert len({o.verdict for o in repeats}) > 1


class TestTheExpectedOutcomeSeesTheContentNotOnlyTheForm:
    """D106: right kind and CAS-readable used to be the whole pass.

    A refutation counts as "read", so a plane whose normal sat in `directions`
    passed every column while being the defect the human audit found (D103).
    """

    def _probe(self, expected: str | None = "verified") -> Probe:
        from linalg_rag.types import VerificationOutcome

        return Probe(
            id="p",
            statement="s",
            expected_kind=ClaimKind.RANK,
            why="w",
            expected_outcome=VerificationOutcome(expected) if expected else None,
        )

    def _outcome(self, probe: Probe, cas: str | None) -> Outcome:
        from linalg_rag.types import VerificationOutcome

        return Outcome(
            probe=probe,
            declined=False,
            kind=ClaimKind.RANK,
            well_formed=True,
            cas_readable=True,
            detail="",
            cas_outcome=VerificationOutcome(cas) if cas else None,
        )

    def test_a_refuted_true_step_is_no_longer_a_pass(self) -> None:
        outcome = self._outcome(self._probe(), "refuted")
        assert outcome.outcome_agrees is False
        assert "ESITO SBAGLIATO" in outcome.verdict
        summary = summarise([outcome])
        assert summary["cas_readable"] == 1
        assert (summary["outcome_as_expected"], summary["with_expected_outcome"]) == (0, 1)

    def test_the_expected_answer_is_a_pass(self) -> None:
        outcome = self._outcome(self._probe(), "verified")
        assert outcome.outcome_agrees is True and outcome.verdict == "formalizzato"
        assert summarise([outcome])["outcome_as_expected"] == 1

    def test_a_case_that_declares_nothing_is_scored_as_before(self) -> None:
        outcome = self._outcome(self._probe(None), "refuted")
        assert outcome.outcome_agrees is None and outcome.verdict == "formalizzato"
        assert summarise([outcome])["with_expected_outcome"] == 0

    def test_a_wrong_kind_is_not_charged_twice(self) -> None:
        from dataclasses import replace

        outcome = replace(self._outcome(self._probe(), "refuted"), kind=ClaimKind.NULLITY)
        summary = summarise([outcome])
        assert summary["with_expected_outcome"] == 0 and summary["outcome_as_expected"] == 0

    @pytest.mark.parametrize(
        ("overrides", "match"),
        [
            ({"expected_outcome": "abstained"}, "expected_outcome must be one of"),
            ({"expected_kind": None, "expected_outcome": "verified"}, "single expected kind"),
        ],
        ids=["abstention-is-not-an-answer", "a-control-has-no-claim"],
    )
    def test_an_outcome_nobody_can_read_is_refused(
        self, tmp_path: Path, overrides: dict[str, Any], match: str
    ) -> None:
        with pytest.raises(ProbeError, match=match):
            load_probes(_write(tmp_path, [_case(**overrides)]))

    def test_it_reaches_the_file(self, tmp_path: Path) -> None:
        import csv as csv_module

        from emission_probe import _write_csv

        probe = self._probe()
        path = tmp_path / "e.csv"
        _write_csv(path, [(probe, [self._outcome(probe, "refuted")], "")])
        row = next(csv_module.DictReader(path.open(encoding="utf-8")))
        assert (row["expected_outcome"], row["cas_outcome"]) == ("verified", "refuted")
