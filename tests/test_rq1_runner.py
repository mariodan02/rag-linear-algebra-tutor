"""The runner's parameter override, and the control arm it would have erased.

One defect, pinned. `chunker_for` rewrote `overlap` from the swept budget, and
`--sizes` had a default, so `experiments/rq1_chunking/fixed_no_overlap.yaml` ---
whose entire purpose is `overlap: 0` --- would have been rebuilt as the baseline
it exists to be compared against. The run would have printed a full table and the
comparison would have been between one arm and itself.

That is worth a test rather than a fix, because the failure is silent: nothing
raises, no figure looks odd, and the control simply agrees with the baseline,
which is exactly the result a reader would take at face value.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

from linalg_rag.config import load_experiment_config

REPO = Path(__file__).resolve().parent.parent
ARMS = REPO / "experiments" / "rq1_chunking"


def _load() -> ModuleType:
    path = REPO / "scripts" / "rq1_retrieval.py"
    spec = importlib.util.spec_from_file_location("rq1_retrieval", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


rq1 = _load()


class TestTheConfigIsHonoured:
    def test_no_sweep_builds_exactly_what_the_config_declares(self) -> None:
        """The defect this file exists for."""
        config = load_experiment_config(ARMS / "fixed_no_overlap.yaml")
        built = rq1.chunker_for(config, None)
        assert built.overlap == 0, (
            "the no-overlap control was rebuilt with overlap; it would have "
            "reproduced the baseline and the comparison would be vacuous"
        )
        assert built.chunk_size == config.chunker.params["chunk_size"]

    def test_the_control_differs_from_the_baseline_in_overlap_and_nothing_else(self) -> None:
        """A control that differed in two things would decompose nothing."""
        baseline = load_experiment_config(ARMS / "config.yaml").chunker
        control = load_experiment_config(ARMS / "fixed_no_overlap.yaml").chunker
        assert baseline is not None and control is not None
        assert baseline.kind == control.kind
        differing = {
            key
            for key in set(baseline.params) | set(control.params)
            if baseline.params.get(key) != control.params.get(key)
        }
        assert differing == {"overlap"}, differing

    def test_the_fill_control_differs_from_arm_a_in_the_budget_and_nothing_else(self) -> None:
        """A control that also changed the rule would decompose nothing: the
        question it answers is whether arm A loses because it underfills or
        because of where it cuts."""
        arm = load_experiment_config(ARMS / "unit_atomic.yaml").chunker
        control = load_experiment_config(ARMS / "unit_atomic_matched_fill.yaml").chunker
        assert arm is not None and control is not None
        assert arm.kind == control.kind
        differing = {
            key
            for key in set(arm.params) | set(control.params)
            if arm.params.get(key) != control.params.get(key)
        }
        assert differing == {"max_characters", "overlap"}, differing
        # Overlap moves only to hold the baseline's 20% ratio, which the
        # no-overlap control showed does not move the result anyway.
        assert control.params["overlap"] * 5 == control.params["max_characters"]

    @pytest.mark.parametrize(
        ("arm", "rule"),
        [
            ("unit_couples.yaml", {"preserve_couples", "couple_ceiling"}),
            ("unit_overflow.yaml", {"overflow_allowance"}),
        ],
    )
    def test_each_structure_aware_arm_adds_one_rule_to_arm_a(
        self, arm: str, rule: set[str]
    ) -> None:
        """Chapter 4 states the design this way: unit-couples and unit-overflow
        each add one rule to unit-atomic, and not to each other. A chapter that
        once described them as a chain was wrong, and nothing checked it."""
        base = load_experiment_config(ARMS / "unit_atomic.yaml")
        other = load_experiment_config(ARMS / arm)
        assert base.chunker is not None and other.chunker is not None
        assert base.chunker.kind == other.chunker.kind
        differing = {
            key
            for key in set(base.chunker.params) | set(other.chunker.params)
            if base.chunker.params.get(key) != other.chunker.params.get(key)
        }
        assert differing == rule, differing
        identity = {"experiment_id", "description", "source_path", "chunker"}
        assert base.model_dump(mode="json", exclude=identity) == other.model_dump(
            mode="json", exclude=identity
        )

    def test_the_overflow_allowance_is_the_share_chapter_4_states(self) -> None:
        """Chapter 4 states 25.6%: 256 over a declared budget of 1,000, a ratio the
        sweep keeps at every size. It once said 25%, from a config comment that
        divided by 1,024 instead of the budget the file declares."""
        chunker = load_experiment_config(ARMS / "unit_overflow.yaml").chunker
        assert chunker is not None
        share = chunker.params["overflow_allowance"] / chunker.params["max_characters"]
        assert round(100 * share, 1) == 25.6
        assert rq1.chunker_for(
            load_experiment_config(ARMS / "unit_overflow.yaml"), 2048
        ).overflow_allowance == round(256 * 2048 / 1000)

    def test_a_sweep_scales_the_overlap_by_the_ratio_the_config_declares(self) -> None:
        """The sweep rescales rather than imposing a fifth.

        The baseline declares 200 on 1,000, so a swept 512 gets 102 --- the same
        number a hardcoded `size // 5` gave, which is why the difference went
        unnoticed. It matters for any arm whose ratio is not a fifth, and the
        test below is the case where it matters most.
        """
        config = load_experiment_config(ARMS / "config.yaml")
        built = rq1.chunker_for(config, 512)
        assert (built.chunk_size, built.overlap) == (512, 102)

    @pytest.mark.parametrize("size", [256, 512, 2048])
    def test_sweeping_the_no_overlap_control_keeps_it_at_zero(self, size: int) -> None:
        """The control's overlap must survive the sweep, not just the no-sweep path.

        A hardcoded `size // 5` gave the zero-overlap control a fifth of the
        budget back, silently rebuilding it as the baseline it exists to be
        compared against --- the same defect as before, one path further along.
        """
        built = rq1.chunker_for(load_experiment_config(ARMS / "fixed_no_overlap.yaml"), size)
        assert (built.chunk_size, built.overlap) == (size, 0)

    @pytest.mark.parametrize("size", [256, 1024, 4096])
    def test_the_sweep_moves_the_couple_ceiling_with_the_budget(self, size: int) -> None:
        """The defect: `couple_ceiling` stayed at the config's value.

        Two faces, both measured before the fix. Above 2,000 the constructor
        refused a ceiling below the budget, so `--sizes 4096` died after the
        extraction. Below it the rule's reach moved silently --- 7.8x the budget
        at 256 against 2x at 1,024 --- so the arm was not the same arm across the
        sweep and nothing in the output said so.
        """
        config = load_experiment_config(ARMS / "unit_couples.yaml")
        declared = config.chunker.params
        ratio = declared["couple_ceiling"] / declared["max_characters"]
        built = rq1.chunker_for(config, size)
        assert built.max_characters == size
        assert built.couple_ceiling == round(size * ratio)

    def test_a_swept_arm_with_no_ceiling_is_left_alone(self) -> None:
        """Arm A declares none, and inventing one would turn the control into
        the treatment."""
        built = rq1.chunker_for(load_experiment_config(ARMS / "unit_atomic.yaml"), 512)
        assert built.couple_ceiling is None
        assert built.preserve_couples is False

    def test_the_structure_aware_arms_sweep_their_own_budget_name(self) -> None:
        """`unit_aware` calls it `max_characters`; a sweep that only knew
        `chunk_size` would silently leave every arm at its config value and
        label three identical runs with three different sizes."""
        config = load_experiment_config(ARMS / "unit_atomic.yaml")
        built = rq1.chunker_for(config, 256)
        assert (built.max_characters, built.overlap) == (256, 51)

    def test_a_chunker_declaring_no_budget_is_refused_rather_than_swept_silently(self) -> None:
        from linalg_rag.config import ComponentConfig

        config = load_experiment_config(ARMS / "config.yaml")
        broken = config.model_copy(
            update={"chunker": ComponentConfig(kind="fixed_size", params={})}
        )
        with pytest.raises(ValueError, match="neither chunk_size nor max_characters"):
            rq1.chunker_for(broken, 512)


class TestEveryArmIsBuildable:
    """A config that no longer builds is a run nobody can reproduce."""

    @pytest.mark.parametrize(
        "arm",
        [
            "config.yaml",
            "unit_atomic.yaml",
            "unit_couples.yaml",
            "fixed_no_overlap.yaml",
            "unit_atomic_matched_fill.yaml",
        ],
    )
    def test_the_arm_builds_and_reads_structure_from_the_markup(self, arm: str) -> None:
        config = load_experiment_config(ARMS / arm)
        assert rq1.chunker_for(config, None) is not None
        # `passthrough` assigns UNKNOWN at confidence 0.0 to everything, and its
        # own comment says no RQ1 number may be produced through it (D56).
        assert config.extractor is not None
        assert config.extractor.kind == "latex", arm


class TestTheQueryIsDeclared:
    """`DECISIONS.md` (open-questions index, §2): the formulation was inline and chosen by nobody, and
    every RQ1 figure moves with it."""

    def test_the_two_formulations_differ_on_the_topic_and_nothing_else(self) -> None:
        text = "Data la matrice A, dire per quali valori di k il rango vale 2."
        plain = rq1.build_query(text, "matrici_e_sistemi_lineari", formulation="statement")
        withtopic = rq1.build_query(
            text, "matrici_e_sistemi_lineari", formulation="statement_and_topic"
        )
        assert plain == text
        assert withtopic.endswith(text)
        assert withtopic.startswith("matrici e sistemi lineari")

    def test_an_item_with_no_topic_falls_back_to_the_statement(self) -> None:
        """Silently, and that is right: the alternative is inventing a topic,
        which would put a guess inside the query and report it as retrieval."""
        text = "Un enunciato senza topic."
        assert rq1.build_query(text, None, formulation="statement_and_topic") == text

    def test_the_cut_off_is_declared_rather_than_a_literal(self) -> None:
        """It bounds what the embedder sees, and bge-m3 reads 8,192 tokens --- so
        it is a choice about the query, not a limit of the model."""
        long_text = "x" * (rq1.QUERY_CHARACTERS + 500)
        assert (
            len(rq1.build_query(long_text, None, formulation="statement")) == rq1.QUERY_CHARACTERS
        )

    def test_a_formulation_nobody_declared_is_refused(self) -> None:
        """The two that are absent are absent on purpose: an agent-formulated
        query is what RQ2 measures, and syllabus expansion injects the answer."""
        with pytest.raises(ValueError, match="no query formulation"):
            rq1.build_query("x", None, formulation="agent_formulated")

    def test_the_topics_come_from_the_curated_file(self, tmp_path: Path) -> None:
        import yaml

        items = tmp_path / "items.yaml"
        items.write_text(
            yaml.safe_dump({"items": [{"item_id": "gal-p001-a", "topic": "spazi_vettoriali"}]}),
            encoding="utf-8",
        )
        assert rq1.read_topics(items) == {"gal-p001-a": "spazi_vettoriali"}
        assert rq1.read_topics(tmp_path / "absent.yaml") == {}


class TestTheReportedFormulationIsTheColdOne:
    """D79: `statement` is what RQ1 reports, and the topic condition is its
    declared sensitivity check rather than an equal alternative."""

    def test_the_default_is_the_cold_query(self) -> None:
        """The default *is* the decision --- there is no other place a run picks
        one up --- so it fails here if it moves without D79 moving."""
        args = rq1.build_parser().parse_args([])
        # A list, because one invocation scores several formulations against one
        # index; the default is still the single cold query and nothing else.
        assert args.query == ["statement"]

    def test_the_scorable_set_and_the_diagnostic_set_are_disjoint(self) -> None:
        """What a run may report is a smaller question than what it may execute.
        Collapsing the two sets is how a control becomes a figure."""
        assert not set(rq1.QUERY_FORMULATIONS) & set(rq1.DIAGNOSTIC_FORMULATIONS)
        # D99 adds a third set, retrieval v2's reformulated queries. It is kept
        # apart from both: never scorable for RQ1, and not a diagnostic either.
        assert not set(rq1.REFORMULATED_FORMULATIONS) & set(rq1.QUERY_FORMULATIONS)
        assert not set(rq1.REFORMULATED_FORMULATIONS) & set(rq1.DIAGNOSTIC_FORMULATIONS)
        assert set(rq1.ALL_FORMULATIONS) == (
            set(rq1.QUERY_FORMULATIONS)
            | set(rq1.DIAGNOSTIC_FORMULATIONS)
            | set(rq1.REFORMULATED_FORMULATIONS)
        )
        assert "statement_and_permuted_topic" not in rq1.QUERY_FORMULATIONS

    def test_the_parser_accepts_the_diagnostic_and_still_refuses_the_rejected_two(self) -> None:
        assert rq1.build_parser().parse_args(["--query", "statement_and_permuted_topic"]).query == [
            "statement_and_permuted_topic"
        ]
        with pytest.raises(SystemExit):
            rq1.build_parser().parse_args(["--query", "agent_formulated"])


class TestThePermutedTopicIsWrongEverywhere:
    """The control only answers its question if every item is mislabelled: with
    118 of 287 items in one of five chapters, a plain shuffle would leave a large
    minority holding its own topic and the run would measure a mixture."""

    def _topics(self) -> dict[str, str]:
        return {
            f"gal-p{index:03d}-a": topic
            for index, topic in enumerate(
                ["omomorfismi", "spazi_vettoriali", "omomorfismi", "matrici", "omomorfismi"]
            )
        }

    def test_no_item_keeps_its_own_topic(self) -> None:
        topics = self._topics()
        permuted = rq1.permute_topics(topics)
        assert set(permuted) == set(topics)
        assert all(permuted[item] != topics[item] for item in topics)

    def test_it_is_deterministic_and_the_seed_is_what_moves_it(self) -> None:
        """An undeclared seed makes the control unrepeatable, and a control
        nobody can repeat proves nothing."""
        topics = self._topics()
        assert rq1.permute_topics(topics) == rq1.permute_topics(topics)
        assert rq1.permute_topics(topics, seed=1) != rq1.permute_topics(topics, seed=2)

    def test_one_label_leaves_the_topics_alone_rather_than_looping(self) -> None:
        """There is no wrong label to give, so the honest answer is the input.
        Drawing from an empty list would raise instead."""
        single = {"gal-p001-a": "matrici", "gal-p002-a": "matrici"}
        assert rq1.permute_topics(single) == single

    def test_the_permuted_query_differs_from_the_topic_query_only_in_the_topic(self) -> None:
        text = "Data la matrice A, dire per quali valori di k il rango vale 2."
        assert rq1.build_query(text, "matrici", formulation="statement_and_permuted_topic") == (
            rq1.build_query(text, "matrici", formulation="statement_and_topic")
        )
