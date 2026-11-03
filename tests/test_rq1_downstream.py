"""RQ1's downstream half: the wrapper that turns retrieval into context.

The class under test is the seam between the two halves of RQ1's question, and
the failures worth pinning are the silent ones. A wrapper that quietly returns
an empty context makes an arm look like it retrieved nothing; one that quietly
drops a hit makes an arm with long chunks look like an arm that retrieved less.
Both would be read as findings about chunking.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from linalg_rag.generation.retrieved import RetrievingSolutionGenerator
from linalg_rag.types import ComponentProvenance, Solution, SolutionStep

PROVENANCE = ComponentProvenance(component="agent", implementation="t", config_hash="h")


def _load_downstream() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "scripts" / "rq1_downstream.py"
    spec = importlib.util.spec_from_file_location("rq1_downstream", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


downstream = _load_downstream()


class FakeChunk:
    def __init__(self, text: str) -> None:
        self.text = text


class FakeHit:
    def __init__(self, chunk_id: str, score: float, text: str | None) -> None:
        self.chunk_id = chunk_id
        self.score = score
        self.rank = 0
        self.chunk = FakeChunk(text) if text is not None else None


class FakeResult:
    def __init__(self, hits: list[FakeHit]) -> None:
        self.hits = hits


class FakeRetriever:
    """Returns what it was given, and records the query it was asked."""

    def __init__(self, hits: list[FakeHit]) -> None:
        self.hits = hits
        self.queries: list[str] = []

    def retrieve(self, query: str, k: int, **_: Any) -> FakeResult:
        self.queries.append(query)
        return FakeResult(self.hits[:k])


class RecordingGenerator:
    """Captures the problem text it was handed."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    def solve(
        self, problem: str, *, item_id: str | None = None, n_sub_answers: int | None = None
    ) -> Solution:
        self.seen.append(problem)
        return Solution(
            solution_id="s",
            item_id=item_id or "unknown",
            steps=(SolutionStep(step_index=0, statement="x", claims=(), is_final=True),),
            provenance=PROVENANCE,
        )


def build(hits: list[FakeHit], **kwargs: Any) -> tuple[RetrievingSolutionGenerator, Any]:
    inner = RecordingGenerator()
    return (
        RetrievingSolutionGenerator(retriever=FakeRetriever(hits), generator=inner, **kwargs),
        inner,
    )


class TestTheContextReachesThePrompt:
    def test_the_retrieved_text_is_prepended_and_the_problem_survives(self) -> None:
        wrapper, inner = build([FakeHit("c1", 0.9, "un teorema")])
        wrapper.solve("Data la matrice A, calcola il rango.", item_id="gal-p001-a")
        handed = inner.seen[0]
        assert "un teorema" in handed
        assert handed.endswith("Data la matrice A, calcola il rango.")

    def test_the_context_is_labelled_so_the_model_can_tell_it_from_the_task(self) -> None:
        """A bare concatenation invites the model to answer the retrieved
        exercise instead of the given one, and downstream that is
        indistinguishable from a retrieval failure."""
        wrapper, inner = build([FakeHit("c1", 0.9, "un teorema")])
        wrapper.solve("Il problema.", item_id="i")
        assert "MATERIALE DI RIFERIMENTO" in inner.seen[0]

    def test_the_query_is_the_problem_statement(self) -> None:
        """D79: RQ1 reports the cold query, so the downstream half uses it too."""
        wrapper, _ = build([FakeHit("c1", 0.9, "t")])
        wrapper.solve("Data  la   matrice A.", item_id="i")
        assert wrapper.retriever.queries == ["Data la matrice A."]


class TestTheSilentFailures:
    def test_nothing_retrieved_falls_through_to_the_bare_problem(self) -> None:
        """The honest reading: the retriever contributed nothing, and the item
        is solved exactly as the control arm solves it."""
        wrapper, inner = build([])
        wrapper.solve("Il problema.", item_id="i")
        assert inner.seen == ["Il problema."]
        assert wrapper.records[0].chunk_ids == ()

    def test_a_hit_without_text_is_counted_as_dropped_not_skipped(self) -> None:
        """A retriever built without `attach_chunks` returns ids. Skipping them
        quietly would produce an empty context that reads as "found nothing"."""
        wrapper, _ = build([FakeHit("c1", 0.9, None)])
        wrapper.solve("Il problema.", item_id="i")
        assert wrapper.records[0].dropped == 1
        assert wrapper.records[0].chunk_ids == ()

    def test_the_context_ceiling_bounds_what_reaches_the_model(self) -> None:
        """Without it an arm with larger chunks is handed more text at the same
        `k` and could win on volume rather than on where it cut."""
        hits = [FakeHit(f"c{i}", 0.5, "x" * 400) for i in range(5)]
        wrapper, _ = build(hits, k=5, max_context_characters=900)
        wrapper.solve("P", item_id="i")
        record = wrapper.records[0]
        assert record.context_characters <= 900
        assert record.dropped == 3
        assert len(record.chunk_ids) == 2


class TestWhatItRecords:
    def test_it_records_ids_and_scores_and_never_the_text(self) -> None:
        """The ids name chunks in the index; a copy of their text would be one
        more derived artefact that could stop matching it (D47)."""
        wrapper, _ = build([FakeHit("c1", 0.77, "il testo del libro")])
        wrapper.solve("P", item_id="gal-p001-a")
        dumped = wrapper.records[0].model_dump_json()
        assert "c1" in dumped
        assert "il testo del libro" not in dumped

    def test_one_record_per_call_in_order(self) -> None:
        wrapper, _ = build([FakeHit("c1", 0.9, "t")])
        wrapper.solve("A", item_id="one")
        wrapper.solve("B", item_id="two")
        assert [r.item_id for r in wrapper.records] == ["one", "two"]


class TestRefusals:
    @pytest.mark.parametrize(
        "kwargs", [{"k": 0}, {"max_context_characters": 0}, {"query_characters": 0}]
    )
    def test_a_budget_that_cannot_bind_is_refused(self, kwargs: Any) -> None:
        with pytest.raises(ValueError):
            build([], **kwargs)


class TestTheAgenticArmIsNotRunHere:
    """RQ2's config shares every block with the control but the loop (D114).

    So it would pass every other refusal, and this script would write the fixed
    pipeline's figures under the agentic arm's identifier. What is refused is the
    loop and not the research question: RQ2's control is an RQ2 config too, and
    this script is exactly what runs it (D117).
    """

    ROOT = Path(__file__).resolve().parents[1]

    def _refusal(self, relative: str) -> str | None:
        from linalg_rag.config import load_experiment_config

        path = self.ROOT / relative
        return downstream.refuse_config(load_experiment_config(path), path)

    @pytest.mark.parametrize(
        "relative",
        ["experiments/rq2_agentic/config.yaml", "experiments/rq2_agentic/agent_verifies.yaml"],
    )
    def test_both_agentic_configs_are_refused(self, relative: str) -> None:
        refusal = self._refusal(relative)
        assert refusal is not None and "control arm" in refusal

    @pytest.mark.parametrize(
        "relative",
        [
            "experiments/rq2_agentic/control.yaml",
            "experiments/rq5_open_vs_commercial/nemotron_retrieval.yaml",
        ],
    )
    def test_the_single_pass_configs_are_not(self, relative: str) -> None:
        assert self._refusal(relative) is None


class TestTheReformulatedQueryIsAConditionOfItsOwn:
    """D99 downstream: the generator still sees the statement; only the SEARCH
    changes. Three things must hold or the cell becomes a mixture."""

    def hits(self) -> list[FakeHit]:
        return [FakeHit("c1", 0.9, "materiale di teoria")]

    def test_the_retriever_is_asked_the_reformulated_query(self) -> None:
        generator, _ = build(self.hits(), queries={"gal-p001-a": "rango e teorema di Rouché"})
        generator.solve("Sia A la matrice [[1,2],[3,4]].", item_id="gal-p001-a")
        assert generator.retriever.queries == ["rango e teorema di Rouché"]

    def test_the_generator_still_receives_the_statement(self) -> None:
        """The condition is about retrieval. Handing the model the query instead
        of the exercise would change what is being solved."""
        generator, inner = build(self.hits(), queries={"gal-p001-a": "rango"})
        generator.solve("Sia A la matrice.", item_id="gal-p001-a")
        assert "Sia A la matrice." in inner.seen[0]

    def test_an_item_without_one_keeps_its_statement_and_says_so(self) -> None:
        generator, _ = build(self.hits(), queries={"other": "rango"})
        generator.solve("Sia A la matrice.", item_id="gal-p001-a")
        record = generator.records[0]
        assert generator.retriever.queries == ["Sia A la matrice."]
        assert record.query_source == "statement"

    def test_the_record_names_the_condition_per_item(self) -> None:
        generator, _ = build(self.hits(), queries={"gal-p001-a": "rango"})
        generator.solve("Sia A la matrice.", item_id="gal-p001-a")
        assert generator.records[0].query_source == "reformulated"

    def test_the_checkpoint_name_separates_the_two_queries(self) -> None:
        """The D95 defect, one axis later: without this the reformulated pass
        would resume the statement pass and re-print its numbers."""
        common = {"size": 2048, "k": 20, "context_characters": 28000}
        statement = downstream.checkpoint_path(Path("results"), "arm", "h" * 32, **common)
        reformulated = downstream.checkpoint_path(
            Path("results"), "arm", "h" * 32, query="reformulated", **common
        )
        assert statement != reformulated
        assert ".qstatement." in statement.name and ".qreformulated." in reformulated.name


class TestTheDownstreamRefusesAnIncompleteReformulation:
    """Refused, never partially applied: one missing query would retrieve that
    item with its statement while the scope says `reformulated`."""

    def write(self, directory: Path, items: list[str], *, manifest: bool = True) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        if manifest:
            (directory / "run_manifest.json").write_text("{}", encoding="utf-8")
        path = directory / "reformulations.jsonl"
        path.write_text(
            "".join(json.dumps({"item_id": item, "query": f"q {item}"}) + "\n" for item in items),
            encoding="utf-8",
        )
        return path

    def test_a_complete_file_is_loaded(self, tmp_path: Path) -> None:
        path = self.write(tmp_path / "run", ["a", "b"])
        assert downstream.read_reformulations(path, ["a", "b"]) == {"a": "q a", "b": "q b"}

    def test_a_missing_item_is_refused(self, tmp_path: Path) -> None:
        path = self.write(tmp_path / "run", ["a"])
        refused = downstream.read_reformulations(path, ["a", "b"])
        assert isinstance(refused, str) and "no reformulation" in refused

    def test_a_loose_file_is_refused(self, tmp_path: Path) -> None:
        path = self.write(tmp_path / "loose", ["a"], manifest=False)
        refused = downstream.read_reformulations(path, ["a"])
        assert isinstance(refused, str) and "manifested" in refused


class TestTheTwoConditionsCannotMerge:
    """D83: the retrieval-fed arm is an addition, not a replacement.

    `evaluate_gal` resumes from a checkpoint keyed on the experiment id and the
    config hash. Two conditions sharing either would merge into one measurement
    mid-run, with nothing in the output saying which items came from which --- so
    the separation is asserted rather than assumed.
    """

    ROOT = Path(__file__).resolve().parent.parent
    DOWNSTREAM = ROOT / "experiments" / "rq1_downstream"

    def _ids(self) -> list[str]:
        import yaml

        return [
            yaml.safe_load(path.read_text(encoding="utf-8"))["experiment_id"]
            for path in sorted(self.DOWNSTREAM.glob("*.yaml"))
        ]

    def test_every_downstream_arm_has_its_own_experiment_id(self) -> None:
        ids = self._ids()
        assert len(ids) == 4, ids
        assert len(set(ids)) == len(ids), f"duplicate experiment_id: {ids}"

    def test_no_downstream_arm_shares_an_id_with_the_rq3_leg(self) -> None:
        """`rq3_gal_final` measures the system WITHOUT retrieval and stays valid
        as the control arm. A shared id would put both in one directory."""
        import yaml

        rq3 = yaml.safe_load(
            (self.ROOT / "experiments" / "rq3_gal_final" / "config.yaml").read_text(
                encoding="utf-8"
            )
        )["experiment_id"]
        assert rq3 not in self._ids()

    def test_no_downstream_config_claims_to_have_no_retrieval(self) -> None:
        """The defect D83 records, in its general form: a true sentence that
        outlived the context making it true, carried by a copy-paste.

        These four configs were composed from RQ3's component blocks, and RQ3's
        `agent` comment --- "NESSUN RETRIEVAL ... e' il braccio di controllo di
        RQ1" --- travelled with them into files whose entire purpose is
        retrieval. It is true there and false here.
        """
        for path in sorted(self.DOWNSTREAM.glob("*.yaml")):
            text = path.read_text(encoding="utf-8")
            assert "NESSUN RETRIEVAL" not in text, (
                f"{path.name} inherited RQ3's no-retrieval claim, which is false here (D83)"
            )
            assert "braccio di controllo di RQ1" not in text, path.name

    def test_the_claim_is_still_true_where_it_belongs(self) -> None:
        """The falsification: the check above must not pass merely because the
        phrase was deleted everywhere. RQ3's config still carries it, and should."""
        rq3 = (self.ROOT / "experiments" / "rq3_gal_final" / "config.yaml").read_text(
            encoding="utf-8"
        )
        assert "NESSUN RETRIEVAL" in rq3


class TestTheRetrievalIsPartOfTheCost:
    """RQ2 compares configurations that retrieve differently, so the time spent
    retrieving belongs to the latency a solution reports."""

    class _Timed(RecordingGenerator):
        def __init__(self, latency_ms: float | None) -> None:
            super().__init__()
            self.latency_ms = latency_ms

        def solve(
            self, problem: str, *, item_id: str | None = None, n_sub_answers: int | None = None
        ) -> Solution:
            base = super().solve(problem, item_id=item_id, n_sub_answers=n_sub_answers)
            return base.model_copy(update={"latency_ms": self.latency_ms})

    def test_the_retrieval_time_is_added_to_the_generator_s(self) -> None:
        inner = self._Timed(10.0)
        wrapper = RetrievingSolutionGenerator(
            retriever=FakeRetriever([FakeHit("c1", 0.9, "un teorema")]), generator=inner
        )
        solution = wrapper.solve("p", item_id="i")
        assert solution.latency_ms is not None and solution.latency_ms >= 10.0

    def test_an_unmeasured_generator_stays_unmeasured(self) -> None:
        """Adding the retrieval to `None` would report part of the latency as all of it."""
        inner = self._Timed(None)
        wrapper = RetrievingSolutionGenerator(
            retriever=FakeRetriever([FakeHit("c1", 0.9, "un teorema")]), generator=inner
        )
        assert wrapper.solve("p", item_id="i").latency_ms is None
