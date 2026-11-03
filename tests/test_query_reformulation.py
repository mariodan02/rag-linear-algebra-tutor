"""D99: the reformulated query, and the ways it could change the measurement silently."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType, ModuleType

import pytest

from linalg_rag.evaluation.relevance import load_relevance

REPO = Path(__file__).resolve().parents[1]
SHIPPED = REPO / "eval_sets" / "gal" / "relevance.yaml"


def _load(name: str) -> ModuleType:
    path = REPO / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


reformulate = _load("reformulate_queries")
rq1 = _load("rq1_retrieval")


class TestReadingTheReply:
    def test_the_query_line_is_extracted(self) -> None:
        reply = "Analizzo l'esercizio.\nQUERY: rango di una matrice, teorema di Rouché-Capelli"
        assert reformulate.parse_reply(reply) == "rango di una matrice, teorema di Rouché-Capelli"

    def test_the_last_query_line_wins(self) -> None:
        """A model that drafts and corrects itself puts the correction last."""
        reply = "QUERY: bozza\nNo, meglio:\nQUERY: autovalori e diagonalizzabilità"
        assert reformulate.parse_reply(reply) == "autovalori e diagonalizzabilità"

    def test_a_reply_without_the_line_is_a_failure_not_a_query(self) -> None:
        """Taking the whole reply instead would put a reasoning preamble, or a
        solution, into the retriever and file it as a query."""
        assert reformulate.parse_reply("Il rango della matrice e' 2.") is None

    def test_quotes_are_stripped_and_length_is_capped(self) -> None:
        assert (
            reformulate.parse_reply('QUERY: "base di un sottospazio"') == "base di un sottospazio"
        )
        long = "QUERY: " + "parola " * 500
        parsed = reformulate.parse_reply(long)
        assert parsed is not None and len(parsed) <= reformulate.MAX_QUERY_CHARACTERS

    def test_numbers_absent_from_the_statement_are_counted(self) -> None:
        """The prompt forbids restating numbers; this is how it is checked."""
        statement = "Sia A la matrice 3x3 con det uguale a 5."
        assert reformulate.new_numbers("determinante 5 di una matrice 3x3", statement) == []
        assert reformulate.new_numbers("autovalori 2 e 7", statement) == ["2", "7"]

    def test_the_prompt_hash_is_stable_and_names_the_prompt(self) -> None:
        assert reformulate.prompt_hash() == reformulate.prompt_hash()
        assert len(reformulate.prompt_hash()) == 16


class TestBuildingTheQuery:
    def test_reformulated_alone_is_the_generators_query(self) -> None:
        query = rq1.build_query(
            "Sia A = ...", None, formulation="reformulated", reformulation="rango"
        )
        assert query == "rango"

    def test_the_combined_formulation_prefixes_the_statement(self) -> None:
        query = rq1.build_query(
            "Sia A una matrice.",
            None,
            formulation="statement_and_reformulated",
            reformulation="rango",
        )
        assert query == "rango. Sia A una matrice."

    def test_a_missing_reformulation_is_refused_never_replaced_by_the_statement(self) -> None:
        """A fallback would score the item under the statement while its row
        names the reformulated condition --- the one difference being measured."""
        with pytest.raises(ValueError, match="needs a reformulation"):
            rq1.build_query("Sia A una matrice.", None, formulation="reformulated")

    def test_the_statement_formulation_is_untouched(self) -> None:
        query = rq1.build_query(
            "Sia  A\nuna matrice.", None, formulation="statement", reformulation="ignorata"
        )
        assert query == "Sia A una matrice."

    def test_the_reformulated_formulations_are_never_the_reported_one(self) -> None:
        """`make_tables.py` tables `REPORTED_FORMULATION` alone, so a v2
        condition cannot reach an RQ1 table."""
        assert "statement" not in rq1.REFORMULATED_FORMULATIONS
        assert set(rq1.REFORMULATED_FORMULATIONS) <= set(rq1.ALL_FORMULATIONS)
        assert not set(rq1.REFORMULATED_FORMULATIONS) & set(rq1.QUERY_FORMULATIONS)


class TestThePermutedControl:
    """D99's control: another item's query. It is what tells a query about this
    exercise from a query about concepts common to many exercises."""

    MAP: Mapping[str, str] = MappingProxyType({f"item{i}": f"query {i}" for i in range(20)})

    def test_no_item_keeps_its_own_query(self) -> None:
        permuted = rq1.permute_reformulations(self.MAP)
        assert all(permuted[item] != self.MAP[item] for item in self.MAP)

    def test_it_is_deterministic(self) -> None:
        assert rq1.permute_reformulations(self.MAP) == rq1.permute_reformulations(self.MAP)

    def test_every_query_is_used_exactly_once(self) -> None:
        """A permutation, not a resampling: the control must carry the same
        queries as the condition, or it would differ in what was asked too."""
        permuted = rq1.permute_reformulations(self.MAP)
        assert sorted(permuted.values()) == sorted(self.MAP.values())
        assert set(permuted) == set(self.MAP)

    def test_it_is_a_diagnostic_and_never_scorable(self) -> None:
        assert "permuted_reformulated" in rq1.DIAGNOSTIC_FORMULATIONS
        assert "permuted_reformulated" not in rq1.QUERY_FORMULATIONS
        assert "permuted_reformulated" in rq1.NEEDS_REFORMULATIONS

    def test_its_query_is_the_query_it_is_handed(self) -> None:
        query = rq1.build_query(
            "Sia A una matrice.", None, formulation="permuted_reformulated", reformulation="coniche"
        )
        assert query == "coniche"


@pytest.mark.skipif(not SHIPPED.is_file(), reason="built from the corpus")
class TestTheSweepRefusesBeforeBuilding:
    def args(self, tmp_path: Path, **kw: object) -> argparse.Namespace:
        base = {
            "query": ["statement", "reformulated"],
            "reformulations": None,
            "judgements": SHIPPED,
            "limit": 5,
        }
        return argparse.Namespace(**(base | kw))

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

    def judged(self) -> list[str]:
        return list(load_relevance(SHIPPED).judged_items()[:5])

    def test_no_reformulated_formulation_needs_no_file(self, tmp_path: Path) -> None:
        args = self.args(tmp_path, query=["statement"])
        assert rq1.attach_reformulations(args) is None
        assert args.reformulation_map is None

    def test_a_missing_file_is_refused(self, tmp_path: Path) -> None:
        refused = rq1.attach_reformulations(self.args(tmp_path))
        assert refused is not None and "need --reformulations" in refused

    def test_a_file_outside_a_manifested_run_is_refused(self, tmp_path: Path) -> None:
        path = self.write(tmp_path / "loose", self.judged(), manifest=False)
        refused = rq1.attach_reformulations(self.args(tmp_path, reformulations=path))
        assert refused is not None and "manifested" in refused

    def test_a_judged_item_without_a_query_is_refused(self, tmp_path: Path) -> None:
        """Scoring fewer items under the reformulated condition than under the
        statement would change the denominator along with the query."""
        path = self.write(tmp_path / "run", self.judged()[:4])
        refused = rq1.attach_reformulations(self.args(tmp_path, reformulations=path))
        assert refused is not None and "have no reformulation" in refused

    def test_a_complete_file_is_loaded(self, tmp_path: Path) -> None:
        path = self.write(tmp_path / "run", self.judged())
        args = self.args(tmp_path, reformulations=path)
        assert rq1.attach_reformulations(args) is None
        assert set(args.reformulation_map) == set(self.judged())
