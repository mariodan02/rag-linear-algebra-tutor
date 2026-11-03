"""As many methods as the question has, planned by the model: each the whole pipeline.

The model is scripted (`test_solver._Reciting`): it plans, then writes; the rest
is real: the loop, the generator's parsing, the CAS in its worker process, the
judge's rubric. The loop's regeneration cap is 0 here, so a refuted final step
stays as the model wrote it: what is under test is the comparison, not the loop.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")

import linalg_solver.build as build
from linalg_rag.agent.loop import VerifyRegenerateLoop, load_loop_notes
from linalg_rag.verification.sympy_tool import SympyVerifier
from linalg_solver.cas_process import ProcessVerifier
from linalg_solver.compare import compare_finals
from linalg_solver.language import STEPS_LANGUAGE_PROMPT, steps_instruction
from linalg_solver.live import solve_job
from linalg_solver.methods import METHODS_PROMPT, load_methods_prompt, methods_wanted
from linalg_solver.progress import ObservedBackend
from test_solver import REPO, A, _claim, _generator, _judge, _Judging, _Reciting, _steps

PROMPT = REPO / METHODS_PROMPT
DECLINE = '{"formalisable": false}'
PROBLEM = "Sia A = [[1,2],[3,4]]. Calcolare il rango di A."


class _Reading(_Judging):
    """The scripted judge, keeping what it was asked to read."""

    def __init__(self) -> None:
        super().__init__()
        self.read: list[str] = []

    def generate(self, messages: Any, params: Any, *, tools: Any = None) -> Any:
        self.read.append("\n".join(m.content for m in messages))
        return super().generate(messages, params, tools=tools)


def _solver(replies: list[str]) -> tuple[build.Solver, _Reciting, _Reading]:
    settings = build.read_settings(REPO / "webapp/config/solver.yaml", root=REPO)
    assert not isinstance(settings, str)
    backend = _Reciting(replies)
    observed = ObservedBackend(backend, signatures={})
    generator = _generator(observed)
    verifier = ProcessVerifier(SympyVerifier(tolerance=None, seconds=10.0, max_entries=1024))
    notes, digest = load_loop_notes(REPO / "prompts/agent/loop_notes.yaml", allow_draft=True)
    judging = _Reading()
    solver = build.Solver(
        settings=settings,
        loop=VerifyRegenerateLoop(
            generator=generator,
            verifier=verifier,
            notes=notes,
            notes_sha256=digest,
            max_regenerations=0,
        ),
        generator=generator,
        verifier=verifier,
        judge=_judge(ObservedBackend(judging, signatures={})),
        measurer=None,
        chunk_text={},
        n_chunks=0,
        observed=(observed,),
    )
    return solver, backend, judging


#: Method 1: row reduction, rank 2 (true).
FIRST = [
    _steps("Riduciamo A a scalini: due pivot.", "Il rango di A e' 2."),
    DECLINE,
    _claim("rank", A, integer=2),
]


def _second(rank: int) -> list[str]:
    """Method 2: a determinant, then the rank it implies."""
    return [
        _steps("det(A) = -2, diverso da zero.", f"Quindi il rango di A e' {rank}."),
        _claim("determinant_value", A, scalar="-2"),
        _claim("rank", A, integer=rank),
    ]


NAMES = ["Row reduction", "Determinant and minors"]


def _plan(*names: str) -> str:
    return json.dumps({"methods": list(names)})


def _solve(
    replies: list[str], methods: int = 3, language: str = ""
) -> tuple[dict[str, Any], _Reciting, _Reading, list[tuple[str, dict[str, Any]]]]:
    solver, backend, judging = _solver(replies)
    told: list[tuple[str, dict[str, Any]]] = []
    solver.progress = lambda name, data: told.append((name, data))
    job = solve_job(PROBLEM, "solver", methods=methods, methods_prompt=PROMPT, language=language)
    return job(solver), backend, judging, told


class TestThePlanDecides:
    def test_two_planned_methods_are_two_solves_that_agree(self) -> None:
        result, backend, _, _ = _solve([_plan(*NAMES), *FIRST, *_second(2)])
        assert [m["title"] for m in result["methods"]] == NAMES
        assert result["comparison"]["outcome"] == "agree"
        assert backend.replies == []  # the plan, then the methods: nothing else asked

    def test_two_planned_methods_that_do_not_agree(self) -> None:
        result, _, _, _ = _solve([_plan(*NAMES), *FIRST, *_second(1)])
        assert result["comparison"]["outcome"] == "disagree"
        (pair,) = result["comparison"]["against_first"][0]["pairs"]
        assert pair["kind"] == "rank" and pair["outcome"] == "disagree"
        # Each method keeps its own readings: the wrong one is refuted by the CAS.
        second = result["methods"][1]["record"]["attempts"][-1]
        assert second["steps"][-1]["outcome"] == "refuted"

    def test_each_method_is_asked_for_by_name_and_runs_the_whole_pipeline(self) -> None:
        result, backend, judging, _ = _solve([_plan(*NAMES), *FIRST, *_second(2)])
        first_solve, second_solve = backend.sent[1], backend.sent[4]
        assert "using this method: Row reduction" in first_solve
        assert "using this method: Determinant and minors" in second_solve
        second = result["methods"][1]["record"]["attempts"][-1]
        assert [len(s["claims"]) for s in second["steps"]] == [1, 1]  # formalised
        assert second["steps"][0]["outcome"] == "verified"  # checked by the CAS
        assert second["judge"]["judged"] and judging.calls == 2  # one judgement per method
        # The judge reads the problem as it was, never the method's instruction.
        assert all(PROBLEM in r and "using this method" not in r for r in judging.read)

    def test_one_planned_method_is_the_ordinary_solve(self) -> None:
        """A question with one road, or one that names its method: the thesis's arm, untouched."""
        result, backend, _, _ = _solve([_plan("Cramer's rule"), *FIRST])
        assert [m["title"] for m in result["methods"]] == ["Cramer's rule"]
        assert result.get("comparison") is None
        assert "using this method" not in backend.sent[1] and backend.replies == []

    def test_an_unreadable_plan_is_one_ordinary_solve(self) -> None:
        reasoning = "We need to list the methods for this exercise, first row reduction"
        result, backend, _, _ = _solve([reasoning, *FIRST])
        assert result["methods"] == [] and result["record"]["attempts"]
        assert "using this method" not in backend.sent[1]

    def test_the_plan_is_cut_to_the_cap_and_never_repeats_a_name(self) -> None:
        plan = _plan("Row reduction", "row reduction", "Determinant and minors", "Cramer", "Gauss")
        result, _, _, _ = _solve([plan, *FIRST, *_second(2)], methods=2)
        assert [m["title"] for m in result["methods"]] == NAMES

    def test_a_method_that_fails_leaves_the_others(self) -> None:
        result, _, _, _ = _solve([_plan(*NAMES), *FIRST])  # nothing scripted for method 2
        assert [m["title"] for m in result["methods"]] == ["Row reduction"]
        assert result["method_failure"].startswith("Determinant and minors:")

    def test_the_page_hears_the_plan_before_the_methods(self) -> None:
        _, _, _, told = _solve([_plan(*NAMES), *FIRST, *_second(2)])
        assert told[0] == ("plan", {"methods": NAMES})
        assert [d["state"] for e, d in told if e == "method"] == [
            "running",
            "done",
            "running",
            "done",
        ]

    def test_answers_of_different_kinds_are_not_compared(self) -> None:
        second = [
            _steps("det(A) = -2, diverso da zero.", "Quindi det(A) = -2."),
            DECLINE,
            _claim("determinant_value", A, scalar="-2"),
        ]
        result, _, _, _ = _solve([_plan(*NAMES), *FIRST, *second])
        assert result["comparison"]["outcome"] == "not_comparable"


class TestACapOfOneIsTodaysApp:
    def test_with_a_cap_of_one_no_plan_is_asked(self, tmp_path: Path) -> None:
        """No plan, no prompt read (it does not even exist here), the record alone."""
        solver, backend, _ = _solver(list(FIRST))
        job = solve_job(PROBLEM, "solver", methods=1, methods_prompt=tmp_path / "absent.yaml")
        assert set(job(solver)) == {"record"}
        assert backend.replies == [] and len(backend.sent) == 3

    def test_the_apps_config_caps_at_three(self) -> None:
        assert methods_wanted(REPO / "webapp/config/solver.yaml") == 3

    def test_a_config_without_the_key_asks_for_one(self, tmp_path: Path) -> None:
        config = tmp_path / "c.yaml"
        config.write_text("extras: {}\n")
        assert methods_wanted(config) == 1


class TestThePrompt:
    def test_it_loads_and_asks_for_one_method_when_one_is_named(self) -> None:
        prompt = load_methods_prompt(PROMPT)
        assert "{cap}" not in prompt.plan_system.format(cap=3)
        assert "specific method" in prompt.plan_system and "only" in prompt.plan_system

    def test_a_prompt_missing_a_placeholder_is_refused(self, tmp_path: Path) -> None:
        text = PROMPT.read_text(encoding="utf-8").replace("{name}", "")
        broken = tmp_path / "p.yaml"
        broken.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match="name"):
            load_methods_prompt(broken)


def _final(kind: str, **body: Any) -> dict[str, Any]:
    payload = {"kind": kind, "field": "QQ", "symbols": [], **body}
    return {"kind": kind, "expression": json.dumps(payload)}


B = [["1", "0"], ["0", "0"]]


class TestTheComparison:
    """`compare_finals` in-process: these run on the main thread, where SymPy's limits work."""

    def test_the_same_rank_of_the_same_matrix_agrees(self) -> None:
        assert (
            compare_finals(
                [_final("rank", matrix=A, integer=2)], [_final("rank", matrix=A, integer=2)]
            )["outcome"]
            == "agree"
        )

    def test_the_rank_of_another_matrix_is_not_compared(self) -> None:
        outcome = compare_finals(
            [_final("rank", matrix=A, integer=2)], [_final("rank", matrix=B, integer=1)]
        )
        assert outcome["outcome"] == "not_comparable"

    def test_a_value_is_compared_as_a_difference(self) -> None:
        first = [_final("determinant_value", matrix=A, scalar="-2")]
        assert (
            compare_finals(first, [_final("determinant_value", matrix=A, scalar="-4/2")])["outcome"]
            == "agree"
        )
        assert (
            compare_finals(first, [_final("determinant_value", matrix=A, scalar="2")])["outcome"]
            == "disagree"
        )

    def test_parameter_values_are_compared_as_sets(self) -> None:
        def values(*v: str) -> dict[str, Any]:
            k = [{"name": "k", "type": "scalar"}]
            return {
                "kind": "parameter_values",
                "expression": json.dumps(
                    {
                        "kind": "parameter_values",
                        "field": "QQ",
                        "symbols": k,
                        "parameter": "k",
                        "vanishing": ["k**2-1"],
                        "parameter_set": list(v),
                    }
                ),
            }

        assert compare_finals([values("1", "-1")], [values("-1", "1")])["outcome"] == "agree"
        assert compare_finals([values("1", "-1")], [values("1")])["outcome"] == "disagree"

    def test_two_claims_of_one_kind_are_never_paired_by_position(self) -> None:
        first = [_final("rank", matrix=A, integer=2), _final("rank", matrix=B, integer=1)]
        assert (
            compare_finals(first, [_final("rank", matrix=A, integer=2)])["outcome"]
            == "not_comparable"
        )


class TestStepsInEnglish:
    """`extras.webapp.steps_language: en`: the writer is told, the judge is not."""

    def test_the_writer_reads_the_instruction_for_each_method_and_the_judge_never(self) -> None:
        english = steps_instruction(
            REPO / "webapp/config/solver.yaml", REPO / STEPS_LANGUAGE_PROMPT
        )
        assert "in English" in english
        result, backend, judging, _ = _solve([_plan(*NAMES), *FIRST, *_second(2)], language=english)
        assert len(result["methods"]) == 2
        assert english in backend.sent[1] and english in backend.sent[4]  # both solves
        assert english not in backend.sent[0]  # the plan reads the problem alone
        assert all(english not in read and PROBLEM in read for read in judging.read)

    def test_a_config_naming_no_language_leaves_the_thesis_arm(self, tmp_path: Path) -> None:
        config = tmp_path / "c.yaml"
        config.write_text("extras: {webapp: {methods: 1}}\n")
        assert steps_instruction(config, REPO / STEPS_LANGUAGE_PROMPT) == ""

    def test_a_language_without_an_instruction_is_refused(self, tmp_path: Path) -> None:
        config = tmp_path / "c.yaml"
        config.write_text("extras: {webapp: {steps_language: fr}}\n")
        with pytest.raises(ValueError, match="fr"):
            steps_instruction(config, REPO / STEPS_LANGUAGE_PROMPT)


class TestTheSearchReadsTheProblem:
    """An instruction appended for the writer never becomes part of the search in the book."""

    def test_the_searcher_is_handed_the_bare_problem_and_put_back(self) -> None:
        from types import SimpleNamespace

        from linalg_solver.live import searching_for

        asked: list[tuple[str, dict[str, Any]]] = []

        class _Searcher:
            def gather(self, problem: str, **kwargs: Any) -> str:
                asked.append((problem, kwargs))
                return "context"

        own = _Searcher()
        solver = SimpleNamespace(loop=SimpleNamespace(searcher=own))
        with searching_for(solver, PROBLEM):  # type: ignore[arg-type]
            solver.loop.searcher.gather(
                PROBLEM + "\n\n---\nWrite in English.", note="n", carried=["c"]
            )
        assert asked == [(PROBLEM, {"note": "n", "carried": ["c"]})]
        assert solver.loop.searcher is own
