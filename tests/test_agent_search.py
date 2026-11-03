"""The search turn of RQ2's loop (D118), with a recited model and a scripted retriever.

Pinned: what counts as an action and what does not; the ceiling on retrieved
text, summed over every search and applied with the control arm's rule; what is
carried from an earlier pass; the per-pass search budget; the framing phase A
receives, which must be the control arm's; and that no chunk text reaches a
record.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from linalg_rag.agent.search import SearchTurn, SearchTurnError, StoppedBy, parse_action
from linalg_rag.generation.prompted import load_prompt
from linalg_rag.generation.retrieved import frame_context
from linalg_rag.protocols import GenerationParams, LLMResponse, TokenUsage, ToolResult
from linalg_rag.retrieval.tool_face import TOOL_NAME, retrieval_tool_spec
from linalg_rag.types import ComponentProvenance

REPO = Path(__file__).resolve().parent.parent
PROVENANCE = ComponentProvenance(component="t", implementation="tests", config_hash="h")
PROMPT = REPO / "prompts/agent/search_turn.yaml"

#: Four chunks of known length, so every budget below can be checked by hand.
CHUNKS = {"a": "A" * 400, "b": "B" * 300, "c": "C" * 500, "d": "D" * 200}


def search(query: str) -> str:
    return json.dumps({"action": "search", "query": query})


SOLVE = json.dumps({"action": "solve"})


class RecitingBackend:
    """The model's replies, in order; each reports 10 prompt and 2 completion tokens."""

    def __init__(self, replies: Sequence[str], *, finish_reason: str = "stop") -> None:
        self.replies = list(replies)
        self.finish_reason = finish_reason
        self.sent: list[str] = []
        self.model_id = "recited"
        self.model_version: str | None = None
        self.context_window_tokens: int | None = None
        self.supports_tool_calls = False

    def generate(self, messages: Sequence[Any], params: Any, *, tools: Any = None) -> LLMResponse:
        self.sent.append(messages[-1].content)
        return LLMResponse(
            text=self.replies.pop(0),
            finish_reason=self.finish_reason,
            usage=TokenUsage(prompt_tokens=10, completion_tokens=2),
            provenance=PROVENANCE,
        )


class ScriptedRetriever:
    """Answers each query with a fixed list of chunk ids, in the tool's own payload shape."""

    def __init__(self, answers: Mapping[str, Sequence[str]]) -> None:
        self.answers = answers
        self.asked: list[Mapping[str, Any]] = []

    def tool_spec(self) -> Any:
        return retrieval_tool_spec(50)

    def invoke(self, arguments: Mapping[str, Any]) -> ToolResult:
        self.asked.append(dict(arguments))
        ids = self.answers.get(arguments["query"], ())
        return ToolResult(
            tool_name=TOOL_NAME,
            succeeded=True,
            content="(rendered for the model)",
            payload={"hits": [{"chunk_id": cid, "rank": r} for r, cid in enumerate(ids)]},
            provenance=PROVENANCE,
        )


def _turn(
    replies: Sequence[str],
    answers: Mapping[str, Sequence[str]],
    *,
    ceiling: int = 1000,
    searches: int = 3,
    backend: RecitingBackend | None = None,
    retriever: ScriptedRetriever | None = None,
) -> SearchTurn:
    return SearchTurn(
        backend=backend or RecitingBackend(replies),  # type: ignore[arg-type]
        prompt=load_prompt(PROMPT, allow_draft=True),
        prompt_sha256="0" * 64,
        retriever=retriever or ScriptedRetriever(answers),  # type: ignore[arg-type]
        chunk_text=CHUNKS,
        k=20,
        max_searches=searches,
        context_characters=ceiling,
        params=GenerationParams(temperature=0.0),
    )


class TestWhatIsAnAction:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            (SOLVE, ("solve", None)),
            (search("  teorema   di  Rouche  "), ("search", "teorema di Rouche")),
            ("```json\n" + SOLVE + "\n```", ("solve", None)),
            (json.dumps({"action": "search", "query": "  "}), None),
            (json.dumps({"action": "browse"}), None),
            ("cerco il teorema di Rouche", None),
            ("[]", None),
        ],
    )
    def test_the_two_actions_and_nothing_else(self, text: str, expected: Any) -> None:
        assert parse_action(text) == expected

    def test_a_malformed_reply_is_solve_and_is_counted(self) -> None:
        gathered = _turn(["cerco qualcosa"], {}).gather("P")
        assert gathered.record.stopped_by == StoppedBy.MALFORMED
        assert gathered.record.malformed_actions == 1
        assert gathered.record.searches == 0
        assert gathered.context == ""

    def test_a_truncated_reply_is_not_read_as_an_action(self) -> None:
        backend = RecitingBackend([SOLVE], finish_reason="length")
        assert _turn([], {}, backend=backend).gather("P").record.malformed_actions == 1


class TestTheTurn:
    def test_search_then_solve(self) -> None:
        backend = RecitingBackend([search("rango"), SOLVE])
        gathered = _turn([], {"rango": ["a", "b"]}, backend=backend).gather("Calcola il rango.")
        record = gathered.record
        assert record.queries == ("rango",)
        assert record.chunk_ids == ("a", "b")
        assert record.context_characters == 700
        assert record.stopped_by == StoppedBy.SOLVE
        assert (record.model_calls, record.prompt_tokens, record.completion_tokens) == (2, 20, 4)
        # The second question shows the model what the first search found.
        assert "A" * 400 in backend.sent[1]

    def test_the_context_is_framed_exactly_as_in_the_control_arm(self) -> None:
        gathered = _turn([search("q"), SOLVE], {"q": ["a", "d"]}).gather("P")
        assert gathered.context == frame_context([CHUNKS["a"], CHUNKS["d"]])

    def test_not_searching_at_all_is_allowed(self) -> None:
        gathered = _turn([SOLVE], {}).gather("P")
        assert gathered.context == ""
        assert gathered.record.searches == 0
        assert gathered.record.stopped_by == StoppedBy.SOLVE


class TestTheCeiling:
    """D118 §2: the control arm's ceiling, over every search, with the control's rule."""

    def test_an_overflowing_passage_is_dropped_and_the_next_still_tried(self) -> None:
        # a (400) + c (500) = 900: b (300) would overflow 1000, and so would d (200).
        gathered = _turn([search("q"), SOLVE], {"q": ["a", "c", "b", "d"]}).gather("P")
        assert gathered.record.chunk_ids == ("a", "c")
        assert gathered.record.dropped == 2
        # With a ceiling of 1100, b is still dropped and d, tried after it, fits.
        wider = _turn([search("q"), SOLVE], {"q": ["a", "c", "b", "d"]}, ceiling=1100).gather("P")
        assert wider.record.chunk_ids == ("a", "c", "d")
        assert wider.record.dropped == 1
        assert gathered.record.context_characters <= 1000

    def test_the_ceiling_is_summed_across_searches(self) -> None:
        gathered = _turn(
            [search("uno"), search("due"), SOLVE], {"uno": ["a"], "due": ["c", "b"]}, ceiling=1000
        ).gather("P")
        assert gathered.record.chunk_ids == ("a", "c")  # b would take it to 1200
        assert gathered.record.context_characters == 900

    def test_a_full_ceiling_ends_the_turn_without_asking_again(self) -> None:
        backend = RecitingBackend([search("q"), SOLVE])
        gathered = _turn([], {"q": ["a"]}, ceiling=400, backend=backend).gather("P")
        assert gathered.record.stopped_by == StoppedBy.CONTEXT_FULL
        assert len(backend.sent) == 1

    def test_a_passage_already_in_the_context_is_not_counted_twice(self) -> None:
        gathered = _turn([search("x"), search("y"), SOLVE], {"x": ["a"], "y": ["a", "d"]}).gather(
            "P"
        )
        assert gathered.record.chunk_ids == ("a", "d")
        assert gathered.record.duplicates == 1

    def test_what_an_earlier_pass_found_is_carried_and_counts(self) -> None:
        gathered = _turn([search("q"), SOLVE], {"q": ["c", "d"]}, ceiling=1000).gather(
            "P", carried=["a"]
        )
        # a (carried, 400) + c (500) = 900; d (200) would overflow.
        assert gathered.record.chunk_ids == ("a", "c")
        assert gathered.record.carried == 1
        assert gathered.context.startswith(frame_context([CHUNKS["a"], CHUNKS["c"]])[:40])


class TestTheBudgetAndTheRecord:
    def test_the_searches_of_a_pass_are_capped(self) -> None:
        backend = RecitingBackend([search("1"), search("2"), search("3")])
        retriever = ScriptedRetriever({})
        gathered = _turn([], {}, searches=2, backend=backend, retriever=retriever).gather("P")
        assert gathered.record.searches == 2
        assert gathered.record.stopped_by == StoppedBy.SEARCH_BUDGET
        assert len(retriever.asked) == 2
        assert [call.tool_name for call in gathered.calls] == [TOOL_NAME, TOOL_NAME]

    def test_the_model_chooses_the_query_and_the_loop_fixes_k(self) -> None:
        retriever = ScriptedRetriever({"rango": ["a"]})
        _turn([search("rango"), SOLVE], {}, retriever=retriever).gather("P")
        assert retriever.asked == [{"query": "rango", "k": 20}]

    def test_no_chunk_text_reaches_the_record(self) -> None:
        gathered = _turn([search("q"), SOLVE], {"q": ["a", "b"]}).gather("P")
        dumped = gathered.record.model_dump_json() + "".join(
            c.model_dump_json() for c in gathered.calls
        )
        for text in CHUNKS.values():
            assert text[:50] not in dumped

    def test_the_note_is_shown_when_there_is_one(self) -> None:
        backend = RecitingBackend([SOLVE])
        _turn([], {}, backend=backend).gather("P", note="Il passo 2 e' stato refutato.")
        assert "Il passo 2 e' stato refutato." in backend.sent[0]

    def test_a_model_that_cannot_be_asked_raises_with_its_spend(self) -> None:
        class Down(RecitingBackend):
            def generate(self, *args: Any, **kwargs: Any) -> LLMResponse:
                raise TimeoutError("did not answer within 120.0s")

        with pytest.raises(SearchTurnError) as raised:
            _turn([], {}, backend=Down([])).gather("P")
        assert raised.value.prompt_tokens == 0
