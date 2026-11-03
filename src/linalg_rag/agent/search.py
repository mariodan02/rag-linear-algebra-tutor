"""The search turn of RQ2's loop: the model decides whether to read the book (D118).

**This is where retrieval becomes the agent's.** Before a pass writes steps ---
the first pass, and every rewrite after a refutation --- the model is asked, in
turns, either to search the course material with a query of its own or to go on
and solve. Each search goes through the tool registry, so the call budget and the
trace are the ones `agent/tools.py` already keeps, and each result is shown back
to the model before its next choice: the observation that makes it a loop rather
than a single query.

**It is an action written in JSON, not a native tool call** (D118 §1). The
backend does not serialise tools, and on vLLM a tool call passes through a parser
chosen per model family --- so RQ5, which compares models at fixed architecture,
would be comparing parsers too. A reply that is not a valid action counts as
`solve`, and is counted: a malformed action is the model not searching, never a
search the loop invented for it.

**The text phase A may see is capped at the control arm's ceiling** (D118 §2),
summed over every search, with the control's own rule: a passage that would
overflow is dropped and counted, and the next one is still tried. A later pass
starts from what earlier passes admitted and adds under the same ceiling, so the
agent keeps what it found and still never reads more than the control. The agent
chooses *what* enters the context, not *how much*.

**Corpus text never leaves memory** (rule 3). It goes into the model's messages
and into phase A's prompt; what is recorded is chunk ids, queries and counts.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import Field

from linalg_rag.agent.tools import ToolBudget, ToolRegistry, ToolTrace
from linalg_rag.generation.prompted import Prompt
from linalg_rag.generation.retrieved import frame_context
from linalg_rag.protocols import (
    AgentInvocable,
    ChatMessage,
    GenerationParams,
    LLMBackend,
    MessageRole,
)
from linalg_rag.retrieval.tool_face import TOOL_NAME
from linalg_rag.types import FrozenModel, ToolCall

__all__ = ["Gathered", "SearchRecord", "SearchTurn", "SearchTurnError", "StoppedBy"]


class StoppedBy:
    """Why a search turn ended. Plain strings, so a results file reads them as they are."""

    SOLVE = "solve"
    MALFORMED = "malformed"
    SEARCH_BUDGET = "search_budget"
    CONTEXT_FULL = "context_full"


class SearchTurnError(RuntimeError):
    """The model could not be asked at all. Carries what the turn had spent (D7)."""

    def __init__(
        self,
        message: str,
        *,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        latency_ms: float,
    ) -> None:
        super().__init__(message)
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.latency_ms = latency_ms


class SearchRecord(FrozenModel):
    """What one search turn did, by id and count --- never by text."""

    queries: tuple[str, ...] = ()
    #: Calls dispatched, failed ones included: the budget counts them.
    searches: int = Field(default=0, ge=0)
    #: Replies that were not a valid action, each read as `solve` (D118).
    malformed_actions: int = Field(default=0, ge=0)
    #: Every chunk phase A will see, carried ones first, in admission order.
    chunk_ids: tuple[str, ...] = ()
    carried: int = Field(default=0, ge=0)
    context_characters: int = Field(default=0, ge=0)
    #: Hits that would have overflowed the ceiling, or came back without text.
    dropped: int = Field(default=0, ge=0)
    #: Hits already in the context, which neither count nor repeat.
    duplicates: int = Field(default=0, ge=0)
    stopped_by: str
    model_calls: int = Field(default=0, ge=0)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: float = Field(default=0.0, ge=0.0)


class Gathered(FrozenModel):
    """A search turn's outcome: the framed context for phase A, and what it cost."""

    context: str
    record: SearchRecord
    calls: tuple[ToolCall, ...] = ()


def _add(total: int | None, value: int | None) -> int | None:
    """Known or `None`, never a partial total (D7)."""
    return None if total is None or value is None else total + value


def parse_action(text: str) -> tuple[str, str | None] | None:
    """`("search", query)`, `("solve", None)`, or `None` for anything else.

    Strict on purpose. A reply that half-matches --- a search with an empty
    query, an action nobody defined --- is not repaired into a search, because a
    repaired action is one the loop wrote rather than the model.
    """
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`")
        stripped = stripped[4:] if stripped.lower().startswith("json") else stripped
    try:
        body = json.loads(stripped)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(body, Mapping):
        return None
    action = body.get("action")
    if action == "solve":
        return ("solve", None)
    if action == "search":
        query = body.get("query")
        if isinstance(query, str) and query.strip():
            return ("search", " ".join(query.split()))
    return None


class SearchTurn:
    """Asks the model, turn by turn, whether to search; gathers what it finds.

    `chunk_text` maps every chunk id the index can return to its text; the
    runner builds it from the same index the retriever searches. Passed in rather
    than read from the retriever, because the tool's payload carries ids and
    offsets and never text (`retrieval/tool_face.py`) --- the rule that keeps a
    serialised trace corpus-free.
    """

    def __init__(
        self,
        *,
        backend: LLMBackend,
        prompt: Prompt,
        prompt_sha256: str,
        retriever: AgentInvocable,
        chunk_text: Mapping[str, str],
        k: int,
        max_searches: int,
        context_characters: int,
        params: GenerationParams,
    ) -> None:
        if k < 1 or max_searches < 0 or context_characters < 1:
            raise ValueError(
                f"k={k}, max_searches={max_searches}, context_characters={context_characters}: "
                "a budget that cannot bind is a configuration nobody meant"
            )
        self.backend = backend
        self.prompt = prompt
        self.retriever = retriever
        self.chunk_text = chunk_text
        self.k = k
        self.max_searches = max_searches
        self.context_characters = context_characters
        self.params = params
        self.parameters: dict[str, Any] = {
            "search_prompt_version": prompt.version,
            "search_prompt_sha256": prompt_sha256,
            "k": k,
            "max_searches_per_pass": max_searches,
            "context_characters": context_characters,
            "context_scope": "per_pass_total",
            "protocol": "json_action",
        }

    def gather(
        self, problem: str, *, note: str | None = None, carried: Sequence[str] = ()
    ) -> Gathered:
        """One turn of searching, ending with the context phase A will be given.

        `carried` is what earlier passes admitted: it stays, in its order, and
        counts against the ceiling. The loop ends when the model says `solve`,
        when a reply is not an action, when the searches of this pass are spent,
        or when the ceiling is full --- whichever comes first, and the record says
        which.
        """
        started = time.perf_counter()
        admitted = [cid for cid in carried if cid in self.chunk_text]
        used = sum(len(self.chunk_text[cid]) for cid in admitted)
        registry = ToolRegistry(ToolBudget(max_calls_per_tool={TOOL_NAME: self.max_searches}))
        registry.register(self.retriever)
        trace = ToolTrace()
        queries: list[str] = []
        found_now: list[str] = []
        malformed = dropped = duplicates = calls = 0
        prompt_tokens: int | None = 0
        completion_tokens: int | None = 0
        stopped_by = StoppedBy.SOLVE

        while True:
            if used >= self.context_characters:
                stopped_by = StoppedBy.CONTEXT_FULL
                break
            if trace.count(TOOL_NAME) >= self.max_searches:
                stopped_by = StoppedBy.SEARCH_BUDGET
                break
            messages = (
                ChatMessage(role=MessageRole.SYSTEM, content=self.prompt.as_system_message()),
                ChatMessage(
                    role=MessageRole.USER,
                    content=self._message(
                        problem, note, len(carried), queries, found_now, used, trace
                    ),
                ),
            )
            try:
                response = self.backend.generate(messages, self.params)
            except Exception as exc:
                raise SearchTurnError(
                    f"the search turn could not ask the model: {type(exc).__name__}: {exc}",
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    latency_ms=(time.perf_counter() - started) * 1000.0,
                ) from exc
            calls += 1
            prompt_tokens = _add(prompt_tokens, response.usage.prompt_tokens)
            completion_tokens = _add(completion_tokens, response.usage.completion_tokens)
            action = None if response.finish_reason == "length" else parse_action(response.text)
            if action is None:
                malformed += 1
                stopped_by = StoppedBy.MALFORMED
                break
            if action[0] == "solve":
                stopped_by = StoppedBy.SOLVE
                break

            query = action[1]
            assert query is not None  # `parse_action` gives a query with every search
            queries.append(query)
            result = registry.dispatch(TOOL_NAME, {"query": query, "k": self.k}, trace)
            if result.succeeded:
                used, more_dropped, more_duplicates = self._admit(
                    result.payload.get("hits", ()), admitted, found_now, used
                )
                dropped += more_dropped
                duplicates += more_duplicates

        record = SearchRecord(
            queries=tuple(queries),
            searches=trace.count(TOOL_NAME),
            malformed_actions=malformed,
            chunk_ids=tuple(admitted),
            carried=len(carried),
            context_characters=used,
            dropped=dropped,
            duplicates=duplicates,
            stopped_by=stopped_by,
            model_calls=calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )
        return Gathered(
            context=frame_context([self.chunk_text[cid] for cid in admitted]),
            record=record,
            calls=trace.calls(),
        )

    def _admit(
        self,
        hits: Sequence[Mapping[str, Any]],
        admitted: list[str],
        found_now: list[str],
        used: int,
    ) -> tuple[int, int, int]:
        """Add one search's hits under the ceiling, with the control arm's rule.

        In rank order; a passage already in the context is skipped and counted
        as a duplicate; one that would overflow is dropped and counted, and the
        next is still tried --- `RetrievingSolutionGenerator` does the same, so
        the two arms fill their context the same way. Returns the characters now
        used, and how many were dropped and duplicated.
        """
        dropped = duplicates = 0
        for hit in hits:
            chunk_id = str(hit.get("chunk_id", ""))
            if chunk_id in admitted:
                duplicates += 1
                continue
            text = self.chunk_text.get(chunk_id)
            if not text or used + len(text) > self.context_characters:
                dropped += 1
                continue
            admitted.append(chunk_id)
            found_now.append(text)
            used += len(text)
        return used, dropped, duplicates

    def _message(
        self,
        problem: str,
        note: str | None,
        carried: int,
        queries: Sequence[str],
        found_now: Sequence[str],
        used: int,
        trace: ToolTrace,
    ) -> str:
        """The problem, the verifier's note if any, and what the searches so far found."""
        parts = [f"ESERCIZIO\n{problem.strip()}"]
        if note:
            parts.append(f"NOTA DEL VERIFICATORE SULLA SOLUZIONE PRECEDENTE\n{note.strip()}")
        if carried:
            parts.append(f"Hai gia' a disposizione {carried} estratti trovati in precedenza.")
        if queries:
            listed = "\n".join(f"{i}. {q}" for i, q in enumerate(queries, start=1))
            parts.append(f"RICERCHE GIA' FATTE IN QUESTO TURNO\n{listed}")
        if found_now:
            parts.append("ESTRATTI TROVATI IN QUESTO TURNO\n" + "\n\n---\n\n".join(found_now))
        elif queries:
            parts.append("Le ricerche fatte finora non hanno aggiunto estratti nuovi.")
        remaining = self.context_characters - used
        searches_left = self.max_searches - trace.count(TOOL_NAME)
        parts.append(
            f"Spazio rimasto per altro materiale: {remaining} caratteri. "
            f"Ricerche rimaste: {searches_left}."
        )
        return "\n\n".join(parts)
