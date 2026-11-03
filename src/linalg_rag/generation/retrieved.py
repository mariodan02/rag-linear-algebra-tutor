"""RQ1's downstream half: retrieve once, then solve.

`PromptedSolutionGenerator` says of itself "No retrieval --- it is RQ1's control
arm". This is the other arm: the same generator, handed the chunks a retriever
surfaced for the problem. RQ1 asks whether structure-aware chunking beats
fixed-size **jointly on retrieval metrics and downstream answer correctness**,
and until this existed only the first half could be answered. A chunking
strategy can win on recall and lose downstream --- by surfacing the right
theorem cut in half, which is the very failure structure-awareness is supposed
to prevent --- and with retrieval figures alone that possibility is neither
confirmed nor excluded.

**Retrieval here is a FIXED PIPELINE STAGE, and that is the whole boundary with
RQ2.** The thesis's architectural claim is that retrieval and verification are
tools under the agent's control; RQ2 is what measures that. So this wrapper
retrieves exactly once, before generation, with no decision about whether to
retrieve at all and no second look. It is the non-agentic baseline RQ2 needs to
be compared against, and building anything cleverer here would put two research
questions in one component --- the same reason the verify-and-regenerate loop is
absent from the generator it wraps.

**The query is the problem statement**, because D79 decided that for RQ1 and
this is RQ1. Not the item's topic, not a formulation a model wrote: the first is
a chapter label read off the gold document, the second is RQ2's object.

**What it does not do**: rerank, filter by score, summarise the retrieved text,
or retry when nothing comes back. Each is a policy that would need its own
argument and its own control arm, and none of them is what RQ1 varies --- RQ1
varies the chunker, and every other stage is held fixed so the difference
between arms is attributable to it.

**Corpus text never leaves the process.** The retrieved chunks go into the
prompt; what this records for the results file is chunk **ids** and scores.
The ids name chunks in an index rebuilt from the versioned sources, so the record
says which chunks were used without a second copy of their text that could stop
matching them (D47).
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any

from linalg_rag.config import canonical_hash, describe_component
from linalg_rag.protocols import SolutionGenerator
from linalg_rag.types import FrozenModel, Solution

__all__ = ["RetrievalRecord", "RetrievingSolutionGenerator", "frame_context"]


def frame_context(blocks: Sequence[str]) -> str:
    """Retrieved passages, framed so the model can tell them from the task.

    Labelled explicitly as reference material: a bare concatenation invites the
    model to answer the retrieved exercise instead of the given one, and that
    failure is indistinguishable downstream from a retrieval failure.

    **One function for both arms of RQ2** (D118): the fixed-position control
    and the agentic loop hand retrieved text to phase A in this exact framing,
    so the way the material is presented is not a difference between them. It
    lived inside `RetrievingSolutionGenerator` until the loop needed it too; its
    output did not change by a byte, and that arm's tests hold it.
    """
    if not blocks:
        return ""
    joined = "\n\n---\n\n".join(blocks)
    return (
        "MATERIALE DI RIFERIMENTO dal libro di testo del corso. "
        "Non e' la domanda: usalo se serve a risolvere il problema che segue.\n\n"
        f"{joined}\n\n=== FINE DEL MATERIALE DI RIFERIMENTO ===\n\n"
    )


class RetrievalRecord(FrozenModel):
    """What was retrieved for one item, by id --- never the text.

    Written to the results file so a downstream figure can be traced to the
    context that produced it. Without it a wrong answer cannot be told apart
    from a right answer given the wrong chunks, which is most of what the
    downstream half of RQ1 is for.
    """

    item_id: str
    query_characters: int
    #: What the retriever was asked with: the item's own statement, or the
    #: reformulated query D99 measured. In the record because the two are the
    #: condition being compared, and a results file that did not say which one
    #: ran would be a file about an unknown system.
    query_source: str = "statement"
    chunk_ids: tuple[str, ...]
    scores: tuple[float, ...]
    context_characters: int
    #: Hits dropped because the context budget filled. Recorded rather than
    #: silently discarded: a truncated context that looks like a short one would
    #: make an arm with longer chunks look like an arm that retrieved less.
    dropped: int


class RetrievingSolutionGenerator:
    """Implements ``SolutionGenerator`` by prepending retrieved context.

    Wraps another generator rather than subclassing one: what changes between
    RQ1's control arm and its treatment arm is the *problem text handed to the
    model*, and nothing about how a solution is written or formalised. A
    subclass would invite the two to drift.

    **Deliberately NOT registered under the `agent` stage.** Its two dependencies
    are an inner generator and a retriever over an index built from *this arm's*
    chunker at a swept budget --- none of which a `ComponentConfig` can express,
    since the index is built during the run and not named in YAML. Registering it
    would put a kind in the registry that fails at construction whenever a config
    names it, which is worse than its absence. `scripts/rq1_downstream.py` wires
    it, and that script is where the arm's index already exists.
    """

    component_name = "agent"

    def __init__(
        self,
        *,
        retriever: Any,
        generator: SolutionGenerator,
        k: int = 5,
        max_context_characters: int = 8000,
        query_characters: int = 1500,
        queries: Mapping[str, str] | None = None,
    ) -> None:
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        if max_context_characters < 1:
            raise ValueError(
                f"max_context_characters must be at least 1, got {max_context_characters}"
            )
        if query_characters < 1:
            raise ValueError(f"query_characters must be at least 1, got {query_characters}")
        self.retriever = retriever
        self.generator = generator
        self.k = k
        #: A ceiling on what reaches the prompt, declared for the same reason
        #: RQ1's chunk budget is: without one, an arm with larger chunks hands
        #: the model more text at the same `k` and could win on volume rather
        #: than on where it cut. The retrieval half already reports `chars@k` for
        #: exactly this reason; here the ceiling makes it a controlled quantity
        #: instead of a reported one.
        self.max_context_characters = max_context_characters
        #: Where the query is cut. The same literal `rq1_retrieval.py` declares,
        #: because a downstream run whose query differed from the retrieval run's
        #: would not be measuring the same retriever.
        self.query_characters = query_characters
        #: Per-item retrieval queries that REPLACE the statement (D99). The
        #: generator still receives the statement --- only the search changes ---
        #: and an item absent from the mapping keeps its statement, which is
        #: recorded per item rather than assumed: mixing the two conditions
        #: silently is the failure this field exists to make visible.
        self.queries = dict(queries or {})
        self._records: list[RetrievalRecord] = []
        self._params: Mapping[str, object] = {
            "k": k,
            "max_context_characters": max_context_characters,
            "query_characters": query_characters,
            "inner": type(generator).__name__,
            "queries": (
                f"reformulated for {len(self.queries)} items" if self.queries else "statement"
            ),
        }

    @property
    def records(self) -> Sequence[RetrievalRecord]:
        """One record per `solve`, in call order."""
        return tuple(self._records)

    def _context(self, problem: str, item_id: str) -> str:
        """The retrieved material, framed so the model can tell it from the task.

        Labelled explicitly as reference material: a bare concatenation invites
        the model to answer the retrieved exercise instead of the given one, and
        that failure is indistinguishable downstream from a retrieval failure.
        """
        replacement = self.queries.get(item_id)
        query = " ".join((replacement or problem).split())[: self.query_characters]
        result = self.retriever.retrieve(query, self.k)

        blocks: list[str] = []
        chunk_ids: list[str] = []
        scores: list[float] = []
        used = 0
        dropped = 0
        for hit in result.hits:
            chunk = getattr(hit, "chunk", None)
            text = getattr(chunk, "text", None) if chunk is not None else None
            if not text:
                # The retriever was built without `attach_chunks`, so the hit
                # carries an id and no text. Counted as dropped rather than
                # skipped quietly: a run configured that way would otherwise
                # produce an empty context and read as "retrieval found nothing".
                dropped += 1
                continue
            if used + len(text) > self.max_context_characters:
                dropped += 1
                continue
            blocks.append(text)
            chunk_ids.append(hit.chunk_id)
            scores.append(float(hit.score))
            used += len(text)

        self._records.append(
            RetrievalRecord(
                item_id=item_id,
                query_characters=len(query),
                query_source="reformulated" if replacement else "statement",
                chunk_ids=tuple(chunk_ids),
                scores=tuple(scores),
                context_characters=used,
                dropped=dropped,
            )
        )
        return frame_context(blocks)

    def solve(
        self,
        problem: str,
        *,
        item_id: str | None = None,
        n_sub_answers: int | None = None,
    ) -> Solution:
        """Retrieve for ``problem``, then hand the augmented text to the inner
        generator.

        A retrieval that returns nothing usable falls through to the bare
        problem rather than raising: the item is then solved exactly as the
        control arm solves it, which is the honest reading --- the retriever
        contributed nothing --- and the record written above says so.
        """
        identifier = item_id or "unknown"
        started = time.perf_counter()
        context = self._context(problem, identifier)
        retrieval_ms = (time.perf_counter() - started) * 1000.0
        solution = self.generator.solve(
            f"{context}{problem}" if context else problem,
            item_id=item_id,
            n_sub_answers=n_sub_answers,
        )
        # The retrieval is part of what this configuration costs, and RQ2
        # compares it with configurations that retrieve differently or not at
        # all. An inner generator that measured nothing stays unmeasured: adding
        # the retrieval to `None` would report a partial latency as the whole.
        if solution.latency_ms is None:
            return solution
        return solution.model_copy(update={"latency_ms": solution.latency_ms + retrieval_ms})

    def _provenance(self) -> Any:
        return describe_component(
            self,
            self._params,
            component="agent",
            config_hash=canonical_hash(dict(self._params)),
        )
