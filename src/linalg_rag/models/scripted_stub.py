"""Scripted stand-ins, so the RQ3 pipeline can be run before a model exists.

**These are not models and produce no evidence.** They exist to answer one
question --- do config, seeding, manifest, verifier, judge, harness and writer fit
together --- which is worth answering before a real backend arrives rather than
discovering the answer through it.

The hazard is obvious and was raised before this was written: a stub that stays
gets mistaken for a baseline, and a results file that exists invites reading. So
four defences, none of which depends on anyone remembering:

* the kind is **`scripted_stub`**, not `fake` or `mock`, and the provenance
  carries ``model_id="scripted-stub-not-a-model"`` --- so every row of every
  result file says what produced it;
* it **refuses to construct** unless the config passes
  ``allow_scripted_stub: true``. It cannot be selected by a typo, and a config
  that uses one says so in the file rather than in someone's memory;
* the smoke experiment writes under a **separate results root**
  (`results/_smoke/`), so a stub run never lands beside a measurement;
* the run manifest carries ``citable: false`` and the reason.

What is scripted is the *shape* of the output, never the mathematics: the
generator emits claims the verifier can actually read, so that what is being
tested is the plumbing rather than a mock's opinion of it.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

from linalg_rag.config import describe_component
from linalg_rag.models.registry import register_component
from linalg_rag.protocols import (
    ChatMessage,
    EmbeddingOutput,
    GenerationParams,
    LLMResponse,
    StepJudgement,
    ToolSpec,
    ValidationReport,
)
from linalg_rag.types import (
    ClaimKind,
    ClaimSyntax,
    ComponentProvenance,
    EvaluationItem,
    FormalClaim,
    Solution,
    SolutionStep,
)

__all__ = [
    "NOT_A_MODEL",
    "ScriptedEmbeddingModel",
    "ScriptedLLMBackend",
    "ScriptedSolutionGenerator",
    "ScriptedValidator",
    "StubNotAllowedError",
]

#: Written into every provenance record these components produce. A reader who
#: sees it in a results file knows the number beside it means nothing.
NOT_A_MODEL = "scripted-stub-not-a-model"


class StubNotAllowedError(RuntimeError):
    """A scripted stub was configured without the explicit opt-in."""


# D32: a stub exists to test the plumbing and must never be selectable by
# accident, so it refuses to build without the caller saying the word.
def _require_opt_in(kind: str, allow_scripted_stub: bool) -> None:
    if not allow_scripted_stub:
        raise StubNotAllowedError(
            f"the {kind!r} component is a scripted stub and produces no evidence. Set "
            "`allow_scripted_stub: true` in its params to use it. The flag exists so a "
            "configuration that runs on stubs says so in the file, rather than being "
            "discovered later from results that looked like measurements."
        )


def _provenance(component: str, params: Mapping[str, Any]) -> ComponentProvenance:
    # Two overrides, and they are why this is not a plain call: four stub
    # classes share one provenance function, so the component is named by stage
    # rather than read off a class.
    return describe_component(
        None,
        params,
        component=component,
        implementation=f"{__name__}.{component}",
        model_id=NOT_A_MODEL,
    )


@register_component("embedding_model", "scripted_stub")
class ScriptedEmbeddingModel:
    """Deterministic vectors that **encode no semantics**. Implements ``EmbeddingModel``.

    Read that first sentence again before using a number that came through here.
    Two paraphrases of one theorem are as far apart under these vectors as a
    theorem and a shopping list: the coordinates are a hash expansion of the
    text, not a model of it. **No retrieval figure produced with this embedder is
    reportable** --- not precision, not recall, not nDCG, not latency.

    It exists for the thing a real embedder cannot give cheaply: an answer to
    "do chunker, embedder, index, agent tool and metrics fit together", on a
    machine with no torch and no network, in milliseconds, with the same vectors
    every run. That is a test of plumbing, and plumbing is what it tests.

    Stdlib only, and deliberately so --- adding numpy here would make the one
    component that must run anywhere depend on the extra that need not be
    installed.
    """

    component_name = "embedding_model"

    def __init__(
        self,
        *,
        allow_scripted_stub: bool = False,
        dimension: int = 32,
    ) -> None:
        _require_opt_in("embedding_model", allow_scripted_stub)
        if dimension < 1:
            raise ValueError("dimension must be at least 1")
        self.model_id = NOT_A_MODEL
        self.model_version: str | None = None
        self.dimension = dimension
        # `allow_scripted_stub` is absent on purpose: the opt-in says how a run
        # was permitted, not what it computed, and putting it in the hash would
        # make two identical configurations hash differently.
        self._params: dict[str, Any] = {"dimension": dimension}

    def _vector(self, text: str) -> tuple[float, ...]:
        """A hash expansion, unit-norm, stable across processes.

        `hashlib` rather than `hash()`: the built-in is salted per process, so a
        stub built on it would return different vectors in a second run and the
        determinism this class exists for would be a coincidence of one process.
        """
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        raw = [
            int.from_bytes(hashlib.sha256(digest + i.to_bytes(2, "big")).digest()[:8], "big")
            for i in range(self.dimension)
        ]
        centred = [value / float(1 << 63) - 1.0 for value in raw]
        norm = math.sqrt(sum(value * value for value in centred))
        if norm == 0.0:  # pragma: no cover - unreachable for sha256 output
            return tuple(0.0 for _ in centred)
        return tuple(value / norm for value in centred)

    def embed_documents(self, texts: Sequence[str]) -> EmbeddingOutput:
        return EmbeddingOutput(
            vectors=tuple(self._vector(text) for text in texts),
            provenance=_provenance("ScriptedEmbeddingModel", self._params),
            # Truncation is reported as zero rather than None because this
            # embedder genuinely reads the whole string: the field says "the
            # backend measured it", and here the measurement is that nothing
            # was cut.
            n_truncated=0,
        )

    def embed_query(self, text: str) -> EmbeddingOutput:
        return self.embed_documents([text])


@register_component("agent", "scripted_stub")
class ScriptedSolutionGenerator:
    """Emits a fixed, *readable* solution. Implements ``SolutionGenerator``.

    The claims are real `CLAIM_JSON` envelopes rather than opaque strings,
    because the point is to exercise the verifier's reading path. A stub that
    emitted nonsense would prove only that the harness survives nonsense.
    """

    def __init__(
        self,
        *,
        allow_scripted_stub: bool = False,
        n_steps: int = 2,
        n_final_claims: int = 1,
    ) -> None:
        _require_opt_in("agent", allow_scripted_stub)
        self.n_steps = n_steps
        self.n_final_claims = n_final_claims
        self._params = {"n_steps": n_steps, "n_final_claims": n_final_claims}

    def _claim(self, claim_id: str, sub_answer: int | None = None) -> FormalClaim:
        payload: dict[str, object] = {
            "kind": ClaimKind.RANK.value,
            "field": "QQ",
            "matrix": [["1", "1"], ["1", "1"]],
            "integer": 1,
        }
        # Declared whenever the stub emits more than one final claim, because
        # that is exactly when the real verifier requires it (D34). A stub that
        # omitted it would model an emission the verifier abstains on, and the
        # smoke run exists to exercise the path a real model will take.
        if sub_answer is not None:
            payload["sub_answer"] = sub_answer
        return FormalClaim(
            claim_id=claim_id,
            kind=ClaimKind.RANK,
            expression=json.dumps(payload),
            syntax=ClaimSyntax.CLAIM_JSON,
        )

    def solve(
        self,
        problem: str,
        *,
        item_id: str | None = None,
        n_sub_answers: int | None = None,
    ) -> Solution:
        identifier = item_id or "unknown"
        steps = tuple(
            SolutionStep(
                step_index=index,
                statement=f"scripted step {index} (not a model's output)",
                claims=tuple(
                    self._claim(
                        f"{identifier}-s{index}-c{claim}",
                        claim if index == self.n_steps - 1 and self.n_final_claims > 1 else None,
                    )
                    for claim in range(self.n_final_claims if index == self.n_steps - 1 else 1)
                ),
                is_final=(index == self.n_steps - 1),
            )
            for index in range(self.n_steps)
        )
        return Solution(
            solution_id=f"scripted-{identifier}",
            item_id=identifier,
            steps=steps,
            provenance=_provenance("ScriptedSolutionGenerator", self._params),
        )


@register_component("validator", "scripted_stub")
class ScriptedValidator:
    """Returns a fixed judgement. Implements ``Validator``.

    ``verdict`` is settable so a smoke run can exercise the judge-versus-CAS
    disagreement cells, which are the ones RQ3 reports and therefore the ones
    whose bookkeeping is worth running end to end.
    """

    def __init__(self, *, allow_scripted_stub: bool = False, verdict: bool | None = True) -> None:
        _require_opt_in("validator", allow_scripted_stub)
        self.verdict = verdict
        self._params = {"verdict": verdict}

    def validate(
        self,
        item: EvaluationItem,
        solution: Solution,
        *,
        problem: str | None = None,
        evidence: Sequence[Any] | None = None,
    ) -> ValidationReport:
        return ValidationReport(
            item_id=item.item_id,
            solution_id=solution.solution_id,
            step_judgements=tuple(
                StepJudgement(step_index=step.step_index, is_sound=self.verdict)
                for step in solution.steps
            ),
            overall_is_sound=self.verdict,
            rationale="scripted stub: this judgement is not a judgement",
            provenance=_provenance("ScriptedValidator", self._params),
        )


@register_component("llm_backend", "scripted_stub")
class ScriptedLLMBackend:
    """Returns a fixed completion. Implements ``LLMBackend``.

    Registered because `ExperimentConfig` refuses an `agent` without an
    `llm_backend`, and that invariant is right: a real agent needs a model, and a
    smoke run that dodged the check would not be exercising the configuration it
    claims to test. So the stub satisfies it rather than bypassing it.

    ``context_window_tokens`` is ``None`` on purpose. RQ4 treats it as a declared
    experimental parameter, and inventing a plausible number here is exactly the
    kind of fabricated constant that ends up inside a reported result.
    """

    def __init__(self, *, allow_scripted_stub: bool = False, reply: str = "") -> None:
        _require_opt_in("llm_backend", allow_scripted_stub)
        self.model_id = NOT_A_MODEL
        self.model_version: str | None = None
        self.context_window_tokens: int | None = None
        self.supports_tool_calls = False
        self.reply = reply or "scripted stub: this text is not a model's output"

    def generate(
        self,
        messages: Sequence[ChatMessage],
        params: GenerationParams,
        *,
        tools: Sequence[ToolSpec] | None = None,
    ) -> LLMResponse:
        return LLMResponse(
            text=self.reply,
            finish_reason="stop",
            provenance=_provenance("ScriptedLLMBackend", {"reply": self.reply}),
        )
