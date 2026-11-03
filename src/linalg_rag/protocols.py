"""Structural interfaces for every pipeline stage.

``typing.Protocol`` rather than abstract base classes: components are selected by
config and must be swappable without inheriting from this package (RQ5 swaps
model backends at fixed architecture; RQ1 swaps chunkers and embedding models).
Structural typing keeps that swap a configuration matter rather than a class
hierarchy matter.

Two constraints shape the signatures:

1. **Every method that produces a measurable output also returns provenance.**
   A retrieval score or a verification outcome that cannot be attributed to a
   component version and config hash cannot enter the thesis, so the interface
   makes it impossible to return one without the other.
2. **``Retriever`` and ``VerificationTool`` are agent-invocable tools**, not
   fixed pipeline positions. Both expose ``tool_spec()`` / ``invoke()`` in
   addition to their typed methods, so an agent can call them zero, one, or many
   times per query. That conditional, repeated invocation is the architectural
   distinction this thesis claims over prior retrieve-then-generate work.

This module also holds the small IO containers that make up the protocol
vocabulary (``ExtractionOutput``, ``LLMResponse``, ...). They live here rather
than in ``types`` because they describe *interfaces*, whereas ``types`` holds the
domain objects that are serialised into results.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from pydantic import Field, model_validator

from linalg_rag.types import (
    Chunk,
    ClaimKind,
    ComponentProvenance,
    EmbeddingVector,
    EvaluationItem,
    ExtractedUnit,
    ExtractionReport,
    FormalClaim,
    FrozenModel,
    Instrument,
    RetrievalResult,
    Solution,
    SolutionStep,
    SourceDocument,
    VerificationResult,
)

if TYPE_CHECKING:
    from linalg_rag.evaluation.aggregation import StratifiedCorrectnessReport

    # Under TYPE_CHECKING only: `protocols` is the contract layer and importing
    # the verification stack at run time would make every consumer of a protocol
    # depend on SymPy, which the optional-extra split exists to avoid.
    from linalg_rag.verification.reference import ReferenceAnswer

__all__ = [
    "AgentInvocable",
    "ChatMessage",
    "Chunker",
    "ChunkingOutput",
    "EmbeddingModel",
    "EmbeddingOutput",
    "Evaluator",
    "ExtractionOutput",
    "Extractor",
    "GenerationParams",
    "IndexReport",
    "LLMBackend",
    "LLMResponse",
    "MessageRole",
    "RequestedToolCall",
    "Retriever",
    "SolutionGenerator",
    "StepJudgement",
    "TokenUsage",
    "ToolResult",
    "ToolSpec",
    "ValidationReport",
    "Validator",
    "VerificationTool",
]


# ---------------------------------------------------------------------------
# Agent tool surface
# ---------------------------------------------------------------------------


class ToolSpec(FrozenModel):
    """Provider-neutral description of a tool the agent may call.

    Deliberately not tied to any vendor's function-calling schema: adapters in
    ``linalg_rag.models`` translate this into whatever wire format a backend
    wants. A vendor-shaped tool schema in the pipeline would reintroduce exactly
    the provider coupling RQ5 forbids.
    """

    name: str
    description: str
    # JSON Schema for the arguments object. JSON Schema is used because every
    # candidate backend already speaks it; it is not a commitment to a provider.
    input_schema: Mapping[str, Any]


class ToolResult(FrozenModel):
    """Result of one agent tool invocation.

    Carries provenance per call, not per session, because the agent may invoke a
    tool repeatedly with different arguments and each invocation is a separately
    reportable event (RQ2 latency accounting, retrieval attribution).
    """

    tool_name: str
    succeeded: bool
    # Model-facing rendering of the result. Kept as an opaque string so the
    # rendering strategy (JSON, prose, chunk excerpts) can change without
    # changing the interface.
    content: str
    payload: Mapping[str, Any] = Field(default_factory=dict)
    error: str | None = None
    latency_ms: float | None = Field(default=None, ge=0.0)
    provenance: ComponentProvenance


@runtime_checkable
class AgentInvocable(Protocol):
    """A component the agent can call as a tool, conditionally and repeatedly.

    Implementations must be safe to invoke any number of times within a single
    query, in any order, with no dependence on call sequence: the agent decides
    when a tool is needed, and a component that only works in a fixed pipeline
    position cannot support that.
    """

    def tool_spec(self) -> ToolSpec:
        """Describe this component as a callable tool."""
        ...

    def invoke(self, arguments: Mapping[str, Any]) -> ToolResult:
        """Execute one tool call. Must not raise on bad arguments.

        Argument errors are returned as ``succeeded=False`` results so the agent
        can recover; raising would abort a trajectory that the agent could have
        repaired itself, and that recovery behaviour is part of what RQ2
        measures.
        """
        ...


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------


class ExtractionOutput(FrozenModel):
    """Extractor output: the character stream, the units over it, and fidelity.

    ``text`` is the canonical character stream; ``ExtractedUnit`` offsets index
    into it. Downstream chunkers therefore all see the same coordinate system,
    which is what makes chunk boundary accounting comparable across strategies
    in RQ1.
    """

    document_id: str
    text: str
    units: tuple[ExtractedUnit, ...]
    report: ExtractionReport
    provenance: ComponentProvenance

    __corpus_derived__ = True


@runtime_checkable
class Extractor(Protocol):
    """PDF (or other rendered source) to a character stream plus inferred units.

    Extraction fidelity is an experimental variable (§3.3) that confounds every
    downstream measurement, which is why the interface returns a report rather
    than only text.
    """

    def extract(self, document: SourceDocument, source_path: Path) -> ExtractionOutput:
        """Extract ``source_path``, whose provenance is described by ``document``."""
        ...


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------


class ChunkingOutput(FrozenModel):
    chunks: tuple[Chunk, ...]
    provenance: ComponentProvenance

    __corpus_derived__ = True


@runtime_checkable
class Chunker(Protocol):
    """Character stream plus units to retrievable chunks.

    The subject of RQ1. Implementations must populate ``contained_units`` and
    ``severed_units`` on every chunk they emit: the boundary damage a strategy
    causes is the measurement, and it cannot be reconstructed afterwards from the
    chunk text alone.
    """

    strategy_name: str

    def chunk(
        self,
        document: SourceDocument,
        text: str,
        units: Sequence[ExtractedUnit],
        *,
        regions: Sequence[tuple[int, int]] | None = None,
    ) -> ChunkingOutput:
        """Chunk one document's character stream.

        ``regions`` restricts where cuts may fall: given a list of half-open
        spans, an implementation windows inside each and emits nothing outside
        them. ``None`` chunks the whole stream.

        It is on the protocol rather than in one implementation because D45
        applies to every chunker --- the fixed-size baseline and the
        structure-aware strategies RQ1 compares it against --- and a rule each
        of them re-implemented is a rule they would eventually disagree about.
        `chunking.regions.indexable_regions` computes the spans.

        **The full stream is still passed and offsets stay absolute.** An
        implementation that sliced the text and chunked the slice would emit
        region-relative offsets, and `classify_units` would then classify
        against the wrong coordinates without raising.
        """
        ...


# ---------------------------------------------------------------------------
# Embedding and retrieval
# ---------------------------------------------------------------------------


class EmbeddingOutput(FrozenModel):
    """Vectors, plus what the model silently did to the text to produce them.

    ``n_truncated`` is the field that keeps RQ1 honest. Sentence embedding models
    cut their input at a fixed token limit **without saying so**, and this corpus
    is notation-dense Italian, where a display matrix costs many tokens and few
    characters. RQ1 sweeps `chunk_size`; if the larger arms exceed the limit,
    what the sweep measures is how much of each chunk was thrown away, and it
    would be reported as a finding about chunking.

    Counted rather than raised on: truncation is a real property of the pair
    (chunk size, model), and RQ1 wants it *reported*, not made unrunnable.

    ``None`` means the backend does not report it, and is not the same as zero
    --- the distinction `recall_at_k` already makes by returning ``None`` rather
    than ``0.0`` for an undefined rate.
    """

    vectors: tuple[EmbeddingVector, ...]
    provenance: ComponentProvenance
    latency_ms: float | None = Field(default=None, ge=0.0)
    n_truncated: int | None = Field(default=None, ge=0)
    max_input_tokens: int | None = Field(default=None, ge=1)


@runtime_checkable
class EmbeddingModel(Protocol):
    """Text to dense vectors.

    RQ1 requires that the chunking ranking survive a change of embedding model,
    so this is an explicit swap point. The corpus is notation-dense while
    embedding models are trained mostly on prose; chunking strategy and embedding
    model are therefore always evaluated jointly, never as marginal effects.
    """

    model_id: str
    model_version: str | None
    dimension: int

    def embed_documents(self, texts: Sequence[str]) -> EmbeddingOutput: ...

    def embed_query(self, text: str) -> EmbeddingOutput: ...


class IndexReport(FrozenModel):
    """Summary of an index build. Counts only, no corpus text."""

    chunks_indexed: int = Field(ge=0)
    dimension: int | None = Field(default=None, ge=1)
    build_seconds: float | None = Field(default=None, ge=0.0)
    provenance: ComponentProvenance


@runtime_checkable
class Retriever(AgentInvocable, Protocol):
    """Dense (or hybrid) retrieval over chunks, callable as an agent tool.

    Both faces are required. ``retrieve`` is the typed face used by the RQ1
    retrieval-metric harness, where queries are issued in a fixed batch;
    ``tool_spec``/``invoke`` is the agent face, where the agent decides whether
    retrieval is needed at all and may reformulate and retry. The same object
    must serve both so the two experiments measure the same retriever.
    """

    def build_index(self, chunks: Sequence[Chunk]) -> IndexReport:
        """Index ``chunks``. Called once per experiment, not per query."""
        ...

    def retrieve(
        self,
        query: str,
        k: int,
        *,
        filters: Mapping[str, Any] | None = None,
    ) -> RetrievalResult:
        """Return the top ``k`` chunks for ``query``, with provenance."""
        ...


# ---------------------------------------------------------------------------
# Model backends
# ---------------------------------------------------------------------------


class MessageRole(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class ChatMessage(FrozenModel):
    """One turn in a provider-neutral conversation."""

    role: MessageRole
    content: str
    tool_call_id: str | None = None  # set when role is TOOL
    name: str | None = None


class GenerationParams(FrozenModel):
    """Decoding parameters, expressed neutrally.

    Every field is optional: backends differ in what they expose, and a backend
    must be free to reject a parameter it cannot honour rather than silently
    ignore it. Whatever is actually applied is echoed back in
    ``LLMResponse.provenance.parameters``, which is what the manifest records.
    """

    temperature: float | None = Field(default=None, ge=0.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    max_output_tokens: int | None = Field(default=None, ge=1)
    stop: tuple[str, ...] = ()
    seed: int | None = None
    extra: Mapping[str, Any] = Field(default_factory=dict)


class TokenUsage(FrozenModel):
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)


class RequestedToolCall(FrozenModel):
    """A tool call the model asked for, before the harness executes it."""

    call_id: str
    tool_name: str
    arguments: Mapping[str, Any] = Field(default_factory=dict)


class LLMResponse(FrozenModel):
    text: str
    tool_calls: tuple[RequestedToolCall, ...] = ()
    finish_reason: str | None = None
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: float | None = Field(default=None, ge=0.0)
    provenance: ComponentProvenance


@runtime_checkable
class LLMBackend(Protocol):
    """A text-generation backend, selected entirely by configuration.

    RQ5 compares open-source and commercial models *at fixed architecture*. That
    comparison is only valid if the pipeline cannot tell which is which, so no
    provider name may appear in pipeline logic, prompts, or branching. Backends
    are registered by an opaque key and constructed from config
    (``linalg_rag.models.registry``).

    ``context_window_tokens`` is part of the interface because RQ4 (RAG vs
    long-context) needs it as an experimental parameter, not as a hidden
    property of whichever model happens to be configured.
    """

    model_id: str
    model_version: str | None
    context_window_tokens: int | None
    supports_tool_calls: bool

    def generate(
        self,
        messages: Sequence[ChatMessage],
        params: GenerationParams,
        *,
        tools: Sequence[ToolSpec] | None = None,
    ) -> LLMResponse:
        """Generate one completion, optionally offering ``tools`` to the model."""
        ...


# ---------------------------------------------------------------------------
# Verification and validation
# ---------------------------------------------------------------------------


@runtime_checkable
class VerificationTool(AgentInvocable, Protocol):
    """Deterministic checking of formalised claims, callable as an agent tool.

    Independence from the generating model is a design requirement: a model that
    confabulates a determinant will also confabulate a check of it, so the
    verifier must be a separate decision procedure. It reports ABSTAINED
    whenever it cannot decide --- ``supported_claim_kinds`` lets the agent (and
    the harness) tell an unsupported claim from a refuted one before invoking.
    """

    supported_claim_kinds: frozenset[ClaimKind]

    def verify(
        self,
        claim: FormalClaim,
        *,
        context: Mapping[str, Any] | None = None,
    ) -> VerificationResult:
        """Decide one claim, or abstain with a stated reason."""
        ...

    def verify_step(self, step: SolutionStep) -> tuple[VerificationResult, ...]:
        """Decide every claim in one step.

        A step, because verification is step-level and never answer-level (D5);
        there is deliberately no ``verify_answer(solution)`` beside this.

        Step-level, not answer-level: a verified sub-result does not entail a
        verified composition.
        """
        ...

    def verify_answer(
        self, step: SolutionStep, references: Sequence[ReferenceAnswer]
    ) -> tuple[VerificationResult, ...]:
        """Check what a final step *asserts* against an item's reference answers.

        A different question from :meth:`verify_step`, which asks whether each
        claim is internally true --- something a claim can be while answering
        what the item never asked. CAS checking presupposes "a reference
        counterpart" (§2.7.3), and this is where the counterpart enters.

        Sub-answers pair by position and a different count is REFUTED (D28).
        """
        ...


class StepJudgement(FrozenModel):
    """One judged step. Judged, not certified --- note the ``instrument`` field."""

    step_index: int = Field(ge=0)
    is_sound: bool | None = None  # None = the judge declined to commit
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    rationale: str | None = None


class ValidationReport(FrozenModel):
    """Output of an LLM-based validator.

    Never sole ground truth. Where it is the only available instrument its output
    is audited against a human-annotated sample and the agreement rate is
    reported alongside it, which is why ``instrument`` is carried explicitly all
    the way into aggregation instead of being inferred at reporting time.
    """

    item_id: str
    solution_id: str
    instrument: Instrument = Instrument.LLM_JUDGE
    step_judgements: tuple[StepJudgement, ...] = ()
    overall_is_sound: bool | None = None
    rationale: str | None = None
    #: What this judgement cost. The backend measures both and the report used
    #: to drop them, which left the judge's token spend and latency recorded
    #: nowhere --- RQ2 asks what a configuration costs in latency, and an
    #: instrument that answers no such question cannot contribute to it.
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: float | None = Field(default=None, ge=0.0)
    provenance: ComponentProvenance
    #: The model's reply, verbatim, when the judge refused it as malformed and
    #: abstained. `None` on every judgement that was read, and where no reply
    #: came back. An abstention names its reason but, without the text it was
    #: refused on, nobody can tell whether the model broke the format or the
    #: parser was too strict: the runs of September 2026 abstained on 7 to 17%
    #: of the items with "a `steps` entry is not an object" and kept no reply
    #: (D133).
    raw_reply: str | None = None

    @model_validator(mode="after")
    def _check_step_indices_are_unique(self) -> ValidationReport:
        """One judgement per step, or the report is malformed.

        Consumers index the judgements by ``step_index``
        (``benchmarks._evaluate_umath_item``), and a dict built from a sequence
        with a repeated key keeps only the last entry: a judgement that flagged
        a step as unsound was silently erased by a later one on the same index
        --- the same overwrite that once erased a REFUTED claim.
        """
        indices = [j.step_index for j in self.step_judgements]
        duplicated = sorted({i for i in indices if indices.count(i) > 1})
        if duplicated:
            raise ValueError(
                f"step_judgements carries more than one judgement for steps {duplicated}; "
                "indexing by step would silently keep only the last one"
            )
        return self


@runtime_checkable
class SolutionGenerator(Protocol):
    """Problem text in, step-structured ``Solution`` out.

    The seam the agent plugs into. Everything the evaluation harnesses need from
    the agentic system is behind this one method, so a benchmark run does not
    depend on how the agent decided to retrieve or verify --- only on the
    solution and the trace it produced.

    Implementations register under the ``agent`` stage. The returned ``Solution``
    must carry its own ``ComponentProvenance``, and its ``steps`` must be
    individually verifiable: a single-step solution holding only a final answer
    defeats the step-level measurement RQ3 exists to make.
    """

    def solve(
        self,
        problem: str,
        *,
        item_id: str | None = None,
        n_sub_answers: int | None = None,
    ) -> Solution:
        """Solve one problem statement.

        ``n_sub_answers`` is how many distinct questions the item asks, which
        the harness knows from the item's references. It is **a fact about the
        question, not about the answer**: the problem text already states how
        many things it wants, and passing the count leaks nothing a solver was
        not given.

        It exists because a final step that answers three sub-questions has to
        emit three claims, each declaring which one it answers (D34) --- and a
        generator with no idea how many were asked can only emit one, which
        makes the whole item's answer check abstain. `None` means the harness
        cannot say, and an implementation must then behave as it would for a
        single question.
        """
        ...


@runtime_checkable
class Validator(Protocol):
    """Judgement of what the CAS cannot reach (the NOT-verifiable stratum).

    Covers general proofs, statements quantified over arbitrary n, and
    conceptual explanation --- the material of RQ3's "what fraction of errors
    falls outside symbolic reach".
    """

    def validate(
        self,
        item: EvaluationItem,
        solution: Solution,
        *,
        problem: str | None = None,
        evidence: Sequence[Chunk] | None = None,
    ) -> ValidationReport:
        """Judge one solution.

        ``problem`` is the statement text. It is passed rather than resolved
        here because `EvaluationItem` holds a `ContentRef`, not text, and the
        harness has already resolved it to hand to the generator --- a validator
        that re-read it would need a content root and could read a *different*
        item than the one that was solved. A judge given `None` is judging a
        derivation without the question it answers, which is a weaker
        instrument; implementations say so rather than pretending otherwise.

        ``evidence`` is what retrieval supplied to the agent (D46). It is
        context for what the solution had available, never a standard of
        correctness.
        """
        ...


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@runtime_checkable
class Evaluator(Protocol):
    """Turns solutions plus verification/validation evidence into a report.

    The return type is stratified by construction: there is no interface here
    that can produce a single cross-stratum correctness number.
    """

    def evaluate(
        self,
        items: Sequence[EvaluationItem],
        solutions: Sequence[Solution],
        *,
        verifications: Mapping[str, Sequence[VerificationResult]] | None = None,
        validations: Mapping[str, ValidationReport] | None = None,
    ) -> StratifiedCorrectnessReport: ...
