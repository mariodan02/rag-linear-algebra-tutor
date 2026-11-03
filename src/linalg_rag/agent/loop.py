"""The verify-and-regenerate loop of RQ2 (D114, D117, D118).

**What it adds to the control arm is one thing: a way back.** The control
generates a solution, the CAS checks every step, and the verdicts are reported.
Here the verdicts are also *read*: a refuted step sends the solution back to be
rewritten from that step, a claim the CAS could not read sends that one step back
to be formalised again, and anything else ends the loop. Everything the loop
calls --- the generator, the verifier --- is the control arm's own component, so
a difference between the two arms is a difference the loop made.

**The rule is declared, not chosen by the model** (D117). The model decides what
to search for; it does not decide whether its work is checked or what happens
after a verdict. :func:`plan_repair` is that rule, a pure function of the
verdicts, so it can be tested case by case and read in the thesis as it is.

**What goes back to the model never carries the correct value** (D114). The
verifier often knows it --- a refutation's `detail` reads "they are ['0']" ---
and a regeneration that copied it would be a correction made by SymPy, which RQ2
would then credit to the loop. So :func:`refuted_note` is not handed the verdict
at all, only the step and the claims the model itself wrote, and the note
template has no slot a verdict could fill (:class:`LoopNotes` refuses one).

**Every pass is an attempt, and every attempt is kept** (D117, D118). The last is
what the loop returns; the others are what make one run answer the question for
every lower cap, because the loop's stopping depends only on the trajectory: the
result at cap *c* is attempt ``min(c, last)`` of this same run. That is also why
an attempt's `Solution` carries the **cumulative** cost up to itself --- it is
then exactly what a run capped there would have reported.

**Not here yet**: the search turn, where the model asks for retrieval. It comes
next, in front of each pass that writes steps; the loop below is complete
without it and is the configuration that has nothing to search.
"""

from __future__ import annotations

import hashlib
import string
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import yaml
from pydantic import Field, field_validator, model_validator

from linalg_rag.agent.search import SearchRecord, SearchTurn
from linalg_rag.agent.verify_turn import VerifyRecord, VerifyTurn
from linalg_rag.config import canonical_hash, describe_component
from linalg_rag.protocols import SolutionGenerator, VerificationTool
from linalg_rag.types import (
    AbstentionReason,
    ComponentProvenance,
    FormalClaim,
    FrozenModel,
    Solution,
    SolutionStep,
    ToolCall,
    VerificationOutcome,
    VerificationResult,
)

__all__ = [
    "CAP_PLACEHOLDER",
    "IMPLEMENTED_RULES",
    "REPAIRABLE",
    "VERIFICATION_MODES",
    "Attempt",
    "ChoosingGenerator",
    "DraftNotesError",
    "LoopNotes",
    "LoopRules",
    "LoopRun",
    "Plan",
    "RepairableGenerator",
    "StopReason",
    "VerifyRegenerateLoop",
    "load_loop_notes",
    "plan_repair",
    "refuted_note",
    "unreadable_note",
]

DEFAULT_LOOP_NOTES = Path("prompts/agent/loop_notes.yaml")

#: The abstentions a second writing can cure: the CAS could not *read* the claim,
#: which is a defect in how it was written and not in the mathematics (D114).
#: Every other reason --- undecidable, a timeout, a step with no claim --- is left
#: alone, because rewriting a correct step until it becomes checkable invites the
#: one failure worse than an abstention: a claim of the wrong kind, which the CAS
#: refutes although the step was true.
REPAIRABLE: frozenset[AbstentionReason] = frozenset(
    {AbstentionReason.UNPARSEABLE, AbstentionReason.UNSUPPORTED_CLAIM_KIND}
)

#: What each note may name. `refuted` gets no `detail`: that is where a
#: refutation's correct value lives, and a template that cannot ask for it is a
#: stronger guarantee than a composer that promises not to pass it.
_REFUTED_FIELDS = frozenset({"step_number", "statement", "claim"})
_UNREADABLE_FIELDS = _REFUTED_FIELDS | {"reason", "detail"}
_DRAFT = "draft"


class DraftNotesError(RuntimeError):
    """A draft notes file was loaded without the explicit opt-in (as for prompts)."""


# ---------------------------------------------------------------------------
# The notes: what the loop says to the model after a verdict
# ---------------------------------------------------------------------------


class LoopNotes(FrozenModel):
    """The two note templates, versioned like every other prompt."""

    version: int
    provenance: str
    language: str
    refuted: str
    unreadable: str

    @field_validator("provenance")
    @classmethod
    def _known_provenance(cls, value: str) -> str:
        if value != _DRAFT:
            raise ValueError(
                f"provenance {value!r} is not one this repository knows ({_DRAFT!r}); "
                "an undeclared value would load without the opt-in and read as validated"
            )
        return value

    @model_validator(mode="after")
    def _only_the_slots_each_note_may_fill(self) -> LoopNotes:
        for name, template, allowed in (
            ("refuted", self.refuted, _REFUTED_FIELDS),
            ("unreadable", self.unreadable, _UNREADABLE_FIELDS),
        ):
            used = {field for _, field, _, _ in string.Formatter().parse(template) if field}
            if not used <= allowed:
                raise ValueError(
                    f"the {name!r} note names {sorted(used - allowed)}, which it may not. "
                    f"Allowed: {sorted(allowed)}. A `refuted` note with a slot for the "
                    "verifier's detail could carry the correct value back to the model (D114)."
                )
        return self

    @property
    def is_draft(self) -> bool:
        return self.provenance == _DRAFT


def load_loop_notes(
    path: Path | str = DEFAULT_LOOP_NOTES, *, allow_draft: bool = False
) -> tuple[LoopNotes, str]:
    """The notes and the sha256 of the file they came from, refusing a draft unless asked."""
    raw_bytes = Path(path).read_bytes()
    raw = yaml.safe_load(raw_bytes.decode("utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"{path}: expected a mapping at the top level")
    notes = LoopNotes.model_validate(raw)
    if notes.is_draft and not allow_draft:
        raise DraftNotesError(
            f"{path} declares provenance: {_DRAFT}. Pass allow_draft=True to use it; the "
            "flag puts that fact in the calling configuration."
        )
    return notes, hashlib.sha256(raw_bytes).hexdigest()


def refuted_note(notes: LoopNotes, step: SolutionStep, claims: Sequence[FormalClaim]) -> str:
    """The note for a refuted step: which step, and what the model itself had claimed.

    Deliberately not handed a `VerificationResult`. What a refutation knows
    beyond "false" is mostly the right answer, and a function that never
    receives it cannot pass it on.
    """
    return notes.refuted.format(
        step_number=step.step_index + 1,
        statement=step.statement,
        claim="; ".join(claim.expression for claim in claims),
    ).strip()


def unreadable_note(notes: LoopNotes, step: SolutionStep, verdict: VerificationResult) -> str:
    """The note for a claim the CAS could not read, with the reason it gave.

    Refuses any verdict that is not a repairable abstention: this is the one
    composer that is handed a verdict, so it is where a refutation must not be
    able to enter.
    """
    if verdict.outcome is not VerificationOutcome.ABSTAINED or (
        verdict.abstention_reason not in REPAIRABLE
    ):
        raise ValueError(
            f"an unreadable-claim note needs a repairable abstention, got "
            f"{verdict.outcome.value} ({verdict.abstention_reason})"
        )
    assert verdict.abstention_reason is not None  # narrowed by REPAIRABLE
    claim = next((c for c in step.claims if c.claim_id == verdict.claim_id), None)
    return notes.unreadable.format(
        step_number=step.step_index + 1,
        statement=step.statement,
        claim=claim.expression if claim is not None else "",
        reason=verdict.abstention_reason.value,
        detail=verdict.detail or "",
    ).strip()


# ---------------------------------------------------------------------------
# What the config says, checked against what this code does
# ---------------------------------------------------------------------------

#: `extras.agent_loop` as this code implements it (D114, D117, D118). The config
#: states the rules in words and the code enforces them; a run is refused when the
#: two disagree, so a results file can never describe a loop that did not run.
IMPLEMENTED_RULES: Mapping[str, Any] = {
    "retrieval_policy": {
        "decided_by": "agent",
        "query": "agent_written",
        "available": "every_turn",
        "protocol": "json_action",
        "context_characters_scope": "per_pass_total",
    },
    "regenerate_on": {
        "refuted": "regenerate_from_step",
        "regenerate_from": "earliest_refuted_step",
        "reformalisations_per_step": 1,
        "attempt_unit": "pass",
        "abstained_reformalise": sorted(reason.value for reason in REPAIRABLE),
        "no_action": ["undecidable", "timeout", "no_formal_claim", "missing_reference", "error"],
    },
    "diagnosis": {
        "step_index": True,
        "claim": True,
        "outcome": True,
        "refutation_detail": "withheld",
        "reformalise_detail": "passed",
    },
    "termination": {
        "stop_when": "nothing_triggers_regeneration",
        "agent_declared_done": "not_sufficient",
        "returned_attempt": "last",
    },
    "max_calls_total": "derived_from_caps",
    "record_stop_reason": True,
}

#: Who decides which steps the CAS checks: the loop, every step of every pass
#: (D117), or the agent, step by step (D120). The two agentic arms of RQ2 differ
#: in this value and in nothing else.
VERIFICATION_MODES = ("every_pass_by_loop", "agent_chosen")

#: The two values the probe fixes (D117). Until it has, they read this.
CAP_PLACEHOLDER = "TODO_AFTER_PROBE"
_CAP_KEYS = ("max_regenerations", "max_calls_per_tool")
_ARM_KEYS = ("verification",)
#: The output cap of the search and verify turns (D122). Declared, never
#: inherited from the generator's: an action is a few dozen tokens, and a turn
#: that reused the generator's 16,384 ran away for two minutes per call.
_TURN_KEYS = ("turn_max_output_tokens",)


def _plain(value: Any) -> Any:
    """Mappings to dicts and sequences to lists, so YAML and code compare as data."""
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    return value


def _regeneration_cap(value: Any) -> int | None:
    """`max_regenerations`: an integer, or `None` while the probe has not fixed it."""
    if value == CAP_PLACEHOLDER:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"`max_regenerations` must be an integer or {CAP_PLACEHOLDER!r}, got {value!r}"
        )
    return value


def _turn_cap(value: Any) -> int:
    """`turn_max_output_tokens`: a positive integer, and required.

    A config without it would let the turns fall back to the generator's cap,
    which is the defect D122 records; so its absence is refused, not defaulted.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(
            "`agent_loop.turn_max_output_tokens` must be a positive integer: the search and "
            f"verify turns need their own output cap (D122), got {value!r}"
        )
    return value


def _search_cap(value: Any, search_tool: str) -> int | None:
    """`max_calls_per_tool`: `{<search tool>: searches per pass}`, or `None` before the probe."""
    if value == CAP_PLACEHOLDER:
        return None
    if isinstance(value, Mapping) and set(value) == {search_tool}:
        searches = value[search_tool]
        if not isinstance(searches, bool) and isinstance(searches, int):
            return searches
    raise ValueError(
        f"`max_calls_per_tool` must be {CAP_PLACEHOLDER!r} or "
        f"{{{search_tool}: <searches per pass>}}, got {value!r}"
    )


class LoopRules(FrozenModel):
    """The caps, read from a config whose rules match this code.

    `None` means the probe has not fixed the cap yet. A scored run refuses to
    start on a `None`; the probe supplies its caps from the command line.
    """

    max_regenerations: int | None = Field(default=None, ge=0)
    max_searches: int | None = Field(default=None, ge=0)
    verification: str = "every_pass_by_loop"
    #: Output cap of the search and verify turns (D122).
    turn_max_output_tokens: int | None = Field(default=None, gt=0)

    @property
    def caps_known(self) -> bool:
        return self.max_regenerations is not None and self.max_searches is not None

    @classmethod
    def from_extras(cls, extras: Mapping[str, Any], *, search_tool: str) -> LoopRules:
        block = extras.get("agent_loop")
        if not isinstance(block, Mapping):
            raise ValueError("the config declares no `extras.agent_loop`: nothing says what to run")
        declared = _plain(block)
        known = {*IMPLEMENTED_RULES, *_CAP_KEYS, *_ARM_KEYS, *_TURN_KEYS}
        unknown = sorted(set(declared) - known)
        if unknown:
            raise ValueError(f"`agent_loop` names rules this code does not implement: {unknown}")
        for key, expected in IMPLEMENTED_RULES.items():
            if declared.get(key) != _plain(expected):
                raise ValueError(
                    f"`agent_loop.{key}` says {declared.get(key)!r}, and this code implements "
                    f"{_plain(expected)!r}. A run under a config that describes another loop "
                    "would report figures about a loop that never ran."
                )
        verification = declared.get("verification")
        if verification not in VERIFICATION_MODES:
            raise ValueError(
                f"`agent_loop.verification` says {verification!r}; this code implements "
                f"{list(VERIFICATION_MODES)} (D117, D120)"
            )
        return cls(
            max_regenerations=_regeneration_cap(declared.get("max_regenerations")),
            max_searches=_search_cap(declared.get("max_calls_per_tool"), search_tool),
            verification=verification,
            turn_max_output_tokens=_turn_cap(declared.get("turn_max_output_tokens")),
        )


# ---------------------------------------------------------------------------
# The rule: what to do after a pass
# ---------------------------------------------------------------------------

Verdicts = Mapping[int, Sequence[VerificationResult]]


class Plan(FrozenModel):
    """What the next pass does. Empty means the loop stops: nothing to repair."""

    reformalise: tuple[int, ...] = ()
    rewrite_from: int | None = None

    @property
    def is_empty(self) -> bool:
        return not self.reformalise and self.rewrite_from is None


def _refuted(verdicts: Verdicts, step: SolutionStep) -> list[VerificationResult]:
    return [
        v for v in verdicts.get(step.step_index, ()) if v.outcome is VerificationOutcome.REFUTED
    ]


def _repairable(verdicts: Verdicts, step: SolutionStep) -> VerificationResult | None:
    return next(
        (
            v
            for v in verdicts.get(step.step_index, ())
            if v.outcome is VerificationOutcome.ABSTAINED and v.abstention_reason in REPAIRABLE
        ),
        None,
    )


def plan_repair(
    solution: Solution, verdicts: Verdicts, reformalised: frozenset[tuple[int, str]] = frozenset()
) -> Plan:
    """The declared rule of D114 and D118, as a pure function of one pass's verdicts.

    - The **first** refuted step is rewritten, with everything after it: those
      steps depended on it, so repairing a later one would leave the error in
      place upstream.
    - Steps whose claim the CAS could not read are formalised again --- only the
      ones **before** the first refuted step, since the rest are about to be
      rewritten anyway.
    - A step is formalised again **at most once**, keyed by its position *and*
      its text: a step rewritten at the same position is a different step. If a
      second writing still cannot be read, the model does not know that syntax,
      and a third try would spend the budget on a writing defect.
    - Nothing else triggers anything: an undecidable claim, a timeout, a step
      with no claim, a verifier error.
    """
    refuted = [step.step_index for step in solution.steps if _refuted(verdicts, step)]
    first = min(refuted) if refuted else None
    again = tuple(
        step.step_index
        for step in solution.steps
        if (first is None or step.step_index < first)
        and _repairable(verdicts, step) is not None
        and (step.step_index, step.statement) not in reformalised
    )
    return Plan(reformalise=again, rewrite_from=first)


# ---------------------------------------------------------------------------
# What the loop records
# ---------------------------------------------------------------------------


class StopReason(StrEnum):
    """Why the loop ended. Recorded per item, so a cap that binds is visible."""

    NOTHING_TRIGGERS = "nothing_triggers"
    CAP_REACHED = "cap_reached"
    GENERATION_ERROR = "generation_error"


class Attempt(FrozenModel):
    """One pass: the solution it left, the verdicts the loop acted on, what it cost.

    `solution` carries the **cumulative** cost up to this attempt, so that its
    row reads as the system capped here. `pass_*` is what this pass alone cost.
    """

    index: int = Field(ge=0)
    solution: Solution
    #: Keyed by step index, as `collate_verdicts` reads them (D118 §5): scoring
    #: an attempt uses these, never a second reading of the CAS.
    verdicts: Mapping[int, tuple[VerificationResult, ...]]
    reformalised_steps: tuple[int, ...] = ()
    rewritten_from: int | None = None
    #: Every note sent to the model in this pass, kept so an audit can check
    #: what the model was told --- and that no correct value was among it.
    notes: tuple[str, ...] = ()
    pass_latency_ms: float = Field(ge=0.0)
    pass_prompt_tokens: int | None = None
    pass_completion_tokens: int | None = None
    #: This pass's search turn, or `None`: no searcher, or a pass that only
    #: re-formalised (phase B sees no context, in this arm or the control).
    search: SearchRecord | None = None
    #: The chunks phase A saw for the latest text of this solution --- carried
    #: unchanged through a pass that only re-formalised. Ids, never text.
    context_chunk_ids: tuple[str, ...] = ()
    #: This pass's verify turn, in the arm where the agent chooses (D120).
    verify: VerifyRecord | None = None
    #: Steps of this solution never sent to phase B, because the agent did not
    #: choose them. Always empty where the loop verifies every step. The RQ2
    #: runner formalises and checks these afterwards, for the score only.
    unexamined_steps: tuple[int, ...] = ()

    @property
    def coverage(self) -> float | None:
        """Share of steps that produce a claim at all (D114): the CAS's reach."""
        steps = self.solution.steps
        return sum(1 for step in steps if step.claims) / len(steps) if steps else None


class LoopRun(FrozenModel):
    """One item's trajectory, from the first solution to the one returned."""

    item_id: str
    attempts: tuple[Attempt, ...] = Field(min_length=1)
    stop_reason: StopReason
    #: Set only when a repair pass failed: its error, and what it had spent
    #: before failing (known or `None`, never a partial sum, D7).
    failure: str | None = None
    failed_prompt_tokens: int | None = None
    failed_completion_tokens: int | None = None
    failed_latency_ms: float | None = None

    @property
    def final(self) -> Attempt:
        return self.attempts[-1]


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------


@runtime_checkable
class RepairableGenerator(SolutionGenerator, Protocol):
    """A generator the loop can send back: the two operations of D118."""

    def reformalise_step(
        self, solution: Solution, step_index: int, note: str, *, n_sub_answers: int | None = None
    ) -> Solution: ...

    def rewrite_from(
        self,
        problem: str,
        solution: Solution,
        step_index: int,
        note: str,
        *,
        n_sub_answers: int | None = None,
    ) -> Solution: ...


@runtime_checkable
class ChoosingGenerator(RepairableGenerator, Protocol):
    """What the arm in which the agent chooses what to verify also needs (D120)."""

    def write_steps(
        self, problem: str, *, item_id: str | None = None, n_sub_answers: int | None = None
    ) -> Solution: ...

    def formalise_steps(
        self, solution: Solution, step_indices: Sequence[int], *, n_sub_answers: int | None = None
    ) -> Solution: ...

    def rewrite_from(
        self,
        problem: str,
        solution: Solution,
        step_index: int,
        note: str,
        *,
        n_sub_answers: int | None = None,
        formalise: bool = True,
    ) -> Solution: ...


def _sum(values: Sequence[int | None]) -> int | None:
    """Known or `None`, never a partial total (D7)."""
    total = 0
    for value in values:
        if value is None:
            return None
        total += value
    return total


@dataclass
class _Pass:
    """What one pass has done so far: its operations, its turns, what it said."""

    started: float
    ops: list[Solution] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    search: SearchRecord | None = None
    verify: VerifyRecord | None = None
    calls: tuple[ToolCall, ...] = ()
    context_ids: tuple[str, ...] = ()

    def spent(self, attribute: str) -> list[int | None]:
        """One entry per model call-set this pass paid for: operations and turns."""
        turns: list[SearchRecord | VerifyRecord] = [
            t for t in (self.search, self.verify) if t is not None
        ]
        return [
            *(getattr(op, attribute) for op in self.ops),
            *(getattr(t, attribute) for t in turns),
        ]


def _charge(exc: BaseException, done: _Pass) -> None:
    """Add a first pass's turns to its failing exception's spend (D7).

    The harness reads a failed generation's cost off the exception. Without
    this, an item whose phase A failed after a search would be recorded as
    having cost only phase A --- the turn's tokens silently dropped. Known or
    `None`: an exception carrying no cost of its own stays at `None`.
    """
    turns = [t for t in (done.search, done.verify) if t is not None]
    if not turns:
        return
    for attribute in ("prompt_tokens", "completion_tokens"):
        total = _sum([getattr(exc, attribute, None), *(getattr(t, attribute) for t in turns)])
        try:
            setattr(exc, attribute, total)
        except AttributeError:  # pragma: no cover - an exception that refuses attributes
            return


def _failed_run(identifier: str, exc: BaseException, done: _Pass, current: Attempt) -> LoopRun:
    """The run as it stands when a repair pass fails, with what the pass had spent.

    Known or `None`, never a partial sum (D7): the operations that completed, the
    turns that ran, and whatever the exception says it spent itself.
    """
    return LoopRun(
        item_id=identifier,
        attempts=(current,),
        stop_reason=StopReason.GENERATION_ERROR,
        failure=f"{type(exc).__name__}: {exc}",
        failed_prompt_tokens=_sum(
            [*done.spent("prompt_tokens"), getattr(exc, "prompt_tokens", None)]
        ),
        failed_completion_tokens=_sum(
            [*done.spent("completion_tokens"), getattr(exc, "completion_tokens", None)]
        ),
        failed_latency_ms=(time.perf_counter() - done.started) * 1000.0,
    )


def _key(step: SolutionStep) -> tuple[int, str]:
    """A step by position and text: a step rewritten at the same place is another step."""
    return (step.step_index, step.statement)


class VerifyRegenerateLoop:
    """Implements ``SolutionGenerator`` by generating, verifying, and repairing.

    Wraps the control arm's generator rather than extending it (D118), so the
    harness treats it as any other generator: `solve` returns the last attempt's
    solution, and `runs` keeps every trajectory for the RQ2 runner to score
    attempt by attempt.

    **Two agentic arms, one class** (D120). Without `verify_turn` the loop
    verifies every step of every pass (D117). With it, after each pass that
    writes steps the model chooses which steps to send to the verifier; the
    others stay unexamined inside the loop, and the runner checks them later
    for the measurement. Everything else --- the rule, the notes, the search
    turn, the caps --- is the same code in both.
    """

    component_name = "agent"

    def __init__(
        self,
        *,
        generator: RepairableGenerator,
        verifier: VerificationTool,
        notes: LoopNotes,
        notes_sha256: str,
        max_regenerations: int,
        searcher: SearchTurn | None = None,
        verify_turn: VerifyTurn | None = None,
    ) -> None:
        if max_regenerations < 0:
            raise ValueError(f"max_regenerations must be >= 0, got {max_regenerations}")
        if verify_turn is not None and not isinstance(generator, ChoosingGenerator):
            raise TypeError(
                "a verify turn needs a generator that can write steps without claims and "
                "formalise the chosen ones (`write_steps`, `formalise_steps`)"
            )
        self.generator = generator
        self.verifier = verifier
        self.notes = notes
        self.max_regenerations = max_regenerations
        self.searcher = searcher
        self.verify_turn = verify_turn
        self._runs: list[LoopRun] = []
        self._params: dict[str, Any] = {
            "max_regenerations": max_regenerations,
            "notes_version": notes.version,
            "notes_sha256": notes_sha256,
            "repairable": sorted(reason.value for reason in REPAIRABLE),
            "rewrite_from": "earliest_refuted_step",
            "reformalisations_per_step": 1,
            "verification": "agent_chosen" if verify_turn is not None else "every_pass_by_loop",
            # `None` is the configuration with nothing to search; RQ2's arm has one.
            "search": dict(searcher.parameters) if searcher is not None else None,
            "verify_turn": dict(verify_turn.parameters) if verify_turn is not None else None,
        }

    @property
    def runs(self) -> Sequence[LoopRun]:
        return tuple(self._runs)

    @property
    def _chooser(self) -> ChoosingGenerator:
        assert isinstance(self.generator, ChoosingGenerator)  # checked at construction
        return self.generator

    def solve(
        self, problem: str, *, item_id: str | None = None, n_sub_answers: int | None = None
    ) -> Solution:
        run = self.run(problem, item_id=item_id, n_sub_answers=n_sub_answers)
        self._runs.append(run)
        return run.final.solution

    def run(
        self, problem: str, *, item_id: str | None = None, n_sub_answers: int | None = None
    ) -> LoopRun:
        """One item's whole trajectory: a first pass, then repairs until nothing triggers.

        A failure of the *first* pass propagates, exactly as in the control arm:
        there is no solution to return, and the harness records the item as not
        scored with its spend --- the turns' included. A failure in a *repair*
        pass does not: the item keeps the last attempt that succeeded, and the
        failure is recorded as the reason the loop stopped.

        `problem` is the bare statement. The search turn reads it as the task;
        phase A receives the gathered context framed in front of it, exactly as
        the control arm frames its own (`frame_context`).
        """
        identifier = item_id or "unknown"
        examined: set[tuple[int, str]] = set()
        attempts = [self._first_attempt(problem, item_id, identifier, n_sub_answers, examined)]
        reformalised: set[tuple[int, str]] = set()
        while True:
            current = attempts[-1]
            plan = plan_repair(current.solution, current.verdicts, frozenset(reformalised))
            # Checked before the cap, so a cap that did not bind is never
            # reported as having been reached.
            if plan.is_empty or current.index >= self.max_regenerations:
                stop = StopReason.NOTHING_TRIGGERS if plan.is_empty else StopReason.CAP_REACHED
                return LoopRun(item_id=identifier, attempts=tuple(attempts), stop_reason=stop)
            outcome = self._repair_pass(
                current, plan, problem, identifier, n_sub_answers, reformalised, examined
            )
            if isinstance(outcome, LoopRun):
                return outcome.model_copy(update={"attempts": tuple(attempts)})
            attempts.append(outcome)

    def _first_attempt(
        self,
        problem: str,
        item_id: str | None,
        identifier: str,
        n_sub_answers: int | None,
        examined: set[tuple[int, str]],
    ) -> Attempt:
        """Search if there is a searcher, write, choose if the agent chooses, verify."""
        done = _Pass(started=time.perf_counter())
        context = ""
        try:
            if self.searcher is not None:
                gathered = self.searcher.gather(problem)
                done.search, context, done.calls = gathered.record, gathered.context, gathered.calls
                done.context_ids = gathered.record.chunk_ids
            if self.verify_turn is None:
                first = self.generator.solve(
                    context + problem, item_id=item_id, n_sub_answers=n_sub_answers
                )
            else:
                first = self._chooser.write_steps(
                    context + problem, item_id=item_id, n_sub_answers=n_sub_answers
                )
            done.ops.append(first)
            first = self._choose(problem, first, done, examined, n_sub_answers)
        except Exception as exc:
            _charge(exc, done)
            raise
        return self._attempt(
            0, identifier, first, self._verify(first, None, {}), done, None, None, examined
        )

    def _choose(
        self,
        problem: str,
        solution: Solution,
        done: _Pass,
        examined: set[tuple[int, str]],
        n_sub_answers: int | None,
    ) -> Solution:
        """In the arm where the agent chooses: ask it, and formalise what it chose.

        A no-op where the loop verifies every step: there, every step written
        has already been through phase B.
        """
        if self.verify_turn is None:
            return solution
        checked = {s.step_index for s in solution.steps if _key(s) in examined}
        done.verify = self.verify_turn.choose(problem, solution, checked)
        if not done.verify.chosen:
            return solution
        formalised = self._chooser.formalise_steps(
            solution, done.verify.chosen, n_sub_answers=n_sub_answers
        )
        done.ops.append(formalised)
        examined.update(_key(solution.steps[i]) for i in done.verify.chosen)
        return formalised

    def _repair_pass(
        self,
        current: Attempt,
        plan: Plan,
        problem: str,
        identifier: str,
        n_sub_answers: int | None,
        reformalised: set[tuple[int, str]],
        examined: set[tuple[int, str]],
    ) -> Attempt | LoopRun:
        """One repair pass under `plan`: the next attempt, or the run that failed.

        A `LoopRun` coming back from here carries the failure and its spend; its
        `attempts` are filled in by `run`, which holds them.
        """
        done = _Pass(started=time.perf_counter(), context_ids=current.context_chunk_ids)
        solution = current.solution
        try:
            for index in plan.reformalise:
                step = solution.steps[index]
                verdict = _repairable(current.verdicts, step)
                assert verdict is not None  # `plan_repair` chose it for this
                note = unreadable_note(self.notes, step, verdict)
                done.notes.append(note)
                solution = self.generator.reformalise_step(
                    solution, index, note, n_sub_answers=n_sub_answers
                )
                done.ops.append(solution)
                reformalised.add(_key(step))
            if plan.rewrite_from is not None:
                solution = self._rewrite(
                    current, solution, plan.rewrite_from, problem, done, n_sub_answers
                )
                solution = self._choose(problem, solution, done, examined, n_sub_answers)
        # Broad on purpose: a backend that times out mid-repair must cost this
        # item its later attempts, not the run its other items.
        except Exception as exc:
            return _failed_run(identifier, exc, done, current)
        verdicts = self._verify(solution, current.solution, current.verdicts)
        return self._attempt(
            current.index + 1, identifier, solution, verdicts, done, current, plan, examined
        )

    def _rewrite(
        self,
        current: Attempt,
        solution: Solution,
        step_index: int,
        problem: str,
        done: _Pass,
        n_sub_answers: int | None,
    ) -> Solution:
        """Note the refuted step, search again if there is a searcher, rewrite from it."""
        step = solution.steps[step_index]
        refuted_ids = {v.claim_id for v in _refuted(current.verdicts, step)}
        note = refuted_note(self.notes, step, [c for c in step.claims if c.claim_id in refuted_ids])
        done.notes.append(note)
        context = ""
        if self.searcher is not None:
            # The model may search again, now that it knows which step failed,
            # starting from what it had already found.
            gathered = self.searcher.gather(problem, note=note, carried=current.context_chunk_ids)
            done.search, context, done.calls = gathered.record, gathered.context, gathered.calls
            done.context_ids = gathered.record.chunk_ids
        if self.verify_turn is None:
            rewritten = self.generator.rewrite_from(
                context + problem, solution, step_index, note, n_sub_answers=n_sub_answers
            )
        else:
            # The new steps are left without claims: the agent chooses next.
            rewritten = self._chooser.rewrite_from(
                context + problem,
                solution,
                step_index,
                note,
                n_sub_answers=n_sub_answers,
                formalise=False,
            )
        done.ops.append(rewritten)
        return rewritten

    # -- internals ---------------------------------------------------------

    def _verify(
        self, solution: Solution, previous: Solution | None, previous_verdicts: Verdicts
    ) -> dict[int, tuple[VerificationResult, ...]]:
        """Verdicts for every step with claims; a step that did not change keeps its own.

        "Did not change" means the very same object at the same position, which
        is what the generator's two operations leave for every step they do not
        touch. Its claims are the same claims, so asking the CAS again could only
        disagree through its time budget --- and the loop would then be acting on
        a verdict it never saw.
        """
        out: dict[int, tuple[VerificationResult, ...]] = {}
        for step in solution.steps:
            if not step.claims:
                continue
            index = step.step_index
            unchanged = (
                previous is not None
                and index < len(previous.steps)
                and previous.steps[index] is step
                and index in previous_verdicts
            )
            out[index] = (
                tuple(previous_verdicts[index])
                if unchanged
                else tuple(self.verifier.verify_step(step))
            )
        return out

    def _attempt(
        self,
        index: int,
        identifier: str,
        solution: Solution,
        verdicts: Mapping[int, tuple[VerificationResult, ...]],
        done: _Pass,
        previous: Attempt | None,
        plan: Plan | None,
        examined: set[tuple[int, str]],
    ) -> Attempt:
        """One pass, stamped with the cumulative cost and trace up to itself.

        The turns' tokens belong to the pass that ran them: the model was asked,
        and the answer was paid for, whether or not it chose to search or verify.
        """
        pass_prompt = _sum(done.spent("prompt_tokens"))
        pass_completion = _sum(done.spent("completion_tokens"))
        pass_latency_ms = (time.perf_counter() - done.started) * 1000.0
        earlier_latency = 0.0 if previous is None else (previous.solution.latency_ms or 0.0)
        cumulative_prompt = (
            pass_prompt
            if previous is None
            else _sum([previous.solution.prompt_tokens, pass_prompt])
        )
        cumulative_completion = (
            pass_completion
            if previous is None
            else _sum([previous.solution.completion_tokens, pass_completion])
        )
        # The trace is cumulative too, renumbered so `sequence` stays the
        # position in the item's whole trajectory rather than in one pass.
        earlier_calls = () if previous is None else previous.solution.tool_calls
        trace = (
            *earlier_calls,
            *(
                call.model_copy(update={"sequence": len(earlier_calls) + offset})
                for offset, call in enumerate(done.calls)
            ),
        )
        stamped = solution.model_copy(
            update={
                "solution_id": f"loop-{identifier}-a{index}",
                "regeneration_count": index,
                "latency_ms": earlier_latency + pass_latency_ms,
                "prompt_tokens": cumulative_prompt,
                "completion_tokens": cumulative_completion,
                "tool_calls": trace,
                "retrieved_chunk_ids": done.context_ids,
                "provenance": self._provenance(done.ops[-1].provenance, index),
            }
        )
        unexamined = (
            tuple(s.step_index for s in solution.steps if _key(s) not in examined)
            if self.verify_turn is not None
            else ()
        )
        return Attempt(
            index=index,
            solution=stamped,
            verdicts=verdicts,
            reformalised_steps=plan.reformalise if plan is not None else (),
            rewritten_from=plan.rewrite_from if plan is not None else None,
            notes=tuple(done.notes),
            pass_latency_ms=pass_latency_ms,
            pass_prompt_tokens=pass_prompt,
            pass_completion_tokens=pass_completion,
            search=done.search,
            context_chunk_ids=done.context_ids,
            verify=done.verify,
            unexamined_steps=unexamined,
        )

    def _provenance(self, generator: ComponentProvenance, index: int) -> ComponentProvenance:
        """The loop's identity, with the generator's nested inside it.

        `model_id` stays the generator's: the result rows read the generating
        model from here, and the loop is not a model.
        """
        return describe_component(
            self,
            component="agent",
            config_hash=canonical_hash({**self._params, "generator": generator.config_hash}),
            model_id=generator.model_id,
            model_version=generator.model_version,
            parameters={
                **self._params,
                "attempt": index,
                "generator_config_hash": generator.config_hash,
                "generator": dict(generator.parameters),
            },
        )
