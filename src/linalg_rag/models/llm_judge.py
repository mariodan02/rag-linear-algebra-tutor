"""The LLM judge: RQ3's instrument for what the CAS cannot reach.

`SympyVerifier` certifies; this **judges**, and the difference is carried in
`Instrument.LLM_JUDGE` all the way into aggregation so the two are never
averaged (D1, D4). What RQ3 reports is their *disagreement* --- above all
`DoubleVerdict.JUDGE_FALSE_POSITIVE`, a derivation the judge called sound and
the CAS refuted.

**The rubric is an artefact, not a string in this file** (D46). Two runs scored
under different wordings are not comparable, and a wording living in a docstring
changes without a version changing. `eval_sets/judge/rubric.yaml` ships
`provenance: draft` and `load_rubric` refuses it unless the caller says so:
these criteria were written for this thesis, not adopted from a published
protocol and not yet validated against human annotation (D24).

**A malformed reply abstains; it never guesses.** Every failure mode of the
emission side --- no JSON, wrong shape, a step index nobody asked about, two
judgements for one step --- produces a report whose judgements are all `None`,
with the reason in `rationale`. `StepJudgement.is_sound` is `bool | None`
precisely so that "the judge declined" is representable, and an abstention is
recorded as an abstention rather than folded into "unsound" (D2's rule, applied
to the other instrument).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import field_validator

from linalg_rag.config import canonical_hash, describe_component
from linalg_rag.models.registry import register_component
from linalg_rag.protocols import (
    ChatMessage,
    GenerationParams,
    LLMBackend,
    LLMResponse,
    MessageRole,
    StepJudgement,
    TokenUsage,
    ValidationReport,
)
from linalg_rag.types import Chunk, ComponentProvenance, EvaluationItem, FrozenModel, Solution

__all__ = [
    "DEFAULT_RUBRIC_PATH",
    "DraftRubricError",
    "Rubric",
    "RubricJudge",
    "load_rubric",
]

DEFAULT_RUBRIC_PATH = Path("eval_sets/judge/rubric.yaml")

#: The provenance value that means "written here, validated by nobody".
_DRAFT = "draft"

#: The provenances an artefact may declare. A **closed** vocabulary, and the
#: closing is the point: this field was a free string, so `provenance: DRAFT`
#: and `provenance: draftt` both read as *not a draft* and loaded without the
#: opt-in --- turning a draft artefact into an apparently validated one, and
#: every score produced under it into an apparently validated score. That is the
#: failure the gate exists to prevent, reachable by a capital letter.
#:
#: One member for now. A second is a decision to record when somebody validates
#: one of these, not a placeholder to add in advance: an unused `"validated"`
#: would be a value the loader accepts and nobody has defined.
_KNOWN_PROVENANCES: frozenset[str] = frozenset({_DRAFT})


class DraftRubricError(RuntimeError):
    """A draft rubric was loaded without the explicit opt-in.

    Same shape as the syllabus checklist's gate and for the same reason: a
    provisional instrument must not be selectable by accident, because the
    number it produces is a number about the instrument.
    """


class _Criterion(FrozenModel):
    id: str
    text: str


class Rubric(FrozenModel):
    """The judge's instrument, versioned.

    ``version`` is written into every report's provenance parameters: a run
    scored under version 1 and one scored under version 2 are different
    measurements, and nothing downstream can tell them apart otherwise.
    """

    version: int
    provenance: str
    language: str
    task: str
    criteria: tuple[_Criterion, ...]
    scope: tuple[_Criterion, ...]
    output_contract: str

    @field_validator("provenance")
    @classmethod
    def _known_provenance(cls, value: str) -> str:
        if value not in _KNOWN_PROVENANCES:
            raise ValueError(
                f"provenance {value!r} is not one of {sorted(_KNOWN_PROVENANCES)}. "
                "The vocabulary is closed on purpose: a value nobody declared reads as "
                "'not a draft' and loads without the opt-in, so a draft rubric would "
                "produce scores that look validated."
            )
        return value

    @property
    def is_draft(self) -> bool:
        return self.provenance == _DRAFT

    def as_system_prompt(self) -> str:
        """Render the rubric as the system message, in a fixed order.

        Fixed because the order is part of the instrument: re-ordering criteria
        changes the prompt, and a prompt that changes between items would make
        the run's own results incomparable with each other.
        """
        parts = [self.task.strip(), "", "CRITERIA"]
        parts += [f"- {c.id}: {c.text.strip()}" for c in self.criteria]
        parts += ["", "SCOPE"]
        parts += [f"- {c.id}: {c.text.strip()}" for c in self.scope]
        parts += ["", "OUTPUT", self.output_contract.strip()]
        return "\n".join(parts)


def load_rubric(path: Path | str = DEFAULT_RUBRIC_PATH, *, allow_draft: bool = False) -> Rubric:
    """Load and validate the rubric, refusing a draft unless asked."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"{path}: expected a mapping at the top level")
    rubric = Rubric.model_validate(raw)
    if rubric.is_draft and not allow_draft:
        raise DraftRubricError(
            f"{path} declares provenance: {_DRAFT}. These criteria were written for this "
            "thesis and have not been validated against human annotation (D24), so a "
            "score produced under them is a score about them. Pass allow_draft=True to "
            "use it anyway; the flag is what puts that fact in the calling code."
        )
    return rubric


@register_component("validator", "rubric")
class RubricJudge:
    """Implements ``Validator`` by asking a model to apply a versioned rubric.

    Needs an ``LLMBackend``; the runner injects it because the backend is its own
    configured stage and building a second one here would let a run's manifest
    disagree with itself about which model answered.
    """

    #: Read by `experiments.run._build_components`, which passes the configured
    #: `llm_backend` to any component declaring it.
    REQUIRES_BACKEND = True

    def __init__(
        self,
        *,
        backend: LLMBackend,
        rubric_path: Path | str = DEFAULT_RUBRIC_PATH,
        allow_draft_rubric: bool = False,
        max_output_tokens: int | None = 4096,
        temperature: float | None = None,
        seed: int | None = None,
        max_evidence_chars: int = 4000,
        json_mode: bool = False,
    ) -> None:
        self.backend = backend
        self.rubric = load_rubric(rubric_path, allow_draft=allow_draft_rubric)
        self.max_evidence_chars = max_evidence_chars
        self._params: dict[str, Any] = {
            # The rubric's *content*, not its path. Hashing the path made the
            # same instrument read as two configurations when one machine
            # resolved it absolutely and another relatively, so two runs of the
            # same experiment stopped comparing equal.
            "rubric_sha256": hashlib.sha256(Path(rubric_path).read_bytes()).hexdigest(),
            "rubric_version": self.rubric.version,
            "rubric_provenance": self.rubric.provenance,
            "max_output_tokens": max_output_tokens,
            "temperature": temperature,
            "seed": seed,
            "max_evidence_chars": max_evidence_chars,
            "json_mode": json_mode,
        }
        #: `response_format` asks the endpoint to constrain the reply to a JSON
        #: object, which removes the whole "reply was not JSON" abstention class
        #: at its source rather than diagnosing it afterwards.
        #:
        #: OFF by default, for two reasons that are not caution. Not every
        #: endpoint implements it, and one that ignores an unknown field would
        #: leave a run believing in a guarantee it never had. And turning it on
        #: **changes the instrument**: the model is answering under a different
        #: constraint, so verdicts may move. Enable it in a config, where the
        #: manifest records it, and check the probe set before and after.
        extra = {"response_format": {"type": "json_object"}} if json_mode else {}
        self._generation = GenerationParams(
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            seed=seed,
            extra=extra,
        )

    # -- prompt ----------------------------------------------------------

    def _user_message(
        self, solution: Solution, problem: str | None, evidence: Sequence[Chunk] | None
    ) -> str:
        parts: list[str] = []
        if problem is None:
            parts.append(
                "PROBLEM\n(not supplied: judge the derivation on its own terms, and say "
                "in your rationale where the missing statement prevented a decision)"
            )
        else:
            parts.append(f"PROBLEM\n{problem.strip()}")

        if evidence:
            budget = self.max_evidence_chars
            rendered: list[str] = []
            for chunk in evidence:
                if budget <= 0:
                    rendered.append(f"[{chunk.chunk_id}] (omitted: evidence budget exhausted)")
                    continue
                text = chunk.text[:budget]
                # Said out loud. A chunk cut mid-sentence and presented as whole
                # invites the judge to fault a solution for a gap that is ours.
                if len(text) < len(chunk.text):
                    text += " […truncated]"
                budget -= len(text)
                rendered.append(f"[{chunk.chunk_id}] {text}")
            parts.append("RETRIEVED COURSE MATERIAL (context, not a standard of correctness)")
            parts.append("\n\n".join(rendered))

        parts.append("SOLUTION")
        parts += [f"step {s.step_index}: {s.statement.strip()}" for s in solution.steps]
        parts.append(
            "Judge every step listed above, using exactly these step_index values: "
            + ", ".join(str(s.step_index) for s in solution.steps)
        )
        return "\n\n".join(parts)

    def _provenance(self, response: LLMResponse | None) -> ComponentProvenance:
        """The judge's own provenance, with the backend's folded in when it ran.

        ``response`` is ``None`` when no call was made --- an empty solution is
        refused before the model is asked, and a record claiming a model
        answered would be false.
        """
        # `config_hash` is over `self._params` alone and NOT over the parameters
        # recorded below: the decoding settings the backend reports travel in the
        # record but must not change the judge's identity, or the same judge
        # would hash differently depending on what the endpoint echoed back.
        return describe_component(
            self,
            {
                **self._params,
                "decoding": {} if response is None else dict(response.provenance.parameters),
            },
            component="validator",
            config_hash=canonical_hash(self._params),
            model_id=None if response is None else response.provenance.model_id,
            model_version=None if response is None else response.provenance.model_version,
        )

    # -- validation ------------------------------------------------------

    def validate(
        self,
        item: EvaluationItem,
        solution: Solution,
        *,
        problem: str | None = None,
        evidence: Sequence[Chunk] | None = None,
    ) -> ValidationReport:
        return self.judge(item.item_id, solution, problem=problem, evidence=evidence)

    def judge(
        self,
        item_id: str,
        solution: Solution,
        *,
        problem: str | None = None,
        evidence: Sequence[Chunk] | None = None,
    ) -> ValidationReport:
        """`validate` for a solution that belongs to no evaluation set.

        The judge reads nothing of an item but its id, and an `EvaluationItem`
        cannot be built without a verifiability stratum. A problem a student
        types has none that anyone has curated, so asking for the item would
        force a caller to invent one (Chapter 2, §2.7.3); this entry point asks
        only for what the judgement uses. `validate` is this call, unchanged.
        """
        if not solution.steps:
            # Nothing to judge, so nothing may be concluded. Returning the
            # model's verdict here let a solution with no steps come back
            # `overall_is_sound=True` --- a generator that produced nothing
            # scored as one that produced sound work, and no step-level
            # measurement could contradict it because there were no steps.
            return _abstaining_report(
                item_id,
                solution,
                "the solution has no steps: there is nothing to judge",
                self._provenance(None),
                None,
            )

        messages = (
            ChatMessage(role=MessageRole.SYSTEM, content=self.rubric.as_system_prompt()),
            ChatMessage(
                role=MessageRole.USER, content=self._user_message(solution, problem, evidence)
            ),
        )
        response = self.backend.generate(messages, self._generation)
        # Checked before parsing. A reply cut off at max_output_tokens fails
        # `json.loads` and would otherwise be filed as "the model wrote
        # nonsense", when what happened is that we did not give it room. The two
        # inflate the abstention rate for opposite reasons and only one is
        # fixable from here, so they are never recorded as the same thing.
        parsed: _Parsed | None
        failure: str | None
        stray = 0
        if response.finish_reason == "length":
            parsed = None
            failure = "reply truncated at max_output_tokens (finish_reason=length)"
        else:
            parsed, failure, stray = _parse_reply(
                response.text, tuple(s.step_index for s in solution.steps)
            )

        provenance = self._provenance(response)

        if parsed is None:
            return _abstaining_report(
                item_id, solution, failure or "unparseable reply", provenance, response
            )
        steps, overall, rationale = parsed
        return ValidationReport(
            item_id=item_id,
            solution_id=solution.solution_id,
            step_judgements=steps,
            overall_is_sound=overall,
            rationale=rationale,
            usage=response.usage,
            latency_ms=response.latency_ms,
            provenance=provenance,
            # A reply read after setting stray entries aside keeps its text, so
            # the reading stays auditable (D136).
            raw_reply=response.text if stray else None,
        )


# ---------------------------------------------------------------------------
# Reply parsing --- every failure lands on an abstention, never a verdict
# ---------------------------------------------------------------------------


def _abstaining_report(
    item_id: str,
    solution: Solution,
    reason: str,
    provenance: ComponentProvenance,
    response: LLMResponse | None,
) -> ValidationReport:
    return ValidationReport(
        item_id=item_id,
        solution_id=solution.solution_id,
        step_judgements=tuple(
            StepJudgement(step_index=s.step_index, is_sound=None, rationale=reason)
            for s in solution.steps
        ),
        overall_is_sound=None,
        rationale=f"judge abstained: {reason}",
        usage=TokenUsage() if response is None else response.usage,
        latency_ms=None if response is None else response.latency_ms,
        provenance=provenance,
        raw_reply=None if response is None else response.text,
    )


def _strip_fence(text: str) -> str:
    """Remove a ``` fence if the model wrapped its JSON in one.

    Tolerated because it is a formatting habit rather than a wrong answer. Note
    what is *not* tolerated: no attempt is made to find JSON inside prose, which
    would be guessing at which of several objects was the answer.
    """
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    body = stripped.split("\n", 1)[1] if "\n" in stripped else ""
    return body.rsplit("```", 1)[0].strip() if "```" in body else body.strip()


def _tri_state(value: Any) -> tuple[bool | None, bool]:
    """Return (verdict, ok). `None` is a legitimate verdict, not a failure."""
    if value is None or isinstance(value, bool):
        return value, True
    return None, False


#: What a well-formed reply yields: the per-step judgements, the overall
#: verdict, and the model's summary rationale.
_Parsed = tuple[tuple[StepJudgement, ...], bool | None, str | None]


def _parse_step_entry(entry: object) -> tuple[StepJudgement | None, str | None]:
    """One `steps` entry, or ``None`` with the reason the reply is refused.

    Every branch here refuses rather than repairs, and that is the design: a
    judgement this function guessed at would be a measurement nobody made. The
    caller turns any refusal into an abstention for the whole reply, because a
    reply that is malformed in one entry has not been shown to be trustworthy in
    the others.
    """
    if not isinstance(entry, Mapping):
        return None, "a `steps` entry is not an object"
    index = entry.get("step_index")
    if not isinstance(index, int) or isinstance(index, bool):
        return None, f"a `steps` entry has a non-integer step_index ({index!r})"
    if index < 0:
        # Nemotron answered `-1` once, while Llama's loop was being rejudged
        # (2026-10-03); `StepJudgement` refuses it, and the exception stopped the
        # whole rejudge instead of abstaining on the one reply.
        return None, f"a `steps` entry has a negative step_index ({index})"
    verdict, ok = _tri_state(entry.get("is_sound"))
    if not ok:
        return None, f"step {index}: is_sound is {entry.get('is_sound')!r}, not true/false/null"

    confidence = entry.get("confidence")
    # `isinstance(True, int)` is True, so a bare `int | float` check let
    # `"confidence": true` through as 1.0 --- the one hole in the wall of
    # abstentions this parser exists to be.
    if confidence is not None and (
        isinstance(confidence, bool) or not isinstance(confidence, int | float)
    ):
        return None, f"step {index}: confidence is not a number"
    if isinstance(confidence, int | float) and not 0.0 <= float(confidence) <= 1.0:
        return None, f"step {index}: confidence {confidence} is outside [0, 1]"

    rationale = entry.get("rationale")
    if rationale is not None and not isinstance(rationale, str):
        return None, f"step {index}: rationale is not a string"
    return (
        StepJudgement(
            step_index=index,
            is_sound=verdict,
            confidence=None if confidence is None else float(confidence),
            rationale=rationale,
        ),
        None,
    )


def _parse_overall(raw: Mapping[str, object]) -> tuple[tuple[bool | None, str | None], str | None]:
    """The reply's own verdict on the whole solution, or the reason it is refused."""
    overall, ok = _tri_state(raw.get("overall_is_sound"))
    if not ok:
        return (None, None), (
            f"overall_is_sound is {raw.get('overall_is_sound')!r}, not true/false/null"
        )
    summary = raw.get("rationale")
    if summary is not None and not isinstance(summary, str):
        return (None, None), "top-level rationale is not a string"
    return (overall, summary), None


#: What may stand in the `steps` list beside the judgements and be set aside
#: (D136): a bare value, never a container. Nemotron closes the list with
#: `"overall_is_sound", true, "rationale"` --- an echo of the keys it then writes,
#: correctly, outside the list --- on 7 to 17% of the items of the September 2026
#: runs; the diagnosis re-asked 20 of GPT-5.2's refused items and all 20 carried
#: exactly that tail after one complete judgement per step.
_STRAY = (str, bool, int, float, type(None))


def _parse_reply(text: str, expected: tuple[int, ...]) -> tuple[_Parsed | None, str | None, int]:
    """The reply's judgements, or the reason it is refused, and how many stray
    entries were set aside to read it.

    A stray entry is set aside only because it holds no judgement: nothing is
    inferred from it, and the reply is still refused unless the judgements that
    ARE there cover exactly the solution's steps, once each. A list, or an object
    that is not a well-formed judgement, still refuses the whole reply.
    """
    try:
        raw = json.loads(_strip_fence(text))
    except json.JSONDecodeError as exc:
        return None, f"reply was not JSON ({exc.msg})", 0
    if not isinstance(raw, Mapping):
        return None, f"reply was JSON but not an object ({type(raw).__name__})", 0

    entries = raw.get("steps")
    if not isinstance(entries, list):
        return None, "reply carries no `steps` list", 0

    judgements: list[StepJudgement] = []
    seen: list[int] = []
    stray = 0
    for entry in entries:
        if isinstance(entry, _STRAY):
            stray += 1
            continue
        judgement, refusal = _parse_step_entry(entry)
        if judgement is None:
            return None, refusal, stray
        seen.append(judgement.step_index)
        judgements.append(judgement)

    # Checked here rather than left to `ValidationReport`, which raises: a
    # malformed reply is a measurement outcome, not a programming error.
    if sorted(seen) != sorted(expected):
        return (
            None,
            (
                f"reply judges steps {sorted(seen)} but the solution has {sorted(expected)}; "
                "a judgement that does not line up with the steps cannot be attributed to one"
                + (f" ({stray} `steps` entries were not objects)" if stray else "")
            ),
            stray,
        )

    verdict, refusal = _parse_overall(raw)
    if refusal is not None:
        return None, refusal, stray
    overall, summary = verdict
    return (tuple(judgements), overall, summary), None, stray
