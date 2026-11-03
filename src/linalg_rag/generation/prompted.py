"""A solution generator: prose in two phases, the second one formal.

Phase A asks a model to solve the problem in steps. Phase B asks it, one step at
a time, to turn that step into a ``ClaimEnvelope`` the CAS can certify --- or to
say that it cannot be turned into one, which is the correct answer for most
steps and the reason `Validator` exists.

**No claim is ever invented.** A malformed emission, a kind outside the declared
subset, an envelope the schema rejects: each leaves the step with no claim and is
*counted*. `generation/__init__` requires the failure to be loud, and loud here
means counted and reported rather than repaired --- a repaired claim would
produce a VERIFIED that nothing backs, which is the failure mode this thesis
exists to prevent. The tally travels in the solution's provenance, so a run can
say how much of its own reasoning never reached the CAS.

**That tally is a measurement nobody has taken.** What the model emits
reliably stayed unmeasured while there was no backend to ask. There
is one now, and `scripts/emission_probe.py` puts a number on it.

**The final step emits one claim per sub-answer.** `solve` is told how many
questions the item asks --- a fact about the question, not the answer --- and
asks phase B for a list, each claim declaring which one it answers. Nothing is
paired by position: a claim declaring no `sub_answer` is dropped and counted,
because pairing by position is the assumption D34 exists to remove, and doing it
here rather than in the verifier would move it out of sight without making it
true.

A sub-answer nobody claims is a **gap**, counted apart from a malformed
emission. The verifier REFUTES it, and that is the right reading: the item asked
for something the solution never put in checkable form.

**No retrieval.** Nothing is registered for the `retriever` stage, so this solves
from the model's own knowledge. It is RQ1's control arm, not the system the
thesis is about, and any figure it produces has to say so.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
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
)
from linalg_rag.types import (
    ClaimKind,
    ClaimSyntax,
    FormalClaim,
    FrozenModel,
    Solution,
    SolutionStep,
)
from linalg_rag.verification.schema import ClaimEnvelope

__all__ = [
    "CANDIDATE_BLOCKS",
    "FORMALISABLE_KINDS",
    "DraftPromptError",
    "EmissionTally",
    "GenerationError",
    "Prompt",
    "PromptedSolutionGenerator",
    "load_prompt",
]

DEFAULT_SOLVE_PROMPT = Path("prompts/generation/solve.yaml")
DEFAULT_FORMALISE_PROMPT = Path("prompts/generation/formalise.yaml")

#: The kinds phase B is allowed to emit, and the only ones its prompt documents.
#:
#: There are 34 `ClaimKind`s. Asking one prompt to describe all of them is not a
#: realistic request, and a kind the prompt never explained is a kind the model
#: would be guessing at --- so an emission naming one is dropped and counted
#: rather than trusted. Nine of the eighteen are the value claims that carry
#: first-year exercises --- a determinant, a rank, a set of eigenvalues --- eight
#: are geometric and one parametric, all admitted later and on evidence (below).
#:
#: Widening this is a decision (D48), not an adjustment: every kind added is a
#: new way for the emission side to fail, and the failure rate is a reported
#: number.
#:
#: **Widened twice on 2026-09-04, and the measurement is what widened it both
#: times.** Nine candidates were documented to the model and probed over 40
#: cases at three repetitions. The first round admitted the three that were
#: already clean --- `PLANE_EQUATION`, `RELATIVE_POSITION`,
#: `CONIC_CLASSIFICATION`. The second followed D58: once a JSON integer counted
#: as a leaf, and once the block showed the two shapes it had only named, the
#: five that had been failing came back 2/2 each and were admitted too. Their
#: earlier rates had been measuring the envelope's JSON conventions, not the
#: model.
#:
#: A third round admitted `PARAMETER_VALUES` (D57) --- not because it became
#: reliable, it did not, but because the criterion was corrected. What decides
#: admission is the **shape** of a kind's failures, not their frequency: this one
#: declines or drops an operand, so a bad emission costs an abstention, while a
#: kind that emits a well-formed claim of the *wrong* kind makes the CAS certify
#: another assertion and refutes a true step. Measured, not argued: the same true
#: inverse step formalised as `MATRIX_EQUALITY` comes back REFUTED.
#:
#: So the roughly forty "dire per quali valori di h" items move from *always*
#: abstaining to sometimes certified and otherwise abstaining, which is weakly
#: better at every item. What it costs is the emission failure rate, and D48
#: already requires that to be reported.
FORMALISABLE_KINDS: frozenset[ClaimKind] = frozenset(
    {
        ClaimKind.DETERMINANT_VALUE,
        ClaimKind.TRACE_VALUE,
        ClaimKind.RANK,
        ClaimKind.NULLITY,
        ClaimKind.DIMENSION,
        ClaimKind.EIGENVALUES,
        ClaimKind.MATRIX_INVERSE,
        ClaimKind.MATRIX_EQUALITY,
        ClaimKind.EQUALITY,
        # Admitted on the probe (D48), in two rounds a grammar apart. Geometry,
        # so the GAL set's lines, planes and conics stop producing
        # NO_FORMAL_CLAIM by construction.
        ClaimKind.PLANE_EQUATION,
        ClaimKind.RELATIVE_POSITION,
        ClaimKind.CONIC_CLASSIFICATION,
        ClaimKind.LINE_EQUATION,
        ClaimKind.POINT_INCIDENCE,
        ClaimKind.INTERSECTION,
        ClaimKind.DISTANCE_VALUE,
        ClaimKind.CONIC_CANONICAL_FORM,
        # D57's parametric question, admitted on the failure-shape criterion:
        # it declines or drops an operand, never emits a well-formed claim of
        # another kind, so its cost is abstention and never a wrong verdict.
        ClaimKind.PARAMETER_VALUES,
        # Fourth round: subspaces, eigen-structure and the euclidean kinds.
        # Each failed only by declining, by a refused envelope, or --- for
        # `EIGENVECTORS` --- by choosing a second correct formalisation of the
        # same step, which is not a failure at all.
        ClaimKind.BASIS,
        ClaimKind.SPANS,
        ClaimKind.LINEAR_INDEPENDENCE,
        ClaimKind.SUBSPACE_EQUALITY,
        ClaimKind.INVERTIBILITY,
        ClaimKind.DIAGONALISABILITY,
        ClaimKind.EIGENVECTORS,
        ClaimKind.CHARACTERISTIC_POLYNOMIAL,
        ClaimKind.SOLUTION_SET,
        ClaimKind.NORM_VALUE,
        ClaimKind.INNER_PRODUCT_VALUE,
        ClaimKind.ANGLE_VALUE,
        ClaimKind.ORTHOGONAL_SET,
        # Fifth round, and the last: the two the fourth held back for a gap in
        # the grammar rather than for their rates. With D60 and D61 closed they
        # cleared the same bar as everything else, so they enter under the same
        # protocol --- treating them more strictly would have been reading the
        # earlier defect as their fault.
        ClaimKind.MEMBERSHIP,
        ClaimKind.LINEAR_MAP_MATRIX,
        # D66. Admitted the day it was added, and the admission needs no probe
        # round of its own: the kind exists *because* the first GAL run measured
        # what its absence costs --- six refuted `MATRIX_EQUALITY` claims against
        # one verified, every one a row reduction asserted as an equality. The
        # question a probe answers ("can the model fill this form?") is not the
        # question here; leaving it out is what was measured to be wrong.
        ClaimKind.ROW_EQUIVALENCE,
        # Sixth round, and the first candidate admitted to remove a WRONG
        # VERDICT rather than to widen coverage (D76). `EQUALITY` reads a step
        # of solving as an identity --- `8z = 88` is false as an identity ---
        # which cost 89 abstentions on the first full GAL run and refuted one
        # correct step.
        #
        # The narrow question its round asked is where the kind could do harm:
        # does the model reach for it when the step is NOT solving? There a
        # wrong-kind emission is not an abstention, it asks the CAS whether two
        # equations have the same solutions when the step asserted an identity.
        # Answer, on the local endpoint at `--repeat 3` with **0 of 83 cases
        # unstable**: no. Both controls that could have attracted it chose
        # `equality` and `solution_set`, and the hosted endpoint agreed case by
        # case. `solve-parameter-vanishing` declines, which costs coverage and
        # is what the criterion allows.
        ClaimKind.EQUATION_EQUIVALENCE,
    }
)

#: Kinds the prompt can be asked to *document* so the emission probe can measure
#: them --- never what a scored run may emit.
#:
#: The two sets answer different questions, and keeping them apart is what makes
#: widening measurable instead of assumed. `FORMALISABLE_KINDS` is a permission:
#: a kind in it can reach the CAS from a real run. A candidate block is a
#: request for evidence: the prompt describes the kind, the probe asks for it,
#: and the rates say whether the model fills the form reliably. A kind that does
#: not is left out **as a result** rather than as an omission.
#:
#: Off unless a caller names the block, so no scored run's behaviour changes
#: when a block is added here. Admission is the separate act D48 reserves to a
#: person: move the kind into `FORMALISABLE_KINDS`, with the probe's figures
#: written down beside the decision.
#:
#: The names are the keys of `candidate_kinds:` in the prompt artefact, and the
#: two are checked against each other --- a block the prompt does not document
#: would ask a model for a shape nobody explained, which is the failure this
#: mechanism exists to avoid.
#: **Empty, and every block that ever stood here was emptied by admission** ---
#: the subset is now 33 of 34, which is every kind the verifier dispatches.
#: `OTHER` is the remainder and is not a candidate: it has no dispatch, so
#: emitting it could only abstain.
#:
#: The mechanism stays because it is how a widening gets measured, and the next
#: one --- a new `ClaimKind`, whenever the grammar grows --- enters the same way.
#: With no live block the tests hold it up against planted ones, as
#: `test_package_claims.py` does for the guard that also ran out of live cases.
CANDIDATE_BLOCKS: Mapping[str, frozenset[ClaimKind]] = {
    # The last fifteen. Everything the verifier dispatches and the generator
    # cannot yet write: subspaces, linear maps, and the euclidean structure.
    # They are the two GAL topics still covered only by `dimension` ---
    # homomorphisms and diagonalisation (118 items), vector and euclidean
    # spaces (66).
    #
    # One block rather than three, because the marginal cost of a kind is two
    # probe cases while the fixed cost is a run, and because what this round
    # actually measures is no longer "which kinds pass" --- under the corrected
    # criterion nearly everything that fails by abstaining is admissible --- but
    # **whether a prompt documenting 33 of 34 kinds still works**. That question
    # is answered by the regression on the eighteen already in, and it needs the
    # full length to be answered at all.
    #
    # (Emptied by admission. The entry above is kept as the shape of a round.)
    #
    # A SIXTH ROUND, opened 2026-09-07 (D76). One kind, and it is the first
    # candidate that exists to remove a **wrong verdict** rather than to widen
    # coverage: `EQUALITY` reads a step of solving as an identity, which cost 89
    # abstentions on the GAL run and one refutation of a correct step.
    #
    # It goes here and not straight into FORMALISABLE_KINDS for the reason D48
    # was written: a kind the prompt documents is a kind a scored run can emit,
    # and admitting one to measure it is the silent opening D57 warns about. The
    # question this round asks is narrow and worth stating, because it is where
    # the kind can do harm: **does the model reach for it when the step is NOT a
    # step of solving?** A wrong-kind emission here is not an abstention --- it
    # asks the CAS whether two equations have the same solutions when the step
    # asserted an identity, and that is a different assertion certified.
    #
    # (Emptied by admission, 2026-09-08. The probe answered the narrow question
    # with `--repeat 3` and 0 of 83 cases unstable: both controls chose another
    # kind, on both endpoints. Sixth round, sixth emptying.)
}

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
_MAX_STEPS = 20


class GenerationError(RuntimeError):
    """Phase A produced nothing usable.

    Raised rather than returned as an empty solution: a solution with no steps
    would be judged and scored, and "the model answered nothing" must not look
    like "the model answered badly". The benchmark harnesses already guard the
    call and record the item as a generation failure.

    **It carries what the failed attempt cost.** A reply that came back and was
    unusable --- too many steps, not JSON, cut off --- was still paid for, and on
    RQ4's long context that is some two hundred thousand prompt tokens. Without
    this the harnesses recorded a failed item as costing nothing, so an arm that
    fails more would look cheaper. `None` is unknown, never zero (D7).
    """

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: float | None = None


class DraftPromptError(RuntimeError):
    """A draft prompt was loaded without the explicit opt-in.

    Same gate as the judge's rubric and for the same reason: a prompt is part of
    the architecture RQ5 holds fixed, and a provisional one must not be
    selectable by accident.
    """


class Prompt(FrozenModel):
    """A versioned prompt. ``version`` reaches every solution's provenance."""

    version: int
    provenance: str
    language: str
    system: str
    output_contract: str
    #: Only phase B has one, and only its final step uses it. Optional so a v1
    #: prompt still loads: the single-claim contract was measured and did not
    #: change, and a file that predates the multi-answer section is still a
    #: valid instrument for everything except that one call.
    multi_answer: str | None = None
    #: Blocks of kinds the prompt can be asked to document, by block name. Read
    #: only when a caller names one, so a prompt that carries them behaves
    #: exactly like one that does not until somebody asks (D48).
    candidate_kinds: dict[str, str] | None = None

    @field_validator("provenance")
    @classmethod
    def _known_provenance(cls, value: str) -> str:
        if value not in _KNOWN_PROVENANCES:
            raise ValueError(
                f"provenance {value!r} is not one of {sorted(_KNOWN_PROVENANCES)}. "
                "The vocabulary is closed on purpose: a value nobody declared reads as "
                "'not a draft' and loads without the opt-in, so a draft prompt would "
                "produce scores that look validated."
            )
        return value

    @property
    def is_draft(self) -> bool:
        return self.provenance == _DRAFT

    def as_system_message(
        self, *, multi_answer: bool = False, candidates: Sequence[str] = ()
    ) -> str:
        parts = [self.system.strip(), "", "OUTPUT", self.output_contract.strip()]
        for block in candidates:
            section = (self.candidate_kinds or {}).get(block)
            if section is None:
                raise ValueError(
                    f"prompt v{self.version} documents no candidate block {block!r}, so a "
                    "model asked for those kinds would be guessing their shape"
                )
            parts += ["", f"KIND AGGIUNTIVI ({block})", section.strip()]
        if multi_answer:
            if self.multi_answer is None:
                raise ValueError(
                    f"prompt v{self.version} has no `multi_answer` section, so it cannot "
                    "be asked for one claim per sub-answer"
                )
            parts += ["", "PIU' DOMANDE", self.multi_answer.strip()]
        return "\n".join(parts)


def load_prompt(path: Path | str, *, allow_draft: bool = False) -> Prompt:
    """Load a prompt artefact, refusing a draft unless asked."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"{path}: expected a mapping at the top level")
    prompt = Prompt.model_validate(raw)
    if prompt.is_draft and not allow_draft:
        raise DraftPromptError(
            f"{path} declares provenance: {_DRAFT}. A prompt is part of the architecture "
            "RQ5 holds fixed, so a provisional one is not selectable by accident. Pass "
            "allow_draft_prompts=True to use it anyway; the flag puts that fact in the "
            "calling configuration."
        )
    return prompt


@dataclass
class GenerationSpend:
    """What producing one solution cost, summed over every model call.

    Recorded because RQ2 asks at what latency a configuration reduces incorrect
    answers and RQ4 at what per-token cost, and until 2026-09-14 the generator
    filled none of `Solution.latency_ms`, `prompt_tokens` or `completion_tokens`:
    the judge's spend reached the result rows and the generator's --- by far the
    larger, with one call per step --- reached no file at all.

    **A total is known or it is `None`, never partial** (D7). A backend that
    reports no usage for one call makes the sum unknown, because a sum of the
    calls that did report would be an undercount that reads as a measurement. A
    call that never returned is counted by the tally as `unreachable` and adds
    nothing here: its cost is unknown, and it is visible there.
    """

    calls: int = 0
    prompt_tokens: int | None = 0
    completion_tokens: int | None = 0

    def add(self, response: LLMResponse) -> None:
        self.calls += 1
        usage = response.usage
        self.prompt_tokens = (
            None
            if self.prompt_tokens is None or usage.prompt_tokens is None
            else self.prompt_tokens + usage.prompt_tokens
        )
        self.completion_tokens = (
            None
            if self.completion_tokens is None or usage.completion_tokens is None
            else self.completion_tokens + usage.completion_tokens
        )


@dataclass
class EmissionTally:
    """How phase B went, per solution.

    Four outcomes kept apart, because they say different things. `declined` is
    the model doing its job on a step that asserts no computable quantity;
    `malformed` and `out_of_subset` are the emission side failing, and only
    those two belong in a reliability figure.
    """

    formalised: int = 0
    declined: int = 0
    malformed: int = 0
    out_of_subset: int = 0
    #: Sub-answers the model was asked about and left unclaimed. Its own row
    #: because it is neither a failure nor a success: the model said, in effect,
    #: "this one I cannot put in the form", and `verify_answer` will REFUTE that
    #: sub-answer as a gap in the solution. Counting it as malformed would blame
    #: the emission for a limit of the claim IR.
    gaps: int = 0
    #: Steps whose formalisation call never returned --- a timeout, a saturated
    #: endpoint. Its own row because it says nothing about the model's ability to
    #: fill in the form: nobody was asked. Folding it into `malformed` would put
    #: the network into a figure about emission reliability.
    unreachable: int = 0
    reasons: list[str] = field(default_factory=list)
    #: Carried on the tally because the tally is what travels through every
    #: phase-B call; it is not an emission count and `as_dict` leaves it out.
    spend: GenerationSpend = field(default_factory=GenerationSpend)

    @property
    def attempted(self) -> int:
        return self.formalised + self.declined + self.malformed + self.out_of_subset

    def as_dict(self) -> dict[str, Any]:
        return {
            "formalised": self.formalised,
            "declined": self.declined,
            "malformed": self.malformed,
            "out_of_subset": self.out_of_subset,
            "gaps": self.gaps,
            "unreachable": self.unreachable,
            # Bounded: a per-solution provenance record is not a log file.
            "reasons": self.reasons[:10],
        }


def _reply_object(response: LLMResponse) -> tuple[Mapping[str, Any] | None, str]:
    """The reply as a JSON object, or the reason it cannot be read as one.

    Shared by the single-claim and multi-answer paths, which failed on the same
    three things in the same order and counted them the same way. Truncation is
    the first check and not an afterthought: a reply cut at
    ``max_output_tokens`` is often *valid JSON up to the cut*, so testing the
    finish reason after parsing would silently accept a list missing its tail.
    """
    if response.finish_reason == "length":
        return None, "truncated at max_output_tokens"
    try:
        raw = _decode(response.text)
    except GenerationError as exc:
        return None, str(exc)
    if not isinstance(raw, Mapping):
        return None, f"not a JSON object ({type(raw).__name__})"
    return raw, ""


def _one_final_claim(
    entry: object, position: int, n_sub_answers: int, taken: set[int]
) -> tuple[ClaimEnvelope | None, str]:
    """One entry of a multi-answer reply: the envelope, or why it is refused.

    Every refusal here is a refusal to guess. A claim that declares no
    ``sub_answer`` is dropped rather than paired by position: pairing by position
    is the assumption D34 exists to remove, and doing it here rather than in the
    verifier would move it out of sight without making it true.

    The *kind* is not checked here. An envelope whose kind is outside the
    declared subset is well formed and merely out of scope, and the caller counts
    it in its own row --- so this function answers "is this readable" and the
    caller answers "is this in scope", which are different questions with
    different tallies.
    """
    if not isinstance(entry, Mapping):
        return None, f"claim {position} is not an object"
    try:
        envelope = ClaimEnvelope.model_validate(dict(entry))
    except Exception as exc:  # pydantic raises ValidationError; be exact in the message
        return None, f"claim {position}: {exc}"[:200]
    if envelope.sub_answer is None:
        return None, (
            f"claim {position} declares no sub_answer, and pairing it by position "
            "would restore the assumption D34 removes"
        )
    if envelope.sub_answer >= n_sub_answers:
        return None, (
            f"claim {position} answers sub-answer {envelope.sub_answer} of an item "
            f"with {n_sub_answers}"
        )
    if envelope.sub_answer in taken:
        return None, f"two claims declare themselves answers to sub-answer {envelope.sub_answer}"
    return envelope, ""


@register_component("agent", "prompted")
class PromptedSolutionGenerator:
    """Implements ``SolutionGenerator`` with one model call per phase.

    No tools, no budget, no regeneration. A verify-and-regenerate loop is what
    RQ2 measures, and building it here would put two research questions in one
    component that the control arm then has to be carved back out of.
    """

    #: Read by `experiments.run._build_components`.
    REQUIRES_BACKEND = True

    def __init__(
        self,
        *,
        backend: LLMBackend,
        solve_prompt_path: Path | str = DEFAULT_SOLVE_PROMPT,
        formalise_prompt_path: Path | str = DEFAULT_FORMALISE_PROMPT,
        allow_draft_prompts: bool = False,
        temperature: float | None = None,
        max_output_tokens: int | None = 4096,
        json_mode: bool = False,
        formalise: bool = True,
        step_context: bool = True,
        candidate_blocks: Sequence[str] = (),
        max_steps: int = _MAX_STEPS,
    ) -> None:
        self.backend = backend
        #: The most steps a solution may have before it is refused as a failure.
        #: Twenty everywhere, and the solve prompt says so; raised only in the
        #: RQ5 re-runs of the two open generators (D132), which wrote past it on
        #: up to four solutions in ten. The prompt is not changed with it: the
        #: model is asked for the same thing, and only the refusal moves.
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError(f"max_steps must be a positive integer, got {max_steps!r}")
        self.max_steps = max_steps
        self.solve_prompt = load_prompt(solve_prompt_path, allow_draft=allow_draft_prompts)
        self.formalise_prompt = load_prompt(formalise_prompt_path, allow_draft=allow_draft_prompts)
        #: Which candidate blocks phase B documents and is allowed to emit, on
        #: top of the admitted subset. Empty in every scored run: a block is
        #: named by the emission probe, which is measuring whether those kinds
        #: could ever be admitted (D48).
        self.candidate_blocks = tuple(candidate_blocks)
        unknown = sorted(set(self.candidate_blocks) - set(CANDIDATE_BLOCKS))
        if unknown:
            raise ValueError(
                f"no candidate block named {unknown}; the blocks are "
                f"{sorted(CANDIDATE_BLOCKS)}. A misspelled name would silently widen "
                "nothing and be read as a measurement of the kinds it meant to name."
            )
        #: What an emission may name at all. Computed once, so the two places
        #: that check it cannot drift apart.
        self.emittable_kinds = FORMALISABLE_KINDS.union(
            *(CANDIDATE_BLOCKS[block] for block in self.candidate_blocks)
        )
        #: Off turns phase B off entirely: the solution is prose, every step goes
        #: to the judge, and the CAS certifies nothing. Useful as a control arm,
        #: never as a default --- it empties the column RQ3 turns on.
        self.formalise = formalise
        #: Whether phase B sees the steps already written, or each step alone.
        #:
        #: **Measured before it was turned on** (D63). A derivation names its
        #: objects once and refers back to them: "the reduced matrix A has two
        #: non-zero rows, so rank(A)=2" carries the rank but not the matrix, and
        #: a model shown that sentence alone cannot fill in `matrix` without
        #: inventing it --- which the prompt rightly forbids. On that step, with
        #: the defining step alongside, formalisation went from **0/3 to 3/3**,
        #: and the refusals said so in as many words: "la matrice A non e'
        #: specificata nel passo".
        #:
        #: A declared parameter rather than a silent change, because the emission
        #: failure rate is a reported number and the two behaviours produce
        #: different ones. `False` keeps the old arm reachable and comparable
        #: instead of only historical.
        self.step_context = step_context
        self._params: dict[str, Any] = {
            # Content digests, not paths: the same prompt reached by two paths is
            # one configuration, which is the correction already made for the
            # judge's rubric.
            "solve_prompt_sha256": _digest(solve_prompt_path),
            "solve_prompt_version": self.solve_prompt.version,
            "formalise_prompt_sha256": _digest(formalise_prompt_path),
            "formalise_prompt_version": self.formalise_prompt.version,
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
            "json_mode": json_mode,
            "formalise": formalise,
            "step_context": step_context,
            "max_steps": max_steps,
            # Both, and not only the union: a run must be able to say that its
            # widening came from a named block rather than from the admitted
            # subset having moved, and a provenance carrying only the union
            # could not tell the two apart.
            "formalisable_kinds": sorted(k.value for k in FORMALISABLE_KINDS),
            "candidate_blocks": list(self.candidate_blocks),
            "emittable_kinds": sorted(k.value for k in self.emittable_kinds),
        }
        extra = {"response_format": {"type": "json_object"}} if json_mode else {}
        self._generation = GenerationParams(
            temperature=temperature, max_output_tokens=max_output_tokens, extra=extra
        )

    # -- phase A ---------------------------------------------------------

    def _statements(self, problem: str, spend: GenerationSpend) -> tuple[str, ...]:
        return self._ask_for_steps(problem.strip(), spend, limit=self.max_steps)

    def _ask_for_steps(self, user: str, spend: GenerationSpend, *, limit: int) -> tuple[str, ...]:
        """One phase-A call under `solve.yaml`, read into step statements.

        Shared by `solve` and `rewrite_from`, which differ only in what the user
        message says: the whole problem, or the problem plus the steps that stay.
        `limit` is how many steps this call may add --- all twenty for a fresh
        solution, what the kept steps leave of them for a rewrite --- so a
        rewritten solution cannot grow past the cap a single call is held to.
        """
        response = self.backend.generate(
            (
                ChatMessage(role=MessageRole.SYSTEM, content=self.solve_prompt.as_system_message()),
                ChatMessage(role=MessageRole.USER, content=user),
            ),
            self._generation,
        )
        spend.add(response)
        if response.finish_reason == "length":
            raise GenerationError(
                "the solution was cut off at max_output_tokens; a truncated solution is "
                "not a short one, and scoring it would measure the budget"
            )
        raw = _decode(response.text)
        if not isinstance(raw, Mapping):
            raise GenerationError(f"the reply is not a JSON object ({type(raw).__name__})")
        steps = raw.get("steps")
        if not isinstance(steps, list) or not steps:
            raise GenerationError("the reply carries no non-empty `steps` list")
        if len(steps) > limit:
            raise GenerationError(f"{len(steps)} steps exceeds the cap of {limit}")

        statements: list[str] = []
        for position, entry in enumerate(steps):
            if not isinstance(entry, Mapping):
                raise GenerationError(f"step {position} is not an object")
            statement = entry.get("statement")
            if not isinstance(statement, str) or not statement.strip():
                raise GenerationError(f"step {position} has no statement")
            statements.append(statement.strip())
        return tuple(statements)

    # -- phase B ---------------------------------------------------------

    def _ask(self, messages: tuple[ChatMessage, ...], tally: EmissionTally) -> LLMResponse | None:
        """One formalisation call, or `None` with the failure counted.

        Phase A raises on failure and phase B does not, and the asymmetry is the
        point: without steps there is no solution to score, whereas a step whose
        formalisation call never returned is still a step the judge can read. A
        backend error used to propagate out of `solve`, so a timeout during
        phase B discarded prose that had already been generated **and** made the
        harness record it as a generation failure --- which was false twice over.

        `Exception` rather than a backend's own error type: the `LLMBackend`
        protocol declares none, and importing one would tie this module to a
        provider, which is what RQ5 forbids.
        """
        try:
            response = self.backend.generate(messages, self._generation)
        except Exception as exc:
            tally.unreachable += 1
            tally.reasons.append(f"backend unreachable: {type(exc).__name__}: {exc}"[:200])
            return None
        tally.spend.add(response)
        return response

    def _user_message(self, statement: str, earlier: Sequence[str], *, lead: str) -> str:
        """What phase B is asked to translate, and what it may look back at.

        The earlier steps are labelled as **reference** and the step to translate
        is named last, so the request cannot be read as "formalise any of these".
        Formalising a previous step would be a claim the current step does not
        make --- the failure mode the probe's own control cases watch for.
        """
        if not (self.step_context and earlier):
            return f"{lead}{statement}"
        preceding = "\n".join(f"- {text}" for text in earlier)
        return (
            "Passi precedenti della stessa soluzione, per riferimento. NON tradurre "
            f"questi: servono solo a sapere di quali oggetti parla il passo.\n{preceding}\n\n"
            f"{lead}{statement}"
        )

    def _claim_for(
        self,
        statement: str,
        claim_id: str,
        tally: EmissionTally,
        earlier: Sequence[str] = (),
        *,
        lead: str = "Passo da tradurre: ",
    ) -> FormalClaim | None:
        """One step to a claim, or to nothing with the reason counted."""
        response = self._ask(
            (
                ChatMessage(
                    role=MessageRole.SYSTEM,
                    content=self.formalise_prompt.as_system_message(
                        candidates=self.candidate_blocks
                    ),
                ),
                ChatMessage(
                    role=MessageRole.USER,
                    content=self._user_message(statement, earlier, lead=lead),
                ),
            ),
            tally,
        )
        if response is None:
            return None
        body, refusal = _reply_object(response)
        if body is None:
            _count_malformed(tally, refusal)
            return None

        formalisable = body.get("formalisable")
        if formalisable is False:
            tally.declined += 1
            return None
        if formalisable is not True:
            _count_malformed(tally, f"`formalisable` is {formalisable!r}, not a boolean")
            return None

        payload = body.get("claim")
        if not isinstance(payload, Mapping):
            _count_malformed(tally, "declared formalisable but carries no `claim` object")
            return None
        try:
            envelope = ClaimEnvelope.model_validate(dict(payload))
        except Exception as exc:  # pydantic raises ValidationError; be exact in the message
            _count_malformed(tally, f"the claim does not fit its kind's shape: {exc}"[:300])
            return None
        if envelope.kind not in self.emittable_kinds:
            tally.out_of_subset += 1
            tally.reasons.append(f"kind {envelope.kind.value} is outside the declared subset")
            return None

        tally.formalised += 1
        return FormalClaim(
            claim_id=claim_id,
            kind=envelope.kind,
            # Re-serialised from the validated envelope rather than echoing the
            # model's bytes: what the CAS reads is then exactly what was checked.
            expression=envelope.model_dump_json(exclude_none=True),
            syntax=ClaimSyntax.CLAIM_JSON,
        )

    def _claims_for_final(
        self,
        statement: str,
        prefix: str,
        tally: EmissionTally,
        n_sub_answers: int,
        earlier: Sequence[str] = (),
    ) -> tuple[FormalClaim, ...]:
        """The final step of an item that asks several questions.

        Every claim must declare which sub-answer it answers. A claim that does
        not is dropped, not paired by position: pairing by position is the
        assumption D34 exists to remove, and re-introducing it here rather than
        in the verifier would move it out of sight without making it true.

        A sub-answer nobody claims is a **gap**, counted apart. The verifier
        REFUTES it as a hole in the solution, which is the right reading --- the
        item asked something the solution did not put in checkable form --- and
        counting it as a malformed emission would blame the model for a limit of
        the claim IR.
        """
        response = self._ask(
            (
                ChatMessage(
                    role=MessageRole.SYSTEM,
                    content=self.formalise_prompt.as_system_message(
                        multi_answer=True, candidates=self.candidate_blocks
                    ),
                ),
                ChatMessage(
                    role=MessageRole.USER,
                    content=self._user_message(
                        statement,
                        earlier,
                        lead=(
                            f"Il problema pone {n_sub_answers} domande distinte.\n"
                            "Passo finale da tradurre: "
                        ),
                    ),
                ),
            ),
            tally,
        )
        if response is None:
            tally.gaps += n_sub_answers
            return ()

        def nothing_claimed(reason: str | None) -> tuple[FormalClaim, ...]:
            """Every early exit leaves the same hole, and must report it.

            `gaps` used to be raised only on the branch where the model declined,
            so a reply that was truncated or unparseable reported nought gaps
            while every sub-answer went unclaimed --- the same observable outcome
            described two different ways, and the smaller of the two was the
            wrong one. The tally exists to say how much never reached the CAS.
            """
            if reason is None:
                tally.declined += 1
            else:
                _count_malformed(tally, reason)
            tally.gaps += n_sub_answers
            return ()

        # The truncation risk is concentrated exactly here: the items that gain
        # most from a list are the ones with the most sub-answers --- up to ten
        # on U-MATH --- and they are the ones whose reply is likeliest to run out
        # of budget. `_reply_object` reports it rather than papering over it with
        # a bigger ceiling, so the rate is visible before anyone raises it.
        body, refusal = _reply_object(response)
        if body is None:
            return nothing_claimed(refusal)
        if body.get("formalisable") is False:
            return nothing_claimed(None)
        entries = body.get("claims")
        if not isinstance(entries, list) or not entries:
            return nothing_claimed("declared formalisable but carries no `claims` list")

        claims: list[FormalClaim] = []
        taken: set[int] = set()
        for position, entry in enumerate(entries):
            envelope, refusal = _one_final_claim(entry, position, n_sub_answers, taken)
            if envelope is None:
                _count_malformed(tally, refusal)
                continue
            if envelope.kind not in self.emittable_kinds:
                # Its own row: a kind outside the declared subset is neither
                # malformed nor accepted, and folding it into `malformed` would
                # blame the emission for a boundary the claim IR drew.
                tally.out_of_subset += 1
                tally.reasons.append(f"kind {envelope.kind.value} is outside the declared subset")
                continue
            assert envelope.sub_answer is not None  # `_one_final_claim` refuses otherwise
            taken.add(envelope.sub_answer)
            tally.formalised += 1
            claims.append(
                FormalClaim(
                    claim_id=f"{prefix}-a{envelope.sub_answer}",
                    kind=envelope.kind,
                    expression=envelope.model_dump_json(exclude_none=True),
                    syntax=ClaimSyntax.CLAIM_JSON,
                )
            )
        tally.gaps += n_sub_answers - len(taken)
        return tuple(claims)

    # -- the seam --------------------------------------------------------

    def solve(
        self,
        problem: str,
        *,
        item_id: str | None = None,
        n_sub_answers: int | None = None,
    ) -> Solution:
        return self._solve(problem, item_id, n_sub_answers, formalise=True)

    def write_steps(
        self,
        problem: str,
        *,
        item_id: str | None = None,
        n_sub_answers: int | None = None,
    ) -> Solution:
        """Phase A alone: the solution as steps, and no claim on any of them.

        For the arm of RQ2 in which the agent chooses which steps the CAS checks
        (D120). Phase B then runs only on what it chose (`formalise_steps`), and
        a step it did not choose never reaches the CAS inside the loop --- the
        runner formalises and checks those afterwards, for the measurement only.
        """
        return self._solve(
            problem, item_id, n_sub_answers, formalise=False, operation="write_steps"
        )

    def _solve(
        self,
        problem: str,
        item_id: str | None,
        n_sub_answers: int | None,
        *,
        formalise: bool,
        operation: str | None = None,
    ) -> Solution:
        identifier = item_id or "unknown"
        # Wall-clock over both phases, so a latency figure is what a student would
        # wait for rather than the sum of the calls' own timings.
        started = time.perf_counter()
        tally = EmissionTally()
        try:
            statements = self._statements(problem, tally.spend)
        except GenerationError as exc:
            exc.prompt_tokens = tally.spend.prompt_tokens
            exc.completion_tokens = tally.spend.completion_tokens
            exc.latency_ms = (time.perf_counter() - started) * 1000.0
            raise
        steps = self._formalise_from(
            statements, 0, identifier, tally, n_sub_answers, formalise=formalise
        )
        extra: dict[str, Any] = {
            "n_sub_answers": n_sub_answers,
            "emission": tally.as_dict(),
            "model_calls": tally.spend.calls,
        }
        if operation is not None:
            # Only when it is not `solve`: the control arm's provenance keeps
            # exactly the keys it had, so its config hash does not move.
            extra = {"operation": operation, **extra}

        return Solution(
            solution_id=f"prompted-{identifier}",
            item_id=identifier,
            steps=tuple(steps),
            latency_ms=(time.perf_counter() - started) * 1000.0,
            prompt_tokens=tally.spend.prompt_tokens,
            completion_tokens=tally.spend.completion_tokens,
            provenance=self._provenance(extra),
        )

    def _formalise_from(
        self,
        statements: Sequence[str],
        start: int,
        identifier: str,
        tally: EmissionTally,
        n_sub_answers: int | None,
        *,
        formalise: bool = True,
    ) -> list[SolutionStep]:
        """Phase B on `statements[start:]`, each against every step before it.

        `solve` starts at 0; `rewrite_from` starts where the kept steps end, so
        the steps it did not rewrite are not re-formalised --- their claims were
        already verified, and asking again could only change a verdict nobody
        was asked to change.

        `formalise=False` builds the steps without any claim: the arm of RQ2 in
        which the agent chooses what to verify (D120) sends to phase B only the
        steps it picked, afterwards, through `formalise_steps`.
        """
        # Only the final step is checked against the item's answers, so only it
        # needs one claim per sub-answer. Asking every step for a list would
        # spend calls on steps nothing pairs.
        multi = bool(n_sub_answers and n_sub_answers > 1)

        steps: list[SolutionStep] = []
        for index in range(start, len(statements)):
            statement = statements[index]
            is_final = index == len(statements) - 1
            prefix = f"{identifier}-s{index}"
            claims: tuple[FormalClaim, ...] = ()
            if self.formalise and formalise:
                # Only what the solution had already said at this point: a step
                # is translated against the derivation that led to it, never
                # against one that follows it.
                earlier = statements[:index]
                if is_final and multi:
                    assert n_sub_answers is not None  # narrowed by `multi`
                    claims = self._claims_for_final(
                        statement, prefix, tally, n_sub_answers, earlier
                    )
                else:
                    claim = self._claim_for(statement, f"{prefix}-c0", tally, earlier)
                    claims = (claim,) if claim is not None else ()
            steps.append(
                SolutionStep(
                    step_index=index,
                    statement=statement,
                    claims=claims,
                    is_final=is_final,
                )
            )
        return steps

    def _provenance(self, extra: Mapping[str, Any]) -> Any:
        """The generator's identity plus what this one operation did.

        One place, so `solve`, `reformalise_step` and `rewrite_from` cannot
        describe the same generator three ways. The tally rides with the
        solution, so a result file can say how much of this reasoning never
        reached the CAS and why.
        """
        return describe_component(
            self,
            component="agent",
            config_hash=canonical_hash(self._params),
            model_id=self.backend.model_id,
            model_version=self.backend.model_version,
            parameters={**self._params, **extra},
        )

    # -- RQ2: the two operations the loop asks for (D118) ------------------

    def reformalise_step(
        self,
        solution: Solution,
        step_index: int,
        note: str,
        *,
        n_sub_answers: int | None = None,
    ) -> Solution:
        """A copy of `solution` in which one step carries a freshly written claim.

        **Phase B again, on one step, and nothing else.** The step's text does
        not change and neither does any other step: they are the same objects in
        the copy. What the loop uses this for is a claim the CAS could not
        *read* --- `unparseable`, `unsupported_claim_kind` --- which is a defect
        in how the claim was written, not in the mathematics (D114). Rewriting
        the step would answer a question nobody asked.

        `note` is written by the loop and inserted between the reference steps
        and the step to translate. The generator does not compose it and does not
        inspect it: what may be said to the model after a verdict --- and above
        all what may not, the value a refutation carries --- is decided in one
        place, the loop, where it is tested (D114).

        The spend on the copy is **this call's alone**, never the solution's
        plus this: an attempt is priced by what producing it cost, and the loop
        is what sums attempts. A figure that already included the first pass
        would be counted twice the moment anything added them up.

        A final step answering several sub-questions is refused rather than
        handled. RQ2 runs on the GAL set, where an item IS one sub-question
        (D30), so that path would ship untested --- and an untested path in a
        component that writes claims is where a claim nobody checked comes from.
        """
        if not 0 <= step_index < len(solution.steps):
            raise ValueError(
                f"step {step_index} is not in a solution of {len(solution.steps)} step(s)"
            )
        if not note.strip():
            raise ValueError(
                "an empty note would ask the model to repeat the call that already "
                "failed, and whatever changed would be chance rather than repair"
            )
        target = solution.steps[step_index]
        if target.is_final and n_sub_answers is not None and n_sub_answers > 1:
            raise ValueError(
                "re-formalising a final step with several sub-answers is not supported: "
                "RQ2 scores the GAL set, where every item is one sub-question (D30)"
            )

        started = time.perf_counter()
        tally = EmissionTally()
        earlier = [step.statement for step in solution.steps[:step_index]]
        claim = self._claim_for(
            target.statement,
            f"{solution.item_id}-s{step_index}-c0",
            tally,
            earlier,
            lead=f"{note.strip()}\n\nPasso da tradurre: ",
        )
        replaced = target.model_copy(update={"claims": (claim,) if claim is not None else ()})
        steps = tuple(
            replaced if step.step_index == step_index else step for step in solution.steps
        )
        return solution.model_copy(
            update={
                "steps": steps,
                "latency_ms": (time.perf_counter() - started) * 1000.0,
                "prompt_tokens": tally.spend.prompt_tokens,
                "completion_tokens": tally.spend.completion_tokens,
                "provenance": self._provenance(
                    {
                        "operation": "reformalise_step",
                        "step_index": step_index,
                        "emission": tally.as_dict(),
                        "model_calls": tally.spend.calls,
                    }
                ),
            }
        )

    def rewrite_from(
        self,
        problem: str,
        solution: Solution,
        step_index: int,
        note: str,
        *,
        n_sub_answers: int | None = None,
        formalise: bool = True,
    ) -> Solution:
        """A copy of `solution` rewritten from `step_index` onwards.

        The steps before `step_index` are **kept, not regenerated**: they are
        the same objects in the copy, claims and all, and the model is shown
        them but asked only for what follows. It therefore cannot quietly alter
        a step that was already verified --- not because a check would catch it,
        but because nothing it writes can reach those steps. The loop calls this
        on the first refuted step (D118), and everything after that step depended
        on it, so everything after it is rewritten.

        `problem` is what the loop hands over, retrieved material included, in
        the same framing the control arm uses: the generator does not know
        whether there was a search, which is what keeps it one component in both
        arms. `note` is the loop's diagnosis, and the same rule holds as for
        `reformalise_step`: what it may say is decided and tested in the loop.

        Phase B runs on the new steps only, and the spend on the copy is this
        operation's alone. A rewrite may add at most what the kept steps leave of
        the twenty-step cap, so a solution cannot outgrow what one call is held
        to by being rewritten.
        """
        if not 0 <= step_index < len(solution.steps):
            raise ValueError(
                f"step {step_index} is not in a solution of {len(solution.steps)} step(s)"
            )
        if not note.strip():
            raise ValueError(
                "an empty note would ask for the same solution again, and whatever "
                "changed would be chance rather than repair"
            )
        kept = solution.steps[:step_index]
        started = time.perf_counter()
        tally = EmissionTally()
        try:
            new = self._ask_for_steps(
                self._rewrite_message(problem, kept, note),
                tally.spend,
                limit=self.max_steps - step_index,
            )
        except GenerationError as exc:
            exc.prompt_tokens = tally.spend.prompt_tokens
            exc.completion_tokens = tally.spend.completion_tokens
            exc.latency_ms = (time.perf_counter() - started) * 1000.0
            raise

        statements = [step.statement for step in kept] + list(new)
        rewritten = self._formalise_from(
            statements, step_index, solution.item_id, tally, n_sub_answers, formalise=formalise
        )
        return solution.model_copy(
            update={
                "steps": (*kept, *rewritten),
                "latency_ms": (time.perf_counter() - started) * 1000.0,
                "prompt_tokens": tally.spend.prompt_tokens,
                "completion_tokens": tally.spend.completion_tokens,
                "provenance": self._provenance(
                    {
                        "operation": "rewrite_from",
                        "step_index": step_index,
                        "formalised": formalise,
                        "n_sub_answers": n_sub_answers,
                        "emission": tally.as_dict(),
                        "model_calls": tally.spend.calls,
                    }
                ),
            }
        )

    def formalise_steps(
        self,
        solution: Solution,
        step_indices: Sequence[int],
        *,
        n_sub_answers: int | None = None,
    ) -> Solution:
        """A copy of `solution` in which the chosen steps carry claims from phase B.

        For two callers (D120): the loop, on the steps the agent chose to have
        checked, and the RQ2 runner, on the steps nobody chose, so that the
        measurement covers every step whatever the agent did. Each step is
        translated against the steps before it, as in `solve`, with the same
        prompt and the same rules: a declined or malformed emission leaves the
        step without a claim and is counted, never repaired.

        A step that already carries claims is refused: formalising it again
        without a reason is a second chance the other arms never get, and a step
        whose claim could not be read goes through `reformalise_step`, which
        says why. The spend on the copy is this operation's alone.
        """
        chosen = sorted(set(step_indices))
        if any(not 0 <= i < len(solution.steps) for i in chosen):
            raise ValueError(
                f"steps {chosen} are not all in a solution of {len(solution.steps)} step(s)"
            )
        already = [i for i in chosen if solution.steps[i].claims]
        if already:
            raise ValueError(
                f"steps {already} already carry claims; a claim that could not be read "
                "is re-formalised with `reformalise_step`, which says why"
            )
        multi = bool(n_sub_answers and n_sub_answers > 1)
        if multi and any(solution.steps[i].is_final for i in chosen):
            raise ValueError(
                "formalising a final step with several sub-answers is not supported: "
                "RQ2 scores the GAL set, where every item is one sub-question (D30)"
            )
        started = time.perf_counter()
        tally = EmissionTally()
        statements = [step.statement for step in solution.steps]
        replaced: dict[int, SolutionStep] = {}
        for index in chosen:
            claim = self._claim_for(
                statements[index], f"{solution.item_id}-s{index}-c0", tally, statements[:index]
            )
            replaced[index] = solution.steps[index].model_copy(
                update={"claims": (claim,) if claim is not None else ()}
            )
        return solution.model_copy(
            update={
                "steps": tuple(replaced.get(s.step_index, s) for s in solution.steps),
                "latency_ms": (time.perf_counter() - started) * 1000.0,
                "prompt_tokens": tally.spend.prompt_tokens,
                "completion_tokens": tally.spend.completion_tokens,
                "provenance": self._provenance(
                    {
                        "operation": "formalise_steps",
                        "step_indices": chosen,
                        "emission": tally.as_dict(),
                        "model_calls": tally.spend.calls,
                    }
                ),
            }
        )

    @staticmethod
    def _rewrite_message(problem: str, kept: Sequence[SolutionStep], note: str) -> str:
        """Phase A's user message for a rewrite: the problem, what stays, the note.

        The kept steps are numbered as the student would read them and labelled
        as not to be repeated: a model that repeated them would return a list
        whose first entries duplicate the kept ones, and the joined solution
        would state the same step twice. Wording measured by the probe on the new
        instruments before any scored run (D118), like every other prompt here.
        """
        parts = [problem.strip()]
        if kept:
            listed = "\n".join(f"{step.step_index + 1}. {step.statement}" for step in kept)
            parts.append(
                "Passi gia' scritti di questa soluzione, da NON ripetere e da NON "
                f"modificare:\n{listed}"
            )
        parts.append(note.strip())
        if kept:
            parts.append(
                f"Continua la soluzione dal passo {len(kept) + 1}: scrivi SOLO i passi "
                "nuovi, nello stesso formato."
            )
        else:
            parts.append("Scrivi di nuovo la soluzione, dall'inizio, nello stesso formato.")
        return "\n\n".join(parts)


# ---------------------------------------------------------------------------


def _digest(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _count_malformed(tally: EmissionTally, reason: str) -> None:
    """Record an emission that never becomes a claim."""
    tally.malformed += 1
    tally.reasons.append(reason)


def _decode(text: str) -> Any:
    """Parse the reply, tolerating a fence and nothing else.

    A fence is a formatting habit. Hunting for JSON inside prose is not
    tolerated: it would mean choosing which of several objects was the answer.
    """
    stripped = text.strip()
    if stripped.startswith("```"):
        body = stripped.split("\n", 1)[1] if "\n" in stripped else ""
        stripped = body.rsplit("```", 1)[0].strip() if "```" in body else body.strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise GenerationError(f"the reply is not JSON ({exc.msg})") from exc
