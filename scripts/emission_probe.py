#!/usr/bin/env python3
"""Ask a model to formalise steps whose correct formalisation is known.

    python scripts/emission_probe.py experiments/rq3_verification/config.yaml
    python scripts/emission_probe.py <config> --repeat 3 --csv out/emission.csv

**This measures the emission side of the generator, not the system.** The steps
in `eval_sets/generation/probes.yaml` are synthetic and hand-written; a figure
from here belongs in a sentence about how reliably a model fills in the claim
IR, never in a correctness table (D1).

It puts a number on something that stayed unmeasured until a backend existed
to ask: *what the model emits reliably*.

Three rates, kept apart because they fail for different reasons:

* **well formed** --- the emission parsed and the schema accepted it. This is the
  claim IR's own question: can a model fill in the form at all?
* **right kind** --- of those, how many named the operator the step actually
  asserts. A valid envelope of the wrong kind certifies the wrong thing, so a
  combined rate would hide the worse half.
* **CAS-readable** --- how many the verifier reads without abstaining with
  UNPARSEABLE. Schema acceptance and CAS acceptance are not the same event, and
  the gap between them is where the leaf parser and its four guards live.

And separately, the control: **declined correctly**. Most real steps assert no
computable quantity, so a model that formalises everything scores perfectly on
the formalisable cases while inventing claims for prose. Without the declined
rows nothing catches that.

**Candidate blocks measure a widening before anyone takes it.** `--candidates
geometry` asks the prompt to document kinds the generator may *not* emit in a
scored run, and runs the cases written for them. That is the only way the
question "should this kind be admitted?" gets an answer instead of an opinion: a
case cannot expect a kind the prompt never explained, so the prompt has to
describe it before the model can be asked. Admission stays a person's decision
(D48) --- what changes here is that it arrives with the rates in front of it. A
run without `--candidates` asks exactly the nine admitted kinds and skips every
candidate case, so the baseline stays reproducible.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import yaml  # noqa: E402

from linalg_rag.config import ComponentConfig  # noqa: E402
from linalg_rag.env_file import load_env_file  # noqa: E402
from linalg_rag.generation.prompted import (  # noqa: E402
    CANDIDATE_BLOCKS,
    FORMALISABLE_KINDS,
    EmissionTally,
    PromptedSolutionGenerator,
)
from linalg_rag.models.chat_backend import BackendError  # noqa: E402
from linalg_rag.models.registry import build_component  # noqa: E402
from linalg_rag.safety import assert_not_versioned  # noqa: E402
from linalg_rag.types import (  # noqa: E402
    AbstentionReason,
    ClaimKind,
    FormalClaim,
    VerificationOutcome,
)

REPO = Path(__file__).resolve().parent.parent
DEFAULT_PROBES = REPO / "eval_sets/generation/probes.yaml"


class ProbeError(ValueError):
    """The probe file does not describe what it claims to."""


@dataclass(frozen=True)
class Probe:
    id: str
    statement: str
    expected_kind: ClaimKind | None
    why: str
    #: Multi-answer cases only: how many questions the step answers, and which
    #: kind belongs at each declared index. A model that reorders puts the right
    #: kinds under the wrong indices, which is exactly the failure the
    #: declaration was supposed to remove and which position-pairing hid.
    n_sub_answers: int | None = None
    expected_by_sub: dict[int, ClaimKind] | None = None
    #: The candidate block this case needs the prompt to document. `None` for a
    #: case about the admitted subset, which every run asks.
    requires_block: str | None = None
    #: Steps the solution had already written when this one was reached (D63).
    #: Phase B sees them as reference; a case with none is the isolated-step
    #: condition every other case measures.
    earlier_steps: tuple[str, ...] = ()
    #: What the CAS must answer on a CORRECT formalisation of this step (D106).
    #: Optional, and the reason it exists: the rates above ask whether the kind
    #: is right and whether the CAS can read the claim --- a refutation counts as
    #: "read" --- so a formalisation with the right kind and the wrong content
    #: (a plane's normal in `directions`, a conic's mixed term halved) passed
    #: every column while being exactly the defect the human audit found. On a
    #: step that is true, the correct claim verifies; that is checkable, and it
    #: is the only column here that sees a wrong filling of the right form.
    expected_outcome: VerificationOutcome | None = None

    @property
    def is_multi(self) -> bool:
        return self.n_sub_answers is not None

    @property
    def should_decline(self) -> bool:
        return not self.is_multi and self.expected_kind is None


def askable_kinds(blocks: Sequence[str]) -> frozenset[ClaimKind]:
    """What the prompt documents under these candidate blocks, plus the admitted
    subset. A block nobody defined is refused here rather than producing a run
    that measured fewer kinds than its command line named."""
    unknown = sorted(set(blocks) - set(CANDIDATE_BLOCKS))
    if unknown:
        raise ProbeError(
            f"no candidate block named {unknown}; the blocks are {sorted(CANDIDATE_BLOCKS)}"
        )
    return FORMALISABLE_KINDS.union(*(CANDIDATE_BLOCKS[block] for block in blocks))


def _expected_kind(raw_name: Any, identifier: str, askable: frozenset[ClaimKind]) -> ClaimKind:
    """A declared kind, refused unless it is one the prompt actually asks for.

    A case can only expect what was asked for: a probe expecting a kind the
    prompt never documented would score the model against a target nobody named,
    and count the miss against emission reliability. `askable` widens with the
    candidate blocks the run turned on --- which is the whole mechanism: the
    prompt describes the kind, so the case may expect it, while
    `FORMALISABLE_KINDS` still decides what a *scored* run may emit (D48).
    """
    try:
        parsed = ClaimKind(str(raw_name))
    except ValueError as exc:
        raise ProbeError(f"{identifier}: {raw_name!r} is not a ClaimKind") from exc
    if parsed not in askable:
        raise ProbeError(
            f"{identifier}: expects {parsed.value}, which no block asked for. A case can "
            "only expect what the prompt documents; name its block in `requires_block`."
        )
    return parsed


def _expected_kinds(
    entry: dict[str, Any], identifier: str, askable: frozenset[ClaimKind]
) -> tuple[ClaimKind | None, dict[int, ClaimKind] | None]:
    """What one case expects: a single kind, a kind per sub-answer, or neither.

    Neither is legitimate and is the control that matters: a case that expects
    nothing is one the model must **decline**, and a probe set without those
    scores a model which formalises everything as perfect.
    """
    n_sub = entry.get("n_sub_answers")
    if n_sub is None:
        declared = entry.get("expected_kind")
        return (None if declared is None else _expected_kind(declared, identifier, askable)), None

    mapping = entry.get("expected_kinds_by_sub_answer")
    if not isinstance(mapping, dict) or not mapping:
        raise ProbeError(
            f"{identifier}: a multi-answer case must say which kind belongs at "
            "each index, or nothing checks the ordering it exists to check"
        )
    by_sub = {int(k): _expected_kind(v, identifier, askable) for k, v in mapping.items()}
    if sorted(by_sub) != list(range(int(n_sub))):
        raise ProbeError(f"{identifier}: indices {sorted(by_sub)} do not cover 0..{int(n_sub) - 1}")
    return None, by_sub


def _one_probe(
    entry: object, position: int, seen: set[str], path: Path | str, askable: frozenset[ClaimKind]
) -> Probe:
    """One case, fully validated. Every refusal names the case rather than the row."""
    if not isinstance(entry, dict) or "id" not in entry:
        raise ProbeError(f"{path}: case at position {position} has no id")
    identifier = str(entry["id"])
    if identifier in seen:
        raise ProbeError(f"duplicate case id {identifier!r}")
    for required in ("statement", "why"):
        if not str(entry.get(required, "")).strip():
            raise ProbeError(f"{identifier}: {required} is missing or empty")

    block = entry.get("requires_block")
    if block is not None and str(block) not in CANDIDATE_BLOCKS:
        raise ProbeError(f"{identifier}: requires_block {block!r} names no candidate block")

    kind, by_sub = _expected_kinds(entry, identifier, askable)
    n_sub = entry.get("n_sub_answers")
    earlier = entry.get("earlier_steps") or ()
    if not isinstance(earlier, list | tuple) or any(not str(t).strip() for t in earlier):
        raise ProbeError(f"{identifier}: earlier_steps must be a list of non-empty statements")
    raw_outcome = entry.get("expected_outcome")
    expected_outcome: VerificationOutcome | None = None
    if raw_outcome is not None:
        allowed = {VerificationOutcome.VERIFIED.value, VerificationOutcome.REFUTED.value}
        if str(raw_outcome) not in allowed:
            raise ProbeError(
                f"{identifier}: expected_outcome must be one of {sorted(allowed)}, "
                f"got {raw_outcome!r}"
            )
        if kind is None:
            # A declined case has no claim to judge, and a multi-answer case has
            # several: an expected outcome there would be a column that can
            # never be read, which reads as a pass.
            raise ProbeError(
                f"{identifier}: expected_outcome needs a single expected kind to judge"
            )
        expected_outcome = VerificationOutcome(str(raw_outcome))
    return Probe(
        identifier,
        str(entry["statement"]).strip(),
        kind,
        str(entry["why"]),
        n_sub_answers=None if n_sub is None else int(n_sub),
        expected_by_sub=by_sub,
        requires_block=None if block is None else str(block),
        earlier_steps=tuple(str(t).strip() for t in earlier),
        expected_outcome=expected_outcome,
    )


def load_probes(
    path: Path | str = DEFAULT_PROBES, *, blocks: Sequence[str] = ()
) -> tuple[Probe, ...]:
    """The hand-written probe set, or a refusal naming what is wrong with it.

    `provenance: hand_written` is required and not a formality: these steps are
    written for this file and carry no corpus text, so anything else must declare
    where it came from before a figure is scored against it.

    A case belonging to a block this run did not turn on is **skipped**, not
    refused: the file has to keep loading for a plain run, or adding candidate
    cases would break the measurement of the admitted subset.
    """
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("cases"), list):
        raise ProbeError(f"{path}: expected a mapping with a `cases` list")
    if raw.get("provenance") != "hand_written":
        raise ProbeError(
            f"{path}: provenance is {raw.get('provenance')!r}. These steps are written for "
            "this file and carry no corpus text; anything else must declare its source."
        )

    askable = askable_kinds(blocks)
    every_block = askable_kinds(sorted(CANDIDATE_BLOCKS))
    wanted = set(blocks)
    probes: list[Probe] = []
    seen: set[str] = set()
    for position, entry in enumerate(raw["cases"]):
        block = entry.get("requires_block") if isinstance(entry, dict) else None
        probe = _one_probe(
            entry,
            position,
            seen,
            path,
            # A case from a block that is off is validated against everything it
            # could ever have asked for, then dropped. Validating it against
            # this run's narrower set would refuse the file for a case the run
            # is not going to ask.
            askable if block is None or str(block) in wanted else every_block,
        )
        seen.add(probe.id)
        if probe.requires_block is not None and probe.requires_block not in wanted:
            continue
        probes.append(probe)
    if not probes:
        raise ProbeError(f"{path}: no cases")
    return tuple(probes)


# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Outcome:
    probe: Probe
    declined: bool
    kind: ClaimKind | None
    well_formed: bool
    cas_readable: bool | None
    detail: str
    #: Multi-answer cases: what the model declared, index to kind.
    emitted_by_sub: dict[int, ClaimKind] | None = None
    #: The formalisation call never returned. Its own field because every rate
    #: here is about what a model produced, and nobody was asked --- scoring it
    #: as "malformed", or as a declined case having invented something, blames
    #: the model for the network. That is the conflation the generator's own
    #: `unreachable` count exists to prevent, and this file repeated it until a
    #: flaky endpoint made it visible.
    unreachable: bool = False
    #: What the CAS answered on the emitted claim, single-answer cases only.
    cas_outcome: VerificationOutcome | None = None

    @property
    def outcome_agrees(self) -> bool | None:
        """Did the CAS answer what a correct formalisation must get? `None` when the
        case declares no expected outcome or no claim arrived to be judged."""
        if self.probe.expected_outcome is None or self.cas_outcome is None:
            return None
        return self.cas_outcome is self.probe.expected_outcome

    @property
    def misplaced(self) -> tuple[int, ...]:
        """Indices that were claimed, and claimed with the wrong kind.

        **A claim that never arrived is not a claim in the wrong place**, and
        this used to conflate them: `order_agrees` asked whether every expected
        index carried its kind, so a case where the second claim was malformed
        reported "ORDINE SBAGLIATO". The two failures are opposite in
        consequence --- a missing claim leaves a gap and the sub-answer
        abstains, while a *misplaced* one lands under another question and can
        refute a correct answer, which is the risk D34 exists to remove --- so
        reading one as the other would raise a false alarm about the assumption
        the multi-answer rows are there to check.
        """
        expected = self.probe.expected_by_sub or {}
        emitted = self.emitted_by_sub or {}
        return tuple(
            index
            for index, kind in expected.items()
            if index in emitted and emitted[index] is not kind
        )

    @property
    def order_agrees(self) -> bool | None:
        """Did every claim that arrived carry the kind that belongs at its index?

        `None` for a single-answer case. Completeness is a separate question,
        counted by `multi_complete`: a declaration is only better than pairing
        by position if the declaration is *right*, and that is what this asks.
        """
        if self.probe.expected_by_sub is None or self.emitted_by_sub is None:
            return None
        return not self.misplaced

    @property
    def right_kind(self) -> bool:
        return self.kind is not None and self.kind is self.probe.expected_kind

    @property
    def verdict(self) -> str:
        if self.unreachable:
            return "backend irraggiungibile"
        if self.probe.is_multi:
            emitted = self.emitted_by_sub or {}
            expected = self.probe.expected_by_sub or {}
            if not emitted:
                return "nessun claim"
            if self.misplaced:
                return f"ORDINE SBAGLIATO (indici {list(self.misplaced)})"
            if self.cas_readable is False:
                return "ordine giusto, CAS non le legge"
            if len(emitted) == len(expected):
                return "tutte, nell'ordine giusto"
            return f"ordine giusto, {len(emitted)}/{len(expected)} emesse"
        if self.probe.should_decline:
            return "declinato (giusto)" if self.declined else f"INVENTA {self.kind}"
        if self.declined:
            return "declinato (mancato)"
        if not self.well_formed:
            return "malformato"
        if not self.right_kind:
            return f"kind sbagliato: {self.kind.value if self.kind else '?'}"
        return self._verdict_of_right_kind()

    def _verdict_of_right_kind(self) -> str:
        """Right kind on a single-answer case: can the CAS read it, and does it agree."""
        if not self.cas_readable:
            return "kind giusto, CAS non lo legge"
        if self.outcome_agrees is False:
            assert self.cas_outcome is not None
            return f"kind giusto, ESITO SBAGLIATO: {self.cas_outcome.value}"
        return "formalizzato"


def _cas_reads(verifier: Any, claim: FormalClaim) -> tuple[bool, str, VerificationOutcome]:
    """Whether the verifier could read the claim at all, and why not.

    UNPARSEABLE is the verifier saying it never got as far as the mathematics.
    Any other outcome, REFUTED included, means it read the claim --- being wrong
    is not the same event as being unreadable, and merging them would report the
    claim IR as working wherever the model happened to be right.
    """
    result = verifier.verify(claim)
    unreadable = (
        result.outcome is VerificationOutcome.ABSTAINED
        and result.abstention_reason is AbstentionReason.UNPARSEABLE
    )
    return (
        not unreadable,
        "" if not unreadable else (result.detail or "")[:90],
        result.outcome,
    )


def run_probe(generator: PromptedSolutionGenerator, verifier: Any, probe: Probe) -> Outcome:
    """One step through phase B, then through the CAS's reading path."""
    tally = EmissionTally()
    if probe.is_multi:
        assert probe.n_sub_answers is not None
        claims = generator._claims_for_final(
            probe.statement,
            f"probe-{probe.id}",
            tally,
            probe.n_sub_answers,
            probe.earlier_steps,
        )
        emitted: dict[int, ClaimKind] = {}
        # Named apart from the single-claim branch below on purpose: that one
        # binds a `FormalClaim | None`, and sharing the name made the two
        # branches share an inferred type, so the None check below read as
        # dead to a type checker while being the branch's whole point.
        for emitted_claim in claims:
            declared = json.loads(emitted_claim.expression).get("sub_answer")
            if declared is not None:
                emitted[int(declared)] = emitted_claim.kind
        # Read by the CAS as well, which this branch used to skip: it reported
        # `cas_readable=None` and the rate quietly excluded the multi-answer path
        # --- the one just enabled, and the one carrying most of U-MATH's
        # checkable sub-answers. Schema acceptance is not CAS acceptance, which
        # is the whole reason these are three rates and not one.
        readings = [_cas_reads(verifier, claim) for claim in claims]
        unreadable = [detail for readable, detail, _ in readings if not readable]
        return Outcome(
            probe=probe,
            declined=tally.declined > 0,
            kind=None,
            well_formed=bool(claims),
            cas_readable=(bool(claims) and not unreadable) if claims else None,
            detail=unreadable[0] if unreadable else (tally.reasons[0] if tally.reasons else ""),
            emitted_by_sub=emitted,
            unreachable=tally.unreachable > 0,
        )
    claim = generator._claim_for(probe.statement, f"probe-{probe.id}", tally, probe.earlier_steps)
    if claim is None:
        return Outcome(
            probe=probe,
            declined=tally.declined > 0,
            kind=None,
            well_formed=tally.declined > 0,
            cas_readable=None,
            detail=tally.reasons[0] if tally.reasons else "",
            unreachable=tally.unreachable > 0,
        )

    readable, detail, outcome = _cas_reads(verifier, claim)
    return Outcome(
        probe=probe,
        declined=False,
        kind=claim.kind,
        well_formed=True,
        cas_readable=readable,
        detail=detail,
        cas_outcome=outcome,
    )


def summarise(outcomes: list[Outcome]) -> dict[str, Any]:
    # A case nobody was asked about belongs in no rate about what a model
    # produced. It is counted on its own line so the denominators stay honest
    # rather than quietly shrinking.
    answered = [o for o in outcomes if not o.unreachable]
    multi = [o for o in answered if o.probe.is_multi]
    formalisable = [o for o in answered if not o.probe.should_decline and not o.probe.is_multi]
    declinable = [o for o in answered if o.probe.should_decline]
    attempted = [o for o in formalisable if not o.declined]
    return {
        "formalisable": len(formalisable),
        "attempted": len(attempted),
        "well_formed": sum(1 for o in attempted if o.well_formed),
        "right_kind": sum(1 for o in attempted if o.right_kind),
        "cas_readable": sum(1 for o in attempted if o.cas_readable),
        "declined_when_it_should_not": sum(1 for o in formalisable if o.declined),
        "declinable": len(declinable),
        "declined_correctly": sum(1 for o in declinable if o.declined),
        "invented": sum(1 for o in declinable if not o.declined),
        "multi": len(multi),
        "order_agrees": sum(1 for o in multi if o.order_agrees),
        "multi_complete": sum(
            1
            for o in multi
            if o.order_agrees and len(o.emitted_by_sub or {}) == len(o.probe.expected_by_sub or {})
        ),
        "multi_cas_readable": sum(1 for o in multi if o.cas_readable),
        # Over the cases that DECLARE an expected outcome and produced a claim of
        # the right kind: a wrong kind or no claim is already its own failure in
        # the rows above, and counting it again here would charge it twice.
        "with_expected_outcome": sum(
            1 for o in attempted if o.probe.expected_outcome is not None and o.right_kind
        ),
        "outcome_as_expected": sum(1 for o in attempted if o.right_kind and o.outcome_agrees),
        "unreachable": sum(1 for o in outcomes if o.unreachable),
    }


def _write_csv(path: Path, attempts: list[tuple[Probe, list[Outcome], str]]) -> None:
    """One row per case, including the ones that never produced an outcome.

    Carries what the printed summary carries --- see `judge_probe._write_csv`
    for why the stability columns and the error row are here rather than only on
    screen.
    """
    assert_not_versioned(path, reason="emission probe results")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "case_id",
                "requires_block",
                "expected_kind",
                "n_sub_answers",
                "emitted_kind",
                "emitted_by_sub",
                "declined",
                "well_formed",
                "cas_readable",
                "expected_outcome",
                "cas_outcome",
                "verdict",
                "repeats",
                "stable",
                "observed",
                "detail",
                "error",
            ]
        )
        for probe, repeats, error in attempts:
            observed = sorted({o.verdict for o in repeats})
            first = repeats[0] if repeats else None
            # The DETAIL comes from the first repetition that failed, which need
            # not be the first repetition. `repeats[0].detail` left a case that
            # only fails on the second or third run with no reason recorded at
            # all --- and an unstable case is exactly the one whose reason is
            # worth having. Same class as the rate that used to be taken over
            # the cases that came back.
            detail = next((o.detail for o in repeats if o.detail), "")
            by_sub = (
                ""
                if first is None or not first.emitted_by_sub
                else " ".join(
                    f"{index}:{kind.value}" for index, kind in sorted(first.emitted_by_sub.items())
                )
            )
            writer.writerow(
                [
                    probe.id,
                    probe.requires_block or "",
                    probe.expected_kind.value if probe.expected_kind else "",
                    probe.n_sub_answers or "",
                    (first.kind.value if first and first.kind else ""),
                    by_sub,
                    first.declined if first else "",
                    first.well_formed if first else "",
                    "" if first is None or first.cas_readable is None else first.cas_readable,
                    probe.expected_outcome.value if probe.expected_outcome else "",
                    first.cas_outcome.value if first and first.cas_outcome else "",
                    first.verdict if first else "",
                    len(repeats),
                    "" if len(repeats) < 2 else (len(observed) == 1),
                    " | ".join(observed),
                    detail,
                    error or ("backend unreachable" if first and first.unreachable else ""),
                ]
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="an experiments/rq*/config.yaml naming an agent")
    parser.add_argument("--model", default=None, help="override the config's model_id")
    parser.add_argument("--probes", default=str(DEFAULT_PROBES))
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument(
        "--candidates",
        action="append",
        default=[],
        metavar="BLOCK",
        choices=sorted(CANDIDATE_BLOCKS),
        help=(
            "ask the prompt to document a candidate block and run its cases. "
            "Measures kinds a scored run may NOT emit: admission is a separate "
            "decision, taken by a person once these figures exist (D48)."
        ),
    )
    parser.add_argument("--repeat", type=int, default=1, help="see scripts/judge_probe.py")
    parser.add_argument("--csv", default=None)
    parser.add_argument("--check-only", action="store_true")
    return parser


def build_stack(
    config_path: str, *, model: str | None, blocks: Sequence[str] = ()
) -> tuple[Any, Any, Any] | None:
    """The backend, generator and verifier the config names, or ``None``.

    All three, because the probe measures the emission side end to end: a claim
    is well formed only if the CAS can also read it, and asking the generator
    alone would score a payload nothing ever tried to consume.
    """
    load_env_file()
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    if model:
        raw["llm_backend"]["params"]["model_id"] = model
    if blocks:
        # Set here rather than in the config: the config is the *scored* run's
        # architecture, and a candidate block belongs to this measurement only.
        raw["agent"].setdefault("params", {})["candidate_blocks"] = list(blocks)
    backend = build_component("llm_backend", ComponentConfig(**raw["llm_backend"]))
    generator = build_component("agent", ComponentConfig(**raw["agent"]), backend=backend)
    verifier = build_component("verifier", ComponentConfig(**raw["verifier"]))
    if backend is None or generator is None or verifier is None:
        return None
    return backend, generator, verifier


def run_one_case(
    generator: Any, verifier: Any, probe: Probe, *, repeat: int
) -> tuple[list[Outcome], str]:
    """Run one case ``repeat`` times, stopping at the first unreachable call.

    Both the outcomes and the error come back: a case the record omits is a case
    a reader cannot tell was attempted, which is how a model that answered a
    third of its set once read as the best of four.
    """
    repeats: list[Outcome] = []
    for _ in range(max(1, repeat)):
        try:
            repeats.append(run_probe(generator, verifier, probe))
        except BackendError as exc:
            print(f"{probe.id:<26} ERRORE: {str(exc)[:45]}", flush=True)
            return repeats, f"{type(exc).__name__}: {exc}"[:200]
    return repeats, ""


def report_case(probe: Probe, repeats: Sequence[Outcome]) -> bool:
    """Print one row; say whether the verdict moved between repetitions.

    **Instability is read over the repetitions that ANSWERED.** An unreachable
    call carries a verdict of its own, so a case answered twice the same way and
    dropped once used to come back "unstable" --- reporting that the model
    changed its mind where the endpoint had dropped a call. On a run that lost 30
    of 83 calls to HTTP 429 that inflated the count to 49 of 83 and made the
    figure unreadable. Same defect the probe already had once, in the rates
    taken over the cases that came back: a loss is not an observation, and it
    belongs on its own line (D2).
    """
    outcome = repeats[0]  # the first run is the one counted
    if probe.is_multi:
        expected = f"{probe.n_sub_answers} claim"
    else:
        expected = probe.expected_kind.value if probe.expected_kind else "(declinare)"
    print(f"{probe.id:<26} {expected:<20} {outcome.verdict:<34}", flush=True)
    if outcome.detail:
        print(f"{'':<26}   -> {outcome.detail}", flush=True)
    answered = [o for o in repeats if not o.unreachable]
    return len({o.verdict for o in answered}) > 1


def report_summary(outcomes: Sequence[Outcome], unstable: Sequence[str], *, repeat: int) -> None:
    """Every rate over the denominator it belongs to, and none over an empty one."""
    s = summarise(list(outcomes))

    def rate(numerator: int, denominator: int) -> str:
        """`0/0` reads as a failure. An empty denominator has no rate to report."""
        return f"{numerator}/{denominator}" if denominator else "-- (nessun caso)"

    print("\n--- riepilogo (lato emissione, non una misura del sistema) ---")
    print(f"  ben formati        {rate(s['well_formed'], s['attempted'])} dei tentati")
    print(f"  kind corretto      {rate(s['right_kind'], s['attempted'])}")
    print(f"  letti dal CAS      {rate(s['cas_readable'], s['attempted'])}")
    if s["with_expected_outcome"]:
        print(
            f"  esito atteso       {rate(s['outcome_as_expected'], s['with_expected_outcome'])}"
            "   <- il contenuto, non solo la forma"
        )
    print(f"  declinati a torto  {rate(s['declined_when_it_should_not'], s['formalisable'])}")
    print(f"  declinati a ragione {rate(s['declined_correctly'], s['declinable'])}")
    print(f"  claim inventati    {rate(s['invented'], s['declinable'])}   <- il controllo")
    if s["multi"]:
        print(
            f"  ordine dichiarato giusto  {rate(s['order_agrees'], s['multi'])}   <- l'assunzione"
        )
        print(f"  e tutte le sotto-risposte {rate(s['multi_complete'], s['multi'])}")
        print(f"  lette dal CAS             {rate(s['multi_cas_readable'], s['multi'])}")
    if s["unreachable"]:
        print(
            f"  backend irraggiungibile   {s['unreachable']}/{len(outcomes)}  (fuori da ogni tasso)"
        )
    if repeat > 1:
        print(f"  casi instabili su {repeat} ripetizioni  {len(unstable)}/{len(outcomes)}")
        if unstable:
            print(f"    {', '.join(unstable)}")
    kinds = Counter(o.kind.value for o in outcomes if o.kind)
    if kinds:
        print(f"  kind emessi        {dict(kinds)}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    blocks = tuple(dict.fromkeys(args.candidates))
    probes = load_probes(args.probes, blocks=blocks)
    if args.case:
        probes = tuple(p for p in probes if p.id in set(args.case))
        if not probes:
            print("nessun caso corrisponde a --case", file=sys.stderr)
            return 2
    if args.check_only:
        print(f"{len(probes)} casi, coerenti con il sottoinsieme dichiarato")
        return 0

    stack = build_stack(args.config, model=args.model, blocks=blocks)
    if stack is None:
        print("il config deve nominare llm_backend, agent e verifier", file=sys.stderr)
        return 2
    backend, generator, verifier = stack

    print(f"modello : {backend.model_id}")
    print(f"prompt  : formalise v{generator.formalise_prompt.version}")
    # Which subset was asked for, always --- a rate read without it would be
    # taken for a property of the admitted nine.
    print(f"blocchi : {', '.join(blocks) if blocks else '(nessuno: solo i kind ammessi)'}")
    print(f"casi    : {len(probes)}\n")
    print(f"{'caso':<26} {'atteso':<20} {'esito':<34}")
    print("-" * 84)

    outcomes: list[Outcome] = []
    unstable: list[str] = []
    attempts: list[tuple[Probe, list[Outcome], str]] = []
    for probe in probes:
        repeats, error = run_one_case(generator, verifier, probe, repeat=args.repeat)
        attempts.append((probe, repeats, error))
        if not repeats:
            continue
        outcomes.append(repeats[0])
        if report_case(probe, repeats):
            unstable.append(probe.id)

    if args.csv:
        _write_csv(Path(args.csv), attempts)
        print(f"\nscritto {args.csv}")
    if not outcomes:
        return 1
    report_summary(outcomes, unstable, repeat=args.repeat)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
