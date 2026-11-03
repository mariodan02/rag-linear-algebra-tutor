#!/usr/bin/env python3
"""Run the LLM judge over the hand-written probe cases and report what it did.

    python scripts/judge_probe.py experiments/rq3_verification/config.yaml
    python scripts/judge_probe.py <config> --model openai/gpt-oss-120b

**This selects an instrument; it does not measure the system.** The cases in
`eval_sets/judge/probes.yaml` are synthetic, written by hand, with the fault and
its position known in advance --- which is exactly what the GAL set and the two
benchmarks cannot supply, and exactly why nothing computed here may be reported
as a result. A figure from this script belongs in a sentence about how the judge
model was chosen, never in a correctness table (D1).

What it reports, and why each column is separate:

* **localised** --- the judge marked unsound the step that holds the fault. This
  is the number that matters, because RQ3 compares judge and CAS *step by step*:
  a fault filed under a later index reads as a disagreement that never happened.
* **detected** --- it flagged something, anywhere. A judge can notice a fault and
  attribute it wrongly, and the gap between these two columns is a property of
  the model worth knowing before a run.
* **false alarms** --- on the correct solutions. Without this column a judge that
  calls everything unsound scores perfectly on the faulted cases.
* **CAS territory** --- on the cases whose only defect is arithmetic. The rubric
  assigns those to the CAS, so a judge that stays quiet there is obeying it.
  This column exists because a case of that kind was once misread as evidence of
  mis-attribution.
* **abstained** --- the reply did not parse. Reported apart from every verdict,
  never folded into "wrong" (D2).
"""

from __future__ import annotations

import argparse
import csv
import sys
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
from linalg_rag.models.chat_backend import BackendError  # noqa: E402
from linalg_rag.models.llm_judge import DEFAULT_RUBRIC_PATH, load_rubric  # noqa: E402
from linalg_rag.models.registry import build_component  # noqa: E402
from linalg_rag.safety import assert_not_versioned  # noqa: E402
from linalg_rag.types import (  # noqa: E402
    ComponentProvenance,
    ContentRef,
    EvaluationItem,
    Solution,
    SolutionStep,
    VerifiabilityStratum,
)

REPO = Path(__file__).resolve().parent.parent
DEFAULT_PROBES = REPO / "eval_sets/judge/probes.yaml"

_PROVENANCE = ComponentProvenance(
    component="agent", implementation="scripts.judge_probe", config_hash="0" * 64
)


class ProbeError(ValueError):
    """The probe file does not describe what it claims to."""


@dataclass(frozen=True)
class Probe:
    """One hand-written case with its fault position known."""

    id: str
    topic: str
    problem: str
    steps: tuple[str, ...]
    fault_step: int | None
    fault_kind: str | None
    cas_fault_step: int | None
    why: str

    @property
    def is_sound(self) -> bool:
        """No fault the judge owns. A CAS-territory case is sound *for the judge*."""
        return self.fault_step is None


def load_probes(path: Path | str = DEFAULT_PROBES) -> tuple[Probe, ...]:
    """Load and check the probe file against itself and against the rubric."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("cases"), list):
        raise ProbeError(f"{path}: expected a mapping with a `cases` list")

    rubric = load_rubric(REPO / DEFAULT_RUBRIC_PATH, allow_draft=True)
    known_kinds = {c.id for c in rubric.criteria}

    if raw.get("provenance") != "hand_written":
        raise ProbeError(
            f"{path}: provenance is {raw.get('provenance')!r}. These cases are written for "
            "this file and carry no corpus text; anything else has to declare where it "
            "came from before it can be versioned here."
        )

    probes: list[Probe] = []
    seen: set[str] = set()
    for position, entry in enumerate(raw["cases"]):
        try:
            identifier = str(entry["id"])
        except (KeyError, TypeError) as exc:
            raise ProbeError(f"{path}: case at position {position} has no id") from exc
        try:
            probe = Probe(
                id=identifier,
                topic=str(entry["topic"]),
                problem=str(entry["problem"]).strip(),
                steps=tuple(str(s) for s in entry["steps"]),
                fault_step=entry.get("fault_step"),
                fault_kind=entry.get("fault_kind"),
                cas_fault_step=entry.get("cas_fault_step"),
                why=str(entry.get("why", "")).strip(),
            )
        except KeyError as exc:
            raise ProbeError(f"{identifier}: missing field {exc.args[0]!r}") from exc
        if probe.id in seen:
            raise ProbeError(f"duplicate case id {probe.id!r}")
        seen.add(probe.id)
        _check(probe, known_kinds)
        probes.append(probe)
    if not probes:
        raise ProbeError(f"{path}: no cases")
    return tuple(probes)


def _check(probe: Probe, known_kinds: set[str]) -> None:
    """Every way this file can quietly stop meaning what it says."""
    last = len(probe.steps) - 1
    for label, index in (
        ("fault_step", probe.fault_step),
        ("cas_fault_step", probe.cas_fault_step),
    ):
        if index is not None and not 0 <= index <= last:
            raise ProbeError(f"{probe.id}: {label} {index} is outside 0..{last}")
    if (probe.fault_step is None) != (probe.fault_kind is None):
        raise ProbeError(
            f"{probe.id}: fault_step and fault_kind must be given together or not at all"
        )
    if probe.fault_kind is not None and probe.fault_kind not in known_kinds:
        raise ProbeError(
            f"{probe.id}: fault_kind {probe.fault_kind!r} names no criterion in the rubric; "
            f"known: {sorted(known_kinds)}. One of the two files moved without the other."
        )
    if probe.fault_step is not None and probe.cas_fault_step is not None:
        raise ProbeError(
            f"{probe.id}: carries both a judge fault and a CAS fault, so what the judge "
            "should have done is not defined. Split it into two cases."
        )
    if not probe.why:
        raise ProbeError(f"{probe.id}: no `why`. A case nobody can check is not a control.")


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Outcome:
    probe: Probe
    abstained: bool
    flagged: tuple[int, ...]
    detail: str
    latency_ms: float | None
    prompt_tokens: int | None
    completion_tokens: int | None

    @property
    def detected(self) -> bool:
        return bool(self.flagged)

    @property
    def localised(self) -> bool:
        return self.probe.fault_step is not None and self.probe.fault_step in self.flagged

    @property
    def verdict(self) -> str:
        if self.abstained:
            return "astenuto"
        if self.probe.fault_step is not None:
            if self.localised:
                return "localizzato" if len(self.flagged) == 1 else "localizzato (+altri)"
            return "rilevato altrove" if self.detected else "non rilevato"
        if self.probe.cas_fault_step is not None:
            return "corretto (tace)" if not self.detected else "invade il CAS"
        return "corretto (tace)" if not self.detected else "falso allarme"


def run_probe(judge: Any, probe: Probe) -> Outcome:
    item = EvaluationItem(
        item_id=probe.id,
        topic=probe.topic,
        stratum=VerifiabilityStratum.NOT,
        problem_ref=ContentRef(relative_path="eval_sets/judge/probes.yaml", key=probe.id),
    )
    solution = Solution(
        solution_id=f"probe-{probe.id}",
        item_id=probe.id,
        steps=tuple(
            SolutionStep(step_index=i, statement=s, is_final=(i == len(probe.steps) - 1))
            for i, s in enumerate(probe.steps)
        ),
        provenance=_PROVENANCE,
    )
    report = judge.validate(item, solution, problem=probe.problem)
    abstained = all(j.is_sound is None for j in report.step_judgements)
    return Outcome(
        probe=probe,
        abstained=abstained,
        flagged=tuple(j.step_index for j in report.step_judgements if j.is_sound is False),
        detail=(report.rationale or "")[:100],
        latency_ms=report.latency_ms,
        prompt_tokens=report.usage.prompt_tokens,
        completion_tokens=report.usage.completion_tokens,
    )


def summarise(outcomes: list[Outcome], probes: Sequence[Probe] | None = None) -> dict[str, Any]:
    """Rates against what the PROBE SET declares, not against what survived.

    ``probes`` is the whole set. Without it the denominators are the cases that
    came back, and a model that errors on half of them reads as perfect: the run
    that made this argument scored "3/3 localised" while four of its eleven cases
    had failed outright. A rate whose denominator moved because of network
    errors is not a rate about the model.

    So the faulted / sound / CAS totals below come from the probe file, which
    declares them and cannot shrink, and ``unreachable`` says how many cases
    never produced an answer. It is reported apart from ``abstained`` for D2's
    reason: nobody was asked, so it says nothing about the judge's willingness to
    decide.
    """
    faulted = [o for o in outcomes if o.probe.fault_step is not None and not o.abstained]
    sound = [
        o
        for o in outcomes
        if o.probe.fault_step is None and o.probe.cas_fault_step is None and not o.abstained
    ]
    cas = [o for o in outcomes if o.probe.cas_fault_step is not None and not o.abstained]
    tokens = sum((o.completion_tokens or 0) for o in outcomes)
    latencies = [o.latency_ms for o in outcomes if o.latency_ms is not None]
    declared = list(probes) if probes is not None else [o.probe for o in outcomes]
    n_faulted = sum(1 for p in declared if p.fault_step is not None)
    n_sound = sum(1 for p in declared if p.fault_step is None and p.cas_fault_step is None)
    n_cas = sum(1 for p in declared if p.cas_fault_step is not None)
    answered = {o.probe.id for o in outcomes}
    return {
        "n_probes": len(declared),
        "unreachable": sum(1 for p in declared if p.id not in answered),
        # DECLARED by the probe file and unable to shrink. The rates below are
        # NOT taken over these --- D2 keeps an abstention out of every
        # denominator, and a case nobody answered cannot be in one either --- but
        # they are printed beside the rates so a denominator that moved is
        # visible instead of flattering.
        "faulted_declared": n_faulted,
        "sound_declared": n_sound,
        "cas_declared": n_cas,
        "faulted": len(faulted),
        "localised": sum(1 for o in faulted if o.localised),
        "detected": sum(1 for o in faulted if o.detected),
        "sound": len(sound),
        "false_alarms": sum(1 for o in sound if o.detected),
        "cas_cases": len(cas),
        "cas_intrusions": sum(1 for o in cas if o.detected),
        "abstained": sum(1 for o in outcomes if o.abstained),
        "completion_tokens": tokens,
        "median_latency_ms": sorted(latencies)[len(latencies) // 2] if latencies else None,
    }


def signature_of(outcome: Outcome) -> str:
    """What a repetition produced, as one comparable string.

    Abstention is its own signature rather than "no steps flagged": a judge that
    declined and a judge that found nothing wrong are different events, and
    collapsing them would make an unstable case read as a stable one.
    """
    return "AST" if outcome.abstained else (",".join(str(i) for i in outcome.flagged) or "-")


def _write_csv(path: Path, attempts: list[tuple[Probe, list[Outcome], str]]) -> None:
    """One row per case, including the ones that never produced an outcome.

    Carries what the printed summary carries. The file used to hold the first
    repetition only, with nothing about whether it held --- so the "casi
    instabili" line the script prints could not be recovered from it, in a
    repository whose rule is that a quotable figure is reproducible from
    versioned inputs by a versioned script. A case the backend never answered
    was omitted entirely, which is worse: the file did not say it had been tried.
    """
    assert_not_versioned(path, reason="judge probe results")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "case_id",
                "fault_step",
                "cas_fault_step",
                "verdict",
                "flagged_steps",
                "abstained",
                "repeats",
                "stable",
                "observed",
                "prompt_tokens",
                "completion_tokens",
                "latency_ms",
                "error",
            ]
        )
        for probe, repeats, error in attempts:
            observed = sorted({signature_of(o) for o in repeats})
            first = repeats[0] if repeats else None
            writer.writerow(
                [
                    probe.id,
                    "" if probe.fault_step is None else probe.fault_step,
                    "" if probe.cas_fault_step is None else probe.cas_fault_step,
                    first.verdict if first else "",
                    " ".join(str(i) for i in first.flagged) if first else "",
                    first.abstained if first else "",
                    len(repeats),
                    "" if len(repeats) < 2 else (len(observed) == 1),
                    " | ".join(observed),
                    (first.prompt_tokens or "") if first else "",
                    (first.completion_tokens or "") if first else "",
                    "" if first is None or first.latency_ms is None else round(first.latency_ms, 1),
                    error,
                ]
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="an experiments/rq*/config.yaml naming a judge")
    parser.add_argument("--model", default=None, help="override the config's model_id")
    parser.add_argument(
        "--json-mode",
        action="store_true",
        help=(
            "ask the endpoint to constrain the reply to a JSON object. Turning it on "
            "changes what the model answers under, so the point of the flag is to run "
            "the set both ways and compare rather than to assume it is free"
        ),
    )
    parser.add_argument("--probes", default=str(DEFAULT_PROBES))
    parser.add_argument("--case", action="append", default=[], help="run only these ids")
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help=(
            "judge each case this many times and report whether the verdict held. "
            "Nothing guarantees a chat endpoint is deterministic --- there is no seed "
            "that makes one so --- and a verdict that moves between runs is a property "
            "of the instrument, not noise to average away"
        ),
    )
    parser.add_argument(
        "--csv",
        default=None,
        help=(
            "write one row per case here. The convention in this repository is that a "
            "figure worth quoting is reproducible from versioned inputs by a versioned "
            "script, and a run whose output only ever existed in a terminal is not"
        ),
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="validate the probe file and exit; makes no request",
    )
    return parser


def build_judge(config_path: str, *, model: str | None, json_mode: bool) -> tuple[Any, Any] | None:
    """The backend and the judge the config names, or ``None`` if it names neither."""
    load_env_file()
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    if model:
        raw["llm_backend"]["params"]["model_id"] = model
    if json_mode:
        raw["validator"]["params"]["json_mode"] = True
    backend = build_component("llm_backend", ComponentConfig(**raw["llm_backend"]))
    judge = build_component("validator", ComponentConfig(**raw["validator"]), backend=backend)
    if backend is None or judge is None:
        return None
    return backend, judge


def run_one_case(judge: Any, probe: Probe, *, repeat: int) -> tuple[list[Outcome], str]:
    """Judge one case ``repeat`` times, or stop at the first unreachable call.

    Returns every outcome that came back and the error if one did not. Both are
    kept because a case the record omits is a case a reader cannot tell was
    attempted --- which is how a model that failed four of eleven cases once
    printed "3/3 localised" and read as the best of four.
    """
    repeats: list[Outcome] = []
    for _ in range(max(1, repeat)):
        try:
            repeats.append(run_probe(judge, probe))
        except BackendError as exc:
            print(f"{probe.id:<34} ERRORE: {str(exc)[:45]}", flush=True)
            return repeats, f"{type(exc).__name__}: {exc}"[:200]
    return repeats, ""


def report_case(probe: Probe, repeats: Sequence[Outcome], *, repeat: int) -> bool:
    """Print one row, and say whether the verdict moved between repetitions."""
    outcome = repeats[0]  # the first run is the one counted
    signatures = {signature_of(o) for o in repeats}
    varied = len(signatures) > 1
    expected = "-" if probe.fault_step is None else f"passo {probe.fault_step}"
    flagged = ",".join(str(i) for i in outcome.flagged) or "nessuno"
    seconds = f"{(outcome.latency_ms or 0) / 1000:.1f}"
    stability = "" if repeat < 2 else ("  stabile" if not varied else "  VARIA")
    print(
        f"{probe.id:<34} {expected:<8} {outcome.verdict:<22} {flagged:<12} {seconds:>6}{stability}",
        flush=True,
    )
    if varied:
        print(f"{'':<34}   -> esiti osservati: {sorted(signatures)}", flush=True)
    # Every abstention among the repetitions, not only the first one's: a repeat
    # that abstains while the first decides is the case whose reason was being
    # lost, and it is exactly the one to understand. An abstention without its
    # reason is a hole in the count --- it says the instrument did not decide,
    # not why.
    for reason in sorted({o.detail for o in repeats if o.abstained}):
        print(f"{'':<34}   -> astensione: {reason}", flush=True)
    return varied


def report_summary(
    outcomes: Sequence[Outcome], probes: Sequence[Probe], unstable: Sequence[str], *, repeat: int
) -> None:
    """Every rate beside the denominator the probe file declares.

    A rate is over the cases the judge actually decided --- D2 keeps an
    abstention out of every denominator, and a case that errored was never asked.
    What is printed beside it is what the FILE declares, because the denominator
    moving is the thing a reader must not miss: this run once printed
    "3/3 localizzati" for a model that had failed four of its eleven cases.
    """
    s = summarise(list(outcomes), probes)
    print("\n--- riepilogo (selezione dello strumento, non una misura del sistema) ---")

    def rate(name: str, got: int, over: int, declared: int) -> None:
        note = "" if over == declared else f"   (su {declared} dichiarati)"
        print(f"  {name:<26} {got}/{over}{note}")

    rate("difetti localizzati", s["localised"], s["faulted"], s["faulted_declared"])
    rate("difetti rilevati (ovunque)", s["detected"], s["faulted"], s["faulted_declared"])
    rate("falsi allarmi", s["false_alarms"], s["sound"], s["sound_declared"])
    rate("invasioni del CAS", s["cas_intrusions"], s["cas_cases"], s["cas_declared"])
    print(f"  {'astensioni':<26} {s['abstained']}/{s['n_probes']}")
    if s["unreachable"]:
        print(
            f"  {'IRRAGGIUNGIBILI':<26} {s['unreachable']}/{s['n_probes']}"
            "   <- nessuna risposta: fuori da ogni tasso qui sopra"
        )
    if repeat > 1:
        print(f"  casi instabili su {repeat} ripetizioni  {len(unstable)}/{len(outcomes)}")
        if unstable:
            print(f"    {', '.join(unstable)}")
    median = s["median_latency_ms"]
    print(f"  token in uscita            {s['completion_tokens']}")
    print(f"  latenza mediana            {median / 1000:.1f} s" if median else "")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    probes = load_probes(args.probes)
    if args.case:
        probes = tuple(p for p in probes if p.id in set(args.case))
        if not probes:
            print("nessun caso corrisponde a --case", file=sys.stderr)
            return 2
    if args.check_only:
        print(f"{len(probes)} casi, coerenti con la rubrica")
        return 0

    built = build_judge(args.config, model=args.model, json_mode=args.json_mode)
    if built is None:
        print("il config non nomina sia llm_backend sia validator", file=sys.stderr)
        return 2
    backend, judge = built

    print(f"modello : {backend.model_id}")
    print(f"rubrica : v{judge.rubric.version} ({judge.rubric.provenance})")
    print(f"json    : {'response_format=json_object' if judge._params['json_mode'] else 'libero'}")
    print(f"casi    : {len(probes)}\n")
    print(f"{'caso':<34} {'atteso':<8} {'verdetto':<22} {'segnalati':<12} {'s':>6}")
    print("-" * 88)

    outcomes: list[Outcome] = []
    unstable: list[str] = []
    attempts: list[tuple[Probe, list[Outcome], str]] = []
    for probe in probes:
        repeats, error = run_one_case(judge, probe, repeat=args.repeat)
        attempts.append((probe, repeats, error))
        if not repeats:
            continue
        outcomes.append(repeats[0])
        if report_case(probe, repeats, repeat=args.repeat):
            unstable.append(probe.id)

    if args.csv:
        _write_csv(Path(args.csv), attempts)
        print(f"\nscritto {args.csv}")
    if not outcomes:
        return 1
    report_summary(outcomes, probes, unstable, repeat=args.repeat)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
