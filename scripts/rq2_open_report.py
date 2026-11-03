#!/usr/bin/env python3
"""RQ2 on the two open generators, read: does the loop help a weaker model? (D138)

    python scripts/rq2_open_report.py
    python scripts/rq2_open_report.py --out results

**One verdict per model**, Llama-3.3-70B and Qwen3-235B-A22B: the loop that
verifies every step against the fixed single-pass control, both run at one
commit of the `rq2-open` branch. The criterion is D121's, fixed in D138 before
any of these arms ran: the judge on the fully-verifiable stratum, over the items
both arms scored, at the attempt each returned, a difference counting only
beyond two combined binomial standard errors, and no verdict when the failure
rates differ beyond two standard errors or the arms name different commits.

Everything is read with `scripts/rq2_report.py`'s own functions --- the
checkpoint readers, the commit check, the verdict, the curve --- so this report
and the one for Nemotron cannot apply two versions of the rule. Beside each
verdict, without one: the CAS (the loop's own signal, D114), the exact McNemar
test on the same cell (`scripts/paired_tests.py`), the cost ratios, and the curve
along the cap. Nemotron's effect, from RQ2's own arms, is printed last for
reference and carries no verdict here.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

MODELS = {"small_open": "Llama-3.3-70B", "qwen3": "Qwen3-235B-A22B"}


def _script(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, _ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


rq2 = _script("rq2_report")
rq4 = rq2.rq4
mcnemar = _script("paired_tests").mcnemar_exact


def arms_for(model: str) -> tuple[Any, Any]:
    """The control and the loop of one model, as `rq2_report.Arm`s."""
    control = rq2.Arm(
        rq2.CONTROL,
        f"rq1_downstream/rq2_open_{model}_control/"
        ".checkpoint-*.size2048.k20.ctx28000.qreformulated.jsonl",
        f"rq1_downstream/rq2_open_{model}_control",
        agentic=False,
    )
    loop = rq2.Arm(
        rq2.LOOP,
        f"rq2_agentic/rq2_open_{model}_loop/.checkpoint-*.jsonl",
        f"rq2_agentic/rq2_open_{model}_loop",
        agentic=True,
    )
    return control, loop


def load(results: Path, arms: Sequence[Any]) -> dict[str, Any]:
    """`rq2_report.load` for the arms given, never the probes."""
    loaded: dict[str, Any] = {}
    for arm in arms:
        checkpoint = rq2.checkpoint_for(results, arm, probes=False)
        if checkpoint is None:
            continue
        text = checkpoint.read_text(encoding="utf-8")
        scored = rq2.read_agentic(text.splitlines()) if arm.agentic else {}
        items = (
            {i: rq2.at_cap(s, None) for i, s in scored.items()}
            if arm.agentic
            else rq4.read_checkpoint(text.splitlines())
        )
        loaded[arm.name] = rq2.Loaded(
            items=items,
            scored=scored,
            checkpoint=checkpoint,
            digest=hashlib.sha256(text.encode("utf-8")).hexdigest(),
            commits=rq2.commits_of(results, arm, checkpoint, probes=False),
            caps=rq2.caps_of(checkpoint) if arm.agentic else None,
        )
    return loaded


def refusal(loaded: Mapping[str, Any]) -> str | None:
    missing = [name for name in (rq2.CONTROL, rq2.LOOP) if name not in loaded]
    if missing:
        return f"mancano i bracci {missing}"
    commits = {c for arm in loaded.values() for c in arm.commits}
    if len(commits) != 1:
        return f"i due bracci nominano {len(commits)} commit {sorted(commits)} (D117, punto A)"
    return None


def _rate(items: Sequence[Any], instrument: str) -> dict[str, int]:
    found = rq4.rate(items, "fully_verifiable", instrument)
    return {"correct": found.correct, "decided": found.decided, "undecided": found.undecided}


def compare(loaded: Mapping[str, Any]) -> dict[str, Any]:
    """The verdict and everything printed beside it, on the items both arms scored."""
    common = rq2.common_items(loaded)
    loop = [loaded[rq2.LOOP].items[i] for i in common]
    control = [loaded[rq2.CONTROL].items[i] for i in common]
    only_loop, only_control = rq4.discordant(loop, control)
    max_cap = loaded[rq2.LOOP].caps[0] if loaded[rq2.LOOP].caps else 0
    return {
        "common_items": len(common),
        "verdict": rq2.verdict(loop, control),
        "judge": {"loop": _rate(loop, "llm_judge"), "control": _rate(control, "llm_judge")},
        "cas": {"loop": _rate(loop, "cas"), "control": _rate(control, "cas")},
        "not_scored": {
            "loop": rq4.failures(loop)[0],
            "control": rq4.failures(control)[0],
        },
        "mcnemar": {
            "only_loop": only_loop,
            "only_control": only_control,
            "p": mcnemar(only_loop, only_control),
        },
        "costs": rq2.cost_ratios(loop, control),
        "curve": rq2.curve(loaded[rq2.LOOP].scored, max_cap),
        "diagnostics": rq2.diagnostics(loaded[rq2.LOOP].scored),
        "commits": sorted({c for arm in loaded.values() for c in arm.commits}),
        "checkpoints": {name: arm.checkpoint.name for name, arm in loaded.items()},
        "digests": {name: arm.digest for name, arm in loaded.items()},
    }


def nemotron(results: Path) -> dict[str, Any] | None:
    """RQ2's own loop against its control, for reference: no verdict here."""
    loaded = rq2.load(results, probes=False)
    if rq2.LOOP not in loaded or rq2.CONTROL not in loaded:
        return None
    pair = {name: loaded[name] for name in (rq2.CONTROL, rq2.LOOP)}
    found = compare(pair)
    found.pop("verdict")
    return found


def _show(rate: Mapping[str, int]) -> str:
    if not rate["decided"]:
        return "---"
    return f"{rate['correct'] / rate['decided']:.3f} ({rate['correct']}/{rate['decided']})"


def show(name: str, found: Mapping[str, Any]) -> None:
    print(f"=== {name}: {found['common_items']} item in comune; commit {found['commits']}")
    if "verdict" in found:
        print(f"  VERDETTO (D138): {found['verdict']}")
    for instrument in ("judge", "cas"):
        rates = found[instrument]
        print(
            f"  {instrument:<5} ciclo {_show(rates['loop'])}  controllo {_show(rates['control'])}"
        )
    m = found["mcnemar"]
    print(
        f"  McNemar esatto: solo il ciclo {m['only_loop']}, solo il controllo "
        f"{m['only_control']}, p = {m['p']:.3f}"
    )
    print(
        f"  non valutati: ciclo {found['not_scored']['loop']}, "
        f"controllo {found['not_scored']['control']}"
    )
    print(f"  costi (ciclo / controllo): {found['costs']}")
    print(f"  arresti del ciclo: {found['diagnostics']['stop_reasons']}")


def write_run(out_root: Path, payload: Mapping[str, Any]) -> Path:
    """A manifested run holding the reading; refused from a dirty tree."""
    import datetime as dt

    from linalg_rag.manifest import (
        ResultsWriter,
        RunManifest,
        capture_environment,
        capture_git_state,
    )
    from linalg_rag.seeding import SeedState

    git = capture_git_state()
    if git.dirty:
        raise SystemExit("refusing to write from a dirty tree: the run could not be re-derived")
    text = json.dumps(payload, sort_keys=True, default=str)
    manifest = RunManifest(
        run_id=hashlib.sha256(text.encode()).hexdigest()[:12],
        created_at=dt.datetime.now(dt.UTC).isoformat(),
        experiment_id="rq2_open_report",
        research_question="rq2",
        config_hash=hashlib.sha256(b"rq2_open_report").hexdigest(),
        git=git,
        seeds=SeedState(seed=0, caveats=("deterministic: counts over checkpoints",)),
        environment=capture_environment(),
        notes="RQ2 on Llama-3.3-70B and Qwen3-235B-A22B, read under D138",
    )
    run_dir = out_root / "rq2_open_report" / manifest.run_id
    with ResultsWriter(run_dir, manifest) as writer:
        writer.write_json("rq2_open_report.json", json.loads(text))
    return Path(run_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=_ROOT / "results")
    parser.add_argument("--out", type=Path, default=None, help="write a manifested run here")
    args = parser.parse_args(argv)

    payload: dict[str, Any] = {}
    for model, name in MODELS.items():
        loaded = load(args.results, arms_for(model))
        why = refusal(loaded)
        if why is not None:
            print(f"=== {name}: nessun verdetto: {why}")
            payload[model] = {"refused": why}
            continue
        payload[model] = compare(loaded)
        show(name, payload[model])
    reference = nemotron(args.results)
    if reference is not None:
        payload["nemotron"] = reference
        show("Nemotron-3-Super (RQ2, solo riferimento)", reference)
    if args.out is not None:
        print(f"wrote {write_run(args.out, payload)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
