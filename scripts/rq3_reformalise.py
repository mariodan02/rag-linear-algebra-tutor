#!/usr/bin/env python3
"""La fase B rifatta sui passi di una run chiusa: altre formalizzazioni degli stessi passi (D139).

    python scripts/rq3_reformalise.py experiments/rq3_gal_final/config.yaml \\
        results/rq3_gal_final/<run_id> --samples 2 --out results/rq3_reformalise

**Perche' esiste.** Una refutazione della run e' spesso una formalizzazione che non
dice cio' che il passo dice (D103). Se due formalizzazioni indipendenti dello stesso
passo concordano, e' meno probabile che tutte e due travisino il passo nello stesso
modo; se discordano, almeno una lo travisa. Questo script produce le formalizzazioni
in piu'; `rq3_agreement_check.py` le confronta con quella della run.

**Che cosa tiene fisso.** I passi: sono quelli registrati, mai riscritti. Il prompt:
`formalise_v17.yaml`, la versione della run, non quella che oggi sta in
`formalise.yaml` (v19, D107). Il verificatore e i suoi budget: quelli del config.
Il modello e l'endpoint: quelli del config.

**Che cosa cambia, e perche'.** La temperatura: la run formalizza a 0, e a 0 una
seconda richiesta ripete per lo piu' la prima, quindi non e' indipendente. Ogni
campione ha il suo seme (`--seed` piu' il numero del campione), passato all'endpoint,
cosi' un campione si rifa' uguale.

**Le verifiche girano nel thread principale.** Il limite di tempo del CAS usa
`SIGALRM`, che esiste solo li': i thread chiedono al modello, il thread principale
verifica.

Non cambia nessun verdetto della run (D85). Scrive in una cartella fuori da git, con
un checkpoint per (item, campione): un job interrotto riprende.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parent.parent
_SRC = REPO / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from linalg_rag.config import ComponentConfig  # noqa: E402
from linalg_rag.generation.prompted import PromptedSolutionGenerator  # noqa: E402
from linalg_rag.manifest import capture_git_state  # noqa: E402
from linalg_rag.models.registry import build_component  # noqa: E402
from linalg_rag.safety import assert_not_versioned  # noqa: E402
from linalg_rag.types import ComponentProvenance, Solution, SolutionStep  # noqa: E402
from linalg_rag.verification.sympy_tool import SympyVerifier  # noqa: E402

PROMPT = REPO / "prompts" / "generation" / "formalise_v17.yaml"
CHECKPOINT = "samples.jsonl"
VERIFIER_PARAMS = ("tolerance", "seconds", "max_entries")


def read_steps(run_dir: Path) -> dict[str, list[tuple[int, str, bool]]]:
    """I passi di ogni item come la run li ha registrati, in ordine."""
    steps: dict[str, list[tuple[int, str, bool]]] = defaultdict(list)
    with (run_dir / "steps_gal.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            steps[row["item_id"]].append(
                (int(row["step_index"]), row["statement"], row["is_final"] == "True")
            )
    return {item: sorted(rows) for item, rows in steps.items()}


def solution_of(item_id: str, rows: list[tuple[int, str, bool]]) -> Solution:
    return Solution(
        solution_id=f"{item_id}-reformalise",
        item_id=item_id,
        steps=tuple(SolutionStep(step_index=i, statement=s, is_final=f) for i, s, f in rows),
        provenance=ComponentProvenance(
            component="replay", implementation="steps_gal.csv", config_hash="none"
        ),
    )


def done(path: Path) -> set[tuple[str, int]]:
    if not path.is_file():
        return set()
    found = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            if "error" not in record:  # a failed item is asked again on resume
                found.add((record["item_id"], record["sample"]))
    return found


def build_generators(
    params: dict[str, Any], backend: Any, *, samples: int, temperature: float, seed: int
) -> list[PromptedSolutionGenerator]:
    """One generator per sample, identical but for the seed sent to the endpoint."""
    generators = []
    for sample in range(samples):
        generator = PromptedSolutionGenerator(
            backend=backend,
            formalise_prompt_path=PROMPT,
            allow_draft_prompts=True,
            temperature=temperature,
            max_output_tokens=params.get("max_output_tokens"),
            json_mode=bool(params.get("json_mode", False)),
        )
        if generator.formalise_prompt.version != 17:
            raise SystemExit(f"{PROMPT} is version {generator.formalise_prompt.version}, not 17")
        # The seed is a request field the generator does not expose; it changes
        # nothing but which sample the endpoint draws.
        generator._generation = generator._generation.model_copy(update={"seed": seed + sample})
        generators.append(generator)
    return generators


def verified_rows(formalised: Solution, verifier: SympyVerifier) -> list[dict[str, Any]]:
    """Every claim of the solution with the verifier's outcome. Main thread only."""
    rows = []
    for step in formalised.steps:
        for claim in step.claims:
            result = verifier.verify(claim)
            reason = result.abstention_reason
            rows.append(
                {
                    "step_index": step.step_index,
                    "kind": claim.kind.value,
                    "expression": claim.expression,
                    "outcome": result.outcome.value,
                    "abstention_reason": reason.value if reason else None,
                    "detail": result.detail,
                }
            )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=20261004)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--limit", type=int, help="solo i primi N item (una prova)")
    args = parser.parse_args(argv)

    out = assert_not_versioned(args.out, reason="formalisations of course solutions")
    out.mkdir(parents=True, exist_ok=True)
    raw = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    # The generator is the config's `agent` stage: `kind: prompted`, phase A and B.
    if raw["agent"]["kind"] != "prompted":
        raise SystemExit(f"{args.config}: the agent is {raw['agent']['kind']!r}, not prompted")
    backend = build_component("llm_backend", ComponentConfig(**raw["llm_backend"]))
    verifier = SympyVerifier(**{k: raw["verifier"]["params"][k] for k in VERIFIER_PARAMS})
    generators = build_generators(
        dict(raw["agent"]["params"]),
        backend,
        samples=args.samples,
        temperature=args.temperature,
        seed=args.seed,
    )
    header = out / "header.json"
    if not header.is_file():
        facts = {
            "run_dir": str(args.run_dir),
            "config": str(args.config),
            "prompt": str(PROMPT.relative_to(REPO)),
            "temperature": args.temperature,
            "seed": args.seed,
            "samples": args.samples,
            "git": capture_git_state().model_dump(mode="json"),
        }
        header.write_text(json.dumps(facts, indent=2), encoding="utf-8")

    steps = read_steps(args.run_dir)
    items = sorted(steps)[: args.limit] if args.limit else sorted(steps)
    checkpoint = out / CHECKPOINT
    skip = done(checkpoint)
    jobs = [(i, s) for i in items for s in range(args.samples) if (i, s) not in skip]
    print(f"{len(items)} item, {args.samples} campioni, {len(jobs)} da fare", flush=True)

    def formalise(item_id: str, sample: int) -> Solution:
        solution = solution_of(item_id, steps[item_id])
        return generators[sample].formalise_steps(
            solution, [step.step_index for step in solution.steps]
        )

    with (
        ThreadPoolExecutor(max_workers=args.threads) as pool,
        checkpoint.open("a", encoding="utf-8") as sink,
    ):
        futures = {pool.submit(formalise, i, s): (i, s) for i, s in jobs}
        for count, future in enumerate(as_completed(futures), start=1):
            item_id, sample = futures[future]
            record: dict[str, Any] = {"item_id": item_id, "sample": sample}
            try:
                formalised = future.result()
            except Exception as exc:  # one item's failure is recorded, not fatal
                record["error"] = f"{type(exc).__name__}: {exc}"
            else:
                record["claims"] = verified_rows(formalised, verifier)
                record["prompt_tokens"] = formalised.prompt_tokens
                record["completion_tokens"] = formalised.completion_tokens
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")
            sink.flush()
            if count % 25 == 0:
                print(f"{count}/{len(jobs)}", flush=True)
    print("fatto", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
