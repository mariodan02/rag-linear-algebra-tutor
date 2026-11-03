#!/usr/bin/env python3
"""L'indice delle run, e un tag git per ogni esperimento a ogni commit.

    python scripts/run_index.py                 # scrive docs/RUNS.md
    python scripts/run_index.py --tags          # crea anche i tag mancanti
    git push origin 'refs/tags/run/*'

Ogni run scrive un ``run_manifest.json`` con il commit a cui e' girata, ma
``results/`` non e' versionato e la storia del branch non dice quale commit ha
prodotto quale risultato. Questo script lo dice senza riscrivere nulla: un tag
**annotato** ``run/<experiment_id>/<commit corto>`` sul commit che c'era, con
nel messaggio i ``run_id`` che vi sono girati, e una tabella generata. Il nome
non puo' essere per run: le run di uno stesso esperimento allo stesso commit
sono spesso piu' d'una, e un nome di tag e' unico.

La tabella si rigenera, non si corregge a mano. Legge solo i manifest presenti in
questa copia: una run rimasta sul cluster non c'e' finche' il suo manifest non
viene copiato sotto ``results/``.

Due cose la tabella dice apposta, perche' un tag le nasconderebbe:

* **sporco** --- la run e' girata con modifiche non committate, quindi il
  commit del tag non e' esattamente il codice che l'ha prodotta;
* **fuori branch** --- il commit non sta su nessun branch (per esempio dopo un
  ``--amend``). Il tag e' allora l'unica cosa che lo tiene in vita.

La colonna delle decisioni riporta solo i ``D<n>`` scritti nel manifest (note e
descrizione del config); non ne deduce nessuno.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
TAG_PREFIX = "run/"
DECISION = re.compile(r"\bD(\d{1,3})\b")


@dataclass(frozen=True)
class Run:
    path: Path
    run_id: str
    experiment_id: str
    research_question: str
    created_at: str
    commit: str
    dirty: bool
    superseded: bool
    decisions: tuple[str, ...]

    @property
    def tag(self) -> str:
        return tag_name(self.experiment_id, self.commit)


def tag_name(experiment_id: str, commit: str) -> str:
    return f"{TAG_PREFIX}{experiment_id}/{commit[:7]}"


def decisions_in(manifest: dict[str, Any]) -> tuple[str, ...]:
    text = " ".join(
        str(part)
        for part in (manifest.get("notes"), manifest.get("config_snapshot", {}).get("description"))
        if part
    )
    return tuple(f"D{n}" for n in sorted({int(n) for n in DECISION.findall(text)}))


def load_runs(results: Path) -> list[Run]:
    runs = []
    for path in sorted(results.rglob("run_manifest.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        git = manifest["git"]
        runs.append(
            Run(
                path=path.relative_to(results.parent),
                run_id=manifest["run_id"],
                experiment_id=manifest["experiment_id"],
                research_question=manifest["research_question"],
                created_at=manifest["created_at"],
                commit=git["commit"],
                dirty=bool(git["dirty"]),
                superseded="_superseded" in path.parts,
                decisions=decisions_in(manifest),
            )
        )
    return sorted(runs, key=lambda r: (r.created_at, r.experiment_id, r.run_id))


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def on_a_branch(commit: str) -> bool:
    return bool(_git("branch", "--all", "--contains", commit).stdout.strip())


def render(runs: list[Run]) -> str:
    lines = [
        "# Run",
        "",
        "<!-- Generato da scripts/run_index.py. Non modificare a mano: rigenerare. -->",
        "",
        "Ogni riga e' una run con manifest in `results/`. Il tag punta al commit a",
        "cui la run e' girata: `git checkout <tag>` riporta quel codice. **sporco**",
        "vuol dire modifiche non committate al momento della run; **fuori branch**",
        "che il commit sopravvive solo grazie al tag; **superata** che la run sta",
        "sotto `results/_superseded/`. Le decisioni sono solo quelle citate nel",
        "manifest. Le run rimaste sul cluster non compaiono finche' il loro",
        "manifest non e' copiato qui.",
        "",
        "| Data | RQ | Esperimento | run_id | Commit | Tag | Stato | Decisioni |",
        "|---|---|---|---|---|---|---|---|",
    ]
    branch_cache: dict[str, bool] = {}
    for run in runs:
        if run.commit not in branch_cache:
            branch_cache[run.commit] = on_a_branch(run.commit)
        state = [
            label
            for label, flag in (
                ("sporco", run.dirty),
                ("fuori branch", not branch_cache[run.commit]),
                ("superata", run.superseded),
            )
            if flag
        ]
        lines.append(
            f"| {run.created_at[:10]} | {run.research_question} | {run.experiment_id} "
            f"| `{run.run_id}` | `{run.commit[:7]}` | `{run.tag}` "
            f"| {', '.join(state)} | {', '.join(run.decisions)} |"
        )
    return "\n".join(lines) + "\n"


def tag_message(runs: list[Run]) -> str:
    first = runs[0]
    body = [f"{first.experiment_id} ({first.research_question}) al commit {first.commit}", ""]
    for run in runs:
        flags = " sporco" if run.dirty else ""
        flags += " superata" if run.superseded else ""
        body.append(f"{run.created_at[:10]} {run.run_id}{flags}")
    return "\n".join(body) + "\n"


def create_tags(runs: list[Run]) -> tuple[list[str], list[str]]:
    groups: dict[str, list[Run]] = defaultdict(list)
    for run in runs:
        groups[run.tag].append(run)
    created, existing = [], []
    for tag, group in sorted(groups.items()):
        ref = f"refs/tags/{tag}^{{commit}}"
        target = _git("rev-parse", "--verify", "--quiet", ref).stdout.strip()
        if target:
            if target != group[0].commit:
                raise SystemExit(f"{tag} esiste e punta a {target}, non a {group[0].commit}")
            existing.append(tag)
            continue
        result = _git("tag", "--annotate", tag, group[0].commit, "--message", tag_message(group))
        if result.returncode != 0:
            raise SystemExit(result.stderr)
        created.append(tag)
    return created, existing


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "docs" / "RUNS.md")
    parser.add_argument("--tags", action="store_true", help="crea i tag mancanti")
    args = parser.parse_args(argv)

    runs = load_runs(args.results)
    args.output.write_text(render(runs), encoding="utf-8")
    print(f"{len(runs)} run -> {args.output}")
    if args.tags:
        created, existing = create_tags(runs)
        print(f"tag creati: {len(created)}, gia' presenti: {len(existing)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
