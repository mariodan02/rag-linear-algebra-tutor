#!/usr/bin/env python3
"""Il foglio per codificare la qualità didattica (D123), cieco, e la sua chiave.

    python scripts/didactic_sheet.py results/rq2_agentic/<braccio>/<run_id> \
        --out ~/codifica-didattica --n 30

    # i tre bracci di RQ2: gli stessi item da ciascuno, mescolati insieme
    python scripts/didactic_sheet.py <controllo> <ciclo> <sceglie-l-agente> \
        --out ~/codifica-didattica --n 30

**Perché esiste.** La qualità didattica si codifica a mano sulla griglia a undici
indicatori del capitolo 2 (D123), e cinque indicatori vanno segnati **passo per
passo**. Senza un foglio, chi codifica deve ricostruire da CSV diversi il
problema, la soluzione e l'elenco delle caselle, e il tempo di lettura --- l'unica
cosa che questa parte del lavoro costa --- se ne va in amministrazione.

**Tre file**, sotto una destinazione che non deve essere versionata (il testo dei
problemi è derivato dal libro, D47):

* `scheda_didattica.md` --- problema e soluzione per esteso, un blocco per item,
  passi numerati, in ordine mescolato e **senza alcun verdetto**: né il CAS né il
  giudice. Si legge questo;
* `codifica_didattica.csv` --- le caselle da riempire, 0 o 1: una riga per passo
  e per indicatore di passo, una per indicatore di soluzione. È ciò che si
  consegna, e una tabella si legge senza interpretare un markdown;
* `chiave_didattica.csv` --- codice cieco → item, strato, posizione di
  presentazione, seme, run, tentativo, versione della griglia. Serve **dopo**.

**Perché cieco anche qui.** La correttezza non si codifica in questa griglia
(D123), ed è proprio per questo che il verdetto non deve stare sul foglio: chi sa
che una soluzione è stata refutata la legge come sbagliata, e «chiara» o
«giustificata» diventano giudizi sulla correttezza per interposta persona.

**Da una run di RQ2** si prende l'ultimo tentativo di ogni item, cioè ciò che il
sistema restituisce: la qualità didattica è del prodotto, non di una bozza
intermedia. Da una run a passata singola, l'unica soluzione che c'è.

**Il campione** segue il protocollo (§4): per strato, a caso sotto il seme della
run, **non** in proporzione alla dimensione degli strati. La regola usata qui è
l'allocazione uguale, con il resto dato prima al parzialmente verificabile e poi
al non verificabile, dove la griglia vede ciò che il CAS non vede. L'ampiezza
`--n` non ha valore di default: il protocollo vuole le ampiezze scritte e firmate
**prima** della codifica, e un default sarebbe un numero che nessuno ha scelto.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from linalg_rag.evaluation.didactic import (  # noqa: E402
    DidacticIndicator,
    DidacticRubric,
    IndicatorScope,
    load_didactic_rubric,
)
from linalg_rag.safety import assert_not_versioned  # noqa: E402

csv.field_size_limit(10**7)

DEFAULT_RUBRIC = REPO / "eval_sets" / "didactic" / "rubric.yaml"

#: Chi riceve il resto quando `n` non si divide per il numero di strati: prima
#: dove la griglia vede ciò che il CAS non vede (§4 del protocollo).
REMAINDER_ORDER = ("partially_verifiable", "not_verifiable", "fully_verifiable")

KEY_COLUMNS = (
    "blind_code",
    "presentation_position",
    "item_id",
    "stratum",
    "topic",
    "seed",
    "run_dir",
    "attempt",
    "n_steps",
    "rubric_version",
    "rubric_provenance",
)
CODE_COLUMNS = ("blind_code", "unit", "indicator", "value", "note")


# ---------------------------------------------------------------------------
# Il campione
# ---------------------------------------------------------------------------


def allocate(available: Mapping[str, int], n: int) -> dict[str, int]:
    """Quanti item per strato: parti uguali, il resto nell'ordine di `REMAINDER_ORDER`.

    Uno strato con meno item della sua parte li dà tutti, e ciò che manca passa
    agli altri nello stesso ordine: il campione non si restringe in silenzio
    perché uno strato è piccolo.
    """
    if n < 1:
        raise ValueError(f"the sample needs at least one item, got {n}")
    strata = [s for s in REMAINDER_ORDER if available.get(s, 0) > 0]
    strata += sorted(s for s in available if s not in REMAINDER_ORDER and available[s] > 0)
    if n > sum(available[s] for s in strata):
        raise ValueError(f"asked for {n} items, the run has {sum(available.values())}")
    taken = dict.fromkeys(strata, 0)
    left = n
    while left:
        open_strata = [s for s in strata if taken[s] < available[s]]
        share, rest = divmod(left, len(open_strata))
        for position, stratum in enumerate(open_strata):
            want = share + (1 if position < rest else 0)
            got = min(want, available[stratum] - taken[stratum])
            taken[stratum] += got
            left -= got
    return taken


def select(by_stratum: Mapping[str, Sequence[str]], n: int, seed: int) -> list[str]:
    """Il campione, mescolato **insieme**: impilati per strato, chi codifica
    vedrebbe il confine e con esso lo strato (§3 del protocollo)."""
    counts = allocate({s: len(ids) for s, ids in by_stratum.items()}, n)
    rng = random.Random(seed)
    chosen: list[str] = []
    for stratum in sorted(counts):
        pool = sorted(by_stratum[stratum])
        rng.shuffle(pool)
        chosen += pool[: counts[stratum]]
    random.Random(seed).shuffle(chosen)
    return chosen


# ---------------------------------------------------------------------------
# Che cosa vede chi codifica
# ---------------------------------------------------------------------------


#: Comandi di sola impaginazione che Scientific Word lascia nei sorgenti. Si
#: tolgono dal testo che chi codifica legge; la matematica resta com'e'.
_LAYOUT = re.compile(
    r"\\(?:begin|end)\{(?:problem|exercise|description)\}"
    r"|\\(?:smallskip|medskip|bigskip|noindent)\b"
    # Scientific Word writes every symbol twice: its own `%TCIMACRO{...}` and,
    # between `%BeginExpansion` and `%EndExpansion`, the LaTeX a compiler reads.
    # The three comment lines go; the expansion stays, because it is the symbol.
    r"|^%TCIMACRO\{[^\n]*\n|^%(?:Begin|End)Expansion[ \t]*\n"
    # `\ ` is a control space, but `\\ ` is a row break followed by a space:
    # the lookbehind keeps the second, which is mathematics.
    r"|(?<!\\)(?:\\ )+|%[ \t]*$",
    re.MULTILINE,
)


#: Gli accenti della prosa italiana, scritti come comandi dal sorgente. Si
#: sciolgono nella lettera: `f \`{e} iniettiva` si legge peggio di `f è
#: iniettiva`, e la matematica non usa questi comandi.
_ACCENTS = {"`": "àèìòù", "'": "áéíóú", '"': "äëïöü", "^": "âêîôû"}
_ACCENT = re.compile(r"\\([`'\"^])\{?([aeiou])\}?")


def _accent(match: re.Match[str]) -> str:
    return _ACCENTS[match.group(1)]["aeiou".index(match.group(2))]


def readable(tex: str) -> str:
    """Il testo del problema senza i comandi di impaginazione, righe vuote compresse."""
    text = _ACCENT.sub(_accent, _LAYOUT.sub("", tex))
    return re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", text).strip()


def _ids(indicators: Sequence[DidacticIndicator]) -> str:
    return " · ".join(i.id for i in indicators)


def sheet_block(code: str, problem: str, steps: Sequence[str], rubric: DidacticRubric) -> str:
    """Un item: problema, passi numerati, e quali indicatori si segnano dove.

    **Nessun verdetto.** È la funzione che decide che cosa chi codifica vede, ed è
    tenuta piccola perché una riga aggiunta qui è un'informazione che il foglio
    lascia passare.
    """
    lines = [f"## {code}", "", "**Problema**", "", problem.strip(), "", "**Soluzione**", ""]
    lines += [f"{number}. {statement.strip()}" for number, statement in enumerate(steps, 1)]
    lines += [
        "",
        f"*Per ogni passo:* {_ids(rubric.scoped(IndicatorScope.STEP))}",
        f"*Per la soluzione:* {_ids(rubric.scoped(IndicatorScope.SOLUTION))}",
        "",
        "---",
        "",
    ]
    return "\n".join(lines)


def code_rows(code: str, n_steps: int, rubric: DidacticRubric) -> list[dict[str, str]]:
    """Le caselle vuote di un item: passo per passo, poi la soluzione."""
    rows = [
        {"blind_code": code, "unit": f"passo {step}", "indicator": i.id, "value": "", "note": ""}
        for step in range(1, n_steps + 1)
        for i in rubric.scoped(IndicatorScope.STEP)
    ]
    rows += [
        {"blind_code": code, "unit": "soluzione", "indicator": i.id, "value": "", "note": ""}
        for i in rubric.scoped(IndicatorScope.SOLUTION)
    ]
    return rows


# ---------------------------------------------------------------------------
# Leggere la run
# ---------------------------------------------------------------------------


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _checkpoint_steps(path: Path) -> tuple[dict[str, list[str]], dict[str, str]]:
    """I passi letti da un checkpoint (D64), la fonte da cui i report calcolano.

    Due forme. Una run di `rq1_downstream.py` scrive per item una riga con
    `result` e `steps`, un tentativo solo; una run di `rq2_agentic.py` scrive per
    item `steps` come lista di tentativi, e si prende l'ultimo. Il controllo di
    RQ2 non scrive un `steps_gal.csv`, quindi il suo checkpoint e' l'unico posto
    dove i suoi passi esistono per esteso. Un item scritto due volte vale nella
    sua ultima riga, come per i report.
    """
    steps: dict[str, list[str]] = {}
    attempts: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        rows = payload.get("steps") or []
        if "result" in payload:
            item_id, attempt = str(payload["result"]["item_id"]), 0
        else:
            item_id, attempt = str(payload["item_id"]), len(rows) - 1
            rows = rows[-1] if rows else []
        ordered = sorted(rows, key=lambda r: int(r["step_index"]))
        if ordered:
            steps[item_id] = [str(r["statement"]) for r in ordered]
            attempts[item_id] = str(attempt)
    return steps, attempts


def returned_steps(run_dir: Path) -> tuple[dict[str, list[str]], dict[str, str]]:
    """I passi di ogni item come il sistema li restituisce, e il tentativo letto.

    `steps_rq2.csv` porta ogni tentativo: si prende l'ultimo. `steps_gal.csv`
    ne porta uno solo. I passi misurati dopo il ciclo nel terzo braccio (D120)
    sono comunque passi della soluzione restituita, e ci sono. Si accetta anche
    il file di checkpoint stesso (`_checkpoint_steps`).
    """
    if run_dir.is_file() and run_dir.suffix == ".jsonl":
        return _checkpoint_steps(run_dir)
    agentic = run_dir / "steps_rq2.csv"
    single = run_dir / "steps_gal.csv"
    if not agentic.is_file() and not single.is_file():
        raise SystemExit(
            f"{run_dir} has neither steps_rq2.csv nor steps_gal.csv: the sheet needs the "
            "solution text, which only a run with per-step rows carries (D73)."
        )
    rows = _read(agentic if agentic.is_file() else single)
    last: dict[str, int] = defaultdict(int)
    for row in rows:
        last[row["item_id"]] = max(last[row["item_id"]], int(row.get("attempt") or 0))
    steps: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for row in rows:
        if int(row.get("attempt") or 0) == last[row["item_id"]]:
            steps[row["item_id"]].append((int(row["step_index"]), row["statement"]))
    return (
        {item: [text for _, text in sorted(found)] for item, found in steps.items() if found},
        {item: str(attempt) for item, attempt in last.items()},
    )


def run_seed(run_dir: Path) -> int:
    """Il seme che il manifest della run registra: il protocollo lo vuole (§4)."""
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    seed = manifest.get("seeds", {}).get("seed")
    if not isinstance(seed, int):
        raise SystemExit(f"{run_dir}/run_manifest.json records no seed; pass --seed explicitly")
    return seed


# ---------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run_dirs",
        type=Path,
        nargs="+",
        help="one run, or several arms: the same items from each, mixed together (§3)",
    )
    parser.add_argument("--out", type=Path, required=True, help="directory (must be unversioned)")
    parser.add_argument(
        "--n", type=int, required=True, help="items to sample; signed before coding (§4)"
    )
    parser.add_argument("--seed", type=int, default=None, help="default: the run's own seed")
    parser.add_argument("--items", type=Path, default=REPO / "eval_sets/gal/items.yaml")
    parser.add_argument("--content-root", type=Path, default=REPO / "eval_sets/gal")
    parser.add_argument("--rubric", type=Path, default=DEFAULT_RUBRIC)
    return parser


def _seed(run_dirs: Sequence[Path], given: int | None) -> int:
    """The runs' recorded seed; several runs must agree on it, or one is given."""
    if given is not None:
        return given
    if any(run.is_file() for run in run_dirs):
        raise SystemExit("a checkpoint carries no manifest: pass the runs' --seed explicitly")
    seeds = {run_seed(run) for run in run_dirs}
    if len(seeds) != 1:
        raise SystemExit(f"the runs record different seeds {sorted(seeds)}; pass --seed")
    return seeds.pop()


def entries(chosen: Sequence[str], run_dirs: Sequence[Path], seed: int) -> list[tuple[str, Path]]:
    """Every chosen item in every run, mixed together.

    The same items in every arm, so the comparison between arms is paired; and
    mixed, not grouped, because §3 of the protocol forbids the coder to know
    which arm wrote a solution --- a sheet of one arm, or of arms in blocks,
    would tell them.
    """
    # Codes are S001, S002, ...: a D-prefix would read as a decision id to the
    # guard that checks every cited decision exists.
    mixed = [(item, run) for item in chosen for run in run_dirs]
    random.Random(seed).shuffle(mixed)
    return mixed


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]], columns: Sequence[str]) -> None:
    """Scrive il foglio vuoto, e rifiuta di scrivere sopra uno gia' compilato.

    Un foglio si rigenera --- perche' il testo mostrato e' migliorato, perche' un
    braccio arriva dopo --- e la rigenerazione e' innocua finche' nessuno ha
    segnato niente. Dopo la prima casella non lo e' piu': sono ore di lettura, e
    uno script non le ricostruisce. Si scrive in un'altra cartella.
    """
    if path.is_file():
        with path.open(encoding="utf-8", newline="") as handle:
            filled = sum(1 for row in csv.DictReader(handle) if (row.get("value") or "").strip())
        if filled:
            raise SystemExit(
                f"{path} porta gia' {filled} caselle codificate: scrivi in un'altra "
                "cartella invece che sopra una codifica cominciata"
            )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    from linalg_rag.evaluation.gal_evalset import load_gal_items
    from linalg_rag.evaluation.gal_harness import load_problem_text

    args = _parser().parse_args(argv)
    rubric = load_didactic_rubric(args.rubric, allow_draft=True)
    if rubric.is_draft:
        print(f"griglia {rubric.version}: BOZZA ricostruita dal capitolo 2 (D123)", file=sys.stderr)
    runs = {run: returned_steps(run) for run in args.run_dirs}
    seed = _seed(args.run_dirs, args.seed)
    items = {item.item_id: item for item in load_gal_items(args.items)}
    common = set.intersection(*(set(steps) for steps, _ in runs.values()))
    by_stratum: dict[str, list[str]] = defaultdict(list)
    for item_id in sorted(common):
        if item_id in items and items[item_id].stratum is not None:
            by_stratum[str(items[item_id].stratum.value)].append(item_id)
    chosen = select(by_stratum, args.n, seed)

    args.out.mkdir(parents=True, exist_ok=True)
    targets = {
        name: assert_not_versioned(args.out / name, reason="didactic coding sheet")
        for name in ("scheda_didattica.md", "codifica_didattica.csv", "chiave_didattica.csv")
    }
    blocks, codes, keys = [], [], []
    for position, (item_id, run) in enumerate(entries(chosen, args.run_dirs, seed), 1):
        code, item = f"S{position:03d}", items[item_id]
        steps, attempts = runs[run]
        problem = readable(load_problem_text(item, args.content_root))
        blocks.append(sheet_block(code, problem, steps[item_id], rubric))
        codes += code_rows(code, len(steps[item_id]), rubric)
        keys.append(
            {
                "blind_code": code,
                "presentation_position": position,
                "item_id": item_id,
                "stratum": item.stratum.value if item.stratum else "",
                "topic": item.topic,
                "seed": seed,
                "run_dir": str(run),
                "attempt": attempts.get(item_id, "0"),
                "n_steps": len(steps[item_id]),
                "rubric_version": rubric.version,
                "rubric_provenance": rubric.provenance.value,
            }
        )
    header = (
        f"# Codifica didattica --- griglia {rubric.version} ({rubric.provenance.value})\n\n"
        "Istruzioni: appendice di `docs/ANNOTATION-PROTOCOL.md`; definizioni: "
        "`eval_sets/didactic/rubric.yaml`. Si segna 1 se l'elemento c'e', 0 se no, "
        "in `codifica_didattica.csv`. La correttezza matematica NON si giudica qui.\n\n"
    )
    targets["scheda_didattica.md"].write_text(header + "\n".join(blocks), encoding="utf-8")
    _write_csv(targets["codifica_didattica.csv"], codes, CODE_COLUMNS)
    _write_csv(targets["chiave_didattica.csv"], keys, KEY_COLUMNS)
    print(
        f"{len(chosen)} item x {len(args.run_dirs)} run = {len(keys)} soluzioni, seme {seed}; "
        f"{len(codes)} caselle in {targets['codifica_didattica.csv']}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
