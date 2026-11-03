#!/usr/bin/env python3
"""Il foglio cieco per l'audit umano di RQ3 (D24), e la chiave che lo scioglie.

    python scripts/rq3_audit_sheet.py results/rq3_gal_full_v2/<run_id> \
        --out /tmp/audit --seed 0

`ANNOTATION-PROTOCOL.md` §3 e' la ragione per cui questo script esiste nella
forma che ha. Chi codifica **non deve vedere** il verdetto del CAS, ne' quello
del giudice, ne' la sua motivazione: chi li legge prima di decidere sta
confermando lo strumento invece di auditarlo, e il giudice in particolare scrive
prosa persuasiva sul perche' un passo e' sbagliato. Un foglio che mostrasse le
refutazioni accanto ai passi --- la forma ovvia, e la prima che ho scritto ---
produrrebbe un audit senza valore.

Quindi si scrivono **due file**:

* `audit_sheet.md` --- problema e soluzione per esteso, un blocco per item, in
  ordine mescolato e **senza alcun verdetto**. E' cio' che il codificatore
  riceve. §3 chiede anche che l'ordine non raggruppi per strato o per esito e
  che la posizione di presentazione sia registrata: e' nella chiave;
* `audit_key.csv` --- la corrispondenza fra il codice cieco e l'item, con la
  posizione di presentazione e i verdetti della corsa. Serve **dopo** la
  codifica, per confrontare.

Il mescolamento e' seminato e il seme finisce nella chiave, cosi' l'ordine e'
riproducibile e un effetto di posizione si puo' cercare invece che assumere
assente (§3, §6).

**`--limit 0` con `--all-refuted` scieca il foglio, e non e' ovvio.** Il
censimento senza campione produce un foglio in cui *ogni* soluzione e' stata
refutata: chi codifica non vede un verdetto, ma sa che ce n'e' uno su tutte, e
lo sa prima di leggere. §3 vieta di conoscere l'esito, non solo di vederlo
scritto. Un campione di controllo va mescolato dentro --- serve anche a
misurare la severita' di chi codifica, che altrimenti non e' separabile dalla
severita' del CAS.

**Il testo del problema e' materiale del corpus** e non puo' finire sotto
controllo di versione: la destinazione viene rifiutata se e' versionata.
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
import sys  # noqa: E402

sys.path.insert(0, str(REPO / "src"))

from linalg_rag.evaluation.gal_evalset import load_gal_items  # noqa: E402
from linalg_rag.evaluation.gal_harness import load_problem_text  # noqa: E402
from linalg_rag.safety import assert_not_versioned  # noqa: E402

csv.field_size_limit(10**7)


def _rows(run_dir: Path, name: str) -> list[dict[str, str]]:
    path = run_dir / name
    if not path.is_file():
        raise SystemExit(
            f"{path} does not exist. The blind sheet needs the SOLUTION TEXT, which "
            "only a run with per-step rows carries (D73) --- the first GAL run kept "
            "claims alone and cannot produce one."
        )
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _block(
    code: str, problem: str, steps: list[dict[str, str]], reference: str | None
) -> list[str]:
    """Un item sul foglio: problema, soluzione del modello, caselle.

    **Nessun verdetto**, ed e' la parte che il protocollo vincola (§3): ne' il
    CAS ne' il giudice compaiono. Estratta da `main` perche' e' la funzione che
    decide cosa il codificatore vede; sepolta in un `main` lungo diventa la riga
    che qualcuno aggiunge senza accorgersi di cosa sta mostrando.

    `reference` e' la soluzione del **libro**, mostrata su richiesta
    (`--with-reference`) e non per default. Non e' il verdetto di uno strumento,
    quindi §3 non la vieta, e con essa accanto la codifica e' molto piu' rapida.
    Il rischio che si accetta scegliendola e' che si segni «diversa dal libro»
    invece di «sbagliata»: in algebra lineare le risposte corrette sono spesso
    infinite --- qualunque sistema omogeneo riga-equivalente rappresenta lo stesso
    sottospazio, qualunque base va bene, gli autovettori valgono a meno di uno
    scalare --- ed e' un fatto su cui il verificatore stesso e' costruito
    (`check_is_basis` accetta qualunque base corretta). La casella «ho
    consultato» esiste perche' l'effetto si possa cercare nei dati invece che
    assumerlo assente.
    """
    lines = [f"## {code}", "", "**Problema**", "", problem.strip(), "", "**Soluzione**", ""]
    for step in sorted(steps, key=lambda r: int(r["step_index"])):
        lines.append(f"{int(step['step_index']) + 1}. {step['statement'].strip()}")
    if reference is not None:
        lines += [
            "",
            "<details><summary>soluzione del libro (facoltativa)</summary>",
            "",
            reference.strip(),
            "",
            "</details>",
            "",
            "- [ ] ho consultato la soluzione del libro",
        ]
    return [
        *lines,
        "",
        "- [ ] la soluzione e' corretta",
        "- [ ] e' sbagliata; primo passo sbagliato: ______",
        "- [ ] non so decidere",
        "",
        "note: ",
        "",
        "---",
        "",
    ]


def _shuffled(item_ids: list[str], seed: int, limit: int | None) -> list[str]:
    """§3 vieta un ordine che raggruppi per strato o per esito, e i risultati
    arrivano ordinati per item id, che raggruppa per argomento. Il seme finisce
    nella chiave: e' cio' che rende il mescolamento una misura invece che
    un'alzata di spalle."""
    shuffled = list(item_ids)
    random.Random(seed).shuffle(shuffled)
    return shuffled if limit is None else shuffled[:limit]


def _refuted_elsewhere(other_run: Path) -> frozenset[str]:
    """Gli item che un'ALTRA corsa ha refutato, letti dai suoi claim.

    Si legge `claims_gal.csv` e non `results_gal.csv` perche' la domanda e' su
    quali item quella corsa ha refutato, e il conteggio per item vive li' in
    entrambe le corse anche quando i loro riepiloghi hanno forme diverse.
    """
    path = other_run / "claims_gal.csv"
    if not path.is_file():
        raise SystemExit(f"{path} non esiste: --diverging-from vuole una run dir GAL finita.")
    with path.open(encoding="utf-8") as handle:
        return frozenset(
            row["item_id"] for row in csv.DictReader(handle) if row["outcome"].lower() == "refuted"
        )


#: Le colonne della chiave. Fuori da `main` perche' sono un dato e non un passo:
#: dieci righe di intestazione dentro la funzione sono dieci righe in cui un
#: passo mancante non si vede.
_KEY_COLUMNS = (
    "blind_code",
    "presentation_position",
    "item_id",
    "stratum",
    "topic",
    "seed",
    "run_dir",
    "cas_derivation_outcome",
    "cas_refuted",
    "judge_sound",
)


def _spared(other_run: Path | None, *, all_refuted: bool) -> frozenset[str] | None:
    """Gli item che l'altra corsa ha gia' refutato, e il rifiuto che li protegge.

    `--diverging-from` restringe un CENSIMENTO. Applicato a un sorteggio
    casuale filtrerebbe il campione per un esito, che e' esattamente cio' che il
    foglio cieco esiste per impedire --- quindi manca `--all-refuted` e' un
    errore, non un default da indovinare.
    """
    if other_run is None:
        return None
    if not all_refuted:
        raise SystemExit(
            "--diverging-from restringe un censimento, quindi vuole --all-refuted. "
            "Da solo filtrerebbe un campione casuale per un esito, che e' cio' che "
            "il foglio cieco esiste per impedire."
        )
    return _refuted_elsewhere(other_run)


def _select(
    scored: list[str],
    results: dict[str, dict[str, str]],
    seed: int,
    limit: int | None,
    *,
    all_refuted: bool,
    spared_elsewhere: frozenset[str] | None = None,
) -> list[str]:
    """Chi finisce sul foglio: un campione, o un censimento piu' un campione.

    RQ3 chiede una cosa *condizionata* --- quando il CAS ha refutato, aveva
    ragione? --- e le refutazioni sono 37 su 312. Un sorteggio casuale da 74 ne
    conterrebbe circa nove, che non reggono l'affermazione su cui il capitolo si
    poggia. Prenderle tutte costa meta' codifica e non ha **alcun** errore di
    campionamento, perche' non si campiona.

    Censimento e campione escono **mescolati insieme**: impilati, il
    codificatore vedrebbe il confine fra i due e quindi l'esito che lo ha
    deciso, che e' cio' che §3 gli vieta di sapere.
    """
    if not all_refuted:
        return _shuffled(scored, seed, limit)
    refuted = [i for i in scored if int(results.get(i, {}).get("cas_refuted") or 0)]
    if spared_elsewhere is not None:
        # La domanda si stringe: non "il CAS aveva ragione quando ha refutato"
        # ma "la refutazione IN PIU' di questo braccio e' vera". Sono gli item
        # che questa corsa refuta e l'altra no --- dove vive il divario, e
        # l'unico insieme la cui lettura lo spiega. Il prezzo e' dichiarato in
        # `--diverging-from` e non si recupera dopo: un censimento condizionato
        # cosi' NON stima il tasso d'errore complessivo del braccio.
        refuted = [i for i in refuted if i not in spared_elsewhere]
        print(f"divergenza: {len(refuted)} item refutati qui e non nell'altra corsa")
    taken = set(refuted)
    rest = _shuffled([i for i in scored if i not in taken], seed, limit)
    print(f"censimento: {len(refuted)} refutate + {len(rest)} a caso")
    return _shuffled(refuted + rest, seed, None)


def _reference(item: object, content_root: Path) -> str | None:
    """La soluzione del libro, se l'item ne ha una e la macchina la porta."""
    ref = getattr(item, "reference_solution_ref", None)
    if ref is None:
        return None
    try:
        text: str = ref.resolve(content_root).read_text(encoding="utf-8")
    except OSError as exc:
        return f"[non leggibile su questa macchina: {exc}]"
    return text


def _parser() -> argparse.ArgumentParser:
    """Le opzioni, fuori da `main`.

    Sette argomenti con la loro motivazione sono quaranta righe, e un `main`
    lungo e' dove una riga mancante non si vede --- i due difetti trovati in
    `rq1_retrieval` vivevano in uno da 235 righe.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="directory (must be unversioned)")
    parser.add_argument("--items", type=Path, default=REPO / "eval_sets/gal/items.yaml")
    parser.add_argument("--content-root", type=Path, default=REPO / "eval_sets/gal")
    parser.add_argument("--seed", type=int, default=0, help="recorded in the key")
    parser.add_argument("--limit", type=int, default=None, help="first N after shuffling")
    parser.add_argument(
        "--with-reference",
        action="store_true",
        help=(
            "include the BOOK's solution, collapsed, with a 'I consulted it' box. "
            "Faster to code; the trade is that 'different from the book' is not "
            "'wrong', and in linear algebra the correct answers are usually infinite"
        ),
    )
    parser.add_argument(
        "--all-refuted",
        action="store_true",
        help=(
            "take EVERY item the CAS refuted, then draw --limit at random from the "
            "rest. A census of the refuted derivations answers the conditional "
            "question --- was the CAS right when it refuted? --- with no sampling "
            "error, where a plain random draw of 74 would contain about nine of them"
        ),
    )
    parser.add_argument(
        "--diverging-from",
        type=Path,
        default=None,
        metavar="RUN_DIR",
        help=(
            "con --all-refuted: dal censimento tieni solo gli item che QUESTA corsa "
            "ha refutato e l'altra no. Risponde alla domanda del confronto fra due "
            "bracci --- la refutazione in piu' e' un errore vero o un artefatto di "
            "formalizzazione? --- e NON al tasso d'errore del braccio, che resta "
            "quello del censimento intero"
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)

    out = assert_not_versioned(args.out, reason="GAL problem statements (corpus text)")
    out.mkdir(parents=True, exist_ok=True)

    steps = _rows(args.run_dir, "steps_gal.csv")
    results = {r["item_id"]: r for r in _rows(args.run_dir, "results_gal.csv")}
    by_item: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in steps:
        by_item[row["item_id"]].append(row)

    items = {i.item_id: i for i in load_gal_items(args.items)}
    scored = [i for i in sorted(by_item) if i in items and by_item[i]]

    scored = _select(
        scored,
        results,
        args.seed,
        args.limit,
        all_refuted=args.all_refuted,
        spared_elsewhere=_spared(args.diverging_from, all_refuted=args.all_refuted),
    )

    sheet = out / "audit_sheet.md"
    key = out / "audit_key.csv"

    lines = [
        "# RQ3 --- foglio di codifica",
        "",
        "Per ogni soluzione: e' corretta? Se no, **qual e' il primo passo sbagliato**?",
        "",
        "Nessun verdetto automatico compare qui, ed e' deliberato "
        "(`ANNOTATION-PROTOCOL.md` §3). Codifica prima di consultare qualunque "
        "altro file della corsa.",
        "",
    ]
    with key.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(_KEY_COLUMNS)
        for position, item_id in enumerate(scored, start=1):
            code = f"A{position:04d}"
            item = items[item_id]
            try:
                problem = load_problem_text(item, args.content_root)
            except OSError as exc:
                problem = f"[testo non leggibile su questa macchina: {exc}]"
            reference = _reference(item, args.content_root) if args.with_reference else None
            lines += _block(code, problem, by_item[item_id], reference)
            r = results.get(item_id, {})
            writer.writerow(
                [
                    code,
                    position,
                    item_id,
                    r.get("stratum", ""),
                    r.get("topic", ""),
                    args.seed,
                    str(args.run_dir),
                    r.get("derivation_outcome", ""),
                    r.get("cas_refuted", ""),
                    r.get("judge_sound", ""),
                ]
            )

    sheet.write_text("\n".join(lines), encoding="utf-8")
    print(f"{len(scored)} soluzioni")
    print(f"  foglio cieco : {sheet}")
    print(f"  chiave       : {key}   (NON aprirla prima di aver codificato)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
