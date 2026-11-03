#!/usr/bin/env python3
"""Il foglio d'audit a livello di CLAIM, che e' quello che il CAS ha giudicato.

    python scripts/rq3_claim_sheet.py results/rq3_gal_final/<run_id> \\
        --out codifiche/correttezza --all-refuted --limit 40

**Perche' non basta il foglio a livello di soluzione** (D92). `rq3_audit_sheet.py`
mostra problema e derivazione e chiede *e' corretta?*. Il CAS non ha risposto a
quella domanda: ha refutato **un claim**, una singola asserzione formalizzata da
un passo. Le due cose divergono nei due versi, e quattro casi presi dalla corsa
definitiva lo mostrano --- una soluzione che arriva alla risposta giusta con un
determinante falso dentro, e tre in cui il passo e' vero e il claim asserisce
altro.

Un tasso di accordo fra quella codifica e il CAS non misura *se il CAS aveva
ragione*: misura quanto spesso un passo falso cambia la risposta finale.

**La domanda di questo foglio e' una sola**, e si risponde senza rifare
l'esercizio: *il passo afferma questo, ed e' vero?*

**Quattro caselle, non tre**, ed e' la casella in piu' a portare il risultato:

* **vera** --- l'asserzione e' vera;
* **falsa** --- l'asserzione e' falsa. Se il passo la fa davvero, il passo e'
  sbagliato;
* **il passo non afferma questo** --- l'asserzione e' falsa ma il passo diceva
  un'altra cosa: la formalizzazione ha perso qualcosa. E' la classe che il
  foglio a livello di soluzione non poteva registrare, e nella corsa definitiva
  ce n'e' piu' d'una;
* **non so decidere** --- fuori da ogni tasso (D2).

**Cieco** come l'altro foglio (`ANNOTATION-PROTOCOL.md` §3): l'esito del CAS non
compare. Mostrare il claim non e' mostrare il verdetto --- la domanda non dice
che quel claim e' stato refutato, e meta' dei blocchi (i controlli) non lo sono.

**Il problema si mostra per intero e non solo il passo.** Un enunciato che
definisce un prodotto scalare pesato cambia la verita' dell'asserzione, e senza
di esso chi codifica risponderebbe sulla forma standard --- che e' esattamente
l'errore in cui e' caduto il generatore in uno dei casi.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from linalg_rag.evaluation.gal_evalset import load_gal_items  # noqa: E402
from linalg_rag.evaluation.gal_harness import load_problem_text  # noqa: E402
from linalg_rag.safety import assert_not_versioned  # noqa: E402

REPO = Path(__file__).resolve().parent.parent

#: Le colonne della chiave: cosa scioglie un codice cieco.
KEY_COLUMNS = (
    "blind_code",
    "presentation_position",
    "item_id",
    "step_index",
    "claim_id",
    "kind",
    "cas_outcome",
    "stratum",
    "seed",
    "run_dir",
)

#: Gli operandi si stampano nell'ordine in cui una persona li legge, e non in
#: quello in cui il JSON li porta: il tipo prima, cio' su cui asserisce dopo, il
#: valore asserito per ultimo.
_OPERAND_ORDER = (
    "matrix",
    "matrices",
    "vectors",
    "vector",
    "form",
    "subspace",
    "basis",
    "map",
    "polynomial",
    "equation",
    "equations",
    "scalar",
    "scalar_is",
    "truth",
    "values",
)


def render_claim(expression: str) -> list[str]:
    """L'asserzione come righe leggibili, senza interpretarla.

    Deliberatamente **non** una resa per tipo in prosa italiana: tradurre
    `inner_product_value` in "il prodotto scalare di u e v vale s" vuol dire
    scrivere trentacinque traduzioni, e una sbagliata metterebbe in bocca al
    modello un'asserzione che non ha fatto --- proprio l'errore che questo foglio
    esiste per trovare. Si mostrano i campi come sono, ordinati.
    """
    try:
        claim = json.loads(expression)
    except json.JSONDecodeError:
        return ["```", expression.strip(), "```"]
    lines = ["```", f"tipo: {claim.get('kind', '?')}"]
    seen = {"kind"}
    for name in _OPERAND_ORDER:
        if name in claim:
            lines.append(f"{name}: {json.dumps(claim[name], ensure_ascii=False)}")
            seen.add(name)
    for name, value in claim.items():
        if name not in seen and name not in {"field", "symbols"}:
            lines.append(f"{name}: {json.dumps(value, ensure_ascii=False)}")
    if claim.get("symbols"):
        lines.append(f"simboli: {json.dumps(claim['symbols'], ensure_ascii=False)}")
    lines.append("```")
    return lines


def block(code: str, problem: str, statement: str, expression: str) -> list[str]:
    """Un blocco: enunciato, passo, asserzione, quattro caselle. Nessun verdetto."""
    return [
        f"## {code}",
        "",
        "**Problema**",
        "",
        problem.strip(),
        "",
        "**Il passo**",
        "",
        statement.strip() or "[il passo non porta testo]",
        "",
        "**L'asserzione formalizzata da quel passo**",
        "",
        *render_claim(expression),
        "",
        "- [ ] l'asserzione e' vera",
        "- [ ] l'asserzione e' falsa",
        "- [ ] il passo non afferma questo (la formalizzazione ha perso qualcosa)",
        "- [ ] non so decidere",
        "",
        "note: ",
        "",
        "---",
        "",
    ]


def select(
    claims: list[dict[str, str]], seed: int, limit: int | None, *, all_refuted: bool
) -> list[dict[str, str]]:
    """Il censimento dei claim refutati piu' un campione del resto, mescolati.

    Il censimento risponde alla domanda condizionata --- *quando il CAS ha
    refutato, aveva ragione?* --- senza errore di campionamento, e il campione
    del resto esiste perche' un foglio di soli refutati direbbe a chi codifica
    che ogni asserzione e' sospetta (la stessa ragione per cui
    `rq3_audit_sheet.py` rifiuta un censimento senza controlli).
    """
    rng = random.Random(seed)
    if not all_refuted:
        chosen = list(claims)
        rng.shuffle(chosen)
        return chosen if limit is None else chosen[:limit]
    refuted = [c for c in claims if c["outcome"] == "refuted"]
    rest = [c for c in claims if c["outcome"] != "refuted"]
    rng.shuffle(rest)
    if limit == 0:
        raise SystemExit(
            "--all-refuted con --limit 0 produce un foglio di soli refutati: chi "
            "codifica lo capisce dal primo blocco e il foglio smette di essere cieco."
        )
    chosen = refuted + (rest if limit is None else rest[:limit])
    rng.shuffle(chosen)
    return chosen


def _rows(run_dir: Path, name: str) -> list[dict[str, str]]:
    path = run_dir / name
    if not path.is_file():
        raise SystemExit(f"{path} non esiste: e' una directory di corsa GAL finita?")
    csv.field_size_limit(10**7)
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="directory NON versionata")
    parser.add_argument("--items", type=Path, default=REPO / "eval_sets/gal/items.yaml")
    parser.add_argument("--content-root", type=Path, default=REPO / "eval_sets/gal")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None, help="quanti controlli sorteggiare")
    parser.add_argument("--all-refuted", action="store_true")
    parser.add_argument(
        "--only-items",
        type=Path,
        default=None,
        metavar="FILE",
        help=(
            "un item id per riga: il censimento si restringe a quegli item. Esiste "
            "perche' 191 asserzioni refutate sono troppe da codificare a mano, e la "
            "selezione che conta viene da fuori --- gli item su cui due letture cieche "
            "indipendenti concordano nel dire che la soluzione e' corretta (D92). I "
            "controlli restano sorteggiati da TUTTO il resto, non dal sottoinsieme, o "
            "il foglio smetterebbe di avere controlli"
        ),
    )
    args = parser.parse_args(argv)

    out = assert_not_versioned(args.out, reason="GAL problem statements (corpus text)")
    out.mkdir(parents=True, exist_ok=True)

    claims = _rows(args.run_dir, "claims_gal.csv")
    results = {r["item_id"]: r for r in _rows(args.run_dir, "results_gal.csv")}
    items = {i.item_id: i for i in load_gal_items(args.items)}
    claims = [c for c in claims if c["item_id"] in items and c["expression"]]

    if args.only_items is not None:
        wanted = {
            line.strip()
            for line in args.only_items.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        missing = wanted - {c["item_id"] for c in claims}
        if missing:
            raise SystemExit(
                f"{len(missing)} item non hanno claim in questa corsa: {sorted(missing)[:5]}. "
                "Un foglio costruito su una lista che non corrisponde alla corsa "
                "codificherebbe qualcos'altro."
            )
        claims = [c for c in claims if c["outcome"] != "refuted" or c["item_id"] in wanted]

    chosen = select(claims, args.seed, args.limit, all_refuted=args.all_refuted)

    problems: dict[str, str] = {}
    for claim in chosen:
        item_id = claim["item_id"]
        if item_id not in problems:
            try:
                problems[item_id] = load_problem_text(items[item_id], args.content_root)
            except OSError as exc:
                problems[item_id] = f"[testo non leggibile su questa macchina: {exc}]"

    lines = [
        "# RQ3 --- foglio di codifica, a livello di asserzione",
        "",
        "Per ogni blocco: **il passo afferma questo, ed e' vero?**",
        "",
        "Non e' chiesto di rifare l'esercizio ne' di giudicare la soluzione "
        "intera. Il problema e' li' perche' spesso definisce le convenzioni "
        "(un prodotto scalare pesato, per esempio) da cui dipende la risposta.",
        "",
        "La terza casella e' quella che porta il risultato: **l'asserzione e' "
        "falsa ma il passo diceva un'altra cosa** significa che a sbagliare e' "
        "stata la formalizzazione, non il ragionamento --- e sono due difetti "
        "con due rimedi diversi.",
        "",
        "Nessun verdetto automatico compare qui (`ANNOTATION-PROTOCOL.md` §3): "
        "una parte di questi blocchi il CAS li ha verificati, e non si vede quali.",
        "",
    ]
    key_path = out / "claim_key.csv"
    with key_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(KEY_COLUMNS)
        for position, claim in enumerate(chosen, start=1):
            code = f"C{position:04d}"
            lines += block(
                code,
                problems[claim["item_id"]],
                claim.get("statement", ""),
                claim["expression"],
            )
            writer.writerow(
                [
                    code,
                    position,
                    claim["item_id"],
                    claim["step_index"],
                    claim["claim_id"],
                    claim["kind"],
                    claim["outcome"],
                    results.get(claim["item_id"], {}).get("stratum", ""),
                    args.seed,
                    str(args.run_dir),
                ]
            )

    sheet = out / "claim_sheet.md"
    sheet.write_text("\n".join(lines), encoding="utf-8")
    counts: dict[str, int] = defaultdict(int)
    for claim in chosen:
        counts[claim["outcome"]] += 1
    print(f"{len(chosen)} asserzioni ({dict(counts)})")
    print(f"  foglio cieco : {sheet}")
    print(f"  chiave       : {key_path}   (NON aprirla prima di aver codificato)")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
