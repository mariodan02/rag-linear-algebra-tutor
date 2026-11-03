#!/usr/bin/env python3
"""La stessa domanda, posta due volte nello stesso problema: la risposta tiene?

    python scripts/rq3_consistency.py results/rq3_gal_full_hpc/<run_id>

**Il calcolo vive in `linalg_rag.evaluation.consistency`**, non qui: stava
dentro questo `main` e quindi non poteva chiamarlo nessun altro --- in
particolare non `make_tables.py`, per cui la cifra finiva nel capitolo
dichiarata non verificabile per mancanza di una tabella versionata. Questo
script e' cio' che resta: la riga di comando e la stampa.

**Cosa misura, e perche' l'eval set la regala.** Un problema del libro degli
esercizi ha piu' sotto-domande sullo stesso oggetto --- `gal-p037-a`, `-b` e `-c`
parlano della stessa matrice --- e ognuna diventa un item scorato a se', con la
sua chiamata al modello. Quando due sotto-domande chiedono *la stessa cosa*
(il determinante di quella matrice), il modello la calcola due volte in modo
indipendente, e le due risposte si possono confrontare fra loro **senza alcun
riferimento e senza alcun essere umano**.

E' una misura di affidabilita' test-retest che nessuno ha progettato: cade fuori
dalla forma del corpus. Nessuna marginale la mostra, perche' entrambe le
risposte possono essere verificate, entrambe astenute, o una di ciascuna --- e
in aggregato si contano come due righe qualunque.

**Perche' non e' rumore di campionamento.** Le corse RQ3 girano a
`temperature: 0.0`. Le due chiamate differiscono nel *prompt* --- ogni
sotto-domanda chiede un'altra cosa --- non nel seme. Quindi una discordanza dice
che il calcolo non e' una funzione stabile del suo oggetto: dipende da che
altro si sta chiedendo.

**Tre scelte di disegno, tutte dichiarate perche' cambiano il numero.**

*Quali tipi contano.* Solo quelli in cui la risposta e' **determinata dalla
domanda**. `ROW_EQUIVALENCE` e' escluso benche' `types.py` lo elenchi fra i
value claim: due sotto-domande possono ridurre la stessa matrice a due forme
intermedie diverse ed entrambe essere giuste. Includerlo faceva salire il tasso
di dieci punti contando come contraddizione una liberta' legittima.

*Cosa e' la domanda.* Tutto tranne l'operando che porta la risposta, che
`ANSWER_OPERAND` (D28) gia' dichiara per ogni tipo. Non e' una lista scritta qui.

*Come si confrontano due risposte.* **Semanticamente, chiedendo al CAS**, mai per
stringa: `"h*(1-h)"` e `"h*(1 - h)"` sono la stessa risposta, e `i*sqrt(2)`
contro `I*sqrt(2)` pure. Su un confronto testuale erano due discordanze su
quindici, cioe' il 13% del risultato era spaziatura.

*Cosa NON e' una ripetizione.* Due claim dello stesso item sono due passi di una
derivazione: una soluzione puo' asserire una matrice al passo 3 e un'altra al
passo 7 senza contraddirsi. Sono esclusi dal tasso e contati a parte.

**Una discordanza di sola SCRITTURA conta come discordanza, ed e' giusto cosi'.**
`i*sqrt(2)` contro `I*sqrt(2)`: la prima e' un simbolo libero chiamato `i`, la
seconda l'unita' immaginaria, e il CAS legge due oggetti diversi. La misura non
separa "il modello ha calcolato due cose diverse" da "il modello ha scritto la
stessa cosa in due modi che il verificatore non riconosce come uno" --- e non
deve, perche' a valle le conseguenze sono le stesse.

**Nessuna cifra di qui e' un tasso di errore.** Due risposte discordi dicono che
almeno una e' sbagliata, mai quale; due risposte concordi non dicono che siano
giuste. E' esattamente la ragione per cui la misura non ha bisogno di un
riferimento --- e il limite che viene con quel vantaggio.
"""

import argparse
import csv
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from linalg_rag.evaluation.consistency import measure  # noqa: E402
from linalg_rag.verification.dispatch import Budgets  # noqa: E402

csv.field_size_limit(10**7)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--claims", default="claims_gal.csv")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--show", type=int, default=10, help="quante discordanze stampare")
    args = parser.parse_args(argv)

    path = args.run_dir / args.claims
    if not path.is_file():
        raise SystemExit(f"{path} non esiste: serve una run dir con i claim (D65).")
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    result = measure(rows, Budgets(max_entries=1024, seconds=args.seconds, tolerance=None))
    if not result.repeated:
        raise SystemExit(
            "nessuna domanda e' posta in piu' di una sotto-domanda dello stesso "
            "problema: non c'e' niente da confrontare, e un tasso su zero casi "
            "non e' un tasso"
        )

    share = 100 * len(result.discordant) / result.repeated
    print(f"claim letti                       {len(rows)}")
    print(f"domande poste piu' volte          {result.repeated}")
    print(f"  risposte DISCORDI               {len(result.discordant)}  ({share:.0f}%)")
    print(f"  il CAS non ha saputo decidere   {result.undecided}   (fuori dal tasso, D2)")
    print(f"  escluse, piu' passi in un item  {result.multi_step}   (fuori dal tasso)")
    print()
    print("Non e' un tasso di errore: due risposte discordi dicono che almeno una")
    print("e' sbagliata, mai quale, e due concordi non dicono che siano giuste.")
    if result.discordant:
        print()
        for (problem, kind, _), answers in result.discordant[: args.show]:
            print(f"== {problem}  {kind}")
            for answer in sorted(answers, key=lambda a: a.item_id):
                print(f"     {answer.item_id:14} {answer.outcome:9} {answer.payload[:88]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
