#!/usr/bin/env python3
"""Il foglio delle asserzioni, riletto: cosa era davvero una refutazione (D92).

    python scripts/rq3_claim_result.py ~/audit_claim
    python scripts/rq3_claim_result.py ~/audit_claim --sheet claim_sheet.md

**La domanda a cui questo risponde, e che l'altro lettore non poteva.**
`rq3_audit_result.py` incrocia un giudizio sulla SOLUZIONE con l'esito del CAS,
e il CAS non ha giudicato una soluzione: ha refutato **un'asserzione**. Le due
cose divergono nei due versi --- una soluzione giusta puo' contenere un passo
falso che non cambia la risposta finale, e un passo vero puo' essere
formalizzato in un'asserzione falsa --- quindi quel tasso misura quanto spesso un
passo falso cambia la risposta, non se il CAS aveva ragione.

**Tre categorie, e sono il risultato.** Su un'asserzione che il CAS ha refutato:

* **falsa** --- il CAS aveva ragione: il passo contiene un'affermazione falsa;
* **vera** --- il CAS ha refutato qualcosa di vero. E' la refutazione da
  spiegare, e il capitolo non puo' contarla come errore del modello;
* **il passo non afferma questo** --- il claim e' falso *e* travisa il passo:
  **mis-formalizzazione**. Non e' un errore del modello nel ragionamento ne' un
  difetto del verificatore, ed e' la categoria che il foglio a livello di
  soluzione non poteva registrare affatto.

**La prima codifica umana letta da qui e' D103**: sulle asserzioni refutate la
persona non trova mai un «vera», e 29 refutazioni su 36 decise sono
mis-formalizzazioni --- su un campione scelto apposta, quindi senza estendere
quelle proporzioni alla corsa.

**I controlli si riportano a parte.** Un'asserzione che il CAS **non** ha
refutato e che chi codifica chiama falsa e' una **refutazione mancata**, che e'
una domanda diversa dal censimento e non entra nel suo tasso.

**Cosa NON fa**, e sono rifiuti come nell'altro lettore: non aggrega fra strati
(D1), non piega gli indecisi in nessuna categoria (D2), e non riporta un tasso
su una codifica parziale --- un blocco senza casella spuntata non e' un «non so»,
e' un blocco che nessuno ha letto.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import Protocol

REPO = Path(__file__).resolve().parent.parent

TRUE = "vera"
FALSE = "falsa"
MISFORMALISED = "non lo afferma"
UNSURE = "non so decidere"

#: Le quattro caselle del foglio delle asserzioni, riconosciute dal loro inizio
#: come nell'altro lettore: il foglio le scrive senza accenti e ancorarsi al
#: testo intero le renderebbe fragili a una virgola.
VERDICTS = {
    "l'asserzione e' vera": TRUE,
    "l'asserzione e' falsa": FALSE,
    "il passo non afferma questo": MISFORMALISED,
    "non so decidere": UNSURE,
    # La copia per la docente chiama «altro» la stessa casella: «non so decidere»
    # su un foglio che va a chi tiene il corso suona come «non so farlo». Le due
    # diciture sono una categoria sola, o l'accordo fra i due fogli misurerebbe
    # quale modulo ha in mano chi codifica.
    "altro": UNSURE,
}

#: L'ordine in cui le categorie si leggono: prima cosa dice della refutazione,
#: poi cosa resta indeciso.
ORDER = (FALSE, TRUE, MISFORMALISED, UNSURE)

STRATUM_ORDER = ("fully_verifiable", "partially_verifiable", "not_verifiable")


def _audit_result() -> ModuleType:
    """L'altro lettore, importato per il suo parser.

    Importato invece che ricopiato: la forma di un foglio compilato e' la stessa
    --- blocchi, caselle spuntate, `note:` --- e due parser da tenere in passo
    sono due parser che prima o poi divergono in silenzio.
    """
    path = REPO / "scripts" / "rq3_audit_result.py"
    spec = importlib.util.spec_from_file_location("rq3_audit_result", path)
    if spec is None or spec.loader is None:  # pragma: no cover - percorso fisso
        raise SystemExit(f"non riesco a caricare {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class HasCoding(Protocol):
    """Cio' che serve di una codifica, senza importarne la classe.

    Il parser vive nell'altro script e si carica per percorso, quindi il suo
    `Coding` non e' un tipo importabile qui. Un protocollo dice quali due campi
    questo script usa, che e' anche la documentazione di cosa lega i due
    lettori.
    """

    blind_code: str
    verdict: str


def read_key(path: Path) -> dict[str, dict[str, str]]:
    if not path.is_file():
        raise SystemExit(f"{path} non esiste: la chiave e' scritta accanto al foglio.")
    with path.open(encoding="utf-8") as handle:
        return {row["blind_code"]: row for row in csv.DictReader(handle)}


def cross(
    codings: Sequence[HasCoding], key: dict[str, dict[str, str]]
) -> tuple[dict[str, Counter[str]], dict[str, Counter[str]], list[str]]:
    """Il censimento, i controlli e i codici che la chiave non conosce.

    Due tabelle separate e non una colonna in piu': su un'asserzione refutata la
    domanda e' *il CAS aveva ragione?*, su una non refutata e' *il CAS ha
    lasciato passare qualcosa?*. Sommarle darebbe un numero che non risponde a
    nessuna delle due.
    """
    refuted: dict[str, Counter[str]] = defaultdict(Counter)
    controls: dict[str, Counter[str]] = defaultdict(Counter)
    unknown: list[str] = []
    for coding in codings:
        code = coding.blind_code
        row = key.get(code)
        if row is None:
            unknown.append(code)
            continue
        stratum = row.get("stratum") or "senza strato"
        table = refuted if row.get("cas_outcome") == "refuted" else controls
        table[stratum][coding.verdict] += 1
    return refuted, controls, unknown


def _print_table(title: str, table: dict[str, Counter[str]], *, conditional: bool) -> None:
    if not table:
        return
    print(f"\n--- {title} ---")
    header = f"{'strato':<24}" + "".join(f"{name:>16}" for name in ORDER)
    print(header)
    for stratum in [*STRATUM_ORDER, *sorted(set(table) - set(STRATUM_ORDER))]:
        counts = table.get(stratum)
        if not counts:
            continue
        row = "".join(f"{counts[name]:>16}" for name in ORDER)
        print(f"{stratum:<24}{row}")
        decided = counts[FALSE] + counts[TRUE] + counts[MISFORMALISED]
        if conditional and decided:
            right = counts[FALSE]
            print(
                f"  il CAS aveva ragione sul passo: {right}/{decided} "
                f"({100 * right / decided:.0f}% delle decise); di quelle che non lo erano, "
                f"{counts[MISFORMALISED]} sono formalizzazioni storte e non errori del modello"
            )


def report(
    refuted: dict[str, Counter[str]],
    controls: dict[str, Counter[str]],
    untouched: list[str],
    unknown: list[str],
    total: int,
) -> None:
    print(f"blocchi nel foglio      {total}")
    print(f"  codificati            {total - len(untouched)}")
    print(f"  ancora vuoti          {len(untouched)}")
    if untouched:
        print(f"\nNessun tasso su una codifica parziale: mancano {len(untouched)} blocchi.")
        return
    _print_table("asserzioni che il CAS ha REFUTATO", refuted, conditional=True)
    _print_table("controlli: asserzioni che il CAS non ha refutato", controls, conditional=False)
    if any(counts[FALSE] for counts in controls.values()):
        print(
            "\nUn controllo codificato «falsa» e' una REFUTAZIONE MANCATA: il CAS "
            "non ha segnalato un'asserzione che chi codifica dice falsa. E' una "
            "domanda diversa dal censimento e non entra nel suo tasso."
        )
    if unknown:
        print(f"\n{len(unknown)} codici non sono nella chiave: {', '.join(unknown[:5])}")
    print("\nNessun totale fra strati: una cifra che spanna due strati non ha")
    print("interpretazione, e questo script non la calcola (D1).")


def same_assertions(
    first: dict[str, dict[str, str]], second: dict[str, dict[str, str]]
) -> list[str]:
    """I codici condivisi che nelle due chiavi indicano asserzioni DIVERSE.

    Due fogli generati con selezioni diverse numerano da `C0001` entrambi, quindi
    lo stesso codice cieco puo' indicare due asserzioni diverse --- ed e' successo:
    il primo foglio umano e il censimento completo non avevano un solo codice in
    comune che indicasse la stessa cosa. Un accordo calcolato per codice su due
    fogli cosi' misura coppie a caso, e senza questo controllo lo farebbe in
    silenzio.
    """
    return sorted(
        code
        for code in set(first) & set(second)
        if (first[code]["item_id"], first[code]["claim_id"])
        != (second[code]["item_id"], second[code]["claim_id"])
    )


def agreement(
    first: Sequence[HasCoding], second: Sequence[HasCoding]
) -> tuple[int, int, list[str]]:
    """Accordo grezzo sui blocchi codificati in entrambi, e i codici discordi.

    Grezzo e non kappa, per la ragione dell'altro lettore: su poche decine di
    blocchi l'intervallo sarebbe piu' largo della stima, e i casi discordi si
    guardano uno per uno.
    """
    theirs = {c.blind_code: c.verdict for c in second}
    shared = [c for c in first if c.blind_code in theirs]
    disagreed = sorted(c.blind_code for c in shared if c.verdict != theirs[c.blind_code])
    return len(shared) - len(disagreed), len(shared), disagreed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit_dir", type=Path, help="la directory scritta da rq3_claim_sheet.py")
    parser.add_argument("--sheet", default="claim_sheet.md")
    parser.add_argument("--key", default="claim_key.csv")
    parser.add_argument(
        "--second",
        type=Path,
        default=None,
        metavar="DIR",
        help=(
            "un'altra directory con foglio compilato e chiave (p.es. la codifica del "
            "modello sul censimento): stampa l'accordo sui blocchi comuni, dopo aver "
            "verificato che uno stesso codice indichi la stessa asserzione nelle due chiavi"
        ),
    )
    parser.add_argument(
        "--second-sheet",
        default=None,
        help=(
            "il nome del foglio COMPILATO dentro --second; per default uguale a --sheet. "
            "Serve perche' nel censimento il foglio bianco e quello compilato dal modello "
            "sono due file diversi, e leggere il bianco confronta con niente"
        ),
    )
    args = parser.parse_args(argv)

    module = _audit_result()
    try:
        codings, untouched = module.parse_sheet(args.audit_dir / args.sheet, VERDICTS)
    except module.SheetError as exc:
        raise SystemExit(str(exc)) from exc
    key = read_key(args.audit_dir / args.key)
    refuted, controls, unknown = cross(codings, key)
    report(refuted, controls, untouched, unknown, len(codings) + len(untouched))

    if args.second is not None:
        other_key = read_key(args.second / args.key)
        clash = same_assertions(key, other_key)
        if clash:
            raise SystemExit(
                f"{len(clash)} codici indicano asserzioni diverse nelle due chiavi "
                f"({', '.join(clash[:5])}): i due fogli vengono da selezioni diverse, e "
                "un accordo calcolato per codice misurerebbe coppie a caso."
            )
        other_sheet = args.second / (args.second_sheet or args.sheet)
        try:
            other, _ = module.parse_sheet(other_sheet, VERDICTS)
        except module.SheetError as exc:
            raise SystemExit(str(exc)) from exc
        if not other:
            # E' successo nelle istruzioni stesse: il secondo comando puntava al
            # censimento BIANCO, e il confronto avrebbe detto soltanto "nessun
            # blocco in comune", che sembra un risultato e non un errore.
            raise SystemExit(
                f"{other_sheet} non ha nessun blocco codificato: e' un foglio bianco. "
                "Indica il foglio compilato con --second-sheet."
            )
        same, shared, disagreed = agreement(codings, other)
        print("\n--- doppia codifica ---")
        if not shared:
            print("  nessun blocco codificato in entrambi")
        else:
            print(f"  accordo grezzo  {same}/{shared} ({100 * same / shared:.0f}%)")
            if disagreed:
                print(f"  discordi        {', '.join(disagreed)}")
                print("  Sono questi a valere, non la percentuale: si guardano uno per uno.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
