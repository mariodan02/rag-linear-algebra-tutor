#!/usr/bin/env python3
"""Il foglio d'audit codificato alla cieca da un modello INDIPENDENTE (D90).

    python scripts/rq3_audit_model.py \\
        ~/.rq3_archivio/audit_soluzioni_superato/audit_sheet_160_con_libro.md \\
        --out ~/.rq3_archivio/audit_soluzioni_superato/codifica_modello.csv \\
        --base-url http://127.0.0.1:8000/v1 --model <nome-servito>

**Cosa e', e soprattutto cosa non e'.** D24 chiede una ground truth
**indipendente dal sistema**, e questo non e' un essere umano: e' una seconda
lettura, fatta da un modello che non ha scritto le soluzioni, non ha fatto da
giudice e non ha scritto il verificatore. Non chiude l'audit e non va riportata
come se lo facesse. Serve a due cose:

* **restringere il lavoro umano**: dove questa lettura e la prima concordano su
  «corretta» per un item che il CAS ha refutato, la refutazione e' sospetta e
  vale la pena guardarla; dove discordano, la persona ha una domanda precisa;
* **essere falsificata**: un campione codificato da una persona dice se questa
  lettura vale qualcosa. Se non concorda, la cifra non si riporta --- e questa
  e' la ragione per cui il campione umano resta necessario anche cosi'.

**Perche' il compito e' un confronto e non una derivazione.** Ogni blocco porta
la soluzione del **libro**, che per questi item esiste sempre ed e' scritta
dall'autrice del corso. Al modello non si chiede di risolvere l'esercizio ma di
dire se le due soluzioni arrivano alla stessa cosa e, se no, da quale passo in
poi divergono. E' la stessa riduzione che rende il foglio umano praticabile.

**Cieco per costruzione**: il foglio non contiene verdetti del CAS ne' del
giudice (`ANNOTATION-PROTOCOL.md` §3) e questo script non legge la chiave. Non
puo' confermare lo strumento perche' non sa cosa lo strumento ha detto.

**Tre risposte, non due.** `non so decidere` esiste ed e' incoraggiata: in
algebra lineare le rappresentazioni corrette sono spesso infinite, e un
«corretta» messo per chiudere il blocco e' l'errore che favorisce il sistema.
Gli indecisi restano fuori da ogni tasso (D2).

**Checkpoint per blocco** (D64): il file d'uscita e' anche la ripresa, e un
blocco gia' codificato non si richiede.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from linalg_rag.models.chat_backend import BackendError, ChatCompletionsBackend  # noqa: E402
from linalg_rag.protocols import ChatMessage, GenerationParams, MessageRole  # noqa: E402

CORRECT = "corretta"
WRONG = "sbagliata"
UNSURE = "non so decidere"
VERDICTS = (CORRECT, WRONG, UNSURE)

#: Il compito a livello di ASSERZIONE (D92). I nomi sono quelli che
#: `rq3_claim_result.py` legge dal foglio compilato, e un test tiene i due
#: vocabolari uguali: se divergessero, ogni codifica del modello arriverebbe al
#: lettore come un blocco vuoto.
CLAIM_TRUE = "vera"
CLAIM_FALSE = "falsa"
CLAIM_MISFORMALISED = "non lo afferma"
CLAIM_VERDICTS = (CLAIM_TRUE, CLAIM_FALSE, CLAIM_MISFORMALISED, UNSURE)

#: `A` per il foglio a livello di soluzione, `C` per quello a livello di
#: asserzione (D92). La lettera era fissata ad `A`, e il preflight sul cluster lo
#: ha preso prima del lancio: il job avrebbe caricato il modello e poi rifiutato
#: il foglio delle asserzioni come "senza blocchi".
_BLOCK = re.compile(r"^## ([A-Z]\d{4})\s*$", re.M)
_COLUMNS = ("blind_code", "verdetto", "primo_passo_sbagliato", "libro_consultato", "nota")

SYSTEM = "\n".join(
    (
        "Sei un correttore di esercizi di algebra lineare e geometria di un corso",
        "universitario italiano.",
        "",
        "Ti vengono dati: il testo di un problema, la soluzione scritta da un sistema",
        "automatico, e la soluzione dello stesso esercizio presa dal libro di testo del",
        "corso.",
        "",
        "Il tuo compito NON e' risolvere l'esercizio. E' confrontare le due soluzioni e",
        "dire se il sistema automatico afferma qualcosa che il libro contraddice.",
        "",
        "REGOLA DECISIVA: diverso dal libro NON vuol dire sbagliato. In algebra lineare",
        "le risposte corrette sono spesso infinite --- una base diversa dello stesso",
        "sottospazio, un sistema riga-equivalente, un autovettore moltiplicato per uno",
        "scalare, un parametro chiamato con un'altra lettera, una forma parametrica con",
        'un altro punto di partenza: tutte corrette. Marca "sbagliata" solo quando il',
        "sistema afferma un VALORE che il libro contraddice, o una proprieta' che dal",
        "libro risulta falsa.",
        "",
        "Se non riesci a stabilire se due forme diverse sono la stessa cosa, rispondi",
        '"non so decidere". E\' una risposta legittima e preferibile a un giudizio',
        "inventato: gli indecisi vengono contati a parte e non inquinano nessuna",
        'statistica, mentre un "corretta" messo per chiudere il blocco sposta un',
        "risultato.",
        "",
        "Rispondi SOLO con un oggetto JSON, senza testo intorno e senza blocchi di",
        "codice:",
        '{"verdetto": "corretta" | "sbagliata" | "non so decidere",',
        ' "primo_passo_sbagliato": <numero del passo, oppure null>,',
        ' "nota": "<una frase sul perche\'>"}',
    )
)


CLAIM_SYSTEM = "\n".join(
    (
        "Sei un correttore di esercizi di algebra lineare e geometria di un corso",
        "universitario italiano.",
        "",
        "Ti vengono dati: il testo di un problema, UN passo di una soluzione scritta da",
        "un sistema automatico, e l'asserzione che il sistema ha formalizzato da quel",
        "passo, come campi JSON.",
        "",
        "Il tuo compito NON e' giudicare la soluzione intera ne' rifare l'esercizio.",
        "Rispondi a due domande su quell'unica asserzione: il passo afferma davvero",
        "questo? ed e' vero, date le definizioni del problema?",
        "",
        "Leggi il problema con attenzione: puo' definire convenzioni da cui dipende la",
        "risposta, per esempio un prodotto scalare pesato invece di quello standard.",
        "",
        "Tre risposte possibili, piu' una:",
        '- "vera": il passo afferma questo, ed e\' vero;',
        '- "falsa": il passo afferma questo, ed e\' falso;',
        "- \"non lo afferma\": l'asserzione e' falsa ma il passo diceva un'altra cosa ---",
        "  la formalizzazione ha perso o cambiato qualcosa (vettori sbagliati, una forma",
        "  diversa da quella del problema, una convenzione diversa);",
        '- "non so decidere": non riesci a stabilirlo. E\' una risposta legittima e',
        "  preferibile a un giudizio inventato.",
        "",
        "Rispondi SOLO con un oggetto JSON, senza testo intorno e senza blocchi di",
        "codice:",
        '{"verdetto": "vera" | "falsa" | "non lo afferma" | "non so decidere",',
        ' "nota": "<una frase sul perche\'>"}',
    )
)


@dataclass(frozen=True)
class Block:
    """Un blocco del foglio: quello che il codificatore vede, e nient'altro."""

    code: str
    body: str


def read_blocks(path: Path) -> list[Block]:
    text = path.read_text(encoding="utf-8")
    marks = list(_BLOCK.finditer(text))
    if not marks:
        raise SystemExit(f"{path} non contiene blocchi `## Xnnnn`: e' un foglio d'audit?")
    if "refut" in text.lower() or "verified" in text.lower():
        # Il foglio non deve portare verdetti: se ne porta, la codifica che ne
        # esce conferma lo strumento invece di auditarlo (§3), e nessuna
        # rilettura successiva puo' piu' distinguere le due cose.
        raise SystemExit(
            f"{path} sembra contenere un verdetto ('refutata'/'verified'). "
            "Un foglio cieco non li porta: genera il foglio con rq3_audit_sheet.py."
        )
    blocks = []
    for index, mark in enumerate(marks):
        end = marks[index + 1].start() if index + 1 < len(marks) else len(text)
        blocks.append(Block(code=mark.group(1), body=text[mark.end() : end].strip()))
    return blocks


def already_done(path: Path) -> dict[str, dict[str, str]]:
    """I blocchi gia' codificati, che sono anche la ripresa."""
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8", newline="") as handle:
        return {row["blind_code"]: row for row in csv.DictReader(handle)}


#: Il blocco di ragionamento che diversi modelli emettono prima della risposta.
#: Va tolto PRIMA di cercare il JSON, non dopo: dentro ci sono graffe --- LaTeX,
#: insiemi, matrici --- e una ricerca del primo `{` le prendeva, producendo 34
#: fallimenti su 160 alla prima corsa. Non e' specifico di un fornitore: e' una
#: convenzione che piu' famiglie di modelli usano.
_THINKING = re.compile(r"<think>.*?(</think>|$)", re.S)


def _json_objects(payload: str) -> list[dict[str, object]]:
    """Ogni oggetto JSON ben formato nel testo, nell'ordine in cui appare.

    Cercato con `raw_decode` a partire da ogni graffa aperta invece che con una
    regex: `\\{.*\\}` e' avida e, su una risposta che contiene matematica in
    LaTeX, si estende dalla prima graffa del ragionamento all'ultima della
    risposta --- catturando qualcosa che non e' JSON e non lo diventa.
    """
    decoder = json.JSONDecoder()
    found: list[dict[str, object]] = []
    for index, char in enumerate(payload):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(payload[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            found.append(value)
    return found


def parse_reply(text: str, verdicts: tuple[str, ...] = VERDICTS) -> tuple[str, str, str]:
    """Il verdetto, il passo e la nota --- o un'eccezione.

    Una risposta che non si legge **non e' un verdetto**: risalire a un
    «corretta» da una risposta malformata inventerebbe una codifica, ed e'
    esattamente la direzione in cui l'errore favorisce il sistema.
    """
    payload = _THINKING.sub(" ", text).strip()
    if payload.startswith("```"):
        payload = re.sub(r"^```[a-z]*\n|\n```$", "", payload).strip()
    candidates = [obj for obj in _json_objects(payload) if "verdetto" in obj]
    if not candidates:
        raise ValueError(f"nessun oggetto JSON con un verdetto: {payload[:120]!r}")
    # L'ultimo: se il modello si corregge, la risposta e' quella che ha dato per
    # ultima, non la prima che ha abbozzato.
    data = candidates[-1]
    verdict = str(data.get("verdetto", "")).strip().lower()
    if verdict not in verdicts:
        raise ValueError(f"verdetto {verdict!r} fuori da quelli ammessi {verdicts}")
    step = data.get("primo_passo_sbagliato")
    note = str(data.get("nota", "")).replace("\n", " ").strip()
    return verdict, ("" if step is None else str(step)), note


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sheet", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=3000,
        help=(
            "un modello che ragiona prima di rispondere consuma il budget nel "
            "ragionamento: a 1200 la prima corsa ha perso 13 blocchi troncati dentro "
            "il blocco di pensiero, senza mai arrivare al JSON"
        ),
    )
    parser.add_argument(
        "--extra",
        default=None,
        metavar="JSON",
        help=(
            "campi aggiuntivi per la richiesta, come oggetto JSON. Esiste perche' la "
            "manopola che serve qui e' specifica del server e questo script non deve "
            "nominare un fornitore (convenzione di RQ5): il job la passa dall'esterno"
        ),
    )
    parser.add_argument("--limit", type=int, default=None, help="solo i primi N, per una prova")
    parser.add_argument(
        "--task",
        choices=("solution", "claim"),
        default="solution",
        help=(
            "solution: il foglio a livello di soluzione, con il libro accanto. "
            "claim: il foglio a livello di asserzione (D92), che e' la domanda a cui il "
            "CAS ha davvero risposto"
        ),
    )
    args = parser.parse_args(argv)
    system, verdicts = (
        (CLAIM_SYSTEM, CLAIM_VERDICTS) if args.task == "claim" else (SYSTEM, VERDICTS)
    )

    blocks = read_blocks(args.sheet)
    if args.limit:
        blocks = blocks[: args.limit]
    done = already_done(args.out)
    backend = ChatCompletionsBackend(
        base_url=args.base_url, model_id=args.model, timeout_s=args.timeout, retries=2
    )
    # Temperatura zero: la codifica di un blocco non deve dipendere dal seme.
    # `rq3_consistency.py` mostra che non basta a renderla stabile, ed e' la
    # ragione per cui questa lettura va falsificata contro una persona.
    params = GenerationParams(
        temperature=0.0,
        max_output_tokens=args.max_tokens,
        extra=json.loads(args.extra) if args.extra else {},
    )

    fresh = not args.out.is_file()
    with args.out.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(_COLUMNS))
        if fresh:
            writer.writeheader()
            handle.flush()
        for n, block in enumerate(blocks, start=1):
            if block.code in done:
                continue
            messages = (
                ChatMessage(role=MessageRole.SYSTEM, content=system),
                ChatMessage(role=MessageRole.USER, content=block.body),
            )
            try:
                reply = backend.generate(messages, params)
                verdict, step, note = parse_reply(reply.text, verdicts)
            except (BackendError, ValueError, json.JSONDecodeError) as exc:
                # Non si scrive una riga: un blocco senza risposta e' un blocco
                # che nessuno ha letto, e la differenza fra quello e un «non so»
                # e' fra un dato e la sua assenza. Una ripresa lo richiede.
                print(f"[{n}/{len(blocks)}] {block.code}: NESSUNA RISPOSTA --- {exc}", flush=True)
                continue
            writer.writerow(
                {
                    "blind_code": block.code,
                    "verdetto": verdict,
                    "primo_passo_sbagliato": step,
                    # Il foglio delle asserzioni non porta il libro: dire «si'»
                    # li' dichiarerebbe una consultazione mai avvenuta.
                    "libro_consultato": "si" if args.task == "solution" else "no",
                    "nota": note,
                }
            )
            handle.flush()
            print(f"[{n}/{len(blocks)}] {block.code}: {verdict} {step}".rstrip(), flush=True)

    coded = already_done(args.out)
    missing = [b.code for b in blocks if b.code not in coded]
    print(f"\ncodificati {len(coded)}/{len(blocks)}")
    if missing:
        print(f"senza risposta: {', '.join(missing[:10])}{'...' if len(missing) > 10 else ''}")
        print("Rilancia lo stesso comando: i blocchi gia' fatti non si richiedono.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
