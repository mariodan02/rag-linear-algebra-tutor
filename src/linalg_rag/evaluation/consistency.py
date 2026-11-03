"""La stessa domanda posta due volte nello stesso problema: la risposta tiene?

**Un test-retest che nessuno ha progettato** (D78). Un problema del libro degli
esercizi ha piu' sotto-domande sullo stesso oggetto --- `gal-p037-a`, `-b` e `-c`
parlano della stessa matrice --- e ognuna diventa un item scorato a se', con la
sua chiamata al modello. Quando due sotto-domande chiedono *la stessa cosa*, il
modello la calcola due volte in modo indipendente, e le due risposte si
confrontano **senza alcun riferimento e senza alcun essere umano**.

**E non e' rumore di campionamento.** Le corse RQ3 girano a `temperature: 0.0`;
le due chiamate differiscono nel *prompt*, non nel seme. Una discordanza dice
quindi che il calcolo non e' una funzione stabile del suo oggetto: dipende da
che altro si sta chiedendo.

**Perche' e' un modulo e non piu' uno script.** Il calcolo viveva dentro il
`main` di `scripts/rq3_consistency.py`, quindi nessun altro poteva chiamarlo ---
e in particolare non poteva chiamarlo `make_tables.py`, per cui la cifra
finiva nel capitolo dichiarata *non verificabile* per mancanza di una tabella
versionata. Sta qui accanto ad `agreement.py` perche' e' la stessa classe di
cosa: una misura derivata da una corsa, versionata e testabile.

**Nessuna cifra di qui e' un tasso di errore.** Due risposte discordi dicono che
almeno una e' sbagliata, mai quale; due concordi non dicono che siano giuste.
E' esattamente la ragione per cui la misura non ha bisogno di un riferimento ---
e il limite che viene con quel vantaggio.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from linalg_rag.types import ClaimKind
from linalg_rag.verification.dispatch import Budgets
from linalg_rag.verification.schema import ANSWER_OPERAND

__all__ = [
    "DETERMINATE_KINDS",
    "Answer",
    "Consistency",
    "group",
    "measure",
    "problem_of",
]


#: I tipi la cui risposta e' una FUNZIONE della domanda, e quindi due risposte
#: diverse alla stessa domanda sono una contraddizione.
#:
#: Scritto qui e non derivato dal commento «value claims» di `types.py`, perche'
#: quel commento risponde a un'altra domanda --- *esiste un riferimento con cui
#: confrontarsi?* --- e le due liste non coincidono. `ROW_EQUIVALENCE` ha un
#: riferimento e **non** una risposta unica: ogni matrice riga-equivalente va
#: bene, quindi due riduzioni intermedie diverse sono entrambe corrette. Lo
#: stesso vale per basi e autovettori, che stanno gia' fra i property claim.
#:
#: `EIGENVALUES` e' dentro perche' l'insieme e' determinato; l'ordine no, e il
#: confronto sotto lo tratta come un multiinsieme (Cap. 2, §2.7.3).
DETERMINATE_KINDS: frozenset[ClaimKind] = frozenset(
    {
        ClaimKind.DETERMINANT_VALUE,
        ClaimKind.TRACE_VALUE,
        ClaimKind.RANK,
        ClaimKind.NULLITY,
        ClaimKind.DIMENSION,
        ClaimKind.CHARACTERISTIC_POLYNOMIAL,
        ClaimKind.EIGENVALUES,
        ClaimKind.MATRIX_INVERSE,
        ClaimKind.LINEAR_MAP_MATRIX,
        ClaimKind.INNER_PRODUCT_VALUE,
        ClaimKind.NORM_VALUE,
        ClaimKind.DISTANCE_VALUE,
        ClaimKind.ANGLE_VALUE,
    }
)

_SUBQUESTION = re.compile(r"-[a-z]$")


@dataclass(frozen=True)
class Answer:
    """Una risposta a una domanda, con l'item che l'ha data."""

    item_id: str
    payload: str
    outcome: str


def problem_of(item_id: str) -> str:
    """`gal-p037-b` -> `gal-p037`. La lettera finale e' la sotto-domanda."""
    return _SUBQUESTION.sub("", item_id)


def _question_and_answer(claim: dict[str, object], kind: ClaimKind) -> tuple[str, str] | None:
    """La domanda e la risposta, separate da `ANSWER_OPERAND` (D28)."""
    operand = ANSWER_OPERAND.get(kind)
    if operand is None:
        return None
    question = {k: v for k, v in sorted(claim.items()) if k not in (operand.value, "sub_answer")}
    return json.dumps(question, sort_keys=True), json.dumps(
        claim.get(operand.value), sort_keys=True
    )


def _same(first: str, second: str, kind: ClaimKind, budgets: Budgets) -> bool | None:
    """Le due risposte sono la stessa? `None` se il CAS non sa dirlo.

    Chiesto al CAS e non confrontato per stringa: la differenza fra `"h*(1-h)"` e
    `"h*(1 - h)"` e' spaziatura, non disaccordo.
    """
    if first == second:
        return True
    from sympy import simplify, sympify  # importato qui: pesa, e serve solo qui

    try:
        left, right = json.loads(first), json.loads(second)
    except json.JSONDecodeError:
        return None
    if isinstance(left, int) and isinstance(right, int):
        return left == right
    try:
        if kind is ClaimKind.EIGENVALUES and isinstance(left, list) and isinstance(right, list):
            # Insieme determinato, ordine no (Cap. 2, §2.7.3): confrontati come
            # multiinsiemi di (valore, molteplicita').
            def bag(spec: list[Any]) -> object:
                # `Any`, and not `object` with an ignore: these come straight
                # from `json.loads`, so the element type is genuinely unknown
                # here. The ignore that used to sit on this line covered the
                # subscript and not the `.get` beside it, which is how a second
                # error hid behind a suppressed first one.
                return sorted(
                    (str(simplify(sympify(str(e["value"])))), e.get("multiplicity")) for e in spec
                )

            return bool(bag(left) == bag(right))
        if isinstance(left, str) and isinstance(right, str):
            return bool(simplify(sympify(left) - sympify(right)) == 0)
        if isinstance(left, list) and isinstance(right, list):
            flat_left = [str(x) for row in left for x in (row if isinstance(row, list) else [row])]
            flat_right = [
                str(x) for row in right for x in (row if isinstance(row, list) else [row])
            ]
            if len(flat_left) != len(flat_right):
                return False
            return all(
                simplify(sympify(a) - sympify(b)) == 0
                for a, b in zip(flat_left, flat_right, strict=True)
            )
    except Exception:
        return None
    return None


def group(rows: list[dict[str, str]]) -> dict[tuple[str, str, str], list[Answer]]:
    """Le risposte, raggruppate per (problema, tipo, domanda)."""
    groups: dict[tuple[str, str, str], list[Answer]] = defaultdict(list)
    for row in rows:
        try:
            kind = ClaimKind(row["kind"])
        except ValueError:
            continue
        if kind not in DETERMINATE_KINDS:
            continue
        split = _question_and_answer(json.loads(row["expression"]), kind)
        if split is None:
            continue
        question, answer = split
        groups[(problem_of(row["item_id"]), row["kind"], question)].append(
            Answer(row["item_id"], answer, row["outcome"])
        )
    return groups


@dataclass(frozen=True)
class Consistency:
    """Cosa la corsa dice sulle domande poste piu' di una volta.

    I quattro numeri stanno insieme perche' separarli invita a citarne uno
    solo: `discordant` senza `repeated` e' un conteggio senza denominatore, e
    `undecided` e `multi_step` sono le due esclusioni che tengono onesto quel
    denominatore (D2 --- cio' che non e' stato chiesto non entra in un tasso).
    """

    #: Le domande poste in piu' di una sotto-domanda dello stesso problema.
    repeated: int
    #: Quelle su cui il CAS dice che due risposte differiscono, con le risposte.
    discordant: list[tuple[tuple[str, str, str], list[Answer]]]
    #: Quelle su cui il CAS non ha saputo dire se due risposte coincidono.
    undecided: int
    #: Domande escluse perche' le risposte vengono da piu' passi di UN item ---
    #: due passi di una derivazione, non due risposte alla stessa domanda.
    multi_step: int


def measure(rows: list[dict[str, str]], budgets: Budgets) -> Consistency:
    """Le domande ripetute di una corsa, e quali hanno ricevuto risposte diverse.

    Estratto dal `main` dello script insieme a tutto cio' che gli serve: le tre
    scelte di disegno che cambiano il numero --- quali tipi contano, cosa e' la
    domanda, come si confrontano due risposte --- stanno nelle funzioni sopra e
    non qui, cosi' che questa resti la sola cosa che il chiamante debba leggere.
    """
    multi_step = 0
    repeated: dict[tuple[str, str, str], list[Answer]] = {}
    for key, answers in group(rows).items():
        items = {a.item_id for a in answers}
        if len(items) < 2:
            continue
        if len(answers) != len(items):
            # Piu' risposte dallo STESSO item sono passi diversi di una
            # derivazione: una soluzione puo' asserire una matrice al passo 3 e
            # un'altra al passo 7 senza contraddirsi.
            multi_step += 1
            continue
        repeated[key] = answers

    discordant: list[tuple[tuple[str, str, str], list[Answer]]] = []
    undecided = 0
    for key, answers in sorted(repeated.items()):
        payloads = sorted({a.payload for a in answers})
        verdicts = {_same(payloads[0], other, ClaimKind(key[1]), budgets) for other in payloads[1:]}
        if False in verdicts:
            discordant.append((key, answers))
        elif None in verdicts:
            undecided += 1
    return Consistency(
        repeated=len(repeated),
        discordant=discordant,
        undecided=undecided,
        multi_step=multi_step,
    )
