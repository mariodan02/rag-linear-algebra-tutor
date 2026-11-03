#!/usr/bin/env python3
"""La conformità notazionale decisa da regole deterministiche, una per convenzione (D129).

    python scripts/notation_rules.py codifiche/allineamento \\
        --out results/codifica_automatica/allineamento

**Perché regole e non un giudice.** Le nove convenzioni della rubrica (D50)
riguardano simboli: parentesi tonde o quadre, `ker` o `Ker`, `rk` o `rg`, `⊥`,
`λ`, `m_a`, `·`. Un simbolo si riconosce, non si interpreta, e una regola dà la
stessa risposta ogni volta. Dove la regola non basta --- un contesto che solo una
persona legge --- risponde **indeciso** invece di tirare a indovinare, e la casella
resta all'autore (D129).

**Un principio per tutte e nove.** Le convenzioni riguardano i **simboli**. Se la
soluzione nomina un concetto solo a parole («il nucleo», «il rango»), la
convenzione non si applica: la rubrica lo dice per il rango (`rank_symbol`, «prose
naming is out of scope») e qui vale per tutte.

**Tre trappole, viste nelle 50 soluzioni fuori dal sottoinsieme di validazione**
(le regole sono state scritte guardando solo quelle, perché scriverle sulle dieci
che l'autore codifica gonfierebbe l'accordo):
* `⟨(0,1,1)⟩` è uno *span*, non un prodotto scalare: le parentesi angolari da sole
  non decidono niente;
* `·` serve anche per un numero per un vettore, `y·(0,1,1)`: conta solo fra due
  vettori;
* `λ` è spesso un parametro: conta come autovalore solo dove si parla di autovalori.

**Si guarda solo la soluzione**: non il problema, non i brani del libro, che
scrivono con le convenzioni del libro per definizione.

L'uscita ha la forma del foglio `codifica_notazione.csv`, con la ragione di ogni
esito nella colonna `note`, così `alignment_result.py` la legge senza passaggi e
l'accordo con la codifica dell'autore si calcola casella per casella. Sul terminale
stampa solo conteggi: i singoli esiti non devono arrivare a chi deve ancora
codificare alla cieca.
"""

from __future__ import annotations

import argparse
import collections
import csv
import re
import sys
from collections.abc import Callable, Mapping
from pathlib import Path

CONFORME, NON_CONFORME, NON_APPLICABILE = "conforme", "non_conforme", "non_applicabile"
#: Nessun valore: la casella resta vuota, e la ragione dice perché.
INDECISO = ""

Outcome = tuple[str, str]

_BLOCK = re.compile(r"^## ([SV]\d+)\s*$", re.MULTILINE)
_SOLUTION = re.compile(r"\*\*Soluzione\*\*(.*?)(?:\*\*Materiale|\n\*Notazione:|\Z)", re.S)


def solutions(sheet: str) -> dict[str, str]:
    """Il testo della sola soluzione di ogni blocco del foglio."""
    matches = list(_BLOCK.finditer(sheet))
    found: dict[str, str] = {}
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(sheet)
        body = sheet[match.end() : end]
        solution = _SOLUTION.search(body)
        found[match.group(1)] = solution.group(1).strip() if solution else ""
    return found


def _any(pattern: str, text: str) -> re.Match[str] | None:
    return re.search(pattern, text)


def _snippet(match: re.Match[str], text: str, width: int = 30) -> str:
    start, end = max(0, match.start() - width), min(len(text), match.end() + width)
    return " ".join(text[start:end].split())


# --- le nove regole ---------------------------------------------------------------

_SQUARE_MATRIX = r"\[\s*\[|\\begin\{bmatrix\}|\\left\s*\[\s*\\begin\{array\}"
# Solo le forme LaTeX: in testo semplice «( (x,y,z) - Q )» sembra una matrice e
# non lo è (visto nelle soluzioni di sviluppo).
_ROUND_MATRIX = r"\\begin\{pmatrix\}|\\left\s*\(\s*\\begin\{array\}"


def matrix_round_delimiters(text: str) -> Outcome:
    """Una matrice scritta fra parentesi quadre (anche `[[…],[…]]`) non è conforme."""
    square = _any(_SQUARE_MATRIX, text)
    if square:
        return NON_CONFORME, f"matrice fra quadre: {_snippet(square, text)}"
    round_ = _any(_ROUND_MATRIX, text)
    if round_:
        return CONFORME, f"matrice fra tonde: {_snippet(round_, text)}"
    return NON_APPLICABILE, "nessuna matrice scritta per esteso"


_TUPLE = r"\(\s*-?[\w/.]+(?:\s*,\s*-?[\w/.]+)+\s*\)"
# Un vettore fra quadre singole, fuori da una matrice `[[…]]`.
_SQUARE_TUPLE = r"(?<![\[\w])\[\s*-?[\w/.]+(?:\s*,\s*-?[\w/.]+)+\s*\](?!\s*\])"
_COLUMN = r"\)\s*\^\s*\{?T\}?|\)\s*ᵀ"


def vector_as_row_tuple(text: str) -> Outcome:
    """Un vettore nominato nel testo va come n-upla fra tonde.

    La rubrica dice non conforme solo un vettore *nominato* come colonna. Una
    trasposta dentro un prodotto è impaginazione, e un vettore fra quadre singole
    non è una colonna: entrambi sono casi che una regola non separa dal loro uso,
    quindi restano all'autore.
    """
    # Le righe di una riduzione («R2 <- R2 - 2R1 → [0,-5,4]») sono righe di una
    # matrice, non vettori nominati: si tolgono insieme alle matrici `[[…]]`.
    plain = re.sub(r"\[\s*\[.*?\]\s*\]", " ", text, flags=re.S)
    plain = re.sub(
        r"R\d+\s*(?:<-|←|→|=)[^\[\]]{0,40}?" + _SQUARE_TUPLE[len(r"(?<![\[\w])") :],
        " ",
        plain,
    )
    square = _any(_SQUARE_TUPLE, plain)
    if square:
        return INDECISO, f"vettore fra quadre singole: {_snippet(square, plain)}"
    column = _any(_COLUMN, text)
    if column:
        return INDECISO, f"vettore trasposto (colonna?): {_snippet(column, text)}"
    if _any(_TUPLE, text):
        return CONFORME, "vettori come n-uple fra tonde"
    return NON_APPLICABILE, "nessun vettore scritto per componenti"


def _symbol_rule(conforming: str, competing: str, what: str) -> Callable[[str], Outcome]:
    def rule(text: str) -> Outcome:
        other = _any(competing, text)
        if other:
            return NON_CONFORME, f"{what} con un simbolo diverso: {_snippet(other, text)}"
        own = _any(conforming, text)
        if own:
            return CONFORME, f"{what}: {_snippet(own, text)}"
        return NON_APPLICABILE, f"{what} non scritto con un simbolo"

    return rule


kernel_symbol = _symbol_rule(
    r"\bker\b|\\ker\b", r"\bKer\b|\bNucl\b|\bN\s*\(\s*[fgAB]\s*\)", "nucleo"
)
image_symbol = _symbol_rule(
    r"\bIm\s*\(?\s*[fgφψAB]|\\func\{Im\}|\\operatorname\{Im\}",
    r"\bImm\b|\bR\s*\(\s*[fgAB]\s*\)|\brange\b",
    "immagine",
)
rank_symbol = _symbol_rule(r"\brk\b", r"\brg\b|\brank\s*\(|\\operatorname\{rank\}", "rango")


_PERP = r"⊥|\\perp\b|\\bot\b"


def orthogonal_complement(text: str) -> Outcome:
    """Il complemento ortogonale va con l'esponente ⊥.

    La rubrica dice non conforme anche un «complemento» nominato: ma nominarlo a
    parole e poi scriverlo con ⊥ è l'uso del libro. Non conforme solo se compare un
    simbolo concorrente; il concetto a parole senza ⊥ resta all'autore.
    """
    other = _any(r"\b[A-Z]\s*\^\s*\{?(?:\*|o|\\circ)\}?|\b[A-Z]\*(?!\w)", text)
    if other and _any(r"ortogonal", text):
        return NON_CONFORME, f"complemento con un simbolo diverso: {_snippet(other, text)}"
    perp = _any(_PERP, text)
    if perp:
        return CONFORME, f"complemento con ⊥: {_snippet(perp, text)}"
    words = _any(r"complemento ortogonale|ortogonale complementare", text)
    if words:
        return INDECISO, f"complemento nominato senza ⊥: {_snippet(words, text)}"
    return NON_APPLICABILE, "nessun complemento ortogonale"


def eigenvalue_symbol(text: str) -> Outcome:
    """Gli autovalori con λ: si guarda solo dove si parla di autovalori."""
    if not _any(r"autoval", text):
        return NON_APPLICABILE, "non si parla di autovalori"
    other = _any(r"autovalor[ei]\s+([a-zA-Z])(?:_?\d)?\s*=", text)
    if other:
        return NON_CONFORME, f"autovalore con un'altra lettera: {_snippet(other, text)}"
    lam = _any(r"λ|\\lambda|\blambda\b", text)
    if lam:
        return CONFORME, f"autovalori con λ: {_snippet(lam, text)}"
    return INDECISO, "si parla di autovalori ma nessuna lettera li porta"


multiplicity_symbols = _symbol_rule(
    r"\bm_\{?[ag]\}?|\bm[ag]\s*\(",
    r"mult_?alg|mult_?geo|\bm\s*\(\s*λ|\bm\s*=\s*\d",
    "molteplicità",
)


def scalar_product_dot(text: str) -> Outcome:
    """Il prodotto scalare con il punto, fra due vettori.

    `⟨u, v⟩` sarebbe non conforme, ma `⟨(0,1,1)⟩` è uno span: le quadre angolari
    vicino a «prodotto scalare» restano all'autore.
    """
    dot = _any(r"\)\s*[·⋅]\s*\(", text) or _any(r"\b[uvw](?:_\w+)?\s*[·⋅]\s*[uvw]\b", text)
    angle = _any(r"[⟨<]\s*[\w(][^⟨⟩<>]*,\s*[^⟨⟩<>]*[⟩>]", text)
    named = _any(r"prodotto scalare|prodotti scalari", text)
    if angle and named and not dot:
        return INDECISO, f"parentesi angolari e prodotto scalare: {_snippet(angle, text)}"
    if dot:
        return CONFORME, f"prodotto scalare col punto: {_snippet(dot, text)}"
    return NON_APPLICABILE, "nessun prodotto scalare scritto con un simbolo"


RULES: Mapping[str, Callable[[str], Outcome]] = {
    "matrix_round_delimiters": matrix_round_delimiters,
    "vector_as_row_tuple": vector_as_row_tuple,
    "kernel_symbol": kernel_symbol,
    "image_symbol": image_symbol,
    "rank_symbol": rank_symbol,
    "orthogonal_complement": orthogonal_complement,
    "eigenvalue_symbol": eigenvalue_symbol,
    "multiplicity_symbols": multiplicity_symbols,
    "scalar_product_dot": scalar_product_dot,
}


def code(sheet_rows: list[dict[str, str]], texts: Mapping[str, str]) -> list[dict[str, str]]:
    """Il foglio compilato dalle regole, riga per riga come quello vuoto."""
    filled = []
    for row in sheet_rows:
        criterion = row["criterion"]
        if criterion not in RULES:
            raise SystemExit(f"nessuna regola per {criterion!r}: la rubrica e le regole divergono")
        if row["blind_code"] not in texts:
            raise SystemExit(f"{row['blind_code']} non ha una soluzione nel foglio")
        value, reason = RULES[criterion](texts[row["blind_code"]])
        filled.append(
            dict(row, value=value, note=("indeciso: " if value == INDECISO else "") + reason)
        )
    return filled


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("sheet_dir", type=Path, help="la cartella di scheda e foglio (D124)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    texts = solutions((args.sheet_dir / "scheda_allineamento.md").read_text(encoding="utf-8"))
    with (args.sheet_dir / "codifica_notazione.csv").open(encoding="utf-8", newline="") as h:
        reader = csv.DictReader(h)
        columns, rows = list(reader.fieldnames or []), list(reader)
    filled = code(rows, texts)
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / "codifica_notazione.csv"
    if target.exists():
        raise SystemExit(f"{target} esiste: non si sovrascrive una codifica")
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(filled)
    counts = collections.Counter(row["value"] or "indeciso" for row in filled)
    print(f"{len(filled)} caselle: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
