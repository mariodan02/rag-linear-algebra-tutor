#!/usr/bin/env python3
"""La copia per la docente dei 44 blocchi di D103: bianca, leggibile, stampabile.

    python scripts/rq3_review_sheet.py codifiche/correttezza --out codifiche/per-la-professoressa

**Perché.** I 44 blocchi decidono se un'asserzione che il CAS ha giudicato è
vera, falsa, o non è ciò che il passo diceva. Li ha codificati l'autore, che è
anche chi ha costruito il verificatore: il capitolo 6 lo dichiara, e D24 chiede
per questa codifica una persona indipendente. La docente del corso è
indipendente **e** più competente sulla materia: la sua codifica diventa il
riferimento, quella dell'autore il secondo codificatore, e l'accordo fra le due
--- che oggi la tesi non può riportare --- diventa una cifra.

**Cieca, due volte.** La copia non porta le caselle né le note dell'autore, e
come l'originale non porta i verdetti del CAS né dice quali blocchi sono
controlli. Uno script che copiasse il foglio compilato invece di sbiancarlo
consegnerebbe le risposte da confermare: il rifiuto in `blank` lo impedisce.

**Leggibile da chi non ha visto il prompt.** L'asserzione è scritta nel formato
interno del sistema (`tipo`, `coefficients`, `second_object`...). La legenda dei
tipi presenti viene dal prompt di formalizzazione e dal codice del verificatore
--- che cosa ogni campo significa per il CAS, perché è quello che rende
l'asserzione vera o falsa --- e sta qui, versionata, perché è parte di ciò che la
codificatrice ha visto.

Esce `revisione_asserzioni.html` e, se c'è Chrome, lo stesso in PDF: le formule
disegnate con KaTeX dalla cartella `codifiche/katex/`, mai dalla rete.
"""

from __future__ import annotations

import argparse
import csv
import html
import importlib.util
import random
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

#: La quarta casella si chiamava «non so decidere», e su un foglio che va alla
#: docente del corso suonava come «non so farlo»: `rq4_audit_sheet.py` aveva già
#: rinominato la stessa categoria per la stessa ragione. La categoria non cambia
#: --- tutto ciò che non è nessuna delle altre tre --- e chi legge le risposte la
#: tiene fuori da ogni tasso, come ogni indecisione (D2). `rq3_claim_result.py`
#: riconosce entrambe le diciture, perché i due fogli della coppia portano
#: etichette diverse e l'accordo si calcola fra le categorie, non fra le parole.
BOXES = (
    ("a", "l'asserzione è vera"),
    ("b", "l'asserzione è falsa"),
    ("c", "il passo non afferma questo"),
    ("d", "altro"),
)

#: Che cosa afferma ciascun tipo, come lo legge il verificatore. Dal prompt
#: `prompts/generation/formalise.yaml` e dai `check_*` di `verification/`. Solo
#: i tipi che compaiono nei 44 blocchi: una legenda più lunga del necessario è
#: una legenda che non si legge.
LEGEND = {
    "line_equation": "`object` e `second_object` sono la stessa retta. In `object` va la "
    "retta di partenza — come la dà il problema, o come l'ha scritta un passo "
    "precedente —, in `second_object` quella che il passo scrive.",
    "plane_equation": "`object` e `second_object` sono lo stesso piano (come sopra). "
    "Anche qui le direzioni sono vettori di giacitura: un piano ne ha due.",
    "linear_map_matrix": "In `matrix` va l'applicazione nelle basi canoniche; l'asserzione è che "
    "la sua matrice rispetto alla base `vectors` del dominio e alla base `second_vectors` "
    "del codominio sia `second_matrix`.",
    "conic_canonical_form": "La conica di coefficienti `coefficients` ha forma canonica "
    "`second_coefficients`: stessa conica a meno di un movimento rigido e di un fattore, "
    "e scritta in una delle forme canoniche del corso.",
    "conic_classification": "La conica di coefficienti `coefficients` è del tipo `label` "
    "(ellipse, imaginary_ellipse, parabola, hyperbola, degenerate).",
    "subspace_equality": "I sottospazi `subspace` e `second_subspace` coincidono.",
    "equality": "Lo scalare `scalar` è uguale a `second_scalar` (con `truth: false`: NON lo è).",
    "equation_equivalence": "Le equazioni in `equations` hanno le stesse soluzioni. Ogni "
    "equazione è la coppia [membro sinistro, membro destro] com'è scritta nel passo.",
    "solution_set": "Il sistema `matrix` · x = `vector` ha le soluzioni descritte in "
    "`solution`: `is_consistent` dice se è compatibile, `particular` è una soluzione "
    "particolare, `homogeneous` i generatori delle soluzioni dell'omogeneo.",
    "eigenvectors": "I vettori `vectors` sono autovettori di `matrix` per l'autovalore `scalar`.",
    "eigenvalues": "`matrix` ha gli autovalori `eigenvalues`, con le molteplicità indicate.",
    "diagonalisability": "`matrix` è diagonalizzabile (con `truth: false`: non lo è).",
    "characteristic_polynomial": "Il polinomio caratteristico di `matrix` è `scalar`.",
    "rank": "Il rango di `matrix` è `integer`.",
    "dimension": "Il sottospazio `subspace` ha dimensione `integer`.",
    "matrix_equality": "Le matrici `matrix` e `second_matrix` sono uguali.",
    "angle_value": "I due vettori in `vectors` formano l'angolo `scalar`, rispetto al "
    "prodotto scalare di matrice `form`.",
}

CONVENTIONS = [
    "Ogni lista interna è un vettore o una riga di matrice: [[1,2],[3,4]] è la matrice "
    "con righe (1,2) e (3,4).",
    "Una retta o un piano si scrive in uno di due modi. <b>Parametrico</b>: `point` e "
    "`directions`, dove le direzioni sono vettori di <b>giacitura</b>, mai la normale; "
    "un oggetto senza direzioni è un punto. <b>Cartesiano</b>: `matrix` e `rhs`, "
    "l'insieme delle soluzioni di matrix · x = rhs, una riga per equazione.",
    "Un sottospazio: `span` (generato dai `vectors`), `kernel` o `image` di una `matrix`.",
    "Una conica ha sei coefficienti (a, b, c, d, e, f) dell'equazione "
    "a x² + b xy + c y² + d x + e y + f = 0: b è il coefficiente di xy, non l'entrata "
    "della matrice.",
    "I numeri sono scritti in sintassi di calcolo: `sqrt(2)`, `1/2`, `2*a + 1`, `pi/4`.",
]


#: Il libro degli esercizi, e come citarlo a chi lo ha scritto.
EXERCISE_BOOK = "LibroEse2011_ISBNCorretto_VF.tex"
_CHAPTER = re.compile(r"\\chapter\*?\s*\{")

#: Dalla chiave si leggono SOLO queste colonne. La chiave porta anche l'esito del
#: CAS e il motivo per cui un blocco è stato scelto: entrambi direbbero a chi
#: codifica che cosa aspettarsi, e il foglio smetterebbe di essere cieco.
KEY_COLUMNS = ("blind_code", "item_id", "selection_reason", "step_index", "run_dir")

#: Parole che nel foglio non devono comparire mai: sono la chiave, non il lavoro.
FORBIDDEN = ("refuted", "verified", "abstained", "controllo", "discordanza", "segnalata")


def _module(name: str) -> Any:
    path = REPO / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def book_positions(data_dir: Path) -> dict[str, str]:
    """`gal-p073 -> «capitolo», N° problema svolto del capitolo`.

    L'identificativo di un item porta la posizione dell'ambiente `problem` nel
    libro, che a chi legge non dice niente. Capitolo e posizione nel capitolo si
    ricavano dal sorgente, come ogni altra cosa qui, e sono ciò con cui la docente
    ritrova l'esercizio nel proprio libro. Si contano **solo i problemi svolti**:
    gli `exercise` supplementari sono esclusi dall'insieme di valutazione, quindi
    la numerazione non è quella stampata e il foglio lo dice.
    """
    builder = _module("build_gal_evalset")
    from linalg_rag.types import StructuralRole

    text, units = builder.read_units(data_dir / "raw" / EXERCISE_BOOK)
    chapters: list[tuple[int, str]] = []
    for match in _CHAPTER.finditer(text):
        depth = 0
        for index in range(match.end() - 1, len(text)):
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
                if depth == 0:
                    chapters.append((match.start(), text[match.end() : index].strip()))
                    break

    def chapter_of(offset: int) -> str:
        earlier = [title for start, title in chapters if start < offset]
        return earlier[-1] if earlier else "?"

    positions: dict[str, str] = {}
    counted: dict[str, int] = {}
    problems = [unit for unit in units if unit.role is StructuralRole.PROBLEM_STATEMENT]
    for ordinal, unit in enumerate(problems, 1):
        chapter = chapter_of(unit.char_start)
        counted[chapter] = counted.get(chapter, 0) + 1
        positions[f"gal-p{ordinal:03d}"] = (
            f"Libro degli esercizi, capitolo «{chapter}», "
            f"{counted[chapter]}º problema svolto del capitolo"
        )
    return positions


def provenance(item_id: str, positions: Mapping[str, str]) -> str:
    """La riga che dice da dove viene l'esercizio, quesito compreso."""
    problem, _, letter = item_id.rpartition("-")
    where = positions.get(problem)
    if where is None:
        return ""
    return f"{where}, quesito {letter})"


def read_key(path: Path) -> list[dict[str, str]]:
    """La chiave, ridotta alle tre colonne che servono (mai l'esito del CAS)."""
    with path.open(encoding="utf-8", newline="") as handle:
        return [{key: row[key] for key in KEY_COLUMNS} for row in csv.DictReader(handle)]


def choose(key: Sequence[Mapping[str, str]], limit: int | None, seed: int) -> list[str]:
    """I blocchi da chiedere: tutti, o un sorteggio che tiene le proporzioni.

    Quarantaquattro blocchi sono troppi per chi insegna: si sorteggia. Il
    sorteggio è **stratificato per il motivo della scelta**, così la miscela fra
    casi sospetti e controlli resta quella dei 44 e il sottoinsieme non diventa un
    foglio di soli casi difficili; l'ordine finale è mescolato, perché blocchi
    raggruppati per motivo direbbero qual è il motivo.

    Il seme sta nel comando e nella riga stampata: un sottoinsieme scelto dopo aver
    visto le risposte non è un sottoinsieme, è una selezione.
    """
    if limit is None or limit >= len(key):
        return [row["blind_code"] for row in key]
    if limit < 1:
        raise SystemExit("--limit vuole almeno un blocco")
    by_reason: dict[str, list[str]] = defaultdict(list)
    for row in key:
        by_reason[row["selection_reason"]].append(row["blind_code"])
    rng = random.Random(seed)
    chosen: list[str] = []
    for reason in sorted(by_reason):
        pool = sorted(by_reason[reason])
        rng.shuffle(pool)
        # Almeno uno per motivo, poi la quota proporzionale: un motivo con un solo
        # blocco sparirebbe da ogni arrotondamento.
        share = max(1, round(limit * len(by_reason[reason]) / len(key)))
        chosen += pool[:share]
    rng.shuffle(chosen)
    return chosen[:limit]


def draw(
    key: Sequence[Mapping[str, str]], limit: int | None, seed: int, exclude: Sequence[str]
) -> tuple[list[str], set[str]]:
    """Il sorteggio, e poi l'esclusione --- in quest'ordine, mai nell'altro.

    Un blocco tolto dalla chiave prima del sorteggio cambierebbe le quote per
    motivo, e con esse *quali altri* blocchi escono: il foglio non sarebbe più
    quello che il seme dichiara. Tolto dopo, gli altri restano identici e il conto
    resta rifacibile da chiunque abbia il seme e questa riga.

    Si esclude per una ragione che vale a prescindere dalla risposta --- una forma
    che il verificatore oggi rifiuta alla costruzione --- mai perché la risposta
    attesa non convince: quella sarebbe una selezione.
    """
    chosen = choose(key, limit, seed)
    excluded = {code for code in exclude if code in chosen}
    if unknown := set(exclude) - excluded:
        raise SystemExit(f"--exclude nomina blocchi non estratti dal sorteggio: {sorted(unknown)}")
    return [code for code in chosen if code not in excluded], excluded


#: Del file dei passi si leggono SOLO queste colonne. Lo stesso file porta il
#: giudizio del validatore su ogni passo (`judge_is_sound`, `judge_rationale`): a
#: una colonna di distanza, e mostrarlo direbbe a chi codifica che cosa pensare.
STEP_COLUMNS = ("item_id", "step_index", "statement")


def read_steps(path: Path) -> dict[str, dict[int, str]]:
    """`item_id -> {indice del passo -> testo}`, dal file dei passi della run."""
    csv.field_size_limit(10**7)
    steps: dict[str, dict[int, str]] = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            kept = {column: row[column] for column in STEP_COLUMNS}
            steps[kept["item_id"]][int(kept["step_index"])] = kept["statement"]
    return dict(steps)


def _same(first: str, second: str) -> bool:
    return " ".join(first.split()) == " ".join(second.split())


def previous_steps(
    steps: Mapping[str, Mapping[int, str]], item_id: str, index: int, step_text: str
) -> list[str]:
    """I passi della soluzione che vengono prima di quello in esame, in ordine.

    Servono perché l'asserzione spesso usa matrici e vettori scritti lì: la prima
    revisione mostrava il passo da solo, e in quattro blocchi su quattordici chi
    leggeva non poteva sapere da dove venissero i dati (D125).

    Prima di mostrarli si controlla che il passo in esame sia davvero il passo
    `index` di quella soluzione: se il testo non coincide, il contesto sarebbe di
    un'altra soluzione, e il foglio si rifiuta invece di mostrarlo.
    """
    solution = steps.get(item_id)
    if solution is None or index not in solution:
        raise SystemExit(f"{item_id}: il file dei passi non ha il passo {index}")
    if not _same(solution[index], step_text):
        raise SystemExit(
            f"{item_id}: il passo {index} del file dei passi non coincide con quello del foglio"
        )
    return [solution[i] for i in sorted(solution) if i < index]


_BLOCK = re.compile(r"^## (C\d+)\s*$", re.MULTILINE)


def blocks(sheet: str) -> list[tuple[str, str]]:
    """`(codice, testo)` per ogni blocco del foglio, nell'ordine del foglio."""
    found = list(_BLOCK.finditer(sheet))
    return [
        (match.group(1), sheet[match.end() : found[i + 1].start() if i + 1 < len(found) else None])
        for i, match in enumerate(found)
    ]


def blank(text: str) -> str:
    """Il blocco senza nessuna risposta: caselle vuote, note tolte.

    Rifiuta se dopo la pulizia resta una casella segnata: una copia che portasse le
    risposte dell'autore chiederebbe alla docente di confermarle, non di codificare.
    """
    text = re.sub(r"- \[[xX]\]", "- [ ]", text)
    text = re.sub(r"^note:.*$", "", text, flags=re.MULTILINE)
    if re.search(r"- \[[xX]\]", text) or re.search(r"^note:\s*\S", text, flags=re.MULTILINE):
        raise SystemExit("la copia porta ancora una risposta: non si scrive")
    return text


def section(text: str, title: str) -> str:
    """Il contenuto sotto `**titolo**`, fino al prossimo titolo o alle caselle."""
    match = re.search(
        rf"\*\*{re.escape(title)}\*\*\s*\n(.*?)(?=\n\*\*|\n- \[|\Z)", text, flags=re.DOTALL
    )
    return match.group(1).strip() if match else ""


def claim_of(text: str) -> tuple[str, str]:
    """Il tipo e il corpo dell'asserzione, dal blocco di codice."""
    match = re.search(r"```\s*\n(.*?)```", text, flags=re.DOTALL)
    body = match.group(1).strip() if match else ""
    kind = re.search(r"^tipo:\s*(\S+)", body, flags=re.MULTILINE)
    return (kind.group(1) if kind else "", body)


def displayable(tex: str) -> str:
    """`eqnarray*` riscritto in un ambiente che KaTeX conosce.

    I due libri usano ancora `eqnarray`, di LaTeX 2.09, e KaTeX non lo disegna: lo
    mostrerebbe in rosso, come un errore, a chi sta giudicando se un passo è
    vero. `aligned` dentro `equation*` allinea le stesse colonne.
    """
    # `\\label` dentro una formula KaTeX non lo sa leggere, e un `\\qquad` da solo
    # su una riga è fuori dalla matematica: entrambi comparirebbero in sorgente.
    tex = re.sub(r"\\label\{[^{}]*\}", "", tex)
    tex = re.sub(r"^[ \t]*\\qquad[ \t]*$", "", tex, flags=re.MULTILINE)
    tex = re.sub(r"\\begin\{eqnarray\*?\}", r"\\begin{equation*}\\begin{aligned}", tex)
    return re.sub(r"\\end\{eqnarray\*?\}", r"\\end{aligned}\\end{equation*}", tex)


def _code(text: str) -> str:
    """`campo` → <code>campo</code>, su testo già sicuro."""
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", text)


_MATRIX = re.compile(r"\[\s*\[([^\[\]]*(?:\]\s*,\s*\[[^\[\]]*)*)\]\s*\]")
_POWER = re.compile(r"\^(?:\{(-?\d+)\}|\((-?\d+)\)|(-?\d+))")
_SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def _matrix(match: re.Match[str]) -> str:
    """`[[1,2],[3,4]]` as a matrix the page's renderer draws, entries unchanged."""
    rows = [row.split(",") for row in re.split(r"\]\s*,\s*\[", match.group(1))]
    body = " \\\\ ".join(
        " & ".join(entry.strip().replace("*", "\\cdot ") for entry in row) for row in rows
    )
    return f"$\\begin{{pmatrix}}{body}\\end{{pmatrix}}$"


def step_html(text: str) -> str:
    """A step as the generator wrote it, laid out to be read: the same words.

    Only the layout changes. A matrix written as nested lists is drawn as a
    matrix; `*` becomes `·` and `^2` a superscript; each `;` and each `=>` or `→`
    starts a new line, so that a chain of computations reads one link per line.
    Nothing is added or removed, so what the reviewer judges is the step.
    """
    out = html.escape(text)
    out = _MATRIX.sub(_matrix, out)
    out = _POWER.sub(
        lambda m: (m.group(1) or m.group(2) or m.group(3)).translate(_SUPERSCRIPT), out
    )
    out = out.replace("*", "·")
    out = re.sub(r"\s*(?:=&gt;|⇒)\s*", "<br>&emsp;⇒ ", out)
    out = re.sub(r"\s+→\s+", "<br>&emsp;→ ", out)
    out = re.sub(r";\s+", ";<br>", out)
    return out


def _context(previous: Sequence[str]) -> str:
    """I passi precedenti, numerati come nella soluzione."""
    if not previous:
        return '<p class="first">È il primo passo della soluzione.</p>'
    items = "".join(f"<li>{step_html(text)}</li>" for text in previous)
    return f'<ol class="before">{items}</ol>'


def render(entries: list[tuple[str, str, str, str, str, str, list[str]]], katex: str) -> str:
    """La pagina: istruzioni, legenda, i blocchi, e il foglio risposte in fondo."""
    kinds = sorted({entry[3] for entry in entries})
    unknown = [kind for kind in kinds if kind not in LEGEND]
    if unknown:
        raise SystemExit(f"tipi senza legenda: {unknown}. Aggiungili a LEGEND, dal prompt")
    legend = "".join(
        f"<tr><td><code>{kind}</code></td><td>{_code(html.escape(LEGEND[kind]))}</td></tr>"
        for kind in kinds
    )
    conventions = "".join(f"<li>{_code(item)}</li>" for item in CONVENTIONS)
    body = []
    for code, problem, step, kind, claim, where, previous in entries:
        body.append(
            f"<article><h2>{code}</h2>"
            f'<p class="from">{html.escape(where)}</p>'
            f'<h3>Problema</h3><div class="tex">{html.escape(problem)}</div>'
            f"<h3>La soluzione del sistema, fino al passo in esame</h3>"
            f"{_context(previous)}"
            f"<h3>Il passo in esame (passo {len(previous) + 1})</h3>"
            f'<p class="step">{step_html(step)}</p>'
            f'<div class="answer"><h3>L\'asserzione ricavata da questo passo</h3>'
            f'<p class="kind">{_code(html.escape(LEGEND.get(kind, "")))}</p>'
            f"<pre>{html.escape(claim)}</pre>{QUESTIONS}"
            f'<p class="note">Note:</p></div></article>'
        )
    rows = "".join(
        f"<tr><td>{code}</td>" + "".join("<td>☐</td>" for _ in BOXES) + "<td></td></tr>"
        for code, *_ in entries
    )
    header = "".join(f"<th>{letter}) {label}</th>" for letter, label in BOXES)
    return TEMPLATE.format(
        katex=katex,
        count=len(entries),
        legend=legend,
        conventions=conventions,
        blocks="".join(body),
        rows=rows,
        header=header,
        examples=EXAMPLES,
    )


#: The answer area of every block: the two questions in their order, each final box
#: carrying the letter of `BOXES` it stands for. The first review ticked two boxes
#: at once and answered «true» for a false step copied faithfully (D125); four
#: boxes side by side invited both. Two questions, the second reached only through
#: the first, cannot yield two answers, and the letters keep the transcription and
#: `rq3_claim_result.py` unchanged.
QUESTIONS = (
    '<div class="q"><p><b>Domanda 1.</b> L\'asserzione dice ciò che dice il passo?</p>'
    '<p class="opt">☐ sì → passi alla domanda 2 &nbsp;&nbsp; '
    "☐ no, dice un'altra cosa o di più → <b>c)</b></p></div>"
    '<div class="q"><p><b>Domanda 2</b> (solo se ha risposto sì). '
    "L'asserzione è vera, come affermazione matematica?</p>"
    '<p class="opt">☐ sì → <b>a)</b> &nbsp;&nbsp; ☐ no → <b>b)</b></p></div>'
    '<p class="opt other">☐ <b>d)</b> altro: nessuna delle due domande ha una risposta '
    "(scriva il motivo nelle note)</p>"
)

#: The worked examples of the introduction, on one invented matrix so that no
#: example is one of the blocks. One per answer, and the two the first review
#: found hardest --- a faithful copy of a wrong step, a true assertion that is not
#: the step's --- spelled out.
EXAMPLES = """
<p>Tutti gli esempi usano la matrice
A = [[1, 2], [2, 4]], che ha rango 1 (la seconda riga è il doppio della prima).</p>
<table class="ex">
<tr><th>il passo dice</th><th>l'asserzione</th><th>domanda 1</th>
<th>domanda 2</th><th>risposta</th></tr>
<tr><td>«Il rango di A è 1.»</td><td><code>rank</code>: rango di [[1,2],[2,4]] = 1</td>
<td>sì</td><td>sì, è vera</td><td><b>a)</b></td></tr>
<tr><td>«Il rango di A è 2.» (il passo sbaglia)</td><td><code>rank</code>: rango di
[[1,2],[2,4]] = 2</td><td>sì: riporta fedelmente il passo</td><td>no, è falsa</td>
<td><b>b)</b></td></tr>
<tr><td>«Il rango di A è 2.»</td><td><code>rank</code>: rango di [[1,2],[2,4]] = 1</td>
<td>no: il passo dice 2, l'asserzione 1</td><td>non si risponde</td><td><b>c)</b></td></tr>
<tr><td>«Riduciamo A a scala.»</td><td><code>matrix_equality</code>: [[1,2],[2,4]] =
[[1,2],[0,0]]</td><td>no: il passo non afferma che le due matrici siano uguali</td>
<td>non si risponde</td><td><b>c)</b></td></tr>
</table>
<p>Il secondo e il terzo esempio sono i due casi da tenere a mente:</p>
<ul>
<li>se il passo sbaglia e l'asserzione lo riporta fedelmente, la risposta è
<b>b)</b>, non a): si giudica l'asserzione, e l'asserzione è falsa;</li>
<li>se l'asserzione non dice ciò che dice il passo, la risposta è <b>c)</b> anche
quando l'asserzione, presa da sola, sarebbe vera.</li>
</ul>
"""


TEMPLATE = """<!doctype html>
<html lang="it"><head><meta charset="utf-8">
<title>Revisione delle asserzioni</title>
{katex}
<style>
  body {{ font: 10pt/1.4 Georgia, "Times New Roman", serif; color: #1b2230;
         max-width: 780px; margin: 24px auto; padding: 0 16px; background: #fff; }}
  h1 {{ font-size: 20pt; margin: 0 0 6px; }}
  h2 {{ font: 600 13pt system-ui, sans-serif; color: #2c6477; border-bottom: 1px solid #ccc;
        padding-bottom: 3px; margin: 0 0 8px; }}
  h3 {{ font: 600 9pt system-ui, sans-serif; text-transform: uppercase; letter-spacing: .05em;
        color: #5b6475; margin: 12px 0 3px; }}
  article {{ page-break-before: always; margin: 0; }}
  .answer {{ break-inside: avoid; page-break-inside: avoid; }}
  .legend {{ page-break-before: always; }}
  .tex {{ white-space: pre-wrap; }}
  .before {{ margin: 0; padding-left: 22px; color: #1b2230; font-size: 10pt;
             line-height: 1.55; }}
  .before li {{ margin: 0 0 6px; }}
  .first {{ margin: 0; color: #5b6475; font-style: italic; }}
  .step {{ margin: 0; padding: 6px 10px; background: #fff7e0; border-left: 3px solid #d9a441; }}
  .rule {{ border: 1px solid #c9d3de; background: #f5f8fb; padding: 10px 14px; margin: 10px 0; }}
  .rule ol {{ margin: 4px 0; }}
  .kind {{ font-style: italic; color: #5b6475; margin: 0 0 4px; }}
  .from {{ font: 8.5pt system-ui, sans-serif; color: #5b6475; margin: 0 0 8px; }}
  pre {{ background: #f3f4f6; padding: 8px 10px; font-size: 8.5pt; white-space: pre-wrap;
         word-break: break-word; margin: 0; }}
  .q {{ border: 1px solid #d5dbe3; border-radius: 4px; padding: 4px 10px; margin: 8px 0 0; }}
  .q p {{ margin: 3px 0; }}
  .opt {{ font: 9.5pt system-ui, sans-serif; }}
  .other {{ margin: 6px 0 0; }}
  .lead {{ color: #5b6475; }}
  .ex td, .ex th {{ font-size: 9pt; }}
  .note {{ border-bottom: 1px dotted #999; min-height: 1.6em; margin: 4px 0 0; color: #777; }}
  code {{ font-size: 90%; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 10pt; }}
  td, th {{ border: 1px solid #bbb; padding: 3px 6px; text-align: left; vertical-align: top; }}
  .answers td:not(:first-child):not(:last-child) {{ text-align: center; }}
  .intro {{ page-break-after: always; }}
  .sheet {{ page-break-before: always; }}
  @page {{ margin: 14mm; }}
</style></head><body>
<section class="intro">
<h1>Revisione delle asserzioni</h1>
<p class="lead">Questa versione sostituisce le precedenti: stessi blocchi, istruzioni
più esplicite, un esempio svolto per ogni risposta.</p>
<h2>Che cosa le chiedo, e perché</h2>
<p>Il sistema della tesi risolve un esercizio passo per passo. Per far verificare un
passo a un programma di calcolo simbolico, il sistema lo traduce in
un'<b>asserzione</b>: una frase matematica precisa, scritta in un formato che il
programma sa leggere. Il programma poi dice se l'asserzione è vera o falsa.</p>
<p>Il programma è affidabile nel calcolo, ma controlla l'asserzione, non il passo.
Se la traduzione è sbagliata, il programma giudica una cosa che il passo non ha
detto. Le chiedo di dirmi, per {count} asserzioni, due cose: se la traduzione è
fedele, e se l'asserzione è vera.</p>
<p><b>Non le chiedo</b> di correggere la soluzione, di giudicarla nel suo insieme,
né di dire se il metodo è quello del corso.</p>
<div class="rule">
<p><b>Per ogni blocco, due domande in quest'ordine.</b></p>
<ol>
<li><b>L'asserzione dice ciò che dice il passo?</b> Basta che ne riprenda una parte,
ma trascritta correttamente. Se dice un'altra cosa, o più di quanto il passo
afferma, la risposta è <b>c)</b> e ci si ferma qui.</li>
<li><b>Solo se la risposta è sì: l'asserzione è vera?</b> Sì: <b>a)</b>. No:
<b>b)</b>. Conta la verità matematica dell'asserzione, non la bontà del passo. A
volte serve un piccolo conto.</li>
</ol>
<p><b>d) altro</b>: quando nessuna delle due domande ha una risposta, per esempio
perché manca un dato. Scriva il motivo nelle note. Resta fuori da ogni conteggio.</p>
</div>
<h2>Quattro esempi svolti</h2>
{examples}
<h2>Com'è fatto un blocco</h2>
<p>Ogni blocco riporta, in quest'ordine: l'esercizio del libro degli esercizi del
corso (con capitolo e posizione); la soluzione scritta dal sistema fino al passo in
esame, perché l'asserzione usa spesso matrici e vettori scritti nei passi
precedenti; il passo in esame, evidenziato in giallo; l'asserzione, con una riga
che spiega in parole che cosa afferma quel tipo di asserzione; le due domande. Il
verdetto del programma non compare.</p>
<p>Il problema è l'enunciato che il sistema ha ricevuto: quando il libro rimanda a
un quesito precedente dello stesso esercizio, quel quesito non è riportato.</p>
<p>Può rispondere direttamente sui blocchi oppure sul foglio dell'ultima pagina,
come preferisce: basta una delle due.</p>
<section class="legend"><h2>Come si legge l'asserzione</h2>
<ul>{conventions}</ul>
<table><tr><th>tipo</th><th>che cosa afferma</th></tr>{legend}</table>
</section>
</section>
{blocks}
<section class="sheet">
<h1>Foglio risposte</h1>
<table class="answers"><tr><th>blocco</th>{header}<th>nota</th></tr>{rows}</table>
</section>
<script>
document.addEventListener("DOMContentLoaded", () => {{
  if (typeof renderMathInElement !== "function") return;
  renderMathInElement(document.body, {{
    delimiters: [
      {{ left: "\\\\begin{{equation*}}", right: "\\\\end{{equation*}}", display: true }},
      {{ left: "\\\\begin{{equation}}", right: "\\\\end{{equation}}", display: true }},
      {{ left: "$$", right: "$$", display: true }},
      {{ left: "$", right: "$", display: false }},
    ],
    ignoredTags: ["pre", "code", "script", "style"],
    // `\\func{{Im}}` è la macro di Scientific Word per un operatore con nome.
    macros: {{ "\\\\func": "\\\\operatorname{{#1}}" }},
    throwOnError: false,
  }});
}});
</script>
</body></html>
"""


def check_blind(page: str) -> None:
    """La pagina non dice l'esito del CAS né perché un blocco è stato scelto.

    Le due cose stanno nella chiave, a una colonna di distanza da questo foglio, e
    una riga distratta le porterebbe dentro: chi codifica saprebbe che cosa ci si
    aspetta da lei, e l'accordo misurerebbe l'aspettativa.
    """
    lowered = page.lower()
    found = [word for word in FORBIDDEN if word in lowered]
    if found:
        raise SystemExit(f"il foglio non è cieco, contiene {found}: non si scrive")


def katex_head(out_dir: Path) -> str:
    """KaTeX dalla cartella delle codifiche, per percorso relativo; mai dalla rete."""
    katex = REPO / "codifiche" / "katex"
    if not (katex / "katex.min.js").is_file():
        return ""
    rel = Path(*[".."] * len(out_dir.resolve().relative_to(REPO / "codifiche").parts), "katex")
    return (
        f'<link rel="stylesheet" href="{rel}/katex.min.css">\n'
        f'<script defer src="{rel}/katex.min.js"></script>\n'
        f'<script defer src="{rel}/auto-render.min.js"></script>'
    )


def to_pdf(page: Path) -> Path | None:
    """Lo stesso file in PDF, con le formule già disegnate: si manda per posta."""
    chrome = shutil.which("google-chrome") or shutil.which("chromium-browser")
    if chrome is None:
        return None
    pdf = page.with_suffix(".pdf")
    subprocess.run(
        [
            chrome,
            "--headless",
            "--disable-gpu",
            "--no-sandbox",
            "--allow-file-access-from-files",
            "--virtual-time-budget=15000",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf}",
            page.resolve().as_uri(),
        ],
        check=True,
        capture_output=True,
        timeout=180,
    )
    return pdf


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit_dir", type=Path, help="la cartella con claim_sheet.md")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--limit", type=int, default=None, help="quanti blocchi chiedere; senza, tutti"
    )
    parser.add_argument("--seed", type=int, default=20260921, help="il seme del sorteggio")
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="CODICE",
        help=(
            "un blocco da non chiedere, per codice. Si toglie DOPO il sorteggio: "
            "toglierlo prima ne cambierebbe le proporzioni e quindi anche gli altri"
        ),
    )
    parser.add_argument("--data-dir", type=Path, default=REPO / "data")
    parser.add_argument(
        "--name",
        default="revisione_asserzioni",
        help="il nome dei file scritti, senza estensione: una versione nuova non "
        "sovrascrive quella che la docente ha già",
    )
    parser.add_argument("--no-pdf", action="store_true")
    args = parser.parse_args(argv)

    from linalg_rag.safety import assert_not_versioned

    readable = _module("didactic_sheet").readable
    sheet = (args.audit_dir / "claim_sheet.md").read_text(encoding="utf-8")
    key = read_key(args.audit_dir / "claim_key.csv")
    item_of = {row["blind_code"]: row["item_id"] for row in key}
    step_of = {row["blind_code"]: int(row["step_index"]) for row in key}
    runs = {row["run_dir"] for row in key}
    if len(runs) != 1:
        raise SystemExit(f"la chiave nomina {len(runs)} run: i passi si leggono da una sola")
    steps = read_steps(Path(runs.pop()) / "steps_gal.csv")
    positions = book_positions(args.data_dir)
    drawn, excluded = draw(key, args.limit, args.seed, args.exclude)
    wanted = set(drawn)
    entries = []
    for code, text in blocks(sheet):
        if code not in wanted:
            continue
        text = blank(text)
        kind, claim = claim_of(text)
        step = section(text, "Il passo")
        entries.append(
            (
                code,
                displayable(readable(section(text, "Problema"))),
                step,
                kind,
                claim,
                provenance(item_of.get(code, ""), positions),
                previous_steps(steps, item_of[code], step_of[code], step),
            )
        )
    if not entries:
        raise SystemExit(f"{args.audit_dir}/claim_sheet.md non contiene blocchi")

    args.out.mkdir(parents=True, exist_ok=True)
    page = assert_not_versioned(args.out / f"{args.name}.html", reason="corpus text")
    rendered = render(entries, katex_head(args.out))
    check_blind(rendered)
    page.write_text(rendered, encoding="utf-8")
    print(f"{len(entries)} blocchi di {len(key)}, bianchi → {page}")
    if args.limit is not None and args.limit < len(key):
        print(f"sorteggiati col seme {args.seed}: {', '.join(code for code, *_ in entries)}")
    if excluded:
        print(f"esclusi dopo il sorteggio: {', '.join(sorted(excluded))}")
    if not args.no_pdf and (pdf := to_pdf(page)) is not None:
        print(f"PDF → {pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
