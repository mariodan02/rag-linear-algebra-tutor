"""Il foglio cieco per verificare il GIUDICE sui bracci di RQ4 (D24, D115).

    python scripts/rq4_audit_sheet.py --out results/rq4_audit --seed 0

**Che cosa non si sa ancora.** RQ4 dice che il contesto lungo non è competitivo
con RAG, e lo dice con il giudice (D115). Il giudice non è mai stato verificato da
una persona: D92 misura il suo accordo con il CAS --- strumento contro strumento
--- e D103 codifica le refutazioni del CAS, non i suoi verdetti. Se il giudice
fosse severo con le soluzioni brevi, e con il contesto lungo il modello ne scrive
di più brevi (824 caratteri mediani contro 1.042 di RAG), una parte del divario
sarebbe sua e non del braccio.

**Che cosa si chiede al codificatore**: se la soluzione contiene un errore
matematico, e da quale passo. Non «è la risposta giusta?»: quella è la domanda del
CAS, e chiederla duplicherebbe lo strumento invece di verificarlo
(`ANNOTATION-PROTOCOL.md` §1).

**Nessun verdetto sul foglio** (§3): né il CAS, né il giudice, né la sua
motivazione, né da quale braccio viene la soluzione. Chi li legge prima di
decidere conferma lo strumento invece di auditarlo. La chiave, separata, li tiene
tutti.

**Venti blocchi, e il campione è distorto per costruzione.** Non è un campione
casuale e non stima nessun tasso: prende le soluzioni su cui i bracci si
contraddicono, dove una verifica umana vale di più per blocco, più sei controlli
che il giudice ha chiamato giusti perché il foglio non sia fatto di soli errori.
Come in D103, il limite si dichiara e non si corregge dopo.

**Il testo dei problemi è materiale del libro**: il foglio esce solo in un
percorso che git ignora, e `assert_not_versioned` lo controlla.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))

import rq4_discordant  # noqa: E402
import rq4_report  # noqa: E402

from linalg_rag.evaluation.gal_evalset import load_gal_items  # noqa: E402
from linalg_rag.evaluation.gal_harness import load_problem_text  # noqa: E402
from linalg_rag.safety import assert_not_versioned  # noqa: E402

#: La terza risposta. Si chiamava «non so decidere», e su un foglio che va a una
#: docente del corso suonava come «non so farlo»: la categoria e' la stessa ---
#: tutto cio' che non e' ne' corretto ne' sbagliato a un passo preciso --- e chi
#: leggera' le risposte la tiene fuori da ogni tasso, come ogni indecisione (D2).
OTHER = "altro"

#: Quante soluzioni di ciascun tipo. Poche per scelta: chi codifica è una persona
#: che ha un corso da tenere, e venti blocchi sono un pomeriggio.
N_LONG_CONTEXT_WRONG = 10
N_RAG_WRONG = 4
N_CONTROLS = 6

_KEY_COLUMNS = (
    "code",
    "position",
    "item_id",
    "arm",
    "kind",
    "stratum",
    "topic",
    "judge_sound",
    "derivation_outcome",
    "n_steps",
    "seed",
)


#: La zavorra che Scientific Word lascia nel sorgente: la riga `%TCIMACRO{...}%`
#: e i due marcatori che racchiudono la sua espansione. L'espansione è il LaTeX
#: vero e resta; i marcatori sono rumore per chi legge, e chi legge qui è una
#: persona che sta facendo un favore.
_AUTHORING_NOISE = re.compile(r"^%(TCIMACRO\{.*\}%?|BeginExpansion|EndExpansion)\s*$")


#: Comandi che impaginano e non dicono nulla: chi legge il foglio non compone un
#: libro. `\ ` ripetuti sono l'indentazione manuale dell'editor di allora.
_LAYOUT = re.compile(r"\\(noindent|smallskip|medskip|bigskip|vspace\*?\{[^}]*\}|newpage)\b")
#: Lo spazio manuale `\ `, ma mai la seconda barra di un a capo `\\\\`: dentro un
#: sistema, togliere quella barra fondeva due equazioni in una (`... = 0 \x-z=0`).
#: Si applica solo fuori dalle formule, dove era la sola indentazione dell'editor.
_CONTROL_SPACE = re.compile(r"(?<!\\)(\\[ \t\n])+")
#: Gli ambienti che incorniciano l'esercizio nel libro. Il foglio ha gia' i suoi
#: titoli, e `\begin{description}` senza il suo `\end` confonde e basta.
_FRAMES = re.compile(r"\\(begin|end)\{(problem|description|solution|exercise|itemize)\}")
#: `\item[a)]` e' la lettera della sotto-domanda: si tiene, come lettera.
_ITEM = re.compile(r"\\item\[([^\]]*)\]")
#: Macro di Scientific Word che MathJax non conosce: `\func{Im}` e' un operatore.
_FUNC = re.compile(r"\\func\{([^}]*)\}")
_QTR = re.compile(r"\\QTR\{[^}]*\}\{([^}]*)\}")
#: `\begin{equation*} ... \end{equation*}` diventa un blocco `$$...$$` su una riga:
#: nato per la versione Markdown, che non esiste piu', e tenuto perche' e' la forma
#: della scheda gia' rivista dall'autore --- cambiarlo cambierebbe il foglio.
_DISPLAY = re.compile(r"\\begin\{equation\*?\}(.*?)\\end\{equation\*?\}", re.DOTALL)
#: Una formula inline spezzata su piu' righe dal sorgente: e' una formula sola, e
#: su una riga si legge nel `.tex` come nel PDF.
_INLINE = re.compile(r"\$[^$]*\$", re.DOTALL)
#: Gli accenti come li scriveva quell'editor: `` `e `` e' una e grave, non un
#: apice. Chi legge trova "non `e iniettiva" e deve tradurre mentre codifica.
_ACCENTS = {
    "`a": "à",
    "`e": "è",
    "`i": "ì",
    "`o": "ò",
    "`u": "ù",
    "\\'a": "á",
    "\\'e": "é",
    "\\'i": "í",
    "\\'o": "ó",
    "\\'u": "ú",
}
#: L'acuto SOLO nella forma con la barra: un apostrofo nudo in italiano e'
#: un'elisione, e trattarlo come accento faceva di "l'endomorfismo" "léndomorfismo".
#: Le graffe sono facoltative: il sorgente scrive sia `` `e `` sia `` \`{e} ``.
_ACCENT = re.compile(r"(\\'|\\?`)\{?([aeiou])\}?")
#: Spaziature orizzontali: separano, quindi diventano uno spazio e non niente.
_SPACING = re.compile(r"\\q?quad\b")


def _accent(match: re.Match[str]) -> str:
    marker = "`" if "`" in match.group(1) else "\\'"
    return _ACCENTS.get(marker + match.group(2), match.group(0))


#: I pezzi di matematica, per lasciarli intatti: `x'` dentro una formula e'
#: un'altra cosa da "non `e", e un accento messo li' cambierebbe la formula.
_MATH_SPAN = re.compile(r"(\$\$.*?\$\$|\$[^$]*\$)", re.DOTALL)


def _outside_math(text: str, transform: Any) -> str:
    """Applica `transform` solo fuori dalle formule."""
    parts = _MATH_SPAN.split(text)
    return "".join(part if index % 2 else transform(part) for index, part in enumerate(parts))


def readable(text: str) -> str:
    """Il testo del problema come lo legge una persona, non come lo compila LaTeX.

    Il sorgente e' quello del libro, scritto in Scientific Word: porta i suoi
    marcatori, le sue cornici e le sue continuazioni di riga con `%`. Lasciarlo
    grezzo significa chiedere a chi codifica di fare il parser LaTeX a mente,
    prima di rispondere alla domanda che gli si e' fatta.

    Le formule restano in TeX, fra `$` o `$$`: sono formule, e riscriverle in
    ASCII vorrebbe dire cambiarle. Quello che si toglie e' solo cio' che non
    porta significato.
    """
    kept = [line for line in text.splitlines() if not _AUTHORING_NOISE.match(line.strip())]
    joined = "\n".join(kept)
    # La continuazione di riga di Scientific Word: un `%` in fondo attacca la riga
    # alla successiva. Lasciato li', sembra un commento e spezza le formule.
    # Non dopo una barra: `\%` e' un simbolo di percentuale, non una continuazione.
    joined = re.sub(r"(?<!\\)%\n", "", joined)
    joined = _DISPLAY.sub(lambda m: "\n\n$$" + " ".join(m.group(1).split()) + "$$\n\n", joined)
    joined = _FRAMES.sub("", joined)
    joined = _ITEM.sub(r"\\textbf{\1}", joined)
    joined = _FUNC.sub(r"\\operatorname{\1}", joined)
    joined = _QTR.sub(r"\1", joined)
    joined = _LAYOUT.sub("", joined)
    joined = _INLINE.sub(lambda m: " ".join(m.group(0).split()), joined)
    joined = _outside_math(
        joined,
        lambda part: _CONTROL_SPACE.sub("", _SPACING.sub(" ", _ACCENT.sub(_accent, part))),
    )
    # Una barra sola in fondo al testo: l'estrazione ha tagliato l'esercizio subito
    # dopo, e non chiude niente. Non la seconda di un a capo `\\\\`.
    joined = re.sub(r"(?<!\\)\\\s*\Z", "", joined)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return "\n".join(line.rstrip() for line in joined.splitlines()).strip()


#: I caratteri non ASCII che le soluzioni usano davvero, in LaTeX. Una soluzione e'
#: testo del modello, non TeX: `≠` scritto cosi' in Latin Modern e' un glifo che
#: manca, e un simbolo che sparisce dalla pagina e' un conto diverso da quello che
#: la persona deve giudicare. `compile_pdf` fallisce se ne manca uno.
_UNICODE_TO_TEX = {
    "\N{SQUARE ROOT}": r"$\surd$",
    "\N{GREEK SMALL LETTER LAMDA}": r"$\lambda$",
    "\N{GREEK SMALL LETTER PI}": r"$\pi$",
    "\N{MIDDLE DOT}": r"$\cdot$",
    "\N{RIGHTWARDS ARROW}": r"$\to$",
    "\N{NOT EQUAL TO}": r"$\neq$",
    "\N{MULTIPLICATION SIGN}": r"$\times$",
    "\N{GREEK SMALL LETTER BETA}": r"$\beta$",
    "\N{GREEK SMALL LETTER PHI}": r"$\varphi$",
    "\N{GREEK SMALL LETTER GAMMA}": r"$\gamma$",
    "\N{GREEK SMALL LETTER ALPHA}": r"$\alpha$",
    "\N{SUPERSCRIPT TWO}": r"$^{2}$",
    "\N{SUPERSCRIPT THREE}": r"$^{3}$",
    "\N{ELEMENT OF}": r"$\in$",
    "\N{UP TACK}": r"$\perp$",
    "\N{DOUBLE-STRUCK CAPITAL R}": r"$\mathbb{R}$",
    "\N{SUBSCRIPT ONE}": r"$_{1}$",
    "\N{SUBSCRIPT TWO}": r"$_{2}$",
    "\N{SUBSCRIPT THREE}": r"$_{3}$",
    "\N{PLUS-MINUS SIGN}": r"$\pm$",
    "\N{LESS-THAN OR EQUAL TO}": r"$\leq$",
    "\N{GREATER-THAN OR EQUAL TO}": r"$\geq$",
    "\N{INFINITY}": r"$\infty$",
    "\N{RIGHTWARDS DOUBLE ARROW}": r"$\Rightarrow$",
    "\N{GREEK SMALL LETTER MU}": r"$\mu$",
    "\N{GREEK SMALL LETTER THETA}": r"$\theta$",
    "\N{GREEK SMALL LETTER DELTA}": r"$\delta$",
    "\N{N-ARY SUMMATION}": r"$\sum$",
}
_TEX_SPECIAL = {
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "#": r"\#",
    "$": r"\$",
    "%": r"\%",
    "&": r"\&",
    "_": r"\_",
    "~": r"\textasciitilde{}",
    # Il carattere, non l'accento: `\^{}` stampa un circonflesso, e `x^2` usciva
    # con un accento sopra la x. Lo stesso per l'apice di `y'`, che in testo
    # diventa un apostrofo curvo.
    "^": r"\textasciicircum{}",
    "'": r"\textquotesingle{}",
    "`": r"\textasciigrave{}",
}


def latex_text(text: str) -> str:
    """Un passo della soluzione come testo LaTeX, carattere per carattere."""
    return "".join(_TEX_SPECIAL.get(ch, _UNICODE_TO_TEX.get(ch, ch)) for ch in text)


LATEX_PREAMBLE = r"""\documentclass[11pt,a4paper]{article}
\usepackage{amsmath,amssymb}
\usepackage[margin=2.3cm]{geometry}
\setlength{\parindent}{0pt}
\setlength{\parskip}{0.6em}
\pagestyle{plain}
\begin{document}
"""

LATEX_INTRO = r"""{\Large\bfseries Scheda di valutazione delle soluzioni}

\bigskip

La presente scheda raccoglie venti soluzioni di esercizi del corso.
Per ciascuna Le chiedo di indicare se la soluzione contenga un
errore matematico e, in caso affermativo, il primo passo in cui l'errore compare.
La valutazione riguarda la correttezza del procedimento, e non la coincidenza con
la risposta riportata nel testo.

La voce \guillemotleft altro\guillemotright{} \`e a disposizione per i casi che
non rientrano nelle due precedenti; una breve osservazione nello spazio dedicato
sarebbe, in quei casi, di grande utilit\`a.

Le soluzioni provengono da configurazioni diverse del sistema e sono presentate in
ordine casuale. Per non condizionare la valutazione, la scheda non indica la
configurazione di provenienza n\'e alcun giudizio espresso dal sistema.

La ringrazio sentitamente per la disponibilit\`a.
"""


def latex_block(code: str, problem: str, steps: list[dict[str, Any]]) -> list[str]:
    """Un blocco della scheda: problema, soluzione, le tre risposte, le osservazioni.

    Il problema e' gia' LaTeX --- il sorgente del libro --- e passa per `readable`;
    la soluzione e' testo e passa per `latex_text`. Nessun verdetto e nessuna
    indicazione del braccio, che e' la variabile sotto esame.
    """
    lines = [
        r"\clearpage",
        rf"\section*{{{code}}}",
        r"\subsection*{Problema}",
        readable(problem),
        r"\subsection*{Soluzione}",
        # In monospaziato: la soluzione e' testo del modello in stile codice
        # (`A = [[1, 2], [2, 4]]`, `x^2`), e in un font da testo `^` e `'` escono
        # come accento e apostrofo curvo. Qui escono i caratteri che ha scritto.
        r"{\raggedright\ttfamily",
        r"\begin{enumerate}",
    ]
    for step in sorted(steps, key=lambda s: int(s["step_index"])):
        lines.append(r"\item " + latex_text(str(step["statement"]).strip()))
    lines += [
        r"\end{enumerate}",
        r"\par}",
        r"\bigskip",
        r"$\square$ la soluzione non contiene errori matematici\par",
        r"$\square$ la soluzione contiene un errore; primo passo errato: \rule{2.5cm}{0.4pt}\par",
        rf"$\square$ {OTHER}\par",
        r"\medskip",
        r"Osservazioni:\par",
        r"\vspace{0.8cm}\rule{\linewidth}{0.4pt}\par",
        r"\vspace{0.8cm}\rule{\linewidth}{0.4pt}\par",
        "",
    ]
    return lines


def compile_pdf(tex: Path) -> str | None:
    """Il PDF accanto al `.tex`, o la ragione per cui non c'e'.

    Fallisce su un glifo mancante, non solo su un errore: XeTeX scrive
    «Missing character» e prosegue, e il PDF esce con un simbolo in meno.
    """
    import shutil
    import subprocess

    engine = shutil.which("tectonic") or str(Path.home() / ".local/bin/tectonic")
    if not Path(engine).exists():
        return "tectonic non e' installato: resta il sorgente .tex, da compilare altrove"
    done = subprocess.run(
        [engine, "--outdir", str(tex.parent), str(tex)],
        capture_output=True,
        text=True,
        check=False,
    )
    output = done.stdout + done.stderr
    if done.returncode != 0:
        return f"la compilazione e' fallita:\n{output[-2000:]}"
    missing = [line for line in output.splitlines() if "Missing character" in line]
    if missing:
        tex.with_suffix(".pdf").unlink(missing_ok=True)
        return "glifi mancanti nel PDF, che quindi non e' stato tenuto:\n" + "\n".join(missing)
    return None


def pick(
    per_arm: dict[str, dict[str, Any]], items: list[str], seed: int
) -> list[tuple[str, str, str]]:
    """Le soluzioni da mettere sul foglio: `(item, braccio, tipo)`.

    Le due classi discordanti sono quelle su cui il giudice ha detto cose opposte
    per lo stesso item; i controlli sono soluzioni che ha chiamato giuste, prese
    metà per braccio.
    """
    book, rag = per_arm[rq4_report.BOOK_ORDER], per_arm[rq4_report.RAG]
    verdict = rq4_discordant.sound
    lc_wrong = [i for i in items if verdict(book[i]) is False and verdict(rag[i]) is True]
    rag_wrong = [i for i in items if verdict(book[i]) is True and verdict(rag[i]) is False]
    both_right = [i for i in items if verdict(book[i]) is True and verdict(rag[i]) is True]
    rng = random.Random(seed)
    chosen = [
        *(
            (i, rq4_report.BOOK_ORDER, "lc_judged_wrong")
            for i in _sample(rng, lc_wrong, N_LONG_CONTEXT_WRONG)
        ),
        *((i, rq4_report.RAG, "rag_judged_wrong") for i in _sample(rng, rag_wrong, N_RAG_WRONG)),
    ]
    controls = _sample(rng, both_right, N_CONTROLS)
    chosen += [
        (item, rq4_report.BOOK_ORDER if index % 2 else rq4_report.RAG, "control_judged_right")
        for index, item in enumerate(controls)
    ]
    rng.shuffle(chosen)
    return chosen


def _sample(rng: random.Random, population: list[str], size: int) -> list[str]:
    """Al più ``size`` elementi, estratti sotto il seme; meno se non ce ne sono."""
    return rng.sample(sorted(population), min(size, len(population)))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=_ROOT / "results")
    parser.add_argument("--out", type=Path, default=_ROOT / "results" / "rq4_audit")
    parser.add_argument("--items", type=Path, default=_ROOT / "eval_sets" / "gal" / "items.yaml")
    parser.add_argument("--content-root", type=Path, default=_ROOT / "eval_sets" / "gal")
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    per_arm, items, _, commit = rq4_discordant.gather(args.results)
    chosen = pick(per_arm, items, args.seed)
    if not chosen:
        print("nessuna soluzione da codificare: i bracci non si contraddicono", file=sys.stderr)
        return 2

    out = assert_not_versioned(args.out, reason="testi dei problemi GAL (materiale del libro)")
    out.mkdir(parents=True, exist_ok=True)
    catalogue = {item.item_id: item for item in load_gal_items(args.items)}

    tex_lines = [LATEX_PREAMBLE, LATEX_INTRO]
    key_rows = []
    for position, (item_id, arm, kind) in enumerate(chosen, start=1):
        code = f"R{position:03d}"
        payload = per_arm[arm][item_id]
        try:
            problem = load_problem_text(catalogue[item_id], args.content_root)
        except OSError as exc:
            problem = f"[testo non leggibile su questa macchina: {exc}]"
        tex_lines += latex_block(code, problem, list(payload.get("steps") or ()))
        result = payload["result"]
        key_rows.append(
            [
                code,
                position,
                item_id,
                arm,
                kind,
                result.get("stratum", ""),
                result.get("topic", ""),
                result.get("judge_sound", ""),
                result.get("derivation_outcome", ""),
                result.get("n_steps", ""),
                args.seed,
            ]
        )

    key = out / "audit_key.csv"
    # Il PDF e' la copia da dare a chi codifica: le formule escono tipografate come
    # nel libro, invece che come TeX da leggere a mente.
    tex = out / "audit_sheet.tex"
    tex.write_text("\n".join([*tex_lines, r"\end{document}", ""]), encoding="utf-8")
    pdf_problem = compile_pdf(tex)
    with key.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(_KEY_COLUMNS)
        writer.writerows(key_rows)
    (out / "provenance.json").write_text(
        json.dumps(
            {
                "source_commit": commit,
                "cell": list(rq4_report.PRIMARY),
                "seed": args.seed,
                "counts": {
                    "lc_judged_wrong": N_LONG_CONTEXT_WRONG,
                    "rag_judged_wrong": N_RAG_WRONG,
                    "control_judged_right": N_CONTROLS,
                },
                "sample": "distorto per costruzione: non stima alcun tasso (D103)",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"{len(chosen)} soluzioni da codificare")
    if pdf_problem is None:
        print(f"  da stampare  : {tex.with_suffix('.pdf')}")
    else:
        print(f"  PDF NON prodotto: {pdf_problem}", file=sys.stderr)
    print(f"  chiave       : {key}   (NON aprirla prima di aver codificato)")
    return 0 if pdf_problem is None or "tectonic non" in pdf_problem else 3


if __name__ == "__main__":
    raise SystemExit(main())
