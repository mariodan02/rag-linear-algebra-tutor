#!/usr/bin/env python3
"""I fogli ciechi per le due metriche di allineamento codificate a mano (D25).

    # notazione: serve solo la soluzione
    python scripts/alignment_sheet.py --key ~/codifica-didattica/chiave_didattica.csv \\
        --out ~/codifica-allineamento

    # fondatezza: serve anche il materiale che il sistema aveva davanti
    python scripts/alignment_sheet.py --key ~/codifica-didattica/chiave_didattica.csv \\
        --context results/.../retrieval_context.json --out ~/codifica-allineamento

**Le stesse soluzioni della qualità didattica.** Il foglio si costruisce dalla
*chiave* già scritta da `scripts/didactic_sheet.py`, quindi item, bracci, codici
ciechi e ordine di presentazione sono gli stessi: chi codifica legge una soluzione
una volta e la segna su più griglie, invece di rileggerla per ognuna.

**Conformità notazionale** (`codifica_notazione.csv`): per ogni soluzione e per
ogni convenzione della rubrica firmata, `conforme`, `non_conforme` oppure
`non_applicabile` --- quest'ultimo quando la soluzione non ha occasione di usarla,
che è il caso più frequente e non è una violazione.

**Fondatezza** (`codifica_fondatezza.csv`): per ogni passo, `supportato`,
`contraddetto` o `non_supportato` rispetto ai passi del libro che il generatore
aveva davanti. Il foglio li mostra per esteso: senza il materiale davanti si
codifica la plausibilità, non la fondatezza (protocollo, §3). Il testo dei chunk si
ricostruisce segmentando i libri con lo stesso chunker e lo stesso budget del
braccio: gli identificativi sono deterministici, quindi non serve ricostruire
l'indice né il modello di embedding.

**L'unità della fondatezza è il passo**, e questa è una proposta da firmare prima
di codificare: D25 la definisce sull'*asserzione atomica*, ma la segmentazione
della prosa in asserzioni la farebbe chi codifica, a mano, e due codificatori (o lo
stesso in due momenti) la farebbero in modo diverso --- misurando la segmentazione
insieme alla fondatezza. Il passo è l'unità che il sistema stesso scrive.

**Nessun verdetto sul foglio**, né del verificatore né del giudice, e nessun nome
di braccio: stanno nella chiave, che si riunisce dopo la codifica.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import re
import sys
from bisect import bisect_left
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from linalg_rag.evaluation.notation import NotationRubric, load_notation_rubric  # noqa: E402
from linalg_rag.safety import assert_not_versioned  # noqa: E402

csv.field_size_limit(10**7)

DEFAULT_RUBRIC = REPO / "eval_sets" / "notation" / "rubric.yaml"
NOTATION_VALUES = ("conforme", "non_conforme", "non_applicabile")
GROUNDEDNESS_VALUES = ("supportato", "contraddetto", "non_supportato")
CODE_COLUMNS = ("blind_code", "unit", "criterion", "value", "note")
KEY_COLUMNS = ("blind_code", "presentation_position", "item_id", "stratum", "run_dir", "n_steps")


def _sheet_module() -> Any:
    """`didactic_sheet.py`, for the readers the two sheets share.

    By path rather than copied: two readers of one checkpoint are two chances to
    disagree about which attempt a solution is.
    """
    path = REPO / "scripts" / "didactic_sheet.py"
    spec = importlib.util.spec_from_file_location("didactic_sheet", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


sheet = _sheet_module()


def read_key(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise SystemExit(f"{path} does not exist: generate the didactic sheet first")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise SystemExit(f"{path} is empty")
    return sorted(rows, key=lambda r: int(r["presentation_position"]))


def resolve(run_dir: str) -> Path:
    """The key records the run relative to the repository; read it from anywhere."""
    path = Path(run_dir)
    return path if path.is_absolute() else REPO / path


def arm_of(run_dir: str) -> str:
    """The arm a key row names, as `didactic_result.py` reads it."""
    return Path(run_dir).parent.name


def steps_for(key: Sequence[Mapping[str, str]]) -> dict[str, list[str]]:
    """The steps of every coded solution, read from the run each key row names."""
    by_run: dict[str, dict[str, list[str]]] = {}
    found: dict[str, list[str]] = {}
    for row in key:
        run = row["run_dir"]
        if run not in by_run:
            by_run[run] = sheet.returned_steps(resolve(run))[0]
        steps = by_run[run].get(row["item_id"])
        if steps is None:
            raise SystemExit(f"{run} has no steps for {row['item_id']}")
        found[row["blind_code"]] = steps
    return found


def checkpoint_context(path: Path) -> dict[str, list[str]]:
    """Per item, the chunk identifiers a loop run's own checkpoint records.

    The agentic runs write `trajectory[].context_chunk_ids` per pass, so the
    material a solution was written against is the union over the passes: a rewrite
    keeps what the earlier pass had admitted, and a step can lean on either.
    """
    per_item: dict[str, list[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        seen: list[str] = []
        for record in payload.get("trajectory", []):
            seen += [str(c) for c in record.get("context_chunk_ids", []) if str(c) not in seen]
        if seen:
            per_item[str(payload["item_id"])] = seen
    return per_item


def declared_context(pairs: Sequence[str]) -> dict[str, dict[str, list[str]]]:
    """`--context arm=path`, for the arm whose run does not carry the ids itself.

    The single-pass control records them in `retrieval_context.json` beside its
    results, which lives on the cluster and not in a checkpoint. The arm is named
    on the command line rather than guessed from the file's location: two arms
    solve the same items, and a mapping keyed by item alone would silently show
    one arm's passages beside the other arm's solution.
    """
    per_arm: dict[str, dict[str, list[str]]] = {}
    for pair in pairs:
        arm, _, raw = pair.partition("=")
        if not raw:
            raise SystemExit(f"--context wants arm=path, got {pair!r}")
        path = Path(raw)
        if not path.is_file():
            raise SystemExit(f"{path} does not exist")
        per_item: dict[str, list[str]] = {}
        for record in json.loads(path.read_text(encoding="utf-8")):
            ids = [str(c) for c in record.get("chunk_ids", ())]
            per_item[str(record["item_id"])] = ids
        per_arm[arm] = per_item
    return per_arm


def chunk_texts(config_path: Path, data_dir: Path, size: int | None) -> dict[str, str]:
    """`chunk_id -> text`, by segmenting the books again --- no index, no embedder.

    The identifiers are the document's prefix and an ordinal, so the same chunker
    at the same budget reproduces them exactly; rebuilding the index instead would
    need the embedding model and a GPU to say what a passage said.
    """
    from linalg_rag.config import load_experiment_config

    rq1 = _script("rq1_retrieval")
    chunker = rq1.chunker_for(load_experiment_config(config_path), size)
    texts: dict[str, str] = {}
    for corpus in rq1.read_books(data_dir):
        output = chunker.chunk(corpus.document, corpus.text, corpus.units, regions=corpus.regions)
        inside = math_phase(corpus.text)
        for chunk in output.chunks:
            texts[chunk.chunk_id] = rephase(
                chunk.text, inside(chunk.char_start), inside(chunk.char_end)
            )
    return texts


_DOLLAR = re.compile(r"(?<![\\$])\$(?!\$)")


def math_phase(document: str) -> Callable[[int], bool]:
    """`offset -> è dentro una formula $...$?`, contato sul libro intero.

    Un chunk è un taglio del libro, e il taglio può cadere a metà di `$t$`: il
    chunk comincia con `t$` e finisce con `$ ed`, due `$` spaiati che chi disegna
    la pagina legge al contrario --- testo come formula e formula come testo, con
    le equazioni catturate dentro una formula in linea dove non si disegnano.
    Contare i `$` del SOLO chunk non basta, perché due capi spaiati fanno un
    numero pari; contarli nel libro fino al punto di taglio dice la verità.
    """
    positions = [match.start() for match in _DOLLAR.finditer(document)]
    return lambda offset: bisect_left(positions, offset) % 2 == 1


def rephase(text: str, starts_inside: bool, ends_inside: bool) -> str:
    """Il chunk con la formula riaperta all'inizio e richiusa alla fine, se tagliata.

    Si AGGIUNGE un delimitatore invece di toglierne uno: il frammento tagliato
    resta formula, com'era nel libro, e niente di ciò che il generatore ha letto
    sparisce dalla scheda.
    """
    return ("$" if starts_inside else "") + text + ("$" if ends_inside else "")


def _script(name: str) -> Any:
    path = REPO / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


#: Quello che nel libro serve a compilarlo e non a leggerlo. Si toglie dai brani
#: perché chi codifica li legge per decidere se un passo è sostenuto, e l'apparato
#: in mezzo a un enunciato è rumore moltiplicato per sessanta soluzioni. **Il
#: chunk non cambia**: cambia solo ciò che la scheda mostra, e quello che si
#: toglie non porta matematica --- indici, etichette, filetti, rimandi che senza
#: il libro compilato non hanno numero.
_APPARATUS = re.compile(
    r"\\(?:index|label)\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}[ \t]*\n?"
    # Un comando troncato dal taglio del chunk: resta aperto e non chiuderà mai.
    r"|\\(?:index|label)\{[^{}]*$"
    r"|\\hrulefill|\\bigskip|\\vspace\{[^{}]*\}"
)
#: I rimandi incrociati: senza il PDF compilato non hanno numero, e «(Prop. 24,
#: pag. 41)» compilato qui diventerebbe un numero inventato.
_CROSS = re.compile(r"\\(?:page)?ref\{[^{}]*\}")
#: Gli ambienti di testo. Quelli che dicono *che cosa* è l'enunciato tengono la
#: parola --- chi codifica deve sapere se sta leggendo una definizione o un
#: algoritmo --- gli altri spariscono.
_NAMED = {
    "proposition": "Proposizione.",
    "definition": "Definizione.",
    "theorem": "Teorema.",
    "corollary": "Corollario.",
    "lemma": "Lemma.",
    "remark": "Osservazione.",
    "example": "Esempio.",
    "algorithm": "Algoritmo.",
    "proof": "Dimostrazione.",
}
#: Gli ambienti di sola impaginazione: spariscono, resta il contenuto.
_DROPPED = frozenset(
    {"enumerate", "itemize", "description", "center", "flushleft", "quote", "quotation"}
)
_ENV = re.compile(r"\\(begin|end)\{([a-zA-Z*]+)\}")
#: Macro di sola forma: sparisce il comando, resta il testo.
_INLINE = re.compile(r"\\(?:textbf|textit|emph|mathbf|text)\{([^{}]*)\}")


def _drop_balanced(text: str, commands: Sequence[str], replacement: str) -> str:
    """Toglie `\\comando{...}` contando le graffe, annidamento compreso.

    Una regex non basta: i blocchi `\\FRAME` di Scientific Word --- le figure ---
    annidano graffe per otto righe di metadati del file TIFF, e una regex golosa
    si mangerebbe il resto del brano mentre una pigra si fermerebbe a metà.
    """
    for command in commands:
        marker = f"\\{command}{{"
        while (start := text.find(marker)) != -1:
            index = start + len(marker) - 1
            # `\\FRAME` porta otto gruppi di seguito --- misure, file, opzioni ---
            # e fermarsi al primo lascerebbe gli altri sette in mezzo al testo.
            while index < len(text) and text[index] == "{":
                depth = 0
                while index < len(text):
                    if text[index] == "{":
                        depth += 1
                    elif text[index] == "}":
                        depth -= 1
                        if depth == 0:
                            index += 1
                            break
                    index += 1
            # Un comando che il taglio del chunk ha lasciato aperto: via fino in fondo.
            text = text[:start] + replacement + text[index:]
    return text


def _environments(text: str) -> str:
    def name(match: re.Match[str]) -> str:
        environment = match.group(2)
        if environment in _NAMED:
            return "" if match.group(1) == "end" else _NAMED[environment]
        if environment in _DROPPED:
            return ""
        # Tutto il resto resta intatto, e la ragione è un difetto già fatto: la
        # prima versione toglieva ogni `\\begin{...}`, quindi anche `equation*` e
        # `array`. Sono ambienti MATEMATICI: senza di loro KaTeX non vede più una
        # formula, e il brano tornava a mostrarsi in sorgente.
        return match.group(0)

    return _ENV.sub(name, text)


def passage_text(raw: str) -> str:
    """Un brano come chi codifica lo legge: la matematica intera, l'apparato via."""
    text = _drop_balanced(raw, ("FRAME", "special"), "[figura]")
    text = _APPARATUS.sub("", text)
    text = _CROSS.sub("…", text)
    text = _environments(text)
    text = _INLINE.sub(r"\1", text)
    text = text.replace("\\item", "\n• ")
    cleaned: str = sheet.readable(text)
    return cleaned


def block(
    code: str,
    problem: str,
    steps: Sequence[str],
    rubric: NotationRubric,
    passages: Sequence[str] = (),
) -> str:
    """One solution as the coder sees it: problem, numbered steps, and --- for
    groundedness --- the passages the generator was given. No verdict, no arm."""
    lines = [f"## {code}", "", "**Problema**", "", problem.strip(), "", "**Soluzione**", ""]
    lines += [f"{n}. {s.strip()}" for n, s in enumerate(steps, 1)]
    if passages:
        lines += ["", "**Materiale che il sistema aveva davanti**", ""]
        for number, passage in enumerate(passages, 1):
            passage = passage_text(passage)
            lines += [
                f"<details><summary>brano {number}</summary>",
                "",
                passage.strip(),
                "",
                "</details>",
                "",
            ]
    lines += [
        "",
        "*Notazione:* " + " · ".join(c.id for c in rubric.conventions),
        f"*Fondatezza:* un valore per passo fra {', '.join(GROUNDEDNESS_VALUES)}.",
        "",
        "---",
        "",
    ]
    return "\n".join(lines)


def notation_rows(code: str, rubric: NotationRubric) -> list[dict[str, str]]:
    return [
        {"blind_code": code, "unit": "soluzione", "criterion": c.id, "value": "", "note": ""}
        for c in rubric.conventions
    ]


def groundedness_rows(code: str, n_steps: int) -> list[dict[str, str]]:
    return [
        {
            "blind_code": code,
            "unit": f"passo {n}",
            "criterion": "fondatezza",
            "value": "",
            "note": "",
        }
        for n in range(1, n_steps + 1)
    ]


#: The didactic sheet's writer, which refuses to write over a coding somebody has
#: begun. Shared rather than copied: the groundedness half is generated a second
#: time, when the control arm's retrieved ids come off the cluster, and two
#: writers would be two chances for one of them to lose the notation coding
#: already done in that directory.
_write_csv = sheet._write_csv


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", type=Path, required=True, help="chiave_didattica.csv")
    parser.add_argument("--out", type=Path, required=True, help="directory (must be unversioned)")
    parser.add_argument(
        "--context",
        action="append",
        default=[],
        metavar="ARM=PATH",
        help="an arm's retrieval_context.json, for a run whose checkpoint carries no ids",
    )
    parser.add_argument(
        "--chunker-config",
        type=Path,
        default=REPO / "experiments" / "rq2_agentic" / "control.yaml",
        help="the config whose chunker and budget produced the retrieved chunks",
    )
    parser.add_argument("--size", type=int, default=2048, help="the budget of the D100 cell")
    parser.add_argument("--data-dir", type=Path, default=REPO / "data")
    parser.add_argument("--items", type=Path, default=REPO / "eval_sets/gal/items.yaml")
    parser.add_argument("--content-root", type=Path, default=REPO / "eval_sets/gal")
    parser.add_argument("--rubric", type=Path, default=DEFAULT_RUBRIC)
    return parser


def main(argv: list[str] | None = None) -> int:
    from linalg_rag.evaluation.gal_evalset import load_gal_items
    from linalg_rag.evaluation.gal_harness import load_problem_text

    args = _parser().parse_args(argv)
    rubric = load_notation_rubric(args.rubric)
    key = read_key(args.key)
    steps = steps_for(key)
    context: dict[str, dict[str, list[str]]] = declared_context(args.context)
    for run in sorted({row["run_dir"] for row in key}):
        path = resolve(run)
        if path.suffix == ".jsonl" and arm_of(run) not in context:
            found = checkpoint_context(path)
            if found:
                context[arm_of(run)] = found
    texts = chunk_texts(args.chunker_config, args.data_dir, args.size) if context else {}
    items = {item.item_id: item for item in load_gal_items(args.items)}

    args.out.mkdir(parents=True, exist_ok=True)
    targets = {
        name: assert_not_versioned(args.out / name, reason="alignment coding sheet")
        for name in (
            "scheda_allineamento.md",
            "codifica_notazione.csv",
            "codifica_fondatezza.csv",
            "chiave_allineamento.csv",
        )
    }
    blocks: list[str] = []
    notation: list[dict[str, str]] = []
    grounded: list[dict[str, str]] = []
    rows: list[dict[str, str]] = []
    missing_context = 0
    for row in key:
        code, item = row["blind_code"], items[row["item_id"]]
        ids = context.get(arm_of(row["run_dir"]), {}).get(row["item_id"], [])
        passages = [texts[c] for c in ids if c in texts]
        if ids and len(passages) != len(ids):
            raise SystemExit(
                f"{code}: {len(ids) - len(passages)} of {len(ids)} retrieved chunks are not "
                "reproduced by this chunker; --chunker-config or --size does not match the run"
            )
        if context and not passages:
            missing_context += 1
        blocks.append(
            block(
                code,
                sheet.readable(load_problem_text(item, args.content_root)),
                steps[code],
                rubric,
                passages,
            )
        )
        notation += notation_rows(code, rubric)
        if passages:
            grounded += groundedness_rows(code, len(steps[code]))
        rows.append({k: row.get(k, "") for k in KEY_COLUMNS})

    header = (
        f"# Codifica dell'allineamento --- rubrica notazionale {rubric.version}\n\n"
        "Istruzioni: appendice di `docs/ANNOTATION-PROTOCOL.md`. Per la notazione, una "
        f"riga per convenzione: {', '.join(NOTATION_VALUES)}. Per la fondatezza, una riga "
        "per passo, rispetto ai brani qui sotto e non alla propria conoscenza. La "
        "correttezza della matematica non si giudica qui.\n\n"
    )
    targets["scheda_allineamento.md"].write_text(header + "\n".join(blocks), encoding="utf-8")
    _write_csv(targets["codifica_notazione.csv"], notation, CODE_COLUMNS)
    _write_csv(targets["codifica_fondatezza.csv"], grounded, CODE_COLUMNS)
    _write_csv(targets["chiave_allineamento.csv"], rows, KEY_COLUMNS)
    print(f"{len(key)} soluzioni; notazione: {len(notation)} caselle", file=sys.stderr)
    if context:
        print(f"fondatezza: {len(grounded)} caselle", file=sys.stderr)
        if missing_context:
            print(
                f"{missing_context} soluzioni senza materiale recuperato: niente fondatezza "
                "per quelle, che e' corretto e non un buco",
                file=sys.stderr,
            )
    else:
        print("nessun --context: foglio della fondatezza vuoto", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
