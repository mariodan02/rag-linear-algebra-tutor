#!/usr/bin/env python3
"""Turn a corpus-statistics run into the LaTeX tables Chapter 3 includes.

    python scripts/make_tables.py --results-root results --out docs/tables

**Generated, never hand-written.** Every figure written by hand in this
repository has turned out wrong: 1,797 `\\ref` against a real 2,687, 576
exercises from a collapsed role map, 28 of 33 claim kinds against 32. Copying a
number out of a CSV into a `.tex` file is the same act that produced those, so
the copy is done by a script and each table records the **run id** it came from,
which makes a figure in the thesis traceable to the run that measured it.

**The preamble is a constraint, not a preference.** The thesis loads `array`,
`longtable`, `float`, `graphicx`, `amsmath`, `natbib` and `hyperref` --- and
**not** `booktabs`, **not** `pdflscape`. So no `\\toprule`, no `\\midrule`, no
landscape; rules are `\\hline`, and text columns are `p{}` with
`\\raggedright\\arraybackslash`. A table that needed a package the document does
not load would not compile, and would be discovered late.

Written to `docs/tables/` rather than `thesis/tables/` because the thesis text is
not in this repository. When it arrives, `--out` is the only thing that changes.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from linalg_rag.manifest import MANIFEST_FILENAME  # noqa: E402

EXPERIMENT_ID = "corpus_stats"

#: Packages the thesis does not load. Emitting a command from one of these
#: produces a table that fails to compile in the document it was written for.
FORBIDDEN_COMMANDS = ("\\toprule", "\\midrule", "\\bottomrule", "\\begin{landscape}")


class TableError(RuntimeError):
    """A table could not be built from the run."""


REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from linalg_rag.evaluation.aggregation import CorrectnessRecord  # noqa: E402
from linalg_rag.evaluation.agreement import (  # noqa: E402
    DERIVATION_OUTCOMES,
    JUDGE_VERDICTS,
    cross_tabulate,
)


def latest_run(results_root: Path) -> Path:
    """The most recent corpus-statistics run directory.

    Chosen by modification time rather than by name: run ids are content
    hashes, so they carry no order, and inventing one from the hash would be a
    guess about which measurement is current.
    """
    base = results_root / EXPERIMENT_ID
    runs = [path for path in base.glob("*") if (path / "documents.csv").is_file()]
    if not runs:
        raise TableError(
            f"no completed run under {base}. Run scripts/corpus_stats.py first: these "
            "tables are generated from a measurement, never written by hand."
        )
    return max(runs, key=lambda path: path.stat().st_mtime)


def run_id_of(run: Path) -> str:
    """The run id from the run's manifest, falling back to the directory name.

    The manifest is the identity a thesis figure cites, so it is preferred over
    the path, which a copied directory would change.
    """
    manifest = run / "run_manifest.json"
    if manifest.is_file():
        recorded: Any = json.loads(manifest.read_text(encoding="utf-8"))
        return str(recorded.get("run_id", run.name))
    return run.name


def read_rows(run: Path, name: str) -> list[dict[str, str]]:
    path = run / name
    if not path.is_file():
        raise TableError(f"{path} is missing; the run is incomplete")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def escape(text: str) -> str:
    """Make a value safe in a LaTeX cell.

    Underscores are the live hazard here: role names and document ids are full of
    them (`worked_solution`, `gal_libro_esercizi_2011`), and an unescaped one
    starts a subscript and breaks the build.
    """
    for character, replacement in (
        ("\\", "\\textbackslash{}"),
        ("_", "\\_"),
        ("%", "\\%"),
        ("&", "\\&"),
        ("#", "\\#"),
        ("$", "\\$"),
    ):
        text = text.replace(character, replacement)
    return text


def thousands(value: str | int | float) -> str:
    try:
        number = int(str(value))
    except (TypeError, ValueError):
        return escape(str(value))
    return f"{number:,}".replace(",", "\\,")


def percentage(value: str) -> str:
    try:
        return f"{float(value) * 100:.1f}\\%"
    except (TypeError, ValueError):
        return "---"


#: Body rows past which a table is set as a `longtable` instead of a float.
#:
#: A float is one page and LaTeX never breaks it: a taller one is typeset
#: anyway, with a "Float too large" warning, and the rows below the page edge
#: are simply not in the PDF. That happened to all three appendix tables of
#: RQ1 (108, 120 and 152 rows) the first time the thesis was compiled, on
#: 2026-09-14 --- the appendix that exists to show the sweep unselected was
#: printing about a third of it. Thirty rows leave room for a long caption.
FLOAT_MAX_ROWS = 30


def stacked(*lines: str) -> str:
    """A header cell set over several lines, with no package beyond `array`.

    For extracts whose column is a condition of three or four parameters: on
    one line the header, not the figures, sets the column width, and five such
    columns overflowed the text block by 135pt.
    """
    return "\\begin{tabular}[b]{@{}r@{}}" + "\\\\".join(lines) + "\\end{tabular}"


def table(
    *,
    caption: str,
    label: str,
    column_spec: str,
    header: Sequence[str],
    rows: Sequence[Sequence[str]],
    run_id: str,
    note: str | None = None,
    font: str = "\\small",
    column_separation: str | None = None,
    leg: str | None = None,
) -> str:
    """One table, in the preamble the thesis actually loads.

    A `table` float when it fits on a page, a `longtable` when it cannot
    (`FLOAT_MAX_ROWS`). `font` and `column_separation` are for the few tables
    too wide for the text block at the default: both are scoped to the table.
    `leg` names the evaluation set in the list of tables, where three RQ3
    tables with one caption would otherwise be three identical lines.
    """
    caption = captioned(caption, leg)
    if len(rows) > FLOAT_MAX_ROWS:
        return long_table(
            caption=caption,
            label=label,
            column_spec=column_spec,
            header=header,
            rows=rows,
            run_id=run_id,
            note=note,
            font=font,
            column_separation=column_separation,
        )
    lines = [
        *provenance(run_id),
        "\\begin{table}[htbp]",
        "\\centering",
        # The font before the tabular so a wide table fits inside the text block.
        # It sits inside the `table` environment, so the size change is scoped to
        # this float and does not leak into the surrounding text.
        font,
    ]
    if column_separation:
        lines.append(f"\\setlength{{\\tabcolsep}}{{{column_separation}}}")
    lines += [
        caption,
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{column_spec}}}",
        "\\hline",
        " & ".join(header) + " \\\\",
        "\\hline",
    ]
    lines += [" & ".join(row) + " \\\\" for row in rows]
    lines += ["\\hline", "\\end{tabular}"]
    if note:
        lines.append(f"\\\\[2pt]\n\\begin{{minipage}}{{\\textwidth}}{font} {note}\\end{{minipage}}")
    lines.append("\\end{table}")
    return "\n".join(lines) + "\n"


#: How the list of tables names each RQ3 leg.
LEG_TITLES = {"gal": "GAL evaluation set", "umath": "U-MATH", "ugmath": "UGMathBench"}


def first_sentence(caption: str) -> str:
    """The caption up to its first full stop or colon outside a brace group.

    A `3.35` or a `D97--D99)` does not end a sentence; a full stop followed by a
    space or by the end does. A colon does too, because what follows one in
    these captions is the explanation, and the list of tables wants the name.
    """
    depth = 0
    for index, character in enumerate(caption):
        if character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
        elif (
            character in ".:"
            and depth == 0
            and (index + 1 == len(caption) or caption[index + 1] == " ")
        ):
            return caption[:index] + "."
    return caption


def captioned(caption: str, leg: str | None) -> str:
    """`\\caption[short]{long}`: the list of tables gets the first sentence.

    Every generated caption is a paragraph, because the caption is where a table
    says what its figures are not. The list of tables printed those paragraphs
    whole --- ten lines for one entry --- the first time the thesis compiled.
    """
    short = first_sentence(caption)
    if leg is not None:
        short = f"{short.removesuffix('.')} ({LEG_TITLES[leg]})."
    if short == caption:
        return f"\\caption{{{caption}}}"
    return f"\\caption[{{{short}}}]{{{caption}}}"


def provenance(run_id: str) -> list[str]:
    return [
        f"% Generated by scripts/make_tables.py from run {run_id}.",
        "% Do not edit: re-run the script. A hand-edited figure is how 1,797 \\ref,",
        "% 576 exercises and 28 of 33 claim kinds entered this repository.",
    ]


def long_table(
    *,
    caption: str,
    label: str,
    column_spec: str,
    header: Sequence[str],
    rows: Sequence[Sequence[str]],
    run_id: str,
    note: str | None,
    font: str,
    column_separation: str | None,
) -> str:
    """A table that breaks across pages, its header repeated on each.

    The caption is followed by its `\\\\` on a line of its own: a caption line
    ending in `\\\\` would be read as the header row by any reader that takes
    the first such line with an ampersand in it, and captions may carry `\\&`.
    The repeated header is the one row a reader of the body must skip.
    """
    width = len(header)
    head = " & ".join(header) + " \\\\"
    # A group, not an environment: `longtable` is not a float, so nothing else
    # would scope the font and the column separation to this table.
    lines = [*provenance(run_id), "\\begingroup", font, "\\setlength{\\LTcapwidth}{\\textwidth}"]
    if column_separation:
        lines.append(f"\\setlength{{\\tabcolsep}}{{{column_separation}}}")
    lines += [
        f"\\begin{{longtable}}{{{column_spec}}}",
        f"{caption}\\label{{{label}}}",
        "\\\\",
        "\\hline",
        head,
        "\\hline",
        "\\endfirsthead",
        f"\\multicolumn{{{width}}}{{l}}{{\\emph{{Table~\\thetable, continued}}}} \\\\",
        "\\hline",
        head,
        "\\hline",
        "\\endhead",
        "\\hline",
        f"\\multicolumn{{{width}}}{{r}}{{\\emph{{Continued on the next page}}}} \\\\",
        "\\endfoot",
        "\\hline",
        "\\endlastfoot",
    ]
    lines += [" & ".join(row) + " \\\\" for row in rows]
    lines.append("\\end{longtable}")
    if note:
        lines.append(
            f"\\noindent\\begin{{minipage}}{{\\textwidth}}{font} {note}\\end{{minipage}}\\par"
        )
    lines.append("\\endgroup")
    return "\n".join(lines) + "\n"


def documents_table(rows: Sequence[Mapping[str, str]], run_id: str) -> str:
    header = [
        "Document",
        "Characters",
        "Units",
        "Chapters",
        "\\texttt{\\textbackslash{}label}",
        "\\texttt{\\textbackslash{}ref}",
        "Index",
        "Notation",
        "Unmarked",
    ]
    body = [
        [
            escape(row["document_id"]),
            thousands(row["characters"]),
            thousands(row["units"]),
            thousands(row["chapters"]),
            thousands(row["labels"]),
            thousands(row["refs"]),
            thousands(row["index_entries_raw"]),
            percentage(row["notation_density"]),
            percentage(row["unmarked_prose_fraction"]),
        ]
        for row in rows
    ]
    return table(
        caption=(
            "The two GAL sources as the ingestion reads them. "
            "\\emph{Notation} is the fraction of characters inside mathematics; "
            "\\emph{Unmarked} the fraction read as prose, between environments or in "
            "remarks and algorithms. "
            "\\texttt{\\textbackslash{}ref} counts \\texttt{\\textbackslash{}ref} and "
            "\\texttt{\\textbackslash{}pageref} together."
        ),
        label="tab:corpus-documents",
        # `l`, not `p{}`: a document id has no break point, so a paragraph
        # column only let it overflow its own cell. Nine columns at the default
        # size ran 60pt past the text block.
        column_spec="lrrrrrrrr",
        header=header,
        rows=body,
        run_id=run_id,
        font="\\footnotesize",
        column_separation="3pt",
    )


def severance_table(rows: Sequence[Mapping[str, str]], run_id: str) -> str:
    documents = sorted({row["document_id"] for row in rows})
    sizes = sorted({int(row["chunk_size"]) for row in rows})
    by_key = {(row["document_id"], int(row["chunk_size"])): row for row in rows}
    header = ["Chunk size"] + [escape(name) for name in documents]
    body = []
    for size in sizes:
        cells = [thousands(size)]
        for name in documents:
            row = by_key.get((name, size))
            cells.append(percentage(row["fraction_severed"]) if row else "---")
        body.append(cells)
    return table(
        caption=(
            "Structural units severed by a fixed-size cut, before any retrieval. "
            "No overlap is modelled: this is the cost of the cut itself, and overlap "
            "is a parameter of a strategy rather than a property of the corpus."
        ),
        label="tab:corpus-severance",
        column_spec="r" + "r" * len(documents),
        header=header,
        rows=body,
        run_id=run_id,
    )


#: The embedder whose vectors encode no semantics. A row carrying it is refused
#: rather than rendered: its retrieval figures are not reportable under any
#: caveat, and a plumbing smoke run must not be able to produce a thesis table
#: by accident.
STUB_EMBEDDER = "scripted-stub-not-a-model"


#: The query formulation RQ1 reports (D79). The others are runnable and are not
#: this table: `statement_and_topic` is a declared sensitivity condition, and the
#: permuted one is a control. A row carrying neither field is from before the
#: formulation was a parameter and is taken at face value.
REPORTED_FORMULATION = "statement"


def refuse_repeated_runs(root: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Refuse a results root that holds the same condition twice.

    A run id is a fresh uuid, so re-running a sweep leaves the earlier run in
    place beside the new one and `read_rq1` would take the two for distinct
    rows --- printing every figure twice in a table whose columns cannot show
    which run each came from, which is the invisible-parameter defect D81 exists
    for. Refused rather than de-duplicated: two runs of one condition differ in
    commit and in model versions, and silently keeping either would be a
    selection nothing records.
    """
    seen: set[tuple[Any, ...]] = set()
    for row in rows:
        key = (
            row.get("experiment_id"),
            row.get("size"),
            row.get("k"),
            row.get("query_formulation", REPORTED_FORMULATION),
            # An index built on heading-augmented text is a different index, and
            # so is one built by a different retriever: two rows differing in
            # either are conditions and not repeats.
            row.get("context_headers", False),
            row.get("retriever_kind", "exact_numpy"),
        )
        if key in seen:
            raise TableError(
                f"{root} holds two runs of {key[0]} at budget {key[1]}, k={key[2]}. "
                "Re-running a sweep does not replace the earlier run: move the "
                "superseded one out of the results root before building tables."
            )
        seen.add(key)


def read_rq1(root: Path) -> list[dict[str, Any]]:
    """Every RQ1 arm's rows, from `results/rq1/<experiment_id>.json`.

    Refuses a directory holding no arm, and refuses any row produced with the
    scripted stub. Both refusals name the file, because the failure this guards
    against is a table that looks finished and is about nothing.

    **It drops the rows that are not results.** One run scores several query
    formulations against a single index, so a results file holds the reported
    condition, the sensitivity condition and the control together. Only the
    reported one (`REPORTED_FORMULATION`, D79) is tabled, and rows flagged
    `diagnostic_only` --- `statement_and_permuted_topic` mislabels every item on
    purpose --- are dropped: a control that reaches a thesis table has stopped
    being a control. Dropping rather than refusing, because they are a normal part
    of a legitimate file; refusing one made the documented recipe impossible and
    left only a hand-filtered copy in a temp directory. Refusal is reserved for
    what invalidates the whole run, which is what the stub does.
    """
    # Recursive, because each arm writes a manifested run directory
    # (`<experiment_id>/<run_id>/`) rather than a bare file --- and the manifest
    # is skipped by name rather than by shape, so a malformed result file is an
    # error instead of being mistaken for one.
    files = sorted(path for path in root.rglob("*.json") if path.name != MANIFEST_FILENAME)
    if not files:
        raise TableError(f"no RQ1 results under {root}; run scripts/rq1_retrieval.py first")
    rows: list[dict[str, Any]] = []
    for path in files:
        if not (path.parent / MANIFEST_FILENAME).is_file():
            raise TableError(
                f"{path} sits in a directory with no {MANIFEST_FILENAME}: it cannot be "
                "traced to the commit, config and model versions that produced it. "
                "Re-run the arm."
            )
        loaded = json.loads(path.read_text(encoding="utf-8"))
        for row in loaded:
            declared = row.get("embedding_model")
            if declared is None:
                raise TableError(
                    f"{path} declares no embedding_model, so nothing can tell whether "
                    "it came from a real model or from the stub. Re-run the arm."
                )
            if declared == STUB_EMBEDDER:
                raise TableError(
                    f"{path} was produced with the scripted stub, whose vectors encode "
                    "no semantics. No retrieval figure from it is reportable."
                )
            if row.get("diagnostic_only"):
                # DROPPED, not refused, and the difference was found by using it:
                # one run scores the scored formulations and the controls against
                # a single index, so a diagnostic row is a normal part of a
                # legitimate file. Refusing the file made the documented recipe
                # --- generate the table from `results/` --- impossible, leaving
                # only a hand-filtered copy in a temp directory, which is the
                # unrepeatable step this whole script exists to remove.
                #
                # The stub refusal above stays a refusal because it means the
                # opposite: the run itself is worthless. Here the row is labelled,
                # so dropping it is not silent.
                continue
            rows.append(row)
    reported = [
        row
        for row in rows
        if row.get("query_formulation", REPORTED_FORMULATION) == REPORTED_FORMULATION
    ]
    if not reported:
        raise TableError(
            f"no rows under {root} use the reported query formulation "
            f"{REPORTED_FORMULATION!r} (D79); the run scored only sensitivity conditions."
        )
    # ONE EMBEDDER PER TABLE. RQ1's third clause is answered by re-running every
    # arm under a second model (D87), and both sweeps write under `results/rq1/`.
    # The table shows arm, budget and cut-off --- not the model --- so a root
    # holding two would print every row twice, differing in a parameter the
    # reader cannot see. That is the defect this file already refuses for the
    # chunk budget and the query formulation, on the third axis D81 names.
    # A lexical arm declares `none (bm25)` rather than an encoder (D97): it is a
    # row with no embedder, not a row from a second one, so it does not make the
    # root a two-model root.
    models = sorted(
        {
            str(row.get("embedding_model"))
            for row in reported
            if not str(row.get("embedding_model")).startswith("none (")
        }
    )
    if len(models) > 1:
        raise TableError(
            f"{root} holds rows from more than one embedding model ({models}). RQ1's "
            "ranking survives the change and its ratios do not (D81), so one table "
            "cannot carry both. Point --rq1-root at one sweep."
        )
    refuse_repeated_runs(root, reported)
    return reported


def rq1_tables(
    root: Path | None,
    downstream_root: Path | None,
    control_root: Path | None = None,
    embedder_root: Path | None = None,
    conditional_root: Path | None = None,
) -> dict[str, str] | None:
    """RQ1's two tables, or ``None`` having said which root refused and why.

    Both halves are stamped with `rq1_run_id` of their own root rather than with
    the corpus-statistics run: the id is what a thesis figure is traced by, and
    for months this table carried the id of the run that counted characters in
    the two books.
    """
    built: dict[str, str] = {}
    # Annotato, perche' una lambda senza tipo non e' chiamabile in modalita'
    # strict --- lo stesso inciampo che `rq3_tables` aveva e che e' stato chiuso
    # allo stesso modo.
    plan: tuple[tuple[str, Path | None, str, Callable[[Path], str]], ...] = (
        ("--rq1-root", root, "rq1_retrieval.tex", lambda p: rq1_table(read_rq1(p), rq1_run_id(p))),
        (
            "--rq1-downstream-root",
            downstream_root,
            "rq1_downstream.tex",
            lambda p: rq1_downstream_table(read_rq1_downstream(p), rq1_run_id(p)),
        ),
        (
            "--rq1-root",
            root,
            "rq1_retrieval_extract.tex",
            lambda p: rq1_retrieval_extract_table(read_rq1(p), rq1_run_id(p)),
        ),
        (
            "--rq1-downstream-root with --rq1-control-root",
            downstream_root if control_root is not None else None,
            "rq1_downstream_extract.tex",
            lambda p: rq1_downstream_extract_table(
                read_rq1_downstream(p),
                read_rq1_control(control_root) if control_root is not None else [],
                rq1_run_id(p),
            ),
        ),
        # The second encoder's sweep, in a root of its own: `read_rq1` refuses a
        # root holding two encoders, so the only way to table RQ1's third clause
        # is a second root and a second table (D87). Same builder, own label.
        (
            "--rq1-embedder-root",
            embedder_root,
            "rq1_embedder.tex",
            lambda p: rq1_table(read_rq1(p), rq1_run_id(p), label="tab:rq1-embedder"),
        ),
        (
            "--rq1-conditional-root",
            conditional_root,
            "rq1_downstream_conditional.tex",
            lambda p: rq1_conditional_table(read_rq1_conditional(p), conditional_run_id(p)),
        ),
    )
    for flag, root_path, name, build in plan:
        if root_path is None:
            continue
        try:
            built[name] = build(root_path)
        except TableError as exc:
            print(f"{flag}: {exc}", file=sys.stderr)
            return None
    return built


def read_rq1_conditional(root: Path) -> list[dict[str, Any]]:
    """D101's per-arm counts, from exactly one run of the conditional join.

    Exactly one, for the reason the control must be one run: two joins would be
    two answers, and choosing between them is a selection no table can declare.
    """
    found = sorted(root.rglob("conditional.json"))
    if len(found) != 1:
        raise TableError(f"{root} holds {len(found)} conditional joins; point at exactly one")
    if not (found[0].parent / MANIFEST_FILENAME).is_file():
        raise TableError(f"{found[0]} sits in a directory with no {MANIFEST_FILENAME}")
    arms = json.loads(found[0].read_text(encoding="utf-8")).get("arms") or []
    if not arms:
        raise TableError(f"{found[0]} carries no arm")
    return list(arms)


def conditional_run_id(root: Path) -> str:
    """The join's own run id, from the manifest beside its `conditional.json`.

    Not `rq1_run_id`, which looks two levels down because an arm writes
    `<experiment>/<run>/`: the join is one run of its own and sits one level down.
    """
    found = sorted(root.rglob("conditional.json"))
    if len(found) != 1:
        raise TableError(f"{root} holds {len(found)} conditional joins; point at exactly one")
    manifest = found[0].parent / MANIFEST_FILENAME
    if not manifest.is_file():
        raise TableError(f"{found[0]} sits in a directory with no {MANIFEST_FILENAME}")
    return str(json.loads(manifest.read_text(encoding="utf-8")).get("run_id"))


def rq1_conditional_table(arms: Sequence[Mapping[str, Any]], run_id: str) -> str:
    """Inside the reformulated cell: items retrieval hit, items it missed (D101).

    The judge on the fully-verifiable stratum, the crossing D95 chose for its
    denominators. The control column is the decisive one: the SAME split applied
    to the arm that retrieved nothing. A gap that appears there too is item
    difficulty, not retrieved context.
    """

    def accuracy(cells: Sequence[Mapping[str, Any]] | None, hit: bool) -> tuple[float, int] | None:
        for cell in cells or ():
            if (cell["stratum"], cell["instrument"], cell["hit"]) == (
                "fully_verifiable",
                "llm_judge",
                hit,
            ):
                decided = int(cell["correct"]) + int(cell["incorrect"])
                return (int(cell["correct"]) / decided, decided) if decided else None
        return None

    body = []
    for arm in arms:
        hit, miss = accuracy(arm["cells"], True), accuracy(arm["cells"], False)
        c_hit, c_miss = (
            accuracy(arm.get("control_cells"), True),
            accuracy(arm.get("control_cells"), False),
        )
        if hit is None or miss is None:
            raise TableError(f"{arm['arm']} has no decided judge item on one side of the split")
        body.append(
            [
                escape(str(arm["arm"]).replace("_", " ")),
                f"{hit[0]:.3f}",
                thousands(hit[1]),
                f"{miss[0]:.3f}",
                thousands(miss[1]),
                f"{hit[0] - miss[0]:+.3f}",
                "---" if c_hit is None or c_miss is None else f"{c_hit[0] - c_miss[0]:+.3f}",
            ]
        )
    return table(
        caption=(
            "Inside the reformulated-query cell (budget 2\\,048, $k$=20, ceiling 28\\,000): "
            "validator accuracy on the fully verifiable stratum for the items whose retrieval "
            "surfaced at least one relevant unit (\\emph{Hit}) and for those it missed "
            "(\\emph{Miss}), with the items decided on each side. \\emph{Gap} is the "
            "difference. \\emph{Control gap} splits the arm that retrieves nothing by the "
            "same labels: a gap that appears there too belongs to the items, not to the "
            "retrieved context (D101). A diagnosis of the null in the downstream table, "
            "not a second verdict on it."
        ),
        label="tab:rq1-downstream-conditional",
        column_spec="lrrrrrr",
        # Two decided columns need two names: a checker addressing a cell by its
        # header slug would otherwise read the first for both.
        header=["Arm", "Hit", "Hit dec.", "Miss", "Miss dec.", "Gap", "Control gap"],
        rows=body,
        run_id=run_id,
    )


#: The query formulations retrieval v2 reports (D97--D99). The chapter-topic
#: formulations RQ1 ran as sensitivity and diagnostic conditions are left out:
#: they answer RQ1's question about the query, and v2 re-ran them only because
#: the sweep scores every formulation against one index.
V2_FORMULATIONS = (
    "statement",
    "reformulated",
    "statement_and_reformulated",
    "permuted_reformulated",
)

#: What each v2 condition is, in the order a reader should meet it: the
#: reference first, the index-side levers next, the query-side ones last, and the
#: control after the condition it controls.
V2_CONDITIONS: tuple[tuple[str, str, str], ...] = (
    ("query", "statement", "statement (reference)"),
    ("headers", "statement", "headings in embedded text"),
    ("bm25", "statement", "BM25 alone"),
    ("hybrid", "statement", "dense + BM25 (RRF)"),
    ("hybrid_headers", "statement", "RRF + headings"),
    ("query", "reformulated", "reformulated query"),
    ("query", "statement_and_reformulated", "reformulated query + statement"),
    ("query", "permuted_reformulated", "another item's query (control)"),
)

V2_ARMS = ("baseline_fixed", "unit_atomic", "unit_couples", "unit_overflow")


def v2_arm_and_lever(experiment_id: str) -> tuple[str, str]:
    """``retrieval_v2_<lever>_<arm>`` split into its chunker and its lever."""
    body = experiment_id.removeprefix("retrieval_v2_")
    for arm in V2_ARMS:
        if body.endswith("_" + arm):
            return arm, body.removesuffix("_" + arm)
    raise TableError(f"{experiment_id} names no known chunking arm")


def v2_condition(row: Mapping[str, Any]) -> str:
    _, lever = v2_arm_and_lever(str(row["experiment_id"]))
    formulation = str(row.get("query_formulation", "statement"))
    for known_lever, known_formulation, label in V2_CONDITIONS:
        if (lever, formulation) == (known_lever, known_formulation):
            return label
    raise TableError(f"no v2 condition for lever {lever!r} with query {formulation!r}")


def read_retrieval_v2(root: Path) -> list[dict[str, Any]]:
    """Every retrieval-v2 row worth tabling, from `results/retrieval_v2/`.

    The same refusals as `read_rq1` --- a result outside a manifested run, a
    stub embedder, two runs of one condition, two encoders --- because the same
    defects would produce the same false table. A lexical arm has no encoder and
    says so (`none (bm25)`), and does not make the root a two-encoder root.
    """
    files = sorted(path for path in root.rglob("*.json") if path.name != MANIFEST_FILENAME)
    rows: list[dict[str, Any]] = []
    for path in files:
        if not (path.parent / MANIFEST_FILENAME).is_file():
            raise TableError(f"{path} sits in a directory with no {MANIFEST_FILENAME}")
        for row in json.loads(path.read_text(encoding="utf-8")):
            if row.get("embedding_model") == STUB_EMBEDDER:
                raise TableError(f"{path} was produced with the scripted stub")
            if row.get("query_formulation", "statement") in V2_FORMULATIONS:
                rows.append(row)
    if not rows:
        raise TableError(f"no retrieval-v2 results under {root}")
    models = sorted(
        {
            str(row.get("embedding_model"))
            for row in rows
            if not str(row.get("embedding_model")).startswith("none (")
        }
    )
    if len(models) > 1:
        raise TableError(f"{root} holds rows from more than one embedding model ({models})")
    refuse_repeated_runs(root, rows)
    return rows


#: The cells the full v2 table carries. The two budgets the downstream half ran
#: at and three cut-offs spanning the sweep --- declared, because a 552-row table
#: is no more readable than none, and choosing after the fact is not allowed.
V2_TABLE_BUDGETS = (1024, 2048)
V2_TABLE_CUT_OFFS = (5, 20, 50)


def retrieval_v2_table(rows: Sequence[Mapping[str, Any]], run_id: str) -> str:
    """Retrieval v2 in full: every arm and condition, at the declared cells."""

    def number(value: Any) -> str:
        return "---" if value is None else f"{float(value):.3f}"

    order = {label: index for index, (_, _, label) in enumerate(V2_CONDITIONS)}
    kept = [
        row
        for row in rows
        if int(row.get("size") or 0) in V2_TABLE_BUDGETS and int(row["k"]) in V2_TABLE_CUT_OFFS
    ]
    ordered = sorted(
        kept,
        key=lambda row: (
            V2_ARMS.index(v2_arm_and_lever(str(row["experiment_id"]))[0]),
            order[v2_condition(row)],
            int(row["size"]),
            int(row["k"]),
        ),
    )
    body = [
        [
            escape(v2_arm_and_lever(str(row["experiment_id"]))[0].replace("_", " ")),
            escape(v2_condition(row)),
            thousands(row["size"]),
            thousands(row["k"]),
            number(row["unit_recall"]),
            number(row.get("unit_hit_rate")),
        ]
        for row in ordered
    ]
    return table(
        caption=(
            "Retrieval v2 in full. Each chunking arm under each condition, at "
            "chunk budgets of 1\\,024 and 2\\,048 characters and cut-offs of 5, 20 and 50, "
            "under BAAI/bge-m3 except the BM25 condition, which uses no encoder. Every "
            "condition differs from the reference in one declared parameter, or combines two "
            "that are also shown alone. \\emph{Hit} is "
            "the share of items for which at least one relevant unit was surfaced (D96). "
            "The control hands each item another item's reformulated query."
        ),
        label="tab:retrieval-v2",
        column_spec="llrrrr",
        header=["Arm", "Condition", "Budget", "$k$", "Unit rec.", "Hit"],
        rows=body,
        run_id=run_id,
    )


def retrieval_v2_extract_table(rows: Sequence[Mapping[str, Any]], run_id: str) -> str:
    """The chapter's v2 table: every condition on fixed size at 2,048 characters.

    Fixed size because it is the one chunker every v2 lever was built on, so it
    is the only arm on which all eight conditions can be read side by side; 2,048
    because it is the budget of every downstream cell that used these queries.
    """
    wanted: dict[str, dict[int, Mapping[str, Any]]] = {label: {} for (_, _, label) in V2_CONDITIONS}
    for row in rows:
        arm, _ = v2_arm_and_lever(str(row["experiment_id"]))
        if arm != "baseline_fixed" or int(row.get("size") or 0) != 2048:
            continue
        if int(row["k"]) not in (5, 20):
            continue
        wanted[v2_condition(row)][int(row["k"])] = row

    def cell(label: str, k: int, field: str) -> str:
        row = wanted.get(label, {}).get(k)
        if row is None or row.get(field) is None:
            return "---"
        return f"{float(row[field]):.3f}"

    body = [
        [
            escape(label),
            cell(label, 5, "unit_hit_rate"),
            cell(label, 5, "unit_recall"),
            cell(label, 20, "unit_hit_rate"),
            cell(label, 20, "unit_recall"),
        ]
        for (_, _, label) in V2_CONDITIONS
    ]
    return table(
        caption=(
            "What moves the retrieval level, on fixed-size chunking at 2\\,048 characters. "
            "An extract of the complete table, versioned in the repository: "
            "fixed size because every "
            "v2 lever was built on it, so it is the only arm on which all conditions can "
            "be read side by side, and 2\\,048 because it is the budget of the downstream "
            "cells that used these queries. \\emph{Hit} is the share of items with at least "
            "one relevant unit surfaced; \\emph{Unit rec.} the share of needed units."
        ),
        label="tab:retrieval-v2-extract",
        column_spec="lrrrr",
        header=[
            "Condition",
            "Hit, $k$=5",
            "Unit rec., $k$=5",
            "Hit, $k$=20",
            "Unit rec., $k$=20",
        ],
        rows=body,
        run_id=run_id,
    )


def retrieval_v2_tables(root: Path | None) -> dict[str, str] | None:
    """Retrieval v2's two tables, or ``None`` having said why they were refused."""
    if root is None:
        return {}
    try:
        rows = read_retrieval_v2(root)
        run_id = rq1_run_id(root)
        return {
            "retrieval_v2.tex": retrieval_v2_table(rows, run_id),
            "retrieval_v2_extract.tex": retrieval_v2_extract_table(rows, run_id),
        }
    except TableError as exc:
        print(f"--retrieval-v2-root: {exc}", file=sys.stderr)
        return None


def rq1_tables_from(args: argparse.Namespace) -> dict[str, str] | None:
    """`rq1_tables` with its five roots read off the command line."""
    return rq1_tables(
        args.rq1_root,
        args.rq1_downstream_root,
        args.rq1_control_root,
        args.rq1_embedder_root,
        args.rq1_conditional_root,
    )


def read_rq1_downstream(root: Path) -> list[dict[str, Any]]:
    """RQ1's downstream cells, one per (arm, budget, stratum, instrument).

    Refuses a `limited` run for the reason `read_rq1` refuses the stub: it exists
    to exercise the chain end to end, and no figure from it is reportable.
    """
    cells: list[dict[str, Any]] = []
    for path in sorted(root.rglob("correctness_downstream.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        # The downstream runner also runs other questions' arms --- RQ2's control
        # and RQ5's retrieval arms live under the same root --- and they are not
        # RQ1's cells. Only RQ1's own experiment ids are read.
        if not str(payload.get("arm", "")).startswith("rq1_downstream_"):
            continue
        if payload.get("limited"):
            raise TableError(
                f"{path} is a limited run: it exercises the chain and measures nothing. "
                "Point --rq1-downstream-root at a directory of full passes."
            )
        for row in payload.get("report") or ():
            cells.append(
                dict(row)
                | {
                    "arm": str(payload["arm"]).removeprefix("rq1_downstream_"),
                    "size": payload.get("size"),
                    "k": payload.get("k"),
                    # A condition parameter beside budget and `k` (D95). Absent in
                    # every pass before 2026-09-11, all of which ran at 8,000 and
                    # say so in their manifest notes.
                    "context_characters": payload.get(
                        "context_characters", LEGACY_CONTEXT_CHARACTERS
                    ),
                    # A FOURTH condition parameter (D100): the same budget,
                    # cut-off and ceiling were run twice, once retrieving with
                    # the statement and once with the reformulated query, and
                    # without this the two would share a column. Absent means
                    # the statement, which every pass before 2026-09-13 used.
                    "query_formulation": payload.get("query_formulation", "statement"),
                }
            )
    if not cells:
        raise TableError(f"no downstream results under {root}; run scripts/rq1_downstream.py")
    return cells


#: The validator is what the text calls the LLM judge of correctness; the instrument
#: keeps its code name, `llm_judge`, everywhere but on the page.
INSTRUMENT_NAMES = {"llm_judge": "validator"}


def rq1_downstream_table(cells: Sequence[Mapping[str, Any]], run_id: str) -> str:
    """The second half of RQ1's question, with every denominator visible.

    **The denominators are the table.** The CAS abstains on most GAL items, so an
    accuracy "over decided" can rest on forty items of two hundred; printed bare
    it invites a comparison the sample cannot carry. `Decided` and `Items` are
    therefore columns and not a footnote, and no ratio between arms is computed
    here --- the reader needs the samples in front of them to form one.

    Strata are never merged and neither are instruments (D1): a CAS
    certification and a judge's opinion answer different questions.
    """

    def number(value: Any) -> str:
        return "---" if value is None else f"{float(value):.3f}"

    ordered = sorted(
        cells,
        key=lambda c: (
            str(c["stratum"]),
            str(c["instrument"]),
            int(c.get("size") or 0),
            int(c.get("k") or 0),
            int(c.get("context_characters") or 0),
            str(c.get("query_formulation", "statement")),
            str(c["arm"]),
        ),
    )
    body = [
        [
            escape(str(cell["stratum"]).replace("_", " ")),
            escape(INSTRUMENT_NAMES.get(str(cell["instrument"]), str(cell["instrument"]))),
            escape(str(cell["arm"]).replace("_", " ")),
            thousands(cell["size"]) if cell.get("size") is not None else "---",
            thousands(cell["k"]) if cell.get("k") is not None else "---",
            thousands(cell["context_characters"])
            if cell.get("context_characters") is not None
            else "---",
            escape(str(cell.get("query_formulation", "statement")).replace("_", " ")),
            number(cell.get("accuracy_over_decided")),
            thousands(int(cell["n_correct"]) + int(cell["n_incorrect"])),
            thousands(cell["n_undecided"]),
            thousands(cell["n_items"]),
        ]
        for cell in ordered
    ]
    return table(
        caption=(
            "RQ1 downstream correctness, by stratum, instrument, chunking arm, chunk "
            "budget, retrieval cut-off, context ceiling in characters "
            "(\\emph{Ctx}) and the query the retriever was given (\\emph{Query}), the "
            "four being one condition (D95, D100): the same budget, cut-off and "
            "ceiling were run twice, once searching with the exercise statement and "
            "once with the generator's reformulated query. "
            "\\emph{Accuracy} is over the items the "
            "instrument decided, and \\emph{Decided} is that count: the symbolic "
            "verifier abstains on most items, so a rate here can rest on a fifth of "
            "the stratum and is not comparable across rows without it. Strata and "
            "instruments are reported apart and never merged --- a certification and "
            "a judgement answer different questions. The arm that retrieves nothing "
            "is the comparison these rows are read against, and it is reported with "
            "RQ3, not here."
        ),
        label="tab:rq1-downstream",
        column_spec="llrrrrlrrrr",
        header=[
            "Stratum",
            "Instrument",
            "Arm",
            "Budget",
            "$k$",
            "Ctx",
            "Query",
            "Accuracy",
            "Decided",
            "Undec.",
            "Items",
        ],
        rows=body,
        run_id=run_id,
        # Eleven columns, four of them labels: 159pt past the text block at the
        # default size, still 51pt at \\footnotesize. Wrapping the labels
        # instead would set every one of 120 rows on two lines.
        font="\\scriptsize",
        column_separation="3pt",
        note=(
            "Accuracy over decided; a stratum whose instrument decided nothing shows "
            "\\texttt{---} rather than zero, because nobody was asked."
        ),
    )


#: The ceiling a downstream result file means when it names none: every pass
#: before 2026-09-11 ran under 8,000 characters (D95).
LEGACY_CONTEXT_CHARACTERS = 8000

#: The chapter extracts show these arms and not the two retrieval controls,
#: which discharge confounds of the retrieval comparison rather than answer it.
EXTRACT_ARMS = ("baseline_fixed", "unit_atomic", "unit_couples", "unit_overflow")

#: The two ends of the cut-off sweep. Chosen by a property of the design --- D81
#: found the ratio between arms moves most between them --- and not by which arm
#: leads there, which is the selection that produced "a factor of six" (D95).
EXTRACT_CUT_OFFS = (5, 50)


def _arm_key(row: Mapping[str, Any]) -> str:
    """The arm, whichever sweep's experiment-id prefix the row carries."""
    name = str(row.get("experiment_id", row.get("arm", "")))
    for prefix in ("rq1_chunking_", "rq1_embedder_", "rq1_downstream_"):
        name = name.removeprefix(prefix)
    return name


def rq1_retrieval_extract_table(rows: Sequence[Mapping[str, Any]], run_id: str) -> str:
    """The chapter's retrieval table: four arms, four budgets, two cut-offs.

    An extract of `tab:rq1-retrieval`, which stays whole in the appendix. The
    rule is declared in the caption because an extract chosen after seeing the
    numbers is how a single cell became RQ1's headline (D81, D95).
    """
    kept = [
        row for row in rows if _arm_key(row) in EXTRACT_ARMS and int(row["k"]) in EXTRACT_CUT_OFFS
    ]
    if not kept:
        raise TableError("no row of the four arms at the extract cut-offs")
    model = str(kept[0].get("embedding_model", "an unnamed model"))
    budgets = sorted({int(row["size"]) for row in kept})
    columns = [(budget, k) for budget in budgets for k in EXTRACT_CUT_OFFS]  # the rows
    value = {
        (_arm_key(row), int(row["size"]), int(row["k"])): (
            row["unit_recall"],
            row.get("unit_hit_rate"),
        )
        for row in kept
    }

    def cell(arm: str, budget: int, k: int) -> str:
        found = value.get((arm, budget, k))
        if found is None or found[0] is None:
            return "---"
        recall, hit = found
        shown = f"{float(recall):.3f}"
        return shown if hit is None else f"{shown} ({float(hit):.2f})"

    # One row per (budget, cut-off) and one column per arm. With the arms as
    # rows the eight conditions were eight columns of "0.009 (0.03)", 170pt
    # wider than the text block; four arms fit where eight conditions do not.
    body = [
        [thousands(budget), thousands(k), *(cell(arm, budget, k) for arm in EXTRACT_ARMS)]
        for budget, k in columns
    ]
    return table(
        caption=(
            f"Unit recall of RQ1's four chunking arms under {escape(model)}, at each chunk "
            "budget and at the two ends of the cut-off sweep. An extract of "
            "the complete table in the repository, which reports every cut-off and the "
            "two controls. The two cut-offs are chosen because the ratio between arms moves "
            "most between them, not because of which arm leads at either; showing both "
            "keeps a single cell from standing for the result. Each cell gives the mean "
            "unit recall and, in parentheses, the share of items where at least one "
            "relevant unit was surfaced (D96); the two differ because an item judges "
            "3.35 relevant units on average. Each row is a chunk budget in characters "
            "and a cut-off; each column an arm."
        ),
        label="tab:rq1-retrieval-extract",
        column_spec="rr" + "r" * len(EXTRACT_ARMS),
        header=["Budget", "$k$", *(escape(arm.replace("_", " ")) for arm in EXTRACT_ARMS)],
        rows=body,
        run_id=run_id,
    )


def read_rq1_control(root: Path) -> list[dict[str, Any]]:
    """The no-retrieval arm's correctness rows, from RQ3's GAL run (D83).

    Exactly one run: two would be two controls, and choosing between them would
    be a selection the table cannot declare.
    """
    reports = [
        path
        for path in sorted(root.rglob("correctness_gal.json"))
        if json.loads(path.read_text(encoding="utf-8")).get("report")
    ]
    if len(reports) != 1:
        raise TableError(
            f"{root} holds {len(reports)} GAL correctness reports; the no-retrieval "
            "control must be exactly one run"
        )
    return list(json.loads(reports[0].read_text(encoding="utf-8"))["report"])


def rq1_downstream_extract_table(
    cells: Sequence[Mapping[str, Any]],
    control: Sequence[Mapping[str, Any]],
    run_id: str,
) -> str:
    """The chapter's downstream table: the judge on the fully-verifiable stratum.

    The only crossing with enough decided items to carry a comparison, which is a
    fact about denominators and not about the direction of the numbers (D95).
    Each figure carries its decided count, and the no-retrieval arm is a row.
    """
    stratum, instrument = "fully_verifiable", "llm_judge"
    kept = [
        c
        for c in cells
        if c["stratum"] == stratum and c["instrument"] == instrument and c["arm"] in EXTRACT_ARMS
    ]
    if not kept:
        raise TableError("no downstream cell for the judge on the fully-verifiable stratum")
    conditions = sorted(
        {
            (
                int(c["size"]),
                int(c["k"]),
                int(c["context_characters"]),
                str(c.get("query_formulation", "statement")),
            )
            for c in kept
        },
        # The statement column first within a cell: it is the condition the
        # reformulated one is read against, and a reader meets the reference
        # before the variant.
        key=lambda where: (where[0], where[1], where[2], where[3] != "statement"),
    )
    baseline = [c for c in control if c["stratum"] == stratum and c["instrument"] == instrument]
    if len(baseline) != 1:
        raise TableError("the no-retrieval control has no single judge row on that stratum")

    def show(row: Mapping[str, Any] | None) -> str:
        if row is None or row.get("accuracy_over_decided") is None:
            return "---"
        decided = int(row["n_correct"]) + int(row["n_incorrect"])
        return f"{float(row['accuracy_over_decided']):.3f} ({decided})"

    lookup = {
        (
            str(c["arm"]),
            int(c["size"]),
            int(c["k"]),
            int(c["context_characters"]),
            str(c.get("query_formulation", "statement")),
        ): c
        for c in kept
    }
    body = [["no retrieval", *(show(baseline[0]) for _ in conditions)]]
    body += [
        [
            escape(arm.replace("_", " ")),
            *(show(lookup.get((arm, size, k, ctx, query))) for size, k, ctx, query in conditions),
        ]
        for arm in EXTRACT_ARMS
    ]
    return table(
        caption=(
            "RQ1 downstream correctness judged on the fully verifiable stratum, per "
            "chunking arm and per condition (chunk budget, retrieval cut-off, context "
            "ceiling in characters). Parentheses give the items the validator decided. An "
            "extract of the complete table in the repository: this crossing is shown because "
            "it is the only one with enough decided items to carry a comparison --- the "
            "symbolic verifier decides about a quarter as many --- not because of the "
            "direction of its figures. The no-retrieval row is RQ3's GAL run, the same "
            "in every column. A column marked \\emph{ref.} was retrieved with the "
            "generator's reformulated query instead of the exercise statement (D100); "
            "the others with the statement. Each column is headed by its budget, its "
            "cut-off and its ceiling, one per line."
        ),
        label="tab:rq1-downstream-extract",
        column_spec="l" + "r" * len(conditions),
        header=[
            "Arm",
            *(
                stacked(
                    thousands(size),
                    f"$k$={k}",
                    thousands(ctx),
                    *(() if query == "statement" else ("ref.",)),
                )
                for size, k, ctx, query in conditions
            ),
        ],
        rows=body,
        run_id=run_id,
    )


def rq1_run_id(root: Path) -> str:
    """The runs that measured RQ1, named from their own manifests.

    **Not the corpus-statistics run.** Every table here used to be stamped with
    `run_id_of(latest_run(...))`, which is the id of the run that counted
    characters in the two books --- so `rq1_retrieval.tex` carried
    `corpus_stats-...` in the line that this script's own docstring calls "what
    makes a figure in the thesis traceable to the run that measured it". For that
    table it was false: a reader following the id landed on a measurement of the
    corpus, not of the retriever.

    One id per arm, so the stamp is a list. Sorted, because the set of arms is
    what identifies the sweep and the order they were read in is not.
    """
    ids = sorted(
        {
            str(json.loads((path / MANIFEST_FILENAME).read_text(encoding="utf-8")).get("run_id"))
            for path in root.glob("*/*")
            if (path / MANIFEST_FILENAME).is_file()
        }
    )
    if not ids:
        raise TableError(f"no manifested run under {root}; a table needs its provenance")
    return ", ".join(ids)


def arm_label(row: Mapping[str, Any]) -> str:
    """A name that distinguishes the arms, which `strategy` alone does not.

    Two arms share `fixed_size` --- the baseline and its no-overlap control ---
    and two share `unit_atomic`, the arm and its fill-matched control. A table
    keyed on the strategy printed four rows called "fixed size" and "unit
    atomic", telling a reader nothing about which was which. The experiment id is
    what separates them, and it is the name the config file carries.
    """
    # Both sweeps name their arms the same way after the prefix, and the encoder
    # is in each table's caption, so the prefix is noise in a row label.
    name = str(row["experiment_id"]).removeprefix("rq1_chunking_").removeprefix("rq1_embedder_")
    return name.replace("_", " ")


def rq1_table(
    rows: Sequence[Mapping[str, Any]], run_id: str, *, label: str = "tab:rq1-retrieval"
) -> str:
    """The comparison RQ1 exists to make: every arm, at every cut-off.

    **Two columns carry the whole argument.** `Ceiling` is printed beside unit
    recall because a rate without its ceiling is not interpretable --- the first
    RQ1 run ever made reported 0.089 against a ceiling of 0.718, which read as a
    statement about the retriever and was a statement about a filter. `Chars@k`
    is printed because at a fixed cut-off the text handed to the reader scales
    with the chunk budget, so an arm with shorter chunks is scored on less
    material; the arms are comparable down this column, not across a row.

    **The budget is a column, not a caption.** RQ1 sweeps four of them, and the
    ratio between two arms moves with the budget *and* with the cut-off: on the
    same arm it runs 5.8x at 1,024/k=5 and 1.3x at 1,024/k=50 (D81). A table
    keyed on arm and $k$ alone would print four rows per arm that differ in a
    parameter the reader cannot see, and the reader would take them for repeats.
    """

    def number(value: Any, digits: int = 3) -> str:
        return "---" if value is None else f"{float(value):.{digits}f}"

    # One value by construction: `read_rq1` refuses a root holding two.
    model = str(rows[0].get("embedding_model", "an unnamed model"))
    ordered = sorted(
        rows, key=lambda row: (arm_label(row), int(row.get("size") or 0), int(row["k"]))
    )
    body = [
        [
            escape(arm_label(row)),
            thousands(row["size"]) if row.get("size") is not None else "---",
            thousands(row["k"]),
            thousands(row["chunks_indexed"]),
            thousands(round(float(row["mean_retrieved_characters"])))
            if row.get("mean_retrieved_characters") is not None
            else "---",
            number(row["ceiling_unit_recall"]),
            number(row["unit_recall"]),
            # Absent from every sweep run before 2026-09-12, and "---" there
            # rather than 0: a run that never computed the figure has not
            # measured a miss (D96).
            number(row.get("unit_hit_rate")),
            number(row["chunk_recall"]),
            number(row["ndcg"]),
            number(row["precision"]),
        ]
        for row in ordered
    ]
    judged = sorted({int(row["n_judged"]) for row in rows})
    return table(
        caption=(
            f"RQ1 retrieval under {escape(model)}, by chunking arm, chunk budget and "
            "cut-off. The model is named because RQ1's ranking survives a change of "
            "embedder while its ratios do not, so a figure without it describes one "
            "cell of a three-parameter surface. Every row "
            "was produced with the query held to the problem statement, which is "
            "the formulation RQ1 reports; the item's chapter label is a declared "
            "sensitivity condition and is not in this table. Unit recall is the "
            "primary figure: it counts relevant units surfaced and does not move "
            "when fragmentation does. \\emph{Hit} is the share of items where at least one "
            "relevant unit was surfaced, and it is printed beside the recall because "
            "this corpus judges 3.35 relevant units per item: an item handed one of "
            "three scores 0.33 on recall and 1 on hit, and neither figure alone says "
            "which happened. Chunk recall is beside it because it is what "
            "the standard metric computes, and it falls as the budget falls for a "
            "reason unrelated to retrieval. Chars@k is the mean text volume each "
            "figure was computed on: the arms are comparable at equal volume, not "
            "at equal $k$, and no ratio between two arms is meaningful without "
            "both the budget and the cut-off it was taken at."
        ),
        label=label,
        # The arm wraps: the two controls' names are the widest cells in the
        # table, and on one line they pushed it 22pt past the text block.
        column_spec=">{\\raggedright\\arraybackslash}p{2.6cm}rrrrrrrrrr",
        header=[
            "Arm",
            "Budget",
            "$k$",
            "Chunks",
            "Chars@$k$",
            "Ceiling",
            "Unit rec.",
            "Hit",
            "Chunk rec.",
            "nDCG",
            "Prec.",
        ],
        rows=body,
        run_id=run_id,
        # Eleven columns: at the default size and separation it overflowed the
        # text block by 127pt when first compiled, and by 22pt at this size.
        font="\\footnotesize",
        column_separation="3pt",
        note=(
            "Scored over "
            + ", ".join(str(n) for n in judged)
            + " judged items against the exercise book author's own citations, "
            "which is a proxy for relevance and not relevance: a result the author "
            "used without labelling is absent. The ceiling is the best unit recall "
            "the index could give at all, and is 1.000 only when every judged unit "
            "is reachable in every arm."
        ),
    )


def benchmark_table(rows: Sequence[Mapping[str, str]], run_id: str) -> str:
    """UGMathBench's declared answer types, which decide what the CAS may see."""
    ugmath = next((row for row in rows if row["dataset"].startswith("ugmath")), None)
    if ugmath is None:
        raise TableError("the run has no UGMathBench row")
    kinds = sorted(
        (
            (key[len("answer_type_") :], int(value))
            for key, value in ugmath.items()
            if key.startswith("answer_type_") and value
        ),
        key=lambda pair: -pair[1],
    )
    total = sum(count for _, count in kinds)
    reach = {
        "NV": "scalar",
        "EX": "scalar",
        "EQ": "relation",
        "OL": "tuple",
        "UOL": "tuple",
        "MCS": "choice",
        "MCM": "choice",
        "TF": "truth",
        "OE": "opaque",
    }
    body = [
        [
            escape(name),
            thousands(count),
            f"{count / total * 100:.1f}\\%",
            escape(reach.get(name, "unrouted")),
        ]
        for name, count in kinds
    ]
    return table(
        caption=(
            "UGMathBench sub-answers by declared type, and the reference kind each is "
            "routed to. Only \\emph{scalar}, \\emph{relation} and \\emph{tuple} reach the "
            "CAS; a choice or a truth value is decidable but not symbolically, and is "
            "reported under its own instrument."
        ),
        label="tab:benchmark-answer-types",
        column_spec="llrl",
        header=["Type", "Sub-answers", "Share", "Routed to"],
        rows=body,
        run_id=run_id,
        note=(
            "\\texttt{'='} and \\texttt{'0'} occur as \\emph{values} of multiple-choice "
            "answers, which is why routing is by declared type and never by inspecting "
            "the value."
        ),
    )


def correctness_table(rows: Sequence[Mapping[str, Any]], run_id: str, leg: str = "umath") -> str:
    """The stratified correctness report of an RQ3 run (D1, D35).

    One row per (stratum, instrument), and **``n_undecided`` beside every
    accuracy**, because the denominator of `StratumSummary.accuracy` excludes
    undecided items. Printing the ratio without the count next to it would hide
    that "the system was wrong" and "the instrument could not tell" were
    separated --- which is the whole reason the split exists.

    There is deliberately no total row: a figure spanning two strata or two
    instruments is what `StratifiedCorrectnessReport` refuses to compute, and a
    table that added one in LaTeX would route around the refusal.
    """
    if not rows:
        raise TableError(
            "the run produced no stratified correctness report. A run with no curated "
            "stratification writes `report: null` and its reason instead (D35); there is "
            "no table to generate from that, and generating one anyway is the failure "
            "mode this script exists to prevent."
        )
    labels = {
        "fully_verifiable": "Fully verifiable",
        "partially_verifiable": "Partially verifiable",
        "not_verifiable": "Not verifiable",
    }
    instruments = {"cas": "CAS", "llm_judge": "Validator", "human": "Human", "exact_match": "Exact"}
    body = [
        [
            escape(labels.get(str(row["stratum"]), str(row["stratum"]))),
            escape(instruments.get(str(row["instrument"]), str(row["instrument"]))),
            thousands(row["n_items"]),
            thousands(row["n_correct"]),
            thousands(row["n_incorrect"]),
            thousands(row["n_undecided"]),
            percentage(row["accuracy_over_decided"]),
        ]
        for row in rows
    ]
    return table(
        caption=(
            "Correctness per verifiability stratum and per instrument. Accuracy is over "
            "\\emph{decided} items only; \\emph{undecided} counts abstentions and errors "
            "and is never folded into the incorrect column. No total is reported: a "
            "certified measurement and a judged one are different measurements and their "
            "mean has no interpretation."
        ),
        label=f"tab:rq3-correctness-{leg}",
        leg=leg,
        column_spec="llrrrrr",
        header=[
            "Stratum",
            "Instrument",
            "Items",
            "Correct",
            "Incorrect",
            "Undecided",
            "Accuracy",
        ],
        rows=body,
        run_id=run_id,
        note=_correctness_note(leg),
    )


#: What the CAS row means, WHICH IS NOT THE SAME ON EVERY LEG.
#:
#: The note exists to stop a reader taking the gap between the two rows for a
#: disagreement rate (D21), and until now it said the same sentence everywhere:
#: *"the CAS row scores the final answer against the benchmark reference"*. On
#: the GAL leg that is false. There is no stored reference --- the exercise
#: book's solutions are authored prose, not a parsed answer field --- so
#: `verify_answer` is never called and an item is correct when the claims of its
#: final step are TRUE, checked against the problem's own objects
#: (`gal_harness`, D15).
#:
#: A generated table carrying a wrong explanation of its own numbers is worse
#: than one carrying none: the sentence is there precisely because the figure is
#: easy to misread, and it was pointing the misreading the wrong way.
_CAS_MEANING: dict[str, str] = {
    "gal": (
        r"The CAS row asks whether the claims of the final step are \emph{true}, checked "
        "against the problem's own objects --- the GAL set stores no reference answer, so "
        "nothing is matched against a stored string"
    ),
    "umath": "The CAS row scores the final answer against the benchmark reference",
    "ugmath": "The CAS row scores the final answer against the benchmark reference",
}


def _correctness_note(leg: str) -> str:
    """The footnote, with the CAS row's meaning taken from the leg."""
    meaning = _CAS_MEANING.get(leg)
    if meaning is None:
        raise TableError(
            f"no CAS-row meaning recorded for leg {leg!r}. What the CAS certifies differs "
            "by leg, so a new one needs its sentence written rather than inheriting "
            "another leg's."
        )
    if leg == "ugmath":
        # This leg runs without a validator by design, so there is no judge row to explain.
        return f"{meaning}; the leg runs without a validator, so there is no validator row."
    return (
        f"{meaning}; the validator row is the validator's verdict on the whole solution. "
        "The two answer different questions, so their difference is not a "
        "disagreement rate."
    )


def agreement_table(records: Sequence[Mapping[str, Any]], run_id: str, leg: str) -> str:
    """The two instruments crossed, per stratum: RQ3's own table.

    `correctness_table` above reports each instrument's **marginal**. RQ3's
    question is in neither marginal --- it asks whether symbolic verification
    catches what LLM validation misses, which is a cell of the *joint*
    distribution.

    Which two columns may be crossed is the difficulty, and `evaluation/agreement.py`
    carries the argument: the CAS row's `correct` scores the final step's claims
    while the judge scores the whole solution (D21), so crossing those two
    reports a designed cell as a disagreement. What is crossed here is the CAS's
    **derivation** outcome against the judge's verdict.

    Four rows per stratum and three columns, never two: collapsing undecided
    into "wrong" is what ABSTAINED exists to prevent (D2). And no total row,
    for the reason `correctness_table` gives --- three strata are three
    measurements (D1), and the module behind this raises rather than add two
    tables.
    """
    if not records:
        raise TableError(
            "the run produced no correctness records, so there is nothing to cross. "
            "A completed RQ3 leg writes one CAS row and one judge row per item."
        )
    parsed = [
        CorrectnessRecord.model_validate({k: (v if v != "" else None) for k, v in row.items()})
        for row in records
    ]
    tables = cross_tabulate(parsed)
    if not sum(table.n_paired for table in tables.values()):
        # Not an empty table: a table of ZEROS, which reads as "perfect
        # agreement, no disagreement anywhere" and means "there is no second
        # instrument". UGMathBench is run without a validator by design (D22),
        # so `ugmath_correctness_records` writes CAS rows only --- and
        # `cross_tabulate` correctly files every item as unpaired rather than
        # raising, because it is a pure function and the refusal belongs here,
        # at the reporting boundary.
        raise TableError(
            "no item carries a verdict from both instruments, so there is no joint "
            "distribution to report --- only a grid of zeros that would read as "
            "agreement. A leg run without a validator produces exactly this shape "
            "(UGMathBench is one), and so does a run whose judge never "
            "answered."
        )
    labels = {
        "fully_verifiable": "Fully verifiable",
        "partially_verifiable": "Partially verifiable",
        "not_verifiable": "Not verifiable",
    }
    body: list[list[str]] = []
    for stratum, cross in tables.items():
        for position, outcome in enumerate(DERIVATION_OUTCOMES):
            body.append(
                [
                    escape(labels.get(stratum.value, stratum.value)) if position == 0 else "",
                    escape(outcome.value.capitalize()),
                    *(thousands(cross.count(outcome, verdict)) for verdict in JUDGE_VERDICTS),
                ]
            )
    unpaired = {s.value: t.n_unpaired for s, t in tables.items() if t.n_unpaired}
    note = (
        "The CAS column is the \\emph{derivation}'s outcome under the worst-outcome rule, "
        "not the final answer's; the validator column is its verdict on the whole solution. "
        "Both concern the same object, which is what makes them comparable --- the "
        "correctness table's two \\emph{correct} columns do not, and are not crossed "
        "anywhere. Undecided is a column of its own and is never folded into unsound. "
        "No total is reported, within a stratum or across them."
    )
    if unpaired:
        listed = ", ".join(f"{escape(labels.get(k, k))}: {v}" for k, v in sorted(unpaired.items()))
        note += (
            " Items outside every cell are counted here instead: those whose solution "
            "stated no formal claim, so the CAS had nothing to check, and those whose "
            f"generation failed, so neither instrument scored them ({listed})."
        )
    return table(
        caption=(
            "Symbolic verification against LLM validation on the same solutions, per "
            "verifiability stratum. The cell the research question concerns is "
            "\\emph{Refuted} against \\emph{Sound}: a derivation containing a claim the "
            "CAS certified as false, which the validator called sound."
        ),
        label=f"tab:rq3-agreement-{leg}",
        leg=leg,
        column_spec="llrrr",
        header=["Stratum", "CAS derivation", "Sound", "Unsound", "Undecided"],
        rows=body,
        run_id=run_id,
        note=note,
    )


def read_correctness(run: Path, benchmark: str) -> tuple[list[dict[str, Any]], str]:
    """Read one benchmark's correctness report, or say why there is none.

    Returns the report rows and the run id recorded in the run's manifest. A
    ``report: null`` payload raises with the run's own stated reason, so the
    refusal a run wrote down is the message a table build fails with rather than
    a generic missing-file error.
    """
    path = run / f"correctness_{benchmark}.json"
    if not path.is_file():
        raise TableError(
            f"{path} is missing. An RQ3 run writes it either way --- with a report or "
            "with the reason there is none --- so its absence means this is not a "
            "completed RQ3 run."
        )
    payload: Any = json.loads(path.read_text(encoding="utf-8"))
    report = payload.get("report")
    if report is None:
        raise TableError(f"{path} carries no report: {payload.get('reason', 'no reason recorded')}")
    return list(report), run_id_of(run)


_DECISION = r"D\d{1,3}"
_DECISION_SEP = r"(?:\s*,\s*|\s+and\s+)"
#: A parenthesis holding only decision identifiers, "(D14)" or "(D50, D128)".
_ONLY_DECISIONS = re.compile(
    r"[ \t]*~?\(\s*" + _DECISION + r"(?:" + _DECISION_SEP + _DECISION + r")*\s*\)"
)
#: Identifiers closing a parenthesis that holds something else: "(Table 3, D12)".
_TRAILING_DECISIONS = re.compile(r"(?:\s*[,;]\s*" + _DECISION + r")+(?=\s*\))")


def strip_decision_ids(text: str) -> str:
    """Drop the decision-record identifiers from everything a table prints.

    The thesis does not carry the record (`docs/DECISIONS.md`), so "(D116)" in a
    caption sends the reader to a file they do not have: the author's choice,
    2026-10-16. Comment lines keep them, and so does everything inside
    `verbatim`, which prints a rubric exactly as the versioned file has it.
    """
    out: list[str] = []
    verbatim = False
    for line in text.splitlines(keepends=True):
        if "\\begin{verbatim}" in line:
            verbatim = True
        if not verbatim and not line.lstrip().startswith("%"):
            line = _TRAILING_DECISIONS.sub("", _ONLY_DECISIONS.sub("", line))
        if "\\end{verbatim}" in line:
            verbatim = False
        out.append(line)
    return "".join(out)


def check_preamble(text: str, name: str) -> None:
    """Refuse a table using a package the thesis does not load."""
    for command in FORBIDDEN_COMMANDS:
        if command in text:
            raise TableError(
                f"{name} uses {command}, which needs a package the thesis preamble does "
                "not load. It would fail to compile in the document it was written for."
            )


def coverage_table(
    results: Sequence[Mapping[str, Any]],
    claims: Sequence[Mapping[str, Any]],
    strata: Mapping[str, str],
    run_id: str,
    leg: str,
) -> str:
    """How much of a solution the CAS reaches, per stratum.

    **The number the correctness table cannot carry.** That table is computed
    over what each instrument *decided*, so it says nothing about how often the
    CAS was asked at all --- and with partial coverage "the CAS did not flag this
    step" and "the CAS never looked at this step" are the same row, while only
    the second is an explanation.

    Three quantities, kept apart deliberately:

    * **covered** --- steps that produced at least one claim. A verdict is
      possible above this line and impossible below it;
    * **decided** --- steps where at least one claim was verified or refuted. An
      abstained step is covered and not decided (D2);
    * **silent** --- items that wrote a solution and formalised nothing. There
      the judge is the only instrument (2.7.3), so they are counted apart rather
      than diluted into a mean.

    No total row, for D1's reason: three strata are three measurements.
    """
    if not results or not claims:
        raise TableError(
            "coverage needs both results_*.csv and claims_*.csv. A run written before "
            "claims were kept (D65) has counts with no evidence behind them, and a "
            "coverage table built from counts alone would state a reach nobody can check."
        )
    # The stratum comes from the correctness table and not from `results_*.csv`:
    # only one leg writes it there, and reading a column that exists on one leg
    # and not another is how this repository lost a whole UGMathBench run (D86).
    stratum_of = strata
    steps: Counter[str] = Counter()
    items: Counter[str] = Counter()
    silent: Counter[str] = Counter()
    covered_steps: dict[str, set[tuple[str, str]]] = defaultdict(set)
    decided_steps: dict[str, set[tuple[str, str]]] = defaultdict(set)
    # Asked of the claim rows rather than of a count column, for the same reason
    # as the stratum above: the column that carries "how many claims" is named
    # differently on each leg, and the rows are the same everywhere.
    with_claims = {str(row["item_id"]) for row in claims}
    unanswered = 0
    for row in results:
        stratum = stratum_of.get(str(row["item_id"]), "")
        if not stratum:
            continue
        written = int(row.get("n_steps") or 0)
        if written == 0:
            # An item the endpoint never answered wrote no solution, so there is
            # no coverage question to ask about it. Counted in `Items` here it
            # would suggest a denominator that produced steps, and dropped
            # silently it would make this table disagree with
            # `scripts/rq3_coverage.py` by three items with nothing saying why.
            # It appears in the correctness table as undecided, which is where a
            # question nobody was asked belongs (D2).
            unanswered += 1
            continue
        items[stratum] += 1
        steps[stratum] += written
        if str(row["item_id"]) not in with_claims:
            silent[stratum] += 1
    for row in claims:
        stratum = stratum_of.get(str(row["item_id"]), "")
        if not stratum:
            continue
        key = (str(row["item_id"]), str(row["step_index"]))
        covered_steps[stratum].add(key)
        if str(row.get("outcome")) in {"verified", "refuted"}:
            decided_steps[stratum].add(key)

    labels = {
        "fully_verifiable": "Fully verifiable",
        "partially_verifiable": "Partially verifiable",
        "not_verifiable": "Not verifiable",
    }
    body = []
    for stratum in ("fully_verifiable", "partially_verifiable", "not_verifiable"):
        if not items.get(stratum):
            continue
        total = steps[stratum]
        covered = len(covered_steps[stratum])
        decided = len(decided_steps[stratum])
        body.append(
            [
                escape(labels[stratum]),
                thousands(items[stratum]),
                thousands(total),
                thousands(covered),
                f"{100 * covered / total:.1f}\\%" if total else "---",
                thousands(decided),
                f"{100 * decided / total:.1f}\\%" if total else "---",
                thousands(silent[stratum]),
            ]
        )
    if not body:
        raise TableError("no stratum carried a step: is this a finished run?")
    return table(
        caption=(
            "How much of each solution the symbolic verifier reaches, per stratum. "
            "\\emph{Covered} steps produced at least one claim; \\emph{decided} steps "
            "produced at least one verdict, so a step whose claims all abstained is "
            "covered and not decided. \\emph{Silent} items wrote a solution and "
            "formalised nothing, and there the validator is the only instrument. No total "
            "is reported: the three strata are three measurements."
        ),
        label=f"tab:rq3-coverage-{leg}",
        leg=leg,
        column_spec="lrrrrrrr",
        header=[
            "Stratum",
            "Items",
            "Steps",
            "Covered",
            "",
            "Decided",
            "",
            "Silent",
        ],
        rows=body,
        run_id=run_id,
        note=(
            "The validator is asked about every step of every item and answers on almost "
            "all of them, so this table has no validator column: it would read close to "
            "100\\% in each row and invite the reading that the two instruments were "
            "compared on the same material. They were not, and "
            "that is the finding."
            + (
                f" {unanswered} item(s) wrote no solution at all and are outside every "
                "row here; they appear in the correctness table as undecided."
                if unanswered
                else ""
            )
        ),
    )


def abstention_table(
    claims: Sequence[Mapping[str, Any]],
    strata: Mapping[str, str],
    run_id: str,
    supported: Callable[[str], bool],
    leg: str,
) -> str:
    """Why the verifier did not decide, per stratum, with one label split in two.

    ``unsupported_claim_kind`` reaches the run's CSV from two different places
    --- a kind with no handler, and a handler declining the *shape* of a claim ---
    and they imply opposite work: the first is removed by widening the grammar
    and the second is untouched by it (D85). ``supported`` answers which, and it
    is asked of the dispatch rather than of the message text.
    """
    if not claims:
        raise TableError("no claims_*.csv: there is nothing to decompose (D65)")
    stratum_of = strata
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for row in claims:
        if str(row.get("outcome")) != "abstained":
            continue
        stratum = stratum_of.get(str(row["item_id"]), "")
        if not stratum:
            continue
        reason = str(row.get("abstention_reason") or "")
        if reason == "unsupported_claim_kind":
            reason = "declined_by_handler" if supported(str(row["kind"])) else "no_handler"
        counts[stratum][reason] += 1

    labels = {
        "fully_verifiable": "Fully verifiable",
        "partially_verifiable": "Partially verifiable",
        "not_verifiable": "Not verifiable",
    }
    columns = ("unparseable", "undecidable", "declined_by_handler", "no_handler")
    headings = {
        "unparseable": "Unparseable",
        "undecidable": "Undecidable",
        "declined_by_handler": "Declined",
        "no_handler": "No handler",
    }
    body = []
    for stratum in ("fully_verifiable", "partially_verifiable", "not_verifiable"):
        # Named apart from the `row` of the loop above, which iterates the run's
        # result rows: reusing it made one name mean a result row and a counter
        # of abstention reasons in one function.
        tally = counts.get(stratum)
        if not tally:
            continue
        body.append(
            [escape(labels[stratum]), *(thousands(tally.get(column, 0)) for column in columns)]
        )
    if not body:
        raise TableError("no stratum carried an abstention")
    return table(
        caption=(
            "Why the symbolic verifier did not decide, per stratum. "
            "\\emph{Declined} and \\emph{no handler} are the two readings of one label "
            "the run records as \\texttt{unsupported\\_claim\\_kind}: a kind the "
            "dispatch decides, refusing the shape of that particular claim, against a "
            "kind it does not implement. Only the second is removed by widening the "
            "grammar."
        ),
        label=f"tab:rq3-abstentions-{leg}",
        leg=leg,
        column_spec="lrrrr",
        header=["Stratum", *(headings[column] for column in columns)],
        rows=body,
        run_id=run_id,
        note=(
            "Abstentions are counted here and never folded into the incorrect column of "
            "the correctness table: the instrument did not decide, which is not the same "
            "as deciding the step was wrong. A step that produced no claim at all is not "
            "an abstention and does not appear here --- nobody asked the verifier "
            "anything --- and is counted as coverage instead."
        ),
    )


#: Le bande su cui si legge la sensibilita' alla tolleranza. Quattro decadi e
#: non una: il numero interessante non e' quanti claim si spostano a una banda,
#: ma **a quale ordine di grandezza** cominciano a spostarsi, che e' cio' che
#: distingue un arrotondamento da un errore.
TOLERANCE_BANDS: tuple[float, ...] = (1e-9, 1e-6, 1e-4, 1e-2)


def tolerance_table(
    claims: Sequence[Mapping[str, Any]],
    strata: Mapping[str, str],
    run_id: str,
    redecide: Callable[[float], Mapping[str, int]],
    leg: str,
) -> str:
    """Quante refutazioni sono arrotondamenti, per banda di tolleranza (D34).

    D34 dichiara `tolerance: null` come primaria e mette la banda in un braccio a
    parte, dicendo che **il numero riportato e' la differenza fra le due corse**.
    Questa tabella e' quella differenza, ottenuta ri-decidendo le asserzioni
    conservate invece che rifacendo la corsa: decidere di nuovo un claim non
    richiede il modello che lo ha scritto.

    **Una refutazione che rientra nella banda diventa un'astensione, non una
    verifica**, ed e' una scelta del verificatore e non un difetto: con una banda
    dichiarata la domanda non e' piu' "uguale o no" ma "sbagliato o solo
    arrotondato", e se e' accettabile e' una convenzione didattica, non una cosa
    che il CAS possa stabilire.
    """
    refuted = sum(1 for row in claims if row.get("outcome") == "refuted")
    if not refuted:
        raise TableError(
            "no refuted claim to re-decide: with nothing to move, a tolerance table "
            "would report the absence of refutations and not the effect of a band."
        )
    body = []
    for band in TOLERANCE_BANDS:
        moved = redecide(band)
        # A row of zeros is EMITTED and not skipped, and the difference from the
        # agreement table's refusal is the point: there a grid of zeros means no
        # judge ran, here it means the band changes nothing --- which on a leg of
        # symbolic mathematics is the finding, not its absence.
        body.append(
            [
                f"$10^{{{round(math.log10(band))}}}$",
                *(thousands(moved.get(stratum, 0)) for stratum in STRATA_ORDER),
            ]
        )

    return table(
        caption=(
            "Refutations that become abstentions as the declared tolerance widens, per "
            "stratum. The band is \\emph{absolute}, so the column to read is not how many "
            "claims move but at which order of magnitude they begin to: a quantity of "
            "size $10^4$ written to ten significant digits differs from its exact value "
            "by about $10^{-6}$, and no absolute band expresses \\emph{ten significant "
            "digits} at every scale."
        ),
        label=f"tab:rq3-tolerance-{leg}",
        leg=leg,
        column_spec="lrrr",
        header=["Tolerance", "Fully verifiable", "Partially verifiable", "Not verifiable"],
        rows=body,
        run_id=run_id,
        note=(
            "Produced by re-deciding the run's stored claims, not by running the "
            "experiment again: the assertions are kept in full, and deciding one does "
            "not require the model that wrote it. The primary configuration declares no "
            "tolerance, so the first column of the correctness table is the exact one "
            "and this table says what a band would change. A row of zeros is a result "
            f"and not a gap: {refuted} refuted claims were re-decided at every band."
        ),
    )


#: L'ordine in cui gli strati compaiono in ogni tabella di questo file.
STRATA_ORDER: tuple[str, ...] = (
    "fully_verifiable",
    "partially_verifiable",
    "not_verifiable",
)


def consistency_table(
    claims: Sequence[Mapping[str, Any]],
    run_id: str,
    leg: str,
) -> str:
    """Le domande poste due volte che hanno ricevuto risposte diverse (D78).

    **Non e' un tasso, ed e' voluto.** La tabella elenca le discordanze una per
    una e i conteggi stanno nella didascalia, la stessa scelta che il
    repository fa sulla doppia codifica: sono i casi discordi a valere, non la
    percentuale. Tre casi su ventisette non sostengono una frequenza; sostengono
    l'esistenza del fenomeno, che e' cio' che serve al capitolo --- a temperatura
    zero, lo stesso calcolo dentro la stessa corsa puo' dare due risposte.
    """
    from linalg_rag.evaluation.consistency import measure
    from linalg_rag.verification.dispatch import Budgets

    result = measure(
        [dict(row) for row in claims], Budgets(max_entries=1024, seconds=10.0, tolerance=None)
    )
    if not result.repeated:
        raise TableError(
            "no question is asked in more than one sub-question of the same problem: "
            "there is nothing to compare, and a table over zero cases is not a table"
        )
    if not result.discordant:
        raise TableError(
            f"{result.repeated} repeated questions and no discordance: the table would "
            "list nothing. That is a result and it belongs in the prose, not in an "
            "empty tabular."
        )
    body = []
    for (problem, kind, _), answers in result.discordant:
        for position, answer in enumerate(sorted(answers, key=lambda a: a.item_id)):
            body.append(
                [
                    escape(problem) if position == 0 else "",
                    escape(kind.replace("_", " ")) if position == 0 else "",
                    escape(answer.item_id),
                    f"\\texttt{{{escape(answer.payload.strip(chr(34))[:28])}}}",
                    escape(answer.outcome),
                ]
            )
    return table(
        caption=(
            "The same quantity computed twice inside one run, at temperature zero, with "
            "two different answers. Each block is one question that two sub-questions of "
            "the same problem both ask; the rows are the answers it received. This is a "
            "test--retest the evaluation set supplies without anyone designing it, and "
            "it needs no reference answer: two answers that disagree establish that at "
            "least one is wrong, never which."
        ),
        label=f"tab:rq3-consistency-{leg}",
        leg=leg,
        column_spec="lllll",
        header=["Problem", "Claim kind", "Item", "Answer", "CAS"],
        rows=body,
        run_id=run_id,
        note=(
            f"{len(result.discordant)} of {result.repeated} repeated questions received "
            f"discordant answers; on {result.undecided} the CAS could not say whether two "
            f"answers agree, and {result.multi_step} were excluded because their answers "
            "come from several steps of one item --- two steps of a derivation, not two "
            "answers to one question. No rate is reported here: a proportion over "
            "twenty-seven cases would carry an interval wider than itself, and what the "
            "chapter needs from this table is that the phenomenon exists at temperature "
            "zero, not how often."
        ),
    )


def _moved_at(
    claims: Sequence[Mapping[str, Any]], strata: Mapping[str, str], band: float
) -> Mapping[str, int]:
    """Quante refutazioni smettono di esserlo a quella banda, per strato.

    Fuori da `rq3_tables` perche' quella funzione era gia' al limite di
    complessita' che `ruff` impone, e una closure in piu' non la rende piu'
    leggibile --- la stessa ragione per cui `_block` sta fuori dal `main` del
    generatore di fogli.
    """
    from linalg_rag.verification.dispatch import Budgets, verify_claim
    from linalg_rag.verification.schema import ClaimEnvelope

    budgets = Budgets(tolerance=band, seconds=10.0, max_entries=1024)
    moved: Counter[str] = Counter()
    for row in claims:
        if row.get("outcome") != "refuted":
            continue
        stratum = strata.get(str(row["item_id"]))
        if stratum is None or not row.get("expression"):
            continue
        try:
            envelope = ClaimEnvelope.model_validate(json.loads(str(row["expression"])))
        except Exception:
            continue
        if verify_claim(envelope, budgets).outcome.value != "refuted":
            moved[stratum] += 1
    return moved


def rq3_tables(run: Path, leg: str) -> dict[str, str]:
    """The marginal and the joint, for one leg of an RQ3 run.

    Two tables and **two failure modes that must not be shared**. A missing or
    refused correctness report is fatal --- there is nothing to report and D35
    says a run without a curated stratification writes its reason instead. A
    missing joint table is not: a leg can legitimately have no second
    instrument, as UGMathBench does running without a validator (D22), and
    failing the build there would throw away a correctness table that is
    perfectly good.

    So the second is announced on stderr and skipped, which keeps a genuinely
    broken run as loud as a leg that was never meant to have one.
    """
    rows, run_id = read_correctness(run, leg)
    built = {f"rq3_correctness_{leg}.tex": correctness_table(rows, run_id, leg)}
    try:
        built[f"rq3_agreement_{leg}.tex"] = agreement_table(
            read_rows(run, f"correctness_{leg}.csv"), run_id, leg
        )
    except TableError as exc:
        print(f"no agreement table for {leg}: {exc}", file=sys.stderr)

    # Coverage and abstentions need the per-claim rows, which a leg only has
    # once D65/D67/D88 landed on it. A leg without them is announced and skipped
    # rather than fatal, on the same argument as the agreement table above.
    try:
        results = read_rows(run, f"results_{leg}.csv")
        claims = read_rows(run, f"claims_{leg}.csv")
    except TableError as exc:
        print(f"no coverage or abstention table for {leg}: {exc}", file=sys.stderr)
        return built
    from linalg_rag.types import ClaimKind
    from linalg_rag.verification.dispatch import supported_claim_kinds

    dispatched = {kind.value for kind in supported_claim_kinds()}

    def supported(kind: str) -> bool:
        try:
            ClaimKind(kind)
        except ValueError:
            return False
        return kind in dispatched

    # Per ITEM, from the correctness CSV --- `rows` above is the aggregated
    # report, one line per (stratum, instrument), which cannot say which item
    # sits where.
    strata = {
        str(row["item_id"]): str(row["stratum"]) for row in read_rows(run, f"correctness_{leg}.csv")
    }
    builders: tuple[tuple[str, Callable[[], str]], ...] = (
        (
            f"rq3_consistency_{leg}.tex",
            lambda: consistency_table(claims, run_id, leg),
        ),
        (
            f"rq3_tolerance_{leg}.tex",
            lambda: tolerance_table(
                claims, strata, run_id, lambda band: _moved_at(claims, strata, band), leg
            ),
        ),
        (f"rq3_coverage_{leg}.tex", lambda: coverage_table(results, claims, strata, run_id, leg)),
        (
            f"rq3_abstentions_{leg}.tex",
            lambda: abstention_table(claims, strata, run_id, supported, leg),
        ),
    )
    for name, build in builders:
        try:
            built[name] = build()
        except TableError as exc:
            print(f"no {name}: {exc}", file=sys.stderr)
    return built


# ---------------------------------------------------------------------------
# RQ4 --- long context against RAG (D109, D110, D113, D115)
# ---------------------------------------------------------------------------

#: The arms, in the order the chapter reads them, and how the table names them.
RQ4_ARMS = (
    ("long_context/book_order", "long context, book order"),
    ("long_context/relevant_first", "long context, cited first"),
    ("long_context/relevant_middle", "long context, cited in the middle"),
    ("long_context/relevant_last", "long context, cited last"),
    ("rag (D100 cell)", "RAG, fixed pipeline"),
    ("no retrieval", "no retrieval"),
)


def read_rq4(root: Path | None) -> tuple[list[dict[str, str]], str] | None:
    """The rows of one `scripts/rq4_report.py` run, and its run id.

    One run, named: the report joins six arms and a second join of other runs
    would answer about itself --- the refusal `refuse_repeated_runs` makes for
    RQ1, one question along.
    """
    if root is None:
        return None
    runs = [path for path in sorted(root.glob("*")) if (path / "rq4_arms.csv").is_file()]
    if len(runs) != 1:
        raise TableError(f"{root} holds {len(runs)} rq4_report runs; name exactly one")
    return read_rows(runs[0], "rq4_arms.csv"), run_id_of(runs[0])


#: RQ5's eight arms, in the order the chapter reads them: the pair D116's primary
#: cell compares first, then the top-tier open model the commercial one is
#: described against (D131), Nemotron last, because it enters no comparison.
RQ5_ARMS = (
    ("small_open/no_retrieval", "Llama-3.3-70B, no retrieval"),
    ("small_open/retrieval", "Llama-3.3-70B, retrieval"),
    ("commercial/no_retrieval", "GPT-5.2, no retrieval"),
    ("commercial/retrieval", "GPT-5.2, retrieval"),
    ("qwen3/no_retrieval", "Qwen3-235B-A22B, no retrieval"),
    ("qwen3/retrieval", "Qwen3-235B-A22B, retrieval"),
    ("nemotron/no_retrieval", "Nemotron-3-Super, no retrieval"),
    ("nemotron/retrieval", "Nemotron-3-Super, retrieval"),
)
RQ5_STRATA = (
    ("fully_verifiable", "fully verifiable"),
    ("partially_verifiable", "partially verifiable"),
    ("not_verifiable", "not verifiable"),
)


def read_rq5(
    root: Path | None,
) -> tuple[list[dict[str, str]], dict[str, Any], str] | None:
    """The rows and the verdicts of one `scripts/rq5_report.py` run, and its run id (D116).

    One run, named, for the reason `read_rq4` gives.
    """
    if root is None:
        return None
    runs = [path for path in sorted(root.glob("*")) if (path / "rq5_arms.csv").is_file()]
    if len(runs) != 1:
        raise TableError(f"{root} holds {len(runs)} rq5_report runs; name exactly one")
    verdicts = json.loads((runs[0] / "rq5_verdicts.json").read_text(encoding="utf-8"))
    return read_rows(runs[0], "rq5_arms.csv"), verdicts, run_id_of(runs[0])


RQ5_READINGS = (
    ("failures_excluded", "failures excluded"),
    ("failures_as_wrong", "failures counted as wrong"),
)


#: Every RQ5 table reads the open generators' re-runs (D132), and says so. The
#: runs at the step cap of twenty are named in the text, not tabulated.
RQ5_CAPS_NOTE = (
    " Llama-3.3-70B and Qwen3-235B-A22B ran with the step cap at 60 and a server "
    "timeout of 600 s (D132); GPT-5.2 and Nemotron-3-Super kept the cap of 20. The "
    "prompt asks every generator for 1 to 20 steps."
)


#: The pairs a sensitivity table is written for: D116's primary cell (key
#: `None`, read from the payload's `sensitivity`) and the pair D131 describes
#: without a verdict (read from `described_pairs`). Per pair: the open model's
#: name in the caption, the table's label, and its note.
RQ5_SENSITIVITY_PAIRS: dict[str | None, tuple[str, str, str]] = {
    None: (
        "Llama-3.3-70B",
        "tab:rq5-sensitivity",
        "A sensitivity analysis designed after the results were read, reported beside "
        "the criterion's refused verdict and not in its place. Excluding the failures favours "
        "the model that fails more; counting them as wrong answers is the least "
        "favourable treatment of it, and any other treatment lies between the two.",
    ),
    "commercial-qwen3": (
        "Qwen3-235B-A22B",
        "tab:rq5-qwen-sensitivity",
        "A pair described without a verdict (D131), read with the same two treatments "
        "as the primary cell. Excluding the failures favours the model that fails "
        "more; counting them as wrong answers is the least favourable treatment of it, "
        "and any other treatment lies between the two.",
    ),
}


def rq5_sensitivity_table(verdicts: Mapping[str, Any], run_id: str, pair: str | None = None) -> str:
    """The two bounds on the treatment of failed generations (D116, 2026-09-27).

    D116 refused its verdict because the two models fail at different rates and
    it did not choose how to treat a failure. The table prints the two extreme
    treatments; any other lies between them. It is a sensitivity analysis
    designed after the results were read, and the caption says so. `pair` names
    a described pair (D131) instead of the primary cell.
    """
    if pair not in RQ5_SENSITIVITY_PAIRS:
        raise TableError(f"no sensitivity table is defined for the pair {pair!r}")
    open_model, label, note = RQ5_SENSITIVITY_PAIRS[pair]
    if pair is None:
        rows = verdicts.get("sensitivity") or []
    else:
        rows = ((verdicts.get("described_pairs") or {}).get(pair) or {}).get("sensitivity") or []
    if not rows:
        raise TableError(
            f"the rq5_report run carries no sensitivity analysis for {pair or 'the primary cell'}"
        )
    found = {(row["instrument"], row["reading"]): row for row in rows}
    body = []
    for instrument, instrument_label in (("cas", "CAS"), ("llm_judge", "Validator")):
        for index, (reading, reading_label) in enumerate(RQ5_READINGS):
            row = found.get((instrument, reading))
            if row is None:
                raise TableError(f"the rq5_report run has no {reading} row for {instrument}")
            body.append(
                [
                    instrument_label if index == 0 else "",
                    reading_label,
                    f"{row['g0']:+.3f}",
                    f"{row['g0_se']:.3f}",
                    f"{row['g1']:+.3f}",
                    f"{row['g1_se']:.3f}",
                    f"{row['d']:+.3f}",
                    f"{row['d_se']:.3f}",
                ]
            )
    return table(
        caption=(
            f"How the gap between GPT-5.2 and {open_model} moves with retrieval, under the "
            "two extreme treatments of the items for which no solution could be scored "
            "(RQ5, fully verifiable stratum). $G_0$ and $G_1$ are the commercial model's "
            "accuracy minus the open-weight model's, without and with retrieval, and "
            "$D = G_0 - G_1$; each is followed by its combined binomial standard error."
        ),
        label=label,
        column_spec=(
            ">{\\raggedright\\arraybackslash}p{0.13\\textwidth}"
            ">{\\raggedright\\arraybackslash}p{0.27\\textwidth}rrrrrr"
        ),
        # Each standard error named after its figure: three "SE" columns would share
        # one key for `verify_prose.py`, which reads the first.
        header=[
            "Instrument",
            "Failures",
            "$G_0$",
            "SE $G_0$",
            "$G_1$",
            "SE $G_1$",
            "$D$",
            "SE $D$",
        ],
        font="\\footnotesize",
        column_separation="4pt",
        rows=body,
        run_id=run_id,
        note=note + RQ5_CAPS_NOTE,
    )


def rq5_models_table(rows: Sequence[Mapping[str, str]], run_id: str) -> str:
    """The chapter's RQ5 table: every arm, every stratum, both instruments.

    Each arm over its own items (`scope` = `all`), which is the reading D116's
    primary cell is taken on; the second reading, on the items the verifier
    decided in all four arms of the primary pair, is too small for a table and
    is quoted in the text with its run. Per stratum and never aggregated (D1),
    the two instruments side by side and never merged. The failures are a
    property of the arm, not of a stratum, so they are printed once per arm.
    """
    everything = {
        (row["arm"], row["stratum"], row["instrument"]): row
        for row in rows
        if row["scope"] == "all"
    }
    if not everything:
        raise TableError("the rq5_report run carries no rows over each arm's own items")

    def cell(arm: str, stratum: str, instrument: str, column: str) -> str:
        row = everything.get((arm, stratum, instrument))
        if row is None or not row[column]:
            return "---"
        value = float(row[column])
        return f"{value:.3f}" if column == "accuracy_over_decided" else thousands(int(value))

    body = []
    for arm, label in RQ5_ARMS:
        first = everything.get((arm, "fully_verifiable", "cas"))
        if first is None:
            raise TableError(f"the rq5_report run has no row for {arm}")
        for index, (stratum, stratum_label) in enumerate(RQ5_STRATA):
            body.append(
                [
                    escape(label) if index == 0 else "",
                    stratum_label,
                    cell(arm, stratum, "cas", "accuracy_over_decided"),
                    cell(arm, stratum, "cas", "decided"),
                    cell(arm, stratum, "llm_judge", "accuracy_over_decided"),
                    cell(arm, stratum, "llm_judge", "decided"),
                    thousands(int(first["not_scored"])) if index == 0 else "",
                ]
            )
    return table(
        caption=(
            "Four generators with and without retrieval at fixed architecture (RQ5), each "
            "arm over its 312 items. Accuracy is over decided items, per stratum and per "
            "instrument, never aggregated; the failures are items for which no solution "
            "could be scored."
        ),
        label="tab:rq5-models",
        column_spec=(
            ">{\\raggedright\\arraybackslash}p{0.31\\textwidth}"
            ">{\\raggedright\\arraybackslash}p{0.22\\textwidth}rrrrr"
        ),
        # Two "Decided" columns would share one key for `verify_prose.py`, which
        # reads the first: the judge's count could not be cited. Named apart.
        header=[
            "Arm",
            "Stratum",
            "CAS",
            stacked("CAS", "decided"),
            "Validator",
            stacked("Validator", "decided"),
            stacked("Not", "scored"),
        ],
        font="\\footnotesize",
        column_separation="3pt",
        rows=body,
        run_id=run_id,
        note=(
            "The primary cell is the CAS on the fully verifiable stratum, GPT-5.2 against "
            "Llama-3.3-70B; its verdict is refused when the two models fail at rates more than "
            "two combined standard errors apart within a condition. Nemotron-3-Super is the "
            "validator in every arm and enters no verdict."
        )
        + RQ5_CAPS_NOTE,
    )


#: What a price list must declare before a cost in currency may be printed. A rate
#: without a provider, a date and a source is a number nobody can check later, and
#: the prices of hosted models move: D109 asks for the cost in currency *from a
#: dated, cited list*, and this is that requirement made mechanical.
PRICE_FIELDS = (
    "provider",
    "model",
    "date",
    "source",
    "currency",
    "input_per_million",
    "output_per_million",
)


def read_price_list(path: Path | None) -> dict[str, Any] | None:
    """The declared price list, or nothing --- and never a half-declared one.

    The rates are per million tokens, as every published list states them. A file
    missing any field is refused rather than defaulted: a missing date would let a
    cost computed today be read next year as if the price had not moved.
    """
    if path is None:
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    missing = [field for field in PRICE_FIELDS if not payload.get(field)]
    if missing:
        raise TableError(
            f"{path} declares no {', '.join(missing)}: a cost in currency needs them all"
        )
    for field in ("input_per_million", "output_per_million"):
        if not isinstance(payload[field], (int, float)) or payload[field] < 0:
            raise TableError(
                f"{path}: {field} must be a non-negative number of {payload['currency']}"
            )
    return dict(payload)


def item_cost(row: Mapping[str, str], prices: Mapping[str, Any]) -> float | None:
    """The median item's cost, from its median prompt and completion tokens.

    A median of costs is not the cost of the median item, and this is the second:
    it is stated in the caption, because the two differ and the cheap reading is
    the wrong one.
    """
    try:
        prompt = float(row["median_generator_prompt_tokens"])
        completion = float(row["median_generator_completion_tokens"])
    except (KeyError, ValueError):
        return None
    input_rate = float(prices["input_per_million"])
    output_rate = float(prices["output_per_million"])
    return (prompt * input_rate + completion * output_rate) / 1_000_000


def rq4_long_context_table(
    rows: Sequence[Mapping[str, str]],
    run_id: str,
    prices: Mapping[str, Any] | None = None,
) -> str:
    """The chapter's RQ4 table: every arm on the items all six share.

    The judge's cell is the one D115's verdict is read from; the CAS is beside it
    with its own decided count, which is a quarter of the judge's, and the two are
    never merged (D1). The costs are medians per item, and the failures are
    counted apart --- an item nothing was generated for is undecided, not wrong
    (D2), and the rate is what makes two arms' accuracies comparable or not.
    """
    common = {
        (row["arm"], row["stratum"], row["instrument"]): row
        for row in rows
        if row["scope"] == "common"
    }
    if not common:
        raise TableError("the rq4_report run carries no rows on the common items")

    def cell(arm: str, instrument: str, column: str) -> str:
        row = common.get((arm, "fully_verifiable", instrument))
        if row is None or not row[column]:
            return "---"
        value = float(row[column])
        return f"{value:.3f}" if column == "accuracy_over_decided" else thousands(int(value))

    body = []
    for arm, label in RQ4_ARMS:
        row = common.get((arm, "fully_verifiable", "llm_judge"))
        if row is None:
            raise TableError(f"the rq4_report run has no judge row for {arm}")
        body.append(
            [
                escape(label),
                cell(arm, "llm_judge", "accuracy_over_decided"),
                cell(arm, "llm_judge", "decided"),
                cell(arm, "cas", "accuracy_over_decided"),
                cell(arm, "cas", "decided"),
                thousands(int(row["not_scored"])),
                thousands(int(float(row["median_generator_prompt_tokens"]))),
                f"{float(row['median_latency_ms']) / 1000:.0f}",
            ]
        )
        if prices is not None:
            cost = item_cost(row, prices)
            body[-1].append(f"{cost:.4f}" if cost is not None else "---")
    return table(
        caption=(
            "The long-context configuration against retrieval and against neither (RQ4), "
            "on the items all six arms received. Accuracy is over decided items, per "
            "instrument, and the two instruments are never merged; the costs are medians "
            "per item and the failures are items for which no scorable solution was produced."
        ),
        label="tab:rq4-long-context",
        column_spec=(
            ">{\\raggedright\\arraybackslash}p{0.24\\textwidth}"
            + "r" * (8 if prices is not None else 7)
        ),
        header=[
            "Arm",
            "Validator",
            "Decided",
            "CAS",
            "Decided",
            stacked("Not", "scored"),
            stacked("Prompt", "tokens"),
            "Seconds",
        ]
        + ([stacked(f"Cost ({prices['currency']})", "per item")] if prices is not None else []),
        font="\\footnotesize",
        column_separation="3pt",
        rows=body,
        run_id=run_id,
        note=(
            "Validator and CAS on the fully verifiable stratum. The verdict is read "
            "from the validator column alone, declared before the runs were read."
            + (
                ""
                if prices is None
                else (
                    f" Cost is the median item's tokens at {prices['provider']}'s published "
                    f"rate for {prices['model']} on {prices['date']} ({prices['source']}): "
                    f"{prices['input_per_million']} {prices['currency']} per million input "
                    f"tokens and {prices['output_per_million']} per million output. It is the "
                    "cost of the median item, not the median of the costs, and it prices the "
                    "generator only; the runs were executed on local hardware."
                )
            )
        ),
    )


# ---------------------------------------------------------------------------
# RQ2 --- the loop against the fixed pipeline (D117, D120, D121)
# ---------------------------------------------------------------------------

#: The arms, in the order the chapter reads them, and how the tables name them.
RQ2_ARMS = (
    ("control", "fixed pipeline (control)"),
    ("loop_verifies", "loop, every step verified"),
    ("agent_verifies", "loop, the agent chooses"),
)
RQ2_AGENTIC = RQ2_ARMS[1:]


def read_rq2(root: Path | None) -> tuple[list[dict[str, str]], dict[str, Any], str] | None:
    """The common-items rows and the verdicts of one `scripts/rq2_report.py` run.

    One run, named, as for RQ4. A run whose report refused its verdicts --- an
    arm missing, or arms at different commits (D117 point A) --- builds no table:
    the table and the verdict describe one comparison or neither.
    """
    if root is None:
        return None
    runs = [path for path in sorted(root.glob("*")) if (path / "rq2_common.csv").is_file()]
    if len(runs) != 1:
        raise TableError(f"{root} holds {len(runs)} rq2_report runs; name exactly one")
    verdicts = json.loads((runs[0] / "rq2_verdicts.json").read_text(encoding="utf-8"))
    if "refused" in verdicts:
        raise TableError(f"the rq2_report run refused its verdicts: {verdicts['refused']}")
    return read_rows(runs[0], "rq2_common.csv"), verdicts, run_id_of(runs[0])


def _share(correct: int, decided: int) -> str:
    return f"{correct / decided:.3f}" if decided else "---"


def rq2_arms_table(rows: Sequence[Mapping[str, str]], run_id: str) -> str:
    """The chapter's RQ2 table: each arm at the attempt it returned, on the common items.

    The judge's column is the one D121's verdicts are read from; the CAS is beside
    it with its own decided count and carries no verdict, because it is the
    loop's signal (D114). Costs are the system's, medians per item.
    """
    cells = {(row["arm"], row["stratum"], row["instrument"]): row for row in rows}

    def cell(arm: str, instrument: str) -> list[str]:
        row = cells.get((arm, "fully_verifiable", instrument))
        if row is None:
            raise TableError(f"the rq2_report run has no {instrument} row for {arm}")
        return [_share(int(row["correct"]), int(row["decided"])), thousands(int(row["decided"]))]

    def median(value: str, scale: float = 1.0) -> str:
        return thousands(round(float(value) / scale)) if value else "---"

    body = []
    for arm, label in RQ2_ARMS:
        judge = cell(arm, "llm_judge")
        row = cells[(arm, "fully_verifiable", "llm_judge")]
        body.append(
            [
                escape(label),
                *judge,
                *cell(arm, "cas"),
                thousands(int(row["not_scored"])),
                median(row["median_prompt_tokens"]),
                median(row["median_latency_ms"], 1000.0),
            ]
        )
    return table(
        caption=(
            "The loop against the fixed pipeline (RQ2), on the items all three arms "
            "received, each at the attempt it returned. Accuracy is over decided items, per "
            "instrument, and the two instruments are never merged; the costs are the "
            "system's, medians per item, including the turns in which the agent searches "
            "and chooses what to verify."
        ),
        label="tab:rq2-arms",
        column_spec=">{\\raggedright\\arraybackslash}p{0.24\\textwidth}rrrrrrr",
        header=[
            "Arm",
            "Validator",
            "Decided",
            "CAS",
            "Decided",
            stacked("Not", "scored"),
            stacked("Prompt", "tokens"),
            "Seconds",
        ],
        font="\\footnotesize",
        column_separation="3pt",
        rows=body,
        run_id=run_id,
        note=(
            "Validator and CAS on the fully verifiable stratum. The verdicts are read "
            "from the validator column alone, declared before the runs; the CAS is the loop's "
            "own signal and carries none."
        ),
    )


#: D138's generators, in the table's order: the two open ones, then Nemotron as
#: RQ2 already reports it, for reference.
RQ2_OPEN_MODELS = (
    ("small_open", "Llama-3.3-70B"),
    ("qwen3", "Qwen3-235B-A22B"),
    ("nemotron", "Nemotron-3-Super"),
)


def read_rq2_open(root: Path | None) -> tuple[dict[str, Any], str] | None:
    """The payload of one `scripts/rq2_open_report.py` run, or None without a root.

    A run in which a model's verdict was refused --- an arm missing, arms at two
    commits --- builds no table, as for RQ2 itself.
    """
    if root is None:
        return None
    runs = [path for path in sorted(root.glob("*")) if (path / "rq2_open_report.json").is_file()]
    if len(runs) != 1:
        raise TableError(f"{root} holds {len(runs)} rq2_open_report runs; name exactly one")
    payload = json.loads((runs[0] / "rq2_open_report.json").read_text(encoding="utf-8"))
    for model, _ in RQ2_OPEN_MODELS:
        if model not in payload:
            raise TableError(f"the rq2_open_report run has no {model}")
        if "refused" in payload[model]:
            raise TableError(
                f"the rq2_open_report run refused {model}: {payload[model]['refused']}"
            )
    return payload, run_id_of(runs[0])


def rq2_open_tables(root: Path | None) -> dict[str, str]:
    """`rq2_open.tex`, when a D138 report root is named; nothing otherwise."""
    found = read_rq2_open(root)
    return {} if found is None else {"rq2_open.tex": rq2_open_table(*found)}


def rq2_open_table(payload: Mapping[str, Any], run_id: str) -> str:
    """D138: the loop against its control on each generator, Nemotron last for reference."""
    body = []
    for model, label in RQ2_OPEN_MODELS:
        found = payload[model]
        latency = re.search(r"latency_ms ([0-9.]+)x", str(found["costs"]))
        for arm, name in (("loop", "loop"), ("control", "control")):
            judge, cas = found["judge"][arm], found["cas"][arm]
            body.append(
                [
                    escape(label) if arm == "loop" else "",
                    name,
                    _share(judge["correct"], judge["decided"]),
                    thousands(judge["decided"]),
                    _share(cas["correct"], cas["decided"]),
                    thousands(cas["decided"]),
                    thousands(found["not_scored"][arm]),
                    (f"{float(latency.group(1)):.2f}" if latency else "---")
                    if arm == "loop"
                    else "---",
                ]
            )
    return table(
        caption=(
            "The loop against the fixed pipeline on three generators, on the "
            "items both arms received, each at the attempt it returned. Accuracy is over "
            "decided items, per instrument; the time ratio is the loop's median latency "
            "over the control's."
        ),
        label="tab:rq2-open",
        column_spec=">{\\raggedright\\arraybackslash}p{0.2\\textwidth}lrrrrrr",
        header=[
            "Generator",
            "Arm",
            "Validator",
            "Decided",
            "CAS",
            "Decided",
            stacked("Not", "scored"),
            stacked("Time", "ratio"),
        ],
        font="\\footnotesize",
        column_separation="3pt",
        rows=body,
        run_id=run_id,
        note=(
            "Fully verifiable stratum. One verdict per generator is read from the validator "
            "column (D121, D138); the CAS is the loop's own signal and carries none. "
            "Nemotron-3-Super's rows are the arms of the table above, at their own commit."
        ),
    )


#: The curve's rows are many, so its arm column is short.
RQ2_CURVE_LABELS = (("loop_verifies", "every step"), ("agent_verifies", "agent chooses"))


def rq2_curve_table(verdicts: Mapping[str, Any], run_id: str) -> str:
    """Correctness and cost at every cap, from the same trajectories (D117). No verdict."""
    body = []
    for arm, label in RQ2_CURVE_LABELS:
        curve = verdicts.get("curves", {}).get(arm)
        if not curve:
            raise TableError(f"the rq2_report run has no curve for {arm}")
        for row in curve:
            judge = row["fully_verifiable/llm_judge"]
            cas = row["fully_verifiable/cas"]
            latency = row["median_latency_s"]
            prompt = row["median_prompt_tokens"]
            body.append(
                [
                    escape(label),
                    str(row["cap"]),
                    _share(judge[0], judge[1]),
                    thousands(judge[1]),
                    _share(cas[0], cas[1]),
                    thousands(cas[1]),
                    thousands(row["still_running"]),
                    thousands(round(prompt)) if prompt is not None else "---",
                    thousands(round(latency)) if latency is not None else "---",
                ]
            )
    return table(
        caption=(
            "Correctness and cost against the cap on regenerations (RQ2): the result at cap "
            "$c$ is attempt $\\min(c, \\text{last})$ of the same trajectory, so one run "
            "gives every lower cap. Described, not tested; all items of each arm."
        ),
        label="tab:rq2-curve",
        column_spec=">{\\raggedright\\arraybackslash}p{0.16\\textwidth}rrrrrrrr",
        header=[
            stacked("Loop", "verifies"),
            "Cap",
            "Validator",
            "Decided",
            "CAS",
            "Decided",
            stacked("Still", "regenerating"),
            stacked("Prompt", "tokens"),
            "Seconds",
        ],
        font="\\footnotesize",
        column_separation="3pt",
        rows=body,
        run_id=run_id,
        note=(
            "Fully verifiable stratum. ``Still regenerating'' counts the items whose loop "
            "went beyond this cap; the costs are cumulative medians at the attempt read."
        ),
    )


#: What the behaviour table reports, in order: (key, label, where the agent chooses only).
RQ2_BEHAVIOUR = (
    ("items", "Items", False),
    ("searches", "Searches", False),
    ("passes_without_a_search", "Passes without a search", False),
    ("search_malformed", "Search replies not an action", False),
    ("verify_turns", "Verify turns", True),
    ("verify_malformed", "Verify replies not an action", True),
    ("passes_choosing_nothing", "Passes choosing no step", True),
    ("steps_chosen", "Steps chosen for the verifier", True),
    ("steps_measured_final", "Steps left out, returned solution", True),
    ("measured_refuted_final", "\\quad of which refuted", True),
    ("items_with_unseen_refutation", "Items with a refuted step left out", True),
)


def rq2_behaviour_table(verdicts: Mapping[str, Any], run_id: str) -> str:
    """How the agent used its tools, and the errors it chose not to look at (D120)."""
    found = verdicts.get("diagnostics", {})
    for arm, _ in RQ2_AGENTIC:
        if arm not in found:
            raise TableError(f"the rq2_report run has no diagnostics for {arm}")
    body = [
        [label]
        + [
            "---" if only_agent and arm == "loop_verifies" else thousands(int(found[arm][key]))
            for arm, _ in RQ2_AGENTIC
        ]
        for key, label, only_agent in RQ2_BEHAVIOUR
    ]
    reasons = sorted({r for arm, _ in RQ2_AGENTIC for r in found[arm]["stop_reasons"]})
    body += [
        [f"Stopped: {escape(reason.replace('_', ' '))}"]
        + [thousands(int(found[arm]["stop_reasons"].get(reason, 0))) for arm, _ in RQ2_AGENTIC]
        for reason in reasons
    ]
    return table(
        caption=(
            "How the two agentic arms used their tools (RQ2), over all their items and "
            "attempts. The steps left out are those the agent did not choose, checked "
            "after the loop for the measurement only (D120); a refuted one is an error in "
            "the returned solution that the agent chose not to look at."
        ),
        label="tab:rq2-behaviour",
        column_spec=">{\\raggedright\\arraybackslash}p{0.46\\textwidth}rr",
        header=["", stacked("Loop, every", "step verified"), stacked("Loop, the", "agent chooses")],
        rows=body,
        run_id=run_id,
        note=(
            "A dash marks a quantity that does not exist in an arm where the loop "
            "verifies every step."
        ),
    )


# ---------------------------------------------------------------------------
# Didactic quality --- the eleven-indicator grid, per arm (D123)
# ---------------------------------------------------------------------------

#: How the table names an arm; an arm not listed is shown by its directory name.
DIDACTIC_ARM_LABELS = {
    "rq2_fixed_pipeline_control": "Control",
    "rq2_agentic_verify_regenerate": "Loop",
    "rq2_agentic_agent_verifies": "Agent chooses",
}


def read_didactic(root: Path | None) -> tuple[list[dict[str, str]], str] | None:
    """The rows of one `scripts/didactic_result.py` run, and its run id."""
    if root is None:
        return None
    runs = [path for path in sorted(root.glob("*")) if (path / "didactic.csv").is_file()]
    if len(runs) != 1:
        raise TableError(f"{root} holds {len(runs)} didactic_result runs; name exactly one")
    return read_rows(runs[0], "didactic.csv"), run_id_of(runs[0])


def _merge_empty_indicators(body: list[list[str]]) -> list[list[str]]:
    """Adjacent indicators of one family, coded the same way and absent in every cell,
    become one row: four rows of zeros say less than one row naming the four."""
    merged: list[list[str]] = []
    for line in body:
        empty = all(cell in ("0.00", "---") for cell in line[3:])
        last = merged[-1] if merged else None
        if (
            empty
            and last is not None
            and last[0] == line[0]
            and last[2] == line[2]
            and all(cell in ("0.00", "---") for cell in last[3:])
        ):
            last[1] = f"{last[1]}, {line[1]}"
        else:
            merged.append(list(line))
    return merged


def didactic_table(rows: Sequence[Mapping[str, str]], run_id: str) -> str:
    """One row per indicator; per arm, the share of solutions and, for the five
    step indicators, the share of steps. Families are never summed (D123)."""
    if not rows:
        raise TableError("the didactic_result run carries no rows")
    # The control first, as in every other table; an unknown arm after the known ones.
    order = list(DIDACTIC_ARM_LABELS)
    arms = sorted(
        {row["arm"] for row in rows},
        key=lambda arm: (order.index(arm) if arm in order else len(order), arm),
    )
    cells = {(row["arm"], row["indicator"]): row for row in rows}
    indicators: list[tuple[str, str, str]] = []
    for row in rows:
        entry = (row["family"], row["indicator"], row["scope"])
        if entry not in indicators:
            indicators.append(entry)

    def share(present: str, total: str) -> str:
        return f"{int(present) / int(total):.2f}" if total and int(total) else "---"

    body = []
    for family, indicator, scope in indicators:
        line = [escape(family), escape(indicator.replace("_", " ")), escape(scope)]
        for arm in arms:
            row = cells[(arm, indicator)]
            line.append(share(row["solutions_present"], row["solutions"]))
            line.append(share(row["steps_present"], row["steps"]) if scope == "step" else "---")
        body.append(line)
    body = _merge_empty_indicators(body)
    header = ["Family", "Indicator", "Coded on"]
    for arm in arms:
        label = escape(DIDACTIC_ARM_LABELS.get(arm, arm))
        header += [stacked(label, "solutions"), stacked(label, "steps")]
    solutions = int(cells[(arms[0], indicators[0][1])]["solutions"])
    return table(
        caption=(
            "Didactic quality on the eleven-indicator grid, per configuration: the share "
            "of solutions that carry each element and, for the five indicators coded on "
            "every step, the share of steps. A step indicator marks a solution when a "
            "strict majority of its steps carries it. Families are reported apart."
        ),
        label="tab:didactic",
        column_spec=">{\\raggedright\\arraybackslash}p{0.13\\textwidth}>{\\raggedright\\arraybackslash}p{0.2\\textwidth}l"
        + "r" * (2 * len(arms)),
        header=header,
        rows=body,
        run_id=run_id,
        font="\\footnotesize",
        column_separation="3pt",
        note=(
            f"{solutions} solutions per configuration, coded by an LLM judge (Nemotron-3-Super) "
            "with the grid's own definitions, reconstructed from the published framework "
            "(D123, D129). Its agreement with my blind coding of "
            "ten solutions is in Table~\\ref{tab:coding-agreement}, per indicator."
        ),
    )


def read_alignment(
    root: Path | None,
) -> tuple[list[dict[str, str]], list[dict[str, str]], str] | None:
    """The rows of one `scripts/alignment_result.py` run, and its run id.

    Either half may be absent: the notation sheet and the groundedness sheet are
    coded separately, and a run with only one of them is a run, not a defect.
    """
    if root is None:
        return None
    runs = [
        path
        for path in sorted(root.glob("*"))
        if (path / "notation.csv").is_file() or (path / "groundedness.csv").is_file()
    ]
    if len(runs) != 1:
        raise TableError(f"{root} holds {len(runs)} alignment_result runs; name exactly one")
    run = runs[0]
    notation = read_rows(run, "notation.csv") if (run / "notation.csv").is_file() else []
    grounded = read_rows(run, "groundedness.csv") if (run / "groundedness.csv").is_file() else []
    return notation, grounded, run_id_of(run)


def _alignment_arms(rows: Sequence[Mapping[str, str]]) -> list[str]:
    """The arms of an alignment run, the control first as in every other table."""
    order = list(DIDACTIC_ARM_LABELS)
    return sorted(
        {row["arm"] for row in rows},
        key=lambda arm: (order.index(arm) if arm in order else len(order), arm),
    )


def notation_table(rows: Sequence[Mapping[str, str]], run_id: str) -> str:
    """One row per convention: conforming over APPLICABLE, and how many solutions
    had no occasion to use it. The two denominators are printed because a
    conformity rate taken over all sixty would fall as a solution touches fewer
    topics, which is a property of the exercise and not of the notation (D124)."""
    if not rows:
        raise TableError("the alignment_result run carries no notation rows")
    arms = _alignment_arms(rows)
    cells = {(row["arm"], row["convention"]): row for row in rows}
    conventions: list[tuple[str, str]] = []
    for row in rows:
        entry = (row["family"], row["convention"])
        if entry not in conventions:
            conventions.append(entry)
    body = []
    for family, convention in conventions:
        line = [escape(family.replace("_", " ")), escape(convention.replace("_", " "))]
        for arm in arms:
            row = cells[(arm, convention)]
            applicable = int(row["applicable"])
            line.append(f"{int(row['conforming'])}/{applicable}" if applicable else "---")
            line.append(row["not_applicable"])
        body.append(line)
    header = ["Family", "Convention"]
    for arm in arms:
        label = escape(DIDACTIC_ARM_LABELS.get(arm, arm))
        header += [stacked(label, "conforming"), stacked(label, "not applicable")]
    return table(
        caption=(
            "Notational conformity per configuration: conforming solutions over the "
            "solutions in which the convention applies, and beside it the solutions "
            "that had no occasion to use it. The second column is not a violation, and "
            "the rate is never taken over the whole sample. The three families are "
            "reported apart and never summed."
        ),
        label="tab:notation",
        column_spec=(
            ">{\\raggedright\\arraybackslash}p{0.16\\textwidth}"
            ">{\\raggedright\\arraybackslash}p{0.22\\textwidth}" + "r" * (2 * len(arms))
        ),
        header=header,
        rows=body,
        run_id=run_id,
        font="\\footnotesize",
        column_separation="4pt",
        note=(
            "Decided by one deterministic rule per convention, against a rubric measured "
            "from the two course books, which are the programme (D50, D128); the five "
            "boxes no rule could decide were coded by me (D129)."
        ),
    )


def groundedness_table(rows: Sequence[Mapping[str, str]], run_id: str) -> str:
    """One row per arm: steps supported, contradicted and unsupported, and the
    solutions carrying at least one contradicted step --- the two questions a
    single share cannot answer at once (D124)."""
    if not rows:
        raise TableError("the alignment_result run carries no groundedness rows")
    cells = {row["arm"]: row for row in rows}
    body = []
    for arm in _alignment_arms(rows):
        row = cells[arm]
        steps = int(row["steps"])
        body.append(
            [
                escape(DIDACTIC_ARM_LABELS.get(arm, arm)),
                row["solutions"],
                row["steps"],
                f"{int(row['supported']) / steps:.3f}" if steps else "---",
                row["contradicted"],
                row["unsupported"],
                row["solutions_with_a_contradiction"],
            ]
        )
    return table(
        caption=(
            "Groundedness of the generated steps in the retrieved passages, per "
            "configuration. A step is the coding unit; a step asserting one supported "
            "and one unsupported claim is coded unsupported, so the share is a lower "
            "bound. The last column counts the solutions in which at least one step "
            "contradicts the retrieved material."
        ),
        label="tab:groundedness",
        column_spec="l" + "r" * 6,
        header=[
            "Configuration",
            "Solutions",
            "Steps",
            stacked("Supported", "share"),
            "Contradicted",
            "Unsupported",
            stacked("Solutions with a", "contradicted step"),
        ],
        rows=body,
        run_id=run_id,
        font="\\footnotesize",
        column_separation="4pt",
        note=(
            "Scored with the faithfulness metric of RAGAS and Nemotron-3-Super: a step is "
            "supported only when every statement extracted from it is (D129). The metric "
            "does not detect contradiction, so that column is zero by construction."
        ),
    )


AGREEMENT_INSTRUMENTS = {
    "notation": "Notation (rules)",
    "groundedness": "Groundedness (RAGAS)",
    "didactic": "Didactic (judge)",
}


def read_automatic(root: Path | None) -> tuple[Path, str] | None:
    """The one `scripts/automatic_coding_result.py` run under `root`, and its id."""
    if root is None:
        return None
    runs = [p for p in sorted(root.glob("*")) if (p / "agreement.csv").is_file()]
    if len(runs) != 1:
        raise TableError(f"{root} holds {len(runs)} automatic_coding_result runs; name exactly one")
    return runs[0], run_id_of(runs[0])


def coding_agreement_table(rows: Sequence[Mapping[str, str]], run_id: str) -> str:
    """Each automatic instrument against the author's blind coding, per criterion (D129).

    The overall row is left out on purpose: criteria that almost never change value
    inflate it, and the per-criterion rows are the reading the thesis reports.
    """
    body = []
    for row in rows:
        if row["criterion"] == "overall_not_reported":
            continue
        criterion = (
            "step supported"
            if row["criterion"] == "fondatezza"
            else row["criterion"].replace("_", " ")
        )
        body.append(
            [
                escape(AGREEMENT_INSTRUMENTS[row["instrument"]]),
                escape(criterion),
                row["boxes"],
                row["share"],
                row["kappa"] or "---",
                row["author_rare"],
                row["tool_rare"],
            ]
        )
    if not body:
        raise TableError("the automatic_coding_result run carries no agreement rows")
    return table(
        caption=(
            "Agreement between each automatic instrument and my blind coding of "
            "ten solutions, per criterion. The last two columns count how often each marks "
            "the value the criterion is about --- a non-conforming convention, a supported "
            "step, a present indicator --- which is where agreement is informative."
        ),
        label="tab:coding-agreement",
        column_spec=(
            ">{\\raggedright\\arraybackslash}p{0.2\\textwidth}"
            ">{\\raggedright\\arraybackslash}p{0.26\\textwidth}rrrrr"
        ),
        header=[
            "Instrument",
            "Criterion",
            "Boxes",
            "Agreement",
            "Kappa",
            stacked("Coder", "rare"),
            stacked("Tool", "rare"),
        ],
        rows=body,
        run_id=run_id,
        font="\\footnotesize",
        column_separation="3pt",
        note=(
            "Kappa is not defined where both coders used a single value. Boxes the rules "
            "left undecided are excluded. The overall agreement is not reported: criteria "
            "that almost never change value would inflate it (D129)."
        ),
    )


def claim_grammar_table() -> str:
    """The claim grammar of the verifier, read from the code that enforces it.

    Not from a run: the grammar is a property of the commit, so the table names the
    commit rather than a run, and `tests/test_make_tables.py` fails when the shipped
    file no longer matches what the code would write.
    """
    from linalg_rag.types import ClaimKind
    from linalg_rag.verification.schema import (
        ANSWER_OPERAND,
        OPTIONAL_OPERANDS,
        REQUIRED_OPERANDS,
        TAUTOLOGY_PRONE,
    )

    def names(operands: Any) -> str:
        return escape(", ".join(sorted(o.value for o in operands))) or "---"

    body = []
    for kind in ClaimKind:
        if kind not in REQUIRED_OPERANDS:
            body.append([escape(kind.value), "\\multicolumn{4}{l}{no dispatch: always abstains}"])
            continue
        answer = ANSWER_OPERAND.get(kind)
        body.append(
            [
                escape(kind.value),
                names(REQUIRED_OPERANDS[kind]),
                names(OPTIONAL_OPERANDS.get(kind, ())),
                escape(answer.value) if answer is not None else "---",
                "yes" if kind in TAUTOLOGY_PRONE else "",
            ]
        )
    return table(
        caption=(
            "The claim grammar: for every claim kind, the operands a claim must and may "
            "carry, the operand that holds the asserted answer when a claim is matched to "
            "a benchmark's reference, and whether a claim that repeats one operand in "
            "another is refused as a tautology."
        ),
        label="tab:claim-grammar",
        column_spec=(
            ">{\\raggedright\\arraybackslash}p{0.26\\textwidth}"
            ">{\\raggedright\\arraybackslash}p{0.25\\textwidth}"
            ">{\\raggedright\\arraybackslash}p{0.2\\textwidth}"
            ">{\\raggedright\\arraybackslash}p{0.13\\textwidth}l"
        ),
        header=["Kind", "Required", "Optional", "Answer", stacked("Tauto-", "logy")],
        rows=body,
        run_id="none: read from verification/schema.py at the commit",
        font="\\scriptsize",
        column_separation="3pt",
    )


#: The prompts the final runs used, in the order Appendix E prints them. The
#: formalisation prompt is version 17, the one every final run read; the current
#: `formalise.yaml` is version 19, tried and withdrawn, and is not printed.
PROMPT_FILES = (
    "prompts/generation/solve.yaml",
    "prompts/generation/formalise_v17.yaml",
    "eval_sets/judge/rubric.yaml",
    "prompts/agent/search_turn.yaml",
    "prompts/agent/verify_turn.yaml",
    "prompts/agent/loop_notes.yaml",
)
#: The coding grids of Chapter 10, printed in Appendix D.
GRID_FILES = ("eval_sets/didactic/rubric.yaml", "eval_sets/notation/rubric.yaml")
#: The automatic instruments of D129, D130 and D142 whose instructions live in the script.
JUDGE_SCRIPTS = (
    "scripts/didactic_judge.py",
    "scripts/syllabus_judge.py",
    "scripts/method_judge.py",
)
#: Fields that describe the file rather than being sent to a model.
_PROMPT_METADATA = {"version", "provenance", "language", "candidate_kinds"}


#: Characters the monospace font of the thesis does not carry, and what the
#: listings print instead so that nothing is dropped in silence.
_MONO_SUBSTITUTES = {"⊥": "_|_"}


def _wrapped(text: str, width: int = 78) -> str:
    """Lines no wider than the page holds in monospace, each continuation kept at
    the indentation of the line it continues."""
    import textwrap

    for character, substitute in _MONO_SUBSTITUTES.items():
        text = text.replace(character, substitute)
    lines = []
    for line in text.rstrip().splitlines():
        indent = line[: len(line) - len(line.lstrip())]
        lines.extend(
            textwrap.wrap(line, width, initial_indent="", subsequent_indent=indent) or [""]
        )
    return "\n".join(lines)


def prompt_listing(relative: str) -> str:
    """One prompt file as the model receives it, field by field, verbatim."""
    import yaml

    payload = yaml.safe_load((REPO / relative).read_text(encoding="utf-8"))
    parts = [
        f"% Generated by scripts/make_tables.py from {relative}. Do not edit: re-run the script.",
        f"\\paragraph{{\\texttt{{{escape(relative)}}}, version {payload.get('version', '?')}.}}",
    ]
    for key, value in payload.items():
        if key in _PROMPT_METADATA or value in (None, "", [], {}):
            continue
        text = (
            value
            if isinstance(value, str)
            else yaml.safe_dump(value, allow_unicode=True, sort_keys=False, width=70)
        )
        parts.append(f"\\noindent\\textit{{{escape(str(key))}}}")
        parts.append("{\\small\n\\begin{verbatim}\n" + _wrapped(text) + "\n\\end{verbatim}\n}")
    return "\n".join(parts) + "\n"


def judge_listing(relative: str) -> str:
    """The instruction template of one automatic judge, read from its script.

    Printed as the template, with its placeholders: the grid and the checklist it
    receives are printed from their own files.
    """
    import ast

    tree = ast.parse((REPO / relative).read_text(encoding="utf-8"))
    template = next(
        node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "INSTRUCTIONS" for t in node.targets)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    )
    return (
        f"% Generated by scripts/make_tables.py from {relative}. Do not edit: re-run the script.\n"
        f"\\paragraph{{\\texttt{{{escape(relative)}}}.}}\n"
        "{\\small\n\\begin{verbatim}\n" + _wrapped(template) + "\n\\end{verbatim}\n}\n"
    )


def code_tables() -> dict[str, str]:
    """The tables read from versioned files rather than from runs: grammar and prompts."""
    built = {"claim_grammar.tex": claim_grammar_table()}
    for relative in PROMPT_FILES:
        built[f"prompt_{Path(relative).stem}.tex"] = prompt_listing(relative)
    for relative in GRID_FILES:
        built[f"grid_{Path(relative).parent.name}.tex"] = prompt_listing(relative)
    for relative in JUDGE_SCRIPTS:
        built[f"prompt_{Path(relative).stem}.tex"] = judge_listing(relative)
    return built


def automatic_tables(root: Path | None) -> dict[str, str]:
    """The two tables of the automatic codings, when their run is named."""
    automatic = read_automatic(root)
    if automatic is None:
        return {}
    run, run_id = automatic
    return {
        "coding_agreement.tex": coding_agreement_table(read_rows(run, "agreement.csv"), run_id),
        "syllabus_attribution.tex": syllabus_attribution_table(
            read_rows(run, "syllabus.csv"), read_rows(run, "attribution.csv"), run_id
        ),
    }


def syllabus_attribution_table(
    syllabus: Sequence[Mapping[str, str]], attribution: Sequence[Mapping[str, str]], run_id: str
) -> str:
    """Syllabus conformity (D130) and retrieval attribution (D37), per configuration."""
    attributed = {row["arm"]: row for row in attribution}
    order = list(DIDACTIC_ARM_LABELS)
    body = []
    for row in sorted(syllabus, key=lambda r: order.index(r["arm"]) if r["arm"] in order else 99):
        arm = row["arm"]
        body.append(
            [
                escape(DIDACTIC_ARM_LABELS.get(arm, arm)),
                row["solutions"],
                row["solutions_without_outcome"],
                row["invocations"],
                row["in_checklist"],
                row["not_in_checklist"],
                row["solutions_with_unmatched"],
                attributed[arm]["attributed"] if arm in attributed else "---",
            ]
        )
    return table(
        caption=(
            "Syllabus conformity and retrieval attribution per configuration. An invocation "
            "is a result, definition or method a solution uses, mapped by an LLM judge onto "
            "the checklist of the course programme; one with no entry is outside the "
            "checklist, not necessarily outside the programme. Attribution counts the "
            "solutions that refer explicitly to the course material."
        ),
        label="tab:syllabus-attribution",
        column_spec="l" + "r" * 7,
        header=[
            "Configuration",
            "Solutions",
            stacked("No", "outcome"),
            "Invocations",
            stacked("In", "checklist"),
            stacked("Not in", "checklist"),
            stacked("Solutions with", "one not in it"),
            "Attributed",
        ],
        rows=body,
        run_id=run_id,
        font="\\footnotesize",
        column_separation="3pt",
        note=(
            "Syllabus conformity is automatic and not validated against a human coding. "
            "Attribution uses the cue list written for this thesis."
        ),
    )


# ---------------------------------------------------------------------------
# Adherence to the book's method, with and without retrieval (D142)
# ---------------------------------------------------------------------------

#: How the tables name a generator and a configuration of `method_result.py`.
METHOD_PAIR_LABELS = {"nemotron": "Nemotron-3-Super", "llama": "Llama-3.3-70B"}
METHOD_ARM_LABELS = {"no_retrieval": "Without retrieval", "retrieval": "With retrieval"}


def read_method(root: Path | None) -> tuple[Path, str] | None:
    """The one `scripts/method_result.py` run under `root`, and its id."""
    if root is None:
        return None
    runs = [p for p in sorted(root.glob("*")) if (p / "method_adherence.csv").is_file()]
    if len(runs) != 1:
        raise TableError(f"{root} holds {len(runs)} method_result runs; name exactly one")
    return runs[0], run_id_of(runs[0])


def _pair_order(pair: str) -> tuple[int, str]:
    order = list(METHOD_PAIR_LABELS)
    return (order.index(pair) if pair in order else len(order), pair)


def method_tables(root: Path | None) -> dict[str, str]:
    """The tables of the method run: shares, paired test, validation, and the cross."""
    found = read_method(root)
    if found is None:
        return {}
    run, run_id = found
    extra: dict[str, Any] = json.loads((run / "method_adherence.json").read_text(encoding="utf-8"))
    judge = escape(str(extra["judge"]))
    shares = sorted(
        read_rows(run, "method_adherence.csv"),
        key=lambda r: (_pair_order(r["pair"]), list(METHOD_ARM_LABELS).index(r["arm"])),
    )
    paired = sorted(
        read_rows(run, "method_adherence_pairs.csv"), key=lambda r: _pair_order(r["pair"])
    )
    cross = read_rows(run, "method_adherence_cross.csv")
    both = read_rows(run, "method_adherence_sound_both.csv")

    def generator(pair: str) -> str:
        return escape(METHOD_PAIR_LABELS.get(pair, pair))

    adherence = table(
        caption=(
            "Adherence to the method of the book's worked solution, per generator and "
            "configuration: the solutions the judge reads as reaching the answer by the "
            "book's method, over those it could compare."
        ),
        label="tab:method-adherence",
        column_spec="ll" + "r" * 5,
        header=[
            "Generator",
            "Configuration",
            "Solutions",
            stacked("No", "verdict"),
            "Comparable",
            stacked("Same", "method"),
            "Share",
        ],
        rows=[
            [
                generator(r["pair"]),
                escape(METHOD_ARM_LABELS[r["arm"]]),
                r["solutions"],
                r["undecided"],
                r["comparable"],
                r["same"],
                f"{float(r['same_share']):.3f}" if r["same_share"] else "---",
            ]
            for r in shares
        ],
        run_id=run_id,
        font="\\footnotesize",
        note=f"Judge: {judge}. The same items in every row.",
    )
    pairs = table(
        caption=(
            "The two configurations of each generator compared on the same items: the items "
            "comparable in both, those where only one configuration follows the book's "
            "method, and the exact McNemar test."
        ),
        label="tab:method-paired",
        column_spec="l" + "r" * 4,
        header=[
            "Generator",
            stacked("Comparable", "in both"),
            stacked("Same method only", "with retrieval"),
            stacked("Same method only", "without retrieval"),
            "$p$",
        ],
        rows=[
            [
                generator(r["pair"]),
                r["both_comparable"],
                r["only_retrieval"],
                r["only_no_retrieval"],
                f"{float(r['p']):.4f}",
            ]
            for r in paired
        ],
        run_id=run_id,
        font="\\footnotesize",
        note="The verdict is read on Nemotron-3-Super; Llama-3.3-70B is a replication.",
    )
    v = extra["validation"]

    def shown(value: Any) -> str:
        return (
            "---" if value is None else (f"{value:.3f}" if isinstance(value, float) else str(value))
        )

    validation = table(
        caption=(
            "Agreement between the judge and my blind coding of the validation solutions, "
            "on the book's method against any other verdict."
        ),
        label="tab:method-validation",
        column_spec="r" * 6,
        header=[
            stacked("Solutions", "coded"),
            stacked("Decided", "by both"),
            "Agreement",
            "Kappa",
            stacked("Same method,", "coder"),
            stacked("Same method,", "judge"),
        ],
        rows=[
            [
                shown(v["solutions"]),
                shown(v["both_decided"]),
                shown(v["agreement"]),
                shown(v["kappa"]),
                shown(v["author_same"]),
                shown(v["judge_same"]),
            ]
        ],
        run_id=run_id,
        font="\\footnotesize",
        note=f"Judge: {judge}.",
    )
    crossed = table(
        caption=(
            "The validator's judgement of each solution crossed with the method verdict, "
            "per generator, stratum and configuration, as a description without a verdict."
        ),
        label="tab:method-cross",
        column_spec="lll" + "r" * 5,
        header=[
            "Generator",
            "Stratum",
            "Configuration",
            stacked("Sound,", "same"),
            stacked("Sound,", "different"),
            stacked("Unsound,", "same"),
            stacked("Unsound,", "different"),
            stacked("Left", "out"),
        ],
        rows=[
            [
                generator(r["pair"]),
                escape(r["stratum"].replace("_", " ")),
                escape(METHOD_ARM_LABELS[r["arm"]]),
                r["sound_same"],
                r["sound_different"],
                r["unsound_same"],
                r["unsound_different"],
                r["left_out"],
            ]
            for r in sorted(
                cross,
                key=lambda r: (
                    _pair_order(r["pair"]),
                    r["stratum"],
                    list(METHOD_ARM_LABELS).index(r["arm"]),
                ),
            )
        ],
        run_id=run_id,
        font="\\footnotesize",
        column_separation="3pt",
        note=(
            "Left out: no validator judgement, or no comparable method verdict. "
            "Correctness is never aggregated across strata."
        ),
    )
    sound_both = table(
        caption=(
            "Items the validator judges sound in both configurations and the judge can "
            "compare in both: how many change method from one configuration to the other."
        ),
        label="tab:method-sound-both",
        column_spec="ll" + "r" * 5,
        header=[
            "Generator",
            "Stratum",
            stacked("Sound and comparable", "in both"),
            stacked("Method", "differs"),
            stacked("To the book's", "with retrieval"),
            stacked("Away from it", "with retrieval"),
            stacked("Left", "out"),
        ],
        rows=[
            [
                generator(r["pair"]),
                escape(r["stratum"].replace("_", " ")),
                r["sound_comparable_in_both"],
                r["method_differs"],
                r["to_book_with_retrieval"],
                r["from_book_with_retrieval"],
                r["left_out"],
            ]
            for r in sorted(both, key=lambda r: (_pair_order(r["pair"]), r["stratum"]))
        ],
        run_id=run_id,
        font="\\footnotesize",
        column_separation="3pt",
        note=(
            "A description, without a verdict. The last two figures split the changes by "
            "direction: the solution with retrieval follows the book's method and the one "
            "without does not, or the reverse."
        ),
    )
    return {
        "method_adherence.tex": adherence,
        "method_paired.tex": pairs,
        "method_validation.tex": validation,
        "method_cross.tex": crossed,
        "method_sound_both.tex": sound_both,
    }


#: The configurations of D144, in the order the thesis reads them, with the names
#: the results chapters already give them.
D144_CONFIGS = {
    "rq1_baseline_fixed": ("RQ1", "baseline fixed"),
    "rq1_unit_atomic": ("RQ1", "unit atomic"),
    "rq1_unit_couples": ("RQ1", "unit couples"),
    "rq1_unit_overflow": ("RQ1", "unit overflow"),
    "rq2_control": ("RQ2", "fixed pipeline (control)"),
    "rq2_loop": ("RQ2", "loop, every step verified"),
    "rq4_book_order": ("RQ4", "long context, book order"),
    "rq4_relevant_first": ("RQ4", "long context, cited first"),
    "rq4_relevant_middle": ("RQ4", "long context, cited in the middle"),
    "rq4_relevant_last": ("RQ4", "long context, cited last"),
    "rq5_nemotron_noret": ("RQ5", "Nemotron-3-Super, no retrieval"),
    "rq5_nemotron_ret": ("RQ5", "Nemotron-3-Super, retrieval"),
    "rq5_commercial_noret": ("RQ5", "GPT-5.2, no retrieval"),
    "rq5_commercial_ret": ("RQ5", "GPT-5.2, retrieval"),
    "rq5_qwen3_noret": ("RQ5", "Qwen3-235B-A22B, no retrieval"),
    "rq5_qwen3_ret": ("RQ5", "Qwen3-235B-A22B, retrieval"),
    "rq5_small_open_noret": ("RQ5", "Llama-3.3-70B, no retrieval"),
    "rq5_small_open_ret": ("RQ5", "Llama-3.3-70B, retrieval"),
}
D144_MEASURES = {
    "notation": "Notation",
    "syllabus": "Syllabus",
    "didactic": "Didactic",
    "method": "Method",
}


def _p_value(raw: str) -> str:
    """Four decimals, and a bound where four decimals would print a zero."""
    if not raw:
        return "---"
    return "$<$0.0001" if float(raw) < 0.0001 else f"{float(raw):.4f}"


def d144_tables(root: Path | None) -> dict[str, str]:
    """The three tables of `scripts/d144_result.py`: shares, tests, repeatability."""
    if root is None:
        return {}
    runs = [p for p in sorted(root.glob("*")) if (p / "d144_rates.csv").is_file()]
    if len(runs) != 1:
        raise TableError(f"{root} holds {len(runs)} d144_result runs; name exactly one")
    run, run_id = runs[0], run_id_of(runs[0])
    rates = {(r["config"], r["measure"]): r for r in read_rows(run, "d144_rates.csv")}

    def label(config: str) -> str:
        return escape(D144_CONFIGS[config][1])

    def share(config: str, measure: str) -> list[str]:
        row = rates.get((config, measure))
        if row is None or not row["share"]:
            return ["---", "---"]
        return [f"{float(row['share']):.3f}", row["decided"]]

    shares = table(
        caption=(
            "Curricular alignment and didactic quality across the configurations of RQ1, "
            "RQ2, RQ4 and RQ5: for each yes/no measure, the share of solutions with a yes "
            "over those the instrument decided."
        ),
        label="tab:d144-rates",
        # The configuration wraps: as a plain column its longest name pushed the table
        # past the margin.
        column_spec="l" + ">{\\raggedright\\arraybackslash}p{0.23\\textwidth}" + "r" * 8,
        header=[
            "RQ",
            "Configuration",
            *(
                cell
                for name in D144_MEASURES.values()
                for cell in (stacked(name, "share"), stacked(name, "decided"))
            ),
        ],
        rows=[
            [D144_CONFIGS[c][0], label(c), *(x for m in D144_MEASURES for x in share(c, m))]
            for c in D144_CONFIGS
        ],
        run_id=run_id,
        font="\\footnotesize",
        column_separation="3pt",
        note=(
            "Notation: no breach of the conventions other than matrices. Syllabus: every "
            "result the solution invokes has a checklist entry. Didactic: a strict majority "
            "of the steps says why (strategy). Method: the book's method. The RAG arm of RQ4 "
            "is the Nemotron-3-Super row with retrieval. The method judge does not read "
            "Qwen3-235B-A22B, of its own family."
        ),
    )
    tests_rows = read_rows(run, "d144_tests.csv")
    tests = table(
        caption=(
            "The comparisons fixed before the data were read: the items both sides decided, "
            "those with a yes on one side only, and the exact McNemar test. RQ2 is described "
            "without a test."
        ),
        label="tab:d144-tests",
        column_spec="l" + 2 * ">{\\raggedright\\arraybackslash}p{0.2\\textwidth}" + "l" + "r" * 4,
        header=[
            "RQ",
            "Configuration",
            "Against",
            "Measure",
            stacked("Decided", "by both"),
            stacked("Yes only", "first"),
            stacked("Yes only", "second"),
            "$p$",
        ],
        rows=[
            [
                r["question"],
                label(r["left"]),
                label(r["right"]),
                D144_MEASURES[r["measure"]],
                r["both"],
                r["only_left"],
                r["only_right"],
                _p_value(r["p"]),
            ]
            for r in tests_rows
        ],
        run_id=run_id,
        font="\\footnotesize",
        column_separation="3pt",
        note=(
            "Twenty-four tests, without correction: about one value below 0.05 is expected "
            "by chance."
        ),
    )
    repeat = table(
        caption=(
            "The same solutions judged three times: three configurations returned identical "
            "solutions, and the yes/no of each measure is compared between them."
        ),
        label="tab:d144-repeat",
        column_spec="lll" + "r" * 2,
        header=["Measure", "First", "Second", stacked("Decided", "by both"), "Disagree"],
        rows=[
            [
                D144_MEASURES[r["measure"]],
                label(r["first"]),
                label(r["second"]),
                r["both"],
                r["disagree"],
            ]
            for r in read_rows(run, "d144_repeatability.csv")
        ],
        run_id=run_id,
        font="\\footnotesize",
        note=(
            "The notation rules are deterministic; the three other measures are judged by a "
            "language model at temperature zero."
        ),
    )
    return {"d144_rates.tex": shares, "d144_tests.tex": tests, "d144_repeat.tex": repeat}


def alignment_tables(root: Path | None) -> dict[str, str]:
    """Whichever of the two alignment tables the run has rows for."""
    alignment = read_alignment(root)
    if alignment is None:
        return {}
    notation, grounded, run_id = alignment
    built = {}
    if notation:
        built["notation.tex"] = notation_table(notation, run_id)
    if grounded:
        built["groundedness.tex"] = groundedness_table(grounded, run_id)
    return built


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("docs/tables"))
    parser.add_argument(
        "--rq1-control-root",
        type=Path,
        default=None,
        help=(
            "directory holding the no-retrieval GAL run (results/rq3_gal_final); the "
            "downstream chapter extract carries it as a row and is not built without it"
        ),
    )
    parser.add_argument(
        "--rq1-embedder-root",
        type=Path,
        default=None,
        help="directory of RQ1's second-encoder sweep (results/rq1_embedder), D87",
    )
    parser.add_argument(
        "--rq1-conditional-root",
        type=Path,
        default=None,
        help=(
            "directory holding exactly one D101 conditional join "
            "(results/rq1_downstream_conditional)"
        ),
    )
    parser.add_argument(
        "--retrieval-v2-root",
        type=Path,
        default=None,
        help=(
            "directory of retrieval-v2 results (results/retrieval_v2), D97--D99. No "
            "default, for the reason the RQ1 roots have none."
        ),
    )
    parser.add_argument(
        "--rq1-downstream-root",
        type=Path,
        default=None,
        help=(
            "directory of RQ1 downstream results (results/rq1_downstream). No default "
            "and no search, for the reason --rq1-root has none: a table built from "
            "whatever happened to be on disk is a table nobody chose."
        ),
    )
    parser.add_argument(
        "--rq1-root",
        type=Path,
        default=None,
        help=(
            "directory of RQ1 arm results (results/rq1). No default and no search, "
            "for the same reason as --rq3-run: a plumbing smoke run must not be able "
            "to generate a thesis table by accident."
        ),
    )
    parser.add_argument(
        "--rq4-report-root",
        type=Path,
        default=None,
        help=(
            "directory holding exactly one scripts/rq4_report.py run "
            "(results/rq4_report), D115. No default, for the reason the RQ1 roots "
            "have none."
        ),
    )
    parser.add_argument(
        "--automatic-root",
        type=Path,
        default=None,
        help="directory holding exactly one scripts/automatic_coding_result.py run (D129)",
    )
    parser.add_argument(
        "--method-root",
        type=Path,
        default=None,
        help="directory holding exactly one scripts/method_result.py run (D142)",
    )
    parser.add_argument(
        "--d144-root",
        type=Path,
        default=None,
        help="directory holding exactly one scripts/d144_result.py run (D144)",
    )
    parser.add_argument(
        "--rq5-report-root",
        type=Path,
        default=None,
        help=(
            "directory holding exactly one scripts/rq5_report.py run "
            "(results/rq5_report), D116. No default, for the reason the RQ1 roots "
            "have none."
        ),
    )
    parser.add_argument(
        "--didactic-root",
        type=Path,
        default=None,
        help="directory holding exactly one scripts/didactic_result.py run (D123)",
    )
    parser.add_argument(
        "--rq4-price-list",
        type=Path,
        default=None,
        help=(
            "JSON declaring provider, model, date, source, currency and the two "
            "per-million rates; without it the RQ4 table reports tokens only (D109)"
        ),
    )
    parser.add_argument(
        "--alignment-root",
        type=Path,
        default=None,
        help="directory holding exactly one scripts/alignment_result.py run (D124)",
    )
    parser.add_argument(
        "--rq2-report-root",
        type=Path,
        default=None,
        help=(
            "directory holding exactly one scripts/rq2_report.py run "
            "(results/rq2_report), D121. No default, for the reason the RQ1 roots "
            "have none."
        ),
    )
    parser.add_argument(
        "--rq2-open-report-root",
        type=Path,
        default=None,
        help="directory holding exactly one scripts/rq2_open_report.py run (D138)",
    )
    parser.add_argument(
        "--rq3-run",
        type=Path,
        default=None,
        help=(
            "directory of the RQ3 run to build the correctness table from. No default "
            "and no search: RQ3 runs live under a different root from corpus_stats, and "
            "until an LLM backend exists the only run that can be produced is the "
            "scripted-stub smoke run, which must not be able to generate a thesis table "
            "by accident."
        ),
    )
    parser.add_argument(
        "--rq3-leg",
        default="umath",
        choices=("umath", "ugmath", "gal"),
        help=(
            "which leg of the RQ3 run to build tables from. U-MATH is what answers "
            "RQ3 (D22); GAL is the course's own set, run last and reported apart (D36), "
            "so which one a table came from must be stated rather than inferred."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        run = latest_run(args.results_root)
    except TableError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    run_id = run_id_of(run)

    built = {
        "corpus_documents.tex": documents_table(read_rows(run, "documents.csv"), run_id),
        "corpus_severance.tex": severance_table(read_rows(run, "severance_curve.csv"), run_id),
        "benchmark_answer_types.tex": benchmark_table(read_rows(run, "benchmarks.csv"), run_id),
    }
    rq1 = rq1_tables_from(args)
    if rq1 is None:
        return 2
    built.update(rq1)
    v2 = retrieval_v2_tables(args.retrieval_v2_root)
    if v2 is None:
        return 2
    built.update(v2)
    rq4 = read_rq4(args.rq4_report_root)
    if rq4 is not None:
        built["rq4_long_context.tex"] = rq4_long_context_table(
            *rq4, prices=read_price_list(args.rq4_price_list)
        )
    didactic = read_didactic(args.didactic_root)
    if didactic is not None:
        built["didactic.tex"] = didactic_table(*didactic)
    built.update(alignment_tables(args.alignment_root))
    built.update(automatic_tables(args.automatic_root))
    built.update(method_tables(args.method_root))
    built.update(d144_tables(args.d144_root))
    built.update(code_tables())
    rq5 = read_rq5(args.rq5_report_root)
    if rq5 is not None:
        rq5_rows, rq5_verdicts, rq5_run = rq5
        built["rq5_models.tex"] = rq5_models_table(rq5_rows, rq5_run)
        built["rq5_sensitivity.tex"] = rq5_sensitivity_table(rq5_verdicts, rq5_run)
        built["rq5_qwen_sensitivity.tex"] = rq5_sensitivity_table(
            rq5_verdicts, rq5_run, pair="commercial-qwen3"
        )
    rq2 = read_rq2(args.rq2_report_root)
    if rq2 is not None:
        rows, verdicts, rq2_run = rq2
        built["rq2_arms.tex"] = rq2_arms_table(rows, rq2_run)
        built["rq2_curve.tex"] = rq2_curve_table(verdicts, rq2_run)
        built["rq2_behaviour.tex"] = rq2_behaviour_table(verdicts, rq2_run)
    built.update(rq2_open_tables(args.rq2_open_report_root))
    if args.rq3_run is not None:
        built.update(rq3_tables(args.rq3_run, str(args.rq3_leg)))

    for name, text in built.items():
        check_preamble(text, name)

    args.out.mkdir(parents=True, exist_ok=True)
    for name, text in built.items():
        (args.out / name).write_text(strip_decision_ids(text), encoding="utf-8")

    print(f"wrote {len(built)} tables to {args.out} from run {run_id}", file=sys.stderr)
    for name in built:
        print(f"  {name}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
