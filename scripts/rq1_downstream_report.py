"""RQ1's downstream half, read with its denominators in front of it (D91).

    python scripts/rq1_downstream_report.py

**What it answers.** RQ1 asks whether structure-aware chunking beats fixed size
*jointly on retrieval metrics and downstream answer correctness*. The retrieval
half is `rq1_retrieval.py`; this reads what the arms then produced, per
`(stratum, instrument)` and never across them (D1), against the arm that
retrieves nothing (D83).

**Denominators, always, and beside the rate rather than under it.** The CAS
abstains on most GAL items, so an accuracy "over decided" can rest on forty
items out of two hundred. A rate whose denominator is not shown invites a
comparison the sample cannot support --- which is the same failure D81 retired
for retrieval ratios, one measurement along.

**A standard error is printed with each rate** for exactly that reason. It is the
binomial `sqrt(p(1-p)/n)`, which assumes items are independent and identically
hard; they are not, so it is a *floor* on the uncertainty and is labelled as
one. It is here to separate "these arms differ" from "these arms differ by less
than one standard error", which is a distinction prose gets wrong when the
numbers are printed bare.

**Three refusals.** A run marked `limited` is excluded: it exists to exercise the
chain and no figure from it is reportable. A run with no report is named rather
than skipped. And the control is read from RQ3's own GAL run, not recomputed ---
that run is the control arm, and a second computation of it would answer about
itself.
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any, NamedTuple

_ROOT = Path(__file__).resolve().parent.parent

#: The ceiling a result file means when it does not name one. Every downstream
#: pass before 2026-09-11 ran under `CONTEXT_CHARACTERS` = 8,000 and recorded it
#: only in the manifest notes; reading the absent field as that value is a
#: statement about those runs, checkable in their manifests, not a guess.
LEGACY_CEILING = 8000

#: Reported in this order, and the two instruments are never merged (D1).
STRATA = ("fully_verifiable", "partially_verifiable", "not_verifiable")
INSTRUMENTS = ("cas", "llm_judge")


class Cell(NamedTuple):
    """One arm's figure for one stratum and instrument, with its sample."""

    arm: str
    size: int | None
    stratum: str
    instrument: str
    correct: int
    decided: int
    undecided: int
    items: int
    #: The retrieval cut-off. LAST and defaulted so a positional construction
    #: stays valid, and PRESENT because two cells at one budget and different
    #: `k` printed as identical-looking rows until 2026-09-11 --- the invisible
    #: parameter D81 exists to refuse, one table along.
    k: int | None = None
    #: Characters of retrieved text allowed into the prompt. A third condition
    #: parameter beside budget and `k` (D95): the `k=20` pass at 8,000 characters
    #: delivered about the `k=5` volume, so a cell without its ceiling is not
    #: interpretable.
    ceiling: int | None = None
    #: What the RETRIEVER was asked: the exercise statement, or the generator's
    #: reformulated query (D99, D100). A fourth condition parameter, added the
    #: day the first reformulated cell ran at the same budget, cut-off and
    #: ceiling as an existing one --- without it the two would have printed as
    #: one row, averaging two conditions into a figure belonging to neither.
    query: str = "statement"

    @property
    def accuracy(self) -> float | None:
        return self.correct / self.decided if self.decided else None

    @property
    def standard_error(self) -> float | None:
        """A FLOOR on the uncertainty: binomial, so it assumes items are
        independent and equally hard, and they are neither."""
        if not self.decided or self.accuracy is None:
            return None
        return math.sqrt(self.accuracy * (1 - self.accuracy) / self.decided)


def _rows(
    payload: dict[str, Any],
    arm: str,
    size: int | None,
    k: int | None = None,
    ceiling: int | None = None,
    query: str = "statement",
) -> Iterator[Cell]:
    for row in payload.get("report") or ():
        yield Cell(
            arm=arm,
            size=size,
            k=k,
            ceiling=ceiling,
            query=query,
            stratum=str(row["stratum"]),
            instrument=str(row["instrument"]),
            correct=int(row["n_correct"]),
            decided=int(row["n_correct"]) + int(row["n_incorrect"]),
            undecided=int(row["n_undecided"]),
            items=int(row["n_items"]),
        )


def read_downstream(root: Path) -> tuple[list[Cell], list[str]]:
    """Every scored downstream cell, and the runs deliberately left out."""
    cells: list[Cell] = []
    skipped: list[str] = []
    for path in sorted(root.rglob("correctness_downstream.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        arm = str(payload.get("arm", "?")).removeprefix("rq1_downstream_")
        if payload.get("limited"):
            skipped.append(f"{arm} (budget {payload.get('size')}): LIMITED, not reportable")
            continue
        if not payload.get("report"):
            skipped.append(f"{arm}: no report --- {payload.get('reason')}")
            continue
        cells.extend(
            _rows(
                payload,
                arm,
                payload.get("size"),
                payload.get("k"),
                payload.get("context_characters", LEGACY_CEILING),
                # Absent means the statement: every pass before 2026-09-13 was
                # retrieved with it, and their manifests say so.
                str(payload.get("query_formulation", "statement")),
            )
        )
    return cells, skipped


def read_control(root: Path) -> list[Cell]:
    """The arm that retrieves nothing (D83), from RQ3's own GAL run."""
    cells: list[Cell] = []
    for path in sorted(root.rglob("correctness_gal.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("report"):
            cells.extend(_rows(payload, "NO RETRIEVAL", None))
    return cells


def _show(cell: Cell) -> str:
    if cell.accuracy is None:
        return f"{'---':>7}  {'':>7}  0 decisi"
    error = cell.standard_error
    return (
        f"{cell.accuracy:>7.3f}  +-{error:>5.3f}  {cell.decided:>3} decisi "
        f"({cell.correct}/{cell.decided}), {cell.undecided} indecisi su {cell.items}"
    )


def main() -> int:
    results = _ROOT / "results"
    cells, skipped = read_downstream(results / "rq1_downstream")
    control = read_control(results / "rq3_gal_final")
    if not cells:
        print(f"no downstream runs under {results / 'rq1_downstream'}", file=sys.stderr)
        return 2

    # A cell is (budget, cut-off, ceiling): two runs of one arm that differ in
    # any of the three are two conditions.
    conditions = sorted(
        {(c.size, c.k, c.ceiling, c.query) for c in cells if c.size is not None}, key=str
    )
    arms = sorted({c.arm for c in cells})
    print(f"bracci: {', '.join(arms)}")
    print(f"celle (budget, k, tetto, query): {conditions}")
    for line in skipped:
        print(f"  ESCLUSA: {line}")
    print(
        "\n+- e' l'errore standard binomiale: un PAVIMENTO sull'incertezza, perche'"
        "\n   assume item indipendenti e ugualmente difficili, e non lo sono.\n"
    )

    for stratum in STRATA:
        for instrument in INSTRUMENTS:
            here = [c for c in cells if c.stratum == stratum and c.instrument == instrument]
            if not here:
                continue
            print(f"=== {stratum} / {instrument} ===")
            for c in [c for c in control if c.stratum == stratum and c.instrument == instrument]:
                print(f"  {'NESSUN RETRIEVAL':<18} {'':>6} {'':>4} {'':>10} {_show(c)}")
            for size, k, ceiling, query in conditions:
                for arm in arms:
                    for c in here:
                        if (c.arm, c.size, c.k, c.ceiling, c.query) == (
                            arm,
                            size,
                            k,
                            ceiling,
                            query,
                        ):
                            label = "riformulata" if query == "reformulated" else "enunciato"
                            print(
                                f"  {arm:<18} {size:>6} k={k!s:<3} ctx={ceiling!s:<6} "
                                f"{label:<11} {_show(c)}"
                            )
            print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
