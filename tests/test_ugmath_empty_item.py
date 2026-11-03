"""An item nobody could ask anything of must not be reported as one that failed.

The defect: `UGMathItem` accepted `variants=()`, and `evaluate_ugmath` scored
such an item `effective_accuracy=False`, `consistent=True`. The expression was
`n_verified == len(decided) and bool(decided)` --- the `bool(decided)` was put
there because somebody saw the empty case, and False was the wrong answer to it.

It is reachable from the loader, not only in theory: `load_ugmath` keeps a
variant only `if row.get(f"problem_v{n}")`, so a row whose three problem columns
are all empty yields an item with no variants and appends it anyway. Zero rows
in the shipped export are like that. The export is regenerable and has been
regenerated once already in this project, and the failure would be silent: a data
defect subtracted from reported accuracy, with nothing in the results saying an
item had been scored on nothing.

This is the module's own rule 1 --- "undecided is never folded into wrong" ---
broken one level below where the rule is applied.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
from pydantic import ValidationError

from linalg_rag.evaluation.benchmarks import (
    DECLARED_UGMATH_EXCLUSIONS,
    UGMathItem,
    UGMathVariant,
    load_ugmath,
    ugmath_exclusions,
)

COLUMNS = [
    "id",
    "topic",
    "subtopic",
    "level",
    *[f"{field}_v{n}" for n in (1, 2, 3) for field in ("problem", "answer", "answer_type")],
]


def write_csv(path: Path, rows: list[dict[str, str]]) -> Path:
    target = path / "ugmath.csv"
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in COLUMNS})
    return target


def row(item_id: str, *, problems: bool = True) -> dict[str, str]:
    payload = {"id": item_id, "topic": "matrices", "level": "1"}
    for n in (1, 2, 3):
        payload[f"problem_v{n}"] = f"Compute the rank, phrasing {n}." if problems else ""
        payload[f"answer_v{n}"] = '["2"]'
        payload[f"answer_type_v{n}"] = '["NV"]'
    return payload


class TestTheStateCannotExist:
    def test_an_item_with_no_variants_is_refused(self) -> None:
        with pytest.raises(ValidationError):
            UGMathItem(item_id="i", topic="t", variants=())

    def test_one_variant_is_enough(self) -> None:
        """The bound is a floor, not a requirement of three: the benchmark ships
        three, but an item that legitimately carries fewer is still scoreable."""
        item = UGMathItem(
            item_id="i",
            topic="t",
            variants=(UGMathVariant(variant=1, problem="p", answers=("2",), answer_types=("NV",)),),
        )
        assert item.n_variants == 1 if hasattr(item, "n_variants") else len(item.variants) == 1


class TestTheLoaderExcludesRatherThanScores:
    def test_a_row_with_no_problem_text_becomes_a_declared_exclusion(self, tmp_path: Path) -> None:
        """The exclusion is *returned*, so a run can record it beside its
        results. An exclusion that lives only inside the module is one a reader
        of the results cannot see."""
        path = write_csv(tmp_path, [row("good"), row("empty", problems=False)])
        reasons = ugmath_exclusions(path)
        assert "empty" in reasons
        assert "nothing to solve" in reasons["empty"]
        assert "good" not in reasons

    def test_the_excluded_row_does_not_reach_the_results(self, tmp_path: Path) -> None:
        path = write_csv(tmp_path, [row("good"), row("empty", problems=False)])
        loaded = load_ugmath(path)
        assert [item.item_id for item in loaded] == ["good"]

    def test_a_healthy_export_is_not_touched(self, tmp_path: Path) -> None:
        """The other half: a guard that excluded good rows would be worse than
        the defect."""
        path = write_csv(tmp_path, [row("a"), row("b")])
        # The curated exclusions travel with every call --- they name items of
        # the real export, not of this fixture --- so what must be empty is what
        # the *file* contributed.
        derived = set(ugmath_exclusions(path)) - set(DECLARED_UGMATH_EXCLUSIONS)
        assert derived == set()
        assert len(load_ugmath(path)) == 2


class TestTheCheckWouldHaveCaughtIt:
    def test_the_old_expression_returned_false_on_the_empty_set(self) -> None:
        """The defect itself, reproduced from the arithmetic rather than from
        memory: with no variants, `n_verified == len(decided)` is `0 == 0`, and
        the `and bool(decided)` that was meant to catch it turns True into
        False rather than into None."""
        decided: list[object] = []
        n_verified = 0
        old = n_verified == len(decided) and bool(decided)
        assert old is False, "the old form returned False for a question never asked"

    @pytest.mark.skipif(
        not Path("data/raw/ugmath_linear_algebra_test.csv").is_file(),
        reason="the benchmark export is not in this checkout",
    )
    def test_the_shipped_export_has_no_such_row(self) -> None:
        """Latent today, and recorded as such: the fix changes no figure now on
        disk. If this ever fails, the export has changed and the exclusion count
        moves with it."""
        path = Path("data/raw/ugmath_linear_algebra_test.csv")
        with path.open(newline="", encoding="utf-8") as handle:
            empty = [
                r["id"]
                for r in csv.DictReader(handle)
                if not any(r.get(f"problem_v{n}") for n in (1, 2, 3))
            ]
        assert empty == []
