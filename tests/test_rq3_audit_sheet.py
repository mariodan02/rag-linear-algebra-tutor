"""The blind coding sheet, and the one property that makes it worth anything.

`ANNOTATION-PROTOCOL.md` §3: a coder who sees the CAS verdict before deciding
whether a step is wrong is confirming the instrument, not auditing it, and one
who reads the judge's rationale first is coding the judge's opinion. The obvious
sheet --- refutations shown next to the steps they refuted --- would produce an
audit with no evidential value at all, so the blindness is tested rather than
intended.
"""

from __future__ import annotations

import csv
import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parent.parent
ITEMS = REPO / "eval_sets" / "gal" / "items.yaml"

# Every word a verdict could reach the coder through. `sound` covers the judge's
# `judge_sound` and its rationale; `abstained` and `undecided` are verdicts too
# --- knowing the CAS could not decide a step is knowing something about it.
#
# Matched on WORD BOUNDARIES, not as substrings. The problem statements are
# Italian, where "caso" contains "cas" and "sondaggio" contains "sond": a
# substring test passes on today's four items and fails on an unrelated one
# later, which is a test that reports a leak nobody caused.
VERDICT_WORDS = (
    "verified",
    "refuted",
    "abstained",
    "undecided",
    "judge",
    "sound",
    "cas",
    "verdict",
)


def _load() -> ModuleType:
    path = REPO / "scripts" / "rq3_audit_sheet.py"
    spec = importlib.util.spec_from_file_location("rq3_audit_sheet", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    """A synthetic run directory, with verdicts on every row.

    They are deliberately present and deliberately lurid: a sheet that leaked
    them would be caught by the assertions below, and one built from a run
    without verdicts would pass for the wrong reason.
    """
    from linalg_rag.evaluation.gal_evalset import load_gal_items

    items = list(load_gal_items(ITEMS))[:4]
    out = tmp_path / "run"
    out.mkdir()
    with (out / "steps_gal.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "item_id",
                "step_index",
                "is_final",
                "statement",
                "n_claims",
                "judge_is_sound",
                "judge_rationale",
            ]
        )
        for item in items:
            for index in range(3):
                writer.writerow(
                    [
                        item.item_id,
                        index,
                        index == 2,
                        f"synthetic step {index}",
                        1,
                        "False",
                        "the judge says this step is unsound and here is why",
                    ]
                )
    with (out / "results_gal.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["item_id", "stratum", "topic", "derivation_outcome", "cas_refuted", "judge_sound"]
        )
        for item in items:
            writer.writerow([item.item_id, item.stratum.value, item.topic, "refuted", 2, "True"])
    return out


@pytest.mark.skipif(not ITEMS.is_file(), reason="the GAL evaluation set is not in this checkout")
class TestTheSheetIsBlind:
    def test_no_verdict_reaches_the_coder(self, run_dir: Path, tmp_path: Path) -> None:
        module = _load()
        out = tmp_path / "audit"
        module.main([str(run_dir), "--out", str(out), "--seed", "0"])
        sheet = (out / "audit_sheet.md").read_text(encoding="utf-8").lower()
        for word in VERDICT_WORDS:
            assert not re.search(rf"\b{word}\b", sheet), f"the blind sheet leaks {word!r}"

    def test_the_key_carries_them_instead(self, run_dir: Path, tmp_path: Path) -> None:
        """Blind is not the same as lost: the comparison happens after coding."""
        module = _load()
        out = tmp_path / "audit"
        module.main([str(run_dir), "--out", str(out), "--seed", "0"])
        with (out / "audit_key.csv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert rows
        assert all(r["cas_derivation_outcome"] == "refuted" for r in rows)
        assert all(r["blind_code"] and r["item_id"] for r in rows)

    def test_the_presentation_order_is_recorded_and_seeded(
        self, run_dir: Path, tmp_path: Path
    ) -> None:
        """§3 forbids an order grouped by stratum or outcome and §6 wants the
        position on the row, so an order effect can be looked for rather than
        assumed absent. A recorded seed is what makes the shuffle a measurement
        instead of a shrug."""
        module = _load()
        first, second = tmp_path / "a", tmp_path / "b"
        module.main([str(run_dir), "--out", str(first), "--seed", "1"])
        module.main([str(run_dir), "--out", str(second), "--seed", "1"])

        def order(where: Path) -> list[str]:
            with (where / "audit_key.csv").open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            assert [r["seed"] for r in rows] == ["1"] * len(rows)
            assert [int(r["presentation_position"]) for r in rows] == list(range(1, len(rows) + 1))
            return [r["item_id"] for r in rows]

        assert order(first) == order(second)


@pytest.mark.skipif(not ITEMS.is_file(), reason="the GAL evaluation set is not in this checkout")
class TestItRefusesWhatItCannotDoHonestly:
    def test_a_run_without_step_rows_is_refused(self, tmp_path: Path) -> None:
        """The first GAL run kept claims and not steps (D73), so it holds no
        solution text --- and a sheet without the solution is not codeable."""
        module = _load()
        empty = tmp_path / "run"
        empty.mkdir()
        with pytest.raises(SystemExit, match="D73"):
            module.main([str(empty), "--out", str(tmp_path / "audit")])

    def test_a_versioned_destination_is_refused(self, run_dir: Path) -> None:
        """The sheet carries problem statements, which are derived text (D47)."""
        from linalg_rag.safety import CorpusLeakError

        module = _load()
        with pytest.raises(CorpusLeakError):
            module.main([str(run_dir), "--out", str(REPO / "docs" / "audit-probe")])


@pytest.mark.skipif(not ITEMS.is_file(), reason="the GAL evaluation set is not in this checkout")
class TestTheBlindnessCheckWouldCatchALeak:
    """The sheet is blind today, so the check above has no live case.

    What keeps it honest is falsifying it: a guard that has never fired and has
    never been shown to fire is a guard nobody can trust.
    """

    def test_a_planted_verdict_is_caught(self, run_dir: Path, tmp_path: Path) -> None:
        module = _load()
        out = tmp_path / "audit"
        module.main([str(run_dir), "--out", str(out), "--seed", "0"])
        sheet = out / "audit_sheet.md"
        # The shape the obvious implementation would have produced.
        sheet.write_text(
            sheet.read_text(encoding="utf-8") + "\n\nstep 2: REFUTED by the CAS\n",
            encoding="utf-8",
        )
        text = sheet.read_text(encoding="utf-8").lower()
        leaked = [w for w in VERDICT_WORDS if re.search(rf"\b{w}\b", text)]
        assert "refuted" in leaked and "cas" in leaked

    def test_an_italian_word_containing_a_verdict_is_not_a_leak(
        self, run_dir: Path, tmp_path: Path
    ) -> None:
        """The other half, and the reason the match is on word boundaries: the
        problem statements are Italian, and "in questo caso" is not a verdict."""
        module = _load()
        out = tmp_path / "audit"
        module.main([str(run_dir), "--out", str(out), "--seed", "0"])
        sheet = out / "audit_sheet.md"
        sheet.write_text(
            sheet.read_text(encoding="utf-8") + "\n\nin questo caso il sistema e' compatibile.\n",
            encoding="utf-8",
        )
        text = sheet.read_text(encoding="utf-8").lower()
        assert not [w for w in VERDICT_WORDS if re.search(rf"\b{w}\b", text)]


@pytest.fixture
def mixed_run(tmp_path: Path) -> Path:
    """Six items, two of them refuted: the shape `--all-refuted` sorts."""
    from linalg_rag.evaluation.gal_evalset import load_gal_items

    items = list(load_gal_items(ITEMS))[:6]
    out = tmp_path / "mixed"
    out.mkdir()
    with (out / "results_gal.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["item_id", "stratum", "topic", "derivation_outcome", "cas_refuted", "judge_sound"]
        )
        for index, item in enumerate(items):
            writer.writerow(
                [
                    item.item_id,
                    item.stratum.value,
                    item.topic,
                    "refuted" if index < 2 else "verified",
                    1 if index < 2 else 0,
                    "True",
                ]
            )
    with (out / "steps_gal.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "item_id",
                "step_index",
                "is_final",
                "statement",
                "n_claims",
                "judge_is_sound",
                "judge_rationale",
            ]
        )
        for item in items:
            for index in range(2):
                writer.writerow(
                    [item.item_id, index, index == 1, f"synthetic step {index}", 1, "True", ""]
                )
    return out


@pytest.mark.skipif(not ITEMS.is_file(), reason="the GAL evaluation set is not in this checkout")
class TestTheCensusOfRefutedDerivations:
    """A random draw answers the wrong question.

    RQ3's claim is conditional --- *when the CAS refuted, was it right?* --- and
    refutations are 37 of 312, so a random 74 would contain about nine of them.
    Taking every refuted derivation costs less coding and carries no sampling
    error, because nothing is sampled.
    """

    def test_every_refuted_item_is_taken(self, mixed_run: Path, tmp_path: Path) -> None:
        module = _load()
        out = tmp_path / "audit"
        module.main([str(mixed_run), "--out", str(out), "--all-refuted", "--limit", "1"])
        with (out / "audit_key.csv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert sum(1 for r in rows if r["cas_refuted"] == "1") == 2
        assert len(rows) == 3  # both refuted, plus one drawn from the rest

    def test_the_census_is_mixed_into_the_sample_not_stacked_first(
        self, mixed_run: Path, tmp_path: Path
    ) -> None:
        """Grouped, the coder would see the boundary between census and sample
        --- and therefore the outcome that decided it, which is what §3 forbids
        them from knowing."""
        module = _load()
        out = tmp_path / "audit"
        module.main([str(mixed_run), "--out", str(out), "--all-refuted", "--seed", "3"])
        with (out / "audit_key.csv").open(encoding="utf-8") as handle:
            positions = [r["cas_refuted"] == "1" for r in csv.DictReader(handle)]
        assert positions[:2] != [True, True]


@pytest.mark.skipif(not ITEMS.is_file(), reason="the GAL evaluation set is not in this checkout")
class TestTheBooksSolutionIsOptionalAndStillNotAVerdict:
    def test_it_is_absent_by_default(self, mixed_run: Path, tmp_path: Path) -> None:
        module = _load()
        out = tmp_path / "audit"
        module.main([str(mixed_run), "--out", str(out)])
        assert "soluzione del libro" not in (out / "audit_sheet.md").read_text(encoding="utf-8")

    def test_with_reference_adds_it_and_the_sheet_stays_blind(
        self, mixed_run: Path, tmp_path: Path
    ) -> None:
        """The book is not an instrument's verdict, so §3 does not forbid it.
        What must not change is that no verdict comes with it."""
        module = _load()
        out = tmp_path / "audit"
        module.main([str(mixed_run), "--out", str(out), "--with-reference"])
        sheet = (out / "audit_sheet.md").read_text(encoding="utf-8")
        assert "soluzione del libro" in sheet
        assert "ho consultato la soluzione del libro" in sheet
        lowered = sheet.lower()
        for word in VERDICT_WORDS:
            assert not re.search(rf"\b{word}\b", lowered), f"the blind sheet leaks {word!r}"


@pytest.mark.skipif(not ITEMS.is_file(), reason="the GAL evaluation set is not in this checkout")
class TestTheDivergenceCensus:
    """`--diverging-from` narrows the census to where two arms disagree.

    The question it exists for is not RQ3's own --- *was the CAS right when it
    refuted?* --- but the comparison's: *is one arm's EXTRA refutation a real
    error or an artefact of worse formalisation?* Two arms of the same model
    served differently refuted 229 and 47 claims on the same 312 items, and 184
    of the 229 sit on items the other arm carried through clean. Reading those
    is what tells the two readings apart; reading a plain census answers a
    different question at twice the cost.
    """

    @staticmethod
    def _other(tmp_path: Path, refuted: list[str]) -> Path:
        """A second run directory, refuting exactly the named items."""
        out = tmp_path / "other"
        out.mkdir()
        with (out / "claims_gal.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["item_id", "kind", "outcome"])
            for item_id in refuted:
                writer.writerow([item_id, "rank", "refuted"])
        return out

    def test_items_the_other_run_also_refuted_are_dropped(
        self, run_dir: Path, tmp_path: Path
    ) -> None:
        module = _load()
        with (run_dir / "results_gal.csv").open(encoding="utf-8") as handle:
            everything = [row["item_id"] for row in csv.DictReader(handle)]
        spared, shared = everything[:1], everything[1:]
        other = self._other(tmp_path, shared)

        out = tmp_path / "audit"
        module.main(
            [
                str(run_dir),
                "--out",
                str(out),
                "--seed",
                "0",
                "--all-refuted",
                "--limit",
                "0",
                "--diverging-from",
                str(other),
            ]
        )
        with (out / "audit_key.csv").open(encoding="utf-8") as handle:
            coded = [row["item_id"] for row in csv.DictReader(handle)]
        assert coded == spared, "the census kept an item the other run refuted too"

    def test_without_the_filter_every_refuted_item_is_kept(
        self, run_dir: Path, tmp_path: Path
    ) -> None:
        """The falsification: the assertion above must fail for the right
        reason. Without `--diverging-from` the same fixture yields all four, so
        the test above is measuring the filter and not an empty census."""
        module = _load()
        out = tmp_path / "audit"
        module.main(
            [str(run_dir), "--out", str(out), "--seed", "0", "--all-refuted", "--limit", "0"]
        )
        with (out / "audit_key.csv").open(encoding="utf-8") as handle:
            assert len(list(csv.DictReader(handle))) == 4

    def test_it_refuses_to_narrow_a_random_sample(self, run_dir: Path, tmp_path: Path) -> None:
        """Applied to a plain draw it would filter a random sample BY OUTCOME,
        which is what the blind sheet exists to prevent."""
        module = _load()
        other = self._other(tmp_path, [])
        with pytest.raises(SystemExit, match="all-refuted"):
            module.main(
                [
                    str(run_dir),
                    "--out",
                    str(tmp_path / "audit"),
                    "--seed",
                    "0",
                    "--diverging-from",
                    str(other),
                ]
            )

    def test_a_run_dir_without_claims_says_so(self, run_dir: Path, tmp_path: Path) -> None:
        module = _load()
        with pytest.raises(SystemExit, match=r"claims_gal\.csv"):
            module.main(
                [
                    str(run_dir),
                    "--out",
                    str(tmp_path / "audit"),
                    "--seed",
                    "0",
                    "--all-refuted",
                    "--diverging-from",
                    str(tmp_path / "nowhere"),
                ]
            )
