"""D116's verdict, driven over checkpoints written for the purpose.

The report will be run once, on arms that do not exist yet, and its verdict is the
sentence the chapter quotes. So the four outcomes the criterion allows are built
here as data --- no gap to close, a gap that narrows, one that widens, one that
moves too little to see --- and the refusals too, because a verdict printed over
arms at two commits would compare two designs (D111).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO = Path(__file__).resolve().parent.parent


def _load() -> ModuleType:
    path = REPO / "scripts" / "rq5_report.py"
    spec = importlib.util.spec_from_file_location("rq5_report", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


report = _load()


def _write_arm(
    results: Path,
    model: str,
    condition: str,
    *,
    correct: int,
    decided: int,
    commit: str = "abc1234",
    failed: int = 0,
) -> None:
    """One arm whose CAS decides `decided` fully-verifiable items, `correct` of them true."""
    runs_dir = results / report.RUNS_DIRS[condition].format(model=model)
    (runs_dir / "run1").mkdir(parents=True, exist_ok=True)
    (runs_dir / "run1" / "run_manifest.json").write_text(
        json.dumps({"git": {"commit": commit}, "notes": None}), encoding="utf-8"
    )
    name = report.GLOBS[condition].format(model=model).split("/")[-1].replace("*", "x")
    lines = []
    for index in range(decided):
        lines.append(
            json.dumps(
                {
                    "result": {"item_id": f"i{index}", "stratum": "fully_verifiable"},
                    "records": [{"instrument": "cas", "correct": index < correct}],
                }
            )
        )
    for index in range(failed):
        lines.append(
            json.dumps(
                {
                    "result": {
                        "item_id": f"f{index}",
                        "stratum": "fully_verifiable",
                        "error": "generation failed",
                    },
                    "records": [],
                }
            )
        )
    (runs_dir / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _verdict(results: Path) -> str:
    loaded, _, _ = report.load_arms(results)
    items = {name: list(arm.values()) for name, arm in loaded.items()}
    said: str = report.verdict(
        report.difference_in_differences(
            items, report.PRIMARY_PAIR, report.PRIMARY_STRATUM, report.PRIMARY_INSTRUMENT
        )
    )
    return said


@pytest.mark.parametrize(
    ("cells", "expected"),
    [
        # commercial ~ open without the layers: nothing to compensate.
        (
            {
                ("commercial", "no_retrieval"): 80,
                ("small_open", "no_retrieval"): 78,
                ("commercial", "retrieval"): 80,
                ("small_open", "retrieval"): 79,
            },
            "NESSUN DIVARIO SENZA GLI STRATI",
        ),
        # a wide gap without them, closed with them.
        (
            {
                ("commercial", "no_retrieval"): 95,
                ("small_open", "no_retrieval"): 50,
                ("commercial", "retrieval"): 95,
                ("small_open", "retrieval"): 94,
            },
            "IL DIVARIO SI RIDUCE",
        ),
        # a wide gap that the layers widen further.
        (
            {
                ("commercial", "no_retrieval"): 80,
                ("small_open", "no_retrieval"): 60,
                ("commercial", "retrieval"): 95,
                ("small_open", "retrieval"): 40,
            },
            "IL DIVARIO SI ALLARGA",
        ),
        # a gap the layers move by less than the noise.
        (
            {
                ("commercial", "no_retrieval"): 90,
                ("small_open", "no_retrieval"): 60,
                ("commercial", "retrieval"): 89,
                ("small_open", "retrieval"): 62,
            },
            "NESSUNA DIFFERENZA RILEVABILE",
        ),
    ],
    ids=["no-gap", "narrows", "widens", "not-visible"],
)
def test_each_outcome_the_criterion_allows(
    tmp_path: Path, cells: dict[tuple[str, str], int], expected: str
) -> None:
    for (model, condition), correct in cells.items():
        _write_arm(tmp_path, model, condition, correct=correct, decided=100)
    assert _verdict(tmp_path).startswith(expected)


def test_a_missing_arm_gets_no_verdict(tmp_path: Path) -> None:
    _write_arm(tmp_path, "commercial", "no_retrieval", correct=90, decided=100)
    _write_arm(tmp_path, "small_open", "no_retrieval", correct=50, decided=100)
    assert _verdict(tmp_path).startswith("NESSUN VERDETTO")


def test_an_arm_with_nothing_decided_gets_no_verdict(tmp_path: Path) -> None:
    for model in report.PRIMARY_PAIR:
        for condition in report.CONDITIONS:
            _write_arm(tmp_path, model, condition, correct=0, decided=0)
    assert _verdict(tmp_path).startswith("NESSUN VERDETTO")


def test_two_commits_refuse_the_primary_verdict(tmp_path: Path, capsys: Any) -> None:
    """Four arms, one of them built from other code: D111's condition, not a detail."""
    for model in report.PRIMARY_PAIR:
        for condition in report.CONDITIONS:
            commit = "deadbee" if (model, condition) == ("small_open", "retrieval") else "abc1234"
            _write_arm(tmp_path, model, condition, correct=70, decided=100, commit=commit)
    assert report.main(tmp_path) == 0
    printed = capsys.readouterr().out
    assert "NESSUN VERDETTO" in printed and "commit" in printed


def test_the_report_runs_over_a_partial_set_and_says_what_is_missing(
    tmp_path: Path, capsys: Any
) -> None:
    """Arms arrive one at a time; a report that refused until the last one would be
    unusable exactly while the runs are happening."""
    _write_arm(tmp_path, "nemotron", "no_retrieval", correct=60, decided=100)
    assert report.main(tmp_path) == 0
    printed = capsys.readouterr().out
    assert "bracci ancora assenti" in printed
    assert "commercial/no_retrieval" in printed


def test_it_refuses_when_no_arm_has_run(tmp_path: Path) -> None:
    assert report.main(tmp_path) == 2


def test_the_written_run_names_the_criterion_and_what_it_read(tmp_path: Path) -> None:
    for model in report.PRIMARY_PAIR:
        for condition in report.CONDITIONS:
            _write_arm(tmp_path, model, condition, correct=70, decided=100)
    out = tmp_path / "out"
    assert report.main(tmp_path, out) == 0
    manifest = next(out.glob("*/run_manifest.json"))
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert payload["config_snapshot"]["criterion"] == "D116"
    assert payload["research_question"] == "rq5"
    assert len(payload["config_snapshot"]["checkpoint_digests"]) == 4
    verdicts = json.loads((manifest.parent / "rq5_verdicts.json").read_text(encoding="utf-8"))
    assert verdicts["criterion"] == "D116"
    assert "absent_arms" in verdicts


def test_arms_that_fail_generation_at_different_rates_get_no_verdict(
    tmp_path: Path, capsys: Any
) -> None:
    """One arm scored over an easier subset is not a narrower gap (D116, 2026-09-16)."""
    for model in report.PRIMARY_PAIR:
        for condition in report.CONDITIONS:
            failed = 40 if model == "small_open" else 2
            _write_arm(tmp_path, model, condition, correct=70, decided=100, failed=failed)
    assert report.main(tmp_path) == 0
    printed = capsys.readouterr().out
    assert "NON CONFRONTABILE" in printed


def test_equal_failure_rates_do_not_refuse(tmp_path: Path) -> None:
    for model in report.PRIMARY_PAIR:
        for condition in report.CONDITIONS:
            _write_arm(tmp_path, model, condition, correct=70, decided=100, failed=5)
    items = {n: list(a.values()) for n, a in report.load_arms(tmp_path)[0].items()}
    assert report.not_comparable(items, report.PRIMARY_PAIR) is None


class TestCommitsThatDifferWhereNoRunGoes:
    """D126: different commits are comparable only when git says the difference
    lies in the commercial arm's configs, its backend field, this reader, docs or
    tests --- and never on the report's word alone."""

    def test_one_commit_needs_no_question(self) -> None:
        assert report.commits_refusal({"a" * 40}, changed=lambda a, b: None) == (None, [])

    def test_a_difference_in_the_allowed_files_is_accepted_and_listed(self) -> None:
        allowed = [
            "experiments/rq5_open_vs_commercial/commercial_retrieval.yaml",
            "src/linalg_rag/models/chat_backend.py",
            "docs/DECISIONS.md",
            "tests/test_chat_backend_request_fields.py",
        ]
        refusal, files = report.commits_refusal({"a", "b"}, changed=lambda x, y: allowed)
        assert refusal is None and files == sorted(allowed)

    def test_one_file_a_run_goes_through_refuses_and_is_named(self) -> None:
        diff = ["src/linalg_rag/models/chat_backend.py", "src/linalg_rag/evaluation/gal_harness.py"]
        refusal, _ = report.commits_refusal({"a", "b"}, changed=lambda x, y: diff)
        assert refusal is not None and "gal_harness.py" in refusal

    def test_a_commit_git_does_not_know_refuses(self) -> None:
        refusal, _ = report.commits_refusal({"a", "b"}, changed=lambda x, y: None)
        assert refusal is not None and "git" in refusal

    def test_every_pair_is_asked_not_only_each_against_one(self) -> None:
        # A-B and A-C clean, B-C not: two branches that changed the same code.
        def changed(first: str, second: str) -> list[str]:
            return ["src/linalg_rag/types.py"] if {first, second} == {"b", "c"} else []

        refusal, _ = report.commits_refusal({"a", "b", "c"}, changed=changed)
        assert refusal is not None and "types.py" in refusal

    def test_the_written_file_refuses_as_the_printed_report_does(self, tmp_path: Path) -> None:
        # It used not to: the screen said no verdict, the JSON carried one.
        for model in report.PRIMARY_PAIR:
            for condition in report.CONDITIONS:
                commit = (
                    "deadbee" if (model, condition) == ("small_open", "retrieval") else "abc1234"
                )
                _write_arm(tmp_path, model, condition, correct=70, decided=100, commit=commit)
        out = tmp_path / "out"
        assert report.main(tmp_path, out) == 0
        verdicts = json.loads(next(out.glob("*/rq5_verdicts.json")).read_text(encoding="utf-8"))
        assert verdicts["primary"] is None
        assert verdicts["primary_verdict"].startswith("NESSUN VERDETTO")
        assert verdicts["primary_refusal"]


class TestOnTheRealHistory:
    """The two commits D126 is about, asked of this clone's git.

    `280b786` is where the other RQ5 arms ran; `da5a9fb` is the OpenRouter branch.
    Their difference must be accepted. The head of `rq2`, which changed the
    harness and the generator after `280b786`, must not be: that is the case a
    looser check would have let through. Skipped where the clone lacks them.
    """

    FROZEN, OPENROUTER, LATER = "280b786", "da5a9fb", "861e2af"

    def _need(self, *commits: str) -> None:
        for commit in commits:
            if report.changed_files(commit, commit) is None:
                pytest.skip(f"commit {commit} is not in this clone")

    def test_the_openrouter_branch_is_comparable_with_the_frozen_commit(self) -> None:
        self._need(self.FROZEN, self.OPENROUTER)
        refusal, files = report.commits_refusal({self.FROZEN, self.OPENROUTER})
        assert refusal is None
        assert "src/linalg_rag/models/chat_backend.py" in files

    def test_the_head_of_rq2_is_not(self) -> None:
        self._need(self.FROZEN, self.LATER)
        refusal, files = report.commits_refusal({self.FROZEN, self.LATER})
        assert refusal is not None
        # The code the harness runs is among what differs, and it is named first.
        assert "src/linalg_rag/generation/prompted.py" in files
        assert refusal.split(": ", 1)[1].startswith("src/")


class TestTheSecondReading:
    """D116: the primary cell again, on the items the CAS decided in all four arms."""

    def test_an_item_failed_or_undecided_in_one_arm_leaves_all_four(self, tmp_path: Path) -> None:
        for model in report.PRIMARY_PAIR:
            for condition in report.CONDITIONS:
                # every arm holds i0..i9 decided; small_open also fails f0, f1
                failed = 2 if model == "small_open" else 0
                _write_arm(tmp_path, model, condition, correct=5, decided=10, failed=failed)
        # one arm leaves i3 undecided: a record without a verdict
        path = next((tmp_path / "rq1_downstream/rq5_commercial_retrieval").glob(".checkpoint-*"))
        lines = path.read_text(encoding="utf-8").splitlines()
        lines[3] = json.dumps(
            {
                "result": {"item_id": "i3", "stratum": "fully_verifiable"},
                "records": [{"instrument": "cas", "correct": None}],
            }
        )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        loaded, _, _ = report.load_arms(tmp_path)
        named = [f"{s}/{c}" for s in report.PRIMARY_PAIR for c in report.CONDITIONS]
        assert report.decided_everywhere(loaded, named) == {f"i{n}" for n in range(10)} - {"i3"}

    def test_it_is_not_the_first_reading_again(self, tmp_path: Path, capsys: Any) -> None:
        # With failures in one arm, the ids present everywhere would be every id;
        # the decided ones are fewer, and the printed count says so.
        for model in report.PRIMARY_PAIR:
            for condition in report.CONDITIONS:
                failed = 3 if model == "small_open" else 0
                _write_arm(tmp_path, model, condition, correct=5, decided=10, failed=failed)
        report.main(tmp_path)
        assert (
            "tutti e quattro i bracci della coppia primaria: 10, di cui 10"
            in capsys.readouterr().out
        )


class TestTheSensitivityAnalysis:
    """The two bounds on how a failed generation is treated (2026-09-27)."""

    def test_without_failures_the_two_bounds_are_the_same_reading(self, tmp_path: Path) -> None:
        for model in report.PRIMARY_PAIR:
            for condition in report.CONDITIONS:
                _write_arm(tmp_path, model, condition, correct=7, decided=10)
        items = {n: list(a.values()) for n, a in report.load_arms(tmp_path)[0].items()}
        rows = [r for r in report.sensitivity(items) if r["instrument"] == "cas"]
        assert [r["reading"] for r in rows] == ["failures_excluded", "failures_as_wrong"]
        assert rows[0]["d"] == rows[1]["d"] and rows[0]["counts"] == rows[1]["counts"]

    def test_a_failure_counted_as_wrong_enters_the_denominator_and_not_the_numerator(
        self, tmp_path: Path
    ) -> None:
        for model in report.PRIMARY_PAIR:
            for condition in report.CONDITIONS:
                failed = 5 if model == "small_open" else 0
                _write_arm(tmp_path, model, condition, correct=7, decided=10, failed=failed)
        items = {n: list(a.values()) for n, a in report.load_arms(tmp_path)[0].items()}
        excluded, as_wrong = (r for r in report.sensitivity(items) if r["instrument"] == "cas")
        assert excluded["counts"]["no_retrieval"]["small_open"] == [7, 10]
        assert as_wrong["counts"]["no_retrieval"]["small_open"] == [7, 15]
        assert as_wrong["counts"]["no_retrieval"]["commercial"] == [7, 10]
        # the gap grows when the failing arm is charged for its failures
        assert as_wrong["g0"] > excluded["g0"]

    def test_the_default_reading_is_d116s_unchanged(self, tmp_path: Path) -> None:
        for model in report.PRIMARY_PAIR:
            for condition in report.CONDITIONS:
                _write_arm(tmp_path, model, condition, correct=7, decided=10, failed=3)
        items = {n: list(a.values()) for n, a in report.load_arms(tmp_path)[0].items()}
        default = report.difference_in_differences(
            items, report.PRIMARY_PAIR, report.PRIMARY_STRATUM, report.PRIMARY_INSTRUMENT
        )
        assert default is not None and default["counts"]["retrieval"]["commercial"] == [7, 10]

    def test_the_written_run_carries_both_bounds_beside_the_refused_verdict(
        self, tmp_path: Path
    ) -> None:
        results, out = tmp_path / "results", tmp_path / "out"
        for model in report.PRIMARY_PAIR:
            for condition in report.CONDITIONS:
                failed = 40 if model == "small_open" else 0
                _write_arm(results, model, condition, correct=70, decided=100, failed=failed)
        assert report.main(results, out) == 0
        verdicts = json.loads(next(out.glob("*/rq5_verdicts.json")).read_text(encoding="utf-8"))
        assert "NON CONFRONTABILE" in verdicts["primary_verdict"]
        assert {r["reading"] for r in verdicts["sensitivity"]} == {
            "failures_excluded",
            "failures_as_wrong",
        }


class TestTheDescribedPair:
    """D131: Qwen enters as a described pair beside the primary cell, never in it."""

    def test_the_primary_pair_is_unchanged(self) -> None:
        assert report.PRIMARY_PAIR == ("commercial", "small_open")
        assert ("commercial", "qwen3") in report.DESCRIBED_PAIRS

    def test_the_qwen_configs_are_comparable_files(self) -> None:
        for condition in report.CONDITIONS:
            path = f"experiments/rq5_open_vs_commercial/qwen3_{condition}.yaml"
            assert report.comparable(path)

    def test_the_described_pair_is_printed_and_written_without_a_verdict(
        self, tmp_path: Path, capsys: Any
    ) -> None:
        results, out = tmp_path / "results", tmp_path / "out"
        for model in ("commercial", "small_open", "qwen3"):
            for condition in report.CONDITIONS:
                _write_arm(results, model, condition, correct=70, decided=100)
        assert report.main(results, out) == 0
        printed = capsys.readouterr().out
        assert "commercial contro qwen3: coppia descritta, senza verdetto" in printed
        verdicts = json.loads(next(out.glob("*/rq5_verdicts.json")).read_text(encoding="utf-8"))
        assert "commercial-qwen3" in verdicts["described_pairs"]
