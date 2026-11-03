"""The RQ4 report reads per-item outcomes honestly, and refuses a mixed design."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _report() -> Any:
    spec = importlib.util.spec_from_file_location("rq4_report", ROOT / "scripts" / "rq4_report.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _line(
    item_id: str, *, error: str | None = None, judge: bool | None = True, tokens: int | None = 10
) -> str:
    return json.dumps(
        {
            "result": {
                "item_id": item_id,
                "stratum": "fully_verifiable",
                "error": error,
                "generator_prompt_tokens": tokens,
                "generator_completion_tokens": 1,
                "latency_ms": 1000.0,
                "judge_prompt_tokens": 5,
            },
            "records": [
                {"instrument": "cas", "correct": None if error else True},
                {"instrument": "llm_judge", "correct": None if error else judge},
            ],
        }
    )


class TestReadingACheckpoint:
    def test_a_decided_line_outranks_a_later_error(self) -> None:
        items = _report().read_checkpoint([_line("a"), _line("a", error="GenerationError: x")])
        assert items["a"].error is None

    def test_a_later_decided_line_replaces_an_error(self) -> None:
        items = _report().read_checkpoint([_line("a", error="GenerationError: x"), _line("a")])
        assert items["a"].error is None

    def test_an_item_that_only_failed_is_kept_not_dropped(self) -> None:
        items = _report().read_checkpoint([_line("a", error="GenerationError: 22 steps")])
        assert items["a"].error is not None

    def test_a_broken_line_is_skipped(self) -> None:
        assert _report().read_checkpoint(["{not json", _line("a")]).keys() == {"a"}


def test_a_failed_item_counts_as_undecided_not_as_wrong() -> None:
    module = _report()
    items = module.read_checkpoint([_line("a"), _line("b", judge=False), _line("c", error="E: x")])
    assert module.rate(items.values(), "fully_verifiable", "llm_judge") == (1, 2, 1)


def test_unknown_spend_is_counted_not_read_as_zero() -> None:
    module = _report()
    items = module.read_checkpoint([_line("a", tokens=10), _line("b", tokens=None)])
    assert "token prompt mediana 10, totale 10 (1 ignoti)" in module.cost_line(list(items.values()))


def _arm_files(results: Path, module: Any, commits: list[str]) -> None:
    for arm, commit in zip(module.arms(), commits, strict=True):
        checkpoint = results / arm.checkpoint_glob.replace("*", "0" * 16)
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_text(_line("a") + "\n", encoding="utf-8")
        run = results / arm.runs_dir / f"run-{arm.position or 'x'}"
        run.mkdir(parents=True, exist_ok=True)
        notes = f"position {arm.position}" if arm.position else "downstream"
        manifest = {"notes": notes, "git": {"commit": commit}}
        (run / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_arms_at_two_commits_are_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    module = _report()
    _arm_files(tmp_path, module, ["c1"] * 5 + ["c2"])
    assert module.main(tmp_path) == 2
    assert "rifiuto" in capsys.readouterr().err


def test_arms_at_one_commit_are_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    module = _report()
    _arm_files(tmp_path, module, ["c1"] * 6)
    assert module.main(tmp_path) == 0
    assert "item comuni a tutti i bracci: 1" in capsys.readouterr().out


def test_a_missing_arm_is_refused(tmp_path: Path) -> None:
    assert _report().main(tmp_path) == 2


def _arm(right: int, wrong: int, failed: int = 0) -> list[Any]:
    lines = [_line(f"r{i}") for i in range(right)]
    lines += [_line(f"w{i}", judge=False) for i in range(wrong)]
    lines += [_line(f"f{i}", error="GenerationError: too many steps") for i in range(failed)]
    return list(_report().read_checkpoint(lines).values())


class TestTheD115Criterion:
    def test_equal_arms_are_competitive(self) -> None:
        assert _report().competitive(_arm(80, 20), _arm(80, 20)).startswith("COMPETITIVO")

    def test_a_far_lower_arm_is_not_competitive(self) -> None:
        assert _report().competitive(_arm(40, 60), _arm(90, 10)).startswith("NON COMPETITIVO")

    def test_a_small_shortfall_within_two_errors_is_competitive(self) -> None:
        assert _report().competitive(_arm(76, 24), _arm(80, 20)).startswith("COMPETITIVO")

    def test_clearly_more_failures_make_it_not_comparable(self) -> None:
        """Even with a better accuracy over decided: the decided sets differ."""
        verdict = _report().competitive(_arm(95, 5, failed=40), _arm(80, 20, failed=2))
        assert verdict.startswith("NON CONFRONTABILE")

    def test_position_effect_is_two_sided(self) -> None:
        module = _report()
        assert module.position_effect(_arm(95, 5), _arm(60, 40)).startswith("EFFETTO")
        assert module.position_effect(_arm(60, 40), _arm(95, 5)).startswith("EFFETTO")
        assert module.position_effect(_arm(80, 20), _arm(81, 19)).startswith("NESSUN EFFETTO")

    def test_no_decided_items_is_undecidable_not_a_verdict(self) -> None:
        assert _report().competitive([], []).startswith("INDECIDIBILE")


def test_out_writes_rows_verdicts_and_a_manifest(tmp_path: Path) -> None:
    """A figure reaches the thesis through a manifested result, never a terminal."""
    module = _report()
    _arm_files(tmp_path, module, ["c1"] * 6)
    assert module.main(tmp_path, out=tmp_path / "out") == 0
    run = next((tmp_path / "out" / "rq4_report").glob("*/"))
    assert {p.name for p in run.iterdir()} == {
        "rq4_arms.csv",
        "rq4_verdicts.json",
        "run_manifest.json",
    }
    manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["config_snapshot"]["source_commit"] == "c1"
    assert manifest["config_snapshot"]["checkpoint_digests"].keys() == {
        arm.name for arm in module.arms()
    }
    verdicts = json.loads((run / "rq4_verdicts.json").read_text(encoding="utf-8"))
    assert verdicts["criterion"] == "D115"
