"""The RQ4 mechanism join reads the arm it says it reads, and counts honestly."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _join() -> Any:
    spec = importlib.util.spec_from_file_location(
        "rq4_discordant", ROOT / "scripts" / "rq4_discordant.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _payload(item_id: str, *, sound: bool | None, steps: int = 3, error: str | None = None) -> str:
    return json.dumps(
        {
            "result": {
                "item_id": item_id,
                "stratum": "fully_verifiable",
                "judge_sound": sound,
                "n_steps": steps,
                "error": error,
            },
            "steps": [{"statement": f"passo {i}"} for i in range(steps)],
        }
    )


def _checkpoint(tmp_path: Path, lines: list[str]) -> Path:
    path = tmp_path / "checkpoint.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class TestReading:
    def test_a_decided_line_wins_over_a_later_error(self, tmp_path: Path) -> None:
        module = _join()
        path = _checkpoint(
            tmp_path, [_payload("a", sound=True), _payload("a", sound=None, error="E: x")]
        )
        assert module.sound(module.payloads(path)["a"]) is True

    def test_prose_is_the_models_own_steps(self, tmp_path: Path) -> None:
        module = _join()
        per = module.payloads(_checkpoint(tmp_path, [_payload("a", sound=True, steps=2)]))
        assert module.prose(per["a"]) == "passo 0 passo 1"


class TestCounting:
    def test_the_discordance_matrix_separates_the_four_cases(self, tmp_path: Path) -> None:
        module = _join()
        (tmp_path / "a").mkdir()
        (tmp_path / "b").mkdir()
        a = module.payloads(
            _checkpoint(tmp_path / "a", [_payload("x", sound=True), _payload("y", sound=False)])
        )
        b = module.payloads(
            _checkpoint(tmp_path / "b", [_payload("x", sound=False), _payload("y", sound=False)])
        )
        counts = module.discordance(a, b, ["x", "y"])
        assert counts["only_first_right"] == 1 and counts["both_wrong"] == 1

    def test_an_undecided_item_is_counted_apart(self, tmp_path: Path) -> None:
        module = _join()
        (tmp_path / "a").mkdir()
        (tmp_path / "b").mkdir()
        a = module.payloads(_checkpoint(tmp_path / "a", [_payload("x", sound=None)]))
        b = module.payloads(_checkpoint(tmp_path / "b", [_payload("x", sound=True)]))
        assert module.discordance(a, b, ["x"])["undecided_either"] == 1

    def test_accuracy_is_reported_within_each_length_bucket(self, tmp_path: Path) -> None:
        """A deficit that survives here is not the model merely writing less."""
        module = _join()
        per = module.payloads(
            _checkpoint(
                tmp_path,
                [
                    _payload("a", sound=True, steps=2),
                    _payload("b", sound=False, steps=3),
                    _payload("c", sound=True, steps=12),
                ],
            )
        )
        rows = {row["steps"]: row for row in module.by_steps(per, ["a", "b", "c"])}
        assert rows["<=5"]["decided"] == 2 and rows["<=5"]["accuracy"] == 0.5
        assert rows[">=9"]["accuracy"] == 1.0


class TestChoosingTheRightRun:
    """The four arrangements write the same filename in sibling directories, and
    taking the newest read `relevant_last`'s offsets as if they were book order."""

    def _records(self, root: Path, run: str, position: str) -> None:
        directory = root / "rq4_long_context" / "rq4_long_context" / run
        directory.mkdir(parents=True)
        (directory / "long_context_records.json").write_text(
            json.dumps([{"item_id": "a", "position": position, "cited_token_offset": 10}]),
            encoding="utf-8",
        )

    def test_the_book_order_run_is_chosen_by_what_its_records_say(self, tmp_path: Path) -> None:
        module = _join()
        self._records(tmp_path, "one", "book_order")
        self._records(tmp_path, "two", "relevant_last")
        assert module.book_order_records(tmp_path)[0]["position"] == "book_order"

    def test_two_book_order_runs_are_refused(self, tmp_path: Path) -> None:
        module = _join()
        self._records(tmp_path, "one", "book_order")
        self._records(tmp_path, "two", "book_order")
        with pytest.raises(SystemExit, match="ne serve una"):
            module.book_order_records(tmp_path)
