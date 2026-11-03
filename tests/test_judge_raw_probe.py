"""`scripts/judge_raw_probe.py`: which items it asks about, and that it keeps every reply (D133)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parent.parent


def _load() -> Any:
    path = REPO / "scripts" / "judge_raw_probe.py"
    spec = importlib.util.spec_from_file_location("judge_raw_probe", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


probe = _load()


def _line(item_id: str, rationale: str | None, n_steps: int = 2) -> str:
    return json.dumps(
        {
            "result": {"item_id": item_id, "judge_rationale": rationale},
            "steps": [
                {"step_index": i, "statement": f"passo {i}", "is_final": i == n_steps - 1}
                for i in reversed(range(n_steps))
            ],
        }
    )


class TestWhichItems:
    def test_the_last_line_of_an_item_is_the_one_that_counts(self) -> None:
        lines = [
            _line("gal-p002-a", "judge abstained: a `steps` entry is not an object"),
            _line("gal-p002-a", "Correct."),  # a resumed run judged it after all
            _line("gal-p001-a", "judge abstained: a `steps` entry is not an object"),
        ]
        chosen = probe.refused_items(lines, "not an object")
        assert [r["result"]["item_id"] for r in chosen] == ["gal-p001-a"]

    def test_they_come_in_item_order_so_n_picks_the_same_ones(self) -> None:
        lines = [_line(i, "judge abstained: not an object") for i in ("b", "c", "a")]
        assert [r["result"]["item_id"] for r in probe.refused_items(lines, "not an object")] == [
            "a",
            "b",
            "c",
        ]

    def test_other_abstentions_and_unscored_items_are_left_alone(self) -> None:
        unscored = json.dumps({"result": {"item_id": "x", "judge_rationale": None}, "steps": []})
        lines = [_line("y", "judge abstained: reply was not JSON"), unscored, ""]
        assert probe.refused_items(lines, "not an object") == []


def test_the_steps_keep_their_order_and_their_final_flag() -> None:
    record = json.loads(_line("gal-p001-a", "x", n_steps=3))
    solution = probe.solution_of(record)
    assert [s.step_index for s in solution.steps] == [0, 1, 2]
    assert [s.is_final for s in solution.steps] == [False, False, True]
    assert solution.steps[1].statement == "passo 1"


class _Backend:
    model_id = "m"
    model_version = None
    context_window_tokens = None
    supports_tool_calls = False

    reply = object()

    def generate(self, messages, params, *, tools=None):  # type: ignore[no-untyped-def]
        return self.reply


def test_the_recording_keeps_every_reply_and_passes_the_rest_through() -> None:
    recording = probe.Recording(_Backend())
    reply = recording.generate([], None)
    assert reply is _Backend.reply
    assert recording.replies == [reply]
    assert recording.model_id == "m"


def test_a_config_without_a_judge_endpoint_is_refused(tmp_path: Path) -> None:
    config = tmp_path / "c.yaml"
    config.write_text("llm_backend: {kind: chat_completions}\nvalidator: {kind: rubric}\n")
    with pytest.raises(SystemExit, match="will not fall back"):
        probe.build_judge(config)
