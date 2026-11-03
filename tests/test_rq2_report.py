"""D121's verdict, driven over checkpoints written for the purpose.

The report will be run once, on arms that do not exist yet, and its verdicts are
the sentences Chapter 8 quotes. So what the criterion allows is built here as
data: an effect, no detectable effect, a CAS that moves while the judge does not
(which must NOT produce a verdict), the refusals, the truncation to a smaller
cap, and the probe mode that prints no correctness at all (D117).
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
#: Per item, per attempt: (judge correct, CAS correct), `None` undecided.
Items = list[list[tuple[bool | None, bool | None]]]


def _load() -> ModuleType:
    path = REPO / "scripts" / "rq2_report.py"
    spec = importlib.util.spec_from_file_location("rq2_report", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


report = _load()
ARMS = {arm.name: arm for arm in report.ARMS}


def _manifest(
    results: Path, arm: str, commit: str, notes: str | None = None, *, config_hash: str = "h0"
) -> None:
    """A run manifest as the runners write it: the agentic ones name their caps."""
    if ARMS[arm].agentic:
        notes = "caps regen 3, searches 3/pass" + (f"; {notes}" if notes else "")
    # The run's directory is named after what distinguishes it, with nothing a
    # path separator: the caps carry a "3/pass", which made a nested directory
    # that the one-level glob could not see.
    name = f"run-{commit}-{config_hash}-{notes}".replace(" ", "").replace("/", "-")
    run = results / ARMS[arm].runs_dir / name
    run.mkdir(parents=True, exist_ok=True)
    (run / "run_manifest.json").write_text(
        json.dumps({"git": {"commit": commit}, "notes": notes, "config_hash": config_hash}),
        encoding="utf-8",
    )


def _records(judge: bool | None, cas: bool | None) -> list[dict[str, Any]]:
    return [{"instrument": "llm_judge", "correct": judge}, {"instrument": "cas", "correct": cas}]


def _control(results: Path, judge_right: int, n: int = 100, commit: str = "abc") -> None:
    lines = [
        json.dumps(
            {
                "result": {
                    "item_id": f"i{i}",
                    "stratum": "fully_verifiable",
                    "generator_prompt_tokens": 1000,
                    "generator_completion_tokens": 100,
                    "latency_ms": 10_000.0,
                },
                "records": _records(i < judge_right, True),
            }
        )
        for i in range(n)
    ]
    name = ARMS["control"].checkpoint_glob.split("/")[-1].replace("*", "h")
    path = results / ARMS["control"].runs_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _manifest(results, "control", commit)


def _scored(item: str, attempts: list[tuple[bool | None, bool | None]], **last: Any) -> str:
    """One agentic item: per attempt (judge, cas); cumulative cost 1000 per attempt."""
    rows = [
        {
            "attempt": k,
            "prompt_tokens": 1000 * (k + 1),
            "completion_tokens": 100 * (k + 1),
            "latency_ms": 10_000.0 * (k + 1),
            "stop_reason": "",
            "searches": 1,
            "search_stopped_by": "solve",
        }
        for k in range(len(attempts))
    ]
    rows[-1] |= {"stop_reason": "nothing_to_repair"} | last
    return json.dumps(
        {
            "item_id": item,
            "attempts": rows,
            "results": [{"item_id": item, "stratum": "fully_verifiable"} for _ in attempts],
            "records": [_records(judge, cas) for judge, cas in attempts],
        }
    )


def _agentic(
    results: Path,
    arm: str,
    items: Items,
    *,
    commit: str = "abc",
    probe: bool = False,
    regen: int = 3,
    **last: Any,
) -> None:
    name = f".checkpoint-h.regen{regen}.search3" + (".probe" if probe else "") + ".jsonl"
    path = results / ARMS[arm].runs_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(_scored(f"i{i}", a, **last) for i, a in enumerate(items)) + "\n",
        encoding="utf-8",
    )
    _manifest(results, arm, commit, "PROBE, not reportable" if probe else None)


def _final(judge_right: int, n: int = 100) -> Items:
    """Items whose LAST attempt the judge calls right for the first `judge_right`."""
    return [[(False, True), (i < judge_right, True)] for i in range(n)]


def _verdicts(results: Path) -> list[str]:
    loaded = report.load(results, probes=False)
    common = report.common_items(loaded)
    shared = {name: [arm.items[i] for i in common] for name, arm in loaded.items()}
    return [report.verdict(shared[a], shared[b]) for a, b, _ in report.COMPARISONS]


class TestTheCriterion:
    def test_an_effect_beyond_two_standard_errors_is_named(self, tmp_path: Path) -> None:
        _control(tmp_path, judge_right=60)
        _agentic(tmp_path, "loop_verifies", _final(90))
        _agentic(tmp_path, "agent_verifies", _final(90))
        loop, agent_vs_loop, agent = _verdicts(tmp_path)
        assert loop.startswith("MIGLIORA")
        assert agent_vs_loop.startswith("NESSUNA DIFFERENZA RILEVABILE")
        assert agent.startswith("MIGLIORA")

    def test_a_worse_arm_is_named_too(self, tmp_path: Path) -> None:
        _control(tmp_path, judge_right=90)
        _agentic(tmp_path, "loop_verifies", _final(60))
        _agentic(tmp_path, "agent_verifies", _final(60))
        assert _verdicts(tmp_path)[0].startswith("PEGGIORA")

    def test_the_cas_moving_alone_is_not_a_verdict(self, tmp_path: Path) -> None:
        """The CAS is the loop's signal (D114): its rate may rise by construction."""
        _control(tmp_path, judge_right=80)
        cas_only: Items = [[(i < 80, False), (i < 80, True)] for i in range(100)]
        _agentic(tmp_path, "loop_verifies", cas_only)
        _agentic(tmp_path, "agent_verifies", cas_only)
        assert all(v.startswith("NESSUNA DIFFERENZA") for v in _verdicts(tmp_path))

    def test_the_verdict_reads_the_last_attempt(self, tmp_path: Path) -> None:
        """What the system returns, not its first pass and not its best one."""
        _control(tmp_path, judge_right=60)
        first_right_last_wrong: Items = [[(True, True), (False, True)] for _ in range(100)]
        _agentic(tmp_path, "loop_verifies", first_right_last_wrong)
        _agentic(tmp_path, "agent_verifies", first_right_last_wrong)
        assert _verdicts(tmp_path)[0].startswith("PEGGIORA")

    def test_failure_rates_that_differ_refuse_the_verdict(self, tmp_path: Path) -> None:
        _control(tmp_path, judge_right=60)
        items = _final(90)
        lines = [_scored(f"i{i}", a) for i, a in enumerate(items)]
        broken = [
            json.dumps(
                json.loads(line)
                | {
                    "results": [
                        {"item_id": f"i{i}", "stratum": "fully_verifiable", "error": "boom"}
                    ],
                    "records": [_records(None, None)],
                    "attempts": [{"stop_reason": "not_scored"}],
                }
            )
            if i < 40
            else line
            for i, line in enumerate(lines)
        ]
        path = tmp_path / ARMS["loop_verifies"].runs_dir / ".checkpoint-h.regen3.search3.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text("\n".join(broken) + "\n", encoding="utf-8")
        _manifest(tmp_path, "loop_verifies", "abc")
        _agentic(tmp_path, "agent_verifies", _final(90))
        assert _verdicts(tmp_path)[0].startswith("NON CONFRONTABILE")


class TestTheRefusals:
    def test_a_missing_arm_refuses_every_verdict(self, tmp_path: Path, capsys: Any) -> None:
        _control(tmp_path, judge_right=60)
        _agentic(tmp_path, "loop_verifies", _final(90))
        assert report.main(["--results", str(tmp_path)]) == 0
        assert "NESSUN VERDETTO: mancano i bracci ['agent_verifies']" in capsys.readouterr().out

    def test_two_commits_refuse_every_verdict(self, tmp_path: Path, capsys: Any) -> None:
        _control(tmp_path, judge_right=60, commit="old")
        _agentic(tmp_path, "loop_verifies", _final(90))
        _agentic(tmp_path, "agent_verifies", _final(90))
        assert report.main(["--results", str(tmp_path)]) == 0
        printed = capsys.readouterr().out
        assert "NESSUN VERDETTO: i tre bracci nominano 2 commit" in printed
        assert "MIGLIORA" not in printed

    def test_a_limited_run_does_not_name_the_arms_commit(self, tmp_path: Path) -> None:
        _control(tmp_path, judge_right=60)
        _manifest(tmp_path, "control", "other", "LIMITED RUN, not reportable")
        assert report.load(tmp_path, probes=False)["control"].commits == {"abc"}

    def test_only_the_manifests_of_the_checkpoint_read_name_its_commit(
        self, tmp_path: Path
    ) -> None:
        """A first probe at another config, or a run at other caps, sits in the same
        directory; its commit is not the commit of the data read."""
        _agentic(tmp_path, "loop_verifies", _final(90))
        _manifest(tmp_path, "loop_verifies", "old", config_hash="x0")
        run = ARMS["loop_verifies"].runs_dir
        other = tmp_path / run / "other-caps"
        other.mkdir()
        (other / "run_manifest.json").write_text(
            json.dumps(
                {
                    "git": {"commit": "old2"},
                    "notes": "caps regen 5, searches 3/pass",
                    "config_hash": "h0",
                }
            ),
            encoding="utf-8",
        )
        assert report.load(tmp_path, probes=False)["loop_verifies"].commits == {"abc"}

    def test_nothing_to_read_exits_with_an_error(self, tmp_path: Path) -> None:
        assert report.main(["--results", str(tmp_path)]) == 2


class TestTheCurve:
    def test_a_cap_reads_attempt_min_cap_last(self) -> None:
        scored = json.loads(_scored("x", [(False, None), (True, True)]))
        assert report.at_cap(scored, 0).correct == {"llm_judge": False, "cas": None}
        assert report.at_cap(scored, 1).correct["llm_judge"] is True
        assert report.at_cap(scored, 7).correct["llm_judge"] is True
        # The cost is the cumulative one at that attempt.
        assert report.at_cap(scored, 0).generator_prompt_tokens == 1000
        assert report.at_cap(scored, 7).generator_prompt_tokens == 2000

    def test_the_curve_has_one_row_per_cap_and_counts_who_is_still_going(self) -> None:
        scored = {
            "a": json.loads(_scored("a", [(False, True), (True, True)])),
            "b": json.loads(_scored("b", [(True, True)])),
        }
        rows = report.curve(scored, 2)
        assert [r["cap"] for r in rows] == [0, 1, 2]
        assert [r["still_running"] for r in rows] == [1, 0, 0]
        assert rows[0]["fully_verifiable/llm_judge"] == [1, 2, 0]
        assert rows[1]["fully_verifiable/llm_judge"] == [2, 2, 0]

    def test_the_caps_are_read_from_the_checkpoint_name(self) -> None:
        assert report.caps_of(Path(".checkpoint-h.regen4.search2.jsonl")) == (4, 2)


class TestTheProbes:
    def test_the_probe_mode_prints_no_correctness(self, tmp_path: Path, capsys: Any) -> None:
        """D117: caps are fixed on cost alone, so the probe report shows no accuracy."""
        _agentic(tmp_path, "loop_verifies", _final(9, n=10), probe=True)
        _agentic(tmp_path, "agent_verifies", _final(9, n=10), probe=True)
        assert report.main(["--results", str(tmp_path), "--probes"]) == 0
        printed = capsys.readouterr().out
        assert "NESSUNA CIFRA E' RIPORTABILE" in printed
        assert "stop_reasons" in printed and "costo del sistema" in printed
        for accuracy in ("decisi", "llm_judge", "VERDETT", "copertura", "tetto 0"):
            assert accuracy not in printed, accuracy

    def test_a_probe_is_never_read_as_a_run_nor_a_run_as_a_probe(self, tmp_path: Path) -> None:
        _agentic(tmp_path, "loop_verifies", _final(9, n=10), probe=True, regen=3)
        _agentic(tmp_path, "loop_verifies", _final(9, n=20), regen=2, commit="abc")
        run = report.load(tmp_path, probes=False)["loop_verifies"]
        probe = report.load(tmp_path, probes=True)["loop_verifies"]
        assert (len(run.items), run.caps) == (20, (2, 3))
        assert (len(probe.items), probe.caps) == (10, (3, 3))


class TestTheThirdArmsDiagnostics:
    def test_errors_the_agent_did_not_look_at_are_counted_on_the_returned_attempt(self) -> None:
        scored = {
            "a": json.loads(
                _scored(
                    "a",
                    [(True, True), (True, True)],
                    measured_steps="1,3",
                    measured_refuted=2,
                    verify_stopped_by="verify",
                    chosen_steps="0,2",
                )
            ),
            "b": json.loads(_scored("b", [(True, True)], verify_stopped_by="done")),
        }
        # An earlier attempt's unseen error is not in what the system returned.
        scored["a"]["attempts"][0]["measured_refuted"] = 5
        found = report.diagnostics(scored)
        assert found["measured_refuted_final"] == 2
        assert found["items_with_unseen_refutation"] == 1
        assert found["steps_measured_final"] == 2
        assert found["passes_choosing_nothing"] == 1
        assert found["steps_chosen"] == 2

    def test_one_unscored_item_does_not_hide_the_measurement_cost(self) -> None:
        scored = {
            "a": json.loads(_scored("a", [(True, True)], measurement_prompt_tokens=700)),
            "b": json.loads(_scored("b", [(None, None)], measurement_prompt_tokens=None)),
        }
        found = report.diagnostics(scored)
        assert (found["measurement_prompt_tokens"], found["measurement_unknown"]) == (700, 1)
        nothing = {"c": json.loads(_scored("c", [(True, True)]))}
        assert report.diagnostics(nothing)["measurement_prompt_tokens"] is None


def test_the_written_run_names_the_criterion_and_what_it_read(tmp_path: Path) -> None:
    _control(tmp_path, judge_right=60)
    _agentic(tmp_path, "loop_verifies", _final(90))
    _agentic(tmp_path, "agent_verifies", _final(90))
    out = tmp_path / "out"
    assert report.main(["--results", str(tmp_path), "--out", str(out)]) == 0
    manifest = json.loads(next(out.glob("*/run_manifest.json")).read_text(encoding="utf-8"))
    assert manifest["config_snapshot"]["criterion"] == "D121"
    assert manifest["config_snapshot"]["primary_cell"] == ["fully_verifiable", "llm_judge"]
    assert set(manifest["config_snapshot"]["checkpoint_digests"]) == set(ARMS)
    verdicts = json.loads(next(out.glob("*/rq2_verdicts.json")).read_text(encoding="utf-8"))
    assert [c["verdict"][:8] for c in verdicts["comparisons"]] == [
        "MIGLIORA",
        "NESSUNA ",
        "MIGLIORA",
    ]
    assert len(verdicts["curves"]["loop_verifies"]) == 4


@pytest.mark.parametrize("arm", ["loop_verifies", "agent_verifies"])
def test_the_arm_directories_are_the_configs_experiment_ids(arm: str) -> None:
    """A renamed experiment_id would leave the report reading an empty directory."""
    import yaml

    config = {"loop_verifies": "config.yaml", "agent_verifies": "agent_verifies.yaml"}[arm]
    loaded = yaml.safe_load((REPO / "experiments/rq2_agentic" / config).read_text())
    assert ARMS[arm].runs_dir == f"rq2_agentic/{loaded['experiment_id']}"


def test_the_control_directory_is_its_configs_experiment_id() -> None:
    import yaml

    loaded = yaml.safe_load((REPO / "experiments/rq2_agentic/control.yaml").read_text())
    assert ARMS["control"].runs_dir == f"rq1_downstream/{loaded['experiment_id']}"


# ---------------------------------------------------------------------------
# The chapter's tables, built from a report run as `make_tables.py` builds them
# ---------------------------------------------------------------------------


def _make_tables() -> ModuleType:
    path = REPO / "scripts" / "make_tables.py"
    spec = importlib.util.spec_from_file_location("make_tables", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


make_tables = _make_tables()


def _report_run(tmp_path: Path, **control: Any) -> Path:
    _control(tmp_path, judge_right=60, **control)
    _agentic(tmp_path, "loop_verifies", _final(90))
    _agentic(
        tmp_path,
        "agent_verifies",
        _final(80),
        verify_stopped_by="verify",
        chosen_steps="0",
        measured_steps="1,2",
        measured_refuted=1,
    )
    out = tmp_path / "rq2_report"
    assert report.main(["--results", str(tmp_path), "--out", str(out)]) == 0
    return out


class TestTheTables:
    def test_the_arms_table_carries_the_verdicts_cell_and_the_cas_beside_it(
        self, tmp_path: Path
    ) -> None:
        rows, _, run_id = make_tables.read_rq2(_report_run(tmp_path))
        rendered = make_tables.rq2_arms_table(rows, run_id)
        make_tables.check_preamble(rendered, "rq2_arms.tex")
        assert "\\label{tab:rq2-arms}" in rendered
        lines = [line for line in rendered.splitlines() if line.count("&") == 7]
        control, loop, agent = lines[1:]
        # Judge accuracy and decided, then the CAS's, on the common items.
        assert control.split(" & ")[1:3] == ["0.600", "100"]
        assert loop.split(" & ")[1:3] == ["0.900", "100"]
        assert agent.split(" & ")[1:5] == ["0.800", "100", "1.000", "100"]
        # Cost is the cumulative one at the returned attempt: two passes, 2,000.
        assert loop.split(" & ")[6] == "2\\,000"

    def test_the_curve_has_every_cap_of_both_agentic_arms(self, tmp_path: Path) -> None:
        _, verdicts, run_id = make_tables.read_rq2(_report_run(tmp_path))
        rendered = make_tables.rq2_curve_table(verdicts, run_id)
        make_tables.check_preamble(rendered, "rq2_curve.tex")
        rows = [line for line in rendered.splitlines() if line.count("&") == 8][1:]
        assert len(rows) == 2 * 4  # caps 0..3 in each arm
        first = rows[0].split(" & ")
        assert first[1:4] == ["0", "0.000", "100"]  # at cap 0 every judge says wrong
        assert first[6] == "100"  # and every item regenerated beyond it

    def test_the_behaviour_table_marks_what_the_first_arm_cannot_have(self, tmp_path: Path) -> None:
        _, verdicts, run_id = make_tables.read_rq2(_report_run(tmp_path))
        rendered = make_tables.rq2_behaviour_table(verdicts, run_id)
        make_tables.check_preamble(rendered, "rq2_behaviour.tex")
        of_which = next(line for line in rendered.splitlines() if "of which refuted" in line)
        assert of_which.split(" & ")[1:] == ["---", "100 \\\\"]

    def test_a_report_that_refused_its_verdicts_builds_no_table(self, tmp_path: Path) -> None:
        with pytest.raises(make_tables.TableError, match="refused its verdicts"):
            make_tables.read_rq2(_report_run(tmp_path, commit="old"))

    def test_two_report_runs_under_one_root_are_refused(self, tmp_path: Path) -> None:
        out = _report_run(tmp_path)
        (out / "second").mkdir()
        (out / "second" / "rq2_common.csv").write_text("arm\n", encoding="utf-8")
        with pytest.raises(make_tables.TableError, match="2 rq2_report runs"):
            make_tables.read_rq2(out)
