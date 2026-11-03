"""Generated tables: the escaping, the preamble constraint, the traceability.

The failures worth pinning are the ones discovered late. An unescaped underscore
breaks a build; a `\\toprule` breaks it in a document that does not load
`booktabs`; and a table with no run id is a figure nobody can trace back to the
measurement that produced it, which is how a hand-copied number becomes
indistinguishable from a measured one.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, ClassVar

import pytest


def _load() -> ModuleType:
    path = Path(__file__).resolve().parent.parent / "scripts" / "make_tables.py"
    spec = importlib.util.spec_from_file_location("make_tables", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


make_tables = _load()

REPO = Path(__file__).resolve().parent.parent

DOCUMENTS = [
    {
        "document_id": "gal_libro_esercizi_2011",
        "characters": "961604",
        "units": "1960",
        "chapters": "8",
        "labels": "493",
        "refs": "2687",
        "index_entries_raw": "262",
        "notation_density": "0.479",
        "unmarked_prose_fraction": "0.156",
    }
]
SEVERANCE = [
    {"document_id": "doc_a", "chunk_size": "512", "fraction_severed": "0.442"},
    {"document_id": "doc_a", "chunk_size": "1024", "fraction_severed": "0.333"},
]
BENCHMARKS = [
    {"dataset": "ugmath_linear_algebra_test", "answer_type_NV": "6449", "answer_type_MCS": "339"}
]


class TestEscaping:
    def test_underscores_are_escaped(self) -> None:
        """Role names and document ids are full of them, and an unescaped one
        starts a subscript and breaks the build."""
        assert make_tables.escape("worked_solution") == "worked\\_solution"

    def test_a_percent_would_otherwise_comment_out_the_rest_of_the_row(self) -> None:
        assert make_tables.escape("50%") == "50\\%"

    def test_thousands_use_a_thin_space(self) -> None:
        assert make_tables.thousands("961604") == "961\\,604"

    def test_a_non_numeric_value_is_escaped_rather_than_crashing(self) -> None:
        assert make_tables.thousands("n/a") == "n/a"

    def test_a_missing_fraction_becomes_a_dash_not_a_zero(self) -> None:
        """Zero would claim a measurement of zero; there is none."""
        assert make_tables.percentage("") == "---"


class TestThePreambleConstraint:
    """The thesis loads `array` and `longtable`, and **not** `booktabs`."""

    def test_no_generated_table_uses_a_package_the_thesis_lacks(self) -> None:
        for builder, rows in (
            (make_tables.documents_table, DOCUMENTS),
            (make_tables.severance_table, SEVERANCE),
            (make_tables.benchmark_table, BENCHMARKS),
        ):
            text = builder(rows, "run-x")
            make_tables.check_preamble(text, builder.__name__)
            assert "\\hline" in text

    def test_the_check_actually_rejects_one(self) -> None:
        """Otherwise it passes by inspecting nothing."""
        with pytest.raises(make_tables.TableError, match="toprule"):
            make_tables.check_preamble("\\begin{tabular}{l}\\toprule", "synthetic")


class TestTraceability:
    def test_every_table_names_the_run_it_came_from(self) -> None:
        text = make_tables.documents_table(DOCUMENTS, "corpus_stats-abc123")
        assert "corpus_stats-abc123" in text

    def test_it_says_not_to_edit_by_hand(self) -> None:
        """The comment is the only thing standing between a generated table and
        someone correcting a figure in place, which is how the wrong numbers got
        in."""
        text = make_tables.documents_table(DOCUMENTS, "run-x")
        assert "Do not edit" in text


class TestContent:
    def test_the_severance_table_is_one_row_per_size(self) -> None:
        text = make_tables.severance_table(SEVERANCE, "run-x")
        assert "44.2\\%" in text and "33.3\\%" in text

    def test_the_benchmark_table_says_where_each_type_is_routed(self) -> None:
        """The table's point is not the counts but that a choice never reaches
        the CAS."""
        text = make_tables.benchmark_table(BENCHMARKS, "run-x")
        assert "scalar" in text and "choice" in text

    def test_a_run_without_ugmath_is_refused_rather_than_half_built(self) -> None:
        with pytest.raises(make_tables.TableError, match="UGMathBench"):
            make_tables.benchmark_table([{"dataset": "umath_algebra_test"}], "run-x")


class TestRunSelection:
    def test_no_run_is_an_error_naming_the_fix(self, tmp_path: Path) -> None:
        with pytest.raises(make_tables.TableError, match=r"corpus_stats\.py"):
            make_tables.latest_run(tmp_path)

    def test_the_most_recent_complete_run_wins(self, tmp_path: Path) -> None:
        """Run ids are content hashes and carry no order, so choosing by name
        would be a guess about which measurement is current."""
        base = tmp_path / "corpus_stats"
        for name in ("run-old", "run-new"):
            (base / name).mkdir(parents=True)
            with (base / name / "documents.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["document_id"])
                writer.writeheader()
        (base / "run-new" / "documents.csv").touch()
        assert make_tables.latest_run(tmp_path).name == "run-new"

    def test_an_incomplete_run_is_not_selected(self, tmp_path: Path) -> None:
        """A directory with a manifest but no data is a run that failed; taking
        it would produce empty tables that look finished."""
        (tmp_path / "corpus_stats" / "run-broken").mkdir(parents=True)
        with pytest.raises(make_tables.TableError):
            make_tables.latest_run(tmp_path)


CORRECTNESS = [
    {
        "stratum": "fully_verifiable",
        "instrument": "cas",
        "n_items": 40,
        "n_correct": 31,
        "n_incorrect": 4,
        "n_undecided": 5,
        "accuracy_over_decided": 31 / 35,
        "undecided_rate": 5 / 40,
    },
    {
        "stratum": "fully_verifiable",
        "instrument": "llm_judge",
        "n_items": 40,
        "n_correct": 36,
        "n_incorrect": 4,
        "n_undecided": 0,
        "accuracy_over_decided": 0.9,
        "undecided_rate": 0.0,
    },
]


class TestTheCorrectnessTable:
    """D1 and D35 as a table: per (stratum, instrument), never combined, and the
    excluded denominator visible beside every ratio."""

    def test_the_undecided_count_sits_beside_the_accuracy(self) -> None:
        """`accuracy` divides by *decided* items. Printing the ratio without the
        count would hide that "the system was wrong" and "the instrument could
        not tell" had been separated at all."""
        text = make_tables.correctness_table(CORRECTNESS, "rq3-abc")
        assert "Undecided" in text
        header, *_ = [line for line in text.splitlines() if "Instrument" in line]
        assert header.index("Undecided") < header.index("Accuracy")

    def test_each_instrument_gets_its_own_row(self) -> None:
        text = make_tables.correctness_table(CORRECTNESS, "rq3-abc")
        assert "CAS" in text and "Validator" in text

    def test_no_total_row_is_produced(self) -> None:
        """`StratifiedCorrectnessReport` refuses to compute a cross-instrument
        figure; a table that added one in LaTeX would route around the refusal."""
        text = make_tables.correctness_table(CORRECTNESS, "rq3-abc")
        assert "Total" not in text and "Overall" not in text

    def test_it_carries_the_run_id_and_the_preamble_holds(self) -> None:
        text = make_tables.correctness_table(CORRECTNESS, "rq3-abc")
        assert "rq3-abc" in text
        make_tables.check_preamble(text, "correctness_table")

    def test_an_empty_report_is_refused_rather_than_rendered_blank(self) -> None:
        with pytest.raises(make_tables.TableError, match="no stratified correctness"):
            make_tables.correctness_table([], "rq3-abc")


class TestReadingAnRq3Run:
    def test_a_refusal_payload_fails_with_the_run_s_own_reason(self, tmp_path: Path) -> None:
        """The run already wrote why there is no report. Replacing that with a
        generic error would throw away the one explanation anybody wrote down."""
        (tmp_path / "correctness_umath.json").write_text(
            json.dumps({"report": None, "reason": "nobody stratified these 150 items"}),
            encoding="utf-8",
        )
        with pytest.raises(make_tables.TableError, match="nobody stratified"):
            make_tables.read_correctness(tmp_path, "umath")

    def test_a_missing_file_says_the_run_is_not_an_rq3_run(self, tmp_path: Path) -> None:
        """An RQ3 run writes the file either way, so its absence is diagnostic."""
        with pytest.raises(make_tables.TableError, match="completed RQ3 run"):
            make_tables.read_correctness(tmp_path, "umath")

    def test_a_report_is_read_back_with_the_run_id(self, tmp_path: Path) -> None:
        (tmp_path / "correctness_umath.json").write_text(
            json.dumps({"report": CORRECTNESS}), encoding="utf-8"
        )
        (tmp_path / "run_manifest.json").write_text(
            json.dumps({"run_id": "rq3-deadbeef"}), encoding="utf-8"
        )
        rows, run_id = make_tables.read_correctness(tmp_path, "umath")
        assert run_id == "rq3-deadbeef"
        assert len(rows) == 2


class TestTheCommittedTablesAreCurrent:
    """The gap every other test in this file leaves open.

    The tests above check what the generator does, on runs built by hand. None
    of them looks at the three `.tex` files that are actually committed and that
    Chapter 3 `\\input`s, so a table generated from an older run --- because
    somebody re-ran `corpus_stats.py` and not `make_tables.py` --- passes the
    whole suite while the chapter quotes figures nobody measured again.

    This is the same shape as the 181 orphaned evaluation texts: nothing fails,
    the artefact is simply older than what it claims to describe. There the fix
    was to make the builder prune; here it is to compare.

    Skipped, not passed, when there is no run to compare against: `results/` is
    gitignored, so on a clean clone and in CI there is nothing to check, and
    reporting that as agreement would be this test committing the error it
    exists to catch.
    """

    def test_regenerating_them_changes_nothing(self, tmp_path: Path) -> None:
        results_root = REPO / "results"
        runs = list((results_root / "corpus_stats").glob("*/documents.csv"))
        if not runs:
            pytest.skip("no corpus_stats run under results/ (not versioned)")

        exit_code = make_tables.main(["--results-root", str(results_root), "--out", str(tmp_path)])
        assert exit_code == 0

        committed = REPO / "docs" / "tables"
        stale = [
            path.name
            for path in sorted(tmp_path.glob("*.tex"))
            if self.without_provenance((committed / path.name).read_text(encoding="utf-8"))
            != self.without_provenance(path.read_text(encoding="utf-8"))
        ]
        assert not stale, (
            f"docs/tables/{stale} no longer match the current corpus_stats run: "
            "re-run scripts/make_tables.py"
        )

    @staticmethod
    def without_provenance(table: str) -> str:
        """The table minus the line naming the run it came from.

        The run id is a label, not a figure. Comparing it made this check fail
        anywhere a fresh `corpus_stats` run exists --- which is every clone, and
        every CI job, since generating a run is how the corpus figures become
        checkable at all. It would have been permanently red for the wrong
        reason, while what it exists to catch is a *number* that no longer
        matches the corpus.
        """
        return "\n".join(
            line for line in table.splitlines() if not line.startswith("% Generated by")
        )


RQ1_ROW = {
    "experiment_id": "rq1_chunking_unit_atomic",
    "embedding_model": "BAAI/bge-m3",
    "embedding_revision": "5617a9f6",
    "strategy": "unit_atomic",
    "size": 1024,
    "k": 5,
    "chunks_indexed": 947,
    "median_characters": 647,
    "build_seconds": 800.0,
    "ceiling_unit_recall": 1.0,
    "unit_recall": 0.071,
    "chunk_recall": 0.045,
    "ndcg": 0.034,
    "precision": 0.038,
    "n_judged": 287,
    "n_excluded_no_judgement": 25,
}


class TestTheRQ1Table:
    """The comparison RQ1 exists to make, and the two ways it could be a lie."""

    def write(self, root: Path, rows: list[dict[str, object]], *, manifest: bool = True) -> Path:
        run = root / "an_arm" / "abc123"
        run.mkdir(parents=True, exist_ok=True)
        if manifest:
            (run / make_tables.MANIFEST_FILENAME).write_text("{}", encoding="utf-8")
        (run / "retrieval.json").write_text(json.dumps(rows), encoding="utf-8")
        return root

    def test_a_result_with_no_manifest_is_refused(self, tmp_path: Path) -> None:
        """An unmanifested result has no traceable provenance --- no commit, no
        config hash, no model versions --- and the only safe thing to do with it
        is refuse it, which is `MissingManifestError`'s own reasoning."""
        root = self.write(tmp_path / "rq1", [RQ1_ROW], manifest=False)
        with pytest.raises(make_tables.TableError, match="no run_manifest"):
            make_tables.read_rq1(root)

    def test_a_manifested_result_is_read(self, tmp_path: Path) -> None:
        root = self.write(tmp_path / "rq1", [RQ1_ROW])
        assert len(make_tables.read_rq1(root)) == 1

    def test_a_stub_run_cannot_become_a_thesis_table(self, tmp_path: Path) -> None:
        """The stub's vectors are a hash expansion, not a model. Its figures are
        not reportable under any caveat, so they are refused rather than
        captioned."""
        root = self.write(
            tmp_path / "rq1",
            [{**RQ1_ROW, "embedding_model": make_tables.STUB_EMBEDDER}],
        )
        with pytest.raises(make_tables.TableError, match="scripted stub"):
            make_tables.read_rq1(root)

    def test_a_row_that_names_no_embedder_is_refused(self, tmp_path: Path) -> None:
        """Silence is not evidence of a real model: a row predating the field
        would otherwise pass the check above by omission."""
        row = {key: value for key, value in RQ1_ROW.items() if key != "embedding_model"}
        root = self.write(tmp_path / "rq1", [row])
        with pytest.raises(make_tables.TableError, match="declares no embedding_model"):
            make_tables.read_rq1(root)

    def test_an_empty_results_directory_is_refused(self, tmp_path: Path) -> None:
        (tmp_path / "rq1").mkdir()
        with pytest.raises(make_tables.TableError, match="no RQ1 results"):
            make_tables.read_rq1(tmp_path / "rq1")

    def test_a_control_cannot_become_a_thesis_table(self, tmp_path: Path) -> None:
        """`statement_and_permuted_topic` mislabels every item on purpose (D79).
        Its figures answer whether the topic supplies vocabulary or chapter
        locality --- a question about the measurement --- and a control that
        reaches a table has stopped being a control.

        **Dropped, not refused**, and one run's own output is why: a single
        invocation scores the reported condition, the sensitivity condition and
        the control against one index, so the three live in one file. Refusing
        the file made the documented recipe --- generate from `results/` ---
        impossible and left only a hand-filtered copy in a temp directory.
        """
        root = self.write(
            tmp_path / "rq1",
            [
                {**RQ1_ROW, "query_formulation": "statement"},
                {
                    **RQ1_ROW,
                    "query_formulation": "statement_and_permuted_topic",
                    "diagnostic_only": True,
                    "unit_recall": 0.9,
                },
            ],
        )
        read = make_tables.read_rq1(root)
        assert [row["query_formulation"] for row in read] == ["statement"]
        assert all(not row.get("diagnostic_only") for row in read)

    def test_a_run_of_nothing_but_controls_is_refused(self, tmp_path: Path) -> None:
        """Dropping every row must not leave an empty table: an empty RQ1 table
        reads as "the arms tie"."""
        root = self.write(
            tmp_path / "rq1",
            [
                {
                    **RQ1_ROW,
                    "query_formulation": "statement_and_permuted_topic",
                    "diagnostic_only": True,
                }
            ],
        )
        with pytest.raises(make_tables.TableError, match="reported query formulation"):
            make_tables.read_rq1(root)

    def test_only_the_reported_formulation_is_tabled(self, tmp_path: Path) -> None:
        """One run now scores several formulations against one index, so a file
        holds all of them. Rendering them together would put three conditions in
        one column with nothing saying which row is which."""
        root = self.write(
            tmp_path / "rq1",
            [
                {**RQ1_ROW, "query_formulation": "statement"},
                {**RQ1_ROW, "query_formulation": "statement_and_topic", "unit_recall": 0.5},
            ],
        )
        read = make_tables.read_rq1(root)
        assert [row["query_formulation"] for row in read] == ["statement"]

    def test_a_row_from_before_the_parameter_is_taken_at_face_value(self, tmp_path: Path) -> None:
        """The field postdates the first RQ1 runs. Dropping rows that lack it
        would silently empty the table for every result made before D79."""
        assert "query_formulation" not in RQ1_ROW
        root = self.write(tmp_path / "rq1", [RQ1_ROW])
        assert len(make_tables.read_rq1(root)) == 1

    def test_a_run_of_only_sensitivity_conditions_is_refused(self, tmp_path: Path) -> None:
        """Not silently empty: an empty table reads as "the arms tie"."""
        root = self.write(
            tmp_path / "rq1", [{**RQ1_ROW, "query_formulation": "statement_and_topic"}]
        )
        with pytest.raises(make_tables.TableError, match="reported query formulation"):
            make_tables.read_rq1(root)

    def test_two_embedders_in_one_root_are_refused(self, tmp_path: Path) -> None:
        """RQ1's third clause re-runs every arm under a second model (D87), and
        both sweeps write under `results/rq1/`. The table shows arm, budget and
        cut-off --- not the model --- so a root holding two prints every row
        twice, differing in a parameter the reader cannot see. Third axis of the
        defect already refused for the budget and the formulation (D81)."""
        root = self.write(
            tmp_path / "rq1",
            [
                {**RQ1_ROW, "embedding_model": "BAAI/bge-m3"},
                {**RQ1_ROW, "embedding_model": "Snowflake/snowflake-arctic-embed-l-v2.0"},
            ],
        )
        with pytest.raises(make_tables.TableError, match="more than one embedding model"):
            make_tables.read_rq1(root)

    def test_one_embedder_is_read_and_named_in_the_caption(self, tmp_path: Path) -> None:
        root = self.write(tmp_path / "rq1", [{**RQ1_ROW, "embedding_model": "BAAI/bge-m3"}])
        rendered = make_tables.rq1_table(make_tables.read_rq1(root), "run-1")
        assert "bge-m3" in rendered

    def test_the_table_cites_the_runs_that_measured_it(self, tmp_path: Path) -> None:
        """It used to be stamped with the corpus-statistics run id --- the run
        that counted characters in the two books --- in the line this script
        calls what makes a figure traceable to the run that measured it."""
        root = self.write(tmp_path / "rq1", [RQ1_ROW])
        assert "corpus_stats" not in make_tables.rq1_run_id(root)

    def test_a_root_with_no_manifest_has_no_provenance_and_is_refused(self, tmp_path: Path) -> None:
        bare = tmp_path / "rq1" / "arm" / "run"
        bare.mkdir(parents=True)
        with pytest.raises(make_tables.TableError, match="no manifested run"):
            make_tables.rq1_run_id(tmp_path / "rq1")

    def test_the_budget_is_a_column_a_reader_can_see(self) -> None:
        """Four budgets per arm, and the ratio between two arms moves with it
        (D81). Without the column the four rows read as repeats."""
        rendered = make_tables.rq1_table(
            [{**RQ1_ROW, "size": 256}, {**RQ1_ROW, "size": 2048}], "run-1"
        )
        assert "Budget" in rendered
        # `thousands` writes a LaTeX thin space, not a comma.
        assert "2\\,048" in rendered

    def test_the_ceiling_is_printed_beside_the_rate(self) -> None:
        """A rate without its ceiling is not interpretable, and the first RQ1
        run ever made is why: 0.089 read as a property of the retriever when it
        was a property of a filter."""
        rendered = make_tables.rq1_table([RQ1_ROW], "run-1")
        assert "Ceiling" in rendered
        assert "1.000" in rendered and "0.071" in rendered

    def test_the_caption_says_the_judgements_are_a_proxy(self) -> None:
        rendered = make_tables.rq1_table([RQ1_ROW], "run-1")
        assert "proxy for relevance" in rendered

    def test_an_undefined_metric_renders_as_a_dash_not_a_zero(self) -> None:
        """D7: an undefined metric is not zero, and a table that printed 0.000
        would report a measurement nobody made."""
        rendered = make_tables.rq1_table([{**RQ1_ROW, "ndcg": None}], "run-1")
        assert "---" in rendered

    def test_the_arm_name_is_escaped(self) -> None:
        """A LaTeX hazard in an arm name must not reach the document.

        This used to assert `"unit_atomic" not in rendered`, which named escaping
        and tested something else: the label turns underscores into spaces for
        presentation *before* escaping, so it passed on the cosmetic substitution
        and would have passed with `escape()` deleted. It is asserted here on
        characters escaping actually handles.
        """
        row = {**RQ1_ROW, "experiment_id": "rq1_chunking_a&b_100%"}
        rendered = make_tables.rq1_table([row], "run-1")
        assert "\\&" in rendered and "\\%" in rendered
        assert "a&b" not in rendered.replace("a\\&b", "")

    def test_the_arm_name_reads_as_words_not_as_an_identifier(self) -> None:
        """The presentation half, asserted separately from the safety half so
        neither can stand in for the other."""
        rendered = make_tables.rq1_table([RQ1_ROW], "run-1")
        assert "unit atomic" in rendered

    def test_arms_sharing_a_strategy_are_still_told_apart(self) -> None:
        """The baseline and its no-overlap control both report `fixed_size`, and
        the arm and its fill-matched control both report `unit_atomic`. A table
        keyed on the strategy printed four rows with two names and told the
        reader nothing about which was which."""
        rendered = make_tables.rq1_table(
            [
                {**RQ1_ROW, "experiment_id": "rq1_chunking_baseline_fixed"},
                {**RQ1_ROW, "experiment_id": "rq1_chunking_baseline_fixed_no_overlap"},
            ],
            "run-1",
        )
        assert "baseline fixed no overlap" in rendered
        assert len([line for line in rendered.splitlines() if "baseline fixed" in line]) == 2

    def test_the_retrieved_volume_travels_with_every_row(self) -> None:
        """The arms are comparable at equal volume, not at equal k. A table
        without this column invites the reader to compare across a row."""
        rendered = make_tables.rq1_table([RQ1_ROW], "run-1")
        assert "Chars@$k$" in rendered
        assert "comparable at equal volume" in rendered


def _cas_row(item_id: str, derivation: str) -> dict[str, str]:
    return {
        "item_id": item_id,
        "stratum": "fully_verifiable",
        "instrument": "cas",
        "correct": "True",
        "derivation": derivation,
        "note": "",
    }


def _judge_row(item_id: str, correct: str) -> dict[str, str]:
    return {
        "item_id": item_id,
        "stratum": "fully_verifiable",
        "instrument": "llm_judge",
        "correct": correct,
        "derivation": "",
        "note": "",
    }


class TestTheJointTableRefusesAGridOfZeros:
    """The failure this guard exists for is a table that LOOKS like a result.

    UGMathBench runs without a validator by design (D22), so its correctness
    rows are CAS-only. `cross_tabulate` files every item as unpaired --- correct
    behaviour for a pure function --- and the rendered table is twelve zeros,
    which reads as "perfect agreement, no disagreement anywhere" and means
    "there is no second instrument".
    """

    def test_cas_only_records_are_refused(self) -> None:
        module = _load()
        rows = [_cas_row(f"u{i}", "verified") for i in range(4)]
        with pytest.raises(module.TableError, match="both instruments"):
            module.agreement_table(rows, "run", "umath")

    def test_the_message_names_the_two_ways_it_happens(self) -> None:
        """A leg that was never meant to have a judge, and a judge that never
        answered, produce the same shape and need telling apart by a reader."""
        module = _load()
        with pytest.raises(module.TableError) as excinfo:
            module.agreement_table([_cas_row("u1", "refuted")], "run", "umath")
        message = str(excinfo.value)
        assert "without a validator" in message
        assert "never answered" in message

    def test_paired_records_still_produce_the_table(self) -> None:
        """The other half: a guard that refused everything would be worse than
        the zeros it prevents."""
        module = _load()
        rows = [
            _cas_row("i1", "refuted"),
            _judge_row("i1", "True"),
            _cas_row("i2", "verified"),
            _judge_row("i2", "True"),
        ]
        text = module.agreement_table(rows, "run", "umath")
        assert "tab:rq3-agreement" in text
        assert "Refuted" in text and "Sound" in text
        module.check_preamble(text, "rq3_agreement.tex")

    def test_a_run_with_only_unpairable_cas_rows_is_refused_too(self) -> None:
        """`derivation` empty is the other route to nothing paired: the CAS row
        scores the final step's claims and crossing that with the judge is the
        comparison `agreement.py` refuses (D21), so such a row cannot pair."""
        module = _load()
        rows = [_cas_row("i1", ""), _judge_row("i1", "True")]
        with pytest.raises(module.TableError, match="both instruments"):
            module.agreement_table(rows, "run", "umath")


class TestALegWithoutAJudgeStillGetsItsGoodTable:
    """`--rq3-leg ugmath` must not cost the correctness table.

    Its CAS marginals are perfectly valid; only the joint table is impossible.
    Before the split the two shared a `try`, so refusing the second threw away
    the first and `main` exited 2 with nothing written.
    """

    def test_correctness_is_written_and_agreement_is_not(self, tmp_path: Path) -> None:
        module = _load()
        results_root = Path(__file__).resolve().parent.parent / "results"
        if not list((results_root / "corpus_stats").glob("*/documents.csv")):
            pytest.skip("no corpus_stats run under results/ (not versioned)")

        run = tmp_path / "run"
        run.mkdir()
        (run / "correctness_ugmath.json").write_text(
            json.dumps(
                {
                    "report": [
                        {
                            "stratum": "fully_verifiable",
                            "instrument": "cas",
                            "n_items": 2,
                            "n_correct": 1,
                            "n_incorrect": 1,
                            "n_undecided": 0,
                            "accuracy_over_decided": 0.5,
                        }
                    ],
                    "reason": None,
                }
            ),
            encoding="utf-8",
        )
        with (run / "correctness_ugmath.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["item_id", "stratum", "instrument", "correct", "derivation", "note"],
            )
            writer.writeheader()
            for row in (_cas_row("g1", "verified"), _cas_row("g2", "refuted")):
                writer.writerow(row)

        out = tmp_path / "tables"
        code = module.main(
            [
                "--results-root",
                str(results_root),
                "--out",
                str(out),
                "--rq3-run",
                str(run),
                "--rq3-leg",
                "ugmath",
            ]
        )
        assert code == 0
        assert (out / "rq3_correctness_ugmath.tex").is_file()
        assert not (out / "rq3_agreement_ugmath.tex").exists()


class TestTheCasRowMeansSomethingDifferentPerLeg:
    """D21's footnote, which was saying the wrong thing on the GAL leg.

    The sentence exists to stop a reader taking the gap between the CAS row and
    the judge row for a disagreement rate. It said *"the CAS row scores the
    final answer against the benchmark reference"* on every leg, and on GAL that
    is false: the exercise book's solutions are authored prose, not a parsed
    answer field, so `verify_answer` is never called and an item is correct when
    the claims of its final step are TRUE (`gal_harness`, D15).

    A generated table carrying a wrong explanation of its own numbers is worse
    than one carrying none --- the sentence is there because the figure is easy
    to misread, and it was pointing the misreading the wrong way.
    """

    @staticmethod
    def _rows() -> list[dict[str, object]]:
        return [
            {
                "stratum": "fully_verifiable",
                "instrument": "cas",
                "n_items": 10,
                "n_correct": 7,
                "n_incorrect": 1,
                "n_undecided": 2,
                "accuracy_over_decided": 0.875,
            }
        ]

    def test_gal_does_not_claim_a_stored_reference(self) -> None:
        rendered = make_tables.correctness_table(self._rows(), "abc123", "gal")
        assert "stores no reference answer" in rendered
        assert "against the benchmark reference" not in rendered

    def test_umath_still_says_it_matches_the_reference(self) -> None:
        """The other direction: the benchmark legs DO match a stored answer, and
        the fix must not erase that."""
        rendered = make_tables.correctness_table(self._rows(), "abc123", "umath")
        assert "against the benchmark reference" in rendered
        assert "stores no reference answer" not in rendered

    def test_both_keep_the_sentence_the_note_exists_for(self) -> None:
        for leg in ("gal", "umath"):
            rendered = make_tables.correctness_table(self._rows(), "abc123", leg)
            assert "not a disagreement rate" in rendered, leg

    def test_the_leg_without_a_validator_does_not_explain_a_judge_row(self) -> None:
        """UGMathBench runs without a validator, so its note says there is no judge row
        rather than explaining one."""
        rendered = make_tables.correctness_table(self._rows(), "abc123", "ugmath")
        assert "no validator row" in rendered
        assert "the validator row is" not in rendered

    def test_a_new_leg_must_write_its_own_sentence(self) -> None:
        """Inheriting another leg's is what produced the defect. A leg with no
        recorded meaning raises instead of borrowing one."""
        with pytest.raises(make_tables.TableError, match="no CAS-row meaning"):
            make_tables.correctness_table(self._rows(), "abc123", "some_new_benchmark")


class TestTheDownstreamTable:
    """RQ1's second half, whose figures lived only in prose until 2026-09-09 ---
    against this repository's own rule that a thesis table is generated."""

    def write(self, root: Path, arm: str, size: int, **extra: Any) -> Path:
        run = root / f"rq1_downstream_{arm}" / f"run-{arm}-{size}"
        run.mkdir(parents=True)
        (run / make_tables.MANIFEST_FILENAME).write_text(
            json.dumps({"run_id": f"run-{arm}-{size}"}), encoding="utf-8"
        )
        (run / "correctness_downstream.json").write_text(
            json.dumps(
                {
                    "arm": f"rq1_downstream_{arm}",
                    "size": size,
                    "k": 5,
                    "report": [
                        {
                            "stratum": "fully_verifiable",
                            "instrument": "cas",
                            "n_items": 203,
                            "n_correct": 28,
                            "n_incorrect": 14,
                            "n_undecided": 161,
                            "accuracy_over_decided": 28 / 42,
                            "undecided_rate": 161 / 203,
                        }
                    ],
                }
                | extra
            ),
            encoding="utf-8",
        )
        return root

    def test_another_questions_arm_under_the_same_root_is_not_rq1s(self, tmp_path: Path) -> None:
        """RQ5's retrieval arms are run by the same downstream runner and live
        under the same root; they are not RQ1 cells."""
        self.write(tmp_path, "baseline_fixed", 2048)
        other = tmp_path / "rq5_nemotron_retrieval" / "run-x"
        other.mkdir(parents=True)
        (other / "correctness_downstream.json").write_text(
            json.dumps({"arm": "rq5_nemotron_retrieval", "size": 2048, "k": 20, "report": [{}]}),
            encoding="utf-8",
        )
        arms = {c["arm"] for c in make_tables.read_rq1_downstream(tmp_path)}
        assert arms == {"baseline_fixed"}

    def test_a_limited_run_cannot_become_a_table(self, tmp_path: Path) -> None:
        root = self.write(tmp_path / "down", "baseline_fixed", 1024, limited=True)
        with pytest.raises(make_tables.TableError, match="limited run"):
            make_tables.read_rq1_downstream(root)

    def test_the_denominators_are_columns(self, tmp_path: Path) -> None:
        """`Decided` beside the rate, because 0.667 over 42 of 203 and 0.667 over
        200 of 203 are not the same claim."""
        root = self.write(tmp_path / "down", "baseline_fixed", 1024, limited=False)
        rendered = make_tables.rq1_downstream_table(make_tables.read_rq1_downstream(root), "r")
        assert "Decided" in rendered
        assert "Items" in rendered
        assert " 42 " in rendered and " 203 " in rendered

    def test_strata_and_instruments_stay_apart(self, tmp_path: Path) -> None:
        """D1: a certification and a judgement answer different questions, so
        they are columns of the key and never averaged into one row."""
        root = self.write(tmp_path / "down", "baseline_fixed", 1024, limited=False)
        rendered = make_tables.rq1_downstream_table(make_tables.read_rq1_downstream(root), "r")
        assert "Stratum" in rendered and "Instrument" in rendered

    def test_an_empty_root_is_refused_rather_than_rendered_empty(self, tmp_path: Path) -> None:
        (tmp_path / "down").mkdir()
        with pytest.raises(make_tables.TableError, match="no downstream results"):
            make_tables.read_rq1_downstream(tmp_path / "down")


class TestARepeatedRunIsRefused:
    """A run id is a uuid, so a re-run lands beside its predecessor instead of
    replacing it, and a reader that summed the two would print every row twice
    in a table whose columns cannot show which run each came from."""

    def test_two_runs_of_one_condition_are_refused(self, tmp_path: Path) -> None:
        root = tmp_path / "rq1"
        for run in ("first", "second"):
            directory = root / "rq1_chunking_unit_atomic" / run
            directory.mkdir(parents=True)
            (directory / make_tables.MANIFEST_FILENAME).write_text("{}", encoding="utf-8")
            (directory / "retrieval.json").write_text(json.dumps([RQ1_ROW]), encoding="utf-8")
        with pytest.raises(make_tables.TableError, match="two runs of"):
            make_tables.read_rq1(root)

    def test_one_run_per_condition_passes(self, tmp_path: Path) -> None:
        """The falsification: the guard must not fire on the layout every sweep
        actually writes, where budgets and cut-offs differ within one run."""
        root = tmp_path / "rq1"
        directory = root / "rq1_chunking_unit_atomic" / "only"
        directory.mkdir(parents=True)
        (directory / make_tables.MANIFEST_FILENAME).write_text("{}", encoding="utf-8")
        rows = [{**RQ1_ROW, "size": size, "k": k} for size in (1024, 2048) for k in (5, 20)]
        (directory / "retrieval.json").write_text(json.dumps(rows), encoding="utf-8")
        assert len(make_tables.read_rq1(root)) == 4


class TestTheQueryIsAConditionOfTheDownstreamTable:
    """D100: the same budget, cut-off and ceiling ran twice, once retrieving
    with the statement and once with the reformulated query. Sharing a column
    would average two conditions into a figure belonging to neither."""

    def cell(self, query: str, accuracy: float) -> dict[str, Any]:
        return {
            "stratum": "fully_verifiable",
            "instrument": "llm_judge",
            "arm": "baseline_fixed",
            "size": 2048,
            "k": 20,
            "context_characters": 28000,
            "query_formulation": query,
            "accuracy_over_decided": accuracy,
            "n_correct": 130,
            "n_incorrect": 30,
            "n_undecided": 43,
            "n_items": 203,
        }

    def test_the_two_queries_are_two_rows(self) -> None:
        rendered = make_tables.rq1_downstream_table(
            [self.cell("statement", 0.774), self.cell("reformulated", 0.806)], "abc123"
        )
        assert "statement" in rendered and "reformulated" in rendered
        assert "Query" in rendered

    def test_a_run_that_names_none_reads_as_the_statement(self) -> None:
        """Every pass before 2026-09-13 retrieved with the statement and said so
        in its manifest notes; reading the absent field as anything else would
        relabel four cells."""
        legacy = {
            k: v for k, v in self.cell("statement", 0.774).items() if k != "query_formulation"
        }
        rendered = make_tables.rq1_downstream_table([legacy], "abc123")
        assert "statement" in rendered

    def test_the_extract_marks_the_reformulated_column(self) -> None:
        control = [
            {
                "stratum": "fully_verifiable",
                "instrument": "llm_judge",
                "accuracy_over_decided": 0.829,
                "n_correct": 141,
                "n_incorrect": 29,
                "n_undecided": 33,
                "n_items": 203,
            }
        ]
        rendered = make_tables.rq1_downstream_extract_table(
            [self.cell("statement", 0.774), self.cell("reformulated", 0.806)], control, "abc123"
        )
        assert "ref." in rendered
        assert "0.774 (160)" in rendered and "0.806 (160)" in rendered


class TestTheConditionalTable:
    """D101: the within-cell split, with the control split beside it."""

    def arm(
        self, name: str, hit: tuple[int, int], miss: tuple[int, int], control: bool = True
    ) -> dict[str, Any]:
        def cells(h: tuple[int, int], m: tuple[int, int]) -> list[dict[str, Any]]:
            return [
                {
                    "stratum": "fully_verifiable",
                    "instrument": "llm_judge",
                    "hit": True,
                    "correct": h[0],
                    "incorrect": h[1],
                    "undecided": 0,
                },
                {
                    "stratum": "fully_verifiable",
                    "instrument": "llm_judge",
                    "hit": False,
                    "correct": m[0],
                    "incorrect": m[1],
                    "undecided": 0,
                },
            ]

        return {
            "arm": name,
            "cells": cells(hit, miss),
            "control_cells": cells((8, 2), (7, 3)) if control else None,
        }

    def test_the_gap_and_the_control_gap_sit_side_by_side(self) -> None:
        rendered = make_tables.rq1_conditional_table(
            [self.arm("baseline_fixed", (9, 1), (6, 4))], "abc123"
        )
        row = next(line for line in rendered.splitlines() if line.startswith("baseline fixed"))
        assert row.startswith("baseline fixed & 0.900 & 10 & 0.600 & 10 & +0.300 & +0.100")

    def test_a_join_without_a_control_says_so(self) -> None:
        """No control is not a zero gap: it is a comparison nobody made."""
        rendered = make_tables.rq1_conditional_table(
            [self.arm("baseline_fixed", (9, 1), (6, 4), control=False)], "abc123"
        )
        row = next(line for line in rendered.splitlines() if line.startswith("baseline fixed"))
        assert row.strip().removesuffix("\\\\").strip().endswith("---")

    def test_the_two_decided_columns_have_distinct_names(self) -> None:
        """A checker addressing a cell by its header slug reads the first of two
        equal names for both; the second count would be unaddressable."""
        rendered = make_tables.rq1_conditional_table(
            [self.arm("baseline_fixed", (9, 1), (6, 4))], "abc123"
        )
        assert "Hit dec." in rendered and "Miss dec." in rendered

    def test_two_joins_under_one_root_are_refused(self, tmp_path: Path) -> None:
        for run in ("a", "b"):
            directory = tmp_path / run
            directory.mkdir()
            (directory / make_tables.MANIFEST_FILENAME).write_text(
                '{"run_id": "x"}', encoding="utf-8"
            )
            (directory / "conditional.json").write_text(
                json.dumps({"arms": [self.arm("baseline_fixed", (1, 1), (1, 1))]}), encoding="utf-8"
            )
        with pytest.raises(make_tables.TableError, match="2 conditional joins"):
            make_tables.read_rq1_conditional(tmp_path)


class TestTheEmbedderTableIsATableOfItsOwn:
    def test_the_second_encoder_gets_its_own_label(self) -> None:
        rendered = make_tables.rq1_table(
            [{**RQ1_ROW, "embedding_model": "Snowflake/x"}], "abc123", label="tab:rq1-embedder"
        )
        assert "tab:rq1-embedder" in rendered and "tab:rq1-retrieval}" not in rendered

    def test_its_arm_labels_drop_the_sweep_prefix(self) -> None:
        assert make_tables.arm_label({"experiment_id": "rq1_embedder_unit_atomic"}) == "unit atomic"


class TestTheRetrievalV2Tables:
    """D97--D99: eight conditions, each one declared parameter away from the
    reference, and a control that must never be read as a result."""

    def row(self, experiment: str, query: str, k: int, hit: float, **over: Any) -> dict[str, Any]:
        return {
            "experiment_id": experiment,
            "query_formulation": query,
            "size": 2048,
            "k": k,
            "unit_recall": hit / 2,
            "unit_hit_rate": hit,
            "embedding_model": "BAAI/bge-m3",
            "retriever_kind": "exact_numpy",
        } | over

    def rows(self) -> list[dict[str, Any]]:
        built = []
        for k in (5, 20):
            built += [
                self.row("retrieval_v2_query_baseline_fixed", "statement", k, 0.22),
                self.row("retrieval_v2_headers_baseline_fixed", "statement", k, 0.24),
                self.row(
                    "retrieval_v2_bm25_baseline_fixed",
                    "statement",
                    k,
                    0.21,
                    embedding_model="none (bm25)",
                    retriever_kind="bm25",
                ),
                self.row("retrieval_v2_hybrid_baseline_fixed", "statement", k, 0.22),
                self.row("retrieval_v2_hybrid_headers_baseline_fixed", "statement", k, 0.20),
                self.row("retrieval_v2_query_baseline_fixed", "reformulated", k, 0.47),
                self.row(
                    "retrieval_v2_query_baseline_fixed", "statement_and_reformulated", k, 0.47
                ),
                self.row("retrieval_v2_query_baseline_fixed", "permuted_reformulated", k, 0.08),
            ]
        return built

    def test_every_condition_has_its_label(self) -> None:
        labels = {make_tables.v2_condition(row) for row in self.rows()}
        assert labels == {label for (_, _, label) in make_tables.V2_CONDITIONS}

    def test_the_control_is_named_as_a_control(self) -> None:
        """A permuted query that read like a condition would be a finding about
        nothing; the label carries what it is."""
        row = self.row("retrieval_v2_query_baseline_fixed", "permuted_reformulated", 5, 0.08)
        assert "control" in make_tables.v2_condition(row)

    def test_an_unknown_lever_is_refused(self) -> None:
        with pytest.raises(make_tables.TableError):
            make_tables.v2_condition(
                self.row("retrieval_v2_rerank_baseline_fixed", "statement", 5, 0.3)
            )

    def test_the_extract_lists_the_reference_first_and_the_control_last(self) -> None:
        rendered = make_tables.retrieval_v2_extract_table(self.rows(), "abc123")
        body = [line for line in rendered.splitlines() if "&" in line and "Condition" not in line]
        assert body[0].startswith("statement (reference)")
        assert body[-1].startswith("another item")

    def test_the_extract_cells_are_plain_numbers_a_marker_can_address(self) -> None:
        """`0.47 (0.26)` is a label to the prose checker; separate columns are
        what let a sentence in the chapter be tied to a cell."""
        rendered = make_tables.retrieval_v2_extract_table(self.rows(), "abc123")
        row = next(
            line for line in rendered.splitlines() if line.startswith("reformulated query &")
        )
        assert "0.470 & 0.235 & 0.470 & 0.235" in row

    def test_a_lexical_row_does_not_make_the_root_a_two_encoder_root(self, tmp_path: Path) -> None:
        run = tmp_path / "v2" / "arm" / "run"
        run.mkdir(parents=True)
        (run / make_tables.MANIFEST_FILENAME).write_text("{}", encoding="utf-8")
        (run / "retrieval.json").write_text(json.dumps(self.rows()), encoding="utf-8")
        assert len(make_tables.read_retrieval_v2(tmp_path / "v2")) == len(self.rows())


class TestTheHitRateColumn:
    """D96: the recall never travels alone, and a run that predates the metric
    says so rather than reporting a zero."""

    def test_a_run_that_never_measured_it_prints_a_dash(self) -> None:
        """`0.000` would read as "measured, surfaced nothing" --- the shape of
        every stale number this repository has had to retract."""
        legacy = {k: v for k, v in RQ1_ROW.items() if k != "unit_hit_rate"}
        rendered = make_tables.rq1_table([legacy], "abc123")
        row = next(line for line in rendered.splitlines() if "unit atomic" in line)
        # Recall, then the hit rate's own cell, then chunk recall: the dash sits
        # where the figure would, and is not a coincidence of another column.
        assert "1.000 & 0.071 & --- & 0.045" in row

    def test_a_run_that_measured_it_shows_it_beside_the_recall(self) -> None:
        rendered = make_tables.rq1_table([{**RQ1_ROW, "unit_hit_rate": 0.314}], "abc123")
        row = next(line for line in rendered.splitlines() if "unit atomic" in line)
        assert "1.000 & 0.071 & 0.314 & 0.045" in row
        assert "Hit" in rendered

    def test_the_extract_carries_the_hit_rate_in_parentheses(self) -> None:
        rows = [
            {
                "experiment_id": f"rq1_chunking_{arm}",
                "size": 1024,
                "k": k,
                "unit_recall": 0.1,
                "unit_hit_rate": 0.3,
                "embedding_model": "BAAI/bge-m3",
            }
            for arm in make_tables.EXTRACT_ARMS
            for k in make_tables.EXTRACT_CUT_OFFS
        ]
        rendered = make_tables.rq1_retrieval_extract_table(rows, "abc123")
        assert "0.100 (0.30)" in rendered

    def test_the_extract_omits_it_for_a_run_that_lacks_it(self) -> None:
        rows = [
            {
                "experiment_id": f"rq1_chunking_{arm}",
                "size": 1024,
                "k": k,
                "unit_recall": 0.1,
                "embedding_model": "BAAI/bge-m3",
            }
            for arm in make_tables.EXTRACT_ARMS
            for k in make_tables.EXTRACT_CUT_OFFS
        ]
        rendered = make_tables.rq1_retrieval_extract_table(rows, "abc123")
        row = next(line for line in rendered.splitlines() if line.startswith("1\\,024 & 5 &"))
        assert row.strip() == "1\\,024 & 5 & 0.100 & 0.100 & 0.100 & 0.100 \\\\"


class TestTheChapterExtracts:
    """D95: both RQ1 tables stay whole in the appendix; the chapter carries an
    extract chosen by a property of the design, never by which arm leads."""

    def retrieval_row(self, experiment: str, size: int, k: int, recall: float) -> dict[str, Any]:
        return {
            "experiment_id": experiment,
            "size": size,
            "k": k,
            "unit_recall": recall,
            "embedding_model": "BAAI/bge-m3",
        }

    def judge_cell(self, arm: str, ctx: int, decided: int = 165, **over: Any) -> dict[str, Any]:
        base = {
            "stratum": "fully_verifiable",
            "instrument": "llm_judge",
            "arm": arm,
            "size": 2048,
            "k": 20,
            "context_characters": ctx,
            "accuracy_over_decided": 0.8,
            "n_correct": decided - 30,
            "n_incorrect": 30,
            "n_undecided": 203 - decided,
            "n_items": 203,
        }
        return base | over

    def test_retrieval_extract_is_four_arms_at_the_two_ends_of_the_sweep(self) -> None:
        rows = [
            self.retrieval_row("rq1_chunking_baseline_fixed", 1024, k, 0.1) for k in (5, 10, 50)
        ] + [self.retrieval_row("rq1_chunking_baseline_fixed_no_overlap", 1024, 5, 0.1)]
        rendered = make_tables.rq1_retrieval_extract_table(rows, "run-1")
        cut_offs = {
            line.split(" & ")[1] for line in rendered.splitlines() if line.startswith("1\\,024 &")
        }
        assert cut_offs == {"5", "50"}
        assert "no overlap" not in rendered
        assert "baseline fixed" in rendered

    def test_the_retrieval_extract_has_one_column_per_arm(self) -> None:
        """Eight conditions as columns ran 170pt past the text block the first
        time the thesis compiled; four arms as columns fit."""
        rows = [
            self.retrieval_row(f"rq1_chunking_{arm}", size, k, 0.1)
            for arm in make_tables.EXTRACT_ARMS
            for size in (256, 2048)
            for k in make_tables.EXTRACT_CUT_OFFS
        ]
        rendered = make_tables.rq1_retrieval_extract_table(rows, "run-1")
        header = next(line for line in rendered.splitlines() if line.startswith("Budget &"))
        assert header.count("&") == 1 + len(make_tables.EXTRACT_ARMS)

    def test_the_downstream_extract_stacks_each_condition_in_its_header(self) -> None:
        cells = [self.judge_cell("unit_atomic", 8000), self.judge_cell("unit_atomic", 28000)]
        control = [self.judge_cell("control", 8000)]
        rendered = make_tables.rq1_downstream_extract_table(cells, control, "run-1")
        header = next(line for line in rendered.splitlines() if line.startswith("Arm &"))
        assert header.count("\\begin{tabular}[b]") == 2
        assert "2\\,048\\\\$k$=20\\\\28\\,000" in header

    def test_downstream_extract_is_the_judge_with_the_control_row(self) -> None:
        cells = [
            self.judge_cell("unit_atomic", 8000, decided=170),
            self.judge_cell("unit_atomic", 8000, instrument="cas", accuracy_over_decided=0.1),
        ]
        control = [self.judge_cell("control", 8000, decided=170, accuracy_over_decided=0.829)]
        rendered = make_tables.rq1_downstream_extract_table(cells, control, "run-1")
        assert "no retrieval" in rendered
        assert "0.829 (170)" in rendered
        assert "0.100" not in rendered

    def test_two_ceilings_are_two_columns(self) -> None:
        """The ceiling is a condition parameter: the k=20 pass at 8,000 characters
        and the one at 28,000 must not share a column (D95)."""
        cells = [self.judge_cell("unit_atomic", 8000), self.judge_cell("unit_atomic", 28000)]
        control = [self.judge_cell("control", 8000)]
        rendered = make_tables.rq1_downstream_extract_table(cells, control, "run-1")
        assert "8\\,000" in rendered and "28\\,000" in rendered

    def test_the_control_must_be_exactly_one_run(self, tmp_path: Path) -> None:
        for run in ("a", "b"):
            (tmp_path / run).mkdir()
            (tmp_path / run / "correctness_gal.json").write_text(
                json.dumps({"report": [self.judge_cell("control", 8000)]}), encoding="utf-8"
            )
        with pytest.raises(make_tables.TableError, match="exactly one run"):
            make_tables.read_rq1_control(tmp_path)

    def test_the_full_downstream_table_shows_the_ceiling(self) -> None:
        rendered = make_tables.rq1_downstream_table(
            [self.judge_cell("unit_atomic", 28000)], "run-1"
        )
        assert "Ctx" in rendered and "28\\,000" in rendered


class TestTheTablesTypesetInTheThesis:
    """Three defects the first compilation of the thesis found (2026-09-14), none
    of which any test could see because nothing here runs LaTeX."""

    def rows(self, n: int) -> list[list[str]]:
        return [[f"arm {i}", "0.100"] for i in range(n)]

    def render(self, n: int, **over: Any) -> str:
        arguments: dict[str, Any] = {
            "caption": "A name. And the paragraph that explains it: at length.",
            "label": "tab:x",
            "column_spec": "lr",
            "header": ["Arm", "Recall"],
            "rows": self.rows(n),
            "run_id": "run-1",
        } | over
        return str(make_tables.table(**arguments))

    def test_a_table_taller_than_a_page_is_a_longtable(self) -> None:
        """A float is never broken: the rows below the page edge were not in the
        PDF, and all three appendix tables lost about two thirds of theirs."""
        tall = self.render(make_tables.FLOAT_MAX_ROWS + 1)
        assert "\\begin{longtable}" in tall and "\\begin{table}" not in tall
        assert "\\endhead" in tall and "\\endfoot" in tall
        short = self.render(make_tables.FLOAT_MAX_ROWS)
        assert "\\begin{table}" in short and "longtable" not in short

    def test_every_row_survives_the_switch(self) -> None:
        tall = self.render(make_tables.FLOAT_MAX_ROWS + 5)
        for i in range(make_tables.FLOAT_MAX_ROWS + 5):
            assert f"arm {i} & 0.100 \\\\" in tall

    def test_the_longtable_scopes_its_font_to_itself(self) -> None:
        """`longtable` is not a float, so without a group the size change would
        run on into the chapter text that follows."""
        tall = self.render(make_tables.FLOAT_MAX_ROWS + 1, font="\\scriptsize")
        body = tall.split("\\begingroup", 1)[1]
        assert body.rstrip().endswith("\\endgroup")
        assert "\\scriptsize" in body

    def test_no_caption_line_can_be_read_as_a_header_row(self) -> None:
        """`verify_prose.py` takes the first line ending in a row break as the
        header; a caption carrying `\\&` would have become one."""
        tall = self.render(make_tables.FLOAT_MAX_ROWS + 1, caption="Arms \\& budgets. More.")
        caption = next(line for line in tall.splitlines() if "\\caption" in line)
        assert not caption.rstrip().endswith("\\\\")

    def test_the_list_of_tables_gets_the_first_sentence(self) -> None:
        """The captions are paragraphs, and the list printed them whole."""
        rendered = self.render(3)
        assert "\\caption[{A name.}]{A name. And the paragraph" in rendered

    def test_a_decimal_or_a_brace_does_not_end_the_sentence(self) -> None:
        assert make_tables.first_sentence("Recall at 3.35 units {e.g. this}. Rest.") == (
            "Recall at 3.35 units {e.g. this}."
        )
        assert make_tables.first_sentence("Retrieval v2 in full (D97--D99): each arm.") == (
            "Retrieval v2 in full (D97--D99)."
        )

    def test_a_caption_of_one_sentence_needs_no_short_form(self) -> None:
        assert "\\caption{A name.}" in self.render(3, caption="A name.")

    def test_the_three_rq3_legs_are_three_different_entries(self) -> None:
        """Their captions are identical; their entries in the list must not be."""
        entries = {
            make_tables.captioned("Correctness per stratum. More.", leg).split("]")[0]
            for leg in make_tables.LEG_TITLES
        }
        assert len(entries) == len(make_tables.LEG_TITLES)


class TestTheRq4PriceList:
    """A cost in currency is printed only from a list that says whose and when.

    The rates of hosted models move, so a figure computed today and read next year
    is wrong unless the table carries the date and the source beside it (D109).
    """

    FULL: ClassVar[dict[str, Any]] = {
        "provider": "Esempio",
        "model": "modello-x",
        "date": "2026-09-20",
        "source": "esempio.invalid/prezzi",
        "currency": "EUR",
        "input_per_million": 0.5,
        "output_per_million": 1.5,
    }

    def _file(self, tmp_path: Path, payload: dict[str, Any]) -> Path:
        path = tmp_path / "prezzi.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_no_list_is_no_cost_column_rather_than_a_guessed_rate(self) -> None:
        assert make_tables.read_price_list(None) is None

    @pytest.mark.parametrize("missing", sorted(FULL))
    def test_every_declared_field_is_required(self, tmp_path: Path, missing: str) -> None:
        payload = {key: value for key, value in self.FULL.items() if key != missing}
        with pytest.raises(make_tables.TableError, match=missing):
            make_tables.read_price_list(self._file(tmp_path, payload))

    def test_a_rate_that_is_not_a_number_is_refused(self, tmp_path: Path) -> None:
        payload = self.FULL | {"input_per_million": "mezzo euro"}
        with pytest.raises(make_tables.TableError):
            make_tables.read_price_list(self._file(tmp_path, payload))

    def test_the_cost_is_the_median_items_tokens_at_the_two_rates(self) -> None:
        row = {
            "median_generator_prompt_tokens": "2000000",
            "median_generator_completion_tokens": "1000000",
        }
        # 2M input at 0.5 plus 1M output at 1.5, per million.
        assert make_tables.item_cost(row, self.FULL) == pytest.approx(1.0 + 1.5)

    def test_a_run_without_the_token_columns_gets_no_cost(self) -> None:
        assert make_tables.item_cost({"median_latency_ms": "10"}, self.FULL) is None


class TestTheRq5Table:
    """RQ5's table: eight arms, three strata, both instruments, never merged (D1, D116)."""

    @staticmethod
    def _rows() -> list[dict[str, str]]:
        rows = []
        for arm, _ in make_tables.RQ5_ARMS:
            for stratum, _ in make_tables.RQ5_STRATA:
                for instrument, correct in (("cas", 3), ("llm_judge", 4)):
                    for scope in ("all", "common"):
                        rows.append(
                            {
                                "arm": arm,
                                "scope": scope,
                                "items": "312",
                                "not_scored": "7",
                                "stratum": stratum,
                                "instrument": instrument,
                                "correct": str(correct),
                                "decided": "8" if scope == "all" else "2",
                                "undecided": "1",
                                "accuracy_over_decided": str(correct / 8),
                            }
                        )
        return rows

    def test_every_arm_and_stratum_is_a_row_and_the_failures_are_printed_once(self) -> None:
        tex = make_tables.rq5_models_table(self._rows(), "rq5_report-x")
        body = [line for line in tex.splitlines() if line.endswith("\\\\") and " & " in line]
        assert len(body) == 1 + len(make_tables.RQ5_ARMS) * len(make_tables.RQ5_STRATA)
        assert tex.count("& 7 \\\\") == len(make_tables.RQ5_ARMS)
        assert "0.375" in tex and "0.500" in tex

    def test_it_reads_each_arm_over_its_own_items_not_the_common_ones(self) -> None:
        tex = make_tables.rq5_models_table(self._rows(), "rq5_report-x")
        assert "& 8 &" in tex and "& 2 &" not in tex

    def test_a_missing_arm_is_refused_rather_than_left_blank(self) -> None:
        rows = [r for r in self._rows() if r["arm"] != "commercial/retrieval"]
        with pytest.raises(make_tables.TableError):
            make_tables.rq5_models_table(rows, "rq5_report-x")

    def test_it_names_the_run_it_came_from(self) -> None:
        assert "from run rq5_report-x" in make_tables.rq5_models_table(self._rows(), "rq5_report-x")

    def test_it_states_the_step_caps_of_the_re_runs(self) -> None:
        tex = make_tables.rq5_models_table(self._rows(), "rq5_report-x")
        assert "step cap at 60" in tex and "D132" in tex


class TestTheRq5SensitivityTable:
    """The two bounds of 2026-09-27, both instruments, and the note that says post hoc."""

    @staticmethod
    def _verdicts() -> dict[str, Any]:
        return {
            "sensitivity": [
                {
                    "instrument": instrument,
                    "reading": reading,
                    "g0": 0.4,
                    "g0_se": 0.06,
                    "g1": 0.5,
                    "g1_se": 0.06,
                    "d": -0.1,
                    "d_se": 0.08,
                }
                for instrument in ("cas", "llm_judge")
                for reading, _ in make_tables.RQ5_READINGS
            ]
        }

    def test_four_rows_signed_figures_and_the_post_hoc_note(self) -> None:
        tex = make_tables.rq5_sensitivity_table(self._verdicts(), "rq5_report-x")
        body = [line for line in tex.splitlines() if line.endswith("\\\\") and " & " in line]
        assert len(body) == 1 + 4
        assert "+0.400" in tex and "-0.100" in tex
        assert "designed after the results were read" in tex

    def test_a_run_without_the_analysis_is_refused(self) -> None:
        with pytest.raises(make_tables.TableError):
            make_tables.rq5_sensitivity_table({}, "rq5_report-x")

    def test_the_described_pair_is_read_from_its_own_entry(self) -> None:
        verdicts = {"described_pairs": {"commercial-qwen3": self._verdicts()}}
        tex = make_tables.rq5_sensitivity_table(verdicts, "rq5_report-x", pair="commercial-qwen3")
        assert "between GPT-5.2 and Qwen3-235B-A22B" in tex
        assert "between GPT-5.2 and Llama" not in tex
        assert "tab:rq5-qwen-sensitivity" in tex and "without a verdict" in tex
        assert "step cap at 60" in tex

    def test_the_primary_cell_is_not_mistaken_for_the_described_pair(self) -> None:
        # A payload carrying only the primary analysis has nothing for Qwen.
        with pytest.raises(make_tables.TableError):
            make_tables.rq5_sensitivity_table(
                self._verdicts(), "rq5_report-x", pair="commercial-qwen3"
            )

    def test_an_unknown_pair_is_refused(self) -> None:
        with pytest.raises(make_tables.TableError):
            make_tables.rq5_sensitivity_table(
                self._verdicts(), "rq5_report-x", pair="nemotron-qwen3"
            )


def test_the_shipped_appendix_listings_are_what_the_code_would_write() -> None:
    """The grammar, the prompts, the grids and the judges' instructions of the
    appendices drift silently if a source changes: each must match its regeneration."""
    if not (REPO / "docs" / "tables").is_dir():
        pytest.skip("the thesis tables are not in this checkout")
    for name, text in make_tables.code_tables().items():
        shipped = (REPO / "docs" / "tables" / name).read_text(encoding="utf-8")
        assert shipped == make_tables.strip_decision_ids(text), name


class TestTheRq2OpenTable:
    """D138: the loop against its control on three generators."""

    @staticmethod
    def _found(judge: tuple[int, int], cas: tuple[int, int]) -> dict[str, Any]:
        rate = {"correct": judge[0], "decided": judge[1], "undecided": 0}
        sym = {"correct": cas[0], "decided": cas[1], "undecided": 0}
        return {
            "judge": {"loop": rate, "control": rate},
            "cas": {"loop": sym, "control": sym},
            "not_scored": {"loop": 3, "control": 2},
            "costs": "generator_prompt_tokens 2.40x; latency_ms 2.45x",
        }

    def test_two_rows_per_generator_and_the_time_ratio_on_the_loop(self) -> None:
        payload = {model: self._found((1, 4), (3, 4)) for model, _ in make_tables.RQ2_OPEN_MODELS}
        text = make_tables.rq2_open_table(payload, "run1")
        assert "Llama-3.3-70B & loop & 0.250 & 4 & 0.750 & 4 & 3 & 2.45" in text
        assert " & control & 0.250 & 4 & 0.750 & 4 & 2 & ---" in text
        assert text.count(" & loop & ") == 3

    def test_a_refused_model_builds_no_table(self, tmp_path: Path) -> None:
        run = tmp_path / "abc"
        run.mkdir()
        (run / "run_manifest.json").write_text(json.dumps({"run_id": "abc"}))
        payload = {
            model: {"refused": "mancano i bracci"} for model, _ in make_tables.RQ2_OPEN_MODELS
        }
        (run / "rq2_open_report.json").write_text(json.dumps(payload))
        with pytest.raises(make_tables.TableError, match="refused"):
            make_tables.read_rq2_open(tmp_path)


class TestStripDecisionIds:
    """The thesis does not carry the decision record, so its tables cite no entry of it."""

    def test_a_parenthesis_of_identifiers_goes_and_one_with_text_keeps_the_text(self) -> None:
        text = "Read from the judge (D121). Per stratum (Table 3, D1; D4).\n"
        assert (
            make_tables.strip_decision_ids(text) == "Read from the judge. Per stratum (Table 3).\n"
        )

    def test_verbatim_and_comments_are_left_alone(self) -> None:
        text = "% from D45\n\\begin{verbatim}\nby rule (D37)\n\\end{verbatim}\n"
        assert make_tables.strip_decision_ids(text) == text
