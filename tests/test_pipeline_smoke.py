"""End-to-end runnability on synthetic fixtures.

The point is that the frame holds together --- extract, chunk, write results
under a manifest --- not that any of it produces a meaningful number. The
passthrough extractor infers no structure, so nothing measurable comes out of
this path and nothing should.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from linalg_rag.agent.tools import ToolBudget, ToolRegistry, ToolTrace
from linalg_rag.chunking import FixedSizeChunker
from linalg_rag.config import ComponentConfig, ExperimentConfig
from linalg_rag.experiments.run import RunContext, register_experiment, run_experiment
from linalg_rag.ingestion import PassthroughExtractor
from linalg_rag.manifest import ResultsReader
from linalg_rag.models.registry import UnknownComponentError, build_component
from linalg_rag.protocols import Chunker, Extractor
from linalg_rag.types import SourceDocument


class TestRegistry:
    def test_baselines_are_registered(self) -> None:
        assert isinstance(
            build_component(
                "chunker", ComponentConfig(kind="fixed_size", params={"chunk_size": 10})
            ),
            FixedSizeChunker,
        )
        assert isinstance(
            build_component("extractor", ComponentConfig(kind="passthrough")), PassthroughExtractor
        )

    def test_unregistered_kind_fails_loudly(self) -> None:
        with pytest.raises(UnknownComponentError, match="unknown llm_backend kind"):
            build_component("llm_backend", ComponentConfig(kind="TODO_UNREGISTERED"))

    def test_unused_stage_builds_to_nothing(self) -> None:
        assert build_component("verifier", None) is None


class TestProtocolConformance:
    def test_baselines_satisfy_their_protocols(self) -> None:
        assert isinstance(PassthroughExtractor(), Extractor)
        assert isinstance(FixedSizeChunker(chunk_size=10), Chunker)


class TestExtractThenChunk:
    def test_synthetic_document_flows_through(
        self, tmp_path: Path, document: SourceDocument, synthetic_text: str
    ) -> None:
        source = tmp_path / "synthetic.txt"
        source.write_text(synthetic_text, encoding="utf-8")

        extracted = PassthroughExtractor().extract(document, source)
        chunked = FixedSizeChunker(chunk_size=60, overlap=10).chunk(
            document, extracted.text, extracted.units
        )

        assert extracted.report.units_extracted == len(extracted.units)
        assert extracted.report.unknown_role_fraction == 1.0
        assert len(chunked.chunks) > 1
        assert all(c.provenance.parameters["chunk_size"] == 60 for c in chunked.chunks)

    def test_pdfs_are_refused_and_the_refusal_names_the_extractor_that_reads_them(
        self, tmp_path: Path, document: SourceDocument
    ) -> None:
        """A text extractor half-handling a PDF is the failure to avoid; the
        refusal used to point at an unmade decision and now points at
        `PdfExtractor`, which exists (D29). What must not change is that
        `PassthroughExtractor` never tries."""
        pdf = tmp_path / "synthetic.pdf"
        pdf.write_bytes(b"%PDF-1.4 synthetic")

        with pytest.raises(NotImplementedError, match="PdfExtractor"):
            PassthroughExtractor().extract(document, pdf)


class TestRunner:
    def test_runner_refuses_an_unregistered_research_question(self, tmp_path: Path) -> None:
        config = ExperimentConfig(
            experiment_id="synthetic_run",
            research_question="rq4",
            seed=0,
            allow_dirty_worktree=True,
            paths={"output_root": str(tmp_path / "out")},  # type: ignore[arg-type]
            evaluation={"eval_sets": ["synthetic"]},  # type: ignore[arg-type]
        )

        with pytest.raises(NotImplementedError, match="no experiment procedure"):
            run_experiment(config)

        # Nothing was created: a run that cannot execute leaves no manifest
        # describing results that will never exist.
        assert not (tmp_path / "out").exists()

    def test_registered_procedure_runs_under_a_manifest(self, tmp_path: Path) -> None:
        seen: list[RunContext] = []

        @register_experiment("rq2")
        def _procedure(context: RunContext) -> None:
            seen.append(context)
            context.writer.write_json("summary.json", {"synthetic": True})

        config = ExperimentConfig(
            experiment_id="synthetic_run",
            research_question="rq2",
            seed=11,
            allow_dirty_worktree=True,
            paths={"output_root": str(tmp_path / "out")},  # type: ignore[arg-type]
            evaluation={"eval_sets": ["synthetic"]},  # type: ignore[arg-type]
            chunker=ComponentConfig(kind="fixed_size", params={"chunk_size": 100}),
        )

        context = run_experiment(config)

        assert len(seen) == 1
        assert isinstance(context.components["chunker"], FixedSizeChunker)
        reader = ResultsReader(context.run_dir)
        assert reader.manifest.seeds.seed == 11
        assert reader.read_json("summary.json") == {"synthetic": True}


class _EchoTool:
    """Minimal AgentInvocable used to exercise dispatch, budgets and the trace."""

    def __init__(self) -> None:
        self.calls = 0

    def tool_spec(self):  # type: ignore[no-untyped-def]
        from linalg_rag.protocols import ToolSpec

        return ToolSpec(
            name="echo",
            description="synthetic test tool",
            input_schema={"type": "object", "properties": {}},
        )

    def invoke(self, arguments):  # type: ignore[no-untyped-def]
        from linalg_rag.protocols import ToolResult
        from linalg_rag.types import ComponentProvenance

        self.calls += 1
        return ToolResult(
            tool_name="echo",
            succeeded=True,
            content=str(dict(arguments)),
            provenance=ComponentProvenance(
                component="tool", implementation="tests._EchoTool", config_hash="0" * 64
            ),
        )


class TestAgentToolSurface:
    def test_a_tool_can_be_called_repeatedly(self) -> None:
        registry = ToolRegistry()
        tool = _EchoTool()
        registry.register(tool)
        trace = ToolTrace()

        for _ in range(3):
            registry.dispatch("echo", {"q": "synthetic"}, trace)

        assert tool.calls == 3
        assert trace.count("echo") == 3
        assert [c.sequence for c in trace.calls()] == [0, 1, 2]

    def test_unknown_tool_returns_a_failure_instead_of_raising(self) -> None:
        trace = ToolTrace()

        result = ToolRegistry().dispatch("absent", {}, trace)

        assert result.succeeded is False
        assert "unknown tool" in result.content
        assert len(trace) == 1  # the failed attempt is still part of the trace

    def test_budget_exhaustion_is_reported_to_the_agent(self) -> None:
        registry = ToolRegistry(budget=ToolBudget(max_calls_per_tool={"echo": 1}))
        registry.register(_EchoTool())
        trace = ToolTrace()

        first = registry.dispatch("echo", {}, trace)
        second = registry.dispatch("echo", {}, trace)

        assert first.succeeded is True
        assert second.succeeded is False
        assert "budget exhausted" in second.content

    def test_specs_are_ordered_deterministically(self) -> None:
        registry = ToolRegistry()
        registry.register(_EchoTool())

        assert [spec.name for spec in registry.specs()] == ["echo"]


class TestTheProcedureRegistryIsReachableFromTheCommandLine:
    """The path a person actually takes, which no test had ever taken.

    Every other test here registers a procedure of its own, and pytest imports
    `test_benchmarks.py` anyway, so `_PROCEDURES` is always populated in-process
    --- and the one caller that populates nothing, `python -m
    linalg_rag.experiments.run`, was the one that could not work. It failed with
    a message advising the reader to register a procedure that was already
    registered, in a module nothing imported.

    A subprocess, therefore: an in-process assertion would pass on the strength
    of another test module's imports and prove nothing.
    """

    def _run(self, body: str) -> subprocess.CompletedProcess[str]:
        repo = Path(__file__).resolve().parent.parent
        return subprocess.run(
            [sys.executable, "-c", body],
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONPATH": str(repo / "src")},
            cwd=repo,
        )

    def test_rq3_resolves_in_an_interpreter_that_imported_only_the_runner(self) -> None:
        completed = self._run(
            "from linalg_rag.experiments.run import _PROCEDURES, _import_procedures\n"
            "assert not _PROCEDURES, 'importing the runner should register nothing yet'\n"
            "_import_procedures()\n"
            "assert 'rq3' in _PROCEDURES, sorted(_PROCEDURES)\n"
            "print('ok')\n"
        )
        assert completed.returncode == 0, completed.stderr
        assert "ok" in completed.stdout

    def test_the_module_entry_point_finds_the_procedure(self) -> None:
        """`python -m linalg_rag.experiments.run` runs this file as `__main__`,
        so a procedure module importing `linalg_rag.experiments.run` imports it
        a *second* time --- and registers into the other copy's dictionary. The
        runner then reported "no experiment procedure registered for 'rq3'"
        about a procedure that was registered, in itself.

        `--dry-run` is enough to pin it: what is being tested is that the entry
        point reaches a resolvable procedure, not that a run completes.
        """
        repo = Path(__file__).resolve().parent.parent
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "linalg_rag.experiments.run",
                "experiments/rq3_verification_smoke/config.yaml",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONPATH": str(repo / "src")},
            cwd=repo,
        )
        assert completed.returncode == 0, completed.stdout + completed.stderr
        assert "research_question: rq3" in completed.stdout

    def test_the_runner_imports_them_before_it_looks_one_up(self) -> None:
        """Reaching `run_experiment` must be enough. The config below names no
        evaluation set, so a reachable procedure fails with D62's refusal --- and
        a registry still empty would fail with NotImplementedError instead. The
        two messages are what tell the cases apart.
        """
        completed = self._run(
            "import tempfile\n"
            "from pathlib import Path\n"
            "from linalg_rag.config import load_experiment_config\n"
            "from linalg_rag.experiments.run import run_experiment\n"
            "config = load_experiment_config('experiments/rq3_verification_smoke/config.yaml')\n"
            "out = Path(tempfile.mkdtemp())\n"
            "config = config.model_copy(update={\n"
            "    'extras': {},\n"
            # The guard fires between the lookup and the procedure, so without
            # these two the test would report the tree's state rather than the
            # registry's.
            "    'allow_dirty_worktree': True,\n"
            "    'paths': config.paths.model_copy(update={'output_root': out}),\n"
            "})\n"
            "try:\n"
            "    run_experiment(config)\n"
            "except NotImplementedError as exc:\n"
            "    raise SystemExit(f'registry was empty: {exc}')\n"
            "except ValueError as exc:\n"
            "    assert 'names no evaluation set' in str(exc), exc\n"
            "    print('reached the procedure')\n"
        )
        assert completed.returncode == 0, completed.stdout + completed.stderr
        assert "reached the procedure" in completed.stdout
