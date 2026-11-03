"""Run manifests, and the rule that results without one are unusable.

The repository convention is that unmanifested results do not enter the thesis.
These tests assert that the convention is enforced by the code rather than by
memory.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from linalg_rag.config import ExperimentConfig
from linalg_rag.manifest import (
    MANIFEST_FILENAME,
    DirtyWorktreeError,
    GitState,
    MissingManifestError,
    ResultsReader,
    ResultsWriter,
    build_run_manifest,
    discover_runs,
    load_run_manifest,
)
from linalg_rag.seeding import set_global_seeds

CLEAN_TREE = GitState(commit="0" * 40, branch="synthetic", dirty=False)
DIRTY_TREE = GitState(commit="0" * 40, branch="synthetic", dirty=True, dirty_paths=("a.py",))


@pytest.fixture
def config(tmp_path: Path) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_id="synthetic_run",
        research_question="rq1",
        seed=0,
        paths={"output_root": str(tmp_path / "out")},  # type: ignore[arg-type]
        evaluation={"eval_sets": ["synthetic_eval_set"]},  # type: ignore[arg-type]
    )


class TestDirtyWorktree:
    def test_dirty_tree_is_refused_by_default(self, config: ExperimentConfig) -> None:
        with pytest.raises(DirtyWorktreeError, match="dirty working tree"):
            build_run_manifest(config, set_global_seeds(0), git_state=DIRTY_TREE)

    def test_dirty_tree_can_be_opted_into_and_is_recorded(self, config: ExperimentConfig) -> None:
        opted_in = config.model_copy(update={"allow_dirty_worktree": True})

        manifest = build_run_manifest(opted_in, set_global_seeds(0), git_state=DIRTY_TREE)

        assert manifest.git.dirty is True
        assert manifest.git.dirty_paths == ("a.py",)


class TestManifestContents:
    def test_manifest_embeds_the_resolved_config(self, config: ExperimentConfig) -> None:
        manifest = build_run_manifest(config, set_global_seeds(3), git_state=CLEAN_TREE)

        assert manifest.config_hash == config.config_hash()
        assert manifest.config_snapshot["experiment_id"] == "synthetic_run"
        assert manifest.seeds.seed == 3
        assert manifest.environment.python_version
        assert "source_path" not in manifest.config_snapshot


class TestWriteReadEnforcement:
    def test_manifest_is_written_before_any_result_file(
        self, config: ExperimentConfig, tmp_path: Path
    ) -> None:
        manifest = build_run_manifest(config, set_global_seeds(0), git_state=CLEAN_TREE)
        run_dir = tmp_path / "run"

        with ResultsWriter(run_dir, manifest) as writer:
            assert (run_dir / MANIFEST_FILENAME).is_file()
            writer.write_jsonl("records.jsonl", [{"synthetic": True}])

        payload = json.loads((run_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
        assert payload["experiment_id"] == "synthetic_run"

    def test_writer_refuses_paths_outside_the_context(
        self, config: ExperimentConfig, tmp_path: Path
    ) -> None:
        manifest = build_run_manifest(config, set_global_seeds(0), git_state=CLEAN_TREE)
        writer = ResultsWriter(tmp_path / "run", manifest)

        with pytest.raises(MissingManifestError, match="context manager"):
            writer.path("records.jsonl")

    def test_writer_will_not_overwrite_the_manifest(
        self, config: ExperimentConfig, tmp_path: Path
    ) -> None:
        manifest = build_run_manifest(config, set_global_seeds(0), git_state=CLEAN_TREE)

        with ResultsWriter(tmp_path / "run", manifest) as writer, pytest.raises(ValueError):
            writer.path(MANIFEST_FILENAME)

    def test_reading_a_run_without_a_manifest_fails(self, tmp_path: Path) -> None:
        orphan = tmp_path / "orphan"
        orphan.mkdir()
        (orphan / "records.jsonl").write_text('{"synthetic": true}\n', encoding="utf-8")

        with pytest.raises(MissingManifestError):
            load_run_manifest(orphan)
        with pytest.raises(MissingManifestError):
            ResultsReader(orphan)

    def test_round_trip(self, config: ExperimentConfig, tmp_path: Path) -> None:
        manifest = build_run_manifest(config, set_global_seeds(0), git_state=CLEAN_TREE)
        run_dir = tmp_path / "run"

        with ResultsWriter(run_dir, manifest) as writer:
            writer.write_jsonl("records.jsonl", [{"a": 1}, {"a": 2}])

        reader = ResultsReader(run_dir)

        assert reader.manifest.run_id == manifest.run_id
        assert list(reader.read_jsonl("records.jsonl")) == [{"a": 1}, {"a": 2}]

    def test_discovery_refuses_an_unmanifested_run_directory(
        self, config: ExperimentConfig, tmp_path: Path
    ) -> None:
        manifest = build_run_manifest(config, set_global_seeds(0), git_state=CLEAN_TREE)
        with ResultsWriter(tmp_path / "good", manifest) as writer:
            writer.write_json("summary.json", {"synthetic": True})

        orphan = tmp_path / "bad"
        orphan.mkdir()
        (orphan / "records.jsonl").write_text("{}\n", encoding="utf-8")

        with pytest.raises(MissingManifestError):
            discover_runs(tmp_path)

        assert len(discover_runs(tmp_path, strict=False)) == 1


class TestTheDirtyPathsAreTheRealPaths:
    """One character, and it reached the manifest.

    `git status --porcelain` prefixes an UNSTAGED change with a space (" M path").
    `_git` stripped its whole output, which ate that space on the first record
    only, so `record[3:]` cut a character off that one path and left the rest
    correct --- `ocs/DA-DECIDERE.md` beside a perfectly good `docs/DECISIONS.md`.

    It is worth a test because of where the value goes. `dirty_paths` is printed
    in the refusal a person reads AND stored in the manifest of every run
    recorded as non-reproducible, so the record of what a run was executing
    against named a file that does not exist. Nothing failed; the value stayed
    plausible.
    """

    def _repo(self, tmp_path: Path) -> Path:
        import subprocess

        repo = tmp_path / "repo"
        repo.mkdir()

        def run(*args: str) -> None:
            subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)

        run("init", "-q")
        run("config", "user.email", "t@t")
        run("config", "user.name", "t")
        (repo / "docs").mkdir()
        (repo / "docs" / "alpha.md").write_text("one\n", encoding="utf-8")
        (repo / "docs" / "beta.md").write_text("one\n", encoding="utf-8")
        run("add", "-A")
        run("commit", "-q", "-m", "init")
        return repo

    def test_an_unstaged_first_file_keeps_its_first_character(self, tmp_path: Path) -> None:
        from linalg_rag.manifest import capture_git_state

        repo = self._repo(tmp_path)
        (repo / "docs" / "alpha.md").write_text("two\n", encoding="utf-8")
        (repo / "docs" / "beta.md").write_text("two\n", encoding="utf-8")

        state = capture_git_state(repo)
        assert state.dirty is True
        assert set(state.dirty_paths) == {"docs/alpha.md", "docs/beta.md"}
        for path in state.dirty_paths:
            assert (repo / path).is_file(), f"{path} names no file"

    def test_a_path_with_a_space_survives_the_nul_records(self, tmp_path: Path) -> None:
        """The other reason to read NUL records: git quotes such a path in the
        line-based format, and the quotes would travel into the manifest."""
        from linalg_rag.manifest import capture_git_state

        repo = self._repo(tmp_path)
        (repo / "docs" / "due parole.md").write_text("x\n", encoding="utf-8")
        state = capture_git_state(repo)
        assert "docs/due parole.md" in state.dirty_paths
