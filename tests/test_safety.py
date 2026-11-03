"""The corpus-leak guard.

Text derived from the corpus stays out of git (D47), and an accidental commit of
it is the failure mode this project most wants structurally prevented, so the
guard is tested against the real repository layout rather than a mock.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from linalg_rag.safety import (
    CorpusLeakError,
    assert_not_versioned,
    carries_corpus_content,
    is_versioned_path,
    repository_root,
    write_text_guarded,
)
from linalg_rag.types import Chunk, ComponentProvenance, SourceDocument


@pytest.fixture
def repo() -> Path:
    root = repository_root()
    if root is None:
        pytest.skip("not running inside a repository checkout")
    return root


class TestVersionedDetection:
    def test_source_tree_is_versioned(self, repo: Path) -> None:
        assert is_versioned_path(repo / "src" / "linalg_rag" / "types.py")

    def test_results_directory_is_not_versioned(self, repo: Path) -> None:
        assert not is_versioned_path(repo / "results" / "some_run" / "records.jsonl")

    def test_corpus_directory_is_not_versioned(self, repo: Path) -> None:
        assert not is_versioned_path(repo / "data" / "raw" / "synthetic.pdf")

    def test_the_corpus_manifest_itself_is_versioned(self, repo: Path) -> None:
        # MANIFEST.md holds checksums and provenance, never text, so it is the one
        # versioned file under data/.
        assert is_versioned_path(repo / "data" / "MANIFEST.md")

    def test_paths_outside_the_repository_are_not_versioned(self, tmp_path: Path) -> None:
        assert not is_versioned_path(tmp_path / "anything.txt")

    def test_output_root_is_ignored_on_a_fresh_clone(
        self, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Regression: the guard must not depend on `results/` already existing.

        Git does not track empty directories, so a fresh clone has no `results/`.
        A `results/` pattern with a trailing slash matches directories only, and
        git cannot classify a path that is not there --- it reported the output
        root as *versioned*, and every run refused to write, but only on machines
        where the directory happened to be missing. That is exactly the checkout
        CI does, and exactly the one a developer never has.

        Runs against a scratch repository holding the real `.gitignore`, because
        reproducing the bug requires a tree where `results/` does not exist.
        """
        scratch = tmp_path / "fresh-clone"
        scratch.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=scratch, check=True)
        shutil.copy(repo / ".gitignore", scratch / ".gitignore")
        assert not (scratch / "results").exists()

        monkeypatch.setenv("LINALG_RAG_REPO_ROOT", str(scratch))
        repository_root.cache_clear()
        try:
            assert not is_versioned_path(scratch / "results")
            assert not is_versioned_path(scratch / "results" / "run" / "records.jsonl")
            # The source tree must still read as versioned, or the test would
            # pass for the wrong reason.
            assert is_versioned_path(scratch / "src" / "linalg_rag" / "types.py")
        finally:
            repository_root.cache_clear()

    def test_document_formats_are_unversioned_anywhere_in_the_tree(self, repo: Path) -> None:
        # A textbook PDF dropped outside data/ is the case the directory rules
        # miss, so the ignore rules cover the formats globally.
        assert not is_versioned_path(repo / "notebooks" / "scratch.pdf")
        assert not is_versioned_path(repo / "thesis" / "scan.djvu")
        assert not is_versioned_path(repo / "an_unfiled_textbook.epub")


class TestAssertions:
    def test_writing_corpus_content_into_the_source_tree_is_refused(self, repo: Path) -> None:
        with pytest.raises(CorpusLeakError, match="stays outside version control"):
            assert_not_versioned(repo / "src" / "leaked.txt")

    def test_gitignored_destination_is_allowed(self, repo: Path) -> None:
        assert assert_not_versioned(repo / "data" / "extracted" / "doc.txt")

    def test_guarded_write_refuses_a_versioned_target(self, repo: Path) -> None:
        with pytest.raises(CorpusLeakError):
            write_text_guarded(repo / "tests" / "leaked.txt", "text", corpus_derived=True)

        assert not (repo / "tests" / "leaked.txt").exists()

    def test_guarded_write_succeeds_outside_the_repository(self, tmp_path: Path) -> None:
        target = write_text_guarded(
            tmp_path / "nested" / "out.txt", "synthetic", corpus_derived=True
        )

        assert target.read_text(encoding="utf-8") == "synthetic"


class TestCorpusContentDetection:
    def test_a_chunk_is_corpus_derived(self) -> None:
        chunk = Chunk(
            chunk_id="c0",
            document_id="synthetic-doc",
            text="synthetic",
            ordinal=0,
            char_start=0,
            char_end=9,
            strategy="fixture",
            provenance=ComponentProvenance(
                component="test", implementation="tests", config_hash="0" * 64
            ),
        )

        assert carries_corpus_content(chunk)
        assert carries_corpus_content([chunk])
        assert carries_corpus_content({"chunks": [chunk]})

    def test_a_source_document_is_not_corpus_derived(self) -> None:
        # SourceDocument records provenance and checksums; it holds no text, which
        # is exactly why it is safe to version.
        document = SourceDocument(
            document_id="synthetic-doc",
            relative_path="raw/synthetic.pdf",
            sha256="0" * 64,
            page_count=1,
        )

        assert not carries_corpus_content(document)

    def test_plain_data_is_not_corpus_derived(self) -> None:
        assert not carries_corpus_content({"accuracy": None, "n": 0})
        assert not carries_corpus_content("a bare string is not evidence of anything")
