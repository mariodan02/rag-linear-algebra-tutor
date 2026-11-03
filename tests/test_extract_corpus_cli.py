"""The documented entry point for extraction must actually run.

Two regressions pinned here. `make extract` invoked the script without the
mandatory ``--extractor`` and exited 3, so the command the docstring and the
README both advertise never worked. And the message printed on a missing
extractor still cited the retracted claim that extraction fidelity is an
experimental variable of §3.3 --- the docstring at the top of the same file
retracts it (D29), but the operator only ever sees the message.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def load_extract_corpus():  # type: ignore[no-untyped-def]
    path = ROOT / "scripts" / "extract_corpus.py"
    spec = importlib.util.spec_from_file_location("extract_corpus", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestTheMissingExtractorPath:
    def test_it_still_refuses_without_an_extractor(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Exit 3 is deliberate (no silent default backend, D29) and stays."""
        module = load_extract_corpus()
        code = module.main(["--data-dir", str(tmp_path / "data"), "--skip-verify"])
        assert code == 3

    def test_the_refusal_no_longer_cites_the_retracted_claim(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """The docstring retracts 'extraction fidelity is an experimental
        variable' (D29); the operator-facing message must not resurrect it."""
        module = load_extract_corpus()
        module.main(["--data-dir", str(tmp_path / "data"), "--skip-verify"])
        message = capsys.readouterr().err
        assert "experimental variable" not in message
        assert "--extractor" in message


class TestAnExtractorThatDoesNotBuild:
    """`build_component` returns ``None`` when a backend is registered but its
    optional dependency is absent --- `pdf` on a machine without `pdfplumber`.

    The script did not check, so it reached `extractor.extract` and died on an
    `AttributeError`. That reads as a bug in the extractor, and the operator's
    next move is to debug the wrong thing; the missing extra is invisible in it.
    """

    def test_it_refuses_instead_of_raising_an_attribute_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        module = load_extract_corpus()
        monkeypatch.setattr(module, "build_component", lambda *a, **k: None)
        code = module.main(
            ["--extractor", "pdf", "--data-dir", str(tmp_path / "data"), "--skip-verify"]
        )
        assert code == 4
        message = capsys.readouterr().err
        assert "pdf" in message
        assert "extra" in message


class TestTheMakeTarget:
    def test_make_extract_names_an_extractor(self) -> None:
        """The recipe invoked the script with no --extractor, so the documented
        `make extract` always exited 3."""
        makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
        recipe = next(
            line
            for line in makefile.splitlines()
            if "scripts/extract_corpus.py" in line and not line.lstrip().startswith("#")
        )
        assert "--extractor" in recipe
        # The GAL sources are ISO-8859-1 and the extractor refuses to guess, so
        # an invocation without the encoding dies on the first source file.
        assert "--encoding" in recipe
