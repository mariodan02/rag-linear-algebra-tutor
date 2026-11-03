"""Local credentials: parsing, precedence, and the guard that matters.

The guard that matters is the last class. Everything else here is convenience;
that one is the difference between a key on this machine and a key on GitHub.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from linalg_rag.env_file import EnvFileError, load_env_file, parse_env_file


class TestParsing:
    def test_it_reads_name_and_value(self) -> None:
        assert parse_env_file("NVIDIA_API_KEY=nvapi-abc") == {"NVIDIA_API_KEY": "nvapi-abc"}

    def test_blank_lines_and_comments_are_skipped(self) -> None:
        text = "\n# un commento\n\nA=1\n  # indentato\nB=2\n"
        assert parse_env_file(text) == {"A": "1", "B": "2"}

    def test_export_is_tolerated(self) -> None:
        """A shell user writes it out of habit; refusing would be pedantry."""
        assert parse_env_file("export A=1") == {"A": "1"}

    @pytest.mark.parametrize("quoted", ['A="1"', "A='1'"])
    def test_quotes_are_stripped(self, quoted: str) -> None:
        assert parse_env_file(quoted) == {"A": "1"}

    def test_a_value_containing_an_equals_sign_survives(self) -> None:
        """Keys are opaque strings and some carry padding."""
        assert parse_env_file("A=abc=def==") == {"A": "abc=def=="}

    def test_no_interpolation(self) -> None:
        """This is not a shell. Expanding `$` would mangle a key silently."""
        assert parse_env_file("A=$HOME/x") == {"A": "$HOME/x"}

    @pytest.mark.parametrize("bad", ["NOT_AN_ASSIGNMENT", "=novalue"], ids=["no-=", "empty-name"])
    def test_a_malformed_line_is_refused_with_its_number(self, bad: str) -> None:
        with pytest.raises(EnvFileError, match="line 1"):
            parse_env_file(bad)


class TestLoading:
    def test_a_missing_file_is_not_an_error(self, tmp_path: Path) -> None:
        """Most runs need no credentials; a stub run needs none at all."""
        assert load_env_file(tmp_path / "nope.env") == ()

    def test_it_sets_the_variables_and_reports_their_names(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / ".env"
        path.write_text("SOME_TEST_KEY=abc\n", encoding="utf-8")
        monkeypatch.delenv("SOME_TEST_KEY", raising=False)
        assert load_env_file(path) == ("SOME_TEST_KEY",)
        assert os.environ["SOME_TEST_KEY"] == "abc"
        monkeypatch.delenv("SOME_TEST_KEY", raising=False)

    def test_an_existing_variable_wins(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A value already in the environment was put there deliberately.

        A file quietly overriding it would make a run depend on which of two
        invisible sources answered.
        """
        path = tmp_path / ".env"
        path.write_text("SOME_TEST_KEY=from_file\n", encoding="utf-8")
        monkeypatch.setenv("SOME_TEST_KEY", "from_shell")
        assert load_env_file(path) == ()
        assert os.environ["SOME_TEST_KEY"] == "from_shell"

    def test_override_is_available_but_off_by_default(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / ".env"
        path.write_text("SOME_TEST_KEY=from_file\n", encoding="utf-8")
        monkeypatch.setenv("SOME_TEST_KEY", "from_shell")
        assert load_env_file(path, override=True) == ("SOME_TEST_KEY",)
        assert os.environ["SOME_TEST_KEY"] == "from_file"


class TestTheGuardThatMatters:
    """A credentials file git would track is refused before it is read."""

    def test_a_versioned_path_is_refused(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """`src/` is versioned by any measure, git present or not."""
        repo = Path(__file__).resolve().parent.parent
        planted = repo / "src" / "linalg_rag" / "_not_a_place_for_keys.env"
        planted.write_text("SOME_TEST_KEY=nvapi-leaked\n", encoding="utf-8")
        try:
            monkeypatch.delenv("SOME_TEST_KEY", raising=False)
            with pytest.raises(EnvFileError, match="git does not ignore it"):
                load_env_file(planted)
            # And the refusal happened before the read: nothing was set.
            assert "SOME_TEST_KEY" not in os.environ
        finally:
            planted.unlink()

    def test_the_repositorys_own_env_file_is_ignored_by_git(self) -> None:
        """The two lines in `.gitignore` are load-bearing, so they are asserted.

        Deleting them would not break a test that only exercised a temp dir,
        and the next key written to `.env` would be committed.
        """
        from linalg_rag.env_file import DEFAULT_ENV_FILE
        from linalg_rag.safety import is_versioned_path

        repo = Path(__file__).resolve().parent.parent
        assert is_versioned_path(repo / DEFAULT_ENV_FILE) is False

    def test_the_example_file_carries_no_value(self) -> None:
        """`.env.example` is versioned; a key pasted into it would be published."""
        repo = Path(__file__).resolve().parent.parent
        for line in (repo / ".env.example").read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            name, _, value = stripped.partition("=")
            assert value == "", f"{name} carries a value in a versioned file"


class TestTheTrapsInHandWrittenFiles:
    """Two shapes a person's `.env` really takes, one of which was broken."""

    def test_a_byte_order_mark_does_not_rename_the_first_variable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Some editors write one. The name became `\\ufeffNVIDIA_API_KEY`.

        It matched nothing, while the key sat in plain sight on line 1 and the
        backend reported the variable as unset --- a failure with the answer
        visible in the file and unreadable from the error.
        """
        path = tmp_path / ".env"
        path.write_bytes("﻿SOME_TEST_KEY=nvapi-x\n".encode())
        monkeypatch.delenv("SOME_TEST_KEY", raising=False)
        assert load_env_file(path) == ("SOME_TEST_KEY",)
        assert os.environ["SOME_TEST_KEY"] == "nvapi-x"
        monkeypatch.delenv("SOME_TEST_KEY", raising=False)

    def test_a_hash_after_the_value_stays_in_the_value(self) -> None:
        """Only a line that starts with `#` is a comment.

        Stripping a trailing one would corrupt any key containing a hash, and
        the trade is one-sided: a key with a hash is ordinary, a comment on a
        value line is a habit. Pinned so nobody 'fixes' it into a corruption.
        """
        assert parse_env_file("A=abc#def") == {"A": "abc#def"}
        assert parse_env_file("# tutta la riga\nA=1") == {"A": "1"}

    def test_an_empty_value_is_read_and_fails_where_it_is_used(self) -> None:
        """`.env.example` ships names with empty values; copying it must not
        silently produce a client that thinks it has a key."""
        from linalg_rag.models.chat_backend import BackendError, ChatCompletionsBackend

        assert parse_env_file("SOME_TEST_KEY=") == {"SOME_TEST_KEY": ""}
        os.environ["SOME_TEST_KEY"] = ""
        try:
            backend = ChatCompletionsBackend(
                base_url="http://x/v1", model_id="m", api_key_env="SOME_TEST_KEY"
            )
            with pytest.raises(BackendError, match="unset"):
                backend._headers()
        finally:
            os.environ.pop("SOME_TEST_KEY", None)
