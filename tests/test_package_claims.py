"""A package that says it is empty must be empty.

Three of the four stale statements found in the 2026-08-20 audit were the same
sentence in a package docstring --- "empty by design" --- left behind by the
commit that filled the package. `verification/__init__` carried it past
seventeen modules and a complete CAS verifier; `generation/__init__` carried it
for a day.

Nothing read them. `verify_prose.py` checks marked *figures* in Markdown and
LaTeX, and a claim of absence is not a figure: there is no number in "empty by
design" to compare against anything. It is also the cheapest kind of claim to
leave behind, because a package docstring is read when the package is created
and almost never again.

This closes the door those three came through, and only that door. A docstring
that describes what a package *does* is not checkable here and is not checked;
what is checkable is a package asserting its own emptiness while holding
modules.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PACKAGE_ROOT = ROOT / "src" / "linalg_rag"

#: Phrases that assert a package holds no implementation. Lower-cased before
#: matching.
#:
#: Two, and the list stays short because the third one taught the lesson. "is
#: not part of the scaffold" was in it for a minute: it appeared verbatim in
#: `verification/__init__`'s stale sentence, and it fired immediately on
#: `agent/__init__`, whose "the control loop itself is not part of the scaffold"
#: is exact and true --- the subject there is the loop, not the package. A phrase
#: match cannot see a subject, so the list may only hold wordings that have no
#: second reading. A longer one becomes noise, and noise gets silenced.
ABSENCE_CLAIMS: tuple[str, ...] = (
    "empty by design",
    "deliberately empty",
)


def package_inits() -> list[Path]:
    return sorted(PACKAGE_ROOT.rglob("__init__.py"))


def docstring_of(path: Path) -> str:
    """The module docstring, or an empty string. Parsed, not grepped.

    A phrase inside a string literal further down the file is not a claim the
    package makes about itself, and matching one would make the check fire on
    code that says nothing.
    """
    return ast.get_docstring(ast.parse(path.read_text(encoding="utf-8"))) or ""


def siblings_of(path: Path) -> list[str]:
    """The other modules in the same package. Subpackages count as content."""
    directory = path.parent
    modules = [p.name for p in directory.glob("*.py") if p.name != "__init__.py"]
    subpackages = [p.name for p in directory.iterdir() if (p / "__init__.py").is_file()]
    return sorted(modules + subpackages)


def claims_in(text: str) -> list[str]:
    lowered = text.lower()
    return [claim for claim in ABSENCE_CLAIMS if claim in lowered]


class TestAPackageThatSaysItIsEmpty:
    def test_it_is_empty(self) -> None:
        """The check itself."""
        broken: list[str] = []
        for path in package_inits():
            claimed = claims_in(docstring_of(path))
            contents = siblings_of(path)
            if claimed and contents:
                relative = path.relative_to(ROOT)
                broken.append(f"{relative} says {claimed[0]!r} but holds {contents}")
        assert not broken, (
            "these packages assert their own emptiness and are not empty:\n  "
            + "\n  ".join(broken)
            + "\nA docstring nobody reads is where a false claim survives longest."
        )

    def test_it_reads_the_packages_that_exist(self) -> None:
        """A check that scanned nothing would pass forever."""
        inits = package_inits()
        assert len(inits) >= 6, f"only {len(inits)} packages found; the layout moved"

    def test_no_package_claims_emptiness_any_more(self) -> None:
        """`retrieval/` was the last one, and it was filled on 2026-08-29.

        This replaces a test that pinned `retrieval` as a *live empty case*, so
        that the guard above was known to be watching something real. That
        guarantee is gone with the case, and pretending otherwise would be worse
        than losing it: a test asserting a package is empty when none is would
        pin a fiction.

        What keeps the check honest instead is `TestTheCheckWouldHaveCaughtThem`
        below, which falsifies it against planted positives and against the three
        packages that carried the sentence and were filled. `retrieval` is the
        third of those, and the only one filled *while the check was already
        watching* --- which is why it failed, loudly, in the commit that filled
        it.
        """
        claiming = [
            str(path.relative_to(ROOT)) for path in package_inits() if claims_in(docstring_of(path))
        ]
        assert not claiming, (
            "a package claims emptiness again: " + ", ".join(claiming) + ". If that is "
            "true, restore a live-case test here; if it is stale, fix the docstring."
        )


class TestTheCheckWouldHaveCaughtThem:
    """Falsified against the three defects it was written for.

    A guard nobody has watched fail is a guard nobody knows the behaviour of.

    Two of the three were found by an audit *after* the fact: `verification` had
    carried "empty by design" past seventeen modules and a complete CAS verifier.
    The third, `retrieval`, was different --- it was filled while this check was
    already in place, and the check fired.
    """

    @pytest.mark.parametrize("package", ["verification", "generation", "retrieval"])
    def test_the_packages_that_carried_it_are_clean_and_not_empty(self, package: str) -> None:
        """Both conditions, because either alone would pass for a wrong reason."""
        real = PACKAGE_ROOT / package / "__init__.py"
        assert not claims_in(docstring_of(real)), f"{package} still claims emptiness"
        assert siblings_of(real), f"{package} is empty, so this is not the case it was"

    def test_the_sentence_they_carried_is_caught(self, tmp_path: Path) -> None:
        planted = tmp_path / "__init__.py"
        planted.write_text('"""Empty by design."""\n', encoding="utf-8")
        (tmp_path / "something.py").write_text("", encoding="utf-8")
        assert claims_in(docstring_of(planted)) and siblings_of(planted)

    def test_a_phrase_in_ordinary_code_is_not_a_claim(self, tmp_path: Path) -> None:
        """Parsed rather than grepped: only the docstring speaks for the package."""
        planted = tmp_path / "__init__.py"
        planted.write_text(
            '"""A real package."""\n\nMESSAGE = "this list is empty by design"\n',
            encoding="utf-8",
        )
        (tmp_path / "something.py").write_text("", encoding="utf-8")
        assert not claims_in(docstring_of(planted))

    def test_a_subpackage_counts_as_content(self, tmp_path: Path) -> None:
        """`ingestion/` holds modules; a package could hold only subpackages."""
        planted = tmp_path / "__init__.py"
        planted.write_text('"""Empty by design."""\n', encoding="utf-8")
        nested = tmp_path / "inner"
        nested.mkdir()
        (nested / "__init__.py").write_text("", encoding="utf-8")
        assert siblings_of(planted) == ["inner"]
