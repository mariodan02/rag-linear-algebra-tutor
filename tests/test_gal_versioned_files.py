"""No versioned file under `eval_sets/gal/` may carry corpus text.

Rule 3 of this project: the GAL books are the author's and are not
redistributable. `.gitignore` covers `eval_sets/gal/problems/` and `solutions/`,
but four *metadata* files beside them are versioned, and metadata written while
reading a book is where a statement slips in --- pasting the question into a
`# REVIEW` note is the tempting thing to do while explaining a call.

**This supersedes two narrower guards, both of which had a hole.**

* `test_shipped_strata.py` checked `strata.yaml` alone. `relevance.yaml` and
  `eval_set.yaml` arrived afterwards and joined the repository uncovered --- the
  guard's own reasoning applied to them verbatim and nobody re-read it.
* `test_gal_evalset.py` checked `items.yaml` by iterating each item's top-level
  fields and testing `isinstance(value, str)`, which **skips lists and nested
  mappings**. It asserted no string is 60 characters or longer while the file's
  longest string is 118, inside a `syllabus_refs` list. It passed by not looking.

So the files are **discovered from git** rather than listed, and every string is
walked recursively. A fifth versioned file is covered the day it is added.
"""

from __future__ import annotations

import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent

#: Markup only the GAL sources produce.
#:
#: `\begin{description}` and `\item[` are deliberately absent, and the reason is
#: the same for both: the header of `items.yaml` names them when explaining that
#: the builder reads the `\item[a)]` list inside a `description`. Naming a
#: construct is not quoting a book. What is left is markup that carries content
#: --- a delimiter, a fraction, a matrix, a maths span --- which is what a pasted
#: statement is made of.
CORPUS_MARKUP = (
    r"\begin{problem}",
    r"\begin{proof}",
    r"\begin{equation",
    r"\begin{eqnarray",
    r"\begin{array}",
    r"\left(",
    r"\right)",
    r"\frac{",
    r"\mathbb{",
    r"\pmatrix",
    "TCIMACRO",
    "$",
)

#: Values here are identifiers, result names and topics. The longest today is
#: 118 characters, a `syllabus_refs` id; the cap leaves room without leaving
#: room for a sentence of mathematics.
MAX_VALUE_CHARACTERS = 160

#: `eval_set.yaml` is exempt from the length cap and from nothing else: it is
#: prose *about* the set, written here rather than read from a book, and its
#: longest field explains what is and is not versioned. Named explicitly so a
#: file cannot join the exemption by being added.
PROSE_METADATA = frozenset({"eval_sets/gal/eval_set.yaml"})


def versioned_gal_files() -> list[str]:
    listed = subprocess.run(
        ["git", "ls-files", "eval_sets/gal/"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    return sorted(path for path in listed if path.endswith(".yaml"))


def strings(node: Any) -> Iterator[str]:
    """Every string anywhere in the parsed document, keys included.

    Recursive on purpose: the guard this replaces looked only at an item's
    top-level scalar fields, so the longest string in the file it guarded was
    never examined.
    """
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for key, value in node.items():
            yield from strings(key)
            yield from strings(value)
    elif isinstance(node, list):
        for value in node:
            yield from strings(value)


FILES = versioned_gal_files()


class TestNoVersionedGalFileCarriesCorpusText:
    def test_the_discovery_found_the_files(self) -> None:
        """A guard whose subject list came back empty passes and protects
        nothing --- so the emptiness is the first thing asserted."""
        assert FILES, "no versioned YAML under eval_sets/gal/; the discovery is broken"
        assert "eval_sets/gal/items.yaml" in FILES

    @pytest.mark.parametrize("relative", FILES)
    def test_the_raw_text_holds_no_corpus_markup(self, relative: str) -> None:
        """The *raw* text, so comments are covered too: a `# REVIEW` note is
        exactly where a pasted statement would sit."""
        text = (ROOT / relative).read_text(encoding="utf-8")
        found = sorted({token for token in CORPUS_MARKUP if token in text})
        assert not found, (
            f"{relative} contains corpus markup {found}. Item text is derived "
            "and stays out of git (D47), and this file is versioned: say what "
            "the item asks in your own words instead of quoting it."
        )

    @pytest.mark.parametrize("relative", [f for f in FILES if f not in PROSE_METADATA])
    def test_no_value_is_long_enough_to_be_a_statement(self, relative: str) -> None:
        """The exempt files are excluded from the list rather than skipped: a
        skip reads as "could not run here", and this is "does not apply". They
        are still covered by the markup check above, which is the one that
        actually detects a quotation."""
        payload = yaml.safe_load((ROOT / relative).read_text(encoding="utf-8"))
        too_long = sorted({s for s in strings(payload) if len(s) > MAX_VALUE_CHARACTERS})
        assert not too_long, (
            f"{relative} holds a string of {max(len(s) for s in too_long)} characters. "
            "Values here are ids, result names and topics; a sentence is corpus text."
        )

    def test_the_exemption_names_files_that_exist(self) -> None:
        """An exemption for a path that is gone stops exempting and starts
        hiding: the next file at that path inherits it silently."""
        assert set(FILES) >= PROSE_METADATA, sorted(PROSE_METADATA - set(FILES))


class TestTheCheckWouldHaveCatchThem:
    """Falsify the guard against planted positives and against the real holes.

    Without this the guard could be mistyped into permanent success, which is
    the failure it exists to prevent one level up.
    """

    def test_it_catches_a_pasted_statement(self, tmp_path: Path) -> None:
        planted = "Data la matrice $A = \\left( \\begin{array}{cc} 1 & 2 \\end{array} \\right)$"
        found = sorted({token for token in CORPUS_MARKUP if token in planted})
        assert found, "a pasted statement went unnoticed by CORPUS_MARKUP"

    def test_it_catches_a_statement_hidden_in_a_comment(self) -> None:
        planted = "  # REVIEW gal-p001-a: chiede $\\det A$, quindi fully"
        assert any(token in planted for token in CORPUS_MARKUP)

    def test_the_recursive_walk_reaches_what_the_old_guard_skipped(self) -> None:
        """The hole in the guard this replaces: a list inside an item.

        The old check tested `isinstance(value, str)` on each item's fields, so
        a statement inside `syllabus_refs` --- or inside any nested mapping ---
        was never examined.
        """
        document = {"items": [{"item_id": "i1", "syllabus_refs": ["x" * 500]}]}
        old_style = [
            value for item in document["items"] for value in item.values() if isinstance(value, str)
        ]
        assert all(len(v) < 60 for v in old_style), "the old check passed on this"
        assert any(len(s) > MAX_VALUE_CHARACTERS for s in strings(document))

    def test_a_clean_file_is_not_flagged(self) -> None:
        """The other half: a guard that flagged everything would be useless too."""
        document = {"strata": {"gal-p001-a": "fully_verifiable"}, "provenance": "model_proposed"}
        assert not any(len(s) > MAX_VALUE_CHARACTERS for s in strings(document))
        assert not any(token in yaml.safe_dump(document) for token in CORPUS_MARKUP)
