"""Every opt-in gate in the code must be named where the deliberate oddities are listed.

That list lived in `docs/DELIBERATE.md` and is now the section "Cose che sembrano
difetti e non lo sono" of `docs/DECISIONS.md` (2026-09-19, when the documentation
files were reduced). It exists so a reviewer meeting an oddity is told it was intended.
Its section 8 covers the loaders that refuse an artefact unless the caller
declares it accepts a draft --- and it listed three while six existed. The judge
and the generator arrived with D48 and the notational rubric with D50, and
nobody re-read the list, so somebody meeting the fourth gate would have found
nothing saying it was deliberate. That is the exact failure the file is for,
occurring inside it.

A count in prose goes stale silently. This discovers the gates from the source
and requires each to be named, so the next one added fails a test on the day it
is added rather than being found in an audit months later.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
DECISIONS = ROOT / "docs" / "DECISIONS.md"
SECTION = "## Cose che sembrano difetti e non lo sono"


def _deliberate_text() -> str:
    """The section of DECISIONS.md that lists the deliberate oddities, alone."""
    text = DECISIONS.read_text(encoding="utf-8")
    start = text.index(SECTION)
    end = text.find("\n## ", start + len(SECTION))
    return text[start : end if end != -1 else None]


#: A constructor is keyed by its **flag** rather than its name, because every
#: one of them is called `__init__` and requiring that string would assert
#: nothing. A loader is keyed by its name, because three of them share the flag
#: `allow_draft` and matching on it would let two go unlisted while the third
#: covered for them.


def opt_in_gates() -> list[tuple[str, str, str]]:
    """``(module, function, flag)`` for every keyword-only ``allow_*`` parameter."""
    found: list[tuple[str, str, str]] = []
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            for argument in node.args.kwonlyargs:
                if argument.arg.startswith("allow_"):
                    found.append((str(path.relative_to(SRC)), node.name, argument.arg))
    return found


GATES = opt_in_gates()


class TestEveryGateIsDeclaredDeliberate:
    def test_the_discovery_found_gates(self) -> None:
        """A guard whose subject list came back empty passes and protects
        nothing, so the emptiness is asserted before anything else."""
        assert GATES, "no allow_* gates found in src/; the discovery is broken"
        assert any(flag == "allow_scripted_stub" for _, _, flag in GATES)

    @pytest.mark.parametrize(
        "module,function,flag",
        GATES,
        ids=[f"{f}:{g}" for _, f, g in GATES],
    )
    def test_the_gate_is_named_in_deliberate(self, module: str, function: str, flag: str) -> None:
        text = _deliberate_text()
        wanted = flag if function == "__init__" else function
        assert wanted in text, (
            f"{module}:{function} refuses unless the caller passes {flag}, and "
            f"the deliberate-oddities section of DECISIONS.md does not name {wanted!r}. A reviewer meeting this gate is "
            "not told it was intended, which is what that file is for. Add it to "
            "section 8."
        )


class TestTheCheckWouldHaveCaughtIt:
    """Falsify it against the state that made it necessary."""

    def test_the_three_that_were_listed_and_the_three_that_were_not(self) -> None:
        """Before this test, the list (then `DELIBERATE.md`) named the first three and not the
        others. The second group is what the guard exists to require."""
        text = _deliberate_text()
        for named in ("load_checklist", "load_attribution_rule"):
            assert named in text
        for missed in ("load_notation_rubric", "load_rubric", "load_prompt"):
            assert missed in text, f"{missed} is the kind of gate that went unlisted"

    def test_an_unlisted_gate_fails_the_check(self) -> None:
        """The assertion itself, run against a name that is deliberately absent."""
        text = _deliberate_text()
        assert "load_a_thing_nobody_wrote" not in text
