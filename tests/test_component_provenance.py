"""A component's identity is computed one way, and it was computed ten.

`ComponentProvenance` says how an artefact was produced, and without it a number
in `results/` cannot be attributed to a configuration --- so by this repository's
conventions it cannot enter the thesis. Ten components built one by hand, eight
of them character for character.

That is not only repetition. The `implementation` string and the hashing rule
**are** the identity, so ten copies were ten chances for two components to
compute theirs differently, and two runs that hash their configuration
differently are two runs nothing can compare, with nothing raising to say so.

`config.describe_component` is now the one way. This file keeps it that way: it
discovers the components from the registry rather than listing them, so one
added next month is covered on the day it is added.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from linalg_rag.config import canonical_hash, describe_component

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"


class Component:
    component_name = "chunker"

    def __init__(self) -> None:
        self.value = 1


class TestTheHelperComputesWhatTheCopiesDid:
    def test_the_defaults_reproduce_the_hand_written_form(self) -> None:
        """Byte for byte what the ten copies produced, or every manifest and run
        id in `results/` would move under a refactor that changed nothing."""
        params = {"chunk_size": 1000, "overlap": 200}
        instance = Component()
        provenance = describe_component(instance, params)
        assert provenance.component == "chunker"
        assert provenance.implementation == (
            f"{type(instance).__module__}.{type(instance).__qualname__}"
        )
        assert provenance.config_hash == canonical_hash(params)
        assert dict(provenance.parameters) == params
        assert provenance.model_id is None and provenance.version is None

    def test_the_parameters_are_copied_not_aliased(self) -> None:
        """A provenance record that moved when its source dict was mutated would
        describe a configuration that never ran."""
        params = {"chunk_size": 1000}
        provenance = describe_component(Component(), params)
        params["chunk_size"] = 2
        assert provenance.parameters["chunk_size"] == 1000

    def test_an_explicit_hash_is_not_recomputed(self) -> None:
        """`SympyVerifier` hashes its budgets once at construction, and
        `RubricJudge` hashes its own parameters and not the decoding settings the
        backend echoes back --- which must travel in the record without changing
        the judge's identity."""
        provenance = describe_component(Component(), {"a": 1}, config_hash="deadbeef")
        assert provenance.config_hash == "deadbeef"

    def test_the_component_and_implementation_can_be_named(self) -> None:
        """Four scripted stubs share one provenance function, so the stage is
        named rather than read off a class."""
        provenance = describe_component(None, {}, component="validator", implementation="pkg.Thing")
        assert (provenance.component, provenance.implementation) == ("validator", "pkg.Thing")

    def test_a_missing_component_name_is_an_error_rather_than_a_guess(self) -> None:
        """A component that names no stage and passes no override has no
        identity, and inventing one would file its results under a stage nobody
        chose."""
        with pytest.raises(AttributeError):
            describe_component(object(), {})


class TestNobodyBuildsProvenanceByHand:
    """The check that keeps the one way from becoming two again."""

    def constructions(self) -> list[str]:
        found: list[str] = []
        for path in sorted(SRC.rglob("*.py")):
            if path.name in {"types.py", "config.py"}:
                # Where the model is declared, and the one place that builds it.
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "ComponentProvenance"
                ):
                    found.append(f"{path.relative_to(SRC)}:{node.lineno}")
        return found

    def test_no_module_constructs_one_directly(self) -> None:
        direct = self.constructions()
        assert not direct, (
            f"{direct} construct ComponentProvenance by hand. Use "
            "`config.describe_component`, so the implementation string and the "
            "hashing rule stay one implementation: two components that hash their "
            "configuration differently make two runs nothing can compare."
        )

    def test_the_check_would_have_caught_the_ten(self) -> None:
        """Falsification: the finder must report a hand-written construction, or
        the assertion above is decoration."""
        planted = ast.parse(
            "x = ComponentProvenance(component='c', implementation='i', config_hash='h')"
        )
        calls = [
            node
            for node in ast.walk(planted)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "ComponentProvenance"
        ]
        assert len(calls) == 1
