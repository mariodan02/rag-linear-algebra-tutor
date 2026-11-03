"""What a run manifest records about the material it scored (D51).

The defect this closes: `evaluation.eval_set` held `TODO_EVAL_SET_ID` in all six
configs, nothing validated it, and `manifest.py` snapshots the resolved config
verbatim --- so a placeholder would have been filed as the answer to "which
material produced this number", indistinguishable from a real name.

The second defect, found while closing the first: the field was SINGULAR while
RQ3 scores three evaluation sets and reports them apart.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from linalg_rag.config import looks_like_placeholder
from linalg_rag.evaluation.eval_sets import (
    EvalSetError,
    ScoredUnit,
    UnknownEvalSetError,
    declared_sources,
    load_eval_set,
    load_eval_sets,
)

ROOT = Path(__file__).resolve().parent.parent


def write(root: Path, identifier: str, **overrides: Any) -> Path:
    payload: dict[str, Any] = {
        "id": identifier,
        "version": 1,
        "description": "d",
        "scored_unit": "item",
        "n_scored_units": 3,
        "sources": ["some_document_id"],
    }
    payload.update(overrides)
    directory = root / identifier
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "eval_set.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


class TestThePlaceholderTest:
    @pytest.mark.parametrize(
        "identifier", ["TODO_EVAL_SET_ID", "todo", "TBD", "fixme_later", "  ", "gal_id"]
    )
    def test_an_unfilled_slot_is_rejected(self, identifier: str) -> None:
        assert looks_like_placeholder(identifier)

    @pytest.mark.parametrize("identifier", ["gal", "umath", "ugmath", "synthetic", "todorov_basis"])
    def test_a_real_name_is_not(self, identifier: str) -> None:
        """Including one that merely starts with the letters of a placeholder."""
        assert not looks_like_placeholder(identifier)


class TestTheLoaderRefusesWhatCannotBeTrusted:
    def test_the_id_must_match_the_directory(self, tmp_path: Path) -> None:
        """The directory is how a reader gets from an identifier to the file."""
        write(tmp_path, "gal", id="something_else")
        with pytest.raises(EvalSetError, match="but sits in"):
            load_eval_set("gal", root=tmp_path)

    def test_a_stratification_that_is_not_there(self, tmp_path: Path) -> None:
        write(tmp_path, "gal", stratification="eval_sets/gal/absent.yaml")
        with pytest.raises(EvalSetError, match="no file there"):
            load_eval_set("gal", root=tmp_path)

    def test_an_unknown_identifier_lists_what_is_declared(self, tmp_path: Path) -> None:
        write(tmp_path, "gal")
        with pytest.raises(UnknownEvalSetError, match="Declared: gal"):
            load_eval_set("absent", root=tmp_path)

    def test_every_missing_identifier_is_named_at_once(self, tmp_path: Path) -> None:
        """A reader should not go round the loop once per typo."""
        write(tmp_path, "gal")
        with pytest.raises(UnknownEvalSetError, match="2 of 3"):
            load_eval_sets(["gal", "nope", "also_nope"], root=tmp_path)


class TestTheShippedMetadata:
    def test_all_three_sets_resolve(self) -> None:
        sets = load_eval_sets(["gal", "umath", "ugmath"], root=ROOT / "eval_sets")
        assert [meta.id for meta in sets] == ["gal", "umath", "ugmath"]

    def test_ugmath_declares_the_item_as_its_reported_unit(self) -> None:
        """The denominator this repository has now keyed wrongly twice, in
        opposite directions.

        UGMathBench SOLVES a variant and REPORTS an item (D9), so a reported row
        divides by 496. This test used to assert the opposite --- `variant`,
        1,488 --- and that belief is what left the definitive run without a
        correctness table: the stratification is keyed per variant, the report
        asks per item, and nothing bridged them (D86). The stratification stays
        variant-keyed, so its length is deliberately NOT compared with
        `n_scored_units` here; `collapse_to_item` is what relates the two, and
        `test_shipped_strata.py` holds that.
        """
        meta = load_eval_set("ugmath", root=ROOT / "eval_sets")
        assert meta.scored_unit is ScoredUnit.ITEM
        assert meta.n_scored_units == 496
        strata = yaml.safe_load(Path(meta.stratification or "").read_text(encoding="utf-8"))
        assert len(strata["strata"]) == 1488

    def test_the_item_scored_sets_agree_with_their_stratification(self) -> None:
        for identifier in ("gal", "umath"):
            meta = load_eval_set(identifier, root=ROOT / "eval_sets")
            strata = yaml.safe_load(Path(meta.stratification or "").read_text(encoding="utf-8"))
            assert meta.n_scored_units == len(strata["strata"]), identifier

    def test_sources_name_documents_the_corpus_manifest_declares(self) -> None:
        """No digest is repeated here; the manifest stays the one authority.

        What must hold is that the names resolve: a source naming a document the
        manifest does not carry would put a run's provenance one indirection away
        from a checksum nobody checks.
        """
        manifest = (ROOT / "data" / "MANIFEST.md").read_text(encoding="utf-8")
        sets = load_eval_sets(["gal", "umath", "ugmath"], root=ROOT / "eval_sets")
        for document_id in declared_sources(sets):
            assert f"| {document_id} |" in manifest, document_id


class TestTheShippedConfigs:
    """No config may carry a placeholder, and RQ3's must name all three sets."""

    def test_no_experiment_config_still_holds_a_placeholder(self) -> None:
        from linalg_rag.config import load_experiment_config

        # Every file, not only `config.yaml`: an experiment's sibling arms
        # (RQ5's six, RQ2's control, `retrieval_v2`'s eleven) are configs a run
        # is launched with, and a placeholder in one of them is the same defect.
        for path in sorted((ROOT / "experiments").glob("*/*.yaml")):
            config = load_experiment_config(path)
            assert config.evaluation.eval_sets
            for identifier in config.evaluation.eval_sets:
                assert not looks_like_placeholder(identifier), path

    def test_rq3_names_the_three_sets_it_scores(self) -> None:
        """A singular field once made the manifest name one of three."""
        from linalg_rag.config import load_experiment_config

        config = load_experiment_config(ROOT / "experiments/rq3_verification/config.yaml")
        assert set(config.evaluation.eval_sets) == {"umath", "ugmath", "gal"}
