"""The three shipped stratification proposals, checked against what they claim.

None of these files can be validated by loading it: they are unsigned by design
(D49), so `load_stratification` refuses them and the loader's own tests already
cover that refusal. What is unguarded is narrower and is where this session's
one real error was:

* a file must key **exactly** what the harness scores. For UGMathBench that is
  the variant, not the item, and a file keyed by the 498 item ids would leave
  every scored id unstratified --- discovered only at run time, on a run that
  costs hours;
* the **departure count** in the UGMathBench header and in D50 is a claim about
  the file. It was written by hand as 21 and was wrong: two malformed rows had
  been annotated without being added to the total. A wrong figure that supports
  a sound claim has nothing to catch it, so it is recomputed here.

Skipped, never passed, without the benchmark exports --- a sparse or damaged
checkout, since `data/raw/` is versioned (D47). Asserting agreement with nothing
to key against would be the error these tests exist to catch.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, ClassVar

import pytest
import yaml

from linalg_rag.evaluation.benchmarks import load_ugmath, load_umath, ugmath_exclusions
from linalg_rag.evaluation.strata import collapse_to_item, load_stratification
from linalg_rag.types import VerifiabilityStratum

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
UMATH_CSV = RAW / "umath_algebra_test.csv"
UGMATH_CSV = RAW / "ugmath_linear_algebra_test.csv"

#: Answer types whose reference is a choice or a truth value rather than an
#: expression. Used ONLY to recompute the departure count below --- never to
#: assign a stratum, which is exactly the derivation `evaluation.strata` refuses.
VERDICT_TYPES = frozenset({"MCS", "MCM", "TF"})


def strata_of(relative: str) -> dict[str, str]:
    payload: Any = yaml.safe_load((ROOT / relative).read_text(encoding="utf-8"))
    return {str(k): str(v) for k, v in payload["strata"].items()}


class TestEachFileKeysWhatTheHarnessScores:
    def test_gal_keys_every_item_and_nothing_else(self) -> None:
        items = yaml.safe_load((ROOT / "eval_sets/gal/items.yaml").read_text(encoding="utf-8"))
        expected = {item["item_id"] for item in items["items"]}
        assert set(strata_of("eval_sets/gal/strata.yaml")) == expected

    @pytest.mark.skipif(not UMATH_CSV.is_file(), reason="benchmark export not in this checkout")
    def test_umath_keys_every_scored_item(self) -> None:
        expected = {item.item_id for item in load_umath(UMATH_CSV)}
        assert set(strata_of("eval_sets/umath/strata.yaml")) == expected

    @pytest.mark.skipif(not UGMATH_CSV.is_file(), reason="benchmark export not in this checkout")
    def test_ugmath_keys_variants_and_not_items(self) -> None:
        """The failure this catches costs a whole run to discover otherwise.

        It did not catch it. This test held the file against what the harness
        SOLVES --- one solution per `item_id:v{n}` --- and an earlier docstring
        here asserted that `require_stratum` is called with those ids. It is
        not: the correctness rows are per item (D9), so the lookup missed every
        one of them and the definitive run wrote `report: null`. The file is
        still right to key variants; what was missing is
        `TestTheVariantKeysReachTheReport` below, which follows a key all the
        way to a reported row (D86).
        """
        expected = {
            f"{item.item_id}:v{variant.variant}"
            for item in load_ugmath(UGMATH_CSV)
            for variant in item.variants
        }
        keys = set(strata_of("eval_sets/ugmath/strata.yaml"))
        assert expected <= keys, sorted(expected - keys)[:5]
        assert len(keys) == 1488, (
            "three variants per scored item, not one key per item, and not the "
            "1,494 of the raw file: `load_ugmath` drops the two items with no "
            "usable reference (`ugmath_exclusions`)."
        )
        assert keys - expected == {"Linear_algebra_0306:v3"}, (
            "the file may carry a key for a variant the loader drops --- the one "
            "malformed row, whose problem column is an error message and whose "
            "answers are empty (D88) --- and for nothing else. A second such key "
            "would mean a variant silently stopped being scored."
        )

    @pytest.mark.skipif(not UGMATH_CSV.is_file(), reason="benchmark export not in this checkout")
    def test_the_excluded_items_carry_a_reason_and_are_absent(self) -> None:
        """An exclusion nobody can read is a denominator nobody can check."""
        excluded = ugmath_exclusions(UGMATH_CSV)
        assert set(excluded) == {"Linear_algebra_0049", "Linear_algebra_0197"}
        assert all(reason.strip() for reason in excluded.values())
        keys = strata_of("eval_sets/ugmath/strata.yaml")
        assert not any(key.split(":v")[0] in excluded for key in keys)


class TestTheDepartureCountIsRecomputed:
    """D50's figure, and the reason it is not written by hand.

    `answer_type` describes the shape of an answer; §2.7.3 partitions what can
    be certified. The proposal is a reading of the 498 statements, and the only
    honest way to say so is to count where the reading and the shape field
    disagree. If that count ever reaches zero, the file is a rule wearing a
    reading's provenance and must say so instead.
    """

    @pytest.mark.skipif(not UGMATH_CSV.is_file(), reason="benchmark export not in this checkout")
    def test_the_reading_departs_from_answer_type_in_exactly_21_items(self) -> None:
        strata = strata_of("eval_sets/ugmath/strata.yaml")
        with UGMATH_CSV.open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))

        excluded = ugmath_exclusions(UGMATH_CSV)
        departures = set()
        for index, row in enumerate(rows, start=1):
            if row["id"] in excluded:
                continue
            for variant in (1, 2, 3):
                types = set(json.loads(row[f"answer_type_v{variant}"]))
                by_shape = "partially_verifiable" if types & VERDICT_TYPES else "fully_verifiable"
                if strata[f"{row['id']}:v{variant}"] != by_shape:
                    departures.add(index)

        assert len(departures) == 21, (
            "the UGMathBench header and D50 both state this figure. If the reading "
            "changed, move the number in both; if it reached zero, the file is a rule "
            f"and must not claim to be a reading. Departing items: {sorted(departures)}"
        )

    @pytest.mark.skipif(not UGMATH_CSV.is_file(), reason="benchmark export not in this checkout")
    def test_every_departure_carries_a_review_note(self) -> None:
        """A departure nobody can find is a departure nobody can disagree with."""
        text = (ROOT / "eval_sets/ugmath/strata.yaml").read_text(encoding="utf-8")
        assert text.count("# REVIEW --- ") == 21


class TestTheGalFileNamesItemsRatherThanQuotingThem:
    """That no versioned GAL file carries corpus text is now asserted in
    `tests/test_gal_versioned_files.py`, over every such file discovered from
    git rather than over this one. The check that lived here covered
    `strata.yaml` alone, and `relevance.yaml` and `eval_set.yaml` joined the
    repository uncovered by it. What stays here is the part specific to this
    file: that each entry's comment is an index and a topic.
    """

    def test_the_annotations_name_items_rather_than_quoting_them(self) -> None:
        """Each entry's comment is an index and a topic, never a statement."""
        text = (ROOT / "eval_sets/gal/strata.yaml").read_text(encoding="utf-8")
        headers = re.findall(r"^  # \[\s*\d+\] (.+)$", text, re.M)
        assert len(headers) == 312
        topics = {
            item["topic"]
            for item in yaml.safe_load(
                (ROOT / "eval_sets/gal/items.yaml").read_text(encoding="utf-8")
            )["items"]
        }
        assert set(headers) <= topics, "an entry header carries something other than its topic"


class TestSignatureAndProvenanceMoveTogether:
    """A file's signature and its declared provenance are one fact, written twice.

    The failure this forbids is the one that has already happened here: a
    half-signature, `validated_by` filled in with `validated_on` still null and
    `provenance` already claiming `author`. The file then reads as curated to a
    person and refuses to load, or --- worse the other way round --- loads while
    still calling itself a proposal.

    `eval_sets/gal/strata.yaml` was signed on 2026-09-04 and the other two are
    still proposals, so this now guards both directions at once rather than a
    state all three happened to share.
    """

    @pytest.mark.parametrize(
        "relative",
        [
            "eval_sets/gal/strata.yaml",
            "eval_sets/umath/strata.yaml",
            "eval_sets/ugmath/strata.yaml",
        ],
    )
    def test_provenance_and_signature_agree(self, relative: str) -> None:
        payload = yaml.safe_load((ROOT / relative).read_text(encoding="utf-8"))
        signed = bool(payload.get("validated_by")) and bool(payload.get("validated_on"))
        assert signed == (payload["provenance"] != "model_proposed"), (
            f"{relative}: a signed file must not still declare provenance "
            "'model_proposed', and an unsigned one must not claim any other."
        )


class TestTheVariantKeysReachTheReport:
    """La prova che mancava, e che e' costata una corsa intera (D86).

    `test_ugmath_keys_variants_and_not_items` sopra tiene il file contro cio'
    che la corsa *risolve* --- una variante --- e la sua docstring diceva che
    `require_stratum` viene chiamata con quegli id. Non era vero: le
    `CorrectnessRecord` di questa gamba sono per ITEM (D9), il join cercava
    `Linear_algebra_0000` fra chiavi `Linear_algebra_0000:v1`, e la corsa
    definitiva ha scritto `report: null` dopo sei ore di A100.

    Il file resta chiavato per variante ed e' giusto cosi'. Cio' che mancava era
    un test che seguisse la chiave **fino alla riga riportata**, che e' l'unico
    posto dove il difetto era visibile.
    """

    @pytest.mark.skipif(not UGMATH_CSV.is_file(), reason="benchmark export not in this checkout")
    def test_every_scored_item_has_a_stratum_after_the_collapse(self) -> None:
        strata = load_stratification(ROOT / "eval_sets/ugmath/strata.yaml")
        by_item = collapse_to_item(strata)
        scored = {item.item_id for item in load_ugmath(UGMATH_CSV)}
        assert scored <= set(by_item), sorted(scored - set(by_item))[:5]
        assert len(by_item) == 496

    @pytest.mark.skipif(not UGMATH_CSV.is_file(), reason="benchmark export not in this checkout")
    def test_the_two_items_whose_variants_differ_take_the_weakest(self) -> None:
        """Due item, non uno: l'intestazione del file ne dichiara uno solo
        (`Linear_algebra_0044:v2`) e `Linear_algebra_0306:v3` --- la variante
        senza risposte --- fa lo stesso. Contati qui invece che riletti a mano."""
        strata = load_stratification(ROOT / "eval_sets/ugmath/strata.yaml")
        per_item: dict[str, set[str]] = {}
        for key, stratum in strata.items():
            per_item.setdefault(key.split(":v")[0], set()).add(stratum.value)
        differing = {item for item, seen in per_item.items() if len(seen) > 1}
        assert differing == {"Linear_algebra_0044", "Linear_algebra_0306"}

        by_item = collapse_to_item(strata)
        assert by_item["Linear_algebra_0044"] is VerifiabilityStratum.PARTIALLY
        assert by_item["Linear_algebra_0306"] is VerifiabilityStratum.NOT


class TestEveryReviewedEntryWasConfirmed:
    """`DECISIONS.md` D49 and `STATO.md` both say the REVIEW-marked entries were
    read one at a time and each carries `# CONFERMATO` beside the argument for
    its call. Nothing checked it.

    The claim is load-bearing: a `# REVIEW` marks an entry whose stratum the
    reader was unsure of, and the signature on the file vouches for the whole
    partition. An entry left marked and unconfirmed is a stratum nobody stood
    behind, sitting inside a file that says somebody did --- and D1 reports
    correctness *per stratum*, so it would propagate into a table.

    Counted in the body only: the header of each file explains the convention
    and names both words, so a naive `grep -c` reads 9 REVIEW against 8
    CONFERMATO in U-MATH and looks like an orphan when it is a sentence.
    """

    #: What the record claims, per file. Pinned so that adding a REVIEW without
    #: confirming it is loud, and so is confirming one without updating the
    #: prose --- which is the direction that would otherwise pass in silence.
    EXPECTED: ClassVar[dict[str, int]] = {"gal": 0, "umath": 7, "ugmath": 21}

    def _body(self, name: str) -> list[str]:
        lines = (ROOT / f"eval_sets/{name}/strata.yaml").read_text(encoding="utf-8").split("\n")
        first = next((i for i, line in enumerate(lines) if line and not line.startswith("#")), 0)
        return lines[first:]

    @pytest.mark.parametrize("name", ["gal", "umath", "ugmath"])
    def test_no_reviewed_entry_is_left_unconfirmed(self, name: str) -> None:
        body = self._body(name)
        reviewed = [i for i, line in enumerate(body) if "REVIEW" in line]
        confirmed = [i for i, line in enumerate(body) if "CONFERMATO" in line]
        orphans = [i for i in reviewed if not any(abs(j - i) <= 12 for j in confirmed)]
        assert not orphans, (
            f"eval_sets/{name}/strata.yaml has REVIEW entries with no CONFERMATO within "
            f"12 lines, at body lines {orphans}. A stratum nobody vouched for sits in a "
            "signed file."
        )

    @pytest.mark.parametrize("name,count", sorted(EXPECTED.items()))
    def test_the_count_matches_what_the_record_claims(self, name: str, count: int) -> None:
        assert sum("REVIEW" in line for line in self._body(name)) == count

    def test_gal_confirms_by_removing_the_marker(self) -> None:
        """GAL carries 13 CONFERMATO and no REVIEW: there the marker is deleted
        when the call is made, while U-MATH and UGMathBench keep both. Two
        conventions, and the test says so rather than reading GAL's zero as an
        unreviewed file."""
        body = self._body("gal")
        assert sum("REVIEW" in line for line in body) == 0
        assert sum("CONFERMATO" in line for line in body) == 13

    def test_the_check_would_catch_an_unconfirmed_entry(self) -> None:
        """Planted: the repository has no live case, and a check nobody has seen
        fail is a check nobody should trust."""
        planted = ["  x: fully_verifiable  # REVIEW --- unsure", "  y: not_verifiable"]
        reviewed = [i for i, line in enumerate(planted) if "REVIEW" in line]
        confirmed = [i for i, line in enumerate(planted) if "CONFERMATO" in line]
        assert [i for i in reviewed if not any(abs(j - i) <= 12 for j in confirmed)] == [0]
