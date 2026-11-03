"""The syllabus checklist loader, and its refusals.

The refusals carry the weight. Syllabus conformity scored against the wrong list
would report a number that looks like it worked: against an empty one, zero
violations; against a corpus-derived one, a measurement of the textbook labelled
as a measurement of the course. Everything here is about making both
unreachable by accident.
"""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path
from typing import ClassVar

import pytest
import yaml

# The fixture below spells the theorem with an en dash, which is how the name is
# written; the alias tests then check that the hyphenated spelling a solution is
# likelier to type still matches. RUF001 is suppressed for this file in
# pyproject for exactly that string.
from linalg_rag.evaluation.syllabus import (
    ChecklistError,
    ProvisionalChecklistError,
    SyllabusChecklist,
    SyllabusEntry,
    SyllabusKind,
    SyllabusProvenance,
    UnvalidatedChecklistError,
    load_checklist,
)

REPOSITORY_CHECKLIST = (
    Path(__file__).resolve().parent.parent / "eval_sets" / "syllabus" / "checklist.yaml"
)


def write(path: Path, payload: object) -> Path:
    target = path / "checklist.yaml"
    target.write_text(yaml.safe_dump(payload, allow_unicode=True), encoding="utf-8")
    return target


VALID = {
    "version": 1,
    "course": "GAL",
    "provenance": "instructor",
    "validated_by": "course instructor",
    "validated_on": "2026-03-01",
    "entries": [
        {
            "id": "rouche_capelli",
            "name": "Teorema di Rouché–Capelli",
            "kind": "theorem",
            "topic": "sistemi_lineari",
            "aliases": ["Rouché-Capelli", "teorema di compatibilità"],
        }
    ],
}

DRAFT = {
    "version": 1,
    "course": "GAL",
    "provenance": "corpus_derived",
    "validated_by": None,
    "validated_on": None,
    "entries": VALID["entries"],
}


class TestTheRepositoryChecklist:
    """The file as it ships: a corpus-derived draft, refused unless asked for."""

    def test_it_says_what_it_is_and_what_is_wrong_with_it(self) -> None:
        """A generated file that does not explain itself gets treated as the
        real thing. This one has to name its source, say it is not the syllabus,
        and tell the instructor what to do with it --- otherwise the caveat lives
        only in a commit message nobody reads."""
        text = REPOSITORY_CHECKLIST.read_text(encoding="utf-8")
        assert "harvest_syllabus_draft.py" in text
        assert "aliases" in text
        # It still explains what it is NOT --- the file being validated does not
        # make it the syllabus, and the header says so.
        assert "not the syllabus" in text.lower()

    def test_it_declares_who_validated_it_and_when(self) -> None:
        """Validated 2026-09-07 (D74) and no longer provisional. The fields are
        stamped from `eval_sets/syllabus/validation.yaml`, a curation file, and
        not typed in here: this file is generated, and a line written into it is
        a line the next rebuild deletes --- the same relation `strata.yaml` has
        to `items.yaml` (D49)."""
        payload = yaml.safe_load(REPOSITORY_CHECKLIST.read_text(encoding="utf-8"))
        assert payload["provenance"] == "instructor"
        assert payload["validated_by"]
        assert payload["validated_on"]

    def test_the_validation_carries_the_argument_it_rests_on(self) -> None:
        """`basis` is not decorative. The author vouched for the entries, not the
        instructor, and a conformity figure means something different under each
        --- so the argument and its limits travel with the curation."""
        validation = yaml.safe_load(
            (REPOSITORY_CHECKLIST.parent / "validation.yaml").read_text(encoding="utf-8")
        )
        assert validation["basis"].strip()
        assert "docente" in validation["basis"]

    def test_a_provisional_checklist_is_still_refused(self, tmp_path: Path) -> None:
        """The gate has no live case in the repository now, so it is held up
        against a planted one --- otherwise validating the shipped file would
        have quietly deleted the only test of the refusal."""
        planted = tmp_path / "checklist.yaml"
        text = REPOSITORY_CHECKLIST.read_text(encoding="utf-8")
        # The validation fields go back to null too. `_check_provenance_matches_
        # validation` refuses BOTH directions, so a corpus-derived file that
        # still names a validator is rejected as incoherent --- a different
        # error, and the plant would have tested the wrong guard.
        # Anchored to a line: the header COMMENT names `provenance: instructor`
        # too, and a plain substring replace edits the prose and leaves the key.
        text = re.sub(r"^provenance: .*$", "provenance: corpus_derived", text, count=1, flags=re.M)
        text = re.sub(r"^validated_by: .*$", "validated_by: null", text, count=1, flags=re.M)
        text = re.sub(r"^validated_on: .*$", "validated_on: null", text, count=1, flags=re.M)
        planted.write_text(text, encoding="utf-8")
        with pytest.raises(ProvisionalChecklistError, match="measures the book"):
            load_checklist(planted)
        assert load_checklist(planted, allow_provisional=True).is_provisional

    def test_the_validated_one_loads_with_no_opt_in(self) -> None:
        checklist = load_checklist(REPOSITORY_CHECKLIST)
        assert not checklist.is_provisional
        assert len(checklist.entries) > 0

    def test_it_covers_the_named_theorems_a_solution_would_invoke(self) -> None:
        """A smoke test on the harvest, not on the curriculum. If the index
        extraction regressed --- brace truncation, a dropped category --- these
        are the entries that would vanish first."""
        checklist = load_checklist(REPOSITORY_CHECKLIST)
        for name in ("Rouché-Capelli", "Cramer", "Gram-Schmidt", "Teorema della Base"):
            assert checklist.find(name) is not None, name

    def test_something_outside_the_course_is_not_in_it(self) -> None:
        """The draft is only useful if it can still say no. A harvest that swept
        up every heading would match everything and report zero violations,
        which is the failure the whole gate exists for."""
        checklist = load_checklist(REPOSITORY_CHECKLIST)
        assert checklist.find("Decomposizione ai valori singolari") is None
        assert checklist.find("Forma canonica di Jordan") is None

    def test_the_theory_books_own_topics_are_a_known_gap(self) -> None:
        """Documenting a limit, not asserting a defect. Only the exercise book is
        harvested --- the theory book has no index and its definitions are
        anonymous --- so its opening chapter is absent and a solution invoking it
        reads as out-of-syllabus. If a later harvest closes the gap this test
        fails, which is the point at which the checklist header stops being
        true."""
        checklist = load_checklist(REPOSITORY_CHECKLIST)
        for name in ("Gruppo", "Anello", "Campo"):
            assert checklist.find(name) is None, name


# D43: a checklist name must not answer to two different results.
class TestTheShippedChecklistHasNoCrossedAliases:
    """The defect of 2026-08-17, asked about directly.

    Two aliases gave each of the two **Sarrus** entries the *other* one's name,
    so both names answered to both entries. `ambiguous_names()` would have said
    so; it is "reported for review", and nothing asserted on the shipped file, so
    the crossing survived until somebody read the list by eye.

    Not every shared name is a defect, which is why this is a classification and
    not a ban. Measured on the file as it ships, the ambiguities fall into three
    kinds:

    * a **variant family** --- `..._metodo_2`, `..._parte_iii`, a bare trailing
      `_2` --- one procedure the book gives several ways. Benign by construction:
      the entries *are* the same result, and `find_all` exists for exactly this;
    * the **same result under two kinds**, a `method` and a `theorem` of one
      name. That is the open curriculum question of `DECISIONS.md` (open-questions index, §4), so it is
      allowed and counted rather than asserted away;
    * **different results sharing a name**. Nothing legitimate produces that. It
      is what a crossed alias looks like, and it is what fails here.
    """

    ROOT: ClassVar[Path] = Path(__file__).resolve().parent.parent
    CHECKLIST: ClassVar[Path] = ROOT / "eval_sets" / "syllabus" / "checklist.yaml"

    #: The suffixes the harvest gives to variants of one result.
    VARIANT: ClassVar[re.Pattern[str]] = re.compile(
        r"^(?P<stem>.+?)_(?:metodo_\d+.*|parte_[ivx]+.*|\d+)$"
    )
    KIND: ClassVar[re.Pattern[str]] = re.compile(r"^(theorem|method|definition)_")

    def stem(self, entry_id: str) -> str:
        """The result an id names, with its kind prefix and variant suffix off."""
        body = self.KIND.sub("", entry_id)
        match = self.VARIANT.match(body)
        return match.group("stem") if match is not None else body

    def crossed(self) -> dict[str, tuple[str, ...]]:
        checklist = load_checklist(self.CHECKLIST, allow_provisional=True)
        return {
            name: ids
            for name, ids in checklist.ambiguous_names().items()
            if len({self.stem(i) for i in ids}) > 1
        }

    @pytest.mark.skipif(not CHECKLIST.is_file(), reason="built from the corpus")
    def test_no_name_answers_to_two_different_results(self) -> None:
        crossed = self.crossed()
        assert not crossed, (
            f"these names answer to entries that are not variants of one result: "
            f"{crossed}. A name matching the wrong entry scores a solution against "
            "a result it never invoked, and the metric still reports a number."
        )

    @pytest.mark.skipif(not CHECKLIST.is_file(), reason="built from the corpus")
    def test_the_classification_is_not_vacuous(self) -> None:
        """The guard on the guard. If `ambiguous_names()` stopped returning
        anything --- a lookup key changed, the aliases stopped loading --- the test
        above would pass by classifying an empty set, which is the quiet way this
        kind of check dies."""
        checklist = load_checklist(self.CHECKLIST, allow_provisional=True)
        assert len(checklist.ambiguous_names()) > 10

    @pytest.mark.skipif(not CHECKLIST.is_file(), reason="built from the corpus")
    def test_a_crossed_alias_would_be_caught(self) -> None:
        """Falsification, on the real defect. Give one entry the other's name and
        the classifier must call it crossed --- Sarrus is the pair it happened
        to."""
        checklist = load_checklist(self.CHECKLIST, allow_provisional=True)
        ids = [e.id for e in checklist.entries if "sarrus" in e.id]
        assert len(ids) == 2, f"expected the two Sarrus entries, found {ids}"
        assert len({self.stem(i) for i in ids}) > 1, (
            "the two Sarrus entries no longer have distinct stems, so this "
            "falsification stopped exercising anything"
        )


class TestSharedNames:
    """Several entries answering to one name, and why that is reported rather
    than resolved. The exercise book indexes sibling procedures as ``- Metodo
    1`` / ``- Metodo 2``; stripping the suffix gives them a common alias."""

    SIBLINGS: ClassVar[dict[str, object]] = {
        **VALID,
        "entries": [
            {"id": "m1", "name": "Distanza di due rette sghembe - Metodo 1", "kind": "method"},
            {"id": "m2", "name": "Distanza di due rette sghembe - Metodo 2", "kind": "method"},
        ],
    }

    def shared(self, tmp_path: Path) -> SyllabusChecklist:
        payload = {**self.SIBLINGS}
        entries = [dict(e) for e in payload["entries"]]  # type: ignore[union-attr]
        for entry in entries:
            entry["aliases"] = ["Distanza di due rette sghembe"]
        payload["entries"] = entries
        return load_checklist(write(tmp_path, payload))

    def test_the_scope_question_is_answered_by_either(self, tmp_path: Path) -> None:
        """`find` decides in-syllabus or not, and both siblings say the same."""
        assert self.shared(tmp_path).find("Distanza di due rette sghembe") is not None

    def test_attribution_sees_all_of_them(self, tmp_path: Path) -> None:
        """Counting invocations through `find` would charge every one to `m1`
        and report `m2` as never used --- a wrong number in a breakdown, from a
        lookup that was right for the question it was built for."""
        found = self.shared(tmp_path).find_all("Distanza di due rette sghembe")
        assert [e.id for e in found] == ["m1", "m2"]

    def test_find_all_is_empty_rather_than_none_for_an_unknown_name(self, tmp_path: Path) -> None:
        assert self.shared(tmp_path).find_all("Teorema spettrale") == ()

    def test_they_are_reported_for_review(self, tmp_path: Path) -> None:
        """Harmless siblings and a genuine mis-merge look identical from here,
        and only the second is a defect --- so this reports and a person reads."""
        assert self.shared(tmp_path).ambiguous_names() == {
            "distanza di due rette sghembe": ("m1", "m2")
        }

    def test_a_checklist_without_repeats_reports_none(self, tmp_path: Path) -> None:
        assert load_checklist(write(tmp_path, VALID)).ambiguous_names() == {}


class TestRefusals:
    def test_a_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(ChecklistError, match="no checklist"):
            load_checklist(tmp_path / "absent.yaml")

    def test_an_empty_file_names_why_it_cannot_be_harvested(self, tmp_path: Path) -> None:
        target = tmp_path / "checklist.yaml"
        target.write_text("", encoding="utf-8")
        with pytest.raises(UnvalidatedChecklistError, match="measure the corpus"):
            load_checklist(target)

    def test_a_checklist_with_entries_but_no_validator_is_still_refused(
        self, tmp_path: Path
    ) -> None:
        """Content is not validation. A list somebody assembled is exactly the
        case the gate exists for."""
        payload = {**VALID, "validated_by": None}
        with pytest.raises(UnvalidatedChecklistError, match="validated_by"):
            load_checklist(write(tmp_path, payload))

    def test_a_missing_date_is_refused_too(self, tmp_path: Path) -> None:
        with pytest.raises(UnvalidatedChecklistError, match="validated_on"):
            load_checklist(write(tmp_path, {**VALID, "validated_on": None}))

    def test_the_opt_in_does_not_excuse_an_unvalidated_instructor_checklist(
        self, tmp_path: Path
    ) -> None:
        """`allow_provisional` accepts a *declared* corpus list. A file claiming
        instructor provenance with nobody named is not that --- it is the
        original hole, and widening the door must not open it."""
        payload = {**VALID, "validated_by": None, "validated_on": None}
        with pytest.raises(UnvalidatedChecklistError):
            load_checklist(write(tmp_path, payload), allow_provisional=True)

    def test_malformed_yaml(self, tmp_path: Path) -> None:
        target = tmp_path / "checklist.yaml"
        target.write_text("entries: [\n  - unclosed", encoding="utf-8")
        with pytest.raises(ChecklistError, match="not valid YAML"):
            load_checklist(target)

    def test_duplicate_ids_make_a_reference_ambiguous(self, tmp_path: Path) -> None:
        entry = VALID["entries"][0]  # type: ignore[index]
        payload = {**VALID, "entries": [entry, entry]}
        with pytest.raises(ChecklistError, match="duplicate"):
            load_checklist(write(tmp_path, payload))


class TestProvenanceAndValidationCannotDrift:
    def test_a_harvested_list_may_not_wear_a_persons_name(self, tmp_path: Path) -> None:
        """The worst of the three states: the caveat would be dropped on the
        strength of a validator who never read it."""
        payload = {**DRAFT, "validated_by": "course instructor"}
        with pytest.raises(ChecklistError, match="cannot claim validation"):
            load_checklist(write(tmp_path, payload), allow_provisional=True)

    def test_provenance_has_no_default(self) -> None:
        """A file that forgot to say would otherwise be assigned the reading
        that decides how its numbers must be reported."""
        with pytest.raises(ValueError, match="provenance"):
            SyllabusChecklist(version=1, course="GAL")  # type: ignore[call-arg]

    def test_an_instructor_checklist_is_not_provisional(self, tmp_path: Path) -> None:
        assert not load_checklist(write(tmp_path, VALID)).is_provisional


class TestAValidatedChecklist:
    def test_it_loads(self, tmp_path: Path) -> None:
        checklist = load_checklist(write(tmp_path, VALID))
        assert checklist.course == "GAL"
        assert checklist.validated_on == dt.date(2026, 3, 1)
        assert len(checklist.entries) == 1

    def test_lookup_by_id(self, tmp_path: Path) -> None:
        checklist = load_checklist(write(tmp_path, VALID))
        assert checklist.get("rouche_capelli") is not None
        assert checklist.get("nonexistent") is None

    @pytest.mark.parametrize(
        "written",
        [
            "Teorema di Rouché–Capelli",
            "Rouché-Capelli",
            "teorema di compatibilità",
            "  ROUCHÉ-CAPELLI  ",
            "teorema  di   compatibilità",
        ],
    )
    def test_the_names_a_solution_might_use_all_match(self, tmp_path: Path, written: str) -> None:
        """A matcher that knows one spelling reports the others as
        out-of-syllabus, which is a finding about the checklist and would be read
        as one about the system."""
        checklist = load_checklist(write(tmp_path, VALID))
        assert checklist.find(written) is not None

    def test_something_the_course_does_not_teach_is_not_found(self, tmp_path: Path) -> None:
        checklist = load_checklist(write(tmp_path, VALID))
        assert checklist.find("teorema spettrale") is None

    def test_no_fuzzy_matching_is_attempted(self, tmp_path: Path) -> None:
        """A near miss is not a match. Fuzzy matching would decide borderline
        cases silently, and a borderline case is what an alias is for."""
        checklist = load_checklist(write(tmp_path, VALID))
        assert checklist.find("Rouche Capelli teorema") is None

    def test_unknown_references_are_reported_for_an_evaluation_set(self, tmp_path: Path) -> None:
        checklist = load_checklist(write(tmp_path, VALID))
        assert checklist.unknown_references(["rouche_capelli", "gauss", "cramer"]) == [
            "cramer",
            "gauss",
        ]


class TestEntry:
    def test_an_id_with_whitespace_is_refused(self) -> None:
        with pytest.raises(ValueError, match="whitespace"):
            SyllabusEntry(id=" x ", name="X", kind=SyllabusKind.THEOREM)

    def test_an_empty_id_is_refused(self) -> None:
        with pytest.raises(ValueError, match="non-empty id"):
            SyllabusEntry(id="", name="X", kind=SyllabusKind.THEOREM)

    def test_taught_after_is_optional_and_defaults_to_unset(self) -> None:
        """Present so that answering D25's open sub-question later needs no
        format change; not scored today."""
        entry = SyllabusEntry(id="x", name="X", kind=SyllabusKind.THEOREM)
        assert entry.taught_after is None

    def test_a_checklist_may_legitimately_be_empty_once_validated(self) -> None:
        """Empty-and-validated is a different state from empty-and-unchecked:
        a course could in principle teach nothing on this list, and the loader
        must not conflate the two."""
        checklist = SyllabusChecklist(
            version=1,
            course="GAL",
            provenance=SyllabusProvenance.INSTRUCTOR,
            validated_by="instructor",
            validated_on=dt.date(2026, 3, 1),
        )
        assert checklist.entries == ()
