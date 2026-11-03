#!/usr/bin/env python3
"""Build the GAL evaluation set from the exercise book's markup.

    python scripts/build_gal_evalset.py --data-dir data --report

**What the book's structure actually is**, established by reading it rather than
assumed:

    problem   (100)  the shared setup AND its own sub-questions, as an
                     `\\item[a)]` list inside the same environment
    proof     (371)  the answers, each opening with the letter it answers,
                     `{\\Large b) - Metodo 1}`
    exercise  (476)  supplementary exercises the book states and never solves,
                     after all the solutions of the group

So a sub-question is a **span inside `problem`**, not a sibling environment. The
answers are not adjacent to it --- the book states every sub-question of a
problem and then solves them all --- which is why a locality rule finds nothing.
What pairs them is the **letter**: the author wrote it on both sides, on the
sub-question marker and at the head of the solution, so it is read rather than
inferred.

**The author writes that marker three ways**, and each one was learned the hard
way, by shipping an evaluation set that said the book was silent where it
speaks. They are in `QUESTION_SPELLINGS`, tried in order, and the report counts
them apart: 98 problems letter their sub-questions with an `\\item` list inside
the environment, 1 with the same list written after `\\end{problem}`, and 1 with
`\\text{a) }` markers inside a display equation. 100 of 100, 312 sub-questions
in all, and 0 of 476 `exercise` environments is followed by a worked solution.

**This was wrong until it was measured, and the wrongness was invisible.** The
builder used to take the `exercise` environments for the sub-questions and
letter them by position, handing each the solution carrying that letter. Every
item then stated a question its solution did not answer --- while the letters,
the `invoked_labels` and the `syllabus_refs`, all read off the solutions,
stayed correct. Four measurements settled it (D30).

**The `exercise` environments are counted and excluded.** The book does not
solve them, so an item built from one has no reference answer and no letter of
its own; they are reported at the end of a run so their absence is a number
rather than a silence.

**What this script will not do: assign a verifiability stratum.** §2.7.3 makes
the stratum a property of the item "fixed when the item is curated", and D1 rests
on that partition not shifting between runs. Guessing it from surface cues would
put an inference inside the partition that decides how correctness is reported.

So the stratification is an **input** (D49), exactly as `evaluation/strata.py`
makes it one for the two external benchmarks. `eval_sets/gal/strata.yaml` is a separate,
hand-maintained file keyed by `item_id`; this script reads it and copies each
value into the item it names. Without that file every item is emitted with
`stratum: null`, which is what the set shipped as until this input existed.

**The signature lives in the curation file, not here** (D49). `validated_by` and
`validated_on` are read from `strata.yaml` and copied into `items.yaml`, so there
is exactly one place a person signs and `items.yaml` stays wholly generated ---
which is what lets `TestTheShippedDraftIsCurrent` keep comparing a rebuild byte
for byte. Hand-writing a stratum into `items.yaml` would defeat that guard, and
the guard is there because this repository has already shipped an artefact older
than its source.

**Citations become syllabus references.** A solution cites results by `\\ref`,
and a `\\label` sitting inside the same environment as an `\\index` entry is the
author saying which named result that handle denotes. `labelled_results` reads
that pairing by containment --- proximity gets it wrong plausibly --- and
`checklist_id` turns the name into the id the checklist already uses. Every
resolved reference is checked to exist in the checklist before the file is
written; a reference that resolved to nothing would be indistinguishable from a
result nobody cited.

**Where things are written.** `eval_sets/gal/items.yaml` is *metadata only* and is
versioned: ids, letters, references, counts. The problem and solution **text**
goes to `eval_sets/gal/problems/` and `solutions/`, which `.gitignore` covers, and
is written through `write_text_guarded(corpus_derived=True)` so the split is
enforced rather than remembered.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import re
import sys
import unicodedata
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import yaml

_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from linalg_rag.evaluation.syllabus import checklist_id  # noqa: E402
from linalg_rag.ingestion.latex import EXERCISE_BOOK_ROLE_MAP, LatexExtractor  # noqa: E402
from linalg_rag.ingestion.latex_index import labelled_results  # noqa: E402
from linalg_rag.safety import write_text_guarded  # noqa: E402
from linalg_rag.types import (  # noqa: E402
    ExtractedUnit,
    SourceDocument,
    StructuralRole,
    VerifiabilityStratum,
)

EXERCISE_BOOK = "LibroEse2011_ISBNCorretto_VF.tex"
DOCUMENT_ID = "gal_libro_esercizi_2011"
SOURCE_ENCODING = "iso-8859-1"

#: The two spellings the book uses for a solution's letter marker. Both are read;
#: 370 of 371 solutions use the first and exactly one uses the second, and
#: dropping that one would have been a silent loss of an item.
_MARKER = re.compile(r"(?:\{\\Large\s*|\\textbf\{)([a-z])\)")

#: A cross-reference inside a solution: the result the author says it invokes.
_REF = re.compile(r"\\(?:page)?ref\{([^}]*)\}")

#: A sub-question inside a `problem`. The book writes them as a `description`
#: list, one `\item[a)]` per question; problem 91 uses two consecutive lists for
#: a)--c) and d)--g), which a flat scan handles and a per-list one would not.
_SUB_QUESTION = re.compile(r"\\item\s*\[\s*([a-z])\)\s*\]")


class Pairing(NamedTuple):
    """One sub-question, its context, and the solutions keyed to its letter."""

    problem_index: int
    letter: str
    problem: ExtractedUnit
    #: The problem's shared setup: everything before its first sub-question.
    setup: str
    #: The sub-question as the book states it, or None when a solution carries a
    #: letter the problem never states.
    question: str | None
    solutions: tuple[ExtractedUnit, ...]

    @property
    def item_id(self) -> str:
        return f"gal-p{self.problem_index + 1:03d}-{self.letter}"


_CHAPTER = re.compile(r"\\chapter\*?\s*\{")


def chapter_slugs(stream: str) -> list[tuple[int, str]]:
    """`(offset, slug)` for each chapter, so an item can carry its topic.

    Derived from the markup like everything else here. The slug is the chapter
    title reduced to an identifier; the title itself is not written out, since
    `items.yaml` is versioned and carries no corpus text.
    """
    out: list[tuple[int, str]] = []
    for match in _CHAPTER.finditer(stream):
        depth = 0
        for position in range(match.end() - 1, len(stream)):
            if stream[position] == "{":
                depth += 1
            elif stream[position] == "}":
                depth -= 1
                if depth == 0:
                    out.append((match.start(), slugify(stream[match.end() : position])))
                    break
    return out


def read_units(path: Path) -> tuple[str, list[ExtractedUnit]]:
    document = SourceDocument(
        document_id=DOCUMENT_ID, relative_path=f"raw/{path.name}", sha256="0" * 64
    )
    extractor = LatexExtractor(encoding=SOURCE_ENCODING, role_map=EXERCISE_BOOK_ROLE_MAP)
    output = extractor.extract(document, path)
    return output.text, sorted(output.units, key=lambda u: u.char_start)


def letter_of(unit: ExtractedUnit) -> str | None:
    """The sub-question a solution answers, as the author marked it."""
    match = _MARKER.search(unit.text[:200])
    return match.group(1) if match else None


def invoked_labels(unit: ExtractedUnit) -> tuple[str, ...]:
    """The labels a solution cites, in order, de-duplicated.

    These are the book's own `\\label` names (`teor 6`, `algo 9`). They are the
    author's statement of which result the solution uses, which is what makes
    them ground truth rather than an extraction.

    Kept **alongside** the resolved `syllabus_refs` rather than replaced by them:
    a citation that does not resolve --- most of them point at a displayed
    formula or another exercise --- still says something about the solution, and
    discarding it would leave no way to tell "cited nothing" from "cited
    something the checklist does not cover".
    """
    seen: dict[str, None] = {}
    for label in _REF.findall(unit.text):
        seen.setdefault(" ".join(label.split()), None)
    return tuple(seen)


def _solutions_of(pairings: Sequence[Pairing], item_id: str) -> bool:
    """Whether the item still has solutions, for pruning a stale solution file."""
    return any(p.item_id == item_id and p.solutions for p in pairings)


def sub_questions(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Split a `problem` into its shared setup and its lettered sub-questions.

    The letter is the author's, taken from the `\\item[x)]` marker rather than
    from the item's position in the list: position is what the previous version
    of this script used, and reading a letter that is written down is the whole
    reason the pairing can be checked at all.

    A problem stating no list --- 2 of 100 --- yields its whole text as setup
    and no sub-questions, which is the truth about it rather than a failure.
    """
    return _split_on_markers(text, list(_SUB_QUESTION.finditer(text)))


#: A problem split into its shared setup and its `(letter, question)` pairs.
SplitProblem = tuple[str, list[tuple[str, str]]]


def _split_on_markers(text: str, marks: list[re.Match[str]]) -> SplitProblem:
    r"""Setup is what precedes the first marker; each question runs to the next.

    Shared by the two spellings a sub-question letter has in this book --- the
    `\item[x)]` list and the `\text{x)}` marker inside display math --- so the
    two cannot drift into splitting the same text two different ways.
    """
    if not marks:
        return text.strip(), []
    setup = text[: marks[0].start()].strip()
    questions = []
    for position, mark in enumerate(marks):
        end = marks[position + 1].start() if position + 1 < len(marks) else len(text)
        questions.append((mark.group(1), text[mark.end() : end].strip()))
    return setup, questions


#: How far past `\end{problem}` to look for a sub-question list the author put
#: outside the environment. Bounded, and bounded tightly: the span is cut at the
#: rule that opens RICHIAMI TEORICI, so this can never reach into the recalled
#: theory or the next problem.
_TRAILING_LIST_WINDOW = 2000


def trailing_questions(stream: str, problem: ExtractedUnit) -> list[tuple[str, str]]:
    r"""Sub-questions the author wrote AFTER `\end{problem}`, not inside it.

    One problem in 100 is written this way (problem 32), and the consequence was
    not cosmetic: its three items recorded `has_stated_question: False` while the
    book states all three, so the evaluation set said the source was silent where
    it is not.

    Deliberately narrow, because a loose version of this would invent
    sub-questions for the 98 problems that state their own list. Three
    conditions, all required: the problem itself states **no** list, the very next thing in the
    stream is a `description` environment, and that environment carries
    `\item[x)]` markers. Anything else yields nothing and the problem keeps its
    honest "no stated sub-question".
    """
    after = stream[problem.char_end : problem.char_end + _TRAILING_LIST_WINDOW]
    # Never read past the rule that opens the recalled theory.
    after = after.split(r"\hrulefill")[0]
    stripped = after.lstrip()
    if not stripped.startswith(r"\begin{description}"):
        return []
    block = stripped.split(r"\end{description}")[0]
    return sub_questions(block)[1]


#: A sub-question the author lettered inside DISPLAY MATH instead of in a list:
#: `\text{a) }` at the head of each system of an `eqnarray*`. One problem in 100
#: is written this way (problem 6), and it is typography rather than a different
#: kind of question --- the problem states both sub-questions in prose above them.
_DISPLAY_QUESTION = re.compile(r"\\text\{\s*([a-z])\)\s*\}")


def display_questions(text: str) -> tuple[str, list[tuple[str, str]]]:
    r"""Sub-questions lettered with `\text{x)}` inside display math.

    The last spelling of the letter this book uses, and the one that kept two
    items recording `has_stated_question: False` while the problem states both:
    "Dire se i seguenti sistemi hanno $\infty^2$ soluzioni, giustificando la
    risposta", followed by two systems in one `eqnarray*` marked `\text{a) }`
    and `\text{b) }`.

    Deliberately narrow, on the same standard as :func:`trailing_questions`: the
    markers must be at least two, distinct, and run `a`, `b`, `c`, ... from the
    start. A lone `\text{a)}` inside a formula is not a list, and inventing a
    sub-question for it would be the mirror of the defect this fixes.

    Measured before it was written: of the book's 100 problems, none that states
    an `\item` list also carries a `\text{x)}` marker, so this can never split a
    problem that is already split.
    """
    marks = list(_DISPLAY_QUESTION.finditer(text))
    letters = [mark.group(1) for mark in marks]
    if len(letters) < 2 or letters != [chr(ord("a") + i) for i in range(len(letters))]:
        return text.strip(), []
    return _split_on_markers(text, marks)


def _read_list_inside(problem: ExtractedUnit, stream: str) -> tuple[str, list[tuple[str, str]]]:
    return sub_questions(problem.text)


def _read_list_after(problem: ExtractedUnit, stream: str) -> tuple[str, list[tuple[str, str]]]:
    """The setup stays the whole problem: the list the author wrote is outside it."""
    if not stream:
        return problem.text.strip(), []
    return problem.text.strip(), trailing_questions(stream, problem)


def _read_display_markers(problem: ExtractedUnit, stream: str) -> tuple[str, list[tuple[str, str]]]:
    return display_questions(problem.text)


#: Every spelling the author uses for a sub-question letter, in the order they
#: are tried. The first that yields anything wins, so the `\item` list always
#: takes precedence and a stray marker can never re-split a problem already
#: split.
#:
#: **One table, two readers.** `pair` walks it and `report_build` counts by the
#: same names, because the dispatch order used to be written twice --- once as a
#: chain of `if not questions`, once as the same chain with negated guards --- and
#: a spelling added to one and forgotten in the other yields a report that
#: silently under-counts. That is the very failure this family of fixes is about:
#: an artefact implying the book is uniform where it is not.
#:
#: Adding a fourth entry here is the whole change needed to read a fourth
#: spelling. `TestNoSpellingOfTheLetterIsUnread` fails until it is added.
QUESTION_SPELLINGS: tuple[tuple[str, Callable[[ExtractedUnit, str], SplitProblem]], ...] = (
    (r"an \item list inside the environment", _read_list_inside),
    (r"a list written after \end{problem}", _read_list_after),
    (r"\text{x)} markers inside display math", _read_display_markers),
)


def read_sub_questions(problem: ExtractedUnit, stream: str) -> tuple[str, SplitProblem]:
    """Split a problem by the first spelling of the letter that yields anything.

    Returns the spelling's name alongside the split, so a caller can report which
    one fired without repeating the order this table fixes.
    """
    for name, reader in QUESTION_SPELLINGS:
        setup, questions = reader(problem, stream)
        if questions:
            return name, (setup, questions)
    return "", (problem.text.strip(), [])


def pair(
    units: Sequence[ExtractedUnit], stream: str = ""
) -> tuple[list[Pairing], list[dict[str, object]]]:
    """Group by problem, read the sub-questions out of it, key the solutions.

    `exercise` environments are **not** sub-questions and take no part in this:
    the book never solves them (0 of 476 is followed by a worked solution), so
    pairing one with a solution states a question the solution does not answer.
    That is what this function used to do; `main` counts them so that leaving
    them out is visible.

    Returns the pairings and the **unpaired solutions**, which are reported
    rather than dropped: a builder that silently discarded a solution whose
    letter no problem states would shrink the evaluation set for a reason nobody
    could see.

    That count is **0** today. It was 6, then 2, and each fall was a spelling of
    the author's letter added to `QUESTION_SPELLINGS` --- never a change to the
    book. The mechanism therefore has no live case, and what keeps it honest is
    `test_a_letter_past_the_stated_questions_is_reported_not_dropped`, which
    plants one.
    """
    problems = [u for u in units if u.role is StructuralRole.PROBLEM_STATEMENT]
    starts = [u.char_start for u in problems]

    def group_of(unit: ExtractedUnit) -> int:
        return bisect.bisect_right(starts, unit.char_start) - 1

    solutions: dict[int, list[ExtractedUnit]] = {}
    for unit in units:
        index = group_of(unit)
        if index < 0:
            continue
        if unit.role is StructuralRole.WORKED_SOLUTION:
            solutions.setdefault(index, []).append(unit)

    pairings: list[Pairing] = []
    unpaired: list[dict[str, object]] = []
    for index, problem in enumerate(problems):
        _, (setup, questions) = read_sub_questions(problem, stream)
        by_letter: dict[str, list[ExtractedUnit]] = {}
        for solution in solutions.get(index, []):
            letter = letter_of(solution)
            if letter is None:  # pragma: no cover - none observed in the source
                unpaired.append(
                    {"problem": index + 1, "reason": "no letter marker", "letter": None}
                )
                continue
            by_letter.setdefault(letter, []).append(solution)

        for letter, question in questions:
            pairings.append(
                Pairing(index, letter, problem, setup, question, tuple(by_letter.pop(letter, ())))
            )
        # Whatever letter is left answers a sub-question this problem does not
        # state. Recorded, not discarded.
        for letter, orphans in sorted(by_letter.items()):
            unpaired.append(
                {
                    "problem": index + 1,
                    "letter": letter,
                    "reason": f"letter beyond the {len(questions)} sub-question(s) stated",
                    "n_solutions": len(orphans),
                }
            )
            pairings.append(Pairing(index, letter, problem, setup, None, tuple(orphans)))
    return pairings, unpaired


def slugify(text: str) -> str:
    stripped = unicodedata.normalize("NFKD", text)
    ascii_only = "".join(c for c in stripped if not unicodedata.combining(c))
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", ascii_only.lower())).strip("_")


#: The curation file this script reads the stratification from. Kept beside
#: `items.yaml` rather than inside it because `items.yaml` is generated: a value
#: hand-written into a generated file is a value the next rebuild deletes.
STRATA_FILENAME = "strata.yaml"


class Curation(NamedTuple):
    """What a person decided about these items, read from `strata.yaml`.

    Empty when the file is absent, which is how the set shipped before the file
    existed: every stratum null and the loader refusing the whole set.
    """

    strata: Mapping[str, VerifiabilityStratum]
    validated_by: str | None
    validated_on: str | None


EMPTY_CURATION = Curation(strata={}, validated_by=None, validated_on=None)


def read_curation(path: Path, item_ids: Sequence[str]) -> Curation:
    """Read `item_id -> stratum` and the signature, refusing anything ambiguous.

    Three refusals, each for a way a stratification can silently stop describing
    the set it names:

    * an **unknown item id** --- a renamed or dropped item leaves an orphan
      entry, and skipping it would let the file claim a coverage it lost;
    * an **unknown stratum value** --- a typo that defaulted would put items in a
      partition nobody chose (the same refusal `evaluation/strata.py` makes);
    * a **signature over an incomplete set** --- signing means "I went through
      these items", so a signed file missing one is refused rather than
      completed with nulls. Unsigned and incomplete is fine: that is a draft in
      progress, and the loader refuses the result anyway.
    """
    if not path.is_file():
        return EMPTY_CURATION
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"{path} should hold a mapping")

    entries = payload.get("strata") or {}
    if not isinstance(entries, Mapping):
        raise ValueError(f"{path}: `strata` should be a mapping of item_id to stratum")

    known = set(item_ids)
    unknown = sorted(str(k) for k in entries if str(k) not in known)
    if unknown:
        shown = ", ".join(unknown[:5])
        suffix = f" (and {len(unknown) - 5} more)" if len(unknown) > 5 else ""
        raise ValueError(
            f"{path}: {len(unknown)} entr(ies) name an item this build does not "
            f"produce: {shown}{suffix}. The stratification and the source have "
            "drifted apart; reconcile them rather than dropping the entries."
        )

    strata: dict[str, VerifiabilityStratum] = {}
    for item_id, value in entries.items():
        try:
            strata[str(item_id)] = VerifiabilityStratum(value)
        except ValueError as exc:
            allowed = ", ".join(s.value for s in VerifiabilityStratum)
            raise ValueError(
                f"{path}: item {item_id!r} names an unknown stratum {value!r}; "
                f"expected one of {allowed}"
            ) from exc

    validated_by = payload.get("validated_by") or None
    validated_on = payload.get("validated_on") or None
    if validated_by and validated_on:
        missing = sorted(item_id for item_id in item_ids if item_id not in strata)
        if missing:
            shown = ", ".join(missing[:5])
            suffix = f" (and {len(missing) - 5} more)" if len(missing) > 5 else ""
            raise ValueError(
                f"{path} is signed but {len(missing)} item(s) carry no stratum: "
                f"{shown}{suffix}. A signature says a person went through the set, "
                "so a signed file that stratifies part of it must not be adopted."
            )
    return Curation(
        strata=strata,
        validated_by=str(validated_by) if validated_by else None,
        validated_on=str(validated_on) if validated_on else None,
    )


def _report_strata(curation: Curation, path: Path, n_items: int) -> None:
    """Say what the stratification covers, and whether it counts yet.

    Printed rather than inferred from the file: "0 of 312" and "312 of 312 but
    unsigned" are different states with the same consequence, and a run that
    reported only the consequence would hide which one it is in.
    """
    if not curation.strata:
        print(
            f"\nstratum is null on every item: no curation at {path}. "
            "It is a decision a person makes (2.7.3, D1).",
            file=sys.stderr,
        )
        return
    counts = Counter(stratum.value for stratum in curation.strata.values())
    spread = ", ".join(f"{n} {name}" for name, n in sorted(counts.items()))
    print(f"\n{len(curation.strata)}/{n_items} items stratified from {path}", file=sys.stderr)
    print(f"  {spread}", file=sys.stderr)
    if curation.validated_by and curation.validated_on:
        print(f"  signed by {curation.validated_by} on {curation.validated_on}", file=sys.stderr)
    else:
        print(
            "  UNSIGNED: `evaluation/gal_evalset.py` still refuses this set. "
            "A stratum nobody signed is a proposal, not a curation.",
            file=sys.stderr,
        )


HEADER = """\
# GAL evaluation set --- DRAFT, derived from the exercise book's markup.
#
# GENERATED by scripts/build_gal_evalset.py. Re-running overwrites this file.
#
# WHAT IS DERIVED AND WHAT IS NOT
# Everything below is read from the source: the grouping (a `problem` and the
# solutions before the next one), the sub-questions (the `\\item[a)]` list the
# problem states), the letter that keys a solution to one of them (the author
# wrote it on both sides), and the labels each solution cites.
#
# An item is a SUB-QUESTION of a problem, not an `exercise` environment. Those
# are the book's supplementary exercises, which it never solves, and they are
# excluded --- the run prints how many. Until 2026-08-17 this file was built
# the other way and every item stated a question its solution did not answer.
#
# `stratum` is NOT derived. Section 2.7.3 makes the verifiability stratum a
# property of the item fixed at curation, and D1 depends on that partition not
# shifting between runs --- so guessing it from surface cues would put an
# inference inside the thing that decides how correctness gets reported.
# `evaluation/gal_evalset.py` refuses to load an item without one.
#
# It is an INPUT instead, the way `evaluation/strata.py` makes it one for the two
# external benchmarks: `eval_sets/gal/strata.yaml` is keyed by `item_id` and this
# file copies what it says. Absent that file, every stratum here is null.
#
# `validated_by` and `validated_on` below are COPIED from `strata.yaml` too.
# Editing them here does nothing: a rebuild overwrites them, and the test that
# compares a rebuild byte for byte would fail. Sign the curation file.
#
# `invoked_labels` are the BOOK's label names (`teor 6`, `algo 9`), not checklist
# ids. They are the author's own statement of which result a solution uses, which
# is why they are worth having; mapping a label to a checklist entry is separate
# work that has not been done, so they are not called `syllabus_refs`.
#
# NO TEXT LIVES HERE. Problem and solution text is written to
# eval_sets/gal/problems/ and solutions/, which .gitignore covers.
"""


def label_to_checklist_id(stream: str) -> tuple[dict[str, str], list[str]]:
    """Map each result's `\\label` to the checklist id of its indexed name.

    This is the bridge that turns a citation into a syllabus reference. Both
    halves are the author's: the label is the handle she attached, the index
    entry is the name she gave it, and they sit inside the same environment ---
    so nothing is inferred. Matching them by proximity instead pairs `teor 6`
    with a neighbouring `Definizione` entry, which is wrong in a way that looks
    right.

    Returns the mapping and the labels that could not be mapped, which are
    reported rather than dropped: an unmapped label is a citation that will not
    resolve, and a silent gap is indistinguishable from a citation nobody made.
    """
    resolved, without_index = labelled_results(stream)
    mapping: dict[str, str] = {}
    unmapped = list(without_index)
    for result in resolved:
        identifier = checklist_id(result.category, result.name)
        if identifier is None:
            unmapped.append(result.label)
            continue
        mapping[result.label] = identifier
    return mapping, unmapped


def topic_at(chapters: Sequence[tuple[int, str]], offset: int) -> str:
    slug = ""
    for start, name in chapters:
        if start > offset:
            break
        slug = name
    return slug or "unknown"


def to_yaml(
    pairings: Sequence[Pairing],
    *,
    source_sha: str,
    chapters: Sequence[tuple[int, str]],
    label_ids: Mapping[str, str],
    curation: Curation,
) -> str:
    def scalar(value: str | None) -> str:
        return "null" if value is None else repr(value)

    lines = [
        HEADER,
        "version: 1",
        f"source_document: {DOCUMENT_ID}",
        f"source_sha256: {source_sha}",
        "",
        f"# Copied from {STRATA_FILENAME}. Editing them here has no effect.",
        f"validated_by: {scalar(curation.validated_by)}",
        f"validated_on: {scalar(curation.validated_on)}",
        "",
        "items:",
    ]
    for pairing in pairings:
        lines.append(f"  - item_id: {pairing.item_id}")
        lines.append(f"    problem_index: {pairing.problem_index + 1}")
        lines.append(f"    letter: {pairing.letter}")
        lines.append(f"    topic: {topic_at(chapters, pairing.problem.char_start)}")
        stratum = curation.strata.get(pairing.item_id)
        lines.append(f"    stratum: {'null' if stratum is None else stratum.value}")
        lines.append(f"    has_stated_question: {pairing.question is not None}")
        lines.append(f"    n_solutions: {len(pairing.solutions)}")
        labels = sorted({label for s in pairing.solutions for label in invoked_labels(s)})
        if labels:
            lines.append("    invoked_labels:")
            lines += [f"      - {label!r}" for label in labels]
            refs = sorted({label_ids[label] for label in labels if label in label_ids})
            if refs:
                lines.append("    syllabus_refs:")
                lines += [f"      - {ref}" for ref in refs]
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--eval-dir", type=Path, default=Path("eval_sets/gal"))
    parser.add_argument(
        "--strata",
        type=Path,
        default=None,
        help=f"curation file to read strata from (default: <eval-dir>/{STRATA_FILENAME})",
    )
    parser.add_argument("--report", action="store_true")
    return parser


def write_text_files(pairings: Sequence[Pairing], eval_dir: Path) -> tuple[int, int]:
    """Problem and solution text to the gitignored side, and the stale files gone.

    Through `write_text_guarded` rather than by convention: this text is derived
    from the book, and the guard is what keeps it off the versioned side (D47).

    Pruning is not tidiness. A rebuild that produces fewer items than the last
    one leaves the surplus on disk, and a reader who opens the directory meets
    question text from a build that has since been invalidated --- which is
    exactly what happened when the pairing was corrected: 493 files, 312 items,
    181 of them stale and wrong. Scoped to the two directories this script owns
    and to the extension it writes.
    """
    problems_dir = eval_dir / "problems"
    solutions_dir = eval_dir / "solutions"
    problems_dir.mkdir(parents=True, exist_ok=True)
    solutions_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    for pairing in pairings:
        parts = [pairing.setup]
        if pairing.question is not None:
            parts.append(pairing.question)
        write_text_guarded(
            problems_dir / f"{pairing.item_id}.tex",
            "\n\n".join(parts),
            corpus_derived=True,
            encoding="utf-8",
        )
        if pairing.solutions:
            write_text_guarded(
                solutions_dir / f"{pairing.item_id}.tex",
                "\n\n".join(s.text for s in pairing.solutions),
                corpus_derived=True,
                encoding="utf-8",
            )
        written += 1

    kept = {p.item_id for p in pairings}
    pruned = 0
    for directory in (problems_dir, solutions_dir):
        for path in sorted(directory.glob("*.tex")):
            if path.stem not in kept or (
                directory is solutions_dir and not _solutions_of(pairings, path.stem)
            ):
                path.unlink()
                pruned += 1
    return written, pruned


def dangling_references(label_ids: Mapping[str, str]) -> str | None:
    """The sentence refusing the build, or ``None``.

    A ref that names no checklist entry is worse than no ref: it looks like a
    citation and matches nothing. Checked before the file exists, so a drift
    between the harvest and this builder cannot reach an evaluation set.
    """
    from linalg_rag.evaluation.syllabus import load_checklist

    checklist_path = Path("eval_sets/syllabus/checklist.yaml")
    if not checklist_path.is_file():
        return None
    known = {e.id for e in load_checklist(checklist_path, allow_provisional=True).entries}
    dangling = sorted(set(label_ids.values()) - known)
    if not dangling:
        return None
    return (
        f"refusing to write: {len(dangling)} reference(s) name no checklist entry, "
        f"e.g. {dangling[:5]}. Re-run scripts/harvest_syllabus_draft.py, or the two "
        "have drifted apart."
    )


def report_build(
    pairings: Sequence[Pairing],
    units: Sequence[ExtractedUnit],
    stream: str,
    label_ids: Mapping[str, str],
    unmapped_labels: Sequence[str],
    unpaired: Sequence[Mapping[str, Any]],
    *,
    target: Path,
    written: int,
    pruned: int,
    verbose: bool,
) -> None:
    """Everything the build says about itself, including what it left out."""
    print(f"wrote {len(pairings)} items to {target} ({written} problem files)", file=sys.stderr)
    print(
        f"  {sum(1 for p in pairings if p.solutions)} carry at least one worked solution",
        file=sys.stderr,
    )
    _report_structure(pairings, units, stream, pruned=pruned)
    _report_labels(pairings, label_ids, unmapped_labels)
    _report_unpaired(pairings, unpaired, verbose=verbose)


def spellings_read(problems: Sequence[ExtractedUnit], stream: str) -> Counter[str]:
    """How many problems each spelling of the letter accounted for.

    Counted off :data:`QUESTION_SPELLINGS` rather than by repeating its order,
    which is the whole reason that table exists: the chain used to be written
    twice and a spelling added to one copy and not the other gives a report that
    under-counts without saying so.
    """
    return Counter(name for problem in problems if (name := read_sub_questions(problem, stream)[0]))


def _report_structure(
    pairings: Sequence[Pairing],
    units: Sequence[ExtractedUnit],
    stream: str,
    *,
    pruned: int,
) -> None:
    """What the book's structure turned out to be, and what was left out of it.

    `exercise` environments are the book's supplementary, unsolved exercises; an
    earlier version of this script took them for the sub-questions and every item
    stated the wrong question. Printing the number keeps the exclusion a decision
    on the record rather than something a reader has to notice is missing.

    The spellings are broken out rather than summed, because a report saying only
    "100 of 100" implies the book is uniform --- and that implication is what let
    two items claim the source was silent for a fortnight.
    """
    problems = [u for u in units if u.role is StructuralRole.PROBLEM_STATEMENT]
    read = spellings_read(problems, stream)
    print(
        f"  read from {sum(read.values())} of {len(problems)} problems that letter "
        "their sub-questions",
        file=sys.stderr,
    )
    for name, _ in QUESTION_SPELLINGS:
        print(f"    {read[name]:3d} via {name}", file=sys.stderr)
    print(
        f"  {sum(1 for u in units if u.role is StructuralRole.EXERCISE)} `exercise` "
        "environments excluded: the book never solves them",
        file=sys.stderr,
    )
    if pruned:
        print(f"  {pruned} stale text file(s) removed: they belong to no item", file=sys.stderr)
    print(
        f"  {sum(1 for p in pairings if p.question is None)} have no stated sub-question",
        file=sys.stderr,
    )


def _report_labels(
    pairings: Sequence[Pairing],
    label_ids: Mapping[str, str],
    unmapped_labels: Sequence[str],
) -> None:
    """How the solutions' citations resolved, three ways.

    Three-way, because a flat "231 of 385" reads as a 40% failure and is not one.
    Most unresolved citations point at a displayed formula or at another exercise
    --- `\\ref{A1}` is a matrix, not a theorem --- and those *cannot* resolve to a
    checklist entry, which is correct rather than missing. The only real gap is a
    label on a result the author did not index.
    """
    cited = {label for p in pairings for s in p.solutions for label in invoked_labels(s)}
    resolved = {label for label in cited if label in label_ids}
    missing_index = cited & set(unmapped_labels)
    not_a_result = cited - resolved - missing_index
    print(
        f"  {len(resolved)}/{len(cited)} cited labels resolve to a checklist entry",
        file=sys.stderr,
    )
    print(
        f"    {len(not_a_result)} cite a formula or another exercise, not a result "
        "(cannot resolve, and should not)",
        file=sys.stderr,
    )
    print(
        f"    {len(missing_index)} label a result the source does not index (the only real gap)",
        file=sys.stderr,
    )


def _report_unpaired(
    pairings: Sequence[Pairing],
    unpaired: Sequence[Mapping[str, Any]],
    *,
    verbose: bool,
) -> None:
    """Solutions answering a letter no problem states --- none, in this book.

    Kept printing anyway: the count reached 0 only after three spellings of the
    letter were learned, and it is the number that would rise first if a fourth
    went unread.
    """
    if not unpaired:
        return
    print(
        f"  {len(unpaired)} solution group(s) not matched to a stated question:",
        file=sys.stderr,
    )
    if verbose:
        for row in unpaired:
            print(
                f"    problem {row['problem']} letter {row['letter']}: {row['reason']}",
                file=sys.stderr,
            )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    source = args.data_dir / "raw" / EXERCISE_BOOK
    if not source.is_file():
        print(f"no exercise book at {source}", file=sys.stderr)
        return 2

    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    stream, units = read_units(source)
    chapters = chapter_slugs(stream)
    label_ids, unmapped_labels = label_to_checklist_id(stream)
    pairings, unpaired = pair(units, stream)

    written, pruned = write_text_files(pairings, args.eval_dir)

    refusal = dangling_references(label_ids)
    if refusal is not None:
        print(refusal, file=sys.stderr)
        return 1

    strata_path = args.strata if args.strata is not None else args.eval_dir / STRATA_FILENAME
    try:
        curation = read_curation(strata_path, [p.item_id for p in pairings])
    except ValueError as exc:
        print(f"refusing to write: {exc}", file=sys.stderr)
        return 1

    target = args.eval_dir / "items.yaml"
    target.write_text(
        to_yaml(
            pairings,
            source_sha=source_sha,
            chapters=chapters,
            label_ids=label_ids,
            curation=curation,
        ),
        encoding="utf-8",
    )

    report_build(
        pairings,
        units,
        stream,
        label_ids,
        unmapped_labels,
        unpaired,
        target=target,
        written=written,
        pruned=pruned,
        verbose=args.report,
    )
    _report_strata(curation, strata_path, len(pairings))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
