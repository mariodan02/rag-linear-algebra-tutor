#!/usr/bin/env python3
"""Derive a *provisional* syllabus checklist from the GAL exercise book's index.

    python scripts/harvest_syllabus_draft.py --data-dir data \
        --out eval_sets/syllabus/checklist.yaml

**Read this before using the output.** Syllabus conformity is defined against
what the course teaches, and a textbook covers more than any single delivery of
it (see the module docstring of ``evaluation/syllabus.py``). A list harvested
from the corpus therefore measures the *book*, not the *curriculum*, and using
it as though it were validated would make the metric answer a question nobody
asked. That is why the file this writes carries ``provenance: corpus_derived``
and leaves ``validated_by`` unset, and why ``load_checklist`` refuses it unless
the caller passes ``allow_provisional=True``. The draft exists to be corrected
by the instructor, not to stand in for her.

**Why the index rather than the chapter headings.** The exercise book carries an
authored ``\\index`` whose entries are already classified by the author into
``Teorema`` / ``Proposizione`` / ``Definizione`` / ``Algoritmo`` / ``Corollario``
/ ``Lemma``. That classification is a fact about the source, in the same sense
that ``LatexExtractor`` reads a role from an environment name instead of
guessing it from layout. Chapter headings would have given topics only, and the
kind of each result --- which is what an out-of-syllabus *invocation* is
detected against --- would have been my inference.

**What is written, and why it is not corpus material.** Only the index labels:
names of results and procedures ("Teorema di Cramer", "Regola di Sarrus",
"Distanza di due rette sghembe - Metodo 1"). No statement, no proof, no exercise
text, no worked solution. Names of mathematical results are terms of art rather
than authored expression, which is the same reason ``data/MANIFEST.md`` may
record a title. The distinction is *enforced*, not merely intended:
:func:`_reject_if_not_a_label` drops any entry that carries mathematics, a LaTeX
environment, or more prose than a label can hold --- so a future index entry
that quoted a statement could not silently reach a versioned file.

**The theory book is not harvested, and the check on it reaches only part of
it.** ``algebra-lineare-2ndEditionVF.tex`` carries no ``\\index`` at all, so the
method above does not apply to it, and its ``definition`` and ``proposition``
environments are *anonymous*: the name of the result sits inside the prose that
states it. Only ``theorem`` blocks carry a parenthesised name.
``--report-coverage`` therefore cross-checks those, prints any the harvest
misses, **and prints how many stated results it could not look at** --- so the
check is not read as having covered the book. What is missing in consequence is
whole topics the exercise book does not index, its opening chapter on algebraic
structures above all; that is for the instructor to add, and the checklist header
says so.
"""

from __future__ import annotations

import argparse
import re
import sys
import unicodedata
from pathlib import Path
from typing import NamedTuple

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from linalg_rag.evaluation.syllabus import KIND_OF_CATEGORY, SyllabusKind
from linalg_rag.ingestion.latex_index import (
    command_groups,
    delatex,
    index_entries,
    read_source,
    slugify,
)
from linalg_rag.safety import write_text_guarded

EXERCISE_BOOK = "LibroEse2011_ISBNCorretto_VF.tex"
THEORY_BOOK = "algebra-lineare-2ndEditionVF.tex"

#: An index label is short and prose-only. Anything longer is likelier to be a
#: statement that leaked into the index than a name, and a statement must not
#: reach a versioned file. Chosen from the observed maximum in the source, with
#: headroom; a future entry that exceeded it would be reported, not truncated.
MAX_LABEL_CHARACTERS = 140

_CHAPTER = re.compile(r"\\chapter\{")


class Harvested(NamedTuple):
    """One index entry, before it becomes a checklist entry."""

    kind: SyllabusKind
    name: str
    topic: str


def _reject_if_not_a_label(raw: str, decoded: str) -> None:
    """Refuse anything that is not a bare name.

    The corpus rule is enforced here rather than trusted. An index entry that
    carried mathematics or a LaTeX environment would be quoted material, and
    this script writes to a versioned path.

    Checked against the **raw** label, not the decoded one: :func:`delatex`
    strips unknown commands, so by the time it has run a ``\\begin{equation}``
    has already become the expression it wrapped and there is nothing left to
    recognise. Length is checked on both --- raw for what the source holds,
    decoded for what would be written.
    """
    if "$" in raw or "\\begin" in raw:
        raise ValueError(f"index label carries mathematics, refusing to write it: {raw!r}")
    for text in (raw, decoded):
        if len(text) > MAX_LABEL_CHARACTERS:
            raise ValueError(
                f"index label is {len(text)} characters, over the {MAX_LABEL_CHARACTERS} "
                f"a name should need: {text[:60]!r}... "
                "Check whether the source now puts statements in the index."
            )


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    return unicodedata.normalize(
        "NFC", "".join(c for c in decomposed if not unicodedata.combining(c))
    )


def _apostrophe_accents(text: str) -> str:
    """The ASCII spelling Italian uses when an accent is not available.

    Word-final only --- "molteplicita'", "perche'" --- which is where the
    convention actually applies. Applying it mid-word would manufacture
    spellings nobody types and dilute the list with noise.
    """

    def replace(match: re.Match[str]) -> str:
        return _strip_accents(match.group(1)) + "'"

    return re.sub(r"([\u00e0-\u00ff])(?![^\W\d_])", replace, text)


def typographic_variants(name: str) -> set[str]:
    """Spellings of the same name that differ only by what a keyboard emits.

    Dashes, accents, apostrophes. These are the aliases that can be generated
    without knowing anything about the course --- which is why they are computed
    rather than listed, and why they are also applied to every alias from the
    other three tiers.
    """
    dashed = {name, name.replace("\u2013", "-"), name.replace("-", "\u2013")}
    forms = {f for form in dashed for f in (form, _strip_accents(form), _apostrophe_accents(form))}
    return forms | {form.replace("'", "\u2019") for form in forms}


#: A trailing disambiguator the author added to tell two entries apart. Stripping
#: it recovers the name a solution actually writes: nobody says "distanza di due
#: rette sghembe - Metodo 2", they say "distanza di due rette sghembe".
_DISAMBIGUATOR = re.compile(
    r"^(.*?)\s*[-\u2013]\s*(?:Metodo\s+\d+.*|parte\s+.*|\d+)$", re.IGNORECASE
)


def structural_variants(name: str, kind: SyllabusKind) -> set[str]:
    """Spellings derivable from the name itself, by a stated rule.

    Two rules, each narrow enough to state:

    * a **single-word theorem name** in this index is an eponym (Cramer,
      Laplace, Gram-Schmidt), and the form a solution writes is "Teorema di X".
      Restricted to one word on purpose: "Teorema di Somma diretta" is what the
      unrestricted rule produces;
    * a **trailing disambiguator** is the author's, not the course's.
    """
    out: set[str] = set()
    if kind is SyllabusKind.THEOREM and len(name.split()) == 1 and name[:1].isupper():
        out.add(f"Teorema di {name}")
    if (match := _DISAMBIGUATOR.match(name)) is not None and len(match.group(1).split()) >= 2:
        out.add(match.group(1))
    return out


def cross_book_names(entries: list[Harvested], theory_names: list[str]) -> dict[str, set[str]]:
    """Names the *theory* book gives to results the exercise book's index names.

    Not invention: a second document in the corpus calling the same theorem
    something else is evidence about how the course speaks, which is exactly
    what an alias is for.

    Matched strictly --- equal slugs, or the theory name is a whole-word suffix
    of the harvested one ("Spettrale" of "Teorema spettrale"). The loose
    containment used by :func:`_covers` is fine for printing a line a human will
    read, and wrong here: a false match attaches one theorem's name to another,
    and the metric would then score an invocation of the second as an invocation
    of the first.
    """
    found: dict[str, set[str]] = {}
    for theory in theory_names:
        wanted = slugify(theory)
        if len(wanted) < 5:
            continue
        for entry in entries:
            harvested = slugify(entry.name)
            if harvested == wanted or harvested.endswith("_" + wanted):
                found.setdefault(entry_id(entry), set()).add(theory)
    return found


def entry_id(entry: Harvested) -> str:
    """The checklist id. Includes the kind: "Gram-Schmidt" is both a theorem
    (a euclidean space has an orthonormal basis) and a method (how to build
    one), and they are genuinely different things to invoke.

    Delegates to `checklist_id` so that the builder resolving a citation *into*
    the checklist derives the same string. Two implementations would simply not
    match, and a reference that resolves to nothing looks exactly like a result
    nobody cited."""
    return f"{entry.kind.value}_{slugify(entry.name)}"


def _match_key(text: str) -> str:
    """How :meth:`SyllabusEntry.matches` will compare this string.

    Kept identical to `evaluation.syllabus._normalise` on purpose: two aliases
    that differ only in what this collapses are one alias to the matcher, and
    emitting both would pad the list with entries that can never fire
    separately --- noise in the file the instructor has to read.
    """
    return " ".join(text.split()).casefold()


def aliases_for(name: str, kind: SyllabusKind, extra: set[str]) -> list[str]:
    """Every spelling of ``name``, from all four tiers, closed under typography.

    ``extra`` carries the two tiers that cannot be derived from the name ---
    cross-book names and the hand-written synonyms --- and they get the same
    typographic closure, so "teorema di compatibilita'" comes for free once
    "teorema di compatibilita" is listed once.

    Deduplicated the way the matcher sees them, which also drops any alias that
    merely re-cases the name.
    """
    derived = structural_variants(name, kind) | extra
    spellings = {form for text in {name} | derived for form in typographic_variants(text)}
    distinct: dict[str, str] = {}
    for spelling in sorted(spellings):
        distinct.setdefault(_match_key(spelling), spelling)
    distinct.pop(_match_key(name), None)
    return sorted(distinct.values())


def harvest(text: str) -> list[Harvested]:
    """Every classified index entry, tagged with the chapter it appears in."""
    chapters: list[tuple[int, str]] = [
        (offset, delatex(body)) for body, offset in command_groups(text, _CHAPTER)
    ]

    def topic_at(offset: int) -> str:
        title = ""
        for start, name in chapters:
            if start > offset:
                break
            title = name
        slug: str = slugify(title)
        return slug

    seen: set[tuple[SyllabusKind, str]] = set()
    harvested: list[Harvested] = []
    for entry in index_entries(text):
        kind = KIND_OF_CATEGORY.get(entry.category)
        if kind is None:
            continue
        _reject_if_not_a_label(entry.raw, entry.name)
        if (kind, entry.name) in seen:
            continue
        seen.add((kind, entry.name))
        harvested.append(Harvested(kind=kind, name=entry.name, topic=topic_at(entry.offset)))
    return harvested


def theory_book_theorems(text: str) -> list[str]:
    """The parenthesised names of the theory book's ``theorem`` environments.

    Used only to check the harvest for gaps. These are not written out: they are
    a second, less structured source, and mixing the two would produce
    near-duplicate entries that nobody could tell apart from real distinctions.
    """
    names = []
    for block in re.findall(r"\\begin\{theorem\}(.*?)\\end\{theorem\}", text, re.DOTALL):
        if (match := re.match(r"\s*\((.*?)\)", block, re.DOTALL)) is not None:
            names.append(delatex(match.group(1)))
    return names


#: The theory book's stated results. `remark` and `example` are left out: an
#: example is not a result a solution invokes by name.
THEORY_RESULT_ENVIRONMENTS = ("theorem", "proposition", "lemma", "definition")


def theory_book_reach(text: str) -> tuple[int, int]:
    """How many results the theory book states, and how many of those it names.

    Returned together because the second number bounds what the coverage check
    can see. `theory_book_theorems` compares *names*, so a result the book
    states without naming --- which is most of them --- is not checked, not
    checked and found present. Reporting the gap keeps the check from reading
    as though it had covered the book.
    """
    stated = named = 0
    for environment in THEORY_RESULT_ENVIRONMENTS:
        pattern = rf"\\begin\{{{environment}\}}(.*?)\\end\{{{environment}\}}"
        for block in re.findall(pattern, text, re.DOTALL):
            stated += 1
            named += re.match(r"\s*\(", block) is not None
    return stated, named


def _covers(entries: list[Harvested], theorem: str) -> bool:
    """Whether the harvest already names ``theorem``, under any spelling.

    Substring containment in either direction, because the two books name the
    same result differently ("Spettrale" against "Teorema spettrale"). Loose on
    purpose: this decides only whether to *report* a gap for a human to look at.
    """
    wanted = slugify(theorem)
    return any(wanted in slugify(e.name) or slugify(e.name) in wanted for e in entries)


def load_manual_entries(path: Path, known: set[str]) -> list[Harvested]:
    """Read the hand-added checklist entries, refusing one the index already has (D74).

    These are results the course teaches and the book's `\\index` does not
    register --- a gap in the index, not in the syllabus. They live outside
    `checklist.yaml` for the same reason the fourth alias tier does: that file is
    generated, and a line written into it is a line the next rebuild deletes.

    A duplicate id raises rather than merging. If the index has started carrying
    a name that was added by hand, the hand-written copy is stale and its
    `aliases` may silently disagree with the harvested ones --- and the number
    that moves when they do is the violation count.
    """
    if not path.is_file():
        return []
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    added = [
        Harvested(
            kind=SyllabusKind(str(raw["kind"])),
            name=str(raw["name"]),
            topic=str(raw["topic"]),
        )
        for raw in (payload.get("entries") or [])
    ]
    for entry in added:
        # Same rule the harvested names pass: this script writes to a versioned
        # path, so a name carrying mathematics would be quoted corpus material.
        _reject_if_not_a_label(entry.name, entry.name)
    if clashing := sorted({entry_id(e) for e in added} & known):
        raise ValueError(
            f"{path} adds ids the harvest already produced: {clashing}. The index "
            "now carries them, so the hand-written copies are stale --- delete them "
            "here rather than letting two definitions of one entry coexist."
        )
    return added


def load_manual_aliases(path: Path, known: set[str]) -> dict[str, set[str]]:
    """Read the hand-written synonyms, refusing ones that name no entry.

    An id that matches nothing is almost always a rename upstream, and the
    silent behaviour --- dropping the aliases --- is the bad one: the entry
    keeps only its mechanical spellings, matching gets worse, and the number
    that moves is the violation count. So it raises.
    """
    if not path.is_file():
        return {}
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    aliases = payload.get("aliases") or {}
    if unknown := sorted(set(aliases) - known):
        raise ValueError(
            f"{path} lists aliases for ids that are not in the harvest: {unknown}. "
            "Either the index changed or an id was renamed; fix the mapping rather "
            "than letting the aliases be dropped."
        )
    return {entry_id: set(names) for entry_id, names in aliases.items()}


def load_validation(path: Path) -> dict[str, object] | None:
    """The curation file that says who vouched for these entries (D74, D26).

    Absent, the checklist ships `corpus_derived` and `load_checklist` refuses it.
    Present, its fields are stamped into the generated file --- **stamped, not
    written by hand**, because `checklist.yaml` is generated and a line typed
    into it is a line the next rebuild deletes. `eval_sets/gal/strata.yaml`
    stands in the same relation to `items.yaml` (D49).
    """
    if not path.is_file():
        return None
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    for field in ("provenance", "validated_by", "validated_on", "basis"):
        if not payload.get(field):
            raise ValueError(
                f"{path} declares no {field!r}. A validation that does not say who "
                "vouched, when, and on what argument is not a validation --- and "
                "`basis` is the field D26 makes non-optional, because a conformity "
                "figure means something different under each answer."
            )
    return dict(payload)


def to_yaml(
    entries: list[Harvested],
    *,
    course: str,
    provenance_note: str,
    extra: dict[str, set[str]],
    validation: dict[str, object] | None = None,
) -> str:
    lines = [provenance_note, "", "version: 1", f"course: {course}"]
    if validation is None:
        lines += [
            "provenance: corpus_derived",
            "",
            "# Nobody has checked this against the syllabus, so it stays unset and",
            "# `load_checklist` refuses the file unless a caller explicitly asks for a",
            "# provisional one. These come from eval_sets/syllabus/validation.yaml,",
            "# which is a curation file: written here by hand they would be deleted",
            "# by the next rebuild.",
            "validated_by: null",
            "validated_on: null",
            "academic_year: null",
        ]
    else:
        lines += [
            f"provenance: {validation['provenance']}",
            "",
            "# From eval_sets/syllabus/validation.yaml, which carries the argument",
            "# the validation rests on. Read it before citing a conformity figure.",
            f"validated_by: {validation['validated_by']}",
            f"validated_on: '{validation['validated_on']}'",
            f"academic_year: {validation.get('academic_year') or 'null'}",
        ]
    lines += ["", "entries:"]
    for entry in sorted(entries, key=lambda e: (e.topic, e.kind.value, slugify(e.name))):
        identifier = entry_id(entry)
        lines.append(f"  - id: {identifier}")
        lines.append(f"    name: {entry.name!r}")
        lines.append(f"    kind: {entry.kind.value}")
        lines.append(f"    topic: {entry.topic}")
        aliases = aliases_for(entry.name, entry.kind, extra.get(identifier, set()))
        if aliases:
            lines.append("    aliases:")
            lines += [f"      - {alias!r}" for alias in aliases]
    return "\n".join(lines) + "\n"


def shared_aliases(entries: list[Harvested], extra: dict[str, set[str]]) -> dict[str, list[str]]:
    """Aliases that more than one entry answers to, so the count is visible.

    Mostly the stripped disambiguators: three "Distanza di due rette sghembe -
    Metodo n" entries all answer to the bare name. Harmless for the metric,
    which asks only whether the result is in the course, and ``find`` returns
    one of them; reported anyway, because an alias shared by two *unrelated*
    entries would be a genuine mis-merge and would otherwise be invisible.
    """
    owners: dict[str, list[str]] = {}
    for entry in entries:
        identifier = entry_id(entry)
        for alias in aliases_for(entry.name, entry.kind, extra.get(identifier, set())):
            owners.setdefault(_match_key(alias), []).append(identifier)
    return {alias: sorted(set(ids)) for alias, ids in owners.items() if len(set(ids)) > 1}


def header(validation: dict[str, object] | None) -> str:
    """The comment block at the top of the checklist, true of the file it heads.

    It used to be one constant, written while the file was a draft, and it kept
    saying PROVISIONAL and telling the instructor what to do after the file was
    signed (2026-09-07) --- a generated comment contradicting the generated
    `provenance` two screens below it. So the parts that depend on the signature
    are chosen by it, and the rest is shared.
    """
    if validation is None:
        status = STATUS_UNSIGNED
        closing = TODO_UNSIGNED
    else:
        status = STATUS_SIGNED.format(
            validated_by=validation["validated_by"], validated_on=validation["validated_on"]
        )
        closing = TODO_SIGNED
    return "\n".join((status, HEADER_BODY, closing, HEADER_TAIL))


STATUS_UNSIGNED = """\
# GAL syllabus checklist --- PROVISIONAL, derived from the corpus.
#
# GENERATED by scripts/harvest_syllabus_draft.py. Re-running it overwrites this
# file, so nothing is corrected here: corrections go in the curation files named
# below, which the script reads.
#
# WHAT IT IS NOT
# It is not the syllabus. It is every named result and procedure in the index of
# the GAL exercise book, which covers more than any single delivery of the
# course. Scoring syllabus conformity against it answers "is this in the book",
# not "is this in the course", and those differ exactly where the metric is
# interesting. `load_checklist` refuses this file unless the caller passes
# `allow_provisional=True`, and any result obtained that way has to say so.
#"""

STATUS_SIGNED = """\
# GAL syllabus checklist --- SIGNED by {validated_by} on {validated_on}.
#
# GENERATED by scripts/harvest_syllabus_draft.py. Re-running it overwrites this
# file, so nothing is corrected here: corrections go in the curation files named
# below, which the script reads. The signature is one of them ---
# eval_sets/syllabus/validation.yaml --- and is stamped into this file on every
# rebuild rather than typed into it.
#
# WHAT IT IS NOT
# It is not the syllabus. It is every named result and procedure in the index of
# the GAL exercise book, which covers more than any single delivery of the
# course. `load_checklist` accepts it because it is signed, and the signature
# rests on an argument --- the index was written for this course by the person
# who taught it --- whose limits are in the `basis` field of validation.yaml.
# Read that before citing a conformity figure scored against this list.
#"""

HEADER_BODY = """\
# WHERE THE ALIASES COME FROM
# A solution writes "Rouche-Capelli", "teorema di compatibilita" or "regola di
# Cramer", and a matcher that knows one spelling reports the others as
# out-of-syllabus --- a gap in this list, read as a finding about the system.
# So `aliases` is filled, from four tiers of decreasing certainty:
#
#   1. TYPOGRAPHIC   dashes, accents, apostrophes. Keyboard facts, computed.
#   2. STRUCTURAL    "Teorema di X" for single-word eponyms; the author's
#                    trailing "- Metodo n" / "- parte n" stripped off. Two
#                    stated rules, applied to the name itself.
#   3. CROSS-BOOK    the name the *theory* book gives the same theorem. Read
#                    from the corpus, matched on equal or whole-word-suffix
#                    slugs --- not the loose containment used for reporting.
#   4. HAND-WRITTEN  eval_sets/syllabus/aliases_manual.yaml. These are the only
#                    ones nobody read off a source, and they are kept in a
#                    separate file so they can be reviewed as one short list
#                    instead of hunted through the whole checklist. START THERE.
#
# The two errors are not symmetric. A missing alias inflates the violation count
# --- it makes the system look worse. A wrong alias marks something the course
# does not teach as in-syllabus --- it hides a real violation and makes the
# system look better. Tier 4 is where that second risk lives.
#
# WHAT IS MISSING, AND WHY IT COULD NOT BE HARVESTED
# Only the *exercise* book is read. The theory book has no index, and its
# `definition` and `proposition` environments are anonymous --- the name of the
# result sits inside the prose stating it, so taking a name from them would mean
# inferring one. The visible consequence is that whole topics the exercise book
# does not index are absent, its opening chapter on algebraic structures
# (operation, group, ring, field, cancellation law) above all. A solution
# invoking one of those is currently reported as out-of-syllabus, which is a gap
# in this list and not a finding about the system. Results the course teaches
# and the index does not register are added by hand in
# eval_sets/syllabus/entries_manual.yaml, each with its reason.
#"""

TODO_UNSIGNED = """\
# WHAT A PERSON NEEDS TO DO BEFORE THIS IS SCORED AGAINST
#   1. check eval_sets/syllabus/aliases_manual.yaml first (see above);
#   2. decide what the course does not teach, and what it teaches that the book
#      does not name --- starting with the algebraic-structures material above;
#   3. sign eval_sets/syllabus/validation.yaml: `provenance`, `validated_by`,
#      `validated_on` and `basis`, the argument the signature rests on.
#"""

TODO_SIGNED = """\
# WHAT WOULD CHANGE THE SIGNATURE
# The instructor's own corrected list. It would replace the argument in `basis`
# with a direct statement of what the course teaches, and `validated_by` in
# validation.yaml would carry the instructor's name. Until then the two distortions of D26
# travel with every figure: over-coverage is contested by the argument, not
# removed, and under-matching on wording is untouched by it.
#"""

HEADER_TAIL = """\
# `id` is referenced by `EvaluationItem.syllabus_refs`, so renaming one orphans
# every item that pointed at it. Deleting an unused entry is free; renaming is
# not.
#
# `taught_after` is not generated and not scored. It exists for the open
# ordering sub-question of D25; see docs/DECISIONS.md."""


def _parser() -> argparse.ArgumentParser:
    """Le opzioni, fuori da `main`.

    Sette argomenti sono trenta righe, e un `main` lungo e' dove una riga
    mancante non si vede --- i due difetti trovati in `rq1_retrieval` vivevano
    in uno da 235 righe.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("eval_sets/syllabus/checklist.yaml"))
    parser.add_argument(
        "--course", default="GAL --- Geometria, Algebra e Logica (exercise-book index)"
    )
    parser.add_argument(
        "--manual-aliases", type=Path, default=Path("eval_sets/syllabus/aliases_manual.yaml")
    )
    parser.add_argument(
        "--manual-entries",
        type=Path,
        default=Path("eval_sets/syllabus/entries_manual.yaml"),
        help="results the course teaches that the book's index does not register",
    )
    parser.add_argument(
        "--validation",
        type=Path,
        default=Path("eval_sets/syllabus/validation.yaml"),
        help="who vouched for the entries, when, and on what argument",
    )
    parser.add_argument(
        "--report-coverage",
        action="store_true",
        help="cross-check the theory book's named theorems and print any the harvest misses",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)

    source = args.data_dir / "raw" / EXERCISE_BOOK
    if not source.is_file():
        print(f"no exercise book at {source}", file=sys.stderr)
        return 2

    entries = harvest(read_source(source))
    if not entries:
        print(f"{source} yielded no classified index entries", file=sys.stderr)
        return 1

    added = load_manual_entries(args.manual_entries, {entry_id(e) for e in entries})
    if added:
        entries = entries + added
        print(f"  {len(added)} voci aggiunte a mano da {args.manual_entries}")
    extra = load_manual_aliases(args.manual_aliases, {entry_id(e) for e in entries})

    theory = args.data_dir / "raw" / THEORY_BOOK
    if theory.is_file():
        theorems = theory_book_theorems(read_source(theory))
        for identifier, names in cross_book_names(entries, theorems).items():
            extra.setdefault(identifier, set()).update(names)
        if args.report_coverage:
            missing = [t for t in theorems if not _covers(entries, t)]
            stated, named = theory_book_reach(read_source(theory))
            print(f"theory book: {len(theorems)} named theorems, {len(missing)} not in the harvest")
            for name in missing:
                print(f"  MISSING  {name}")
            print(
                f"  reach: {named} of {stated} stated results carry a name; the other "
                f"{stated - named} state the result in prose and cannot be cross-checked"
            )
    elif args.report_coverage:
        print(f"no theory book at {theory}, coverage not checked", file=sys.stderr)

    # `corpus_derived=False` is a claim, so it is worth stating why it holds:
    # only index *labels* are written, and `_reject_if_not_a_label` has already
    # refused anything carrying mathematics or a statement.
    validation = load_validation(args.validation)
    written = write_text_guarded(
        args.out,
        to_yaml(
            entries,
            course=args.course,
            provenance_note=header(validation),
            extra=extra,
            validation=validation,
        ),
        corpus_derived=False,
    )
    counts = {kind.value: sum(1 for e in entries if e.kind is kind) for kind in SyllabusKind}
    total = sum(len(aliases_for(e.name, e.kind, extra.get(entry_id(e), set()))) for e in entries)
    print(f"wrote {len(entries)} entries to {written}")
    print("  " + ", ".join(f"{k}: {v}" for k, v in counts.items() if v))
    print(f"  {total} aliases, {len(extra)} entries carrying a hand-written or cross-book name")
    if shared := shared_aliases(entries, extra):
        print(f"  {len(shared)} aliases answered to by more than one entry:")
        for alias, ids in sorted(shared.items()):
            print(f"    {alias!r} -> {', '.join(ids)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
