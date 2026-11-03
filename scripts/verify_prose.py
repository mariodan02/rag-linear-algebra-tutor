#!/usr/bin/env python3
"""Check the numbers in this repository's prose against the repository.

    python scripts/verify_prose.py            # report
    python scripts/verify_prose.py --strict   # exit 1 on any mismatch

**Why this exists.** Every hand-written number in this repository has turned out
wrong at least once, and the dangerous ones are not the numbers that look wrong.
`1,107,887` sat in the working notes as the corpus size; it matched neither the
extracted body (1,068,908), nor the raw sources (1,074,164), nor the bytes on
disk (1,113,208) --- and nothing caught it because **the claim it supported was
true**. The corpus really does overrun a 200k window. A wrong number backing a
true conclusion has nothing to trip over.

`tests/test_decisions_consistency.py` checks that `DECISIONS.md` and the code
agree about *paths and decision ids*. It does not read a single number. This
closes that half.

**Declared, never inferred.** A document says which of its numbers are claims
about the repository, by putting a marker after one::

    **1018 test**<!--verify:tests_collected-->

The marker is an HTML comment, so it renders as nothing on GitHub and in any
preview. `PROBES` below says how each name is recomputed. Inferring instead ---
scanning for anything that looks like a count --- was rejected for the reason the
rest of this project rejects inference: 358 numbers live in these files, most of
them decision ids, years, section numbers and ISBNs, and a checker that guessed
would produce noise until someone silenced it.

**A probe that cannot run is not a pass.** Corpus figures come from
`results/corpus_stats/`, which is not versioned, and from `data/raw/`, which is
versioned (D47). On a fresh clone the probes that need a run report UNAVAILABLE
until `scripts/corpus_stats.py` has written one, and say so in the summary.
Reporting them as OK would be the same failure this script exists to prevent,
one level up.

**What this cannot check**, and the limitation is worth stating because it is
where two of the four defects of the last audit lived: a *property* claim. "Cues
are anchored at word boundaries so `rank` does not fire on `ranking`" is prose
about behaviour, it was false, and no number in it was wrong. Only a test
exercising the behaviour catches that.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import statistics
import subprocess
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
_SRC = REPO / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

#: Files whose numbers are claims about this repository. Tracked files only ---
#: everything a clone has.
PROSE_FILES: tuple[str, ...] = (
    "docs/STATO.md",
    "docs/DECISIONS.md",
    "data/MANIFEST.md",
    "README.md",
)

#: Extra paths to scan, colon-separated, from the environment; `--also` adds
#: more. Untracked working notes live outside the repository's history but
#: still steer whoever reads them, and **a stale number in a note is how a stale
#: number reaches a file that is tracked** --- that is not a hypothesis, it is
#: where the `896 tests` figure came from. They are named by whoever runs the
#: checker rather than listed here, so the tracked code carries no path that
#: only one working copy has.
EXTRA_PROSE_ENV = "VERIFY_PROSE_EXTRA"

#: Thesis text, scanned in the LaTeX dialect below: the chapters that carry
#: figures and are open work. Chapters 1 and 2 are submitted and frozen: they are
#: not edited here, so they are not marked here either. Chapter 3 came first,
#: because it was where ninety-odd numbers were typed by hand against three
#: generated tables; the two results chapters joined it. The paths follow
#: `docs/main.tex`, which is the reference for where a chapter lives.
LATEX_PROSE_FILES: tuple[str, ...] = (  # D42
    "docs/chapters/03_corpus.tex",
    "docs/chapters/04_design.tex",
    "docs/chapters/05_implementation.tex",
    "docs/chapters/06_reliability.tex",
    "docs/chapters/07_retrieval.tex",
    "docs/chapters/08_agentic.tex",
    "docs/chapters/09_context_models.tex",
    "docs/chapters/10_alignment_didactic.tex",
    "docs/chapters/11_conclusion.tex",
    "docs/frontmatter/abstract_body.tex",
)

MARKER = re.compile(r"<!--\s*verify:([a-z0-9_:%]+)\s*-->")

#: The LaTeX dialect. A **whole-line** comment carrying the probe and the figure
#: it asserts::
#:
#:     % verify: corpus:gal_algebra_lineare_2ed:characters = 107304
#:     The theory textbook contributes 107{,}304 characters,
#:
#: Whole-line, not trailing, and the distinction is typographic rather than
#: stylistic: a `%` appended to a line of text eats that line's newline, so the
#: last word of the marked line would run into the first word of the next. A
#: comment occupying its own line cannot do that --- the newline that separates
#: the surrounding words is the *previous* line's, which the comment never sees.
#: The optional ``in-words`` says the prose states this figure in words rather
#: than in digits --- "no index entries at all", "not one of the supplementary
#: exercises". The value is still recomputed and still has to match; only the
#: echo check is waived, because there is no numeral to find. Written out in the
#: marker rather than inferred, so a reader sees which claims are worded and a
#: figure cannot quietly escape the echo check by being hard to locate.
#: The value may carry a minus sign: a difference of differences is negative as
#: often as not (RQ5, 2026-09-27), and without the sign such a figure could only
#: be declared unverifiable although a table cell holds it.
LATEX_MARKER = re.compile(
    r"^\s*%\s*verify:\s*([A-Za-z0-9_:%-]+?)\s*=\s*(-?[0-9][0-9.,{}]*)\s*(in-words)?\s*$"
)

#: Anything announcing itself as a marker. A line that starts `% verify:` and
#: then parses as neither a figure nor a declaration is **malformed**, and saying
#: so is the whole reason this pattern is separate from the one above: five
#: markers naming `answer_type_NV` were silently skipped by a probe pattern that
#: allowed no capitals, and a skipped marker reads exactly like a checked one.
LATEX_ANY_MARKER = re.compile(r"^\s*%\s*verify:")

#: `% verify: unverifiable -- <reason>`. Not an escape hatch: a figure no script
#: produces is *declared* as such, counted in the summary, and has to carry the
#: reason. The alternative --- leaving it unmarked --- is indistinguishable from
#: having forgotten it, which is how the eight wrong figures got in.
LATEX_UNVERIFIABLE = re.compile(r"^\s*%\s*verify:\s*unverifiable\s*--\s*(.+?)\s*$")

#: A number immediately before a marker. Accepts both thousands conventions ---
#: this repository's prose is part English and part Italian, so `1,068,908` and
#: `1.068.908` are the same claim and must not depend on which language the
#: sentence around them is in.
NUMBER_BEFORE = re.compile(r"([0-9]{1,3}(?:[.,][0-9]{3})+|[0-9]+)(?!.*[0-9])")


class ProbeUnavailable(RuntimeError):
    """The probe needs something this checkout does not have."""


# ---------------------------------------------------------------------------
# Probes
# ---------------------------------------------------------------------------


def _read(relative: str) -> str:
    path = REPO / relative
    if not path.is_file():
        raise ProbeUnavailable(f"{relative} is not present")
    return path.read_text(encoding="utf-8")


def _yaml(relative: str) -> Any:
    import yaml

    return yaml.safe_load(_read(relative))


def probe_tests_collected() -> int:
    """Tests pytest can collect. Collected, not run: this probe is itself
    called from a test, and running the suite inside the suite would recurse."""
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "--collect-only", "-q"],
            cwd=REPO,
            capture_output=True,
            text=True,
            timeout=300,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ProbeUnavailable(f"could not collect tests: {exc}") from exc
    # Two output shapes, because `-q` does not produce the same summary
    # everywhere: a "N tests collected" line, or one "path: N" line per file.
    # Reading only the first left this probe UNAVAILABLE on the very repository
    # it was written for.
    match = re.search(r"^(\d+) tests? collected", proc.stdout, re.MULTILINE)
    if match is not None:
        return int(match.group(1))
    per_file = re.findall(r"^\S+\.py: (\d+)$", proc.stdout, re.MULTILINE)
    if per_file:
        return sum(int(n) for n in per_file)
    raise ProbeUnavailable(f"pytest reported no collected count (rc={proc.returncode})")


def probe_decisions_recorded() -> int:
    return len(re.findall(r"^## D\d+\.", _read("docs/DECISIONS.md"), re.MULTILINE))


def probe_decisions_pending() -> int:
    return len(re.findall(r"^## P\d+\.", _read("docs/DECISIONS.md"), re.MULTILINE))


def _tracked(pattern: str) -> list[str]:
    """Files git tracks under a pathspec.

    **Tracked, not on disk.** Counting the filesystem counts whatever the current
    working copy happens to hold --- a half-written module, a scratch file, a
    colleague's branch left checked out --- so the same figure came out 55 here
    and 54 on a clone. A count that moves with the desk is not a claim about the
    repository, which is the whole standard this checker exists to hold.
    """
    try:
        proc = subprocess.run(
            ["git", "ls-files", "--", pattern],
            cwd=REPO,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ProbeUnavailable(f"could not ask git for {pattern}: {exc}") from exc
    if proc.returncode != 0:
        raise ProbeUnavailable(f"git could not list {pattern}")
    return [line for line in proc.stdout.splitlines() if line]


def probe_src_python_files() -> int:
    """Modules git knows about, which is not the same as modules on disk.

    Every probe built on `_tracked` reads `git ls-files`, so a new module is
    invisible until it is staged. Compute these figures *after* committing the
    files they describe: a run before the commit reports the old count, passes,
    and the same run one commit later fails --- which is how this comment came
    to be written.
    """
    return len(_tracked("src/**/*.py"))


def probe_test_files() -> int:
    return len(_tracked("tests/test_*.py"))


def _gal_items() -> list[dict[str, Any]]:
    payload = _yaml("eval_sets/gal/items.yaml")
    if not isinstance(payload, dict):
        raise ProbeUnavailable("eval_sets/gal/items.yaml is not a mapping")
    return list(payload.get("items") or ())


def probe_gal_items() -> int:
    return len(_gal_items())


def _strata_body(name: str) -> list[str]:
    """A shipped stratification file below its header comment.

    The header explains the convention and names both `REVIEW` and `CONFERMATO`,
    so counting the whole file reads two extra REVIEW in U-MATH and looks like
    an unconfirmed entry when it is a sentence.
    """
    path = REPO / "eval_sets" / name / "strata.yaml"
    if not path.is_file():
        raise ProbeUnavailable(f"eval_sets/{name}/strata.yaml is not present")
    lines = path.read_text(encoding="utf-8").split("\n")
    first = next((i for i, line in enumerate(lines) if line and not line.startswith("#")), 0)
    return lines[first:]


def probe_umath_reviewed_entries() -> int:
    return sum(1 for line in _strata_body("umath") if "REVIEW" in line)


def probe_ugmath_reviewed_entries() -> int:
    return sum(1 for line in _strata_body("ugmath") if "REVIEW" in line)


def probe_gal_confirmed_entries() -> int:
    """GAL deletes the marker when the call is made, so its reviewed entries are
    counted by their confirmations. The other two files keep both."""
    return sum(1 for line in _strata_body("gal") if "CONFERMATO" in line)


def probe_gal_stratified() -> int:
    return sum(1 for item in _gal_items() if item.get("stratum"))


def probe_gal_with_solution() -> int:
    return sum(1 for item in _gal_items() if item.get("n_solutions"))


def probe_gal_with_syllabus_refs() -> int:
    return sum(1 for item in _gal_items() if item.get("syllabus_refs"))


def probe_gal_distinct_syllabus_refs() -> int:
    return len({ref for item in _gal_items() for ref in (item.get("syllabus_refs") or ())})


def probe_gal_stated_questions() -> int:
    """Items whose question the book actually states.

    The complement is the letters a solution answers and no problem states.
    Chapter 3 quotes both, and the pair is the arithmetic that has to hold for
    the set to be 312 items. The complement has been 5, then 2, then 0: each
    fall was a spelling of the author's letter the builder learned to read, not
    a change to the book."""
    return sum(1 for item in _gal_items() if item.get("has_stated_question"))


def probe_gal_unstated_questions() -> int:
    return sum(1 for item in _gal_items() if not item.get("has_stated_question"))


def probe_gal_problems_with_letters() -> int:
    """Problems whose sub-questions the author letters --- all 100 of them.

    Read off the built set rather than the book, which is the point: it is the
    figure that would have moved had the builder gone back to lettering by
    position, the defect of 2026-08-17. It was 98 while one spelling was
    unread, then 99, and reaching 100 is what says every problem is now read
    the way its author wrote it."""
    return len({item["problem_index"] for item in _gal_items() if item.get("has_stated_question")})


def probe_checklist_entries() -> int:
    return len(_checklist_entries())


def _checklist_entries() -> list[dict[str, Any]]:
    payload = _yaml("eval_sets/syllabus/checklist.yaml")
    if not isinstance(payload, dict):
        raise ProbeUnavailable("checklist.yaml is not a mapping")
    return list(payload.get("entries") or ())


def _checklist_kind(kind: str) -> int:
    return sum(1 for entry in _checklist_entries() if entry.get("kind") == kind)


def probe_checklist_theorems() -> int:
    return _checklist_kind("theorem")


def probe_checklist_methods() -> int:
    return _checklist_kind("method")


def probe_checklist_definitions() -> int:
    return _checklist_kind("definition")


def probe_checklist_topics() -> int:
    return len({entry.get("topic") for entry in _checklist_entries()})


def _theory_book_reach() -> tuple[int, int]:
    """How much of the theory book the checklist could ever have reached.

    The checklist is harvested from the EXERCISE book's index. The theory book
    has no index and its `definition` and `proposition` environments are
    anonymous --- the name of the result sits inside the prose stating it. So a
    result there is cross-checkable only when the source happens to name it, and
    this pair says how often that happens.

    It is here rather than behind `--report-coverage` because D26 requires every
    number scored against the provisional checklist to carry its under-coverage
    caveat, and a caveat with no figure is a caveat nobody can weigh. Reading it
    needs `data/raw/`, which is versioned (D47), so it is unavailable only in a
    checkout without the sources.
    """
    module = _harvest_module()
    theory = Path("data/raw") / module.THEORY_BOOK
    if not theory.is_file():
        raise ProbeUnavailable(f"{theory} is not in this checkout (versioned since D47)")
    stated, named = module.theory_book_reach(module.read_source(theory))
    return stated, named


def probe_theory_book_stated_results() -> int:
    return _theory_book_reach()[0]


def probe_theory_book_named_results() -> int:
    return _theory_book_reach()[1]


def probe_theory_book_unnamed_results() -> int:
    stated, named = _theory_book_reach()
    return stated - named


@cache
def _couples(book: str, role_map: str) -> tuple[Any, ...]:
    """The adjacent didactic couples of one book, as `Couple` records.

    Added after the ninth hand-written figure in this repository turned out to be
    wrong: D56 quoted 1,038 --- the median over *all* the theory book's couples
    --- in a sentence about theorem->proof, whose median is 750. Both are
    comfortably inside the ceiling the entry justifies, so nothing downstream
    contradicted it, which is exactly why it needed a probe rather than a reader.

    Needs `data/raw/`, which is versioned (D47), so it is unavailable only in a
    checkout without the sources.
    """
    from linalg_rag.chunking.couples import couple_spans
    from linalg_rag.ingestion.latex import NAMED_ROLE_MAPS, LatexExtractor
    from linalg_rag.types import SourceDocument

    source = Path("data/raw") / book
    if not source.is_file():
        raise ProbeUnavailable(f"{source} is not in this checkout (versioned since D47)")
    document = SourceDocument(
        document_id="probe",
        relative_path=f"raw/{book}",
        sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    )
    extracted = LatexExtractor(encoding="iso-8859-1", role_map=NAMED_ROLE_MAPS[role_map]).extract(
        document, source
    )
    return tuple(couple_spans(list(extracted.units)))


def _theory_couples() -> tuple[Any, ...]:
    return _couples("algebra-lineare-2ndEditionVF.tex", "default")


def _theorem_proof() -> list[Any]:
    from linalg_rag.types import StructuralRole

    return [
        couple
        for couple in _theory_couples()
        if couple.antecedent is StructuralRole.THEOREM and couple.consequent is StructuralRole.PROOF
    ]


def probe_theory_couples_total() -> int:
    return len(_theory_couples())


def probe_theory_couples_theorem_proof() -> int:
    return len(_theorem_proof())


def probe_theory_couples_theorem_proof_median() -> int:
    return int(statistics.median(c.n_characters for c in _theorem_proof()))


def probe_theory_couples_widest() -> int:
    return max(int(c.n_characters) for c in _theory_couples())


def probe_exercise_couples_total() -> int:
    return len(_couples("LibroEse2011_ISBNCorretto_VF.tex", "exercise_book"))


def probe_exercise_couples_indexable() -> int:
    """Couples of the exercise book lying wholly inside an indexable region.

    Zero, and the zero is D56's central finding rather than an accident: every
    one of that book's couples ends in a `worked_solution`, which D45 removes
    before chunking. The day it stops being zero, `unit_couples` stops being
    `unit_atomic` on the book that carries every relevance judgement, and the
    entry saying otherwise needs rewriting.
    """
    from linalg_rag.chunking.regions import indexable_regions
    from linalg_rag.ingestion.latex import NAMED_ROLE_MAPS, LatexExtractor
    from linalg_rag.types import SourceDocument

    book = "LibroEse2011_ISBNCorretto_VF.tex"
    source = Path("data/raw") / book
    if not source.is_file():
        raise ProbeUnavailable(f"{source} is not in this checkout (versioned since D47)")
    document = SourceDocument(
        document_id="probe",
        relative_path=f"raw/{book}",
        sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    )
    extracted = LatexExtractor(
        encoding="iso-8859-1", role_map=NAMED_ROLE_MAPS["exercise_book"]
    ).extract(document, source)
    units = list(extracted.units)
    regions = indexable_regions(units, len(extracted.text))
    return sum(
        1
        for couple in _couples(book, "exercise_book")
        if any(a <= couple.char_start and couple.char_end <= b for a, b in regions)
    )


@cache
def _code_shape() -> dict[str, int]:
    """Lines of code, docstring and comment in `src/`, and the function sizes.

    Added when the question "is this codebase over-complicated?" was asked and
    answered with figures typed into a chat window. Every hand-written number in
    this repository has been wrong at least once, and a figure about the code's
    own health has no more claim to be trusted than one about the corpus.

    Counted over tracked files only, like every other structural probe here, so
    a scratch file in the working tree does not move the answer.
    """
    import ast
    import statistics as stats

    code = docstring = comment = blank = 0
    lengths: list[int] = []
    for relative in _tracked("src/*.py"):
        text = _read(relative)
        lines = text.splitlines()
        tree = ast.parse(text)
        doc_lines = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.Module | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                found = ast.get_docstring(node, clean=False)
                if found:
                    doc_lines += found.count("\n") + 1
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                own = ast.get_docstring(node, clean=False)
                span = node.end_lineno - node.lineno if node.end_lineno else 0
                lengths.append(max(span - ((own.count("\n") + 1) if own else 0), 0))
        this_comment = sum(1 for line in lines if line.strip().startswith("#"))
        this_blank = sum(1 for line in lines if not line.strip())
        docstring += doc_lines
        comment += this_comment
        blank += this_blank
        code += max(len(lines) - doc_lines - this_comment - this_blank, 0)
    ordered = sorted(lengths)
    return {
        "code": code,
        "docstring": docstring,
        "comment": comment,
        "functions": len(lengths),
        "median": int(stats.median(ordered)) if ordered else 0,
        "p90": ordered[int(0.9 * len(ordered))] if ordered else 0,
        "longest": max(ordered) if ordered else 0,
    }


def probe_src_code_lines() -> int:
    return _code_shape()["code"]


def probe_src_prose_lines() -> int:
    """Docstring plus comment. High on purpose: this repository records *why*."""
    return _code_shape()["docstring"] + _code_shape()["comment"]


def probe_src_functions() -> int:
    return _code_shape()["functions"]


def probe_src_function_median() -> int:
    return _code_shape()["median"]


def probe_src_function_p90() -> int:
    return _code_shape()["p90"]


def _too_complex() -> list[str]:
    """Functions over McCabe complexity 8, as `ruff` counts them.

    The threshold is not a target: most of what sits above it is in
    `verification/`, where each branch is a different mathematical case with a
    different correct verdict, and splitting scatters the decision. The two
    figures are reported apart for exactly that reason.
    """
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "ruff",
            "check",
            # `--isolated` on purpose: without it this reads the project config,
            # whose per-file ignores exempt the four CAS modules --- and the
            # figure would then measure the *policy* rather than the code,
            # falling from fifteen to eight the moment the exemptions were added.
            # A health measurement that moves when a rule is written down is not
            # a measurement of health.
            "--isolated",
            "--select",
            "C901",
            "--config",
            "lint.mccabe.max-complexity=8",
            "--output-format",
            "concise",
            "--no-cache",
            "src/",
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    return [line for line in completed.stdout.splitlines() if "C901" in line]


def probe_complex_verification() -> int:
    return sum(1 for line in _too_complex() if "/verification/" in line)


def probe_complex_elsewhere() -> int:
    return sum(1 for line in _too_complex() if "/verification/" not in line)


def probe_longest_script_main() -> int:
    """Lines in the longest `main()` under `scripts/`.

    A long `main` is where a missing line is invisible: the two defects found in
    `rq1_retrieval` --- the absent manifest and the silently overridden overlap
    --- both lived in a 235-line one.
    """
    import ast

    longest = 0
    for relative in _tracked("scripts/*.py"):
        tree = ast.parse(_read(relative))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.FunctionDef)
                and node.name == "main"
                and node.end_lineno is not None
            ):
                longest = max(longest, node.end_lineno - node.lineno)
    return longest


def _harvest_module() -> Any:
    import importlib.util

    path = Path(__file__).resolve().parent / "harvest_syllabus_draft.py"
    spec = importlib.util.spec_from_file_location("harvest_syllabus_draft", path)
    if spec is None or spec.loader is None:
        raise ProbeUnavailable(f"could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _gal_text_files(directory: str) -> set[str]:
    """The stems under `eval_sets/gal/<directory>`, which is gitignored.

    Only the **names** are read, never the contents: a count of them is a fact
    about the build, and the files are derived from the book (D47)."""
    base = REPO / "eval_sets" / "gal" / directory
    if not base.is_dir():
        raise ProbeUnavailable(f"eval_sets/gal/{directory}/ is not in this checkout (gitignored)")
    return {path.stem for path in base.glob("*.tex")}


def probe_gal_problem_files() -> int:
    return len(_gal_text_files("problems"))


def probe_gal_solution_files() -> int:
    return len(_gal_text_files("solutions"))


def probe_gal_orphan_files() -> int:
    """Text files belonging to no item.

    The defect of 2026-08-17 left 181 of them on disk, and nothing noticed
    because a stale file is invisible from inside the versioned metadata. This
    recounts it rather than trusting that the builder's cleanup still runs."""
    known = {item["item_id"] for item in _gal_items()}
    orphans = _gal_text_files("problems") - known
    orphans |= _gal_text_files("solutions") - known
    return len(orphans)


def probe_claim_kinds_total() -> int:
    from linalg_rag.types import ClaimKind

    return len(list(ClaimKind))


def probe_claim_kinds_supported() -> int:
    from linalg_rag.verification.dispatch import supported_claim_kinds

    return len(supported_claim_kinds())


def probe_formalisable_kinds() -> int:
    """Kinds the GENERATOR may emit, which is not what the CAS can check.

    The two figures are far apart and the gap is the point: the verifier
    dispatches 33 of 34 kinds while the emission subset D48 declares is 9, so a
    claim the CAS would decide perfectly well may never be written down. Quoting
    only the verifier's number reads as coverage the pipeline does not have.
    """
    from linalg_rag.generation.prompted import FORMALISABLE_KINDS

    return len(FORMALISABLE_KINDS)


def probe_gal_items_in_geometry_topics() -> int:
    """GAL items on the two geometry topics: lines, planes, conics.

    **Renamed from `..._in_uncovered_topics`, because the name stopped being
    true.** Until 2026-09-04 no emittable kind reached these topics at all, and
    the figure said a first RQ3 run would measure the generator's silence rather
    than the verifier's reach. `PLANE_EQUATION`, `RELATIVE_POSITION` and
    `CONIC_CLASSIFICATION` are admitted now, so the same items are *partly*
    reachable: the count is unchanged and what it counts is not. Keeping the old
    name would have left a true number under a false word, which is the shape of
    defect this script exists to catch.
    """
    geometry = {"lo_spazio_cartesiano_rette_e_piani", "il_piano_cartesiano_rette_e_coniche"}
    return sum(1 for item in _gal_items() if item.get("topic") in geometry)


#: What a `corpus_stats` run is computed from. A run made before any of these
#: changed describes code or data that no longer exist here.
CORPUS_RUN_INPUTS = ("scripts/corpus_stats.py", "src/linalg_rag", "data/raw")


def run_is_stale(run: Path) -> str | None:
    """Why `run` no longer describes this checkout, or None if it still does.

    **Added 2026-09-19, for the defect it would have caught.** Chapter 3 said 288
    U-MATH sub-answers for twelve days after D72 had made the code count 274. The
    working copy held a run from before D72 saying 288, so the stale run and the
    stale prose agreed, and every probe printed OK. Freshness is asked of git:
    the run's commit against HEAD, over the inputs the run reads. Committed
    state, not the working tree --- an uncommitted edit would otherwise make
    every run stale the moment it was written.
    """
    import json

    try:
        manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
        commit = str(manifest["git"]["commit"])
    except (OSError, KeyError, TypeError, ValueError):
        return f"{run.name} has no manifest naming its commit"
    compared = subprocess.run(
        ["git", "-C", str(REPO), "diff", "--quiet", commit, "HEAD", "--", *CORPUS_RUN_INPUTS],
        capture_output=True,
        check=False,
    )
    if compared.returncode == 0:
        return None
    if compared.returncode == 1:
        return (
            f"{run.name} was produced at {commit[:8]}, and what it reads "
            f"({', '.join(CORPUS_RUN_INPUTS)}) has changed since"
        )
    return f"git cannot compare {run.name}'s commit {commit[:8]} with HEAD"


def _corpus_run() -> Path:
    base = REPO / "results" / "corpus_stats"
    runs = [p for p in base.glob("*") if (p / "documents.csv").is_file()] if base.is_dir() else []
    if not runs:
        raise ProbeUnavailable(
            "no corpus_stats run under results/ (it is derived, not versioned); "
            "run scripts/corpus_stats.py to produce one"
        )
    newest = max(runs, key=lambda p: p.stat().st_mtime)
    stale = run_is_stale(newest)
    if stale is not None:
        # Not a pass and not a mismatch: a figure read from an old run can agree
        # with prose that is just as old, which is how 288 survived.
        raise ProbeUnavailable(f"{stale}; re-run scripts/corpus_stats.py")
    return newest


def _corpus_rows() -> list[dict[str, str]]:
    import csv

    with (_corpus_run() / "documents.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _corpus_row(prefix: str) -> dict[str, str]:
    for row in _corpus_rows():
        if row["document_id"].startswith(prefix):
            return row
    raise ProbeUnavailable(f"the corpus run has no document starting {prefix!r}")


def probe_corpus_characters_total() -> int:
    return sum(int(row["characters"]) for row in _corpus_rows())


def probe_exercise_book_characters() -> int:
    return int(_corpus_row("gal_libro_esercizi")["characters"])


def probe_exercise_book_labels() -> int:
    return int(_corpus_row("gal_libro_esercizi")["labels"])


def probe_exercise_book_refs() -> int:
    return int(_corpus_row("gal_libro_esercizi")["refs"])


def probe_exercise_book_refs_ref() -> int:
    """`\\ref` alone. Split from the total on purpose: a hand-written 1,797 once
    matched neither this (1,453) nor the total (2,687), and only having both
    named made the mismatch visible."""
    return int(_corpus_row("gal_libro_esercizi")["refs_ref"])


def probe_exercise_book_refs_pageref() -> int:
    return int(_corpus_row("gal_libro_esercizi")["refs_pageref"])


def _rq4_rows(filename: str) -> list[dict[str, str]]:
    """A table of the newest `scripts/rq4_corpus_tokens.py` run.

    Tokens under the generator's own tokenizer, which a clone does not have
    either: UNAVAILABLE there, never a pass. They replaced a range D40 derived
    from an assumed three to four characters per token, which the count showed
    to be wrong at both ends.
    """
    import csv

    base = REPO / "results" / "rq4_corpus_tokens"
    runs = [p for p in base.glob("*") if (p / filename).is_file()] if base.is_dir() else []
    if not runs:
        raise ProbeUnavailable(
            f"no rq4_corpus_tokens run with {filename} under results/ (not versioned); "
            "run scripts/rq4_corpus_tokens.py to produce one"
        )
    newest = max(runs, key=lambda p: p.stat().st_mtime)
    with (newest / filename).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _rq4_tokens_total(column: str) -> int:
    for row in _rq4_rows("corpus_tokens.csv"):
        if row["document_id"] == "TOTAL":
            return int(row[column])
    raise ProbeUnavailable("the rq4_corpus_tokens run has no TOTAL row")


def probe_theory_book_tokens() -> int:
    for row in _rq4_rows("corpus_tokens.csv"):
        if row["document_id"].startswith("gal_teoria"):
            return int(row["tokens_without_solutions"])
    raise ProbeUnavailable("the rq4_corpus_tokens run has no theory-book row")


def _rq4_column(filename: str, column: str) -> list[int]:
    return [int(row[column]) for row in _rq4_rows(filename)]


def probe_rq4_chapter_tokens_min() -> int:
    return min(_rq4_column("chapters.csv", "tokens_without_solutions"))


def probe_rq4_chapter_tokens_max() -> int:
    return max(_rq4_column("chapters.csv", "tokens_without_solutions"))


def probe_rq4_items_cited_across_chapters() -> int:
    return sum(1 for n in _rq4_column("relevant_units.csv", "chapters") if n > 1)


def probe_rq4_items_cited_in_own_chapter() -> int:
    rows = _rq4_rows("relevant_units.csv")
    return sum(1 for row in rows if row["cited_in_item_chapter"] == "own")


def probe_rq4_cited_units_tokens_median() -> float:
    return float(statistics.median(_rq4_column("relevant_units.csv", "tokens_cited_units")))


def probe_rq4_cited_units_tokens_max() -> int:
    return max(_rq4_column("relevant_units.csv", "tokens_cited_units"))


def probe_corpus_tokens_full() -> int:
    return _rq4_tokens_total("tokens_full")


def probe_corpus_tokens_without_solutions() -> int:
    return _rq4_tokens_total("tokens_without_solutions")


def probe_corpus_characters_without_solutions() -> int:
    return _rq4_tokens_total("characters_without_solutions")


def probe_exercise_book_index_entries() -> int:
    return int(_corpus_row("gal_libro_esercizi")["index_entries_raw"])


def probe_exercise_book_problems() -> int:
    return int(_corpus_row("gal_libro_esercizi")["units_problem_statement"])


def probe_exercise_book_solutions() -> int:
    return int(_corpus_row("gal_libro_esercizi")["units_worked_solution"])


def probe_exercise_book_exercises() -> int:
    return int(_corpus_row("gal_libro_esercizi")["units_exercise"])


def probe_theory_book_characters() -> int:
    return int(_corpus_row("gal_algebra_lineare")["characters"])


def probe_theory_book_labels() -> int:
    return int(_corpus_row("gal_algebra_lineare")["labels"])


def _benchmark_row(prefix: str) -> dict[str, str]:
    import csv

    with (_corpus_run() / "benchmarks.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["dataset"].startswith(prefix):
                return row
    raise ProbeUnavailable(f"the corpus run has no benchmark row starting {prefix!r}")


def probe_umath_items_total() -> int:
    return int(_benchmark_row("umath")["items_total"])


def probe_umath_scored() -> int:
    return int(_benchmark_row("umath")["items_answerable"])


def probe_umath_image_excluded() -> int:
    return int(_benchmark_row("umath")["items_with_image_excluded"])


def probe_umath_sub_answers() -> int:
    return int(_benchmark_row("umath")["sub_answers"])


def probe_ugmath_items() -> int:
    return int(_benchmark_row("ugmath")["items_total"])


def probe_ugmath_variants() -> int:
    return int(_benchmark_row("ugmath")["variants"])


def probe_ugmath_variants_malformed() -> int:
    return int(_benchmark_row("ugmath")["variants_malformed"])


def probe_ugmath_sub_answers() -> int:
    return int(_benchmark_row("ugmath")["sub_answers"])


#: The answer types UGMathBench declares that are decidable but not symbolically:
#: choices and truth values. They must never reach the CAS as expressions, which
#: is why Chapter 3 states their total, and why the total is summed here rather
#: than by hand.
_UGMATH_NON_SYMBOLIC = ("answer_type_MCS", "answer_type_MCM", "answer_type_TF", "answer_type_OE")


def probe_ugmath_non_symbolic() -> int:
    row = _benchmark_row("ugmath")
    return sum(int(row[column]) for column in _UGMATH_NON_SYMBOLIC)


def probe_ugmath_symbolic() -> int:
    return int(_benchmark_row("ugmath")["sub_answers"]) - probe_ugmath_non_symbolic()


def probe_ugmath_symbolic_share() -> float:
    return probe_ugmath_symbolic() / int(_benchmark_row("ugmath")["sub_answers"])


def probe_umath_reference_opaque_share() -> float:
    """Opaque sub-answers as a fraction of all of them.

    A ratio of two figures that are themselves marked, and stated in Chapter 3 as
    a headline percentage. Given a probe rather than declared unverifiable
    because it *is* computable: leaving the division to be done by hand is how
    hand-written figures get in.
    """
    row = _benchmark_row("umath")
    return int(row["reference_opaque"]) / int(row["sub_answers"])


def _chapter3_claims() -> list[Claim]:
    return list(scan_latex_file("docs/chapters/03_corpus.tex"))


def probe_chapter3_markers() -> int:
    """Figures in the thesis text that a script recomputes.

    Counted rather than stated, on the same principle as everything else here:
    a sentence announcing that Chapter 3 is checked is itself a claim about the
    repository, and an announcement of coverage that has drifted is worse than
    none."""
    return sum(
        1 for claim in _chapter3_claims() if claim.probe not in {"unverifiable", "malformed"}
    )


def probe_chapter3_unverifiable() -> int:
    return sum(1 for claim in _chapter3_claims() if claim.probe == "unverifiable")


def probe_attribution_cues_it() -> int:
    payload = _yaml("eval_sets/attribution/cues_it.yaml")
    return len(payload.get("cues") or ())


def probe_attribution_cues_en() -> int:
    payload = _yaml("eval_sets/attribution/cues_en.yaml")
    return len(payload.get("cues") or ())


#: name -> how to recompute it. A marker naming something absent here is an
#: error, not a skip: it means a document claims a check that does not exist.
PROBES: dict[str, Callable[[], float]] = {
    "tests_collected": probe_tests_collected,
    "decisions_recorded": probe_decisions_recorded,
    "decisions_pending": probe_decisions_pending,
    "src_python_files": probe_src_python_files,
    "test_files": probe_test_files,
    "gal_items": probe_gal_items,
    "gal_stratified": probe_gal_stratified,
    "gal_confirmed_entries": probe_gal_confirmed_entries,
    "umath_reviewed_entries": probe_umath_reviewed_entries,
    "ugmath_reviewed_entries": probe_ugmath_reviewed_entries,
    "gal_with_solution": probe_gal_with_solution,
    "gal_with_syllabus_refs": probe_gal_with_syllabus_refs,
    "gal_distinct_syllabus_refs": probe_gal_distinct_syllabus_refs,
    "gal_stated_questions": probe_gal_stated_questions,
    "gal_unstated_questions": probe_gal_unstated_questions,
    "gal_problems_with_letters": probe_gal_problems_with_letters,
    "checklist_entries": probe_checklist_entries,
    "checklist_theorems": probe_checklist_theorems,
    "checklist_methods": probe_checklist_methods,
    "checklist_definitions": probe_checklist_definitions,
    "checklist_topics": probe_checklist_topics,
    "theory_book_stated_results": probe_theory_book_stated_results,
    "theory_book_named_results": probe_theory_book_named_results,
    "theory_book_unnamed_results": probe_theory_book_unnamed_results,
    "gal_problem_files": probe_gal_problem_files,
    "gal_solution_files": probe_gal_solution_files,
    "gal_orphan_files": probe_gal_orphan_files,
    "claim_kinds_total": probe_claim_kinds_total,
    "claim_kinds_supported": probe_claim_kinds_supported,
    "formalisable_kinds": probe_formalisable_kinds,
    "gal_items_in_geometry_topics": probe_gal_items_in_geometry_topics,
    "corpus_characters_total": probe_corpus_characters_total,
    "corpus_tokens_full": probe_corpus_tokens_full,
    "corpus_tokens_without_solutions": probe_corpus_tokens_without_solutions,
    "corpus_characters_without_solutions": probe_corpus_characters_without_solutions,
    "theory_book_tokens": probe_theory_book_tokens,
    "rq4_chapter_tokens_min": probe_rq4_chapter_tokens_min,
    "rq4_chapter_tokens_max": probe_rq4_chapter_tokens_max,
    "rq4_items_cited_across_chapters": probe_rq4_items_cited_across_chapters,
    "rq4_items_cited_in_own_chapter": probe_rq4_items_cited_in_own_chapter,
    "rq4_cited_units_tokens_median": probe_rq4_cited_units_tokens_median,
    "rq4_cited_units_tokens_max": probe_rq4_cited_units_tokens_max,
    "exercise_book_characters": probe_exercise_book_characters,
    "exercise_book_labels": probe_exercise_book_labels,
    "exercise_book_refs": probe_exercise_book_refs,
    "exercise_book_refs_ref": probe_exercise_book_refs_ref,
    "exercise_book_refs_pageref": probe_exercise_book_refs_pageref,
    "exercise_book_index_entries": probe_exercise_book_index_entries,
    "exercise_book_problems": probe_exercise_book_problems,
    "exercise_book_solutions": probe_exercise_book_solutions,
    "exercise_book_exercises": probe_exercise_book_exercises,
    "theory_book_characters": probe_theory_book_characters,
    "theory_book_labels": probe_theory_book_labels,
    "umath_items_total": probe_umath_items_total,
    "umath_scored": probe_umath_scored,
    "umath_image_excluded": probe_umath_image_excluded,
    "umath_sub_answers": probe_umath_sub_answers,
    "ugmath_items": probe_ugmath_items,
    "ugmath_variants": probe_ugmath_variants,
    "ugmath_variants_malformed": probe_ugmath_variants_malformed,
    "ugmath_sub_answers": probe_ugmath_sub_answers,
    "umath_reference_opaque_share": probe_umath_reference_opaque_share,
    "ugmath_non_symbolic": probe_ugmath_non_symbolic,
    "ugmath_symbolic": probe_ugmath_symbolic,
    "ugmath_symbolic_share": probe_ugmath_symbolic_share,
    "chapter3_markers": probe_chapter3_markers,
    "chapter3_unverifiable": probe_chapter3_unverifiable,
    "attribution_cues_it": probe_attribution_cues_it,
    "attribution_cues_en": probe_attribution_cues_en,
    "src_code_lines": probe_src_code_lines,
    "src_prose_lines": probe_src_prose_lines,
    "src_functions": probe_src_functions,
    "src_function_median": probe_src_function_median,
    "src_function_p90": probe_src_function_p90,
    "complex_verification": probe_complex_verification,
    "complex_elsewhere": probe_complex_elsewhere,
    "longest_script_main": probe_longest_script_main,
    "theory_couples_total": probe_theory_couples_total,
    "theory_couples_theorem_proof": probe_theory_couples_theorem_proof,
    "theory_couples_theorem_proof_median": probe_theory_couples_theorem_proof_median,
    "theory_couples_widest": probe_theory_couples_widest,
    "exercise_couples_total": probe_exercise_couples_total,
    "exercise_couples_indexable": probe_exercise_couples_indexable,
}


# ---------------------------------------------------------------------------
# The parametric resolver
# ---------------------------------------------------------------------------
#
# Chapter 3 states around ninety figures, and nearly all of them are one cell of
# one of the four CSVs a `corpus_stats` run writes. Ninety named functions would
# be ninety places to keep in step with a schema that already exists, so a marker
# instead **names the cell**::
#
#     corpus:gal_algebra_lineare_2ed:characters
#     bench:umath_algebra_test:sub_answers
#     pairs:gal_libro_esercizi_2011:problem_statement:worked_solution:median
#     severance:gal_libro_esercizi_2011:512:fraction_severed
#
# A name without a colon is a `PROBES` entry, unchanged.
#
# A trailing `%<digits>` reads the cell as a fraction and states it as a
# percentage rounded to that many decimals: `unmarked_prose_fraction%1` against
# `34.9`. The chapter reports several figures that way, and rounding in the
# checker rather than in the prose keeps the stored value the exact one.

#: `<name>` or `<name>%<decimals>`.
_PERCENT_SUFFIX = re.compile(r"^(?P<base>.+?)%(?P<decimals>[0-9])$")


def _run_rows(filename: str) -> list[dict[str, str]]:
    import csv

    path = _corpus_run() / filename
    if not path.is_file():
        raise ProbeUnavailable(f"the corpus run has no {filename}")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _cell(filename: str, keys: dict[str, str], column: str) -> float:
    """One cell of one row of one of the run's CSVs.

    Every failure here is `ProbeUnavailable` *except* an unknown column or an
    unmatched key, which are `KeyError` and surface as UNKNOWN_PROBE. The
    difference matters: a checkout without a run cannot answer the question, but
    a marker naming a column that does not exist is asking the wrong question,
    and reporting that as "not available here" would hide it forever.
    """
    rows = _run_rows(filename)
    if rows and column not in rows[0]:
        raise KeyError(f"{filename} has no column {column!r}")
    for row in rows:
        if all(row.get(key) == value for key, value in keys.items()):
            raw = row[column]
            if raw == "":
                raise ProbeUnavailable(f"{filename}: {column} is empty for {keys}")
            return float(raw)
    raise KeyError(f"{filename} has no row matching {keys}")


def _slug(cell: str) -> str:
    """A table cell, as a marker can name it.

    LaTeX markup is stripped before slugging --- `\\emph{decided}` and `decided`
    are the same column to a reader, so they have to be the same key here, or the
    marker would depend on the table's typography.

    A header set over two lines (`make_tables.stacked`) is the same column as the
    words on one line: the wrapper goes, and the line break is a space. Without
    this `Not\\\\scored` read as the command `\\scored` and the column became
    `tabular_b_r_not_tabular`.
    """
    text = re.sub(r"\\begin\{tabular\}(?:\[[a-z]\])?\{(?:[^{}]|\{[^{}]*\})*\}", " ", cell)
    text = text.replace("\\end{tabular}", " ").replace("\\\\", " ")
    text = re.sub(r"\\[a-zA-Z]+\s*", " ", text)
    text = text.replace("{", " ").replace("}", " ").replace("\\%", " ")
    return re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")


def _table_rows(stem: str) -> tuple[list[str], list[list[str]]]:
    """The header and the body rows of a generated table.

    **Read from `docs/tables/`, which is versioned**, so this works on a clean
    clone --- unlike a probe reading `results/`, which is not. That is the point
    of checking the prose against the table rather than against the run: the
    table already carries the run id it came from (`make_tables.py` writes it in
    a comment), so a figure traced to the table is traced to a run, and the two
    cannot drift because the table is generated and never hand-edited.
    """
    path = REPO / "docs" / "tables" / f"{stem}.tex"
    if not path.is_file():
        raise ProbeUnavailable(f"docs/tables/{stem}.tex does not exist")
    header: list[str] = []
    body: list[list[str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped.endswith("\\\\") or stripped.startswith("%"):
            continue
        cells = [c.strip() for c in stripped[:-2].split("&")]
        if len(cells) < 2:
            continue
        if not header:
            header = [_slug(c) for c in cells]
            continue
        # A `longtable` repeats its header on every page after the first, and
        # the repetition is a row of labels that no figure lives in.
        if [_slug(c) for c in cells] == header:
            continue
        body.append(cells)
    if not header:
        raise ProbeUnavailable(f"docs/tables/{stem}.tex has no tabular rows")
    return header, body


def _table_cell(stem: str, row_key: str, column: str) -> float:
    """One cell, named by its row's leading labels and its column.

    A row is addressed by the slugs of its **label** cells joined with `-`
    (`fully_verifiable-cas`), because a table with two label columns has no
    single key and numbering the rows would break the moment one is added.
    Multi-row labels --- the agreement table leaves the stratum blank after its
    first row --- are carried down, the way a reader carries them.
    """
    header, body = _table_rows(stem)
    carried: list[str] = []
    matches: list[list[str]] = []
    for cells in body:
        labels = [
            _slug(cell) or (carried[index] if index < len(carried) else "")
            for index, cell in enumerate(cells)
        ]
        carried = labels
        # A key may name any PREFIX of the row's cells, numeric ones included.
        # It used to stop at the first figure, which made every row of an arm
        # share one key in `rq1_retrieval` --- 27 rows differing in budget and
        # cut-off, and the lookup answered with the first. D81's invisible
        # parameter, inside the checker meant to catch it.
        prefixes = {
            "-".join(label for label in labels[:width] if label)
            for width in range(1, len(labels) + 1)
        }
        if row_key in prefixes:
            matches.append(cells)
    if len(matches) > 1:
        raise KeyError(
            f"docs/tables/{stem}.tex has {len(matches)} rows under {row_key!r}: the key "
            "names a prefix several rows share, so the figure checked would not be the "
            "figure cited. Name more columns."
        )
    for cells in matches:
        if column not in header:
            raise KeyError(f"docs/tables/{stem}.tex has no column {column!r}")
        # `1\,721`, `1{,}721` and `1721` are the same figure in three
        # typographies, and which one a table uses is a decision of
        # `make_tables.py` rather than a claim about the number.
        raw = cells[header.index(column)]
        value = re.sub(r"\\,|\{,\}|\\%|\s", "", raw).strip()
        try:
            return float(value)
        except ValueError as exc:
            raise KeyError(f"{stem}:{row_key}:{column} is not a number: {value!r}") from exc
    raise KeyError(f"docs/tables/{stem}.tex has no row {row_key!r}")


#: A cell that holds a figure rather than a label.
_NUMERIC_CELL = re.compile(r"^[0-9][0-9.,{}]*$")


def _table_distinct(stem: str, column: str) -> float:
    """Quanti valori distinti e non vuoti porta una colonna.

    Le etichette che si ripetono lungo un blocco sono scritte una volta sola e
    poi lasciate vuote --- il lettore le porta giu' --- quindi contare le celle
    non vuote conta i blocchi, che e' cio' che la prosa chiama "casi".
    """
    header, body = _table_rows(stem)
    if column not in header:
        raise KeyError(f"docs/tables/{stem}.tex has no column {column!r}")
    index = header.index(column)
    seen = {cells[index].strip() for cells in body if index < len(cells) and cells[index].strip()}
    return float(len(seen))


def _namespaced(name: str) -> Callable[[], float]:
    """A probe for a marker that names a cell. Raises `KeyError` if it names
    nothing --- a mistyped namespace must not pass as unavailable."""
    head, _, rest = name.partition(":")
    parts = rest.split(":")
    if head == "corpus" and len(parts) == 2:
        document, column = parts
        return lambda: _cell("documents.csv", {"document_id": document}, column)
    if head == "bench" and len(parts) == 2:
        dataset, column = parts
        return lambda: _cell("benchmarks.csv", {"dataset": dataset}, column)
    if head == "pairs" and len(parts) == 4:
        document, antecedent, consequent, column = parts
        return lambda: _cell(
            "didactic_pairs.csv",
            {"document_id": document, "antecedent": antecedent, "consequent": consequent},
            column,
        )
    if head == "share" and len(parts) == 3:
        # One column over another of the same row. Chapter 3 states the answer-type
        # distribution as percentages, and each is one cell divided by the total.
        dataset, numerator, denominator = parts
        return lambda: (
            _cell("benchmarks.csv", {"dataset": dataset}, numerator)
            / _cell("benchmarks.csv", {"dataset": dataset}, denominator)
        )
    if head == "severance" and len(parts) == 3:
        document, chunk_size, column = parts
        return lambda: _cell(
            "severance_curve.csv",
            {"document_id": document, "chunk_size": chunk_size},
            column,
        )
    if head == "table" and len(parts) == 3:
        stem, row_key, column = parts
        return lambda: _table_cell(stem, row_key, column)
    if head == "tablecount" and len(parts) == 2:
        # Quante voci distinte porta una colonna di una tabella generata. Serve
        # dove la cifra della prosa e' il NUMERO DI RIGHE e non una cella: la
        # tabella delle discordanze elenca i casi, e «tre» e' la lunghezza
        # dell'elenco. Contarla invece di scriverla e' l'unico modo perche' la
        # prosa non si stacchi dalla tabella quando la corsa cambia.
        stem, column = parts
        return lambda: _table_distinct(stem, column)
    raise KeyError(f"no probe namespace {name!r}")


def resolve_probe(name: str) -> Callable[[], float]:
    """The recomputation a marker names. `KeyError` when it names none."""
    match = _PERCENT_SUFFIX.match(name)
    decimals: int | None = None
    if match is not None:
        name, decimals = match.group("base"), int(match.group("decimals"))

    inner = PROBES[name] if ":" not in name else _namespaced(name)
    if decimals is None:
        return inner
    return lambda: round(inner() * 100, decimals)


# ---------------------------------------------------------------------------
# Scanning
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Claim:
    """One marked number: what a document asserts about the repository."""

    file: str
    line: int
    probe: str
    stated: float | None  # None when no number precedes the marker
    raw: str
    #: LaTeX claims only: the paragraph the figure has to actually appear in.
    #: The LaTeX marker carries its own value --- it has to, because a single
    #: line of that chapter states four separate figures and "the number nearest
    #: the marker" cannot pick one. A marker carrying its own value would
    #: otherwise **verify itself**: probe and marker could agree perfectly while
    #: the sentence beside them said something else entirely. Checking that the
    #: figure is echoed in the prose is what closes that.
    echo_window: str | None = None
    #: The figure exactly as the marker spells it. Needed because a trailing zero
    #: is not recoverable from the value: `93.0` and `93` are the same number and
    #: different strings, and the chapter writes the first.
    stated_text: str = ""


def parse_number(text: str) -> int:
    """Read a figure written in either thousands convention.

    `1,068,908` and `1.068.908` are the same claim; which separator appears
    depends on whether the sentence around it is English or Italian, and the
    checker must not care.
    """
    return int(text.replace(".", "").replace(",", ""))


def scan_file_at(path: Path, label: str | None = None) -> Iterator[Claim]:
    """Read the markers out of any file.

    Takes a path rather than a repository-relative name so the checker can be
    exercised against a document written for the purpose --- a check that cannot
    be shown to fail is documentation, not a check.
    """
    if not path.is_file():
        return
    name = label if label is not None else str(path)
    in_fence = False
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            # Documentation showing the marker syntax is not making a claim.
            # D38's own entry demonstrates the syntax, and without this the
            # illustration was checked as if it were a figure --- so every change
            # to the suite would have demanded an edit to an example.
            continue
        for match in MARKER.finditer(line):
            # The figure taken is the one *nearest* the marker. A sentence
            # usually holds several; taking the first would check a different
            # claim, and the mismatch would read as a stale number rather than
            # as a mis-scan.
            found = NUMBER_BEFORE.search(line[: match.start()])
            yield Claim(
                file=name,
                line=number,
                probe=match.group(1),
                stated=parse_number(found.group(1)) if found else None,
                raw=line.strip(),
            )


def scan_file(relative: str) -> Iterator[Claim]:
    yield from scan_file_at(REPO / relative, label=relative)


# ---------------------------------------------------------------------------
# The LaTeX dialect
# ---------------------------------------------------------------------------


def parse_latex_number(text: str) -> float:
    """Read a figure written the way Chapter 3 writes them.

    Unambiguous, unlike the Markdown convention: the chapter is in English and
    groups thousands as `2{,}787`, so `{,}` is a separator and `.` is a decimal
    point. `parse_number` cannot be reused --- there `1.068.908` is one million,
    and that ambiguity is real in a file that is half Italian.
    """
    return float(text.replace("{,}", "").replace(",", ""))


def latex_renderings(value: float) -> list[str]:
    """Every way the chapter might legitimately print this figure."""
    if float(value).is_integer():
        whole = int(value)
        grouped = f"{whole:,}"
        return [str(whole), grouped, grouped.replace(",", "{,}")]
    return [str(value)]


def _echoed(value: float, window: str, literal: str = "") -> bool:
    """Whether the figure actually appears in the prose the marker introduces.

    Bounded on both sides so a marked `100` is not satisfied by the `100` inside
    `1{,}100`, and a marked `241` not by `2{,}412`.
    """
    candidates = latex_renderings(value)
    if literal:
        candidates.append(literal)
    for rendering in candidates:
        pattern = r"(?<![0-9.,}])" + re.escape(rendering) + r"(?!\{,\}|[.,]?[0-9])"
        if re.search(pattern, window):
            return True
    return False


def _paragraph_after(lines: list[str], start: int) -> str:
    """The prose a marker introduces: to the end of its paragraph.

    Not just the next line. Several figures often share one sentence --- one line
    of Chapter 3 states four --- so their markers stack above the paragraph and
    each has to be able to find its own figure anywhere inside it.
    """
    collected: list[str] = []
    for line in lines[start:]:
        if not line.strip():
            break
        if line.lstrip().startswith("%"):
            continue  # a neighbouring marker is not the prose being checked
        collected.append(line)
    return "\n".join(collected)


def scan_latex_file_at(path: Path, label: str | None = None) -> Iterator[Claim]:
    """Read the markers out of a `.tex` file.

    Takes a path, like `scan_file_at`, so the checker can be exercised against a
    document written for the purpose. A check that cannot be shown to fail is
    documentation.
    """
    if not path.is_file():
        return
    name = label if label is not None else str(path)
    lines = path.read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(lines, start=1):
        declared = LATEX_UNVERIFIABLE.match(line)
        if declared is not None:
            yield Claim(
                file=name,
                line=number,
                probe="unverifiable",
                stated=None,
                raw=declared.group(1),
            )
            continue
        match = LATEX_MARKER.match(line)
        if match is None:
            if LATEX_ANY_MARKER.match(line):
                yield Claim(
                    file=name,
                    line=number,
                    probe="malformed",
                    stated=None,
                    raw=line.strip(),
                )
            continue
        in_words = match.group(3) is not None
        yield Claim(
            file=name,
            line=number,
            probe=match.group(1),
            stated=parse_latex_number(match.group(2)),
            raw=line.strip(),
            echo_window=None if in_words else _paragraph_after(lines, number),
            stated_text=match.group(2),
        )


def scan_latex_file(relative: str) -> Iterator[Claim]:
    yield from scan_latex_file_at(REPO / relative, label=relative)


def scan(
    files: tuple[str, ...] = PROSE_FILES,
    latex_files: tuple[str, ...] = LATEX_PROSE_FILES,
) -> list[Claim]:
    claims = [claim for relative in files for claim in scan_file(relative)]
    claims += [claim for relative in latex_files for claim in scan_latex_file(relative)]
    return claims


# ---------------------------------------------------------------------------
# Checking
# ---------------------------------------------------------------------------


def _show(value: float | None) -> str:
    """A figure as the document would write it, not as Python stores it.

    `107304.0` in a mismatch message reads as a different number from the
    `107,304` in the prose, which is the last thing a report about wrong numbers
    should do."""
    if value is None:
        return "-"
    return str(int(value)) if float(value).is_integer() else str(value)


#: OK | MISMATCH | ECHO_MISSING | UNAVAILABLE | UNKNOWN_PROBE | NO_NUMBER |
#: UNVERIFIABLE. Only the first four and NO_NUMBER can be problems;
#: UNVERIFIABLE is a declaration and is reported separately.
PROBLEM_STATUSES = frozenset(
    {"MISMATCH", "ECHO_MISSING", "UNKNOWN_PROBE", "NO_NUMBER", "MALFORMED"}
)


@dataclass(frozen=True)
class Finding:
    claim: Claim
    status: str
    actual: float | None = None
    detail: str = ""

    def render(self) -> str:
        where = f"{self.claim.file}:{self.claim.line}"
        if self.status == "OK":
            return f"  OK           {where}  {self.claim.probe} = {_show(self.actual)}"
        if self.status == "MALFORMED":
            return (
                f"  MALFORMATO   {where}  si annuncia come marcatore e non lo e'\n"
                f"               {self.claim.raw[:100]}"
            )
        if self.status == "UNVERIFIABLE":
            return f"  DICHIARATA   {where}  non verificabile: {self.claim.raw[:80]}"
        if self.status == "MISMATCH":
            return (
                f"  MISMATCH     {where}\n"
                f"               dice {_show(self.claim.stated)}, e' {_show(self.actual)}"
                f"  ({self.claim.probe})\n"
                f"               {self.claim.raw[:100]}"
            )
        if self.status == "ECHO_MISSING":
            return (
                f"  NON CITATA   {where}\n"
                f"               il marcatore dice {_show(self.claim.stated)}"
                f" ({self.claim.probe}), ma la cifra non compare nel testo accanto\n"
                f"               {self.claim.raw[:100]}"
            )
        if self.status == "UNAVAILABLE":
            return f"  UNAVAILABLE  {where}  {self.claim.probe}: {self.detail}"
        if self.status == "NO_NUMBER":
            return f"  NO NUMBER    {where}  marker {self.claim.probe} has no figure before it"
        return f"  UNKNOWN      {where}  no probe named {self.claim.probe!r}"


def check(claims: list[Claim]) -> list[Finding]:
    """Resolve every claim, computing each probe at most once."""
    cache: dict[str, float | ProbeUnavailable] = {}
    findings: list[Finding] = []

    for claim in claims:
        if claim.probe == "unverifiable":
            findings.append(Finding(claim, "UNVERIFIABLE"))
            continue
        if claim.probe == "malformed":
            findings.append(Finding(claim, "MALFORMED"))
            continue
        try:
            probe = resolve_probe(claim.probe)
        except KeyError:
            findings.append(Finding(claim, "UNKNOWN_PROBE"))
            continue
        if claim.stated is None:
            findings.append(Finding(claim, "NO_NUMBER"))
            continue
        if claim.probe not in cache:
            try:
                cache[claim.probe] = probe()
            except ProbeUnavailable as exc:
                cache[claim.probe] = exc
            except KeyError as exc:
                # A namespace that resolved but names no such row or column: the
                # marker asks a question the schema cannot answer, which is the
                # same defect as naming no probe at all, not a missing checkout.
                findings.append(Finding(claim, "UNKNOWN_PROBE", detail=str(exc)))
                continue
            except Exception as exc:  # a broken probe is a finding, not a crash
                cache[claim.probe] = ProbeUnavailable(f"{type(exc).__name__}: {exc}")
        resolved = cache[claim.probe]
        if isinstance(resolved, ProbeUnavailable):
            findings.append(Finding(claim, "UNAVAILABLE", detail=str(resolved)))
        elif abs(resolved - claim.stated) > 1e-9:
            findings.append(Finding(claim, "MISMATCH", actual=resolved))
        elif claim.echo_window is not None and not _echoed(
            claim.stated, claim.echo_window, claim.stated_text
        ):
            # The probe agrees with the marker and the marker disagrees with the
            # sentence. Without this the LaTeX marker would be checking itself.
            findings.append(Finding(claim, "ECHO_MISSING", actual=resolved))
        else:
            findings.append(Finding(claim, "OK", actual=resolved))
    return findings


def unmarked_numbers(relative: str) -> int:
    """Numbers in a file that carry no marker.

    Reported, never failed. Most of them are decision ids, years, section
    numbers and ISBNs, which are not claims about the repository --- but a file
    whose count jumps is a file where someone added figures without saying how
    to check them, and that is worth seeing.
    """
    path = REPO / relative
    if not path.is_file():
        return 0
    total = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if path.suffix == ".tex" and line.lstrip().startswith("%"):
            continue  # a marker, or an author's comment: neither is prose
        stripped = MARKER.sub("", line)
        total += len(re.findall(r"\b[0-9]{2,}(?:\{,\}|[.,])?(?:[0-9]{3})*\b", stripped))
    return total


# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true", help="exit 1 on any mismatch")
    parser.add_argument("--quiet", action="store_true", help="print only problems")
    parser.add_argument(
        "--also",
        action="append",
        default=[],
        metavar="PATH",
        help="also scan this file (repeatable); untracked working notes go here",
    )
    args = parser.parse_args(argv)

    extra = tuple(
        path
        for path in (*os.environ.get(EXTRA_PROSE_ENV, "").split(os.pathsep), *args.also)
        if path
    )
    findings = check(scan(PROSE_FILES + extra))
    problems = [f for f in findings if f.status in PROBLEM_STATUSES]
    unavailable = [f for f in findings if f.status == "UNAVAILABLE"]
    declared = [f for f in findings if f.status == "UNVERIFIABLE"]

    for finding in findings:
        if args.quiet and finding.status in {"OK", "UNVERIFIABLE"}:
            continue
        print(finding.render())

    print()
    print(
        f"{len(findings)} claim verificate: "
        f"{sum(1 for f in findings if f.status == 'OK')} OK, "
        f"{len(problems)} da correggere, "
        f"{len(declared)} dichiarate non verificabili, "
        f"{len(unavailable)} non verificabili in questo checkout"
    )
    if unavailable:
        print(
            "  (manca una run di scripts/corpus_stats.py, o e' piu' vecchia del codice e "
            "dei dati che legge: rigenerala per renderle verificabili)"
        )
    for relative in PROSE_FILES + extra + LATEX_PROSE_FILES:
        marked = sum(1 for f in findings if f.claim.file == relative)
        if (REPO / relative).is_file():
            print(
                f"  {relative}: {marked} marcati, {unmarked_numbers(relative)} numeri non marcati"
            )

    return 1 if (problems and args.strict) else 0


if __name__ == "__main__":
    raise SystemExit(main())
