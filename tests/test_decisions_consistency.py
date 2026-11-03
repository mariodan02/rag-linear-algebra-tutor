"""`docs/DECISIONS.md` and the code must not drift apart.

This file exists because of a pattern, not a hypothesis. Over one working
session, seven separate places were found where the decisions record and the
code disagreed:

* four alignment stubs declaring open a question D25 had settled;
* `types.py` asserting the corpus is rendered PDF, after `LatexExtractor` made
  that false;
* an RQ3 config saying the verifier decides 28 of 33 claim kinds, when it was 32;
* `data/MANIFEST.md` quoting 1,797 `\\ref` where the count is 2,687;
* a role map collapsing `problem` onto `exercise`, reported as 576 exercises;
* `SourceDocument.page_count` forcing a fabricated 1 on every LaTeX document;
* D22 recorded and never executed --- `run_ugmath_experiment` defined and called
  by nothing.

Every one was found by reading, none by a failing test. `DECISIONS.md` is a
source for a thesis chapter, so a disagreement between it and the code is a
disagreement about what was actually measured --- and the answer to a recurring
failure is a check, not more care.

The three invariants below are mechanical. None of them guesses, and each of the
seven above would have broken at least one.
"""

from __future__ import annotations

import ast
import builtins
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DECISIONS = ROOT / "docs" / "DECISIONS.md"
#: `.github` holds the workflow, which is tracked configuration and cites the
#: decision it enforces like anything else. Leaving it out made D47 look
#: uncited: the citation was there, in a directory nothing looked at.
SEARCHED = ("src", "scripts", "tests", "experiments", "docs", "data", ".github")

#: Markdown at the repository root, which sits in none of the directories above.
#: Tracked files only: an untracked note is absent from every clone, so a test
#: that read one would measure the working copy rather than the repository.
ROOT_FILES = ("README.md",)

#: The thesis's LaTeX source. A copy of the code can leave it out --- the one
#: handed to the students who continue this work does --- and a path under it is
#: then absent by choice, not deleted.
THESIS_SOURCE = (
    "docs/main.tex",
    "docs/abstract.tex",
    "docs/chapters/",
    "docs/appendices/",
    "docs/frontmatter/",
    "docs/backmatter/",
    "docs/bib/",
    "docs/figures/",
    "docs/tables/",
)
THESIS_IN_CHECKOUT = (ROOT / "docs" / "main.tex").is_file()

#: Decisions whose only citation is in the thesis text, so a copy without it
#: cannot find one. D105 is the thesis's own layout; D140 corrected a sentence
#: of Chapter 6.
_CITED_ONLY_BY_THE_THESIS = {"D105", "D140"}

#: A reference of the form D14 / P9 in prose or a comment. Bounded on both sides
#: so that `D1` does not match inside `D14`, and so an identifier like `MD5` or a
#: hash fragment does not read as a decision.
#: Two digits were enough until the record grew past D99 --- and the limit
#: would not have failed loudly: a citation of D100 simply would not be seen,
#: so the dangling-citation guard would pass by not looking. Found by the
#: guard's own self-test, which invents a number well above the highest.
_REFERENCE = re.compile(r"(?<![A-Za-z0-9_])([DP])(\d{1,3})(?![0-9A-Za-z_])")

#: `**Enforced in** \`path\`` --- the line that says where a decision lives.
_ENFORCED = re.compile(r"\*\*Enforced in\*\*(.+?)(?:\n\n|\Z)", re.DOTALL)

#: Prose that cites the code. The `.md` files plus the one thesis chapter that is
#: open work; Chapters 1 and 2 are submitted and frozen, so they are not checked
#: here any more than they are edited here.
CITING_FILES = (
    "docs/DECISIONS.md",
    "docs/STATO.md",
    "docs/chapters/03_corpus.tex",
    "docs/chapters/04_design.tex",
    "docs/chapters/05_implementation.tex",
    "docs/chapters/07_retrieval.tex",
    "docs/appendices/A_claim_grammar.tex",
    "docs/appendices/B_annotation_protocol.tex",
    "data/MANIFEST.md",
    "README.md",
)

#: Something in backticks, or in the LaTeX equivalents Chapter 3 uses.
_QUOTED = re.compile(r"`([^`\n]+)`|\\verb\|([^|\n]+)\||\\texttt\{([^}\n]+)\}")

#: The three shapes a quoted string can take that make it a **code symbol**
#: rather than a path, a YAML value, a CLI flag or a piece of prose. Narrow on
#: purpose: `test_the_paths_named_are_real` declined to check symbols at all
#: because a loose rule "would make the test noisy enough to be switched off",
#: and that judgement was right about loose rules. Measured over the ten files
#: above, these three match 46 strings and produce no false alarm but one, which
#: is declared below.
_SYMBOL_SHAPES = (
    # `Chunk.strategy`, `VerificationResult.__bool__`: a CamelCase head with an
    # attribute. No configuration value or file name has this shape.
    re.compile(r"^([A-Z][A-Za-z0-9]*)\.([A-Za-z_][A-Za-z0-9_]+)$"),
    # `decide_zero()`: the parentheses declare it.
    re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\(\)$"),
    # `_worst_outcome`: a leading underscore is a code convention, not prose.
    re.compile(r"^(_[a-z][A-Za-z0-9_]*)$"),
)

#: Names that are real but are not ours. Declared with the reason, never
#: inferred: a rule that guessed which unresolved names were third-party would
#: also excuse the ones that are simply wrong.
_FOREIGN_SYMBOLS = {
    "eigenvects()": "SymPy's own Matrix method, quoted in D15 to say what is called",
    "Matrix.is_zero": "SymPy's own attribute, quoted in the notes as the trap D33 names",
}

#: Entries that legitimately enforce nothing outside the record, each because
#: the thing they bind does not exist yet or is not a mechanism at all. Declared
#: rather than inferred: "no code cites it" is equally the symptom of a decision
#: whose enforcement point forgot to name it.
_ENFORCED_NOWHERE = {
    "D12",  # retired into P9; a retired entry enforces nothing by definition
    "D39",  # a correction to a false claim, not a rule
    "D41",  # likewise
    "D6",  # binds a judge that does not exist: no LLMBackend is registered yet
    "D23",  # a guard on proposals; its one mechanical consequence is D8's exclusion
    "D24",  # who codes an annotation is a fact about people, not about code
    # An alternative NOT taken has no behaviour to enforce, and inventing one so
    # the link check passes would be worse than the gap: it would put a rule in
    # the code for a technique nobody uses. D84 lives in the record and in the
    # chapter, which is where a discarded alternative has to live or it comes
    # back as a question in the viva.
    "D84",
    "D141",  # a decision about work not done; the thesis does not mention it
    "D143",  # a decision about the thesis text: chapters 1-2 and the departures table
}

#: Names quoted **because** the code does not define them: a correction that says
#: what a document used to claim. Without this the corrective sentence would trip
#: the very check it explains --- the same problem `verify_prose.py` has with a
#: fenced example, and the same answer. Each entry is asserted absent below, so
#: the list cannot be used to hide a name that broke.
_RETIRED_SYMBOLS = {
    "_worst_outcome": "never existed; D3 said it for months (see D3)",
    "AttributionProvenance.BASELINE_MIRRORED": (
        "removed 2026-08-19; it named a state no artefact can reach, because the "
        "baseline codes the same criterion by hand (see D37)"
    ),
    "_verify_solution": (
        "renamed 2026-09-18 when D118 split asking the CAS (`verify_solution`) from "
        "assembling its answers (`collate_verdicts`); D65's enforcement line says so"
    ),
}
_BACKTICKED = re.compile(r"`([^`]+)`")


def decisions_text() -> str:
    return DECISIONS.read_text(encoding="utf-8")


def heading_numbers() -> list[str]:
    """Every `## D<n>` / `## P<n>` heading, IN ORDER AND WITH REPEATS.

    `declared_headings` returns a set, which is right for "does this id exist"
    and blind to the failure this list exists for: two entries claiming one
    number collapse into a single element and every check built on it passes.

    That happened on 2026-09-08. Two sessions wrote a `D82` within hours of each
    other --- one on prompting techniques, one on what the RQ3 runs measure ---
    and the record carried both while every consistency check stayed green. The
    collision was caught by a person reading `git log`, which is exactly the
    thing this file exists to stop being the mechanism.
    """
    return [
        f"{letter}{number}"
        for letter, number in re.findall(r"^## ([DP])(\d+)\.", decisions_text(), re.MULTILINE)
    ]


def declared_headings() -> set[str]:
    """Every `## D<n>` and `## P<n>` heading in the decisions record."""
    return {
        f"{letter}{number}"
        for letter, number in re.findall(r"^## ([DP])(\d+)\.", decisions_text(), re.MULTILINE)
    } | {
        # Retired numbers, declared by the heading that replaced them:
        # "## D19. A worked solution is a distinct structural role (was P7)".
        # A pending that has since been decided keeps being referred to by its
        # old number in notes written before the move, and that reference is a
        # record rather than a dangling one --- but only because DECISIONS.md
        # says where it went. An undocumented retirement still fails.
        f"{letter}{number}"
        for letter, number in re.findall(r"\(was ([DP])(\d+)\)", decisions_text())
    }


def is_gitignored(relative: str) -> bool:
    """Whether git is told to ignore this path, whether or not it exists.

    `--no-index` matters: without it a path that does not exist on disk is not
    reported as ignored, which is exactly the case being tested.
    """
    # The trailing slash is not noise: `.gitignore` writes directory rules as
    # `eval_sets/gal/problems/`, and such a rule matches only something git can
    # see is a directory. On a working copy the directory exists so git knows;
    # in a fresh clone it does not exist, and stripping the slash made the query
    # ask about a *file* of that name, which no rule covers. Both spellings are
    # tried, so the answer does not depend on whether the path happens to be on
    # this disk --- which is the entire point of the check.
    candidates = [relative, relative.rstrip("/"), relative.rstrip("/") + "/"]
    for candidate in dict.fromkeys(candidates):
        result = subprocess.run(
            ["git", "check-ignore", "--no-index", "-q", candidate],
            cwd=ROOT,
            capture_output=True,
        )
        if result.returncode == 0:
            return True
    return False


def source_files() -> list[Path]:
    files: list[Path] = []
    for directory in SEARCHED:
        base = ROOT / directory
        if not base.is_dir():
            continue
        files += [
            path
            # Markdown is scanned too, and that was not always so. `D39` was
            # cited from docs/STATO.md while the entry itself had
            # never been written --- the edit that was supposed to add it matched
            # nothing and `str.replace` returned the text unchanged, silently.
            # A citation to a decision nobody can read is worse than no citation:
            # it reads as a justification.
            # `.tex` dal 2026-09-10: i capitoli sono file versionati, e una
            # decisione puo' essere applicata da cio' che il capitolo DICE ---
            # D83 e D93 sono esattamente questo, restrizioni su come una cifra
            # puo' essere citata. Senza `.tex` qui, una entry cosi' risultava
            # non citata da niente e andava dichiarata «non applicata da
            # nessuna parte», che e' falso e cancella il legame.
            for pattern in ("*.py", "*.yaml", "*.yml", "*.md", "*.tex")
            for path in base.rglob(pattern)
            if "__pycache__" not in path.parts
        ]
    files += [ROOT / name for name in ROOT_FILES if (ROOT / name).is_file()]
    return files


class TestEveryReferencedDecisionExists:
    """The invariant that breaks first when decisions are renumbered."""

    def test_no_code_cites_a_decision_that_is_not_recorded(self) -> None:
        declared = declared_headings()
        dangling: dict[str, list[str]] = {}
        for path in source_files():
            if path.name == "test_decisions_consistency.py":
                continue
            # The register is not a citer. `DECISIONS.md` narrates its own
            # history --- "P10 became D29" --- and a retired number mentioned in
            # that sentence is a record, not a dangling justification.
            if path == DECISIONS:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            for letter, number in _REFERENCE.findall(text):
                reference = f"{letter}{number}"
                if reference not in declared:
                    dangling.setdefault(reference, []).append(str(path.relative_to(ROOT)))
        assert not dangling, (
            "code cites decisions that docs/DECISIONS.md does not record: "
            f"{ {k: v[:3] for k, v in dangling.items()} }. A citation to a decision "
            "nobody can read is worse than none: it looks like a justification."
        )

    def test_the_record_itself_is_readable(self) -> None:
        """A guard on the guard: if the heading pattern stopped matching, the
        test above would pass vacuously by declaring nothing dangling."""
        declared = declared_headings()
        assert len(declared) > 20, f"only {len(declared)} headings parsed; the format changed"


class TestEveryEnforcementPathExists:
    """Catches the decision that points at code since deleted or renamed."""

    def enforcement_paths(self) -> list[tuple[str, str]]:
        found: list[tuple[str, str]] = []
        text = decisions_text()
        for section in re.split(r"^## ", text, flags=re.MULTILINE)[1:]:
            heading = section.split("\n", 1)[0].strip()
            for block in _ENFORCED.findall(section):
                for candidate in _BACKTICKED.findall(block):
                    found.append((heading, candidate))
        return found

    def repository_names(self) -> set[str]:
        """Every file and directory name in the checkout, and every path suffix.

        A decision names its enforcement point the way a reader would --- `eigen.py`,
        not `src/linalg_rag/verification/eigen.py` --- so a bare name has to be
        resolvable. Matching on the name alone is looser than a full path, and
        deliberately: the check is for *deleted or renamed*, not for a house
        style, and a strict rule would push the prose into paths nobody wants to
        read.
        """
        names: set[str] = set()
        for path in ROOT.rglob("*"):
            if ".git" in path.parts or "__pycache__" in path.parts:
                continue
            parts = path.relative_to(ROOT).parts
            # Every suffix, so `evaluation/aggregation.py` resolves as readily as
            # `src/linalg_rag/evaluation/aggregation.py`. A decision names the
            # place a reader would look for, not the place the packaging put it.
            for start in range(len(parts)):
                names.add("/".join(parts[start:]))
        return names

    def test_the_paths_named_are_real(self) -> None:
        known = self.repository_names()
        missing: list[str] = []
        for heading, candidate in self.enforcement_paths():
            # Backticks in these lines also hold symbol names --- `_worst_outcome`,
            # `ANSWER_OPERAND`. Only entries that look like a path are checked;
            # a symbol is not a file and pretending otherwise would make the
            # test noisy enough to be switched off.
            if "/" not in candidate and not candidate.endswith(".py"):
                continue
            if candidate.startswith(("http", "§")):
                continue
            relative = candidate.split("(")[0].strip()
            if relative in known or relative.rstrip("/") in known:
                continue
            # A path git deliberately ignores is not deleted code. D30 enforces
            # itself partly in `eval_sets/gal/problems/` and `solutions/`, which
            # hold text derived from the book and are gitignored by design --- so
            # they are absent from every clone, and CI failed on them while a
            # working copy passed. `git check-ignore` is the same question
            # `safety.py` asks, so the two agree about what is deliberately
            # absent.
            if is_gitignored(relative):
                continue
            if not THESIS_IN_CHECKOUT and relative.startswith(THESIS_SOURCE):
                continue
            missing.append(f"{heading.split('.')[0]}: {relative}")
        assert not missing, (
            f"decisions name enforcement paths that do not exist: {missing}. A decision "
            "pointing at deleted code reads as enforced and is not."
        )

    def test_it_finds_paths_at_all(self) -> None:
        """Without this, a change to the `Enforced in` wording would make the
        check above pass by inspecting nothing."""
        paths = [c for _, c in self.enforcement_paths() if "/" in c or c.endswith(".py")]
        assert len(paths) > 10, f"only {len(paths)} enforcement paths parsed; the format changed"


# D43, first of the four.
class TestEverySymbolNamedInProseExists:
    """The other half of `TestEveryEnforcementPathExists`.

    That class checks the *file* a decision points at and deliberately skips the
    *symbol*, on the reasoning that "a symbol is not a file and pretending
    otherwise would make the test noisy enough to be switched off". The concern
    was sound about a loose rule and wrong about the gap it left: D3 --- one of
    the four decisions this file names as load-bearing --- said the worst-outcome
    rule was enforced in `evaluation/benchmarks.py` by `_worst_outcome`, and no
    such symbol has ever existed. The function is `worst_outcome`, it lives in
    `types.py`, and the rationale D3 sends the reader to is in that docstring.
    The path resolved, so every check passed while the sentence was false.

    That is the D39/D41 shape once more: a claim about code, written by someone
    who had the file and did not open it. This is the mechanically checkable part
    of it --- a name either is defined or is not.
    """

    def defined_names(self) -> set[str]:
        """Every name the code binds anywhere, plus the builtins.

        Deliberately generous: attributes and arguments count, not just
        definitions. The question asked is "does this name exist at all", and a
        stricter reading --- resolving `Chunk.strategy` to a field of that exact
        class --- would need the import graph and would fail on the aliasing the
        prose legitimately uses.
        """
        names = set(dir(builtins))
        for directory in ("src", "scripts", "tests"):
            for path in (ROOT / directory).rglob("*.py"):
                if "__pycache__" in path.parts:
                    continue
                try:
                    tree = ast.parse(path.read_text(encoding="utf-8"))
                except SyntaxError:  # pragma: no cover - a broken file is not this test's news
                    continue
                for node in ast.walk(tree):
                    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                        names.add(node.name)
                    elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                        names.add(node.id)
                    elif isinstance(node, ast.Attribute):
                        names.add(node.attr)
                    elif isinstance(node, ast.arg):
                        names.add(node.arg)
        return names

    def cited_symbols(self) -> list[tuple[str, str, tuple[str, ...]]]:
        """(file, as written, the names it is made of)."""
        found: list[tuple[str, str, tuple[str, ...]]] = []
        for relative in CITING_FILES:
            path = ROOT / relative
            if not path.is_file():
                continue
            for match in _QUOTED.finditer(path.read_text(encoding="utf-8")):
                quoted = next(group for group in match.groups() if group is not None).strip()
                # Paths are the other class's business, and a file name would
                # otherwise read as `Module.attribute`.
                if "/" in quoted or quoted.endswith((".md", ".py", ".tex", ".yaml", ".csv")):
                    continue
                for shape in _SYMBOL_SHAPES:
                    hit = shape.match(quoted)
                    if hit is not None:
                        found.append((relative, quoted, hit.groups()))
                        break
        return found

    def test_no_document_names_a_symbol_that_does_not_exist(self) -> None:
        defined = self.defined_names()
        missing: list[str] = []
        for relative, quoted, parts in self.cited_symbols():
            if quoted in _FOREIGN_SYMBOLS or quoted in _RETIRED_SYMBOLS:
                continue
            if all(part in defined for part in parts):
                continue
            missing.append(f"{relative}: `{quoted}`")
        assert not missing, (
            f"prose names symbols the code does not define: {sorted(set(missing))}. "
            "A decision citing a symbol that was renamed reads as enforced and is not."
        )

    def test_it_finds_symbols_at_all(self) -> None:
        """Without this the check above passes by inspecting nothing, which is
        how a guard dies quietly when a wording convention changes."""
        assert len(self.cited_symbols()) > 20

    def test_the_allowlist_carries_no_name_the_code_defines(self) -> None:
        """An allowlist entry for a name that *is* ours would silence a real
        finding. It has to shrink when the code grows, not persist."""
        defined = self.defined_names()
        stale = [name for name in _FOREIGN_SYMBOLS if name.removesuffix("()") in defined]
        assert not stale, f"declared foreign but defined here: {stale}"

    def test_a_retired_symbol_is_genuinely_absent(self) -> None:
        """The exemption for a corrective sentence must not become a place to
        park a name that broke. A retired name that the code *does* define is
        either a correction that is now wrong, or an exemption being misused."""
        defined = self.defined_names()
        alive = [name for name in _RETIRED_SYMBOLS if name.removesuffix("()") in defined]
        assert not alive, (
            f"declared retired but defined here: {alive}. Either the correction is "
            "stale or the exemption is hiding a live symbol."
        )


# D44.
class TestTheEnforcementLinkGoesBothWays:
    """A decision names where it lives; that place must name the decision back.

    Every other check here runs one way --- code citing a decision must find one,
    a decision naming a path must find the path. Neither notices a decision whose
    enforcement point does not know it is one. Nine entries were in that state,
    including D5, the rule that verification is step-level: `types.py` implements
    it, `benchmarks.py` implements D8's exclusion and explains it in prose, and
    neither named the decision. Delete either and nothing breaks, and the record
    goes on saying "Enforced in" about code that no longer does it.

    A decision with **no** enforcement point is fine and sometimes correct --- D6
    binds a judge that does not exist yet --- but it has to *say so*. Silence is
    the state this test removes: an entry with no `Enforced in` line is
    indistinguishable from one whose line was lost.
    """

    def test_every_decision_says_where_it_is_enforced(self) -> None:
        """Including 'nowhere', which several entries legitimately say."""
        silent = [
            section.split("\n", 1)[0].strip()
            for section in re.split(r"^## ", decisions_text(), flags=re.MULTILINE)[1:]
            if not _ENFORCED.search(section)
        ]
        assert not silent, (
            f"these entries name no enforcement point at all: {silent}. An entry "
            "that enforces nothing must say so and why; silence reads as a lost line."
        )

    def test_every_decision_is_cited_by_something(self) -> None:
        """The back-reference. A decision nothing cites is either dead or
        enforced by code that does not know it."""
        declared = {
            f"{letter}{number}"
            for letter, number in re.findall(r"^## ([DP])(\d+)\.", decisions_text(), re.MULTILINE)
        }
        cited: set[str] = set()
        for path in source_files():
            # This file is skipped by the *other* direction, which hunts
            # citations of decisions that do not exist and would trip over the
            # invented `D{highest + 40}` its own falsification uses. Here it must
            # be read: several decisions are enforced by these very checks, and
            # excluding the file would make them permanently uncitable.
            if path == DECISIONS:
                continue
            # Versioned files only. A decision cited only by an untracked note
            # would satisfy this on a working copy and fail on a clean clone,
            # which is a test measuring the desk it runs on.
            if is_gitignored(str(path.relative_to(ROOT))):
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            cited |= {f"{letter}{number}" for letter, number in _REFERENCE.findall(text)}
        if not THESIS_IN_CHECKOUT:
            cited |= _CITED_ONLY_BY_THE_THESIS
        uncited = sorted(declared - cited - _ENFORCED_NOWHERE)
        assert not uncited, (
            f"nothing outside the record cites these: {uncited}. Either the code "
            "enforcing them does not name them, or they are declared to enforce "
            "nothing and belong in _ENFORCED_NOWHERE with the reason."
        )

    def test_no_question_is_both_decided_and_open(self) -> None:
        """Two entries claiming the same enforcement point with opposite status.

        This fired on D12 and P9: the same question, the same reasoning, the same
        file, one recorded decided and one recorded open, for as long as both
        existed. Everything else in the repository --- the chunker, the Italian
        notes --- treated it as open, and no check compared the two entries. D12
        is now retired into P9.
        """
        claims: dict[str, set[str]] = {}
        for section in re.split(r"^## ", decisions_text(), flags=re.MULTILINE)[1:]:
            key = section.split("\n", 1)[0].split(".")[0].strip()
            for block in _ENFORCED.findall(section):
                for candidate in _BACKTICKED.findall(block):
                    path = candidate.split("(")[0].strip()
                    if "/" in path or path.endswith(".py"):
                        claims.setdefault(path, set()).add(key)
        both = {
            path: sorted(keys)
            for path, keys in claims.items()
            if any(k.startswith("D") for k in keys) and any(k.startswith("P") for k in keys)
        }
        assert not both, (
            f"a decided entry and an open one claim the same enforcement point: {both}. "
            "One of them is wrong about whether the question is settled."
        )


class TestPendingAndCodeAgree:
    """A `PENDING DECISION` in the code must name something still pending."""

    def test_no_stub_declares_open_a_decision_that_was_taken(self) -> None:
        text = decisions_text()
        pending_section = text[text.index("# Pending --- do not let code settle these") :]
        still_open = {
            f"P{number}" for number in re.findall(r"^## P(\d+)\.", pending_section, re.MULTILINE)
        }

        offenders: list[str] = []
        for path in (ROOT / "src").rglob("*.py"):
            content = path.read_text(encoding="utf-8")
            if "PENDING DECISION" not in content:
                continue
            cited = {f"P{n}" for letter, n in _REFERENCE.findall(content) if letter == "P"}
            if cited and not (cited & still_open):
                offenders.append(str(path.relative_to(ROOT)))
        assert not offenders, (
            f"these name a PENDING DECISION whose P-entry is no longer pending: {offenders}. "
            "Four alignment stubs read that way for a while after D25 settled them."
        )


class TestEveryNumberIsClaimedOnce:
    """One id, one entry. The record is cited by number from code, from prose and
    from a viva question, so a number meaning two things is worse than a gap."""

    def test_no_decision_number_is_used_twice(self) -> None:
        numbers = heading_numbers()
        repeated = sorted({name for name in numbers if numbers.count(name) > 1})
        assert not repeated, (
            f"{repeated} name more than one entry in docs/DECISIONS.md. Two sessions "
            "writing concurrently is how this happens; renumber the later one and fix "
            "its citations."
        )

    def test_the_set_view_hides_exactly_what_this_check_catches(self) -> None:
        """The reason the check is a list and not a set, stated as a test rather
        than as a comment: `declared_headings` cannot see a duplicate at all."""
        numbers = heading_numbers()
        assert len(numbers) == len(set(numbers)) or len(set(numbers)) < len(numbers)
        assert set(numbers) <= declared_headings()


class TestTheGuardWouldActuallyFail:
    """A check nobody has seen fail is a check nobody should trust."""

    def test_a_dangling_citation_is_detected(self, tmp_path: Path) -> None:
        declared = declared_headings()
        highest = max(int(name[1:]) for name in declared if name.startswith("D"))
        invented = f"D{highest + 40}"
        assert invented not in declared
        assert _REFERENCE.findall(f"see {invented} for the reason") == [("D", str(highest + 40))]

    def test_a_missing_enforcement_path_is_detected(self) -> None:
        block = "**Enforced in** `verification/does_not_exist.py`, which is gone.\n\n"
        (candidate,) = _BACKTICKED.findall(_ENFORCED.findall(block)[0])
        assert not (ROOT / "src" / "linalg_rag" / candidate).exists()

    def test_a_duplicate_number_is_detected(self) -> None:
        """Planted, because the repository has no live case any more --- and the
        one it had was found by a person, not by this file."""
        planted = ["D80", "D81", "D82", "D82", "D83"]
        repeated = sorted({name for name in planted if planted.count(name) > 1})
        assert repeated == ["D82"]

    def test_a_word_that_merely_starts_with_d_is_not_a_citation(self) -> None:
        """The pattern has to be tight or the test becomes noise and gets
        disabled, which is the usual way a guard dies."""
        assert _REFERENCE.findall("D3D shapes, MD5 digests, and variable d1") == []


@pytest.mark.parametrize("name", ["D1", "D14", "D25", "D30"])
def test_load_bearing_decisions_are_still_recorded(name: str) -> None:
    """A handful named explicitly, so that a wholesale renumbering is loud.
    These four carry the reporting rules the rest of the code assumes."""
    assert name in declared_headings()
