"""The numbers in this repository's prose, checked against the repository.

`tests/test_decisions_consistency.py` keeps `DECISIONS.md` and the code agreeing
about **paths and decision ids**. It does not read a single number, and the
numbers are where the damage has actually happened: `1,107,887` sat in the
working notes as the corpus size and matched nothing --- not the extracted body,
not the raw sources, not the bytes on disk --- while the claim it supported (the
corpus overruns a 200k window) stayed true. That is the shape of the dangerous
error here: **a wrong figure backing a right conclusion has nothing to trip
over.**

So this closes the other half. The first thing it caught, within a minute of
existing, was a `896 tests` figure in the working notes against a real 1018.

Two properties this file has to keep, because without them it is theatre:

* it must **fail** when a marked figure is wrong. `TestTheCheckerActuallyChecks`
  falsifies one and asserts the failure;
* a probe that cannot run must not read as a pass. Corpus figures come from
  `results/`, which is not versioned; on a checkout without a `corpus_stats` run
  they are reported UNAVAILABLE, counted, and never silently green.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parent.parent

#: The prose files git tracks. The checker also scans gitignored working notes
#: when they happen to be present, but nothing may *assert* on those: they are
#: absent in CI, and a test that depends on them measures the working copy
#: rather than the repository.
VERSIONED_PROSE = (
    "docs/STATO.md",
    "docs/DECISIONS.md",
    "data/MANIFEST.md",
    "README.md",
)

#: The thesis text under the LaTeX dialect. Split out because the figures here
#: are the ones that face a defence committee, and until 2026-08-18 not one of
#: them was checked by anything: ninety-odd numbers typed by hand from a script's
#: output, with three generated tables around them.
VERSIONED_LATEX = ("docs/chapters/03_corpus.tex", "docs/chapters/06_reliability.tex")  # D42


def _load() -> ModuleType:
    path = REPO / "scripts" / "verify_prose.py"
    spec = importlib.util.spec_from_file_location("verify_prose", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


verify_prose = _load()


@pytest.fixture(scope="module")
def findings():  # type: ignore[no-untyped-def]
    """Every marked claim in the repository, resolved once."""
    return verify_prose.check(verify_prose.scan())


class TestTheProseAgreesWithTheRepository:
    def test_no_marked_figure_is_wrong(self, findings) -> None:  # type: ignore[no-untyped-def]
        wrong = [f for f in findings if f.status == "MISMATCH"]
        assert not wrong, "\n" + "\n".join(f.render() for f in wrong)

    def test_every_marker_names_a_probe_that_exists(self, findings) -> None:  # type: ignore[no-untyped-def]
        """A marker naming nothing is a document claiming a check that does not
        happen --- worse than no marker, because it reads as verified."""
        unknown = [f for f in findings if f.status == "UNKNOWN_PROBE"]
        assert not unknown, "\n" + "\n".join(f.render() for f in unknown)

    def test_every_marker_has_a_figure_before_it(self, findings) -> None:  # type: ignore[no-untyped-def]
        orphan = [f for f in findings if f.status == "NO_NUMBER"]
        assert not orphan, "\n" + "\n".join(f.render() for f in orphan)

    def test_no_marked_figure_is_missing_from_the_prose(self, findings) -> None:  # type: ignore[no-untyped-def]
        """The LaTeX marker carries its own value, so it could agree with the
        probe while the sentence beside it said something else. This is the check
        that stops it verifying itself."""
        silent = [f for f in findings if f.status == "ECHO_MISSING"]
        assert not silent, "\n" + "\n".join(f.render() for f in silent)

    def test_no_marker_is_malformed(self, findings) -> None:  # type: ignore[no-untyped-def]
        """A line announcing itself as a marker and parsing as none.

        Not hypothetical: five markers naming `answer_type_NV` were skipped in
        silence by a pattern that allowed no capital letters, and a skipped
        marker is indistinguishable, by eye, from a passing one."""
        malformed = [f for f in findings if f.status == "MALFORMED"]
        assert not malformed, "\n" + "\n".join(f.render() for f in malformed)

    def test_chapter_three_is_actually_covered(self, findings) -> None:  # type: ignore[no-untyped-def]
        """The guard against the chapter's markers being dropped wholesale.

        A lower bound, like the one below: prose may be added, but the chapter
        cannot quietly go back to being unchecked."""
        if not (REPO / VERSIONED_LATEX[0]).is_file():
            pytest.skip("the thesis text is not in this checkout")
        marked = [f for f in findings if f.claim.file in VERSIONED_LATEX]
        assert len(marked) >= 100, (
            f"only {len(marked)} markers in the thesis text; Chapter 3's figures "
            "are the ones that reach the committee"
        )

    def test_something_is_actually_being_checked(self, findings) -> None:  # type: ignore[no-untyped-def]
        """The guard against the whole file passing because every marker was
        deleted.

        Counted over **versioned** files only. Untracked working notes may
        carry markers on a working copy and do not exist in CI or in a fresh
        clone, so a bound that included them passed here and failed there. A
        test whose result depends on which untracked files happen to be present
        is not testing the repository.

        A lower bound rather than an exact count, so that adding prose does not
        break it.
        """
        versioned = [f for f in findings if f.claim.file in VERSIONED_PROSE]
        assert len(versioned) >= 30, (
            f"only {len(versioned)} marked figures in versioned prose; markers have "
            "been removed, or the scan stopped finding them"
        )


class TestTheCheckerActuallyChecks:
    """A checker that cannot fail is documentation, not a check."""

    def falsify(self, tmp_path: Path, stated: str, probe: str) -> list[object]:
        document = tmp_path / "fake.md"
        document.write_text(f"the repository has {stated}<!--verify:{probe}--> of them\n")
        claims = list(verify_prose.scan_file_at(document))
        return verify_prose.check(claims)

    def test_a_wrong_figure_is_a_mismatch(self, tmp_path: Path) -> None:
        (finding,) = self.falsify(tmp_path, "999999", "decisions_recorded")
        assert finding.status == "MISMATCH"
        assert finding.actual == verify_prose.probe_decisions_recorded()

    def test_the_right_figure_passes(self, tmp_path: Path) -> None:
        """The control: it must not fail on everything."""
        actual = verify_prose.probe_decisions_recorded()
        (finding,) = self.falsify(tmp_path, str(actual), "decisions_recorded")
        assert finding.status == "OK"

    def test_an_unknown_probe_is_a_finding_not_a_pass(self, tmp_path: Path) -> None:
        (finding,) = self.falsify(tmp_path, "12", "no_such_probe")
        assert finding.status == "UNKNOWN_PROBE"

    def test_a_probe_that_cannot_run_is_not_a_pass(self, tmp_path: Path) -> None:
        """The property that keeps the corpus figures honest on a fresh clone,
        where `results/` does not exist. Reporting them OK would be this
        script's own failure mode, one level up."""
        document = tmp_path / "fake.md"
        document.write_text("the corpus has 5<!--verify:broken_probe--> of them\n")

        def unavailable() -> int:
            raise verify_prose.ProbeUnavailable("no corpus run in this checkout")

        verify_prose.PROBES["broken_probe"] = unavailable
        try:
            (finding,) = verify_prose.check(list(verify_prose.scan_file_at(document)))
        finally:
            del verify_prose.PROBES["broken_probe"]
        assert finding.status == "UNAVAILABLE"
        assert finding.status != "OK"
        assert "no corpus run" in finding.detail

    def test_a_probe_that_raises_something_else_does_not_crash_the_run(
        self, tmp_path: Path
    ) -> None:
        """One broken probe must not take the other fifty with it."""
        document = tmp_path / "fake.md"
        document.write_text("x 5<!--verify:exploding-->\n")

        def explode() -> int:
            raise ZeroDivisionError("boom")

        verify_prose.PROBES["exploding"] = explode
        try:
            (finding,) = verify_prose.check(list(verify_prose.scan_file_at(document)))
        finally:
            del verify_prose.PROBES["exploding"]
        assert finding.status == "UNAVAILABLE"
        assert "ZeroDivisionError" in finding.detail


class TestReadingTheFigures:
    @pytest.mark.parametrize(
        ("written", "expected"),
        [
            ("1018", 1018),
            ("1,068,908", 1068908),
            ("1.068.908", 1068908),
            ("2,687", 2687),
        ],
    )
    def test_both_thousands_conventions_read_the_same(self, written: str, expected: int) -> None:
        """The prose here is part English and part Italian, and the same claim
        appears under both conventions. A checker that read one would report the
        other as wrong."""
        assert verify_prose.parse_number(written) == expected

    def test_the_figure_taken_is_the_one_nearest_the_marker(self, tmp_path: Path) -> None:
        """A sentence usually has several numbers. Taking the first would check
        the wrong claim, and silently: the mismatch would look like a stale
        figure rather than a mis-scan."""
        document = tmp_path / "fake.md"
        document.write_text("of 33 kinds, 32<!--verify:claim_kinds_supported--> dispatch\n")
        (claim,) = verify_prose.scan_file_at(document)
        assert claim.stated == 32

    def test_two_markers_on_one_line_are_both_read(self, tmp_path: Path) -> None:
        document = tmp_path / "fake.md"
        document.write_text(
            "32<!--verify:claim_kinds_supported--> of 33<!--verify:claim_kinds_total--> kinds\n"
        )
        claims = list(verify_prose.scan_file_at(document))
        assert [c.stated for c in claims] == [32, 33]


class TestTheLatexDialect:
    """The thesis text is checked by the same machinery under a `%` marker.

    Everything here falsifies something. The dialect is not a cosmetic variant:
    it carries its own value, because one line of Chapter 3 states four separate
    figures and "the number nearest the marker" cannot choose between them --- and
    a marker carrying its own value is a marker that can agree with itself while
    the sentence beside it drifts.
    """

    def write(self, tmp_path: Path, body: str) -> Path:
        document = tmp_path / "fake.tex"
        document.write_text(body)
        return document

    def check(self, tmp_path: Path, body: str) -> list[object]:
        return verify_prose.check(list(verify_prose.scan_latex_file_at(self.write(tmp_path, body))))

    def test_a_right_figure_passes(self, tmp_path: Path) -> None:
        """The control. Without it the rest could pass by failing on everything."""
        actual = verify_prose.probe_decisions_recorded()
        (finding,) = self.check(
            tmp_path, f"% verify: decisions_recorded = {actual}\nThere are {actual} of them.\n"
        )
        assert finding.status == "OK"

    def test_a_wrong_figure_is_a_mismatch(self, tmp_path: Path) -> None:
        (finding,) = self.check(
            tmp_path, "% verify: decisions_recorded = 999999\nThere are 999999 of them.\n"
        )
        assert finding.status == "MISMATCH"

    def test_a_figure_the_prose_no_longer_states_is_caught(self, tmp_path: Path) -> None:
        """The marker agrees with the repository and the sentence does not.

        This is the failure the `.md` dialect cannot have, because there the
        figure *is* read out of the sentence. Here it has to be checked
        separately, or the marker verifies itself.
        """
        actual = verify_prose.probe_decisions_recorded()
        (finding,) = self.check(
            tmp_path, f"% verify: decisions_recorded = {actual}\nThe prose drifted to 12.\n"
        )
        assert finding.status == "ECHO_MISSING"

    def test_a_mistyped_namespace_is_not_a_pass(self, tmp_path: Path) -> None:
        """A namespace that names nothing must not read as merely unavailable.

        Checked on the *shape* --- an unknown head, or the wrong number of parts
        --- because that is decidable without any data. The column-level case is
        below and cannot be: which columns exist is a fact about the CSV.
        """
        for marker in (
            "% verify: nosuchnamespace:a:b = 5",
            "% verify: corpus:only_one_part = 5",
            "% verify: pairs:doc:too:many:parts:here = 5",
        ):
            (finding,) = self.check(tmp_path, f"{marker}\nAbout 5.\n")
            assert finding.status == "UNKNOWN_PROBE", marker

    def test_a_mistyped_column_is_not_a_pass(self, tmp_path: Path) -> None:
        """A namespace whose head is right and whose column is not.

        **Needs a `corpus_stats` run**, and skips without one, because the set of
        columns is read from the CSV --- there is nowhere else it could come from.
        The consequence is worth stating plainly: on a checkout with no run, a
        mistyped column reports UNAVAILABLE rather than UNKNOWN_PROBE. It is not
        excused, it is undecided, which is the same answer this checker gives
        everywhere else about a question it cannot reach.
        """
        try:
            verify_prose._corpus_run()
        except verify_prose.ProbeUnavailable as exc:
            pytest.skip(str(exc))
        (finding,) = self.check(
            tmp_path, "% verify: corpus:gal_algebra_lineare_2ed:no_such_column = 5\nAbout 5.\n"
        )
        assert finding.status == "UNKNOWN_PROBE"

    def test_a_marker_that_does_not_parse_is_reported(self, tmp_path: Path) -> None:
        """A line announcing itself as a marker and parsing as none must not be
        skipped in silence: that is how five real markers went unread."""
        (finding,) = self.check(tmp_path, "% verify: this is not a marker\nSomething, 5.\n")
        assert finding.status == "MALFORMED"

    def test_a_figure_stated_in_words_still_checks_its_value(self, tmp_path: Path) -> None:
        """`in-words` waives the echo, never the recomputation."""
        (ok,) = self.check(
            tmp_path, "% verify: theory_book_index_probe = 0 in-words\nNo index entries at all.\n"
        )
        assert ok.status == "UNKNOWN_PROBE"  # the name is fake; the point is it was parsed

        actual = verify_prose.probe_decisions_recorded()
        (good,) = self.check(
            tmp_path, f"% verify: decisions_recorded = {actual} in-words\nQuite a few of them.\n"
        )
        assert good.status == "OK"
        (bad,) = self.check(
            tmp_path, "% verify: decisions_recorded = 999999 in-words\nQuite a few of them.\n"
        )
        assert bad.status == "MISMATCH"

    def test_a_declared_unverifiable_figure_is_not_a_problem_and_not_a_pass(
        self, tmp_path: Path
    ) -> None:
        (finding,) = self.check(
            tmp_path, "% verify: unverifiable -- an estimate\nRoughly nine tenths.\n"
        )
        assert finding.status == "UNVERIFIABLE"
        assert finding.status not in verify_prose.PROBLEM_STATUSES
        assert finding.status != "OK"

    @pytest.mark.parametrize(
        ("written", "expected"),
        [("2{,}787", 2787.0), ("241", 241.0), ("15.6", 15.6), ("1{,}068{,}908", 1068908.0)],
    )
    def test_the_chapter_convention_is_read_unambiguously(
        self, written: str, expected: float
    ) -> None:
        """`{,}` groups thousands and `.` is a decimal point. The Markdown parser
        cannot be reused: there `1.068.908` is one million, and that ambiguity is
        real in a file that is half Italian."""
        assert verify_prose.parse_latex_number(written) == expected

    def test_a_negative_figure_is_a_marker_and_its_sign_is_part_of_it(self) -> None:
        """A difference is negative as often as not; the sign is read, and the
        prose has to state it."""
        match = verify_prose.LATEX_MARKER.match("% verify: table:x:row:d = -0.012")
        assert match is not None and verify_prose.parse_latex_number(match.group(2)) == -0.012
        assert verify_prose._echoed(-0.012, "a difference of $-0.012$", "-0.012")
        assert not verify_prose._echoed(-0.012, "a difference of 0.013", "-0.012")

    def test_a_figure_is_not_echoed_by_a_larger_number_containing_it(self) -> None:
        """`100` must not be satisfied by the `100` inside `1{,}100`, or the echo
        check would pass on figures the prose never states."""
        assert not verify_prose._echoed(100, "across 1{,}100 problems")
        assert verify_prose._echoed(100, "the book contains 100 problems")

    def test_a_percentage_keeps_the_zero_the_chapter_writes(self) -> None:
        """`93.0` and `93` are the same number and different strings, and the
        chapter writes the first."""
        assert verify_prose._echoed(93.0, "is 93.0\\% symbolically readable", "93.0")

    def test_markers_stacked_above_a_paragraph_each_find_their_own_figure(
        self, tmp_path: Path
    ) -> None:
        """One line of Chapter 3 states four figures, so their markers stack and
        the window has to be the paragraph, not the next line."""
        recorded = verify_prose.probe_decisions_recorded()
        pending = verify_prose.probe_decisions_pending()
        findings = self.check(
            tmp_path,
            f"% verify: decisions_recorded = {recorded}\n"
            f"% verify: decisions_pending = {pending}\n"
            f"It records {recorded} decisions and\n"
            f"{pending} still open.\n",
        )
        assert [f.status for f in findings] == ["OK", "OK"]


class TestFencedExamplesAreNotClaims:
    """Documentation showing the marker syntax is not asserting a figure.

    D38's own entry demonstrates the syntax. Scanned naively it read as a live
    claim, so every change to the suite would have demanded an edit to an
    illustration --- and an example that has to be kept numerically current is an
    example nobody keeps current.
    """

    def test_a_marker_inside_a_fence_is_ignored(self, tmp_path: Path) -> None:
        document = tmp_path / "fake.md"
        document.write_text(
            "real 5<!--verify:decisions_recorded--> here\n"
            "```\n"
            "**1033 tests**<!--verify:tests_collected-->\n"
            "```\n"
        )
        claims = list(verify_prose.scan_file_at(document))
        assert [c.probe for c in claims] == ["decisions_recorded"]

    def test_text_after_a_closed_fence_is_scanned_again(self, tmp_path: Path) -> None:
        """The fence toggles; it must not swallow the rest of the file."""
        document = tmp_path / "fake.md"
        document.write_text(
            "```\nignored 1<!--verify:tests_collected-->\n```\nafter 7<!--verify:decisions_pending-->\n"
        )
        claims = list(verify_prose.scan_file_at(document))
        assert [c.probe for c in claims] == ["decisions_pending"]


# D43: the chapter is never compiled here, so a dead \ref fails nowhere else.
@pytest.mark.skipif(
    not (REPO / "docs" / "tables").is_dir(), reason="the thesis tables are not in this checkout"
)
class TestATableKeyMustNameOneRow:
    """A marker addresses a cell by its row's leading cells. The lookup used to
    stop at the first figure, so every row of an arm in `rq1_retrieval` shared
    one key and the check answered with the first of 27 --- verifying a figure
    other than the one cited (2026-09-14)."""

    def test_a_key_shared_by_several_rows_is_refused(self) -> None:
        with pytest.raises(KeyError, match="rows under"):
            verify_prose._table_cell("rq1_retrieval", "baseline_fixed", "unit_rec")

    def test_a_key_that_names_budget_and_cut_off_resolves(self) -> None:
        value = verify_prose._table_cell("rq1_retrieval", "baseline_fixed-2_048-20", "hit")
        assert 0.0 <= value <= 1.0

    def test_the_downstream_key_carries_every_condition(self) -> None:
        """Budget, cut-off, ceiling and query together name one cell; any fewer
        and two conditions answer to one key (D95, D100)."""
        with pytest.raises(KeyError, match="rows under"):
            verify_prose._table_cell(
                "rq1_downstream",
                "fully_verifiable-validator-baseline_fixed-2_048-20-28_000",
                "accuracy",
            )
        verify_prose._table_cell(
            "rq1_downstream",
            "fully_verifiable-validator-baseline_fixed-2_048-20-28_000-statement",
            "accuracy",
        )


@pytest.mark.skipif(
    not (REPO / "docs" / "main.tex").is_file(), reason="the thesis text is not in this checkout"
)
class TestTheThesisCrossReferencesResolve:
    """`\\ref` targets, which nothing else here can check.

    Chapter 3 has **never been compiled** --- there is no LaTeX toolchain in this
    checkout --- and its `\\ref` targets were resolved by inspection. An unresolved reference does not fail anything: LaTeX prints
    `??` and carries on, so the first reader of the defect would be the
    committee.

    This makes the inspection mechanical. It is not a substitute for compiling:
    it says every target exists, not that the document typesets.
    """

    CHAPTER = REPO / "docs" / "chapters" / "03_corpus.tex"
    _REFERENCE = re.compile(r"\\(?:ref|eqref|pageref|autoref)\{([^}]*)\}")
    _LABEL = re.compile(r"\\label\{([^}]*)\}")
    _INPUT = re.compile(r"\\input\{([^}]*)\}")

    def labels(self) -> set[str]:
        """Every label in the thesis, frozen chapters included.

        Chapters 1 and 2 are not edited here, but Chapter 3 refers into them ---
        `Section~\\ref{sec:cas-scope}` is in Chapter 2 --- so they have to be read
        to answer the question. Reading is not editing.
        """
        found: set[str] = set()
        for path in (
            sorted((REPO / "docs" / "chapters").glob("*.tex"))
            + sorted((REPO / "docs" / "appendices").glob("*.tex"))
            + sorted((REPO / "docs" / "tables").glob("*.tex"))
        ):
            found |= set(self._LABEL.findall(path.read_text(encoding="utf-8", errors="replace")))
        return found

    #: Every chapter written here. Chapter 4 joined on 2026-09-09 and needs this
    #: as much as Chapter 3 does: it refers into the frozen Chapter 2 and inputs
    #: two generated tables, and neither reference is ever compiled here.
    #: Chapter 5 and its appendix joined on 2026-09-14: they cross-reference each
    #: other (extract in the chapter, full table in the appendix) and input four
    #: generated tables, none of which is ever compiled here either.
    #: On 2026-09-14 the files moved under the layout `docs/main.tex` inputs
    #: (`chapters/`, `appendices/`), and the skeletons of the chapters not yet
    #: written joined the list: empty today, and checked the day they are not.
    CHAPTERS = (
        "chapters/03_corpus.tex",
        "chapters/04_design.tex",
        "chapters/05_implementation.tex",
        "chapters/06_reliability.tex",
        "chapters/07_retrieval.tex",
        "chapters/08_agentic.tex",
        "chapters/09_context_models.tex",
        "chapters/10_alignment_didactic.tex",
        "chapters/11_conclusion.tex",
        "appendices/A_claim_grammar.tex",
        "appendices/B_annotation_protocol.tex",
    )

    def test_every_reference_has_a_label(self) -> None:
        known = self.labels()
        for name in self.CHAPTERS:
            text = (REPO / "docs" / name).read_text(encoding="utf-8")
            dangling = sorted(set(self._REFERENCE.findall(text)) - known)
            assert not dangling, (
                f"{name} refers to labels that do not exist: {dangling}. "
                "LaTeX renders these as `??` and does not fail."
            )

    def test_no_line_of_prose_starts_with_punctuation(self) -> None:
        """A line that starts with `.`, `,`, `;` or `:` prints a space before it.

        It happened eight times at once on 2026-10-16: removing the decision
        identifiers left the full stop after "(D14)" alone on the next line, and
        nothing but a reader of the printed page could see it.
        """
        for name in (*self.CHAPTERS, "frontmatter/abstract_body.tex"):
            lines = (REPO / "docs" / name).read_text(encoding="utf-8").splitlines()
            stray = [i for i, line in enumerate(lines, start=1) if re.match(r"\s*[.,;:]", line)]
            assert not stray, f"{name}: lines {stray} start with punctuation"

    def test_no_two_generated_tables_share_a_label(self) -> None:
        """Due tabelle con la stessa `\\label` sono un `\\ref` che risolve a caso.

        E' successo: le tabelle di RQ3 portavano `tab:rq3-correctness` su ogni
        gamba, quindi includere GAL e U-MATH nello stesso capitolo dava a LaTeX
        due bersagli con un nome solo --- e LaTeX **non fallisce**, avverte e
        risolve all'ultimo. Il capitolo avrebbe citato la tabella sbagliata
        senza che niente lo dicesse.
        """
        seen: dict[str, str] = {}
        for path in sorted((REPO / "docs" / "tables").glob("*.tex")):
            for label in self._LABEL.findall(path.read_text(encoding="utf-8")):
                assert label not in seen, (
                    f"{path.name} e {seen[label]} dichiarano entrambe `{label}`: "
                    "un \\ref a quell'etichetta risolve a una delle due e nessun "
                    "errore lo segnala."
                )
                seen[label] = path.name

    def test_every_input_exists(self) -> None:
        for name in self.CHAPTERS:
            text = (REPO / "docs" / name).read_text(encoding="utf-8")
            missing = [
                target
                for target in self._INPUT.findall(text)
                if not (REPO / "docs" / f"{target}.tex").is_file()
            ]
            assert not missing, f"{name} inputs files that are not there: {missing}"

    def test_main_inputs_every_file_it_names(self) -> None:
        """`docs/main.tex` is the reference for where a chapter lives.

        It was first written against `chapters/`, `frontmatter/` and `bib/`
        while every chapter still sat in `docs/` under another name, so not one
        of its inputs resolved. A chapter checked by this class but never
        input by the main file would also typeset nowhere, so both directions
        are asked.
        """
        main = (REPO / "docs" / "main.tex").read_text(encoding="utf-8")
        live = "\n".join(re.split(r"(?<!\\)%", line, maxsplit=1)[0] for line in main.splitlines())
        inputs = self._INPUT.findall(live)
        missing = [t for t in inputs if not (REPO / "docs" / f"{t}.tex").is_file()]
        assert not missing, f"main.tex inputs files that are not there: {missing}"
        bibs = re.findall(r"\\bibliography\{([^}]*)\}", live)
        assert bibs and all((REPO / "docs" / f"{b}.bib").is_file() for b in bibs)
        orphans = [c for c in self.CHAPTERS if c.removesuffix(".tex") not in inputs]
        assert not orphans, f"checked here but never input by main.tex: {orphans}"

    def test_it_is_reading_references_at_all(self) -> None:
        """Without this, a change to how a chapter cites would make the checks
        above pass on an empty set."""
        text = self.CHAPTER.read_text(encoding="utf-8")
        assert len(set(self._REFERENCE.findall(text))) > 10
        assert len(self._INPUT.findall(text)) == 3
        fourth = (REPO / "docs" / "chapters" / "06_reliability.tex").read_text(encoding="utf-8")
        assert len(set(self._REFERENCE.findall(fourth))) > 5
        # Le tabelle generate che il capitolo include: della gamba GAL correttezza,
        # accordo, copertura, astensioni e consistenza (la tolleranza GAL e' detta in
        # una frase: non cambia nulla); di U-MATH correttezza e tolleranza.
        # UGMathBench non ne include: la sua riga del CAS misura quanto il
        # generatore formalizza, e il capitolo lo dice in un paragrafo.
        assert len(self._INPUT.findall(fourth)) == 7


def test_a_header_set_over_two_lines_names_the_same_column_as_one_line() -> None:
    """`make_tables.stacked` wraps a header in a tabular with a line break. The
    break read as the command `\\scored` once, and the column became
    `tabular_b_r_not_tabular`: every marker naming it went UNKNOWN."""
    stacked = "\\begin{tabular}[b]{@{}r@{}}Not\\\\scored\\end{tabular}"
    assert verify_prose._slug(stacked) == verify_prose._slug("Not scored") == "not_scored"
    assert verify_prose._slug("\\emph{decided}") == "decided"
