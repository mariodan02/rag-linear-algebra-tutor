"""Il foglio cieco deve essere leggibile, perché lo legge una persona.

Il sorgente dei problemi è quello del libro, scritto in Scientific Word: cornici,
continuazioni di riga con `%`, accenti come `` `e ``, macro che nessun lettore
Markdown conosce. E le soluzioni contengono moltiplicazioni: `1*(-1)` in Markdown
diventa corsivo e l'asterisco sparisce dalla pagina, mentre la persona sta proprio
decidendo se quel conto è giusto.

Quello che questi test proteggono non è l'estetica: è che ciò che la persona legge
sia ciò che il sistema ha scritto. Le formule restano in TeX --- riscriverle
sarebbe cambiarle --- e ciò che si toglie non porta significato.
"""

from __future__ import annotations

import importlib.util
import sys
import unicodedata
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parent.parent


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


sheet = _load("rq4_audit_sheet")

SOURCE = r"""\begin{problem}
\ \ \ \ \

\smallskip

\noindent Sia $f:%
\mathbb{R}
^{3}\rightarrow \mathbb{R}
^{3}$ l'endomorfismo tale che \begin{equation*}
f(x,y,z)=(x+hy-z,-y+hz,hx-y+z)
\end{equation*}

\begin{description}

\item[a)] Calcolare una base di $\left( \func{Im}f\right) ^{\perp }$ quando $f$
non `e iniettiva, perch\'e la matrice $A'$ resta.
"""


@pytest.fixture(scope="module")
def cleaned() -> str:
    said: str = sheet.readable(SOURCE)
    return said


def test_the_editors_frames_and_layout_are_gone(cleaned: str) -> None:
    for noise in (r"\begin{problem}", r"\begin{description}", r"\noindent", r"\smallskip", r"\ \ "):
        assert noise not in cleaned


def test_a_display_equation_becomes_a_block_a_reader_can_render(cleaned: str) -> None:
    assert "$$f(x,y,z)=(x+hy-z,-y+hz,hx-y+z)$$" in cleaned
    assert "equation*" not in cleaned


def test_inline_maths_broken_over_lines_is_one_span(cleaned: str) -> None:
    """A `$` left at the end of a line renders as raw TeX in most readers."""
    assert "$f:\\mathbb{R} ^{3}\\rightarrow \\mathbb{R} ^{3}$" in cleaned


def test_the_sub_question_letter_survives(cleaned: str) -> None:
    assert "\\textbf{a)}" in cleaned


def test_an_unknown_macro_becomes_one_a_reader_renders(cleaned: str) -> None:
    assert r"\operatorname{Im}" in cleaned and r"\func" not in cleaned


def test_the_accents_are_letters_and_the_elision_is_not_an_accent(cleaned: str) -> None:
    assert "non è iniettiva" in cleaned
    assert "perché" in cleaned
    # The defect this line exists for: `'e` inside "l'endomorfismo" is an Italian
    # elision, and reading it as an acute accent produced "léndomorfismo".
    assert "l'endomorfismo" in cleaned


def test_maths_is_never_touched_by_the_accent_rule(cleaned: str) -> None:
    assert "$A'$" in cleaned


def test_an_escaped_percent_at_a_line_end_is_not_a_continuation() -> None:
    """`\\%` is a percent sign; joining the next line onto it would glue two
    sentences, or two formulas, into one."""
    assert sheet.readable("il 50\\%\nrestante") == "il 50\\%\nrestante"


def test_the_braced_accent_and_horizontal_spacing() -> None:
    """Both forms occur in the book's sources, and one of them survived the first pass."""
    assert sheet.readable("non \\`{e} iniettiva") == "non è iniettiva"
    assert sheet.readable("a)\\qquad b)") == "a)  b)"


def test_a_row_break_inside_a_system_is_never_halved() -> None:
    """The defect the first cleaning had: removing `\\ ` took the second backslash
    of every `\\\\`, and a system of equations became one wrong equation."""
    source = (
        "\\begin{equation*}\n\\left\\{ \n\\begin{array}{l}\n"
        "x+y-z=0 \\\\ \nx-z=0 \\\\ \ny=1\n\\end{array}\n\\right.\n\\end{equation*}"
    )
    cleaned = sheet.readable(source)
    assert cleaned.count("\\\\") == source.count("\\\\") == 2
    assert "\\x" not in cleaned and "\\y" not in cleaned


def test_a_lone_backslash_closing_the_text_goes_but_a_row_break_stays() -> None:
    assert sheet.readable("al variare di $h$.\\") == "al variare di $h$."
    assert sheet.readable("riga\\\\") == "riga\\\\"


class TestThePrintableSheet:
    """The PDF is the copy a person codes on, so it gets the same guarantees."""

    def test_the_third_answer_is_other_and_nothing_says_i_cannot(self) -> None:
        text = "\n".join(sheet.latex_block("R001", SOURCE, [{"step_index": 0, "statement": "x"}]))
        assert f"$\\square$ {sheet.OTHER}" in text
        assert "non so" not in text and "non so" not in sheet.LATEX_INTRO

    def test_the_problem_is_latex_and_not_markdown(self) -> None:
        text = "\n".join(sheet.latex_block("R001", SOURCE, []))
        assert "\\textbf{a)}" in text and "**a)**" not in text
        assert "$$f(x,y,z)=(x+hy-z,-y+hz,hx-y+z)$$" in text

    def test_a_step_prints_the_characters_the_model_wrote(self) -> None:
        assert sheet.latex_text("x^2") == "x\\textasciicircum{}2"
        assert sheet.latex_text("y'") == "y\\textquotesingle{}"
        assert sheet.latex_text("a_1 & 50%") == "a\\_1 \\& 50\\%"
        assert sheet.latex_text("{v}") == "\\{v\\}"
        assert sheet.latex_text("v ⊥ w, √5 ≠ 2") == "v $\\perp$ w, $\\surd$5 $\\neq$ 2"

    def test_every_non_ascii_character_on_the_sheet_has_a_translation(self) -> None:
        """Accented Latin letters are in the font; anything else must be mapped,
        or `compile_pdf` would refuse the sheet at the end."""
        for name in (
            "SQUARE ROOT",
            "GREEK SMALL LETTER LAMDA",
            "GREEK SMALL LETTER PI",
            "MIDDLE DOT",
            "RIGHTWARDS ARROW",
            "NOT EQUAL TO",
            "MULTIPLICATION SIGN",
            "GREEK SMALL LETTER BETA",
            "GREEK SMALL LETTER PHI",
            "GREEK SMALL LETTER GAMMA",
            "GREEK SMALL LETTER ALPHA",
            "SUPERSCRIPT TWO",
            "SUPERSCRIPT THREE",
            "ELEMENT OF",
            "UP TACK",
            "DOUBLE-STRUCK CAPITAL R",
            "SUBSCRIPT ONE",
            "SUBSCRIPT TWO",
            "SUBSCRIPT THREE",
            "PLUS-MINUS SIGN",
        ):
            char = unicodedata.lookup(name)
            assert char in sheet._UNICODE_TO_TEX

    def test_a_missing_glyph_refuses_the_pdf(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """XeTeX warns and carries on; the sheet would print with a symbol gone."""
        engine = tmp_path / "tectonic"
        engine.write_text(
            "#!/bin/sh\n"
            'out=$2; touch "$out/sheet.pdf"\n'
            "echo 'warning: Missing character: There is no ⊥ in font lmroman10'\n"
        )
        engine.chmod(0o755)
        import shutil

        monkeypatch.setattr(shutil, "which", lambda name: str(engine))
        tex = tmp_path / "sheet.tex"
        tex.write_text("x", encoding="utf-8")
        problem = sheet.compile_pdf(tex)
        assert problem is not None and "Missing character" in problem
        assert not (tmp_path / "sheet.pdf").exists()
