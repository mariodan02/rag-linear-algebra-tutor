"""The book's LaTeX, rendered on screen. Display only --- the model gets the source.

The exercise texts and the worked solutions are authored LaTeX (`equation*`,
`eqnarray`, `array`, accents written as `\\'{e}`), which a browser shows as
source unless it is handed to KaTeX. The page renders `$...$` and `$$...$$`,
so this turns one into the other.

**Three things had to be translated rather than passed through**, each found by
looking at the page:

* `eqnarray` and `align` are not KaTeX environments, and their bodies carry
  `\\notag`. Sent as they are, KaTeX gives up and prints the source in red ---
  which is what the app did. They become `aligned`, which KaTeX knows.
* accents are written the TeX way (`Perch\\'{e}`) and would otherwise be read as
  a stray quote and a brace.
* `\\ref`/`\\pageref` point into the book's own numbering. Dropping them left
  "(Teor. , pag. )" on screen, so the reference is dropped whole.

**And the macros of the editor the books were written in** (Scientific Word):
`\\func{Im}` for an operator name, `\\FRAME` for a figure. KaTeX knows neither;
every text was checked against KaTeX to find them, and `\\multicolumn`, the
text-mode commands and an environment the item split cut in two with them.

**Nothing here touches what is solved.** The generator, the CAS and the judge
receive `load_problem_text` unchanged, exactly as a run does; if this function
mangled a formula the screen would be wrong and the measurement would not. That
is why it is allowed to be approximate: it is a reader, not a parser.
"""

from __future__ import annotations

import re

__all__ = ["plain_text", "to_markdown"]

#: Environments whose body is display maths, as KaTeX can take it.
_DISPLAY = ("equation*", "equation", "gather*", "gather")

#: Multi-line maths: KaTeX has no `eqnarray`, so the body goes into `aligned`.
_ALIGNED = ("eqnarray*", "eqnarray", "align*", "align", "gathered")

#: Wrappers that carry no meaning on screen; their body stays.
_UNWRAP = ("problem", "proof", "solution", "description", "enumerate", "itemize", "center")

#: Commands that are pure spacing, numbering or layout.
_DROP = (
    r"\\smallskip",
    r"\\medskip",
    r"\\bigskip",
    r"\\noindent",
    r"\\newpage",
    r"\\par\b",
    r"\\label\{[^}]*\}",
    r"\\(Large|large|small|normalsize|bf|it|rm)\b",
)

#: TeX accents, in the two spellings the books use (`\'{e}` and `\'e`).
_ACCENTS = {
    ("'", "e"): "é",
    ("'", "a"): "á",
    ("'", "i"): "í",
    ("'", "o"): "ó",
    ("'", "u"): "ú",
    ("`", "e"): "è",
    ("`", "a"): "à",
    ("`", "i"): "ì",
    ("`", "o"): "ò",
    ("`", "u"): "ù",
    ('"', "u"): "ü",
    ('"', "o"): "ö",
    ("^", "e"): "ê",
    ("^", "o"): "ô",
    ("~", "n"): "ñ",
}


def _accents(text: str) -> str:
    """`Perch\\'{e}` and `Perch\\'e` both become `Perché`."""

    def replace(match: re.Match[str]) -> str:
        mark, letter = match.group(1), match.group(2)
        return _ACCENTS.get((mark, letter.lower()), letter)

    text = re.sub(r"\\(['`\"^~])\{\\?([a-zA-Z])\}", replace, text)
    return re.sub(r"\\(['`\"^~])\\?([a-zA-Z])", replace, text)


def _references(text: str) -> str:
    """Drop a reference into the book's numbering, and the phrase that introduced it.

    "(Teor. \\ref{teor 8}, pag. \\pageref{teor 8})" leaves nothing a reader on
    this page can follow, so the whole parenthesis goes rather than its content.
    """
    text = re.sub(
        r"\s*\((?:[^()]*?)\\(?:page)?ref\s*\{[^}]*\}(?:[^()]*?)\)",
        "",
        text,
    )
    # Inside a formula, "= with Teor. 8, pag. 12 over it": the label goes, the "=" stays.
    labelled = r"\\text\{[^{}]*\\(?:page)?ref\s*\{[^}]*\}(?:[^{}]|\{[^{}]*\})*\}"
    text = re.sub(labelled, r"\\text{}", text)
    return re.sub(r"\\(page)?ref\s*\{[^}]*\}", "", text)


def _closed(text: str) -> str:
    """Close a maths environment the split into lettered parts cut in two.

    A problem whose parts sit inside one `eqnarray*` gives part a) the
    `\\begin` and the last part the `\\end`; each half is closed here.
    """
    for name in _DISPLAY + _ALIGNED:
        begin, end = f"\\begin{{{name}}}", f"\\end{{{name}}}"
        opened, closed = text.count(begin), text.count(end)
        if opened > closed:
            text += "\n" + end * (opened - closed)
        elif closed > opened:
            text = begin * (closed - opened) + "\n" + text
    return text


def _editor(text: str) -> str:
    """Scientific Word's macros, and what KaTeX lacks, as KaTeX takes them."""
    text = re.sub(r"\\func\{([^}]*)\}", r"\\operatorname{\1}", text)
    # Its last argument stays as a brace group, which KaTeX reads whatever it holds.
    text = re.sub(r"\\multicolumn\{[^}]*\}\{[^}]*\}", "", text)
    # A figure: nothing on this page can show it.
    text = re.sub(r"\\FRAME\{[^}]*\}(\{[^}]*\})*", "", text)
    text = re.sub(r"\\special\{[^}]*\}", "", text)
    text = re.sub(r"\\textbf\{([^}]*)\}", r"**\1**", text)
    text = re.sub(r"\\emph\{([^}]*)\}", r"*\1*", text)
    text = re.sub(r"\\(qquad|quad|thinspace)\b", " ", text)
    return re.sub(r"\\newline\b", "\n\n", text)


def _maths(text: str) -> str:
    text = _closed(text)
    for name in _DISPLAY:
        pattern = re.compile(
            r"\\begin\{" + re.escape(name) + r"\}(.*?)\\end\{" + re.escape(name) + r"\}",
            re.DOTALL,
        )
        text = pattern.sub(lambda m: "\n$$\n" + m.group(1).strip() + "\n$$\n", text)
    for name in _ALIGNED:
        pattern = re.compile(
            r"\\begin\{" + re.escape(name) + r"\}(.*?)\\end\{" + re.escape(name) + r"\}",
            re.DOTALL,
        )
        text = pattern.sub(
            lambda m: (
                "\n$$\n\\begin{aligned}\n" + _alignable(m.group(1)) + "\n\\end{aligned}\n$$\n"
            ),
            text,
        )
    return text


def _alignable(body: str) -> str:
    """An `eqnarray` body as `aligned` takes it: no numbering, no empty rows."""
    body = re.sub(r"\\(notag|nonumber)\b", "", body)
    rows = [row.strip() for row in body.split(r"\\")]
    return " \\\\\n".join(row for row in rows if row.strip(" &"))


def _unwrap(text: str) -> str:
    for name in _UNWRAP:
        text = re.sub(r"\\(begin|end)\{" + re.escape(name) + r"\}", "", text)
    return text


def to_markdown(tex: str) -> str:
    """The statement or solution as the page can show it.

    The sub-question markers the book writes as `\\item[a)]` --- or as a bare
    `{\\Large a)}` heading in a solution --- become a bold label, so a problem
    with lettered parts still reads as one.
    """
    # `%` at the end of a line is LaTeX's line continuation, not a comment to show;
    # it goes first, since it splits `\\ref%` from its `{label}`.
    text = re.sub(r"%[ \t]*\r?\n(?=\s*\{)", "", tex)
    text = re.sub(r"%[ \t]*\r?\n", "\n", text)
    text = _references(_accents(text))
    text = _maths(_editor(text))
    text = _unwrap(text)
    text = re.sub(r"\\item\s*\[([^\]]*)\]", r"\n- **\1**", text)
    text = re.sub(r"\\item\b", "\n- ", text)
    for command in _DROP:
        text = re.sub(command, "", text)
    # What a dropped `\Large` leaves behind: a lettered heading in its own braces.
    # Never right after a command or an environment: `\begin{array}{l}` and
    # `\mathbf{v}` are arguments, not headings (225 of 312 exercises were hit).
    text = re.sub(r"(?<![}\]A-Za-z_^])\{\s*([a-z])\)?\s*\}", r"**\1)**", text)
    text = re.sub(r"(?<!\\)\\ (?=\\ |\s)", " ", text)
    # `$f$$.$` in the source: two inline formulas touching, not a display block.
    text = re.sub(r"(?<=[^\s$])\$\$(?=[^\s$])", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def plain_text(tex: str) -> str:
    """The statement with the maths flattened: for a menu line, never for the model."""
    text = _unwrap(_maths(_editor(_accents(tex))))
    text = re.sub(r"\$\$.*?\$\$", " … ", text, flags=re.DOTALL)
    text = re.sub(r"\$[^$]*\$", " … ", text)
    text = re.sub(r"\\[a-zA-Z]+\*?(\{[^}]*\})?", " ", text)
    text = re.sub(r"[{}\\%]", " ", text)
    return re.sub(r"\s+", " ", text).strip()
