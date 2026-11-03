"""Reading a Scientific Word source's naming apparatus: labels and the index.

Three consumers now need the same primitives --- the syllabus harvest, the corpus
statistics, and the evaluation-set builder --- so they live here rather than in
whichever script wrote them first. **One implementation**, which is the whole
point: brace balancing was the first thing to go wrong when it was written twice,
turning "Molteplicita' algebrica" into "Molteplicit".

What this module knows is LaTeX. What an index category *means* for the syllabus
checklist is the checklist's business and lives in `evaluation/syllabus.py`, so
that ingestion does not acquire an opinion about curricula.

**The bridge this exists for.** A `\\label` and an `\\index` entry sitting inside
the *same* result environment are the author saying "this result is called that,
and here is its handle". 261 of the 264 result environments in the GAL exercise
book carry both. Matching them by proximity instead does not work --- a 600
character window puts `teor 6` next to a `Definizione` entry --- so
:func:`labelled_results` matches by **containment**, which is what the markup
actually states.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import NamedTuple

__all__ = [
    "RESULT_ENVIRONMENTS",
    "SOURCE_ENCODING",
    "IndexEntry",
    "LabelledResult",
    "balanced_group",
    "command_groups",
    "delatex",
    "index_entries",
    "labelled_results",
    "read_source",
    "slugify",
]

#: The GAL sources are ISO-8859-1 with CRLF. Declared, never sniffed: a wrong
#: decode shifts every character offset and mis-slices every unit downstream.
SOURCE_ENCODING = "iso-8859-1"

#: Environments that state a result a solution can invoke by name. `example` and
#: `remark` are left out: an example is not something a solution cites as
#: authority.
RESULT_ENVIRONMENTS: tuple[str, ...] = (
    "theorem",
    "proposition",
    "corollary",
    "lemma",
    "definition",
    "algorithm",
)

# Scientific Word writes accents as \`{a}, \'{e}, \"{o}; the sources also use
# \TEXTsymbol{<} for characters it could not encode, and \ for a hard space.
_ACCENTS = {"`": "\u0300", "'": "\u0301", '"': "\u0308", "^": "\u0302", "~": "\u0303"}

_INDEX = re.compile(r"\\index\{")
_LABEL = re.compile(r"\\label\{")


def read_source(path: str | Path) -> str:
    """Decode a GAL source, normalising line endings."""
    return Path(path).read_bytes().decode(SOURCE_ENCODING).replace("\r\n", "\n")


def balanced_group(text: str, opening: int) -> tuple[str, int]:
    """The contents of the brace group starting at ``opening``, and its end.

    A regex cannot do this: index labels contain nested groups (``\\`{a}``), and
    ``[^}]*`` truncates at the first inner brace --- which silently turns
    "Molteplicita' algebrica" into "Molteplicit", a plausible-looking entry no
    solution would ever match.
    """
    depth = 0
    for position in range(opening, len(text)):
        if text[position] == "{":
            depth += 1
        elif text[position] == "}":
            depth -= 1
            if depth == 0:
                return text[opening + 1 : position], position + 1
    raise ValueError(f"unbalanced brace group at offset {opening}")


def command_groups(text: str, pattern: re.Pattern[str]) -> Iterator[tuple[str, int]]:
    """Every ``\\command{...}`` body matching ``pattern``, with its start offset."""
    position = 0
    while (match := pattern.search(text, position)) is not None:
        body, position = balanced_group(text, match.end() - 1)
        yield body, match.start()


def delatex(raw: str) -> str:
    """Turn a Scientific Word label into the text a person would type."""
    text = raw
    for marker, combining in _ACCENTS.items():
        text = re.sub(
            rf"\\{re.escape(marker)}\{{(.)\}}",
            lambda m, c=combining: unicodedata.normalize("NFC", m.group(1) + c),  # type: ignore[misc]
            text,
        )
    text = re.sub(r"\\TEXTsymbol\{(.)\}", r"\1", text)
    text = text.replace("\\_", "_").replace("\\&", "&").replace("\\ ", " ")
    text = re.sub(r"\\[a-zA-Z]+\s*", "", text)
    text = text.replace("{", "").replace("}", "")
    return " ".join(text.split())


def slugify(text: str) -> str:
    """An ASCII identifier, used to build stable ids from names."""
    stripped = unicodedata.normalize("NFKD", text)
    ascii_only = "".join(c for c in stripped if not unicodedata.combining(c))
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", ascii_only.lower())).strip("_")


class IndexEntry(NamedTuple):
    """One ``\\index{Category!Name}`` entry, with where it sits.

    ``raw`` is the label **before** decoding, and it is carried rather than
    discarded because a caller that must refuse quoted material has to inspect
    it: :func:`delatex` strips unknown commands, so by the time it has run a
    ``\\begin{equation}`` has become the expression it wrapped and there is
    nothing left to recognise. Returning only the decoded name once cost exactly
    that check.
    """

    category: str
    name: str
    offset: int
    raw: str


def index_entries(text: str) -> list[IndexEntry]:
    """Every classified index entry, in order.

    Entries with no ``!`` separator are skipped: the category is what makes an
    entry classified, and inventing one would be inference where the source is
    silent. A ``|textbf`` suffix is a formatting hint, not part of the name.
    """
    found: list[IndexEntry] = []
    for body, offset in command_groups(text, _INDEX):
        category, separator, label = body.partition("!")
        if not separator:
            continue
        raw = label.split("|")[0]  # `|textbf` is a formatting hint
        name = delatex(raw)
        if name:
            found.append(IndexEntry(delatex(category), name, offset, raw))
    return found


class LabelledResult(NamedTuple):
    """A result the source both names and gives a handle to.

    ``label`` is what a ``\\ref`` elsewhere points at; ``category`` and ``name``
    come from the index entry inside the same environment. Together they are the
    author's own statement that this handle denotes that named result --- which
    is what makes a citation resolvable without inferring anything.
    """

    environment: str
    label: str
    category: str
    name: str


def labelled_results(
    text: str,
    environments: Sequence[str] = RESULT_ENVIRONMENTS,
) -> tuple[list[LabelledResult], list[str]]:
    """Results carrying both a label and an index entry, and the labels missing one.

    Matched by **containment in the same environment**, never by proximity. A
    window-based match is wrong on this source in a way that is easy to miss: it
    pairs `teor 6` with a `Definizione` entry from the neighbouring block, and
    the resulting mapping looks plausible.

    The second return value is the labels found in a result environment that has
    no index entry --- reported rather than dropped, since each is a citation that
    will not resolve, and a silent gap in a mapping is indistinguishable from a
    citation nobody made.
    """
    resolved: list[LabelledResult] = []
    unresolved: list[str] = []
    for environment in environments:
        pattern = re.compile(
            r"\\begin\{"
            + re.escape(environment)
            + r"\}(.*?)\\end\{"
            + re.escape(environment)
            + r"\}",
            re.DOTALL,
        )
        for match in pattern.finditer(text):
            block = match.group(1)
            label_match = _LABEL.search(block)
            if label_match is None:
                continue
            label = delatex(balanced_group(block, label_match.end() - 1)[0])
            entries = index_entries(block)
            if not entries:
                unresolved.append(label)
                continue
            first = entries[0]
            resolved.append(LabelledResult(environment, label, first.category, first.name))
    return resolved, unresolved
