"""Structure extraction from LaTeX source.

Why this exists, and why it is not the PDF extractor of thesis §3.3: the GAL
sources are *authored* LaTeX, not a PDF-to-LaTeX conversion --- they carry
Scientific Word authoring metadata, a working ``\\label``/``\\ref`` apparatus and
an ``\\index``. Structure therefore does not have to be inferred from layout: it
is stated in the markup, and ``role_confidence`` of 1.0 for a
``\\begin{theorem}`` is a fact about the source rather than a guess.

What that buys RQ1 concretely: ``Chunk.severed_units`` is only populated if
something says where a theorem starts and ends. Reading the source as flat text
yields units that are all ``UNKNOWN`` and a boundary-damage measurement that is
empty by construction --- not because the corpus lacks structure, but because the
reader threw it away.

Two things this extractor deliberately does **not** do:

* **It does not guess an encoding.** A wrong decode produces mojibake and shifts
  every character offset, silently corrupting every chunk boundary downstream.
* **It does not infer ``PROOF_OF`` from adjacency** (D11). A proof that follows a
  theorem usually proves it, but "usually" would have to be given a confidence
  number, and that number would be invented. Only explicit ``\\ref`` edges are
  emitted, at confidence 1.0, because those are stated by the source.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from linalg_rag.config import describe_component
from linalg_rag.ingestion.reading import read_source_text
from linalg_rag.models.registry import register_component
from linalg_rag.protocols import ExtractionOutput
from linalg_rag.types import (
    ComponentProvenance,
    ExtractedUnit,
    ExtractionReport,
    SourceDocument,
    StructuralRole,
    UnitLink,
    UnitRelation,
)

__all__ = [
    "DEFAULT_ROLE_MAP",
    "EXERCISE_BOOK_ROLE_MAP",
    "IGNORED_ENVIRONMENTS",
    "NAMED_ROLE_MAPS",
    "LatexExtractor",
]

# Environment -> didactic role. Theorem-like environments collapse onto THEOREM
# because StructuralRole is the thesis's vocabulary, not LaTeX's; the original
# environment name is preserved in `flags` so the collapse is reversible and a
# later analysis can separate propositions from theorems without re-extracting.
DEFAULT_ROLE_MAP: Mapping[str, StructuralRole] = {
    "theorem": StructuralRole.THEOREM,
    "proposition": StructuralRole.THEOREM,
    "corollary": StructuralRole.THEOREM,
    "lemma": StructuralRole.THEOREM,
    "definition": StructuralRole.DEFINITION,
    "proof": StructuralRole.PROOF,
    "example": StructuralRole.EXAMPLE,
    "exercise": StructuralRole.EXERCISE,
    "problem": StructuralRole.EXERCISE,
    "remark": StructuralRole.PROSE,
    "observation": StructuralRole.PROSE,
    "note": StructuralRole.PROSE,
    "algorithm": StructuralRole.PROSE,
}

# The exercise book's override. It states exercises in `exercise` and **solves**
# them in `proof`: 371 of them, holding essentially all the determinant,
# eigenvalue and associated-matrix content (`\det` occurs 68 times in the file
# and none inside an `exercise`). Mapping those to PROOF is correct about the
# markup and wrong about the didactic role, and the two sit at opposite ends of
# §2.7.3 --- a general proof is NOT-verifiable, a worked numerical solution is
# the most verifiable material there is.
#
# A second map rather than a change to the default, because the *textbook's*
# `proof` environments really are proofs. Which document is being read decides
# which map applies, and that is a fact about the source, not a heuristic (D19).
EXERCISE_BOOK_ROLE_MAP: Mapping[str, StructuralRole] = {
    **DEFAULT_ROLE_MAP,
    "proof": StructuralRole.WORKED_SOLUTION,
    # `problem` is the shared setup, `exercise` the sub-questions hanging off it:
    # "Data la matrice A = ..." then a), b), c). 100 problems against 476
    # exercises, and the solutions are keyed by the sub-question's letter, so
    # collapsing the two onto EXERCISE loses the grouping that says which
    # solution answers which question --- which is what an evaluation item is.
    #
    # Document-specific, like `proof` above: in a document that does not use the
    # two together, `\begin{problem}` really is an exercise, and the default map
    # reads it that way. Only this book gives them different jobs, and only this
    # book's map says so.
    "problem": StructuralRole.PROBLEM_STATEMENT,
}

#: The role maps a config may name. A run records the name; the hash still
#: covers the expanded mapping, so renaming a preset without changing it keeps
#: the extraction identical and changing one without renaming it does not.
NAMED_ROLE_MAPS: Mapping[str, Mapping[str, StructuralRole]] = {
    "default": DEFAULT_ROLE_MAP,
    "exercise_book": EXERCISE_BOOK_ROLE_MAP,
}

# Math and layout environments. Never a unit of their own: an `equation` inside
# a theorem is part of the theorem, and emitting it separately would double-count
# the same characters.
IGNORED_ENVIRONMENTS = frozenset(
    {
        "align", "align*", "aligned", "array", "bmatrix", "cases", "center",
        "displaymath", "document", "enumerate", "eqnarray", "eqnarray*",
        "equation", "equation*", "figure", "flushleft", "flushright", "gather",
        "gather*", "itemize", "description", "math", "matrix", "minipage",
        "multline", "multline*", "pmatrix", "quotation", "quote", "split",
        "subequations", "table", "tabular", "verbatim", "vmatrix",
    }
)  # fmt: skip

_BEGIN_RE = re.compile(r"\\begin\{([A-Za-z][A-Za-z0-9]*\*?)\}")
_LABEL_RE = re.compile(r"\\label\{([^}]*)\}")
_REF_RE = re.compile(r"\\(?:page)?ref\{([^}]*)\}")
_SECTION_RE = re.compile(r"\\(chapter|section|subsection|subsubsection)\*?\s*\{")
_DOCUMENT_START = "\\begin{document}"
_DOCUMENT_END = "\\end{document}"


@dataclass
class _Record:
    """Mutable staging record; links are resolved only once all units exist."""

    unit_id: str
    role: StructuralRole
    environment: str | None
    start: int
    end: int
    labels: tuple[str, ...] = ()
    refs: tuple[str, ...] = ()
    flags: list[str] = field(default_factory=list)


def _read_braced(text: str, open_index: int) -> tuple[str, int]:
    """Read a balanced ``{...}`` group starting at ``open_index``.

    Returns the contents and the index just past the closing brace. Escaped
    braces are skipped so ``\\section{a \\{ b}`` does not terminate early.
    """
    depth = 0
    index = open_index
    while index < len(text):
        char = text[index]
        if char == "\\":
            index += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[open_index + 1 : index], index + 1
        index += 1
    return text[open_index + 1 :], len(text)


def _find_matching_end(text: str, environment: str, search_from: int) -> int | None:
    """Index just past the ``\\end{environment}`` matching an open environment."""
    begin_token = f"\\begin{{{environment}}}"
    end_token = f"\\end{{{environment}}}"
    depth = 1
    position = search_from
    while depth > 0:
        next_end = text.find(end_token, position)
        if next_end == -1:
            return None
        next_begin = text.find(begin_token, position)
        if next_begin != -1 and next_begin < next_end:
            depth += 1
            position = next_begin + len(begin_token)
        else:
            depth -= 1
            position = next_end + len(end_token)
    return position


#: Sectioning levels from outermost in. The order is the nesting, and a heading
#: at one level closes every deeper one --- which is why a unit's context cannot
#: be read off the nearest preceding command alone.
_HEADING_LEVELS = ("chapter", "section", "subsection", "subsubsection")


def _headings_in_force(
    sections: Sequence[tuple[int, str, str]], offset: int
) -> list[tuple[str, str]]:
    """The chapter, section and subsection a unit at ``offset`` sits inside.

    Every level, outermost first, not merely the nearest preceding command:
    a definition inside a subsection used to record the subsection and lose the
    chapter, and the chapter is the word a query is most likely to share
    ("autovalori") while the subsection is often "Esercizi". Nothing consumed
    these flags when they were written, so the loss went unnoticed until
    `retrieval.context_headers` needed them.

    A heading closes every deeper level: a new ``section`` after a
    ``subsection`` means the unit is no longer in that subsection.
    """
    in_force: dict[str, str] = {}
    for start, level, title in sections:
        if start > offset:
            break
        if level not in _HEADING_LEVELS:  # pragma: no cover - the regex admits no other
            continue
        in_force[level] = title
        depth = _HEADING_LEVELS.index(level)
        for deeper in _HEADING_LEVELS[depth + 1 :]:
            in_force.pop(deeper, None)
    return [(level, in_force[level]) for level in _HEADING_LEVELS if level in in_force]


@register_component("extractor", "latex")
class LatexExtractor:
    """Reads authored LaTeX and emits units whose roles come from the markup.

    Implements :class:`linalg_rag.protocols.Extractor`.

    The preamble is dropped and the character stream returned is the document
    body with line endings normalised to ``\\n``. Every offset in every emitted
    unit indexes into *that* stream, so chunkers all share one coordinate system.

    DESIGN: text between structural environments is emitted as ``PROSE`` units
    rather than left as gaps, so that a chunk containing only connective prose is
    reported as such instead of being indistinguishable from a chunk the
    extractor failed on. Rejected alternative: emitting only recognised
    environments, which makes "no units here" ambiguous between "prose" and
    "extraction hole".

    **Coverage is total up to whitespace, and the qualification is not
    cosmetic.** This said "full coverage" flatly until it was measured: the
    exercise book leaves 509 gaps and the theory book 134, every one of them
    exactly the two characters of a blank line between adjacent environments,
    which yields a whitespace-only PROSE unit that is dropped.

    That is harmless and the invariant that replaces it is not. Chunkers window
    over the **character stream**, not over the unit list, so text in a gap is
    indexed like any other. Content there would be retrievable while belonging
    to no unit --- invisible to ``contained_units``, to ``severed_units``, and so
    to relevance judgements, which are keyed on ``unit_id``. It would lower the
    ceiling on unit recall without appearing anywhere as a loss.
    `tests/test_extraction_coverage.py` therefore asserts what actually holds:
    every gap is whitespace.
    """

    component_name = "extractor"

    def __init__(
        self,
        *,
        encoding: str = "utf-8",
        role_map: Mapping[str, StructuralRole] | None = None,
        role_map_name: str | None = None,
        emit_prose_units: bool = True,
    ) -> None:
        """``role_map_name`` selects one of the presets above, by name.

        It exists so a YAML config can state which map a run used. The maps are
        document-specific --- `proof` is a WORKED_SOLUTION in the exercise book
        and a PROOF in the theory book --- and the map determines every role, so
        a config that could not name it would leave the extraction under-declared
        while still writing a manifest that looked complete. Spelling the whole
        mapping out in each arm's config was the alternative, and three copies of
        it would drift.
        """
        if role_map is not None and role_map_name is not None:
            raise ValueError("pass role_map or role_map_name, not both")
        if role_map_name is not None:
            if role_map_name not in NAMED_ROLE_MAPS:
                raise ValueError(
                    f"unknown role_map_name {role_map_name!r}; known: {sorted(NAMED_ROLE_MAPS)}"
                )
            role_map = NAMED_ROLE_MAPS[role_map_name]
        self.encoding = encoding
        self.role_map_name = role_map_name
        self.role_map = dict(role_map if role_map is not None else DEFAULT_ROLE_MAP)
        self.emit_prose_units = emit_prose_units

    # -- provenance -------------------------------------------------------

    def _provenance(self) -> ComponentProvenance:
        params = {
            "encoding": self.encoding,
            "emit_prose_units": self.emit_prose_units,
            # The role map determines the output, so it belongs in the hash: two
            # runs that mapped `remark` differently are different extractions.
            "role_map": {env: role.value for env, role in sorted(self.role_map.items())},
        }
        return describe_component(self, params)

    # -- reading ----------------------------------------------------------

    @staticmethod
    def _body_of(text: str) -> str:
        """The document body, or the whole text when there is no ``document``."""
        start = text.find(_DOCUMENT_START)
        body = text if start == -1 else text[start + len(_DOCUMENT_START) :]
        end = body.find(_DOCUMENT_END)
        return body if end == -1 else body[:end]

    @staticmethod
    def _section_index(body: str) -> list[tuple[int, str, str]]:
        """``(offset, level, title)`` for every sectioning command, in order."""
        found: list[tuple[int, str, str]] = []
        for match in _SECTION_RE.finditer(body):
            title, _ = _read_braced(body, match.end() - 1)
            found.append((match.start(), match.group(1), " ".join(title.split())))
        return found

    # -- extraction -------------------------------------------------------

    def extract(self, document: SourceDocument, source_path: Path) -> ExtractionOutput:
        path = Path(source_path)
        if path.suffix.lower() == ".pdf":
            raise NotImplementedError(
                "LatexExtractor reads LaTeX source, not PDF. Use PdfExtractor "
                "(`kind: pdf`) --- but note it recovers no structure, so a document "
                "whose LaTeX source exists should come through here instead (D29)."
            )

        body = self._body_of(read_source_text(path, self.encoding))
        provenance = self._provenance()
        sections = self._section_index(body)
        unclassified: Counter[str] = Counter()

        records: list[_Record] = []
        cursor = 0
        position = 0

        def add_prose(start: int, end: int) -> None:
            if not self.emit_prose_units or not body[start:end].strip():
                return
            records.append(
                _Record(
                    unit_id="",
                    role=StructuralRole.PROSE,
                    environment=None,
                    start=start,
                    end=end,
                )
            )

        while (match := _BEGIN_RE.search(body, position)) is not None:
            environment = match.group(1)

            if environment not in self.role_map:
                if environment not in IGNORED_ENVIRONMENTS:
                    unclassified[environment] += 1
                position = match.end()
                continue

            end_index = _find_matching_end(body, environment, match.end())
            if end_index is None:
                # Unbalanced markup: recorded rather than repaired, because a
                # guessed closing point would invent a boundary and RQ1 measures
                # boundaries.
                unclassified[f"{environment} (unterminated)"] += 1
                position = match.end()
                continue

            add_prose(cursor, match.start())
            records.append(
                _Record(
                    unit_id="",
                    role=self.role_map[environment],
                    environment=environment,
                    start=match.start(),
                    end=end_index,
                )
            )
            cursor = end_index
            position = end_index

        add_prose(cursor, len(body))
        records.sort(key=lambda record: record.start)

        units = self._finalise(document, body, records, sections, provenance)
        report = self._report(document, body, units, unclassified, provenance)

        return ExtractionOutput(
            document_id=document.document_id,
            text=body,
            units=units,
            report=report,
            provenance=provenance,
        )

    # -- assembly ---------------------------------------------------------

    def _finalise(
        self,
        document: SourceDocument,
        body: str,
        records: list[_Record],
        sections: list[tuple[int, str, str]],
        provenance: ComponentProvenance,
    ) -> tuple[ExtractedUnit, ...]:
        label_owner: dict[str, str] = {}

        for index, record in enumerate(records):
            record.unit_id = f"{document.document_id}:u{index:05d}"
            span = body[record.start : record.end]
            record.labels = tuple(_LABEL_RE.findall(span))
            record.refs = tuple(_REF_RE.findall(span))
            if record.environment is not None:
                record.flags.append(f"latex-env:{record.environment}")
            for level, title in _headings_in_force(sections, record.start):
                record.flags.append(f"{level}:{title}")
            for label in record.labels:
                label_owner.setdefault(label, record.unit_id)

        units: list[ExtractedUnit] = []
        for record in records:
            links = tuple(
                UnitLink(
                    relation=UnitRelation.REFERENCES,
                    target_unit_id=label_owner[ref],
                    # 1.0 because the source states the edge; nothing is inferred.
                    confidence=1.0,
                )
                for ref in dict.fromkeys(record.refs)
                if ref in label_owner and label_owner[ref] != record.unit_id
            )
            units.append(
                ExtractedUnit(
                    unit_id=record.unit_id,
                    document_id=document.document_id,
                    text=body[record.start : record.end],
                    char_start=record.start,
                    char_end=record.end,
                    # A LaTeX source has no pages until it is compiled.
                    page_start=None,
                    page_end=None,
                    role=record.role,
                    # Read from markup, not inferred: 1.0 for a recognised
                    # environment. Prose units are the residue between
                    # environments, which the markup does not label, so they get
                    # no confidence at all.
                    role_confidence=1.0 if record.environment is not None else 0.0,
                    inference_method=(
                        f"latex-environment:{record.environment}"
                        if record.environment is not None
                        else "latex-gap:prose"
                    ),
                    links=links,
                    labels=record.labels,
                    flags=(*record.flags, "no-page-attribution"),
                    provenance=provenance,
                )
            )
        return tuple(units)

    def _report(
        self,
        document: SourceDocument,
        body: str,
        units: tuple[ExtractedUnit, ...],
        unclassified: Counter[str],
        provenance: ComponentProvenance,
    ) -> ExtractionReport:
        by_role: Counter[StructuralRole] = Counter(unit.role for unit in units)
        unknown = by_role.get(StructuralRole.UNKNOWN, 0)

        warnings = [
            f"unclassified environment {name!r}: {count} occurrence(s)"
            for name, count in sorted(unclassified.items())
        ]
        warnings.append(
            "no page attribution: a LaTeX source has no pages until compiled. "
            "Page references for citation must come from the compiled PDF's .aux, "
            "which this extractor does not read."
        )

        return ExtractionReport(
            document_id=document.document_id,
            units_extracted=len(units),
            characters_extracted=len(body),
            units_by_role=dict(by_role),
            unknown_role_fraction=(unknown / len(units)) if units else None,
            warnings=tuple(warnings),
            provenance=provenance,
        )
