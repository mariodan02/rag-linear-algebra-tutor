#!/usr/bin/env python3
"""Corpus statistics: the numbers Chapter 3 cites, and the evidence RQ1 needs.

    python scripts/corpus_stats.py --data-dir data --results-root results --report

Every figure Chapter 3 would quote --- units per role, index entries, labels and
refs, the benchmark answer-type distribution --- has so far come from throwaway
commands. By this repository's own rule a citable number is one a **versioned
script reproduces from versioned inputs, with a run manifest beside it** (D13).
This is that script, on the model of `measure_claim_syntax.py`.

**It measures two things at once, and that is the point.** The statistics that
describe the corpus are the same ones that decide how to chunk it: how long units
are decides whether a unit-atomic chunk is possible at all; how wide a
theorem-then-proof span is decides the budget; how much a fixed-size cut severs
is the baseline's cost, measurable **before** any retrieval or embedding. Chapter
2 (2.3.1) reports that fixed-size chunking does poorly and that strategy rankings
move with the embedding model; nothing here can settle that, but it can say what
the corpus looks like to a chunker, which is what a strategy should be chosen on.

**One figure carries a decision on its own**: the fraction of characters outside
any recognised environment. Low means the markup already states the structure and
an LLM-based chunking arm (Yang et al.) would be re-deriving what is declared;
high means there is structure the markup does not carry and such an arm would
have real work to do. It is emitted by itself, named, rather than buried.

**Nothing here chooses a strategy.** That is the next step, and a decision to be
recorded as one.

**No corpus text is written.** Only counts, lengths and role names --- no unit
text, no index label, no section title. `results/` is gitignored anyway, but the
guarantee must not rest on that, so `emit_no_corpus_text` checks the payload
before it is written.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import importlib.util
import json
import re
import statistics
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from linalg_rag.chunking.boundaries import classify_units  # noqa: E402
from linalg_rag.chunking.couples import couple_spans  # noqa: E402
from linalg_rag.config import canonical_hash  # noqa: E402
from linalg_rag.corpus_manifest import (  # noqa: E402
    CorpusManifestEntry,
    parse_manifest,
    verify_corpus,
)
from linalg_rag.ingestion.latex import (  # noqa: E402
    DEFAULT_ROLE_MAP,
    EXERCISE_BOOK_ROLE_MAP,
    LatexExtractor,
)
from linalg_rag.manifest import (  # noqa: E402
    MANIFEST_SCHEMA_VERSION,
    ResultsWriter,
    RunManifest,
    capture_environment,
    capture_git_state,
)
from linalg_rag.seeding import SeedState  # noqa: E402
from linalg_rag.types import (  # noqa: E402
    DIDACTIC_PAIRS,
    ExtractedUnit,
    SourceDocument,
    StructuralRole,
)

EXPERIMENT_ID = "corpus_stats"
#: Not an experiment. Chapter 3 cites these figures and RQ1 reads them, but the
#: run measures the corpus rather than testing anything, so filing it under `rq1`
#: would put a descriptive statistic inside an experiment it is not part of.
RESEARCH_QUESTION = "corpus"

#: Which role map each document is read with. **Not a heuristic and not a
#: default**: the exercise book states exercises in `exercise` and *solves* them
#: in `proof`, so reading it with the theory book's map would label 371 worked
#: solutions as proofs --- moving them from the most verifiable material in the
#: corpus to the NOT-verifiable stratum (D19). Which document is being read is a
#: fact about the source, so it is written down here rather than sniffed.
ROLE_MAPS: dict[str, Mapping[str, StructuralRole]] = {
    "gal_libro_esercizi_2011": EXERCISE_BOOK_ROLE_MAP,
    "gal_algebra_lineare_2ed": DEFAULT_ROLE_MAP,
}

#: The GAL sources are ISO-8859-1 with CRLF. Declared, never sniffed: a wrong
#: decode shifts every character offset and mis-slices every unit.
SOURCE_ENCODING = "iso-8859-1"

#: Chunk sizes at which the severance curve is evaluated, in characters. A swept
#: grid is not a threshold --- reporting the whole curve is the point, and D16's
#: objection is to a cut-off hidden *inside* a reported number. It is recorded in
#: the manifest and overridable with `--sizes` so the run says which grid it used.
SEVERANCE_SIZES: tuple[int, ...] = (256, 512, 1024, 2048, 4096)

#: Environments whose contents are mathematics rather than layout. A subset of
#: `IGNORED_ENVIRONMENTS`, which also holds `itemize`, `center`, `figure` and
#: friends --- counting those as notation would inflate the density with prose.
MATH_ENVIRONMENTS = frozenset(
    {
        "align", "align*", "aligned", "array", "bmatrix", "cases", "displaymath",
        "eqnarray", "eqnarray*", "equation", "equation*", "gather", "gather*",
        "math", "matrix", "multline", "multline*", "pmatrix", "split",
        "subequations", "vmatrix",
    }
)  # fmt: skip

_INLINE_MATH = re.compile(r"(?<!\\)\$\$?.*?(?<!\\)\$\$?", re.DOTALL)
_BRACKET_MATH = re.compile(r"\\\[.*?\\\]", re.DOTALL)
_LABEL = re.compile(r"\\label\{")
# Counted apart: they are different commands and the two totals have been
# confused before --- a prose figure in data/MANIFEST.md matched neither.
_REF = re.compile(r"\\ref\{")
_PAGEREF = re.compile(r"\\pageref\{")
_INDEX = re.compile(r"\\index\{")
#: Numbered chapters --- the content ones. Deliberately NOT `\\chapter\\*?`:
#: a starred chapter is unnumbered front matter, and counting the two together
#: reported the exercise book as having 8 chapters when it has 5. The three
#: extras were "Ringraziamenti", "Lettera agli studenti" and
#: `\\chapter*{\\protect\\bigskip}` --- a vertical space with a chapter command
#: wrapped round it. A figure that counts a spacer as a chapter of a linear
#: algebra textbook is wrong in the way this repository keeps being wrong: it
#: looked plausible.
#: A comment marker: a `%` the author did not escape. Chapter 3 states that
#: comments survive into the extracted stream rather than being stripped, and
#: quotes how many. It quoted a figure no script produced until this was added ---
#: the one class of defect this repository keeps rediscovering.
_COMMENT_MARKER = re.compile(r"(?<!\\)%")
_TCIDATA = re.compile(r"%TCIDATA")

_CHAPTER = re.compile(r"\\chapter\s*\{")
#: Starred chapters, counted separately rather than dropped: they are real
#: divisions of the document and the extractor still segments on them.
_CHAPTER_UNNUMBERED = re.compile(r"\\chapter\*\s*\{")
_SECTION = re.compile(r"\\section\s*\{")
_SECTION_UNNUMBERED = re.compile(r"\\section\*\s*\{")


class CorpusTextLeakError(RuntimeError):
    """A statistics payload carried something long enough to be corpus text."""


# ---------------------------------------------------------------------------
# Notation density
# ---------------------------------------------------------------------------


def math_character_count(text: str) -> int:
    """Characters inside mathematics, counted once even where spans nest.

    A character mask rather than a sum of span lengths: `$...$` inside an
    `equation` would otherwise be counted twice and the density could exceed 1.
    """
    mask = bytearray(len(text))
    for pattern in (_INLINE_MATH, _BRACKET_MATH):
        for match in pattern.finditer(text):
            mask[match.start() : match.end()] = b"\x01" * (match.end() - match.start())
    for environment in MATH_ENVIRONMENTS:
        begin = f"\\begin{{{environment}}}"
        end = f"\\end{{{environment}}}"
        position = 0
        while (start := text.find(begin, position)) != -1:
            stop = text.find(end, start)
            if stop == -1:
                break
            stop += len(end)
            mask[start:stop] = b"\x01" * (stop - start)
            position = stop
    return sum(mask)


def notation_density(text: str) -> float | None:
    """Fraction of characters that are mathematics. ``None`` for empty text."""
    if not text:
        return None
    return math_character_count(text) / len(text)


# ---------------------------------------------------------------------------
# Unit-level statistics
# ---------------------------------------------------------------------------


def length_summary(lengths: Sequence[int]) -> dict[str, Any]:
    """Min / median / p90 / max, or nulls when there is nothing to summarise.

    Median and p90 rather than a mean: unit lengths are heavily skewed --- a few
    long worked solutions would pull a mean away from what a chunk budget has to
    accommodate.
    """
    if not lengths:
        return {"n": 0, "min": None, "median": None, "p90": None, "max": None, "total": 0}
    ordered = sorted(lengths)
    index = min(len(ordered) - 1, round(0.9 * (len(ordered) - 1)))
    return {
        "n": len(ordered),
        "min": ordered[0],
        "median": round(statistics.median(ordered)),
        "p90": ordered[index],
        "max": ordered[-1],
        "total": sum(ordered),
    }


def lengths_by_role(units: Sequence[ExtractedUnit]) -> dict[str, dict[str, Any]]:
    """Length summary per structural role.

    This is what decides whether a unit-atomic chunk is realisable: if the p90
    theorem is longer than any budget an encoder accepts, "one chunk per unit" is
    not a strategy but an aspiration.
    """
    buckets: dict[str, list[int]] = {}
    for unit in units:
        buckets.setdefault(unit.role.value, []).append(unit.char_end - unit.char_start)
    return {role: length_summary(values) for role, values in sorted(buckets.items())}


def adjacent_pair_spans(
    units: Sequence[ExtractedUnit],
    patterns: Sequence[tuple[StructuralRole, StructuralRole]] = DIDACTIC_PAIRS,
) -> list[dict[str, Any]]:
    """For each pattern, the spans where one role immediately follows another.

    **These are facts about the order of the text, not relations.**
    `LatexExtractor` deliberately refuses to infer `PROOF_OF` from adjacency,
    because "a proof that follows a theorem usually proves it" would have to be
    given an invented confidence number. Nothing here overturns that: the
    statistic is named for what it measures. It is worth measuring precisely
    because a chunker that kept such a couple together would be relying on
    adjacency too, and this says how often that reliance would have something to
    hold on to, and how wide a chunk would have to be to honour it.

    **Consecutive *non-prose* units**, not consecutive units. `LatexExtractor`
    emits a PROSE unit for every stretch between structural environments so that
    coverage is total, which means two coupled units are almost never literally
    adjacent. Measuring literal adjacency reported **zero** exercise-solution
    couples in a book holding 576 exercises and 371 solutions --- a figure that
    reads as "this book has no didactic couples" and means "there is connective
    prose between them". The span is measured from the start of the first to the
    end of the second and therefore *includes* that prose, because a chunk that
    kept the couple together would have to carry it too.

    The pairing itself is `chunking.couples.couple_spans`, shared with the
    chunker that acts on it, so the statistic and the strategy cannot disagree
    about what a couple is.

    ``coverage`` is the figure a locality-based chunker lives or dies by: the
    fraction of antecedents whose next non-prose unit is the consequent. Low
    coverage means the couple is not a local phenomenon and no boundary rule can
    preserve it.
    """
    ordered = [
        u for u in sorted(units, key=lambda u: u.char_start) if u.role is not StructuralRole.PROSE
    ]
    couples = couple_spans(units, patterns)
    rows: list[dict[str, Any]] = []
    for antecedent, consequent in patterns:
        spans = [
            couple.n_characters
            for couple in couples
            if couple.antecedent is antecedent and couple.consequent is consequent
        ]
        n_antecedents = sum(1 for unit in ordered if unit.role is antecedent)
        rows.append(
            {
                "antecedent": antecedent.value,
                "consequent": consequent.value,
                "n_antecedents": n_antecedents,
                "n_adjacent_pairs": len(spans),
                "coverage": (len(spans) / n_antecedents) if n_antecedents else None,
                **length_summary(spans),
            }
        )
    return rows


def severance_curve(
    units: Sequence[ExtractedUnit],
    stream_length: int,
    sizes: Sequence[int],
) -> list[dict[str, Any]]:
    """How many units a fixed-size cut would sever, per chunk size.

    Uses `classify_units`, the same accounting every chunker populates, so a
    difference between this curve and RQ1's boundary damage can never be a
    difference in the bookkeeping. A second implementation here would make the
    two indistinguishable from a difference between strategies.

    **The same accounting, deliberately over a different domain, and the
    distinction matters.** This curve windows the *whole* character stream: it
    answers "what would a uniform cut cost this corpus", which is a property of
    the corpus and the strategy, measured before any index exists. A chunker
    building an index windows only the indexable regions, because D45 keeps
    worked solutions out of it (`chunking.regions.indexable_regions`), so its
    chunk boundaries fall in different places and its severance figures differ.

    That sentence used to read "computed identically", and it stopped being true
    on 2026-08-30 when the exclusion moved before chunking --- without a single
    number in this file changing. `verify_prose` reads marked figures and cannot
    read a claim, so nothing would have caught it.

    No overlap is modelled: this is the cost of the *cut*, and overlap is a
    parameter of a strategy rather than a property of the corpus.
    """
    rows: list[dict[str, Any]] = []
    for size in sizes:
        if size < 1:
            raise ValueError(f"chunk size must be positive, got {size}")
        severed_ids: set[str] = set()
        severed_by_role: dict[str, set[str]] = {}
        by_id = {unit.unit_id: unit for unit in units}
        n_chunks = 0
        for start in range(0, max(stream_length, 1), size):
            n_chunks += 1
            _, severed = classify_units(units, start, min(start + size, stream_length))
            for cut in severed:
                severed_ids.add(cut.unit_id)
                role = by_id[cut.unit_id].role.value
                severed_by_role.setdefault(role, set()).add(cut.unit_id)
        rows.append(
            {
                "chunk_size": size,
                "n_chunks": n_chunks,
                "n_units": len(units),
                "n_units_severed": len(severed_ids),
                "fraction_severed": (len(severed_ids) / len(units)) if units else None,
                **{f"severed_{role}": len(ids) for role, ids in sorted(severed_by_role.items())},
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Per-document statistics
# ---------------------------------------------------------------------------


def count_index_entries(text: str) -> dict[str, int | None]:
    """Raw and classified `\\index` entry counts.

    The classified count is delegated to `harvest_syllabus_draft`, loaded by
    path, rather than re-implemented: index labels contain nested brace groups
    and a second brace-balancing implementation is precisely the bug that turned
    "Molteplicita' algebrica" into "Molteplicit" the first time. One
    implementation, one place. ``None`` when the module cannot be loaded --- a
    missing number is better than a differently-computed one.
    """
    raw = len(_INDEX.findall(text))
    try:
        module = _load_harvest_module()
        classified = len(module.harvest(text))
    except Exception:
        return {"index_entries_raw": raw, "index_entries_classified": None}
    return {"index_entries_raw": raw, "index_entries_classified": classified}


def _load_harvest_module() -> Any:
    path = Path(__file__).resolve().parent / "harvest_syllabus_draft.py"
    spec = importlib.util.spec_from_file_location("harvest_syllabus_draft", path)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise ImportError(path.name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def preamble_statistics(source_path: Path) -> dict[str, int]:
    """What the extractor drops before the body, counted rather than asserted.

    The body is everything between ``\\begin{document}`` and its matching end, so
    the preamble --- and the Scientific Word ``%TCIDATA`` blocks that live in it,
    the evidence that these files are authored source --- never reaches the
    stream. Chapter 3 says so and quotes both figures, which is reason enough for
    a script to produce them.

    Line endings are normalised first, as the extractor does: these sources are
    CRLF, and counting the raw bytes would report a preamble two characters
    longer per line than the one the extractor actually skips.
    """
    text = source_path.read_bytes().decode(SOURCE_ENCODING).replace("\r\n", "\n")
    opening = text.find(r"\begin{document}")
    preamble = text if opening < 0 else text[:opening]
    return {
        "preamble_characters": len(preamble),
        "preamble_tcidata_blocks": len(_TCIDATA.findall(preamble)),
    }


def document_statistics(
    entry: CorpusManifestEntry,
    source_path: Path,
    *,
    sizes: Sequence[int],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Per-document figures, the severance curve, and the didactic-couple spans."""
    role_map = ROLE_MAPS.get(entry.document_id)
    extractor = LatexExtractor(encoding=SOURCE_ENCODING, role_map=role_map)
    document = SourceDocument(
        document_id=entry.document_id,
        relative_path=entry.relative_path,
        sha256=entry.sha256,
        page_count=entry.pages,
        title=entry.title,
    )
    output = extractor.extract(document, source_path)
    units = list(output.units)
    stream = output.text

    by_role = {role: 0 for role in StructuralRole}
    characters_by_role: dict[str, int] = {}
    for unit in units:
        by_role[unit.role] += 1
        characters_by_role[unit.role.value] = characters_by_role.get(unit.role.value, 0) + (
            unit.char_end - unit.char_start
        )

    prose_characters = characters_by_role.get(StructuralRole.PROSE.value, 0)
    row: dict[str, Any] = {
        "document_id": entry.document_id,
        "sha256": entry.sha256,
        "encoding": SOURCE_ENCODING,
        "role_map": "exercise_book" if role_map is EXERCISE_BOOK_ROLE_MAP else "default",
        "role_map_declared": entry.document_id in ROLE_MAPS,
        "characters": len(stream),
        "units": len(units),
        "chapters": len(_CHAPTER.findall(stream)),
        "chapters_unnumbered": len(_CHAPTER_UNNUMBERED.findall(stream)),
        "sections": len(_SECTION.findall(stream)),
        "sections_unnumbered": len(_SECTION_UNNUMBERED.findall(stream)),
        "labels": len(_LABEL.findall(stream)),
        "refs": len(_REF.findall(stream)) + len(_PAGEREF.findall(stream)),
        "refs_ref": len(_REF.findall(stream)),
        "refs_pageref": len(_PAGEREF.findall(stream)),
        **count_index_entries(stream),
        **preamble_statistics(source_path),
        # Comments are deliberately not stripped (Chapter 3, §3.3): stripping
        # them would be a rewrite of the author's text, and every offset a unit
        # carries indexes this stream.
        "comment_markers": len(_COMMENT_MARKER.findall(stream)),
        "notation_density": notation_density(stream),
        # The figure that decides whether an LLM-based chunking arm has work to
        # do: characters the markup does not place inside any recognised
        # environment. Emitted on its own rather than left to be derived.
        "unmarked_prose_characters": prose_characters,
        "unmarked_prose_fraction": (prose_characters / len(stream)) if stream else None,
        **{f"units_{role.value}": count for role, count in by_role.items() if count},
        **{f"characters_{role}": count for role, count in sorted(characters_by_role.items())},
    }
    row.update(
        {
            f"length_{role}_{k}": v
            for role, s in lengths_by_role(units).items()
            for k, v in s.items()
        }
    )

    curve = [
        {"document_id": entry.document_id, **r} for r in severance_curve(units, len(stream), sizes)
    ]
    pairs = [{"document_id": entry.document_id, **r} for r in adjacent_pair_spans(units)]
    return row, curve, pairs


# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------


def umath_statistics(path: Path) -> dict[str, Any]:
    from linalg_rag.evaluation.benchmarks import count_image_items, load_umath
    from linalg_rag.verification.reference import ReferenceKind

    items = load_umath(path, include_image_items=True)
    answerable = [item for item in items if not item.has_image]
    kinds: dict[str, int] = {}
    sub_answers = 0
    for item in answerable:
        references = item.references
        sub_answers += len(references)
        for reference in references:
            kinds[reference.kind.value] = kinds.get(reference.kind.value, 0) + 1
    return {
        "dataset": "umath_algebra_test",
        "items_total": len(items),
        "items_with_image_excluded": count_image_items(path),
        "items_answerable": len(answerable),
        "sub_answers": sub_answers,
        # How much of the reference side the CAS can even look at: U-MATH stores
        # LaTeX prose, which D27 routes to OPAQUE rather than parsing.
        "reference_cas_reachable": sum(
            count
            for kind, count in kinds.items()
            if kind in {ReferenceKind.SCALAR.value, ReferenceKind.RELATION.value}
        ),
        **{f"reference_{kind}": count for kind, count in sorted(kinds.items())},
    }


def _topic_column(topic: str) -> str:
    """`Systems of linear equations` -> `topic_systems_of_linear_equations`."""
    return "topic_" + re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", topic.lower())).strip("_")


def ugmath_statistics(path: Path) -> dict[str, Any]:
    """What the EXPORT contains --- not what a run happens to score.

    `include_unreferenced=True` is deliberate and load-bearing. `load_ugmath`
    drops two items whose reference answer is unusable (`ugmath_exclusions`),
    which is right for a run and wrong here: this script describes the source,
    `data/MANIFEST.md` records 498 items for it, and a figure about the corpus
    that moved because a run changed its mind would make the two disagree with
    nothing to say which was meant.

    The exclusion is reported where it belongs --- in the run's own summary, next
    to the denominator it actually shrank.
    """
    from linalg_rag.evaluation.benchmarks import load_ugmath

    items = load_ugmath(path, include_unreferenced=True)
    # What the subset actually covers, read from the dataset's own `topic`
    # column rather than described from memory. `data/MANIFEST.md` carried a
    # hand-written version of this list which omitted one topic entirely and so
    # summed to 477 of 498 --- the practice this script exists to replace.
    topics: dict[str, int] = {}
    for item in items:
        column = _topic_column(item.topic)
        topics[column] = topics.get(column, 0) + 1
    declared: dict[str, int] = {}
    sub_answers = 0
    malformed = 0
    for item in items:
        for variant in item.variants:
            if not variant.answers_are_parallel:
                # Counted, not hidden: one export item really is like this, and a
                # statistic that dropped it would misreport the corpus.
                malformed += 1
                continue
            sub_answers += len(variant.answers)
            for declared_type in variant.answer_types:
                declared[declared_type] = declared.get(declared_type, 0) + 1
    return {
        "dataset": "ugmath_linear_algebra_test",
        "items_total": len(items),
        "variants": sum(len(item.variants) for item in items),
        "variants_malformed": malformed,
        "sub_answers": sub_answers,
        **{f"answer_type_{name}": count for name, count in sorted(declared.items())},
        **dict(sorted(topics.items())),
    }


# ---------------------------------------------------------------------------
# The corpus-text guard
# ---------------------------------------------------------------------------

#: Longer than any role name, dataset id or document id this script emits, and
#: far shorter than any unit of corpus text. A string field exceeding it means a
#: text field slipped into the payload.
MAX_EMITTED_STRING = 80


def emit_no_corpus_text(rows: Iterable[Mapping[str, Any]]) -> None:
    """Refuse a payload carrying anything long enough to be corpus text.

    The output is counts, lengths and role names by construction --- but "by
    construction" is what every leak was before it happened, and `results/` being
    gitignored is not the guarantee this rule deserves.
    """
    for row in rows:
        for key, value in row.items():
            if isinstance(value, str) and len(value) > MAX_EMITTED_STRING:
                raise CorpusTextLeakError(
                    f"field {key!r} holds {len(value)} characters, over the "
                    f"{MAX_EMITTED_STRING} any label this script emits needs. Corpus text "
                    "must not reach a statistics file."
                )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _write_csv(writer: ResultsWriter, name: str, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    columns = sorted({key for row in rows for key in row})
    with writer.path(name).open("w", newline="", encoding="utf-8") as handle:
        csv_writer = csv.DictWriter(handle, fieldnames=columns)
        csv_writer.writeheader()
        csv_writer.writerows([dict(row) for row in rows])


class Tables(NamedTuple):
    """The four tables one run produces, plus what it could not label."""

    documents: list[dict[str, Any]]
    severance: list[dict[str, Any]]
    pairs: list[dict[str, Any]]
    benchmarks: list[dict[str, Any]]
    documents_without_role_map: list[str]

    @property
    def emitted(self) -> tuple[list[dict[str, Any]], ...]:
        """Every table that reaches a CSV, so the corpus-text guard runs on all.

        Derived rather than listed at the call site: the guard is only worth
        having if nothing bypasses it, and a fifth table added to this class and
        forgotten in a hand-written tuple would bypass it silently. A test
        asserts this covers every table-shaped field.
        """
        return (self.documents, self.severance, self.pairs, self.benchmarks)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=list(SEVERANCE_SIZES),
        help="chunk sizes at which to evaluate the severance curve, in characters",
    )
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--report", action="store_true", help="print the figures to stderr")
    return parser


def measure_corpus(data_dir: Path, sizes: Sequence[int]) -> Tables | str:
    """Every table, or the sentence saying why there is nothing to measure.

    The manifest is verified first and the refusal is absolute: statistics over
    files that do not match their recorded digests are statistics nobody can
    reproduce, and this script exists to produce figures the thesis cites.
    """
    summary = verify_corpus(data_dir)
    if not summary.ok:
        return (
            f"corpus does not match the manifest (missing={list(summary.missing)}, "
            f"mismatched={list(summary.mismatched)}). Statistics over unverified files "
            "would not be reproducible."
        )
    entries = parse_manifest(data_dir / "MANIFEST.md")
    documents = [e for e in entries if e.relative_path.endswith(".tex")]
    if not documents:
        return "no LaTeX documents listed in the manifest"

    tables = Tables(
        documents=[],
        severance=[],
        pairs=[],
        benchmarks=[],
        documents_without_role_map=[
            e.document_id for e in documents if e.document_id not in ROLE_MAPS
        ],
    )
    for entry in documents:
        row, curve, pairs = document_statistics(entry, data_dir / entry.relative_path, sizes=sizes)
        tables.documents.append(row)
        tables.severance.extend(curve)
        tables.pairs.extend(pairs)

    for name, statistics_of in (
        ("umath_algebra_test.csv", umath_statistics),
        ("ugmath_linear_algebra_test.csv", ugmath_statistics),
    ):
        path = data_dir / "raw" / name
        if path.is_file():
            tables.benchmarks.append(statistics_of(path))

    for rows in tables.emitted:
        emit_no_corpus_text(rows)
    return tables


def build_manifest(
    data_dir: Path, tables: Tables, *, sizes: Sequence[int], run_id: str | None
) -> RunManifest:
    """The run's identity, over these files **and this code**.

    Without the input digests two runs over different exports share a run id and
    the second overwrites the first. Without the commit, two runs at different
    commits over the same files do --- which is how the role-map fix silently
    replaced the run that had reported 576 exercises. The same failure one level
    up, and both are closed here.
    """
    inputs = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((data_dir / "raw").iterdir())
        if path.is_file()
    }
    config_snapshot: dict[str, Any] = {
        "data_dir": str(data_dir),
        "encoding": SOURCE_ENCODING,
        "severance_sizes": list(sizes),
        "role_maps": {
            k: ("exercise_book" if v is EXERCISE_BOOK_ROLE_MAP else "default")
            for k, v in ROLE_MAPS.items()
        },
        "math_environments": sorted(MATH_ENVIRONMENTS),
        "input_digests": inputs,
        "git_commit": capture_git_state().commit,
    }
    notes = json.dumps(
        {
            "purpose": (
                "descriptive statistics for the corpus chapter, and the corpus-side "
                "evidence for choosing a chunking strategy. Chooses no strategy."
            ),
            "theorem_proof_spans_are_adjacency": (
                "measured as a THEOREM unit immediately followed by a PROOF-like one. "
                "That is a fact about the order of the text, not a proof-of relation: "
                "LatexExtractor refuses to infer PROOF_OF from adjacency, and nothing "
                "here overturns that."
            ),
            "severance_curve_has_no_overlap": (
                "the cost of the cut itself; overlap is a parameter of a strategy, not "
                "a property of the corpus"
            ),
            "documents_without_a_declared_role_map": tables.documents_without_role_map,
        },
        ensure_ascii=False,
    )
    return RunManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        run_id=run_id or f"{EXPERIMENT_ID}-{canonical_hash(config_snapshot)[:12]}",
        created_at=dt.datetime.now(dt.UTC).isoformat(),
        experiment_id=EXPERIMENT_ID,
        research_question=RESEARCH_QUESTION,
        config_hash=canonical_hash(config_snapshot),
        config_snapshot=config_snapshot,
        git=capture_git_state(),
        seeds=SeedState(
            seed=0,
            caveats=("deterministic sweep: nothing is sampled, so the seed governs nothing",),
        ),
        environment=capture_environment(),
        notes=notes,
    )


def _report(
    documents: Sequence[Mapping[str, Any]],
    curve: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    benchmarks: Sequence[Mapping[str, Any]],
) -> None:
    for row in documents:
        print(f"\n{row['document_id']}  ({row['role_map']} role map)", file=sys.stderr)
        print(
            f"  {row['characters']:>9,} characters, {row['units']:>5} units, "
            f"{row['chapters']} chapters, {row['sections']} sections",
            file=sys.stderr,
        )
        print(
            f"  {row['labels']:>5} labels, {row['refs']:>5} refs, "
            f"{row['index_entries_raw']:>5} index entries "
            f"({row['index_entries_classified']} classified)",
            file=sys.stderr,
        )
        density = row["notation_density"]
        unmarked = row["unmarked_prose_fraction"]
        print(
            f"  notation density {density:.3f}"
            if density is not None
            else "  notation density n/a",
            file=sys.stderr,
        )
        print(
            f"  unmarked prose   {unmarked:.3f}   <- decides whether an LLM chunking arm has work"
            if unmarked is not None
            else "  unmarked prose   n/a",
            file=sys.stderr,
        )
    print("\nadjacent didactic couples (a fact about text order, not a relation)", file=sys.stderr)
    for row in pairs:
        if not row["n_adjacent_pairs"]:
            continue
        print(
            f"  {row['document_id']:28s} {row['antecedent']:>12s}->{row['consequent']:<16s} "
            f"{row['n_adjacent_pairs']:>4}/{row['n_antecedents']:<4} "
            f"(coverage {row['coverage']:.0%}), span median {row['median']}, p90 {row['p90']}",
            file=sys.stderr,
        )

    print("\nseverance under a fixed-size cut (no overlap)", file=sys.stderr)
    for row in curve:
        fraction = row["fraction_severed"]
        print(
            f"  {row['document_id']:28s} size {row['chunk_size']:>5}: "
            f"{row['n_units_severed']:>5}/{row['n_units']:<5} units severed"
            + (f" ({fraction:.1%})" if fraction is not None else ""),
            file=sys.stderr,
        )
    for row in benchmarks:
        print(f"\n{row['dataset']}", file=sys.stderr)
        for key, value in sorted(row.items()):
            if key != "dataset":
                print(f"  {key:34s} {value}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    measured = measure_corpus(args.data_dir, args.sizes)
    if isinstance(measured, str):
        print(measured, file=sys.stderr)
        return 2 if "manifest (" in measured else 1
    tables = measured

    manifest = build_manifest(args.data_dir, tables, sizes=args.sizes, run_id=args.run_id)
    run_dir = args.results_root / EXPERIMENT_ID / manifest.run_id
    with ResultsWriter(run_dir, manifest) as writer:
        _write_csv(writer, "documents.csv", tables.documents)
        _write_csv(writer, "severance_curve.csv", tables.severance)
        _write_csv(writer, "didactic_pairs.csv", tables.pairs)
        _write_csv(writer, "benchmarks.csv", tables.benchmarks)

    print(f"wrote {run_dir}", file=sys.stderr)
    if tables.documents_without_role_map:
        print(
            f"WARNING: no declared role map for {tables.documents_without_role_map}; read "
            "with the default map. If one of these is an exercise book, its worked "
            "solutions are mislabelled as proofs (D19).",
            file=sys.stderr,
        )
    if args.report:
        _report(tables.documents, tables.severance, tables.pairs, tables.benchmarks)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
