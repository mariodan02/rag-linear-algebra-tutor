# Corpus manifest

Provenance and integrity record for the knowledge base. The sources it describes
belong in `data/raw/` but are **not included in the public repository**:
`data/raw/README.md` lists them and explains how to obtain them. The two
benchmark exports can be downloaded from the Hugging Face Hub at the revisions
recorded below; the two GAL books stay with the course's teaching staff.
Everything *derived* from them --- `data/extracted/`, chunk texts, results ---
stays out as well: a derived artefact committed beside its input is one that
can stop matching it without anything failing.

The checksums are the point of this file. They pin *which* bytes a figure was
computed over, so a source re-exported, hand-fixed or replaced by a newer Hub
revision is caught rather than silently changing every number downstream.

Verify with:

```bash
make manifest                       # or: python scripts/verify_manifest.py
```

## Format

A markdown table. `document_id`, `relative_path` and `sha256` are required;
`pages`, `title`, `isbn` and `note` are optional. Column order is free and
unknown columns are ignored. `relative_path` is relative to `data/`.

Compute a checksum with `sha256sum data/raw/<file>.pdf`.

Do not hand-write a checksum: an entry whose digest was typed rather than
computed silently defeats the check it exists to perform.

## Documents

| document_id | relative_path | sha256 | pages | title | isbn | note |
|---|---|---|---|---|---|---|
| gal_algebra_lineare_2ed | raw/algebra-lineare-2ndEditionVF.tex | d245efb9f6fa05def1bc3aafa76edbf81755a49bb8290a65c465b2fb72ff5251 | - | Algebra lineare — Giovannina Albano, Ciro D'Apice, Saverio Salerno, CUES, 2002 | 978-88-87030-40-2 | GAL theory textbook, authored LaTeX (see below). ISO-8859-1 + CRLF. Bibliography from the printed edition, not from the source, which carries none; 114 printed pages. Which edition this source is remains open — see caveat 4. |
| gal_libro_esercizi_2011 | raw/LibroEse2011_ISBNCorretto_VF.tex | 4cb4c71e621521a88a94161ccf85501ccd36402edec60d77cc77adbbc8482f7b | - | La prova scritta di geometria: tra teoria e pratica — Giovannina Albano, CUES, 2011 | 978-88-95028-85-9 | GAL exercise book, authored LaTeX (see below). ISO-8859-1 + CRLF. Bibliographic provenance complete: title, author, publisher, year and ISBN all read from the book's own front matter. |
| ugmathbench_linear_algebra_test | raw/ugmath_linear_algebra_test.csv | 3a5eb2b84a2325a7c6b69dcbb604f483a2ab41c258a37baa1e388f7e22920156 | - | UGMathBench (Linear_algebra, test split) | - | External benchmark, not corpus. HF dataset UGMathBench/ugmathbench, config Linear_algebra, split test. 498<!--verify:ugmath_items--> items, three problem variants each. Upstream licence GPL-3.0. Hub revision `8ab16f0c131a9b3b52195e64175cb5a8f3881bbf` (lastModified 2025-02-26). Re-exported so that the list columns are JSON: the previous export wrote them as numpy reprs, which do not round-trip. |
| umath_algebra_test | raw/umath_algebra_test.csv | 59e0e4e77649c6477f34fc291f9343a179d126fe9ed5b24a423def98c63770a7 | - | U-MATH (algebra subset, test split) | - | External benchmark, not corpus. HF dataset toloka/u-math, split test, filtered to subject `algebra`. 180<!--verify:umath_items_total--> items, of which 30<!--verify:umath_image_excluded--> carry an image (see caveat below). Hub revision `7210f97b3f21122c3a90126935e966ca7d8951b6` (lastModified 2026-01-30), confirmed by re-exporting to a scratch location and comparing digests: identical. |

### Caveats on the rows above

Mostly about the two benchmark rows, which are **not** textbook corpus: they are
public datasets exported from the Hugging Face Hub, recorded here because
`make manifest` checks this file and provenance for them was otherwise
unrecorded. Caveat 4 is the exception and concerns the theory textbook; it sits
here rather than in a section of its own because everything a reader needs to
judge these rows should be in one place. Five things worth stating:

1. **The upstream revision is now recorded for both.** The SHA-256 pins the
   local export byte-for-byte, which is what reproducibility needs day to day,
   but it does not say which Hub revision produced it.

   For U-MATH this was established without touching the data: the dataset was
   re-exported to a scratch location and its digest compared with the committed
   file. They are **identical**, so the committed export is reproducible
   byte-for-byte from revision
   `7210f97b3f21122c3a90126935e966ca7d8951b6`. Stated precisely, because the
   two claims differ: this shows the named revision *produces* our file, not
   that the original download was taken at it --- an earlier revision whose
   relevant rows were unchanged would give the same bytes. For reproducibility
   the distinction does not matter, since the file can be regenerated from a
   named commit; for a claim about history it would, so it is not made.

   The re-export was not cosmetic. The previous UGMathBench file wrote its list
   columns as numpy reprs, which `ast.literal_eval` silently concatenates into a
   single element --- so a count of sub-answers read back from it was wrong
   without raising. The fixed export writes them as JSON, and all 4,482 list
   cells now round-trip.
2. **Their licences are not this repository's licence.** UGMathBench is
   GPL-3.0 upstream. That does not affect the licence of `src/`, since neither
   dataset is redistributed here, but it does constrain how the data may be
   passed on.
3. **30 of the 180 U-MATH algebra items have `has_image` true.** They reference
   an image and are not answerable from text alone, so a text-only pipeline
   cannot be scored on them. Excluding them is a defensible choice; excluding
   them *silently* is not --- whichever is done, the count has to be reported
   alongside the result, or the denominator is wrong.
4. **The theory textbook's bibliography comes from the printed edition, not from
   the source, and one thing about it is still open.** The exercise book's source
   carries its own front matter --- a title page naming *La prova scritta di
   geometria: tra teoria e pratica* by Giovannina Albano, a CUES colophon,
   `Copyright CUES 2011` and `ISBN 978-88-95028-85-9` --- so its row above is read
   from the file.

   The theory source has none of it: no title page, no author, no publisher, no
   ISBN, no copyright line. It opens directly on `\chapter{Strutture algebriche}`.
   Its row was therefore `unknown` until the details were supplied from the
   printed book: *Algebra lineare*, by Giovannina Albano, Ciro D'Apice and
   Saverio Salerno, CUES, 1 August 2002, 114 pages, ISBN-13 978-88-87030-40-2
   (ISBN-10 88-87030-40-5).

   Four things were checked rather than taken on trust, and all four agree: both
   ISBN checksums are valid, so nothing was mistyped; the 2002 publication falls
   inside the source's own authoring window (Scientific Word metadata: created
   2000-10-20, last revised 2003-02-02); `Language=Italian` matches; and the
   source over 114 printed pages is between 940 and 970 characters a page,
   which is what a mathematics text with display equations looks like.

   The fourth check used to name a **110,577-character body**, and that figure
   matched nothing: the file is 113,226 bytes, 109,922 characters once CRLF is
   normalised to LF, and 107,304 characters as the extractor reads it
   (`documents.csv`, `characters`). The three give 993, 964 and 941 characters a
   page, which is why the check survived being wrong --- it is a plausibility
   argument, and every candidate figure passes it. Same shape as the 1,107,887
   that once stood for the corpus size, and it is written here rather than
   quietly deleted for the same reason: a wrong number backing a true conclusion
   has nothing to trip over.

   **What is still open is the edition.** The source was last revised
   2003-02-02, *after* the 2002 publication date, and the filename says
   `2ndEdition`. So this file may well be the source of an edition later than the
   one the ISBN identifies. That matters here specifically, because the point of
   recording an ISBN is that a reader who obtains the same edition can confirm
   byte-identical inputs --- and that promise does not hold if the ISBN names the
   first edition while the source is the second. The ISBN is recorded as what it
   is, the edition is not asserted, and resolving it needs the copy the file was
   authored from.

   The **114 pages stay in this note rather than in the `pages` column**. They
   are a property of the printed book; the file is LaTeX and has no pages until
   compiled, which is why `ExtractedUnit.page_start` is `None` for it. Putting
   them in the column would suggest page attribution is available, and it is not.

5. **UGMathBench items carry three variants of each problem**
   (`problem_v1`/`v2`/`v3`) with matching answers. That is the benchmark's
   memorisation control, not three separate items: scoring all three as
   independent would inflate the sample size threefold.

Topic coverage of the UGMathBench rows, as exported: systems of linear
equations 146, matrices 62, matrix factorizations 21, Euclidean spaces 61,
inner products 61, linear transformations 60, eigenvalues and eigenvectors 35,
determinants 29, abstract vector spaces 23 --- 498 in total. Most of these fall
in the **fully verifiable** stratum (§2.7.3), which is what makes the set usable
as a CAS-checkable comparison point.

These counts now come from the `topic_*` columns of `benchmarks.csv` in a
`corpus_stats` run (`scripts/corpus_stats.py`), which is what makes them
citable. The hand-written version of this list they replace **omitted matrix
factorizations entirely** and therefore summed to 477 of 498 --- an incomplete
list rather than a wrong number, and so invisible to `verify_prose.py`, which
checks figures a document declares and cannot notice a row that was never
written down.

Whether these belong under `data/` at all is an open question: `data/` is
described as the corpus, and `eval_sets/external/` exists for external
evaluation datasets. Moving them is a layout decision, not a safety one --- they
are gitignored either way.

## Textbook sources: authored LaTeX, not a PDF conversion

The two GAL textbooks under `data/raw/`
(`algebra-lineare-2ndEditionVF.tex`, `LibroEse2011_ISBNCorretto_VF.tex`) are
**authored LaTeX source**, not output of a PDF-to-LaTeX conversion. The evidence
is in the files, and it is **not the same evidence in both**, which matters
enough to spell out.

*Both* carry Scientific Word authoring metadata, but different lines of it: the
textbook has `%TCIDATA{Created=Fri Oct 20 18:11:52 2000}` and
`LastRevised=Sun Feb 02 10:08:11 2003` and **no** `Version` line at all; the
exercise book has `%TCIDATA{Version=5.50.0.2890}` and
`Created=Tuesday, April 19, 2011`. Neither file carries the other's.

*Only the exercise book* carries a reference apparatus: 493<!--verify:exercise_book_labels--> `\label` with
2,687<!--verify:exercise_book_refs--> cross-references (1,453<!--verify:exercise_book_refs_ref--> `\ref` and 1,234<!--verify:exercise_book_refs_pageref--> `\pageref`) and 262<!--verify:exercise_book_index_entries--> `\index`
entries. The textbook has 15 labels, 17 cross-references and no index. A
cross-reference apparatus and an index do not survive extraction from a rendered
PDF, so where they exist they settle the question; for the textbook the metadata
carries the argument on its own.

These figures come from `scripts/corpus_stats.py`, which is what makes them
citable. Two earlier drafts of this paragraph were wrong in ways worth keeping
on the record: one said 1,797 `\ref`, a number matching neither command's count
nor their total; the other listed both books' metadata and the exercise book's
apparatus as one undifferentiated pile of "evidence in the files", which reads as
though the textbook were as richly marked up as the exercise book. It is the
opposite, and Chapter 3 turns on that asymmetry --- the richly marked book is the
one used for *evaluation*, the sparsely marked one is the *retrieval* corpus.

Two consequences:

1. **No unrecorded conversion step exists**, so nothing about their fidelity has
   to be qualified. Structure is read from the markup by `LatexExtractor`
   (`src/linalg_rag/ingestion/latex.py`), which records its own configuration in
   `ComponentProvenance` like any other component.
2. **They are listed above as source documents**, since the checksum of the
   `.tex` is what pins the input the pipeline actually reads. Their
   *bibliographic* provenance is still incomplete --- publisher, edition and ISBN
   are unrecorded, and neither file declares a `\title`, so those cells are
   blank rather than guessed. Fill them in from the printed books. They live in
   `data/raw/` because they are inputs, not derived artefacts; `data/extracted/`
   is for what our own extractors write.

### The three stages under `data/`

Only the first has contents today, and the split is worth stating because two of
the three directories are empty and nothing in the code explains them. (Written
as a list rather than a table on purpose: `corpus_manifest.py` parses **every**
table in this file as manifest rows, so a second one breaks the parse.)

- **`data/raw/`** --- the four inputs: two authored LaTeX sources and two
  benchmark CSVs. Fetched, never generated. Populated.
- **`data/extracted/`** --- plain text plus a per-document report, one file per
  source, written by `scripts/extract_corpus.py` (`--output-dir`, default
  `<data-dir>/extracted`). Empty: the script has not been run to completion on
  this working copy.
- **`data/processed/`** --- **nothing yet, and no code names it.** Kept as the
  intended home of chunked units once chunking exists. Until something writes
  it, it is a placeholder and not a stage.

`data/**` is gitignored except this manifest, and git does not track empty
directories, so none of the three is versioned: they exist on a working copy and
are recreated by whoever needs them. `extract_corpus.py` creates its own output
directory, so nothing has to pre-exist.

The corresponding PDFs, if added, are a separate row each: same book, different
byte stream, different extraction path.

### Encoding

Both files are **ISO-8859-1 with CRLF line endings**, not UTF-8. `LatexExtractor`
must be constructed with `encoding="latin-1"` for them and refuses to guess: a
wrong decode shifts every character offset and silently corrupts every chunk
boundary computed downstream.
