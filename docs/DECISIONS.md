# Methodological decisions

Decisions that shape what the numbers in this thesis *mean*, with the reasoning
that produced them and the cost each one carries. They are recorded here, under
version control, because a defence is likely to ask "why did you measure it that
way?" and because the alternative to each of these was defensible too --- what
makes the choice sound is the argument, not the code.

Scope: this file records **measurement and reporting** decisions. Purely
technical choices live in `# DESIGN:` comments next to the code. Corpus
provenance lives in `data/MANIFEST.md`.

Each entry states: what was decided, why, what it costs, and where it is
enforced. An entry marked **PENDING** has not been decided; do not let code
settle it by accident.

---

## D1. Correctness is reported per verifiability stratum, never aggregated

**Decided.** A CAS-certified determinant and an LLM-judged proof sketch are
different kinds of measurement. Their mean has no interpretation, but it looks
authoritative, which is worse than having no number at all.

Reporting is per `(stratum, instrument)` pair. There is no code path that
produces a single cross-stratum correctness figure.

**Cost.** No headline accuracy. Every table carries three or more rows where a
reader might expect one, and the thesis has to explain why that is a feature.

**Enforced in** `evaluation/aggregation.py`. `StratifiedCorrectnessReport`
raises `StratumAggregationError` on `overall_accuracy()`, `mean()`, `float()`,
`sum()` and the arithmetic operators --- the ways an aggregation happens by
accident rather than on purpose.

## D2. Abstention is a third outcome, never folded into "incorrect"

**Decided.** Symbolic zero-equivalence is undecidable in general. A timeout, an
unparseable claim or a missing decision procedure is a limit of the *instrument*,
not evidence that the generator was wrong.

`VerificationOutcome` has four values: `VERIFIED`, `REFUTED`, `ABSTAINED`,
`ERROR`. Every `ABSTAINED` result must carry an `AbstentionReason`.

**Cost.** Reliability cannot be summarised as one rate. Accuracy is computed over
*decided* items and always printed next to the abstention count; a reader who
ignores the second number will overstate the first.

**Enforced in** `types.py`. `VerificationResult.__bool__` **raises**, so
`if result:` cannot silently re-collapse the three outcomes into two.

## D3. When outcomes combine, the worst one governs

**Decided.** Within a step with several claims, or a solution with several steps:

    REFUTED  >  ERROR  >  ABSTAINED  >  VERIFIED

Two consequences, both intended:

- one refuted claim refutes the whole step: it contains a false statement;
- a step with `[VERIFIED, ABSTAINED]` is **ABSTAINED, not VERIFIED**. A partly
  checked step is not a checked step, and calling it verified would report
  reliability that was never measured.

**Cost.** The abstention rate will look high, and at first glance the CAS will
look broken. It is not: that is the honest count of what it could actually
decide. The alternative rule --- verified if any claim verified and none refuted
--- inflates reliability by construction.

**Enforced in** `types.py` (`worst_outcome`), with the rationale in its
docstring; applied by `evaluation/benchmarks.py`, `evaluation/aggregation.py`,
`evaluation/gal_harness.py` and `verification/numeric.py`.

*This line used to read `evaluation/benchmarks.py` (`_worst_outcome`).* The file
was a place the rule is used rather than where it lives, and **`_worst_outcome`
has never existed** --- the function is public and unprefixed, and one
implementation is deliberate: "a second copy that drifted would change
reliability numbers without anyone editing a rule". The path resolved, so the
enforcement check passed while the sentence was false, for as long as the entry
has existed. The tenth hand-written fact in this repository to be wrong, and the
first found as a *name* rather than as a number;
`TestEverySymbolNamedInProseExists` is the check that now would not let it
through.

**One precondition, made checkable after it failed.** The rule reduces a *set*
of outcomes, and every path that collects that set does so by claim id ---
`VerificationResult.claim_id` joins an outcome back to its claim, and
`solution_correctness` takes a `Mapping[claim_id, outcome]`. Nothing enforced
that ids were unique within a solution, so a duplicate did not raise: it
**erased an outcome**, the later overwriting the earlier. A REFUTED claim
followed by a VERIFIED one left the derivation reported as VERIFIED --- a false
certification produced by a bookkeeping detail, with the worst-outcome rule
bypassed rather than violated. `Solution` now refuses a duplicate at
construction (`types.py`, `_check_claim_ids_are_unique`).

## D4. The LLM judge and the CAS are never merged into one score

**Decided.** They are recorded in separate columns and compared. The measurement
of interest is their *disagreement*, in particular the cell where the judge
accepted a derivation the CAS refuted --- that is what RQ3 exists to quantify.

Where an LLM judge is the only available instrument, its output is audited
against a human-annotated sample and the agreement rate is reported beside the
result. `Instrument` travels with every correctness record so the distinction
cannot be lost at reporting time.

**Cost.** No single "was it right" column for U-MATH. Downstream tables and plots
have to carry both instruments.

**Enforced in** `evaluation/benchmarks.py` (`DoubleVerdict`, `UMathResult`).

## D5. Verification is step-level, never answer-level

**Decided.** A correct final answer is not evidence of a correct derivation, and
a correct sub-result is not evidence of a correct composition. The empirical
motivation is the two-thresholds finding: perfect determinant accuracy coexists
with near-total eigenvalue collapse at the same matrix dimension.

**Cost.** The generator must emit individually checkable steps, which constrains
prompting and parsing; a model that answers in one block cannot be scored at all.

**Enforced in** `types.py` (`Solution` is a sequence of `SolutionStep`, each with
its own `FormalClaim`s) and in the `VerificationTool.verify_step` signature.

## D6. The verifier is independent of the generating model

**Decided.** A model that confabulates a determinant will also confabulate a
check of it. The verifier is a separate decision procedure, and the judge must
not be the same model instance that produced the solution being judged.

**Cost.** Two model configurations to manage per run, and the judge's cost is
additive.

**Enforced in** nothing yet, and the gap is the decision's own subject: no
`LLMBackend` is registered, so there is no generating model to be independent
*of*. The rule binds the moment one exists, and the place it will bind is
wherever the judge is configured --- which is why it is recorded before the code,
not after.

## D7. Undefined metrics return `None`, never `0.0`

**Decided.** A query with no relevant document has no recall; a stratum with no
decided item has no accuracy. Recording those as zero would depress a mean with a
value that was never measured.

**Cost.** Every consumer has to handle `None`. In result CSVs undecided is
written as an empty cell, which a naive `pandas` read will turn into `NaN` --- do
not `fillna(0)`.

**Enforced in** `evaluation/retrieval_metrics.py` and
`manifest.py::ResultsWriter.write_csv`.

## D8. U-MATH items carrying a figure are excluded, and counted

**Decided.** 30 of the 180 items in the algebra subset have `has_image` true.
They are not answerable from text alone, so a text-only pipeline cannot be scored
on them. They are dropped from scoring and the count is reported alongside the
results.

**Cost.** The evaluated set is 150, not 180. Any comparison against a published
U-MATH figure is therefore not like-for-like and must say so.

Excluding them *silently* would corrupt the denominator, which is the failure
this entry exists to prevent.

**Enforced in** `evaluation/benchmarks.py` (`load_umath`, `summarise_umath`).

## D9. UGMathBench's three variants are one item, not three

**Decided.** Each item ships three rephrasings with matching answers. That is the
benchmark's memorisation control, not three independent problems: scoring them
separately would inflate the sample size threefold.

**Effective accuracy** counts an item only when *every* variant is verified, and
is three-valued:

- `True` --- every variant verified;
- `False` --- at least one refuted, and none undecided;
- `None` --- any variant abstained. There is no way to tell whether the system
  had mastery, and forcing this to `False` would report the verifier's blind spot
  as the model's error.

**Cost.** Three generations per item, so three times the latency and token cost.
The ratio's denominator (whether undecided items are excluded or counted as
failures) is deliberately **not** computed in code --- it is a reporting decision
that belongs in the thesis text.

**A fourth value existed and should not have.** An item with **no** variants
scored `effective_accuracy=False` and `consistent=True` --- the system reported
as failing a question nobody could ask it. It was reachable rather than
theoretical: `load_ugmath` keeps a variant only when its problem column is
non-empty, so a row whose three problem columns are all empty produced an item
with no variants and was appended anyway. The expression was
`n_verified == len(decided) and bool(decided)`, and the `and bool(decided)` says
somebody saw the empty case; `False` was the wrong answer to it, by this
entry's own third bullet and by D7.

Fixed in three places, because one would have left the state constructible:
`UGMathItem.variants` now requires at least one; `ugmath_exclusions` reports such
a row as a **declared exclusion** with its reason, the way the
`"No correct answer specified"` rows already are, so it appears beside the
results instead of inside them; and the scoring returns `None` for an empty set,
explicitly and unreachably, since the previous form's failure was exactly that it
had no branch for it.

**Latent when found**: zero rows in the shipped export are like this, so no
figure moves. The export is regenerable and has been regenerated once already in
this project, and a test now asserts the export still has none --- if that ever
fails, the exclusion count moves with it and is reported.

**Enforced in** `evaluation/benchmarks.py` (`UGMathResult`, `UGMathItem`,
`ugmath_exclusions`, `summarise_ugmath`), with `tests/test_ugmath_empty_item.py`
pinning that the state cannot be constructed, that the loader excludes rather
than scores, that a healthy export is untouched, and that the old expression
returned `False`.

## D10. The GAL textbooks are ingested from authored LaTeX, not from PDF

**Decided,** on evidence from the files: Scientific Word authoring metadata in
both (`%TCIDATA{Created=...2000}` and `LastRevised=...2003` in the textbook,
`%TCIDATA{Version=5.50.0.2890}` and `Created=...2011` in the exercise book ---
neither file carries the other's lines), a working `\label`/`\ref` apparatus
(493<!--verify:exercise_book_labels--> labels, 2,687<!--verify:exercise_book_refs--> refs in the exercise book) and, in the exercise book, an
`\index`. None of that survives extraction from a rendered PDF, so these are
source documents and no unrecorded conversion step sits upstream.

Structure is therefore **read from markup, not inferred from layout**, and
`role_confidence` is 1.0 for a recognised environment --- a fact about the source
rather than a guess.

**Cost.** The extraction-fidelity confound still applies to any source that
arrives only as rendered PDF, so the chapter has to say which sources it covers.
Two further consequences:

- a LaTeX source has no pages until compiled, so `page_start`/`page_end` are
  `None` for these documents. Page references for citation would have to come
  from the compiled PDF's `.aux`, which nothing currently reads;
- the sources are ISO-8859-1 with CRLF. The encoding is never guessed: a wrong
  decode shifts every character offset and silently corrupts every chunk
  boundary computed from it.

**Enforced in** `ingestion/latex.py`, `ingestion/reading.py`.

## D11. Cross-references are read; `PROOF_OF` is not inferred from adjacency

**Decided.** `\ref` edges are emitted as `UnitRelation.REFERENCES` at confidence
1.0, because the source states them. A proof that *follows* a theorem usually
proves it, but "usually" would have to be given a confidence number, and that
number would be invented.

**Cost.** The relation graph is sparser than it could be, and composite
theorem-proof units have to be recovered another way if RQ1 needs them.

**Enforced in** `ingestion/latex.py`, which emits `UnitRelation.REFERENCES` for
`\ref` edges and nothing for adjacency, and says so at the top of the module.
`scripts/corpus_stats.py` reports adjacent pairs as *facts about the order of the
text*, never as relations, for the same reason.

## D12. Retired --- the baseline's unit is open, and is P9

**This entry recorded as *decided* the question P9 records as *open*.** Same
question, same reasoning, the same enforcement file, opposite status. Nothing
else in the repository agreed with it: `chunking/fixed_size.py` names P9,
`DA-DECIDERE.md` §4 lists it among the choices still to make, and the working
notes carry it as pending. D12 was the only place saying it was settled.

The reasoning D12 gave --- characters are tokeniser-independent, and the tokeniser
cannot be fixed while the embedding model is an RQ1 variable --- is not lost: it
is the first of the two readings P9 sets out. What D12 did was pick one of them
and call the question closed, before the arm that makes the two differ exists.

**Retired rather than deleted**, on the convention this record already uses in
the other direction (D19 was P7, D20 was P8): a number that appears in a note
written before the move must still resolve to something a reader can find. The
live entry is **P9**.

**Enforced in** nothing: a retired entry enforces nothing by definition.

Where the live question is enforced, P9 says --- and only P9 says it, which is the
point: two entries claiming one enforcement point with opposite status is what
went unnoticed here, and `TestTheEnforcementLinkGoesBothWays` now fails on it.

## D13. Results without a run manifest are unusable

**Decided.** Every run records git commit, dirty flag, config hash and snapshot,
model identifiers and versions, seeds, and environment. A result set without one
has no traceable provenance and does not enter the thesis.

A run against a dirty working tree is refused unless the config opts in, because
its code state cannot be reconstructed from a commit.

**Cost.** Experimenting requires either committing first or setting
`allow_dirty_worktree: true`, which marks the run as non-reproducible.

**Enforced in** `manifest.py`. `ResultsWriter` writes the manifest before it will
hand out an output path; `ResultsReader` refuses a run directory without one.

## D14. The claim IR is a structured grammar, not LaTeX (was P1)

**Decided.** `ClaimSyntax.CLAIM_JSON`: the generator emits a claim whose operator
is a declared field and which carries its own symbol declarations. Leaves, and
benchmark reference answers that are natively infix, use `PYTHON_EXPR`. The
`LATEX` and `SYMPY_SREPR` members were deleted from the enum rather than left
unused, so no claim can be routed down a path measured not to work.

**Why.** `parse_latex` was run over real claims from the GAL sources and both
benchmark CSVs. What decides it is the failure *mode*, not the failure rate: on
linear-algebra notation the parser frequently does not raise, it returns the
wrong expression.

    \det A                   ->  A*det            a product of four symbols
    \operatorname{rank}(A)   ->  operatorname*(A*(r*(a*(k*n))))
    A^{-1}                   ->  1/A              reciprocal, not inverse
    A^T                      ->  A**T             exponentiation by a symbol T
    \lambda_1=2,\lambda_2=3  ->  Eq(lambda_1, 2)  second equality dropped
    AB \neq BA               ->  False            refutes a true statement

None of these raises. The last is the sharpest: matrix non-commutativity is both
true and standard, and it is *refuted*, because SymPy symbols commute by
default. A raised exception is safe --- it routes to ABSTAINED (D2). A silent
misparse manufactures a VERIFIED or REFUTED that nothing backs, and it is
undetectable after the fact.

Setup: SymPy 1.14.0, `antlr4-python3-runtime` 4.11 and the Lark backend, 5 s
parse budget. Sample: 9,963 math spans harvested from `data/raw/*.tex` (inline
and display environments), 495 inline spans from the 180 U-MATH `golden_answer`
fields, 7,527 answer elements from the 1,494 UGMathBench variants.

On the GAL sources, "clean" meaning parsed *and* carrying no danger signal:

| | parsed | of those, flagged | parsed and clean |
|---|---|---|---|
| antlr | 7,837 / 9,963 (78.7%) | 1,407 | 6,430 / 9,963 (64.5%) |
| lark | 4,811 / 9,963 (48.3%) | 141 | 4,670 / 9,963 (46.9%) |

The backends disagree on accept-versus-reject for 3,258 spans (32.7%), and are
complementary rather than ordered --- lark reads `pmatrix` but not `\det`, antlr
the reverse --- so "choose the better backend" was not an available answer.

Danger signals among antlr's 7,837 accepted spans (a span may carry more than
one, so these do not sum to 1,407): operator-as-symbol 927, relations dropped
404, matrix lost 232, relation collapsed to a Boolean 137, inverse read as
reciprocal 46, transpose read as power 6.

**Limitation of that detector, which any citation must carry.** It recognises
LaTeX *operator* misparse. It does not recognise "this input was never LaTeX":
it flagged 0 of the UGMathBench elements even though `no` parses to `n*o` and
`s1` to `s*1`. The UGMathBench evidence is therefore the separate comparison
below, not the 0. Read as an overall silent-misparse rate the figures above are
a **lower bound**.

Cross-checking UGMathBench against the parser its syntax actually matches:
`parse_latex` accepts 7,390 / 7,527 (98.2%) and `parse_expr` 7,321 / 7,527
(97.3%); of the 7,201 both accept, they return different values on 544 (7.6%),
and inspection of those shows the LaTeX reading is the wrong one (`-x1+(-6)*x2`
read as `-2*6*x - 1*x*1`). High acceptance here measures nothing, because the
input was never LaTeX.

**Caveat on the UGMathBench counts.** They were taken from the stale export
currently in `data/raw/` --- the pre-fix file whose list columns are numpy
reprs --- split with a regex, because `ast.literal_eval` silently concatenates
adjacent string literals there. The element counts therefore depend on that
workaround and must be recomputed after the file is regenerated with
`scripts/prepare_datasets.py --force`. The qualitative finding (these answers
are infix, not LaTeX) does not depend on it.

Two shape findings about the reference answers, which bear on how RQ3 is built:
UGMathBench answers are lists, 1,118 of the 1,494 variants holding more than one
element, and 633 of the 7,527 elements (8.4%) have an answer type (`TF`, `MCS`,
`MCM`, `OL`, `UOL`) that is a choice or a truth value rather than an expression,
so they must never reach the CAS as expressions. U-MATH `golden_answer` is
prose with inline math: 142 of 180 contain prose alongside the math, 34 of 180
hold several numbered sub-answers, 1 contains no math at all. Claim extraction
is therefore required on the **reference** side too, not only on generated
solutions --- a cost that falls on RQ3 regardless of which IR was chosen.

Declaring the operator removes the inference that produces the whole class of
defect. Declaring the symbols is what makes it *checkable* that a parse produced
only the symbols it should have: raw LaTeX carries no symbol table, so that
check is not expressible there at all. Four guards follow, one per measured
failure mode --- symbol closure, relation arity, no premature Boolean, shape
conformity --- and a guard that fires yields ABSTAINED with the guard named in
`detail`, so the abstention rate stays decomposable without new
`AbstentionReason` members.

**Cost.** Three, all accepted. The generator must emit a structured format
instead of the LaTeX it produces most naturally, which may cost accuracy on the
generation side and is not yet measured. The abstention rate will rise, since
guards abstain where a LaTeX pipeline would have returned a confident wrong
answer --- that is the measurement working, not failing (D2). And no comparison
arm was built: quantifying "how wrong would parsing LaTeX have been?" would have
made a reportable number, but it is a second IR to maintain against an October
2026 deadline and it blurs what RQ3 measures. The question is answered
qualitatively from the failure modes above.

**Not yet measured: what the model emits reliably.** No `LLMBackend` is
registered, so only the parsing half of the empirical question could be
answered. `CLAIM_JSON` is the option that degrades safely under that unknown: a
malformed emission fails schema validation loudly, whereas malformed LaTeX is
accepted and lies. Measuring it can change the grammar's shape, not the decision
to have one.

**Provenance of the figures above --- settled, with one gap named.** They were
first taken with a throwaway harness, which by the repository convention made
none of them citable. `scripts/measure_claim_syntax.py` is the versioned
rewrite; it reproduces every figure above exactly **except the three
`parse_expr` cross-check figures** --- 7,321, 7,201 and 544 --- which it does not
compute at all: the script never imports `parse_expr`, and its recorded run
carries only the `parse_latex` side (`n_parsed` 7,390 of 7,527 for
`ugmath_element`). Those three stay uncitable until the script grows that arm;
the qualitative finding they support --- these answers are infix, and reading
them as LaTeX is what produces `-2*6*x - 1*x*1` --- does not depend on them. The
rest writes to `results/` with a run manifest that pins
the SymPy version, the git commit, the digest of each input file, and the
detector's coverage limits beside its counts (D13). **All three sources are now
measured and citable from a recorded run.**

Closing the UGMathBench gap required re-exporting that dataset, since the file on
disk wrote its list columns as numpy reprs and the script refuses to work around
that: a count taken through a regex over a known-broken input is not reproducible
by anyone. The re-export is recorded in `data/MANIFEST.md` with its new digest
and, for the first time, the Hub revision it came from
(`8ab16f0c131a9b3b52195e64175cb5a8f3881bbf`). All 4,482 list cells now round-trip
as JSON, and the element count the regex had produced turned out to be right ---
which was luck, not method, and is exactly why the workaround was not kept.

Three things the rewrite had to get right, all of which were failure modes rather
than omissions:

* it **smoke tests each parser backend before sweeping**. Importing `parse_latex`
  succeeds even when antlr or lark is absent, so the first version produced a
  full result set of zeros that was indistinguishable from a parser which had
  read nothing. A measurement that cannot be told apart from a broken environment
  is the failure this entry is about, arriving from the other side;
* it **measures what it can and records what it refused in the manifest**, rather
  than sinking a whole run over one unrelated dataset --- but a partial run that
  read as complete would be worse than no run, so the omission appears in the
  manifest, the console output and the exit status;
* it **hashes its inputs into the run identity**. Without that a re-export
  produces the same run id as the run before it and silently overwrites it, which
  is precisely what happened on the run that regenerated UGMathBench. A
  measurement is over *these* files and its identity has to say so, or two
  different results share a directory and only the later one survives to be
  cited.

**The closed namespace is now pinned, and it was not.** The sentence this entry
rests on --- never a bare `sympify`, which resolves `N`, `E`, `I`, `beta` to
SymPy built-ins instead of symbols --- had no test of any kind. The parser does
refuse all four, but a widened `local_dict`, or a switch back to `sympify`, would
have broken nothing in the suite.
`tests/test_verification_hostile_leaves.py` asserts it over eleven such names,
together with the half that matters just as much: a claim that *declares* a
symbol called `I` or `N` gets exactly that symbol and nothing else.

The same file pins what an audit found the parser already withstands ---
`__import__`, `eval`, `exec`, attribute access, indexing, comprehensions,
conditionals, lambdas, sets, dicts, tuples, string and bytes literals, booleans,
relations, and the operators outside the vocabulary (`^` above all, which is
exclusive-or in this syntax, so `2^3` is 1 rather than 8). Every refusal must be
a `LeafParseError`, because that is the one exception the caller routes to
ABSTAINED; any other type would escape as an error about the mathematics. The
value here is not the discovery --- nothing was broken --- but the pinning, in
the one component where a defect yields a false VERIFIED rather than a crash.

**Two computational bombs pass the parser on purpose**, and the mitigation is
now asserted rather than only described. `9**9**9` parses unevaluated, because
`evaluate=True` would compute it during parsing, where a SIGALRM cannot help:
the work happens inside CPython's integer power and no signal is delivered until
it returns. Left unevaluated, the cost lands in the bounded simplification, and
a half-second budget raises `TimeLimitExceeded` on schedule. A bomb that cancels
structurally (`9**9**9 - 9**9**9`) is still decided instantly, so the bound does
not turn cheap work into an abstention.

**Enforced in** `types.py` (`ClaimSyntax` has no LaTeX member to select),
`verification/leaves.py` and `verification/guards.py`, with
`tests/test_verification_hostile_leaves.py` pinning the closed namespace.

## D15. The claim grammar, frozen against the corpus

**Decided.** The `CLAIM_JSON` payload and the `ClaimKind` set are fixed as below.
They were chosen by measuring the corpus, not by elaborating §2.7.3's prose.

### What the measurement changed

The GAL exercise book *solves* its problems in `proof` environments --- 371 of
them, mean length **1,534 characters** (median 1,185). What they solve is the
lettered sub-questions stated **inside** the `problem` environment, not the
`exercise` environments, which are supplementary and unsolved; see the
correction in D30. The verifiable material is in the solutions, so the
distribution that matters is theirs, not the statements':

| topic | of 371 | topic | of 371 |
|---|---|---|---|
| basis / dimension | 41.0% | linear independence | 11.9% |
| linear systems, solution sets | 33.7% | determinant | 9.7% |
| analytic geometry (lines, planes) | 23.2% | eigenvalues / eigenvectors | 8.4% |
| rank | 20.5% | diagonalisability | 7.8% |
| orthogonality, inner product | 19.7% | conics | 3.5% |
| kernel / image | 16.4% | inverse | 1.1% |

<!--unreproducible: no versioned script computes this distribution. `grep -rl
"ortogonal\|diagonaliz\|autovalor\|parallel" scripts/` reaches only
`corpus_stats.py`, whose one hit is `answers_are_parallel` (UGMathBench). The
keyword list that produced the shares was never written down, and the shares do
not sum to 100 because a solution can carry several topics. Same standing as the
claim-syntax figures: it justifies a design decision and may not be cited until
a versioned script reproduces it.-->

Two findings follow, and both reshape the grammar.

**The dominant question is not "compute a number".** It is "exhibit an object"
or "decide a property", and those have **no unique answer**: any basis of `V` is
a basis of `V`, eigenvectors are fixed only up to scaling, a Gram--Schmidt
output depends on the input order, and a parametric solution set has many
equivalent presentations. Checking these against a reference would **refute
correct work**. So claims split into two families whose verification differs in
shape:

* **value claims** --- a canonical value exists; decided by simplifying a
  difference to zero;
* **property claims** --- no reference is consulted at all; the stated property
  is decided directly (independence via rank, basis via independence + spanning
  + cardinality, membership via solvability).

Consulting a reference inside a property claim is a defect, not an optimisation.

**Analytic geometry is 2 of the 5 exercise-book chapters** and was absent from
the enum entirely. Within the 93 geometric solutions: parallelism 41.9%,
intersection 37.6%, parametric form 35.5%, cartesian form 28.0%, pencils 23.7%,
perpendicularity 22.6%, point incidence 15.1%, conic classification 10.8%.
<!--unreproducible: same harness and same standing as the topic table above ---
the 93 and the shares within it come from an unrecorded keyword list. The "2 of
the 5 chapters" is separate and does reproduce: `documents.csv` gives the
exercise book 5 numbered chapters.-->


### The envelope

Every claim is a JSON object carrying `kind`, a `symbols` declaration, and
kind-specific fields. Leaves --- scalars and matrix entries --- are
`PYTHON_EXPR` strings, parsed only against the declared symbols (D14).

`symbols` is what makes the D14 guards expressible: each entry declares a name,
a type (`scalar`, `vector`, `matrix`, `point`, `line`, `plane`, `conic`) and its
shape. **The field is declared explicitly and has no default** --- `ZZ`, `QQ`,
`RR`, `CC` or `GF(p)`. Rank, invertibility and above all diagonalisability are
field-dependent, and a default would become a hidden constant inside a reported
number (compare D1's reasoning about thresholds).

### Two shared descriptors, so the kind list stays short

Most of the apparent variety is in *operands*, not in questions. Two descriptors
absorb it:

**Subspace descriptor** --- `span of vectors`, `kernel of M`, `image of M`,
`solution set of a homogeneous system`, or a `sum`/`intersection` of two
descriptors. This is why kernel and image (16.4%) need no kinds of their own:
`BASIS`, `DIMENSION`, `MEMBERSHIP` and `SUBSPACE_EQUALITY` accept a kernel or an
image wherever they accept a span.

**Geometric object descriptor** --- point, line (parametric or cartesian),
plane, conic. `RELATIVE_POSITION` and `INTERSECTION` then take any two objects
rather than needing a kind per pair.

### The kinds and what decides each

Value claims: `EQUALITY` and `MATRIX_EQUALITY` (difference simplifies to zero,
entrywise for matrices); `DETERMINANT_VALUE`, `TRACE_VALUE`, `RANK`, `NULLITY`,
`DIMENSION`; `CHARACTERISTIC_POLYNOMIAL` (difference of polynomials is zero);
`EIGENVALUES`; `MATRIX_INVERSE` (checked as `M·C = I`, never by computing an
inverse and comparing); `LINEAR_MAP_MATRIX` (column by column against the
declared bases); `INNER_PRODUCT_VALUE`, `NORM_VALUE`, `DISTANCE_VALUE`,
`ANGLE_VALUE`, each carrying the bilinear form it is taken with respect to,
since the course does not assume the standard one throughout.

Property claims: `LINEAR_INDEPENDENCE` (rank equals cardinality); `BASIS`
(independent, spans the target, cardinality equals its dimension --- all three,
since any two of them can hold while the claim is false); `SPANS`;
`SUBSPACE_EQUALITY` (mutual inclusion); `MEMBERSHIP` (solvability);
`INVERTIBILITY`; `DIAGONALISABILITY` (geometric equals algebraic multiplicity
for every eigenvalue, **over the declared field** --- a real matrix
diagonalisable over `CC` and not over `RR` is the standard trap);
`EIGENVECTORS` (`(M − λI)v = 0` with `v ≠ 0`, never compared to a reference
vector); `ORTHOGONAL_SET` (pairwise products vanish, plus unit norms when
orthonormal is claimed); `SOLUTION_SET` (the claimed particular solution
satisfies the system, the claimed homogeneous part spans the null space, and
the dimensions agree --- checked as sets, never as strings).

Geometry: `LINE_EQUATION` and `PLANE_EQUATION` (same point set as the
descriptor, so a parametric and a cartesian presentation of one object both
verify); `POINT_INCIDENCE`; `RELATIVE_POSITION` (`parallel`, `perpendicular`,
`incident`, `skew`, `coincident`, decided from direction vectors and the rank of
the combined system); `INTERSECTION`; `CONIC_CLASSIFICATION` (by invariants, and
degeneracy is one of the outcomes, not an error); `CONIC_CANONICAL_FORM`.

`EIGENVALUES` is a **multiset with algebraic multiplicities, compared ignoring
order.** Ordering is not part of the claim and requiring it would refute correct
work; dropping multiplicity would accept a wrong answer.

### Cost

The grammar is large --- 33 kinds --- and full coverage of GAL was chosen
deliberately over a smaller first tranche. That is a real cost against October
2026, and the honest mitigation is that `supported_claim_kinds` is already part
of the `VerificationTool` interface: kinds can ship in stages, and anything
unsupported abstains with `UNSUPPORTED_CLAIM_KIND` and is counted. **A staged
rollout is visible in the abstention breakdown and is not a silent gap.**
Suggested order, by corpus share: basis and subspace descriptors, then linear
systems and rank, then eigen-structure, then orthogonality, then geometry.

**Pencils need no kind of their own** --- settled from the corpus rather than
guessed. A pencil is determined by a single datum: the *proper* pencil by the
point every line passes through, the *improper* one by the shared direction
("Tutte e sole le rette parallele a una retta data"). So a claim about a pencil
reduces to a claim about that point or that direction, both of which the grammar
already expresses.

The corpus also shows why this rarely surfaces as a final answer. The pencil is
used as scaffolding: the book writes `a(x+1) + b(y-4) = 0`, imposes the
direction, and arrives at `2x - y + 6 = 0`. What the exercise asks for is the
line, and `LINE_EQUATION` decides it. An earlier reading of this file guessed
that a pencil would reduce to a line *with a free parameter*; the corpus says
otherwise, and the datum is what carries the content.

**Proofs and general arguments** stay outside: they are the NOT-verifiable
stratum by construction (D5, §2.7.3), and only 1.4% of GAL exercise statements
ask for one.

**Conic canonical form is decided by metric equivalence**, not against a form
chosen here. The book's algorithm ends with "effettuare le opportune
semplificazioni per arrivare alla forma canonica desiderata" --- an
under-determined step --- so fixing one output would refute the equally correct
answers that simplified differently, beginning with which axis is called `x`. The
check instead asks two questions: is the claimed equation *written* in one of the
four shapes the book's theorem lists, and does it denote the same conic up to a
rigid motion and a scale factor. Rigid motions preserve `det(A)` and the
eigenvalues of `A33`; scaling by `mu` multiplies the eigenvalues by `mu` and
`det(A)` by `mu^3`, so a single `mu` reconciling both is exactly the condition,
and trying both eigenvalue pairings absorbs the axis swap. Both questions are
needed: without the shape test a conic would verify as its own canonical form.

**The classification distinguishes the imaginary ellipse**, because the book's
theorem does: it lists "ellisse immaginaria canonica: x^2/a^2 + y^2/b^2 = -1"
beside the real one. Collapsing the two would have marked "imaginary ellipse"
wrong on exercises whose entire point is that the conic has no real points.

### Matrices and vectors always declare their dimensions

An operand of unstated size is refused at declaration. The reason is not tidiness:
a shapeless matrix symbol cannot be told from a scalar downstream, so the shape
guard passed it where a scalar was expected *and* rejected it where a matrix was
--- wrong in both directions at once. Declaring the shape removes the ambiguity
instead of papering over it.

The consequence is deliberate and worth stating in the text: **a claim about a
matrix of arbitrary size is not CAS material.** "For every n x n matrix A, ..."
is a statement quantified over arbitrary n, which §2.7.3 places in the
NOT-verifiable stratum (D5). The verifier declining it is the stratification
working, not a gap in coverage.

**Enforced in** `types.py` (`ClaimKind`), `verification/symbols.py`
(`SymbolDeclaration`) and, once written, in the per-kind dispatch and schema
under `verification/`.

## D16. Exactness: decimals become rationals, and rounding abstains

**Decided.** The question is what to do when the reference says `1/3` and the
solution says `0.333`. It is not a corner case: U-MATH reference answers contain
decimals such as `0.86` and `8.664`, so every RQ3 reliability number depends on
the answer.

**Decimals are converted to exact rationals on the way in, never the reverse.**
`0.333` becomes `333/1000`, which discards nothing --- that is what the text
said. Converting `1/3` to `0.333` instead would throw away information the claim
actually carried and make every later comparison approximate. Floating point is
not merely imprecise but *inconsistently* so: `0.1 * 3 == 0.3` is false in binary
floating point and true over the rationals, so a verifier built on floats would
refute correct work for reasons unconnected to linear algebra.

Comparison is then symbolic, with **three outcomes rather than two**:

| situation | outcome |
|---|---|
| the difference simplifies to zero | VERIFIED |
| proven non-zero, beyond the declared tolerance | REFUTED |
| proven non-zero, **within** the tolerance | ABSTAINED |
| neither proven nor disproven | ABSTAINED |

The third row is the substantive choice. A rounded answer is not a mathematical
error, and whether this course accepts three significant figures is a **didactic
convention, not something a CAS can decide**. Calling it VERIFIED would credit
the system for an answer nobody checked; calling it REFUTED would penalise
correct work for its presentation. It is abstained and handed to the instruments
that judge presentation --- which is the three-dimensions argument doing real
work rather than being asserted.

The fourth row matters just as much: **numerical agreement is never promoted to
a proof of equality.** `sqrt(2) + sqrt(3) - sqrt(5 + 2*sqrt(6))` evaluates to
about 1e-16 and is exactly zero; other expressions evaluate just as small and are
not. Accepting smallness as proof is precisely how a wrong answer gets waved
through, so an undecided difference abstains even when it looks like zero.

**The tolerance has no default.** It is an experimental parameter and comes from
config, on the same reasoning as `ExtractedUnit.is_confidently`, which refuses a
default threshold: a cut-off living in library code becomes a hidden constant
inside a reported number. `None` is a legitimate setting and means "exact or
nothing" --- under it, `0.333` against `1/3` is REFUTED.

**Cost.** The abstention rate rises again, on top of D3 and D14, and the rounding
band is a *reported* category rather than a hidden convenience. Whoever writes
the RQ3 chapter has to state the tolerance used and defend it; there is no
setting that avoids the question, only settings that hide it.

### When the magnitude cannot be measured

A refinement, decided after the fact and worth stating because it changes a
reported outcome. When the difference is *proven* non-zero but its magnitude
cannot be evaluated — the numeric evaluation overruns or fails — and a tolerance
**is** declared, the result is ABSTAINED, not REFUTED.

Refuting there would be sound in the narrow sense: the difference really is
non-zero. But with a tolerance declared the question is no longer "equal or
not", it is "wrong, or merely rounded", and the unmeasurable magnitude is
exactly what would have answered it. Refuting would penalise a correct but
rounded answer whenever the CAS happens not to evaluate it. With
`tolerance=None` there is no band, so REFUTED remains correct and is kept.

### What the time bound does and does not cover

`AbstentionReason.TIMEOUT` is produced by a `SIGALRM` timer. **Python delivers
signals only at bytecode boundaries**, so work inside a C extension — gmpy2 or
flint doing bignum arithmetic, or CPython's own integer power — is not
interrupted until it returns. The bound is therefore reliable for SymPy's Python
code and weaker for its native dependencies. This is a limitation of the
instrument and belongs in a threats-to-validity paragraph, not a footnote.

It is also why the leaf parser does not evaluate at all: a leaf of `9**9**9`
evaluated during parsing hung the process, and no timer would have stopped it.
Reading without computing removes the exposure rather than trying to bound it.

### Two further declared parameters

Alongside the tolerance, and for the same reason (a threshold in library code
becomes a hidden constant inside a reported number): an entrywise comparison
declares a **maximum number of entries** and a **total time budget**. A claim may
legitimately declare a 10^6 x 10^6 matrix, and enumerating 10^12 entries is
unbounded work arriving from model output. The budget covers the whole matrix
rather than each entry, so a comparison cannot spend it once per cell. Exceeding
either abstains: the *size* of the claim, not its truth, is what could not be
handled.

**Enforced in** `verification/numeric.py` (`compare_scalars`,
`compare_matrices`) and `verification/leaves.py` (the `rationalize`
transformation). Matrix entries combine under D3 via the shared
`types.worst_outcome`, so one undecided entry leaves the whole matrix undecided.

## D17. A parametric matrix abstains; it is never answered generically

**Decided.** Any check whose answer could depend on a free symbol abstains and
names the parameter, rather than reporting what SymPy returns.

**Why.** SymPy answers rank questions *generically*, assuming the parameter
avoids its degenerate values, and says nothing about having done so:

    Matrix([[k, 0], [0, 1]]).rank()        -> 2, but the rank is 1 at k = 0
    Matrix([[1, k], [k, 1]]).nullspace()   -> [], but it is 1-dimensional at k = 1
    Matrix([[k, 0], [0, 1]]).eigenvals()   -> two distinct values, but one of
                                              multiplicity 2 at k = 1

The generic answer is wrong exactly where it matters most. **4.2% of the GAL
exercise statements say "al variare di" or "discutere"** --- they exist to find
the degenerate values, and on those the generic answer is not a near-miss, it is
the opposite of what the exercise asks. <!--definition: 24 of 576 = 4.17%, where
576 is `problem_statement` + `exercise` units (12 of 100 and 12 of 476
respectively, case-insensitive "al variare|discutere|discussione"). The 576 is
the collapsed count D30 rejects for *grouping*; as a denominator for "how much of
what the book asks is parametric" it is the right one, since both roles state
questions. Recorded because the figure reproduces only once the denominator is
named.--> A verifier reporting it would mark the
correct case analysis as wrong and the parameter-blind answer as right.

Deciding these properly needs a **case split** over the parameter, which the
claim grammar does not express (D15) and which no instrument here can represent.
Abstaining is therefore the honest outcome, not a temporary gap.

**Cost.** A visible band of abstentions concentrated on the parametric
exercises. That is a reportable category rather than a hidden weakness, and the
RQ3 chapter should give its size: the abstention rate on "discuss as k varies"
items will be near total, and saying so is more informative than an accuracy
figure computed by ignoring them.

**Scope.** This is one rule, not five. It was arrived at separately while
building subspaces, linear systems, orthogonality, eigenvalues and geometry, and
came out identical each time, so it is recorded once and shared in code:
`subspaces.refuse_parametric` is called by all five, and a second copy that
drifted would let one family start answering generically again.

**Enforced in** `verification/subspaces.py` (`refuse_parametric`,
`ParametricError`), used by `systems.py`, `orthogonality.py`, `eigen.py` and
`geometry.py`.

## D18. Field-dependent questions carry their field

**Decided.** Eigenvalues, diagonalisability, and anything else whose answer
changes with the field take it as a required argument. There is no default.

**Why.** SymPy answers over the complex numbers unless told otherwise:

    Matrix([[0, -1], [1, 0]]).is_diagonalizable()  -> True

The 90-degree rotation is not diagonalisable over the reals --- it is the
standard first example of the point, and an exercise using it is *designed* to
catch a student who forgets the field. A verifier calling the default would
credit the wrong answer on precisely that exercise.

Membership is tested per eigenvalue rather than through SymPy's `reals_only`
flag, because `QQ` is genuinely narrower than `RR`: the eigenvalues of
`[[1, 1], [1, 2]]` are `(3 ± sqrt(5))/2`, real and not rational, so the matrix
diagonalises over the reals and not over the rationals. Diagonalisability is
then decided from the definition --- the eigenvalues inside the field account
for the whole dimension, each with geometric multiplicity equal to its algebraic
one --- which works for any field membership can be tested in.

`ZZ` is refused with a message rather than quietly treated as `QQ`:
diagonalisability needs a field, and substituting one is the kind of silent
assumption this entry exists to prevent.

The same reasoning governs the **bilinear form** in `orthogonality.py`. The
course does not use the standard dot product throughout, so "are these vectors
orthogonal?" has no answer until the form is stated; the same pair is orthogonal
under one form and not under another. Positive-definiteness is required only
where a norm is involved, since the course studies indefinite forms too --- that
is the conics chapter --- and orthogonality stays meaningful there while a length
does not.

**An over-abstention worth recording, because it ran the other way.** The first
implementation read eigenvalues from SymPy's `eigenvects()`, which above 4x4
returns them as nested radicals whose reality SymPy reports as *unknown* --- the
classical *casus irreducibilis*, where a real root is written as a sum of complex
radicals. Every such matrix abstained, though the question is perfectly
decidable. Roots now come from the characteristic polynomial, where root
isolation settles reality exactly; that is a proof, not the numerical evidence
D16 refuses. Two consequences: the abstention disappears, and the check got
faster (measured: a 5x5 diagonalisability went from ~120 ms abstaining to ~1 ms
deciding, because a simple root needs no null space).

The direction of that bug is the reason to record it. An over-abstention is safe
in the sense that it never asserts anything false, but it **understates what the
instrument can decide**, and RQ3 reports abstention rates as a finding. A rate
inflated by a fixable limitation of the implementation would be read as a fact
about symbolic verification.

**Cost.** Every claim of these kinds must carry a field or a form. A claim that
omits it cannot be checked, which is correct: without it, there is no question.

**Enforced in** `verification/eigen.py` (`lies_in_field`,
`check_diagonalisability`) and `verification/orthogonality.py`
(`BilinearForm`).

## D19. A worked solution is a distinct structural role (was P7)

**Decided.** `StructuralRole` gains `WORKED_SOLUTION`, and the GAL exercise book
is extracted with a role map that sends `proof` to it. The textbook keeps the
default map, where `proof` means what it says.

**Why.** The exercise book **solves** its problems in `proof` environments: 371
of them, mean length 1,534 characters (median 1,185), holding
essentially all the determinant, eigenvalue and
associated-matrix content --- `\det` occurs 68 times in the file and **none**
inside an `exercise`. Labelling those PROOF is correct about the markup and wrong
about the didactic role, and the two sit at opposite ends of §2.7.3: a general
proof is the NOT-verifiable stratum, while a worked numerical solution is the
most verifiable material in the corpus. One label for both would put the corpus's
best material behind a name that reads as "outside symbolic reach".

The cheaper alternative --- keep the role and forbid downstream code from
inferring verifiability from it --- was rejected. It leaves the wrong label in
place and relies on every future component remembering not to trust it, and a
name that has to be worked around is a name that will eventually be believed.

Two maps rather than one changed default, because which document is being read
decides which applies, and that is a fact about the source rather than a
heuristic. `role_confidence` stays 1.0 in both: the environment really is what
the markup says, and the map records what that environment *means* in that
document.

**The constraint that holds regardless**, and is not weakened here: **no
component may infer a verifiability stratum from a structural role.**
`EvaluationItem.stratum` is fixed at curation time and stays the only source.
This decision makes the role honest; it does not make it authoritative.

**Cost.** Extracting the two GAL sources is no longer one call with one
configuration: whoever runs it has to pass the right map, and passing the wrong
one is silent. Mitigated by naming the map after the document it belongs to, and
by a test asserting the two maps differ in exactly one entry.

**Enforced in** `types.py` (`StructuralRole.WORKED_SOLUTION`) and
`ingestion/latex.py` (`EXERCISE_BOOK_ROLE_MAP`).

## D20. `FormalClaim.assumptions` stays, as prose the CAS never reads (was P8)

**Decided.** The field is kept, with the narrowed meaning it already carries:
assumptions from the problem statement that are **not** formalised --- "the
matrix is real", "n > 2", context a reader needs.

**Why.** When D14 settled the IR, the machine-facing assumptions --- the field
and the symbol declarations --- moved into the `CLAIM_JSON` payload, where they
are typed and where the guards can act on them. That left this field looking
redundant. It is not: the NOT-verifiable stratum is judged by an LLM and coded by
humans, and both need context that never became a formal operand. Removing it
would lose that to save a field.

**The hazard it carries**, and why the field's comment is explicit: an unused
string field beside a typed payload is an invitation to pass the prose to the
verifier, which is exactly the problem the IR exists to remove. So the rule is
stated where the field is defined --- **the CAS never reads this** --- rather
than left to be inferred.

**Enforced in** `types.py`, in the field's own comment.

## D21. The final answer decides correctness; the derivation is reported beside it (was P2)

**Decided.** An item is correct when the claims of its **final step** verify,
whatever happened earlier in the derivation. The derivation's own outcome --- the
worst outcome over *all* claims (D3) --- is recorded in the same record and never
folded into `correct`.

**Why not one or the other.** Letting the derivation decide would make the
headline number incomparable with every published benchmark figure, since no
benchmark scores derivations. Recording only the answer would discard exactly
the observation RQ3 exists to make. Reporting both leaves **the gap between them
as the finding**, which is the reasoning D4 already applies to the judge and the
CAS: the disagreement is the measurement.

The cell that matters is *correct answer, refuted derivation*. Its size is the
quantitative form of the two-thresholds argument (§2.2.2): verified sub-results
do not entail a verified composition, and a student reading a corrupted
intermediate step learns from it regardless of whether the final line is right.
A record in that cell carries an explicit note, so it cannot be lost by someone
reading only the `correct` column.

`correct` is `None` when the final answer abstained or errored. Forcing it to
`False` would report the verifier's blind spot as the generator's mistake (D2,
D7).

**Cost.** Every correctness table carries a second column, and the chapter has to
explain why the two can disagree. A reader who takes `correct` alone will
overstate derivation quality --- which is the same hazard D2 accepts for the
abstention count, and is handled the same way: report both, always adjacent.

**Enforced in** `evaluation/aggregation.py` (`solution_correctness`,
`CorrectnessRecord.derivation`). `final_claim_ids` is a required argument rather
than inferred, because which step is final is a property of the `Solution` and
guessing it here would put a reporting rule where nobody would look for one.

## D22. Variant consistency is evidence, not a sixth research question (was P3)

**Decided.** `run_ugmath_experiment` reports UGMathBench's Effective Accuracy and
reasoning gap as **generalisation evidence beyond the course corpus**, alongside
U-MATH. It does not become RQ6.

**Why.** The five questions are fixed and each maps to one experiment; adding a
sixth against an October 2026 deadline that already carries unscheduled human
annotation would expand scope for a result the thesis can state without it.
Robustness to rephrasing corroborates the pattern-matching fragility that §2.2.2
already argues from two independent sources, so it strengthens an existing
argument rather than opening a new one.

**Cost.** The variant machinery runs and is reported without a question of its
own to anchor it, so the text has to place it explicitly --- as corroboration in
the correctness evaluation --- or a reader will ask what it is doing there.

**Enforced in** `evaluation/benchmarks.py`. `run_rq3` is the single procedure
registered for RQ3; it calls `run_umath_experiment` and then, only when the
config supplies `extras.ugmath_csv`, `run_ugmath_experiment`. The two write
**separate summaries** (`summary_umath.json`, `summary_ugmath.json`) and no code
path produces a figure spanning both, because D1 forbids one. UGMathBench being
optional is the operational form of "evidence, not the question": a run without
it still answers RQ3. A path that is named and missing still raises --- optional
means it may be omitted, not that it may be wrong.

## D23. Multimodal support is out of scope for this thesis (was P4)

**Decided.** Out of scope, and delegated: a colleague will address it separately.
The 30 U-MATH items carrying a figure stay excluded and counted (D8), and the
exclusion is stated as a limitation rather than left implicit.

**Why.** None of RQ1--RQ5 mentions images, the corpus is ingested as text, and
adding it would expand scope against a deadline that already carries unscheduled
human annotation. The entry is kept as a **guard**: if it is ever proposed, it
must come with a stated reason --- a new question, or a threat-to-validity
argument about the excluded items --- rather than arriving implicitly.

**Enforced in** `evaluation/benchmarks.py` by way of D8: the image items are
dropped and counted there, which is the only place this scope decision has a
mechanical consequence. The rest of it is a guard on proposals, and no code can
enforce that.

## D24. Alignment and error ground truth are annotated by the instructor or by students (was P5)

**Decided.** The human coding required by the alignment metrics and by the RQ3
error ground truth is performed by the course instructor or by students, working
from a written protocol, with a subset double-coded so that inter-rater agreement
can be reported (§2.9.2).

**Why it had to be settled before any judging result.** An LLM judge is never
sole ground truth (D4), and its audit is only meaningful if the human sample is
independent of the system. Neither annotator is the system's author, which is the
independence that matters here.

**The residual risks, stated rather than assumed away.** Students are also the
system's users, so a student who has used it is not a neutral coder of its
output; the protocol should record whether a coder had prior exposure. And a
single annotator produces no agreement statistic at all, so the double-coded
subset is not optional --- without it the audit reports one person's opinion.

**Still to build, and not a decision:** the written protocol itself, the sampling
plan for the stratified subset, and the size of the double-coded portion.

**Enforced in** nothing, and nothing could: who codes an annotation, and whether
they had prior exposure to the system, is a fact about people. The three
artefacts above are what a check could one day bind to; until they exist there is
nothing for code to hold.

## D25. The alignment metrics follow the definitions in Chapter 2 (was P6)

**Decided.** The four metrics of §2.9.2 are adopted as written, which settles
three of the four open questions:

- **groundedness** --- the unit is the **claim**: each solution is decomposed
  into atomic claims and each is labelled supported, contradicted or unsupported
  against the chunks the generator conditioned on;
- **notational conformity** --- the reference inventory is a **small rubric
  derived from the course notes**, restricted to the conventions on which the
  material is internally consistent (symbols for the objects in play, vector
  orientation, names of standard matrices). Restricting it to what is internally
  consistent is what makes it codable: a convention the notes themselves apply
  inconsistently cannot be a criterion;
- **retrieval attribution** --- redefined as an observable surface property,
  namely whether the solution refers explicitly to the course material, detected
  automatically. This sidesteps the causal question of whether the retrieved
  chunk was actually used, which lexical overlap answers unreliably on
  notation-dense text and which entailment would need a judge for. The gain is
  that it is directly comparable with the \citet{schorcht2026onesize} baseline.

**One sub-question the chapter does not settle.** Syllabus conformity is defined
against a checklist as *scope* conformity --- was the result invoked part of the
course at all. It says nothing about **ordering**: a theorem that is in the
syllabus but had not yet been taught at the point the student is at. That is a
different failure of alignment, and whether it is scored, scored separately, or
ignored is still open. Ignoring it is defensible for a system evaluated outside a
live course timeline; scoring it requires a syllabus with dates, which
`eval_sets/syllabus/checklist.yaml` does not yet have.

**Enforced in** `evaluation/alignment.py`. Each stub now states the adopted
definition and names the **artefact or component it waits on**, never an open
decision --- the distinction matters, because a stub saying "PENDING DECISION"
next to a decision that was taken is the kind of discrepancy a committee reads as
uncertainty about what was measured. What is actually outstanding, per metric:
groundedness needs the written protocol and sampling plan (D24); syllabus
conformity needs an **invocation extractor**, since `SyllabusChecklist.find`
compares a name and not prose; notational conformity needs the rubric, which is
the instructor's for the same reason the checklist is; retrieval attribution
needs a detection rule for what counts as an explicit reference, declared and
versioned rather than hard-coded, so the figure stays comparable with the
baseline it mirrors.

## D26. A corpus-derived syllabus checklist is allowed, but only as a declared provisional

**Decided.** Syllabus conformity is defined against what the course teaches, and
that list does not exist: compiling it is the instructor's, and the project rule
(§ *Corpus facts*) is that it is never harvested from the textbooks, because a
textbook covers more than any single delivery of a course. Scored against the
corpus, the metric answers "is this result in the book" --- a question the system
can satisfy trivially, since the book is what it retrieves from --- while being
reported as an answer to "is this result in the course".

Waiting, however, blocks the metric outright. So the checklist may be
**harvested, provided it declares that it was**. Three things follow, and
together they are the decision:

- the file carries `provenance: corpus_derived` and leaves `validated_by` and
  `validated_on` unset. A harvested list carrying a validator's name is refused
  in *both* directions --- it is the state in which the caveat would be dropped
  on the strength of somebody who never read the list;
- `load_checklist` refuses such a file **unless the caller passes
  `allow_provisional=True`**. What is prevented is not use but *undeclared* use;
- the loaded checklist keeps saying what it is (`is_provisional`), so a run that
  used one can be reported as provisional rather than remembered as such.

**Why the exercise book's index and not the chapter headings.** The GAL exercise
book carries an authored `\index` whose 261<!--verify:checklist_entries--> usable entries are already classified
by the author into `Teorema` / `Proposizione` / `Definizione` / `Algoritmo` /
`Corollario` / `Lemma`. That classification is a *fact about the source*, in the
same sense that `LatexExtractor` reads a structural role from an environment name
instead of inferring it from layout (§ *Corpus facts*); chapter headings would
have given topics only, and the kind of each result --- which is what an
out-of-syllabus *invocation* is detected against --- would have been inferred.
`Proposizione`, `Corollario` and `Lemma` all map to `theorem`, because what
matters downstream is whether a solution may invoke the result, not its rank in
the exposition.

**The theory book is not harvested, and the check on it reaches only part of
it.** It carries no `\index` at all, and its `definition` and `proposition`
environments are *anonymous* --- the name of the result sits inside the prose
stating it, so taking a name from them would mean inferring one. Only `theorem`
blocks carry a parenthesised name, and two of the fourteen carry none. So of
the **110 results the theory book states, 12 are named**<!--unreproducible: a
direct count over the raw source gives 14 `theorem` environments, of which 12
open with a parenthesised name. An earlier version of this sentence said "14
are named": 14 is the environment count, not the named count. The 110 matches
definition + theorem-role units (59 + 51) in the `documents.csv` that
`scripts/corpus_stats.py` emits.-->, and the cross-check compares names: it reached those 12,
found them already covered, and says nothing whatever about the other 98.
`--report-coverage` prints both numbers together for exactly that reason ---
reporting only the first would read as though the book had been covered.

An earlier version of this entry said the theory book "adds nothing it does not
already carry". That was an overclaim from the same check, and it is corrected
here rather than quietly: the visible consequence is that whole topics the
exercise book does not index are missing from the draft, its opening chapter on
algebraic structures (operation, group, ring, field, cancellation law) above all.

**Aliases, and the asymmetry that decides how they are handled.** A solution
writes "Rouché-Capelli", "Rouche-Capelli", "teorema di compatibilità" or "regola
di Cramer", and a matcher that knows one spelling reports the others as
out-of-syllabus --- a gap in the list, read as a finding about the system. So
aliases are supplied, in **four tiers of decreasing certainty**:

1. *typographic* --- dashes, accents, apostrophes. Keyboard facts, computed;
2. *structural* --- "Teorema di X" for single-word eponyms, and the author's
   trailing `- Metodo n` / `- parte n` stripped off. Two stated rules applied to
   the name itself; the one-word restriction is what stops the first from
   producing "Teorema di Somma diretta";
3. *cross-book* --- the name the **theory** book gives the same theorem, matched
   on equal or whole-word-suffix slugs. Read from the corpus, not invented; the
   loose containment used for the coverage report is deliberately not reused
   here, because a false match would attach one theorem's name to another;
4. *hand-written* --- `eval_sets/syllabus/aliases_manual.yaml`, ordinary Italian
   linear-algebra usage supplied from outside the corpus. The only tier nobody
   read off a source, kept in a **separate file** so it can be reviewed as one
   short list rather than hunted through 261<!--verify:checklist_entries--> entries, and so a re-run of the
   harvest does not lose it.

**The two ways an alias can be wrong are not symmetric, and this is what makes
tier 4 the one to audit.** A *missing* alias makes a legitimate invocation look
out-of-syllabus: it inflates the violation count, the system looks worse than it
is, and the error shows up as an implausible number. A *wrong* alias makes
something the course does not teach look in-syllabus: it hides a real violation,
the system looks better than it is, and nothing in the results reveals it. Tiers
1--3 can only under-match; tier 4 is where the second risk lives, which is why it
is written conservatively and isolated for review.

**What still has to be said wherever a provisional number appears.** The list
over-covers the curriculum (a textbook exceeds one delivery), under-matches the
wording (no paraphrase is generated beyond tier 4), *and* under-covers the
material outright, because only one of the two books could be harvested. The
three biases push the violation count in opposite directions and do not cancel
predictably. The third is the one most likely to be misread: a solution invoking
a result from the algebraic-structures chapter is reported as out-of-syllabus,
which is a hole in the list and looks exactly like a finding about the system.
None of the three is a defect more code fixes.

**Two consequences of the alias machinery, both intended.** Aliases are
deduplicated the way `SyllabusEntry.matches` compares them, so a spelling that
could never fire separately is not emitted --- padding the file makes the
instructor's read harder for no gain. And the harvest **reports** every alias
answered to by more than one entry: for `- Metodo n` siblings that is harmless,
since the metric asks only whether the result is in the course, but an alias
shared by two *unrelated* entries would be a mis-merge and would otherwise be
invisible.

**Cost.** A number that cannot be reported without a caveat, and a file that will
be overwritten if the script is re-run --- which is why re-running it after the
instructor has edited it is guarded by nothing but `provenance`, and why changing
that field to `instructor` is the step that makes the file a person's work.

**A name that did not match inflated the violation count, and no alias was
involved.** `SyllabusEntry.matches` folds case and whitespace, on the argument
that the difference between "Rouche-Capelli" and "rouche  capelli" is a fact
about typing rather than about the curriculum. It did not fold the **Unicode
normalisation form**, which is the same kind of fact and the one that bites in
Italian: 20 of the 259 entries carry an accented character, the sources decode
from ISO-8859-1 to precomposed forms, and a decomposed spelling of the same word
compared unequal. A name that fails to match is counted as an out-of-syllabus
invocation, so the metric would have over-reported violations --- this entry's
own failure mode for a *missing alias*, arriving without one.

NFC and not NFKC: the compatibility folding would also merge superscripts and
ligatures, which in a mathematical name are distinctions.
`verification/symbols.py` makes the opposite choice deliberately, for symbol
names, where a homoglyph is an attack rather than a typing habit.

**A free-string provenance let a capital letter switch the gate off.** The same
gate protects four artefacts --- the notational rubric (D50), the attribution
cues (D37), the judge's rubric and the generator's prompts (D48) --- and two of
them declared `provenance` as a plain string compared against the literal
`"draft"`. So `provenance: DRAFT` and `provenance: draftt` both read as *not a
draft* and loaded **without the opt-in**: a draft artefact producing scores that
look validated, which is exactly what the gate exists to prevent, reachable by a
typo. The vocabulary is closed now, with one member, because a second is a
decision to record when somebody validates one of these and not a placeholder to
add in advance. `tests/test_provenance_gates.py` pins all four together.

**Enforced in** `evaluation/syllabus.py` (`SyllabusProvenance`,
`ProvisionalChecklistError`, `_normalise`, and the validator that keeps
provenance and validation from drifting apart) and `scripts/harvest_syllabus_draft.py`, which
also refuses to write any index label carrying mathematics or longer than a name
needs --- the checklist is a versioned file, and a statement is corpus material
where a name is not. `load_manual_aliases` refuses a tier-4 id that names no
entry, because the silent behaviour --- dropping the aliases --- degrades
matching and moves the violation count with nothing to show for it.

## D27. Benchmark reference answers are routed by kind, and most of them never reach the CAS

**Decided.** A reference answer is adapted before it is compared, and the
adapter decides *which instrument may see it*. Six kinds: `SCALAR`, `RELATION`
and `TUPLE` are symbolic questions and are answered symbolically; `CHOICE` and
`TRUTH` are decidable but **not symbolically**; `OPAQUE` is not reducible here at
all.

**What made this necessary.** Both harnesses loaded their reference answers and
passed them to nothing. `evaluate_umath` read `golden_answer`, `evaluate_ugmath`
read `answers`, and the verifier only ever saw the claims the generator wrote
about itself --- so a model emitting `1 = 1` as its final claim scored VERIFIED.
This was the third step of the verifier's own build order ("grammar; leaf parser
and guards; **adapters for the two benchmarks**; only then the per-kind
dispatch") and it was skipped, so the dispatch was built over a missing stair.

**Why the routing is by declared type and never by inspection.** UGMathBench
ships an `answer_type` per sub-answer, and `'='` and `'0'` occur as the *values*
of multiple-choice answers. Those are precisely the inputs D14 measured a parser
mis-reading rather than refusing, and a mis-read there does not raise --- it
manufactures a verdict. An `answer_type` the routing table does not know falls to
`OPAQUE`; defaulting it to `SCALAR` is how a choice would reach the CAS.

**Why a string match is not reported as a verification.** `'A'` against `'A'` is
decidable, and this module still abstains on it. Counting a string comparison
inside a CAS-certified figure would inflate the fully-verifiable stratum with
items the CAS never touched --- the one thing §2.7.3 exists to prevent.
`same_choice` and `normalise_truth` are exported so a harness can decide them
under a *different* instrument and report them in their own row (D1). The
consequence is intended: roughly one UGMathBench sub-answer in fourteen abstains
here by construction, and that is a fact about the instrument's reach, not a
failure.

**Why truth values need a written table.** The export spells true and false
seventeen ways (`T`, `no`, `NO`, `TRUE`, `False`, `Yes`, ...), and also stores
*numbers* under `TF`. `bool(value)` would read `'F'` and `'no'` as true; a
case-folding rule alone would not relate `'T'` to `'TRUE'`. A value absent from
the table returns `None` rather than a guess.

**Why a mismatch raises instead of zipping.** One export item carries five
answers and four types, in all three of its variants, while the loader documents
them as parallel. Zipping --- the obvious implementation --- routes every value
after the divergence by another value's type. `adapt_ugmath` refuses;
`UGMathVariant.answers_are_parallel` lets the harness record that item as
undecided *with its reason* instead of ending a run over several hundred items,
which is the treatment the image-carrying U-MATH items already get (D8).

**Why U-MATH takes the last math span.** Its recurring shape is `$problem$ =
$answer$`, where the left span restates the question; taking "the math in the
field" would compare the problem text. Numbered sub-answers are split first,
because collecting every span instead would flatten a five-part answer into five
unrelated values with nothing saying which answered what. A span that is not
already ASCII-infix is `OPAQUE`: reducing `\frac{3}{2}` to a claim is extraction
work that needs a model, and handing it to a LaTeX parser is the failure D14
measured.

**A limit left open.** An equation is compared as the difference of its sides,
exactly, so `2*x1+2*x2+6*x3 = 0` against `x1+x2+3*x3 = 0` --- same solution set,
different expression --- **abstains**. Whether a rescaled equation is the same
answer is a didactic convention of the kind D16 refuses to settle in library
code: refuting punishes correct work for the constant it happened to pick, and
normalising to verify fixes the convention where nobody would look for it. If a
run wants those decided, the normalisation is a declared and reported parameter.

**Unordered lists are matched, not compared in place.** `UOL` says the order
does not matter, and §2.7.3 requires the same freedom for eigenvalues. The
matching is greedy, which is sound **only while every pairwise question is
decided**: as soon as one comparison abstains, more than one matching fits what
is known, so a leftover element abstains rather than refuting. Only when every
comparison was decided is a leftover evidence of disagreement. (An earlier draft
of this entry compared `UOL` in place and said an answer in another order would
abstain; that was weaker than necessary and is superseded.)

**Cost.** A visibly higher abstention rate on both benchmarks, and a reader who
takes the CAS row alone will understate what the system got right. Handled the
way D2 handles the same hazard: report the rows adjacent, never merged.

**Enforced in** `verification/reference.py`, with the loaders exposing
`UMathItem.references` and `UGMathVariant.references`.

## D28. The answer a claim asserts is a declared operand (was P11)

**Decided.** Every value claim already carries the value it asserts as a typed
operand --- `DETERMINANT_VALUE` a `scalar`, `RANK` an `integer`, `EQUALITY` a
`second_scalar`. What was missing was not the answer but the statement of *which
operand is it*. `ANSWER_OPERAND` in `verification/schema.py` is that statement.

**Why it had to exist at all.** §2.7.3 says CAS checking presupposes an object
"expressible as a formal mathematical entity **with a reference counterpart**".
The counterpart comes from the benchmark, and nothing joined the two: both
harnesses verified a solution's claims against themselves, so a model emitting
`1 = 1` as its final claim scored VERIFIED. Whatever those runs measured, it was
not correctness.

**Why a table rather than a rule.** Declared once, not worked out per claim at
run time --- the same reason D14 gives for declaring the operator. Every
plausible rule is wrong somewhere: "the last operand" fails on `EQUALITY`, which
takes two scalars and nothing about their shape distinguishes them; "the scalar,
if there is one" fails on `EIGENVECTORS`, whose scalar is the eigenvalue the item
*gave*. The table is **total over `ClaimKind`**, with `None` written out for the
kinds that assert a property of things they were given (`MEMBERSHIP`,
`SUBSPACE_EQUALITY`) --- those have no value an item could have asked for, and
they abstain saying so. A missing row would abstain too, which is why a test
asserts completeness: the abstention rate is a number this thesis reports, and it
must not grow because somebody forgot a line.

**Incompatible pairings abstain, they do not refute.** If the reference is a
scalar and the claim's answer is a subspace, the model may have answered a
different question or may have decomposed the solution differently. Those are not
distinguishable from here, and refuting would punish the second.

**Sub-answers pair by position, and a different count is REFUTED.** An item with
three sub-answers expects three claims in the benchmark's order, and counts as
solved only when every one is --- UGMathBench's own Effective Accuracy rule. A
solution that produced two answers where three were asked has not answered the
item; filing that under the instrument's reach would be wrong.

**The one subtlety, and it is a real one.** "Order" means different things at two
levels and the rules are opposite:

- **between** distinct sub-answers, order is significant (positional pairing);
- **within** one multi-valued answer, it is not --- §2.7.3 requires eigenvalues
  "up to normalization and ordering", and the eigenvalue comparison ignores the
  reference's own ordering flag to guarantee it.

Applying either rule at both levels would be wrong at one of them, so the tests
pin the pair: eigenvalues in another order must verify, two distinct sub-answers
swapped must be refuted. Passing both under one rule would mean the levels had
been collapsed.

**Cost.** A solution that lists the same sub-answers in a different order is
refuted, not abstained, and that inflates the refuted count for a reason that has
nothing to do with mathematics. The alternative is a matching *across*
sub-answers, and where a pair cannot be decided several matchings fit, so
reporting one would be an arbitrary choice presented as a result. The rule chosen
errs where the error is visible.

**`FormalClaim.reference` is deleted.** It was a `str | None` documented as "the
expected value, when the item supplies one", never populated and never read. It
looks like the slot for exactly this and is not: a bare string with no declared
type and no symbol table is what D14 removed from the IR, and filling it would
have reopened D14 while appearing to close P11. The reference now lives where it
has a type, as a `ReferenceAnswer` (D27).

**Reported separately in the two harnesses, checked identically.**
`_answer_outcome` is shared, because *how* the answer is checked must not differ
between benchmarks or the two would measure subtly different things under one
name. UGMathBench folds it into the variant outcome under D3, since an item is
solved only when every variant is. U-MATH keeps it in its own `answer_outcome`
column and folds it into nothing: the counts beside it measure judge-versus-CAS
disagreement on the *derivation*, and D1 forbids a figure spanning the two
questions. Expect many abstentions there --- U-MATH's answers are LaTeX prose,
which D27 routes to `OPAQUE` rather than parsing.

`None` in that column is not ABSTAINED: it means the item supplied no reference,
so the CAS was never asked. Collapsing them would inflate the abstention rate
with items that had nothing to check.

**Enforced in** `verification/schema.py` (`ANSWER_OPERAND`),
`verification/reference.py` (`check_claim_against_reference`), and
`SympyVerifier.verify_answer`, which `protocols.VerificationTool` now declares.
`verify_answer` checks whether any reference is *readable* before it checks the
count: U-MATH's answers are LaTeX prose routed to `OPAQUE` by D27, and refuting
there reported the reference side's unreadability as the generator's error.

## D29. A PDF backend is kept as a capability, never as an experimental arm (was P10)

**Decided.** `PdfExtractor` reads a source that only exists as a rendered PDF.
It is **not** a comparison arm, and that distinction is the whole decision.

**Why the distinction carries everything.** An extractor *arm* would put
extraction fidelity back among the experimental variables, where it confounds
everything downstream of it. A *capability* measures nothing and
confounds nothing: the two GAL textbooks are authored LaTeX, no research question
compares extractors, and this exists so that lecture slides or a past exam are
not a dead end. **If a PDF arm is ever introduced the confound returns with it
and this decision has to be reopened** --- stated here because otherwise a
capability slides into an arm without anyone deciding.

**Consequence for the text.** Extraction fidelity is not an experimental variable
of this thesis. Claims about it hold for sources that arrive only as rendered
PDF, and not for the GAL corpus.

**It recovers no structure, deliberately.** One unit per page, `UNKNOWN` at
confidence 0.0. Guessing that a line beginning "Teorema" starts a theorem is a
structure-inference heuristic whose accuracy would silently join every
measurement taken through it --- and comparing such heuristics is precisely the
§3.3 study that is not being run. Page numbers *are* recorded, because a PDF is
already paginated: that is read, not inferred, which is the same standard
`LatexExtractor` applies to roles.

**Backend: pdfplumber, chosen on licence rather than quality.** PyMuPDF extracts
better and is faster. It is AGPL-3.0; this repository is MIT and public, so
importing it would place the combined work under obligations nobody chose.
pdfplumber is MIT and pulls only pdfminer.six.

**Cost.** A dependency and a code path that the thesis does not exercise. Kept
because the alternative --- discovering at the wrong moment that a source cannot
be read at all --- is worse, and because the code is tested against a PDF built
byte by byte rather than shipped unrun.

**Enforced in** `ingestion/pdf.py`, the `pdf` extra, and the refusals in
`passthrough.py` and `latex.py`, which now name it.

## D30. The GAL evaluation set is derived from markup; its strata are not

**Decided.** `scripts/build_gal_evalset.py` builds the set from what the exercise
book's markup states, and stops exactly where curation begins.

**What the book turned out to be.** Not exercises with solutions after them.
`problem` (100) is a shared setup --- "Data la matrice A = ..." --- **and it
states its own sub-questions a) b) c), as an `\item[a)]` list inside the same
environment**; a block of recalled theory follows; `proof` (371) are the
answers, each opening with the letter it answers; and `exercise` (476) close the
group. A locality rule finds nothing there, which is why an earlier measurement
reported 12% of exercises followed by their solution and was measuring the wrong
thing.

**Corrected, because the first reading of this had `exercise` in the wrong
role.** This entry used to say the `exercise` environments *were* the
sub-questions. They are not: they are supplementary exercises the book leaves to
the reader, and it does not solve them. Four measurements, none of which needs a
judgement call:

- 98 of the 100 `problem` environments carry their own lettered list, **307**
  sub-questions in all --- exactly the number of items that end up with a
  solution;
- the letters opening the solutions are that list, in order, in **97 of 100**
  groups;
- in **100 of 100** groups every `exercise` sits after every solution;
- **0 of 476** `exercise` environments is followed by a worked solution
  (`didactic_pairs.csv`, `exercise,worked_solution`).

**This invalidated the pairing the builder performed, and the set on disk.**
`scripts/build_gal_evalset.py` lettered the `exercise` environments of a group
by position (`chr(ord("a") + offset)`) and handed each the solution carrying
that letter. So `gal-p001-a` paired the solution of sub-question a) --- "dire
quali valori di k rendono invertibile A" --- with a supplementary exercise about
computing the inverse by an algorithm. The letters, the `invoked_labels` and the
`syllabus_refs` are read off the solutions and survived; the **question** each
item stated did not.

**Fixed, and the set rebuilt** (2026-08-17). `sub_questions` splits a `problem`
into the setup and its `\item[x)]` list, and a solution is keyed to the letter
the author wrote on *both* sides. The `exercise` environments take no part and
the run prints how many were excluded (476), so leaving them out is a number
rather than a silence.

The rebuild is itself the evidence that the diagnosis was right, because of
what did **not** move. Items with a worked solution: 307 before and after.
Items carrying `syllabus_refs`: 287 before and after. Distinct references: 229
before and after. Every figure derived from the *solutions* is unchanged to the
unit, and the item count falls from 493 to 312<!--verify:gal_items--> --- 307
stated sub-questions plus 5 letters no problem states. That is exactly the
shape a wrong question side and a right solution side predict.

That split has moved twice since, and the total has not: 307+5, then 310+2
(2026-08-24), then 312+0 (2026-09-03). Both moves were spellings of the
author's letter the builder did not yet read --- a list written after
`\end{problem}`, then `\text{a) }` markers inside a display --- so an item
counted as "no problem states it" was an item about the reader, not about the
book. The figures above are the record of the first rebuild and are left as
they were; today's are in the paragraph on what the set contains.

What pairs them is the **letter marker the author wrote**. It is read, not
inferred --- the same standard `LatexExtractor` applies to roles. Two spellings
occur (`{\Large b)}` and, once, `\textbf{a)}`); reading only the common one
would have dropped an item invisibly.

**`problem` and `exercise` are separated in the role map** (`PROBLEM_STATEMENT`),
document-specific like `proof` before it (D19). Collapsed onto `EXERCISE` they
reported 576 exercises while destroying the grouping that says which solution
answers which question --- and an evaluation item *is* a sub-question plus its
context.

**The stratum is not derived, and the gate is in two parts.** §2.7.3 makes it a
property of the item fixed at curation, and D1 rests on that partition not
shifting between runs. A stratum guessed from surface cues would sit inside the
thing that decides how a number is reported, and would not look wrong. So every
item ships with `stratum: null`, and `evaluation/gal_evalset.py` refuses both an
unsigned file *and* an individual item without a stratum --- the second because a
curator signing a header over a half-stratified set is the likelier failure with
312<!--verify:gal_items--> items in front of them.

**Invoked labels are recorded, and deliberately not called `syllabus_refs`.** 296
items carry the labels their solutions cite (`teor 6`, `algo 9`): the author's own
statement of which result is being used, and therefore ground truth for the
invocation extraction D25 named as syllabus conformity's blocker. But they are the
*book's* label names, not checklist ids, and mapping one to the other is unbuilt
work --- a proximity match was tried and fails, putting `teor 6` next to a
`Definizione` index entry. Naming them `syllabus_refs` would claim a link that
does not exist yet.

**What the set contains.** 312 items over 5 topics; 307<!--verify:gal_with_solution--> carry at least one worked
solution. Every one of them states its own question
(`has_stated_question: true`, 312<!--verify:gal_stated_questions--> of 312), and an item whose letter no problem
states would be kept and reported rather than dropped, because a builder that
discarded one would shrink the set for a reason nobody could see. That count
was 5 when this entry was written, then 2, then 0: each fall was a spelling of
the author's letter the builder learned to read --- a list after
`\end{problem}`, then `\text{a) }` inside a display --- and none of them was a
change to the book. The mechanism stays because the next unread spelling would
be found the same way.

The 186 items that used to carry no solution were the supplementary `exercise`
environments. They are no longer items: the book does not undertake to solve
them, so an item built from one has no reference answer, and the count of what
was excluded is printed by every run.

**Cost.** Nothing is scoreable until someone stratifies 312 items. That is the
work D1 requires, not an obstacle to it --- and it is 181 items less than the
set the earlier reading produced, none of which stated the right question.

**Enforced in** `scripts/build_gal_evalset.py`, `evaluation/gal_evalset.py`, and
the `.gitignore` split: `items.yaml` is metadata and versioned, problem and
solution text go to `eval_sets/gal/problems/` and `eval_sets/gal/solutions/`
through `write_text_guarded(corpus_derived=True)`. Named in full rather than by
directory name alone: a bare name is not a path anyone can check, and the check
is what tells a deleted directory from one git is told to ignore. Both are
gitignored, so they are absent from every clone --- which is why the test asks
`git check-ignore` rather than the filesystem.

## D31. A citation in the book becomes a syllabus reference, by containment

**Decided.** The GAL exercise book's worked solutions cite the results they use
--- `(Teor. \ref{teor 6})`, `l'Algoritmo \ref{algo 9}` --- and those handles are
resolved into checklist ids. 287<!--verify:gal_with_syllabus_refs--> evaluation items carry `syllabus_refs`, and all
229<!--verify:gal_distinct_syllabus_refs--> distinct references resolve to a checklist entry.

**Nothing is inferred, and that is the whole reason this is usable.** Both halves
are the author's: the `\label` is the handle she attached to a result, the
`\index` entry inside the *same* environment is the name she gave it. 261 of the
264 result environments carry both. So a citation resolves through two facts
about the source rather than through a similarity judgement.

**Matched by containment, never by proximity.** A window-based match was tried
first and is wrong in the way that matters: it pairs `teor 6` with a
`Definizione` entry from the neighbouring block, and the resulting mapping looks
entirely plausible. Containment in one environment is what the markup states.

**What it unblocks, and what it does not.** D25 recorded syllabus conformity as
blocked on invocation extraction. That was true of both sides; it is now true of
one. On the **reference** side there is nothing to extract --- the author wrote
the citations, and they are ground truth for which results a *correct* solution
invokes. On the **generated** side nothing has changed: a model's prose carries
no `\ref`, so turning it into result-names remains unbuilt, and that is now the
whole of the blocker. Collapsing the two would misdescribe what is missing.

**Unresolved citations are classified, not counted as failures.** 231 of 385
cited labels resolve. Of the rest, 153 point at a displayed formula or another
exercise --- `\ref{A1}` is a matrix --- and *cannot* resolve to a checklist entry,
which is correct rather than missing; exactly 1 labels a result the source does
not index, and that is the only real gap. A flat "231 of 385" would read as a 40%
failure and would be wrong.

**`invoked_labels` is kept beside `syllabus_refs`.** A citation that does not
resolve still says something about the solution, and discarding it would leave no
way to distinguish "cited nothing" from "cited something the checklist does not
cover".

**Cost.** The bridge holds only for a source whose author labelled and indexed
her results. It is a property of this book, not a technique that transfers, and
the text should say so rather than presenting it as a method.

**Enforced in** `ingestion/latex_index.py` (`labelled_results`, matched by
containment), `evaluation/syllabus.py` (`checklist_id`, one id rule for the
harvest that writes the checklist and the builder that resolves into it), and
`scripts/build_gal_evalset.py`, which refuses to write the evaluation set if any
resolved reference names no checklist entry.

## D32. Scripted stubs exist to test the plumbing, and are built so they cannot be mistaken for a model

**Decided.** `models/scripted_stub.py` registers a generator, a validator and an
LLM backend under the kind `scripted_stub`, so the RQ3 procedure can be run end
to end before a real backend exists.

**What it is for, stated narrowly.** Config validation, seeding, the run
manifest, component construction, the verifier, the judge, the harness and the
results writer had never been exercised together. That is worth finding out
before a model arrives rather than through one --- and it paid immediately: the
first end-to-end run failed with "unknown verifier kind 'sympy' --- none
registered", because registration is an import side effect and nothing imported
the implementations. A real run would have failed identically. `registry.py` now
imports a stage's implementations on first miss, from a declared table, and only
that stage's --- so the optional-extra split survives.

**The risk was raised before the code was written, and answered in the code.** A
stub that stays gets read as a baseline, and a results file that exists invites
being opened. Four defences, none of which relies on memory:

- the kind is `scripted_stub`, never `fake` or `mock`, and every provenance
  record carries `model_id="scripted-stub-not-a-model"` --- so a row copied out of
  a CSV carries the warning with it;
- it **refuses to construct** without `allow_scripted_stub: true` in its params,
  so a configuration running on stubs says so in the file;
- the smoke run writes under a separate results root, so a stub result never
  lands beside a measurement;
- its run manifest is stamped `citable: false` with the reason.

Each defence is asserted by a test, because a defence nobody checks is a comment.

**What it deliberately does not do.** `context_window_tokens` is `None` rather
than a plausible number: RQ4 treats it as a declared experimental parameter, and
a fabricated constant here would be exactly the kind that ends up inside a
reported result. And the generator emits real `CLAIM_JSON` the verifier can
read, not nonsense --- a stub emitting nonsense would prove only that the harness
survives nonsense.

**Cost.** A code path the thesis never uses, and a standing risk that someone
runs it and reads the output. The four defences are the price of the answer it
gives; if they are ever weakened, the answer stops being worth it.

**Enforced in** `models/scripted_stub.py`, `models/registry.py`
(`IMPLEMENTATION_MODULES`), and `tests/test_rq3_smoke.py`.

## D33. A three-valued predicate is read as three values, in one place

**Decided.** `decide_zero` and `decide_zero_matrix` (`verification/numeric.py`)
are the only way this package asks whether something is zero. They return
`True` / `False` / `None`, never compare expression trees, and every caller
branches on `None` before using the answer.

**Why it needed deciding rather than just fixing.** SymPy's `is_zero`,
`is_zero_matrix` and a Python-level `det() != 0` are three-valued, and reading
them as booleans was found in six places at once --- one mistake wearing six
disguises, in both directions:

- **towards a false VERIFIED.** `check_invertibility` branched on `det() != 0`,
  which compares expression *trees*. For a matrix whose determinant is exactly
  zero without displaying as `0`, that is `True`, so a **singular matrix claimed
  invertible was certified**. The CAS knew --- `.is_zero` returned `True` --- and
  was never asked. The conic classifier compared `det() == 0` the same way and
  called a degenerate conic non-degenerate;
- **towards a false REFUTED.** `not x` and `bool(x)` turn `None` into `False`, so
  an undecidable residual refuted a correct solution, a correct eigenvector and
  membership of the zero subspace. D2 exists to forbid exactly this: an undecided
  question is ABSTAINED, never wrong.

**The fix is a single path, not six repairs**, because six repairs drift. Where a
helper computes a *value* rather than a verdict --- a classifier returns a
`ConicType` and has no ABSTAINED to return --- `UndecidableError` carries the third
answer out. It subclasses `ParametricError`, so every existing catch site already
maps it to ABSTAINED with the right reason while the message stops claiming the
matrix was parametric.

**Two related refusals now read alike.** A claim over `GF(p)` and a claim over
`ZZ` are the same situation --- the instrument cannot work over the declared ring,
and the claim may be perfectly sound --- so both raise `UnsupportedFieldError` and
both abstain. `ZZ` used to return ERROR, which outranks ABSTAINED in
`worst_outcome`, so one declaration made an otherwise sound step an error and
under D3 governed the whole solution. And the `GF(p)` refusal sat inside the
per-declaration builder, so a purely numeric claim --- the commonest shape there
is --- never reached it and was decided over the rationals while saying it was
over a prime field. It now guards the `SymbolTable` itself.

**The four guards now run.** D14 describes them as checking every parse; nothing
in `src/` called `run_guards`, so they were reachable only from their own tests.
They now gate `resolve_scalar`, which is the single door every scalar leaf comes
through, and a violation raises `ClaimError` --- already mapped to ABSTAINED with
`UNPARSEABLE`, with the guard named in `detail` per D14.

**Cost.** More abstentions, and some of them on claims a more aggressive reading
would have decided. That is the trade D2 already accepted, priced honestly:
the alternative was a reliability figure containing certifications nothing backed.

**Enforced in** `verification/numeric.py`, `verification/schema.py`
(`resolve_scalar`), `verification/symbols.py`, and
`tests/test_verification_tristate.py`, whose fixtures are expressions SymPy can
place but does not place by inspection --- so each test fails on the code as it
was, and each has a control showing the fix did not simply make everything
abstain.

## D34. The three RQ3 budgets are chosen from evidence, and the answer pairing is declared

**Decided.** Four parameters, and the reason each could be settled now is that
none of them needed a model --- three were measurable from the corpus and the
suite, and the fourth is a fact about a grammar we own.

**`max_entries: 1024`.** Grounded, not picked. The largest matrix in either GAL
book is **7x5 = 35 entries**, and 6 of 1,299 top-level `array` environments
(0.46%) exceed 25. (**The 1,531 this entry used to carry did not reproduce,
and neither did the definition given for it.** Both books write matrices as
`array`. Counting `\begin{array}` as a token gives 1,610 --- 1,553 in the
exercise book plus 57 in the textbook --- and that figure reproduces exactly.
Matching `\begin`...`\end` with nesting counted once gives 1,299 (1,242 + 57),
with 311 nested `\begin`s rather than 79; the 1,474 + 57 = 1,531 reported here
before, and the claim that it "reproduces", match no reading that has been
found. What survives every reading is the figure the decision rests on: the
largest environment is 7x5 = 35 entries, taking each environment's width from
the `&` of its rows. None of these counts is emitted by a versioned script, so
none is citable yet; `tests/test_corpus_figures_crosscheck.py` recounts them
from the raw sources where those are present.) A cap at ~30x the corpus maximum cannot bind on legitimate course work, which
is the property that matters: a bound that abstained on real exercises would
report the instrument's limit as the corpus's difficulty. It still refuses the
10^12 entries a declared 10^6 x 10^6 matrix would enumerate.

**`seconds: 10.0`.** Sized for the pathological case --- a simplification that
will not terminate --- not the typical one, and a run that hits it often is
reporting something about its claims rather than about the budget.

**The evidence this line used to give was wrong, by a factor of about 28.** It
read "the slowest single check in the entire verification suite runs in 0.09 s,
so this is ~100x the worst observed". Re-measured: the slowest single check is a
`check_eigenvectors` call taking **2.5 s**, so 10.0 s is roughly **4x** the worst
observed, not 100x. <!--unreproducible: taken by replaying the seeded workload of
`tests/test_verification_roundtrip.py::TestCorrectAnswersAreNeverRefuted::test_computed_eigenvalues_and_eigenvectors_verify`
(seed 20260807) and timing only the `check_*` calls: 40 calls, 9.1 s in the
verifier, 1.3 s in the SymPy setup around it, slowest single call 2.539 s. One
machine, SymPy 1.14.0; no versioned script measures per-check latency, so the
figure is indicative and not citable. `pytest --durations` corroborates the order
of magnitude: that test alone takes 11 s wall-clock.-->

The budget still clears the worst case observed, so the choice stands; what does
not stand is the headroom claimed for it. A run whose abstention breakdown shows
TIMEOUT firing is now the thing to watch, since 4x is a margin a slower machine
or a harder claim can cross --- and the honest way to widen it is a measurement,
not a bigger number.

**`tolerance: null`, with the band moved into a second arm.** The primary run is
exact, so VERIFIED means *exactly right*, which is what distinguishes a
certification from a judgement. The band is not discarded: `experiments/
rq3_verification_tolerance/` differs from the primary config **only** in
declaring one, and **the difference between the two runs is the reported
result** --- it says how much of the refuted mass was rounding rather than error.
A single fixed band would have buried that number inside every certified figure
instead, and would have had to be defended without the data that would say
whether it was the right band.

The band is 1e-9 on purpose: it catches an answer that is right and written in
floating point, not one that is right to three significant figures. Whether
*that* looser convention is what the course wants is an instructor question, and
a third arm is how to ask it --- not a bigger number in this one.

**The answer pairing is declared** (`ClaimEnvelope.sub_answer`), not positional.
D28 paired the n-th claim with the n-th sub-answer, which assumed the generator
emits in the benchmark's order --- an assumption **nobody has ever observed
holding**, and whose failure mode was a correct solution REFUTED for its
ordering. That was recorded as a cost; it turns out to be avoidable, and by the
same rule the rest of the IR already follows: D14 declares the operator, D28
declares the answer operand, so the pairing is declared too.

Three consequences, each chosen against a weaker alternative:

- **required only where ambiguous.** One claim and one sub-answer needs no
  declaration; ceremony is what gets skipped. Anywhere else a missing
  declaration **abstains rather than falling back to position**, because a
  silent fallback restores exactly the assumption the field exists to remove,
  and does so where nobody is looking;
- **one result per sub-answer**, not per claim. The question is whether the
  *item* was answered, so a sub-answer nothing claims needs a row of its own ---
  and it is REFUTED unless that reference was unreadable anyway (D27's `OPAQUE`),
  in which case the gap says nothing about the solution;
- **two claims on one sub-answer abstain.** Which to check is not stated, and
  picking would be a guess about the emission rather than about the mathematics.

**What "ordering" still means where it should.** Between distinct sub-answers,
order is now irrelevant. *Within* one multi-valued answer, eigenvalues are still
compared up to ordering, as §2.7.3 requires. Two rules, each wrong at the other's
level, and the tests pin both.

**Cost.** A field the emission side must produce, on a side that is still
unmeasured --- so this trades a silent wrong answer for a loud abstention, which
is the trade this project makes everywhere. And the sensitivity arm doubles one
run and adds a row to the tables it feeds.

**The emission side holds, and the identity that says so was not asserted.** An
audit drove `generation/prompted.py` against twenty-three malformed replies and
ten multi-answer shapes and found no hole: no claim invented, no sub-answer
paired by position, duplicates and out-of-range declarations refused and
counted. What was missing is the property those cases are instances of.
`tests/test_prompted_generator.py` pins each branch by its number --- this reply
yields one gap, that one yields ten --- so a new branch that returned early
without raising `gaps` would pass the whole suite while the tally under-reported
how much never reached the CAS. That has happened once in this module already,
and `_claims_for_final`'s docstring records it.

`tests/test_emission_accounting.py` asserts the two identities instead:
``claims + gaps == n_sub_answers`` on a multi-answer final step, and exactly one
of `formalised`/`declined`/`malformed`/`out_of_subset`/`unreachable` per
single-claim step, with a claim existing **if and only if** it was formalised.
A claim without a counter is one nothing measured; a counter without a claim
inflates the rate `scripts/emission_probe.py` reports.

**Enforced in** `experiments/rq3_verification/config.yaml` and
`experiments/rq3_verification_tolerance/config.yaml` (each parameter carries the
evidence that chose it), `verification/schema.py` (`sub_answer`),
`SympyVerifier.verify_answer`, `generation/prompted.py` (`_claims_for_final`),
and `models/scripted_stub.py`, which declares
sub-answers whenever it emits more than one final claim so the smoke run
exercises the path a real model will take.

---

## D35. An external benchmark's verifiability stratum is curated or absent, never derived

**Decided.** The stratified correctness report of D1 is produced from a
**curated** stratification file, and a run that has none writes down that it has
none. No stratum is ever inferred from the run.

**The problem this closes.** `CorrectnessRecord`, `StratumSummary` and
`StratifiedCorrectnessReport` were implemented and tested and **no harness ever
produced one**, so D1 was a rule with nothing to apply to: RQ3 wrote counts of
`DoubleVerdict` and no correctness figure, and the judge instrument
(`Instrument.LLM_JUDGE`) appeared in no output at all --- the one comparison RQ3
exists to make. Meanwhile the U-MATH harness assigned
`VerifiabilityStratum.PARTIALLY` to all 150<!--verify:umath_scored--> items in code. That was inert while
nothing read `item.stratum`; the moment the first record was built it would have
become **the reporting label of a partition nobody curated**.

**Why derivation is not available, in either of its tempting forms.** §2.7.3
fixes the stratum when the item is curated, and D1 rests on the partition not
moving between runs.

- *From what the CAS decided* (`answer_outcome` VERIFIED -> fully verifiable):
  the partition would then move with the instrument's performance. A verifier
  that improved would appear to make the benchmark more verifiable, and the
  stratified table would be measuring itself.
- *From the adapter's `ReferenceKind`* (D27): that records what the adapter could
  **read**, which is a fact about the adapter. UGMathBench's declared
  `answer_type` is closer to a fact about the item, but it describes the answer's
  *shape*, not what can be certified about the item --- the two coincide often
  enough to be dangerous and not always.

**Three consequences.**

- **The placeholder is conservative and inert.** `EvaluationItem` requires a
  stratum, so the item handed to the judge must carry one. It carries `NOT`
  --- "no CAS certification may be claimed for this item", which is the actual
  epistemic state of an uncurated item, where `PARTIALLY` licenses a
  certification. It is never reported: a record's stratum comes only from the
  curated file.
- **The absence is written, not left as silence.** A run with no stratification
  still writes `correctness_umath.json`, with `report: null`, the reason in full,
  and the count of unstratified items. An absent file reads as "not applicable";
  this is the opposite, and the difference is what a reader of a results
  directory needs. **A file that covers only some of the scored items writes the
  same artefact** --- the first implementation let that refusal propagate, which
  left a run with results and no correctness file at all, indistinguishable from
  a crash, and killed the legs that had not run yet.
- **Half-curation is refused.** The gate is the two-part gate of D30 --- a signed
  file **and** an entry for every scored item --- and it is now literally the
  same code, because two refusals that mean the same thing must not drift apart.

**What is reported, and the one caveat that travels with it.** Two rows per
U-MATH item: the CAS row scores the **final answer** against the benchmark
reference (D21), the judge row is the judge's verdict on the **whole solution**.
Those are different questions, so their difference is not a disagreement rate,
and every judge record carries that sentence in its `note` rather than leaving a
reader to reconstruct it from column names. UGMathBench gets a CAS row only ---
it runs without a validator --- in its own file, never merged (D22).

**Enforced in** `evaluation/strata.py` (`load_stratification`,
`require_curation`, `require_stratum`), `evaluation/gal_evalset.py` (which now
shares that gate), `evaluation/benchmarks.py` (`UNCURATED_STRATUM`,
`umath_correctness_records`, `ugmath_correctness_records`,
`NO_STRATIFICATION_REASON`), and `scripts/make_tables.py`, whose correctness
table prints `n_undecided` beside every accuracy because the denominator
excludes it.

---

## D36. RQ3 runs on the course set too, and "correct" does not mean the same thing there

**Decided.** RQ3 has a third leg: the GAL evaluation set, run by the same
procedure, reported in its own files, and never merged with the benchmarks.

**Why it is needed.** U-MATH and UGMathBench say whether step-level verification
catches what a judge misses **in general**. The thesis claims something narrower
and more useful: that it does so on the material of one course, which is the
corpus the system retrieves from. Without this leg the reliability claim rests
entirely on benchmarks the system was not built for.

**The asymmetry that must not be lost.** The two legs mean different things by
`correct`, and the results column is called `cas` on both:

- on a **benchmark**, correct means the final claim **matches the stored
  reference answer** (D28's join);
- on **GAL**, correct means the final claim is **true** --- checked by the CAS
  against the problem's own objects. There is no stored reference to match: the
  exercise book's solutions are authored LaTeX prose, not a parsed answer field,
  so `verify_answer` is not called and no `ReferenceAnswer` exists.

Both are certifications and neither is weaker, but they answer different
questions and their mean has no interpretation --- the same reason D1 keeps
strata and instruments apart. So each GAL CAS record carries the distinction in
its `note`, and the harness's own test asserts that `verify_answer` is never
reached.

**It refuses harder than the benchmark legs, on purpose.** A benchmark run with
no curated stratification still reports the judge-versus-CAS columns, so it runs
and writes down that no stratified report exists (D35). Here the evaluation set
*is* the experiment: an unsigned or half-stratified `items.yaml` leaves nothing
to report, so `load_gal_items` raises and the run ends (D30). Different
treatment, same rule. The GAL leg therefore runs **last**, so an uncurated
configuration still produces the benchmark results before it stops.

**This is the caller `solution_correctness` was written for.** It had none: the
benchmark result rows keep per-outcome counts, not claim ids, so they
re-implement the rule instead of calling it. The GAL harness builds its records
inside the per-item loop, where the real claim ids and outcomes still exist, and
passes them straight in. Inventing identifiers to satisfy the signature was
considered and rejected --- it would have made the call look like evidence the
rule was shared when it was not.

**A latent bug it exposed.** `load_gal_items` baked the content root into
`ContentRef.relative_path` while `ContentRef.resolve` prepends it again, so every
GAL path was doubled. Nothing had ever resolved a GAL ref, so it could not
surface until a harness read one. Refs are now built relative to the content
root, as `ContentRef` documents, and the `content_root` parameter is gone rather
than kept as a second way to say the same thing.

**A claim the verifier never answered used to vanish**, and with it D3's rule.
`verify_step` promises one result per claim; a claim that got none was filtered
out of `final_claim_ids` and left absent from `outcomes`, so the answer outcome
was the worst over whatever *did* come back. Two verified claims out of three
certified the answer while the third was never decided --- "a partly checked
step is not a checked step", broken through a gap rather than by changing the
rule, and in the direction that raises reliability.

Such a claim is now recorded as **ERROR** and counted in
`GalResult.n_claims_unanswered`. ERROR rather than ABSTAINED because the two say
different things: ABSTAINED is the CAS looking and not deciding, this is the
instrument returning nothing at all. Under D3 either would stop a VERIFIED, but
only one of them says which happened. Unreachable with `SympyVerifier`, which
returns one result per claim; kept because the cost of the gap is a reliability
figure that is too high, in the measurement this thesis is centrally about.

**Enforced in** `evaluation/gal_harness.py` (`_evaluate_item`,
`GalResult.n_claims_unanswered`, `summarise_gal`), `evaluation/gal_evalset.py`
(root-relative refs), `evaluation/benchmarks.py` (`run_rq3` calls the GAL leg
last, only when `extras.gal_items` is configured), and
`experiments/rq3_verification/config.yaml`, where the key is left absent with the
reason.

---

## D37. Retrieval attribution's cue inventory is a versioned artefact, and it ships as a draft

**Decided.** Retrieval attribution is implemented. Its detection rule --- the
inventory of expressions that count as an explicit reference to the course
material --- lives in a versioned file, is a **required argument with no
default**, and names itself in every score it produces.

**What was actually blocking it.** Not the definition: D25 settles that, and this
is the one alignment metric detected automatically rather than coded by a person.
What blocked it was that the inventory had nowhere to live. A cue list in library
code becomes a hidden constant inside every number it produced --- the argument
D16 makes about the verifier's budgets --- and here it does something worse: an
undocumented cue list is a definition nobody can read, while the number it
produces looks like a definition somebody agreed on.

So the rule is a file with a `version`, a `provenance` and a declared
`language`, the version travels on `AlignmentScore.rubric_version`, and the
function takes it rather than defaulting to one.

**The provenance gate is D26's weaker kind, deliberately.** A rule declaring
`provenance: draft` loads only when the caller passes `allow_draft=True`, and
what that prevents is not use but *undeclared* use. `AttributionRule.is_draft`
keeps answering after the load, and the score's rationale repeats it.

**What ships, stated without softening: a draft.** The two rule files
(`eval_sets/attribution/cues_it.yaml`, `cues_en.yaml`) are the referring
expressions the metric needs, written for this project. **A figure produced
under them is a figure about them.**

**The comparability premise does not hold; the paper was read 2026-08-19.**
This entry assumed `schorcht2026onesize` had operationalised the criterion as a
rule that could be transcribed. It has not. Its `citation` is one of eleven
indicators coded 0/1 by trained human raters against a written manual, so there
is **no inventory there to mirror**; human coding and pattern detection
(`Instrument.EXACT_MATCH`) are two instruments, which D1 keeps apart whatever
the cues say; and the baseline figure saturates (>99% of 720 RAG solutions,
quasi-perfect separation, no regression reported), so it sets no scale. The
document it injects is Polya heuristics, not a textbook. The comparison is
**qualitative by construction**, not numerically pending.

What the baseline does supply is better than a number: the authors note that a
citation shows only that the document was *referred to*, not that its knowledge
was accessed. That is published support for the choice made below --- 
`retrieved_chunk_ids` reported beside the score, never gating it.

`AttributionProvenance.BASELINE_MIRRORED` is therefore **removed** in favour of
`OWN_OPERATIONALISATION`: it named a state no artefact here can reach, and an
unreachable target is a road the repository keeps offering. `draft` now means
what it means everywhere else --- written, not yet declared settled.

**One frozen-chapter edit followed.** Section 2.7 included this metric as
*directly comparable with a published baseline*. That clause was deleted from
`docs/chapter2-sota.tex` on the author's instruction rather than qualified in a
later chapter. Its other half holds --- explicit reference *is* a reliable
observable effect of RAG prompting --- so the reason for including the metric
survives. The submitted copy still carries the clause.

**Four smaller choices, each against a plausible alternative.**

- **Two files, one per language, never a mixed one.** Language is declared and
  never guessed from the text. Which rule a run uses is a property of the run.
- **Ids come back, not a count or a boolean.** A rate over kinds is recoverable
  from ids; the reverse is not.
- **Word-boundary anchoring is applied by the rule, on both sides, not by each
  pattern.** An inventory where some cues match inside words and some do not
  produces a rate nobody can interpret. Bare "we prove a theorem" therefore does
  not fire the numbered-theorem cue.

  *Corrected after the first audit.* Only the **leading** boundary was applied,
  so `rank` fired on `ranking` and `testo` on `testolina` --- **false positives**,
  and a false positive credits a solution with grounding it never made, which is
  the direction of error this metric must not have. The docstring meanwhile
  asserted the property the code lacked. The trailing boundary costs one thing,
  and it is a cost worth paying: inflection stops being implicit, so a cue that
  covers a plural writes it (`textbooks?`, `libr[oi]`) --- in the declared
  artefact, which is where this decision says such things belong.

  A second defect fell out of the same audit. Matching is `IGNORECASE`, which
  makes `[A-Z]` match lowercase, so a cue using `[A-Z]` to mean *a proper name*
  fired on "the theorem". A pattern can now re-enable case-sensitivity for the
  part that needs it with a scoped `(?-i:[A-Z])`, and the named-theorem cue also
  excludes a following digit so that "By Theorem 4.2" is counted once, by the
  numbered cue, rather than inflating the named-result kind.
- **Only the steps' prose is searched, never the formal claims.** A claim is the
  mathematics, not the sentence around it, and a cue matched inside one would
  count a symbol name as a citation.

**Reviewed against the corpus, 2026-08-19.** Every cue was run over the prose
of both GAL sources. One defect, two exclusions.

- **Fixed: named results other than theorems.** `teorema di X` fired, `lemma di
  X` did not, missing 6 of the 7 named lemmas and corollaries --- while the
  English file already read `lemma of X`. An inventory asymmetric between its
  own two languages is a defect. Both now carry the same result words.
- **Excluded: bare recall markers** (`ricordiamo che`, 17). They refer without
  naming, so nothing can be looked up from one, and a generator emits them with
  no retrieval at all --- a false positive credits grounding never made, the one
  direction of error this metric may not have.
- **Excluded: cross-reference verbs** (`si veda`, `vedi`, `cfr.`, 4). The
  author's apparatus; and where a solution uses one it names its target, which
  the location cues already catch.

These counts come from an ad-hoc scan, not a versioned script: they justify a
decision and **may not enter the thesis as they stand**.

**What `draft` now records.** The corpus side is reviewed and its gaps closed.
Unreviewed is the side that matters more --- the prose a model actually writes.
No `LLMBackend` is registered, so the flip to `OWN_OPERATIONALISATION` is a
reading of generated solutions, and it is cheap once there are any.

**Reviewed against generated prose, 2026-09-14** --- the first half of the flip
above, and it found a defect. `scripts/attribution_review.py` read the Italian
inventory over the 2,527 steps of the definitive GAL run, which was made with
**no retrieval**: no material was given, so every source-pointer cue that fires
there is a false positive by construction. Five items fired a cue. Four were
`it_libro` matching bare "testo" --- "non e' definita nel testo", the text of
the *problem* --- so the cue credited a reference to the course material to
solutions that had been given none. The English twin never accepted bare "text".
`it_libro` now requires `libro`, `libro di testo`, `testo del corso` or
`testo di riferimento`, and a test carries two of the observed sentences.

The fifth is `it_teorema_intitolato` on "per il teorema di rango-nullita'", and it
is **not** a defect under this entry's definition: a named result is a reference
a student can look up, whether or not retrieval supplied it, and an attribution
made with nothing retrieved is reported visibly rather than counted as grounding
(below). It is recorded because the no-retrieval arm will produce such hits, and a
rate read without that control would credit the retriever with the model's own
vocabulary.

The provenance stays `draft`. The prose read so far is the no-retrieval arm's;
how a model refers to material it was actually given --- the RQ1 downstream arms
--- is unread, because those runs kept no step text.

`Instrument.EXACT_MATCH`, not a judgement: this is pattern detection, and
recording it as judged would put it in the same column as a judged metric.
`retrieved_chunk_ids` is reported in the rationale rather than gating the score
--- an attribution made when nothing was retrieved is not grounding, and it has
to be visible rather than silently counted as such.

**Enforced in** `evaluation/attribution.py` (the loader, the gate, the
detection), `evaluation/alignment.py` (`retrieval_attribution`), and
`eval_sets/attribution/cues_it.yaml` / `cues_en.yaml`, whose headers carry the
draft caveat. Patterns are compiled at load time, so a rule file that cannot
compile fails when it is read rather than on whichever item reaches it first ---
which caught a `\p{L}` in the shipped Italian file immediately.

---

## D38. The numbers in the prose are checked against the repository, and the markers are declared

**Decided.** Every figure in this repository's Markdown that is a *claim about
the repository* carries a marker naming how to recompute it, and
`scripts/verify_prose.py` recomputes them all.

**The gap it closes.** `tests/test_decisions_consistency.py` keeps
`DECISIONS.md` and the code agreeing about **paths and decision ids**. It does
not read a single number --- and the numbers are where the damage happened. Eight
hand-written figures in this repository have turned out wrong, and the worst of
them was invisible by construction: `1,107,887` as the corpus size matched
neither the extracted body (1,068,908), nor the raw sources (1,074,164), nor the
bytes on disk (1,113,208), while the conclusion it supported --- the corpus
overruns a 200k context window --- stayed true at every one of those figures.
**A wrong number backing a right conclusion has nothing to trip over.**

**Declared, never inferred**, for the reason the rest of this project declares
rather than infers. 358 numbers live in these files: decision ids, years,
section numbers, ISBNs, percentages. A checker that guessed which were claims
would produce noise until somebody silenced it, and a silenced checker is worse
than none. So a document opts a figure in:

```
**1033 tests**<!--verify:tests_collected-->
```

The marker is an HTML comment and renders as nothing. Fenced blocks are skipped,
so this illustration is not itself checked --- without that, every change to the
suite would have demanded an edit to an example.

**A probe that cannot run is not a pass.** Corpus figures come from `results/`,
which is not versioned, and from `data/raw/`, which is gitignored corpus
material. On a fresh clone they report UNAVAILABLE, are counted, and are never
silently green --- reporting them OK would be this script committing the error it
exists to catch.

**What it cannot check, stated because it is where two of the last four defects
lived.** A *property* claim. "Cues are anchored at word boundaries, so `rank`
does not fire on `ranking`" was prose about behaviour, it was false, and no
number in it was wrong. Only a test exercising the behaviour catches that class,
which is why every bug fixed in this repository leaves one behind.

**Unmarked figures are reported, never failed.** The per-file count of unmarked
numbers is printed, so a file whose count jumps is visibly a file where somebody
added figures without saying how to check them.

**Two catches on the day it was written**, both instructive: a `896 tests`
figure in the working notes against a real 1018, stale for weeks; and then its
own arrival,
which took the suite to 1033 and invalidated the figure it had just been given.
A checker that could not do the second would not be measuring the repository it
lives in.

**Enforced in** `scripts/verify_prose.py` and
`tests/test_prose_consistency.py`, which asserts that the checker fails on a
falsified figure --- a checker that cannot be shown to fail is documentation.


## D39. Correction: Chapter 3 never assumed PDF-only ingestion

**Recorded because it was asserted, repeated and acted on for weeks, and it was
false.** Three entries and both sets of working notes stated that "Chapter 3 §3.3
as written assumes PDF-only ingestion" and listed updating it as outstanding
work. At the time `docs/chapter3.tex` was a **52-line skeleton of section
headings with comments and no prose**; its §3.3 (*Data cleaning and preprocessing
pipeline*) comments read "For the GAL books: parsing raw LaTeX, removing noise,
handling math environments". The word "PDF" appeared nowhere in it, nor in
`chapter2-sota.tex`. There was no text to assume anything.

**Since then §3.1, §3.2 and §3.3 have been written**, so the file is no longer a
skeleton: it is 659 lines, and it does now discuss PDF --- to say that the two
GAL books are *not* one, and that the extraction-fidelity argument holds only for
sources that arrive as rendered PDF. Only §3.4 is still a heading and comments,
and it is unblocked (D41). `chapter2-sota.tex` remains free of the word, as it was. The dated
statement is kept above rather than overwritten, because what this entry records
is that the claim was false when it was made.

**What was true, and still is.** Extraction fidelity confounds everything
downstream **for a source that arrives only as rendered PDF**. That argument is
untouched: D29 rests on it and stands. What was wrong was the claim about the
chapter, not the claim about extraction.

**Why it survived.** It is the class `scripts/verify_prose.py` cannot catch and
says so: a **property** claim, not a figure. Nothing in it was a number, so
nothing recomputed it, and each repetition made it read as established. The
mitigation is not a better checker --- it is that a statement about a file is
made with the file open.

**Consequence.** Chapter 3 is not a chapter to correct but one to **write**, and
every section of it is already measured: corpus figures from
`scripts/corpus_stats.py`, benchmark figures from the same run, the pipeline
from `LatexExtractor` and `scripts/prepare_datasets.py`. LaTeX-first, which is
what its own skeleton already said.

**Enforced in** nothing, and that is the point --- there is no test for a
sentence. What is enforced is narrower and worth having:
`tests/test_decisions_consistency.py` now scans Markdown as well as code, so a
citation to a decision that was never written fails. This entry was itself
missing for an hour while three files cited it.


## D40. Whether the corpus fits a context window is a property of the pair, not of the corpus

**Decided.** The long-context arm of RQ4 is reported **per model, together with
the context window it ran under**, and a configuration whose window cannot hold
the corpus is recorded as **inapplicable rather than failed**.

**The measurement.** The extracted body of the two GAL books is
1,068,908<!--verify:corpus_characters_total--> characters
(`scripts/corpus_stats.py`). At the three to four characters per token typical of
this kind of text that is roughly 267,000--356,000 tokens. The range is
deliberate and the conversion is stated rather than hidden: an exact count is a
property of a particular tokenizer, not of the corpus, and this repository does
not have one to run.

**What that does to §2.5.** `docs/chapters/02_sota.tex` §2.5 (`sec:longcontext`)
describes the course corpus as "small enough to fit comfortably within current
context windows" and calls the long-context option "for once, actually
feasible". At this size that holds for a window of roughly one million tokens
and fails at 128,000 and at 200,000. Chapter 2 is submitted and frozen, so the
qualification is made where the rule says to make it --- in a later chapter ---
and it is in `docs/chapters/03_corpus.tex` §3.3.

**It is a scoping, not a refutation, and it sharpens the design.** Fitting is a
property of the *pair* of corpus and model, so the availability of the
long-context arm is a variable rather than a background assumption. That matters
most where RQ4 meets RQ5: RQ5 varies the generating model at fixed architecture,
and a model whose window is smaller than the corpus cannot be given the
long-context configuration at all. Recording those cells as inapplicable is the
same distinction this repository draws everywhere else --- between a measurement
and the absence of one --- applied to an experimental cell instead of a claim.

**What is deliberately not claimed.** No vendor context-window figure enters the
thesis. `docs/bib/bibliografia.bib` carries no source for one, and a model's window
is a fact about a product on a date rather than a citable result. The text states
the corpus measurement, which is reproducible, and the conditional that follows
from it; which models satisfy the condition is settled when the backend is chosen
and recorded in that run's manifest.

**Enforced in** `docs/chapters/03_corpus.tex` §3.3 and `scripts/corpus_stats.py`. Nothing
in code can enforce a sentence; what the code guarantees is that the figure the
sentence rests on is recomputed rather than remembered.

**Correction, 2026-09-15 (D109).** The range above was wrong, and so was the
corpus it described. Counted with the generator's own tokenizer
(`scripts/rq4_corpus_tokens.py`), the full extracted body is
401,951<!--verify:corpus_tokens_full--> tokens --- above the upper end of the
range, because the text runs under three characters per token, not three to
four. And the full body is not what the long-context arm receives: the worked
solutions are excluded as they are from the index (D45), which leaves
175,649<!--verify:corpus_tokens_without_solutions--> tokens. The conclusion
"fits roughly a million tokens and not 200,000" is therefore replaced by "does not
fit 128,000 and fits roughly a quarter of a million". The principle of this entry
--- applicability is a property of the pair, and an inapplicable cell is not a
failed one --- is unchanged. The last sentence above held exactly: the figure the
sentence rested on was recomputed, and that is how it was found wrong.


## D41. Correction: §3.4 was never blocked on a chunk format

**Recorded because it was asserted in four places, repeated for weeks, and acted
on --- it is why §3.4 kept being deferred --- and it was false.** The claim was
that `docs/chapter3.tex` §3.4 (*Post-processed data structure*) "waits on a chunk
format that does not exist yet". The three schemas that section's own comments
promise to show all exist, are frozen, and forbid extra fields:

* a **chunk**: `Chunk` in `src/linalg_rag/types.py` --- `chunk_id`,
  `document_id`, `text`, `ordinal`, `char_start`/`char_end`,
  `page_start`/`page_end`, `strategy`, `contained_units`, `severed_units`,
  `provenance`, with `SeveredUnit` for the cut units and `RetrievedChunk` for a
  ranked hit;
* an **exercise** and a **benchmark problem**: both are `EvaluationItem` ---
  metadata only, text behind a `ContentRef` into a gitignored root, a mandatory
  `stratum`, and a validator refusing `expected_claim_kinds` on a NOT-verifiable
  item.

**What is actually missing is population, not format.** `Chunk.strategy` can only
hold `"fixed_size"` today, because the structure-aware chunkers are unbuilt, and
no `RetrievalResult` has ever been filled. Those are facts §3.4 should state
about the representation, not reasons to defer describing it: the section
documents the shape the data reaches the index in, and that shape is decided.

**Why it survived, which is the same answer as D39.** It is a property claim, not
a figure, so `scripts/verify_prose.py` cannot catch it and says so. Every
repetition made it read as established, and the last repetition was in a commit
message written the same day this entry was --- by a reader who had `types.py` in
the repository and did not open it. The mitigation is unchanged and is not a
better checker: a statement about a file is made with the file open.

**Consequence.** §3.4 is writeable now, and Chapter 3 has no remaining dependency
on unbuilt code. The chunking work still blocks RQ1; it does not block the
chapter.

**Enforced in** nothing, for the same reason D39 gave. What is enforced is that
`tests/test_decisions_consistency.py` fails on a citation to a decision that was
never written, which is why this entry exists before the citations to it do.


## D42. The thesis text's figures are checked, in a LaTeX dialect of the prose marker

**The largest unchecked surface in the repository was the chapter itself.**
`scripts/verify_prose.py` (D38) recomputed marked figures in the Markdown notes,
and `tests/test_decisions_consistency.py` kept paths and decision ids honest.
Neither read `docs/chapter3.tex`, which carried roughly a hundred figures typed
by hand from a script's output, against three `\input`'d generated tables. Those
are the numbers that reach a defence committee. An audit found every one of them
correct on the day; nothing would have found the next one wrong.

**The marker is a whole-line comment carrying its own value.**

    % verify: corpus:gal_algebra_lineare_2ed:characters = 107304
    The theory textbook contributes 107{,}304 characters,

Two properties of that shape were forced rather than chosen:

* **whole-line, never trailing.** A `%` appended to a line of text eats that
  line's newline, so the last word of the marked line would run into the first
  word of the next --- a typographic defect introduced by a correctness check;
* **the value is in the marker**, because one line of §3.1 states four separate
  figures (`493`, `2{,}687`, `262`, `15.6\%`) and the Markdown rule --- the number
  nearest the marker --- cannot choose among them.

**The second property creates a hole, and the hole is closed separately.** A
marker carrying its own value can agree with the repository while the sentence
beside it says something else: it would verify itself. So a marked figure must
also be **echoed in the paragraph it introduces**, bounded so that a marked `100`
is not satisfied by the `100` inside `1{,}100`. A figure the prose states in
words (`no index entries at all`) is declared `in-words`, which waives the echo
and never the recomputation.

**Figures are named by their cell, not by a function each.** Ninety named probes
would be ninety things to keep in step with a schema that exists, so a marker
names the run's CSV directly: `corpus:`, `bench:`, `pairs:`, `severance:`,
`share:`. A trailing `%1` reads a stored fraction as a percentage rounded to one
decimal, so the stored value stays exact and the rounding happens in the checker.

**A figure no script produces is declared, not omitted.** `% verify: unverifiable
-- <reason>` covers the benchmark authors' own totals, ratios stated in words
("nine tenths"), and superseded historical counts. Fourteen of them, each with a
reason, counted separately in the report. Leaving such a figure unmarked is
indistinguishable from having forgotten it.

**A marker that does not parse is an error, not a skip.** Five markers naming
`answer_type_NV` were silently unread by a probe pattern that allowed no capital
letters. A skipped marker looks exactly like a passing one, which is the defect
this whole apparatus exists against, so any line beginning `% verify:` that
parses as neither a figure nor a declaration is now reported MALFORMED.

**Three figures had no versioned source at all** and are now columns of
`scripts/corpus_stats.py`: the exercise book's preamble length, its `%TCIDATA`
blocks, and the comment markers surviving into the extracted stream. §3.3 quoted
all three. They were correct; nothing reproduced them, which by this
repository's own convention means they could not be cited.

**Enforced in** `scripts/verify_prose.py`, `tests/test_prose_consistency.py`
(which falsifies each new behaviour --- a wrong figure, a figure the prose no
longer states, a mistyped namespace, a malformed marker, the chapter's markers
removed wholesale), `scripts/corpus_stats.py` and `tests/test_corpus_stats.py`.

**Scope.** Chapter 3 only. Chapters 1 and 2 are submitted and frozen; they are
not edited here, so they are not marked here.


## D43. Four checks for defect classes this repository has already had

**D42 closed the figures. This closes the classes of defect that were not
numbers.** Each of the four exists because the failure it names has already
happened here, and each was falsified before being committed.

**A symbol named in prose must exist.** `TestEveryEnforcementPathExists` checks
the *file* a decision points at and deliberately skipped the *symbol* --- "a
symbol is not a file and pretending otherwise would make the test noisy enough to
be switched off". The concern was right about a loose rule and wrong about the
gap: D3 named `_worst_outcome` in `evaluation/benchmarks.py`, and that symbol has
never existed. Measured, the noise was not there: over ten documents, three
shapes --- a CamelCase head with an attribute, a name with parentheses, and a
name opening with an underscore --- match 46
strings and raise two true findings and one third-party name. Third-party names
are allowed by a declared list carrying its reason; names quoted *because* they
do not exist --- a correction saying what a document used to claim --- by a second
list, whose entries are asserted absent so it cannot become a place to park a
name that broke.

**A curated artefact must still be what its builder produces.** Nothing verified
that `eval_sets/gal/items.yaml` or `eval_sets/syllabus/checklist.yaml` still
corresponded to the book they are read from. This is the shape of the defect of
2026-08-17: nothing failed, the artefact was simply older than its source, and
181 orphaned text files sat beside it. Both are now rebuilt into `tmp_path` and
compared, on the model of `TestTheCommittedTablesAreCurrent` --- and skipped, never
passed, when `data/raw/` is absent. `harvest_syllabus_draft.main` took no `argv`,
unlike every other script here, and now does.

**A text file belonging to no item is asked about directly.** The builder prunes
them, but pruning is a behaviour of the builder; a hand-run, an interrupted
build or a rename leaves files nothing prunes. The question is a property of the
directory, so it is asked of the directory.

**A checklist name must not answer to two different results.** Two aliases once
gave each **Sarrus** entry the other's name. `ambiguous_names()` would have said
so and was only "reported for review". Not every shared name is a defect, so the
test classifies rather than bans: a **variant family** (ids ending `..._metodo_2`,
`..._parte_iii`, or a bare number) is one result the book gives several ways and is benign; the **same
result under two kinds** is the open curriculum question of `DA-DECIDERE.md` §5
and is allowed; **different results sharing a name** is what a crossed alias
looks like, currently zero, and fails.

**A `\ref` must resolve.** Chapter 3 has never been compiled here, and an
unresolved reference does not fail --- LaTeX prints `??` and carries on, so the
first reader of the defect would be the committee. Every `\ref`/`\eqref`/
`\pageref`/`\autoref` target and every `\input` is now checked to exist. This
is not a substitute for compiling: it says the targets exist, not that the
document typesets.

**Enforced in** `tests/test_decisions_consistency.py`,
`tests/test_gal_evalset.py`, `tests/test_harvest_syllabus_draft.py`,
`tests/test_syllabus_checklist.py`, `tests/test_prose_consistency.py`.


## D44. The enforcement link runs both ways, and no question is both settled and open

**Every check here ran one way.** Code citing a decision had to find one; a
decision naming a path had to find the path. Neither notices a decision whose
enforcement point does not know it is one, and nine entries were in that state ---
including **D5**, the rule that verification is step-level rather than
answer-level. `types.py` implements it and `benchmarks.py` implements D8's image
exclusion and explains it in prose; neither named the decision. Delete either and
nothing breaks, while the record goes on saying "Enforced in" about code that no
longer does it.

So a decision must now be **cited by something versioned**, or declared to
enforce nothing with the reason. Counting citations in versioned files only was
not fussiness: it immediately found **D33** --- zero is asked, never assumed, the
rule a structural `det() != 0` once broke by certifying a singular matrix as
invertible --- cited by no tracked file at all, only by working notes that are
absent from every clone.

Three entries legitimately enforce nothing and now say so: **D6** binds a judge
that does not exist, **D23** has its one mechanical consequence inside D8, and
**D24** is about who codes an annotation, which is a fact about people. Silence
was the state worth removing: an entry with no `Enforced in` line is
indistinguishable from one whose line was lost, which is how **D24** was found.

**And two entries recorded the same question with opposite status.** `D12` ---
"The fixed-size chunking baseline is measured in characters", *decided* --- and
`P9` --- "What the fixed-size chunking baseline measures its size in", *open* ---
gave the same reasoning about the same file and disagreed about whether the
question was settled. Nothing else in the repository agreed with D12: the chunker
names P9, `DA-DECIDERE.md` §4 lists it among the open choices, and the working
notes carry it as pending. No check compared two entries with each other, so the
contradiction sat in the source for a thesis chapter.

D12 is **retired into P9**, on the convention this record already uses in the
other direction (D19 was P7, D20 was P8). The reasoning it gave is not lost: it
is the first of the two readings P9 sets out. What D12 did was pick one and call
the question closed before the RQ1 arm that makes the two differ exists --- and
that was not a recording decision to take.

The rule is mechanical and fired exactly once, on this pair: **a decided entry
and an open one may not claim the same enforcement point.**

**Enforced in** `tests/test_decisions_consistency.py`
(`TestTheEnforcementLinkGoesBothWays`), whose three checks were each falsified
before being committed --- an entry stripped of its enforcement line, a decision
the code stops citing, and D12 restored as decided.

## D47. The corpus sources are versioned; everything derived from them is not

**The rule changed because its premise did.** `data/raw/` was excluded because
the two GAL books are published with ISBNs and redistribution was not this
work's to grant. The author holds the rights to both, and the two benchmark
exports are redistributable under their upstream licences, so the premise no
longer holds and the exclusion was costing something real.

**What it was costing.** Every corpus figure descends from a `corpus_stats` run,
which descends from `data/raw/`. Without the sources, no machine but the
author's could recompute any of them: on a fresh clone **51 of 215 marked
figures verified and 149 reported UNAVAILABLE**, almost all of Chapter 3's among
them, and twenty tests skipped. The checking apparatus was three-quarters inert
anywhere else --- which was declared rather than hidden, but is not a state to
leave a thesis's figures in. With the sources versioned and the derived
artefacts rebuilt, the same clone verifies **201 and skips none**.

**What stays out, and for a different reason.** `data/extracted/`, the eval
set's problem and solution texts, and `results/` remain ignored. Not rights ---
**derivation**: an artefact committed beside its input is one that can stop
matching it without anything failing, which is the defect that left 181 orphaned
text files on disk (D30) and a generated table quoting a superseded run. They
are rebuilt from the sources by `scripts/`, and the CI job rebuilds them before
checking anything.

**One precondition, and it is not incidental.** The books are ISO-8859-1 with
CRLF, and every character offset the pipeline computes indexes those bytes. Git
offered, on the first `git add`, to normalise the line endings --- which would
have shifted every offset, changed every figure Chapter 3 quotes, and made the
manifest's digests fail on a clone, silently and everywhere at once. This is the
same corruption the extractor refuses to risk by never guessing an encoding.
`.gitattributes` marks the sources `-text -diff`, and a clone was checked to
receive byte-identical files before anything was committed.

**The checksums keep their job.** They no longer stand in for absent files; they
pin *which* bytes a figure was computed over, so a source edited in place --- a
re-export, a hand fix, a merge --- is caught instead of silently moving every
number downstream. `scripts/verify_manifest.py` is the check for that reason.

**Enforced in** `.gitignore` and `.gitattributes`, with
`scripts/verify_manifest.py` as the check. It used to run first in a CI job on
every push; the job was removed on 2026-09-29 at the author's request, after it
kept failing on branches that carry old code, and the check is now run by hand
with the test suite before a commit. Chapter 3 §3.1 states the
policy and its two reasons.

---

# Pending --- do not let code settle these

Two entries that lived here have since been decided and moved above: P10 became
D29 and P11 became D28. The traffic has gone the other way once too: **D12 was
retired into P9**, because it recorded as settled the question P9 records as
open, and everything else in the repository --- the chunker, `DA-DECIDERE.md`,
the working notes --- treated it as open. What remains is genuinely open, and recording
is not deciding.

## P9. Retired --- the baseline's unit is decided, and it is D102

**Retired 2026-09-14.** The question this entry held open is answered by D102:
the budget is measured in characters, and the thesis states what that is in
tokens. What follows is the reasoning as it stood, kept because D102 retires one
of its arguments rather than inheriting it.

**Was open**, and recorded as decided in D12 for as long as both entries existed;
D12 is retired and says so.

**Open.** `FixedSizeChunker` slices by characters; a token-based baseline is
refused rather than implemented.

**Why it is a decision and not an implementation detail.** A token-based
baseline needs a fixed tokeniser, and the embedding model is an RQ1 experimental
variable --- so fixing one couples the baseline to the treatment, and the
ranking RQ1 reports would partly measure that coupling. The two coherent
readings are a **tokeniser-independent baseline** (characters, one baseline for
every arm) or a **per-arm baseline** (tokens of that arm's own embedder, so each
arm's control matches its treatment). They answer different questions and
neither is obviously right; what is not available is picking one inside the
chunker.

**Deferred on purpose, not forgotten.** It blocks nothing today: the fixed-size
baseline runs on characters, and the question only becomes live when the
embedding arm it interacts with exists. Revisit when RQ1 is built, not before.

**That condition is met, and the argument above has weakened** (2026-09-09).
RQ1 is built and has run twice --- four arms over four budgets, once under
`bge-m3` and once under `snowflake-arctic-embed-l-v2.0` (D87). The measurement
that changes this entry is incidental to that run: **all four candidate
embedders share the XLM-R tokenizer**, at 0.458 tokens per character each. So
for the two models RQ1 actually crosses, a token budget would be *the same
budget*, and "fixing a tokeniser couples the baseline to the treatment" does not
bind here.

It still binds in general --- a third model with a different tokenizer would
revive it, and nothing rules one out --- but it is no longer the reason
characters win, and defending the choice with it in a viva would mean defending
it with an argument the data does not support. What survives unweakened is the
simpler half: one baseline for every arm is one control, and a per-arm baseline
is four.

**And the price of switching has risen.** Two complete character-based sweeps
exist, plus the downstream half. Moving to tokens is not a parameter change; it
is re-running all of it, twice. That does not decide the question --- a
measurement is not cheaper for being expensive to redo --- but it is a fact the
entry did not have when it was deferred.

**Enforced in** `chunking/fixed_size.py`, which raises on any `size_unit` other
than characters and names this.

## Le domande aperte, e dove sono finite le voci di `DA-DECIDERE.md`

**Perché questa sezione.** Fino al 2026-09-19 le scelte aperte stavano in un file
a parte, `docs/DA-DECIDERE.md`, e gli appunti per il relatore in un altro,
`docs/INCONTRO-2026-09-18.md`. L'autore ha chiesto meno file (restano decisioni,
stato, scopo e workflow), quindi i due confluiscono qui. Molti file del
repository citano ancora «`DA-DECIDERE.md` §N»: questa tabella dice dove è finita
ciascuna voce, e il riferimento resta leggibile.

| § | Voce | Esito |
|---|---|---|
| 1 | Giudizi di rilevanza per RQ1 | chiusa, D89 |
| 2 | Come si formula la query | chiusa, D79 (poi D99) |
| 3 | RQ5: architettura e modelli | chiusa, D111 e D112 |
| 4 | Unità del baseline a taglia fissa (P9) | chiusa, D102 |
| 5 | Tre voci del checklist | chiusa, sotto |
| 6 | Edizione del libro di teoria | chiusa, sotto |
| 7 | Indipendenza degli annotatori | chiusa, sotto |
| 8 | Cinque RQ | chiusa, sotto |
| 9 | Il multimodale | **aperta**, sotto |
| 10 | L'indice del capitolo 1 | chiusa, sotto |
| 11 | Il quarto braccio di RQ1 | chiusa, D75 |
| 12 | Cancelli degli artefatti curati | chiusa, D80 |
| 13 | `angle_value` riceve coseni | chiusa, D77 |
| 14 | Conformità al syllabus sulla prosa | **aperta**, sotto |
| 15 | RQ4: pertinenza, braccio RAG, listino | pertinenza D110, braccio D113, **listino aperto**, sotto |
| 16 | Il prodotto usabile | **aperta**, sotto |

### Chiuse senza una voce D

- **§5, le tre voci del checklist (2026-09-07, l'autore).** Ruffini aggiunta
  (buco dell'indice, non del programma); Cauchy-Schwarz aggiunta (uno studente
  può chiedere teoria); il teorema di Sarrus e il metodo restano voci separate,
  perché invocare un teorema e un metodo sono cose diverse. Applicate in
  `eval_sets/syllabus/entries_manual.yaml`; il checklist passò da 259 a 261 voci.
- **§6, l'edizione del libro di teoria (2026-09-07).** Si cita l'ISBN che si ha;
  la discrepanza (sorgente del 2003, ISBN del 2002, file `2ndEdition`) resta
  registrata in `data/MANIFEST.md`, caveat 4. Chiuderla voleva una copia a
  stampa per un dettaglio che non muove nessun risultato.
- **§7, indipendenza degli annotatori (2026-09-07).** Nessun secondo codificatore,
  o il relatore su pochi casi dubbi: è arbitrato, non doppia codifica, e non si
  riporta come tale. Il ripiego è l'accordo *intra*-codificatore: 25 soluzioni
  ricodificate dopo almeno una settimana, mescolate. Il capitolo 2 promette la
  doppia codifica ed è congelato, quindi la qualifica va in un capitolo
  successivo. Dettagli nel protocollo, §5.
- **§8, le cinque RQ (2026-09-07, ribadita il 2026-09-09).** Si tengono tutte e
  cinque. La domanda non si ripropone; nominare il costo di una proposta
  specifica resta legittimo.
- **§10, l'indice del capitolo 1 (2026-09-08).** Il capitolo 1 non annuncia il
  capitolo 3, ed è congelato: resta com'è. Difetto cosmetico accettato, non una
  svista.

### Aperte

Nessuna (2026-10-31). Le voci che stavano qui si sono chiuse con il lavoro fatto
dopo, e restano sotto con dove si sono chiuse.

### Chiuse dopo il 2026-09-19

- **§9, il multimodale.** Non è entrato: nessuna delle cinque RQ nomina immagini,
  e i 30 item U-MATH con figura restano esclusi, come dice la §3.2 della tesi.
- **§14, la conformità al syllabus sulla prosa generata.** Chiusa con la terza
  strada: un giudice linguistico mappa ciò che la soluzione usa sulle voci del
  checklist (D130), applicato poi a tutte le configurazioni delle RQ (D144). Non è
  validato contro una codifica umana, e il capitolo 10 lo dice. Il vincolo
  annotato il 2026-09-19 vale ancora: i `syllabus_refs` non si usano come lista da
  coprire.
- **§15, il listino prezzi di RQ4.** Chiusa in D127 (2026-09-27): la colonna del
  costo per item è nella Tabella 9.1, con fornitore, data e fonte nella nota.
- **§16, il prodotto usabile.** La web app è costruita, in `webapp/` su `stable`:
  mostra per ogni passo il claim controllato e se è certificato, refutato o non
  controllato. La tesi la nomina solo fra gli sviluppi futuri del capitolo 11, e
  nessuna sua funzione è misurata.

### Per il relatore (dagli appunti dell'incontro del 2026-09-18)

- **[Chiusa in D125]** **Chi può codificare**: la docente del corso ha codificato
  in modo indipendente 14 dei 44 blocchi delle refutazioni; per le altre codifiche
  non c'è un secondo codificatore (§7).
- **[Chiusa in D128]** **Il checklist è firmato dall'autore, non dal docente** (`eval_sets/syllabus/
  validation.yaml` ne dà l'argomento). Se il docente può rivederlo, la cifra di
  conformità del capitolo 10 cambia qualifica.
- **[Chiusa in D128]** **Appunti o slide del corso**: se esistono, la rubrica notazionale andrebbe
  ricavata da quelli invece che dai due libri.
- **[Chiusa, capitolo 6]** **Come presentare RQ3**: nessuna refutazione codificata è
  vera come scritta, molte vengono da un passo tradotto nel claim sbagliato, il
  campione è scelto fra i casi difficili e lo si dice, e i due tentativi di prompt
  (v18, v19) sono riportati come limite.

La chiave per GPT-5.2 e la data della discussione, che erano fra quegli appunti,
hanno risposta: la chiave arriverà più avanti, la discussione è a novembre 2026.

**Enforced in** nothing: è un indice e un elenco di domande aperte, e aprire una
domanda non vincola il codice. Quando una chiude, diventa una voce D e la riga
qui sopra lo dice.

## Cose che sembrano difetti e non lo sono

*Stava in `docs/DELIBERATE.md` fino al 2026-09-19; spostata qui quando i file
di documentazione sono stati ridotti. Le voci sono numerate come prima, quindi
un rimando a «DELIBERATE §8» si legge qui come §8.*

Pagina per chi legge questo repository per la prima volta — persona o modello —
e per chiunque debba fare una revisione.

**Perché esiste.** Ognuna di queste stranezze è già spiegata nel punto del
codice dove vive, spesso in dieci righe di commento. Ma un revisore incontra la
stranezza **altrove**: in un CSV di risultati, in test che saltano, in un file
JSON che dice `null` dove si aspettava una tabella. In quel momento non sa che
esiste un docstring da aprire, e la conclusione naturale è «qui c'è un bug».

Correggerne una non è correggere un difetto: è **cambiare cosa misura la tesi**,
e di solito succede dentro un diff di pulizia dove non si nota.

Ogni voce dice: cosa vedi, perché sembra rotto, perché non lo è, e cosa succede
se lo «aggiusti».

---

### 1. Un `__bool__` che solleva un'eccezione

**Vedi** `VerificationResult.__bool__` che fa `raise TypeError`
(`types.py`). Un `__bool__` deve restituire un booleano: sembra un errore da
matita blu.

**Non lo è.** Esiste per far esplodere `if result:`. Quella scrittura
collasserebbe in silenzio ABSTAINED su «falso», e la distinzione fra *non
deciso* e *sbagliato* è l'intera ragione per cui esiste un modello a quattro
esiti.

**Se lo aggiusti** rimetti il bug che il tipo esiste per impedire, e non se ne
accorge nessuno finché un numero di affidabilità non è già in tesi.

### 2. Un passo con `[VERIFIED, ABSTAINED]` risulta ABSTAINED

**Vedi** un passo in cui una claim è verificata, un'altra indecisa, e l'esito
complessivo è *indeciso*. Sembra ingiusto, e il tasso di astensione risulta
alto.

**Non lo è** (D3, `worst_outcome` in `types.py`): `REFUTED > ERROR > ABSTAINED
> VERIFIED`. Un passo controllato a metà non è un passo controllato.

**Se lo aggiusti** nel modo ovvio — verificato se almeno uno è verificato e
nessuno è refutato — l'affidabilità sale **per costruzione**, non perché il
sistema sia migliorato. È la definizione di un numero gonfiato.

### 3. Il tasso di astensione è alto

**Vedi** molte più astensioni di quante ti aspetteresti da un CAS.

**Non è un guasto**: è la misura. È il conteggio onesto di quanto il CAS
riesce davvero a decidere, e la seconda metà di RQ3 è esattamente questa.

**Se la «migliori»** abbassandola con euristiche, stai misurando le euristiche.

### 4. RQ3 scrive `"report": null` invece di una tabella

**Vedi** `correctness_umath.json` con `report: null` e un campo `reason`. Sembra
una funzionalità lasciata a metà.

**Non lo è** (D35). Senza una stratificazione curata da una persona quel numero
non esiste, e scriverlo comunque sarebbe inventarlo. Il file viene scritto
*apposta* invece di essere omesso: un file assente si legge come «non
applicabile», e qui è il contrario.

**Se lo aggiusti** producendo la tabella comunque, hai una partizione che nessuno
ha curato dentro il risultato principale della tesi.

### 5. `tolerance: null`, quindi `0.333` contro `1/3` è REFUTED

**Vedi** una configurazione senza tolleranza numerica, che boccia risposte
giuste arrotondate. Sembra rigidità da correggere con una soglia ragionevole.

**Non lo è** (D34). VERIFIED deve significare *esattamente giusto*, che è ciò
che distingue una certificazione da un giudizio. La banda esiste, ma vive in una
seconda run (`experiments/rq3_verification_tolerance/`), e **la differenza fra
le due run è il risultato riportato**: dice quanta parte del refutato era
arrotondamento e non errore.

**Se ci metti un numero**, quel risultato sparisce dentro ogni cifra
certificata.

### 6. In un clone appena fatto una parte dei test salta

**Vedi** `... passed, ... skipped` invece di tutto verde. Sembrano test rotti.

**Non lo sono.** I sorgenti sono versionati, ma tutto ciò che se ne *deriva* no:
non c'è ancora una run di `corpus_stats` sotto `results/`, né i testi dell'eval
set sotto `eval_sets/gal/`. Finché non li generi, quei test non hanno niente da
confrontare. Saltare lo dichiara; **passare** sarebbe il controllo che commette
l'errore per cui esiste.

Si azzerano rigenerando ciò che manca — è quello che fa la CI:

```bash
python scripts/corpus_stats.py
python scripts/build_gal_evalset.py
```

**Se li fai passare** con un mock, il controllo incrociato sulle cifre del
corpus smette di controllare qualcosa.

*Quanti* ne saltino non è scritto qui, ed è deliberato: dipende dal clone e dagli
extra installati, quindi nessuna probe può ricalcolarlo in una copia di lavoro
che il corpus ce l'ha. Una coppia di numeri che nessun meccanismo può tenere vera
è esattamente la classe di difetto per cui esiste `verify_prose.py` — e la coppia
che stava qui («1060 passed, 21 skipped») faceva 1081 contro i
3505<!--verify:tests_collected--> test raccolti. L'unica cifra marcata è il
totale, in `STATO.md` §3.

### 7. L'harness GAL non chiama mai `verify_answer`

**Vedi** un harness di valutazione che non confronta la risposta con un
riferimento. Sembra una chiamata dimenticata.

**Non lo è** (D36). L'eval set GAL non conserva nessuna risposta parsata: le
soluzioni del libro sono prosa d'autore. Lì *corretto* significa «la claim
finale è vera», verificata contro gli oggetti del problema — non «coincide con
una stringa memorizzata». Un test asserisce che quella chiamata non avvenga.

**Se la aggiungi**, confronti una soluzione con della prosa.

### 8. Diversi artefatti si caricano solo con un flag esplicito

**Vedi** `load_checklist(..., allow_provisional=True)`,
`load_attribution_rule(..., allow_draft=True)`,
`load_notation_rubric(..., allow_draft=True)`,
`load_didactic_rubric(..., allow_draft=True)` per la griglia della qualita'
didattica (D123),
`load_rubric(..., allow_draft=True)` per il giudice,
`load_prompt(..., allow_draft=True)` per il generatore,
`load_loop_notes(..., allow_draft=True)` per le note che il ciclo di RQ2 manda al
modello dopo un verdetto (D118), i due componenti che
girano su artefatti bozza solo se glielo dichiari (`allow_draft_rubric` per il
giudice, `allow_draft_prompts` per il generatore), `syllabus_conformity` che
inoltra `allow_provisional` al checklist, e gli stub che rifiutano di costruirsi
senza `allow_scripted_stub`. Sembra cerimonia inutile.

**Non lo è** (D26, D37, D50, D48, D32, D118). Nessuno impedisce l'uso: impediscono
l'uso **non dichiarato**. Un numero prodotto contro un checklist derivato dal
corpus è un numero su quel checklist, e il flag è ciò che costringe a saperlo.

**Se togli il flag**, il caveat sparisce e la cifra sembra pulita.

*Questa voce diceva «tre file» e ne elencava tre, mentre i cancelli erano
dodici, su sei nomi di flag diversi.* Il generatore e il giudice sono arrivati dopo (D48) e la rubrica
notazionale pure (D50), e nessuno è tornato a rileggere l'elenco — quindi chi
incontrava il quarto cancello non trovava scritto da nessuna parte che fosse
voluto, che è esattamente il fallimento contro cui questo file esiste. Ora
`tests/test_deliberate_gates.py` scopre i cancelli dal codice e pretende che
ognuno sia nominato qui.

### 9. Alcuni percorsi «Enforced in» puntano a directory che non esistono

**Vedi** `eval_sets/gal/problems/` citata in D30 e assente dal disco.

**Non è codice cancellato**: è gitignorata perché è **derivata** — la
rigenera `build_gal_evalset.py` dal libro, che invece è versionato — quindi manca
da ogni clone finché non la costruisci. Il test lo verifica con
`git check-ignore`, non col filesystem.

### 10. `data/processed/` è vuota e nessuno la nomina

**Vedi** una directory che nessuna riga di codice usa.

**È un segnaposto dichiarato**: è la casa prevista delle unità chunkate.
Documentata in `data/MANIFEST.md`. Non è un residuo da cancellare, ma finché
nulla la scrive non è nemmeno uno stadio.

*Questa voce diceva «quando il chunking esisterà».* Il chunking esiste da D56 —
tre strategie, e RQ1 ha girato — e la directory è ancora vuota, il che ora è una
scelta e non un'attesa: il runner ricostruisce i chunk in memoria a ogni run,
perché sono deterministici dato il config, e persisterli sarebbe una cache la cui
obsolescenza è un modo nuovo di sbagliare un numero. Resta vuota finché qualcosa
non ha una ragione di scriverci.

---

### 11. Un terzo dei chunk a budget 2.048 e' quasi vuoto

Misurato il 2026-09-14 mentre si chiudeva P9 (D102): a budget 2.048 il **31%**
dei chunk della taglia fissa e il 34% di `unit_overflow` stanno **sotto i 20
token**, e il 5% e' sotto i 12 caratteri. La mediana e' 1.060 caratteri, non
2.048.

**Non e' il chunker che sbaglia, e' D54.** Dal 2026-09-08 i chunk si costruiscono
*dentro le regioni indicizzabili*: le soluzioni svolte escono dall'indice (D45) e
quello che resta fra una soluzione e l'altra e' spesso un frammento di poche
decine di caratteri. Un frammento corto e' una regione corta, non un taglio
sbagliato.

**E non tocca nessuna cifra**, il che e' la parte da verificare prima di
allarmarsi. Sulle corse a valle del 2026-09-13, su **5.302 chunk consegnati al
modello, zero** erano sotto i 50 caratteri: quei frammenti non somigliano a
niente, quindi non risalgono mai fra i primi venti. L'unico numero che gonfiano
e' `chunks_indexed`, che a 2.048 conta 535 voci di cui 166 inerti.

Quello che si puo' legittimamente proporre e' una lunghezza minima sotto cui un
chunk non entra nell'indice. Sarebbe una **decisione**, non una correzione:
cambierebbe `chunks_indexed` in ogni tabella di RQ1 e va discussa con l'autore,
non applicata.

### Come distinguere, in generale

Se stai per correggere qualcosa in questo repository, chiediti **quale delle due
domande** stai rispondendo:

- «questo codice fa quello che dice di fare?» → se no, è un bug, correggilo;
- «questo codice dovrebbe fare un'altra cosa?» → è una **decisione**, e non è
  tua. Segnalala.

Il segnale più affidabile: se il tuo fix **cambia un numero che finisce nella
tesi**, non è un fix. Un bug corretto cambia un numero perché quello vecchio era
falso; una decisione cambiata lo cambia perché hai cambiato la domanda.

E se il commento sul posto non basta a farti capire da che parte sta,
quello è un difetto della documentazione: **segnalalo come tale**, invece di
decidere tu.

**Enforced in** `tests/test_deliberate_gates.py`, che esige che ogni cancello
esplicito del codice sia nominato al §8 qui sopra.

## D45. No worked solution enters the retrieval index

**Decided.** The GAL exercise book is both the corpus the system retrieves from
and the source of the 312 evaluation items. Its authored solutions therefore sit
in the index, a few hundred characters from the problem they answer, and are the
nearest neighbour any sane retriever returns for that problem. An item solved
under those conditions does not distinguish *the system solved the exercise*
from *the system found the answer and restated it*.

Units carrying `StructuralRole.WORKED_SOLUTION` are excluded from the corpus
that is chunked and indexed. The exclusion is **global and unconditional**, not
per-item: it does not depend on which item is being evaluated, so there is one
index and no query-time filter.

**Why global rather than per-item.** Excluding only the item's own solution
leaks: a sub-question's answer is routinely restated inside its siblings'
solutions ("per il punto precedente..."), which live in the same problem group.
Excluding the whole group closes that and leaves a second hole --- a
near-duplicate exercise elsewhere in the book is a template for the one being
asked, and no group-level rule reaches it. Global exclusion closes both, needs
no chunk-to-item provenance, and is the only version of this rule that can be
stated in one sentence and checked in one place.

**What is *not* excluded**, and why the distinction is exactly the one D19 drew:

- `PROOF` --- the theory book's proofs of its own theorems. A proof is the
  material the system is supposed to reason from. In the exercise book `proof`
  maps to `WORKED_SOLUTION` and in the theory book to `PROOF`, so the two are
  already separated at ingestion and no rule has to guess.
- `EXAMPLE` --- worked examples in the theory book. They answer no evaluation
  item.
- `PROBLEM_STATEMENT` / `EXERCISE` --- the questions. Retrieving a problem
  statement gives the system nothing it was not already handed.

**Cost, and it is real.** The deployed system loses its worked examples, which
are the corpus's most didactically valuable material and bear directly on the
third quality dimension. So the system that is measured is **not** the system a
student would use: the measured configuration is deliberately handicapped to
make the reliability figures mean what they claim. That has to be stated in the
text rather than left implicit, and it forbids reading the RQ3 figures as a
prediction of fielded didactic quality.

**Residual threat, declared not solved.** Two exercises may be the same exercise
with different numbers. Excluding solutions removes the answer but not the
method, which is correct --- the method is what the corpus is for --- and no
measurement here separates "applied the method" from "pattern-matched a very
close template".

**Enforced in** `types.py`. `INDEX_EXCLUDED_ROLES` is the single place the rule
lives, and `tests/test_index_exclusion.py` pins that the exercise book's role
map routes every solution into it.

## D46. What the LLM judge is given, and what it may return

**Decided.** The judge is the instrument for the NOT-verifiable stratum, so what
it sees and what it is allowed to say are measurement decisions, not
implementation details.

**It sees the problem, the solution, and the retrieved evidence.** The problem
statement is *passed in* rather than resolved by the judge: `EvaluationItem`
holds a `ContentRef`, and a validator that re-read it would need a content root
and could read a different item than the one that was solved. `Validator.validate`
therefore takes `problem` and `evidence` explicitly, and a judge handed `problem=None`
says so in its prompt instead of silently judging a derivation without the
question it answers.

Retrieved chunks are **context, not a standard of correctness**: a step that
contradicts the retrieved text may still be sound, and one that echoes it may
still be wrong. The rubric says this to the model in those words, because a
judge that treated retrieval as ground truth would be measuring faithfulness to
whatever the retriever happened to return --- which is RQ1's question, not RQ3's.

**Nothing supplies `evidence` yet, and this entry describes what the judge *may*
see rather than what it has seen.** The judge accepts it and renders it; no
caller passes it, because there is no retriever: `Solution` carries
`retrieved_chunk_ids`, which are identifiers, and nothing resolves them into
`Chunk`s. So every judgement made before the retrieval stage exists is made
without evidence, and a run's reports must not be compared across that boundary
as though one instrument produced them. When the retriever lands, the resolution
step is what closes this, not a change to the judge.

**It does not check arithmetic.** The rubric forbids it. A determinant or an
eigenvalue is certified by the CAS, and a judged opinion about one would land in
the same column as a certification, which D1 exists to prevent.

**The rubric is a versioned artefact** (`eval_sets/judge/rubric.yaml`), not a
string in the code: two runs scored under different wordings are not comparable,
and a wording living in a docstring changes without a version changing. It ships
`provenance: draft` and `load_rubric` refuses it unless the caller passes
`allow_draft=True`. That is accurate rather than cautious --- the criteria were
written for this thesis, adopted from no published protocol and validated
against no human annotation, so a score under them is a score *about them* until
D24's annotation protocol and an agreement study exist. `rubric_version` is
written into every report's provenance.

**A malformed reply abstains; it never guesses.** No JSON, the wrong shape, a
confidence outside [0, 1], two judgements for one step, a step index nobody
asked about, a step missing --- each yields a report whose judgements are all
`None`, with the reason in `rationale`. `StepJudgement.is_sound` is
`bool | None` exactly so "the judge declined" is representable, and D2's rule
(an undecided outcome is never folded into "wrong") applies to this instrument
as it does to the CAS.

**Judge and generator may be the same model, and the fact is recorded.** The
alternative --- refusing such a configuration --- was considered and rejected:
whether a model absolves its own output is a question worth being able to
*measure*, and forbidding the configuration would make it unaskable. So the
model that answered is carried in every report's `ComponentProvenance`, and the
runner builds one `llm_backend` and injects it, so a run cannot name one model
in its manifest while the judge quietly used another.

**Cost.** A judged number is not reproducible the way a CAS number is. There is
no seed that makes a chat completion deterministic in general; what a re-run
reproduces is the configuration, not the output. Reproducibility here means the
recorded `model_id`, `model_version` (the *served* string when the endpoint
reports one, which outranks the config's pin), rubric version and decoding
parameters --- plus, where it matters, a re-run variance reported as its own
number rather than assumed away.

**A solution with no steps is abstained on, not judged.** The model is not even
asked. Returning its verdict let an empty solution come back
`overall_is_sound=True` --- a generator that produced nothing scoring as one
that produced sound work, with no step-level measurement able to contradict it
because there were no steps. The report then carries no `model_id`, because none
answered.

**Nothing may rename the request under the provenance.** `GenerationParams.extra`
reaches server-specific knobs but is refused on `model` and `messages`: a config
that set `extra={"model": ...}` changed the model on the wire while the
provenance record went on naming the configured one, which is a number
attributed to a model that never answered.

**What a judgement cost is recorded.** `ValidationReport` carries `usage` and
`latency_ms`, and both harnesses carry them on into their result rows
(`judge_prompt_tokens`, `judge_completion_tokens`, `judge_latency_ms`). The
backend measured both from the start; the report dropped them, and then the row
dropped them again, so the judge's spend existed in memory and in no file anyone
could read. RQ2 asks what a configuration costs in latency, and a cost that
never reaches an output cannot answer it.

**An unreachable judge costs one item, not the run.** Both harnesses guard the
call and substitute a report whose judgements are all `None`
(`benchmarks.unavailable_judgement`), so a timeout at item 90 of 150 does not
discard the 89 already scored. The reason survives in the row.

**Enforced in** `models/llm_judge.py` (`RubricJudge`, `load_rubric`,
`DraftRubricError`) and `models/chat_backend.py` (`ChatCompletionsBackend`),
with `tests/test_llm_judge.py` pinning that every malformed reply shape
abstains, that a truncated reply is not filed as a malformed one, and that the
config hash follows the rubric's content rather than its path.

## D48. What the generator emits, and what it is never allowed to emit

**Decided.** A solution is produced in two phases: the model writes the steps,
then it is asked, one step at a time, to turn each into a `ClaimEnvelope` the CAS
can certify --- or to say that it cannot. Three rules follow, and each of them is
a measurement decision rather than an implementation choice.

**No claim is ever invented.** A malformed emission, an envelope the schema
rejects, a kind outside the declared subset: each leaves the step with no claim,
and each is counted. `generation/__init__` already required the failure to be
loud; loud here means *counted and reported*, never repaired. A repaired claim
would produce a VERIFIED that nothing backs, which is the failure this thesis
exists to prevent and which nothing downstream could detect. The tally rides in
the solution's provenance, so a run can say how much of its own reasoning never
reached the CAS.

That tally answers a question the record has carried as open since the claim IR
was decided: *what does the model emit reliably?* It could not be asked while no
backend was registered. `scripts/emission_probe.py` asks it against steps whose
correct formalisation is known in advance, and reports **three rates apart** ---
well-formed, right kind, CAS-readable. A valid envelope of the wrong kind
certifies the wrong thing, and a combined rate would hide the worse half.

**Declining is the correct answer for most steps, and the control that proves it.**
A step that recalls a theorem, argues over arbitrary n, or explains a choice of
method asserts no computable quantity; formalising it would mean inventing the
matrices it never named. The probe set therefore carries declined cases as well,
because a model that formalises everything scores perfectly on the formalisable
ones while manufacturing claims for prose, and only those rows catch it.

**The claim kinds are a declared subset, not all 33.** Nine value claims ---
determinant, trace, rank, nullity, dimension, eigenvalues, inverse, matrix
equality, scalar equality --- are what the prompt documents and what
`FORMALISABLE_KINDS` allows. A kind the prompt never explained is a kind the
model is guessing the shape of, so an emission naming one is dropped and counted
separately from a malformed one: the envelope was well formed, it just answered a
question nobody asked. Widening the subset is a decision, because every kind
added is a new way for the emission side to fail and that failure rate is
reported.

**The prompts are versioned artefacts** (`prompts/generation/*.yaml`), gated the
same way as the judge's rubric and for a sharper reason: RQ5 compares models **at
fixed architecture**, and a prompt is part of the architecture. Two models
compared under different wordings are compared at parity of nothing. The content
digest, not the path, enters the config hash.

**Cost, measured.** The final step carries at most one claim, so on an item whose
reference holds several sub-answers the pairing has nothing to go on and
`verify_answer` **ABSTAINS** --- `_pair_claims` returns UNPARSEABLE naming the
undeclared claims. It does not REFUTE: this entry said it did, and the code says
otherwise. The REFUTED branch fires only when a generator declares *some*
sub-answers and leaves one uncovered, which this generator never does. The
correction matters because an abstention is never folded into wrong (D2) while a
refutation is a false negative, and the two would have been read very
differently.

What it costs is coverage, and on U-MATH the figures are these (150 text-only
items, 288 sub-answers, from `verification/reference.py`'s own adapter):

    checkable today                 54 rows   (one sub-answer, reference not opaque)
    lost to an opaque reference     66 items
    lost to several sub-answers     30 items, carrying 117 checkable sub-answers

So the limitation is not the smaller of the two --- those 30 items average more
than five sub-answers each, and lifting it would take the answer-level evidence
from 54 rows to 171. Opacity (D27) is the larger loss by item count and the one
this generator cannot address at all: the reference itself is prose.

**Lifted, and the assumption it rests on was measured first.** Phase B now asks
for a list on the final step, each claim declaring its `sub_answer`, and `solve`
is told how many questions the item asks --- a fact about the question, not the
answer, which the problem text already states. Nothing is paired by position: a
claim that declares nothing is dropped and counted, because moving D34's rejected
assumption from the verifier into the generator would hide it rather than remove
it.

The risk that made this worth measuring is precise: a claim declaring sub-answer
1 where the benchmark's segmentation calls it 2 turns today's abstention into a
false REFUTED --- trading an honest loss of coverage for a wrong number. So three
probe cases carry the expected `ClaimKind` at each index, one of them reversing
the order of another so a model that had learned a fixed position instead of
reading the order would show it. Against this endpoint: **3/3 declared in the
right order, with every sub-answer emitted.** One measurement on three cases is
not a guarantee, and the cases are versioned so it can be re-run when the model
or the prompt changes.

**A sub-answer nobody claims is a gap**, counted apart from a malformed
emission. `verify_answer` REFUTES it, which is the right reading --- the item
asked for something the solution never put in checkable form --- and filing it
under "malformed" would blame the model for a limit of the claim IR.

Every way of claiming nothing reports the same hole. The count was first raised
only on the branch where the model declined, so a reply that arrived truncated or
unparseable said *nought* gaps while all ten sub-answers went unclaimed --- one
observable outcome described two ways, and the smaller number was the wrong one.
A tally that exists to say how much never reached the CAS cannot under-report it.

**A formalisation call that never returns costs a claim, not a solution.** Phase
A raises on failure, because without steps there is nothing to score; phase B
does not, because a step whose call timed out is still a step the judge can
read. A backend error used to propagate out of the generator, so a saturated
endpoint discarded prose that had already been produced **and** made the harness
file it as a *generation* failure --- false twice, and in a way that would have
shown up in results as the model failing to solve. It is counted as
`unreachable`, apart from a malformed emission: nobody was asked, so it says
nothing about how reliably the model fills in the form, and folding the two
together would put the network inside a figure about emission reliability.

**Where the truncation risk sits is worth knowing in advance**: the items that
gain most from a list are the ones with the most sub-answers --- up to ten on
U-MATH --- and they are the ones whose reply is likeliest to exhaust
`max_output_tokens`. That is recorded rather than pre-empted with a larger
ceiling, so the rate can be read before anyone raises it.

**Widening is measured before it is decided, and the two are separate acts.**
The subset was chosen before the GAL evaluation set could be loaded, and the set
turns out to ask mostly about other things: 108 of its 312 items sit on topics
--- lines, planes, conics --- that no emittable kind reaches, so a run today
measures `NO_FORMAL_CLAIM` rather than what the CAS can decide. That is the
subset doing its job, and it is also the moment to widen it.

The obstacle was circular: a probe case may not expect a kind the prompt never
documented (otherwise the miss is the prompt's and is counted as the model's),
so measuring a candidate kind required admitting it first --- the silent opening
D57 warns about. `CANDIDATE_BLOCKS` breaks the circle. A block names kinds the
prompt *can* be asked to document (`Prompt.candidate_kinds`, one section per
block, appended only when a caller names it) and that the probe *can* ask about
(`--candidates`); `FORMALISABLE_KINDS` still decides what a **scored** run may
emit. `PromptedSolutionGenerator.candidate_blocks` is empty everywhere except in
the probe, the emittable set is recorded in the solution's provenance beside the
admitted one, and a block a run did not name has its cases skipped --- so the
baseline stays exactly the measurement it was.

Two properties are pinned rather than intended: a candidate kind is **never**
also an admitted one (a kind in both would be reported as evidence for a
decision already taken), and every block carries **refusal controls of its own**.
The second is the one that would be forgotten: the shipped declined cases all
speak about matrices, so nine geometric kinds arrive with nine new ways to
invent a claim and nothing watching them. A case that names two lines without
giving their coordinates is the shape a model is tempted by.

**Admission remains this entry's decision and a person's to take**: move the
kind into `FORMALISABLE_KINDS` with the probe's figures written beside it. A
kind the model formalises unreliably stays out **as a result**, which is what
distinguishes this from an omission.

**Taken once, on 2026-09-04.** Nine candidates were documented and probed over
40 cases at three repetitions each. Three were admitted --- `PLANE_EQUATION`,
`RELATIVE_POSITION`, `CONIC_CLASSIFICATION` --- each correct on both its cases
in every repetition, including the closed vocabularies (`parallel` excludes
`coincident`; the five conic labels) and both object descriptions. The subset is
nine value claims plus these three, and the prompt's **base** sections document
them: a kind admitted but described only in a candidate block would be emittable
with nobody having given its shape, which is the state this entry exists to
prevent, so the sections that were byte-identical since v2 change here and say
why.

Six stayed out, and each says something different. `CONIC_CANONICAL_FORM` is the
one to watch: it emitted `EQUALITY` *stably*, so a wrong kind rather than a
malformed one --- the case where a claim certifies something other than what the
step asserted. `PARAMETER_VALUES` (D57) declined one case and wavered on the
other, so the forty "per quali valori di h" items still abstain. `LINE_EQUATION`
and `DISTANCE_VALUE` failed on the JSON spelling of numbers, which D58 has since
removed as a failure mode; `POINT_INCIDENCE` and `INTERSECTION` were unstable.
All six were measured again after D58, since their rates had been taken under a
grammar that has changed --- and **five of them came back 2/2 and were admitted
the same day**. `LINE_EQUATION`, `POINT_INCIDENCE`, `INTERSECTION`,
`DISTANCE_VALUE` and `CONIC_CANONICAL_FORM` are in the subset; the geometry
block is empty and gone, and `PARAMETER_VALUES` is the only candidate left.

That second round is the entry's own method turning on its first result. The
rates that had kept those five out were largely measuring the envelope's JSON
conventions and two shapes the block named without showing --- not the model's
ability to formalise. A subset chosen on such a rate would have been narrow for
a reason nobody could have found by reading it, which is why the widening is
required to come from a measurement and the measurement is required to be
re-runnable when anything under it moves.

**What disqualifies a kind is the SHAPE of its failures, not their frequency.**
The criterion this entry started with --- an unstable kind is not admissible ---
was wrong, and applying it would have removed exactly the kinds that cannot do
harm while keeping the one that can. Two failure shapes, and they are not
comparable:

- **The emission produces no claim** --- the model declines, or the envelope is
  refused for a missing or wrapped operand. The step then has no CAS verdict and
  abstains, which D2 forbids reading as wrong. It costs *coverage*, and the cost
  is already reported as the abstention rate.
- **The emission produces a well-formed claim of the wrong kind.** The CAS then
  certifies an assertion the step never made. Measured, not argued: the true
  step "the inverse of diag(2,4) is diag(1/2,1/4)", formalised as
  `MATRIX_EQUALITY` instead of `MATRIX_INVERSE`, comes back **REFUTED** --- a
  false negative inside the reliability figure this thesis exists to defend.

So a kind that declines once in three is admissible and a kind that mislabels
once in three is not, however similar their rates look in a table. Under this
criterion `CONIC_CLASSIFICATION` and `DISTANCE_VALUE` stay (each declines or
malforms on one case in three) and `PARAMETER_VALUES` was admitted in a third
round: it never mislabels, so the ~40 "per quali valori di h" items move from
*always* abstaining to sometimes certified and otherwise abstaining --- weakly
better at every item, at the price of an emission failure rate that this entry
already requires to be reported.

**The alternative was considered and rejected on its own terms.** A fourth
prompt iteration would have addressed neither remaining failure: the model drops
`parameter` and wraps an object in `{"cartesiano": ...}` although both are
documented literally, so repeating them is tuning the instrument against its own
probe set. And filling the missing `parameter` in from the one declared symbol
is precisely the inference D57 refuses.

**Eighteen of thirty-four kinds are now documented in one prompt**, and this
entry's opening reason --- that a prompt cannot describe them all --- is the
thing to watch as the number grows. It is checked rather than assumed: the
admitted set is re-probed after each widening, so a base prompt that got too
long to follow shows up as the *earlier* kinds degrading.

**A fourth round took the last block**, fifteen kinds covering subspaces,
eigen-structure, linear maps and the euclidean product --- the two GAL topics
still reached only by `DIMENSION`. Thirteen were admitted, so the subset is
**31 of 34**: everything the verifier dispatches except `MEMBERSHIP`,
`LINEAR_MAP_MATRIX` and `OTHER`, which has no dispatch and never will be
emittable.

The two held back were held by the *grammar*, not by their rates, and both gaps
were found by watching a model rather than by reading code: `MEMBERSHIP` could
not say "does not belong" (D61) and `LINEAR_MAP_MATRIX` fell back on a
tautological `MATRIX_EQUALITY` that certified nothing (D60). Both are closed
now, and both kinds are re-measured before they enter --- which is the same rule
that governed every other round.

**One kind was not failing at all.** `EIGENVECTORS` "missed" its second case by
emitting `SPANS` of the kernel of `A - 2I`, which the CAS verifies and which is
a second correct formalisation of the same step. The probe case had two right
answers, so its row measured the case rather than the model; the statement was
rewritten. A rate can say which kind is failing --- only the reason column says
whose fault it is.

**A fifth round took the last two.** With D60 and D61 closed, `MEMBERSHIP` and
`LINEAR_MAP_MATRIX` cleared the same bar as everything else --- same protocol,
same threshold, 2/2 stable at three repetitions --- so they entered on it.
Holding them to a stricter standard would have read *our* defect as their
failure, which is the reading the reason column exists to prevent.

**The subset is 33 of 34: every kind the verifier dispatches.** `OTHER` is the
remainder and is not a candidate --- it has no dispatch, so emitting it could
only abstain. What was a gate on emission for eight months is now open as wide
as the checking side, and this entry's remaining force is the *procedure*: a
kind added to `ClaimKind` is a kind outside the subset until a probe says
otherwise.

**A block is emptied by admission, never dropped for tidiness.** With no live
block the tests hold the mechanism against planted ones, the way
`test_package_claims.py` does for the guard that also ran out of live cases.

**What this closes, and what it does not.** The GAL set's five topics all have
emittable kinds now, so a run there measures what the CAS can decide rather than
what the generator can say --- which was the whole reason this widening started.
It does not make the emission side reliable: the rates are what they are, they
are reported, and the abstention they produce is counted rather than folded into
error (D2).

**Two things the run established about the instrument itself**, both worth more
than the rates. The controls held everywhere --- 10/10 declined correctly, zero
invented claims, including the five written for the new territory --- which is
the row that decides whether any other row means anything. And the 7/7 recorded
here in August **did not reproduce at three repetitions**: `inverse-2x2`
alternates `MATRIX_INVERSE` and `MATRIX_EQUALITY`, `nullity-2x2` alternates
declining and formalising. That figure was a single call per case, and a single
call cannot see an unstable verdict. Probe figures are quoted with their
repetition count from here on.

**Enforced in** `generation/prompted.py` (`PromptedSolutionGenerator`,
`FORMALISABLE_KINDS`, `CANDIDATE_BLOCKS`, `Prompt.candidate_kinds`,
`EmissionTally`, `load_prompt`) and `scripts/emission_probe.py`
(`askable_kinds`), with `tests/test_prompted_generator.py` pinning that no
malformed emission of any shape becomes a claim and that a candidate block
widens nothing by itself, and `tests/test_emission_probe.py` pinning that a
candidate case is refused until its block is asked.

---

## D49. Where a verifiability stratum comes from, and what it is read against

**Decided** --- the mechanism, the criterion, and now the values. All three of
`eval_sets/gal/strata.yaml` (2026-09-04), `eval_sets/umath/strata.yaml` and
`eval_sets/ugmath/strata.yaml` (2026-09-05) ship `provenance: author`, are
signed (`validated_by: mario`), and load. Each file's REVIEW-marked entries ---
13<!--verify:gal_confirmed_entries--> in GAL,
7<!--verify:umath_reviewed_entries--> in U-MATH,
21<!--verify:ugmath_reviewed_entries--> in UGMathBench --- were read one
at a time against the criterion below, and each carries `# CONFERMATO` beside
the argument for its call, which is what makes the partition reproducible by a
second reader rather than asserted.

Those three counts were words until 2026-09-09, so `verify_prose.py` could not
see them: it reads digits after a marker, and "thirteen" holds no digit. They
are now marked and probed, and **the claim beside them is checked too** ---
`tests/test_shipped_strata.py::TestEveryReviewedEntryWasConfirmed` fails on a
REVIEW entry with no CONFERMATO within twelve lines. GAL counts confirmations
rather than markers because there the marker is deleted when the call is made,
while the other two keep both; two conventions, and the test says so rather
than reading GAL's zero as an unreviewed file.

**Two rules decide U-MATH's harder cases, beyond the mixed-item rule shared
with UGMathBench (below).** Read off the seven REVIEW entries and applied
throughout:

* a reference that is a **non-existence answer** ("None": no x-intercept, no
  unique solution) is `partially_verifiable`, not fully --- it is a decidable
  claim, but there is no reference *expression* to compare it against, only the
  formalised claim itself;
* a reference that is **one valid answer among many** ("write a rational
  function with these asymptotes") is `partially_verifiable` for the same
  reason equality-against-one-instance can refute a correct answer: what is
  decidable is the property the answer was asked to have, not identity with
  the stored example.

Both apply once ambiguity is resolved by reading, not by a rule over
`answer_type` or `ReferenceKind` --- the derivations `evaluation/strata.py`
already refuses for the reason stated below.

**The stratification is an input, never a property of a generated artefact.**
`evaluation/strata.py` already made it one for the two benchmarks, and the GAL
set now works the same way: `eval_sets/gal/strata.yaml` is keyed by `item_id`,
`scripts/build_gal_evalset.py` reads it through `read_curation` and copies each
value into the item it names. Before this, the only place a GAL stratum could
live was `items.yaml` --- which is generated, so a hand-written value is a value
the next rebuild deletes, and `TestTheShippedDraftIsCurrent` would fail for a
reason unrelated to the source it exists to watch.

**The signature moved with it.** `validated_by` and `validated_on` are read from
the curation file and copied into `items.yaml`, so there is exactly one place a
person signs and the generated file stays wholly generated. `read_curation`
refuses three things, each a way a stratification stops describing the set it
names: an entry naming an item the build does not produce, an unrecognised
stratum value, and **a signed file that stratifies only part of the set** --- a
signature says a person went through the items, so completing the rest with
nulls would forge that statement. Unsigned and partial is permitted: that is a
draft, and the loader refuses the result anyway.

**"With a reference" in §2.7.3 is read against the instrument.** The clause
defining the fully-verifiable stratum says "closed-form value **with a
reference**". Taken literally no GAL item can ever be fully verifiable, because
the set stores no reference answer at all: `gal_harness` never calls
`verify_answer`, and an item is correct when the claims of its final step are
true of the mathematics, checked against the problem's own objects (D15, D36).
That reading would empty the stratum on the one corpus the thesis actually
claims something about, and leave a partition that no longer partitions.

So "reference" is read as *whatever the CAS certifies the answer against*, which
is a stored answer for the benchmarks and the problem itself for GAL. The
consequence is a rule that **inverts between the two files, intentionally**: on
U-MATH "write a rational function with these asymptotes" is partially
verifiable, because the check is equality against one stored answer and many
answers are correct; on GAL "trovare una base di V" is fully verifiable,
because nothing is compared against a stored answer and the CAS is asked
whether the vectors *are* a basis of V. Same criterion, two instruments. Both
file headers state this, because a reader comparing them without it reads one
as a defect.

**A stratification is keyed by whatever the harness scores.** For U-MATH that is
the item; for UGMathBench it is the *variant*, because the run builds solutions
under `f"{item_id}:v{variant}"` and `require_stratum` is called with those ids ---
1,494 keys, not 498. That is not bookkeeping: five UGMathBench items change
`answer_type` between their variants, and one of them changes stratum with it.

**Mixed items take the weaker part**, the direction of D3 and for its reason: an
item half of which can be certified is not a certifiable item. "Dire se f è
diagonalizzabile e in tal caso calcolare P" is partially verifiable, not fully.

**What may not be read off a shape field.** `evaluation/strata.py` rejects
deriving the partition from UGMathBench's `answer_type`, which describes the
shape of the answer rather than what can be certified. The proposal in
`eval_sets/ugmath/strata.yaml` therefore records how far a reading of all 498
statements departs from that field: **23 variants**, of two kinds. Twenty-one
are readings of the question --- twenty whose multiple choice ranges over
arbitrary matrices and spaces rather than the ones in the problem, and one whose
first reference is typed as an expression while the question asks for a letter.
Two are malformed rows the shape field cannot describe at all: a variant whose
only reference is the string "NO SOLUTION", and a variant carrying no answers.

Counting the departures is what distinguishes a reading from a rule; had there
been none, the entry would have to say a rule reproduces it. **The count is
recomputed by `tests/test_shipped_strata.py`, not maintained by hand**, and it
was written here as 21 until that test existed: the two malformed rows had been
recorded as annotations and never added to the total. A wrong figure supporting
a sound claim has nothing to catch it, which is the failure mode this repository
keeps having.

**Enforced in** `scripts/build_gal_evalset.py` (`Curation`, `read_curation`,
`STRATA_FILENAME`), with `tests/test_gal_evalset.py` pinning that a stratum in
the generated file came from the curation file and from nowhere else, and that
a complete but unsigned stratification still leaves the set refused; and in
`tests/test_shipped_strata.py` (`TestSignatureAndProvenanceMoveTogether`),
which pins that a file's signature and its declared provenance move together
across all three files, in both directions. `experiments/rq3_verification/config.yaml`
names all three stratifications now that this is true of all three.

---

## D50. The notational rubric is an artefact, and what it leaves out is part of it

**Decided** --- that the inventory is a versioned, gated artefact, and that a
convention the sources do not keep is *excluded rather than arbitrated*. The
inventory's **contents** are not decided: `eval_sets/notation/rubric.yaml` ships
`provenance: draft` and `load_notation_rubric` refuses it unless the caller says
it accepts a draft.

**Why it is an artefact and not a list in code.** The rubric version travels on
every score (`AlignmentScore.rubric_version`), the same rule D16 gave the
verifier's budgets and D37 the attribution cues: a criterion living in library
code becomes a hidden constant inside every number it produced, and changing
what a convention *says* silently changes every score already taken under it.

**The caveat that must travel with any figure.** D25 says the inventory comes
from the *course notes*. There are none in this repository, so the nine
conventions were measured from the two GAL books --- and `alignment.py` had
already named the consequence: a rubric derived from the corpus turns the metric
into a measurement of the textbooks. Shipping it anyway is the D26 trade, made
knowingly: a declared draft that can be scored under an explicit caveat is worth
more than an absence, *provided nothing can score against it silently*. The
gate is what makes that proviso hold.

**What the exclusions are for.** D25 restricts the rubric to conventions the
material applies consistently, which only means something if the excluded ones
are visible. Six are, each with the counts that removed it. The determinant
decides the shape of the rule: one book writes it with vertical bars 428 times
and as `det` 69 times, both in heavy use. Picking a winner would invent a
convention and then score students' notation against the invention. So the
determinant is **not** a conformity criterion, and a later reader can see that
this was measured rather than overlooked.

**Two LaTeX spellings of one symbol are not a disagreement.** `\perp` and `\bot`
render the same character; so do `\func{Im}` and a bare `Im`. The metric codes
what a solution *writes*, not how a source encoded it. Counting encodings would
have excluded two conventions the sources in fact keep.

**The metric stays unimplemented, and now for the right reason.**
`notational_conformity` still raises. What it waits on is no longer the rubric
but the *coding*: the metric is human-coded (§2.9.2), so a score is a coder's
mark against a rubric version, and the protocol it would be produced under
(`docs/ANNOTATION-PROTOCOL.md`, D24) still carries two open sample sizes.

**Enforced in** `evaluation/notation.py` (`NotationRubric`, `NotationProvenance`,
`load_notation_rubric`, `DraftRubricError`) and `eval_sets/notation/rubric.yaml`,
with `tests/test_notation_rubric.py` pinning the draft gate, the refusal of an
unsigned `instructor` provenance, and that the exclusions are carried rather
than dropped.

---

## D51. A run names the evaluation sets it scored, and the field is plural

**Decided.** `evaluation.eval_sets` holds identifiers resolved by
`evaluation/eval_sets.py` against `eval_sets/<id>/eval_set.yaml`. It replaces a
singular `eval_set` that held `TODO_EVAL_SET_ID` in all six experiment configs.

**Why a placeholder here was worse than an empty field.** `manifest.py`
snapshots the *whole resolved config*, not just its hash --- deliberately, so a
reader can see what a run was, not merely that two runs differed. Nothing
validated this field, so `TODO_EVAL_SET_ID` would have been recorded as the
answer to "which material produced this number", in the artefact the thesis
cites, indistinguishable from a real identifier. The validator now refuses an
unfilled slot by *shape*, and deliberately does **not** check resolvability:
unit tests name sets that exist on no disk, and a schema that depended on a
checkout's contents would fail for reasons unrelated to the config.

**Why plural.** RQ3 scores U-MATH, UGMathBench **and** the GAL set, and reports
them apart --- D1 forbids a figure spanning instruments, and D36 spells out that
"correct" means a different thing on the GAL set, which stores no reference
answer. A singular field made the manifest name one of the three as though it
were the material. This was found while filling the placeholder in, not before:
the field had never been exercised, which is how it stayed wrong.

**What the metadata carries, and what it deliberately does not.** An identifier,
a description, the **scored unit**, the number of scored units, the source
`document_id`s and the stratification path.

- The **scored unit** is declared because it is the denominator of every rate
  taken over the set, and the two benchmarks differ: U-MATH scores one row per
  item, UGMathBench one per *variant*, three per item. This repository has
  already keyed that wrongly once (D49).
- **No checksum is repeated.** Sources are named by their `document_id` in
  `data/MANIFEST.md`, which is the single place a digest lives and the only one
  `scripts/verify_manifest.py` checks. Copying one here would create a second
  authority that can drift --- the exact failure the manifest exists to prevent,
  reintroduced one level up.
- **No signature.** The stratification files carry that (D49) and their loaders
  refuse an unsigned one. An eval-set metadata file is identification, not
  curation; a second signature would put two half-answers where one whole one
  belongs.

**Enforced in** `evaluation/eval_sets.py` (`EvalSetMetadata`, `ScoredUnit`,
`load_eval_set`, `load_eval_sets`, `UnknownEvalSetError`) and
`config.py` (`looks_like_placeholder`, `EvaluationConfig`), with
`tests/test_eval_set_metadata.py` pinning that no shipped config carries a
placeholder, that RQ3 names all three sets, that each set's declared count
matches its stratification, and that every source resolves to a document
`data/MANIFEST.md` declares.

---

## D52. The index is an exhaustive comparison, not an approximate one

**Decided.** Dense retrieval scores every indexed vector against the query. No
FAISS, no HNSW, no IVF.

**The reason is validity, not cost.** An approximate index carries a parameter
--- `nprobe`, `efSearch`, the number of lists --- that changes *which* chunks
come back for a fixed query over fixed vectors. Which chunks come back is RQ1's
dependent variable, so that parameter would sit inside the measurement and be
confounded with the chunking strategy under test. A linear scan has no such
parameter: given the vectors, the ranking is a function of the query alone.

**What exactness buys beyond neutrality**: the ranking is reproducible without a
second seed, and ties are then the only source of non-determinism --- which is
why they are broken by chunk id rather than left to `np.argsort`, whose sort is
not stable. Without that, two runs of one configuration return different chunks
and RQ1 measures numpy's pivots.

**Cost, so nobody assumes exactness was expensive.** After D45 removes the
worked solutions the exercise book leaves roughly 391k indexable characters ---
about 490 chunks at `chunk_size=1000, overlap=200`, and about 1,900 at 256/50.
`docs/DA-DECIDERE.md` carried "~1,000--2,000 chunks" for this argument and that
figure was wrong at the default size; it was the ninth hand-written number in
this repository to be so. The argument never depended on it: a linear scan stays
in milliseconds at any corpus this thesis will index, and it is the parameter,
not the arithmetic, that ruled ANN out. **Reopen only** for a corpus two orders
of magnitude larger, which the GAL sources are not.

**Nothing is persisted.** The index lives for the life of the retriever, which
is a stated limit rather than an omission: vectors are corpus-derived and
`write_text_guarded` is text-only, so a `.npz` store must make its own
`assert_not_versioned(path, reason="embedding vectors derived from corpus
text")` call. That sentence is here so whoever adds persistence finds it rather
than the hole.

**Enforced in** `retrieval/exact_index.py` (`ExactNumpyRetriever`,
`IndexNotBuiltError`, `ArrayBackendMissingError`), with
`tests/test_retrieval_index.py` pinning tie determinism, the duplicate-id
refusal that names `precision_at_k`, the zero-vector refusal, and the closed
filter vocabulary.

## D53. Embeddings are local, pinned, optional --- and they report what they cut

**Decided.** Sentence embeddings come from a multilingual checkpoint run
locally, pinned by revision, behind an optional extra.

**Local over an API**, on three grounds. The corpus is Italian, so the model is
multilingual either way. RQ1 re-embeds the whole corpus once per (chunking x
model) cell, so per-call pricing scales with the experimental design rather than
with the corpus. And a pinned local checkpoint returns the same vectors in six
months, whereas a provider may deprecate a model mid-experiment --- which is the
column that decided it.

**The price, stated rather than minimised**: torch is heavy. So it is an extra
and every import of it is lazy. The package imports, both registry kinds
resolve, and the suite passes with it absent. The laziness is not tidiness: the
registry swallows `ImportError` while importing implementations, so a
module-scope import would report a missing extra as "unknown embedding_model
kind" --- an error about configuration for a problem about installation.

**`revision` is required and a branch name is refused.** A moving reference is
not a pin, and the same configuration would then mean two different models. A
revision is a sha read off a downloaded snapshot; one written without having
fetched the model would be a fabricated number in a versioned file.

**The prefixes have no default.** The E5 family is trained with `"query: "` /
`"passage: "` and degrades materially and *silently* without them; other
families want empty strings. A default would make one family's convention the
silent behaviour for every model.

**The defect this decision exists to prevent.** A sentence-transformer truncates
at `max_seq_length` **without saying so**. This corpus is notation-dense
Italian, where a display matrix costs many tokens and few characters, so a large
`chunk_size` arm of RQ1 may exceed the limit while a small one does not. The
sweep would then measure how much of each chunk was discarded and report it as a
finding about chunking. `EmbeddingOutput` therefore carries `n_truncated` and
`max_input_tokens` --- counted, not raised on, because truncation is a real
property of the pair (chunk size, model) and RQ1 wants it reported rather than
made unrunnable. `None` means the backend cannot say, and is not zero (D7).

**And the risk was measured before a model was chosen, which is what chose it.**
This corpus runs about **0.44 tokens per character**, so over the severance
grid the share of chunks exceeding a 512-token limit is:

| chunk_size | over 512 tokens |
|---|---|
| 256 | 0.0% |
| 512 | 0.0% |
| 1,024 | 11.7% |
| 2,048 | **98.1%** |
| 4,096 | **100.0%** |

The truncation is therefore **asymmetric across RQ1's arms** --- absent in the
small ones, near-total in the large ones --- which is precisely the confound
above, and it would have been invisible. So the model is **`BAAI/bge-m3`**,
which reads 8,192 tokens; the longest chunk this corpus produces at any grid
size is 2,128 tokens, so nothing is cut anywhere. It is multilingual, and the
corpus is Italian. Its prefixes are **empty**, stated rather than omitted: the
model card is explicit that bge-m3 needs no instruction, unlike the E5 family
whose convention a default would have silently applied.

Pinned at revision `5617a9f61b028005a4858fdac845db406aefb181`, the snapshot
actually fetched on 2026-08-30, and `sentence-transformers` is pinned exactly in
the extra --- the condition the `pyproject` note set ("pin it on the machine that
first downloads a model") is now met.

**Enforced in** `retrieval/embeddings.py` (`SentenceTransformerEmbedder`,
`EmbeddingBackendMissingError`), `protocols.py` (`EmbeddingOutput`) and
`pyproject.toml`'s `retrieval` extra, with `tests/test_embedding_backends.py`
pinning that the module imports with the backend blocked and that a branch name
is refused. D32's scripted stub gains an embedder for the same reason it has a
generator: the whole path must be exercisable without a model.

## D54. A chunk records the roles it contains, so D45 can be enforced at all

**Decided.** `Chunk.contained_units` carries `ContainedUnit(unit_id, role)`
rather than bare ids, and D45's exclusion is applied by
`retrieval/index_policy.py`.

**What was wrong.** D45 says worked solutions never enter the retrieval index,
and **no code applied it** --- the constant sat in `types.py` with a test
asserting its contents and nothing reading it. It could not be applied: a
`Retriever` receives chunks, not units, and a chunk carried roles only for the
units it *cut*. So a chunk lying inside a solution was detectable and a chunk
that swallowed one whole was not, which is the commoner shape at any realistic
chunk size. The rule was checkable in one direction and unenforceable in the
other.

**Why now was the cheapest moment**: no chunk had been indexed, no result
existed, and no number depended on `Chunk`'s shape. `classify_units` already had
the unit's role in hand at the line where it appended the bare id.

**The exclusion is a measurement.** Dropping a chunk that merely clips a
solution also discards the legitimate text beside it, and a wide window straddles
more solution boundaries than a narrow one --- so the cost differs *per RQ1 arm*
and must be reported per arm or the chunking comparison is confounded by the
exclusion rule. On the exercise book it is not marginal: worked solutions are
**59.3%** of the characters inside units.

**Implemented as exclude-first on 2026-08-30, and the rest of this section is
the evidence that forced it.** `chunking.regions.indexable_regions` computes the
spans holding no worked solution, `Chunker.chunk` takes them as `regions`, and
`retrieval/index_policy.indexable_chunks` is now a **detector** rather than the
enforcement point: it should drop nothing, and a non-zero count means a caller
chunked the whole stream. Measured after the change: 0 chunks dropped and
**100.0% of judged units reachable at every arm**, against 100/90.4/63.5/38.3%
before.

**The rejected alternative is now required, and the report is what said so.**
Chunking the *complement regions* --- splitting the character stream at solution
boundaries and chunking each region separately --- was rejected as needing a
`Chunker` protocol change mid-RQ1, with the stated condition: "if
`characters_excluded` turns out large in practice, that trade changes, and
`IndexExclusionReport` is what would say so."

It said so on 2026-08-30, on the first real retrieval run. The conservative rule
--- drop whole any chunk *touching* a solution --- removes the judged material
**differentially by arm**:

| chunk_size | chunks dropped | relevant units still reachable |
|---|---|---|
| 256 | 64.5% | **100.0%** |
| 512 | 70.7% | 90.4% |
| 1,024 | 79.5% | 63.5% |
| 2,048 | 90.8% | **38.3%** |

So the *ceiling* on unit recall is 1.00, 0.90, 0.64 and 0.38 across the arms,
before any retriever runs. RQ1 would find that large chunks retrieve
catastrophically worse and the finding would be **entirely an artefact of this
exclusion rule**. On the run that exposed it --- `chunk_size=1000`, `bge-m3` ---
37 of 287 judged items had a ceiling of exactly zero: not one relevant unit
survived in any indexable chunk.

The cause is structural rather than incidental. Worked solutions are interleaved
with the theory recalls throughout the book, so at larger windows almost every
chunk straddles a boundary and is dropped whole --- taking the theorem beside the
solution with it. **No figure from the current arrangement may be reported**, and
the region-wise chunker is the fix rather than an improvement.

The measurement is kept here rather than only in a results file because it is
the evidence that reopened a decision, and because a later reader meeting
"unit recall 0.089" without it would take it for a property of the retriever.

**Residual, declared.** This is a rule about roles the *extractor* assigned.
`PassthroughExtractor` labels everything `UNKNOWN`, so a corpus ingested through
it has nothing to exclude and the check passes vacuously --- the same hole
`experiments/rq1_chunking/config.yaml` already declares about that extractor.

**Enforced in** `types.py` (`ContainedUnit`, `INDEX_EXCLUDED_ROLES`),
`chunking/boundaries.py` (`classify_units`) and `retrieval/index_policy.py`
(`indexable_chunks`, `IndexExclusionReport`, `ExcludedRoleInIndexError`), with
`tests/test_index_exclusion.py` and `tests/test_retrieval_index.py` pinning that
a chunk *containing* a solution is caught --- the case that was impossible before.

## D55. Relevance judgements are the book author's citations, keyed on units

**Decided** --- the operationalisation and the key. The judgements themselves are
generated, not curated, and need no signature: the judging was done by the
book's author.

**What a judgement means.** The exercise book's solutions cite named results by
`\ref` --- the author stating which theorem or definition that solution uses ---
and those results are what a retriever ought to surface. **It is a proxy for
relevance, not relevance**, and that must travel with every figure: a result the
author used without labelling is absent, so recall measured here is recall
against the author's citations. What makes the proxy worth having is that it is
the author's own statement rather than our inference, and that it is versioned.

**Keyed on `unit_id`, never `chunk_id`.** A chunk id embeds `chunk_size` and
`overlap`, so a judgement written for one arm is meaningless in the others ---
and comparing arms is the whole of RQ1. Units come from extraction and are
identical in every arm.

**Coverage, measured**: 231 of 385 cited labels name a result; **287 of 312
items** carry at least one; 230 distinct relevant units. Zero judged units carry
a D45-excluded role, and the builder refuses to write if that changes: named
results live in the theory recalls, so what the index excludes and what the
judgements point at do not overlap.

**The 25 unjudged items are excluded from the sample, never scored**, and the
three reasons are reported apart because they are different findings: 5 have no
solution, 11 cite nothing at all, 9 cite only equation handles or other
exercises. **None is evidence that nothing is relevant** --- a solution can use a
theorem without citing it. Enforcement matters here: `recall_at_k` and
`ndcg_at_k` return `None` for an item with no relevant document, but
`precision_at_k` returns `0.0`, so twenty-five unjudged items dragged into a mean
would measure the author's citation habits while looking like a property of the
retriever. The exclusion is also **not uniform** --- 10 of the 25 are in
`spazi_vettoriali_ed_euclidei` --- which is a threat to validity, reported per
topic.

**Grading, and the confound it creates.** A relevant unit is almost always
longer than a chunk (median 666 characters, max 2,918; at `chunk_size=256`, 249
of 260 exceed one chunk), so relevance cannot mean containment --- that would
empty the judged sample in exactly the small-chunk arms. A chunk holding the
unit whole scores 1.0 and a chunk cutting it scores `retained_fraction`, a
quantity the chunker already measures rather than a threshold anybody chose.

That splits one unit across several relevant chunks, and `recall_at_k` counts
every positive grade as one relevant document --- so chunk-level recall@k falls
as chunk size falls, with no change in retrieval quality. Measured on this
corpus: 6.8, 10.0 and 16.8 relevant chunks per item at 1000, 512 and 256, against
**3.3 relevant units throughout**. `unit_recall_at_k` is therefore the primary
figure, counting a unit recalled when any retrieved chunk overlaps it; nDCG is
safe because it normalises by the ideal. Chunk-level recall is reported beside
them with the confound named, never alone.

**Enforced in** `scripts/build_gal_relevance.py`, `evaluation/relevance.py`
(`load_relevance`, `project_to_chunks`, `unit_recall_at_k`,
`summarise_retrieval`, `RetrievalSummary`) and `eval_sets/gal/relevance.yaml`,
with `tests/test_relevance.py` pinning that scoring an unjudged item is refused,
that `None` is dropped from a mean and counted, and that unit recall does not
move when fragmentation does.

---

## D56. RQ1's treatment is three arms, each one rule from the last, and one rule cannot fire on the exercise book

**Decided** --- which structure-aware strategies RQ1 compares against the
fixed-size baseline, and on what evidence.

**Nothing had chosen one.** Chapter 2 names three candidates from the literature
--- Paragraph Group Chunking, SCAN's layout-based semantic chunks, Yang's
LLM-prompted structure preservation --- and adopts none, because the strongest
studies disagree on the default and use non-comparable metrics, so the question
"must be treated as empirically open". `scripts/corpus_stats.py` closed with the
same instruction: *"Nothing here chooses a strategy. That is the next step, and a
decision to be recorded as one."* This is that record. The candidates are
declined for one shared reason --- each is defined against a layout or an LLM
prompt, and these two books arrive as authored LaTeX whose structure is
*declared*, so recovering it heuristically would discard the one advantage this
corpus has (§3.1).

**Arm A, `unit_atomic`.** Cut on unit boundaries; merge whole consecutive units
up to a budget; window by character count *inside* any single unit longer than
the budget. The fallback is not a concession: more than a third of the theory
book reaches a chunker as undifferentiated prose, and a strategy unable to cut
prose would emit one chunk per chapter.

**Arm B, `unit_couples`.** Arm A plus one rule --- do not cut between the members
of an adjacent `DIDACTIC_PAIRS` couple, up to `couple_ceiling`. One rule, so the
difference between the arms is attributable to that rule rather than to two
segmentation philosophies. The evidence that it is worth an arm is
`corpus_stats.py`'s own: 45.1% of the theory book's theorems are immediately
followed by a proof, and such a couple runs a median of
**750**<!--verify:theory_couples_theorem_proof_median--> and a maximum of
3,039<!--verify:theory_couples_widest--> characters --- bounded, and therefore
preservable.

The 750 is theorem->proof specifically. This entry first said 1,038, which is
the median over **all** 30 of the book's couples --- theorem->proof plus the
seven definition->example --- attached to a sentence about theorem->proof alone.
Ninth hand-written number in this repository to be wrong, and it survived
because it supported the same conclusion: both figures are comfortably inside a
2,000 ceiling, so nothing downstream contradicted it.

**Arm C, `unit_overflow`** --- added 2026-09-08, and this entry said "two arms"
until it was. Arm A plus a different single rule: rather than sever the unit that
nearly fits, take it and overflow the budget by at most `overflow_allowance`
characters. It is a **third packing policy, not a third chunker**, and it is
honest about that: boundaries still fall only on unit edges.

It exists because arms A and B stop *before* overflowing, which fills the budget
to about half and lets them compete with the baseline on less text than the
baseline is given. D75 has the argument and the price; what belongs here is that
D56 justified exactly two arms one rule apart, and that sentence stopped being
true when the third landed. Rewriting it was part of D75 rather than a follow-up:
leaving it standing while the code contradicted it is the drift
`tests/test_decisions_consistency.py` exists to catch.

**The allowance is measured, not chosen**, by `scripts/rq1_overflow_evidence.py`,
which walks the same packing decision the chunker makes. An overflow can never
exceed the budget --- a unit longer than it is windowed before the rule is
consulted --- so the parameter is a fraction of the budget with a natural ceiling
at 1.0. Over the units arms A and B drop, an allowance of 10% of the budget
recovers 22--41% of them across the sweep, 25% recovers 51--70%, 50% recovers
85--93%. The arm takes **25%**, and the reason is not the recovery rate: at 50%
its chunks run to 1.5x the baseline's and it could come out ahead simply by being
handed more text, which is the confound the arm exists to remove, reintroduced
through its own parameter. 25% bounds every chunk at 1.25x.

**One class, three names.** `chunking/unit_aware.py`, with `preserve_couples` and
`overflow_allowance` selecting `strategy_name`. Three classes would be three sets
of boundary bookkeeping that could drift, which is what
`chunking/boundaries.py` exists to prevent. `overflow_allowance=0` is arm A
**byte for byte**, and a test pins that: a fourth arm that silently moved the
three it is compared against would be the same defect as the swept `overlap`
rebuilding the no-overlap control as the baseline.

**Adjacency is text order, never a relation.** D11 refuses to infer `PROOF_OF`
from adjacency, and declining to cut between two units claims only that they sit
next to each other. The pairing is `chunking/couples.py`, shared with the
statistic that measured it, so the strategy and the number describing it cannot
disagree about what a couple is; `DIDACTIC_PAIRS` moved into `types.py` for the
same reason.

**The finding that limits arm B, and it is a finding.** Every one of the
exercise book's 141<!--verify:exercise_couples_total--> adjacent couples has a
`worked_solution` as its consequent
--- 74 theorem->solution, 67 problem->solution --- and D45 removes every worked
solution from the index *before* chunking. **0**<!--verify:exercise_couples_indexable-->
couples survive there --- zero, and the zero is the finding --- so on
the exercise book the two arms are identical by construction. Three consequences,
all deliberate:

- a couple is protected only when it lies wholly inside one indexable region.
  Protecting a surviving head whose consequent is not in the index preserves
  nothing while widening this arm's chunks, and that would surface as a chunking
  effect while being one of D45's;
- the **theory book is indexed too**, because it is the only place the rule fires
  (30<!--verify:theory_couples_total--> couples, all surviving). It carries no
  relevance judgement, so it enters as
  distractors --- the arms are still comparable, since the corpus is identical
  across them, but arm B can move a retrieval figure only by reranking
  distractors. **The retrieval comparison between A and B is therefore weak by
  construction on this evaluation set**, and the honest report of it says so
  rather than presenting a near-null difference as a result.

  **Measured, and the budget qualifies it** (sweep of 2026-09-08, runs
  `cece10348619` and `f24181e942cf`). At 256, 512 and 1,024 characters the two
  arms are identical at all six cut-offs, to four decimals. At **2,048 they
  separate** on three of the six --- 0.0679 against 0.0668 at k=5, 0.4607
  against 0.4599 at k=50, and arm B *behind* at k=20 --- because a wider budget
  reaches more of the theory book's surviving couples. So "identical by
  construction" is true up to 1,024 and becomes "different by a hair, in both
  directions, on distractor reranking" at 2,048. Neither is a result about
  didactic couples; both say the same thing about the evaluation set;
- `tests/test_chunk_unit_aware.py` pins both halves: that no couple survives D45
  on the exercise book *and* that the arms are byte-identical there, and that on
  the theory book arm B severs strictly fewer.

**A second reason the arms coincide, independent of the first.** The rule needs a
budget wide enough for the units themselves to fit. Measured on the theory book
at `couple_ceiling: 2000`: arm B keeps 20 of 30 couples whole at a budget of
1,024 and 12 of 30 at 512, but **0 of 30 at 256**, exactly as arm A does --- at
that budget nearly every theorem already overruns the window, so it goes to the
fixed-size fallback and the couple is cut before the rule can express itself.
Couple preservation is therefore available only above a budget threshold, and an
RQ1 grid that included small budgets would average a rule that fired with one
that could not. Reported per budget, never pooled. Without the first, the comparison
  would print two equal columns that read as "preserving couples does not help"
  when nothing had been measured.

**A prerequisite that would have invalidated every number.**
`experiments/rq1_chunking/config.yaml` declared `extractor: passthrough`, whose
own comment said no RQ1 number may be produced through it: it assigns UNKNOWN at
confidence 0.0 to everything, so a structure-aware arm would have had no
structure and D45's exclusion would have passed vacuously. All three arms now
declare `kind: latex` and name their role map (`LatexExtractor.role_map_name`),
which is document-specific and determines every role.

**Budgets are characters, in both arms**, exactly as the baseline measures its
window and for the same reason: the embedding model is an RQ1 variable, so a
token budget would couple each arm to its own tokeniser. `size_unit="tokens"` is
accepted and refused, naming P9. `overlap` applies **only inside the fixed-size
fallback** --- the one place this strategy cuts arbitrarily --- and is set to the
baseline's ratio, or the arms would differ in overlap on exactly the text where
they behave identically.

**What the arms actually measured, and the three controls it took.** The first
comparison said the baseline beats `unit_atomic` by roughly six to one on unit
recall. Three things could have produced that without any of it being about
chunking, and each was measured rather than argued away:

- **retrieved volume.** At a fixed cut-off the text handed to the reader scales
  with the chunk budget, and the structure-aware arms emit shorter chunks
  (median 604 characters against 916 at the same nominal 1,024). `--ks` scores
  several cut-offs from one index build so the arms can be read at matched
  characters retrieved. The gap survives: 0.069 against 0.011 at roughly 4,200
  characters, narrowing to 0.383 against 0.290 at roughly 42,000.
- **redundancy.** The baseline carried 20% overlap; the structure-aware arms
  carry it only inside their prose fallback, since between two units there is no
  arbitrary cut to soften. So the arms differed in redundancy nearly everywhere
  --- 16.6% against 0% on identical indexable text --- and redundancy raises
  recall on its own. `experiments/rq1_chunking/fixed_no_overlap.yaml` is the
  control, differing from the baseline in `overlap` and in nothing else (a test
  asserts exactly that set). **Overlap is not the driver**: removing it moves the
  baseline by less than the spacing between cut-offs and in no consistent
  direction (0.070 against 0.069 at k=5, 0.402 against 0.383 at k=50), and the
  gap to `unit_atomic` survives intact.
- **the ceiling.** 1.000 in every cell, with D45 dropping no chunk anywhere, so
  no arm was scored against a smaller denominator than another.

**The one limit left was the packing, and it has now been measured too.** The
greedy packer stops before overshooting the budget, so it fills it to about half
--- 54%, 51%, 49%, 46%, 42%, 37% across budgets from 1,024 to 3,000, on both
books, so the fill is the policy and not an edge case. That left open whether
arm A loses because it *underfills* or because of *where it cuts*, and the two
have different consequences: a packing rule to fix, or a finding about
structure-aware chunking. `experiments/rq1_chunking/unit_atomic_matched_fill.yaml`
is arm A at a budget of 1,400, where its mean chunk is 720 characters against the
baseline's 711 --- it differs from arm A in the budget and nothing else.

**Both causes are real and neither alone accounts for the gap.** The share of the
fixed-to-atomic gap the fill control recovers, per cut-off:

| k | fixed | unit_atomic | fill-matched | share recovered |
|---|---|---|---|---|
| 3 | 0.0480 | 0.0003 | 0.0148 | 30% |
| 5 | 0.0717 | 0.0125 | 0.0347 | 37% |
| 10 | 0.1224 | 0.0367 | 0.0714 | 40% |
| 20 | 0.1851 | 0.1061 | 0.1520 | 58% |
| 50 | 0.3753 | 0.2889 | 0.3373 | 56% |

Every share is an **upper bound**, because the fill-matched arm retrieves rather
more text at each cut-off than the baseline does (4,546 against 4,322 characters
at k=5, 49,255 against 44,110 at k=50), so the comparison at equal k is tilted in
its favour. Read against volume rather than against k, the fixed-size baseline
still roughly doubles it.

So the honest decomposition is: **between a third and a half of the gap is the
packing policy, and the remainder is where the strategy cuts.** The first half is
an implementation to improve --- a rule allowing bounded overshoot is the obvious
candidate, and it is not built here because it is a third arm and the deadline is
October 2026. The second half is the finding, and it survives the harsher
reading too: the baseline at budget 512 (median 512, roughly 2,600 characters at
k=5) still beats `unit_atomic` at budget 1,024, so it wins with both shorter
chunks and less text.

**No figure here is reportable as an absolute.** Unit recall tops out at 0.069
against a ceiling of 1.000, and the leading suspect is not the chunker but the
query: the raw problem statement is passed whole, truncated at 1,500 characters,
and nobody chose that (`DA-DECIDERE.md` §2). The arms are comparable to each
other under any choice; their level is not interpretable until one is made.

**Six defects found in the audit that followed, and what each would have
cost.** They are listed because the pattern is the point: five of the six are one
failure --- a parameter or a guard that is *stated* somewhere and not *enforced*
where it acts.

- **the sweep did not move `couple_ceiling` with the budget.** Above 2,000 the
  constructor refused a ceiling below the budget and the sweep died after the
  extraction; below it the rule's reach moved silently, 7.8x the budget at 256
  against 2x at 1,024, so the arm was not the same arm across the sweep. Every
  budget-relative parameter now scales by the ratio the config declares.
- **that rescaling also fixed the no-overlap control one path further along.**
  The sweep imposed `size // 5`, which happened to equal the baseline's declared
  ratio --- and would have handed the zero-overlap control a fifth of its budget
  back, rebuilding it as the arm it exists to be compared against.
- **`_protected` merged couple spans, then dropped any union wider than the
  ceiling.** Consecutive couples *touch*, so a chain became one span and every
  member lost protection; and where the merge survived, the position between two
  couples --- the best cut available --- read as splitting one. Both were latent
  on this corpus (re-chunking both books moved no boundary), and what keeps the
  exercise book from triggering them is D45 removing its couples, not the rule.
- **the manifest did not record the chunker**, which is this experiment's
  independent variable. The retriever's provenance carries the embedder, and the
  config snapshot carries the declared parameters, but `components` is the field
  that says what was built.
- **the dirty-worktree refusal ran last.** It fired correctly and threw away a
  quarter hour of CPU that had already been spent. It is now checked before the
  first index build, and the git state captured once and reused, so the manifest
  cannot name a commit the run did not use.
- **`groundedness`, `syllabus_conformity` and `notational_conformity` had no
  test at all.** They do raise; nothing said so. Rule 1 of this project is that a
  number is never fabricated, and a later hand returning a plausible
  `AlignmentScore` from any of them would have broken nothing.
  `tests/test_alignment_stubs.py` pins it by discovery, so a fourth metric is
  covered the day it appears.
- **the corpus-text guard covered one file of four, and the other one looked
  past most of its own file.** Rule 3 says the GAL books are not
  redistributable; `.gitignore` covers the problem and solution text, but four
  metadata files beside them are versioned. `strata.yaml` had a markup check and
  `relevance.yaml` and `eval_set.yaml` --- added later --- joined the repository
  uncovered by it, the guard's own reasoning applying to them verbatim.
  `items.yaml` had a different check that iterated each item's top-level fields
  and tested `isinstance(value, str)`, so it **skipped lists and nested
  mappings**: it asserted no string reaches 60 characters while the file's
  longest is 118, inside a `syllabus_refs` list. It passed by not looking.
  `tests/test_gal_versioned_files.py` replaces both, discovers the files from
  `git ls-files` so a fifth is covered the day it is added, walks every string,
  and falsifies itself against planted positives and against the hole it
  replaces.
- **`DELIBERATE.md` had gone stale in two entries, which is that file's own
  failure mode.** Its whole job is to tell a reviewer that an oddity was
  intended. Section 8 said "three files load only behind an explicit flag" and
  named three, while twelve opt-in gates exist over six flag names --- the
  judge and the generator arrived with D48, the notational rubric with D50, and
  nobody re-read the list, so anyone meeting the fourth gate found nothing
  saying it was deliberate. Section 10 called `data/processed/` a placeholder
  "for when chunking exists"; chunking has existed since D56 and the directory is
  still empty, which is now a choice rather than a wait --- chunks are
  deterministic given the config, so persisting them would be a cache whose
  staleness is a new way to get a number wrong. `tests/test_deliberate_gates.py`
  discovers the gates from the source and requires each to be named, because a
  count written in prose goes stale in silence.

**And a wrong number, the ninth.** See the arm B paragraph above: 1,038 is the
median over all the theory book's couples and was written into a sentence about
theorem->proof, whose median is 750. Six probes now recompute the couple figures
(`theory_couples_*`, `exercise_couples_*` in `scripts/verify_prose.py`), so the
next drift fails a test rather than waiting for a reader.

**Enforced in** `src/linalg_rag/chunking/unit_aware.py`,
`src/linalg_rag/chunking/couples.py`, `src/linalg_rag/types.py`
(`DIDACTIC_PAIRS`), `src/linalg_rag/ingestion/latex.py` (`NAMED_ROLE_MAPS`),
`experiments/rq1_chunking/unit_atomic.yaml`,
`experiments/rq1_chunking/unit_couples.yaml`,
`experiments/rq1_chunking/fixed_no_overlap.yaml` and
`scripts/rq1_retrieval.py`, with `tests/test_chunk_unit_aware.py` pinning the
refusals, the boundary properties, the ceiling and the two corpus findings
above, and `tests/test_rq1_runner.py` pinning that a config's own parameters
survive the runner --- the sweep rewrote `overlap` from the budget, so the
no-overlap control would have been rebuilt as the baseline it exists to be
compared against, silently, with a full table printed.

---

## D57. "For which values of h" is one claim about a set, not several about values

**Decided** --- how a parametric question is formalised, and why a claim per
value is not an option.

**The question.** Roughly forty items of the exercise book ask *"dire per quali
valori di h ..."*, and the answer to one of them is a **set**: `gal-p017-a` asks
for which `h` the vector `u = (h, -3h, 0, -2h)` lies in a span, and the book's
answer is `{0, -4/3}`.

**The grammar could not say that.** Every `ClaimKind` before this one asserts
something about objects it is handed, so the only formalisation available was to
substitute each value found and emit one ordinary claim per substitution ---
`u(0) in V(0)`, `u(-4/3) in V(-4/3)`. Both are **true**. Neither says *and no
other value works*, so a solution that found one root of two would be certified
on its single true claim. That is a VERIFIED covering half the question, which is
the failure this thesis exists to prevent, and it would have arrived through a
gap in the grammar rather than through any check being wrong.

**Latent, not live, and the record must say which.** `MEMBERSHIP` is outside
D48's `FORMALISABLE_KINDS` as well, so no generator could reach the hole: such an
item emits no claim and abstains, which is correct. What kept it shut was a gate
on *emission*, which was never meant to stand in for a missing piece of grammar
--- and adding either kind to that subset would have opened it silently.

**The decision.** `ClaimKind.PARAMETER_VALUES` carries three operands --- the
parameter, the expressions the condition reduces to, and the values claimed to be
its **complete** solution --- and `check_parameter_values` solves and compares
*sets*. A missing value refutes as incomplete; a spurious one refutes as wrong;
the two are reported separately because they are different mistakes.

**What it deliberately does not certify.** The step from "u belongs to V" to
"these expressions vanish". That reduction is the content of an *earlier* step
carrying its own claims, which is what step-level verification is for: if it
cannot be certified, that step does not verify and D3 governs the solution
anyway. The alternative --- nesting the condition as a claim inside the claim ---
was considered and rejected twice over: it makes the IR recursive, and deciding
the necessity direction would then need parametric reasoning, which
`refuse_parametric` refuses, so all forty items would abstain instead of being
checked.

**Order is insignificant and multiplicity is not counted**, which is a third
level beside the two D28 warns about: eigenvalues are a multiset up to ordering,
a parameter answer is a plain set. A value either satisfies the condition or it
does not.

**Every refusal abstains, none refutes.** A second free symbol, an infinite
solution set, an unsupported field, an undecided equality between two values:
each is a claim the CAS cannot decide, and D2 forbids reading that as false.
`ZZ` and `GF` are absent from the domain table rather than mapped onto the
rationals --- an integer-only sweep is a different question, and answering it as
the rational one would be silent.

**Not yet emittable, and that is D48's call.** Adding `PARAMETER_VALUES` to
`FORMALISABLE_KINDS` re-runs the emission probe and moves a reported number, so
it is recorded here as the next widening rather than taken. Until it is taken
these items abstain, which is honest; what has changed is that the grammar can
now express the answer, so widening will not open a hole.

*(Taken on 2026-09-04, on the failure-shape criterion: this kind only ever
abstains, so the ~40 items moved from always abstaining to sometimes certified.)*

**AMENDED 2026-09-05: `parameter` may be omitted when the conditions name
exactly one symbol.** The refusal above stands where it was argued and nowhere
else. Its reason is precise --- *"an expression may carry several, and picking
one would decide the question being answered"* --- and with exactly one symbol
in `vanishing` there is nothing to pick and no question to decide. Two or more,
or none, and the claim abstains exactly as before, naming the ambiguity.

**What forced it was a measurement, not tidiness.** The emission probe has seen
this model name `vanishing` and `parameter_set` correctly and leave `parameter`
out --- in every run since the kind was documented, and again on the GAL smoke's
concluding steps. The operand is shown in the prompt's own example, so this is
not something a wording fixes: two prompt edits aimed at it were tried, measured
on the full probe set, and withdrawn when the target case still declined 3/3 and
the wrongly-declined rate doubled.

Note what the amendment does **not** do. It narrows a *refusal*; it widens
nothing that can be asserted. The claim says the same thing either way, the
completeness this kind exists to check is unaffected --- an incomplete answer is
still refuted --- and `parameter` remains the documented way to write it. This
is D58's shape: nothing is inferred where no alternative exists.

**Enforced in** `verification/schema.py` (`OPTIONAL_OPERANDS`) and
`verification/dispatch.py` (`_sole_symbol`, `_parameter_values`), with
`tests/test_verification_parameters.py` pinning that one symbol is taken, that
two abstain rather than choose, that an incomplete set is still refuted without
the operand, and that an operand the kind does not take is still surplus.

**Enforced in** `verification/parameters.py` (`check_parameter_values`),
`types.py` (`ClaimKind.PARAMETER_VALUES`), `verification/schema.py`
(`REQUIRED_OPERANDS`, `ANSWER_OPERAND`, `Operand.PARAMETER`,
`Operand.VANISHING`, `Operand.PARAMETER_SET`) and `verification/dispatch.py`,
with `tests/test_verification_parameters.py` pinning that an incomplete answer is
refuted and named incomplete, that order and repetition do not change a set, that
equal values written differently still match, and that every undecidable case
abstains.

---

Two things are outstanding but are **not decisions**, so they are not listed
above: the instructor-supplied artefacts the alignment metrics wait on --- the
validated syllabus checklist, and the course's own notational conventions to
replace the draft measured in D50. Those are work to be done, not choices to be
made.

D24's protocol has since been drafted (`docs/ANNOTATION-PROTOCOL.md`). It is
listed here rather than as a decision because what it settles --- blinding,
independence of the two coders, the unit of coding, which statistic --- follows
from decisions already recorded, and what it does *not* settle it marks `OPEN`:
the per-stratum sample sizes and the size of the double-coded portion, which
need an expected disagreement rate this repository has not measured, and the
annotator-independence question that belongs to the supervisor.

---

## D58. A leaf may arrive as a JSON integer, because that is the same number

**Decided** --- the claim grammar accepts an integer literal wherever it accepts
leaf text, and nothing else about the envelope moves.

**What the measurement showed.** The emission probe of 2026-09-04 lost claims
that were mathematically right to a JSON type: the model wrote `[[1,2],[3,4]]`
where the schema wanted `[["1","2"],["3","4"]]`, and the envelope was refused as
malformed. That was the largest single failure class among the candidate kinds,
and it is not a fact about linear algebra or about the model's reasoning --- it
is a fact about which of two JSON spellings of *the same number* the schema
happened to require.

**Why the model does it is visible in the envelope itself.** `ClaimEnvelope`
carries genuine integer operands --- `integer`, `multiplicity`, `ambient_dim`,
`sub_answer` --- beside text leaves, so a single claim asks for `"integer": 2`
and `"matrix": [["1","2"]]` at once. The convention changes halfway through the
form. A model that fails that is not guessing at the mathematics.

**This is not the repair D48 forbids.** Nothing is inferred and nothing is
reconstructed: the operator is still a declared field (D14), the value is
unchanged, and `parse_leaf` reads `0` and `"0"` into the same `Integer`. The
precedent is `ObjectSpec`, which accepts a parametric *or* a cartesian
description precisely so that a correct answer is not refuted for being written
the other way. A repair invents information; this changes a spelling.

**Two types stay refused, each for its own reason.**

- `bool` subclasses `int` in Python, so it arrives here for free and must be
  turned away explicitly: `True` is not a number, it would be read as a symbol,
  and a scalar operand would end up carrying a truth value. `truth` is the
  operand for that.
- `float` is refused because **exactness in this stack is a property of the
  text**. `rationalize` turns `"0.333"` into `333/1000` at the door, so a
  decimal written as text is read over the rationals; a JSON float is already
  binary by the time it is parsed. Accepting one would put a value nobody wrote
  inside a certification --- the class of defect `leaves.py` documents when it
  explains why `0.1 * 3 == 0.3` is false in binary and true over the rationals.

**Applied to every leaf, and that uniformity is the point.** `VectorSpec`,
`MatrixSpec`, `scalar`, `second_scalar`, `EigenvalueSpec.value`, `vanishing`,
`parameter_set` --- a coercion applied to half the operands would put a new
asymmetry where the old one was, and the next model would trip on the other
half. `label` and `parameter` stay text: the first is a closed vocabulary and
the second names a declared symbol, so an integer there denotes nothing.

**What this costs, stated because it is a reported number.** The emission
failure rates measured before this change are **not comparable** with the ones
measured after: a claim that used to be counted malformed may now be counted
formalised. That is the whole intent --- a rate that mixes "the model could not
put this in checkable form" with "the model chose the other JSON spelling" is
not measuring the claim IR --- but it means the figures in `docs/STATO.md` §2
are replaced by a re-run rather than extended by one.

**Enforced in** `verification/schema.py` (`LeafText`, `_leaf_text`,
`VectorSpec`, `MatrixSpec`), with `tests/test_verification_schema.py` pinning
that an integer and its decimal text produce the same envelope, that every leaf
operand accepts one, and that a boolean and a float are refused with the reason
named.

---

## D59. `pi` is the one constant a leaf may name

**Decided** --- `pi` resolves to SymPy's constant inside a leaf, and is reserved
so a declaration cannot shadow it. `E` and `I` stay out.

**Found by the probe, not by reading.** `ANGLE_VALUE` is dispatched by the
verifier and has been since D15, but writing the case that exercises it showed
that its answers cannot be *written*: `pi/2` is refused as an undeclared name.
The angle of two vectors is a multiple of pi in essentially every exercise, so
the kind was checkable and unusable at the same time --- a whole claim kind
sitting behind a gap in the leaf grammar rather than behind any decision.

**Why this does not reopen the closed namespace.** The namespace is closed
because `parse_expr` with `auto_symbol` resolves `N`, `E`, `I` and `beta` to
built-ins where the author meant symbols (`leaves.py` records the measurement).
That argument is about names a *model might mean as symbols*. `pi` is named
explicitly here, and it is reserved --- `RESERVED_NAMES` --- so a claim
declaring a symbol called `pi` is refused at declaration time with a message,
rather than silently turning the constant into a free symbol and an angle of
`pi/2` into "some symbol over two".

`E` and `I` remain out on the same reasoning read the other way: a model writing
`I` for an identity matrix or an index would silently get the imaginary unit,
and neither constant is an answer the corpus's exercises ask for. If one ever
is, it enters the way this did --- because a case could not be written without
it.

**Enforced in** `verification/leaves.py` (`_GLOBALS`) and
`verification/symbols.py` (`RESERVED_NAMES`), with
`tests/test_verification_leaves.py` pinning that a leaf naming `pi` reads it as
the constant and carries no free symbol, that a declaration of that name is
refused, and that `E` and `I` are still not names a leaf can use.

---

## D60. A claim that cannot fail is refused, not certified

**Decided** --- an equality-shaped claim whose two operands are syntactically
identical is refused at construction, counted as a malformed emission, and the
step abstains.

**Measured, and it is the worst shape found so far.** Asked to formalise a step
about the matrix of a linear map, the model fell back on `MATRIX_EQUALITY` with
the *same* matrix in both operands:

    {"kind": "matrix_equality",
     "matrix":        [["1","0"],["0","-1"]],
     "second_matrix": [["1","0"],["0","-1"]]}   ->  VERIFIED

The CAS answered correctly --- X equals X --- and the step was reported as
certified although nothing about it had been checked. That is **a VERIFIED that
nothing backs**, which `generation/__init__` and D48 name as the failure this
thesis exists to prevent.

**It is worse than the wrong-kind case the admission criterion was built on.**
A wrong kind that refutes a true step is a false negative and shows up as a
refutation somebody can inspect. A tautology inflates the *certified* column
silently, and no downstream check can tell it apart from a real certification:
the claim is well formed, of an admitted kind, and true.

**Syntactic identity only**, which is deliberately conservative. `"2*3"` against
`"6"` is a real assertion and stays allowed; what is caught is a model echoing
one operand into the other. Deciding *semantic* triviality would mean asking
whether the two sides are equal --- which is the check itself, so a claim would
have to be verified to find out whether it was worth verifying.

**Which kinds.** Those whose check asks whether two operands denote the same
thing: `EQUALITY`, `MATRIX_EQUALITY`, `SUBSPACE_EQUALITY`, `LINE_EQUATION`,
`PLANE_EQUATION`. `MATRIX_INVERSE` is deliberately absent --- "A is its own
inverse" is a real assertion, usually false, and refusing it would suppress a
legitimate refutation.

**Refused at construction rather than at check time**, so the outcome is an
abstention with the emission counted, never a repair. D48's rule holds: nothing
is fixed up, the failure is loud.

**Enforced in** `verification/schema.py` (`TAUTOLOGY_PRONE`,
`ClaimEnvelope._refuse_tautology`), with `tests/test_verification_schema.py`
pinning that identical operands are refused, that a real assertion with
differently written sides is not, and that `MATRIX_INVERSE` is untouched.

---

## D61. `MEMBERSHIP` carries the truth value it asserts

**Decided** --- `MEMBERSHIP` takes `truth`, exactly as `POINT_INCIDENCE` has
since D15, and `check_membership` compares the decision against it.

**The grammar could not say "does not belong".** "The vector (0,0,1) does not
belong to W" is an ordinary exercise answer, and it had no formalisation: a
membership claim asserted the positive, so a *true* step of that shape came back
**REFUTED**. A false negative inside the reliability figure, arriving through a
gap in the vocabulary rather than through any check being wrong --- the same
shape as D57's parametric hole.

**Found by watching a model, which is the part worth recording.** The emission
probe reported `membership` as 0/2, both malformed, with the reason: the model
kept adding `truth`. That was the right instinct about the mathematics and the
schema refused it, so the figure read as the model failing at a kind it had
actually understood better than the grammar did. A rate can say *which* kind is
failing; only the reason column says whether the fault is the model's.

**Latent, not live, and the record must say which.** `MEMBERSHIP` was outside
`FORMALISABLE_KINDS`, so no scored run could reach the hole --- and admitting it
in the same round would have opened it silently, which is why it stayed a
candidate while this decision was taken.

**A consequence for the answer join**: `ANSWER_OPERAND[MEMBERSHIP]` is now
`TRUTH` rather than `None`. An item asking "does v belong to W?" *has* asked for
something, and the claim now carries it. `SUBSPACE_EQUALITY` stays `None` and is
the property-claim example the tests use.

**A shape mismatch now errors rather than refutes.** A vector of the wrong
length is a defect in the claim, not a false statement about membership --- and
with `claimed` false it would otherwise have "confirmed" non-membership for the
wrong reason.

**Enforced in** `verification/schema.py` (`REQUIRED_OPERANDS`, `ANSWER_OPERAND`),
`verification/subspaces.py` (`check_membership`) and
`verification/dispatch.py`, with `tests/test_verification_subspaces.py` pinning
both directions of the claim and `tests/test_verification_answers.py` pinning
the answer operand.

---

## D62. A run declares which legs it scores, and on how many items

**Decided** --- each RQ3 leg is independently runnable, a config naming none is
refused, and the number of items scored is a field of the config rather than a
command-line flag.

**The coupling had no methodological reason.** `run_rq3` called the U-MATH leg
unconditionally, so reaching the course's own evaluation set meant first paying
for 150 benchmark items --- which today write the D35 refusal anyway, since
their strata are unsigned. D1 already reports the three apart and merges
nothing; the code simply made one the toll for another. With the emission subset
closed (D48) the GAL leg became the first one worth running, and the toll was
the only thing in the way.

**But a run without U-MATH is not an RQ3 result**, and that has to survive
contact with a reader. U-MATH is what answers the research question; UGMathBench
corroborates (D22) and GAL says whether the finding holds where the system is
grounded (D36). So the run writes `summary_run.json` naming the legs it scored,
whether it answers RQ3 at all, and the caveat when it does not. A partial run
whose partiality is invisible is how a corroborating figure ends up cited as the
finding.

**A leg-less config raises before the manifest exists.** A run that scores
nothing is a misconfiguration, not an empty result, and a manifest describing
results that will never be written is worse than an error.

**The item limit is a config field, and the reason is the only one that
matters here.** `ExperimentConfig.config_hash` covers `extras`, so a declared
limit enters the hash and the manifest **by construction**: two runs that scored
different numbers of items cannot share an identity. A `--limit` flag would
leave them indistinguishable downstream, which is exactly the defect
`verify_manifest.py` exists to catch.

It is a smoke-test knob and is written where a reader will meet it: every
summary carries `scope` --- items scored, items available, the limit, and whether
the run was complete. The manifest alone is not enough, because the summary is
the file somebody opens. A cap that cuts nothing reports `complete: true`, since
a limit larger than the set is not a partial run.

**Why a smoke run at all.** The first real run in this repository has twice
found a design defect rather than a number --- D45's exclusion rule and the
probe's first emission table. A GAL run is ~6 hours of endpoint time at roughly
six calls an item, so finding the third defect that way would cost a night.

**Enforced in** `evaluation/benchmarks.py` (`run_rq3`, `item_limit`,
`scored_subset`) and `evaluation/gal_harness.py` (`run_gal_experiment`), with
`tests/test_gal_harness.py` pinning that the GAL leg runs alone, that a
leg-less config is refused, and that a cap reaches the summary and marks the run
partial.

---

## D63. Phase B is shown the steps the solution has already written

**Decided** --- a step is formalised against the derivation that led to it, and
never against one that follows it. `step_context` is a declared parameter, on by
default, and the no-context arm stays reachable.

**A derivation names its objects once.** "La matrice A ridotta a scala ha due
righe non nulle, quindi rango(A)=2" carries the rank and not the matrix: A was
introduced eleven steps earlier. Shown that sentence alone, a model cannot fill
in `matrix` without inventing it --- and inventing it is exactly what the prompt
forbids, for the reason this thesis exists. **Declining is the correct answer to
the question phase B was asking.** The question was wrong.

**Measured before it was turned on**, on that step and on this endpoint:

    passo isolato (com'era)          0/3   e le rifiuti lo dicevano:
                                          "la matrice A non e' specificata nel passo"
    passo + il passo che definisce A  3/3   `rank`, matrice giusta, rango giusto

Found by the GAL smoke rather than by reading: ten items, and four of them
produced **no claim at all across twelve or more steps**, on topics
(`matrici_e_sistemi_lineari`) the admitted subset covers well. The earlier
diagnosis --- that the answer step alone was unformalisable --- was too narrow:
it is every step that refers back, which on this corpus is most of them.

**What it opens, and the control that watches it.** With the earlier steps in
the message, a model can formalise **the wrong step**: the context often
contains something perfectly checkable, and a claim taken from it would be true,
verified, counted, and attributed to a step that never made it. That is a new
way to manufacture a claim, so it gets a probe case of its own
(`context-must-not-formalise-the-earlier-step`) where the context is rich and
the current step asserts nothing. The message shape carries the same rule: the
earlier steps are labelled reference and told not to be translated, and the step
to translate is named last.

**A declared parameter, not a silent change.** The emission failure rate is a
reported number and the two behaviours produce different ones, so `False` keeps
the old arm comparable rather than merely historical, and the choice enters the
config hash.

**Cost, stated.** The message grows with the step index --- a twenty-step
solution asks its last step with nineteen statements attached --- so tokens per
item rise with derivation length, which is precisely where the long derivations
this corpus is full of are. That is a rate to watch, not a number this entry can
predict.

**Measured on the whole set afterwards**, 78 cases at three repetitions, against
the last comparable run without it:

| | senza contesto | con contesto |
|---|---|---|
| ben formati / kind corretto | 47/48 | **48/49** |
| letti dal CAS | 47/48 | **48/49** |
| declinati a torto | 4/55 | 8/57 |
| declinati a ragione / inventati | 14/14 / 0 | **15/15 / 0** |
| casi instabili | 8/78 | **11/78** |

The two new cases did what they exist for: the step naming the rank of a matrix
defined earlier **formalises**, and the control --- context full of checkable
material, current step asserting nothing --- **declines correctly**. The risk
this change introduces is watched and did not materialise.

Two things not to round off. `PARAMETER_VALUES` went from one emitted claim to
two, so D57's amendment starts producing claims once the steps that state the
condition are visible. And instability rose from 8 to 11 of 78: context adds
variance, and three repetitions cannot attribute it. Neither figure is
reportable --- this is instrument selection on synthetic material (D1).

**Enforced in** `generation/prompted.py` (`_user_message`, `_claim_for`,
`_claims_for_final`, `solve`) and `scripts/emission_probe.py` (`earlier_steps`),
with `tests/test_prompted_generator.py` pinning that a step sees what came
before and never what comes after, that the earlier steps are marked as
reference, and that the first step is asked exactly as it was before this
existed.

---

## D64. A GAL run is checkpointed per item, because it is a day long

**Decided** --- each item's result is persisted the moment it is produced, and a
restart under the same configuration re-reads them instead of re-asking.

**The run is ~23 hours.** Measured, not guessed: ten items took 44 minutes on
this endpoint, at ~9 steps per item and ~11 calls per item --- one phase A, one
phase B per step, one judge --- so 312 items is about 3,400 network calls. The
earlier estimate of six hours predated D63's context and the raised output
ceiling, both of which lengthened every message.

**Without a checkpoint an interruption discards everything.** `evaluate_gal`
accumulated in memory and wrote once at the end, so a failure at item 300 lost
300 items of work. That is not hypothetical: the endpoint's own 503 --- `Worker
local total request limit reached (20/16)` --- is recorded in the RQ3 config,
and 23 hours is a long time to hold a connection to a shared service.

**Keyed by the config hash, and living outside the run directory.** A resumed
attempt gets a new run id, so a checkpoint inside the run directory would never
be found by the run that needs it. The hash is what makes reuse legitimate: the
same configuration is the same question, and a different one gets a different
file rather than silently mixing two runs' items.

**A truncated final line is dropped, not fatal.** The crash a checkpoint exists
to survive is exactly the thing that truncates its last line, so refusing to
start on a malformed one would defeat the purpose. The item is scored again.

**What it does not claim.** Resuming is not reproduction: the reused items were
answered by an endpoint on an earlier day, and a resumed run mixes two moments
of a shared service. `summary_gal.json` therefore records
`resumed_from_checkpoint` beside the scope, so a reader can see how much of the
run was replayed rather than asked --- the same reasoning D62 applies to a
reduced run.

**Enforced in** `evaluation/gal_harness.py` (`evaluate_gal`, `_read_checkpoint`,
`run_gal_experiment`), with `tests/test_gal_harness.py` pinning that a scored
item is not asked again, that only the missing items are scored after a crash,
that a truncated line is survivable, and that no checkpoint means no file.

---

## D65. A refutation is kept, not merely counted

**Decided** --- every claim gets a row recording what it asserted and what the
CAS answered, written to `claims_gal.csv` and carried through the checkpoint.

**The counts were the measurement and the evidence was discarded.** `GalResult`
held `cas_refuted: 2` and nothing else: not the claim, not its kind, not the
verifier's sentence. RQ3's question is precisely the disagreement between the
judge and the CAS --- the cell where the judge calls a derivation sound and the
CAS refutes it --- and a run that records the count without the claim cannot
support any of the three things that cell is for:

- the **human audit** D24 mandates, which needs the claim to code it;
- an **example in the thesis**, which a committee will ask for;
- telling a **real catch from a bug in the verifier**, which is the difference
  between a finding and a defect.

Found while preparing to inspect the smoke run's two refutations, with the full
run five minutes in --- so it cost one item to fix rather than a day.

**The abstention reason travels with the row** for the same reason D14 gives for
naming the guard that fired: the abstention rate is decomposable at reporting
time only if the reason survives the run.

**`is_final` is on the row**, so an answer can be told from a lemma without
re-deriving which step was last --- the same rule D21 applies to correctness.

**Nothing here is corpus text.** The expression is the generator's own
`CLAIM_JSON`, and `results/` is outside version control regardless (D3's rule is
about what enters git, and this does not).

**Enforced in** `evaluation/gal_harness.py` (`GalClaimRow`, `GAL_CLAIM_COLUMNS`,
`collate_verdicts` --- che costruisce quelle righe e si chiamava
`_verify_solution` finche' D118 non ne ha separato il chiedere
dall'assemblare ---, `evaluate_gal`), with `tests/test_gal_harness.py` pinning
that a refuted claim is identifiable with its expression, that an abstention
records its reason, that the final step is marked, and that the rows survive a
resume --- otherwise a resumed run would lose the evidence for exactly the items
an interruption had already paid for.

---

## D66. "A si riduce a B" is a claim kind, because elimination is most of the corpus

**Decided** --- `ROW_EQUIVALENCE` asserts that one matrix is reachable from
another by row operations, decided by comparing reduced row echelon forms.

**The grammar could not say the most common step there is.** A linear algebra
exercise is largely Gaussian elimination: "applying R3 <- R3 - R2 gives M'".
Asked to formalise that, the model reached for the nearest kind it had ---
`MATRIX_EQUALITY` --- and thereby asserted that the matrix **before** the
operation equals the one **after**. That is false, and the CAS refuted it
correctly.

**So the CAS was refuting correct steps.** A false negative arriving through a
gap in the vocabulary rather than through any check being wrong --- the same
shape as D57's missing set claim and D61's missing truth value, and the third
time this pattern has appeared.

**Measured on the first full GAL run, which is what stopped it.** Of the
`MATRIX_EQUALITY` claims emitted in the first 39 items: **six refuted against
one verified**, and every refutation inspected was a row reduction. One compared
a 3x3 coefficient matrix with its 3x4 augmented form and was refuted for
`shapes differ` --- two different objects, asserted equal.

Without D65 this would have been invisible: the run would have reported a
refutation rate that looked like the CAS catching errors the judge missed, which
is exactly the cell RQ3 exists to measure, and the figure would have been an
artefact of a missing kind. **The evidence is what made the diagnosis possible**,
five minutes of inspection against a day of wrong numbers.

**Decided by RREF**, which is canonical: two matrices are row-equivalent exactly
when their reduced row echelon forms agree. Shape mismatch is an `ERROR` rather
than a refutation --- row operations preserve shape, so comparing a 3x3 with a
3x4 is a defect in the claim and not a false statement about elimination. It is
tautology-guarded like the other equality-shaped kinds (D60): "A reduces to A"
cannot fail.

**Admitted the same day, and this one needs no probe round.** The kind exists
*because* a run measured what its absence costs; the question a probe answers
("can the model fill this form?") is not the question here, and the prompt says
in as many words that a reduction step is never `MATRIX_EQUALITY`. Its own rates
come with the next run, like every other kind's.

**Enforced in** `types.py` (`ClaimKind.ROW_EQUIVALENCE`),
`verification/matrices.py` (`check_row_equivalence`), `verification/schema.py`
(`REQUIRED_OPERANDS`, `ANSWER_OPERAND`, `TAUTOLOGY_PRONE`) and
`verification/dispatch.py`, with `tests/test_verification_matrices.py` pinning
that a real row reduction verifies, that two matrices of different row space are
refuted, and that a shape mismatch errors rather than refuting.

---

## D67. The benchmark legs keep their claims too

**Decided** --- `claims_umath.csv`, one row per claim, carrying both instruments'
verdicts on the step it belongs to.

**The same blindness D65 fixed for GAL, on the leg that answers the question.**
`UMathResult` recorded `n_judge_false_positive` as an integer --- and this
module's own docstring calls that "the cell RQ3 turns on": the judge accepted a
derivation the CAS refuted. A count of those can be reported and never examined,
so nobody can tell a real catch from a mis-formalisation.

**That distinction is not hypothetical, it is what happened.** The first full
GAL run produced six refutations that read as the CAS catching what the judge
missed. Inspected, all six were the same missing claim kind (D66) --- the model
asserting that a matrix equals its own row reduction. Had U-MATH run first, the
same artefact would have appeared in the leg the thesis reports as its answer,
with nothing on disk to catch it.

**`double_verdict` travels on the row.** The comparison is made per step and
would otherwise have to be reconstructed from two columns, which is the kind of
recomputation that lets a reported cell and an inspected one disagree.

**An item that produced no solution yields no rows.** Nothing was asserted, so
there is nothing to keep, and inventing a row would put a claim in the record
that no solution made.

**UGMathBench is deliberately not covered here.** Its rows would need the variant
alongside the item, its harness scores three solutions per item, and it is
corroborating evidence rather than the research question (D22). The field exists
on the model (`variant`) so adding it later is a change to one harness and not to
the record's shape.

**Enforced in** `evaluation/benchmarks.py` (`BenchmarkClaimRow`,
`BENCHMARK_CLAIM_COLUMNS`, `_evaluate_umath_item`, `evaluate_umath`), with
`tests/test_benchmarks.py` pinning that a refuted claim carries both verdicts so
the cell is selectable, that an abstention keeps its reason, and that an item
with no solution contributes nothing.

---

## D68. An equality may be asserted false, and a mislabelled reduction may not be guessed at

**Decided** --- two things the first 38 items of the GAL run produced, one
adopted and one written and withdrawn.

**`EQUALITY` takes an optional `truth`.** A reductio is an ordinary move in
these solutions: `0 = 3` is derived precisely to show that it cannot hold, and
therefore that the system is inconsistent. Read as an assertion *of* equality
the claim said the opposite of the step, and the CAS refuted a correct
derivation. Optional rather than required, and absent means asserted true, so
every claim written before this keeps its meaning.

Only decided outcomes flip. An abstention stays an abstention --- if the CAS
could not decide whether two scalars are equal it cannot decide whether they
differ --- and inverting one would manufacture a verdict out of an absence.

This is the **fourth** false negative arriving through a hole in the vocabulary
rather than through a wrong check: D57 (the complete parameter set), D59 (`pi`
unwritable), D61 (`MEMBERSHIP` could not deny), D66 (row equivalence). The
pattern is now the thing to expect: when the CAS refutes a step that reads as
correct, ask what the grammar cannot say before asking what the model did wrong.

**And a detection for mislabelled reductions was written and withdrawn, which is
the more useful half of this entry.** D66 gave elimination its own kind and the
model mostly uses it --- 37 `ROW_EQUIVALENCE` against 5 `MATRIX_EQUALITY` in the
same 38 items, where it had been 6 refuted out of 7. To catch the residue, the
handler was made to notice that two matrices were unequal but *row-equivalent*
and abstain instead of refuting.

It is unsound. **Every invertible n x n matrix reduces to the identity**, so any
two of them are row-equivalent, and the rule suppressed a deliberately false
equality between two invertible 2x2 matrices --- it would have hidden every
genuine refutation in that shape. More generally, any row-equivalent B is
reachable from A by row operations, so "mislabelled reduction" and "false
equality between row-equivalent matrices" are **indistinguishable from the
matrices alone**. The intent is not recoverable from the claim, and a rule that
guesses it trades a small false-negative rate for an unbounded false-*positive*
one.

So the residue stays visible as refutations. `claims_gal.csv` (D65) is what lets
analysis identify them, which is the same answer this repository keeps reaching:
**record the evidence rather than correct the verdict.**

**Enforced in** `verification/schema.py` (`OPTIONAL_OPERANDS`) and
`verification/dispatch.py` (`_equality`, `_invert`, `_matrix_equality`), with
`tests/test_verification_dispatch.py` pinning that a contradiction verifies when
declared false, that an abstention does not flip, and that a false equality
between invertible matrices is still refuted.

## D69. An item the endpoint never answered is retried on resume; a decided one is not

**Status**: decided, 2026-09-06. Found by watching the full GAL run, not by
reading: at item 9 of 312 the endpoint dropped `gal-p009-b` with
`did not answer within 120.0s`.

The bookkeeping around that item was **already right**, and this decision does
not touch it. `_not_scored` records it with `correct=None` under both
instruments, and `summarise_gal` reports `n_items_not_scored` on a line of its
own, outside every rate --- charging an infrastructure failure to the system's
accuracy is the same error as folding an abstention into it (D2), and the judge
probe's `summarise` already reports unreachable cases the same way.

What was wrong is that the item was **unrecoverable**. D64's checkpoint is keyed
by item id and read back as "already scored", so a resume would never ask again,
and asking again meant discarding the whole run. A 312-item evaluation set is
small enough that a permanent loss of ~1% of it to network noise is a real cost
--- and it falls where it hurts most, since the endpoint drops requests under
load rather than uniformly, so the losses are not independent of the run's
timing.

**The rule.** A checkpoint line whose result carries an `error` is not treated
as done. Two consequences, both intended:

- a resume re-asks **exactly** the unreachable items and nothing else, so the
  retry costs one call per lost item rather than a re-run;
- a decided outcome **outranks** an error line for the same item whichever order
  the two arrive in. The checkpoint is append-only, so a successful retry
  normally lands after its failure and last-wins would suffice; the rule is
  written the stronger way because last-wins would let a stray error line
  discard work that was actually done.

An item the endpoint never answers stays unreachable: each resume spends one
timeout on it and the run still terminates. That is the correct cost --- an
unreachable item is a fact about the endpoint, and the run reports it as one.

**Enforced in** `evaluation/gal_harness.py` (`_read_checkpoint`), with
`tests/test_gal_harness.py` (`TestTheRunSurvivesBeingInterrupted`) pinning both
directions, and in `scripts/gal_progress_counts.py`, which reduces the
checkpoint by item id rather than counting lines --- with retries a line count
reports more items than exist.

## D70. `orthogonal_set` has no answer operand: its `truth` is a mode, not an assertion

**Status**: decided, 2026-09-06. Found while auditing the live GAL run's
refutations, and it is the *fourth* thing that audit checked rather than the
first --- the other three were genuine model errors, and this one was very
nearly mis-filed as a fourth.

`ANSWER_OPERAND` (D28) declares, per kind, which operand carries the asserted
answer, so `verify_answer` knows what a benchmark reference stands against. For
six kinds that is `truth`, and for five of them `truth` means what the name says:
*is the matrix invertible*, *does v belong to W*.

`orthogonal_set` is the exception, and the prompt is explicit about it: `truth`
there means **ORTHONORMAL, not orthogonal** --- a step asserting mere
orthogonality correctly carries `truth: false`. The field is a mode selector
that picks whether the unit-length check runs. That is a deliberate design and
this decision does not change it; `check_orthogonal_set` is correct and stays.

What was wrong is listing that field as the kind's *answer*. The two readings
disagree exactly when an item asks "are these vectors orthogonal?" and the
reference says yes: the model emits `truth: false`, correctly, and the join is
pointed at it as though it were the answer.

**Nothing was being refuted**, and the entry says so rather than claiming a
larger fix than it is: `Operand.TRUTH` abstains against every reference kind, so
the comparison never ran. But it abstained with D27's reason --- the answer is
decidable, just not symbolically, so decide it with `normalise_truth` and report
it under the truth-value instrument. **Acting on that instruction compares "is it
orthonormal?" against "are these orthogonal?".** A latent wrong-kind comparison,
deferred rather than committed, and the deferral is what hid it: the abstention
looked principled, so nobody read the operand behind it.

So the kind joins `subspace_equality` as one with no answer operand, and the
join says the accurate thing --- there is no value here a reference could stand
against. The claim itself is still verified as before; only the answer join
steps back.

**The cleaner grammar is not taken here**, and it is the author's call: a
separate `orthonormal` operand would let `truth` mean the assertion for this
kind too, restoring an answer check. That is a grammar widening, so it needs a
prompt change and a probe round under D48's rule, not a one-line table edit
during a running evaluation.

**Enforced in** `verification/schema.py` (`ANSWER_OPERAND`), with
`tests/test_verification_answers.py`
(`TestPropertyClaimsHaveNoAnswerToCompare`) pinning the abstention *reason* ---
which is the part that would have been acted on --- and the declaration itself.

## D71. A kept refutation carries the step it came from, or it cannot be classified

**Status**: decided, 2026-09-07. D65 and D67 said a refutation is kept and not
merely counted. This says what "kept" has to mean, and it was found by doing the
audit those two decisions exist to enable.

**What the claim alone cannot tell you.** On 2026-09-06 the completed GAL run's
47 refutations were classified by hand. Forty-four are real errors --- an inner
product of 11 asserted as 13, a kernel asserted to be the span of the row that
defines it, five conics rotated but not translated. Three could not be settled
from the record and had to be **inferred from the problem text**: whether the
model reasoned wrongly, or formalised a right step wrongly. Those are opposite
findings. One is the result RQ3 reports; the other is an artefact of the IR.

The U-MATH run made the cost unmistakable. All eight of its
`judge_false_positive` rows --- the cell the research question turns on ---
dissolved under the same audit: three had dropped units (`1 = 4/3`, from a map
scale of 1.5 inches : 2 feet), two were roundings the problem itself asked for
("to the nearest whole number"), one was an equation the CAS read as an
identity, two were mangled formalisations of correct steps. **Every one of those
is a property of the sentence, invisible in the claim.** A count of eight would
have entered the thesis as the finding.

**The rule.** `GalClaimRow` and `BenchmarkClaimRow` carry `statement`: the step
the claim was formalised from. It is the generator's own prose, like
`expression` is the generator's own `CLAIM_JSON`, so no corpus text enters ---
and `results/` is outside version control regardless.

**What was NOT done, and the reason is D68's.** The obvious response to the two
artefact refutations is to make the CAS abstain on equalities carrying free
symbols, so `h**2 = -1` stops being refuted. It is refused for the reason D68
refused to guess a mislabelled row reduction: the intent is not recoverable from
the claim, so the rule would also silence genuine algebraic errors of the same
shape, trading a small false-negative rate for a real false-positive one in the
other direction. **Record the evidence rather than correct the verdict.**

**A second run is required, not optional.** The checkpoint (D64) is keyed by the
config hash, which covers configuration and not code, so relaunching the same
config would read back the 306 rows already written and leave the new field
empty. `experiments/rq3_gal_full_v2/` differed from `rq3_gal_full` in the
identifier alone.

*(Aggiornamento 2026-09-08: quella seconda corsa e' stata abbandonata a 169 item
su 312 quando il lavoro si e' spostato su HPC, e la corsa che porta davvero il
campo su tutti e 312 e' la definitiva `rq3_gal_final/d86d308d7a69`. Entrambe le
directory precedenti sono state cancellate; della prima resta il solo
`claims_gal.csv` sotto `results/_conservati/`, perche' e' citato.)*

**Enforced in** `evaluation/gal_harness.py` (`GalClaimRow`) and
`evaluation/benchmarks.py` (`BenchmarkClaimRow`), with
`tests/test_gal_harness.py` (`TestARefutationCanBeLookedAt`) and
`tests/test_benchmarks.py` (`TestARefutationCarriesTheStepItCameFrom`) pinning
that the field is populated **and** that it survives the CSV write --- the audit
reads the file, not the objects.

## D72. A prose preamble is not sub-answer zero

**Status**: decided, 2026-09-07. Found by auditing the completed U-MATH run's
marginals, not by reading the code --- the code's own comment states the
assumption that fails.

`adapt_umath` segments a `golden_answer` into sub-answers, and
`SympyVerifier.verify_answer` pairs the final step's claims with them by the
declared `sub_answer` index (D28, D34). `_split_numbered` split on the numbered
markers and kept every non-empty part, with the comment: *"`split` leaves
whatever preceded the first marker in parts[0]; when the field is a numbered
list that is the empty string."*

**On 17 of U-MATH's 150 items it is not the empty string.** The field opens with
a sentence --- "The solutions to the given equations are:" --- which survived as
sub-answer 0 and pushed every real answer one place later. The model's first
answer was then compared against a prose header, its second against the
reference for its first, and so on down the list.

**The damage is decided, not abstained.** On `09f686b5` the model emitted six
final claims with `sub_answer` declared 0 through 5 and every value right ---
`j=0.86, z=11, d=4.7, f=-1, m=8.4, y=6`, matching the reference one for one ---
and the run recorded `answer_outcome: refuted`. The leg's CAS accuracy of 18.6%
over decided items is contaminated by this and is **not reportable**; the run
must be repeated.

**The rule.** The text preceding the first numbered marker is dropped **only
when it carries no math span**. A leading answer exists in this data (`Slope:
$30$`), and dropping it unconditionally would misalign the list in the other
direction --- trading one silent shift for another. Six fields whose first
segment looks prose-like are unaffected and correctly so: they are genuine LaTeX
answers (`\frac{1}{27}`, `C(x)=0.15\cdot x+10`) classified OPAQUE because they
are not ASCII-infix, which is D14's rule and not this one's.

**How it was nearly missed.** The first reproduction typed the `golden_answer`
by hand onto a single line and produced *one* reference instead of seven, which
looked like a much larger bug in the splitter. The real field carries newlines
and splits correctly. **The measurement has to be taken from the data, never
from a retyped copy of it** --- the same rule this repository applies to
figures, applied to inputs.

**Enforced in** `verification/reference.py` (`_split_numbered`), with
`tests/test_verification_reference.py` (`TestUmathSegmentation`) pinning that a
prose preamble is dropped, that a leading segment carrying maths is kept, and
that a field with no markers is left alone.

## D73. The steps are evidence too, and the judge answers per step

**Status**: decided, 2026-09-07. Found while reading the nine GAL solutions the
judge called unsound --- an analysis whose *result* is below, because it is the
first evidence this project has for the direction RQ3's argument was missing.

**The analysis.** Eight of the nine were solutions the CAS did **not** flag, and
they decompose into three mechanisms:

- the CAS was **silent** --- the solution formalised no claim at all (3 items);
- the CAS **abstained** on the step the judge objected to (3 items);
- the CAS produced claims, but **none on the step the judge objected to**
  (2 items).

**The third row is a correction of this entry's own first draft**, which read
"the CAS verified every claim and the judge still refused" and called it a
structural blind spot: the CAS checks whether a claim is *true*, not whether the
step *follows*. That reading is wrong for these two items and the record was
checked before it hardened. `gal-p079-d` carries claims on steps 2 through 7 and
the judge objects to **step 8**, which produced none. `gal-p010-b` has ten steps
and **one** claim, on step 6; the judge objects to step 0. In neither case did
the CAS look at the step in question.

So all eight reduce to **one** mechanism, not three: the CAS had no decided
verdict on the step the judge refused. The blind spot for entailment is still
real in principle --- nothing in a claim-level check tests whether a step follows
--- but **this run contains no instance of it**, and an argument for
non-reducibility cannot be built on an example that does not exist.

What the run does support is complementarity by **coverage**, and that is
measurable rather than inferred: **1,479 claims over 2,810 steps --- 52.6% of
steps produce a claim at all** (median per item 50%, interquartile 38%-67%,
sixteen items at zero). After abstentions the CAS reaches a decided verdict on
roughly two steps in five. The judge answers on every one. That is the honest
shape of the argument, and it is *why* the per-step record below is needed:
without it, "the CAS did not flag this" and "the CAS never saw this" are the
same row.

**The defect.** None of it can be audited from what a run records. Two gaps,
both falling exactly where the judge stands alone:

- a step that produced **no claim** leaves no claim row, so its text is absent
  entirely. Sixteen of the first run's 312 items wrote a whole solution --- up to
  thirteen steps --- and formalised nothing. Three of the nine judge-unsound
  solutions are among them, on the `not_verifiable` stratum where §2.7.3 says
  LLM validation and human coding are all there is;
- the judge answers **per step** (`ValidationReport.step_judgements`) and only
  `overall_is_sound` was kept. The per-step verdicts were computed on every item
  of a 312-item run and discarded.

D24 mandates a human audit of these verdicts. It cannot be performed against a
record holding neither the sentence judged nor the verdict on it. D71 fixed the
CAS side of the same problem; this is the judge side, and it was invisible until
the CAS side was fixed and the audit actually attempted.

**The rule.** `GalStepRow`, written to `steps_gal.csv` and carried in the
checkpoint: one row per step with the statement, how many claims it produced
(zero is the case the row exists for), and the judge's verdict and rationale for
that step. `judge_is_sound` is `bool | None`, and `None` is undecided --- never
unsound (D2).

**Enforced in** `evaluation/gal_harness.py` (`GalStepRow`, `ItemOutputs`), with
`tests/test_gal_harness.py` pinning that a solution formalising nothing still
leaves its text, that the per-step verdict is kept, and that the rows survive a
resume --- otherwise a resumed run loses the evidence for every item it did not
re-score.

## D74. The conventions are the instructor's because she wrote the sources

**Status**: decided, 2026-09-07. Four curation questions, answered by the author
in one sitting. Three were small; the second changes what a whole metric means.

**The notational rubric is adopted** (`eval_sets/notation/rubric.yaml`,
`provenance: draft` to `instructor`, version `notation-draft-1` to
`notation-1`). D50 built it by measuring the two GAL books and D25 asked for the
course's own conventions, so it shipped as a draft with the caveat that any
figure scored against it was **a figure about the textbooks**.

That caveat does not survive one fact: **the course's instructor is an author of
both books** --- Giovannina Albano, of *La prova scritta di geometria* (CUES
2011) and of *Algebra lineare* (CUES 2002), recorded in `data/MANIFEST.md`. The
conventions were measured from her own writing, so they are hers, and the figure
is about the course.

**What the argument does not close, stated once in the rubric and here.** There
are still no course notes. A delivery may differ from the book --- what is
written on a board is not what is set in type --- and nobody has checked that it
does not. The claim is that the source is the instructor's, not that lecture and
book coincide in every particular. `NotationProvenance.INSTRUCTOR` now documents
both routes to itself, because this one is an argument rather than a document.

**It strengthens the exclusions rather than weakening them**, which is the part
worth keeping. Six conventions sit in `excluded` because the sources use two
forms for one thing: vertical bars around a determinant 371 times against 68
uses of `det`, in the same book. Read as two textbooks disagreeing, that is a
mild embarrassment. Read as the instructor herself using both, it is much
stronger evidence that **there is no fixed convention there to score against**.
None of the six moves.

**Three checklist questions, closed** (`DA-DECIDERE.md` §5). Ruffini's rule is
added --- it appears twice in the exercise book and the index does not register
it, a gap in the index and not in the syllabus. The Cauchy--Schwarz inequality
is added too: it remains an instance of the structural under-coverage a
one-book index has, and adding it does not close that, but a student may ask a
question of theory and the system must cover it. The two Sarrus entries stay
**separate**: a theorem and a method are different things to invoke, which is
why `entry_id` carries the kind at all.

They live in `eval_sets/syllabus/entries_manual.yaml`, not in `checklist.yaml`,
for the reason the fourth alias tier lives outside it too: **the checklist is
generated, and a line written into it is a line the next rebuild deletes.** The
harvest reads the file, refuses an id the index already produces --- a
hand-written copy of a now-indexed entry is stale, and its aliases would
silently diverge --- and the count moves from 259 to 261.

**This is not the instructor's validation, and the file says so.** Three
decisions are not 259; `checklist.yaml` stays `corpus_derived` and
`load_checklist` still refuses it without `allow_provisional=True`. What closed
is a question, not the curation.

**The theory book's edition is closed by citing the ISBN we hold**
(`DA-DECIDERE.md` §6). The source was revised in 2003, the ISBN is 2002 and the
filename says `2ndEdition`; the discrepancy stays recorded as caveat 4 of
`data/MANIFEST.md` and is not chased further. It moves no result, and the cost
of leaving it open was that it appeared on every list of things to do.

**The checklist is validated too, by the author and not by the instructor**
(2026-09-07). Asked which of the 261 entries the course teaches, the answer was
all of them, and the argument is the same shape as the rubric's: the index was
written by the instructor for this course, so it is the course's content. It
closes **one** of D26's two caveats and not the other --- over-coverage is what
the argument contests, under-matching on wording is untouched, because the
matcher still works on names and aliases and a missing alias still inflates the
violation count.

The fields live in `eval_sets/syllabus/validation.yaml` and are **stamped** into
the generated checklist rather than typed into it, with a mandatory `basis`
recording the argument and its limit: a book may include for completeness what
it does not examine, and nobody has checked that this one does not. When the
instructor's own list exists, `validated_by` carries her name and that paragraph
gets shorter.

**Enforced in** `eval_sets/notation/rubric.yaml`,
`eval_sets/syllabus/entries_manual.yaml`, `eval_sets/syllabus/validation.yaml`,
`scripts/harvest_syllabus_draft.py` (`load_manual_entries`, `load_validation`),
and `evaluation/notation.py` (`NotationProvenance.INSTRUCTOR`). `tests/test_notation_rubric.py` and
`tests/test_provenance_gates.py` now plant a draft rather than relying on one
shipping --- three of the four gated artefacts are still drafts, and a suite
keyed to the shipped state goes quiet on each one exactly when it is adopted.

## D75. RQ1 gets a fourth arm, because a confounded comparison is not a larger result

**Status**: decided, 2026-09-07 by the author; built and **run 2026-09-08**
(`experiments/rq1_chunking/unit_overflow.yaml`, run `a9cee267aebe`), with D56
rewritten in the same change. `DA-DECIDERE.md` §11 had reserved it, and the
reason it was reserved is that it can destroy half of RQ1's current finding.

**It did, and more.** The price was accepted in advance; this is the invoice.
Ratio of fixed-size to structural unit recall, query `statement`, four budgets:

| budget | k | fixed / `unit_atomic` | fixed / `unit_overflow` |
|---|---|---|---|
| 1,024 | 5 | 5.76x | **2.95x** |
| 1,024 | 10 | 3.15x | **2.00x** |
| 2,048 | 5 | 1.56x | **1.08x** |
| 2,048 | 10 | 1.38x | **1.01x** |
| 2,048 | 50 | 1.16x | **1.07x** |

At the largest budget the gap is gone: 0.1720 against 0.1732 at 2,048/k=10. So
the finding D75 named as the price is the finding: **structural chunking does
not beat fixed size, and a large part of the apparent gap was the packing
policy.** What survives is smaller and better-founded --- fixed size still leads
at every budget below 2,048, and by 1.1--1.3x rather than by a factor of six.

**One cell moves the other way and is reported rather than dropped**: at 512/k=5
the overflow arm is *worse* than arm A (0.0038 against 0.0059), which widens the
ratio to 4.45x. At that cut-off arm A surfaces about two relevant units in 287
items, so the cell is noise with a decimal point --- which is the argument of
D81, and the reason this table carries its cut-offs.

**The confound, measured before the decision.** `unit_atomic` packs whole units
and stops *before* overflowing its budget, so an item that nearly fits is left
out. It fills the budget to about half --- 54%, 51%, 49%, 46%, 42%, 37% from
1,024 to 3,000 characters, on both books. The control arm
`unit_atomic_matched_fill`, the same arm at a budget where its mean chunk equals
the baseline's, recovers **30% to 58% of the gap** with fixed-size chunking. So
between a third and a half of what RQ1 reports today is the packing policy and
not structural chunking.

**The decision and its reason.** Build it. The author's argument settles this
case and the ones shaped like it: *a comparison that is faithful, or it is
useless.* A larger result obtained by leaving a foreign factor inside is not a
larger result --- it is one a reviewer dismantles by asking this exact question.

**The price, accepted rather than hidden.** RQ1's gap may shrink to nothing. If
it does, the finding becomes *structural chunking does not beat fixed size, and
the apparent gap was the packing policy* --- which is a result, and a more
defensible one than the present figure.

**The shape.** One rule more: take the unit that nearly fits, overflowing by a
declared limit. Boundaries stay on units, so it is not a return to arbitrary
cutting, and the arm is honest about being a third policy rather than a third
chunker.

**The limit, as built.** `overflow_allowance`, in characters, rescaled with the
budget by the sweep exactly as `overlap` and `couple_ceiling` are --- a parameter
expressed relative to the budget that does not move with it makes the arm a
different arm at each size. Its value is measured rather than chosen, and the
measurement is versioned in `scripts/rq1_overflow_evidence.py` rather than left
in a shell history: 25% of the budget, which recovers 51--70% of the units arms A
and B drop while bounding every chunk at 1.25x the baseline's. 50% would recover
85--93% and let this arm win by being handed more text, which is the confound it
was built to remove. Figures and the reasoning: D56.

**Two things the build deliberately did not do.** It did not delete
`unit_atomic_matched_fill`: that control answers a different question --- what the
gap looks like at *equal mean chunk length* --- and this arm answers what it looks
like at equal nominal budget with a better packer. And it did not change arms A
and B: `overflow_allowance` defaults to 0, which is the previous code path
character for character.

**D56 must be rewritten, not worked around.** It justifies exactly two arms one
rule apart, and that sentence stops being true with a third. Rewriting it is
part of this decision; leaving it standing while the code contradicts it is the
drift `tests/test_decisions_consistency.py` exists to catch.

**Enforced in** `chunking/unit_aware.py` and `experiments/rq1_chunking/`, with
the arm's overflow limit declared in its config --- a packing policy that lives
in a flag is a policy no manifest records --- plus
`scripts/rq1_overflow_evidence.py` for the value and
`tests/test_chunk_unit_aware.py` for the rule, its bound, and the byte-identity
of arm A at allowance zero.

## D76. `EQUATION_EQUIVALENCE`: a step of solving is not an identity

**Status**: decided 2026-09-07 by the author; **admitted 2026-09-08**, once the
probe answered the question below. The kind is now in `FORMALISABLE_KINDS`, the
`equation_solving` block is empty, and the emission subset is 35 of 36.

**The defect it removes.** `EQUALITY` asks whether two expressions are the same.
Most of what a solution writes is not that. "8z = 88, quindi z = 11" asserts that
two equations have the same solutions, and as identities both are false. The CAS
answered accordingly: **89 of the GAL run's abstentions are this shape**, and on
`h**2 = -1` it went further and **refuted a correct step** --- the determinant
vanishes exactly there. On U-MATH the same shape is the majority of 467
abstentions.

This is the class D14 could not have anticipated, because it is not a parsing
failure. The claim was well formed, the check was right, and the question was
the wrong one.

**The design, and its order is the argument.**

1. **Proportional residuals.** `8z - 88` and `z - 11` differ by a factor of 8,
   so the equations are equivalent exactly, with no solver involved. This is the
   common case and the only one decided cheaply.
2. **Both solution sets finite and equal**, via `solveset`.
3. **Otherwise ABSTAIN.**

**Refutation is permitted only from layer 2 and only between two explicit
`FiniteSet`s.** `solveset` returns a `ConditionSet` when it cannot solve and an
infinite set for a parametric family; reading either as "the answers differ"
would refute work the solver merely could not follow. **A kind introduced to
remove false refutations that manufactured its own would be worse than the
abstentions it replaced** --- those are at least honest.

It still refutes what is wrong: `2x = 4` against `x = 3`, and `x**2 = x` against
`x = 1`, which loses the root at zero and is the classic error of the very step
this kind checks.

**Where it declines by construction.** More than one unknown abstains and does
not attempt a system: that is `solution_set`'s question and it answers it with
the affine structure a system's answer has. Two implementations of one thing is
how they drift apart. A vacuous `0 = 0` on the right abstains, because every
equation is "equivalent" to it. Two identical equations are refused at
construction (D60's rule, on the one operand that holds both sides).

**The operands are the two sides as the step wrote them**, not a residual
`lhs - rhs`: asking the model to subtract is asking it to do the algebra the
claim exists to check, and a slip there would be indistinguishable from a slip
in the step.

**Why it is a candidate and not admitted** (D48). The round asks one narrow
question, and it is where this kind can do harm: *does the model reach for it
when the step is not a step of solving?* A wrong-kind emission here is not an
abstention --- it asks the CAS whether two equations have the same solutions
when the step asserted an identity, and that is a different assertion certified.
So the probe carries three controls beside the two positive cases: an identity
that must stay `equality`, a system that must stay `solution_set`, and a single
equation that must be declined.

**The answer, and it is the reason for admission** (job HPC 559584, local vLLM,
`--repeat 3`, **0 of 83 cases unstable** --- so these are stable verdicts and
not one call each):

| case | emitted |
|---|---|
| `solve-linear-one-unknown` | `equation_equivalence` |
| control: an identity | `equality` |
| control: a system | `solution_set` |
| `solve-parameter-vanishing` | declines |

**Neither control reached for it.** Both chose the kind they were supposed to,
and the hosted endpoint agreed case by case --- two serving stacks that differ
on much else (see the endpoint note in `STATO.md`) agreeing here is worth more
than either run alone. `solve-parameter-vanishing` declines, which costs
coverage and is exactly what the failure-shape criterion permits: no claim means
the step abstains, and D2 forbids reading that as wrong.

**What admission does not settle.** The probe measures whether the model *fills
the form*; it does not measure how often the kind fires on real material. That
figure comes from the next scored run, where `equation_equivalence` should take
a bite out of the 89 GAL abstentions of this shape --- and if it does not, the
kind cost a widening for nothing and that is a result too.

**Enforced in** `types.py` (`ClaimKind`), `verification/equations.py`,
`verification/schema.py` (`EquationSpec`, the tautology refusal),
`verification/symbols.py` (`scalar_symbols`), `verification/dispatch.py`,
`generation/prompted.py` (`FORMALISABLE_KINDS`, and `CANDIDATE_BLOCKS` emptied
by the admission), `prompts/generation/formalise.yaml`
v17 and `eval_sets/generation/probes.yaml` v10, with
`tests/test_verification_equations.py` pinning both the cases it decides and
every place it refuses to.

## D77. `angle_value` dichiara in quale unità è il suo scalare

**Status**: decisa 2026-09-07 dall'autore, su raccomandazione motivata dalla
misura sotto. `DA-DECIDERE.md` §13 la poneva; questa entry la chiude.

**Il difetto, misurato prima della decisione.** Sulla corsa GAL `48a7b57af39f`,
dei 10 claim `angle_value` refutati **cinque portano il coseno dove il campo
vuole l'angolo** — `sqrt(17)/17` contro `acos(sqrt(17)/17)` — e sono cinque
passi *corretti* refutati. Gli altri quattro sono errori veri (segni e valori
sbagliati), dove il CAS ha ragione e resta com'è.

**Non era un difetto di documentazione**, e questo esclude la correzione facile:
il prompt diceva «due vettori formano un certo angolo» e mostrava
`"scalar": "pi/2"`. Era chiaro. Il punto è che **gli esercizi affermano il
coseno** — il libro scrive `cos θ = -3/(sqrt(6) sqrt(14))` e si ferma lì — quindi
il modello trascriveva fedelmente un passo che l'IR non aveva modo di dire. È la
forma di D57, D59, D61 e D66: *un falso negativo che arriva da un buco nel
vocabolario e non da un controllo sbagliato.*

**La decisione.** Un campo, non un tipo: `scalar_is: "angle" | "cosine"`, assente
= `"angle"`. Il controllo si ferma un passo prima e confronta il coseno.

**Perché il campo e non un `ClaimKind` nuovo.** Un tipo nuovo si giustifica
quando l'asserzione è *diversa* — D66 esiste perché l'equivalenza per righe non è
l'uguaglianza. Qui l'asserzione è la stessa e cambia l'unità, quindi un tipo
accanto duplicherebbe la stessa cosa e obbligherebbe la sonda a misurare che il
modello non confonda i due. Il campo rafforza D14 invece di diluirlo: *quale*
grandezza si afferma diventa dichiarata invece che sottintesa, per la stessa
ragione per cui l'operatore è un campo.

**Dichiarato e non indovinato**, benché indovinare fosse disponibile: uno scalare
in [-1, 1] è *quasi sempre* un coseno. Leggerlo così deciderebbe l'asserzione
invece di controllarla, e riscriverebbe in silenzio il claim di chi intendeva
davvero un angolo piccolo in radianti.

**Nessuna corsa passata cambia**: l'assenza del campo significa `"angle"`, che è
ciò che ogni claim scritto prima intendeva. Le cifre `angle_value` prese sotto
`formalise.yaml` v15 e prima non si confrontano però con quelle prese da v16 in
poi, e il changelog del prompt lo dice.

**Un campo che un tipo non legge è rifiutato alla costruzione**, come un operando
di troppo e per la stessa ragione: accettare `scalar_is` su un `norm_value` lo
farebbe controllare come se non ci fosse.

**Resta scoperto l'angolo retta-piano.** `angle_value` parla di due vettori,
mentre «l'angolo fra r e π» è l'`arcsin` del coseno fra direzione e normale: è
un'altra asserzione e il campo non la copre. Un caso su dieci nella corsa, e la
scelta presa è **non costruirlo** finché una misura non dice che pesa di più.

**Enforced in** `verification/schema.py` (`ClaimEnvelope.scalar_is` e il rifiuto
del campo fuori posto), `verification/orthogonality.py` (`check_angle_value`),
`verification/dispatch.py`, `prompts/generation/formalise.yaml` v16.

## D78. La stessa domanda posta due volte: una misura che l'eval set regala

**Status**: costruita 2026-09-08. Non apre una scelta — misura una proprietà che
nessuno aveva guardato — quindi è registrata come strumento, non come bivio.

**Da dove viene.** Un problema del libro degli esercizi ha più sotto-domande
sullo stesso oggetto: `gal-p037-a`, `-b` e `-c` parlano della stessa matrice.
Ognuna diventa un item scorato a sé, con la **sua** chiamata al modello. Quando
due sotto-domande chiedono la stessa cosa — il determinante di quella matrice —
il modello la calcola due volte in modo indipendente, e le due risposte si
confrontano **fra loro**: senza riferimento, senza CAS che debba avere ragione,
senza persone.

È affidabilità test-retest, e cade fuori dalla forma del corpus invece di essere
stata progettata. Nessuna marginale la mostra: entrambe le risposte possono
essere verificate, entrambe astenute, o una per tipo, e in aggregato contano
come due righe qualunque.

**La misura, sulla corsa `48a7b57af39f`**: 25 domande poste in più di una
sotto-domanda, **5 con risposte discordi (20%)**.

**Non è rumore di campionamento, ed è la parte che conta.** Le corse RQ3 girano
a `temperature: 0.0`, e la sonda di emissione con `--repeat 3` sullo stesso
endpoint dà **0 casi instabili su 83**: stesso prompt, stessa risposta, tutte e
tre le volte. Le due chiamate di una discordanza differiscono nel *prompt*, non
nel seme — ogni sotto-domanda chiede un'altra cosa. Quindi il calcolo **non è
una funzione stabile del suo oggetto**: dipende da che altro si sta chiedendo.

Il caso da tenere: `gal-p037` calcola lo stesso determinante tre volte, `h - 2`
due volte (verificato) e `(h-1)**2` una (astenuto). Il valore vero è `h - 2`.

**Tre scelte di disegno, dichiarate perché cambiano il numero.**

*Quali tipi contano*: solo quelli in cui la risposta è **determinata dalla
domanda**. `ROW_EQUIVALENCE` è escluso benché `types.py` lo elenchi fra i value
claim — quel commento risponde a un'altra domanda (*esiste un riferimento?*) e
le due liste non coincidono: ogni matrice riga-equivalente va bene, quindi due
riduzioni intermedie diverse sono entrambe corrette. Includerlo alzava il tasso
di dieci punti contando una libertà legittima come contraddizione.

*Cosa è la domanda*: tutto tranne l'operando che porta la risposta, che
`ANSWER_OPERAND` (D28) già dichiara per ogni tipo. Non una lista scritta a mano.

*Come si confrontano due risposte*: **semanticamente, chiedendo al CAS**. Su un
confronto testuale due discordanze su quindici erano spaziatura — `"h*(1-h)"`
contro `"h*(1 - h)"` — cioè il 13% del risultato era il modo di scrivere.

*Cosa non è una ripetizione*: due claim dello **stesso** item sono due passi di
una derivazione, non due risposte alla stessa domanda. Esclusi dal tasso e
contati a parte; erano 5, e senza l'esclusione il tasso saliva.

**Cosa la misura NON dice.** Due risposte discordi dicono che almeno una è
sbagliata, mai quale; due concordi non dicono che siano giuste. È il prezzo
esatto del vantaggio — nessun riferimento serve — e va scritto accanto a ogni
cifra che ne esce.

**Non separa** "il modello ha calcolato due cose diverse" da "ha scritto la
stessa cosa in due modi che il verificatore legge come oggetti diversi"
(`i*sqrt(2)` contro `I*sqrt(2)`: la prima è un simbolo libero, la seconda
l'unità immaginaria). E non deve: a valle le conseguenze sono le stesse.

**Perché entra nella tesi.** La letteratura su cui il capitolo 2 si appoggia
descrive una *soglia* — sopra una certa dimensione i modelli confabulano. Questa
è un'altra cosa: **stessa difficoltà, stesso oggetto, esito diverso, dentro una
sola corsa deterministica.** È varianza, non una soglia, e non si toglie né
scegliendo un modello migliore né restando sotto la soglia. È un argomento in
più — indipendente da quelli già raccolti — per cui la verifica deve essere
esterna al generatore.

**Enforced in** `scripts/rq3_consistency.py` e `tests/test_rq3_consistency.py`.

## D80. Si firma ciò per cui qualcuno può garantire

**Status**: decisa 2026-09-08 dall'autore. Chiude `DA-DECIDERE.md` §12, l'ultima
voce rimasta di quella sezione.

**La domanda.** Sedici caricatori di artefatti curati, due cancelli possibili —
un opt-in per accettare una bozza, una firma che dice «una persona ha letto e
garantisce» — e due voci che nessuno aveva argomentato: i **cue di attribuzione**
(D37) e la **rubrica del giudice** (D24). Entrambe con l'opt-in sulla bozza,
entrambe senza firma, entrambe marcate `REVIEW` nella tabella di
`curation.py` perché sparire in silenzio sarebbe stato decidere senza decidere.

**Il principio.** Una firma non è una formalità: afferma che **una persona ha
letto l'artefatto e ne risponde**. Quindi si richiede dove qualcuno può
effettivamente garantire, e non si richiede dove garantire sarebbe affermare
qualcosa che nessuno sa.

**Le due voci sembravano la stessa domanda e non lo sono**, ed è questo il
contenuto della decisione più delle due risposte:

- **Cue di attribuzione — nessuna firma, e non come rinvio.** Il paper baseline
  (`schorcht2026onesize`) non è in questo repository: i cue sono stati *scritti*
  e non trascritti. Nessuno può garantire che rispecchino il baseline, quindi
  una firma affermerebbe una cosa falsa — che è peggio dell'assenza di firma,
  perché una firma si legge come una verifica avvenuta. `provenance: draft` è
  già lo stato onesto, e ogni cifra prodotta sotto porta il caveat. Se il paper
  arriva, la provenance diventa `baseline_mirrored` e la domanda si riapre
  allora.
- **Rubrica del giudice — firma richiesta, non ancora ottenibile.** D24 vuole la
  rubrica validata contro la codifica umana, e quella codifica è l'audit che
  chiude RQ3. Non è una domanda aperta: è **una sequenza**. La firma arriva dopo
  l'audit, e fino ad allora il flag di bozza registra esattamente ciò che manca.

La differenza in una riga: sui cue una firma **non potrà mai** essere data
sull'evidenza attuale; sulla rubrica **non può essere data ancora**. Una regola
sola ne avrebbe sbagliata una delle due.

**Perché il prompt resta senza firma** (voce già decisa, e ora coerente con il
principio invece che per analogia): un prompt è uno strumento che RQ5 tiene
fisso, versionato e digerito nell'hash di config. Non è un giudizio su cui
qualcuno debba mettere il nome — è una cosa che si riproduce, non una di cui si
risponde.

**Il test che teneva aperte le due voci ha fatto il suo lavoro e va riscritto,
non cancellato.** `test_the_open_ones_are_still_open` fissava esattamente quei
due caricatori come aperti, così che la loro sparizione fosse una decisione; ha
fallito nel commit che li ha decisi, che è precisamente ciò per cui esisteva. Ora
asserisce che **non resta nulla di aperto** — e un elenco vuoto è anche ciò che
restituisce un controllo rotto, quindi la regola è tenuta su da un positivo
piantato, come `test_package_claims.py` fa per la guardia che ha finito i casi
veri.

**Enforced in** `src/linalg_rag/curation.py` (le due `rationale`, che ora citano
questa decisione invece di dichiararsi non argomentate) e
`tests/test_curation_gates.py` (`test_nothing_is_left_open` più
`TestAPlantedReviewIsCaught`).

## D79. RQ1 reports the cold query, and the chapter label is a control

**Status**: decided 2026-09-08 by the author. `DA-DECIDERE.md` §2 had held it open
since the query formulation was first declared.

**Where it comes from.** Until 2026-09-05 the query was the problem statement,
squeezed and cut at 1,500 characters, written inline. Nobody had chosen it: it is
the obvious thing to write, and it entered the first measurement as a default
rather than as a decision. Declaring it made the choice visible without taking
it --- `statement` and `statement_and_topic` measure different things, and the
number moves with the choice.

**The cost was already measured**, same index, same 287 items, budget 1,024:
`statement` gives 0.0719 unit recall@5 and 0.1230@10; `statement_and_topic` gives
0.0907 and 0.1529, at practically identical retrieved volume. And it is **not a
confound between arms**: the topic lifts every arm, so RQ1's ordering does not
depend on the formulation. The level moves; the ordering does not.

An earlier draft of this paragraph said the conclusion was "fixed size beats
structural chunking by roughly a factor of six". That ratio is one cell ---
1,024 characters, k=5 --- and D81 retires it: on the same arm and the same budget
it is 3.15x at k=10 and 1.32x at k=50.

**The correction that decided the case.** The `topic` is not a semantic
annotation of the item, and it was described as one here for weeks. It is
`topic_at(chapters, char_start)` in `scripts/build_gal_evalset.py`: the slug of
the exercise book chapter the item **falls in**, assigned by character offset.
Five values over 312 items, 118 in one of them. And the relevance judgements are
the theory recalls of that **same book** (D55), which sit in that same chapter.
So `statement_and_topic` moves two things at once: the general vocabulary the
notation-dense statement lacks, and a **five-bin locality label read off the gold
document**.

**The control that separates them.** `statement_and_permuted_topic` in
`scripts/rq1_retrieval.py` --- every item given a deliberately wrong chapter
label, permuted from a declared seed --- is runnable and is never a scored
figure: `QUERY_FORMULATIONS` stays the scorable set, `DIAGNOSTIC_FORMULATIONS`
holds this one, every row it produces carries `diagnostic_only`, and the manifest
says so. If the gain survived a wrong label, the topic was supplying vocabulary;
if it collapsed, the topic was selecting a chapter.

**It collapsed, and on every arm.** Unit recall@5 at budget 1,024, from the
sweep of 2026-09-08 (one allocation, one GPU, `embedding_device: cuda:0` on every
row):

| arm | `statement` | `+ topic` | `+ permuted topic` |
|---|---|---|---|
| baseline fixed | 0.0719 | 0.0907 | **0.0601** |
| `unit_atomic` | 0.0125 | 0.0155 | **0.0071** |
| `unit_couples` | 0.0125 | 0.0155 | **0.0071** |
| `unit_overflow` | 0.0243 | 0.0250 | **0.0177** |

A plausible but wrong chapter label is **worse than no label at all**, in all
four. Vocabulary does not explain that --- a wrong chapter of the same book is
still linear-algebra vocabulary --- and steering does: the label points, and
pointing at the wrong place costs. Four arms agreeing is what makes this a
property of the label rather than of one chunking policy.

**The topic's own gain is not uniform, and that is the second reading.** It is
+26% on the baseline and +3% on `unit_overflow` (0.0250 against 0.0243). An arm
that already retrieves better gains least from being told where to look, which is
what a locality hint should do and what a vocabulary supplement should not.

**The decision.** `statement` is what RQ1 reports. `statement_and_topic` stays
runnable as a **declared sensitivity condition**, reported once as a table across
arms, never as the headline. Three reasons, strongest first:

1. *RQ1 measures chunking, not retrieval.* The query is a nuisance parameter, and
   the defensible value for one is the value with the fewest ingredients to
   justify: the item's own text against the corpus text, and nothing else.
2. *The architecture puts retrieval under the agent's control.* What formulates
   the query is therefore the agent, which is RQ2's object. If RQ1 hands itself a
   made-by-hand approximation of what the agent would supply, it consumes the
   headroom RQ2 exists to demonstrate --- the improvement is already inside the
   baseline. Kept cold, the two questions **compose**: RQ1 says what chunking
   buys with the most naive query, RQ2 says what the agent's formulation adds on
   top. The topic's gain then becomes **evidence for RQ2's premise** rather than
   a higher level in a table.
3. *No RQ1 absolute is reportable anyway* --- the packer fills to 59% (D75), the
   judgements are a proxy (D55), one arm is judged. Raising the level by 26% buys
   something that cannot be cited.

**What this does NOT say.** Not that the topic fails to help: it helps, and it is
measured. Not that RQ1 found something about retrieval: the ordering of the arms
is identical under both conditions, so the choice moves the level and not the
result. And it does not close query formulation in general --- it closes it *for
RQ1*.

**The sentence for the thesis**, because the question in the viva is "why did you
measure it that way?":

> RQ1 measures the effect of chunking, so the query is held to the item's own
> text: it is the only formulation that introduces no information from outside
> the query. The item's chapter label was tested as a sensitivity condition and
> raises every arm by about a quarter without changing their ordering, so the
> conclusion is not a property of the query. Query formulation is RQ2's object,
> where the agent produces it.

**Enforced in** `scripts/rq1_retrieval.py` --- the `--query` default,
`QUERY_FORMULATIONS` against `DIAGNOSTIC_FORMULATIONS`, `permute_topics` and
`PERMUTED_TOPIC_SEED` --- and `tests/test_rq1_runner.py`, which fails if the
default moves or if the two sets touch.

## D81. No RQ1 ratio travels without its budget, its cut-off and its embedder

**Status**: decided 2026-09-08, on evidence from the first full sweep. Not a
design choice --- nothing about the experiment changes --- but a **reporting
rule**, recorded here because the number it retires had already reached four
files.

**What happened.** "Fixed size beats structural chunking by roughly a factor of
six" was written in `STATO.md`, `DA-DECIDERE.md`, these notes and, for one day,
in D79. It came from a real measurement: 0.0719 against 0.0125 unit recall,
budget 1,024, cut-off 5. The first sweep to vary the cut-off shows what that
figure is:

| budget | k=5 | k=10 | k=50 |
|---|---|---|---|
| 256 | 2.10x | 2.03x | 1.26x |
| 512 | 2.85x | 2.74x | 1.36x |
| 1,024 | **5.76x** | 3.15x | **1.32x** |
| 2,048 | 1.56x | 1.38x | 1.16x |

The same arms, the same corpus, the same judgements: the ratio runs from 1.16x
to 5.76x depending on two parameters, and the cell that entered the prose is the
extreme one. It got there because the early runs were invoked with `--ks 5 10`
--- the way the command happened to be typed --- and not because anyone chose a
cut-off. That is the same failure as the query formulation (D79): a parameter
that entered as a default and was reported as a result.

**Why the extreme cell is also the least trustworthy.** At 1,024/k=5,
`unit_atomic` scores 0.0125 over 287 items --- about **three items**. A ratio
whose denominator is three items is not a factor of six; it is noise with a
decimal point. The rate is stable where the counts are large, and there the arms
are close: at k=50 no budget separates them by more than 1.36x.

**A THIRD PARAMETER, added 2026-09-09 by the run that was meant to confirm the
result.** RQ1's third clause --- does the ranking survive a change of embedding
model? --- was answered with `Snowflake/snowflake-arctic-embed-l-v2.0`, the same
four arms and four budgets with only `embedding_model` replaced
(`experiments/rq1_embedder/`, one allocation, `cuda:0` on every row). **The
ordering survives**: fixed size leads at every budget and every cut-off under
both models. **The ratio does not.**

| budget / k | fixed / `unit_atomic`, bge-m3 | with arctic |
|---|---|---|
| 1,024 / 5 | **5.76x** | **2.41x** |
| 512 / 5 | 2.85x | 2.73x |
| 1,024 / 10 | 3.15x | 2.05x |
| 2,048 / 10 | 1.38x | 1.22x |

So the cell that produced "a factor of six" produces 2.4 under a different
encoder of the same size and the same tokenizer. The rule below gains a third
term, and the reason is the same one it already had: a number quoted bare
describes one cell of a three-parameter surface.

**And the level rises unevenly, which is the finding rather than the caveat.**
At 1,024/k=5 arctic lifts the baseline by **+32%** and `unit_atomic` by
**+216%**. A better encoder helps the structural arms disproportionately, which
reads as: their chunks were semantically coherent and *badly embedded* on
notation-dense text. Part of what RQ1 measured as a chunking gap was a property
of the encoder.

**One cell inverts, and it is the only one that ever favoured structure.** At
2,048/k=20 `unit_overflow` beat fixed size under bge-m3 (0.3039 against 0.2975)
and does not under arctic (0.3173 against 0.3353). Three further sign changes at
256/k=1 are not inversions: they are ties at zero, where 0.0017 is one item in
287.

**The rule.** Every RQ1 ratio, in prose or in a caption, carries the budget, the
cut-off **and the embedding model** it was computed at. The bare form is
retired, and where the old figure appeared it is replaced by the qualified
statement rather than by a different bare number --- which is how the
1,107,887-character corpus survived for weeks: a wrong number backing a true
conclusion has nothing to trip over.

**What it does not say.** Not that fixed size fails to lead: it leads at every
budget and every cut-off measured. It says the *size* of the lead is a joint
property of the budget and the cut-off, so a single number describing it is a
number about one cell.

**Enforced in** `scripts/make_tables.py`, where the budget is a column rather
than a caption, the caption states the rule, and rows flagged `diagnostic_only`
are dropped rather than tabled --- **dropped and not refused**, which was a
correction made the same day: one run scores the reported condition, the
sensitivity condition and the control against a single index, so refusing the
file made the documented recipe impossible and left the table generatable only
from a hand-filtered copy in a temp directory. That is the unrepeatable step the
script exists to remove. Also
`tests/test_make_tables.py`, whose `test_the_budget_is_a_column_a_reader_can_see`
fails if the budget stops being rendered. Prose cannot be enforced mechanically, which is why the rule is
written here and the retraction is left standing in D75 and D79 rather than
tidied away.


## D84. Le tecniche di prompting non entrano, e PAL ha bisogno di una risposta nel testo

**Status**: decisa 2026-09-08 dall'autore. Non cambia codice: registra perché tre
alternative note non sono state prese, e in un caso perché la risposta va scritta
nel capitolo invece che lasciata al lettore.

**La domanda.** Il generatore sbaglia i conti — determinanti, polinomi
caratteristici, riduzioni a scala. Chain-of-thought, self-consistency e
program-aided language models sono le tre risposte standard. Perché non si usano?

**Chain-of-thought c'è già.** Il generatore scrive passi numerati e li sottopone
al verificatore uno per uno: quello *è* CoT, e la verifica per passo esiste
proprio perché la catena è esplicita. Non c'è niente da aggiungere.

**Self-consistency è incompatibile con il disegno, in due modi.** Le corse girano
a `temperature: 0.0`, e la sonda di emissione con `--repeat 3` ha misurato **0
casi instabili su 83**: campionare *k* volte a temperatura zero dà *k* volte la
stessa risposta. Servirebbe alzare la temperatura, il che rifà da capo ogni cifra
raccolta.

Il secondo modo è più serio: self-consistency è un **intervento sul generatore**,
cioè ciò che RQ2 misura. Metterlo qui dentro darebbe a RQ2 una baseline che
contiene già il miglioramento che deve dimostrare — la stessa trappola che D79
evita tenendo la query di RQ1 fredda.

**Program-aided è la domanda vera, e va affrontata nel testo.** Se il modello
scrive Python e qualcuno lo esegue, gli errori aritmetici spariscono: un
determinante calcolato da `numpy` è giusto. È un'obiezione buona e una commissione
la farà.

**La risposta è misurata, non argomentata.** PAL non elimina il problema, lo
**sposta dall'aritmetica alla formalizzazione** --- e la formalizzazione è
esattamente il passo che questo repository ha misurato fallire. La codifica cieca
della corsa definitiva ha trovato, fra le refutazioni, formalizzazioni storte di
passi veri: un `solution_set` con la soluzione particolare sbagliata, un
`matrix_equality` fra una matrice e il suo doppio, un `eigenvalues` emesso su un
passo che calcolava un prodotto vettoriale. Sono lo stesso errore che PAL
commetterebbe scrivendo il codice.

**Il caso che chiude l'obiezione** sono i due item con un prodotto scalare
**pesato** dichiarato nell'enunciato (`u·v = u₁v₁ + 2u₂v₂ + 2u₃v₃`), dove il
modello ha calcolato con quello standard. In uno dei due la soluzione si
contraddice da sola un passo dopo. PAL scriverebbe `np.dot(u, v)` e sbaglierebbe
**identicamente, senza che nulla lo segnali**, perché il codice sbagliato si
esegue senza errori. Un esecutore certifica che il programma gira, non che sia il
programma giusto.

Il paragrafo del capitolo dice quindi *«PAL sposta il fallimento dove lo abbiamo
misurato, e lì un esecutore non aiuta»*, non *«PAL non serve»*. La differenza è
che la prima è sostenuta da casi e la seconda no.

**Cosa NON si afferma.** Che PAL non migliorerebbe niente: gli errori aritmetici
li toglierebbe davvero, e sono la maggioranza di quelli classificati. Si afferma
che la classe *residua* --- il modello formalizza una cosa diversa da quella che
il passo dice --- sopravvive al cambio di rappresentazione, e che è la classe che
nessun esecutore intercetta. Chi volesse smentirlo ha una misura da fare, non un
argomento da opporre: far scrivere codice al modello sugli stessi item e contare
quante volte il codice risolve il problema sbagliato.

**Enforced in** nulla, e non potrebbe: è un'alternativa non presa, non un
comportamento del codice. Vive in questa entry e nel capitolo, ed è la ragione per
cui l'entry esiste --- un'alternativa scartata senza traccia si ripresenta come
domanda in sede di discussione.

*(Nata come D82, rinumerata due volte lo stesso giorno. Due sessioni scrivevano
nello stesso working tree e hanno prodotto due entry con lo stesso numero, poi le
hanno rinumerate entrambe nello stesso momento e sono ricollise. La regola
applicata in entrambi i casi: **tiene il numero l'entry che il codice cita**, e
si sposta l'altra --- dieci citazioni fra `scripts/`, `experiments/` e `tests/`
contro nessuna. Da qui è nata la guardia in
`tests/test_decisions_consistency.py`, che ha preso la seconda collisione due
minuti dopo essere stata scritta.)*

## D83. The RQ3 runs measure the system WITHOUT retrieval, and stay valid as that

**Status**: recorded 2026-09-08, prompted by the author while the retrieval-fed
arm was being built. Not a choice --- nothing about the experiment changes ---
but a **statement of what the existing measurements are**, written before the new
arm exists rather than after, because after is when a substitution happens by
omission.

**Numbered 83 because 82 was claimed twice.** Two sessions wrote a `D82` within
hours on 2026-09-08 --- this entry and the one on prompting techniques, now D84
--- and the record carried both while every consistency check stayed green:
`declared_headings` returns a *set*, so the two collapsed into one element and
nothing could see them. **There is no D82**, and this paragraph is the reason a
reader looking for it finds an explanation instead of a gap.
`tests/test_decisions_consistency.py::TestEveryNumberIsClaimedOnce` now reads the
headings as a list, and its falsification plants a duplicate because the
repository no longer has a live one.

**The fact.** `experiments/rq3_gal_final/config.yaml` says it plainly in a
comment: *"NESSUN RETRIEVAL. Gli stage `embedding_model` e `retriever` non hanno
nulla di registrato, quindi questo risolve dalla conoscenza propria del modello.
E' il braccio di controllo di RQ1, non il sistema di cui parla la tesi, e ogni
cifra che ne esce deve dirlo."* Every RQ3 figure quoted in this repository ---
runs `ac369148fecd`, `48a7b57af39f`, `08f1b7dc474b` --- was produced by a
generator that retrieves nothing.

**And the caveat was in exactly one comment.** A search of `STATO.md` and
`DECISIONS.md` for it found nothing: the config told the truth
and no document repeated it, so every figure in the prose read as a figure about
*the system*. The system this thesis is about retrieves.

**What follows, in three parts.**

- *The runs stay valid and are not repeated.* They are the **control arm**: what
  the generator, the CAS and the judge do with no retrieved context. RQ1's
  downstream half needs exactly that comparison, and so does RQ2, whose baseline
  is retrieval at a fixed pipeline position rather than none at all.
- *What changes is how they are cited.* An RQ3 figure travels with the sentence
  "system without retrieval". Without it the number describes something that was
  never measured.
- *The retrieval-fed arm is an ADDITION, never a replacement.* Swapping the
  generator inside the RQ3 config would leave RQ3 describing a system that no
  longer exists, and its recorded figures attached to a configuration that no
  longer produces them.

**How the separation is held.** `experiments/rq1_downstream/` carries its own
`experiment_id` per arm (`rq1_downstream_*`), so results and checkpoints live in
their own directories. That matters concretely: `evaluate_gal` resumes from a
checkpoint keyed on the experiment and the config hash, and two conditions
sharing one would **merge into a single measurement, silently, mid-run**. The
downstream checkpoint additionally carries the chunk budget and the cut-off,
because neither is in the config --- both are command-line flags, so two runs of
one arm at different `k` hash identically and the second would resume the first.
It is the shape of defect `--sizes` had against the no-overlap control.

**A defect this entry caught, worth keeping because of how it arrived.** The four
downstream configs were composed by copying RQ3's component blocks, and the
comment above travelled with them --- so for an hour four files whose entire
purpose is retrieval declared "NESSUN RETRIEVAL" in a versioned comment. Not a
wrong measurement: a true sentence that outlived the context making it true,
carried by a copy-paste. `tests/test_rq1_downstream.py` now refuses a downstream
config whose `agent` block claims to have no retrieval.

**Enforced in** `experiments/rq1_downstream/` (distinct `experiment_id` per arm),
`scripts/rq1_downstream.py` (the checkpoint path, which cannot collide with
RQ3's), and `tests/test_rq1_downstream.py`, which pins both the distinctness and
the absence of the inherited claim.


## D85. Un'etichetta ambigua si scioglie a valle, non nel verificatore

**Status**: decisa 2026-09-09, mentre si leggevano le astensioni della corsa GAL
definitiva. Cambia solo la reportistica: nessuna riga di nessuna corsa si muove.

**Il problema.** `AbstentionReason.UNSUPPORTED_CLAIM_KIND` arriva al CSV da due
posti diversi, che implicano lavori opposti:

* `dispatch.verify_claim` non trova un handler per il tipo. Il verificatore è
  parziale, e D15 vuole che si veda nella decomposizione. Allargare la grammatica
  toglie queste righe;
* un handler **c'è** e declina la forma di quel claim --- `check_equation_equivalence`
  su un claim che dichiara più di un'incognita, perché un sistema è la domanda di
  `solution_set`. Allargare la grammatica non tocca queste righe affatto.

Lette insieme dicono *«serve più grammatica»* dove la grammatica non c'entra.
Sulla corsa GAL definitiva le due letture danno **51 e 0**: ogni singola
astensione sotto quell'etichetta è un handler che ha declinato, e nessuna è un
tipo mancante. Su U-MATH, 23 e 0.

**Perché non si aggiunge un `AbstentionReason`.** Sarebbe la correzione naturale,
e renderebbe le corse chiuse **non riproducibili dal loro stesso codice**: il CSV
porterebbe un valore che quella versione del verificatore non poteva scrivere, e
chi rieseguisse la corsa dal commit del manifesto otterrebbe righe diverse dalle
tabelle. La regola che vale qui è quella di `docs/DELIBERATE.md`: la correzione
di un bug cambia un numero perché il vecchio era falso, il cambio di una domanda
lo cambia perché è cambiata la domanda --- e questo è il secondo caso, con in più
il costo della riproducibilità.

**Dove vive invece.** `scripts/rq3_abstentions.py` legge l'output com'è e chiede
**al codice** quali tipi il dispatch decide (`supported_claim_kinds`), che è la
stessa fonte da cui la distinzione nascerebbe se stesse nel verificatore. Non si
ancora al testo di `detail`, che è prosa scritta dal check e cambia con una
riformulazione. Quando un `AbstentionReason` nuovo verrà introdotto, sarà per le
corse successive e questa lettura resterà valida per le precedenti.

**Cosa NON fa**, e sono gli stessi due rifiuti delle altre letture di RQ3:
nessun totale fra strati (D1) --- un claim il cui item non ha strato finisce in
una riga *senza strato* invece che in uno strato qualunque --- e nessun tasso,
perché un passo che non ha prodotto claim non è un'astensione ma una mancanza di
copertura, che conta `scripts/rq3_coverage.py`.

**Enforced in** `scripts/rq3_abstentions.py` e `tests/test_rq3_abstentions.py`,
che tengono la distinzione ancorata al dispatch (`reading_of`) e falsificano
l'ancoraggio al `detail`.

## D86. La stratificazione è chiavata per variante e letta per item

**Status**: difetto trovato e corretto il 2026-09-09, sulla corsa UGMathBench
definitiva `84b2195494f4` --- 496 item, `complete: true`, sei ore di A100 --- che
è finita e ha scritto `report: null`.

**Il difetto.** `eval_sets/ugmath/strata.yaml` è chiavato per **variante**
(`Linear_algebra_0000:v1`), e ha ragione: la corsa risolve una variante per volta
e ne esistono tre per item. `ugmath_correctness_records` scrive una riga per
**item**, e ha ragione anche lei: D9 dice che le tre varianti sono un item solo e
`effective_accuracy` è una cifra sola su tutte e tre. Le due cose non si
incontravano. Il join cercava `Linear_algebra_0000` fra chiavi
`Linear_algebra_0000:v1`, non trovava nulla, e D35 rifiutava correttamente di
riportare una partizione che nessuno aveva completato.

**Nessun guardiano lo ha preso, e vale la pena dire perché.**
`tests/test_shipped_strata.py` teneva il file contro le varianti *e la sua
docstring affermava che `require_stratum` è chiamata con quegli id*. Non lo è:
le uniche due chiamate sono con gli id degli item. Il test verificava un lato
della corrispondenza contro un'ipotesi sull'altro lato che nessuno aveva mai
controllato --- e la sua docstring diceva «il difetto che questo test prende
costa una corsa intera a scoprirlo altrimenti». È costata una corsa intera.

**La correzione**: `evaluation/strata.collapse_to_item`, che legge una partizione
curata all'unità che il report usa. **La regola è quella di D3, applicata alla
partizione invece che a un esito**: vince la variante più debole, perché
`effective_accuracy` è `True` solo se *ogni* variante è verificata, e quindi la
riga di un item non può essere certificata meglio della sua variante meno
certificabile. Non deriva nulla da un output di corsa, che è ciò che D35 vieta:
riduce una curatela, non ne inventa una.

**Due item hanno varianti di strato diverso**, non uno --- `Linear_algebra_0044`
(la v2 è tipata `OE` con riferimento «NO SOLUTION») e `Linear_algebra_0306` (la
v3 non porta risposte: riga malformata). L'intestazione del file ne dichiara uno
solo; il conteggio ora è in un test invece che in un commento. Il secondo
finisce in `not_verifiable` per un difetto di dati, che è esattamente ciò che
`ugmath_exclusions` rifiuta di fare per gli altri due item esclusi: **se
l'autore preferisce, va escluso a monte come quelli** --- lo dice il file stesso.
Restava da decidere e ora è visibile.

**La tabella è stata ricostruita senza rifare la corsa.**
`scripts/rq3_rebuild_correctness.py` rilegge `results_ugmath.csv` e riesegue solo
il join, con lo stesso codice che la corsa avrebbe usato. Non ricalcola nessun
verdetto e non chiama né il modello né il CAS: se lo facesse sarebbe una corsa
nuova con l'identità di quella vecchia. I due file riscritti dichiarano
`rebuilt_by`, così non si confondono con quelli che la corsa ha scritto da sé.
Rifare sei ore di GPU su un cluster condiviso per ricostruire un dizionario non
è una scelta difendibile.

**Cosa questo NON risolve**, ed è più grave del difetto: questa gamba non scrive
`claims_ugmath.csv`. D65 e D67 --- *una refutazione si conserva, non si conta* ---
sono stati applicati a GAL e poi a U-MATH, mai qui. La corsa riporta **1.198
varianti refutate su 1.488** e nessuna di esse è ispezionabile: non si può
auditare (D24), mostrare, né distinguere da un difetto del verificatore. È la
stessa frase di D65, sulla terza gamba. **Nessuna cifra UGMathBench è
riportabile** finché quelle righe non esistono, e farle esistere richiede una
nuova corsa.

**Enforced in** `src/linalg_rag/evaluation/strata.py` (`collapse_to_item`),
`src/linalg_rag/evaluation/benchmarks.py` (`ugmath_correctness_records`),
`scripts/rq3_rebuild_correctness.py`, `tests/test_shipped_strata.py`
(`TestTheVariantKeysReachTheReport`) e `tests/test_correctness_records.py`.

## D87. The second embedding model, and what it says about the first result

**Status**: chosen and run 2026-09-09. RQ1 asks its question three ways ---
retrieval metrics, downstream correctness, and *"does the ranking survive a
change of embedding model?"* --- and all six configs declared `BAAI/bge-m3`, so
the third clause had never been asked.

**The candidate is chosen by D53's criterion, not by reputation.** That entry
picked bge-m3 on a measurement: this corpus runs about 0.46 tokens per
character, so a 512-token model truncates asymmetrically across RQ1's arms and
the sweep would measure tokenisation while reporting chunking. Re-applied by
`scripts/rq1_embedder_evidence.py`, over the real chunks at four budgets:

| model | context | 256 | 512 | 1,024 | 2,048 | `trust_remote_code` |
|---|---|---|---|---|---|---|
| `BAAI/bge-m3` | 8,192 | 0% | 0% | 0% | 0% | no |
| `intfloat/multilingual-e5-large` | 512 | 0% | 0% | 7.8% | 46.2% | no |
| `Alibaba-NLP/gte-multilingual-base` | 8,192 | 0% | 0% | 0% | 0% | **yes** |
| `Snowflake/snowflake-arctic-embed-l-v2.0` | 8,192 | 0% | 0% | 0% | 0% | no |

`multilingual-e5-large` is the obvious contrast --- the other large multilingual
family --- and it is **disqualified by the argument that chose bge-m3**.

**Between the survivors the criterion is not accuracy.** `arctic-embed-l-v2.0`
is taken because it does not require `trust_remote_code` and
`gte-multilingual-base` does. That flag executes code fetched from the Hub:
pinnable to a revision, but still arbitrary code inside a pipeline that has to
be reproducible months from now, and the first model needs none. A *second*
model should not introduce that cost.

**Three properties verified by loading it**, not read off the model card:
dimension 1,024 --- the same as bge-m3, so the two indexes have the same shape
and the comparison does not smuggle in a change of dimensionality; context
8,192; and **norm 1.0000 under `normalize_embeddings=False`**, because its final
module is a `Normalize`, exactly as bge-m3's is. The tokenizer is the same XLM-R
for all four candidates, measured at 0.458 tokens per character each --- stated
as a property rather than a coincidence, because it means the comparison
isolates the **encoder**.

**What the run found belongs to D81** and is recorded there: the ordering
survives, the ratio does not, and the level rises far more for the structural
arms than for the baseline.

**A figure this entry corrected in passing.** The truncation numbers were first
taken in a scratchpad and written into the config as 38.8% and 98.5% at 1,024
and 2,048; the versioned reproducer says 7.8% and 46.2%. The conclusion is
unchanged --- the model is still disqualified --- which is precisely why the
error would have survived. D53 records 11.7% and 98.1% for the same model, and
that is not a contradiction either: it predates D54, when a chunk still filled
its budget. With region-wise exclusion the median chunk at a 2,048 budget is
about 1,060 characters, roughly 485 tokens, which sits just under a 512-token
limit.

**Enforced in** `experiments/rq1_embedder/` (four arms differing from
`experiments/rq1_chunking/` in `embedding_model` alone),
`scripts/rq1_embedder_evidence.py` for the table above, and
`hpc/rq1_sweep.sbatch`, whose `ARMS_DIR` runs one procedure over both sets
rather than a second copy that would drift.


## D88. Anche la terza gamba conserva le sue refutazioni

**Status**: decisa e implementata il 2026-09-09, dopo che la prima corsa completa
di UGMathBench ha riportato **1.198 varianti refutate su 1.488** senza
conservarne nessuna. Richiede una corsa nuova: le righe non esistono in quella
fatta.

**È D65 che arriva sulla terza gamba due mesi dopo.** *Una refutazione si
conserva, non si conta*: un `cas_refuted: 2` senza il claim dietro non si può
auditare (D24), mostrare, né distinguere da un difetto del verificatore. È stato
applicato a GAL (D65), poi a U-MATH (D67), e mai qui --- e questa gamba è quella
dove serviva di più, perché l'80% delle sue varianti risulta refutato contro il
15% di GAL, e quando su U-MATH le righe sono esistite **tutte e otto** le
refutazioni si sono dissolte all'ispezione (unità di misura cadute,
arrotondamenti che il problema stesso chiedeva, formalizzazioni storte).

**Una colonna nuova, e non è cosmetica**: `BenchmarkClaimRow.check` dice quale
delle due domande ha prodotto la riga --- `step` per la verità interna
(`verify_step`), `answer` per il passo finale contro il riferimento
(`verify_answer`, D28). Si combinano sotto D3 in un esito solo, e dopo la
combinazione **niente a valle le distingue**: «la derivazione afferma qualcosa di
falso» e «la risposta finale non è quella del benchmark» sono due risultati
diversi con due rimedi diversi, e su UGMathBench il secondo è il sospetto
principale. La colonna è additiva: le corse chiuse restano come sono.

**Il checkpoint della corsa vecchia non è riusabile, di proposito.** Una riga
senza chiave `claims` non è un item ripreso: è un verdetto senza la prova che
D65 richiede, e riprenderlo produrrebbe un `claims_ugmath.csv` a cui mancano
esattamente gli item già risolti --- una prova parziale che sembra completa, che
è peggio di nessuna. Quindi la corsa nuova riparte da zero, e lo dice.

**Una variante senza risposte viene scartata al caricamento.** Ne esiste
**una** in tutto l'export: `Linear_algebra_0306` variante 3, la cui colonna
problema recita *«Problem 1 2. ERROR caught by Translator while processing this
problem»* e il cui elenco di risposte è vuoto. Passava il test «la colonna
problema non è vuota» --- un messaggio d'errore è una stringa non vuota ---
finiva al modello, tornava UNDECIDED, e rendeva `effective_accuracy` dell'item
`None` per sempre: un difetto di dati che decideva una cifra riportata.
Rieseguirla non cambia niente, perché il difetto è nella riga del benchmark. Le
altre due varianti dello stesso item sono problemi di nucleo ordinari e restano,
quindi l'item continua a essere scorato --- con due varianti invece di tre, che
è ciò che `effective_accuracy` misura per costruzione.

Le varianti risolte sono quindi **1.487**, non 1.488, e la chiave in più nel
file di stratificazione è ammessa e nominata da un test, così una seconda
sparizione silenziosa non passerebbe.

**Enforced in** `src/linalg_rag/evaluation/benchmarks.py`
(`_variant_claim_rows`, `evaluate_ugmath`, `_read_ugmath_checkpoint`,
`load_ugmath`), `tests/test_benchmarks.py`
(`TestTheUgmathRefutationsCanBeLookedAt`), `tests/test_shipped_strata.py` e
`tests/test_eval_set_metadata.py`.

*(Nata come D87 e rinumerata lo stesso giorno: un'altra sessione stava scrivendo
nello stesso working tree e ha committato un D87 sul secondo modello di
embedding prima che questa fosse scritta. Regola applicata, la stessa di D84:
tiene il numero l'entry che era gia' nel record.)*

## D89. The relevance proxy is kept, and its bias is measured rather than promised

**Status**: decided 2026-09-09 by the author. `DA-DECIDERE.md` §1 had held it
open since the judgements were built, and it was **the last reason no absolute
RQ1 figure was reportable** --- the query formulation closed with D79, the
single-arm limit with the full sweep, the ceiling with D54, and the three
confounds were measured and discharged.

**The question.** `eval_sets/gal/relevance.yaml` records *"the results the
author declares this solution uses"*, taken from the `\ref` citations in the
book's own solutions (D55). That is a proxy for *"the results this solution
needs"*. §1 offered two roads: declare the proxy and defend it, or replace it
with expert annotation --- and the second falls inside the human-annotation
budget D24 has never scheduled, against an October 2026 deadline.

**Neither was taken. The bias is measured instead**, by
`scripts/rq1_judgement_bias.py`, and it costs no human time.

**Why the direction settles most of it.** A result used and not cited is absent
from the gold, so a retriever that surfaces it earns nothing: measured recall is
a **lower bound** on true recall. The reverse --- a citation the solution does
not need --- would inflate it and is rare, because nobody pads their own worked
solutions. And RQ1 is a **comparison**: the judgements are keyed on `unit_id` and
projected onto every arm's chunks, so a missing unit is missing identically for
every arm and a common bias cancels in the ratio. It contaminates the absolute
level, which D81 already refuses to quote bare.

**Three measurements, and all three came back reassuring.**

- *The author never cites informally.* Over 307 solutions, `Teor. N`,
  `Teorema N`, `Def. N`, `Prop. N`, `Cor. N`, `Osservazione N` and `pag. N`
  match **zero** times: every citation goes through `\ref`, so nothing was lost
  to a style the builder does not read.
- *The dropped labels are equations, not results.* Of 1,125 cited labels, 961
  (85.4%) become judgements and 164 are dropped --- and the drop is the filter
  working: the discarded labels are `1`, `1314`, `A1`, `A2`, `A_W`, `algo 1`.
  The author labels formulas as well as results, and only results belong in the
  gold. **The builder drops them silently**, which is worth knowing: an item
  with four labels of which two resolve keeps two judgements and records no
  loss, so only this script counts them.
- *Results named but never cited: at most 13 mentions across 12 of 287 items.*
  The name must appear as a phrase in the solution's prose with `\ref`,
  `\pageref` and inline mathematics stripped. The threshold is swept rather
  than chosen --- at 12 characters 109 items match, which is the noise floor of
  short names like `Conica` and `Omomorfismo` behaving as ordinary nouns; at 20
  characters 199 of 230 names are still candidates and only 12 items match. It
  is reported as an **upper bound**, because most of the eight names that matched
  are ordinary technical phrases: a solution writing "il rango di una matrice"
  matches the result named *Rango di una matrice* without invoking it.

**The decision.** The judgements stay as they are. Every RQ1 figure computed from
them carries the caveat D55 already states, now with a number beside it: the
detectable under-labelling is **at most 4% of items**, the direction is
downward, and it is common to all arms.

**What this does NOT close.** A result used with **no name and no citation** is
invisible to all three measurements, and nothing here bounds it. That is the
residue expert annotation would remove, and it is the argument to make if a
reviewer asks for one --- a *targeted* request on a sample, not a blanket
re-annotation, and now with a measured reason to think the sample would find
little.

**The reading to check rather than assume**: whether under-labelling correlates
with structure --- a result stated inside long prose being both harder to cite
and harder to chunk well. If it did, the bias would stop being common to the
arms and would stop cancelling. Nothing measured suggests it, and nothing
measured excludes it.

**Enforced in** `scripts/rq1_judgement_bias.py`, which reproduces all three
measurements from versioned inputs and prints no corpus text.


## D90. Una seconda lettura del foglio d'audit, fatta da un modello che non è il sistema

**Status**: decisa 2026-09-09 dall'autore, dopo aver constatato che la codifica
umana che D24 richiede **non è ottenibile nella forma in cui era stata
pianificata**. Non chiude D24 e non la sostituisce.

**Il vincolo, detto per intero perché è una minaccia alla validità e non un
dettaglio organizzativo.** L'audit di D24 chiede una ground truth indipendente
dal sistema: qualcuno che, guardando 160 derivazioni, dica se sono giuste.
L'autore dichiara di non avere la competenza per farlo su questo materiale, e la
relatrice non codificherà 160 blocchi. Questa non è una difficoltà da aggirare
con più strumenti: è la ragione per cui la cifra condizionata di RQ3 — *quando
il CAS ha refutato, aveva ragione?* — potrebbe non essere riportabile, e il
capitolo lo dirà.

**Cosa cambia il quadro: la soluzione del libro.** Tutti i 312 item GAL vengono
da un libro di esercizi che le sue soluzioni le pubblica, scritte dall'autrice
del corso, e 307 su 312 le hanno nell'eval set. Con quella accanto il compito
smette di essere *risolvi l'esercizio* e diventa *confronta due soluzioni e dì
dove divergono*. È una riduzione di competenza richiesta, non di rigore — e
`rq3_audit_sheet.py --with-reference` esisteva già per questo.

Il prezzo è dichiarato nella docstring di quello script e vale anche qui:
**diverso dal libro non è sbagliato**. Le rappresentazioni corrette sono spesso
infinite, ed è un fatto su cui il verificatore stesso è costruito
(`check_is_basis` accetta qualunque base corretta). Chi codifica deve poter
rispondere *non so decidere*, e quella risposta resta fuori da ogni tasso (D2).

**La seconda lettura**: `scripts/rq3_audit_model.py` fa codificare i 160 blocchi
a **Qwen3-32B**, che non è il generatore né il giudice delle corse (entrambi
Nemotron) e non ha scritto il verificatore. Cieca per costruzione — il foglio non
porta verdetti (§3), e lo script rifiuta un foglio che ne porti e non legge mai
la chiave.

**Cosa vale e cosa no.** Non è un audit umano e non va riportata come tale. Vale
due cose: restringe il lavoro umano ai blocchi dove le due letture discordano, e
**è falsificabile** — un campione codificato da una persona dice se questa
lettura tiene. Se non tiene, la cifra non si riporta. Ecco perché il campione
umano resta necessario: otto blocchi sono stati scelti perché ogni refutazione
lì è un valore scalare (prodotti scalari, norme, autovalori, un determinante,
angoli), dove il confronto col libro è fra due numeri e non fra due
rappresentazioni. Venti minuti, non una giornata.

**La gerarchia da tenere in testa quando si scrive il capitolo**, dalla più
debole alla più forte: la codifica del modello che ha scritto il verificatore
(esiste, vale poco); questa seconda lettura indipendente (corrobora); il
campione umano (valida o smentisce le prime due). Nessuna delle tre è, da sola,
la ground truth che D24 descrive, e il capitolo dirà che non c'è.

**Enforced in** `scripts/rq3_audit_model.py`, `hpc/audit_coder.sbatch` e
`tests/test_rq3_audit_model.py`, che tengono la cecità (un foglio con un
verdetto è rifiutato, la chiave non è mai letta) e il rifiuto di dedurre un
verdetto da una risposta malformata.

*(Nata come D89 e rinumerata: un'altra sessione, che lavora nello stesso working
tree, aveva gia' scritto un D89 sul proxy di rilevanza. Regola di D84: tiene il
numero l'entry che era gia' nel record. E' la terza collisione, e la guardia in
`tests/test_decisions_consistency.py` le ha prese tutte e tre.)*

## D91. RQ1's downstream half does not reproduce its retrieval half, and does not order the arms across budgets

**Status**: measured 2026-09-09 over four arms at two chunk budgets, with a third
cell added 2026-09-10 (budget 2,048, `k=20`) and a fourth 2026-09-11 (the same,
ceiling 28,000 characters, D95); 312 GAL items per cell, one Slurm
allocation per arm. It answers the second clause of RQ1's question ---
*jointly on retrieval metrics **and downstream answer correctness*** --- which
until `scripts/rq1_downstream.py` existed had never been run.

**The setup, stated because it bounds everything below.** Retrieval sits at a
**fixed pipeline position**: retrieve once for the problem statement (D79's
formulation), prepend the chunks, generate. It is deliberately not the agentic
version --- that is RQ2, and this is its control arm (D83). Four cells ---
(1,024, `k=5`), (2,048, `k=5`), (2,048, `k=20`) with the retrieved text capped at
`CONTEXT_CHARACTERS` = 8,000 characters, and (2,048, `k=20`) capped at 28,000
(D95) --- under `BAAI/bge-m3`.

**The finding.** Judge on the fully-verifiable stratum, the only comparison with
a sample large enough to carry one --- 152 to 172 decided items per cell,
standard error 0.026 to 0.033 (ceiling in characters after the cut-off):

| arm | 1,024 / k=5 / 8,000 | 2,048 / k=5 / 8,000 | 2,048 / k=20 / 8,000 | 2,048 / k=20 / 28,000 |
|---|---|---|---|---|
| **no retrieval** (D83) | 0.829 | 0.829 | 0.829 | 0.829 |
| fixed size | **0.847** | **0.812** | 0.800 | **0.774** |
| `unit_atomic` | 0.823 | **0.867** | 0.835 | 0.848 |
| `unit_couples` | 0.825 | 0.866 | 0.829 | **0.855** |
| `unit_overflow` | 0.842 | 0.860 | 0.829 | 0.818 |

At 1,024 fixed size is first; at 2,048 it is last and the structural arms lead;
one cell later the structural arms fall back to exactly the no-retrieval figure;
with about 3.5 times the text two of them lead again. Every value in all four
cells lies between 0.774 and 0.867. **No ordering survives across budgets**, and
that instability is the result. One regularity holds inside the 2,048 budget:
fixed size is **last in all three of its cells**, and below the no-retrieval arm
in each --- never beyond two standard errors, and on the same items each time, so
one pattern seen three times rather than three confirmations (D95).

**The `k=20` cell did not test what it was launched for, and that comes first.**
It was run to ask whether roughly three times the recall shows downstream ---
recall@20 at 2,048 is 0.246 to 0.304 against 0.067 to 0.104 at `k=5`. But at that
budget twenty chunks are 28,122 to 33,023 characters, and the 8,000-character
ceiling **bound on every one of the 312 items in all four arms**: about 14 of 20
hits were dropped, 5.1 to 5.9 chunks reached the prompt, roughly 7,700
characters --- which is the volume the retrieval sweep returns at `k=5` at that
budget (6,811 to 8,090). So the `k=20` cell is a **near-replicate of `k=5`
carrying about one more chunk**, not a test of more recall. The ceiling was
declared for a reason (below); launching `k=20` without accounting for it was
the error, and it was found by reading `retrieval_context.json`, whose `dropped`
field exists for exactly this.

As a replicate it is informative. The 2,048/`k=5` structural lead --- 0.860 to
0.867 against 0.812 --- **does not survive it**: 0.829 to 0.835 against 0.800.
That is what a difference within noise does when the measurement is repeated.

**So retrieval quality does not predict downstream correctness.** At 1,024/`k=5`
fixed size leads retrieval by 5.76x and leads downstream by 2.4 points; at
2,048/`k=5` it leads retrieval by 1.56x and trails downstream by 5.5 points; one
extra chunk later the gap is gone. D81 said no RQ1 ratio travels without its
budget and cut-off; this is that lesson arriving in the half that was supposed
to confirm the first.

**Retrieval does not distinguish itself from not retrieving** on the judge: the
no-retrieval arm sits inside the range of all four arms in all four cells. The
CAS carries the one direction stable across all four --- no retrieval 0.800,
retrieval arms 0.550 to 0.750 --- with gaps from under one to about three
standard errors, pointing the *wrong* way for a retrieval system. It is reported
and not explained: 42 to 60 decided items per cell is a lead worth naming and not
one worth a mechanism.

**What the sample can and cannot carry.** The CAS abstains on 71 to 79% of
items, so its accuracies rest on 42 to 60 decided of 203 and its standard errors
run to seven points. The judge decides fewer items with more text: 39 to 51
undecided of 203 at the 28,000 ceiling, against 31 to 43 before, for a reason the
result files do not record. `not_verifiable` decides zero to nine items per cell:
reported for completeness, readable as nothing. Every figure is printed with its
denominator by `scripts/rq1_downstream_report.py`, which keys a cell on
`(budget, k, ceiling)` --- until 2026-09-11 it keyed on the budget alone, and the
two passes at 2,048 printed as indistinguishable rows.

**More retrieved text was decided and then run** (D95). The ceiling is the
volume control --- without it an arm with longer chunks hands the model more
text at the same `k` and can win on volume rather than on where it cut --- so
the fourth cell raises it to 28,000 and keeps the arms volume-matched. In that
cell the downstream order is the reverse of recall@20, but the ceiling trimmed
the two high-recall arms most, so recall and delivered volume are not separated
there; D95 carries the figures.

**The two retrieval controls were not run downstream, deliberately.**
`fixed_no_overlap` and `unit_atomic_matched_fill` discharge confounds of the
*retrieval* comparison --- redundancy from overlap, and the packing fill. The
downstream half is read against the no-retrieval arm instead (D83), which is the
control its question needs.

**What this does NOT say.** Not that chunking is irrelevant to answer quality:
it says that at a retrieved volume of about the `k=5` level and at about 3.5
times it, on this evaluation set, with this generator, the arms are not separated
beyond two standard errors and the ordering is unstable across budgets. And not that the retrieval half was wrong --- it measured
what it measured, and D81 governs how its ratios are quoted.

**Enforced in** `scripts/rq1_downstream.py` (the runs, one arm per invocation,
checkpointed per item and keyed on budget and `k` so two cells cannot resume each
other), `scripts/rq1_downstream_report.py` (the reading, which refuses a
`limited` run, keys cells on budget and cut-off and prints every denominator),
`scripts/make_tables.py` (`rq1_downstream.tex`), and
`tests/test_rq1_downstream_report.py`.


## D92. Le due codifiche giudicano la soluzione, il CAS giudica un claim

**Status**: difetto di disegno dell'audit, trovato il 2026-09-09 leggendo i casi
su cui le due codifiche cieche concordano. Cambia cosa si chiede a chi codifica,
non cosa il verificatore fa.

**Il fatto.** Due letture cieche e indipendenti dei 160 blocchi esistono ora: una
del modello che ha scritto il verificatore, una di un modello di un'altra
famiglia con la soluzione del libro davanti (D90). Concordano sul 81% dei
blocchi, e sullo strato pienamente verificabile danno *quando il CAS ha refutato
aveva ragione* al 65% e al 63%. La convergenza è notevole perché le due letture
hanno visto materiale diverso.

**E non è la domanda che il CAS ha risposto.** Il CAS refuta **un claim**, cioè
una singola asserzione formalizzata da un passo; le due codifiche giudicano **la
soluzione**. Le due cose divergono in tutti e due i versi, e quattro casi presi
dai 33 su cui entrambe dicono «corretta» lo mostrano:

* `gal-p052-a` --- il modello scrive `det(A) = 0` per una matrice il cui
  determinante è **54** (verificato a mano). Entrambe le codifiche dicono
  «corretta» perché il determinante sbagliato non cambia la conclusione su rango,
  nucleo e immagine, che coincidono con il libro. **Il CAS ha ragione e le due
  letture lo hanno mancato**: un passo falso dentro una soluzione che arriva
  dove deve;
* `gal-p028-d` --- l'enunciato definisce un prodotto scalare **pesato**
  $(1,2,3)$, il passo lo usa correttamente e ottiene 15, ma il claim dichiara la
  forma identità, per cui l'asserzione formalizzata vale 5. Il CAS refuta il
  claim, correttamente, e il passo è vero. **Mis-formalizzazione**;
* `gal-p064-c` --- angolo fra due rette con forma pesata. Il coseno è
  $-2\sqrt7/7$ e il modello asserisce $+2\sqrt7/7$, cioè il valore assoluto, che
  è la convenzione per l'angolo fra **rette** e non fra vettori. `angle_value`
  non sa dire «fra rette». **Disaccordo di convenzione, non di calcolo**;
* `gal-p066-a` --- il claim porta i vettori $(1,0)$ e $(1,3)$, che non sono le
  direzioni delle rette del problema (coefficienti angolari $1/3$ e $2$). Il
  passo conclude $\pi/4$ ed è giusto; il claim asserisce altro.

**Perché conta oltre questi quattro.** È la confusione che questa tesi esiste
per smontare, ricomparsa **dentro il suo stesso strumento di audit**: due
misure di oggetti diversi lette come due misure della stessa cosa. Un tasso di
accordo fra codifica e CAS calcolato così non misura se il CAS aveva ragione:
misura quanto spesso un passo falso cambia la risposta finale.

**Conseguenza per il campione umano**, che è la parte operativa: si codifica
**il claim**, non la soluzione. La persona vede il passo e l'asserzione
formalizzata da quel passo, e risponde a una domanda sola --- *il passo afferma
questo, ed è vero?* --- che è anche molto più rapida di leggere una derivazione
intera. La cecità si mantiene: mostrare il claim non è mostrare il verdetto, e
la domanda non dice che il CAS lo ha refutato.

**Cosa NON cambia.** Le due codifiche esistenti restano valide per la domanda
che hanno risposto --- *la soluzione arriva dove arriva il libro?* --- che è una
domanda utile e non è quella di RQ3. Non si buttano e non si riconvertono: si
riportano per quello che misurano.

**Enforced in** `scripts/rq3_claim_sheet.py` e `tests/test_rq3_claim_sheet.py`.
Il foglio a livello di asserzione esiste: mostra enunciato, passo e claim, e
porta **quattro** caselle invece di tre --- la terza, *il passo non afferma
questo*, è la classe che il foglio a livello di soluzione non poteva registrare.
`rq3_audit_sheet.py` resta com'è: risponde a un'altra domanda, e le due
codifiche già fatte con quello restano valide per quella.

## D93. L'1,4% di UGMathBench è una sotto-risposta senza claim, non un conto sbagliato

**Status**: letto il 2026-09-10 dalla corsa `d5c72dd5877f` (496 item, 1.461
varianti, `complete: true`). Non cambia il verificatore. Cambia cosa il capitolo
può dire di questa gamba, e la risposta è: molto poco.

**La cifra e la sua causa.** La tabella di correttezza dà **1,4%** nello strato
pienamente verificabile. Le refutazioni sono **6.851**, e la colonna `check`
(D88) dice subito da dove vengono: **6.152 dal confronto con la risposta di
riferimento e 699 dai passi**. Di quelle 6.152, **6.011 portano la stessa
ragione** --- *nessun claim risponde alla sotto-risposta N di questo item*.

Non è aritmetica sbagliata. È il generatore che **non dichiara** quale claim
risponde a quale sotto-risposta, e D34 vieta di dedurlo dalla posizione ---
perché l'assunzione che il modello emetta nell'ordine del benchmark non è mai
stata osservata reggere, e faceva risultare REFUTATE soluzioni corrette per il
loro ordinamento. Misurato: solo **1.097 claim di passo su 6.322** portano
`sub_answer`, e **1.060 varianti su 1.461** hanno almeno una sotto-risposta che
nessun claim reclama.

**Perché morde qui e non su GAL.** Le risposte di UGMathBench sono **liste**: una
variante su tre ha tre o più sotto-risposte, e ne bastava una non dichiarata per
refutare l'item sotto D3. Il set GAL non porta risposte di riferimento --- lì
`verify_answer` non viene mai chiamata (D36) --- e U-MATH ha item quasi sempre a
una sola sotto-risposta, dove la dichiarazione non serve perché non c'è
ambiguità.

**E la tolleranza qui non c'entra**, che è la seconda cosa che distingue questa
gamba da U-MATH: ri-decidendo le 6.851 refutazioni a quattro bande, ne sciolgono
116 a $10^{-9}$ e 158 a $10^{-2}$. Il 2%. Su U-MATH la banda spiegava la
maggioranza di un numero piccolo; qui non spiega quasi niente di un numero
grande.

**Cosa NON si conclude.** Che il rifiuto sia sbagliato: una sotto-risposta che
nessun claim reclama *è* un buco nella soluzione, e chiamarla astensione direbbe
che lo strumento non ha saputo decidere quando invece ha deciso benissimo che lì
non c'è una risposta. La decisione sta a valle: **la riga del CAS di questa gamba
non è una cifra di affidabilità e il capitolo non la riporta come tale.** Misura
in larghissima parte se il generatore compila il modulo, non se calcola giusto.

**Cosa si conclude, e vale oltre UGMathBench.** La copertura e la correttezza si
confondono ogni volta che un'omissione entra in una colonna di errore. Su GAL la
distinzione è tenuta dalla tabella di copertura; qui è entrata nella
correttezza per una porta laterale --- il confronto con la risposta --- che
quella tabella non guarda. Chiunque riporti questa gamba deve dire di quale
delle due cose sta parlando.

**Enforced in** `docs/chapters/06_reliability.tex` §UGMathBench, che riporta la cifra con la
sua decomposizione e non da sola, e in `src/linalg_rag/evaluation/benchmarks.py`
(`BenchmarkClaimRow.check`), che è la colonna senza la quale niente di tutto
questo sarebbe visibile: D88 l'aveva aggiunta prevedendo esattamente questa
domanda, e la corsa l'ha resa necessaria il giorno dopo.

## D94. Un modello non è un arbitro affidabile a livello di asserzione

**Status**: stabilito il 2026-09-11 dalla codifica del censimento completo delle
asserzioni refutate (job `560875`, 251 blocchi, zero risposte illeggibili). È
una misura dello **strumento di audit**, non una cifra di RQ3.

**La codifica.** Un modello di un'altra famiglia (D90), sul foglio a livello di
asserzione (D92), ha risposto su tutti i 251 blocchi. Presa alla lettera, la sua
tabella dice che il CAS aveva ragione sul passo nel 65% delle refutazioni dello
strato pienamente verificabile e nel 69% del parziale. **Nessuna delle due cifre
è riportabile**, per la ragione che segue.

**Il controllo.** Dove il codificatore contraddice il CAS --- il CAS ha refutato
e lui dice «vera», oppure il CAS ha verificato e lui dice «falsa» --- per molti
tipi di asserzione si può stabilire chi ha ragione **rifacendo il conto sui campi
del claim**: un rango, un determinante, se un vettore è autovettore, le radici
comuni di più polinomiali. `scripts/rq3_claim_crosscheck.py` lo fa. Sulle
discordanze che decide, **il CAS ha ragione in ogni caso: 46 su 46**. Nessuna
refutazione falsa del CAS, nessuna certificazione falsa. Restano 7 discordanze
non decise --- tutte geometria con più rappresentazioni dello stesso oggetto,
rette, piani e coniche --- e 1 controllo fallito, contato come tale.

**Perché sbaglia, e in che direzione.** Il codificatore giudica **il passo**
invece dell'**asserzione**: dice «vera» a un'indipendenza lineare perché il passo
porta un determinante −3, quando i tre vettori sono dipendenti (la somma dei
primi due è il terzo); dice «falsa» a un autovettore corretto. È esattamente la
confusione che D92 aveva trovato nelle due codifiche a livello di soluzione, e
che il foglio a livello di asserzione esisteva per togliere. Il foglio l'ha tolta
dalla *domanda*; il codificatore l'ha rimessa nella *risposta*. E usa poco la
casella che servirebbe: diversi casi codificati «vera» sono in realtà
formalizzazioni sbagliate --- una conica scritta in forma matriciale e
formalizzata come canonica, due rappresentazioni di una retta trascritte
diverse --- cioè *il passo non afferma questo*.

**Il limite del controllo, detto una volta.** Usa SymPy, come il CAS. Un difetto
di SymPy comune ai due non si vedrebbe. Quindi non dimostra che il CAS sia
corretto in generale: dimostra che **il codificatore non è uno strumento
affidabile per dirlo**, perché ogni volta che lo si può verificare contro il
conto, sbaglia.

**Conseguenze.**

* La codifica del modello si riporta come **convalida dello strumento di audit**,
  con questo esito negativo, e non come ground truth. La gerarchia di D90 perde
  un gradino: la seconda lettura indipendente non corrobora, perché dove si può
  controllare non regge.
* **Il lavoro umano si restringe a ciò che nessun conto chiude**: le discordanze
  che il controllo non decide, e la classe *il passo non afferma questo* ---
  compresi i claim formalizzati sull'oggetto sbagliato, che il CAS certifica
  correttamente e inutilmente. Il foglio da 59 blocchi è stato costruito prima
  di sapere questo: **49 dei suoi blocchi erano già chiusi** da un conto o
  dall'accordo fra codificatore e CAS. Rivisto con l'autore il 2026-09-11, che
  ha scelto di codificare **solo ciò che nessun conto chiude**: 44 blocchi, cioè
  7 discordanze non decise, 1 controllo fallito, 26 asserzioni segnalate come
  *il passo non afferma questo* e 10 controlli sorteggiati con seme registrato.
  La selezione è `scripts/rq3_claim_subsample.py`, e il motivo di ogni blocco
  sta nella chiave, non in un file a parte che toglierebbe la cecità.
  **Il limite della scelta**: le mis-formalizzazioni che il codificatore non ha
  segnalato restano non misurate.
* Il tasso *quando il CAS ha refutato aveva ragione* non ha ancora una ground
  truth. Ha però un vincolo forte: su tutte le discordanze decidibili, il CAS non
  ha mai torto.

**Enforced in** `scripts/rq3_claim_crosscheck.py`,
`scripts/rq3_claim_subsample.py` e i loro test, che tengono le proprietà che rendono il
controllo una prova: decide l'asserzione com'è formalizzata, non trasforma un
«non deciso» o un controllo rotto in un verdetto, e guarda solo le discordanze.

## D95. RQ1's downstream half gets a volume-matched cell with more text, and the thesis shows a declared extract of both tables

**Status**: decided 2026-09-11 by the author, on the two open questions D91 left;
the fourth cell ran the same day (outcome below).

### Part 1: a fourth downstream cell, volume-matched, at about four times the text

**The question.** Every downstream cell so far delivered about the text the
retrieval sweep returns at `k=5` --- the third one because the 8,000-character
context ceiling cut `k=20` down to it (D91). So "chunking does not change
downstream correctness" held only with little retrieved text, where the best arm
surfaces the relevant unit for 7 to 10% of items.

**Three readings were on the table.** Leave it (no cost, the limit is
declared); raise the ceiling and match on **volume**, as every existing cell
effectively is; or remove it and match on **`k`**. The fact that made the choice
smaller than it looked: at one budget the four arms produce chunks of similar
size, so twenty chunks at 2,048 are 28,122 to 33,023 characters --- at most 17%
apart. The real decision was whether to measure with more text at all; the
matching criterion moves little.

**Chosen: volume-matched, ceiling 28,000 characters, `k=20`, budget 2,048.**
28,000 sits just under the smallest mean twenty-chunk volume (28,122, for
`unit_atomic`), so every arm is offered its top twenty and all four are held to
the same text. At that cut-off the retrieval sweep's unit recall is 0.246 to
0.304, against 0.067 to 0.104 at the volume the earlier cells delivered. Volume
matching was preferred to `k` matching for consistency: the three existing cells
are all effectively volume-matched --- within 10% at 1,024 by coincidence, within
5% at 2,048 because the ceiling trimmed two arms --- so a fourth cell on the same
rule is a column comparable to the others, where a `k`-matched one would be a
column on a different rule. The text involved is far inside the generator's
262,144-token window.

**Either outcome is a result.** If nothing moves, "retrieval quality does not
predict downstream correctness" holds where retrieval finds the relevant unit for
a quarter to a third of items, not only where it barely finds it. If something
moves, it is RQ1's most interesting finding. More context can also *lower*
correctness by burying the relevant chunk among irrelevant ones; that too would
be a finding, and is stated here so it cannot be read afterwards as a malfunction.

**A defect found before launching, not after.** The checkpoint name carried the
budget and `k` but not the ceiling, so the new pass would have resumed the
completed `k=20` pass at 8,000 characters, found every item done, and re-printed
its numbers under the new condition. The ceiling is now in the checkpoint name,
in `correctness_downstream.json`, and in the reader's key; a result file that
names no ceiling reads as 8,000, which is what every earlier pass ran under and
what their manifest notes say.

### Outcome, 2026-09-11

**Run as decided**: four arms, budget 2,048, `k=20`, ceiling 28,000, one Slurm
allocation per arm (runs `14bc3c7271ec`, `16ea23fc5afc`, `52d6c8d1cd07`,
`96f4ca230527`), 312 items each, 12 to 17 not scored per arm --- the same as in
every earlier cell, so the longer prompt lost no items.

**The ceiling held the arms to the same text, and still trimmed.** Mean
delivered context was 26,897 to 27,406 characters, about 3.5 times the ~7,700 of
the earlier cells. It bound on 189 to 299 of 312 items: `unit_atomic` and
`unit_couples` passed 19.2 and 19.1 chunks on average, fixed size 17.9 and
`unit_overflow` 16.9, because their chunks are longer. So the retrieval sweep's
recall@20 is what was *offered*, not what was delivered, and the difference is
largest for the two arms whose recall is highest.

Judge, fully verifiable:

| arm | 2,048 / k=20 / 28,000 | decided |
|---|---|---|
| **no retrieval** (D83) | 0.829 | 170 |
| fixed size | 0.774 | 164 |
| `unit_atomic` | 0.848 | 158 |
| `unit_couples` | 0.855 | 152 |
| `unit_overflow` | 0.818 | 154 |

**Neither outcome named above arrived cleanly.** Every arm and the control lie
within 0.774 to 0.855, and the largest gap --- fixed size against
`unit_couples`, 0.081, with standard errors of 0.033 and 0.029 --- is under two
combined standard errors. But the order of this cell is the **reverse of its
retrieval order**: the two arms with the highest recall@20 (`unit_overflow`
0.304, fixed size 0.297) are the two lowest downstream, and the two with the
lowest (`unit_atomic` 0.249, `unit_couples` 0.246) the two highest. The ceiling
trimmed exactly those two high-recall arms most, so this cell cannot tell a
recall effect from a delivered-volume effect.

**Fixed size is last in every cell at 2,048** --- 0.812, 0.800, 0.774 --- and
below the no-retrieval arm in all three, while at 1,024 it is first. The three
cells share items, generator and judge, and the middle one is a near-replicate
of the first (D91), so this is one regularity seen three times on the same
material, not three independent confirmations. It is the pattern to name, with
its standard errors, and not a ranking.

**More context left the judge undecided more often**: 39 to 51 of 203 items,
against 31 to 43 in the earlier cells, so these rates rest on fewer decided
items. The result files record no reason for an undecided verdict, so the cause
is not known; if the undecided items are the harder ones, a rate over decided
items flatters the arm that lost most of them (`unit_couples`, 51).

**The CAS keeps its direction**: no retrieval 0.800, this cell 0.604 to 0.721 on
43 to 59 decided items, inside the 0.550 to 0.750 of the earlier cells.

**How much reached the prompt, in the other metric** (D96, measured after this
cell ran): at `k=20` and budget 2,048 the retrieval sweep surfaces at least one
relevant unit for **44 to 52% of items**, against 14 to 22% at `k=5`. So this
cell is not one where the material was usually present --- it is one where it was
present about half the time, against about a fifth before.

### Part 2: which rows of the two RQ1 tables enter the thesis

**The problem.** The retrieval table has 108 rows and the downstream table 72.
Neither fits a chapter, and choosing rows after seeing the numbers is exactly
how "a factor of six" entered four files (D81).

**The rule.** Both full tables go to an **appendix**, unchanged and generated
with their run ids, so the selection hides nothing. The chapter carries an
extract chosen by a property of the **design**, never by which arm wins, stated
in the caption:

- *Retrieval*: unit recall of the four arms at the four budgets, at **`k=5` and
  `k=50`**, under `bge-m3`. The two ends of the sweep, because D81 showed the
  ratio between arms moves most between them --- showing both makes the
  instability visible instead of choosing a cell. The second-embedder check
  enters as its ratios, pointing to the appendix.
- *Downstream*: the judge on the **fully-verifiable** stratum, every cell, with
  the no-retrieval row and the count of decided items. The only crossing with
  enough decided items to carry a comparison (152 to 172 per cell); the CAS
  decides 42 to 60 and `not_verifiable` 0 to 9. The rule is the **denominator**,
  not the direction of the numbers.

**Enforced in** `scripts/rq1_downstream.py` (`checkpoint_path`, and the ceiling in
the result files), `hpc/rq1_downstream.sbatch` (`CONTEXT`, defaulting to the
legacy 8,000), `scripts/rq1_downstream_report.py` (`LEGACY_CEILING`, and cells
keyed on budget, cut-off and ceiling), `scripts/make_tables.py` (the two chapter
extracts `rq1_retrieval_extract.tex` and `rq1_downstream_extract.tex`, built by
`rq1_retrieval_extract_table` and `rq1_downstream_extract_table` from
`EXTRACT_ARMS` and `EXTRACT_CUT_OFFS`, with the no-retrieval row read by
`read_rq1_control` from exactly one run; and the ceiling as a column of the full
downstream table), `tests/test_rq1_downstream_report.py` and
`tests/test_make_tables.py`.


## D96. Unit recall is reported with a hit rate beside it, because this corpus judges several units per item

**Status**: decided and implemented 2026-09-12, after the figure was misread in
conversation --- by me first.

**The problem.** RQ1's retrieval half reports one number per cell, the mean unit
recall, and a reader turns 0.173 into "it finds about a sixth of what it needs",
which sounds like a retriever that half works. The judgements say something
else: an item carries **3.35 relevant units on average** (median 3, minimum 1,
maximum 16, measured over the 287 judged items in
`eval_sets/gal/relevance.yaml`). So an item handed one of its three units scores
0.333, and an item handed nothing scores 0.0, and the mean of the two is the
same 0.167 as two items each handed half of what they needed. Those are
different retrievers and the recall alone cannot tell them apart.

**The decision.** Every cell carries **both**: the mean unit recall, and the
share of judged items where the top `k` surfaced **at least one** relevant unit.
Neither is reported without the other, in a table or in prose. The recall says
how much of what an item needed arrived; the hit rate says whether anything
useful arrived at all, and the thesis needs both sentences because the downstream
half is bounded by the second while the chunking comparison is made on the first.

**Three properties, each a defect avoided.**

- It is **derived from the per-item recall** (`> 0`), not recomputed from the
  rankings: a second traversal of the same hits is a second chance to disagree
  with the first.
- An item whose recall is undefined --- no relevant unit, D7 --- is **undefined
  here too**, dropped from the denominator rather than counted as a miss.
  Counting it would report the author's citation habits as a retrieval failure,
  which is the defect `summarise_retrieval` already refuses for unjudged items.
- A run that never computed the figure prints `---`, never `0.000`. Every sweep
  before this date is such a run, and a zero there would read as "measured, found
  nothing" --- the same shape as the stale numbers this repository keeps finding.

**What it does not change.** No earlier conclusion moves: the arms are compared
on the same metric they were compared on, and D81's rule still governs every
ratio. This adds a second column to a table, and removes a way of misreading the
first.

### What it says, measured 2026-09-12

The whole sweep was re-run to compute it (run ids in the tables). Judged items,
query held to the statement, `bge-m3`:

| arm | 2,048 / k=5 | 2,048 / k=20 | 2,048 / k=50 |
|---|---|---|---|
| fixed size | 0.104 (0.22) | 0.297 (0.50) | 0.531 (0.80) |
| `unit_atomic` | 0.067 (0.14) | 0.249 (0.45) | 0.460 (0.76) |
| `unit_couples` | 0.068 (0.14) | 0.246 (0.44) | 0.461 (0.76) |
| `unit_overflow` | 0.096 (0.21) | 0.304 (0.52) | 0.497 (0.78) |

Recall first, hit rate in parentheses. **The hit rate runs about twice the
recall**, which is what 3.35 relevant units per item implies, and it changes the
sentence a chapter can write: at the cut-off the fourth downstream cell used
(`k=20`, budget 2,048), **about half the items received at least one relevant
unit** --- not "a quarter to a third of what they needed", which is the same
measurement read as if each item needed one thing. At `k=50` four items in five
get something. The ordering between arms is unchanged by the second metric, so
D81's conclusions stand as written.

**The re-run also reproduced the sweep.** Every unit recall came back identical
to three decimals, on a different day, a different allocation and a different
GPU --- 0.104, 0.067, 0.068, 0.096 at 2,048/`k=5`, and so on down the table. That
was not the purpose and it is the most reassuring line here: the retrieval half
is deterministic, as `scripts/rq1_retrieval.py` claims in its seed caveat.

**Enforced in** `src/linalg_rag/evaluation/relevance.py`
(`RetrievalSummary.unit_hit_rate_over_judged` and its computation in
`summarise_retrieval`), `scripts/rq1_retrieval.py` (the figure in the row written
to disk), `scripts/make_tables.py` (the `Hit` column of the full retrieval table
and the parenthesised figure of the chapter extract, both printing `---` for a
run that predates this entry), `tests/test_relevance.py` and
`tests/test_make_tables.py`.

## D97. Retrieval v2: the level is the problem, and it is attacked one declared parameter at a time

**Status**: programme opened 2026-09-12 by the author, after RQ1 closed. First
arm built the same day; nothing measured yet when this was written, which is the
point of the criterion below.

**What RQ1 settled and what it left.** RQ1 asked whether structure-aware
chunking beats fixed size, and answered: it does not, on retrieval metrics under
two encoders (D81, D87), and downstream no arm separates from any other or from
not retrieving at all (D91, D95). That question is closed and its tables are
final. What it also measured, in passing, is the **level**: unit recall 0.067 to
0.104 at `k=5` and 0.246 to 0.304 at `k=20`, on a set whose items carry 3.35
relevant units each (D96). The downstream half is bounded by that: with the
relevant material usually absent from the context, no property of the chunker can
show up in an answer.

**So the object changes.** Retrieval v2 is not a fourth reading of RQ1's
question; it is an attempt to raise the level, measured with **RQ1's harness,
RQ1's 287 judged items, RQ1's metrics and RQ1's encoder**, so that every row is
directly comparable to a row already reported. It lives in
`experiments/retrieval_v2/`, with its own `experiment_id`s and its own results
root. RQ1's tables are not regenerated from it and not touched.

**One declared parameter at a time.** Each v2 arm differs from the corresponding
`experiments/rq1_chunking/` arm in exactly one config field, named in the file's
own comment. An arm that changed two things would be a system, not a
measurement, and this repository already has the counterexample: the packing
policy inside RQ1's structural arms accounted for most of the gap it was
credited with, and only a fourth arm one rule apart could show that (D75).

**The criterion, declared before any of it ran.** An arm is kept if it moves
**unit recall and the hit rate at `k=5` and `k=20`, under `bge-m3`**, against
the RQ1 row for the same chunker and budget. An arm that does not is reported as
measured and dropped. The criterion is fixed here, in advance, because the
failure this repository keeps meeting is a cell chosen after the numbers were
seen (D81, D95).

### The first arm: the heading a chunk is embedded under

**The observation.** A theorem states its content and names its subject once, in
the heading above it. A result about eigenvalues that never writes the word does
not resemble a query that does, and the encoder sees only the chunk.

**Index-side, not chunker-side.** `Chunk.text` is exactly the slice of the source
between its offsets --- two tests pin it, and RQ1's arms are compared on where
they cut --- so the heading cannot be added to the chunk. `build_index` takes an
optional per-chunk replacement for the string it embeds, the chunk keeps its
text, and what a reader is shown is unchanged. `Chars@k` therefore keeps counting
the chunk text alone.

**Two rules, declared rather than discovered**: a chunk takes the heading in
force at its **first** character, so one spanning a boundary carries the heading
it began under and not both; and only **chapter and section** reach the embedder,
because in these two books the subsections are frequently `Esercizi` or
`Soluzioni`, which every chunk of a chapter would then share --- a term that
appears everywhere discriminates nothing and costs input tokens.

**A defect fixed on the way.** `LatexExtractor` recorded only the innermost
enclosing heading, so a definition inside a subsection kept `Esercizi` and lost
the chapter. Nothing consumed those flags, so the loss had never surfaced. It now
records every level in force, and a heading closes the deeper ones.

**What could go wrong, said in advance.** A heading shared by many chunks adds a
constant to every one of their vectors, which can raise similarity without
improving the ranking. That is why the criterion names two cut-offs and both
metrics: a gain that is only re-ordering the same chunks shows up at one and not
the other.

### Outcome, 2026-09-12: measured, and not kept

Seven arms ran in one allocation (20 minutes; run ids in
`results/retrieval_v2/`). Hit rate against the RQ1 row for the same chunker and
budget, 287 judged items, standard error of a difference about 0.04:

| arm | 1,024 / k=5 | 1,024 / k=20 | 2,048 / k=5 | 2,048 / k=20 | 2,048 / k=50 |
|---|---|---|---|---|---|
| fixed size | +0.000 | -0.024 | +0.014 | -0.035 | +0.024 |
| `unit_atomic` | **+0.045** (2.7σ) | +0.049 | +0.049 | -0.024 | +0.028 |
| `unit_overflow` | +0.038 | +0.052 | +0.028 | -0.028 | +0.049 |

**The criterion D97 fixed in advance is not met, so the arm is not kept.** It
asked for a gain at `k=5` **and** `k=20`; what happened is a gain at the low
cut-offs and a loss at `k=20`, and only one cell of fifteen exceeds two standard
errors.

**The one shape that is not noise-shaped** is worth carrying anyway, because it
says what a heading is for: the gain is on the **structural** arms at low
cut-offs, and it is absent on fixed size (+0.000 and +0.014 at `k=5`). A
structure-aware chunk is a single unit --- a theorem, a definition --- and it
carries no context but its own; a 2,048-character fixed window already contains
the surrounding text, heading included when the cut falls right. So the heading
adds what the chunker removed, and adds nothing where nothing was removed. That
is a statement about chunk *isolation*, not about headings, and it is the only
thing this arm licenses.

**Why it can also lose.** A heading is shared by every chunk of its section, so
it pulls a whole section towards any query that matches the heading. At `k=5`
that is help; at `k=20` it fills the list with the rest of the section instead of
the chunks the body would have surfaced. D97 named this risk before the run, and
the measurement is what it predicted --- not a malfunction.

**Enforced in** `src/linalg_rag/retrieval/context_headers.py`,
`src/linalg_rag/retrieval/exact_index.py` (the `text_for` replacement and the
`context_headers` parameter, declared in the config so the hash and the manifest
carry it), `src/linalg_rag/ingestion/latex.py` (`_headings_in_force`),
`scripts/rq1_retrieval.py` (which applies it, because the units live there),
`experiments/retrieval_v2/`, `tests/test_context_headers.py`,
`tests/test_retrieval_index.py` and `tests/test_latex_extractor.py`.

## D98. A term match is the second v2 arm, and nothing in it is tuned on the reported items

**Status**: decided and built 2026-09-12, under D97's rule. Not yet run when this
was written.

**Why lexical retrieval, on this corpus specifically.** The dense level is what
D96 measured: at budget 2,048 the best arm surfaces at least one relevant unit
for 22% of items at `k=5` and 50% at `k=20`. What an encoder trained mostly on
prose handles worst is exactly what this material is full of --- proper names
(`Rouché-Capelli`, `Sarrus`, `Gram-Schmidt`), operator words (`det`, `rango`,
`nullità`) and numerals --- and a term match finds those by construction. The
thesis already argues the premise (the corpus is notation-dense, the models are
prose-trained); this arm turns it into a measurement instead of a sentence.

**Three arms, so the levers stay separable**: BM25 alone, dense-plus-BM25 fused,
and the fusion with D97's headings. The third changes two things at once and is
readable only beside the two that change one each --- which is why all three run
rather than only the one expected to win.

**Rank fusion, not a weighted score.** A cosine lies in [-1, 1] and a BM25 score
is unbounded and corpus-dependent, so combining them by value needs a
normalisation *and* a weight. Reciprocal Rank Fusion combines positions instead:
`1 / (60 + rank)` summed over the lists. **The constant is the published 60 and
is not tuned**, which is D97's rule applied: no parameter of this programme is
chosen on the 287 items the figures are reported over. `k1` and `b` are the
standard 1.5 and 0.75, in the config rather than in the code.

**Two properties the implementation must keep, both tested.** A chunk sharing no
term is **absent** from the lexical scores rather than scored zero --- that is
what lets the fusion tell "ranked last" from "not ranked", and it is why an empty
lexical ranking leaves the dense order untouched instead of flattening it. And
the lexical index refuses what the dense one refuses: D45's excluded roles, an
empty index, a duplicate id. A hybrid whose two sides indexed different material
would fuse two corpora.

**No dependency.** Okapi BM25 is arithmetic over term counts; a package would
have put the tokeniser --- the part that actually decides what matches on a LaTeX
corpus --- inside an unversioned decision. The tokeniser is stated instead:
lower-cased, accents kept, a LaTeX control word reduced to its name so `\det`
and `det` are one term, and single characters dropped because `A`, `x` and `n`
are variables here and match everything.

**A lexical arm has no embedding model, and the record says so.** Its results
rows carry `none (bm25)` in the field a reader looks at rather than `null`, which
would read as "not recorded"; `ExperimentConfig` accepts a retriever without an
encoder only for kinds listed in `LEXICAL_RETRIEVER_KINDS`, and a test holds that
list against the registry's own `REQUIRES_EMBEDDING_MODEL` so the two cannot
drift.

**What the outcomes would mean.** If BM25 alone matches or beats the dense arm,
the encoder is a larger part of the problem than the chunker ever was, and RQ1's
comparison was made inside a stage that was not working. If only the fusion
gains, the two find different material and the system should keep both. If
neither moves, the level is a property of the corpus and the query, and the
answer is upstream --- query reformulation, which is D97's fourth step and RQ2's
subject.

### Outcome, 2026-09-12: the term match has a ceiling, and the fusion dilutes

Same allocation, same items, hit rate against the dense fixed-size row:

| arm | 1,024 / k=5 | 1,024 / k=20 | 1,024 / k=50 | 2,048 / k=5 | 2,048 / k=20 | 2,048 / k=50 |
|---|---|---|---|---|---|---|
| BM25 alone | -0.031 | -0.115 | **-0.178** | -0.014 | -0.108 | **-0.261** |
| hybrid (RRF) | -0.021 | -0.073 | -0.136 | -0.007 | -0.080 | -0.139 |
| hybrid + headings | -0.024 | -0.101 | -0.094 | -0.028 | -0.098 | -0.111 |

**Neither arm is kept**, and the two results are different in kind.

**BM25 draws level at `k=5` and cannot go deeper.** At 2,048/`k=5` it is 0.209
against the dense 0.223 --- a fifth of a standard error, on a retriever with **no
model in it at all**. By `k=50` it is 0.544 against 0.805, seven standard errors
behind. So the term match finds the item whose statement happens to share
vocabulary with its theorem, and then it is done: what it cannot do is find the
result that never repeats the query's words, which is most of the corpus. The
first half of that sentence is the uncomfortable one, and it belongs in the
thesis: **at the cut-off RQ1's downstream half actually used, a dense encoder
bought nothing over counting words.**

**The fusion loses to its own better half**, at every budget and every cut-off.
RRF weights two lists equally by construction, so fusing a list that is much
worse below the first few ranks drags the good one down --- exactly what the
numbers show, and the reason the loss grows with `k`. A weighted fusion could
recover it; it would need a weight, and D97 forbids fitting one on the reported
items without a declared split. **That split is now the open question**, and it
is the author's: this entry does not take it.

**What this closes and what it opens.** D98 named three readings in advance. The
one that happened is the third: neither retrieval method moves the level, so the
limit is not which index is searched but *what is asked of it* --- the query is
the cold problem statement, and the material that would answer it does not share
its words. That is D97's fourth step, and it is also what RQ2's agent exists to
do.

**Enforced in** `src/linalg_rag/retrieval/lexical.py`,
`src/linalg_rag/retrieval/fusion.py`, `src/linalg_rag/retrieval/tool_face.py`
(the agent face both share with the dense index, so a tool call looks the same
whichever retriever answers), `src/linalg_rag/retrieval/filters.py`,
`src/linalg_rag/config.py` (`LEXICAL_RETRIEVER_KINDS`),
`scripts/rq1_retrieval.py` (the arm without an encoder, and `retriever_kind` in
the row), `experiments/retrieval_v2/bm25.yaml`,
`experiments/retrieval_v2/hybrid.yaml`,
`experiments/retrieval_v2/hybrid_headers.yaml`,
`tests/test_lexical_retrieval.py` and `tests/test_config.py`.

## D99. The query is rewritten once, by the generator, before retrieval --- and it may not answer the exercise

**Status**: decided and built 2026-09-13, under D97's rule. Not yet run when this
was written; the criterion below is fixed before the numbers exist.

**Why this step, now.** D97 and D98 measured three index-side levers --- headings
in the embedded text, BM25, a rank fusion --- and none moved the level. D98 named
in advance what that outcome would mean: the limit is not which index is searched
but *what is asked of it*. The query is the bare statement, and a statement is
matrix entries, parameters and an imperative; the theorem that solves it rarely
shares a word with it. BM25 drawing level with the dense encoder at `k=5` is the
clearest sign: at that cut-off what is found is found by vocabulary, and the
statement has little of the right vocabulary to offer.

**What is done.** The generator already in use --- `nemotron-3-super-120b-a12b`
at the revision RQ1's downstream half ran --- reads each judged exercise and
writes a search query naming the concepts, theorems and methods it needs. The
retrieval sweep then scores three formulations against **one** index per arm:
`statement` (the control, re-run in the same allocation), `reformulated` (the
generator's query alone) and `statement_and_reformulated` (the query prefixed to
the statement). Four chunking arms, four budgets, the usual cut-offs.

**A fixed step, not an agent, and that is the boundary with RQ2.** One call per
item, before retrieval, at temperature 0, with no sight of what retrieval
returns, no retry and no decision about whether to search. `rq1_retrieval.py`
records that RQ1 refused model-written queries because "a query the agent
formulates is what RQ2 measures"; that stays true for RQ1, and this is not RQ1.
It is the strongest *non-agentic* baseline RQ2 can be compared against: if an
agent that reformulates in a loop cannot beat one fixed reformulation, the loop
is not what helps.

**It may not answer the exercise.** The other reason RQ1 gave is that expansion
"risks injecting the answer into the question". The prompt forbids solving,
computing and restating numbers or matrices; the reply must be one `QUERY:` line,
and a reply without it is recorded as a failure, never used whole. Every query
that carries a digit sequence absent from its statement is flagged
(`carries_new_numbers`) and counted, so the rule is checked against what the
model did instead of trusted.

**Four refusals, each before the first index build.** A reformulated formulation
with no `--reformulations` file; a file outside a manifested run directory; a
judged item with no query --- scoring fewer items under one condition than under
the statement would change the denominator along with the query; and, per item,
a missing reformulation is refused rather than replaced by the statement, which
would score one condition under another's name.

**Where the text lives.** A reformulation is derived from an exercise statement.
It is generated on the compute node by a locally served model, so no
statement leaves the cluster, and written under `results/` with a run manifest
naming the prompt hash, the model and the commit --- ignored by git, like every
other result.

**The criterion, declared before the run** (D97's, restated so it cannot move):
a reformulated formulation is kept if it raises **unit recall and the hit rate at
`k=5` and `k=20`**, under `bge-m3`, against the `statement` rows of the same run
and arm. Otherwise it is reported as measured and dropped.

**What the outcomes would mean.** If the reformulation lifts the level, the
bottleneck was the question, and RQ2's agent has a concrete mechanism to exploit
and to be measured against. If only the combined formulation gains, the
statement carries something the reformulation loses and both belong in the
query. If neither moves, retrieval on this corpus is limited below the query ---
by the judgements, the corpus or the encoder --- and RQ2 should rest its case on
the verify-and-regenerate loop rather than on retrieval.

### A control added after the first run, and before its own

**The first run passed the criterion by five to twelve standard errors in every
cell**, and a gain that large has two readings the run cannot separate. The
reformulated query may describe *its own exercise* and find its theorem; or it
may name concepts common to many exercises --- rank, determinant, linear systems
--- that are judged relevant to so many items that any such query hits. The
second would be popularity, not reformulation, and it is the same question D79
asked of the chapter topic.

**It is closed the way D79 closed that one**: a diagnostic formulation,
`permuted_reformulated`, hands each item **another** item's reformulation. It is
a derangement (no item keeps its own query), deterministic under the topic's
seed, and it uses every query exactly once, so it differs from the condition in
*which* query an item receives and in nothing else. Items of the same chapter can
receive each other's queries, which makes the control conservative. Its rows are
`diagnostic_only` and `make_tables.py` never tables them.

**Read before the numbers**: if the permuted hit rate stays near the reformulated
one, the gain is popularity and the reformulation is not kept whatever the
criterion said; if it falls back towards the statement, the gain is specific to
the exercise and the result stands.

### Outcome, 2026-09-13: kept

**The reformulation.** 287 of 287 judged items received a query, every reply
closed normally (`finish_reason: stop`), median 27 words. Seven carried a digit
sequence absent from their statement, and all seven are notation rather than
answers --- `det ≠ 0`, `B²−4AC`, `90°`, a `3x3` --- so the rule against restating
numbers held.

**The measurement** (hit rate, 287 items, `bge-m3`, run ids in
`results/retrieval_v2/retrieval_v2_query_*`):

| arm, budget | k=5: statement / reformulated / permuted | k=20: statement / reformulated / permuted |
|---|---|---|
| fixed size, 1,024 | 0.16 / **0.47** / 0.08 | 0.40 / **0.75** / 0.17 |
| fixed size, 2,048 | 0.22 / **0.47** / 0.08 | 0.49 / **0.80** / 0.20 |
| `unit_atomic`, 1,024 | 0.02 / **0.39** / 0.05 | 0.20 / **0.71** / 0.11 |
| `unit_atomic`, 2,048 | 0.14 / **0.46** / 0.09 | 0.45 / **0.78** / 0.19 |
| `unit_couples`, 2,048 | 0.14 / **0.48** / 0.09 | 0.44 / **0.79** / 0.20 |
| `unit_overflow`, 1,024 | 0.05 / **0.40** / 0.05 | 0.25 / **0.71** / 0.12 |
| `unit_overflow`, 2,048 | 0.21 / **0.52** / 0.09 | 0.52 / **0.82** / 0.20 |

Unit recall moves the same way: fixed size at 2,048 goes from 0.104 to 0.261 at
`k=5` and from 0.297 to 0.560 at `k=20`.

**The criterion is met in every cell**, by five to twelve standard errors against
the statement. **And the control collapses**: another item's query scores 0.05
to 0.09 at `k=5`, below the bare statement, and its own query beats it by eleven
to twenty standard errors. So the gain is not popularity. The reformulated query
describes its own exercise, and the theorem that exercise needs is found because
the query names it.

**`statement_and_reformulated` adds nothing** over the reformulation alone
(0.47 against 0.47 at 2,048/`k=5` on fixed size, and slightly below elsewhere).
The statement's matrix entries and parameters dilute the query rather than
sharpen it, which is itself the mechanism D98 guessed at.

**Two consequences the thesis has to carry.**

*The retrieval level was a property of the question.* Every index-side lever
D97 and D98 tried moved the hit rate by a few points or lowered it; one fixed
call to the generator moved it by twenty-five to forty. On this corpus the
distance between a textbook exercise and the result that solves it is
vocabulary, and a model that knows the subject bridges it.

*RQ1's ordering does not survive a good query.* Under the statement, fixed size
leads every structural arm (D81). Under the reformulated query the arms are
within a few points of each other --- 0.46 to 0.52 at 2,048/`k=5`, with
`unit_overflow` first --- and the structural arms' deficit at 1,024 (0.02 against
0.16) closes almost entirely (0.39 against 0.47). **This does not rewrite RQ1**:
RQ1 measured chunking under the cold query, as D79 decided and declared, and that
result stands. It bounds it --- what a chunker costs depends on what it is
searched with --- and the chapter must say so beside the RQ1 table.

**What it means for RQ2.** An agent that reformulates before searching now has a
measured mechanism behind it, and this fixed, single-call reformulation is the
baseline it must beat: a loop that cannot improve on one call is not what helps.

**Enforced in** `scripts/reformulate_queries.py` (the prompt, `parse_reply`,
`new_numbers`, judged items in sweep order, resumable output under `results/`),
`scripts/rq1_retrieval.py` (`REFORMULATED_FORMULATIONS`, `build_query`,
`attach_reformulations`, `permute_reformulations`, `NEEDS_REFORMULATIONS`),
`hpc/rq1_sweep.sbatch` (`REFORMULATIONS`), `experiments/retrieval_v2/reformulation.yaml`,
`experiments/retrieval_v2/query_baseline_fixed.yaml` and its three siblings,
`hpc/reformulate.sbatch` and `tests/test_query_reformulation.py`.

## D100. The downstream half is re-run with the reformulated query, because the earlier cells were measured where retrieval brought almost nothing

**Status**: decided 2026-09-13 by the author; four arms launched the same night.
The criterion is below and predates the numbers.

**What the four earlier cells could and could not say.** D91 and D95 measured
downstream correctness at 1,024/`k=5`, 2,048/`k=5`, 2,048/`k=20` capped at 8,000
and 2,048/`k=20` capped at 28,000, and found no arm separated from any other or
from not retrieving at all. D96 then put a number on what those cells were
working with: at the cut-off they used, **at least one relevant unit reached the
prompt for 14 to 22% of items at `k=5` and 44 to 52% at `k=20`**. A null result
measured there says "retrieval as configured does not help"; it cannot say
"retrieved material does not help", because most items received none.

**D99 changed that**, and by a margin nothing else did: one fixed reformulation
call per item raises the hit rate to 47% at `k=5` and **80% at `k=20`** on fixed
size at 2,048, with the permuted control collapsing to 8% and 20%. So the
question the downstream half exists to answer can finally be asked under a
retrieval stage that works.

**The run.** Four arms, budget 2,048, `k=20`, ceiling 28,000 characters --- the
same cell as D95's, changing **one** thing: the retriever is asked the
reformulated query instead of the statement. The generator still receives the
exercise; what moves is the search. 312 items per arm, one Slurm allocation
each, the same model and revision as every earlier downstream cell.

**Three separations, each because its absence would produce a mixture.** The
checkpoint name carries the query condition, so a reformulated pass cannot resume
the statement pass and re-print its numbers --- D95's defect, one axis later. The
run refuses to start unless **every** scored item has a reformulation, because an
item retrieved with its statement inside a cell labelled `reformulated` is a
silent mixture of two conditions. And each retrieval record names the query it
used, so the file can be checked rather than trusted.

**The criterion, before the numbers.** The judge on the fully-verifiable stratum,
against two references: the same cell under the statement query (0.774 to 0.855)
and the no-retrieval control (0.829). The reformulated cell **shows an effect**
if any arm exceeds both by more than two combined standard errors, and **shows
none** otherwise. Either is reported; neither is re-cut afterwards by choosing a
stratum, an instrument or a cut-off that looks better.

**What the two outcomes mean.** If correctness moves, RQ1's downstream null was a
property of a retrieval stage that delivered little, the thesis's retrieval
component earns its place, and RQ2 inherits a system whose context is worth
reasoning about. If it does not move --- with the relevant material present for
four items in five --- then on this corpus the generator does not use the book
even when the book is in front of it, and that is a sharper and more
uncomfortable finding than the one D91 could state. It would also relocate RQ2's
value: not in fetching better context, but in checking the answer.

### Outcome, 2026-09-13: no effect, and that is the finding

Four arms ran overnight, 312 items each, every one retrieved with its
reformulated query (`query_source` says so per item; the top-up pass covered all
312, seven of which carry notation-shaped numbers). Mean delivered context 26,500
to 27,400 characters --- the same volume as the statement cell it is compared
against.

Judge, fully verifiable, against the same cell under the statement query and
against the no-retrieval arm (0.829):

| arm | reformulated | statement | difference | vs control |
|---|---|---|---|---|
| fixed size | 0.806 (160) | 0.774 (164) | +0.032 (0.7σ) | −0.023 (0.5σ) |
| `unit_atomic` | 0.800 (165) | 0.848 (158) | −0.048 (1.1σ) | −0.029 (0.7σ) |
| `unit_couples` | 0.826 (167) | 0.855 (152) | −0.029 (0.7σ) | −0.003 (0.1σ) |
| `unit_overflow` | 0.764 (157) | 0.818 (154) | −0.054 (1.2σ) | −0.065 (1.5σ) |

**The criterion is not met: no arm exceeds either reference, and three of four
sit slightly below both.** Nothing reaches two standard errors in either
direction. The CAS agrees in the only way it can, deciding 47 to 59 items:
0.681 for fixed size against the control's 0.800.

**So the second reading of D100 is the one that happened**, and it is the
sharper one. Retrieval now puts at least one relevant unit in front of the model
for **four items in five** (D99), at four times the text of the earlier cells,
and downstream correctness does not move --- not against the statement query, not
against retrieving nothing at all. On this evaluation set, with this generator,
**the model does not use the book even when the book is in front of it.**

**What this does not say.** It does not say retrieval is worthless in general:
the judge is lenient (D92's headline --- it called 31 of 37 CAS-refuted solutions
sound), the items are first-year exercises a 120B model largely knows, and the
measurement is per cell rather than per item. **The obvious next question is
conditional** --- do the items whose retrieval surfaced a relevant unit score
better than those it missed? --- and this run cannot answer it: only the
aggregate report is written, so the per-item join lives in the checkpoints and
has not been made. Recording per-item outcomes beside the retrieval record is the
change that would make it answerable, and it is not made here so that this
entry's figures stay the ones the criterion named.

**Where it leaves the thesis.** RQ1's downstream half now has four cells at the
`k=5` volume, one at four times it, and one with a retrieval stage that works;
none separates the arms or beats not retrieving. That is a finding about this
corpus and this generator, stated plainly, and it relocates RQ2's claim: the
value of an agent here cannot be in fetching better context, because better
context changed nothing. It has to be in what the agent does with the answer ---
the verify-and-regenerate loop, which is RQ3's instrument under RQ2's control.

**Enforced in** `src/linalg_rag/generation/retrieved.py` (`queries`, and
`RetrievalRecord.query_source`), `scripts/rq1_downstream.py`
(`read_reformulations`, the `query` component of `checkpoint_path`, and
`query_formulation` in the run's scope), `hpc/rq1_downstream.sbatch`
(`REFORMULATIONS`), `scripts/reformulate_queries.py` (`--all-items`, so the 312
solved items are covered and not only the 287 judged ones) and
`tests/test_rq1_downstream.py`.

## D101. Inside the cell, the items retrieval hits are simply the easier ones

**Status**: analysed 2026-09-14, after D100's outcome. No new run: a join over
runs that already happened.

**The question D100 left.** D100 compares cell means --- an arm against an arm
--- and finds nothing. It cannot say whether, *inside* a cell, the items whose
retrieval surfaced a relevant unit were answered better than the items it
missed. If they were, the context helps when it arrives and the mean is diluted
by the misses; if not, the model is not using what it is given.

**How it is joined.** Per-item outcomes come from the run's own checkpoint (D64),
the retrieved chunk ids from `retrieval_context.json`, and the chunks are rebuilt
from the arm's config --- chunking is deterministic and needs no embedder, and
the script refuses if a retrieved id is absent from the rebuild, because then it
would be describing another index. A **hit** is the retrieval half's own
definition (`relevant_units_in`, D55, D96), so the 25 unjudged items are outside
the analysis rather than counted as misses.

**This is a mechanism analysis and not a second verdict.** D100's criterion was
declared before its run and is answered. What follows is conditional on an
outcome nobody chose in advance, and is read as a diagnosis.

**First reading: a gap, in every arm.** Judge, fully-verifiable, reformulated
cell:

| arm | unit arrived | unit missed | difference |
|---|---|---|---|
| fixed size | 0.839 (112) | 0.733 (30) | +0.106 (1.2σ) |
| `unit_atomic` | 0.824 (119) | 0.742 (31) | +0.082 (0.9σ) |
| `unit_couples` | 0.852 (122) | 0.733 (30) | +0.119 (1.4σ) |
| `unit_overflow` | 0.820 (111) | 0.586 (29) | +0.234 (2.4σ) |

Pooled over the four arms the gap is +0.134, and the pooled standard error is
optimistic by construction --- the same items appear in every arm, so this is not
four independent samples.

**Second reading, and it dissolves the first.** The no-retrieval arm solved the
same items without any book. Splitting **it** by the same hit labels:

| labels from | gap with retrieval | gap in the no-retrieval arm |
|---|---|---|
| fixed size | +0.106 | +0.051 |
| `unit_atomic` | +0.082 | **+0.139** |
| `unit_couples` | +0.119 | **+0.151** |
| `unit_overflow` | +0.234 | +0.076 |

**The gap is there without retrieval, and in two arms of four it is larger.** So
what the split measures is not the value of the retrieved context: it is that an
exercise whose vocabulary matches the textbook is a *typical* exercise, and a
typical exercise is one the model answers well with or without the book. The
difference-in-differences is between −0.07 and +0.16 across arms --- noise around
zero.

**So D100's null survives the obvious objection**, which is the point of running
this: the cell mean was not diluted by misses, because the hits were not helped.
On this evaluation set the retrieved material does not change the answer, and the
items it reaches would have been answered anyway.

**Three limits, stated.** The judge is lenient (D92). The CAS decides 42 to 50
items per split and its rows move both ways --- +0.084, +0.098, −0.160, +0.055
--- which is what a sample that size does. And the hit labels differ slightly
per arm, so the control column is four splits of one run rather than one.

**Enforced in** `scripts/rq1_downstream_conditional.py` and
`tests/test_downstream_conditional.py`.

## D102. The chunk budget is measured in characters, and the thesis states what that is in tokens (closes P9)

**Decided 2026-09-14 by the author**, on a measurement taken the same day. P9 is
retired into this entry, as D12 was retired into P9: one live entry for one
question.

**The question.** `FixedSizeChunker` slices by characters and refuses tokens.
The two coherent readings are a **tokeniser-independent** budget (characters,
one baseline for every arm) and a **per-arm** budget (the tokens of that arm's
own embedder). P9 stayed open because nothing measured how far apart they are,
and no RQ1 figure may enter the thesis with its unit unstated.

**What was measured** (`scripts/rq1_unit_evidence.py`, the real chunks of all
four arms at all four budgets, `bge-m3`'s own tokenizer):

| budget (characters) | tokens, median | tokens per character, p5–p95 | budget in tokens, mean |
|---|---|---|---|
| 256 | 93–109 | 0.32–0.59 | 113 |
| 512 | 155–214 | 0.33–0.56 | 220–222 |
| 1,024 | 280–403 | 0.33–0.53 | 429–434 |
| 2,048 | 418–445 | 0.33–0.51 | 828–839 |

**The rate is not tight, and that is the honest half.** Between the 5th and 95th
percentile it varies by about 1.5x, so two chunks under one character budget can
carry very different amounts of what the model reads. A character budget does
**not** fix the token content.

**But the spread is the same in every arm**, to three decimals at the large
budgets (0.333–0.51 for all four at 2,048). Tokenisation penalises the arms
identically, so **no ratio RQ1 reports between two arms is an artefact of the
unit** --- which is the property the comparison actually needs.

**Chosen: characters, with the equivalence declared wherever a budget appears.**
The reasons, in order.

- The comparison is between arms at equal budget, and the unit cancels there.
- One baseline for every arm is one control; a per-arm baseline is four, and
  four controls that differ in their own tokeniser are harder to read, not
  easier.
- Switching does not remove the problem, it rotates it: a token budget fixes the
  token length and lets the character length vary by the same 1.5x, so the
  chunks would differ in how much *source* they hold instead.
- The old argument for characters --- "fixing a tokeniser couples the baseline to
  the treatment" --- is **not** used any more: D87 measured that all four
  candidate encoders share XLM-R at 0.458 tokens per character, so for the two
  models RQ1 crosses a token budget is the same budget. It is retired rather
  than repeated.
- The price was not the reason and is recorded anyway: two complete sweeps and
  five downstream cells are character-based.

**What the thesis must say wherever a budget appears**: the budgets are
characters; on this corpus they correspond on average to 113, 222, 434 and 839
tokens under `bge-m3`; and the per-chunk rate spans 0.33 to 0.59, equally in
every arm. A budget quoted without that sentence leaves its own unit unstated,
which is what kept this entry open for a month.

**Enforced in** `src/linalg_rag/chunking/fixed_size.py` and
`src/linalg_rag/chunking/unit_aware.py` (both still refuse `size_unit="tokens"`,
now naming this decision rather than an open question),
`scripts/rq1_unit_evidence.py` (the figures above, reproducible without a GPU),
`tests/test_chunk_boundaries.py` and `tests/test_chunk_unit_aware.py`.

## D103. La codifica umana delle asserzioni: il CAS non refuta mai il vero, ma quasi mai accusa il ragionamento

**Status**: registrata il 2026-09-14. Codifica dell'autore sui 44 blocchi scelti da
`scripts/rq3_claim_subsample.py` (D94): le asserzioni che nessun conto chiude e le
segnalate come mis-formalizzazioni, più 10 controlli. Letta con
`scripts/rq3_claim_result.py`. Completa: 44 blocchi, una casella ciascuno.

**Sulle asserzioni che il CAS ha refutato**, per strato, mai sommati (D1):

| strato | falsa | vera | il passo non afferma questo | non so |
|---|---|---|---|---|
| pienamente verificabile | 1 | 0 | 18 | 1 |
| parzialmente verificabile | 6 | 0 | 10 | 0 |
| non verificabile | 0 | 0 | 1 | 0 |

**Zero «vera» in ogni strato**: la persona non trova mai il CAS a refutare
un'asserzione vera. **Ma 29 refutazioni su 36 decise sono mis-formalizzazioni**:
l'asserzione è falsa com'è scritta, e il passo da cui viene non lo è, o dice altro.
Solo 7 accusano il ragionamento del modello. Le refutazioni sono giuste
sull'asserzione e, in larga maggioranza, non sul solutore.

**Il campione non si estende**, e va detto con la cifra: i 44 sono stati scelti
proprio fra ciò che il conto non chiude e fra le mis-formalizzazioni segnalate,
quindi le proporzioni sopra non stimano quelle delle 191 refutazioni della corsa.
Lo ha segnalato l'autore stesso nel codificarle.

**I controlli** (asserzioni non refutate): quattro codificate «falsa» o «non lo
afferma». Tre sono su asserzioni a cui il CAS si era astenuto, quindi non
certificano niente. La quarta, `gal-p054-c`, è su un'asserzione **verificata**:
ma è `A = A` nelle basi canoniche, vera e vuota, e la persona ne ha giudicato il
contenuto inteso. **Non è una certificazione falsa: è una tautologia**, e da qui
viene D104.

**Accordo con la codifica del modello: 22 blocchi su 44.** Metà, sulla classe in
cui D94 lo aveva già dato per inaffidabile.

**L'unico blocco lasciato indeciso** chiedeva se il campo `directions` di un piano
ospiti la normale o la giacitura. Il codice risponde: `resolve_object` passa
`point` e `directions` a `from_parametric`, quindi **sono vettori di giacitura**.
Quell'oggetto, con una sola direzione, è una retta confrontata con un piano: la
risposta sarebbe *il passo non afferma questo*. La codifica resta com'è, con
l'indecisione registrata; la risposta sta qui.

**Le classi di difetto trovate dalla codifica**, nelle parole che servono al
capitolo: asserzioni tautologiche (D104); uguaglianze imposte a oggetti che il
passo non dichiara uguali, false in automatico e non per colpa del solutore;
**lo stesso campo usato con due convenzioni** --- il coefficiente misto della
conica come entrata di matrice o come coefficiente dell'equazione, `matrix` di
`linear_map_matrix` come mappa canonica o come immagini della base; oggetti mal
tipizzati (un piano etichettato retta, un punto al posto di una retta, la matrice
completa al posto di quella dei coefficienti); contesto perso (una sostituzione
non riportata, una discussione per casi schiacciata in un booleano).

**Di chi è la doppia convenzione: controllato sul prompt** (2026-09-14). Il
prompt letto è quello della corsa: `prompts/generation/formalise.yaml` al commit
del manifesto, `37689e4`, è identico byte per byte al file versione 17. Esito, campo
per campo:

* **coefficienti della conica --- dichiarati.** L'avvertenza 2 dà l'ordine
  (a, b, c, d, e, f) e l'equazione a x² + b xy + c y² + d x + e y + f = 0, quindi
  b è il coefficiente di xy, non l'entrata della matrice. Usare l'entrata è un
  errore del modello contro un'istruzione esplicita. Il punto debole è l'esempio:
  ha b = 0, e l'ambiguità fra le due letture non viene mai mostrata;
* **ruoli in `linear_map_matrix` --- dichiarati.** Il prompt dice `matrix` = la
  mappa nelle basi canoniche, `vectors` = base del dominio, `second_vectors` =
  base del codominio, e l'avvertenza 8 vieta di scambiare le due matrici. Le
  immagini della base messe in `matrix` sono un errore del modello. Anche qui
  l'esempio usa segnaposti, non numeri;
* **`directions` di rette e piani --- NON dichiarato.** Il prompt mostra la forma
  parametrica solo con una retta e dice che un punto ha `directions` vuoto, ma non
  dice mai che quei vettori sono la giacitura e non la normale, e non dà un piano
  in forma parametrica. Il blocco lasciato indeciso usava la normale: lì
  **l'istruzione mancava**, e il difetto non si può attribuire solo al modello.

**Cosa non si fa adesso.** Il prompt non si corregge in questa voce: cambiarlo
cambia lo strumento, e D48 vuole che la sonda di emissione si rimisuri dopo ogni
modifica. Per la prossima corsa servono tre righe --- `directions` è la giacitura,
un piano parametrico ne porta due, e un esempio di conica con termine misto non
nullo --- e una sonda prima di usarle.

**Il limite di indipendenza** (D24): la persona che ha codificato è l'autore del
sistema. La cifra si riporta con questo limite, non senza.

**Enforced in** `scripts/rq3_claim_result.py` e `scripts/rq3_claim_subsample.py`,
che producono la tabella e il campione da cui viene; la codifica stessa sta fuori
dal repository perché contiene testo del libro.

## D104. Tre forme di asserzione vuota erano sfuggite alla guardia di D60

**Status**: decisa e implementata il 2026-09-14, dalla codifica umana (D103).
Estende D60 senza cambiarne il principio: un'asserzione che non può fallire non
certifica niente, e si rifiuta alla costruzione.

**Cosa sfuggiva, e perché.** La guardia confrontava **una coppia** di operandi per
tipo. Tre forme non si esprimono così:

* `linear_map_matrix` con la matrice uguale in entrambi i membri **e** entrambe
  le basi canoniche afferma «A = A». La matrice uguale da sola è un'asserzione
  vera --- C⁻¹AB = A con basi dichiarate è quasi sempre falsa --- quindi serviva
  una congiunzione, non una coppia. È la stessa vacuità che D60 descrive: allora
  il modello ci arrivava con il tipo sbagliato, ora col tipo giusto;
* `conic_canonical_form` con gli stessi coefficienti due volte: verifica senza
  controllare niente se la conica è già canonica, e refuta un passo mai
  formalizzato se non lo è;
* `relative_position` con lo stesso oggetto due volte, che nessun passo scrive.

Le ultime due sono l'eco di un operando nell'altro, la forma che D60 nomina,
qualunque esito produca. **Restano fuori, con la ragione**: `matrix_inverse` («A è
la propria inversa» è un'asserzione vera, già escluso da D60), `distance_value` e
`intersection`, che portano un terzo operando per cui la coppia uguale è
un'asserzione reale.

**Quanto pesavano, sulle corse chiuse.** `scripts/rq3_vacuous_claims.py` riapplica
la guardia stessa alle asserzioni conservate --- nessun secondo criterio --- e
conta:

* **GAL**: 60 asserzioni vuote, **32 verificate su 522 verificate (6,1%)**;
* **U-MATH**: nessuna;
* **UGMathBench**: 171, **122 verificate su 3.088 (4,0%)**.

Il primo conteggio fatto a mano diceva 31: due grafie della base canonica non
erano riconosciute come la stessa. È la ragione per cui il conteggio riusa la
guardia invece di avere una regola propria.

**Le corse chiuse non si rifanno** (la regola di D85): i loro verdetti restano
quelli prodotti dalla guardia di allora. **Ogni cifra di «verificati» di quelle
corse si cita insieme a quante di quelle verifiche sono vuote.** La guardia estesa
vale per le corse successive, dove quelle asserzioni diventano emissioni
malformate e il passo si astiene --- l'esito onesto, perché il passo non era
stato formalizzato.

**Lo stesso per item** (`--items`, 2026-09-23). Una cifra di derivazioni
verificate è una cifra di verificati, e la regola sopra vale anche per lei. Lo
script rifà `solution_correctness` sui claim conservati di `d86d308d7a69` con le
vuote messe ad ABSTAINED, dopo aver riprodotto la corsa senza sostituire su tutti
i 289 item con claim. Fra le risposte certificate, per strato: pienamente
verificabile 44 → 40, derivazione verificata 12 → 9; parzialmente 17 → 16, 7 → 6;
non verificabile 2 → 2. In `gal-p061-a` tutte e tre le asserzioni erano vuote:
la derivazione «verificata» non aveva controllato niente. Si cita accanto alla
cifra della corsa, non al suo posto.

**Enforced in** `src/linalg_rag/verification/schema.py`
(`TAUTOLOGY_PRONE`, `_is_canonical_basis`, `_refuse_tautology`),
`scripts/rq3_vacuous_claims.py`, `tests/test_verification_schema.py` e
`tests/test_rq3_vacuous_claims.py`.

## D105. The thesis is organised by research question, RQ3 before RQ1, and a chapter lives where `docs/main.tex` inputs it

**Decided 2026-09-14 by the author.** Chapters 1 and 2 are untouched: their
files moved, byte for byte, and nothing in them was edited.

**The question.** The outline Chapter 1 announces is design, implementation,
experimental campaign, conclusions. The two results chapters already drafted
were written as whole chapters --- one per research question, each with its own
measures and its own threats to validity --- and a single results chapter would
have demoted every heading in them a level. Where they sit, and in which order,
was left to the author by the drafts themselves.

**Chosen: one chapter per research question, after a design chapter and an
implementation chapter.** Corpus (3), design and evaluation methodology (4),
implementation (5), reliability --- RQ3 (6), retrieval --- RQ1 (7), agentic
orchestration --- RQ2 (8), long context and model choice --- RQ4 and RQ5 (9),
curricular alignment and didactic quality (10), discussion and conclusion (11).
Chapter 1's outline still reads true: the campaign is several chapters rather
than one.

**RQ3 comes before RQ1, against the numbering, for two reasons that are both
dependencies.** RQ1's downstream half is scored with the LLM judge on the
fully-verifiable stratum, and Chapter 6 is where that judge is characterised:
of 37 GAL solutions in which the CAS certified a false claim, the judge called
31 sound (D73). A reader who meets the judge's figures in Chapter 7 first reads
them without that. And the RQ3 runs are the no-retrieval arm every RQ1
downstream cell is compared against (D83). RQ2 needs both, so it follows.

**RQ4 and RQ5 share a chapter** because D40 ties them: a model whose context
window cannot hold the corpus has no long-context cell, so RQ5's model factor
decides which of RQ4's cells exist. They can be split if they grow apart.

**The files follow `docs/main.tex`**: `chapters/NN_name.tex`,
`appendices/X_name.tex`, `frontmatter/`, `bib/bibliografia.bib`, with the
generated tables staying in `docs/tables/` and input as `tables/<name>`. The
main file is the reference, and the scripts and tests that name a chapter path
follow it rather than the other way round.

**What the first compilation found, and what the generator now does about it.**
The thesis had never been compiled here. Compiled on 2026-09-14 (tectonic), it
showed three defects no test could see:

- the three appendix tables were `table` floats of 108, 120 and 152 rows; a float
  is never broken, so about two thirds of each was not in the PDF --- in the
  appendix that exists to show the sweep unselected. A table past
  `FLOAT_MAX_ROWS` is now a `longtable`;
- two chapter extracts ran 170pt and 135pt past the text block, cutting off
  columns. The retrieval extract is transposed (one column per arm) and the
  downstream extract stacks each condition in its header; no cell changed, and
  that was checked cell by cell;
- the list of tables printed every generated caption whole, ten lines an entry.
  Each table now gives the list its first sentence, and the three RQ3 legs,
  whose captions are identical, are named there.

**Enforced in** `docs/main.tex`, `tests/test_prose_consistency.py`
(`test_main_inputs_every_file_it_names`, both directions),
`scripts/make_tables.py` (`FLOAT_MAX_ROWS`, `long_table`, `captioned`) and
`tests/test_make_tables.py` (`TestTheTablesTypesetInTheThesis`).

## D106. La sonda di emissione controlla l'esito, e il prompt v18 ripara le tre convenzioni che l'audit ha trovato

**Status**: decisa e implementata il 2026-09-14, dalla codifica umana (D103).
Aggiunge una colonna alla sonda di D48 e tre righe al prompt; la corsa che le
misura è `experiments/rq3_gal_v18/`, un'aggiunta a `rq3_gal_final` (D85).

**Il buco nello strumento.** La sonda chiedeva se il kind è giusto e se il CAS
legge il claim, e una refutazione conta come «letto». Le mis-formalizzazioni che
l'audit ha trovato hanno il kind giusto e il contenuto sbagliato --- la normale di
un piano dentro `directions`, il termine misto di una conica dimezzato --- quindi
passavano ogni colonna. Una modifica al prompt che le correggesse non si poteva
misurare prima della corsa, che è ciò che D48 chiede.

**La colonna.** Un caso può dichiarare `expected_outcome` (`verified` o
`refuted`): su un passo vero, una formalizzazione corretta si verifica. È
facoltativa, ammessa solo su un caso a risposta singola che si formalizza (un
controllo non ha claim da giudicare), e il tasso si prende sui casi col kind
giusto, perché un kind sbagliato è già contato nella sua riga. Il file dei casi
passa a v11: i 18 casi veri di geometria, coniche e applicazioni lineari portano
`verified`, **e ogni formalizzazione corretta è stata passata al verificatore
prima di scriverlo** --- tutte verificano, e le due formalizzazioni sbagliate
dell'audit refutano. Due casi nuovi coprono le forme che mancavano: piano per
punto e normale, conica con termine misto non nullo.

**Il prompt, v17 → v18.** Dal controllo di D103, una riga per convenzione:

* `directions` è la giacitura, mai la normale. Un piano per P con normale n si
  scrive cartesiano, `matrix` [n] e `rhs` il prodotto n·P **scritto per esteso**:
  è il conto del passo, e un termine noto già calcolato darebbe lo stesso oggetto
  due volte, che D60 scarta;
* `b` è il coefficiente di xy come sta nell'equazione, non l'entrata della
  matrice della forma quadratica, con un esempio a b non nullo --- l'ordine era
  dichiarato, ma ogni esempio aveva b = 0;
* `linear_map_matrix` nelle basi canoniche con la matrice data da entrambi i lati
  si dichiara non traducibile, invece di lasciarlo scartare dalla guardia (D104).

Gli esempi del prompt usano numeri diversi dai casi della sonda: un prompt che
contiene la risposta al caso misura la copia.

**Cosa decide la corsa.** La sonda gira su v17 e v18 nella stessa allocazione,
`--repeat 3`; la corsa GAL parte solo se i controlli tengono (declinati giusti,
zero inventati) e i due casi nuovi verificano. Una modifica che manca il suo
scopo non si tiene, come le due ritirate sotto D48.

**Esito della sonda** (job 562227, 2026-09-14, `--repeat 3`, stessi 85 casi,
stessa allocazione; nessuna cifra riportabile, D48). v18 contro v17: ben formati
46/60 contro 41/59, kind corretto 41/60 contro 37/59, **esito atteso 17/17
contro 11/13**, declinati a torto 3/63 contro 4/63, declinati a ragione 14/16 in
entrambe, casi instabili 0/85 in entrambe. **I due difetti dell'audit si
riproducono sotto v17 e spariscono sotto v18**: `plane-point-normal` è refutato
in tutte e tre le ripetizioni con v17 e verificato con v18, e lo stesso vale per
`conic-canonical-parabola`.

**La soglia, com'era scritta sopra, non è passata alla lettera**, e va detto: i
claim inventati sono 2/16, non zero --- `decline-skew-without-coordinates` e
`equation-control-single-equation` --- ma **gli stessi due, identici, sotto v17**,
cioè sotto il prompt della corsa chiusa. Non li introduce v18, e la condizione
«v18 non peggiora v17» è rispettata su ogni colonna. La corsa è partita su
questa lettura (job 562235). Due casi si muovono in peggio: `independence-false`
passa da formalizzato a malformato (costa copertura, D2), `dimension-span` da
malformato a `linear_independence` verificato --- una seconda formalizzazione
vera dello stesso passo («indipendenti, quindi dimensione 2»), non una
certificazione di un'asserzione falsa. La maggior parte dei malformati, in
entrambe le versioni, è un envelope senza `field`: una classe da guardare a
parte, che il prompt v18 non tocca.

**Esito della corsa** (`503d20621023`, commit `5ab9cd3` pulito, 312/312,
`complete: true`, 2026-09-14). **I passi sono identici a quelli di
`d86d308d7a69`, tutti e 2.527**: la generazione non è cambiata, e la differenza
fra le due corse è la sola formalizzazione. Claim 1.081 → 1.007; refutati 191 →
190; verificati 522 → 490, **vuoti 32 → 0** (`rq3_vacuous_claims.py`). Sui tipi
toccati dal prompt: `conic_canonical_form` refutati 11 → 7, `line_equation` 11 →
7, `linear_map_matrix` verificati 32 → 0 (erano tutti i vuoti), **ma
`plane_equation` refutati 8 → 20**.

**Il rimedio per il piano non ha funzionato sul materiale reale**, mentre la sonda
lo dava per riuscito: il suo caso era un enunciato pulito, i passi del corso no.
Lette una per una, le 20 refutazioni `plane_equation` sono in larga parte
formalizzazioni storte, e quasi tutte vengono da passi che sotto v17 non
producevano nessun claim: la normale ancora dentro `directions` in tre passi
«punto e normale»; **il punto usato come oggetto** (con `directions` vuoto) in
quattro; il termine noto portato a destra **senza cambiare segno** in quattro;
un sistema cartesiano spezzato in due piani in due. Due sono errori veri del
passo (un'eliminazione dei parametri e un conto del termine noto sbagliati).
Questa lettura è dell'autore della modifica, non una codifica (D24), e resta da
fare sugli altri tipi.

**Cosa ne segue.** La corsa non sostituisce niente (D85) e il capitolo continua a
citare `d86d308d7a69`. Il prompt v18 corregge la conica, la mappa lineare e le
tautologie, e allarga la copertura dei piani producendo più refutazioni di passi
veri: sul piano è peggio di v17. Un v19 dovrebbe dire dove va il piano «come lo
dà il problema» quando è dato per punto e normale, e il segno di `rhs`; e la
sonda dovrebbe portare casi scritti come li scrive il modello, non come li
scriverebbe un libro.

**Enforced in** `scripts/emission_probe.py` (`Probe.expected_outcome`,
`Outcome.outcome_agrees`), `eval_sets/generation/probes.yaml`,
`prompts/generation/formalise.yaml`, `experiments/rq3_gal_v18/config.yaml` e
`tests/test_emission_probe.py`.

## D107. Il prompt v19 dà per intero il modulo del piano, e la sonda porta i piani come li scrive il modello

**Status**: decisa il 2026-09-14, dalla corsa v18 (`503d20621023`, D106), su
richiesta dell'autore di fare comunque il giro. Aggiunta a D106, non una
revoca: v18 resta la corsa che ha mostrato il difetto.

**Il difetto.** La riga di v18 diceva dove la normale NON va, non dove va il
piano «come lo dà il problema» quando è dato per punto e normale. Sui passi reali
il modello ha riempito il vuoto in due modi, tutti e due refutati: il punto come
oggetto (quattro passi) e di nuovo la normale in `directions` (tre). Due regole
mancavano del tutto: il termine noto passa a destra cambiando segno, perché il
cartesiano è `matrix · x = rhs` (quattro passi portati a destra con il segno
sbagliato), e due equazioni cartesiane insieme sono una retta (due passi
spezzati in due piani).

**Il prompt, v18 → v19.** Il modulo intero per punto e normale, `object` e
`second_object`, con un esempio numerico; la regola del segno con il suo
esempio; «un punto non è un piano»; «due equazioni sono una retta». Gli esempi
usano numeri diversi dai casi della sonda.

**La sonda, v11 → v12.** Il caso di v11 era un enunciato da libro, e v18 lo
verificava mentre sbagliava sui passi veri. Tre casi nuovi, scritti nella forma
in cui il modello scrive: la sostituzione per esteso seguita da «cioè», la stessa
equazione ripetuta a segni cambiati, la moltiplicazione per −1 di un passo
precedente. Per ciascuno la formalizzazione corretta è stata passata al
verificatore (verificata) insieme alla formalizzazione sbagliata vista in v18
(refutata), quindi la colonna dell'esito li separa.

**La soglia, scritta prima di vedere i numeri.** Sonda su v18 e v19 nella stessa
allocazione, `--repeat 3`. La corsa GAL v19 parte solo se, sotto v19: i tre casi
nuovi risultano verificati; l'esito atteso non scende rispetto a v18; declinati a
ragione e claim inventati non peggiorano rispetto a v18; nessun caso che sotto
v18 era «formalizzato» diventa un kind sbagliato o un esito sbagliato. Se una
condizione non tiene la corsa non parte, e il capitolo riporta v18 come limite.

**Esito della sonda** (job 562344, 2026-09-14, v18 e v19 nella stessa
allocazione, `--repeat 3`, 88 casi, nessun caso instabile in nessuna delle due).
Sulle quattro condizioni:

* **i tre casi nuovi: tengono.** Sotto v19 tutti e tre verificati. Sotto v18
  `plane-point-normal-substituted` esce refutato e `plane-multiplied-by-minus-one`
  con il kind sbagliato, quindi i casi riproducono il difetto della corsa v18
  (`plane-equivalent-signs` invece è giusto anche sotto v18);
* **esito atteso: tiene**, 18/19 in entrambe;
* **controlli: tengono**, 14/16 declinati a ragione e 2/16 inventati in entrambe;
* **nessuna regressione su un caso già formalizzato: NON tiene.**
  `conic-canonical-parabola`, formalizzato sotto v18, sotto v19 esce refutato
  in tutte e tre le ripetizioni --- su un tipo che v19 non tocca. Altri tre casi
  peggiorano senza essere nella condizione (`plane-cartesian-to-parametric`
  malformato, `diagonalisability-true` ed `equation-control-identity` declinati,
  `solve-linear-one-unknown` non leggibile dal CAS), a fronte di due che
  migliorano (`basis-of-a-kernel`, `independence-false`); declinati a torto 3/66
  sotto v18 e 5/66 sotto v19.

**La corsa GAL v19 non parte**, per la regola scritta sopra prima dei numeri. La
riga sul piano fa quello per cui era scritta, ma il prompt cambiato sposta anche
casi che non nomina: è la pressione che D48 descrive, un prompt che cresce
riga dopo riga e muove i tipi vicini. Il CSV della sonda non conserva il claim
emesso, quindi il perché della conica non è leggibile da qui.

**Cosa ne segue.** Il capitolo resta su `d86d308d7a69`; v18 (`503d20621023`) si
riporta come limite, con la conica e le tautologie migliorate e il piano
peggiorato; v19 si riporta come tentativo fermato dalla propria soglia. Il prompt
nel repository resta v19, perché nessuna corsa scorata lo usa: una corsa futura
deve ripartire da una sonda.

**Enforced in** `prompts/generation/formalise.yaml`,
`eval_sets/generation/probes.yaml`, `experiments/rq3_gal_v19/config.yaml` e
`tests/test_prompted_generator.py`.

## D108. Gli enunciati GAL possono andare a un'API commerciale --- e ci erano già andati

**Status**: decisa dall'autore il 2026-09-14, aprendo RQ5. Riguarda solo dove
può essere *inviato* il testo del libro come contenuto di una richiesta; non
tocca la regola che nessun testo del corpus entra in git.

**La premessa corretta prima.** Il lavoro su RQ5 è partito dall'idea che nessun
enunciato fosse mai uscito dal cluster. È falsa: la corsa GAL `ac369148fecd`
(312 item, 2026-09-06) e la sua sorella abbandonata a 96 item hanno inviato ogni
enunciato all'endpoint ospitato di NVIDIA, `https://integrate.api.nvidia.com/v1`
(`experiments/rq3_gal_full/config.yaml`, `experiments/rq3_gal_full_v2/config.yaml`).
La frase di D99 che ha generato l'equivoco dice una cosa più stretta e vera: le
*riformulazioni* sono state generate in locale. Le corse successive
(`rq3_gal_final`, `rq1_downstream`, `retrieval_v2`) sono tutte su vLLM locale,
ma per ragioni di stack e di revisione, non di riservatezza.

**La decisione.** Un'API commerciale è ammessa come destinazione degli enunciati
GAL, delle soluzioni che li citano e dei passi del giudice, alle stesse condizioni
dell'endpoint NVIDIA: il testo viaggia nella richiesta, e ciò che torna finisce
sotto `results/`, che git ignora. I benchmark U-MATH e UGMathBench sono pubblici
e non erano in questione.

**Cosa non decide.** Le condizioni d'uso dei dati del fornitore --- conservazione
delle richieste, uso per l'addestramento --- non sono state registrate per NVIDIA
e questa voce non ne pone come requisito. Sono un criterio di scelta del modello
commerciale in `docs/DA-DECIDERE.md` §3, da leggere sulla documentazione del
fornitore e da citare con la data, non da ricordare.

**Enforced in** `experiments/rq5_open_vs_commercial/commercial_no_retrieval.yaml` e
`experiments/rq5_open_vs_commercial/commercial_retrieval.yaml`, che la citano
accanto al `base_url` da riempire (i due scheletri che li hanno preceduti sono
stati sostituiti da D111). Non c'è un controllo nel codice, e non
potrebbe esserci: nessuna riga distingue un host commerciale da uno locale, ed è
proprio ciò che tiene valido il confronto di RQ5.

## D109. Il braccio long-context di RQ4 riceve il corpus senza soluzioni svolte, in quattro ordini, con lo stesso generatore dei bracci RAG

**Status**: decisa dall'autore il 2026-09-15, su un conteggio fatto lo stesso
giorno. Ritira la nota del 2026-09-07 in
`experiments/rq4_rag_vs_longcontext/config.yaml` che fissava una finestra da un
milione di token, e corregge D40.

**Il conteggio.** `scripts/rq4_corpus_tokens.py` estrae i due libri come fa
l'indice e conta con il tokenizer di `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16`
alla revisione servita sul cluster (`2dc98e2a`):

| | caratteri | token |
|---|---|---|
| corpus intero | 1,068,908<!--verify:corpus_characters_total--> | 401,951<!--verify:corpus_tokens_full--> |
| senza soluzioni svolte | 500,424<!--verify:corpus_characters_without_solutions--> | 175,649<!--verify:corpus_tokens_without_solutions--> |

La stima di D40 (267--356 mila token a 3--4 caratteri per token) sottostimava il
corpus intero, ed era riferita al corpus sbagliato. Decima cifra scritta a mano in
questo repository risultata falsa; la nota del 2026-09-07 era costruita sopra.

**Tre scelte.**

- **Niente soluzioni svolte nel contesto**, per la ragione di D45: il libro degli
  esercizi è insieme corpus e sorgente degli item, e un contesto che contiene la
  soluzione dell'autore non distingue *risolvere* da *ricopiare*. Si tolgono le
  stesse regioni che toglie l'indice (`indexable_regions`), così i due bracci
  leggono lo stesso libro.
- **Lo stesso generatore dei bracci RAG, alla sua finestra di default.** Il
  `config.json` dello snapshot pinnato dichiara `max_position_embeddings` 262,144,
  ed è il limite con cui vLLM serve il modello se non riceve `--max-model-len`; il
  corpus lascia circa 86 mila token a istruzioni, problema e soluzione. Così RAG e
  long-context differiscono solo in come il contesto arriva al modello. Il valore
  sta nel config e nel manifest, non in tesi (D40). Quanto regga su 4 A100 una
  richiesta di quella lunghezza va misurato su pochi item prima della corsa intera.
- **Quattro condizioni posizionali**: ordine dei libri; materiale pertinente
  all'item in testa, in mezzo, in coda. Scelte tutte e quattro dall'autore. **Il
  costo non è lo stesso**: solo l'ordine dei libri lascia il corpus un prefisso
  identico per ogni item, che vLLM riusa; spostare il materiale pertinente cambia il
  prefisso a ogni item. Il costo si riporta quindi per condizione, mai mediato.

**Il costo** si riporta in token e secondi per item (già registrati da
`Solution.prompt_tokens` / `completion_tokens` / `latency_ms`) e **anche in
valuta**, scelta dell'autore. Il listino va preso con la data e citato; il
fornitore di riferimento non è ancora scelto.

**Cosa resta aperto** (`docs/DA-DECIDERE.md` §15): quale materiale conta come
pertinente a un item nelle tre condizioni spostate, e il listino prezzi.

**Enforced in** `scripts/rq4_corpus_tokens.py` (il conteggio),
`scripts/verify_prose.py` (`corpus_tokens_full`, `corpus_tokens_without_solutions`,
`corpus_characters_without_solutions`), `experiments/rq4_rag_vs_longcontext/config.yaml`
(`long_context_window_tokens`, `positions`) e `docs/chapters/04_design.tex` §4.6.

## D110. Nelle condizioni posizionali di RQ4 si spostano le unità citate dall'autore, non il loro capitolo

**Status**: decisa dall'autore il 2026-09-15, su una misura fatta lo stesso
giorno. Chiude il punto (a) di `docs/DA-DECIDERE.md` §15, lasciato aperto da D109.

**La domanda.** Tre delle quattro condizioni di D109 spostano «il materiale
pertinente all'item» in testa, in mezzo o in coda al contesto. Serve dire che
cos'è, e le due letture ovvie producono esperimenti diversi.

**Cosa è stato misurato** (`scripts/rq4_corpus_tokens.py`, tabelle `chapters.csv`
e `relevant_units.csv`, tokenizer di Nemotron). I giudizi di D55 indicano unità ---
il teorema o la definizione che la soluzione cita con `\ref` --- e le unità stanno
nei richiami di teoria del libro degli esercizi, che ha cinque capitoli e nessuna
sezione.

- Un capitolo, senza soluzioni svolte, pesa da
  14,853<!--verify:rq4_chapter_tokens_min--> a
  40,336<!--verify:rq4_chapter_tokens_max--> token.
- 96<!--verify:rq4_items_cited_across_chapters--> item su 287 citano unità di più
  di un capitolo.
- Le unità citate di un item pesano in mediana
  738<!--verify:rq4_cited_units_tokens_median--> token, al massimo
  5,100<!--verify:rq4_cited_units_tokens_max-->.
- Per 170<!--verify:rq4_items_cited_in_own_chapter--> item tutte le unità citate
  stanno nel capitolo dell'esercizio stesso.

**Scelto: si spostano le unità citate.** Si tolgono dal punto in cui stanno e si
inseriscono nella posizione della condizione; il resto del corpus resta
nell'ordine dei libri. Le ragioni, in ordine.

- **Separa la posizione dal volume.** Spostare il capitolo muove fino a un quarto
  del contesto, e per gli item citati su più capitoli molto di più: le condizioni
  differirebbero per quanto testo si sposta, e di quanto cambierebbe da item a
  item. È la confusione che D95 ha dovuto separare in RQ1, su un altro asse.
  Spostando le unità il contesto contiene lo stesso testo in tutte e tre le
  condizioni, e cambia solo dove sta quel pezzo.
- **«In mezzo» resta definibile.** Un blocco che è metà del contesto non ha un
  mezzo in cui stare.
- **È il disegno della letteratura** (`liu2024lostmiddle`): il documento che serve,
  spostato fra distrattori. Il risultato si legge accanto a quello.
- **È la stessa verità di terreno di RQ1**, già firmata e usata, quindi i due bracci
  si misurano con lo stesso metro.

**Tre dettagli, decisi con la scelta.**

- **«In mezzo»** è il confine di unità più vicino alla metà del corpus, contata in
  token.
- **La domanda viene sempre dopo il corpus**, quindi «in coda» vuol dire
  adiacente alla domanda, e il testo lo dichiara.
- **Nella condizione in ordine dei libri le unità citate hanno già una
  posizione**, e varia con il capitolo dell'item. Si registra per item a che token
  cadono la prima e l'ultima (`first_cited_token_offset`,
  `last_cited_token_offset`), così anche quella condizione porta informazione
  posizionale.

**Costo, e va detto dove compare una cifra.** «Pertinente» vuol dire *citato
dall'autore*: il materiale usato e non citato resta al suo posto, come in RQ1 (D55,
D89). I 25 item senza giudizio entrano solo nella condizione in ordine dei libri.
Spostare un'unità la toglie dal suo contesto nel capitolo, e questo è parte della
manipolazione, non un difetto da correggere. E nessuna delle tre condizioni
spostate lascia a vLLM un prefisso comune fra item: il prompt cambia dal primo
punto toccato in poi.

**L'ordine dei due libri, deciso lo stesso giorno dall'autore: prima la teoria,
poi gli esercizi**, come il corso li insegna. Non è un dettaglio: fissa dove cade
«in mezzo» e ogni posizione registrata nella condizione in ordine dei libri. Con la
teoria davanti le unità citate --- tutte nel libro degli esercizi --- partono dopo i
38,424<!--verify:theory_book_tokens--> token del libro di teoria, e le posizioni in
`relevant_units.csv` sono contate nel contesto intero, non dentro il libro.

**Enforced in** `scripts/rq4_corpus_tokens.py` (`measure_relevant`, `BOOK_ORDER`),
`scripts/verify_prose.py` (le sonde `rq4_*`),
`experiments/rq4_rag_vs_longcontext/config.yaml` (`positions`) e
`docs/chapters/04_design.tex` §4.6.

## D111. RQ5: tre generatori per due condizioni, un giudice fisso, e la verifica che rileva senza correggere

**Status**: decisa dall'autore il 2026-09-15, su una proposta discussa voce per
voce. Modifica D46 in un punto: il giudice può avere un modello suo. Il modello
commerciale, il piccolo open e il modo di servirlo restano aperti
(`docs/DA-DECIDERE.md` §3).

**Cosa chiede la domanda.** RQ5 chiede se grounding e verifica *compensano* il
divario fra modelli. Compensare confronta due divari, senza e con gli strati: due
bracci entrambi con retrieval misurano un divario solo e non dicono se gli strati
lo hanno ridotto. Quindi **ogni generatore corre in due condizioni**: senza
retrieval, e con il retrieval a posizione fissa.

**L'architettura è la pipeline fissa**, non l'agente. L'agent loop non esiste,
e RQ5 non lo aspetta; la versione agentica si aggiunge se RQ2 arriva in tempo.
Il costo va detto nel capitolo con queste parole: **nella pipeline fissa la
verifica rileva e non corregge.** Un passo refutato resta nella soluzione, quindi
la domanda sulla verifica diventa «quanti errori del modello più debole vengono
segnalati», non «quanti ne vengono tolti». La seconda è RQ2.

**Tre generatori.** Il riferimento Nemotron; un modello open più piccolo, Llama o
Qwen come prometteva il capitolo 1; un commerciale. La ragione del piccolo è una
misura, non la promessa: con Nemotron il retrieval non muove la correttezza
nemmeno quando il materiale arriva (D100, D101), e la lettura più semplice è che
un modello da 120B l'algebra lineare del primo anno la sa già. Se il grounding
può compensare qualcosa, è su un modello che non la sa. **La scelta si fa per
livello di capacità, non per licenza**: nei livelli di LinAlg-Bench citati nel
capitolo 2 modelli open stanno nel livello alto e modelli commerciali in quello
basso, quindi «commerciale» non vuol dire «più forte».

**La condizione con retrieval è la cella di D100**: budget 2.048 caratteri,
`k=20`, tetto 28.000, query riformulata, braccio fixed size. Fixed size perché
guida le metriche di retrieval a ogni budget (D87), non per il downstream, dove
nessun braccio si separa. La cella sono flag di `scripts/rq1_downstream.py` e non
entrano nel config hash, quindi i config la dichiarano in `extras.retrieval_cell`
e lo script rifiuta di partire con flag diversi.

**La query riformulata è quella di Nemotron, per tutti.** Il file di D99 è
riusato in ogni braccio, così il contesto recuperato è identico e varia solo il
generatore. Se ogni modello riformulasse da sé varierebbe anche la ricerca, e la
differenza fra modelli mescolerebbe «sa cercare» e «sa risolvere». Il costo, da
dire: il grounding del braccio commerciale è costruito con query del modello open.

**Il prompt è v17, byte per byte** quello di `rq3_gal_final` e delle corse
downstream (`prompts/generation/formalise_v17.yaml`, stesso sha256). v18
peggiora il piano (D106), v19 è stato fermato dalla sua soglia (D107). **Anche
Nemotron si riesegue** dentro RQ5 invece di riusare le corse chiuse: quelle sono
a commit diversi, prima della guardia estesa di D104, e due bracci a codice
diverso non sono ad architettura fissa.

**Il giudice è Nemotron in tutti i bracci, e questo modifica D46.** D46 dà al
giudice il backend della corsa, perché un manifesto non possa nominare un modello
mentre il giudice ne usa un altro. La ragione resta, il mezzo cambia: un config
può dichiarare `validator_backend`, costruito dallo stesso registro e passato al
solo validator, e registrato nel manifesto e nell'hash. Senza, vale il
comportamento di prima, e l'hash dei config esistenti non cambia. **Un config RQ5
con un validator deve dichiararlo**, anche nel braccio Nemotron, così lo
strumento è nominato allo stesso modo in ogni file.

**Il costo del giudice fisso, da riportare come minaccia**: nel braccio Nemotron
il giudice valuta il proprio testo, ed è già misurato come indulgente (D92).
Un'eventuale preferenza per i propri testi restringerebbe il divario misurato,
cioè spingerebbe verso «gli strati compensano». Per questo **il CAS è lo
strumento primario di RQ5** negli strati verificabili: è l'unico indipendente da
tutti i generatori. Le sue coperture dipendono da come ogni modello emette i
claim, quindi i denominatori si riportano sempre, insieme ai tassi della sonda di
emissione, rifatta per ogni generatore con v17 a `--repeat 3` (D48).

**Cosa non decide.** Quale commerciale e quale piccolo open; come servire il
piccolo open, dato che il giudice occupa i quattro A100 di un nodo; se un modello
che inventa claim nei controlli della sonda si esclude o corre con i tassi
accanto.

**Enforced in** `src/linalg_rag/config.py` (`ExperimentConfig.validator_backend`,
`ExperimentConfig.snapshot`), `src/linalg_rag/experiments/run.py`
(`_build_components`), `src/linalg_rag/evaluation/benchmarks.py` (`run_rq5`),
`scripts/rq1_downstream.py` (`refuse_cell`, `build_trio`),
`experiments/rq5_open_vs_commercial/`, `prompts/generation/formalise_v17.yaml`,
`tests/test_rq5_arms.py` e `tests/test_rq5_endpoint_swap.py`.

## D112. RQ5: GPT-5.2 come commerciale, Llama-3.3-70B come piccolo open, due nodi per servirlo, e la sonda che esclude chi inventa

**Status**: decisa il 2026-09-15 su delega dell'autore, che ha affidato le tre
domande lasciate aperte da D111. Ogni fatto sui modelli qui sotto è letto dalla
documentazione del fornitore o dal Hub in quella data, con la fonte; nessuno è
ricordato. Due punti non si sono potuti leggere, e per ciascuno l'esito
alternativo è fissato qui, prima della prima chiamata.

### Il commerciale: `gpt-5.2-2025-12-11`

**Perché non il livello alto, come D111 chiedeva.** Nei livelli di LinAlg-Bench
citati nel capitolo 2 i commerciali del livello alto sono OpenAI-o1 e
Gemini-3.0-Pro. Nessuno dei due passa i criteri di protocollo:

* **Gemini** si raggiunge in chat-completions solo dal livello di compatibilità,
  `https://generativelanguage.googleapis.com/v1beta/openai/`: il backend rifiuta
  un `base_url` che non finisce nel prefisso di versione, e la documentazione
  dice che i parametri non elencati «will be silently ignored by the compatibility
  layer» --- `temperature` e `response_format` non sono elencati. È il fallimento
  che il criterio 3 esclude: un parametro scritto nel manifesto e mai applicato.
  Fonte: ai.google.dev/gemini-api/docs/openai. Gemini 3 Pro inoltre non compare
  fra i modelli stabili (ai.google.dev/gemini-api/docs/models);
* **o1**: lo snapshot `o1-2024-12-17` è deprecato, con rimozione dall'API l'11
  dicembre 2026 (developers.openai.com/api/docs/deprecations). Una corsa che non
  si può ripetere pochi mesi dopo la discussione non ha uno snapshot fissabile
  nel senso del criterio 1.

**Quindi il livello più alto che passa i criteri**, che è l'intermedio: GPT-5.2,
36--54% sui determinanti 5×5 nel capitolo 2, contro lo 0--12% del livello basso
in cui sta Llama-3.3-70B. Il divario fra commerciale e piccolo open resta
sostenuto dalla bibliografia, ed è ciò che RQ5 ha bisogno di vedere.

Letto su developers.openai.com/api/docs/models/gpt-5.2: snapshot datato
`gpt-5.2-2025-12-11`; Chat Completions supportato; structured outputs
supportati; `reasoning.effort` con default `none`, quindi il modello non ragiona
se non gli si chiede di farlo, e il backend non lo chiede. Non compare fra i
deprecati: vi compaiono solo gli alias `gpt-5.2-chat-latest`. Endpoint
`https://api.openai.com/v1` (developers.openai.com/api/docs/quickstart). Dati
(developers.openai.com/api/docs/guides/your-data): non usati per l'addestramento
senza opt-in, log di abuse monitoring fino a 30 giorni.

**Il punto non documentato: `temperature`.** Nessuna pagina letta dice se
GPT-5.2 accetta `temperature: 0.0`. Il backend lo invia e non lo scarta mai (D46),
quindi un rifiuto è un HTTP 400 alla prima chiamata della sonda, non un silenzio.
**Se lo rifiuta**, il braccio corre senza `temperature`, al default del
fornitore, e l'asimmetria di decodifica si riporta insieme alla colonna dei casi
instabili della sonda a `--repeat 3`, che è la misura di quanto conta. Non si
cambia modello per questo: il livello di capacità è la ragione della scelta, la
temperatura una condizione da misurare.

### Il piccolo open: `meta-llama/Llama-3.3-70B-Instruct`, revisione `6f6073b423013f6a7d4d9f39144961bfbfbc386b`

Due candidati, entrambi nominati dal capitolo 1 ed entrambi nel livello basso
del capitolo 2. Letti sul Hub:

| | Llama-3.3-70B-Instruct | Qwen2.5-72B-Instruct |
|---|---|---|
| revisione | `6f6073b4...` | `495f3936...` |
| accesso | approvazione manuale di Meta | libero |
| finestra | 128k (model card) | 32.768 in `config.json`; oltre serve YaRN, che la card dice peggiorare i testi corti |
| generazione | --- | «generation 8192 tokens» (model card) |
| `generation_config.json` | `temperature: 0.6`, `top_p: 0.9`, nessun `repetition_penalty` (letto dopo l'approvazione) | `repetition_penalty: 1.05`, `top_k: 20` |

**Llama, per la finestra.** Il generatore chiede `max_output_tokens: 16384`
perché soluzioni reali ne hanno chiesti fino a 9.478 (config di `rq3_gal_final`),
e la cella con retrieval mette 28.000 caratteri di contesto nel prompt. Qwen
dichiara una generazione di 8.192 token e una finestra di 32.768: troncherebbe
soluzioni che gli altri due completano, e una soluzione troncata è scartata, non
scorata. È un difetto del confronto, non del modello. Llama ha anche l'unica
evidenza di questo repository sul contratto JSON fuori da Nemotron: nella sonda
del giudice ha risposto a 11 casi su 11 senza violarlo.

**Il punto aperto: l'accesso** --- chiuso il 2026-09-15: richiesto e concesso lo
stesso giorno, e `config.json` alla revisione fissata dichiara 131.072 posizioni
in bfloat16. Il modello è ad approvazione manuale, e la richiesta la fa una
persona dal proprio account. **Se l'accesso non è concesso
entro il 2026-09-18**, il piccolo open è Qwen2.5-72B-Instruct alla revisione
sopra, e il troncamento si misura invece di essere evitato: la sonda e una corsa
`--limit` registrano `finish_reason: length`, e il tasso si riporta.

### Come si serve: due nodi in un job solo

Il giudice Nemotron occupa i quattro A100 di un nodo; il piccolo open non ci sta
accanto. **Un job Slurm su due nodi**: il giudice e la corsa sul primo, il
generatore sul secondo, esposto sul primo a `127.0.0.1:8001` da un inoltro di
porta. Il config nomina quell'indirizzo, così resta completo e non dipende dal
nome di un nodo che cambia a ogni job. Scartate: due passate, che richiedono
codice nuovo nell'harness e un checkpoint in due fasi; il generatore
sull'endpoint ospitato, che serve un modello di cui si conosce solo il nome.

**Ogni server locale di RQ5 parte con `--generation-config vllm`**, così nessun
default del modello entra nella decodifica: il `repetition_penalty` di Qwen si
applicherebbe anche in greedy. Per Nemotron non cambia nulla di misurato: la
richiesta sovrascrive `temperature`, e a temperatura zero il suo `top_p` non
conta. Il job verifica che il flag esista nella vLLM
installata prima di caricare i pesi.

### La sonda esclude chi inventa, e non chi declina

Prima di ogni corsa GAL la sonda di emissione gira per il generatore con
`formalise_v17.yaml` e `--repeat 3`, sullo stesso file di casi con cui gira
Nemotron. **Un generatore è escluso** se i claim inventati nei casi di controllo,
sommati sulle tre ripetizioni, superano quelli di Nemotron: un claim inventato
produce una certificazione che nulla sostiene (D48), il fallimento peggiore.
**Declinare, emettere envelope malformati o illeggibili dal CAS non esclude**:
costa copertura, D2 vieta di leggerla come errore, e i tassi si riportano
accanto ai risultati.

Un escluso è riportato come tale, con i suoi tassi, e si sonda il candidato
successivo dello stesso lato: Qwen2.5-72B per l'open; per il commerciale
`gpt-5.4-2026-03-05`, snapshot datato dello stesso fornitore e dello stesso
formato del filo (developers.openai.com/api/docs/models/gpt-5.4), che però non è
fra i modelli valutati nel capitolo 2 --- il suo livello andrebbe detto non
sostenuto.

### Due correzioni, 2026-09-15, dopo il lancio delle corse Nemotron (D113)

**Il flag `--generation-config vllm` è richiesto solo dove cambia la decodifica.**
Le due corse Nemotron di RQ5 sono in coda con lo sbatch di sempre, che non lo
passa, come ogni corsa Nemotron precedente e le quattro long-context di RQ4.
Non cambia nulla di misurato, per la ragione scritta sopra: la richiesta
sovrascrive `temperature`, e in greedy `top_p` non conta. Lo stesso vale per
Llama, il cui `generation_config.json` porta solo `temperature` e `top_p`.
**Il flag resta obbligatorio per Qwen**, il cui `repetition_penalty` agirebbe
anche in greedy. La regola precedente, «ogni server locale», chiedeva più di
quanto la ragione giustifichi, e avrebbe separato le corse Nemotron di RQ5 da
quelle di RQ4 con cui D113 le condivide.

**La sonda di Nemotron segue le sue corse invece di precederle.** Nemotron è il
riferimento del cancello, non un generatore da ammettere, quindi la sua sonda
con `formalise_v17.yaml` non decide se le sue corse partono. Si fa allo stesso
commit, e **prima** delle corse di Llama e di GPT-5.2, di cui fissa la soglia.

### Esito della sonda di Nemotron, e la soglia che ne viene (2026-09-15)

Job 562951, commit `f958b24` (quello delle sue due corse), `formalise_v17.yaml`,
88 casi, `--repeat 3`, uscita 0. Nessuna cifra riportabile (D48). **Claim
inventati nei casi di controllo: 2 su 16**, gli stessi due casi in tutte e tre le
ripetizioni, con 0 casi instabili su 88: `decline-skew-without-coordinates`
inventa una `relative_position` e `equation-control-single-equation`
un'`equality`, gli stessi due casi che D106 aveva trovato sotto v17. Il resto: ben formati 43/62,
kind corretto 38/62, letti dal CAS 42/62, esito atteso 11/14, declinati a
ragione 14/16, a torto 4/66.

**La soglia, quindi, contata come la sonda la conta.** Un generatore è escluso se
le coppie (caso di controllo, ripetizione) in cui inventa un claim sono più di
**6 su 48**, cioè più di quelle di Nemotron. Per coppie e non per casi, perché un
generatore instabile può inventare in una ripetizione su tre, e contare il caso
una volta sola lo nasconderebbe.

**Le due corse Nemotron sono chiuse**, allo stesso commit e ad albero pulito:
senza retrieval run `5e46c85d51f0`, con retrieval run `70737bc40bda`, 312 item
ciascuna. D116 fissa come leggerli per RQ5, e la sua cella primaria non li usa.

### Come si serve, costruito il 2026-09-15

`hpc/rq5_two_node.sbatch` alza il giudice sul primo nodo e il generatore sul
secondo, con `srun`. **L'inoltro è un relay TCP in Python** (`hpc/tcp_relay.py`),
non `ssh -L` né `socat`: nessuno dei due è noto essere disponibile, o permesso,
fra i nodi di calcolo, e scoprirlo dopo aver caricato due modelli costerebbe
entrambe le allocazioni. **Il server del secondo nodo chiede una chiave**:
ascolta sulla rete del cluster, condivisa con gli altri progetti, e un endpoint
aperto per ore sarebbe usabile da chiunque la raggiunga. La chiave è casuale,
generata nel job e mai scritta su disco; vLLM 0.28.0, quella installata, la legge
da `VLLM_API_KEY`, e i config del piccolo open nominano la variabile
`RQ5_GENERATOR_API_KEY`. Il job si rifiuta di partire se il server risponde
senza chiave, se il config nomina un altro modello, revisione, indirizzo o
variabile, e se i pesi non sono sul disco. **Non è ancora stato eseguito**: il
primo lancio è con `LIMIT=3` sulla condizione con retrieval, dove `--limit` è un
flag e il checkpoint è lo stesso della corsa intera.

### Llama è ammesso, il job a due nodi funziona, e le sue corse sono in coda (2026-09-16)

**La sonda di Llama** (job 563246, commit `280b786`, `formalise_v17.yaml`,
`--repeat 3`): **2 casi di controllo su 16 inventano un claim**, stabili sulle tre
ripetizioni, cioè 6 coppie su 48 --- **esattamente quante Nemotron**, e la soglia
è «più di 6». Llama **non è escluso**; Qwen2.5-72B resta il candidato successivo e
non serve. I due casi non sono gli stessi: Llama inventa su
`decline-general-proof` (con un envelope che non nomina nemmeno un kind) e su
`equation-control-single-equation`, Nemotron su quest'ultimo e su
`decline-skew-without-coordinates`. Le altre colonne non decidono nulla e non
sono riportabili (D48).

**Il job a due nodi ha girato** (563247, `MODE=downstream`, `LIMIT=3`, nodi
`gnode04` e `gnode06`): i due server si sono alzati, il relay ha esposto Llama a
`127.0.0.1:8001`, e la corsa è uscita con 0 su tre item. È la sola cosa che
nessun test locale poteva dire. Il costo osservato sui tre item comprende la
costruzione dell'indice e non si estrapola.

**Le due corse di Llama sono in coda** (563252 con retrieval, 563253 senza),
concatenate, al commit `280b786`.

**Vincolo che ne segue, e va tenuto:** la cella primaria di D116 confronta Llama
e GPT-5.2, quindi **le corse di GPT-5.2 devono partire dallo stesso commit**
`280b786`, o il report rifiuta il verdetto (D111). Il clone sul cluster non si
aggiorna finché non sono partite: le corse leggono il codice presente quando
partono, e un anello della catena che riprende dopo un aggiornamento girerebbe
con codice diverso da quello dei suoi predecessori.

**Enforced in** `experiments/rq5_open_vs_commercial/small_open_no_retrieval.yaml`,
`experiments/rq5_open_vs_commercial/small_open_retrieval.yaml`,
`experiments/rq5_open_vs_commercial/commercial_no_retrieval.yaml` e
`experiments/rq5_open_vs_commercial/commercial_retrieval.yaml`, che portano i due
modelli con revisione e snapshot, `hpc/rq5_two_node.sbatch` e `hpc/tcp_relay.py`,
che servono il piccolo open, e `tests/test_rq5_two_node.py`, che esegue il
lettore del config del job sui due config e il relay contro un server locale.

## D113. Il braccio RAG e il controllo di RQ4 sono le due corse Nemotron di RQ5, allo stesso commit delle quattro long-context

**Status**: decisa dall'autore il 2026-09-15. Chiude il punto (c) di
`docs/DA-DECIDERE.md` §15.

**La domanda.** RQ4 confronta il contesto lungo con RAG, e un confronto vale
solo se i bracci differiscono nel contesto e in nient'altro (D109). Serve un
braccio RAG e un controllo senza retrieval con lo stesso generatore, prompt,
giudice e verificatore del braccio long-context, e che registrino il costo per
item --- cosa che nessuna corsa chiusa fa, perché tutte precedono 40ee7c6.

**Scelto: le due corse Nemotron di RQ5, lanciate insieme alle quattro di RQ4.**
`experiments/rq5_open_vs_commercial/nemotron_retrieval.yaml` è il braccio RAG,
nella cella di D100 (fixed size, budget 2.048 caratteri, `k=20`, tetto 28.000,
query riformulata): la configurazione di retrieval più forte misurata, quella in
cui un'unità pertinente arriva nel prompt per quattro item su cinque (D99).
`nemotron_no_retrieval.yaml` è il controllo. Il config long-context è il secondo
file più il corpus, e `tests/test_rq4_long_context.py` lo tiene.

**Perché queste e non copie con un nome di RQ4.** I file esistono, sono già
tenuti uguali fra loro da `tests/test_rq5_arms.py`, e servono anche a RQ5: due
copie sarebbero due config da tenere allineati a mano. RQ4 non aspetta i due
modelli di RQ5 che mancano, perché non gli servono.

**Il volume non è pareggiato, e non deve esserlo.** Il braccio RAG porta al
massimo 28.000 caratteri, il long-context circa 500.000: la differenza di volume
è ciò che RQ4 confronta, e il costo si riporta accanto alla correttezza.

**Costo, e un rischio da non dimenticare.** Se RQ5 cambia codice prima di far
girare gli altri due generatori, D111 chiede che le corse Nemotron si rifacciano
allo stesso commit di quelle: altre due corse. **Il checkpoint di una corsa è
nominato dall'hash del config, non dal commit** (D64): rilanciando gli stessi due
file a un commit diverso, il runner riprenderebbe questi item come già fatti e
produrrebbe una corsa mescolata fra due commit, senza che nulla lo segnali. Chi
rifà le corse Nemotron di RQ5 a un altro commit deve prima spostare i checkpoint
`results/rq5_nemotron_no_retrieval/.checkpoint-*` e
`results/rq1_downstream/rq5_nemotron_retrieval/.checkpoint-*`.

**Enforced in** `experiments/rq4_rag_vs_longcontext/config.yaml` (il commento che
nomina i due bracci), `scripts/rq4_long_context.py` e
`tests/test_rq4_long_context.py` (`test_the_generator_is_rq5s_nemotron_arm`).

## D114. RQ2: le quattro regole del ciclo agentico --- retrieval libero, rigenerazione solo su ciò che si può riparare, diagnosi senza la risposta, ultimo tentativo

**Status**: decisa dall'autore il 2026-09-15, sulle proposte scritte nella stessa
sessione. Chiude il `\todo` della sezione sull'orchestrazione agentica del
capitolo 4. **Il budget resta aperto** (numero massimo di rigenerazioni, di
chiamate totali e per strumento): delimita il costo che RQ2 riporta, e in
`experiments/rq2_agentic/config.yaml` è `TODO_UNDECIDED`.

**La domanda.** Il ciclo verifica-e-rigenera è ciò che RQ2 misura, ed era
progettato solo nella superficie: registro, budget e traccia (`agent/tools.py`).
Quattro regole ne decidono il comportamento, e ognuna cambia che cosa RQ2
attribuisce all'agente.

**1. Il retrieval lo decide l'agente, con una query sua, a ogni turno.** Nessuna
regola fissa quando cercare e con che cosa: una regola così è la pipeline del
controllo, e il confronto non conterrebbe più un agente. Lo strumento resta
disponibile anche dopo una refutazione. D100 ha mostrato che il retrieval a
posizione fissa non sposta la correttezza nemmeno quando il materiale pertinente
arriva nel prompt per quattro item su cinque, e la riformulazione fissa di D99
resta il riferimento non agentico più forte: se un agente che cerca da sé non la
supera, non è la ricerca ad aiutare.

**2. Si rigenera su ciò che si può riparare, e solo lì.**

- `refuted`: la soluzione si rigenera dal passo refutato;
- `abstained` per `unparseable` o `unsupported_claim_kind`: si riformalizza solo
  quel passo, senza toccarne la matematica --- il difetto è nella scrittura del
  claim;
- `abstained` per `undecidable`, `timeout`, `no_formal_claim`,
  `missing_reference`, ed `error`: nessuna azione.

L'alternativa discussa era rigenerare su ogni astensione, e i numeri della corsa
GAL finale (`results/rq3_gal_final/d86d308d7a69`, non auditata; qui servono al
disegno, non alla tesi) dicono perché no. Dei 2.527 passi, 1.446 non producono
alcun claim: contarli come astensione farebbe rigenerare quasi ogni soluzione.
Delle 330 astensioni sui claim, 183 sono `unparseable` e 51
`unsupported_claim_kind`, riparabili riscrivendo il claim; 96 sono `undecidable`,
spesso soluzioni parametriche in cui astenersi è la risposta giusta. Rigenerare
lì spinge il modello a riscrivere passi corretti finché diventano verificabili, e
un passo riscritto sotto quella pressione rischia il claim del tipo sbagliato,
che il CAS refuta anche se il passo era vero (seconda riga del criterio di
ammissione, D48). `error` è un guasto del verificatore, non del generatore.

Conseguenza attesa: **il tasso di astensione resta alto sotto il ciclo**, ed è la
misura, non un ciclo che non funziona.

**3. Al generatore tornano passo, claim formalizzato ed esito --- non la
spiegazione della refutazione.** Il `detail` di una refutazione porta spesso il
valore giusto; dalla stessa corsa: `1 is not an eigenvalue over QQ; they are
['0']`, `the condition holds exactly for h in [1]`, `the subspace has dimension
4, the claim says 3`. Passarlo farebbe correggere il CAS, e RQ2 attribuirebbe
all'agente una correzione di SymPy. Il `detail` di un'astensione riparabile
invece passa: parla della sintassi del claim, non del risultato.

**4. Ci si ferma quando una passata non contiene nulla che attivi la regola 2, o
al budget; si restituisce l'ultimo tentativo.** Il "ho finito" dell'agente non
basta: un modello dichiara chiusa una soluzione sbagliata quanto una giusta. E
non si sceglie il tentativo migliore secondo il CAS, perché scegliere con lo
strumento che poi misura sposta la misura verso quello strumento.

**Che cosa ne segue per la misura.** Il CAS è insieme il segnale del ciclo e uno
degli strumenti che ne valutano l'esito, e un ciclo che rigenera finché nulla è
refutato abbassa le refutazioni per costruzione --- anche solo formalizzando
meno. Quindi il braccio agentico si valuta anche con il giudice e con l'audit
umano, e la **copertura del CAS** (la quota di passi che produce un claim) si
riporta per ogni tentativo accanto ai suoi tassi.

**Il controllo**: deciso da D117, che corregge la proposta scritta qui. Non è
`rq5_nemotron_retrieval` riusato --- quelle corse sono a un altro commit --- ma
`experiments/rq2_agentic/control.yaml`, una sua copia con un `experiment_id`
proprio, corsa allo stesso commit del braccio agentico. Per questo ogni blocco
del config RQ2 tranne `extras.agent_loop` è quello del controllo, e
`scripts/rq1_downstream.py` rifiuta un config che dichiara `agent_loop`: lo
caricherebbe senza errori e scriverebbe le cifre del controllo sotto
l'identificatore del braccio agentico. La guardia è sul ciclo e non sulla
research question, perché il controllo è a sua volta un config RQ2 e quello
script è proprio ciò che lo lancia.

**Enforced in** `experiments/rq2_agentic/config.yaml` (`extras.agent_loop`),
`docs/chapters/04_design.tex` (sezione sull'orchestrazione agentica),
`scripts/rq1_downstream.py` (`refuse_config`) e `tests/test_rq1_downstream.py`
(`TestTheAgenticArmIsNotRunHere`).

## D115. RQ4: che cosa conta come «competitivo» e come «effetto della posizione», fissato prima di leggere le sei corse

**Status**: decisa dall'autore il 2026-09-15, dopo che le sei corse di D113 erano
finite e **prima che una sola accuratezza fosse letta**: di quelle corse erano
stati controllati soltanto il numero di item e il commit. È la regola di D100
applicata a RQ4.

**Una cella decide, le altre si stampano senza verdetto.** Il giudice sullo strato
fully verifiable, come in D100, sugli item che tutti e sei i bracci hanno ricevuto
(i 287 con un giudizio di D55). Il CAS e gli altri strati si riportano accanto,
sempre con il denominatore, mai mediati (D1).

**Quattro criteri.**

1. **Competitivo.** L'ordine dei libri è competitivo con RAG se la sua accuratezza
   non è più bassa di quella del braccio RAG di oltre due errori standard binomiali
   combinati. L'ordine dei libri, e non la migliore delle quattro disposizioni:
   sceglierne una dopo averle viste sarebbe il ritaglio che D100 vieta. Il report
   stampa accanto l'ampiezza della soglia, perché con circa 160 item decisi per
   braccio «competitivo» vuol dire *nessuna differenza rilevabile a questa
   numerosità*, non *equivalente*.
2. **Effetto della posizione.** Una disposizione spostata ha un effetto se si
   discosta dall'ordine dei libri di oltre due errori standard combinati, in una
   direzione o nell'altra. Tre confronti a due errori standard ciascuno: la
   probabilità di almeno un falso allarme non è trascurabile, e il testo lo dice.
3. **Costo.** Rapporto fra le mediane per item, long-context su RAG, dei token di
   prompt del generatore e dei secondi. Nessuna soglia: il «a che costo» della
   domanda si legge accanto alla correttezza, non diventa un sì o un no. Il prezzo
   in valuta resta aperto (`docs/DA-DECIDERE.md` §15).
4. **Fallimenti di generazione.** Si riportano per braccio. **Se i tassi di due
   bracci differiscono di oltre due errori standard combinati, il loro confronto di
   accuratezza è NON CONFRONTABILE** e non riceve il verdetto dei punti 1 o 2:
   quando un braccio fallisce su più item, e plausibilmente su quelli difficili,
   l'accuratezza sui decisi è misurata su un insieme diverso. Scelta dell'autore
   fra tre opzioni. I fallimenti restano non sbagliati (D2): cambia il verdetto,
   non il conteggio.

**Il test resta non appaiato, come in D100**, anche se gli item sono gli stessi
nei bracci. Un test appaiato sarebbe più potente e renderebbe RQ4 illeggibile
accanto a RQ1. Le coppie discordanti (giusto in un braccio e sbagliato nell'altro)
si stampano come descrizione, senza un secondo verdetto.

**Il controllo senza retrieval è un riferimento, non un criterio**: la differenza
fra l'ordine dei libri e il controllo si stampa con la sua ampiezza, senza parola.

**Enforced in** `scripts/rq4_report.py` (`competitive`, `position_effect`,
`comparable`, `print_verdicts`) e `tests/test_rq4_report.py`
(`TestTheD115Criterion`).

### Diagnosi, 2026-09-16: il calo è uniforme, e non lo spiegano né la lunghezza né la posizione

`scripts/rq4_discordant.py` (corsa `rq4_discordant-aa7b1819a783`), sugli stessi 184
item dello strato fully verifiable, giudice. **Conditional su un esito che nessuno
aveva scelto in anticipo: è una diagnosi, non un secondo verdetto** (D101).

**Il contesto lungo toglie item, non ne aggiunge.** Contro RAG: 65 giusti in
entrambi, 12 sbagliati in entrambi, **7 giusti solo con il contesto lungo e 27 solo
con RAG**. Contro il braccio senza retrieval: 75, 11, **8 contro 28**. Dei 27 item
persi contro RAG, il braccio senza retrieval ne risolve 23 su 30 (contando anche
quelli che il giudice non decide in un braccio): **non è RAG che aiuta, è il libro
intero che danneggia.**

**Quattro spiegazioni provate, e tre cadono.**

1. **La lunghezza no.** Con il libro davanti il modello scrive di meno: 6 passi
   mediani e 824 caratteri, contro 7 e 1.042 di RAG e 8 e 962 senza retrieval. Ma
   il calo **sopravvive a parità di lunghezza**: per soluzioni fino a 5 passi 0.633
   contro 0.850 (RAG) e 0.857 (controllo); da 6 a 8 passi 0.630 contro 0.886 e
   0.840; da 9 in su 0.718 contro 0.741 e 0.803. Non è che scrive meno e per questo
   sbaglia: sbaglia di più in ogni scaglione.
2. **«Cita invece di calcolare» no.** I segnali di attribuzione (D37) sono 1 item
   su 184 con il contesto lungo, 8 con RAG, 0 senza retrieval. Il libro nel prompt
   non porta il modello a citarlo. La lista dei segnali è ancora `draft`, quindi è
   anche un conteggio sulla lista.
3. **La posizione no.** Nell'ordine dei libri il materiale citato cade fra 41.541 e
   174.739 token, e l'accuratezza per terzi è 0.625, 0.646, 0.694: se qualcosa si
   muove è nella direzione opposta al «perso nel mezzo», ed è dentro il rumore.
   Coerente con le tre disposizioni spostate, che non si separano fra loro (D115).
4. **Resta la spiegazione meno specifica, e l'evidenza la sostiene per esclusione**:
   un contesto di 176 mila token peggiora il ragionamento su ogni tipo di item,
   senza una firma riconoscibile. Chiamarla «distrazione» sarebbe dare un nome a
   ciò che non è stato misurato.

**Il foglio per la verifica umana esiste, la codifica no.** `scripts/rq4_audit_sheet.py`
produce venti blocchi ciechi --- problema e soluzione, nessun verdetto, nessun nome
di braccio, ordine mescolato sotto un seme --- e una chiave separata. Il campione
non è casuale: dieci soluzioni che il giudice ha chiamato sbagliate con il contesto
lungo, quattro che ha chiamato sbagliate con RAG, sei controlli che ha chiamato
giuste. **Distorto per costruzione, come in D103**: serve a vedere se il giudice
sbaglia in modo diverso fra i bracci, non a stimare un tasso. Il foglio esce solo
sotto `results/`, che git ignora, perché porta il testo dei problemi. Chi codifica
deve essere una persona e, per D24, non l'autore del sistema: finché non succede,
ogni cifra di RQ4 che poggia sul giudice porta questo limite.

**Da dire nel capitolo con questa cautela**: i denominatori sono piccoli (dai 39 ai
60 item decisi per scaglione), il giudice non è ancora verificato da una persona
(D24), e i fallimenti di generazione restano più frequenti (15 item su 184 contro 6
di RAG e 3 del controllo), il che assottiglia i decisi in modo non casuale.

### Esito, 2026-09-15: il contesto lungo non è competitivo, la posizione non conta, e costa quasi cinque volte i token

Letto con `scripts/rq4_report.py` sulle sei corse di D113 (commit `f958b249`, albero
pulito), sui 287 item comuni. Giudice, strato fully verifiable:

| braccio | accuratezza | decisi | non scorati | token di prompt, mediana | secondi, mediana |
|---|---|---|---|---|---|
| long context, ordine dei libri | 0.655 | 145 | 20 | 202,563 | 11 |
| long context, citate in testa | 0.712 | 146 | 13 | 207,030 | 33 |
| long context, citate in mezzo | 0.671 | 143 | 16 | 202,742 | 26 |
| long context, citate in coda | 0.678 | 152 | 12 | 203,274 | 25 |
| RAG (cella di D100) | 0.817 | 142 | 10 | 42,054 | 13 |
| nessun retrieval | 0.828 | 151 | 3 | 35,488 | 13 |

1. **Ordine dei libri contro RAG: NON COMPETITIVO.** Differenza −0.162 contro una
   soglia di −0.102. Coppie discordanti: 7 item giusti solo con il contesto lungo,
   27 solo con RAG. Il criterio 4 non è scattato, ma per poco: i tassi di fallimento
   (20 e 10 su 287) differiscono di 0.035 contro una soglia di 0.037.
2. **Nessun effetto della posizione.** Testa +0.057, mezzo +0.016, coda +0.022
   rispetto all'ordine dei libri, con soglie fra 0.109 e 0.111.
3. **Costo.** Da 4,82 a 4,92 volte i token di prompt di RAG, secondo la disposizione. Il
   tempo invece si separa: l'ordine dei libri è **più veloce** di RAG (0,81 volte),
   perché vLLM riusa il corpus come prefisso comune; le disposizioni spostate, che
   lo cambiano a ogni item, costano da 1,89 a 2,48 volte.
4. **Fallimenti.** Da 12 a 20 su 287 con il contesto lungo, 10 con RAG, 3 senza
   retrieval.

**Riferimento, senza verdetto**: l'ordine dei libri sta 0.173 sotto il braccio
senza retrieval (ampiezza di due errori standard 0.100). Mettere il libro intero
nel prompt non aiuta questo generatore, e lo peggiora rispetto a non dargli niente.
È coerente con D100: RAG, che porta al massimo 28.000 caratteri di contesto, non si
separa dal controllo.

**Il CAS decide pochi item** (da 35 a 48 per braccio nello strato fully verifiable)
e non riceve verdetto: da 0.526 a 0.725 con il contesto lungo, 0.632 con RAG, 0.771
senza retrieval. **Cosa non dice**: vale per questo generatore, alla sua finestra
di 262.144 token; il giudice non è ancora verificato da una persona (D24); e le
cifre vengono dai checkpoint sul cluster, unite da `scripts/rq4_report.py` in una
corsa con manifest (`results/rq4_report/`, sorgenti a `f958b249`) e stampate in
`docs/tables/rq4_long_context.tex`, che è versionata e da cui il capitolo le
ancorerà con i suoi marcatori.

## D116. RQ5: quando il divario si dice ridotto, scritto prima di vedere i bracci

**Status**: decisa il 2026-09-16 su delega dell'autore, prima che esistano le
corse di Llama e di GPT-5.2, e senza che chi l'ha scritta avesse letto i risultati
delle due corse Nemotron. Quei risultati sono però già letti per RQ4 (l'esito di
D115 riporta il braccio RAG e il controllo), quindi la garanzia vale per ciò che
decide: la cella primaria è un confronto fra Llama e GPT-5.2, che nessuno ha
visto, e Nemotron non vi entra. È il criterio di D100 applicato a RQ5: una regola
scritta dopo i numeri si sceglie guardando i numeri.

**La grandezza.** Per ogni coppia di generatori, commerciale meno open, la
correttezza su una cella (strato, strumento) nelle due condizioni di D111:
`G0` senza retrieval, `G1` con. Il divario si riduce se `D = G0 − G1` è positivo.
La correttezza è quella di RQ3 per il set GAL (D36): l'asserzione finale è vera,
sui soli item decisi, con il numero di decisi accanto e l'astensione riportata a
parte (D2, D3), mai dentro il tasso.

**Una cella primaria, e una sola.** Tre coppie per tre strati per due strumenti
fanno diciotto confronti, e fra diciotto qualcuno supera due errori standard per
caso. La primaria è **CAS, strato pienamente verificabile, Llama-3.3-70B contro
GPT-5.2**: il CAS perché è l'unico strumento indipendente da tutti i generatori
(D111), lo strato perché è quello in cui il CAS certifica, la coppia perché è
quella il cui divario è sostenuto dalla bibliografia (D112). Tutte le altre celle
e coppie si riportano, e nessuna si legge come verdetto.

**Il verdetto, sulla primaria.** Errore standard combinato delle quattro
proporzioni, `sqrt(Σ p(1−p)/n)`, come D100. Ignora che gli item sono gli stessi
nei quattro bracci, e ignorare una correlazione positiva allarga l'errore: il
criterio è prudente in direzione del «non si vede».

* **Prima domanda: c'è un divario da ridurre?** Se `G0` non supera due errori
  standard, il verdetto è **«nessun divario senza gli strati»**, e la
  compensazione non si valuta. È un esito possibile e va detto così, non
  riletto come compensazione riuscita;
* **si riduce** se `D` supera due errori standard combinati;
* **si allarga** se `D` è sotto meno due;
* altrimenti **«nessuna differenza rilevabile»**, che non è «nessuna differenza».

**La copertura accanto al tasso, perché cambia cosa vuol dire.** Se un generatore
formalizza meno, il suo tasso è su un sottoinsieme diverso: si riportano la quota
di item che il CAS decide per braccio e, come seconda lettura della primaria, il
confronto sugli **item decisi in tutti e quattro i bracci**, con il suo `n`; se le
due letture discordano lo si dice. **La copertura per passi non si riporta**, e la
ragione è che non sarebbe confrontabile: il runner scrive `steps_*.csv` e lo
script della condizione con retrieval no, quindi esiste per metà dei bracci.
Corretto il 2026-09-16, guardando cosa scrivono i due percorsi, prima che
esistano le corse.

**La verifica non riceve un verdetto, e la ragione va scritta.** Nella pipeline
fissa il CAS non corregge (D111): che la verifica «compensi» vorrebbe dire che
segnala una quota maggiore degli errori del modello più debole, e contare gli
errori non segnalati richiede una verità di riferimento sui passi, che per questi
bracci non esiste (D24). Si riportano per braccio la quota di passi decisi e la
quota di soluzioni con almeno un passo refutato, senza leggere né l'una né l'altra
come compensazione.

**Il giudice si riporta, e non decide.** Le sue celle hanno il limite di D111: nel
braccio Nemotron valuta il proprio testo, ed è già misurato come indulgente (D92).

**Gli item.** I 312 del set GAL; un item non scorato in un braccio (generazione
fallita o troncata) esce dal suo denominatore ed è contato, e la lettura sugli
item comuni lo toglie da tutti.

**E se i due modelli falliscono a tassi diversi, non si confrontano** (aggiunto il
2026-09-16). Il braccio con retrieval di Llama è tornato con 33 item non scorati
su 312, contro i 10 di Nemotron: un modello che tronca o fallisce più spesso è
scorato su un sottoinsieme diverso, e plausibilmente più facile, quindi il suo
tasso si muove senza che il modello sia migliore. Se dentro una condizione i tassi
di fallimento dei due modelli della coppia primaria differiscono di più di due
errori standard combinati, il verdetto è **NON CONFRONTABILE** e non si dà. È la
stessa guardia di D115 per RQ4. Aggiunta prima che esistessero le corse di
GPT-5.2 e senza aver letto nessuna accuratezza della coppia: quale correzione
sarebbe giusta non è una cosa da decidere da una corsa sola. Se la sonda esclude un generatore e subentra il
successivo (D112), il criterio resta questo con il nome cambiato.

**Enforced in** `scripts/rq5_report.py`, che legge i sei bracci, stampa un solo
verdetto e rifiuta di darlo se i quattro bracci della coppia primaria nominano
commit diversi, e `tests/test_rq5_report.py`, che costruisce i quattro esiti
ammessi dal criterio come dati e verifica che siano quelli stampati.

### Esito (2026-09-27)

Letto con `scripts/rq5_report.py` da `rq2` (`af98f17`), sui sei bracci: Llama a
`280b786`, Nemotron a `f958b24`, GPT-5.2 a `4c94951`. I file in cui i commit dei
quattro bracci della coppia primaria differiscono sono tutti nell'elenco di D126.

**Cella primaria: nessun verdetto, NON CONFRONTABILE.** Senza retrieval i tassi di
fallimento dei due modelli differiscono di 0,058, oltre due errori standard
combinati (0,028): Llama non produce una soluzione scorabile su 19 item su 312,
GPT-5.2 su uno. Con retrieval la proporzione è 33 contro 0. È la guardia aggiunta
il 2026-09-16, prima che GPT-5.2 girasse, e il verdetto non si dà.

Una parte dei fallimenti di Llama è infrastruttura: 8 dei 19, e 16 dei 33, sono
timeout del server che lo ospitava; gli altri, e quello di GPT-5.2, sono soluzioni
oltre il tetto dei 20 passi. Tolti i timeout, con la stessa regola, la guardia
scatta ancora: 0,032 contro 0,022 senza retrieval, 0,054 contro 0,026 con. Il
rifiuto non dipende quindi dall'infrastruttura. Controllo fatto dopo aver letto
i risultati: una descrizione, non un secondo verdetto.

**L'analisi di sensibilità (2026-09-27, dopo i risultati, dichiarata come
tale).** Il rifiuto riguarda una scelta che D116 non ha fatto: come contare un
item senza soluzione. Invece di sceglierla adesso, dopo i numeri, se ne calcolano
i due estremi. Escludere i fallimenti, la lettura di D116, favorisce il modello
che fallisce di più; contarli come risposte sbagliate è il trattamento meno
favorevole. Ogni altro trattamento sta fra i due, quindi una conclusione su cui i
due concordano non dipende dalla scelta. Cella primaria (pienamente verificabile,
GPT-5.2 contro Llama), run `rq5_report-8b57240cc106` a `4713c4b`:

* CAS, fallimenti esclusi: `G0` +0,397, `G1` +0,409, `D` −0,012 ± 0,090;
* CAS, fallimenti come errori: `G0` +0,458, `G1` +0,556, `D` −0,097 ± 0,083;
* giudice, esclusi: `G0` +0,574, `D` −0,091 ± 0,060;
* giudice, come errori: `G0` +0,587, `D` −0,109 ± 0,057.

In tutte e quattro le letture il divario senza retrieval supera di molto due
errori standard, e `D` resta entro due errori standard, semmai dal lato di un
divario più largo. **Il divario c'è, e gli strati non lo riducono**, qualunque
trattamento dei fallimenti e con entrambi gli strumenti. Il verdetto formale resta
rifiutato, e l'analisi si riporta accanto a lui, mai al suo posto: cambiare ora la
regola per ottenere un verdetto sarebbe scegliere il criterio guardando i numeri,
cioè quello che D116 esiste per impedire. Nel report: `sensitivity`,
`SENSITIVITY_READINGS`; tabella `rq5_sensitivity.tex`.

**I numeri della cella, senza verdetto.** CAS, strato pienamente verificabile:
GPT-5.2 0,968 senza retrieval (92 su 95 decisi) e 0,960 con (96 su 100); Llama
0,571 (36 su 63) e 0,551 (38 su 69). `G0` = +0,397, `G1` = +0,409, `D` = −0,012
± 0,090 (commerciale meno open). La copertura del CAS nello strato è 0,47 e 0,49
per GPT-5.2, 0,31 e 0,34 per Llama.

**La seconda lettura**, sugli item che il CAS decide in tutti e quattro i
bracci: 19, di cui 15 nella cella. GPT-5.2 ne risolve 15 su 15 in entrambe le
condizioni, Llama 7 e 9; `D` = +0,133 ± 0,181, **nessuna differenza
rilevabile**. Il report la calcolava sugli item *presenti* in tutti i bracci, che
sono sempre 312 perché anche una generazione fallita è una riga del checkpoint:
ripeteva la prima lettura senza il suo rifiuto. Corretto in `af98f17`
(`decided_everywhere`), prima di scrivere questo esito.

**I numeri di Llama sono bassi, ed è stato controllato che siano suoi.** Quattro
soluzioni che il giudice boccia per Llama e promuove per GPT-5.2, lette a mano:
quattro errori matematici veri (il determinante di una matrice 3×2; un sistema
risolto con valori che non lo soddisfano; il nucleo di A al posto del complemento
ortogonale dell'immagine; un sistema 2×2 «risolubile solo se le equazioni sono
dipendenti»), con i dati del problema trascritti correttamente. Sei refutazioni
del CAS, lette a mano: quattro errori veri, **due artefatti della formalizzazione
che Llama stesso ha scritto** (`|−9| = 9` formalizzato come `−9 = 9`; «possiamo
determinare se il sistema ha soluzione» formalizzato come «il sistema ha
soluzione»). È una minaccia da dichiarare: in ogni braccio il generatore traduce i
propri passi per il CAS (D111), e un modello più debole traduce peggio, quindi la
sua cifra del CAS mescola errori di soluzione ed errori di traduzione. La regola è
la stessa per tutti i bracci; il suo effetto non lo è. Il giudice, indipendente
dalla formalizzazione, vede lo stesso divario, e nel verso opposto a quello che
un giudice indulgente produrrebbe (D92).

## D117. RQ2: il controllo si rifà allo stesso commit, la verifica la esegue il ciclo, e il budget si fissa dalla sonda sul solo costo

**Status**: delegata dall'autore e decisa il 2026-09-16. Chiude le tre voci che
D114 aveva lasciato aperte. Resta da misurare il valore dei due tetti, che la
sonda fissa prima della corsa.

### A. Il controllo è `experiments/rq2_agentic/control.yaml`, corso allo stesso commit del braccio agentico

D114 proponeva di riusare `rq5_nemotron_retrieval`, come D113 ha fatto per RQ4.
**Non si può**, e la ragione non vale per RQ4: quelle corse sono a f958b24, e
costruire il ciclo cambierà il codice che i due bracci di RQ2 condividono ---
`generation/prompted.py` per primo, che dovrà ripartire da un passo dato e
riformalizzarne uno solo. Un controllo misurato prima di quella modifica
differirebbe dal braccio agentico per il codice oltre che per il ciclo, e RQ2
attribuirebbe al ciclo una differenza che è anche di un'altra cosa.

**Rilanciare il file di RQ5 non è la via d'uscita.** Il checkpoint è indicizzato
per hash del config (D113): rilanciarlo riprenderebbe gli item già fatti e
produrrebbe una corsa mescolata fra due commit. Spostare quel checkpoint
romperebbe il report di RQ4, che legge proprio quei file e rifiuta commit
diversi.

**Quindi una copia con un `experiment_id` suo**, `rq2_fixed_pipeline_control`:
hash diverso, checkpoint diverso, nessuna interferenza con RQ4 o RQ5. È
`nemotron_retrieval.yaml` riga per riga salvo identità e `research_question`, e
`tests/test_rq2_arms.py` lo tiene così --- altrimenti una modifica al file di RQ5
sposterebbe generatore, prompt o giudice di uno solo dei due. **Costo: una corsa
in più.** D113 evitava le copie perché due file sono due allineamenti a mano; qui
l'allineamento lo fa un test, e ciò che si compra è il commit condiviso.

### B. La verifica la esegue il ciclo a ogni passata, non l'agente

**Superato per un terzo braccio da D120** (2026-09-18): questo punto vale per il
braccio `config.yaml`, che resta com'era; RQ2 aggiunge un braccio in cui la
verifica la sceglie l'agente, e i due si confrontano.

Il capitolo 1 dice che l'agente decide "which tools to invoke, and whether to
iterate validation". **Lo fa per il retrieval e non per la verifica**, per due
ragioni.

- **Il confronto resta su una variabile sola.** Il controllo verifica ogni passo
  di ogni soluzione. Se qui verificare fosse facoltativo, i due bracci
  differirebbero per due cose --- se si verifica e se si rigenera --- e nessuna
  differenza sarebbe attribuibile al ciclo.
- **Quella libertà si eserciterebbe dove costa di più.** Un modello salta un
  controllo dove è sicuro di sé, che è lo stato in cui confabula (§2.3 della
  rassegna: il collasso dimensionale).

È una **deviazione dichiarata** dal capitolo 1, in tabella nel capitolo 4: la
regola di rigenerazione di D114 è un parametro della configurazione, riportato
con i risultati, e non un giudizio che il modello prende una volta per item e che
nessuno registra.

### C. Il budget: la regola ora, i due valori dalla sonda

- **`max_regenerations` e il tetto sulle chiamate di retrieval per passata si
  fissano prima della corsa scorata**, sulla sonda da pochi item (non
  riportabile), **guardando solo il costo**: tempo per item, e se le traiettorie
  si fermano da sole prima del tetto. **Mai la correttezza**, che sarebbe tarare
  la configurazione sul materiale su cui poi si misura. Il valore e la sua
  evidenza entrano qui, come fece D34 per i tre budget del verificatore.
- **Una corsa a un tetto contiene le corse a ogni tetto più basso.** Si
  restituisce l'ultimo tentativo (D114) e lo stop è determinato dalla
  traiettoria, quindi l'esito a tetto *c* è il tentativo di indice
  min(*c*, ultimo) della stessa traiettoria: la curva correttezza-costo esce da
  una sola passata sul set invece che da una corsa per tetto. Due cose la rendono
  leggibile, ed entrambe sono requisiti sul runner:
  - **ogni tentativo** è registrato con soluzione, esiti del verificatore,
    copertura, latenza e token;
  - **il giudice vede ogni tentativo**, non solo l'ultimo. Una curva letta col
    solo CAS sarebbe letta col segnale stesso del ciclo (D114). Il costo del
    giudice si riporta a parte: è costo di misura, non latenza del sistema.
- **`max_calls_total` non è un tetto indipendente**: lo determinano i due sopra.
- **Ogni item registra perché il ciclo si è fermato** --- `nothing_triggers`,
  `cap_reached`, `generation_error` --- così un tetto che morde si vede invece di
  leggersi come una soluzione accettata.

**I due valori, fissati il 2026-09-18: `max_regenerations: 3` e
`{search_corpus: 3}`.** Vengono dalle sonde rifatte dopo D122 (job 564898 e
564899, commit 583b91d, dieci item per braccio, tetti di prova 3 e 3), lette sul
solo costo: il report in modalità sonda non stampa nessuna correttezza (D121),
quindi l'accuratezza non ha potuto partecipare alla scelta nemmeno per essere
vista.

*Perché 3 rigenerazioni.* Nel braccio che verifica ogni passo, cinque item su
otto valutati si fermano da soli entro il terzo tentativo; i tre che arrivano al
tetto sono traiettorie **bloccate**, che riscrivono sempre lo stesso passo
(dal 15, dal 12, dal 12) con la refutazione che resta. Un tetto più alto
comprerebbe a quelle altre passate uguali, a 6--10 s l'una, senza farle fermare;
nel braccio dove sceglie l'agente nessun item arriva al tetto. Il costo dice di
fermarsi a 3, e la curva per tetto (sopra) rende comunque leggibili i tetti più
bassi.

*Perché 3 ricerche per passata.* Il tetto morde in 2 passate su 23, e soprattutto
il contesto è già pieno dopo la prima ricerca: ~27.000 caratteri ammessi sui
28.000 del tetto, con 215 chunk scartati perché non ci stavano. Una ricerca in
più costa token e aggiunge quasi nulla di testo ammesso.

*Costo per item, misurato.* Mediana di 39 s di generazione per item nel braccio
che verifica tutto e 21 s in quello dove sceglie l'agente; con giudice e
punteggio, il job ha registrato 115 s per item. Su 312 item il braccio più caro
supera le 7 ore di un job, quindi ogni braccio agentico ha bisogno di un secondo
job che riprende dal checkpoint (D64).

**Enforced in** `experiments/rq2_agentic/control.yaml`,
`experiments/rq2_agentic/config.yaml` (`extras.agent_loop`),
`docs/chapters/04_design.tex` (la sezione sull'orchestrazione agentica e la
tabella delle deviazioni), `scripts/rq1_downstream.py` (`refuse_config`, che
rifiuta un config con `agent_loop` e accetta il controllo) e
`tests/test_rq2_arms.py`.

## D118. RQ2: come si costruisce il ciclo --- un involucro attorno al generatore, il retrieval come azione JSON e non come tool call nativa, e ogni passata un tentativo

**Status**: delegata dall'autore e decisa il 2026-09-17. D114 e D117 dicono
*che cosa* fa il ciclo; questa dice *come è fatto*. Nulla è ancora costruito.

**Lo schema è verifier-gated con retry**, e un pezzo di ReAct limitato al
retrieval: il modello genera, il CAS verifica ogni passo, un errore riparabile
rimanda indietro, e prima di ogni passata il modello può decidere di cercare nel
libro. Non è *reflexive*: nessuna autocritica del modello entra nel ciclo, perché
RQ3 esiste proprio per il caso in cui un giudizio di un modello chiama sano un
passo che il CAS refuta, e un modello che critica se stesso è quel giudizio senza
nemmeno l'indipendenza del giudice.

### 1. Il retrieval è un'azione JSON, non una tool call nativa

**Il fatto che decide**: `chat_completions` oggi **non serializza i tool**. Il
parametro `tools` viene solo controllato, il payload non lo porta, e una risposta
con `tool_calls` al posto del testo viene rifiutata come forma non gestita. Le
tool call native non sono quindi "da attivare": sono da scrivere, sul filo e nel
parsing.

**E scriverle sposterebbe RQ5.** Sul server vLLM una tool call nativa passa per un
parser scelto per famiglia di modello (`--tool-call-parser`), diverso per Nemotron
e per Llama, mentre GPT-5.2 usa il formato del fornitore. Tre generatori, tre
parser: RQ5, che confronta i modelli *ad architettura fissa*, confronterebbe anche
i parser, e un parser che fallisce produce una risposta vuota o un'azione persa
senza errore.

**Quindi un protocollo JSON**, nello stesso `json_mode` che tutto il generatore
usa già. Prima di ogni passata il modello riceve il problema, la descrizione dello
strumento e, dalla seconda passata, la diagnosi; risponde con
`{"action": "search", "query": "..."}` oppure `{"action": "solve"}`. Il ciclo
esegue la ricerca con `ToolRegistry.dispatch`, quindi budget e traccia sono quelli
che esistono già, e restituisce il risultato nel turno successivo. Una risposta
malformata vale `solve`, ed è **contata**, mai ritentata in silenzio. Il prompt è
nuovo e versionato come gli altri, con la sua sonda prima della run. **Il
retrieval resta sotto il controllo dell'agente**: cambia il formato con cui il
modello lo chiede, non chi decide.

### 2. Il testo recuperato ha lo stesso tetto del controllo, sul totale della passata

28.000 caratteri **per passata, sommando tutte le ricerche**, non per chiamata.
Con un tetto per chiamata l'agente potrebbe ricevere due o tre volte il testo del
controllo, e il volume è la variabile che separa il braccio long-context di RQ4
da RAG, risultato meno corretto (D115). Con lo stesso tetto l'agente sceglie *che cosa* entra nel contesto,
non *quanto*: una differenza fra i bracci non si può spiegare con il volume. Il
contesto arriva a phase A nella stessa cornice del controllo
(`RetrievingSolutionGenerator._context`, "MATERIALE DI RIFERIMENTO"), così il
modo in cui il testo è presentato non varia fra i due.

### 3. Il ciclo è un involucro attorno al generatore, e `PromptedSolutionGenerator.solve` non cambia

Lo stesso schema del braccio a posizione fissa, che avvolge il generatore invece
di estenderlo. Il blocco `agent` del config resta `prompted` e identico al
controllo (`tests/test_rq2_arms.py`); il ciclo legge le sue regole da
`extras.agent_loop` e implementa `SolutionGenerator`, quindi l'harness lo tratta
come qualsiasi generatore.

Al generatore si **aggiungono** due capacità, senza toccare il percorso che usa il
controllo:

- **riscrivere da un passo**: riceve i passi prima di quello refutato come testo
  fissato e la diagnosi, e scrive il resto. I passi fissati tengono i loro claim e
  i loro verdetti: non si riformalizza ciò che non è cambiato;
- **riformalizzare un passo**: la sola phase B su quel passo, con il messaggio di
  sintassi del CAS.

Ognuna con il suo prompt versionato. Il prompt v17 di phase B non cambia, e il test
sul suo sha256 resta com'è.

### 4. Che cosa fa una passata, esattamente

Le regole di D114 lasciavano aperti quattro dettagli, e ognuno cambia una cifra.

- **Da quale passo si rigenera**: dal **primo** refutato. Tutto ciò che segue
  dipende da lui, quindi correggerne uno più avanti lascerebbe l'errore a monte.
- **Refutazioni e astensioni riparabili nella stessa passata**: si riformalizzano
  prima i passi riparabili *che stanno prima* del primo refutato (il loro testo
  resta), poi si rigenera da quel passo. Senza refutazioni, si riformalizzano
  tutti i riparabili.
- **Quante volte si riformalizza un passo**: **una**. Se la seconda scrittura non
  si legge ancora, il modello non sa scrivere quella sintassi, e riprovare
  consumerebbe il budget su un difetto di scrittura invece che su un errore.
- **Che cos'è un tentativo**: **una passata**, che produca il testo nuovo o solo
  claim nuovi. È l'unità che `max_regenerations` conta e su cui si tronca la curva
  di D117.

### 5. Il punteggio di ogni tentativo usa i verdetti su cui il ciclo ha deciso

Ogni passata registra un tentativo: la soluzione, i verdetti del CAS, le ricerche
con la loro traccia, la copertura, latenza e token, e sull'ultimo il motivo dello
stop. Il CAS **non si riesegue** per il punteggio: il ciclo ha deciso su quei
verdetti, e la cifra riportata deve descrivere gli stessi. Riseguirlo sarebbe
quasi sempre identico, ma il tempo limite di 10 secondi è una misura di orologio,
e un claim al limite potrebbe cambiare esito fra le due letture.

Per questo la parte di `_evaluate_item` che costruisce righe e record da una
soluzione già verificata si **estrae** in una funzione a sé, che il runner di RQ2
chiama su ogni tentativo e `_evaluate_item` continua a chiamare dopo la verifica.
È un refactor senza effetto sulle uscite di RQ3, e i test esistenti lo tengono. Il
giudice invece gira su **ogni** tentativo (D117).

### 6. La sonda e la run sono lo stesso script, e solo la sonda accetta tetti da riga di comando

`scripts/rq2_agentic.py`, sullo schema di `scripts/rq1_downstream.py`: indice
dalla stessa cella, checkpoint per item con il nome che porta l'hash del config e
i tetti. In modalità sonda i tetti arrivano da flag, `--limit` è obbligatorio, e
l'uscita dichiara di non essere riportabile. In modalità run i flag sono
rifiutati e i tetti si leggono solo dal config, che li rifiuta finché valgono
`TODO_AFTER_PROBE`.

### Che cosa questa scelta toglie dalla lista di ciò che manca

**Nessun flag di tool calling su vLLM**: con il protocollo JSON il server non deve
riconoscere nessuna tool call, e gli sbatch esistenti servono il modello così come
sono.

### Ordine di costruzione, ognuno col suo commit e i suoi test

1. estrarre la funzione di punteggio da `_evaluate_item`, con le uscite di RQ3
   invariate;
2. le due capacità nuove del generatore e i loro prompt, con `solve` invariato;
3. il ciclo: politica, diagnosi, tentativi, ricerca a tetto totale. I test della
   politica usano un generatore e un verificatore finti e controllano anche la
   proprietà di troncamento: il ciclo a tetto *c* restituisce il tentativo
   min(*c*, ultimo) del ciclo a tetto più alto;
4. il runner, lo sbatch, e la sonda.

**Enforced in** `experiments/rq2_agentic/config.yaml` (`extras.agent_loop`) e
`tests/test_rq2_arms.py` (`TestTheLoopRulesAreDeclared`).

## D119. RQ2: sei scelte fatte costruendo il ciclo, ciascuna perché l'alternativa avrebbe mosso una cifra

**Status**: decise costruendo, il 2026-09-18, sul branch `rq2`. D118 diceva come
è fatto il ciclo; queste sono le decisioni che la costruzione ha reso necessarie e
che D118 non fissava. Nessuna cambia una regola di D114 o di D117.

**1. Il contesto si riporta da una passata all'altra, sotto lo stesso tetto.** Una
riscrittura parte dagli estratti che le passate precedenti avevano ammesso; le
ricerche nuove aggiungono finché la somma resta entro i 28.000 caratteri del
controllo. Senza riporto una riscrittura in cui il modello non cerca di nuovo
partirebbe senza libro, cioè il ciclo toglierebbe materiale proprio mentre ripara.
Con un tetto per passata che si azzera, il modello potrebbe accumulare più testo
del controllo nel corso della traiettoria. Così la fase A **non vede mai più testo
del controllo**, e l'agente non perde ciò che aveva trovato.

**2. Un estratto già nel contesto non si conta due volte.** Due ricerche che
restituiscono lo stesso passaggio lo ammettono una volta sola, e il duplicato si
registra. Altrimenti lo stesso testo consumerebbe il tetto due volte e
comparirebbe due volte nel prompt.

**3. Il modello vede gli estratti che ogni ricerca ha aggiunto, prima di scegliere
di nuovo.** È l'osservazione che fa del turno di ricerca un ciclo e non una query
sola: senza, il modello deciderebbe se cercare ancora senza sapere che cosa ha già.

**4. `k` è fisso a 20, quello della cella D100.** Il modello sceglie la query, non
quanti passaggi chiedere. Lasciargli `k` aggiungerebbe una seconda leva sul volume
proprio dove il tetto la toglie.

**5. Una passata che riformalizza soltanto non ha turno di ricerca.** La fase B
non vede contesto, né qui né nel controllo, quindi cercare lì spenderebbe chiamate
per un testo che nessuno legge.

**6. La correttezza si riporta per ogni tetto, da una sola run.**
`correctness_by_cap.json` contiene, per ogni tetto *c* da 0 al massimo, la
tabella per strato e per strumento costruita sul tentativo `min(c, ultimo)` di
ogni item. È la curva di D117, e la calcola una funzione pura
(`records_at_cap`) che ha il suo test.

**Due cose sulla sonda, dette qui perché si decidono al lancio.**
- Il runner rifiuta tutto ciò che non può partire **prima** di caricare il
  modello: lo sbatch chiama `--check` prima di avviare vLLM.
- Il clone sul cluster è fermo al commit delle run di RQ5 finché quelle di GPT-5.2
  non sono partite. La sonda di RQ2 va quindi lanciata da un clone diverso, e il
  suo manifest nomina il commit di `rq2`.

**Enforced in** `src/linalg_rag/agent/search.py`, `src/linalg_rag/agent/loop.py`
(`LoopRules`, che rifiuta un config con regole diverse da quelle che il codice
esegue), `scripts/rq2_agentic.py`, `hpc/rq2_agentic.sbatch`,
`tests/test_agent_search.py`, `tests/test_agent_loop.py` e
`tests/test_rq2_runner.py`.

## D120. RQ2 ha tre bracci: al controllo e al ciclo con verifica obbligatoria si aggiunge un ciclo in cui la verifica la sceglie l'agente

**Status**: decisa dall'autore il 2026-09-18, dopo averne discusso i tre esiti
possibili. **Supera il punto B di D117** per un braccio nuovo, senza toglierlo al
braccio che già lo seguiva.

**Perché si riapre D117.** D117 aveva stabilito che la verifica la esegue il
ciclo su ogni passo, e che l'agente controlla solo la ricerca. Quella scelta era
stata delegata e non discussa, e il suo costo era stato messo in secondo piano:
- **dimezza l'affermazione architetturale della tesi**, che vuole retrieval *e
  verifica* come strumenti sotto il controllo dell'agente e non come posizioni
  fisse in una pipeline;
- **era più stretta di RQ2**, che nel capitolo 1 confronta "una configurazione
  agentica con validazione iterativa" con "una pipeline fissa a passata
  singola": due configurazioni intere, non "il ciclo e nient'altro";
- **toglieva una parte del costo da misurare**: verificare un passo costa una
  chiamata al modello (la fase B) più il CAS, e un agente che verifica solo
  dove serve può risparmiarle.

**Le tre strade discusse.**
- **A**: due bracci, controllo e ciclo con verifica obbligatoria (lo stato di D117).
- **B**: due bracci, controllo e ciclo con verifica scelta dall'agente.
- **C**: tre bracci, cioè i due di A più quello di B.

**Scelta: C, la più completa.** Ogni confronto isola una cosa:

| confronto | che cosa misura |
|---|---|
| controllo contro verifica obbligatoria | l'effetto del ciclo |
| verifica obbligatoria contro verifica scelta | l'effetto di lasciar decidere l'agente |
| controllo contro verifica scelta | la configurazione agentica intera, come la formula RQ2 |

**Costo.** Una run in più sul set GAL, con la sua sonda, perché il turno di
verifica è uno strumento nuovo. Il codice del braccio con verifica obbligatoria
era già costruito, quindi il costo è quello di B più una run.

**Come è fatto il terzo braccio.**
- **Il config** è `experiments/rq2_agentic/agent_verifies.yaml`: `config.yaml`
  con un solo valore cambiato, `agent_loop.verification: agent_chosen`.
  `tests/test_rq2_arms.py` tiene i due file uguali per tutto il resto.
- **La fase A scrive i passi senza claim** (`write_steps`). Poi il **turno di
  verifica** (`agent/verify_turn.py`, `prompts/agent/verify_turn.yaml`) mostra
  al modello la soluzione numerata, e il modello risponde
  `{"action": "verify", "steps": [...]}` oppure `{"action": "done"}`, con lo
  stesso protocollo JSON del turno di ricerca (D118 §1). Solo i passi scelti
  passano dalla fase B (`formalise_steps`) e dal CAS.
- **Una risposta che non è un'azione vale "nessuna verifica"**, e si conta. Anche
  i numeri che non indicano un passo offerto si scartano e si contano: una scelta
  riparata sarebbe una scelta fatta dal ciclo al posto del modello.
- **Un passo già controllato non si offre di nuovo.** Il suo verdetto è noto, e
  una seconda lettura potrebbe differire solo per il limite di tempo del CAS.
- **La regola di riparazione è quella di D114**, applicata ai passi verificati:
  si riscrive dal primo refutato, si riformalizza un claim illeggibile. Una
  riscrittura lascia i passi nuovi senza claim, e l'agente sceglie di nuovo.
- **Il "ho finito" del modello qui conta**, a differenza di D114, perché è
  proprio la scelta che si misura: se non sceglie niente, niente viene
  verificato, niente fa scattare una riparazione, e il ciclo si ferma.

**La misura resta completa, ed è il punto che non si può cedere.** Un passo che
l'agente non sceglie non passa dal CAS dentro il ciclo, e il modello non ne sa
nulla. Se il punteggio venisse solo dai verdetti del ciclo, le cifre del CAS
descriverebbero i passi che l'agente ha voluto farsi controllare, e i due bracci
agentici sarebbero misurati su insiemi di passi diversi. Quindi il runner
(`Measurer` in `scripts/rq2_agentic.py`) formalizza e verifica **dopo** il ciclo
ogni passo non scelto, con la stessa fase B e lo stesso CAS, solo per il
punteggio:
- ogni riga dice quali passi ha misurato così (colonna `measured`);
- conta quanti di quelli il CAS ha refutato (`measured_refuted`): **gli errori
  che l'agente non ha guardato**, uno dei risultati di questo braccio;
- tiene il costo della misura in colonne sue, **fuori** dal costo del sistema;
- un passo invariato fra due tentativi si misura una volta sola, così due
  tentativi non possono dargli verdetti diversi per una seconda lettura.

**Che cosa questo braccio permette di dire, oltre alla correttezza:** quante
volte l'agente sceglie di verificare, quanti passi sceglie, quante volte non ne
sceglie nessuno, e quanti dei passi che ha lasciato fuori erano sbagliati. Una
ragione per cui D117 vietava questa scelta, cioè che un modello salta la verifica
proprio dove è sicuro di sé, ed è lì che confabula, diventa così una misura
invece che un divieto.

**Che cosa resta di D117.** Il braccio `config.yaml` resta com'era, con la
verifica su ogni passo: è uno dei tre. Anche i punti A (il controllo si rifà
allo stesso commit) e C (i tetti dalla sonda sul solo costo) valgono per tutti e
tre i bracci. Il terzo braccio ha la sua sonda, e i suoi tetti si fissano con la
stessa regola.

**Enforced in** `experiments/rq2_agentic/agent_verifies.yaml`,
`src/linalg_rag/agent/verify_turn.py`, `src/linalg_rag/agent/loop.py`
(`VerifyRegenerateLoop`, `ChoosingGenerator`, `VERIFICATION_MODES`),
`src/linalg_rag/generation/prompted.py` (`write_steps`, `formalise_steps`),
`scripts/rq2_agentic.py` (`Measurer`), `tests/test_agent_verify_turn.py`,
`tests/test_agent_loop.py` (`TestTheAgentChooses`), `tests/test_rq2_runner.py`
(`TestTheMeasurer`) e `tests/test_rq2_arms.py`
(`TestTheThirdArmDiffersInWhoChoosesAlone`).

## D121. RQ2: il verdetto si legge dal giudice sullo strato pienamente verificabile, e la sonda non mostra la correttezza

**Data**: 2026-09-18, prima che qualunque braccio di RQ2 abbia girato. La cella è
la scelta dell'autore fra tre proposte; il resto segue le regole di D115.

**Il problema.** Il CAS è insieme il segnale del ciclo e uno strumento di misura
(D114). Un ciclo che rigenera finché nulla è refutato abbassa le refutazioni per
costruzione, anche solo formalizzando meno. Un verdetto letto dal CAS
misurerebbe in parte il ciclo con il suo stesso segnale.

**Le tre proposte.**
- **il giudice sullo strato pienamente verificabile**: indipendente dal segnale
  del ciclo;
- **il CAS con un cancello sulla copertura**: più sensibile agli errori, ma
  misura con il segnale del ciclo, e il cancello ne ripara solo una parte;
- **tutti e due d'accordo**: il più prudente, ma nasconde un effetto che un solo
  strumento vede.

**Scelta: il giudice, pienamente verificabile**, la stessa cella di D100 e D115.
Il giudice vede male gli errori (in RQ3 ne ha dichiarate corrette 31 su 37 fra le
soluzioni refutate dal CAS), quindi tende verso "nessuna differenza": è la
direzione che un'affermazione "il ciclo aiuta" deve superare, non quella che la
favorisce.

**Che cosa il giudice dice corretto.** La solidità dell'intera soluzione, non la
sola risposta finale (D21): una soluzione con la risposta giusta e un passo
sbagliato conta come sbagliata. È più severo della domanda come la pone il
capitolo 1, che parla di risposte finali; la risposta finale è ciò che valuta il
CAS, che qui è il segnale del ciclo. Lo scarto è dichiarato nella tabella del
§4.8 e nel capitolo 8. **Confermato dall'autore lo stesso giorno**, sapendo lo
scarto: il giudice deve guardare ogni passo.

**Le regole, da D115.**
- **Tre verdetti**, uno per ciascun confronto di D120: ciclo contro controllo,
  verifica scelta contro verifica obbligatoria, verifica scelta contro controllo.
- **Una differenza conta oltre due errori standard binomiali combinati**, e si
  dice MIGLIORA o PEGGIORA; altrimenti NESSUNA DIFFERENZA RILEVABILE, che non è
  "nessuna differenza".
- **Si legge l'ultimo tentativo di ogni item**, cioè ciò che il sistema
  restituisce, sugli item che tutti e tre i bracci hanno valutato.
- **Nessun verdetto** se manca un braccio, se i tre nominano più di un commit
  (D117, punto A), o se i tassi di fallimento di due bracci differiscono oltre
  due errori standard (NON CONFRONTABILE, come in D115).
- **Senza verdetto**: il CAS, stampato accanto con la sua copertura; la curva per
  tetto (D117), perché fra N+1 tetti uno supera due errori standard per caso; i
  costi, come rapporti delle mediane senza soglia.

**La sonda non mostra la correttezza.** D117 fissa i tetti dalla sonda sul solo
costo. Un report che mettesse l'accuratezza accanto al costo mentre si scelgono
i tetti lascerebbe scegliere all'accuratezza. Quindi `--probes` stampa solo
costi, motivi dello stop e diagnostica dei due turni, e un test lo tiene.

**Una correzione al runner, trovata scrivendo il report.** `rq2_agentic.py`
accettava `--limit` senza `--probe` e non lo scriveva nel manifest, mentre
`rq1_downstream.py` scrive `LIMITED RUN` e i report scartano quei manifest. Un
run parziale avrebbe potuto nominare il commit di un braccio. Ora lo scrive
anche lui.

**Le tabelle del capitolo** escono da una run del report e non dal terminale:
`make_tables.py --rq2-report-root` ne legge una sola, e rifiuta una run il cui
report ha rifiutato i verdetti, perché tabella e verdetto descrivono lo stesso
confronto o nessuno dei due. Sono tre: i bracci sugli item comuni (la colonna del
giudice è quella del verdetto), la curva per tetto, e l'uso degli strumenti
dell'agente con gli errori che ha lasciato fuori.

**Enforced in** `scripts/rq2_report.py` (`verdict`, `refuse_verdicts`,
`PRIMARY`), `scripts/make_tables.py` (`read_rq2`, `rq2_arms_table`),
`scripts/rq2_agentic.py` (le note del manifest),
`tests/test_rq2_report.py`, `docs/chapters/04_design.tex` (il paragrafo sulla
misura del ciclo e la riga della tabella degli scarti) e
`docs/chapters/08_agentic.tex` (§8.1 e §8.2).

### Esito, 2026-09-19: nessuna differenza rilevabile in nessuno dei tre confronti, e il ciclo muove il suo segnale e non il giudice

Letto con `scripts/rq2_report.py` (run `rq2_report-4bd25dd7d35e`) sulle tre run al
commit `d55f5a8`, sui 312 item che tutti e tre i bracci hanno valutato; le tabelle
sono `docs/tables/rq2_arms.tex`, `rq2_curve.tex` e `rq2_behaviour.tex`, e il
capitolo 8 ne ancora le cifre. Giudice, strato pienamente verificabile:

| braccio | giudice | decisi | CAS | non valutati | token di prompt, mediana | secondi |
|---|---|---|---|---|---|---|
| controllo | 0.806 | 160 | 0.674 | 10 | 43.245 | 14 |
| ciclo, verifica ogni passo | 0.809 | 152 | 0.727 | 13 | 69.822 | 21 |
| ciclo, sceglie l'agente | 0.827 | 162 | 0.745 | 10 | 52.928 | 17 |

1. **Ciclo contro controllo: NESSUNA DIFFERENZA RILEVABILE**, +0.003 contro una
   soglia di ±0.089. Costa circa 1,6 volte i token e 1,5 volte il tempo.
2. **Scelta dell'agente contro ciclo: NESSUNA DIFFERENZA RILEVABILE**, +0.018 contro
   ±0.087, a circa tre quarti del costo del ciclo.
3. **Configurazione agentica intera contro controllo: NESSUNA DIFFERENZA
   RILEVABILE**, +0.021 contro ±0.086, a circa 1,2 volte i token e 1,3 il tempo.
   È la risposta a RQ2 come la pone il capitolo 1.

**La curva, senza verdetto**, dice la cosa più istruttiva: mentre il ciclo rigenera,
il CAS certifica di più (da 0.619 al primo tentativo a 0.816 dopo una
rigenerazione) e il giudice di meno (da 0.863 a 0.809 al tetto). Il ciclo migliora
la lettura del suo stesso segnale e non quella indipendente, che è la forma che
D114 temeva quando ha tolto il verdetto al CAS. Perché il giudice scenda sulle
soluzioni riparate non è diagnosticato.

**Il terzo braccio**: 2.028 passi scelti per la verifica, 62 passate in cui l'agente
non ne ha scelto nessuno, e nelle soluzioni restituite 948 passi mai scelti, di cui
84 refutati quando sono stati misurati dopo, in 63 item: gli errori che l'agente ha
scelto di non guardare.

**Cosa ne segue per il prodotto** (capitolo 8): il verificatore serve a mostrare
allo studente, passo per passo, che cosa è certificato, refutato o non controllato,
non a rigenerare finché non è soddisfatto.

## D122. RQ2: i turni di ricerca e di verifica hanno un tetto di uscita loro, 512 token, e le sonde si rifanno

**Data**: 2026-09-18, dopo le prime due sonde (job 564794 e 564822, commit
7c007f9, dieci item ciascuna, non riportabili). Delegata dall'autore ("fai come
ritieni meglio e annotalo").

**Che cosa è successo.** I due turni rispondono con un'azione JSON di poche
decine di token, ma ereditavano i parametri del generatore: temperatura 0,
modalità JSON e `max_output_tokens: 16384`. Nelle due sonde i turni di ricerca
delle riscritture sono stati 6, e in 2 --- entrambi nella sonda del ciclo con
verifica obbligatoria --- il modello ha scritto senza fermarsi. Il log di vLLM
lo mostra senza ambiguità: per ciascuna delle due, tre tratti di circa 120 s con
zero token di prompt e circa 110 token/s generati, cioè una sola risposta lunga,
ripetuta identica a ogni ritentativo perché a temperatura 0 il ritentativo
riproduce la stessa fuga. A
~110 token/s, 16.384 token sono circa 150 s, oltre il timeout di 120 s. Ogni
fuga è costata circa 6 minuti, contro una mediana di circa 22 s di generazione
per item, e ha chiuso il ciclo dell'item come `generation_error`. Il turno di
verifica, dieci volte nel terzo braccio, non è mai scappato; il primo turno di
ricerca di ogni item nemmeno. La fuga compare solo quando il turno riceve la nota
e il contesto riportato.

**Scelta: un tetto di uscita dichiarato per i due turni, 512 token.**
- **Perché un tetto e non un timeout più lungo:** il timeout più lungo
  lascerebbe la fuga intera, solo più cara. Col tetto la risposta si ferma in
  pochi secondi con `finish_reason: length`, e i turni già la trattano come
  un'azione non valida, contata: `solve` per la ricerca, `done` per la verifica
  (D118 §1, D120). Il ciclo dell'item continua invece di chiudersi con un errore,
  e la fuga resta visibile nelle colonne delle azioni malformate.
- **Perché 512:** circa dieci volte l'azione più lunga plausibile (una query di
  qualche decina di parole). Limita il costo e non tocca nulla di ciò che
  un'azione valida può dire; non è scelto guardando la correttezza.
- **Dichiarato, non ereditato:** `agent_loop.turn_max_output_tokens` nei due
  config agentici, e `LoopRules` rifiuta un config che non lo dichiara, perché
  il silenzio riporterebbe i turni al tetto del generatore, che è il difetto.
- **Il generatore non cambia**: la fase A e la fase B tengono i 16.384 del
  controllo, e il controllo resta identico ai bracci agentici fuori dal ciclo.

**Le sonde si rifanno** sul codice corretto, entrambe, con gli stessi dieci item
e gli stessi tetti di prova (3 rigenerazioni, 3 ricerche). I tetti di D117 si
scelgono da quelle: sceglierli da una sonda deformata dalle fughe vorrebbe dire
sceglierli per un sistema che non girerà. Il config cambia, quindi cambia
l'hash e cambia il checkpoint: le sonde nuove non riprendono le vecchie.

**Che cosa le prime sonde dicono comunque, sul solo costo.** Nessun item è
arrivato al tetto di 3 rigenerazioni (al massimo 2); il modello ha fatto sempre
una sola ricerca per passata, mai due; due item su dieci superano il tetto di 20
passi del generatore, che vale identico nel controllo. Sono indicazioni per la
scelta dei tetti, da confermare sulle sonde nuove, non cifre.

**Una correzione nel report, trovata leggendo le sonde.** Il costo della misura
del terzo braccio usciva `None` perché i due item non valutati non ne hanno uno,
e un solo valore mancante nascondeva la somma degli altri. Ora si sommano i
valori noti e si contano a parte i mancanti (D7).

**Enforced in** `experiments/rq2_agentic/config.yaml` e `agent_verifies.yaml`
(`turn_max_output_tokens`), `src/linalg_rag/agent/loop.py` (`LoopRules`,
`_turn_cap`), `scripts/rq2_agentic.py` (`turn_params`), `scripts/rq2_report.py`
(`diagnostics`), `tests/test_agent_loop.py`
(`test_the_turns_cap_is_required_not_inherited`), `tests/test_rq2_runner.py`
(`TestTheTurnsHaveTheirOwnCap`) e `tests/test_rq2_report.py`.

## D123. La qualità didattica si misura con la griglia del capitolo 2, e cinque dei suoi undici indicatori si codificano PER PASSO

**Data**: 2026-09-19, su richiesta dell'autore: misurare anche ciò che hanno
misurato le due tesi vicine (Moraru, Casella), con la differenza che qui si
valutano **anche i passi**, non solo il risultato finale.

**Lo strumento non si sceglie qui.** Il capitolo 2 è consegnato e congelato, e
nomina già la griglia: undici indicatori codificati da esseri umani in modo
dicotomico (1 presente, 0 assente), in tre famiglie --- *content* (specificity,
clarity, correctness), *process* (strategy, representation, reflection),
*pedagogical* (call for action, situation, common mistakes, alternate
approaches, citation) --- dallo studio `schorcht2026onesize`. Quello che si
decide qui è **come si applica** a un sistema che scrive soluzioni fatte di
passi.

**L'estensione, ed è la parte originale.** Cinque indicatori si codificano
**per passo** --- specificity, clarity, strategy, representation, citation ---
perché sono proprietà che un passo può portare o non portare, e perché
l'architettura di questa tesi verifica un passo e rigenera da un passo: uno
strumento che vedesse solo la soluzione intera sarebbe cieco proprio dove il
ciclo agisce. Gli altri sei restano proprietà dell'intera spiegazione:
codificare «approcci alternativi» su una riga chiederebbe a un passo ciò a cui
solo una soluzione risponde.

**Come un indicatore per passo torna al numero del baseline**: la **maggioranza
dei passi**, non «almeno un passo». Con «almeno uno», una soluzione di dodici
passi con un solo passo giustificato varrebbe quanto una giustificata tutta, e
l'indicatore smetterebbe di separare qualcosa. La quota per passo si riporta
accanto, ed è la misura più fine; lo 0/1 esiste per la confrontabilità.

**La correttezza matematica NON si codifica qui.** La decide il CAS dove arriva
e il giudice dove il CAS non arriva, per strato e mai fusa (D1, D3).
L'indicatore `correctness` tiene il significato del baseline --- la soluzione si
presenta come completa e non si contraddice --- e chi codifica non rigiudica la
matematica. Una soluzione che si legge come completa ed è refutata è **un
risultato**, non un errore di codifica: è il profilo di guasto che il capitolo 2
chiama il più pericoloso per chi impara.

**Che cosa hanno misurato le due tesi vicine, e dove finisce qui.**

| Loro | Qui |
|---|---|
| Moraru: accuratezza della risposta finale, su GAL a tre livelli (esatta / parzialmente corretta / sbagliata), assegnati a mano | Misurati e non stimati: `answer_outcome` (la risposta finale) e `derivation_outcome` (ogni passo) sono due colonne distinte dal CAS (D21). «Parzialmente corretta» qui è una coppia di verdetti, non un giudizio |
| Moraru: numero di iterazioni di correzione per problema | `attempts_per_item` e i motivi dello stop, per ogni item, più la curva correttezza-costo per tetto (D117) |
| Moraru: tasso di localizzazione dell'errore (quale passo contiene il primo errore) | Il ciclo lo produce di mestiere: il primo passo refutato è dove riscrive. Si riporta come **accordo fra il primo passo refutato dal CAS e il primo errore segnato dalla persona** nell'audit (D24); senza l'audit è una misura dello strumento su se stesso |
| Casella: RAGAS *faithfulness* | `groundedness` (D25): stessa domanda, unità più fine (il claim) e codifica umana invece che un giudice LLM |
| Casella: RAGAS *answer correctness* e *answer similarity* | Non adottate come misure di affidabilità: sono somiglianza semantica a una soluzione di riferimento, e questa tesi dice perché un giudice non è strumento unico (§2.9.1). Se servono per confrontarsi con quel lavoro, si riportano come descrittive e dichiarate tali |
| Casella: precision, recall, F1 sulle scelte multiple | Non applicabile: il set GAL qui è a risposta aperta, e le domande a scelta multipla non esistono in `items.yaml` |
| Casella: analisi qualitativa di quattro esercizi | Resta utile e non è una metrica: il capitolo può mostrarne, ma nessuna cifra ne esce |

**Il cancello di provenienza, ed è debole apposta.** Lo studio del baseline
**non è in questo repository**: la bibliografia ne ha la voce, non il PDF. Le
undici definizioni sono state **ricostruite dal capitolo 2** e poi scritte per
contenuti densi di matrici, che lo studio non ha mai coperto.
`eval_sets/didactic/rubric.yaml` porta `provenance: draft` e
`load_didactic_rubric` lo rifiuta se il chiamante non dichiara di accettare una
bozza --- la forma di D26, D37 e D50. Una cifra ottenuta così è una cifra su
questa ricostruzione, e va detto accanto a ogni numero. Si passa a
`baseline_transcribed`, con firma, dopo aver letto l'articolo, dichiarando quali
indicatori si sono spostati.

**Il caricatore rifiuta anche una griglia che non ha undici indicatori**: il
capitolo che la dichiara è congelato, e una griglia di dieci riportata sotto quel
nome verrebbe confrontata con un baseline che non è più il suo.

**Che cosa questo non chiude.** Chi codifica, e quando: la codifica è lavoro
umano (D24) e il protocollo è pronto, con le ampiezze di campione firmate dal
2026-09-07. Questa decisione dà lo strumento, non le ore.

**Il foglio di codifica** (aggiunto lo stesso giorno) è
`scripts/didactic_sheet.py`: cieco come quello dell'audit, nessun verdetto del CAS
né del giudice sul foglio, perché chi sa che una soluzione è stata refutata la
legge come sbagliata e «chiara» diventerebbe un giudizio sulla correttezza per
interposta persona. Da una run di RQ2 prende l'ultimo tentativo, cioè ciò che il
sistema restituisce. Il campione è per strato e non proporzionale, e la sua
ampiezza **non ha default**: è una proposta non firmata nel protocollo (§4-bis),
con il costo misurato su una run vera --- circa 38 caselle per soluzione.

**Enforced in** `eval_sets/didactic/rubric.yaml`,
`src/linalg_rag/evaluation/didactic.py` (`load_didactic_rubric`,
`INDICATOR_COUNT`), `scripts/didactic_sheet.py`, `scripts/didactic_result.py` (che
rilegge il foglio compilato, rifiuta una codifica incompleta e applica la
maggioranza stretta), `scripts/make_tables.py` (`didactic_table`),
`tests/test_didactic_rubric.py`, `tests/test_didactic_sheet.py` e
`tests/test_didactic_result.py`.

## D124. Le due metriche di allineamento codificate a mano si leggono sulle STESSE 60 soluzioni della griglia didattica, e la fondatezza si codifica per passo

**Data**: 2026-09-20.

**Il campione non si ridisegna.** Conformità notazionale e fondatezza sul
materiale recuperato (D25) si codificano sul campione già estratto e firmato per
la qualità didattica (protocollo §4-bis): stessi item, stessi due bracci, stessi
codici ciechi, stesso ordine di presentazione.
`scripts/alignment_sheet.py` non ricampiona: legge la *chiave* scritta da
`scripts/didactic_sheet.py`. Due ragioni, e la seconda conta più della prima.
Il costo, ovvio. E il fatto che tre codifiche sullo stesso campione si
**congiungono**: si può chiedere se una soluzione conforme alla notazione porti
anche più indicatori didattici, mentre tre campioni indipendenti darebbero tre
tabelle che non si guardano.

**La fondatezza si codifica per PASSO**, e D25 la definisce sull'asserzione
atomica. La scomposizione della prosa in asserzioni la farebbe chi codifica, a
mano, e due codificatori --- o lo stesso a una settimana di distanza --- la
farebbero diversa: la misura porterebbe dentro di sé la segmentazione, e
l'accordo del §5 misurerebbe le due cose insieme senza poterle separare. Il passo
è l'unità che il sistema stesso scrive, è registrata nella run, ed è già l'unità
della griglia didattica e dell'audit di RQ3. Il costo si dichiara: un passo che
afferma due cose, una sostenuta e una no, vale `non_supportato` e il foglio non
dice quale metà è caduta. È una **proposta non firmata** nel protocollo
(§4-ter): l'unità di una metrica la fissa chi codifica, non chi costruisce il
foglio.

**I brani si ricostruiscono, non si copiano.** Chi codifica la fondatezza deve
avere davanti il materiale che il generatore aveva davanti, altrimenti codifica
la plausibilità. Gli id dei chunk sono deterministici (prefisso del documento più
ordinale), quindi il testo si riottiene segmentando di nuovo i due libri con lo
stesso chunker e lo stesso budget del braccio --- senza indice e senza modello di
embedding, e senza un secondo artefatto derivato che può smettere di
corrispondere alla sua sorgente (D47). Se un id non si riproduce, lo script
**rifiuta**: significa che il chunker o il budget non sono quelli della run, e i
brani mostrati sarebbero di un altro sistema.

**La fondatezza è appaiata a (braccio, item), mai al solo item.** I due bracci
risolvono gli stessi item con materiale recuperato diverso; una mappa per item
mostrerebbe i brani di un braccio accanto alla soluzione dell'altro, e chi
codifica --- cieco per costruzione --- non potrebbe accorgersene. Il braccio si
dichiara sulla riga di comando (`--context braccio=file`) e non si indovina dal
percorso del file. Il braccio con ciclo porta gli id nel proprio checkpoint
(`trajectory[].context_chunk_ids`, unione sulle passate: una riscrittura conserva
ciò che la passata precedente aveva ammesso); il controllo li scrive in
`retrieval_context.json`, che sta sul cluster.

**Una soluzione senza materiale recuperato non si codifica zero**: esce dal
foglio della fondatezza, e il conto lo dice. Zero direbbe «non sostenuta»; la
verità è che non c'era niente da cui esserlo.

**`non applicabile` non è una violazione.** La rubrica notazionale ha nove
convenzioni ammesse e la maggior parte delle soluzioni non ha occasione di usarne
più di due o tre. Il tasso si riporta sulle applicabili, con il loro
denominatore accanto, mai su sessanta.

**Il foglio compilato torna una tabella senza passare da una mano**:
`scripts/alignment_result.py` rilegge i due CSV con la chiave, rifiuta una
codifica non finita o un valore fuori vocabolario, e scrive una run con manifest;
`make_tables.py` ne genera `notation.tex` e `groundedness.tex`. Due scelte di
denominatore stanno lì e non nella prosa, perché è lì che si sbagliano:

- la conformità notazionale si calcola **sulle sole applicabili**, con accanto il
  conto delle soluzioni che non avevano occasione di usare la convenzione. Con
  sessanta al denominatore, un esercizio che tocca meno argomenti farebbe scendere
  la conformità, e la tabella misurerebbe l'esercizio;
- la fondatezza esce in due cifre che rispondono a due domande: la quota di
  **passi** sostenuti, e **quante soluzioni** contengono almeno un passo
  contraddetto. Una soluzione lunga diluisce una contraddizione fino a farla
  sparire dalla prima, e un passo che contraddice il libro è la cosa che il
  lettore della tesi vuole sapere.

Le famiglie della rubrica viaggiano nella riga: il capitolo 10 le riporta a parte.

**Un chunk tagliato a metà formula si rimette in fase** (2026-09-21). Il taglio di
un chunk cade anche dentro `$t$`: su 535 chunk a budget 2.048, 26 cominciano e 24
finiscono dentro una formula. Contare i `$` del solo chunk non lo vede --- due capi
tagliati fanno un numero pari --- e la pagina leggeva testo come formula e
formula come testo, con 216 errori di disegno su tutte le soluzioni.
`alignment_sheet.math_phase` legge la fase **sul libro intero** al punto di taglio
(i chunk sono fette esatte, `text[char_start:char_end]`, verificato su tutti e 535)
e `rephase` **aggiunge** il `$` mancante invece di toglierne uno: niente di ciò che
il generatore ha letto sparisce dalla scheda. Restano 56 formule su 17.665 che non
si disegnano, e sono i bordi dei tagli stessi --- un `\right)` il cui `\left(` è
nel chunk precedente --- mostrate in sorgente, che dice il vero: lì il brano è
tagliato.

**Il brano si mostra ripulito, il chunk no** (2026-09-21). Chi codifica legge i
brani per decidere se un passo è sostenuto, e il testo del libro porta con sé
l'apparato di Scientific Word: voci d'indice, etichette, rimandi e soprattutto i
blocchi `\FRAME` delle figure, otto gruppi di graffe di metadati del file TIFF.
`alignment_sheet.passage_text` li toglie dalla SCHEDA --- una figura diventa
`[figura]`, un rimando `…` perché senza il libro compilato un «Prop. 24»
sarebbe un numero che nessuno ha calcolato --- e lascia intatti gli ambienti
matematici. La prima versione toglieva ogni `\begin{...}`, e con loro
`equation*` e `array`, che sono ciò da cui la pagina riconosce una formula: un
test tiene fermo proprio quel caso. Il generatore ha visto il chunk grezzo;
quello che si toglie non porta matematica, e il chunk nel risultato non cambia.

La pagina di codifica (`scripts/coding_page.py`) rende la matematica con KaTeX
**da una cartella accanto al file, mai da una rete**: una richiesta a un server
mentre si legge il materiale del corso metterebbe nel log di qualcuno quando e
quanto si sta codificando. Senza la cartella la pagina funziona lo stesso, con le
formule in sorgente.

**Enforced in** `scripts/alignment_sheet.py`, `scripts/alignment_result.py`,
`scripts/make_tables.py` (`notation_table`, `groundedness_table`),
`scripts/coding_page.py`, `docs/ANNOTATION-PROTOCOL.md` (§4-ter),
`docs/chapters/10_alignment_didactic.tex`, `tests/test_alignment_sheet.py`,
`tests/test_alignment_result.py` e `tests/test_coding_page.py`.

## D125. La docente del corso ricodifica i 44 blocchi di D103, e la sua codifica diventa il riferimento

**Data**: 2026-09-21, su richiesta dell'autore: la correttezza delle soluzioni la
giudica meglio la docente, che la materia la insegna, che l'autore, che la ricorda
poco.

**Che cosa le si chiede.** I 44 blocchi di D103 --- ognuno un'asserzione che il
CAS ha giudicato, con il problema e il passo da cui viene --- e la stessa domanda
che l'autore si era fatto: *il passo afferma questo, ed è vero?* Quattro caselle:
vera, falsa, il passo non afferma questo, non so. È la codifica che decide se il
CAS refuta il vero (D103: mai) e quante refutazioni accusano la traduzione
invece del ragionamento (D103: 29 su 36 decise).

**Perché cambia il capitolo 6, e in meglio.** Oggi quella codifica l'ha fatta chi
ha costruito il verificatore, da solo, e il capitolo lo dichiara come limite. D24
chiedeva una persona indipendente, e §5 del protocollo un accordo fra due
codificatori che la tesi finora non poteva riportare. La docente è indipendente
**e** più competente: la sua codifica diventa il **riferimento**, quella
dell'autore il **secondo codificatore**, e l'accordo fra le due diventa una cifra.
Dove discordano vale la sua. Deciso dall'autore, non dedotto.

**Cieca, verso tutti e due.** La copia è costruita dal foglio **compilato**
dall'autore, e uno script distratto le consegnerebbe le risposte da confermare:
l'accordo misurerebbe la deferenza, non l'accordo. `scripts/rq3_review_sheet.py`
sbianca caselle e note e **rifiuta** di scrivere se ne resta una. Come
nell'originale, niente verdetti del CAS e niente indicazione di quali blocchi
sono controlli.

**Leggibile da chi non ha visto il prompt.** L'asserzione è scritta nel formato
interno (`tipo`, `coefficients`, `second_object`). La copia porta una legenda dei
17 tipi presenti, presa dal prompt di formalizzazione e dal codice del
verificatore --- che cosa ogni campo significa **per il CAS**, perché è quello che
rende l'asserzione vera o falsa --- e le convenzioni che D103 ha trovato
ambigue scritte per esteso: le direzioni di una retta sono la giacitura, mai la
normale; il coefficiente b della conica è quello di xy, non l'entrata della
matrice. La pagina **rifiuta** un tipo senza legenda. Le formule dei problemi
sono disegnate; `eqnarray`, `\func` e `\label` dei libri, che il disegnatore
non conosce, sono riscritti o tolti.

**Quindici, non quarantaquattro** (2026-09-21, su osservazione dell'autore:
quarantaquattro sono troppi per chi insegna). Il sottoinsieme è **sorteggiato
con un seme scritto nel comando e stampato**, e **stratificato per il motivo per
cui un blocco entrò nei 44**: la miscela fra casi sospetti e controlli resta
quella dell'insieme, altrimenti il foglio diventerebbe di soli casi difficili e i
controlli --- che sono ciò che lo rende cieco --- sparirebbero. L'ordine finale è
mescolato, perché blocchi raggruppati per motivo direbbero qual è il motivo. Un
sottoinsieme scelto DOPO aver letto le risposte non sarebbe un sottoinsieme ma una
selezione: il seme è quello che lo esclude, e il comando resta nel registro.

**Ogni blocco dice da dove viene l'esercizio.** L'identificativo interno
(`gal-p073-b`) non dice niente a chi legge; la riga dice capitolo del libro degli
esercizi, posizione nel capitolo e quesito, ricavati dal sorgente come tutto il
resto. Si contano **solo i problemi svolti**, perché gli `exercise` supplementari
sono esclusi dall'insieme di valutazione: la numerazione non è quella stampata, e
il foglio lo dichiara invece di far credere il contrario.

**La chiave si legge per tre colonne sole** --- codice, item, motivo della scelta
--- e `check_blind` rifiuta una pagina in cui compaia l'esito del CAS o il motivo:
stanno a una colonna di distanza, e una riga distratta li porterebbe dentro.

**Che cosa resta da fare, e a chi.** Mandarle `revisione_asserzioni.pdf` (in
`codifiche/per-la-professoressa/`, fuori da git perché porta testo del libro);
trascrivere le sue risposte in una copia bianca di `claim_sheet.md`; leggerle con
`scripts/rq3_claim_result.py --second`, che confronta due codifiche e rifiuta se
un codice nomina asserzioni diverse nelle due chiavi.

**Enforced in** `scripts/rq3_review_sheet.py` e `tests/test_rq3_review_sheet.py`.

### La prima revisione, e la seconda versione del foglio (2026-09-24)

La docente ha restituito il primo foglio (14 blocchi: il sorteggio di 15, meno
`C0055`) con crocette e note, chiedendo di verificare se avesse letto bene il
formato. **Il formato l'ha letto bene**: nelle note riconosce una retta data con
una sola direzione, un punto scritto come sistema con matrice identità, una
matrice completa al posto di quella dei coefficienti. **Il foglio invece aveva
tre difetti, tutti nostri**, visibili solo perché le sue note dicono che cosa ha
capito:

- **una domanda doppia.** «Il passo afferma questo, ed è vero?» ne contiene due, e
  in quattro blocchi in cui il passo sbaglia e l'asserzione lo riproduce
  fedelmente ha risposto alla prima --- «vera nel senso che controlla
  correttamente», scrive in uno. Verificati con SymPy, quei quattro sono falsi;
- **le categorie non dicevano quale prevale**, e in quattro blocchi le crocette
  sono due;
- **mancava il contesto.** In quattro blocchi matrici e vettori dell'asserzione
  vengono dai passi precedenti della soluzione, che il foglio non mostrava; lei
  ha risposto «altro», che era l'unica risposta onesta.

Senza le sue note il primo difetto avrebbe prodotto un risultato falso: la docente
che giudica vere asserzioni che il CAS refuta.

**La seconda versione** (`--name revisione_asserzioni_v2`, stessi 14 blocchi,
stesso seme) chiede le due cose in ordine e con una crocetta sola: prima se
l'asserzione dice ciò che dice il passo (se dice altro o di più, *c*; se ne
riprende solo una parte trascritta bene, conta come sì --- la regola che l'autore
aveva applicato in D103), poi se è **matematicamente** vera, anche quando è il
passo a sbagliare. E ogni blocco mostra i passi precedenti, letti dal file dei
passi della run per il solo testo (lo stesso file porta il giudizio del
validatore), dopo aver controllato che il passo in esame sia davvero quello della
soluzione.

**Si rimandano tutti e 14 i blocchi, non i quattro in dubbio**: rimandare solo
quelli le direbbe quale risposta cambiare, e l'accordo misurerebbe la deferenza.
La prima revisione si conserva (`revisione_GA_1.pdf`, fuori da git) e si riporta
accanto alla seconda: che una domanda formulata male abbia prodotto quattro
letture diverse è un dato sullo strumento.

**La terza versione, al posto della seconda** (2026-09-27, prima che la seconda
fosse mandata; generata con `--name revisione_asserzioni_v3` e poi rinominata
dall'autore `revisione_asserzioni_v2.pdf`, perché la seconda non era mai partita:
è il file da mandare). L'autore l'ha chiesta più
esplicativa, visto quanto la prima era stata difficile da leggere. Stessi 14
blocchi, stesso seme; cambiano la spiegazione e la forma della risposta:
* in apertura, perché serve la revisione e che cosa non le si chiede;
* quattro esempi svolti su una matrice inventata, uno per risposta. Due sono i
  casi della prima revisione: un passo sbagliato riportato fedelmente è b), e
  un'asserzione vera che non dice ciò che dice il passo è c);
* in ogni blocco, al posto di quattro caselle affiancate, **due domande in
  ordine**, la seconda solo se la prima ha risposto sì. Ogni casella finale porta
  la sua lettera, quindi la trascrizione e `rq3_claim_result.py` non cambiano.

La regola di codifica è quella della seconda versione: si è cambiato il modo di
spiegarla, non la domanda. La seconda versione non è stata mandata, quindi non
c'è una risposta da confrontare con la terza. I fogli stanno in
`codifiche/per-la-professoressa/`: quella da mandare nella cartella, con la mail
(`mail_professoressa.txt`), le risposte in `risposte/`; la codifica dell'autore sta in
`codifiche/correttezza/` (era `~/audit_claim`).

**Mandato il 2026-09-27**, per mail con un link al drive, chiedendo di ricompilarlo
da capo. Prima dell'invio i passi sono stati impaginati per essere letti --- matrici
disegnate, esponenti, una catena di conti per riga --- con le stesse parole, e un
test lo tiene. La docente è a un convegno la settimana successiva: la risposta si
attende verso metà ottobre.

### La risposta della docente (2026-10-06)

Restituito `revisione_GA_2.pdf` (in `risposte/`, fuori da git): una crocetta per
blocco, e sui c) la sottolineatura di «un'altra cosa» o «di più». Su C0231 nessuna
crocetta ma un commento: «se è lo span dei vettori colonna di matrix, allora la
risposta alla domanda 1 è sì e la risposta alla domanda 2 è no». Il sottospazio è
`image` di `matrix`, cioè lo span delle colonne, quindi la condizione vale ed è
trascritto b). Nessun'altra risposta è dedotta. La trascrizione è
`risposte/v2/claim_sheet.md`, con la chiave dei 14 blocchi copiata da quella
dell'autore.

**Accordo** (`rq3_claim_result.py risposte/v2 --second codifiche/correttezza`):
**10 su 14**. I quattro discordi, uno per uno:
- **C0162**: l'autore «non so decidere», la docente c). Scioglie un caso che
  l'autore aveva lasciato aperto.
- **C0052**: l'autore c), la docente b). Il passo dice che gli autospazi
  coincidono, e l'asserzione è l'uguaglianza dei due span del passo 17, che sono
  diversi. Lettura difendibile; vale la sua.
- **C0133** e **C0201**: l'autore c), la docente a), cioè fedele e vera. Lette come
  le legge il verificatore, le due asserzioni sono false: la prima dichiara
  impossibile un sistema lineare omogeneo, che ha sempre la soluzione nulla; la
  seconda mette nel campo `matrix`, che deve contenere l'applicazione nelle basi
  canoniche, la matrice risultato. In entrambe il passo è giusto, ed è il passo che
  la docente ha giudicato. Il conto decide che cosa l'asserzione afferma (D94), e
  il capitolo lo dice accanto alla sua codifica, senza cambiarla.

**Che cosa ne segue per il capitolo 6.** Sulle 12 refutazioni la docente legge 6
errori della soluzione, 4 formalizzazioni storte e 2 asserzioni vere; le 2 vere
sono false come scritte. Il risultato qualitativo regge, perché nessuna refutazione
colpisce un'asserzione vera come scritta. La prevalenza delle formalizzazioni
storte invece non regge: la docente attribuisce alla soluzione più refutazioni
dell'autore. Il capitolo 6 e le conclusioni lo dicono.

## D126. RQ5: il braccio commerciale passa da OpenRouter, sullo stesso codice dei bracci già girati, e il report accetta commit diversi solo se differiscono dove nessun altro braccio passa

**Data**: 2026-09-24. La chiave disponibile per GPT-5.2 è di OpenRouter, non di
OpenAI; l'autore sceglie di adattare il codice e di allentare il controllo dei
commit **in modo verificabile**, invece di rifare le run di Llama.

**Lo stesso modello.** OpenRouter accetta il nome datato
`openai/gpt-5.2-20251211`, che è anche il nome canonico del suo alias: lo
snapshot di D112. Un limite da dichiarare: la risposta porta il nome breve
(`openai/gpt-5.2`), quindi lo snapshot a valle non si verifica dalla risposta, e
il record lo dice con `served_model_matches_config: false`. **Precisazione
(2026-10-28)**: il campo è calcolato nella provenienza di ogni risposta
(`chat_backend.py`), ma non arriva in nessun file delle run né nei checkpoint di RQ5,
quindi nessun artefatto registra il modello servito; il capitolo 9 dice solo che lo
snapshot non si verifica dalla run.

**Un intermediario ridotto a tubo.** Tre vincoli in ogni richiesta, dal config
(`request_fields`, un campo nuovo del backend):
- `order: [openai]` e `allow_fallbacks: false`: risponde OpenAI o nessuno --- la
  prima risposta elencava quattro endpoint;
- `require_parameters: true`: un parametro che il fornitore non onora fa
  **rifiutare** la richiesta. Senza, OpenRouter lo scarta in silenzio, il difetto
  per cui D112 aveva escluso Gemini;
- `data_collection: deny`: solo fornitori che non conservano né addestrano sui
  dati, la condizione di D108 per mandare fuori gli enunciati GAL.

Misurato il 2026-09-24, cinque chiamate: la chiave risponde, risponde OpenAI,
con `deny` la richiesta arriva e torna.

**La temperatura, misurata e non supposta.** Con `require_parameters` la
temperatura 0 è rifiutata (404, «nessun endpoint accetta i parametri
richiesti»): GPT-5.2 non la accetta. È il caso che D112 aveva nominato in
anticipo, e la regola resta la sua: il braccio corre al default del fornitore, e
l'asimmetria si riporta con i casi instabili a `--repeat 3`. Nel config
`agent.params.temperature` è `null` per il solo braccio commerciale, e
`tests/test_rq5_arms.py` ammette **quella** differenza per nome, così che una
seconda non si nasconda dietro la prima.

**Perché un ramo che parte da `280b786`.** Le due run di Llama sono a quel
commit, e fra lì e la testa di `rq2` è cambiato il codice che una run di RQ5
attraversa (`prompted.py`, `retrieved.py`, `gal_harness.py`, `types.py`). GPT-5.2
girato sulla testa di `rq2` non sarebbe stato sullo stesso codice di Llama, e un
controllo allentato lo avrebbe nascosto. Il ramo `rq5-openrouter` parte da
`280b786` e aggiunge **solo**: il campo nel backend, i due config commerciali, i
test, questa voce.

**Il campo è additivo, e un test lo tiene.** Senza `request_fields` la
richiesta è identica byte per byte a prima, il config hash non guadagna una
chiave e la provenienza nemmeno (`tests/test_chat_backend_request_fields.py`).
Con il campo, la provenienza registra il fornitore che ha risposto e i vincoli.
Il campo rifiuta `model` e `messages`, e rifiuta di sovrascrivere un campo della
decodifica: in entrambi i casi la richiesta porterebbe un valore che l'altra
parte crede di aver scelto.

**Il controllo dei commit si allenta così, e non oltre.** `rq5_report.py` dava
nessun verdetto se i bracci nominavano commit diversi. Ora li accetta **solo** se
`git diff` fra quei commit tocca esclusivamente un elenco chiuso di file --- i
due config commerciali, il backend, il report stesso, i test, la documentazione
--- e stampa l'elenco dei file che differiscono accanto al verdetto. Un commit
sconosciuto, un git che non risponde, o un solo file fuori elenco: nessun
verdetto, come prima.

Il rischio residuo, detto: l'elenco nomina il file del backend, non il suo
contenuto. Una modifica futura a quel file fra gli stessi commit passerebbe; lo
impedisce il test di identità byte per byte, non il controllo.

**Dove vive.** Il campo nel backend, i due config commerciali e i loro test stanno
sul ramo `rq5-openrouter` (`da5a9fb`, da `280b786`), quello che il cluster esegue:
su `rq2` arrivano con la fusione di quel ramo. Qui, su `rq2`, c'è la metà che
legge: il controllo dei commit nel report, e la correzione del file che `--out`
scrive, che prima portava un verdetto anche quando lo schermo lo rifiutava.

**Enforced in** `scripts/rq5_report.py` (`commits_refusal`, `COMPARABLE_FILES`,
`primary_refusal`) e `tests/test_rq5_report.py`, che lo prova anche sulla storia
reale: `280b786` contro `da5a9fb` si confronta, `280b786` contro la testa di `rq2`
no.

### Esito della sonda di GPT-5.2 (2026-09-24)

Lanciata in locale dal ramo `rq5-openrouter` a `da5a9fb`, ad albero pulito:
generatore e CAS soltanto, nessun giudice, quindi senza cluster.
`formalise_v17.yaml`, 88 casi, `--repeat 3`, uscita 0. Nessuna cifra
riportabile (D48). **Claim inventati nei casi di controllo: 1 su 16**, lo stesso
caso in tutte e tre le ripetizioni: `equation-control-single-equation` inventa
un'`equality`, lo stesso caso che inventava Nemotron. **3 coppie su 48**: sotto la
soglia di D112 (più di 6), quindi **GPT-5.2 è ammesso**. Il resto: ben formati
53/53 dei tentati, kind corretto 52/53, letti dal CAS 52/53, esito atteso 21/21,
declinati a ragione 15/16, a torto 12/65; un caso non ha avuto risposta dal
backend (fuori da ogni tasso).

**L'asimmetria che D112 aveva detto di riportare**: senza temperatura 0 i casi
instabili sulle tre ripetizioni sono **11 su 88**, contro 0 su 88 di Nemotron a
temperatura 0. È il prezzo misurato di correre al default del fornitore, e va
accanto a ogni confronto fra i due generatori.

**Il costo, perché i crediti sono 50 dollari.** La sonda è costata 0,94 dollari
(0,29 per una ripetizione), letti dal consumo della chiave prima e dopo: circa un
terzo di centesimo per chiamata di formalizzazione, perché il prompt che si
ripete è servito dalla cache a un decimo del prezzo. Con i token per item delle
corse di Nemotron sugli stessi item, le due corse si stimano sui 9 e 13 dollari;
l'incertezza è quanti passi scrive GPT-5.2, e la spesa si controlla dopo i primi
item di ogni corsa. Queste cifre servono a decidere se si può correre, non alla
tesi.

### Il servizio flex, le due run e il loro costo (2026-09-26/27)

**Il servizio flex, per il costo.** Una prova di tre item sul servizio standard
è costata 0,35 $, circa 0,12 $ a item: sugli stessi item GPT-5.2 scrive circa
cinque volte i token d'uscita di Nemotron, e l'uscita è la voce più cara.
Proiettate sui 312 item, le due run avrebbero chiesto circa 85 $, contro un budget
di 50. Il fornitore diventa `openai/flex`, sempre senza alternative (`4c94951`):
lo stesso snapshot `gpt-5.2-20251211`, servito da OpenAI a metà prezzo con
priorità più bassa. Cambia la coda, non il modello, quindi la scelta di D112
resta quella. Il prezzo è che una richiesta può attendere: il timeout del
generatore sale da 120 a 600 secondi, perché una richiesta interrotta per timeout
si ripaga. Il nome va scritto intero, perché `openai` da solo non include flex:
la sonda di ammissione e quella prova sono passate dal servizio standard, e i tre
item della prova non entrano nella run, perché il config hash è cambiato.

**Senza retrieval**: run `57e20dd00ce5`, 312 item, uno non scorato (21 passi,
oltre il tetto di 20). Dopo il quarto item il collegamento fra il nodo di calcolo
e OpenRouter si è interrotto a tratti (`SSL: UNEXPECTED_EOF_WHILE_READING`,
anche dopo i tre tentativi): 38 item sono finiti in errore senza costo, la run è
stata fermata e ripresa, e alla ripresa sono stati ritentati tutti e riusciti
tutti (D69). L'item oltre il tetto non è stato ritentato: la ripresa ritenta solo
all'avvio di un job, e la run è finita in un job solo.

**Con retrieval**: run `dafea7f87822`, 312 item, nessuno non scorato. Il contesto
recuperato è identico a quello di Nemotron, per identificativo di chunk, su tutti
i 312 item: un item controllato prima con `--limit 1` (run marcata LIMITED, che il
report esclude), gli altri 311 dopo.

**Il costo**: 15,20 $ senza retrieval (0,049 $ a item), 17,95 $ con retrieval
(0,058 $ a item), letti dal consumo della chiave. Con sonde e prove, RQ5 è costata
35,00 $ su OpenRouter. Durante le run una sentinella su un nodo del cluster e una
sul portatile leggevano il consumo ogni minuto, con un tetto fisso per run: nessuna
delle due ha dovuto fermare niente.

**Dove vive, ora.** I cinque file del ramo (il backend, i due config, i due test)
sono stati portati su `rq2` il 2026-09-27 così come sono: nessuno era cambiato su
`rq2` da `280b786`. Il ramo `rq5-openrouter` resta, perché i manifest delle run
commerciali nominano `4c94951`. L'esito è in D116.

## D127. RQ4: il costo in valuta al prezzo pubblicato di un fornitore ospitato, per lo stesso modello alla stessa precisione

**Data**: 2026-09-27, scelta dell'autore fra tre opzioni (listino ospitato, soli
token e secondi, ore di GPU). Chiude la domanda aperta §15.

RQ4 chiede il costo «per token», e il generatore di RQ4 gira sul cluster, dove un
prezzo per token non esiste. Si usa quindi il prezzo che un fornitore ospitato
pubblica per lo stesso modello: `nvidia/nemotron-3-super-120b-a12b` su OpenRouter,
letto il 2026-09-27 dall'elenco pubblico degli endpoint (gratuito). Gli endpoint
elencati sono due. Si sceglie `deepinfra/bf16`, 0,085 $ per milione di token in
ingresso e 0,40 $ in uscita, perché **il cluster serve i pesi BF16**. L'altro è
`dekallm/fp8`, 0,08 e 0,45: una quantizzazione diversa, cioè un'altra
configurazione del modello.

Il file è `experiments/rq4_rag_vs_longcontext/price_list.json`, con fornitore,
modello, data, fonte e valuta, i campi senza i quali `make_tables.py` rifiuta.
La tabella `rq4_long_context.tex` guadagna la colonna del costo dell'item mediano:
0,0176 $ in ordine di libro, 0,0041 $ con retrieval. Senza il file la tabella è
identica byte per byte a quella di prima, verificato rigenerandola.

**Due limiti, detti nel capitolo.** Il prezzo conta ogni token del prompt per
intero: un fornitore che riusasse il prefisso comune farebbe pagare meno l'ordine
di libro, come il motore del cluster già fa nei tempi. E i listini ospitati si
muovono, per questo la tariffa porta data e fonte e i token restano accanto.

**Enforced in** `experiments/rq4_rag_vs_longcontext/price_list.json`,
`scripts/make_tables.py` (`read_price_list`, `item_cost`) e
`docs/tables/rq4_long_context.tex`.

## D128. Il programma del corso sono i due libri, per indicazione del relatore

**Data**: riportata dall'autore il 2026-09-27. Il relatore, interpellato sulle due
domande della sezione «Per il relatore» (chi può rivedere il checklist; se
esistono appunti o slide del corso), ha risposto che per il programma del corso ci
si basa **solo sui libri forniti**.

**Cosa cambia.** Il checklist ricavato dall'indice del libro degli esercizi
(D31) e la rubrica notazionale misurata sui due libri (D50) non sono più un
sostituto di un riferimento che manca: sono il riferimento. Cade quindi la
riserva di D26 sulla **sovracopertura** («un libro copre più di un'erogazione del
corso»), perché il programma è definito come il contenuto dei libri. Cade anche
la domanda sugli appunti: non se ne usano.

**Cosa non cambia.** Il checklist resta firmato dall'autore, perché il relatore
ha dato un criterio e non ha rivisto la lista. La firma attesta che la raccolta
riproduce l'indice, non che il corso insegna ogni voce. E resta la
**sottocopertura**: il libro di teoria non ha indice, quindi i risultati che
enuncia solo lui mancano dalla lista, e una soluzione che li invoca risulta fuori
programma senza esserlo. Ora che il programma sono i libri, è un buco più reale
di prima, e si dichiara accanto a ogni cifra di conformità.

**Enforced in** nothing: cambia l'interpretazione di artefatti già versionati
(`eval_sets/syllabus/checklist.yaml`, `eval_sets/notation/rubric.yaml`), non il
codice. Il testo è nei capitoli 3, 4 e 10.

## D129. Le codifiche di allineamento e didattica diventano automatiche, e si validano su dieci soluzioni codificate a mano alla cieca

**Data**: 2026-09-27, scelta dell'autore. **Prima di qualunque codifica**: i tre
fogli di D123 e D124 sono vuoti, e l'autore dichiara di non aver compilato nessuna
casella nemmeno nella pagina di codifica. Sostituisce, per chi codifica, D123 e
D124 e le dimensioni del campione firmate nel protocollo di annotazione.

**Perché.** Le tre codifiche a mano erano circa 3.600 caselle (2.650 della griglia
didattica, 540 di notazione, 458 di fondatezza), più la ricodifica di 25 soluzioni
dopo una settimana, contro una bozza completa da consegnare entro fine ottobre.
L'autore non ha il tempo di farle tutte. Farle fare a un modello e presentarle come
umane non è un'opzione: è stato proposto e rifiutato. Questa voce è l'alternativa
dichiarata.

**Chi misura cosa.**
* **Notazione: regole deterministiche**, una per convenzione della rubrica (D50),
  sul testo della soluzione. Esiti: conforme, non conforme, non applicabile, e
  **indeciso** quando la regola non basta. Gli indecisi li codifica l'autore. Una
  regola non ha un giudizio da validare, ma può essere sbagliata: il sottoinsieme
  qui sotto la mette alla prova.
* **Fondatezza: la *faithfulness* di RAGAS** (`es2024ragas`), la libreria
  stessa, con Nemotron-3-Super sul cluster come modello. Per ogni passo, i contesti
  sono gli stessi brani che la scheda di D124 mostrava. Il capitolo 2 la cita e dice
  che i suoi strumenti si adottano: qui si adotta. RAGAS dà la quota di enunciati del
  passo sostenuti dai brani. Il passo è *sostenuto* se la quota è 1, *non sostenuto*
  altrimenti; RAGAS non distingue il contraddetto, e il confronto con la codifica
  umana si fa su sostenuto contro non sostenuto.
* **Qualità didattica: un giudice LLM** con la griglia degli undici indicatori e le
  definizioni di D123, cinque per passo e sei per soluzione, come D123. Il giudice è
  Nemotron-3-Super, lo stesso validatore del resto della tesi: già caratterizzato,
  sul cluster, gratuito. Ha scritto lui le soluzioni che giudica (i due bracci di
  RQ2), quindi valuta il proprio testo, ed è già misurato come indulgente (D92).
  Lo scostamento dal capitolo 2, che affidava la griglia a codificatori umani, va
  in §4.8 e fra le minacce del capitolo 10.

**La validazione, alla cieca.** Dieci soluzioni: cinque item sorteggiati fra i
trenta del campione di D123, con seme 20260927, nei due bracci. L'autore le
codifica su tutte e tre le griglie **prima di vedere qualunque risposta delle
regole o dei giudici**. Queste risposte si generano, ma restano in una cartella che
l'autore non apre finché non ha consegnato la sua codifica. Poi, per griglia: accordo
percentuale e kappa di Cohen fra l'autore e lo strumento automatico, con il numero
di caselle. Nessuna competenza di algebra è richiesta: notazione e fondatezza si
giudicano leggendo, la didattica leggendo come uno studente.

**Cosa cade.** La ricodifica intra-codificatore di 25 soluzioni: la stabilità che
misurava ora la misura l'accordo fra l'autore e lo strumento. E la griglia umana
sulle sessanta soluzioni.

**Come lo dice la tesi.** Esattamente così: le tre misure sono automatiche, con
quale strumento, e validate su dieci soluzioni codificate dall'autore alla cieca,
con l'accordo accanto a ogni cifra. Mai «codificato dall'autore» per ciò che ha
codificato uno strumento.

**Le regole della notazione, come sono state scritte** (2026-09-27). Scritte
guardando **solo le 50 soluzioni fuori dal sottoinsieme di validazione**: scriverle
sulle dieci che l'autore codifica gonfierebbe l'accordo. Un principio per tutte:
le convenzioni riguardano i simboli, e un concetto nominato solo a parole («il
nucleo», «il rango») rende la convenzione non applicabile, come la rubrica dice
per il rango. Tre trappole viste nelle soluzioni di sviluppo e evitate: `⟨(0,1,1)⟩`
è uno span e non un prodotto scalare; `·` fra un numero e un vettore non è un
prodotto scalare; `λ` conta come autovalore solo dove si parla di autovalori. Due
falsi positivi trovati e corretti prima di girare sulle sessanta: una matrice
«fra tonde» in testo semplice (si riconoscono solo le forme LaTeX) e le righe di
una riduzione scritte fra quadre (sono righe, non vettori nominati). Sulle 60
soluzioni: 540 caselle, 5 indecise, che vanno all'autore dopo la sua codifica
alla cieca. Gli esiti stanno in `results/codifica_automatica/`, che l'autore non
apre prima di aver consegnato le sue dieci.

**Superato dal paragrafo che segue** (nota del 2026-10-16). Quello che i risultati
leggono è la codifica consegnata alle 13:49 dello stesso giorno, che l'autore
dichiara fatta da lui alla cieca, senza aprire la chiave; questo paragrafo descrive
una versione precedente, e la tesi segue la dichiarazione successiva. Che la
codifica sia cieca resta una dichiarazione dell'autore: i file non permettono di
distinguerla da una precompilazione rivista.

**La validazione: l'autore ha giudicato tutte le caselle, partendo da una
precompilazione** (2026-09-27). L'autore ha giudicato le 594 caselle delle dieci
soluzioni, confermando o correggendo ciascuna, a partire da una precompilazione
fatta da un modello linguistico, come indica la pagina usata. Il giudizio è
dell'autore; il punto di partenza era la risposta del modello. Non è quindi la
codifica alla cieca promessa sopra: chi giudica con una
risposta già davanti tende a confermarla. Due conseguenze, che la tesi dichiara accanto a ogni cifra:
* l'accordo fra questa codifica e gli strumenti automatici è un **limite
  superiore**, non una stima dell'affidabilità rispetto a un giudizio indipendente;
* la codifica non si descrive mai come «alla cieca» né come «dell'autore» senza
  dire che parte da una precompilazione del modello.
I file stanno in `codifiche/validazione/` (fuori da git), con una nota che
lo dice; i fogli nelle due sottocartelle sono rimasti vuoti.

**La codifica dell'autore, e il primo accordo** (2026-09-27). L'autore ha
consegnato le dieci soluzioni codificate sulla pagina di validazione, tutte le 594
caselle, e dichiara di averle codificate lui, alla cieca, senza aprire la chiave.
I tre fogli coincidono riga per riga con quelli vuoti rigenerati dal seme. La
chiave, che stava nella stessa cartella della pagina, ora sta in
`codifiche/chiavi/`. **Notazione, regole contro autore**: su 90 caselle le regole
ne decidono 88 e concordano su 88 (accordo 1,000, kappa di Cohen 1,000); le 2
indecise sono vettori trasposti dentro un prodotto, che l'autore codifica
conformi. Il kappa va letto con la distribuzione accanto: quasi tutte le caselle
sono «non applicabile», e un accordo perfetto su una convenzione assente è facile.
Le 3 caselle indecise fuori dalla validazione le ha decise l'autore: due vettori fra quadre dentro un calcolo, conformi come V01 e V08; un vettore nominato nel testo, fra quadre e trasposto, non conforme. Nel foglio automatico portano la nota «deciso dall'autore».

**Gli altri due strumenti, come sono costruiti** (2026-09-27, prima di vederne un
esito). La fondatezza: `scripts/groundedness_ragas.py`, la *faithfulness* di RAGAS
0.4.3 per passo, con problema, passo e brani letti dalla stessa scheda che
l'autore ha codificato; un passo da cui RAGAS non ricava enunciati, o su cui il
modello non risponde, resta indeciso. La griglia didattica:
`scripts/didactic_judge.py`, una chiamata per soluzione con definizioni e
istruzioni copiate dalla rubrica di D123, risposta in JSON validata (tutti gli
indicatori, valori 0 o 1), un solo nuovo tentativo, altrimenti caselle vuote.
Entrambi con Nemotron-3-Super servito sul nodo a temperatura 0
(`hpc/codifica_automatica.sbatch`), in un ambiente separato che non tocca quelli
delle run.

**Fondatezza, RAGAS contro autore** (2026-09-27, job 571041 a `cd910b9`, 458 passi
in 587 secondi, nessun errore, nessun passo indeciso). Sui 74 passi della
validazione: accordo 43 su 74 (0,581), kappa di Cohen 0,268. Il disaccordo è
sistematico: in 30 passi l'autore dice sostenuto e RAGAS no, in 1 il contrario.
**La ragione è di costrutto, non di rumore.** L'autore ha giudicato se il *metodo*
del passo sta nei brani («brano 4: definizione di vettori linearmente
indipendenti»); RAGAS scompone il passo in enunciati atomici, compresi i numeri di
questo problema, e un enunciato come «i vettori (0,0,10) e (−1,−3,−11) sono
indipendenti» non sta in nessun libro. Con la regola di D129 (sostenuto solo a
quota 1) basta un enunciato scoperto. Le istruzioni di codifica dicevano «un passo
con una cosa sostenuta e una no → non supportato comunque», più vicine a RAGAS che
alla lettura dell'autore. La soglia **non si sposta** dopo aver visto l'accordo;
come sola descrizione: a quota 0,75 kappa 0,384, a 0,5 kappa 0,455, a 0,34 kappa
0,478. Sulle 60 soluzioni RAGAS dà 77 passi sostenuti e 381 no.
**Come la tesi lo presenta** (scelta dell'autore, 2026-09-27): RAGAS resta lo
strumento principale, come dichiarato; il capitolo 10 riporta la fondatezza come
sostegno degli **enunciati** del passo, con accanto l'accordo con l'autore e la
spiegazione del costrutto. La lettura «per metodo» dell'autore non diventa una
seconda misura.

**Griglia didattica, giudice contro autore** (2026-09-27, job 571078 a `fc67210`,
60 soluzioni in 73 secondi, nessuna risposta malformata, nessuna casella vuota).
Sulle 430 caselle della validazione l'accordo complessivo è 0,877 e il kappa
0,752, ma **la cifra complessiva non si riporta**: la gonfiano indicatori quasi
sempre presenti o quasi sempre assenti, su cui concordare è facile. Per
indicatore: `specificity` 74/74, kappa 1,000; `strategy` 0,635, kappa 0,295 (il
giudice vede una giustificazione 21 volte, l'autore 40); `representation` 0,770,
kappa 0,065; `clarity` e `correctness` il giudice le dà sempre presenti, l'autore
trova 2 passi non chiari e 2 soluzioni incoerenti; `citation` e `reflection` il
giudice non le dà mai, l'autore trova 3 citazioni e 2 riflessioni; i tre
indicatori pedagogici non sono presenti per nessuno dei due. Il giudice concorda
dove tutto è ovvio e perde i casi rari, che sono quelli che distinguono le
soluzioni. Il capitolo 10 lo riporta per indicatore, mai aggregato. Sulle 60
soluzioni: 1.227 caselle presenti, 1.423 assenti.

**Attribuzione sul campione** (2026-09-27). La regola di D37 (`cues_it.yaml`,
bozza, `0.1.0-draft`), sulla prosa dei passi delle 60 soluzioni
(`scripts/attribution_sample.py`), segna attribuite 7 soluzioni su 60. Sulle dieci
della validazione concorda 9 volte su 10 con l'indicatore `citation` dell'autore
(presente in almeno un passo); il disaccordo è una soluzione che nomina il teorema
spettrale, che l'autore conta come citazione e la regola no: la regola riconosce i
rimandi al materiale, non i nomi dei teoremi.

**Correzione (2026-10-04): 8 su 60, non 7.** Gli indizi numerati della regola
scrivevano `\d`, e il confine di parola che `compiled()` mette in coda non cade
mai fra due cifre: «Proposizione 98» non scattava, «Proposizione 7.1.11» sì. Una
soluzione del ciclo (S030) cita due volte la proposizione 98 e non era contata.
Con `\d+` (regole `0.1.1-draft`, in italiano e in inglese) il ciclo passa da 2 a 3
soluzioni attribuite e il controllo resta a 5; le dieci della validazione non
cambiano, quindi il 9 su 10 resta. Trovato rileggendo `attribution.py` per l'audit
di STATO §5.5.

**Una seconda correzione, che nessuna cifra della tesi ha mai portato.**
Rifacendo `automatic_coding_result` le caselle di `vector_as_row_tuple` passavano
da 8 a 10: le 2 che la regola lascia indecise, decise poi dall'autore e scritte nel
foglio della regola con la nota «deciso dall'autore», si leggevano come decisioni
della regola, e l'accordo confrontava l'autore con se stesso. Ora tornano indecise
dal lato dello strumento; la tabella in git portava già 8.

**Enforced in** `scripts/notation_rules.py` (le nove regole, `RULES`),
`scripts/validation_subset.py` (il sorteggio e i codici nuovi),
`scripts/groundedness_ragas.py`, `scripts/didactic_judge.py`,
`scripts/attribution_sample.py`,
`hpc/codifica_automatica.sbatch` e i loro test. La
fondatezza e la griglia didattica si aggiungono qui quando sono costruite.

## D130. La conformità al programma si misura in automatico: un giudice LLM mappa ciò che la soluzione usa sulle voci del checklist, senza codifica umana

**Data**: 2026-09-27, scelta dell'autore, prima di qualunque esito. Chiude la
domanda aperta §14 con la sua terza strada («un modello che mappa passi e voci»),
**senza** la verifica umana che §14 chiedeva: l'autore ha scelto di non farla.

**Il metodo.** Per ogni soluzione delle 60 del campione di D123, Nemotron-3-Super
sul nodo, temperatura 0, riceve la soluzione e l'elenco completo delle 261 voci del
checklist (D31, D128: il programma sono i due libri), e restituisce in JSON ogni
risultato, definizione, teorema o metodo che la soluzione **usa**, nominato o no,
con il passo e, se una voce lo copre, l'identificativo della voce; altrimenti
`null` e un nome breve. Gli identificativi si controllano contro il checklist: uno
inventato rende invalida la risposta, che si ritenta una volta e poi resta vuota.

**La misura.** Per soluzione e per braccio: le invocazioni, e quante non trovano
una voce. Una invocazione senza voce è **fuori dal checklist**, non per forza fuori
dal programma, per la sottocopertura di D128: il libro di teoria non ha indice. Per
questo le invocazioni senza voce si riportano **per esteso**, perché chi legge
possa giudicarle, e mai solo come conteggio.

**Cosa la tesi dice.** Che la misura è automatica e **non validata** su una
codifica umana, per scelta dichiarata: è la più debole delle quattro metriche di
allineamento, e il capitolo 10 lo scrive accanto alla cifra.

**Esito** (2026-09-27, job 571211 a `008b802`, 60 soluzioni in 99 secondi). 342
invocazioni da 46 soluzioni; **14 soluzioni su 60 senza esito** (nessuna risposta
valida nemmeno al secondo tentativo, quasi certamente identificativi inventati),
che restano fuori da ogni tasso: è una debolezza dello strumento e si dichiara. Delle
342, 292 trovano una voce e 50 no, 25 per braccio, in 12 soluzioni per braccio. Le
50 lette per esteso: **nessuna è uno strumento estraneo al corso** (forma di
Jordan, SVD, Cayley-Hamilton non compaiono); sono quasi tutte aritmetica o
passaggi logici («sottrazione di vettori», «semplificazione algebrica»,
«conclusione dal passo precedente») che il prompt chiedeva di non elencare. Letta
così, la misura dice che le soluzioni restano nel programma in entrambi i bracci,
e che il giudice elenca anche ciò che non è un risultato. La lettura delle 50 è
stata fatta mentre si costruiva lo strumento: non è una codifica cieca, e l'autore
non l'ha rifatta. Il capitolo 10 le riporta in appendice, perché chi legge possa
rifarla.

**Enforced in** `scripts/syllabus_judge.py`, `hpc/codifica_automatica.sbatch`
(`MODE=programma`) e `tests/test_syllabus_judge.py`.

## D131. RQ5 guadagna un quarto generatore: Qwen3-235B-A22B-Instruct-2507, un modello aperto del livello più alto di LinAlg-Bench

**Data**: 2026-09-27, scelta dell'autore, prima di qualunque run del modello.

**Perché.** Il capitolo 1 annuncia il confronto fra modelli aperti «come Qwen e
Llama» e quelli commerciali; finora c'erano Llama-3.3-70B (livello basso di
LinAlg-Bench) e GPT-5.2 (intermedio). Un modello aperto del livello **alto**
pone la domanda che mancava: se il divario fra aperto e commerciale è una
questione di licenza o di capacità. Scelto per livello, come D112: il modello
nuovo più recente (Qwen3.8) non è misurato in LinAlg-Bench, e senza quella misura
la scelta non avrebbe una ragione nella letteratura.

**Quale variante, esattamente.** Quella che LinAlg-Bench ha misurato:
`qwen/qwen3-235b-a22b-2507` (appendice del lavoro), cioè
Qwen3-235B-A22B-**Instruct**-2507, senza ragionamento esplicito, a temperatura 0; 90%
sui determinanti 5×5, livello 1. Pesi ufficiali FP8 a blocchi,
`Qwen/Qwen3-235B-A22B-Instruct-2507-FP8` alla revisione
`e156cb4efae43fbee1a1ab073f946a1377e6b969` (236,4 GB, Apache 2.0): in BF16 il modello
non entra in quattro A100. Il lavoro lo interrogava attraverso OpenRouter, con una
precisione che non dichiara; qui la precisione è dichiarata, ed è una differenza.

**Come gira.** Come Llama: il lavoro a due nodi di `4c94951`
(`hpc/rq5_two_node.sbatch`), il generatore su un nodo, Nemotron giudice sull'altro,
con `--generation-config vllm` (D112), senza il quale Qwen userebbe i propri
parametri di campionamento invece della temperatura 0. Da un ramo che parte da
`4c94951` e aggiunge **solo** i due config e il loro test: così il codice che la run
attraversa è quello di Llama e di GPT-5.2, e il report accetta il confronto (D126).
I config differiscono da quelli di Llama nel solo blocco del generatore; il timeout
del generatore è 600 secondi invece di 120, perché Llama ha perso item per timeout
del server (8 e 16) e un modello tre volte più grande ne perderebbe di più, cioè
proprio lo squilibrio di fallimenti che ha tolto il verdetto a D116.

**Ammissione.** La sonda di D112, con la stessa soglia: escluso se inventa asserzioni
in più di 6 delle 48 coppie (caso, ripetizione) di controllo.

**Come si legge, fissato ora.** La cella primaria di D116 non cambia (Llama contro
GPT-5.2). Qwen entra come terza coppia descritta, **Qwen contro GPT-5.2**, con le
stesse letture di D116 e le due letture di sensibilità, senza verdetto; e con la
tabella dei bracci. La domanda che risponde è una sola: un modello aperto del
livello alto raggiunge il commerciale, senza e con gli strati?

**Scadenza.** Il cluster si ferma dal 7 al 9 ottobre: sonda e due run prima.

**Esito della sonda** (2026-09-28, job 571308 a `8def9c2`, 13 minuti). Il modello
FP8 a blocchi carica e risponde sulle quattro A100 con vLLM 0.28 e
`--max-model-len 131072`. `formalise_v17.yaml`, 88 casi, `--repeat 3`: **claim
inventati nei casi di controllo 0 su 16**, quindi 0 coppie su 48, contro la soglia
di 6: **Qwen è ammesso**. Il resto, fuori da ogni tasso riportabile (D48): esito
atteso 11/11, declinati a ragione 16/16, a torto 15/66, casi instabili sulle tre
ripetizioni 5 su 88. Le due run sono partite subito dopo (job 571356 senza
retrieval, 571357 con), a due nodi, dallo stesso commit.

**Esito delle run** (2026-09-28). Job 571356 (senza retrieval, run `1c9eb4b5cee5`,
3 h 04) e 571357 (con retrieval, run `6781b58df505`, 3 h 14), entrambi completi su
312 item a `8def9c2`, usciti con 0; i successori annullati perché non servivano.
Letti da `scripts/rq5_report.py` a `3b575b7`, su copie locali degli otto bracci,
report `rq5_report-a14139162ed7`.

**Qwen lascia senza punteggio 123 item su 312 senza retrieval e 109 con**, contro 1
e 0 di GPT-5.2, 3 e 10 di Nemotron, 19 e 33 di Llama. **Tutti per lo stesso motivo**:
la soluzione supera il tetto di 20 passi (mediana dei passi nelle soluzioni
rifiutate: 28 senza retrieval, 26 con; massimo 241). Il tetto non è nascosto: il
prompt di generazione lo scrive («Da 1 a 20 passi»), ed è lo stesso per i quattro
generatori. È quindi un'istruzione che il modello non segue in quattro soluzioni
su dieci, non un difetto del codice; ma pesa sulla lettura più di qualunque altro
fallimento di RQ5.

Per questo il report, come per la cella primaria di D116, dichiara la coppia
**NON CONFRONTABILE** sui tassi di fallimento (differenza 0,391, oltre due errori
standard combinati di 0,056), e le due letture di sensibilità fissate prima delle
run dicono cose diverse:

- fallimenti esclusi: sul pienamente verificabile il giudice non vede divario
  (G0 +0,006 ± 0,033, G1 −0,048 ± 0,036); il CAS vede un divario di 0,224 senza
  gli strati e di 0,042 con, e il report lo legge come IL DIVARIO SI RIDUCE
  (D +0,182 ± 0,079). Ma sono gli item che Qwen ha finito, cioè i più corti: la
  selezione è quella che la lettura non corregge;
- fallimenti contati come errori: divario ampio con entrambi gli strumenti (CAS
  G0 0,697, G1 0,608; giudice G0 0,421, G1 0,325), e nessuna differenza
  rilevabile fra le due condizioni (D +0,089 ± 0,063 e +0,096 ± 0,061).

Ciò che si può dire senza forzare: **sulle soluzioni che rispettano il formato,
Qwen è al livello di GPT-5.2 per il giudice; come sistema, con il formato che
l'architettura impone, resta molto sotto**, e retrieval e verifica non cambiano
questa seconda lettura. Se rifare le run con un tetto più alto è una scelta
dell'autore, non una correzione: cambierebbe l'architettura per un solo braccio.

**Enforced in** `scripts/rq5_report.py` (`DESCRIBED_PAIRS`, `COMPARABLE_FILES`) e
`tests/test_rq5_report.py`; i due config di Qwen e il test dei bracci stanno sul
ramo `rq5-qwen` (`8def9c2`, da `4c94951`), da cui girano le run.

## D132. RQ5: Llama e Qwen si rifanno con il tetto dei passi a 60, e Llama con il timeout a 600 secondi

**Data**: 2026-09-28, scelta dell'autore, **dopo aver visto i risultati** di D116 e
di D131. Non è una lettura fissata prima: è una seconda run dei due bracci aperti,
decisa perché le prime misuravano soprattutto quanti item i due modelli perdevano.

**Perché.** Nelle prime run il tetto di 20 passi, che il prompt di generazione
dichiara («Da 1 a 20 passi»), rifiutava come fallimenti 123 e 109 soluzioni di
Qwen su 312 (D131), e con i timeout del server a 120 secondi faceva perdere a Llama
19 e 33 item (D116). GPT-5.2 ne perdeva 1 e 0. La cella primaria di D116 e la
coppia di D131 sono uscite entrambe NON CONFRONTABILI proprio per lo squilibrio dei
fallimenti, e le due letture di sensibilità dicevano cose opposte a seconda di come
si contavano. Il divario che RQ5 chiede è di correttezza, non di formato.

**Che cosa cambia, e solo questo.**

- `PromptedSolutionGenerator` prende `max_steps`, di default 20: ogni config che
  non lo nomina si comporta come prima, e il valore entra nella provenienza.
- I quattro config dei due modelli aperti dichiarano `max_steps: 60`. Il valore
  viene dalla distribuzione delle soluzioni rifiutate di Qwen: 60 ne lascia fuori
  4 su 123 senza retrieval e 1 su 109 con (mediana 28 e 26 passi, 99° percentile
  89 e 56).
- Llama passa a `timeout_s: 600`, come Qwen aveva già (D131).
- **Il prompt non cambia**: il modello riceve la stessa richiesta, e si sposta
  solo il rifiuto.

**Che cosa resta com'era, e perché.** GPT-5.2 e Nemotron restano a 20 passi e non
si rifanno. GPT-5.2 ha toccato il tetto su un item solo, e rifarlo costerebbe una
spesa su una chiave condivisa, per quell'item. Nemotron non sta in nessuna delle
due coppie lette (3 e 10 fallimenti). L'asimmetria è dichiarata: nella coppia
primaria, Llama a 60 contro GPT-5.2 a 20, pesa su un item.

**Da dove girano.** Il ramo `rq5-cap60` parte da `8def9c2` (cioè `4c94951`, il
codice di GPT-5.2, più i config di Qwen) e aggiunge solo il parametro, i config e
i loro test. Llama gira quindi sul codice di GPT-5.2 e non più su `280b786`. Il
report ammette la differenza in `generation/prompted.py` e nei due config di
Llama (`COMPARABLE_FILES`), e stampa comunque i file che differiscono.

**Come si legge.** Con le stesse regole di D116 e di D131, sugli stessi strumenti
e strati; i bracci aperti letti sono quelli a 60. **Le tabelle e il capitolo 9
riportano solo queste run** (scelta dell'autore, lo stesso giorno): le prime
non erano confrontabili, e queste esistono per esserlo. Le prime restano
registrate qui, in D116 e in D131, e la tesi le **nomina** senza tabularle: una
riga fra gli scostamenti del §4.8 e una frase nel capitolo 9 dicono che la
lettura fissata in anticipo è stata fatta a 20 passi, che cosa ha trovato in una
frase, e perché le run sono state rifatte. Tacere il rifacimento lo farebbe
sembrare una ripetizione finché il risultato non tornava; dichiararlo è ciò che
lo rende una correzione del formato.

**Esito** (2026-09-29). Qwen: job 571438 e 571439 (run `4415fe6705a2` senza
retrieval, `a0384ecba434` con); Llama: 571440 e 571441 e i successori 571604 e
571626 (run `0926ad70bc8c`, `921f07e56bd1`); tutti a `699ec4b`, 312 item su 312,
usciti con 0. Item senza punteggio: Qwen 9 e 0 (prima 123 e 109), Llama 15 e 13
(prima 19 e 33), tutti per la lunghezza massima della risposta nel caso di Llama e
per il tetto di 60 in quello di Qwen. Letti da `scripts/rq5_report.py` dopo il
rigiudizio di D136 (report `rq5_report-13e44a52c717`): la cella primaria resta NON
CONFRONTABILE, per un margine piccolo (0,045 contro 0,025 senza retrieval); le due
letture di sensibilità dicono per entrambi gli strumenti che il divario è ampio
(CAS 0,408--0,433) e che gli strati non lo riducono (D del CAS 0,068 ± 0,086 e
0,023 ± 0,084; del giudice −0,058 e −0,066). Qwen contro GPT-5.2: nessun divario per
il giudice (0,037 ± 0,028 senza retrieval), 0,111--0,158 per il CAS, e gli strati
non cambiano nessuna delle due letture. Il capitolo 9 riporta queste run.

**Enforced in** `src/linalg_rag/generation/prompted.py` (`max_steps`),
`scripts/rq5_report.py` (`COMPARABLE_FILES`) e `tests/test_prompted_generator.py`;
i quattro config a 60 e il test dei bracci stanno sul ramo `rq5-cap60`.

## D133. Il giudice conserva la risposta che rifiuta, e le sue astensioni per formato si diagnosticano

**Data**: 2026-09-28, dopo una segnalazione dell'autore, che scorrendo la run di
GPT-5.2 (gal-p012-b) ha visto il giudice astenersi con «a `steps` entry is not an
object».

**Che cosa si è misurato.** Il giudice (Nemotron in ogni braccio di RQ5) rifiuta
una risposta malformata e si astiene su tutto l'esercizio, come vuole il progetto:
un giudizio ricostruito dal parser sarebbe una misura che nessuno ha fatto. Contato
su `results_gal.csv` dei bracci senza retrieval, sugli item con una soluzione:

| braccio | astensioni «not an object» | nel pienamente verificabile |
|---|---|---|
| GPT-5.2 (`57e20dd00ce5`) | 54 su 311 | 29 su 202 |
| Nemotron (`5e46c85d51f0`) | 40 su 309 | 24 su 200 |
| Llama, prima run (`34e994311c83`) | 25 su 293 | 19 su 194 |
| Qwen, run a 60 passi (`4415fe6705a2`) | 22 su 303 | 11 su 197 |

Non dipendono dalla lunghezza della soluzione (passi mediani uguali fra giudicate e
rifiutate) e non sono troncature (gal-p012-b: 804 token di risposta su un limite di
4.096). Non sono nascoste: stanno fuori dall'accuratezza del giudice, e ogni tabella
stampa i decisi accanto al tasso. **Ma nessuna run conservava la risposta**, quindi
non si può dire se sbaglia il modello o se il parser è troppo rigido.

**Che cosa cambia.** `ValidationReport.raw_reply` porta il testo della risposta
quando il giudice si astiene su una risposta ricevuta (malformata, non JSON,
troncata), e `None` altrimenti; `GalResult.judge_raw_reply` lo porta nella riga,
cioè nella checkpoint e in `results_gal.csv`. Nessun giudizio cambia: il parser è
lo stesso.

**La diagnosi.** Un job breve sul cluster, finite le run di D132, rigiudica con
Nemotron a temperatura 0 una ventina delle 54 soluzioni di GPT-5.2 rifiutate e ne
salva le risposte. Non è una misura della tesi. Se sbaglia il modello, resta un
limite dichiarato nel capitolo 6 con la frequenza per braccio; se è il parser, è un
difetto, e correggerlo cambia i numeri del giudice perché i vecchi erano falsi: si
rigiudicano le soluzioni già generate, senza rigenerarle.

La diagnosi si lancia con `scripts/judge_raw_probe.py` dentro `hpc/probe.sbatch`
(Nemotron servito sul nodo, lo stesso comando di `rq5_two_node.sbatch`): costruisce
dal config solo `validator_backend` e `validator`, mai il generatore, e salva ogni
risposta, letta o rifiutata, fuori dal controllo di versione.

**Enforced in** `src/linalg_rag/protocols.py` (`raw_reply`),
`src/linalg_rag/models/llm_judge.py`, `src/linalg_rag/evaluation/gal_harness.py`
(`judge_raw_reply`), `scripts/judge_raw_probe.py`, `tests/test_llm_judge.py`,
`tests/test_gal_harness.py` e `tests/test_judge_raw_probe.py`.

## D134. L'equivalenza fra equazioni si verifica anche con più incognite, quando le equazioni sono proporzionali; con più incognite non refuta mai

**Data**: 2026-09-28, dopo la stessa segnalazione dell'autore di D133 (gal-p012-b,
GPT-5.2: «Dalla prima equazione x−y+z=0 si ricava z=y−x», astenuto come
`unsupported_claim_kind`).

**Che cosa si è misurato.** `equation_equivalence` decideva una sola incognita e
si asteneva su tutto il resto. Sui claim dei bracci di RQ5 senza retrieval era la
prima causa di astensione di GPT-5.2: **241 delle sue 390 astensioni**, contro 51
di Nemotron, 45 di Qwen (run a 60 passi) e 15 di Llama (prima run). Una perdita di
copertura non neutrale fra i modelli che RQ5 confronta.

**La regola nuova, e quella ritirata lo stesso giorno.** Con più incognite, due
equazioni i cui residui differiscono per una costante non nulla hanno le stesse
soluzioni: **si verificano**. Una seconda regola, che **refutava** due equazioni
lineari a coefficienti numerici non proporzionali, è stata scritta e ritirata: sul
run di Nemotron (`5e46c85d51f0`) refutava 25 claim, e quelli letti erano tutti
passi di **sostituzione** (gal-p001-c: `x1 + 2*x2 + 2*x3 = 1` contro `x1 - 6 = 1`,
equivalenti solo usando `x2 = -3 - x3`, che il claim non porta). Refutarli era
refutare passi veri, il peggiore degli esiti; quindi con più incognite tutto ciò
che non è proporzionale **si astiene** (`undecidable`), e un errore di segno in una
riscrittura non viene preso. È il prezzo, dichiarato.

**Perché le run della tesi non si riverificano.** Stimato riverificando i claim
salvati dei quattro bracci di RQ5 senza retrieval con la regola nuova:

| braccio | claim che cambiano | risposta, pienamente verificabile | passi decisi |
|---|---|---|---|
| GPT-5.2 | 240 verificati, 1 astenuto | decisi 95→96, accuratezza 0,968→0,969 | 1.578→1.818 |
| Nemotron | 24 verificati, 27 astenuti | invariata (51, 0,784) | 673→697 |
| Qwen (60 passi) | 25 verificati, 20 astenuti | invariata (84, 0,857) | 1.682→1.707 |
| Llama (prima run) | 9 verificati, 6 astenuti | invariata (63, 0,571) | 1.049→1.058 |

Le cifre che la tesi riporta sulla risposta cambiano di al più un item per
braccio; cresce la copertura dei passi, quasi solo per GPT-5.2. Riverificare solo
alcune run romperebbe la cosa che conta di più, cioè che i bracci confrontati
usano lo stesso strumento; e RQ2 non si può riverificare a posteriori, perché il
ciclo riformalizzava proprio su `unsupported_claim_kind` (D114), quindi con la
regola nuova le sue traiettorie sarebbero state diverse. **Le run della tesi
restano con la regola a una incognita**, per tutti i bracci; la regola nuova vale
per la web app e per ogni run futura, e il capitolo 6 dichiara il limite con la
misura qui sopra.

**Enforced in** `src/linalg_rag/verification/equations.py` e
`tests/test_verification_equations.py`.

## D135. Un simbolo dichiarato con il nome di una parola chiave di Python si legge: `lambda`

**Data**: 2026-09-28, trovato cercando altri difetti dopo D133 e D134.

**Il difetto.** Le foglie dei claim si leggono con la sintassi di Python, dove
`lambda` è una parola chiave; ed è il nome che un modello dà a un autovalore.
Dichiarare `lambda` era lecito (`RESERVED_NAMES` non lo nomina), scriverlo in una
foglia no: `-1 - lambda` non è sintassi, e ogni claim che lo usava si asteneva come
`unparseable`. Sui bracci di RQ5 senza retrieval: 78 claim di Qwen (run a 60
passi), 21 di Llama (prima run), 9 di GPT-5.2, 3 di Nemotron. Un buco della
grammatica, non un difetto del claim.

**La correzione.** `parse_leaf` sostituisce, come parola intera, ogni nome
dichiarato che sia una parola chiave con un alias legato **allo stesso simbolo
dichiarato**: l'espressione conserva il simbolo `lambda`, e nulla a valle cambia.
Un `lambda` non dichiarato resta illeggibile, e un'espressione `lambda` di Python
resta rifiutata dalla lista bianca dei nodi.

**Perché le run della tesi non si riverificano**, per la stessa ragione di D134.
Riverificando i claim salvati: Qwen 68 verificati e 10 astenuti, Llama 7
verificati, 11 astenuti, 2 refutati e 1 errore, GPT-5.2 9 verificati, Nemotron 2
verificati e 1 astenuto. **Nessun braccio cambia sulla risposta finale** nello
strato pienamente verificabile; cresce la copertura dei passi (Qwen da 1.682 a
1.750 passi decisi). Le due refutazioni nuove di Llama sono genuine rispetto al
claim (gal-p090-b: `-lambda + lambda - 1 + 2 = 0` scritto come identità), cioè il
caso già noto di un'equazione formalizzata come identità, che la correzione rende
visibile e non crea.

**Enforced in** `src/linalg_rag/verification/leaves.py` (`_alias_keywords`) e
`tests/test_verification_leaves.py`.

## D136. Il giudice mette da parte i valori sciolti nella lista dei passi, e legge la risposta se i giudizi coprono ogni passo

**Data**: 2026-09-28, esito della diagnosi di D133.

**Che cosa ha trovato la diagnosi.** Job 571794, `scripts/judge_raw_probe.py` a
`d37ee7d` da `repo-rq2`: le prime 20 delle 54 soluzioni di GPT-5.2 rifiutate con «a
`steps` entry is not an object» (`57e20dd00ce5`), rigiudicate da Nemotron a
temperatura 0 con lo stesso config. **Rifiutate di nuovo 20 su 20, e tutte per la
stessa ragione**: la risposta porta un giudizio ben formato per ogni passo, poi,
prima di chiudere la lista, tre voci `"overall_is_sound", true, "rationale"` ---
un'eco delle chiavi che il modello scrive subito dopo, correttamente, fuori dalla
lista. Il difetto è del modello, ma non tocca nessun giudizio: sono tutti lì.

**La regola.** Nella lista `steps` un valore sciolto (testo, booleano, numero,
null) non contiene un giudizio e si mette da parte; la risposta si legge **solo se**
i giudizi che ci sono coprono esattamente i passi della soluzione, uno per passo.
Una lista o un oggetto malformato fra i passi rifiutano ancora tutta la risposta,
come prima. Niente si deduce dalle voci messe da parte. Una risposta letta dopo
averne messe da parte conserva il testo in `raw_reply` (D133), perché la lettura
resti verificabile. Rilette con la regola nuova, le 20 risposte si leggono tutte:
17 con verdetto complessivo «sound», 3 con il verdetto nullo che il modello stesso
ha dato.

**Che cosa resta da fare.** Le run della tesi non conservavano le risposte, quindi
gli item su cui il giudice si era astenuto per questo motivo si recuperano solo
chiedendo di nuovo al giudice, a temperatura 0, quegli item e basta: le soluzioni,
i claim e i verdetti del CAS restano. Nel ciclo di RQ2 il giudice misura da fuori
e non guida nulla (D117), quindi rigiudicare non cambia nessuna traiettoria. Da
decidere con l'autore, con i numeri.

**Il rigiudizio** (scelta dell'autore, 2026-09-29). `scripts/rejudge.py` rilegge
una checkpoint, chiede di nuovo al giudice solo gli item rifiutati con quel motivo
e sostituisce, con `gal_harness.apply_judgement`, i soli campi del giudice: un test
la tiene uguale a giudicare la stessa soluzione da capo, e un altro che il CAS non
si muova. Scrive accanto alla sorgente, mai sopra, `.checkpoint-<hash>.rejudged.<resto>`
con un manifest (digest della sorgente, commit, conteggi). Prima di lanciarlo,
tutte le 42 checkpoint della tesi sono state rilette e riscritte senza chiedere
nulla: le righe escono identiche, salvo tre campi aggiunti dopo quelle run e
vuoti.

RQ1 a valle e RQ3 leggono i file della run, non la checkpoint: `scripts/rejudged_run.py`
li riscrive dalla checkpoint rigiudicata **con le funzioni che li hanno scritti la
prima volta**, in una run nuova, e prima lo prova: ricostruita dalla checkpoint
originale, ognuna delle 21 run (20 celle di RQ1, la run GAL di RQ3) ridà i file che
ha su disco, salvo le colonne aggiunte al codice dopo di lei. Il manifest della run
nuova tiene il commit originale, dove soluzioni e verdetti del CAS sono nati, e
nomina nelle note la run di partenza, la checkpoint e il commit del rigiudizio; la
vecchia va in un cestino, non si cancella.

**Esito del rigiudizio** (2026-09-29). Job 631443 da `repo-rq2` a `1650a14`, 45
minuti, 36 checkpoint (più due copie identiche delle checkpoint di Nemotron in RQ5):
astensioni per il difetto di formato da 1.455 a 1. Prima di sostituire, ogni coppia
originale/rigiudicata è stata confrontata: stessi item nello stesso ordine, claim,
verdetti e conteggi del CAS identici riga per riga, e cambiati solo i giudizi
prima rifiutati; 38 su 38. Le 22 run che RQ1 e RQ3 leggono dai propri file sono
state ricostruite (la prova sull'originale passata ogni volta) e le vecchie
spostate in un cestino, con i report superati. **Nessun verdetto cambia**:
RQ2 resta senza differenze rilevabili nei tre confronti (−0,001, +0,028, +0,027;
report `rq2_report-220c08e02b51`); RQ4 resta NON COMPETITIVO (−0,127 contro −0,098,
report `rq4_report-c10d56ea2c73`) e senza effetto di posizione; RQ1 a valle non
ordina i bracci (giudice 0,769--0,858, senza retrieval 0,822); in RQ3 le soluzioni
refutate dal CAS e giudicate corrette passano da 49 a 55 nello strato pienamente
verificabile. La diagnosi di RQ4 (`rq4_discordant.py`) rifatta sui dati rigiudicati
non esclude più la lunghezza in ogni fascia: fra le soluzioni di nove passi o più
contesto lungo e RAG sono pari, e il capitolo 9 lo dice. Tabelle, capitoli 5--9 e
11 e abstract riletti con queste cifre.

**U-MATH resta fuori** (registrato il 2026-10-27). La run `rq3_umath_final/3a3e695b3767`
salva i risultati in un formato che non è né quello del set del corso né quello di
RQ2, e `scripts/rejudge.py` lo rifiuta per nome invece di provare a leggerlo. Il
difetto vi tocca 3 giudizi su 150 (`results_umath.csv`, motivo «`steps` entry is
not an object»): scrivere un lettore apposta, con i suoi test e un job sul cluster,
non valeva tre giudizi. Restano indecisi, e il capitolo 5 lo dice.

**Enforced in** `src/linalg_rag/models/llm_judge.py` (`_parse_reply`, `_STRAY`),
`src/linalg_rag/evaluation/gal_harness.py` (`apply_judgement`),
`scripts/rejudge.py`, `scripts/rejudged_run.py`, `tests/test_llm_judge.py`,
`tests/test_gal_harness.py`, `tests/test_rejudge.py` e `tests/test_rejudged_run.py`.

## D137. La variabilità fra due run si misura una volta, ripetendo il braccio di Nemotron senza retrieval

**Il problema.** Ogni braccio della tesi è girato una volta sola, e i capitoli 6, 8
e 9 lo dichiaravano come minaccia senza un numero. Il capitolo 6 diceva anche che
la temperatura zero rende le run riproducibili, e il capitolo 4 che a temperatura
zero più campioni restituiscono la stessa soluzione. Nessuna delle due frasi era
mai stata controllata.

**La scelta** (dell'autore, 2026-09-28). Si ripete un braccio, uno solo: RQ5,
Nemotron senza retrieval (`rq5_nemotron_no_retrieval`). È la configurazione
senza retrieval di RQ3 e del controllo di RQ4, sul generatore di tutta la tesi,
e costa solo tempo di cluster. La ripetizione è il ramo `rq5-repeat`: `62e01c5`
è `f958b24`, il commit delle run di RQ5, più un `experiment_id` nuovo
(`rq5_nemotron_no_retrieval_repeat`); `58290ea` porta lo script del job sulle
cartelle del progetto HPC 437. Il codice che produce soluzioni, claim e verdetti è
quello della run originale. Run `33d27fd1ef86`, job 779387, due ore. Poi è stata
rigiudicata come le altre (D136): job 780069 a `3fe0712`, 37 giudizi chiesti di
nuovo, 36 letti, 1 ancora rifiutato. La run originale ne aveva 40, 37 e 3.

**Esito** (`scripts/run_variability.py`, run `run_variability/7586c03ac0df`).
Sui 305 item risolti in entrambe le run, la soluzione è identica parola per
parola in 25, e il primo passo coincide in 163: a temperatura zero il modello
servito non si ripete.

I tassi si muovono poco. Strato pienamente verificabile:
- giudice: 0,837 (159/190) contro 0,845 (158/187);
- CAS: 0,784 (40/51) contro 0,735 (36/49).

I verdetti sui singoli item invece cambiano:
- dei 175 item decisi dal giudice in entrambe, 23 cambiano verdetto, 12 in un
  verso e 11 nell'altro (McNemar esatto p = 1,00);
- dei 34 decisi dal CAS in entrambe, 4 cambiano (3 e 1).

**Cosa ne segue.**
- La differenza fra il CAS del ciclo e quello del controllo in RQ2, 0,053, ha
  l'ordine di grandezza della differenza fra due run dello stesso braccio, 0,049.
- Il divario di RQ4 (−0,127) e quelli di RQ5 (0,408–0,433) sono di un altro
  ordine.

È una ripetizione di un braccio, non una distribuzione: dice di quanto si muove
un tasso fra due estrazioni di una configurazione, non l'ampiezza di ogni cifra.

**Correzioni.** Le due frasi del problema erano false e sono state riscritte. Il
capitolo 6 ora dice che la temperatura zero non rende le run riproducibili. Il
capitolo 4 argomenta contro Self-Consistency con la decodifica greedy (due
soluzioni possono differire, ma non perché campionate), non con soluzioni
identiche. Le minacce dei capitoli 6, 8 e 9 riportano i numeri, con marcatori che
nominano lo script e la run.

**Enforced in** `scripts/run_variability.py` e `tests/test_run_variability.py`.

## D138. RQ2 si ripete sui due generatori aperti, Llama-3.3-70B e Qwen3-235B-A22B: ciclo contro controllo, con il criterio di D121 fissato prima delle run

**Perché, e quando** (scelta dell'autore, 2026-10-02). Il ciclo verifica-e-rigenera
è girato solo con Nemotron (D117, D120, D121), che è già un generatore forte. RQ5
chiede se grounding e verifica compensano il divario fra modelli, ma nella pipeline
fissa la verifica rileva e non corregge (D111). Il caso in cui la verifica potrebbe
correggere, cioè il ciclo, non era mai stato provato su un modello debole. La
decisione è presa **dopo** aver letto RQ2 e RQ5, e la tesi la riporta come
deviazione dal piano, come il re-run con il tetto a 60 (D132). Il criterio qui sotto
è scritto prima che giri qualsiasi braccio.

**I bracci.** Per ognuno dei due modelli due run, sul ramo `rq2-open`:
- il **controllo**: la pipeline fissa di RQ2, `control.yaml`, nella cella di D100;
- il **ciclo** che verifica ogni passo di ogni passata: `config.yaml`, tetti 3
  rigenerazioni e 3 ricerche per passata (D117).

I file sono `experiments/rq2_open/{small_open,qwen3}_{control,loop}.yaml` e
differiscono da quelli di Nemotron solo nel generatore (che è anche l'agente) e in
`max_steps: 60` (D132). Il giudice resta Nemotron (D111). Il ramo parte da
`d55f5a8`, il commit dei bracci di Nemotron in RQ2, e aggiunge solo:
- il parametro `max_steps` nel generatore, come su `stable`;
- le quattro configurazioni e il loro test;
- il modo `agentic` di `hpc/rq5_two_node.sbatch`.

Il verificatore è quindi quello di tutte le run della tesi, senza D134 e D135.
Il terzo braccio di RQ2, in cui l'agente sceglie cosa verificare, non si ripete.
GPT-5.2 nel ciclo non si fa, perché costa (circa 25--30 dollari), quindi il divario
"con il ciclo" rispetto al modello commerciale non è misurato.

**Il verdetto, uno per modello**, nella cella di D121:
- **strumento:** il giudice, sullo strato pienamente verificabile, sugli item
  valutati da entrambi i bracci, al tentativo restituito;
- **confronto:** ciclo contro controllo;
- **soglia:** una differenza conta solo oltre due errori standard binomiali
  combinati; altrimenti "nessuna differenza rilevabile";
- **nessun verdetto** se i tassi di fallimento differiscono oltre due errori
  standard (la guardia di D115), se i due bracci nominano commit diversi, o se un
  braccio manca.

Accanto al verdetto, e senza verdetto:
- il CAS, che è il segnale del ciclo (D114);
- il McNemar esatto sulla stessa cella (`scripts/paired_tests.py`);
- la curva lungo il tetto;
- i costi.

**Senza verdetto, descritto:** l'effetto del ciclo sui tre generatori messi in fila
(Nemotron da RQ2, allo stesso commit di partenza). Va letto sapendo che due run
dello stesso braccio differiscono di circa un punto sul giudice e di circa cinque
sul CAS (D137).

**La sonda.** Prima delle run, tre item per modello in modo sonda. Serve a vedere
che tutto gira e quanto costa un item; non stampa correttezza e non sposta i tetti,
che restano quelli di Nemotron, così il disegno resta identico.

**Esito** (2026-10-03; report `results/rq2_open_report/54f7bc09fa8b`, da
`scripts/rq2_open_report.py`). Le quattro run sono al commit `c9e4ad6`, con albero
pulito e 312 item:
- ciclo di Llama `af5a68ff8efd`, controllo di Llama `43f09c72cdb4`;
- ciclo di Qwen `a10b77a9b271`, controllo di Qwen `e5e8e4e2cd74`.

Sono state rigiudicate come le altre (D136). Il report, letto sulle run di Nemotron,
ridà esattamente le cifre di RQ2.

Giudice, strato pienamente verificabile, 312 item in comune:
- **Llama-3.3-70B:** ciclo 0,230 (38/165), controllo 0,228 (38/167). Differenza
  +0,003, soglia ±0,092: **nessuna differenza rilevabile**. McNemar 20 contro 19,
  p = 1,00.
- **Qwen3-235B-A22B:** ciclo 0,883 (173/196), controllo 0,915 (173/189). Differenza
  −0,033, soglia ±0,061: **nessuna differenza rilevabile**. McNemar 14 contro 19,
  p = 0,49.

La guardia sui fallimenti non è scattata: non valutati 27 contro 20 per Llama, 4
contro 7 per Qwen.

**Il CAS, senza verdetto**, sale con il ciclo, come con Nemotron:
- Llama: 0,662 (45/68) contro 0,557 (39/70);
- Qwen: 0,934 (71/76) contro 0,788 (67/85).

**Lungo il tetto** il giudice scende e il CAS sale:
- Llama: giudice da 0,268 a 0,230, CAS da 0,554 a 0,662 fra il primo tentativo e il
  terzo rigenerato;
- Qwen: giudice da 0,918 a 0,883, CAS da 0,789 a 0,934.

**Costo del ciclo**, in rapporto delle mediane:
- Llama: circa 2,4 volte sia i token sia il tempo, e 119 item su 312 si fermano al
  tetto;
- Qwen: circa 1,3 volte, 46 item al tetto.

**Lettura.** Il risultato di RQ2 vale per tre generatori di forza molto diversa: il
ciclo alza la lettura del suo stesso segnale e non quella del giudice. Sul modello
debole, il caso in cui la verifica avrebbe dovuto correggere di più, non compensa
niente e costa di più. Le differenze del CAS superano quella fra due run dello stesso
braccio (D137), ma restano senza verdetto, come prevede il disegno (D114).

**Due incidenti, nessuno nei dati.**
- Il primo job del controllo di Llama si è fermato prima di valutare: la copia del
  file delle riformulazioni portata sul cluster copriva solo i 287 item giudicati. La
  versione da 312, la stessa usata dal controllo di Nemotron in RQ2, era nella copia
  del vecchio progetto. Le 287 query comuni sono identiche.
- Il primo rigiudizio si è fermato su un `step_index` negativo nella risposta del
  giudice, che sollevava un errore invece di astenersi. Corretto in `472cc2d`, e il
  rigiudizio è stato rifatto.

**Enforced in** `experiments/rq2_open/small_open_loop.yaml`,
`experiments/rq2_open/small_open_control.yaml`, `experiments/rq2_open/qwen3_loop.yaml`,
`experiments/rq2_open/qwen3_control.yaml`, `tests/test_rq2_open_arms.py`,
`scripts/rq2_open_report.py` e `tests/test_rq2_open_report.py`.

## D139. Un controllo senza modello sulle asserzioni: un numero che il passo non ha scritto. Misurato a posteriori, non adottato

**Data**: 2026-10-04, su richiesta dell'autore. Un'analisi su una run chiusa, non una
modifica del sistema: nessun verdetto cambia (D85).

**Perché.** La codifica a mano (D103) trova che sui casi difficili una refutazione è
più spesso una formalizzazione storta che un errore del modello, e due revisioni del
prompt (D106, D107) hanno spostato i tipi vicini. L'alternativa è controllare
l'asserzione contro il testo invece di riscrivere il prompt.

**La regola, fissata prima di guardare un esito.** Un'asserzione è *non ancorata* se
porta un numero che non compare né nell'enunciato dell'esercizio né nei passi scritti
fino al suo. Applicata prima del CAS, la manderebbe ad ABSTAINED.

**Esito**, sulla run del set del corso `996eef25eaf4`
(`scripts/rq3_grounding_check.py`):
- sulle 37 refutazioni codificate a mano prende 5 formalizzazioni storte su 29 e
  **nessuno dei 7 errori veri**, più l'unica indecisa;
- sulla run intera prende 19 refutazioni su 114 nello strato pienamente verificabile e
  5 su 75 in quello parzialmente verificabile, ma toglierebbe anche 18 certificazioni su
  352 e 2 su 163.

**Lettura.** Il segnale va nella direzione giusta, perché non nasconde errori veri, ma
è debole: lascia passare quattro formalizzazioni storte su cinque e costa
certificazioni. Molte delle asserzioni prese portano un numero di struttura, come la
dimensione dello spazio ambiente, che il passo non scrive perché sta nella notazione.
Escluderlo sarebbe una regola scelta dopo aver visto i casi, e andrebbe misurata su
asserzioni nuove. Non entra nel sistema né nella tesi.

**Seconda prova: formalizzazioni indipendenti dello stesso passo** (2026-10-04, regole
scritte e messe in git prima che il job producesse un campione). L'autore vuole
nessun falso positivo in più, anche a costo di astenersi di più, e insieme più
certificazioni. `scripts/rq3_reformalise.py` rifà la sola fase B sui passi della run,
due volte (B e C), con il prompt v17 della run, temperatura 0,7 e un seme per
campione; a 0 una seconda richiesta ripeterebbe la prima. Due formalizzazioni
*concordano* se hanno lo stesso tipo e lo stesso esito deciso.
- **Regola P**: un verdetto della run resta solo se B o C concorda; altrimenti
  diventa un'astensione. Toglie verdetti, non ne aggiunge.
- **Regola G**: un passo senza esito deciso nella run diventa verificato se B e C
  sono verificate e dello stesso tipo. Mai refutato: quelli si contano a parte.

Si misura con `scripts/rq3_agreement_check.py`: sulle refutazioni codificate, quante
formalizzazioni storte P toglie e quanti errori veri perde; sulla run, i verdetti
prima e dopo P e le certificazioni di G, per strato.

**Esito della seconda prova** (job 783935, 2026-10-04, commit `1a48020` pulito, 309
item, 618 riformalizzazioni, nessun item fallito; uscite in
`results/rq3_reformalise/996eef25eaf4`). Le due riformalizzazioni non si somigliano:
B produce 744 asserzioni, C 1.174, la run 1.081. B lascia senza asserzione 38 item
che C formalizza, senza timeout né errori: a temperatura 0,7 la scelta di
formalizzare un passo oscilla molto.
- **Regola P, come fissata.** Sulle refutazioni codificate toglie 16 formalizzazioni
  storte su 29, ma perde **2 errori veri su 7**. Toglie anche l'unica certificazione
  codificata falsa. Sulla run toglie 61 certificazioni su 352 nello strato pienamente
  verificabile e 29 su 163 in quello parziale, e 29 refutazioni su 114 e 18 su 75.
  Quasi sempre lo fa perché B o C tacciono: fra le certificazioni tolte, 53 non hanno
  nessuna asserzione né in B né in C, e solo 9 sono contraddette dallo stesso tipo.
  Perde errori veri e certificazioni, quindi va contro tutte e due le richieste
  dell'autore. **Non adottata.**
- **Regola G, come fissata.** Aggiunge 24 certificazioni nello strato pienamente
  verificabile e 11 in quello parziale, su passi che la run non decideva. Nessuna è
  codificata: finché una persona non le legge, non si sa quante dicano ciò che il
  passo dice. 4 passi che B e C refutano insieme sono contati a parte.
- **Una variante pensata dopo aver visto i dati, e dichiarata tale.** Si toglie un
  verdetto solo se B o C formalizzano lo stesso tipo con l'esito opposto: il silenzio
  non conta. Toglie 2 formalizzazioni storte su 29 e nessun errore vero, e tocca 11
  certificazioni e 7 refutazioni nello strato pienamente verificabile, 8 e 4 in quello
  parziale. Sicura ma quasi inerte; andrebbe comunque misurata su dati nuovi.

**Lettura.** Due formalizzazioni campionate non bastano a riconoscere quella storta:
il loro disaccordo è dominato da quando il modello rinuncia, non da cosa afferma.
Quello che resta utile è G, se le sue certificazioni reggono a una lettura umana.
Nulla di questa prova entra nel sistema o nella tesi.

**Enforced in** `scripts/rq3_grounding_check.py`, `tests/test_rq3_grounding_check.py`,
`scripts/rq3_reformalise.py`, `scripts/rq3_agreement_check.py` e
`tests/test_rq3_agreement_check.py`.

## D140. L'angolo cieco del CAS ha casi nella run del set del corso: il capitolo 6 diceva che non ne aveva

**Data**: 2026-10-06, rileggendo il capitolo 6. D73 aveva cercato, sulla run
`d86d308d7a69`, un passo certificato dal CAS che il giudice bocciava, e non l'aveva
trovato. Il capitolo lo ripeteva per la run che oggi cita, `996eef25eaf4`, che è la
stessa run con il giudice richiesto su una parte degli item (D136). Con i verdetti
nuovi il conto cambia.

**Il conto.** Nello strato pienamente verificabile, fra le soluzioni con la
derivazione verificata o astenuta e il giudice che dice «non corretta», cinque passi
bocciati dal giudice portano un'asserzione che il CAS ha verificato. Letti uno per uno:
- `gal-p025-a`, passo 1: il sistema di V^⊥ è scritto con il prodotto scalare standard,
  mentre il problema ne definisce un altro (2u1v1 + u2v2 + 2u3v3). Il CAS certifica la
  soluzione, giusta, di un sistema sbagliato. Il giudice ha ragione.
- `gal-p038-a`, passi 1 e 2: rango 3 e nullità 0 sono giusti per la matrice del
  passo 0, ma quella matrice è sbagliata (la matrice vera di f ha rango 2), e il passo
  0 non aveva prodotto asserzioni. Il giudice ha ragione.
- `gal-p090-b`, passi 1 e 3: il determinante è davvero −1−λ, come certifica il CAS. Il
  giudice lo calcola −1 e boccia i due passi. Il giudice ha torto.

**Che cosa ne segue.** Tre casi veri dell'angolo cieco: un'asserzione vera degli
oggetti che il passo nomina, dentro una derivazione che non regge. Pochi, ma ci sono,
e il capitolo 6 ora lo dice. È l'argomento per cui un'asserzione certificata non è
una derivazione certificata.

**Enforced in** nothing: è un conteggio sulla run, rifatto a mano su cinque passi.


## D141. La valutazione con utenti reali non si fa

**Data**: 2026-10-14, decisione dei relatori comunicata dall'autore: il tempo che
resta prima della consegna non basta per una prova con gli studenti.

**Che cosa cambia.** Tolti i tre `\todo` che la tenevano aperta (capitoli 4, 10 e
11) e la frase dei limiti del capitolo 11 che la ripeteva. In un primo momento la
deviazione era rimasta come riga della tabella del §4.8, perché i capitoli 1 e 2 la
annunciano e sono congelati. Lo stesso giorno l'autore ha deciso di togliere
l'annuncio anche dai capitoli 1 e 2 (sei frasi, solo dove nominavano gli utenti
reali), perché la verifica non avviene; a quel punto la riga del §4.8 non serviva più
ed è stata tolta, con la frase che diceva che i due capitoli non vengono rivisti.
Per scelta dell'autore la tesi non ne parla più in nessun punto, nemmeno come
deviazione: è come se non fosse mai stata prevista. La web app resta com'è, ma
nessuna misura della tesi la usa con degli studenti.

**Enforced in** nothing: dichiarata così in `tests/test_decisions_consistency.py`
(`_ENFORCED_NOWHERE`), perché la tesi non la nomina.

## D142. L'aderenza al metodo del corso: la soluzione usa il metodo della soluzione del libro? Con e senza retrieval, giudice Qwen3.6

**Data**: 2026-10-21, scelta dell'autore dopo l'incontro con il relatore, **prima di
qualunque esito**. Firmata dall'autore il 2026-10-22, prima di ogni run e prima della
sua codifica di validazione.

**Il problema.** Sulla correttezza il senza retrieval non è peggiore del retrieval, e
nelle cifre mostrate al relatore sta sopra (RQ4: validatore 0,836 contro 0,789;
Nemotron in RQ5: CAS 0,784 contro 0,674). Nessuna di queste differenze si separa dal
rumore (D115, D137). Il relatore ha chiesto se il retrieval si giustifica con
l'aderenza al corso. Il capitolo 10 misura l'allineamento solo sul controllo di RQ2 e
sul ciclo, entrambi con retrieval: il senza retrieval non è mai stato misurato.

**Che cosa si misura.** Lo scaffolding del corso, inteso come **il metodo** con cui
il libro risolve l'esercizio. Per ogni item del set del corso che ha una soluzione
del libro, la domanda è una: la soluzione generata usa lo stesso metodo della
soluzione svolta dalla docente? Le altre misure del capitolo 10 non si rifanno, e
nessuna se ne aggiunge: la terminologia è stata considerata e lasciata fuori, perché
richiedeva una lista di sinonimi scritta a mano.

**Su quali soluzioni.** Nessuna generazione nuova; si leggono i checkpoint di RQ5.
* **Coppia primaria: Nemotron-3-Super**, `rq5_nemotron_no_retrieval` contro
  `rq5_nemotron_retrieval`, allo stesso commit `f958b24`. Sono i numeri che il
  relatore ha visto.
* **Replica: Llama-3.3-70B**, `rq5_small_open_no_retrieval` contro
  `rq5_small_open_retrieval`. Non Qwen3-235B, che è della stessa famiglia del
  giudice.
* **Item:** quelli con soluzione del libro e con una soluzione in tutti e quattro i
  bracci, così le due coppie si leggono sugli stessi item: 269. Si legge la
  soluzione come il sistema la restituisce.

**Il giudice.** Qwen3.6-35B-A3B, indicato dal relatore come modello forte, alla
revisione `995ad96eacd98c81ed38be0c5b274b04031597b0`, servito sul cluster con il
ragionamento acceso e a temperatura 0. Non ha scritto nessuna delle soluzioni che
giudica. Riceve il problema, la soluzione del libro e i passi generati, **senza
sapere da quale braccio vengono**, e risponde in JSON: il metodo del libro, il
metodo della soluzione, e un verdetto fra `same`, `different` e `not_comparable`.
Una risposta malformata si ritenta una volta, poi l'item resta senza esito, fuori
da ogni tasso. **Ripiego:** se Qwen3.6 non si riesce a servire, giudica
Nemotron-3-Super, e la tesi lo dice. Quando scatta lo decide l'autore, e si scrive
qui prima che giri qualunque run (la data del 2026-10-23 fissata il 21 è stata tolta
il 22, perché la VPN fuori uso blocca qualunque giudice, non solo Qwen3.6).

**Lo stesso giudice da un fornitore, non dal cluster** (2026-10-24, scelta
dell'autore, prima di qualunque run). Dal 2026-10-22 l'account dell'autore non entra
nella VPN di Ateneo (AADSTS50105: non assegnato all'applicazione FortiGate SSL VPN),
e senza VPN non si raggiunge il cluster. Il ripiego su Nemotron non risolverebbe,
perché anche Nemotron sta sul cluster. Il giudice resta Qwen3.6-35B-A3B, con lo
stesso prompt, il ragionamento acceso e la temperatura 0, ma lo serve DeepInfra
attraverso OpenRouter (`qwen/qwen3.6-35b-a3b`, `provider.order: [DeepInfra]`,
`allow_fallbacks: false`, `quantizations: [fp8]`), con la chiave usata per RQ5
(D126). Tre scostamenti, da dichiarare nella tesi:
* **la precisione è FP8, non BF16**: nessun fornitore serve il modello in BF16;
* **la revisione non si fissa**: un servizio ospitato espone il modello per nome. Ogni
  chiamata registra nel checkpoint il modello e il fornitore che hanno risposto, e i
  token;
* **i testi escono verso un fornitore esterno**: gli enunciati e le soluzioni svolte
  del libro, oltre ai passi generati. La D108 lo aveva ammesso per gli enunciati, e
  l'autore lo estende alle soluzioni.
**Tetto di spesa: 20 $** (`--budget-usd 20`, ai prezzi pubblicati di 0,10 $ e 0,95 $
per milione di token), che vale anche fra due avvii. Prima una prova su 5 soluzioni,
che non viene riportata e serve solo a misurare il costo per soluzione.

**La misura e il test.** Per braccio, la quota di `same` sugli item confrontabili.
Per coppia, un McNemar esatto appaiato sugli item confrontabili in entrambi i
bracci: `same` solo con retrieval contro `same` solo senza. **Ipotesi: con il
retrieval la quota sale.** Il verdetto si legge sulla coppia di Nemotron, a
p < 0,05; Llama è descrittiva. Il risultato si riporta qualunque sia, anche nullo
o contrario.

**La validazione, alla cieca.** Venti item sorteggiati con seme 20261021 fra i 269,
nei due bracci di Nemotron: quaranta giudizi mescolati, senza il braccio. L'autore li codifica sulla stessa domanda **prima di aprire qualunque
uscita del giudice**. Si riportano l'accordo e il kappa di Cohen su `same` contro
non-`same`, con il numero di casi.

**L'incrocio con la correttezza, descrittivo** (aggiunto dall'autore il 2026-10-22,
prima di ogni run). Il capitolo 11 dice che la forma forte della tesi --- soluzioni
ugualmente corrette che differiscono nell'allineamento --- non è sostenuta, perché le
due misure non sono mai state incrociate soluzione per soluzione. Qui si incrociano.
Per ogni soluzione si prende il giudizio del validatore sull'intera soluzione
(`judge_sound` nel checkpoint della run) e il verdetto sul metodo, **per strato**,
perché la correttezza non si aggrega fra strati (D1). Due letture, per coppia e per
strato:
* per braccio, la tabella due per due: validatore sound / unsound contro metodo
  `same` / `different`;
* fra gli item giudicati sound in entrambi i bracci e confrontabili in entrambi,
  quanti hanno un verdetto sul metodo diverso fra i due bracci.
Le soluzioni senza giudizio del validatore o senza verdetto confrontabile restano
fuori e si contano. **Nessun test e nessun verdetto**: è una descrizione.

**Il prompt del giudice, allineato al criterio dell'autore** (2026-10-22, dopo la
codifica di validazione dell'autore e **prima di qualunque uscita del giudice**). Il
prompt scritto il 21 dava «Laplace contro Sarrus» come esempio di metodi diversi,
mentre l'autore, codificando, ha contato come stesso metodo una strategia che cambia
solo un dettaglio tecnico: con quel prompt il kappa avrebbe misurato due definizioni
della stessa parola, come la fondatezza in D129. L'esempio è stato **tolto**, e il
giudice riceve le regole dell'autore:
* *same*: stessa strategia risolutiva, anche se cambia un dettaglio tecnico (la
  regola con cui si calcola lo stesso determinante, il modo di scrivere lo stesso
  sistema, retta o piano); gli errori di calcolo non cambiano il metodo;
* *different*: un'altra strategia (un altro teorema, costruzione o algoritmo, o un
  calcolo diretto dove il libro deduce dal punto precedente, o il contrario);
* *not_comparable*: la soluzione risponde a un'altra domanda;
* con più parti, è *different* se una parte qualsiasi usa un'altra strategia;
* si giudicano solo i passi che rispondono alla domanda: quelli che rifanno un
  punto precedente o non servono non cambiano il metodo.
**Queste regole vengono dalla lettura degli item della validazione**, anche se il
prompt non ne riporta gli esempi (fascio di piani, Grassmann, controesempio, che
l'autore ha tratto da quegli item, restano fuori). L'accordo con l'autore si legge
quindi con questa nota accanto, e la tesi la riporta.

**Quattro item al limite, dichiarati prima della run.** Sono item della
validazione su cui la regola da sola non decide con sicurezza, perché il confine fra
metodo diverso e domanda diversa non è netto quando la soluzione legge male il
testo. M0013 e M0033: componenti calcolate rispetto alla base sbagliata, codificati
*different*, leggibili anche *not_comparable*. M0002: la soluzione conclude per
errore che la conica è degenere e non cerca la traslazione, codificato *different*,
vicino a *not_comparable*. M0001: *same* solo per la regola sui passi in più. **Non si
escludono dal kappa**: l'analisi dei disaccordi dirà se il giudice sbaglia proprio
lì. I codici sono quelli della scheda di validazione (seme 20261021).

**Esito** (2026-10-24; giudice via OpenRouter, run `method_adherence-c97fca358231`,
1.076 soluzioni giudicate, 1.073 con una risposta valida, 1.082 chiamate, tutte da
DeepInfra, 2,21 $).
* **Nemotron, il verdetto:** stesso metodo del libro in 126 soluzioni confrontabili su
  264 senza retrieval (0,477) e in 133 su 260 con retrieval (0,512). Sugli item
  confrontabili in entrambe le configurazioni, 256, il metodo del libro compare solo
  con retrieval in 35 item e solo senza in 27: McNemar p = 0,374. **Nessuna
  differenza rilevabile.**
* **Llama-3.3-70B, la replica senza verdetto:** 94 su 265 senza retrieval (0,355), 131
  su 263 con retrieval (0,498); 61 item contro 25, p = 0,0001. Sul generatore più
  debole il retrieval porta il metodo del libro.
* **La validazione:** il giudice e l'autore sono d'accordo su 36 delle 40 soluzioni
  (0,900), con kappa 0,775; «same» lo dicono l'autore 15 volte e il giudice 11.
* **L'incrocio con la correttezza, descrittivo:** fra gli item che il validatore
  giudica corretti in entrambe le configurazioni di Nemotron, il metodo cambia da una
  configurazione all'altra in 24 su 108 nello strato pienamente verificabile, in 13
  su 50 nel parzialmente verificabile e in 0 su 6 nel non verificabile.
* **La direzione di quei cambi**, aggiunta il 2026-10-24 **dopo aver letto l'esito**,
  come scomposizione descrittiva dell'incrocio: con il retrieval il metodo va verso
  quello del libro in 13 e 8 casi, e se ne allontana in 11 e 5. È una descrizione
  senza test, e la tesi la presenta così.

**Un limite noto prima.** Le soluzioni svolte del libro non sono nell'indice (D45):
il retrieval non porta mai la soluzione della docente, solo la teoria e gli
esercizi senza soluzione. Se il metodo del libro arriva, arriva da lì.

**Enforced in** `scripts/method_sheet.py`, `scripts/method_judge.py`,
`scripts/method_result.py`, `scripts/method_page.py` (la pagina per la codifica di
validazione, cieca come la scheda), `scripts/make_tables.py` (`method_tables`, le
cinque tabelle, con il nome del giudice letto dalla run), `hpc/codifica_automatica.sbatch`
(`MODE=metodo`) e i loro test.

## D143. I capitoli 1 e 2 dicono ciò che è stato fatto, e la tabella degli scostamenti (§4.8) non c'è più

**Data**: 2026-10-26, su indicazione del relatore («la tesi deve essere coerente e
autoconsistente: aggiorna quindi anche i capitoli 1 e 2 affinché rispecchino il lavoro
effettivamente svolto»). Il relatore lasciava la possibilità di tenere in §4.8 una
breve discussione delle variazioni; l'autore ha scelto di toglierla del tutto.

**Che cosa cambia.** I capitoli 1 e 2 non sono più congelati. Ogni riga della tabella
del §4.8 è diventata una correzione nel punto del capitolo 1 o 2 che affermava
altro: le strategie di chunking lette dal markup; l'agente che decide il retrieval e,
in un braccio, quali passi verificare, con la rigenerazione per regola dichiarata;
RQ2 sulle soluzioni errate e non sulle risposte finali; RQ3 su quanta parte di una
soluzione rientra nella portata del CAS; il confronto dei due validatori con le
refutazioni codificate a mano e il sottocampione della docente; il corpus fatto dei
due libri e il set del corso senza domande a scelta multipla; il corpus che entra
nelle finestre più lunghe solo senza soluzioni svolte; il verificatore che controlla
gli oggetti del problema e non il testo recuperato; Chain-of-Thought come formato
della generazione e non come configurazione confrontata; nessun confronto con cifre
pubblicate; un modello commerciale «con la stessa architettura»; nessun controllo
numerico su valori campionati; il CAS riportato accanto al giudice, con il verdetto
fissato per domanda nel capitolo 4; nessuna concentrazione del budget su determinanti
e autovalori; il comportamento secondo l'intento di KITE lasciato al lavoro futuro;
fondatezza per passi con RAGAS, checklist e rubrica dai due libri, metriche di
allineamento e griglia didattica misurate da strumenti automatici validati su una
codifica a mano, confronto con la baseline qualitativo, nessuna metrica di
allineamento nella configurazione a contesto lungo.

Le frasi dei capitoli successivi che raccontavano «il capitolo 1 prevedeva…» sono
state riscritte o tolte (capitoli 3, 4, 6, 8, 10 e 11). Le note sul modello
commerciale (servizio di instradamento, versione datata, nessun ripiego, livello
economico, temperatura) sono passate dalla riga della tabella al §4.6, dove le due
differenze di RQ5 sono già discusse.

**La figura del capitolo 2.** `docs/figures/fig_agentic.pdf` non aveva sorgente nel
repository e il suo disegno portava «symbolic + numeric» e il validatore LLM fra gli
strumenti dell'agente. Rifatta lo stesso giorno in TikZ
(`docs/figures/src/fig_agentic.tex`, stesso linguaggio visivo di `fig_rq2_loop`):
verificatore solo simbolico, validatore fuori dal ciclo, risposta = ultimo
tentativo.

**Enforced in** nothing: dichiarata così in `tests/test_decisions_consistency.py`
(`_ENFORCED_NOWHERE`), perché è una decisione sul testo della tesi.

## D144. Le domande di ricerca si leggono sulle tre dimensioni: allineamento e didattica misurati anche sulle run di RQ1, RQ4 e RQ5

**Data**: 2026-10-29. **Firmata dall'autore il 2026-10-29**, prima di qualunque run e
prima di leggere qualunque esito delle misure nuove.

**Il problema.** Il relatore (mail del 2026-10-28) osserva che le cinque domande
misurano l'affidabilità, mentre l'introduzione promette tre dimensioni: allineamento
e didattica non hanno una domanda, e il capitolo 10 le tratta come misure
trasversali. Chiede di declinare le domande esistenti sulle tre dimensioni,
applicando le metriche del capitolo 10 alle run di RQ1, RQ2, RQ4 e RQ5 sullo stesso
campione, senza nuove generazioni. RQ3 resta com'è. L'alternativa che indica, cioè
dichiarare l'affidabilità oggetto della tesi e le altre due dimensioni descrittive,
non si sceglie: svuoterebbe la tesi centrale dell'indipendenza delle tre dimensioni.

**Su quali soluzioni.** Nessuna generazione nuova. Si leggono i checkpoint già
rigiudicati, e di ognuno la soluzione come il sistema la restituisce.
* **Campione: il set intero**, non i 30 item di D123. Quel campione era pensato per
  la codifica a mano; le misure sono automatiche, e su 30 item un confronto vede solo
  differenze molto grandi. Per ogni configurazione si leggono tutti gli item che
  hanno una soluzione (fra 271 e 312, verificato il 2026-10-29); un confronto si
  legge sugli item che entrambi i lati hanno risolto. Una generazione fallita resta
  fuori dal tasso e si conta.
* **RQ2 si rimisura sul set intero** con le stesse misure, perché le quattro domande
  si leggano sulla stessa base. Le cifre del capitolo 10 sul campione di 30 restano
  dove servono a validare gli strumenti.
* **RQ1:** i quattro bracci di chunking nella cella del capitolo 10 e di RQ5
  (budget 2.048, k=20, tetto di 28.000 caratteri, query riformulata), contro il
  senza retrieval di Nemotron.
* **RQ2:** il controllo e il ciclo che verifica ogni passo, come nel capitolo 10.
* **RQ4:** le quattro disposizioni del contesto lungo, contro il braccio RAG e il
  senza retrieval di Nemotron (gli stessi di D113).
* **RQ5:** i quattro generatori, con e senza retrieval.

**Quali misure, e dove.**
* **Su ogni configurazione:** conformità notazionale (le regole deterministiche di
  D129), conformità al programma (giudice di D130) e griglia didattica (giudice di
  D129). I due giudici sono quelli del capitolo 10: stessi script, stessi prompt,
  Nemotron-3-Super servito sul cluster.
* **Solo dove il generatore ha ricevuto brani recuperati:** attribuzione (D37).
* **La fondatezza (RAGAS) non si estende.** Le soluzioni applicano le regole del
  libro ai numeri dell'esercizio, e RAGAS conta come non sostenuto ogni enunciato
  che il libro non contiene alla lettera. Il suo accordo con la codifica
  dell'autore è basso (kappa 0,268 su 74 passi), ed è la misura più costosa. Resta nel capitolo 10 sul campione
  di RQ2, con il suo limite.
* **Aderenza al metodo del libro (D142)** sui 269 item, estesa ai quattro bracci di
  RQ1, alle quattro disposizioni di RQ4, a GPT-5.2 e ai due bracci di RQ2. Il
  giudice resta Qwen3.6-35B-A3B con lo stesso prompt, ma **servito sul cluster**
  (revisione `995ad96eacd98c81ed38be0c5b274b04031597b0`, BF16, ragionamento acceso,
  temperatura 0) ora che la VPN funziona. Perché tutte le cifre del metodo vengano
  da un solo giudice, **si rigiudicano sul cluster anche le soluzioni di D142 e le
  40 della validazione**: l'esito di D142 e l'accordo con la codifica dell'autore
  si ricalcolano e si riportano qualunque siano. **Qwen3-235B resta fuori**, per la
  stessa ragione di D142: è della famiglia del giudice.

**Che cosa si legge, scritto prima.**
* **Un confronto primario per domanda:** RQ1, ciascun braccio strutturale contro la
  dimensione fissa; RQ4, l'ordine del libro contro il RAG; RQ5, Llama-3.3-70B contro
  GPT-5.2, la coppia primaria di D116, con e senza retrieval.
* **Il test:** McNemar esatto appaiato sugli item, su quattro misure che sono un sì
  o un no per soluzione:
  * **notazione:** nessuna violazione delle otto convenzioni diverse dalle matrici.
    Le matrici si riportano a parte, perché nel capitolo 10 le soluzioni le
    scrivono fra parentesi quadre ogni volta (0 su 8 e 0 su 10): incluse, il sì/no
    sarebbe quasi sempre no in ogni braccio. La scelta viene da quel dato, già noto;
  * **programma:** ogni invocazione che il giudice trova ha una voce del checklist.
    Un'invocazione senza voce non è una violazione (il libro di teoria non ha
    indice, D128): si conta e si riporta, ma sul set intero non si legge a mano
    come nel capitolo 10;
  * **didattica:** la maggioranza stretta dei passi dice perché (`strategy`), con
    l'accordo basso che il capitolo 10 riporta per questo indicatore;
  * **metodo:** lo stesso metodo del libro.
  Tutto il resto è descrizione.
* **Quanti test.** Dodici per RQ1 (tre bracci per quattro misure), quattro per RQ4,
  otto per RQ5 (con e senza retrieval). I valori p si riportano senza correzione, con
  il numero dei test accanto: su ventiquattro, un p sotto 0,05 per caso è atteso.
* **Si riporta qualunque esito.**

**Minacce note prima.**
* I giudici sono stati validati su dieci soluzioni di RQ2. Sul contesto lungo e sugli
  altri generatori il loro accordo con la codifica dell'autore non è misurato.
* Nemotron giudica le soluzioni che ha scritto, ma non quelle di Llama, Qwen3 e
  GPT-5.2. In RQ5 la stessa minaccia pesa in modo diverso sui due lati del
  confronto.
* D143 aveva scritto nei capitoli 1 e 2 che il contesto lungo non ha metriche di
  allineamento. Con questa decisione le ha, e quelle frasi vanno corrette.

**Che cosa cambia nella tesi.** Le domande nel capitolo 1 e i gap nel capitolo 2, la
Tabella 2.1, la Tabella 4.1, una sezione nei capitoli 7, 8 e 9, il capitolo 10 che
diventa strumenti e metodo più i risultati di RQ2, il capitolo 11 e l'abstract.

**Enforced in** `hpc/d144_giudici.sbatch` (i due giudici di Nemotron e il giudice
del metodo su tutte le configurazioni, un caricamento del modello per job) e in
`scripts/d144_result.py`, che legge i quattro sì/no come sono scritti qui, fa i
ventiquattro McNemar e nient'altro con un valore p, ricalcola D142 e la
validazione con il giudice del cluster, e misura quanto i giudici cambiano esito
sulle soluzioni identiche di tre configurazioni (`tests/test_d144_result.py`).

**Dopo le run, prima di ogni confronto (2026-10-30): gli identificativi scritti male.**
Il giudice del programma aveva lasciato senza esito 22–61 soluzioni per
configurazione (7–20%), contro nessuna delle sessanta del capitolo 10. Le risposte
scartate, salvate con il motivo, dicevano perché: quasi sempre un identificativo
inventato. Spesso era una voce vera scritta male (`equazione_parametrica` per
`equazioni_parametriche`), altre volte un concetto che il checklist non ha
(`definition_matrice`). Un altro passaggio non serviva: il giudice ripete le
stesse forme. Le 174 forme scartate sono state lette sui soli identificativi, senza
il braccio, e 97 ricondotte alla voce che nominano senza ambiguità
(`eval_sets/syllabus/judge_id_corrections.yaml`, con la regola in testa). Le altre
restano senza esito: oggetto diverso, due voci possibili o nessuna voce. La stringa
`"null"` vale null. La correzione si applica alle risposte già scartate, senza
nuove chiamate (`scripts/syllabus_judge.py --recover`), identica in tutte le
configurazioni, e lascia 6–23 soluzioni senza esito per configurazione. Nessun
confronto fra bracci era stato calcolato. In tesi si dice che la correzione c'è.

## D145. RQ2: gli item su cui il validatore discorda fra ciclo e controllo, letti da me alla cieca

**Data**: 2026-10-30. Una revisione del capitolo 8 obiettava che il nullo di RQ2 poggia
su un solo strumento, che nella §8.4 sbaglia in entrambe le direzioni. Una seconda run
con un altro giudice è stata scartata dall'autore; resta una lettura umana, che non
richiede run.

**Che cosa si legge.** Gli item della cella di D121 (validatore, strato pienamente
verificabile, item ricevuti da tutti e tre i bracci, tentativo restituito) decisi in
entrambi i bracci e giudicati corretti in uno solo, per il ciclo che verifica ogni
passo contro il controllo: 45 item, 22 corretti solo nel ciclo e 23 solo nel
controllo. Sono gli unici item che muovono il test appaiato, quindi leggerli risponde
alla domanda del verdetto senza il validatore.

**Alla cieca.** `scripts/rq2_discordant.py sheet` scrive le due soluzioni di ogni item
come A e B, in un ordine estratto per item da un seme fisso, sotto un codice che non
nomina né l'item né il braccio; braccio, item e verdetti del validatore stanno in una
chiave a parte. La domanda è quella del validatore: la soluzione intera è corretta? Le
risposte e la chiave stanno in `codifiche/rq2_discordanti/`, fuori da git (D47).

**Come si legge, detto prima della codifica.** Le quattro celle (corretta solo nel
ciclo, solo nel controllo, in entrambi, in nessuno) e il McNemar esatto sulle due
discordanti. Il verdetto di RQ2 resta quello di D121; questa lettura gli sta accanto,
qualunque esito abbia. Le soluzioni marcate «[autocorretto]» (un errore ritrattato
dentro la soluzione) contano come scritte; la lettura indulgente si riporta accanto.

**Esito.** Corretta solo nel ciclo 12, solo nel controllo 7, in entrambi 4, in nessuno
22; McNemar esatto p = 0,36 (indulgente: 13 e 8, p = 0,38). Nessuna differenza
rilevabile nemmeno per una persona. Sugli stessi item, delle 45 soluzioni che il
validatore ha accettato ne giudico corrette 19, delle 45 che ha bocciato 8. Questi item
sono scelti proprio dal disaccordo del validatore, quindi non danno il suo tasso di
errore sull'insieme.

**Enforced in** `scripts/rq2_discordant.py` (`discordant`, `tally`, `mcnemar_exact`)
e `tests/test_rq2_discordant.py`.

## D146. Le matrici fra quadre sono un'abitudine del modello, non dei claim né del prompt: una sonda

**Data**: 2026-10-31. Il capitolo 10 attribuiva le matrici fra quadre, «non misurato»,
alla notazione dei claim formali che il prompt della fase B scrive fra quadre. Ma la
fase B viene dopo la fase A, quindi i claim di un item non possono dare forma ai suoi
passi. L'altra spiegazione era il prompt della fase A, che chiede testo semplice e
vieta il LaTeX. Una sonda ha misurato le due.

**La sonda.** `scripts/notation_probe.py`, al commit `2189a86`, sul cluster (job
809162): Nemotron-3-Super con i parametri di `rq5_nemotron_no_retrieval`, solo la
fase A (`write_steps`), su 20 item del set del corso il cui testo scrive una matrice
fra tonde, estratti con il seme 20261031. Tre prompt, che differiscono solo nella
frase sulla notazione: quello delle run; la frase tolta; la frase tenuta più la
richiesta di scrivere le matrici fra tonde. Si conta con la regola del capitolo 10, più
le matrici fra tonde in testo semplice, che quella regola non riconosce.

**Esito.** Prompt delle run: 12 soluzioni fra quadre, 7 senza matrici per esteso, 1
fallita (22 passi, oltre il tetto). Senza la frase: 13 fra quadre, 7 senza matrici,
nessuna in LaTeX né fra tonde. Con la richiesta delle tonde: 12 fra tonde in testo
semplice, 2 ancora fra quadre, 6 senza matrici. Le quadre compaiono senza alcun claim,
e non dipendono dal divieto del LaTeX: sono la forma che il modello sceglie, anche
quando il problema scrive la matrice fra tonde. Una frase del prompt la corregge in 12
delle 14 soluzioni che scrivono una matrice.

**Che cosa non è.** Una diagnosi: 20 item, un modello, la configurazione senza
retrieval, mentre il campione del capitolo 10 è con il retrieval. Spiega la causa e
sostiene che la notazione si corregge dal prompt; non è un confronto fra
configurazioni. I testi delle soluzioni stanno in `results/notation_probe/`, fuori da
git.

**Enforced in** `scripts/notation_probe.py` (`variant`, `classify`) e
`tests/test_notation_probe.py`.
