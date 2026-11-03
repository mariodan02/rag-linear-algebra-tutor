# Annotation protocol --- DRAFT

*The written protocol D24 records as "still to build, and not a decision". It is
in English because it is cited from the thesis; **a coder-facing Italian version
is required before anyone codes**, since the coders are the instructor and
Italian-speaking students. Translating it is not editorial work: a coder who
guesses at an instruction produces a disagreement that will be read as a
disagreement about the system.*

*Status: draft. One thing in it is still `OPEN` --- who may code (§2), which is
not the author's to settle. The two sample sizes (§4, §5) were **signed on
2026-09-07**.*

*Those two may still be **enlarged**, and only under one condition: before any
coding has begun. Reading the whole set instead of a sample is strictly better
--- it removes every interval in this document --- and the reason it is not the
plan is time, not method: 312 solutions of about nine steps each. Enlarging
after the coding has started, or after any result is visible, is the thing the
signature exists to prevent, and it does not become acceptable by being an
increase.*

---

## 1. What is coded, and what is not

Two bodies of work need human coding, and they are different jobs:

| | What the coder produces | Why a machine cannot |
|---|---|---|
| **RQ3 error ground truth** | for each solution step, whether it contains a mathematical error, and where | it is the reference the CAS and the judge are *audited against*. Deriving it from either makes the audit circular |
| **Alignment: groundedness** | per atomic claim: supported / contradicted / unsupported, against the chunks the generator conditioned on | entailment over notation-dense text; D25 |
| **Alignment: notational conformity** | per solution, per convention in `eval_sets/notation/rubric.yaml`: conforming / non-conforming / not applicable | the rubric is a curricular judgement |
| **Didactic quality** (D123) | 1 present / 0 absent on the eleven indicators of `eval_sets/didactic/rubric.yaml`: five per step, six per solution | Chapter 2 adopts an expert-coded instrument, and an LLM judge is not a trustworthy sole instrument (§2.9.1) |

**Not coded by hand:** retrieval attribution. It is detected automatically under
a declared rule (D37), and asking a coder for it would produce a second,
incomparable number.

**Correctness is never coded here.** Whether an answer is right is the CAS's
question on the strata where it applies (D1). A coder who is asked "is this
correct?" is being asked to duplicate the instrument the coding exists to audit.

---

## 2. Who codes

The instructor or students, per D24 --- neither is the system's author, which is
the independence that matters.

**Every coder records prior exposure before coding anything**: whether they have
used the system, and in what role. D24 names this as a residual risk rather than
solving it; recording it is what turns the risk into something the thesis can
report. A student who has used the system is not a neutral coder of its output,
and this must be visible in the sample description, not discovered afterwards.

> `OPEN --- not the author's decision.` Whether coders may be students who used
> the system at all is the scope question in `DECISIONS.md` (open-questions index, §7), decided by the
> supervisor. This protocol records exposure either way; it does not settle
> whether exposure disqualifies.

---

## 3. What the coder must not see

This section is the one that makes the audit worth anything.

A coder assessing a solution **must not be shown**:

1. **the CAS verdict** for that step or solution. The whole point of the RQ3
   ground truth is to ask what step-level verification catches and misses. A
   coder who sees VERIFIED before deciding whether a step is wrong is confirming
   the instrument, not auditing it;
2. **the judge's verdict or its rationale**, for the same reason and more
   sharply: the judge writes fluent prose about why a step is wrong, and a coder
   who reads it first is coding the judge's opinion;
3. **which arm produced the solution** --- verify-and-regenerate loop or the
   no-loop control (RQ2), open model or commercial (RQ5). Arm identity is the
   independent variable; a coder who can see it can move the dependent one.

Items are presented in an order that does not group by arm, by stratum, or by
outcome. The presentation order is recorded with the coding, so a fatigue or
order effect can be looked for rather than assumed absent.

**What the coder MUST see**: the problem statement, the full solution, and --- for
groundedness only --- the retrieved chunks the generator conditioned on. Coding
groundedness without them is coding plausibility.

---

## 4. The sampling plan

**Stratified by verifiability stratum** (§2.7.3), never by convenience. The
reason is D1's: correctness is reported per stratum and never aggregated, so a
sample that ignores the partition cannot be reported alongside the figures it
audits.

The strata now exist for all three evaluation sets and are signed
(`eval_sets/*/strata.yaml`, D49). **This plan can now be executed on the
partition** --- what it still waits on is the sample sizes below, not the
curation.

Within each stratum, items are drawn **at random under the run's recorded seed**
(`seeding.py`, and the manifest already records it). Not the first *n*, and not
"interesting" items: a hand-picked sample cannot support an agreement statistic.

The three strata are **not sampled in proportion to their size**. The
partially-verifiable stratum is where the CAS and the judge are most likely to
disagree, and the not-verifiable stratum is the only place the judge is the sole
instrument; sampling proportionally would put most of the effort where the CAS
already answers.

> `PROPOSED 2026-09-07 --- unsigned. Add the signature line at the end of this
> block to fix it.` The per-stratum sample sizes. What made them unwritable was that
> choosing them seemed to need an expected disagreement rate, and **this
> repository has measured none** --- no stratified run has ever been executed
> (D35). That is true, and it is avoidable in one direction: a proportion is at
> its **maximum variance at 0.5**, so a sample sized there is an upper bound
> whatever the agreement turns out to be. No measurement is required to be
> conservative.
>
> `scripts/audit_sample_size.py` prints what each precision target costs, with
> the finite-population correction --- the audit samples *from* a scored set of
> known size, and the textbook formula asks for far more coding than the question
> needs. At 95% confidence, sized at the worst case:
>
> | ± half-width | U-MATH (N=150) | GAL (N=312) | UGMathBench (N=1,488) |
> |---|---|---|---|
> | ±0.20 | 21 | 23 | 24 |
> | ±0.15 | 34 | 38 | 42 |
> | ±0.10 | 59 | 74 | 91 |
> | ±0.075 | 81 | 111 | 154 |
> | ±0.05 | 109 | 173 | 306 |
>
> Read a row as: *to report the agreement rate to within that half-width, this
> many items must be coded*. The choice left is the precision target against the
> annotation budget, and it is the author's --- but it is now a row rather than a
> number nobody can produce. These are per *set*; the per-stratum split follows
> §4's rule that the partition is not sampled in proportion to its size, so the
> chosen n is divided by that rule and not by thirds.
>
> The rule that does not move: the sizes are fixed and written into this file
> **before** the coding starts. A sample size settled after the data are visible
> is a sample size chosen for its result.
>
> ---
>
> ### The size, proposed
>
> **A census of the refuted derivations, plus a random sample of the rest.**
>
> | | how many | drawn how |
> |---|---|---|
> | derivations the CAS refuted | **all of them** (37 in the 2026-09-06 GAL run) | not sampled --- taken whole |
> | the remaining solutions | **40** | at random, under the manifest's seed, split by the rule above |
>
> **Why a census on the first row, and it is the correction that matters.** The
> table above sizes a proportion *over the whole set*, and that is not the
> question. The question is conditional --- *when the CAS refuted, was it
> right?* --- and refutations are 37 of 312, so a random draw of 74 items would
> contain about **nine** of them. Nine cases cannot support the claim the
> chapter is built on. Taking all 37 costs half as much coding and carries **no
> sampling error at all**, because nothing was sampled.
>
> The 40 random items are what the census cannot give: the base rates. How often
> the solutions are wrong overall, and how often the judge is right when the CAS
> said nothing. Conditional statements come from the census, unconditional ones
> from the sample, and the two are never pooled into one figure.
>
> This is the same reasoning §4 already applies to the strata --- do not spend
> the effort where the CAS already answers --- carried one step further, to the
> outcome.
>
> **What is signed is the rule, not the integer.** "All refuted derivations" is
> a count that falls out of the run mechanically, so it cannot be adjusted after
> the fact any more than a number could; and it re-derives correctly when the
> re-run required by D71 and D73 replaces the 37.
>
> **Fissato il 2026-09-07 da mario.**

---

### 4-bis. The didactic grid (D123)

The census-plus-sample above answers RQ3's conditional question, and it does not
carry over: didactic quality is not conditional on a refutation. The grid of
D123 is coded on its own sample, drawn by `scripts/didactic_sheet.py` from the
run whose solutions are being described --- for an agentic arm, the attempt the
system returned.

> `PROPOSED 2026-09-19, SIGNED the same day (below).` Two things, both the
> author's to fix before any coding:
>
> - **the split across strata** --- equal shares, the remainder to the
>   partially-verifiable stratum first and then the not-verifiable one, where
>   the grid sees what the CAS does not. It is the plainest reading of this
>   section's "not in proportion", and the script implements it;
> - **the size** `n`. The script has **no default** and refuses to run without
>   one. What it costs is measured, not guessed: on a real run, **about 38 boxes
>   per solution** (five step indicators times the steps, plus six for the
>   solution), so 30 solutions are about 1,100 marks. Comparing arms multiplies
>   it: the script takes **the same items from every arm** and mixes them, as §3
>   requires, so 30 items over RQ2's three arms are 90 solutions and about
>   3,400 marks. The table above gives the precision each size buys for a
>   proportion; here there are eleven of them per arm, reported apart.
>
> The rule that does not move is §4's: the size is written here **before** the
> first mark.
>
> ---
>
> ### Fixed
>
> - **n = 30 items**, split by the rule above (ten per stratum where the stratum
>   has them);
> - **two arms**: RQ2's control (the fixed pipeline, `rq2_fixed_pipeline_control`)
>   and the loop that verifies every step (`rq2_agentic_verify_regenerate`), both
>   at commit `d55f5a8`. The same 30 items from each, mixed: **60 solutions**,
>   about 2,300 marks;
> - the seed is the one the runs recorded.
>
> **Why these two and not the third.** RQ2 found no detectable difference in
> correctness on any of its comparisons (D121). The question the grid can still
> answer is whether the loop, which does not make solutions sound more often,
> changes how they explain. The agent-chooses arm adds a comparison the thesis
> does not need to close, at half as much again of the coding.
>
> **Riconfermato il 2026-09-21 da mario**, con zero caselle segnate: la domanda
> se il campione fosse necessario è stata posta e la risposta è di tenerlo intero.
> Le alternative considerate --- dimezzarlo a 30 soluzioni, o tenere la sola
> griglia didattica --- sono registrate qui perché respinte prima della prima
> crocetta, che è l'unico momento in cui erano ancora scelte di metodo e non di
> risultato.
>
> **Fissato il 2026-09-19 da mario**, dopo aver letto RQ2 e prima di qualunque
> codifica. Il foglio è stato generato lo stesso giorno dai due checkpoint, con
> seme 0: 60 soluzioni e **2.650 caselle**, più delle ~2.300 stimate, perché le
> soluzioni estratte sono più lunghe della media.

### 4-ter. The two hand-coded alignment metrics

Notational conformity and groundedness on the retrieved material (D25) are coded
on **the same 60 solutions as 4-bis**, by `scripts/alignment_sheet.py`, which
reads the didactic sheet's own key: same items, same arms, same blind codes and
the same presentation order. The reason is cost, and it is not only cost --- a
coder who has already read a solution for the grid reads it a second time with
the same understanding of it, whereas a fresh sample would add items whose
didactic coding does not exist and could not be joined to anything.

- **Notational conformity** is coded **per solution and per convention** of the
  signed rubric (`eval_sets/notation/rubric.yaml`, nine admitted): `conforme`,
  `non conforme`, `non applicabile`. The third value is the frequent one and is
  not a violation: most solutions have no occasion to write a kernel or an
  orthogonal complement. A rate is therefore reported over the applicable cases,
  with their count beside it, and never over the sixty.
- **Groundedness** is coded only where there was retrieved material --- the
  control arm and the loop arm both retrieve, but a solution whose retrieval
  returned nothing is absent from the sheet rather than scored zero. The coder
  sees the passages the generator was given, rebuilt from the versioned books at
  the run's own chunker and budget.

> `PROPOSED 2026-09-20. Not signed.` **The unit of groundedness is the step**,
> and D25 defines it on the atomic claim. The departure is deliberate: the
> decomposition of prose into atomic claims would be done by the coder, by hand,
> and two coders --- or the same coder a week apart --- would cut it differently,
> so the measurement would carry the segmentation inside it and §5's agreement
> figure would be measuring both at once. The step is the unit the system itself
> writes, it is recorded in the run, and it is the unit the didactic grid and
> the RQ3 audit already use. The cost is real and is declared: a step asserting
> two things, one supported and one not, is coded `non_supportato` and the sheet
> does not say which half failed.
>
> What this changes in the reported figure: groundedness is the share of
> **steps** supported by the retrieved passages, per arm, never per claim, and
> no comparison with a per-claim figure from the literature is available.

### 4-quater. The three codings are collected in one pass

`scripts/coding_page.py` builds one local HTML page from the three sheets ---
never from their keys, and a refusal checks that no arm name, no item id and no
instrument verdict reached it. The page shows one solution with its boxes beside
it and writes the three CSVs back with their own columns, which the readers then
take unchanged.

> `PROPOSED 2026-09-21. Not signed.` The page puts the three grids on one screen,
> so one reading of a solution produces marks on all of them. That is why the
> sheets share a sample (§4-ter), and it is also a risk to declare: a coder who
> has just judged a step unsupported may read the next didactic indicator in that
> light, which coding the grids in separate passes would avoid at the cost of
> reading sixty solutions three times. The alternative is available --- the page
> records each grid independently, so a pass that fills only one grid is a valid
> pass --- and the choice is the coder's, recorded here before the first mark.

## 5. The double-coded subset

A subset is coded independently by two coders, so inter-rater agreement can be
reported (§2.9.2). D24 makes this non-optional and says why: **a single
annotator produces no agreement statistic at all**, and an audit by one person
is one person's opinion.

Rules that do not depend on the open size:

- the subset is drawn from the sample **by the same seeded random draw**, and
  drawn *before* coding begins. A subset chosen afterwards is chosen knowing
  which items were hard;
- the two coders work **independently and without discussion** until both have
  finished. Agreement measured after a conversation measures the conversation;
- disagreements are **recorded, then adjudicated, and both the pre-adjudication
  agreement and the adjudicated labels are kept**. Reporting only the adjudicated
  labels destroys the statistic the subset exists to produce;
- agreement is reported **per stratum and per metric**, never as one figure.
  Groundedness over claims and error location over steps are different units, and
  averaging them means nothing.

**Statistic**: Cohen's kappa for two coders on nominal labels. Where a label can
be absent (a convention that does not apply to a solution), Krippendorff's alpha
instead --- kappa has no principled treatment of a missing category, and coding
"not applicable" as a fourth class inflates agreement, because the two coders
will agree easily on everything the rubric does not touch.

> `PROPOSED 2026-09-07 --- unsigned. Add the signature line at the end of this
> block to fix it.` The size of the double-coded portion. The worst-case trick works for a *proportion*, and
> the statistic reported from this subset is **kappa**, whose standard error
> depends on the marginal prevalences of the labels --- which is exactly the
> quantity nobody has measured. Sizing it from an assumed prevalence would print
> a requirement and mean an assumption.
>
> What §4's table does give: the subset also yields a raw agreement proportion,
> so a row read there is a *lower* bound on the useful size --- the subset cannot
> be smaller than the precision one wants on the simpler statistic. The rest
> waits for a first run, and the protocol says so rather than guessing.
>
> ---
>
> ### The size, proposed
>
> **25 of the ~77**, drawn by the same seeded draw as §4 and before any coding
> begins.
>
> **Written down as what it is: chosen for reasonableness, not calculated.** The
> paragraph above says why no calculation is available --- kappa's standard error
> depends on marginal prevalences nobody has measured --- and a number dressed up
> as a requirement would be an assumption wearing a formula. Twenty-five is about
> a third of the sample, it exceeds the lower bound §4's table implies for the
> raw agreement proportion, and the interval it will produce on kappa is whatever
> it turns out to be. **It gets reported with its interval, never as a point
> estimate.**
>
> Revisit after the first coding pass, when the prevalences exist: at that point
> the size CAN be computed, and if 25 turns out to have been too few that is a
> finding about this protocol, to be recorded rather than quietly corrected.
>
> **Fissato il 2026-09-07 da mario.**

---

### La precondizione non e' soddisfatta, e la conseguenza si dichiara

**Deciso il 2026-09-07 dall'autore: un secondo codificatore o non ci sara', o
sara' il relatore su pochi casi critici scelti perche' dubbi.**

La dimensione firmata sopra resta 25 e non viene ridotta: **non e' la misura ad
essere cambiata, e' la risorsa a non esserci.** Ridurla adesso somiglierebbe
troppo a scegliere una dimensione per il risultato, che e' l'unica cosa che la
firma esiste per impedire. Se un secondo codificatore compare, i 25 valgono
come scritti.

**Cosa si perde, detto in chiaro.** Senza un sottoinsieme casuale ricodificato
in modo indipendente **non esiste alcuna statistica di accordo fra codificatori**
--- niente kappa, niente alpha, niente accordo grezzo --- e §2.9.2 la chiede. E'
un limite della tesi da dichiarare fra le minacce alla validita', non un numero
da sostituire con un altro. La verita' di riferimento resta utilizzabile e la
sua **affidabilita' resta non misurata**, che sono due cose diverse e vanno
scritte come tali.

**Quello che il relatore farebbe e' un'altra cosa, e va chiamata col suo nome.**
Sciogliere i casi che il codificatore segna come dubbi e' **arbitrato**, non
doppia codifica:

| | doppia codifica | arbitrato |
|---|---|---|
| chi sceglie i casi | il sorteggio | il codificatore, perche' e' incerto |
| a cosa serve | misurare se due persone vedono la stessa cosa | risolvere i casi difficili |
| cosa produce | una statistica di accordo | etichette migliori |

Un sottoinsieme scelto a mano non puo' reggere una statistica di accordo --- §4
lo dice gia' del campione --- e l'arbitrato per costruzione seleziona i casi
duri, dove l'accordo e' piu' basso. Riportarlo come se fosse la doppia codifica
darebbe una cifra pessimistica presentata come rappresentativa.

**Quindi l'arbitrato si fa e si riporta**, perche' migliora le etichette e costa
al relatore pochi minuti; e si riporta **come arbitrato**, con quanti casi sono
stati sciolti e su richiesta di chi.

### Il ripiego, deciso il 2026-09-07: ricodifica differita dello stesso coder

**25 soluzioni gia' codificate vengono rimescolate e rilette dallo stesso
codificatore dopo almeno una settimana**, senza consultare le risposte
precedenti, e le due passate si confrontano.

Cosa misura e cosa no, e la distinzione va portata ovunque compaia la cifra:

| | accordo fra codificatori | questo |
|---|---|---|
| quante persone | due | una |
| cosa misura | se due persone competenti vedono la stessa cosa | se le etichette di una persona sono stabili nel tempo |
| cosa esclude | --- | un pregiudizio sistematico del codificatore, che si ripete identico a se stesso |

E' **piu' debole** e non e' un sostituto: un codificatore che sbaglia sempre
nello stesso modo ottiene un accordo perfetto con se stesso. Vale lo stesso la
pena di prenderlo, perche' trasforma «l'affidabilita' non e' stata misurata» in
«e' stata misurata in modo piu' debole, ed ecco il numero» --- e perche' un
risultato basso qui e' informativo comunque: se le etichette non sono stabili
nemmeno per una persona, niente di cio' che ci si costruisce sopra regge.

Si riporta come **accordo intra-codificatore**, mai chiamato inter-rater, e con
la distanza fra le due passate scritta accanto: e' la variabile che decide
quanto la seconda lettura sia indipendente dalla prima.

**QUESTA QUESTIONE E' CHIUSA.** Non e' un problema aperto in attesa di una
persona: la persona non c'e', la decisione e' presa, e il ripiego e' quello qui
sopra. Da citare quando si scrivono i risultati --- il capitolo 2, §2.9.2
(«Measuring curricular alignment»), promette *«a subset double-coded to report
inter-rater agreement»*, ed e' consegnato e congelato, quindi la qualifica va
scritta in un capitolo successivo e non li'.


---

## 6. Recording

One row per coded unit. The unit differs by task and is written down, because it
is what every later denominator depends on: **step** for error ground truth,
**atomic claim** for groundedness, **(solution, convention)** for notational
conformity.

Each row carries: the coder's id, the item id, the unit id, the label, the coder's
prior-exposure flag, the rubric version (`notation-draft-1` today), the
presentation position, and free-text notes.

The rubric version is not bookkeeping. Changing what a convention *says* changes
every score taken under the old version, and without the version on the row
there is no way to tell which rows are still comparable.

---

## 7. What must be true before this runs

1. the three stratifications are **signed** (D49) --- §4 depends on them;
2. the notational rubric is the **instructor's**, not the draft measured from the
   textbooks (D50, D25). Coding against the draft is possible and produces a
   figure about the books' conventions, which must then be reported as such;
3. ~~the two sample sizes (§4, §5) are **signed**~~ --- **done, 2026-09-07**;
4. ~~the supervisor has settled the annotator-independence question~~ ---
   **answered 2026-09-07, and the answer is that there will be no second coder,
   or the supervisor on a few doubtful cases.** That is arbitration, not double
   coding, so §5's precondition is **unmet**: no inter-rater agreement statistic
   can be reported, and the thesis declares that among its threats to validity
   rather than substituting another number for it;
5. ~~an Italian version of this document exists~~ --- **done, 2026-09-07, and
   not as a translation.** The appendix at the end of this document is the
   *operative* half in Italian: what to code, what not to look at and why, how many, how to
   record. This document keeps the other half --- the sampling argument, what a
   figure obtained this way means --- because that is what a thesis chapter
   cites, and the thesis is in English.

   A full translation would have produced two documents that must stay aligned,
   and duplicated facts drifting apart is the failure this repository keeps
   having. The split is by **audience**: a coder uses one, a reader cites the
   other, and neither restates the other's content.

**All five are settled.** Item 2 by D74, since the rubric's conventions are the
instructor's own; item 4 has an answer rather than a convenient one --- it
removes the agreement statistic from the thesis, and §5 records what replaces it.

What remains before the coding starts is not on this list: **the run that
produces the sheet has to finish**, and the sheet needs a run carrying per-step
rows (D73).

---

## Appendice. Istruzioni per chi codifica, in italiano

*Era `docs/CODIFICA-ISTRUZIONI.md` fino al 2026-09-19; sta qui da quando i file di
documentazione sono stati ridotti. Resta la metà operativa, non una traduzione.*

Questo è il documento **operativo**, in italiano, per chi legge le soluzioni e le
giudica. Contiene quello che serve per farlo e nient'altro.

Non è la traduzione delle sezioni in inglese qui sopra, ed è una scelta. Quel documento
è l'argomento *metodologico* — perché si campiona così, perché la doppia
codifica, cosa significa una cifra ottenuta in questo modo — e finisce in un
capitolo della tesi, che è in inglese. Tradurlo per intero creerebbe due
documenti che devono restare allineati, e questo repository si è già fatto male
più volte con fatti duplicati che divergono. Qui c'è la parte che una persona
usa; là resta la parte che una persona cita.

---

### Cosa ti viene chiesto

Leggi il **problema** e la **soluzione scritta dal modello**, e per ogni
soluzione rispondi a una cosa sola:

> È corretta? Se no, **qual è il primo passo sbagliato**?

Tre caselle:

- [ ] la soluzione è corretta
- [ ] è sbagliata; primo passo sbagliato: `____`
- [ ] non so decidere

**«Non so decidere» è una risposta legittima e va usata.** Un giudizio incerto
segnato come certo è peggio di un'astensione: l'astensione si vede e si conta,
un giudizio sbagliato no.

#### Il primo passo sbagliato, non tutti

Se il passo 4 è sbagliato e i passi 5-9 sono sbagliati *perché* dipendono da
lui, il primo passo sbagliato è il 4. Un errore che cascata è un errore solo.

#### Cosa NON ti viene chiesto

- **se la risposta finale coincide con quella del libro.** Una strada diversa è
  spessissimo ugualmente corretta: i sistemi omogenei che rappresentano lo
  stesso sottospazio sono infiniti, una base vale l'altra, gli autovettori
  valgono a meno di uno scalare. Giudica se il ragionamento è *valido*, non se
  somiglia;
- **se la spiegazione è didatticamente buona**, o se segue le convenzioni del
  corso. Sono misure diverse, con strumenti diversi, e mescolarle in una sola
  lettura le rende entrambe illeggibili.

---

### Cosa non devi guardare, ed è la parte che rende l'audit valido

**Il verdetto del CAS e quello del giudice automatico non compaiono nel foglio, e
non devi andarli a cercare.**

Chi legge «il sistema ha detto che è corretta» prima di decidere non sta
verificando il sistema: lo sta confermando. E il giudice automatico scrive prosa
persuasiva sul perché un passo sarebbe sbagliato — leggerla prima significa
codificare la sua opinione invece della matematica.

Il file `audit_key.csv`, che li contiene, **si apre dopo**. Serve al confronto,
non alla codifica.

#### La soluzione del libro

È in appendice ripiegabile sotto ogni item, e **puoi consultarla**. Se lo fai,
segna la casella «ho consultato la soluzione del libro».

La casella non è burocrazia: serve a verificare nei dati se consultarla cambia i
giudizi. Se i risultati con e senza consultazione coincidono, il rischio di
segnare «diversa dal libro» invece di «sbagliata» non si è materializzato, e lo
si dimostra invece di assumerlo.

---

### Quante ne leggi

Fissato e firmato il 2026-09-07, **prima** di cominciare:

- **tutte le soluzioni in cui il CAS ha trovato un'affermazione falsa** (erano 37
  sulla corsa precedente). Non un campione: tutte;
- **più 40 estratte a caso** fra le rimanenti.

Circa 77 in tutto. Il foglio le presenta **mescolate**: non puoi sapere quale
venga da quale gruppo, ed è voluto — saperlo significherebbe conoscere l'esito
che le ha selezionate.

---

### La rilettura, a distanza

Dopo almeno una settimana, **25 di quelle già codificate tornano rimescolate** e
le rileggi senza guardare le risposte di prima.

Serve a misurare se i tuoi giudizi sono stabili. Non è accordo *fra* codificatori
— quello richiederebbe una seconda persona e non ci sarà — ed è più debole: chi
sbaglia sempre allo stesso modo concorda perfettamente con sé stesso. Va
riportato come **accordo intra-codificatore**, mai chiamato inter-rater.

Se il risultato è basso, è comunque un'informazione: etichette instabili non
reggono niente di ciò che ci si costruisce sopra.

---

### Cosa si registra, per ogni riga

L'identificatore cieco (`A0001`), la risposta, il passo se sbagliato, se hai
consultato il libro, e **note libere** — soprattutto quando hai esitato.

La posizione di presentazione e il seme del mescolamento sono già nella chiave:
servono a cercare un effetto di stanchezza o di ordine invece di assumerlo
assente.

---

### Se qualcosa non torna

Se un problema è illeggibile, se la soluzione si interrompe, se sospetti che il
foglio sia stato generato male: **segnalalo invece di codificare comunque**. Un
item difettoso codificato come «non so decidere» sparisce dentro una categoria
legittima, e nessuno lo ritrova più.

---

Il metodo, il campionamento e le loro ragioni stanno nelle sezioni in inglese
qui sopra. Il foglio dell'audit si genera con `scripts/rq3_audit_sheet.py`, quello
della qualita' didattica con `scripts/didactic_sheet.py` (§4-bis). A codifica
finita, `scripts/didactic_result.py <cartella> --out results/didactic_result` la
rilegge con la chiave e rifiuta una casella vuota o un valore diverso da 0 e 1;
con `--recode <cartella della ricodifica>` calcola anche l'accordo interno.
