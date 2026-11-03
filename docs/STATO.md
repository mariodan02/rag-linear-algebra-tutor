# Stato del lavoro

*Dove siamo, in poche pagine. Le decisioni, con le ragioni, stanno in
`DECISIONS.md`; scopo, workflow e come si fa girare, in `README.md`. Le cifre
marcate si ricalcolano da sole: `python scripts/verify_prose.py`.*

*Fino al 2026-09-19 questo file era una cronaca di 2.400 righe. È stato
accorciato su richiesta dell'autore; la versione lunga resta nella storia git:
`git show 5e00331:docs/STATO.md`.*

**La discussione è a novembre 2026** (era ottobre; l'autore, 2026-09-19).

---

## 1. Dove siamo, per domanda

**RQ1, il chunking --- chiusa e scritta (capitolo 7).** La taglia fissa resta
davanti al chunking strutturale a ogni budget e cut-off, con due modelli di
embedding, ma di poco: gran parte del divario apparente era la politica di
impacchettamento (D75), e il fattore dipende da budget, cut-off ed embedder (D81,
D87). A valle, sulla correttezza, i bracci non si separano, e il retrieval non si
separa dal controllo senza retrieval (D91, D95, D100).

**RQ2, il ciclo agentico --- chiusa e scritta (capitolo 8).** Tre bracci allo
stesso commit (`d55f5a8`, D120), letti il 2026-09-19: **nessuna differenza
rilevabile** in nessuno dei tre confronti (giudice, pienamente verificabile,
D121), e il ciclo costa da 1,2 a 1,6 volte i token. Il ciclo fa salire la quota
certificata dal CAS e scendere quella giudicata solida dal giudice: migliora il
suo segnale, non la lettura indipendente. Nel braccio in cui sceglie l'agente,
84 passi refutati restano non guardati in 63 item. Esito completo in D121.
Ripetuto su Llama-3.3-70B e Qwen3-235B-A22B (D138, 2026-10-03, capitolo 8):
nessuna differenza rilevabile per il giudice su nessuno dei due, e il CAS sale
con il ciclo come con Nemotron.
I 45 item su cui il giudice discorda fra ciclo e controllo sono stati letti a mano
dall'autore, alla cieca (D145, 2026-10-30): corretta solo nel ciclo 12, solo nel
controllo 7, in entrambi 4, in nessuno 22, McNemar p = 0,36. Nessuna differenza
nemmeno per una persona.

**RQ3, CAS contro giudice --- chiusa e scritta (capitolo 6).** La run GAL
definitiva è `rq3_gal_final/d86d308d7a69`, senza retrieval: è anche il controllo
di RQ1 e RQ2 (D83). La gamba U-MATH è stata rifatta dopo D72 (run
`rq3_umath_final/3a3e695b3767`, 2026-09-08), e le sue tabelle nel capitolo vengono
da quella. La codifica umana delle refutazioni l'ha fatta l'autore, che ha
costruito il verificatore; la docente del corso ne ha ricodificati 14 blocchi alla
cieca, e la sua codifica è il riferimento (D125, accordo 10 su 14).

**Dove si perdono i passi, scomposto (2026-09-16, stesso run `d86d308d7a69`,
strato pienamente verificabile).** Dei 972 passi senza claim, 831 contengono una
relazione con dei numeri e solo 50 sono annunci senza numeri ne' relazioni: non
e' prosa, e' il generatore che declina. Una stima per parole chiave (grossolana,
non riportabile) mette la maggior parte su argomenti per cui un `ClaimKind`
esiste gia' (norme e prodotti scalari, rette e piani, determinante e rango);
prodotto vettoriale, proiezioni, cofattori e Gram-Schmidt, che un kind non
hanno, sono qualche decina. **In 120 item su 200 il passo finale non porta
nessun claim.** Dei 283 passi coperti e non decisi, le loro asserzioni non
decise sono 138 `unparseable` (43 nome non dichiarato, 37 tupla dove va uno
scalare, 19 `equation_equivalence` con piu' di due equazioni, 10 funzione non
ammessa), 70 `undecidable` (26 matrici parametriche), 43
`unsupported_claim_kind` (sistemi dentro `equation_equivalence`), 32 `error`.
La leva piu' grande e' quindi il generatore, non la grammatica.

**RQ4, contesto lungo --- chiusa e scritta (capitolo 9).** Non competitiva col
retrieval (D115), nessun effetto della posizione, circa cinque volte i token di
prompt; in valuta, al prezzo ospitato del 2026-09-27 per lo stesso modello in
BF16 (D127), 0,0176 $ per item in ordine di libro contro 0,0041 $ con retrieval.

**RQ5, modello aperto contro commerciale --- chiusa e scritta (capitolo 9).** Le
sei run ci sono (GPT-5.2 via OpenRouter, servizio flex, 2026-09-26/27, D126).
Il criterio di D116 non dà verdetto: **non confrontabile**, perché Llama non
produce una soluzione scorabile su 19 item contro 1 di GPT-5.2 senza retrieval
(33 contro 0 con), e la guardia scatta anche senza i timeout del server. Letto
senza verdetto: circa 40 punti di divario sul CAS nello strato pienamente
verificabile, in entrambe le condizioni. **L'analisi di sensibilità** (post hoc,
D116) conta i fallimenti nei due modi estremi: in entrambi, e con entrambi gli
strumenti, il divario c'è e retrieval più verifica non lo riducono. Tabella `rq5_models.tex` da
`results/rq5_report`; RQ5 è costata 35 $ in tutto.

**Allineamento e qualità didattica (capitolo 10) --- scritto con i risultati
(2026-09-27).** Le codifiche a mano sono state sostituite, prima di qualunque
casella, da strumenti automatici (D129, D130): regole per la notazione, RAGAS per
la fondatezza, un giudice LLM (Nemotron sul cluster) per la griglia didattica e
per la conformità al programma, i segnali di D37 per l'attribuzione. L'autore ha
codificato alla cieca 10 delle 60 soluzioni, e l'accordo per criterio è in
`coding_agreement.tex`: notazione 1,000; fondatezza kappa 0,268 (costrutto
diverso, dichiarato); didattica da 1,000 a circa 0 sugli indicatori rari. La
conformità al programma non è validata, per scelta. Esito: le soluzioni restano
nel programma, scrivono le matrici fra quadre, circa un sesto dei passi è
sostenuto dai brani, spiegano poco il perché e niente oltre la soluzione; il
ciclo non cambia niente di questo. Gli utenti reali non si fanno (D141).
L'aderenza al metodo del libro, con e senza retrieval, è fatta (D142, §2), e con
D144 tutte le misure si leggono anche su RQ1, RQ2, RQ4 e RQ5 (§2, punto 4).

---

## 2. Cosa manca, in ordine

1. ~~La correttezza la ricodifica la docente~~ **fatto** (D125): mandato il
   2026-09-27, risposta il 2026-10-06, accordo 10 su 14 sui 14 blocchi; il
   capitolo 6 e l'appendice B lo riportano.
2. ~~**Tesi**: rilettura completa del PDF da parte dell'autore~~ **fatto**
   (2026-10-31): la tesi è finita, lo zip definitivo è
   `~/Scrivania/Tesi/overleaf/tesi-definitiva-overleaf.zip`. La valutazione con
   utenti reali non si fa (D141). Il relatore ha approvato la versione definitiva
   (2026-11-03) chiedendo una sintesi per chi progetta, con una tabella sulle tre
   dimensioni: è la Sezione 11.3 (`sec:con-synthesis`). Il titolo è ora
   *Retrieval-Augmented LLMs for Linear Algebra Education: Agentic Architecture and
   Symbolic Verification*, e il rosso delle modifiche è spento
   (`\colorlet{modifica}{black}` in `main.tex` e `abstract.tex`; il testo resta
   marcato, basta rimettere `red` per rivederle). Controllo pre-consegna lo stesso
   giorno: lo zip compila con XeTeX e con pdfLaTeX (TeX Live 2026), 168 pagine,
   nessun avviso.
3. **L'aderenza al metodo del libro, con e senza retrieval** (D142): **la run è fatta**
   (2026-10-24, giudice via OpenRouter per la VPN fuori uso, 2,21 $). Su Nemotron
   nessuna differenza (p = 0,374); su Llama il retrieval porta il metodo del libro
   (p = 0,0001); kappa 0,775 sulla validazione. Tabelle generate e testi inseriti
   (2026-10-24) nei capitoli 4, 5, 10, 11, nell'abstract e nell'appendice B. Il rosso
   resta con il resto, vedi il punto 2.
   **Rigiudicata sul cluster il 2026-10-29** (D144, Qwen3.6 BF16): stesso verdetto,
   Llama 56 contro 23 (p = 0,0003), validazione kappa 0,833 sulla run; la run ospitata
   è in `results/method_adherence_hosted/`.
4. **Le domande di ricerca sulle tre dimensioni** (D144): giudici sul cluster il
   2026-10-29, risultati in `results/d144/` (`scripts/d144_result.py`), tabelle
   `d144_rates`, `d144_tests`, `d144_repeat`. RQ1 e RQ4 nessuna differenza; RQ5 le
   dimensioni si separano (GPT-5.2 più metodo del libro, Llama con retrieval più
   programma e più perché); RQ2 descrittivo. I giudici cambiano esito sul 3-8% di
   soluzioni identiche. Testi in rosso (`\modificato`) nei capitoli 1, 2, 4, 5, 7,
   8, 9, 10, 11 e nell'abstract, e nelle copie italiane dei capitoli 4, 5, 7, 8.

Le cifre storiche che questa sezione conteneva --- le sonde di emissione, le prime
run di RQ3, le misure da cui sono nate le decisioni --- sono nelle decisioni
stesse e nella versione lunga di questo file (`git show 5e00331:docs/STATO.md`).

**Tre cifre del capitolo 3 erano vecchie e sono state corrette il 2026-09-19**
(sotto-risposte U-MATH 274, opachi 103, varianti UGMathBench 1.493): lo
spostamento veniva da D72 e dal CSV rigenerato. Erano sopravvissute perché una
run di `corpus_stats` vecchia concordava con un testo altrettanto vecchio, e la
CI era rossa sul lint. Chiuse le due cause: `ruff` è fissato, e
`verify_prose.py` rifiuta una run più vecchia del codice che descrive.

---

## 3. Le cifre

| | |
|---|---|
| Test | **3505**<!--verify:tests_collected-->, `ruff` e `mypy --strict` puliti |
| Codice | 83<!--verify:src_python_files--> moduli, 145<!--verify:test_files--> file di test |
| Decisioni | 145<!--verify:decisions_recorded--> registrate, 1<!--verify:decisions_pending--> voce `P` --- P9, **ritirata in D102 il 2026-09-14**: il conteggio guarda l'intestazione, non lo stato |
| Verificatore | 35<!--verify:claim_kinds_supported--> tipi di claim su 36<!--verify:claim_kinds_total-->; solo `OTHER` si astiene |
| Eval set GAL | 312<!--verify:gal_items--> item, 307<!--verify:gal_with_solution--> con soluzione, 287<!--verify:gal_with_syllabus_refs--> con riferimenti risolti, 312<!--verify:gal_stratified--> stratificati e **firmati** (2026-09-04) |
| Checklist | 261<!--verify:checklist_entries--> voci, `provenance: instructor` **firmate il 2026-09-07** (da me, non dalla docente: l'argomento e il suo limite stanno in `validation.yaml`); copre 14<!--verify:theory_book_named_results--> dei 110<!--verify:theory_book_stated_results--> risultati della teoria |
| Retrieval | `BAAI/bge-m3` pinnato (rev. `5617a9f6`), indice esatto numpy, 8.192 token di contesto |
| RQ1, retrieval | taglia fissa davanti a ogni budget e cut-off sotto `bge-m3` e `arctic-embed-l-v2.0`; fixed/`unit_atomic` 5,76× con bge a 1.024/k5, **2,41×** con arctic nella stessa cella; fixed/`unit_overflow` **1,01×** con bge a 2.048/k10 (D81, D87) |
| RQ1, livello | unit recall e **hit rate** accanto (D96), `bge-m3`, budget 2.048: 0,104 (0,22) a k=5, 0,297 (0,50) a k=20, 0,531 (0,80) a k=50 per la taglia fissa. Il hit rate e' circa il doppio della recall perche' un item giudica 3,35 unita' |
| RQ1, a valle | giudice, fully verifiable, `bge-m3`: bracci e controllo senza retrieval fra **0,774 e 0,867** in quattro celle (1.024/k5, 2.048/k5, 2.048/k20 a 8.000 e a 28.000 caratteri), ±0,03 su 152–172 decisi; nessun ordinamento sopravvive fra i budget, e a 2.048 la taglia fissa è ultima in tutte e tre le celle (D91, D95) |
| Giudizi rilevanza | 287/312 item, 230 unità, `provenance: author_citations`; 25 esclusi in 3 ragioni |
| Attribuzione | 11<!--verify:attribution_cues_it--> segnali (it) + 11<!--verify:attribution_cues_en--> (en), `draft`: rivisti sul corpus, non sulla prosa generata |
| U-MATH | 180<!--verify:umath_items_total--> item, 30<!--verify:umath_image_excluded--> esclusi (figura) → 150<!--verify:umath_scored--> scorati, 274<!--verify:umath_sub_answers--> sotto-risposte; stratificati e firmati (2026-09-05) |
| UGMathBench | 498<!--verify:ugmath_items--> item, 1.493<!--verify:ugmath_variants--> varianti (3<!--verify:ugmath_variants_malformed--> malformate), 7.512<!--verify:ugmath_sub_answers--> sotto-risposte; stratificate tutte, firmate (2026-09-05) |
| Corpus | esercizi 961.604<!--verify:exercise_book_characters--> char / 493<!--verify:exercise_book_labels--> label / 2.687<!--verify:exercise_book_refs--> rif; teoria 107.304<!--verify:theory_book_characters--> char; **totale 1.068.908<!--verify:corpus_characters_total--> char** |

Contato con il tokenizer di Nemotron (`scripts/rq4_corpus_tokens.py`), il corpus
è 401.951<!--verify:corpus_tokens_full--> token intero e
175.649<!--verify:corpus_tokens_without_solutions--> senza soluzioni svolte, che è
quello che riceve il braccio long-context di RQ4 (D109): **non** entra in 128k,
entra nella finestra di default di Nemotron (262.144). La stima 267–356k che stava
qui era sbagliata, e riferita al corpus sbagliato. Conta dove RQ4 tocca RQ5 (D40).

---

## 4. Verificalo da solo

```bash
python scripts/verify_prose.py --strict   # ogni cifra marcata qui sopra
python -m pytest                          # il conteggio dei test
ruff check . && mypy --strict src         # pulizia
python scripts/corpus_stats.py            # le cifre del corpus, dalla fonte
python -m pytest tests/test_decisions_consistency.py   # codice e DECISIONS.md allineati
```

Se una cifra non corrisponde all'output, **ha ragione l'output**: è questo file
che va aggiornato, non il contrario.

---

## 5. La salute del codice, misurata

*Aggiunta il 3 settembre 2026, dopo una settimana di audit. Serve a rispondere a
una domanda precisa — «se il codice non è gonfio, perché a ogni controllo esce
un problema?» — con dei numeri invece che con un'impressione. **Ogni cifra qui
sotto è ricalcolata da `scripts/verify_prose.py`**: se una è sbagliata, il test
fallisce.*

### 5.1 Non è gonfio, e questo va detto per primo

| | |
|---|---|
| Righe di codice in `src/` | 13290<!--verify:src_code_lines--> |
| Righe di prosa (docstring + commenti) | 8150<!--verify:src_prose_lines--> |
| Funzioni | 706<!--verify:src_functions--> |
| Lunghezza mediana di una funzione | 8<!--verify:src_function_median--> righe |
| p90 | 42<!--verify:src_function_p90--> righe |
| `main()` più lungo negli script | 112<!--verify:longest_script_main--> righe |

Il rapporto prosa/codice è alto **di proposito**: questo repository registra il
*perché*, e quella non è logica da semplificare.

**Duplicazione: nessuna che non sia una tabella di dispatch o una firma di
protocollo.** Attenzione però al modo in cui è stata misurata, perché la prima
misura era sbagliata: confrontava righe *identiche*, e così non vide quattordici
copie quasi uguali di `ComponentProvenance`. Rifatta sulla **forma** (AST
normalizzato) trova 23 funzioni in 10 forme ripetute, quasi tutte in
`verification/dispatch.py`, dove essere parallele è il punto.

### 5.2 Complessità: dove resta, e perché

| | |
|---|---|
| Funzioni sopra complessità 8 in `verification/` | 16<!--verify:complex_verification--> |
| Altrove in `src/` | 7<!--verify:complex_elsewhere--> |

Quelle in `verification/` **restano**, e non è pigrizia: ogni ramo è un caso
matematico diverso con un verdetto corretto diverso, e spezzarle sparpaglia la
decisione invece di semplificarla. Le altre sono catene di validazione in
caricatori di file; sono la coda di un lavoro fatto, non un debito ignorato.

La quinta è arrivata il 2026-09-09 e non è una delle due categorie:
`evaluation/consistency._same` confronta due risposte alla stessa domanda e ha
un ramo per forma di risposta --- autovalori come multiinsieme, scalari,
liste --- ciascuno con un confronto corretto diverso. È l'argomento di
`verification/` applicato altrove, ed è salita nel conteggio non perché sia
stata scritta ora ma perché è **uscita da uno script ed entrata in `src/`**: il
codice non è cambiato, l'ha misurato qualcuno per la prima volta.

**La soglia è ora imposta da `ruff` (`C901`, max 12)** e non solo consigliata,
con le quattro esenzioni per file dichiarate in `pyproject.toml` con la ragione.
È un cricchetto: la complessità non può rientrare in silenzio. Le due cifre qui
sopra sono invece misurate a soglia 8 e **`--isolated`**, cioè ignorando la
configurazione del progetto — altrimenti misurerebbero la *policy* invece del
codice, e scenderebbero da 15 a 8 nel momento in cui si scrivono le esenzioni.

### 5.3 Perché a ogni controllo esce qualcosa

Quindici scoperte in una settimana, e la loro **classificazione** è la risposta:

- **sette sono regole dichiarate e mai verificate.** Una guardia anti-corpus che
  copriva un file su quattro; un'altra verificata cercando una stringa nel
  sorgente; le tre metriche di allineamento senza alcun test; il namespace chiuso
  su cui poggia D14; l'identità contabile della tally di emissione; due conteggi
  stantii nella sezione di `DECISIONS.md` sulle cose che sembrano difetti. **Non si eliminano con un refactor**: sono poche
  righe ciascuna, ed esistevano perché nessuno aveva mai posto quella domanda.
- **otto sono difetti logici veri.** Il tetto delle coppie non spazzato con il
  budget; `_protected` che spegneva la regola sulle catene; il manifest senza il
  chunker; il rifiuto per worktree sporco che arrivava dopo un quarto d'ora di
  CPU; un claim senza verdetto scartato in silenzio (e con lui D3); un item
  UGMathBench con zero varianti riportato come fallito; un nome del syllabus
  nella forma Unicode sbagliata contato come fuori programma; la copertura
  dichiarata totale dell'estrattore.
- **uno è un numero sbagliato**: la mediana delle coppie teorema-dimostrazione,
  1.038 invece di 750. Ora coperto da una sonda.

**I difetti non sono distribuiti per età.** I file coinvolti vanno dal 6 al 31
agosto, cioè tutto l'arco del progetto: l'ipotesi comoda «è il codice nuovo,
scritto di fretta» non regge ai dati. Quello che hanno in comune è un'altra
cosa: quasi tutti stanno **nelle giunture fra componenti**, non dentro una
funzione. Un claim che non riceve verdetto, un parametro che lo sweep riscrive
e uno che non riscrive, un item senza varianti, un nome in un'altra codifica.

Questo è un argomento **contro** più refactoring, non a favore: spezzare funzioni
crea più giunture. Ciò che prende i difetti di giuntura sono le proprietà e gli
invarianti — `claims + gaps == n_sub_answers`, un contatore per passo, soffitto
1.000 in ogni braccio — non funzioni più piccole.

### 5.4 Cosa è stato controllato e non ha dato niente

Un'assenza misurata vale quanto una scoperta, e queste vanno registrate o
qualcuno rifarà il lavoro:

- **il nucleo del chunking**, 400 prove con unità sovrapposte, annidate, di
  lunghezza zero e fuori ordine, contro tutti e tre i chunker;
- **la regola D3**, associatività, commutatività, idempotenza e monotonia su ogni
  tripla di esiti;
- **la decisione di nullità del CAS**, con espressioni che *sono* zero ma il cui
  albero dice di no (`√2+√3−√(5+2√6)`, `e^{iπ}+1`);
- **il parser dei leaf**, contro injection, shadowing dei built-in di SymPy e
  bombe computazionali;
- **il lato emissione**, 23 risposte malformate e 10 forme multi-risposta;
- **il formato di wire**, 25 corpi ostili dall'endpoint;
- **la barriera D1**, 15 vie diverse per estrarre uno scalare dal report.

E **un falso allarme**, che è il dato più utile di tutti: due claim con lo stesso
id sembravano poter cancellare un REFUTED. Non possono: `Solution` li rifiuta
alla costruzione, con un docstring che descrive esattamente quel fallimento,
chiuso l'8 agosto da un audit precedente. Il difetto era nel mio probe, che
aggirava la guardia.

### 5.5 Dove era buio, e che cosa ci si è trovato (2026-10-04)

Questa sezione elencava i moduli che l'audit non aveva coperto. Sono stati letti
tutti, seguendo ogni chiamante fino alle cifre della tesi.

- **`verification/`, le funzioni `check_*`**: ora hanno test di proprietà
  (`tests/test_verification_properties.py`). Su matrici generate con un seme fisso,
  e con il valore vero calcolato a parte (formula di Leibniz, eliminazione su
  `Fraction`, mai la stessa routine di SymPy), un'asserzione vera deve uscire
  VERIFIED e una falsa REFUTED. Copre diciotto tipi: determinante, traccia, rango,
  nullità, invertibilità, inversa, autovalori, polinomio caratteristico,
  autovettori, diagonalizzabilità, indipendenza, dimensione, appartenenza, base e
  generatori, equivalenza per righe, sistemi lineari, uguaglianza negata. **Nessun
  esito sbagliato.** Restano fuori la geometria, le forme bilineari, le coniche e
  i valori dei parametri.
- **`evaluation/attribution.py`: un difetto, e una cifra della tesi corretta.** Gli
  indizi numerati scrivevano `\d`, e il confine di parola in coda non cade fra due
  cifre: «Proposizione 98» non contava. Il ciclo passa da 2 a 3 soluzioni
  attribuite (capitolo 10, D129).
- **`scripts/automatic_coding_result.py`: un difetto che nessuna cifra portava.**
  Le caselle decise dall'autore dove la regola era indecisa si rileggevano come
  decisioni della regola; rifacendo la run l'accordo confrontava l'autore con se
  stesso (D129).
- **`evaluation/aggregation.py`, `evaluation/relevance.py`, `config.py`,
  `corpus_manifest.py`: puliti.** I duplicati che `aggregate_correctness`
  conterebbe due volte non gli arrivano: i lettori delle checkpoint tengono
  l'ultima riga per item.
- **`manifest.py`: un punto aperto, non un difetto trovato in una cifra.**
  `ResultsWriter` scrive il manifest in una cartella che esiste già senza
  svuotarla, e alcuni script derivano il `run_id` dalla configurazione. Una run
  rifatta che scrive meno file lascerebbe i vecchi sotto il manifest nuovo. Oggi
  ogni script riscrive gli stessi file, quindi non succede; se cambia, va
  rifiutata la cartella non vuota.
