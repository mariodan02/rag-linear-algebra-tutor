# linalg-rag

Questo è il codice della mia tesi magistrale in Ingegneria Informatica
all'Università di Salerno, *Retrieval-Augmented LLMs for Linear Algebra Education:
Agentic Architecture and Symbolic Verification* (relatori prof.ssa Giovannina
Albano e prof. Nicola Capuano, a.a. 2025/2026).

Il sistema risolve gli esercizi di algebra lineare del corso di Geometria, Algebra
e Logica (GAL). Per ogni esercizio cerca nei due libri del corso il materiale
utile, scrive la soluzione a passi e prova a tradurre ogni passo in
un'asserzione formale, che poi controlla con SymPy. Quello che SymPy non riesce a
decidere lo valuta un secondo modello, che fa da validatore. Se un passo risulta
sbagliato, l'agente riscrive la soluzione da quel punto.

![(a) RAG classico: pipeline fissa, un solo retrieval e una sola generazione, senza verifica. (b) L'architettura agentica della tesi: l'agente decide se e cosa cercare, il generatore scrive passi con un'asserzione ciascuno, SymPy li verifica e un passo confutato fa riscrivere la soluzione da quel punto; il validatore LLM misura soltanto.](docs/figures/agentic_architecture.png)

Qui spiego come installarlo, come farlo girare e come rifare gli esperimenti
della tesi. Le motivazioni delle scelte sono in
[`docs/DECISIONS.md`](docs/DECISIONS.md): nel codice sono citate con un numero
(D1, D45, ...), che corrisponde a una voce di quel file.

## Le domande di ricerca

| | Domanda | Capitolo |
|---|---|---|
| RQ1 | Il chunking che segue la struttura del libro funziona meglio di quello a dimensione fissa? | 7 |
| RQ2 | Un agente che verifica e rigenera sbaglia meno di una pipeline a passata singola, e quanto costa? | 8 |
| RQ3 | La verifica simbolica passo per passo trova errori che il validatore non vede? | 6 |
| RQ4 | Mettere tutto il corso nel contesto è competitivo con il retrieval? | 9 |
| RQ5 | Retrieval e verifica riducono il divario fra un modello aperto e uno commerciale? | 9 |

Il capitolo 10 misura l'allineamento al corso e la qualità didattica delle
soluzioni. Gli esiti di tutte le domande sono riassunti in
[`docs/STATO.md`](docs/STATO.md), insieme alle cifre del corpus e del codice.

## Gli esiti

Gli esperimenti usano i 312 esercizi del corso e due benchmark esterni (U-MATH e
UGMathBench). Le accuratezze sono calcolate sullo strato degli esercizi
pienamente verificabili, sugli item che lo strumento ha deciso, e i due strumenti
non vengono mai mediati: il verificatore SymPy certifica, il validatore LLM
giudica. Una differenza conta solo se supera due errori standard combinati, con
un criterio fissato prima di leggere i risultati.

- **Verifica simbolica e validatore (RQ3).** Non si sostituiscono. Il
  verificatore decide 466 passi su 1.721; il validatore li giudica quasi tutti.
  In 55 soluzioni il validatore ha accettato il ragionamento anche se il
  verificatore aveva refutato una delle asserzioni. Nella revisione a mano
  nessuna asserzione refutata era vera così come scritta; molte, però, erano un
  passo tradotto nell'asserzione sbagliata e non un errore della soluzione.
- **Chunking (RQ1).** Il chunking a dimensione fissa resta davanti a quelli
  strutturati in quasi tutte le celle: con budget di 2.048 caratteri, unit recall
  nei primi cinque risultati 0,104 contro 0,067–0,096. L'ordine regge con un
  secondo modello di embedding. Sulla correttezza delle risposte i quattro bracci
  non si separano tra loro né dalla configurazione senza retrieval.
- **La query (RQ1).** Quello che limita il retrieval è la query, non il chunking.
  Se il modello riscrive prima l'esercizio come query che nomina i concetti
  necessari, la unit recall nei primi venti risultati sale da 0,297 a 0,560, e
  almeno un'unità rilevante viene trovata per lo 0,805 degli esercizi. Le
  soluzioni però non risultano corrette più spesso.
- **Il ciclo agentico (RQ2).** Verificare ogni passo e rigenerare non fa
  accettare più soluzioni al validatore: 0,795 con il ciclo contro 0,796 con la
  passata singola, a 21 secondi per esercizio invece di 14. Sale invece la quota
  di risposte finali certificate dal verificatore, da 0,619 a 0,816 dopo una
  rigenerazione, ma il verificatore è anche il segnale che il ciclo ottimizza.
  Con Llama-3.3-70B e Qwen3-235B-A22B come generatori l'esito è lo stesso.
- **Contesto lungo contro retrieval (RQ4).** Con i due libri nel contesto il
  validatore accetta lo 0,662 delle soluzioni, contro 0,789 con il retrieval e
  0,836 senza contesto. Il prompt mediano passa da 42.054 a 202.563 token, e il
  costo per esercizio da 0,0041 a 0,0176 dollari. Spostare il materiale
  rilevante all'inizio, a metà o alla fine del contesto non fa differenze
  misurabili.
- **Modelli aperti e commerciali (RQ5).** Secondo il verificatore GPT-5.2 è
  davanti a Llama-3.3-70B di 0,408–0,433, a seconda di come si contano gli
  esercizi che il modello più piccolo non riesce a risolvere, e il retrieval non
  riduce questo divario. Il verdetto fissato in anticipo è sospeso, perché i due
  modelli falliscono con frequenze diverse; un'analisi di sensibilità, progettata
  dopo, dà lo stesso esito sotto entrambi i trattamenti. Qwen3-235B-A22B
  raggiunge GPT-5.2 secondo il validatore (0,901 contro 0,938), ma non secondo il
  verificatore.
- **Allineamento e qualità didattica (capitolo 10).** Le soluzioni usano i
  risultati e i simboli del corso, tranne le matrici, scritte tra parentesi
  quadre. Con il retrieval Llama-3.3-70B segue il metodo della soluzione del
  libro nello 0,479 dei casi contro lo 0,352 senza (McNemar esatto,
  p = 0,0003); per il generatore principale la direzione è la stessa ma entro il
  caso (0,512 contro 0,475). Nella pipeline fissa lo 0,37 delle soluzioni dice in
  modo esplicito perché fa la maggior parte dei passi.

In sintesi, i tre strumenti danno letture che non si sostituiscono, e
l'intervento pensato per migliorare l'affidabilità ha spostato al massimo la
lettura del verificatore. Per chi progetta un sistema simile: tenere il
retrieval con il generatore principale, dove non costa correttezza
rilevabile; con un generatore debole conta più un modello migliore che più
contesto; usare il ciclo verifica-e-rigenera solo dove servono risposte finali
certificate; preferire il retrieval al corso intero nel contesto, che è meno
corretto e costa circa quattro volte tanto.

Lo schema del sistema, in breve:

```
libri LaTeX → estrazione → chunk → indice (bge-m3)
                                       │
esercizio → agente: cerca nel libro ───┘
              │
              ▼
generatore: passi → asserzioni formali → SymPy decide ogni passo
              ▲                                  │
              └──── riscrive dal passo refutato ─┘
              │
              ▼
validatore LLM → punteggi per strato e per strumento → report → tabelle
```

## Cosa c'è nel repository

- `src/linalg_rag/`: il sistema. Un sottopacchetto per fase: `ingestion`,
  `chunking`, `retrieval`, `generation`, `verification`, `models`, `agent`,
  `evaluation`.
- `experiments/`: un file YAML per ogni braccio sperimentale.
- `scripts/`: gli script per lanciare le run, leggerle e generare le tabelle.
- `eval_sets/`: item, strati di verificabilità, checklist del programma, rubriche.
- `prompts/`: i prompt del generatore e dell'agente.
- `data/`: `MANIFEST.md` con provenienza e SHA-256 dei sorgenti, e in `raw/` un
  README che dice dove prenderli.
- `webapp/`: la web app.
- `tests/`: i test.
- `docs/`: decisioni, stato del lavoro, protocollo di annotazione, indice delle run.

Alcune cose non ci sono:

- **I due libri del corso.** Vanno messi in `data/raw/` (sotto spiego come).
- **I due benchmark** (U-MATH e UGMathBench). Si scaricano dal Hugging Face Hub
  con `scripts/prepare_datasets.py` (sotto spiego come).
- **I job Slurm** (`hpc/`) e gli script dei tunnel della web app. Servivano solo
  sul cluster dell'Università. I comandi `sbatch` che trovate più sotto
  documentano come ho lanciato le run.
- **I file derivati dai libri**: `data/extracted/`, i testi degli esercizi in
  `eval_sets/gal/problems/` e `solutions/`, le riformulazioni delle query. Si
  rigenerano con gli script. Li tengo fuori da git perché una copia committata,
  se il libro cambia, smette di corrispondergli senza che nessuno se ne accorga.
- **Le uscite delle run** (`results/`). L'elenco delle run usate nella tesi è in
  [`docs/RUNS.md`](docs/RUNS.md).
- **Il sorgente LaTeX della tesi.** I test che lo leggono vengono saltati se non
  lo trovano.

`docs/RUNS.md` riporta per ogni run il commit e un tag `run/...` del mio
repository di sviluppo. Il repository pubblicato per chi continua il lavoro parte
invece da un unico commit con lo stato finale, quindi quei commit lì non ci sono.
Se rifate una run, il suo manifest registrerà il commit del vostro clone.

## Installazione

Serve Python 3.11 o successivo (sul cluster ho usato il 3.12). Per i test non
servono GPU né modelli.

```bash
git clone https://github.com/diem-theses/daniello.git linalg-rag
cd linalg-rag
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,symbolic]"
.venv/bin/python -m pytest      # i test
make check                      # ruff, mypy e test insieme
```

Le dipendenze sono divise in extra:

- `dev`: pytest, ruff (versione fissata, perché il formattatore cambia da una
  versione all'altra), mypy e quello che serve ai test;
- `symbolic`: SymPy, per il verificatore;
- `retrieval`: sentence-transformers e quindi torch, per embedding e indice. È
  pesante: io sul portatile non lo installavo e facevo girare indice ed
  embedding sul cluster;
- `data`: datasets e pandas, per riscaricare i benchmark;
- `pdf`: pdfplumber, solo per sorgenti in PDF. Nessun esperimento lo usa.

Le chiavi delle API vanno in un file `.env` nella radice, che git ignora:

```bash
cp .env.example .env
```

Nei config c'è solo il nome della variabile (per esempio `api_key_env:
OPENROUTER_API_KEY`), mai il valore.

Senza i libri o senza il sorgente della tesi una parte dei test viene saltata.
Con `pytest -rs` vedete il motivo di ognuno.

## I dati

### I libri

Vanno in `data/raw/` con questi nomi:

```
data/raw/algebra-lineare-2ndEditionVF.tex    teoria: Albano, D'Apice, Salerno, CUES 2002
data/raw/LibroEse2011_ISBNCorretto_VF.tex    esercizi: Albano, CUES 2011
```

Poi controllate che siano quelli giusti:

```bash
make manifest
```

Il comando confronta ogni file con lo SHA-256 registrato in `data/MANIFEST.md`.
I file sono in ISO-8859-1 con fine riga CRLF: non convertiteli, altrimenti il
controllo fallisce e cambiano tutti gli offset dei chunk.

### I benchmark

Sono U-MATH (parte di algebra) e UGMathBench (algebra lineare). Non sono nel
repository: vanno in `data/raw/` come `umath_algebra_test.csv` e
`ugmath_linear_algebra_test.csv`. In `data/MANIFEST.md` c'è la revisione
dell'Hugging Face Hub da cui vengono. Hanno le loro licenze (UGMathBench è
GPL-3.0). Per scaricarli:

```bash
.venv/bin/pip install -e ".[data]"
python scripts/prepare_datasets.py --data-dir data --force
make manifest
```

Lo script scarica la versione attuale dal Hub. Se `make manifest` segnala un
digest diverso, il dataset è cambiato nel frattempo, e il riferimento resta la
revisione registrata in `data/MANIFEST.md`.

### I file derivati

Con i libri al loro posto:

```bash
python scripts/build_gal_evalset.py --data-dir data --report
python scripts/corpus_stats.py --data-dir data --results-root results --report
python scripts/verify_prose.py
```

`build_gal_evalset.py` scrive i testi di esercizi e soluzioni in
`eval_sets/gal/problems/` e `solutions/`, che servono a ogni run sul set del
corso. Rigenera anche `eval_sets/gal/items.yaml`, che deve restare identico a
quello versionato: se `git diff` mostra differenze, il libro non è quello del
manifest.

`corpus_stats.py` ricalcola le statistiche del corpus. `verify_prose.py` controlla
che le cifre scritte negli `.md` (quelle con un commento `<!--verify:...-->`)
corrispondano a quelle calcolate; va lanciato dopo `corpus_stats.py`, altrimenti
le segna come non verificabili.

Le run non usano `data/extracted/`: estraggono il testo dal sorgente ogni volta.
`scripts/extract_corpus.py` (o `make extract`) serve solo a produrre il rapporto
sull'estrazione.

### Le riformulazioni delle query

Nelle ultime celle di RQ1, in RQ2 e nei bracci con retrieval di RQ5 il retrieval
non cerca con il testo dell'esercizio ma con una sua riformulazione, scritta dal
generatore (D99). I config la leggono da qui:

```
results/reformulations/retrieval_v2_query_reformulation/d12f7678067d/reformulations.jsonl
```

È un file derivato dal libro, quindi non è nel repository. Si rigenera sul
cluster con `hpc/reformulate.sbatch`, che lancia `scripts/reformulate_queries.py
--config experiments/retrieval_v2/reformulation.yaml`. La nuova run avrà un altro
`run_id`, quindi o copiate il file nel percorso che i config si aspettano, o
cambiate il percorso nei config (e così cambia anche il loro hash). Tenete conto
che, rigenerandole, le riformulazioni non saranno identiche parola per parola.

## I modelli

Ogni modello è fissato a una revisione.

| Uso | Modello | Revisione |
|---|---|---|
| Generatore e validatore, in tutte le RQ | `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16` | `2dc98e2afe4face0e4ce40972a915c45368bd34a` |
| Embedder | `BAAI/bge-m3` | `5617a9f61b028005a4858fdac845db406aefb181` |
| Secondo embedder, RQ1 (D87) | `Snowflake/snowflake-arctic-embed-l-v2.0` | `ac6544c8a46e00af67e330e85a9028c66b8cfd9a` |
| Modello aperto piccolo, RQ5 e RQ2 | `meta-llama/Llama-3.3-70B-Instruct` | `6f6073b423013f6a7d4d9f39144961bfbfbc386b` |
| Modello aperto grande, RQ5 e RQ2 (D131) | `Qwen/Qwen3-235B-A22B-Instruct-2507-FP8` | `e156cb4efae43fbee1a1ab073f946a1377e6b969` |
| Giudice dell'aderenza al metodo del libro (D142, D144) | `Qwen/Qwen3.6-35B-A3B` | `995ad96eacd98c81ed38be0c5b274b04031597b0` |
| Modello commerciale, RQ5 (D126) | `openai/gpt-5.2-20251211` tramite OpenRouter | decisa dal fornitore |

Il codice parla con i modelli attraverso un solo backend, `chat_completions`
(`src/linalg_rag/models/chat_backend.py`), che usa il formato standard delle chat
completions. Nel config si indica dove si trova il modello:

```yaml
llm_backend:
  kind: chat_completions
  params:
    base_url: http://127.0.0.1:8000/v1
    model_id: nvidia/nemotron-3-super-120b-a12b
```

`127.0.0.1:8000` è il server vLLM che ogni job Slurm avvia sul proprio nodo. Si
può usare anche un servizio ospitato cambiando `base_url` e `model_id` e
aggiungendo `api_key_env`, ma a quel punto è un esperimento diverso: precisione e
versione del modello le sceglie il fornitore.

Le chiamate a pagamento costano: il braccio commerciale di RQ5 mi è costato circa
35 dollari in tutto (D126). Prima di lanciare una run a pagamento provatela su
pochi item con `--limit`.

Per i modelli Qwen bisogna lanciare vLLM con `--generation-config vllm` (D112),
altrimenti viene applicata una penalità di ripetizione anche a temperatura zero.

## Come si lancia una run

Ogni braccio sperimentale è un file YAML in `experiments/`. Molti config
spiegano in testa, in un commento, come vanno lanciati. Ci sono tre modi:

```bash
# senza retrieval (RQ3 e i bracci senza retrieval di RQ5)
python -m linalg_rag.experiments.run experiments/rq3_gal_final/config.yaml
python -m linalg_rag.experiments.run --dry-run <config>    # controlla il config senza scrivere niente

# con retrieval in posizione fissa (RQ1, il controllo di RQ2, i bracci con retrieval di RQ5)
python scripts/rq1_downstream.py --config <config> --size 2048 --k 20 \
    --context-characters 28000 --reformulations <file delle riformulazioni>

# il ciclo agentico (RQ2)
python scripts/rq2_agentic.py --config experiments/rq2_agentic/config.yaml
```

`rq1_downstream.py` si rifiuta di partire se i parametri della riga di comando
non coincidono con quelli scritti nel config (`extras.retrieval_cell`).

Ogni run scrive una cartella `results/<esperimento>/<run_id>/` con un
`run_manifest.json`, dove sono registrati commit, stato del worktree, hash e
copia del config, semi e modelli. I config della tesi hanno
`allow_dirty_worktree: false`, quindi con modifiche non committate la run non
parte.

Le run lunghe salvano un checkpoint dopo ogni item (D64): se una run si
interrompe, rilanciandola uguale riparte da dove era arrivata. Il checkpoint è
legato all'hash del config e non al commit, quindi se volete rifare da zero una
run già fatta, spostate prima il vecchio checkpoint.

Alcune cose possono sembrare bug ma non lo sono: una run senza strati scrive
`report: null` con il motivo (D35); il tasso di astensione è alto perché un passo
con un'asserzione verificata e una astenuta conta come astenuto (D3);
`VerificationResult` solleva un'eccezione se lo usate come booleano. L'elenco
completo è nella sezione «Cose che sembrano difetti e non lo sono» di
`docs/DECISIONS.md`.

## Rifare gli esperimenti della tesi

Tutte le run della tesi le ho fatte sul cluster HPC dell'Università, con
Nemotron servito da vLLM su quattro A100 da 80 GB. I job Slurm (`hpc/*.sbatch`)
non sono inclusi in questo repository: i comandi `sbatch` qui sotto mostrano come
ho lanciato ogni run, e ogni job eseguiva sul nodo GPU lo script Python o il
runner (`python -m linalg_rag.experiments.run <config>`) indicato. La sezione sul
cluster più sotto spiega l'ambiente. L'ordine che consiglio: prima i
dati, poi RQ3 (che fa anche da controllo senza retrieval per RQ1 e RQ2, D83), poi
le riformulazioni, poi il resto.

### RQ3 (capitolo 6)

Le tre parti, cioè il set del corso, U-MATH e UGMathBench, sono run separate:

```bash
sbatch --export=ALL,CONFIG=experiments/rq3_gal_final/config.yaml    hpc/rq3_chain.sbatch
sbatch --export=ALL,CONFIG=experiments/rq3_umath_final/config.yaml  hpc/rq3_chain.sbatch
sbatch --export=ALL,CONFIG=experiments/rq3_ugmath_final/config.yaml hpc/rq3_chain.sbatch
```

Il set del corso non finisce nelle 7 ore di un job, quindi `rq3_chain.sbatch` si
rimette in coda da solo e riparte dal checkpoint (si ferma dopo un numero massimo
di giri). Per capire quando ha finito conta le righe del checkpoint: per U-MATH e
UGMathBench aggiungete `LEG=umath` o `LEG=ugmath` e mettete in `TOTAL` il numero
di righe che quella parte deve produrre. Le altre cartelle `experiments/rq3_*`
sono prove fatte durante lo sviluppo.

Gli script di analisi (ognuno ha le istruzioni nel docstring):

- `rq3_agreement.py`: la tabella principale, CAS e validatore incrociati per strato;
- `rq3_coverage.py` e `rq3_abstentions.py`: quanto delle soluzioni il CAS riesce a
  giudicare e perché si astiene;
- `rq3_tolerance.py`: la stessa run ricalcolata con una tolleranza numerica (D34);
- `rq3_vacuous_claims.py`: le asserzioni che non potevano fallire (D104);
- `rq3_grounding_check.py` e `rq3_reformalise.py`: il controllo senza modello e
  le formalizzazioni alternative (D139);
- `rq3_audit_sheet.py` e `rq3_audit_result.py`: il foglio per la codifica a mano
  delle refutazioni e il suo confronto con la chiave (D24, D125);
- `rq3_claim_sheet.py`, `rq3_claim_result.py`, `rq3_claim_subsample.py`,
  `rq3_claim_crosscheck.py`: la codifica a livello di singola asserzione (D92, D94);
- `rejudge.py` e `rejudged_run.py`: il giudice rilanciato sugli item in cui aveva
  risposto in modo malformato (D136);
- `run_variability.py`: la variabilità fra due run dello stesso braccio (D137).

### RQ1 (capitolo 7)

La parte sul retrieval confronta quattro bracci (`baseline_fixed`,
`unit_atomic`, `unit_couples`, `unit_overflow`) su quattro budget e sei cut-off,
più due controlli. Va fatta tutta in un solo job su una sola GPU, perché i
vettori cambiano leggermente da un dispositivo all'altro.

```bash
sbatch hpc/rq1_sweep.sbatch                                                # bge-m3
sbatch --export=ALL,ARMS_DIR=experiments/rq1_embedder hpc/rq1_sweep.sbatch # secondo embedder (D87)
sbatch hpc/reformulate.sbatch      # riformulazioni (D99) e sweep con le query riformulate
```

In `experiments/retrieval_v2/` ci sono i tentativi di migliorare il retrieval
(titoli nei chunk, BM25, ricerca ibrida, riformulazione: D79, D97, D99), che
`rq1_retrieval.py --family retrieval_v2` salva in una cartella separata.

La parte a valle misura la correttezza delle soluzioni con il retrieval. Un job
per braccio e per cella:

```bash
for arm in config unit_atomic unit_couples unit_overflow; do
  sbatch --export=ALL,CONFIG=experiments/rq1_downstream/$arm.yaml,SIZE=1024,K=5 hpc/rq1_downstream.sbatch
done
```

Le altre celle sono `SIZE=2048,K=5`, `SIZE=2048,K=20`,
`SIZE=2048,K=20,CONTEXT=28000` (D95) e la stessa con
`REFORMULATIONS=<file delle riformulazioni>` (D100). I risultati si leggono con
`python scripts/rq1_downstream_report.py`, che stampa anche tutti i
denominatori, e con `scripts/rq1_downstream_conditional.py` (D101).

Le misure da cui sono partite alcune scelte si rifanno con
`rq1_overflow_evidence.py` (D75), `rq1_embedder_evidence.py` (D87),
`rq1_unit_evidence.py` (D102) e `rq1_judgement_bias.py` (D89).

### RQ2 (capitolo 8)

Tre bracci, tutti allo stesso commit (D117, D120): il controllo senza ciclo, il
ciclo che verifica ogni passo e il ciclo in cui è l'agente a scegliere cosa
verificare.

```bash
# sonde: servono a fissare i limiti del ciclo guardando solo i costi (D117, D122)
python scripts/rq2_agentic.py --probe --limit 10 --max-regenerations 3 --max-searches 3
python scripts/rq2_report.py --probes

# i tre bracci
sbatch --export=ALL,CONFIG=experiments/rq2_agentic/control.yaml,SIZE=2048,K=20,CONTEXT=28000,REFORMULATIONS=<file> \
    hpc/rq1_downstream.sbatch
sbatch --export=ALL,CONFIG=experiments/rq2_agentic/config.yaml         hpc/rq2_agentic.sbatch
sbatch --export=ALL,CONFIG=experiments/rq2_agentic/agent_verifies.yaml hpc/rq2_agentic.sbatch

# lettura dei risultati (criterio di D121)
python scripts/rq2_report.py --out results/rq2_report
python scripts/paired_tests.py
python scripts/rq2_discordant.py      # gli item su cui ciclo e controllo non sono d'accordo (D145)
```

Nel terzo braccio i passi che l'agente non sceglie vengono comunque formalizzati
e controllati dopo il ciclo, solo per calcolare il punteggio (D120). La
ripetizione con i due modelli aperti (D138) usa i config in `experiments/rq2_open/`
con `hpc/rq5_two_node.sbatch` (`MODE=agentic` per il ciclo, `MODE=downstream` per
il controllo) e si legge con `scripts/rq2_open_report.py`.

### RQ4 (capitolo 9)

```bash
python scripts/rq4_corpus_tokens.py --data-dir data --results-root results   # dimensione del corpus in token (D109)
for p in book_order relevant_first relevant_middle relevant_last; do
  sbatch --export=ALL,POSITION=$p hpc/rq4_long_context.sbatch
done
python scripts/rq4_report.py          # criterio di D115
python scripts/rq4_discordant.py
```

Il braccio con retrieval e il controllo di RQ4 sono le due run di Nemotron di
RQ5, fatte allo stesso commit (D113). Il costo in dollari usa il listino
descritto in D127 (`make_tables.py --rq4-price-list`).

### RQ5 (capitolo 9)

In `experiments/rq5_open_vs_commercial/` ci sono otto config: quattro modelli
(Nemotron, Llama-3.3-70B, Qwen3-235B, GPT-5.2), ognuno senza retrieval e con
retrieval. Validatore, prompt, verificatore e item sono gli stessi per tutti
(D111), e c'è un test che lo controlla.

- Nemotron e GPT-5.2 girano su un solo nodo, quello dove Nemotron fa anche da
  validatore. Senza retrieval si usa il runner (`python -m
  linalg_rag.experiments.run <config>`, per esempio con `hpc/rq3_chain.sbatch` e
  `CONFIG=<config>`), con retrieval `hpc/rq1_downstream.sbatch` nella cella di
  D100. GPT-5.2 passa da OpenRouter, quindi serve `OPENROUTER_API_KEY` nel
  `.env`; i nodi GPU possono uscire su internet.
- Llama e Qwen3 hanno bisogno di un secondo nodo, perché Nemotron occupa da solo
  le quattro GPU del primo: si usa `hpc/rq5_two_node.sbatch` con `MODE=runner`
  (senza retrieval) o `MODE=downstream` (con retrieval), e per Qwen3 si
  impostano `GEN_REPO` e `GEN_REV`.
- Prima di usare un modello nuovo come generatore va fatta la sonda di D112
  (`scripts/emission_probe.py`, sul cluster con `hpc/probe.sbatch`): se inventa
  più asserzioni di Nemotron, viene escluso.

```bash
python scripts/rq5_report.py --out results/rq5_report   # criterio di D116
```

### Allineamento e qualità didattica (capitolo 10)

Queste misure sono automatiche, e le ho validate su dieci soluzioni codificate a
mano senza sapere da quale braccio venissero (D129, D130):

- fondatezza: `scripts/groundedness_ragas.py` (RAGAS);
- notazione: `scripts/notation_rules.py` (regole, senza modello);
- conformità al programma: `scripts/syllabus_judge.py`, rispetto a
  `eval_sets/syllabus/checklist.yaml`;
- attribuzione: `src/linalg_rag/evaluation/attribution.py` (D37);
- qualità didattica: `scripts/didactic_judge.py`, con la griglia in
  `eval_sets/didactic/rubric.yaml`;
- aderenza al metodo del libro: `scripts/method_judge.py` (D142).

Il procedimento è questo. Si preparano i fogli a partire dalle run
(`didactic_sheet.py`, `alignment_sheet.py`, `method_sheet.py`,
`validation_subset.py`), si lanciano i giudici sul cluster
(`hpc/codifica_automatica.sbatch` con `MODE=fondatezza`, `didattica`,
`programma`, `entrambe` o `metodo`, e `hpc/d144_giudici.sbatch` per applicare le
stesse misure alle run di RQ1, RQ2, RQ4 e RQ5, D144), si fa la codifica a mano
nella pagina generata da `coding_page.py` e infine si leggono i risultati con
`automatic_coding_result.py`, `alignment_result.py`, `didactic_result.py`,
`method_result.py` e `d144_result.py`. Le opzioni di ciascuno script sono nel suo
docstring. I fogli contengono testo dei libri, quindi non sono nel repository. Il
protocollo per la codifica a mano è in
[`docs/ANNOTATION-PROTOCOL.md`](docs/ANNOTATION-PROTOCOL.md).

### Tabelle e figure

```bash
python scripts/make_tables.py --results-root results --out docs/tables
python scripts/make_figures.py --rq1-root results/rq1 \
    --rq2-report-root results/rq2_report --rq5-report-root results/rq5_report
python scripts/run_index.py      # rigenera docs/RUNS.md dai manifest
```

Le tabelle della tesi le ho sempre generate così, mai scritte a mano. Le cartelle
che `make_tables.py` legge si possono cambiare con le sue opzioni (`--help`).

## Il cluster HPC dell'Università

Queste sono le cose che mi sono servite per lavorare sul cluster. Gli script
`hpc/` di cui si parla non sono inclusi in questo repository.

### Accesso

Serve un progetto HPC, che si ottiene con un ticket di allocazione e dà un
account e una QOS Slurm, più le credenziali di ateneo.

- VPN: FortiClient sul gateway `vpn.unisa.it`, porta `10443`, con SSO. Mi collegavo
  con `forticlient-cli vpn connect UNISA`. Su Fedora ha funzionato solo il client
  "VPN-only" 7.4.3 scaricato dal sito di Fortinet e installato con
  `rpm -i --nodigest --nofiledigest`; il pacchetto del repository `dnf` di
  Fortinet installa un agente diverso, che non permette il tunnel personale. L'SSO
  si attiva dall'interfaccia grafica (`forticlient-cli gui`).
- Login: `ssh '<utente>@studenti.unisa.it@lnode.hpc.unisa.it'`. L'utente è
  l'indirizzo completo di ateneo, quindi ci sono due `@`. Il nome `lnode` punta a
  due nodi di login diversi, alternati: conviene tenere aperta una sola
  connessione (`ControlMaster`) e non far girare niente di pesante sul nodo di
  login.
- Slurm: prima `module load slurm/slurm/23.11.10` (oppure usate una shell di
  login, `bash -lc`). La partizione GPU è `gpuq`: nodi con quattro A100 da 80 GB,
  7 ore al massimo per job.

### Cartelle e ambienti

Gli script si aspettano questa struttura sotto una cartella base. Il valore
predefinito è la mia cartella; voi impostate la vostra con `BASE`:

```
$BASE/repo         il clone del repository
$BASE/venv         vLLM e il pacchetto
$BASE/envs/embed   sentence-transformers e il pacchetto
$BASE/envs/ragas   ragas e openai, per i giudici del capitolo 10
$BASE/hf_cache     i pesi dei modelli (HF_HOME)
$BASE/logs         i log dei job
```

La cartella del progetto è condivisa con gli altri membri del gruppo, quindi
usate `umask 077` e date alla vostra cartella il vostro nome. Sul nodo di login il
Python di sistema non permette di creare venv, per cui gli ambienti li ho creati
con conda:

```bash
umask 077
module load anaconda/3
conda create -y -p $BASE/venv python=3.12
$BASE/venv/bin/python -m pip install vllm==0.28.0        # la versione che ho usato (D112)
$BASE/venv/bin/python -m pip install -e "$BASE/repo[symbolic]"
conda create -y -p $BASE/envs/embed python=3.12
$BASE/envs/embed/bin/python -m pip install -e "$BASE/repo[retrieval,symbolic]"
conda create -y -p $BASE/envs/ragas python=3.12
$BASE/envs/ragas/bin/python -m pip install ragas openai pyyaml
```

vLLM e l'embedder stanno in due ambienti diversi perché vLLM richiede una sua
versione di torch. Le installazioni lunghe fatele dentro `tmux`: il nodo di login
termina i processi staccati dalla sessione (per esempio con `nohup ... &`), e
un'installazione interrotta a metà può lasciare l'ambiente rotto. In quel caso
conviene cancellarlo e ricrearlo.

### Scaricare i modelli

Dal nodo di login, dentro `tmux`, una volta sola e alla revisione indicata sopra:

```bash
umask 077
export HF_HOME=$BASE/hf_cache HF_HUB_DISABLE_XET=1
hf download nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16 \
    --revision 2dc98e2afe4face0e4ce40972a915c45368bd34a
```

Senza `HF_HUB_DISABLE_XET=1` il download si interrompe con l'errore "Too many
open files". Per Llama bisogna prima chiedere l'accesso su Hugging Face e fare
il login con `hf auth login`; il token resta sotto `HF_HOME`, non va mai messo
nel repository. I pesi occupano centinaia di GB, quindi vanno nella cartella del
progetto e non nella home. I job poi girano con `HF_HUB_OFFLINE=1`.

### Lanciare i job

Nei miei script le righe `#SBATCH` contenevano account, QOS e cartella dei log
del mio progetto. Si possono sovrascrivere da riga di comando:

```bash
sbatch --account=<account> --qos=<qos> --output=$BASE/logs/%x_%j.out \
    --export=ALL,BASE=$BASE,CONFIG=experiments/rq3_gal_final/config.yaml hpc/rq3_chain.sbatch
squeue -u $USER
```

Qualche consiglio pratico:

- un job usa il clone così com'è nel momento in cui parte, non quando entra in
  coda. Quindi non aggiornate il clone finché ci sono job in attesa, e se un
  esperimento deve restare fermo a un commit usate un clone separato;
- il clone deve essere pulito, perché i config hanno `allow_dirty_worktree:
  false`;
- gli script controllano le dipendenze prima di caricare il modello, così un
  errore lo vedete subito e non dopo dieci minuti di caricamento;
- per le run che superano le 7 ore si lancia un secondo job con
  `--dependency=afterany:<id del primo>`, che riparte dal checkpoint, oppure si
  usa `rq3_chain.sbatch`, che si rimette in coda da solo. Non togliete il limite
  di giri: un job che si rilancia all'infinito su un cluster condiviso rischia di
  far sospendere l'account;
- il cluster è usato da molti progetti: controllate la coda al massimo una volta
  al minuto.

## La web app

In `webapp/` c'è una web app costruita sugli stessi componenti: con *Risolvi* il
sistema scrive una soluzione verificata passo per passo, con *Controlla la mia
soluzione* ed *Esercitati* verifica la soluzione di uno studente. È un pacchetto
separato (`linalg_solver`, backend FastAPI e frontend React) che usa
`linalg_rag`. I suoi test si lanciano con `python -m pytest webapp`. Installazione
e avvio sono spiegati in [`webapp/README.md`](webapp/README.md). La web app non
produce nessuno dei risultati della tesi.

Nella pagina si sceglie un esercizio del corso oppure se ne scrive uno. Con
*Risolvi* il sistema scrive la soluzione; con *Controlla* legge, passo per
passo, la soluzione scritta dallo studente:

<p>
  <img src="docs/figures/webapp-risolvi.png" alt="Scheda Risolvi: l'utente scrive un sistema lineare da risolvere" width="49%">
  <img src="docs/figures/webapp-controlla.png" alt="Scheda Controlla: l'utente scrive la propria soluzione, con un errore voluto, da far controllare" width="49%">
</p>

Ogni passo della soluzione viene letto da due strumenti separati, i cui
risultati non vengono mai sommati. SymPy certifica l'asserzione formale del passo
oppure dice che non può decidere; il giudice LLM dà un giudizio. In cima la
pagina mostra che cosa l'agente ha cercato nei libri e, per ogni tentativo del
ciclo, che cosa gli è stato detto:

<p align="center">
  <img src="docs/figures/webapp-passi.png" alt="Una soluzione letta passo per passo: riepilogo di SymPy (verificati, refutati, non decisi) e del giudice LLM, poi i passi con il verdetto di ciascuno" width="75%">
</p>

Per un passo refutato la pagina mostra l'asserzione in JSON e la spiegazione di
SymPy. Durante il ciclo questa spiegazione non torna al modello, perché spesso
contiene già il valore giusto (D114):

<p align="center">
  <img src="docs/figures/webapp-refutazione.png" alt="Dettaglio di un passo refutato: l'asserzione solution_set e la spiegazione di SymPy che il modello non ha visto" width="75%">
</p>

Per ogni esercizio si possono confrontare le soluzioni registrate dei quattro
generatori (Nemotron 3 Super, Llama 3.3 70B, Qwen3 235B e GPT-5.2) nelle
configurazioni di RQ2 e RQ5:

<p align="center">
  <img src="docs/figures/webapp-modelli.png" alt="Selettore delle soluzioni registrate per modello e configurazione" width="75%">
</p>

## Documenti

- [`docs/DECISIONS.md`](docs/DECISIONS.md): tutte le decisioni prese, con la
  motivazione. È scritto un po' in inglese e un po' in italiano, nell'ordine in cui
  le decisioni sono state prese; in fondo ci sono le domande rimaste aperte e le
  cose che sembrano difetti ma non lo sono.
- [`docs/STATO.md`](docs/STATO.md): dove si è arrivati per ogni domanda di
  ricerca, con le cifre del corpus e del codice.
- [`docs/ANNOTATION-PROTOCOL.md`](docs/ANNOTATION-PROTOCOL.md): il protocollo per
  la codifica a mano.
- [`data/MANIFEST.md`](data/MANIFEST.md): provenienza e checksum dei dati.
- [`docs/RUNS.md`](docs/RUNS.md): l'elenco delle run, generato da
  `scripts/run_index.py`.

Due regole che ho seguito in tutto il lavoro e che vi consiglio di mantenere: la
correttezza si riporta sempre separata per strato di verificabilità e per
strumento (CAS o validatore), senza mai farne una media; e quando un passo
contiene più asserzioni conta l'esito peggiore, nell'ordine refutato, errore,
astenuto, verificato (D3). Inoltre il criterio con cui leggere una run l'ho
sempre fissato prima di guardarne i risultati.

## Come citare

```bibtex
@mastersthesis{daniello2026linalgrag,
  author = {D'Aniello, Mario},
  title  = {Retrieval-Augmented {LLMs} for Linear Algebra Education:
            Agentic Architecture and Symbolic Verification},
  school = {University of Salerno, Department of Information and Electrical
            Engineering and Applied Mathematics},
  type   = {Master's thesis in Computer Engineering},
  year   = {2026},
  url    = {https://github.com/mariodan02/rag-linear-algebra-tutor}
}
```

## Licenza

Il codice è distribuito con licenza MIT (vedi `LICENSE`). I due benchmark hanno
le loro licenze, e i libri del corso non sono inclusi.
