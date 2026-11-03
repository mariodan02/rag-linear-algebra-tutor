# Solver e checker di algebra lineare (la web app)

È il sistema che uno studente può usare, costruito sugli stessi componenti che
le run misurano. **Niente di quello che mostra entra nella tesi**: le cifre
della tesi vengono dalle run registrate e da `scripts/make_tables.py`, e l'app
non scrive risultati.

## Perché sta in `webapp/` e non in `src/`

Il Capitolo 5 e `docs/STATO.md` riportano cifre sul codice del sistema (righe,
funzioni, test raccolti), ricalcolate da `scripts/verify_prose.py`. Codice
dell'app dentro `src/` o test dentro `tests/` le sposterebbe senza che il
sistema sia cambiato. Così l'app è un pacchetto a parte (`linalg_solver`), che
importa `linalg_rag` e non gli aggiunge nulla. Ciò che serve all'app dentro il
sistema, come `RubricJudge.judge`, entra in `src/` con un commit suo, e le cifre
si aggiornano in quel commit.

```
webapp/
  backend/linalg_solver/   la logica (funzioni pure, testate) e l'API FastAPI
  frontend/               la pagina: React, TypeScript, Vite, Tailwind, KaTeX
  config/solver.yaml       il braccio agentico di RQ2, salvo cinque differenze dichiarate in testa
  hpc/                    i job del cluster: Nemotron e l'API (serve_nemotron), Qwen3 o Llama (serve_generator)
  scripts/                book_markdown.py (gli script dei tunnel verso il cluster non sono inclusi)
  deploy/                 il container per la VPS
  tests/                  raccolti solo da `pytest webapp`, mai dal pytest della radice
```

## Installare e verificare

Dalla radice del repository:

```bash
pip install -e ".[dev,symbolic]"     # il sistema
pip install -e "./webapp[dev]"       # l'app
python -m pytest webapp              # i test del backend (girano dalla radice, vedi tests/conftest.py)
python -m ruff check webapp && python -m ruff format --check webapp
(cd webapp && python -m mypy)        # --strict, sul backend

cd webapp/frontend
npm install
npm run typecheck && npm test        # tipi e Vitest
npm run e2e                          # Playwright sulla pagina vera: avvia API e Vite se non girano
```

`npm run e2e` gira dove ci sono `results/` e i testi degli esercizi, cioè sulla
macchina dell'autore e non in CI; salva gli screenshot in `frontend/screenshots/`,
che git ignora perché mostrano il testo del libro.

## Avviare la pagina

```bash
uvicorn --factory linalg_solver.api:serve --port 8765   # dalla radice; documentazione su /api/docs
cd webapp/frontend && npm run dev                      # http://127.0.0.1:5173, /api va all'API su :8765
```

Così la pagina è **offline** (replay): mostra le run registrate e gli esercizi
del corso e non chiama nessun modello. Per il **live** vedi sotto.

**Per presentarla live** usavo uno script, `demo.sh`, che non è incluso in questo
repository perché funziona solo con la VPN e il cluster dell'Università. Accendeva i job che mancano sul cluster (prima, se non ne gira nessuno, porta il
clone `repo-webapp` al codice locale), aspetta che l'app sul nodo sia pronta,
apre il tunnel, serve la pagina compilata su http://127.0.0.1:8765 e la apre nel
browser. Ctrl-C chiude tutto e chiede se spegnere anche i modelli. I job sono di
7 ore e la coda di `gpuq` può durare ore: conviene lanciarlo con anticipo.

Senza VPN, o con `demo.sh --offline`, apriva la stessa pagina
**offline**: le run registrate della tesi, con passi, verdetti e tentativi, ma
nessuna domanda nuova. Se il cluster non risponde lo propone da sé. È il ripiego
per una presentazione in cui la VPN o la coda non collaborano.

## Che cosa fa la pagina

Italiano o inglese, tema chiaro o scuro, ricordati nel browser. Due schede.

**Solver.** Una modalità, un esercizio, un pulsante.

- **Risolvi** (il solver, `solver.py`): il sistema risolve l'esercizio con il ciclo di RQ2 (ricerca nel
  libro, passi, verifica di SymPy, rigenerazione dal passo refutato) e il
  giudice legge *ogni* tentativo, come nel runner (D117).
- **Controlla** (il checker, `checker.py`): lo studente incolla la sua soluzione, un passo per riga. Il
  modello formalizza i passi senza riscriverli, SymPy li verifica e il giudice li
  legge. L'esempio proposto contiene un errore voluto (`CHECK_EXAMPLES` in
  `frontend/src/examples.ts`, sei esercizi, ogni passo verificato con SymPy prima
  di scriverlo); la pagina non dice quale passo è sbagliato.
- **Esercitati** (il checker, un passo alla volta), solo live: lo studente scrive un passo alla volta e lo vede
  controllato subito (`checker.add_step`, `POST /api/live/practice`). Il modello
  formalizza solo il passo nuovo e SymPy controlla solo quello: i verdetti dei
  passi precedenti restano quelli presi, perché il budget di tempo del CAS (D34)
  potrebbe cambiarli sotto un passo che lo studente non ha toccato. Il giudice
  invece rilegge ogni volta tutta la soluzione, perché il suo giudizio su un passo
  dipende da ciò che lo precede. Il server non ricorda niente fra un passo e
  l'altro: rimanda alla pagina la soluzione formalizzata e i verdetti
  (`PracticeState`), e la pagina li rispedisce con il passo successivo. Uno stato
  falsato ingannerebbe solo chi lo manda. "Annulla l'ultimo passo" torna allo
  stato precedente senza chiamare il modello; un altro esercizio ricomincia da
  capo. Un passo al massimo 1.000 caratteri, una soluzione al massimo 30 passi.
- **L'esercizio** è uno dei 312 del libro (`catalog.py`, con argomento e strato
  curato) oppure uno scritto a mano. "Scrivilo tu" propone un esempio da un
  piccolo pool scritto per la pagina (tredici esercizi sui cinque argomenti, in
  italiano e in inglese). Nessuno di questi è curato, quindi non ha strato.
- **Più metodi**, solo live. Il modello prima pianifica i metodi davvero diversi
  (da 1 a 3, `extras.webapp.methods`, `prompts/webapp/methods.yaml`), poi risolve
  ognuno per nome con la stessa pipeline. Se la domanda chiede un metodo preciso
  ("con il metodo di Cramer") ne risolve uno solo. Un metodo che ripete in gran
  parte le frasi di uno già mostrato non compare. SymPy confronta le risposte
  finali dei metodi e la pagina dice se concordano. È una funzione
  dell'interfaccia: nessuna run la misura.
- **Come mostra un risultato.** Ogni passo ha due corsie affiancate e mai fuse:
  SymPy (verificato, refutato, non deciso con il motivo, errore, nessuna
  asserzione) e il giudice (corretto, non corretto, senza verdetto, con la sua
  motivazione). Una barra per strumento conta gli esiti sui passi totali, sempre
  con il denominatore; nessun numero li unisce. La risposta finale sta in un
  riquadro che dice se poggia su un passo refutato da SymPy o segnalato dal
  giudice. Con più metodi ogni scheda ha un pallino (verde: niente refutato né
  segnalato; rosso: segnalato) e quelle segnalate vanno in fondo. Il dettaglio di
  una refutazione che il modello non ha ricevuto (D114) sta in un riquadro con la
  sua etichetta.
- **Come ci è arrivato**: ogni tentativo del ciclo, perché è partito il
  successivo e che cosa il modello ha letto nel libro.
- **L'aiuto dal libro**, per gli esercizi del libro: i teoremi e le definizioni
  che la soluzione del libro cita, enunciati come li enuncia il libro e citati con
  libro e capitolo (`theorems.py`), e dietro un secondo clic la soluzione svolta.
  Nessun aiuto viene dal modello.
- **Gli altri modelli**: sopra la soluzione di un esercizio del libro, una
  pillola per modello con le run di RQ5 (stessa architettura, cambia solo il
  modello, pipeline fissa che verifica senza rigenerare). Per ogni modello vale
  la stessa regola: l'ultima run riportabile, mai quella in cui l'esercizio viene
  meglio.
- **Tempi**: live, un cronometro mentre il modello lavora e una tabella della
  sessione (modello, esercizio, modalità, secondi) per confrontare i modelli.

**Run**: per chi ha fatto gli esperimenti. Di default l'ultima run riportabile
di ogni modello ed esperimento, con il nome del modello letto dal config
registrato; sonde, run limitate e run superate solo a richiesta. Per ogni run:
commit, albero pulito o sporco, riportabilità, e i risultati item per item. Le
run con una checkpoint rigiudicata (D136) si leggono da quella, come nella tesi.
Niente viene cancellato da `results/`.

## Offline e live

**Offline è il default.** Senza `LINALG_SOLVER_MODE=live` *e* la chiave del
config, Risolvi su un esercizio del libro mostra la soluzione registrata dalla
run riportabile più recente di `experiments/rq2_agentic/config.yaml`, che la
pagina nomina. Scrivere un esercizio proprio o controllare una soluzione
richiede il modello: offline il pulsante è spento e la pagina dice perché. Le
rotte live rispondono 409.

**Live** (`live.py`): la pagina chiede di costruire il solver (una volta sola:
indice dei libri e bge-m3; i vettori restano poi in `data/cache/webapp/`,
`embedding_cache.py`) e ne segue lo stato. Risolvi, Controlla ed Esercitati girano **un lavoro
alla volta**, in streaming (SSE): la pagina vede ogni chiamata al modello mentre
avviene, con la fase e i secondi, poi il risultato, nella stessa forma di una run
registrata. Per un esercizio del libro il modello riceve la sorgente LaTeX, come
nelle run.

**Tutto gira sul nodo GPU; sul portatile solo la pagina.** Costruire il solver
vuole bge-m3, quindi torch, che sul portatile non si installa.
`hpc/serve_nemotron.sbatch` accende sullo stesso nodo, dal clone `repo-webapp`,
vLLM con Nemotron (solo dentro il nodo, su `127.0.0.1:8000`, il `base_url` del
braccio) e l'API del solver (su `0.0.0.0:8765`), che costruisce l'indice sulla GPU
appena il modello è pronto. Una chiave generata a ogni avvio protegge entrambi
(`LINALG_SOLVER_API_KEY`: senza, ogni `/api` risponde 401, e il job si ferma se
non è così). Dal portatile, con la VPN accesa, aprivo un tunnel SSH `localhost:8765 -> nodo:8765`
(lo script `tunnel.sh`, non incluso) e poi:

```bash
cd webapp/frontend && LINALG_SOLVER_API_KEY_FILE=~/.config/linalg-rag/solver_key npm run dev
```

Il proxy di Vite aggiunge la chiave a ogni richiesta, quindi la chiave non entra
mai nel codice della pagina. L'API offline usa la stessa porta 8765: va spenta
prima di aprire il tunnel.

**Chi scrive la soluzione.** Il giudice è sempre Nemotron, come in RQ5 (D111).
Chi scrive si sceglie nella pagina, in tutte e tre le modalità (in Controlla ed
Esercitati il modello scelto formalizza i passi dello studente, senza riscriverli):

- **Nemotron** sul cluster, il default: è il braccio della tesi.
- **Qwen3 235B o Llama 3.3 70B**, ognuno su un nodo suo:
  `sbatch --export=ALL,MODEL=qwen3 hpc/serve_generator.sbatch` (o `MODEL=llama`),
  con modello, revisione e argomenti di vLLM delle run di RQ5 (per Qwen
  `--generation-config vllm`, D112). Il job lascia nodo e chiave in
  `webapp/generators/<modello>/`; il solver li legge a ogni domanda
  (`cluster_models.py`) e la pagina offre il modello finché il job vive.
- **GPT-5.2** di RQ5 via OpenRouter (`providers.py`), con la chiave di chi usa la
  pagina: resta nella scheda del browser, viaggia nell'intestazione
  `X-Provider-Key` e vale per una sola domanda, senza finire su disco, nei log o
  negli hash. Endpoint, modello e instradamento sono quelli del config di RQ5.
  Ogni domanda costa, sulla chiave di chi la fa; i test non chiamano mai
  OpenRouter.

Con GPT-5.2 la pagina avverte che il ciclo con quel modello non è una
configurazione misurata nella tesi: RQ5 lo ha misurato con la pipeline fissa.
Con Qwen3 e Llama dice che il ciclo è misurato (capitolo 8, D138), con i passi in
italiano dove qui sono in inglese.

## Che cosa cambia rispetto al braccio di RQ2

`config/solver.yaml` è `experiments/rq2_agentic/config.yaml` riga per riga,
salvo cinque differenze, elencate in testa al file e tenute da
`tests/test_config.py`: nome ed esperimento; `allow_dirty_worktree`, perché l'app
non scrive manifest né risultati; `api_key_env` sui due backend; `max_steps: 60`
invece di 20, il valore delle run rifatte di RQ5 (D132); i passi scritti in
inglese, la lingua dell'interfaccia (`extras.webapp.steps_language`). I tetti del
ciclo sono quelli della tesi (3 rigenerazioni, 3 ricerche per tentativo). Il
numero di metodi (`extras.webapp.methods`) è dell'interfaccia: con 1 l'app non
chiede piani e fa esattamente ciò che fa il braccio.

## I modelli di chi usa la pagina (`own_models.py`)

Sulla VPS non c'è un modello, ma il solver si può costruire lo stesso: con
`LINALG_SOLVER_OWN_MODELS=1` e l'immagine con `WITH_RETRIEVAL=1` il server
costruisce l'indice da sé (bge-m3 su CPU, una volta: i vettori restano in
`data/cache/webapp/`) e chi chiede porta **chi scrive e chi giudica**, per una
domanda alla volta, con la sua chiave. Ciclo, prompt, indice, tetti e SymPy sono
quelli di `config/solver.yaml`; nessuna di queste configurazioni è misurata, e
la pagina lo dice.

- **Due fornitori**, aperti a chiunque abbia una chiave sua (la chiave di accesso
  esiste perché una domanda occupa un nodo del cluster; questi non spendono niente
  di nessun altro): **OpenRouter**, a pagamento, qualunque modello, con i prezzi
  letti da `/api/providers/openrouter/models`; **NVIDIA** (build.nvidia.com),
  gratuito e limitato in richieste al minuto, l'endpoint con cui RQ3 ha giudicato
  con Nemotron: un 429 si ritenta fino a circa un minuto. Il giudice è di default
  quello fisso della tesi (D111), lo stesso Nemotron su entrambi, così i verdetti
  restano confrontabili con le run; la pagina permette di sceglierne un altro.
- **Il credito.** Con una chiave OpenRouter la barra in alto mostra il credito
  rimasto (il saldo dell'account, o il limite della chiave) e la spesa, letti da
  OpenRouter quando la chiave cambia e dopo ogni domanda
  (`POST /api/providers/openrouter/credit`: la chiave viaggia in
  un'intestazione, mai in un URL). NVIDIA non ha un credito da mostrare.

La chiave, come per GPT-5.2, vive in memoria per una domanda: arriva in
`X-Provider-Key`, la tengono i due backend costruiti per quella domanda e non
finisce né su disco, né nei log, né negli hash. Con una finestra live aperta, i
modelli del cluster restano offerti a chi ha la chiave di accesso e passano dal
tunnel come prima. Senza la variabile, niente di tutto questo esiste. I modelli
proposti, il giudice di default, i timeout e i tentativi stanno in
`config/own_models.yaml`, una sezione per fornitore.

## Chiavi di accesso (`access.py`)

La pagina può essere pubblica senza che lo siano le domande al modello: ognuna
occupa un nodo GPU. Con `LINALG_SOLVER_ACCESS_HASHES` impostata, le rotte live
vogliono una chiave personale nell'intestazione `X-Access-Key`, che la pagina
chiede in un campo e tiene solo per la sessione della scheda. Senza chiave si
consultano comunque esercizi, soluzioni registrate e run. Il server conserva solo
gli sha256: `python -m linalg_solver.access` genera una chiave (da dare a una
persona) e il suo hash (da aggiungere alla variabile); una chiave si revoca
togliendo il suo hash. Senza hash configurati, come sul portatile, chiedere è
libero. È un lucchetto diverso da `LINALG_SOLVER_API_KEY`, che tiene il resto del
cluster lontano dall'API sul nodo.

## Sulla VPS: offline sempre, live a finestre

La pagina pubblica gira in un container leggero (`deploy/`): l'API offline, che
serve anche la pagina compilata, i libri del corso (in git), i testi degli
esercizi rigenerati durante la build, le run montate in sola lettura dall'host.
Niente torch e niente modello.

```bash
# sulla VPS, dalla radice del clone
cp webapp/deploy/.env.example webapp/deploy/.env        # e mettici gli hash delle chiavi
mkdir -p webapp/deploy/results webapp/deploy/live       # le run: rsync dal portatile
docker compose -f webapp/deploy/docker-compose.yml up -d --build
```

Il container ascolta su `127.0.0.1:8765`; HTTPS e dominio li fa il reverse proxy
dell'host.

Per i modelli di chi usa la pagina (sezione sopra), l'immagine si costruisce con
`--build-arg WITH_RETRIEVAL=1` (circa 2 GB in più: torch per CPU) e il container
riceve `LINALG_SOLVER_OWN_MODELS=1`, più due cartelle scrivibili: la cache di
Hugging Face (bge-m3 si scarica al primo avvio) e `data/cache/` dell'app.

**Una finestra live** si apriva dal portatile, con la VPN accesa e il job GPU in
esecuzione, con lo script `vps_tunnel.sh` (non incluso in questo repository), e
durava quanto lo script.

Lo script apre il tunnel verso il nodo, copia sulla VPS la chiave dell'API del
nodo (file 600) e apre un tunnel inverso, così la VPS vede il nodo su
`127.0.0.1:8766`. La VPS controlla la chiave di chi chiede, inoltra la domanda al
nodo (`relay.py`) aggiungendo la chiave del nodo e restituisce lo streaming
com'è. Credenziali, VPN e SSO del cluster non lasciano mai il portatile. Con
Ctrl-C la chiave viene cancellata dalla VPS e la pagina torna offline da sola.

## L'API (`backend/linalg_solver/api.py`)

FastAPI, sottile sopra i moduli puri: serializza quello che `views`, `runs` e
`catalog` calcolano e manda enum e conteggi, mai frasi, perché le etichette le
traduce la pagina.

- Offline: `/api/status`, `/api/topics`, `/api/exercises` (filtri `topic`,
  `stratum`), `/api/exercises/{id}` (enunciato e soluzione del libro, i
  risultati che la soluzione cita), `/api/solutions` (le run di RQ5 per un
  esercizio), `/api/replay/{id}`, `/api/runs`, `/api/runs/{chiave}/items` e
  `/api/runs/{chiave}/items/{id}`. Tutte GET.
- Live: `GET /api/live` (stato del solver), `POST /api/live/warm` (costruiscilo),
  `POST /api/live/solve`, `POST /api/live/check` e `POST /api/live/practice`
  (SSE), `POST /api/live/cancel` (ferma il lavoro in corso).
- La chiave di una run è la sua cartella sotto `results/` (`/` diventa `~`):
  due esperimenti possono riusare un run id, mai un percorso.
- Variabili: `LINALG_SOLVER_ROOT` (default: la cartella corrente),
  `LINALG_SOLVER_RESULTS` (default: `results/`), `LINALG_SOLVER_STATIC` (la pagina
  compilata; default `webapp/frontend/dist`).

## I video della demo

`frontend/demo/demo.spec.ts` guida la pagina come una persona che la mostra e
registra un video `.webm` per scenario in `~/Documenti/demo-solver/`: Nemotron con
più metodi, lo stesso esercizio con Qwen3 e con Llama, Controlla su una soluzione
con un errore, un metodo solo su richiesta, la scheda Run. Gli scenari live
aspettano i modelli sul cluster e il tunnel, e si saltano se mancano.

```bash
cd webapp/frontend && npx playwright test -c demo/playwright.demo.config.ts [-g <scenario>]
```

## Limiti noti

- **Una domanda alla volta, senza coda.** Mentre il modello lavora, le altre
  domande ricevono "occupato" (429), con da quanti secondi è in corso quella
  davanti. Chi ha chiesto può fermarla (**Stop** accanto al tempo trascorso), e
  chiudere la pagina, o passare alla scheda Run, la ferma da sé (`pagehide`, con
  una richiesta `keepalive`). Lo stop arriva tra una chiamata al modello e la
  successiva: quella in corso finisce, poi nessun'altra parte
  (`progress.Cancelled`, un `BaseException` perché i gestori che ripiegano su un
  altro metodo o su un giudice assente non lo scambino per un errore). Lo
  identifica un codice che solo il flusso di chi ha chiesto riceve.
- **Il testo in ingresso ha un limite**: 4.000 caratteri l'esercizio, 8.000 la
  soluzione da controllare (`MAX_PROBLEM`, `MAX_SOLUTION` in `api.py`), rifiutati
  con 422 prima di qualunque chiamata, anche dal server pubblico prima di
  inoltrare. La pagina mostra il conteggio vicino al limite e disattiva il
  pulsante oltre.

## Cose trovate provando la pagina

- **Le lettere dei sottopunti mangiavano gli argomenti delle formule** in 225
  esercizi su 312: la regola che trasforma `{a)}` in un titoletto prendeva anche
  `\begin{array}{l}`, `\mathbf{v}` e `x_{i}`, e KaTeX rifiutava la formula.
  Ora non scatta dopo un comando, un ambiente, `_` o `^`; un test fissa i due
  lati.
- **Le matrici del libro si vedevano su una riga sola** in 172 esercizi su 312.
  Il libro chiude le righe con `\\ ` seguito da un a capo, e la regola che toglie
  lo spazio esplicito di TeX (`\ `) prendeva la seconda barra della riga. Ora la
  regola guarda all'indietro, e un test fissa il caso. Il testo che va al modello
  non ne era toccato.
- **Fuori dal thread principale ogni claim tornava ERROR.**
  `verification/timeouts.py` limita ogni controllo con `SIGALRM`, che si installa
  solo nel thread principale, e l'app esegue ogni lavoro in un thread suo.
  `cas_process.py` esegue lo stesso `SympyVerifier`, con gli stessi budget, nel
  thread principale di un processo figlio. Le run non ne sono toccate: girano nel
  thread principale.
- **La costruzione del solver durava 21 minuti** (bge-m3 su CPU codifica i due
  libri). `embedding_cache.py` tiene i vettori in `data/cache/webapp/`, ignorata
  da git: ogni vettore è archiviato sotto lo sha256 del testo esatto codificato,
  in un file che porta l'hash della configurazione dell'embedder, quindi un
  chunker, un budget o un libro diverso non trovano nulla invece di leggere un
  vettore vecchio. Non è uno stadio della pipeline e nessuna run la legge.
- **Le formule scritte dai modelli** sono state controllate su 19.649 passi delle
  15 run offerte: delimitatori `\( \)`, comandi senza `$`, ambienti chiusi male,
  barre che il JSON del modello ha trasformato in caratteri di controllo. Si
  riparano solo per lo schermo, mai nel record; una formula che KaTeX rifiuta
  resta testo grigio.
