#!/bin/bash
# La web app live (il solver), tutta sul nodo GPU: Nemotron e l'API del solver.
#
#   sbatch webapp/hpc/serve_nemotron.sbatch        # dal login node, da qualunque cartella
#
# DUE PROCESSI, come le run di RQ2 (hpc/rq2_agentic.sbatch):
#   - vLLM (dal venv) serve Nemotron: stesso modello, stessa revisione, stessi
#     moduli, stesso --tensor-parallel-size, stessa --gpu-memory-utilization 0.85
#     (bge-m3 costruisce l'indice sulla stessa GPU). Ascolta SOLO su 127.0.0.1:8000,
#     dentro il nodo, come nelle run: il `base_url` del config dell'app e' quello.
#   - l'API del solver (da envs/embed, con torch e sentence-transformers) costruisce
#     l'indice con bge-m3 e chiama il modello in locale. E' l'unica cosa che
#     ascolta fuori dal nodo, su 0.0.0.0:8765, perche' il portatile la raggiunge con
#     un tunnel attraverso il login node.
#
# UNA CHIAVE, generata a ogni avvio, protegge tutti e due. did_tesi_di_laurea_437 e' un
# progetto condiviso: un'API senza chiave su 0.0.0.0 sarebbe usabile da chiunque
# sul cluster, e il job si ferma se risponde senza. La chiave non compare mai nel
# log; sta in $STATE/key (cartella 700, file 600), che si cancella a fine job.
#
# SUL PORTATILE NON SI COSTRUISCE NIENTE: niente torch in locale. Il portatile
# ospita solo la pagina (npm run dev) e la raggiunge con webapp/scripts/tunnel.sh.
#
# USA IL CLONE $BASE/repo-webapp, e nessun altro: `repo` resta fermo per RQ5 e
# `repo-rq2` per RQ2. Serve che quel clone abbia i testi degli esercizi
# (scripts/build_gal_evalset.py, derivati) e che envs/embed abbia fastapi e uvicorn.
#
# ALTRI MODELLI APERTI (Qwen3, Llama) si accendono su un altro nodo con
# webapp/hpc/serve_generator.sbatch: il solver li trova in $STATE/generators/ e li
# offre fra i modelli finche' quei job vivono. Il giudice resta Nemotron.
#
# E' un job GPU a tutti gli effetti: prende un nodo intero ed entra nella stessa
# coda delle run. Lanciarlo quando le run della tesi non ne hanno bisogno.
#SBATCH --job-name=solver_app
#SBATCH --partition=gpuq
#SBATCH --account=did_tesi_di_laurea_437
#SBATCH --qos=did_tesi_di_laurea_437_gpuq_qos
#SBATCH --gres=gpu:4
#SBATCH --exclusive
#SBATCH --time=07:00:00
#SBATCH --output=/mnt/beegfs/tesi_di_laurea/dmario/logs/solver_app_%j.out
set -uo pipefail
umask 077

BASE=${BASE:-/mnt/beegfs/tesi_di_laurea/dmario}
REPO=${REPO:-$BASE/repo-webapp}
VENV=${VENV:-$BASE/venv}                 # vLLM
EMBED=${EMBED:-$BASE/envs/embed}         # torch + sentence-transformers + l'API
MODEL_PORT=8000                          # il base_url di webapp/config/solver.yaml
API_PORT=${API_PORT:-8765}
STATE=$BASE/webapp
MODEL_REPO=nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16
MODEL_REV=2dc98e2afe4face0e4ce40972a915c45368bd34a
SERVED_AS=nvidia/nemotron-3-super-120b-a12b

fail() { echo "$1"; exit "${2:-1}"; }

cd "$REPO" || fail "il clone dell'app non esiste: $REPO" 2
NODE=$(hostname)
echo "job $SLURM_JOB_ID su $NODE; commit $(git rev-parse --short HEAD); API sulla porta $API_PORT"

module load anaconda/3
module load cuda12.8/toolkit/12.8.0

# Tutte le dipendenze PRIMA di caricare 231 GB: scoprirle dopo e' il modo piu'
# caro di scoprirle (la lezione di rq3_chain.sbatch).
"$VENV/bin/python" -c "import vllm" 2>/dev/null || fail "il venv non ha vllm" 4
"$EMBED/bin/python" -c "import sentence_transformers, fastapi, uvicorn, sympy, yaml" 2>/dev/null \
  || fail "envs/embed non ha le dipendenze dell'app (fastapi, uvicorn?)" 4
[[ -d eval_sets/gal/problems ]] || fail "mancano i testi degli esercizi: scripts/build_gal_evalset.py" 4

mkdir -p "$STATE" && chmod 700 "$STATE" || fail "non posso creare $STATE" 4

export HF_HOME=$BASE/hf_cache
export HF_HUB_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0
# In memoria e nell'ambiente di questo job; su disco solo nel file 600 qui sotto.
KEY=$("$VENV/bin/python" -c "import secrets; print(secrets.token_hex(24))")

VLLM_API_KEY=$KEY "$VENV/bin/vllm" serve "$MODEL_REPO" \
    --revision "$MODEL_REV" --served-model-name "$SERVED_AS" \
    --tensor-parallel-size 4 --trust-remote-code \
    --gpu-memory-utilization 0.85 --host 127.0.0.1 --port "$MODEL_PORT" &
SERVER=$!
API=
cleanup() {
  kill "$SERVER" ${API:+"$API"} 2>/dev/null
  rm -f "$STATE/key" "$STATE/node" "$STATE/job"
}
trap cleanup EXIT

AUTH=(-H @-)   # la chiave passa su stdin, mai sulla riga di comando (`ps` la mostrerebbe)
ask() { printf 'Authorization: Bearer %s\n' "$KEY" | curl -sf -m "${2:-5}" "${AUTH[@]}" "$1"; }

for _ in $(seq 1 120); do
  ask "http://127.0.0.1:$MODEL_PORT/v1/models" >/dev/null && break
  kill -0 "$SERVER" 2>/dev/null || fail "il server e' morto durante il caricamento" 3
  sleep 15
done
SERVED=$(ask "http://127.0.0.1:$MODEL_PORT/v1/models" 10 \
  | "$VENV/bin/python" -c "import json,sys; print(json.load(sys.stdin)['data'][0]['id'])" 2>/dev/null)
[[ "$SERVED" == "$SERVED_AS" ]] || fail "il server serve '$SERVED', non '$SERVED_AS'" 3
echo "modello pronto dopo $SECONDS s"

# L'API: live, con la chiave del modello per chiamarlo e la stessa per farsi chiamare.
PYTHONPATH=src:webapp/backend \
LINALG_SOLVER_MODE=live LINALG_RAG_VLLM_KEY=$KEY LINALG_SOLVER_API_KEY=$KEY \
LINALG_SOLVER_GENERATORS_DIR=$STATE/generators \
  "$EMBED/bin/python" -m uvicorn --factory linalg_solver.api:serve \
    --host 0.0.0.0 --port "$API_PORT" &
API=$!
for _ in $(seq 1 60); do
  ask "http://127.0.0.1:$API_PORT/api/status" >/dev/null && break
  kill -0 "$API" 2>/dev/null || fail "l'API e' morta all'avvio" 3
  sleep 2
done
# Senza chiave deve rifiutare, anche dall'indirizzo che il tunnel usera'.
curl -sf -m 5 "http://$NODE:$API_PORT/api/status" >/dev/null \
  && fail "l'API risponde senza chiave: sarebbe aperta a tutto il cluster" 3
ask "http://$NODE:$API_PORT/api/status" >/dev/null || fail "l'API non risponde su $NODE:$API_PORT" 3

# L'indice si costruisce adesso, sulla GPU, non quando la pagina lo chiede.
printf 'Authorization: Bearer %s\n' "$KEY" | curl -sf -m 10 -X POST "${AUTH[@]}" \
  "http://127.0.0.1:$API_PORT/api/live/warm" >/dev/null || fail "l'API non accetta la costruzione" 3
STARTED=$SECONDS
for _ in $(seq 1 180); do
  STATE_NOW=$(ask "http://127.0.0.1:$API_PORT/api/live" \
    | "$EMBED/bin/python" -c "import json,sys; d=json.load(sys.stdin); print(d['state'], d.get('reason') or '')")
  case "$STATE_NOW" in
    ready*) break ;;
    failed*) fail "il solver non si e' costruito: ${STATE_NOW#failed }" 3 ;;
  esac
  sleep 10
done
[[ "$STATE_NOW" == ready* ]] || fail "il solver non e' pronto in 30 minuti" 3
echo "solver pronto in $((SECONDS - STARTED)) s"

# Scritti solo ora: un file presente vuol dire un'API pronta che risponde con quella chiave.
printf '%s\n' "$KEY" > "$STATE/key"
printf '%s:%s\n' "$NODE" "$API_PORT" > "$STATE/node"
printf '%s\n' "$SLURM_JOB_ID" > "$STATE/job"
chmod 600 "$STATE/key" "$STATE/node" "$STATE/job"
echo "app pronta dopo $SECONDS s su $NODE:$API_PORT (chiave in $STATE/key)"

wait -n "$SERVER" "$API"
echo "uno dei due processi e' uscito: chiudo il job"
