#!/bin/bash
# Un modello aperto in piu' per la web app: Qwen3 235B o Llama 3.3 70B, su un nodo suo.
#
#   sbatch --export=ALL,MODEL=qwen3 webapp/hpc/serve_generator.sbatch    # dal login node
#   sbatch --export=ALL,MODEL=llama webapp/hpc/serve_generator.sbatch
#
# Il solver gira sul nodo di Nemotron (serve_nemotron.sbatch), che giudica sempre.
# Questo job accende SOLO un generatore alternativo, come il secondo nodo del job
# a due nodi di RQ5 (hpc/rq5_two_node.sbatch): stesso modello, stessa revisione,
# stessi argomenti di vLLM --- per Qwen `--generation-config vllm` (D112). Il solver
# lo trova leggendo $STATE (nodo, porta, chiave), e la pagina lo offre fra i
# modelli finche' questo job vive.
#
# ASCOLTA SULLA RETE DEL CLUSTER, condivisa da un centinaio di progetti: chiede una
# chiave generata qui, e il job si ferma se il server risponde senza. La chiave sta
# solo in $STATE/key (cartella 700, file 600), che si cancella a fine job.
#
# E' un nodo intero (4 A100 in esclusiva) per tutta la durata: chiuderlo quando non
# serve (`scancel`).
#SBATCH --job-name=solver_gen
#SBATCH --partition=gpuq
#SBATCH --account=did_tesi_di_laurea_437
#SBATCH --qos=did_tesi_di_laurea_437_gpuq_qos
#SBATCH --gres=gpu:4
#SBATCH --exclusive
#SBATCH --time=07:00:00
#SBATCH --output=/mnt/beegfs/tesi_di_laurea/dmario/logs/solver_gen_%j.out
set -uo pipefail
umask 077

BASE=${BASE:-/mnt/beegfs/tesi_di_laurea/dmario}
VENV=${VENV:-$BASE/venv}
MODEL=${MODEL:-}
PORT=${PORT:-8001}

fail() { echo "$1"; exit "${2:-1}"; }

# Gli stessi modelli e le stesse revisioni delle run di RQ5 (i loro manifest:
# rq5_small_open_no_retrieval/0926ad70bc8c, rq5_qwen3_no_retrieval/4415fe6705a2).
# webapp/tests/test_cluster_models.py tiene questa tabella uguale a quella del solver.
case "$MODEL" in
  qwen3) REPO_ID=Qwen/Qwen3-235B-A22B-Instruct-2507-FP8
         REV=e156cb4efae43fbee1a1ab073f946a1377e6b969
         EXTRA=(--generation-config vllm) ;;
  llama) REPO_ID=meta-llama/Llama-3.3-70B-Instruct
         REV=6f6073b423013f6a7d4d9f39144961bfbfbc386b
         EXTRA=() ;;
  *) fail "MODEL deve essere qwen3 o llama, non '$MODEL'" 2 ;;
esac
STATE=$BASE/webapp/generators/$MODEL
NODE=$(hostname)
echo "job $SLURM_JOB_ID su $NODE: $REPO_ID@${REV:0:8} sulla porta $PORT"

snap="$BASE/hf_cache/hub/models--${REPO_ID//\//--}/snapshots/$REV"
[[ -d "$snap" ]] || fail "i pesi di $REPO_ID@$REV non sono in hf_cache" 4

module load anaconda/3
module load cuda12.8/toolkit/12.8.0
"$VENV/bin/python" -c "import vllm" 2>/dev/null || fail "il venv non ha vllm" 4
mkdir -p "$STATE" && chmod 700 "$BASE/webapp" "$BASE/webapp/generators" "$STATE" \
  || fail "non posso creare $STATE" 4

export HF_HOME=$BASE/hf_cache
export HF_HUB_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0
KEY=$("$VENV/bin/python" -c "import secrets; print(secrets.token_hex(24))")

VLLM_API_KEY=$KEY "$VENV/bin/vllm" serve "$REPO_ID" \
    --revision "$REV" --served-model-name "$REPO_ID" \
    --tensor-parallel-size 4 "${EXTRA[@]}" \
    --host 0.0.0.0 --port "$PORT" &
SERVER=$!
cleanup() {
  kill "$SERVER" 2>/dev/null
  rm -f "$STATE/key" "$STATE/node" "$STATE/job"
}
trap cleanup EXIT

ask() { printf 'Authorization: Bearer %s\n' "$KEY" | curl -sf -m 5 -H @- "$1"; }
for _ in $(seq 1 160); do
  ask "http://127.0.0.1:$PORT/v1/models" >/dev/null && break
  kill -0 "$SERVER" 2>/dev/null || fail "il server e' morto durante il caricamento" 3
  sleep 15
done
SERVED=$(ask "http://127.0.0.1:$PORT/v1/models" \
  | "$VENV/bin/python" -c "import json,sys; print(json.load(sys.stdin)['data'][0]['id'])" 2>/dev/null)
[[ "$SERVED" == "$REPO_ID" ]] || fail "il server serve '$SERVED', non '$REPO_ID' (o non e' pronto in 40 minuti)" 3
curl -sf -m 5 "http://$NODE:$PORT/v1/models" >/dev/null \
  && fail "il server risponde senza chiave: sarebbe aperto a tutto il cluster" 3

# Scritti solo ora: un file presente vuol dire un modello pronto con quella chiave.
printf '%s\n' "$KEY" > "$STATE/key"
printf '%s:%s\n' "$NODE" "$PORT" > "$STATE/node"
printf '%s\n' "$SLURM_JOB_ID" > "$STATE/job"
chmod 600 "$STATE/key" "$STATE/node" "$STATE/job"
echo "generatore pronto dopo $SECONDS s: $REPO_ID su $NODE:$PORT"

wait "$SERVER"
