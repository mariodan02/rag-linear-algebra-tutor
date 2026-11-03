#!/usr/bin/env bash
# Stato della corsa U-MATH in tempo reale. Nessun effetto collaterale: legge e basta.
#
# Gemello di gal_progress.sh. Il checkpoint (D64) porta una riga per item
# finito, e un item non risposto dall'endpoint viene ritentato al resume (D69),
# quindi ne appende una seconda: si riduce per item_id invece di contare righe.
cd "$(dirname "$0")/.." || exit 1
CK=$(ls results/rq3_umath_full/.checkpoint-umath-*.jsonl 2>/dev/null | head -1)
TOT=150   # i 150 scorati dei 180: i 30 con figura sono esclusi

if [[ -z "$CK" ]]; then echo "nessun checkpoint: la corsa non e' ancora partita"; exit 0; fi

DONE=$(python3 scripts/umath_progress_counts.py --count "$CK")
# Il pattern esclude la propria riga di comando: cercare la stringa intera
# faceva combaciare questo stesso script, e la corsa sembrava viva a corsa morta.
PID=$(pgrep -f "linalg_rag.experiments.run experiments/rq3_umath_full" | head -1)
STATO=$([[ -n "$PID" ]] && echo "in corso (pid $PID, $(ps -p "$PID" -o etime= | tr -d ' '))" || echo "FERMA")

echo "item completati : $DONE / $TOT  ($(( DONE * 100 / TOT ))%)"
echo "stato           : $STATO"

if [[ -n "$PID" && $DONE -gt 0 ]]; then
  SECS=$(ps -p "$PID" -o etimes= | tr -d ' ')
  RATE=$(( SECS / DONE ))
  echo "ritmo           : ${RATE}s per item"
  echo "residuo stimato : $(( (TOT - DONE) * RATE / 3600 ))h $(( (TOT - DONE) * RATE % 3600 / 60 ))m"
fi

echo "--- esiti finora (dal checkpoint) ---"
python3 scripts/umath_progress_counts.py "$CK"
