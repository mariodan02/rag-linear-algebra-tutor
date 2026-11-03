#!/usr/bin/env bash
# Stato della corsa GAL in tempo reale. Nessun effetto collaterale: legge e basta.
#
# Il checkpoint (D64) cresce di una riga per item completato, quindi leggerlo e'
# la misura di avanzamento piu' onesta disponibile --- non una stima, il numero
# di item effettivamente finiti e salvati. Non si contano le *righe*: un item
# perso per timeout viene ritentato al resume e ne appende una seconda.
cd "$(dirname "$0")/.." || exit 1
# L'esperimento si puo' nominare: la seconda corsa (D71) vive sotto un id suo,
# perche' il checkpoint e' indicizzato per config hash e riusarlo avrebbe
# lasciato vuoto il campo che quella corsa esiste per riempire. Senza argomento
# si prende il checkpoint modificato piu' di recente, che e' la corsa in volo.
EXP=${1:-}
if [[ -n "$EXP" ]]; then
  CK=$(ls -t "results/$EXP"/.checkpoint-*.jsonl 2>/dev/null | head -1)
else
  CK=$(ls -t results/rq3_gal_full*/.checkpoint-*.jsonl 2>/dev/null | head -1)
fi
TOT=312

if [[ -z "$CK" ]]; then echo "nessun checkpoint: la corsa non e' ancora partita"; exit 0; fi

EXP_ID=$(basename "$(dirname "$CK")")
DONE=$(python3 scripts/gal_progress_counts.py --count "$CK")
# Il pid si cerca per l'esperimento che si sta LEGGENDO, non per un prefisso:
# con due corse GAL (D71) un prefisso mostrava lo stato di una accanto ai
# conteggi dell'altra. E il pattern porta il nome del modulo, perche' cercare la
# sola stringa del config fa combaciare la riga di comando di chi interroga --- e
# la corsa risulta viva a corsa morta.
PID=$(pgrep -f "linalg_rag.experiments.run experiments/$EXP_ID/" | head -1)
STATO=$([[ -n "$PID" ]] && echo "in corso (pid $PID, $(ps -p "$PID" -o etime= | tr -d ' '))" || echo "FERMA")

echo "corsa           : $EXP_ID"
echo "item completati : $DONE / $TOT  ($(( DONE * 100 / TOT ))%)"
echo "stato           : $STATO"

if [[ -n "$PID" && $DONE -gt 0 ]]; then
  SECS=$(ps -p "$PID" -o etimes= | tr -d ' ')
  RATE=$(( SECS / DONE ))
  echo "ritmo           : ${RATE}s per item"
  echo "residuo stimato : $(( (TOT - DONE) * RATE / 3600 ))h $(( (TOT - DONE) * RATE % 3600 / 60 ))m"
fi

# I refutati sono la cella che RQ3 esiste per misurare: vale la pena vederli
# crescere. Il conteggio sta in uno script suo e non in un heredoc annidato ---
# quello non sopravvive a ogni shell, e questo va lanciato dalla shell di chi lo usa.
echo "--- esiti finora (dal checkpoint) ---"
python3 scripts/gal_progress_counts.py "$CK"
