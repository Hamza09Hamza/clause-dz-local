#!/usr/bin/env bash
# Run the hunter N times in parallel against one backend and score every run.
# Usage: eval/run_many.sh NAME URL MODEL N [extra hunter args...]
NAME=$1; URL=$2; MODEL=$3; N=$4; shift 4
CONTRACT=${CONTRACT:-"context/cdd_directeur.txt"}; GOLD=${GOLD:-eval/gold_cdd.json}
cd "$(dirname "$0")/.."
for i in $(seq 1 "$N"); do
  PYTHONPATH=src python3 -m legal_rag.hunter hunt "$CONTRACT" --chat-url "$URL" \
    --chat-model "$MODEL" --output "output/runs/$NAME-r$i.json" "$@" 2> "output/runs/$NAME-r$i.log" &
done
wait
python3 eval/score_audit.py --gold "$GOLD" output/runs/$NAME-r*.json
