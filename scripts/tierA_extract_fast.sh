#!/bin/bash
# Extraction resserrée (grille ~3 h) : seulement ce que jobs_fast() utilise.
unset HF_TOKEN
cd "$(dirname "$0")/.."
for job in "google/gemma-3-1b-it meld" "google/gemma-3-1b-it m3ed" "google/gemma-3-1b-it emorynlp" "google/gemma-3-1b-it akace" \
           "Qwen/Qwen2.5-1.5B-Instruct meld" "FacebookAI/xlm-roberta-large meld"; do
  set -- $job
  echo "=== $1 $2 $(date +%H:%M)"
  .venv/bin/python -m unimer_repro.cache_features --model $1 --dataset $2 2>&1 | grep -E '^\{|déjà|Error' || echo "ÉCHEC $1 $2"
done
echo "=== FIN $(date +%H:%M)"
