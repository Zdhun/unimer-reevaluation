#!/bin/bash
# File d'extraction du niveau A (modèles × jeux). Un échec n'arrête pas la file.
unset HF_TOKEN
cd "$(dirname "$0")/.."
MODELS="google/gemma-3-270m-it Qwen/Qwen2.5-0.5B-Instruct google/gemma-3-1b-it Qwen/Qwen2.5-1.5B-Instruct FacebookAI/xlm-roberta-large"   # >= 3B et Llama : sur Colab (colab/UniMER_colab.ipynb)
DATASETS="meld m3ed emorynlp akace dailydialog"
for m in $MODELS; do for d in $DATASETS; do
  extra=""; [[ $d == dailydialog ]] && extra="--max-train 20000"
  echo "=== $m $d $(date +%H:%M)"
  .venv/bin/python -m unimer_repro.cache_features --model $m --dataset $d $extra 2>&1 | grep -E '^\{|déjà|Error|error' || echo "ÉCHEC $m $d"
done; done
echo "=== FIN $(date +%H:%M)"
