#!/bin/bash
# Grille MELD complet, Gemma-3-270M, protocole de l'article (texte seul).
# Usage : bash scripts/run_meld_full.sh <epochs> [seeds...]
set -u
cd "$(dirname "$0")/.."
unset HF_TOKEN
EP=${1:-1}; shift || true
SEEDS=${*:-"42 123 456 789 2024"}
OUT=results/meld_full
mkdir -p $OUT/logs
for s in $SEEDS; do
  for pool in prototype multihead mean; do
    f=$OUT/ep${EP}_meld_gemma-3-270m-it_${pool}_s${s}.json
    [ -f "$f" ] && { echo "déjà fait : $f"; continue; }
    .venv/bin/python -m unimer_repro.train_full --dataset meld --model google/gemma-3-270m-it \
      --pooling $pool --seed $s --epochs $EP --context 40 --max-len 320 --truncation-side left \
      --micro-batch 8 --grad-accum 6 --lr 5e-5 --lora-r 64 --lora-alpha 128 --lora-targets all \
      --proj-dim 256 --mlp-hidden 256 --eval-every 20 --patience 3 --dtype fp32 \
      --tag ep${EP}_ --out $OUT > $OUT/logs/ep${EP}_${pool}_s${s}.log 2>&1
    grep "==>" $OUT/logs/ep${EP}_${pool}_s${s}.log || tail -5 $OUT/logs/ep${EP}_${pool}_s${s}.log
  done
done
