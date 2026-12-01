#!/bin/bash
# LoRA Gemma-270M sur MELD complet, même configuration que run_meld_full.sh, mais entropie croisée simple
# (sans poids de classes, sans lissage, sans KL). Usage : bash scripts/run_lora_ce.sh <pooling> <graine>
cd "$(dirname "$0")/.."
unset HF_TOKEN
OUT=results/meld_full; mkdir -p $OUT/logs
f=$OUT/ep1ce_meld_gemma-3-270m-it_$1_s$2.json
[ -f "$f" ] && exit 0
.venv/bin/python -m unimer_repro.train_full --dataset meld --model google/gemma-3-270m-it \
  --pooling $1 --seed $2 --epochs 1 --context 40 --max-len 320 --truncation-side left \
  --micro-batch 8 --grad-accum 6 --lr 5e-5 --lora-r 64 --lora-alpha 128 --lora-targets all \
  --proj-dim 256 --mlp-hidden 256 --eval-every 20 --patience 3 --dtype fp32 \
  --no-class-weights --smoothing 0 --lambda-kl 0 \
  --tag ep1ce_ --out $OUT > $OUT/logs/ep1ce_$1_s$2.log 2>&1
grep "==>" $OUT/logs/ep1ce_$1_s$2.log
