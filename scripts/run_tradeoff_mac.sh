#!/usr/bin/env bash
# Checkpoint 2 results on the final models (data v3, seeds 0-2). About 2.5-3 hours on an M-series Mac.
#   1. Trade-off curve: share of ALL 600 test fakes accepted vs attack budget (0 ... 8/255), baseline vs defense,
#      at the validation-chosen threshold and at 0.5, plus ROC and DET curves of both models on the same axes.
#   2. Stronger attack (PGD-50, 2 restarts, 2 losses) on the defense, to check the PGD numbers are not inflated.
#   caffeinate -i bash scripts/run_tradeoff_mac.sh
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d .venv ] && source .venv/bin/activate
pip install -q scipy
python -m evaluation.tradeoff_curve --data_root ./data_pad3 \
  --model "Baseline=checkpoints/baseline3/seed[012]_best.pt=results/data3/threshold_baseline3/threshold.json" \
  --model "Defense=checkpoints/eps2_ft3/seed[012]_best.pt=results/data3/threshold_eps2_ft3/threshold.json" \
  --eps 0 0.25 0.5 1 2 4 8 --out results/tradeoff
python -m evaluation.strong_attack --data_root ./data_pad3 --ckpt_glob "checkpoints/eps2_ft3/seed[012]_best.pt" \
  --eps 1 2 4 --out results/strong/eps2_ft3_v3
{ cat results/tradeoff/tradeoff.md; echo; cat results/tradeoff/auc_eer.md; echo; cat results/strong/eps2_ft3_v3.md; } > ~/Desktop/cp2_results.txt
echo "Done. Upload ~/Desktop/cp2_results.txt, results/tradeoff/tradeoff.png and results/tradeoff/roc_det.png to Claude."
