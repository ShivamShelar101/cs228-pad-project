#!/usr/bin/env bash
# Puts the results the report cites into the repository's results/ folder (logs, tables, plots, and the two
# final models chosen on validation), without dataset images. Run before committing for a checkpoint.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/models
cp checkpoints/baseline3/seed2_best.pt results/models/baseline_datav3_seed2.pt
cp checkpoints/eps2_ft3/seed2_best.pt  results/models/defense_datav3_seed2.pt
# dataset face images must not be published: remove the example grids from results/
find results -name "false_accepts.png" -delete -o -name "false_rejects.png" -delete
du -sh results; echo "Now: git add results && git commit -m 'Results for checkpoint 2' && git push"
