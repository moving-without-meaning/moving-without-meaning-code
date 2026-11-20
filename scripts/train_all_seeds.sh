#!/usr/bin/env bash
# Pretrain the motion encoder once, then train the paper's five judge models one after the other.
# Usage: DEVICE=cuda:0 scripts/train_all_seeds.sh [extra train_judge flags, e.g. --clips data/clips]
# Result: runs/weights/judge-s1.pt ... judge-s5.pt, for: python -m mwm.evaluate --weights runs/weights ...
set -euo pipefail
DEVICE=${DEVICE:-cuda}
SEEDS=(20260927 20260928 20260929 202609210 202609211)
[ -f runs/pretrain/best.pt ] || python -m mwm.train.pretrain --out runs/pretrain --device "$DEVICE"
mkdir -p runs/weights
for k in 1 2 3 4 5; do
  python -m mwm.train.train_judge --seed "${SEEDS[$((k - 1))]}" --out "runs/judge-s$k" --device "$DEVICE" "$@"
  cp "runs/judge-s$k/best.pt" "runs/weights/judge-s$k.pt"
done
