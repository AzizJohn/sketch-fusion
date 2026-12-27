#!/bin/bash
# Train all models with 3 seeds. Finished runs are skipped, interrupted ones resume.
cd "$(dirname "$0")/.." || exit 1
mkdir -p results
for seed in 0 1 2; do
  for model in resnet50 swin_t maxvit_t; do
    python -u src/train.py --model "$model" --seed "$seed" --amp
  done
done 2>&1 | tee -a results/train.log