#!/bin/bash
# Learning-rate check on seed 0. The runs with lr 1e-4 already exist.
cd "$(dirname "$0")/.." || exit 1
mkdir -p results
for lr in 3e-4 1e-3 3e-5; do
  for model in resnet50 swin_t maxvit_t; do
    python -u src/train.py --model "$model" --seed 0 --lr "$lr" --amp
  done
done 2>&1 | tee -a results/lr_check.log