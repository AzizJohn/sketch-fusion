#!/bin/bash
# Final runs with learning rate 3e-4. Finished runs are skipped, interrupted ones resume.
cd "$(dirname "$0")/.." || exit 1
mkdir -p results
{
  # Main experiment: pretrained, 3 seeds (seed 0 exists from the learning-rate check)
  for seed in 0 1 2; do
    for model in resnet50 swin_t maxvit_t; do
      python -u src/train.py --model "$model" --seed "$seed" --lr 3e-4 --amp
    done
  done
  # Extra experiment: no pretraining, 1 seed, more epochs because it learns more slowly
  for model in resnet50 swin_t maxvit_t; do
    python -u src/train.py --model "$model" --seed 0 --lr 3e-4 --epochs 100 --scratch --amp
  done
} 2>&1 | tee -a results/final.log