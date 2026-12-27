# Experiment log: sketch-fusion

**Question:** Does combining CNNs and Transformers (hybrid or ensemble) improve sketch classification?

## Setup

### Data
- TU-Berlin Sketches (Eitz et al., 2012), CC BY 4.0: 250 classes, 80 images each, 20,000 in total
- Source: Hugging Face copy `kmewhort/tu-berlin-png`, because the official server was offline
- The copy had 20,080 images. We removed 80 exact duplicates, all in the class "train".
- Fixed split per class (seed 42): 48 train / 16 val / 16 test = 12,000 / 4,000 / 4,000
- Resized once from 1111 to 256 px (Lanczos), grayscale repeated to 3 channels

### Models (all pretrained on ImageNet-1k at 224 px)
| Model | Type | timm name | Parameters |
|---|---|---|---|
| ResNet-50 | CNN | resnet50.a1_in1k | 24.0 M |
| Swin-T | Transformer | swin_tiny_patch4_window7_224.ms_in1k | 27.7 M |
| MaxViT-T | Hybrid | maxvit_tiny_tf_224.in1k | 30.5 M |

### Training (same for all models)
- AdamW, weight decay 0.05, 30 epochs
- Learning rate 1e-4: 3 warm-up epochs, then cosine decay
- Batch 16 x 4 accumulation steps = effective batch size 64
- Label smoothing 0.1, drop path 0.1, gradient clipping 1.0, mixed precision
- Augmentation: horizontal flip, rotation up to 15 degrees, scaling 0.9-1.1, random 224 px crop
- Val/test: 224 px centre crop
- The epoch with the best validation accuracy is kept

### Hardware and software
- NVIDIA RTX 2080 SUPER (8 GB), Python 3.11, PyTorch 2.16.0, timm 1.0.32

| Model | Training speed | GPU memory |
|---|---|---|
| ResNet-50 | 350 images/s | 1.23 GB |
| Swin-T | 271 images/s | 1.58 GB |
| MaxViT-T | 146 images/s | 3.17 GB |

## Experiment 1: Baseline, learning rate 1e-4 (27 Dec 2026)
Best validation accuracy in %. Test results have not been looked at yet.

| Model | Seed 0 | Seed 1 | Seed 2 | Mean ± std |
|---|---|---|---|---|
| ResNet-50 | 78.28 | 77.80 | 77.85 | 77.98 ± 0.26 |
| Swin-T | 81.80 | 81.33 | 81.70 | 81.61 ± 0.25 |
| MaxViT-T | 82.57 | 82.15 | 82.57 | 82.43 ± 0.24 |

Notes:
- MaxViT-T beats Swin-T with every seed, by about 0.8 points on average.
- ResNet-50 is about 4 points behind. Experiment 2 checks whether the learning rate is the reason.

## Experiment 2: Learning-rate check (seed 0, validation accuracy in %)
Rule set before the runs: change a model's learning rate only if it gains more than 0.5 points.

| Model | 3e-5 | 1e-4 | 3e-4 | 1e-3 | Chosen |
|---|---|---|---|---|---|
| ResNet-50 | 62.63 | 78.28 | 80.85 | 81.02 | 3e-4 |
| Swin-T | 79.00 | 81.80 | 81.95 | 80.62 | 3e-4 |
| MaxViT-T | 80.98 | 82.57 | 83.63 | 82.95 | 3e-4 |

Notes:
- 3e-4 is within 0.2 points of the best value for every model, so all models use it.
- Exception to the rule: Swin-T gains only 0.15 points. It was changed to keep one shared recipe.
- ResNet-50 was undertrained at 1e-4 (final training loss 1.51, now 1.08). Its gap to Swin-T fell from 3.5 to 1.1 points.
- ResNet-50 is the most sensitive to a low learning rate (62.63% at 3e-5).

## Problems and decisions
- Mixed precision gave NaN losses for ResNet-50 on a laptop GTX 1650, so all runs use the RTX 2080 SUPER.
- 48/16/16 was chosen over 56/12/12 for a larger test set and more reliable comparisons.