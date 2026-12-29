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

## Experiment 3: Final comparison (learning rate 3e-4, 3 seeds)
Accuracy in %, mean ± std. Ensembles use soft voting. The test set was used only after all decisions were fixed.

| System | Parameters | Validation | Test | Test top-5 |
|---|---|---|---|---|
| ResNet-50 | 24.0 M | 80.58 ± 0.32 | 80.52 ± 0.37 | 95.48 |
| Swin-T | 27.7 M | 81.77 ± 0.24 | 81.64 ± 0.16 | 95.03 |
| MaxViT-T | 30.5 M | 83.48 ± 0.25 | 82.80 ± 0.48 | 95.38 |
| ResNet-50 + ResNet-50 | 48.0 M | 81.27 ± 0.20 | 81.45 ± 0.11 | 95.93 |
| Swin-T + Swin-T | 55.4 M | 82.42 ± 0.29 | 82.59 ± 0.15 | 95.57 |
| MaxViT-T + MaxViT-T | 61.1 M | 84.54 ± 0.25 | 83.95 ± 0.11 | 96.23 |
| ResNet-50 + Swin-T | 51.7 M | 83.21 ± 0.16 | 82.76 ± 0.20 | 96.37 |
| ResNet-50 + MaxViT-T | 54.6 M | 84.30 ± 0.30 | 83.61 ± 0.21 | 96.65 |
| Swin-T + MaxViT-T | 58.2 M | 84.17 ± 0.38 | 83.57 ± 0.12 | 96.25 |
| All three | 82.3 M | 84.45 ± 0.29 | 83.90 ± 0.16 | 96.82 |

Test differences in points, with 95% bootstrap intervals over the images:
- MaxViT-T vs ResNet-50: +2.27 [+1.53, +3.00]
- MaxViT-T vs Swin-T: +1.16 [+0.50, +1.81]
- ResNet-50 + Swin-T vs Swin-T: +1.12 [+0.66, +1.57]
- ResNet-50 + Swin-T vs ResNet-50 + ResNet-50: +1.31 [+0.76, +1.92]
- ResNet-50 + Swin-T vs Swin-T + Swin-T: +0.17 [-0.28, +0.64], not clear (validation: +0.78, clear)
- ResNet-50 + Swin-T vs MaxViT-T: -0.04 [-0.67, +0.66], not clear
- MaxViT-T + MaxViT-T vs MaxViT-T: +1.15 [+0.83, +1.48]
- MaxViT-T + MaxViT-T vs ResNet-50 + MaxViT-T: +0.34 [-0.03, +0.68], not clear

Notes:
- Weighted voting was not better than soft voting on the test set.
- Lower error correlation goes with a larger gain over the members' average (all 6 pairs).

## Experiment 4: Without pretraining (100 epochs, 1 seed, learning rate 3e-4)
Validation accuracy in %. "Pretrained" is seed 0 with 30 epochs.

| Model | Pretrained | Scratch, ImageNet norm. | Scratch, sketch norm. | Test (sketch norm.) |
|---|---|---|---|---|
| ResNet-50 | 80.85 | 74.87 | 74.75 | 73.88 |
| Swin-T | 81.95 | 0.40 | 59.78 | 61.08 |
| MaxViT-T | 83.63 | 74.23 | 74.80 | 74.12 |

- Swin-T loses most without pretraining (22.2 points), ResNet-50 least (6.1).
- Limits: one seed, and the learning rate was not tuned for training from scratch.

## Experiment 5: Inference speed (RTX 2080 SUPER, mixed precision, 224 px)
Ensemble members run one after the other.

| System | Parameters | ms per image (batch 1) | Images/s (batch 32) |
|---|---|---|---|
| ResNet-50 | 24.0 M | 4.7 | 1523 |
| Swin-T | 27.7 M | 7.8 | 994 |
| MaxViT-T | 30.5 M | 18.9 | 615 |
| ResNet-50 + Swin-T | 51.7 M | 12.8 | 601 |
| ResNet-50 + MaxViT-T | 54.6 M | 23.9 | 437 |
| MaxViT-T + MaxViT-T | 61.1 M | 38.4 | 307 |
| All three | 82.3 M | 32.1 | 303 |

## Experiment 6: Most confused classes (MaxViT-T, test set, mean of 3 seeds)
- 688 of 4,000 test images are wrong per run. The 12 most confused pairs cause 15% of the mistakes.
- Mistakes out of 32 images: computer monitor / tv 12.7, cup / teacup 11.3, face / head 10.7, barn / house 8.7, beer-mug / mug 8.7

## Problems and decisions
- Mixed precision gave NaN losses for ResNet-50 on a laptop GTX 1650, so all runs use the RTX 2080 SUPER.
- 48/16/16 was chosen over 56/12/12 for a larger test set and more reliable comparisons.
- Swin-T from scratch stayed at chance level (0.40%) with learning rate 3e-4. A second run with 1e-4 showed the same behaviour for 36 epochs and was stopped.
- Likely cause: ImageNet normalisation makes the mostly white sketches look almost identical to a model without BatchNorm. All from-scratch runs were repeated with the mean and standard deviation of the sketches.