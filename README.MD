# Conditional WGAN-GP for Map → Satellite Image Translation

## Overview
This project implements a Conditional WGAN-GP model to translate map images into realistic satellite images. The model learns a mapping between structured map inputs and corresponding satellite outputs.

---

## Approach

- Conditional GAN (input → map image)
- WGAN-GP for stable training
- U-Net Generator
- PatchGAN Critic
- Loss:
  - Adversarial Loss
  - L1 Loss (λ = 60)

---

## Dataset

This project uses the Maps Dataset consisting of paired images:
- Map images
- Corresponding satellite images

Since the dataset is large, it is not included in this repository.

You can download it from Kaggle:
https://www.kaggle.com/datasets/vikramtiwari/maps-dataset

### Expected Folder Structure

After downloading the dataset, organize it as:
data/
├── train/
│ ├── map images
│ └── satellite images
├── val/
│ ├── map images
│ └── satellite images

## Training Details

| Parameter | Value |
|----------|------|
| Epochs | 60 |
| Image Size | 64×64 |
| Batch Size | 16 |
| Learning Rate | 1e-4 |
| L1 Loss Weight (λ) | 60 |

---

## Results

### Training Progress

| Epoch 1 | Epoch 30 | Epoch 60 |
|--------|---------|---------|
| ![](outputs/epoch_1.png) | ![](outputs/epoch_30.png) | ![](outputs/epoch_60.png) |

---

## Training Graphs

### Loss Curves
![Loss](outputs/loss_curve.png)

### Gradient Penalty
![GP](outputs/gp_curve.png)

---

## Key Learnings

- WGAN-GP improves GAN stability
- Gradient penalty prevents unstable training
- L1 loss ensures structural similarity

---

## Limitations

- Low resolution (64×64)
- Slight blur in generated outputs
- Limited training due to compute constraints

---

## Future Improvements

- Higher resolution training (128×128)
- Longer training duration
- Perceptual loss for sharper outputs

---
