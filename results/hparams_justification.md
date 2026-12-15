# Training configuration justification

## Defaults

| Setting | Value | Why |
| --- | --- | --- |
| Input size | 384×216 | Fixed 16:9 webpage-like tensor for ResNet/U-Net |
| Batch size | 8 | Fits ResNet-18 multimodal training in ~6–8 GB VRAM |
| Optimizer | Adam | Stable for saliency KL+CC losses |
| Learning rate | 1e-4 | Standard fine-tune rate; avoids wiping ImageNet/SALICON features |
| Weight decay | 1e-5 | Light regularization against overlay memorization |
| Pretrain epochs | 2 | SALICON converges quickly for the visual encoder |
| Fine-tune epochs | 6 (ViT: 4) | Enough for UEyes webpage adaptation with early stopping |
| Early stopping | patience=2 on val CC | Stops when validation correlation stalls; restores best epoch |
| Gradient clip | max-norm 1.0 | Prevents KL spikes from breaking fusion runs |
| Seeds | 42,43,44 | Repeated runs for mean±std stability |
| No-pretrain flag | `--no-pretrain` | Ablation for RQ2 (SALICON pretraining contribution) |

## Selection policy

Model selection uses **UEyes validation CC only**. FiWi remains a held-out final test and is never used to pick the winner.

## Overfitting control

Each epoch logs `train_loss`, `val_loss`, and `overfit_gap = val_loss - train_loss`. The checkpoint with the best validation CC is restored after early stopping.
