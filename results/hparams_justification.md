# Training configuration justification

## Defaults

| Setting | Value | Why |
| --- | --- | --- |
| Input size | 384×216 | Fixed 16:9 webpage-like tensor for ResNet/U-Net |
| Batch size | 8 | Fits this ResNet-18 multimodal setup; measured peak allocated VRAM is recorded in hardware.json |
| Optimizer | Adam | Stable for saliency KL+CC losses |
| Learning rate | 0.0001 | Standard fine-tune rate; avoids wiping ImageNet/SALICON features |
| Weight decay | 1e-05 | Light regularization against overlay memorization |
| Pretrain epochs | 2 | SALICON converges quickly for the visual encoder |
| Fine-tune epochs | 6 | Enough for UEyes webpage adaptation with early stopping |
| Early stopping | patience=2 on val CC | Stops when validation correlation stalls; restores best epoch |
| Gradient clip | max-norm 1.0 | Prevents KL spikes from breaking fusion runs |
| Seeds | 42,43,44 | Repeated runs for mean±std stability (RQ robustness) |
| No-pretrain ablation | `--no-pretrain` run | Measures SALICON contribution for RQ2 without overwriting the main checkpoints |

## Hardware (this run)

```json
{
  "os": "Windows 11",
  "python": "3.14.6",
  "cpu": "AMD Ryzen 7 7800X3D 8-Core Processor",
  "cpu_logical_processors": 16,
  "ram_gb": 15.11,
  "torch": "2.11.0+cu128",
  "device": "cuda",
  "cuda_available": true,
  "gpu_name": "NVIDIA GeForce RTX 5070",
  "gpu_memory_gb": 11.91,
  "peak_allocated_gb": 0.78
}
```

## Selection policy

Model selection uses **UEyes validation CC only**. FiWi remains a held-out final test and is never used to pick the winner.
