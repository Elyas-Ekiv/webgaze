# Experimental results

Best multimodal checkpoint (selected on **UEyes validation CC**): `concat`

## Dataset sizes

| Dataset | Role | Count |
| --- | --- | --- |
| UEyes webpage total | Fine-tune source | 495 |
| UEyes webpage train | Fine-tune | 346 (70%) |
| UEyes webpage val | Model selection | 74 (15%) |
| UEyes webpage test | Internal holdout (not used for selection) | 75 (15%) |
| SALICON train / val | Visual pretrain | 10000 / 400 |
| FiWi | Final held-out test | 149 |

Split policy: UEyes webpage-only 70%/15%/15% with sklearn `train_test_split`, seed 42.

## Training hardware

| Item | Value |
| --- | --- |
| OS | Windows 11 |
| CPU | AMD Ryzen 7 7800X3D 8-Core Processor |
| Logical processors | 16 |
| RAM | 15.11 GB |
| GPU | NVIDIA GeForce RTX 5070 |
| GPU memory | 11.91 GB |
| Peak allocated VRAM | 0.78 GB |
| PyTorch | 2.11.0+cu128 |
| Device | cuda |

Demo / Dokploy remains a CPU container (2 vCPU, 4–8 GB RAM).

## UEyes validation selection

| Model | Best val CC |
| --- | --- |
| concat | 0.6392 |
| attention | 0.6308 |
| resnet_only | 0.6261 |
| vit_only | 0.3925 |
| transformer_only | 0.3177 |
| mlp_only | 0.3145 |

Winner: `concat` on the primary seed-42 UEyes validation CC. FiWi was not used for selection.
Seeds 43 and 44 can pick a different fusion variant; the shipped checkpoint stays the primary seed-42 validation winner.

## Held-out FiWi test (149 images)

| Model | CC | NSS | AUC-Judd | SIM | KL-Divergence |
| --- | --- | --- | --- | --- | --- |
| center_bias | 0.1817 | 0.5952 | 0.6734 | 0.2422 | 2.1649 |
| resnet_only | 0.3117 | 1.0748 | 0.7678 | 0.2836 | 1.6835 |
| mlp_only | 0.1609 | 0.5262 | 0.6438 | 0.2032 | 1.9857 |
| transformer_only | 0.1462 | 0.4733 | 0.6252 | 0.2071 | 1.9853 |
| vit_only | 0.1938 | 0.6470 | 0.6841 | 0.2173 | 1.9241 |
| concat | 0.3109 | 1.0755 | 0.7709 | 0.2854 | 1.6778 |
| attention | 0.3130 | 1.0846 | 0.7681 | 0.2832 | 1.6834 |

## RQ2 no-pretrain ablation (seed 42)

| Model | Pretrain val CC | No-pretrain val CC | Pretrain FiWi CC | No-pretrain FiWi CC |
| --- | --- | --- | --- | --- |
| resnet_only | 0.6261 | 0.6086 | 0.3117 | 0.2895 |
| concat | 0.6392 | 0.6060 | 0.3109 | 0.2905 |
| attention | 0.6308 | 0.6148 | 0.3130 | 0.3241 |

SALICON pretraining is judged on UEyes validation. FiWi is reported only after that comparison.

## Repeated seeds (UEyes val CC, mean ± std)

| Model | n | Mean val CC | Std |
| --- | --- | --- | --- |
| resnet_only | 3 | 0.6324 | 0.0055 |
| mlp_only | 3 | 0.3208 | 0.0055 |
| transformer_only | 3 | 0.3160 | 0.0059 |
| vit_only | 3 | 0.3826 | 0.0108 |
| concat | 3 | 0.6357 | 0.0031 |
| attention | 3 | 0.6371 | 0.0057 |

## Repeated seeds (held-out FiWi CC, report only)

| Model | n | Mean FiWi CC | Std |
| --- | --- | --- | --- |
| concat | 3 | 0.3057 | 0.0053 |
| attention | 3 | 0.2984 | 0.0149 |

## Model size and inference time

Shipped `concat` checkpoint: 12,677,650 parameters, 48.47 MB.

| Path | Device | Mean ms | Std ms | p95 ms |
| --- | --- | --- | --- | --- |
| screenshot end-to-end | cuda | 23.36 | 2.00 | 26.46 |
| forward only | cuda | 7.48 | 0.76 | 8.76 |
| screenshot end-to-end | cpu | 42.18 | 1.26 | 43.83 |
| forward only | cpu | 29.19 | 1.16 | 31.00 |

Timing uses 5 warmup runs and 30 repeats on one FiWi screenshot. See `results/runtime.json`.

## Live-URL real DOM evaluation

Captured 8 / 8 public pages with Playwright and real DOM boxes.

| Measure | Value |
| --- | --- |
| Mean capture time | 4359 ms |
| Mean real-DOM inference | 32.3 ms |
| Mean screenshot-estimated inference | 47.2 ms |
| Mean real-DOM regions | 11.2 |
| Mean screenshot regions | 8.0 |
| Heatmap CC, real DOM vs screenshot features | 0.9984 |
| Heatmap SIM, real DOM vs screenshot features | 0.9812 |

Live pages have no eye-tracking ground truth, so this evaluation checks that real DOM capture works and compares real-DOM heatmaps with screenshot-estimated heatmaps.

See `results/url_eval.json`.

Commands:

```bash
python -m src.train --seeds 42,43,44
python -m src.train --no-pretrain --seeds 42,43,44 --models resnet_only,concat,attention
python -m src.evaluate
python -m src.runtime_eval
```

See `results/experiment_protocol.json`, `results/hparams_justification.md`, and `results/overfitting.json`.
