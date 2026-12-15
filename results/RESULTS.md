# Experimental results

Best multimodal checkpoint (selected on **UEyes validation CC**): `concat`

## Dataset sizes

| Dataset | Role | Count |
| --- | --- | --- |
| UEyes webpage total | Fine-tune source | 495 |
| UEyes webpage train | Fine-tune | 346 (70%) |
| UEyes webpage val | Model selection | 74 (15%) |
| UEyes webpage test | Internal holdout (not used for selection) | 75 (15%) |
| FiWi | Final held-out test | 149 |

## Training hardware

| Role | Minimum / intended |
| --- | --- |
| Training | NVIDIA CUDA GPU ≥8 GB VRAM, ≥16 GB RAM, ~100 GB disk |
| Demo / Dokploy | CPU, 2 vCPU, 4–8 GB RAM, ~20 GB disk |

Exact GPU name for the original run was not logged; new runs write `results/hardware.json`.

## UEyes validation selection

| Model | Best val CC |
| --- | --- |
| concat | 0.6436 |
| attention | 0.6384 |
| resnet_only | 0.6312 |
| vit_only | 0.3515 |
| mlp_only | 0.3230 |
| transformer_only | 0.3185 |

## Held-out FiWi test (149 images)

| Model | CC | NSS | AUC-Judd | SIM | KL-Divergence |
| --- | --- | --- | --- | --- | --- |
| center_bias | 0.1817 | 0.5952 | 0.6734 | 0.2422 | 2.1649 |
| resnet_only | 0.2793 | 0.9599 | 0.7606 | 0.2873 | 1.7724 |
| mlp_only | 0.1533 | 0.5011 | 0.6300 | 0.1994 | 1.9998 |
| transformer_only | 0.1568 | 0.5143 | 0.6372 | 0.2093 | 1.9704 |
| vit_only | 0.1652 | 0.5400 | 0.6540 | 0.2008 | 1.9928 |
| concat | 0.3146 | 1.0902 | 0.7745 | 0.2974 | 1.6580 |
| attention | 0.3037 | 1.0553 | 0.7598 | 0.2960 | 1.7608 |

## RQ2 / repeated seeds

Commands (require local datasets):

```bash
python -m src.train --seeds 42,43,44
python -m src.train --no-pretrain --seeds 42,43,44 --models resnet_only,concat,attention
python -m src.evaluate
```

See `results/experiment_protocol.json` and `results/hparams_justification.md`.
