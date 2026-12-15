# Reviewer response — training protocol, reporting, upload gate

## Dataset sizes and hardware

| Item | Value |
| --- | --- |
| UEyes webpage screenshots | **495** |
| UEyes train / val / test | **346 / 74 / 75** (70% / 15% / 15%, seed 42) |
| FiWi held-out test | **149** |
| Training hardware (intended) | NVIDIA CUDA GPU ≥8 GB VRAM, ≥16 GB RAM, ~100 GB disk |
| Demo hardware | CPU, 2 vCPU, 4–8 GB RAM |

Artifacts: `results/dataset_stats.json`, `results/hardware.json`.

## Model selection no longer uses FiWi

- **Before:** `src/evaluate.py` picked concat vs attention by FiWi CC (test leakage into selection).
- **Now:** winner is chosen by **UEyes validation CC** (`results/selection.json`).
- FiWi is used only for final held-out reporting.
- On the existing run, validation still selects **`concat`** (val CC 0.6436 > attention 0.6384).

## RQ2 no-pretraining + repeated seeds

```bash
python -m src.train --seeds 42,43,44
python -m src.train --no-pretrain --seeds 42,43,44 --models resnet_only,concat,attention
python -m src.evaluate
```

These commands are implemented in `src/train.py`. Full multi-seed / no-pretrain tables need the local SALICON+UEyes processed data (not present in the cloud agent VM). Protocol: `results/experiment_protocol.json`.

## Hyperparameters, early stopping, overfitting

- Early stopping on validation CC (patience=2), restore best epoch.
- Logged overfitting gap (`val_loss - train_loss`) in history + `results/overfitting.json`.
- Written justification: `results/hparams_justification.md` and Chapter 4.5 table.

## Website-only uploads

Uploaded images are checked by `src/data/website_gate.py` (aspect ratio, UI edge structure, layout region count). Non-website photos are rejected with HTTP 400 before prediction.
