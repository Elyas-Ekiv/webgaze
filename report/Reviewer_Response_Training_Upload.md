# Reviewer response — training protocol, reporting, upload gate

## Dataset sizes and hardware

| Item | Value |
| --- | --- |
| UEyes webpage screenshots | **495** |
| UEyes train / val / test | **346 / 74 / 75** (70% / 15% / 15%, seed 42) |
| SALICON train / val used | **10000 / 400** |
| FiWi held-out test | **149** |
| Training OS | Windows 11 |
| CPU | AMD Ryzen 7 7800X3D (16 logical processors) |
| RAM | 15.11 GB |
| GPU | NVIDIA GeForce RTX 5070, 11.91 GB VRAM |
| Peak allocated VRAM | 0.78 GB |
| PyTorch | 2.11.0+cu128 |
| Demo hardware | CPU, 2 vCPU, 4–8 GB RAM |

Artifacts: `results/dataset_stats.json`, `results/hardware.json`.

## Model selection no longer uses FiWi

- Winner is chosen by **UEyes validation CC** (`results/selection.json`).
- FiWi is used only for final held-out reporting.
- Primary seed 42 selects **`concat`** (val CC 0.6392 > attention 0.6308).
- Held-out FiWi CC for that checkpoint is 0.3109. Attention scored 0.3130 on FiWi, but FiWi was not used to change the winner.

## RQ2 no-pretraining + repeated seeds

```bash
python -m src.train --seeds 42,43,44
python -m src.train --no-pretrain --seeds 42,43,44 --models resnet_only,concat,attention
python -m src.evaluate
```

Repeated-seed UEyes val CC:

| Model | Mean | Std |
| --- | --- | --- |
| concat | 0.6357 | 0.0031 |
| attention | 0.6371 | 0.0057 |

Seed 42 selected concat. Seeds 43 and 44 selected attention. The shipped checkpoint remains the primary seed-42 validation winner.

No-pretrain seed-42 UEyes val CC: resnet_only 0.6086, concat 0.6060, attention 0.6148. Pretraining raised validation CC for all three models. Full tables: `results/seed_summary_pretrain.json`, `results/seed_summary_nopretrain.json`, `results/metrics.json`.

## Hyperparameters, early stopping, overfitting

- Early stopping on validation CC (patience=2), restore best epoch.
- Logged overfitting gap (`val_loss - train_loss`) in history + `results/overfitting.json`.
- On the primary run, concat peaked at epoch 2 (val CC 0.6392) and stopped at epoch 4 after the train/val gap widened.
- Written justification: `results/hparams_justification.md` and Chapter 4.5 table.

## Inference time, model size, live-URL DOM

| Item | Value |
| --- | --- |
| Concat parameters | 12,677,650 |
| Concat checkpoint | 48.47 MB |
| GPU screenshot end-to-end | 23.36 ms mean (30 repeats) |
| CPU screenshot end-to-end | 42.18 ms mean (30 repeats) |
| Live pages captured | 8 / 8 |
| Mean capture time | 4359 ms |
| Real DOM vs screenshot heatmap CC | 0.9984 |

Live pages have no eye-tracking ground truth. The URL check confirms Playwright capture, real DOM features, and prediction agreement with the screenshot path. Artifacts: `results/runtime.json`, `results/url_eval.json`.

## Website-only uploads

Uploaded images are checked by `src/data/website_gate.py` (aspect ratio, axis-aligned layout, page bands / whitespace, layout regions). Non-website photos are rejected with HTTP 400 before prediction.

Calibration on this machine: UEyes webpage screenshots 475/495 accepted, FiWi 145/149 accepted, SALICON natural photos 49/400 accepted, synthetic noise/face/landscape rejected.
