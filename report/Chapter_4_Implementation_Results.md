# Chapter 4: IMPLEMENTATION & RESULTS

**Project:** WebGaze — Multimodal webpage saliency prediction  
**Course:** CSDS4105 · B-Tech Course Project

> **Template note:** In `DS and AI-CSDS4105 - Final Review Report Template-Research`, Chapter 4 is already **Preprocessing Datasets**. This Implementation & Results content is therefore inserted in the official report as **Chapter 7 (sections 7.1–7.14)** in `report/Final_Review_Report_with_Results.docx`. See `Chapter_Implementation_Template_Validation.md`.

---

## 4.1 Implementation Overview

This chapter describes how the WebGaze system was built and what it achieved. The goal is to predict a **saliency heatmap** (where people are likely to look) for a static desktop webpage screenshot, optionally using live DOM layout when a URL is provided.

The implementation follows a clear pipeline:

1. **Download** SALICON, UEyes, and FiWi datasets  
2. **Preprocess** screenshots and saliency maps to 384×216 and extract layout/DOM region features  
3. **Train** models with SALICON pretraining, then UEyes fine-tuning  
4. **Evaluate** on held-out FiWi  
5. **Deploy** a FastAPI demo that accepts an image upload or a live URL  

The shipped model is the best multimodal fusion variant (**concat**), saved as `models/best_multimodal_model.pth`.

---

## 4.2 Development Environment

| Item | Choice |
| --- | --- |
| Language | Python 3 (Anaconda on Windows for local work) |
| Deep learning | PyTorch + torchvision |
| Web demo | FastAPI + Uvicorn |
| Browser capture | Playwright (Chromium) |
| Image / data tools | OpenCV, NumPy, Pandas, Pillow, SciPy |
| Reporting | Matplotlib, Seaborn, python-docx |
| Deployment | Docker / Dokploy (`Dockerfile`, `docker-compose.yml`) |
| OS (dev) | Windows 11 |
| CPU | AMD Ryzen 7 7800X3D, 16 logical processors |
| RAM | 15.11 GB |
| GPU | NVIDIA GeForce RTX 5070, 11.91 GB VRAM |
| Demo URL | `http://127.0.0.1:8000` |

Key packages are listed in `requirements.txt`. Torch is installed separately (CUDA wheel locally; CPU wheel in the Docker image).

---

## 4.3 Dataset Implementation

Three datasets are used; WebSaliency was planned earlier but **not used** (no reliable public download).

| Dataset | Role | Notes |
| --- | --- | --- |
| **SALICON** | Pretrain visual encoder | Natural-image saliency; teaches general “what looks salient” |
| **UEyes** | Fine-tune on webpages | **Webpage category only** (495 screenshots in UEyes) |
| **FiWi** | Held-out final test | **149** images; never used for training or model selection |

**UEyes webpage split (70% / 15% / 15%, sklearn `random_state=42`):**

| Split | Count | Share |
| --- | --- | --- |
| Train | **346** | 70% |
| Validation | **74** | 15% |
| Internal test | **75** | 15% |
| **Total webpage** | **495** | 100% |

UEyes as a whole has 1,980 UI screenshots (495 each of webpage, desktop, mobile, poster). This project keeps **webpage only**. Counts are written to `results/dataset_stats.json` during preprocessing.

**Preprocessing (`src.data.preprocess`):**

- Resize screenshots and ground-truth saliency maps to **384×216**  
- Extract up to **48** layout regions per page with structural features (position, size, brightness, contrast, hierarchy, element type, …)  
- Write `data/processed/manifest.csv` and per-sample `.npz` feature files  
- Mark FiWi rows as `test` only  
- Assign UEyes webpage rows to train/val/test with a fixed seed (never use FiWi for selection)  

**Feature paths:**

| Mode | Region source |
| --- | --- |
| Training / image upload | Estimated layout from the screenshot (`image_to_dom`) |
| Live URL demo | Real DOM boxes via Playwright (`boxes_to_dom`) |

Both paths use the **same feature schema** so one trained model serves both.

---

## 4.4 Model / Algorithm Implementation

Core code lives in `src/models/multimodal.py`.

**Architecture (multimodal path):**

1. **Visual branch** — ResNet-18 encoder with U-Net skip features  
2. **Structural branch** — region feature embedding + Transformer (or MLP for structure-only baselines)  
3. **Fusion** — concatenate tiled structure with visual maps (`concat`) or cross-attention then concat (`attention`)  
4. **Decoder** — U-Net (or upsample decoder for ViT / structure-only) → saliency heatmap  

**Variants trained:**

| Name | Image | Structure | Fusion |
| --- | --- | --- | --- |
| `resnet_only` | ResNet + U-Net | No | — |
| `vit_only` | Patch ViT | No | — |
| `mlp_only` | No | MLP → Gaussian paint | — |
| `transformer_only` | No | Transformer → paint | — |
| `concat` | Yes | Yes | Tile + concat |
| `attention` | Yes | Yes | Cross-attention + concat |

**Loss:** KL divergence + (1 − CC) + 0.1 × (−NSS), implemented as `saliency_loss`.

---

## 4.5 Model Training and Hyperparameter Configuration

Training script: `src/train.py`.

**Procedure:**

1. Seed RNG (`seed=42` by default; repeated seeds supported)  
2. Optionally pretrain `resnet_only` on SALICON (skip with `--no-pretrain` for RQ2)  
3. Fine-tune each variant on UEyes webpage **train**, monitor **validation**  
4. Early-stop on validation CC (patience=2) and restore the best epoch  
5. Save checkpoints, `history.json`, `selection.json`, and `overfitting.json`  
6. **Model selection uses UEyes validation CC only** (FiWi never chooses the winner)  
7. `src/evaluate.py` reports held-out **FiWi** metrics for the val-selected model  

**Default hyperparameters (with justification):**

| Hyperparameter | Default | Justification |
| --- | --- | --- |
| Input size | 384 × 216 | Fixed 16:9 webpage-like tensor for ResNet/U-Net |
| Max regions | 48 | Caps DOM/structure tokens per page |
| Optimizer | Adam | Stable for KL + CC saliency losses |
| Learning rate | 1e-4 | Fine-tune rate that preserves pretrained visual features |
| Weight decay | 1e-5 | Light regularization against memorizing overlays |
| Batch size | 8 | Fits this ResNet-18 multimodal setup; measured peak allocated VRAM was 0.78 GB |
| Pretrain epochs (SALICON) | 2 | Visual encoder converges quickly on SALICON |
| Fine-tune epochs (UEyes) | 6 (`vit_only`: 4) | Enough for webpage adaptation with early stopping |
| Early stopping | patience 2 on val CC | Stops when validation correlation stalls; restores best weights |
| Gradient clip | max norm 1.0 | Prevents KL spikes from destabilizing fusion |
| Seeds | 42 / 42,43,44 | Single run default; `--seeds` for mean±std robustness |

CLI overrides: `--epochs-pretrain`, `--epochs-finetune`, `--batch-size`, `--seed`, `--seeds`, `--patience`, `--no-pretrain`, `--models`.

**Training hardware (logged on this run):**

| Role | Spec |
| --- | --- |
| Training | Windows 11, AMD Ryzen 7 7800X3D, 15.11 GB RAM, NVIDIA GeForce RTX 5070 with 11.91 GB VRAM, PyTorch 2.11.0+cu128 |
| Peak allocated VRAM | 0.78 GB (`results/hardware.json`) |
| Demo / Dokploy | CPU container is enough: **2 vCPU**, **4–8 GB RAM**, **~20 GB** disk |

**Overfitting analysis:** each epoch logs `train_loss`, `val_loss`, and `overfit_gap`. The best validation-CC checkpoint is kept. See `results/overfitting.json`.

---

## 4.6 System / Application Implementation

The interactive prototype is a FastAPI app under `app/`.

| Component | Role |
| --- | --- |
| `app/main.py` | API: health, predict (upload/URL), sample |
| `app/static/index.html` | Demo UI layout |
| `app/static/js/app.js` | Client: upload/URL, overlay canvas, hotspot UI |
| `app/static/js/motion.js`, `app/static/js/hero-heat.js` | Animation layer (GSAP, ScrollTrigger, Lenis) and the hero gaze canvas |
| `app/static/css/system.css`, `app/static/css/site.css` | Design tokens and primitives; section styles |
| `app/static/vendor/` | Vendored GSAP, ScrollTrigger and Lenis (no build step, no CDN) |
| `src/infer.py` | Load checkpoint and run prediction |

**Main user flows:**

1. Upload a **webpage** screenshot → heatmap + overlay + ranked hotspots  
2. Enter a URL → Playwright captures screenshot + DOM → same prediction path  
3. Try a random bundled sample page (`/api/sample`)  

**Upload gate:** screenshot uploads must look like website UIs (axis-aligned layout, page bands or whitespace, layout regions). Photos and non-page images are rejected with a clear 400 error (`src/data/website_gate.py`). On this calibration, 475/495 UEyes webpage screenshots and 145/149 FiWi screenshots were accepted, while 49/400 SALICON photos were accepted.

Docker deployment exposes port **8000** and serves `uvicorn app.main:app`.

---

## 4.7 Experimental Setup

| Aspect | Setting |
| --- | --- |
| Pretrain data | SALICON train (+ val monitor) |
| Fine-tune data | UEyes webpage **train 346 / val 74** (internal test 75 unused for selection) |
| Final test data | FiWi only (**149** images) |
| Baseline | Center-bias Gaussian map |
| Selection rule | Best multimodal fusion by **UEyes validation CC** → `best_multimodal_model.pth` |
| Final reporting | FiWi metrics for the val-selected model only |
| RQ2 ablation | `--no-pretrain` (no SALICON warm-start) |
| Robustness | `--seeds 42,43,44` → mean±std on validation CC |
| Metrics | CC ↑, NSS ↑, AUC-Judd ↑, SIM ↑, KL-Divergence ↓ |
| Scope | Static **desktop** pages |

Evaluation script: `src/evaluate.py` → `results/metrics.json`, figures, and RESULTS notes.  
Runtime / live-URL script: `src/runtime_eval.py` → `results/runtime.json` and `results/url_eval.json`.

**Primary seed-42 selection:** `concat` wins on UEyes val CC (**0.6392**) over `attention` (**0.6308**). Across seeds 42/43/44, mean val CC is concat **0.6357 ± 0.0031** and attention **0.6371 ± 0.0057**. FiWi is used only afterward for held-out reporting. The shipped checkpoint stays the seed-42 validation winner.

---

## 4.8 Model Results

On held-out **FiWi** (149 images), after **validation-based** selection, the reported model is **`concat`**.

| Model | CC | NSS | AUC-Judd | SIM | KL ↓ |
| --- | --- | --- | --- | --- | --- |
| center_bias | 0.182 | 0.595 | 0.673 | 0.242 | 2.165 |
| resnet_only | 0.312 | 1.075 | 0.768 | 0.284 | 1.684 |
| mlp_only | 0.161 | 0.526 | 0.644 | 0.203 | 1.986 |
| transformer_only | 0.146 | 0.473 | 0.625 | 0.207 | 1.985 |
| vit_only | 0.194 | 0.647 | 0.684 | 0.217 | 1.924 |
| **concat (val-selected)** | **0.311** | **1.075** | **0.771** | **0.285** | **1.678** |
| attention | 0.313 | 1.085 | 0.768 | 0.283 | 1.683 |

Saved artifact: `models/best_multimodal_model.pth` (`best_model = concat`).

---

## 4.9 Performance Evaluation

Saliency is not classification, so there is **no single accuracy %**. Performance is judged with standard map/fixation metrics:

| Metric | Direction | Meaning |
| --- | --- | --- |
| **CC** | Higher better | Correlation with human saliency map |
| **NSS** | Higher better | Predicted values at real fixation locations |
| **AUC-Judd** | Higher better | Ranking fixated vs non-fixated pixels (~0.5 ≈ chance) |
| **SIM** | Higher better | Distribution / histogram overlap |
| **KL-Divergence** | Lower better | How far prediction is from the human map |

**Val-selected concat scores:** CC ≈ **0.311**, NSS ≈ **1.075**, AUC-Judd ≈ **0.771**, SIM ≈ **0.285**, KL ≈ **1.678**.

**Model size and inference time (concat, `results/runtime.json`):**

| Item | Value |
| --- | --- |
| Parameters | 12,677,650 |
| Checkpoint size | 48.47 MB |
| GPU screenshot end-to-end | 23.36 ± 2.00 ms |
| GPU forward only | 7.48 ± 0.76 ms |
| CPU screenshot end-to-end | 42.18 ± 1.26 ms |
| CPU forward only | 29.19 ± 1.16 ms |

Timing used 5 warmup runs and 30 repeats on one FiWi screenshot. End-to-end includes resize, image-to-DOM features, and the forward pass.

---

## 4.10 Comparative Results

Key comparisons on FiWi:

- **Selection vs test:** `concat` won UEyes validation (CC 0.6392) and is the shipped model. On held-out FiWi, concat CC is **0.311**, attention **0.313**, and resnet_only **0.312**. Those FiWi numbers are reported only; they did not choose the winner.  
- **Fusion styles:** seed 42 validation preferred concat; later seeds sometimes preferred attention. Mean val CC is close (concat 0.636, attention 0.637).  
- **Structure-only:** `mlp_only` / `transformer_only` underperform → image appearance remains essential.  
- **ViT baseline:** `vit_only` (CC 0.194) is weaker than ResNet under this data/compute setup.  
- **Center bias:** All strong models beat the Gaussian center prior (CC 0.182).  
- **RQ2:** skipping SALICON pretraining lowered seed-42 val CC for resnet_only, concat, and attention.  
- **Live URL / real DOM:** 8/8 public pages captured. Real DOM averaged 11.2 regions versus 8.0 screenshot-estimated regions and recovered text/font cues. Heatmaps stayed very close (mean CC 0.9984). These live pages have no eye-tracking labels, so this is a runtime and agreement check, not a FiWi accuracy score.

**Defendable claim:** under this protocol, the fusion winner is chosen on UEyes validation, then scored on held-out FiWi. Multimodal models and ResNet-only both beat structure-only baselines and center bias.

---

## 4.11 Error / Failure Analysis

Observed / expected failure modes:

1. **Unusual layouts** — pages with atypical structure or sparse regions can produce weak or diffuse maps.  
2. **Screenshot-only features** — training uses estimated regions; text length / font size are often missing compared with live DOM.  
3. **Structure-only models** — without pixels, performance collapses toward weak priors.  
4. **Domain gap** — SALICON is natural images; UEyes adapts to web UI, but FiWi pages can still differ in style/density.  
5. **Scope limits** — static desktop only; no mobile layouts, scrolling video, or interactive hover states.  
6. **Hard saliency cases** — low-contrast content, ads/clutter, or multiple competing foci reduce agreement with human maps (higher KL, lower CC/SIM).

These limitations motivate reporting multiple metrics rather than a single score, and keeping FiWi strictly held out.

---

## 4.12 System / Prototype Results

The working prototype demonstrates end-to-end use:

- Loads `best_multimodal_model.pth` once (lazy cache)  
- Accepts **file upload** or **URL**  
- Returns screenshot, color heatmap, overlay, region list, and ranked **hotspots**  
- Sample FiWi page available for quick demo  

Operational checks: `GET /api/health`, `POST /api/predict`, `GET /api/sample`. Local run uses Uvicorn on port 8000; containerized run matches Dokploy/Docker deployment.

Live-URL evaluation (`results/url_eval.json`): mean capture **4359 ms**, mean real-DOM inference **32.3 ms**. Example pages included Wikipedia, Hacker News, Python.org, BBC News, and GitHub.

---

## 4.13 Results Summary

| Item | Outcome |
| --- | --- |
| Best model | `concat` multimodal fusion, selected on UEyes val CC |
| Test set | FiWi, 149 images (held out) |
| Val-selected CC / AUC-Judd | 0.311 / 0.771 |
| vs ResNet-only | FiWi CC is essentially tied (0.311 vs 0.312); selection did not use FiWi |
| vs attention fusion | Concat won seed-42 validation; attention had a slightly higher seed-42 FiWi CC |
| Model size / GPU latency | 12.68M parameters, 48.47 MB, 23.4 ms screenshot inference |
| Live-URL DOM check | 8/8 pages captured; real-DOM vs screenshot heatmap CC 0.998 |
| Deliverable | Trained weights + FastAPI WebGaze demo |
| Data note | WebSaliency unused; SALICON + UEyes + FiWi only |

Overall, the implementation meets the project aim: a multimodal webpage saliency system with measurable FiWi results and a usable interactive prototype.

---

## 4.14 Chapter Summary

This chapter covered implementation and results for WebGaze. Datasets were prepared and split so FiWi remains an honest final test. Models were implemented with ResNet (and baselines), structural encoders, and concat/attention fusion, then trained with SALICON pretraining and UEyes fine-tuning. The FastAPI application exposes the validation-selected checkpoint for screenshot and live-URL demos. Seed 42 validation selected **concat**; FiWi scores are reported only after that choice, while acknowledging layout estimation gaps and static-desktop scope limits.
