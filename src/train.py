"""SALICON pretrain → UEyes fine-tune. Model selection uses UEyes validation only."""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import shutil
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.config import MODELS_DIR, RESULTS
from src.data.dataset import AttentionDataset, load_manifest
from src.metrics.saliency import average_scores, score_pair
from src.models.multimodal import build_model, saliency_loss

# Justified defaults for this project size (384×216, ResNet-18 + light structure branch).
DEFAULT_LR = 1e-4
DEFAULT_WEIGHT_DECAY = 1e-5
DEFAULT_BATCH_SIZE = 8
DEFAULT_PRETRAIN_EPOCHS = 2
DEFAULT_FINETUNE_EPOCHS = 6
DEFAULT_PATIENCE = 2
DEFAULT_SEEDS = (42, 43, 44)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader(frame: pd.DataFrame, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(
        AttentionDataset(frame),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def run_epoch(model, loader, optimizer, device, train: bool) -> float:
    model.train(train)
    total = 0.0
    count = 0
    for batch in loader:
        image, struct, mask, target, fixation = [item.to(device, non_blocking=True) for item in batch]
        with torch.set_grad_enabled(train):
            pred = model(image, struct, mask)
            loss = saliency_loss(pred.float(), target, fixation)
        if train:
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                continue
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        total += float(loss.detach()) * image.size(0)
        count += image.size(0)
    return total / max(count, 1)


@torch.no_grad()
def evaluate_loader(model, loader, device) -> tuple[float, dict[str, float]]:
    model.eval()
    total = 0.0
    count = 0
    scores = []
    for batch in loader:
        image, struct, mask, target, fixation = [item.to(device, non_blocking=True) for item in batch]
        pred = model(image, struct, mask)
        loss = saliency_loss(pred.float(), target, fixation)
        total += float(loss.detach()) * image.size(0)
        count += image.size(0)
        pred_np = pred.float().cpu().numpy()
        target_np = target.cpu().numpy()
        fix_np = fixation.cpu().numpy()
        for index in range(pred_np.shape[0]):
            scores.append(score_pair(pred_np[index, 0], target_np[index, 0], fix_np[index, 0]))
    return total / max(count, 1), average_scores(scores)


def fit(
    model,
    train_loader,
    val_loader,
    device,
    epochs: int,
    lr: float,
    tag: str,
    history: list,
    patience: int = DEFAULT_PATIENCE,
) -> float:
    """Train with early stopping on validation CC (restore best weights)."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=DEFAULT_WEIGHT_DECAY)
    best_cc = -1e9
    best_state = None
    best_epoch = 0
    idle = 0
    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(model, train_loader, optimizer, device, True)
        val_loss, scores = evaluate_loader(model, val_loader, device)
        gap = float(val_loss - train_loss)
        row = {
            "model": tag,
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "overfit_gap": gap,
            **scores,
        }
        history.append(row)
        print(
            f"{tag} epoch {epoch}/{epochs}  train {train_loss:.4f}  val {val_loss:.4f}  "
            f"CC {scores['CC']:.4f}  NSS {scores['NSS']:.4f}  KL {scores['KL-Divergence']:.4f}  "
            f"gap {gap:.4f}"
        )
        if scores["CC"] > best_cc + 1e-4:
            best_cc = scores["CC"]
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            idle = 0
        else:
            idle += 1
            if patience > 0 and idle >= patience:
                print(f"{tag} early stop at epoch {epoch} (best epoch {best_epoch}, val CC {best_cc:.4f})")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return float(best_cc)


def copy_matching(destination, source_state: dict) -> None:
    own = destination.state_dict()
    transferred = 0
    for key, value in source_state.items():
        if key in own and own[key].shape == value.shape:
            own[key] = value
            transferred += 1
    destination.load_state_dict(own)
    print(f"transferred {transferred} tensors")


def _cpu_name() -> str:
    if os.name == "nt":
        try:
            import winreg

            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            winreg.CloseKey(key)
            return str(name).strip()
        except Exception:
            pass
    return platform.processor() or platform.machine()


def _ram_gb() -> float | None:
    try:
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return round(status.ullTotalPhys / (1024**3), 2)
    except Exception:
        return None


def describe_hardware(device: torch.device) -> dict:
    info = {
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "cpu": _cpu_name(),
        "cpu_logical_processors": os.cpu_count(),
        "ram_gb": _ram_gb(),
        "torch": torch.__version__,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": None,
        "gpu_memory_gb": None,
        "peak_allocated_gb": None,
    }
    if device.type == "cuda":
        info["gpu_name"] = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        info["gpu_memory_gb"] = round(props.total_memory / (1024**3), 2)
        torch.cuda.reset_peak_memory_stats()
    return info


def overfitting_summary(history: list[dict]) -> dict:
    by_model: dict[str, list[dict]] = {}
    for row in history:
        by_model.setdefault(row["model"], []).append(row)
    summary = {}
    for name, rows in by_model.items():
        best = rows[0]
        best_cc = float(best.get("CC", -1e9))
        for row in rows[1:]:
            cc = float(row.get("CC", -1e9))
            if cc > best_cc + 1e-4:
                best = row
                best_cc = cc
        last = rows[-1]
        summary[name] = {
            "epochs_run": len(rows),
            "best_epoch": best["epoch"],
            "best_val_cc": best.get("CC"),
            "final_train_loss": last.get("train_loss"),
            "final_val_loss": last.get("val_loss"),
            "final_overfit_gap": last.get("overfit_gap", last.get("val_loss", 0) - last.get("train_loss", 0)),
            "note": (
                "val loss rising above train loss suggests mild overfitting; "
                "early stopping keeps the best validation checkpoint."
                if (last.get("val_loss", 0) - last.get("train_loss", 0)) > 0.15
                else "train/val losses stayed relatively aligned."
            ),
        }
    return summary


def write_hparams_justification(path: Path, args: argparse.Namespace, hardware: dict) -> None:
    text = f"""# Training configuration justification

## Defaults

| Setting | Value | Why |
| --- | --- | --- |
| Input size | 384×216 | Fixed 16:9 webpage-like tensor for ResNet/U-Net |
| Batch size | {args.batch_size} | Fits this ResNet-18 multimodal setup; measured peak allocated VRAM is recorded in hardware.json |
| Optimizer | Adam | Stable for saliency KL+CC losses |
| Learning rate | {DEFAULT_LR} | Standard fine-tune rate; avoids wiping ImageNet/SALICON features |
| Weight decay | {DEFAULT_WEIGHT_DECAY} | Light regularization against overlay memorization |
| Pretrain epochs | {args.epochs_pretrain} | SALICON converges quickly for the visual encoder |
| Fine-tune epochs | {args.epochs_finetune} | Enough for UEyes webpage adaptation with early stopping |
| Early stopping | patience={args.patience} on val CC | Stops when validation correlation stalls; restores best epoch |
| Gradient clip | max-norm 1.0 | Prevents KL spikes from breaking fusion runs |
| Seeds | {args.seeds or args.seed} | Repeated runs for mean±std stability (RQ robustness) |
| No-pretrain ablation | `--no-pretrain` run | Measures SALICON contribution for RQ2 without overwriting the main checkpoints |

## Hardware (this run)

```json
{json.dumps(hardware, indent=2)}
```

## Selection policy

Model selection uses **UEyes validation CC only**. FiWi remains a held-out final test and is never used to pick the winner.
"""
    path.write_text(text, encoding="utf-8")


def completed_run(out_dir: Path, args: argparse.Namespace) -> dict | None:
    selection_path = out_dir / "selection.json"
    models_dir = out_dir / "models"
    if not selection_path.exists():
        return None
    needed = [name.strip() for name in args.models.split(",") if name.strip()]
    if not args.no_pretrain:
        needed.append("resnet_pretrain")
    needed.append("best_multimodal_model")
    if any(not (models_dir / f"{name}.pth").exists() for name in needed):
        return None
    if not (out_dir / "history.json").exists() or not (out_dir / "overfitting.json").exists():
        return None
    return json.loads(selection_path.read_text(encoding="utf-8"))


def merge_hardware(current: dict) -> dict:
    path = RESULTS / "hardware.json"
    if not path.exists():
        return current
    try:
        previous = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return current
    peaks = [value for value in (previous.get("peak_allocated_gb"), current.get("peak_allocated_gb")) if value is not None]
    merged = {**previous, **current}
    merged["peak_allocated_gb"] = max(peaks) if peaks else None
    return merged


def run_once(
    args: argparse.Namespace,
    seed: int,
    device: torch.device,
    loaders: dict,
    out_dir: Path,
) -> dict:
    seed_everything(seed)
    history: list[dict] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir = out_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    visual_state = None
    if not args.no_pretrain:
        visual = build_model("resnet_only").to(device)
        print(f"[seed {seed}] pretraining ResNet+U-Net on SALICON")
        fit(
            visual,
            loaders["train_sal"],
            loaders["val_sal"],
            device,
            args.epochs_pretrain,
            DEFAULT_LR,
            "resnet_pretrain",
            history,
            patience=args.patience,
        )
        visual_state = {key: value.detach().cpu().clone() for key, value in visual.state_dict().items()}
        torch.save({"model_name": "resnet_only", "state_dict": visual_state}, models_dir / "resnet_pretrain.pth")
    else:
        print(f"[seed {seed}] skipping SALICON pretraining (RQ2 no-pretrain ablation)")

    finetune_names = [name.strip() for name in args.models.split(",") if name.strip()]
    val_scores: dict[str, float] = {}
    for name in finetune_names:
        print(f"[seed {seed}] fine-tuning {name}")
        model = build_model(name).to(device)
        if visual_state is not None and name in {"resnet_only", "concat", "attention"}:
            copy_matching(model, visual_state)
        epochs = 4 if name == "vit_only" else args.epochs_finetune
        best_cc = fit(
            model,
            loaders["train_web"],
            loaders["val_web"],
            device,
            epochs,
            DEFAULT_LR,
            name,
            history,
            patience=args.patience,
        )
        val_scores[name] = best_cc
        torch.save({"model_name": name, "state_dict": model.state_dict()}, models_dir / f"{name}.pth")

    fusion = {name: val_scores[name] for name in ("concat", "attention") if name in val_scores}
    selected = max(fusion, key=fusion.get) if fusion else max(val_scores, key=val_scores.get)
    shutil.copy(models_dir / f"{selected}.pth", models_dir / "best_multimodal_model.pth")
    selection = {
        "seed": seed,
        "no_pretrain": bool(args.no_pretrain),
        "selected_model": selected,
        "selection_metric": "ueyes_val_cc",
        "val_scores": val_scores,
        "note": "Winner chosen on UEyes validation only; FiWi is reserved for final testing.",
    }
    (out_dir / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out_dir / "overfitting.json").write_text(json.dumps(overfitting_summary(history), indent=2), encoding="utf-8")
    print(f"[seed {seed}] selected {selected} by UEyes val CC {val_scores.get(selected)}")
    return selection


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs-pretrain", type=int, default=DEFAULT_PRETRAIN_EPOCHS)
    parser.add_argument("--epochs-finetune", type=int, default=DEFAULT_FINETUNE_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=42, help="Used when --seeds is omitted")
    parser.add_argument(
        "--seeds",
        type=str,
        default="",
        help="Comma-separated seeds for repeated runs (e.g. 42,43,44)",
    )
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE, help="Early-stop patience on val CC")
    parser.add_argument(
        "--no-pretrain",
        action="store_true",
        help="Skip SALICON pretraining (RQ2 ablation)",
    )
    parser.add_argument(
        "--models",
        type=str,
        default="resnet_only,mlp_only,transformer_only,vit_only,concat,attention",
        help="Comma-separated fine-tune model names",
    )
    args = parser.parse_args()
    seeds = [int(part.strip()) for part in args.seeds.split(",") if part.strip()]
    if not seeds:
        seeds = [args.seed]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hardware = describe_hardware(device)
    print("device", hardware)

    frame = load_manifest()
    sal_train = frame[(frame.dataset == "salicon") & (frame.split == "train")]
    sal_val = frame[(frame.dataset == "salicon") & (frame.split == "val")]
    if sal_val.empty and len(sal_train) > 20:
        sal_val = sal_train.sample(min(400, max(1, len(sal_train) // 10)), random_state=seeds[0])
        sal_train = sal_train.drop(sal_val.index)
    elif len(sal_val) > 400:
        sal_val = sal_val.sample(400, random_state=seeds[0])
    web_train = frame[(frame.dataset == "ueyes") & (frame.split == "train")]
    web_val = frame[(frame.dataset == "ueyes") & (frame.split == "val")]
    web_test = frame[(frame.dataset == "ueyes") & (frame.split == "test")]
    if web_train.empty or web_val.empty:
        raise RuntimeError("UEyes webpage train/val split is empty. Check preprocessing labels.")
    if sal_train.empty and not args.no_pretrain:
        raise RuntimeError("SALICON training split is empty.")
    dataset_stats = {
        "salicon_train": int(len(sal_train)),
        "salicon_val": int(len(sal_val)),
        "ueyes_webpage_train": int(len(web_train)),
        "ueyes_webpage_val": int(len(web_val)),
        "ueyes_webpage_test": int(len(web_test)),
        "ueyes_webpage_total": int(len(web_train) + len(web_val) + len(web_test)),
        "split_policy": "UEyes webpage-only 70%/15%/15% (sklearn, seed 42 in preprocess)",
        "source_ueyes_webpage_images": 495,
    }
    print(
        f"SALICON train {len(sal_train)} val {len(sal_val)} | "
        f"UEyes webpage train {len(web_train)} val {len(web_val)} test {len(web_test)}"
    )

    sample = AttentionDataset(web_train.iloc[:1])
    _image, struct, _mask, _sal, _fix = sample[0]
    expected = build_model("attention").struct_mlp[0].in_features
    if struct.shape[-1] != expected:
        raise RuntimeError(
            f"Structural feature dim {struct.shape[-1]} != model dim {expected}. "
            "Re-run: python -m src.data.preprocess"
        )

    loaders = {
        "train_sal": make_loader(sal_train, args.batch_size, True) if len(sal_train) else None,
        "val_sal": make_loader(sal_val, args.batch_size, False) if len(sal_val) else None,
        "train_web": make_loader(web_train, args.batch_size, True),
        "val_web": make_loader(web_val, args.batch_size, False),
    }

    RESULTS.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS / "dataset_stats.json").write_text(json.dumps(dataset_stats, indent=2), encoding="utf-8")
    hardware = merge_hardware(hardware)
    (RESULTS / "hardware.json").write_text(json.dumps(hardware, indent=2), encoding="utf-8")
    write_hparams_justification(RESULTS / "hparams_justification.md", args, hardware)

    tag = "nopretrain" if args.no_pretrain else "pretrain"
    seed_summaries = []
    for seed in seeds:
        run_dir = RESULTS / "runs" / f"{tag}_seed{seed}"
        summary = completed_run(run_dir, args)
        if summary is not None:
            print(f"[seed {seed}] reusing completed {tag} run at {run_dir}")
            history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
            (run_dir / "overfitting.json").write_text(
                json.dumps(overfitting_summary(history), indent=2),
                encoding="utf-8",
            )
        else:
            summary = run_once(args, seed, device, loaders, run_dir)
        seed_summaries.append(summary)
        # Primary/default artifacts come from the first pretrained seed for evaluate/demo continuity.
        if seed == seeds[0] and not args.no_pretrain:
            for name in list(Path(run_dir / "models").glob("*.pth")):
                shutil.copy(name, MODELS_DIR / name.name)
            shutil.copy(run_dir / "history.json", RESULTS / "history.json")
            shutil.copy(run_dir / "selection.json", RESULTS / "selection.json")
            shutil.copy(run_dir / "overfitting.json", RESULTS / "overfitting.json")
        elif seed == seeds[0] and args.no_pretrain:
            ablation_dir = MODELS_DIR / "no_pretrain"
            ablation_dir.mkdir(parents=True, exist_ok=True)
            for name in list(Path(run_dir / "models").glob("*.pth")):
                shutil.copy(name, ablation_dir / name.name)
            shutil.copy(run_dir / "history.json", RESULTS / "history_no_pretrain.json")
            shutil.copy(run_dir / "selection.json", RESULTS / "selection_no_pretrain.json")

    # Aggregate repeated seeds for RQ robustness reporting.
    by_model: dict[str, list[float]] = {}
    for summary in seed_summaries:
        for name, score in summary.get("val_scores", {}).items():
            by_model.setdefault(name, []).append(float(score))
    aggregate = {
        name: {
            "n": len(scores),
            "mean_val_cc": float(np.mean(scores)),
            "std_val_cc": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
            "scores": scores,
        }
        for name, scores in by_model.items()
    }
    if device.type == "cuda":
        hardware["peak_allocated_gb"] = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
        hardware = merge_hardware(hardware)
        (RESULTS / "hardware.json").write_text(json.dumps(hardware, indent=2), encoding="utf-8")
        write_hparams_justification(RESULTS / "hparams_justification.md", args, hardware)
    (RESULTS / f"seed_summary_{tag}.json").write_text(
        json.dumps(
            {
                "tag": tag,
                "seeds": seeds,
                "runs": seed_summaries,
                "aggregate_val_cc": aggregate,
                "selection_rule": "per-seed winner by UEyes validation CC; FiWi unused for selection",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("saved checkpoints, history, selection, overfitting, and seed summary")


if __name__ == "__main__":
    main()
