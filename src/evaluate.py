"""Evaluate held-out FiWi. Model selection uses UEyes validation only."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.config import FIGURES, IMG_H, IMG_W, MODELS_DIR, RESULTS, ROOT
from src.data.dataset import AttentionDataset, load_manifest
from src.infer import heatmap_to_color, load_checkpoint, predict_bgr
from src.metrics.saliency import average_scores, score_pair
from src.models.multimodal import build_model


def center_bias() -> np.ndarray:
    ys = np.linspace(-1.0, 1.0, IMG_H)
    xs = np.linspace(-1.0, 1.0, IMG_W)
    xx, yy = np.meshgrid(xs, ys)
    bias = np.exp(-(xx ** 2 + yy ** 2) / (2 * 0.35 ** 2))
    return (bias / bias.max()).astype(np.float32)


@torch.no_grad()
def score_model(name: str, frame: pd.DataFrame, device: torch.device) -> dict[str, float]:
    if name == "center_bias":
        bias = center_bias()
        scores = []
        for _, row in frame.iterrows():
            target = cv2.imread(row["saliency"], cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
            fixation = cv2.imread(row["fixation"], cv2.IMREAD_GRAYSCALE)
            scores.append(score_pair(bias, target, fixation > 127))
        return average_scores(scores)

    path = MODELS_DIR / f"{name}.pth"
    return score_checkpoint(path, frame, device)


@torch.no_grad()
def score_checkpoint(path: Path, frame: pd.DataFrame, device: torch.device) -> dict[str, float]:
    payload = torch.load(path, map_location=device, weights_only=False)
    model = build_model(payload["model_name"]).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    loader_rows = frame.reset_index(drop=True)
    scores = []
    dataset = AttentionDataset(loader_rows)
    for index in range(len(dataset)):
        image, struct, mask, target, fixation = dataset[index]
        pred = model(
            image.unsqueeze(0).to(device),
            struct.unsqueeze(0).to(device),
            mask.unsqueeze(0).to(device),
        )
        scores.append(
            score_pair(
                pred[0, 0].float().cpu().numpy(),
                target[0].numpy(),
                fixation[0].numpy(),
            )
        )
    return average_scores(scores)


def plot_metrics(table: dict[str, dict[str, float]], dest: Path) -> None:
    metrics = ["CC", "NSS", "AUC-Judd", "SIM", "KL-Divergence"]
    models = list(table)
    fig, axes = plt.subplots(1, len(metrics), figsize=(16, 3.6), constrained_layout=True)
    for ax, metric in zip(axes, metrics):
        values = [table[model][metric] for model in models]
        ax.barh(models, values, color="#0f6e6e")
        ax.set_title(metric)
        ax.tick_params(axis="y", labelsize=8)
    fig.suptitle("FiWi saliency metrics")
    fig.savefig(dest, dpi=140)
    plt.close(fig)


def plot_history(dest: Path) -> None:
    history_path = RESULTS / "history.json"
    if not history_path.exists():
        return
    history = json.loads(history_path.read_text(encoding="utf-8"))
    frame = pd.DataFrame(history)
    fig, ax = plt.subplots(figsize=(8, 4.2), constrained_layout=True)
    for name, group in frame.groupby("model"):
        ax.plot(group["epoch"], group["CC"], marker="o", label=name)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation CC")
    ax.set_title("Validation correlation during training")
    ax.legend(fontsize=8, ncol=2)
    fig.savefig(dest, dpi=140)
    plt.close(fig)


def plot_qualitative(model, device, frame: pd.DataFrame, dest: Path) -> None:
    sample = frame.sample(n=min(6, len(frame)), random_state=42)
    fig, axes = plt.subplots(len(sample), 4, figsize=(12, 2.3 * len(sample)), constrained_layout=True)
    if len(sample) == 1:
        axes = np.array([axes])
    for row_index, (_, row) in enumerate(sample.iterrows()):
        image = cv2.cvtColor(cv2.imread(row["image"]), cv2.COLOR_BGR2RGB)
        target = cv2.imread(row["saliency"], cv2.IMREAD_GRAYSCALE)
        heatmap, _ = predict_bgr(model, cv2.imread(row["image"]), device)
        overlay = cv2.addWeighted(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), 0.55, heatmap_to_color(heatmap), 0.45, 0)
        overlay = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
        titles = ["Webpage", "Human saliency", "Prediction", "Overlay"]
        panels = [image, target, heatmap, overlay]
        cmaps = [None, "jet", "jet", None]
        for col, (panel, title, cmap) in enumerate(zip(panels, titles, cmaps)):
            axes[row_index, col].imshow(panel, cmap=cmap)
            axes[row_index, col].set_axis_off()
            if row_index == 0:
                axes[row_index, col].set_title(title)
    fig.savefig(dest, dpi=140)
    plt.close(fig)


def _load_json(path: Path) -> dict | list | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def write_results_markdown(payload: dict) -> None:
    stats = _load_json(RESULTS / "dataset_stats.json") or {}
    hardware = _load_json(RESULTS / "hardware.json") or {}
    selection = payload.get("selection") or {}
    val_scores = selection.get("val_scores") or {}
    table = payload["fiwi"]
    best = payload["best_model"]
    lines = [
        "# Experimental results",
        "",
        f"Best multimodal checkpoint (selected on **UEyes validation CC**): `{best}`",
        "",
        "## Dataset sizes",
        "",
        "| Dataset | Role | Count |",
        "| --- | --- | --- |",
        f"| UEyes webpage total | Fine-tune source | {stats.get('ueyes_webpage_total', 495)} |",
        f"| UEyes webpage train | Fine-tune | {stats.get('ueyes_webpage_train', 346)} (70%) |",
        f"| UEyes webpage val | Model selection | {stats.get('ueyes_webpage_val', 74)} (15%) |",
        f"| UEyes webpage test | Internal holdout (not used for selection) | {stats.get('ueyes_webpage_test', 75)} (15%) |",
        f"| SALICON train / val | Visual pretrain | {stats.get('salicon_train', '—')} / {stats.get('salicon_val', '—')} |",
        f"| FiWi | Final held-out test | {payload.get('fiwi_images', 149)} |",
        "",
        "Split policy: UEyes webpage-only 70%/15%/15% with sklearn `train_test_split`, seed 42.",
        "",
        "## Training hardware",
        "",
        "| Item | Value |",
        "| --- | --- |",
        f"| OS | {hardware.get('os', '—')} |",
        f"| CPU | {hardware.get('cpu', '—')} |",
        f"| Logical processors | {hardware.get('cpu_logical_processors', '—')} |",
        f"| RAM | {hardware.get('ram_gb', '—')} GB |",
        f"| GPU | {hardware.get('gpu_name', '—')} |",
        f"| GPU memory | {hardware.get('gpu_memory_gb', '—')} GB |",
        f"| Peak allocated VRAM | {hardware.get('peak_allocated_gb', '—')} GB |",
        f"| PyTorch | {hardware.get('torch', '—')} |",
        f"| Device | {hardware.get('device', '—')} |",
        "",
        "Demo / Dokploy remains a CPU container (2 vCPU, 4–8 GB RAM).",
        "",
        "## UEyes validation selection",
        "",
        "| Model | Best val CC |",
        "| --- | --- |",
    ]
    for name, score in sorted(val_scores.items(), key=lambda item: float(item[1]), reverse=True):
        lines.append(f"| {name} | {float(score):.4f} |")
    lines.extend(
        [
            "",
            f"Winner: `{best}` on the primary seed-{selection.get('seed', 42)} UEyes validation CC. FiWi was not used for selection.",
            "Seeds 43 and 44 can pick a different fusion variant; the shipped checkpoint stays the primary seed-42 validation winner.",
            "",
            f"## Held-out FiWi test ({payload.get('fiwi_images', 149)} images)",
            "",
            "| Model | CC | NSS | AUC-Judd | SIM | KL-Divergence |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for model_name, scores in table.items():
        lines.append(
            "| {name} | {CC:.4f} | {NSS:.4f} | {AUC:.4f} | {SIM:.4f} | {KL:.4f} |".format(
                name=model_name,
                CC=scores["CC"],
                NSS=scores["NSS"],
                AUC=scores["AUC-Judd"],
                SIM=scores["SIM"],
                KL=scores["KL-Divergence"],
            )
        )

    no_pretrain = payload.get("no_pretrain_fiwi") or {}
    no_pretrain_sel = _load_json(RESULTS / "selection_no_pretrain.json") or {}
    no_pretrain_val = no_pretrain_sel.get("val_scores") or {}
    pretrained_val = selection.get("val_scores") or {}
    if no_pretrain:
        lines.extend(
            [
                "",
                "## RQ2 no-pretrain ablation (seed 42)",
                "",
                "| Model | Pretrain val CC | No-pretrain val CC | Pretrain FiWi CC | No-pretrain FiWi CC |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for name, scores in no_pretrain.items():
            p_val = pretrained_val.get(name)
            n_val = no_pretrain_val.get(name)
            pretrained = table.get(name, {}).get("CC")
            lines.append(
                "| {name} | {pv} | {nv} | {pf} | {nf:.4f} |".format(
                    name=name,
                    pv=f"{p_val:.4f}" if p_val is not None else "—",
                    nv=f"{n_val:.4f}" if n_val is not None else "—",
                    pf=f"{pretrained:.4f}" if pretrained is not None else "—",
                    nf=scores["CC"],
                )
            )
        lines.append("")
        lines.append(
            "SALICON pretraining is judged on UEyes validation. FiWi is reported only after that comparison."
        )

    seed_summary = payload.get("seed_summary_val_cc") or {}
    if seed_summary:
        lines.extend(
            [
                "",
                "## Repeated seeds (UEyes val CC, mean ± std)",
                "",
                "| Model | n | Mean val CC | Std |",
                "| --- | --- | --- | --- |",
            ]
        )
        for name, row in seed_summary.items():
            lines.append(
                f"| {name} | {row['n']} | {row['mean']:.4f} | {row['std']:.4f} |"
            )

    seed_fiwi_summary = payload.get("seed_summary_fiwi_cc") or {}
    if seed_fiwi_summary:
        lines.extend(
            [
                "",
                "## Repeated seeds (held-out FiWi CC, report only)",
                "",
                "| Model | n | Mean FiWi CC | Std |",
                "| --- | --- | --- | --- |",
            ]
        )
        for name, row in seed_fiwi_summary.items():
            lines.append(
                f"| {name} | {row['n']} | {row['mean']:.4f} | {row['std']:.4f} |"
            )

    runtime = _load_json(RESULTS / "runtime.json") or {}
    if runtime:
        best_size = next((row for row in runtime.get("models", []) if row.get("model") == "best_multimodal_model"), {})
        cuda = (runtime.get("inference") or {}).get("cuda") or {}
        cpu = (runtime.get("inference") or {}).get("cpu") or {}
        lines.extend(
            [
                "",
                "## Model size and inference time",
                "",
                f"Shipped `{best}` checkpoint: {int(best_size.get('parameters', 0)):,} parameters, {best_size.get('checkpoint_mb', '—')} MB.",
                "",
                "| Path | Device | Mean ms | Std ms | p95 ms |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for device_name, block in (("cuda", cuda), ("cpu", cpu)):
            for key, label in (("end_to_end_screenshot", "screenshot end-to-end"), ("forward_only", "forward only")):
                row = block.get(key) or {}
                if row:
                    lines.append(
                        f"| {label} | {device_name} | {row['mean_ms']:.2f} | {row['std_ms']:.2f} | {row['p95_ms']:.2f} |"
                    )
        lines.append("")
        lines.append("Timing uses 5 warmup runs and 30 repeats on one FiWi screenshot. See `results/runtime.json`.")

    url_eval = _load_json(RESULTS / "url_eval.json") or {}
    url_summary = url_eval.get("summary") or {}
    if url_summary:
        lines.extend(
            [
                "",
                "## Live-URL real DOM evaluation",
                "",
                f"Captured {url_summary.get('succeeded', 0)} / {url_summary.get('attempted', 0)} public pages with Playwright and real DOM boxes.",
                "",
                "| Measure | Value |",
                "| --- | --- |",
                f"| Mean capture time | {url_summary.get('mean_capture_ms', 0):.0f} ms |",
                f"| Mean real-DOM inference | {url_summary.get('mean_real_dom_infer_ms', 0):.1f} ms |",
                f"| Mean screenshot-estimated inference | {url_summary.get('mean_screenshot_infer_ms', 0):.1f} ms |",
                f"| Mean real-DOM regions | {url_summary.get('mean_real_dom_regions', 0):.1f} |",
                f"| Mean screenshot regions | {url_summary.get('mean_screenshot_regions', 0):.1f} |",
                f"| Heatmap CC, real DOM vs screenshot features | {url_summary.get('mean_heatmap_cc_dom_vs_screenshot', 0):.4f} |",
                f"| Heatmap SIM, real DOM vs screenshot features | {url_summary.get('mean_heatmap_sim_dom_vs_screenshot', 0):.4f} |",
                "",
                url_summary.get("note", ""),
                "",
                "See `results/url_eval.json`.",
            ]
        )

    lines.extend(
        [
            "",
            "Commands:",
            "",
            "```bash",
            "python -m src.train --seeds 42,43,44",
            "python -m src.train --no-pretrain --seeds 42,43,44 --models resnet_only,concat,attention",
            "python -m src.evaluate",
            "python -m src.runtime_eval",
            "```",
            "",
            "See `results/experiment_protocol.json`, `results/hparams_justification.md`, and `results/overfitting.json`.",
            "",
        ]
    )
    (RESULTS / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def select_from_validation(history_path: Path, selection_path: Path) -> tuple[str, dict]:
    """Pick the multimodal winner from UEyes validation CC, never from FiWi."""
    if selection_path.exists():
        payload = json.loads(selection_path.read_text(encoding="utf-8"))
        name = payload.get("selected_model")
        if name:
            return str(name), payload

    if not history_path.exists():
        raise RuntimeError(
            "Missing results/selection.json and results/history.json. "
            "Run training first so the winner can be chosen on UEyes validation."
        )
    history = json.loads(history_path.read_text(encoding="utf-8"))
    best_by_model: dict[str, float] = {}
    for row in history:
        name = row.get("model")
        if name not in {"concat", "attention", "resnet_only", "mlp_only", "transformer_only", "vit_only"}:
            continue
        cc = float(row.get("CC", -1e9))
        best_by_model[name] = max(cc, best_by_model.get(name, -1e9))
    fusion = {name: best_by_model[name] for name in ("concat", "attention") if name in best_by_model}
    if not fusion:
        raise RuntimeError("No fusion validation scores found in history.json")
    selected = max(fusion, key=fusion.get)
    payload = {
        "selected_model": selected,
        "selection_metric": "ueyes_val_cc",
        "val_scores": best_by_model,
        "note": "Winner chosen on UEyes validation only; FiWi is reserved for final testing.",
    }
    selection_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return selected, payload


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    frame = load_manifest()
    fiwi = frame[frame.dataset == "fiwi"]
    if fiwi.empty:
        raise RuntimeError("FiWi is missing from the manifest. It must stay held out for testing.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    best_name, selection = select_from_validation(RESULTS / "history.json", RESULTS / "selection.json")
    print(
        "selected on UEyes validation:",
        best_name,
        "val scores",
        selection.get("val_scores"),
    )

    names = ["center_bias", "resnet_only", "mlp_only", "transformer_only", "vit_only", "concat", "attention"]
    table = {}
    for name in names:
        print("evaluating FiWi", name)
        table[name] = score_model(name, fiwi, device)
        print(name, {key: round(value, 4) for key, value in table[name].items()})

    source = MODELS_DIR / f"{best_name}.pth"
    if not source.exists():
        raise RuntimeError(f"Missing checkpoint for selected model: {source}")
    payload = torch.load(source, map_location="cpu", weights_only=False)
    torch.save(payload, MODELS_DIR / "best_multimodal_model.pth")

    no_pretrain = {}
    ablation_dir = MODELS_DIR / "no_pretrain"
    if ablation_dir.exists():
        for name in ("resnet_only", "concat", "attention"):
            path = ablation_dir / f"{name}.pth"
            if path.exists():
                print("evaluating FiWi no-pretrain", name)
                no_pretrain[name] = score_checkpoint(path, fiwi, device)
                print(name, {key: round(value, 4) for key, value in no_pretrain[name].items()})

    seed_fiwi: dict[str, dict] = {}
    nopretrain_seed_fiwi: dict[str, dict] = {}
    runs_dir = RESULTS / "runs"
    if runs_dir.exists():
        for run_dir in sorted(runs_dir.glob("pretrain_seed*")):
            seed = run_dir.name.replace("pretrain_seed", "")
            seed_fiwi.setdefault(seed, {})
            for name in ("concat", "attention"):
                path = run_dir / "models" / f"{name}.pth"
                if path.exists():
                    print("evaluating FiWi", run_dir.name, name)
                    seed_fiwi[seed][name] = score_checkpoint(path, fiwi, device)
        for run_dir in sorted(runs_dir.glob("nopretrain_seed*")):
            seed = run_dir.name.replace("nopretrain_seed", "")
            nopretrain_seed_fiwi.setdefault(seed, {})
            for name in ("resnet_only", "concat", "attention"):
                path = run_dir / "models" / f"{name}.pth"
                if path.exists():
                    print("evaluating FiWi", run_dir.name, name)
                    nopretrain_seed_fiwi[seed][name] = score_checkpoint(path, fiwi, device)

    def _mean_std(values: list[float]) -> dict[str, float]:
        array = np.array(values, dtype=np.float64)
        return {
            "mean": float(array.mean()),
            "std": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
            "n": int(len(array)),
        }

    seed_summary = {}
    for name in ("concat", "attention"):
        scores = [seed_fiwi[seed][name]["CC"] for seed in seed_fiwi if name in seed_fiwi[seed]]
        if scores:
            seed_summary[name] = _mean_std(scores)

    seed_summary_val = {}
    pretrain_summary = _load_json(RESULTS / "seed_summary_pretrain.json") or {}
    for name, row in (pretrain_summary.get("aggregate_val_cc") or {}).items():
        seed_summary_val[name] = {
            "n": row["n"],
            "mean": row["mean_val_cc"],
            "std": row["std_val_cc"],
        }

    metrics_payload = {
        "fiwi": table,
        "best_model": best_name,
        "selection_metric": "ueyes_val_cc",
        "selection": selection,
        "fiwi_images": int(len(fiwi)),
        "no_pretrain_fiwi": no_pretrain,
        "seed_fiwi": seed_fiwi,
        "nopretrain_seed_fiwi": nopretrain_seed_fiwi,
        "seed_summary_fiwi_cc": seed_summary,
        "seed_summary_val_cc": seed_summary_val,
        "note": "best_model was selected on UEyes validation; FiWi scores are held-out test results only.",
    }
    (RESULTS / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    write_results_markdown(metrics_payload)
    plot_metrics(table, FIGURES / "fiwi_metrics.png")
    plot_history(FIGURES / "training_curves.png")
    model, device, *_ = load_checkpoint(MODELS_DIR / "best_multimodal_model.pth", device)
    plot_qualitative(model, device, fiwi, FIGURES / "fiwi_qualitative.png")
    example_dir = ROOT / "app" / "static" / "examples"
    example_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(fiwi.iloc[0]["image"], example_dir / "sample.jpg")
    print("best model (val-selected)", best_name, "FiWi CC", round(table[best_name]["CC"], 4))


if __name__ == "__main__":
    main()
