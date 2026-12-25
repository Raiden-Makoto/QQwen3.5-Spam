"""Evaluate a trained Qwen3.5 + CUA checkpoint across realistic noisy Aer QPU regimes."""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # type: ignore
import psutil  # type: ignore
from sklearn.metrics import (  # type: ignore
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split  # type: ignore
import torch  # type: ignore
import torch.nn.functional as F  # type: ignore
from torch.utils.data import DataLoader, Subset  # type: ignore

from data import (
    ManifestDataset,
    MultiClassTextDataset,
    build_dataloaders_from_dir,
)
from layers.misc import (
    HARDWARE_PRESETS,
    CayleyUnitaryAdapter,
    make_noisy_sampler,
    make_torch_noisy_sampler,
)
from model import QQwen3_5


REGIME_DISPLAY: dict[str, str] = {
    "classical": "Classical\n(Exact)",
    "ideal": "Ideal\nSamplerV2",
    "heron": "Heron r2\n(Raw)",
    "heron_mitigated": "Heron r2\n(+RO Mitig.)",
    "eagle": "Eagle r3\n(ECR Raw)",
    "eagle_mitigated": "Eagle r3\n(+RO Mitig.)",
    "nisq_heavy": "NISQ Heavy\n(Raw)",
    "nisq_heavy_mitigated": "NISQ Heavy\n(+RO Mitig.)",
}


def _display_name(regime: str) -> str:
    if regime in REGIME_DISPLAY:
        return REGIME_DISPLAY[regime]
    if regime.endswith("_mitigated"):
        base = regime[: -len("_mitigated")]
        return f"{base}\n(+RO Mitig.)"
    return regime


def _sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _empty_device_cache(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def _get_memory_gb(device: torch.device) -> tuple[float, float]:
    rss_gb = psutil.Process().memory_info().rss / (1024**3)
    mps_gb = (
        torch.mps.driver_allocated_memory() / (1024**3)
        if device.type == "mps" and torch.backends.mps.is_available()
        else 0.0
    )
    return rss_gb, mps_gb


def _configure_mps_memory_limit(max_ram_gb: float) -> None:
    if not torch.backends.mps.is_available() or max_ram_gb <= 0:
        return
    rec_gb = torch.mps.recommended_max_memory() / (1024**3)
    if rec_gb > 0 and max_ram_gb < rec_gb:
        frac = min(0.95, max_ram_gb / rec_gb)
        torch.mps.set_per_process_memory_fraction(frac)
        print(
            f"MPS memory cap: {max_ram_gb:.2f} GB "
            f"(fraction={frac:.3f} of {rec_gb:.2f} GB recommended)",
            flush=True,
        )


def select_eval_subset(
    dataset: MultiClassTextDataset | ManifestDataset,
    n_samples: int,
    num_classes: int,
    sampling: str,
    seed: int,
) -> Subset:
    """Select a reproducible balanced (equal per class) or stratified subset from dataset."""
    total = len(dataset)
    if n_samples <= 0 or n_samples >= total:
        return Subset(dataset, list(range(total)))

    if sampling == "balanced":
        rng = random.Random(seed)
        by_class: list[list[int]] = [[] for _ in range(num_classes)]
        for i, y in enumerate(dataset.labels):
            by_class[y].append(i)

        quotas = [n_samples // num_classes] * num_classes
        rem = n_samples - sum(quotas)
        for c in range(rem):
            quotas[c] += 1

        chosen: list[int] = []
        leftovers: list[int] = []
        for c in range(num_classes):
            pool = list(by_class[c])
            rng.shuffle(pool)
            take = min(quotas[c], len(pool))
            chosen.extend(pool[:take])
            leftovers.extend(pool[take:])

        if len(chosen) < n_samples and leftovers:
            rng.shuffle(leftovers)
            chosen.extend(leftovers[: n_samples - len(chosen)])

        rng.shuffle(chosen)
        return Subset(dataset, chosen)

    if sampling == "stratified":
        chosen, _ = train_test_split(
            list(range(total)),
            train_size=n_samples,
            stratify=dataset.labels,
            random_state=seed,
        )
        return Subset(dataset, chosen)

    raise ValueError(f"Unsupported sampling mode {sampling!r}. Use 'balanced' or 'stratified'.")


def parse_regime(regime: str) -> tuple[str, bool]:
    """Parse regime string like 'heron' or 'heron_mitigated' into (preset, mitigated)."""
    if regime == "classical":
        return "classical", False
    mitigated = False
    base = regime
    if regime.endswith("_mitigated"):
        mitigated = True
        base = regime[: -len("_mitigated")]
    if base not in HARDWARE_PRESETS:
        raise ValueError(
            f"Unknown regime {regime!r}. Expected 'classical', one of "
            f"{sorted(HARDWARE_PRESETS)}, or '<preset>_mitigated'."
        )
    return base, mitigated


@torch.no_grad()
def run_eval_pass(
    model: QQwen3_5,
    loader: DataLoader,
    label_token_ids: list[int],
    class_names: list[str],
    class_weights: torch.Tensor,
    max_ram_gb: float,
) -> dict[str, Any]:
    model.eval()
    device = model.device
    num_classes = len(label_token_ids)
    all_labels: list[int] = []
    pred_chunks: list[torch.Tensor] = []
    prob_chunks: list[torch.Tensor] = []
    logit_chunks: list[torch.Tensor] = []
    total_loss_t = torch.zeros((), device=device, dtype=torch.float32)
    total_seen = 0

    t0 = time.perf_counter()
    for batch in loader:
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        labels = batch["labels"]
        labels_dev = labels.to(device)

        logits = model(
            input_ids,
            attention_mask=attention_mask,
            pixel_values=batch.get("pixel_values"),
            image_grid_thw=batch.get("image_grid_thw"),
        )
        class_logits = logits[:, label_token_ids].float()
        loss = F.cross_entropy(class_logits, labels_dev, weight=class_weights, reduction="sum")
        probs = F.softmax(class_logits, dim=-1)
        preds = class_logits.argmax(dim=-1)

        total_loss_t.add_(loss.detach())
        total_seen += labels.shape[0]
        all_labels.extend(labels.tolist())
        pred_chunks.append(preds.detach())
        prob_chunks.append(probs.detach())
        logit_chunks.append(class_logits.detach())

        rss_gb, mps_gb = _get_memory_gb(device)
        if max(rss_gb, mps_gb) > max_ram_gb:
            raise MemoryError(
                f"Memory cap exceeded: rss={rss_gb:.2f}GB mps={mps_gb:.2f}GB > {max_ram_gb:.2f}GB"
            )

    _sync_device(device)
    total_loss = float(total_loss_t.item())
    all_preds = torch.cat(pred_chunks, dim=0).cpu().tolist() if pred_chunks else []
    all_probs = torch.cat(prob_chunks, dim=0).cpu().tolist() if prob_chunks else []
    all_class_logits = torch.cat(logit_chunks, dim=0).cpu().tolist() if logit_chunks else []
    seconds = time.perf_counter() - t0
    rss_gb, mps_gb = _get_memory_gb(device)

    y_true = np.asarray(all_labels, dtype=np.int64)
    y_pred = np.asarray(all_preds, dtype=np.int64)
    y_prob = np.asarray(all_probs, dtype=np.float64)
    present_classes = set(all_labels)

    acc = float(accuracy_score(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))

    if num_classes == 2:
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="binary", pos_label=1, zero_division=0
        )
        if len(present_classes) == 2:
            roc_auc = float(roc_auc_score(y_true, y_prob[:, 1]))
            pr_auc = float(average_precision_score(y_true, y_prob[:, 1]))
        else:
            roc_auc = float("nan")
            pr_auc = float("nan")
        tn, fp, fn, tp = (int(v) for v in cm.ravel())
        extra_binary: dict[str, int] = {"tn": tn, "fp": fp, "fn": fn, "tp": tp}
    else:
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="macro", zero_division=0
        )
        if len(present_classes) == num_classes:
            y_onehot = np.eye(num_classes, dtype=np.int64)[y_true]
            roc_auc = float(roc_auc_score(y_onehot, y_prob, average="macro", multi_class="ovr"))
            pr_auc = float(average_precision_score(y_onehot, y_prob, average="macro"))
        else:
            roc_auc = float("nan")
            pr_auc = float("nan")
        extra_binary = {}

    return {
        "metrics": {
            "samples": total_seen,
            "loss": total_loss / max(total_seen, 1),
            "accuracy": acc,
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "confusion_matrix": cm.tolist(),
            **extra_binary,
        },
        "labels": all_labels,
        "preds": all_preds,
        "probs": all_probs,
        "class_logits": all_class_logits,
        "seconds": seconds,
        "rss_gb": rss_gb,
        "mps_gb": mps_gb,
    }


def _compute_fidelity(
    ref: dict[str, Any],
    cur: dict[str, Any],
) -> dict[str, float]:
    ref_preds = ref["preds"]
    cur_preds = cur["preds"]
    agreement = (
        sum(a == b for a, b in zip(ref_preds, cur_preds)) / len(ref_preds)
        if ref_preds
        else float("nan")
    )

    ref_logits = np.asarray(ref["class_logits"], dtype=np.float64)
    cur_logits = np.asarray(cur["class_logits"], dtype=np.float64)
    ref_norms = np.linalg.norm(ref_logits, axis=-1)
    cur_norms = np.linalg.norm(cur_logits, axis=-1)
    denom = ref_norms * cur_norms
    valid = denom > 1e-12
    if np.any(valid):
        cos = float(
            np.mean(np.sum(ref_logits[valid] * cur_logits[valid], axis=-1) / denom[valid])
        )
    else:
        cos = float("nan")

    ref_probs = np.asarray(ref["probs"], dtype=np.float64)
    cur_probs = np.asarray(cur["probs"], dtype=np.float64)
    abs_err = np.abs(cur_probs - ref_probs)
    prob_mae = float(np.mean(abs_err))
    prob_max_err = float(np.max(abs_err))

    return {
        "pred_agreement": float(agreement),
        "logit_cosine_sim": cos,
        "prob_mae": prob_mae,
        "prob_max_err": prob_max_err,
        # Backwards-compatible aliases
        "spam_prob_mae": prob_mae,
        "spam_prob_max_err": prob_max_err,
    }


def _fmt(val: float) -> str:
    if val != val:
        return "   n/a"
    return f"{val:.4f}"


def print_summary_table(payload: dict[str, Any]) -> None:
    print(flush=True)
    print("=" * 116, flush=True)
    print(
        f"{'Regime':<22} {'Acc':>6} {'Prec':>6} {'Rec':>6} {'F1':>6} {'PR-AUC':>7} "
        f"{'Agree':>7} {'CosSim':>7} {'ProbMAE':>8} {'2Q/Dep':>8} {'Time':>7}",
        flush=True,
    )
    print("-" * 116, flush=True)
    for name, entry in payload["regimes"].items():
        m = entry["metrics"]
        fid = entry["fidelity"]
        cs = entry.get("circuit_stats")
        if cs:
            gate_str = f"{cs['sample_2q_gates']}/{cs['sample_depth']}"
        else:
            gate_str = "-"
        mae_val = fid.get("prob_mae", fid.get("spam_prob_mae", float("nan")))
        print(
            f"{name:<22} "
            f"{_fmt(m['accuracy']):>6} "
            f"{_fmt(m['precision']):>6} "
            f"{_fmt(m['recall']):>6} "
            f"{_fmt(m['f1']):>6} "
            f"{_fmt(m['pr_auc']):>7} "
            f"{fid['pred_agreement']:>6.1%} "
            f"{_fmt(fid['logit_cosine_sim']):>7} "
            f"{_fmt(mae_val):>8} "
            f"{gate_str:>8} "
            f"{entry['seconds']:>6.1f}s",
            flush=True,
        )
    print("=" * 116, flush=True)


def generate_robustness_plot(payload: dict[str, Any], output_plot: Path) -> None:
    import matplotlib  # type: ignore

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore
    import seaborn as sns  # type: ignore

    sns.set_theme(style="whitegrid", context="notebook")

    regimes = list(payload["regimes"].keys())
    labels = [_display_name(r) for r in regimes]
    x = np.arange(len(regimes))

    acc = [payload["regimes"][r]["metrics"]["accuracy"] for r in regimes]
    f1 = [payload["regimes"][r]["metrics"]["f1"] for r in regimes]
    pr_auc = [payload["regimes"][r]["metrics"]["pr_auc"] for r in regimes]
    agree = [payload["regimes"][r]["fidelity"]["pred_agreement"] for r in regimes]
    prob_mae = [
        payload["regimes"][r]["fidelity"].get(
            "prob_mae", payload["regimes"][r]["fidelity"].get("spam_prob_mae", 0.0)
        )
        for r in regimes
    ]
    cos_sim = [payload["regimes"][r]["fidelity"]["logit_cosine_sim"] for r in regimes]
    meta = payload["meta"]
    num_classes = int(meta.get("num_classes", 2))
    pos_class_name = (
        str(meta["class_names"][1]).replace("_", " ").title()
        if (num_classes == 2 and meta.get("class_names") and len(meta["class_names"]) > 1)
        else "Spam"
    )
    modality_val = str(meta.get("modality", "text"))
    modality_tag = f" [{modality_val}]" if modality_val != "text" else ""
    ds_name = (
        "Phishing Email & URL (4-Class)"
        if meta.get("dataset") == "phishing_v2"
        else str(meta.get("dataset", "phishing_v2")).replace("_", " ").title()
    )

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(14.5, 5.6),
        gridspec_kw={"width_ratios": [1.35, 1.0]},
    )

    # Panel A: Classification & Classical Agreement
    width = 0.20
    bars_cfg = [
        ("Accuracy", acc, "#2563EB", -1.5 * width),
        ("F1 Score", f1, "#7C3AED", -0.5 * width),
        ("PR-AUC", pr_auc, "#059669", 0.5 * width),
        ("Classical Agree.", agree, "#D97706", 1.5 * width),
    ]
    for title, vals, color, offset in bars_cfg:
        bars = ax1.bar(x + offset, vals, width, label=title, color=color, alpha=0.92, edgecolor="white", linewidth=0.6)
        for bar, val in zip(bars, vals):
            if np.isfinite(val):
                ax1.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    min(val + 0.012, 1.035),
                    f"{val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.6,
                    rotation=90,
                    color="#1F2937",
                )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(0.0, 1.15)
    ax1.set_ylabel("Score")
    ax1.set_title("A. Classification Performance & Agreement", fontweight="bold", pad=10)
    ax1.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=8.2)
    ax1.grid(axis="x", visible=False)

    # Panel B: Output Fidelity Drift (Spam Prob MAE + Logit Cosine Similarity)
    bar_colors = []
    for r in regimes:
        if r == "classical":
            bar_colors.append("#64748B")
        elif r == "ideal":
            bar_colors.append("#059669")
        elif r.endswith("_mitigated"):
            bar_colors.append("#0EA5E9")
        elif "nisq" in r:
            bar_colors.append("#DC2626")
        else:
            bar_colors.append("#7C3AED")

    mae_label = (
        "Class Prob MAE (lower = closer)"
        if num_classes > 2
        else f"{pos_class_name} Prob MAE (lower = closer)"
    )
    mae_bars = ax2.bar(x, prob_mae, width=0.58, color=bar_colors, alpha=0.88, edgecolor="white", linewidth=0.8, label=mae_label)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel(
        "Class Probability MAE vs. Classical" if num_classes > 2 else f"{pos_class_name} Probability MAE vs. Classical",
        color="#1F2937",
    )
    mae_top = max(max(prob_mae) * 1.38, 0.05)
    ax2.set_ylim(0.0, mae_top)
    ax2.grid(axis="x", visible=False)

    for i, (bar, mae_v, r) in enumerate(zip(mae_bars, prob_mae, regimes)):
        cs = payload["regimes"][r].get("circuit_stats")
        gate_note = f"\n({cs['sample_2q_gates']}×2Q, d={cs['sample_depth']})" if cs else ""
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            mae_v + mae_top * 0.02,
            f"{mae_v:.4f}{gate_note}",
            ha="center",
            va="bottom",
            fontsize=6.8,
            color="#1F2937",
        )

    ax2_r = ax2.twinx()
    ax2_r.plot(x, cos_sim, color="#0F172A", marker="o", linewidth=1.8, markersize=5.5, label="Logit Cos Sim (higher = closer)")
    cos_min = min(cos_sim)
    ax2_r.set_ylim(max(-1.0, min(0.90, cos_min - 0.04)), 1.008)
    ax2_r.set_ylabel("Pair-Logit Cosine Similarity", color="#0F172A")
    ax2_r.grid(False)

    # Combine legends on Panel B (place in open space below cos-sim line, above low bars)
    handles1, labels1 = ax2.get_legend_handles_labels()
    handles2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(
        handles1 + handles2,
        labels1 + labels2,
        loc="upper left",
        bbox_to_anchor=(0.01, 0.80),
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        fontsize=7.8,
    )
    ax2.set_title("B. Quantum Noise Drift vs. Exact Classical", fontweight="bold", pad=10)

    backend_label = (
        "PyTorch DM"
        if meta.get("quantum_backend", "aer") == "torch"
        else "Aer SamplerV2"
    )
    fig.suptitle(
        f"Qwen3.5-2B + In-Block CUA {meta['cua_layers']} — {ds_name}{modality_tag} Noisy {backend_label} "
        f"(n={meta['samples']} {meta['sampling']}, {meta['shots']} shots, scale={meta['noise_scale']}×)",
        fontsize=11.8,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    output_plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_plot, dpi=200)
    plt.close(fig)
    print(f"Saved plot       -> {output_plot}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark trained Qwen3.5 + CUA across realistic noisy Aer QPU presets."
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("runs/phishing_v2/cua/best_trainable.pt")
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Path to dataset directory (auto-resolved from checkpoint when omitted).",
    )
    parser.add_argument(
        "--modality",
        choices=["auto", "text", "vision", "multimodal"],
        default=None,
        help="Input modality (auto-resolved from checkpoint when omitted).",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        nargs=2,
        default=None,
        metavar=("H", "W"),
        help="Fixed resize (H, W) for vision/multimodal inputs (auto-resolved from checkpoint when omitted).",
    )
    parser.add_argument(
        "--presets",
        nargs="+",
        default=["classical", "ideal", "heron", "heron_mitigated", "eagle", "nisq_heavy"],
    )
    parser.add_argument(
        "--quantum-backend",
        choices=["torch", "aer"],
        default="torch",
        help="Noisy quantum backend: vectorized PyTorch density-matrix ('torch') or live Qiskit Aer ('aer').",
    )
    parser.add_argument(
        "--quantum-last-token-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply noisy quantum sampling only to the last token (default: True).",
    )
    parser.add_argument("--noise-scale", type=float, default=1.0)
    parser.add_argument("--shots", type=int, default=2048)
    parser.add_argument("--calib-shots", type=int, default=8192)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--sampling", choices=["balanced", "stratified"], default="balanced")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--max-ram-gb", type=float, default=12.0)
    parser.add_argument("--optimization-level", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-plot", type=Path, default=None)
    parser.add_argument("--plot-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_json = (
        args.output_json
        if args.output_json is not None
        else args.checkpoint.parent / "quantum_noise_eval.json"
    )
    output_plot = (
        args.output_plot
        if args.output_plot is not None
        else args.checkpoint.parent.parent / "plots" / "quantum_noise_robustness.png"
    )

    if args.plot_only:
        payload = json.loads(output_json.read_text(encoding="utf-8"))
        print_summary_table(payload)
        generate_robustness_plot(payload, output_plot)
        return

    # Validate presets upfront before loading the model
    parsed_regimes = [(r, *parse_regime(r)) for r in args.presets]

    # Always run classical first so fidelity metrics have a reference baseline
    ordered_regimes = sorted(parsed_regimes, key=lambda item: (0 if item[0] == "classical" else 1))
    if ordered_regimes[0][0] != "classical":
        ordered_regimes.insert(0, ("classical", "classical", False))

    want_mps = (args.device == "mps") or (args.device is None and torch.backends.mps.is_available())
    if want_mps:
        _configure_mps_memory_limit(args.max_ram_gb)

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cua_layers = tuple(ckpt["cua_layers"])
    head_cua = bool(ckpt.get("head_cua", False))
    cua_block_size = int(ckpt.get("cua_block_size", 4))
    if args.data_dir is not None:
        data_dir = args.data_dir
    elif ckpt.get("data_dir"):
        data_dir = Path(ckpt["data_dir"])
    else:
        data_dir = Path("data/raw") / ckpt.get("dataset", "phishing_v2")
    dataset_name = data_dir.resolve().name
    max_length = (
        args.max_length
        if args.max_length is not None
        else int(ckpt.get("max_length", 256))
    )
    resolved_modality = (
        args.modality
        if args.modality is not None
        else str(ckpt.get("modality", "text"))
    )
    resolved_image_size = (
        tuple(args.image_size)
        if args.image_size is not None
        else (
            tuple(ckpt["image_size"])
            if ckpt.get("image_size") is not None
            else (288, 512)
        )
    )
    use_vision = resolved_modality in ("vision", "multimodal")
    print(
        f"Loading checkpoint {args.checkpoint} (data_dir={data_dir}, modality={resolved_modality}, "
        f"image_size={list(resolved_image_size) if use_vision else None}, "
        f"cua_layers={list(cua_layers)}, head_cua={head_cua}, block_size={cua_block_size}, "
        f"best_epoch={ckpt.get('best_epoch')}, max_length={max_length})",
        flush=True,
    )

    t_load = time.perf_counter()
    model = QQwen3_5.from_pretrained(
        "Qwen/Qwen3.5-2B-Base",
        cua_layers=cua_layers,
        cua_kwargs={"block_size": cua_block_size},
        quantum_cua=(CayleyUnitaryAdapter(block_size=cua_block_size) if head_cua else None),
        with_vision=use_vision,
        local_files_only=True,
        device=args.device,
    )
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected checkpoint keys: {unexpected}")
    # Only verify that every CUA theta was loaded (missing backbone keys are expected)
    loaded_keys = set(ckpt["state_dict"].keys())
    cua_missing = [
        k for k in missing
        if (".mlp_cua." in k or k.startswith("quantum_cua.")) and k not in loaded_keys
    ]
    if cua_missing:
        raise RuntimeError(f"Missing CUA parameters in checkpoint: {cua_missing}")
    model.eval()
    _sync_device(model.device)
    rss0, mps0 = _get_memory_gb(model.device)
    print(
        f"Loaded model on {model.device} in {time.perf_counter() - t_load:.2f}s "
        f"(rss={rss0:.2f}GB mps={mps0:.2f}GB)",
        flush=True,
    )

    bundle = build_dataloaders_from_dir(
        data_dir,
        model.tokenizer,
        batch_size=args.batch_size,
        eval_batch_size=args.batch_size,
        max_length=max_length,
        seed=args.seed,
        pad_to_power_of_two=True,
        modality=resolved_modality,
        image_size=resolved_image_size,
    )
    label_token_ids: list[int] = list(bundle["label_token_ids"])
    class_names: list[str] = list(bundle["class_names"])
    num_classes = int(bundle["num_classes"])
    class_weights = bundle["class_weights"].to(model.device)

    test_ds = bundle["test"].dataset
    subset = select_eval_subset(test_ds, args.samples, num_classes, args.sampling, args.seed)
    sub_labels = [test_ds.labels[i] for i in subset.indices]
    class_counts = {
        class_names[c]: sum(1 for y in sub_labels if y == c) for c in range(num_classes)
    }
    print(
        f"Eval subset [{dataset_name}]: n={len(subset)} ({args.sampling}, counts={class_counts}, "
        f"seed={args.seed}, batch_size={args.batch_size})",
        flush=True,
    )

    eval_loader = DataLoader(
        subset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=bundle["test"].collate_fn,
        num_workers=0,
    )

    results_map: dict[str, Any] = {}
    classical_ref: dict[str, Any] | None = None

    for regime_name, preset_name, mitigated in ordered_regimes:
        print(f"\n--- Evaluating regime: {regime_name} ---", flush=True)
        if regime_name == "classical":
            model.set_quantum_mode(False)
            raw = run_eval_pass(
                model, eval_loader, label_token_ids, class_names, class_weights, args.max_ram_gb
            )
            classical_ref = raw
            fidelity = _compute_fidelity(classical_ref, raw)
            circuit_stats = None
            noise_spec = None
        else:
            if args.quantum_backend == "torch":
                q_cfg = make_torch_noisy_sampler(
                    preset=preset_name,
                    shots=args.shots,
                    seed=args.seed,
                    noise_scale=args.noise_scale,
                    n_qubits=2,
                    readout_mitigation=mitigated,
                    calib_shots=args.calib_shots,
                )
            else:
                q_cfg = make_noisy_sampler(
                    preset=preset_name,
                    shots=args.shots,
                    seed=args.seed,
                    noise_scale=args.noise_scale,
                    n_qubits=2,
                    optimization_level=args.optimization_level,
                    readout_mitigation=mitigated,
                    calib_shots=args.calib_shots,
                )
            model.set_quantum_mode(
                True,
                quantum_last_token_only=args.quantum_last_token_only,
                **q_cfg["cua_kwargs"],
            )
            raw = run_eval_pass(
                model, eval_loader, label_token_ids, class_names, class_weights, args.max_ram_gb
            )
            assert classical_ref is not None
            fidelity = _compute_fidelity(classical_ref, raw)
            cua_mods = model.decoder.cua_modules()
            circuit_stats = cua_mods[-1][1].last_quantum_stats if cua_mods else None
            noise_spec = q_cfg["spec"].to_dict()

        entry: dict[str, Any] = {
            "preset": preset_name,
            "readout_mitigated": mitigated,
            "metrics": raw["metrics"],
            "fidelity": fidelity,
            "circuit_stats": circuit_stats,
            "noise_spec": noise_spec,
            "seconds": raw["seconds"],
            "rss_gb": raw["rss_gb"],
            "mps_gb": raw["mps_gb"],
        }
        results_map[regime_name] = entry
        m = raw["metrics"]
        print(
            f"[{regime_name}] acc={m['accuracy']:.4f} f1={m['f1']:.4f} pr_auc={_fmt(m['pr_auc'])} | "
            f"agree={fidelity['pred_agreement']:.2%} cos={fidelity['logit_cosine_sim']:.5f} "
            f"prob_mae={fidelity['prob_mae']:.4f} | {raw['seconds']:.1f}s "
            f"(rss={raw['rss_gb']:.2f}GB mps={raw['mps_gb']:.2f}GB)",
            flush=True,
        )
        if circuit_stats:
            print(
                f"  ops={circuit_stats['sample_ops']} depth={circuit_stats['sample_depth']} "
                f"2q={circuit_stats['sample_2q_gates']} mitigated={circuit_stats['readout_mitigated']}",
                flush=True,
            )

    payload: dict[str, Any] = {
        "meta": {
            "checkpoint": str(args.checkpoint),
            "dataset": dataset_name,
            "data_dir": str(data_dir),
            "modality": str(bundle.get("modality", resolved_modality)),
            "image_size": bundle.get("image_size"),
            "num_classes": num_classes,
            "class_names": class_names,
            "class_counts": class_counts,
            "cua_layers": list(cua_layers),
            "best_epoch": ckpt.get("best_epoch"),
            "samples": len(subset),
            "sampling": args.sampling,
            "shots": args.shots,
            "calib_shots": args.calib_shots,
            "quantum_backend": args.quantum_backend,
            "quantum_last_token_only": bool(args.quantum_last_token_only),
            "noise_scale": args.noise_scale,
            "optimization_level": args.optimization_level,
            "seed": args.seed,
            "max_length": max_length,
        },
        "regimes": results_map,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved JSON       -> {output_json}", flush=True)
    print_summary_table(payload)
    generate_robustness_plot(payload, output_plot)

    device = model.device
    del model
    gc.collect()
    _empty_device_cache(device)


if __name__ == "__main__":
    main()
