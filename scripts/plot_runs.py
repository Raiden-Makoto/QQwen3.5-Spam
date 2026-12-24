import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib # type: ignore
matplotlib.use("Agg")
import matplotlib.pyplot as plt # type: ignore
import numpy as np # type: ignore
import seaborn as sns # type: ignore

sns.set_theme(style="whitegrid", context="notebook")

MODE_DISPLAY = {
    "regular": "Regular Qwen",
    "cua": "Qwen + CUA",
    "cua_heron": "Qwen + CUA (Heron NAT)",
    "cua_tuned": "Qwen + CUA (Tuned)",
}
MODE_COLORS = {
    "regular": "#2563EB",   # blue
    "cua": "#7C3AED",       # violet
    "cua_heron": "#059669", # emerald
    "cua_tuned": "#D97706", # amber
}
QUANTUM_COLOR = "#059669"  # emerald
ZEROSHOT_COLOR = "#94A3B8" # slate


def _mode_label(mode: str, trainable_params: int | None = None) -> str:
    base = MODE_DISPLAY.get(mode, mode.upper())
    if trainable_params is None:
        return base
    return f"{base} ({trainable_params:,} params)"


def _mode_color(mode: str, fallback_idx: int) -> str:
    if mode in MODE_COLORS:
        return MODE_COLORS[mode]
    palette = sns.color_palette("deep", 8).as_hex()
    return palette[fallback_idx % len(palette)]


def load_runs(runs_dir: Path, modes: list[str] | None = None) -> dict[str, dict[str, Any]]:
    if not runs_dir.exists():
        raise FileNotFoundError(f"Runs directory not found: {runs_dir}")

    discovered: dict[str, dict[str, Any]] = {}
    for metrics_file in sorted(runs_dir.glob("*/metrics.json")):
        mode = metrics_file.parent.name
        if modes is not None and mode not in modes:
            continue
        discovered[mode] = json.loads(metrics_file.read_text(encoding="utf-8"))

    if not discovered:
        raise FileNotFoundError(f"No metrics.json files found under {runs_dir}")

    # Canonical ordering: regular, cua, cua_heron, cua_tuned, then alphabetical extras
    order = ["regular", "cua", "cua_heron", "cua_tuned"]
    ordered_keys = [k for k in order if k in discovered] + sorted(
        k for k in discovered if k not in order
    )
    return {k: discovered[k] for k in ordered_keys}


def _annotate_points(
    ax: plt.Axes,
    xs: list[int],
    ys: list[float],
    color: str,
    dy: float = 0.0,
    va: str = "bottom",
) -> None:
    for x, y in zip(xs, ys):
        if y != y:  # NaN
            continue
        ax.annotate(
            f"{y:.3f}",
            (x, y),
            textcoords="offset points",
            xytext=(0, dy),
            ha="center",
            va=va,
            fontsize=8,
            color=color,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82),
        )


def plot_training_curves(runs: dict[str, dict[str, Any]], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.8), dpi=200)
    ax_loss, ax_f1, ax_auc, ax_acc = axes.ravel()

    first_data = next(iter(runs.values()))
    dataset = first_data.get("dataset", "sms_spam")
    num_classes = int(first_data.get("num_classes", 2))
    ds_title = (
        "Phishing Email & URL Detection (4-Class)"
        if dataset == "phishing_v2"
        else "UCI SMS Spam"
    )

    max_epoch = 1
    all_acc_vals: list[float] = []
    for i, (mode, data) in enumerate(runs.items()):
        color = _mode_color(mode, i)
        label = _mode_label(mode, data.get("trainable_params"))
        zs = data["zero_shot_val"]
        hist = data["history"]
        best_ep = data.get("best_epoch", 0)

        epochs = [0] + [int(h["epoch"]) for h in hist]
        max_epoch = max(max_epoch, max(epochs))

        val_loss = [zs["loss"]] + [h["val"]["loss"] for h in hist]
        train_epochs = [int(h["epoch"]) for h in hist]
        train_loss = [h["train_loss"] for h in hist]

        val_f1 = [zs["f1"]] + [h["val"]["f1"] for h in hist]
        val_pr = [zs["pr_auc"]] + [h["val"]["pr_auc"] for h in hist]
        val_roc = [zs["roc_auc"]] + [h["val"]["roc_auc"] for h in hist]
        val_acc = [zs["accuracy"]] + [h["val"]["accuracy"] for h in hist]
        all_acc_vals.extend(v for v in val_acc if v == v)

        # (0, 0) Loss
        ax_loss.plot(epochs, val_loss, marker="o", linewidth=2.2, color=color, label=f"{label} val")
        ax_loss.plot(
            train_epochs, train_loss, marker="s", linestyle="--", linewidth=1.8, alpha=0.8,
            color=color, label=f"{label} train",
        )
        if best_ep in epochs:
            bi = epochs.index(best_ep)
            ax_loss.scatter([best_ep], [val_loss[bi]], s=180, marker="*", color="#F59E0B", edgecolor="black", zorder=6)
        _annotate_points(
            ax_loss,
            epochs[:1],
            val_loss[:1],
            color,
            dy=(9 if i == 0 else (20 if i == 1 else -14)),
            va=("bottom" if i < 2 else "top"),
        )
        _annotate_points(
            ax_loss,
            epochs[1:],
            val_loss[1:],
            color,
            dy=(-12 if i == 0 else (10 if i == 1 else 22)),
            va=("top" if i == 0 else "bottom"),
        )

        # (0, 1) F1
        ax_f1.plot(epochs, val_f1, marker="o", linewidth=2.2, color=color, label=label)
        if best_ep in epochs:
            bi = epochs.index(best_ep)
            ax_f1.scatter(
                [best_ep], [val_f1[bi]], s=190, marker="*", color="#F59E0B",
                edgecolor="black", zorder=6, label=f"Best epoch ({mode}: ep {best_ep})",
            )
        _annotate_points(
            ax_f1,
            epochs[:1],
            val_f1[:1],
            color,
            dy=(-10 if i < 2 else 10),
            va=("top" if i < 2 else "bottom"),
        )
        _annotate_points(
            ax_f1,
            epochs[1:],
            val_f1[1:],
            color,
            dy=(10 if i == 0 else (-11 if i == 1 else -23)),
            va=("bottom" if i == 0 else "top"),
        )

        # (1, 0) PR-AUC & ROC-AUC
        ax_auc.plot(epochs, val_pr, marker="o", linewidth=2.2, color=color, label=f"{label} PR-AUC")
        ax_auc.plot(
            epochs, val_roc, marker="^", linestyle="--", linewidth=1.8, alpha=0.8,
            color=color, label=f"{label} ROC-AUC",
        )
        _annotate_points(
            ax_auc,
            epochs[:1],
            val_pr[:1],
            color,
            dy=(-10 if i < 2 else 10),
            va=("top" if i < 2 else "bottom"),
        )
        _annotate_points(
            ax_auc,
            epochs[1:],
            val_pr[1:],
            color,
            dy=(-12 if i == 0 else (10 if i == 1 else 22)),
            va=("top" if i == 0 else "bottom"),
        )

        # (1, 1) Accuracy
        ax_acc.plot(epochs, val_acc, marker="o", linewidth=2.2, color=color, label=label)
        _annotate_points(
            ax_acc,
            epochs[:1],
            val_acc[:1],
            color,
            dy=(-10 if i < 2 else 10),
            va=("top" if i < 2 else "bottom"),
        )
        _annotate_points(
            ax_acc,
            epochs[1:],
            val_acc[1:],
            color,
            dy=(9 if i == 0 else (-10 if i == 1 else -22)),
            va=("bottom" if i == 0 else "top"),
        )

    f1_ylabel = "Macro F1 Score" if num_classes > 2 else "F1 Score (Spam)"
    for ax, title, ylabel in [
        (ax_loss, "Loss vs. Epoch", "Weighted Cross-Entropy Loss"),
        (ax_f1, "Validation F1 vs. Epoch", f1_ylabel),
        (ax_auc, "Validation PR-AUC & ROC-AUC", "AUC Score"),
        (ax_acc, "Validation Accuracy vs. Epoch", "Accuracy"),
    ]:
        ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_xticks(list(range(0, max_epoch + 1)))
        ax.set_xlim(-0.25, max_epoch + 0.25)
        ax.grid(True, alpha=0.4)

    ax_loss.set_ylim(bottom=-0.08, top=max(ax_loss.get_ylim()[1] * 1.14, 0.2))
    ax_f1.set_ylim(-0.14, 1.12)
    ax_auc.set_ylim(-0.04, 1.12)
    min_acc = min(all_acc_vals) if all_acc_vals else 0.0
    ax_acc.set_ylim(max(0.0, min_acc - 0.08), 1.03)

    ax_loss.legend(fontsize=8.5, loc="upper right")
    ax_f1.legend(fontsize=8.5, loc="lower right")
    ax_auc.legend(fontsize=8.5, loc="lower right")
    ax_acc.legend(fontsize=8.5, loc="lower right")

    fig.suptitle(
        f"QQwen3.5-2B-Base — {ds_title} Training Curves",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_test_summary(runs: dict[str, dict[str, Any]], out_path: Path) -> None:
    n_cms = len(runs)
    first_data = next(iter(runs.values()))
    dataset = first_data.get("dataset", "sms_spam")
    num_classes = int(first_data.get("num_classes", 2))
    short_names = list(first_data.get("short_class_names", ["Ham", "Spam"]))
    ds_title = (
        "Phishing Email & URL Detection (4-Class)"
        if dataset == "phishing_v2"
        else "UCI SMS Spam"
    )

    width_ratios = [2.25] + [1.45 if num_classes > 2 else 1.15] * n_cms
    fig, axes = plt.subplots(
        1,
        1 + n_cms,
        figsize=(6.8 + (5.2 if num_classes > 2 else 4.3) * n_cms, 5.8 if num_classes > 2 else 5.6),
        dpi=200,
        gridspec_kw={"width_ratios": width_ratios},
    )
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])

    ax_bar = axes[0]
    cm_axes = axes[1:]

    metric_keys = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]

    bar_entries: list[tuple[str, dict[str, float], str]] = []
    bar_entries.append(("Zero-Shot (val)", first_data["zero_shot_val"], ZEROSHOT_COLOR))

    quantum_note = None
    for i, (mode, data) in enumerate(runs.items()):
        bar_entries.append((f"{MODE_DISPLAY.get(mode, mode.upper())} (test)", data["test"], _mode_color(mode, i)))
        if "test_quantum" in data:
            q = data["test_quantum"]
            n_q_pos = int(q.get("tp", 0) + q.get("fn", 0))
            n_q = int(q.get("samples", 0))
            agree = q.get("pred_agreement", float("nan"))
            if n_q_pos > 0 and n_q == int(data["test"]["samples"]):
                q_label = f"{MODE_DISPLAY.get(mode, mode.upper())} SamplerV2"
                bar_entries.append((q_label, q, QUANTUM_COLOR))
            else:
                quantum_note = (
                    f"Note: {MODE_DISPLAY.get(mode, mode.upper())} live SamplerV2 subset "
                    f"(n={n_q}, {n_q_pos} spam) achieved acc={q['accuracy']:.3f} and "
                    f"{agree:.1%} agreement with classical predictions."
                )

    x = np.arange(len(metric_keys))
    n_groups = len(bar_entries)
    bar_w = min(0.8 / max(n_groups, 1), 0.34)
    offsets = (np.arange(n_groups) - (n_groups - 1) / 2.0) * bar_w

    for idx, (label, m, color) in enumerate(bar_entries):
        vals = [float(m.get(k, float("nan"))) for k in metric_keys]
        plot_vals = [0.0 if v != v else v for v in vals]
        bars = ax_bar.bar(x + offsets[idx], plot_vals, width=bar_w * 0.94, label=label, color=color, edgecolor="white", linewidth=0.6)
        for bar, v in zip(bars, vals):
            if v != v:
                continue
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.015,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=90 if n_groups >= 3 else 0,
                fontweight="semibold",
                color="#1F2937",
            )

    ax_bar.set_title("Held-Out Test Metrics (vs. Zero-Shot Val)", fontsize=12, fontweight="bold", pad=12)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(metric_labels, fontsize=9.5)
    ax_bar.set_ylabel("Score")
    ax_bar.set_ylim(0.0, 1.16)
    ax_bar.grid(axis="y", alpha=0.4)
    ax_bar.legend(
        fontsize=8.5,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=min(n_groups, 3),
        frameon=False,
    )

    # Confusion matrices
    for ax_cm, (mode, data) in zip(cm_axes, runs.items()):
        t = data["test"]
        if "confusion_matrix" in t:
            cm = np.asarray(t["confusion_matrix"], dtype=np.int64)
        else:
            cm = np.array([
                [int(t["tn"]), int(t["fp"])],
                [int(t["fn"]), int(t["tp"])],
            ])
        c_dim = cm.shape[0]
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
        pct = cm / row_sums * 100.0
        annot = np.array([
            [f"{cm[r, c]}\n({pct[r, c]:.1f}%)" for c in range(c_dim)]
            for r in range(c_dim)
        ])
        if mode == "regular":
            cmap = "Blues"
        elif mode == "cua_heron":
            cmap = "Greens"
        elif mode == "cua_tuned":
            cmap = "Oranges"
        else:
            cmap = "Purples"
        tick_labels = (
            short_names
            if len(short_names) == c_dim
            else [f"C{idx}" for idx in range(c_dim)]
        )
        sns.heatmap(
            pct,
            annot=annot,
            fmt="",
            cmap=cmap,
            vmin=0,
            vmax=100,
            cbar=False,
            linewidths=1.2,
            linecolor="white",
            annot_kws={"fontsize": 8.5 if c_dim > 2 else 11, "fontweight": "bold"},
            xticklabels=[f"Pred\n{lbl}" if c_dim > 2 else f"Pred {lbl}" for lbl in tick_labels],
            yticklabels=[f"True {lbl}" for lbl in tick_labels],
            ax=ax_cm,
        )
        n_test = int(t["samples"])
        ax_cm.set_title(
            f"{MODE_DISPLAY.get(mode, mode.upper())} Confusion Matrix\n"
            f"(test n={n_test}, best ep {data.get('best_epoch', '?')}, F1={t['f1']:.4f})",
            fontsize=11,
            fontweight="bold",
            pad=10,
        )
        ax_cm.tick_params(axis="x", labelsize=8.5 if c_dim > 2 else 9.5, rotation=20 if c_dim > 2 else 0)
        ax_cm.tick_params(axis="y", labelsize=8.5 if c_dim > 2 else 9.5, rotation=0)

    fig.suptitle(
        f"QQwen3.5-2B-Base — {ds_title} Test Summary",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    if quantum_note:
        fig.text(0.5, 0.015, quantum_note, ha="center", fontsize=8.8, color="#065F46", style="italic")

    fig.tight_layout(rect=(0, 0.07 if quantum_note else 0.03, 1, 0.92))
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate plots from <runs-dir>/*/metrics.json.")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/phishing_v2"))
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--modes", type=str, nargs="*", default=None)
    args = parser.parse_args()

    out_dir = args.out_dir if args.out_dir is not None else args.runs_dir / "plots"
    runs = load_runs(args.runs_dir, modes=args.modes)
    out_dir.mkdir(parents=True, exist_ok=True)

    curves_path = out_dir / "training_curves.png"
    summary_path = out_dir / "test_summary.png"
    plot_training_curves(runs, curves_path)
    plot_test_summary(runs, summary_path)

    print(f"Loaded modes: {list(runs.keys())}")
    print(f"Saved -> {curves_path}")
    print(f"Saved -> {summary_path}")


if __name__ == "__main__":
    main()
