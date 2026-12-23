import argparse
import gc
import json
import random
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from sklearn.metrics import ( # type: ignore
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split # type: ignore
import torch # type: ignore
import torch.nn as nn # type: ignore
import torch.nn.functional as F # type: ignore
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler # type: ignore

from data import SMSSpamDataset, build_sms_spam_dataloaders
from model import DEFAULT_CUA_LAYERS, QQwen3_5


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def stratified_subset(
    dataset: SMSSpamDataset,
    max_samples: int | None,
    seed: int,
) -> SMSSpamDataset | Subset:
    if max_samples is None or max_samples >= len(dataset):
        return dataset
    indices = list(range(len(dataset)))
    chosen, _ = train_test_split(
        indices,
        train_size=max_samples,
        stratify=dataset.labels,
        random_state=seed,
    )
    return Subset(dataset, chosen)


def _maybe_subset_loader(
    loader: DataLoader,
    max_samples: int | None,
    seed: int,
    shuffle: bool,
    balanced: bool = False,
    class_weights: torch.Tensor | None = None,
) -> DataLoader:
    if max_samples is None or max_samples >= len(loader.dataset):
        return loader
    sub_ds = stratified_subset(loader.dataset, max_samples, seed)
    generator = torch.Generator().manual_seed(seed)
    if balanced and class_weights is not None:
        base_labels = [loader.dataset.labels[i] for i in sub_ds.indices]
        sample_weights = [class_weights[y].item() for y in base_labels]
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sub_ds),
            replacement=True,
            generator=generator,
        )
        return DataLoader(
            sub_ds,
            batch_size=loader.batch_size,
            sampler=sampler,
            collate_fn=loader.collate_fn,
            num_workers=loader.num_workers,
        )
    return DataLoader(
        sub_ds,
        batch_size=loader.batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        collate_fn=loader.collate_fn,
        num_workers=loader.num_workers,
    )


def prepare_regular_trainable(
    model: QQwen3_5,
    target_layers: Sequence[int],
) -> tuple[list[nn.Parameter], list[str]]:
    """Freeze backbone and unfreeze float32 RMSNorm weights at target layers + final norm."""
    for p in model.parameters():
        p.requires_grad = False

    norm_modules: list[tuple[str, nn.Module]] = []
    for idx in target_layers:
        layer = model.decoder.layers[idx]
        norm_modules.append((f"decoder.layers.{idx}.input_layernorm", layer.input_layernorm))
        norm_modules.append(
            (f"decoder.layers.{idx}.post_attention_layernorm", layer.post_attention_layernorm)
        )
    norm_modules.append(("norm", model.norm))

    trainable_params: list[nn.Parameter] = []
    trainable_names: list[str] = []
    for name, mod in norm_modules:
        if getattr(mod, "weight", None) is not None:
            # Upcast trainable norm weights to float32 so small AdamW updates do not stall in bf16
            mod.weight.data = mod.weight.data.to(dtype=torch.float32)
            mod.weight.requires_grad = True
            trainable_params.append(mod.weight)
            trainable_names.append(f"{name}.weight")
    return trainable_params, trainable_names


def collect_trainable_state(model: QQwen3_5) -> dict[str, torch.Tensor]:
    return {
        name: param.detach().cpu().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }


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


@torch.no_grad()
def evaluate(
    model: QQwen3_5,
    loader: DataLoader,
    ham_id: int,
    spam_id: int,
    class_weights: torch.Tensor,
    max_samples: int | None = None,
) -> tuple[dict[str, float], list[int]]:
    """Evaluate 2-way verbalizer classification metrics and return (metrics, preds)."""
    model.eval()
    device = model.device
    all_labels: list[int] = []
    all_preds: list[int] = []
    all_probs: list[float] = []
    total_loss = 0.0
    total_seen = 0

    for batch in loader:
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        labels = batch["labels"]

        if max_samples is not None and max_samples > 0:
            remaining = max_samples - total_seen
            if remaining <= 0:
                break
            if input_ids.shape[0] > remaining:
                input_ids = input_ids[:remaining]
                attention_mask = attention_mask[:remaining]
                labels = labels[:remaining]

        labels_dev = labels.to(device)
        logits = model(input_ids, attention_mask=attention_mask)
        pair_logits = logits[:, [ham_id, spam_id]].float()
        loss = F.cross_entropy(pair_logits, labels_dev, weight=class_weights, reduction="sum")
        probs = F.softmax(pair_logits, dim=-1)[:, 1]
        preds = pair_logits.argmax(dim=-1)

        total_loss += loss.item()
        total_seen += labels.shape[0]
        all_labels.extend(labels.tolist())
        all_preds.extend(preds.cpu().tolist())
        all_probs.extend(probs.cpu().tolist())

    _sync_device(device)
    acc = float(accuracy_score(all_labels, all_preds))
    prec, rec, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="binary", pos_label=1, zero_division=0
    )
    if len(set(all_labels)) > 1:
        roc_auc = float(roc_auc_score(all_labels, all_probs))
        pr_auc = float(average_precision_score(all_labels, all_probs))
    else:
        roc_auc = float("nan")
        pr_auc = float("nan")

    cm = confusion_matrix(all_labels, all_preds, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    metrics = {
        "samples": float(total_seen),
        "loss": total_loss / max(total_seen, 1),
        "accuracy": acc,
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
        "tp": float(tp),
    }
    return metrics, all_preds


def _fmt_metric(val: float) -> str:
    if val != val:  # NaN
        return "   n/a"
    return f"{val:.4f}"


def print_comparison_table(results: dict[str, dict[str, Any]]) -> None:
    rows: list[tuple[str, dict[str, float], str]] = []
    if "regular" in results:
        rows.append(("Zero-Shot (val)", results["regular"]["zero_shot_val"], "-"))
        rows.append(("Regular Qwen (test)", results["regular"]["test"], f"{results['regular']['trainable_params']:,}"))
    elif "cua" in results:
        rows.append(("Zero-Shot (val)", results["cua"]["zero_shot_val"], "-"))

    if "cua" in results:
        rows.append(("Qwen + CUA (test)", results["cua"]["test"], f"{results['cua']['trainable_params']:,}"))
        if "test_quantum" in results["cua"]:
            q = results["cua"]["test_quantum"]
            agree = q.get("pred_agreement", float("nan"))
            rows.append((f"Qwen + CUA SamplerV2", q, f"agree={agree:.2%}"))

    print()
    print("=" * 94)
    print(f"{'Model / Eval':<24} {'Params / Note':<14} {'Loss':>7} {'Acc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7} {'PR-AUC':>7}")
    print("-" * 94)
    for label, m, note in rows:
        print(
            f"{label:<24} {note:<14} "
            f"{_fmt_metric(m['loss']):>7} "
            f"{_fmt_metric(m['accuracy']):>7} "
            f"{_fmt_metric(m['precision']):>7} "
            f"{_fmt_metric(m['recall']):>7} "
            f"{_fmt_metric(m['f1']):>7} "
            f"{_fmt_metric(m['pr_auc']):>7}"
        )
    print("=" * 94)


def train_one_run(mode: str, args: argparse.Namespace) -> dict[str, Any]:
    print(f"\n{'#' * 78}")
    print(f"RUN MODE: {mode.upper()}  |  layers={args.cua_layers}  |  epochs={args.epochs}  |  lr={args.lr}")
    print(f"{'#' * 78}")

    set_seed(args.seed)
    cua_layers = tuple(args.cua_layers) if mode == "cua" else ()
    t_load = time.perf_counter()
    model = QQwen3_5.from_pretrained(
        "Qwen/Qwen3.5-2B-Base",
        cua_layers=cua_layers,
        local_files_only=True,
        device=args.device,
    )
    _sync_device(model.device)
    print(f"Loaded model on {model.device} in {time.perf_counter() - t_load:.2f}s")

    if mode == "cua":
        trainable_count = model.freeze_backbone()
        trainable_params = model.cua_parameters()
        trainable_desc = f"in-block CUAs at {list(cua_layers)}"
    else:
        trainable_params, trainable_names = prepare_regular_trainable(model, args.cua_layers)
        trainable_count = sum(p.numel() for p in trainable_params)
        trainable_desc = f"float32 RMSNorms ({len(trainable_names)} tensors)"
    print(f"Trainable: {trainable_count:,} params ({trainable_desc})")

    bundle = build_sms_spam_dataloaders(
        model.tokenizer,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        max_length=args.max_length,
        seed=args.seed,
        balanced_sampling=args.balanced_sampling,
    )
    ham_id = bundle["ham_token_id"]
    spam_id = bundle["spam_token_id"]
    class_weights = bundle["class_weights"].to(model.device)

    train_loader = _maybe_subset_loader(
        bundle["train"],
        args.max_train_samples,
        seed=args.seed,
        shuffle=True,
        balanced=args.balanced_sampling,
        class_weights=bundle["class_weights"],
    )
    val_loader = _maybe_subset_loader(
        bundle["val"],
        args.max_eval_samples,
        seed=args.seed,
        shuffle=False,
    )
    test_loader = _maybe_subset_loader(
        bundle["test"],
        args.max_eval_samples,
        seed=args.seed,
        shuffle=False,
    )
    print(
        f"Data: train={len(train_loader.dataset)}  val={len(val_loader.dataset)}  "
        f"test={len(test_loader.dataset)}  ham_id={ham_id}  spam_id={spam_id}"
    )

    zero_shot_val, _ = evaluate(model, val_loader, ham_id, spam_id, class_weights)
    print(
        f"Epoch 0 (zero-shot val): loss={zero_shot_val['loss']:.4f}  "
        f"acc={zero_shot_val['accuracy']:.4f}  f1={zero_shot_val['f1']:.4f}  "
        f"pr_auc={_fmt_metric(zero_shot_val['pr_auc'])}"
    )

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(args.epochs * len(train_loader), 1),
    )

    best_score = (zero_shot_val["f1"], -zero_shot_val["loss"])
    best_state = collect_trainable_state(model)
    best_epoch = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        t_ep = time.perf_counter()
        running_loss = 0.0
        seen = 0

        for batch in train_loader:
            optimizer.zero_grad()
            logits = model(batch["input_ids"], attention_mask=batch["attention_mask"])
            pair_logits = logits[:, [ham_id, spam_id]].float()
            labels = batch["labels"].to(model.device)
            loss = F.cross_entropy(pair_logits, labels, weight=class_weights)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss encountered in {mode} epoch {epoch}: {loss.item()}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            scheduler.step()

            running_loss += loss.item() * labels.shape[0]
            seen += labels.shape[0]

        _sync_device(model.device)
        train_loss = running_loss / max(seen, 1)
        val_metrics, _ = evaluate(model, val_loader, ham_id, spam_id, class_weights)
        dt_ep = time.perf_counter() - t_ep

        score = (val_metrics["f1"], -val_metrics["loss"])
        is_best = score > best_score
        if is_best:
            best_score = score
            best_state = collect_trainable_state(model)
            best_epoch = epoch

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val": val_metrics,
            "lr": float(scheduler.get_last_lr()[0]),
            "seconds": dt_ep,
            "is_best": is_best,
        }
        history.append(record)
        mark = " *" if is_best else ""
        print(
            f"Epoch {epoch:2d}/{args.epochs} ({dt_ep:5.1f}s): "
            f"train_loss={train_loss:.4f}  val_loss={val_metrics['loss']:.4f}  "
            f"val_acc={val_metrics['accuracy']:.4f}  val_f1={val_metrics['f1']:.4f}  "
            f"val_pr_auc={_fmt_metric(val_metrics['pr_auc'])}{mark}"
        )

    # Restore best trainable weights & save lightweight checkpoint
    model.load_state_dict(best_state, strict=False)
    run_dir = args.output_dir / mode
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "best_trainable.pt"
    torch.save(
        {
            "mode": mode,
            "cua_layers": list(args.cua_layers),
            "best_epoch": best_epoch,
            "state_dict": best_state,
        },
        ckpt_path,
    )

    test_metrics, test_preds = evaluate(model, test_loader, ham_id, spam_id, class_weights)
    print(
        f"Test [{mode}, best epoch {best_epoch}]: "
        f"loss={test_metrics['loss']:.4f}  acc={test_metrics['accuracy']:.4f}  "
        f"prec={test_metrics['precision']:.4f}  rec={test_metrics['recall']:.4f}  "
        f"f1={test_metrics['f1']:.4f}  roc_auc={_fmt_metric(test_metrics['roc_auc'])}  "
        f"pr_auc={_fmt_metric(test_metrics['pr_auc'])}"
    )

    result: dict[str, Any] = {
        "mode": mode,
        "cua_layers": list(args.cua_layers),
        "trainable_params": trainable_count,
        "best_epoch": best_epoch,
        "zero_shot_val": zero_shot_val,
        "history": history,
        "test": test_metrics,
        "checkpoint": str(ckpt_path),
    }

    if mode == "cua" and args.eval_quantum:
        from qiskit_aer import AerSimulator # type: ignore
        from qiskit_aer.primitives import SamplerV2 # type: ignore

        q_cap = None if args.quantum_eval_samples <= 0 else args.quantum_eval_samples
        print(
            f"Evaluating live SamplerV2 ({args.quantum_shots} shots, "
            f"samples={q_cap or 'all'})..."
        )
        t_q = time.perf_counter()
        model.set_quantum_mode(
            True,
            shots=args.quantum_shots,
            sampler=SamplerV2(seed=args.seed),
            backend=AerSimulator(),
            quantum_last_token_only=True,
        )
        q_metrics, q_preds = evaluate(
            model, test_loader, ham_id, spam_id, class_weights, max_samples=q_cap
        )
        dt_q = time.perf_counter() - t_q
        cls_slice = test_preds[: len(q_preds)]
        agreement = (
            sum(a == b for a, b in zip(cls_slice, q_preds)) / len(q_preds)
            if q_preds
            else float("nan")
        )
        q_metrics["pred_agreement"] = agreement
        q_metrics["seconds"] = dt_q
        result["test_quantum"] = q_metrics
        print(
            f"Test [cua SamplerV2, {dt_q:.1f}s]: "
            f"acc={q_metrics['accuracy']:.4f}  f1={q_metrics['f1']:.4f}  "
            f"pr_auc={_fmt_metric(q_metrics['pr_auc'])}  "
            f"classical_agreement={agreement:.2%}"
        )

    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved checkpoint -> {ckpt_path}")
    print(f"Saved metrics    -> {metrics_path}")

    device = model.device
    del optimizer, scheduler, model
    gc.collect()
    _empty_device_cache(device)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train & compare regular Qwen3.5 vs Qwen3.5 + in-block CUAs on UCI SMS Spam."
    )
    parser.add_argument("--mode", choices=["regular", "cua", "both"], default="both")
    parser.add_argument("--cua-layers", type=int, nargs="+", default=list(DEFAULT_CUA_LAYERS))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-2)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--balanced-sampling", action="store_true")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--eval-quantum", action="store_true")
    parser.add_argument("--quantum-shots", type=int, default=2048)
    parser.add_argument("--quantum-eval-samples", type=int, default=32)
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    modes = ["regular", "cua"] if args.mode == "both" else [args.mode]
    results: dict[str, dict[str, Any]] = {}
    for mode in modes:
        results[mode] = train_one_run(mode, args)
    print_comparison_table(results)


if __name__ == "__main__":
    main()
