import argparse
import gc
import json
import math
import random
import sys
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np # type: ignore
import psutil # type: ignore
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
from torch.utils.data import DataLoader, Sampler, Subset, WeightedRandomSampler # type: ignore

from data import (
    MultiClassTextDataset,
    SMSSpamDataset,
    build_phishing_v2_dataloaders,
    build_sms_spam_dataloaders,
)
from model import DEFAULT_CUA_LAYERS, QQwen3_5


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Group similar-length examples into batches to minimize dynamic padding on MPS."""

    def __init__(
        self,
        lengths: Sequence[int],
        batch_size: int,
        shuffle: bool = True,
        pool_mult: int = 32,
        seed: int = 42,
    ):
        self.lengths = list(lengths)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.pool_mult = pool_mult
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.batch_size)

    def __iter__(self) -> Iterator[list[int]]:
        n = len(self.lengths)
        if not self.shuffle:
            ordered = sorted(range(n), key=lambda i: self.lengths[i])
            for start in range(0, n, self.batch_size):
                yield ordered[start : start + self.batch_size]
            return

        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        indices = list(range(n))
        rng.shuffle(indices)

        pool_size = self.batch_size * self.pool_mult
        batches: list[list[int]] = []
        for pool_start in range(0, n, pool_size):
            pool = indices[pool_start : pool_start + pool_size]
            pool.sort(key=lambda i: self.lengths[i])
            for b_start in range(0, len(pool), self.batch_size):
                batches.append(pool[b_start : b_start + self.batch_size])

        rng.shuffle(batches)
        yield from batches


def _dataset_prompt_lengths(dataset: SMSSpamDataset | MultiClassTextDataset | Subset) -> list[int]:
    if isinstance(dataset, Subset):
        base = dataset.dataset
        return [len(base.texts[i]) for i in dataset.indices]
    return [len(t) for t in dataset.texts]


def _wrap_bucketed_loader(
    loader: DataLoader,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    lengths = _dataset_prompt_lengths(loader.dataset)
    batch_sampler = LengthBucketBatchSampler(
        lengths=lengths,
        batch_size=loader.batch_size,
        shuffle=shuffle,
        seed=seed,
    )
    return DataLoader(
        loader.dataset,
        batch_sampler=batch_sampler,
        collate_fn=loader.collate_fn,
        num_workers=loader.num_workers,
    )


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
        if balanced:
            return loader
        return _wrap_bucketed_loader(loader, shuffle=shuffle, seed=seed)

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
    sub_loader = DataLoader(
        sub_ds,
        batch_size=loader.batch_size,
        shuffle=False,
        collate_fn=loader.collate_fn,
        num_workers=loader.num_workers,
    )
    return _wrap_bucketed_loader(sub_loader, shuffle=shuffle, seed=seed)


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


def get_memory_gb(device: torch.device) -> tuple[float, float]:
    """Return (process_rss_gb, mps_driver_allocated_gb)."""
    rss_gb = psutil.Process().memory_info().rss / (1024**3)
    mps_gb = (
        torch.mps.driver_allocated_memory() / (1024**3)
        if device.type == "mps" and torch.backends.mps.is_available()
        else 0.0
    )
    return rss_gb, mps_gb


def configure_mps_memory_limit(max_ram_gb: float) -> None:
    """Apply a hard per-process MPS memory fraction capped at max_ram_gb."""
    if not torch.backends.mps.is_available() or max_ram_gb <= 0:
        return
    rec_gb = torch.mps.recommended_max_memory() / (1024**3)
    if rec_gb > 0 and max_ram_gb < rec_gb:
        frac = min(0.95, max_ram_gb / rec_gb)
        torch.mps.set_per_process_memory_fraction(frac)
        print(
            f"MPS memory cap: {max_ram_gb:.2f} GB (fraction={frac:.3f} of {rec_gb:.2f} GB recommended)",
            flush=True,
        )
    else:
        print(f"MPS recommended max memory: {rec_gb:.2f} GB (cap={max_ram_gb:.2f} GB)", flush=True)


@torch.no_grad()
def evaluate(
    model: QQwen3_5,
    loader: DataLoader,
    label_token_ids: Sequence[int],
    class_names: Sequence[str],
    class_weights: torch.Tensor,
    max_samples: int | None = None,
) -> tuple[dict[str, Any], list[int]]:
    """Evaluate C-way verbalizer classification metrics and return (metrics, preds)."""
    model.eval()
    device = model.device
    tok_ids = list(label_token_ids)
    num_classes = len(tok_ids)
    all_labels: list[int] = []
    all_preds: list[int] = []
    all_probs: list[list[float]] = []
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
        class_logits = logits[:, tok_ids].float()
        loss = F.cross_entropy(class_logits, labels_dev, weight=class_weights, reduction="sum")
        probs = F.softmax(class_logits, dim=-1)
        preds = class_logits.argmax(dim=-1)

        total_loss += loss.item()
        total_seen += labels.shape[0]
        all_labels.extend(labels.tolist())
        all_preds.extend(preds.cpu().tolist())
        all_probs.extend(probs.cpu().tolist())

    _sync_device(device)
    y_true = np.asarray(all_labels, dtype=np.int64)
    y_pred = np.asarray(all_preds, dtype=np.int64)
    y_prob = np.asarray(all_probs, dtype=np.float64)
    present_classes = set(all_labels)

    acc = float(accuracy_score(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    _, _, per_cls_f1_arr, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(num_classes)),
        average=None,
        zero_division=0,
    )
    per_class_f1 = {
        class_names[c]: float(per_cls_f1_arr[c]) for c in range(num_classes)
    }

    if num_classes == 2:
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="binary", pos_label=1, zero_division=0
        )
        _, _, f1_weighted, _ = precision_recall_fscore_support(
            y_true, y_pred, average="weighted", zero_division=0
        )
        if len(present_classes) == 2:
            roc_auc = float(roc_auc_score(y_true, y_prob[:, 1]))
            pr_auc = float(average_precision_score(y_true, y_prob[:, 1]))
        else:
            roc_auc = float("nan")
            pr_auc = float("nan")
        tn, fp, fn, tp = (int(v) for v in cm.ravel())
        extra_binary: dict[str, float] = {
            "tn": float(tn),
            "fp": float(fp),
            "fn": float(fn),
            "tp": float(tp),
        }
    else:
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="macro", zero_division=0
        )
        _, _, f1_weighted, _ = precision_recall_fscore_support(
            y_true, y_pred, average="weighted", zero_division=0
        )
        if len(present_classes) == num_classes:
            y_onehot = np.eye(num_classes, dtype=np.int64)[y_true]
            roc_auc = float(
                roc_auc_score(y_onehot, y_prob, average="macro", multi_class="ovr")
            )
            pr_auc = float(average_precision_score(y_onehot, y_prob, average="macro"))
        else:
            roc_auc = float("nan")
            pr_auc = float("nan")
        extra_binary = {}

    metrics: dict[str, Any] = {
        "samples": float(total_seen),
        "loss": total_loss / max(total_seen, 1),
        "accuracy": acc,
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "f1_weighted": float(f1_weighted),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "per_class_f1": per_class_f1,
        "confusion_matrix": cm.tolist(),
        **extra_binary,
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
            rows.append(("Qwen + CUA SamplerV2", q, f"agree={agree:.2%}"))

    print(flush=True)
    print("=" * 94, flush=True)
    print(f"{'Model / Eval':<24} {'Params / Note':<14} {'Loss':>7} {'Acc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7} {'PR-AUC':>7}", flush=True)
    print("-" * 94, flush=True)
    for label, m, note in rows:
        print(
            f"{label:<24} {note:<14} "
            f"{_fmt_metric(m['loss']):>7} "
            f"{_fmt_metric(m['accuracy']):>7} "
            f"{_fmt_metric(m['precision']):>7} "
            f"{_fmt_metric(m['recall']):>7} "
            f"{_fmt_metric(m['f1']):>7} "
            f"{_fmt_metric(m['pr_auc']):>7}",
            flush=True,
        )
    print("=" * 94, flush=True)


def train_one_run(mode: str, args: argparse.Namespace) -> dict[str, Any]:
    if args.grad_accum < 1:
        raise ValueError(f"--grad-accum must be >= 1, got {args.grad_accum}")

    print(f"\n{'#' * 78}", flush=True)
    print(
        f"RUN MODE: {mode.upper()}  |  layers={args.cua_layers}  |  epochs={args.epochs}  |  "
        f"bs={args.batch_size}x{args.grad_accum}  |  max_len={args.max_length}  |  "
        f"ckpt={not args.no_grad_checkpointing}  |  pow2={not args.no_pow2_buckets}  |  "
        f"max_ram={args.max_ram_gb:.2f}GB  |  lr={args.lr}",
        flush=True,
    )
    print(f"{'#' * 78}", flush=True)

    set_seed(args.seed)
    want_mps = (args.device == "mps") or (args.device is None and torch.backends.mps.is_available())
    if want_mps:
        configure_mps_memory_limit(args.max_ram_gb)

    cua_layers = tuple(args.cua_layers) if mode == "cua" else ()
    t_load = time.perf_counter()
    model = QQwen3_5.from_pretrained(
        "Qwen/Qwen3.5-2B-Base",
        cua_layers=cua_layers,
        local_files_only=True,
        device=args.device,
    )
    model.set_gradient_checkpointing(not args.no_grad_checkpointing)
    _sync_device(model.device)
    rss0, mps0 = get_memory_gb(model.device)
    print(
        f"Loaded model on {model.device} in {time.perf_counter() - t_load:.2f}s "
        f"(rss={rss0:.2f}GB mps={mps0:.2f}GB)",
        flush=True,
    )

    if mode == "cua":
        trainable_count = model.freeze_backbone()
        trainable_params = model.cua_parameters()
        trainable_desc = f"in-block CUAs at {list(cua_layers)}"
    else:
        trainable_params, trainable_names = prepare_regular_trainable(model, args.cua_layers)
        trainable_count = sum(p.numel() for p in trainable_params)
        trainable_desc = f"float32 RMSNorms ({len(trainable_names)} tensors)"
    print(f"Trainable: {trainable_count:,} params ({trainable_desc})", flush=True)

    if args.dataset == "phishing_v2":
        bundle = build_phishing_v2_dataloaders(
            model.tokenizer,
            batch_size=args.batch_size,
            eval_batch_size=args.eval_batch_size,
            max_length=args.max_length,
            seed=args.seed,
            max_train_samples=args.max_train_samples,
            max_val_samples=args.max_eval_samples,
            max_test_samples=args.max_eval_samples,
            balanced_subset=args.balanced_subset,
            balanced_sampling=args.balanced_sampling,
            pad_to_power_of_two=not args.no_pow2_buckets,
        )
        train_loader = (
            bundle["train"]
            if args.balanced_sampling
            else _wrap_bucketed_loader(bundle["train"], shuffle=True, seed=args.seed)
        )
        val_loader = _wrap_bucketed_loader(bundle["val"], shuffle=False, seed=args.seed)
        test_loader = _wrap_bucketed_loader(bundle["test"], shuffle=False, seed=args.seed)
    else:
        bundle = build_sms_spam_dataloaders(
            model.tokenizer,
            batch_size=args.batch_size,
            eval_batch_size=args.eval_batch_size,
            max_length=args.max_length,
            seed=args.seed,
            balanced_sampling=args.balanced_sampling,
            pad_to_power_of_two=not args.no_pow2_buckets,
        )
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

    label_token_ids: list[int] = list(bundle["label_token_ids"])
    class_names: list[str] = list(bundle["class_names"])
    short_class_names: list[str] = list(bundle["short_class_names"])
    num_classes: int = int(bundle["num_classes"])
    class_weights = bundle["class_weights"].to(model.device)
    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else (Path("runs/phishing_v2") if args.dataset == "phishing_v2" else Path("runs"))
    )

    num_batches = len(train_loader)
    steps_per_epoch = math.ceil(num_batches / args.grad_accum)
    print(
        f"Data [{args.dataset}, {num_classes} classes]: train={len(train_loader.dataset)} "
        f"({num_batches} batches, {steps_per_epoch} opt steps/ep)  "
        f"val={len(val_loader.dataset)}  test={len(test_loader.dataset)}  "
        f"label_token_ids={label_token_ids}",
        flush=True,
    )

    zero_shot_val, _ = evaluate(model, val_loader, label_token_ids, class_names, class_weights)
    print(
        f"Epoch 0 (zero-shot val): loss={zero_shot_val['loss']:.4f}  "
        f"acc={zero_shot_val['accuracy']:.4f}  f1={zero_shot_val['f1']:.4f}  "
        f"pr_auc={_fmt_metric(zero_shot_val['pr_auc'])}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(args.epochs * steps_per_epoch, 1),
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
        optimizer.zero_grad()

        for step_idx, batch in enumerate(train_loader):
            window_start = (step_idx // args.grad_accum) * args.grad_accum
            window_size = min(args.grad_accum, num_batches - window_start)
            is_window_end = (step_idx + 1 == window_start + window_size)

            logits = model(batch["input_ids"], attention_mask=batch["attention_mask"])
            class_logits = logits[:, label_token_ids].float()
            labels = batch["labels"].to(model.device)
            loss = F.cross_entropy(class_logits, labels, weight=class_weights)
            loss_val = loss.item()
            if not math.isfinite(loss_val):
                raise RuntimeError(
                    f"Non-finite loss encountered in {mode} epoch {epoch} step {step_idx + 1}: {loss_val}"
                )
            (loss / window_size).backward()
            del logits, class_logits, loss

            if is_window_end:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                _empty_device_cache(model.device)

            running_loss += loss_val * labels.shape[0]
            seen += labels.shape[0]

            step_num = step_idx + 1
            if is_window_end or step_num % 16 == 0:
                rss_gb, mps_gb = get_memory_gb(model.device)
                if max(rss_gb, mps_gb) > args.max_ram_gb:
                    raise MemoryError(
                        f"Memory cap exceeded: rss={rss_gb:.2f}GB mps={mps_gb:.2f}GB > max_ram_gb={args.max_ram_gb:.2f}GB"
                    )
            if args.log_every > 0 and (step_num % args.log_every == 0 or step_num == num_batches):
                _sync_device(model.device)
                rss_gb, mps_gb = get_memory_gb(model.device)
                elapsed = time.perf_counter() - t_ep
                sec_per_step = elapsed / step_num
                eta_min = (num_batches - step_num) * sec_per_step / 60.0
                print(
                    f"  [ep {epoch}] step {step_num:3d}/{num_batches} "
                    f"shape={tuple(batch['input_ids'].shape)} | "
                    f"loss={running_loss / max(seen, 1):.4f} | "
                    f"{sec_per_step:.2f}s/step | eta={eta_min:.1f}m | "
                    f"rss={rss_gb:.2f}GB mps={mps_gb:.2f}GB",
                    flush=True,
                )

        _sync_device(model.device)
        _empty_device_cache(model.device)
        train_loss = running_loss / max(seen, 1)
        val_metrics, _ = evaluate(model, val_loader, label_token_ids, class_names, class_weights)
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
            f"val_pr_auc={_fmt_metric(val_metrics['pr_auc'])}{mark}",
            flush=True,
        )

    # Restore best trainable weights & save lightweight checkpoint
    model.load_state_dict(best_state, strict=False)
    run_dir = output_dir / mode
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "best_trainable.pt"
    torch.save(
        {
            "mode": mode,
            "dataset": args.dataset,
            "num_classes": num_classes,
            "class_names": class_names,
            "short_class_names": short_class_names,
            "label_token_ids": label_token_ids,
            "max_length": args.max_length,
            "cua_layers": list(args.cua_layers),
            "best_epoch": best_epoch,
            "state_dict": best_state,
        },
        ckpt_path,
    )

    test_metrics, test_preds = evaluate(model, test_loader, label_token_ids, class_names, class_weights)
    print(
        f"Test [{mode}, best epoch {best_epoch}]: "
        f"loss={test_metrics['loss']:.4f}  acc={test_metrics['accuracy']:.4f}  "
        f"prec={test_metrics['precision']:.4f}  rec={test_metrics['recall']:.4f}  "
        f"f1={test_metrics['f1']:.4f}  roc_auc={_fmt_metric(test_metrics['roc_auc'])}  "
        f"pr_auc={_fmt_metric(test_metrics['pr_auc'])}",
        flush=True,
    )

    result: dict[str, Any] = {
        "mode": mode,
        "dataset": args.dataset,
        "num_classes": num_classes,
        "class_names": class_names,
        "short_class_names": short_class_names,
        "label_token_ids": label_token_ids,
        "max_length": args.max_length,
        "cua_layers": list(args.cua_layers),
        "trainable_params": trainable_count,
        "best_epoch": best_epoch,
        "zero_shot_val": zero_shot_val,
        "history": history,
        "test": test_metrics,
        "checkpoint": str(ckpt_path),
    }

    if mode == "cua" and args.eval_quantum:
        from layers.misc import make_noisy_sampler

        q_cap = None if args.quantum_eval_samples <= 0 else args.quantum_eval_samples
        # Build a stratified subset so all classes are represented
        test_ds = test_loader.dataset
        if q_cap is not None and q_cap < len(test_ds):
            if isinstance(test_ds, Subset):
                base_ds = test_ds.dataset
                sub_indices = list(range(len(test_ds)))
                sub_labels = [base_ds.labels[i] for i in test_ds.indices]
                chosen_local, _ = train_test_split(
                    sub_indices, train_size=q_cap, stratify=sub_labels, random_state=args.seed
                )
                q_sub = Subset(test_ds, chosen_local)
            else:
                q_sub = stratified_subset(test_ds, q_cap, seed=args.seed)
        else:
            q_sub = test_ds

        q_loader = DataLoader(
            q_sub,
            batch_size=args.eval_batch_size,
            shuffle=False,
            collate_fn=test_loader.collate_fn,
            num_workers=0,
        )
        print(
            f"Evaluating live SamplerV2 (preset={args.quantum_noise_preset}, "
            f"scale={args.quantum_noise_scale}x, mitigated={args.quantum_readout_mitigation}, "
            f"shots={args.quantum_shots}, samples={len(q_sub)})...",
            flush=True,
        )
        # Classical reference on the exact same stratified subset
        model.set_quantum_mode(False)
        _, ref_preds = evaluate(model, q_loader, label_token_ids, class_names, class_weights)

        q_cfg = make_noisy_sampler(
            preset=args.quantum_noise_preset,
            shots=args.quantum_shots,
            seed=args.seed,
            noise_scale=args.quantum_noise_scale,
            n_qubits=2,
            optimization_level=1,
            readout_mitigation=args.quantum_readout_mitigation,
        )
        t_q = time.perf_counter()
        model.set_quantum_mode(
            True,
            quantum_last_token_only=True,
            **q_cfg["cua_kwargs"],
        )
        q_metrics, q_preds = evaluate(model, q_loader, label_token_ids, class_names, class_weights)
        dt_q = time.perf_counter() - t_q
        agreement = (
            sum(a == b for a, b in zip(ref_preds, q_preds)) / len(q_preds)
            if q_preds
            else float("nan")
        )
        q_metrics["pred_agreement"] = agreement
        q_metrics["seconds"] = dt_q
        q_metrics["noise_preset"] = args.quantum_noise_preset
        q_metrics["noise_scale"] = args.quantum_noise_scale
        q_metrics["readout_mitigated"] = bool(args.quantum_readout_mitigation)
        result["test_quantum"] = q_metrics
        print(
            f"Test [cua SamplerV2 ({args.quantum_noise_preset}), {dt_q:.1f}s]: "
            f"acc={q_metrics['accuracy']:.4f}  f1={q_metrics['f1']:.4f}  "
            f"pr_auc={_fmt_metric(q_metrics['pr_auc'])}  "
            f"classical_agreement={agreement:.2%}",
            flush=True,
        )

    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved checkpoint -> {ckpt_path}", flush=True)
    print(f"Saved metrics    -> {metrics_path}", flush=True)

    device = model.device
    del optimizer, scheduler, model
    gc.collect()
    _empty_device_cache(device)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train & compare regular Qwen3.5 vs Qwen3.5 + in-block CUAs."
    )
    parser.add_argument(
        "--dataset", choices=["sms_spam", "phishing_v2"], default="phishing_v2"
    )
    parser.add_argument("--mode", choices=["regular", "cua", "both"], default="both")
    parser.add_argument("--cua-layers", type=int, nargs="+", default=list(DEFAULT_CUA_LAYERS))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--max-ram-gb", type=float, default=13.5)
    parser.add_argument("--no-grad-checkpointing", action="store_true")
    parser.add_argument("--no-pow2-buckets", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--balanced-subset", action="store_true")
    parser.add_argument("--balanced-sampling", action="store_true")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--eval-quantum", action="store_true")
    parser.add_argument("--quantum-shots", type=int, default=2048)
    parser.add_argument("--quantum-eval-samples", type=int, default=32)
    parser.add_argument(
        "--quantum-noise-preset",
        choices=["ideal", "heron", "eagle", "nisq_heavy"],
        default="ideal",
    )
    parser.add_argument("--quantum-noise-scale", type=float, default=1.0)
    parser.add_argument("--quantum-readout-mitigation", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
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
