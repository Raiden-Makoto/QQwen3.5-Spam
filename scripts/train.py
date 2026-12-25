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
from torch.utils.data import DataLoader, Dataset, Sampler, Subset # type: ignore
from transformers import AutoTokenizer # type: ignore

from data import (
    ManifestDataset,
    MultiClassTextDataset,
    build_dataloaders_from_dir,
)
from layers.misc import CayleyUnitaryAdapter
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


def _dataset_prompt_lengths(dataset: MultiClassTextDataset | ManifestDataset | Subset) -> list[int]:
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
    dataset: MultiClassTextDataset,
    max_samples: int | None,
    seed: int,
) -> MultiClassTextDataset | Subset:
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


def _next_power_of_two(n: int, min_val: int, max_val: int) -> int:
    target = max(min_val, 1)
    while target < n and target < max_val:
        target <<= 1
    return min(target, max_val)


class CachedPrefixDataset(Dataset):
    """Disk-backed read-only bf16 memmap of frozen-prefix hidden states (unpadded per sample)."""

    def __init__(self, bin_path: Path, meta_path: Path):
        meta = torch.load(meta_path, map_location="cpu")
        self.bin_path = Path(bin_path)
        self.meta_path = Path(meta_path)
        self.offsets: list[int] = list(meta["offsets"])
        self.lengths: list[int] = list(meta["lengths"])
        self.labels: list[int] = list(meta["labels"])
        self.hidden_size: int = int(meta["hidden_size"])
        self.total_tokens: int = int(meta["total_tokens"])
        self.fingerprint: dict[str, Any] = dict(meta["fingerprint"])
        self.position_ids: torch.Tensor | None = meta.get("position_ids", None)
        self._memmap: np.memmap | None = None

    def _get_memmap(self) -> np.memmap:
        if self._memmap is None:
            self._memmap = np.memmap(
                self.bin_path,
                dtype=np.uint16,
                mode="r",
                shape=(self.total_tokens, self.hidden_size),
            )
        return self._memmap

    def __len__(self) -> int:
        return len(self.lengths)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        mm = self._get_memmap()
        start = self.offsets[idx]
        length = self.lengths[idx]
        arr = np.array(mm[start : start + length], copy=True)
        h = torch.from_numpy(arr).view(torch.bfloat16)
        item: dict[str, Any] = {"hidden_states": h, "label": self.labels[idx]}
        if self.position_ids is not None:
            item["position_ids"] = self.position_ids[:, start : start + length].to(torch.long)
        return item


class CachedPrefixCollator:
    """Left-pad variable-length bf16 cached hidden states to power-of-2 bucket length."""

    def __init__(
        self,
        max_length: int = 256,
        pad_to_power_of_two: bool = True,
        min_bucket_len: int = 32,
        padding_side: str = "left",
    ):
        if padding_side != "left":
            raise ValueError(f"CachedPrefixCollator only supports left padding, got {padding_side!r}")
        self.max_length = max_length
        self.pad_to_power_of_two = pad_to_power_of_two
        self.min_bucket_len = min_bucket_len

    def __call__(self, batch: Sequence[dict[str, Any]]) -> dict[str, torch.Tensor]:
        B = len(batch)
        max_len = max(item["hidden_states"].shape[0] for item in batch)
        H = batch[0]["hidden_states"].shape[1]
        target_len = (
            _next_power_of_two(max_len, self.min_bucket_len, self.max_length)
            if self.pad_to_power_of_two
            else min(max_len, self.max_length)
        )
        hidden = torch.zeros((B, target_len, H), dtype=torch.bfloat16)
        mask = torch.zeros((B, target_len), dtype=torch.long)
        labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
        has_pos = "position_ids" in batch[0]
        pos = torch.zeros((3, B, target_len), dtype=torch.long) if has_pos else None

        for b, item in enumerate(batch):
            h = item["hidden_states"]
            L = h.shape[0]
            hidden[b, target_len - L :, :] = h
            mask[b, target_len - L :] = 1
            if pos is not None:
                pos[:, b, target_len - L :] = item["position_ids"]

        out: dict[str, torch.Tensor] = {
            "hidden_states": hidden,
            "attention_mask": mask,
            "labels": labels,
        }
        if pos is not None:
            out["position_ids"] = pos
        return out


@torch.no_grad()
def build_or_load_prefix_cache(
    model: QQwen3_5,
    source_loader: DataLoader,
    split_name: str,
    start_layer: int,
    cache_dir: Path,
    fingerprint: dict[str, Any],
    batch_size: int,
    max_ram_gb: float,
) -> CachedPrefixDataset:
    """Stream frozen-prefix bf16 hidden states to a disk memmap (or reuse if valid)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    bin_path = cache_dir / f"{split_name}.bin"
    meta_path = cache_dir / f"{split_name}.meta.pt"

    if bin_path.exists() and meta_path.exists():
        meta = torch.load(meta_path, map_location="cpu")
        if meta.get("fingerprint") == fingerprint:
            size_mb = bin_path.stat().st_size / (1024**2)
            print(
                f"Reusing prefix cache [{split_name}]: {len(meta['lengths'])} samples, "
                f"{meta['total_tokens']:,} tokens ({size_mb:.1f} MB) <- {bin_path}",
                flush=True,
            )
            return CachedPrefixDataset(bin_path, meta_path)

    print(
        f"Building prefix cache [{split_name}] (layers 0..{start_layer - 1}, "
        f"n={len(source_loader.dataset)}, bs={batch_size})...",
        flush=True,
    )
    model.eval()
    stream_loader = _wrap_bucketed_loader(
        DataLoader(
            source_loader.dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=source_loader.collate_fn,
            num_workers=0,
        ),
        shuffle=False,
        seed=0,
    )

    tmp_bin = cache_dir / f"{split_name}.bin.tmp"
    offsets: list[int] = []
    lengths: list[int] = []
    labels: list[int] = []
    pos_chunks: list[torch.Tensor] = []
    total_tokens = 0
    hidden_size = 0
    t0 = time.perf_counter()

    with open(tmp_bin, "wb") as f:
        for batch in stream_loader:
            input_ids = batch["input_ids"]
            attention_mask = batch["attention_mask"]
            batch_labels = batch["labels"].tolist()
            h_out, pos_out = model.forward_prefix(
                input_ids,
                attention_mask=attention_mask,
                end_layer=start_layer,
                pixel_values=batch.get("pixel_values"),
                image_grid_thw=batch.get("image_grid_thw"),
                return_position_ids=True,
            )
            h_cpu = h_out.detach().to(device="cpu", dtype=torch.bfloat16)
            mask_cpu = attention_mask.to(device="cpu", dtype=torch.bool)
            pos_cpu = pos_out.detach().to(device="cpu", dtype=torch.int32)
            hidden_size = int(h_cpu.shape[-1])

            for b in range(h_cpu.shape[0]):
                valid = h_cpu[b, mask_cpu[b]].contiguous()
                L = int(valid.shape[0])
                f.write(valid.view(torch.uint16).numpy().tobytes())
                offsets.append(total_tokens)
                lengths.append(L)
                labels.append(int(batch_labels[b]))
                if pos_cpu.ndim == 3:
                    pos_chunks.append(pos_cpu[:, b, mask_cpu[b]].contiguous())
                total_tokens += L

            rss_gb, mps_gb = get_memory_gb(model.device)
            if max(rss_gb, mps_gb) > max_ram_gb:
                raise MemoryError(
                    f"Memory cap exceeded during prefix cache build: "
                    f"rss={rss_gb:.2f}GB mps={mps_gb:.2f}GB > {max_ram_gb:.2f}GB"
                )

    _sync_device(model.device)
    _empty_device_cache(model.device)
    tmp_bin.replace(bin_path)
    position_ids_all = torch.cat(pos_chunks, dim=1) if pos_chunks else None
    torch.save(
        {
            "offsets": offsets,
            "lengths": lengths,
            "labels": labels,
            "hidden_size": hidden_size,
            "total_tokens": total_tokens,
            "position_ids": position_ids_all,
            "fingerprint": fingerprint,
        },
        meta_path,
    )
    dt = time.perf_counter() - t0
    size_mb = bin_path.stat().st_size / (1024**2)
    print(
        f"Built prefix cache [{split_name}] in {dt:.1f}s: "
        f"{len(lengths)} samples, {total_tokens:,} tokens ({size_mb:.1f} MB) -> {bin_path}",
        flush=True,
    )
    return CachedPrefixDataset(bin_path, meta_path)


def _wrap_cached_bucketed_loader(
    dataset: CachedPrefixDataset,
    batch_size: int,
    max_length: int,
    pad_to_power_of_two: bool,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    batch_sampler = LengthBucketBatchSampler(
        lengths=dataset.lengths,
        batch_size=batch_size,
        shuffle=shuffle,
        seed=seed,
    )
    collator = CachedPrefixCollator(
        max_length=max_length,
        pad_to_power_of_two=pad_to_power_of_two,
        min_bucket_len=32,
        padding_side="left",
    )
    return DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        collate_fn=collator,
        num_workers=0,
    )


@torch.no_grad()
def evaluate(
    model: QQwen3_5,
    loader: DataLoader,
    label_token_ids: Sequence[int],
    class_names: Sequence[str],
    class_weights: torch.Tensor,
    max_samples: int | None = None,
    prefix_start_layer: int | None = None,
) -> tuple[dict[str, Any], list[int]]:
    """Evaluate C-way verbalizer classification metrics and return (metrics, preds)."""
    model.eval()
    device = model.device
    tok_ids = list(label_token_ids)
    num_classes = len(tok_ids)
    all_labels: list[int] = []
    pred_chunks: list[torch.Tensor] = []
    prob_chunks: list[torch.Tensor] = []
    total_loss_t = torch.zeros((), device=device, dtype=torch.float32)
    total_seen = 0

    for batch in loader:
        use_cached = "hidden_states" in batch
        attention_mask = batch["attention_mask"]
        labels = batch["labels"]
        primary = batch["hidden_states"] if use_cached else batch["input_ids"]
        position_ids = batch.get("position_ids")
        pixel_values = batch.get("pixel_values")
        image_grid_thw = batch.get("image_grid_thw")

        if max_samples is not None and max_samples > 0:
            remaining = max_samples - total_seen
            if remaining <= 0:
                break
            if primary.shape[0] > remaining:
                primary = primary[:remaining]
                attention_mask = attention_mask[:remaining]
                labels = labels[:remaining]
                if position_ids is not None:
                    position_ids = (
                        position_ids[:, :remaining]
                        if position_ids.ndim == 3
                        else position_ids[:remaining]
                    )
                if image_grid_thw is not None:
                    image_grid_thw = image_grid_thw[:remaining]
                    if pixel_values is not None:
                        n_patches = int(image_grid_thw.prod(dim=-1).sum().item())
                        pixel_values = pixel_values[:n_patches]

        labels_dev = labels.to(device)
        if use_cached:
            assert prefix_start_layer is not None
            logits = model.forward_from_layer(
                primary,
                start_layer=prefix_start_layer,
                attention_mask=attention_mask,
                position_ids=position_ids,
            )
        else:
            logits = model(
                primary,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
            )
        class_logits = logits[:, tok_ids].float()
        loss = F.cross_entropy(class_logits, labels_dev, weight=class_weights, reduction="sum")
        probs = F.softmax(class_logits, dim=-1)
        preds = class_logits.argmax(dim=-1)

        total_loss_t.add_(loss.detach())
        total_seen += labels.shape[0]
        all_labels.extend(labels.tolist())
        pred_chunks.append(preds.detach())
        prob_chunks.append(probs.detach())

    _sync_device(device)
    total_loss = float(total_loss_t.item())
    all_preds = torch.cat(pred_chunks, dim=0).cpu().tolist() if pred_chunks else []
    all_probs = torch.cat(prob_chunks, dim=0).cpu().tolist() if prob_chunks else []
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

    resolved_lr = args.lr if args.lr is not None else (3e-2 if mode == "cua" else 5e-3)

    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B-Base", local_files_only=True)
    bundle = build_dataloaders_from_dir(
        args.data_dir,
        tokenizer,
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
        modality=args.modality,
        image_size=tuple(args.image_size),
    )
    resolved_modality: str = str(bundle.get("modality", "text"))
    resolved_image_size: list[int] | None = bundle.get("image_size")
    use_vision = resolved_modality in ("vision", "multimodal")

    print(f"\n{'#' * 78}", flush=True)
    print(
        f"RUN MODE: {mode.upper()}  |  modality={resolved_modality}  |  image_size={resolved_image_size}  |  "
        f"layers={args.cua_layers}  |  head_cua={bool(mode == 'cua' and args.head_cua)}  |  "
        f"block={args.cua_block_size}  |  epochs={args.epochs}  |  "
        f"bs={args.batch_size}x{args.grad_accum}  |  max_len={args.max_length}  |  "
        f"ckpt={not args.no_grad_checkpointing}  |  pow2={not args.no_pow2_buckets}  |  "
        f"cache_prefix={args.cache_prefix}  |  empty_cache_every={args.empty_cache_every}  |  "
        f"max_ram={args.max_ram_gb:.2f}GB  |  lr={resolved_lr}  |  warmup={args.warmup_ratio}",
        flush=True,
    )
    print(f"{'#' * 78}", flush=True)

    want_mps = (args.device == "mps") or (args.device is None and torch.backends.mps.is_available())
    if want_mps:
        configure_mps_memory_limit(args.max_ram_gb)

    cua_layers = tuple(args.cua_layers) if mode == "cua" else ()
    use_head_cua = bool(mode == "cua" and args.head_cua)
    cua_kwargs = {"block_size": args.cua_block_size} if mode == "cua" else None
    quantum_cua = (
        CayleyUnitaryAdapter(block_size=args.cua_block_size) if use_head_cua else None
    )
    t_load = time.perf_counter()
    model = QQwen3_5.from_pretrained(
        "Qwen/Qwen3.5-2B-Base",
        cua_layers=cua_layers,
        cua_kwargs=cua_kwargs,
        quantum_cua=quantum_cua,
        with_vision=use_vision,
        local_files_only=True,
        device=args.device,
    )
    model.set_gradient_checkpointing(not args.no_grad_checkpointing)
    _sync_device(model.device)
    rss0, mps0 = get_memory_gb(model.device)
    print(
        f"Loaded model on {model.device} in {time.perf_counter() - t_load:.2f}s "
        f"(with_vision={use_vision}, rss={rss0:.2f}GB mps={mps0:.2f}GB)",
        flush=True,
    )

    if mode == "cua":
        trainable_count = model.freeze_backbone()
        trainable_params = model.cua_parameters()
        trainable_desc = (
            f"in-block CUAs at {list(cua_layers)}"
            + (" + head CUA" if use_head_cua else "")
            + f" (block_size={args.cua_block_size})"
        )
        if args.train_noise_preset not in (None, "ideal"):
            shots_arg = args.train_noise_shots if args.train_noise_shots > 0 else None
            model.set_classical_noise(
                args.train_noise_preset,
                noise_scale=args.train_noise_scale,
                shots=shots_arg,
            )
            trainable_desc += (
                f" [NAT preset={args.train_noise_preset}, "
                f"scale={args.train_noise_scale}x, shots={shots_arg or 'inf'}]"
            )
    else:
        trainable_params, trainable_names = prepare_regular_trainable(model, args.cua_layers)
        trainable_count = sum(p.numel() for p in trainable_params)
        trainable_desc = f"float32 RMSNorms ({len(trainable_names)} tensors)"
    print(f"Trainable: {trainable_count:,} params ({trainable_desc})", flush=True)

    train_loader = (
        bundle["train"]
        if args.balanced_sampling
        else _wrap_bucketed_loader(bundle["train"], shuffle=True, seed=args.seed)
    )
    val_loader = _wrap_bucketed_loader(bundle["val"], shuffle=False, seed=args.seed)
    test_loader = _wrap_bucketed_loader(bundle["test"], shuffle=False, seed=args.seed)

    dataset_name: str = str(bundle["dataset"])
    label_token_ids: list[int] = list(bundle["label_token_ids"])
    class_names: list[str] = list(bundle["class_names"])
    short_class_names: list[str] = list(bundle["short_class_names"])
    num_classes: int = int(bundle["num_classes"])
    class_weights = bundle["class_weights"].to(model.device)
    output_dir = args.output_dir if args.output_dir is not None else Path("runs") / dataset_name

    prefix_start_layer: int | None = None
    first_grad_layer = model.decoder.first_trainable_layer()
    if args.cache_prefix and first_grad_layer > 0 and not args.balanced_sampling:
        prefix_start_layer = first_grad_layer
        cache_dir = output_dir / (
            "prefix_cache" if resolved_modality == "text" else f"prefix_cache_{resolved_modality}"
        )
        base_fp: dict[str, Any] = {
            "dataset": dataset_name,
            "start_layer": prefix_start_layer,
            "max_length": args.max_length,
            "seed": args.seed,
            "balanced_subset": bool(args.balanced_subset),
        }
        if not (resolved_modality == "text" and dataset_name == "phishing_v2"):
            base_fp["modality"] = resolved_modality
            base_fp["image_size"] = resolved_image_size
        train_cache = build_or_load_prefix_cache(
            model=model,
            source_loader=train_loader,
            split_name="train",
            start_layer=prefix_start_layer,
            cache_dir=cache_dir,
            fingerprint={**base_fp, "split": "train", "n_samples": len(train_loader.dataset)},
            batch_size=args.eval_batch_size,
            max_ram_gb=args.max_ram_gb,
        )
        val_cache = build_or_load_prefix_cache(
            model=model,
            source_loader=val_loader,
            split_name="val",
            start_layer=prefix_start_layer,
            cache_dir=cache_dir,
            fingerprint={**base_fp, "split": "val", "n_samples": len(val_loader.dataset)},
            batch_size=args.eval_batch_size,
            max_ram_gb=args.max_ram_gb,
        )
        train_loader = _wrap_cached_bucketed_loader(
            train_cache,
            batch_size=args.batch_size,
            max_length=args.max_length,
            pad_to_power_of_two=not args.no_pow2_buckets,
            shuffle=True,
            seed=args.seed,
        )
        val_loader = _wrap_cached_bucketed_loader(
            val_cache,
            batch_size=args.eval_batch_size,
            max_length=args.max_length,
            pad_to_power_of_two=not args.no_pow2_buckets,
            shuffle=False,
            seed=args.seed,
        )
    elif args.cache_prefix and args.balanced_sampling:
        print("Warning: --cache-prefix is skipped when --balanced-sampling is enabled.", flush=True)

    num_batches = len(train_loader)
    steps_per_epoch = math.ceil(num_batches / args.grad_accum)
    print(
        f"Data [{dataset_name}, {num_classes} classes, modality={bundle.get('modality', 'text')}]: "
        f"train={len(train_loader.dataset)} "
        f"({num_batches} batches, {steps_per_epoch} opt steps/ep)  "
        f"val={len(val_loader.dataset)}  test={len(test_loader.dataset)}  "
        f"label_token_ids={label_token_ids}  prefix_cache_layer={prefix_start_layer}",
        flush=True,
    )

    zero_shot_val, _ = evaluate(
        model,
        val_loader,
        label_token_ids,
        class_names,
        class_weights,
        prefix_start_layer=prefix_start_layer,
    )
    print(
        f"Epoch 0 (zero-shot val): loss={zero_shot_val['loss']:.4f}  "
        f"acc={zero_shot_val['accuracy']:.4f}  f1={zero_shot_val['f1']:.4f}  "
        f"pr_auc={_fmt_metric(zero_shot_val['pr_auc'])}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=resolved_lr,
        weight_decay=args.weight_decay,
    )
    total_opt_steps = max(args.epochs * steps_per_epoch, 1)
    warmup_steps = int(total_opt_steps * args.warmup_ratio) if args.warmup_ratio > 0 else 0
    if warmup_steps > 0:
        def _lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            progress = float(step - warmup_steps) / float(max(total_opt_steps - warmup_steps, 1))
            return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=total_opt_steps,
        )

    best_score = (zero_shot_val["f1"], -zero_shot_val["loss"])
    best_state = collect_trainable_state(model)
    best_epoch = 0
    history: list[dict[str, Any]] = []

    opt_step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t_ep = time.perf_counter()
        running_loss_t = torch.zeros((), device=model.device, dtype=torch.float32)
        seen = 0
        optimizer.zero_grad()

        for step_idx, batch in enumerate(train_loader):
            window_start = (step_idx // args.grad_accum) * args.grad_accum
            window_size = min(args.grad_accum, num_batches - window_start)
            is_window_end = (step_idx + 1 == window_start + window_size)

            if "hidden_states" in batch:
                assert prefix_start_layer is not None
                batch_shape = tuple(batch["hidden_states"].shape[:2])
                logits = model.forward_from_layer(
                    batch["hidden_states"],
                    start_layer=prefix_start_layer,
                    attention_mask=batch["attention_mask"],
                    position_ids=batch.get("position_ids"),
                )
            else:
                batch_shape = tuple(batch["input_ids"].shape)
                logits = model(
                    batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    pixel_values=batch.get("pixel_values"),
                    image_grid_thw=batch.get("image_grid_thw"),
                )
            class_logits = logits[:, label_token_ids].float()
            labels = batch["labels"].to(model.device)
            loss = F.cross_entropy(class_logits, labels, weight=class_weights)
            bs_cur = int(labels.shape[0])
            running_loss_t.add_(loss.detach().float() * bs_cur)
            (loss / window_size).backward()
            del logits, class_logits, loss

            if is_window_end:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                if args.empty_cache_every > 0 and opt_step % args.empty_cache_every == 0:
                    _empty_device_cache(model.device)

            seen += bs_cur

            step_num = step_idx + 1
            if is_window_end or step_num % 16 == 0:
                rss_gb, mps_gb = get_memory_gb(model.device)
                if max(rss_gb, mps_gb) > args.max_ram_gb:
                    raise MemoryError(
                        f"Memory cap exceeded: rss={rss_gb:.2f}GB mps={mps_gb:.2f}GB > max_ram_gb={args.max_ram_gb:.2f}GB"
                    )
            if args.log_every > 0 and (step_num % args.log_every == 0 or step_num == num_batches):
                _sync_device(model.device)
                running_loss_val = float(running_loss_t.item())
                if not math.isfinite(running_loss_val):
                    raise RuntimeError(
                        f"Non-finite loss encountered in {mode} epoch {epoch} step {step_num}: {running_loss_val}"
                    )
                rss_gb, mps_gb = get_memory_gb(model.device)
                elapsed = time.perf_counter() - t_ep
                sec_per_step = elapsed / step_num
                eta_min = (num_batches - step_num) * sec_per_step / 60.0
                print(
                    f"  [ep {epoch}] step {step_num:3d}/{num_batches} "
                    f"shape={batch_shape} | "
                    f"loss={running_loss_val / max(seen, 1):.4f} | "
                    f"{sec_per_step:.2f}s/step | eta={eta_min:.1f}m | "
                    f"rss={rss_gb:.2f}GB mps={mps_gb:.2f}GB",
                    flush=True,
                )

        _sync_device(model.device)
        train_loss_total = float(running_loss_t.item())
        if not math.isfinite(train_loss_total):
            raise RuntimeError(
                f"Non-finite loss encountered in {mode} epoch {epoch}: {train_loss_total}"
            )
        _empty_device_cache(model.device)
        train_loss = train_loss_total / max(seen, 1)
        val_metrics, _ = evaluate(
            model,
            val_loader,
            label_token_ids,
            class_names,
            class_weights,
            prefix_start_layer=prefix_start_layer,
        )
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
    use_nat = mode == "cua" and args.train_noise_preset not in (None, "ideal")
    run_name = (
        args.run_name
        if args.run_name is not None
        else (f"cua_{args.train_noise_preset}" if use_nat else mode)
    )
    run_dir = output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "best_trainable.pt"
    torch.save(
        {
            "mode": mode,
            "run_name": run_name,
            "dataset": dataset_name,
            "data_dir": str(args.data_dir),
            "modality": resolved_modality,
            "image_size": resolved_image_size,
            "num_classes": num_classes,
            "class_names": class_names,
            "short_class_names": short_class_names,
            "label_token_ids": label_token_ids,
            "max_length": args.max_length,
            "cua_layers": list(args.cua_layers),
            "head_cua": use_head_cua,
            "cua_block_size": args.cua_block_size,
            "lr": float(resolved_lr),
            "warmup_ratio": float(args.warmup_ratio),
            "train_noise_preset": args.train_noise_preset if use_nat else None,
            "train_noise_scale": float(args.train_noise_scale) if use_nat else 1.0,
            "train_noise_shots": (
                args.train_noise_shots if (use_nat and args.train_noise_shots > 0) else None
            ),
            "best_epoch": best_epoch,
            "state_dict": best_state,
        },
        ckpt_path,
    )

    test_metrics, test_preds = evaluate(model, test_loader, label_token_ids, class_names, class_weights)
    print(
        f"Test [{run_name}, best epoch {best_epoch}]: "
        f"loss={test_metrics['loss']:.4f}  acc={test_metrics['accuracy']:.4f}  "
        f"prec={test_metrics['precision']:.4f}  rec={test_metrics['recall']:.4f}  "
        f"f1={test_metrics['f1']:.4f}  roc_auc={_fmt_metric(test_metrics['roc_auc'])}  "
        f"pr_auc={_fmt_metric(test_metrics['pr_auc'])}",
        flush=True,
    )

    result: dict[str, Any] = {
        "mode": mode,
        "run_name": run_name,
        "dataset": dataset_name,
        "data_dir": str(args.data_dir),
        "modality": resolved_modality,
        "image_size": resolved_image_size,
        "num_classes": num_classes,
        "class_names": class_names,
        "short_class_names": short_class_names,
        "label_token_ids": label_token_ids,
        "max_length": args.max_length,
        "cua_layers": list(args.cua_layers),
        "head_cua": use_head_cua,
        "cua_block_size": args.cua_block_size,
        "lr": float(resolved_lr),
        "warmup_ratio": float(args.warmup_ratio),
        "train_noise_preset": args.train_noise_preset if use_nat else None,
        "train_noise_scale": float(args.train_noise_scale) if use_nat else 1.0,
        "train_noise_shots": (
            args.train_noise_shots if (use_nat and args.train_noise_shots > 0) else None
        ),
        "trainable_params": trainable_count,
        "best_epoch": best_epoch,
        "zero_shot_val": zero_shot_val,
        "history": history,
        "test": test_metrics,
        "checkpoint": str(ckpt_path),
    }

    if use_nat:
        model.set_classical_noise(None)
        clean_metrics, _ = evaluate(
            model, test_loader, label_token_ids, class_names, class_weights
        )
        result["test_noiseless"] = clean_metrics
        print(
            f"Test [{run_name} noiseless-eval, best epoch {best_epoch}]: "
            f"loss={clean_metrics['loss']:.4f}  acc={clean_metrics['accuracy']:.4f}  "
            f"f1={clean_metrics['f1']:.4f}  pr_auc={_fmt_metric(clean_metrics['pr_auc'])}",
            flush=True,
        )

    if mode == "cua" and args.eval_quantum:
        from layers.misc import make_noisy_sampler, make_torch_noisy_sampler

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
            f"Evaluating {args.quantum_backend} quantum backend (preset={args.quantum_noise_preset}, "
            f"scale={args.quantum_noise_scale}x, mitigated={args.quantum_readout_mitigation}, "
            f"shots={args.quantum_shots}, samples={len(q_sub)})...",
            flush=True,
        )
        # Classical reference on the exact same stratified subset
        model.set_quantum_mode(False)
        _, ref_preds = evaluate(model, q_loader, label_token_ids, class_names, class_weights)

        if args.quantum_backend == "torch":
            q_cfg = make_torch_noisy_sampler(
                preset=args.quantum_noise_preset,
                shots=args.quantum_shots,
                seed=args.seed,
                noise_scale=args.quantum_noise_scale,
                n_qubits=2,
                readout_mitigation=args.quantum_readout_mitigation,
            )
        else:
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
        q_metrics["quantum_backend"] = args.quantum_backend
        q_metrics["noise_preset"] = args.quantum_noise_preset
        q_metrics["noise_scale"] = args.quantum_noise_scale
        q_metrics["readout_mitigated"] = bool(args.quantum_readout_mitigation)
        result["test_quantum"] = q_metrics
        print(
            f"Test [cua {args.quantum_backend} ({args.quantum_noise_preset}), {dt_q:.1f}s]: "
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
        "--data-dir",
        type=Path,
        default=Path("data/raw/phishing_v2"),
        help="Path to dataset directory (splits.json manifest or parquet/csv/jsonl splits).",
    )
    parser.add_argument(
        "--modality",
        choices=["auto", "text", "vision", "multimodal"],
        default="auto",
        help="Input modality ('auto' infers from dataset manifest).",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        nargs=2,
        default=[288, 512],
        metavar=("H", "W"),
        help="Fixed resize (H, W) for vision/multimodal inputs (must be divisible by 32).",
    )
    parser.add_argument("--mode", choices=["regular", "cua", "both"], default="both")
    parser.add_argument("--cua-layers", type=int, nargs="+", default=list(DEFAULT_CUA_LAYERS))
    parser.add_argument("--head-cua", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cua-block-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=None, help="Defaults to 3e-2 for cua, 5e-3 for regular.")
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--max-ram-gb", type=float, default=12.0)
    parser.add_argument("--no-grad-checkpointing", action="store_true")
    parser.add_argument("--no-pow2-buckets", action="store_true")
    parser.add_argument("--cache-prefix", action="store_true")
    parser.add_argument("--empty-cache-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--balanced-subset", action="store_true")
    parser.add_argument("--balanced-sampling", action="store_true")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--eval-quantum", action="store_true")
    parser.add_argument(
        "--quantum-backend",
        choices=["torch", "aer"],
        default="torch",
        help="Quantum backend for --eval-quantum ('torch' density-matrix or live 'aer').",
    )
    parser.add_argument("--quantum-shots", type=int, default=2048)
    parser.add_argument("--quantum-eval-samples", type=int, default=32)
    parser.add_argument(
        "--quantum-noise-preset",
        choices=["ideal", "heron", "eagle", "nisq_heavy"],
        default="ideal",
    )
    parser.add_argument("--quantum-noise-scale", type=float, default=1.0)
    parser.add_argument("--quantum-readout-mitigation", action="store_true")
    parser.add_argument(
        "--train-noise-preset",
        choices=["ideal", "heron", "eagle", "nisq_heavy"],
        default=None,
    )
    parser.add_argument("--train-noise-scale", type=float, default=1.0)
    parser.add_argument("--train-noise-shots", type=int, default=2048)
    parser.add_argument("--run-name", type=str, default=None)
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
