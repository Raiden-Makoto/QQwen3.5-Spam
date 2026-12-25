"""Unified directory-driven dataset loader (``--data-dir``) for text & multimodal datasets."""

from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd  # type: ignore
import torch  # type: ignore
import torch.nn.functional as F  # type: ignore
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler  # type: ignore

from .phishing_v2 import (
    MultiClassCollator,
    MultiClassTextDataset,
    build_phishing_v2_dataloaders,
    compute_multiclass_weights,
    get_multiclass_label_token_ids,
)

_PHISHING_V2_PARQUET = "data/train-00000-of-00001.parquet"


def _make_alpha_label_tokens(num_classes: int) -> list[str]:
    if not (2 <= num_classes <= 26):
        raise ValueError(f"Expected 2..26 classes for alpha verbalizers, got {num_classes}.")
    return [f" {chr(65 + c)}" for c in range(num_classes)]


def _next_power_of_two(n: int, min_val: int, max_val: int) -> int:
    target = max(min_val, 1)
    while target < n and target < max_val:
        target <<= 1
    return min(target, max_val)


class ManifestDataset(Dataset):
    """Dataset wrapping records loaded from a ``splits.json`` manifest (text + optional image)."""

    def __init__(
        self,
        records: Sequence[dict[str, Any]],
        prompt_template: str,
        max_chars: int = 4000,
    ):
        self.records = list(records)
        self.texts = [str(r["text"]) for r in self.records]
        self.labels = [int(r["label"]) for r in self.records]
        self.image_paths: list[str | None] = [r.get("image_path") for r in self.records]
        self.prompt_template = prompt_template
        self.max_chars = max_chars

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        text = self.texts[idx]
        if self.max_chars > 0 and len(text) > self.max_chars:
            text = text[: self.max_chars]
        item: dict[str, Any] = {
            "prompt": self.prompt_template.format(text=text),
            "text": text,
            "label": self.labels[idx],
        }
        if self.image_paths[idx] is not None:
            item["image_path"] = self.image_paths[idx]
        return item


class ManifestCollator(MultiClassCollator):
    """MultiClassCollator that also forwards optional ``image_paths`` list for VLMs."""

    def __call__(self, batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
        out = super().__call__(batch)
        if any("image_path" in item for item in batch):
            out["image_paths"] = [item.get("image_path") for item in batch]
        return out


def _subsample_dicts(
    records: list[dict[str, Any]],
    max_samples: int | None,
    num_classes: int,
    balanced: bool,
    seed: int,
) -> list[dict[str, Any]]:
    if max_samples is None or max_samples <= 0 or max_samples >= len(records):
        return records
    rng = random.Random(seed)
    if balanced:
        by_cls: list[list[dict[str, Any]]] = [[] for _ in range(num_classes)]
        for r in records:
            by_cls[int(r["label"])].append(r)
        quotas = [max_samples // num_classes] * num_classes
        for c in range(max_samples - sum(quotas)):
            quotas[c] += 1
        chosen: list[dict[str, Any]] = []
        leftovers: list[dict[str, Any]] = []
        for c in range(num_classes):
            pool = list(by_cls[c])
            rng.shuffle(pool)
            take = min(quotas[c], len(pool))
            chosen.extend(pool[:take])
            leftovers.extend(pool[take:])
        if len(chosen) < max_samples and leftovers:
            rng.shuffle(leftovers)
            chosen.extend(leftovers[: max_samples - len(chosen)])
        rng.shuffle(chosen)
        return chosen

    # Stratified proportional sampling without sklearn edge-case failures on tiny caps
    by_cls = [[] for _ in range(num_classes)]
    for r in records:
        by_cls[int(r["label"])].append(r)
    chosen = []
    total = len(records)
    for c in range(num_classes):
        pool = list(by_cls[c])
        rng.shuffle(pool)
        take = max(1, round(max_samples * len(pool) / total)) if pool else 0
        chosen.extend(pool[:take])
    rng.shuffle(chosen)
    return chosen[:max_samples]


def _format_manifest_prompt_template(class_names: Sequence[str], label_tokens: Sequence[str]) -> str:
    options = "\n".join(
        f"{tok.strip()}: {name.replace('_', ' ').title()}"
        for tok, name in zip(label_tokens, class_names)
    )
    return (
        "Classify the following item into one of the categories below:\n"
        f"{options}\n"
        "Content: {text}\n"
        "Category:"
    )


def _format_manifest_text(rec: dict[str, Any]) -> str:
    if rec.get("text"):
        return str(rec["text"])
    if rec.get("content"):
        return str(rec["content"])
    parts: list[str] = []
    for key, label in (("url", "URL"), ("title", "Title"), ("page_type", "Page Type")):
        val = rec.get(key)
        if val and str(val).strip():
            parts.append(f"{label}: {str(val).strip()}")
    return "\n".join(parts) if parts else str(rec.get("file_name", ""))


def _build_manifest_dataloaders(
    data_dir: Path,
    tokenizer: Any,
    batch_size: int = 4,
    eval_batch_size: int | None = 8,
    max_length: int = 256,
    seed: int = 42,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    max_test_samples: int | None = None,
    balanced_subset: bool = False,
    balanced_sampling: bool = False,
    padding_side: str = "left",
    pad_to_power_of_two: bool = True,
    min_bucket_len: int = 32,
    max_chars: int = 4000,
    num_workers: int = 0,
) -> dict[str, Any]:
    manifest = json.loads((data_dir / "splits.json").read_text(encoding="utf-8"))
    raw_splits: dict[str, list[dict[str, Any]]] = manifest["splits"]
    meta: dict[str, Any] = manifest.get("meta", {})

    train_key = "train"
    val_key = "val" if "val" in raw_splits else "validation"
    test_key = "test"
    for k in (train_key, val_key, test_key):
        if k not in raw_splits:
            raise ValueError(f"Manifest {data_dir / 'splits.json'} missing split {k!r}.")

    # Resolve canonical class names ordered by integer label
    lbl_to_name: dict[int, str] = {}
    for sp_recs in raw_splits.values():
        for r in sp_recs:
            y = int(r["label"])
            if y not in lbl_to_name:
                lbl_to_name[y] = str(r.get("label_name", f"class_{y}"))
    num_classes = len(lbl_to_name)
    class_names = [lbl_to_name[c] for c in range(num_classes)]
    short_names = [name.replace("_", " ").title() for name in class_names]
    label_tokens = _make_alpha_label_tokens(num_classes)
    label_token_ids = get_multiclass_label_token_ids(tokenizer, label_tokens=label_tokens)
    prompt_template = _format_manifest_prompt_template(class_names, label_tokens)

    has_images = False

    def _normalize(recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        nonlocal has_images
        out: list[dict[str, Any]] = []
        for r in recs:
            item = {
                **r,
                "label": int(r["label"]),
                "text": _format_manifest_text(r),
            }
            if r.get("file_name"):
                has_images = True
                item["image_path"] = str((data_dir / str(r["file_name"])).resolve())
            elif r.get("image_path"):
                has_images = True
                p = Path(str(r["image_path"]))
                item["image_path"] = str(p if p.is_absolute() else (data_dir / p).resolve())
            out.append(item)
        return out

    train_recs = _subsample_dicts(
        _normalize(raw_splits[train_key]), max_train_samples, num_classes, balanced_subset, seed
    )
    val_recs = _subsample_dicts(
        _normalize(raw_splits[val_key]), max_val_samples, num_classes, balanced_subset, seed
    )
    test_recs = _subsample_dicts(
        _normalize(raw_splits[test_key]), max_test_samples, num_classes, balanced_subset, seed
    )

    train_ds = ManifestDataset(train_recs, prompt_template=prompt_template, max_chars=max_chars)
    val_ds = ManifestDataset(val_recs, prompt_template=prompt_template, max_chars=max_chars)
    test_ds = ManifestDataset(test_recs, prompt_template=prompt_template, max_chars=max_chars)

    class_weights = compute_multiclass_weights(train_ds.labels, num_classes=num_classes)
    collator = ManifestCollator(
        tokenizer=tokenizer,
        label_token_ids=label_token_ids,
        max_length=max_length,
        padding_side=padding_side,
        pad_to_power_of_two=pad_to_power_of_two,
        min_bucket_len=min_bucket_len,
    )

    generator = torch.Generator().manual_seed(seed)
    if balanced_sampling:
        sample_weights = [class_weights[y].item() for y in train_ds.labels]
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(train_ds),
            replacement=True,
            generator=generator,
        )
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, sampler=sampler, collate_fn=collator, num_workers=num_workers
        )
    else:
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, generator=generator, collate_fn=collator, num_workers=num_workers
        )

    ev_bs = batch_size if eval_batch_size is None else eval_batch_size
    val_loader = DataLoader(val_ds, batch_size=ev_bs, shuffle=False, collate_fn=collator, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=ev_bs, shuffle=False, collate_fn=collator, num_workers=num_workers)

    def _stats(recs: Sequence[dict[str, Any]]) -> dict[str, Any]:
        counts = Counter(int(r["label"]) for r in recs)
        n = len(recs)
        return {
            "total": n,
            "class_counts": {class_names[c]: int(counts.get(c, 0)) for c in range(num_classes)},
            "class_ratios": {class_names[c]: (counts.get(c, 0) / n if n else 0.0) for c in range(num_classes)},
        }

    return {
        "dataset": data_dir.resolve().name,
        "data_dir": str(data_dir),
        "modality": "multimodal" if has_images else "text",
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
        "label_token_ids": label_token_ids,
        "class_names": class_names,
        "short_class_names": short_names,
        "num_classes": num_classes,
        "class_weights": class_weights,
        "stats": {"train": _stats(train_recs), "val": _stats(val_recs), "test": _stats(test_recs)},
        "meta": meta,
    }


def _find_tabular_splits(data_dir: Path) -> dict[str, list[Path]] | None:
    """Locate train/val/test parquet, csv, or jsonl files inside data_dir."""
    search_dirs = [data_dir / "data", data_dir] if (data_dir / "data").is_dir() else [data_dir]
    patterns = {
        "train": ("train*.parquet", "train.csv", "train.jsonl"),
        "val": ("val*.parquet", "validation*.parquet", "val.csv", "validation.csv", "val.jsonl", "validation.jsonl"),
        "test": ("test*.parquet", "test.csv", "test.jsonl"),
    }
    for d in search_dirs:
        found: dict[str, list[Path]] = {}
        for split, pats in patterns.items():
            hits: list[Path] = []
            for pat in pats:
                hits.extend(sorted(d.glob(pat)))
            if hits:
                found[split] = hits
        if set(found.keys()) == {"train", "val", "test"}:
            return found
    return None


def _read_tabular_files(paths: Sequence[Path]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for p in paths:
        if p.suffix == ".parquet":
            frames.append(pd.read_parquet(p))
        elif p.suffix == ".csv":
            frames.append(pd.read_csv(p))
        elif p.suffix == ".jsonl":
            frames.append(pd.read_json(p, lines=True))
        else:
            raise ValueError(f"Unsupported tabular file format: {p}")
    return pd.concat(frames, ignore_index=True)


def _build_tabular_dataloaders(
    data_dir: Path,
    tokenizer: Any,
    batch_size: int = 4,
    eval_batch_size: int | None = 8,
    max_length: int = 256,
    seed: int = 42,
    deduplicate: bool = True,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    max_test_samples: int | None = None,
    balanced_subset: bool = False,
    balanced_sampling: bool = False,
    padding_side: str = "left",
    pad_to_power_of_two: bool = True,
    min_bucket_len: int = 32,
    max_chars: int = 4000,
    num_workers: int = 0,
) -> dict[str, Any]:
    # Preserve 100% bit-exact behavior & prefix-cache compatibility for phishing_v2 Parquet layout
    if (data_dir / _PHISHING_V2_PARQUET).exists() and data_dir.resolve().name == "phishing_v2":
        bundle = build_phishing_v2_dataloaders(
            tokenizer=tokenizer,
            batch_size=batch_size,
            eval_batch_size=eval_batch_size,
            max_length=max_length,
            seed=seed,
            deduplicate=deduplicate,
            max_train_samples=max_train_samples,
            max_val_samples=max_val_samples,
            max_test_samples=max_test_samples,
            balanced_subset=balanced_subset,
            balanced_sampling=balanced_sampling,
            padding_side=padding_side,
            pad_to_power_of_two=pad_to_power_of_two,
            min_bucket_len=min_bucket_len,
            max_chars=max_chars,
            num_workers=num_workers,
            raw_dir=data_dir,
        )
        bundle["dataset"] = data_dir.resolve().name
        bundle["data_dir"] = str(data_dir)
        bundle["modality"] = "text"
        return bundle

    split_files = _find_tabular_splits(data_dir)
    if split_files is None:
        raise ValueError(
            f"Could not find dataset splits in {data_dir}. "
            "Expected 'splits.json' or train/val(validation)/test files (*.parquet, *.csv, *.jsonl)."
        )

    seen: set[str] = set()
    parsed: dict[str, list[dict[str, Any]]] = {}
    all_labels: set[int] = set()
    for split in ("train", "val", "test"):
        df = _read_tabular_files(split_files[split])
        cols = set(df.columns)
        text_col = next((c for c in ("content", "text") if c in cols), None)
        label_col = next((c for c in ("label", "labels") if c in cols), None)
        if text_col is None or label_col is None:
            raise ValueError(
                f"Expected text ('content'/'text') and label ('label'/'labels') columns in "
                f"{split_files[split][0]}, found {list(df.columns)}."
            )
        recs: list[dict[str, Any]] = []
        for raw_text, raw_lbl in zip(df[text_col].tolist(), df[label_col].tolist()):
            if raw_text is None or pd.isna(raw_text) or pd.isna(raw_lbl):
                continue
            text = str(raw_text)
            key = " ".join(text.split())
            if not key:
                continue
            if deduplicate:
                if key in seen:
                    continue
                seen.add(key)
            lbl = int(raw_lbl)
            all_labels.add(lbl)
            recs.append({"text": text, "label": lbl})
        parsed[split] = recs

    num_classes = len(all_labels)
    class_names = [f"class_{c}" for c in range(num_classes)]
    label_tokens = _make_alpha_label_tokens(num_classes)
    label_token_ids = get_multiclass_label_token_ids(tokenizer, label_tokens=label_tokens)
    prompt_template = _format_manifest_prompt_template(class_names, label_tokens)

    train_recs = _subsample_dicts(parsed["train"], max_train_samples, num_classes, balanced_subset, seed)
    val_recs = _subsample_dicts(parsed["val"], max_val_samples, num_classes, balanced_subset, seed)
    test_recs = _subsample_dicts(parsed["test"], max_test_samples, num_classes, balanced_subset, seed)

    train_ds = MultiClassTextDataset([(r["text"], r["label"]) for r in train_recs], prompt_template=prompt_template, max_chars=max_chars)
    val_ds = MultiClassTextDataset([(r["text"], r["label"]) for r in val_recs], prompt_template=prompt_template, max_chars=max_chars)
    test_ds = MultiClassTextDataset([(r["text"], r["label"]) for r in test_recs], prompt_template=prompt_template, max_chars=max_chars)

    class_weights = compute_multiclass_weights(train_ds.labels, num_classes=num_classes)
    collator = MultiClassCollator(
        tokenizer=tokenizer,
        label_token_ids=label_token_ids,
        max_length=max_length,
        padding_side=padding_side,
        pad_to_power_of_two=pad_to_power_of_two,
        min_bucket_len=min_bucket_len,
    )

    generator = torch.Generator().manual_seed(seed)
    if balanced_sampling:
        sample_weights = [class_weights[y].item() for y in train_ds.labels]
        sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(train_ds), replacement=True, generator=generator)
        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, collate_fn=collator, num_workers=num_workers)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=generator, collate_fn=collator, num_workers=num_workers)

    ev_bs = batch_size if eval_batch_size is None else eval_batch_size
    val_loader = DataLoader(val_ds, batch_size=ev_bs, shuffle=False, collate_fn=collator, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=ev_bs, shuffle=False, collate_fn=collator, num_workers=num_workers)

    return {
        "dataset": data_dir.resolve().name,
        "data_dir": str(data_dir),
        "modality": "text",
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
        "label_token_ids": label_token_ids,
        "class_names": class_names,
        "short_class_names": [c.replace("_", " ").title() for c in class_names],
        "num_classes": num_classes,
        "class_weights": class_weights,
        "stats": {
            sp: {"total": len(recs)}
            for sp, recs in (("train", train_recs), ("val", val_recs), ("test", test_recs))
        },
    }


def build_dataloaders_from_dir(
    data_dir: str | Path,
    tokenizer: Any,
    batch_size: int = 4,
    eval_batch_size: int | None = 8,
    max_length: int = 256,
    seed: int = 42,
    deduplicate: bool = True,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    max_test_samples: int | None = None,
    balanced_subset: bool = False,
    balanced_sampling: bool = False,
    padding_side: str = "left",
    pad_to_power_of_two: bool = True,
    min_bucket_len: int = 32,
    max_chars: int = 4000,
    num_workers: int = 0,
) -> dict[str, Any]:
    """Build train/val/test DataLoaders from any dataset directory.

    Supports:
    - ``splits.json`` manifest directories (text or multimodal screenshot+URL datasets).
    - Parquet/CSV/JSONL split directories (``train`` / ``val|validation`` / ``test``).
    """
    resolved = Path(data_dir)
    if not resolved.exists() or not resolved.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {resolved}")

    if (resolved / "splits.json").exists():
        return _build_manifest_dataloaders(
            data_dir=resolved,
            tokenizer=tokenizer,
            batch_size=batch_size,
            eval_batch_size=eval_batch_size,
            max_length=max_length,
            seed=seed,
            max_train_samples=max_train_samples,
            max_val_samples=max_val_samples,
            max_test_samples=max_test_samples,
            balanced_subset=balanced_subset,
            balanced_sampling=balanced_sampling,
            padding_side=padding_side,
            pad_to_power_of_two=pad_to_power_of_two,
            min_bucket_len=min_bucket_len,
            max_chars=max_chars,
            num_workers=num_workers,
        )

    return _build_tabular_dataloaders(
        data_dir=resolved,
        tokenizer=tokenizer,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        max_length=max_length,
        seed=seed,
        deduplicate=deduplicate,
        max_train_samples=max_train_samples,
        max_val_samples=max_val_samples,
        max_test_samples=max_test_samples,
        balanced_subset=balanced_subset,
        balanced_sampling=balanced_sampling,
        padding_side=padding_side,
        pad_to_power_of_two=pad_to_power_of_two,
        min_bucket_len=min_bucket_len,
        max_chars=max_chars,
        num_workers=num_workers,
    )
