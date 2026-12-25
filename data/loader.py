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

from layers.vision import VisionImagePreprocessor, format_image_placeholder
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


def _format_vision_prompt_parts(
    class_names: Sequence[str],
    label_tokens: Sequence[str],
) -> tuple[str, str]:
    options = "\n".join(
        f"{tok.strip()}: {name.replace('_', ' ').title()}"
        for tok, name in zip(label_tokens, class_names)
    )
    prefix = f"Classify the following webpage into one of the categories below:\n{options}\n"
    suffix = "\nCategory:"
    return prefix, suffix


class ManifestDataset(Dataset):
    """Dataset wrapping records loaded from a ``splits.json`` manifest (text + optional image)."""

    def __init__(
        self,
        records: Sequence[dict[str, Any]],
        prompt_template: str,
        max_chars: int = 4000,
        modality: str = "text",
    ):
        self.records = list(records)
        self.modality = modality
        self.texts = (
            ["" for _ in self.records]
            if modality == "vision"
            else [str(r["text"]) for r in self.records]
        )
        self.labels = [int(r["label"]) for r in self.records]
        self.image_paths: list[str | None] = [r.get("image_path") for r in self.records]
        self.prompt_template = prompt_template
        self.max_chars = max_chars

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if self.modality == "vision":
            item: dict[str, Any] = {
                "prompt": "",
                "text": "",
                "label": self.labels[idx],
            }
        else:
            text = self.texts[idx]
            if self.max_chars > 0 and len(text) > self.max_chars:
                text = text[: self.max_chars]
            item = {
                "prompt": self.prompt_template.format(text=text),
                "text": text,
                "label": self.labels[idx],
            }
        if self.image_paths[idx] is not None:
            item["image_path"] = self.image_paths[idx]
        return item


class ManifestCollator(MultiClassCollator):
    """MultiClassCollator supporting text, vision-only, and multimodal image+text batches."""

    def __init__(
        self,
        tokenizer: Any,
        label_token_ids: Sequence[int],
        max_length: int = 256,
        padding_side: str = "left",
        pad_to_power_of_two: bool = True,
        min_bucket_len: int = 32,
        modality: str = "text",
        image_size: tuple[int, int] | None = (288, 512),
        prompt_prefix: str | None = None,
        prompt_suffix: str = "\nCategory:",
    ):
        super().__init__(
            tokenizer=tokenizer,
            label_token_ids=label_token_ids,
            max_length=max_length,
            padding_side=padding_side,
            pad_to_power_of_two=pad_to_power_of_two,
            min_bucket_len=min_bucket_len,
        )
        if modality not in ("text", "vision", "multimodal"):
            raise ValueError(
                f"ManifestCollator modality must be 'text', 'vision', or 'multimodal', got {modality!r}."
            )
        self.modality = modality
        self.image_size = tuple(image_size) if image_size is not None else None
        self.prompt_prefix = prompt_prefix or ""
        self.prompt_suffix = prompt_suffix
        self.image_preprocessor: VisionImagePreprocessor | None = (
            VisionImagePreprocessor(image_size=self.image_size)
            if modality in ("vision", "multimodal")
            else None
        )

    def __call__(self, batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
        if self.modality == "text":
            return super().__call__(batch)

        assert self.image_preprocessor is not None
        image_paths: list[str] = []
        for item in batch:
            p = item.get("image_path")
            if p is None:
                raise ValueError(
                    f"Missing image_path for sample in modality={self.modality!r}."
                )
            image_paths.append(str(p))

        img_out = self.image_preprocessor(image_paths)
        pixel_values = img_out["pixel_values"]
        image_grid_thw = img_out["image_grid_thw"]
        num_tokens_list = self.image_preprocessor.num_merged_tokens(image_grid_thw)

        suffix_ids = self.tokenizer.encode(self.prompt_suffix, add_special_tokens=False)
        id_lists: list[list[int]] = []
        for item, n_tok in zip(batch, num_tokens_list):
            prefix_img_str = f"{self.prompt_prefix}{format_image_placeholder(n_tok)}"
            prefix_img_ids = self.tokenizer.encode(prefix_img_str, add_special_tokens=False)
            min_required = len(prefix_img_ids) + len(suffix_ids)
            text_budget = self.max_length - min_required
            if text_budget < 0:
                raise ValueError(
                    f"max_length={self.max_length} is too small for {n_tok} image tokens and prompt "
                    f"(need at least {min_required})."
                )
            if self.modality == "multimodal" and text_budget > 0 and item["text"]:
                mid_ids = self.tokenizer.encode(
                    f"\nContent: {item['text']}", add_special_tokens=False
                )[:text_budget]
            else:
                mid_ids = []
            id_lists.append(prefix_img_ids + mid_ids + suffix_ids)

        max_seq_len = max(len(ids) for ids in id_lists)
        target_len = (
            _next_power_of_two(max_seq_len, self.min_bucket_len, self.max_length)
            if self.pad_to_power_of_two
            else max_seq_len
        )
        pad_id = (
            int(self.tokenizer.pad_token_id)
            if self.tokenizer.pad_token_id is not None
            else 0
        )

        B = len(batch)
        input_ids = torch.full((B, target_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((B, target_len), dtype=torch.long)
        for b, ids in enumerate(id_lists):
            L = len(ids)
            t = torch.tensor(ids, dtype=torch.long)
            if self.padding_side == "left":
                input_ids[b, target_len - L :] = t
                attention_mask[b, target_len - L :] = 1
            else:
                input_ids[b, :L] = t
                attention_mask[b, :L] = 1

        labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
        tok_table = torch.tensor(self.label_token_ids, dtype=torch.long)
        target_token_ids = tok_table[labels]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "target_token_ids": target_token_ids,
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
        }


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
    modality: str = "auto",
    image_size: tuple[int, int] | None = (288, 512),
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
    vision_prefix, vision_suffix = _format_vision_prompt_parts(class_names, label_tokens)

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

    resolved_modality = ("multimodal" if has_images else "text") if modality == "auto" else modality
    if resolved_modality not in ("text", "vision", "multimodal"):
        raise ValueError(
            f"Unsupported modality {modality!r}. Expected 'auto', 'text', 'vision', or 'multimodal'."
        )
    if resolved_modality in ("vision", "multimodal") and not has_images:
        raise ValueError(
            f"Requested modality={resolved_modality!r} but manifest {data_dir / 'splits.json'} contains no image paths."
        )
    resolved_image_size = (
        tuple(int(v) for v in image_size)
        if (resolved_modality != "text" and image_size is not None)
        else None
    )

    train_ds = ManifestDataset(
        train_recs, prompt_template=prompt_template, max_chars=max_chars, modality=resolved_modality
    )
    val_ds = ManifestDataset(
        val_recs, prompt_template=prompt_template, max_chars=max_chars, modality=resolved_modality
    )
    test_ds = ManifestDataset(
        test_recs, prompt_template=prompt_template, max_chars=max_chars, modality=resolved_modality
    )

    class_weights = compute_multiclass_weights(train_ds.labels, num_classes=num_classes)
    collator = ManifestCollator(
        tokenizer=tokenizer,
        label_token_ids=label_token_ids,
        max_length=max_length,
        padding_side=padding_side,
        pad_to_power_of_two=pad_to_power_of_two,
        min_bucket_len=min_bucket_len,
        modality=resolved_modality,
        image_size=resolved_image_size,
        prompt_prefix=vision_prefix,
        prompt_suffix=vision_suffix,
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
        "modality": resolved_modality,
        "image_size": list(resolved_image_size) if resolved_image_size is not None else None,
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
    modality: str = "auto",
) -> dict[str, Any]:
    if modality in ("vision", "multimodal"):
        raise ValueError(
            f"Requested modality={modality!r} on tabular dataset {data_dir}, which contains no images."
        )
    if modality not in ("auto", "text"):
        raise ValueError(
            f"Unsupported modality {modality!r}. Expected 'auto', 'text', 'vision', or 'multimodal'."
        )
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
    modality: str = "auto",
    image_size: tuple[int, int] | None = (288, 512),
) -> dict[str, Any]:
    """Build train/val/test DataLoaders from any dataset directory.

    Supports:
    - ``splits.json`` manifest directories (text, vision, or multimodal screenshot+URL datasets).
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
            modality=modality,
            image_size=image_size,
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
        modality=modality,
    )
