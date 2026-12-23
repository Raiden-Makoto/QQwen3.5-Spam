"""4-class phishing email & URL detection dataset (cybersectony/PhishingEmailDetectionv2.0)."""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd  # type: ignore
from huggingface_hub import hf_hub_download  # type: ignore
from sklearn.model_selection import train_test_split  # type: ignore
import torch  # type: ignore
import torch.nn.functional as F  # type: ignore
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler  # type: ignore

HF_DATASET_ID = "cybersectony/PhishingEmailDetectionv2.0"
DATA_DIR = Path(__file__).parent
RAW_DIR = DATA_DIR / "raw" / "phishing_v2"

_SPLIT_FILES: dict[str, str] = {
    "train": "data/train-00000-of-00001.parquet",
    "validation": "data/validation-00000-of-00001.parquet",
    "test": "data/test-00000-of-00001.parquet",
}

PHISHING_V2_CLASS_NAMES: tuple[str, ...] = (
    "legitimate_email",
    "phishing_email",
    "legitimate_url",
    "phishing_url",
)
PHISHING_V2_SHORT_NAMES: tuple[str, ...] = (
    "Legit Email",
    "Phish Email",
    "Legit URL",
    "Phish URL",
)
PHISHING_V2_LABEL_TOKENS: tuple[str, ...] = (" A", " B", " C", " D")

PHISHING_V2_PROMPT_TEMPLATE = (
    "Classify the following content into one of four categories:\n"
    "A: Legitimate Email\n"
    "B: Phishing Email\n"
    "C: Legitimate URL\n"
    "D: Phishing URL\n"
    "Content: {text}\n"
    "Category:"
)


def download_phishing_v2(
    raw_dir: Path = RAW_DIR,
    force: bool = False,
) -> dict[str, Path]:
    """Download the Parquet splits for cybersectony/PhishingEmailDetectionv2.0."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for split, rel_file in _SPLIT_FILES.items():
        local_target = raw_dir / rel_file
        if local_target.exists() and not force:
            paths[split] = local_target
            continue
        downloaded = hf_hub_download(
            repo_id=HF_DATASET_ID,
            filename=rel_file,
            repo_type="dataset",
            local_dir=str(raw_dir),
            force_download=force,
        )
        paths[split] = Path(downloaded)
    return paths


def _resolve_columns(columns: Sequence[str]) -> tuple[str, str]:
    col_set = set(columns)
    text_col = "content" if "content" in col_set else None
    label_col = "label" if "label" in col_set else ("labels" if "labels" in col_set else None)
    if text_col is None or label_col is None:
        raise ValueError(
            f"Expected 'content' and 'label'/'labels' columns, found {list(columns)}"
        )
    return text_col, label_col


def load_phishing_v2_splits(
    raw_dir: Path = RAW_DIR,
    deduplicate: bool = True,
    auto_download: bool = True,
) -> tuple[dict[str, list[tuple[str, int]]], dict[str, Any]]:
    """Load Parquet splits with zero-leakage cross-split deduplication (train -> val -> test)."""
    raw_dir = Path(raw_dir)
    paths: dict[str, Path] = {}
    for split, rel_file in _SPLIT_FILES.items():
        p = raw_dir / rel_file
        if not p.exists():
            if not auto_download:
                raise FileNotFoundError(f"Dataset split not found: {p}")
            paths = download_phishing_v2(raw_dir=raw_dir)
            break
        paths[split] = p

    num_classes = len(PHISHING_V2_CLASS_NAMES)
    seen_keys: set[str] = set()
    splits: dict[str, list[tuple[str, int]]] = {}
    audit: dict[str, Any] = {"deduplicate": deduplicate, "splits": {}}

    for split in ("train", "validation", "test"):
        df = pd.read_parquet(paths[split])
        text_col, label_col = _resolve_columns(df.columns.tolist())

        raw_count = len(df)
        dropped_invalid = 0
        dropped_dup = 0
        records: list[tuple[str, int]] = []

        for raw_text, raw_label in zip(df[text_col].tolist(), df[label_col].tolist()):
            if raw_text is None or pd.isna(raw_text) or pd.isna(raw_label):
                dropped_invalid += 1
                continue
            text = str(raw_text)
            norm_key = " ".join(text.split())
            if not norm_key:
                dropped_invalid += 1
                continue
            try:
                label = int(raw_label)
            except (TypeError, ValueError):
                dropped_invalid += 1
                continue
            if not (0 <= label < num_classes):
                dropped_invalid += 1
                continue
            if deduplicate:
                if norm_key in seen_keys:
                    dropped_dup += 1
                    continue
                seen_keys.add(norm_key)
            records.append((text, label))

        counts = Counter(y for _, y in records)
        splits[split] = records
        audit["splits"][split] = {
            "raw_count": raw_count,
            "kept_count": len(records),
            "dropped_invalid": dropped_invalid,
            "dropped_duplicate_or_overlap": dropped_dup,
            "class_counts": {
                PHISHING_V2_CLASS_NAMES[c]: int(counts.get(c, 0))
                for c in range(num_classes)
            },
            "columns": list(df.columns),
            "resolved_text_col": text_col,
            "resolved_label_col": label_col,
        }

    return splits, audit


def get_multiclass_label_token_ids(
    tokenizer: Any,
    label_tokens: Sequence[str] = PHISHING_V2_LABEL_TOKENS,
) -> list[int]:
    """Return verified single-token IDs for each class verbalizer."""
    ids: list[int] = []
    for tok in label_tokens:
        enc = tokenizer.encode(tok, add_special_tokens=False)
        if len(enc) != 1:
            raise ValueError(f"Expected single token for label verbalizer {tok!r}, got {enc}")
        ids.append(int(enc[0]))
    return ids


def compute_multiclass_weights(
    labels: Sequence[int],
    num_classes: int = 4,
) -> torch.Tensor:
    """Compute inverse-frequency float32 class weights of shape (num_classes,)."""
    total = len(labels)
    if total == 0:
        raise ValueError("Cannot compute class weights for empty labels.")
    counts = Counter(labels)
    weights: list[float] = []
    for c in range(num_classes):
        n_c = counts.get(c, 0)
        if n_c == 0:
            raise ValueError(f"Class {c} is missing from training labels: {dict(counts)}")
        weights.append(total / (float(num_classes) * float(n_c)))
    return torch.tensor(weights, dtype=torch.float32)


def subsample_records(
    records: list[tuple[str, int]],
    max_samples: int | None,
    num_classes: int = 4,
    balanced: bool = False,
    seed: int = 42,
) -> list[tuple[str, int]]:
    """Deterministically subsample records via balanced per-class or stratified sampling."""
    if max_samples is None or max_samples <= 0 or max_samples >= len(records):
        return records

    if balanced:
        rng = random.Random(seed)
        by_class: list[list[tuple[str, int]]] = [[] for _ in range(num_classes)]
        for rec in records:
            by_class[rec[1]].append(rec)

        quotas = [max_samples // num_classes] * num_classes
        rem = max_samples - sum(quotas)
        for c in range(rem):
            quotas[c] += 1

        chosen: list[tuple[str, int]] = []
        leftovers: list[tuple[str, int]] = []
        for c in range(num_classes):
            pool = list(by_class[c])
            rng.shuffle(pool)
            take = min(quotas[c], len(pool))
            chosen.extend(pool[:take])
            leftovers.extend(pool[take:])

        if len(chosen) < max_samples and leftovers:
            rng.shuffle(leftovers)
            chosen.extend(leftovers[: max_samples - len(chosen)])

        rng.shuffle(chosen)
        return chosen

    labels = [y for _, y in records]
    chosen, _ = train_test_split(
        records,
        train_size=max_samples,
        stratify=labels,
        random_state=seed,
    )
    return chosen


def _next_power_of_two(n: int, min_val: int, max_val: int) -> int:
    target = max(min_val, 1)
    while target < n and target < max_val:
        target <<= 1
    return min(target, max_val)


class MultiClassTextDataset(Dataset):
    """PyTorch Dataset wrapping formatted multi-class classification prompts."""

    def __init__(
        self,
        records: Sequence[tuple[str, int]],
        prompt_template: str = PHISHING_V2_PROMPT_TEMPLATE,
        max_chars: int = 4000,
    ):
        self.texts = [text for text, _ in records]
        self.labels = [label for _, label in records]
        self.prompt_template = prompt_template
        self.max_chars = max_chars

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        text = self.texts[idx]
        if self.max_chars > 0 and len(text) > self.max_chars:
            text = text[: self.max_chars]
        return {
            "prompt": self.prompt_template.format(text=text),
            "text": text,
            "label": self.labels[idx],
        }


class MultiClassCollator:
    """Dynamic left/right padding collator with optional power-of-2 bucket padding."""

    def __init__(
        self,
        tokenizer: Any,
        label_token_ids: Sequence[int],
        max_length: int = 256,
        padding_side: str = "left",
        pad_to_power_of_two: bool = True,
        min_bucket_len: int = 32,
    ):
        if padding_side not in ("left", "right"):
            raise ValueError(f"padding_side must be 'left' or 'right', got {padding_side!r}")
        self.tokenizer = tokenizer
        self.label_token_ids = list(label_token_ids)
        self.max_length = max_length
        self.padding_side = padding_side
        self.pad_to_power_of_two = pad_to_power_of_two
        self.min_bucket_len = min_bucket_len
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def __call__(self, batch: Sequence[dict[str, Any]]) -> dict[str, torch.Tensor]:
        self.tokenizer.padding_side = self.padding_side
        prompts = [item["prompt"] for item in batch]
        labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
        tok_table = torch.tensor(self.label_token_ids, dtype=torch.long)
        target_token_ids = tok_table[labels]

        enc = self.tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"]
        attention_mask = enc["attention_mask"]

        if self.pad_to_power_of_two:
            cur_len = input_ids.shape[1]
            target_len = _next_power_of_two(cur_len, self.min_bucket_len, self.max_length)
            if target_len > cur_len:
                pad_len = target_len - cur_len
                pad_spec = (pad_len, 0) if self.padding_side == "left" else (0, pad_len)
                pad_id = (
                    self.tokenizer.pad_token_id
                    if self.tokenizer.pad_token_id is not None
                    else 0
                )
                input_ids = F.pad(input_ids, pad_spec, value=pad_id)
                attention_mask = F.pad(attention_mask, pad_spec, value=0)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "target_token_ids": target_token_ids,
        }


def _split_stats(records: Sequence[tuple[str, int]], num_classes: int = 4) -> dict[str, Any]:
    n = len(records)
    counts = Counter(y for _, y in records)
    return {
        "total": n,
        "class_counts": {
            PHISHING_V2_CLASS_NAMES[c]: int(counts.get(c, 0))
            for c in range(num_classes)
        },
        "class_ratios": {
            PHISHING_V2_CLASS_NAMES[c]: (counts.get(c, 0) / n if n else 0.0)
            for c in range(num_classes)
        },
    }


def build_phishing_v2_dataloaders(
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
    prompt_template: str = PHISHING_V2_PROMPT_TEMPLATE,
    label_tokens: Sequence[str] = PHISHING_V2_LABEL_TOKENS,
    num_workers: int = 0,
    raw_dir: Path = RAW_DIR,
) -> dict[str, Any]:
    """Build train/val/test DataLoaders for the 4-class PhishingEmailDetectionv2.0 corpus."""
    splits, audit = load_phishing_v2_splits(raw_dir=raw_dir, deduplicate=deduplicate)
    num_classes = len(PHISHING_V2_CLASS_NAMES)

    train_rec = subsample_records(
        splits["train"], max_train_samples, num_classes=num_classes, balanced=balanced_subset, seed=seed
    )
    val_rec = subsample_records(
        splits["validation"], max_val_samples, num_classes=num_classes, balanced=balanced_subset, seed=seed
    )
    test_rec = subsample_records(
        splits["test"], max_test_samples, num_classes=num_classes, balanced=balanced_subset, seed=seed
    )

    label_token_ids = get_multiclass_label_token_ids(tokenizer, label_tokens=label_tokens)

    train_ds = MultiClassTextDataset(train_rec, prompt_template=prompt_template, max_chars=max_chars)
    val_ds = MultiClassTextDataset(val_rec, prompt_template=prompt_template, max_chars=max_chars)
    test_ds = MultiClassTextDataset(test_rec, prompt_template=prompt_template, max_chars=max_chars)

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
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(train_ds),
            replacement=True,
            generator=generator,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            sampler=sampler,
            collate_fn=collator,
            num_workers=num_workers,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            generator=generator,
            collate_fn=collator,
            num_workers=num_workers,
        )

    ev_bs = batch_size if eval_batch_size is None else eval_batch_size
    val_loader = DataLoader(
        val_ds,
        batch_size=ev_bs,
        shuffle=False,
        collate_fn=collator,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=ev_bs,
        shuffle=False,
        collate_fn=collator,
        num_workers=num_workers,
    )

    return {
        "dataset": "phishing_v2",
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
        "label_token_ids": label_token_ids,
        "class_names": list(PHISHING_V2_CLASS_NAMES),
        "short_class_names": list(PHISHING_V2_SHORT_NAMES),
        "num_classes": num_classes,
        "class_weights": class_weights,
        "stats": {
            "train": _split_stats(train_rec, num_classes=num_classes),
            "val": _split_stats(val_rec, num_classes=num_classes),
            "test": _split_stats(test_rec, num_classes=num_classes),
        },
        "audit": audit,
    }
