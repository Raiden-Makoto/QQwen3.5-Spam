from collections.abc import Sequence
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.request import urlopen
from zipfile import ZipFile

from sklearn.model_selection import train_test_split # type: ignore
import torch # type: ignore
import torch.nn.functional as F # type: ignore
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler # type: ignore

UCI_SMS_SPAM_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
DATA_DIR = Path(__file__).parent
RAW_DIR = DATA_DIR / "raw"
RAW_FILE = RAW_DIR / "SMSSpamCollection"
DEFAULT_PROMPT_TEMPLATE = (
    "Classify the following SMS message as Ham or Spam.\n"
    "Message: {text}\n"
    "Label:"
)

_LABEL_MAP = {"ham": 0, "spam": 1}


def download_sms_spam(raw_dir: Path = RAW_DIR, force: bool = False) -> Path:
    """Download and extract the UCI SMS Spam Collection (SMSSpamCollection)."""
    raw_dir = Path(raw_dir)
    target = raw_dir / "SMSSpamCollection"
    if target.exists() and not force:
        return target

    raw_dir.mkdir(parents=True, exist_ok=True)
    with urlopen(UCI_SMS_SPAM_URL, timeout=60) as resp:
        archive_bytes = resp.read()

    with ZipFile(BytesIO(archive_bytes)) as zf:
        if "SMSSpamCollection" not in zf.namelist():
            raise FileNotFoundError(
                f"Expected 'SMSSpamCollection' in archive, found {zf.namelist()}"
            )
        target.write_bytes(zf.read("SMSSpamCollection"))
    return target


def load_sms_spam_records(
    raw_file: Path = RAW_FILE,
    deduplicate: bool = True,
    auto_download: bool = True,
) -> list[tuple[str, int]]:
    """Parse ``SMSSpamCollection`` into ``(text, label)`` tuples (0=ham, 1=spam)."""
    raw_file = Path(raw_file)
    if not raw_file.exists():
        if not auto_download:
            raise FileNotFoundError(f"Dataset file not found: {raw_file}")
        raw_file = download_sms_spam(raw_file.parent)

    records: list[tuple[str, int]] = []
    seen_texts: set[str] = set()
    for line_no, line in enumerate(raw_file.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.rstrip("\r\n")
        if not line:
            continue
        parts = line.split("\t", 1)
        if len(parts) != 2:
            raise ValueError(f"Malformed line {line_no} in {raw_file}: {line!r}")
        raw_label, text = parts
        label_key = raw_label.strip().lower()
        if label_key not in _LABEL_MAP:
            raise ValueError(f"Unknown label {raw_label!r} on line {line_no} in {raw_file}")
        if deduplicate:
            if text in seen_texts:
                continue
            seen_texts.add(text)
        records.append((text, _LABEL_MAP[label_key]))
    return records


def split_sms_spam(
    records: list[tuple[str, int]],
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[tuple[str, int]], list[tuple[str, int]], list[tuple[str, int]]]:
    """Create deterministic stratified (train, val, test) splits."""
    if not (0.0 < val_ratio < 1.0 and 0.0 < test_ratio < 1.0 and val_ratio + test_ratio < 1.0):
        raise ValueError(
            f"val_ratio ({val_ratio}) and test_ratio ({test_ratio}) must be in (0, 1) with sum < 1."
        )

    labels = [label for _, label in records]
    holdout_ratio = val_ratio + test_ratio
    train_records, holdout_records = train_test_split(
        records,
        test_size=holdout_ratio,
        stratify=labels,
        random_state=seed,
    )

    holdout_labels = [label for _, label in holdout_records]
    test_frac_of_holdout = test_ratio / holdout_ratio
    val_records, test_records = train_test_split(
        holdout_records,
        test_size=test_frac_of_holdout,
        stratify=holdout_labels,
        random_state=seed,
    )
    return train_records, val_records, test_records


def get_label_token_ids(
    tokenizer: Any,
    ham_token: str = " Ham",
    spam_token: str = " Spam",
) -> tuple[int, int]:
    """Return single-token verbalizer IDs ``(ham_token_id, spam_token_id)``."""
    ham_ids = tokenizer.encode(ham_token, add_special_tokens=False)
    spam_ids = tokenizer.encode(spam_token, add_special_tokens=False)
    if len(ham_ids) != 1:
        raise ValueError(f"Expected single token for {ham_token!r}, got {ham_ids}")
    if len(spam_ids) != 1:
        raise ValueError(f"Expected single token for {spam_token!r}, got {spam_ids}")
    return ham_ids[0], spam_ids[0]


def compute_class_weights(labels: Sequence[int]) -> torch.Tensor:
    """Compute inverse-frequency class weights ``[w_ham, w_spam]`` as float32 tensor."""
    total = len(labels)
    if total == 0:
        raise ValueError("Cannot compute class weights for empty labels.")
    n_spam = sum(1 for y in labels if y == 1)
    n_ham = total - n_spam
    if n_ham == 0 or n_spam == 0:
        raise ValueError(f"Both classes must be present, got ham={n_ham}, spam={n_spam}.")
    return torch.tensor([total / (2.0 * n_ham), total / (2.0 * n_spam)], dtype=torch.float32)


class SMSSpamDataset(Dataset):
    """PyTorch Dataset wrapping formatted SMS Spam prompts and binary labels."""

    def __init__(
        self,
        records: Sequence[tuple[str, int]],
        prompt_template: str = DEFAULT_PROMPT_TEMPLATE,
    ):
        self.texts = [text for text, _ in records]
        self.labels = [label for _, label in records]
        self.prompt_template = prompt_template

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        text = self.texts[idx]
        return {
            "prompt": self.prompt_template.format(text=text),
            "text": text,
            "label": self.labels[idx],
        }


def _next_power_of_two(n: int, min_val: int, max_val: int) -> int:
    """Return smallest power of 2 >= max(n, min_val), capped at max_val."""
    target = max(min_val, 1)
    while target < n and target < max_val:
        target <<= 1
    return min(target, max_val)


class SMSSpamCollator:
    """Dynamic-padding collator with optional power-of-2 bucket padding (e.g. {32, 64, 128})."""

    def __init__(
        self,
        tokenizer: Any,
        ham_token_id: int,
        spam_token_id: int,
        max_length: int = 256,
        padding_side: str = "left",
        pad_to_power_of_two: bool = True,
        min_bucket_len: int = 32,
    ):
        if padding_side not in ("left", "right"):
            raise ValueError(f"padding_side must be 'left' or 'right', got {padding_side!r}")
        self.tokenizer = tokenizer
        self.ham_token_id = ham_token_id
        self.spam_token_id = spam_token_id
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
        target_token_ids = torch.where(
            labels == 1,
            torch.full_like(labels, self.spam_token_id),
            torch.full_like(labels, self.ham_token_id),
        )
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
                pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
                input_ids = F.pad(input_ids, pad_spec, value=pad_id)
                attention_mask = F.pad(attention_mask, pad_spec, value=0)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "target_token_ids": target_token_ids,
        }


def _split_stats(records: Sequence[tuple[str, int]]) -> dict[str, Any]:
    n = len(records)
    n_spam = sum(1 for _, y in records if y == 1)
    n_ham = n - n_spam
    return {
        "total": n,
        "ham": n_ham,
        "spam": n_spam,
        "spam_ratio": (n_spam / n) if n else 0.0,
    }


def build_sms_spam_dataloaders(
    tokenizer: Any,
    batch_size: int = 8,
    eval_batch_size: int | None = None,
    max_length: int = 256,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    deduplicate: bool = True,
    balanced_sampling: bool = False,
    padding_side: str = "left",
    pad_to_power_of_two: bool = True,
    min_bucket_len: int = 32,
    prompt_template: str = DEFAULT_PROMPT_TEMPLATE,
    ham_token: str = " Ham",
    spam_token: str = " Spam",
    num_workers: int = 0,
    raw_file: Path = RAW_FILE,
) -> dict[str, Any]:
    """Build stratified train/val/test DataLoaders for the UCI SMS Spam dataset."""
    records = load_sms_spam_records(raw_file=raw_file, deduplicate=deduplicate)
    train_rec, val_rec, test_rec = split_sms_spam(
        records,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )
    ham_token_id, spam_token_id = get_label_token_ids(
        tokenizer,
        ham_token=ham_token,
        spam_token=spam_token,
    )

    train_ds = SMSSpamDataset(train_rec, prompt_template=prompt_template)
    val_ds = SMSSpamDataset(val_rec, prompt_template=prompt_template)
    test_ds = SMSSpamDataset(test_rec, prompt_template=prompt_template)

    class_weights = compute_class_weights(train_ds.labels)
    collator = SMSSpamCollator(
        tokenizer=tokenizer,
        ham_token_id=ham_token_id,
        spam_token_id=spam_token_id,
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
        "dataset": "sms_spam",
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
        "ham_token_id": ham_token_id,
        "spam_token_id": spam_token_id,
        "label_token_ids": [ham_token_id, spam_token_id],
        "class_names": ["ham", "spam"],
        "short_class_names": ["Ham", "Spam"],
        "num_classes": 2,
        "class_weights": class_weights,
        "stats": {
            "train": _split_stats(train_rec),
            "val": _split_stats(val_rec),
            "test": _split_stats(test_rec),
        },
    }
