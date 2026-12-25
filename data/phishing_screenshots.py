"""Curated, stratified, site-grouped downloader for shresthsamyak/phishing-website-screenshots."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd  # type: ignore
from huggingface_hub import hf_hub_download  # type: ignore
from PIL import Image  # type: ignore

HF_SCREENSHOT_DATASET_ID = "shresthsamyak/phishing-website-screenshots"
DATA_DIR = Path(__file__).parent
RAW_DIR = DATA_DIR / "raw" / "phishing_screenshots"
MANIFEST_PATH = RAW_DIR / "splits.json"
SCREENSHOT_CLASS_NAMES: tuple[str, ...] = ("legitimate", "phishing")
SCREENSHOT_SHORT_NAMES: tuple[str, ...] = ("Legit", "Phish")


def _clean_str(val: Any) -> str:
    if val is None or pd.isna(val):
        return ""
    return str(val).strip()


def curate_metadata(
    metadata_csv: Path,
    neg_ratio: float = 5.0,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter, deduplicate, drop cross-class collisions, and optionally balance legitimate sites."""
    df = pd.read_csv(metadata_csv)
    raw_counts = {int(k): int(v) for k, v in df["label"].value_counts().to_dict().items()}

    has_url = df["url"].notna() & (df["url"].astype(str).str.strip() != "")
    has_hash = df["image_hash"].notna() & (df["image_hash"].astype(str).str.strip() != "")
    clean_mask = (
        has_url
        & has_hash
        & (df["is_blank"].astype(str).str.lower() != "true")
        & (df["is_error_page"].astype(str).str.lower() != "true")
        & (df["is_captcha"].astype(str).str.lower() != "true")
    )
    df_clean = df[clean_mask].copy()
    filtered_counts = {
        int(k): int(v) for k, v in df_clean["label"].value_counts().to_dict().items()
    }

    # Drop any image_hash appearing in both legitimate and phishing classes
    h0 = set(df_clean.loc[df_clean["label"] == 0, "image_hash"].astype(str))
    h1 = set(df_clean.loc[df_clean["label"] == 1, "image_hash"].astype(str))
    colliding_hashes = h0 & h1
    df_no_collision = df_clean[~df_clean["image_hash"].astype(str).isin(colliding_hashes)].copy()

    # Deduplicate within class by image_hash
    before_dedup = len(df_no_collision)
    df_dedup = df_no_collision.drop_duplicates(subset=["image_hash"], keep="first").copy()
    within_class_dups_dropped = before_dedup - len(df_dedup)

    # Canonical site group key so multi-page captures never span train/val/test
    def _site_group(row: pd.Series) -> str:
        bn = _clean_str(row.get("brand_normalized"))
        if bn:
            return bn.lower()
        return _clean_str(row["file_name"]).split("/")[1].lower()

    df_dedup["site_group"] = df_dedup.apply(_site_group, axis=1)

    phish_df = df_dedup[df_dedup["label"] == 1].copy()
    legit_df = df_dedup[df_dedup["label"] == 0].copy()

    if neg_ratio > 0:
        # Prefer 1 screenshot per unique legitimate site for maximum visual diversity
        rng = random.Random(seed)
        legit_one_per_site = legit_df.drop_duplicates(subset=["site_group"], keep="first")
        target_legit = min(round(len(phish_df) * neg_ratio), len(legit_one_per_site))
        legit_idxs = list(legit_one_per_site.index)
        rng.shuffle(legit_idxs)
        selected_legit = legit_one_per_site.loc[legit_idxs[:target_legit]].copy()
    else:
        selected_legit = legit_df.copy()

    selected_df = pd.concat([selected_legit, phish_df], ignore_index=True)

    records: list[dict[str, Any]] = []
    for _, row in selected_df.iterrows():
        records.append(
            {
                "file_name": _clean_str(row["file_name"]),
                "label": int(row["label"]),
                "label_name": SCREENSHOT_CLASS_NAMES[int(row["label"])],
                "url": _clean_str(row.get("url")),
                "final_url": _clean_str(row.get("final_url")),
                "brand": _clean_str(row.get("brand")),
                "site_group": _clean_str(row["site_group"]),
                "page_type": _clean_str(row.get("page_type")),
                "title": _clean_str(row.get("title")),
                "image_hash": _clean_str(row.get("image_hash")),
                "file_size_bytes": (
                    int(row["file_size_bytes"]) if pd.notna(row.get("file_size_bytes")) else 0
                ),
            }
        )

    est_mb = sum(r["file_size_bytes"] for r in records) / (1024**2)
    audit: dict[str, Any] = {
        "raw_counts": raw_counts,
        "filtered_clean_with_url_counts": filtered_counts,
        "colliding_hashes_dropped": len(colliding_hashes),
        "within_class_dups_dropped": within_class_dups_dropped,
        "unique_legit_available": int(len(legit_df)),
        "unique_legit_sites_available": int(legit_df["site_group"].nunique()),
        "unique_phish_available": int(len(phish_df)),
        "unique_phish_sites_available": int(phish_df["site_group"].nunique()),
        "selected_legit": int(len(selected_legit)),
        "selected_phish": int(len(phish_df)),
        "selected_total": len(records),
        "neg_ratio_requested": float(neg_ratio),
        "estimated_mb": round(est_mb, 1),
    }
    return records, audit


def stratified_group_split(
    records: list[dict[str, Any]],
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Split independently per class by site_group for exact stratification & zero leakage."""
    if not (0.0 < val_ratio < 1.0 and 0.0 < test_ratio < 1.0 and val_ratio + test_ratio < 1.0):
        raise ValueError(
            f"val_ratio ({val_ratio}) and test_ratio ({test_ratio}) must be in (0, 1) with sum < 1."
        )

    rng = random.Random(seed)
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    train_ratio = 1.0 - val_ratio - test_ratio

    for lbl in (0, 1):
        cls_recs = [r for r in records if r["label"] == lbl]
        by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in cls_recs:
            by_group[r["site_group"]].append(r)

        groups = sorted(by_group.keys())
        rng.shuffle(groups)
        # Largest groups assigned first for tight target matching
        groups.sort(key=lambda g: len(by_group[g]), reverse=True)

        targets = {
            "train": len(cls_recs) * train_ratio,
            "val": len(cls_recs) * val_ratio,
            "test": len(cls_recs) * test_ratio,
        }
        counts = {"train": 0, "val": 0, "test": 0}

        # Shuffle tie order slightly across equal-sized groups using a deterministic key
        tie_order = {g: rng.random() for g in groups}
        groups.sort(key=lambda g: (len(by_group[g]), tie_order[g]), reverse=True)

        for g in groups:
            g_size = len(by_group[g])
            # Pick the split with the largest relative deficit below its target
            best_split = max(
                ("train", "val", "test"),
                key=lambda s: (targets[s] - counts[s]) / max(targets[s], 1.0),
            )
            splits[best_split].extend(by_group[g])
            counts[best_split] += g_size

    for sp in ("train", "val", "test"):
        rng.shuffle(splits[sp])

    # Strict zero-leakage assertions
    for sp_a, sp_b in (("train", "val"), ("train", "test"), ("val", "test")):
        fn_ov = {r["file_name"] for r in splits[sp_a]} & {r["file_name"] for r in splits[sp_b]}
        hash_ov = {r["image_hash"] for r in splits[sp_a]} & {r["image_hash"] for r in splits[sp_b]}
        if fn_ov or hash_ov:
            raise AssertionError(
                f"Leakage between {sp_a} and {sp_b}: files={len(fn_ov)}, hashes={len(hash_ov)}"
            )
        for lbl in (0, 1):
            g_a = {r["site_group"] for r in splits[sp_a] if r["label"] == lbl}
            g_b = {r["site_group"] for r in splits[sp_b] if r["label"] == lbl}
            g_ov = g_a & g_b
            if g_ov:
                raise AssertionError(
                    f"Site group leakage (label={lbl}) between {sp_a} and {sp_b}: {len(g_ov)}"
                )

    return splits


def _verify_png(path: Path) -> bool:
    try:
        if not path.exists() or path.stat().st_size == 0:
            return False
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


def _download_one_png(
    rel_name: str,
    raw_dir: Path,
    force: bool = False,
    max_retries: int = 5,
) -> tuple[str, bool, str]:
    target = raw_dir / rel_name
    if not force and _verify_png(target):
        return rel_name, True, "cached"

    delay = 1.5
    last_err = ""
    for attempt in range(1, max_retries + 1):
        try:
            hf_hub_download(
                repo_id=HF_SCREENSHOT_DATASET_ID,
                filename=rel_name,
                repo_type="dataset",
                local_dir=str(raw_dir),
                force_download=(force and attempt == 1),
            )
            if _verify_png(target):
                return rel_name, True, "downloaded"
            last_err = "corrupted_png"
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
        if attempt < max_retries:
            time.sleep(delay)
            delay = min(delay * 2.0, 20.0)
    return rel_name, False, last_err


def _compute_split_summary(splits: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for sp, recs in splits.items():
        n = len(recs)
        n_phish = sum(1 for r in recs if r["label"] == 1)
        n_legit = n - n_phish
        summary[sp] = {
            "total": n,
            "legitimate": n_legit,
            "phishing": n_phish,
            "phishing_ratio": round((n_phish / n) if n else 0.0, 4),
            "unique_legit_sites": len({r["site_group"] for r in recs if r["label"] == 0}),
            "unique_phish_sites": len({r["site_group"] for r in recs if r["label"] == 1}),
        }
    return summary


def download_phishing_screenshots(
    raw_dir: Path = RAW_DIR,
    neg_ratio: float = 5.0,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    max_workers: int = 8,
    force: bool = False,
) -> Path:
    """Download curated phishing website screenshots and write stratified splits.json."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    meta_csv = Path(
        hf_hub_download(
            repo_id=HF_SCREENSHOT_DATASET_ID,
            filename="metadata.csv",
            repo_type="dataset",
            local_dir=str(raw_dir),
            force_download=force,
        )
    )

    records, audit = curate_metadata(meta_csv, neg_ratio=neg_ratio, seed=seed)
    splits = stratified_group_split(records, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed)
    initial_summary = _compute_split_summary(splits)
    print(
        f"Curated {audit['selected_total']} screenshots (~{audit['estimated_mb']:.1f} MB): "
        f"legit={audit['selected_legit']}, phish={audit['selected_phish']}",
        flush=True,
    )
    print(f"Target splits: {json.dumps(initial_summary)}", flush=True)

    all_files = [r["file_name"] for sp in ("train", "val", "test") for r in splits[sp]]
    failed: dict[str, str] = {}
    t0 = time.perf_counter()
    done = 0
    downloaded_count = 0
    cached_count = 0
    total_bytes = 0

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {
            pool.submit(_download_one_png, fn, raw_dir, force): fn
            for fn in all_files
        }
        for fut in as_completed(futs):
            fn, ok, status = fut.result()
            done += 1
            if ok:
                if status == "downloaded":
                    downloaded_count += 1
                else:
                    cached_count += 1
                p = raw_dir / fn
                if p.exists():
                    total_bytes += p.stat().st_size
            else:
                failed[fn] = status

            if done % 200 == 0 or done == len(all_files):
                dt = time.perf_counter() - t0
                mb = total_bytes / (1024**2)
                print(
                    f"  [{done:4d}/{len(all_files)}] downloaded={downloaded_count} "
                    f"cached={cached_count} failed={len(failed)} | {mb:.1f} MB | {dt:.1f}s",
                    flush=True,
                )

    if failed:
        print(f"Dropping {len(failed)} failed/corrupted images from splits.", flush=True)
        for fn, reason in list(failed.items())[:10]:
            print(f"  FAILED: {fn} -> {reason}", flush=True)
        for sp in ("train", "val", "test"):
            splits[sp] = [r for r in splits[sp] if r["file_name"] not in failed]

    # Clean HuggingFace local_dir metadata cache once downloads complete
    hf_cache_dir = raw_dir / ".cache"
    if hf_cache_dir.exists():
        shutil.rmtree(hf_cache_dir, ignore_errors=True)

    final_summary = _compute_split_summary(splits)
    manifest: dict[str, Any] = {
        "meta": {
            "dataset_id": HF_SCREENSHOT_DATASET_ID,
            "neg_ratio": float(neg_ratio),
            "val_ratio": float(val_ratio),
            "test_ratio": float(test_ratio),
            "seed": int(seed),
            "audit": audit,
            "failed_count": len(failed),
            "failed_files": failed,
            "downloaded_mb": round(total_bytes / (1024**2), 1),
            "splits": final_summary,
        },
        "splits": splits,
    }

    manifest_path = raw_dir / "splits.json"
    tmp_path = raw_dir / "splits.json.tmp"
    tmp_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp_path.replace(manifest_path)

    print(f"Saved manifest -> {manifest_path}", flush=True)
    print(f"Final splits: {json.dumps(final_summary, indent=2)}", flush=True)
    return manifest_path


def load_phishing_screenshot_splits(
    manifest_path: Path = MANIFEST_PATH,
    verify_exists: bool = True,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Load stratified site-grouped splits.json with resolved local image paths."""
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}. Run `python -m data.phishing_screenshots` first."
        )
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw_dir = manifest_path.parent
    splits: dict[str, list[dict[str, Any]]] = {}
    for sp, recs in data["splits"].items():
        resolved: list[dict[str, Any]] = []
        for r in recs:
            img_path = raw_dir / r["file_name"]
            if verify_exists and not img_path.exists():
                raise FileNotFoundError(f"Missing screenshot image: {img_path}")
            resolved.append({**r, "image_path": str(img_path)})
        splits[sp] = resolved
    return splits, data["meta"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download & stratify shresthsamyak/phishing-website-screenshots."
    )
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--neg-ratio", type=float, default=5.0)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    download_phishing_screenshots(
        raw_dir=args.raw_dir,
        neg_ratio=args.neg_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        max_workers=args.max_workers,
        force=args.force,
    )


if __name__ == "__main__":
    main()
