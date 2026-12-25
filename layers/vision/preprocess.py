"""Pure-PIL / PyTorch image preprocessor matching Qwen3.5's preprocessor_config.json."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np  # type: ignore
from PIL import Image  # type: ignore
import torch  # type: ignore

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CONFIG_PATH = PROJECT_ROOT / "qwen35-config.json"

_DEFAULT_CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
_DEFAULT_VISION_CONFIG = _DEFAULT_CONFIG["vision_config"]


def smart_resize(
    height: int,
    width: int,
    factor: int = 32,
    min_pixels: int = 65536,
    max_pixels: int = 16777216,
) -> tuple[int, int]:
    """Rescale (height, width) to preserve aspect ratio within pixel bounds.

    Matches HF ``Qwen2VLImageProcessor.smart_resize``:
    1. Both dimensions are divisible by ``factor`` (``patch_size * merge_size``).
    2. Total pixels stay within ``[min_pixels, max_pixels]``.
    3. Aspect ratio is maintained as closely as possible (guarded at <= 200).
    """
    if min(height, width) <= 0:
        raise ValueError(f"Image dimensions must be positive, got ({height}, {width}).")
    if max(height, width) / min(height, width) > 200:
        raise ValueError(
            f"Absolute aspect ratio must be <= 200, got {max(height, width) / min(height, width):.2f}."
        )
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def format_image_placeholder(num_tokens: int) -> str:
    """Return Qwen3.5's multimodal placeholder string for one image."""
    if num_tokens <= 0:
        raise ValueError(f"num_tokens must be positive, got {num_tokens}.")
    return "<|vision_start|>" + ("<|image_pad|>" * num_tokens) + "<|vision_end|>"


class VisionImagePreprocessor:
    """Torchvision-free image preprocessor matching Qwen3.5-2B-Base.

    Defaults match ``qwen35-config.json`` and ``preprocessor_config.json``:
    - ``patch_size = 16``
    - ``temporal_patch_size = 2``
    - ``merge_size = 2``
    - ``image_mean = (0.5, 0.5, 0.5)``
    - ``image_std = (0.5, 0.5, 0.5)``
    - ``min_pixels = 65536``, ``max_pixels = 16777216``
    """

    def __init__(
        self,
        patch_size: int = _DEFAULT_VISION_CONFIG["patch_size"],
        temporal_patch_size: int = _DEFAULT_VISION_CONFIG["temporal_patch_size"],
        merge_size: int = _DEFAULT_VISION_CONFIG["spatial_merge_size"],
        image_mean: Sequence[float] = (0.5, 0.5, 0.5),
        image_std: Sequence[float] = (0.5, 0.5, 0.5),
        min_pixels: int = 65536,
        max_pixels: int = 16777216,
        image_size: tuple[int, int] | None = None,
    ):
        self.patch_size = int(patch_size)
        self.temporal_patch_size = int(temporal_patch_size)
        self.merge_size = int(merge_size)
        self.factor = self.patch_size * self.merge_size
        self.image_mean = tuple(float(v) for v in image_mean)
        self.image_std = tuple(float(v) for v in image_std)
        self._mean = torch.tensor(self.image_mean, dtype=torch.float32).view(1, 3, 1, 1)
        self._std = torch.tensor(self.image_std, dtype=torch.float32).view(1, 3, 1, 1)
        self.min_pixels = int(min_pixels)
        self.max_pixels = int(max_pixels)

        if image_size is not None:
            h, w = int(image_size[0]), int(image_size[1])
            if h <= 0 or w <= 0 or h % self.factor != 0 or w % self.factor != 0:
                raise ValueError(
                    f"image_size ({h}, {w}) must be positive and divisible by factor={self.factor}."
                )
            self.image_size: tuple[int, int] | None = (h, w)
        else:
            self.image_size = None

    def num_merged_tokens(self, image_grid_thw: torch.Tensor) -> list[int]:
        """Return the number of post-merger visual tokens for each image."""
        merge_area = self.merge_size * self.merge_size
        return (image_grid_thw.prod(dim=-1) // merge_area).tolist()

    def _load_rgb_image(self, image: str | Path | Image.Image) -> Image.Image:
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        with Image.open(image) as img:
            return img.convert("RGB")

    def _patchify_single(self, image: Image.Image) -> tuple[torch.Tensor, list[int]]:
        orig_w, orig_h = image.size
        if self.image_size is not None:
            target_h, target_w = self.image_size
        else:
            target_h, target_w = smart_resize(
                orig_h,
                orig_w,
                factor=self.factor,
                min_pixels=self.min_pixels,
                max_pixels=self.max_pixels,
            )

        if (orig_w, orig_h) != (target_w, target_h):
            image = image.resize((target_w, target_h), resample=Image.Resampling.BICUBIC)

        arr = np.asarray(image, dtype=np.float32)
        tensor = torch.from_numpy(arr.copy()).permute(2, 0, 1).unsqueeze(0) / 255.0
        tensor = (tensor - self._mean) / self._std

        _, c, h, w = tensor.shape
        grid_h = h // self.patch_size
        grid_w = w // self.patch_size
        m = self.merge_size
        p = self.patch_size
        t = self.temporal_patch_size

        patches = tensor.reshape(1, c, grid_h // m, m, p, grid_w // m, m, p)
        patches = patches.permute(0, 2, 5, 3, 6, 1, 4, 7)
        flat = (
            patches.unsqueeze(6)
            .expand(-1, -1, -1, -1, -1, -1, t, -1, -1)
            .reshape(grid_h * grid_w, c * t * p * p)
        )
        return flat, [1, grid_h, grid_w]

    def __call__(
        self,
        images: str | Path | Image.Image | Sequence[str | Path | Image.Image],
    ) -> dict[str, torch.Tensor]:
        if isinstance(images, (str, Path, Image.Image)):
            image_list = [images]
        else:
            image_list = list(images)

        if not image_list:
            raise ValueError("Expected at least one image to preprocess.")

        patch_chunks: list[torch.Tensor] = []
        grids: list[list[int]] = []
        for img in image_list:
            pil_img = self._load_rgb_image(img)
            flat, grid = self._patchify_single(pil_img)
            patch_chunks.append(flat)
            grids.append(grid)

        pixel_values = torch.cat(patch_chunks, dim=0)
        image_grid_thw = torch.tensor(grids, dtype=torch.long)
        return {
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
        }
