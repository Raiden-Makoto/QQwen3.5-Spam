"""2D axial Vision RoPE, bilinear pos_embed interpolation, and packed cu_seqlens."""

from __future__ import annotations

import torch  # type: ignore
import torch.nn as nn  # type: ignore
import torch.nn.functional as F  # type: ignore

from layers.attention.rope import rotate_half


def _bilinear_axis_taps_weights(
    index: torch.Tensor,
    size: torch.Tensor,
    side: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-axis bilinear taps and weights matching ``align_corners=True, padding='border'``."""
    index = index.to(torch.float32)
    src = index * (side - 1) / torch.clamp(size - 1, min=1)
    floor = torch.floor(src)
    offsets = torch.arange(0, 2, device=index.device)
    taps = (floor.long()[:, None] + offsets).clamp(0, side - 1)
    distance = (src[:, None] - floor[:, None] - offsets).abs()
    weights = (1.0 - distance).clamp(min=0.0)
    return taps, weights


def get_vision_interpolation_indices_and_weights(
    grid_thw: torch.Tensor,
    num_grid_per_side: int = 48,
    spatial_merge_size: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-patch bilinear gather indices and weights for Qwen3.5's 2D pos_embed table.

    Matches HF ``get_vision_interpolation_indices_and_weights(..., mode='bilinear',
    align_corners=True, padding='border')`` in spatial-merge-block patch order.
    """
    side = num_grid_per_side
    merge = spatial_merge_size
    device = grid_thw.device

    counts = grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]
    heights = torch.repeat_interleave(grid_thw[:, 1], counts)
    widths = torch.repeat_interleave(grid_thw[:, 2], counts)
    starts = torch.repeat_interleave(F.pad(counts.cumsum(0)[:-1], (1, 0)), counts)
    within = (torch.arange(int(counts.sum().item()), device=device) - starts) % (heights * widths)

    blocks_w = widths // merge
    in_col = within % merge
    in_row = (within // merge) % merge
    block_col = (within // (merge * merge)) % blocks_w
    block_row = within // (merge * merge * blocks_w)
    row = block_row * merge + in_row
    col = block_col * merge + in_col

    h_taps, h_weights = _bilinear_axis_taps_weights(row, heights, side)
    w_taps, w_weights = _bilinear_axis_taps_weights(col, widths, side)

    indices = (h_taps[:, :, None] * side + w_taps[:, None, :]).reshape(-1, 4)
    weights = (h_weights[:, :, None] * w_weights[:, None, :]).reshape(-1, 4)
    return indices, weights


def get_vision_position_ids(
    grid_thw: torch.Tensor,
    spatial_merge_size: int = 2,
) -> torch.Tensor:
    """Compute 2D ``(h, w)`` coordinates in ``merge_size x merge_size`` block-major order."""
    device = grid_thw.device
    position_ids: list[torch.Tensor] = []
    for t, h, w in grid_thw.tolist():
        hpos_ids, wpos_ids = torch.meshgrid(
            torch.arange(h, device=device),
            torch.arange(w, device=device),
            indexing="ij",
        )
        block_shape = (h // spatial_merge_size, spatial_merge_size, w // spatial_merge_size, spatial_merge_size)
        hpos_ids = hpos_ids.reshape(block_shape).transpose(1, 2).flatten()
        wpos_ids = wpos_ids.reshape(block_shape).transpose(1, 2).flatten()
        position_ids.append(torch.stack([hpos_ids, wpos_ids], dim=-1).repeat(t, 1))
    return torch.cat(position_ids, dim=0)


def get_vision_cu_seqlens(grid_thw: torch.Tensor) -> torch.Tensor:
    """Compute cumulative per-frame sequence lengths for packed vision attention."""
    seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0])
    return F.pad(seqlens.cumsum(dim=0, dtype=torch.int32), (1, 0), value=0)


def apply_rotary_pos_emb_vision(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply full-dimension 2D Vision RoPE in float32, preserving input dtypes."""
    orig_q_dtype = q.dtype
    orig_k_dtype = k.dtype
    qf = q.float()
    kf = k.float()
    cos_f = cos.unsqueeze(-2).float()
    sin_f = sin.unsqueeze(-2).float()
    q_embed = (qf * cos_f) + (rotate_half(qf) * sin_f)
    k_embed = (kf * cos_f) + (rotate_half(kf) * sin_f)
    return q_embed.to(orig_q_dtype), k_embed.to(orig_k_dtype)


class VisionRoPE(nn.Module):
    """Axial 2D rotary position embeddings over H and W grids for the Qwen3.5 vision tower."""

    def __init__(self, head_dim: int = 64, rope_theta: float = 10000.0):
        super().__init__()
        self.head_dim = head_dim
        self.rope_theta = rope_theta
        spatial_dim = head_dim // 2
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32) / spatial_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute ``(cos, sin)`` of shape ``(total_patches, head_dim)`` from ``(total_patches, 2)`` coords."""
        with torch.autocast(device_type=x.device.type, enabled=False):
            inv_freq = (
                self.inv_freq
                if (self.inv_freq.device == x.device and self.inv_freq.dtype == torch.float32)
                else self.inv_freq.to(device=x.device, dtype=torch.float32)
            )
            freqs = position_ids.to(device=x.device, dtype=torch.float32)[..., None] * inv_freq
            cos = freqs.cos().flatten(1)
            sin = freqs.sin().flatten(1)
            cos = torch.cat([cos, cos], dim=-1)
            sin = torch.cat([sin, sin], dim=-1)
        return cos, sin
