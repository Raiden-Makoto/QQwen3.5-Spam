import json
from collections.abc import Sequence
from pathlib import Path

import torch # type: ignore
import torch.nn as nn # type: ignore

PROJECT_ROOT = Path(__file__).parent.parent.parent
CONFIG_PATH = PROJECT_ROOT / "qwen35-config.json"

config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
rope_theta = config["text_config"]["rope_parameters"]["rope_theta"]
partial_rotary_factor = config["text_config"]["rope_parameters"]["partial_rotary_factor"]
mrope_section = tuple(config["text_config"]["rope_parameters"].get("mrope_section", (11, 11, 10)))
head_dim = config["text_config"]["head_dim"]

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """NeoX split-half rotation helper: [x1, x2] -> [-x2, x1]."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_interleaved_mrope(freq: torch.Tensor, mrope_section: Sequence[int]) -> torch.Tensor:
    """Interleave T, H, W cosine/sine frequencies per Qwen3.5 MRoPE layout."""
    freqs_thw = freq[0].clone()
    for dim, offset in enumerate((1, 2), start=1):  # H, W
        length = mrope_section[dim] * 3
        idx = slice(offset, length, 3)
        freqs_thw[..., idx] = freq[dim, ..., idx]
    return torch.cat((freqs_thw, freqs_thw), dim=-1)

def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate only the first `cos.shape[-1]` dims (64) and pass through the rest (192)."""
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)

    rotary_dim = cos.shape[-1]  
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]

    q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
    k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)

    q_embed = torch.cat((q_embed, q_pass), dim=-1)
    k_embed = torch.cat((k_embed, k_pass), dim=-1)
    return q_embed, k_embed

class RoPE(nn.Module):
    def __init__(
        self,
        head_dim: int = head_dim,
        rope_theta: float = rope_theta,
        partial_rotary_factor: float = partial_rotary_factor,
        mrope_section: Sequence[int] = mrope_section,
    ):
        super().__init__()
        self.mrope_section = tuple(mrope_section)
        rotary_dim = int(head_dim * partial_rotary_factor)
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, rotary_dim, 2).float() / rotary_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False) # not trained, no safetensors

    @torch.no_grad() # no learnable parameters, no gradient needed
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast(device_type=x.device.type, enabled=False):
            inv_freq = (
                self.inv_freq
                if (self.inv_freq.device == x.device and self.inv_freq.dtype == torch.float32)
                else self.inv_freq.to(device=x.device, dtype=torch.float32)
            )
            pos = position_ids.to(device=x.device, dtype=torch.float32)
            if pos.ndim == 2:
                freqs = pos[..., None] * inv_freq
                emb = torch.cat((freqs, freqs), dim=-1)
                cos = emb.cos()
                sin = emb.sin()
            elif pos.ndim == 3:
                freqs = pos[..., None] * inv_freq
                cos = _apply_interleaved_mrope(freqs.cos(), self.mrope_section)
                sin = _apply_interleaved_mrope(freqs.sin(), self.mrope_section)
            else:
                raise ValueError(
                    f"Expected position_ids to be 2D (B, S) or 3D (3, B, S), got {tuple(position_ids.shape)}."
                )
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

