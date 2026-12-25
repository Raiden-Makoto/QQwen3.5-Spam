"""From-scratch PyTorch implementation of the Qwen3.5-2B Vision Tower (model.visual.*)."""

from __future__ import annotations

import json
from pathlib import Path

from huggingface_hub import snapshot_download  # type: ignore
from safetensors import safe_open  # type: ignore
import torch  # type: ignore
import torch.nn as nn  # type: ignore
import torch.nn.functional as F  # type: ignore

from .rope import (
    VisionRoPE,
    apply_rotary_pos_emb_vision,
    get_vision_cu_seqlens,
    get_vision_interpolation_indices_and_weights,
    get_vision_position_ids,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CONFIG_PATH = PROJECT_ROOT / "qwen35-config.json"
_CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
vision_config: dict = _CONFIG["vision_config"]


class VisionPatchEmbed(nn.Module):
    """3D convolution patch projection matching ``model.visual.patch_embed``."""

    def __init__(self, config: dict = vision_config):
        super().__init__()
        self.patch_size = config["patch_size"]
        self.temporal_patch_size = config["temporal_patch_size"]
        self.in_channels = config["in_channels"]
        self.embed_dim = config["hidden_size"]
        kernel_size = (self.temporal_patch_size, self.patch_size, self.patch_size)
        self.proj = nn.Conv3d(
            self.in_channels,
            self.embed_dim,
            kernel_size=kernel_size,
            stride=kernel_size,
            bias=True,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        target_dtype = self.proj.weight.dtype
        hidden_states = hidden_states.view(
            -1,
            self.in_channels,
            self.temporal_patch_size,
            self.patch_size,
            self.patch_size,
        )
        return self.proj(hidden_states.to(dtype=target_dtype)).view(-1, self.embed_dim)


class VisionAttention(nn.Module):
    """Bidirectional multi-head self-attention with 2D Vision RoPE."""

    def __init__(self, config: dict = vision_config):
        super().__init__()
        self.dim = config["hidden_size"]
        self.num_heads = config["num_heads"]
        self.head_dim = self.dim // self.num_heads
        self.scaling = self.head_dim ** -0.5
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=True)
        self.proj = nn.Linear(self.dim, self.dim, bias=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        seg_lengths: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        seq_length = hidden_states.shape[0]
        q, k, v = (
            self.qkv(hidden_states)
            .reshape(seq_length, 3, self.num_heads, self.head_dim)
            .permute(1, 0, 2, 3)
            .unbind(0)
        )
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)

        lengths = (
            seg_lengths
            if seg_lengths is not None
            else tuple((cu_seqlens[1:] - cu_seqlens[:-1]).tolist())
        )
        if lengths and len(set(lengths)) == 1:
            seg_len = lengths[0]
            num_segs = len(lengths)
            q_b = q.view(num_segs, seg_len, self.num_heads, self.head_dim).transpose(1, 2)
            k_b = k.view(num_segs, seg_len, self.num_heads, self.head_dim).transpose(1, 2)
            v_b = v.view(num_segs, seg_len, self.num_heads, self.head_dim).transpose(1, 2)
            attn_out = F.scaled_dot_product_attention(
                q_b,
                k_b,
                v_b,
                attn_mask=None,
                is_causal=False,
                scale=self.scaling,
            )
            attn_out = attn_out.transpose(1, 2).reshape(seq_length, self.dim)
        else:
            q_b = q.transpose(0, 1).unsqueeze(0)
            k_b = k.transpose(0, 1).unsqueeze(0)
            v_b = v.transpose(0, 1).unsqueeze(0)
            q_splits = torch.split(q_b, lengths, dim=2)
            k_splits = torch.split(k_b, lengths, dim=2)
            v_splits = torch.split(v_b, lengths, dim=2)
            parts = [
                F.scaled_dot_product_attention(
                    qs,
                    ks,
                    vs,
                    attn_mask=None,
                    is_causal=False,
                    scale=self.scaling,
                ).transpose(1, 2)
                for qs, ks, vs in zip(q_splits, k_splits, v_splits)
            ]
            attn_out = torch.cat(parts, dim=1).reshape(seq_length, self.dim)

        return self.proj(attn_out.contiguous())


class VisionMLP(nn.Module):
    """Standard 2-layer biased MLP with GELU(tanh) activation."""

    def __init__(self, config: dict = vision_config):
        super().__init__()
        self.hidden_size = config["hidden_size"]
        self.intermediate_size = config["intermediate_size"]
        self.linear_fc1 = nn.Linear(self.hidden_size, self.intermediate_size, bias=True)
        hidden_act = config.get("hidden_act", "gelu_pytorch_tanh")
        self.act_fn = nn.GELU(approximate="tanh") if hidden_act == "gelu_pytorch_tanh" else nn.GELU()
        self.linear_fc2 = nn.Linear(self.intermediate_size, self.hidden_size, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.linear_fc2(self.act_fn(self.linear_fc1(hidden_states)))


class VisionBlock(nn.Module):
    """Single pre-LayerNorm bidirectional ViT block."""

    def __init__(self, config: dict = vision_config):
        super().__init__()
        self.norm1 = nn.LayerNorm(config["hidden_size"], eps=1e-6)
        self.norm2 = nn.LayerNorm(config["hidden_size"], eps=1e-6)
        self.attn = VisionAttention(config)
        self.mlp = VisionMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        seg_lengths: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states),
            cu_seqlens=cu_seqlens,
            position_embeddings=position_embeddings,
            seg_lengths=seg_lengths,
        )
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


class VisionPatchMerger(nn.Module):
    """Pre-merge LayerNorm + 2x2 spatial merge + 2-layer MLP (exact GELU) into text hidden space."""

    def __init__(self, config: dict = vision_config):
        super().__init__()
        self.merged_dim = config["hidden_size"] * (config["spatial_merge_size"] ** 2)
        self.norm = nn.LayerNorm(config["hidden_size"], eps=1e-6)
        self.linear_fc1 = nn.Linear(self.merged_dim, self.merged_dim, bias=True)
        self.act_fn = nn.GELU()
        self.linear_fc2 = nn.Linear(self.merged_dim, config["out_hidden_size"], bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x = self.norm(hidden_states).view(-1, self.merged_dim)
        return self.linear_fc2(self.act_fn(self.linear_fc1(x)))


class VisionTower(nn.Module):
    """Qwen3.5-2B Vision Tower (24 identical ViT blocks + 2x2 spatial merger).

    All parameter names match ``model.visual.*`` in the HF safetensors checkpoint.
    """

    def __init__(self, config: dict = vision_config):
        super().__init__()
        self.config = config
        self.spatial_merge_size = config["spatial_merge_size"]
        self.patch_size = config["patch_size"]
        self.num_grid_per_side = int(config["num_position_embeddings"] ** 0.5)

        self.patch_embed = VisionPatchEmbed(config)
        self.pos_embed = nn.Embedding(config["num_position_embeddings"], config["hidden_size"])
        rope_theta = config.get("rope_parameters", {}).get("rope_theta", 10000.0)
        head_dim = config["hidden_size"] // config["num_heads"]
        self.rotary_emb = VisionRoPE(head_dim=head_dim, rope_theta=rope_theta)
        self.blocks = nn.ModuleList([VisionBlock(config) for _ in range(config["depth"])])
        self.merger = VisionPatchMerger(config)

    @property
    def dtype(self) -> torch.dtype:
        return self.patch_embed.proj.weight.dtype

    @property
    def device(self) -> torch.device:
        return self.patch_embed.proj.weight.device

    def forward(
        self,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor,
        return_unmerged: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        target_device = self.device
        if pixel_values.device != target_device:
            pixel_values = pixel_values.to(target_device)

        grid_thw_cpu = grid_thw.detach().to(device="cpu", dtype=torch.long)
        interp_indices_cpu, interp_weights_cpu = get_vision_interpolation_indices_and_weights(
            grid_thw_cpu,
            num_grid_per_side=self.num_grid_per_side,
            spatial_merge_size=self.spatial_merge_size,
        )
        position_ids_cpu = get_vision_position_ids(
            grid_thw_cpu, spatial_merge_size=self.spatial_merge_size
        )
        cu_seqlens_cpu = get_vision_cu_seqlens(grid_thw_cpu)
        seg_lengths = tuple((cu_seqlens_cpu[1:] - cu_seqlens_cpu[:-1]).tolist())

        interp_indices = interp_indices_cpu.to(device=target_device)
        interp_weights = interp_weights_cpu.to(device=target_device)
        position_ids = position_ids_cpu.to(device=target_device)
        cu_seqlens = cu_seqlens_cpu.to(device=target_device)

        hidden_states = self.patch_embed(pixel_values)
        pos_embeds = (self.pos_embed(interp_indices) * interp_weights[:, :, None]).sum(dim=1)
        hidden_states = hidden_states + pos_embeds.to(hidden_states.dtype)
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        for block in self.blocks:
            hidden_states = block(
                hidden_states,
                cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings,
                seg_lengths=seg_lengths,
            )

        merged_hidden_states = self.merger(hidden_states)
        if return_unmerged:
            return merged_hidden_states, hidden_states
        return merged_hidden_states

    def load_pretrained_weights(
        self,
        model_name_or_path: str | Path = "Qwen/Qwen3.5-2B-Base",
        local_files_only: bool = True,
        device: str | torch.device | None = None,
    ) -> None:
        candidate = Path(model_name_or_path)
        if candidate.exists():
            ckpt_dir = candidate
        else:
            ckpt_dir = Path(
                snapshot_download(str(model_name_or_path), local_files_only=local_files_only)
            )

        safetensor_files = sorted(ckpt_dir.glob("*.safetensors"))
        if not safetensor_files:
            raise FileNotFoundError(f"No .safetensors files found in {ckpt_dir}")

        prefix = "model.visual."
        mapped: dict[str, torch.Tensor] = {}
        for st_path in safetensor_files:
            with safe_open(str(st_path), framework="pt") as f:
                for key in f.keys():
                    if key.startswith(prefix):
                        mapped[key[len(prefix):]] = f.get_tensor(key)

        self.load_state_dict(mapped, strict=True, assign=True)
        if device is not None:
            self.to(device=torch.device(device))

    @classmethod
    def from_pretrained(
        cls,
        model_name: str = "Qwen/Qwen3.5-2B-Base",
        config: dict = vision_config,
        local_files_only: bool = True,
        device: str | torch.device | None = None,
    ) -> "VisionTower":
        tower = cls(config=config)
        tower.load_pretrained_weights(
            model_name,
            local_files_only=local_files_only,
            device=device,
        )
        return tower
