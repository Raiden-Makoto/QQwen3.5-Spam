import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch # type: ignore
import torch.nn as nn # type: ignore
from torch.utils.checkpoint import checkpoint # type: ignore

from layers.activation import SwiGLUMLP
from layers.attention import GatedDeltaNet, GatedGQA
from layers.misc import CayleyUnitaryAdapter, RMSNorm

PROJECT_ROOT = Path(__file__).parent.parent
CONFIG_PATH = PROJECT_ROOT / "qwen35-config.json"
config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
text_config = config["text_config"]


def _build_full_attention_mask(
    attention_mask: torch.Tensor | None,
    seq_len: int,
    past_len: int,
    device: torch.device,
) -> torch.Tensor | None:
    """Build a 4D (B|1, 1, S, past_len+S) lower-right causal (+ optional padding) bool mask."""
    total_len = past_len + seq_len
    q_pos = torch.arange(past_len, total_len, device=device)[:, None]
    k_pos = torch.arange(total_len, device=device)[None, :]
    causal = k_pos <= q_pos  # (S, total_len)

    if attention_mask is None:
        if past_len == 0 or seq_len == 1:
            return None
        return causal[None, None, :, :]

    key_valid = attention_mask.to(device=device, dtype=torch.bool)[:, None, None, :]
    sdpa_mask = causal[None, None, :, :] & key_valid
    # Prevent NaN in softmax for any all-masked query rows (e.g. left-padding)
    diag = (k_pos == q_pos)[None, None, :, :]
    return sdpa_mask | (~sdpa_mask.any(dim=-1, keepdim=True) & diag)


class DecoderLayer(nn.Module):
    def __init__(
        self,
        layer_type: str,
        config: dict = text_config,
        mlp_cua: nn.Module | None = None,
    ):
        super().__init__()
        self.layer_type = layer_type
        self.input_layernorm = RMSNorm(config["hidden_size"], eps=config["rms_norm_eps"])

        if layer_type == "linear_attention":
            self.linear_attn = GatedDeltaNet(config)
        elif layer_type == "full_attention":
            self.self_attn = GatedGQA(config)
        else:
            raise ValueError(f"Unsupported layer_type: {layer_type!r}")

        self.post_attention_layernorm = RMSNorm(config["hidden_size"], eps=config["rms_norm_eps"])
        self.mlp_cua: nn.Module | None = mlp_cua
        self.mlp = SwiGLUMLP(config["hidden_size"], config["intermediate_size"])

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        full_attention_mask: torch.Tensor | None = None,
        layer_idx: int | None = None,
        cache: Any = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        if self.layer_type == "linear_attention":
            hidden_states = self.linear_attn(
                hidden_states,
                attention_mask=attention_mask,
                layer_idx=layer_idx,
                cache=cache,
            )
        else:
            mask = full_attention_mask if full_attention_mask is not None else attention_mask
            hidden_states = self.self_attn(
                hidden_states,
                position_embeddings,
                attention_mask=mask,
                layer_idx=layer_idx,
                cache=cache,
            )

        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        if self.mlp_cua is not None:
            hidden_states = self.mlp_cua(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


class DecoderStack(nn.Module):
    """Flat ModuleList matching HF `layers.0..23` (default: 6 x [3x GatedDeltaNet + 1x GatedGQA])."""

    def __init__(
        self,
        config: dict = text_config,
        layer_types: list[str] | None = None,
        cua_layers: Sequence[int] | None = None,
        cua_kwargs: dict | None = None,
    ):
        super().__init__()
        types = list(config["layer_types"]) if layer_types is None else list(layer_types)
        num_layers = len(types)

        cua_layer_set: set[int] = set()
        if cua_layers is not None:
            for idx in cua_layers:
                if not (0 <= idx < num_layers):
                    raise ValueError(
                        f"cua_layers index {idx} out of range for {num_layers} layers."
                    )
                cua_layer_set.add(idx)

        extra = dict(cua_kwargs or {})
        self.gradient_checkpointing: bool = False
        self.layers = nn.ModuleList([
            DecoderLayer(
                lt,
                config,
                mlp_cua=(
                    CayleyUnitaryAdapter(hidden_size=config["hidden_size"], **extra)
                    if idx in cua_layer_set
                    else None
                ),
            )
            for idx, lt in enumerate(types)
        ])

    def cua_modules(self) -> list[tuple[int, CayleyUnitaryAdapter]]:
        """Return ``[(layer_idx, adapter), ...]`` for all in-block CUA adapters."""
        return [
            (idx, layer.mlp_cua)
            for idx, layer in enumerate(self.layers)
            if layer.mlp_cua is not None
        ]

    def set_quantum_mode(self, enabled: bool, **kwargs: Any) -> None:
        """Toggle ``use_quantum`` (and optional SamplerV2 kwargs) on all in-block CUAs."""
        for _, cua in self.cua_modules():
            cua.use_quantum = enabled
            for k, v in kwargs.items():
                if not hasattr(cua, k):
                    raise AttributeError(f"CayleyUnitaryAdapter has no attribute {k!r}.")
                setattr(cua, k, v)

    def set_classical_noise(
        self,
        preset: str | None,
        noise_scale: float = 1.0,
        shots: int | None = 2048,
    ) -> None:
        """Configure the differentiable PyTorch noise channel on all in-block CUAs."""
        for _, cua in self.cua_modules():
            cua.set_classical_noise(preset=preset, noise_scale=noise_scale, shots=shots)

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        """Enable or disable activation checkpointing across decoder layers during training."""
        self.gradient_checkpointing = bool(enabled)

    def first_trainable_layer(self) -> int:
        """Return the index of the first decoder layer with trainable parameters."""
        for i, lyr in enumerate(self.layers):
            if any(p.requires_grad for p in lyr.parameters()):
                return i
        return len(self.layers)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        cache: Any = None,
        start_layer: int = 0,
        end_layer: int | None = None,
    ) -> torch.Tensor:
        num_layers = len(self.layers)
        resolved_end = num_layers if end_layer is None else end_layer
        if not (0 <= start_layer <= resolved_end <= num_layers):
            raise ValueError(
                f"Invalid layer slice [{start_layer}, {resolved_end}) for {num_layers} layers."
            )

        seq_len = hidden_states.shape[1]
        past_len = cache.get_seq_length() if cache is not None else 0

        if attention_mask is None:
            lin_mask = None
            full_mask = _build_full_attention_mask(None, seq_len, past_len, hidden_states.device)
        elif attention_mask.ndim == 2:
            lin_mask = attention_mask
            full_mask = _build_full_attention_mask(attention_mask, seq_len, past_len, hidden_states.device)
        elif attention_mask.ndim == 4:
            lin_mask = None
            full_mask = attention_mask.to(device=hidden_states.device)
        else:
            raise ValueError(
                f"Expected attention_mask to be None, 2D (B, T), or 4D (B, 1, S, T), got {tuple(attention_mask.shape)}."
            )

        use_ckpt = self.gradient_checkpointing and self.training and cache is None
        if use_ckpt:
            if hidden_states.requires_grad:
                first_grad_layer = start_layer
            else:
                first_grad_layer = resolved_end
                for i in range(start_layer, resolved_end):
                    if any(p.requires_grad for p in self.layers[i].parameters()):
                        first_grad_layer = i
                        break
            cos, sin = position_embeddings
            for idx in range(start_layer, resolved_end):
                layer = self.layers[idx]
                if idx < first_grad_layer:
                    with torch.no_grad():
                        hidden_states = layer(
                            hidden_states,
                            position_embeddings,
                            attention_mask=lin_mask,
                            full_attention_mask=full_mask,
                            layer_idx=idx,
                            cache=None,
                        )
                else:
                    def _layer_fn(
                        h: torch.Tensor,
                        c: torch.Tensor,
                        s: torch.Tensor,
                        _layer: DecoderLayer = layer,
                        _idx: int = idx,
                    ) -> torch.Tensor:
                        return _layer(
                            h,
                            (c, s),
                            attention_mask=lin_mask,
                            full_attention_mask=full_mask,
                            layer_idx=_idx,
                            cache=None,
                        )

                    hidden_states = checkpoint(_layer_fn, hidden_states, cos, sin, use_reentrant=False)
        else:
            for idx in range(start_layer, resolved_end):
                layer = self.layers[idx]
                hidden_states = layer(
                    hidden_states,
                    position_embeddings,
                    attention_mask=lin_mask,
                    full_attention_mask=full_mask,
                    layer_idx=idx,
                    cache=cache,
                )

        if cache is not None:
            cache.advance(seq_len)
        return hidden_states
