import json
from pathlib import Path

import torch # type: ignore
import torch.nn as nn # type: ignore

from layers.activation import SwiGLUMLP
from layers.attention import GatedDeltaNet, GatedGQA
from layers.misc import RMSNorm

PROJECT_ROOT = Path(__file__).parent.parent
CONFIG_PATH = PROJECT_ROOT / "qwen35-config.json"
config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
text_config = config["text_config"]


def _build_full_attention_mask(
    attention_mask: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Convert a 2D (B, S) mask to a 4D (B, 1, S, S) causal + key-padding boolean mask."""
    seq_len = attention_mask.shape[1]
    key_valid = attention_mask.to(device=device, dtype=torch.bool)[:, None, None, :]
    causal = torch.ones((seq_len, seq_len), device=device, dtype=torch.bool).tril()
    sdpa_mask = causal[None, None, :, :] & key_valid
    # Prevent NaN in softmax for any all-masked query rows (e.g. left-padding)
    diag = torch.eye(seq_len, device=device, dtype=torch.bool)[None, None, :, :]
    return sdpa_mask | (~sdpa_mask.any(dim=-1, keepdim=True) & diag)


class DecoderLayer(nn.Module):
    def __init__(self, layer_type: str, config: dict = text_config):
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
        self.mlp = SwiGLUMLP(config["hidden_size"], config["intermediate_size"])

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        full_attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        if self.layer_type == "linear_attention":
            hidden_states = self.linear_attn(hidden_states, attention_mask=attention_mask)
        else:
            mask = full_attention_mask if full_attention_mask is not None else attention_mask
            hidden_states = self.self_attn(hidden_states, position_embeddings, attention_mask=mask)

        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


class DecoderStack(nn.Module):
    """Flat ModuleList matching HF `layers.0..23` (default: 6 x [3x GatedDeltaNet + 1x GatedGQA])."""

    def __init__(self, config: dict = text_config, layer_types: list[str] | None = None):
        super().__init__()
        types = list(config["layer_types"]) if layer_types is None else list(layer_types)
        self.layers = nn.ModuleList([DecoderLayer(lt, config) for lt in types])

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if attention_mask is None:
            lin_mask = None
            full_mask = None
        elif attention_mask.ndim == 2:
            lin_mask = attention_mask
            full_mask = _build_full_attention_mask(attention_mask, hidden_states.device)
        elif attention_mask.ndim == 4:
            lin_mask = None
            full_mask = attention_mask.to(device=hidden_states.device)
        else:
            raise ValueError(
                f"Expected attention_mask to be None, 2D (B, S), or 4D (B, 1, S, S), got {tuple(attention_mask.shape)}."
            )

        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                position_embeddings,
                attention_mask=lin_mask,
                full_attention_mask=full_mask,
            )
        return hidden_states
