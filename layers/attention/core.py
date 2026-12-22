# GatedDeltaNet and GatedGQA
import torch # type: ignore
import torch.nn as nn # type: ignore
import torch.nn.functional as F # type: ignore

import json
from pathlib import Path
from typing import Any

from .utilities import ChunkedGDRule, RecurrentGDRule
from ..misc.rmsnorm import RMSNormGated, RMSNorm
from .rope import apply_rotary_pos_emb

PROJECT_ROOT = Path(__file__).parent.parent.parent
CONFIG_PATH = PROJECT_ROOT / "qwen35-config.json"
config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
text_config = config["text_config"]

class GatedDeltaNet(nn.Module):
    def __init__(self, config: dict=text_config):
        super().__init__()
        self.hidden_size = config["hidden_size"]
        self.num_k_heads = config["linear_num_key_heads"]
        self.num_v_heads = config["linear_num_value_heads"]
        self.head_k_dim = config["linear_key_head_dim"]
        self.head_v_dim = config["linear_value_head_dim"]
        self.conv_kernel_size = config["linear_conv_kernel_dim"]

        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_dim = self.key_dim * 2 + self.value_dim

        # 4 input projections (matches HF safetensors keys directly)
        self.in_proj_qkv = nn.Linear(self.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)

        # Depthwise causal conv1d over concatenated [q, k, v]
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
            bias=False,
        )

        # Bare nn.Parameters -> safetensors keys are `linear_attn.A_log` & `linear_attn.dt_bias`
        A = torch.empty(self.num_v_heads).uniform_(0.01, 16)
        self.A_log = nn.Parameter(torch.log(A))
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))

        # Per-value-head RMSNormGated (standard weight, init 1) + output projection
        self.norm = RMSNormGated(self.head_v_dim, eps=config["rms_norm_eps"])
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        layer_idx: int | None = None,
        cache: Any = None,
    ) -> torch.Tensor:
        B, S, _ = hidden_states.shape
        if attention_mask is not None:
            cur_mask = attention_mask[:, -S:].to(device=hidden_states.device)
            hidden_states = (hidden_states * cur_mask[:, :, None]).to(hidden_states.dtype)

        qkv = self.in_proj_qkv(hidden_states)
        z = self.in_proj_z(hidden_states).reshape(B, S, self.num_v_heads, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        # Causal depthwise conv1d with optional state caching
        conv_state, rec_state = (
            cache.get_linear_state(layer_idx)
            if (cache is not None and layer_idx is not None)
            else (None, None)
        )
        K = self.conv_kernel_size
        u = qkv.transpose(1, 2)  # (B, conv_dim, S)
        if conv_state is None:
            u_cat = F.pad(u, (K - 1, 0))
        else:
            u_cat = torch.cat([conv_state.to(device=u.device, dtype=u.dtype), u], dim=-1)
        qkv = F.silu(
            F.conv1d(u_cat, self.conv1d.weight, self.conv1d.bias, padding=0, groups=self.conv_dim).transpose(1, 2)
        )
        new_conv_state = u_cat[:, :, -(K - 1):] if K > 1 else u_cat[:, :, :0]

        q, k, v = torch.split(qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = q.reshape(B, S, self.num_k_heads, self.head_k_dim)
        k = k.reshape(B, S, self.num_k_heads, self.head_k_dim)
        v = v.reshape(B, S, self.num_v_heads, self.head_v_dim)

        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        beta = torch.sigmoid(b)

        if S <= 1:
            core_out, new_rec_state = RecurrentGDRule(q, k, v, g, beta, state=rec_state)
        else:
            core_out, new_rec_state = ChunkedGDRule(q, k, v, g, beta, state=rec_state)
        if cache is not None and layer_idx is not None:
            cache.update_linear_state(layer_idx, new_conv_state, new_rec_state)

        core_out = self.norm(core_out.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
        core_out = core_out.reshape(B, S, self.value_dim)
        return self.out_proj(core_out)

class GatedGQA(nn.Module):
    def __init__(self, config: dict=text_config):
        super().__init__()
        self.hidden_size = config["hidden_size"]
        self.num_heads = config["num_attention_heads"]
        self.num_kv_heads = config["num_key_value_heads"]
        # Always read head_dim directly (256 in Qwen3.5) — NOT hidden_size // num_heads
        self.head_dim = config["head_dim"]
        self.scaling = self.head_dim ** -0.5

        bias = config.get("attention_bias", False)

        # Double-width q_proj: outputs [q_0, gate_0, q_1, gate_1, ...]
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim * 2, bias=bias)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=bias)

        # Zero-centered RMSNorm (1 + weight), shared across all heads of q / k
        self.q_norm = RMSNorm(self.head_dim, eps=config["rms_norm_eps"])
        self.k_norm = RMSNorm(self.head_dim, eps=config["rms_norm_eps"])

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        layer_idx: int | None = None,
        cache: Any = None,
    ) -> torch.Tensor:
        B, S, _ = hidden_states.shape
        cos, sin = position_embeddings
        q_and_gate = self.q_proj(hidden_states).view(B, S, self.num_heads, self.head_dim * 2)
        q, gate = torch.chunk(q_and_gate, 2, dim=-1)
        gate = gate.reshape(B, S, self.num_heads * self.head_dim)
        k = self.k_proj(hidden_states).view(B, S, self.num_kv_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(B, S, self.num_kv_heads, self.head_dim)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1)

        if cache is not None and layer_idx is not None:
            k, v = cache.update_kv(layer_idx, k, v)

        T_total = k.shape[2]
        past_len = T_total - S

        if attention_mask is None:
            if past_len == 0:
                sdpa_mask = None
                is_causal = True
            elif S == 1:
                sdpa_mask = None
                is_causal = False
            else:
                q_pos = torch.arange(past_len, past_len + S, device=q.device)[:, None]
                k_pos = torch.arange(T_total, device=q.device)[None, :]
                sdpa_mask = (k_pos <= q_pos)[None, None, :, :]
                is_causal = False
        elif attention_mask.ndim == 2:
            q_pos = torch.arange(past_len, past_len + S, device=q.device)[:, None]
            k_pos = torch.arange(T_total, device=q.device)[None, :]
            causal = k_pos <= q_pos
            key_valid = attention_mask.to(device=q.device, dtype=torch.bool)[:, None, None, :]
            sdpa_mask = causal[None, None, :, :] & key_valid
            # Prevent NaN in softmax for any all-masked query rows (e.g. left-padding)
            diag = (k_pos == q_pos)[None, None, :, :]
            sdpa_mask = sdpa_mask | (~sdpa_mask.any(dim=-1, keepdim=True) & diag)
            is_causal = False
        elif attention_mask.ndim == 4:
            sdpa_mask = attention_mask.to(device=q.device)
            is_causal = False
        else:
            raise ValueError(
                f"Expected attention_mask to be None, 2D (B, T), or 4D (B, 1, S, T), got {tuple(attention_mask.shape)}."
            )

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=sdpa_mask,
            is_causal=is_causal,
            scale=self.scaling,
            enable_gqa=(self.num_heads != self.num_kv_heads),
        )
        attn_out = attn_out.transpose(1, 2).contiguous().reshape(B, S, self.num_heads * self.head_dim)
        attn_out = attn_out * torch.sigmoid(gate)
        return self.o_proj(attn_out)
