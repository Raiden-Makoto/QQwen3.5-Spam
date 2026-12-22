# GatedDeltaNet
import torch # type: ignore
import torch.nn as nn # type: ignore
import torch.nn.functional as F # type: ignore

import json
from pathlib import Path

from .utilities import RecurrentGDRule
from ..misc.rmsnorm import RMSNormGated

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
    ) -> torch.Tensor:
        if attention_mask is not None:
            hidden_states = (hidden_states * attention_mask[:, :, None]).to(hidden_states.dtype)

        B, S, _ = hidden_states.shape

        qkv = self.in_proj_qkv(hidden_states)
        z = self.in_proj_z(hidden_states).reshape(B, S, self.num_v_heads, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        # Causal conv1d: nn.Conv1d pads both sides by (K-1), so [..., :S] drops the right pad
        qkv = F.silu(self.conv1d(qkv.transpose(1, 2))[..., :S].transpose(1, 2))

        q, k, v = torch.split(qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = q.reshape(B, S, self.num_k_heads, self.head_k_dim)
        k = k.reshape(B, S, self.num_k_heads, self.head_k_dim)
        v = v.reshape(B, S, self.num_v_heads, self.head_v_dim)

        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        beta = torch.sigmoid(b)

        core_out, _ = RecurrentGDRule(q, k, v, g, beta)

        core_out = self.norm(core_out.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
        core_out = core_out.reshape(B, S, self.value_dim)
        return self.out_proj(core_out)
