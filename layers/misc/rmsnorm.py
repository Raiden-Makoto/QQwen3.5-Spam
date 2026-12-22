# Includes both RMSNorm (zero-centered 1 + weight) and RMSNormGated (standard weight)

import torch # type: ignore
import torch.nn as nn # type: ignore
import torch.nn.functional as F # type: ignore

# shared RMS normalization helper function
# both modules will be flat siblings
def _rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps)

class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float=1e-6, weight: bool=True):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size)) if weight else None
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        hidden_states = _rms_norm(hidden_states, self.eps)
        if self.weight is not None:
            hidden_states = hidden_states * (1.0 + self.weight.to(torch.float32))
        return hidden_states.to(input_dtype)

class RMSNormGated(nn.Module):
    def __init__(self, hidden_size: int, eps: float=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor | None=None) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        hidden_states = _rms_norm(hidden_states, self.eps)
        hidden_states = self.weight * hidden_states.to(input_dtype)
        if gate is not None:
            hidden_states = hidden_states * F.silu(gate.to(torch.float32))
        return hidden_states.to(input_dtype)
