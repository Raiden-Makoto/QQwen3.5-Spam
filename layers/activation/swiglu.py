# Implements SwigLU activation function
import torch # type: ignore
import torch.nn as nn # type: ignore
import torch.nn.functional as F # type: ignore

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
config_path = PROJECT_ROOT / "qwen35-config.json"
config = json.loads(config_path.read_text(encoding="utf-8"))
hidden_size = config["text_config"]["hidden_size"]
intermediate_size = config["text_config"]["intermediate_size"]

class SwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int = hidden_size, intermediate_size: int = intermediate_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size

        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))