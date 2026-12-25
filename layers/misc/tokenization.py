from transformers import AutoTokenizer # type: ignore
import json
from pathlib import Path
import torch # type: ignore
import torch.nn as nn # type: ignore

PROJECT_ROOT = Path(__file__).parent.parent.parent
CONFIG_PATH = PROJECT_ROOT / "qwen35-config.json"

class TokenEmbedding(nn.Module):
    def __init__(
        self,
        model_name: str="Qwen/Qwen3.5-2B-Base",
        validate_ids: bool = False,
    ):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        self.vocab_size = config["text_config"]["vocab_size"]
        self.hidden_size = config["text_config"]["hidden_size"]
        self.validate_ids = validate_ids

        self.embedding = nn.Embedding(
            self.vocab_size,
            self.hidden_size,
            padding_idx=None
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Embed token IDs of shape (batch_size, seq_len) into (batch_size, seq_len, hidden_size)."""
        if input_ids.dtype != torch.long:
            raise TypeError(f"Expected input_ids with dtype torch.long, got {input_ids.dtype}.")
        if input_ids.ndim != 2:
            raise ValueError(
                f"Expected 2D input_ids of shape (batch_size, seq_len), got {tuple(input_ids.shape)}."
            )
        if (self.validate_ids or input_ids.device.type == "cpu") and input_ids.numel() > 0:
            min_id = int(input_ids.min().item())
            max_id = int(input_ids.max().item())
            if min_id < 0 or max_id >= self.vocab_size:
                raise ValueError(
                    f"Token IDs must be in [0, {self.vocab_size}), got min={min_id}, max={max_id}."
                )
        hidden_states = self.embedding(input_ids)
        return hidden_states
