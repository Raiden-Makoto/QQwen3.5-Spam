import json
from pathlib import Path

from huggingface_hub import snapshot_download # type: ignore
from safetensors import safe_open # type: ignore
import torch # type: ignore
import torch.nn as nn # type: ignore

from layers.attention import RoPE
from layers.misc import RMSNorm, TokenEmbedding
from .decoder import DecoderStack

PROJECT_ROOT = Path(__file__).parent.parent
CONFIG_PATH = PROJECT_ROOT / "qwen35-config.json"
config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
text_config = config["text_config"]


def _extract_last_token(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Return the last non-padding token hidden state of shape (B, H)."""
    if attention_mask is None:
        return hidden_states[:, -1, :]
    B, S, _ = hidden_states.shape
    device = hidden_states.device
    positions = torch.arange(S, device=device)[None, :]
    valid = attention_mask.to(device=device, dtype=torch.bool)
    last_idx = (positions * valid).max(dim=-1).values
    return hidden_states[torch.arange(B, device=device), last_idx]


class QQwen3_5(nn.Module):
    """Text-only Qwen3.5 backbone:

    embed_tokens -> [24 layers] -> final rms_norm -> last token -> quantum_cua -> lm_head
    """

    def __init__(
        self,
        config: dict = text_config,
        model_name: str = "Qwen/Qwen3.5-2B-Base",
        quantum_cua: nn.Module | None = None,
    ):
        super().__init__()
        self.config = config
        self.tie_word_embeddings = config.get("tie_word_embeddings", True)

        self.embed_tokens = TokenEmbedding(model_name=model_name)
        rope_params = config["rope_parameters"]
        self.rotary_emb = RoPE(
            head_dim=config["head_dim"],
            rope_theta=rope_params["rope_theta"],
            partial_rotary_factor=rope_params["partial_rotary_factor"],
        )
        self.decoder = DecoderStack(config=config)
        self.norm = RMSNorm(config["hidden_size"], eps=config["rms_norm_eps"])
        self.quantum_cua: nn.Module = quantum_cua if quantum_cua is not None else nn.Identity()
        self.lm_head = nn.Linear(config["hidden_size"], config["vocab_size"], bias=False)

        if self.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.embedding.weight

    @property
    def tokenizer(self):
        return self.embed_tokens.tokenizer

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        B, S, _ = hidden_states.shape

        if position_ids is None:
            if attention_mask is None:
                position_ids = torch.arange(S, device=input_ids.device).unsqueeze(0).expand(B, -1)
            else:
                position_ids = (
                    attention_mask.to(device=input_ids.device, dtype=torch.long).cumsum(dim=-1) - 1
                ).clamp_min(0)

        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        hidden_states = self.decoder(
            hidden_states,
            position_embeddings,
            attention_mask=attention_mask,
        )
        hidden_states = self.norm(hidden_states)
        last_hidden = _extract_last_token(hidden_states, attention_mask)
        last_hidden = self.quantum_cua(last_hidden)
        logits = self.lm_head(last_hidden)
        return logits

    def load_pretrained_weights(
        self,
        model_name_or_path: str | Path = "Qwen/Qwen3.5-2B-Base",
        local_files_only: bool = True,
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

        mapped: dict[str, torch.Tensor] = {}
        embed_key = "model.language_model.embed_tokens.weight"
        layers_prefix = "model.language_model.layers."
        norm_key = "model.language_model.norm.weight"

        for st_path in safetensor_files:
            with safe_open(str(st_path), framework="pt") as f:
                for key in f.keys():
                    if key == embed_key:
                        mapped["embed_tokens.embedding.weight"] = f.get_tensor(key)
                    elif key.startswith(layers_prefix):
                        mapped["decoder.layers." + key[len(layers_prefix):]] = f.get_tensor(key)
                    elif key == norm_key:
                        mapped["norm.weight"] = f.get_tensor(key)
                    elif key == "lm_head.weight" and not self.tie_word_embeddings:
                        mapped["lm_head.weight"] = f.get_tensor(key)

        missing, unexpected = self.load_state_dict(mapped, strict=False, assign=True)

        if self.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.embedding.weight
            missing = [k for k in missing if k != "lm_head.weight"]

        missing = [k for k in missing if not k.startswith("quantum_cua.")]
        if missing or unexpected:
            raise RuntimeError(
                f"Weight loading mismatch: missing={missing}, unexpected={unexpected}"
            )

    @classmethod
    def from_pretrained(
        cls,
        model_name: str = "Qwen/Qwen3.5-2B-Base",
        config: dict = text_config,
        quantum_cua: nn.Module | None = None,
        local_files_only: bool = True,
    ) -> "QQwen3_5":
        model = cls(config=config, model_name=model_name, quantum_cua=quantum_cua)
        model.load_pretrained_weights(model_name, local_files_only=local_files_only)
        return model
