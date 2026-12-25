import itertools
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download # type: ignore
from safetensors import safe_open # type: ignore
import torch # type: ignore
import torch.nn as nn # type: ignore

from layers.attention import RoPE
from layers.misc import CayleyUnitaryAdapter, RMSNorm, TokenEmbedding
from layers.vision import VisionTower
from .cache import HybridCache
from .decoder import DecoderStack

PROJECT_ROOT = Path(__file__).parent.parent
CONFIG_PATH = PROJECT_ROOT / "qwen35-config.json"
config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
text_config = config["text_config"]
vision_config_default = config["vision_config"]

# 7 late decoder layers (right after post_attention_layernorm, before SwiGLUMLP);
# pair with quantum_cua head adapter (8 x 3,072 = 24,576 trainable params, 2Q blocks).
DEFAULT_CUA_LAYERS: tuple[int, ...] = (11, 13, 15, 17, 19, 21, 23)


def get_default_device() -> torch.device:
    """Select the best available device: MPS > CUDA > CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _extract_last_token(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Return the last non-padding token hidden state of shape (B, H)."""
    B, S, _ = hidden_states.shape
    if attention_mask is None or S == 1:
        return hidden_states[:, -1, :]
    device = hidden_states.device
    positions = torch.arange(S, device=device)[None, :]
    valid = attention_mask[:, -S:].to(device=device, dtype=torch.bool)
    last_idx = (positions * valid).max(dim=-1).values
    return hidden_states[torch.arange(B, device=device), last_idx]


class QQwen3_5(nn.Module):
    """Qwen3.5 backbone with optional VisionTower and in-block Cayley Unitary Adapters (CUAs):

    [VisionTower -> splice into <|image_pad|> slots]
      -> [24 layers, with CUAs before SwiGLUMLP at cua_layers]
      -> final rms_norm -> last token -> quantum_cua (optional) -> lm_head
    """

    def __init__(
        self,
        config: dict = text_config,
        model_name: str = "Qwen/Qwen3.5-2B-Base",
        cua_layers: Sequence[int] | None = DEFAULT_CUA_LAYERS,
        cua_kwargs: dict | None = None,
        quantum_cua: nn.Module | None = None,
        with_vision: bool = False,
        vision_config: dict | None = None,
    ):
        super().__init__()
        self.config = config
        self.tie_word_embeddings = config.get("tie_word_embeddings", True)
        root_cfg = globals()["config"]
        self.image_token_id = int(root_cfg.get("image_token_id", 248056))
        self.vision_start_token_id = int(root_cfg.get("vision_start_token_id", 248053))
        self.vision_end_token_id = int(root_cfg.get("vision_end_token_id", 248054))

        self.embed_tokens = TokenEmbedding(model_name=model_name)
        rope_params = config["rope_parameters"]
        self.rotary_emb = RoPE(
            head_dim=config["head_dim"],
            rope_theta=rope_params["rope_theta"],
            partial_rotary_factor=rope_params["partial_rotary_factor"],
            mrope_section=rope_params.get("mrope_section", (11, 11, 10)),
        )
        self.decoder = DecoderStack(
            config=config,
            cua_layers=cua_layers,
            cua_kwargs=cua_kwargs,
        )
        self.norm = RMSNorm(config["hidden_size"], eps=config["rms_norm_eps"])
        self.quantum_cua: nn.Module = quantum_cua if quantum_cua is not None else nn.Identity()
        self.lm_head = nn.Linear(config["hidden_size"], config["vocab_size"], bias=False)
        self.visual: VisionTower | None = (
            VisionTower(vision_config or vision_config_default) if with_vision else None
        )

        if self.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.embedding.weight

    @property
    def tokenizer(self):
        return self.embed_tokens.tokenizer

    @property
    def device(self) -> torch.device:
        return self.embed_tokens.embedding.weight.device

    def cua_parameters(self) -> list[nn.Parameter]:
        """Return trainable parameters belonging to all in-block and optional head CUAs."""
        params: list[nn.Parameter] = []
        for _, cua in self.decoder.cua_modules():
            params.extend(cua.parameters())
        params.extend(self.quantum_cua.parameters())
        return params

    def freeze_backbone(self) -> int:
        """Freeze all Qwen3.5 weights and leave only CUA adapter parameters trainable."""
        for p in self.parameters():
            p.requires_grad = False
        cua_params = self.cua_parameters()
        for p in cua_params:
            p.requires_grad = True
        return sum(p.numel() for p in cua_params)

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        """Enable or disable gradient checkpointing on the decoder stack."""
        self.decoder.set_gradient_checkpointing(enabled)

    def set_quantum_mode(self, enabled: bool, **kwargs: Any) -> None:
        """Toggle ``use_quantum`` (and optional SamplerV2 kwargs) across all CUAs."""
        self.decoder.set_quantum_mode(enabled, **kwargs)
        if isinstance(self.quantum_cua, CayleyUnitaryAdapter):
            self.quantum_cua.use_quantum = enabled
            for k, v in kwargs.items():
                if not hasattr(self.quantum_cua, k):
                    raise AttributeError(f"CayleyUnitaryAdapter has no attribute {k!r}.")
                setattr(self.quantum_cua, k, v)

    def set_classical_noise(
        self,
        preset: str | None,
        noise_scale: float = 1.0,
        shots: int | None = 2048,
    ) -> None:
        """Configure the differentiable PyTorch noise channel across all CUAs."""
        self.decoder.set_classical_noise(preset=preset, noise_scale=noise_scale, shots=shots)
        if isinstance(self.quantum_cua, CayleyUnitaryAdapter):
            self.quantum_cua.set_classical_noise(
                preset=preset, noise_scale=noise_scale, shots=shots
            )

    def encode_images(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        """Encode flattened image patches into merged embeddings matching text hidden size."""
        if self.visual is None:
            raise RuntimeError("VisionTower is disabled; initialize QQwen3_5 with with_vision=True.")
        return self.visual(pixel_values, grid_thw=image_grid_thw)

    def compute_mrope_position_ids(
        self,
        input_ids: torch.Tensor,
        image_grid_thw: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute 3D MRoPE position IDs ``(3, B, S)`` and ``rope_deltas`` ``(B, 1)`` for image+text inputs.

        Runs the tiny Python grouping loop on CPU and moves the result to ``input_ids.device``
        once to avoid per-sample GPU->CPU synchronization stalls.
        """
        spatial_merge_size = (
            self.visual.spatial_merge_size
            if self.visual is not None
            else int(vision_config_default["spatial_merge_size"])
        )
        out_device = input_ids.device
        ids_cpu = input_ids.detach().to(device="cpu")
        grid_cpu = image_grid_thw.detach().to(device="cpu", dtype=torch.long)
        mask_cpu = (
            attention_mask.detach().to(device="cpu", dtype=torch.bool)
            if attention_mask is not None
            else None
        )
        mm_token_type_ids = (ids_cpu == self.image_token_id).to(torch.int32)
        position_ids = torch.zeros(
            3,
            ids_cpu.shape[0],
            ids_cpu.shape[1],
            dtype=torch.long,
        )
        grid_iter = iter(grid_cpu)
        mrope_position_deltas: list[int] = []

        for batch_idx in range(ids_cpu.shape[0]):
            cur_ids = ids_cpu[batch_idx]
            cur_types = mm_token_type_ids[batch_idx]
            mask_bool: torch.Tensor | None = None
            if mask_cpu is not None:
                mask_bool = mask_cpu[batch_idx]
                cur_ids = cur_ids[mask_bool]
                cur_types = cur_types[mask_bool]

            groups: list[tuple[int, int, int]] = []
            for key, group in itertools.groupby(enumerate(cur_types.tolist()), lambda x: x[1]):
                items = list(group)
                groups.append((key, items[0][0], items[-1][0] + 1))

            current_pos = 0
            llm_pos_ids_list: list[torch.Tensor] = []
            for modality_type, start_idx, end_idx in groups:
                if modality_type == 0:
                    text_len = end_idx - start_idx
                    llm_pos_ids_list.append(
                        torch.arange(text_len, dtype=torch.long).view(1, -1).expand(3, -1)
                        + current_pos
                    )
                    current_pos += text_len
                else:
                    grid_thw = next(grid_iter)
                    llm_grid_t = int(grid_thw[0].item())
                    llm_grid_h = int(grid_thw[1].item()) // spatial_merge_size
                    llm_grid_w = int(grid_thw[2].item()) // spatial_merge_size
                    pos_t = torch.arange(llm_grid_t, dtype=torch.long) + current_pos
                    pos_h = torch.arange(llm_grid_h, dtype=torch.long) + current_pos
                    pos_w = torch.arange(llm_grid_w, dtype=torch.long) + current_pos
                    t_grid, h_grid, w_grid = torch.meshgrid(pos_t, pos_h, pos_w, indexing="ij")
                    vis_pos = torch.stack([t_grid, h_grid, w_grid], dim=0).reshape(3, -1)
                    llm_pos_ids_list.append(vis_pos)
                    current_pos = int(vis_pos.max().item()) + 1

            llm_positions = (
                torch.cat(llm_pos_ids_list, dim=1)
                if llm_pos_ids_list
                else torch.zeros((3, 0), dtype=torch.long)
            )
            if mask_bool is not None:
                position_ids[:, batch_idx, mask_bool] = llm_positions
            else:
                position_ids[:, batch_idx] = llm_positions

            max_pos = int(llm_positions.max().item()) if llm_positions.numel() > 0 else -1
            mrope_position_deltas.append(max_pos + 1 - int(cur_ids.numel()))

        rope_deltas = torch.tensor(mrope_position_deltas, dtype=torch.long).unsqueeze(1)
        return position_ids.to(device=out_device), rope_deltas.to(device=out_device)

    def _prepare_inputs(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        past_len: int = 0,
        rope_deltas: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        target_device = self.device
        input_ids_src = input_ids
        attention_mask_src = attention_mask

        # Precompute multimodal mask count & MRoPE positions on CPU before moving to MPS
        precomputed_img_count: int | None = None
        if pixel_values is not None:
            if image_grid_thw is None:
                raise ValueError("image_grid_thw must be provided when pixel_values is not None.")
            if self.visual is None:
                raise RuntimeError("VisionTower is disabled; initialize QQwen3_5 with with_vision=True.")
            if input_ids_src.device.type == "cpu":
                precomputed_img_count = int((input_ids_src == self.image_token_id).sum().item())
            if position_ids is None and input_ids_src.device.type == "cpu":
                pos_cpu, deltas_cpu = self.compute_mrope_position_ids(
                    input_ids_src,
                    image_grid_thw,
                    attention_mask=attention_mask_src,
                )
                position_ids = pos_cpu.to(target_device)
                rope_deltas = deltas_cpu.to(target_device)

        if input_ids.device != target_device:
            input_ids = input_ids.to(target_device)
        if attention_mask is not None and attention_mask.device != target_device:
            attention_mask = attention_mask.to(target_device)

        hidden_states = self.embed_tokens(input_ids)
        B, S, _ = hidden_states.shape

        if pixel_values is not None:
            image_embeds = self.encode_images(pixel_values, image_grid_thw)
            image_mask = input_ids == self.image_token_id
            n_image_tokens = (
                precomputed_img_count
                if precomputed_img_count is not None
                else int(image_mask.sum().item())
            )
            if n_image_tokens != image_embeds.shape[0]:
                raise ValueError(
                    f"Image token mismatch: prompt has {n_image_tokens} <|image_pad|> tokens "
                    f"but VisionTower produced {image_embeds.shape[0]} features."
                )
            hidden_states = hidden_states.masked_scatter(
                image_mask.unsqueeze(-1),
                image_embeds.to(device=hidden_states.device, dtype=hidden_states.dtype),
            )
            if position_ids is None:
                position_ids, rope_deltas = self.compute_mrope_position_ids(
                    input_ids,
                    image_grid_thw,
                    attention_mask=attention_mask,
                )
            elif position_ids.device != target_device:
                position_ids = position_ids.to(target_device)
        elif rope_deltas is not None:
            if position_ids is None:
                if attention_mask is None:
                    pos_1d = (
                        torch.arange(past_len, past_len + S, device=target_device, dtype=torch.long)
                        .view(1, 1, -1)
                        .expand(3, B, -1)
                    )
                else:
                    full_pos = (
                        attention_mask.to(device=target_device, dtype=torch.long).cumsum(dim=-1) - 1
                    ).clamp_min(0)
                    pos_1d = full_pos[:, -S:].view(1, B, -1).expand(3, -1, -1)
                position_ids = pos_1d + rope_deltas.to(device=target_device).view(1, B, 1)
            elif position_ids.device != target_device:
                position_ids = position_ids.to(target_device)
        else:
            if position_ids is None:
                if attention_mask is None:
                    position_ids = (
                        torch.arange(past_len, past_len + S, device=target_device)
                        .unsqueeze(0)
                        .expand(B, -1)
                    )
                else:
                    full_pos = (
                        attention_mask.to(device=target_device, dtype=torch.long).cumsum(dim=-1) - 1
                    ).clamp_min(0)
                    position_ids = full_pos[:, -S:]
            elif position_ids.device != target_device:
                position_ids = position_ids.to(target_device)

        return hidden_states, position_ids, attention_mask, rope_deltas

    @torch.no_grad()
    def forward_prefix(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        end_layer: int = 11,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        return_position_ids: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run embed_tokens (+ optional VisionTower) and frozen prefix decoder layers [0, end_layer)."""
        hidden_states, position_ids, attention_mask, _ = self._prepare_inputs(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=None,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            past_len=0,
            rope_deltas=None,
        )
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        out = self.decoder(
            hidden_states,
            position_embeddings,
            attention_mask=attention_mask,
            cache=None,
            start_layer=0,
            end_layer=end_layer,
        )
        if return_position_ids:
            return out, position_ids
        return out

    def forward_from_layer(
        self,
        hidden_states: torch.Tensor,
        start_layer: int,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Resume forward pass from cached hidden_states at decoder layer ``start_layer``."""
        target_device = self.device
        if hidden_states.device != target_device:
            hidden_states = hidden_states.to(target_device)
        if attention_mask is not None and attention_mask.device != target_device:
            attention_mask = attention_mask.to(target_device)

        B, S, _ = hidden_states.shape
        if position_ids is None:
            if attention_mask is None:
                position_ids = torch.arange(S, device=target_device).unsqueeze(0).expand(B, -1)
            else:
                full_pos = (
                    attention_mask.to(device=target_device, dtype=torch.long).cumsum(dim=-1) - 1
                ).clamp_min(0)
                position_ids = full_pos[:, -S:]
        elif position_ids.device != target_device:
            position_ids = position_ids.to(target_device)

        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        hidden_states = self.decoder(
            hidden_states,
            position_embeddings,
            attention_mask=attention_mask,
            cache=None,
            start_layer=start_layer,
        )
        hidden_states = self.norm(hidden_states)
        last_hidden = _extract_last_token(hidden_states, attention_mask)
        last_hidden = self.quantum_cua(last_hidden)
        return self.lm_head(last_hidden)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        cache: HybridCache | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        rope_deltas: torch.Tensor | None = None,
    ) -> torch.Tensor:
        past_len = cache.get_seq_length() if cache is not None else 0
        hidden_states, position_ids, attention_mask, _ = self._prepare_inputs(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            past_len=past_len,
            rope_deltas=rope_deltas,
        )
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        hidden_states = self.decoder(
            hidden_states,
            position_embeddings,
            attention_mask=attention_mask,
            cache=cache,
        )
        hidden_states = self.norm(hidden_states)
        last_hidden = _extract_last_token(hidden_states, attention_mask)
        last_hidden = self.quantum_cua(last_hidden)
        logits = self.lm_head(last_hidden)
        return logits

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        max_new_tokens: int = 32,
        eos_token_id: int | None = None,
        use_cache: bool = True,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Greedy autoregressive generation using HybridCache (KV + conv/recurrent states)."""
        target_device = self.device
        generated = input_ids.to(target_device)
        B = generated.shape[0]
        if attention_mask is not None:
            attention_mask = attention_mask.to(target_device)

        if eos_token_id is None:
            eos_token_id = self.tokenizer.eos_token_id

        rope_deltas: torch.Tensor | None = None
        if pixel_values is not None:
            if image_grid_thw is None:
                raise ValueError("image_grid_thw must be provided when pixel_values is not None.")
            _, rope_deltas = self.compute_mrope_position_ids(
                generated,
                image_grid_thw,
                attention_mask=attention_mask,
            )

        finished = torch.zeros(B, dtype=torch.bool, device=target_device)
        cache = HybridCache(len(self.decoder.layers)) if use_cache else None

        for step in range(max_new_tokens):
            model_input = generated if (cache is None or step == 0) else generated[:, -1:]
            step_pixels = pixel_values if (cache is None or step == 0) else None
            step_grid = image_grid_thw if (cache is None or step == 0) else None
            logits = self(
                model_input,
                attention_mask=attention_mask,
                cache=cache,
                pixel_values=step_pixels,
                image_grid_thw=step_grid,
                rope_deltas=rope_deltas if step_pixels is None else None,
            )
            next_token = logits.argmax(dim=-1, keepdim=True)
            if eos_token_id is not None:
                eos_fill = torch.full_like(next_token, eos_token_id)
                next_token = torch.where(finished[:, None], eos_fill, next_token)
                finished = finished | (next_token.squeeze(-1) == eos_token_id)

            generated = torch.cat([generated, next_token], dim=1)
            if attention_mask is not None:
                next_mask = torch.ones((B, 1), dtype=attention_mask.dtype, device=target_device)
                attention_mask = torch.cat([attention_mask, next_mask], dim=1)

            if eos_token_id is not None and bool(finished.all().item()):
                break

        return generated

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

        mapped: dict[str, torch.Tensor] = {}
        embed_key = "model.language_model.embed_tokens.weight"
        layers_prefix = "model.language_model.layers."
        norm_key = "model.language_model.norm.weight"
        visual_prefix = "model.visual."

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
                    elif self.visual is not None and key.startswith(visual_prefix):
                        mapped["visual." + key[len(visual_prefix):]] = f.get_tensor(key)

        missing, unexpected = self.load_state_dict(mapped, strict=False, assign=True)

        if self.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.embedding.weight
            missing = [k for k in missing if k != "lm_head.weight"]

        missing = [
            k for k in missing
            if not (k.startswith("quantum_cua.") or ".mlp_cua." in k)
        ]
        if missing or unexpected:
            raise RuntimeError(
                f"Weight loading mismatch: missing={missing}, unexpected={unexpected}"
            )

        if device is not None:
            self.to(device=torch.device(device))
            if self.tie_word_embeddings:
                self.lm_head.weight = self.embed_tokens.embedding.weight

    @classmethod
    def from_pretrained(
        cls,
        model_name: str = "Qwen/Qwen3.5-2B-Base",
        config: dict = text_config,
        cua_layers: Sequence[int] | None = DEFAULT_CUA_LAYERS,
        cua_kwargs: dict | None = None,
        quantum_cua: nn.Module | None = None,
        with_vision: bool = False,
        vision_config: dict | None = None,
        local_files_only: bool = True,
        device: str | torch.device | None = None,
    ) -> "QQwen3_5":
        target_device = get_default_device() if device is None else torch.device(device)
        model = cls(
            config=config,
            model_name=model_name,
            cua_layers=cua_layers,
            cua_kwargs=cua_kwargs,
            quantum_cua=quantum_cua,
            with_vision=with_vision,
            vision_config=vision_config,
        )
        model.load_pretrained_weights(
            model_name,
            local_files_only=local_files_only,
            device=target_device,
        )
        return model
