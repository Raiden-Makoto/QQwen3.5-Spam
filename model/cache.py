import torch # type: ignore


class HybridCache:
    """Cache for Qwen3.5 hybrid models:

    - Full attention layers (GatedGQA): KV cache of shape ``(B, num_kv_heads, T, head_dim)``
    - Linear attention layers (GatedDeltaNet):
        - ``conv_states``: ``(B, conv_dim, kernel_size - 1)``
        - ``recurrent_states``: ``(B, num_v_heads, head_k_dim, head_v_dim)`` in ``float32``
    """

    def __init__(self, num_layers: int):
        self.num_layers = num_layers
        self.key_cache: list[torch.Tensor | None] = [None] * num_layers
        self.value_cache: list[torch.Tensor | None] = [None] * num_layers
        self.conv_states: list[torch.Tensor | None] = [None] * num_layers
        self.recurrent_states: list[torch.Tensor | None] = [None] * num_layers
        self._seq_len: int = 0

    def get_seq_length(self) -> int:
        return self._seq_len

    def advance(self, num_tokens: int) -> None:
        self._seq_len += num_tokens

    def update_kv(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prev_k = self.key_cache[layer_idx]
        prev_v = self.value_cache[layer_idx]
        if prev_k is not None and prev_v is not None:
            k = torch.cat([prev_k, k], dim=2)
            v = torch.cat([prev_v, v], dim=2)
        self.key_cache[layer_idx] = k.detach()
        self.value_cache[layer_idx] = v.detach()
        return k, v

    def get_linear_state(
        self,
        layer_idx: int,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        return self.conv_states[layer_idx], self.recurrent_states[layer_idx]

    def update_linear_state(
        self,
        layer_idx: int,
        conv_state: torch.Tensor,
        recurrent_state: torch.Tensor,
    ) -> None:
        self.conv_states[layer_idx] = conv_state.detach()
        self.recurrent_states[layer_idx] = recurrent_state.detach()

    def reset(self) -> None:
        self.key_cache = [None] * self.num_layers
        self.value_cache = [None] * self.num_layers
        self.conv_states = [None] * self.num_layers
        self.recurrent_states = [None] * self.num_layers
        self._seq_len = 0

    def memory_bytes(self) -> int:
        total = 0
        for tensors in (self.key_cache, self.value_cache, self.conv_states, self.recurrent_states):
            for t in tensors:
                if t is not None:
                    total += t.numel() * t.element_size()
        return total
