# QQwen-3.5-Spam
Spam detection using Qwen-3.5-2B but with a sneaky twist!

## Architecture

Text-only PyTorch implementation of `Qwen/Qwen3.5-2B-Base` (skipping the 331M vision tower and 61M checkpoint-only MTP head), with in-block **Cayley Unitary Adapters (CUAs)** injected right before `SwiGLUMLP`, hybrid KV/state caching (`HybridCache`), and automatic device placement (`mps > cuda > cpu`):

```text
input_ids (B, S)
  └─> embed_tokens          # Embedding [248320, 2048]
        └─> DecoderStack    # 24 layers: ([3x GatedDeltaNet + 1x GatedGQA] x 6)
              │             #   in-block CUAs at layers (11, 15, 19, 23):
              │             #   post_attention_layernorm -> mlp_cua -> SwiGLUMLP
              └─> norm      # zero-centered RMSNorm [2048]
                    └─> last non-padding token  (B, 2048)
                          └─> quantum_cua       # optional head hook (default: nn.Identity)
                                └─> lm_head     # tied with embed_tokens -> (B, 248320)
```

- **Parameters:** `1,881,825,088` (`1.88B`) frozen text backbone (`3.51 GiB` in `bfloat16`, with `A_log` & `linear_attn.norm.weight` kept in `float32`) + **`12,288` trainable CUA parameters** (`4 × 3,072`, `float32`).
- **Dimensions:** `hidden_size=2048`, `intermediate_size=6144` (`silu`), `vocab_size=248320`, `max_position_embeddings=262144`.
- **Hybrid attention (`full_attention_interval=4`):**
  - 18 `linear_attention` layers (`GatedDeltaNet`: 16 K/V heads × 128, causal depthwise `conv1d` kernel 4, `float32` recurrent state).
  - 6 `full_attention` layers (`GatedGQA`: 8 Q / 2 KV heads, `head_dim=256`, sigmoid output gate, partial 1D RoPE on `64/256` dims).
- **Hybrid cache (`HybridCache`):** caches KV tensors `(B, 2, T, 256)` for the 6 `GatedGQA` layers alongside causal `conv1d` states `(B, 6144, 3)` and `float32` recurrent states `(B, 16, 128, 128)` for the 18 `GatedDeltaNet` layers (`18.88 MiB` for `B=1, T=21`).

## Cayley Unitary Adapter (CUA)

Each `CayleyUnitaryAdapter` (`layers/misc/cua.py`) splits the 2,048-D hidden state into `512` independent `4×4` (2-qubit) orthogonal blocks parameterized via the Cayley transform of skew-symmetric matrices (`512 × 6 = 3,072` params/layer, zero-initialized so `Q = I` and `cua(x) = x` at step 0):

$$Q_n = (I + A_n)^{-1}(I - A_n), \quad A_n^\top = -A_n, \qquad y_n = |Q_n x_n| \odot \operatorname{sgn}(x_n)$$

- **Classical training path (`use_quantum=False`):** exact PyTorch math in `float32` (trains all 512 blocks in milliseconds with standard autograd).
- **Quantum inference path (`use_quantum=True`):** builds `float64` `SO(4)` blocks, executes all 512 2-qubit circuits in one batched raw Qiskit `SamplerV2` run, and reconstructs `sqrt(p) * ||x_n|| * sgn(x_n)`.
- **`quantum_last_token_only=True`:** optional fast prefill mode that runs classical math on prefix tokens and live `SamplerV2` on the decision token (and on every `S == 1` cached decode step).

## Repository Structure

```text
.
├── layers/
│   ├── activation/
│   │   └── swiglu.py           # SwiGLUMLP (gate_proj, up_proj, down_proj with silu)
│   ├── attention/
│   │   ├── core.py             # GatedDeltaNet & GatedGQA (with cache support)
│   │   ├── rope.py             # partial 1D RoPE (64/256 dims), rotate_half, apply_rotary_pos_emb
│   │   └── utilities.py        # L2 norm & RecurrentGDRule (float32 delta rule)
│   └── misc/
│       ├── cua.py              # CayleyUnitaryAdapter (PyTorch Cayley + raw Qiskit SamplerV2)
│       ├── rmsnorm.py          # RMSNorm (zero-centered 1 + weight) & RMSNormGated
│       └── tokenization.py     # AutoTokenizer wrapper & TokenEmbedding
├── model/
│   ├── cache.py                # HybridCache (KV + conv1d + recurrent state cache)
│   ├── decoder.py              # DecoderLayer (with mlp_cua) & DecoderStack (layers.0..23)
│   └── qwen35.py               # QQwen3_5, MPS/CUDA/CPU auto-device, generate(), safetensors loader
├── preflight/
│   └── inspect_config.py       # Inspect qwen35-config.json (shapes, blocks, param counts)
├── qwen35-config.json          # Local copy of Qwen/Qwen3.5-2B-Base config.json
└── requirements.txt
```

## Quick Start

Inspect the model config and layer breakdown (stdlib-only; vision encoder omitted by default):

```bash
python3 preflight/inspect_config.py
python3 preflight/inspect_config.py --vision         # include vision tower breakdown
python3 preflight/inspect_config.py --expand-layers  # print all 24 layers individually
```

Load pretrained text-only weights (auto-selects `mps` / `cuda` / `cpu`), run cached generation, train the 4 in-block CUAs classically, and toggle live Qiskit `SamplerV2` inference:

```python
import torch
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import SamplerV2
from model import QQwen3_5

# Defaults to in-block CUAs at layers (11, 15, 19, 23) — 12,288 trainable params
model = QQwen3_5.from_pretrained("Qwen/Qwen3.5-2B-Base")
trainable = model.freeze_backbone()
optimizer = torch.optim.AdamW(model.cua_parameters(), lr=5e-2)

# Cached greedy generation on MPS
model.eval()
enc = model.tokenizer("The capital of France is", return_tensors="pt")
out_ids = model.generate(enc["input_ids"], max_new_tokens=16, use_cache=True)
print(model.tokenizer.decode(out_ids[0]))

# After classical CUA training, switch all 4 in-block CUAs to live raw SamplerV2:
model.set_quantum_mode(
    True,
    shots=4096,
    sampler=SamplerV2(),
    backend=AerSimulator(),
    quantum_last_token_only=True,
)
with torch.no_grad():
    logits = model(enc["input_ids"])  # (1, 248320)
```

## Status

- [x] Config inspector (`preflight/inspect_config.py`)
- [x] Leaf layers verified against real `Qwen/Qwen3.5-2B-Base` weights (`TokenEmbedding`, `RMSNorm`, `RMSNormGated`, `SwiGLUMLP`, `RoPE`, `RecurrentGDRule`, `GatedDeltaNet`, `GatedGQA`)
- [x] `DecoderLayer` & 24-layer `DecoderStack` (all 318 layer tensors load with `strict=True`)
- [x] End-to-end `QQwen3_5` loader & logit parity vs. HuggingFace `Qwen3_5ForCausalLM` (`cos > 0.9999`, exact top-5 match)
- [x] Apple Silicon **MPS** backend + **`HybridCache`** (`28.28 tok/s`, `4.28×` faster than uncached MPS, identical token IDs on single & left-padded batch generation)
- [x] In-block **`CayleyUnitaryAdapter`** (`layers (11, 15, 19, 23)`, `12,288` trainable params, step-0 exact identity, `0.45s/step` `AdamW` training on MPS, live 4× `SamplerV2` parity `cos = 0.9988`)
- [ ] Spam detection dataset training, benchmarking, and evaluation pipeline
