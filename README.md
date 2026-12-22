# QQwen-3.5-Spam
Spam detection using Qwen-3.5-2B but with a sneaky twist!

## Architecture

Text-only PyTorch implementation of `Qwen/Qwen3.5-2B-Base` (skipping the 331M vision tower and 61M checkpoint-only MTP head):

```text
input_ids (B, S)
  └─> embed_tokens          # Embedding [248320, 2048]
        └─> DecoderStack    # 24 layers: ([3x GatedDeltaNet + 1x GatedGQA] x 6)
              └─> norm      # zero-centered RMSNorm [2048]
                    └─> last non-padding token  (B, 2048)
                          └─> quantum_cua       # placeholder (nn.Identity)
                                └─> lm_head     # tied with embed_tokens -> (B, 248320)
```

- **Parameters:** `1,881,825,088` (`1.88B`) text-only — `3.51 GiB` (`bfloat16`, with `A_log` & `linear_attn.norm.weight` kept in `float32`).
- **Dimensions:** `hidden_size=2048`, `intermediate_size=6144` (`silu`), `vocab_size=248320`, `max_position_embeddings=262144`.
- **Hybrid attention (`full_attention_interval=4`):**
  - 18 `linear_attention` layers (`GatedDeltaNet`: 16 K/V heads × 128, causal depthwise `conv1d` kernel 4, `float32` recurrent state).
  - 6 `full_attention` layers (`GatedGQA`: 8 Q / 2 KV heads, `head_dim=256`, sigmoid output gate, partial 1D RoPE on `64/256` dims).

## Repository Structure

```text
.
├── layers/
│   ├── activation/
│   │   └── swiglu.py           # SwiGLUMLP (gate_proj, up_proj, down_proj with silu)
│   ├── attention/
│   │   ├── core.py             # GatedDeltaNet & GatedGQA
│   │   ├── rope.py             # partial 1D RoPE (64/256 dims), rotate_half, apply_rotary_pos_emb
│   │   └── utilities.py        # L2 norm & RecurrentGDRule (float32 delta rule)
│   └── misc/
│       ├── rmsnorm.py          # RMSNorm (zero-centered 1 + weight) & RMSNormGated
│       └── tokenization.py     # AutoTokenizer wrapper & TokenEmbedding
├── model/
│   ├── decoder.py              # DecoderLayer & DecoderStack (layers.0..23)
│   └── qwen35.py               # QQwen3_5 end-to-end model & safetensors loader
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

Load pretrained text-only weights from the local HuggingFace cache and run a forward pass:

```python
import torch
from model import QQwen3_5

model = QQwen3_5.from_pretrained("Qwen/Qwen3.5-2B-Base")  # optional: quantum_cua=YourCUA()
model.eval()

enc = model.tokenizer(
    ["The capital of France is", "Free prize! Click here to claim your"],
    padding=True,
    return_tensors="pt",
)
with torch.no_grad():
    logits = model(enc["input_ids"], attention_mask=enc["attention_mask"])  # (2, 248320)
```

## Status

- [x] Config inspector (`preflight/inspect_config.py`)
- [x] Leaf layers verified against real `Qwen/Qwen3.5-2B-Base` weights (`TokenEmbedding`, `RMSNorm`, `RMSNormGated`, `SwiGLUMLP`, `RoPE`, `RecurrentGDRule`, `GatedDeltaNet`, `GatedGQA`)
- [x] `DecoderLayer` & 24-layer `DecoderStack` (all 318 layer tensors load with `strict=True`)
- [x] End-to-end `QQwen3_5` loader & logit parity vs. HuggingFace `Qwen3_5ForCausalLM` (`cos > 0.9999`, exact top-5 match)
- [ ] Quantum CUA module (`quantum_cua` hook between final `norm` and `lm_head`)
- [ ] Spam detection fine-tuning & evaluation pipeline
