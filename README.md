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
- **Quantum inference path (`use_quantum=True`):** builds `float64` `SO(4)` blocks, prepares amplitudes via pure unitary `prepare_state`, executes all 512 2-qubit circuits in one batched raw Qiskit `SamplerV2` run, and reconstructs `sqrt(p) * ||x_n|| * sgn(x_n)`.
- **Realistic QPU noise simulation (`layers/misc/quantum_noise.py`):** superconducting hardware presets (`ideal`, `heron`, `eagle`, `nisq_heavy`) with native basis-gate decomposition (`rz`/`sx`/`x`/`cz` or `rz`/`sx`/`x`/`ecr`), 1Q/2Q depolarizing errors, `T1`/`T2` thermal relaxation decoherence, asymmetric readout errors, `noise_scale` sweeps, and 2-qubit confusion-matrix readout error mitigation.
- **`quantum_last_token_only=True`:** optional fast prefill mode that runs classical math on prefix tokens and live `SamplerV2` on the decision token (and on every `S == 1` cached decode step).

## Repository Structure

```text
.
├── data/
│   └── sms_spam.py             # Deduplicated UCI SMS Spam dataset & power-of-2 bucketed dataloaders
├── layers/
│   ├── activation/
│   │   └── swiglu.py           # SwiGLUMLP (gate_proj, up_proj, down_proj with silu)
│   ├── attention/
│   │   ├── core.py             # GatedDeltaNet & GatedGQA (with cache support)
│   │   ├── rope.py             # partial 1D RoPE (64/256 dims), rotate_half, apply_rotary_pos_emb
│   │   └── utilities.py        # L2 norm, RecurrentGDRule & ChunkedGDRule (WY/UT parallel scan)
│   └── misc/
│       ├── cua.py              # CayleyUnitaryAdapter (PyTorch Cayley + raw Qiskit SamplerV2)
│       ├── quantum_noise.py    # Superconducting QPU noise presets & 2Q readout mitigation
│       ├── rmsnorm.py          # RMSNorm (zero-centered 1 + weight) & RMSNormGated
│       └── tokenization.py     # AutoTokenizer wrapper & TokenEmbedding
├── model/
│   ├── cache.py                # HybridCache (KV + conv1d + recurrent state cache)
│   ├── decoder.py              # DecoderLayer (with mlp_cua, grad ckpt) & DecoderStack (layers.0..23)
│   └── qwen35.py               # QQwen3_5, MPS/CUDA/CPU auto-device, generate(), safetensors loader
├── runs/
│   ├── sms_spam/               # v1 binary UCI SMS Spam results (plots + JSON tracked)
│   └── phishing_v2/            # v2 4-class phishing email/URL results (plots + JSON tracked)
├── scripts/
│   ├── eval_quantum.py         # Stratified noisy-vs-ideal SamplerV2 benchmark & robustness plot
│   ├── inspect_config.py       # Inspect qwen35-config.json (shapes, blocks, param counts)
│   ├── plot_runs.py            # Training curves & test summary plots
│   └── train.py                # Regular vs CUA training loop (RAM-capped, checkpointed, bucketed)
├── qwen35-config.json          # Local copy of Qwen/Qwen3.5-2B-Base config.json
└── requirements.txt
```

## Quick Start

Inspect the model config and layer breakdown (stdlib-only; vision encoder omitted by default):

```bash
python3 scripts/inspect_config.py
python3 scripts/inspect_config.py --vision         # include vision tower breakdown
python3 scripts/inspect_config.py --expand-layers  # print all 24 layers individually
```

Train regular vs. CUA models and benchmark the trained CUA checkpoint across realistic noisy Aer QPU presets:

```bash
# Train both baselines (3 epochs, MPS RAM capped at 13.5 GB)
.venv/bin/python scripts/train.py --mode both --epochs 3 --max-ram-gb 13.5

# Evaluate trained CUA checkpoint under realistic superconducting QPU noise
.venv/bin/python scripts/eval_quantum.py \
  --checkpoint runs/sms_spam/cua/best_trainable.pt \
  --presets classical ideal heron heron_mitigated eagle nisq_heavy \
  --shots 2048 --samples 32 --sampling balanced
```

Load pretrained text-only weights and toggle realistic noisy `SamplerV2` inference in Python:

```python
import torch
from layers.misc import make_noisy_sampler
from model import QQwen3_5

model = QQwen3_5.from_pretrained("Qwen/Qwen3.5-2B-Base")
model.eval()
enc = model.tokenizer("The capital of France is", return_tensors="pt")

# Switch all 4 in-block CUAs to IBM Heron r2 noisy SamplerV2 (+ readout mitigation)
q_cfg = make_noisy_sampler(preset="heron", shots=2048, readout_mitigation=True)
model.set_quantum_mode(True, quantum_last_token_only=True, **q_cfg["cua_kwargs"])
with torch.no_grad():
    logits = model(enc["input_ids"])  # (1, 248320)
```

## Realistic Noisy Quantum Benchmark (v1: UCI SMS Spam)

Evaluated on the trained `runs/sms_spam/cua/best_trainable.pt` checkpoint (`n=32` balanced test messages: 16 Ham / 16 Spam, `2048` shots, `quantum_last_token_only=True`, `seed=42`):

| Regime | Acc | F1 | PR-AUC | Classical Agree | Logit Cos Sim | Spam Prob MAE | 2Q / Depth |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `classical` | 1.0000 | 1.0000 | 1.0000 | 100.0% | 1.0000 | 0.0000 | - |
| `ideal` | 1.0000 | 1.0000 | 1.0000 | 100.0% | 1.0000 | 0.0005 | 1 / 5 |
| `heron` (CZ) | 1.0000 | 1.0000 | 1.0000 | 100.0% | 0.9994 | 0.0050 | 3 / 23 |
| `heron_mitigated` (CZ + RO) | 1.0000 | 1.0000 | 1.0000 | 100.0% | 0.9999 | 0.0017 | 3 / 23 |
| `eagle` (ECR) | 1.0000 | 1.0000 | 1.0000 | 100.0% | 0.9980 | 0.0129 | 3 / 23 |
| `nisq_heavy` (CZ) | 1.0000 | 1.0000 | 1.0000 | 100.0% | 0.9949 | 0.0405 | 3 / 23 |

## Status

- [x] Config inspector (`scripts/inspect_config.py`)
- [x] Leaf layers verified against real `Qwen/Qwen3.5-2B-Base` weights (`TokenEmbedding`, `RMSNorm`, `RMSNormGated`, `SwiGLUMLP`, `RoPE`, `RecurrentGDRule`, `ChunkedGDRule`, `GatedDeltaNet`, `GatedGQA`)
- [x] `DecoderLayer` & 24-layer `DecoderStack` (all 318 layer tensors load with `strict=True`, gradient checkpointing supported)
- [x] End-to-end `QQwen3_5` loader & logit parity vs. HuggingFace `Qwen3_5ForCausalLM` (`cos > 0.9999`, exact top-5 match)
- [x] Apple Silicon **MPS** backend + **`HybridCache`** (`28.28 tok/s`, `4.28×` faster than uncached MPS, identical token IDs on single & left-padded batch generation)
- [x] In-block **`CayleyUnitaryAdapter`** (`layers (11, 15, 19, 23)`, `12,288` trainable params, step-0 exact identity)
- [x] v1 UCI SMS Spam 3-epoch runs (`runs/sms_spam/`: `regular` F1 `0.9630` / PR-AUC `0.9958`; `cua` F1 `0.9552` / PR-AUC `0.9929`)
- [x] v2 4-class Phishing Email & URL 3-epoch runs (`runs/phishing_v2/`: `regular` Macro F1 `0.9329` / PR-AUC `0.9725`; `cua` Macro F1 `0.8929` / PR-AUC `0.9490`)
- [x] Realistic noisy Qiskit Aer `SamplerV2` simulation (`ideal`, `heron`, `eagle`, `nisq_heavy`), native basis-gate decomposition, 2Q readout mitigation, and stratified robustness benchmark (`scripts/eval_quantum.py`)
