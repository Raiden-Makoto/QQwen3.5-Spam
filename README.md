# QQwen-3.5-Spam
Spam detection using Qwen-3.5-2B but with a sneaky twist!

## Architecture

Text-only PyTorch implementation of `Qwen/Qwen3.5-2B-Base` (skipping the 331M vision tower and 61M checkpoint-only MTP head), with in-block **Cayley Unitary Adapters (CUAs)** injected right before `SwiGLUMLP`, hybrid KV/state caching (`HybridCache`), and automatic device placement (`mps > cuda > cpu`):

```text
input_ids (B, S)
  └─> embed_tokens          # Embedding [248320, 2048]
        └─> DecoderStack    # 24 layers: ([3x GatedDeltaNet + 1x GatedGQA] x 6)
              │             #   in-block CUAs at layers (11, 13, 15, 17, 19, 21, 23):
              │             #   post_attention_layernorm -> mlp_cua -> SwiGLUMLP
              └─> norm      # zero-centered RMSNorm [2048]
                    └─> last non-padding token  (B, 2048)
                          └─> quantum_cua       # head CUA (enabled by default in train.py)
                                └─> lm_head     # tied with embed_tokens -> (B, 248320)
```

- **Parameters:** `1,881,825,088` (`1.88B`) frozen text backbone (`3.51 GiB` in `bfloat16`, with `A_log` & `linear_attn.norm.weight` kept in `float32`) + **`24,576` trainable CUA parameters** in the locked **Candidate C** config (`7` in-block + `1` head = `8 × 3,072`, `float32`, 2-qubit `SO(4)` blocks).
- **Dimensions:** `hidden_size=2048`, `intermediate_size=6144` (`silu`), `vocab_size=248320`, `max_position_embeddings=262144`.
- **Hybrid attention (`full_attention_interval=4`):**
  - 18 `linear_attention` layers (`GatedDeltaNet`: 16 K/V heads × 128, causal depthwise `conv1d` kernel 4, `float32` recurrent state).
  - 6 `full_attention` layers (`GatedGQA`: 8 Q / 2 KV heads, `head_dim=256`, sigmoid output gate, partial 1D RoPE on `64/256` dims).
- **Hybrid cache (`HybridCache`):** caches KV tensors `(B, 2, T, 256)` for the 6 `GatedGQA` layers alongside causal `conv1d` states `(B, 6144, 3)` and `float32` recurrent states `(B, 16, 128, 128)` for the 18 `GatedDeltaNet` layers (`18.88 MiB` for `B=1, T=21`).

## Cayley Unitary Adapter (CUA)

Each `CayleyUnitaryAdapter` (`layers/misc/cua.py`) splits the 2,048-D hidden state into `512` independent `4×4` (2-qubit) orthogonal blocks parameterized via the Cayley transform of skew-symmetric matrices (`512 × 6 = 3,072` params/layer, zero-initialized so `Q = I` and `cua(x) = x` at step 0):

$$Q_n = (I + A_n)^{-1}(I - A_n), \quad A_n^\top = -A_n, \qquad y_n = |Q_n x_n| \odot \operatorname{sgn}(x_n)$$

- **Classical training path (`use_quantum=False`):** exact PyTorch math in `float32` (trains all 512 blocks in milliseconds with standard autograd).
- **Differentiable Heron noise-aware training (NAT):** `set_classical_noise("heron", shots=2048)` injects an analytical differentiable 2-qubit channel (1Q/2Q depolarizing + `T1` amplitude damping + asymmetric readout confusion + finite-shot jitter in `train()` mode; `cos_sim=0.99983` vs. live Qiskit Aer `heron`).
- **Quantum inference path (`use_quantum=True`):** builds `float64` `SO(4)` blocks, prepares amplitudes via pure unitary `prepare_state`, executes all 512 2-qubit circuits in one batched raw Qiskit `SamplerV2` run, and reconstructs `sqrt(p) * ||x_n|| * sgn(x_n)`.
- **Realistic QPU noise simulation (`layers/misc/quantum_noise.py`):** superconducting hardware presets (`ideal`, `heron`, `eagle`, `nisq_heavy`) with native basis-gate decomposition (`rz`/`sx`/`x`/`cz` or `rz`/`sx`/`x`/`ecr`), 1Q/2Q depolarizing errors, `T1`/`T2` thermal relaxation decoherence, asymmetric readout errors, `noise_scale` sweeps, and 2-qubit confusion-matrix readout error mitigation.
- **`quantum_last_token_only=True`:** optional fast prefill mode that runs classical math on prefix tokens and live `SamplerV2` on the decision token (and on every `S == 1` cached decode step).

## Repository Structure

```text
.
├── data/
│   ├── phishing_v2.py          # v2 4-class PhishingEmailDetectionv2.0 loader (zero-leakage dedup)
│   └── sms_spam.py             # v1 binary UCI SMS Spam dataset & power-of-2 bucketed dataloaders
├── layers/
│   ├── activation/
│   │   └── swiglu.py           # SwiGLUMLP (gate_proj, up_proj, down_proj with silu)
│   ├── attention/
│   │   ├── core.py             # GatedDeltaNet & GatedGQA (with cache support)
│   │   ├── rope.py             # partial 1D RoPE (64/256 dims), rotate_half, apply_rotary_pos_emb
│   │   └── utilities.py        # L2 norm, RecurrentGDRule & ChunkedGDRule (WY/UT parallel scan)
│   └── misc/
│       ├── cua.py              # CayleyUnitaryAdapter (PyTorch Cayley, NAT, & raw Qiskit SamplerV2)
│       ├── quantum_noise.py    # Superconducting QPU presets, differentiable NAT channel & RO mitigation
│       ├── rmsnorm.py          # RMSNorm (zero-centered 1 + weight) & RMSNormGated
│       └── tokenization.py     # AutoTokenizer wrapper & TokenEmbedding
├── model/
│   ├── cache.py                # HybridCache (KV + conv1d + recurrent state cache)
│   ├── decoder.py              # DecoderLayer (with mlp_cua) & DecoderStack (sliceable prefix exec)
│   └── qwen35.py               # QQwen3_5, MPS/CUDA/CPU auto-device, generate(), safetensors loader
├── runs/
│   ├── sms_spam/               # v1 binary UCI SMS Spam results (regular, cua, plots + JSON tracked)
│   └── phishing_v2/            # v2 4-class results (regular, cua, cua_heron, plots + JSON tracked)
├── scripts/
│   ├── eval_quantum.py         # Stratified noisy-vs-ideal SamplerV2 benchmark & robustness plot
│   ├── inspect_config.py       # Inspect qwen35-config.json (shapes, blocks, param counts)
│   ├── plot_runs.py            # Multi-model training curves & C×C confusion matrix plots
│   └── train.py                # Regular / CUA / Heron-NAT training (prefix cache, RAM cap, buckets)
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

Train `regular`, ideal `cua`, and Heron noise-aware `cua_heron` on `phishing_v2` (with fast frozen-prefix caching, no checkpointing, and reduced MPS cache emptying — `>2×` faster wall-clock while staying under `12 GB`):

```bash
# Train locked Candidate C ideal CUA (layers [11,13,15,17,19,21,23] + head CUA,
# 24,576 params, default lr=3e-2, 5% warmup, max RAM 12.0 GB)
caffeinate -i .venv/bin/python scripts/train.py \
  --dataset phishing_v2 --mode cua --run-name cua_tuned --epochs 3 \
  --max-train-samples 5000 --max-eval-samples 1000 --balanced-subset \
  --no-grad-checkpointing --cache-prefix --empty-cache-every 50 --output-dir runs/phishing_v2

# Train locked Candidate C Heron noise-aware CUA (reuses runs/phishing_v2/prefix_cache/)
caffeinate -i .venv/bin/python scripts/train.py \
  --dataset phishing_v2 --mode cua --run-name cua_heron_tuned \
  --train-noise-preset heron --train-noise-shots 2048 --epochs 3 \
  --max-train-samples 5000 --max-eval-samples 1000 --balanced-subset \
  --no-grad-checkpointing --cache-prefix --empty-cache-every 50 --output-dir runs/phishing_v2

# Evaluate trained CUA checkpoint under realistic superconducting QPU noise
caffeinate -i .venv/bin/python scripts/eval_quantum.py \
  --checkpoint runs/phishing_v2/cua_heron/best_trainable.pt \
  --presets classical ideal heron heron_mitigated eagle nisq_heavy \
  --shots 2048 --samples 32 --sampling balanced
```

Load pretrained text-only weights and toggle realistic noisy `SamplerV2` inference in Python:

```python
import torch
from layers.misc import CayleyUnitaryAdapter, make_noisy_sampler
from model import QQwen3_5

# Locked Candidate C defaults: layers (11, 13, 15, 17, 19, 21, 23) + head CUA (24,576 params)
model = QQwen3_5.from_pretrained("Qwen/Qwen3.5-2B-Base", quantum_cua=CayleyUnitaryAdapter())
model.eval()
enc = model.tokenizer("The capital of France is", return_tensors="pt")

# Switch all 8 CUAs (7 in-block + 1 head) to IBM Heron r2 noisy SamplerV2 (+ readout mitigation)
q_cfg = make_noisy_sampler(preset="heron", shots=2048, readout_mitigation=True)
model.set_quantum_mode(True, quantum_last_token_only=True, **q_cfg["cua_kwargs"])
with torch.no_grad():
    logits = model(enc["input_ids"])  # (1, 248320)
```

## Results: v2 — Phishing Email & URL Detection (4-Class)

Evaluated on deduplicated `cybersectony/PhishingEmailDetectionv2.0` (`194,870` unique rows; zero cross-split leakage; `5,000` balanced train: `1,250`/class, `1,000` balanced val, `1,000` balanced test, `max_length=256`, `seed=42`, `12 GB` RAM cap):

| Model / Eval | Config | Params | Runtime | Test Loss | Acc | Macro F1 | ROC-AUC | PR-AUC |
| --- | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| Zero-Shot *(val)* | — | 0 | — | 1.1823 | 0.4870 | 0.4506 | 0.7987 | 0.5403 |
| `regular` *(ep 2)* | `RMSNorms`, `lr=5e-3` | 18,432 | 1h59m39s | 0.1803 | 0.9330 | 0.9329 | 0.9907 | 0.9725 |
| `cua` *(ep 2, ideal)* | 4-layer, `lr=5e-3` | 12,288 | 53m34s | 0.2550 | 0.8940 | 0.8929 | 0.9817 | 0.9490 |
| `cua_heron` *(ep 2, NAT)* | 4-layer, `lr=5e-3` | 12,288 | 50m14s | 0.2733 | 0.8860 | 0.8844 | 0.9799 | 0.9440 |
| **`cua_heron_tuned` *(ep 3, NAT)*** | **Cand. C, `lr=3e-2`** | **24,576** | **51m01s** | **0.1179** | **0.9510** | **0.9508** | **0.9958** | **0.9882** |
| **`cua_heron_tuned` *(noiseless eval)*** | **Cand. C, `lr=3e-2`** | **24,576** | — | **0.1065** | **0.9550** | **0.9549** | **0.9963** | **0.9893** |

Per-class test F1 (`250`/class): **`cua_heron_tuned` beats `regular` by `+3.8 pts` on emails** (`legit_email` `0.9135` vs `0.8755`, `phish_email` `0.9116` vs `0.8743`; noiseless eval `0.9163` / `0.9172`) while matching/exceeding `~99%` F1 on URLs.

> **Speedup:** Disabling gradient checkpointing (`bs=4`), caching frozen layers `0..10` to disk (`bf16` memmap, bit-exact `0.000000e+00` forward/backward parity), and emptying MPS cache every 50 steps cut 3-epoch runtime by **`>2×`** (`1h59m` → `50–53m`, `1.76×` faster per epoch) while staying well under `12 GB` (`mps ≤ 8.32 GB`, `rss ≤ 1.88 GB`).

![v2 Training Curves](runs/phishing_v2/plots/training_curves.png)
![v2 Test Summary](runs/phishing_v2/plots/test_summary.png)

### Live Qiskit Aer `SamplerV2` Noisy Evaluation (`n=32` balanced = `8`/class, `2048` shots, `seed=42`)

| Regime | `cua` (4L) Acc / F1 / PR-AUC | `cua_heron` (4L) Acc / F1 / PR-AUC | **`cua_heron_tuned` (Cand. C) Acc / F1 / PR-AUC** |
| --- | :---: | :---: | :---: |
| `classical` | 0.8750 / 0.8715 / 0.9709 | 0.9062 / 0.9028 / 0.9734 | **0.9688 / 0.9686 / 1.0000** |
| `ideal` (`1×2Q, d=5`) | 0.8750 / 0.8715 / 0.9709 | 0.9375 / 0.9365 / 0.9734 | **0.9375 / 0.9365 / 0.9864** |
| `heron` (`3×CZ`) | 0.8750 / 0.8715 / 0.9647 | 0.9062 / 0.9051 / 0.9761 | **0.9688 / 0.9686 / 0.9931** |
| `heron_mitigated` (`3×CZ + RO`) | 0.8750 / 0.8715 / 0.9709 | 0.9375 / 0.9365 / 0.9761 | **0.9688 / 0.9686 / 1.0000** |
| `eagle` (`3×ECR`) | 0.8750 / 0.8715 / 0.9696 | 0.9062 / 0.9051 / 0.9709 | **0.9375 / 0.9365 / 0.9864** |
| `nisq_heavy` (`3×CZ`) | 0.8750 / 0.8715 / 0.9593 | 0.9062 / 0.9051 / 0.9709 | **0.9375 / 0.9365 / 0.9965** |

![v2 Noisy Robustness — Ideal CUA (4L)](runs/phishing_v2/plots/quantum_noise_robustness_cua.png)
![v2 Noisy Robustness — Heron NAT CUA (4L)](runs/phishing_v2/plots/quantum_noise_robustness_cua_heron.png)
![v2 Noisy Robustness — Heron NAT Candidate C](runs/phishing_v2/plots/quantum_noise_robustness_cua_heron_tuned.png)

### CUA Hyperparameter Sweep (1 Epoch, `1,600` Train → `1,000` Val)

Checkpoint diagnostics showed the initial `cua` run under-rotated (`rms(theta) = 0.11–0.14`, `max |theta| ≤ 0.49`) and lacked a final head CUA (where `regular`'s `norm.weight` had its largest update, `delta_rms=0.2910`). A 1-epoch cached-prefix sweep (`5%` warmup, `max_ram=12.0 GB`) found:

| Candidate | Config | Params | Val Loss | Val Acc | Val Macro F1 | Val PR-AUC | `theta` RMS / Max | Time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **A** | `[11,15,19,21,23]` + head, 2Q, `lr=2e-2` | 18,432 | 0.2294 | 0.9070 | 0.9067 | 0.9564 | `0.12 / 0.52` | 5.6m |
| **B** | `[11,15,19,21,23]` + head, 2Q, `lr=5e-2` | 18,432 | 0.2454 | 0.9030 | 0.9027 | 0.9493 | `0.29 / 1.19` | 5.6m |
| **C (Locked)** | `[11,13,15,17,19,21,23]` + head, 2Q, `lr=3e-2` | 24,576 | **0.1939** | **0.9200** | **0.9197** | **0.9687** | `0.18 / 0.72` | 6.1m |
| **D** | `[11,15,19,23]` + head, 3Q (`block=8`), `lr=3e-2` | 35,840 | 0.1779 | 0.9370 | 0.9369 | 0.9755 | `0.19 / 0.72` | 5.6m |

Candidate **C** was locked in as the default config: it already beats 3-epoch `regular`'s best validation PR-AUC (`0.9687` vs. `0.9672`) on 1/9th the training updates while keeping shallow **2-qubit (`3×CZ`, depth ~25)** circuits to avoid deeper 3-qubit gate-noise degradation on real QPU hardware.

## Results: v1 — UCI SMS Spam (Binary Archive)

Evaluated on deduplicated `SMSSpamCollection` (`4,136` train / `517` val / `518` test, `3` epochs): `regular` achieved test F1 `0.9630` / PR-AUC `0.9958`; `cua` achieved test F1 `0.9552` / PR-AUC `0.9929`. Live Aer `SamplerV2` robustness on `runs/sms_spam/cua/best_trainable.pt` (`n=32` balanced, `2048` shots, `seed=42`):

| Regime | Acc | F1 | PR-AUC | Classical Agree | Logit Cos Sim | Spam Prob MAE | 2Q / Depth |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `classical` | 1.0000 | 1.0000 | 1.0000 | 100.0% | 1.0000 | 0.0000 | - |
| `ideal` | 1.0000 | 1.0000 | 1.0000 | 100.0% | 1.0000 | 0.0005 | 1 / 5 |
| `heron` (CZ) | 1.0000 | 1.0000 | 1.0000 | 100.0% | 0.9994 | 0.0050 | 3 / 23 |
| `heron_mitigated` (CZ + RO) | 1.0000 | 1.0000 | 1.0000 | 100.0% | 0.9999 | 0.0017 | 3 / 23 |
| `eagle` (ECR) | 1.0000 | 1.0000 | 1.0000 | 100.0% | 0.9980 | 0.0129 | 3 / 23 |
| `nisq_heavy` (CZ) | 1.0000 | 1.0000 | 1.0000 | 100.0% | 0.9949 | 0.0405 | 3 / 23 |

![v1 Training Curves](runs/sms_spam/plots/training_curves.png)
![v1 Test Summary](runs/sms_spam/plots/test_summary.png)
![v1 Noisy Robustness](runs/sms_spam/plots/quantum_noise_robustness.png)

## Status

- [x] Config inspector (`scripts/inspect_config.py`)
- [x] Leaf layers verified against real `Qwen/Qwen3.5-2B-Base` weights (`TokenEmbedding`, `RMSNorm`, `RMSNormGated`, `SwiGLUMLP`, `RoPE`, `RecurrentGDRule`, `ChunkedGDRule`, `GatedDeltaNet`, `GatedGQA`)
- [x] `DecoderLayer` & 24-layer `DecoderStack` (all 318 layer tensors load with `strict=True`, gradient checkpointing & sliceable prefix execution)
- [x] End-to-end `QQwen3_5` loader & logit parity vs. HuggingFace `Qwen3_5ForCausalLM` (`cos > 0.9999`, exact top-5 match)
- [x] Apple Silicon **MPS** backend + **`HybridCache`** (`28.28 tok/s`, `4.28×` faster than uncached MPS) + frozen-prefix `bf16` disk caching (`>2×` faster training, bit-exact `0.0` parity)
- [x] In-block + head **`CayleyUnitaryAdapter`** locked to **Candidate C** (`layers (11, 13, 15, 17, 19, 21, 23)` + `quantum_cua`, `24,576` trainable params, 2-qubit `SO(4)`, default `lr=3e-2`, `5%` warmup)
- [x] v1 UCI SMS Spam 3-epoch runs (`runs/sms_spam/`) & noisy Aer evaluation
- [x] v2 4-class Phishing Email & URL baseline 3-epoch runs (`runs/phishing_v2/`: `regular`, 4-layer `cua`, 4-layer `cua_heron`)
- [x] Differentiable **Heron Noise-Aware Training (NAT)** (`--train-noise-preset heron`) + live noisy Qiskit Aer `SamplerV2` robustness suite (`ideal`, `heron`, `heron_mitigated`, `eagle`, `nisq_heavy`)
- [x] 4-candidate CUA hyperparameter sweep & **Candidate C** config lock-in
- [x] Full 3-epoch **Heron NAT Candidate C (`cua_heron_tuned`)** run (`0.9508` Macro F1 / `0.9882` PR-AUC, beating `regular` by `+1.8 pts` F1 and `+3.8 pts` on emails) + live Aer `SamplerV2` evaluation (`0.9688` acc / `1.0000` PR-AUC on `heron_mitigated`)
- [ ] Real IBM Quantum hardware execution (parallel disjoint coupled-pair tiling on Heron/Eagle)
