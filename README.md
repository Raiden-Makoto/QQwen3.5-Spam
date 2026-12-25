# QQwen-3.5-Spam

Text-only PyTorch `Qwen/Qwen3.5-2B-Base` with in-block and head **Cayley Unitary Adapters (CUAs)** trained with differentiable superconducting QPU noise (Heron NAT) and evaluated on live Qiskit Aer `SamplerV2`.

## Architecture

```text
input_ids (B, S)
  └─> embed_tokens          # Embedding [248320, 2048]
        └─> DecoderStack    # 24 layers: ([3x GatedDeltaNet + 1x GatedGQA] x 6)
              │             #   in-block CUAs at layers (11, 13, 15, 17, 19, 21, 23):
              │             #   post_attention_layernorm -> mlp_cua -> SwiGLUMLP
              └─> norm      # zero-centered RMSNorm [2048]
                    └─> last non-padding token (B, 2048)
                          └─> quantum_cua   # head CUA (default on in train.py)
                                └─> lm_head # tied -> (B, 248320)
```

- **Params:** `1.88B` frozen backbone (`bf16`; `A_log`/`linear_attn.norm.weight` in `f32`) + `24,576` trainable CUA params (`8 × 3,072`, `f32`, 2-qubit `SO(4)` blocks).
- **Attention:** 18 `GatedDeltaNet` (linear, `conv1d` k=4) + 6 `GatedGQA` (8Q/2KV, `head_dim=256`, partial RoPE `64/256`).
- **HybridCache:** KV cache + `conv1d` + `f32` recurrent state (`28.28 tok/s` on MPS, `4.28×` faster than uncached).

## Cayley Unitary Adapter (CUA)

Each adapter splits the `2,048`-D vector into `512` independent `4×4` (2-qubit) orthogonal blocks, zero-initialized to the exact identity:

$$Q_n = (I + A_n)^{-1}(I - A_n), \quad A_n^\top = -A_n, \qquad y_n = |Q_n x_n| \odot \operatorname{sgn}(x_n)$$

- **Training:** exact PyTorch `f32`, or differentiable **Heron NAT** (`--train-noise-preset heron`: 1Q/2Q depolarizing + `T1` damping + asymmetric readout confusion + shot jitter; `cos=0.99983` vs. live Aer `heron`).
- **Inference:** `f64` `SO(4)` blocks compiled via `prepare_state` strictly to native gates (`rz`/`sx`/`x`/`cz` or `ecr`) on Qiskit Aer `SamplerV2` (`quantum_last_token_only=True`).
- **Noise & mitigation:** presets `ideal`, `heron`, `eagle`, `nisq_heavy` + 2-qubit assignment-matrix readout error mitigation (`layers/misc/quantum_noise.py`).

## Repository Structure

```text
.
├── data/
│   ├── loader.py               # Unified --data-dir loader (splits.json / parquet / csv / jsonl)
│   ├── phishing_screenshots.py # Curated, stratified screenshot+URL dataset
│   └── phishing_v2.py          # 4-class PhishingEmailDetectionv2.0 (deduped, zero leakage)
├── layers/
│   ├── activation/swiglu.py    # SwiGLUMLP
│   ├── attention/
│   │   ├── core.py             # GatedDeltaNet & GatedGQA
│   │   ├── rope.py             # Partial 1D RoPE
│   │   └── utilities.py        # L2, RecurrentGDRule, ChunkedGDRule
│   └── misc/
│       ├── cua.py              # CayleyUnitaryAdapter (classical, NAT, SamplerV2)
│       ├── quantum_noise.py    # Aer noise presets, NAT channel, RO mitigation
│       ├── rmsnorm.py          # RMSNorm & RMSNormGated
│       └── tokenization.py     # TokenEmbedding & tokenizer
├── model/
│   ├── cache.py                # HybridCache
│   ├── decoder.py              # DecoderLayer & sliceable DecoderStack
│   └── qwen35.py               # QQwen3_5 & safetensors loader
├── runs/
│   └── phishing_v2/            # Results (JSON + PNG tracked; .pt & cache ignored)
├── scripts/
│   ├── eval_quantum.py         # Noisy Aer SamplerV2 benchmark
│   ├── inspect_config.py       # qwen35-config.json inspector
│   ├── plot_runs.py            # Curves & C×C confusion matrices
│   └── train.py                # Regular / CUA / Heron-NAT trainer (prefix cache, RAM cap)
├── qwen35-config.json
└── requirements.txt
```

## Quick Start

```bash
# Inspect config
python3 scripts/inspect_config.py

# Train locked Candidate C Heron NAT (5k balanced train / 1k val / 1k test, 3 ep, 12 GB cap)
caffeinate -i .venv/bin/python scripts/train.py \
  --data-dir data/raw/phishing_v2 --mode cua --run-name cua_heron_tuned \
  --train-noise-preset heron --train-noise-shots 2048 --epochs 3 \
  --max-train-samples 5000 --max-eval-samples 1000 --balanced-subset \
  --no-grad-checkpointing --cache-prefix --empty-cache-every 50 --output-dir runs/phishing_v2

# Live noisy Aer SamplerV2 evaluation
caffeinate -i .venv/bin/python scripts/eval_quantum.py \
  --checkpoint runs/phishing_v2/cua_heron_tuned/best_trainable.pt \
  --presets classical ideal heron heron_mitigated eagle nisq_heavy \
  --shots 2048 --samples 32 --sampling balanced

# Regenerate plots
.venv/bin/python scripts/plot_runs.py --runs-dir runs/phishing_v2
```

## Results — Phishing Email & URL (4-Class, `n=1,000` balanced test, `seed=42`)

Deduplicated `cybersectony/PhishingEmailDetectionv2.0` (`194,870` unique rows; `5,000` balanced train, `max_length=256`, `12 GB` RAM cap). Frozen-prefix `bf16` disk caching + `--no-grad-checkpointing` + `--empty-cache-every 50` cut runtime `>2×` with bit-exact `0.0` parity (`mps ≤ 8.66 GB`).

| Model | Config | Params | Time | Loss | Acc | Macro F1 | ROC-AUC | PR-AUC |
| --- | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| Zero-Shot *(val)* | — | 0 | — | 1.1823 | 0.4870 | 0.4506 | 0.7987 | 0.5403 |
| `regular` *(ep 2)* | `RMSNorms`, `lr=5e-3` | 18,432 | 1h59m | 0.1803 | 0.9330 | 0.9329 | 0.9907 | 0.9725 |
| `cua` *(ep 2, ideal)* | 4L, `lr=5e-3` | 12,288 | 53m | 0.2550 | 0.8940 | 0.8929 | 0.9817 | 0.9490 |
| `cua_heron` *(ep 2, NAT)* | 4L, `lr=5e-3` | 12,288 | 50m | 0.2733 | 0.8860 | 0.8844 | 0.9799 | 0.9440 |
| **`cua_heron_tuned` *(ep 3, NAT)*** | **Cand. C, `lr=3e-2`** | **24,576** | **51m** | **0.1179** | **0.9510** | **0.9508** | **0.9958** | **0.9882** |
| **`cua_heron_tuned` *(noiseless)*** | **Cand. C, `lr=3e-2`** | **24,576** | — | **0.1065** | **0.9550** | **0.9549** | **0.9963** | **0.9893** |

Per-class test F1 (`250`/class): **`cua_heron_tuned` beats `regular` by `+3.8 pts` on emails** (`legit_email` `0.9135` vs `0.8755`, `phish_email` `0.9116` vs `0.8743`; URLs `0.986–0.994`). 1-epoch sweep (`1,600` train → `1,000` val) selected 2Q **Cand. C** (`0.9197` F1 / `0.9687` PR-AUC) over 3Q **D** (`0.9369` F1, deeper gate noise risk) and 18k **A/B** (`0.9067`/`0.9027`).

![Test Summary](runs/phishing_v2/plots/test_summary.png)

### Live Aer `SamplerV2` Noisy Eval (`n=32` balanced, `2048` shots, `seed=42`)

| Regime | `cua` (4L) Acc / F1 / PR-AUC | `cua_heron` (4L) Acc / F1 / PR-AUC | **`cua_heron_tuned` (Cand. C) Acc / F1 / PR-AUC** |
| --- | :---: | :---: | :---: |
| `classical` | 0.8750 / 0.8715 / 0.9709 | 0.9062 / 0.9028 / 0.9734 | **0.9688 / 0.9686 / 1.0000** |
| `ideal` (`1×2Q, d=5`) | 0.8750 / 0.8715 / 0.9709 | 0.9375 / 0.9365 / 0.9734 | **0.9375 / 0.9365 / 0.9864** |
| `heron` (`3×CZ`) | 0.8750 / 0.8715 / 0.9647 | 0.9062 / 0.9051 / 0.9761 | **0.9688 / 0.9686 / 0.9931** |
| `heron_mitigated` (`3×CZ + RO`) | 0.8750 / 0.8715 / 0.9709 | 0.9375 / 0.9365 / 0.9761 | **0.9688 / 0.9686 / 1.0000** |
| `eagle` (`3×ECR`) | 0.8750 / 0.8715 / 0.9696 | 0.9062 / 0.9051 / 0.9709 | **0.9375 / 0.9365 / 0.9864** |
| `nisq_heavy` (`3×CZ`) | 0.8750 / 0.8715 / 0.9593 | 0.9062 / 0.9051 / 0.9709 | **0.9375 / 0.9365 / 0.9965** |

![Noisy Robustness — Heron NAT Candidate C](runs/phishing_v2/plots/quantum_noise_robustness_cua_heron_tuned.png)

Training curves and baseline robustness plots are saved under `runs/phishing_v2/plots/`.

## Conclusion

- **Properly tuned CUAs beat the classical baseline:** Scaling from an under-rotated 4-layer setup (`lr=5e-3`, `rms(theta) ≈ 0.12`) to **Candidate C** (`7` in-block + `1` head CUA, `24,576` params, `lr=3e-2`, `5%` warmup) turned a `-4.0 pt` deficit into a **`+1.8 pt` Macro F1 win** over `RMSNorm` fine-tuning (`0.9508` vs. `0.9329`), driven by **`+3.8 pts` F1** on the hardest email classes (`0.913` vs. `0.875`).
- **Noise-aware training works on real gate-level noise:** Differentiable Heron NAT both regularized clean generalization (`0.9549` F1 / `0.1065` loss noiselessly) and held up under transpiled Qiskit Aer `SamplerV2` noise (`0.9688` acc / `1.0000` PR-AUC on `heron_mitigated`; `0.9375` acc even under `nisq_heavy`).
- **Practical local footprint, hardware-ready circuits:** Shallow 2-qubit `SO(4)` blocks (`3×CZ`, `depth=23`) plus frozen-prefix `bf16` caching completed 3-epoch training in **`~51 min` under `9 GB` MPS** on a laptop, ready for parallel disjoint qubit-pair execution on real 127Q–156Q IBM Heron QPUs.
