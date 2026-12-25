# QQwen-3.5-Spam

PyTorch `Qwen/Qwen3.5-2B-Base` (text and optional vision tower) with 2-qubit **Cayley Unitary Adapters (CUAs)** trained under differentiable superconducting noise (Heron NAT) and evaluated on a pure-PyTorch density-matrix simulator (optional live Qiskit Aer fallback).

## Architecture

```text
[pixel_values -> VisionTower (24x ViT + 2x2 merger)]   # optional (with_vision=True)
input_ids (B, S)
  └─> embed_tokens          # [248320, 2048] (+ spliced <|image_pad|> slots)
        └─> DecoderStack    # 24 layers: ([3x GatedDeltaNet + 1x GatedGQA] x 6), 3D MRoPE
              │             #   in-block CUAs at layers [11, 13, 15, 17, 19, 21, 23]:
              │             #   post_attention_layernorm -> mlp_cua -> SwiGLUMLP
              └─> norm -> last token (B, 2048) -> head CUA -> tied lm_head (B, 248320)
```

- **Params:** `1.88B` frozen text (`bf16`) + optional `331M` frozen vision (`bf16`) + `24,576` trainable CUA (`8 × 3,072`, `f32`, 2-qubit `SO(4)` blocks).
- **Attention:** 18 `GatedDeltaNet` (`conv1d` k=4) + 6 `GatedGQA` (8Q/2KV, partial RoPE `64/256`, interleaved MRoPE `[11, 11, 10]`).

## Cayley Unitary Adapter (CUA)

Each adapter splits `2,048`-D activations into `512` independent `4×4` (2-qubit) orthogonal blocks, zero-initialized to identity:

$$Q_n = (I + A_n)^{-1}(I - A_n), \quad A_n^\top = -A_n, \qquad y_n = |Q_n x_n| \odot \operatorname{sgn}(x_n)$$

- **Training:** exact `f32`, or differentiable **Heron NAT** (`--train-noise-preset heron`: depolarizing + `T1` damping + readout confusion + shot jitter).
- **Eval:** default `--quantum-backend torch` (`TorchQuantumSampler`: exact $T_1$/$T_2$, depolarizing, readout error/mitigation, Multinomial shots; `~50×` faster end-to-end than Aer, `cos_sim = 0.99974–0.99990`); pass `--quantum-backend aer` for live Qiskit Aer `SamplerV2`.
- **Presets:** `ideal`, `heron`, `eagle`, `nisq_heavy` + calibrated readout mitigation (`layers/misc/quantum_noise.py`).

## Layout

```text
data/       loader.py (--data-dir), phishing_screenshots.py, phishing_v2.py
layers/     activation/swiglu.py, attention/{core,rope,utilities}.py,
            misc/{cua,quantum_noise,rmsnorm,tokenization}.py, vision/{core,preprocess,rope}.py
model/      cache.py (HybridCache), decoder.py, qwen35.py
runs/       phishing_v2/, phishing_screenshots/ (JSON + PNG tracked)
scripts/    train.py, eval_quantum.py, plot_runs.py, inspect_config.py
```

## Quick Start

```bash
# 4-class text: 7L+Head CUA (Heron NAT, 3 ep, 12 GB cap)
caffeinate -i .venv/bin/python scripts/train.py \
  --data-dir data/raw/phishing_v2 --mode cua --run-name cua_heron_tuned \
  --train-noise-preset heron --epochs 3 --max-train-samples 5000 --max-eval-samples 1000 \
  --balanced-subset --no-grad-checkpointing --cache-prefix --output-dir runs/phishing_v2

# Multimodal screenshot+URL: 7L+Head CUA (Heron NAT, 3 ep, 12 GB cap)
caffeinate -i .venv/bin/python scripts/train.py \
  --data-dir data/raw/phishing_screenshots --modality multimodal --image-size 288 512 \
  --mode cua --run-name multimodal_cua_heron --train-noise-preset heron --epochs 3 \
  --batch-size 4 --grad-accum 4 --eval-batch-size 4 --no-grad-checkpointing \
  --cache-prefix --output-dir runs/phishing_screenshots

# Noisy quantum eval (default: PyTorch DM; --quantum-backend aer for live Aer)
caffeinate -i .venv/bin/python scripts/eval_quantum.py \
  --checkpoint runs/phishing_screenshots/multimodal_cua_heron/best_trainable.pt \
  --quantum-backend torch --shots 2048 --samples 267 --sampling stratified --batch-size 4
```

## Results — 4-Class Email & URL (`n=1,000` balanced test)

`cybersectony/PhishingEmailDetectionv2.0` (`5,000` balanced train / `1,000` val / `1,000` test, `max_length=256`, `mps ≤ 8.66 GB`).

| Model | Config | Params | Time | Loss | Acc | Macro F1 | ROC-AUC | PR-AUC |
| --- | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| Zero-Shot *(val)* | — | 0 | — | 1.1823 | 0.4870 | 0.4506 | 0.7987 | 0.5403 |
| `regular` *(ep 2)* | `RMSNorms`, `lr=5e-3` | 18,432 | 1h59m | 0.1803 | 0.9330 | 0.9329 | 0.9907 | 0.9725 |
| `cua` *(ep 2, ideal)* | `4L CUA`, `lr=5e-3` | 12,288 | 53m | 0.2550 | 0.8940 | 0.8929 | 0.9817 | 0.9490 |
| `cua_heron` *(ep 2, NAT)* | `4L CUA`, `lr=5e-3` | 12,288 | 50m | 0.2733 | 0.8860 | 0.8844 | 0.9799 | 0.9440 |
| **`cua_heron_tuned` *(ep 3, NAT)*** | **`7L+Head CUA`, `lr=3e-2`** | **24,576** | **51m** | **0.1179** | **0.9510** | **0.9508** | **0.9958** | **0.9882** |
| **`cua_heron_tuned` *(noiseless)*** | **`7L+Head CUA`, `lr=3e-2`** | **24,576** | — | **0.1065** | **0.9550** | **0.9549** | **0.9963** | **0.9893** |

![Test Summary](runs/phishing_v2/plots/test_summary.png)

### Live Aer `SamplerV2` Eval (`n=32` balanced, `2048` shots, `28m31s`)

| Regime | `cua` (4L) Acc / F1 / PR-AUC | `cua_heron` (4L) Acc / F1 / PR-AUC | **`cua_heron_tuned` (7L+Head) Acc / F1 / PR-AUC** |
| --- | :---: | :---: | :---: |
| `classical` | 0.8750 / 0.8715 / 0.9709 | 0.9062 / 0.9028 / 0.9734 | **0.9688 / 0.9686 / 1.0000** |
| `ideal` | 0.8750 / 0.8715 / 0.9709 | 0.9375 / 0.9365 / 0.9734 | **0.9375 / 0.9365 / 0.9864** |
| `heron` (`3×CZ`) | 0.8750 / 0.8715 / 0.9647 | 0.9062 / 0.9051 / 0.9761 | **0.9688 / 0.9686 / 0.9931** |
| `heron_mitigated` (`3×CZ + RO`) | 0.8750 / 0.8715 / 0.9709 | 0.9375 / 0.9365 / 0.9761 | **0.9688 / 0.9686 / 1.0000** |
| `eagle` (`3×ECR`) | 0.8750 / 0.8715 / 0.9696 | 0.9062 / 0.9051 / 0.9709 | **0.9375 / 0.9365 / 0.9864** |
| `nisq_heavy` (`3×CZ`) | 0.8750 / 0.8715 / 0.9593 | 0.9062 / 0.9051 / 0.9709 | **0.9375 / 0.9365 / 0.9965** |

PyTorch DM (`--quantum-backend torch`) ran the same 6 regimes in **`59s`** (`cos_sim` within `≤ 0.001` of Aer).

![Noisy Robustness — 7L+Head Heron NAT](runs/phishing_v2/plots/quantum_noise_robustness_cua_heron_tuned.png)

## Results — Multimodal Screenshot + URL (`n=267` test)

`shresthsamyak/phishing-website-screenshots` (`288×512` → `144` vision tokens; site-grouped `1,242 / 267 / 267` split at `5:1`, `mps ≤ 8.21 GB`).

| Model | Config | Params | Time | Loss | Acc | Prec | Rec | F1 (Phish) | ROC-AUC | PR-AUC |
| --- | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero-Shot *(val)* | — | 0 | — | 0.6890 | 0.8240 | 0.3333 | 0.0444 | 0.0784 | 0.8178 | 0.4377 |
| `multimodal_regular` *(ep 3)* | `RMSNorms`, `lr=5e-3` | 30,720 | 25m53s | 0.2905 | 0.9363 | 0.7692 | 0.8889 | 0.8247 | 0.9469 | 0.8575 |
| **`multimodal_cua_heron` *(ep 3, NAT)*** | **`7L+Head CUA`, `lr=3e-2`** | **24,576** | **23m37s** | **0.1981** | **0.9700** | **0.9111** | **0.9111** | **0.9111** | **0.9887** | **0.9610** |
| **`multimodal_cua_heron` *(noiseless)*** | **`7L+Head CUA`, `lr=3e-2`** | **24,576** | — | 0.2285 | **0.9700** | **0.9111** | **0.9111** | **0.9111** | 0.9871 | 0.9564 |

![Multimodal Test Summary](runs/phishing_screenshots/plots/test_summary.png)

### Full-Test Noisy Quantum Eval (`--quantum-backend torch`, `n=267`, `2048` shots, `9m56s`)

| Regime | Acc | Prec | Rec | F1 (Phish) | PR-AUC | Agree | CosSim | ProbMAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `classical` | 0.9700 | 0.9111 | 0.9111 | 0.9111 | 0.9564 | 100.0% | 1.00000 | 0.0000 |
| `ideal` (`3×2Q, d=13`) | 0.9738 | 0.9318 | 0.9111 | 0.9213 | 0.9581 | 99.6% | 0.99957 | 0.0050 |
| `heron` (`3×CZ`) | 0.9663 | 0.8913 | 0.9111 | 0.9011 | **0.9617** | 98.9% | 0.99904 | 0.0091 |
| `heron_mitigated` (`3×CZ + RO`) | 0.9663 | 0.9091 | 0.8889 | 0.8989 | 0.9570 | 98.9% | **0.99949** | **0.0070** |
| `eagle` (`3×ECR`) | 0.9700 | 0.9302 | 0.8889 | 0.9091 | 0.9520 | 99.3% | 0.99771 | 0.0118 |
| `nisq_heavy` (`3×CZ`) | 0.9625 | 0.8723 | 0.9111 | 0.8913 | 0.9448 | 99.3% | 0.99376 | 0.0179 |

![Multimodal Noisy Robustness — 7L+Head Heron NAT](runs/phishing_screenshots/plots/quantum_noise_robustness_multimodal_cua_heron.png)

## Conclusion

- **`7L+Head CUA` outperforms `RMSNorm` tuning on both tasks:** `+1.8 pts` Macro F1 on 4-class text (`0.9508` vs `0.9329`, `+3.8 pts` on emails) and `+8.6 pts` phishing F1 / `+10.4 pts` PR-AUC / `3×` fewer false positives (`12 → 4`) on multimodal screenshot+URL with `20%` fewer trainable params (`24,576` vs `30,720`).
- **Noise-robust across real gate noise and full-test stress:** Held `0.9688` acc / `1.0000` PR-AUC on live Aer `heron_mitigated` (`phishing_v2`) and stayed `+6.7 pts` F1 above `multimodal_regular` under `nisq_heavy` across all 267 test screenshots.
- **Fast local iteration:** Prefix caching + `TorchQuantumSampler` (`~50×` faster than Aer) keep training under `9 GB` MPS (`24 min` multimodal, `51 min` 5k text) and full-test 6-regime noisy eval under `10 min`.
