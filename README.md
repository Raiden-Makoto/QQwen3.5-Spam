# QQwen-3.5-Spam
Spam detection using Qwen-3.5-2B but with a sneaky twist!

## Layer Structure

```text
layers/
├── attention/
│   ├── GatedDeltaNet     # linear_attention
│   ├── GatedGQA          # full_attention
│   └── RoPE              # partial 1D RoPE (64/256 dims)
├── activation/
│   └── SwiGLUMLP         # gate_proj, up_proj, down_proj with silu
└── misc/
    ├── RMSNorm           # zero-centered (1 + weight)
    ├── RMSNormGated      # standard weight
    └── TokenEmbedding    # embeddings / output heads (tokenization.py)
```
