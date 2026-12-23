import argparse
import itertools
import json
import math
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
CONFIG_PATH = HERE.parent / "qwen35-config.json"

DTYPE_BYTES = {
    "float32": 4,
    "fp32": 4,
    "bfloat16": 2,
    "bf16": 2,
    "float16": 2,
    "fp16": 2,
    "float8_e4m3fn": 1,
    "float8_e5m2": 1,
}


def fmt_params(n: int) -> str:
    if n >= 1_000_000_000:
        suffix = f"{n / 1_000_000_000:.2f}B"
    elif n >= 1_000_000:
        suffix = f"{n / 1_000_000:.2f}M"
    elif n >= 1_000:
        suffix = f"{n / 1_000:.2f}K"
    else:
        suffix = f"{n}"
    return f"{n:,} ({suffix})"


def fmt_bytes(n: int) -> str:
    if n >= 1024**3:
        return f"{n:,} bytes ({n / 1024**3:.2f} GiB)"
    if n >= 1024**2:
        return f"{n:,} bytes ({n / 1024**2:.2f} MiB)"
    if n >= 1024:
        return f"{n:,} bytes ({n / 1024:.2f} KiB)"
    return f"{n:,} bytes"


def format_index_ranges(indices: list[int]) -> str:
    if not indices:
        return ""
    ranges = []
    start = prev = indices[0]
    for idx in indices[1:]:
        if idx == prev + 1:
            prev = idx
        else:
            ranges.append(f"{start}" if start == prev else f"{start}-{prev}")
            start = prev = idx
    ranges.append(f"{start}" if start == prev else f"{start}-{prev}")
    return ", ".join(ranges)


def compress_layer_schedule(layer_kinds: list[str]) -> tuple[list[tuple[str, int]], int]:
    """Run-length encode layer kinds and fold exact repeating block patterns."""
    runs = [(kind, len(list(group))) for kind, group in itertools.groupby(layer_kinds)]
    n_runs = len(runs)
    for unit_len in range(1, n_runs // 2 + 1):
        if n_runs % unit_len == 0:
            unit = runs[:unit_len]
            repeats = n_runs // unit_len
            if unit * repeats == runs:
                return unit, repeats
    return runs, 1


def layer_module_name(kind: str) -> str:
    if kind == "mlp_only":
        return "MLP only"
    if kind == "linear_attention":
        return "Qwen3_5GatedDeltaNet"
    return "Qwen3_5Attention"


def calc_linear_attn_params(tc: dict) -> int:
    h = tc["hidden_size"]
    nk = tc["linear_num_key_heads"]
    dk = tc["linear_key_head_dim"]
    nv = tc["linear_num_value_heads"]
    dv = tc["linear_value_head_dim"]
    k_kernel = tc["linear_conv_kernel_dim"]
    key_dim = nk * dk
    value_dim = nv * dv
    conv_dim = 2 * key_dim + value_dim
    return (
        conv_dim * h          # in_proj_qkv
        + conv_dim * k_kernel # conv1d (depthwise, no bias)
        + value_dim * h       # in_proj_z
        + nv * h              # in_proj_a
        + nv * h              # in_proj_b
        + nv                  # dt_bias
        + nv                  # A_log
        + dv                  # RMSNormGated weight
        + h * value_dim       # out_proj
    )


def calc_full_attn_params(tc: dict) -> int:
    h = tc["hidden_size"]
    nq = tc["num_attention_heads"]
    nkv = tc["num_key_value_heads"]
    hd = tc["head_dim"]
    q_mult = 2 if tc.get("attn_output_gate", False) else 1
    q_out = nq * hd * q_mult
    kv_out = nkv * hd
    o_in = nq * hd
    bias = (q_out + 2 * kv_out + h) if tc.get("attention_bias", False) else 0
    qk_norm = 2 * hd
    return q_out * h + 2 * kv_out * h + h * o_in + bias + qk_norm


def calc_mlp_params(tc: dict) -> int:
    return 3 * tc["hidden_size"] * tc["intermediate_size"]


def calc_vision_block_params(vc: dict) -> int:
    vh = vc["hidden_size"]
    vi = vc["intermediate_size"]
    return (
        2 * vh                 # norm1 (weight + bias)
        + 3 * vh * vh + 3 * vh # attn.qkv
        + vh * vh + vh         # attn.proj
        + 2 * vh               # norm2 (weight + bias)
        + vi * vh + vi         # mlp.linear_fc1
        + vh * vi + vh         # mlp.linear_fc2
    )


def print_header(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def print_overview(cfg: dict) -> None:
    tc = cfg["text_config"]
    layer_types = tc["layer_types"]
    counts = Counter(layer_types)
    rope = tc.get("rope_parameters", {})
    head_dim = tc["head_dim"]
    partial_rotary = rope.get("partial_rotary_factor", 1.0)
    rotary_dim = int(head_dim * partial_rotary)

    print_header("MODEL OVERVIEW")
    print(f"  architectures           : {cfg.get('architectures')}")
    print(f"  model_type              : {cfg.get('model_type')}")
    print(f"  transformers_version    : {cfg.get('transformers_version')}")
    print(f"  tie_word_embeddings     : {cfg.get('tie_word_embeddings')}")

    print("\n  [Text Config]")
    print(f"  model_type              : {tc.get('model_type')}")
    print(f"  dtype                   : {tc.get('dtype')}")
    print(f"  vocab_size              : {tc['vocab_size']:,}")
    print(f"  hidden_size             : {tc['hidden_size']}")
    print(f"  intermediate_size       : {tc['intermediate_size']}")
    print(f"  hidden_act              : {tc['hidden_act']}")
    print(f"  rms_norm_eps            : {tc['rms_norm_eps']}")
    print(f"  max_position_embeddings : {tc['max_position_embeddings']:,}")
    print(f"  num_hidden_layers       : {tc['num_hidden_layers']}")
    counts_str = ", ".join(f"{k}={v}" for k, v in counts.items())
    print(f"  layer_types breakdown   : {counts_str}")
    print(f"  full_attention_interval : {tc.get('full_attention_interval')}")
    print(f"  mamba_ssm_dtype         : {tc.get('mamba_ssm_dtype')}")
    print(f"  mtp_num_hidden_layers   : {tc.get('mtp_num_hidden_layers', 0)}")
    print(f"  mlp_only_layers         : {tc.get('mlp_only_layers', [])}")

    print("\n  [RoPE Parameters]")
    print(f"  rope_type               : {rope.get('rope_type')}")
    print(f"  rope_theta              : {rope.get('rope_theta')}")
    print(f"  partial_rotary_factor   : {partial_rotary} (rotary_dim={rotary_dim}/{head_dim})")
    print(f"  mrope_interleaved       : {rope.get('mrope_interleaved')}")
    print(f"  mrope_section           : {rope.get('mrope_section')}")

    print("\n  [Special Token IDs]")
    print(f"  eos_token_id            : {tc.get('eos_token_id')}")
    print(f"  vision_start_token_id   : {cfg.get('vision_start_token_id')}")
    print(f"  vision_end_token_id     : {cfg.get('vision_end_token_id')}")
    print(f"  image_token_id          : {cfg.get('image_token_id')}")
    print(f"  video_token_id          : {cfg.get('video_token_id')}")


def print_decoder_layer_body(tc: dict, kind: str, indent: str = "  ") -> int:
    h = tc["hidden_size"]
    inter = tc["intermediate_size"]
    act = tc["hidden_act"]
    eps = tc["rms_norm_eps"]
    ssm_dtype = tc.get("mamba_ssm_dtype", "float32")

    nk = tc["linear_num_key_heads"]
    dk = tc["linear_key_head_dim"]
    nv = tc["linear_num_value_heads"]
    dv = tc["linear_value_head_dim"]
    k_kernel = tc["linear_conv_kernel_dim"]
    key_dim = nk * dk
    value_dim = nv * dv
    conv_dim = 2 * key_dim + value_dim

    nq = tc["num_attention_heads"]
    nkv = tc["num_key_value_heads"]
    hd = tc["head_dim"]
    gqa_ratio = nq // nkv
    attn_bias = tc.get("attention_bias", False)
    bias_str = "bias" if attn_bias else "no bias"
    output_gate = tc.get("attn_output_gate", False)
    q_out = nq * hd * (2 if output_gate else 1)
    kv_out = nkv * hd
    o_in = nq * hd
    rope = tc.get("rope_parameters", {})
    rotary_dim = int(hd * rope.get("partial_rotary_factor", 1.0))

    print(f"{indent}io shape                 : (B, S, {h}) -> (B, S, {h})")
    print(f"{indent}input_layernorm          : RMSNorm(zero-centered) [{h}], eps={eps}")

    if kind == "mlp_only":
        mixer_params = 0
        print(f"{indent}token_mixer              : skipped (mlp_only)")
    elif kind == "linear_attention":
        mixer_params = calc_linear_attn_params(tc)
        print(f"{indent}token_mixer              : Qwen3_5GatedDeltaNet")
        print(
            f"{indent}  in_proj_qkv            : Linear [{conv_dim}, {h}] ({h} -> {conv_dim}, no bias)"
            f" -> causal depthwise conv1d [{conv_dim}, 1, {k_kernel}] + {act}"
            f" -> split Q({nk}x{dk}), K({nk}x{dk}), V({nv}x{dv}); L2-norm Q/K"
        )
        print(
            f"{indent}  in_proj_a              : Linear [{nv}, {h}] ({h} -> {nv}, no bias)"
            f" + dt_bias [{nv}], A_log [{nv}] ({ssm_dtype})"
            " -> g = -exp(A_log) * softplus(a + dt_bias)"
        )
        print(
            f"{indent}  in_proj_b              : Linear [{nv}, {h}] ({h} -> {nv}, no bias)"
            " -> sigmoid (beta)"
        )
        print(
            f"{indent}  in_proj_z              : Linear [{value_dim}, {h}] ({h} -> {value_dim}, no bias)"
            f" -> RMSNormGated [{dv}] ({ssm_dtype}) with silu gate"
        )
        print(f"{indent}  out_proj               : Linear [{h}, {value_dim}] ({value_dim} -> {h}, no bias)")
        print(
            f"{indent}  state shapes           : recurrent [{nv}, {dk}, {dv}] ({ssm_dtype}),"
            f" conv [{conv_dim}, {k_kernel}]"
        )
    else:
        mixer_params = calc_full_attn_params(tc)
        print(f"{indent}token_mixer              : Qwen3_5Attention")
        if output_gate:
            q_detail = f"split Q({nq}x{hd}) + sigmoid gate({nq}x{hd})"
        else:
            q_detail = f"Q({nq}x{hd})"
        print(f"{indent}  q_proj                 : Linear [{q_out}, {h}] ({h} -> {q_out}, {bias_str}) -> {q_detail}")
        print(f"{indent}  k_proj                 : Linear [{kv_out}, {h}] ({h} -> {kv_out}, {bias_str}) -> K({nkv}x{hd}, GQA {gqa_ratio}:1)")
        print(f"{indent}  v_proj                 : Linear [{kv_out}, {h}] ({h} -> {kv_out}, {bias_str}) -> V({nkv}x{hd})")
        print(
            f"{indent}  q_norm / k_norm        : RMSNorm [{hd}] + interleaved MRoPE"
            f" (rotary_dim={rotary_dim}/{hd}) + softmax causal attn"
        )
        print(f"{indent}  o_proj                 : Linear [{h}, {o_in}] ({o_in} -> {h}, {bias_str})")

    print(f"{indent}post_attention_layernorm : RMSNorm(zero-centered) [{h}], eps={eps}")
    print(f"{indent}mlp                      : Qwen3_5MLP (SwiGLU)")
    print(f"{indent}  gate_proj              : Linear [{inter}, {h}] ({h} -> {inter}, no bias) + {act}")
    print(f"{indent}  up_proj                : Linear [{inter}, {h}] ({h} -> {inter}, no bias) -> elementwise gate * up")
    print(f"{indent}  down_proj              : Linear [{h}, {inter}] ({inter} -> {h}, no bias)")

    return 2 * h + mixer_params + calc_mlp_params(tc)


def print_text_layers(cfg: dict, expand_layers: bool = False) -> dict:
    tc = cfg["text_config"]
    h = tc["hidden_size"]
    vocab = tc["vocab_size"]
    eps = tc["rms_norm_eps"]
    layer_types = tc["layer_types"]
    num_layers = tc["num_hidden_layers"]
    mlp_only = set(tc.get("mlp_only_layers", []))
    tied = cfg.get("tie_word_embeddings", tc.get("tie_word_embeddings", False))
    nv = tc["linear_num_value_heads"]
    dv = tc["linear_value_head_dim"]

    layer_kinds = ["mlp_only" if idx in mlp_only else lt for idx, lt in enumerate(layer_types)]
    lin_layer_params = 2 * h + calc_linear_attn_params(tc) + calc_mlp_params(tc)
    full_layer_params = 2 * h + calc_full_attn_params(tc) + calc_mlp_params(tc)
    mlp_only_layer_params = 2 * h + calc_mlp_params(tc)

    def params_for_kind(kind: str) -> int:
        if kind == "mlp_only":
            return mlp_only_layer_params
        if kind == "linear_attention":
            return lin_layer_params
        return full_layer_params

    n_linear = sum(1 for k in layer_kinds if k == "linear_attention")
    n_full = sum(1 for k in layer_kinds if k == "full_attention")
    n_mlp_only = sum(1 for k in layer_kinds if k == "mlp_only")
    total_linear_params = n_linear * lin_layer_params
    total_full_params = n_full * full_layer_params
    total_mlp_only_params = n_mlp_only * mlp_only_layer_params
    all_layers_params = total_linear_params + total_full_params + total_mlp_only_params
    n_f32_extra_params = n_linear * (nv + dv)  # A_log + RMSNormGated weight stored in float32

    print_header("TEXT MODEL LAYER-BY-LAYER BREAKDOWN")
    embed_params = vocab * h
    print(
        f"embed_tokens: Embedding [{vocab}, {h}]"
        f"  |  (B, S) -> (B, S, {h})  |  params={fmt_params(embed_params)}"
    )

    if expand_layers:
        for idx, kind in enumerate(layer_kinds):
            print(f"\nLayer {idx:02d} (#{idx + 1}/{num_layers}) — {kind}")
            layer_params = print_decoder_layer_body(tc, kind, indent="  ")
            print(f"  layer params             : {fmt_params(layer_params)}")
    else:
        unit, repeat_count = compress_layer_schedule(layer_kinds)
        unit_expr = "  ->  ".join(f"[{kind}] x {run_len}" for kind, run_len in unit)
        schedule_expr = f"[ {unit_expr} ] x {repeat_count}" if repeat_count > 1 else unit_expr

        print(f"\nLayer Schedule ({num_layers} layers):")
        print(f"  {schedule_expr}")
        indices_by_kind: dict[str, list[int]] = {}
        for idx, kind in enumerate(layer_kinds):
            indices_by_kind.setdefault(kind, []).append(idx)
        for kind, idxs in indices_by_kind.items():
            print(f"  {kind:<16} ({len(idxs):2d}): {format_index_ranges(idxs)}")

        if repeat_count > 1:
            layers_per_block = sum(run_len for _, run_len in unit)
            block_params = sum(run_len * params_for_kind(kind) for kind, run_len in unit)
            print(
                f"\n[ Repeating Block ({layers_per_block} layers/block) ] x {repeat_count}"
                f"  (layers 00-{num_layers - 1:02d}, total params={fmt_params(all_layers_params)})"
            )
            print(f"  block params             : {fmt_params(block_params)} / block")
            for kind, run_len in unit:
                print(f"\n  [{kind} ({layer_module_name(kind)})] x {run_len}")
                per_layer = print_decoder_layer_body(tc, kind, indent="    ")
                if run_len > 1:
                    print(
                        f"    params                 : {fmt_params(per_layer)} / layer"
                        f"  |  x{run_len} = {fmt_params(per_layer * run_len)}"
                    )
                else:
                    print(f"    params                 : {fmt_params(per_layer)} / layer")
        else:
            pos = 0
            for kind, run_len in unit:
                start, end = pos, pos + run_len - 1
                pos += run_len
                if run_len > 1:
                    print(f"\n[Layers {start:02d}-{end:02d} — {kind} ({layer_module_name(kind)})] x {run_len}")
                else:
                    print(f"\nLayer {start:02d} — {kind} ({layer_module_name(kind)})")
                per_layer = print_decoder_layer_body(tc, kind, indent="  ")
                if run_len > 1:
                    print(
                        f"  params                   : {fmt_params(per_layer)} / layer"
                        f"  |  x{run_len} = {fmt_params(per_layer * run_len)}"
                    )
                else:
                    print(f"  params                   : {fmt_params(per_layer)} / layer")

    final_norm_params = h
    print(f"\nfinal norm: RMSNorm(zero-centered) [{h}], eps={eps}  |  params={fmt_params(final_norm_params)}")
    if tied:
        print(f"lm_head   : Linear [{vocab}, {h}]  |  tied with embed_tokens -> 0 extra params")
        lm_head_params = 0
    else:
        lm_head_params = vocab * h
        print(f"lm_head   : Linear [{vocab}, {h}]  |  params={fmt_params(lm_head_params)}")

    return {
        "embed": embed_params,
        "lm_head": lm_head_params,
        "linear_count": n_linear,
        "linear_params": total_linear_params,
        "full_count": n_full,
        "full_params": total_full_params,
        "mlp_only_count": n_mlp_only,
        "mlp_only_params": total_mlp_only_params,
        "final_norm": final_norm_params,
        "f32_extra_params": n_f32_extra_params,
        "full_layer_params": full_layer_params,
    }


def print_mtp(cfg: dict, full_layer_params: int) -> int:
    tc = cfg["text_config"]
    mtp_layers = tc.get("mtp_num_hidden_layers", 0)
    if mtp_layers <= 0:
        return 0

    h = tc["hidden_size"]
    vocab = tc["vocab_size"]
    dedicated_emb = tc.get("mtp_use_dedicated_embeddings", False)

    print_header("MULTI-TOKEN PREDICTION (MTP) HEAD")
    print(f"  mtp_num_hidden_layers        : {mtp_layers}")
    print(f"  mtp_use_dedicated_embeddings : {dedicated_emb}")
    print("  note                         : transformers ignores mtp.* weights on standard load")
    print(f"  pre_fc_norm_embedding        : RMSNorm [{h}]")
    print(f"  pre_fc_norm_hidden           : RMSNorm [{h}]")
    print(f"  fc                           : Linear [{h}, {2 * h}] ({2 * h} -> {h}, no bias)")
    if mtp_layers > 1:
        print(
            f"  [mtp.layers (full_attention + SwiGLU MLP)] x {mtp_layers}"
            f"  |  {fmt_params(full_layer_params)} / layer"
            f"  |  total={fmt_params(mtp_layers * full_layer_params)}"
        )
    else:
        print(
            f"  mtp.layers.00                : full_attention + SwiGLU MLP"
            f"  |  params={fmt_params(full_layer_params)}"
        )
    print(f"  mtp.norm                     : RMSNorm [{h}]")
    mtp_params = 2 * h * h + 3 * h + mtp_layers * full_layer_params
    if dedicated_emb:
        print(f"  mtp.embed_tokens             : Embedding [{vocab}, {h}]  |  params={fmt_params(vocab * h)}")
        mtp_params += vocab * h
    print(f"  total MTP params             : {fmt_params(mtp_params)}")
    return mtp_params


def print_vision(cfg: dict, show_details: bool = False) -> int:
    vc = cfg.get("vision_config")
    if not vc:
        return 0

    vh = vc["hidden_size"]
    vi = vc["intermediate_size"]
    v_depth = vc["depth"]
    v_heads = vc["num_heads"]
    v_hd = vh // v_heads
    v_act = vc["hidden_act"]
    in_c = vc["in_channels"]
    patch = vc["patch_size"]
    t_patch = vc["temporal_patch_size"]
    merge_sz = vc["spatial_merge_size"]
    out_h = vc["out_hidden_size"]
    n_pos = vc["num_position_embeddings"]
    merge_dim = vh * (merge_sz**2)

    patch_params = vh * in_c * t_patch * patch * patch + vh
    pos_params = n_pos * vh
    block_params = calc_vision_block_params(vc)
    merger_params = (
        2 * vh                               # LayerNorm [vh] (use_postshuffle_norm=False)
        + merge_dim * merge_dim + merge_dim  # linear_fc1
        + out_h * merge_dim + out_h          # linear_fc2
    )
    total_vision = patch_params + pos_params + v_depth * block_params + merger_params

    if not show_details:
        return total_vision

    print_header("VISION ENCODER BREAKDOWN")
    grid = math.isqrt(n_pos)
    grid_note = f" ({grid}x{grid} grid)" if grid * grid == n_pos else ""
    print(
        f"  patch_embed.proj  : Conv3d [{vh}, {in_c}, {t_patch}, {patch}, {patch}] + bias [{vh}]"
        f"  |  params={fmt_params(patch_params)}"
    )
    print(
        f"  pos_embed         : Embedding [{n_pos}, {vh}]{grid_note}"
        f"  |  params={fmt_params(pos_params)}"
    )

    print(
        f"\n  [Qwen3_5VisionBlock] x {v_depth}  (blocks 00-{v_depth - 1:02d})"
        f"  |  {fmt_params(block_params)} / block  |  total={fmt_params(v_depth * block_params)}"
    )
    print(f"    norm1           : LayerNorm [{vh}] (weight + bias)")
    print(
        f"    attn.qkv        : Linear [{3 * vh}, {vh}] + bias [{3 * vh}]"
        f" -> Q/K/V ({v_heads} heads x {v_hd}), 2D axial RoPE + softmax"
    )
    print(f"    attn.proj       : Linear [{vh}, {vh}] + bias [{vh}]")
    print(f"    norm2           : LayerNorm [{vh}] (weight + bias)")
    print(f"    mlp.linear_fc1  : Linear [{vi}, {vh}] + bias [{vi}] + {v_act}")
    print(f"    mlp.linear_fc2  : Linear [{vh}, {vi}] + bias [{vh}]")

    print(f"\n  merger (Qwen3_5VisionPatchMerger, spatial_merge_size={merge_sz}):")
    print(f"    norm            : LayerNorm [{vh}] (weight + bias)")
    print(f"    linear_fc1      : Linear [{merge_dim}, {merge_dim}] + bias [{merge_dim}] + gelu")
    print(f"    linear_fc2      : Linear [{out_h}, {merge_dim}] + bias [{out_h}]")
    print(f"    merger params   : {fmt_params(merger_params)}")

    return total_vision


def print_param_summary(
    cfg: dict,
    text_stats: dict,
    vision_params: int,
    mtp_params: int,
    show_vision: bool = False,
) -> None:
    tc = cfg["text_config"]
    dtype = tc.get("dtype", "bfloat16")
    ssm_dtype = tc.get("mamba_ssm_dtype", "float32")
    bytes_per_param = DTYPE_BYTES.get(dtype, 2)
    ssm_bytes = DTYPE_BYTES.get(ssm_dtype, 4)

    text_layers_total = (
        text_stats["linear_params"]
        + text_stats["full_params"]
        + text_stats["mlp_only_params"]
    )
    text_total = (
        text_stats["embed"]
        + text_stats["lm_head"]
        + text_layers_total
        + text_stats["final_norm"]
    )
    active_total = text_total + vision_params
    grand_total = active_total + mtp_params

    extra_ssm_bytes = max(0, ssm_bytes - bytes_per_param) * text_stats["f32_extra_params"]
    est_text_bytes = text_total * bytes_per_param + extra_ssm_bytes
    est_ckpt_bytes = grand_total * bytes_per_param + extra_ssm_bytes

    def row(label: str, value: str) -> None:
        print(f"  {label:<36} : {value}")

    print_header("PARAMETER & STORAGE SUMMARY")
    tied = cfg.get("tie_word_embeddings", tc.get("tie_word_embeddings", False))
    emb_label = "Text embeddings (tied with lm_head)" if tied else "Text embeddings"
    row(emb_label, fmt_params(text_stats["embed"]))
    if text_stats["lm_head"]:
        row("Text lm_head", fmt_params(text_stats["lm_head"]))
    row(
        f"Text linear_attention ({text_stats['linear_count']:2d} layers)",
        fmt_params(text_stats["linear_params"]),
    )
    row(
        f"Text full_attention   ({text_stats['full_count']:2d} layers)",
        fmt_params(text_stats["full_params"]),
    )
    if text_stats["mlp_only_count"]:
        row(
            f"Text mlp_only         ({text_stats['mlp_only_count']:2d} layers)",
            fmt_params(text_stats["mlp_only_params"]),
        )
    row("Text final norm", fmt_params(text_stats["final_norm"]))
    row("Text subtotal", fmt_params(text_total))
    row(
        "Est. text-only weight size",
        f"{fmt_bytes(est_text_bytes)} ({dtype}, A_log/norm={ssm_dtype})",
    )
    if vision_params:
        vis_note = "" if show_vision else " (omitted; pass --vision to inspect)"
        row("Vision subtotal", f"{fmt_params(vision_params)}{vis_note}")
    row("Active Model Total (Text + Vision)", fmt_params(active_total))
    if mtp_params:
        row("MTP (checkpoint-only)", fmt_params(mtp_params))
    row("Grand Total (Checkpoint)", fmt_params(grand_total))
    row(
        "Est. checkpoint weight size",
        f"{fmt_bytes(est_ckpt_bytes)} ({dtype}, A_log/norm={ssm_dtype})",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect a Qwen3.5 config.json file and print its layer-by-layer breakdown."
    )
    parser.add_argument(
        "config_path",
        nargs="?",
        type=Path,
        default=CONFIG_PATH,
        help=f"Path to config JSON (default: {CONFIG_PATH})",
    )
    parser.add_argument(
        "--vision",
        action="store_true",
        help="Include the detailed vision encoder breakdown (omitted by default).",
    )
    parser.add_argument(
        "--expand-layers",
        action="store_true",
        help="Print every decoder layer individually instead of collapsing repeating blocks.",
    )
    args = parser.parse_args()

    cfg = json.loads(args.config_path.read_text(encoding="utf-8"))
    print(f"Config: {args.config_path}")
    print_overview(cfg)
    text_stats = print_text_layers(cfg, expand_layers=args.expand_layers)
    mtp_params = print_mtp(cfg, text_stats["full_layer_params"])
    vision_params = print_vision(cfg, show_details=args.vision)
    print_param_summary(cfg, text_stats, vision_params, mtp_params, show_vision=args.vision)


if __name__ == "__main__":
    main()
