import torch # type: ignore
import torch.nn.functional as F # type: ignore


def L2(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(torch.sum(x * x, dim=-1, keepdim=True) + eps)


def RecurrentGDRule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    dtype = q.dtype
    if q.shape[2] != v.shape[2]:
        reps = v.shape[2] // q.shape[2]
        q = q.repeat_interleave(reps, dim=2)
        k = k.repeat_interleave(reps, dim=2)
    q, k, v, g, beta = [x.float() for x in (q, k, v, g, beta)]
    B, S, H_v, D = q.shape
    D_v = v.shape[-1]
    q, k = L2(q) / (D ** 0.5), L2(k)
    if state is None:
        state = torch.zeros(B, H_v, D, D_v, device=q.device, dtype=torch.float32)
    else:
        state = state.to(device=q.device, dtype=torch.float32)
    out = torch.zeros_like(v)
    for t in range(S):
        q_t = q[:, t]
        k_t = k[:, t]
        v_t = v[:, t]
        g_t = g[:, t].exp()[:, :, None, None]
        beta_t = beta[:, t][:, :, None]

        state = state * g_t
        kv_mem = (state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        out[:, t] = (state * q_t.unsqueeze(-1)).sum(dim=-2)

    return out.to(dtype), state


def ChunkedGDRule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor | None = None,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked parallel gated delta rule (WY / UT transform).

    Mathematically equivalent to ``RecurrentGDRule`` but replaces the per-token
    Python loop with parallel intra-chunk matmuls, a single batched triangular
    solve, and a short scan over ``ceil(S / chunk_size)`` chunks.
    """
    orig_dtype = q.dtype
    B, S, H_k, D_k = k.shape
    H_v, D_v = v.shape[-2:]
    device = q.device

    with torch.autocast(device_type=device.type, enabled=False):
        if state is None:
            last_state = torch.zeros(B, H_v, D_k, D_v, device=device, dtype=torch.float32)
        else:
            last_state = state.to(device=device, dtype=torch.float32)

        if S == 0:
            return torch.zeros(B, 0, H_v, D_v, device=device, dtype=orig_dtype), last_state

        if H_k != H_v:
            reps = H_v // H_k
            q = q.repeat_interleave(reps, dim=2)
            k = k.repeat_interleave(reps, dim=2)

        # Transpose to (B, H_v, S, ...) in float32
        q, k, v, beta, g = [
            x.transpose(1, 2).to(dtype=torch.float32).contiguous()
            for x in (q, k, v, beta, g)
        ]

        q = L2(q) * (D_k ** -0.5)
        k = L2(k)

        eff_chunk = min(chunk_size, S)
        pad_size = (eff_chunk - S % eff_chunk) % eff_chunk
        if pad_size:
            q = F.pad(q, (0, 0, 0, pad_size))
            k = F.pad(k, (0, 0, 0, pad_size))
            v = F.pad(v, (0, 0, 0, pad_size))
            beta = F.pad(beta, (0, pad_size))
            g = F.pad(g, (0, pad_size))

        num_chunks = (S + pad_size) // eff_chunk
        q = q.reshape(B, H_v, num_chunks, eff_chunk, D_k)
        k = k.reshape(B, H_v, num_chunks, eff_chunk, D_k)
        v = v.reshape(B, H_v, num_chunks, eff_chunk, D_v)
        beta = beta.reshape(B, H_v, num_chunks, eff_chunk)
        g = g.reshape(B, H_v, num_chunks, eff_chunk)

        cum_decay = g.cumsum(dim=3)
        strictly_upper = torch.ones((eff_chunk, eff_chunk), dtype=torch.bool, device=device).triu(1)
        pairwise_decay = (cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3)).masked_fill(
            strictly_upper, float("-inf")
        ).exp()

        k_beta = k * beta.unsqueeze(-1)
        v_beta = v * beta.unsqueeze(-1)

        ut_system = (k_beta @ k.transpose(-1, -2)) * pairwise_decay
        intra_attn = (q @ k.transpose(-1, -2)) * pairwise_decay
        decayed_k_beta = k_beta * cum_decay.exp().unsqueeze(-1)

        # Solve both unit lower-triangular systems in one batched call
        rhs = torch.cat([v_beta, decayed_k_beta], dim=-1)
        sol = torch.linalg.solve_triangular(ut_system, rhs, upper=False, unitriangular=True)
        new_values, k_cumdecay = torch.split(sol, [D_v, D_k], dim=-1)

        q = q * cum_decay.exp().unsqueeze(-1)
        k = k * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
        chunk_decay = cum_decay[..., -1].exp()[..., None, None]

        chunk_outs: list[torch.Tensor] = []
        for i in range(num_chunks):
            v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ last_state
            inter_attn = q[:, :, i] @ last_state
            chunk_outs.append(inter_attn + intra_attn[:, :, i] @ v_new)
            last_state = last_state * chunk_decay[:, :, i] + k[:, :, i].transpose(-1, -2) @ v_new

        out = torch.stack(chunk_outs, dim=2).reshape(B, H_v, num_chunks * eff_chunk, D_v)
        out = out[:, :, :S].transpose(1, 2).contiguous()

    return out.to(dtype=orig_dtype), last_state
