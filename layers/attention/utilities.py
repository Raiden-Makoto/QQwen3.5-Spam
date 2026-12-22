import torch # type: ignore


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
