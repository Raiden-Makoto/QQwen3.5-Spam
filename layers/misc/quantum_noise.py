"""Realistic superconducting QPU noise models and readout mitigation for Qiskit Aer."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
import time
from typing import Any

import numpy as np  # type: ignore
from qiskit import QuantumCircuit, transpile  # type: ignore
from qiskit_aer import AerSimulator  # type: ignore
from qiskit_aer.noise import (  # type: ignore
    NoiseModel,
    ReadoutError,
    depolarizing_error,
    thermal_relaxation_error,
)
from qiskit_aer.primitives import SamplerV2  # type: ignore


@dataclass(frozen=True)
class HardwareNoiseSpec:
    """Superconducting QPU physical error parameters."""

    name: str
    description: str
    basis_gates: tuple[str, ...]
    entangling_gate: str
    t1_us: float
    t2_us: float
    gate_time_1q_ns: float
    gate_time_2q_ns: float
    depol_1q: float
    depol_2q: float
    readout_p10: float  # P(meas 1 | prep 0)
    readout_p01: float  # P(meas 0 | prep 1)
    noisy: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


HARDWARE_PRESETS: dict[str, HardwareNoiseSpec] = {
    "ideal": HardwareNoiseSpec(
        name="ideal",
        description="Noiseless statevector sampling (finite-shot variance only).",
        basis_gates=("rz", "sx", "x", "cz"),
        entangling_gate="cz",
        t1_us=0.0,
        t2_us=0.0,
        gate_time_1q_ns=0.0,
        gate_time_2q_ns=0.0,
        depol_1q=0.0,
        depol_2q=0.0,
        readout_p10=0.0,
        readout_p01=0.0,
        noisy=False,
    ),
    "heron": HardwareNoiseSpec(
        name="heron",
        description="IBM Heron r2 / System Two class (CZ, ~0.25% 2Q, ~1.5% readout).",
        basis_gates=("rz", "sx", "x", "cz"),
        entangling_gate="cz",
        t1_us=220.0,
        t2_us=150.0,
        gate_time_1q_ns=32.0,
        gate_time_2q_ns=68.0,
        depol_1q=2.5e-4,
        depol_2q=2.5e-3,
        readout_p10=0.012,
        readout_p01=0.018,
        noisy=True,
    ),
    "eagle": HardwareNoiseSpec(
        name="eagle",
        description="IBM Eagle r3 class (ECR, ~0.8% 2Q, ~2.5% readout).",
        basis_gates=("rz", "sx", "x", "ecr"),
        entangling_gate="ecr",
        t1_us=150.0,
        t2_us=100.0,
        gate_time_1q_ns=60.0,
        gate_time_2q_ns=660.0,
        depol_1q=5.0e-4,
        depol_2q=8.0e-3,
        readout_p10=0.020,
        readout_p01=0.030,
        noisy=True,
    ),
    "nisq_heavy": HardwareNoiseSpec(
        name="nisq_heavy",
        description="Stressed NISQ device (CZ, ~2.5% 2Q, ~5.0% readout, short T1/T2).",
        basis_gates=("rz", "sx", "x", "cz"),
        entangling_gate="cz",
        t1_us=50.0,
        t2_us=30.0,
        gate_time_1q_ns=60.0,
        gate_time_2q_ns=300.0,
        depol_1q=2.0e-3,
        depol_2q=2.5e-2,
        readout_p10=0.045,
        readout_p01=0.055,
        noisy=True,
    ),
}


def scale_noise_spec(
    preset: str = "heron",
    noise_scale: float = 1.0,
    **overrides: Any,
) -> HardwareNoiseSpec:
    """Resolve and scale a superconducting hardware noise preset without importing Aer."""
    if preset not in HARDWARE_PRESETS:
        raise ValueError(
            f"Unknown hardware preset {preset!r}. Expected one of {sorted(HARDWARE_PRESETS)}."
        )
    if noise_scale < 0.0:
        raise ValueError(f"noise_scale must be >= 0.0, got {noise_scale}.")

    spec = HARDWARE_PRESETS[preset]
    if overrides:
        spec = replace(spec, **overrides)

    if not spec.noisy or noise_scale == 0.0:
        return replace(
            spec,
            depol_1q=0.0,
            depol_2q=0.0,
            readout_p10=0.0,
            readout_p01=0.0,
            noisy=False,
        )

    depol_1q = min(spec.depol_1q * noise_scale, 0.75)
    depol_2q = min(spec.depol_2q * noise_scale, 0.90)
    p10 = min(spec.readout_p10 * noise_scale, 0.49)
    p01 = min(spec.readout_p01 * noise_scale, 0.49)
    t1_us = spec.t1_us / noise_scale
    t2_us = min(spec.t2_us / noise_scale, 2.0 * t1_us)
    return replace(
        spec,
        t1_us=t1_us,
        t2_us=t2_us,
        depol_1q=depol_1q,
        depol_2q=depol_2q,
        readout_p10=p10,
        readout_p01=p01,
        noisy=True,
    )


def build_noise_model(
    preset: str = "heron",
    noise_scale: float = 1.0,
    **overrides: Any,
) -> tuple[NoiseModel | None, HardwareNoiseSpec]:
    """Build a Qiskit Aer NoiseModel from a superconducting hardware preset.

    ``noise_scale`` scales gate depolarizing and readout probabilities linearly
    and divides ``T1`` / ``T2`` coherence times by ``noise_scale``.
    Setting ``noise_scale=0.0`` or ``preset="ideal"`` returns ``(None, spec)``.
    """
    scaled_spec = scale_noise_spec(preset=preset, noise_scale=noise_scale, **overrides)
    if not scaled_spec.noisy:
        return None, scaled_spec

    t1_s = scaled_spec.t1_us * 1e-6
    t2_s = scaled_spec.t2_us * 1e-6
    depol_1q = scaled_spec.depol_1q
    depol_2q = scaled_spec.depol_2q
    p10 = scaled_spec.readout_p10
    p01 = scaled_spec.readout_p01

    noise_model = NoiseModel()

    # Single-qubit physical gates (rz is a noiseless virtual-Z frame update)
    err_1q_depol = depolarizing_error(depol_1q, 1)
    if t1_s > 0.0 and t2_s > 0.0 and scaled_spec.gate_time_1q_ns > 0.0:
        err_1q_therm = thermal_relaxation_error(t1_s, t2_s, scaled_spec.gate_time_1q_ns * 1e-9)
        err_1q = err_1q_depol.compose(err_1q_therm)
    else:
        err_1q = err_1q_depol
    noise_model.add_all_qubit_quantum_error(err_1q, ["sx", "x"])

    # Two-qubit native entangling gate (cz or ecr)
    err_2q_depol = depolarizing_error(depol_2q, 2)
    if t1_s > 0.0 and t2_s > 0.0 and scaled_spec.gate_time_2q_ns > 0.0:
        therm_1q_for_2q = thermal_relaxation_error(t1_s, t2_s, scaled_spec.gate_time_2q_ns * 1e-9)
        err_2q_therm = therm_1q_for_2q.tensor(therm_1q_for_2q)
        err_2q = err_2q_depol.compose(err_2q_therm)
    else:
        err_2q = err_2q_depol
    noise_model.add_all_qubit_quantum_error(err_2q, [scaled_spec.entangling_gate])

    # Asymmetric single-qubit readout confusion matrix
    ro_error = ReadoutError([[1.0 - p10, p10], [p01, 1.0 - p01]])
    noise_model.add_all_qubit_readout_error(ro_error)

    return noise_model, scaled_spec


def calibrate_readout_mitigation(
    sampler: SamplerV2,
    basis_gates: list[str],
    coupling_map: list[list[int]] | None,
    n_qubits: int = 2,
    shots: int = 8192,
    optimization_level: int = 1,
) -> np.ndarray:
    """Measure the 2^n x 2^n readout assignment matrix M and return pinv(M).

    ``M[meas_idx, prep_idx] = P(measure meas_idx | prepare prep_idx)`` using
    Qiskit's little-endian bitstring ordering (matching ``counts.get(f"{k:0{n}b}")``).
    """
    dim = 1 << n_qubits
    circuits: list[QuantumCircuit] = []
    for prep_idx in range(dim):
        qc = QuantumCircuit(n_qubits)
        for q in range(n_qubits):
            if (prep_idx >> q) & 1:
                qc.x(q)
        qc.measure_all()
        circuits.append(qc)

    tcircuits = transpile(
        circuits,
        basis_gates=basis_gates,
        coupling_map=coupling_map,
        optimization_level=optimization_level,
    )
    results = sampler.run(tcircuits, shots=shots).result()

    M = np.zeros((dim, dim), dtype=np.float64)
    for prep_idx, pub_res in enumerate(results):
        counts = pub_res.data.meas.get_counts()
        for meas_idx in range(dim):
            M[meas_idx, prep_idx] = counts.get(f"{meas_idx:0{n_qubits}b}", 0) / float(shots)

    return np.linalg.pinv(M)


def make_noisy_sampler(
    preset: str = "heron",
    shots: int = 2048,
    seed: int = 42,
    noise_scale: float = 1.0,
    n_qubits: int = 2,
    optimization_level: int = 1,
    readout_mitigation: bool = False,
    calib_shots: int = 8192,
    **overrides: Any,
) -> dict[str, Any]:
    """Construct a configured Aer SamplerV2 and kwargs for ``model.set_quantum_mode``."""
    noise_model, spec = build_noise_model(preset=preset, noise_scale=noise_scale, **overrides)
    coupling_map = [
        [i, j] for i in range(n_qubits) for j in range(n_qubits) if i != j
    ]

    if noise_model is not None:
        sampler = SamplerV2(
            default_shots=shots,
            options={
                "backend_options": {"noise_model": noise_model},
                "run_options": {"seed_simulator": seed},
            },
        )
        basis_gates: list[str] | None = list(spec.basis_gates)
        backend: Any = None
        opt_level = optimization_level
        ro_map: list[list[int]] | None = coupling_map
        m_inv = (
            calibrate_readout_mitigation(
                sampler=sampler,
                basis_gates=basis_gates,
                coupling_map=ro_map,
                n_qubits=n_qubits,
                shots=calib_shots,
                optimization_level=opt_level,
            )
            if readout_mitigation
            else None
        )
    else:
        sampler = SamplerV2(
            default_shots=shots,
            options={"run_options": {"seed_simulator": seed}},
        )
        basis_gates = None
        backend = AerSimulator()
        opt_level = 0
        ro_map = None
        m_inv = None

    cua_kwargs: dict[str, Any] = {
        "quantum_backend": "aer",
        "sampler": sampler,
        "backend": backend,
        "shots": shots,
        "basis_gates": basis_gates,
        "coupling_map": ro_map,
        "optimization_level": opt_level,
        "readout_mitigation_matrix": m_inv,
        "use_state_prep_barrier": True,
    }
    return {
        "cua_kwargs": cua_kwargs,
        "spec": spec,
        "noise_model": noise_model,
        "readout_mitigated": m_inv is not None,
    }


def build_differentiable_noise_channel(
    preset: str = "heron",
    noise_scale: float = 1.0,
    n_1q: int = 16,
    n_2q: int = 3,
    **overrides: Any,
) -> dict[str, Any]:
    """Build a differentiable PyTorch 2-qubit probability channel matching an Aer preset.

    Models ``n_1q`` physical 1Q gates (``sx``/``x``), ``n_2q`` native 2Q entangling
    gates (``cz``/``ecr``), global depolarizing survival, ``T1`` amplitude damping
    over total circuit duration, and asymmetric single-qubit readout confusion.
    Returns a dict with ``active``, ``t_matrix`` ((4, 4) float32 tensor),
    ``depol_survival`` (float), and ``spec`` (scaled ``HardwareNoiseSpec``).
    """
    import torch  # type: ignore

    spec = scale_noise_spec(preset=preset, noise_scale=noise_scale, **overrides)
    if not spec.noisy or noise_scale == 0.0:
        return {
            "active": False,
            "t_matrix": torch.eye(4, dtype=torch.float32),
            "depol_survival": 1.0,
            "spec": spec,
        }

    depol_survival = ((1.0 - spec.depol_1q) ** n_1q) * ((1.0 - spec.depol_2q) ** n_2q)
    t_circ_us = (n_1q * spec.gate_time_1q_ns + n_2q * spec.gate_time_2q_ns) * 1e-3
    gamma = (1.0 - math.exp(-t_circ_us / spec.t1_us)) if spec.t1_us > 0.0 else 0.0

    d1 = torch.tensor([[1.0, gamma], [0.0, 1.0 - gamma]], dtype=torch.float32)
    d2 = torch.kron(d1, d1)

    p10 = spec.readout_p10
    p01 = spec.readout_p01
    r1 = torch.tensor(
        [[1.0 - p10, p01], [p10, 1.0 - p01]],
        dtype=torch.float32,
    )
    m_ro = torch.kron(r1, r1)
    t_matrix = m_ro @ d2

    return {
        "active": True,
        "t_matrix": t_matrix,
        "depol_survival": float(depol_survival),
        "spec": spec,
    }


def thermal_relaxation_superop_1q(t1_s: float, t2_s: float, dt_s: float):
    """Exact 4x4 row-stacked Liouville superoperator for 1Q T1/T2 thermal relaxation."""
    import torch  # type: ignore

    if t1_s <= 0.0 or t2_s <= 0.0 or dt_s <= 0.0:
        return torch.eye(4, dtype=torch.float64)
    t2_eff = min(t2_s, 2.0 * t1_s)
    p_reset = 1.0 - math.exp(-dt_s / t1_s)
    exp_t2 = math.exp(-dt_s / t2_eff)
    return torch.tensor(
        [
            [1.0, 0.0, 0.0, p_reset],
            [0.0, exp_t2, 0.0, 0.0],
            [0.0, 0.0, exp_t2, 0.0],
            [0.0, 0.0, 0.0, 1.0 - p_reset],
        ],
        dtype=torch.float64,
    )


def depol_superop_1q(p: float):
    """Exact 4x4 row-stacked Liouville superoperator for 1Q depolarizing noise."""
    import torch  # type: ignore

    eye = torch.eye(4, dtype=torch.float64)
    v = torch.tensor([0.5, 0.0, 0.0, 0.5], dtype=torch.float64)
    t = torch.tensor([1.0, 0.0, 0.0, 1.0], dtype=torch.float64)
    return (1.0 - p) * eye + p * torch.outer(v, t)


def depol_superop_2q(p: float):
    """Exact 16x16 row-stacked Liouville superoperator for 2Q depolarizing noise."""
    import torch  # type: ignore

    eye = torch.eye(16, dtype=torch.float64)
    v = torch.zeros(16, dtype=torch.float64)
    t = torch.zeros(16, dtype=torch.float64)
    for k in range(4):
        idx = k * 4 + k
        v[idx] = 0.25
        t[idx] = 1.0
    return (1.0 - p) * eye + p * torch.outer(v, t)


def kron_superop_1q(s0: Any, s1: Any):
    """Tensor product of two 1Q row-stacked superoperators acting on (q1, q0)."""
    import torch  # type: ignore

    return torch.einsum(
        "abcd,efgh->aebfcgdh",
        s1.reshape(2, 2, 2, 2),
        s0.reshape(2, 2, 2, 2),
    ).reshape(16, 16)


def build_stage_superop(
    spec: HardwareNoiseSpec,
    n_1q_per_qubit: int,
    n_2q: int,
):
    """Build exact 16x16 2Q superoperator for one stage (1Q + 2Q gates)."""
    import torch  # type: ignore

    if not spec.noisy:
        return torch.eye(16, dtype=torch.float64)

    t1_s = spec.t1_us * 1e-6
    t2_s = spec.t2_us * 1e-6
    s1_gate = (
        thermal_relaxation_superop_1q(t1_s, t2_s, spec.gate_time_1q_ns * 1e-9)
        @ depol_superop_1q(spec.depol_1q)
    )
    s1_pow = (
        torch.linalg.matrix_power(s1_gate, n_1q_per_qubit)
        if n_1q_per_qubit > 0
        else torch.eye(4, dtype=torch.float64)
    )
    s_1q = kron_superop_1q(s1_pow, s1_pow)

    th_2q_1 = thermal_relaxation_superop_1q(t1_s, t2_s, spec.gate_time_2q_ns * 1e-9)
    s2_gate = kron_superop_1q(th_2q_1, th_2q_1) @ depol_superop_2q(spec.depol_2q)
    s_2q = (
        torch.linalg.matrix_power(s2_gate, n_2q)
        if n_2q > 0
        else torch.eye(16, dtype=torch.float64)
    )
    return s_2q @ s_1q


def sample_multinomial_probs(
    probs: Any,
    shots: int,
    generator: Any = None,
):
    """Exact vectorized Multinomial(shots, probs) / shots via sequential Binomial chain."""
    import torch  # type: ignore

    orig_device = probs.device
    orig_dtype = probs.dtype
    p = probs.detach().to(device="cpu").to(dtype=torch.float64).clamp(0.0, 1.0)
    p = p / p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    k_dim = p.shape[-1]
    remaining = torch.full(p.shape[:-1], float(shots), dtype=torch.float64)
    counts = torch.zeros_like(p)
    rem_prob = torch.ones_like(remaining)
    for k in range(k_dim - 1):
        pk = (p[..., k] / rem_prob.clamp_min(1e-12)).clamp(0.0, 1.0)
        ck = torch.binomial(remaining, pk, generator=generator)
        counts[..., k] = ck
        remaining = (remaining - ck).clamp_min(0.0)
        rem_prob = (rem_prob - p[..., k]).clamp_min(0.0)
    counts[..., k_dim - 1] = remaining
    return (counts / float(shots)).to(device=orig_device, dtype=orig_dtype)


def calibrate_readout_mitigation_torch(
    spec: HardwareNoiseSpec,
    n_qubits: int = 2,
    shots: int = 8192,
    seed: int = 42,
):
    """Pure-PyTorch readout assignment matrix calibration returning pinv(M) ((4, 4) float32)."""
    import torch  # type: ignore

    if n_qubits != 2:
        raise ValueError(
            f"calibrate_readout_mitigation_torch currently supports n_qubits=2, got {n_qubits}."
        )
    dim = 4
    p10, p01 = spec.readout_p10, spec.readout_p01
    r1 = torch.tensor([[1.0 - p10, p01], [p10, 1.0 - p01]], dtype=torch.float64)
    m_ro = torch.kron(r1, r1)

    t1_s = spec.t1_us * 1e-6
    t2_s = spec.t2_us * 1e-6
    eye4 = torch.eye(4, dtype=torch.float64)
    s_x = (
        thermal_relaxation_superop_1q(t1_s, t2_s, spec.gate_time_1q_ns * 1e-9)
        @ depol_superop_1q(spec.depol_1q)
        if spec.noisy
        else eye4
    )

    m_ideal = torch.zeros((dim, dim), dtype=torch.float64)
    for prep_idx in range(dim):
        psi = torch.zeros(dim, dtype=torch.float64)
        psi[prep_idx] = 1.0
        rho = torch.outer(psi, psi).reshape(16)
        s0 = s_x if (prep_idx & 1) else eye4
        s1 = s_x if ((prep_idx >> 1) & 1) else eye4
        s_prep = kron_superop_1q(s0, s1)
        rho_out = (s_prep @ rho).reshape(4, 4)
        p_meas = torch.diagonal(rho_out).clamp(0.0, 1.0)
        p_ro = (m_ro @ p_meas).clamp(0.0, 1.0)
        p_ro = p_ro / p_ro.sum().clamp_min(1e-12)
        m_ideal[:, prep_idx] = p_ro

    if shots > 0:
        gen = torch.Generator().manual_seed(seed)
        m_meas = sample_multinomial_probs(m_ideal.T, shots=shots, generator=gen).T
    else:
        m_meas = m_ideal
    return torch.linalg.pinv(m_meas).to(dtype=torch.float32)


class TorchQuantumSampler:
    """Vectorized pure-PyTorch 2-qubit density-matrix & superoperator noisy quantum simulator."""

    def __init__(
        self,
        preset: str = "heron",
        shots: int | None = 2048,
        seed: int = 42,
        noise_scale: float = 1.0,
        readout_mitigation: bool = False,
        calib_shots: int = 8192,
        n_1q_prep_per_qubit: int = 3,
        n_2q_prep: int = 1,
        n_1q_unit_per_qubit: int = 5,
        n_2q_unit: int = 2,
        **overrides: Any,
    ):
        import torch  # type: ignore

        self.spec = scale_noise_spec(preset=preset, noise_scale=noise_scale, **overrides)
        self.shots = shots
        self.seed = seed
        self.n_1q_prep_per_qubit = int(n_1q_prep_per_qubit)
        self.n_2q_prep = int(n_2q_prep)
        self.n_1q_unit_per_qubit = int(n_1q_unit_per_qubit)
        self.n_2q_unit = int(n_2q_unit)

        self.s_prep = build_stage_superop(
            self.spec, self.n_1q_prep_per_qubit, self.n_2q_prep
        ).to(dtype=torch.float32)
        self.s_unitary = build_stage_superop(
            self.spec, self.n_1q_unit_per_qubit, self.n_2q_unit
        ).to(dtype=torch.float32)

        p10, p01 = self.spec.readout_p10, self.spec.readout_p01
        r1 = torch.tensor([[1.0 - p10, p01], [p10, 1.0 - p01]], dtype=torch.float32)
        self.m_ro = torch.kron(r1, r1)
        self.m_ro_inv = (
            calibrate_readout_mitigation_torch(
                self.spec, n_qubits=2, shots=calib_shots, seed=seed
            )
            if (readout_mitigation and self.spec.noisy)
            else None
        )
        self._generator = torch.Generator().manual_seed(seed)
        self._device_cache: dict[Any, tuple[Any, Any, Any, Any]] = {}

    def _get_device_tensors(self, device: Any) -> tuple[Any, Any, Any, Any]:
        cached = self._device_cache.get(device)
        if cached is None:
            import torch  # type: ignore

            s_prep = self.s_prep.to(device=device, dtype=torch.float32)
            s_unit = self.s_unitary.to(device=device, dtype=torch.float32)
            m_ro = self.m_ro.to(device=device, dtype=torch.float32)
            m_inv = (
                self.m_ro_inv.to(device=device, dtype=torch.float32)
                if self.m_ro_inv is not None
                else None
            )
            cached = (s_prep, s_unit, m_ro, m_inv)
            self._device_cache[device] = cached
        return cached

    @property
    def readout_mitigated(self) -> bool:
        return self.m_ro_inv is not None

    def run_blocks(
        self,
        x_blocks: Any,
        Q: Any,
        shots: int | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Run (B, num_blocks, 4) vectors through SO(4) blocks Q with exact 2Q noise + shots."""
        import torch  # type: ignore

        t0 = time.perf_counter()
        resolved_shots = self.shots if shots is None else shots
        device = x_blocks.device
        b_dim, n_blocks, block_dim = x_blocks.shape
        if block_dim != 4:
            raise ValueError(
                f"TorchQuantumSampler supports 2-qubit blocks (block_size=4), got {block_dim}."
            )

        r = x_blocks.norm(dim=-1, keepdim=True)
        nonzero = r > 1e-12
        x_hat = torch.where(nonzero, x_blocks / r.clamp_min(1e-12), torch.zeros_like(x_blocks))

        if self.spec.noisy:
            s_prep, s_unit, m_ro, m_inv = self._get_device_tensors(device)
            rho0 = torch.einsum("bni,bnj->bnij", x_hat, x_hat).reshape(b_dim, n_blocks, 16)
            rho_prep = torch.einsum("ij,bnj->bni", s_prep, rho0).reshape(b_dim, n_blocks, 4, 4)
            rho_rot = torch.einsum("nij,bnjk,nlk->bnil", Q, rho_prep, Q).reshape(b_dim, n_blocks, 16)
            rho_fin = torch.einsum("ij,bnj->bni", s_unit, rho_rot).reshape(b_dim, n_blocks, 4, 4)
            p_meas = torch.diagonal(rho_fin, dim1=-2, dim2=-1).clamp(0.0, 1.0)
            p_ro = torch.einsum("ij,bnj->bni", m_ro, p_meas).clamp(0.0, 1.0)
            p_ro = p_ro / p_ro.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        else:
            _, _, _, m_inv = self._get_device_tensors(device)
            p_ro = torch.einsum("noi,bni->bno", Q, x_hat).square().clamp(0.0, 1.0)
            p_ro = p_ro / p_ro.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        if resolved_shots is not None and resolved_shots > 0:
            raw_probs = sample_multinomial_probs(
                p_ro, resolved_shots, generator=self._generator
            )
        else:
            raw_probs = p_ro

        if m_inv is not None:
            mit = torch.einsum("ij,bnj->bni", m_inv, raw_probs).clamp_min(0.0)
            mit_sum = mit.sum(dim=-1, keepdim=True)
            probs = torch.where(mit_sum > 0.0, mit / mit_sum.clamp_min(1e-12), raw_probs)
        else:
            probs = raw_probs

        out = torch.where(
            nonzero,
            torch.sqrt(probs) * r * torch.sign(x_blocks),
            torch.zeros_like(x_blocks),
        )
        sim_seconds = time.perf_counter() - t0
        n_1q = 2 * (self.n_1q_prep_per_qubit + self.n_1q_unit_per_qubit)
        n_2q = self.n_2q_prep + self.n_2q_unit
        stats: dict[str, Any] = {
            "num_circuits": int(b_dim * n_blocks),
            "sample_ops": {
                "sx": int(n_1q),
                self.spec.entangling_gate: int(n_2q),
                "measure": 2,
            },
            "sample_depth": int(
                self.n_1q_prep_per_qubit + self.n_1q_unit_per_qubit + n_2q + 2
            ),
            "sample_2q_gates": int(n_2q),
            "basis_gates": list(self.spec.basis_gates),
            "readout_mitigated": self.m_ro_inv is not None,
            "transpile_seconds": 0.0,
            "sim_seconds": float(sim_seconds),
            "backend": "torch_dm",
        }
        return out, stats


def make_torch_noisy_sampler(
    preset: str = "heron",
    shots: int | None = 2048,
    seed: int = 42,
    noise_scale: float = 1.0,
    n_qubits: int = 2,
    readout_mitigation: bool = False,
    calib_shots: int = 8192,
    **overrides: Any,
) -> dict[str, Any]:
    """Construct a pure-PyTorch ``TorchQuantumSampler`` and kwargs for ``model.set_quantum_mode``."""
    if n_qubits != 2:
        raise ValueError(
            f"make_torch_noisy_sampler currently supports n_qubits=2, got {n_qubits}."
        )
    sampler = TorchQuantumSampler(
        preset=preset,
        shots=shots,
        seed=seed,
        noise_scale=noise_scale,
        readout_mitigation=readout_mitigation,
        calib_shots=calib_shots,
        **overrides,
    )
    return {
        "cua_kwargs": {
            "quantum_backend": "torch",
            "torch_sampler": sampler,
            "shots": shots,
        },
        "spec": sampler.spec,
        "noise_model": None,
        "readout_mitigated": sampler.readout_mitigated,
    }
