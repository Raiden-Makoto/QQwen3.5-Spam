"""Realistic superconducting QPU noise models and readout mitigation for Qiskit Aer."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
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
        scaled_spec = replace(
            spec,
            depol_1q=0.0,
            depol_2q=0.0,
            readout_p10=0.0,
            readout_p01=0.0,
            noisy=False,
        )
        return None, scaled_spec

    depol_1q = min(spec.depol_1q * noise_scale, 0.75)
    depol_2q = min(spec.depol_2q * noise_scale, 0.90)
    p10 = min(spec.readout_p10 * noise_scale, 0.49)
    p01 = min(spec.readout_p01 * noise_scale, 0.49)

    t1_us = spec.t1_us / noise_scale
    t2_us = min(spec.t2_us / noise_scale, 2.0 * t1_us)
    t1_s = t1_us * 1e-6
    t2_s = t2_us * 1e-6

    scaled_spec = replace(
        spec,
        t1_us=t1_us,
        t2_us=t2_us,
        depol_1q=depol_1q,
        depol_2q=depol_2q,
        readout_p10=p10,
        readout_p01=p01,
        noisy=True,
    )

    noise_model = NoiseModel()

    # Single-qubit physical gates (rz is a noiseless virtual-Z frame update)
    err_1q_depol = depolarizing_error(depol_1q, 1)
    if t1_s > 0.0 and t2_s > 0.0 and spec.gate_time_1q_ns > 0.0:
        err_1q_therm = thermal_relaxation_error(t1_s, t2_s, spec.gate_time_1q_ns * 1e-9)
        err_1q = err_1q_depol.compose(err_1q_therm)
    else:
        err_1q = err_1q_depol
    noise_model.add_all_qubit_quantum_error(err_1q, ["sx", "x"])

    # Two-qubit native entangling gate (cz or ecr)
    err_2q_depol = depolarizing_error(depol_2q, 2)
    if t1_s > 0.0 and t2_s > 0.0 and spec.gate_time_2q_ns > 0.0:
        therm_1q_for_2q = thermal_relaxation_error(t1_s, t2_s, spec.gate_time_2q_ns * 1e-9)
        err_2q_therm = therm_1q_for_2q.tensor(therm_1q_for_2q)
        err_2q = err_2q_depol.compose(err_2q_therm)
    else:
        err_2q = err_2q_depol
    noise_model.add_all_qubit_quantum_error(err_2q, [spec.entangling_gate])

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

    _, spec = build_noise_model(preset=preset, noise_scale=noise_scale, **overrides)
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
