import json
import time
from pathlib import Path
from typing import Any

import torch # type: ignore
import torch.nn as nn # type: ignore

PROJECT_ROOT = Path(__file__).parent.parent.parent
CONFIG_PATH = PROJECT_ROOT / "qwen35-config.json"
config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
hidden_size = config["text_config"]["hidden_size"]


class CayleyUnitaryAdapter(nn.Module):
    """Block-diagonal Cayley Unitary Adapter (CUA) for Qwen3.5.

    Splits a hidden vector of size ``hidden_size`` (default 2,048) into
    ``num_blocks`` independent ``block_size x block_size`` orthogonal blocks
    (default 512 x 4x4, i.e., 2-qubit blocks):

        Q_n = (I + A_n)^{-1} (I - A_n),   A_n^T = -A_n
        y_n = |Q_n @ x_n| * sgn(x_n)

    - Training / fast inference (``use_quantum=False``): exact PyTorch math.
    - Quantum inference (``use_quantum=True``): raw Qiskit ``SamplerV2``
      measurement probabilities reconstructed as ``sqrt(p) * ||x_n|| * sgn(x_n)``.
    """

    def __init__(
        self,
        hidden_size: int = hidden_size,
        block_size: int = 4,
        use_quantum: bool = False,
        shots: int = 4096,
        sampler: Any = None,
        backend: Any = None,
        optimization_level: int = 0,
        quantum_last_token_only: bool = False,
        quantum_backend: str = "torch",
        torch_sampler: Any = None,
        basis_gates: list[str] | None = None,
        coupling_map: list[list[int]] | None = None,
        readout_mitigation_matrix: Any = None,
        use_state_prep_barrier: bool = True,
        train_noise_preset: str | None = None,
        train_noise_scale: float = 1.0,
        train_noise_shots: int | None = None,
    ):
        super().__init__()
        if block_size < 2 or (block_size & (block_size - 1)) != 0:
            raise ValueError(f"block_size must be a power of 2 >= 2, got {block_size}.")
        if hidden_size % block_size != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by block_size ({block_size})."
            )

        self.hidden_size = hidden_size
        self.block_size = block_size
        self.num_blocks = hidden_size // block_size
        self.n_qubits = block_size.bit_length() - 1
        self.num_params_per_block = block_size * (block_size - 1) // 2

        # Zero-init -> A_n = 0 -> Q_n = I -> exact identity |I @ x| * sgn(x) = x at step 0
        self.theta = nn.Parameter(
            torch.zeros(self.num_blocks, self.num_params_per_block, dtype=torch.float32)
        )

        triu_row, triu_col = torch.triu_indices(block_size, block_size, offset=1)
        self.register_buffer("triu_row", triu_row, persistent=False)
        self.register_buffer("triu_col", triu_col, persistent=False)
        self.register_buffer("eye", torch.eye(block_size, dtype=torch.float32), persistent=False)

        self.use_quantum = use_quantum
        self.shots = shots
        self.sampler = sampler
        self.backend = backend
        self.optimization_level = optimization_level
        self.quantum_last_token_only = quantum_last_token_only
        self.quantum_backend = (
            "aer" if (sampler is not None and torch_sampler is None) else quantum_backend
        )
        self.torch_sampler = torch_sampler
        self.basis_gates = basis_gates
        self.coupling_map = coupling_map
        self.readout_mitigation_matrix = readout_mitigation_matrix
        self.use_state_prep_barrier = use_state_prep_barrier
        self.last_quantum_stats: dict[str, Any] | None = None

        # Optional differentiable hardware noise channel for noise-aware training (NAT)
        self.register_buffer(
            "_noise_t_matrix",
            torch.eye(block_size, dtype=torch.float32),
            persistent=False,
        )
        self._noise_active: bool = False
        self._noise_depol_survival: float = 1.0
        self.train_noise_preset: str | None = None
        self.train_noise_scale: float = 1.0
        self.train_noise_shots: int | None = None
        self._cached_q: torch.Tensor | None = None
        self._cached_q_key: tuple[int, torch.device] | None = None
        if train_noise_preset is not None:
            self.set_classical_noise(
                preset=train_noise_preset,
                noise_scale=train_noise_scale,
                shots=train_noise_shots,
            )

    def set_classical_noise(
        self,
        preset: str | None,
        noise_scale: float = 1.0,
        shots: int | None = 2048,
    ) -> None:
        """Enable or disable the differentiable PyTorch superconducting noise channel."""
        if preset is None or preset == "ideal" or noise_scale == 0.0:
            self._noise_active = False
            self._noise_depol_survival = 1.0
            self._noise_t_matrix = torch.eye(
                self.block_size, device=self.theta.device, dtype=torch.float32
            )
            self.train_noise_preset = None
            self.train_noise_scale = float(noise_scale)
            self.train_noise_shots = None
            return

        if self.block_size != 4:
            raise ValueError(
                f"Differentiable noise channel currently supports block_size=4 (2 qubits), got {self.block_size}."
            )
        from .quantum_noise import build_differentiable_noise_channel

        ch = build_differentiable_noise_channel(preset=preset, noise_scale=noise_scale)
        self._noise_active = bool(ch["active"])
        self._noise_depol_survival = float(ch["depol_survival"])
        self._noise_t_matrix = ch["t_matrix"].to(
            device=self.theta.device, dtype=torch.float32
        )
        self.train_noise_preset = preset
        self.train_noise_scale = float(noise_scale)
        self.train_noise_shots = shots

    def cayley_blocks(self) -> torch.Tensor:
        """Compute (num_blocks, block_size, block_size) orthogonal blocks in SO(block_size)."""
        device = self.theta.device
        if not self.training:
            cache_key = (self.theta._version, device)
            if self._cached_q is not None and self._cached_q_key == cache_key:
                return self._cached_q
        else:
            self._cached_q = None
            self._cached_q_key = None

        with torch.autocast(device_type=device.type, enabled=False):
            theta = self.theta if self.theta.dtype == torch.float32 else self.theta.to(dtype=torch.float32)
            if self.block_size == 4:
                z = torch.zeros_like(theta[:, 0])
                t0, t1, t2, t3, t4, t5 = theta.unbind(dim=-1)
                r0 = torch.stack((z, t0, t1, t2), dim=-1)
                r1 = torch.stack((-t0, z, t3, t4), dim=-1)
                r2 = torch.stack((-t1, -t3, z, t5), dim=-1)
                r3 = torch.stack((-t2, -t4, -t5, z), dim=-1)
                A = torch.stack((r0, r1, r2, r3), dim=-2)
            else:
                A = theta.new_zeros((self.num_blocks, self.block_size, self.block_size))
                A[:, self.triu_row, self.triu_col] = theta
                A = A - A.transpose(-1, -2)
            I = (
                self.eye
                if (self.eye.device == device and self.eye.dtype == torch.float32)
                else self.eye.to(device=device, dtype=torch.float32)
            )
            Q = torch.linalg.solve(I + A, I - A)

        if not self.training:
            self._cached_q = Q.detach()
            self._cached_q_key = (self.theta._version, device)
            return self._cached_q
        return Q

    def forward_classical(self, x: torch.Tensor) -> torch.Tensor:
        """Exact PyTorch forward pass (or differentiable noisy channel when NAT is active)."""
        if x.shape[-1] != self.hidden_size:
            raise ValueError(
                f"Expected last dimension {self.hidden_size}, got {x.shape[-1]}."
            )
        orig_shape = x.shape
        orig_dtype = x.dtype
        with torch.autocast(device_type=x.device.type, enabled=False):
            x_blocks = x.to(dtype=torch.float32).reshape(-1, self.num_blocks, self.block_size)
            Q = self.cayley_blocks()
            if Q.device != x.device:
                Q = Q.to(device=x.device)
            if not self._noise_active:
                rotated = torch.einsum("noi,bni->bno", Q, x_blocks)
                out = rotated.abs() * torch.sign(x_blocks)
            else:
                r_sq = x_blocks.square().sum(dim=-1, keepdim=True)
                nonzero = r_sq > 1e-24
                r = torch.sqrt(r_sq.clamp_min(1e-24))
                x_hat = torch.where(nonzero, x_blocks / r, torch.zeros_like(x_blocks))
                p_ideal = torch.einsum("noi,bni->bno", Q, x_hat).square()
                lam = self._noise_depol_survival
                p_depol = lam * p_ideal + (1.0 - lam) / float(self.block_size)
                t_mat = (
                    self._noise_t_matrix
                    if (self._noise_t_matrix.device == x.device and self._noise_t_matrix.dtype == torch.float32)
                    else self._noise_t_matrix.to(device=x.device, dtype=torch.float32)
                )
                p_noisy = torch.einsum("ij,bnj->bni", t_mat, p_depol).clamp_min(1e-6)
                if (
                    self.training
                    and self.train_noise_shots is not None
                    and self.train_noise_shots > 0
                ):
                    std = torch.sqrt(
                        (p_noisy * (1.0 - p_noisy) / float(self.train_noise_shots)).clamp_min(
                            1e-12
                        )
                    )
                    p_noisy = (p_noisy + std * torch.randn_like(p_noisy)).clamp_min(1e-6)
                    p_noisy = p_noisy / p_noisy.sum(dim=-1, keepdim=True)
                out = torch.where(
                    nonzero,
                    torch.sqrt(p_noisy) * r * torch.sign(x_blocks),
                    torch.zeros_like(x_blocks),
                )
        return out.reshape(orig_shape).to(dtype=orig_dtype)

    @torch.no_grad()
    def forward_quantum(
        self,
        x: torch.Tensor,
        sampler: Any = None,
        backend: Any = None,
        shots: int | None = None,
        optimization_level: int | None = None,
        quantum_last_token_only: bool | None = None,
        basis_gates: list[str] | None = None,
        coupling_map: list[list[int]] | None = None,
        readout_mitigation_matrix: Any = None,
        use_state_prep_barrier: bool | None = None,
        quantum_backend: str | None = None,
    ) -> torch.Tensor:
        """Run all blocks through a raw Qiskit SamplerV2 primitive and reconstruct signs."""
        if x.shape[-1] != self.hidden_size:
            raise ValueError(
                f"Expected last dimension {self.hidden_size}, got {x.shape[-1]}."
            )

        resolved_last_only = (
            self.quantum_last_token_only
            if quantum_last_token_only is None
            else quantum_last_token_only
        )
        if resolved_last_only and x.ndim == 3 and x.shape[1] > 1:
            prefix = self.forward_classical(x[:, :-1, :])
            last = self.forward_quantum(
                x[:, -1:, :],
                sampler=sampler,
                backend=backend,
                shots=shots,
                optimization_level=optimization_level,
                quantum_last_token_only=False,
                basis_gates=basis_gates,
                coupling_map=coupling_map,
                readout_mitigation_matrix=readout_mitigation_matrix,
                use_state_prep_barrier=use_state_prep_barrier,
            )
            return torch.cat([prefix, last], dim=1)

        import numpy as np # type: ignore
        from qiskit import QuantumCircuit, transpile # type: ignore
        from qiskit_aer import AerSimulator # type: ignore
        from qiskit_aer.primitives import SamplerV2 # type: ignore

        resolved_shots = self.shots if shots is None else shots
        resolved_opt = self.optimization_level if optimization_level is None else optimization_level
        resolved_sampler = self.sampler if sampler is None else sampler
        resolved_backend = self.backend if backend is None else backend
        resolved_basis_gates = self.basis_gates if basis_gates is None else basis_gates
        resolved_coupling_map = self.coupling_map if coupling_map is None else coupling_map
        resolved_ro_inv = (
            self.readout_mitigation_matrix
            if readout_mitigation_matrix is None
            else readout_mitigation_matrix
        )
        resolved_barrier = (
            self.use_state_prep_barrier
            if use_state_prep_barrier is None
            else use_state_prep_barrier
        )

        if resolved_sampler is None:
            resolved_sampler = SamplerV2()
            if resolved_backend is None and resolved_basis_gates is None:
                resolved_backend = AerSimulator()

        # Compute Cayley blocks in float64 so Q_n passes Qiskit's strict unitarity check (~1e-8 tol)
        theta_np = self.theta.detach().cpu().to(dtype=torch.float64).numpy()
        A_np = np.zeros((self.num_blocks, self.block_size, self.block_size), dtype=np.float64)
        triu_r = self.triu_row.cpu().numpy()
        triu_c = self.triu_col.cpu().numpy()
        A_np[:, triu_r, triu_c] = theta_np
        A_np = A_np - np.swapaxes(A_np, -1, -2)
        I_np = np.eye(self.block_size, dtype=np.float64)
        Q_np = np.linalg.solve(I_np + A_np, I_np - A_np)
        x_np = (
            x.detach()
            .cpu()
            .to(dtype=torch.float32)
            .numpy()
            .reshape(-1, self.num_blocks, self.block_size)
            .astype(np.float64)
        )
        out_np = np.zeros_like(x_np)

        qubits = list(range(self.n_qubits))
        circuits: list[QuantumCircuit] = []
        meta: list[tuple[int, int, float]] = []

        for b in range(x_np.shape[0]):
            for n in range(self.num_blocks):
                x_slice = x_np[b, n]
                r = float(np.linalg.norm(x_slice))
                if r <= 1e-12:
                    continue
                qc = QuantumCircuit(self.n_qubits)
                # Pure unitary state preparation from |0...0> (no non-unitary reset gate)
                qc.prepare_state(x_slice / r, qubits)
                if resolved_barrier:
                    qc.barrier(qubits)
                qc.unitary(Q_np[n], qubits)
                qc.measure_all()
                circuits.append(qc)
                meta.append((b, n, r))

        if circuits:
            t_transpile_start = time.perf_counter()
            if resolved_basis_gates is not None:
                # Pass basis_gates directly (NOT backend=AerSimulator) so prepare_state
                # and unitary genuinely decompose into physical 1Q/2Q native gates.
                tcircuits = transpile(
                    circuits,
                    basis_gates=list(resolved_basis_gates),
                    coupling_map=resolved_coupling_map,
                    optimization_level=resolved_opt,
                )
            elif resolved_backend is not None:
                tcircuits = transpile(circuits, resolved_backend, optimization_level=resolved_opt)
            else:
                tcircuits = circuits
            transpile_seconds = time.perf_counter() - t_transpile_start

            t_sim_start = time.perf_counter()
            results = resolved_sampler.run(tcircuits, shots=resolved_shots).result()
            sim_seconds = time.perf_counter() - t_sim_start

            ro_inv_np = (
                np.asarray(resolved_ro_inv, dtype=np.float64)
                if resolved_ro_inv is not None
                else None
            )
            bit_width = self.n_qubits
            for (b, n, r), pub_res in zip(meta, results):
                counts = pub_res.data.meas.get_counts()
                raw_probs = np.array(
                    [counts.get(f"{k:0{bit_width}b}", 0) for k in range(self.block_size)],
                    dtype=np.float64,
                ) / resolved_shots
                if ro_inv_np is not None:
                    mit_probs = np.clip(ro_inv_np @ raw_probs, 0.0, None)
                    mit_sum = float(mit_probs.sum())
                    probs = mit_probs / mit_sum if mit_sum > 0.0 else raw_probs
                else:
                    probs = raw_probs
                out_np[b, n] = np.sqrt(probs) * r * np.sign(x_np[b, n])

            sample_ops = {str(k): int(v) for k, v in tcircuits[0].count_ops().items()}
            self.last_quantum_stats = {
                "num_circuits": len(tcircuits),
                "sample_ops": sample_ops,
                "sample_depth": int(tcircuits[0].depth()),
                "sample_2q_gates": int(
                    sum(sample_ops.get(g, 0) for g in ("cz", "cx", "ecr", "rzz"))
                ),
                "basis_gates": list(resolved_basis_gates) if resolved_basis_gates is not None else None,
                "readout_mitigated": ro_inv_np is not None,
                "transpile_seconds": float(transpile_seconds),
                "sim_seconds": float(sim_seconds),
            }

        return torch.from_numpy(out_np).reshape(x.shape).to(device=x.device, dtype=x.dtype)

    @torch.no_grad()
    def forward_quantum_torch(
        self,
        x: torch.Tensor,
        torch_sampler: Any = None,
        shots: int | None = None,
        quantum_last_token_only: bool | None = None,
        quantum_backend: str | None = None,
    ) -> torch.Tensor:
        """Run all 2-qubit blocks through the vectorized pure-PyTorch density-matrix simulator."""
        if x.shape[-1] != self.hidden_size:
            raise ValueError(
                f"Expected last dimension {self.hidden_size}, got {x.shape[-1]}."
            )

        resolved_last_only = (
            self.quantum_last_token_only
            if quantum_last_token_only is None
            else quantum_last_token_only
        )
        if resolved_last_only and x.ndim == 3 and x.shape[1] > 1:
            prefix = self.forward_classical(x[:, :-1, :])
            last = self.forward_quantum_torch(
                x[:, -1:, :],
                torch_sampler=torch_sampler,
                shots=shots,
                quantum_last_token_only=False,
            )
            return torch.cat([prefix, last], dim=1)

        resolved_sampler = self.torch_sampler if torch_sampler is None else torch_sampler
        if resolved_sampler is None:
            from .quantum_noise import TorchQuantumSampler

            resolved_shots = self.shots if shots is None else shots
            resolved_sampler = TorchQuantumSampler(preset="ideal", shots=resolved_shots)
        else:
            # Respect explicit shots override; otherwise use sampler's configured shots (including None = exact).
            resolved_shots = shots

        orig_shape = x.shape
        orig_dtype = x.dtype
        with torch.autocast(device_type=x.device.type, enabled=False):
            x_blocks = x.to(dtype=torch.float32).reshape(-1, self.num_blocks, self.block_size)
            Q = self.cayley_blocks().to(device=x.device)
            out_blocks, stats = resolved_sampler.run_blocks(
                x_blocks, Q, shots=resolved_shots
            )
        self.last_quantum_stats = stats
        return out_blocks.reshape(orig_shape).to(dtype=orig_dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_quantum:
            if self.quantum_backend == "torch":
                return self.forward_quantum_torch(x)
            return self.forward_quantum(x)
        return self.forward_classical(x)
