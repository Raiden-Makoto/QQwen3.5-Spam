import json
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

    def cayley_blocks(self) -> torch.Tensor:
        """Compute (num_blocks, block_size, block_size) orthogonal blocks in SO(block_size)."""
        device = self.theta.device
        with torch.autocast(device_type=device.type, enabled=False):
            theta = self.theta.to(dtype=torch.float32)
            A = theta.new_zeros((self.num_blocks, self.block_size, self.block_size))
            A[:, self.triu_row, self.triu_col] = theta
            A = A - A.transpose(-1, -2)
            I = self.eye.to(device=device, dtype=torch.float32)
            Q = torch.linalg.solve(I + A, I - A)
        return Q

    def forward_classical(self, x: torch.Tensor) -> torch.Tensor:
        """Exact PyTorch forward pass: |Q @ x| * sgn(x) computed in float32."""
        if x.shape[-1] != self.hidden_size:
            raise ValueError(
                f"Expected last dimension {self.hidden_size}, got {x.shape[-1]}."
            )
        orig_shape = x.shape
        orig_dtype = x.dtype
        with torch.autocast(device_type=x.device.type, enabled=False):
            x_blocks = x.to(dtype=torch.float32).reshape(-1, self.num_blocks, self.block_size)
            Q = self.cayley_blocks().to(device=x.device)
            rotated = torch.einsum("noi,bni->bno", Q, x_blocks)
            out = rotated.abs() * torch.sign(x_blocks)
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

        if resolved_sampler is None:
            resolved_sampler = SamplerV2()
            if resolved_backend is None:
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
                qc.initialize(x_slice / r, qubits)
                qc.unitary(Q_np[n], qubits)
                qc.measure_all()
                circuits.append(qc)
                meta.append((b, n, r))

        if circuits:
            if resolved_backend is not None:
                tcircuits = transpile(circuits, resolved_backend, optimization_level=resolved_opt)
            else:
                tcircuits = circuits
            results = resolved_sampler.run(tcircuits, shots=resolved_shots).result()
            bit_width = self.n_qubits
            for (b, n, r), pub_res in zip(meta, results):
                counts = pub_res.data.meas.get_counts()
                probs = np.array(
                    [counts.get(f"{k:0{bit_width}b}", 0) for k in range(self.block_size)],
                    dtype=np.float64,
                ) / resolved_shots
                out_np[b, n] = np.sqrt(probs) * r * np.sign(x_np[b, n])

        return torch.from_numpy(out_np).reshape(x.shape).to(device=x.device, dtype=x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_quantum:
            return self.forward_quantum(x)
        return self.forward_classical(x)
