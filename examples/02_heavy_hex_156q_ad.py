"""Self-contained 156-qubit heavy-hex noisy counterdiabatic optimization via Metal Checkpointed AD.

Constructs the 156-qubit, 176-edge heavy-hex lattice with analytical 3-edge coloring,
builds a 1-step digitized counterdiabatic (DCD) TFIM circuit with 2-qubit depolarizing
noise (p2 = 0.01), and runs gradient descent on the 3 variational angles using Metal GPU AD.
"""

from __future__ import annotations

import time
from typing import List, Tuple
import numpy as np
import pauli_metal as pm


def build_heavy_hex_156() -> Tuple[int, List[Tuple[int, int]], List[List[Tuple[int, int]]]]:
    """Return (num_qubits=156, edges[176], 3-edge-coloring layers) for heavy-hex topology."""
    edges: List[Tuple[int, int]] = []
    colors: List[List[Tuple[int, int]]] = [[], [], []]
    even_row_map = (2, 0, 1, 0)
    odd_row_map = (1, 0, 2, 0)

    for r in range(8):
        base = 20 * r
        cmap = even_row_map if (r % 2 == 0) else odd_row_map
        for c in range(15):
            e = (base + c, base + c + 1)
            edges.append(e)
            colors[cmap[c % 4]].append(e)

    for b in range(7):
        bridge_base = 20 * b + 16
        cols = (3, 7, 11, 15) if (b % 2 == 0) else (1, 5, 9, 13)
        for k, col in enumerate(cols):
            q_bridge = bridge_base + k
            e_top = (20 * b + col, q_bridge)
            e_bot = (q_bridge, 20 * (b + 1) + col)
            edges.extend([e_top, e_bot])
            colors[2].append(e_top)
            colors[1].append(e_bot)

    return 156, edges, colors


def build_dcd_circuit(
    n_qubits: int,
    colors: List[List[Tuple[int, int]]],
    theta_x: float,
    theta_zz: float,
    theta_cd: float,
    p2: float = 0.01,
) -> pm.Circuit:
    """1-step digitized counterdiabatic TFIM circuit with per-CZ 2Q depolarizing noise."""
    circ = pm.Circuit(n_qubits)
    for q in range(n_qubits):
        circ.add_rotation([(q, "X")], theta_x, param_index=0)
    for layer in colors:
        for u, v in layer:
            circ.add_rotation([(u, "Z"), (v, "Z")], theta_zz, param_index=1)
            circ.add_rotation([(u, "Y"), (v, "Z")], theta_cd, param_index=2)
            circ.add_rotation([(u, "Z"), (v, "Y")], theta_cd, param_index=2)
            if p2 > 0.0:
                circ.add_noise_2q(u, v, p2)
                circ.add_noise_2q(u, v, p2)
    return circ


def main() -> None:
    n_qubits, edges, colors = build_heavy_hex_156()
    n_edges = len(edges)
    backend = "metal" if pm.metal_is_available() else "cpu"
    print(f"156-qubit heavy-hex ({n_edges} edges, 3 color layers) | backend={backend} ({pm.metal_device_name()})")

    obs = pm.PauliSum(n_qubits, dtype="float32")
    for u, v in edges:
        obs.add_term([(u, "Z"), (v, "Z")], 1.0)

    trunc = pm.TruncationConfig(max_weight=5, min_abs_coeff=1e-4)
    # Warm-started off multiples of pi/2; optimizes nearest-neighbor defect density n_def = 0.5 - <sum ZZ> / (2|E|).
    params = np.array([-0.10, -0.10, -0.25], dtype=np.float64)
    lr = 0.35

    t_start = time.perf_counter()
    for step in range(5):
        circ = build_dcd_circuit(n_qubits, colors, params[0], params[1], params[2], p2=0.01)
        t0 = time.perf_counter()
        val, g_gates, st = pm.propagate_with_grad(
            obs,
            circ,
            trunc=trunc,
            init_state=pm.InitialState.Plus,
            mode="checkpointed",
            checkpoint_stride=48,
            backend=backend,
            ad_memory_budget_mb=2048,
        )
        dt_ms = (time.perf_counter() - t0) * 1e3
        n_def = 0.5 - val / (2.0 * n_edges)
        g_params = -pm.aggregate_param_grads(circ, g_gates) / (2.0 * n_edges)
        print(
            f"  step {step}: n_def={n_def:.6f} | params={np.round(params, 4).tolist()} "
            f"| grad={np.round(g_params, 5).tolist()} | peak={st.peak_terms:6d} | {dt_ms:6.1f} ms"
        )
        params = params - lr * g_params

    total_s = time.perf_counter() - t_start
    print(f"Completed 5 Metal Checkpointed AD steps on 156 qubits in {total_s:.2f} s.")


if __name__ == "__main__":
    main()
