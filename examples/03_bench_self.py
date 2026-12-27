"""Self-contained Apple Silicon Metal vs C++20 CPU benchmark (UMA crossover & Roofline GB/s).

Runs entirely from the installed `pauli_metal` package with zero external repo dependencies.
"""

from __future__ import annotations

import statistics
import time
from typing import List, Tuple
import pauli_metal as pm

SUSTAINED_BW_GBS = 320.0  # Apple M1 Max sustained DRAM Roofline (~400 GB/s theoretical peak)


def square_2d_edges(nx: int, ny: int) -> List[List[Tuple[int, int]]]:
    h0, h1, v0, v1 = [], [], [], []
    for y in range(ny):
        for x in range(nx - 1):
            (h0 if x % 2 == 0 else h1).append((y * nx + x, y * nx + x + 1))
    for x in range(nx):
        for y in range(ny - 1):
            (v0 if y % 2 == 0 else v1).append((y * nx + x, (y + 1) * nx + x))
    return [h0, h1, v0, v1]


def heavy_hex_156_layers() -> List[List[Tuple[int, int]]]:
    colors: List[List[Tuple[int, int]]] = [[], [], []]
    for r in range(8):
        base = 20 * r
        cmap = (2, 0, 1, 0) if (r % 2 == 0) else (1, 0, 2, 0)
        for c in range(15):
            colors[cmap[c % 4]].append((base + c, base + c + 1))
    for b in range(7):
        bridge_base = 20 * b + 16
        cols = (3, 7, 11, 15) if (b % 2 == 0) else (1, 5, 9, 13)
        for k, col in enumerate(cols):
            qb = bridge_base + k
            colors[2].append((20 * b + col, qb))
            colors[1].append((qb, 20 * (b + 1) + col))
    return colors


def build_dcd_workload(
    n_qubits: int,
    layers: List[List[Tuple[int, int]]],
    m_steps: int,
    tau: float,
) -> Tuple[pm.PauliSum, pm.Circuit, int]:
    dt = tau / m_steps
    circ = pm.Circuit(n_qubits)
    for s in range(m_steps):
        lam = (s + 0.5) / m_steps
        theta_x = -2.0 * (1.0 - lam) * dt
        theta_zz = -2.0 * lam * dt
        theta_cd = -0.25 / m_steps
        for q in range(n_qubits):
            circ.add_rotation([(q, "X")], theta_x)
        for layer in layers:
            for u, v in layer:
                circ.add_rotation([(u, "Z"), (v, "Z")], theta_zz)
                circ.add_rotation([(u, "Y"), (v, "Z")], theta_cd)
                circ.add_rotation([(u, "Z"), (v, "Y")], theta_cd)
    obs = pm.PauliSum(n_qubits, dtype="float32")
    n_edges = 0
    for layer in layers:
        for u, v in layer:
            obs.add_term([(u, "Z"), (v, "Z")], 1.0)
            n_edges += 1
    return obs, circ, n_edges


def term_bytes(n_qubits: int) -> int:
    return 20 if n_qubits <= 64 else (36 if n_qubits <= 128 else 68)


def bench_case(
    label: str,
    n_qubits: int,
    layers: List[List[Tuple[int, int]]],
    m_steps: int,
    tau: float,
    max_weight: int,
    eps: float,
    gpu_threshold: int = 8192,
    rounds: int = 2,
) -> None:
    obs, circ, n_edges = build_dcd_workload(n_qubits, layers, m_steps, tau)
    trunc = pm.TruncationConfig(max_weight=max_weight, min_abs_coeff=eps)

    def run_cpu():
        t0 = time.perf_counter()
        v, _, st = pm.propagate(obs, circ, trunc=trunc, init_state=pm.InitialState.Plus, backend="cpu")
        return (time.perf_counter() - t0) * 1e3, 0.5 - v / (2.0 * n_edges), st

    def run_metal():
        t0 = time.perf_counter()
        v, _, st = pm.propagate(
            obs, circ, trunc=trunc, init_state=pm.InitialState.Plus,
            backend="metal", gpu_threshold=gpu_threshold,
        )
        return (time.perf_counter() - t0) * 1e3, 0.5 - v / (2.0 * n_edges), st

    # Warmup outside timing
    run_cpu()
    run_metal()

    tc, tm = [], []
    vc = vm = 0.0
    stm = None
    for _ in range(rounds):
        for arm in ("C", "M", "M", "C"):
            if arm == "C":
                dt, vc, _ = run_cpu()
                tc.append(dt)
            else:
                dt, vm, stm = run_metal()
                tm.append(dt)

    med_c, med_m = statistics.median(tc), statistics.median(tm)
    spdup = med_c / med_m
    bytes_moved = term_bytes(n_qubits) * (stm.total_input_terms + stm.total_output_terms) if stm.gpu_gates > 0 else 0
    gbs = (bytes_moved / 1e9) / (med_m / 1e3) if bytes_moved > 0 else 0.0
    print(
        f"{label:28s} | peak={stm.peak_terms:9d} | CPU32={med_c:8.2f} ms | "
        f"Metal={med_m:7.2f} ms | {spdup:5.2f}x | {gbs:5.1f} GB/s ({100*gbs/SUSTAINED_BW_GBS:4.1f}%) "
        f"| |m-c|={abs(vm - vc):.2e}"
    )


def main() -> None:
    if not pm.metal_is_available():
        raise SystemExit("Metal GPU is not available on this machine.")
    print(f"pauli-metal v{pm.__version__} self-benchmark on {pm.metal_device_name()} (interleaved A/B/B/A)\n")

    hh = heavy_hex_156_layers()
    sq8 = square_2d_edges(8, 8)
    sq10 = square_2d_edges(10, 10)

    bench_case("Small-front UMA (<8192)", 156, hh, 1, 0.1, 4, 1e-3, gpu_threshold=8192)
    bench_case("Small-front forced GPU", 156, hh, 1, 0.1, 4, 1e-3, gpu_threshold=0)
    bench_case("156q Heavy-Hex M=3 w<=7", 156, hh, 3, 0.3, 7, 3e-6)
    bench_case("64q 2D 8x8 M=2 w<=7 (W=1)", 64, sq8, 2, 0.2, 7, 1e-5)
    bench_case("100q 2D 10x10 M=2 w<=6 (W=2)", 100, sq10, 2, 0.2, 6, 3e-5)


if __name__ == "__main__":
    main()
