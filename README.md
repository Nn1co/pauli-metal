# pauli-metal

[![CI](https://github.com/Nn1co/pauli-metal/actions/workflows/ci.yml/badge.svg)](https://github.com/Nn1co/pauli-metal/actions/workflows/ci.yml)

Native C++20, Apple Silicon Metal, and Python (`nanobind`) engine for differentiable Heisenberg-picture Pauli propagation and commutator algebra on up to 256 qubits.

## Architecture

- **Bit-packed split-symplectic SoA IR (`cpp/include/pauli/`)**: `PauliWord<W>` supports `W = 1, 2, 4` (up to 64, 128, and 256 qubits) with Hermitian convention $P(x, z) = i^{x \cdot z} X^x Z^z$ and $W + 1$ popcount product phase. On Metal, keys are stored in word-major 32-bit SoA lanes (`2 * W` `uint32_t` planes + real `float` coefficients) matching Apple7 native 32-bit ALUs.
- **$\mathbb{F}_2$-linear partitioning on Metal (`cpp/src/metal/`)**:
  - Dense random full-rank hash $H \in \mathbb{F}_2^{B \times 2N}$ partitions Pauli strings into $P = 2^B$ gap-tolerant slabs (`MTLResourceStorageModeShared` 3-arena ping-pong with batched GPU 3-stage slab prefix scan and rollback).
  - **Zero-repartition Cliffords**: Clifford gates execute in-place while updating the CPU hash columns via $H \leftarrow H S_C^{-1}$.
  - **Canonical-pair 8 KB threadgroup hash**: Pauli rotations $R_G(\theta) = e^{-i\theta G/2}$ stream commuting terms directly and merge anti-commuting pairs $\{P, P \oplus G\}$ in an 8 KB 32-bit CAS threadgroup hash table ($\le 16\text{ KB}$ total TG memory for $2\times$ Apple7 occupancy), with an explicit `delta == 0` $P$-threadgroup specialization, Tier-1 $O(M)$ `bucket_split` ($P \to 2P$), and Tier-2 zero-copy CPU UMA overflow fallback.
  - **UMA CPU/GPU handoff**: Active fronts below `gpu_threshold` (default `8192`) stay on C++20 CPU FP32 with zero dispatch regression (`1.00x` parity on small fronts).
- **Exact noise channels & truncation**: Physical 1-qubit (`Noise1QDepol`: $1 - \frac{4}{3}p_1$) and 2-qubit (`Noise2QDepol`: $1 - \frac{16}{15}p_2$ once per non-identity 2Q support) depolarizing Kraus channels; `max_weight`, `min_abs_coeff`, and `max_terms` truncation with exact `truncated_l2_norm` and GPU term counters.
- **Differentiation & commutator algebra**:
  - CPU supports both 2-pass `rewindgradient` (untruncated noiseless) and `Checkpointed` reverse-mode VJP (truncated/noisy); Metal implements memory-budgeted pooled GPU `Checkpointed` VJP (`ad_memory_budget_mb`, default `2048` MiB).
  - Shared `commutator_i` ($i[H, O]$), `variational_action` ($2^{-N}\mathrm{Tr}(G^2)$), and `inner_product_hs` ($2^{-N}\mathrm{Tr}(AB)$) for counterdiabatic / Krylov calculations.

## Build & Test

Requires macOS on Apple Silicon with Xcode / Metal toolchain, CMake >= 3.24 (default Unix Makefiles; Ninja is not required), and Python >= 3.11.

### C++20 & Metal CTest Suite

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### Python Editable Install & Test Suite

```bash
pip install --no-build-isolation -e .
pytest tests/test_python.py -v
```

GitHub Actions CI (`.github/workflows/ci.yml`, `macos-15` Apple Silicon) compiles all C++20 targets and MSL 3.1 shaders with `-Werror` and runs CTest + `pytest`; on headless CI VMs where `MTLCreateSystemDefaultDevice()` is absent, `test_metal` and Metal `pytest` cases skip cleanly while all CPU tests run in full.

## Quickstart

```python
import pauli_metal as pm

print(pm.metal_is_available(), pm.metal_device_name())

# 156-qubit heavy-hex / large-N propagation on Metal (FP32)
obs = pm.PauliSum(num_qubits=156, dtype="float32")
obs.add_term([(0, "Z"), (1, "Z")], 1.0)

circ = pm.Circuit(num_qubits=156)
circ.add_rotation([(0, "Z"), (1, "Z")], -0.2, param_index=0)
circ.add_rotation([(0, "Y"), (1, "Z")], -0.35, param_index=1)
circ.add_rotation([(0, "Z"), (1, "Y")], -0.35, param_index=1)
circ.add_noise_2q(0, 1, p2=0.01)

trunc = pm.TruncationConfig(max_weight=6, min_abs_coeff=1e-4)
val, evolved, stats = pm.propagate(
    obs, circ, trunc=trunc, init_state=pm.InitialState.Plus, backend="metal"
)

# Checkpointed reverse-mode AD on Metal GPU (memory-budgeted replay pool)
val_g, grad_gates, stats_g = pm.propagate_with_grad(
    obs, circ, trunc=trunc, init_state=pm.InitialState.Plus,
    mode="checkpointed", backend="metal", ad_memory_budget_mb=2048
)
grad_params = pm.aggregate_param_grads(circ, grad_gates)

# Exact Hermitian commutator i[H, O] and normalized action 2^-N Tr(G^2)
H = pm.PauliSum(2, dtype="float64"); H.add_term([(0, "X")], 1.0)
O = pm.PauliSum(2, dtype="float64"); O.add_term([(0, "Z")], 1.0)
comm = pm.commutator_i(H, O)
action = pm.variational_action(comm)  # 4.0
```

## Known Limits & Approximations

- **Metal FP32 precision**: Apple7 Metal shaders operate in `float32` only (`dtype="float32"`). Use `backend="cpu"` with `dtype="float64"` when FP64 precision is required.
- **Metal AD mode & memory budget**: Metal AD supports `mode="checkpointed"` only (CPU supports both `checkpointed` and untruncated noiseless `rewind`). `ad_memory_budget_mb` (default `2048` MiB) bounds the GPU replay arena pool (minimum 2 arenas), automatically sub-windowing segments that exceed the pool cap; host UMA checkpoint memory is controlled separately by `checkpoint_stride`.
- **Exact vs. truncated AD semantics**: Untruncated AD (both `Checkpointed` with `min_abs_coeff == 0, max_terms == 0` and CPU `Rewind`) preserves exact-zero active terms produced by destructive interference (e.g., $\cos(\pi/4) - \sin(\pi/4) = 0$) so terminal and mid-circuit adjoints remain exact. Truncated Checkpointed AD (`min_abs_coeff > 0` or `max_terms > 0`) differentiates the truncated forward trajectory via straight-through VJP over surviving terms (dropped terms receive zero adjoint).
- **Explicit runtime guards**: Differentiating a rotation gate within `1e-12` of a multiple of $\pi/2$ raises `ValueError` (warm-start parameterized angles off multiples of $\pi/2$). `max_freq > 0` and `max_sins > 0` truncation parameters are not implemented and raise `ValueError`.

## Apple M1 Max Benchmarks (Interleaved A/B/B/A)

Measured on an idle Apple M1 Max on AC power (Apple7, 32 GPU cores, 10 CPU cores [8P+2E], 32 GB UMA, 320 GB/s sustained DRAM Roofline), 3 interleaved A/B/B/A blocks (6 timed runs/arm) after warmup, with `cpu_fallback_pairs = 0` on all workloads and exact GPU byte counters (`total_input_terms` + `total_output_terms`).

### Metal GPU (`float32`) vs. `pauli-metal` C++20 CPU (`float32`, 1 thread)

AD workloads (`W3a`/`W3b`) use identical `checkpoint_stride = 48` on both CPU and Metal and verify both scalar expectation parity and per-gate gradient parity (`max|grad_metal - grad_cpu32|`).

| Workload | Qubits (`W`) | Peak Terms | CPU32 Med | Metal Med | Speedup | Exact BW (`%320 GB/s`) | `|Metal - CPU32|` | `max|g_M - g_C|` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 156q Heavy-Hex DCD `M=3, w<=7` | 156 (`4`) | 238,201 | 814.3 ms | **196.5 ms** | **4.14x** | 100.6 GB/s (31.4%) | `1.06e-08` | — |
| 156q Heavy-Hex DCD `M=3, w<=8` | 156 (`4`) | 384,278 | 1,301.7 ms | **254.2 ms** | **5.12x** | 119.1 GB/s (37.2%) | `8.36e-09` | — |
| 156q Heavy-Hex Noisy `M=4, p2=0.01` | 156 (`4`) | 129,442 | 1,182.9 ms | **248.2 ms** | **4.77x** | **137.1 GB/s (42.8%)** | `5.65e-09` | — |
| 64q 2D `8x8` DCD `M=2, w<=7` | 64 (`1`) | 2,394,670 | 3,402.4 ms | **417.5 ms** | **8.15x** | 52.3 GB/s (16.3%) | `3.24e-08` | — |
| 100q 2D `10x10` DCD `M=2, w<=6` | 100 (`2`) | 1,076,692 | 2,342.1 ms | **294.5 ms** | **7.95x** | 104.5 GB/s (32.7%) | `1.29e-08` | — |
| 156q Heavy-Hex **AD** `M=1, stride=48` | 156 (`4`) | 43,034 | 730.3 ms | **199.3 ms** | **3.66x** | 29.3 GB/s (9.1%) | `2.12e-09` | `5.21e-08` |
| 156q Heavy-Hex **AD** `M=2, stride=48` | 156 (`4`) | 67,737 | 3,267.1 ms | **569.6 ms** | **5.74x** | 50.5 GB/s (15.8%) | `6.26e-09` | `1.47e-07` |
| Small-front negative control (`< 8192`) | 156 (`4`) | 4,359 | 12.50 ms | **12.49 ms** | **1.00x** | 0.0 (CPU UMA path) | `0.00e+00` | — |

### Metal GPU (`float32`) vs. `PauliPropagation.jl` v0.10.0 (Julia 1.13.5, 1T & 10T, `Float64`)

Identical exported circuits, persistent Julia subprocess (`-t 10`), 2 full JIT warmup passes excluded from timing, and 3 interleaved `P/J/M/M/J/P` blocks (6 timed runs/arm). Benchmarks both the standard 1-thread `PauliSum` dict container and the tuned 10-thread zone-partitioned `MultiPauliSum(VectorPauliSum, 16)` container (`Float64` real 8 B/coeff, verified faster than `Float32` in `PauliPropagation.jl` v0.10.0). Single-threaded C++ CPU FP64 parity against `PauliPropagation.jl` is `<= 4.44e-16` on all four workloads.

| Workload | Qubits (`W`) | Peak Terms | `PauliSum` 1T | `MultiPauliSum` 10T | `pauli-metal` Metal | vs. JL 1T | vs. JL 10T | `|Metal - JL|` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 156q Heavy-Hex DCD `M=3, w<=7` | 156 (`4`) | 238,201 | 2,306.9 ms | 352.4 ms | **198.6 ms** | **11.62x** | **1.77x** | `1.20e-08` |
| 156q Heavy-Hex DCD `M=3, w<=8` | 156 (`4`) | 384,278 | 3,696.4 ms | 462.1 ms | **256.2 ms** | **14.43x** | **1.80x** | `1.17e-08` |
| 64q 2D `8x8` DCD `M=2, w<=7` | 64 (`1`) | 2,394,670 | 11,504.2 ms | 650.2 ms | **418.1 ms** | **27.52x** | **1.56x** | `2.43e-08` |
| 100q 2D `10x10` DCD `M=2, w<=6` | 100 (`2`) | 1,076,692 | 7,649.9 ms | 730.0 ms | **294.3 ms** | **25.99x** | **2.48x** | `1.90e-08` |

### Metal GPU (`float32`) vs. `paulistrings-rs` v0.2.0 (10-Core Rayon Rust CPU, `Complex64`)

Identical exported circuits and truncation cutoffs (`And(WeightCutoff, CoefficientThreshold)`). Comparison context: `paulistrings-rs` v0.2.0 stores `Complex64` coefficients (16 B/coeff, FP64) across 10 CPU threads, whereas `pauli-metal` stores real `float32` coefficients (4 B/coeff) on Metal GPU and additionally supports native GPU Checkpointed AD. Single-threaded C++ CPU FP64 parity against `paulistrings-rs` is `< 1e-12` on all four workloads.

| Workload | Qubits (`W`) | Peak Terms | `paulistrings-rs` 10T | `pauli-metal` Metal | Metal vs. Rust 10T | `|Metal - Rust|` |
|---|---:|---:|---:|---:|---:|---:|
| 156q Heavy-Hex DCD `M=3, w<=7` | 156 (`4`) | 238,201 | 395.4 ms | **199.9 ms** | **1.98x** | `1.20e-08` |
| 156q Heavy-Hex DCD `M=3, w<=8` | 156 (`4`) | 384,278 | 532.9 ms | **256.6 ms** | **2.08x** | `1.17e-08` |
| 64q 2D `8x8` DCD `M=2, w<=7` | 64 (`1`) | 2,394,670 | 713.7 ms | **407.1 ms** | **1.75x** | `2.43e-08` |
| 100q 2D `10x10` DCD `M=2, w<=6` | 100 (`2`) | 1,076,692 | 623.5 ms | **291.1 ms** | **2.14x** | `1.90e-08` |

Across all four workloads on M1 Max, `pauli-metal` Metal (`float32`) runs `11.6x–27.5x` faster than 1T `PauliPropagation.jl`, `1.56x–2.48x` faster than tuned 10T `PauliPropagation.jl` (`MultiPauliSum`), and `1.75x–2.14x` faster than 10T `paulistrings-rs` (`Complex64`), while matching FP64 baselines to `<= 2.43e-08`.

## License

MIT — see [LICENSE](LICENSE).
