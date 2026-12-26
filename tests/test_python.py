"""Python API, CPU/Metal parity, exact-zero AD, and runtime guard tests for pauli-metal."""

import math
import numpy as np
import pytest

import pauli_metal as pm

requires_metal = pytest.mark.skipif(
    not pm.metal_is_available(),
    reason="no Metal GPU device available",
)


def test_pauli_sum_and_circuit_basics():
    obs = pm.PauliSum(4, dtype="float64")
    obs.add_term("ZZII", 1.5)
    obs.add_term({0: "Z", 1: "Z"}, 0.5)
    obs.add_term([(2, "X")], -0.25)
    obs.add_identity(0.1)
    obs.canonicalize()

    assert obs.num_qubits == 4
    assert obs.dtype == "float64"
    assert len(obs) == 3
    assert math.isclose(obs.expectation(pm.InitialState.Zero), 2.1, abs_tol=1e-12)
    assert math.isclose(obs.expectation(pm.InitialState.Plus), -0.15, abs_tol=1e-12)
    assert np.allclose(sorted(obs.coeffs()), [-0.25, 0.1, 2.0])

    scaled = 2.0 * obs - obs
    assert math.isclose(scaled.expectation(pm.InitialState.Zero), 2.1, abs_tol=1e-12)

    circ = pm.Circuit(4)
    circ.add_clifford("H", 0)
    circ.add_clifford(pm.CliffordType.CNOT, 0, 1)
    circ.add_rotation([(0, "X")], 0.3, param_index=0)
    circ.add_noise_1q(0, 0.01)
    circ.add_noise_2q(0, 1, 0.02)
    assert circ.num_qubits == 4
    assert circ.num_gates == 5
    assert circ.num_rotations == 1
    assert circ.num_params == 1


def test_clifford_rotation_noise_propagation():
    # Single-qubit: |0> -> R_X(theta) -> Noise1Q(p1) -> H, measure X.
    # Heisenberg: H(X) = Z, Noise1Q(Z) = (1 - 4p1/3) Z, R_X(theta)(Z) = cos(theta) Z + sin(theta) Y.
    theta, p1 = 0.43, 0.03
    obs = pm.PauliSum(1, dtype="float64")
    obs.add_term("X", 1.0)
    circ = pm.Circuit(1)
    circ.add_rotation("X", theta)
    circ.add_noise_1q(0, p1)
    circ.add_clifford("H", 0)
    val, _, _ = pm.propagate(obs, circ, init_state=pm.InitialState.Zero, backend="cpu")
    expected = (1.0 - 4.0 * p1 / 3.0) * math.cos(theta)
    assert math.isclose(val, expected, abs_tol=1e-12)

    # Two-qubit depolarizing channel damps any non-identity 2Q string once by (1 - 16p2/15).
    p2 = 0.025
    obs2 = pm.PauliSum(2, dtype="float64")
    obs2.add_term("ZZ", 1.0)
    circ2 = pm.Circuit(2)
    circ2.add_noise_2q(0, 1, p2)
    val2, _, _ = pm.propagate(obs2, circ2, init_state=pm.InitialState.Zero, backend="cpu")
    assert math.isclose(val2, 1.0 - 16.0 * p2 / 15.0, abs_tol=1e-12)


def test_commutator_and_variational_action():
    h = pm.PauliSum(2, dtype="float64")
    h.add_term([(0, "X")], 1.0)
    o = pm.PauliSum(2, dtype="float64")
    o.add_term([(0, "Z")], 1.0)

    comm = pm.commutator_i(h, o)  # i[X, Z] = 2Y
    assert math.isclose(pm.variational_action(comm), 4.0, abs_tol=1e-12)
    assert math.isclose(pm.inner_product_hs(comm, comm), 4.0, abs_tol=1e-12)

    comm_rev = pm.commutator_i(o, h)
    assert math.isclose(pm.inner_product_hs(comm, comm_rev), -4.0, abs_tol=1e-12)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("mode", ["checkpointed", "rewind"])
def test_exact_zero_cancellation_cpu(dtype, mode):
    tol = 1e-12 if dtype == "float64" else 1e-5

    # O = Y + Z, |0>, R_X(pi/4): value = 0, grad = -sqrt(2)
    obs = pm.PauliSum(1, dtype=dtype)
    obs.add_term("Y", 1.0)
    obs.add_term("Z", 1.0)
    circ = pm.Circuit(1)
    circ.add_rotation("X", math.pi / 4.0, param_index=0)
    val, grad, _ = pm.propagate_with_grad(
        obs, circ, init_state=pm.InitialState.Zero, mode=mode, backend="cpu"
    )
    assert abs(val) < tol
    assert abs(grad[0] + math.sqrt(2.0)) < tol

    # Bit-exact cancellation: O = Y + 0.5 Z, R_X(atan2(0.5, 1.0)) -> grad = -sqrt(1.25)
    obs2 = pm.PauliSum(1, dtype=dtype)
    obs2.add_term("Y", 1.0)
    obs2.add_term("Z", 0.5)
    circ2 = pm.Circuit(1)
    circ2.add_rotation("X", math.atan2(0.5, 1.0), param_index=0)
    val2, grad2, _ = pm.propagate_with_grad(
        obs2, circ2, init_state=pm.InitialState.Zero, mode=mode, backend="cpu"
    )
    assert abs(val2) < tol
    assert abs(grad2[0] + math.sqrt(1.25)) < tol

    # Multi-gate mid-circuit cancellation: R_Y(0.37) followed by R_X(atan2(0.8, 0.6))
    obs3 = pm.PauliSum(1, dtype=dtype)
    obs3.add_term("Y", 0.6)
    obs3.add_term("Z", 0.8)
    circ3 = pm.Circuit(1)
    circ3.add_rotation("Y", 0.37, param_index=0)
    circ3.add_rotation("X", math.atan2(0.8, 0.6), param_index=1)
    val3, grad3, _ = pm.propagate_with_grad(
        obs3, circ3, init_state=pm.InitialState.Zero, mode=mode, checkpoint_stride=1, backend="cpu"
    )
    assert abs(val3) < tol
    assert abs(grad3[0]) < tol
    assert abs(grad3[1] + math.cos(0.37)) < tol


def test_loud_runtime_guards():
    obs64 = pm.PauliSum(2, dtype="float64")
    obs64.add_term("ZI", 1.0)
    obs32 = pm.PauliSum(2, dtype="float32")
    obs32.add_term("ZI", 1.0)

    circ = pm.Circuit(2)
    circ.add_rotation("XI", 0.25, param_index=0)

    with pytest.raises(ValueError):
        pm.propagate(obs64, circ, trunc=pm.TruncationConfig(max_freq=2))
    with pytest.raises(ValueError):
        pm.propagate(obs64, circ, trunc=pm.TruncationConfig(max_sins=2))
    with pytest.raises(ValueError):
        pm.propagate(obs64, circ, backend="metal")
    with pytest.raises(ValueError):
        pm.propagate_with_grad(obs32, circ, mode="rewind", backend="metal")
    with pytest.raises(ValueError):
        pm.propagate(obs32, circ, backend="cuda")

    circ_zero = pm.Circuit(2)
    circ_zero.add_rotation("XI", 0.0, param_index=0)
    with pytest.raises(ValueError):
        pm.propagate_with_grad(obs64, circ_zero, mode="checkpointed", backend="cpu")

    circ_noisy = pm.Circuit(2)
    circ_noisy.add_rotation("XI", 0.25, param_index=0)
    circ_noisy.add_noise_1q(0, 0.01)
    with pytest.raises(ValueError):
        pm.propagate_with_grad(obs64, circ_noisy, mode="rewind", backend="cpu")


@requires_metal
def test_metal_exact_zero_cancellation_1q_and_14q():
    # 1Q forced GPU
    obs1 = pm.PauliSum(1, dtype="float32")
    obs1.add_term("Y", 1.0)
    obs1.add_term("Z", 1.0)
    c1 = pm.Circuit(1)
    c1.add_rotation("X", math.pi / 4.0, param_index=0)
    v1, g1, st1 = pm.propagate_with_grad(
        obs1, c1, init_state=pm.InitialState.Zero, backend="metal", gpu_threshold=0
    )
    assert st1.gpu_gates == 1
    assert abs(v1) < 1e-6
    assert abs(g1[0] + math.sqrt(2.0)) < 1e-5

    # 14Q 8,192-term default gpu_threshold=8192
    obs14 = pm.PauliSum(14, dtype="float32")
    obs14.add_term([(0, "Y")], 1.0)
    obs14.add_term([(0, "Z")], 1.0)
    for mask in range(1, 8191):
        terms = [(q + 1, "X") for q in range(13) if (mask >> q) & 1]
        obs14.add_term(terms, 1.0)
    assert len(obs14) == 8192
    c14 = pm.Circuit(14)
    c14.add_rotation([(0, "X")], math.pi / 4.0, param_index=0)
    v14, g14, st14 = pm.propagate_with_grad(
        obs14, c14, init_state=pm.InitialState.Zero, backend="metal"
    )
    assert st14.gpu_gates == 1
    assert abs(v14) < 1e-5
    assert abs(g14[0] + math.sqrt(2.0)) < 1e-4


@requires_metal
def test_metal_ad_memory_budget_parity():
    obs = pm.PauliSum(130, dtype="float32")
    for i in range(4):
        obs.add_term([(i, "Z"), (i + 1, "Z")], 1.0)

    circ = pm.Circuit(130)
    for i in range(6):
        q = i % 4
        circ.add_clifford("H", q)
        circ.add_rotation([(q, "X")], 0.21 + 0.02 * i, param_index=0)
        circ.add_rotation([(q, "Z"), (q + 1, "Z")], -0.19, param_index=1)
        circ.add_noise_2q(q, q + 1, 0.01)

    trunc = pm.TruncationConfig(max_weight=4, min_abs_coeff=1e-4)
    vc, gc, _ = pm.propagate_with_grad(
        obs, circ, trunc=trunc, init_state=pm.InitialState.Plus,
        checkpoint_stride=24, backend="cpu",
    )
    v_small, g_small, _ = pm.propagate_with_grad(
        obs, circ, trunc=trunc, init_state=pm.InitialState.Plus,
        checkpoint_stride=24, backend="metal", gpu_threshold=0, ad_memory_budget_mb=1,
    )
    v_def, g_def, _ = pm.propagate_with_grad(
        obs, circ, trunc=trunc, init_state=pm.InitialState.Plus,
        checkpoint_stride=24, backend="metal", gpu_threshold=0, ad_memory_budget_mb=2048,
    )
    assert abs(v_small - vc) < 1e-5
    assert abs(v_small - v_def) < 1e-6
    assert float(np.max(np.abs(g_small - g_def))) < 1e-6
    assert float(np.max(np.abs(g_small - gc))) < 1e-5


@requires_metal
def test_metal_156q_parity_and_ad():
    n = 156
    obs = pm.PauliSum(n, dtype="float32")
    circ = pm.Circuit(n)
    for i in range(n):
        circ.add_rotation([(i, "X")], -0.05, param_index=0)
    for i in range(n - 1):
        obs.add_term([(i, "Z"), (i + 1, "Z")], 1.0)
        circ.add_rotation([(i, "Z"), (i + 1, "Z")], -0.05, param_index=1)
        circ.add_rotation([(i, "Y"), (i + 1, "Z")], -0.20, param_index=2)
        circ.add_rotation([(i, "Z"), (i + 1, "Y")], -0.20, param_index=2)
        circ.add_noise_2q(i, i + 1, 0.01)

    trunc = pm.TruncationConfig(max_weight=4, min_abs_coeff=1e-3)
    vc, gc, _ = pm.propagate_with_grad(
        obs, circ, trunc=trunc, init_state=pm.InitialState.Plus,
        checkpoint_stride=48, backend="cpu",
    )
    vm, gm, stm = pm.propagate_with_grad(
        obs, circ, trunc=trunc, init_state=pm.InitialState.Plus,
        checkpoint_stride=48, backend="metal", gpu_threshold=0,
    )
    assert stm.gpu_gates == circ.num_gates
    assert abs((vm - vc) / (2.0 * (n - 1))) < 1e-5
    pc = pm.aggregate_param_grads(circ, gc) / (2.0 * (n - 1))
    pm_g = pm.aggregate_param_grads(circ, gm) / (2.0 * (n - 1))
    assert float(np.max(np.abs(pm_g - pc))) < 1e-4
