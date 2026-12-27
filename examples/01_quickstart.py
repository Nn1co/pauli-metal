"""Minimal quickstart: Heisenberg Pauli propagation, commutators, and variational action."""

import math
import pauli_metal as pm


def main() -> None:
    print(f"pauli-metal v{pm.__version__} | Metal available: {pm.metal_is_available()} ({pm.metal_device_name()})")

    # 1. Single- and two-qubit propagation with exact 1Q/2Q depolarizing noise (FP64 CPU).
    obs = pm.PauliSum(2, dtype="float64")
    obs.add_term("ZZ", 1.0)

    circ = pm.Circuit(2)
    circ.add_rotation([(0, "X")], 0.35, param_index=0)
    circ.add_rotation([(0, "Y"), (1, "Z")], -0.25, param_index=1)
    circ.add_noise_2q(0, 1, p2=0.01)

    val, evolved, stats = pm.propagate(obs, circ, init_state=pm.InitialState.Plus, backend="cpu")
    print(f"2Q noisy <+| U^dag (Z0 Z1) U |+> = {val:.8f} (final_terms={stats.final_terms})")

    # 2. Exact reverse-mode AD (handles exact-zero destructive interference O = Y + Z at R_X(pi/4)).
    o_cancel = pm.PauliSum(1, dtype="float32")
    o_cancel.add_term("Y", 1.0)
    o_cancel.add_term("Z", 1.0)
    c_cancel = pm.Circuit(1)
    c_cancel.add_rotation("X", math.pi / 4.0, param_index=0)

    backend = "metal" if pm.metal_is_available() else "cpu"
    v_c, g_c, _ = pm.propagate_with_grad(
        o_cancel,
        c_cancel,
        init_state=pm.InitialState.Zero,
        mode="checkpointed",
        backend=backend,
        gpu_threshold=0,
    )
    print(f"Exact-zero cancellation ({backend}): val={v_c:.2e}, grad={g_c[0]:.8f} (exact={-math.sqrt(2.0):.8f})")

    # 3. Hermitian commutator algebra i[H, O] and normalized action 2^-N Tr(G^2).
    h = pm.PauliSum(2, dtype="float64")
    h.add_term([(0, "X")], 1.0)
    h.add_term([(0, "Z"), (1, "Z")], 0.5)

    o = pm.PauliSum(2, dtype="float64")
    o.add_term([(0, "Z")], 1.0)

    comm = pm.commutator_i(h, o)  # i[X0 + 0.5 Z0 Z1, Z0] = 2 Y0
    action = pm.variational_action(comm)
    norm_sq = pm.inner_product_hs(comm, comm)
    print(f"i[H, O] terms={len(comm)}, variational_action={action:.6f}, HS_norm_sq={norm_sq:.6f}")


if __name__ == "__main__":
    main()
