"""pauli-metal: Differentiable Pauli propagation on Apple Silicon Metal."""

from ._core import (
    Circuit,
    CliffordType,
    InitialState,
    PauliSum,
    PropagationStats,
    TruncationConfig,
    add_scaled,
    aggregate_param_grads,
    commutator_i,
    inner_product_hs,
    metal_device_name,
    metal_is_available,
    propagate,
    propagate_with_grad,
    variational_action,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "Circuit",
    "CliffordType",
    "InitialState",
    "PauliSum",
    "PropagationStats",
    "TruncationConfig",
    "add_scaled",
    "aggregate_param_grads",
    "commutator_i",
    "inner_product_hs",
    "metal_device_name",
    "metal_is_available",
    "propagate",
    "propagate_with_grad",
    "variational_action",
]
