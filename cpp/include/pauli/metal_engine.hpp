#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "pauli/circuit.hpp"
#include "pauli/cpu_engine.hpp"

namespace pauli {

struct MetalConfig {
  std::size_t gpu_threshold = 8192;        // Active terms < threshold run on CPU FP32 (UMA handoff)
  uint32_t max_tg_pair_cap = 992;          // C_TG_MAX: fits <= 16 KB TG mem (2x Apple7 occupancy)
  uint32_t batch_size = 64;                // Rotation gates batched per MTLCommandBuffer (zero-waste partial commit)
  uint32_t min_hash_bits = 0;              // 0 = auto; >0 forces minimum B = log2(P) (useful in tests)
  uint64_t hash_seed = 0x9e3779b97f4a7c15ULL;
  std::size_t ad_memory_budget_mb = 2048;  // Peak GPU AD replay pool memory budget in MiB
};

[[nodiscard]] bool metal_is_available() noexcept;
[[nodiscard]] std::string metal_device_name();

// Native Apple Silicon Metal GPU propagation (FP32, Option (b) F2-linear partitioning).
template <std::size_t W>
[[nodiscard]] PropagateResult<W, float> propagate_metal(
    const PauliSum<W, float>& obs,
    const Circuit<W>& circuit,
    const TruncationConfig& trunc = TruncationConfig::exact(),
    InitialState init_state = InitialState::Plus,
    const MetalConfig& cfg = MetalConfig{});

// Native Apple Silicon Metal GPU Checkpointed Reverse-Mode AD (FP32).
// Enforces identical truncation & zero/pi/2 angle guards as CPU engine.
template <std::size_t W>
[[nodiscard]] GradResult propagate_with_grad_metal(
    const PauliSum<W, float>& obs,
    const Circuit<W>& circuit,
    const TruncationConfig& trunc = TruncationConfig::exact(),
    InitialState init_state = InitialState::Plus,
    std::size_t checkpoint_stride = 0,
    const MetalConfig& cfg = MetalConfig{});

extern template PropagateResult<1, float> propagate_metal(
    const PauliSum<1, float>&, const Circuit<1>&, const TruncationConfig&, InitialState, const MetalConfig&);
extern template PropagateResult<2, float> propagate_metal(
    const PauliSum<2, float>&, const Circuit<2>&, const TruncationConfig&, InitialState, const MetalConfig&);
extern template PropagateResult<4, float> propagate_metal(
    const PauliSum<4, float>&, const Circuit<4>&, const TruncationConfig&, InitialState, const MetalConfig&);

extern template GradResult propagate_with_grad_metal(
    const PauliSum<1, float>&, const Circuit<1>&, const TruncationConfig&, InitialState, std::size_t, const MetalConfig&);
extern template GradResult propagate_with_grad_metal(
    const PauliSum<2, float>&, const Circuit<2>&, const TruncationConfig&, InitialState, std::size_t, const MetalConfig&);
extern template GradResult propagate_with_grad_metal(
    const PauliSum<4, float>&, const Circuit<4>&, const TruncationConfig&, InitialState, std::size_t, const MetalConfig&);

}  // namespace pauli
