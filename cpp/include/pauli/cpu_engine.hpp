#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "pauli/circuit.hpp"
#include "pauli/pauli_word.hpp"

namespace pauli {

struct PropagationStats {
  std::size_t peak_terms = 0;
  std::size_t final_terms = 0;
  std::size_t num_dropped_terms = 0;
  double truncated_l2_norm = 0.0;
  // Metal GPU telemetry (0 on pure CPU backend).
  std::size_t gpu_gates = 0;
  std::size_t delta0_gates = 0;
  std::size_t cpu_fallback_pairs = 0;
  std::size_t bucket_splits = 0;
  std::size_t peak_buckets = 0;
  uint64_t total_input_terms = 0;
  uint64_t total_output_terms = 0;
  double kernel_time_ms = 0.0;
};

enum class GradMode : uint8_t {
  Checkpointed = 0,  // Exact reverse-mode VJP of truncated/noisy forward graph (default)
  Rewind = 1,        // Uncheckpointed 2-pass rewindgradient (untruncated, noiseless, generic angles)
};

struct GradResult {
  double expectation = 0.0;
  std::vector<double> grad_gates;   // 1 entry per PauliRotation gate in Schrodinger circuit order
  std::vector<double> grad_params;  // length == circuit.num_params (accumulated via param_index >= 0)
  PropagationStats stats;
};

// Sparse Hermitian Pauli expansion sum_i coeffs[i] * words[i] with unique keys.
// Engine operations build consolidated PauliSums directly with zero hash-table overhead.
template <std::size_t W, typename Scalar>
class PauliSum {
 public:
  static_assert(W == 1 || W == 2 || W == 4);
  static_assert(std::is_same_v<Scalar, float> || std::is_same_v<Scalar, double>);

  PauliSum() = default;

  [[nodiscard]] static PauliSum from_unique(std::vector<PauliWord<W>> words,
                                            std::vector<Scalar> coeffs) noexcept {
    assert(words.size() == coeffs.size());
    PauliSum out;
    out.words_ = std::move(words);
    out.coeffs_ = std::move(coeffs);
    return out;
  }

  void clear() noexcept {
    words_.clear();
    coeffs_.clear();
    slot_table_.clear();
  }

  void reserve(std::size_t n) {
    words_.reserve(n);
    coeffs_.reserve(n);
  }

  // Adds coeff * word, merging duplicates in O(1) amortized time.
  void add_term(const PauliWord<W>& word, Scalar coeff);

  void scale(Scalar factor) noexcept {
    if (factor == Scalar{0}) {
      clear();
      return;
    }
    for (auto& c : coeffs_) {
      c *= factor;
    }
  }

  // Releases optional add_term lookup index (preserves words & coeffs).
  void shrink_index() noexcept {
    slot_table_.clear();
    slot_table_.shrink_to_fit();
  }

  // Deterministic lexicographic ordering by PauliWord<W> (removes zero-coeff entries).
  void canonicalize();

  [[nodiscard]] double expectation(InitialState init_state) const noexcept {
    double acc = 0.0;
    for (std::size_t i = 0; i < words_.size(); ++i) {
      if (words_[i].overlap(init_state) != 0) {
        acc += static_cast<double>(coeffs_[i]);
      }
    }
    return acc;
  }

  [[nodiscard]] std::size_t size() const noexcept { return words_.size(); }
  [[nodiscard]] bool empty() const noexcept { return words_.empty(); }
  [[nodiscard]] const std::vector<PauliWord<W>>& words() const noexcept { return words_; }
  [[nodiscard]] const std::vector<Scalar>& coeffs() const noexcept { return coeffs_; }

 private:
  void ensure_index_capacity(std::size_t min_elements);

  std::vector<PauliWord<W>> words_;
  std::vector<Scalar> coeffs_;
  std::vector<int32_t> slot_table_;  // Allocated lazily only when add_term() is used
};

template <std::size_t W, typename Scalar>
struct PropagateResult {
  double expectation = 0.0;
  PauliSum<W, Scalar> observable;
  PropagationStats stats;
};

template <std::size_t W, typename Scalar>
struct CpuPrefixResult {
  std::size_t remaining_gates = 0;  // 0 if finished entire circuit on CPU
  PauliSum<W, Scalar> observable;
  PropagationStats stats;
};

// Zero-overhead CPU prefix propagator: runs reverse gates L-1 -> 0 until active >= stop_threshold.
template <std::size_t W, typename Scalar>
[[nodiscard]] CpuPrefixResult<W, Scalar> propagate_cpu_prefix(
    const PauliSum<W, Scalar>& obs,
    const Circuit<W>& circuit,
    const TruncationConfig& trunc,
    std::size_t stop_threshold,
    bool preserve_zeros = false);
template <std::size_t W, typename Scalar>
[[nodiscard]] PropagateResult<W, Scalar> propagate(
    const PauliSum<W, Scalar>& obs,
    const Circuit<W>& circuit,
    const TruncationConfig& trunc = TruncationConfig::exact(),
    InitialState init_state = InitialState::Plus);

// Reverse-mode AD returning expectation value, per-rotation-gate gradients, and stats.
// checkpoint_stride == 0 chooses ceil(sqrt(L)) automatically in Checkpointed mode.
template <std::size_t W, typename Scalar>
[[nodiscard]] GradResult propagate_with_grad(
    const PauliSum<W, Scalar>& obs,
    const Circuit<W>& circuit,
    const TruncationConfig& trunc = TruncationConfig::exact(),
    InitialState init_state = InitialState::Plus,
    GradMode mode = GradMode::Checkpointed,
    std::size_t checkpoint_stride = 0);

// Linear combination alpha * A + beta * B.
template <std::size_t W, typename Scalar>
[[nodiscard]] PauliSum<W, Scalar> add_scaled(const PauliSum<W, Scalar>& a,
                                             Scalar alpha,
                                             const PauliSum<W, Scalar>& b,
                                             Scalar beta);

// Hermitian commutator i * [H, O] (purely real coefficients for Hermitian inputs).
template <std::size_t W, typename Scalar>
[[nodiscard]] PauliSum<W, Scalar> commutator_i(
    const PauliSum<W, Scalar>& h,
    const PauliSum<W, Scalar>& o,
    const TruncationConfig& trunc = TruncationConfig::exact());

// Normalized Sels-Polkovnikov action S(G) = 2^-N Tr(G^2) = sum_P g_P^2.
template <std::size_t W, typename Scalar>
[[nodiscard]] double variational_action(const PauliSum<W, Scalar>& g) noexcept;

// Normalized Hilbert-Schmidt inner product 2^-N Tr(A B) = sum_P a_P b_P.
template <std::size_t W, typename Scalar>
[[nodiscard]] double inner_product_hs(const PauliSum<W, Scalar>& a,
                                      const PauliSum<W, Scalar>& b);

// Explicit instantiations compiled in cpu_engine.cpp.
extern template class PauliSum<1, float>;
extern template class PauliSum<1, double>;
extern template class PauliSum<2, float>;
extern template class PauliSum<2, double>;
extern template class PauliSum<4, float>;
extern template class PauliSum<4, double>;

extern template PropagateResult<1, float> propagate(const PauliSum<1, float>&, const Circuit<1>&, const TruncationConfig&, InitialState);
extern template PropagateResult<1, double> propagate(const PauliSum<1, double>&, const Circuit<1>&, const TruncationConfig&, InitialState);
extern template PropagateResult<2, float> propagate(const PauliSum<2, float>&, const Circuit<2>&, const TruncationConfig&, InitialState);
extern template PropagateResult<2, double> propagate(const PauliSum<2, double>&, const Circuit<2>&, const TruncationConfig&, InitialState);
extern template PropagateResult<4, float> propagate(const PauliSum<4, float>&, const Circuit<4>&, const TruncationConfig&, InitialState);
extern template PropagateResult<4, double> propagate(const PauliSum<4, double>&, const Circuit<4>&, const TruncationConfig&, InitialState);

extern template CpuPrefixResult<1, float> propagate_cpu_prefix(const PauliSum<1, float>&, const Circuit<1>&, const TruncationConfig&, std::size_t, bool);
extern template CpuPrefixResult<2, float> propagate_cpu_prefix(const PauliSum<2, float>&, const Circuit<2>&, const TruncationConfig&, std::size_t, bool);
extern template CpuPrefixResult<4, float> propagate_cpu_prefix(const PauliSum<4, float>&, const Circuit<4>&, const TruncationConfig&, std::size_t, bool);

extern template GradResult propagate_with_grad(const PauliSum<1, float>&, const Circuit<1>&, const TruncationConfig&, InitialState, GradMode, std::size_t);
extern template GradResult propagate_with_grad(const PauliSum<1, double>&, const Circuit<1>&, const TruncationConfig&, InitialState, GradMode, std::size_t);
extern template GradResult propagate_with_grad(const PauliSum<2, float>&, const Circuit<2>&, const TruncationConfig&, InitialState, GradMode, std::size_t);
extern template GradResult propagate_with_grad(const PauliSum<2, double>&, const Circuit<2>&, const TruncationConfig&, InitialState, GradMode, std::size_t);
extern template GradResult propagate_with_grad(const PauliSum<4, float>&, const Circuit<4>&, const TruncationConfig&, InitialState, GradMode, std::size_t);
extern template GradResult propagate_with_grad(const PauliSum<4, double>&, const Circuit<4>&, const TruncationConfig&, InitialState, GradMode, std::size_t);

extern template PauliSum<1, float> add_scaled(const PauliSum<1, float>&, float, const PauliSum<1, float>&, float);
extern template PauliSum<1, double> add_scaled(const PauliSum<1, double>&, double, const PauliSum<1, double>&, double);
extern template PauliSum<2, float> add_scaled(const PauliSum<2, float>&, float, const PauliSum<2, float>&, float);
extern template PauliSum<2, double> add_scaled(const PauliSum<2, double>&, double, const PauliSum<2, double>&, double);
extern template PauliSum<4, float> add_scaled(const PauliSum<4, float>&, float, const PauliSum<4, float>&, float);
extern template PauliSum<4, double> add_scaled(const PauliSum<4, double>&, double, const PauliSum<4, double>&, double);

extern template PauliSum<1, float> commutator_i(const PauliSum<1, float>&, const PauliSum<1, float>&, const TruncationConfig&);
extern template PauliSum<1, double> commutator_i(const PauliSum<1, double>&, const PauliSum<1, double>&, const TruncationConfig&);
extern template PauliSum<2, float> commutator_i(const PauliSum<2, float>&, const PauliSum<2, float>&, const TruncationConfig&);
extern template PauliSum<2, double> commutator_i(const PauliSum<2, double>&, const PauliSum<2, double>&, const TruncationConfig&);
extern template PauliSum<4, float> commutator_i(const PauliSum<4, float>&, const PauliSum<4, float>&, const TruncationConfig&);
extern template PauliSum<4, double> commutator_i(const PauliSum<4, double>&, const PauliSum<4, double>&, const TruncationConfig&);

extern template double variational_action(const PauliSum<1, float>&) noexcept;
extern template double variational_action(const PauliSum<1, double>&) noexcept;
extern template double variational_action(const PauliSum<2, float>&) noexcept;
extern template double variational_action(const PauliSum<2, double>&) noexcept;
extern template double variational_action(const PauliSum<4, float>&) noexcept;
extern template double variational_action(const PauliSum<4, double>&) noexcept;

extern template double inner_product_hs(const PauliSum<1, float>&, const PauliSum<1, float>&);
extern template double inner_product_hs(const PauliSum<1, double>&, const PauliSum<1, double>&);
extern template double inner_product_hs(const PauliSum<2, float>&, const PauliSum<2, float>&);
extern template double inner_product_hs(const PauliSum<2, double>&, const PauliSum<2, double>&);
extern template double inner_product_hs(const PauliSum<4, float>&, const PauliSum<4, float>&);
extern template double inner_product_hs(const PauliSum<4, double>&, const PauliSum<4, double>&);

}  // namespace pauli
