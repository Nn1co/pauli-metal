#pragma once

#include <cassert>
#include <cstdint>
#include <stdexcept>
#include <variant>
#include <vector>

#include "pauli/pauli_word.hpp"

namespace pauli {

enum class CliffordType : uint8_t {
  H = 0,
  S = 1,
  Sdag = 2,
  X = 3,
  Y = 4,
  Z = 5,
  CNOT = 6,
  CZ = 7,
  SWAP = 8,
};

[[nodiscard]] constexpr bool is_two_qubit_clifford(CliffordType t) noexcept {
  return t == CliffordType::CNOT || t == CliffordType::CZ || t == CliffordType::SWAP;
}

struct CliffordGate {
  CliffordType type;
  uint32_t q0;
  uint32_t q1 = 0;  // Ignored for 1-qubit Cliffords
};

template <std::size_t W>
[[nodiscard]] constexpr int8_t apply_clifford(PauliWord<W>& p, const CliffordGate& g) noexcept {
  switch (g.type) {
    case CliffordType::H:
      return apply_clifford_h(p, g.q0);
    case CliffordType::S:
      return apply_clifford_s(p, g.q0);
    case CliffordType::Sdag:
      return apply_clifford_sdag(p, g.q0);
    case CliffordType::X:
      return apply_clifford_x(p, g.q0);
    case CliffordType::Y:
      return apply_clifford_y(p, g.q0);
    case CliffordType::Z:
      return apply_clifford_z(p, g.q0);
    case CliffordType::CNOT:
      return apply_clifford_cnot(p, g.q0, g.q1);
    case CliffordType::CZ:
      return apply_clifford_cz(p, g.q0, g.q1);
    case CliffordType::SWAP:
      return apply_clifford_swap(p, g.q0, g.q1);
  }
  return int8_t{+1};
}

// Pauli rotation R_G(theta) = exp(-i * theta * G / 2).
template <std::size_t W>
struct PauliRotation {
  PauliWord<W> generator;
  double theta = 0.0;
  int32_t param_index = -1;  // >= 0 maps into variational parameter / gradient vector
};

// Physical 1-qubit depolarizing channel with error rate p1 in [0, 3/4]:
//   E_1(P) = (1 - 4/3 * p1) * P  if P_q != I, else P.
struct Noise1QDepol {
  uint32_t q;
  double p1;

  template <std::size_t W>
  [[nodiscard]] constexpr double damping(const PauliWord<W>& p) const noexcept {
    assert(q < PauliWord<W>::kMaxQubits);
    const std::size_t w = q >> 6u;
    const uint64_t mask = uint64_t{1} << (q & 63u);
    const bool active = ((p.x[w] | p.z[w]) & mask) != 0;
    return active ? (1.0 - (4.0 / 3.0) * p1) : 1.0;
  }
};

// Physical 2-qubit depolarizing channel with error rate p2 in [0, 15/16]:
//   E_2(P) = (1 - 16/15 * p2) * P  ONCE whenever (P_a, P_b) != (I, I), else P.
struct Noise2QDepol {
  uint32_t a;
  uint32_t b;
  double p2;

  template <std::size_t W>
  [[nodiscard]] constexpr double damping(const PauliWord<W>& p) const noexcept {
    assert(a < PauliWord<W>::kMaxQubits && b < PauliWord<W>::kMaxQubits);
    const std::size_t wa = a >> 6u, wb = b >> 6u;
    const uint64_t ma = uint64_t{1} << (a & 63u);
    const uint64_t mb = uint64_t{1} << (b & 63u);
    const bool active = (((p.x[wa] | p.z[wa]) & ma) != 0) ||
                        (((p.x[wb] | p.z[wb]) & mb) != 0);
    return active ? (1.0 - (16.0 / 15.0) * p2) : 1.0;
  }
};

template <std::size_t W>
using Gate = std::variant<CliffordGate, PauliRotation<W>, Noise1QDepol, Noise2QDepol>;

struct TruncationConfig {
  uint32_t max_weight = 0;    // 0 = disabled
  double min_abs_coeff = 0.0; // 0.0 = disabled
  uint64_t max_terms = 0;     // 0 = disabled
  uint32_t max_freq = 0;      // 0 = disabled
  uint32_t max_sins = 0;      // 0 = disabled

  [[nodiscard]] static constexpr TruncationConfig exact() noexcept { return {}; }
};

// Gates are stored in Schrodinger order (index 0 applied first to |psi_0>, index L-1 last).
// Heisenberg forward propagation iterates reverse (L-1 -> 0); rewindgradient iterates 0 -> L-1.
template <std::size_t W>
struct Circuit {
  uint32_t num_qubits = 0;
  uint32_t num_params = 0;
  std::vector<Gate<W>> gates;

  explicit Circuit(uint32_t n_qubits) : num_qubits(n_qubits) {
    if (n_qubits == 0 || n_qubits > PauliWord<W>::kMaxQubits) {
      throw std::invalid_argument("Circuit: num_qubits out of range for PauliWord<W>");
    }
  }

  void add_clifford(CliffordType type, uint32_t q0, uint32_t q1 = 0) {
    validate_qubit(q0);
    if (is_two_qubit_clifford(type)) {
      validate_qubit(q1);
      if (q0 == q1) {
        throw std::invalid_argument("Circuit::add_clifford: 2Q gate requires q0 != q1");
      }
    }
    gates.emplace_back(CliffordGate{type, q0, q1});
  }

  void add_rotation(const PauliWord<W>& generator, double theta, int32_t param_index = -1) {
    validate_word_support(generator);
    if (param_index >= 0 && static_cast<uint32_t>(param_index) >= num_params) {
      num_params = static_cast<uint32_t>(param_index) + 1u;
    }
    gates.emplace_back(PauliRotation<W>{generator, theta, param_index});
  }

  void add_noise_1q(uint32_t q, double p1) {
    validate_qubit(q);
    if (p1 < 0.0 || p1 > 0.75) {
      throw std::invalid_argument("Circuit::add_noise_1q: p1 must lie in [0, 3/4]");
    }
    gates.emplace_back(Noise1QDepol{q, p1});
  }

  void add_noise_2q(uint32_t a, uint32_t b, double p2) {
    validate_qubit(a);
    validate_qubit(b);
    if (a == b) {
      throw std::invalid_argument("Circuit::add_noise_2q: requires a != b");
    }
    if (p2 < 0.0 || p2 > 15.0 / 16.0) {
      throw std::invalid_argument("Circuit::add_noise_2q: p2 must lie in [0, 15/16]");
    }
    gates.emplace_back(Noise2QDepol{a, b, p2});
  }

 private:
  void validate_qubit(uint32_t q) const {
    if (q >= num_qubits) {
      throw std::invalid_argument("Circuit: qubit index >= num_qubits");
    }
  }

  void validate_word_support(const PauliWord<W>& p) const {
    for (std::size_t w = 0; w < W; ++w) {
      const uint32_t base = static_cast<uint32_t>(w * 64u);
      uint64_t unused_mask = 0;
      if (base >= num_qubits) {
        unused_mask = ~uint64_t{0};
      } else if (base + 64u > num_qubits) {
        unused_mask = ~((uint64_t{1} << (num_qubits - base)) - uint64_t{1});
      }
      if (((p.x[w] | p.z[w]) & unused_mask) != 0) {
        throw std::invalid_argument("Circuit: Pauli generator has support beyond num_qubits");
      }
    }
  }
};

}  // namespace pauli
