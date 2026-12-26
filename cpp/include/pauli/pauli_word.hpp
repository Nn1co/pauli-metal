#pragma once

#include <array>
#include <bit>
#include <cassert>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace pauli {

// Split symplectic single-qubit encoding: bit 0 = x, bit 1 = z.
// Hermitian convention: P(x, z) = i^(x . z) X^x Z^z, so (1,1) = i X Z = +Y.
enum class SinglePauli : uint8_t {
  I = 0,  // (x=0, z=0)
  X = 1,  // (x=1, z=0)
  Z = 2,  // (x=0, z=1)
  Y = 3,  // (x=1, z=1)
};

// Initial product states for expectation overlap <psi_0 | P | psi_0>.
enum class InitialState : uint8_t {
  Zero = 0,  // |0>^{\otimes N}: overlap 1 iff x == 0 (all I/Z)
  Plus = 1,  // |+>^{\otimes N}: overlap 1 iff z == 0 (all I/X)
};

template <std::size_t W>
struct PauliWord {
  static_assert(W == 1 || W == 2 || W == 4,
                "PauliWord<W> supports W in {1 (<=64q), 2 (<=128q), 4 (<=256q)}");

  static constexpr std::size_t kWords64 = W;
  static constexpr std::size_t kWords32 = 2 * W;
  static constexpr std::size_t kMaxQubits = 64 * W;

  std::array<uint64_t, W> x{};
  std::array<uint64_t, W> z{};

  [[nodiscard]] static constexpr PauliWord identity() noexcept { return {}; }

  [[nodiscard]] static constexpr PauliWord single(uint32_t q, SinglePauli p) {
    if (q >= kMaxQubits) {
      throw std::out_of_range("PauliWord::single: qubit index out of range");
    }
    PauliWord out{};
    out.set_unchecked(q, p);
    return out;
  }

  [[nodiscard]] constexpr SinglePauli get(uint32_t q) const noexcept {
    assert(q < kMaxQubits);
    const std::size_t w = q >> 6u;
    const uint64_t mask = uint64_t{1} << (q & 63u);
    const uint8_t xb = (x[w] & mask) ? uint8_t{1} : uint8_t{0};
    const uint8_t zb = (z[w] & mask) ? uint8_t{2} : uint8_t{0};
    return static_cast<SinglePauli>(xb | zb);
  }

  constexpr void set(uint32_t q, SinglePauli p) {
    if (q >= kMaxQubits) {
      throw std::out_of_range("PauliWord::set: qubit index out of range");
    }
    set_unchecked(q, p);
  }

  constexpr void set_unchecked(uint32_t q, SinglePauli p) noexcept {
    assert(q < kMaxQubits);
    const std::size_t w = q >> 6u;
    const uint64_t mask = uint64_t{1} << (q & 63u);
    const uint8_t v = static_cast<uint8_t>(p);
    if (v & 1u) {
      x[w] |= mask;
    } else {
      x[w] &= ~mask;
    }
    if (v & 2u) {
      z[w] |= mask;
    } else {
      z[w] &= ~mask;
    }
  }

  // Little-endian 32-bit lane accessors matching Apple7 Metal uint32_t SoA planes.
  [[nodiscard]] constexpr uint32_t x32(std::size_t lane) const noexcept {
    assert(lane < kWords32);
    return static_cast<uint32_t>(x[lane >> 1u] >> ((lane & 1u) ? 32u : 0u));
  }

  [[nodiscard]] constexpr uint32_t z32(std::size_t lane) const noexcept {
    assert(lane < kWords32);
    return static_cast<uint32_t>(z[lane >> 1u] >> ((lane & 1u) ? 32u : 0u));
  }

  [[nodiscard]] constexpr uint32_t weight() const noexcept {
    uint32_t acc = 0;
    for (std::size_t w = 0; w < W; ++w) {
      acc += static_cast<uint32_t>(std::popcount(x[w] | z[w]));
    }
    return acc;
  }

  [[nodiscard]] constexpr bool is_identity() const noexcept {
    uint64_t acc = 0;
    for (std::size_t w = 0; w < W; ++w) {
      acc |= (x[w] | z[w]);
    }
    return acc == 0;
  }

  [[nodiscard]] constexpr bool commutes_with(const PauliWord& other) const noexcept {
    uint64_t parity = 0;
    for (std::size_t w = 0; w < W; ++w) {
      parity ^= (x[w] & other.z[w]) ^ (z[w] & other.x[w]);
    }
    return (static_cast<uint32_t>(std::popcount(parity)) & 1u) == 0u;
  }

  [[nodiscard]] constexpr bool anticommutes_with(const PauliWord& other) const noexcept {
    return !commutes_with(other);
  }

  // Exact <psi_0 | P | psi_0> in {0, 1} for InitialState::Zero or InitialState::Plus.
  [[nodiscard]] constexpr int overlap(InitialState init) const noexcept {
    uint64_t nonzero = 0;
    if (init == InitialState::Zero) {
      for (std::size_t w = 0; w < W; ++w) {
        nonzero |= x[w];
      }
    } else {
      for (std::size_t w = 0; w < W; ++w) {
        nonzero |= z[w];
      }
    }
    return nonzero == 0 ? 1 : 0;
  }

  [[nodiscard]] constexpr PauliWord operator^(const PauliWord& rhs) const noexcept {
    PauliWord out{};
    for (std::size_t w = 0; w < W; ++w) {
      out.x[w] = x[w] ^ rhs.x[w];
      out.z[w] = z[w] ^ rhs.z[w];
    }
    return out;
  }

  constexpr auto operator<=>(const PauliWord&) const noexcept = default;
};

using Pauli64 = PauliWord<1>;
using Pauli128 = PauliWord<2>;
using Pauli256 = PauliWord<4>;

template <std::size_t W>
struct PauliProduct {
  PauliWord<W> word;
  uint8_t phase;  // phi in {0, 1, 2, 3}: P1 * P2 = i^phi * word
};

// Exact Hermitian Pauli product P1 * P2 = i^phi * P3 using W + 1 popcounts.
// Verified exhaustively across all 16 1Q and 4,096 3Q pairs against matrix products.
template <std::size_t W>
[[nodiscard]] constexpr PauliProduct<W> multiply(const PauliWord<W>& p1,
                                                 const PauliWord<W>& p2) noexcept {
  PauliWord<W> out{};
  uint32_t cnt_a = 0;
  uint64_t neg_xor = 0;
  for (std::size_t w = 0; w < W; ++w) {
    const uint64_t x1 = p1.x[w];
    const uint64_t z1 = p1.z[w];
    const uint64_t x2 = p2.x[w];
    const uint64_t z2 = p2.z[w];
    const uint64_t x3 = x1 ^ x2;
    const uint64_t z3 = z1 ^ z2;
    const uint64_t x1z2 = x1 & z2;
    const uint64_t a = x1z2 ^ (z1 & x2);
    neg_xor ^= a & ~(x1z2 ^ (x3 & z3));
    cnt_a += static_cast<uint32_t>(std::popcount(a));
    out.x[w] = x3;
    out.z[w] = z3;
  }
  const uint8_t phi = static_cast<uint8_t>(
      (cnt_a + 2u * static_cast<uint32_t>(std::popcount(neg_xor))) & 3u);
  return {out, phi};
}

template <std::size_t W>
struct RotationBranch {
  PauliWord<W> partner;  // Q = P ^ G (or P if commuting)
  int8_t sign;           // s_{G,P} in {-1, +1} with i*G*P = s_{G,P}*Q; 0 if [G,P] = 0
};

// Heisenberg Pauli rotation R_G(theta)^dag P R_G(theta) for R_G(theta) = exp(-i theta G / 2):
//   [G, P] = 0  => sign == 0, result = P
//   {G, P} = 0  => cos(theta) P + sign * sin(theta) Q, where Q = P ^ G and i*G*P = sign * Q.
template <std::size_t W>
[[nodiscard]] constexpr RotationBranch<W> heisenberg_rotation_branch(
    const PauliWord<W>& g, const PauliWord<W>& p) noexcept {
  const auto prod = multiply(g, p);
  if ((prod.phase & 1u) == 0u) {
    return {p, int8_t{0}};
  }
  const int8_t s = (prod.phase & 2u) ? int8_t{+1} : int8_t{-1};
  return {prod.word, s};
}

// In-place Heisenberg Clifford updates C^dag P C returning coefficient sign in {-1, +1}.
template <std::size_t W>
[[nodiscard]] constexpr int8_t apply_clifford_h(PauliWord<W>& p, uint32_t q) noexcept {
  assert(q < PauliWord<W>::kMaxQubits);
  const std::size_t w = q >> 6u;
  const uint64_t mask = uint64_t{1} << (q & 63u);
  const bool xb = (p.x[w] & mask) != 0;
  const bool zb = (p.z[w] & mask) != 0;
  const int8_t sign = (xb && zb) ? int8_t{-1} : int8_t{+1};
  if (xb != zb) {
    p.x[w] ^= mask;
    p.z[w] ^= mask;
  }
  return sign;
}

template <std::size_t W>
[[nodiscard]] constexpr int8_t apply_clifford_s(PauliWord<W>& p, uint32_t q) noexcept {
  assert(q < PauliWord<W>::kMaxQubits);
  const std::size_t w = q >> 6u;
  const uint64_t mask = uint64_t{1} << (q & 63u);
  const bool xb = (p.x[w] & mask) != 0;
  const bool zb = (p.z[w] & mask) != 0;
  const int8_t sign = (xb && !zb) ? int8_t{-1} : int8_t{+1};
  if (xb) {
    p.z[w] ^= mask;
  }
  return sign;
}

template <std::size_t W>
[[nodiscard]] constexpr int8_t apply_clifford_sdag(PauliWord<W>& p, uint32_t q) noexcept {
  assert(q < PauliWord<W>::kMaxQubits);
  const std::size_t w = q >> 6u;
  const uint64_t mask = uint64_t{1} << (q & 63u);
  const bool xb = (p.x[w] & mask) != 0;
  const bool zb = (p.z[w] & mask) != 0;
  const int8_t sign = (xb && zb) ? int8_t{-1} : int8_t{+1};
  if (xb) {
    p.z[w] ^= mask;
  }
  return sign;
}

template <std::size_t W>
[[nodiscard]] constexpr int8_t apply_clifford_x(const PauliWord<W>& p, uint32_t q) noexcept {
  assert(q < PauliWord<W>::kMaxQubits);
  const uint64_t mask = uint64_t{1} << (q & 63u);
  return (p.z[q >> 6u] & mask) ? int8_t{-1} : int8_t{+1};
}

template <std::size_t W>
[[nodiscard]] constexpr int8_t apply_clifford_y(const PauliWord<W>& p, uint32_t q) noexcept {
  assert(q < PauliWord<W>::kMaxQubits);
  const std::size_t w = q >> 6u;
  const uint64_t mask = uint64_t{1} << (q & 63u);
  return ((p.x[w] ^ p.z[w]) & mask) ? int8_t{-1} : int8_t{+1};
}

template <std::size_t W>
[[nodiscard]] constexpr int8_t apply_clifford_z(const PauliWord<W>& p, uint32_t q) noexcept {
  assert(q < PauliWord<W>::kMaxQubits);
  const uint64_t mask = uint64_t{1} << (q & 63u);
  return (p.x[q >> 6u] & mask) ? int8_t{-1} : int8_t{+1};
}

template <std::size_t W>
[[nodiscard]] constexpr int8_t apply_clifford_cnot(PauliWord<W>& p,
                                                   uint32_t c,
                                                   uint32_t t) noexcept {
  assert(c < PauliWord<W>::kMaxQubits && t < PauliWord<W>::kMaxQubits && c != t);
  const std::size_t wc = c >> 6u, wt = t >> 6u;
  const uint64_t mc = uint64_t{1} << (c & 63u);
  const uint64_t mt = uint64_t{1} << (t & 63u);
  const bool xc = (p.x[wc] & mc) != 0;
  const bool zc = (p.z[wc] & mc) != 0;
  const bool xt = (p.x[wt] & mt) != 0;
  const bool zt = (p.z[wt] & mt) != 0;
  const int8_t sign = (xc && zt && !(xt ^ zc)) ? int8_t{-1} : int8_t{+1};
  if (xc) {
    p.x[wt] ^= mt;
  }
  if (zt) {
    p.z[wc] ^= mc;
  }
  return sign;
}

template <std::size_t W>
[[nodiscard]] constexpr int8_t apply_clifford_cz(PauliWord<W>& p,
                                                 uint32_t a,
                                                 uint32_t b) noexcept {
  assert(a < PauliWord<W>::kMaxQubits && b < PauliWord<W>::kMaxQubits && a != b);
  const std::size_t wa = a >> 6u, wb = b >> 6u;
  const uint64_t ma = uint64_t{1} << (a & 63u);
  const uint64_t mb = uint64_t{1} << (b & 63u);
  const bool xa = (p.x[wa] & ma) != 0;
  const bool za = (p.z[wa] & ma) != 0;
  const bool xb = (p.x[wb] & mb) != 0;
  const bool zb = (p.z[wb] & mb) != 0;
  const int8_t sign = (xa && xb && (za ^ zb)) ? int8_t{-1} : int8_t{+1};
  if (xb) {
    p.z[wa] ^= ma;
  }
  if (xa) {
    p.z[wb] ^= mb;
  }
  return sign;
}

template <std::size_t W>
[[nodiscard]] constexpr int8_t apply_clifford_swap(PauliWord<W>& p,
                                                   uint32_t a,
                                                   uint32_t b) noexcept {
  assert(a < PauliWord<W>::kMaxQubits && b < PauliWord<W>::kMaxQubits && a != b);
  const SinglePauli pa = p.get(a);
  const SinglePauli pb = p.get(b);
  p.set_unchecked(a, pb);
  p.set_unchecked(b, pa);
  return int8_t{+1};
}

}  // namespace pauli
