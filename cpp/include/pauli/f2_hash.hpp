#pragma once

#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "pauli/circuit.hpp"
#include "pauli/pauli_word.hpp"

namespace pauli {

// Dense uniform random full-rank F2-linear hash H: F2^(2N) -> F2^B.
// Satisfies h(P1 ^ P2) = h(P1) ^ h(P2) and exact zero-repartition Clifford updates H <- H S_C^-1.
class F2Hash {
 public:
  F2Hash() = default;

  [[nodiscard]] static F2Hash random(uint32_t num_qubits,
                                     uint32_t num_bits,
                                     uint64_t seed = 0x9e3779b97f4a7c15ULL) {
    if (num_qubits == 0 || num_qubits > 256u) {
      throw std::invalid_argument("F2Hash::random: num_qubits must be in [1, 256]");
    }
    if (num_bits > 31u) {
      throw std::invalid_argument("F2Hash::random: num_bits must be <= 31");
    }
    if (num_bits > 2u * num_qubits) {
      throw std::invalid_argument("F2Hash::random: num_bits cannot exceed 2 * num_qubits");
    }

    F2Hash h;
    h.num_qubits_ = num_qubits;
    h.num_bits_ = 0;
    h.hx_.assign(num_qubits, 0u);
    h.hz_.assign(num_qubits, 0u);
    h.rng_state_ = seed;
    for (uint32_t b = 0; b < num_bits; ++b) {
      h.add_bit();
    }
    return h;
  }

  // Append 1 dense random row (bit B) linearly independent of existing rows 0..B-1.
  // Preserves bits 0..B-1 so bucket_split (P -> 2P) partitions each bucket b into {b, b + P}.
  void add_bit() {
    if (num_bits_ >= 31u || num_bits_ >= 2u * num_qubits_) {
      throw std::invalid_argument("F2Hash::add_bit: cannot exceed min(31, 2 * num_qubits)");
    }
    const uint32_t bit = uint32_t{1} << num_bits_;
    const std::size_t n_words = (2u * num_qubits_ + 63u) / 64u;

    // Build reduced row-echelon basis of existing rows (0..num_bits_-1).
    std::vector<std::vector<uint64_t>> basis;
    basis.reserve(num_bits_);
    std::vector<uint32_t> pivots;
    pivots.reserve(num_bits_);
    for (uint32_t r = 0; r < num_bits_; ++r) {
      auto row = extract_row(r, n_words);
      reduce_row(row, basis, pivots);
      const uint32_t piv = first_set_bit(row);
      assert(piv != kNoPivot);
      basis.push_back(std::move(row));
      pivots.push_back(piv);
    }

    // Sample dense random rows until linearly independent over F2.
    std::vector<uint64_t> cand(n_words, 0);
    while (true) {
      for (std::size_t w = 0; w < n_words; ++w) {
        cand[w] = splitmix64(rng_state_);
      }
      const uint32_t rem = (2u * num_qubits_) & 63u;
      if (rem != 0u) {
        cand.back() &= (uint64_t{1} << rem) - uint64_t{1};
      }
      auto reduced = cand;
      reduce_row(reduced, basis, pivots);
      if (first_set_bit(reduced) != kNoPivot) {
        break;
      }
    }

    for (uint32_t q = 0; q < num_qubits_; ++q) {
      if ((cand[q >> 6u] >> (q & 63u)) & 1u) {
        hx_[q] |= bit;
      }
      const uint32_t z_idx = num_qubits_ + q;
      if ((cand[z_idx >> 6u] >> (z_idx & 63u)) & 1u) {
        hz_[q] |= bit;
      }
    }
    ++num_bits_;
  }

  template <std::size_t W>
  [[nodiscard]] uint32_t hash(const PauliWord<W>& p) const noexcept {
    uint32_t acc = 0;
    for (std::size_t w = 0; w < W; ++w) {
      const uint32_t base = static_cast<uint32_t>(w * 64u);
      if (base >= num_qubits_) {
        break;
      }
      uint64_t xw = p.x[w];
      while (xw != 0) {
        const uint32_t bit = static_cast<uint32_t>(std::countr_zero(xw));
        assert(base + bit < num_qubits_);
        acc ^= hx_[base + bit];
        xw &= (xw - 1u);
      }
      uint64_t zw = p.z[w];
      while (zw != 0) {
        const uint32_t bit = static_cast<uint32_t>(std::countr_zero(zw));
        assert(base + bit < num_qubits_);
        acc ^= hz_[base + bit];
        zw &= (zw - 1u);
      }
    }
    return acc;
  }

  // Exact transpose-inverse column update H <- H S_C^-1 preserving H'(C^dag P C) == H(P).
  void apply_clifford_inverse(const CliffordGate& g) noexcept {
    assert(g.q0 < num_qubits_);
    switch (g.type) {
      case CliffordType::H:
        std::swap(hx_[g.q0], hz_[g.q0]);
        break;
      case CliffordType::S:
      case CliffordType::Sdag:
        hx_[g.q0] ^= hz_[g.q0];
        break;
      case CliffordType::X:
      case CliffordType::Y:
      case CliffordType::Z:
        break;
      case CliffordType::CNOT:
        assert(g.q1 < num_qubits_ && g.q0 != g.q1);
        hx_[g.q0] ^= hx_[g.q1];
        hz_[g.q1] ^= hz_[g.q0];
        break;
      case CliffordType::CZ:
        assert(g.q1 < num_qubits_ && g.q0 != g.q1);
        hx_[g.q0] ^= hz_[g.q1];
        hx_[g.q1] ^= hz_[g.q0];
        break;
      case CliffordType::SWAP:
        assert(g.q1 < num_qubits_ && g.q0 != g.q1);
        std::swap(hx_[g.q0], hx_[g.q1]);
        std::swap(hz_[g.q0], hz_[g.q1]);
        break;
    }
  }

  [[nodiscard]] uint32_t rank() const {
    const std::size_t n_words = (2u * num_qubits_ + 63u) / 64u;
    std::vector<std::vector<uint64_t>> basis;
    std::vector<uint32_t> pivots;
    for (uint32_t r = 0; r < num_bits_; ++r) {
      auto row = extract_row(r, n_words);
      reduce_row(row, basis, pivots);
      const uint32_t piv = first_set_bit(row);
      if (piv != kNoPivot) {
        basis.push_back(std::move(row));
        pivots.push_back(piv);
      }
    }
    return static_cast<uint32_t>(basis.size());
  }

  [[nodiscard]] uint32_t num_qubits() const noexcept { return num_qubits_; }
  [[nodiscard]] uint32_t num_bits() const noexcept { return num_bits_; }
  [[nodiscard]] uint32_t num_buckets() const noexcept { return uint32_t{1} << num_bits_; }
  [[nodiscard]] const std::vector<uint32_t>& hx() const noexcept { return hx_; }
  [[nodiscard]] const std::vector<uint32_t>& hz() const noexcept { return hz_; }

 private:
  static constexpr uint32_t kNoPivot = ~uint32_t{0};

  [[nodiscard]] static constexpr uint64_t splitmix64(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27u)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31u);
  }

  [[nodiscard]] std::vector<uint64_t> extract_row(uint32_t r, std::size_t n_words) const {
    std::vector<uint64_t> row(n_words, 0);
    const uint32_t mask = uint32_t{1} << r;
    for (uint32_t q = 0; q < num_qubits_; ++q) {
      if (hx_[q] & mask) {
        row[q >> 6u] |= (uint64_t{1} << (q & 63u));
      }
      const uint32_t z_idx = num_qubits_ + q;
      if (hz_[q] & mask) {
        row[z_idx >> 6u] |= (uint64_t{1} << (z_idx & 63u));
      }
    }
    return row;
  }

  [[nodiscard]] static uint32_t first_set_bit(const std::vector<uint64_t>& row) noexcept {
    for (std::size_t w = 0; w < row.size(); ++w) {
      if (row[w] != 0) {
        return static_cast<uint32_t>(w * 64u) + static_cast<uint32_t>(std::countr_zero(row[w]));
      }
    }
    return kNoPivot;
  }

  static void reduce_row(std::vector<uint64_t>& row,
                         const std::vector<std::vector<uint64_t>>& basis,
                         const std::vector<uint32_t>& pivots) noexcept {
    for (std::size_t i = 0; i < basis.size(); ++i) {
      const uint32_t p = pivots[i];
      if ((row[p >> 6u] >> (p & 63u)) & 1u) {
        for (std::size_t w = 0; w < row.size(); ++w) {
          row[w] ^= basis[i][w];
        }
      }
    }
  }

  uint32_t num_qubits_ = 0;
  uint32_t num_bits_ = 0;
  uint64_t rng_state_ = 0;
  std::vector<uint32_t> hx_;
  std::vector<uint32_t> hz_;
};

}  // namespace pauli
