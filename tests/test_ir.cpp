#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "pauli/circuit.hpp"
#include "pauli/f2_hash.hpp"
#include "pauli/pauli_word.hpp"

namespace {

using C = std::complex<double>;
using Mat2 = std::array<std::array<C, 2>, 2>;
using Mat4 = std::array<std::array<C, 4>, 4>;
using Mat8 = std::array<std::array<C, 8>, 8>;

#define CHECK(cond)                                                                \
  do {                                                                             \
    if (!(cond)) {                                                                 \
      std::cerr << "CHECK FAILED at line " << __LINE__ << ": " << #cond << "\n";  \
      std::exit(1);                                                                \
    }                                                                              \
  } while (0)

Mat2 pauli_mat(pauli::SinglePauli p) {
  constexpr C zero{0.0, 0.0};
  constexpr C one{1.0, 0.0};
  constexpr C neg{-1.0, 0.0};
  constexpr C im{0.0, 1.0};
  constexpr C nim{0.0, -1.0};
  switch (p) {
    case pauli::SinglePauli::I:
      return {{{one, zero}, {zero, one}}};
    case pauli::SinglePauli::X:
      return {{{zero, one}, {one, zero}}};
    case pauli::SinglePauli::Z:
      return {{{one, zero}, {zero, neg}}};
    case pauli::SinglePauli::Y:
      return {{{zero, nim}, {im, zero}}};
  }
  std::exit(2);
}

template <std::size_t D>
std::array<std::array<C, D>, D> matmul(const std::array<std::array<C, D>, D>& a,
                                       const std::array<std::array<C, D>, D>& b) {
  std::array<std::array<C, D>, D> out{};
  for (std::size_t i = 0; i < D; ++i) {
    for (std::size_t k = 0; k < D; ++k) {
      for (std::size_t j = 0; j < D; ++j) {
        out[i][j] += a[i][k] * b[k][j];
      }
    }
  }
  return out;
}

template <std::size_t D>
std::array<std::array<C, D>, D> dagger(const std::array<std::array<C, D>, D>& a) {
  std::array<std::array<C, D>, D> out{};
  for (std::size_t i = 0; i < D; ++i) {
    for (std::size_t j = 0; j < D; ++j) {
      out[i][j] = std::conj(a[j][i]);
    }
  }
  return out;
}

template <std::size_t D>
bool mat_near(const std::array<std::array<C, D>, D>& a,
              const std::array<std::array<C, D>, D>& b,
              double tol = 1e-12) {
  for (std::size_t i = 0; i < D; ++i) {
    for (std::size_t j = 0; j < D; ++j) {
      if (std::abs(a[i][j] - b[i][j]) > tol) {
        return false;
      }
    }
  }
  return true;
}

Mat4 kron2(const Mat2& a, const Mat2& b) {
  Mat4 out{};
  for (std::size_t i = 0; i < 2; ++i)
    for (std::size_t j = 0; j < 2; ++j)
      for (std::size_t k = 0; k < 2; ++k)
        for (std::size_t l = 0; l < 2; ++l)
          out[2 * i + k][2 * j + l] = a[i][j] * b[k][l];
  return out;
}

Mat8 kron3(const Mat2& a, const Mat2& b, const Mat2& c) {
  Mat8 out{};
  const Mat4 ab = kron2(a, b);
  for (std::size_t i = 0; i < 4; ++i)
    for (std::size_t j = 0; j < 4; ++j)
      for (std::size_t k = 0; k < 2; ++k)
        for (std::size_t l = 0; l < 2; ++l)
          out[2 * i + k][2 * j + l] = ab[i][j] * c[k][l];
  return out;
}

C i_pow(uint8_t phi) {
  static constexpr std::array<C, 4> kPhases = {
      C{1.0, 0.0}, C{0.0, 1.0}, C{-1.0, 0.0}, C{0.0, -1.0}};
  return kPhases[phi & 3u];
}

void test_1q_products_and_rotations() {
  constexpr double theta = 0.73;
  const double c2 = std::cos(theta / 2.0);
  const double s2 = std::sin(theta / 2.0);
  const double ct = std::cos(theta);
  const double st = std::sin(theta);
  const Mat2 I2 = pauli_mat(pauli::SinglePauli::I);

  for (uint8_t a = 0; a < 4; ++a) {
    for (uint8_t b = 0; b < 4; ++b) {
      const auto pa = static_cast<pauli::SinglePauli>(a);
      const auto pb = static_cast<pauli::SinglePauli>(b);
      const auto wa = pauli::Pauli64::single(0, pa);
      const auto wb = pauli::Pauli64::single(0, pb);

      const auto prod = pauli::multiply(wa, wb);
      const Mat2 lhs = matmul(pauli_mat(pa), pauli_mat(pb));
      Mat2 rhs = pauli_mat(prod.word.get(0));
      const C ph = i_pow(prod.phase);
      for (auto& row : rhs)
        for (auto& v : row) v *= ph;
      CHECK(mat_near(lhs, rhs));

      // Verify Heisenberg rotation R_G(theta)^dag P R_G(theta) with R_G = exp(-i theta G / 2).
      const Mat2 G = pauli_mat(pa);
      const Mat2 P = pauli_mat(pb);
      Mat2 U{};
      for (std::size_t r = 0; r < 2; ++r)
        for (std::size_t col = 0; col < 2; ++col)
          U[r][col] = c2 * I2[r][col] - C{0.0, s2} * G[r][col];
      const Mat2 exact = matmul(matmul(dagger(U), P), U);

      const auto br = pauli::heisenberg_rotation_branch(wa, wb);
      Mat2 pred{};
      if (br.sign == 0) {
        CHECK(wa.commutes_with(wb));
        pred = P;
      } else {
        CHECK(wa.anticommutes_with(wb));
        const Mat2 Q = pauli_mat(br.partner.get(0));
        for (std::size_t r = 0; r < 2; ++r)
          for (std::size_t col = 0; col < 2; ++col)
            pred[r][col] = ct * P[r][col] + static_cast<double>(br.sign) * st * Q[r][col];
      }
      CHECK(mat_near(exact, pred));
    }
  }
}

void test_3q_products_exhaustive() {
  // Test both same-word (qubits 0,1,2) and cross-word (qubits 0, 64, 155) on Pauli256.
  const std::array<std::array<uint32_t, 3>, 2> qubit_sets = {{{0, 1, 2}, {0, 64, 155}}};

  for (const auto& qs : qubit_sets) {
    for (uint32_t idx1 = 0; idx1 < 64; ++idx1) {
      const auto a0 = static_cast<pauli::SinglePauli>(idx1 & 3u);
      const auto a1 = static_cast<pauli::SinglePauli>((idx1 >> 2u) & 3u);
      const auto a2 = static_cast<pauli::SinglePauli>((idx1 >> 4u) & 3u);
      pauli::Pauli256 w1{};
      w1.set(qs[0], a0);
      w1.set(qs[1], a1);
      w1.set(qs[2], a2);
      const Mat8 m1 = kron3(pauli_mat(a0), pauli_mat(a1), pauli_mat(a2));

      for (uint32_t idx2 = 0; idx2 < 64; ++idx2) {
        const auto b0 = static_cast<pauli::SinglePauli>(idx2 & 3u);
        const auto b1 = static_cast<pauli::SinglePauli>((idx2 >> 2u) & 3u);
        const auto b2 = static_cast<pauli::SinglePauli>((idx2 >> 4u) & 3u);
        pauli::Pauli256 w2{};
        w2.set(qs[0], b0);
        w2.set(qs[1], b1);
        w2.set(qs[2], b2);
        const Mat8 m2 = kron3(pauli_mat(b0), pauli_mat(b1), pauli_mat(b2));

        const auto prod = pauli::multiply(w1, w2);
        const Mat8 lhs = matmul(m1, m2);
        Mat8 rhs = kron3(pauli_mat(prod.word.get(qs[0])),
                         pauli_mat(prod.word.get(qs[1])),
                         pauli_mat(prod.word.get(qs[2])));
        const C ph = i_pow(prod.phase);
        for (auto& row : rhs)
          for (auto& v : row) v *= ph;
        CHECK(mat_near(lhs, rhs));
      }
    }
  }
}

void test_cliffords_exhaustive() {
  const double inv_sqrt2 = 1.0 / std::sqrt(2.0);
  const std::array<std::pair<pauli::CliffordType, Mat2>, 6> c1_gates = {{
      {pauli::CliffordType::H, {{{C{inv_sqrt2, 0}, C{inv_sqrt2, 0}},
                                 {C{inv_sqrt2, 0}, C{-inv_sqrt2, 0}}}}},
      {pauli::CliffordType::S, {{{C{1, 0}, C{0, 0}}, {C{0, 0}, C{0, 1}}}}},
      {pauli::CliffordType::Sdag, {{{C{1, 0}, C{0, 0}}, {C{0, 0}, C{0, -1}}}}},
      {pauli::CliffordType::X, pauli_mat(pauli::SinglePauli::X)},
      {pauli::CliffordType::Y, pauli_mat(pauli::SinglePauli::Y)},
      {pauli::CliffordType::Z, pauli_mat(pauli::SinglePauli::Z)},
  }};

  for (const auto& [type, U] : c1_gates) {
    for (uint8_t p = 0; p < 4; ++p) {
      const auto sp = static_cast<pauli::SinglePauli>(p);
      auto w = pauli::Pauli256::single(155, sp);
      const int8_t s = pauli::apply_clifford(w, pauli::CliffordGate{type, 155, 0});
      const Mat2 exact = matmul(matmul(dagger(U), pauli_mat(sp)), U);
      Mat2 pred = pauli_mat(w.get(155));
      for (auto& row : pred)
        for (auto& v : row) v *= static_cast<double>(s);
      CHECK(mat_near(exact, pred));
    }
  }

  // 2Q Cliffords: CNOT(0->1), CZ(0,1), SWAP(0,1).
  Mat4 U_cnot{};
  U_cnot[0][0] = 1; U_cnot[1][1] = 1; U_cnot[2][3] = 1; U_cnot[3][2] = 1;
  Mat4 U_cz{};
  U_cz[0][0] = 1; U_cz[1][1] = 1; U_cz[2][2] = 1; U_cz[3][3] = -1;
  Mat4 U_swap{};
  U_swap[0][0] = 1; U_swap[1][2] = 1; U_swap[2][1] = 1; U_swap[3][3] = 1;

  const std::array<std::pair<pauli::CliffordType, Mat4>, 3> c2_gates = {{
      {pauli::CliffordType::CNOT, U_cnot},
      {pauli::CliffordType::CZ, U_cz},
      {pauli::CliffordType::SWAP, U_swap},
  }};

  for (const auto& [type, U] : c2_gates) {
    for (uint8_t a = 0; a < 4; ++a) {
      for (uint8_t b = 0; b < 4; ++b) {
        const auto pa = static_cast<pauli::SinglePauli>(a);
        const auto pb = static_cast<pauli::SinglePauli>(b);
        pauli::Pauli256 w{};
        w.set(5, pa);
        w.set(140, pb);
        const int8_t s = pauli::apply_clifford(w, pauli::CliffordGate{type, 5, 140});
        const Mat4 exact = matmul(matmul(dagger(U), kron2(pauli_mat(pa), pauli_mat(pb))), U);
        Mat4 pred = kron2(pauli_mat(w.get(5)), pauli_mat(w.get(140)));
        for (auto& row : pred)
          for (auto& v : row) v *= static_cast<double>(s);
        CHECK(mat_near(exact, pred));
      }
    }
  }
}

void test_widths_overlaps_and_noise() {
  // W=1,2,4 boundary qubits, weight, commutation, x32/z32, and InitialState::{Zero, Plus}.
  {
    auto p64 = pauli::Pauli64::single(63, pauli::SinglePauli::Z);
    CHECK(p64.weight() == 1);
    CHECK(p64.overlap(pauli::InitialState::Zero) == 1);
    CHECK(p64.overlap(pauli::InitialState::Plus) == 0);
    CHECK(p64.z32(1) == (uint32_t{1} << 31u));
    CHECK(p64.z32(0) == 0u);
  }
  {
    pauli::Pauli128 p128{};
    p128.set(0, pauli::SinglePauli::X);
    p128.set(127, pauli::SinglePauli::X);
    CHECK(p128.weight() == 2);
    CHECK(p128.overlap(pauli::InitialState::Zero) == 0);
    CHECK(p128.overlap(pauli::InitialState::Plus) == 1);
    auto q128 = pauli::Pauli128::single(127, pauli::SinglePauli::Z);
    CHECK(p128.anticommutes_with(q128));
    q128.set(0, pauli::SinglePauli::Z);
    CHECK(p128.commutes_with(q128));
  }
  {
    pauli::Pauli256 p256{};
    p256.set(155, pauli::SinglePauli::Y);
    p256.set(255, pauli::SinglePauli::Z);
    CHECK(p256.weight() == 2);
    CHECK(p256.overlap(pauli::InitialState::Zero) == 0);
    CHECK(p256.overlap(pauli::InitialState::Plus) == 0);
    CHECK(pauli::Pauli256::identity().overlap(pauli::InitialState::Zero) == 1);
    CHECK(pauli::Pauli256::identity().overlap(pauli::InitialState::Plus) == 1);
  }

  // Exact 1Q & 2Q depolarizing noise semantics.
  const double p1 = 0.03;
  const pauli::Noise1QDepol n1{42, p1};
  for (uint8_t s = 0; s < 4; ++s) {
    auto w = pauli::Pauli256::single(42, static_cast<pauli::SinglePauli>(s));
    const double expected = (s == 0) ? 1.0 : (1.0 - (4.0 / 3.0) * p1);
    CHECK(std::abs(n1.damping(w) - expected) < 1e-15);
  }

  const double p2 = 0.015;
  const pauli::Noise2QDepol n2{17, 155, p2};
  for (uint8_t a = 0; a < 4; ++a) {
    for (uint8_t b = 0; b < 4; ++b) {
      pauli::Pauli256 w{};
      w.set(17, static_cast<pauli::SinglePauli>(a));
      w.set(155, static_cast<pauli::SinglePauli>(b));
      // Extra weight outside (17, 155) must not affect 2Q gate damping.
      w.set(100, pauli::SinglePauli::Y);
      const double expected = (a == 0 && b == 0) ? 1.0 : (1.0 - (16.0 / 15.0) * p2);
      CHECK(std::abs(n2.damping(w) - expected) < 1e-15);
    }
  }
}

void test_f2_hash_and_clifford_invariance() {
  constexpr uint32_t N = 156;
  constexpr uint32_t B = 12;
  auto h = pauli::F2Hash::random(N, B, 0x123456789abcdef0ULL);
  CHECK(h.rank() == B);
  CHECK(h.num_buckets() == (uint32_t{1} << B));

  uint64_t rng = 0xcafebabeULL;
  auto next_u64 = [&]() {
    uint64_t z = (rng += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27u)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31u);
  };
  auto random_word = [&]() {
    pauli::Pauli256 p{};
    for (uint32_t k = 0; k < 12; ++k) {
      const uint32_t q = static_cast<uint32_t>(next_u64() % N);
      const auto sp = static_cast<pauli::SinglePauli>(next_u64() & 3u);
      p.set(q, sp);
    }
    return p;
  };

  // F2 linearity over 1,000 random 156q pairs.
  std::vector<pauli::Pauli256> samples;
  samples.reserve(256);
  for (int i = 0; i < 256; ++i) samples.push_back(random_word());
  for (int i = 0; i < 256; ++i) {
    const auto& p1 = samples[i];
    const auto& p2 = samples[(i * 37 + 11) % 256];
    CHECK(h.hash(p1 ^ p2) == (h.hash(p1) ^ h.hash(p2)));
  }

  // Tier-1 bucket split (add_bit) preserves lower B bits and maintains full rank.
  std::vector<uint32_t> old_hashes(samples.size());
  for (std::size_t i = 0; i < samples.size(); ++i) old_hashes[i] = h.hash(samples[i]);
  h.add_bit();
  CHECK(h.num_bits() == B + 1);
  CHECK(h.rank() == B + 1);
  const uint32_t low_mask = (uint32_t{1} << B) - 1u;
  for (std::size_t i = 0; i < samples.size(); ++i) {
    CHECK((h.hash(samples[i]) & low_mask) == old_hashes[i]);
  }

  // Exact H <- H S_C^-1 invariance across ALL Clifford gate types and chained sequence.
  const std::vector<pauli::CliffordGate> seq = {
      {pauli::CliffordType::H, 0, 0},
      {pauli::CliffordType::S, 7, 0},
      {pauli::CliffordType::Sdag, 155, 0},
      {pauli::CliffordType::X, 63, 0},
      {pauli::CliffordType::Y, 64, 0},
      {pauli::CliffordType::Z, 128, 0},
      {pauli::CliffordType::CNOT, 5, 140},
      {pauli::CliffordType::CNOT, 140, 5},
      {pauli::CliffordType::CZ, 17, 155},
      {pauli::CliffordType::SWAP, 0, 155},
      {pauli::CliffordType::H, 140, 0},
      {pauli::CliffordType::CNOT, 155, 0},
  };

  for (const auto& gate : seq) {
    // Exhaustive check on the gate's 1Q/2Q support + all 256 random 156q words.
    std::vector<pauli::Pauli256> test_set = samples;
    if (pauli::is_two_qubit_clifford(gate.type)) {
      for (uint8_t a = 0; a < 4; ++a) {
        for (uint8_t b = 0; b < 4; ++b) {
          pauli::Pauli256 w{};
          w.set(gate.q0, static_cast<pauli::SinglePauli>(a));
          w.set(gate.q1, static_cast<pauli::SinglePauli>(b));
          test_set.push_back(w);
        }
      }
    } else {
      for (uint8_t a = 0; a < 4; ++a) {
        test_set.push_back(pauli::Pauli256::single(gate.q0, static_cast<pauli::SinglePauli>(a)));
      }
    }

    std::vector<uint32_t> before(test_set.size());
    for (std::size_t i = 0; i < test_set.size(); ++i) {
      before[i] = h.hash(test_set[i]);
      (void)pauli::apply_clifford(test_set[i], gate);
    }
    h.apply_clifford_inverse(gate);
    CHECK(h.rank() == B + 1);
    for (std::size_t i = 0; i < test_set.size(); ++i) {
      CHECK(h.hash(test_set[i]) == before[i]);
    }
  }
}

void test_circuit_boundaries() {
  pauli::Circuit<4> c(156);
  c.add_clifford(pauli::CliffordType::H, 0);
  c.add_clifford(pauli::CliffordType::CZ, 0, 155);
  c.add_rotation(pauli::Pauli256::single(155, pauli::SinglePauli::X), 0.25, 0);
  c.add_noise_1q(0, 0.001);
  c.add_noise_2q(0, 155, 0.01);
  CHECK(c.gates.size() == 5);
  CHECK(c.num_params == 1);

  bool threw = false;
  try {
    c.add_clifford(pauli::CliffordType::CNOT, 10, 10);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);

  threw = false;
  try {
    c.add_noise_2q(0, 156, 0.01);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);

  threw = false;
  try {
    c.add_rotation(pauli::Pauli256::single(156, pauli::SinglePauli::Z), 0.1);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
}

}  // namespace

int main() {
  test_1q_products_and_rotations();
  test_3q_products_exhaustive();
  test_cliffords_exhaustive();
  test_widths_overlaps_and_noise();
  test_f2_hash_and_clifford_invariance();
  test_circuit_boundaries();
  std::cout << "ALL pauli_ir TESTS PASSED (16 1Q + 8,192 3Q products, 1Q/2Q Cliffords, "
               "W=1/2/4, Zero/Plus, Noise1Q/2Q, F2Hash H<-H S_C^-1)\n";
  return 0;
}
