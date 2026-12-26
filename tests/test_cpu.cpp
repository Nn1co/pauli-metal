#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "pauli/cpu_engine.hpp"

namespace {

using C = std::complex<double>;
constexpr std::size_t D4 = 16;
using Mat16 = std::array<std::array<C, D4>, D4>;

#define CHECK(cond)                                                                \
  do {                                                                             \
    if (!(cond)) {                                                                 \
      std::cerr << "CHECK FAILED at line " << __LINE__ << ": " << #cond << "\n";  \
      std::exit(1);                                                                \
    }                                                                              \
  } while (0)

Mat16 zero_mat() { return Mat16{}; }

Mat16 eye_mat() {
  Mat16 m{};
  for (std::size_t i = 0; i < D4; ++i) m[i][i] = C{1.0, 0.0};
  return m;
}

Mat16 matmul(const Mat16& a, const Mat16& b) {
  Mat16 out{};
  for (std::size_t i = 0; i < D4; ++i)
    for (std::size_t k = 0; k < D4; ++k) {
      if (a[i][k] == C{0.0, 0.0}) continue;
      for (std::size_t j = 0; j < D4; ++j) out[i][j] += a[i][k] * b[k][j];
    }
  return out;
}

Mat16 dagger(const Mat16& a) {
  Mat16 out{};
  for (std::size_t i = 0; i < D4; ++i)
    for (std::size_t j = 0; j < D4; ++j) out[i][j] = std::conj(a[j][i]);
  return out;
}

C trace_mat(const Mat16& a) {
  C acc{0.0, 0.0};
  for (std::size_t i = 0; i < D4; ++i) acc += a[i][i];
  return acc;
}

// Qubit 0 is MSB (bit 3 of basis index), qubit 3 is LSB (bit 0).
Mat16 word_to_mat16(const pauli::Pauli64& w) {
  static constexpr C p2[4][2][2] = {
      {{C{1, 0}, C{0, 0}}, {C{0, 0}, C{1, 0}}},    // I
      {{C{0, 0}, C{1, 0}}, {C{1, 0}, C{0, 0}}},    // X
      {{C{1, 0}, C{0, 0}}, {C{0, 0}, C{-1, 0}}},   // Z
      {{C{0, 0}, C{0, -1}}, {C{0, 1}, C{0, 0}}},   // Y
  };
  Mat16 out{};
  for (std::size_t r = 0; r < D4; ++r) {
    for (std::size_t c = 0; c < D4; ++c) {
      C val{1.0, 0.0};
      for (uint32_t q = 0; q < 4; ++q) {
        const std::size_t shift = 3u - q;
        const std::size_t rb = (r >> shift) & 1u;
        const std::size_t cb = (c >> shift) & 1u;
        const auto sp = static_cast<uint8_t>(w.get(q));
        val *= p2[sp][rb][cb];
      }
      out[r][c] = val;
    }
  }
  return out;
}

template <typename Scalar>
Mat16 sum_to_mat16(const pauli::PauliSum<1, Scalar>& s) {
  Mat16 out{};
  for (std::size_t k = 0; k < s.size(); ++k) {
    const Mat16 pm = word_to_mat16(s.words()[k]);
    const double coeff = static_cast<double>(s.coeffs()[k]);
    for (std::size_t i = 0; i < D4; ++i)
      for (std::size_t j = 0; j < D4; ++j) out[i][j] += coeff * pm[i][j];
  }
  return out;
}

Mat16 clifford_to_mat16(const pauli::CliffordGate& cg) {
  const double inv_s2 = 1.0 / std::sqrt(2.0);
  if (!pauli::is_two_qubit_clifford(cg.type)) {
    C u[2][2] = {};
    switch (cg.type) {
      case pauli::CliffordType::H:
        u[0][0] = inv_s2; u[0][1] = inv_s2; u[1][0] = inv_s2; u[1][1] = -inv_s2;
        break;
      case pauli::CliffordType::S:
        u[0][0] = 1; u[1][1] = C{0, 1};
        break;
      case pauli::CliffordType::Sdag:
        u[0][0] = 1; u[1][1] = C{0, -1};
        break;
      case pauli::CliffordType::X:
        u[0][1] = 1; u[1][0] = 1;
        break;
      case pauli::CliffordType::Y:
        u[0][1] = C{0, -1}; u[1][0] = C{0, 1};
        break;
      case pauli::CliffordType::Z:
        u[0][0] = 1; u[1][1] = -1;
        break;
      default:
        std::exit(2);
    }
    Mat16 out{};
    const std::size_t shift = 3u - cg.q0;
    for (std::size_t r = 0; r < D4; ++r) {
      for (std::size_t c = 0; c < D4; ++c) {
        if ((r & ~(std::size_t{1} << shift)) != (c & ~(std::size_t{1} << shift))) continue;
        out[r][c] = u[(r >> shift) & 1u][(c >> shift) & 1u];
      }
    }
    return out;
  }

  Mat16 out{};
  const std::size_t s0 = 3u - cg.q0;
  const std::size_t s1 = 3u - cg.q1;
  for (std::size_t c = 0; c < D4; ++c) {
    const std::size_t b0 = (c >> s0) & 1u;
    const std::size_t b1 = (c >> s1) & 1u;
    if (cg.type == pauli::CliffordType::CNOT) {
      const std::size_t r = b0 ? (c ^ (std::size_t{1} << s1)) : c;
      out[r][c] = C{1, 0};
    } else if (cg.type == pauli::CliffordType::CZ) {
      out[c][c] = (b0 && b1) ? C{-1, 0} : C{1, 0};
    } else if (cg.type == pauli::CliffordType::SWAP) {
      std::size_t r = c;
      if (b0 != b1) {
        r ^= (std::size_t{1} << s0) | (std::size_t{1} << s1);
      }
      out[r][c] = C{1, 0};
    }
  }
  return out;
}

Mat16 rotation_to_mat16(const pauli::PauliRotation<1>& rot) {
  const Mat16 I = eye_mat();
  const Mat16 G = word_to_mat16(rot.generator);
  const double c2 = std::cos(rot.theta / 2.0);
  const double s2 = std::sin(rot.theta / 2.0);
  Mat16 U{};
  for (std::size_t i = 0; i < D4; ++i)
    for (std::size_t j = 0; j < D4; ++j) U[i][j] = c2 * I[i][j] - C{0.0, s2} * G[i][j];
  return U;
}

Mat16 apply_1q_depol_dm(const Mat16& rho, uint32_t q, double p1) {
  Mat16 out = zero_mat();
  for (std::size_t i = 0; i < D4; ++i)
    for (std::size_t j = 0; j < D4; ++j) out[i][j] = (1.0 - p1) * rho[i][j];
  for (uint8_t sp = 1; sp <= 3; ++sp) {
    const Mat16 E = word_to_mat16(pauli::Pauli64::single(q, static_cast<pauli::SinglePauli>(sp)));
    const Mat16 term = matmul(matmul(E, rho), E);
    for (std::size_t i = 0; i < D4; ++i)
      for (std::size_t j = 0; j < D4; ++j) out[i][j] += (p1 / 3.0) * term[i][j];
  }
  return out;
}

Mat16 apply_2q_depol_dm(const Mat16& rho, uint32_t a, uint32_t b, double p2) {
  Mat16 out = zero_mat();
  for (std::size_t i = 0; i < D4; ++i)
    for (std::size_t j = 0; j < D4; ++j) out[i][j] = (1.0 - p2) * rho[i][j];
  for (uint8_t sa = 0; sa < 4; ++sa) {
    for (uint8_t sb = 0; sb < 4; ++sb) {
      if (sa == 0 && sb == 0) continue;
      pauli::Pauli64 w{};
      w.set(a, static_cast<pauli::SinglePauli>(sa));
      w.set(b, static_cast<pauli::SinglePauli>(sb));
      const Mat16 E = word_to_mat16(w);
      const Mat16 term = matmul(matmul(E, rho), E);
      for (std::size_t i = 0; i < D4; ++i)
        for (std::size_t j = 0; j < D4; ++j) out[i][j] += (p2 / 15.0) * term[i][j];
    }
  }
  return out;
}

Mat16 initial_dm(pauli::InitialState init) {
  Mat16 rho{};
  if (init == pauli::InitialState::Zero) {
    rho[0][0] = C{1.0, 0.0};
  } else {
    for (std::size_t i = 0; i < D4; ++i)
      for (std::size_t j = 0; j < D4; ++j) rho[i][j] = C{1.0 / static_cast<double>(D4), 0.0};
  }
  return rho;
}

double exact_dm_expectation(const pauli::PauliSum<1, double>& obs,
                            const pauli::Circuit<1>& circuit,
                            pauli::InitialState init) {
  Mat16 rho = initial_dm(init);
  for (const auto& gate : circuit.gates) {
    if (const auto* cg = std::get_if<pauli::CliffordGate>(&gate)) {
      const Mat16 U = clifford_to_mat16(*cg);
      rho = matmul(matmul(U, rho), dagger(U));
    } else if (const auto* rot = std::get_if<pauli::PauliRotation<1>>(&gate)) {
      const Mat16 U = rotation_to_mat16(*rot);
      rho = matmul(matmul(U, rho), dagger(U));
    } else if (const auto* n1 = std::get_if<pauli::Noise1QDepol>(&gate)) {
      rho = apply_1q_depol_dm(rho, n1->q, n1->p1);
    } else if (const auto* n2 = std::get_if<pauli::Noise2QDepol>(&gate)) {
      rho = apply_2q_depol_dm(rho, n2->a, n2->b, n2->p2);
    }
  }
  const Mat16 O = sum_to_mat16(obs);
  const C tr = trace_mat(matmul(rho, O));
  CHECK(std::abs(tr.imag()) < 1e-13);
  return tr.real();
}

pauli::Pauli64 make_2q(uint32_t a, pauli::SinglePauli pa, uint32_t b, pauli::SinglePauli pb) {
  pauli::Pauli64 w{};
  w.set(a, pa);
  w.set(b, pb);
  return w;
}

pauli::Circuit<1> build_mixed_4q_circuit(bool with_noise) {
  pauli::Circuit<1> c(4);
  c.add_clifford(pauli::CliffordType::H, 0);
  c.add_clifford(pauli::CliffordType::S, 1);
  c.add_clifford(pauli::CliffordType::CNOT, 0, 1);
  c.add_rotation(pauli::Pauli64::single(0, pauli::SinglePauli::X), 0.37, 0);
  c.add_rotation(make_2q(0, pauli::SinglePauli::Z, 1, pauli::SinglePauli::Z), -0.52, 1);
  if (with_noise) {
    c.add_noise_1q(0, 0.02);
    c.add_noise_2q(0, 1, 0.04);
  }
  c.add_clifford(pauli::CliffordType::CZ, 1, 2);
  c.add_clifford(pauli::CliffordType::Sdag, 2);
  c.add_rotation(make_2q(1, pauli::SinglePauli::Y, 2, pauli::SinglePauli::Z), 0.29, 2);
  c.add_rotation(make_2q(2, pauli::SinglePauli::Z, 3, pauli::SinglePauli::Y), -0.41, 3);
  if (with_noise) {
    c.add_noise_2q(1, 2, 0.03);
    c.add_noise_2q(2, 3, 0.05);
  }
  c.add_clifford(pauli::CliffordType::SWAP, 0, 3);
  c.add_clifford(pauli::CliffordType::Y, 3);
  c.add_rotation(make_2q(3, pauli::SinglePauli::X, 0, pauli::SinglePauli::Z), 0.63, 4);
  return c;
}

void test_4q_exact_matrix_parity() {
  pauli::PauliSum<1, double> obs_d;
  obs_d.add_term(pauli::Pauli64::identity(), 0.5);
  obs_d.add_term(make_2q(0, pauli::SinglePauli::Z, 1, pauli::SinglePauli::Z), -0.25);
  obs_d.add_term(make_2q(2, pauli::SinglePauli::Z, 3, pauli::SinglePauli::Z), -0.25);
  obs_d.add_term(pauli::Pauli64::single(1, pauli::SinglePauli::Y), 0.15);

  pauli::PauliSum<1, float> obs_f;
  for (std::size_t i = 0; i < obs_d.size(); ++i) {
    obs_f.add_term(obs_d.words()[i], static_cast<float>(obs_d.coeffs()[i]));
  }

  for (bool noise : {false, true}) {
    const auto c = build_mixed_4q_circuit(noise);
    for (auto init : {pauli::InitialState::Zero, pauli::InitialState::Plus}) {
      const double exact = exact_dm_expectation(obs_d, c, init);
      const auto res_d = pauli::propagate(obs_d, c, pauli::TruncationConfig::exact(), init);
      const auto res_f = pauli::propagate(obs_f, c, pauli::TruncationConfig::exact(), init);
      CHECK(std::abs(res_d.expectation - exact) < 1e-13);
      CHECK(std::abs(res_f.expectation - exact) < 1e-5);
      CHECK(res_d.stats.truncated_l2_norm == 0.0);
    }
  }
}

void test_commutator_and_action() {
  // 4Q PBC TFIM at lambda=0.35, g=1.7, J=0.6: verify i[A, H], S(A), inner_product_hs vs 16x16 matrices.
  const double lam = 0.35, g = 1.7, J = 0.6;
  const double c1 = (g * J) / (8.0 * ((1.0 - lam) * (1.0 - lam) * g * g + lam * lam * J * J));

  pauli::PauliSum<1, double> H, dH, A;
  for (uint32_t i = 0; i < 4; ++i) {
    const uint32_t j = (i + 1u) % 4u;
    H.add_term(pauli::Pauli64::single(i, pauli::SinglePauli::X), -(1.0 - lam) * g);
    H.add_term(make_2q(i, pauli::SinglePauli::Z, j, pauli::SinglePauli::Z), -lam * J);
    dH.add_term(pauli::Pauli64::single(i, pauli::SinglePauli::X), g);
    dH.add_term(make_2q(i, pauli::SinglePauli::Z, j, pauli::SinglePauli::Z), -J);
    A.add_term(make_2q(i, pauli::SinglePauli::Y, j, pauli::SinglePauli::Z), -c1);
    A.add_term(make_2q(i, pauli::SinglePauli::Z, j, pauli::SinglePauli::Y), -c1);
  }

  const auto comm = pauli::commutator_i(A, H);
  const auto G = pauli::add_scaled(dH, 1.0, comm, 1.0);
  const double action = pauli::variational_action(G);
  const double ip = pauli::inner_product_hs(dH, comm);

  // Dense 16x16 matrix oracle.
  const Mat16 mH = sum_to_mat16(H);
  const Mat16 mdH = sum_to_mat16(dH);
  const Mat16 mA = sum_to_mat16(A);
  const Mat16 mAH = matmul(mA, mH);
  const Mat16 mHA = matmul(mH, mA);
  Mat16 mComm{};
  Mat16 mG{};
  for (std::size_t r = 0; r < D4; ++r) {
    for (std::size_t col = 0; col < D4; ++col) {
      mComm[r][col] = C{0.0, 1.0} * (mAH[r][col] - mHA[r][col]);
      mG[r][col] = mdH[r][col] + mComm[r][col];
    }
  }
  const Mat16 mCommPred = sum_to_mat16(comm);
  for (std::size_t r = 0; r < D4; ++r)
    for (std::size_t col = 0; col < D4; ++col)
      CHECK(std::abs(mComm[r][col] - mCommPred[r][col]) < 1e-13);

  const double action_exact = trace_mat(matmul(dagger(mG), mG)).real() / static_cast<double>(D4);
  const double ip_exact = trace_mat(matmul(dagger(mdH), mComm)).real() / static_cast<double>(D4);
  CHECK(std::abs(action - action_exact) < 1e-13);
  CHECK(std::abs(ip - ip_exact) < 1e-13);

  // Stationary condition dS/dc1 = 0 at exact Sels-Polkovnikov c1:
  // G(c1) = dH + c1 * (i[A_unit, H]) => <G, i[A, H]> == 0!
  CHECK(std::abs(pauli::inner_product_hs(G, comm)) < 1e-13);
}

std::vector<double> central_fd(const pauli::PauliSum<1, double>& obs,
                               pauli::Circuit<1> circuit,
                               const pauli::TruncationConfig& trunc,
                               pauli::InitialState init,
                               double eps_fd = 1e-6) {
  std::vector<double> grads;
  for (std::size_t g = 0; g < circuit.gates.size(); ++g) {
    if (auto* rot = std::get_if<pauli::PauliRotation<1>>(&circuit.gates[g])) {
      const double orig = rot->theta;
      rot->theta = orig + eps_fd;
      const double fp = pauli::propagate(obs, circuit, trunc, init).expectation;
      rot->theta = orig - eps_fd;
      const double fm = pauli::propagate(obs, circuit, trunc, init).expectation;
      rot->theta = orig;
      grads.push_back((fp - fm) / (2.0 * eps_fd));
    }
  }
  return grads;
}

void test_ad_gradients() {
  pauli::PauliSum<1, double> obs;
  obs.add_term(pauli::Pauli64::identity(), 0.5);
  for (uint32_t i = 0; i < 4; ++i) {
    obs.add_term(make_2q(i, pauli::SinglePauli::Z, (i + 1u) % 4u, pauli::SinglePauli::Z), -0.125);
  }

  // 1. Untruncated noiseless: BOTH GradMode::Rewind and GradMode::Checkpointed match central FD < 1e-7.
  {
    const auto c = build_mixed_4q_circuit(false);
    const auto fd = central_fd(obs, c, pauli::TruncationConfig::exact(), pauli::InitialState::Plus);
    const auto rw = pauli::propagate_with_grad(
        obs, c, pauli::TruncationConfig::exact(), pauli::InitialState::Plus, pauli::GradMode::Rewind);
    const auto ck = pauli::propagate_with_grad(
        obs, c, pauli::TruncationConfig::exact(), pauli::InitialState::Plus, pauli::GradMode::Checkpointed, 3);
    CHECK(rw.grad_gates.size() == fd.size());
    CHECK(ck.grad_gates.size() == fd.size());
    for (std::size_t i = 0; i < fd.size(); ++i) {
      CHECK(std::abs(rw.grad_gates[i] - fd[i]) < 1e-7);
      CHECK(std::abs(ck.grad_gates[i] - fd[i]) < 1e-7);
      CHECK(std::abs(rw.grad_gates[i] - ck.grad_gates[i]) < 1e-13);
    }
  }

  // 2. Zero / pi/2 angle guards fail loudly in BOTH Rewind and Checkpointed (zero silent 0.0 grads).
  {
    pauli::PauliSum<1, double> oy;
    oy.add_term(pauli::Pauli64::single(0, pauli::SinglePauli::Y), 1.0);
    pauli::Circuit<1> c0(2);
    c0.add_rotation(pauli::Pauli64::single(0, pauli::SinglePauli::X), 0.0);  // num_params == 0

    for (auto mode : {pauli::GradMode::Rewind, pauli::GradMode::Checkpointed}) {
      bool threw = false;
      try {
        (void)pauli::propagate_with_grad(
            oy, c0, pauli::TruncationConfig::exact(), pauli::InitialState::Zero, mode);
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      CHECK(threw);
    }

    // 4Q PBC M=1 DCD with bare-Trotter theta_CD = 0.0 (param_index = 2) throws in Checkpointed.
    pauli::Circuit<1> dcd0(4);
    for (uint32_t i = 0; i < 4; ++i) {
      dcd0.add_rotation(pauli::Pauli64::single(i, pauli::SinglePauli::X), -0.2, 0);
      dcd0.add_rotation(make_2q(i, pauli::SinglePauli::Z, (i + 1u) % 4u, pauli::SinglePauli::Z), -0.2, 1);
      dcd0.add_rotation(make_2q(i, pauli::SinglePauli::Y, (i + 1u) % 4u, pauli::SinglePauli::Z), 0.0, 2);
    }
    bool threw_dcd0 = false;
    try {
      (void)pauli::propagate_with_grad(
          obs, dcd0, pauli::TruncationConfig::exact(), pauli::InitialState::Plus, pauli::GradMode::Checkpointed);
    } catch (const std::invalid_argument&) {
      threw_dcd0 = true;
    }
    CHECK(threw_dcd0);

    // Fixed untagged theta=0 gate (param_index == -1) alongside tagged params stays allowed in Checkpointed.
    pauli::Circuit<1> c_fixed0(2);
    c_fixed0.add_rotation(pauli::Pauli64::single(0, pauli::SinglePauli::Z), 0.0, -1);
    c_fixed0.add_rotation(pauli::Pauli64::single(0, pauli::SinglePauli::X), 0.3, 0);
    const auto ok_fixed = pauli::propagate_with_grad(
        oy, c_fixed0, pauli::TruncationConfig::exact(), pauli::InitialState::Zero, pauli::GradMode::Checkpointed);
    CHECK(std::abs(ok_fixed.grad_params[0] + std::cos(0.3)) < 1e-12);

    // Unimplemented max_freq / max_sins fail loudly across propagate, propagate_with_grad, commutator_i.
    pauli::TruncationConfig bad_freq;
    bad_freq.max_freq = 4;
    pauli::TruncationConfig bad_sins;
    bad_sins.max_sins = 2;
    for (const auto& bt : {bad_freq, bad_sins}) {
      bool t1 = false, t2 = false, t3 = false;
      try { (void)pauli::propagate(oy, c_fixed0, bt, pauli::InitialState::Zero); } catch (const std::invalid_argument&) { t1 = true; }
      try { (void)pauli::propagate_with_grad(oy, c_fixed0, bt, pauli::InitialState::Zero); } catch (const std::invalid_argument&) { t2 = true; }
      try { (void)pauli::commutator_i(oy, oy, bt); } catch (const std::invalid_argument&) { t3 = true; }
      CHECK(t1 && t2 && t3);
    }
  }

  // 3. Noisy + truncated Checkpointed AD matches truncated central FD (< 1e-7), ZERO rewind drift.
  {
    const auto c_noisy = build_mixed_4q_circuit(true);
    pauli::TruncationConfig trunc;
    trunc.max_weight = 3;
    trunc.min_abs_coeff = 1e-3;
    const auto fd = central_fd(obs, c_noisy, trunc, pauli::InitialState::Plus, 1e-6);
    const auto ck1 = pauli::propagate_with_grad(
        obs, c_noisy, trunc, pauli::InitialState::Plus, pauli::GradMode::Checkpointed, 2);
    const auto ck2 = pauli::propagate_with_grad(
        obs, c_noisy, trunc, pauli::InitialState::Plus, pauli::GradMode::Checkpointed, 5);
    CHECK(ck1.grad_gates.size() == fd.size());
    for (std::size_t i = 0; i < fd.size(); ++i) {
      CHECK(std::abs(ck1.grad_gates[i] - fd[i]) < 1e-7);
      CHECK(std::abs(ck1.grad_gates[i] - ck2.grad_gates[i]) < 1e-13);
    }
  }

  // 4. 4Q PBC M=1 DCD on |+>^4 with warm-started theta_CD != 0 gives exact nonzero CD gradient!
  {
    pauli::Circuit<1> dcd(4);
    for (uint32_t i = 0; i < 4; ++i) {
      dcd.add_rotation(pauli::Pauli64::single(i, pauli::SinglePauli::X), -0.2, 0);
    }
    for (uint32_t i = 0; i < 4; ++i) {
      dcd.add_rotation(make_2q(i, pauli::SinglePauli::Z, (i + 1u) % 4u, pauli::SinglePauli::Z), -0.2, 1);
    }
    for (uint32_t i = 0; i < 4; ++i) {
      const uint32_t j = (i + 1u) % 4u;
      dcd.add_rotation(make_2q(i, pauli::SinglePauli::Y, j, pauli::SinglePauli::Z), -0.05, 2);
      dcd.add_rotation(make_2q(i, pauli::SinglePauli::Z, j, pauli::SinglePauli::Y), -0.05, 2);
    }
    const auto fd = central_fd(obs, dcd, pauli::TruncationConfig::exact(), pauli::InitialState::Plus);
    const auto rw = pauli::propagate_with_grad(
        obs, dcd, pauli::TruncationConfig::exact(), pauli::InitialState::Plus, pauli::GradMode::Rewind);
    const auto ck = pauli::propagate_with_grad(
        obs, dcd, pauli::TruncationConfig::exact(), pauli::InitialState::Plus, pauli::GradMode::Checkpointed, 4);
    // All 8 CD gates (indices 8..15) must have exact nonzero gradient (~0.11).
    for (std::size_t i = 0; i < fd.size(); ++i) {
      CHECK(std::abs(rw.grad_gates[i] - fd[i]) < 1e-7);
      CHECK(std::abs(ck.grad_gates[i] - fd[i]) < 1e-7);
    }
    for (std::size_t i = 8; i < 16; ++i) {
      CHECK(std::abs(rw.grad_gates[i]) > 0.05);
    }
    // Check parameter aggregation by param_index (3 tied params: X, ZZ, CD).
    CHECK(ck.grad_params.size() == 3);
    double sum_cd = 0.0;
    for (std::size_t i = 8; i < 16; ++i) sum_cd += ck.grad_gates[i];
    CHECK(std::abs(ck.grad_params[2] - sum_cd) < 1e-13);
  }

  // 5. Destructive exact-zero cancellations in untruncated Checkpointed AND Rewind AD (CPU FP64 & FP32):
  //    (a) 1Q O = Y + Z, |0>, R_X(pi/4) -> f = 0, df/dtheta = -sqrt(2)
  //    (b) Bit-exact FP64 cancellations: cos(0.5) Y + sin(0.5) Z at R_X(0.5), and Y + 0.5 Z at R_X(atan2(0.5, 1.0))
  //    (c) Exact FP32 cancellations: 2 Y + Z at R_X(atan2(1, 2)), and 3 Y + 4 Z at R_X(atan2(4, 3))
  //    (d) Multi-gate mid-circuit cancellation: O = 0.6 Y + 0.8 Z, |0>, gate0=R_Y(0.37), gate1=R_X(atan2(0.8, 0.6))
  {
    const double pi4 = std::acos(-1.0) / 4.0;
    pauli::PauliSum<1, double> oy_z_d;
    oy_z_d.add_term(pauli::Pauli64::single(0, pauli::SinglePauli::Y), 1.0);
    oy_z_d.add_term(pauli::Pauli64::single(0, pauli::SinglePauli::Z), 1.0);
    pauli::PauliSum<1, float> oy_z_f;
    oy_z_f.add_term(pauli::Pauli64::single(0, pauli::SinglePauli::Y), 1.0f);
    oy_z_f.add_term(pauli::Pauli64::single(0, pauli::SinglePauli::Z), 1.0f);

    pauli::Circuit<1> c_pi4(1);
    c_pi4.add_rotation(pauli::Pauli64::single(0, pauli::SinglePauli::X), pi4, 0);
    for (pauli::GradMode mode : {pauli::GradMode::Checkpointed, pauli::GradMode::Rewind}) {
      const auto g_d = pauli::propagate_with_grad(
          oy_z_d, c_pi4, pauli::TruncationConfig::exact(), pauli::InitialState::Zero, mode);
      const auto g_f = pauli::propagate_with_grad(
          oy_z_f, c_pi4, pauli::TruncationConfig::exact(), pauli::InitialState::Zero, mode);
      CHECK(std::abs(g_d.grad_gates[0] + std::sqrt(2.0)) < 1e-12);
      CHECK(std::abs(g_f.grad_gates[0] + std::sqrt(2.0)) < 1e-5);
    }

    // Bit-exact IEEE-754 cancellations in FP64.
    const double t05 = 0.5;
    pauli::PauliSum<1, double> o_exact0;
    o_exact0.add_term(pauli::Pauli64::single(0, pauli::SinglePauli::Y), std::cos(t05));
    o_exact0.add_term(pauli::Pauli64::single(0, pauli::SinglePauli::Z), std::sin(t05));
    pauli::Circuit<1> c05(1);
    c05.add_rotation(pauli::Pauli64::single(0, pauli::SinglePauli::X), t05, 0);

    pauli::PauliSum<1, double> o_y_halfz;
    o_y_halfz.add_term(pauli::Pauli64::single(0, pauli::SinglePauli::Y), 1.0);
    o_y_halfz.add_term(pauli::Pauli64::single(0, pauli::SinglePauli::Z), 0.5);
    pauli::Circuit<1> c_halfz(1);
    c_halfz.add_rotation(pauli::Pauli64::single(0, pauli::SinglePauli::X), std::atan2(0.5, 1.0), 0);

    for (pauli::GradMode mode : {pauli::GradMode::Checkpointed, pauli::GradMode::Rewind}) {
      const auto g05 = pauli::propagate_with_grad(
          o_exact0, c05, pauli::TruncationConfig::exact(), pauli::InitialState::Zero, mode);
      CHECK(std::abs(g05.expectation) < 1e-15);
      CHECK(std::abs(g05.grad_gates[0] + 1.0) < 1e-12);

      const auto ghz = pauli::propagate_with_grad(
          o_y_halfz, c_halfz, pauli::TruncationConfig::exact(), pauli::InitialState::Zero, mode);
      CHECK(std::abs(ghz.expectation) < 1e-15);
      CHECK(std::abs(ghz.grad_gates[0] + std::sqrt(1.25)) < 1e-12);
    }

    // Exact FP32 cancellations in both Checkpointed and Rewind AD.
    pauli::PauliSum<1, float> o_2y_z;
    o_2y_z.add_term(pauli::Pauli64::single(0, pauli::SinglePauli::Y), 2.0f);
    o_2y_z.add_term(pauli::Pauli64::single(0, pauli::SinglePauli::Z), 1.0f);
    pauli::Circuit<1> c_2y_z(1);
    c_2y_z.add_rotation(pauli::Pauli64::single(0, pauli::SinglePauli::X), std::atan2(1.0, 2.0), 0);

    pauli::PauliSum<1, float> o_3y_4z;
    o_3y_4z.add_term(pauli::Pauli64::single(0, pauli::SinglePauli::Y), 3.0f);
    o_3y_4z.add_term(pauli::Pauli64::single(0, pauli::SinglePauli::Z), 4.0f);
    pauli::Circuit<1> c_3y_4z(1);
    c_3y_4z.add_rotation(pauli::Pauli64::single(0, pauli::SinglePauli::X), std::atan2(4.0, 3.0), 0);

    for (pauli::GradMode mode : {pauli::GradMode::Checkpointed, pauli::GradMode::Rewind}) {
      const auto g21 = pauli::propagate_with_grad(
          o_2y_z, c_2y_z, pauli::TruncationConfig::exact(), pauli::InitialState::Zero, mode);
      CHECK(std::abs(g21.expectation) < 1e-6);
      CHECK(std::abs(g21.grad_gates[0] + std::sqrt(5.0)) < 1e-5);

      const auto g34 = pauli::propagate_with_grad(
          o_3y_4z, c_3y_4z, pauli::TruncationConfig::exact(), pauli::InitialState::Zero, mode);
      CHECK(std::abs(g34.expectation) < 1e-6);
      CHECK(std::abs(g34.grad_gates[0] + 5.0) < 1e-5);
    }

    // Multi-gate mid-circuit cancellation: gate 0 = R_Y(0.37), gate 1 = R_X(atan2(0.8, 0.6))
    // Heisenberg applies R_X first (cancelling Z to exact 0.0), then R_Y(0.37).
    pauli::PauliSum<1, double> o_mid;
    o_mid.add_term(pauli::Pauli64::single(0, pauli::SinglePauli::Y), 0.6);
    o_mid.add_term(pauli::Pauli64::single(0, pauli::SinglePauli::Z), 0.8);
    pauli::Circuit<1> c_mid(1);
    c_mid.add_rotation(pauli::Pauli64::single(0, pauli::SinglePauli::Y), 0.37, 0);
    c_mid.add_rotation(pauli::Pauli64::single(0, pauli::SinglePauli::X), std::atan2(0.8, 0.6), 1);
    const auto fd_mid = central_fd(o_mid, c_mid, pauli::TruncationConfig::exact(), pauli::InitialState::Zero);
    for (pauli::GradMode mode : {pauli::GradMode::Checkpointed, pauli::GradMode::Rewind}) {
      const auto g_mid = pauli::propagate_with_grad(
          o_mid, c_mid, pauli::TruncationConfig::exact(), pauli::InitialState::Zero, mode, 1);
      CHECK(std::abs(g_mid.grad_gates[0] - fd_mid[0]) < 1e-8);
      CHECK(std::abs(g_mid.grad_gates[1] - fd_mid[1]) < 1e-8);
      CHECK(std::abs(g_mid.grad_gates[1] + std::cos(0.37)) < 1e-12);
    }
  }
}

void test_156q_smoke() {
  constexpr uint32_t N = 156;
  pauli::Circuit<4> c(N);
  for (uint32_t i = 0; i < N; ++i) {
    c.add_rotation(pauli::Pauli256::single(i, pauli::SinglePauli::X), -0.1, 0);
  }
  for (uint32_t i = 0; i + 1 < N; ++i) {
    pauli::Pauli256 zz{}, yz{}, zy{};
    zz.set(i, pauli::SinglePauli::Z); zz.set(i + 1u, pauli::SinglePauli::Z);
    yz.set(i, pauli::SinglePauli::Y); yz.set(i + 1u, pauli::SinglePauli::Z);
    zy.set(i, pauli::SinglePauli::Z); zy.set(i + 1u, pauli::SinglePauli::Y);
    c.add_rotation(zz, -0.1, 1);
    c.add_rotation(yz, -0.25, 2);
    c.add_rotation(zy, -0.25, 2);
    c.add_noise_2q(i, i + 1u, 0.01);
  }

  // Propagate unnormalized bond sum S_ZZ = sum Z_i Z_{i+1} so min_abs_coeff=1e-3 is per-bond relative.
  pauli::PauliSum<4, double> obs;
  for (uint32_t i = 0; i + 1 < N; ++i) {
    pauli::Pauli256 zz{};
    zz.set(i, pauli::SinglePauli::Z);
    zz.set(i + 1u, pauli::SinglePauli::Z);
    obs.add_term(zz, 1.0);
  }

  pauli::TruncationConfig trunc;
  trunc.max_weight = 4;
  trunc.min_abs_coeff = 1e-3;
  const auto res = pauli::propagate_with_grad(
      obs, c, trunc, pauli::InitialState::Plus, pauli::GradMode::Checkpointed, 64);
  const double n_def = 0.5 - res.expectation / (2.0 * static_cast<double>(N - 1u));
  CHECK(n_def > 0.1 && n_def < 0.45);
  CHECK(res.stats.peak_terms > 1000);
  CHECK(res.stats.truncated_l2_norm >= 0.0);
  CHECK(res.grad_params.size() == 3);
  const double dn_def_dtheta_cd = -res.grad_params[2] / (2.0 * static_cast<double>(N - 1u));
  CHECK(std::abs(dn_def_dtheta_cd) > 0.05);
}

}  // namespace

int main() {
  test_4q_exact_matrix_parity();
  test_commutator_and_action();
  test_ad_gradients();
  test_156q_smoke();
  std::cout << "ALL pauli_cpu TESTS PASSED (4Q exact matrix FP64/FP32, noisy DM, commutator/AGP, "
               "Rewind+Checkpointed AD vs FD, 156q W=4 smoke)\n";
  return 0;
}
