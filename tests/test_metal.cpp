#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "pauli/cpu_engine.hpp"
#include "pauli/f2_hash.hpp"
#include "pauli/metal_engine.hpp"

namespace {

#define CHECK(cond)                                                                \
  do {                                                                             \
    if (!(cond)) {                                                                 \
      std::cerr << "CHECK FAILED at line " << __LINE__ << ": " << #cond << "\n";  \
      std::exit(1);                                                                \
    }                                                                              \
  } while (0)

template <std::size_t W>
pauli::PauliWord<W> make_2q(uint32_t a, pauli::SinglePauli pa, uint32_t b, pauli::SinglePauli pb) {
  pauli::PauliWord<W> w{};
  w.set(a, pa);
  w.set(b, pb);
  return w;
}

template <std::size_t W>
void verify_same_observable(pauli::PauliSum<W, float> a,
                            pauli::PauliSum<W, float> b,
                            float tol = 1e-5f) {
  a.canonicalize();
  b.canonicalize();
  CHECK(a.size() == b.size());
  for (std::size_t i = 0; i < a.size(); ++i) {
    CHECK(a.words()[i] == b.words()[i]);
    CHECK(std::abs(a.coeffs()[i] - b.coeffs()[i]) < tol);
  }
}

template <std::size_t W>
void test_width_parity(uint32_t num_qubits, const std::vector<uint32_t>& qs) {
  pauli::Circuit<W> c(num_qubits);
  c.add_clifford(pauli::CliffordType::H, qs[0]);
  c.add_clifford(pauli::CliffordType::S, qs[1]);
  c.add_clifford(pauli::CliffordType::CNOT, qs[0], qs[1]);
  c.add_rotation(pauli::PauliWord<W>::single(qs[0], pauli::SinglePauli::X), 0.37, 0);
  c.add_rotation(make_2q<W>(qs[0], pauli::SinglePauli::Z, qs[1], pauli::SinglePauli::Z), -0.52, 1);
  c.add_noise_1q(qs[0], 0.02);
  c.add_noise_2q(qs[0], qs[1], 0.04);
  c.add_clifford(pauli::CliffordType::CZ, qs[1], qs[2]);
  c.add_clifford(pauli::CliffordType::Sdag, qs[2]);
  c.add_rotation(make_2q<W>(qs[1], pauli::SinglePauli::Y, qs[2], pauli::SinglePauli::Z), 0.29, 2);
  c.add_rotation(make_2q<W>(qs[2], pauli::SinglePauli::Z, qs[3], pauli::SinglePauli::Y), -0.41, 3);
  c.add_noise_2q(qs[1], qs[2], 0.03);
  c.add_noise_2q(qs[2], qs[3], 0.05);
  c.add_clifford(pauli::CliffordType::SWAP, qs[0], qs[3]);
  c.add_clifford(pauli::CliffordType::X, qs[1]);
  c.add_clifford(pauli::CliffordType::Y, qs[2]);
  c.add_clifford(pauli::CliffordType::Z, qs[3]);
  c.add_rotation(make_2q<W>(qs[3], pauli::SinglePauli::X, qs[0], pauli::SinglePauli::Z), 0.63, 4);

  pauli::PauliSum<W, float> obs;
  obs.add_term(pauli::PauliWord<W>::identity(), 0.5f);
  obs.add_term(make_2q<W>(qs[0], pauli::SinglePauli::Z, qs[1], pauli::SinglePauli::Z), -0.25f);
  obs.add_term(make_2q<W>(qs[2], pauli::SinglePauli::Z, qs[3], pauli::SinglePauli::Z), -0.25f);
  obs.add_term(pauli::PauliWord<W>::single(qs[1], pauli::SinglePauli::Y), 0.15f);

  pauli::MetalConfig cfg{};
  cfg.gpu_threshold = 0;  // Force EVERY gate onto Metal GPU!

  // 1. Exact (untruncated) parity on Zero & Plus.
  for (auto init : {pauli::InitialState::Zero, pauli::InitialState::Plus}) {
    const auto cpu = pauli::propagate(obs, c, pauli::TruncationConfig::exact(), init);
    const auto gpu = pauli::propagate_metal(obs, c, pauli::TruncationConfig::exact(), init, cfg);
    CHECK(gpu.stats.gpu_gates == c.gates.size());
    CHECK(std::abs(gpu.expectation - cpu.expectation) < 1e-5);
    CHECK(std::abs(gpu.stats.truncated_l2_norm - cpu.stats.truncated_l2_norm) < 1e-5);
    verify_same_observable(cpu.observable, gpu.observable, 1e-5f);
  }

  // 2. Truncated (max_weight + min_abs_coeff) parity.
  {
    pauli::TruncationConfig trunc;
    trunc.max_weight = 3;
    trunc.min_abs_coeff = 1e-3;
    const auto cpu = pauli::propagate(obs, c, trunc, pauli::InitialState::Plus);
    const auto gpu = pauli::propagate_metal(obs, c, trunc, pauli::InitialState::Plus, cfg);
    CHECK(std::abs(gpu.expectation - cpu.expectation) < 1e-5);
    CHECK(std::abs(gpu.stats.truncated_l2_norm - cpu.stats.truncated_l2_norm) < 1e-4);
    verify_same_observable(cpu.observable, gpu.observable, 1e-5f);
  }

  // 3. max_terms truncation parity.
  {
    pauli::TruncationConfig trunc;
    trunc.max_terms = 20;
    const auto cpu = pauli::propagate(obs, c, trunc, pauli::InitialState::Plus);
    const auto gpu = pauli::propagate_metal(obs, c, trunc, pauli::InitialState::Plus, cfg);
    CHECK(std::abs(gpu.expectation - cpu.expectation) < 1e-5);
    CHECK(std::abs(gpu.stats.truncated_l2_norm - cpu.stats.truncated_l2_norm) < 1e-4);
    verify_same_observable(cpu.observable, gpu.observable, 1e-5f);
  }
}

// Explicit forced delta == 0 test: construct G in ker(H) so h(G) == 0 is 100% exercised.
void test_forced_delta0() {
  constexpr uint32_t N = 10;
  pauli::MetalConfig cfg{};
  cfg.gpu_threshold = 0;
  cfg.min_hash_bits = 4;  // P = 16 buckets; dim(ker H) = 16 -> easy to find nonzero G with h(G) == 0.
  const auto f2 = pauli::F2Hash::random(N, 4, cfg.hash_seed);

  // Find a non-identity Pauli generator G with f2.hash(G) == 0.
  pauli::Pauli64 g_ker{};
  bool found = false;
  for (uint32_t q0 = 0; q0 < N && !found; ++q0) {
    for (uint32_t q1 = q0 + 1; q1 < N && !found; ++q1) {
      for (uint8_t p0 = 1; p0 <= 3 && !found; ++p0) {
        for (uint8_t p1 = 1; p1 <= 3 && !found; ++p1) {
          auto cand = make_2q<1>(q0, static_cast<pauli::SinglePauli>(p0),
                                 q1, static_cast<pauli::SinglePauli>(p1));
          if (f2.hash(cand) == 0u) {
            g_ker = cand;
            found = true;
          }
        }
      }
    }
  }
  CHECK(found);

  pauli::Circuit<1> c(N);
  // Add non-commuting rotations around g_ker + g_ker itself multiple times!
  c.add_rotation(pauli::Pauli64::single(0, pauli::SinglePauli::X), 0.31, 0);
  c.add_rotation(g_ker, 0.47, 1);
  c.add_rotation(make_2q<1>(0, pauli::SinglePauli::Z, 1, pauli::SinglePauli::Z), -0.29, 2);
  c.add_rotation(g_ker, -0.53, 3);

  pauli::PauliSum<1, float> obs;
  for (uint32_t q = 0; q < N; ++q) {
    obs.add_term(pauli::Pauli64::single(q, pauli::SinglePauli::Z), 0.1f);
    obs.add_term(pauli::Pauli64::single(q, pauli::SinglePauli::Y), 0.05f);
  }

  const auto cpu = pauli::propagate(obs, c, pauli::TruncationConfig::exact(), pauli::InitialState::Plus);
  const auto gpu = pauli::propagate_metal(obs, c, pauli::TruncationConfig::exact(), pauli::InitialState::Plus, cfg);
  CHECK(gpu.stats.delta0_gates >= 2u);
  CHECK(std::abs(gpu.expectation - cpu.expectation) < 1e-5);
  verify_same_observable(cpu.observable, gpu.observable, 1e-5f);

  // Also test Checkpointed AD through delta == 0 gates!
  const auto cpu_g = pauli::propagate_with_grad(
      obs, c, pauli::TruncationConfig::exact(), pauli::InitialState::Plus, pauli::GradMode::Checkpointed, 2);
  const auto gpu_g = pauli::propagate_with_grad_metal(
      obs, c, pauli::TruncationConfig::exact(), pauli::InitialState::Plus, 2, cfg);
  CHECK(gpu_g.grad_gates.size() == cpu_g.grad_gates.size());
  for (std::size_t i = 0; i < cpu_g.grad_gates.size(); ++i) {
    CHECK(std::abs(gpu_g.grad_gates[i] - cpu_g.grad_gates[i]) < 1e-4);
  }
}

// Explicit Tier-1 bucket_split (P -> 2P) trigger test.
void test_tier1_bucket_split() {
  constexpr uint32_t N = 16;
  pauli::Circuit<1> c(N);
  // 2 layers of non-integrable mixed-field Ising + CD on 16q grows front well past 16 * 192 = 3,072!
  for (int layer = 0; layer < 2; ++layer) {
    for (uint32_t i = 0; i < N; ++i) {
      c.add_rotation(pauli::Pauli64::single(i, pauli::SinglePauli::X), -0.35);
      c.add_rotation(pauli::Pauli64::single(i, pauli::SinglePauli::Z), 0.28);
    }
    for (uint32_t i = 0; i < N; ++i) {
      const uint32_t j = (i + 1u) % N;
      c.add_rotation(make_2q<1>(i, pauli::SinglePauli::Z, j, pauli::SinglePauli::Z), -0.35);
      c.add_rotation(make_2q<1>(i, pauli::SinglePauli::Y, j, pauli::SinglePauli::Z), -0.35);
    }
  }
  pauli::PauliSum<1, float> obs;
  for (uint32_t i = 0; i < N; ++i) {
    obs.add_term(make_2q<1>(i, pauli::SinglePauli::Z, (i + 1u) % N, pauli::SinglePauli::Z), 1.0f);
  }

  pauli::TruncationConfig trunc;
  trunc.max_weight = 6;
  trunc.min_abs_coeff = 5e-4;

  pauli::MetalConfig cfg{};
  cfg.gpu_threshold = 0;
  cfg.min_hash_bits = 4;  // Start at P = 16 -> guaranteed Tier-1 splits!

  const auto cpu = pauli::propagate(obs, c, trunc, pauli::InitialState::Plus);
  const auto gpu = pauli::propagate_metal(obs, c, trunc, pauli::InitialState::Plus, cfg);
  CHECK(gpu.stats.peak_terms > 3072u);
  CHECK(gpu.stats.bucket_splits >= 1u);
  CHECK(gpu.stats.peak_buckets >= 32u);
  CHECK(std::abs(gpu.expectation - cpu.expectation) < 1e-3);
  verify_same_observable(cpu.observable, gpu.observable, 1e-4f);
}

// Explicit Tier-2 CPU UMA overflow fallback trigger test.
void test_tier2_cpu_fallback() {
  constexpr uint32_t N = 4;
  pauli::Circuit<1> c(N);
  for (uint32_t i = 0; i < N; ++i) {
    const uint32_t j = (i + 1u) % N;
    c.add_rotation(pauli::Pauli64::single(i, pauli::SinglePauli::X), -0.2, 0);
    c.add_rotation(make_2q<1>(i, pauli::SinglePauli::Z, j, pauli::SinglePauli::Z), -0.2, 1);
    c.add_rotation(make_2q<1>(i, pauli::SinglePauli::Y, j, pauli::SinglePauli::Z), -0.3, 2);
  }
  pauli::PauliSum<1, float> obs;
  for (uint32_t i = 0; i < N; ++i) {
    obs.add_term(make_2q<1>(i, pauli::SinglePauli::Z, (i + 1u) % N, pauli::SinglePauli::Z), 1.0f);
  }

  pauli::MetalConfig cfg{};
  cfg.gpu_threshold = 0;
  cfg.min_hash_bits = 4;      // P = 16, avg load < 32 so Tier-1 won't split,
  cfg.max_tg_pair_cap = 4;    // Tiny C_tg forces overflowing pairs to Tier-2 CPU UMA fallback!

  const auto cpu = pauli::propagate(obs, c, pauli::TruncationConfig::exact(), pauli::InitialState::Plus);
  const auto gpu = pauli::propagate_metal(obs, c, pauli::TruncationConfig::exact(), pauli::InitialState::Plus, cfg);
  CHECK(gpu.stats.cpu_fallback_pairs >= 1u);
  CHECK(std::abs(gpu.expectation - cpu.expectation) < 1e-5);
  verify_same_observable(cpu.observable, gpu.observable, 1e-5f);

  // Also test Tier-2 fallback during Checkpointed AD!
  const auto cpu_g = pauli::propagate_with_grad(
      obs, c, pauli::TruncationConfig::exact(), pauli::InitialState::Plus, pauli::GradMode::Checkpointed, 4);
  const auto gpu_g = pauli::propagate_with_grad_metal(
      obs, c, pauli::TruncationConfig::exact(), pauli::InitialState::Plus, 4, cfg);
  CHECK(gpu_g.stats.cpu_fallback_pairs >= 1u);
  for (std::size_t i = 0; i < cpu_g.grad_gates.size(); ++i) {
    CHECK(std::abs(gpu_g.grad_gates[i] - cpu_g.grad_gates[i]) < 1e-4);
  }
}

void test_gpu_ad_and_guards() {
  constexpr uint32_t N = 4;
  pauli::Circuit<1> c(N);
  c.add_clifford(pauli::CliffordType::H, 0);
  c.add_clifford(pauli::CliffordType::CZ, 0, 1);
  for (uint32_t i = 0; i < N; ++i) {
    const uint32_t j = (i + 1u) % N;
    c.add_rotation(pauli::Pauli64::single(i, pauli::SinglePauli::X), -0.21, 0);
    c.add_rotation(make_2q<1>(i, pauli::SinglePauli::Z, j, pauli::SinglePauli::Z), -0.19, 1);
    c.add_rotation(make_2q<1>(i, pauli::SinglePauli::Y, j, pauli::SinglePauli::Z), -0.15, 2);
    c.add_rotation(make_2q<1>(i, pauli::SinglePauli::Z, j, pauli::SinglePauli::Y), -0.15, 2);
    c.add_noise_2q(i, j, 0.02);
  }
  pauli::PauliSum<1, float> obs;
  for (uint32_t i = 0; i < N; ++i) {
    obs.add_term(make_2q<1>(i, pauli::SinglePauli::Z, (i + 1u) % N, pauli::SinglePauli::Z), 1.0f);
  }

  pauli::TruncationConfig trunc;
  trunc.max_weight = 3;
  trunc.min_abs_coeff = 1e-3;
  pauli::MetalConfig cfg{};
  cfg.gpu_threshold = 0;

  const auto cpu_g = pauli::propagate_with_grad(
      obs, c, trunc, pauli::InitialState::Plus, pauli::GradMode::Checkpointed, 5);
  const auto gpu_g = pauli::propagate_with_grad_metal(
      obs, c, trunc, pauli::InitialState::Plus, 5, cfg);
  CHECK(std::abs(gpu_g.expectation - cpu_g.expectation) < 1e-4);
  CHECK(gpu_g.grad_gates.size() == cpu_g.grad_gates.size());
  for (std::size_t i = 0; i < cpu_g.grad_gates.size(); ++i) {
    CHECK(std::abs(gpu_g.grad_gates[i] - cpu_g.grad_gates[i]) < 1e-4);
  }
  for (std::size_t p = 0; p < cpu_g.grad_params.size(); ++p) {
    CHECK(std::abs(gpu_g.grad_params[p] - cpu_g.grad_params[p]) < 1e-4);
  }

  // Verify #37 zero-angle & max_freq/max_sins guards fail loudly on Metal too.
  pauli::Circuit<1> c0(2);
  c0.add_rotation(pauli::Pauli64::single(0, pauli::SinglePauli::X), 0.0);
  pauli::PauliSum<1, float> oy;
  oy.add_term(pauli::Pauli64::single(0, pauli::SinglePauli::Y), 1.0f);
  bool threw_zero = false;
  try {
    (void)pauli::propagate_with_grad_metal(oy, c0, pauli::TruncationConfig::exact(), pauli::InitialState::Zero, 0, cfg);
  } catch (const std::invalid_argument&) {
    threw_zero = true;
  }
  CHECK(threw_zero);

  pauli::TruncationConfig bad_freq;
  bad_freq.max_freq = 2;
  bool threw_freq = false;
  try {
    (void)pauli::propagate_metal(oy, c0, bad_freq, pauli::InitialState::Zero, cfg);
  } catch (const std::invalid_argument&) {
    threw_freq = true;
  }
  CHECK(threw_freq);
}

void test_156q_multistep_parity() {
  constexpr uint32_t N = 156;
  pauli::Circuit<4> c(N);
  for (int step = 0; step < 2; ++step) {
    for (uint32_t i = 0; i < N; ++i) {
      c.add_rotation(pauli::Pauli256::single(i, pauli::SinglePauli::X), -0.05, step * 3 + 0);
    }
    for (uint32_t i = 0; i + 1 < N; ++i) {
      c.add_rotation(make_2q<4>(i, pauli::SinglePauli::Z, i + 1u, pauli::SinglePauli::Z), -0.05, step * 3 + 1);
      c.add_rotation(make_2q<4>(i, pauli::SinglePauli::Y, i + 1u, pauli::SinglePauli::Z), -0.20, step * 3 + 2);
      c.add_rotation(make_2q<4>(i, pauli::SinglePauli::Z, i + 1u, pauli::SinglePauli::Y), -0.20, step * 3 + 2);
      c.add_noise_2q(i, i + 1u, 0.01);
    }
  }
  pauli::PauliSum<4, float> obs;
  for (uint32_t i = 0; i + 1 < N; ++i) {
    obs.add_term(make_2q<4>(i, pauli::SinglePauli::Z, i + 1u, pauli::SinglePauli::Z), 1.0f);
  }

  pauli::TruncationConfig trunc;
  trunc.max_weight = 4;
  trunc.min_abs_coeff = 1e-3;
  pauli::MetalConfig cfg{};
  cfg.gpu_threshold = 0;

  const auto cpu = pauli::propagate(obs, c, trunc, pauli::InitialState::Plus);
  const auto gpu = pauli::propagate_metal(obs, c, trunc, pauli::InitialState::Plus, cfg);
  const double ndef_cpu = 0.5 - cpu.expectation / (2.0 * (N - 1));
  const double ndef_gpu = 0.5 - gpu.expectation / (2.0 * (N - 1));
  CHECK(std::abs(ndef_gpu - ndef_cpu) < 1e-5);
  CHECK(gpu.stats.gpu_gates == c.gates.size());

  // Also verify Checkpointed AD on 156q W=4!
  const auto cpu_g = pauli::propagate_with_grad(
      obs, c, trunc, pauli::InitialState::Plus, pauli::GradMode::Checkpointed, 200);
  const auto gpu_g = pauli::propagate_with_grad_metal(
      obs, c, trunc, pauli::InitialState::Plus, 200, cfg);
  CHECK(gpu_g.grad_params.size() == cpu_g.grad_params.size());
  for (std::size_t p = 0; p < cpu_g.grad_params.size(); ++p) {
    const double d_cpu = -cpu_g.grad_params[p] / (2.0 * (N - 1));
    const double d_gpu = -gpu_g.grad_params[p] / (2.0 * (N - 1));
    CHECK(std::abs(d_gpu - d_cpu) < 1e-4);
  }
}

// Regression tests for #48 P2 fixes: max_tg_pair_cap clamp, noise max_weight parity, exact GPU telemetry.
void test_p2_hardening_and_telemetry() {
  // 1. Noise-only circuit with initial observable exceeding max_weight: Z0Z1 with max_weight=1 + Noise1QDepol -> 0.0.
  {
    pauli::Circuit<1> c(2);
    c.add_noise_1q(0, 0.05);
    pauli::PauliSum<1, float> obs;
    obs.add_term(make_2q<1>(0, pauli::SinglePauli::Z, 1, pauli::SinglePauli::Z), 1.0f);
    pauli::TruncationConfig trunc;
    trunc.max_weight = 1;
    pauli::MetalConfig cfg{};
    cfg.gpu_threshold = 0;
    cfg.max_tg_pair_cap = 4096;  // Must safely clamp to <= 992 without TG overrun!

    const auto cpu = pauli::propagate(obs, c, trunc, pauli::InitialState::Zero);
    const auto gpu = pauli::propagate_metal(obs, c, trunc, pauli::InitialState::Zero, cfg);
    CHECK(cpu.expectation == 0.0);
    CHECK(gpu.expectation == 0.0);
    CHECK(gpu.observable.empty());
    CHECK(gpu.stats.num_dropped_terms == 1u);
    CHECK(cpu.stats.num_dropped_terms == 1u);
    CHECK(gpu.stats.total_input_terms == 1u);
    CHECK(gpu.stats.total_output_terms == 0u);
    CHECK(std::abs(gpu.stats.truncated_l2_norm - cpu.stats.truncated_l2_norm) < 1e-5);
  }

  // 2. Exact GPU telemetry counter parity on small forced-GPU circuit (in_terms, out_terms, num_dropped_terms).
  {
    pauli::Circuit<1> c(3);
    // Gate 0: R_X0 (rotates Z0 -> Z0, Y0)
    // Gate 1: R_{Y0 Z1} (rotates Z0 -> Z0, X0 Z1 [weight 2])
    // Gate 2: Noise2QDepol(0, 1, 0.05)
    c.add_rotation(pauli::Pauli64::single(0, pauli::SinglePauli::X), 0.4);
    c.add_rotation(make_2q<1>(0, pauli::SinglePauli::Y, 1, pauli::SinglePauli::Z), 0.35);
    c.add_noise_2q(0, 1, 0.05);

    pauli::PauliSum<1, float> obs;
    obs.add_term(pauli::Pauli64::single(0, pauli::SinglePauli::Z), 1.0f);

    // Exact (no drops):
    // Reverse order:
    //   G2 (Noise2Q): in=1 (Z0) -> out=1 (Z0)
    //   G1 (R_{Y0Z1}): in=1 (Z0) -> out=2 (Z0, X0Z1)
    //   G0 (R_X0): in=2 (Z0, X0Z1) -> out=3 (Z0, Y0, X0Z1)
    // Exact totals: total_input_terms = 1+1+2 = 4, total_output_terms = 1+2+3 = 6, dropped = 0.
    pauli::MetalConfig cfg{};
    cfg.gpu_threshold = 0;
    const auto g_exact = pauli::propagate_metal(
        obs, c, pauli::TruncationConfig::exact(), pauli::InitialState::Zero, cfg);
    CHECK(g_exact.stats.total_input_terms == 4u);
    CHECK(g_exact.stats.total_output_terms == 6u);
    CHECK(g_exact.stats.num_dropped_terms == 0u);

    // With max_weight=1:
    //   G2 (Noise2Q): in=1 -> out=1 (Z0)
    //   G1 (R_{Y0Z1}): in=1 -> drops X0Z1 (w=2, drop=1), out=1 (Z0)
    //   G0 (R_X0): in=1 -> out=2 (Z0, Y0)
    // Exact totals: in = 1+1+1 = 3, out = 1+1+2 = 4, dropped = 1.
    pauli::TruncationConfig tw1;
    tw1.max_weight = 1;
    const auto c_w1 = pauli::propagate(obs, c, tw1, pauli::InitialState::Zero);
    const auto g_w1 = pauli::propagate_metal(obs, c, tw1, pauli::InitialState::Zero, cfg);
    CHECK(g_w1.stats.total_input_terms == 3u);
    CHECK(g_w1.stats.total_output_terms == 4u);
    CHECK(g_w1.stats.num_dropped_terms == 1u);
    CHECK(g_w1.stats.num_dropped_terms == c_w1.stats.num_dropped_terms);
    CHECK(std::abs(g_w1.expectation - c_w1.expectation) < 1e-5);
  }
}

// Regression tests for exact-zero cancellation preservation in untruncated Metal Checkpointed AD.
void test_ad_exact_zero_cancellation() {
  const double pi4 = std::acos(-1.0) / 4.0;
  const double neg_sqrt2 = -std::sqrt(2.0);

  // 1. 1Q O = Y + Z, |0>, R_X(pi/4), forced GPU (gpu_threshold=0): c_Z == 0.0f, grad == -sqrt(2).
  {
    pauli::PauliSum<1, float> obs;
    obs.add_term(pauli::Pauli64::single(0, pauli::SinglePauli::Y), 1.0f);
    obs.add_term(pauli::Pauli64::single(0, pauli::SinglePauli::Z), 1.0f);
    pauli::Circuit<1> c(1);
    c.add_rotation(pauli::Pauli64::single(0, pauli::SinglePauli::X), pi4, 0);

    pauli::MetalConfig cfg{};
    cfg.gpu_threshold = 0;
    const auto g_gpu = pauli::propagate_with_grad_metal(
        obs, c, pauli::TruncationConfig::exact(), pauli::InitialState::Zero, 0, cfg);
    CHECK(g_gpu.stats.gpu_gates == 1u);
    CHECK(std::abs(g_gpu.expectation) < 1e-6);
    CHECK(std::abs(g_gpu.grad_gates[0] - neg_sqrt2) < 1e-5);
  }

  // 2. 14Q 8,192-term repro (O = Y_0 + Z_0 + 8190 commuting X strings, default gpu_threshold=8192).
  {
    pauli::PauliSum<1, float> obs;
    obs.reserve(8192);
    obs.add_term(pauli::Pauli64::single(0, pauli::SinglePauli::Y), 1.0f);
    obs.add_term(pauli::Pauli64::single(0, pauli::SinglePauli::Z), 1.0f);
    for (uint32_t mask = 1u; mask < 8191u; ++mask) {
      pauli::Pauli64 w{};
      w.x[0] = static_cast<uint64_t>(mask) << 1u;
      obs.add_term(w, 1.0f);
    }
    CHECK(obs.size() == 8192u);
    pauli::Circuit<1> c(14);
    c.add_rotation(pauli::Pauli64::single(0, pauli::SinglePauli::X), pi4, 0);

    pauli::MetalConfig cfg{};  // Default gpu_threshold = 8192!
    const auto g_gpu = pauli::propagate_with_grad_metal(
        obs, c, pauli::TruncationConfig::exact(), pauli::InitialState::Zero, 0, cfg);
    CHECK(g_gpu.stats.gpu_gates == 1u);
    CHECK(std::abs(g_gpu.expectation) < 1e-5);
    CHECK(std::abs(g_gpu.grad_gates[0] - neg_sqrt2) < 1e-4);
  }

  // 3. Multi-gate mid-circuit cancellation: O = 0.6 Y + 0.8 Z, gate0=R_Y(0.37), gate1=R_X(atan2(0.8, 0.6)).
  //    Also verify across checkpoint boundary (stride=1) and single segment (stride=2).
  {
    pauli::PauliSum<1, float> obs;
    obs.add_term(pauli::Pauli64::single(0, pauli::SinglePauli::Y), 0.6f);
    obs.add_term(pauli::Pauli64::single(0, pauli::SinglePauli::Z), 0.8f);
    pauli::Circuit<1> c(1);
    c.add_rotation(pauli::Pauli64::single(0, pauli::SinglePauli::Y), 0.37, 0);
    c.add_rotation(pauli::Pauli64::single(0, pauli::SinglePauli::X), std::atan2(0.8, 0.6), 1);

    pauli::MetalConfig cfg{};
    cfg.gpu_threshold = 0;
    for (std::size_t stride : {std::size_t{1}, std::size_t{2}}) {
      const auto g_gpu = pauli::propagate_with_grad_metal(
          obs, c, pauli::TruncationConfig::exact(), pauli::InitialState::Zero, stride, cfg);
      CHECK(std::abs(g_gpu.expectation) < 1e-6);
      CHECK(std::abs(g_gpu.grad_gates[0]) < 1e-5);
      CHECK(std::abs(g_gpu.grad_gates[1] + std::cos(0.37)) < 1e-5);
    }
  }
}

// Regression test for memory-budgeted adaptive GPU AD checkpoint sub-windowing.
void test_ad_memory_budgeted_window() {
  // Case 1: W=4 (N=130), 28-gate mixed Clifford+Noise+Rotation circuit with stride=28.
  // At W=4, min pool_cap=4096 -> ~295 KiB/arena; ad_memory_budget_mb=1 caps win_cap=2 (14 sub-windows).
  {
    constexpr uint32_t N = 130;
    pauli::Circuit<4> c(N);
    for (uint32_t i = 0; i < 6; ++i) {
      c.add_clifford(pauli::CliffordType::H, i);
      c.add_rotation(pauli::Pauli256::single(i, pauli::SinglePauli::X), 0.17 + 0.03 * i, 0);
      c.add_rotation(make_2q<4>(i, pauli::SinglePauli::Z, i + 1u, pauli::SinglePauli::Z), -0.23, 1);
      c.add_rotation(make_2q<4>(i, pauli::SinglePauli::Y, i + 1u, pauli::SinglePauli::Z), -0.19, 2);
      c.add_noise_2q(i, i + 1u, 0.015);
    }
    pauli::PauliSum<4, float> obs;
    for (uint32_t i = 0; i < 6; ++i) {
      obs.add_term(make_2q<4>(i, pauli::SinglePauli::Z, i + 1u, pauli::SinglePauli::Z), 1.0f);
    }
    pauli::TruncationConfig trunc;
    trunc.max_weight = 4;
    trunc.min_abs_coeff = 1e-4;

    const auto cpu_g = pauli::propagate_with_grad(
        obs, c, trunc, pauli::InitialState::Plus, pauli::GradMode::Checkpointed, 30);

    pauli::MetalConfig cfg_default{};
    cfg_default.gpu_threshold = 0;
    cfg_default.ad_memory_budget_mb = 2048;
    const auto gpu_default = pauli::propagate_with_grad_metal(
        obs, c, trunc, pauli::InitialState::Plus, 30, cfg_default);

    pauli::MetalConfig cfg_tiny{};
    cfg_tiny.gpu_threshold = 0;
    cfg_tiny.ad_memory_budget_mb = 1;  // Forces win_cap=2 sub-windowing!
    const auto gpu_tiny = pauli::propagate_with_grad_metal(
        obs, c, trunc, pauli::InitialState::Plus, 30, cfg_tiny);

    CHECK(std::abs(gpu_tiny.expectation - cpu_g.expectation) < 1e-5);
    CHECK(std::abs(gpu_tiny.expectation - gpu_default.expectation) < 1e-6);
    CHECK(gpu_tiny.grad_gates.size() == cpu_g.grad_gates.size());
    for (std::size_t i = 0; i < cpu_g.grad_gates.size(); ++i) {
      CHECK(std::abs(gpu_tiny.grad_gates[i] - cpu_g.grad_gates[i]) < 1e-5);
      CHECK(std::abs(gpu_tiny.grad_gates[i] - gpu_default.grad_gates[i]) < 1e-6);
    }
    for (std::size_t p = 0; p < cpu_g.grad_params.size(); ++p) {
      CHECK(std::abs(gpu_tiny.grad_params[p] - cpu_g.grad_params[p]) < 1e-5);
    }
  }

  // Case 2: Large initial front (~10k terms, W=4 -> est_arena_bytes ~1.73 MiB > 1 MiB) forcing win_cap=1!
  {
    constexpr uint32_t N = 130;
    pauli::PauliSum<4, float> obs;
    obs.reserve(10000);
    obs.add_term(make_2q<4>(0, pauli::SinglePauli::Z, 1, pauli::SinglePauli::Z), 1.0f);
    obs.add_term(make_2q<4>(1, pauli::SinglePauli::Z, 2, pauli::SinglePauli::Z), 1.0f);
    for (uint32_t mask = 1u; mask < 9999u; ++mask) {
      pauli::Pauli256 w{};
      w.x[0] = static_cast<uint64_t>(mask) << 4u;  // Commutes with gates on qubits 0..3
      obs.add_term(w, 0.25f);
    }
    pauli::Circuit<4> c(N);
    c.add_rotation(pauli::Pauli256::single(0, pauli::SinglePauli::X), 0.31, 0);
    c.add_rotation(make_2q<4>(0, pauli::SinglePauli::Y, 1, pauli::SinglePauli::Z), -0.27, 1);
    c.add_clifford(pauli::CliffordType::CNOT, 0, 2);
    c.add_rotation(pauli::Pauli256::single(1, pauli::SinglePauli::X), 0.43, 0);
    c.add_noise_2q(1, 2, 0.02);
    c.add_rotation(make_2q<4>(1, pauli::SinglePauli::Z, 2, pauli::SinglePauli::Y), 0.29, 1);

    const auto cpu_g = pauli::propagate_with_grad(
        obs, c, pauli::TruncationConfig::exact(), pauli::InitialState::Plus,
        pauli::GradMode::Checkpointed, 6);

    pauli::MetalConfig cfg_default{};
    cfg_default.ad_memory_budget_mb = 2048;
    const auto gpu_default = pauli::propagate_with_grad_metal(
        obs, c, pauli::TruncationConfig::exact(), pauli::InitialState::Plus, 6, cfg_default);

    pauli::MetalConfig cfg_win1{};
    cfg_win1.ad_memory_budget_mb = 1;  // Forces win_cap=1 (6 single-gate sub-windows)!
    const auto gpu_win1 = pauli::propagate_with_grad_metal(
        obs, c, pauli::TruncationConfig::exact(), pauli::InitialState::Plus, 6, cfg_win1);

    CHECK(std::abs(gpu_win1.expectation - cpu_g.expectation) < 1e-4);
    CHECK(std::abs(gpu_win1.expectation - gpu_default.expectation) < 1e-5);
    for (std::size_t i = 0; i < cpu_g.grad_gates.size(); ++i) {
      CHECK(std::abs(gpu_win1.grad_gates[i] - cpu_g.grad_gates[i]) < 1e-5);
      CHECK(std::abs(gpu_win1.grad_gates[i] - gpu_default.grad_gates[i]) < 1e-6);
    }
  }
}

}  // namespace

int main() {
  if (!pauli::metal_is_available()) {
    std::cout << "SKIPPED: no Metal GPU device available\n";
    return 0;
  }
  std::cout << "Metal device: " << pauli::metal_device_name() << "\n";

  test_width_parity<1>(16, {0, 1, 2, 15});
  test_width_parity<2>(100, {0, 63, 64, 99});
  test_width_parity<4>(156, {0, 64, 128, 155});
  test_forced_delta0();
  test_tier1_bucket_split();
  test_tier2_cpu_fallback();
  test_gpu_ad_and_guards();
  test_156q_multistep_parity();
  test_p2_hardening_and_telemetry();
  test_ad_exact_zero_cancellation();
  test_ad_memory_budgeted_window();

  std::cout << "ALL pauli_metal GPU TESTS PASSED (W=1/2/4 parity, forced delta==0, Tier-1 split, "
               "Tier-2 CPU UMA fallback, GPU Checkpointed AD + guards, 156q W=4 multistep, "
               "P2 clamp/noise-max-weight/exact-telemetry, AD exact-zero cancellation, "
               "AD memory-budgeted window)\n";
  return 0;
}
