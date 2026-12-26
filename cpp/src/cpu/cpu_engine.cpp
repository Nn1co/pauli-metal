#include "pauli/cpu_engine.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace pauli {
namespace {

template <std::size_t W>
[[nodiscard]] inline uint64_t hash_word(const PauliWord<W>& p) noexcept {
  uint64_t h = 0x9e3779b97f4a7c15ULL;
  for (std::size_t w = 0; w < W; ++w) {
    h ^= p.x[w] + 0x9e3779b97f4a7c15ULL + (h << 6u) + (h >> 2u);
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= p.z[w] + 0x94d049bb133111ebULL + (h << 6u) + (h >> 2u);
    h *= 0x94d049bb133111ebULL;
  }
  return h ^ (h >> 31u);
}

[[nodiscard]] inline std::size_t next_pow2_slots(std::size_t n) noexcept {
  const std::size_t target = std::max<std::size_t>(16, (n * 5u) / 2u + 8u);
  return std::bit_ceil(target);
}

// Reusable flat open-addressing lookup table mapping PauliWord<W> -> index in external vector.
template <std::size_t W>
struct FlatLookup {
  std::vector<int32_t> slots;
  std::size_t mask = 0;

  void build(const std::vector<PauliWord<W>>& keys) {
    const std::size_t cap = next_pow2_slots(keys.size());
    slots.assign(cap, -1);
    mask = cap - 1u;
    for (std::size_t i = 0; i < keys.size(); ++i) {
      std::size_t s = static_cast<std::size_t>(hash_word(keys[i])) & mask;
      while (slots[s] != -1) {
        s = (s + 1u) & mask;
      }
      slots[s] = static_cast<int32_t>(i);
    }
  }

  [[nodiscard]] int32_t find(const PauliWord<W>& key,
                             const std::vector<PauliWord<W>>& keys) const noexcept {
    if (slots.empty()) {
      return -1;
    }
    std::size_t s = static_cast<std::size_t>(hash_word(key)) & mask;
    while (true) {
      const int32_t idx = slots[s];
      if (idx == -1) {
        return -1;
      }
      if (keys[static_cast<std::size_t>(idx)] == key) {
        return idx;
      }
      s = (s + 1u) & mask;
    }
  }
};

struct InternalStats {
  std::size_t peak_terms = 0;
  std::size_t num_dropped_terms = 0;
  double truncated_l2_sq = 0.0;

  void record_drop(double c) noexcept {
    if (c != 0.0) {
      ++num_dropped_terms;
      truncated_l2_sq += c * c;
    }
  }

  void update_peak(std::size_t n) noexcept {
    if (n > peak_terms) {
      peak_terms = n;
    }
  }

  [[nodiscard]] PropagationStats finalize(std::size_t final_terms) const noexcept {
    return PropagationStats{
        peak_terms,
        final_terms,
        num_dropped_terms,
        std::sqrt(truncated_l2_sq),
    };
  }
};

template <std::size_t W, typename Scalar>
void apply_max_terms(std::vector<PauliWord<W>>& words,
                     std::vector<Scalar>& coeffs,
                     uint64_t max_terms,
                     InternalStats& stats) {
  if (max_terms == 0 || words.size() <= static_cast<std::size_t>(max_terms)) {
    return;
  }
  const std::size_t n = words.size();
  const std::size_t keep = static_cast<std::size_t>(max_terms);
  std::vector<std::size_t> order(n);
  std::iota(order.begin(), order.end(), 0);
  auto cmp = [&](std::size_t a, std::size_t b) {
    const Scalar ca = std::abs(coeffs[a]);
    const Scalar cb = std::abs(coeffs[b]);
    if (ca != cb) {
      return ca > cb;
    }
    return words[a] < words[b];
  };
  std::nth_element(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(keep), order.end(), cmp);

  for (std::size_t i = keep; i < n; ++i) {
    stats.record_drop(static_cast<double>(coeffs[order[i]]));
  }
  std::vector<PauliWord<W>> kept_w;
  std::vector<Scalar> kept_c;
  kept_w.reserve(keep);
  kept_c.reserve(keep);
  for (std::size_t i = 0; i < keep; ++i) {
    const std::size_t idx = order[i];
    kept_w.push_back(words[idx]);
    kept_c.push_back(coeffs[idx]);
  }
  words = std::move(kept_w);
  coeffs = std::move(kept_c);
}

template <std::size_t W, typename Scalar>
inline bool keep_term(const PauliWord<W>& w,
                      Scalar c,
                      const TruncationConfig& trunc,
                      InternalStats& stats,
                      bool preserve_zeros = false) noexcept {
  if (!preserve_zeros && c == Scalar{0}) {
    return false;
  }
  if (trunc.max_weight > 0 && w.weight() > trunc.max_weight) {
    stats.record_drop(static_cast<double>(c));
    return false;
  }
  if (trunc.min_abs_coeff > 0.0 && std::abs(static_cast<double>(c)) < trunc.min_abs_coeff) {
    stats.record_drop(static_cast<double>(c));
    return false;
  }
  return true;
}

template <std::size_t W, typename Scalar>
struct RotationScratch {
  std::vector<PauliWord<W>> pair_keys;
  std::vector<Scalar> pair_lo;
  std::vector<Scalar> pair_hi;
  std::vector<int32_t> slots;

  void reset_for(std::size_t n_in) {
    pair_keys.clear();
    pair_lo.clear();
    pair_hi.clear();
    const std::size_t cap = next_pow2_slots(n_in);
    slots.assign(cap, -1);
  }
};

// Applies a single gate in Heisenberg order (post = T(G(pre))).
template <std::size_t W, typename Scalar>
void apply_gate_step(const std::vector<PauliWord<W>>& in_w,
                     const std::vector<Scalar>& in_c,
                     const Gate<W>& gate,
                     const TruncationConfig& trunc,
                     std::vector<PauliWord<W>>& out_w,
                     std::vector<Scalar>& out_c,
                     RotationScratch<W, Scalar>& scratch,
                     InternalStats& stats,
                     bool preserve_zeros = false) {
  out_w.clear();
  out_c.clear();

  if (const auto* cg = std::get_if<CliffordGate>(&gate)) {
    out_w.reserve(in_w.size());
    out_c.reserve(in_c.size());
    for (std::size_t i = 0; i < in_w.size(); ++i) {
      PauliWord<W> w = in_w[i];
      const int8_t s = apply_clifford(w, *cg);
      const Scalar c = static_cast<Scalar>(s) * in_c[i];
      if (keep_term(w, c, trunc, stats, preserve_zeros)) {
        out_w.push_back(w);
        out_c.push_back(c);
      }
    }
    apply_max_terms(out_w, out_c, trunc.max_terms, stats);
    stats.update_peak(out_w.size());
    return;
  }

  if (const auto* n1 = std::get_if<Noise1QDepol>(&gate)) {
    out_w.reserve(in_w.size());
    out_c.reserve(in_c.size());
    for (std::size_t i = 0; i < in_w.size(); ++i) {
      const Scalar c = static_cast<Scalar>(static_cast<double>(in_c[i]) * n1->damping(in_w[i]));
      if (keep_term(in_w[i], c, trunc, stats, preserve_zeros)) {
        out_w.push_back(in_w[i]);
        out_c.push_back(c);
      }
    }
    apply_max_terms(out_w, out_c, trunc.max_terms, stats);
    stats.update_peak(out_w.size());
    return;
  }

  if (const auto* n2 = std::get_if<Noise2QDepol>(&gate)) {
    out_w.reserve(in_w.size());
    out_c.reserve(in_c.size());
    for (std::size_t i = 0; i < in_w.size(); ++i) {
      const Scalar c = static_cast<Scalar>(static_cast<double>(in_c[i]) * n2->damping(in_w[i]));
      if (keep_term(in_w[i], c, trunc, stats, preserve_zeros)) {
        out_w.push_back(in_w[i]);
        out_c.push_back(c);
      }
    }
    apply_max_terms(out_w, out_c, trunc.max_terms, stats);
    stats.update_peak(out_w.size());
    return;
  }

  // PauliRotation<W>: commuting terms bypass hash table; anti-commuting pairs map to min(P, P^G).
  const auto& rot = std::get<PauliRotation<W>>(gate);
  const PauliWord<W>& g = rot.generator;
  const double ct = std::cos(rot.theta);
  const double st = std::sin(rot.theta);

  out_w.reserve(in_w.size());
  out_c.reserve(in_c.size());
  scratch.reset_for(in_w.size());
  const std::size_t mask = scratch.slots.size() - 1u;

  for (std::size_t i = 0; i < in_w.size(); ++i) {
    const PauliWord<W>& p = in_w[i];
    const Scalar c = in_c[i];
    if (p.commutes_with(g)) {
      if (keep_term(p, c, trunc, stats, preserve_zeros)) {
        out_w.push_back(p);
        out_c.push_back(c);
      }
      continue;
    }
    const PauliWord<W> q = p ^ g;
    const bool p_is_lo = (p < q);
    const PauliWord<W>& lo = p_is_lo ? p : q;

    std::size_t slot = static_cast<std::size_t>(hash_word(lo)) & mask;
    int32_t idx = -1;
    while (true) {
      const int32_t cur = scratch.slots[slot];
      if (cur == -1) {
        idx = static_cast<int32_t>(scratch.pair_keys.size());
        scratch.slots[slot] = idx;
        scratch.pair_keys.push_back(lo);
        scratch.pair_lo.push_back(p_is_lo ? c : Scalar{0});
        scratch.pair_hi.push_back(p_is_lo ? Scalar{0} : c);
        break;
      }
      if (scratch.pair_keys[static_cast<std::size_t>(cur)] == lo) {
        idx = cur;
        if (p_is_lo) {
          scratch.pair_lo[static_cast<std::size_t>(idx)] += c;
        } else {
          scratch.pair_hi[static_cast<std::size_t>(idx)] += c;
        }
        break;
      }
      slot = (slot + 1u) & mask;
    }
  }

  for (std::size_t k = 0; k < scratch.pair_keys.size(); ++k) {
    const PauliWord<W>& lo = scratch.pair_keys[k];
    const auto br = heisenberg_rotation_branch(g, lo);
    assert(br.sign != 0);
    const double a_lo = static_cast<double>(scratch.pair_lo[k]);
    const double a_hi = static_cast<double>(scratch.pair_hi[k]);
    const double s = static_cast<double>(br.sign);
    const Scalar new_lo = static_cast<Scalar>(ct * a_lo - s * st * a_hi);
    const Scalar new_hi = static_cast<Scalar>(s * st * a_lo + ct * a_hi);
    if (keep_term(lo, new_lo, trunc, stats, preserve_zeros)) {
      out_w.push_back(lo);
      out_c.push_back(new_lo);
    }
    if (keep_term(br.partner, new_hi, trunc, stats, preserve_zeros)) {
      out_w.push_back(br.partner);
      out_c.push_back(new_hi);
    }
  }

  apply_max_terms(out_w, out_c, trunc.max_terms, stats);
  stats.update_peak(out_w.size());
}

[[nodiscard]] constexpr CliffordGate inverse_clifford(const CliffordGate& g) noexcept {
  CliffordGate inv = g;
  if (g.type == CliffordType::S) {
    inv.type = CliffordType::Sdag;
  } else if (g.type == CliffordType::Sdag) {
    inv.type = CliffordType::S;
  }
  return inv;
}

template <std::size_t W, typename Scalar>
void populate_param_grads(const Circuit<W>& circuit, GradResult& res) {
  res.grad_params.assign(circuit.num_params, 0.0);
  std::size_t r = 0;
  for (const auto& gate : circuit.gates) {
    if (const auto* rot = std::get_if<PauliRotation<W>>(&gate)) {
      if (rot->param_index >= 0) {
        res.grad_params[static_cast<std::size_t>(rot->param_index)] += res.grad_gates[r];
      }
      ++r;
    }
  }
}

void validate_truncation(const TruncationConfig& trunc) {
  if (trunc.max_freq > 0 || trunc.max_sins > 0) {
    throw std::invalid_argument("max_freq/max_sins truncation not yet implemented");
  }
}

void validate_ad_angle(double theta, const char* mode_name) {
  const double s = std::abs(std::sin(theta));
  const double c = std::abs(std::cos(theta));
  if (s < 1e-12 || c < 1e-12) {
    throw std::invalid_argument(
        std::string(mode_name) +
        " prohibits differentiated theta near multiples of pi/2 (silent sparse support drop); "
        "warm-start parameterized angles off multiples of pi/2");
  }
}

template <std::size_t W, typename Scalar>
[[nodiscard]] GradResult propagate_with_grad_rewind(const PauliSum<W, Scalar>& obs,
                                                    const Circuit<W>& circuit,
                                                    const TruncationConfig& trunc,
                                                    InitialState init_state) {
  validate_truncation(trunc);
  if (trunc.max_weight > 0 || trunc.min_abs_coeff > 0.0 || trunc.max_terms > 0) {
    throw std::invalid_argument(
        "GradMode::Rewind requires untruncated propagation; use GradMode::Checkpointed");
  }

  std::size_t num_rot = 0;
  std::vector<int32_t> rot_idx(circuit.gates.size(), -1);
  for (std::size_t g = 0; g < circuit.gates.size(); ++g) {
    if (std::holds_alternative<Noise1QDepol>(circuit.gates[g]) ||
        std::holds_alternative<Noise2QDepol>(circuit.gates[g])) {
      throw std::invalid_argument(
          "GradMode::Rewind does not support non-unitary noise; use GradMode::Checkpointed");
    }
    if (const auto* rot = std::get_if<PauliRotation<W>>(&circuit.gates[g])) {
      validate_ad_angle(rot->theta, "GradMode::Rewind");
      rot_idx[g] = static_cast<int32_t>(num_rot++);
    }
  }

  // Pass 1 (Forward Heisenberg: L-1 -> 0), holding only current state.
  std::vector<PauliWord<W>> cur_w = obs.words();
  std::vector<Scalar> cur_c = obs.coeffs();
  std::vector<PauliWord<W>> nxt_w;
  std::vector<Scalar> nxt_c;
  RotationScratch<W, Scalar> scratch;
  InternalStats stats;
  stats.update_peak(cur_w.size());

  const TruncationConfig exact_trunc = TruncationConfig::exact();
  for (std::size_t rev = circuit.gates.size(); rev > 0; --rev) {
    apply_gate_step(cur_w, cur_c, circuit.gates[rev - 1u], exact_trunc, nxt_w, nxt_c, scratch, stats,
                    /*preserve_zeros=*/true);
    cur_w.swap(nxt_w);
    cur_c.swap(nxt_c);
  }

  double expectation = 0.0;
  std::vector<Scalar> cur_adj(cur_w.size(), Scalar{0});
  for (std::size_t i = 0; i < cur_w.size(); ++i) {
    if (cur_w[i].overlap(init_state) != 0) {
      expectation += static_cast<double>(cur_c[i]);
      cur_adj[i] = Scalar{1};
    }
  }

  // Pass 2 (Backward Rewind: 0 -> L-1), evolving paired (a, abar) simultaneously.
  GradResult res;
  res.expectation = expectation;
  res.grad_gates.assign(num_rot, 0.0);
  res.stats = stats.finalize(cur_w.size());

  std::vector<Scalar> nxt_adj;
  std::vector<PauliWord<W>> pair_keys;
  std::vector<Scalar> a_lo_v, a_hi_v, ab_lo_v, ab_hi_v;
  std::vector<int32_t> slots;

  for (std::size_t g = 0; g < circuit.gates.size(); ++g) {
    if (const auto* cg = std::get_if<CliffordGate>(&circuit.gates[g])) {
      const CliffordGate inv = inverse_clifford(*cg);
      for (std::size_t i = 0; i < cur_w.size(); ++i) {
        const Scalar s = static_cast<Scalar>(apply_clifford(cur_w[i], inv));
        cur_c[i] *= s;
        cur_adj[i] *= s;
      }
      continue;
    }

    const auto& rot = std::get<PauliRotation<W>>(circuit.gates[g]);
    const PauliWord<W>& gen = rot.generator;
    const double ct = std::cos(rot.theta);
    const double st = std::sin(rot.theta);

    nxt_w.clear();
    nxt_c.clear();
    nxt_adj.clear();
    nxt_w.reserve(cur_w.size());
    nxt_c.reserve(cur_w.size());
    nxt_adj.reserve(cur_w.size());

    pair_keys.clear();
    a_lo_v.clear();
    a_hi_v.clear();
    ab_lo_v.clear();
    ab_hi_v.clear();
    const std::size_t cap = next_pow2_slots(cur_w.size());
    slots.assign(cap, -1);
    const std::size_t mask = cap - 1u;

    for (std::size_t i = 0; i < cur_w.size(); ++i) {
      const PauliWord<W>& p = cur_w[i];
      if (p.commutes_with(gen)) {
        nxt_w.push_back(p);
        nxt_c.push_back(cur_c[i]);
        nxt_adj.push_back(cur_adj[i]);
        continue;
      }
      const PauliWord<W> q = p ^ gen;
      const bool p_is_lo = (p < q);
      const PauliWord<W>& lo = p_is_lo ? p : q;

      std::size_t slot = static_cast<std::size_t>(hash_word(lo)) & mask;
      while (true) {
        const int32_t cur = slots[slot];
        if (cur == -1) {
          const auto idx = static_cast<int32_t>(pair_keys.size());
          slots[slot] = idx;
          pair_keys.push_back(lo);
          a_lo_v.push_back(p_is_lo ? cur_c[i] : Scalar{0});
          a_hi_v.push_back(p_is_lo ? Scalar{0} : cur_c[i]);
          ab_lo_v.push_back(p_is_lo ? cur_adj[i] : Scalar{0});
          ab_hi_v.push_back(p_is_lo ? Scalar{0} : cur_adj[i]);
          break;
        }
        if (pair_keys[static_cast<std::size_t>(cur)] == lo) {
          const auto u = static_cast<std::size_t>(cur);
          if (p_is_lo) {
            a_lo_v[u] += cur_c[i];
            ab_lo_v[u] += cur_adj[i];
          } else {
            a_hi_v[u] += cur_c[i];
            ab_hi_v[u] += cur_adj[i];
          }
          break;
        }
        slot = (slot + 1u) & mask;
      }
    }

    double grad_acc = 0.0;
    for (std::size_t k = 0; k < pair_keys.size(); ++k) {
      const PauliWord<W>& lo = pair_keys[k];
      const auto br = heisenberg_rotation_branch(gen, lo);
      const double s = static_cast<double>(br.sign);
      const double al = static_cast<double>(a_lo_v[k]);
      const double ah = static_cast<double>(a_hi_v[k]);
      const double bl = static_cast<double>(ab_lo_v[k]);
      const double bh = static_cast<double>(ab_hi_v[k]);

      // Exact derivative: s * (a_lo * abar_hi - a_hi * abar_lo).
      grad_acc += s * (al * bh - ah * bl);

      // Rewind both a and abar by M(-theta) = M(theta)^T.
      const Scalar new_al = static_cast<Scalar>(ct * al + s * st * ah);
      const Scalar new_ah = static_cast<Scalar>(-s * st * al + ct * ah);
      const Scalar new_bl = static_cast<Scalar>(ct * bl + s * st * bh);
      const Scalar new_bh = static_cast<Scalar>(-s * st * bl + ct * bh);

      if (new_al != Scalar{0} || new_bl != Scalar{0}) {
        nxt_w.push_back(lo);
        nxt_c.push_back(new_al);
        nxt_adj.push_back(new_bl);
      }
      if (new_ah != Scalar{0} || new_bh != Scalar{0}) {
        nxt_w.push_back(br.partner);
        nxt_c.push_back(new_ah);
        nxt_adj.push_back(new_bh);
      }
    }

    res.grad_gates[static_cast<std::size_t>(rot_idx[g])] = grad_acc;
    cur_w.swap(nxt_w);
    cur_c.swap(nxt_c);
    cur_adj.swap(nxt_adj);
  }

  populate_param_grads<W, Scalar>(circuit, res);
  return res;
}

template <std::size_t W, typename Scalar>
[[nodiscard]] GradResult propagate_with_grad_checkpointed(const PauliSum<W, Scalar>& obs,
                                                          const Circuit<W>& circuit,
                                                          const TruncationConfig& trunc,
                                                          InitialState init_state,
                                                          std::size_t checkpoint_stride) {
  validate_truncation(trunc);
  const std::size_t L = circuit.gates.size();
  const bool check_only_tagged = (circuit.num_params > 0);
  std::size_t num_rot = 0;
  std::vector<int32_t> rot_idx(L, -1);
  for (std::size_t g = 0; g < L; ++g) {
    if (const auto* rot = std::get_if<PauliRotation<W>>(&circuit.gates[g])) {
      if (!check_only_tagged || rot->param_index >= 0) {
        validate_ad_angle(rot->theta, "GradMode::Checkpointed");
      }
      rot_idx[g] = static_cast<int32_t>(num_rot++);
    }
  }

  GradResult res;
  res.grad_gates.assign(num_rot, 0.0);
  if (L == 0) {
    res.expectation = obs.expectation(init_state);
    res.stats = PropagationStats{obs.size(), obs.size(), 0, 0.0};
    populate_param_grads<W, Scalar>(circuit, res);
    return res;
  }

  const std::size_t stride =
      (checkpoint_stride > 0)
          ? checkpoint_stride
          : std::max<std::size_t>(1u, static_cast<std::size_t>(std::ceil(std::sqrt(static_cast<double>(L)))));

  struct Segment {
    std::size_t lo;
    std::size_t hi;
  };
  std::vector<Segment> segs;
  for (std::size_t lo = 0; lo < L; lo += stride) {
    segs.push_back(Segment{lo, std::min(L, lo + stride)});
  }

  // Preserve exact-zero active terms during untruncated Checkpointed AD so destructive
  // cancellations (e.g. cos(pi/4) - sin(pi/4) == 0) retain terminal & mid-circuit adjoint support.
  const bool preserve_zeros = (trunc.min_abs_coeff == 0.0 && trunc.max_terms == 0);

  // Forward pass (last segment -> first segment), saving checkpoint at each segment's hi boundary.
  std::vector<PauliSum<W, Scalar>> ckpts(segs.size());
  std::vector<PauliWord<W>> cur_w = obs.words();
  std::vector<Scalar> cur_c = obs.coeffs();
  std::vector<PauliWord<W>> nxt_w;
  std::vector<Scalar> nxt_c;
  RotationScratch<W, Scalar> scratch;
  InternalStats stats;
  stats.update_peak(cur_w.size());

  for (std::size_t s_rev = segs.size(); s_rev > 0; --s_rev) {
    const std::size_t s = s_rev - 1u;
    ckpts[s] = PauliSum<W, Scalar>::from_unique(cur_w, cur_c);
    for (std::size_t g = segs[s].hi; g > segs[s].lo; --g) {
      apply_gate_step(cur_w, cur_c, circuit.gates[g - 1u], trunc, nxt_w, nxt_c, scratch, stats, preserve_zeros);
      cur_w.swap(nxt_w);
      cur_c.swap(nxt_c);
    }
  }

  double expectation = 0.0;
  std::vector<Scalar> adj(cur_w.size(), Scalar{0});
  for (std::size_t i = 0; i < cur_w.size(); ++i) {
    if (cur_w[i].overlap(init_state) != 0) {
      expectation += static_cast<double>(cur_c[i]);
      adj[i] = Scalar{1};
    }
  }
  res.expectation = expectation;
  res.stats = stats.finalize(cur_w.size());

  // Backward pass (segment 0 -> last segment): replay segment forward, accumulate exact VJPs.
  FlatLookup<W> post_lookup;
  std::vector<Scalar> next_adj;

  for (std::size_t s = 0; s < segs.size(); ++s) {
    const std::size_t lo = segs[s].lo;
    const std::size_t hi = segs[s].hi;
    const std::size_t seg_len = hi - lo;

    std::vector<std::vector<PauliWord<W>>> seg_w(seg_len + 1u);
    std::vector<std::vector<Scalar>> seg_c(seg_len + 1u);
    seg_w[seg_len] = ckpts[s].words();
    seg_c[seg_len] = ckpts[s].coeffs();
    ckpts[s].clear();

    InternalStats replay_stats;
    for (std::size_t g = hi; g > lo; --g) {
      const std::size_t local = (g - 1u) - lo;
      apply_gate_step(seg_w[local + 1u],
                      seg_c[local + 1u],
                      circuit.gates[g - 1u],
                      trunc,
                      seg_w[local],
                      seg_c[local],
                      scratch,
                      replay_stats,
                      preserve_zeros);
    }
    assert(seg_w[0].size() == adj.size());

    for (std::size_t local = 0; local < seg_len; ++local) {
      const std::size_t g = lo + local;
      const auto& post_w = seg_w[local];
      const auto& pre_w = seg_w[local + 1u];
      const auto& pre_c = seg_c[local + 1u];
      next_adj.assign(pre_w.size(), Scalar{0});

      const auto& gate = circuit.gates[g];
      if (const auto* n1 = std::get_if<Noise1QDepol>(&gate)) {
        post_lookup.build(post_w);
        for (std::size_t i = 0; i < pre_w.size(); ++i) {
          const int32_t j = post_lookup.find(pre_w[i], post_w);
          if (j != -1) {
            next_adj[i] = static_cast<Scalar>(
                static_cast<double>(adj[static_cast<std::size_t>(j)]) * n1->damping(pre_w[i]));
          }
        }
      } else if (const auto* n2 = std::get_if<Noise2QDepol>(&gate)) {
        post_lookup.build(post_w);
        for (std::size_t i = 0; i < pre_w.size(); ++i) {
          const int32_t j = post_lookup.find(pre_w[i], post_w);
          if (j != -1) {
            next_adj[i] = static_cast<Scalar>(
                static_cast<double>(adj[static_cast<std::size_t>(j)]) * n2->damping(pre_w[i]));
          }
        }
      } else if (const auto* cg = std::get_if<CliffordGate>(&gate)) {
        post_lookup.build(post_w);
        for (std::size_t i = 0; i < pre_w.size(); ++i) {
          PauliWord<W> w = pre_w[i];
          const int8_t sign = apply_clifford(w, *cg);
          const int32_t j = post_lookup.find(w, post_w);
          if (j != -1) {
            next_adj[i] = static_cast<Scalar>(sign) * adj[static_cast<std::size_t>(j)];
          }
        }
      } else {
        const auto& rot = std::get<PauliRotation<W>>(gate);
        const PauliWord<W>& gen = rot.generator;
        const double ct = std::cos(rot.theta);
        const double st = std::sin(rot.theta);
        post_lookup.build(post_w);

        double grad_acc = 0.0;
        for (std::size_t i = 0; i < pre_w.size(); ++i) {
          const PauliWord<W>& p = pre_w[i];
          const auto br = heisenberg_rotation_branch(gen, p);
          if (br.sign == 0) {
            const int32_t jp = post_lookup.find(p, post_w);
            if (jp != -1) {
              next_adj[i] = adj[static_cast<std::size_t>(jp)];
            }
          } else {
            const int32_t jp = post_lookup.find(p, post_w);
            const int32_t jq = post_lookup.find(br.partner, post_w);
            const double abar_p = (jp != -1) ? static_cast<double>(adj[static_cast<std::size_t>(jp)]) : 0.0;
            const double abar_q = (jq != -1) ? static_cast<double>(adj[static_cast<std::size_t>(jq)]) : 0.0;
            const double s = static_cast<double>(br.sign);
            next_adj[i] = static_cast<Scalar>(ct * abar_p + s * st * abar_q);
            grad_acc += static_cast<double>(pre_c[i]) * (-st * abar_p + s * ct * abar_q);
          }
        }
        res.grad_gates[static_cast<std::size_t>(rot_idx[g])] = grad_acc;
      }

      adj.swap(next_adj);
    }
  }

  populate_param_grads<W, Scalar>(circuit, res);
  return res;
}

}  // namespace

template <std::size_t W, typename Scalar>
void PauliSum<W, Scalar>::ensure_index_capacity(std::size_t min_elements) {
  if (!slot_table_.empty() && min_elements * 5u <= slot_table_.size() * 3u) {
    return;
  }
  const std::size_t cap = next_pow2_slots(std::max(min_elements, words_.size()));
  slot_table_.assign(cap, -1);
  const std::size_t mask = cap - 1u;
  for (std::size_t i = 0; i < words_.size(); ++i) {
    std::size_t s = static_cast<std::size_t>(hash_word(words_[i])) & mask;
    while (slot_table_[s] != -1) {
      s = (s + 1u) & mask;
    }
    slot_table_[s] = static_cast<int32_t>(i);
  }
}

template <std::size_t W, typename Scalar>
void PauliSum<W, Scalar>::add_term(const PauliWord<W>& word, Scalar coeff) {
  if (coeff == Scalar{0}) {
    return;
  }
  ensure_index_capacity(words_.size() + 1u);
  const std::size_t mask = slot_table_.size() - 1u;
  std::size_t s = static_cast<std::size_t>(hash_word(word)) & mask;
  while (true) {
    const int32_t idx = slot_table_[s];
    if (idx == -1) {
      slot_table_[s] = static_cast<int32_t>(words_.size());
      words_.push_back(word);
      coeffs_.push_back(coeff);
      return;
    }
    if (words_[static_cast<std::size_t>(idx)] == word) {
      coeffs_[static_cast<std::size_t>(idx)] += coeff;
      return;
    }
    s = (s + 1u) & mask;
  }
}

template <std::size_t W, typename Scalar>
void PauliSum<W, Scalar>::canonicalize() {
  std::vector<std::size_t> order;
  order.reserve(words_.size());
  for (std::size_t i = 0; i < words_.size(); ++i) {
    if (coeffs_[i] != Scalar{0}) {
      order.push_back(i);
    }
  }
  std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return words_[a] < words_[b];
  });
  std::vector<PauliWord<W>> sw;
  std::vector<Scalar> sc;
  sw.reserve(order.size());
  sc.reserve(order.size());
  for (std::size_t idx : order) {
    sw.push_back(words_[idx]);
    sc.push_back(coeffs_[idx]);
  }
  words_ = std::move(sw);
  coeffs_ = std::move(sc);
  slot_table_.clear();
}

template <std::size_t W, typename Scalar>
CpuPrefixResult<W, Scalar> propagate_cpu_prefix(const PauliSum<W, Scalar>& obs,
                                                const Circuit<W>& circuit,
                                                const TruncationConfig& trunc,
                                                std::size_t stop_threshold,
                                                bool preserve_zeros) {
  validate_truncation(trunc);
  std::vector<PauliWord<W>> cur_w = obs.words();
  std::vector<Scalar> cur_c = obs.coeffs();
  std::vector<PauliWord<W>> nxt_w;
  std::vector<Scalar> nxt_c;
  RotationScratch<W, Scalar> scratch;
  InternalStats stats;
  stats.update_peak(cur_w.size());

  std::size_t rev = circuit.gates.size();
  while (rev > 0 && cur_w.size() < stop_threshold && !cur_w.empty()) {
    apply_gate_step(cur_w, cur_c, circuit.gates[rev - 1u], trunc, nxt_w, nxt_c, scratch, stats, preserve_zeros);
    cur_w.swap(nxt_w);
    cur_c.swap(nxt_c);
    --rev;
  }

  auto out_obs = PauliSum<W, Scalar>::from_unique(std::move(cur_w), std::move(cur_c));
  const auto final_stats = stats.finalize(out_obs.size());
  return CpuPrefixResult<W, Scalar>{rev, std::move(out_obs), final_stats};
}

template <std::size_t W, typename Scalar>
PropagateResult<W, Scalar> propagate(const PauliSum<W, Scalar>& obs,
                                     const Circuit<W>& circuit,
                                     const TruncationConfig& trunc,
                                     InitialState init_state) {
  validate_truncation(trunc);
  std::vector<PauliWord<W>> cur_w = obs.words();
  std::vector<Scalar> cur_c = obs.coeffs();
  std::vector<PauliWord<W>> nxt_w;
  std::vector<Scalar> nxt_c;
  RotationScratch<W, Scalar> scratch;
  InternalStats stats;
  stats.update_peak(cur_w.size());

  for (std::size_t rev = circuit.gates.size(); rev > 0; --rev) {
    apply_gate_step(cur_w, cur_c, circuit.gates[rev - 1u], trunc, nxt_w, nxt_c, scratch, stats);
    cur_w.swap(nxt_w);
    cur_c.swap(nxt_c);
  }

  auto final_obs = PauliSum<W, Scalar>::from_unique(std::move(cur_w), std::move(cur_c));
  const double exp_val = final_obs.expectation(init_state);
  const auto final_stats = stats.finalize(final_obs.size());
  return PropagateResult<W, Scalar>{exp_val, std::move(final_obs), final_stats};
}

template <std::size_t W, typename Scalar>
GradResult propagate_with_grad(const PauliSum<W, Scalar>& obs,
                               const Circuit<W>& circuit,
                               const TruncationConfig& trunc,
                               InitialState init_state,
                               GradMode mode,
                               std::size_t checkpoint_stride) {
  validate_truncation(trunc);
  if (mode == GradMode::Rewind) {
    return propagate_with_grad_rewind(obs, circuit, trunc, init_state);
  }
  return propagate_with_grad_checkpointed(obs, circuit, trunc, init_state, checkpoint_stride);
}

template <std::size_t W, typename Scalar>
PauliSum<W, Scalar> add_scaled(const PauliSum<W, Scalar>& a,
                               Scalar alpha,
                               const PauliSum<W, Scalar>& b,
                               Scalar beta) {
  PauliSum<W, Scalar> out;
  out.reserve(a.size() + b.size());
  if (alpha != Scalar{0}) {
    for (std::size_t i = 0; i < a.size(); ++i) {
      out.add_term(a.words()[i], alpha * a.coeffs()[i]);
    }
  }
  if (beta != Scalar{0}) {
    for (std::size_t i = 0; i < b.size(); ++i) {
      out.add_term(b.words()[i], beta * b.coeffs()[i]);
    }
  }
  out.canonicalize();
  return out;
}

template <std::size_t W, typename Scalar>
PauliSum<W, Scalar> commutator_i(const PauliSum<W, Scalar>& h,
                                 const PauliSum<W, Scalar>& o,
                                 const TruncationConfig& trunc) {
  validate_truncation(trunc);
  PauliSum<W, Scalar> acc;
  const auto& hw = h.words();
  const auto& hc = h.coeffs();
  const auto& ow = o.words();
  const auto& oc = o.coeffs();

  for (std::size_t i = 0; i < hw.size(); ++i) {
    if (hc[i] == Scalar{0}) {
      continue;
    }
    for (std::size_t j = 0; j < ow.size(); ++j) {
      if (oc[j] == Scalar{0}) {
        continue;
      }
      const auto br = heisenberg_rotation_branch(hw[i], ow[j]);
      if (br.sign == 0) {
        continue;
      }
      if (trunc.max_weight > 0 && br.partner.weight() > trunc.max_weight) {
        continue;
      }
      // i * [H_i, O_j] = 2 * i * H_i * O_j = 2 * br.sign * partner.
      const Scalar c = static_cast<Scalar>(
          2.0 * static_cast<double>(br.sign) * static_cast<double>(hc[i]) * static_cast<double>(oc[j]));
      acc.add_term(br.partner, c);
    }
  }

  InternalStats stats;
  std::vector<PauliWord<W>> out_w;
  std::vector<Scalar> out_c;
  out_w.reserve(acc.size());
  out_c.reserve(acc.size());
  for (std::size_t i = 0; i < acc.size(); ++i) {
    if (keep_term(acc.words()[i], acc.coeffs()[i], trunc, stats)) {
      out_w.push_back(acc.words()[i]);
      out_c.push_back(acc.coeffs()[i]);
    }
  }
  apply_max_terms(out_w, out_c, trunc.max_terms, stats);
  return PauliSum<W, Scalar>::from_unique(std::move(out_w), std::move(out_c));
}

template <std::size_t W, typename Scalar>
double variational_action(const PauliSum<W, Scalar>& g) noexcept {
  double acc = 0.0;
  for (const Scalar c : g.coeffs()) {
    const double d = static_cast<double>(c);
    acc += d * d;
  }
  return acc;
}

template <std::size_t W, typename Scalar>
double inner_product_hs(const PauliSum<W, Scalar>& a, const PauliSum<W, Scalar>& b) {
  if (a.empty() || b.empty()) {
    return 0.0;
  }
  const bool a_smaller = (a.size() <= b.size());
  const auto& small = a_smaller ? a : b;
  const auto& large = a_smaller ? b : a;
  FlatLookup<W> lookup;
  lookup.build(large.words());

  double acc = 0.0;
  for (std::size_t i = 0; i < small.size(); ++i) {
    const int32_t j = lookup.find(small.words()[i], large.words());
    if (j != -1) {
      acc += static_cast<double>(small.coeffs()[i]) *
             static_cast<double>(large.coeffs()[static_cast<std::size_t>(j)]);
    }
  }
  return acc;
}

// Explicit template instantiations.
template class PauliSum<1, float>;
template class PauliSum<1, double>;
template class PauliSum<2, float>;
template class PauliSum<2, double>;
template class PauliSum<4, float>;
template class PauliSum<4, double>;

template PropagateResult<1, float> propagate(const PauliSum<1, float>&, const Circuit<1>&, const TruncationConfig&, InitialState);
template PropagateResult<1, double> propagate(const PauliSum<1, double>&, const Circuit<1>&, const TruncationConfig&, InitialState);
template PropagateResult<2, float> propagate(const PauliSum<2, float>&, const Circuit<2>&, const TruncationConfig&, InitialState);
template PropagateResult<2, double> propagate(const PauliSum<2, double>&, const Circuit<2>&, const TruncationConfig&, InitialState);
template PropagateResult<4, float> propagate(const PauliSum<4, float>&, const Circuit<4>&, const TruncationConfig&, InitialState);
template PropagateResult<4, double> propagate(const PauliSum<4, double>&, const Circuit<4>&, const TruncationConfig&, InitialState);

template CpuPrefixResult<1, float> propagate_cpu_prefix(const PauliSum<1, float>&, const Circuit<1>&, const TruncationConfig&, std::size_t, bool);
template CpuPrefixResult<2, float> propagate_cpu_prefix(const PauliSum<2, float>&, const Circuit<2>&, const TruncationConfig&, std::size_t, bool);
template CpuPrefixResult<4, float> propagate_cpu_prefix(const PauliSum<4, float>&, const Circuit<4>&, const TruncationConfig&, std::size_t, bool);

template GradResult propagate_with_grad(const PauliSum<1, float>&, const Circuit<1>&, const TruncationConfig&, InitialState, GradMode, std::size_t);
template GradResult propagate_with_grad(const PauliSum<1, double>&, const Circuit<1>&, const TruncationConfig&, InitialState, GradMode, std::size_t);
template GradResult propagate_with_grad(const PauliSum<2, float>&, const Circuit<2>&, const TruncationConfig&, InitialState, GradMode, std::size_t);
template GradResult propagate_with_grad(const PauliSum<2, double>&, const Circuit<2>&, const TruncationConfig&, InitialState, GradMode, std::size_t);
template GradResult propagate_with_grad(const PauliSum<4, float>&, const Circuit<4>&, const TruncationConfig&, InitialState, GradMode, std::size_t);
template GradResult propagate_with_grad(const PauliSum<4, double>&, const Circuit<4>&, const TruncationConfig&, InitialState, GradMode, std::size_t);

template PauliSum<1, float> add_scaled(const PauliSum<1, float>&, float, const PauliSum<1, float>&, float);
template PauliSum<1, double> add_scaled(const PauliSum<1, double>&, double, const PauliSum<1, double>&, double);
template PauliSum<2, float> add_scaled(const PauliSum<2, float>&, float, const PauliSum<2, float>&, float);
template PauliSum<2, double> add_scaled(const PauliSum<2, double>&, double, const PauliSum<2, double>&, double);
template PauliSum<4, float> add_scaled(const PauliSum<4, float>&, float, const PauliSum<4, float>&, float);
template PauliSum<4, double> add_scaled(const PauliSum<4, double>&, double, const PauliSum<4, double>&, double);

template PauliSum<1, float> commutator_i(const PauliSum<1, float>&, const PauliSum<1, float>&, const TruncationConfig&);
template PauliSum<1, double> commutator_i(const PauliSum<1, double>&, const PauliSum<1, double>&, const TruncationConfig&);
template PauliSum<2, float> commutator_i(const PauliSum<2, float>&, const PauliSum<2, float>&, const TruncationConfig&);
template PauliSum<2, double> commutator_i(const PauliSum<2, double>&, const PauliSum<2, double>&, const TruncationConfig&);
template PauliSum<4, float> commutator_i(const PauliSum<4, float>&, const PauliSum<4, float>&, const TruncationConfig&);
template PauliSum<4, double> commutator_i(const PauliSum<4, double>&, const PauliSum<4, double>&, const TruncationConfig&);

template double variational_action(const PauliSum<1, float>&) noexcept;
template double variational_action(const PauliSum<1, double>&) noexcept;
template double variational_action(const PauliSum<2, float>&) noexcept;
template double variational_action(const PauliSum<2, double>&) noexcept;
template double variational_action(const PauliSum<4, float>&) noexcept;
template double variational_action(const PauliSum<4, double>&) noexcept;

template double inner_product_hs(const PauliSum<1, float>&, const PauliSum<1, float>&);
template double inner_product_hs(const PauliSum<1, double>&, const PauliSum<1, double>&);
template double inner_product_hs(const PauliSum<2, float>&, const PauliSum<2, float>&);
template double inner_product_hs(const PauliSum<2, double>&, const PauliSum<2, double>&);
template double inner_product_hs(const PauliSum<4, float>&, const PauliSum<4, float>&);
template double inner_product_hs(const PauliSum<4, double>&, const PauliSum<4, double>&);

}  // namespace pauli
