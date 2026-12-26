#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "pauli/cpu_engine.hpp"
#include "pauli/metal_engine.hpp"

namespace nb = nanobind;

namespace {

pauli::SinglePauli parse_pauli_char(char ch) {
  switch (ch) {
    case 'I': case 'i': return pauli::SinglePauli::I;
    case 'X': case 'x': return pauli::SinglePauli::X;
    case 'Y': case 'y': return pauli::SinglePauli::Y;
    case 'Z': case 'z': return pauli::SinglePauli::Z;
    default:
      throw std::invalid_argument(std::string("Invalid Pauli character: ") + ch);
  }
}

char pauli_to_char(pauli::SinglePauli sp) {
  switch (sp) {
    case pauli::SinglePauli::I: return 'I';
    case pauli::SinglePauli::X: return 'X';
    case pauli::SinglePauli::Z: return 'Z';
    case pauli::SinglePauli::Y: return 'Y';
  }
  return 'I';
}

pauli::CliffordType parse_clifford(nb::handle h) {
  if (nb::isinstance<pauli::CliffordType>(h)) {
    return nb::cast<pauli::CliffordType>(h);
  }
  const std::string s = nb::cast<std::string>(h);
  if (s == "H") return pauli::CliffordType::H;
  if (s == "S") return pauli::CliffordType::S;
  if (s == "Sdag" || s == "Sdg" || s == "S_dag") return pauli::CliffordType::Sdag;
  if (s == "X") return pauli::CliffordType::X;
  if (s == "Y") return pauli::CliffordType::Y;
  if (s == "Z") return pauli::CliffordType::Z;
  if (s == "CNOT" || s == "CX") return pauli::CliffordType::CNOT;
  if (s == "CZ") return pauli::CliffordType::CZ;
  if (s == "SWAP") return pauli::CliffordType::SWAP;
  throw std::invalid_argument("Unknown Clifford gate: " + s);
}

template <std::size_t W>
pauli::PauliWord<W> parse_pauli_word(nb::handle obj, uint32_t num_qubits) {
  pauli::PauliWord<W> w{};
  if (nb::isinstance<nb::str>(obj)) {
    const std::string s = nb::cast<std::string>(obj);
    if (s.size() != num_qubits) {
      throw std::invalid_argument("Dense Pauli string length must equal num_qubits");
    }
    for (uint32_t q = 0; q < num_qubits; ++q) {
      w.set(q, parse_pauli_char(s[q]));
    }
    return w;
  }
  if (nb::isinstance<nb::dict>(obj)) {
    for (auto [k, v] : nb::borrow<nb::dict>(obj)) {
      const uint32_t q = nb::cast<uint32_t>(k);
      if (q >= num_qubits) {
        throw std::out_of_range("Qubit index >= num_qubits");
      }
      const std::string ps = nb::cast<std::string>(v);
      if (ps.size() != 1u) {
        throw std::invalid_argument("Single-qubit Pauli string must have length 1");
      }
      w.set(q, parse_pauli_char(ps[0]));
    }
    return w;
  }
  // Sequence of (qubit_index, 'X'|'Y'|'Z'|'I') pairs.
  for (nb::handle item : obj) {
    auto pair = nb::cast<std::pair<uint32_t, std::string>>(item);
    if (pair.first >= num_qubits) {
      throw std::out_of_range("Qubit index >= num_qubits");
    }
    if (pair.second.size() != 1u) {
      throw std::invalid_argument("Single-qubit Pauli string must have length 1");
    }
    w.set(pair.first, parse_pauli_char(pair.second[0]));
  }
  return w;
}

template <std::size_t W>
std::vector<std::pair<uint32_t, std::string>> word_to_sparse_terms(const pauli::PauliWord<W>& w,
                                                                   uint32_t num_qubits) {
  std::vector<std::pair<uint32_t, std::string>> out;
  for (uint32_t q = 0; q < num_qubits; ++q) {
    const auto sp = w.get(q);
    if (sp != pauli::SinglePauli::I) {
      out.emplace_back(q, std::string(1u, pauli_to_char(sp)));
    }
  }
  return out;
}

enum class WidthKind : uint8_t { W1 = 1, W2 = 2, W4 = 4 };
enum class DTypeKind : uint8_t { Float64 = 0, Float32 = 1 };

WidthKind select_width(uint32_t num_qubits) {
  if (num_qubits == 0 || num_qubits > 256u) {
    throw std::invalid_argument("num_qubits must be in [1, 256]");
  }
  if (num_qubits <= 64u) return WidthKind::W1;
  if (num_qubits <= 128u) return WidthKind::W2;
  return WidthKind::W4;
}

DTypeKind parse_dtype(const std::string& s) {
  if (s == "float64" || s == "f64" || s == "double") return DTypeKind::Float64;
  if (s == "float32" || s == "f32" || s == "float") return DTypeKind::Float32;
  throw std::invalid_argument("dtype must be 'float64' or 'float32', got: " + s);
}

pauli::GradMode parse_grad_mode(const std::string& s) {
  if (s == "checkpointed") return pauli::GradMode::Checkpointed;
  if (s == "rewind") return pauli::GradMode::Rewind;
  throw std::invalid_argument("mode must be 'checkpointed' or 'rewind', got: " + s);
}

using AnyPauliSum = std::variant<pauli::PauliSum<1, double>,
                                 pauli::PauliSum<1, float>,
                                 pauli::PauliSum<2, double>,
                                 pauli::PauliSum<2, float>,
                                 pauli::PauliSum<4, double>,
                                 pauli::PauliSum<4, float>>;

using AnyCircuit = std::variant<pauli::Circuit<1>, pauli::Circuit<2>, pauli::Circuit<4>>;

struct PyPauliSum {
  uint32_t num_qubits = 0;
  WidthKind width = WidthKind::W1;
  DTypeKind dtype = DTypeKind::Float64;
  AnyPauliSum data;

  PyPauliSum(uint32_t n_qubits, const std::string& dtype_str = "float64")
      : num_qubits(n_qubits), width(select_width(n_qubits)), dtype(parse_dtype(dtype_str)) {
    if (width == WidthKind::W1 && dtype == DTypeKind::Float64) data = pauli::PauliSum<1, double>{};
    else if (width == WidthKind::W1 && dtype == DTypeKind::Float32) data = pauli::PauliSum<1, float>{};
    else if (width == WidthKind::W2 && dtype == DTypeKind::Float64) data = pauli::PauliSum<2, double>{};
    else if (width == WidthKind::W2 && dtype == DTypeKind::Float32) data = pauli::PauliSum<2, float>{};
    else if (width == WidthKind::W4 && dtype == DTypeKind::Float64) data = pauli::PauliSum<4, double>{};
    else data = pauli::PauliSum<4, float>{};
  }

  PyPauliSum(uint32_t n_qubits, WidthKind w, DTypeKind d, AnyPauliSum v)
      : num_qubits(n_qubits), width(w), dtype(d), data(std::move(v)) {}

  void add_term(nb::handle paulis, double coeff) {
    dispatch_add_term(paulis, coeff);
  }

  void add_identity(double coeff) {
    std::visit(
        [&](auto& ps) {
          using T = std::decay_t<decltype(ps)>;
          using Word = typename std::decay_t<decltype(ps.words())>::value_type;
          using Scalar = typename std::decay_t<decltype(ps.coeffs())>::value_type;
          (void)sizeof(T);
          ps.add_term(Word::identity(), static_cast<Scalar>(coeff));
        },
        data);
  }

  void scale(double factor) {
    std::visit(
        [&](auto& ps) {
          using Scalar = typename std::decay_t<decltype(ps.coeffs())>::value_type;
          ps.scale(static_cast<Scalar>(factor));
        },
        data);
  }

  void canonicalize() {
    std::visit([](auto& ps) { ps.canonicalize(); }, data);
  }

  double expectation(pauli::InitialState init_state) const {
    return std::visit([&](const auto& ps) { return ps.expectation(init_state); }, data);
  }

  std::size_t size() const {
    return std::visit([](const auto& ps) { return ps.size(); }, data);
  }

  std::string dtype_name() const { return dtype == DTypeKind::Float64 ? "float64" : "float32"; }

  PyPauliSum copy() const { return PyPauliSum{num_qubits, width, dtype, data}; }

  nb::object coeffs_numpy() const {
    if (dtype == DTypeKind::Float64) {
      return std::visit(
          [](const auto& ps) -> nb::object {
            using Scalar = typename std::decay_t<decltype(ps.coeffs())>::value_type;
            if constexpr (std::is_same_v<Scalar, double>) {
              const std::size_t n = ps.size();
              auto* buf = new double[n];
              if (n > 0) std::memcpy(buf, ps.coeffs().data(), n * sizeof(double));
              nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<double*>(p); });
              return nb::cast(nb::ndarray<nb::numpy, double, nb::ndim<1>>(buf, {n}, owner));
            }
            return nb::none();
          },
          data);
    }
    return std::visit(
        [](const auto& ps) -> nb::object {
          using Scalar = typename std::decay_t<decltype(ps.coeffs())>::value_type;
          if constexpr (std::is_same_v<Scalar, float>) {
            const std::size_t n = ps.size();
            auto* buf = new float[n];
            if (n > 0) std::memcpy(buf, ps.coeffs().data(), n * sizeof(float));
            nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<float*>(p); });
            return nb::cast(nb::ndarray<nb::numpy, float, nb::ndim<1>>(buf, {n}, owner));
          }
          return nb::none();
        },
        data);
  }

  std::vector<std::pair<std::vector<std::pair<uint32_t, std::string>>, double>> terms() const {
    return std::visit(
        [&](const auto& ps) {
          std::vector<std::pair<std::vector<std::pair<uint32_t, std::string>>, double>> out;
          out.reserve(ps.size());
          for (std::size_t i = 0; i < ps.size(); ++i) {
            out.emplace_back(word_to_sparse_terms(ps.words()[i], num_qubits),
                             static_cast<double>(ps.coeffs()[i]));
          }
          return out;
        },
        data);
  }

 private:
  void dispatch_add_term(nb::handle paulis, double coeff) {
    std::visit(
        [&](auto& ps) {
          using Word = typename std::decay_t<decltype(ps.words())>::value_type;
          using Scalar = typename std::decay_t<decltype(ps.coeffs())>::value_type;
          ps.add_term(parse_pauli_word<Word::kWords64>(paulis, num_qubits),
                      static_cast<Scalar>(coeff));
        },
        data);
  }
};

struct PyCircuit {
  uint32_t num_qubits = 0;
  WidthKind width = WidthKind::W1;
  std::size_t num_rotations = 0;
  AnyCircuit data;

  explicit PyCircuit(uint32_t n_qubits)
      : num_qubits(n_qubits), width(select_width(n_qubits)), data(make_circuit(n_qubits)) {}

  void add_clifford(nb::handle gate_type, uint32_t q0, uint32_t q1 = 0) {
    const auto ct = parse_clifford(gate_type);
    std::visit([&](auto& c) { c.add_clifford(ct, q0, q1); }, data);
  }

  void add_rotation(nb::handle generator, double theta, int32_t param_index = -1) {
    std::visit(
        [&](auto& c) {
          using Circ = std::decay_t<decltype(c)>;
          constexpr std::size_t W =
              std::is_same_v<Circ, pauli::Circuit<1>> ? 1 : (std::is_same_v<Circ, pauli::Circuit<2>> ? 2 : 4);
          c.add_rotation(parse_pauli_word<W>(generator, num_qubits), theta, param_index);
        },
        data);
    ++num_rotations;
  }

  void add_noise_1q(uint32_t q, double p1) {
    std::visit([&](auto& c) { c.add_noise_1q(q, p1); }, data);
  }

  void add_noise_2q(uint32_t a, uint32_t b, double p2) {
    std::visit([&](auto& c) { c.add_noise_2q(a, b, p2); }, data);
  }

  std::size_t num_gates() const {
    return std::visit([](const auto& c) { return c.gates.size(); }, data);
  }

  uint32_t num_params() const {
    return std::visit([](const auto& c) { return c.num_params; }, data);
  }

 private:
  static AnyCircuit make_circuit(uint32_t n) {
    const WidthKind w = select_width(n);
    if (w == WidthKind::W1) return pauli::Circuit<1>(n);
    if (w == WidthKind::W2) return pauli::Circuit<2>(n);
    return pauli::Circuit<4>(n);
  }
};

nb::ndarray<nb::numpy, double, nb::ndim<1>> vec_to_numpy_f64(const std::vector<double>& v) {
  const std::size_t n = v.size();
  auto* buf = new double[n];
  if (n > 0) std::memcpy(buf, v.data(), n * sizeof(double));
  nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<double*>(p); });
  return nb::ndarray<nb::numpy, double, nb::ndim<1>>(buf, {n}, owner);
}

void check_same_qubits(uint32_t a, uint32_t b, const char* fn) {
  if (a != b) {
    throw std::invalid_argument(std::string(fn) + ": num_qubits mismatch");
  }
}

void check_same_sum_meta(const PyPauliSum& a, const PyPauliSum& b, const char* fn) {
  check_same_qubits(a.num_qubits, b.num_qubits, fn);
  if (a.dtype != b.dtype) {
    throw std::invalid_argument(std::string(fn) + ": dtype mismatch between PauliSums");
  }
}

std::tuple<double, PyPauliSum, pauli::PropagationStats> py_propagate(
    const PyPauliSum& obs,
    const PyCircuit& circ,
    const pauli::TruncationConfig& trunc,
    pauli::InitialState init_state,
    const std::string& backend,
    std::size_t gpu_threshold) {
  check_same_qubits(obs.num_qubits, circ.num_qubits, "propagate");
  if (backend != "cpu" && backend != "metal") {
    throw std::invalid_argument("backend must be 'cpu' or 'metal', got: " + backend);
  }
  if (backend == "metal") {
    if (obs.dtype != DTypeKind::Float32) {
      throw std::invalid_argument(
          "Metal backend requires dtype='float32' (Apple7 MSL has no FP64); "
          "construct PauliSum(..., dtype='float32')");
    }
    pauli::MetalConfig cfg{};
    cfg.gpu_threshold = gpu_threshold;
    return std::visit(
        [&](const auto& ps) -> std::tuple<double, PyPauliSum, pauli::PropagationStats> {
          using Scalar = typename std::decay_t<decltype(ps.coeffs())>::value_type;
          if constexpr (std::is_same_v<Scalar, float>) {
            using Word = typename std::decay_t<decltype(ps.words())>::value_type;
            const auto& c = std::get<pauli::Circuit<Word::kWords64>>(circ.data);
            auto res = pauli::propagate_metal(ps, c, trunc, init_state, cfg);
            return {res.expectation,
                    PyPauliSum{obs.num_qubits, obs.width, obs.dtype, AnyPauliSum{std::move(res.observable)}},
                    res.stats};
          }
          throw std::logic_error("unreachable");
        },
        obs.data);
  }
  return std::visit(
      [&](const auto& ps) -> std::tuple<double, PyPauliSum, pauli::PropagationStats> {
        using Word = typename std::decay_t<decltype(ps.words())>::value_type;
        const auto& c = std::get<pauli::Circuit<Word::kWords64>>(circ.data);
        auto res = pauli::propagate(ps, c, trunc, init_state);
        return {res.expectation,
                PyPauliSum{obs.num_qubits, obs.width, obs.dtype, AnyPauliSum{std::move(res.observable)}},
                res.stats};
      },
      obs.data);
}

std::tuple<double, nb::ndarray<nb::numpy, double, nb::ndim<1>>, pauli::PropagationStats>
py_propagate_with_grad(const PyPauliSum& obs,
                       const PyCircuit& circ,
                       const pauli::TruncationConfig& trunc,
                       pauli::InitialState init_state,
                       const std::string& mode_str,
                       std::size_t checkpoint_stride,
                       const std::string& backend,
                       std::size_t gpu_threshold,
                       std::size_t ad_memory_budget_mb) {
  check_same_qubits(obs.num_qubits, circ.num_qubits, "propagate_with_grad");
  if (backend != "cpu" && backend != "metal") {
    throw std::invalid_argument("backend must be 'cpu' or 'metal', got: " + backend);
  }
  const auto mode = parse_grad_mode(mode_str);
  if (backend == "metal") {
    if (obs.dtype != DTypeKind::Float32) {
      throw std::invalid_argument(
          "Metal backend requires dtype='float32' (Apple7 MSL has no FP64); "
          "construct PauliSum(..., dtype='float32')");
    }
    if (mode != pauli::GradMode::Checkpointed) {
      throw std::invalid_argument(
          "Metal backend AD supports mode='checkpointed' only");
    }
    pauli::MetalConfig cfg{};
    cfg.gpu_threshold = gpu_threshold;
    cfg.ad_memory_budget_mb = ad_memory_budget_mb;
    return std::visit(
        [&](const auto& ps)
            -> std::tuple<double, nb::ndarray<nb::numpy, double, nb::ndim<1>>, pauli::PropagationStats> {
          using Scalar = typename std::decay_t<decltype(ps.coeffs())>::value_type;
          if constexpr (std::is_same_v<Scalar, float>) {
            using Word = typename std::decay_t<decltype(ps.words())>::value_type;
            const auto& c = std::get<pauli::Circuit<Word::kWords64>>(circ.data);
            auto res = pauli::propagate_with_grad_metal(
                ps, c, trunc, init_state, checkpoint_stride, cfg);
            return {res.expectation, vec_to_numpy_f64(res.grad_gates), res.stats};
          }
          throw std::logic_error("unreachable");
        },
        obs.data);
  }
  return std::visit(
      [&](const auto& ps)
          -> std::tuple<double, nb::ndarray<nb::numpy, double, nb::ndim<1>>, pauli::PropagationStats> {
        using Word = typename std::decay_t<decltype(ps.words())>::value_type;
        const auto& c = std::get<pauli::Circuit<Word::kWords64>>(circ.data);
        auto res = pauli::propagate_with_grad(ps, c, trunc, init_state, mode, checkpoint_stride);
        return {res.expectation, vec_to_numpy_f64(res.grad_gates), res.stats};
      },
      obs.data);
}

nb::ndarray<nb::numpy, double, nb::ndim<1>> py_aggregate_param_grads(
    const PyCircuit& circ,
    nb::ndarray<const double, nb::ndim<1>, nb::c_contig> grad_gates) {
  if (grad_gates.shape(0) != circ.num_rotations) {
    throw std::invalid_argument("aggregate_param_grads: grad_gates length != circuit.num_rotations");
  }
  const double* gptr = grad_gates.data();
  std::vector<double> out(circ.num_params(), 0.0);
  std::visit(
      [&](const auto& c) {
        std::size_t r = 0;
        for (const auto& gate : c.gates) {
          using Circ = std::decay_t<decltype(c)>;
          constexpr std::size_t W =
              std::is_same_v<Circ, pauli::Circuit<1>> ? 1 : (std::is_same_v<Circ, pauli::Circuit<2>> ? 2 : 4);
          if (const auto* rot = std::get_if<pauli::PauliRotation<W>>(&gate)) {
            if (rot->param_index >= 0) {
              out[static_cast<std::size_t>(rot->param_index)] += gptr[r];
            }
            ++r;
          }
        }
      },
      circ.data);
  return vec_to_numpy_f64(out);
}

PyPauliSum py_add_scaled(const PyPauliSum& a, double alpha, const PyPauliSum& b, double beta) {
  check_same_sum_meta(a, b, "add_scaled");
  return std::visit(
      [&](const auto& psa) {
        using PS = std::decay_t<decltype(psa)>;
        using Scalar = typename std::decay_t<decltype(psa.coeffs())>::value_type;
        const auto& psb = std::get<PS>(b.data);
        auto out = pauli::add_scaled(psa, static_cast<Scalar>(alpha), psb, static_cast<Scalar>(beta));
        return PyPauliSum{a.num_qubits, a.width, a.dtype, AnyPauliSum{std::move(out)}};
      },
      a.data);
}

PyPauliSum py_commutator_i(const PyPauliSum& h,
                           const PyPauliSum& o,
                           const pauli::TruncationConfig& trunc) {
  check_same_sum_meta(h, o, "commutator_i");
  return std::visit(
      [&](const auto& psh) {
        using PS = std::decay_t<decltype(psh)>;
        const auto& pso = std::get<PS>(o.data);
        auto out = pauli::commutator_i(psh, pso, trunc);
        return PyPauliSum{h.num_qubits, h.width, h.dtype, AnyPauliSum{std::move(out)}};
      },
      h.data);
}

double py_variational_action(const PyPauliSum& g) {
  return std::visit([](const auto& ps) { return pauli::variational_action(ps); }, g.data);
}

double py_inner_product_hs(const PyPauliSum& a, const PyPauliSum& b) {
  check_same_sum_meta(a, b, "inner_product_hs");
  return std::visit(
      [&](const auto& psa) {
        using PS = std::decay_t<decltype(psa)>;
        const auto& psb = std::get<PS>(b.data);
        return pauli::inner_product_hs(psa, psb);
      },
      a.data);
}

}  // namespace

NB_MODULE(_core, m) {
  m.doc() = "pauli-metal C++20 CPU engine (nanobind)";

  nb::enum_<pauli::InitialState>(m, "InitialState")
      .value("Zero", pauli::InitialState::Zero)
      .value("Plus", pauli::InitialState::Plus);

  nb::enum_<pauli::CliffordType>(m, "CliffordType")
      .value("H", pauli::CliffordType::H)
      .value("S", pauli::CliffordType::S)
      .value("Sdag", pauli::CliffordType::Sdag)
      .value("X", pauli::CliffordType::X)
      .value("Y", pauli::CliffordType::Y)
      .value("Z", pauli::CliffordType::Z)
      .value("CNOT", pauli::CliffordType::CNOT)
      .value("CZ", pauli::CliffordType::CZ)
      .value("SWAP", pauli::CliffordType::SWAP);

  nb::class_<pauli::TruncationConfig>(m, "TruncationConfig")
      .def(nb::init<uint32_t, double, uint64_t, uint32_t, uint32_t>(),
           nb::arg("max_weight") = 0,
           nb::arg("min_abs_coeff") = 0.0,
           nb::arg("max_terms") = 0,
           nb::arg("max_freq") = 0,
           nb::arg("max_sins") = 0)
      .def_static("exact", &pauli::TruncationConfig::exact)
      .def_rw("max_weight", &pauli::TruncationConfig::max_weight)
      .def_rw("min_abs_coeff", &pauli::TruncationConfig::min_abs_coeff)
      .def_rw("max_terms", &pauli::TruncationConfig::max_terms)
      .def_rw("max_freq", &pauli::TruncationConfig::max_freq)
      .def_rw("max_sins", &pauli::TruncationConfig::max_sins);

  nb::class_<pauli::PropagationStats>(m, "PropagationStats")
      .def_ro("peak_terms", &pauli::PropagationStats::peak_terms)
      .def_ro("final_terms", &pauli::PropagationStats::final_terms)
      .def_ro("num_dropped_terms", &pauli::PropagationStats::num_dropped_terms)
      .def_ro("truncated_l2_norm", &pauli::PropagationStats::truncated_l2_norm)
      .def_ro("gpu_gates", &pauli::PropagationStats::gpu_gates)
      .def_ro("delta0_gates", &pauli::PropagationStats::delta0_gates)
      .def_ro("cpu_fallback_pairs", &pauli::PropagationStats::cpu_fallback_pairs)
      .def_ro("bucket_splits", &pauli::PropagationStats::bucket_splits)
      .def_ro("peak_buckets", &pauli::PropagationStats::peak_buckets)
      .def_ro("total_input_terms", &pauli::PropagationStats::total_input_terms)
      .def_ro("total_output_terms", &pauli::PropagationStats::total_output_terms)
      .def_ro("kernel_time_ms", &pauli::PropagationStats::kernel_time_ms);

  nb::class_<PyPauliSum>(m, "PauliSum")
      .def(nb::init<uint32_t, const std::string&>(),
           nb::arg("num_qubits"),
           nb::arg("dtype") = "float64")
      .def("add_term", &PyPauliSum::add_term, nb::arg("paulis"), nb::arg("coeff"))
      .def("add_identity", &PyPauliSum::add_identity, nb::arg("coeff"))
      .def("scale", &PyPauliSum::scale, nb::arg("factor"))
      .def("canonicalize", &PyPauliSum::canonicalize)
      .def("expectation", &PyPauliSum::expectation, nb::arg("init_state") = pauli::InitialState::Plus)
      .def("copy", &PyPauliSum::copy)
      .def("coeffs", &PyPauliSum::coeffs_numpy)
      .def("terms", &PyPauliSum::terms)
      .def("__len__", &PyPauliSum::size)
      .def_ro("num_qubits", &PyPauliSum::num_qubits)
      .def_prop_ro("dtype", &PyPauliSum::dtype_name)
      .def("__add__", [](const PyPauliSum& a, const PyPauliSum& b) { return py_add_scaled(a, 1.0, b, 1.0); })
      .def("__sub__", [](const PyPauliSum& a, const PyPauliSum& b) { return py_add_scaled(a, 1.0, b, -1.0); })
      .def("__mul__", [](const PyPauliSum& a, double s) {
        auto c = a.copy();
        c.scale(s);
        return c;
      })
      .def("__rmul__", [](const PyPauliSum& a, double s) {
        auto c = a.copy();
        c.scale(s);
        return c;
      });

  nb::class_<PyCircuit>(m, "Circuit")
      .def(nb::init<uint32_t>(), nb::arg("num_qubits"))
      .def("add_clifford", &PyCircuit::add_clifford, nb::arg("gate"), nb::arg("q0"), nb::arg("q1") = 0)
      .def("add_rotation",
           &PyCircuit::add_rotation,
           nb::arg("generator"),
           nb::arg("theta"),
           nb::arg("param_index") = -1)
      .def("add_noise_1q", &PyCircuit::add_noise_1q, nb::arg("q"), nb::arg("p1"))
      .def("add_noise_2q", &PyCircuit::add_noise_2q, nb::arg("a"), nb::arg("b"), nb::arg("p2"))
      .def_ro("num_qubits", &PyCircuit::num_qubits)
      .def_ro("num_rotations", &PyCircuit::num_rotations)
      .def_prop_ro("num_gates", &PyCircuit::num_gates)
      .def_prop_ro("num_params", &PyCircuit::num_params);

  m.def("metal_is_available", &pauli::metal_is_available);
  m.def("metal_device_name", &pauli::metal_device_name);

  m.def("propagate",
        &py_propagate,
        nb::arg("obs"),
        nb::arg("circuit"),
        nb::arg("trunc") = pauli::TruncationConfig::exact(),
        nb::arg("init_state") = pauli::InitialState::Plus,
        nb::arg("backend") = "cpu",
        nb::arg("gpu_threshold") = 8192);

  m.def("propagate_with_grad",
        &py_propagate_with_grad,
        nb::arg("obs"),
        nb::arg("circuit"),
        nb::arg("trunc") = pauli::TruncationConfig::exact(),
        nb::arg("init_state") = pauli::InitialState::Plus,
        nb::arg("mode") = "checkpointed",
        nb::arg("checkpoint_stride") = 0,
        nb::arg("backend") = "cpu",
        nb::arg("gpu_threshold") = 8192,
        nb::arg("ad_memory_budget_mb") = 2048);

  m.def("aggregate_param_grads",
        &py_aggregate_param_grads,
        nb::arg("circuit"),
        nb::arg("grad_gates"));

  m.def("add_scaled",
        &py_add_scaled,
        nb::arg("a"),
        nb::arg("alpha"),
        nb::arg("b"),
        nb::arg("beta"));

  m.def("commutator_i",
        &py_commutator_i,
        nb::arg("h"),
        nb::arg("o"),
        nb::arg("trunc") = pauli::TruncationConfig::exact());

  m.def("variational_action", &py_variational_action, nb::arg("g"));
  m.def("inner_product_hs", &py_inner_product_hs, nb::arg("a"), nb::arg("b"));
}
