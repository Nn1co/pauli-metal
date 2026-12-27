#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "pauli/metal_engine.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "pauli/f2_hash.hpp"
#include "pauli_kernels_source.hpp"

namespace pauli {
namespace {

// Must match pauli_kernels.metal structs bit-for-bit.
struct StatusFlags {
  uint32_t abort_flag;
  uint32_t abort_gate;
  uint32_t abort_reason;  // bit0=arena_full, bit1=overflow_pair, bit2=need_split
  uint32_t total_active;
  uint32_t total_reserved;
  uint32_t max_pair;
  uint32_t peak_active;
  uint32_t pad;
};

struct CliffordParams {
  uint32_t type;
  uint32_t q0;
  uint32_t q1;
  uint32_t num_buckets;
  uint64_t in_cap;
  uint64_t out_cap;
  uint32_t max_weight;
  float min_abs_coeff;
  uint32_t in_place;
  uint32_t gate_idx;
  uint32_t preserve_zeros;
  uint32_t pad;
};

struct BucketTelemetry {
  float dropped_l2_sq;
  uint32_t dropped_cnt;
  uint32_t in_terms;
  uint32_t out_terms;
};

struct NoiseParams {
  uint32_t q0;
  uint32_t q1;
  float damping;
  float min_abs_coeff;
  uint32_t num_buckets;
  uint64_t in_cap;
  uint64_t out_cap;
  uint32_t in_place;
  uint32_t gate_idx;
  uint32_t max_weight;
  uint32_t preserve_zeros;
};

struct ScanParams {
  uint32_t num_buckets;
  uint32_t delta;
  uint32_t out_cap;
  uint32_t max_tg_pair_cap;
  uint32_t max_avg_load;
  uint32_t split_min_avg;
  uint32_t max_buckets;
  uint32_t gate_idx;
  uint32_t num_blocks;
  uint32_t allow_tier2_skip;
};

struct RotateParams {
  uint32_t gx[8];
  uint32_t gz[8];
  float ct;
  float st;
  uint32_t num_buckets;
  uint32_t delta;
  uint32_t delta_ctz;
  uint32_t max_weight;
  float min_abs_coeff;
  uint32_t max_tg_pair_cap;
  uint64_t in_cap;
  uint64_t out_cap;
  uint32_t gate_idx;
  uint32_t preserve_zeros;
};

struct SplitParams {
  uint32_t split_x[8];
  uint32_t split_z[8];
  uint32_t num_buckets;
  uint64_t in_cap;
  uint64_t out_cap;
  uint32_t pad;
};

struct CompactParams {
  uint32_t num_buckets;
  uint64_t in_cap;
  uint64_t out_cap;
  uint32_t pad;
};

struct VjpRotateParams {
  uint32_t gx[8];
  uint32_t gz[8];
  float ct;
  float st;
  uint32_t num_buckets;
  uint32_t delta;
  uint32_t delta_ctz;
  uint32_t max_tg_pair_cap;
  uint64_t pre_cap;
  uint64_t post_cap;
};

struct VjpSimpleParams {
  uint32_t op_type;
  uint32_t q0;
  uint32_t q1;
  float damping;
  uint32_t num_buckets;
  uint32_t max_tg_pair_cap;
  uint64_t pre_cap;
  uint64_t post_cap;
};

constexpr uint32_t kMaxHashBits = 16u;       // Up to 65,536 buckets
constexpr uint32_t kMaxBuckets = 1u << kMaxHashBits;
constexpr uint32_t kMaxTgPairHardCap = 992u; // Hard limit matching threadgroup pair_a_lo[992]
constexpr uint32_t kScanBlock = 256u;
constexpr uint32_t kTgThreads = 128u;
template <std::size_t W>
constexpr uint32_t tg_threads_for_width() noexcept {
  return (W <= 2) ? 256u : 128u;
}
constexpr uint32_t kMaxAvgLoad = 288u;
constexpr uint32_t kSplitMinAvg = 32u;

void validate_metal_truncation(const TruncationConfig& trunc) {
  if (trunc.max_freq > 0 || trunc.max_sins > 0) {
    throw std::invalid_argument("max_freq/max_sins truncation not yet implemented");
  }
}

void validate_metal_ad_angle(double theta) {
  const double s = std::abs(std::sin(theta));
  const double c = std::abs(std::cos(theta));
  if (s < 1e-12 || c < 1e-12) {
    throw std::invalid_argument(
        "Metal Checkpointed AD prohibits differentiated theta near multiples of pi/2 "
        "(silent sparse support drop); warm-start parameterized angles off multiples of pi/2");
  }
}

template <std::size_t W>
constexpr int width_index() noexcept {
  if constexpr (W == 1) return 0;
  if constexpr (W == 2) return 1;
  return 2;
}

template <std::size_t W>
uint64_t hash_word_cpu(const PauliWord<W>& p) noexcept {
  uint64_t h = 0x9e3779b97f4a7c15ULL;
  for (std::size_t w = 0; w < W; ++w) {
    h ^= p.x[w] + 0x9e3779b97f4a7c15ULL + (h << 6u) + (h >> 2u);
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= p.z[w] + 0x94d049bb133111ebULL + (h << 6u) + (h >> 2u);
    h *= 0x94d049bb133111ebULL;
  }
  return h ^ (h >> 31u);
}

struct WidthPipelines {
  id<MTLComputePipelineState> clifford = nil;
  id<MTLComputePipelineState> noise_1q = nil;
  id<MTLComputePipelineState> noise_2q = nil;
  id<MTLComputePipelineState> rotate_merge = nil;
  id<MTLComputePipelineState> rotate_merge_delta0 = nil;
  id<MTLComputePipelineState> split_count = nil;
  id<MTLComputePipelineState> split_scatter = nil;
  id<MTLComputePipelineState> compact_slabs = nil;
  id<MTLComputePipelineState> vjp_clifford = nil;
  id<MTLComputePipelineState> vjp_noise_1q = nil;
  id<MTLComputePipelineState> vjp_noise_2q = nil;
  id<MTLComputePipelineState> vjp_rotate = nil;
  id<MTLComputePipelineState> vjp_rotate_delta0 = nil;
};

class MetalRuntime {
 public:
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLLibrary> library = nil;
  id<MTLComputePipelineState> scan_s1 = nil;
  id<MTLComputePipelineState> scan_s2 = nil;
  id<MTLComputePipelineState> scan_s3 = nil;
  std::array<WidthPipelines, 3> wp{};

  static MetalRuntime& instance() {
    static MetalRuntime rt;
    return rt;
  }

  bool available() const noexcept { return device != nil && queue != nil && library != nil; }

 private:
  MetalRuntime() {
    @autoreleasepool {
      device = MTLCreateSystemDefaultDevice();
      if (!device) return;
      queue = [device newCommandQueue];
      if (!queue) return;

      library = load_library();
      if (!library) return;

      scan_s1 = make_pso(@"slab_scan_stage1");
      scan_s2 = make_pso(@"slab_scan_stage2");
      scan_s3 = make_pso(@"slab_scan_stage3");

      const char* suffixes[3] = {"w1", "w2", "w4"};
      for (int i = 0; i < 3; ++i) {
        std::string s(suffixes[i]);
        wp[i].clifford = make_pso_str("clifford_" + s);
        wp[i].noise_1q = make_pso_str("noise_1q_" + s);
        wp[i].noise_2q = make_pso_str("noise_2q_" + s);
        wp[i].rotate_merge = make_pso_str("rotate_merge_" + s);
        wp[i].rotate_merge_delta0 = make_pso_str("rotate_merge_delta0_" + s);
        wp[i].split_count = make_pso_str("split_count_" + s);
        wp[i].split_scatter = make_pso_str("split_scatter_" + s);
        wp[i].compact_slabs = make_pso_str("compact_slabs_" + s);
        wp[i].vjp_clifford = make_pso_str("vjp_clifford_" + s);
        wp[i].vjp_noise_1q = make_pso_str("vjp_noise_1q_" + s);
        wp[i].vjp_noise_2q = make_pso_str("vjp_noise_2q_" + s);
        wp[i].vjp_rotate = make_pso_str("vjp_rotate_" + s);
        wp[i].vjp_rotate_delta0 = make_pso_str("vjp_rotate_delta0_" + s);
      }
    }
  }

  id<MTLLibrary> load_library() {
    NSError* err = nil;
    // Try precompiled pauli_kernels.metallib next to our binary/extension.
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void*>(&metal_is_available), &info) && info.dli_fname) {
      std::filesystem::path dir = std::filesystem::path(info.dli_fname).parent_path();
      std::array<std::filesystem::path, 2> cands = {
          dir / "pauli_kernels.metallib",
          dir.parent_path() / "pauli_kernels.metallib",
      };
      for (const auto& p : cands) {
        if (std::filesystem::exists(p)) {
          NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:p.c_str()]];
          id<MTLLibrary> lib = [device newLibraryWithURL:url error:&err];
          if (lib) return lib;
        }
      }
    }
    // Runtime MSL source fallback (works everywhere without requiring external path lookup).
    NSString* src = [NSString stringWithUTF8String:kPauliKernelsMetalSource];
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_1;
    id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&err];
    if (!lib) {
      const char* msg = err ? [[err localizedDescription] UTF8String] : "unknown MSL compile error";
      throw std::runtime_error(std::string("Metal shader compilation failed: ") + msg);
    }
    return lib;
  }

  id<MTLComputePipelineState> make_pso(NSString* name) {
    id<MTLFunction> fn = [library newFunctionWithName:name];
    if (!fn) {
      throw std::runtime_error(std::string("Missing Metal kernel function: ") + [name UTF8String]);
    }
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
      const char* msg = err ? [[err localizedDescription] UTF8String] : "unknown PSO error";
      throw std::runtime_error(std::string("Failed to create PSO for ") + [name UTF8String] + ": " + msg);
    }
    return pso;
  }

  id<MTLComputePipelineState> make_pso_str(const std::string& name) {
    return make_pso([NSString stringWithUTF8String:name.c_str()]);
  }
};

template <std::size_t W>
struct GpuArena {
  static constexpr std::size_t L32 = 2 * W;

  uint64_t cap = 0;
  uint32_t bucket_cap = 0;
  id<MTLBuffer> x_buf = nil;
  id<MTLBuffer> z_buf = nil;
  id<MTLBuffer> c_buf = nil;
  id<MTLBuffer> adj_buf = nil;
  id<MTLBuffer> start_buf = nil;
  id<MTLBuffer> len_buf = nil;
  // Cached UMA raw pointers (avoids per-element ObjC [MTLBuffer contents] messaging in tight loops).
  uint32_t* x_p = nullptr;
  uint32_t* z_p = nullptr;
  float* c_p = nullptr;
  float* adj_p = nullptr;
  uint32_t* start_p = nullptr;
  uint32_t* len_p = nullptr;

  void allocate(id<MTLDevice> dev, uint64_t new_cap, uint32_t new_bcap, bool with_adj = false) {
    cap = std::max<uint64_t>(new_cap, 256u);
    bucket_cap = std::max<uint32_t>(new_bcap, 64u);
    const MTLResourceOptions opt = MTLResourceStorageModeShared;
    x_buf = [dev newBufferWithLength:(L32 * cap * sizeof(uint32_t)) options:opt];
    z_buf = [dev newBufferWithLength:(L32 * cap * sizeof(uint32_t)) options:opt];
    c_buf = [dev newBufferWithLength:(cap * sizeof(float)) options:opt];
    start_buf = [dev newBufferWithLength:(bucket_cap * sizeof(uint32_t)) options:opt];
    len_buf = [dev newBufferWithLength:(bucket_cap * sizeof(uint32_t)) options:opt];
    if (with_adj) {
      adj_buf = [dev newBufferWithLength:(cap * sizeof(float)) options:opt];
      adj_p = static_cast<float*>([adj_buf contents]);
    } else {
      adj_buf = nil;
      adj_p = nullptr;
    }
    x_p = static_cast<uint32_t*>([x_buf contents]);
    z_p = static_cast<uint32_t*>([z_buf contents]);
    c_p = static_cast<float*>([c_buf contents]);
    start_p = static_cast<uint32_t*>([start_buf contents]);
    len_p = static_cast<uint32_t*>([len_buf contents]);
  }

  void ensure_adj(id<MTLDevice> dev) {
    if (!adj_buf || [adj_buf length] < cap * sizeof(float)) {
      adj_buf = [dev newBufferWithLength:(cap * sizeof(float)) options:MTLResourceStorageModeShared];
      adj_p = static_cast<float*>([adj_buf contents]);
    }
  }

  void ensure_bucket_cap(id<MTLDevice> dev, uint32_t needed_bcap) {
    if (needed_bcap <= bucket_cap) return;
    const uint32_t next_bcap = std::max<uint32_t>(needed_bcap, bucket_cap * 2u);
    id<MTLBuffer> ns = [dev newBufferWithLength:(next_bcap * sizeof(uint32_t))
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> nl = [dev newBufferWithLength:(next_bcap * sizeof(uint32_t))
                                        options:MTLResourceStorageModeShared];
    if (start_buf) std::memcpy([ns contents], start_p, bucket_cap * sizeof(uint32_t));
    if (len_buf) std::memcpy([nl contents], len_p, bucket_cap * sizeof(uint32_t));
    start_buf = ns;
    len_buf = nl;
    start_p = static_cast<uint32_t*>([start_buf contents]);
    len_p = static_cast<uint32_t*>([len_buf contents]);
    bucket_cap = next_bcap;
  }

  uint32_t* x_ptr() const noexcept { return x_p; }
  uint32_t* z_ptr() const noexcept { return z_p; }
  float* c_ptr() const noexcept { return c_p; }
  float* adj_ptr() const noexcept { return adj_p; }
  uint32_t* start_ptr() const noexcept { return start_p; }
  uint32_t* len_ptr() const noexcept { return len_p; }

  PauliWord<W> load_word(uint32_t idx) const noexcept {
    PauliWord<W> w{};
    const uint32_t* xp = x_ptr();
    const uint32_t* zp = z_ptr();
    for (std::size_t wi = 0; wi < W; ++wi) {
      const uint32_t xlo = xp[(2u * wi) * cap + idx];
      const uint32_t xhi = xp[(2u * wi + 1u) * cap + idx];
      const uint32_t zlo = zp[(2u * wi) * cap + idx];
      const uint32_t zhi = zp[(2u * wi + 1u) * cap + idx];
      w.x[wi] = static_cast<uint64_t>(xlo) | (static_cast<uint64_t>(xhi) << 32u);
      w.z[wi] = static_cast<uint64_t>(zlo) | (static_cast<uint64_t>(zhi) << 32u);
    }
    return w;
  }

  void store_word(uint32_t idx, const PauliWord<W>& w) const noexcept {
    uint32_t* xp = x_ptr();
    uint32_t* zp = z_ptr();
    for (std::size_t wi = 0; wi < W; ++wi) {
      xp[(2u * wi) * cap + idx] = static_cast<uint32_t>(w.x[wi] & 0xFFFFFFFFu);
      xp[(2u * wi + 1u) * cap + idx] = static_cast<uint32_t>(w.x[wi] >> 32u);
      zp[(2u * wi) * cap + idx] = static_cast<uint32_t>(w.z[wi] & 0xFFFFFFFFu);
      zp[(2u * wi + 1u) * cap + idx] = static_cast<uint32_t>(w.z[wi] >> 32u);
    }
  }
};

template <std::size_t W>
void pack_generator(const PauliWord<W>& g, uint32_t (&gx)[8], uint32_t (&gz)[8]) noexcept {
  for (std::size_t l = 0; l < 8; ++l) {
    gx[l] = 0u;
    gz[l] = 0u;
  }
  for (std::size_t l = 0; l < 2 * W; ++l) {
    gx[l] = g.x32(l);
    gz[l] = g.z32(l);
  }
}

template <std::size_t W>
uint32_t choose_initial_bits(uint32_t num_qubits, std::size_t n_terms, const MetalConfig& cfg) {
  const uint32_t max_b = std::min<uint32_t>(kMaxHashBits, 2u * num_qubits);
  uint32_t b = 4u;
  while ((uint64_t{1} << b) * 96u < n_terms && b < max_b) {
    ++b;
  }
  if (cfg.min_hash_bits > 0u) {
    b = std::max(b, cfg.min_hash_bits);
  }
  return std::min(b, max_b);
}

template <std::size_t W>
struct MetalSession {
  static constexpr int kWIdx = width_index<W>();

  MetalRuntime& rt;
  const WidthPipelines& pso;
  uint32_t num_qubits = 0;
  MetalConfig cfg;
  F2Hash f2;

  std::array<GpuArena<W>, 3> arenas{};
  int cur = 0;
  uint32_t num_buckets = 1;

  // Shared scan & telemetry scratch buffers.
  id<MTLBuffer> status_buf = nil;
  id<MTLBuffer> block_res_buf = nil;
  id<MTLBuffer> block_act_buf = nil;
  id<MTLBuffer> block_max_buf = nil;
  id<MTLBuffer> block_off_buf = nil;
  id<MTLBuffer> dropped_l2_buf = nil;
  id<MTLBuffer> grad_partial_buf = nil;
  uint32_t scratch_bcap = 0;

  double truncated_l2_sq = 0.0;
  bool preserve_zeros = false;
  PropagationStats stats{};

  MetalSession(uint32_t n_qubits, const MetalConfig& c)
      : rt(MetalRuntime::instance()),
        pso(rt.wp[kWIdx]),
        num_qubits(n_qubits),
        cfg(c) {
    // Hard-clamp max_tg_pair_cap to 992 so C++ callers can never overrun threadgroup pair_a_lo[992].
    cfg.max_tg_pair_cap = std::min<uint32_t>(cfg.max_tg_pair_cap, kMaxTgPairHardCap);
    if (!rt.available()) {
      throw std::runtime_error("Metal GPU device is not available");
    }
    status_buf = [rt.device newBufferWithLength:sizeof(StatusFlags)
                                        options:MTLResourceStorageModeShared];
  }

  StatusFlags* status_ptr() const noexcept {
    return static_cast<StatusFlags*>([status_buf contents]);
  }
  BucketTelemetry* telem_ptr() const noexcept {
    return static_cast<BucketTelemetry*>([dropped_l2_buf contents]);
  }

  void ensure_scratch_for_buckets(uint32_t p) {
    for (int i = 0; i < 3; ++i) arenas[i].ensure_bucket_cap(rt.device, p);
    if (p <= scratch_bcap) return;
    scratch_bcap = std::max<uint32_t>(p, 256u);
    const uint32_t max_blocks = (scratch_bcap + kScanBlock - 1u) / kScanBlock;
    const MTLResourceOptions opt = MTLResourceStorageModeShared;
    block_res_buf = [rt.device newBufferWithLength:(max_blocks * sizeof(uint32_t)) options:opt];
    block_act_buf = [rt.device newBufferWithLength:(max_blocks * sizeof(uint32_t)) options:opt];
    block_max_buf = [rt.device newBufferWithLength:(max_blocks * sizeof(uint32_t)) options:opt];
    block_off_buf = [rt.device newBufferWithLength:(max_blocks * sizeof(uint32_t)) options:opt];
    dropped_l2_buf = [rt.device newBufferWithLength:(scratch_bcap * sizeof(BucketTelemetry)) options:opt];
    grad_partial_buf = [rt.device newBufferWithLength:(scratch_bcap * sizeof(float)) options:opt];
  }

  // Zero-copy upload of PauliSum into arenas[0] partitioned by F2Hash.
  void upload_from_cpu(const PauliSum<W, float>& src, uint32_t init_bits) {
    f2 = F2Hash::random(num_qubits, init_bits, cfg.hash_seed);
    num_buckets = f2.num_buckets();
    stats.peak_buckets = std::max<std::size_t>(stats.peak_buckets, num_buckets);

    const uint64_t init_cap = std::max<uint64_t>(4096u, std::bit_ceil(src.size() * 4u + 1024u));
    const uint32_t bcap = std::max<uint32_t>(num_buckets * 2u, 256u);
    for (int i = 0; i < 3; ++i) arenas[i].allocate(rt.device, init_cap, bcap);
    ensure_scratch_for_buckets(bcap);
    cur = 0;

    auto& a = arenas[cur];
    uint32_t* starts = a.start_ptr();
    uint32_t* lens = a.len_ptr();
    std::memset(lens, 0, num_buckets * sizeof(uint32_t));

    std::vector<uint32_t> hashes(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
      const uint32_t b = f2.hash(src.words()[i]);
      hashes[i] = b;
      ++lens[b];
    }
    uint32_t acc = 0u;
    for (uint32_t b = 0; b < num_buckets; ++b) {
      starts[b] = acc;
      acc += lens[b];
    }
    std::vector<uint32_t> cursors(starts, starts + num_buckets);
    float* cp = a.c_ptr();
    for (std::size_t i = 0; i < src.size(); ++i) {
      const uint32_t dst = cursors[hashes[i]]++;
      a.store_word(dst, src.words()[i]);
      cp[dst] = src.coeffs()[i];
    }
    stats.peak_terms = std::max<std::size_t>(stats.peak_terms, src.size());
  }

  // Zero-copy upload preserving an explicit pre-built F2Hash (used for AD segment replay).
  void upload_with_hash(const PauliSum<W, float>& src, const F2Hash& existing_hash) {
    f2 = existing_hash;
    num_buckets = f2.num_buckets();
    stats.peak_buckets = std::max<std::size_t>(stats.peak_buckets, num_buckets);

    const uint64_t init_cap = std::max<uint64_t>(4096u, std::bit_ceil(src.size() * 4u + 1024u));
    const uint32_t bcap = std::max<uint32_t>(num_buckets * 2u, 256u);
    for (int i = 0; i < 3; ++i) arenas[i].allocate(rt.device, init_cap, bcap);
    ensure_scratch_for_buckets(bcap);
    cur = 0;

    auto& a = arenas[cur];
    uint32_t* starts = a.start_ptr();
    uint32_t* lens = a.len_ptr();
    std::memset(lens, 0, num_buckets * sizeof(uint32_t));

    std::vector<uint32_t> hashes(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
      const uint32_t b = f2.hash(src.words()[i]);
      hashes[i] = b;
      ++lens[b];
    }
    uint32_t acc = 0u;
    for (uint32_t b = 0; b < num_buckets; ++b) {
      starts[b] = acc;
      acc += lens[b];
    }
    std::vector<uint32_t> cursors(starts, starts + num_buckets);
    float* cp = a.c_ptr();
    for (std::size_t i = 0; i < src.size(); ++i) {
      const uint32_t dst = cursors[hashes[i]]++;
      a.store_word(dst, src.words()[i]);
      cp[dst] = src.coeffs()[i];
    }
  }

  uint64_t active_terms() const noexcept {
    const uint32_t* lens = arenas[cur].len_ptr();
    uint64_t acc = 0u;
    for (uint32_t b = 0; b < num_buckets; ++b) acc += lens[b];
    return acc;
  }

  uint64_t current_span() const noexcept {
    const uint32_t* starts = arenas[cur].start_ptr();
    const uint32_t* lens = arenas[cur].len_ptr();
    uint64_t mx = 0u;
    for (uint32_t b = 0; b < num_buckets; ++b) {
      if (lens[b] > 0u) mx = std::max<uint64_t>(mx, uint64_t{starts[b]} + lens[b]);
    }
    return mx;
  }

  PauliSum<W, float> download_to_cpu() const {
    const auto& a = arenas[cur];
    const uint32_t* starts = a.start_ptr();
    const uint32_t* lens = a.len_ptr();
    const float* cp = a.c_ptr();
    const uint32_t* xp = a.x_ptr();
    const uint32_t* zp = a.z_ptr();
    const uint64_t cap = a.cap;
    const std::size_t total = static_cast<std::size_t>(active_terms());
    std::vector<PauliWord<W>> words(total);
    std::vector<float> coeffs(total);
    PauliWord<W>* wp = words.data();
    float* out_c = coeffs.data();
    std::size_t pos = 0u;
    for (uint32_t b = 0; b < num_buckets; ++b) {
      const uint32_t l = lens[b];
      if (l == 0u) continue;
      const uint32_t s = starts[b];
      std::memcpy(out_c + pos, cp + s, static_cast<std::size_t>(l) * sizeof(float));
      for (uint32_t i = 0; i < l; ++i) {
        const uint32_t idx = s + i;
        PauliWord<W>& dst = wp[pos + i];
        for (std::size_t wi = 0; wi < W; ++wi) {
          const uint32_t xlo = xp[(2u * wi) * cap + idx];
          const uint32_t xhi = xp[(2u * wi + 1u) * cap + idx];
          const uint32_t zlo = zp[(2u * wi) * cap + idx];
          const uint32_t zhi = zp[(2u * wi + 1u) * cap + idx];
          dst.x[wi] = static_cast<uint64_t>(xlo) | (static_cast<uint64_t>(xhi) << 32u);
          dst.z[wi] = static_cast<uint64_t>(zlo) | (static_cast<uint64_t>(zhi) << 32u);
        }
      }
      pos += l;
    }
    return PauliSum<W, float>::from_unique(std::move(words), std::move(coeffs));
  }

  void grow_arenas(uint64_t min_needed) {
    const uint64_t raw_target =
        std::max<uint64_t>(min_needed * 2u + 4096u, arenas[cur].cap * 2u);
    const uint64_t new_cap = (raw_target + 4095u) & ~uint64_t{4095u};
    const uint32_t bcap = arenas[cur].bucket_cap;
    GpuArena<W> compacted;
    compacted.allocate(rt.device, new_cap, bcap);

    const auto& src = arenas[cur];
    const uint32_t* sl = src.len_ptr();
    uint32_t* ds = compacted.start_ptr();
    uint32_t* dl = compacted.len_ptr();
    uint32_t acc = 0u;
    for (uint32_t b = 0; b < num_buckets; ++b) {
      ds[b] = acc;
      dl[b] = sl[b];
      acc += sl[b];
    }

    if (acc > 0u) {
      @autoreleasepool {
        id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        CompactParams cp{num_buckets, src.cap, compacted.cap, 0u};
        [enc setComputePipelineState:pso.compact_slabs];
        [enc setBuffer:src.x_buf offset:0 atIndex:0];
        [enc setBuffer:src.z_buf offset:0 atIndex:1];
        [enc setBuffer:src.c_buf offset:0 atIndex:2];
        [enc setBuffer:src.start_buf offset:0 atIndex:3];
        [enc setBuffer:src.len_buf offset:0 atIndex:4];
        [enc setBuffer:compacted.x_buf offset:0 atIndex:5];
        [enc setBuffer:compacted.z_buf offset:0 atIndex:6];
        [enc setBuffer:compacted.c_buf offset:0 atIndex:7];
        [enc setBuffer:compacted.start_buf offset:0 atIndex:8];
        [enc setBytes:&cp length:sizeof(cp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(num_buckets, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(kTgThreads, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        record_cmd_time(cb);
      }
    }

    arenas[0] = compacted;
    arenas[1].allocate(rt.device, new_cap, bcap);
    arenas[2].allocate(rt.device, new_cap, bcap);
    cur = 0;
  }

  void record_cmd_time(id<MTLCommandBuffer> cb) noexcept {
    const double t0 = [cb GPUStartTime];
    const double t1 = [cb GPUEndTime];
    if (t1 > t0) stats.kernel_time_ms += (t1 - t0) * 1000.0;
  }

  void do_compact() {
    const uint64_t total = active_terms();
    if (total == 0u) return;
    if (total > arenas[cur].cap) {
      grow_arenas(total);
      return;
    }
    const int dst = (cur + 1) % 3;
    const uint32_t* sl = arenas[cur].len_ptr();
    uint32_t* ds = arenas[dst].start_ptr();
    uint32_t* dl = arenas[dst].len_ptr();
    uint32_t acc = 0u;
    for (uint32_t b = 0; b < num_buckets; ++b) {
      ds[b] = acc;
      dl[b] = sl[b];
      acc += sl[b];
    }

    @autoreleasepool {
      id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      CompactParams cp{num_buckets, arenas[cur].cap, arenas[dst].cap, 0u};
      [enc setComputePipelineState:pso.compact_slabs];
      [enc setBuffer:arenas[cur].x_buf offset:0 atIndex:0];
      [enc setBuffer:arenas[cur].z_buf offset:0 atIndex:1];
      [enc setBuffer:arenas[cur].c_buf offset:0 atIndex:2];
      [enc setBuffer:arenas[cur].start_buf offset:0 atIndex:3];
      [enc setBuffer:arenas[cur].len_buf offset:0 atIndex:4];
      [enc setBuffer:arenas[dst].x_buf offset:0 atIndex:5];
      [enc setBuffer:arenas[dst].z_buf offset:0 atIndex:6];
      [enc setBuffer:arenas[dst].c_buf offset:0 atIndex:7];
      [enc setBuffer:arenas[dst].start_buf offset:0 atIndex:8];
      [enc setBytes:&cp length:sizeof(cp) atIndex:9];
      [enc dispatchThreadgroups:MTLSizeMake(num_buckets, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(kTgThreads, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      record_cmd_time(cb);
    }
    cur = dst;
  }

  // Tier-1 O(M) 1-to-2 bucket split (P -> 2P) + automatic compaction.
  bool do_bucket_split() {
    if (f2.num_bits() >= kMaxHashBits || f2.num_bits() >= 2u * num_qubits) return false;
    const uint32_t old_p = num_buckets;
    const uint32_t new_p = old_p * 2u;
    const uint64_t total = active_terms();
    if (total > arenas[cur].cap) grow_arenas(total);
    ensure_scratch_for_buckets(new_p);

    const uint32_t bit_idx = f2.num_bits();
    f2.add_bit();
    const uint32_t bit_mask = uint32_t{1} << bit_idx;

    SplitParams sp{};
    sp.num_buckets = old_p;
    sp.in_cap = arenas[cur].cap;
    const int dst = (cur + 1) % 3;
    sp.out_cap = arenas[dst].cap;
    for (uint32_t q = 0; q < num_qubits; ++q) {
      if (f2.hx()[q] & bit_mask) sp.split_x[q >> 5u] |= (uint32_t{1} << (q & 31u));
      if (f2.hz()[q] & bit_mask) sp.split_z[q >> 5u] |= (uint32_t{1} << (q & 31u));
    }

    @autoreleasepool {
      id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso.split_count];
      [enc setBuffer:arenas[cur].x_buf offset:0 atIndex:0];
      [enc setBuffer:arenas[cur].z_buf offset:0 atIndex:1];
      [enc setBuffer:arenas[cur].start_buf offset:0 atIndex:2];
      [enc setBuffer:arenas[cur].len_buf offset:0 atIndex:3];
      [enc setBuffer:arenas[dst].len_buf offset:0 atIndex:4];
      [enc setBytes:&sp length:sizeof(sp) atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake(old_p, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(kTgThreads, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      record_cmd_time(cb);
    }

    uint32_t* new_len = arenas[dst].len_ptr();
    uint32_t* new_start = arenas[dst].start_ptr();
    uint32_t acc = 0u;
    for (uint32_t b = 0; b < new_p; ++b) {
      new_start[b] = acc;
      acc += new_len[b];
    }

    @autoreleasepool {
      id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso.split_scatter];
      [enc setBuffer:arenas[cur].x_buf offset:0 atIndex:0];
      [enc setBuffer:arenas[cur].z_buf offset:0 atIndex:1];
      [enc setBuffer:arenas[cur].c_buf offset:0 atIndex:2];
      [enc setBuffer:arenas[cur].start_buf offset:0 atIndex:3];
      [enc setBuffer:arenas[cur].len_buf offset:0 atIndex:4];
      [enc setBuffer:arenas[dst].x_buf offset:0 atIndex:5];
      [enc setBuffer:arenas[dst].z_buf offset:0 atIndex:6];
      [enc setBuffer:arenas[dst].c_buf offset:0 atIndex:7];
      [enc setBuffer:arenas[dst].start_buf offset:0 atIndex:8];
      [enc setBytes:&sp length:sizeof(sp) atIndex:9];
      [enc dispatchThreadgroups:MTLSizeMake(old_p, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(kTgThreads, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      record_cmd_time(cb);
    }

    num_buckets = new_p;
    cur = dst;
    ++stats.bucket_splits;
    stats.peak_buckets = std::max<std::size_t>(stats.peak_buckets, num_buckets);
    return true;
  }

  // Tier-2 CPU UMA fallback for a single overflowing pair (b0, b1) or self-paired bucket (b0 == b1).
  void cpu_fallback_rotate_pair(const GpuArena<W>& in_a,
                                const GpuArena<W>& out_a,
                                uint32_t b0,
                                uint32_t b1,
                                const PauliRotation<W>& rot,
                                const TruncationConfig& trunc) {
    ++stats.cpu_fallback_pairs;
    const bool self_paired = (b0 == b1);
    const PauliWord<W>& g = rot.generator;
    const double ct = std::cos(rot.theta);
    const double st = std::sin(rot.theta);

    const uint32_t s0 = in_a.start_ptr()[b0], n0 = in_a.len_ptr()[b0];
    const uint32_t s1 = self_paired ? 0u : in_a.start_ptr()[b1];
    const uint32_t n1 = self_paired ? 0u : in_a.len_ptr()[b1];
    const uint32_t os0 = out_a.start_ptr()[b0];
    const uint32_t os1 = self_paired ? os0 : out_a.start_ptr()[b1];
    const float* ic = in_a.c_ptr();
    float* oc = out_a.c_ptr();

    uint32_t cnt0 = 0u, cnt1 = 0u;
    std::vector<PauliWord<W>> pair_keys;
    std::vector<float> pair_lo, pair_hi;
    const std::size_t cap = std::bit_ceil(std::max<std::size_t>(16u, (n0 + n1) * 5u / 2u + 8u));
    std::vector<int32_t> slots(cap, -1);
    const std::size_t mask = cap - 1u;

    auto keep_and_emit = [&](const PauliWord<W>& w, float c, bool to_b1) {
      if (!preserve_zeros && c == 0.0f) return;
      if ((trunc.max_weight > 0 && w.weight() > trunc.max_weight) ||
          (trunc.min_abs_coeff > 0.0 && std::abs(static_cast<double>(c)) < trunc.min_abs_coeff)) {
        ++stats.num_dropped_terms;
        truncated_l2_sq += static_cast<double>(c) * static_cast<double>(c);
        return;
      }
      if (!self_paired && to_b1) {
        out_a.store_word(os1 + cnt1, w);
        oc[os1 + cnt1] = c;
        ++cnt1;
      } else {
        out_a.store_word(os0 + cnt0, w);
        oc[os0 + cnt0] = c;
        ++cnt0;
      }
    };

    auto insert_term = [&](const PauliWord<W>& p, float c, bool from_b1) {
      if (p.commutes_with(g)) {
        keep_and_emit(p, c, from_b1);
        return;
      }
      const PauliWord<W> q = p ^ g;
      const bool p_is_lo = self_paired ? (p < q) : (!from_b1);
      const PauliWord<W>& lo = p_is_lo ? p : q;
      std::size_t slot = static_cast<std::size_t>(hash_word_cpu(lo)) & mask;
      while (true) {
        const int32_t idx = slots[slot];
        if (idx == -1) {
          slots[slot] = static_cast<int32_t>(pair_keys.size());
          pair_keys.push_back(lo);
          pair_lo.push_back(p_is_lo ? c : 0.0f);
          pair_hi.push_back(p_is_lo ? 0.0f : c);
          return;
        }
        if (pair_keys[static_cast<std::size_t>(idx)] == lo) {
          if (p_is_lo) pair_lo[static_cast<std::size_t>(idx)] += c;
          else pair_hi[static_cast<std::size_t>(idx)] += c;
          return;
        }
        slot = (slot + 1u) & mask;
      }
    };

    for (uint32_t i = 0; i < n0; ++i) insert_term(in_a.load_word(s0 + i), ic[s0 + i], false);
    for (uint32_t i = 0; i < n1; ++i) insert_term(in_a.load_word(s1 + i), ic[s1 + i], true);

    for (std::size_t k = 0; k < pair_keys.size(); ++k) {
      const PauliWord<W>& lo = pair_keys[k];
      const auto br = heisenberg_rotation_branch(g, lo);
      const double s = static_cast<double>(br.sign);
      const double al = static_cast<double>(pair_lo[k]);
      const double ah = static_cast<double>(pair_hi[k]);
      const float new_lo = static_cast<float>(ct * al - s * st * ah);
      const float new_hi = static_cast<float>(s * st * al + ct * ah);
      keep_and_emit(lo, new_lo, false);
      keep_and_emit(br.partner, new_hi, true);
    }

    out_a.len_ptr()[b0] = cnt0;
    if (!self_paired) out_a.len_ptr()[b1] = cnt1;
  }

  void apply_max_terms_shared(uint64_t max_terms) {
    if (max_terms == 0u) return;
    const uint64_t total = active_terms();
    if (total <= max_terms) return;

    struct Entry {
      uint32_t b;
      uint32_t idx;
      float abs_c;
      PauliWord<W> word;
    };
    const auto& a = arenas[cur];
    const uint32_t* starts = a.start_ptr();
    const uint32_t* lens = a.len_ptr();
    const float* cp = a.c_ptr();

    std::vector<Entry> entries;
    entries.reserve(static_cast<std::size_t>(total));
    for (uint32_t b = 0; b < num_buckets; ++b) {
      for (uint32_t i = 0; i < lens[b]; ++i) {
        const uint32_t idx = starts[b] + i;
        entries.push_back(Entry{b, idx, std::abs(cp[idx]), a.load_word(idx)});
      }
    }
    const std::size_t keep = static_cast<std::size_t>(max_terms);
    std::nth_element(entries.begin(),
                     entries.begin() + static_cast<std::ptrdiff_t>(keep),
                     entries.end(),
                     [](const Entry& x, const Entry& y) {
                       if (x.abs_c != y.abs_c) return x.abs_c > y.abs_c;
                       return x.word < y.word;
                     });
    for (std::size_t i = keep; i < entries.size(); ++i) {
      const double c = static_cast<double>(cp[entries[i].idx]);
      ++stats.num_dropped_terms;
      truncated_l2_sq += c * c;
    }

    // Repack surviving terms compactly into dst arena.
    const int dst = (cur + 1) % 3;
    auto& d = arenas[dst];
    uint32_t* dl = d.len_ptr();
    uint32_t* ds = d.start_ptr();
    std::memset(dl, 0, num_buckets * sizeof(uint32_t));
    for (std::size_t i = 0; i < keep; ++i) ++dl[entries[i].b];
    uint32_t acc = 0u;
    for (uint32_t b = 0; b < num_buckets; ++b) {
      ds[b] = acc;
      acc += dl[b];
    }
    std::vector<uint32_t> cursors(ds, ds + num_buckets);
    float* dc = d.c_ptr();
    for (std::size_t i = 0; i < keep; ++i) {
      const uint32_t pos = cursors[entries[i].b]++;
      d.store_word(pos, entries[i].word);
      dc[pos] = cp[entries[i].idx];
    }
    cur = dst;
  }

  void encode_gate_pair(id<MTLComputeCommandEncoder> enc,
                        const Gate<W>& gate,
                        const GpuArena<W>& src,
                        const GpuArena<W>& dst,
                        bool in_place,
                        uint32_t gate_idx_in_batch,
                        const TruncationConfig& trunc,
                        bool allow_tier2_skip,
                        bool allow_split_abort = true) {

    if (const auto* cg = std::get_if<CliffordGate>(&gate)) {
      CliffordParams cp{};
      cp.type = static_cast<uint32_t>(cg->type);
      cp.q0 = cg->q0;
      cp.q1 = cg->q1;
      cp.num_buckets = num_buckets;
      cp.in_cap = src.cap;
      cp.out_cap = dst.cap;
      cp.max_weight = trunc.max_weight;
      cp.min_abs_coeff = static_cast<float>(trunc.min_abs_coeff);
      cp.in_place = in_place ? 1u : 0u;
      cp.gate_idx = gate_idx_in_batch;
      cp.preserve_zeros = preserve_zeros ? 1u : 0u;

      [enc setComputePipelineState:pso.clifford];
      [enc setBuffer:src.x_buf offset:0 atIndex:0];
      [enc setBuffer:src.z_buf offset:0 atIndex:1];
      [enc setBuffer:src.c_buf offset:0 atIndex:2];
      [enc setBuffer:src.start_buf offset:0 atIndex:3];
      [enc setBuffer:src.len_buf offset:0 atIndex:4];
      [enc setBuffer:dst.x_buf offset:0 atIndex:5];
      [enc setBuffer:dst.z_buf offset:0 atIndex:6];
      [enc setBuffer:dst.c_buf offset:0 atIndex:7];
      [enc setBuffer:dst.start_buf offset:0 atIndex:8];
      [enc setBuffer:dst.len_buf offset:0 atIndex:9];
      [enc setBuffer:dropped_l2_buf offset:0 atIndex:10];
      [enc setBuffer:status_buf offset:0 atIndex:11];
      [enc setBytes:&cp length:sizeof(cp) atIndex:12];
      [enc dispatchThreadgroups:MTLSizeMake(num_buckets, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(kTgThreads, 1, 1)];
      f2.apply_clifford_inverse(*cg);
      return;
    }

    if (const auto* n1 = std::get_if<Noise1QDepol>(&gate)) {
      NoiseParams np{};
      np.q0 = n1->q;
      np.q1 = 0u;
      np.damping = static_cast<float>(1.0 - (4.0 / 3.0) * n1->p1);
      np.min_abs_coeff = static_cast<float>(trunc.min_abs_coeff);
      np.num_buckets = num_buckets;
      np.in_cap = src.cap;
      np.out_cap = dst.cap;
      np.in_place = in_place ? 1u : 0u;
      np.gate_idx = gate_idx_in_batch;
      np.max_weight = trunc.max_weight;
      np.preserve_zeros = preserve_zeros ? 1u : 0u;

      [enc setComputePipelineState:pso.noise_1q];
      [enc setBuffer:src.x_buf offset:0 atIndex:0];
      [enc setBuffer:src.z_buf offset:0 atIndex:1];
      [enc setBuffer:src.c_buf offset:0 atIndex:2];
      [enc setBuffer:src.start_buf offset:0 atIndex:3];
      [enc setBuffer:src.len_buf offset:0 atIndex:4];
      [enc setBuffer:dst.x_buf offset:0 atIndex:5];
      [enc setBuffer:dst.z_buf offset:0 atIndex:6];
      [enc setBuffer:dst.c_buf offset:0 atIndex:7];
      [enc setBuffer:dst.start_buf offset:0 atIndex:8];
      [enc setBuffer:dst.len_buf offset:0 atIndex:9];
      [enc setBuffer:dropped_l2_buf offset:0 atIndex:10];
      [enc setBuffer:status_buf offset:0 atIndex:11];
      [enc setBytes:&np length:sizeof(np) atIndex:12];
      [enc dispatchThreadgroups:MTLSizeMake(num_buckets, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(kTgThreads, 1, 1)];
      return;
    }

    if (const auto* n2 = std::get_if<Noise2QDepol>(&gate)) {
      NoiseParams np{};
      np.q0 = n2->a;
      np.q1 = n2->b;
      np.damping = static_cast<float>(1.0 - (16.0 / 15.0) * n2->p2);
      np.min_abs_coeff = static_cast<float>(trunc.min_abs_coeff);
      np.num_buckets = num_buckets;
      np.in_cap = src.cap;
      np.out_cap = dst.cap;
      np.in_place = in_place ? 1u : 0u;
      np.gate_idx = gate_idx_in_batch;
      np.max_weight = trunc.max_weight;
      np.preserve_zeros = preserve_zeros ? 1u : 0u;

      [enc setComputePipelineState:pso.noise_2q];
      [enc setBuffer:src.x_buf offset:0 atIndex:0];
      [enc setBuffer:src.z_buf offset:0 atIndex:1];
      [enc setBuffer:src.c_buf offset:0 atIndex:2];
      [enc setBuffer:src.start_buf offset:0 atIndex:3];
      [enc setBuffer:src.len_buf offset:0 atIndex:4];
      [enc setBuffer:dst.x_buf offset:0 atIndex:5];
      [enc setBuffer:dst.z_buf offset:0 atIndex:6];
      [enc setBuffer:dst.c_buf offset:0 atIndex:7];
      [enc setBuffer:dst.start_buf offset:0 atIndex:8];
      [enc setBuffer:dst.len_buf offset:0 atIndex:9];
      [enc setBuffer:dropped_l2_buf offset:0 atIndex:10];
      [enc setBuffer:status_buf offset:0 atIndex:11];
      [enc setBytes:&np length:sizeof(np) atIndex:12];
      [enc dispatchThreadgroups:MTLSizeMake(num_buckets, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(kTgThreads, 1, 1)];
      return;
    }

    const auto& rot = std::get<PauliRotation<W>>(gate);
    const uint32_t delta = f2.hash(rot.generator);
    const uint32_t num_blocks = (num_buckets + kScanBlock - 1u) / kScanBlock;

    ScanParams sp{};
    sp.num_buckets = num_buckets;
    sp.delta = delta;
    sp.out_cap = static_cast<uint32_t>(std::min<uint64_t>(dst.cap, 0xFFFFFFFFu));
    sp.max_tg_pair_cap = cfg.max_tg_pair_cap;
    sp.max_avg_load = kMaxAvgLoad;
    sp.split_min_avg = kSplitMinAvg;
    sp.max_buckets = allow_split_abort
                         ? std::min<uint32_t>(kMaxBuckets, uint32_t{1} << std::min<uint32_t>(kMaxHashBits, 2u * num_qubits))
                         : num_buckets;
    sp.gate_idx = gate_idx_in_batch;
    sp.num_blocks = num_blocks;
    sp.allow_tier2_skip = allow_tier2_skip ? 1u : 0u;

    [enc setComputePipelineState:rt.scan_s1];
    [enc setBuffer:src.len_buf offset:0 atIndex:0];
    [enc setBuffer:dst.start_buf offset:0 atIndex:1];
    [enc setBuffer:block_res_buf offset:0 atIndex:2];
    [enc setBuffer:block_act_buf offset:0 atIndex:3];
    [enc setBuffer:block_max_buf offset:0 atIndex:4];
    [enc setBuffer:status_buf offset:0 atIndex:5];
    [enc setBytes:&sp length:sizeof(sp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(num_blocks, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(kScanBlock, 1, 1)];

    [enc setComputePipelineState:rt.scan_s2];
    [enc setBuffer:block_res_buf offset:0 atIndex:0];
    [enc setBuffer:block_act_buf offset:0 atIndex:1];
    [enc setBuffer:block_max_buf offset:0 atIndex:2];
    [enc setBuffer:block_off_buf offset:0 atIndex:3];
    [enc setBuffer:status_buf offset:0 atIndex:4];
    [enc setBytes:&sp length:sizeof(sp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(kScanBlock, 1, 1)];

    if (num_blocks > 1u) {
      [enc setComputePipelineState:rt.scan_s3];
      [enc setBuffer:dst.start_buf offset:0 atIndex:0];
      [enc setBuffer:block_off_buf offset:0 atIndex:1];
      [enc setBuffer:status_buf offset:0 atIndex:2];
      [enc setBytes:&sp length:sizeof(sp) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(num_blocks, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(kScanBlock, 1, 1)];
    }

    RotateParams rp{};
    pack_generator(rot.generator, rp.gx, rp.gz);
    rp.ct = static_cast<float>(std::cos(rot.theta));
    rp.st = static_cast<float>(std::sin(rot.theta));
    rp.num_buckets = num_buckets;
    rp.delta = delta;
    rp.delta_ctz = (delta == 0u) ? 0u : static_cast<uint32_t>(std::countr_zero(delta));
    rp.max_weight = trunc.max_weight;
    rp.min_abs_coeff = static_cast<float>(trunc.min_abs_coeff);
    rp.max_tg_pair_cap = cfg.max_tg_pair_cap;
    rp.in_cap = src.cap;
    rp.out_cap = dst.cap;
    rp.gate_idx = gate_idx_in_batch;
    rp.preserve_zeros = preserve_zeros ? 1u : 0u;

    if (delta == 0u) {
      [enc setComputePipelineState:pso.rotate_merge_delta0];
    } else {
      [enc setComputePipelineState:pso.rotate_merge];
    }
    [enc setBuffer:src.x_buf offset:0 atIndex:0];
    [enc setBuffer:src.z_buf offset:0 atIndex:1];
    [enc setBuffer:src.c_buf offset:0 atIndex:2];
    [enc setBuffer:src.start_buf offset:0 atIndex:3];
    [enc setBuffer:src.len_buf offset:0 atIndex:4];
    [enc setBuffer:dst.x_buf offset:0 atIndex:5];
    [enc setBuffer:dst.z_buf offset:0 atIndex:6];
    [enc setBuffer:dst.c_buf offset:0 atIndex:7];
    [enc setBuffer:dst.start_buf offset:0 atIndex:8];
    [enc setBuffer:dst.len_buf offset:0 atIndex:9];
    [enc setBuffer:dropped_l2_buf offset:0 atIndex:10];
    [enc setBuffer:status_buf offset:0 atIndex:11];
    [enc setBytes:&rp length:sizeof(rp) atIndex:12];
    const uint32_t n_tgs = (delta == 0u) ? num_buckets : (num_buckets / 2u);
    [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_threads_for_width<W>(), 1, 1)];
  }

  void encode_gate(id<MTLComputeCommandEncoder> enc,
                   const Gate<W>& gate,
                   int src_idx,
                   int dst_idx,
                   bool in_place,
                   uint32_t gate_idx_in_batch,
                   const TruncationConfig& trunc,
                   bool allow_tier2_skip) {
    encode_gate_pair(enc, gate, arenas[src_idx], arenas[dst_idx], in_place,
                     gate_idx_in_batch, trunc, allow_tier2_skip, true);
  }

  void collect_telemetry(bool include_drops = true) noexcept {
    const BucketTelemetry* tp = telem_ptr();
    for (uint32_t b = 0; b < num_buckets; ++b) {
      if (include_drops) {
        truncated_l2_sq += static_cast<double>(tp[b].dropped_l2_sq);
        stats.num_dropped_terms += static_cast<std::size_t>(tp[b].dropped_cnt);
      }
      stats.total_input_terms += static_cast<uint64_t>(tp[b].in_terms);
      stats.total_output_terms += static_cast<uint64_t>(tp[b].out_terms);
    }
  }

  // Executes ONE single gate with full Tier-1 split, arena grow, and Tier-2 CPU UMA fallback.
  void execute_single_gate(const Gate<W>& gate, const TruncationConfig& trunc, bool allow_split = true) {
    if (const auto* rot = std::get_if<PauliRotation<W>>(&gate)) {
      while (true) {
        const uint32_t delta = f2.hash(rot->generator);
        const uint32_t* lens = arenas[cur].len_ptr();
        uint64_t total_act = 0u;
        uint64_t total_res = 0u;
        uint32_t max_pair = 0u;
        for (uint32_t b = 0; b < num_buckets; ++b) {
          total_act += lens[b];
          const uint32_t pi = (delta == 0u) ? lens[b] : (lens[b] + lens[b ^ delta]);
          const uint32_t rv = (delta == 0u) ? (2u * lens[b]) : pi;
          total_res += rv;
          if (pi > max_pair) max_pair = pi;
        }
        stats.peak_terms = std::max<std::size_t>(stats.peak_terms, static_cast<std::size_t>(total_act));

        const uint32_t max_b_allowed = std::min<uint32_t>(kMaxHashBits, 2u * num_qubits);
        const bool can_split = allow_split && (f2.num_bits() < max_b_allowed);
        if (can_split &&
            (total_act > uint64_t{num_buckets} * kMaxAvgLoad ||
             (max_pair > cfg.max_tg_pair_cap && total_act >= uint64_t{num_buckets} * kSplitMinAvg))) {
          if (do_bucket_split()) continue;
        }
        if (total_res > arenas[cur].cap) {
          grow_arenas(total_res);
          continue;
        }

        const int dst = (cur + 1) % 3;
        std::memset(status_ptr(), 0, sizeof(StatusFlags));
        std::memset(telem_ptr(), 0, num_buckets * sizeof(BucketTelemetry));

        @autoreleasepool {
          id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          encode_gate(enc, gate, cur, dst, false, 0u, trunc, true);
          [enc endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
          record_cmd_time(cb);
        }

        collect_telemetry();

        // Tier-2 CPU UMA fallback ONLY for overflowing pair(s).
        if (max_pair > cfg.max_tg_pair_cap) {
          if (delta == 0u) {
            for (uint32_t b = 0; b < num_buckets; ++b) {
              if (arenas[cur].len_ptr()[b] > cfg.max_tg_pair_cap) {
                cpu_fallback_rotate_pair(arenas[cur], arenas[dst], b, b, *rot, trunc);
              }
            }
          } else {
            const uint32_t low_mask = (uint32_t{1} << std::countr_zero(delta)) - 1u;
            for (uint32_t tg = 0; tg < num_buckets / 2u; ++tg) {
              const uint32_t b0 = ((tg & ~low_mask) << 1u) | (tg & low_mask);
              const uint32_t b1 = b0 ^ delta;
              if (arenas[cur].len_ptr()[b0] + arenas[cur].len_ptr()[b1] > cfg.max_tg_pair_cap) {
                cpu_fallback_rotate_pair(arenas[cur], arenas[dst], b0, b1, *rot, trunc);
              }
            }
          }
        }

        cur = dst;
        ++stats.gpu_gates;
        if (delta == 0u) ++stats.delta0_gates;
        apply_max_terms_shared(trunc.max_terms);
        stats.peak_terms = std::max<std::size_t>(stats.peak_terms, static_cast<std::size_t>(active_terms()));
        return;
      }
    }

    // Clifford or Noise gate: single in-place GPU pass.
    std::memset(status_ptr(), 0, sizeof(StatusFlags));
    std::memset(telem_ptr(), 0, num_buckets * sizeof(BucketTelemetry));
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      encode_gate(enc, gate, cur, cur, true, 0u, trunc, true);
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      record_cmd_time(cb);
    }
    collect_telemetry();
    ++stats.gpu_gates;
    apply_max_terms_shared(trunc.max_terms);
    stats.peak_terms = std::max<std::size_t>(stats.peak_terms, static_cast<std::size_t>(active_terms()));
  }

  // 3-arena zero-copy batched execution over reverse gate indices gates[rev_list[0..n-1]].
  void execute_range_batched(const std::vector<Gate<W>>& gates,
                             std::size_t start_rev_pos,
                             std::size_t end_rev_pos,
                             const TruncationConfig& trunc) {
    // Runs gates in reverse Schrodinger order: indices (start_rev_pos - 1) down to end_rev_pos.
    std::size_t pos = start_rev_pos;
    while (pos > end_rev_pos) {
      if (trunc.max_terms > 0 || cfg.batch_size <= 1u) {
        execute_single_gate(gates[pos - 1u], trunc);
        --pos;
        continue;
      }

      // Build a batch of up to cfg.batch_size rotations (plus any intervening Cliffords/Noise).
      std::vector<std::size_t> batch_gates;
      batch_gates.reserve(cfg.batch_size * 2u);
      uint32_t rot_count = 0u;
      std::size_t scan_pos = pos;
      while (scan_pos > end_rev_pos && rot_count < cfg.batch_size) {
        const std::size_t gidx = scan_pos - 1u;
        batch_gates.push_back(gidx);
        if (std::holds_alternative<PauliRotation<W>>(gates[gidx])) ++rot_count;
        --scan_pos;
      }

      const int snap = cur;
      const int ping1 = (snap + 1) % 3;
      const int ping2 = (snap + 2) % 3;
      const F2Hash snap_hash = f2;

      std::memset(status_ptr(), 0, sizeof(StatusFlags));
      std::memset(telem_ptr(), 0, num_buckets * sizeof(BucketTelemetry));

      int active = snap;
      uint32_t batch_delta0 = 0u;

      @autoreleasepool {
        id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (uint32_t bi = 0; bi < batch_gates.size(); ++bi) {
          const auto& gate = gates[batch_gates[bi]];
          if (std::holds_alternative<PauliRotation<W>>(gate)) {
            const uint32_t d = f2.hash(std::get<PauliRotation<W>>(gate).generator);
            if (d == 0u) ++batch_delta0;
            const int dst = (active == ping1) ? ping2 : ping1;
            encode_gate(enc, gate, active, dst, false, bi, trunc, false);
            active = dst;
          } else {
            // Preserve snap untouched on gate 0; in-place on ping1/ping2 thereafter.
            const bool can_inplace = (active != snap);
            const int dst = can_inplace ? active : ping1;
            encode_gate(enc, gate, active, dst, can_inplace, bi, trunc, false);
            active = dst;
          }
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        record_cmd_time(cb);
      }

      const StatusFlags st = *status_ptr();
      if (st.abort_flag == 0u) {
        cur = active;
        collect_telemetry();
        stats.gpu_gates += batch_gates.size();
        stats.delta0_gates += batch_delta0;
        const uint64_t final_act = active_terms();
        stats.peak_terms = std::max<std::size_t>(
            stats.peak_terms,
            std::max<std::size_t>(st.peak_active, static_cast<std::size_t>(final_act)));
        pos = scan_pos;

        // Compact only when severe pruning shrinks active terms >3x vs span, or span nears arena cap.
        // (Normal rotate_merge already resets span to <= 2*M_in on every rotation gate.)
        const uint64_t span = current_span();
        if (span > std::max<uint64_t>(final_act * 3u, 131072u) ||
            span > (arenas[cur].cap * 7u) / 8u) {
          do_compact();
        }
      } else {
        // Zero-waste partial commit: gates [0 .. ok_gates - 1] completed cleanly into committed_arena
        // (gate ok_gates aborted in slab_scan_stage2 before touching committed_arena or telemetry).
        const uint32_t ok_gates =
            std::min<uint32_t>(st.abort_gate, static_cast<uint32_t>(batch_gates.size()));
        int committed_arena = snap;
        f2 = snap_hash;
        uint32_t ok_delta0 = 0u;
        for (uint32_t bi = 0u; bi < ok_gates; ++bi) {
          const auto& gate = gates[batch_gates[bi]];
          if (const auto* rot = std::get_if<PauliRotation<W>>(&gate)) {
            if (f2.hash(rot->generator) == 0u) ++ok_delta0;
            committed_arena = (committed_arena == ping1) ? ping2 : ping1;
          } else {
            if (const auto* cg = std::get_if<CliffordGate>(&gate)) {
              f2.apply_clifford_inverse(*cg);
            }
            if (committed_arena == snap) committed_arena = ping1;
          }
        }
        cur = committed_arena;
        collect_telemetry();
        stats.gpu_gates += ok_gates;
        stats.delta0_gates += ok_delta0;
        stats.peak_terms = std::max<std::size_t>(stats.peak_terms, st.peak_active);

        if (ok_gates < batch_gates.size()) {
          execute_single_gate(gates[batch_gates[ok_gates]], trunc);
          pos -= (ok_gates + 1u);
        } else {
          pos -= ok_gates;
        }
      }
    }
  }
};

// CPU fallback for VJP on overflowing bucket/pair directly in shared UMA arenas.
template <std::size_t W>
void cpu_fallback_vjp_simple(const GpuArena<W>& pre,
                             const GpuArena<W>& post,
                             uint32_t b,
                             const Gate<W>& gate) {
  const uint32_t s_pre = pre.start_ptr()[b], n_pre = pre.len_ptr()[b];
  const uint32_t s_post = post.start_ptr()[b], n_post = post.len_ptr()[b];
  float* pre_adj = pre.adj_ptr();
  const float* post_adj = post.adj_ptr();

  std::vector<PauliWord<W>> post_keys(n_post);
  const std::size_t cap = std::bit_ceil(std::max<std::size_t>(16u, n_post * 5u / 2u + 8u));
  std::vector<int32_t> slots(cap, -1);
  const std::size_t mask = cap - 1u;
  for (uint32_t j = 0; j < n_post; ++j) {
    post_keys[j] = post.load_word(s_post + j);
    std::size_t sl = static_cast<std::size_t>(hash_word_cpu(post_keys[j])) & mask;
    while (slots[sl] != -1) sl = (sl + 1u) & mask;
    slots[sl] = static_cast<int32_t>(j);
  }
  auto find_post = [&](const PauliWord<W>& w) -> float {
    if (n_post == 0u) return 0.0f;
    std::size_t sl = static_cast<std::size_t>(hash_word_cpu(w)) & mask;
    while (true) {
      const int32_t idx = slots[sl];
      if (idx == -1) return 0.0f;
      if (post_keys[static_cast<std::size_t>(idx)] == w) return post_adj[s_post + idx];
      sl = (sl + 1u) & mask;
    }
  };

  for (uint32_t i = 0; i < n_pre; ++i) {
    PauliWord<W> w = pre.load_word(s_pre + i);
    double scale = 1.0;
    if (const auto* cg = std::get_if<CliffordGate>(&gate)) {
      scale = static_cast<double>(apply_clifford(w, *cg));
    } else if (const auto* n1 = std::get_if<Noise1QDepol>(&gate)) {
      scale = n1->damping(w);
    } else if (const auto* n2 = std::get_if<Noise2QDepol>(&gate)) {
      scale = n2->damping(w);
    }
    pre_adj[s_pre + i] = static_cast<float>(scale * static_cast<double>(find_post(w)));
  }
}

template <std::size_t W>
double cpu_fallback_vjp_rotate_pair(const GpuArena<W>& pre,
                                    const GpuArena<W>& post,
                                    uint32_t b0,
                                    uint32_t b1,
                                    const PauliRotation<W>& rot) {
  const bool self_paired = (b0 == b1);
  const PauliWord<W>& gen = rot.generator;
  const double ct = std::cos(rot.theta);
  const double st = std::sin(rot.theta);

  auto build_lookup = [&](uint32_t b,
                          std::vector<PauliWord<W>>& keys,
                          std::vector<int32_t>& slots,
                          std::size_t& mask) {
    const uint32_t sq = post.start_ptr()[b], nq = post.len_ptr()[b];
    keys.resize(nq);
    const std::size_t cap = std::bit_ceil(std::max<std::size_t>(16u, nq * 5u / 2u + 8u));
    slots.assign(cap, -1);
    mask = cap - 1u;
    for (uint32_t j = 0; j < nq; ++j) {
      keys[j] = post.load_word(sq + j);
      std::size_t sl = static_cast<std::size_t>(hash_word_cpu(keys[j])) & mask;
      while (slots[sl] != -1) sl = (sl + 1u) & mask;
      slots[sl] = static_cast<int32_t>(j);
    }
  };

  std::vector<PauliWord<W>> k0, k1;
  std::vector<int32_t> sl0, sl1;
  std::size_t m0 = 0, m1 = 0;
  build_lookup(b0, k0, sl0, m0);
  if (!self_paired) build_lookup(b1, k1, sl1, m1);

  const float* post_adj = post.adj_ptr();
  auto lookup = [&](uint32_t b,
                    const std::vector<PauliWord<W>>& keys,
                    const std::vector<int32_t>& slots,
                    std::size_t mask,
                    const PauliWord<W>& w) -> double {
    if (keys.empty()) return 0.0;
    const uint32_t sq = post.start_ptr()[b];
    std::size_t sl = static_cast<std::size_t>(hash_word_cpu(w)) & mask;
    while (true) {
      const int32_t idx = slots[sl];
      if (idx == -1) return 0.0;
      if (keys[static_cast<std::size_t>(idx)] == w) return static_cast<double>(post_adj[sq + idx]);
      sl = (sl + 1u) & mask;
    }
  };

  float* pre_adj = pre.adj_ptr();
  const float* pre_c = pre.c_ptr();
  double grad = 0.0;

  auto process_bucket = [&](uint32_t b_own, bool is_b1) {
    const uint32_t sp = pre.start_ptr()[b_own], np = pre.len_ptr()[b_own];
    for (uint32_t i = 0; i < np; ++i) {
      const uint32_t src = sp + i;
      const PauliWord<W> p = pre.load_word(src);
      const auto br = heisenberg_rotation_branch(gen, p);
      const double abar_p = is_b1 ? lookup(b1, k1, sl1, m1, p) : lookup(b0, k0, sl0, m0, p);
      if (br.sign == 0) {
        pre_adj[src] = static_cast<float>(abar_p);
      } else {
        const double abar_q =
            self_paired ? lookup(b0, k0, sl0, m0, br.partner)
                        : (is_b1 ? lookup(b0, k0, sl0, m0, br.partner)
                                 : lookup(b1, k1, sl1, m1, br.partner));
        const double s = static_cast<double>(br.sign);
        pre_adj[src] = static_cast<float>(ct * abar_p + s * st * abar_q);
        grad += static_cast<double>(pre_c[src]) * (-st * abar_p + s * ct * abar_q);
      }
    }
  };

  process_bucket(b0, false);
  if (!self_paired) process_bucket(b1, true);
  return grad;
}

}  // namespace

bool metal_is_available() noexcept { return MetalRuntime::instance().available(); }

std::string metal_device_name() {
  auto& rt = MetalRuntime::instance();
  if (!rt.available()) return "unavailable";
  return std::string([[rt.device name] UTF8String]);
}

template <std::size_t W>
PropagateResult<W, float> propagate_metal(const PauliSum<W, float>& obs,
                                          const Circuit<W>& circuit,
                                          const TruncationConfig& trunc,
                                          InitialState init_state,
                                          const MetalConfig& cfg) {
  validate_metal_truncation(trunc);
  if (circuit.gates.empty() || obs.empty()) {
    auto copy = obs;
    const double exp_val = copy.expectation(init_state);
    PropagationStats st{};
    st.peak_terms = copy.size();
    st.final_terms = copy.size();
    return PropagateResult<W, float>{exp_val, std::move(copy), st};
  }

  // Zero-overhead UMA CPU->GPU handoff: runs identical single-loop CPU path until active >= gpu_threshold.
  if (cfg.gpu_threshold > 0 && obs.size() < cfg.gpu_threshold) {
    auto pref = propagate_cpu_prefix(obs, circuit, trunc, cfg.gpu_threshold);
    if (pref.remaining_gates == 0 || pref.observable.empty()) {
      const double exp_val = pref.observable.expectation(init_state);
      return PropagateResult<W, float>{exp_val, std::move(pref.observable), pref.stats};
    }
    MetalSession<W> session(circuit.num_qubits, cfg);
    session.truncated_l2_sq = pref.stats.truncated_l2_norm * pref.stats.truncated_l2_norm;
    session.stats.peak_terms = pref.stats.peak_terms;
    session.stats.num_dropped_terms = pref.stats.num_dropped_terms;
    const uint32_t init_bits = choose_initial_bits<W>(circuit.num_qubits, pref.observable.size(), cfg);
    session.upload_from_cpu(pref.observable, init_bits);
    session.execute_range_batched(circuit.gates, pref.remaining_gates, 0u, trunc);

    auto final_obs = session.download_to_cpu();
    const double exp_val = final_obs.expectation(init_state);
    session.stats.final_terms = final_obs.size();
    session.stats.truncated_l2_norm = std::sqrt(session.truncated_l2_sq);
    return PropagateResult<W, float>{exp_val, std::move(final_obs), session.stats};
  }

  MetalSession<W> session(circuit.num_qubits, cfg);
  const uint32_t init_bits = choose_initial_bits<W>(circuit.num_qubits, obs.size(), cfg);
  session.upload_from_cpu(obs, init_bits);
  session.execute_range_batched(circuit.gates, circuit.gates.size(), 0u, trunc);

  auto final_obs = session.download_to_cpu();
  const double exp_val = final_obs.expectation(init_state);
  session.stats.final_terms = final_obs.size();
  session.stats.truncated_l2_norm = std::sqrt(session.truncated_l2_sq);
  return PropagateResult<W, float>{exp_val, std::move(final_obs), session.stats};
}

template <std::size_t W>
GradResult propagate_with_grad_metal(const PauliSum<W, float>& obs,
                                     const Circuit<W>& circuit,
                                     const TruncationConfig& trunc,
                                     InitialState init_state,
                                     std::size_t checkpoint_stride,
                                     const MetalConfig& raw_cfg) {
  validate_metal_truncation(trunc);
  MetalConfig cfg = raw_cfg;
  cfg.max_tg_pair_cap = std::min<uint32_t>(cfg.max_tg_pair_cap, kMaxTgPairHardCap);
  const std::size_t L = circuit.gates.size();
  const bool check_only_tagged = (circuit.num_params > 0);
  std::size_t num_rot = 0;
  std::vector<int32_t> rot_idx(L, -1);
  for (std::size_t g = 0; g < L; ++g) {
    if (const auto* rot = std::get_if<PauliRotation<W>>(&circuit.gates[g])) {
      if (!check_only_tagged || rot->param_index >= 0) {
        validate_metal_ad_angle(rot->theta);
      }
      rot_idx[g] = static_cast<int32_t>(num_rot++);
    }
  }

  GradResult res;
  res.grad_gates.assign(num_rot, 0.0);
  res.grad_params.assign(circuit.num_params, 0.0);
  if (L == 0 || obs.empty()) {
    res.expectation = obs.expectation(init_state);
    res.stats.peak_terms = obs.size();
    res.stats.final_terms = obs.size();
    return res;
  }

  // Cap GPU replay window at 48 gates so pooled replay arenas stay bounded & 100% batched.
  constexpr std::size_t kMaxGpuSeg = 48u;
  const std::size_t raw_stride =
      (checkpoint_stride > 0)
          ? checkpoint_stride
          : std::max<std::size_t>(1u, static_cast<std::size_t>(std::ceil(std::sqrt(static_cast<double>(L)))));
  const std::size_t stride = std::min<std::size_t>(raw_stride, kMaxGpuSeg);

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

  // Forward pass across segments (last -> first) using ONE persistent MetalSession once on GPU.
  std::vector<PauliSum<W, float>> ckpts(segs.size());
  std::vector<std::size_t> seg_peaks(segs.size(), 0u);
  PauliSum<W, float> cur_state = obs;
  double total_l2_sq = 0.0;

  std::unique_ptr<MetalSession<W>> fwd_gpu;
  bool on_gpu = false;

  for (std::size_t s_rev = segs.size(); s_rev > 0; --s_rev) {
    const std::size_t s = s_rev - 1u;
    if (!on_gpu) {
      ckpts[s] = cur_state;
      Circuit<W> seg_c(circuit.num_qubits);
      seg_c.gates.assign(circuit.gates.begin() + static_cast<std::ptrdiff_t>(segs[s].lo),
                         circuit.gates.begin() + static_cast<std::ptrdiff_t>(segs[s].hi));
      auto pref = propagate_cpu_prefix(cur_state, seg_c, trunc, cfg.gpu_threshold, preserve_zeros);
      seg_peaks[s] = pref.stats.peak_terms;
      res.stats.peak_terms = std::max(res.stats.peak_terms, pref.stats.peak_terms);
      res.stats.num_dropped_terms += pref.stats.num_dropped_terms;
      total_l2_sq += pref.stats.truncated_l2_norm * pref.stats.truncated_l2_norm;
      cur_state = std::move(pref.observable);

      if (pref.remaining_gates > 0 && !cur_state.empty()) {
        on_gpu = true;
        fwd_gpu = std::make_unique<MetalSession<W>>(circuit.num_qubits, cfg);
        fwd_gpu->preserve_zeros = preserve_zeros;
        const uint32_t init_bits = choose_initial_bits<W>(circuit.num_qubits, cur_state.size(), cfg);
        fwd_gpu->upload_from_cpu(cur_state, init_bits);
        fwd_gpu->stats.peak_terms = cur_state.size();
        fwd_gpu->execute_range_batched(seg_c.gates, pref.remaining_gates, 0u, trunc);
        seg_peaks[s] = std::max(seg_peaks[s], fwd_gpu->stats.peak_terms);
      }
    } else {
      ckpts[s] = fwd_gpu->download_to_cpu();
      const std::size_t prev_peak = fwd_gpu->stats.peak_terms;
      fwd_gpu->stats.peak_terms = ckpts[s].size();
      fwd_gpu->execute_range_batched(circuit.gates, segs[s].hi, segs[s].lo, trunc);
      seg_peaks[s] = fwd_gpu->stats.peak_terms;
      fwd_gpu->stats.peak_terms = std::max(prev_peak, seg_peaks[s]);
    }
  }

  if (on_gpu) {
    cur_state = fwd_gpu->download_to_cpu();
    res.stats.peak_terms = std::max(res.stats.peak_terms, fwd_gpu->stats.peak_terms);
    res.stats.num_dropped_terms += fwd_gpu->stats.num_dropped_terms;
    total_l2_sq += fwd_gpu->truncated_l2_sq;
    res.stats.gpu_gates += fwd_gpu->stats.gpu_gates;
    res.stats.delta0_gates += fwd_gpu->stats.delta0_gates;
    res.stats.cpu_fallback_pairs += fwd_gpu->stats.cpu_fallback_pairs;
    res.stats.bucket_splits += fwd_gpu->stats.bucket_splits;
    res.stats.peak_buckets = std::max(res.stats.peak_buckets, fwd_gpu->stats.peak_buckets);
    res.stats.total_input_terms += fwd_gpu->stats.total_input_terms;
    res.stats.total_output_terms += fwd_gpu->stats.total_output_terms;
    res.stats.kernel_time_ms += fwd_gpu->stats.kernel_time_ms;
    fwd_gpu.reset();
  }

  res.expectation = cur_state.expectation(init_state);
  res.stats.final_terms = cur_state.size();
  res.stats.truncated_l2_norm = std::sqrt(total_l2_sq);

  // If entire forward run stayed below gpu_threshold, delegate cleanly to zero-overhead CPU AD!
  if (!on_gpu) {
    return propagate_with_grad(obs, circuit, trunc, init_state, GradMode::Checkpointed, checkpoint_stride);
  }

  // Adjoint operator represented as PauliSum<W, float> between segment boundaries.
  std::vector<PauliWord<W>> adj_w;
  std::vector<float> adj_c;
  adj_w.reserve(cur_state.size());
  adj_c.reserve(cur_state.size());
  for (std::size_t i = 0; i < cur_state.size(); ++i) {
    if (cur_state.words()[i].overlap(init_state) != 0) {
      adj_w.push_back(cur_state.words()[i]);
      adj_c.push_back(1.0f);
    }
  }
  PauliSum<W, float> cur_adj = PauliSum<W, float>::from_unique(std::move(adj_w), std::move(adj_c));

  auto& rt = MetalRuntime::instance();
  const auto& pso = rt.wp[width_index<W>()];

  // Memory-budgeted reusable GPU arena pool allocated ONCE across all backward segments.
  // Each arena holds x_buf + z_buf (16*W B/slot) + c_buf (4 B/slot) + adj_buf (4 B/slot) + bucket arrays.
  const std::size_t global_peak = std::max<std::size_t>(res.stats.peak_terms, 64u);
  const uint32_t pool_bits = choose_initial_bits<W>(circuit.num_qubits, global_peak, cfg);
  const uint32_t pool_P = uint32_t{1} << pool_bits;
  const uint64_t pool_cap = std::max<uint64_t>(4096u, static_cast<uint64_t>(global_peak) * 2u + 4096u);
  const uint64_t est_arena_bytes =
      pool_cap * (uint64_t{16u} * W + 8u) + uint64_t{std::max<uint32_t>(pool_P, 64u)} * 8u;
  const uint64_t budget_bytes =
      static_cast<uint64_t>(std::max<std::size_t>(cfg.ad_memory_budget_mb, 1u)) * (1024ULL * 1024ULL);
  const uint64_t max_arenas = budget_bytes / std::max<uint64_t>(est_arena_bytes, 1u);
  const std::size_t max_win_by_mem =
      (max_arenas >= 2u) ? static_cast<std::size_t>(max_arenas - 1u) : std::size_t{1u};
  const std::size_t win_cap = std::clamp<std::size_t>(
      max_win_by_mem, std::size_t{1u}, std::min<std::size_t>(stride, kMaxGpuSeg));

  std::vector<GpuArena<W>> pool(win_cap + 1u);
  for (std::size_t i = 0; i <= win_cap; ++i) {
    pool[i].allocate(rt.device, pool_cap, pool_P, true);
  }
  MetalSession<W> replay_sess(circuit.num_qubits, cfg);
  replay_sess.preserve_zeros = preserve_zeros;
  replay_sess.num_buckets = pool_P;
  replay_sess.ensure_scratch_for_buckets(pool_P);
  id<MTLBuffer> shared_grad_buf =
      [rt.device newBufferWithLength:(std::max<std::size_t>(1u, win_cap) * pool_P * sizeof(float))
                             options:MTLResourceStorageModeShared];

  auto upload_into_arena = [&](GpuArena<W>& dst, const PauliSum<W, float>& src, const F2Hash& h) {
    const uint32_t P = pool_P;
    uint32_t* starts = dst.start_ptr();
    uint32_t* lens = dst.len_ptr();
    std::memset(lens, 0, P * sizeof(uint32_t));
    std::vector<uint32_t> hashes(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
      const uint32_t b = h.hash(src.words()[i]);
      hashes[i] = b;
      ++lens[b];
    }
    uint32_t acc = 0u;
    for (uint32_t b = 0; b < P; ++b) {
      starts[b] = acc;
      acc += lens[b];
    }
    std::vector<uint32_t> cursors(starts, starts + P);
    float* cp = dst.c_ptr();
    for (std::size_t i = 0; i < src.size(); ++i) {
      const uint32_t pos_i = cursors[hashes[i]]++;
      dst.store_word(pos_i, src.words()[i]);
      cp[pos_i] = src.coeffs()[i];
    }
  };

  auto download_arena = [&](const GpuArena<W>& a) -> PauliSum<W, float> {
    const uint32_t P = pool_P;
    const uint32_t* st = a.start_ptr();
    const uint32_t* ln = a.len_ptr();
    const float* cp = a.c_ptr();
    std::size_t tot = 0u;
    for (uint32_t b = 0; b < P; ++b) tot += ln[b];
    std::vector<PauliWord<W>> ws;
    std::vector<float> cs;
    ws.reserve(tot);
    cs.reserve(tot);
    for (uint32_t b = 0; b < P; ++b) {
      for (uint32_t i = 0; i < ln[b]; ++i) {
        ws.push_back(a.load_word(st[b] + i));
        cs.push_back(cp[st[b] + i]);
      }
    }
    return PauliSum<W, float>::from_unique(std::move(ws), std::move(cs));
  };

  // Executes replay + backward VJP for a single GPU window [wlo, whi) with (whi - wlo) <= win_cap.
  auto run_gpu_window = [&](std::size_t wlo, std::size_t whi, PauliSum<W, float> win_ckpt) {
    const std::size_t wlen = whi - wlo;
    const uint32_t P = pool_P;
    replay_sess.f2 = F2Hash::random(circuit.num_qubits, pool_bits, cfg.hash_seed);
    replay_sess.num_buckets = P;

    upload_into_arena(pool[wlen], win_ckpt, replay_sess.f2);
    std::vector<F2Hash> pre_hashes(wlen);
    bool batched_replay_ok = false;

    if (trunc.max_terms == 0) {
      const F2Hash start_f2 = replay_sess.f2;
      std::memset(replay_sess.status_ptr(), 0, sizeof(StatusFlags));
      std::memset(replay_sess.telem_ptr(), 0, P * sizeof(BucketTelemetry));
      @autoreleasepool {
        id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (std::size_t g = whi; g > wlo; --g) {
          const std::size_t local = (g - 1u) - wlo;
          pre_hashes[local] = replay_sess.f2;
          replay_sess.encode_gate_pair(
              enc, circuit.gates[g - 1u], pool[local + 1u], pool[local], false,
              static_cast<uint32_t>(whi - g), trunc, false, false);
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        const double t0 = [cb GPUStartTime], t1 = [cb GPUEndTime];
        if (t1 > t0) res.stats.kernel_time_ms += (t1 - t0) * 1000.0;
      }
      if (replay_sess.status_ptr()->abort_flag == 0u) {
        batched_replay_ok = true;
        const BucketTelemetry* tp = replay_sess.telem_ptr();
        for (uint32_t b = 0; b < P; ++b) {
          res.stats.total_input_terms += static_cast<uint64_t>(tp[b].in_terms);
          res.stats.total_output_terms += static_cast<uint64_t>(tp[b].out_terms);
        }
      } else {
        replay_sess.f2 = start_f2;
      }
    }

    if (!batched_replay_ok) {
      // Safe fallback for Tier-2 overflow or max_terms truncation inside replay.
      MetalSession<W> fallback_replay(circuit.num_qubits, cfg);
      fallback_replay.preserve_zeros = preserve_zeros;
      fallback_replay.upload_with_hash(win_ckpt, replay_sess.f2);
      auto copy_compact = [&](const GpuArena<W>& src, GpuArena<W>& dst) {
        const uint32_t* sl = src.len_ptr();
        const uint32_t* ss = src.start_ptr();
        uint64_t tot = 0u;
        for (uint32_t b = 0; b < P; ++b) tot += sl[b];
        if (tot > dst.cap) dst.allocate(rt.device, std::bit_ceil(tot * 2u + 1024u), P, true);
        uint32_t* ds = dst.start_ptr();
        uint32_t* dl = dst.len_ptr();
        float* dc = dst.c_ptr();
        const float* sc = src.c_ptr();
        uint32_t acc = 0u;
        for (uint32_t b = 0; b < P; ++b) {
          ds[b] = acc;
          dl[b] = sl[b];
          for (uint32_t i = 0; i < sl[b]; ++i) {
            dst.store_word(acc + i, src.load_word(ss[b] + i));
            dc[acc + i] = sc[ss[b] + i];
          }
          acc += sl[b];
        }
      };
      copy_compact(fallback_replay.arenas[fallback_replay.cur], pool[wlen]);
      for (std::size_t g = whi; g > wlo; --g) {
        const std::size_t local = (g - 1u) - wlo;
        pre_hashes[local] = fallback_replay.f2;
        fallback_replay.execute_single_gate(circuit.gates[g - 1u], trunc, false);
        copy_compact(fallback_replay.arenas[fallback_replay.cur], pool[local]);
      }
      replay_sess.f2 = fallback_replay.f2;
      res.stats.total_input_terms += fallback_replay.stats.total_input_terms;
      res.stats.total_output_terms += fallback_replay.stats.total_output_terms;
      res.stats.kernel_time_ms += fallback_replay.stats.kernel_time_ms;
      res.stats.cpu_fallback_pairs += fallback_replay.stats.cpu_fallback_pairs;
    }
    win_ckpt.clear();

    // Seed pool[0].adj_buf from cur_adj via per-bucket matching (using final replay_sess.f2).
    {
      auto& a0 = pool[0];
      std::memset(a0.adj_ptr(), 0, a0.cap * sizeof(float));
      if (!cur_adj.empty()) {
        std::vector<std::vector<std::size_t>> b_items(P);
        for (std::size_t i = 0; i < cur_adj.size(); ++i) {
          b_items[replay_sess.f2.hash(cur_adj.words()[i])].push_back(i);
        }
        const uint32_t* s0 = a0.start_ptr();
        const uint32_t* l0 = a0.len_ptr();
        float* adj0 = a0.adj_ptr();
        for (uint32_t b = 0; b < P; ++b) {
          if (b_items[b].empty() || l0[b] == 0u) continue;
          const auto& items = b_items[b];
          const std::size_t cap = std::bit_ceil(std::max<std::size_t>(16u, items.size() * 5u / 2u + 8u));
          std::vector<int32_t> sl(cap, -1);
          const std::size_t mask = cap - 1u;
          for (std::size_t idx : items) {
            std::size_t k = static_cast<std::size_t>(hash_word_cpu(cur_adj.words()[idx])) & mask;
            while (sl[k] != -1) k = (k + 1u) & mask;
            sl[k] = static_cast<int32_t>(idx);
          }
          for (uint32_t i = 0; i < l0[b]; ++i) {
            const PauliWord<W> w = a0.load_word(s0[b] + i);
            std::size_t k = static_cast<std::size_t>(hash_word_cpu(w)) & mask;
            while (sl[k] != -1) {
              const auto j = static_cast<std::size_t>(sl[k]);
              if (cur_adj.words()[j] == w) {
                adj0[s0[b] + i] = cur_adj.coeffs()[j];
                break;
              }
              k = (k + 1u) & mask;
            }
          }
        }
      }
    }

    // Backward VJP across window (local = 0 .. wlen - 1) on Metal GPU (+ Tier-2 CPU fallback).
    bool any_overflow_in_seg = false;
    std::size_t seg_rot_count = 0;
    for (std::size_t local = 0; local < wlen; ++local) {
      const auto& post = pool[local];
      const auto& pre = pool[local + 1u];
      for (uint32_t b = 0; b < P; ++b) {
        if (post.len_ptr()[b] > cfg.max_tg_pair_cap) {
          any_overflow_in_seg = true;
        } else {
          res.stats.total_input_terms += static_cast<uint64_t>(pre.len_ptr()[b]);
          res.stats.total_output_terms += static_cast<uint64_t>(post.len_ptr()[b]);
        }
      }
      if (std::holds_alternative<PauliRotation<W>>(circuit.gates[wlo + local])) ++seg_rot_count;
    }

    if (!any_overflow_in_seg) {
      // Fast path: encode ALL wlen backward VJP kernels into ONE single MTLCommandBuffer!
      id<MTLBuffer> grad_buf = shared_grad_buf;
      std::vector<std::tuple<std::size_t, std::size_t, uint32_t>> rot_slices;
      rot_slices.reserve(seg_rot_count);

      @autoreleasepool {
        id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        std::size_t r_local = 0;
        for (std::size_t local = 0; local < wlen; ++local) {
          const std::size_t g = wlo + local;
          const auto& post = pool[local];
          const auto& pre = pool[local + 1u];
          const auto& gate = circuit.gates[g];

          if (const auto* rot = std::get_if<PauliRotation<W>>(&gate)) {
            const uint32_t delta = pre_hashes[local].hash(rot->generator);
            VjpRotateParams vp{};
            pack_generator(rot->generator, vp.gx, vp.gz);
            vp.ct = static_cast<float>(std::cos(rot->theta));
            vp.st = static_cast<float>(std::sin(rot->theta));
            vp.num_buckets = P;
            vp.delta = delta;
            vp.delta_ctz = (delta == 0u) ? 0u : static_cast<uint32_t>(std::countr_zero(delta));
            vp.max_tg_pair_cap = cfg.max_tg_pair_cap;
            vp.pre_cap = pre.cap;
            vp.post_cap = post.cap;
            const uint32_t n_tgs = (delta == 0u) ? P : (P / 2u);
            const NSUInteger grad_off = static_cast<NSUInteger>(r_local * P * sizeof(float));

            [enc setComputePipelineState:(delta == 0u ? pso.vjp_rotate_delta0 : pso.vjp_rotate)];
            [enc setBuffer:pre.x_buf offset:0 atIndex:0];
            [enc setBuffer:pre.z_buf offset:0 atIndex:1];
            [enc setBuffer:pre.c_buf offset:0 atIndex:2];
            [enc setBuffer:pre.start_buf offset:0 atIndex:3];
            [enc setBuffer:pre.len_buf offset:0 atIndex:4];
            [enc setBuffer:post.x_buf offset:0 atIndex:5];
            [enc setBuffer:post.z_buf offset:0 atIndex:6];
            [enc setBuffer:post.adj_buf offset:0 atIndex:7];
            [enc setBuffer:post.start_buf offset:0 atIndex:8];
            [enc setBuffer:post.len_buf offset:0 atIndex:9];
            [enc setBuffer:pre.adj_buf offset:0 atIndex:10];
            [enc setBuffer:grad_buf offset:grad_off atIndex:11];
            [enc setBytes:&vp length:sizeof(vp) atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(kTgThreads, 1, 1)];
            rot_slices.emplace_back(static_cast<std::size_t>(rot_idx[g]), r_local, n_tgs);
            ++r_local;
          } else {
            VjpSimpleParams sp{};
            id<MTLComputePipelineState> kernel = nil;
            if (const auto* cg = std::get_if<CliffordGate>(&gate)) {
              sp.op_type = static_cast<uint32_t>(cg->type);
              sp.q0 = cg->q0;
              sp.q1 = cg->q1;
              kernel = pso.vjp_clifford;
            } else if (const auto* n1 = std::get_if<Noise1QDepol>(&gate)) {
              sp.q0 = n1->q;
              sp.damping = static_cast<float>(1.0 - (4.0 / 3.0) * n1->p1);
              kernel = pso.vjp_noise_1q;
            } else if (const auto* n2 = std::get_if<Noise2QDepol>(&gate)) {
              sp.q0 = n2->a;
              sp.q1 = n2->b;
              sp.damping = static_cast<float>(1.0 - (16.0 / 15.0) * n2->p2);
              kernel = pso.vjp_noise_2q;
            }
            sp.num_buckets = P;
            sp.max_tg_pair_cap = cfg.max_tg_pair_cap;
            sp.pre_cap = pre.cap;
            sp.post_cap = post.cap;

            [enc setComputePipelineState:kernel];
            [enc setBuffer:pre.x_buf offset:0 atIndex:0];
            [enc setBuffer:pre.z_buf offset:0 atIndex:1];
            [enc setBuffer:pre.start_buf offset:0 atIndex:2];
            [enc setBuffer:pre.len_buf offset:0 atIndex:3];
            [enc setBuffer:post.x_buf offset:0 atIndex:4];
            [enc setBuffer:post.z_buf offset:0 atIndex:5];
            [enc setBuffer:post.adj_buf offset:0 atIndex:6];
            [enc setBuffer:post.start_buf offset:0 atIndex:7];
            [enc setBuffer:post.len_buf offset:0 atIndex:8];
            [enc setBuffer:pre.adj_buf offset:0 atIndex:9];
            [enc setBytes:&sp length:sizeof(sp) atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(P, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(kTgThreads, 1, 1)];
          }
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        const double t0 = [cb GPUStartTime], t1 = [cb GPUEndTime];
        if (t1 > t0) res.stats.kernel_time_ms += (t1 - t0) * 1000.0;
      }

      const float* gp = static_cast<const float*>([grad_buf contents]);
      for (const auto& [r_global, r_local, n_tgs] : rot_slices) {
        double grad_acc = 0.0;
        const float* slice = gp + r_local * P;
        for (uint32_t tg = 0; tg < n_tgs; ++tg) grad_acc += static_cast<double>(slice[tg]);
        res.grad_gates[r_global] = grad_acc;
      }
    } else {
      // Tier-2 overflow path: per-gate GPU + CPU UMA fallback on overflowing buckets/pairs.
      id<MTLBuffer> grad_buf = shared_grad_buf;
      for (std::size_t local = 0; local < wlen; ++local) {
        const std::size_t g = wlo + local;
        const auto& post = pool[local];
        const auto& pre = pool[local + 1u];
        const auto& gate = circuit.gates[g];

        uint32_t max_post_b = 0u;
        for (uint32_t b = 0; b < P; ++b) max_post_b = std::max(max_post_b, post.len_ptr()[b]);

        if (const auto* rot = std::get_if<PauliRotation<W>>(&gate)) {
          const uint32_t delta = pre_hashes[local].hash(rot->generator);
          VjpRotateParams vp{};
          pack_generator(rot->generator, vp.gx, vp.gz);
          vp.ct = static_cast<float>(std::cos(rot->theta));
          vp.st = static_cast<float>(std::sin(rot->theta));
          vp.num_buckets = P;
          vp.delta = delta;
          vp.delta_ctz = (delta == 0u) ? 0u : static_cast<uint32_t>(std::countr_zero(delta));
          vp.max_tg_pair_cap = cfg.max_tg_pair_cap;
          vp.pre_cap = pre.cap;
          vp.post_cap = post.cap;

          const uint32_t n_tgs = (delta == 0u) ? P : (P / 2u);
          @autoreleasepool {
            id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:(delta == 0u ? pso.vjp_rotate_delta0 : pso.vjp_rotate)];
            [enc setBuffer:pre.x_buf offset:0 atIndex:0];
            [enc setBuffer:pre.z_buf offset:0 atIndex:1];
            [enc setBuffer:pre.c_buf offset:0 atIndex:2];
            [enc setBuffer:pre.start_buf offset:0 atIndex:3];
            [enc setBuffer:pre.len_buf offset:0 atIndex:4];
            [enc setBuffer:post.x_buf offset:0 atIndex:5];
            [enc setBuffer:post.z_buf offset:0 atIndex:6];
            [enc setBuffer:post.adj_buf offset:0 atIndex:7];
            [enc setBuffer:post.start_buf offset:0 atIndex:8];
            [enc setBuffer:post.len_buf offset:0 atIndex:9];
            [enc setBuffer:pre.adj_buf offset:0 atIndex:10];
            [enc setBuffer:grad_buf offset:0 atIndex:11];
            [enc setBytes:&vp length:sizeof(vp) atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(kTgThreads, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            const double t0 = [cb GPUStartTime], t1 = [cb GPUEndTime];
            if (t1 > t0) res.stats.kernel_time_ms += (t1 - t0) * 1000.0;
          }

          double grad_acc = 0.0;
          const float* gp = static_cast<const float*>([grad_buf contents]);
          for (uint32_t tg = 0; tg < n_tgs; ++tg) grad_acc += static_cast<double>(gp[tg]);

          if (max_post_b > cfg.max_tg_pair_cap) {
            if (delta == 0u) {
              for (uint32_t b = 0; b < P; ++b) {
                if (post.len_ptr()[b] > cfg.max_tg_pair_cap) {
                  ++res.stats.cpu_fallback_pairs;
                  grad_acc += cpu_fallback_vjp_rotate_pair(pre, post, b, b, *rot);
                }
              }
            } else {
              const uint32_t low_mask = (uint32_t{1} << std::countr_zero(delta)) - 1u;
              for (uint32_t tg = 0; tg < P / 2u; ++tg) {
                const uint32_t b0 = ((tg & ~low_mask) << 1u) | (tg & low_mask);
                const uint32_t b1 = b0 ^ delta;
                if (post.len_ptr()[b0] > cfg.max_tg_pair_cap ||
                    post.len_ptr()[b1] > cfg.max_tg_pair_cap) {
                  ++res.stats.cpu_fallback_pairs;
                  grad_acc += cpu_fallback_vjp_rotate_pair(pre, post, b0, b1, *rot);
                }
              }
            }
          }
          res.grad_gates[static_cast<std::size_t>(rot_idx[g])] = grad_acc;
        } else {
          VjpSimpleParams sp{};
          id<MTLComputePipelineState> kernel = nil;
          if (const auto* cg = std::get_if<CliffordGate>(&gate)) {
            sp.op_type = static_cast<uint32_t>(cg->type);
            sp.q0 = cg->q0;
            sp.q1 = cg->q1;
            kernel = pso.vjp_clifford;
          } else if (const auto* n1 = std::get_if<Noise1QDepol>(&gate)) {
            sp.q0 = n1->q;
            sp.damping = static_cast<float>(1.0 - (4.0 / 3.0) * n1->p1);
            kernel = pso.vjp_noise_1q;
          } else if (const auto* n2 = std::get_if<Noise2QDepol>(&gate)) {
            sp.q0 = n2->a;
            sp.q1 = n2->b;
            sp.damping = static_cast<float>(1.0 - (16.0 / 15.0) * n2->p2);
            kernel = pso.vjp_noise_2q;
          }
          sp.num_buckets = P;
          sp.max_tg_pair_cap = cfg.max_tg_pair_cap;
          sp.pre_cap = pre.cap;
          sp.post_cap = post.cap;

          @autoreleasepool {
            id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:kernel];
            [enc setBuffer:pre.x_buf offset:0 atIndex:0];
            [enc setBuffer:pre.z_buf offset:0 atIndex:1];
            [enc setBuffer:pre.start_buf offset:0 atIndex:2];
            [enc setBuffer:pre.len_buf offset:0 atIndex:3];
            [enc setBuffer:post.x_buf offset:0 atIndex:4];
            [enc setBuffer:post.z_buf offset:0 atIndex:5];
            [enc setBuffer:post.adj_buf offset:0 atIndex:6];
            [enc setBuffer:post.start_buf offset:0 atIndex:7];
            [enc setBuffer:post.len_buf offset:0 atIndex:8];
            [enc setBuffer:pre.adj_buf offset:0 atIndex:9];
            [enc setBytes:&sp length:sizeof(sp) atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(P, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(kTgThreads, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            const double t0 = [cb GPUStartTime], t1 = [cb GPUEndTime];
            if (t1 > t0) res.stats.kernel_time_ms += (t1 - t0) * 1000.0;
          }

          if (max_post_b > cfg.max_tg_pair_cap) {
            for (uint32_t b = 0; b < P; ++b) {
              if (post.len_ptr()[b] > cfg.max_tg_pair_cap) {
                ++res.stats.cpu_fallback_pairs;
                cpu_fallback_vjp_simple(pre, post, b, gate);
              }
            }
          }
        }
      }
    }

    // Export boundary adjoint from pool[wlen] to cur_adj for next window/segment.
    {
      const auto& top = pool[wlen];
      const uint32_t* st = top.start_ptr();
      const uint32_t* ln = top.len_ptr();
      const float* ap = top.adj_ptr();
      std::vector<PauliWord<W>> nw;
      std::vector<float> nc;
      for (uint32_t b = 0; b < P; ++b) {
        for (uint32_t i = 0; i < ln[b]; ++i) {
          const float v = ap[st[b] + i];
          if (v != 0.0f) {
            nw.push_back(top.load_word(st[b] + i));
            nc.push_back(v);
          }
        }
      }
      cur_adj = PauliSum<W, float>::from_unique(std::move(nw), std::move(nc));
    }
  };

  // Backward pass across segments (0 -> S-1).
  for (std::size_t s = 0; s < segs.size(); ++s) {
    const std::size_t lo = segs[s].lo;
    const std::size_t hi = segs[s].hi;
    const std::size_t seg_len = hi - lo;

    // Small-front UMA shortcut: CPU FP32 VJP when peak < gpu_threshold.
    if (seg_peaks[s] < cfg.gpu_threshold) {
      std::vector<PauliSum<W, float>> seg_states(seg_len + 1u);
      seg_states[seg_len] = std::move(ckpts[s]);
      for (std::size_t g = hi; g > lo; --g) {
        const std::size_t local = (g - 1u) - lo;
        Circuit<W> one(circuit.num_qubits);
        one.gates.push_back(circuit.gates[g - 1u]);
        seg_states[local] = propagate_cpu_prefix(
                                seg_states[local + 1u], one, trunc,
                                std::numeric_limits<std::size_t>::max(), preserve_zeros)
                                .observable;
      }

      // Align cur_adj to seg_states[0] via flat lookup.
      auto align_adj = [&](const PauliSum<W, float>& target,
                           const PauliSum<W, float>& adj_src) -> std::vector<float> {
        std::vector<float> out(target.size(), 0.0f);
        if (adj_src.empty() || target.empty()) return out;
        const std::size_t cap = std::bit_ceil(std::max<std::size_t>(16u, adj_src.size() * 5u / 2u + 8u));
        std::vector<int32_t> sl(cap, -1);
        const std::size_t mask = cap - 1u;
        for (std::size_t i = 0; i < adj_src.size(); ++i) {
          std::size_t k = static_cast<std::size_t>(hash_word_cpu(adj_src.words()[i])) & mask;
          while (sl[k] != -1) k = (k + 1u) & mask;
          sl[k] = static_cast<int32_t>(i);
        }
        for (std::size_t i = 0; i < target.size(); ++i) {
          std::size_t k = static_cast<std::size_t>(hash_word_cpu(target.words()[i])) & mask;
          while (sl[k] != -1) {
            const auto j = static_cast<std::size_t>(sl[k]);
            if (adj_src.words()[j] == target.words()[i]) {
              out[i] = adj_src.coeffs()[j];
              break;
            }
            k = (k + 1u) & mask;
          }
        }
        return out;
      };

      std::vector<float> adj_v = align_adj(seg_states[0], cur_adj);
      for (std::size_t local = 0; local < seg_len; ++local) {
        const std::size_t g = lo + local;
        const auto& post = seg_states[local];
        const auto& pre = seg_states[local + 1u];
        const std::size_t cap = std::bit_ceil(std::max<std::size_t>(16u, post.size() * 5u / 2u + 8u));
        std::vector<int32_t> sl(cap, -1);
        const std::size_t mask = cap - 1u;
        for (std::size_t j = 0; j < post.size(); ++j) {
          std::size_t k = static_cast<std::size_t>(hash_word_cpu(post.words()[j])) & mask;
          while (sl[k] != -1) k = (k + 1u) & mask;
          sl[k] = static_cast<int32_t>(j);
        }
        auto find_post = [&](const PauliWord<W>& w) -> double {
          if (post.empty()) return 0.0;
          std::size_t k = static_cast<std::size_t>(hash_word_cpu(w)) & mask;
          while (sl[k] != -1) {
            const auto j = static_cast<std::size_t>(sl[k]);
            if (post.words()[j] == w) return static_cast<double>(adj_v[j]);
            k = (k + 1u) & mask;
          }
          return 0.0;
        };

        std::vector<float> next_adj(pre.size(), 0.0f);
        const auto& gate = circuit.gates[g];
        if (const auto* cg = std::get_if<CliffordGate>(&gate)) {
          for (std::size_t i = 0; i < pre.size(); ++i) {
            auto w = pre.words()[i];
            const int8_t sign = apply_clifford(w, *cg);
            next_adj[i] = static_cast<float>(static_cast<double>(sign) * find_post(w));
          }
        } else if (const auto* n1 = std::get_if<Noise1QDepol>(&gate)) {
          for (std::size_t i = 0; i < pre.size(); ++i) {
            next_adj[i] = static_cast<float>(n1->damping(pre.words()[i]) * find_post(pre.words()[i]));
          }
        } else if (const auto* n2 = std::get_if<Noise2QDepol>(&gate)) {
          for (std::size_t i = 0; i < pre.size(); ++i) {
            next_adj[i] = static_cast<float>(n2->damping(pre.words()[i]) * find_post(pre.words()[i]));
          }
        } else {
          const auto& rot = std::get<PauliRotation<W>>(gate);
          const double ct = std::cos(rot.theta), st = std::sin(rot.theta);
          double grad_acc = 0.0;
          for (std::size_t i = 0; i < pre.size(); ++i) {
            const auto& p = pre.words()[i];
            const auto br = heisenberg_rotation_branch(rot.generator, p);
            const double ap = find_post(p);
            if (br.sign == 0) {
              next_adj[i] = static_cast<float>(ap);
            } else {
              const double aq = find_post(br.partner);
              const double sgn = static_cast<double>(br.sign);
              next_adj[i] = static_cast<float>(ct * ap + sgn * st * aq);
              grad_acc += static_cast<double>(pre.coeffs()[i]) * (-st * ap + sgn * ct * aq);
            }
          }
          res.grad_gates[static_cast<std::size_t>(rot_idx[g])] = grad_acc;
        }
        adj_v.swap(next_adj);
      }

      // Pack next boundary cur_adj from seg_states[seg_len] + adj_v.
      std::vector<PauliWord<W>> nw;
      std::vector<float> nc;
      nw.reserve(seg_states[seg_len].size());
      nc.reserve(seg_states[seg_len].size());
      for (std::size_t i = 0; i < seg_states[seg_len].size(); ++i) {
        if (adj_v[i] != 0.0f) {
          nw.push_back(seg_states[seg_len].words()[i]);
          nc.push_back(adj_v[i]);
        }
      }
      cur_adj = PauliSum<W, float>::from_unique(std::move(nw), std::move(nc));
      continue;
    }

    if (seg_len <= win_cap) {
      run_gpu_window(lo, hi, std::move(ckpts[s]));
      continue;
    }

    // Memory-budgeted two-level sub-windowing: partition [lo, hi) into sub-windows of size <= win_cap,
    // generate compact CPU sub-checkpoints reusing pool[0]/pool[1] (zero extra GPU allocs on fast path),
    // then replay + VJP each sub-window within the bounded pool.
    std::vector<Segment> sub_segs;
    for (std::size_t slo = lo; slo < hi; slo += win_cap) {
      sub_segs.push_back(Segment{slo, std::min(hi, slo + win_cap)});
    }
    const std::size_t n_sub = sub_segs.size();
    std::vector<PauliSum<W, float>> sub_ckpts(n_sub);
    sub_ckpts[n_sub - 1u] = std::move(ckpts[s]);

    bool in_pool = false;
    int cur_p = 0;
    for (std::size_t sub_rev = n_sub; sub_rev > 1u; --sub_rev) {
      const std::size_t sub = sub_rev - 1u;
      const std::size_t slo = sub_segs[sub].lo;
      const std::size_t shi = sub_segs[sub].hi;
      if (sub_ckpts[sub].empty()) {
        sub_ckpts[sub - 1u].clear();
        in_pool = false;
        continue;
      }

      bool sub_ok = false;
      if (trunc.max_terms == 0) {
        if (!in_pool) {
          replay_sess.f2 = F2Hash::random(circuit.num_qubits, pool_bits, cfg.hash_seed);
          replay_sess.num_buckets = pool_P;
          cur_p = 0;
          upload_into_arena(pool[cur_p], sub_ckpts[sub], replay_sess.f2);
        }
        std::memset(replay_sess.status_ptr(), 0, sizeof(StatusFlags));
        std::memset(replay_sess.telem_ptr(), 0, pool_P * sizeof(BucketTelemetry));
        @autoreleasepool {
          id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          uint32_t g_local = 0u;
          for (std::size_t g = shi; g > slo; --g) {
            const int nxt_p = 1 - cur_p;
            replay_sess.encode_gate_pair(
                enc, circuit.gates[g - 1u], pool[cur_p], pool[nxt_p], false,
                g_local++, trunc, false, false);
            cur_p = nxt_p;
          }
          [enc endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
          const double t0 = [cb GPUStartTime], t1 = [cb GPUEndTime];
          if (t1 > t0) res.stats.kernel_time_ms += (t1 - t0) * 1000.0;
        }
        if (replay_sess.status_ptr()->abort_flag == 0u) {
          sub_ok = true;
          in_pool = true;
          const BucketTelemetry* tp = replay_sess.telem_ptr();
          for (uint32_t b = 0; b < pool_P; ++b) {
            res.stats.total_input_terms += static_cast<uint64_t>(tp[b].in_terms);
            res.stats.total_output_terms += static_cast<uint64_t>(tp[b].out_terms);
          }
          sub_ckpts[sub - 1u] = download_arena(pool[cur_p]);
        } else {
          in_pool = false;
        }
      }

      if (!sub_ok) {
        in_pool = false;
        MetalSession<W> fallback_sub(circuit.num_qubits, cfg);
        fallback_sub.preserve_zeros = preserve_zeros;
        const uint32_t fb_bits = choose_initial_bits<W>(circuit.num_qubits, sub_ckpts[sub].size(), cfg);
        fallback_sub.upload_from_cpu(sub_ckpts[sub], fb_bits);
        fallback_sub.execute_range_batched(circuit.gates, shi, slo, trunc);
        sub_ckpts[sub - 1u] = fallback_sub.download_to_cpu();
        res.stats.total_input_terms += fallback_sub.stats.total_input_terms;
        res.stats.total_output_terms += fallback_sub.stats.total_output_terms;
        res.stats.kernel_time_ms += fallback_sub.stats.kernel_time_ms;
        res.stats.cpu_fallback_pairs += fallback_sub.stats.cpu_fallback_pairs;
      }
    }

    for (std::size_t sub = 0; sub < n_sub; ++sub) {
      run_gpu_window(sub_segs[sub].lo, sub_segs[sub].hi, std::move(sub_ckpts[sub]));
    }
  }

  // Aggregate parameter-tied gradients.
  std::size_t r = 0;
  for (const auto& gate : circuit.gates) {
    if (const auto* rot = std::get_if<PauliRotation<W>>(&gate)) {
      if (rot->param_index >= 0) {
        res.grad_params[static_cast<std::size_t>(rot->param_index)] += res.grad_gates[r];
      }
      ++r;
    }
  }
  return res;
}

template PropagateResult<1, float> propagate_metal(
    const PauliSum<1, float>&, const Circuit<1>&, const TruncationConfig&, InitialState, const MetalConfig&);
template PropagateResult<2, float> propagate_metal(
    const PauliSum<2, float>&, const Circuit<2>&, const TruncationConfig&, InitialState, const MetalConfig&);
template PropagateResult<4, float> propagate_metal(
    const PauliSum<4, float>&, const Circuit<4>&, const TruncationConfig&, InitialState, const MetalConfig&);

template GradResult propagate_with_grad_metal(
    const PauliSum<1, float>&, const Circuit<1>&, const TruncationConfig&, InitialState, std::size_t, const MetalConfig&);
template GradResult propagate_with_grad_metal(
    const PauliSum<2, float>&, const Circuit<2>&, const TruncationConfig&, InitialState, std::size_t, const MetalConfig&);
template GradResult propagate_with_grad_metal(
    const PauliSum<4, float>&, const Circuit<4>&, const TruncationConfig&, InitialState, std::size_t, const MetalConfig&);

}  // namespace pauli
