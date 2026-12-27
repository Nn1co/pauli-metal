#include <metal_stdlib>
using namespace metal;

// ============================================================================
// pauli-metal Apple7 Metal Compute Kernels (Option (b) F2-Linear Partitioning)
// ============================================================================
// Constraints locked in notes/builder-rules.md:
// - Strictly 32-bit native ALUs & 32-bit atomics (NO FP64, NO 64-bit atomics).
// - Word-Major SoA: x[l * cap + idx], z[l * cap + idx] for l in 0..(2*W - 1).
// - Canonical-pair 8 KB TG hash: threadgroup atomic_uint ht[2048], 4B (tag16<<16)|local_id.
// - Gap-tolerant slabs (bucket_start[b], bucket_len[b]) with GPU prefix scan & rollback.

constant uint kHashCap = 2048u;
constant uint kEmptySlot = 0xFFFFFFFFu;
constant uint kScanBlock = 256u;

inline uint choose_hcap(uint n) {
  // Power-of-2 capacity inside ht[kHashCap] (multiple of 128/256, worst-case load <= 0.625).
  if (n <= 80u) return 128u;
  if (n <= 160u) return 256u;
  if (n <= 320u) return 512u;
  if (n <= 640u) return 1024u;
  return kHashCap;
}

struct StatusFlags {
  uint abort_flag;       // Non-zero => skip remaining gates in batch & rollback
  uint abort_gate;       // First gate index within batch that triggered abort
  uint abort_reason;     // bit0=arena_full, bit1=overflow_pair, bit2=need_split
  uint total_active;
  uint total_reserved;
  uint max_pair;
  uint peak_active;
  uint pad;
};

struct CliffordParams {
  uint type;         // Matches pauli::CliffordType
  uint q0;
  uint q1;
  uint num_buckets;
  ulong in_cap;
  ulong out_cap;
  uint max_weight;
  float min_abs_coeff;
  uint in_place;     // 1 = mutate src in place, 0 = copy src -> dst (preserves batch snapshot)
  uint gate_idx;
  uint preserve_zeros;
  uint pad;
};

struct BucketTelemetry {
  float dropped_l2_sq;
  uint dropped_cnt;
  uint in_terms;
  uint out_terms;
};

struct NoiseParams {
  uint q0;
  uint q1;
  float damping;     // 1 - 4/3 p1 (1Q) or 1 - 16/15 p2 (2Q)
  float min_abs_coeff;
  uint num_buckets;
  ulong in_cap;
  ulong out_cap;
  uint in_place;
  uint gate_idx;
  uint max_weight;
  uint preserve_zeros;
};

struct ScanParams {
  uint num_buckets;
  uint delta;
  uint out_cap;
  uint max_tg_pair_cap;
  uint max_avg_load;
  uint split_min_avg;
  uint max_buckets;
  uint gate_idx;
  uint num_blocks;
  uint allow_tier2_skip;  // 1 during single-gate Tier-2 execution so non-overflowing pairs run on GPU
};

struct RotateParams {
  uint gx[8];
  uint gz[8];
  float ct;
  float st;
  uint num_buckets;
  uint delta;
  uint delta_ctz;
  uint max_weight;
  float min_abs_coeff;
  uint max_tg_pair_cap;
  ulong in_cap;
  ulong out_cap;
  uint gate_idx;
  uint preserve_zeros;
};

struct SplitParams {
  uint split_x[8];
  uint split_z[8];
  uint num_buckets;  // Old P (new is 2*P)
  ulong in_cap;
  ulong out_cap;
  uint pad;
};

struct CompactParams {
  uint num_buckets;
  ulong in_cap;
  ulong out_cap;
  uint pad;
};

struct VjpRotateParams {
  uint gx[8];
  uint gz[8];
  float ct;
  float st;
  uint num_buckets;
  uint delta;
  uint delta_ctz;
  uint max_tg_pair_cap;
  ulong pre_cap;
  ulong post_cap;
};

struct VjpSimpleParams {
  uint op_type;      // CliffordType (for clifford) or unused (for noise)
  uint q0;
  uint q1;
  float damping;
  uint num_buckets;
  uint max_tg_pair_cap;
  ulong pre_cap;
  ulong post_cap;
};

// ============================================================================
// Bit-level helpers (exact match to pauli_word.hpp)
// ============================================================================

template <uint L32>
inline void load_word(device const uint* x_buf,
                      device const uint* z_buf,
                      ulong cap,
                      uint idx,
                      thread uint (&wx)[L32],
                      thread uint (&wz)[L32]) {
  device const uint* xp = x_buf + ulong(idx);
  device const uint* zp = z_buf + ulong(idx);
  for (uint l = 0u; l < L32; ++l) {
    wx[l] = *xp;
    wz[l] = *zp;
    xp += cap;
    zp += cap;
  }
}

template <uint L32>
inline void store_word(device uint* x_buf,
                       device uint* z_buf,
                       ulong cap,
                       uint idx,
                       thread const uint (&wx)[L32],
                       thread const uint (&wz)[L32]) {
  device uint* xp = x_buf + ulong(idx);
  device uint* zp = z_buf + ulong(idx);
  for (uint l = 0u; l < L32; ++l) {
    *xp = wx[l];
    *zp = wz[l];
    xp += cap;
    zp += cap;
  }
}

template <uint L32>
inline uint word_weight(thread const uint (&wx)[L32], thread const uint (&wz)[L32]) {
  uint acc = 0u;
  for (uint l = 0u; l < L32; ++l) {
    acc += popcount(wx[l] | wz[l]);
  }
  return acc;
}

template <uint L32>
inline bool word_eq(thread const uint (&ax)[L32],
                    thread const uint (&az)[L32],
                    thread const uint (&bx)[L32],
                    thread const uint (&bz)[L32]) {
  uint diff = 0u;
  for (uint l = 0u; l < L32; ++l) {
    diff |= (ax[l] ^ bx[l]) | (az[l] ^ bz[l]);
  }
  return diff == 0u;
}

// Lexicographic < matching C++ PauliWord<W> (compares uint64 x[w] hi32 then lo32, then z[w]).
template <uint L32>
inline bool word_lt(thread const uint (&ax)[L32],
                    thread const uint (&az)[L32],
                    thread const uint (&bx)[L32],
                    thread const uint (&bz)[L32]) {
  for (uint w = 0u; w < L32; w += 2u) {
    uint ah = ax[w + 1u], bh = bx[w + 1u];
    if (ah != bh) return ah < bh;
    uint al = ax[w], bl = bx[w];
    if (al != bl) return al < bl;
  }
  for (uint w = 0u; w < L32; w += 2u) {
    uint ah = az[w + 1u], bh = bz[w + 1u];
    if (ah != bh) return ah < bh;
    uint al = az[w], bl = bz[w];
    if (al != bl) return al < bl;
  }
  return false;
}

// Exact W+1-popcount Heisenberg sign: returns 0 if [G,P]=0, else +1/-1 for i*G*P = s*(P^G).
template <uint L32>
inline int heisenberg_sign(thread const uint (&gx)[L32],
                           thread const uint (&gz)[L32],
                           thread const uint (&px)[L32],
                           thread const uint (&pz)[L32]) {
  uint cnt_a = 0u;
  uint neg_xor = 0u;
  for (uint l = 0u; l < L32; ++l) {
    uint x1 = gx[l], z1 = gz[l];
    uint x2 = px[l], z2 = pz[l];
    uint x3 = x1 ^ x2;
    uint z3 = z1 ^ z2;
    uint x1z2 = x1 & z2;
    uint a = x1z2 ^ (z1 & x2);
    neg_xor ^= a & ~(x1z2 ^ (x3 & z3));
    cnt_a += popcount(a);
  }
  if ((cnt_a & 1u) == 0u) return 0;
  uint phi = (cnt_a + 2u * popcount(neg_xor)) & 3u;
  return (phi & 2u) ? 1 : -1;
}

template <uint L32>
inline bool commutes_with(thread const uint (&gx)[L32],
                          thread const uint (&gz)[L32],
                          thread const uint (&px)[L32],
                          thread const uint (&pz)[L32]) {
  uint par = 0u;
  for (uint l = 0u; l < L32; ++l) {
    par ^= (gx[l] & pz[l]) ^ (gz[l] & px[l]);
  }
  return (popcount(par) & 1u) == 0u;
}

template <uint L32>
inline uint hash32_key(thread const uint (&kx)[L32], thread const uint (&kz)[L32]) {
  uint h = 0x811c9dc5u;
  for (uint l = 0u; l < L32; ++l) {
    h ^= kx[l];
    h *= 0x01000193u;
    h ^= kz[l];
    h *= 0x01000193u;
  }
  h ^= h >> 16u;
  h *= 0x7feb352du;
  h ^= h >> 15u;
  h *= 0x846ca68bu;
  h ^= h >> 16u;
  return h;
}

// Exact Heisenberg Clifford transform C^dag P C (matches pauli_word.hpp).
template <uint L32>
inline float apply_clifford_word(thread uint (&wx)[L32],
                                 thread uint (&wz)[L32],
                                 uint type,
                                 uint q0,
                                 uint q1) {
  uint l0 = q0 >> 5u;
  uint m0 = 1u << (q0 & 31u);
  bool x0 = (wx[l0] & m0) != 0u;
  bool z0 = (wz[l0] & m0) != 0u;

  if (type == 0u) {  // H
    if (x0 != z0) { wx[l0] ^= m0; wz[l0] ^= m0; }
    return (x0 && z0) ? -1.0f : 1.0f;
  }
  if (type == 1u) {  // S
    if (x0) wz[l0] ^= m0;
    return (x0 && !z0) ? -1.0f : 1.0f;
  }
  if (type == 2u) {  // Sdag
    if (x0) wz[l0] ^= m0;
    return (x0 && z0) ? -1.0f : 1.0f;
  }
  if (type == 3u) {  // X
    return z0 ? -1.0f : 1.0f;
  }
  if (type == 4u) {  // Y
    return (x0 != z0) ? -1.0f : 1.0f;
  }
  if (type == 5u) {  // Z
    return x0 ? -1.0f : 1.0f;
  }

  uint l1 = q1 >> 5u;
  uint m1 = 1u << (q1 & 31u);
  bool x1 = (wx[l1] & m1) != 0u;
  bool z1 = (wz[l1] & m1) != 0u;

  if (type == 6u) {  // CNOT(q0 -> q1)
    if (x0) wx[l1] ^= m1;
    if (z1) wz[l0] ^= m0;
    return (x0 && z1 && (x1 == z0)) ? -1.0f : 1.0f;
  }
  if (type == 7u) {  // CZ(q0, q1)
    if (x1) wz[l0] ^= m0;
    if (x0) wz[l1] ^= m1;
    return (x0 && x1 && (z0 != z1)) ? -1.0f : 1.0f;
  }
  // SWAP(q0, q1)
  if (x0 != x1) { wx[l0] ^= m0; wx[l1] ^= m1; }
  if (z0 != z1) { wz[l0] ^= m0; wz[l1] ^= m1; }
  return 1.0f;
}

// ============================================================================
// 1. GPU Slab Prefix Scan (3-stage, supports P up to 262,144)
// ============================================================================

kernel void slab_scan_stage1(device const uint* in_len        [[buffer(0)]],
                             device uint* out_start           [[buffer(1)]],
                             device uint* block_res_sum       [[buffer(2)]],
                             device uint* block_act_sum       [[buffer(3)]],
                             device uint* block_max_pair      [[buffer(4)]],
                             device const StatusFlags* status [[buffer(5)]],
                             constant ScanParams& p           [[buffer(6)]],
                             uint gid                         [[threadgroup_position_in_grid]],
                             uint tid                         [[thread_position_in_threadgroup]],
                             uint simd_lane                   [[thread_index_in_simdgroup]],
                             uint simd_id                     [[simdgroup_index_in_threadgroup]]) {
  if (status->abort_flag != 0u) return;

  uint b = gid * kScanBlock + tid;
  uint len_b = (b < p.num_buckets) ? in_len[b] : 0u;
  uint pair_in = 0u;
  uint reserve = 0u;
  if (b < p.num_buckets) {
    if (p.delta == 0u) {
      pair_in = len_b;
      reserve = 2u * len_b;
    } else {
      pair_in = len_b + in_len[b ^ p.delta];
      reserve = pair_in;
    }
  }

  // Threadgroup exclusive scan of `reserve` + reductions of `len_b` and `pair_in`.
  uint s_res = simd_prefix_exclusive_sum(reserve);
  uint s_res_tot = simd_sum(reserve);
  uint s_act_tot = simd_sum(len_b);
  uint s_max_p = simd_max(pair_in);

  threadgroup uint tg_res[8];
  threadgroup uint tg_act[8];
  threadgroup uint tg_max[8];
  if (simd_lane == 0u) {
    tg_res[simd_id] = s_res_tot;
    tg_act[simd_id] = s_act_tot;
    tg_max[simd_id] = s_max_p;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup uint tg_res_off[8];
  if (tid == 0u) {
    uint acc_r = 0u, acc_a = 0u, mx = 0u;
    for (uint s = 0u; s < 8u; ++s) {
      tg_res_off[s] = acc_r;
      acc_r += tg_res[s];
      acc_a += tg_act[s];
      mx = max(mx, tg_max[s]);
    }
    block_res_sum[gid] = acc_r;
    block_act_sum[gid] = acc_a;
    block_max_pair[gid] = mx;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (b < p.num_buckets) {
    out_start[b] = tg_res_off[simd_id] + s_res;
  }
}

kernel void slab_scan_stage2(device const uint* block_res_sum  [[buffer(0)]],
                             device const uint* block_act_sum  [[buffer(1)]],
                             device const uint* block_max_pair [[buffer(2)]],
                             device uint* block_offsets        [[buffer(3)]],
                             device StatusFlags* status        [[buffer(4)]],
                             constant ScanParams& p            [[buffer(5)]],
                             uint tid                          [[thread_position_in_threadgroup]],
                             uint simd_lane                    [[thread_index_in_simdgroup]],
                             uint simd_id                      [[simdgroup_index_in_threadgroup]]) {
  if (status->abort_flag != 0u) return;

  uint r = (tid < p.num_blocks) ? block_res_sum[tid] : 0u;
  uint a = (tid < p.num_blocks) ? block_act_sum[tid] : 0u;
  uint m = (tid < p.num_blocks) ? block_max_pair[tid] : 0u;

  uint s_res = simd_prefix_exclusive_sum(r);
  uint s_res_tot = simd_sum(r);
  uint s_act_tot = simd_sum(a);
  uint s_max_p = simd_max(m);

  threadgroup uint tg_res[8];
  threadgroup uint tg_act[8];
  threadgroup uint tg_max[8];
  threadgroup uint tg_off[8];
  if (simd_lane == 0u) {
    tg_res[simd_id] = s_res_tot;
    tg_act[simd_id] = s_act_tot;
    tg_max[simd_id] = s_max_p;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint acc_r = 0u, acc_a = 0u, mx = 0u;
    for (uint s = 0u; s < 8u; ++s) {
      tg_off[s] = acc_r;
      acc_r += tg_res[s];
      acc_a += tg_act[s];
      mx = max(mx, tg_max[s]);
    }
    status->total_active = acc_a;
    status->total_reserved = acc_r;
    status->max_pair = mx;
    if (acc_a > status->peak_active) status->peak_active = acc_a;

    uint reason = 0u;
    if (acc_r > p.out_cap) reason |= 1u;
    if (mx > p.max_tg_pair_cap && p.allow_tier2_skip == 0u) reason |= 2u;
    bool can_split = (p.num_buckets < p.max_buckets);
    if (can_split && p.allow_tier2_skip == 0u &&
        ((acc_a > p.num_buckets * p.max_avg_load) ||
         (mx > p.max_tg_pair_cap && acc_a >= p.num_buckets * p.split_min_avg))) {
      reason |= 4u;
    }
    if (reason != 0u) {
      status->abort_flag = 1u;
      status->abort_gate = p.gate_idx;
      status->abort_reason = reason;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < p.num_blocks) {
    block_offsets[tid] = tg_off[simd_id] + s_res;
  }
}

kernel void slab_scan_stage3(device uint* out_start            [[buffer(0)]],
                             device const uint* block_offsets  [[buffer(1)]],
                             device const StatusFlags* status  [[buffer(2)]],
                             constant ScanParams& p            [[buffer(3)]],
                             uint gid                          [[threadgroup_position_in_grid]],
                             uint tid                          [[thread_position_in_threadgroup]]) {
  if (status->abort_flag != 0u) return;
  uint b = gid * kScanBlock + tid;
  if (b < p.num_buckets) {
    out_start[b] += block_offsets[gid];
  }
}

// ============================================================================
// 2. Zero-Repartition Clifford Kernel (1 TG per bucket, supports out-of-place/in-place)
// ============================================================================

template <uint L32>
kernel void clifford_kernel(device const uint* in_x           [[buffer(0)]],
                            device const uint* in_z           [[buffer(1)]],
                            device const float* in_c          [[buffer(2)]],
                            device const uint* in_start       [[buffer(3)]],
                            device const uint* in_len         [[buffer(4)]],
                            device uint* out_x                [[buffer(5)]],
                            device uint* out_z                [[buffer(6)]],
                            device float* out_c               [[buffer(7)]],
                            device uint* out_start            [[buffer(8)]],
                            device uint* out_len              [[buffer(9)]],
                            device BucketTelemetry* telem     [[buffer(10)]],
                            device const StatusFlags* status  [[buffer(11)]],
                            constant CliffordParams& p        [[buffer(12)]],
                            uint b                            [[threadgroup_position_in_grid]],
                            uint tid                          [[thread_position_in_threadgroup]],
                            uint tgs                          [[threads_per_threadgroup]],
                            uint simd_lane                    [[thread_index_in_simdgroup]],
                            uint simd_id                      [[simdgroup_index_in_threadgroup]]) {
  if (status->abort_flag != 0u || b >= p.num_buckets) return;

  uint len = in_len[b];
  uint start = in_start[b];
  if (p.in_place == 0u && tid == 0u) {
    out_start[b] = start;
  }

  threadgroup uint write_off;
  threadgroup uint simd_totals[8];
  threadgroup uint simd_offs[8];
  threadgroup float simd_drop[8];
  threadgroup uint simd_dcnt[8];
  if (tid == 0u) write_off = 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint num_simds = tgs >> 5u;
  float my_drop = 0.0f;
  uint my_dcnt = 0u;
  for (uint base = 0u; base < len; base += tgs) {
    uint i = base + tid;
    uint wx[L32], wz[L32];
    float c = 0.0f;
    uint keep = 0u;
    if (i < len) {
      load_word<L32>(in_x, in_z, p.in_cap, start + i, wx, wz);
      float s = apply_clifford_word<L32>(wx, wz, p.type, p.q0, p.q1);
      c = s * in_c[start + i];
      if (c != 0.0f || p.preserve_zeros != 0u) {
        bool drop_w = (p.max_weight > 0u) && (word_weight<L32>(wx, wz) > p.max_weight);
        bool drop_c = (p.min_abs_coeff > 0.0f) && (fabs(c) < p.min_abs_coeff);
        if (drop_w || drop_c) {
          my_drop += c * c;
          my_dcnt += 1u;
        } else {
          keep = 1u;
        }
      }
    }
    uint s_pos = simd_prefix_exclusive_sum(keep);
    uint s_cnt = simd_sum(keep);
    if (simd_lane == 0u) simd_totals[simd_id] = s_cnt;
    // Barrier guarantees all reads in this chunk finished before any in-place write.
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint chunk_kept = 0u;
    if (tid == 0u) {
      uint acc = 0u;
      for (uint s = 0u; s < num_simds; ++s) {
        simd_offs[s] = acc;
        acc += simd_totals[s];
      }
      chunk_kept = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (keep != 0u) {
      uint dst = start + write_off + simd_offs[simd_id] + s_pos;
      store_word<L32>(out_x, out_z, p.out_cap, dst, wx, wz);
      out_c[dst] = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) write_off += chunk_kept;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  float sd = simd_sum(my_drop);
  uint sc = simd_sum(my_dcnt);
  if (simd_lane == 0u) {
    simd_drop[simd_id] = sd;
    simd_dcnt[simd_id] = sc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    out_len[b] = write_off;
    float dsum = 0.0f;
    uint csum = 0u;
    for (uint s = 0u; s < num_simds; ++s) { dsum += simd_drop[s]; csum += simd_dcnt[s]; }
    telem[b].dropped_l2_sq += dsum;
    telem[b].dropped_cnt += csum;
    telem[b].in_terms += len;
    telem[b].out_terms += write_off;
  }
}

// ============================================================================
// 3. Diagonal Noise Kernels (1Q & 2Q Depolarizing, exact single-damping on 2Q)
// ============================================================================

template <uint L32, bool IS_2Q>
kernel void noise_depol_kernel(device const uint* in_x           [[buffer(0)]],
                               device const uint* in_z           [[buffer(1)]],
                               device const float* in_c          [[buffer(2)]],
                               device const uint* in_start       [[buffer(3)]],
                               device const uint* in_len         [[buffer(4)]],
                               device uint* out_x                [[buffer(5)]],
                               device uint* out_z                [[buffer(6)]],
                               device float* out_c               [[buffer(7)]],
                               device uint* out_start            [[buffer(8)]],
                               device uint* out_len              [[buffer(9)]],
                               device BucketTelemetry* telem     [[buffer(10)]],
                               device const StatusFlags* status  [[buffer(11)]],
                               constant NoiseParams& p           [[buffer(12)]],
                               uint b                            [[threadgroup_position_in_grid]],
                               uint tid                          [[thread_position_in_threadgroup]],
                               uint tgs                          [[threads_per_threadgroup]],
                               uint simd_lane                    [[thread_index_in_simdgroup]],
                               uint simd_id                      [[simdgroup_index_in_threadgroup]]) {
  if (status->abort_flag != 0u || b >= p.num_buckets) return;

  uint len = in_len[b];
  uint start = in_start[b];
  if (p.in_place == 0u && tid == 0u) {
    out_start[b] = start;
  }

  uint l0 = p.q0 >> 5u, m0 = 1u << (p.q0 & 31u);
  uint l1 = p.q1 >> 5u, m1 = 1u << (p.q1 & 31u);

  threadgroup uint write_off;
  threadgroup uint simd_totals[8];
  threadgroup uint simd_offs[8];
  threadgroup float simd_drop[8];
  threadgroup uint simd_dcnt[8];
  if (tid == 0u) write_off = 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint num_simds = tgs >> 5u;
  float my_drop = 0.0f;
  uint my_dcnt = 0u;
  for (uint base = 0u; base < len; base += tgs) {
    uint i = base + tid;
    uint wx[L32], wz[L32];
    float c = 0.0f;
    uint keep = 0u;
    if (i < len) {
      load_word<L32>(in_x, in_z, p.in_cap, start + i, wx, wz);
      bool active = ((wx[l0] | wz[l0]) & m0) != 0u;
      if (IS_2Q) {
        active = active || (((wx[l1] | wz[l1]) & m1) != 0u);
      }
      c = active ? (in_c[start + i] * p.damping) : in_c[start + i];
      if (c != 0.0f || p.preserve_zeros != 0u) {
        bool drop_w = (p.max_weight > 0u) && (word_weight<L32>(wx, wz) > p.max_weight);
        bool drop_c = (p.min_abs_coeff > 0.0f) && (fabs(c) < p.min_abs_coeff);
        if (drop_w || drop_c) {
          my_drop += c * c;
          my_dcnt += 1u;
        } else {
          keep = 1u;
        }
      }
    }
    uint s_pos = simd_prefix_exclusive_sum(keep);
    uint s_cnt = simd_sum(keep);
    if (simd_lane == 0u) simd_totals[simd_id] = s_cnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint chunk_kept = 0u;
    if (tid == 0u) {
      uint acc = 0u;
      for (uint s = 0u; s < num_simds; ++s) {
        simd_offs[s] = acc;
        acc += simd_totals[s];
      }
      chunk_kept = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (keep != 0u) {
      uint dst = start + write_off + simd_offs[simd_id] + s_pos;
      store_word<L32>(out_x, out_z, p.out_cap, dst, wx, wz);
      out_c[dst] = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) write_off += chunk_kept;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  float sd = simd_sum(my_drop);
  uint sc = simd_sum(my_dcnt);
  if (simd_lane == 0u) {
    simd_drop[simd_id] = sd;
    simd_dcnt[simd_id] = sc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    out_len[b] = write_off;
    float dsum = 0.0f;
    uint csum = 0u;
    for (uint s = 0u; s < num_simds; ++s) { dsum += simd_drop[s]; csum += simd_dcnt[s]; }
    telem[b].dropped_l2_sq += dsum;
    telem[b].dropped_cnt += csum;
    telem[b].in_terms += len;
    telem[b].out_terms += write_off;
  }
}

// ============================================================================
// 4. Pairwise Pauli Rotation + 8 KB Canonical-Pair 32-bit CAS TG Hash (delta != 0)
// ============================================================================

template <uint L32>
kernel void rotate_merge_kernel(device const uint* in_x           [[buffer(0)]],
                                device const uint* in_z           [[buffer(1)]],
                                device const float* in_c          [[buffer(2)]],
                                device const uint* in_start       [[buffer(3)]],
                                device const uint* in_len         [[buffer(4)]],
                                device uint* out_x                [[buffer(5)]],
                                device uint* out_z                [[buffer(6)]],
                                device float* out_c               [[buffer(7)]],
                                device const uint* out_start      [[buffer(8)]],
                                device uint* out_len              [[buffer(9)]],
                                device BucketTelemetry* telem     [[buffer(10)]],
                                device const StatusFlags* status  [[buffer(11)]],
                                constant RotateParams& p          [[buffer(12)]],
                                uint tg_id                        [[threadgroup_position_in_grid]],
                                uint tid                          [[thread_position_in_threadgroup]],
                                uint tgs                          [[threads_per_threadgroup]],
                                uint simd_lane                    [[thread_index_in_simdgroup]],
                                uint simd_id                      [[simdgroup_index_in_threadgroup]]) {
  if (status->abort_flag != 0u) return;

  // Map tg_id in [0, P/2) to unique pair (b0, b1 = b0 ^ delta) with bit delta_ctz == 0 in b0.
  uint low_mask = (1u << p.delta_ctz) - 1u;
  uint b0 = ((tg_id & ~low_mask) << 1u) | (tg_id & low_mask);
  uint b1 = b0 ^ p.delta;
  if (b0 >= p.num_buckets || b1 >= p.num_buckets) return;

  uint n0 = in_len[b0];
  uint n1 = in_len[b1];
  uint total_in = n0 + n1;
  if (total_in == 0u) {
    if (tid == 0u) {
      out_len[b0] = 0u;
      out_len[b1] = 0u;
    }
    return;
  }
  if (total_in > p.max_tg_pair_cap) return;  // Handled by Tier-2 CPU UMA fallback

  uint s0 = in_start[b0];
  uint s1 = in_start[b1];
  uint os0 = out_start[b0];
  uint os1 = out_start[b1];

  uint gx[L32], gz[L32];
  for (uint l = 0u; l < L32; ++l) {
    gx[l] = p.gx[l];
    gz[l] = p.gz[l];
  }

  uint hcap = choose_hcap(total_in);
  uint hmask = hcap - 1u;

  threadgroup atomic_uint ht[kHashCap];      // 8,192 B: (tag16 << 16) | owner_local_id
  threadgroup float pair_a_lo[992];          // 3,968 B (total TG mem <= 16 KB -> 2x Apple7 occupancy)
  threadgroup float pair_a_hi[992];          // 3,968 B
  threadgroup atomic_uint out_cnt0;
  threadgroup atomic_uint out_cnt1;
  threadgroup uint has_ac;
  threadgroup float simd_drop[8];
  threadgroup uint simd_dcnt[8];

  uint num_simds = tgs >> 5u;
  for (uint i = tid; i < hcap; i += tgs) {
    atomic_store_explicit(&ht[i], kEmptySlot, memory_order_relaxed);
  }
  for (uint i = tid; i < total_in; i += tgs) {
    pair_a_lo[i] = 0.0f;
    pair_a_hi[i] = 0.0f;
  }
  if (tid == 0u) {
    atomic_store_explicit(&out_cnt0, 0u, memory_order_relaxed);
    atomic_store_explicit(&out_cnt1, 0u, memory_order_relaxed);
    has_ac = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float my_drop = 0.0f;
  uint my_dcnt = 0u;
  bool my_ac = false;

  // Phase 1: Stream commuting terms directly; insert anti-commuting pairs into 8 KB TG hash.
  for (uint local_id = tid; local_id < total_in; local_id += tgs) {
    bool is_hi = (local_id >= n0);
    uint src_idx = is_hi ? (s1 + (local_id - n0)) : (s0 + local_id);
    uint wx[L32], wz[L32];
    load_word<L32>(in_x, in_z, p.in_cap, src_idx, wx, wz);
    float c = in_c[src_idx];

    if (commutes_with<L32>(gx, gz, wx, wz)) {
      if (c != 0.0f || p.preserve_zeros != 0u) {
        bool drop_w = (p.max_weight > 0u) && (word_weight<L32>(wx, wz) > p.max_weight);
        bool drop_c = (p.min_abs_coeff > 0.0f) && (fabs(c) < p.min_abs_coeff);
        if (drop_w || drop_c) {
          my_drop += c * c;
          my_dcnt += 1u;
        } else {
          uint pos = is_hi ? atomic_fetch_add_explicit(&out_cnt1, 1u, memory_order_relaxed)
                           : atomic_fetch_add_explicit(&out_cnt0, 1u, memory_order_relaxed);
          uint dst = (is_hi ? os1 : os0) + pos;
          store_word<L32>(out_x, out_z, p.out_cap, dst, wx, wz);
          out_c[dst] = c;
        }
      }
      continue;
    }

    // Canonical key K in-place (bucket-b0 representation: wx if from b0, else wx ^ G).
    if (is_hi) {
      for (uint l = 0u; l < L32; ++l) { wx[l] ^= gx[l]; wz[l] ^= gz[l]; }
    }
    uint h = hash32_key<L32>(wx, wz);
    uint tag16 = (h >> 16u) & 0xFFFFu;
    uint slot = h & hmask;
    uint my_entry = (tag16 << 16u) | local_id;
    uint owner_id = local_id;

    while (true) {
      uint expected = kEmptySlot;
      if (atomic_compare_exchange_weak_explicit(
              &ht[slot], &expected, my_entry, memory_order_relaxed, memory_order_relaxed)) {
        owner_id = local_id;
        break;
      }
      if (expected == kEmptySlot) {
        continue;  // Spurious weak CAS failure: retry same slot
      }
      if ((expected >> 16u) == tag16) {
        uint other_id = expected & 0xFFFFu;
        bool other_hi = (other_id >= n0);
        uint other_src = other_hi ? (s1 + (other_id - n0)) : (s0 + other_id);
        uint ox[L32], oz[L32];
        load_word<L32>(in_x, in_z, p.in_cap, other_src, ox, oz);
        if (other_hi) {
          for (uint l = 0u; l < L32; ++l) { ox[l] ^= gx[l]; oz[l] ^= gz[l]; }
        }
        if (word_eq<L32>(wx, wz, ox, oz)) {
          owner_id = other_id;
          break;
        }
      }
      slot = (slot + 1u) & hmask;
    }

    // Race-free write: at most one is_hi==0 thread and one is_hi==1 thread share owner_id.
    my_ac = true;
    if (is_hi) {
      pair_a_hi[owner_id] = c;
    } else {
      pair_a_lo[owner_id] = c;
    }
  }
  if (my_ac) has_ac = 1u;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 2: Scan occupied ht slots (in-place XOR cuts live register arrays in half).
  if (has_ac != 0u) {
  for (uint slot = tid; slot < hcap; slot += tgs) {
    uint entry = atomic_load_explicit(&ht[slot], memory_order_relaxed);
    if (entry == kEmptySlot) continue;
    uint local_id = entry & 0xFFFFu;
    bool orig_hi = (local_id >= n0);
    uint src_idx = orig_hi ? (s1 + (local_id - n0)) : (s0 + local_id);
    uint kx[L32], kz[L32];
    load_word<L32>(in_x, in_z, p.in_cap, src_idx, kx, kz);
    if (orig_hi) {
      for (uint l = 0u; l < L32; ++l) { kx[l] ^= gx[l]; kz[l] ^= gz[l]; }
    }

    float s = float(heisenberg_sign<L32>(gx, gz, kx, kz));
    float a_lo = pair_a_lo[local_id];
    float a_hi = pair_a_hi[local_id];
    float new_lo = p.ct * a_lo - s * p.st * a_hi;
    float new_hi = s * p.st * a_lo + p.ct * a_hi;

    if (new_lo != 0.0f || p.preserve_zeros != 0u) {
      bool drop_w = (p.max_weight > 0u) && (word_weight<L32>(kx, kz) > p.max_weight);
      bool drop_c = (p.min_abs_coeff > 0.0f) && (fabs(new_lo) < p.min_abs_coeff);
      if (drop_w || drop_c) {
        my_drop += new_lo * new_lo;
        my_dcnt += 1u;
      } else {
        uint pos = atomic_fetch_add_explicit(&out_cnt0, 1u, memory_order_relaxed);
        store_word<L32>(out_x, out_z, p.out_cap, os0 + pos, kx, kz);
        out_c[os0 + pos] = new_lo;
      }
    }
    if (new_hi != 0.0f || p.preserve_zeros != 0u) {
      for (uint l = 0u; l < L32; ++l) { kx[l] ^= gx[l]; kz[l] ^= gz[l]; }
      bool drop_w = (p.max_weight > 0u) && (word_weight<L32>(kx, kz) > p.max_weight);
      bool drop_c = (p.min_abs_coeff > 0.0f) && (fabs(new_hi) < p.min_abs_coeff);
      if (drop_w || drop_c) {
        my_drop += new_hi * new_hi;
        my_dcnt += 1u;
      } else {
        uint pos = atomic_fetch_add_explicit(&out_cnt1, 1u, memory_order_relaxed);
        store_word<L32>(out_x, out_z, p.out_cap, os1 + pos, kx, kz);
        out_c[os1 + pos] = new_hi;
      }
    }
  }
  }

  float sd = simd_sum(my_drop);
  uint sc = simd_sum(my_dcnt);
  if (simd_lane == 0u) {
    simd_drop[simd_id] = sd;
    simd_dcnt[simd_id] = sc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint c0 = atomic_load_explicit(&out_cnt0, memory_order_relaxed);
    uint c1 = atomic_load_explicit(&out_cnt1, memory_order_relaxed);
    out_len[b0] = c0;
    out_len[b1] = c1;
    float dsum = 0.0f;
    uint csum = 0u;
    for (uint s = 0u; s < num_simds; ++s) { dsum += simd_drop[s]; csum += simd_dcnt[s]; }
    telem[b0].dropped_l2_sq += dsum;
    telem[b0].dropped_cnt += csum;
    telem[b0].in_terms += n0;
    telem[b1].in_terms += n1;
    telem[b0].out_terms += c0;
    telem[b1].out_terms += c1;
  }
}

// ============================================================================
// 5. Self-Paired Pauli Rotation Specialization (delta == 0, P threadgroups)
// ============================================================================

template <uint L32>
kernel void rotate_merge_delta0_kernel(device const uint* in_x           [[buffer(0)]],
                                       device const uint* in_z           [[buffer(1)]],
                                       device const float* in_c          [[buffer(2)]],
                                       device const uint* in_start       [[buffer(3)]],
                                       device const uint* in_len         [[buffer(4)]],
                                       device uint* out_x                [[buffer(5)]],
                                       device uint* out_z                [[buffer(6)]],
                                       device float* out_c               [[buffer(7)]],
                                       device const uint* out_start      [[buffer(8)]],
                                       device uint* out_len              [[buffer(9)]],
                                       device BucketTelemetry* telem     [[buffer(10)]],
                                       device const StatusFlags* status  [[buffer(11)]],
                                       constant RotateParams& p          [[buffer(12)]],
                                       uint b                            [[threadgroup_position_in_grid]],
                                       uint tid                          [[thread_position_in_threadgroup]],
                                       uint tgs                          [[threads_per_threadgroup]],
                                       uint simd_lane                    [[thread_index_in_simdgroup]],
                                       uint simd_id                      [[simdgroup_index_in_threadgroup]]) {
  if (status->abort_flag != 0u || b >= p.num_buckets) return;

  uint n0 = in_len[b];
  if (n0 == 0u) {
    if (tid == 0u) out_len[b] = 0u;
    return;
  }
  if (n0 > p.max_tg_pair_cap) return;  // Tier-2 CPU UMA fallback

  uint s0 = in_start[b];
  uint os0 = out_start[b];

  uint gx[L32], gz[L32];
  for (uint l = 0u; l < L32; ++l) {
    gx[l] = p.gx[l];
    gz[l] = p.gz[l];
  }

  uint hcap = choose_hcap(n0);
  uint hmask = hcap - 1u;

  threadgroup atomic_uint ht[kHashCap];      // 8,192 B
  threadgroup float pair_a_lo[992];          // 3,968 B (total TG mem <= 16 KB -> 2x Apple7 occupancy)
  threadgroup float pair_a_hi[992];          // 3,968 B
  threadgroup atomic_uint out_cnt;
  threadgroup uint has_ac;
  threadgroup float simd_drop[8];
  threadgroup uint simd_dcnt[8];

  uint num_simds = tgs >> 5u;
  for (uint i = tid; i < hcap; i += tgs) {
    atomic_store_explicit(&ht[i], kEmptySlot, memory_order_relaxed);
  }
  for (uint i = tid; i < n0; i += tgs) {
    pair_a_lo[i] = 0.0f;
    pair_a_hi[i] = 0.0f;
  }
  if (tid == 0u) {
    atomic_store_explicit(&out_cnt, 0u, memory_order_relaxed);
    has_ac = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float my_drop = 0.0f;
  uint my_dcnt = 0u;
  bool my_ac = false;

  for (uint local_id = tid; local_id < n0; local_id += tgs) {
    uint wx[L32], wz[L32];
    load_word<L32>(in_x, in_z, p.in_cap, s0 + local_id, wx, wz);
    float c = in_c[s0 + local_id];

    if (commutes_with<L32>(gx, gz, wx, wz)) {
      if (c != 0.0f || p.preserve_zeros != 0u) {
        bool drop_w = (p.max_weight > 0u) && (word_weight<L32>(wx, wz) > p.max_weight);
        bool drop_c = (p.min_abs_coeff > 0.0f) && (fabs(c) < p.min_abs_coeff);
        if (drop_w || drop_c) {
          my_drop += c * c;
          my_dcnt += 1u;
        } else {
          uint pos = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
          store_word<L32>(out_x, out_z, p.out_cap, os0 + pos, wx, wz);
          out_c[os0 + pos] = c;
        }
      }
      continue;
    }

    uint qx[L32], qz[L32];
    for (uint l = 0u; l < L32; ++l) { qx[l] = wx[l] ^ gx[l]; qz[l] = wz[l] ^ gz[l]; }
    bool p_is_lo = word_lt<L32>(wx, wz, qx, qz);
    uint kx[L32], kz[L32];
    for (uint l = 0u; l < L32; ++l) {
      kx[l] = p_is_lo ? wx[l] : qx[l];
      kz[l] = p_is_lo ? wz[l] : qz[l];
    }

    uint h = hash32_key<L32>(kx, kz);
    uint tag16 = (h >> 16u) & 0xFFFFu;
    uint slot = h & hmask;
    uint my_entry = (tag16 << 16u) | local_id;
    uint owner_id = local_id;

    while (true) {
      uint expected = kEmptySlot;
      if (atomic_compare_exchange_weak_explicit(
              &ht[slot], &expected, my_entry, memory_order_relaxed, memory_order_relaxed)) {
        owner_id = local_id;
        break;
      }
      if (expected == kEmptySlot) continue;
      if ((expected >> 16u) == tag16) {
        uint other_id = expected & 0xFFFFu;
        uint ox[L32], oz[L32], oqx[L32], oqz[L32];
        load_word<L32>(in_x, in_z, p.in_cap, s0 + other_id, ox, oz);
        for (uint l = 0u; l < L32; ++l) { oqx[l] = ox[l] ^ gx[l]; oqz[l] = oz[l] ^ gz[l]; }
        bool o_lo = word_lt<L32>(ox, oz, oqx, oqz);
        uint okx[L32], okz[L32];
        for (uint l = 0u; l < L32; ++l) {
          okx[l] = o_lo ? ox[l] : oqx[l];
          okz[l] = o_lo ? oz[l] : oqz[l];
        }
        if (word_eq<L32>(kx, kz, okx, okz)) {
          owner_id = other_id;
          break;
        }
      }
      slot = (slot + 1u) & hmask;
    }

    my_ac = true;
    if (p_is_lo) {
      pair_a_lo[owner_id] = c;
    } else {
      pair_a_hi[owner_id] = c;
    }
  }
  if (my_ac) has_ac = 1u;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (has_ac != 0u) {
  for (uint slot = tid; slot < hcap; slot += tgs) {
    uint entry = atomic_load_explicit(&ht[slot], memory_order_relaxed);
    if (entry == kEmptySlot) continue;
    uint local_id = entry & 0xFFFFu;
    uint wx[L32], wz[L32], qx[L32], qz[L32];
    load_word<L32>(in_x, in_z, p.in_cap, s0 + local_id, wx, wz);
    for (uint l = 0u; l < L32; ++l) { qx[l] = wx[l] ^ gx[l]; qz[l] = wz[l] ^ gz[l]; }
    bool p_is_lo = word_lt<L32>(wx, wz, qx, qz);
    uint kx[L32], kz[L32], hx[L32], hz[L32];
    for (uint l = 0u; l < L32; ++l) {
      kx[l] = p_is_lo ? wx[l] : qx[l];
      kz[l] = p_is_lo ? wz[l] : qz[l];
      hx[l] = p_is_lo ? qx[l] : wx[l];
      hz[l] = p_is_lo ? qz[l] : wz[l];
    }

    float s = float(heisenberg_sign<L32>(gx, gz, kx, kz));
    float a_lo = pair_a_lo[local_id];
    float a_hi = pair_a_hi[local_id];
    float new_lo = p.ct * a_lo - s * p.st * a_hi;
    float new_hi = s * p.st * a_lo + p.ct * a_hi;

    if (new_lo != 0.0f || p.preserve_zeros != 0u) {
      bool drop_w = (p.max_weight > 0u) && (word_weight<L32>(kx, kz) > p.max_weight);
      bool drop_c = (p.min_abs_coeff > 0.0f) && (fabs(new_lo) < p.min_abs_coeff);
      if (drop_w || drop_c) {
        my_drop += new_lo * new_lo;
        my_dcnt += 1u;
      } else {
        uint pos = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
        store_word<L32>(out_x, out_z, p.out_cap, os0 + pos, kx, kz);
        out_c[os0 + pos] = new_lo;
      }
    }
    if (new_hi != 0.0f || p.preserve_zeros != 0u) {
      bool drop_w = (p.max_weight > 0u) && (word_weight<L32>(hx, hz) > p.max_weight);
      bool drop_c = (p.min_abs_coeff > 0.0f) && (fabs(new_hi) < p.min_abs_coeff);
      if (drop_w || drop_c) {
        my_drop += new_hi * new_hi;
        my_dcnt += 1u;
      } else {
        uint pos = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
        store_word<L32>(out_x, out_z, p.out_cap, os0 + pos, hx, hz);
        out_c[os0 + pos] = new_hi;
      }
    }
  }
  }

  float sd = simd_sum(my_drop);
  uint sc = simd_sum(my_dcnt);
  if (simd_lane == 0u) {
    simd_drop[simd_id] = sd;
    simd_dcnt[simd_id] = sc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint c0 = atomic_load_explicit(&out_cnt, memory_order_relaxed);
    out_len[b] = c0;
    float dsum = 0.0f;
    uint csum = 0u;
    for (uint s = 0u; s < num_simds; ++s) { dsum += simd_drop[s]; csum += simd_dcnt[s]; }
    telem[b].dropped_l2_sq += dsum;
    telem[b].dropped_cnt += csum;
    telem[b].in_terms += n0;
    telem[b].out_terms += c0;
  }
}

// ============================================================================
// 6. Tier-1 Bucket Split (P -> 2P) & Slab Compaction Kernels
// ============================================================================

template <uint L32>
kernel void split_count_kernel(device const uint* in_x      [[buffer(0)]],
                               device const uint* in_z      [[buffer(1)]],
                               device const uint* in_start  [[buffer(2)]],
                               device const uint* in_len    [[buffer(3)]],
                               device uint* new_len         [[buffer(4)]],
                               constant SplitParams& p      [[buffer(5)]],
                               uint b                       [[threadgroup_position_in_grid]],
                               uint tid                     [[thread_position_in_threadgroup]],
                               uint tgs                     [[threads_per_threadgroup]],
                               uint simd_lane               [[thread_index_in_simdgroup]],
                               uint simd_id                 [[simdgroup_index_in_threadgroup]]) {
  if (b >= p.num_buckets) return;
  uint len = in_len[b];
  uint start = in_start[b];
  uint c0 = 0u, c1 = 0u;
  for (uint i = tid; i < len; i += tgs) {
    uint par = 0u;
    for (uint l = 0u; l < L32; ++l) {
      ulong off = ulong(l) * p.in_cap + ulong(start + i);
      par ^= (in_x[off] & p.split_x[l]) ^ (in_z[off] & p.split_z[l]);
    }
    if (popcount(par) & 1u) ++c1; else ++c0;
  }
  uint s0 = simd_sum(c0);
  uint s1 = simd_sum(c1);
  threadgroup uint tg0[8], tg1[8];
  if (simd_lane == 0u) { tg0[simd_id] = s0; tg1[simd_id] = s1; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint num_simds = tgs >> 5u;
    uint a0 = 0u, a1 = 0u;
    for (uint s = 0u; s < num_simds; ++s) { a0 += tg0[s]; a1 += tg1[s]; }
    new_len[b] = a0;
    new_len[b + p.num_buckets] = a1;
  }
}

template <uint L32>
kernel void split_scatter_kernel(device const uint* in_x       [[buffer(0)]],
                                 device const uint* in_z       [[buffer(1)]],
                                 device const float* in_c      [[buffer(2)]],
                                 device const uint* in_start   [[buffer(3)]],
                                 device const uint* in_len     [[buffer(4)]],
                                 device uint* out_x            [[buffer(5)]],
                                 device uint* out_z            [[buffer(6)]],
                                 device float* out_c           [[buffer(7)]],
                                 device const uint* new_start  [[buffer(8)]],
                                 constant SplitParams& p       [[buffer(9)]],
                                 uint b                        [[threadgroup_position_in_grid]],
                                 uint tid                      [[thread_position_in_threadgroup]],
                                 uint tgs                      [[threads_per_threadgroup]]) {
  if (b >= p.num_buckets) return;
  uint len = in_len[b];
  uint start = in_start[b];
  uint dst0 = new_start[b];
  uint dst1 = new_start[b + p.num_buckets];

  threadgroup atomic_uint cnt0, cnt1;
  if (tid == 0u) {
    atomic_store_explicit(&cnt0, 0u, memory_order_relaxed);
    atomic_store_explicit(&cnt1, 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint i = tid; i < len; i += tgs) {
    uint wx[L32], wz[L32];
    load_word<L32>(in_x, in_z, p.in_cap, start + i, wx, wz);
    float c = in_c[start + i];
    uint par = 0u;
    for (uint l = 0u; l < L32; ++l) {
      par ^= (wx[l] & p.split_x[l]) ^ (wz[l] & p.split_z[l]);
    }
    uint dst;
    if (popcount(par) & 1u) {
      dst = dst1 + atomic_fetch_add_explicit(&cnt1, 1u, memory_order_relaxed);
    } else {
      dst = dst0 + atomic_fetch_add_explicit(&cnt0, 1u, memory_order_relaxed);
    }
    store_word<L32>(out_x, out_z, p.out_cap, dst, wx, wz);
    out_c[dst] = c;
  }
}

template <uint L32>
kernel void compact_slabs_kernel(device const uint* in_x      [[buffer(0)]],
                                 device const uint* in_z      [[buffer(1)]],
                                 device const float* in_c     [[buffer(2)]],
                                 device const uint* in_start  [[buffer(3)]],
                                 device const uint* in_len    [[buffer(4)]],
                                 device uint* out_x           [[buffer(5)]],
                                 device uint* out_z           [[buffer(6)]],
                                 device float* out_c          [[buffer(7)]],
                                 device const uint* out_start [[buffer(8)]],
                                 constant CompactParams& p    [[buffer(9)]],
                                 uint b                       [[threadgroup_position_in_grid]],
                                 uint tid                     [[thread_position_in_threadgroup]],
                                 uint tgs                     [[threads_per_threadgroup]]) {
  if (b >= p.num_buckets) return;
  uint len = in_len[b];
  uint src = in_start[b];
  uint dst = out_start[b];
  for (uint i = tid; i < len; i += tgs) {
    uint wx[L32], wz[L32];
    load_word<L32>(in_x, in_z, p.in_cap, src + i, wx, wz);
    store_word<L32>(out_x, out_z, p.out_cap, dst + i, wx, wz);
    out_c[dst + i] = in_c[src + i];
  }
}

// ============================================================================
// 7. GPU Backward VJP Kernels (Checkpointed Reverse-Mode AD, 8/16 KB TG Hash)
// ============================================================================

template <uint L32>
inline uint build_post_bucket_ht(threadgroup atomic_uint (&ht)[kHashCap],
                                 device const uint* post_x,
                                 device const uint* post_z,
                                 ulong post_cap,
                                 uint post_start,
                                 uint post_len,
                                 uint tid,
                                 uint tgs) {
  uint hcap = choose_hcap(post_len);
  uint hmask = hcap - 1u;
  for (uint i = tid; i < hcap; i += tgs) {
    atomic_store_explicit(&ht[i], kEmptySlot, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = tid; j < post_len; j += tgs) {
    uint wx[L32], wz[L32];
    load_word<L32>(post_x, post_z, post_cap, post_start + j, wx, wz);
    uint h = hash32_key<L32>(wx, wz);
    uint tag16 = (h >> 16u) & 0xFFFFu;
    uint slot = h & hmask;
    uint entry = (tag16 << 16u) | j;
    while (true) {
      uint expected = kEmptySlot;
      if (atomic_compare_exchange_weak_explicit(
              &ht[slot], &expected, entry, memory_order_relaxed, memory_order_relaxed)) {
        break;
      }
      if (expected == kEmptySlot) continue;
      slot = (slot + 1u) & hmask;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return hcap;
}

template <uint L32>
inline float lookup_post_adj(threadgroup const atomic_uint (&ht)[kHashCap],
                             uint hcap,
                             device const uint* post_x,
                             device const uint* post_z,
                             device const float* post_adj,
                             ulong post_cap,
                             uint post_start,
                             uint post_len,
                             thread const uint (&kx)[L32],
                             thread const uint (&kz)[L32]) {
  if (post_len == 0u) return 0.0f;
  uint hmask = hcap - 1u;
  uint h = hash32_key<L32>(kx, kz);
  uint tag16 = (h >> 16u) & 0xFFFFu;
  uint slot = h & hmask;
  for (uint probe = 0u; probe < hcap; ++probe) {
    uint entry = atomic_load_explicit(&ht[slot], memory_order_relaxed);
    if (entry == kEmptySlot) return 0.0f;
    if ((entry >> 16u) == tag16) {
      uint j = entry & 0xFFFFu;
      uint ox[L32], oz[L32];
      load_word<L32>(post_x, post_z, post_cap, post_start + j, ox, oz);
      if (word_eq<L32>(kx, kz, ox, oz)) {
        return post_adj[post_start + j];
      }
    }
    slot = (slot + 1u) & hmask;
  }
  return 0.0f;
}

template <uint L32, uint MODE>  // MODE: 0=Clifford, 1=Noise1Q, 2=Noise2Q
kernel void vjp_simple_kernel(device const uint* pre_x         [[buffer(0)]],
                              device const uint* pre_z         [[buffer(1)]],
                              device const uint* pre_start     [[buffer(2)]],
                              device const uint* pre_len       [[buffer(3)]],
                              device const uint* post_x        [[buffer(4)]],
                              device const uint* post_z        [[buffer(5)]],
                              device const float* post_adj     [[buffer(6)]],
                              device const uint* post_start    [[buffer(7)]],
                              device const uint* post_len      [[buffer(8)]],
                              device float* pre_adj            [[buffer(9)]],
                              constant VjpSimpleParams& p      [[buffer(10)]],
                              uint b                           [[threadgroup_position_in_grid]],
                              uint tid                         [[thread_position_in_threadgroup]],
                              uint tgs                         [[threads_per_threadgroup]]) {
  if (b >= p.num_buckets) return;
  uint n_pre = pre_len[b];
  uint n_post = post_len[b];
  if (n_pre == 0u || n_post > p.max_tg_pair_cap) return;

  uint s_pre = pre_start[b];
  uint s_post = post_start[b];

  threadgroup atomic_uint ht[kHashCap];
  uint hcap = build_post_bucket_ht<L32>(ht, post_x, post_z, p.post_cap, s_post, n_post, tid, tgs);

  uint l0 = p.q0 >> 5u, m0 = 1u << (p.q0 & 31u);
  uint l1 = p.q1 >> 5u, m1 = 1u << (p.q1 & 31u);

  for (uint i = tid; i < n_pre; i += tgs) {
    uint wx[L32], wz[L32];
    load_word<L32>(pre_x, pre_z, p.pre_cap, s_pre + i, wx, wz);
    float scale = 1.0f;
    if (MODE == 0u) {
      scale = apply_clifford_word<L32>(wx, wz, p.op_type, p.q0, p.q1);
    } else if (MODE == 1u) {
      bool active = ((wx[l0] | wz[l0]) & m0) != 0u;
      scale = active ? p.damping : 1.0f;
    } else {
      bool active = (((wx[l0] | wz[l0]) & m0) != 0u) || (((wx[l1] | wz[l1]) & m1) != 0u);
      scale = active ? p.damping : 1.0f;
    }
    float ab = lookup_post_adj<L32>(ht, hcap, post_x, post_z, post_adj, p.post_cap, s_post, n_post, wx, wz);
    pre_adj[s_pre + i] = scale * ab;
  }
}

template <uint L32>
kernel void vjp_rotate_kernel(device const uint* pre_x         [[buffer(0)]],
                              device const uint* pre_z         [[buffer(1)]],
                              device const float* pre_c        [[buffer(2)]],
                              device const uint* pre_start     [[buffer(3)]],
                              device const uint* pre_len       [[buffer(4)]],
                              device const uint* post_x        [[buffer(5)]],
                              device const uint* post_z        [[buffer(6)]],
                              device const float* post_adj     [[buffer(7)]],
                              device const uint* post_start    [[buffer(8)]],
                              device const uint* post_len      [[buffer(9)]],
                              device float* pre_adj            [[buffer(10)]],
                              device float* grad_partial       [[buffer(11)]],
                              constant VjpRotateParams& p      [[buffer(12)]],
                              uint tg_id                       [[threadgroup_position_in_grid]],
                              uint tid                         [[thread_position_in_threadgroup]],
                              uint tgs                         [[threads_per_threadgroup]],
                              uint simd_lane                   [[thread_index_in_simdgroup]],
                              uint simd_id                     [[simdgroup_index_in_threadgroup]]) {
  uint low_mask = (1u << p.delta_ctz) - 1u;
  uint b0 = ((tg_id & ~low_mask) << 1u) | (tg_id & low_mask);
  uint b1 = b0 ^ p.delta;
  if (b0 >= p.num_buckets || b1 >= p.num_buckets) return;

  uint n_pre0 = pre_len[b0], n_pre1 = pre_len[b1];
  uint n_post0 = post_len[b0], n_post1 = post_len[b1];
  if (n_pre0 + n_pre1 == 0u) {
    if (tid == 0u) grad_partial[tg_id] = 0.0f;
    return;
  }
  if (n_post0 > p.max_tg_pair_cap || n_post1 > p.max_tg_pair_cap) {
    if (tid == 0u) grad_partial[tg_id] = 0.0f;  // Tier-2 CPU UMA fallback
    return;
  }

  uint sp0 = pre_start[b0], sp1 = pre_start[b1];
  uint sq0 = post_start[b0], sq1 = post_start[b1];

  uint gx[L32], gz[L32];
  for (uint l = 0u; l < L32; ++l) { gx[l] = p.gx[l]; gz[l] = p.gz[l]; }

  threadgroup atomic_uint ht0[kHashCap];  // 8 KB: post bucket b0
  threadgroup atomic_uint ht1[kHashCap];  // 8 KB: post bucket b1
  threadgroup float simd_grad[8];

  uint hcap0 = build_post_bucket_ht<L32>(ht0, post_x, post_z, p.post_cap, sq0, n_post0, tid, tgs);
  uint hcap1 = build_post_bucket_ht<L32>(ht1, post_x, post_z, p.post_cap, sq1, n_post1, tid, tgs);

  float my_grad = 0.0f;
  uint total_pre = n_pre0 + n_pre1;
  for (uint local_id = tid; local_id < total_pre; local_id += tgs) {
    bool from_b1 = (local_id >= n_pre0);
    uint src = from_b1 ? (sp1 + (local_id - n_pre0)) : (sp0 + local_id);
    uint wx[L32], wz[L32];
    load_word<L32>(pre_x, pre_z, p.pre_cap, src, wx, wz);
    int si = heisenberg_sign<L32>(gx, gz, wx, wz);

    float abar_p = from_b1
                       ? lookup_post_adj<L32>(ht1, hcap1, post_x, post_z, post_adj, p.post_cap, sq1, n_post1, wx, wz)
                       : lookup_post_adj<L32>(ht0, hcap0, post_x, post_z, post_adj, p.post_cap, sq0, n_post0, wx, wz);
    if (si == 0) {
      pre_adj[src] = abar_p;
    } else {
      uint qx[L32], qz[L32];
      for (uint l = 0u; l < L32; ++l) { qx[l] = wx[l] ^ gx[l]; qz[l] = wz[l] ^ gz[l]; }
      float abar_q = from_b1
                         ? lookup_post_adj<L32>(ht0, hcap0, post_x, post_z, post_adj, p.post_cap, sq0, n_post0, qx, qz)
                         : lookup_post_adj<L32>(ht1, hcap1, post_x, post_z, post_adj, p.post_cap, sq1, n_post1, qx, qz);
      float s = float(si);
      pre_adj[src] = p.ct * abar_p + s * p.st * abar_q;
      my_grad += pre_c[src] * (-p.st * abar_p + s * p.ct * abar_q);
    }
  }

  float sg = simd_sum(my_grad);
  if (simd_lane == 0u) simd_grad[simd_id] = sg;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint num_simds = tgs >> 5u;
    float gsum = 0.0f;
    for (uint s = 0u; s < num_simds; ++s) gsum += simd_grad[s];
    grad_partial[tg_id] = gsum;
  }
}

template <uint L32>
kernel void vjp_rotate_delta0_kernel(device const uint* pre_x         [[buffer(0)]],
                                     device const uint* pre_z         [[buffer(1)]],
                                     device const float* pre_c        [[buffer(2)]],
                                     device const uint* pre_start     [[buffer(3)]],
                                     device const uint* pre_len       [[buffer(4)]],
                                     device const uint* post_x        [[buffer(5)]],
                                     device const uint* post_z        [[buffer(6)]],
                                     device const float* post_adj     [[buffer(7)]],
                                     device const uint* post_start    [[buffer(8)]],
                                     device const uint* post_len      [[buffer(9)]],
                                     device float* pre_adj            [[buffer(10)]],
                                     device float* grad_partial       [[buffer(11)]],
                                     constant VjpRotateParams& p      [[buffer(12)]],
                                     uint b                           [[threadgroup_position_in_grid]],
                                     uint tid                         [[thread_position_in_threadgroup]],
                                     uint tgs                         [[threads_per_threadgroup]],
                                     uint simd_lane                   [[thread_index_in_simdgroup]],
                                     uint simd_id                     [[simdgroup_index_in_threadgroup]]) {
  if (b >= p.num_buckets) return;
  uint n_pre = pre_len[b], n_post = post_len[b];
  if (n_pre == 0u || n_post > p.max_tg_pair_cap) {
    if (tid == 0u) grad_partial[b] = 0.0f;
    return;
  }

  uint sp = pre_start[b], sq = post_start[b];
  uint gx[L32], gz[L32];
  for (uint l = 0u; l < L32; ++l) { gx[l] = p.gx[l]; gz[l] = p.gz[l]; }

  threadgroup atomic_uint ht[kHashCap];
  threadgroup float simd_grad[8];
  uint hcap = build_post_bucket_ht<L32>(ht, post_x, post_z, p.post_cap, sq, n_post, tid, tgs);

  float my_grad = 0.0f;
  for (uint i = tid; i < n_pre; i += tgs) {
    uint src = sp + i;
    uint wx[L32], wz[L32];
    load_word<L32>(pre_x, pre_z, p.pre_cap, src, wx, wz);
    int si = heisenberg_sign<L32>(gx, gz, wx, wz);
    float abar_p = lookup_post_adj<L32>(ht, hcap, post_x, post_z, post_adj, p.post_cap, sq, n_post, wx, wz);
    if (si == 0) {
      pre_adj[src] = abar_p;
    } else {
      uint qx[L32], qz[L32];
      for (uint l = 0u; l < L32; ++l) { qx[l] = wx[l] ^ gx[l]; qz[l] = wz[l] ^ gz[l]; }
      float abar_q = lookup_post_adj<L32>(ht, hcap, post_x, post_z, post_adj, p.post_cap, sq, n_post, qx, qz);
      float s = float(si);
      pre_adj[src] = p.ct * abar_p + s * p.st * abar_q;
      my_grad += pre_c[src] * (-p.st * abar_p + s * p.ct * abar_q);
    }
  }

  float sg = simd_sum(my_grad);
  if (simd_lane == 0u) simd_grad[simd_id] = sg;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint num_simds = tgs >> 5u;
    float gsum = 0.0f;
    for (uint s = 0u; s < num_simds; ++s) gsum += simd_grad[s];
    grad_partial[b] = gsum;
  }
}

// ============================================================================
// Explicit Template Instantiations for W = 1 (L32=2), W = 2 (L32=4), W = 4 (L32=8)
// ============================================================================

#define INSTANTIATE_PAULI_KERNELS(SUFFIX, L32)                                            \
  template [[host_name("clifford_" #SUFFIX)]] kernel void clifford_kernel<L32>(           \
      device const uint*, device const uint*, device const float*, device const uint*,    \
      device const uint*, device uint*, device uint*, device float*, device uint*,        \
      device uint*, device BucketTelemetry*, device const StatusFlags*,                   \
      constant CliffordParams&, uint, uint, uint, uint, uint);                            \
  template [[host_name("noise_1q_" #SUFFIX)]] kernel void noise_depol_kernel<L32, false>( \
      device const uint*, device const uint*, device const float*, device const uint*,    \
      device const uint*, device uint*, device uint*, device float*, device uint*,        \
      device uint*, device BucketTelemetry*, device const StatusFlags*,                   \
      constant NoiseParams&, uint, uint, uint, uint, uint);                               \
  template [[host_name("noise_2q_" #SUFFIX)]] kernel void noise_depol_kernel<L32, true>(  \
      device const uint*, device const uint*, device const float*, device const uint*,    \
      device const uint*, device uint*, device uint*, device float*, device uint*,        \
      device uint*, device BucketTelemetry*, device const StatusFlags*,                   \
      constant NoiseParams&, uint, uint, uint, uint, uint);                               \
  template [[host_name("rotate_merge_" #SUFFIX)]] kernel void rotate_merge_kernel<L32>(   \
      device const uint*, device const uint*, device const float*, device const uint*,    \
      device const uint*, device uint*, device uint*, device float*, device const uint*,  \
      device uint*, device BucketTelemetry*, device const StatusFlags*,                   \
      constant RotateParams&, uint, uint, uint, uint, uint);                              \
  template [[host_name("rotate_merge_delta0_" #SUFFIX)]] kernel void                      \
      rotate_merge_delta0_kernel<L32>(                                                    \
          device const uint*, device const uint*, device const float*, device const uint*,\
          device const uint*, device uint*, device uint*, device float*,                  \
          device const uint*, device uint*, device BucketTelemetry*,                      \
          device const StatusFlags*, constant RotateParams&, uint, uint, uint, uint, uint);                          \
  template [[host_name("split_count_" #SUFFIX)]] kernel void split_count_kernel<L32>(     \
      device const uint*, device const uint*, device const uint*, device const uint*,     \
      device uint*, constant SplitParams&, uint, uint, uint, uint, uint);                 \
  template [[host_name("split_scatter_" #SUFFIX)]] kernel void split_scatter_kernel<L32>( \
      device const uint*, device const uint*, device const float*, device const uint*,    \
      device const uint*, device uint*, device uint*, device float*, device const uint*,  \
      constant SplitParams&, uint, uint, uint);                                           \
  template [[host_name("compact_slabs_" #SUFFIX)]] kernel void compact_slabs_kernel<L32>( \
      device const uint*, device const uint*, device const float*, device const uint*,    \
      device const uint*, device uint*, device uint*, device float*, device const uint*,  \
      constant CompactParams&, uint, uint, uint);                                         \
  template [[host_name("vjp_clifford_" #SUFFIX)]] kernel void vjp_simple_kernel<L32, 0u>( \
      device const uint*, device const uint*, device const uint*, device const uint*,     \
      device const uint*, device const uint*, device const float*, device const uint*,    \
      device const uint*, device float*, constant VjpSimpleParams&, uint, uint, uint);    \
  template [[host_name("vjp_noise_1q_" #SUFFIX)]] kernel void vjp_simple_kernel<L32, 1u>( \
      device const uint*, device const uint*, device const uint*, device const uint*,     \
      device const uint*, device const uint*, device const float*, device const uint*,    \
      device const uint*, device float*, constant VjpSimpleParams&, uint, uint, uint);    \
  template [[host_name("vjp_noise_2q_" #SUFFIX)]] kernel void vjp_simple_kernel<L32, 2u>( \
      device const uint*, device const uint*, device const uint*, device const uint*,     \
      device const uint*, device const uint*, device const float*, device const uint*,    \
      device const uint*, device float*, constant VjpSimpleParams&, uint, uint, uint);    \
  template [[host_name("vjp_rotate_" #SUFFIX)]] kernel void vjp_rotate_kernel<L32>(       \
      device const uint*, device const uint*, device const float*, device const uint*,    \
      device const uint*, device const uint*, device const uint*, device const float*,    \
      device const uint*, device const uint*, device float*, device float*,               \
      constant VjpRotateParams&, uint, uint, uint, uint, uint);                           \
  template [[host_name("vjp_rotate_delta0_" #SUFFIX)]] kernel void                        \
      vjp_rotate_delta0_kernel<L32>(                                                      \
          device const uint*, device const uint*, device const float*, device const uint*,\
          device const uint*, device const uint*, device const uint*, device const float*,\
          device const uint*, device const uint*, device float*, device float*,           \
          constant VjpRotateParams&, uint, uint, uint, uint, uint);

INSTANTIATE_PAULI_KERNELS(w1, 2u)
INSTANTIATE_PAULI_KERNELS(w2, 4u)
INSTANTIATE_PAULI_KERNELS(w4, 8u)
