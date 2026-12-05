// CPU attention and host-side data generation. View is ContigView or PagedView.
//
// For every slot s and head h, with n = lens[s]:
//   score_i = dot(q, k_i) * kScoreScale,  w = softmax(score),  out = sum_i w_i * v_i
// Memory at or beyond token n in the last run may hold anything, including NaN.
// Templates are explicitly instantiated for ContigView and PagedView.
#pragma once
#include "kv_layout.h"

namespace cpa {

struct HostBatch {
  int nslots;
  int heads;
  const int* lens;      // [nslots] tokens to attend over, each >= 1
  const half_bits* q;   // [nslots][heads][128] FP16
  float* out;           // [nslots][heads][128] FP32
};

// Reference: plain scalar C++, one thread, two passes. Kept simple on purpose; the
// correctness oracle. If dots != nullptr, also writes the unscaled dot products to
// dots[(slot * heads + head) * dots_stride + token].
template <class View>
void attn_scalar(const View& kv, const HostBatch& b, float* dots = nullptr, int dots_stride = 0);

// AVX2/FMA/F16C version. threads == 1 is the sequential timing baseline and threads > 1
// is the OpenMP version, so both run the same vector code. Parallel over (slot, head),
// and within a head over token chunks when there are fewer (slot, head) pairs than threads.
template <class View>
void attn_avx2(const View& kv, const HostBatch& b, int threads);

// Write K and V for the given ranges / Q for (req, tok) pairs. Threaded with static
// scheduling so first touch places memory near the threads that read it.
template <class View>
void gen_kv_host(const View& kv, const GenRange* ranges, int nranges, std::uint64_t seed, int threads);
void gen_q_host(half_bits* q, const int* req, const int* tok, int nslots, int heads,
                std::uint64_t seed, int threads);

float half_to_float(half_bits h);

}  // namespace cpa
