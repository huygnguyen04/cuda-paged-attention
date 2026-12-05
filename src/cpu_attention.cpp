// CPU attention (scalar reference and AVX2/OpenMP) and host-side data generation.
#include "cpu_attention.h"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "kvgen.h"

namespace cpa {

float half_to_float(half_bits h) {
  const std::uint32_t sign = std::uint32_t(h & 0x8000u) << 16;
  const std::uint32_t expo = (h >> 10) & 0x1fu;
  const std::uint32_t mant = h & 0x3ffu;
  std::uint32_t bits;
  if (expo == 0x1f) {
    bits = sign | 0x7f800000u | (mant << 13);  // inf or NaN
  } else if (expo != 0) {
    bits = sign | ((expo + 112) << 23) | (mant << 13);
  } else if (mant == 0) {
    bits = sign;
  } else {  // subnormal half: normalise it into a normal float
    int shift = 0;
    std::uint32_t m = mant;
    while (!(m & 0x400u)) { m <<= 1; ++shift; }
    bits = sign | (std::uint32_t(113 - shift) << 23) | ((m & 0x3ffu) << 13);
  }
  float f;
  std::memcpy(&f, &bits, sizeof f);
  return f;
}

// ---------------------------------------------------------------- scalar reference

template <class View>
void attn_scalar(const View& kv, const HostBatch& b, float* dots, int dots_stride) {
  std::vector<float> score;
  for (int s = 0; s < b.nslots; ++s) {
    const int n = b.lens[s];
    score.assign(std::size_t(n), 0.f);
    for (int h = 0; h < b.heads; ++h) {
      const half_bits* q = b.q + (std::size_t(s) * b.heads + h) * kHeadDim;
      float* out = b.out + (std::size_t(s) * b.heads + h) * kHeadDim;
      float* dot_out = dots ? dots + (std::size_t(s) * b.heads + h) * dots_stride : nullptr;

      // Pass 1: scores and their maximum.
      float m = -FLT_MAX;
      for (int i = 0; i < n; ++i) {
        const half_bits* k = kv.run_ptr(s, kK, h, i / kPageTokens) + (i % kPageTokens) * kHeadDim;
        float dot = 0.f;
        for (int d = 0; d < kHeadDim; ++d) dot += half_to_float(q[d]) * half_to_float(k[d]);
        if (dot_out) dot_out[i] = dot;
        score[i] = dot * kScoreScale;
        m = std::max(m, score[i]);
      }
      // Pass 2: softmax weights, then the weighted sum of V.
      float sum = 0.f;
      for (int i = 0; i < n; ++i) {
        score[i] = std::exp(score[i] - m);
        sum += score[i];
      }
      for (int d = 0; d < kHeadDim; ++d) out[d] = 0.f;
      for (int i = 0; i < n; ++i) {
        const half_bits* v = kv.run_ptr(s, kV, h, i / kPageTokens) + (i % kPageTokens) * kHeadDim;
        const float w = score[i] / sum;
        for (int d = 0; d < kHeadDim; ++d) out[d] += w * half_to_float(v[d]);
      }
    }
  }
}

// ---------------------------------------------------------------- AVX2 kernel

namespace {

// Unnormalised partial softmax result over a range of tokens (see DESIGN.md section 3).
struct Partial {
  float m;
  float s;
  alignas(32) float o[kHeadDim];
};

inline __m256 load_half8(const half_bits* p) {
  return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
}

inline float hsum(__m256 v) {
  __m128 x = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  x = _mm_add_ps(x, _mm_movehl_ps(x, x));
  x = _mm_add_ss(x, _mm_shuffle_ps(x, x, 1));
  return _mm_cvtss_f32(x);
}

// q.k over 128 dims; four accumulators hide the FMA latency. Every partial sum is an
// exact FP32 value for the synthetic data, so the order does not matter.
inline float dot128(const float* q, const half_bits* k) {
  __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
  for (int j = 0; j < kHeadDim; j += 32) {
    a0 = _mm256_fmadd_ps(_mm256_load_ps(q + j), load_half8(k + j), a0);
    a1 = _mm256_fmadd_ps(_mm256_load_ps(q + j + 8), load_half8(k + j + 8), a1);
    a2 = _mm256_fmadd_ps(_mm256_load_ps(q + j + 16), load_half8(k + j + 16), a2);
    a3 = _mm256_fmadd_ps(_mm256_load_ps(q + j + 24), load_half8(k + j + 24), a3);
  }
  return hsum(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
}

// Online softmax over tokens [t0, t1) of one (slot, head). t0 is a multiple of 16.
// Only tokens below t1 are read, so padding is never touched.
template <class View>
void attend_range(const View& kv, int slot, int head, const float* q, int t0, int t1, Partial& p) {
  p.m = -FLT_MAX;
  p.s = 0.f;
  for (int d = 0; d < kHeadDim; ++d) p.o[d] = 0.f;

  for (int run = t0 / kPageTokens; run * kPageTokens < t1; ++run) {
    const int nt = std::min(kPageTokens, t1 - run * kPageTokens);
    const half_bits* kp = kv.run_ptr(slot, kK, head, run);
    const half_bits* vp = kv.run_ptr(slot, kV, head, run);

    float w[kPageTokens];
    float run_max = -FLT_MAX;
    for (int t = 0; t < nt; ++t) {
      w[t] = dot128(q, kp + t * kHeadDim) * kScoreScale;
      run_max = std::max(run_max, w[t]);
    }
    // One rescale per run of 16 tokens. exp(-FLT_MAX - x) is 0, so the first run is safe.
    const float m_new = std::max(p.m, run_max);
    const float scale = std::exp(p.m - m_new);
    p.m = m_new;
    float wsum = 0.f;
    for (int t = 0; t < nt; ++t) {
      w[t] = std::exp(w[t] - m_new);
      wsum += w[t];
    }
    p.s = p.s * scale + wsum;

    // V pass: 64 dims at a time are kept in 8 registers while we walk the run's tokens,
    // so V is read row by row and the output is touched once per run, not once per token.
    const __m256 vscale = _mm256_set1_ps(scale);
    for (int g = 0; g < kHeadDim; g += 64) {
      __m256 acc[8];
      for (int j = 0; j < 8; ++j) acc[j] = _mm256_setzero_ps();
      for (int t = 0; t < nt; ++t) {
        const __m256 wt = _mm256_set1_ps(w[t]);
        const half_bits* v = vp + t * kHeadDim + g;
        for (int j = 0; j < 8; ++j) acc[j] = _mm256_fmadd_ps(wt, load_half8(v + 8 * j), acc[j]);
      }
      for (int j = 0; j < 8; ++j) {
        float* o = p.o + g + 8 * j;
        _mm256_store_ps(o, _mm256_fmadd_ps(_mm256_load_ps(o), vscale, acc[j]));
      }
    }
  }
}

// Merge b into a.
void merge(Partial& a, const Partial& b) {
  const float m = std::max(a.m, b.m);
  const float ea = std::exp(a.m - m);
  const float eb = std::exp(b.m - m);
  a.s = a.s * ea + b.s * eb;
  for (int d = 0; d < kHeadDim; ++d) a.o[d] = a.o[d] * ea + b.o[d] * eb;
  a.m = m;
}

void write_normalised(const Partial& p, float* out) {
  const float inv = 1.f / p.s;
  for (int d = 0; d < kHeadDim; ++d) out[d] = p.o[d] * inv;
}

void convert_q(const half_bits* q, float* qf) {
  for (int d = 0; d < kHeadDim; d += 8) _mm256_store_ps(qf + d, load_half8(q + d));
}

struct Task {
  int pair;
  int t0, t1;
};

}  // namespace

template <class View>
void attn_avx2(const View& kv, const HostBatch& b, int threads) {
  if (threads < 1) {
    std::fprintf(stderr, "attn_avx2: threads must be >= 1\n");
    std::exit(1);
  }
  const int pairs = b.nslots * b.heads;

  // Whole (slot, head) per task: enough pairs to keep every thread busy.
  auto whole_pair = [&](int pair) {
    const int slot = pair / b.heads;
    alignas(32) float qf[kHeadDim];
    Partial p;
    convert_q(b.q + std::size_t(pair) * kHeadDim, qf);
    attend_range(kv, slot, pair % b.heads, qf, 0, b.lens[slot], p);
    write_normalised(p, b.out + std::size_t(pair) * kHeadDim);
  };

  if (threads == 1) {
    for (int pair = 0; pair < pairs; ++pair) whole_pair(pair);
    return;
  }
  if (pairs >= threads) {
    // Lengths differ between slots, so hand out pairs dynamically.
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (int pair = 0; pair < pairs; ++pair) whole_pair(pair);
    return;
  }

  // Fewer pairs than threads: split each sequence into chunks of whole runs.
  const int per_pair = (threads + pairs - 1) / pairs;
  std::vector<Task> tasks;
  std::vector<int> first_task(std::size_t(pairs) + 1);
  for (int pair = 0; pair < pairs; ++pair) {
    first_task[pair] = int(tasks.size());
    const int n = b.lens[pair / b.heads];
    const int runs = pages_for(n);
    const int k = std::min(per_pair, runs);
    for (int j = 0; j < k; ++j) {
      const int r0 = int(std::int64_t(runs) * j / k), r1 = int(std::int64_t(runs) * (j + 1) / k);
      tasks.push_back({pair, r0 * kPageTokens, std::min(n, r1 * kPageTokens)});
    }
  }
  first_task[pairs] = int(tasks.size());

  std::vector<Partial> partial(tasks.size());
#pragma omp parallel for schedule(static) num_threads(threads)
  for (int i = 0; i < int(tasks.size()); ++i) {
    const Task& t = tasks[i];
    alignas(32) float qf[kHeadDim];
    convert_q(b.q + std::size_t(t.pair) * kHeadDim, qf);
    attend_range(kv, t.pair / b.heads, t.pair % b.heads, qf, t.t0, t.t1, partial[i]);
  }
#pragma omp parallel for schedule(static) num_threads(threads)
  for (int pair = 0; pair < pairs; ++pair) {
    for (int i = first_task[pair] + 1; i < first_task[pair + 1]; ++i)
      merge(partial[first_task[pair]], partial[i]);
    write_normalised(partial[first_task[pair]], b.out + std::size_t(pair) * kHeadDim);
  }
}

// ---------------------------------------------------------------- data generation

template <class View>
void gen_kv_host(const View& kv, const GenRange* ranges, int nranges, std::uint64_t seed, int threads) {
  for (int r = 0; r < nranges; ++r) {
    const GenRange g = ranges[r];
    const int heads = kv.heads;
    const long total = long(g.count) * heads;
    // One item is the K and V rows of one (token, head).
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1)
    for (long i = 0; i < total; ++i) {
      const int tok = g.first_tok + int(i / heads);
      const int head = int(i % heads);
      const std::size_t off = std::size_t(tok % kPageTokens) * kHeadDim;
      fill_row(kv.run_ptr(g.slot, kK, head, tok / kPageTokens) + off, seed, kK, g.key, tok, head);
      fill_row(kv.run_ptr(g.slot, kV, head, tok / kPageTokens) + off, seed, kV, g.key, tok, head);
    }
  }
}

void gen_q_host(half_bits* q, const int* req, const int* tok, int nslots, int heads,
                std::uint64_t seed, int threads) {
  const long total = long(nslots) * heads;
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1)
  for (long i = 0; i < total; ++i) {
    const int s = int(i / heads), h = int(i % heads);
    fill_row(q + std::size_t(i) * kHeadDim, seed, kQ, req[s], tok[s], h);
  }
}

template void attn_scalar<ContigView>(const ContigView&, const HostBatch&, float*, int);
template void attn_scalar<PagedView>(const PagedView&, const HostBatch&, float*, int);
template void attn_avx2<ContigView>(const ContigView&, const HostBatch&, int);
template void attn_avx2<PagedView>(const PagedView&, const HostBatch&, int);
template void gen_kv_host<ContigView>(const ContigView&, const GenRange*, int, std::uint64_t, int);
template void gen_kv_host<PagedView>(const PagedView&, const GenRange*, int, std::uint64_t, int);

}  // namespace cpa
