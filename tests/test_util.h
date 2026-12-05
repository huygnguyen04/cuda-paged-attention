// Shared by test_cpu.cpp and test_gpu.cu: pass/fail bookkeeping, attention test cases with a
// float64 reference, and host storage for the two KV layouts.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "kv_layout.h"
#include "kvgen.h"

namespace cpa_test {

using namespace cpa;

// Outputs are weighted averages of V and |V| <= 1, so an absolute error is already normalised
// by max|V|. FP16 values near 1 are 2^-10 (about 1e-3) apart, so 1e-5 is about 100 times
// finer than the precision of the stored data.
constexpr double kAbsTol = 1e-5;
// Relative error is reported only where the reference is not close to zero.
constexpr double kRelThreshold = 1e-2;

// FP16 quiet NaN. Everything that no token was written to holds this value.
constexpr half_bits kNanHalf = 0x7e00;

// ---------------------------------------------------------------------------------------
// Pass/fail bookkeeping

struct Totals {
  int passed = 0, failed = 0;  // groups
};
inline Totals& totals() {
  static Totals t;
  return t;
}

// One group of checks prints one line.
class Group {
 public:
  explicit Group(std::string name) : name_(std::move(name)) {}

  std::string context;  // what is being checked now, printed with a failure

  bool expect(bool ok, const char* what) {
    ++checks_;
    if (!ok && ++failures_ <= 5) std::printf("  FAILED %s [%s]: %s\n", name_.c_str(), context.c_str(), what);
    return ok;
  }

  // Compare attention outputs with the float64 reference.
  void expect_close(const float* got, const std::vector<double>& want) {
    double worst = 0.0;
    for (std::size_t i = 0; i < want.size(); ++i) {
      double err = std::fabs(double(got[i]) - want[i]);
      if (std::isnan(err)) err = std::numeric_limits<double>::infinity();
      worst = std::max(worst, err);
      if (std::fabs(want[i]) >= kRelThreshold) max_rel_ = std::max(max_rel_, err / std::fabs(want[i]));
    }
    max_abs_ = std::max(max_abs_, worst);
    has_error_ = true;
    expect(worst <= kAbsTol, "output differs from the float64 reference by more than the tolerance");
  }

  void finish() {
    std::printf("%-4s %-46s %9lld checks", failures_ ? "FAIL" : "PASS", name_.c_str(), checks_);
    if (has_error_) std::printf("  max abs err %.2e  max rel err %.2e", max_abs_, max_rel_);
    if (failures_) std::printf("  (%lld failed)", failures_);
    std::printf("\n");
    std::fflush(stdout);
    ++(failures_ ? totals().failed : totals().passed);
  }

 private:
  std::string name_;
  long long checks_ = 0, failures_ = 0;
  double max_abs_ = 0, max_rel_ = 0;
  bool has_error_ = false;
};

inline void print_tolerance() {
  std::printf("Tolerance: max abs error %.0e (normalised by max|V| = 1; FP16 spacing near 1 is 9.8e-04).\n"
              "Relative error is reported for elements with |reference| >= %.0e.\n\n",
              kAbsTol, kRelThreshold);
}

inline int report_totals() {
  std::printf("\n%s: %d groups passed, %d failed\n", totals().failed ? "FAIL" : "PASS",
              totals().passed, totals().failed);
  return totals().failed ? 1 : 0;
}

// Small reproducible random numbers.
class Rng {
 public:
  explicit Rng(std::uint64_t seed) : seed_(seed) {}
  int range(int lo, int hi) {  // inclusive
    return lo + int(mix64(seed_ + 0x9e3779b97f4a7c15ull * ++n_) % std::uint64_t(hi - lo + 1));
  }

 private:
  std::uint64_t seed_, n_ = 0;
};

// ---------------------------------------------------------------------------------------
// Attention test cases

// A batch of slots. Values come from the generator, except that the K row of every "peak"
// token is pointed along the query: k = +-2 with the sign of q. Its score is then about 22,
// far above the few units that random rows reach, so the peaks take all the softmax weight.
struct AttnCase {
  std::string name;
  int heads;
  std::vector<int> lens;                // tokens attended over, per slot
  std::vector<int> ids;                 // request ids, per slot
  std::vector<std::vector<int>> peaks;  // per slot
  std::uint64_t seed = 759;

  int nslots() const { return int(lens.size()); }
  int max_len() const { return *std::max_element(lens.begin(), lens.end()); }
  int total_tokens() const {
    int n = 0;
    for (int l : lens) n += l;
    return n;
  }
};

// Integer numerators of one row. The query of a step that attends over n tokens has token
// index n.
inline void q_row(const AttnCase& c, int slot, int head, int* row) {
  const std::uint64_t key = row_key(c.seed, kQ, c.ids[slot], c.lens[slot], head);
  for (int d = 0; d < kHeadDim; ++d) row[d] = value_int(key, kQ, d);
}
inline void kv_row(const AttnCase& c, int slot, int kv, int head, int tok, int* row) {
  const std::vector<int>& peaks = c.peaks[slot];
  if (kv == kK && std::find(peaks.begin(), peaks.end(), tok) != peaks.end()) {
    q_row(c, slot, head, row);
    for (int d = 0; d < kHeadDim; ++d) row[d] = row[d] >= 0 ? value_range(kK) : -value_range(kK);
    return;
  }
  const std::uint64_t key = row_key(c.seed, kv, c.ids[slot], tok, head);
  for (int d = 0; d < kHeadDim; ++d) row[d] = value_int(key, kv, d);
}

struct Reference {
  std::vector<double> out;  // [slot][head][128]
  std::vector<float> dots;  // [slot * heads + head][stride], exact, 0 past the last token
  int stride;               // the longest sequence, with no spare room
};

// Dot products in integers, then the softmax in float64.
inline Reference make_reference(const AttnCase& c) {
  Reference r;
  r.stride = c.max_len();
  r.out.assign(std::size_t(c.nslots()) * c.heads * kHeadDim, 0.0);
  r.dots.assign(std::size_t(c.nslots()) * c.heads * r.stride, 0.0f);
  std::vector<double> score(r.stride);
  int q[kHeadDim], row[kHeadDim];
  for (int s = 0; s < c.nslots(); ++s) {
    for (int h = 0; h < c.heads; ++h) {
      const std::size_t sh = std::size_t(s) * c.heads + h;
      q_row(c, s, h, q);
      for (int t = 0; t < c.lens[s]; ++t) {
        kv_row(c, s, kK, h, t, row);
        long long dot = 0;
        for (int d = 0; d < kHeadDim; ++d) dot += (long long)(q[d]) * row[d];
        // Q and K are both n / 128, so the dot product is an integer over 2^14.
        r.dots[sh * r.stride + t] = float(double(dot) / 16384.0);
        score[t] = double(dot) / 16384.0 * double(kScoreScale);
      }
      const double top = *std::max_element(score.begin(), score.begin() + c.lens[s]);
      double sum = 0.0;
      double* out = &r.out[sh * kHeadDim];
      for (int t = 0; t < c.lens[s]; ++t) {
        const double w = std::exp(score[t] - top);
        sum += w;
        kv_row(c, s, kV, h, t, row);
        for (int d = 0; d < kHeadDim; ++d) out[d] += w * row[d] / 1024.0;
      }
      for (int d = 0; d < kHeadDim; ++d) out[d] /= sum;
    }
  }
  return r;
}

// ---------------------------------------------------------------------------------------
// Host storage for a case

// PagedHostile is PagedShuffled with finite padding built to win the softmax: K rows pointed
// along the query and V = 1. Kernels that skip the `valid` select in the running maximum pass
// with NaN padding, because fmaxf ignores NaN, but fail here.
enum class Layout { Contig, PagedOrdered, PagedShuffled, PagedHostile };
constexpr Layout kAllLayouts[] = {Layout::Contig, Layout::PagedOrdered, Layout::PagedShuffled, Layout::PagedHostile};
inline const char* layout_name(Layout l) {
  return l == Layout::Contig ? "contiguous" : l == Layout::PagedOrdered ? "paged ordered"
         : l == Layout::PagedShuffled ? "paged shuffled" : "paged, hostile padding";
}

struct HostKv {
  int heads = 0;
  std::vector<half_bits> data;          // the buffers of all slots, or the page pool
  std::vector<std::uint64_t> slot_off;  // contiguous only
  std::vector<int> slot_cap;
  std::vector<int> table, table_off;    // paged only

  ContigView contig() { return {data.data(), slot_off.data(), slot_cap.data(), heads}; }
  PagedView paged() { return {data.data(), table.data(), table_off.data(), heads}; }
};

// Address space for the given lengths, filled with NaN. Slots get spare capacity or the pool
// gets spare pages, so reading or writing the wrong place meets a NaN.
inline HostKv make_storage(const std::vector<int>& lens, int heads, Layout layout, std::uint64_t seed) {
  HostKv kv;
  kv.heads = heads;
  const int n = int(lens.size());
  if (layout == Layout::Contig) {
    kv.slot_off.resize(n);
    kv.slot_cap.resize(n);
    std::uint64_t end = 0;
    for (int s = n - 1; s >= 0; --s) {  // last slot first, so offsets are not in slot order
      kv.slot_cap[s] = (pages_for(lens[s]) + s % 3) * kPageTokens;
      kv.slot_off[s] = end;
      end += std::uint64_t(2) * heads * kv.slot_cap[s] * kHeadDim;
    }
    kv.data.assign(end, kNanHalf);
    return kv;
  }
  int pages = 0;
  for (int len : lens) {
    kv.table_off.push_back(pages);
    pages += pages_for(len);
  }
  std::vector<int> order(pages + 5);
  for (std::size_t i = 0; i < order.size(); ++i) order[i] = int(i);
  if (layout == Layout::PagedShuffled || layout == Layout::PagedHostile) {
    Rng rng(seed);
    for (int i = int(order.size()) - 1; i > 0; --i) std::swap(order[i], order[rng.range(0, i)]);
  }
  kv.table.assign(order.begin(), order.begin() + pages);
  kv.data.assign(order.size() * page_elems(heads), kNanHalf);
  return kv;
}

template <class View>
void write_case(const AttnCase& c, const View& view) {
  int row[kHeadDim];
  for (int s = 0; s < c.nslots(); ++s)
    for (int kv = kK; kv <= kV; ++kv)
      for (int h = 0; h < c.heads; ++h)
        for (int t = 0; t < c.lens[s]; ++t) {
          kv_row(c, s, kv, h, t, row);
          half_bits* dst = view.run_ptr(s, kv, h, t / kPageTokens) + (t % kPageTokens) * kHeadDim;
          for (int d = 0; d < kHeadDim; ++d) dst[d] = half_from_scaled(row[d], value_shift(kv));
        }
}

// Ranges that fill every slot the way a replay does: the prefix and the newest token separately.
inline std::vector<GenRange> split_ranges(const std::vector<int>& lens, const std::vector<int>& ids) {
  std::vector<GenRange> ranges;
  for (int s = 0; s < int(lens.size()); ++s) {
    if (lens[s] > 1) ranges.push_back({s, ids[s], 0, lens[s] - 1});
    ranges.push_back({s, ids[s], lens[s] - 1, 1});
  }
  return ranges;
}

// What gen_kv_host and the device generator must produce, one row at a time.
template <class View>
void write_ranges(const View& view, const std::vector<GenRange>& ranges, std::uint64_t seed) {
  for (const GenRange& r : ranges)
    for (int kv = kK; kv <= kV; ++kv)
      for (int h = 0; h < view.heads; ++h)
        for (int t = r.first_tok; t < r.first_tok + r.count; ++t)
          fill_row(view.run_ptr(r.slot, kv, h, t / kPageTokens) + (t % kPageTokens) * kHeadDim, seed, kv, r.key, t, h);
}

inline HostKv place_case(const AttnCase& c, Layout layout) {
  HostKv kv = make_storage(c.lens, c.heads, layout, 1);
  if (layout == Layout::Contig) write_case(c, kv.contig());
  else write_case(c, kv.paged());
  if (layout == Layout::PagedHostile) {
    const PagedView view = kv.paged();
    int q[kHeadDim];
    for (int s = 0; s < c.nslots(); ++s)
      for (int h = 0; h < c.heads; ++h) {
        q_row(c, s, h, q);
        for (int t = c.lens[s]; t < pages_for(c.lens[s]) * kPageTokens; ++t) {
          half_bits* k = view.run_ptr(s, kK, h, t / kPageTokens) + (t % kPageTokens) * kHeadDim;
          half_bits* v = view.run_ptr(s, kV, h, t / kPageTokens) + (t % kPageTokens) * kHeadDim;
          for (int d = 0; d < kHeadDim; ++d) {
            k[d] = half_from_scaled(q[d] >= 0 ? value_range(kK) : -value_range(kK), value_shift(kK));
            v[d] = half_from_scaled(value_range(kV), value_shift(kV));
          }
        }
      }
  }
  return kv;
}

inline std::vector<half_bits> make_queries(const AttnCase& c) {
  std::vector<half_bits> q;
  int row[kHeadDim];
  for (int s = 0; s < c.nslots(); ++s)
    for (int h = 0; h < c.heads; ++h) {
      q_row(c, s, h, row);
      for (int d = 0; d < kHeadDim; ++d) q.push_back(half_from_scaled(row[d], value_shift(kQ)));
    }
  return q;
}

// ---------------------------------------------------------------------------------------

inline AttnCase make_case(std::string name, int heads, std::vector<int> lens) {
  AttnCase c;
  c.name = std::move(name);
  c.heads = heads;
  c.lens = std::move(lens);
  for (int s = 0; s < c.nslots(); ++s) c.ids.push_back(1000 - 37 * s + (s > 20 ? 5000 : 0));
  c.peaks.resize(c.lens.size());
  return c;
}

// Lengths sit on and around the edges of a page (16), of the four warps (64) and of the
// split-K chunks, plus the longest context.
inline std::vector<AttnCase> attention_cases() {
  std::vector<AttnCase> cases;
  for (int len : {1, 15, 16, 17, 31, 33, 63, 64, 65, 127, 128, 129, 255, 257, 513, 2047, 2048})
    cases.push_back(make_case("2 slots of length " + std::to_string(len), 2, {len, len}));

  cases.push_back(make_case("one slot, one head, 2047 tokens", 1, {2047}));
  cases.push_back(make_case("32 heads", 32, {100, 33}));
  cases.push_back(make_case("mixed lengths", 3, {17, 2048, 1, 15, 16, 129, 31, 33, 2047, 63, 65, 127}));

  Rng rng(42);
  std::vector<int> lens;
  for (int s = 0; s < 40; ++s) lens.push_back(rng.range(1, 400));
  cases.push_back(make_case("40 random lengths", 2, lens));

  // One token dominates: the first, one in the middle, or the last, which lies in a partly
  // filled run in every slot. Merging partial results must then rescale by about e^-20.
  AttnCase c = make_case("one dominant token", 2, {2047, 2047, 2047, 129, 21, 700});
  c.peaks = {{0}, {1000}, {2046}, {128}, {20}, {650}};
  cases.push_back(c);
  // Two equal scores far apart share the weight equally.
  c = make_case("two tied dominant tokens", 2, {2047, 129, 18});
  c.peaks = {{5, 2046}, {0, 128}, {1, 2}};
  cases.push_back(c);
  return cases;
}

}  // namespace cpa_test
