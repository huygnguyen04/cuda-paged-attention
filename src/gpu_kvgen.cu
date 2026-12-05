// Writes synthetic K, V and Q on the device. The values come from include/kvgen.h, the same
// code the host uses, so host and device produce identical bits.
#include <algorithm>
#include <stdexcept>

#include "gpu_attention.h"
#include "kvgen.h"

namespace cpa {

// One block per new token, one thread per dimension. A block writes the token's K and V for
// all heads. range_start[i] is the number of tokens in ranges 0 .. i-1.
template <class View>
__global__ void gen_kv_kernel(View kv, const GenRange* ranges, const int* range_start, int nranges,
                              std::uint64_t seed) {
  // Binary search for the range this block's token belongs to.
  const int block = blockIdx.x;
  int lo = 0, hi = nranges - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) / 2;
    if (range_start[mid] <= block) lo = mid;
    else hi = mid - 1;
  }
  const GenRange r = ranges[lo];
  const int tok = r.first_tok + (block - range_start[lo]);
  const int d = threadIdx.x;

  for (int head = 0; head < kv.heads; ++head) {
    for (int t = kK; t <= kV; ++t) {
      half_bits* run = kv.run_ptr(r.slot, t, head, tok / kPageTokens);
      run[(tok % kPageTokens) * kHeadDim + d] =
          value_bits(row_key(seed, t, r.key, tok, head), t, d);
    }
  }
}

// One block per slot, one thread per dimension.
__global__ void gen_q_kernel(half_bits* q, const int* key, const int* tok, int heads,
                             std::uint64_t seed) {
  const int slot = blockIdx.x, d = threadIdx.x;
  for (int head = 0; head < heads; ++head)
    q[(std::size_t(slot) * heads + head) * kHeadDim + d] =
        value_bits(row_key(seed, kQ, key[slot], tok[slot], head), kQ, d);
}

struct GenPlan::Impl {
  // A device array and the pinned host array it is filled from.
  template <class T>
  struct Upload {
    T* host = nullptr;
    T* dev = nullptr;
    explicit Upload(std::size_t n) {
      CPA_CUDA(cudaMallocHost(reinterpret_cast<void**>(&host), n * sizeof(T)));
      CPA_CUDA(cudaMalloc(reinterpret_cast<void**>(&dev), n * sizeof(T)));
    }
    ~Upload() {
      cudaFree(dev);
      cudaFreeHost(host);
    }
    Upload(const Upload&) = delete;
    Upload& operator=(const Upload&) = delete;
    void copy(std::size_t n, cudaStream_t stream) {
      CPA_CUDA(cudaMemcpyAsync(dev, host, n * sizeof(T), cudaMemcpyHostToDevice, stream));
    }
  };

  const int heads, max_ranges, max_slots;
  Upload<GenRange> ranges;
  Upload<int> range_start, q_key, q_tok;
  int nranges = 0, ntokens = 0, nslots = 0;

  Impl(int heads_, int max_ranges_, int max_slots_)
      : heads(heads_), max_ranges(max_ranges_), max_slots(max_slots_), ranges(max_ranges_),
        range_start(max_ranges_), q_key(max_slots_), q_tok(max_slots_) {}
};

GenPlan::GenPlan(int heads, int max_ranges, int max_slots)
    : p_(new Impl(heads, max_ranges, max_slots)) {}
GenPlan::~GenPlan() { delete p_; }

void GenPlan::update(const std::vector<GenRange>& ranges, const std::vector<int>& q_key,
                     const std::vector<int>& q_tok, cudaStream_t stream) {
  Impl& p = *p_;
  if (int(ranges.size()) > p.max_ranges || int(q_key.size()) > p.max_slots ||
      q_key.size() != q_tok.size())
    throw std::invalid_argument(
        "GenPlan::update: got " + std::to_string(ranges.size()) + " ranges, " +
        std::to_string(q_key.size()) + " query keys and " + std::to_string(q_tok.size()) +
        " query tokens, but the plan was made for " + std::to_string(p.max_ranges) +
        " ranges and " + std::to_string(p.max_slots) + " slots");

  p.nranges = 0;
  p.ntokens = 0;
  for (const GenRange& r : ranges) {
    if (r.count == 0) continue;
    p.ranges.host[p.nranges] = r;
    p.range_start.host[p.nranges] = p.ntokens;
    ++p.nranges;
    p.ntokens += r.count;
  }
  p.nslots = int(q_key.size());
  std::copy(q_key.begin(), q_key.end(), p.q_key.host);
  std::copy(q_tok.begin(), q_tok.end(), p.q_tok.host);

  if (p.nranges > 0) {
    p.ranges.copy(p.nranges, stream);
    p.range_start.copy(p.nranges, stream);
  }
  if (p.nslots > 0) {
    p.q_key.copy(p.nslots, stream);
    p.q_tok.copy(p.nslots, stream);
  }
}

template <class View>
void GenPlan::launch_kv(const View& kv, std::uint64_t seed, cudaStream_t stream) const {
  if (kv.heads != p_->heads)
    throw std::invalid_argument("GenPlan::launch_kv: view and plan disagree on the head count");
  if (p_->ntokens == 0) return;  // CUDA rejects a grid of zero blocks
  gen_kv_kernel<View><<<p_->ntokens, kHeadDim, 0, stream>>>(
      kv, p_->ranges.dev, p_->range_start.dev, p_->nranges, seed);
  CPA_CUDA(cudaGetLastError());
}

template void GenPlan::launch_kv(const ContigView&, std::uint64_t, cudaStream_t) const;
template void GenPlan::launch_kv(const PagedView&, std::uint64_t, cudaStream_t) const;

void GenPlan::launch_q(half_bits* q, std::uint64_t seed, cudaStream_t stream) const {
  if (p_->nslots == 0) return;
  gen_q_kernel<<<p_->nslots, kHeadDim, 0, stream>>>(
      q, p_->q_key.dev, p_->q_tok.dev, p_->heads, seed);
  CPA_CUDA(cudaGetLastError());
}

}  // namespace cpa
