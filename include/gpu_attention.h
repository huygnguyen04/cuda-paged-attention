// CUDA attention kernels and device-side data generation. Include from .cu files.
// Templates are explicitly instantiated for ContigView and PagedView.
#pragma once
#include <cuda_runtime.h>

#include <string>
#include <utility>
#include <vector>

#include "kv_layout.h"

namespace cpa {

enum class KernelKind {
  Basic,   // one block per (slot, head); scores in global scratch, then softmax, then V
  Opt,     // one block per (slot, head); online softmax, warp reductions, 16-byte loads
  SplitK,  // Opt applied to chunks of each sequence, then a combine kernel
};

struct GpuBatch {
  int nslots;
  int heads;
  const int* lens;     // device, [nslots], each >= 1
  const half_bits* q;  // device, [nslots][heads][128] FP16
  float* out;          // device, [nslots][heads][128] FP32
};

// Work decomposition and scratch memory for one set of sequence lengths. Reusable across
// any number of launches with the same lengths, and across layouts.
class AttnPlan {
 public:
  // Scratch is sized for the largest batch the plan will ever see.
  AttnPlan(KernelKind kind, int heads, int max_slots, int max_total_tokens, int chunk_tokens = 128);
  ~AttnPlan();
  AttnPlan(const AttnPlan&) = delete;
  AttnPlan& operator=(const AttnPlan&) = delete;

  // Rebuild the chunk table for new lengths and upload it on `stream`. Not kernel time.
  // Call only when earlier launches of this plan have finished.
  void update(const int* lens_host, int nslots, cudaStream_t stream);

  // Enqueue every kernel of this variant on `stream` (chunk and combine kernels for SplitK).
  template <class View>
  void launch(const View& kv, const GpuBatch& b, cudaStream_t stream) const;

  // Same math as launch(), but also writes unscaled dot products to
  // dots[(slot * heads + head) * stride + token] (device). For tests only.
  template <class View>
  void launch_with_dots(const View& kv, const GpuBatch& b, float* dots, int stride,
                        cudaStream_t stream) const;

  KernelKind kind() const;
  int kernels() const;             // kernel launches per call to launch()
  int blocks() const;              // blocks in the main kernel's grid
  int threads_per_block() const;

 private:
  struct Impl;
  Impl* p_;
};

// Device-side data generation, split like AttnPlan into uploads and kernel launches so that
// an event pair around the launches times kernels only.
class GenPlan {
 public:
  GenPlan(int heads, int max_ranges, int max_slots);
  ~GenPlan();
  GenPlan(const GenPlan&) = delete;
  GenPlan& operator=(const GenPlan&) = delete;

  // Copy the inputs to the device. q_key/q_tok give the (Request::id, token) of each slot's
  // query. Call only when earlier launches of this plan have finished.
  void update(const std::vector<GenRange>& ranges, const std::vector<int>& q_key,
              const std::vector<int>& q_tok, cudaStream_t stream);
  template <class View>
  void launch_kv(const View& kv, std::uint64_t seed, cudaStream_t stream) const;
  void launch_q(half_bits* q, std::uint64_t seed, cudaStream_t stream) const;

 private:
  struct Impl;
  Impl* p_;
};

// Benchmark helpers.
// Reads `bytes` from `src` with the widest coalesced loads and no other work: the
// achievable read bandwidth that attention is compared against.
void read_only_kernel(const void* src, std::size_t bytes, float* sink, cudaStream_t stream);
void empty_kernel(cudaStream_t stream);  // launch-overhead floor

// Theoretical occupancy per warp slot, from the compiled kernel's registers and shared memory.
struct OccupancyInfo {
  int threads_per_block, registers, shared_bytes;
  int max_blocks_per_sm, max_warps_per_sm, active_warps_per_sm;
};
// One entry per kernel the variant launches, named as in the occupancy CSV.
std::vector<std::pair<std::string, OccupancyInfo>> occupancy(KernelKind kind, bool paged);

void cuda_check(cudaError_t e, const char* what, const char* file, int line);
#define CPA_CUDA(call) ::cpa::cuda_check((call), #call, __FILE__, __LINE__)

}  // namespace cpa
