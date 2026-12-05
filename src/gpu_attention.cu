// CUDA attention kernels. See docs/DESIGN.md section 3 for what each variant is.
//
// Every kernel that touches K or V is a template over the View (ContigView or PagedView).
// The only difference between the layouts is run_ptr(), called once per 16-token run.
#include "gpu_attention.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <stdexcept>

namespace cpa {

void cuda_check(cudaError_t e, const char* what, const char* file, int line) {
  if (e == cudaSuccess) return;
  throw std::runtime_error(std::string(file) + ":" + std::to_string(line) + ": " + what + ": " +
                           cudaGetErrorString(e));
}

constexpr int kBlockThreads = 128;  // every attention kernel uses 4 warps
constexpr int kWarpSize = 32;
constexpr int kWarps = kBlockThreads / kWarpSize;

__device__ __forceinline__ float load_half(const half_bits* p) {
  return __half2float(*reinterpret_cast<const __half*>(p));
}

// ---------------------------------------------------------------------------------------
// Basic: three kernels, one block per (slot, head), scores and weights in global scratch.
// ---------------------------------------------------------------------------------------

// Scores of one (slot, head). tok_off[slot] is the number of tokens in all earlier slots.
__device__ __forceinline__ float* score_row(float* scores, const int* tok_off, const GpuBatch& b,
                                            int slot, int head) {
  return scores + std::size_t(tok_off[slot]) * b.heads + std::size_t(head) * b.lens[slot];
}

// Thread t computes the whole dot product of tokens t, t + 128, t + 256, ...
template <class View, bool kDots>
__global__ void basic_scores(View kv, GpuBatch b, float* scores, const int* tok_off, float* dots,
                             int stride) {
  const int slot = blockIdx.x / b.heads, head = blockIdx.x % b.heads;
  const std::size_t row = std::size_t(slot) * b.heads + head;
  const int n = b.lens[slot];
  const half_bits* q = b.q + row * kHeadDim;
  float* score = score_row(scores, tok_off, b, slot, head);

  for (int i = threadIdx.x; i < n; i += kBlockThreads) {
    const half_bits* k =
        kv.run_ptr(slot, kK, head, i / kPageTokens) + (i % kPageTokens) * kHeadDim;
    float dot = 0.0f;
    for (int d = 0; d < kHeadDim; ++d) dot += load_half(q + d) * load_half(k + d);
    score[i] = dot * kScoreScale;
    if constexpr (kDots) dots[row * stride + i] = dot;
  }
}

struct MaxOp {
  __device__ float operator()(float a, float b) const { return fmaxf(a, b); }
};
struct AddOp {
  __device__ float operator()(float a, float b) const { return a + b; }
};

// Combine one value per thread with a binary tree in shared memory. All threads get the result.
template <class Op>
__device__ float block_reduce(float* buf, float x, Op op) {
  const int t = threadIdx.x;
  buf[t] = x;
  __syncthreads();
  for (int half = kBlockThreads / 2; half > 0; half /= 2) {
    if (t < half) buf[t] = op(buf[t], buf[t + half]);
    __syncthreads();
  }
  const float result = buf[0];
  __syncthreads();  // everyone has read buf[0] before the next reduction overwrites it
  return result;
}

// Replace scores by softmax weights.
__global__ void basic_softmax(GpuBatch b, float* scores, const int* tok_off) {
  __shared__ float buf[kBlockThreads];
  const int slot = blockIdx.x / b.heads, head = blockIdx.x % b.heads;
  const int n = b.lens[slot];
  float* score = score_row(scores, tok_off, b, slot, head);

  float m = -FLT_MAX;
  for (int i = threadIdx.x; i < n; i += kBlockThreads) m = fmaxf(m, score[i]);
  m = block_reduce(buf, m, MaxOp());

  float sum = 0.0f;
  for (int i = threadIdx.x; i < n; i += kBlockThreads) {
    const float w = expf(score[i] - m);
    score[i] = w;
    sum += w;
  }
  sum = block_reduce(buf, sum, AddOp());
  for (int i = threadIdx.x; i < n; i += kBlockThreads) score[i] /= sum;
}

// Thread d computes output dimension d, so the 128 threads read one row of V together.
template <class View>
__global__ void basic_values(View kv, GpuBatch b, float* weights, const int* tok_off) {
  const int slot = blockIdx.x / b.heads, head = blockIdx.x % b.heads;
  const std::size_t row = std::size_t(slot) * b.heads + head;
  const int d = threadIdx.x;
  const int n = b.lens[slot];
  const float* w = score_row(weights, tok_off, b, slot, head);

  float out = 0.0f;
  for (int r = 0; r < pages_for(n); ++r) {
    const half_bits* v = kv.run_ptr(slot, kV, head, r);
    const int first = r * kPageTokens;
    const int count = min(kPageTokens, n - first);
    for (int i = 0; i < count; ++i) out += w[first + i] * load_half(v + i * kHeadDim + d);
  }
  b.out[row * kHeadDim + d] = out;
}

// ---------------------------------------------------------------------------------------
// Opt and SplitK: online softmax over one chunk of a sequence. For Opt the chunk is the
// whole sequence. SplitK writes partial results that combine_kernel merges.
// ---------------------------------------------------------------------------------------

struct Chunk {
  int slot, first_page, ntokens;
};

// Unnormalised results (m, s, o[128]) of all split-K chunks. The chunks of one (slot, head)
// are neighbours here, whatever the order of the chunk table.
struct Partials {
  float* m;
  float* s;
  float* o;        // [partial][128]
  const int* off;  // [nslots + 1], off[slot] = number of chunks in all earlier slots
  int chunk_pages;
  __device__ std::size_t first(int slot, int head, int heads) const {
    return std::size_t(off[slot]) * heads + std::size_t(head) * (off[slot + 1] - off[slot]);
  }
};

// Merge n partials under their common maximum, for output dimension d.
__device__ __forceinline__ void merge_partials(const float* m, const float* s, const float* o,
                                               int n, int d, float& m_out, float& s_out,
                                               float& o_out) {
  m_out = -FLT_MAX;
  for (int i = 0; i < n; ++i) m_out = fmaxf(m_out, m[i]);
  s_out = 0.0f;
  o_out = 0.0f;
  for (int i = 0; i < n; ++i) {
    const float scale = expf(m[i] - m_out);  // 0 for a partial that saw no tokens
    s_out += scale * s[i];
    o_out += scale * o[i * kHeadDim + d];
  }
}

// Read 8 consecutive FP16 values with one 16-byte access and widen them to FP32.
__device__ __forceinline__ void load8(const half_bits* p, float x[8]) {
  const uint4 bits = *reinterpret_cast<const uint4*>(p);
  const __half2* h = reinterpret_cast<const __half2*>(&bits);
  for (int i = 0; i < 4; ++i) {
    x[2 * i] = __low2float(h[i]);
    x[2 * i + 1] = __high2float(h[i]);
  }
}

__device__ __forceinline__ float shuffle_xor(float x, int mask) {
  return __shfl_xor_sync(0xffffffffu, x, mask);
}

// How the threads divide the work: warp w owns runs w, w + 4, w + 8, ... of the chunk. Inside
// a run a warp reads two tokens at a time. Lanes 0-15 cover the even token, 8 dims each, and
// lanes 16-31 the odd one, so lane L reads the 16 bytes at offset 16 * L from the start of
// the pair and one warp-wide load is 512 contiguous bytes.
template <class View, bool kPartial, bool kDots>
__global__ void chunk_kernel(View kv, GpuBatch b, const Chunk* chunks, Partials parts, float* dots,
                             int stride) {
  __shared__ float sh_q[kHeadDim];
  __shared__ float sh_m[kWarps], sh_s[kWarps], sh_o[kWarps * kHeadDim];

  const Chunk c = chunks[blockIdx.x / b.heads];
  const int head = blockIdx.x % b.heads;
  const std::size_t row = std::size_t(c.slot) * b.heads + head;
  const int warp = threadIdx.x / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;
  const int first_dim = (lane % 16) * 8;
  const int odd = lane / 16;

  // Convert Q once. A lane needs the same 8 dims of it for every token.
  sh_q[threadIdx.x] = load_half(b.q + row * kHeadDim + threadIdx.x);
  __syncthreads();
  float q[8];
  for (int e = 0; e < 8; ++e) q[e] = sh_q[first_dim + e];

  // Online softmax state. s and o cover only this lane's (even or odd) tokens.
  float m = -FLT_MAX, s = 0.0f;
  float o[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  for (int r = warp; r * kPageTokens < c.ntokens; r += kWarps) {
    const int page = c.first_page + r;
    const int present = min(kPageTokens, c.ntokens - r * kPageTokens);  // tokens in this run
    float score[kPageTokens / 2], x[8];

    // K pass: the scores of this run. (2 * j < present) is the same in all 32 lanes, so every
    // lane takes part in the shuffles. The odd token of the last pair may be padding. Its
    // score may be NaN, and the select keeps it out of the maximum.
    const half_bits* k = kv.run_ptr(c.slot, kK, head, page) + lane * 8;
    float run_max = -FLT_MAX;
#pragma unroll
    for (int j = 0; j < kPageTokens / 2; ++j) {
      score[j] = 0.0f;
      if (2 * j < present) {
        load8(k + 2 * j * kHeadDim, x);
        float dot = 0.0f;
        for (int e = 0; e < 8; ++e) dot += q[e] * x[e];
        for (int mask = 1; mask < 16; mask *= 2) dot += shuffle_xor(dot, mask);
        score[j] = dot * kScoreScale;
        const bool valid = 2 * j + odd < present;
        run_max = valid ? fmaxf(run_max, score[j]) : run_max;
        if constexpr (kDots) {
          if (valid && first_dim == 0) dots[row * stride + page * kPageTokens + 2 * j + odd] = dot;
        }
      }
    }

    // Raise the running maximum and rescale what was summed under the old one.
    const float new_m = fmaxf(m, fmaxf(run_max, shuffle_xor(run_max, 16)));
    const float scale = expf(m - new_m);
    m = new_m;
    s *= scale;
    for (int e = 0; e < 8; ++e) o[e] *= scale;

    // V pass. Padding is not even read.
    const half_bits* v = kv.run_ptr(c.slot, kV, head, page) + lane * 8;
#pragma unroll
    for (int j = 0; j < kPageTokens / 2; ++j) {
      if (2 * j + odd < present) {
        load8(v + 2 * j * kHeadDim, x);
        const float w = expf(score[j] - m);
        s += w;
        for (int e = 0; e < 8; ++e) o[e] += w * x[e];
      }
    }
  }

  // Add the even and odd halves, then merge the four warps through shared memory.
  s += shuffle_xor(s, 16);
  for (int e = 0; e < 8; ++e) o[e] += shuffle_xor(o[e], 16);
  if (lane == 0) {
    sh_m[warp] = m;
    sh_s[warp] = s;
  }
  if (lane < 16) {
    for (int e = 0; e < 8; ++e) sh_o[warp * kHeadDim + first_dim + e] = o[e];
  }
  __syncthreads();

  const int d = threadIdx.x;
  float m_all, s_all, o_all;
  merge_partials(sh_m, sh_s, sh_o, kWarps, d, m_all, s_all, o_all);
  if constexpr (kPartial) {
    const std::size_t i = parts.first(c.slot, head, b.heads) + c.first_page / parts.chunk_pages;
    parts.o[i * kHeadDim + d] = o_all;
    if (d == 0) {
      parts.m[i] = m_all;
      parts.s[i] = s_all;
    }
  } else {
    b.out[row * kHeadDim + d] = o_all / s_all;
  }
}

// Merge all chunks of one (slot, head) per block, one thread per output dimension.
__global__ void combine_kernel(GpuBatch b, Partials parts) {
  const int slot = blockIdx.x / b.heads, head = blockIdx.x % b.heads;
  const int d = threadIdx.x;
  const std::size_t i = parts.first(slot, head, b.heads);
  const int n = parts.off[slot + 1] - parts.off[slot];
  float m, s, o;
  merge_partials(parts.m + i, parts.s + i, parts.o + i * kHeadDim, n, d, m, s, o);
  b.out[(std::size_t(slot) * b.heads + head) * kHeadDim + d] = o / s;
}

// ---------------------------------------------------------------------------------------
// AttnPlan
// ---------------------------------------------------------------------------------------

namespace {

int checked_chunk_tokens(KernelKind kind, int chunk_tokens) {
  if (kind == KernelKind::SplitK && (chunk_tokens <= 0 || chunk_tokens % 64 != 0))
    throw std::invalid_argument("AttnPlan: chunk length must be a positive multiple of 64, got " +
                                std::to_string(chunk_tokens));
  return chunk_tokens;
}

int max_chunks(KernelKind kind, int max_slots, int max_total_tokens, int chunk_tokens) {
  // A slot adds at most one chunk that is not full.
  return kind == KernelKind::SplitK ? max_total_tokens / chunk_tokens + max_slots : max_slots;
}

}  // namespace

struct AttnPlan::Impl {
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

  const KernelKind kind;
  const int heads, max_slots, max_total_tokens, chunk_tokens;
  Upload<Chunk> chunks;      // Opt and SplitK
  Upload<int> off;           // tokens (Basic) or chunks (Opt, SplitK) in all earlier slots
  float* scratch = nullptr;  // Basic: scores. SplitK: all m, then all s, then all o
  Partials parts{};
  int nslots = 0, nchunks = 0;

  Impl(KernelKind kind_, int heads_, int max_slots_, int max_total_tokens_, int chunk_tokens_)
      : kind(kind_), heads(heads_), max_slots(max_slots_), max_total_tokens(max_total_tokens_),
        chunk_tokens(checked_chunk_tokens(kind_, chunk_tokens_)),
        chunks(max_chunks(kind_, max_slots_, max_total_tokens_, chunk_tokens_)),
        off(max_slots_ + 1) {
    const std::size_t nparts =
        std::size_t(max_chunks(kind, max_slots, max_total_tokens, chunk_tokens)) * heads;
    std::size_t floats = 0;
    if (kind == KernelKind::Basic) floats = std::size_t(max_total_tokens) * heads;
    if (kind == KernelKind::SplitK) floats = nparts * (2 + kHeadDim);
    if (floats > 0)
      CPA_CUDA(cudaMalloc(reinterpret_cast<void**>(&scratch), floats * sizeof(float)));
    if (kind == KernelKind::SplitK)
      parts = {scratch, scratch + nparts, scratch + 2 * nparts, off.dev,
               chunk_tokens / kPageTokens};
  }
  ~Impl() { cudaFree(scratch); }

  void update(const int* lens, int n, cudaStream_t stream);

  template <bool kDots, class View>
  void enqueue(const View& kv, const GpuBatch& b, float* dots, int stride,
               cudaStream_t stream) const;
};

void AttnPlan::Impl::update(const int* lens, int n, cudaStream_t stream) {
  if (n < 1 || n > max_slots)
    throw std::invalid_argument("AttnPlan::update: " + std::to_string(n) +
                                " slots, but the plan was made for 1 to " +
                                std::to_string(max_slots));
  nslots = n;
  nchunks = 0;
  long long total = 0;
  for (int slot = 0; slot < n; ++slot) {
    if (lens[slot] < 1)
      throw std::invalid_argument("AttnPlan::update: slot " + std::to_string(slot) +
                                  " has no tokens");
    if (total + lens[slot] > max_total_tokens)
      throw std::invalid_argument("AttnPlan::update: the batch has more than the " +
                                  std::to_string(max_total_tokens) +
                                  " tokens the plan was made for");
    off.host[slot] = kind == KernelKind::Basic ? int(total) : nchunks;
    total += lens[slot];
    if (kind == KernelKind::Basic) continue;
    const int step = kind == KernelKind::SplitK ? chunk_tokens : lens[slot];
    for (int first = 0; first < lens[slot]; first += step)
      chunks.host[nchunks++] = {slot, first / kPageTokens, std::min(step, lens[slot] - first)};
  }
  off.host[n] = kind == KernelKind::Basic ? int(total) : nchunks;
  off.copy(n + 1, stream);

  if (kind != KernelKind::Basic) {
    // Blocks start roughly in table order, so long chunks go first and short ones fill the
    // gaps at the end. Among equal chunks, those of longer sequences go first.
    std::stable_sort(chunks.host, chunks.host + nchunks, [&](const Chunk& a, const Chunk& b) {
      if (a.ntokens != b.ntokens) return a.ntokens > b.ntokens;
      return lens[a.slot] > lens[b.slot];
    });
    chunks.copy(nchunks, stream);
  }
}

template <bool kDots, class View>
void AttnPlan::Impl::enqueue(const View& kv, const GpuBatch& b, float* dots, int stride,
                             cudaStream_t stream) const {
  if (b.nslots != nslots || b.heads != heads || kv.heads != heads)
    throw std::invalid_argument("AttnPlan::launch: batch does not match the last update()");
  if (kind == KernelKind::Basic) {
    basic_scores<View, kDots><<<nslots * heads, kBlockThreads, 0, stream>>>(
        kv, b, scratch, off.dev, dots, stride);
    CPA_CUDA(cudaGetLastError());
    basic_softmax<<<nslots * heads, kBlockThreads, 0, stream>>>(b, scratch, off.dev);
    CPA_CUDA(cudaGetLastError());
    basic_values<View><<<nslots * heads, kBlockThreads, 0, stream>>>(kv, b, scratch, off.dev);
  } else if (kind == KernelKind::Opt) {
    chunk_kernel<View, false, kDots><<<nchunks * heads, kBlockThreads, 0, stream>>>(
        kv, b, chunks.dev, parts, dots, stride);
  } else {
    chunk_kernel<View, true, kDots><<<nchunks * heads, kBlockThreads, 0, stream>>>(
        kv, b, chunks.dev, parts, dots, stride);
    CPA_CUDA(cudaGetLastError());
    combine_kernel<<<nslots * heads, kBlockThreads, 0, stream>>>(b, parts);
  }
  CPA_CUDA(cudaGetLastError());
}

AttnPlan::AttnPlan(KernelKind kind, int heads, int max_slots, int max_total_tokens,
                   int chunk_tokens)
    : p_(new Impl(kind, heads, max_slots, max_total_tokens, chunk_tokens)) {}
AttnPlan::~AttnPlan() { delete p_; }

void AttnPlan::update(const int* lens_host, int nslots, cudaStream_t stream) {
  p_->update(lens_host, nslots, stream);
}

template <class View>
void AttnPlan::launch(const View& kv, const GpuBatch& b, cudaStream_t stream) const {
  p_->enqueue<false>(kv, b, nullptr, 0, stream);
}

template <class View>
void AttnPlan::launch_with_dots(const View& kv, const GpuBatch& b, float* dots, int stride,
                                cudaStream_t stream) const {
  p_->enqueue<true>(kv, b, dots, stride, stream);
}

template void AttnPlan::launch(const ContigView&, const GpuBatch&, cudaStream_t) const;
template void AttnPlan::launch(const PagedView&, const GpuBatch&, cudaStream_t) const;
template void AttnPlan::launch_with_dots(const ContigView&, const GpuBatch&, float*, int,
                                         cudaStream_t) const;
template void AttnPlan::launch_with_dots(const PagedView&, const GpuBatch&, float*, int,
                                         cudaStream_t) const;

KernelKind AttnPlan::kind() const { return p_->kind; }
int AttnPlan::kernels() const {
  return p_->kind == KernelKind::Basic ? 3 : p_->kind == KernelKind::Opt ? 1 : 2;
}
int AttnPlan::blocks() const {
  return (p_->kind == KernelKind::Basic ? p_->nslots : p_->nchunks) * p_->heads;
}
int AttnPlan::threads_per_block() const { return kBlockThreads; }

// ---------------------------------------------------------------------------------------
// Benchmark helpers
// ---------------------------------------------------------------------------------------

constexpr std::size_t kReadBlockLoads = 64 * 1024 / sizeof(uint4);  // 64 KiB per block

// The running sum keeps the compiler from removing the loads. It is stored only if it hits
// one particular value, so the kernel practically never writes.
__global__ void read_kernel(const uint4* src, std::size_t n, float* sink) {
  const std::size_t first = blockIdx.x * kReadBlockLoads;
  const std::size_t end = min(first + kReadBlockLoads, n);
  unsigned acc = 0;
  for (std::size_t i = first + threadIdx.x; i < end; i += kBlockThreads) {
    const uint4 x = src[i];
    acc += x.x ^ x.y ^ x.z ^ x.w;
  }
  if (acc == 0x9e3779b9u) *sink = 1.0f;
}

void read_only_kernel(const void* src, std::size_t bytes, float* sink, cudaStream_t stream) {
  if (bytes == 0 || bytes % sizeof(uint4) != 0)
    throw std::invalid_argument("read_only_kernel: bytes must be a positive multiple of 16, got " +
                                std::to_string(bytes));
  const std::size_t n = bytes / sizeof(uint4);
  const int blocks = int((n + kReadBlockLoads - 1) / kReadBlockLoads);
  read_kernel<<<blocks, kBlockThreads, 0, stream>>>(static_cast<const uint4*>(src), n, sink);
  CPA_CUDA(cudaGetLastError());
}

__global__ void nothing_kernel() {}

void empty_kernel(cudaStream_t stream) {
  nothing_kernel<<<1, 1, 0, stream>>>();
  CPA_CUDA(cudaGetLastError());
}

template <class Kernel>
static OccupancyInfo kernel_occupancy(Kernel* kernel) {
  cudaFuncAttributes attr;
  CPA_CUDA(cudaFuncGetAttributes(&attr, kernel));
  int blocks = 0;
  CPA_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, kBlockThreads, 0));
  int device = 0;
  cudaDeviceProp prop;
  CPA_CUDA(cudaGetDevice(&device));
  CPA_CUDA(cudaGetDeviceProperties(&prop, device));

  OccupancyInfo info;
  info.threads_per_block = kBlockThreads;
  info.registers = attr.numRegs;
  info.shared_bytes = int(attr.sharedSizeBytes);
  info.max_blocks_per_sm = blocks;
  info.max_warps_per_sm = prop.maxThreadsPerMultiProcessor / prop.warpSize;
  info.active_warps_per_sm = blocks * (kBlockThreads / prop.warpSize);
  return info;
}

template <class View>
static std::vector<std::pair<std::string, OccupancyInfo>> view_occupancy(KernelKind kind) {
  if (kind == KernelKind::Basic)
    return {{"basic_scores", kernel_occupancy(basic_scores<View, false>)},
            {"basic_softmax", kernel_occupancy(basic_softmax)},
            {"basic_values", kernel_occupancy(basic_values<View>)}};
  if (kind == KernelKind::Opt)
    return {{"opt_chunk", kernel_occupancy(chunk_kernel<View, false, false>)}};
  return {{"splitk_chunk", kernel_occupancy(chunk_kernel<View, true, false>)},
          {"splitk_combine", kernel_occupancy(combine_kernel)}};
}

std::vector<std::pair<std::string, OccupancyInfo>> occupancy(KernelKind kind, bool paged) {
  return paged ? view_occupancy<PagedView>(kind) : view_occupancy<ContigView>(kind);
}

}  // namespace cpa
