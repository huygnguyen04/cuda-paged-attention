// Runs each scheduler step on the GPU with the paged layout: upload the step's tables, write
// the new KV and Q, then run attention for the whole batch. All memory is allocated in the
// constructor.
#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>

#include "executor.h"
#include "gpu_attention.h"
#include "kvgen.h"

namespace cpa {
namespace {

KernelKind parse_kernel(const std::string& name) {
  if (name == "basic") return KernelKind::Basic;
  if (name == "opt") return KernelKind::Opt;
  if (name == "splitk") return KernelKind::SplitK;
  throw std::invalid_argument("unknown kernel '" + name + "', expected basic, opt or splitk");
}

template <class T>
struct DeviceArray {
  T* ptr = nullptr;
  ~DeviceArray() { cudaFree(ptr); }
  void alloc(std::size_t n) {
    CPA_CUDA(cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T)));
  }
};

template <class T>
struct PinnedArray {
  T* ptr = nullptr;
  ~PinnedArray() { cudaFreeHost(ptr); }
  void alloc(std::size_t n) {
    CPA_CUDA(cudaMallocHost(reinterpret_cast<void**>(&ptr), n * sizeof(T)));
  }
};

struct Event {
  cudaEvent_t e = nullptr;
  Event() { CPA_CUDA(cudaEventCreate(&e)); }
  ~Event() { cudaEventDestroy(e); }
};

double elapsed_us(const Event& start, const Event& stop) {
  float ms = 0.0f;
  CPA_CUDA(cudaEventElapsedTime(&ms, start.e, stop.e));
  return 1000.0 * ms;
}

// Scratch that AttnPlan allocates (see gpu_attention.cu), for the memory check only.
std::size_t attn_scratch_bytes(KernelKind kind, int heads, int slots, int tokens, int chunk) {
  if (kind == KernelKind::Basic) return std::size_t(tokens) * heads * sizeof(float);
  if (kind == KernelKind::SplitK)
    return std::size_t(tokens / chunk + slots) * heads * (2 + kHeadDim) * sizeof(float);
  return 0;
}

class GpuExecutor : public Executor {
 public:
  explicit GpuExecutor(const GpuExecutorConfig& cfg);
  StepTiming run(const StepPlan& plan) override;
  std::string describe() const override;
  std::string device_name() const override;
  const float* last_outputs() const override { return cfg_.checksum ? out_host_.ptr : nullptr; }
  std::uint64_t output_checksum() const override { return checksum_; }

 private:
  void add_to_checksum(const StepPlan& plan);
  void warm_up();

  const GpuExecutorConfig cfg_;
  const KernelKind kind_;
  const std::size_t slot_elems_;  // elements of Q, and of the output, per slot
  const cudaStream_t stream_ = nullptr;  // the default stream; nothing else uses the GPU

  DeviceArray<half_bits> pool_, q_;
  DeviceArray<float> out_;
  DeviceArray<int> table_, table_off_, lens_;
  PinnedArray<int> table_host_, table_off_host_, lens_host_;
  PinnedArray<float> out_host_;  // allocated only when cfg_.checksum is set
  std::vector<int> q_key_, q_tok_;
  std::unique_ptr<GenPlan> gen_;
  std::unique_ptr<AttnPlan> attn_;
  Event gen_start_, gen_stop_, attn_start_, attn_stop_;
  std::uint64_t checksum_ = 0;
};

GpuExecutor::GpuExecutor(const GpuExecutorConfig& cfg)
    : cfg_(cfg), kind_(parse_kernel(cfg.kernel)), slot_elems_(std::size_t(cfg.heads) * kHeadDim) {
  if (cfg.pool_pages < 1 || cfg.heads < 1 || cfg.max_running < 1 || cfg.max_context < 1)
    throw std::invalid_argument(
        "GPU executor: pool_pages, heads, max_running and max_context must all be at least 1");
  if (kind_ == KernelKind::SplitK && (cfg.chunk_tokens < 64 || cfg.chunk_tokens % 64 != 0))
    throw std::invalid_argument("GPU executor: chunk length must be a positive multiple of 64");

  // A batch holds no more tokens than the pool, and no more than max_running full contexts.
  const std::size_t slots = cfg.max_running;
  const int max_tokens = int(std::min(std::size_t(cfg.pool_pages) * kPageTokens,
                                      slots * cfg.max_context));

  const std::size_t need =
      cfg.pool_pages * page_bytes(cfg.heads) +
      slots * slot_elems_ * (sizeof(half_bits) + sizeof(float)) +
      attn_scratch_bytes(kind_, cfg.heads, cfg.max_running, max_tokens, cfg.chunk_tokens) +
      (std::size_t(64) << 20);  // more than enough for all the small tables
  std::size_t free_bytes = 0, total_bytes = 0;
  CPA_CUDA(cudaMemGetInfo(&free_bytes, &total_bytes));
  if (need > free_bytes)
    throw std::runtime_error("GPU executor: a pool of " + std::to_string(cfg.pool_pages) +
                             " pages plus buffers needs " + std::to_string(need >> 20) +
                             " MiB of GPU memory, but only " + std::to_string(free_bytes >> 20) +
                             " MiB of " + std::to_string(total_bytes >> 20) + " MiB are free");

  pool_.alloc(cfg.pool_pages * page_elems(cfg.heads));
  q_.alloc(slots * slot_elems_);
  out_.alloc(slots * slot_elems_);
  table_.alloc(cfg.pool_pages);  // enough, because running requests never share a page
  table_off_.alloc(slots);
  lens_.alloc(slots);
  table_host_.alloc(cfg.pool_pages);
  table_off_host_.alloc(slots);
  lens_host_.alloc(slots);
  if (cfg.checksum) out_host_.alloc(slots * slot_elems_);
  // At most two ranges per slot: tokens written on admission, and this step's new token.
  gen_ = std::make_unique<GenPlan>(cfg.heads, 2 * cfg.max_running, cfg.max_running);
  attn_ = std::make_unique<AttnPlan>(kind_, cfg.heads, cfg.max_running, max_tokens,
                                     cfg.chunk_tokens);
  warm_up();
}

// One throwaway one-token step, so that one-time costs (module loading, first launches, JIT
// compilation on GPUs without native code) are not charged to the first real step. Page 0 is
// rewritten before any real request reads it, because every token a request attends over is
// generated when it is admitted or appended.
void GpuExecutor::warm_up() {
  const std::vector<int> page = {0};
  StepPlan p;
  p.batch.push_back({0, -1, 1, &page});
  p.gen.push_back({0, -1, 0, 1});
  run(p);
  checksum_ = 0;
}

StepTiming GpuExecutor::run(const StepPlan& plan) {
  const auto t0 = std::chrono::steady_clock::now();
  const int n = int(plan.batch.size());
  if (n < 1 || n > cfg_.max_running)
    throw std::logic_error("GPU executor: step " + std::to_string(plan.step) + " has " +
                           std::to_string(n) + " running requests, expected 1 to " +
                           std::to_string(cfg_.max_running));

  q_key_.resize(n);
  q_tok_.resize(n);
  int entries = 0;
  for (int slot = 0; slot < n; ++slot) {
    const RunningEntry& r = plan.batch[slot];
    const int npages = int(r.pages->size());
    if (r.attend_len > cfg_.max_context || npages != pages_for(r.attend_len) ||
        entries + npages > cfg_.pool_pages)
      throw std::logic_error("GPU executor: request " + std::to_string(r.id) + " attends over " +
                             std::to_string(r.attend_len) + " tokens with " +
                             std::to_string(npages) + " pages (max context " +
                             std::to_string(cfg_.max_context) + ", pool " +
                             std::to_string(cfg_.pool_pages) + " pages)");
    table_off_host_.ptr[slot] = entries;
    std::copy(r.pages->begin(), r.pages->end(), table_host_.ptr + entries);
    entries += npages;
    lens_host_.ptr[slot] = r.attend_len;
    q_key_[slot] = r.id;
    q_tok_[slot] = r.attend_len;  // the query that attends over n tokens has token index n
  }

  const auto upload = [&](int* dst, const int* src, int count) {
    CPA_CUDA(cudaMemcpyAsync(dst, src, count * sizeof(int), cudaMemcpyHostToDevice, stream_));
  };
  upload(table_.ptr, table_host_.ptr, entries);
  upload(table_off_.ptr, table_off_host_.ptr, n);
  upload(lens_.ptr, lens_host_.ptr, n);
  gen_->update(plan.gen, q_key_, q_tok_, stream_);
  attn_->update(lens_host_.ptr, n, stream_);
  CPA_CUDA(cudaStreamSynchronize(stream_));
  StepTiming t;
  t.upload_us =
      std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();

  const PagedView kv{pool_.ptr, table_.ptr, table_off_.ptr, cfg_.heads};
  const GpuBatch batch{n, cfg_.heads, lens_.ptr, q_.ptr, out_.ptr};
  CPA_CUDA(cudaEventRecord(gen_start_.e, stream_));
  gen_->launch_kv(kv, cfg_.data_seed, stream_);
  gen_->launch_q(q_.ptr, cfg_.data_seed, stream_);
  CPA_CUDA(cudaEventRecord(gen_stop_.e, stream_));
  CPA_CUDA(cudaEventRecord(attn_start_.e, stream_));
  attn_->launch(kv, batch, stream_);
  CPA_CUDA(cudaEventRecord(attn_stop_.e, stream_));
  CPA_CUDA(cudaStreamSynchronize(stream_));
  t.gen_us = elapsed_us(gen_start_, gen_stop_);
  t.attn_us = elapsed_us(attn_start_, attn_stop_);

  if (cfg_.checksum) {
    const auto c0 = std::chrono::steady_clock::now();
    add_to_checksum(plan);
    t.checksum_us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - c0).count();
  }
  return t;
}

// Hash each batch entry on its own and add the hashes, so the batch order does not matter.
void GpuExecutor::add_to_checksum(const StepPlan& plan) {
  const std::size_t n = plan.batch.size();
  CPA_CUDA(cudaMemcpy(out_host_.ptr, out_.ptr, n * slot_elems_ * sizeof(float),
                      cudaMemcpyDeviceToHost));
  for (std::size_t slot = 0; slot < n; ++slot) {
    const RunningEntry& r = plan.batch[slot];
    const float* out = out_host_.ptr + slot * slot_elems_;
    std::uint64_t h = mix64(std::uint64_t(std::uint32_t(r.id)) << 32 | std::uint32_t(r.attend_len));
    for (std::size_t i = 0; i < slot_elems_; ++i) {
      std::uint32_t bits;
      std::memcpy(&bits, &out[i], sizeof(bits));
      h = mix64(h + 0x9e3779b97f4a7c15ull + bits);
    }
    checksum_ += h;
  }
}

std::string GpuExecutor::device_name() const {
  int device = 0;
  cudaDeviceProp prop;
  CPA_CUDA(cudaGetDevice(&device));
  CPA_CUDA(cudaGetDeviceProperties(&prop, device));
  return prop.name;
}

std::string GpuExecutor::describe() const {
  std::string s = "GPU executor on " + device_name() + ", kernel " + cfg_.kernel;
  if (kind_ == KernelKind::SplitK) s += " (chunk " + std::to_string(cfg_.chunk_tokens) + ")";
  const std::size_t pool_mib = (cfg_.pool_pages * page_bytes(cfg_.heads)) >> 20;
  return s + ", " + std::to_string(cfg_.heads) + " heads, pool of " +
         std::to_string(cfg_.pool_pages) + " pages (" + std::to_string(pool_mib) + " MiB)";
}

}  // namespace

std::unique_ptr<Executor> make_gpu_executor(const GpuExecutorConfig& cfg) {
  return std::make_unique<GpuExecutor>(cfg);
}

}  // namespace cpa
