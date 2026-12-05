// GPU attention benchmarks. Protocol: docs/DESIGN.md section 5.
//
// The rule behind every timing loop here: each timed sample launches over M different batches
// that together are at least 8 times the L2 cache, and nothing but kernel launches happens
// between the start and stop events.
#include <cuda_runtime.h>

#include <cmath>
#include <memory>

#include "bench_util.h"
#include "gpu_attention.h"
#include "kvgen.h"
#include "page_allocator.h"
#include "trace.h"

using namespace cpa;
using namespace cpa_bench;

namespace {

const char* kUsage =
    "bench_gpu --mode latency|layout|splitk|mixed|floor|upload|occupancy|all --csv F [--occupancy-csv F]\n"
    "          [--heads 32] [--batches 1,8,32,64] [--ctx 128,256,512,1024,2048] [--chunks 64,128,256,512]\n"
    "          [--trace F] [--reps 20] [--seed S] [--l2-mib N] [--peak-gbps X] [--quick]\n"
    "  latency    kernels on the contiguous and the ordered paged layout\n"
    "  layout     contiguous, paged ordered and paged shuffled, next to a read-only kernel\n"
    "  splitk     split-K chunk sizes against one block per head\n"
    "  mixed      the same variants on sequence lengths drawn from --trace\n"
    "  floor      an empty kernel        upload     one block-table copy\n"
    "  occupancy  theoretical occupancy, written to --occupancy-csv\n"
    "  --quick    few sizes and repetitions, to check that the program works\n";

constexpr int kDefaultChunk = 128;
constexpr int kFloorLaunches = 200;
constexpr int kUploadTables = 64;
constexpr std::size_t kMinPoolBytes = std::size_t(4) << 30;
// Device memory left alone when sizing the page pools, for the scratch buffers of the plans.
constexpr std::size_t kReserveBytes = std::size_t(1) << 30;

struct Settings {
  int heads, reps;
  std::vector<int> batches, ctxs, chunks;
  std::uint64_t seed, l2_bytes;
};

// A configuration that does not fit in device memory. The caller reports it and moves on.
struct OutOfMemory : std::runtime_error {
  using std::runtime_error::runtime_error;
};

double mib(std::size_t bytes) { return double(bytes) / (1 << 20); }

template <class T>
class DeviceArray {
 public:
  DeviceArray() = default;
  ~DeviceArray() { cudaFree(p_); }
  DeviceArray(const DeviceArray&) = delete;
  DeviceArray& operator=(const DeviceArray&) = delete;

  void alloc(std::size_t n) {
    const cudaError_t e = cudaMalloc(&p_, n * sizeof(T));
    if (e == cudaErrorMemoryAllocation)
      throw OutOfMemory("cudaMalloc of " + std::to_string(mib(n * sizeof(T))) + " MiB failed");
    CPA_CUDA(e);
  }
  void upload(const std::vector<T>& host) {
    alloc(host.size());
    CPA_CUDA(cudaMemcpy(p_, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
  T* get() const { return p_; }

 private:
  T* p_ = nullptr;
};

// ---------------------------------------------------------------------------------------
// Data

enum class Layout { Contig, PagedOrdered, PagedShuffled };

// M distinct batches with the same sequence lengths, in every layout that a benchmark needs.
// Slot s of batch m is the global slot m * batch + s, and its request id is the same number.
class DeviceData {
 public:
  DeviceData(const Settings& cfg, const std::vector<int>& batch_lens, int launches, bool shuffled, cudaStream_t stream)
      : batch_(int(batch_lens.size())), heads_(cfg.heads), stream_(stream) {
    const int slots = batch_ * launches;
    std::vector<int> lens, caps, table_off, ids;
    std::vector<std::uint64_t> slot_off;
    std::vector<GenRange> ranges;
    std::uint64_t contig_elems = 0;
    int pages = 0;
    for (int s = 0; s < slots; ++s) {
      const int n = batch_lens[s % batch_];
      lens.push_back(n);
      ids.push_back(s);
      ranges.push_back({s, s, 0, n});
      caps.push_back(pages_for(n) * kPageTokens);
      slot_off.push_back(contig_elems);
      table_off.push_back(pages);
      contig_elems += pages_for(n) * page_elems(heads_);
      pages += pages_for(n);
    }

    out_elems_ = std::size_t(slots) * heads_ * kHeadDim;
    choose_pool_size(pages, contig_elems * sizeof(half_bits), shuffled ? 2 : 1);

    contig_.alloc(contig_elems);
    slot_off_.upload(slot_off);
    slot_cap_.upload(caps);
    lens_.upload(lens);
    table_off_.upload(table_off);
    q_.alloc(out_elems_);
    out_.alloc(out_elems_);

    GenPlan gen(heads_, slots, slots);
    gen.update(ranges, ids, lens, stream_);  // the query that attends over n tokens has token index n
    gen.launch_q(q_.get(), cfg.seed, stream_);
    gen.launch_kv(contig_view(0), cfg.seed, stream_);
    make_pool(ordered_, Placement::Ordered, lens, cfg.seed);
    gen.launch_kv(paged_view(ordered_, 0), cfg.seed, stream_);
    if (shuffled) {
      make_pool(shuffled_, Placement::Shuffled, lens, cfg.seed);
      gen.launch_kv(paged_view(shuffled_, 0), cfg.seed, stream_);
    }
    CPA_CUDA(cudaStreamSynchronize(stream_));
  }

  // Enqueue attention over batch m. Every pointer already refers to device memory.
  void launch(const AttnPlan& plan, Layout layout, int m) const {
    const int first = m * batch_;
    const std::size_t row = std::size_t(first) * heads_ * kHeadDim;
    const GpuBatch b{batch_, heads_, lens_.get() + first, q_.get() + row, out_.get() + row};
    if (layout == Layout::Contig) plan.launch(contig_view(first), b, stream_);
    else plan.launch(paged_view(layout == Layout::PagedOrdered ? ordered_ : shuffled_, first), b, stream_);
  }
  // K and V of batch m as one block of contiguous memory.
  const half_bits* contig_batch(int m, std::size_t elems_per_batch) const {
    return contig_.get() + std::size_t(m) * elems_per_batch;
  }

  std::vector<float> outputs() const {
    std::vector<float> host(out_elems_);
    CPA_CUDA(cudaMemcpy(host.data(), out_.get(), out_elems_ * sizeof(float), cudaMemcpyDeviceToHost));
    return host;
  }
  void clear_outputs() const { CPA_CUDA(cudaMemset(out_.get(), 0xff, out_elems_ * sizeof(float))); }  // NaN
  int pool_pages() const { return pool_pages_; }

 private:
  struct Pool {
    DeviceArray<half_bits> data;
    DeviceArray<int> table;
  };

  // The larger of 4 GiB and twice the data, so that shuffled pages are spread over far more
  // memory than the caches and the TLB cover. Both placements get the same size.
  void choose_pool_size(int needed, std::size_t contig_bytes, int pools) {
    const std::size_t page = page_bytes(heads_);
    const std::size_t wanted = std::max(kMinPoolBytes / page, std::size_t(2) * needed);
    const std::size_t other = contig_bytes + out_elems_ * (sizeof(half_bits) + sizeof(float)) + kReserveBytes;
    std::size_t free_bytes = 0, total_bytes = 0;
    CPA_CUDA(cudaMemGetInfo(&free_bytes, &total_bytes));
    const std::size_t fits = free_bytes > other ? (free_bytes - other) / pools / page : 0;
    if (fits < std::size_t(needed)) {
      char msg[160];
      std::snprintf(msg, sizeof msg, "needs %.0f MiB of device memory, %.0f MiB are free",
                    mib(other + pools * needed * page), mib(free_bytes));
      throw OutOfMemory(msg);
    }
    pool_pages_ = int(std::min(wanted, fits));
    if (fits < wanted) std::printf("note: page pools limited by device memory to %d of %zu pages\n", pool_pages_, wanted);
  }

  void make_pool(Pool& pool, Placement placement, const std::vector<int>& lens, std::uint64_t seed) {
    PageAllocator allocator(pool_pages_, placement, seed);
    std::vector<int> table;
    for (int n : lens)
      if (!allocator.alloc(pages_for(n), table)) throw std::logic_error("the benchmark page pool is too small");
    pool.data.alloc(std::size_t(pool_pages_) * page_elems(heads_));
    pool.table.upload(table);
  }

  ContigView contig_view(int first_slot) const {
    return {contig_.get(), slot_off_.get() + first_slot, slot_cap_.get() + first_slot, heads_};
  }
  PagedView paged_view(const Pool& pool, int first_slot) const {
    return {pool.data.get(), pool.table.get(), table_off_.get() + first_slot, heads_};
  }

  int batch_, heads_, pool_pages_ = 0;
  std::size_t out_elems_ = 0;
  cudaStream_t stream_;
  DeviceArray<half_bits> contig_, q_;
  DeviceArray<std::uint64_t> slot_off_;
  DeviceArray<int> slot_cap_, lens_, table_off_;
  DeviceArray<float> out_;
  Pool ordered_, shuffled_;
};

// ---------------------------------------------------------------------------------------
// Timing

// Something to time: the fixed part of its CSV row and how to enqueue it over batch m.
struct Contender {
  Row row;
  std::function<void(int)> launch;
};

// Kernel time and wall time of all contenders, each over `launches` batches per sample.
void measure(std::ofstream& csv, const std::vector<Contender>& contenders, int launches, int reps, cudaStream_t stream) {
  cudaEvent_t start, stop;
  CPA_CUDA(cudaEventCreate(&start));
  CPA_CUDA(cudaEventCreate(&stop));
  std::vector<std::function<double()>> kernel, wall;
  for (const Contender& c : contenders) {
    kernel.push_back([&c, launches, stream, start, stop] {
      CPA_CUDA(cudaStreamSynchronize(stream));
      CPA_CUDA(cudaEventRecord(start, stream));
      for (int m = 0; m < launches; ++m) c.launch(m);
      CPA_CUDA(cudaEventRecord(stop, stream));
      CPA_CUDA(cudaEventSynchronize(stop));
      float ms = 0.0f;
      CPA_CUDA(cudaEventElapsedTime(&ms, start, stop));
      return double(ms) * 1e3 / launches;
    });
    wall.push_back([&c, launches, stream] {
      CPA_CUDA(cudaStreamSynchronize(stream));
      const Clock::time_point t0 = Clock::now();
      for (int m = 0; m < launches; ++m) {
        c.launch(m);
        CPA_CUDA(cudaStreamSynchronize(stream));
      }
      return micros_since(t0) / launches;
    });
  }
  // Two separate loops, because synchronising after every launch would disturb the kernel times.
  const std::vector<std::vector<double>> kernel_us = run_interleaved(kernel, reps);
  const std::vector<std::vector<double>> wall_us = run_interleaved(wall, reps);
  for (std::size_t i = 0; i < contenders.size(); ++i)
    write_row(csv, contenders[i].row, kernel_us[i], quantile(wall_us[i], 0.5));
  CPA_CUDA(cudaEventDestroy(start));
  CPA_CUDA(cudaEventDestroy(stop));
}

// Run one contender over all batches and return its outputs. Benchmarks compare them across
// variants before timing, so a wrong pointer or table cannot produce a plausible number.
std::vector<float> outputs_of(const Contender& c, const DeviceData& data, int launches, cudaStream_t stream) {
  data.clear_outputs();
  for (int m = 0; m < launches; ++m) c.launch(m);
  CPA_CUDA(cudaStreamSynchronize(stream));
  return data.outputs();
}
void check_same_outputs(const std::vector<float>& want, const std::vector<float>& got, const Row& row) {
  for (std::size_t i = 0; i < want.size(); ++i)
    if (!(std::fabs(want[i] - got[i]) <= 2e-5f))  // also catches NaN
      throw std::runtime_error(row.impl + " on " + row.layout + "/" + row.placement +
                               " disagrees with the first variant, so nothing was timed");
}

// ---------------------------------------------------------------------------------------
// Attention benchmarks

struct Kernel {
  KernelKind kind;
  int chunk;  // 0 unless split-K
};
const char* impl_name(KernelKind k) {
  return k == KernelKind::Basic ? "cuda_basic" : k == KernelKind::Opt ? "cuda_opt" : "cuda_splitk";
}

// Every kernel on every layout, for one set of sequence lengths.
void run_attention(std::ofstream& csv, const Settings& cfg, const std::string& mode, const std::vector<int>& lens,
                   int ctx, const std::vector<Kernel>& kernels, const std::vector<Layout>& layouts, bool with_read,
                   cudaStream_t stream) {
  const int batch = int(lens.size());
  const std::uint64_t batch_kv = kv_bytes(lens, cfg.heads);
  const int launches = batches_for(8 * cfg.l2_bytes, batch_kv);
  const bool shuffled = std::find(layouts.begin(), layouts.end(), Layout::PagedShuffled) != layouts.end();
  try {
    const DeviceData data(cfg, lens, launches, shuffled, stream);

    Row base;
    base.mode = mode;
    base.cache = "cold";
    base.heads = cfg.heads;
    base.batch = batch;
    base.ctx = ctx;
    base.launches = launches;

    int total_tokens = 0, total_pages = 0;
    for (int n : lens) {
      total_tokens += n;
      total_pages += pages_for(n);
    }
    std::vector<std::unique_ptr<AttnPlan>> plans;
    std::vector<Contender> contenders;
    for (const Kernel& k : kernels) {
      plans.push_back(std::make_unique<AttnPlan>(k.kind, cfg.heads, batch, total_tokens, k.chunk ? k.chunk : kDefaultChunk));
      const AttnPlan* plan = plans.back().get();
      plans.back()->update(lens.data(), batch, stream);
      for (Layout layout : layouts) {
        Row row = base;
        row.impl = impl_name(k.kind);
        row.layout = layout == Layout::Contig ? "contig" : "paged";
        row.placement = layout == Layout::Contig ? "none" : layout == Layout::PagedOrdered ? "ordered" : "shuffled";
        row.chunk = k.chunk;
        row.kernels = plan->kernels();
        row.blocks = plan->blocks();
        row.pool_pages = layout == Layout::Contig ? 0 : data.pool_pages();
        row.bytes = attention_bytes(lens, cfg.heads);
        contenders.push_back({row, [&data, plan, layout](int m) { data.launch(*plan, layout, m); }});
      }
    }
    CPA_CUDA(cudaStreamSynchronize(stream));

    const std::vector<float> want = outputs_of(contenders[0], data, launches, stream);
    for (const Contender& c : contenders) check_same_outputs(want, outputs_of(c, data, launches, stream), c.row);

    DeviceArray<float> sink;
    if (with_read) {
      sink.alloc(1);
      Row row = base;
      row.impl = "cuda_read";
      row.kernels = 1;
      row.bytes = batch_kv;  // exactly what it reads
      const std::size_t stride = total_pages * page_elems(cfg.heads);
      contenders.push_back({row, [&data, &sink, stride, batch_kv, stream](int m) {
                              read_only_kernel(data.contig_batch(m, stride), batch_kv, sink.get(), stream);
                            }});
    }
    measure(csv, contenders, launches, cfg.reps, stream);
  } catch (const OutOfMemory& e) {
    std::printf("SKIPPED %s batch %d ctx %d: %s\n", mode.c_str(), batch, ctx, e.what());
  }
}

// The lengths of a running batch: a random request of the trace at a random point of its output.
std::vector<int> lengths_from_trace(const Trace& trace, int batch, std::uint64_t seed) {
  std::vector<int> lens;
  for (int s = 0; s < batch; ++s) {
    const std::uint64_t h = mix64(seed + 0x9e3779b97f4a7c15ull * std::uint64_t(s + 1));
    const Request& r = trace.requests[(h >> 32) % trace.requests.size()];
    lens.push_back(r.prompt_len + 1 + int((h & 0xffffffffu) % std::uint64_t(r.output_len)));
  }
  return lens;
}

// ---------------------------------------------------------------------------------------
// Overheads

void run_floor(std::ofstream& csv, const Settings& cfg, cudaStream_t stream) {
  Row row;
  row.mode = "floor";
  row.impl = "cuda_empty";
  row.kernels = 1;
  row.launches = kFloorLaunches;
  measure(csv, {{row, [stream](int) { empty_kernel(stream); }}}, kFloorLaunches, cfg.reps, stream);
}

// Host time from the copy of one batch's block table out of pinned memory until it has arrived.
void run_upload(std::ofstream& csv, const Settings& cfg, int batch, int ctx, cudaStream_t stream) {
  const std::size_t entries = std::size_t(batch) * pages_for(ctx), bytes = entries * sizeof(int);
  int* host = nullptr;
  CPA_CUDA(cudaMallocHost(&host, kUploadTables * bytes));
  for (std::size_t i = 0; i < kUploadTables * entries; ++i) host[i] = int(i);
  DeviceArray<int> device;
  device.alloc(kUploadTables * entries);

  const auto sample = [&] {
    CPA_CUDA(cudaStreamSynchronize(stream));
    const Clock::time_point t0 = Clock::now();
    for (int m = 0; m < kUploadTables; ++m) {
      CPA_CUDA(cudaMemcpyAsync(device.get() + m * entries, host + m * entries, bytes, cudaMemcpyHostToDevice, stream));
      CPA_CUDA(cudaStreamSynchronize(stream));
    }
    return micros_since(t0) / kUploadTables;
  };
  const std::vector<double> us = run_interleaved({sample}, cfg.reps)[0];
  CPA_CUDA(cudaFreeHost(host));

  Row row;
  row.mode = "upload";
  row.impl = "table_upload";
  row.layout = "paged";
  row.heads = cfg.heads;
  row.batch = batch;
  row.ctx = ctx;
  row.launches = kUploadTables;
  row.bytes = bytes;
  write_row(csv, row, us, quantile(us, 0.5));
}

void run_occupancy(const std::string& path, const Metadata& meta) {
  std::ofstream csv = open_csv(path, meta,
                               "kernel,layout,threads_per_block,registers,shared_bytes,max_blocks_per_sm,"
                               "max_warps_per_sm,active_warps_per_sm,occupancy");
  for (KernelKind kind : {KernelKind::Basic, KernelKind::Opt, KernelKind::SplitK})
    for (bool paged : {false, true})
      for (const auto& entry : occupancy(kind, paged)) {
        const OccupancyInfo& o = entry.second;
        const double used = double(o.active_warps_per_sm) / o.max_warps_per_sm;
        csv << entry.first << ',' << (paged ? "paged" : "contig") << ',' << o.threads_per_block << ',' << o.registers
            << ',' << o.shared_bytes << ',' << o.max_blocks_per_sm << ',' << o.max_warps_per_sm << ','
            << o.active_warps_per_sm << ',' << used << "\n";
        std::printf("occupancy %-16s %-6s %3d registers, %5d B shared, %2d blocks/SM, %.0f%% of warp slots\n",
                    entry.first.c_str(), paged ? "paged" : "contig", o.registers, o.shared_bytes, o.max_blocks_per_sm,
                    100.0 * used);
      }
  if (!csv.flush()) throw std::runtime_error("writing " + path + " failed");
}

// ---------------------------------------------------------------------------------------

// CUDA reports neither the L2 size nor the nominal memory bandwidth.
struct GpuModel {
  const char* name;
  int l2_mib;
  double peak_gbps;
};
constexpr GpuModel kGpuModels[] = {
    {"A100-SXM4-80GB", 40, 2039}, {"A100-SXM4-40GB", 40, 1555}, {"A100 80GB PCIe", 40, 1935}, {"H200", 50, 4800}, {"L40", 96, 864},
    {"L40S", 96, 864},            {"H100 80GB HBM3", 50, 3350},
};

int run(int argc, char** argv) {
  const Args args(argc, argv,
                  {"--mode", "--csv", "--occupancy-csv", "--heads", "--batches", "--ctx", "--chunks", "--trace",
                   "--reps", "--seed", "--l2-mib", "--peak-gbps"},
                  kUsage);
  const std::string mode = args.text("--mode", "");
  const std::set<std::string> modes = {"latency", "layout", "splitk", "mixed", "floor", "upload", "occupancy", "all"};
  if (!modes.count(mode)) throw std::invalid_argument("--mode is missing or unknown (try --help)");
  const bool all = mode == "all";
  if (mode != "occupancy" && !args.has("--csv")) throw std::invalid_argument("--csv is required");
  if (mode == "occupancy" && !args.has("--occupancy-csv")) throw std::invalid_argument("--occupancy-csv is required");
  if (mode == "mixed" && !args.has("--trace")) throw std::invalid_argument("--mode mixed needs --trace");

  const bool quick = args.quick();
  Settings cfg;
  cfg.heads = args.positive("--heads", kDefaultHeads);
  cfg.reps = args.positive("--reps", quick ? 3 : 20);
  cfg.batches = args.positive_list("--batches", quick ? std::vector<int>{1, 8} : std::vector<int>{1, 8, 32, 64});
  cfg.ctxs = args.positive_list("--ctx", quick ? std::vector<int>{128, 1024}
                                               : std::vector<int>{128, 256, 512, 1024, 2048});
  cfg.chunks = args.positive_list("--chunks", quick ? std::vector<int>{64, 128} : std::vector<int>{64, 128, 256, 512});
  cfg.seed = std::uint64_t(args.positive("--seed", 1));
  Trace trace;
  if (args.has("--trace")) trace = load_trace(args.text("--trace", ""));

  int device = 0;
  cudaDeviceProp prop;
  CPA_CUDA(cudaGetDevice(&device));
  CPA_CUDA(cudaGetDeviceProperties(&prop, device));
  std::string gpu = prop.name;
  if (gpu.rfind("NVIDIA ", 0) == 0) gpu.erase(0, 7);
  int l2_mib = 0;
  double peak_gbps = 0.0;
  for (const GpuModel& g : kGpuModels)
    if (gpu == g.name) {
      l2_mib = g.l2_mib;
      peak_gbps = g.peak_gbps;
    }
  l2_mib = args.positive("--l2-mib", l2_mib ? l2_mib : 0);
  if (l2_mib == 0) {
    l2_mib = 128;
    std::printf("WARNING: the L2 size of '%s' is not known, assuming %d MiB. Use --l2-mib.\n", gpu.c_str(), l2_mib);
  }
  peak_gbps = args.number("--peak-gbps", peak_gbps);
  if (peak_gbps <= 0.0)
    std::printf("WARNING: the peak bandwidth of '%s' is not known. Use --peak-gbps.\n", gpu.c_str());
  cfg.l2_bytes = std::uint64_t(l2_mib) << 20;

  char number[32];
  Metadata meta;
  meta.gpu = prop.name;
  meta.driver = first_line("/sys/module/nvidia/version");
  meta.cuda = std::to_string(CUDART_VERSION / 1000) + "." + std::to_string(CUDART_VERSION % 1000 / 10);
  meta.gpu_l2_bytes = std::to_string(cfg.l2_bytes);
  std::snprintf(number, sizeof number, "%g", peak_gbps);
  if (peak_gbps > 0.0) meta.gpu_peak_gbps = number;
  meta.gpu_sms = std::to_string(prop.multiProcessorCount);
  const std::uint64_t cpu_cache = cpu_cache_bytes();
  if (cpu_cache) meta.cpu_cache_bytes = std::to_string(cpu_cache);
  meta.seed = std::to_string(cfg.seed);
  meta.args = args.command_line();
  std::printf("GPU: %s, %d SMs, L2 %d MiB, nominal peak %g GB/s\n", prop.name, prop.multiProcessorCount, l2_mib, peak_gbps);

  if (mode != "occupancy") {
    std::ofstream csv = open_csv(args.text("--csv", ""), meta, kAttentionHeader);
    cudaStream_t stream;
    CPA_CUDA(cudaStreamCreate(&stream));

    const std::vector<Kernel> main_kernels = {
        {KernelKind::Basic, 0}, {KernelKind::Opt, 0}, {KernelKind::SplitK, kDefaultChunk}};
    std::vector<Kernel> chunk_kernels = {{KernelKind::Basic, 0}, {KernelKind::Opt, 0}};
    for (int chunk : cfg.chunks) chunk_kernels.push_back({KernelKind::SplitK, chunk});
    const std::vector<Layout> two = {Layout::Contig, Layout::PagedOrdered};
    const std::vector<Layout> three = {Layout::Contig, Layout::PagedOrdered, Layout::PagedShuffled};

    if (all || mode == "floor") run_floor(csv, cfg, stream);
    for (int batch : cfg.batches)
      for (int ctx : cfg.ctxs) {
        const std::vector<int> lens(batch, ctx);
        if (all || mode == "upload") run_upload(csv, cfg, batch, ctx, stream);
        if (all || mode == "latency") run_attention(csv, cfg, "latency", lens, ctx, main_kernels, two, false, stream);
        if (all || mode == "layout") run_attention(csv, cfg, "layout", lens, ctx, main_kernels, three, true, stream);
        if (all || mode == "splitk") run_attention(csv, cfg, "splitk", lens, ctx, chunk_kernels, two, false, stream);
      }
    if (all && !args.has("--trace")) std::printf("SKIPPED mixed: no --trace given\n");
    if (mode == "mixed" || (all && args.has("--trace"))) {
      if (trace.requests.empty()) throw std::runtime_error("the trace has no requests");
      for (int batch : cfg.batches) {
        const std::vector<int> lens = lengths_from_trace(trace, batch, cfg.seed);
        double mean = 0.0;
        for (int n : lens) mean += double(n) / batch;
        run_attention(csv, cfg, "mixed", lens, int(mean + 0.5), chunk_kernels, two, false, stream);
      }
    }
    CPA_CUDA(cudaStreamDestroy(stream));
    csv << "# loadavg_end=" << first_line("/proc/loadavg") << "\n";
    if (!csv) throw std::runtime_error("writing the CSV failed");
  }

  if (args.has("--occupancy-csv") && (all || mode == "occupancy")) run_occupancy(args.text("--occupancy-csv", ""), meta);
  else if (all) std::printf("SKIPPED occupancy: no --occupancy-csv given\n");
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "bench_gpu: %s\n", e.what());
    return 1;
  }
}
