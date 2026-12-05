// CPU attention benchmarks: latency against context length, and OpenMP thread scaling.
// Protocol: docs/DESIGN.md section 5. All runs use the contiguous layout, the CPU's best case.
#include <memory>
#include <new>

#include "bench_util.h"
#include "cpu_attention.h"

using namespace cpa;
using namespace cpa_bench;

namespace {

const char* kUsage =
    "bench_cpu --mode latency|threads|all --csv F [--threads N] [--heads 32] [--batches 1,8,32]\n"
    "          [--ctx 128,256,512,1024,2048] [--reps 20] [--seed S] [--llc-mib N] [--quick]\n"
    "  --threads  OpenMP threads (default 1). Never use more than the CPUs the job requested.\n"
    "  --llc-mib  total L2 + L3 of the host in MiB, instead of reading it from sysfs\n"
    "  --quick    few sizes and repetitions, one batch per sample (so results may be cache=warm)\n";

struct Settings {
  int threads, heads, reps;
  std::vector<int> batches, ctxs;
  std::uint64_t seed, cache_bytes;
  bool quick;
};

// Memory whose pages are not touched until the data generator writes them, so the operating
// system places each page near the thread that first writes it. std::vector would zero it
// from a single thread.
struct FreeAligned {
  void operator()(half_bits* p) const { ::operator delete[](p, std::align_val_t(64)); }
};
std::unique_ptr<half_bits[], FreeAligned> untouched_memory(std::size_t elems) {
  return std::unique_ptr<half_bits[], FreeAligned>(
      static_cast<half_bits*>(::operator new[](elems * sizeof(half_bits), std::align_val_t(64))));
}

// M distinct batches of `batch` slots with `ctx` tokens each. Slot s of batch m is the global
// slot m * batch + s, and its request id is the same number.
struct Data {
  Data(const Settings& cfg, int batch_, int ctx, int launches_)
      : batch(batch_), heads(cfg.heads), launches(launches_) {
    const int slots = batch * launches, cap = pages_for(ctx) * kPageTokens;
    const std::uint64_t slot_elems = std::uint64_t(2) * heads * cap * kHeadDim;
    std::vector<GenRange> ranges;
    std::vector<int> ids;
    for (int s = 0; s < slots; ++s) {
      off.push_back(std::uint64_t(s) * slot_elems);
      caps.push_back(cap);
      ids.push_back(s);
      ranges.push_back({s, s, 0, ctx});
    }
    lens.assign(slots, ctx);
    kv = untouched_memory(slots * slot_elems);
    q.resize(std::size_t(slots) * heads * kHeadDim);
    out.resize(std::size_t(slots) * heads * kHeadDim);
    gen_kv_host(view(0), ranges.data(), slots, cfg.seed, cfg.threads);
    gen_q_host(q.data(), ids.data(), lens.data(), slots, heads, cfg.seed, cfg.threads);
  }

  ContigView view(int m) const { return {kv.get(), off.data() + m * batch, caps.data() + m * batch, heads}; }
  HostBatch host_batch(int m) {
    const std::size_t first = std::size_t(m) * batch * heads * kHeadDim;
    return {batch, heads, lens.data() + m * batch, q.data() + first, out.data() + first};
  }

  int batch, heads, launches;
  std::unique_ptr<half_bits[], FreeAligned> kv;
  std::vector<std::uint64_t> off;
  std::vector<int> caps, lens;
  std::vector<half_bits> q;
  std::vector<float> out;
};

struct Variant {
  std::string impl;
  int threads;
};

// Time the variants on the same data and write one row each.
void run_config(std::ofstream& csv, const Settings& cfg, const std::string& mode, int batch, int ctx,
                const std::vector<Variant>& variants) {
  const std::vector<int> lens(batch, ctx);
  const std::uint64_t per_batch = kv_bytes(lens, cfg.heads), cold_target = 2 * cfg.cache_bytes;
  const int launches = cfg.quick ? 1 : batches_for(cold_target, per_batch);
  Data data(cfg, batch, ctx, launches);

  std::vector<std::function<double()>> samples;
  for (const Variant& v : variants)
    samples.push_back([&data, v] {
      const Clock::time_point start = Clock::now();
      for (int m = 0; m < data.launches; ++m) {
        if (v.impl == "cpu_scalar") attn_scalar(data.view(m), data.host_batch(m));
        else attn_avx2(data.view(m), data.host_batch(m), v.threads);
      }
      return micros_since(start) / data.launches;
    });
  const std::vector<std::vector<double>> times = run_interleaved(samples, cfg.reps);

  for (std::size_t i = 0; i < variants.size(); ++i) {
    Row row;
    row.mode = mode;
    row.impl = variants[i].impl;
    row.layout = "contig";
    row.cache = launches * per_batch >= cold_target ? "cold" : "warm";
    row.threads = variants[i].threads;
    row.heads = cfg.heads;
    row.batch = batch;
    row.ctx = ctx;
    row.launches = launches;
    row.bytes = attention_bytes(lens, cfg.heads);
    write_row(csv, row, times[i], quantile(times[i], 0.5));  // wall time is the same clock
  }
}

int run(int argc, char** argv) {
  const Args args(argc, argv,
                  {"--mode", "--csv", "--threads", "--heads", "--batches", "--ctx", "--reps", "--seed", "--llc-mib"},
                  kUsage);
  const std::string mode = args.text("--mode", "");
  if (mode != "latency" && mode != "threads" && mode != "all")
    throw std::invalid_argument("--mode must be latency, threads or all");
  if (!args.has("--csv")) throw std::invalid_argument("--csv is required");

  Settings cfg;
  cfg.quick = args.quick();
  cfg.threads = args.positive("--threads", 1);
  cfg.heads = args.positive("--heads", kDefaultHeads);
  cfg.reps = args.positive("--reps", cfg.quick ? 3 : 20);
  cfg.batches = args.positive_list("--batches", cfg.quick ? std::vector<int>{1, 8} : std::vector<int>{1, 8, 32});
  cfg.ctxs = args.positive_list("--ctx", cfg.quick ? std::vector<int>{128, 1024}
                                                   : std::vector<int>{128, 256, 512, 1024, 2048});
  cfg.seed = std::uint64_t(args.positive("--seed", 1));
  cfg.cache_bytes = args.has("--llc-mib") ? std::uint64_t(args.positive("--llc-mib", 0)) << 20 : cpu_cache_bytes();
  if (cfg.cache_bytes == 0) throw std::runtime_error("cannot read the cache sizes from sysfs, pass --llc-mib");

  Metadata meta;
  meta.cpu_threads = std::to_string(cfg.threads);
  meta.cpu_cache_bytes = std::to_string(cfg.cache_bytes);
  meta.seed = std::to_string(cfg.seed);
  meta.args = args.command_line();
  std::ofstream csv = open_csv(args.text("--csv", ""), meta, kAttentionHeader);
  std::printf("CPU L2 + L3: %.1f MiB, %d thread(s)\n", double(cfg.cache_bytes) / (1 << 20), cfg.threads);

  if (mode != "threads") {
    std::vector<Variant> variants = {{"cpu_scalar", 1}, {"cpu_avx2", 1}};
    if (cfg.threads > 1) variants.push_back({"omp", cfg.threads});
    for (int batch : cfg.batches)
      for (int ctx : cfg.ctxs) run_config(csv, cfg, "latency", batch, ctx, variants);
  }
  if (mode != "latency") {
    // 1, 2, 4, ... and the requested count. The one-thread row is the same code as cpu_avx2.
    std::vector<Variant> variants;
    for (int t = 1; t < cfg.threads; t *= 2) variants.push_back({"omp", t});
    variants.push_back({"omp", cfg.threads});
    for (int batch : cfg.batches)
      for (int ctx : cfg.ctxs) run_config(csv, cfg, "threads", batch, ctx, variants);
  }
  csv << "# loadavg_end=" << first_line("/proc/loadavg") << "\n";
  if (!csv) throw std::runtime_error("writing the CSV failed");
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "bench_cpu: %s\n", e.what());
    return 1;
  }
}
