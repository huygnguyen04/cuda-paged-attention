// GPU tests. Every kernel variant is compared with the float64 reference and with the scalar
// CPU reference, KV regeneration is compared bit for bit with the host generator, and a small
// replay under memory pressure is run on the GPU and simulated.
#include <cuda_runtime.h>

#include <cstring>
#include <memory>
#include <stdexcept>

#include "cpu_attention.h"
#include "executor.h"
#include "gpu_attention.h"
#include "scheduler.h"
#include "test_util.h"

using namespace cpa_test;

namespace {

constexpr float kGuard = 12345.0f;

template <class T>
class DeviceArray {
 public:
  explicit DeviceArray(const std::vector<T>& host) : size_(host.size()) {
    CPA_CUDA(cudaMalloc(&p_, size_ * sizeof(T)));
    write(host);
  }
  ~DeviceArray() { cudaFree(p_); }
  DeviceArray(const DeviceArray&) = delete;
  DeviceArray& operator=(const DeviceArray&) = delete;

  void write(const std::vector<T>& host) {
    CPA_CUDA(cudaMemcpy(p_, host.data(), size_ * sizeof(T), cudaMemcpyHostToDevice));
  }
  std::vector<T> read() const {
    std::vector<T> host(size_);
    CPA_CUDA(cudaMemcpy(host.data(), p_, size_ * sizeof(T), cudaMemcpyDeviceToHost));
    return host;
  }
  T* get() const { return p_; }

 private:
  T* p_ = nullptr;
  std::size_t size_;
};

// A copy of HostKv in device memory. The address tables of the other layout hold one dummy
// entry, because an empty allocation has no address.
struct DeviceKv {
  explicit DeviceKv(const HostKv& kv)
      : heads(kv.heads), data(kv.data),
        slot_off(kv.slot_off.empty() ? std::vector<std::uint64_t>(1) : kv.slot_off),
        slot_cap(kv.slot_cap.empty() ? std::vector<int>(1) : kv.slot_cap),
        table(kv.table.empty() ? std::vector<int>(1) : kv.table),
        table_off(kv.table_off.empty() ? std::vector<int>(1) : kv.table_off) {}
  ContigView contig() const { return {data.get(), slot_off.get(), slot_cap.get(), heads}; }
  PagedView paged() const { return {data.get(), table.get(), table_off.get(), heads}; }

  int heads;
  DeviceArray<half_bits> data;
  DeviceArray<std::uint64_t> slot_off;
  DeviceArray<int> slot_cap, table, table_off;
};

// ---------------------------------------------------------------------------------------
// Attention kernels

struct Variant {
  KernelKind kind;
  int chunk;
  std::string name;
};
std::vector<Variant> variants() {
  std::vector<Variant> v = {{KernelKind::Basic, 128, "basic"}, {KernelKind::Opt, 128, "opt"}};
  for (int chunk : {64, 128, 256, 512}) v.push_back({KernelKind::SplitK, chunk, "split-K " + std::to_string(chunk)});
  return v;
}

// A case with its expected results: float64 outputs, and dot products and outputs of the CPU
// scalar implementation.
struct PreparedCase {
  AttnCase c;
  Reference ref;
  std::vector<half_bits> q;
  std::vector<float> cpu_dots, cpu_out;
};

std::vector<PreparedCase> prepare_cases() {
  std::vector<AttnCase> cases = attention_cases();
  cases.push_back(make_case("beyond the trace limit, 8192 tokens", 1, {8192, 4097}));
  std::vector<PreparedCase> prepared;
  for (const AttnCase& c : cases) {
    PreparedCase p{c, make_reference(c), make_queries(c), {}, {}};
    p.cpu_dots.assign(p.ref.dots.size(), 0.0f);
    p.cpu_out.assign(p.ref.out.size(), 0.0f);
    HostKv kv = place_case(c, Layout::Contig);
    const HostBatch b{c.nslots(), c.heads, c.lens.data(), p.q.data(), p.cpu_out.data()};
    attn_scalar(kv.contig(), b, p.cpu_dots.data(), p.ref.stride);
    prepared.push_back(std::move(p));
  }
  return prepared;
}

// Checks one launch: `out` against both references, and the guard value behind it.
void check_outputs(Group& g, const PreparedCase& p, const std::vector<float>& out) {
  g.expect_close(out.data(), p.ref.out);
  double worst = 0.0;
  for (std::size_t i = 0; i < p.cpu_out.size(); ++i) worst = std::max(worst, std::fabs(double(out[i]) - p.cpu_out[i]));
  g.expect(worst <= 2 * kAbsTol, "output agrees with the CPU scalar reference");  // both may be off by kAbsTol
  g.expect(out.back() == kGuard, "nothing written past the end of the output");
}

// The memory beyond the last token of every slot holds NaN, so one wrong read shows up.
void test_kernels(const std::vector<PreparedCase>& cases, cudaStream_t stream) {
  for (Layout layout : kAllLayouts) {
    std::vector<std::unique_ptr<DeviceKv>> kv;
    for (const PreparedCase& p : cases) kv.push_back(std::make_unique<DeviceKv>(place_case(p.c, layout)));

    for (const Variant& v : variants()) {
      Group g(v.name + ", " + layout_name(layout));
      Group dots_group(v.name + ", " + layout_name(layout) + ", dots == CPU");
      for (std::size_t i = 0; i < cases.size(); ++i) {
        const PreparedCase& p = cases[i];
        const int slots = p.c.nslots(), heads = p.c.heads, stride = p.ref.stride;
        g.context = dots_group.context = p.c.name;

        std::vector<float> blank_out(p.ref.out.size() + 1, std::numeric_limits<float>::quiet_NaN());
        std::vector<float> blank_dots(p.ref.dots.size() + 1, kGuard);
        blank_out.back() = kGuard;
        DeviceArray<float> out(blank_out), dots(blank_dots);
        const DeviceArray<half_bits> q(p.q);
        const DeviceArray<int> lens(p.c.lens);
        const GpuBatch batch{slots, heads, lens.get(), q.get(), out.get()};

        AttnPlan plan(v.kind, heads, slots, p.c.total_tokens(), v.chunk);  // no spare room
        plan.update(p.c.lens.data(), slots, stream);
        if (layout == Layout::Contig) plan.launch(kv[i]->contig(), batch, stream);
        else plan.launch(kv[i]->paged(), batch, stream);
        CPA_CUDA(cudaStreamSynchronize(stream));
        check_outputs(g, p, out.read());

        out.write(blank_out);
        if (layout == Layout::Contig) plan.launch_with_dots(kv[i]->contig(), batch, dots.get(), stride, stream);
        else plan.launch_with_dots(kv[i]->paged(), batch, dots.get(), stride, stream);
        CPA_CUDA(cudaStreamSynchronize(stream));
        check_outputs(g, p, out.read());
        const std::vector<float> got = dots.read();
        for (int sh = 0; sh < slots * heads; ++sh) {
          const std::size_t first = std::size_t(sh) * stride;
          dots_group.expect(std::memcmp(&got[first], &p.cpu_dots[first], p.c.lens[sh / heads] * sizeof(float)) == 0,
                            "dot products are bit-identical to the CPU's");
        }
        dots_group.expect(got.back() == kGuard, "nothing written past the end of the dots");
      }
      g.finish();
      dots_group.finish();
    }
  }
}

// A replay keeps one plan and updates it every step with a different batch.
void test_plan_reuse(const std::vector<PreparedCase>& cases, cudaStream_t stream) {
  for (const Variant& v : variants()) {
    Group g(v.name + ", one plan reused for every batch");
    const int heads = 2;
    int max_slots = 0, max_tokens = 0;
    for (const PreparedCase& p : cases) {
      max_slots = std::max(max_slots, p.c.nslots());
      max_tokens = std::max(max_tokens, p.c.total_tokens());
    }
    AttnPlan plan(v.kind, heads, max_slots, max_tokens, v.chunk);
    for (const PreparedCase& p : cases) {
      if (p.c.heads != heads) continue;
      g.context = p.c.name;
      std::vector<float> blank(p.ref.out.size() + 1, std::numeric_limits<float>::quiet_NaN());
      blank.back() = kGuard;
      const DeviceArray<float> out(blank);
      const DeviceArray<half_bits> q(p.q);
      const DeviceArray<int> lens(p.c.lens);
      const GpuBatch batch{p.c.nslots(), heads, lens.get(), q.get(), out.get()};
      const DeviceKv contig(place_case(p.c, Layout::Contig)), paged(place_case(p.c, Layout::PagedShuffled));
      plan.update(p.c.lens.data(), p.c.nslots(), stream);
      plan.launch(contig.contig(), batch, stream);
      CPA_CUDA(cudaStreamSynchronize(stream));
      const std::vector<float> first = out.read();
      check_outputs(g, p, first);
      plan.launch(paged.paged(), batch, stream);
      CPA_CUDA(cudaStreamSynchronize(stream));
      g.expect(std::memcmp(first.data(), out.read().data(), first.size() * sizeof(float)) == 0,
               "both layouts give bit-identical outputs");
    }
    g.finish();
  }
}

// ---------------------------------------------------------------------------------------
// KV generation

void test_regeneration(cudaStream_t stream) {
  Group g("KV regeneration is bit-identical to the host");
  const std::uint64_t seed = 99;
  const int heads = 5;
  const std::vector<int> lens = {1, 16, 17, 200, 33, 2047}, ids = {3, 123456, 0, 77, 12, 499};
  const int slots = int(lens.size());
  const std::vector<GenRange> ranges = split_ranges(lens, ids);
  GenPlan gen(heads, 2 * slots, slots);

  for (Layout layout : kAllLayouts)
    // Round 2 is an eviction: the old pages are gone, the new ones are different (for the
    // shuffled layout) and hold somebody else's data.
    for (int round : {1, 2}) {
      g.context = std::string(layout_name(layout)) + ", round " + std::to_string(round);
      HostKv want = make_storage(lens, heads, layout, round);
      if (round == 2) std::fill(want.data.begin(), want.data.end(), half_bits(0x5555));
      const DeviceKv device(want);
      gen.update(ranges, ids, lens, stream);
      if (layout == Layout::Contig) {
        write_ranges(want.contig(), ranges, seed);
        gen.launch_kv(device.contig(), seed, stream);
      } else {
        write_ranges(want.paged(), ranges, seed);
        gen.launch_kv(device.paged(), seed, stream);
      }
      CPA_CUDA(cudaStreamSynchronize(stream));
      g.expect(device.data.read() == want.data, "the whole memory equals the host copy, including untouched pages");
    }

  // Evict and regenerate in one pool, as the replay does: free, dirty, reallocate elsewhere.
  g.context = "page allocator";
  PageAllocator allocator(40, Placement::Shuffled, 5);
  std::vector<int> old_pages, other, new_pages;
  allocator.alloc(13, old_pages);  // 200 tokens
  HostKv host;
  host.heads = heads;
  host.data.assign(40 * page_elems(heads), kNanHalf);
  host.table = old_pages;
  host.table_off = {0};
  const std::vector<GenRange> prefix = {{0, 77, 0, 200}};
  {
    DeviceKv device(host);
    gen.update(prefix, {77}, {200}, stream);
    gen.launch_kv(device.paged(), seed, stream);
    CPA_CUDA(cudaStreamSynchronize(stream));
    write_ranges(host.paged(), prefix, seed);
    g.expect(device.data.read() == host.data, "first admission");

    const std::vector<half_bits> before = host.data;
    const std::vector<int> first_table = old_pages;
    allocator.free_all(old_pages);
    allocator.alloc(7, other);  // another request takes some of the freed pages
    allocator.alloc(13, new_pages);
    g.expect(first_table != new_pages, "the request comes back in different pages");
    device.data.write(std::vector<half_bits>(host.data.size(), half_bits(0x5555)));
    const DeviceArray<int> new_table(new_pages);
    const PagedView moved{device.data.get(), new_table.get(), device.table_off.get(), heads};
    gen.launch_kv(moved, seed, stream);
    CPA_CUDA(cudaStreamSynchronize(stream));
    const std::vector<half_bits> after = device.data.read();
    const std::size_t page = page_elems(heads);
    bool same = true;
    for (int i = 0; i < 12; ++i)  // the 12 full pages; the last one has padding
      same &= std::memcmp(&before[first_table[i] * page], &after[new_pages[i] * page], page_bytes(heads)) == 0;
    g.expect(same, "regenerated pages equal the evicted ones");
    std::fill(host.data.begin(), host.data.end(), half_bits(0x5555));
    host.table = new_pages;
    write_ranges(host.paged(), prefix, seed);
    g.expect(after == host.data, "the moved copy equals the host's, and no other page was written");
  }

  g.context = "queries";
  const std::vector<int> toks = {1, 16, 17, 200, 33, 2047};
  std::vector<half_bits> q((slots * heads + 1) * kHeadDim, kNanHalf);  // one spare row as a guard
  const DeviceArray<half_bits> device_q(q);
  gen.update(ranges, ids, toks, stream);
  gen.launch_q(device_q.get(), seed, stream);
  CPA_CUDA(cudaStreamSynchronize(stream));
  for (int s = 0; s < slots; ++s)
    for (int h = 0; h < heads; ++h) fill_row(&q[(s * heads + h) * kHeadDim], seed, kQ, ids[s], toks[s], h);
  g.expect(device_q.read() == q, "queries equal the host's");
  g.finish();
}

// ---------------------------------------------------------------------------------------
// Replay

struct ReplayResult {
  std::string schedule;  // everything the scheduler decided, as text
  std::uint64_t checksum = 0;
  int evictions = 0;
  int checked = 0;        // batch entries compared with the host reference
  double max_err = 0.0;   // largest absolute error among them
};

// Expected output of one batch entry, recomputed from the generator in float64: what a
// request with this id should see after attending over attend_len tokens.
void check_entry(ReplayResult& r, const RunningEntry& e, int heads, std::uint64_t data_seed, const float* out) {
  AttnCase c;
  c.heads = heads;
  c.lens = {e.attend_len};
  c.ids = {e.id};
  c.peaks = {{}};
  c.seed = data_seed;
  const Reference ref = make_reference(c);
  for (std::size_t i = 0; i < ref.out.size(); ++i)
    r.max_err = std::max(r.max_err, std::fabs(double(out[i]) - ref.out[i]));
  if (!std::isfinite(r.max_err)) r.max_err = 1e9;
  ++r.checked;
}

ReplayResult replay(const Trace& trace, const SchedulerConfig& cfg, Executor& executor, int heads = 0,
                    std::uint64_t data_seed = 0) {
  ReplayResult r;
  Scheduler sched(cfg, trace);
  while (!sched.done()) {
    const StepPlan& p = sched.begin_step();
    r.schedule += "step " + std::to_string(p.step) + " used " + std::to_string(p.pages_used) + " waiting " +
                  std::to_string(p.waiting) + " prefill " + std::to_string(p.prefill_tokens) + " regen " +
                  std::to_string(p.regen_tokens);
    for (int id : p.evicted) r.schedule += " -" + std::to_string(id);
    for (const RunningEntry& e : p.batch) {
      r.schedule += " " + std::to_string(e.id) + ":" + std::to_string(e.attend_len);
      for (int page : *e.pages) r.schedule += "," + std::to_string(page);
    }
    r.schedule += "\n";
    r.evictions += int(p.evicted.size());
    executor.run(p);
    if (const float* out = executor.last_outputs())
      for (std::size_t slot = 0; slot < p.batch.size(); ++slot)
        check_entry(r, p.batch[slot], heads, data_seed, out + slot * std::size_t(heads) * kHeadDim);
    sched.end_step();
  }
  r.checksum = executor.output_checksum();
  return r;
}

void test_replay() {
  Trace trace;
  trace.name = "pressure";
  trace.has_arrivals = true;
  Rng rng(8);
  int max_context = 0;
  for (int i = 0; i < 16; ++i) {
    trace.requests.push_back({100 + 3 * i, i / 4, rng.range(1, 150), rng.range(5, 60)});
    max_context = std::max(max_context, trace.requests.back().prompt_len + trace.requests.back().output_len);
  }

  for (const Variant& v : {Variant{KernelKind::Basic, 128, "basic"}, Variant{KernelKind::Opt, 128, "opt"},
                           Variant{KernelKind::SplitK, 64, "splitk"}}) {
    Group g("replay on the GPU and simulated, " + v.name);
    // Data seed 2 at the end: a checksum that ignores the outputs would not change.
    std::uint64_t expected = 0;
    int evictions = 0;
    double worst = 0.0;
    auto run_gpu = [&](const SchedulerConfig& cfg, std::uint64_t data_seed) {
      GpuExecutorConfig gpu;
      gpu.pool_pages = cfg.pool_pages;
      gpu.heads = 4;
      gpu.max_running = cfg.max_running;
      gpu.max_context = max_context;
      gpu.kernel = v.name;
      gpu.chunk_tokens = v.chunk;
      gpu.data_seed = data_seed;
      gpu.checksum = true;
      return replay(trace, cfg, *make_gpu_executor(gpu), gpu.heads, data_seed);
    };
    SchedulerConfig cfg;
    cfg.max_running = 16;
    const int tight = pages_for(max_context) + 6;
    for (int pool : {tight, 2 * tight})
      for (Policy policy : {Policy::EvictNewest, Policy::EvictLargest})
        for (Placement placement : {Placement::Ordered, Placement::Shuffled})
          for (bool on_admit : {false, true}) {
            cfg.pool_pages = pool;
            cfg.policy = policy;
            cfg.placement = placement;
            cfg.evict_on_admit = on_admit;
            g.context = "pool " + std::to_string(pool) + (policy == Policy::EvictNewest ? ", newest" : ", largest") +
                        (placement == Placement::Ordered ? ", ordered" : ", shuffled") + (on_admit ? ", on admit" : "");
            const ReplayResult on_gpu = run_gpu(cfg, 1), simulated = replay(trace, cfg, *make_sim_executor());
            g.expect(on_gpu.schedule == simulated.schedule, "GPU and simulated schedules are identical");
            g.expect(on_gpu.checked > 0 && on_gpu.max_err <= kAbsTol,
                     "every output matches a host reference built from the request id and length");
            worst = std::max(worst, on_gpu.max_err);
            if (expected == 0) expected = on_gpu.checksum;
            g.expect(on_gpu.checksum == expected && expected != 0,
                     "outputs do not depend on the policy, the pool size or the placement");
            if (pool == tight) g.expect(on_gpu.evictions > 0, "the small pool causes evictions");
            evictions += on_gpu.evictions;
          }
    g.context = "data seed";
    g.expect(run_gpu(cfg, 2).checksum != expected, "the checksum depends on the data");
    g.finish();
    std::printf("     %d evictions in total, checksum %016llx, max abs error %.2e\n", evictions,
                (unsigned long long)expected, worst);
  }
}

}  // namespace

int main() {
  print_tolerance();
  try {
    cudaDeviceProp prop;
    CPA_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s\n\n", prop.name);
    cudaStream_t stream;
    CPA_CUDA(cudaStreamCreate(&stream));
    {
      const std::vector<PreparedCase> cases = prepare_cases();
      test_kernels(cases, stream);
      test_plan_reuse(cases, stream);
    }
    test_regeneration(stream);
    CPA_CUDA(cudaStreamDestroy(stream));
    test_replay();
  } catch (const std::exception& e) {
    std::printf("FAIL: unexpected exception: %s\n", e.what());
    return 1;
  }
  return report_totals();
}
