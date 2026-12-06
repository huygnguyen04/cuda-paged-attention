// Host-only tests. Expected values come from docs/DESIGN.md and the headers: attention is
// compared with a float64 reference, and the scheduler with hand-worked examples and with a
// second, deliberately simple simulator written from the step rules.
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <functional>
#include <set>
#include <stdexcept>

#include "cpu_attention.h"
#include "scheduler.h"
#include "test_util.h"

using namespace cpa_test;

namespace {

template <class Exception, class F>
bool throws(F f) {
  try {
    f();
  } catch (const Exception&) {
    return true;
  }
  return false;
}

// ---------------------------------------------------------------------------------------
// Data generator

// FP16 decoding written out from the format definition.
double decode_half(half_bits h) {
  const int expo = (h >> 10) & 31, mant = h & 1023;
  const double sign = h & 0x8000 ? -1.0 : 1.0;
  if (expo == 31) return mant ? std::numeric_limits<double>::quiet_NaN() : sign * HUGE_VAL;
  if (expo == 0) return sign * std::ldexp(mant, -24);
  return sign * std::ldexp(1024 + mant, expo - 25);
}

void test_half() {
  Group g("FP16 encode and decode");
  for (int shift = 0; shift <= 10; ++shift)
    for (int n = -1024; n <= 1024; ++n)
      g.expect(decode_half(half_from_scaled(n, shift)) == std::ldexp(n, -shift), "half_from_scaled is exact");
  for (int bits = 0; bits < 65536; ++bits) {
    const double want = decode_half(half_bits(bits));
    const float got = half_to_float(half_bits(bits));
    g.expect(std::isnan(want) ? std::isnan(got) : double(got) == want, "half_to_float");
  }
  g.finish();
}

void test_generator_values() {
  Group g("generator values exact and in range");
  std::set<std::uint64_t> keys;
  int rows = 0;
  for (int tensor : {kK, kV, kQ}) {
    const int range = value_range(tensor);
    int lo = 0, hi = 0;
    double sum = 0.0, count = 0.0;
    for (int req : {0, 1, 499, 100000})
      for (int tok = 0; tok < 60; ++tok)
        for (int head : {0, 1, 31}) {
          const std::uint64_t key = row_key(759, tensor, req, tok, head);
          keys.insert(key);
          ++rows;
          half_bits row[kHeadDim];
          fill_row(row, 759, tensor, req, tok, head);
          for (int d = 0; d < kHeadDim; ++d) {
            const int n = value_int(key, tensor, d);
            g.expect(std::abs(n) <= range, "value in range");
            g.expect(decode_half(row[d]) == double(n) / (tensor == kV ? 1024.0 : 128.0), "stored value is exact");
            lo = std::min(lo, n);
            hi = std::max(hi, n);
            sum += n;
            count += 1.0;
          }
        }
    g.expect(lo < -0.99 * range && hi > 0.99 * range, "values cover the whole range");
    g.expect(std::fabs(sum / count) < 0.02 * range, "values are centred on zero");
  }
  g.expect(int(keys.size()) == rows, "every (tensor, request, token, head) row has its own key");
  g.expect(row_key(759, kK, 1, 2, 3) != row_key(760, kK, 1, 2, 3), "the seed changes the data");
  g.finish();
}

// gen_kv_host must write exactly the requested rows, wherever the layout puts them.
void test_generator_placement() {
  Group g("regenerated KV is bit-identical on the host");
  const std::uint64_t seed = 7;
  const int heads = 3;
  const std::vector<int> lens = {40, 1, 16, 100}, ids = {12, 900001, 3, 77};
  for (int threads : {1, 4})
    for (Layout layout : kAllLayouts)
      for (std::uint64_t place_seed : {1, 2}) {  // the second seed is "evicted and regenerated elsewhere"
        g.context = std::string(layout_name(layout)) + ", " + std::to_string(threads) + " threads";
        HostKv want = make_storage(lens, heads, layout, place_seed), got = want;
        const std::vector<GenRange> ranges = split_ranges(lens, ids);
        if (layout == Layout::Contig) {
          write_ranges(want.contig(), ranges, seed);
          gen_kv_host(got.contig(), ranges.data(), int(ranges.size()), seed, threads);
        } else {
          write_ranges(want.paged(), ranges, seed);
          gen_kv_host(got.paged(), ranges.data(), int(ranges.size()), seed, threads);
        }
        g.expect(got.data == want.data, "requested rows match and nothing else was written");
      }

  g.context = "queries";
  const std::vector<int> toks = {40, 1, 16, 100};
  std::vector<half_bits> q(ids.size() * heads * kHeadDim, kNanHalf), want = q;
  for (std::size_t s = 0; s < ids.size(); ++s)
    for (int h = 0; h < heads; ++h) fill_row(&want[(s * heads + h) * kHeadDim], seed, kQ, ids[s], toks[s], h);
  gen_q_host(q.data(), ids.data(), toks.data(), int(ids.size()), heads, seed, 2);
  g.expect(q == want, "gen_q_host");
  g.finish();
}

// ---------------------------------------------------------------------------------------
// Attention

void test_attention() {
  struct PreparedCase {
    AttnCase c;
    Reference ref;
    std::vector<half_bits> q;
  };
  std::vector<PreparedCase> cases;
  for (const AttnCase& c : attention_cases()) cases.push_back({c, make_reference(c), make_queries(c)});

  constexpr float kGuard = 12345.0f;
  const std::vector<int> thread_counts = {1, 2, 7};  // 7 is more than the (slot, head) pairs of some cases
  for (Layout layout : kAllLayouts) {
    Group dots_group(std::string("scalar dot products exact, ") + layout_name(layout));
    Group scalar_group(std::string("scalar, ") + layout_name(layout));
    std::vector<Group> avx2_groups;
    for (int t : thread_counts)
      avx2_groups.emplace_back("avx2, " + std::to_string(t) + " thread(s), " + layout_name(layout));

    for (PreparedCase& p : cases) {
      HostKv kv = place_case(p.c, layout);
      // Outputs start as NaN so a missing write fails, with a guard value after the end.
      std::vector<float> out;
      HostBatch batch{p.c.nslots(), p.c.heads, p.c.lens.data(), p.q.data(), nullptr};
      auto run = [&](Group& g, const std::function<void()>& attention) {
        g.context = p.c.name;
        out.assign(p.ref.out.size() + 1, std::numeric_limits<float>::quiet_NaN());
        out.back() = kGuard;
        batch.out = out.data();
        attention();
        g.expect_close(out.data(), p.ref.out);
        g.expect(out.back() == kGuard, "nothing written past the end of the output");
      };

      std::vector<float> dots(p.ref.dots.size() + 1, kGuard);
      run(scalar_group, [&] {
        if (layout == Layout::Contig) attn_scalar(kv.contig(), batch, dots.data(), p.ref.stride);
        else attn_scalar(kv.paged(), batch, dots.data(), p.ref.stride);
      });
      dots_group.context = p.c.name;
      for (int sh = 0; sh < p.c.nslots() * p.c.heads; ++sh) {
        const std::size_t first = std::size_t(sh) * p.ref.stride;
        dots_group.expect(std::equal(&dots[first], &dots[first] + p.c.lens[sh / p.c.heads], &p.ref.dots[first]),
                          "dots equal the integer result");
      }
      dots_group.expect(dots.back() == kGuard, "nothing written past the end of the dots");

      for (std::size_t i = 0; i < thread_counts.size(); ++i)
        run(avx2_groups[i], [&] {
          if (layout == Layout::Contig) attn_avx2(kv.contig(), batch, thread_counts[i]);
          else attn_avx2(kv.paged(), batch, thread_counts[i]);
        });
    }
    dots_group.finish();
    scalar_group.finish();
    for (Group& g : avx2_groups) g.finish();
  }
}

// ---------------------------------------------------------------------------------------
// Page allocator

void test_allocator_random() {
  for (Placement placement : {Placement::Ordered, Placement::Shuffled}) {
    Group g(std::string("allocator, random alloc/free, ") +
            (placement == Placement::Ordered ? "ordered" : "shuffled"));
    Rng rng(11);
    for (int round = 0; round < 50; ++round) {
      const int total = rng.range(1, 60);
      PageAllocator a(total, placement, std::uint64_t(round));
      std::set<int> free_model;  // the only state the model needs
      for (int p = 0; p < total; ++p) free_model.insert(p);
      std::vector<std::vector<int>> held;
      for (int op = 0; op < 300; ++op) {
        g.context = "pool " + std::to_string(total) + ", op " + std::to_string(op);
        if (held.empty() || rng.range(0, 99) < 55) {
          const int n = rng.range(1, 8);
          std::vector<int> pages = {-7};  // alloc appends, so this entry must survive
          const bool ok = a.alloc(n, pages);
          g.expect(ok == (n <= int(free_model.size())), "alloc succeeds exactly when enough pages are free");
          g.expect(pages.front() == -7 && int(pages.size()) == (ok ? n + 1 : 1), "alloc appends all or nothing");
          pages.erase(pages.begin());
          if (ok) {
            if (placement == Placement::Ordered)
              g.expect(std::is_permutation(pages.begin(), pages.end(), free_model.begin()), "lowest free pages first");
            for (int p : pages) g.expect(free_model.erase(p) == 1, "page was free and is handed out once");
            held.push_back(pages);
          }
        } else {
          const int i = rng.range(0, int(held.size()) - 1);
          const std::vector<int> pages = held[i];
          a.free_all(held[i]);
          g.expect(held[i].empty(), "free_all clears the caller's list");
          held.erase(held.begin() + i);
          free_model.insert(pages.begin(), pages.end());
          if (placement == Placement::Shuffled) {  // LIFO: the pages just freed come back first
            std::vector<int> again;
            a.alloc(int(pages.size()), again);
            g.expect(std::is_permutation(again.begin(), again.end(), pages.begin(), pages.end()),
                     "the most recently freed pages are reused first");
            a.free_all(again);
          }
        }
        g.expect(a.num_free() == int(free_model.size()) && a.num_used() == total - a.num_free(), "free and used counts");
        for (int p = 0; p < total; ++p) g.expect(a.is_used(p) == !free_model.count(p), "is_used");
      }
      for (auto& pages : held) a.free_all(pages);
      g.expect(a.num_free() == total, "no page leaked");
    }
    g.finish();
  }
}

void test_allocator_rules() {
  Group g("allocator, double free and shuffling");
  for (Placement placement : {Placement::Ordered, Placement::Shuffled}) {
    g.expect(throws<std::logic_error>([&] {
      PageAllocator a(8, placement);
      std::vector<int> held;
      a.alloc(3, held);
      std::vector<int> copy = held;
      a.free_all(held);
      a.free_all(copy);
    }), "freeing pages twice throws");
    g.expect(throws<std::logic_error>([&] {
      PageAllocator a(8, placement);
      std::vector<int> held;
      a.alloc(1, held);
      held.push_back(held[0]);
      a.free_all(held);
    }), "a repeated page in one list throws");
    for (int page : {-1, 8})
      g.expect(throws<std::logic_error>([&] {
        PageAllocator a(8, placement);
        std::vector<int> bad = {page};
        a.free_all(bad);
      }), "a page outside the pool throws");
  }
  auto order = [](std::uint64_t seed) {
    PageAllocator a(1000, Placement::Shuffled, seed);
    std::vector<int> pages;
    a.alloc(1000, pages);
    return pages;
  };
  g.expect(order(1) == order(1), "same seed, same order");
  g.expect(order(1) != order(2), "different seed, different order");
  int neighbours = 0;
  const std::vector<int> pages = order(1);
  for (int i = 1; i < 1000; ++i) neighbours += std::abs(pages[i] - pages[i - 1]) == 1;
  g.expect(neighbours < 20, "shuffled pages are rarely neighbours");
  g.finish();
}

// ---------------------------------------------------------------------------------------
// Scheduler

// What one step did, in a form that can be compared and written by hand.
struct StepRecord {
  int step;
  std::vector<std::pair<int, int>> batch;  // (id, attend_len) in admission order
  std::vector<int> evicted, admitted, readmitted;
  int prefill_tokens, regen_tokens, waiting, pages_used, pages_free;

  bool operator==(const StepRecord& o) const {
    return step == o.step && batch == o.batch && evicted == o.evicted && admitted == o.admitted &&
           readmitted == o.readmitted && prefill_tokens == o.prefill_tokens && regen_tokens == o.regen_tokens &&
           waiting == o.waiting && pages_used == o.pages_used && pages_free == o.pages_free;
  }
};

struct Schedule {
  std::vector<StepRecord> steps;
  std::vector<RequestStats> stats;  // in trace order
};

std::string to_string(const StepRecord& r) {
  auto list = [](const std::vector<int>& v) {
    std::string s;
    for (int x : v) s += " " + std::to_string(x);
    return s;
  };
  std::string s = "step " + std::to_string(r.step) + " batch";
  for (auto& b : r.batch) s += " " + std::to_string(b.first) + ":" + std::to_string(b.second);
  return s + " | evicted" + list(r.evicted) + " | admitted" + list(r.admitted) + " | readmitted" +
         list(r.readmitted) + " | prefill " + std::to_string(r.prefill_tokens) + " regen " +
         std::to_string(r.regen_tokens) + " waiting " + std::to_string(r.waiting) + " used " +
         std::to_string(r.pages_used) + " free " + std::to_string(r.pages_free);
}

// Prints the first difference.
bool same_steps(const std::vector<StepRecord>& got, const std::vector<StepRecord>& want) {
  for (std::size_t i = 0; i < std::max(got.size(), want.size()); ++i) {
    if (i < got.size() && i < want.size() && got[i] == want[i]) continue;
    std::printf("  got  %s\n  want %s\n", i < got.size() ? to_string(got[i]).c_str() : "(no such step)",
                i < want.size() ? to_string(want[i]).c_str() : "(no such step)");
    return false;
  }
  return true;
}

// Every victim rule, with the name used on the command line.
struct PolicyInfo {
  Policy policy;
  const char* name;
};
const PolicyInfo kAllPolicies[] = {
    {Policy::EvictNewest, "newest"},        {Policy::EvictLargest, "largest"},
    {Policy::EvictOldest, "oldest"},        {Policy::EvictSmallest, "smallest"},
    {Policy::EvictRandom, "random"},        {Policy::EvictMaxRemaining, "maxrem"},
    {Policy::EvictMinRemaining, "minrem"}};

// W = ceil(fraction * pool) pages, computed exactly for fractions with at most 9 decimals
// (0.07 * 100 is 7.000000000000001 in floating point, but W must be 7).
int ref_watermark_pages(double fraction, int pool) {
  const long long nano = std::llround(fraction * 1e9);
  return int((nano * pool + 999999999) / 1000000000);
}

// The EvictRandom choice: mix64(mix64(mix64(seed) + step) + evictions so far) mod the number
// of candidates, where candidates are in admission order and "evictions so far" counts every
// eviction of the run before this one.
int ref_random_index(std::uint64_t seed, int step, long long evictions, int candidates) {
  const std::uint64_t h = mix64(mix64(mix64(seed) + std::uint64_t(step)) + std::uint64_t(evictions));
  return int(h % std::uint64_t(candidates));
}

// Reference simulator. It follows section 4 of docs/DESIGN.md line by line and keeps only
// page counts, with linear searches everywhere.
class ReferenceSimulator {
 public:
  ReferenceSimulator(const SchedulerConfig& cfg, const Trace& trace) : cfg_(cfg) {
    for (const Request& r : trace.requests) jobs_.push_back(Job(r));
    watermark_ = ref_watermark_pages(cfg.watermark, cfg.pool_pages);
  }

  Schedule run() {
    Schedule out;
    int step = 0;
    long long step_limit = 0;  // at least one token is generated per executed step
    for (const Job& j : jobs_) step_limit += j.r.output_len;
    while (count(Done) < int(jobs_.size())) {
      if (int(out.steps.size()) > step_limit) throw std::logic_error("reference simulator does not terminate");
      // 1. Arrive
      if (count(Running) == 0 && count(Waiting) == 0) {
        int next = std::numeric_limits<int>::max();
        for (const Job& j : jobs_)
          if (j.where == Future) next = std::min(next, j.r.arrival);
        step = std::max(step, next);
      }
      for (Job& j : jobs_)
        if (j.where == Future && j.r.arrival <= step) j.where = Waiting;

      StepRecord rec{};
      rec.step = step;

      // 2. Grow
      for (Job* j : running()) {
        if (j->where != Running) continue;  // evicted earlier in this loop
        if (j->cached % 16 != 0) continue;
        // Growth ignores the watermark: any free page will do.
        while (j->where == Running && free_pages() < 1) evict(victim(running(), step), rec);
        if (j->where == Running) ++j->pages;
      }

      // 3. Admit. The head may take its pages only if at least W pages stay free afterwards.
      bool stop = !rec.evicted.empty();
      while (!stop && count(Waiting) > 0 && count(Running) < cfg_.max_running) {
        Job* head = nullptr;
        for (Job& j : jobs_)
          if (j.where == Waiting && (!head || before(j, *head))) head = &j;
        const int need = pages(head->len() + 1);
        if (free_pages() - need < watermark_) {
          if (!cfg_.evict_on_admit) break;
          int reachable = free_pages();
          for (Job* j : later_than(*head)) reachable += j->pages;
          if (reachable - need < watermark_) break;
          while (free_pages() - need < watermark_) evict(victim(later_than(*head), step), rec);
          stop = true;
        }
        admit(head, need, rec);
      }

      // 4. Run. From here on every running request holds the new token too.
      for (Job* j : running()) {
        j->cached = j->len() + 1;
        rec.batch.push_back({j->r.id, j->cached});
      }
      rec.waiting = count(Waiting);
      rec.pages_free = free_pages();
      rec.pages_used = cfg_.pool_pages - rec.pages_free;
      out.steps.push_back(rec);

      // 5. Retire
      for (Job* j : running()) {
        if (++j->generated < j->r.output_len) continue;
        j->where = Done;
        j->pages = 0;
        j->stats.finish_step = step;
      }
      ++step;
    }
    for (const Job& j : jobs_) out.stats.push_back(j.stats);
    return out;
  }

 private:
  enum Where { Future, Waiting, Running, Done };
  struct Job {
    explicit Job(const Request& req) : r(req) {}
    Request r;
    Where where = Future;
    int generated = 0, cached = 0, pages = 0;
    int admitted_as = 0;  // number of the latest admission, 0 before the first
    RequestStats stats;
    int len() const { return r.prompt_len + generated; }
  };

  static int pages(int tokens) { return (tokens + 15) / 16; }
  static bool before(const Job& a, const Job& b) {
    return std::make_pair(a.r.arrival, a.r.id) < std::make_pair(b.r.arrival, b.r.id);
  }
  int count(Where where) const {
    int n = 0;
    for (const Job& j : jobs_) n += j.where == where;
    return n;
  }
  int free_pages() const {
    int used = 0;
    for (const Job& j : jobs_) used += j.pages;
    return cfg_.pool_pages - used;
  }
  std::vector<Job*> running() {  // in admission order
    std::vector<Job*> v;
    for (Job& j : jobs_)
      if (j.where == Running) v.push_back(&j);
    std::sort(v.begin(), v.end(), [](Job* a, Job* b) { return a->admitted_as < b->admitted_as; });
    return v;
  }
  std::vector<Job*> later_than(const Job& head) {  // running requests with a larger (arrival, id)
    std::vector<Job*> v;
    for (Job* j : running())
      if (before(head, *j)) v.push_back(j);
    return v;
  }
  // How strongly a rule wants to evict j: the highest score is the victim.
  long long score(const Job& j) const {
    const int remaining = j.r.output_len - j.generated;
    switch (cfg_.policy) {
      case Policy::EvictNewest: return j.admitted_as;
      case Policy::EvictOldest: return -j.admitted_as;
      case Policy::EvictLargest: return j.pages;
      case Policy::EvictSmallest: return -j.pages;
      case Policy::EvictMaxRemaining: return remaining;
      case Policy::EvictMinRemaining: return -remaining;
      case Policy::EvictRandom: break;
    }
    throw std::logic_error("score: unknown policy");
  }
  Job* victim(const std::vector<Job*>& candidates, int step) const {
    if (candidates.empty()) throw std::logic_error("reference simulator: nothing to evict");
    if (cfg_.policy == Policy::EvictRandom)
      return candidates[ref_random_index(cfg_.policy_seed, step, evictions_, int(candidates.size()))];
    // Candidates are in admission order, so ">=" gives ties to the newest admission.
    Job* best = nullptr;
    for (Job* j : candidates)
      if (!best || score(*j) >= score(*best)) best = j;
    return best;
  }
  void evict(Job* j, StepRecord& rec) {
    j->where = Waiting;
    j->pages = 0;
    ++j->stats.evictions;
    ++evictions_;
    rec.evicted.push_back(j->r.id);
  }
  void admit(Job* j, int need, StepRecord& rec) {
    const bool first = j->admitted_as == 0;
    j->where = Running;
    j->pages = need;
    j->admitted_as = ++admissions_;
    if (first) {
      rec.admitted.push_back(j->r.id);
      rec.prefill_tokens += j->len();
      j->stats.first_admit_step = rec.step;
    } else {
      rec.readmitted.push_back(j->r.id);
      rec.regen_tokens += j->len();
      j->stats.regen_tokens += j->len();
    }
  }

  SchedulerConfig cfg_;
  std::vector<Job> jobs_;
  int admissions_ = 0;
  long long evictions_ = 0;  // in the whole run so far
  int watermark_ = 0;        // pages
};

// Run the real scheduler and check on every step the properties that must hold whatever the
// policy is.
Schedule run_scheduler(Group& g, const SchedulerConfig& cfg, const Trace& trace) {
  Schedule out;
  Scheduler sched(cfg, trace);
  const int n = int(trace.requests.size());
  std::vector<int> cached(n, 0), generated(n, 0);
  std::vector<std::vector<int>> pages(n);  // of each resident request after the previous step
  std::pair<int, int> last_first_admission(-1, -1);
  long long step_limit = 0;  // at least one token is generated per step
  for (const Request& r : trace.requests) step_limit += r.output_len;
  auto index_of = [&](int id) {
    for (int i = 0; i < n; ++i)
      if (trace.requests[i].id == id) return i;
    throw std::logic_error("unknown request id in a plan");
  };

  while (!sched.done()) {
    if (!g.expect((long long)(out.steps.size()) < step_limit, "the replay terminates")) return out;
    const StepPlan& p = sched.begin_step();
    StepRecord rec{p.step, {}, p.evicted, p.admitted, p.readmitted, p.prefill_tokens,
                   p.regen_tokens, p.waiting, p.pages_used, p.pages_free};

    g.expect(!p.batch.empty() && int(p.batch.size()) <= cfg.max_running, "batch size between 1 and max_running");
    g.expect(out.steps.empty() || p.step > out.steps.back().step, "steps increase");
    for (int id : p.evicted) {
      const int i = index_of(id);
      g.expect(cached[i] > 0, "only resident requests are evicted");
      cached[i] = 0;
      pages[i].clear();
    }
    std::set<int> fresh;
    int prefill = 0, regen = 0;
    for (int id : p.admitted) {
      const int i = index_of(id);
      const Request& r = trace.requests[i];
      const std::pair<int, int> key(r.arrival, r.id);
      g.expect(key > last_first_admission, "first admissions are first come, first served");
      g.expect(r.arrival <= p.step, "no request runs before it arrives");
      last_first_admission = key;
      fresh.insert(i);
      prefill += r.prompt_len;
    }
    for (int id : p.readmitted) {
      const int i = index_of(id);
      fresh.insert(i);
      regen += trace.requests[i].prompt_len + generated[i];
    }
    g.expect(prefill == p.prefill_tokens && regen == p.regen_tokens, "prefill and regenerated token counts");

    std::set<int> in_use;
    std::size_t held = 0;
    for (const RunningEntry& e : p.batch) {
      const int i = e.req;
      g.expect(trace.requests[i].id == e.id, "req and id name the same request");
      g.expect((cached[i] == 0) == (fresh.count(i) == 1), "a new batch member was admitted in this step");
      g.expect(e.attend_len == trace.requests[i].prompt_len + generated[i] + 1, "attend_len");
      g.expect(int(e.pages->size()) == (e.attend_len + 15) / 16, "pages == ceil(cached / 16)");
      g.expect(e.pages->size() >= pages[i].size() && std::equal(pages[i].begin(), pages[i].end(), e.pages->begin()),
               "cached tokens stay in their pages");
      for (int page : *e.pages) g.expect(sched.allocator().is_used(page), "held pages are allocated");
      in_use.insert(e.pages->begin(), e.pages->end());
      held += e.pages->size();
      rec.batch.push_back({e.id, e.attend_len});
    }
    g.expect(in_use.size() == held, "no page is shared");
    g.expect(int(held) == p.pages_used && p.pages_used + p.pages_free == cfg.pool_pages, "page counts add up");

    // The gen ranges must write every missing token exactly once and nothing else.
    std::vector<std::vector<int>> written(p.batch.size());
    for (const GenRange& r : p.gen) {
      if (!g.expect(r.slot >= 0 && r.slot < int(p.batch.size()), "gen slot is in the batch")) continue;
      g.expect(r.key == p.batch[r.slot].id, "gen key is the request id");
      for (int t = 0; t < r.count; ++t) written[r.slot].push_back(r.first_tok + t);
    }
    for (std::size_t s = 0; s < p.batch.size(); ++s) {
      std::sort(written[s].begin(), written[s].end());
      std::vector<int> want;
      for (int t = cached[p.batch[s].req]; t < p.batch[s].attend_len; ++t) want.push_back(t);
      g.expect(written[s] == want, "gen writes exactly the missing tokens");
    }

    for (const RunningEntry& e : p.batch) {
      const bool finishes = ++generated[e.req] == trace.requests[e.req].output_len;
      cached[e.req] = finishes ? 0 : e.attend_len;
      pages[e.req] = finishes ? std::vector<int>() : *e.pages;
    }
    out.steps.push_back(rec);
    sched.end_step();
    int resident = 0;
    for (auto& v : pages) resident += int(v.size());
    g.expect(sched.allocator().num_used() == resident, "finished requests free their pages");
  }
  for (int i = 0; i < n; ++i)
    g.expect(generated[i] == trace.requests[i].output_len, "every request generates exactly output_len tokens");
  g.expect(sched.allocator().num_free() == cfg.pool_pages, "no page leaked at the end");
  out.stats = sched.stats();
  return out;
}

Trace make_trace(std::vector<Request> requests) {
  std::sort(requests.begin(), requests.end(), [](const Request& a, const Request& b) {
    return std::make_pair(a.arrival, a.id) < std::make_pair(b.arrival, b.id);
  });
  return {"test", std::move(requests), true};
}

// Each hand-worked schedule must come out of the Scheduler and of the reference simulator,
// so the simulator itself is anchored to the specification.
void check_by_hand(Group& g, const char* what, const SchedulerConfig& cfg, const Trace& trace,
                   const std::vector<StepRecord>& want) {
  g.context = what;
  g.expect(same_steps(run_scheduler(g, cfg, trace).steps, want), "Scheduler matches the hand-worked steps");
  g.expect(same_steps(ReferenceSimulator(cfg, trace).run().steps, want), "reference simulator matches too");
}

// Per-request counts as the --requests-csv file reports them.
struct RequestRow {
  int first_admit_step, finish_step, latency_steps, evictions, regen_tokens;
  bool operator==(const RequestRow& o) const {
    return first_admit_step == o.first_admit_step && finish_step == o.finish_step &&
           latency_steps == o.latency_steps && evictions == o.evictions && regen_tokens == o.regen_tokens;
  }
};

// Latency is finish_step - arrival + 1 (DESIGN.md section 6).
std::vector<RequestRow> request_rows(const Trace& trace, const std::vector<RequestStats>& stats) {
  std::vector<RequestRow> rows;
  for (std::size_t i = 0; i < stats.size() && i < trace.requests.size(); ++i) {
    const RequestStats& s = stats[i];
    rows.push_back({s.first_admit_step, s.finish_step, s.finish_step - trace.requests[i].arrival + 1,
                    s.evictions, s.regen_tokens});
  }
  return rows;
}

int max_evictions(const std::vector<RequestStats>& stats) {
  int m = 0;
  for (const RequestStats& s : stats) m = std::max(m, s.evictions);
  return m;
}

// As check_by_hand, and the per-request rows (in trace order) must match as well.
void check_by_hand(Group& g, const char* what, const SchedulerConfig& cfg, const Trace& trace,
                   const std::vector<StepRecord>& want, const std::vector<RequestRow>& want_rows) {
  g.context = what;
  const Schedule got = run_scheduler(g, cfg, trace), ref = ReferenceSimulator(cfg, trace).run();
  g.expect(same_steps(got.steps, want), "Scheduler matches the hand-worked steps");
  g.expect(same_steps(ref.steps, want), "reference simulator matches too");
  g.expect(request_rows(trace, got.stats) == want_rows, "Scheduler per-request counts match the hand-worked ones");
  g.expect(request_rows(trace, ref.stats) == want_rows, "reference per-request counts match too");
}

void test_scheduler_design_example() {
  Group g("scheduler, worked example from DESIGN.md");
  const int A = 0, B = 1, C = 2;
  const Trace trace = make_trace({{A, 0, 15, 3}, {B, 0, 33, 3}, {C, 0, 10, 3}});
  SchedulerConfig cfg;
  cfg.pool_pages = 5;
  // step, batch (id, tokens attended), evicted, admitted, readmitted, prefill, regen, waiting, used, free
  const StepRecord step0 = {0, {{A, 16}, {B, 34}, {C, 11}}, {}, {A, B, C}, {}, 58, 0, 0, 5, 0};
  const std::vector<StepRecord> newest = {
      step0,
      {1, {{A, 17}, {B, 35}}, {C}, {}, {}, 0, 0, 1, 5, 0},
      {2, {{A, 18}, {B, 36}}, {}, {}, {}, 0, 0, 1, 5, 0},
      {3, {{C, 12}}, {}, {}, {C}, 0, 11, 0, 1, 4},
      {4, {{C, 13}}, {}, {}, {}, 0, 0, 0, 1, 4}};
  check_by_hand(g, "evict-newest", cfg, trace, newest);

  // C is last in the queue order, so it may not push anyone out and nothing changes.
  cfg.evict_on_admit = true;
  check_by_hand(g, "evict-newest, evict_on_admit", cfg, trace, newest);

  cfg.policy = Policy::EvictLargest;
  cfg.evict_on_admit = false;
  check_by_hand(g, "evict-largest", cfg, trace,
                {step0,
                 {1, {{A, 17}, {C, 12}}, {B}, {}, {}, 0, 0, 1, 3, 2},
                 {2, {{A, 18}, {C, 13}}, {}, {}, {}, 0, 0, 1, 3, 2},
                 {3, {{B, 35}}, {}, {}, {B}, 0, 34, 0, 3, 2},
                 {4, {{B, 36}}, {}, {}, {}, 0, 0, 0, 3, 2}});

  cfg.evict_on_admit = true;
  check_by_hand(g, "evict-largest, evict_on_admit", cfg, trace,
                {step0,
                 {1, {{A, 17}, {C, 12}}, {B}, {}, {}, 0, 0, 1, 3, 2},
                 {2, {{A, 18}, {B, 35}}, {C}, {}, {B}, 0, 34, 1, 5, 0},
                 {3, {{B, 36}, {C, 13}}, {}, {}, {C}, 0, 12, 0, 4, 1}});
  g.finish();
}

void test_scheduler_self_eviction() {
  Group g("scheduler, self-eviction and returned pages");
  const int X = 4, Y = 9;
  SchedulerConfig cfg;

  // Pool of 3. X = 17 tokens, Y = 15, output 3 each.
  // Step 0: X attends 18 (2 pages), Y attends 16 (1 page). The pool is full.
  // Step 1: X still has room in its second page. Y has 16 cached tokens and needs a page.
  //         Newest is Y itself, so it leaves with 16 tokens. X runs alone.
  // Step 2: Y would need ceil(17/16) = 2 pages, 1 is free. X finishes.
  // Step 3: Y returns, 16 tokens are written again. Step 4: Y finishes.
  cfg.pool_pages = 3;
  check_by_hand(g, "newest is the requester", cfg, make_trace({{X, 0, 17, 3}, {Y, 0, 15, 3}}),
                {{0, {{X, 18}, {Y, 16}}, {}, {X, Y}, {}, 32, 0, 0, 3, 0},
                 {1, {{X, 19}}, {Y}, {}, {}, 0, 0, 1, 2, 1},
                 {2, {{X, 20}}, {}, {}, {}, 0, 0, 1, 2, 1},
                 {3, {{Y, 17}}, {}, {}, {Y}, 0, 16, 0, 2, 1},
                 {4, {{Y, 18}}, {}, {}, {}, 0, 0, 0, 2, 1}});

  // Pool of 3. X = 31 tokens, output 2. Y = 3 tokens, output 3.
  // Step 0: X attends 32 (2 pages), Y attends 4 (1 page).
  // Step 1: X needs a third page and is the largest, so it evicts itself with 32 tokens.
  // Step 2: X would need ceil(33/16) = 3 pages, 2 are free. Y finishes.
  // Step 3: X returns, 32 tokens are written again, and it finishes.
  cfg.policy = Policy::EvictLargest;
  check_by_hand(g, "largest is the requester", cfg, make_trace({{X, 0, 31, 2}, {Y, 0, 3, 3}}),
                {{0, {{X, 32}, {Y, 4}}, {}, {X, Y}, {}, 34, 0, 0, 3, 0},
                 {1, {{Y, 5}}, {X}, {}, {}, 0, 0, 1, 1, 2},
                 {2, {{Y, 6}}, {}, {}, {}, 0, 0, 1, 1, 2},
                 {3, {{X, 33}}, {}, {}, {X}, 0, 32, 0, 3, 0}});

  // Pool of 4. X = 31 tokens, Y = 15 tokens, output 2 each.
  // Step 0: X attends 32 (2 pages), Y attends 16 (1 page), 1 page free.
  // Step 1: X grows into the last page (3 pages). Then Y needs one and X is the largest: all 3
  //         of its pages come back, including the one it took in this step. Y finishes.
  // Step 2: X returns with 32 tokens written again and finishes.
  cfg.pool_pages = 4;
  check_by_hand(g, "the victim had already grown", cfg, make_trace({{X, 0, 31, 2}, {Y, 0, 15, 2}}),
                {{0, {{X, 32}, {Y, 16}}, {}, {X, Y}, {}, 46, 0, 0, 3, 1},
                 {1, {{Y, 17}}, {X}, {}, {}, 0, 0, 1, 2, 2},
                 {2, {{X, 33}}, {}, {}, {X}, 0, 32, 0, 3, 1}});
  g.finish();
}

void test_scheduler_limits() {
  Group g("scheduler, oversized requests and idle gaps");
  SchedulerConfig cfg;
  cfg.pool_pages = 4;  // 64 tokens
  g.expect(throws<std::invalid_argument>([&] { Scheduler(cfg, make_trace({{0, 0, 1, 1}, {1, 0, 60, 5}})); }),
           "65 tokens do not fit in 4 pages");
  // 60 + 4 = 64 tokens fit exactly. The counter jumps over the idle steps 4 to 99.
  g.context = "exact fit and a jump";
  const Schedule s = run_scheduler(g, cfg, make_trace({{0, 0, 60, 4}, {1, 100, 1, 1}}));
  g.expect(s.steps.size() == 5 && s.steps[3].step == 3 && s.steps[4].step == 100, "jump to the next arrival");
  g.expect(s.stats[0].first_admit_step == 0 && s.stats[0].finish_step == 3, "stats of the first request");
  g.expect(s.stats[1].first_admit_step == 100 && s.stats[1].finish_step == 100, "stats of the second request");
  g.finish();
}

// The new victim rules on one trace where each rule picks a different request.
//
// Pool of 13. Six requests arrive at step 0 and are admitted in id order A..F:
//
//   id  prompt  output  step 0 attends  pages  remaining at step 1
//   A     31      4          32           2         3
//   B      3      2           4           1         1
//   C     50      3          51           4         2
//   D      9      3          10           1         2
//   E     20      4          21           2         3
//   F     40      3          41           3         2
//
// Step 0 fills the pool (2+1+4+1+2+3 = 13), prefill 153. At step 1 only A needs a page
// (32 cached tokens), so one victim is chosen among all six, A included:
//
//   rule      victim  why                                   regen  steps
//   newest      F     latest admission                        41     4
//   oldest      A     earliest admission; A evicts itself     32     5
//   largest     C     4 pages                                 51     4
//   smallest    D     B and D hold 1 page, D is newer         10     4
//   maxrem      E     A and E have 3 left, E is newer         21     5
//   minrem      B     1 left                                   4     4
//   random      mix64(mix64(mix64(S) + 1) + 0) mod 6: S = 1 gives 0 (A), S = 2 gives 3 (D),
//               S = 3 gives 2 (C), so the schedules equal oldest, smallest and largest.
//
// The victim returns at step 2 if its pages are free by then (B finishes at the end of
// step 1 and frees 1 page), with prompt + 1 tokens written again:
//   newest:   step 1 F frees 3, A takes 1 (2 free); B finishes (3 free); step 2 F needs 3.
//   oldest:   step 1 A frees 2 and leaves; B finishes (3 free); step 2 A needs ceil(33/16) = 3.
//             A is now the newest admission and finishes last, at step 4.
//   largest:  step 1 C frees 4, A takes 1 (3 free); B finishes (4 free); step 2 C needs 4.
//   smallest: step 1 D frees 1, A takes it (0 free); B finishes (1 free); step 2 D needs 1.
//   maxrem:   step 1 E frees 2, A takes 1 (1 free); B finishes (2 free); step 2 E needs 2.
//             E finishes alone at step 4.
//   minrem:   step 1 B frees 1, A takes it (0 free); no one finishes at step 1, so B waits
//             until C, D and F finish at step 2 and returns at step 3 with 4 tokens.
void test_scheduler_victim_rules() {
  Group g("scheduler, victim rules worked by hand");
  const int A = 0, B = 1, C = 2, D = 3, E = 4, F = 5;
  const Trace trace = make_trace({{A, 0, 31, 4}, {B, 0, 3, 2}, {C, 0, 50, 3}, {D, 0, 9, 3}, {E, 0, 20, 4}, {F, 0, 40, 3}});
  SchedulerConfig cfg;
  cfg.pool_pages = 13;
  // step, batch (id, tokens attended), evicted, admitted, readmitted, prefill, regen, waiting, used, free
  const StepRecord step0 = {0, {{A, 32}, {B, 4}, {C, 51}, {D, 10}, {E, 21}, {F, 41}}, {}, {A, B, C, D, E, F}, {},
                            153, 0, 0, 13, 0};
  // first admission, finish, latency, evictions, regenerated tokens; for A..F
  const RequestRow a3 = {0, 3, 4, 0, 0}, b1 = {0, 1, 2, 0, 0}, c2 = {0, 2, 3, 0, 0}, d2 = {0, 2, 3, 0, 0},
                   e3 = {0, 3, 4, 0, 0}, f2 = {0, 2, 3, 0, 0};

  const std::vector<StepRecord> newest = {
      step0,
      {1, {{A, 33}, {B, 5}, {C, 52}, {D, 11}, {E, 22}}, {F}, {}, {}, 0, 0, 1, 11, 2},
      {2, {{A, 34}, {C, 53}, {D, 12}, {E, 23}, {F, 42}}, {}, {}, {F}, 0, 41, 0, 13, 0},
      {3, {{A, 35}, {E, 24}, {F, 43}}, {}, {}, {}, 0, 0, 0, 8, 5}};
  const std::vector<RequestRow> newest_rows = {a3, b1, c2, d2, e3, {0, 3, 4, 1, 41}};

  const std::vector<StepRecord> oldest = {
      step0,
      {1, {{B, 5}, {C, 52}, {D, 11}, {E, 22}, {F, 42}}, {A}, {}, {}, 0, 0, 1, 11, 2},
      {2, {{C, 53}, {D, 12}, {E, 23}, {F, 43}, {A, 33}}, {}, {}, {A}, 0, 32, 0, 13, 0},
      {3, {{E, 24}, {A, 34}}, {}, {}, {}, 0, 0, 0, 5, 8},
      {4, {{A, 35}}, {}, {}, {}, 0, 0, 0, 3, 10}};
  const std::vector<RequestRow> oldest_rows = {{0, 4, 5, 1, 32}, b1, c2, d2, e3, f2};

  const std::vector<StepRecord> largest = {
      step0,
      {1, {{A, 33}, {B, 5}, {D, 11}, {E, 22}, {F, 42}}, {C}, {}, {}, 0, 0, 1, 10, 3},
      {2, {{A, 34}, {D, 12}, {E, 23}, {F, 43}, {C, 52}}, {}, {}, {C}, 0, 51, 0, 13, 0},
      {3, {{A, 35}, {E, 24}, {C, 53}}, {}, {}, {}, 0, 0, 0, 9, 4}};
  const std::vector<RequestRow> largest_rows = {a3, b1, {0, 3, 4, 1, 51}, d2, e3, f2};

  const std::vector<StepRecord> smallest = {
      step0,
      {1, {{A, 33}, {B, 5}, {C, 52}, {E, 22}, {F, 42}}, {D}, {}, {}, 0, 0, 1, 13, 0},
      {2, {{A, 34}, {C, 53}, {E, 23}, {F, 43}, {D, 11}}, {}, {}, {D}, 0, 10, 0, 13, 0},
      {3, {{A, 35}, {E, 24}, {D, 12}}, {}, {}, {}, 0, 0, 0, 6, 7}};
  const std::vector<RequestRow> smallest_rows = {a3, b1, c2, {0, 3, 4, 1, 10}, e3, f2};

  const std::vector<StepRecord> maxrem = {
      step0,
      {1, {{A, 33}, {B, 5}, {C, 52}, {D, 11}, {F, 42}}, {E}, {}, {}, 0, 0, 1, 12, 1},
      {2, {{A, 34}, {C, 53}, {D, 12}, {F, 43}, {E, 22}}, {}, {}, {E}, 0, 21, 0, 13, 0},
      {3, {{A, 35}, {E, 23}}, {}, {}, {}, 0, 0, 0, 5, 8},
      {4, {{E, 24}}, {}, {}, {}, 0, 0, 0, 2, 11}};
  const std::vector<RequestRow> maxrem_rows = {a3, b1, c2, d2, {0, 4, 5, 1, 21}, f2};

  const std::vector<StepRecord> minrem = {
      step0,
      {1, {{A, 33}, {C, 52}, {D, 11}, {E, 22}, {F, 42}}, {B}, {}, {}, 0, 0, 1, 13, 0},
      {2, {{A, 34}, {C, 53}, {D, 12}, {E, 23}, {F, 43}}, {}, {}, {}, 0, 0, 1, 13, 0},
      {3, {{A, 35}, {E, 24}, {B, 5}}, {}, {}, {B}, 0, 4, 0, 6, 7}};
  const std::vector<RequestRow> minrem_rows = {a3, {0, 3, 4, 1, 4}, c2, d2, e3, f2};

  cfg.policy = Policy::EvictNewest;
  check_by_hand(g, "newest", cfg, trace, newest, newest_rows);
  cfg.policy = Policy::EvictOldest;
  check_by_hand(g, "oldest", cfg, trace, oldest, oldest_rows);
  cfg.policy = Policy::EvictLargest;
  check_by_hand(g, "largest", cfg, trace, largest, largest_rows);
  cfg.policy = Policy::EvictSmallest;
  check_by_hand(g, "smallest", cfg, trace, smallest, smallest_rows);
  cfg.policy = Policy::EvictMaxRemaining;
  check_by_hand(g, "maxrem", cfg, trace, maxrem, maxrem_rows);
  cfg.policy = Policy::EvictMinRemaining;
  check_by_hand(g, "minrem", cfg, trace, minrem, minrem_rows);

  // The hash values were computed once with mix64 and are pinned here.
  g.context = "random hash";
  g.expect(ref_random_index(1, 1, 0, 6) == 0 && ref_random_index(2, 1, 0, 6) == 3 && ref_random_index(3, 1, 0, 6) == 2,
           "mix64(mix64(mix64(S) + 1) + 0) mod 6 for S = 1, 2, 3");
  cfg.policy = Policy::EvictRandom;
  cfg.policy_seed = 1;
  check_by_hand(g, "random, seed 1 picks A", cfg, trace, oldest, oldest_rows);
  cfg.policy_seed = 2;
  check_by_hand(g, "random, seed 2 picks D", cfg, trace, smallest, smallest_rows);
  cfg.policy_seed = 3;
  check_by_hand(g, "random, seed 3 picks C", cfg, trace, largest, largest_rows);
  // The page-shuffling seed must not change the random choice.
  cfg.seed = 12345;
  cfg.placement = Placement::Shuffled;
  check_by_hand(g, "random, seed 3, other page seed", cfg, trace, largest, largest_rows);
  g.finish();
}

void test_scheduler_watermark() {
  Group g("scheduler, admission watermark worked by hand");
  SchedulerConfig cfg;

  // Pool of 3, evict-newest. X = 17 tokens, Y = 15, output 3 each. Without a watermark this
  // is the "newest is the requester" case above: 5 steps, Y evicted once, 16 tokens
  // regenerated. With F = 0.1, W = ceil(0.3) = 1:
  // Step 0: X needs ceil(18/16) = 2 pages, 3 - 2 = 1 >= 1, admitted. Y needs 1, 1 - 1 = 0 < 1,
  //         so Y waits.
  // Steps 1-2: X runs alone (19 and 20 tokens, still 2 pages); Y still does not fit. X finishes.
  // Step 3: 3 free, 3 - 1 = 2 >= 1, Y admitted with 15 tokens (prefill, not regeneration).
  // Step 4: Y has 16 cached tokens and grows into a second page. Step 5: Y finishes.
  // 6 steps, no eviction, nothing regenerated.
  const int X = 4, Y = 9;
  const Trace pair = make_trace({{X, 0, 17, 3}, {Y, 0, 15, 3}});
  const std::vector<StepRecord> waits = {{0, {{X, 18}}, {}, {X}, {}, 17, 0, 1, 2, 1},
                                         {1, {{X, 19}}, {}, {}, {}, 0, 0, 1, 2, 1},
                                         {2, {{X, 20}}, {}, {}, {}, 0, 0, 1, 2, 1},
                                         {3, {{Y, 16}}, {}, {Y}, {}, 15, 0, 0, 1, 2},
                                         {4, {{Y, 17}}, {}, {}, {}, 0, 0, 0, 2, 1},
                                         {5, {{Y, 18}}, {}, {}, {}, 0, 0, 0, 2, 1}};
  const std::vector<RequestRow> waits_rows = {{0, 2, 3, 0, 0}, {3, 5, 6, 0, 0}};
  cfg.pool_pages = 3;
  cfg.watermark = 0.0;
  check_by_hand(g, "pool 3, F = 0 (as before)", cfg, pair,
                {{0, {{X, 18}, {Y, 16}}, {}, {X, Y}, {}, 32, 0, 0, 3, 0},
                 {1, {{X, 19}}, {Y}, {}, {}, 0, 0, 1, 2, 1},
                 {2, {{X, 20}}, {}, {}, {}, 0, 0, 1, 2, 1},
                 {3, {{Y, 17}}, {}, {}, {Y}, 0, 16, 0, 2, 1},
                 {4, {{Y, 18}}, {}, {}, {}, 0, 0, 0, 2, 1}},
                {{0, 2, 3, 0, 0}, {0, 4, 5, 1, 16}});
  cfg.watermark = 0.1;
  check_by_hand(g, "pool 3, F = 0.1, Y waits", cfg, pair, waits, waits_rows);
  // vLLM's default fraction: ceil(0.01 * 3) = 1 page, the same schedule.
  cfg.watermark = 0.01;
  check_by_hand(g, "pool 3, F = 0.01, Y waits", cfg, pair, waits, waits_rows);
  // Nothing is evicted, so the victim rule and evict_on_admit make no difference.
  cfg.policy = Policy::EvictLargest;
  cfg.evict_on_admit = true;
  check_by_hand(g, "pool 3, F = 0.01, largest, on admit", cfg, pair, waits, waits_rows);

  // Growth ignores the watermark. Pool of 4, F = 0.5, W = 2. X (id 0) = 15 tokens, output 3;
  // Y (id 1) = 1 token, output 3, both at step 0; Z (id 2) = 1 token, output 1, at step 1.
  // Step 0: X needs 1, 4 - 1 = 3 >= 2; Y needs 1, 3 - 1 = 2 >= 2. Both admitted, 2 free.
  // Step 1: X has 16 cached tokens and takes a page, leaving 1 free, below W. Z needs 1 and
  //         1 - 1 = 0 < 2, so Z waits.
  // Step 2: the same; X and Y finish. Step 3: 4 free, Z is admitted and finishes.
  // With F = 0, Z is admitted at step 1 into the last page and the trace ends at step 2.
  const Trace three = make_trace({{0, 0, 15, 3}, {1, 0, 1, 3}, {2, 1, 1, 1}});
  cfg = SchedulerConfig();
  cfg.pool_pages = 4;
  cfg.watermark = 0.5;
  check_by_hand(g, "growth below the watermark, F = 0.5", cfg, three,
                {{0, {{0, 16}, {1, 2}}, {}, {0, 1}, {}, 16, 0, 0, 2, 2},
                 {1, {{0, 17}, {1, 3}}, {}, {}, {}, 0, 0, 1, 3, 1},
                 {2, {{0, 18}, {1, 4}}, {}, {}, {}, 0, 0, 1, 3, 1},
                 {3, {{2, 2}}, {}, {2}, {}, 1, 0, 0, 1, 3}},
                {{0, 2, 3, 0, 0}, {0, 2, 3, 0, 0}, {3, 3, 3, 0, 0}});
  cfg.watermark = 0.0;
  check_by_hand(g, "growth below the watermark, F = 0", cfg, three,
                {{0, {{0, 16}, {1, 2}}, {}, {0, 1}, {}, 16, 0, 0, 2, 2},
                 {1, {{0, 17}, {1, 3}, {2, 2}}, {}, {2}, {}, 1, 0, 0, 4, 0},
                 {2, {{0, 18}, {1, 4}}, {}, {}, {}, 0, 0, 0, 3, 1}},
                {{0, 2, 3, 0, 0}, {0, 2, 3, 0, 0}, {1, 1, 1, 0, 0}});

  // The DESIGN.md example (pool 5, A = 15, B = 33, C = 10, output 3) with F = 0.2, W = 1.
  // Step 0: A needs 1 (5 - 1 = 4 >= 1), B needs 3 (4 - 3 = 1 >= 1), C needs 1 (1 - 1 = 0 < 1)
  //         and waits. With evict_on_admit no running request arrived after C, so nothing
  //         changes.
  // Step 1: A grows into the last free page. Step 2: A and B finish. Steps 3-5: C alone.
  // 6 steps and no eviction, against 5 steps and 11 (newest) or 34 (largest) tokens
  // regenerated without the watermark.
  const int A = 0, B = 1, C = 2;
  const Trace example = make_trace({{A, 0, 15, 3}, {B, 0, 33, 3}, {C, 0, 10, 3}});
  const std::vector<StepRecord> example_steps = {{0, {{A, 16}, {B, 34}}, {}, {A, B}, {}, 48, 0, 1, 4, 1},
                                                 {1, {{A, 17}, {B, 35}}, {}, {}, {}, 0, 0, 1, 5, 0},
                                                 {2, {{A, 18}, {B, 36}}, {}, {}, {}, 0, 0, 1, 5, 0},
                                                 {3, {{C, 11}}, {}, {C}, {}, 10, 0, 0, 1, 4},
                                                 {4, {{C, 12}}, {}, {}, {}, 0, 0, 0, 1, 4},
                                                 {5, {{C, 13}}, {}, {}, {}, 0, 0, 0, 1, 4}};
  const std::vector<RequestRow> example_rows = {{0, 2, 3, 0, 0}, {0, 2, 3, 0, 0}, {3, 5, 6, 0, 0}};
  cfg = SchedulerConfig();
  cfg.pool_pages = 5;
  cfg.watermark = 0.2;
  for (const PolicyInfo& p : kAllPolicies)
    for (bool on_admit : {false, true}) {
      cfg.policy = p.policy;
      cfg.evict_on_admit = on_admit;
      const std::string what = std::string("DESIGN.md example, F = 0.2, ") + p.name + (on_admit ? ", on admit" : "");
      check_by_hand(g, what.c_str(), cfg, example, example_steps, example_rows);
    }
  g.finish();
}

// W = ceil(F * pool), the limits on F, and the refusal of requests that cannot fit beside W.
void test_scheduler_watermark_rules() {
  Group g("scheduler, watermark pages and limits");
  struct Case {
    double fraction;
    int pool, pages;
  };
  const Case cases[] = {{0.0, 1, 0},     {0.0, 1000, 0},   {0.01, 1, 1},    {0.01, 100, 1},  {0.01, 101, 2},
                        {0.01, 256, 3},  {0.01, 512, 6},   {0.01, 1024, 11}, {0.1, 3, 1},    {0.1, 10, 1},
                        {0.1, 30, 3},    {0.07, 100, 7},   {0.3, 10, 3},    {0.2, 5, 1},     {0.5, 4, 2},
                        {0.999, 10, 10}, {0.25, 0, 0}};
  for (const Case& c : cases) {
    g.context = "F = " + std::to_string(c.fraction) + ", pool " + std::to_string(c.pool);
    g.expect(watermark_pages(c.fraction, c.pool) == c.pages, "watermark_pages is ceil(F * pool)");
    g.expect(ref_watermark_pages(c.fraction, c.pool) == c.pages, "the test's own ceil agrees");
  }

  g.context = "limits";
  const Trace small = make_trace({{0, 0, 1, 1}});
  for (double bad : {-0.01, 1.0, 1.5, std::numeric_limits<double>::quiet_NaN()}) {
    SchedulerConfig cfg;
    cfg.pool_pages = 4;
    cfg.watermark = bad;
    g.expect(throws<std::invalid_argument>([&] { Scheduler(cfg, small); }), "F outside [0, 1) is refused");
  }
  // 60 + 4 = 64 tokens need all 4 pages. That fits with F = 0, but with W = 1 the request
  // could never be admitted, so the trace is refused instead of waiting for ever.
  const Trace exact = make_trace({{0, 0, 60, 4}});
  SchedulerConfig cfg;
  cfg.pool_pages = 4;
  g.expect(!throws<std::invalid_argument>([&] { Scheduler(cfg, exact); }), "exact fit with F = 0");
  cfg.watermark = 0.01;
  g.expect(throws<std::invalid_argument>([&] { Scheduler(cfg, exact); }), "exact fit plus W = 1 is refused");
  cfg.pool_pages = 5;
  g.expect(!throws<std::invalid_argument>([&] { Scheduler(cfg, exact); }), "4 pages + W = 1 fit in 5");
  g.finish();
}

// One random trace and pool, as used by the differential tests. The pool is enlarged until
// the largest request fits beside the watermark; with F = 0 nothing is enlarged, so the
// traces and pools are those the test used before the watermark existed.
Trace random_trace(Rng& rng, int t, SchedulerConfig& cfg) {
  const int n = rng.range(1, 14), last_arrival = rng.range(0, 40);
  std::vector<Request> reqs;
  int largest = 0;
  for (int i = 0; i < n; ++i) {
    // Distinct ids that are neither the trace index nor in arrival order.
    reqs.push_back({(i * 5 + 3) % 17 + 100, rng.range(0, last_arrival), rng.range(1, 70), rng.range(1, 40)});
    largest = std::max(largest, (reqs.back().prompt_len + reqs.back().output_len + 15) / 16);
  }
  cfg.pool_pages = largest + rng.range(0, 12);
  while (largest + ref_watermark_pages(cfg.watermark, cfg.pool_pages) > cfg.pool_pages) ++cfg.pool_pages;
  cfg.max_running = t % 3 ? 256 : rng.range(1, 5);
  cfg.placement = t % 2 ? Placement::Shuffled : Placement::Ordered;
  return make_trace(reqs);
}

// Defaults are unchanged: newest, no watermark, and options that do not apply have no effect.
void test_scheduler_defaults() {
  Group g("scheduler, defaults and policy names");
  const SchedulerConfig d;
  g.expect(d.policy == Policy::EvictNewest && d.watermark == 0.0 && !d.evict_on_admit && d.max_running == 256 &&
               d.placement == Placement::Ordered,
           "default config: newest, F = 0, no eviction at admission");
  for (const PolicyInfo& p : kAllPolicies) {
    g.context = p.name;
    Policy parsed = p.policy == Policy::EvictNewest ? Policy::EvictLargest : Policy::EvictNewest;
    g.expect(parse_policy(p.name, parsed) && parsed == p.policy, "parse_policy");
    g.expect(std::string(policy_name(p.policy)) == p.name, "policy_name");
  }
  g.context = "unknown names";
  Policy parsed = Policy::EvictNewest;
  g.expect(!parse_policy("lru", parsed) && !parse_policy("", parsed) && !parse_policy("Newest", parsed),
           "unknown names are rejected");

  // For every rule except random, policy_seed and the page seed change nothing; neither does
  // writing F = 0 explicitly. Random depends on its seed and only on its seed.
  Rng rng(77);
  int random_differs = 0, random_not_newest = 0;
  for (int t = 0; t < 300; ++t) {
    SchedulerConfig base;
    const Trace trace = random_trace(rng, t, base);
    g.context = "trace " + std::to_string(t);
    auto steps_of = [&](Policy policy, std::uint64_t policy_seed, std::uint64_t page_seed) {
      SchedulerConfig cfg = base;
      cfg.policy = policy;
      cfg.policy_seed = policy_seed;
      cfg.seed = page_seed;
      cfg.watermark = 0.0;
      return run_scheduler(g, cfg, trace).steps;
    };
    for (const PolicyInfo& p : kAllPolicies) {
      if (p.policy == Policy::EvictRandom) continue;
      g.expect(steps_of(p.policy, 1, 1) == steps_of(p.policy, 999, 31), "policy_seed and page seed change nothing");
    }
    g.expect(steps_of(Policy::EvictRandom, 5, 1) == steps_of(Policy::EvictRandom, 5, 31),
             "the page seed does not change the random choice");
    random_differs += steps_of(Policy::EvictRandom, 5, 1) != steps_of(Policy::EvictRandom, 6, 1);
    random_not_newest += steps_of(Policy::EvictRandom, 5, 1) != steps_of(Policy::EvictNewest, 5, 1);
  }
  g.context = "random";
  g.expect(random_differs > 10, "a different policy_seed changes some random schedules");
  g.expect(random_not_newest > 10, "random is not evict-newest");
  g.finish();
}

void test_scheduler_random() {
  constexpr int kTraces = 3000;
  for (const PolicyInfo& p : kAllPolicies)
    for (bool evict_on_admit : {false, true})
      for (double watermark : {0.0, 0.01, 0.1}) {
        char name[96];
        std::snprintf(name, sizeof name, "scheduler, %d random traces, %s%s, F=%.2f", kTraces, p.name,
                      evict_on_admit ? ", on admit" : "", watermark);
        Group g(name);
        Rng rng(2026);
        long long evictions = 0;
        for (int t = 0; t < kTraces; ++t) {
          g.context = "trace " + std::to_string(t);
          SchedulerConfig cfg;
          cfg.policy = p.policy;
          cfg.evict_on_admit = evict_on_admit;
          cfg.watermark = watermark;
          cfg.policy_seed = std::uint64_t(t) * 7919 + 1;  // used by random only
          const Trace trace = random_trace(rng, t, cfg);
          const Schedule got = run_scheduler(g, cfg, trace), want = ReferenceSimulator(cfg, trace).run();
          g.expect(same_steps(got.steps, want.steps), "schedule equals the reference simulator's");
          if (!g.expect(got.stats.size() == want.stats.size(), "one stats entry per request")) continue;
          g.expect(request_rows(trace, got.stats) == request_rows(trace, want.stats),
                   "request stats equal the reference simulator's");
          g.expect(max_evictions(got.stats) == max_evictions(want.stats), "max evictions per request");
          for (const RequestStats& s : want.stats) evictions += s.evictions;
        }
        // A watermark exists to prevent evictions: about 2,300-2,600 remain at F = 0.01 and
        // 1,700-1,900 at F = 0.1 without eviction at admission, against 4,000-4,800 at F = 0.
        g.expect(evictions > (watermark == 0.0 ? kTraces : kTraces / 2), "the traces cause plenty of evictions");
        g.finish();
      }
}

// ---------------------------------------------------------------------------------------
// Traces

std::string scratch_path;  // next to the test binary, so the source tree stays clean

Trace load_text(const std::string& text) {
  std::ofstream(scratch_path, std::ios::binary) << text;
  return load_trace(scratch_path);
}

bool same_requests(const std::vector<Request>& a, const std::vector<Request>& b) {
  return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](const Request& x, const Request& y) {
    return x.id == y.id && x.arrival == y.arrival && x.prompt_len == y.prompt_len && x.output_len == y.output_len;
  });
}

void test_trace_parsing() {
  Group g("trace parsing");
  Trace t = load_text("# a comment\n# seed=1\nid,arrival,prompt_len,output_len\n"
                      "7,4,10,20\n# in the middle\n3,4,11,21\n5,0,12,22\n");
  g.expect(t.has_arrivals, "arrival column found");
  g.expect(same_requests(t.requests, {{5, 0, 12, 22}, {3, 4, 11, 21}, {7, 4, 10, 20}}), "sorted by (arrival, id)");

  t = load_text("id,prompt_len,output_len,turns\n0,22,120,1\n1,1221,310,5\n");
  g.expect(!t.has_arrivals && t.requests.size() == 2 && t.requests[1].prompt_len == 1221 &&
               t.requests[1].output_len == 310, "no arrival column, extra column ignored");
  t = load_text("turns,output_len,id,arrival,prompt_len\n9,1,2,3,4\n");
  g.expect(same_requests(t.requests, {{2, 3, 4, 1}}), "columns are found by name");

  const std::string head = "id,arrival,prompt_len,output_len\n0,0,5,5\n";  // the bad line is line 3
  const std::vector<std::pair<const char*, std::string>> bad = {
      {"missing field", "1,0,5\n"},        {"not a number", "1,0,abc,5\n"}, {"trailing text", "1,0,5x,5\n"},
      {"empty field", "1,0,,5\n"},         {"zero prompt", "1,0,0,5\n"},    {"zero output", "1,0,5,0\n"},
      {"negative prompt", "1,0,-5,5\n"},
      {"duplicate id", "0,1,5,5\n"},
      {"negative arrival", "1,-1,5,5\n"}};
  for (const auto& b : bad) {
    g.context = b.first;
    std::string message;
    try {
      load_text(head + b.second);
    } catch (const std::runtime_error& e) {
      message = e.what();
    }
    g.expect(!message.empty(), "malformed line is rejected");
    // Drop the path, which could contain a 3 itself.
    const std::size_t at = message.find(scratch_path);
    if (at != std::string::npos) message.erase(at, scratch_path.size());
    g.expect(message.find('3') != std::string::npos, "the message has the line number");
  }
  g.context = "files";
  g.expect(throws<std::runtime_error>([] { load_text("id,arrival,prompt_len\n1,0,5\n"); }), "missing column");
  g.expect(throws<std::runtime_error>([] { load_text("# only a comment\n"); }), "no header");
  std::remove(scratch_path.c_str());
  g.expect(throws<std::runtime_error>([] { load_trace(scratch_path); }), "missing file");
  g.finish();
}

void test_trace_arrivals() {
  Group g("Poisson arrivals and drop_oversized");
  const int n = 20000;
  const double rate = 2.0;
  std::vector<Request> reqs;
  for (int i = 0; i < n; ++i) reqs.push_back({i, 0, 1 + i % 100, 1 + i % 7});
  const Trace base{"t", reqs, false};
  Trace a = base, b = base, c = base;
  assign_arrivals(a, rate, 5);
  assign_arrivals(b, rate, 5);
  assign_arrivals(c, rate, 6);
  g.expect(a.has_arrivals, "has_arrivals is set");
  g.expect(same_requests(a.requests, b.requests), "same seed, same arrivals");
  g.expect(!same_requests(a.requests, c.requests), "different seed, different arrivals");

  std::vector<char> seen(n, 0);
  bool sorted = true, kept = true;
  for (int i = 0; i < n; ++i) {
    const Request& r = a.requests[i];
    if (i > 0) {
      const Request& prev = a.requests[i - 1];
      sorted &= std::make_pair(prev.arrival, prev.id) < std::make_pair(r.arrival, r.id);
    }
    kept &= r.arrival >= 0 && !seen[r.id] && r.prompt_len == 1 + r.id % 100 && r.output_len == 1 + r.id % 7;
    seen[r.id] = 1;
  }
  g.expect(sorted, "sorted by (arrival, id)");
  g.expect(kept, "ids and lengths are unchanged");

  // Counts per step of a Poisson process have mean and variance equal to the rate. With
  // about 10000 steps both are within a few percent.
  const int steps = a.requests.back().arrival + 1;
  std::vector<int> per_step(steps, 0);
  for (const Request& r : a.requests) ++per_step[r.arrival];
  const double mean = double(n) / steps;
  double var = 0.0;
  for (int k : per_step) var += (k - mean) * (k - mean) / steps;
  g.expect(std::fabs(mean / rate - 1.0) < 0.05, "mean arrivals per step equal the rate");
  g.expect(std::fabs(var / rate - 1.0) < 0.10, "variance of arrivals per step equals the rate");

  Trace t = make_trace({{0, 0, 60, 4}, {1, 0, 60, 5}, {2, 1, 1, 1}, {3, 2, 5, 600}});
  g.expect(drop_oversized(t, 4) == 2, "two requests need more than 4 pages");
  g.expect(same_requests(t.requests, {{0, 0, 60, 4}, {2, 1, 1, 1}}), "the others stay, in order");
  g.expect(drop_oversized(t, 4) == 0 && t.requests.size() == 2, "nothing left to drop");
  g.finish();
}

}  // namespace

int main(int, char** argv) {
  scratch_path = std::string(argv[0]) + ".trace.csv";
  print_tolerance();
  try {
    test_half();
    test_generator_values();
    test_generator_placement();
    test_attention();
    test_allocator_random();
    test_allocator_rules();
    test_scheduler_design_example();
    test_scheduler_self_eviction();
    test_scheduler_limits();
    test_scheduler_victim_rules();
    test_scheduler_watermark();
    test_scheduler_watermark_rules();
    test_scheduler_defaults();
    test_scheduler_random();
    test_trace_parsing();
    test_trace_arrivals();
  } catch (const std::exception& e) {
    std::printf("FAIL: unexpected exception: %s\n", e.what());
    return 1;
  }
  return report_totals();
}
