// Trace replay: runs the scheduler step by step and hands every step to an executor
// (the GPU, or nothing for a simulate-only run). See docs/DESIGN.md sections 4, 6 and 7.
#include <algorithm>
#include <chrono>
#include <climits>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__linux__)
#include <unistd.h>
#endif

#include "config.h"
#include "executor.h"
#include "scheduler.h"
#include "trace.h"

namespace {

using Clock = std::chrono::steady_clock;
double micros(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::micro>(b - a).count();
}

struct UsageError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

const char* kHelp =
    "replay: replay a request trace through the paged KV-cache scheduler\n"
    "\n"
    "usage: replay --trace F --policy P --pool-pages N [options]\n"
    "\n"
    "  --trace F             trace CSV (id,prompt_len,output_len[,arrival])\n"
    "  --policy P            eviction victim rule:\n"
    "                          newest    latest admission\n"
    "                          largest   most pages (newest on ties)\n"
    "                          oldest    earliest admission\n"
    "                          smallest  fewest pages (newest on ties)\n"
    "                          random    seeded hash of (policy seed, step, evictions so far)\n"
    "                          maxrem    oracle bound: most output tokens left (newest on ties)\n"
    "                          minrem    oracle bound: fewest output tokens left (newest on ties)\n"
    "  --pool-pages N        pages in the pool; 0 = enough for every request at once\n"
    "  --executor gpu|sim    gpu runs attention (default); sim only runs the scheduler\n"
    "  --kernel K            basic | opt | splitk (default splitk), gpu executor only\n"
    "  --chunk N             split-K chunk length in tokens, a multiple of 64 (default 128)\n"
    "  --heads N             attention heads, default 32\n"
    "  --max-running N       cap on the batch size, default 256\n"
    "  --placement P         ordered (default) or shuffled page ids\n"
    "  --evict-on-admit      let the queue head evict later arrivals (ablation)\n"
    "  --watermark F         admit a waiting request only if F * pool pages (rounded up) stay\n"
    "                        free after it, 0 <= F < 1 (default 0); growth ignores it\n"
    "  --rate R              Poisson arrivals, R requests per step; replaces trace arrivals\n"
    "                        and is required if the trace has no arrival column\n"
    "  --arrival-seed S      seed for the arrivals (default 1)\n"
    "  --data-seed S         seed for the synthetic Q/K/V values (default 1)\n"
    "  --page-seed S         seed for shuffled page placement (default 1)\n"
    "  --policy-seed S       seed for --policy random (default 1); separate from --page-seed\n"
    "  --fit-pages N         drop requests needing more than N pages (default: the pool size)\n"
    "  --steps-csv F         write one row per step to F\n"
    "  --requests-csv F      write one row per request to F (admission, finish, evictions)\n"
    "  --summary-csv F       append one summary row to F\n"
    "  --log-every N         print a readable line every N steps and for every eviction\n"
    "  --checksum            compute an output checksum (gpu executor copies outputs back)\n";

struct Options {
  std::string trace, policy, executor = "gpu", kernel = "splitk", placement = "ordered";
  std::string steps_csv, summary_csv, requests_csv;
  int pool_pages = -1;  // -1: not given
  int chunk = 128, heads = cpa::kDefaultHeads, max_running = 256;
  int fit_pages = -1;   // -1: not given
  int log_every = 0;
  bool evict_on_admit = false, checksum = false, rate_set = false;
  double rate = 0, watermark = 0;
  std::uint64_t arrival_seed = 1, data_seed = 1, page_seed = 1, policy_seed = 1;
  cpa::Policy policy_kind = cpa::Policy::EvictNewest;  // parsed from `policy`
};

int parse_int(const std::string& opt, const std::string& v, int min_value) {
  char* end = nullptr;
  errno = 0;
  const long x = std::strtol(v.c_str(), &end, 10);
  if (v.empty() || *end != '\0' || errno == ERANGE || x > INT_MAX)
    throw UsageError(opt + " needs an integer, got '" + v + "'");
  if (x < min_value) throw UsageError(opt + " must be at least " + std::to_string(min_value));
  return int(x);
}

std::uint64_t parse_u64(const std::string& opt, const std::string& v) {
  char* end = nullptr;
  errno = 0;
  const unsigned long long x = std::strtoull(v.c_str(), &end, 10);
  if (v.empty() || v[0] == '-' || *end != '\0' || errno == ERANGE)
    throw UsageError(opt + " needs a non-negative integer, got '" + v + "'");
  return x;
}

// Returns false if --help was requested.
bool parse_args(int argc, char** argv, Options& o) {
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto value = [&]() -> std::string {
      if (i + 1 >= argc) throw UsageError(a + " needs a value");
      return argv[++i];
    };
    if (a == "--help" || a == "-h") return false;
    else if (a == "--trace") o.trace = value();
    else if (a == "--policy") o.policy = value();
    else if (a == "--pool-pages") o.pool_pages = parse_int(a, value(), 0);
    else if (a == "--executor") o.executor = value();
    else if (a == "--kernel") o.kernel = value();
    else if (a == "--chunk") o.chunk = parse_int(a, value(), 1);
    else if (a == "--heads") o.heads = parse_int(a, value(), 1);
    else if (a == "--max-running") o.max_running = parse_int(a, value(), 1);
    else if (a == "--placement") o.placement = value();
    else if (a == "--evict-on-admit") o.evict_on_admit = true;
    else if (a == "--rate") {
      const std::string v = value();
      char* end = nullptr;
      o.rate = std::strtod(v.c_str(), &end);
      if (v.empty() || *end != '\0' || !(o.rate > 0) || !std::isfinite(o.rate))
        throw UsageError("--rate needs a positive number, got '" + v + "'");
      o.rate_set = true;
    }
    else if (a == "--arrival-seed") o.arrival_seed = parse_u64(a, value());
    else if (a == "--data-seed") o.data_seed = parse_u64(a, value());
    else if (a == "--page-seed") o.page_seed = parse_u64(a, value());
    else if (a == "--policy-seed") o.policy_seed = parse_u64(a, value());
    else if (a == "--watermark") {
      const std::string v = value();
      char* end = nullptr;
      o.watermark = std::strtod(v.c_str(), &end);
      if (v.empty() || *end != '\0' || !(o.watermark >= 0.0 && o.watermark < 1.0))
        throw UsageError("--watermark needs a number with 0 <= F < 1, got '" + v + "'");
    }
    else if (a == "--fit-pages") o.fit_pages = parse_int(a, value(), 1);
    else if (a == "--steps-csv") o.steps_csv = value();
    else if (a == "--requests-csv") o.requests_csv = value();
    else if (a == "--summary-csv") o.summary_csv = value();
    else if (a == "--log-every") o.log_every = parse_int(a, value(), 1);
    else if (a == "--checksum") o.checksum = true;
    else throw UsageError("unknown option '" + a + "'");
  }
  if (o.trace.empty()) throw UsageError("--trace is required");
  if (!cpa::parse_policy(o.policy, o.policy_kind))
    throw UsageError("--policy must be newest, largest, oldest, smallest, random, maxrem or minrem");
  if (o.pool_pages < 0) throw UsageError("--pool-pages is required (0 means unlimited)");
  if (o.executor != "gpu" && o.executor != "sim") throw UsageError("--executor must be gpu or sim");
  if (o.kernel != "basic" && o.kernel != "opt" && o.kernel != "splitk")
    throw UsageError("--kernel must be basic, opt or splitk");
  if (o.chunk % 64 != 0) throw UsageError("--chunk must be a multiple of 64");
  if (o.placement != "ordered" && o.placement != "shuffled")
    throw UsageError("--placement must be ordered or shuffled");
  return true;
}

// ---- metadata -------------------------------------------------------------------------

std::string one_line(std::string s) {  // keeps free text from breaking CSV fields
  for (char& c : s)
    if (c == ',' || c == '\n' || c == '\r') c = c == ',' ? ';' : ' ';
  return s.empty() ? "none" : s;
}

std::string env_or_none(const char* name) {
  const char* v = std::getenv(name);
  return v && *v ? one_line(v) : "none";
}

std::string cpu_model() {
  std::ifstream in("/proc/cpuinfo");
  std::string line;
  while (std::getline(in, line))
    if (line.compare(0, 10, "model name") == 0 && line.find(':') != std::string::npos)
      return one_line(line.substr(line.find(':') + 2));
  return "none";
}

std::string loadavg() {
  std::ifstream in("/proc/loadavg");
  std::string one;
  return (in >> one) ? one : "none";
}

std::string host_name() {
#if defined(__linux__)
  char buf[256] = {0};
  if (gethostname(buf, sizeof buf - 1) == 0 && buf[0]) return one_line(buf);
#endif
  const std::string h = env_or_none("HOSTNAME");
  return h != "none" ? h : env_or_none("COMPUTERNAME");
}

std::string utc_date() {
  const std::time_t now = std::time(nullptr);
  char buf[32];
  std::strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&now));
  return buf;
}

void write_metadata(std::ostream& out, const std::string& gpu, std::uint64_t seed, const std::string& args) {
  out << "# gpu=" << gpu << "\n"
      << "# driver=" << env_or_none("CPA_GPU_DRIVER") << "\n"
      << "# cuda=" << env_or_none("CPA_CUDA_VERSION") << "\n"
      << "# gpu_l2_bytes=none\n# gpu_peak_gbps=none\n# gpu_sms=none\n"
      << "# cpu=" << cpu_model() << "\n"
      << "# cpu_threads=1\n"  // the replay loop is single threaded
      << "# cpu_cache_bytes=none\n"
      << "# loadavg=" << loadavg() << "\n"
      << "# host=" << host_name() << "\n"
      << "# date=" << utc_date() << "\n"
      << "# seed=" << seed << "\n"
      << "# args=" << args << "\n";
}

// ---- output ---------------------------------------------------------------------------

struct StepRow {
  int step, running, waiting, pages_used, pages_free, admitted, readmitted, evicted;
  int prefill_tokens, regen_tokens, appended_tokens;
  double sched_us, upload_us, gen_us, attn_us;
};

void write_steps(std::ostream& out, const std::vector<StepRow>& rows) {
  out << "step,running,waiting,pages_used,pages_free,admitted,readmitted,evicted,"
         "prefill_tokens,regen_tokens,appended_tokens,sched_us,upload_us,gen_us,attn_us\n";
  char buf[512];
  for (const StepRow& r : rows) {
    std::snprintf(buf, sizeof buf, "%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.3f,%.3f,%.3f,%.3f\n", r.step,
                  r.running, r.waiting, r.pages_used, r.pages_free, r.admitted, r.readmitted, r.evicted,
                  r.prefill_tokens, r.regen_tokens, r.appended_tokens, r.sched_us, r.upload_us, r.gen_us,
                  r.attn_us);
    out << buf;
  }
}

// One row per request, in trace order. latency_steps = finish_step - arrival + 1.
void write_requests(std::ostream& out, const cpa::Trace& trace, const std::vector<cpa::RequestStats>& stats) {
  out << "id,arrival,prompt_len,output_len,first_admit_step,finish_step,latency_steps,evictions,"
         "regen_tokens\n";
  for (std::size_t i = 0; i < trace.requests.size(); ++i) {
    const cpa::Request& r = trace.requests[i];
    const cpa::RequestStats& st = stats[i];
    out << r.id << ',' << r.arrival << ',' << r.prompt_len << ',' << r.output_len << ',' << st.first_admit_step
        << ',' << st.finish_step << ',' << st.finish_step - r.arrival + 1 << ',' << st.evictions << ','
        << st.regen_tokens << '\n';
  }
}

constexpr double kMiB = 1048576.0;

}  // namespace

int main(int argc, char** argv) {
  Options opt;
  try {
    if (!parse_args(argc, argv, opt)) {
      std::fputs(kHelp, stdout);
      return 0;
    }
  } catch (const UsageError& e) {
    std::fprintf(stderr, "replay: %s\n(run with --help for the options)\n", e.what());
    return 2;
  }

  try {
    // ---- trace ----
    cpa::Trace trace = cpa::load_trace(opt.trace);
    if (opt.rate_set) cpa::assign_arrivals(trace, opt.rate, opt.arrival_seed);
    else if (!trace.has_arrivals)
      throw UsageError("the trace has no arrival column, so --rate is required");
    int fit = opt.fit_pages > 0 ? opt.fit_pages : (opt.pool_pages > 0 ? opt.pool_pages : INT_MAX);
    // The request filter does not depend on the watermark, so every watermark in a sweep replays the
    // same requests as F = 0. A pool too small for its largest request plus the watermark is refused
    // by the scheduler instead.
    const int rejected = cpa::drop_oversized(trace, fit);
    if (trace.requests.empty())
      throw std::runtime_error("every request needs more than " + std::to_string(fit) + " pages");

    int pool_pages = opt.pool_pages;
    int max_context = 0;
    long long all_at_once = 0;
    for (const cpa::Request& r : trace.requests) {
      all_at_once += cpa::pages_for(r.prompt_len + r.output_len);
      max_context = std::max(max_context, r.prompt_len + r.output_len);
    }
    if (pool_pages == 0) {
      if (all_at_once > INT_MAX) throw std::runtime_error("an unlimited pool would need too many pages");
      pool_pages = int(all_at_once);
      // With a watermark, an unlimited pool is the smallest one that still leaves room for it.
      while (pool_pages - cpa::watermark_pages(opt.watermark, pool_pages) < all_at_once) ++pool_pages;
    }

    // ---- scheduler and executor ----
    cpa::SchedulerConfig sc;
    sc.pool_pages = pool_pages;
    sc.max_running = opt.max_running;
    sc.policy = opt.policy_kind;
    sc.watermark = opt.watermark;
    sc.policy_seed = opt.policy_seed;
    sc.evict_on_admit = opt.evict_on_admit;
    sc.placement = opt.placement == "ordered" ? cpa::Placement::Ordered : cpa::Placement::Shuffled;
    sc.seed = opt.page_seed;
    cpa::Scheduler sched(sc, trace);

    std::unique_ptr<cpa::Executor> exec;
    if (opt.executor == "sim") {
      exec = cpa::make_sim_executor();
    } else {
      cpa::GpuExecutorConfig gc;
      gc.pool_pages = pool_pages;
      gc.heads = opt.heads;
      gc.max_running = opt.max_running;
      gc.max_context = max_context;
      gc.kernel = opt.kernel;
      gc.chunk_tokens = opt.chunk;
      gc.data_seed = opt.data_seed;
      gc.checksum = opt.checksum;
      exec = cpa::make_gpu_executor(gc);
    }
    const std::string gpu_name = one_line(exec->device_name());

    // Open the outputs now so a bad path fails before the replay, not after it.
    std::ofstream steps_out, summary_out, requests_out;
    bool summary_is_new = false;
    if (!opt.steps_csv.empty()) {
      steps_out.open(opt.steps_csv, std::ios::trunc);
      if (!steps_out) throw std::runtime_error("cannot write '" + opt.steps_csv + "'");
    }
    if (!opt.requests_csv.empty()) {
      requests_out.open(opt.requests_csv, std::ios::trunc);
      if (!requests_out) throw std::runtime_error("cannot write '" + opt.requests_csv + "'");
    }
    if (!opt.summary_csv.empty()) {
      std::ifstream probe(opt.summary_csv, std::ios::binary | std::ios::ate);
      summary_is_new = !probe || probe.tellg() == std::streampos(0);
      summary_out.open(opt.summary_csv, std::ios::app);
      if (!summary_out) throw std::runtime_error("cannot write '" + opt.summary_csv + "'");
    }

    const double page_mib = double(cpa::page_bytes(opt.heads)) / kMiB;
    const int num_requests = int(trace.requests.size());
    if (opt.log_every > 0) {
      std::printf("trace %s: %d requests (%d rejected: need more than %d pages alone)\n",
                  trace.name.c_str(), num_requests, rejected, fit);
      std::printf("pool: %d pages of %.2f MiB = %.1f MiB | policy %s%s | placement %s | max running %d\n",
                  pool_pages, page_mib, pool_pages * page_mib, opt.policy.c_str(),
                  opt.evict_on_admit ? " + evict-on-admit" : "", opt.placement.c_str(), opt.max_running);
      if (opt.watermark > 0)
        std::printf("admission watermark: %g of the pool = %d pages\n", opt.watermark,
                    cpa::watermark_pages(opt.watermark, pool_pages));
      std::printf("executor: %s\n\n", exec->describe().c_str());
    }

    // ---- replay loop ----
    std::unordered_map<int, int> index_of_id;  // request id -> index in the trace
    for (int i = 0; i < num_requests; ++i) index_of_id[trace.requests[i].id] = i;
    std::vector<int> generated(num_requests, 0);  // tokens generated so far, for the eviction log

    std::vector<StepRow> rows;
    int peak_pages = 0, peak_running = 0;
    double sum_pages = 0, sched_us = 0, upload_us = 0, gen_us = 0, attn_us = 0;
    long long admissions = 0, evictions = 0, prefill = 0, regen = 0, appended = 0;
    int last_step = 0;

    double excluded_us = 0;  // checksum copies and demo printing, left out of wall_ms
    const auto wall_start = Clock::now();
    while (!sched.done()) {
      const auto t0 = Clock::now();
      const cpa::StepPlan& plan = sched.begin_step();
      const auto t1 = Clock::now();

      const cpa::StepTiming timing = exec->run(plan);

      StepRow row;
      row.step = plan.step;
      row.running = int(plan.batch.size());
      row.waiting = plan.waiting;
      row.pages_used = plan.pages_used;
      row.pages_free = plan.pages_free;
      row.admitted = int(plan.admitted.size());
      row.readmitted = int(plan.readmitted.size());
      row.evicted = int(plan.evicted.size());
      row.prefill_tokens = plan.prefill_tokens;
      row.regen_tokens = plan.regen_tokens;
      row.appended_tokens = row.running;
      row.upload_us = timing.upload_us;
      row.gen_us = timing.gen_us;
      row.attn_us = timing.attn_us;

      excluded_us += timing.checksum_us;
      const auto log_start = Clock::now();
      if (opt.log_every > 0) {
        for (int id : plan.evicted) {
          const cpa::Request& r = trace.requests[index_of_id[id]];
          const int tokens = r.prompt_len + generated[index_of_id[id]];
          std::printf("      step %d: evict request %d: cache of %d pages, %d tokens to regenerate\n",
                      plan.step, id, cpa::pages_for(tokens), tokens);
        }
        for (int id : plan.admitted) {
          const cpa::Request& r = trace.requests[index_of_id[id]];
          std::printf("      step %d: admit request %d: prompt %d tokens, output %d, %d pages\n", plan.step, id,
                      r.prompt_len, r.output_len, cpa::pages_for(r.prompt_len + 1));
        }
        for (int id : plan.readmitted) {
          const cpa::Request& r = trace.requests[index_of_id[id]];
          const int tokens = r.prompt_len + generated[index_of_id[id]];
          std::printf("      step %d: readmit request %d: regenerate %d tokens, %d pages\n", plan.step, id, tokens,
                      cpa::pages_for(tokens + 1));
        }
        if (rows.size() % std::size_t(opt.log_every) == 0 || !plan.evicted.empty())
          std::printf("step %6d  running %4d  waiting %5d  pages %6d/%-6d %5.1f%% %9.1f MiB  "
                      "admit %3d  readmit %3d\n",
                      row.step, row.running, row.waiting, row.pages_used, pool_pages,
                      100.0 * row.pages_used / pool_pages, row.pages_used * page_mib, row.admitted,
                      row.readmitted);
      }
      excluded_us += micros(log_start, Clock::now());
      for (const cpa::RunningEntry& e : plan.batch) generated[e.req] += 1;
      last_step = plan.step;

      const auto t2 = Clock::now();
      sched.end_step();
      const auto t3 = Clock::now();
      row.sched_us = micros(t0, t1) + micros(t2, t3);

      sched_us += row.sched_us;
      upload_us += row.upload_us;
      gen_us += row.gen_us;
      attn_us += row.attn_us;
      peak_pages = std::max(peak_pages, row.pages_used);
      peak_running = std::max(peak_running, row.running);
      sum_pages += row.pages_used;
      admissions += row.admitted + row.readmitted;
      evictions += row.evicted;
      prefill += row.prefill_tokens;
      regen += row.regen_tokens;
      appended += row.appended_tokens;
      rows.push_back(row);
    }
    const double wall_ms = (micros(wall_start, Clock::now()) - excluded_us) / 1000.0;
    const std::uint64_t checksum = opt.checksum ? exec->output_checksum() : 0;

    // ---- results ----
    std::vector<int> latency;
    for (int i = 0; i < num_requests; ++i)
      latency.push_back(sched.stats()[i].finish_step - trace.requests[i].arrival + 1);
    std::sort(latency.begin(), latency.end());
    const double mean_latency = std::accumulate(latency.begin(), latency.end(), 0.0) / num_requests;
    const int p95_latency = latency[std::size_t((95LL * num_requests + 99) / 100 - 1)];
    const int steps = int(rows.size());
    const double mean_pages = sum_pages / steps;
    int max_evictions_per_request = 0;
    for (const cpa::RequestStats& st : sched.stats())
      max_evictions_per_request = std::max(max_evictions_per_request, st.evictions);

    std::string args;
    for (int i = 1; i < argc; ++i) args += (i > 1 ? " " : "") + std::string(argv[i]);
    args = one_line(args);

    if (steps_out.is_open()) {
      write_metadata(steps_out, gpu_name, opt.data_seed, args);
      write_steps(steps_out, rows);
    }
    if (requests_out.is_open()) {
      write_metadata(requests_out, gpu_name, opt.data_seed, args);
      write_requests(requests_out, trace, sched.stats());
    }
    if (summary_out.is_open()) {
      if (summary_is_new) {
        write_metadata(summary_out, gpu_name, opt.data_seed, args);
        summary_out << "trace,policy,evict_on_admit,pool_pages,placement,executor,kernel,heads,max_running,"
                       "rate,arrival_seed,gpu,job,requests,rejected,steps,last_step,admissions,evictions,"
                       "prefill_tokens,regen_tokens,generated_tokens,peak_pages,mean_pages,peak_running,"
                       "mean_latency_steps,p95_latency_steps,sched_ms,upload_ms,gen_ms,attn_ms,wall_ms,"
                       "checksum,watermark,policy_seed,max_evictions_per_request\n";
      }
      char buf[1024];
      std::snprintf(buf, sizeof buf,
                    "%s,%s,%d,%d,%s,%s,%s,%d,%d,%g,%llu,%s,%s,%d,%d,%d,%d,%lld,%lld,%lld,%lld,%lld,%d,"
                    "%.3f,%d,%.3f,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%llu,%g,%llu,%d\n",
                    one_line(trace.name).c_str(), opt.policy.c_str(), opt.evict_on_admit ? 1 : 0,
                    opt.pool_pages /* 0 when unlimited */, opt.placement.c_str(), opt.executor.c_str(),
                    opt.executor == "sim" ? "none" : opt.kernel.c_str(), opt.heads, opt.max_running,
                    opt.rate_set ? opt.rate : 0.0,
                    (unsigned long long)(opt.rate_set ? opt.arrival_seed : 0), gpu_name.c_str(),
                    env_or_none("CPA_JOB").c_str(), num_requests, rejected, steps, last_step, admissions,
                    evictions, prefill, regen, appended, peak_pages, mean_pages, peak_running,
                    mean_latency, p95_latency, sched_us / 1000.0, upload_us / 1000.0, gen_us / 1000.0,
                    attn_us / 1000.0, wall_ms, (unsigned long long)checksum, opt.watermark,
                    // the seed only matters for the random rule; 0 elsewhere, like arrival_seed
                    (unsigned long long)(opt.policy_kind == cpa::Policy::EvictRandom ? opt.policy_seed : 0),
                    max_evictions_per_request);
      summary_out << buf;
    }
    if (steps_out.is_open()) steps_out.flush();
    if (summary_out.is_open()) summary_out.flush();
    if (requests_out.is_open()) requests_out.flush();
    if ((steps_out.is_open() && !steps_out) || (summary_out.is_open() && !summary_out) ||
        (requests_out.is_open() && !requests_out))
      throw std::runtime_error("writing a CSV file failed");

    std::printf("\nfinished %d requests in %d steps (last step %d); %d rejected as too large\n", num_requests,
                steps, last_step, rejected);
    std::printf("  evictions %lld, tokens regenerated %lld (first-time prefill %lld tokens)\n", evictions,
                regen, prefill);
    std::printf("  peak pages %d of %d (%.1f%%), mean %.1f, peak running %d\n", peak_pages, pool_pages,
                100.0 * peak_pages / pool_pages, mean_pages, peak_running);
    std::printf("  latency in steps: mean %.1f, p95 %d; %.2f tokens per step\n", mean_latency, p95_latency,
                double(appended) / steps);
    std::printf("  time: scheduler %.2f ms, upload %.2f ms, kv generation %.2f ms, attention %.2f ms, "
                "wall %.2f ms\n",
                sched_us / 1000.0, upload_us / 1000.0, gen_us / 1000.0, attn_us / 1000.0, wall_ms);
    if (opt.checksum) std::printf("  checksum %llu\n", (unsigned long long)checksum);
  } catch (const UsageError& e) {
    std::fprintf(stderr, "replay: %s\n(run with --help for the options)\n", e.what());
    return 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "replay: error: %s\n", e.what());
    return 1;
  }
  return 0;
}
