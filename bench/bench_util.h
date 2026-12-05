// Shared by bench_cpu.cpp and bench_gpu.cu: command line, run metadata, the results CSV and
// the repetition loop. The protocol and the columns are specified in docs/DESIGN.md.
#pragma once
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "config.h"

namespace cpa_bench {

// ---------------------------------------------------------------------------------------
// Command line

// `--name value` options and the flag `--quick`. Unknown options are an error.
class Args {
 public:
  Args(int argc, char** argv, const std::set<std::string>& options, const char* usage) {
    for (int i = 0; i < argc; ++i) line_ += std::string(i ? " " : "") + argv[i];
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      if (a == "--help") {
        std::printf("%s", usage);
        std::exit(0);
      }
      if (a == "--quick") {
        quick_ = true;
        continue;
      }
      if (!options.count(a)) throw std::invalid_argument("unknown option " + a + " (try --help)");
      if (i + 1 == argc) throw std::invalid_argument(a + " needs a value");
      values_[a] = argv[++i];
    }
  }

  const std::string& command_line() const { return line_; }
  bool quick() const { return quick_; }
  bool has(const std::string& name) const { return values_.count(name) != 0; }
  std::string text(const std::string& name, const std::string& fallback) const {
    return has(name) ? values_.at(name) : fallback;
  }
  double number(const std::string& name, double fallback) const {
    return has(name) ? parse(name, values_.at(name)) : fallback;
  }
  int positive(const std::string& name, int fallback) const {
    return has(name) ? positive_int(name, values_.at(name)) : fallback;
  }
  std::vector<int> positive_list(const std::string& name, const std::vector<int>& fallback) const {
    if (!has(name)) return fallback;
    std::vector<int> out;
    std::stringstream ss(values_.at(name));
    for (std::string item; std::getline(ss, item, ',');) out.push_back(positive_int(name, item));
    if (out.empty()) throw std::invalid_argument(name + " needs at least one value");
    return out;
  }

 private:
  static double parse(const std::string& name, const std::string& s) {
    char* end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    if (s.empty() || *end != '\0') throw std::invalid_argument(name + ": '" + s + "' is not a number");
    return v;
  }
  static int positive_int(const std::string& name, const std::string& s) {
    const double v = parse(name, s);
    if (v < 1 || v > 1e9 || v != double(int(v)))
      throw std::invalid_argument(name + ": '" + s + "' is not a positive integer");
    return int(v);
  }

  std::string line_;
  bool quick_ = false;
  std::map<std::string, std::string> values_;
};

// ---------------------------------------------------------------------------------------
// Run metadata

inline std::string first_line(const std::string& path) {
  std::ifstream f(path);
  std::string line;
  std::getline(f, line);
  return line;
}

inline std::string cpu_model() {
  std::ifstream f("/proc/cpuinfo");
  for (std::string line; std::getline(f, line);)
    if (line.rfind("model name", 0) == 0) return line.substr(line.find(':') + 2);
  return "";
}

// Total L2 + L3 of the host, or 0 if sysfs does not say. Several CPUs share one cache, so
// each (level, sharing CPUs) pair counts once.
inline std::uint64_t cpu_cache_bytes() {
  namespace fs = std::filesystem;
  const fs::path root = "/sys/devices/system/cpu";
  std::uint64_t total = 0;
  std::set<std::string> seen;
  if (!fs::exists(root)) return 0;
  for (const auto& cpu : fs::directory_iterator(root)) {
    if (!fs::exists(cpu.path() / "cache")) continue;
    for (const auto& index : fs::directory_iterator(cpu.path() / "cache")) {
      const std::string level = first_line((index.path() / "level").string());
      const std::string size = first_line((index.path() / "size").string());  // for example "1024K"
      if ((level != "2" && level != "3") || size.empty()) continue;
      if (!seen.insert(level + ":" + first_line((index.path() / "shared_cpu_list").string())).second) continue;
      const std::uint64_t unit = size.back() == 'M' ? 1u << 20 : size.back() == 'K' ? 1u << 10 : 1u;
      total += std::strtoull(size.c_str(), nullptr, 10) * unit;
    }
  }
  return total;
}

// Values for the `# key=value` lines. Empty strings are written as `none`.
struct Metadata {
  std::string gpu, driver, cuda, gpu_l2_bytes, gpu_peak_gbps, gpu_sms, cpu_threads, cpu_cache_bytes, seed, args;
};

inline void write_metadata(std::ofstream& f, const Metadata& m) {
  auto put = [&](const char* key, const std::string& value) {
    f << "# " << key << "=" << (value.empty() ? "none" : value) << "\n";
  };
  char date[32];
  const std::time_t now = std::time(nullptr);
  std::strftime(date, sizeof date, "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&now));
  put("gpu", m.gpu);
  put("driver", m.driver);
  put("cuda", m.cuda);
  put("gpu_l2_bytes", m.gpu_l2_bytes);
  put("gpu_peak_gbps", m.gpu_peak_gbps);
  put("gpu_sms", m.gpu_sms);
  put("cpu", cpu_model());
  put("cpu_threads", m.cpu_threads);
  put("cpu_cache_bytes", m.cpu_cache_bytes);
  put("loadavg", first_line("/proc/loadavg"));
  put("host", first_line("/proc/sys/kernel/hostname"));
  put("date", date);
  put("seed", m.seed);
  put("args", m.args);
}

inline std::ofstream open_csv(const std::string& path, const Metadata& m, const char* header) {
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot write " + path);
  write_metadata(f, m);
  f << header << "\n" << std::flush;
  return f;
}

// ---------------------------------------------------------------------------------------
// Results

constexpr const char* kAttentionHeader =
    "mode,impl,layout,placement,cache,threads,heads,batch,ctx,chunk,kernels,blocks,launches,reps,"
    "pool_pages,bytes,median_us,p25_us,p75_us,min_us,max_us,wall_us,eff_gbps,job";

// Everything in a row except the measurements. Fields that do not apply stay 0 or "none".
struct Row {
  std::string mode, impl, layout = "none", placement = "none", cache = "none";
  int threads = 0, heads = 0, batch = 0, ctx = 0, chunk = 0, kernels = 0, blocks = 0;
  int launches = 1;              // M, the number of distinct batches in one timed sample
  int pool_pages = 0;
  std::uint64_t bytes = 0;       // per launch
};

// Quantile with linear interpolation between neighbouring samples.
inline double quantile(std::vector<double> v, double q) {
  std::sort(v.begin(), v.end());
  const double pos = q * double(v.size() - 1);
  const std::size_t lo = std::size_t(pos), hi = std::min(lo + 1, v.size() - 1);
  return v[lo] + (pos - double(lo)) * (v[hi] - v[lo]);
}

// `us` holds one time per repetition, already divided by the number of launches.
inline void write_row(std::ofstream& f, const Row& r, const std::vector<double>& us, double wall_us) {
  const char* job = std::getenv("CPA_JOB");
  const double median = quantile(us, 0.5);
  const double gbps = double(r.bytes) / (median * 1e3);  // bytes per us / 1000 = 1e9 bytes per s
  char times[200];
  std::snprintf(times, sizeof times, "%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f", median, quantile(us, 0.25),
                quantile(us, 0.75), quantile(us, 0.0), quantile(us, 1.0), wall_us, gbps);
  f << r.mode << ',' << r.impl << ',' << r.layout << ',' << r.placement << ',' << r.cache << ',' << r.threads << ','
    << r.heads << ',' << r.batch << ',' << r.ctx << ',' << r.chunk << ',' << r.kernels << ',' << r.blocks << ','
    << r.launches << ',' << us.size() << ',' << r.pool_pages << ',' << r.bytes << ',' << times << ','
    << (job ? job : "none") << "\n" << std::flush;
  std::printf("%-8s %-12s %-6s %-8s thr %2d batch %2d ctx %4d chunk %3d M %3d  median %10.2f us  wall %10.2f us  %8.1f GB/s\n",
              r.mode.c_str(), r.impl.c_str(), r.layout.c_str(), r.placement.c_str(), r.threads, r.batch, r.ctx,
              r.chunk, r.launches, median, wall_us, gbps);
  std::fflush(stdout);
}

// Bytes that attention must move for one launch: K and V at 2 bytes per element, one FP16
// query row and one FP32 output row per head. Only real tokens count.
inline std::uint64_t attention_bytes(const std::vector<int>& lens, int heads) {
  std::uint64_t bytes = 0;
  for (int n : lens) bytes += std::uint64_t(heads) * cpa::kHeadDim * (2 * 2 * std::uint64_t(n) + 2 + 4);
  return bytes;
}
// The K and V part alone, which is what decides whether a sample fits in a cache.
inline std::uint64_t kv_bytes(const std::vector<int>& lens, int heads) {
  std::uint64_t bytes = 0;
  for (int n : lens) bytes += std::uint64_t(heads) * cpa::kHeadDim * 2 * 2 * std::uint64_t(n);
  return bytes;
}
// Distinct batches needed for one sample to read at least `target` bytes.
inline int batches_for(std::uint64_t target, std::uint64_t bytes_per_batch) {
  return int(std::max<std::uint64_t>(1, (target + bytes_per_batch - 1) / bytes_per_batch));
}

// ---------------------------------------------------------------------------------------
// Measurement

using Clock = std::chrono::steady_clock;
inline double micros_since(Clock::time_point start) {
  return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

// One untimed warm-up of every variant, then `reps` repetitions. Within a repetition every
// variant runs once, and the starting variant rotates, so slow drift of the clocks affects
// all variants alike. Each callable returns the time of one sample. Result: [variant][rep].
inline std::vector<std::vector<double>> run_interleaved(const std::vector<std::function<double()>>& variants, int reps) {
  std::vector<std::vector<double>> times(variants.size());
  for (const auto& v : variants) v();
  for (int r = 0; r < reps; ++r)
    for (std::size_t i = 0; i < variants.size(); ++i) {
      const std::size_t v = (std::size_t(r) + i) % variants.size();
      times[v].push_back(variants[v]());
    }
  return times;
}

}  // namespace cpa_bench
