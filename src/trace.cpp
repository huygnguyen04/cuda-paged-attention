#include "trace.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <unordered_set>

#include "config.h"
#include "kvgen.h"  // mix64

namespace cpa {
namespace {

[[noreturn]] void fail(const std::string& path, int line, const std::string& msg) {
  throw std::runtime_error(path + ":" + std::to_string(line) + ": " + msg);
}

std::string trim(const std::string& s) {
  std::size_t a = 0, b = s.size();
  while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r')) ++a;
  while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r')) --b;
  return s.substr(a, b - a);
}

std::vector<std::string> split_commas(const std::string& line) {
  std::vector<std::string> out;
  std::size_t start = 0;
  for (;;) {
    const std::size_t comma = line.find(',', start);
    if (comma == std::string::npos) break;
    out.push_back(trim(line.substr(start, comma - start)));
    start = comma + 1;
  }
  out.push_back(trim(line.substr(start)));
  return out;
}

int parse_int(const std::string& field, const std::string& column, const std::string& path, int line) {
  errno = 0;
  char* end = nullptr;
  const long v = std::strtol(field.c_str(), &end, 10);
  if (field.empty() || *end != '\0' || errno == ERANGE || v > std::numeric_limits<int>::max() ||
      v < std::numeric_limits<int>::min())
    fail(path, line, "column '" + column + "' is not an integer: '" + field + "'");
  return int(v);
}

std::string file_stem(const std::string& path) {
  const std::size_t slash = path.find_last_of("/\\");
  std::string name = slash == std::string::npos ? path : path.substr(slash + 1);
  const std::size_t dot = name.find_last_of('.');
  if (dot != std::string::npos && dot > 0) name.resize(dot);
  return name;
}

bool by_arrival_then_id(const Request& a, const Request& b) {
  return a.arrival != b.arrival ? a.arrival < b.arrival : a.id < b.id;
}

}  // namespace

Trace load_trace(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open trace file '" + path + "'");

  Trace trace;
  trace.name = file_stem(path);
  int col_id = -1, col_prompt = -1, col_output = -1, col_arrival = -1;
  std::size_t num_cols = 0;
  bool have_header = false;
  std::unordered_set<int> seen_ids;

  std::string line;
  int line_no = 0;
  while (std::getline(in, line)) {
    ++line_no;
    if (line_no == 1 && line.compare(0, 3, "\xEF\xBB\xBF") == 0) line.erase(0, 3);  // UTF-8 BOM
    line = trim(line);
    if (line.empty() || line[0] == '#') continue;
    const std::vector<std::string> fields = split_commas(line);

    if (!have_header) {
      have_header = true;
      num_cols = fields.size();
      for (std::size_t c = 0; c < fields.size(); ++c) {
        int* slot = fields[c] == "id" ? &col_id : fields[c] == "prompt_len" ? &col_prompt
                  : fields[c] == "output_len" ? &col_output : fields[c] == "arrival" ? &col_arrival
                  : nullptr;
        if (!slot) continue;  // extra columns such as 'turns' are ignored
        if (*slot >= 0) fail(path, line_no, "duplicate column '" + fields[c] + "'");
        *slot = int(c);
      }
      if (col_id < 0 || col_prompt < 0 || col_output < 0)
        fail(path, line_no, "header must contain the columns id, prompt_len and output_len");
      trace.has_arrivals = col_arrival >= 0;
      continue;
    }

    if (fields.size() != num_cols)
      fail(path, line_no, "expected " + std::to_string(num_cols) + " fields, found " + std::to_string(fields.size()));
    Request r;
    r.id = parse_int(fields[col_id], "id", path, line_no);
    r.prompt_len = parse_int(fields[col_prompt], "prompt_len", path, line_no);
    r.output_len = parse_int(fields[col_output], "output_len", path, line_no);
    r.arrival = col_arrival >= 0 ? parse_int(fields[col_arrival], "arrival", path, line_no) : 0;
    if (r.id < 0) fail(path, line_no, "id must be >= 0");
    if (r.prompt_len < 1) fail(path, line_no, "prompt_len must be >= 1");
    if (r.output_len < 1) fail(path, line_no, "output_len must be >= 1");
    if (r.arrival < 0) fail(path, line_no, "arrival must be >= 0");
    if (!seen_ids.insert(r.id).second) fail(path, line_no, "duplicate id " + std::to_string(r.id));
    trace.requests.push_back(r);
  }

  if (!have_header) throw std::runtime_error(path + ": no header row found");
  if (trace.requests.empty()) throw std::runtime_error(path + ": the trace has no requests");
  std::sort(trace.requests.begin(), trace.requests.end(), by_arrival_then_id);
  return trace;
}

int drop_oversized(Trace& t, int max_pages) {
  const std::size_t before = t.requests.size();
  t.requests.erase(std::remove_if(t.requests.begin(), t.requests.end(),
                                  [&](const Request& r) {
                                    return pages_for(r.prompt_len + r.output_len) > max_pages;
                                  }),
                   t.requests.end());
  return int(before - t.requests.size());
}

void assign_arrivals(Trace& t, double rate, std::uint64_t seed) {
  if (!(rate > 0) || !std::isfinite(rate)) throw std::invalid_argument("arrival rate must be positive");
  // Walk the requests in id order so the schedule depends on the id order, not on old arrivals.
  std::sort(t.requests.begin(), t.requests.end(),
            [](const Request& a, const Request& b) { return a.id < b.id; });
  double time = 0;  // the first request arrives at step 0
  for (std::size_t k = 0; k < t.requests.size(); ++k) {
    if (k > 0) {
      // u is uniform in (0, 1); -log(u) / rate is an exponential gap with mean 1 / rate
      const std::uint64_t h = mix64(seed ^ mix64(std::uint64_t(k) + 1));
      const double u = (double(h >> 11) + 0.5) / 9007199254740992.0;  // 2^53
      time += -std::log(u) / rate;
    }
    if (time >= double(std::numeric_limits<int>::max()))
      throw std::invalid_argument("arrival rate is too small: arrival step overflows");
    t.requests[k].arrival = int(std::floor(time));
  }
  t.has_arrivals = true;
  std::sort(t.requests.begin(), t.requests.end(), by_arrival_then_id);
}

}  // namespace cpa
