// Request traces: CSV with a header row naming id, prompt_len, output_len and optionally
// arrival and turns. Lines starting with '#' are comments.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace cpa {

struct Request {
  int id;
  int arrival;     // scheduler step at which the request becomes visible
  int prompt_len;  // >= 1
  int output_len;  // >= 1
};

struct Trace {
  std::string name;
  std::vector<Request> requests;  // sorted by (arrival, id)
  bool has_arrivals = false;
};

// Throws std::runtime_error with the line number on malformed input.
Trace load_trace(const std::string& path);

// Remove requests that need more than max_pages on their own and return how many were
// removed. Sweeps over pool sizes pass the smallest pool, so every size replays the same set.
int drop_oversized(Trace& t, int max_pages);

// Replace arrivals with a Poisson process of `rate` requests per step. Uses our own hash
// and -log(u) so the result is the same with every compiler and standard library.
void assign_arrivals(Trace& t, double rate, std::uint64_t seed);

}  // namespace cpa
