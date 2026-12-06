// Request scheduler and eviction policies. Pure C++: the GPU replay and the simulate-only
// replay both drive this class, so their schedules are identical by construction.
// The step rules are specified in docs/DESIGN.md.
#pragma once
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

#include "kv_layout.h"
#include "page_allocator.h"
#include "trace.h"

namespace cpa {

// Victim rules, see docs/DESIGN.md section 4. EvictMaxRemaining and EvictMinRemaining read
// the true output length, so they are oracle bounds and not policies a server could run.
enum class Policy {
  EvictNewest,        // latest admission
  EvictLargest,       // most pages, newest on ties
  EvictOldest,        // earliest admission
  EvictSmallest,      // fewest pages, newest on ties
  EvictRandom,        // seeded hash of (policy_seed, step, evictions so far)
  EvictMaxRemaining,  // oracle: most output tokens still to generate, newest on ties
  EvictMinRemaining   // oracle: fewest output tokens still to generate, newest on ties
};

// Command-line names: newest, largest, oldest, smallest, random, maxrem, minrem.
const char* policy_name(Policy p);
bool parse_policy(const std::string& name, Policy& out);  // false if the name is unknown

// W = ceil(fraction * pool_pages), the number of pages a new admission must leave free.
int watermark_pages(double fraction, int pool_pages);

struct SchedulerConfig {
  int pool_pages = 0;
  int max_running = 256;       // batch-size cap
  Policy policy = Policy::EvictNewest;
  bool evict_on_admit = false; // ablation, see docs/DESIGN.md
  Placement placement = Placement::Ordered;
  std::uint64_t seed = 1;      // page shuffling only
  // Admission watermark, 0 <= watermark < 1. A waiting request is admitted only if
  // free_pages - pages_needed >= watermark_pages(watermark, pool_pages). Growth ignores it.
  double watermark = 0.0;
  std::uint64_t policy_seed = 1;  // EvictRandom only; independent of the page shuffling seed
};

// One running request in the current step's batch. The batch index is its slot.
struct RunningEntry {
  int req;                        // index into the trace's request vector
  int id;                         // Request::id, the data key
  int attend_len;                 // tokens attended over this step, including the new one
  const std::vector<int>* pages;  // physical pages, valid until end_step()
};

struct StepPlan {
  int step = 0;
  std::vector<RunningEntry> batch;  // in admission order
  // KV to write before attention. slot is an index into batch, and key == batch[slot].id.
  std::vector<GenRange> gen;
  std::vector<int> evicted;         // request ids, in eviction order
  std::vector<int> admitted;        // request ids admitted for the first time
  std::vector<int> readmitted;      // request ids readmitted after an eviction
  int prefill_tokens = 0;           // prompt tokens written on first admission
  int regen_tokens = 0;             // tokens rewritten on readmission (wasted work)
  int waiting = 0;                  // queue length after admission
  int pages_used = 0;               // after growth and admission, before retirement
  int pages_free = 0;
};

struct RequestStats {
  int first_admit_step = -1;
  int finish_step = -1;
  int evictions = 0;
  int regen_tokens = 0;
};

class Scheduler {
 public:
  // Throws std::invalid_argument if any request can never fit in the pool; callers remove
  // those first with drop_oversized().
  Scheduler(const SchedulerConfig& cfg, const Trace& trace);

  bool done() const;
  // Enqueue arrivals, grow, evict, admit. The returned plan is valid until end_step().
  // If nothing is running or waiting, jumps ahead to the next arrival.
  const StepPlan& begin_step();
  // Append one token to every batched request, retire finished ones, free their pages.
  void end_step();

  const std::vector<RequestStats>& stats() const { return stats_; }
  const PageAllocator& allocator() const { return alloc_; }

 private:
  struct State {
    int cached = 0;          // tokens in the cache (prompt plus generated), 0 if not resident
    int generated = 0;       // survives eviction
    long long admit_seq = -1;  // renewed on every admission
    bool resident = false;
    std::vector<int> pages;
  };
  // Index into running_ of the request to evict, or -1 if none qualifies. Only requests
  // with a trace index above min_req are candidates (-1: every running request).
  int pick_victim(int min_req) const;
  void evict(int running_index);
  bool grow_running();                             // returns true if anything was evicted
  void admit_waiting();
  void insert_waiting(int req);                    // keeps (arrival, id) order

  SchedulerConfig cfg_;
  std::vector<Request> reqs_;
  std::vector<State> state_;
  std::vector<RequestStats> stats_;
  PageAllocator alloc_;
  std::vector<int> running_;                       // request indices in admission order
  std::deque<int> waiting_;
  std::size_t next_arrival_ = 0;
  int step_ = 0;
  int finished_ = 0;
  long long admit_counter_ = 0;
  long long evict_counter_ = 0;                    // evictions so far, feeds EvictRandom
  int watermark_ = 0;                              // pages, from cfg_.watermark
  bool in_step_ = false;
  StepPlan plan_;
};

}  // namespace cpa
