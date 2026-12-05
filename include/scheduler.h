// Request scheduler and eviction policies. Pure C++: the GPU replay and the simulate-only
// replay both drive this class, so their schedules are identical by construction.
// The step rules are specified in docs/DESIGN.md.
#pragma once
#include <cstdint>
#include <deque>
#include <vector>

#include "kv_layout.h"
#include "page_allocator.h"
#include "trace.h"

namespace cpa {

enum class Policy { EvictNewest, EvictLargest };

struct SchedulerConfig {
  int pool_pages = 0;
  int max_running = 256;       // batch-size cap
  Policy policy = Policy::EvictNewest;
  bool evict_on_admit = false; // ablation, see docs/DESIGN.md
  Placement placement = Placement::Ordered;
  std::uint64_t seed = 1;      // page shuffling only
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
  int choose_victim() const;                       // index into running_, or -1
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
  bool in_step_ = false;
  StepPlan plan_;
};

}  // namespace cpa
