#include "scheduler.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace cpa {
namespace {

// Index into `running` of the request to evict, or -1 if no request qualifies. Only requests
// with a trace index above `min_req` are candidates; the trace is sorted by (arrival, id),
// so a larger index means a later (arrival, id). Pass -1 to consider every running request.
// EvictNewest takes the latest admission. EvictLargest takes the most pages, the newest on ties.
template <class StateVec>
int pick_victim(const std::vector<int>& running, const StateVec& state, Policy policy, int min_req) {
  int best = -1;
  for (int i = 0; i < int(running.size()); ++i) {
    if (running[i] <= min_req) continue;
    if (best >= 0) {
      const auto& cand = state[running[i]];
      const auto& cur = state[running[best]];
      const bool bigger = cand.pages.size() > cur.pages.size();
      const bool same = cand.pages.size() == cur.pages.size();
      const bool newer = cand.admit_seq > cur.admit_seq;
      const bool better = policy == Policy::EvictLargest ? (bigger || (same && newer)) : newer;
      if (!better) continue;
    }
    best = i;
  }
  return best;
}

}  // namespace

Scheduler::Scheduler(const SchedulerConfig& cfg, const Trace& trace)
    : cfg_(cfg),
      reqs_(trace.requests),
      state_(trace.requests.size()),
      stats_(trace.requests.size()),
      alloc_(cfg.pool_pages, cfg.placement, cfg.seed) {
  if (cfg.max_running < 1) throw std::invalid_argument("Scheduler: max_running must be at least 1");
  for (std::size_t i = 0; i < reqs_.size(); ++i) {
    const Request& r = reqs_[i];
    if (r.prompt_len < 1 || r.output_len < 1 || r.arrival < 0)
      throw std::invalid_argument("Scheduler: request " + std::to_string(r.id) +
                                  " needs prompt_len >= 1, output_len >= 1 and arrival >= 0");
    if (i > 0 && (r.arrival < reqs_[i - 1].arrival ||
                  (r.arrival == reqs_[i - 1].arrival && r.id <= reqs_[i - 1].id)))
      throw std::invalid_argument("Scheduler: the trace must be sorted by (arrival, id) with unique ids");
    const int need = pages_for(r.prompt_len + r.output_len);
    if (need > cfg.pool_pages)
      throw std::invalid_argument("Scheduler: request " + std::to_string(r.id) + " needs " +
                                  std::to_string(need) + " pages alone but the pool has " +
                                  std::to_string(cfg.pool_pages) + "; remove it with drop_oversized()");
  }
}

bool Scheduler::done() const { return finished_ == int(reqs_.size()); }

int Scheduler::choose_victim() const { return pick_victim(running_, state_, cfg_.policy, -1); }

void Scheduler::insert_waiting(int req) {
  waiting_.insert(std::lower_bound(waiting_.begin(), waiting_.end(), req), req);
}

void Scheduler::evict(int running_index) {
  const int r = running_[running_index];
  State& s = state_[r];
  alloc_.free_all(s.pages);  // every page, including one grown in this step
  s.cached = 0;
  s.resident = false;
  stats_[r].evictions += 1;
  plan_.evicted.push_back(reqs_[r].id);
  running_.erase(running_.begin() + running_index);
  insert_waiting(r);
}

bool Scheduler::grow_running() {
  bool evicted_any = false;
  const std::vector<int> order = running_;  // admission order; running_ changes while we walk
  for (int r : order) {
    State& s = state_[r];
    if (!s.resident) continue;                   // evicted earlier in this step
    if (s.cached % kPageTokens != 0) continue;   // the new token fits in the last page
    while (!alloc_.alloc(1, s.pages)) {
      const int victim = choose_victim();
      if (victim < 0) throw std::logic_error("Scheduler: pool exhausted with nothing to evict");
      const bool self = running_[victim] == r;
      evict(victim);
      evicted_any = true;
      if (self) break;  // the requester gave up its place; it must not take a page
    }
  }
  return evicted_any;
}

void Scheduler::admit_waiting() {
  // Move the head of the queue into the batch. The caller has made sure its pages are free.
  auto admit_head = [&]() {
    const int r = waiting_.front();
    waiting_.pop_front();
    State& s = state_[r];
    const int len = reqs_[r].prompt_len + s.generated;  // tokens whose KV must be written
    alloc_.alloc(pages_for(len + 1), s.pages);          // room for the new token as well
    s.cached = len;
    s.resident = true;
    s.admit_seq = admit_counter_++;
    running_.push_back(r);
    RequestStats& st = stats_[r];
    if (st.first_admit_step < 0) {
      st.first_admit_step = step_;
      plan_.admitted.push_back(reqs_[r].id);
      plan_.prefill_tokens += len;
    } else {
      plan_.readmitted.push_back(reqs_[r].id);
      plan_.regen_tokens += len;
      st.regen_tokens += len;
    }
  };

  while (!waiting_.empty() && int(running_.size()) < cfg_.max_running) {
    const int head = waiting_.front();
    const int need = pages_for(reqs_[head].prompt_len + state_[head].generated + 1);
    if (alloc_.num_free() >= need) {
      admit_head();
      continue;
    }
    if (!cfg_.evict_on_admit) break;  // first-come-first-served: never skip the head

    // Ablation: the head may evict requests that arrived after it, if that is enough.
    int held_by_later = 0;
    for (int r : running_)
      if (r > head) held_by_later += int(state_[r].pages.size());
    if (alloc_.num_free() + held_by_later < need) break;
    while (alloc_.num_free() < need) evict(pick_victim(running_, state_, cfg_.policy, head));
    admit_head();
    break;  // stop admitting for this step
  }
}

const StepPlan& Scheduler::begin_step() {
  if (in_step_) throw std::logic_error("Scheduler::begin_step called twice without end_step");
  if (done()) throw std::logic_error("Scheduler::begin_step called after the trace finished");

  // Nothing to do until the next request shows up.
  if (running_.empty() && waiting_.empty()) step_ = std::max(step_, reqs_[next_arrival_].arrival);
  while (next_arrival_ < reqs_.size() && reqs_[next_arrival_].arrival <= step_)
    waiting_.push_back(int(next_arrival_++));  // arrivals come in index order, so the queue stays sorted

  plan_ = StepPlan();
  const long long first_seq_this_step = admit_counter_;
  if (!grow_running()) admit_waiting();

  plan_.step = step_;
  for (int slot = 0; slot < int(running_.size()); ++slot) {
    const int r = running_[slot];
    const State& s = state_[r];
    const int id = reqs_[r].id;
    plan_.batch.push_back({r, id, s.cached + 1, &s.pages});
    if (s.admit_seq >= first_seq_this_step) plan_.gen.push_back({slot, id, 0, s.cached});
    plan_.gen.push_back({slot, id, s.cached, 1});  // the new token
  }
  plan_.waiting = int(waiting_.size());
  plan_.pages_used = alloc_.num_used();
  plan_.pages_free = alloc_.num_free();
  in_step_ = true;
  return plan_;
}

void Scheduler::end_step() {
  if (!in_step_) throw std::logic_error("Scheduler::end_step called before begin_step");
  std::vector<int> still_running;
  for (int r : running_) {
    State& s = state_[r];
    s.cached += 1;
    s.generated += 1;
    if (s.generated < reqs_[r].output_len) {
      still_running.push_back(r);
      continue;
    }
    alloc_.free_all(s.pages);
    s.cached = 0;
    s.resident = false;
    stats_[r].finish_step = step_;
    finished_ += 1;
  }
  running_ = still_running;
  step_ += 1;
  in_step_ = false;
}

}  // namespace cpa
