// Executor for simulate-only replays: the schedule runs, no attention is computed.
#include "executor.h"

namespace cpa {
namespace {

class SimExecutor : public Executor {
 public:
  StepTiming run(const StepPlan&) override { return StepTiming{}; }
  std::string describe() const override { return "none (simulate only)"; }
};

}  // namespace

std::unique_ptr<Executor> make_sim_executor() { return std::make_unique<SimExecutor>(); }

}  // namespace cpa
