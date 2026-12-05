// Linked into replay_sim, the build without CUDA.
#include <stdexcept>

#include "executor.h"

namespace cpa {

std::unique_ptr<Executor> make_gpu_executor(const GpuExecutorConfig&) {
  throw std::runtime_error(
      "this build has no CUDA support, so --executor gpu is unavailable; "
      "pass --executor sim for a simulate-only replay, or build with nvcc (make) to get 'replay'");
}

}  // namespace cpa
