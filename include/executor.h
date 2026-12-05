// What the replay driver does with each scheduler step: nothing (simulate) or run it on a GPU.
#pragma once
#include <cstdint>
#include <memory>
#include <string>

#include "scheduler.h"

namespace cpa {

struct StepTiming {
  double upload_us = 0;  // host time from starting to build the step's tables until every
                         // upload has completed (the stream is synchronised)
  double gen_us = 0;     // cudaEvent time of the KV and Q generation kernels (not real prefill)
  double attn_us = 0;    // cudaEvent time of the attention kernels
  double checksum_us = 0;  // host time of the --checksum copy and hash; excluded from wall_ms
};

class Executor {
 public:
  virtual ~Executor() = default;
  virtual StepTiming run(const StepPlan& plan) = 0;
  virtual std::string describe() const = 0;
  virtual std::string device_name() const { return "none"; }  // e.g. "NVIDIA A100-SXM4-80GB"
  // Order-independent checksum of every attention output so far. Two replays that attend
  // over the same tokens must agree, whatever pages they used. Only computed when the
  // executor was created with checksum = true, because it copies outputs to the host.
  virtual std::uint64_t output_checksum() const { return 0; }
  // Host copy of the last step's outputs, [batch slot][head][128], valid until the next run().
  // Only available with checksum = true; otherwise nullptr. Used by the tests.
  virtual const float* last_outputs() const { return nullptr; }
};

struct GpuExecutorConfig {
  int pool_pages = 0;
  int heads = 32;
  int max_running = 256;
  int max_context = 2048;       // longest attend_len in the trace
  std::string kernel = "splitk";  // basic | opt | splitk
  int chunk_tokens = 128;
  std::uint64_t data_seed = 1;
  bool checksum = false;
};

std::unique_ptr<Executor> make_sim_executor();
// Throws std::runtime_error in builds without CUDA (src/gpu_executor_stub.cpp).
std::unique_ptr<Executor> make_gpu_executor(const GpuExecutorConfig& cfg);

}  // namespace cpa
