// What a run mines on: the GPUs, the CPU, or nothing (an error). Decided from the command line alone, before any
// GPU runtime is loaded, so CPU-only machines never touch a GPU library.
#pragma once

#include <string>
#include <vector>

#include "algo/registry.hpp"
#include "core/config.hpp"

namespace xm {

struct RunPlan {
  bool gpu = false, cpu = false;
  std::string error;                  // non-empty: nothing to mine; print and exit 2
  std::vector<std::string> warnings;  // print and continue
};

RunPlan plan_run(const Config& cfg, const AlgorithmInfo& algo);

enum class Route { Gpu, Cpu, Error };
inline Route route_for(const Config& cfg, const AlgorithmInfo& algo) {
  const RunPlan p = plan_run(cfg, algo);
  return !p.error.empty() ? Route::Error : p.cpu ? Route::Cpu : Route::Gpu;
}

}  // namespace xm
