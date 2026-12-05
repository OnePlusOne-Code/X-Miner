#include "core/run_plan.hpp"

namespace xm {

RunPlan plan_run(const Config& cfg, const AlgorithmInfo& algo) {
  RunPlan p;
  const std::string name = algo.name;
  if (algo.cpu) {
    if (cfg.disable_cpu) {
      p.error = name + " is a CPU algorithm and --disable-cpu is set: nothing to mine";
      return p;
    }
    p.cpu = true;
    return p;
  }
  if (cfg.disable_gpu) {
    p.error = name + " is a GPU algorithm and --disable-gpu is set: nothing to mine";
    return p;
  }
  p.gpu = true;
  if (cfg.cpu_opts_given)
    p.warnings.push_back("--cpu-* options are only used with a CPU algorithm (-a randomx); ignored for " + name);
  return p;
}

}  // namespace xm
