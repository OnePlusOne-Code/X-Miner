// NEB mining: the shared coordinator with the NEB engine and the neb-pool/1 client. The dataset file is loaded once;
// each GPU builds the factor table of a job's model (one per block, the slots alternating) before mining the job.
#include <chrono>
#include <memory>

#include "algo/neb/dataset.hpp"
#include "algo/neb/neb_gpu.hpp"
#include "core/console.hpp"
#include "mining/coordinator.hpp"
#include "pool/neb_pool.hpp"

namespace xm {

namespace {

const neb::Datasets* g_datasets = nullptr;

struct NebTraits {
  static constexpr const char* kName = "nebhash";
  static constexpr bool kCpuRejectIsError = true;  // the GPU compares full tickets: a CPU reject is a wrong result
  using Pool = NebPool;
  using Job = neb::Job;
  using Share = neb::Share;
  struct Engine {
    Engine(gpu::Device& dev, uint64_t seed, uint32_t b) : eng(dev, seed), batch(b) {}
    bool init(std::string& err) { return eng.init(err); }
    bool set_job(const Job& job, std::string& err) {
      if (!job.model) {
        err = "job without a model";
        return false;
      }
      if (tables.needs(job)) {
        neb::DatasetView ds;
        if (!g_datasets->view(job.slot, ds)) {
          err = "neb-datasets.bin has no dataset " + std::to_string(job.slot) + " (the network needs a newer file)";
          return false;
        }
        tables.invalidate();
        if (!eng.set_table(neb::shared_table(*job.model, ds, job.weights_hash, job.slot), *job.model, ds, err)) return false;
        tables.built_for(job);
      }
      return eng.set_job(job, err);
    }
    uint64_t cpu_rejects() const { return eng.cpu_rejects(); }
    neb::Engine eng;
    neb::TableSwitch tables;
    uint32_t batch;
  };
  static std::unique_ptr<Engine> make_engine(gpu::Device& dev, uint64_t seed, int intensity) {
    return std::make_unique<Engine>(dev, seed, neb::batch_attempts(intensity));
  }
  static double iterate(Engine& e, std::vector<Share>& shares, std::string& err) {
    return e.eng.iterate(e.batch, shares, err);
  }
  static bool is_stale(const std::string& err) {
    return err.find("expired") != std::string::npos || err.find("duplicate") != std::string::npos ||
           err.find("connection lost") != std::string::npos;
  }
  static void submit(Pool& p, const Share& s, int unit, double) { p.submit(s, unit); }
  static void report_rate(Pool& p, double total) { p.report_rate(total); }
};

}  // namespace

int run_neb(const Config& cfg, const std::vector<gpu::DeviceInfo>& devs) {
  static neb::Datasets datasets;
  std::string err;
  const std::string path = cfg.neb_dataset.empty() ? neb::default_dataset_path() : cfg.neb_dataset;
  if (!datasets.load(path, err)) {
    error("NEB", err);
    return 2;
  }
  info("NEB", "dataset " + path + " (" + std::to_string(datasets.count()) + " datasets, " + datasets.hash_hex().substr(0, 16) +
                  "...)");
  g_datasets = &datasets;
  NebPool::set_expected_dataset(datasets.hash_hex());
  return run_mining<NebTraits>(cfg, devs);
}

}  // namespace xm
