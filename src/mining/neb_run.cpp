// NEB mining: the shared coordinator with the NEB engine and the neb-pool/1 client. The dataset file is loaded once;
// each GPU builds the factor table of a job's model (one per block, the slots alternating) before mining the job.
//
// nebhash+pearlhash (swap): NEB on TESS blocks, where the subset table makes it about 10x faster, and Pearl on Kepler
// blocks. Both pools stay connected; each GPU keeps both engines and mines whichever the current NEB block calls for
// (NEB on Kepler blocks too while the Pearl pool has no job, Pearl while the NEB pool has none).
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>

#include "algo/neb/dataset.hpp"
#include "algo/neb/neb_gpu.hpp"
#include "algo/pearl/pearl_gpu.hpp"
#include "core/console.hpp"
#include "algo/registry.hpp"
#include "gpu/kernels.hpp"
#include "mining/coordinator.hpp"
#include "pool/neb_pool.hpp"
#include "pool/pearl_pool.hpp"
#include "mining/swap.hpp"

namespace xm {

namespace {

const neb::Datasets* g_datasets = nullptr;

// Builds each new model's table on a CPU thread as soon as the pool sends the model, so a GPU switching to that block
// finds it ready in the shared cache (short TESS blocks last only seconds). One build at a time; models still queued
// when a newer one of the same slot arrives are dropped.
class TablePrebuilder {
 public:
  TablePrebuilder() : thread_([this] { run(); }) {}
  ~TablePrebuilder() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    thread_.join();
  }
  void add(const neb::H32& hash, int slot, const std::shared_ptr<const neb::Model>& m) {
    char hex[9];
    std::snprintf(hex, sizeof hex, "%02x%02x%02x%02x", hash[0], hash[1], hash[2], hash[3]);
    log_line(Tone::Dim, "NEB", std::string("model ") + hex + " (" + (slot == kTessSlot ? "TESS" : "Kepler") +
                                   ") received: building its table ahead of its block",
             Tone::Dim);
    {
      std::lock_guard<std::mutex> lk(mu_);
      for (auto it = queue_.begin(); it != queue_.end();)
        it = it->slot == slot ? queue_.erase(it) : it + 1;
      queue_.push_back({hash, slot, m});
    }
    cv_.notify_all();
  }

 private:
  struct Item {
    neb::H32 hash;
    int slot;
    std::shared_ptr<const neb::Model> model;
  };
  void run() {
    for (;;) {
      Item it;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
        if (stop_) return;
        it = queue_.front();
        queue_.erase(queue_.begin());
      }
      neb::DatasetView ds;
      if (!g_datasets || !g_datasets->view(it.slot, ds)) continue;
      try {
        neb::shared_table(*it.model, ds, it.hash, it.slot);
      } catch (const std::exception&) {
      }
    }
  }
  std::mutex mu_;
  std::condition_variable cv_;
  std::vector<Item> queue_;
  bool stop_ = false;
  std::thread thread_;
};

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
        const auto t0 = std::chrono::steady_clock::now();
        auto table = neb::shared_table(*job.model, ds, job.weights_hash, job.slot);
        if (!eng.set_table(table, *job.model, ds, err)) return false;
        tables.built_for(job);
        // one line per block, whichever GPU gets there first
        static std::atomic<uint32_t> shown{0};
        if (shown.exchange(job.height) != job.height) {
          char b[160];
          std::snprintf(b, sizeof b, "block %u (%s): %s, %.1f s", job.height, job.slot ? "TESS" : "Kepler",
                        table->subset ? ("subset table, " + std::to_string(table->sub.actives) + " of " +
                                         std::to_string(ds.n) + " samples active").c_str()
                                      : "factor table",
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
          info("NEB", b);
        }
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

// --- swap mode --------------------------------------------------------------------------------------------------

class SwapPool {
 public:
  using ResultFn = NebPool::ResultFn;
  SwapPool(std::unique_ptr<NebPool> n, std::unique_ptr<PearlPool> p) : neb_(std::move(n)), prl_(std::move(p)) {}
  void start() {
    neb_->start();
    prl_->start();
  }
  void stop() {
    neb_->stop();
    prl_->stop();
  }
  bool job(SwapJob& out, uint64_t& version) const {
    neb::Job nj;
    pearl::Job pj;
    uint64_t nv = 0, pv = 0;
    const bool n = neb_->job(nj, nv), p = prl_->job(pj, pv);
    return pick_swap_job(n, nj, nv, p, pj, pv, out, version);
  }
  bool connected() const { return neb_->connected() || prl_->connected(); }
  std::string endpoint() const { return neb_->endpoint() + " + " + prl_->endpoint(); }
  NebPool& neb() { return *neb_; }
  PearlPool& pearl() { return *prl_; }

 private:
  std::unique_ptr<NebPool> neb_;
  std::unique_ptr<PearlPool> prl_;
};

struct SwapTraits {
  static constexpr const char* kName = "nebhash+pearlhash";
  static constexpr bool kCpuRejectIsError = true;
  static constexpr int kStreams = 2;  // 0 = nebhash, 1 = pearlhash
  using Pool = SwapPool;
  using Job = SwapJob;
  struct Share {
    bool pearl = false;
    neb::Share neb;
    pearl::Share prl;
    bool is_block = false;
  };
  static int stream(const Job& j) { return j.pearl ? 1 : 0; }
  static const char* stream_name(int s) { return s ? "pearlhash" : "nebhash"; }
  static std::string check_config(const Config& cfg) {
    if (cfg.pools2.empty() || cfg.wallet2.empty())
      return "nebhash+pearlhash needs --pool2 and --wallet2 (the Pearl pool) besides --pool and --wallet (NEB)";
    return {};
  }
  static std::unique_ptr<Pool> make_pool(const Config& cfg, Pool::ResultFn cb) {
    return std::make_unique<Pool>(std::make_unique<NebPool>(cfg.pools, cfg.login(), cfg.password, cb),
                                  std::make_unique<PearlPool>(cfg.pools2, cfg.login2(), cfg.password2, cb));
  }
  // One schedule for both halves: during a window each half mines on its own fee pool.
  static FeePlan fee_plan() {
    FeePlan n = xm::fee_plan("nebhash"), p = xm::fee_plan("pearlhash");
    if (n.enabled != p.enabled)
      warn("FEE", "the swap mode needs a developer wallet for both NEB and Pearl: the dev fee is off");
    n.enabled = n.enabled && p.enabled;
    if (p.percent > n.percent) n.percent = p.percent;
    return n;
  }
  static std::unique_ptr<Pool> make_fee_pool(const FeePlan&, Pool::ResultFn cb) {
    const FeePlan n = xm::fee_plan("nebhash"), p = xm::fee_plan("pearlhash");
    return std::make_unique<Pool>(std::make_unique<NebPool>(n.pools, n.login, n.password, cb),
                                  std::make_unique<PearlPool>(p.pools, p.login, p.password, cb));
  }
  struct Engine {
    Engine(gpu::Device& dev, uint64_t seed, int intensity)
        : dev(dev), neb(dev, seed, neb::batch_attempts(intensity)),
          prl(dev, 16384, pearl::pass_columns(0), seed ^ 0x5eaf) {}
    // Each engine's init loads its kernels in place of the GPU's current set: Pearl's comes second, then the NEB
    // kernels are added back next to it.
    bool init(std::string& err) {
      if (!neb.init(err) || !prl.init(err)) return false;
      if (!gpu::add_kernels(dev, "neb", err)) {
        err = "NEB kernels next to Pearl's: " + err;
        return false;
      }
      return true;
    }
    // Pearl's set_job rebuilds the matrix commitments and B's noise (CPU + GPU work): coming back from a TESS block
    // to the same Pearl job keeps what is loaded instead.
    bool set_pearl(const pearl::Job& j, std::string& err) {
      if (have_prl && j.id == loaded_prl.id && j.header == loaded_prl.header && j.share_nbits == loaded_prl.share_nbits &&
          j.salted == loaded_prl.salted)
        return true;
      static const bool prof = std::getenv("XM_NEB_PROFILE") != nullptr;
      const auto t0 = std::chrono::steady_clock::now();
      have_prl = prl.set_job(j, err);
      if (prof)
        std::fprintf(stderr, "swap: pearl set_job %.0f ms\n",
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
      if (have_prl) loaded_prl = j;
      return have_prl;
    }
    pearl::Job loaded_prl;
    bool have_prl = false;
    gpu::Device& dev;
    bool set_job(const Job& job, std::string& err) {
      if (!job.pearl && !neb.set_job(job.neb, err)) {
        // A NEB table that cannot be built or uploaded (e.g. GPU memory next to Pearl's buffers) must not stop the
        // GPU: mine Pearl through this block instead, if there is a Pearl job.
        if (!job.has_prl) return false;
        static std::atomic<uint32_t> warned{0};
        if (warned.exchange(job.neb_height) != job.neb_height)
          warn("SWAP", "block " + std::to_string(job.neb_height) + ": NEB failed (" + err + "); mining Pearl instead");
        err.clear();
        pearl_now = true;
        return set_pearl(job.prl, err);
      }
      pearl_now = job.pearl;
      // one console line per switch, whichever GPU sees it first
      static std::atomic<int> shown{-1};
      if (shown.exchange(job.pearl ? 1 : 0) != (job.pearl ? 1 : 0)) {
        const std::string block = job.neb_slot < 0 ? std::string("no NEB job")
                                                   : std::string(job.neb_slot == kTessSlot ? "TESS" : "Kepler") +
                                                         " block " + std::to_string(job.neb_height);
        info("SWAP", block + ": " + (job.pearl ? "pearlhash" : "nebhash"));
      }
      return job.pearl ? set_pearl(job.prl, err) : true;
    }
    uint64_t cpu_rejects() const { return neb.cpu_rejects() + prl.cpu_rejects(); }
    NebTraits::Engine neb;
    pearl::Engine prl;
    bool pearl_now = false;
  };
  static std::unique_ptr<Engine> make_engine(gpu::Device& dev, uint64_t seed, int intensity) {
    return std::make_unique<Engine>(dev, seed, intensity);
  }
  static int engine_stream(const Engine& e) { return e.pearl_now ? 1 : 0; }
  static double iterate(Engine& e, std::vector<Share>& shares, std::string& err) {
    double h = 0;
    if (e.pearl_now) {
      std::vector<pearl::Share> ps;
      h = e.prl.iterate(ps, err);
      for (auto& s : ps) {
        Share x;
        x.pearl = true;
        x.is_block = s.is_block;
        x.prl = std::move(s);
        shares.push_back(std::move(x));
      }
    } else {
      std::vector<neb::Share> ns;
      h = NebTraits::iterate(e.neb, ns, err);
      for (auto& s : ns) {
        Share x;
        x.is_block = s.is_block;
        x.neb = std::move(s);
        shares.push_back(std::move(x));
      }
    }
    return h;
  }
  static bool is_stale(const std::string& err) {
    return NebTraits::is_stale(err) || err.find("tale") != std::string::npos || err.find("not found") != std::string::npos;
  }
  static void submit(Pool& p, const Share& s, int unit, double rate) {
    if (s.pearl) p.pearl().submit(s.prl, unit, rate);
    else p.neb().submit(s.neb, unit);
  }
  static void report_rate(Pool& p, double total) { p.neb().report_rate(total); }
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
  static TablePrebuilder prebuild;
  // The swap mode mines Kepler blocks with Pearl: building Kepler tables would only delay the next TESS one.
  static bool tess_only = false;
  tess_only = find_algorithm(cfg.algorithm) && std::string(find_algorithm(cfg.algorithm)->name) == "nebhash+pearlhash";
  NebPool::set_model_hook([](const neb::H32& h, int slot, const std::shared_ptr<const neb::Model>& m) {
    if (!tess_only || slot == kTessSlot) prebuild.add(h, slot, m);
  });
  if (find_algorithm(cfg.algorithm) && std::string(find_algorithm(cfg.algorithm)->name) == "nebhash+pearlhash") {
    info("SWAP", "NEB on TESS blocks (--pool), Pearl on Kepler blocks (--pool2)");
    return run_mining<SwapTraits>(cfg, devs);
  }
  return run_mining<NebTraits>(cfg, devs);
}

}  // namespace xm
