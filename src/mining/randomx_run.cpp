// RandomX (rx/0, Monero) mining on the CPU: the CPU coordinator with the RandomX engine and the Monero pool.
#include "algo/cpu/randomx/rx_engine.hpp"
#include "cpu/cpuinfo.hpp"
#include "mining/cpu_coordinator.hpp"
#include "pool/monero_pool.hpp"

namespace xm {

namespace {

struct RandomxTraits {
  static constexpr const char* kName = "randomx";
  using Pool = MoneroPool;
  using Job = rx::Job;
  using Share = rx::Share;
  using Engine = rx::Engine;
  using Worker = rx::Worker;
  static std::unique_ptr<Engine> make_engine(const Config& cfg) {
    rx::EngineOptions o;
    o.huge_pages = cfg.cpu_huge_pages;
    o.threads = cfg.cpu_threads > 0 ? cfg.cpu_threads : auto_threads();
    return std::make_unique<Engine>(o);
  }
  static bool ready_for(Engine& e, const Job& j) { return e.has_seed(j.seed); }
  static bool prepare(Engine& e, const Job& j, std::string& err) {
    if (!e.prepare(j.seed, err)) return false;
    info("CPU", std::string("dataset in ") + (e.large_pages_active() ? "large pages" : "normal pages"));
    return true;
  }
  static std::unique_ptr<Worker> make_worker(Engine& e, std::string& err) { return e.make_worker(err); }
  static uint32_t run(Worker& w, const Job& j, uint32_t nonce0, uint32_t count, std::vector<Share>& out) {
    return w.run(j, nonce0, count, out);
  }
  static bool is_stale(const std::string& err) {
    return err.find("tale") != std::string::npos || err.find("expired") != std::string::npos ||
           err.find("nvalid job") != std::string::npos;
  }
  static void submit(Pool& p, const Share& s, int tag) { p.submit(s, tag); }
  static void report_rate(Pool& p, double total) { p.report_rate(total); }
  static int nonce_bits(const Job& j) { return j.nicehash ? 24 : 32; }
  static int auto_threads() { return cpu::rx_auto_threads(cpu::info().l3_bytes, cpu::info().logical); }
};

}  // namespace

int run_randomx(const Config& cfg) { return run_cpu_mining<RandomxTraits>(cfg); }

}  // namespace xm
