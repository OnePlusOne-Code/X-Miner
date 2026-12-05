// Mining coordinator for CPU algorithms: N worker threads on one shared engine (RandomX: one dataset, one VM per
// thread), the user's pool plus dev-fee routing, one stats row of type "cpu", API/dashboard and console. The GPU
// coordinator (coordinator.hpp) is not involved, and no GPU runtime is loaded. An algorithm plugs in through:
//
//   struct Traits {
//     static constexpr const char* kName;                 // --algorithm name, also the dev-fee key
//     using Pool; using Job; using Share; using Engine; using Worker;
//     static std::unique_ptr<Engine> make_engine(const Config&);
//     static bool ready_for(Engine&, const Job&);          // the engine already holds this job's seed / key
//     static bool prepare(Engine&, const Job&, std::string& err);  // (re)build for the job's seed; no worker hashing
//     static std::unique_ptr<Worker> make_worker(Engine&, std::string& err);
//     static uint32_t run(Worker&, const Job&, uint32_t nonce0, uint32_t count, std::vector<Share>&);  // 0 = stale
//     static bool is_stale(const std::string& pool_error);
//     static void submit(Pool&, const Share&, int tag);
//     static void report_rate(Pool&, double total_rate);
//     static int auto_threads();                           // thread count when --cpu-threads is not given
//     static int nonce_bits(const Job&);                   // 32, or 24 when the pool owns the top nonce byte
//   };
#pragma once

#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <vector>

#include "api/api.hpp"
#include "core/config.hpp"
#include "core/console.hpp"
#include "core/report.hpp"
#include "core/stats.hpp"
#include "core/stop.hpp"
#include "cpu/cpuinfo.hpp"
#include "cpu/threads.hpp"
#include "mining/fee_router.hpp"

namespace xm {

template <class T>
int run_cpu_mining(const Config& cfg) {
  using Pool = typename T::Pool;
  using Job = typename T::Job;
  using Share = typename T::Share;
  using Worker = typename T::Worker;
  constexpr uint32_t kBatch = 256;  // nonces per run() call: a job change is seen within one batch
  auto& stop = stop_flag();
  if (cfg.pools.empty() || cfg.wallet.empty()) {
    error("POOL", std::string(T::kName) + " needs --pool and --wallet");
    return 2;
  }
  const auto& ci = cpu::info();
  const int n_threads = cfg.cpu_threads > 0 ? cfg.cpu_threads : T::auto_threads();
  std::vector<int> placement = cfg.cpu_affinity;
  const bool pinned = !placement.empty() || n_threads <= ci.logical;
  if (placement.empty()) placement = cpu::spread_order(ci.cores);
  info("CPU", ci.brand + ": " + std::to_string(ci.cores.size()) + " cores, " + std::to_string(ci.logical) +
                  " threads, L3 " + std::to_string(ci.l3_bytes >> 20) + " MiB; mining with " +
                  std::to_string(n_threads) + " threads, priority " + std::to_string(cfg.cpu_priority) +
                  (cfg.cpu_affinity.empty() ? "" : ", pinned to --cpu-affinity"));

  Stats stats(1);
  stats.set_name(0, ci.brand);
  stats.set_type(0, "cpu");
  std::mutex rs_mu;
  RunState rs;
  rs.algorithm = T::kName;
  FeePlan plan = fee_plan(T::kName);
  if (!plan.enabled) {
    if (const FeeTarget* ft = fee_target(T::kName); ft && ft->percent <= 0)
      info("FEE", std::string("no dev fee on ") + T::kName);
    else
      warn("FEE", "no developer wallet in this build: the dev fee is off");
  }

  auto on_result = [&](bool fee) {
    return [&, fee](bool ok, const std::string& err, const std::string& job, int, double work) {
      const bool stale = !ok && T::is_stale(err);
      stats.share(0, ok, stale, fee, work);
      const std::string who = fee ? "dev fee share" : "share";
      if (ok) {
        log_line(Tone::Ok, "LOCK", who + " accepted  cpu  job " + job);
        record_event("LOCK", "cpu · " + who + " accepted");
      } else if (stale) {
        log_line(Tone::Gold, "STAL", who + " stale  cpu  " + err, Tone::Dim);
        record_event("STAL", "cpu · " + err);
      } else {
        log_line(Tone::Red, "MISS", who + " rejected  cpu  " + err, Tone::Red);
        record_event("MISS", "cpu · " + err);
      }
    };
  };
  Pool pool(cfg.pools, cfg.login(), cfg.password, on_result(false));
  pool.start();
  FeeRouter<Pool, Job> router(pool, plan, on_result(true));

  std::unique_ptr<ApiServer> api;
  if (cfg.api_enable) {
    api = std::make_unique<ApiServer>(cfg.api_host, cfg.api_port, [&] {
      std::lock_guard<std::mutex> lk(rs_mu);
      return build_summary(stats.snapshot(), rs);
    });
    std::string err;
    if (api->start(err))
      info("API", "dashboard at http://" + cfg.api_host + ":" + std::to_string(cfg.api_port) + "/");
    else {
      warn("API", err);
      api.reset();
    }
  }

  auto engine = T::make_engine(cfg);
  // Workers hash under a shared lock; a seed change takes it exclusively, so the dataset is never rebuilt under a
  // hashing VM. The first thread to see the new seed rebuilds; the others wait, then make new workers.
  std::shared_mutex prep_mu;
  std::atomic<uint64_t> hashes{0};
  std::atomic<int> exit_code{0};
  std::vector<std::thread> threads;
  for (int k = 0; k < n_threads; ++k) {
    threads.emplace_back([&, k] {
      if (pinned) cpu::pin_this_thread(placement[size_t(k) % placement.size()]);
      cpu::set_this_thread_priority(cfg.cpu_priority);
      std::unique_ptr<Worker> worker;
      uint32_t start = cpu::nonce_start(k, n_threads);
      uint64_t slice = cpu::nonce_slice(n_threads);
      uint64_t have = 0, off = 0;
      std::vector<Share> shares;
      while (!stop) {
        Job job;
        uint64_t ver = 0;
        bool fee = false;
        if (!router.job(job, ver, fee)) {
          std::this_thread::sleep_for(std::chrono::milliseconds(200));
          continue;
        }
        if (ver != have) {
          have = ver;
          off = 0;
          const int bits = T::nonce_bits(job);  // 24: the pool owns the top byte; slice the low 24 bits only
          slice = (uint64_t(1) << bits) / uint64_t(n_threads);
          start = static_cast<uint32_t>(uint64_t(k) * slice);
        }
        bool ready;
        {
          std::shared_lock<std::shared_mutex> lk(prep_mu);
          ready = T::ready_for(*engine, job);
        }
        if (!ready) {
          std::unique_lock<std::shared_mutex> lk(prep_mu);
          if (!T::ready_for(*engine, job)) {
            info("CPU", "building the RandomX dataset for a new seed (mining pauses for a few seconds)");
            const auto t0 = std::chrono::steady_clock::now();
            std::string err;
            if (!T::prepare(*engine, job, err)) {
              error("CPU", err);
              exit_code = 4;
              stop = true;
              return;
            }
            char b[96];
            std::snprintf(b, sizeof b, "dataset ready in %.1f s",
                          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            info("CPU", b);
          }
          worker.reset();
        }
        std::shared_lock<std::shared_mutex> lk(prep_mu);
        if (!T::ready_for(*engine, job)) continue;  // reseeded again in between
        if (!worker) {
          std::string err;
          worker = T::make_worker(*engine, err);
          if (!worker) {
            error("CPU", err);
            exit_code = 4;
            stop = true;
            return;
          }
        }
        if (off + kBatch > slice) off = 0;
        shares.clear();
        const uint32_t done = T::run(*worker, job, start + static_cast<uint32_t>(off), kBatch, shares);
        lk.unlock();
        if (done == 0) {  // made before a reseed
          worker.reset();
          continue;
        }
        off += done;
        hashes += done;
        for (const auto& s : shares) {
          if (s.is_block) log_line(Tone::Gold, "BLCK", "block candidate found by the CPU!");
          router.with_pool(fee, [&](Pool& p) { T::submit(p, s, 0); });
        }
      }
    });
  }

  auto last_table = std::chrono::steady_clock::now(), last_tick = last_table;
  uint64_t seen = 0;
  double rate = 0;
  while (!stop) {
    std::this_thread::sleep_for(std::chrono::seconds(1));
    auto now = std::chrono::steady_clock::now();
    const double dt = std::chrono::duration<double>(now - last_tick).count();
    router.tick(dt);
    last_tick = now;
    const uint64_t h = hashes.load(), delta = h - seen;
    seen = h;
    if (delta) {
      stats.add_hashes(0, double(delta), dt);
      rate = rate == 0 ? delta / dt : 0.9 * rate + 0.1 * (delta / dt);
    }
    T::report_rate(pool, rate);
    {
      std::lock_guard<std::mutex> lk(rs_mu);
      rs.connected = router.connected();
      rs.pool = router.endpoint();
      rs.fee_percent = router.percent();
      rs.fee_window = router.on_fee();
      rs.fee_next_s = router.seconds_to_window();
    }
    if (now - last_table > std::chrono::seconds(30)) {
      std::lock_guard<std::mutex> lk(rs_mu);
      print_stats_table(stats.snapshot(), rs);
      last_table = now;
    }
  }
  info("STOP", "shutting down");
  for (auto& t : threads) t.join();
  pool.stop();
  if (api) api->stop();
  return exit_code;
}

}  // namespace xm
