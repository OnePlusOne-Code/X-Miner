// Mining coordinator shared by all algorithms: one engine thread per GPU, the user's pool plus dev-fee routing,
// stats, sensors, API/dashboard and console. An algorithm plugs in through a traits type:
//
//   struct Traits {
//     static constexpr const char* kName;                 // --algorithm name, also the dev-fee key
//     static constexpr bool kCpuRejectIsError;            // a CPU re-check failure means a bad GPU result
//     using Pool; using Job; using Share; using Engine;   // Pool: ResultFn, start/stop/job/submit/connected/endpoint
//     static std::unique_ptr<Engine> make_engine(gpu::Device&, uint64_t seed, int intensity);  // 0 = auto
//     static double iterate(Engine&, std::vector<Share>&, std::string& err);  // hashes done, 0 = error
//     static bool is_stale(const std::string& pool_error);
//     static void submit(Pool&, const Share&, int unit, double unit_rate);
//     static void report_rate(Pool&, double total_rate);  // pool-side hashrate report (may do nothing)
//   };
#pragma once

#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "algo/registry.hpp"
#include "api/api.hpp"
#include "core/config.hpp"
#include "core/console.hpp"
#include "core/report.hpp"
#include "core/stop.hpp"
#include "core/stats.hpp"
#include "gpu/gpu.hpp"
#include "gpu/sensors.hpp"
#include "mining/fee_router.hpp"

namespace xm {

// quick_exit (main's handler restores GPU tuning) with a 20 s limit: restoring a GPU that fell off the bus can block
// in the driver, and a miner that never exits keeps the launcher from restarting it.
[[noreturn]] inline void quick_exit_by_deadline(int code) {
  std::thread([code] {
    std::this_thread::sleep_for(std::chrono::seconds(20));
    std::_Exit(code);
  }).detach();
  std::quick_exit(code);
}

// Engines with set_unit(unit, units) (Beam) learn their GPU index, to split a short pool nonce space between GPUs.
template <class E, class = void>
struct has_set_unit : std::false_type {};
template <class E>
struct has_set_unit<E, std::void_t<decltype(std::declval<E&>().set_unit(0, 1))>> : std::true_type {};
template <class T, class E>
void tell_unit(E* eng, size_t unit, size_t units) {
  if constexpr (has_set_unit<E>::value) {
    if (eng) eng->set_unit(static_cast<int>(unit), static_cast<int>(units));
  }
}

// Optional traits hooks for modes that mine more than one algorithm (the nebhash+pearlhash swap):
//   static constexpr int kStreams;                       // algorithms; stats and rates are kept per algorithm
//   static int stream(const Job&);                       // the algorithm a job belongs to (0 .. kStreams-1)
//   static const char* stream_name(int);                 // shown after the GPU name in the stats table
//   static std::string check_config(const Config&);      // extra option checks: an error, or empty
//   static std::unique_ptr<Pool> make_pool(const Config&, typename Pool::ResultFn);   // the user's pool
//   static FeePlan fee_plan();                           // the dev-fee plan (default: fee_plan(kName))
//   static std::unique_ptr<Pool> make_fee_pool(const FeePlan&, typename Pool::ResultFn);
//   static int engine_stream(const Engine&);             // the algorithm the engine mines after set_job (it may fall
//                                                        // back from the job's own one), else stream(job)
template <class T, class = void>
struct streams_of : std::integral_constant<int, 1> {};
template <class T>
struct streams_of<T, std::void_t<decltype(T::kStreams)>> : std::integral_constant<int, T::kStreams> {};
template <class T, class = void>
struct has_make_pool : std::false_type {};
template <class T>
struct has_make_pool<T, std::void_t<decltype(T::make_pool(std::declval<const Config&>(),
                                                           std::declval<typename T::Pool::ResultFn>()))>>
    : std::true_type {};
template <class T, class = void>
struct has_fee_hooks : std::false_type {};
template <class T>
struct has_fee_hooks<T, std::void_t<decltype(T::fee_plan()),
                                    decltype(T::make_fee_pool(std::declval<const FeePlan&>(),
                                                              std::declval<typename T::Pool::ResultFn>()))>>
    : std::true_type {};
template <class T, class = void>
struct has_engine_stream : std::false_type {};
template <class T>
struct has_engine_stream<T, std::void_t<decltype(T::engine_stream(std::declval<const typename T::Engine&>()))>>
    : std::true_type {};
template <class T, class = void>
struct has_check_config : std::false_type {};
template <class T>
struct has_check_config<T, std::void_t<decltype(T::check_config(std::declval<const Config&>()))>> : std::true_type {};

template <class T>
int run_mining(const Config& cfg, const std::vector<gpu::DeviceInfo>& devs) {
  using Pool = typename T::Pool;
  using Job = typename T::Job;
  using Share = typename T::Share;
  constexpr int kStreams = streams_of<T>::value;
  auto stream_of = [](const Job& j) {
    if constexpr (kStreams > 1) return T::stream(j);
    else return (static_cast<void>(j), 0);
  };
  auto& stop = stop_flag();
  if (cfg.pools.empty() || cfg.wallet.empty()) {
    error("POOL", std::string(T::kName) + " needs --pool and --wallet");
    return 2;
  }
  if constexpr (has_check_config<T>::value) {
    if (std::string e = T::check_config(cfg); !e.empty()) {
      error("POOL", e);
      return 2;
    }
  }

  // Stats unit u = stream * GPUs + GPU index (one row per GPU and algorithm).
  const size_t n_dev = devs.size();
  Stats stats(n_dev * kStreams);
  for (int s = 0; s < kStreams; ++s)
    for (size_t i = 0; i < n_dev; ++i) {
      std::string name = devs[i].name;
      if constexpr (kStreams > 1) {
        name += std::string(" · ") + T::stream_name(s);
        stats.set_group(static_cast<int>(s * n_dev + i), s, T::stream_name(s), static_cast<int>(i));
      }
      stats.set_name(static_cast<int>(s * n_dev + i), name, devs[i].pci_bus);
    }
  std::mutex rs_mu;
  RunState rs;
  rs.algorithm = T::kName;
  FeePlan plan;
  if constexpr (has_fee_hooks<T>::value) plan = T::fee_plan();
  else plan = fee_plan(T::kName);
  if (plan.enabled) {
  } else if (const FeeTarget* ft = fee_target(T::kName); ft && ft->percent <= 0)
    info("FEE", std::string("no dev fee on ") + T::kName);
  else
    warn("FEE", "no developer wallet in this build: the dev fee is off");

  auto on_result = [&](bool fee) {
    return [&, fee](bool ok, const std::string& err, const std::string& job, int dev, double work) {
      const bool stale = !ok && T::is_stale(err);
      stats.share(dev, ok, stale, fee, work);
      std::string who = fee ? "dev fee share" : "share", unit = "unit " + std::to_string(dev % int(n_dev ? n_dev : 1));
      if constexpr (kStreams > 1) who = std::string(T::stream_name(dev / int(n_dev ? n_dev : 1))) + " " + who;
      if (ok) {
        log_line(Tone::Ok, "LOCK", who + " accepted  " + unit + "  job " + job);
        record_event("LOCK", unit + " · " + who + " accepted");
      } else if (stale) {
        log_line(Tone::Gold, "STAL", who + " stale  " + unit + "  " + err, Tone::Dim);
        record_event("STAL", unit + " · " + err);
      } else {
        log_line(Tone::Red, "MISS", who + " rejected  " + unit + "  " + err, Tone::Red);
        record_event("MISS", unit + " · " + err);
      }
    };
  };
  std::unique_ptr<Pool> user_pool;
  if constexpr (has_make_pool<T>::value) user_pool = T::make_pool(cfg, on_result(false));
  else user_pool = std::make_unique<Pool>(cfg.pools, cfg.login(), cfg.password, on_result(false));
  Pool& pool = *user_pool;
  pool.start();
  typename FeeRouter<Pool, Job>::Factory fee_factory;
  if constexpr (has_fee_hooks<T>::value) fee_factory = [](const FeePlan& p, typename Pool::ResultFn cb) {
    return T::make_fee_pool(p, std::move(cb));
  };
  FeeRouter<Pool, Job> router(pool, plan, on_result(true), fee_factory);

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

  // Watchdog: exit (so the launcher's restart loop recovers the GPU) after kMaxGpuErrors consecutive GPU errors, or
  // when no GPU could be started. A GPU that makes no progress for kStallSeconds while there is work is stuck inside
  // the driver (a hung kernel, or a card that fell off the bus): its thread cannot be stopped or joined, and the
  // process cannot finish exiting while that thread is stuck, so a restart would hang too and leave every GPU idle.
  // That GPU is retired instead and the others keep mining; only when no GPU is left does the miner exit.
  constexpr int kMaxGpuErrors = 10;
  constexpr int kInitRetries = 5;  // start-up retries on out of GPU memory, 5 s apart
  constexpr int kStallSeconds = 120;
  std::atomic<int> exit_code{0}, init_failed{0};
  auto steady_s = [] {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  };
  std::vector<std::atomic<double>> last_progress(devs.size());  // steady seconds; 0 = not started / waiting
  for (auto& t : last_progress) t = 0;
  std::vector<std::atomic<bool>> retired(devs.size()), started(devs.size());
  for (size_t i = 0; i < devs.size(); ++i) retired[i] = started[i] = false;
  auto give_up = [&](int code, const std::string& why) {
    error("WDOG", why + "; exiting so the launcher can restart X-Miner");
    exit_code = code;
    stop = true;
  };

  // Thermal pause (--gpu-off-temperature): a GPU at or above its off temperature stops launching work until it
  // cools to its resume temperature. The sensor loop below sets the flags.
  std::vector<std::atomic<bool>> hot(devs.size());
  for (auto& h : hot) h = false;

  std::vector<std::thread> workers;
  std::vector<std::atomic<double>> rates(n_dev * kStreams);  // per stats unit
  std::vector<std::atomic<int>> cur_stream(n_dev);  // the algorithm each GPU mines now (its power goes to that row)
  for (auto& c : cur_stream) c = 0;
  for (auto& r : rates) r = 0;
  for (size_t i = 0; i < devs.size(); ++i) {
    workers.emplace_back([&, i] {
      const std::string unit = "unit " + std::to_string(i);
      auto dev = gpu::open(devs[i]);
      const uint64_t seed = 0x9e3779b97f4a7c15ull ^ (uint64_t(i) << 40) ^
                            static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
      auto eng = T::make_engine(*dev, seed, cfg.intensity_for(i));
      tell_unit<T>(eng.get(), i, devs.size());
      std::string err;
      // Out of GPU memory at start is often a miner that is still exiting (a quick restart): retry a few times.
      for (int attempt = 1; !eng->init(err); ++attempt) {
        std::string low = err;
        for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        const bool oom = low.find("out of memory") != std::string::npos ||
                         low.find("outofmemory") != std::string::npos ||
                         low.find("not enough gpu memory") != std::string::npos;
        if (!oom || attempt > kInitRetries || stop) {
          error("GPU", unit + " " + devs[i].name + ": " + err);
          ++init_failed;
          return;
        }
        warn("GPU", unit + " " + devs[i].name + ": " + err + "; retrying in 5 s (" + std::to_string(attempt) + "/" +
                        std::to_string(kInitRetries) + ")");
        eng.reset();  // frees what the failed init allocated
        for (int t = 0; t < 50 && !stop; ++t) std::this_thread::sleep_for(std::chrono::milliseconds(100));
        eng = T::make_engine(*dev, seed, cfg.intensity_for(i));
        tell_unit<T>(eng.get(), i, devs.size());
        err.clear();
      }
      if (experimental_gpu(devs[i]))
        warn("GPU", unit + " " + devs[i].name + " (" + devs[i].arch +
                          "): experimental, not tested on this GPU model; run x-miner --selftest to check it");
      started[i] = true;
      int errors = 0;  // consecutive
      auto gpu_error = [&](const std::string& e) {
        error("GPU", unit + ": " + e);
        if (++errors >= kMaxGpuErrors) give_up(3, unit + ": " + std::to_string(errors) + " GPU errors in a row");
        std::this_thread::sleep_for(std::chrono::seconds(1));
      };
      uint64_t have = 0, rejects_seen = 0, wd_passes = 0;
      bool job_fee = false;
      double rate = 0;
      int stream = 0;  // the algorithm of the current job
      auto su = [&] { return static_cast<int>(stream * n_dev + i); };
      while (!stop && !retired[i]) {
        if (hot[i]) {
          last_progress[i] = 0;  // paused, not stalled
          for (int s = 0; s < kStreams; ++s) rates[s * n_dev + i] = 0;
          rate = 0;
          std::this_thread::sleep_for(std::chrono::milliseconds(250));
          continue;
        }
        Job job;
        uint64_t ver = 0;
        bool fee = false;
        if (!router.job(job, ver, fee)) {
          last_progress[i] = 0;  // waiting for work is not a stall
          std::this_thread::sleep_for(std::chrono::milliseconds(200));
          continue;
        }
        if (last_progress[i] == 0) last_progress[i] = steady_s();
        if (ver != have) {
          bool ok = false;
          try {
            ok = eng->set_job(job, err);
          } catch (const std::exception& e) {  // e.g. an implausible height asking for a huge cache
            err = std::string("job setup failed: ") + e.what();
          }
          if (!ok) {
            gpu_error(err);
            continue;
          }
          have = ver;
          job_fee = fee;
          int ns = stream_of(job);
          if constexpr (has_engine_stream<T>::value) ns = T::engine_stream(*eng);
          if (ns != stream) {  // another algorithm: its own rate from scratch
            rates[su()] = 0;
            rate = 0;
            stream = ns;
            cur_stream[i] = ns;
          }
          last_progress[i] = steady_s();  // a long job setup (DAG or table build) is progress, not a stall
        }
        std::vector<Share> shares;
        auto t0 = std::chrono::steady_clock::now();
        double h = T::iterate(*eng, shares, err);
        // Developer: XM_WDOG_TEST = "errors" or "stall" (every GPU) or "stall:N" (unit N only), after 3 passes.
        static const char* wd_test = std::getenv("XM_WDOG_TEST");
        if (wd_test && ++wd_passes > 3) {
          if (wd_test[0] == 'e') h = 0, err = "simulated GPU error (XM_WDOG_TEST)";
          if (wd_test[0] == 's' && (!std::strchr(wd_test, ':') || std::atoi(std::strchr(wd_test, ':') + 1) == int(i)))
            std::this_thread::sleep_for(std::chrono::hours(1));
        }
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (retired[i]) return;  // came back after the watchdog gave up on this GPU: leave it alone
        if (h == 0) {
          gpu_error(err);
          continue;
        }
        errors = 0;
        last_progress[i] = steady_s();
        stats.add_hashes(su(), h, dt);
        rate = rate == 0 ? h / dt : 0.9 * rate + 0.1 * (h / dt);
        rates[su()] = rate;
        for (const auto& s : shares) {
          if (s.is_block) log_line(Tone::Gold, "BLCK", "block candidate found by " + unit + "!");
          router.with_pool(job_fee, [&](Pool& p) { T::submit(p, s, su(), rate); });
        }
        if constexpr (T::kCpuRejectIsError) {
          if (eng->cpu_rejects() != rejects_seen) {
            rejects_seen = eng->cpu_rejects();
            error("GPU", unit + ": GPU result failed CPU verification (" + std::to_string(rejects_seen) +
                             " so far); check clocks and temperatures");
          }
        }
      }
    });
  }

  gpu::Sensors sensors(devs);
  auto last_table = std::chrono::steady_clock::now(), last_tick = last_table;
  while (!stop) {
    std::this_thread::sleep_for(std::chrono::seconds(1));
    auto now = std::chrono::steady_clock::now();
    router.tick(std::chrono::duration<double>(now - last_tick).count());
    last_tick = now;
    double total = 0;
    for (size_t i = 0; i < devs.size(); ++i) {
      if (retired[i]) continue;  // a lost GPU: its sensors may block in the driver, and its rate is gone
      auto r = sensors.read(i);
      for (int s = 0; s < kStreams; ++s)  // the idle algorithm's row draws no power
        stats.sensors(static_cast<int>(s * n_dev + i), s == cur_stream[i] ? r.power_w : 0.0, r.temp_c, r.fan_pct,
                      r.core_mhz);
      total += rates[i];  // the first algorithm's rate (reported to its pool)
      const int off = cfg.off_temp_for(i), resume = cfg.resume_temp_for(i);
      const std::string unit = "unit " + std::to_string(i);
      if (off > 0 && r.temp_c >= off && !hot[i]) {
        hot[i] = true;
        warn("TEMP", unit + " at " + std::to_string(static_cast<int>(r.temp_c)) + " C: paused until " +
                         std::to_string(resume) + " C");
        record_event("TEMP", unit + " paused at " + std::to_string(static_cast<int>(r.temp_c)) + " C");
      } else if (hot[i] && r.temp_c >= 0 && r.temp_c <= resume) {
        hot[i] = false;
        info("TEMP", unit + " cooled to " + std::to_string(static_cast<int>(r.temp_c)) + " C: mining again");
        record_event("TEMP", unit + " resumed");
      }
    }
    T::report_rate(pool, total);
    if (init_failed == static_cast<int>(devs.size())) give_up(4, "no GPU could be started");
    for (size_t i = 0; i < devs.size(); ++i) {
      double t = last_progress[i];
      if (retired[i] || t <= 0 || steady_s() - t <= kStallSeconds) continue;
      retired[i] = true;
      for (int s = 0; s < kStreams; ++s) rates[s * n_dev + i] = 0;
      last_progress[i] = 0;
      size_t live = 0;
      for (size_t j = 0; j < devs.size(); ++j) live += started[j] && !retired[j];
      const std::string unit = "unit " + std::to_string(i);
      if (live == 0) {
        // Nothing left to mine with: restore GPU tuning (main's quick-exit handler) and exit now, without joining.
        error("WDOG", unit + ": no GPU progress for " + std::to_string(kStallSeconds) +
                          " s; exiting so the launcher can restart X-Miner");
        quick_exit_by_deadline(3);
      }
      error("WDOG", unit + " " + devs[i].name + ": no GPU progress for " + std::to_string(kStallSeconds) +
                        " s (hung, or fell off the bus); mining on with the other " + std::to_string(live) +
                        " GPU(s). Reboot to get it back, and check its riser, power cable and overclock");
      record_event("WDOG", unit + " stopped responding: retired until restart");
      workers[i].detach();  // stuck in the driver: it can never be joined
    }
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
  bool lost_gpu = false;
  for (auto& w : workers) {
    if (w.joinable()) w.join();
    else lost_gpu = true;
  }
  pool.stop();
  if (api) api->stop();
  // A retired GPU's thread may still be stuck in the driver and uses this function's state if it ever returns: do not
  // unwind past it. main's quick-exit handler restores GPU tuning.
  if (lost_gpu) quick_exit_by_deadline(exit_code);
  return exit_code;
}

}  // namespace xm
