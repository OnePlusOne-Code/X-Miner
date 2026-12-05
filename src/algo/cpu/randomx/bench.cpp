#include "algo/cpu/randomx/bench.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#include "algo/cpu/randomx/rx_engine.hpp"
#include "core/console.hpp"
#include "core/stats.hpp"
#include "core/stop.hpp"
#include "cpu/cpuinfo.hpp"
#include "cpu/threads.hpp"

namespace xm::rx {

bool selftest(std::string& detail) {
  // RandomX's own vector (src/tests/tests.cpp test_a): key "test key 000", input "This is a test".
  static const uint8_t kExpect[32] = {0x63, 0x91, 0x83, 0xaa, 0xe1, 0xbf, 0x4c, 0x9a, 0x35, 0x88, 0x4c,
                                      0xb4, 0x6b, 0x09, 0xca, 0xd9, 0x17, 0x5f, 0x04, 0xef, 0xd7, 0x68,
                                      0x4e, 0x72, 0x62, 0xa0, 0xac, 0x1c, 0x2f, 0x0b, 0x4e, 0x3f};
  const char* key = "test key 000";
  const char* input = "This is a test";
  randomx_flags f = randomx_get_flags();
  randomx_cache* cache = randomx_alloc_cache(static_cast<randomx_flags>(f & (RANDOMX_FLAG_JIT | RANDOMX_FLAG_ARGON2)));
  if (!cache) {
    detail = "cannot allocate the RandomX cache";
    return false;
  }
  randomx_init_cache(cache, key, std::strlen(key));
  randomx_vm* vm = randomx_create_vm(f, cache, nullptr);
  uint8_t h[32] = {};
  if (vm) randomx_calculate_hash(vm, input, std::strlen(input), h);
  if (vm) randomx_destroy_vm(vm);
  randomx_release_cache(cache);
  if (!vm) {
    detail = "cannot create a RandomX VM";
    return false;
  }
  if (std::memcmp(h, kExpect, 32) != 0) {
    detail = "hash mismatch against the RandomX reference vector";
    return false;
  }
  detail = std::string("reference vector matches (") + ((f & RANDOMX_FLAG_JIT) ? "JIT" : "interpreter") +
           ((f & RANDOMX_FLAG_HARD_AES) ? ", hardware AES" : ", software AES") + ")";
  return true;
}

int benchmark(const Config& cfg) {
  const auto& ci = cpu::info();
  const int n = cfg.cpu_threads > 0 ? cfg.cpu_threads : cpu::rx_auto_threads(ci.l3_bytes, ci.logical);
  std::vector<int> placement = cfg.cpu_affinity;
  const bool pinned = !placement.empty() || n <= ci.logical;
  if (placement.empty()) placement = cpu::spread_order(ci.cores);

  Job job;
  job.id = "bench";
  job.blob.resize(76);
  for (size_t i = 0; i < job.blob.size(); ++i) job.blob[i] = static_cast<uint8_t>(i * 29 + 7);
  for (size_t i = 0; i < job.seed.size(); ++i) job.seed[i] = static_cast<uint8_t>(i * 73 + 19);
  job.target = 0;  // no shares: pure hashing

  EngineOptions o;
  o.huge_pages = cfg.cpu_huge_pages;
  Engine eng(o);
  std::string err;
  const auto tb = std::chrono::steady_clock::now();
  if (!eng.prepare(job.seed, err)) {
    error("CPU", err);
    return 1;
  }
  char line[240];
  std::snprintf(line, sizeof line, "%s: randomx, %d threads%s, priority %d, dataset in %s pages (built in %.1f s), %d s",
                ci.brand.c_str(), n, pinned ? " pinned" : "", cfg.cpu_priority,
                eng.large_pages_active() ? "large" : "normal",
                std::chrono::duration<double>(std::chrono::steady_clock::now() - tb).count(), cfg.benchmark_seconds);
  info("BENCH", line);

  std::atomic<uint64_t> hashes{0};
  std::atomic<bool> done{false}, failed{false};
  std::vector<std::thread> th;
  for (int k = 0; k < n; ++k)
    th.emplace_back([&, k] {
      if (pinned) cpu::pin_this_thread(placement[size_t(k) % placement.size()]);
      cpu::set_this_thread_priority(cfg.cpu_priority);
      std::string e;
      auto w = eng.make_worker(e);
      if (!w) {
        error("CPU", e);
        failed = true;
        return;
      }
      std::vector<Share> none;
      uint32_t nonce = cpu::nonce_start(k, n);
      while (!done && !stop_requested()) {
        hashes += w->run(job, nonce, 256, none);
        nonce += 256;
      }
    });
  const auto t0 = std::chrono::steady_clock::now();
  auto last = t0;
  uint64_t last_h = 0;
  while (!stop_requested() && !failed &&
         std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < cfg.benchmark_seconds) {
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
    const auto now = std::chrono::steady_clock::now();
    const double dt = std::chrono::duration<double>(now - last).count();
    if (dt >= 10) {
      const uint64_t h = hashes.load();
      log_line(Tone::Radar, "RATE", format_hashrate((h - last_h) / dt));
      last_h = h;
      last = now;
    }
  }
  done = true;
  for (auto& t : th) t.join();
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (failed || hashes == 0) return 1;
  std::snprintf(line, sizeof line, "%s average over %.0f s (%d threads, %.0f H/s per thread)",
                format_hashrate(hashes / secs).c_str(), secs, n, hashes / secs / n);
  log_line(Tone::Ok, "DONE", line);
  return 0;
}

}  // namespace xm::rx
