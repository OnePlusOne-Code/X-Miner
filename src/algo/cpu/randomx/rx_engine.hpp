// RandomX (rx/0) on the CPU: one shared cache + dataset per seed, one VM per mining thread.
// The engine is re-prepared when the pool's seed_hash changes (every 2048 Monero blocks, or on a pool switch).
// Workers made before a re-prepare refuse to hash (run returns 0): the caller makes new ones, so no VM ever hashes
// against a dataset that belongs to another seed.
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "algo/cpu/randomx/rx_types.hpp"
#include "randomx/src/randomx.h"

namespace xm::rx {

struct EngineOptions {
  bool full_mem = true;    // false = light mode (256 MiB cache only; slow, for tests and verification)
  bool huge_pages = true;  // try large pages for the cache, dataset and scratchpads
  int init_threads = 0;    // dataset build threads; 0 = all logical CPUs
  int threads = 0;         // mining threads (2 MiB scratchpad each), for the RAM check
};

// Dataset build thread k of n: [first, first + second) of `items`, computed in 64 bits (unsigned long is 32-bit on
// Windows, and items * k overflows from k = 127).
std::pair<uint64_t, uint64_t> init_range(uint64_t items, int k, int n);

// Normal pages: the dataset (2080 MiB), cache (256 MiB) and 2 MiB per thread must fit in the available RAM
// (Linux overcommit would otherwise let the allocation succeed and the OOM killer end the process).
// avail_bytes = 0 means unknown: allowed.
bool dataset_fits(uint64_t avail_bytes, int threads, bool large_pages);
uint64_t available_ram();

// Allocation flags to try, best first: large pages (if huge), then normal pages.
std::vector<randomx_flags> alloc_attempts(randomx_flags base, bool huge);

class Engine;

class Worker {
 public:
  ~Worker();
  Worker(const Worker&) = delete;
  Worker& operator=(const Worker&) = delete;
  // Hashes `count` nonces from nonce0 (pipelined), appends the shares that meet job.target. Returns the number of
  // hashes done; 0 if the engine was re-prepared since this worker was made.
  uint32_t run(const Job& job, uint32_t nonce0, uint32_t count, std::vector<Share>& shares);

 private:
  friend class Engine;
  Worker(const Engine& e, randomx_vm* vm, uint64_t generation) : engine_(e), vm_(vm), generation_(generation) {}
  const Engine& engine_;
  randomx_vm* vm_;
  uint64_t generation_;
  std::vector<uint8_t> in_[2];
};

class Engine {
 public:
  explicit Engine(EngineOptions opt);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  // No-op if the seed is unchanged; else (re)builds the cache, and the dataset with init_threads threads.
  // Must not run while a worker is hashing.
  bool prepare(const std::array<uint8_t, 32>& seed, std::string& err);
  bool large_pages_active() const { return large_pages_; }
  bool has_seed(const std::array<uint8_t, 32>& seed);
  bool full_mem() const { return opt_.full_mem; }
  uint64_t generation() const { return generation_.load(); }
  std::unique_ptr<Worker> make_worker(std::string& err);

 private:
  bool allocate(std::string& err);

  EngineOptions opt_;
  randomx_flags base_;
  randomx_cache* cache_ = nullptr;
  randomx_dataset* dataset_ = nullptr;
  bool large_pages_ = false;   // dataset (or the cache in light mode) is in large pages
  bool want_large_ = false;    // large pages allowed for VMs' scratchpads
  bool have_seed_ = false;
  std::array<uint8_t, 32> seed_{};
  std::atomic<uint64_t> generation_{0};
  std::mutex mu_;
};

}  // namespace xm::rx
