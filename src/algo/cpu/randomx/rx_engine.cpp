#include "algo/cpu/randomx/rx_engine.hpp"

#include <algorithm>
#include <cstring>
#include <thread>

#include "core/console.hpp"
#include "cpu/cpuinfo.hpp"
#include "cpu/large_pages.hpp"
#include "cpu/threads.hpp"

#ifdef _WIN32
#include <windows.h>
#else
#include <fstream>
#include <sstream>
#endif

namespace xm::rx {

std::vector<randomx_flags> alloc_attempts(randomx_flags base, bool huge) {
  const randomx_flags normal = static_cast<randomx_flags>(base & ~RANDOMX_FLAG_LARGE_PAGES);
  std::vector<randomx_flags> v;
  if (huge) v.push_back(static_cast<randomx_flags>(normal | RANDOMX_FLAG_LARGE_PAGES));
  v.push_back(normal);
  return v;
}

std::pair<uint64_t, uint64_t> init_range(uint64_t items, int k, int n) {
  const uint64_t a = items * uint64_t(k) / uint64_t(n), b = items * uint64_t(k + 1) / uint64_t(n);
  return {a, b - a};
}

bool dataset_fits(uint64_t avail_bytes, int threads, bool large_pages) {
  if (large_pages || avail_bytes == 0) return true;
  const uint64_t need = (uint64_t(2080 + 256) + 2ull * uint64_t(threads > 0 ? threads : 1)) << 20;
  return avail_bytes >= need;
}

uint64_t available_ram() {
#ifdef _WIN32
  MEMORYSTATUSEX m{};
  m.dwLength = sizeof m;
  return GlobalMemoryStatusEx(&m) ? m.ullAvailPhys : 0;
#else
  std::ifstream f("/proc/meminfo");
  std::string line;
  while (std::getline(f, line))
    if (line.rfind("MemAvailable:", 0) == 0) {
      std::istringstream s(line.substr(13));
      uint64_t kb = 0;
      s >> kb;
      return kb << 10;
    }
  return 0;
#endif
}

Engine::Engine(EngineOptions opt) : opt_(opt), base_(randomx_get_flags()) {}

Engine::~Engine() {
  if (dataset_) randomx_release_dataset(dataset_);
  if (cache_) randomx_release_cache(cache_);
}

bool Engine::allocate(std::string& err) {
  want_large_ = false;
  if (opt_.huge_pages) {
    std::string why;
    if (cpu::enable_large_page_privilege(why)) want_large_ = true;
    else warn("CPU", "large pages off: " + why);
  }
  const auto attempts = alloc_attempts(base_, want_large_);
  for (randomx_flags f : attempts) {
    const randomx_flags cf = static_cast<randomx_flags>(f & (RANDOMX_FLAG_LARGE_PAGES | RANDOMX_FLAG_JIT |
                                                             RANDOMX_FLAG_ARGON2));
    if ((cache_ = randomx_alloc_cache(cf))) break;
  }
  if (!cache_) {
    err = "RandomX could not allocate its 256 MiB cache";
    return false;
  }
  if (!opt_.full_mem) {
    large_pages_ = false;
    return true;
  }
  const int threads = opt_.threads > 0 ? opt_.threads : cpu::info().logical;
  for (randomx_flags f : attempts) {
    const bool large = (f & RANDOMX_FLAG_LARGE_PAGES) != 0;
    if (!large && !dataset_fits(available_ram(), threads, false)) {
      err = "RandomX needs 2080 MiB of RAM for its dataset (plus 2 MiB per thread); only " +
            std::to_string(available_ram() >> 20) + " MiB is available";
      return false;
    }
    if ((dataset_ = randomx_alloc_dataset(static_cast<randomx_flags>(f & RANDOMX_FLAG_LARGE_PAGES)))) {
      large_pages_ = (f & RANDOMX_FLAG_LARGE_PAGES) != 0;
      break;
    }
  }
  if (!dataset_) {
    err = "RandomX needs 2080 MiB of RAM for its dataset (plus 2 MiB per thread); allocation failed";
    return false;
  }
  if (want_large_ && !large_pages_) {
    warn("CPU", "large pages unavailable for the dataset, using normal pages (slower); " + cpu::large_page_hint());
    want_large_ = false;
  }
  return true;
}

bool Engine::prepare(const std::array<uint8_t, 32>& seed, std::string& err) {
  std::lock_guard<std::mutex> lk(mu_);
  if (have_seed_ && seed == seed_) return true;
  if (!cache_ && !allocate(err)) return false;
  randomx_init_cache(cache_, seed.data(), seed.size());
  if (dataset_) {
    const unsigned long items = randomx_dataset_item_count();
    int n = opt_.init_threads > 0 ? opt_.init_threads : cpu::info().logical;
    n = std::max(1, n);
    std::vector<std::thread> th;
    for (int k = 0; k < n; ++k) {
      const auto r = init_range(items, k, n);
      th.emplace_back([this, r] {
        // prepare() may run on a pinned idle-priority mining thread: on Linux new threads inherit both.
        cpu::unpin_this_thread();
        cpu::set_this_thread_priority(5);
        randomx_init_dataset(dataset_, cache_, static_cast<unsigned long>(r.first), static_cast<unsigned long>(r.second));
      });
    }
    for (auto& t : th) t.join();
  }
  seed_ = seed;
  have_seed_ = true;
  ++generation_;
  return true;
}

bool Engine::has_seed(const std::array<uint8_t, 32>& seed) {
  std::lock_guard<std::mutex> lk(mu_);
  return have_seed_ && seed == seed_;
}

std::unique_ptr<Worker> Engine::make_worker(std::string& err) {
  std::lock_guard<std::mutex> lk(mu_);
  if (!have_seed_) {
    err = "RandomX engine has no seed yet";
    return nullptr;
  }
  randomx_flags vf = static_cast<randomx_flags>(base_ | (dataset_ ? RANDOMX_FLAG_FULL_MEM : 0));
  randomx_vm* vm = nullptr;
  for (randomx_flags f : alloc_attempts(vf, want_large_)) {
    if ((vm = randomx_create_vm(f, dataset_ ? nullptr : cache_, dataset_))) break;
  }
  if (!vm) {
    err = "RandomX could not create a VM (2 MiB scratchpad)";
    return nullptr;
  }
  return std::unique_ptr<Worker>(new Worker(*this, vm, generation_.load()));
}

Worker::~Worker() {
  if (vm_) randomx_destroy_vm(vm_);
}

uint32_t Worker::run(const Job& job, uint32_t nonce0, uint32_t count, std::vector<Share>& shares) {
  if (count == 0 || engine_.generation() != generation_ || job.blob.size() < Job::kNonceOffset + 4) return 0;
  if (job.nicehash) nonce0 = (nonce0 & 0x00FFFFFFu) | (uint32_t(job.blob[Job::kNonceOffset + 3]) << 24);
  if (job.nicehash && (nonce0 & 0x00FFFFFFu) + uint64_t(count) > 0x01000000u) count = 0x01000000u - (nonce0 & 0x00FFFFFFu);
  auto put = [](std::vector<uint8_t>& b, uint32_t n) {
    for (int k = 0; k < 4; ++k) b[Job::kNonceOffset + k] = static_cast<uint8_t>(n >> (8 * k));
  };
  in_[0] = job.blob;
  in_[1] = job.blob;
  put(in_[0], nonce0);
  randomx_calculate_hash_first(vm_, in_[0].data(), in_[0].size());
  std::array<uint8_t, 32> h;
  for (uint32_t i = 0; i < count; ++i) {
    const uint32_t nonce = nonce0 + i;
    if (i + 1 < count) {
      std::vector<uint8_t>& next = in_[(i + 1) & 1];
      put(next, nonce + 1);
      randomx_calculate_hash_next(vm_, next.data(), next.size(), h.data());
    } else {
      randomx_calculate_hash_last(vm_, h.data());
    }
    if (meets(h, job.target)) {
      Share s;
      s.job_id = job.id;
      s.nonce = nonce;
      s.hash = h;
      shares.push_back(std::move(s));
    }
  }
  return count;
}

}  // namespace xm::rx
