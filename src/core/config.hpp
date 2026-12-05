// Command-line configuration. Flag names follow the conventions miners already use with other GPU miners
// (--algorithm, --pool, --wallet, --password, --worker, --gpu-id, --api-port), so launchers port easily.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "gpu/tuning.hpp"

namespace xm {

struct PoolEndpoint {
  std::string host;
  uint16_t port = 0;
  bool tls = false;  // stratum+ssl:// or stratum+tls://
};

struct Config {
  std::string algorithm;              // "pearlhash", "noid", "blake2b"
  std::vector<PoolEndpoint> pools;    // first = primary, rest = failover in order
  std::string wallet;                 // payout address or pool login
  std::string password = "x";
  std::string worker;                 // optional; appended as wallet.worker unless the wallet already has one
  // The second algorithm of a swap mode (nebhash+pearlhash: the Pearl pool): --pool2, --wallet2, --password2,
  // --worker2 (the worker defaults to --worker).
  std::vector<PoolEndpoint> pools2;
  std::string wallet2, password2 = "x", worker2;
  std::vector<int> gpu_ids;           // empty = all supported devices
  bool api_enable = true;
  std::string api_host = "127.0.0.1";
  uint16_t api_port = 21550;
  bool color = true;
  std::string log_file;
  std::string neb_dataset;  // --neb-dataset: neb-datasets.bin (default: next to the executable)
  // Per-GPU settings: one value for every selected GPU, or a comma list in --gpu-id order ("-" = leave alone).
  std::vector<std::string> intensity;  // work size per launch; empty / 0 = auto (see usage())
  std::vector<std::string> cclock, mclock, coffset, moffset, plimit;  // MHz / MHz / MHz / MHz / W or N%
  std::vector<std::string> fan;                // fixed fan speed, %
  std::vector<std::string> voffset;            // core voltage offset, mV (AMD)
  std::vector<std::string> off_temp, resume_temp;  // pause a GPU at off_temp (C), resume at resume_temp
  // CPU mining (CPU algorithms such as randomx). --disable-cpu / --disable-gpu say which side may mine.
  bool disable_cpu = false, disable_gpu = false;
  int cpu_threads = 0;                // 0 = auto (RandomX: one thread per 2 MiB of L3)
  std::vector<int> cpu_affinity;      // logical CPUs the threads are pinned to, in order (empty = core-first spread)
  int cpu_priority = 0;               // 0 = idle ... 5 = normal
  bool cpu_huge_pages = true;         // large pages for the RandomX dataset when the OS allows them
  bool cpu_opts_given = false;        // any --cpu-* flag was on the command line
  bool list_devices = false;
  bool tune_info = false;             // --gpu-tune-info: show tunable ranges and current values, then exit
  bool list_algorithms = false;
  bool benchmark = false;             // hash locally without a pool (no shares submitted)
  int benchmark_seconds = 60;
  bool selftest = false;              // run CPU-vs-GPU known-answer checks and exit
  std::string pearl_share_test;       // developer: CPU-mine one Pearl share into this folder for the oracle
  std::string share_dump;             // developer: write the first share (header/nbits/base64) here
  bool ui_demo = false;               // developer: simulated devices to exercise the console and dashboard
  bool help = false;
  bool version = false;

  std::string login() const;          // join_login(wallet, worker)
  std::string login2() const;         // join_login(wallet2, worker2 or worker)
  int intensity_for(size_t gpu) const;               // 0 = auto
  gpu::TuneRequest tune_for(size_t gpu) const;      // index into the selected GPUs
  int off_temp_for(size_t gpu) const;                // 0 = no thermal pause
  int resume_temp_for(size_t gpu) const;             // default off_temp - 10
};

// Parses argv. Returns an error message on bad input (nullopt on success).
std::optional<std::string> parse_args(int argc, char** argv, Config& out);

// "host:port", "stratum+tcp://host:port", "stratum+ssl://host:port". Multiple pools may be separated by
// '!' or ',' in one flag, or given by repeating --pool.
// wallet.worker, or wallet+worker for an @epicbox address (Epic pools read "." as a deposit note); the wallet
// alone when it already names a worker or the worker is empty.
std::string join_login(const std::string& wallet, const std::string& worker);

std::optional<std::string> parse_pool_list(const std::string& text, std::vector<PoolEndpoint>& out);

std::string usage();

}  // namespace xm
