// Monero (RandomX rx/0) pool client: the XMRig-style JSON-RPC dialect (Kryptex xmr-*.kryptex.network:7029, and
// most Monero pools).
//   -> login {"login": "WALLET.worker", "pass", "agent", "algo": ["rx/0"]}
//   <- result {"id": session, "job": JOB, "status": "OK", "extensions": ["keepalive", ...]}
//   <- {"method": "job", "params": JOB}
//      JOB = {"blob" (hex, >= 43 bytes), "job_id", "target" (8 or 16 hex, LE), "seed_hash" (32 B hex),
//             "height"?, "algo"?}
//   -> submit {"id": session, "job_id", "nonce" (4 bytes LE as 8 hex), "result" (32-byte hash, hex)}
//   <- result {"status": "OK"} or error {"code", "message": "Low difficulty share" | "Block expired" | ...}
//   -> keepalived {"id": session} after 60 s without sending; <- {"status": "KEEPALIVED"}. Sent even when the pool
//      does not list the "keepalive" extension (Kryptex answers it anyway); an error reply turns it off.
#pragma once

#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "algo/cpu/randomx/rx_types.hpp"
#include "core/config.hpp"
#include "net/tcp.hpp"

namespace xm {

class MoneroPool {
 public:
  // (accepted, error, job id, tag, work credited for the share = 2^64-1 / target)
  using ResultFn = std::function<void(bool, const std::string&, const std::string&, int, double)>;

  MoneroPool(std::vector<PoolEndpoint> pools, std::string login, std::string password, ResultFn on_result);
  ~MoneroPool();
  void start();
  void stop();

  // The current job; version increases on every new job. Returns false if there is none.
  bool job(rx::Job& out, uint64_t& version) const;
  bool connected() const { return connected_.load(); }
  std::string endpoint() const;

  void submit(const rx::Share& s, int tag);
  void report_rate(double) {}  // the dialect has no hashrate report

  std::string login_line() const;
  // The keepalived line to send after since_tx_s seconds without sending, or "" (none due / not supported).
  std::string idle_line(double since_tx_s);
  // Seconds without any data from the pool before reconnecting: short while keepalives are answered, long otherwise
  // (Monero blocks can be several minutes apart).
  int idle_limit_s() const;

  void handle_line_for_test(const std::string& line) { handle(line); }
  std::vector<std::string> take_outbox_for_test();

 private:
  void run();
  bool session(const PoolEndpoint& ep);
  void handle(const std::string& line);
  void take_job(const std::string& job_json);  // under mu_

  std::vector<PoolEndpoint> pools_;
  std::string login_, password_;
  ResultFn on_result_;
  std::atomic<bool> stop_{false}, connected_{false}, reconnect_{false};
  std::thread thread_;
  mutable std::mutex mu_;
  net::TcpLine conn_;
  rx::Job job_;
  bool have_job_ = false;
  std::atomic<uint64_t> version_{0};
  std::string session_id_;
  bool keepalive_ok_ = true;  // false once the pool answered a keepalived with an error
  int keepalive_id_ = -1;
  bool nicehash_ = false;  // the pool owns nonce byte 42
  uint64_t last_target_ = 0;
  std::deque<std::string> live_jobs_;  // recent job ids whose shares are still submitted
  size_t pool_index_ = 0;
  int next_id_ = 10;
  struct Pending {
    std::string job_id;
    int tag;
    double work;
  };
  std::map<int, Pending> pending_;
  std::vector<std::string> outbox_;
};

// A JOB object (see above) -> job fields. False on anything that is not usable rx/0 work (no seed_hash included).
bool rx_parse_job(const std::string& job_json, rx::Job& out);

}  // namespace xm
