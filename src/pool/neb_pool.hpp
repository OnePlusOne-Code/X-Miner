// NEB pool client: neb-pool/1 (github.com/SilasEigen/neb spec/pool.md), as served by 2miners (probed 2026-11-30)
// and the NEB solo bridge. Newline-delimited JSON:
//   -> mining.subscribe ["X-Miner/x.y.z", "neb-pool/1"]
//   <- {session, extranonce1 (4 B hex), extranonce2_size 12, chain_id, dataset_hash}
//   -> mining.authorize ["address[.worker]", password]                 <- true
//   <- mining.set_target ["<256-bit LE hex>"]          applies to jobs notified after it
//   <- mining.set_model [slot, weights_hash, packed weights hex (13,000 B for KEP1)]
//   <- mining.notify [{job_id, clean, version, parent, time_start, time_window, bits, target, share_target,
//                      coinbase_prefix, coinbase_suffix, branch[], tx_count, shares_root, height, slot, weights_hash,
//                      expiry}]
//   -> mining.submit [login, job_id, extranonce2 hex, time, nonce]     <- true / false + [code, message]
// Errors: 20 other, 21 job not found or expired, 22 duplicate, 23 above the pool target, 24 login refused,
// 25 not subscribed, 26 time outside the window, 27 wrong extranonce2 length. At most 8 submits per second per
// session (burst 40): above that the client keeps the lowest tickets and drops the rest.
#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "algo/neb/neb.hpp"
#include "algo/neb/work.hpp"
#include "core/config.hpp"
#include "net/tcp.hpp"

namespace xm {

// Readable text for a neb-pool/1 error code.
std::string neb_error_text(int code);

class NebPool {
 public:
  // (accepted, error text, job id, tag, work credited)
  using ResultFn = std::function<void(bool, const std::string&, const std::string&, int, double)>;

  NebPool(std::vector<PoolEndpoint> pools, std::string login, std::string password, ResultFn on_result);
  ~NebPool();
  void start();
  void stop();

  // The current job, with its pool target and extranonce1; false while none is usable (no job, model not received,
  // expired, not authorized). version increases on every new job.
  bool job(neb::Job& out, uint64_t& version) const;
  // The model a job names (verified against its weights hash).
  bool model(const neb::H32& weights_hash, neb::Model& out, int& slot) const;
  std::string dataset_hash() const;
  bool connected() const;
  // Dev fee: attached to the user's session (fee login authorized there) or on its own connection.
  bool attached() const { return guest_ && guest_->state.load() == kAttached; }
  bool own_connection() const { return guest_ ? guest_->state.load() == kRefused : thread_.joinable(); }
  std::string endpoint() const;

  void submit(const neb::Share& s, int tag);
  void report_rate(double) {}
  uint64_t dropped() const { return dropped_.load(); }
  // The BLAKE3 hash (hex) of the dataset file the miner loaded: a pool naming another dataset gets no work.
  static void set_expected_dataset(const std::string& hash_hex);
  // Called (on the pool thread, so it must not block) for every new model a pool sends: (weights hash, slot, model).
  // The miner starts building that model's table before the block that uses it begins.
  using ModelHook = std::function<void(const neb::H32&, int, const std::shared_ptr<const neb::Model>&)>;
  static void set_model_hook(ModelHook hook);

  // Tests: feed a pool line, read what would be sent, and drive the clocks.
  void handle_line_for_test(const std::string& line) { handle(line); }
  std::vector<std::string> take_outbox_for_test();
  void set_clock_for_test(std::function<uint32_t()> unix_now, std::function<double()> mono_now);
  void set_authorized_for_test() { authorized_ = true; }
  void pump_for_test() { pump(); }

 private:
  void run();
  bool session(const PoolEndpoint& ep);
  void handle(const std::string& line);
  void pump();  // moves queued shares to the outbox within the rate limit (caller does not hold mu_)
  // Dev fee on the user's session: the user's pool (host) authorizes a guest's login and submits its shares. The host
  // only ever touches the shared Guest record (login, a copy of the guest's result callback, its state), never the
  // guest pool, which a fee window destroys when it ends; the guest's own thread watches the state and opens its own
  // connection when the login is refused.
  enum { kWaiting = 0, kAttached = 1, kRefused = 2, kGone = 3 };
  struct Guest {
    std::string login, password;
    ResultFn on_result;
    std::atomic<int> state{kWaiting};
  };
  bool request_attach(const std::shared_ptr<Guest>& g);
  void submit_as(const std::shared_ptr<Guest>& g, const neb::Share& s, int tag);
  bool own_job(neb::Job& out, uint64_t& version) const;
  uint32_t unix_now() const;
  double mono_now() const;

  std::vector<PoolEndpoint> pools_;
  std::string login_, password_;
  ResultFn on_result_;
  std::atomic<bool> stop_{false}, connected_{false}, reconnect_{false};
  std::thread thread_;
  mutable std::mutex mu_;
  net::TcpLine conn_;

  bool authorized_ = false, subscribed_ = false;
  std::vector<uint8_t> extranonce1_;
  std::string dataset_hash_;
  neb::H32 pool_target_{};
  neb::Job job_;
  bool have_job_ = false;
  std::atomic<uint64_t> version_{0};
  std::deque<std::string> live_jobs_;  // ids still valid (cleared on clean)
  struct ModelEntry {
    int slot;
    std::shared_ptr<const neb::Model> model;
  };
  bool dataset_ok_ = true;
  std::map<std::pair<neb::H32, int>, ModelEntry> models_;  // by (weights hash, slot)
  std::deque<std::pair<neb::H32, int>> model_order_;

  // rate limit: 8/s, burst 40
  static constexpr double kRate = 8, kBurst = 40;
  double tokens_ = kBurst, last_refill_ = -1;
  struct Queued {
    neb::Share share;
    int tag;
    std::shared_ptr<Guest> guest;  // null: this pool's own share; else a dev-fee guest's, under its login
  };
  std::vector<Queued> queue_;
  std::atomic<uint64_t> dropped_{0};

  size_t pool_index_ = 0;
  int next_id_ = 10;
  struct Pending {
    std::string job_id;
    int tag;
    double work;
    std::shared_ptr<Guest> guest;
  };
  NebPool* host_ = nullptr;             // a guest: the user's pool (it outlives every fee pool); set before asking
  std::shared_ptr<Guest> guest_;        // a guest: its record, shared with the host
  std::vector<std::shared_ptr<Guest>> guests_;                // a host: attached guests
  std::map<int, std::shared_ptr<Guest>> attach_waiters_;      // a host: authorize id -> guest
  std::map<int, Pending> pending_;
  std::vector<std::string> outbox_;
  std::function<uint32_t()> unix_clock_;
  std::function<double()> mono_clock_;
};

}  // namespace xm
