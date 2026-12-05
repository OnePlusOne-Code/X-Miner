#include "pool/monero_pool.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>

#include "core/console.hpp"
#include "core/version.hpp"
#include "nlohmann/json.hpp"

namespace xm {

using nlohmann::json;

namespace {

int nib(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

bool hex_bytes(const std::string& hex, uint8_t* out, size_t n) {
  if (hex.size() != 2 * n) return false;
  for (size_t i = 0; i < n; ++i) {
    int h = nib(hex[2 * i]), l = nib(hex[2 * i + 1]);
    if (h < 0 || l < 0) return false;
    out[i] = static_cast<uint8_t>(h << 4 | l);
  }
  return true;
}

std::string to_hex(const uint8_t* p, size_t n) {
  static const char* d = "0123456789abcdef";
  std::string s;
  for (size_t i = 0; i < n; ++i) {
    s += d[p[i] >> 4];
    s += d[p[i] & 15];
  }
  return s;
}

std::string error_text(const json& e) {
  if (e.is_object() && e.contains("message") && e["message"].is_string()) return e["message"].get<std::string>();
  if (e.is_string()) return e.get<std::string>();
  return e.dump();
}

}  // namespace

namespace rx {

uint64_t target_from_hex(const std::string& hex) {
  if (hex.size() != 8 && hex.size() != 16) return 0;
  uint8_t b[8] = {};
  if (!hex_bytes(hex, b, hex.size() / 2)) return 0;
  uint64_t v = 0;
  for (size_t i = hex.size() / 2; i-- > 0;) v = v << 8 | b[i];
  if (hex.size() == 16) return v;
  if (v == 0) return 0;
  return 0xFFFFFFFFFFFFFFFFull / (0xFFFFFFFFull / v);
}

bool meets(const std::array<uint8_t, 32>& hash, uint64_t target) {
  uint64_t v = 0;
  for (int i = 31; i >= 24; --i) v = v << 8 | hash[i];
  return v < target;
}

}  // namespace rx

bool rx_parse_job(const std::string& job_json, rx::Job& out) {
  json j = json::parse(job_json, nullptr, false);
  if (!j.is_object()) return false;
  for (const char* k : {"blob", "job_id", "target", "seed_hash"})
    if (!j.contains(k) || !j[k].is_string()) return false;
  if (j.contains("algo") && j["algo"].is_string() && j["algo"].get<std::string>() != "rx/0") return false;
  const std::string blob = j["blob"].get<std::string>();
  if (blob.size() % 2 || blob.size() / 2 < rx::Job::kNonceOffset + 4 || blob.size() / 2 > 256) return false;
  rx::Job r;
  r.blob.resize(blob.size() / 2);
  if (!hex_bytes(blob, r.blob.data(), r.blob.size())) return false;
  r.id = j["job_id"].get<std::string>();
  r.target = rx::target_from_hex(j["target"].get<std::string>());
  if (r.id.empty() || r.target == 0 || !hex_bytes(j["seed_hash"].get<std::string>(), r.seed.data(), 32)) return false;
  if (j.contains("height") && j["height"].is_number_unsigned()) r.height = j["height"].get<uint64_t>();
  out = std::move(r);
  return true;
}

MoneroPool::MoneroPool(std::vector<PoolEndpoint> pools, std::string login, std::string password, ResultFn on_result)
    : pools_(std::move(pools)), login_(std::move(login)), password_(std::move(password)),
      on_result_(std::move(on_result)) {}

MoneroPool::~MoneroPool() { stop(); }

void MoneroPool::start() { thread_ = std::thread([this] { run(); }); }

void MoneroPool::stop() {
  stop_ = true;
  if (thread_.joinable()) thread_.join();
}

std::string MoneroPool::endpoint() const {
  std::lock_guard<std::mutex> lk(mu_);
  const auto& p = pools_[pool_index_];
  return p.host + ":" + std::to_string(p.port);
}

bool MoneroPool::job(rx::Job& out, uint64_t& version) const {
  std::lock_guard<std::mutex> lk(mu_);
  if (!have_job_) return false;
  out = job_;
  version = version_.load();
  return true;
}

std::string MoneroPool::login_line() const {
  return json({{"id", 1},
               {"jsonrpc", "2.0"},
               {"method", "login"},
               {"params",
                {{"login", login_}, {"pass", password_}, {"agent", "X-Miner/" XM_VERSION}, {"algo", {"rx/0"}}}}})
      .dump();
}

std::string MoneroPool::idle_line(double since_tx_s) {
  std::lock_guard<std::mutex> lk(mu_);
  if (!keepalive_ok_ || session_id_.empty() || since_tx_s < 60) return {};
  keepalive_id_ = next_id_++;
  return json({{"id", keepalive_id_}, {"jsonrpc", "2.0"}, {"method", "keepalived"}, {"params", {{"id", session_id_}}}})
      .dump();
}

int MoneroPool::idle_limit_s() const {
  std::lock_guard<std::mutex> lk(mu_);
  return keepalive_ok_ ? 180 : 600;
}

std::vector<std::string> MoneroPool::take_outbox_for_test() {
  std::lock_guard<std::mutex> lk(mu_);
  std::vector<std::string> o;
  o.swap(outbox_);
  return o;
}

void MoneroPool::submit(const rx::Share& s, int tag) {
  std::lock_guard<std::mutex> lk(mu_);
  const double work = last_target_ ? 18446744073709551615.0 / double(last_target_) : 0;
  if (std::find(live_jobs_.begin(), live_jobs_.end(), s.job_id) == live_jobs_.end() || session_id_.empty()) {
    on_result_(false, "job expired before submit", s.job_id, tag, work);
    return;
  }
  const uint8_t n[4] = {uint8_t(s.nonce), uint8_t(s.nonce >> 8), uint8_t(s.nonce >> 16), uint8_t(s.nonce >> 24)};
  const int id = next_id_++;
  json m = {{"id", id},
            {"jsonrpc", "2.0"},
            {"method", "submit"},
            {"params",
             {{"id", session_id_}, {"job_id", s.job_id}, {"nonce", to_hex(n, 4)}, {"result", to_hex(s.hash.data(), 32)}}}};
  pending_[id] = {s.job_id, tag, work};
  outbox_.push_back(m.dump());
}

void MoneroPool::take_job(const std::string& job_json) {
  rx::Job j;
  if (!rx_parse_job(job_json, j)) {
    warn("POOL", "ignoring a job that is not rx/0 work (needs blob, job_id, target and seed_hash)");
    return;
  }
  if (std::find(live_jobs_.begin(), live_jobs_.end(), j.id) == live_jobs_.end()) live_jobs_.push_back(j.id);
  while (live_jobs_.size() > 4) live_jobs_.pop_front();
  if (j.target != last_target_) {
    last_target_ = j.target;
    char buf[96];
    std::snprintf(buf, sizeof buf, "share difficulty %.6g", 18446744073709551615.0 / double(j.target));
    info("POOL", buf);
  }
  j.nicehash = nicehash_;
  job_ = std::move(j);
  have_job_ = true;
  ++version_;
  record_event("JOB", job_.id);
}

void MoneroPool::handle(const std::string& line) {
  json m = json::parse(line, nullptr, false);
  if (m.is_discarded() || !m.is_object()) return;
  const std::string method = m.contains("method") && m["method"].is_string() ? m["method"].get<std::string>() : "";
  if (method == "job") {
    if (!m.contains("params") || !m["params"].is_object()) return;
    std::lock_guard<std::mutex> lk(mu_);
    take_job(m["params"].dump());
    return;
  }
  if (!m.contains("id") || !m["id"].is_number_integer()) return;
  const int id = m["id"].get<int>();
  std::string err;
  if (m.contains("error") && !m["error"].is_null()) err = error_text(m["error"]);
  const json& r = m.contains("result") ? m["result"] : json();
  if (id == 1) {  // login
    if (!err.empty() || !r.is_object() || !r.contains("id") || !r["id"].is_string()) {
      error("POOL", "login failed: " + (err.empty() ? line : err));
      reconnect_ = true;
      return;
    }
    std::lock_guard<std::mutex> lk(mu_);
    session_id_ = r["id"].get<std::string>();
    nicehash_ = false;
    keepalive_ok_ = true;
    keepalive_id_ = -1;
    if (r.contains("extensions") && r["extensions"].is_array())
      for (const auto& e : r["extensions"])
        if (e.is_string() && e.get<std::string>() == "nicehash") nicehash_ = true;
    info("POOL", "authorized as " + login_);
    if (r.contains("job") && r["job"].is_object()) take_job(r["job"].dump());
    return;
  }
  const bool ok = err.empty() && r.is_object() && r.value("status", "") == "OK";
  Pending pd;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (id == keepalive_id_) {
      if (!err.empty()) keepalive_ok_ = false;
      return;
    }
    auto it = pending_.find(id);
    if (it == pending_.end()) return;
    pd = it->second;
    pending_.erase(it);
  }
  on_result_(ok, ok ? std::string() : (err.empty() ? line : err), pd.job_id, pd.tag, pd.work);
}

bool MoneroPool::session(const PoolEndpoint& ep) {
  if (!conn_.connect(ep.host, ep.port, 10000, ep.tls)) {
    warn("POOL", conn_.error());
    return false;
  }
  info("POOL", "connected to " + ep.host + ":" + std::to_string(ep.port) + (ep.tls ? " over TLS" : "") + " (" +
                   std::to_string(conn_.latency_ms()) + " ms)");
  record_event("POOL", "connected to " + ep.host);
  reconnect_ = false;
  {
    std::lock_guard<std::mutex> lk(mu_);
    session_id_.clear();
    last_target_ = 0;
  }
  conn_.send_line(login_line());
  connected_ = true;
  auto last_rx = std::chrono::steady_clock::now(), last_tx = last_rx;
  while (!stop_ && !reconnect_) {
    std::vector<std::string> out;
    {
      std::lock_guard<std::mutex> lk(mu_);
      out.swap(outbox_);
    }
    if (out.empty()) {
      std::string ka =
          idle_line(std::chrono::duration<double>(std::chrono::steady_clock::now() - last_tx).count());
      if (!ka.empty()) out.push_back(std::move(ka));
    }
    for (const auto& o : out) {
      if (!conn_.send_line(o)) break;
      last_tx = std::chrono::steady_clock::now();
    }
    std::string line;
    int r = conn_.read_line(line, 200);
    if (r < 0) {
      warn("POOL", conn_.error());
      break;
    }
    if (r > 0) {
      last_rx = std::chrono::steady_clock::now();
      try {
        handle(line);
      } catch (const std::exception& e) {  // malformed pool data (types, numbers): drop the message
        warn("POOL", std::string("ignored a malformed message from the pool (") + e.what() + ")");
      }
    } else if (std::chrono::steady_clock::now() - last_rx > std::chrono::seconds(idle_limit_s())) {
      warn("POOL", "no data from the pool for " + std::to_string(idle_limit_s() / 60) + " minutes; reconnecting");
      break;
    }
  }
  connected_ = false;
  conn_.close();
  std::lock_guard<std::mutex> lk(mu_);
  have_job_ = false;  // a new session gets its own blob (reserved bytes)
  live_jobs_.clear();
  session_id_.clear();
  for (auto& [id, p] : pending_) on_result_(false, "connection lost", p.job_id, p.tag, p.work);
  pending_.clear();
  outbox_.clear();
  return true;
}

void MoneroPool::run() {
  int failures = 0;
  while (!stop_) {
    PoolEndpoint ep;
    {
      std::lock_guard<std::mutex> lk(mu_);
      ep = pools_[pool_index_];
    }
    bool had_session = session(ep);
    if (stop_) break;
    failures = had_session ? 0 : failures + 1;
    if (failures >= 3 && pools_.size() > 1) {
      std::lock_guard<std::mutex> lk(mu_);
      pool_index_ = (pool_index_ + 1) % pools_.size();
      failures = 0;
      warn("POOL", "switching to " + pools_[pool_index_].host + ":" + std::to_string(pools_[pool_index_].port));
    }
    for (int i = 0; i < 50 && !stop_; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
}

}  // namespace xm
