#include "pool/neb_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <exception>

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

bool unhex(const std::string& s, std::vector<uint8_t>& out) {
  if (s.size() % 2) return false;
  out.resize(s.size() / 2);
  for (size_t i = 0; i < out.size(); ++i) {
    const int a = nib(s[2 * i]), b = nib(s[2 * i + 1]);
    if (a < 0 || b < 0) return false;
    out[i] = uint8_t(a << 4 | b);
  }
  return true;
}

std::string tohex(const uint8_t* b, size_t n) {
  static const char* x = "0123456789abcdef";
  std::string s;
  for (size_t i = 0; i < n; ++i) {
    s += x[b[i] >> 4];
    s += x[b[i] & 15];
  }
  return s;
}

bool ticket_less(const blake3::Hash& a, const blake3::Hash& b) {
  for (int i = 31; i >= 0; --i)
    if (a[i] != b[i]) return a[i] < b[i];
  return false;
}

std::mutex g_expected_mu;
std::string g_expected_dataset;
std::atomic<NebPool*> g_primary{nullptr};  // the user's pool: the first one constructed

}  // namespace

static NebPool::ModelHook g_model_hook;  // set once before any pool starts

void NebPool::set_model_hook(ModelHook hook) { g_model_hook = std::move(hook); }

void NebPool::set_expected_dataset(const std::string& hash_hex) {
  std::lock_guard<std::mutex> lk(g_expected_mu);
  g_expected_dataset = hash_hex;
}

std::string neb_error_text(int code) {
  switch (code) {
    case 21: return "job not found or expired";
    case 22: return "duplicate share";
    case 23: return "ticket above the pool target";
    case 24: return "login refused";
    case 25: return "not subscribed";
    case 26: return "time outside the job's window";
    case 27: return "wrong extranonce2 length";
    default: return "pool error";
  }
}

NebPool::NebPool(std::vector<PoolEndpoint> pools, std::string login, std::string password, ResultFn on_result)
    : pools_(std::move(pools)), login_(std::move(login)), password_(std::move(password)),
      on_result_(std::move(on_result)) {
  NebPool* none = nullptr;
  g_primary.compare_exchange_strong(none, this);
}

NebPool::~NebPool() {
  stop();
  NebPool* me = this;
  g_primary.compare_exchange_strong(me, nullptr);
}

void NebPool::start() {
  NebPool* p = g_primary.load();
  if (p && p != this) {  // a dev-fee pool: try the user's session first
    auto g = std::make_shared<Guest>();
    g->login = login_;
    g->password = password_;
    g->on_result = on_result_;
    host_ = p;
    guest_ = g;
    if (p->request_attach(g)) {
      thread_ = std::thread([this] {  // fall back to an own connection if the user's pool refuses the fee login
        while (!stop_) {
          if (guest_->state.load() == kRefused) {
            info("FEE", "the pool refused the dev-fee login on your session; fee windows use their own connection");
            run();
            return;
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
      });
      return;
    }
    guest_->state = kRefused;  // the user's session is not ready: an own connection now
  }
  thread_ = std::thread([this] { run(); });
}

bool NebPool::connected() const {
  return guest_ && guest_->state.load() == kAttached ? host_->connected() : connected_.load();
}

void NebPool::stop() {
  if (guest_) guest_->state = kGone;  // the host drops a gone guest's attach answers; its share answers still arrive
  stop_ = true;
  if (thread_.joinable()) thread_.join();
}

bool NebPool::request_attach(const std::shared_ptr<Guest>& g) {
  std::lock_guard<std::mutex> lk(mu_);
  if (!authorized_ || !subscribed_) return false;
  const int id = next_id_++;
  attach_waiters_[id] = g;
  outbox_.push_back(json({{"id", id}, {"method", "mining.authorize"}, {"params", {g->login, g->password}}}).dump());
  return true;
}

void NebPool::submit_as(const std::shared_ptr<Guest>& g, const neb::Share& s, int tag) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    const bool live = authorized_ && std::find(live_jobs_.begin(), live_jobs_.end(), s.job_id) != live_jobs_.end() &&
                      !(s.job_id == job_.id && job_.expiry_local && unix_now() > job_.expiry_local);
    if (live) {
      queue_.push_back({s, tag, g});
      return;
    }
  }
  g->on_result(false, "job expired before submit", s.job_id, tag, s.work);
}

uint32_t NebPool::unix_now() const {
  return unix_clock_ ? unix_clock_() : uint32_t(std::time(nullptr));
}

double NebPool::mono_now() const {
  if (mono_clock_) return mono_clock_();
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::string NebPool::endpoint() const {
  std::lock_guard<std::mutex> lk(mu_);
  const auto& p = pools_[pool_index_];
  return p.host + ":" + std::to_string(p.port);
}

std::string NebPool::dataset_hash() const {
  std::lock_guard<std::mutex> lk(mu_);
  return dataset_hash_;
}

bool NebPool::job(neb::Job& out, uint64_t& version) const {
  if (guest_) {
    const int st = guest_->state.load();
    if (st == kAttached) return host_->own_job(out, version);
    if (st == kWaiting || st == kGone) return false;  // waiting for the user's session to authorize the fee login
  }
  return own_job(out, version);
}

bool NebPool::own_job(neb::Job& out, uint64_t& version) const {
  std::lock_guard<std::mutex> lk(mu_);
  if (!have_job_ || !authorized_ || !subscribed_ || !dataset_ok_) return false;
  if (job_.expiry_local && unix_now() > job_.expiry_local) return false;
  auto it = models_.find({job_.weights_hash, job_.slot});
  if (it == models_.end()) return false;
  out = job_;
  out.model = it->second.model;
  version = version_.load();
  return true;
}

bool NebPool::model(const neb::H32& wh, neb::Model& out, int& slot) const {
  std::lock_guard<std::mutex> lk(mu_);
  for (const auto& [k, e] : models_)
    if (k.first == wh) {
      out = *e.model;
      slot = e.slot;
      return true;
    }
  return false;
}

void NebPool::submit(const neb::Share& s, int tag) {
  if (guest_ && guest_->state.load() == kAttached) {
    host_->submit_as(guest_, s, tag);
    return;
  }
  {
    std::lock_guard<std::mutex> lk(mu_);
    const bool live = authorized_ && std::find(live_jobs_.begin(), live_jobs_.end(), s.job_id) != live_jobs_.end() &&
                      !(s.job_id == job_.id && job_.expiry_local && unix_now() > job_.expiry_local);
    if (live) {
      queue_.push_back({s, tag, nullptr});
      return;
    }
  }
  on_result_(false, "job expired before submit", s.job_id, tag, s.work);
}

void NebPool::pump() {
  std::vector<Queued> late;
  {
    std::lock_guard<std::mutex> lk(mu_);
    const double now = mono_now();
    if (last_refill_ < 0) last_refill_ = now;
    tokens_ = std::min(kBurst, tokens_ + kRate * (now - last_refill_));
    last_refill_ = now;
    // drop shares whose job is no longer live
    std::vector<Queued> keep;
    for (auto& q : queue_) {
      const bool live = std::find(live_jobs_.begin(), live_jobs_.end(), q.share.job_id) != live_jobs_.end();
      (live ? keep : late).push_back(std::move(q));
    }
    queue_.swap(keep);
    std::sort(queue_.begin(), queue_.end(),
              [](const Queued& a, const Queued& b) { return ticket_less(a.share.ticket, b.share.ticket); });
    size_t sent = 0;
    while (sent < queue_.size() && tokens_ >= 1) {
      const neb::Share& s = queue_[sent].share;
      const std::shared_ptr<Guest>& g = queue_[sent].guest;
      const int id = next_id_++;
      json msg = {{"id", id},
                  {"method", "mining.submit"},
                  {"params", {g ? g->login : login_, s.job_id, tohex(s.en2.data(), s.en2.size()), s.time, s.nonce}}};
      pending_[id] = {s.job_id, queue_[sent].tag, s.work, g};
      outbox_.push_back(msg.dump());
      tokens_ -= 1;
      ++sent;
    }
    queue_.erase(queue_.begin(), queue_.begin() + long(sent));
    if (queue_.size() > size_t(kBurst)) {
      const uint64_t n = queue_.size() - size_t(kBurst);
      if (dropped_.fetch_add(n) == 0)
        info("POOL", "more shares than the pool takes (8 per second); keeping the lowest tickets");
      queue_.resize(size_t(kBurst));
    }
  }
  for (auto& q : late)
    (q.guest ? q.guest->on_result : on_result_)(false, "job expired before submit", q.share.job_id, q.tag, q.share.work);
}

std::vector<std::string> NebPool::take_outbox_for_test() {
  std::lock_guard<std::mutex> lk(mu_);
  std::vector<std::string> o;
  o.swap(outbox_);
  return o;
}

void NebPool::set_clock_for_test(std::function<uint32_t()> unix_now, std::function<double()> mono_now) {
  unix_clock_ = std::move(unix_now);
  mono_clock_ = std::move(mono_now);
}

void NebPool::handle(const std::string& line) {
  json m = json::parse(line, nullptr, false);
  if (m.is_discarded() || !m.is_object()) return;
  const std::string method = m.contains("method") && m["method"].is_string() ? m["method"].get<std::string>() : "";
  const json params = m.contains("params") ? m["params"] : json();
  if (method == "mining.set_target") {
    std::vector<uint8_t> t;
    if (!params.is_array() || params.empty() || !params[0].is_string() || !unhex(params[0].get<std::string>(), t) ||
        t.size() != 32)
      return;
    std::lock_guard<std::mutex> lk(mu_);
    if (std::memcmp(pool_target_.data(), t.data(), 32) != 0) {
      double tv = 0;
      for (int i = 31; i >= 0; --i) tv = tv * 256.0 + t[i];
      char buf[96];
      std::snprintf(buf, sizeof buf, "share target: about %.3g attempts per share", tv > 0 ? std::ldexp(1.0, 256) / tv : 0.0);
      info("POOL", buf);
    }
    std::memcpy(pool_target_.data(), t.data(), 32);
    return;
  }
  if (method == "mining.set_model") {
    if (!params.is_array() || params.size() < 3 || !params[0].is_number_unsigned() || !params[1].is_string() ||
        !params[2].is_string())
      return;
    std::vector<uint8_t> wh, packed;
    if (!unhex(params[1].get<std::string>(), wh) || wh.size() != 32 || !unhex(params[2].get<std::string>(), packed)) return;
    neb::Model model;
    if (!neb::unpack_model(packed.data(), packed.size(), model)) {
      warn("POOL", "the pool sent a model of " + std::to_string(packed.size()) + " bytes; X-Miner supports KEP1 (13000)");
      return;
    }
    neb::H32 key;
    std::memcpy(key.data(), wh.data(), 32);
    if (neb::weights_hash(model) != key) {
      warn("POOL", "the pool sent a model whose weights do not match its hash; ignored");
      return;
    }
    const std::pair<neb::H32, int> mk{key, int(params[0].get<unsigned>())};
    auto shared = std::make_shared<const neb::Model>(model);
    bool fresh = false;
    {
      std::lock_guard<std::mutex> lk(mu_);
      fresh = !models_.count(mk);
      if (fresh) {
        model_order_.push_back(mk);
        while (model_order_.size() > 6) {
          models_.erase(model_order_.front());
          model_order_.pop_front();
        }
      }
      models_[mk] = {mk.second, shared};
    }
    if (fresh && g_model_hook) g_model_hook(key, mk.second, shared);
    return;
  }
  if (method == "mining.notify") {
    if (!params.is_array() || params.empty()) return;
    std::lock_guard<std::mutex> lk(mu_);
    neb::Job j;
    j.pool_target = pool_target_;
    j.extranonce1 = extranonce1_;
    if (!neb::parse_job(params[0], j)) {
      warn("POOL", "ignored a malformed job");
      return;
    }
    // the job's lifetime counts from its arrival, so a rig clock that is off still mines (review fix I3)
    j.expiry_local = j.expiry > j.time_start ? unix_now() + (j.expiry - j.time_start) : 0;
    if (j.clean) live_jobs_.clear();
    if (std::find(live_jobs_.begin(), live_jobs_.end(), j.id) == live_jobs_.end()) live_jobs_.push_back(j.id);
    while (live_jobs_.size() > 32) live_jobs_.pop_front();
    job_ = std::move(j);
    have_job_ = true;
    ++version_;
    return;
  }
  if (!method.empty()) return;  // other notifications
  if (!m.contains("id") || !m["id"].is_number_integer()) return;
  const int id = m["id"].get<int>();
  const json& r = m.contains("result") ? m["result"] : json();
  const json& e = m.contains("error") ? m["error"] : json();
  if (id == 1) {  // subscribe
    if (!r.is_object()) {
      error("POOL", "subscribe failed: " + line);
      reconnect_ = true;
      return;
    }
    std::vector<uint8_t> en1;
    const int en2 = r.value("extranonce2_size", 0);
    if (!r.contains("extranonce1") || !r["extranonce1"].is_string() || !unhex(r["extranonce1"].get<std::string>(), en1) ||
        en2 != neb::kExtranonce2) {
      error("POOL", "unexpected subscribe result (extranonce2 size " + std::to_string(en2) + "): " + line);
      reconnect_ = true;
      return;
    }
    std::lock_guard<std::mutex> lk(mu_);
    extranonce1_ = en1;
    dataset_hash_ = r.value("dataset_hash", "");
    subscribed_ = true;
    std::string want;
    {
      std::lock_guard<std::mutex> g(g_expected_mu);
      want = g_expected_dataset;
    }
    dataset_ok_ = want.empty() || dataset_hash_ == want;
    if (!dataset_ok_)
      error("POOL", "the pool's NEB dataset is " + dataset_hash_ + " but neb-datasets.bin is " + want +
                        ": get the dataset file the network now uses (and an X-Miner that supports it); not mining");
    return;
  }
  if (id == 2) {  // authorize
    if (r.is_boolean() && r.get<bool>()) {
      std::lock_guard<std::mutex> lk(mu_);
      authorized_ = true;
      info("POOL", "authorized as " + login_);
    } else {
      std::string why = e.is_array() && e.size() >= 2 && e[0].is_number_integer()
                            ? neb_error_text(e[0].get<int>()) + ": " + e[1].dump()
                            : line;
      error("POOL", "authorize failed: " + why);
      reconnect_ = true;
    }
    return;
  }
  {
    std::lock_guard<std::mutex> lk(mu_);
    auto w = attach_waiters_.find(id);
    if (w != attach_waiters_.end()) {  // the answer to a dev-fee guest's authorize: only its shared record is touched
      const std::shared_ptr<Guest> g = w->second;
      attach_waiters_.erase(w);
      const bool ok = r.is_boolean() && r.get<bool>();
      guests_.erase(std::remove(guests_.begin(), guests_.end(), g), guests_.end());
      int st = g->state.load();
      if (st != kGone) {
        if (ok) {
          guests_.push_back(g);
          if (st == kWaiting) info("FEE", "dev fee windows mine on your pool session (fee login authorized there)");
          g->state.compare_exchange_strong(st, kAttached);
        } else {
          g->state.compare_exchange_strong(st, kRefused);
        }
      }
      return;
    }
  }
  Pending pd;
  {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = pending_.find(id);
    if (it == pending_.end()) return;
    pd = it->second;
    pending_.erase(it);
  }
  const bool ok = r.is_boolean() && r.get<bool>() && e.is_null();
  std::string err;
  if (!ok) {
    if (e.is_array() && e.size() >= 1 && e[0].is_number_integer()) {
      err = neb_error_text(e[0].get<int>());
      if (e.size() >= 2 && e[1].is_string()) err += " (" + e[1].get<std::string>() + ")";
    } else {
      err = line;
    }
  }
  (pd.guest ? pd.guest->on_result : on_result_)(ok, err, pd.job_id, pd.tag, pd.work);
}

bool NebPool::session(const PoolEndpoint& ep) {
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
    authorized_ = subscribed_ = have_job_ = false;
    live_jobs_.clear();
    pool_target_ = {};
  }
  conn_.send_line(json({{"id", 1}, {"method", "mining.subscribe"}, {"params", {"X-Miner/" XM_VERSION, "neb-pool/1"}}}).dump());
  conn_.send_line(json({{"id", 2}, {"method", "mining.authorize"}, {"params", {login_, password_}}}).dump());
  {
    std::lock_guard<std::mutex> lk(mu_);  // re-authorize the dev-fee login of attached guests on the new session
    guests_.erase(std::remove_if(guests_.begin(), guests_.end(), [](const std::shared_ptr<Guest>& g) { return g->state.load() == kGone; }),
                  guests_.end());
    for (const auto& g : guests_) {
      const int id = next_id_++;
      attach_waiters_[id] = g;
      conn_.send_line(json({{"id", id}, {"method", "mining.authorize"}, {"params", {g->login, g->password}}}).dump());
    }
  }
  connected_ = true;
  auto last_rx = std::chrono::steady_clock::now();
  while (!stop_ && !reconnect_) {
    pump();
    std::vector<std::string> out;
    {
      std::lock_guard<std::mutex> lk(mu_);
      out.swap(outbox_);
    }
    for (const auto& o : out)
      if (!conn_.send_line(o)) break;
    std::string line;
    const int r = conn_.read_line(line, 100);
    if (r < 0) {
      warn("POOL", conn_.error());
      break;
    }
    if (r > 0) {
      last_rx = std::chrono::steady_clock::now();
      try {
        handle(line);
      } catch (const std::exception& ex) {
        warn("POOL", std::string("ignored a malformed message from the pool (") + ex.what() + ")");
      }
    } else if (std::chrono::steady_clock::now() - last_rx > std::chrono::minutes(5)) {
      warn("POOL", "no data from the pool for 5 minutes; reconnecting");
      break;
    }
  }
  connected_ = false;
  conn_.close();
  std::vector<Pending> lost;
  {
    std::lock_guard<std::mutex> lk(mu_);
    have_job_ = authorized_ = subscribed_ = false;
    live_jobs_.clear();
    for (auto& [id, pd] : pending_) lost.push_back(pd);
    pending_.clear();
    outbox_.clear();
    for (auto& q : queue_) lost.push_back({q.share.job_id, q.tag, q.share.work, q.guest});
    queue_.clear();
  }
  for (auto& pd : lost) (pd.guest ? pd.guest->on_result : on_result_)(false, "connection lost", pd.job_id, pd.tag, pd.work);
  return true;
}

void NebPool::run() {
  int failures = 0;
  while (!stop_) {
    PoolEndpoint ep;
    {
      std::lock_guard<std::mutex> lk(mu_);
      ep = pools_[pool_index_];
    }
    const bool had_session = session(ep);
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
