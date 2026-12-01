// NEB work. See work.hpp.
#include "algo/neb/work.hpp"

#include <cstring>

namespace xm::neb {

namespace {

void put32(uint8_t* p, uint32_t v) {
  for (int i = 0; i < 4; ++i) p[i] = uint8_t(v >> (8 * i));
}

int nib(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

bool hex_bytes(const nlohmann::json& j, std::vector<uint8_t>& out) {
  if (!j.is_string()) return false;
  const std::string& s = j.get_ref<const std::string&>();
  if (s.size() % 2) return false;
  out.resize(s.size() / 2);
  for (size_t i = 0; i < out.size(); ++i) {
    int a = nib(s[2 * i]), b = nib(s[2 * i + 1]);
    if (a < 0 || b < 0) return false;
    out[i] = uint8_t(a << 4 | b);
  }
  return true;
}

bool hex32(const nlohmann::json& j, H32& out) {
  std::vector<uint8_t> v;
  if (!hex_bytes(j, v) || v.size() != 32) return false;
  std::memcpy(out.data(), v.data(), 32);
  return true;
}

template <class T>
bool uint_field(const nlohmann::json& o, const char* k, T& out) {
  auto it = o.find(k);
  if (it == o.end() || !it->is_number_unsigned()) return false;
  out = it->get<T>();
  return true;
}

}  // namespace

bool parse_job(const nlohmann::json& j, Job& out) {
  if (!j.is_object()) return false;
  Job n;
  auto id = j.find("job_id");
  if (id == j.end() || !id->is_string()) return false;
  n.id = id->get<std::string>();
  auto cl = j.find("clean");
  n.clean = cl != j.end() && cl->is_boolean() && cl->get<bool>();
  uint32_t slot = 0;
  if (!uint_field(j, "version", n.version) || !uint_field(j, "time_start", n.time_start) ||
      !uint_field(j, "time_window", n.time_window) || !uint_field(j, "bits", n.bits) ||
      !uint_field(j, "tx_count", n.tx_count) || !uint_field(j, "height", n.height) ||
      !uint_field(j, "expiry", n.expiry) || !uint_field(j, "slot", slot))
    return false;
  n.slot = int(slot);
  if (!j.contains("parent") || !hex32(j["parent"], n.parent)) return false;
  if (!j.contains("target") || !hex32(j["target"], n.target)) return false;
  if (!j.contains("share_target") || !hex32(j["share_target"], n.share_target)) return false;
  if (!j.contains("shares_root") || !hex32(j["shares_root"], n.shares_root)) return false;
  if (!j.contains("weights_hash") || !hex32(j["weights_hash"], n.weights_hash)) return false;
  if (!j.contains("coinbase_prefix") || !hex_bytes(j["coinbase_prefix"], n.cb_prefix)) return false;
  if (!j.contains("coinbase_suffix") || !hex_bytes(j["coinbase_suffix"], n.cb_suffix)) return false;
  auto br = j.find("branch");
  if (br == j.end() || !br->is_array() || br->size() > 4096) return false;
  for (const auto& e : *br) {
    H32 h;
    if (!hex32(e, h)) return false;
    n.branch.push_back(h);
  }
  if (n.tx_count < 1) return false;
  n.pool_target = out.pool_target;  // kept from the caller (set_target state)
  n.extranonce1 = out.extranonce1;
  out = std::move(n);
  return true;
}

H32 tagged(const char* tag, std::initializer_list<std::pair<const uint8_t*, size_t>> parts) {
  std::vector<uint8_t> buf(tag, tag + std::strlen(tag));
  for (const auto& p : parts) buf.insert(buf.end(), p.first, p.first + p.second);
  return blake3::hash(buf.data(), buf.size());
}

H32 body_root(const Job& job, const En2& en2) {
  std::vector<uint8_t> cb(job.cb_prefix);
  cb.insert(cb.end(), job.extranonce1.begin(), job.extranonce1.end());
  cb.insert(cb.end(), en2.begin(), en2.end());
  cb.insert(cb.end(), job.cb_suffix.begin(), job.cb_suffix.end());
  const H32 cbh = blake3::hash(cb.data(), cb.size());
  H32 acc = tagged("leaf", {{cbh.data(), 32}});
  for (const H32& s : job.branch) acc = tagged("node", {{acc.data(), 32}, {s.data(), 32}});
  uint8_t cnt[4];
  put32(cnt, job.tx_count);
  return tagged("body", {{cnt, 4}, {acc.data(), 32}, {job.shares_root.data(), 32}});
}

std::array<uint8_t, 80> header(const Job& job, const H32& br, uint32_t time, uint32_t nonce) {
  std::array<uint8_t, 80> h{};
  put32(h.data(), job.version);
  std::memcpy(h.data() + 4, job.parent.data(), 32);
  std::memcpy(h.data() + 36, br.data(), 32);
  put32(h.data() + 68, time);
  put32(h.data() + 72, job.bits);
  put32(h.data() + 76, nonce);
  return h;
}

Roller::Roller(const Job& job, uint64_t seed)
    : seed_(seed), time_(job.time_start), last_(job.time_start + job.time_window) {}

bool Roller::next(En2& en2, uint32_t& time) {
  const uint64_t t = uint64_t(time_) + counter_ / kRollsPerTime;
  if (t > last_) return false;
  put32(en2.data(), uint32_t(seed_));
  put32(en2.data() + 4, uint32_t(seed_ >> 32));
  put32(en2.data() + 8, uint32_t(counter_ % kRollsPerTime));
  time = uint32_t(t);
  ++counter_;
  return true;
}

}  // namespace xm::neb
