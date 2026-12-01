// NEB work: the job of neb-pool/1 (spec/pool.md), the coinbase -> body_root -> 80-byte header chain
// (spec/node.md 4.2, 7.1), and the rolling of extranonce2 and time once a header's 2^32 nonces are used.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "algo/neb/neb.hpp"
#include "crypto/blake3.hpp"
#include "nlohmann/json.hpp"

namespace xm::neb {

constexpr int kExtranonce2 = 12;
using En2 = std::array<uint8_t, kExtranonce2>;
using H32 = std::array<uint8_t, 32>;

struct Job {
  std::string id;
  bool clean = false;
  uint32_t version = 0, time_start = 0, time_window = 0, bits = 0, tx_count = 0, height = 0, expiry = 0;
  int slot = 0;
  H32 parent{}, target{}, share_target{}, shares_root{}, weights_hash{};
  H32 pool_target{};  // from the last mining.set_target before this job
  std::vector<uint8_t> cb_prefix, cb_suffix, extranonce1;
  std::vector<H32> branch;
  std::shared_ptr<const Model> model;  // the model the job names (filled by the pool client)
  uint32_t expiry_local = 0;  // the local time the job expires: its lifetime (expiry - time_start) from arrival
};

struct Share {
  std::string job_id;
  En2 en2{};
  uint32_t time = 0, nonce = 0;
  blake3::Hash ticket{};
  bool is_block = false;  // ticket <= the block target
  double work = 0;  // attempts a pool credits: 2^256 / pool target
};

// Parses the job object of mining.notify (all fields of spec/pool.md); false on a missing or malformed field.
bool parse_job(const nlohmann::json& j, Job& out);

// H("tag", parts...) of spec/node.md section 3: BLAKE3 of the tag's ASCII bytes followed by the parts.
H32 tagged(const char* tag, std::initializer_list<std::pair<const uint8_t*, size_t>> parts);
H32 body_root(const Job& job, const En2& en2);
std::array<uint8_t, 80> header(const Job& job, const H32& body_root, uint32_t time, uint32_t nonce);

// One (extranonce2, time) per 2^32-nonce header. extranonce2 counts up from a seed (its first 4 bytes are the
// caller's unit/session space); after kRollsPerTime values the time advances by one second, staying within
// [time_start, time_start + time_window]. next() returns false when the window is exhausted.
class Roller {
 public:
  static constexpr uint32_t kRollsPerTime = 1u << 16;
  Roller(const Job& job, uint64_t seed);
  bool next(En2& en2, uint32_t& time);

 private:
  uint64_t seed_, counter_ = 0;
  uint32_t time_, last_;
};

// Which model's table a GPU holds. A job is mined only once the table of the model it names is built: a job for
// another model first rebuilds the table (TableSwitch::needs), so a job is never mined against another model's table.
class TableSwitch {
 public:
  bool needs(const Job& job) const { return !valid_ || job.weights_hash != built_ || job.slot != slot_; }
  void built_for(const Job& job) {
    built_ = job.weights_hash;
    slot_ = job.slot;
    valid_ = true;
  }
  void invalidate() { valid_ = false; }

 private:
  H32 built_{};
  int slot_ = -1;
  bool valid_ = false;
};

}  // namespace xm::neb
