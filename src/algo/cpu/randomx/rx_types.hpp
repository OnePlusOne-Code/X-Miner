// RandomX (rx/0, Monero) job and share, and the pool target rules.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace xm::rx {

struct Job {
  std::string id;
  std::vector<uint8_t> blob;          // hashing blob; the 4-byte nonce sits at kNonceOffset, little-endian
  uint64_t target = 0;                // share when the hash's last 8 bytes (LE uint64) are below it
  std::array<uint8_t, 32> seed{};     // RandomX key (seed_hash): changes every 2048 blocks
  uint64_t height = 0;
  bool nicehash = false;              // pool owns nonce byte 42 (xmrig-proxy / NiceHash): only the low 24 bits are ours
  static constexpr size_t kNonceOffset = 39;
};

struct Share {
  std::string job_id;
  uint32_t nonce = 0;
  std::array<uint8_t, 32> hash{};
  bool is_block = false;
};

// Pool "target": 8 hex chars = 4-byte LE compact target, scaled to 64 bits as 2^64-1 / (2^32-1 / t32);
// 16 hex chars = the LE uint64 itself. 0 on anything else.
uint64_t target_from_hex(const std::string& hex);

// LE uint64 of hash bytes 24..31 < target.
bool meets(const std::array<uint8_t, 32>& hash, uint64_t target);

}  // namespace xm::rx
