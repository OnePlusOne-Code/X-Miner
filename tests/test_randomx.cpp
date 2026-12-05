// RandomX (rx/0). Vectors: tevador/RandomX v2.0.1 src/tests/tests.cpp (test_a, test_b, test_e), non-V2 hashes.
#include <array>
#include <cstring>
#include <string>
#include <vector>

#include "algo/cpu/randomx/rx_engine.hpp"
#include "crypto/sha256.hpp"
#include "randomx/src/randomx.h"
#include "test.hpp"

namespace {

std::string hexs(const uint8_t* p, size_t n) {
  static const char* x = "0123456789abcdef";
  std::string s;
  for (size_t i = 0; i < n; ++i) {
    s += x[p[i] >> 4];
    s += x[p[i] & 15];
  }
  return s;
}

std::vector<uint8_t> unhex(const std::string& h) {
  std::vector<uint8_t> v(h.size() / 2);
  for (size_t i = 0; i < v.size(); ++i) v[i] = static_cast<uint8_t>(std::stoi(h.substr(2 * i, 2), nullptr, 16));
  return v;
}

// Light mode (cache + VM, no dataset).
std::string rx_test_hash_hex(const std::string& key, const std::vector<uint8_t>& input, bool jit) {
  randomx_flags f = randomx_get_flags();
  if (!jit) f = static_cast<randomx_flags>(f & ~RANDOMX_FLAG_JIT);
  randomx_cache* cache = randomx_alloc_cache(f);
  if (!cache) return "no cache";
  randomx_init_cache(cache, key.data(), key.size());
  randomx_vm* vm = randomx_create_vm(f, cache, nullptr);
  if (!vm) {
    randomx_release_cache(cache);
    return "no vm";
  }
  uint8_t h[RANDOMX_HASH_SIZE];
  randomx_calculate_hash(vm, input.data(), input.size(), h);
  randomx_destroy_vm(vm);
  randomx_release_cache(cache);
  return hexs(h, sizeof(h));
}

std::string rx_test_hash_hex(const std::string& key, const std::string& input, bool jit) {
  return rx_test_hash_hex(key, std::vector<uint8_t>(input.begin(), input.end()), jit);
}

}  // namespace

TEST(randomx_reference_vector_light) {
  CHECK_EQ(rx_test_hash_hex("test key 000", "This is a test", false),
           std::string("639183aae1bf4c9a35884cb46b09cad9175f04efd7684e7262a0ac1c2f0b4e3f"));
}

TEST(randomx_reference_vector_jit) {
  CHECK_EQ(rx_test_hash_hex("test key 000", "This is a test", true),
           std::string("639183aae1bf4c9a35884cb46b09cad9175f04efd7684e7262a0ac1c2f0b4e3f"));
}

TEST(randomx_reference_vector_lorem) {
  CHECK_EQ(rx_test_hash_hex("test key 000", "Lorem ipsum dolor sit amet", true),
           std::string("300a0adb47603dedb42228ccb2b211104f4da45af709cd7547cd049e9489c969"));
}

TEST(randomx_reference_vector_hex_input) {
  const auto in = unhex(
      "0b0b98bea7e805e0010a2126d287a2a0cc833d312cb786385a7c2f9de69d25537f584a9bc9977b00000000666fd8753bf61a8631f12984e3"
      "fd44f4014eca629276817b56f32e9b68bd82f416");
  CHECK_EQ(rx_test_hash_hex("test key 001", in, true),
           std::string("c56414121acda1713c2f2a819d8ae38aed7c80c35c2a769298d34f03833cd5f1"));
}

// rx::Engine in light mode (full_mem = false): shares, target filter, reseed, allocation order.
namespace {

std::array<uint8_t, 32> seed_of(const char* text) {
  auto d = xm::crypto::sha256(reinterpret_cast<const uint8_t*>(text), std::strlen(text));
  std::array<uint8_t, 32> s{};
  std::memcpy(s.data(), d.data(), 32);
  return s;
}

xm::rx::Job test_job(const std::array<uint8_t, 32>& seed, uint64_t target) {
  xm::rx::Job j;
  j.id = "t1";
  j.blob.assign(76, 0x11);
  j.seed = seed;
  j.target = target;
  return j;
}

std::string ref_hash(const xm::rx::Job& j, uint32_t nonce) {
  std::vector<uint8_t> b = j.blob;
  for (int k = 0; k < 4; ++k) b[xm::rx::Job::kNonceOffset + k] = uint8_t(nonce >> (8 * k));
  return rx_test_hash_hex(std::string(j.seed.begin(), j.seed.end()), b, true);
}

xm::rx::EngineOptions light() {
  xm::rx::EngineOptions o;
  o.full_mem = false;
  o.huge_pages = false;
  return o;
}

}  // namespace

TEST(rx_engine_light_shares_match_reference) {
  xm::rx::Engine e(light());
  std::string err;
  const auto job = test_job(seed_of("x-miner test seed"), ~0ull);
  CHECK(e.prepare(job.seed, err));
  auto w = e.make_worker(err);
  CHECK(w != nullptr);
  if (!w) return;
  std::vector<xm::rx::Share> shares;
  CHECK_EQ(w->run(job, 1000, 8, shares), 8u);
  CHECK_EQ(shares.size(), size_t(8));
  for (const auto& s : shares) {
    CHECK(s.nonce >= 1000 && s.nonce < 1008);
    CHECK_EQ(s.job_id, std::string("t1"));
    CHECK_EQ(hexs(s.hash.data(), 32), ref_hash(job, s.nonce));
  }
}

TEST(rx_engine_target_filters) {
  xm::rx::Engine e(light());
  std::string err;
  const auto job = test_job(seed_of("x-miner test seed"), 0x00000000ffffffffull);
  CHECK(e.prepare(job.seed, err));
  auto w = e.make_worker(err);
  if (!w) {
    CHECK(false);
    return;
  }
  std::vector<xm::rx::Share> shares;
  CHECK_EQ(w->run(job, 0, 8, shares), 8u);
  CHECK(shares.size() < 8);
  for (const auto& s : shares) CHECK(xm::rx::meets(s.hash, job.target));
}

TEST(rx_engine_reseed_changes_hashes) {
  xm::rx::Engine e(light());
  std::string err;
  const auto a = test_job(seed_of("seed A"), ~0ull), b = test_job(seed_of("seed B"), ~0ull);
  CHECK(e.prepare(a.seed, err));
  auto w = e.make_worker(err);
  if (!w) {
    CHECK(false);
    return;
  }
  std::vector<xm::rx::Share> sa, sb, stale;
  CHECK_EQ(w->run(a, 5, 1, sa), 1u);
  CHECK(e.prepare(a.seed, err));  // same seed: no rebuild, the worker stays valid
  CHECK_EQ(w->run(a, 6, 1, sa), 1u);
  CHECK(e.prepare(b.seed, err));
  CHECK_EQ(w->run(b, 5, 1, stale), 0u);  // made before the reseed: refuses to hash
  CHECK(stale.empty());
  auto w2 = e.make_worker(err);
  if (!w2) {
    CHECK(false);
    return;
  }
  CHECK_EQ(w2->run(b, 5, 1, sb), 1u);
  if (sa.empty() || sb.empty()) {
    CHECK(false);
    return;
  }
  CHECK(sa[0].hash != sb[0].hash);
  CHECK_EQ(hexs(sb[0].hash.data(), 32), ref_hash(b, 5));
}

TEST(rx_alloc_fallback_order) {
  const randomx_flags base = RANDOMX_FLAG_JIT;
  auto two = xm::rx::alloc_attempts(base, true);
  CHECK_EQ(two.size(), size_t(2));
  if (two.size() == 2) {
    CHECK(two[0] & RANDOMX_FLAG_LARGE_PAGES);
    CHECK(!(two[1] & RANDOMX_FLAG_LARGE_PAGES));
    CHECK(two[1] & RANDOMX_FLAG_JIT);
  }
  auto one = xm::rx::alloc_attempts(base, false);
  CHECK_EQ(one.size(), size_t(1));
  if (!one.empty()) CHECK(!(one[0] & RANDOMX_FLAG_LARGE_PAGES));
}

// Final-review fixes.
TEST(rx_init_range_no_overflow) {
  const unsigned long items = 34078719ul;  // randomx_dataset_item_count()
  auto r = xm::rx::init_range(items, 127, 128);
  CHECK_EQ(r.first + r.second, uint64_t(items));  // the last chunk ends at the last item
  auto r0 = xm::rx::init_range(items, 0, 128), r1 = xm::rx::init_range(items, 1, 128);
  CHECK_EQ(r0.first, uint64_t(0));
  CHECK_EQ(r0.first + r0.second, r1.first);
}
TEST(rx_dataset_fits_ram_rule) {
  const uint64_t MiB = 1ull << 20;
  // normal pages: dataset 2080 + cache 256 + 2 MiB per thread must be available
  CHECK(!xm::rx::dataset_fits(2000 * MiB, 16, false));
  CHECK(xm::rx::dataset_fits(4096 * MiB, 16, false));
  CHECK(!xm::rx::dataset_fits((2080 + 256 + 31) * MiB, 16, false));
  CHECK(xm::rx::dataset_fits((2080 + 256 + 32) * MiB, 16, false));
  CHECK(xm::rx::dataset_fits(0, 16, true));  // unknown available RAM: do not block
}
TEST(rx_worker_keeps_nicehash_byte) {
  xm::rx::Engine e(light());
  std::string err;
  auto job = test_job(seed_of("x-miner test seed"), ~0ull);
  job.nicehash = true;
  job.blob[xm::rx::Job::kNonceOffset + 3] = 0x5a;  // the proxy's byte
  CHECK(e.prepare(job.seed, err));
  auto w = e.make_worker(err);
  if (!w) {
    CHECK(false);
    return;
  }
  std::vector<xm::rx::Share> shares;
  CHECK_EQ(w->run(job, 0x12000100u, 2, shares), 2u);
  CHECK_EQ(shares.size(), size_t(2));
  for (const auto& s : shares) {
    CHECK_EQ(s.nonce >> 24, 0x5au);
    CHECK_EQ(hexs(s.hash.data(), 32), ref_hash(job, s.nonce));
  }
}
