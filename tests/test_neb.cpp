// NEB (nebhash v2, KEP1) reference against the official vectors (SilasEigen/neb @7dd1dd2 vectors/nebhash2.txt,
// Apache-2.0), replayed on the synthetic test dataset of spec/nebhash-v2.md section 8.
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "algo/neb/neb.hpp"
#include "test.hpp"

using namespace xm;
using namespace xm::neb;

namespace {

std::string hexs(const uint8_t* b, size_t n) {
  static const char* x = "0123456789abcdef";
  std::string s;
  for (size_t i = 0; i < n; ++i) {
    s += x[b[i] >> 4];
    s += x[b[i] & 15];
  }
  return s;
}

void le32(uint8_t* p, uint32_t v) {
  for (int i = 0; i < 4; ++i) p[i] = static_cast<uint8_t>(v >> (8 * i));
}

std::array<uint8_t, 32> share_key(uint32_t s, uint32_t j) {
  uint8_t in[24];
  std::memcpy(in, "neb-test-share2", 15);
  in[15] = 1;
  le32(in + 16, s);
  le32(in + 20, j);
  return blake3::hash(in, 24);
}

}  // namespace

TEST(neb_vectors_kep1) {
  std::ifstream f(std::string(XM_TEST_VECTORS) + "/neb_nebhash2.txt");
  CHECK(f.good());
  auto rec = synthetic_dataset(2048);
  DatasetView ds{rec.data(), 2048};
  Model m;
  uint8_t seed[32] = {0};
  init_model(seed, m);
  std::vector<int32_t> sum(kWeights, 0);
  int shares = 0, states = 0, inits = 0;
  std::string line;
  while (std::getline(f, line)) {
    std::istringstream is(line);
    std::string kind;
    int arch = 0;
    is >> kind >> arch;
    if (arch != 1) continue;
    if (kind == "init") {
      std::string wh, rh;
      is >> wh >> rh;
      auto w = weights_hash(m);
      auto r = residual_hash(m);
      CHECK_EQ(hexs(w.data(), 32), wh);
      CHECK_EQ(hexs(r.data(), 32), rh);
      ++inits;
    } else if (kind == "share") {
      int s = 0, j = 0;
      std::string dg, tk;
      is >> s >> j >> dg >> tk;
      auto key = share_key(static_cast<uint32_t>(s), static_cast<uint32_t>(j));
      std::vector<int32_t> g(kWeights);
      Attempt a = attempt(m, ds, key.data(), g.data());
      CHECK_EQ(hexs(a.digest.data(), 32), dg);
      CHECK_EQ(hexs(a.ticket.data(), 32), tk);
      for (int b = 0; b < kNb; ++b) {
        uint32_t want = 0;
        is >> want;
        CHECK_EQ(a.idx[b], want);
      }
      for (int k = 0; k < kWeights; ++k) sum[k] += g[k];
      ++shares;
    } else if (kind == "state") {
      int s = 0, cnt = 0;
      std::string wh, rh;
      is >> s >> cnt >> wh >> rh;
      apply_step(m, sum.data());
      std::fill(sum.begin(), sum.end(), 0);
      auto w = weights_hash(m);
      auto r = residual_hash(m);
      CHECK_EQ(hexs(w.data(), 32), wh);
      CHECK_EQ(hexs(r.data(), 32), rh);
      ++states;
    }
  }
  CHECK_EQ(inits, 1);
  CHECK_EQ(states, 6);
  CHECK_EQ(shares, 87);
}

TEST(neb_unpack_rejects_wrong_length) {
  std::vector<uint8_t> p(kPacked + 1, 0x21);
  Model m;
  CHECK(!unpack_model(p.data(), kPacked - 1, m));
  CHECK(!unpack_model(p.data(), kPacked + 1, m));
  CHECK(unpack_model(p.data(), kPacked, m));
  CHECK_EQ(static_cast<int>(m.w[0]), 1);   // low nibble first
  CHECK_EQ(static_cast<int>(m.w[1]), 2);
  p[0] = 0xF8;
  unpack_model(p.data(), kPacked, m);
  CHECK_EQ(static_cast<int>(m.w[0]), -8);
  CHECK_EQ(static_cast<int>(m.w[1]), -1);
}

TEST(neb_pack_roundtrip_matches_weights_hash) {
  Model m;
  uint8_t seed[32] = {7};
  init_model(seed, m);
  auto packed = pack_model(m);
  Model u;
  CHECK(unpack_model(packed.data(), packed.size(), u));
  CHECK(u.w == m.w);
  CHECK(weights_hash(u) == weights_hash(m));
}

TEST(neb_ticket_le) {
  uint8_t t[32] = {0}, b[32] = {0};
  t[31] = 5;
  b[31] = 5;
  blake3::Hash h{};
  std::memcpy(h.data(), t, 32);
  CHECK(ticket_le(h, b));
  h[0] = 1;  // one above (little-endian: byte 0 is least significant)
  CHECK(!ticket_le(h, b));
  b[30] = 1;
  CHECK(ticket_le(h, b));
}

// ---- dataset file ----
#include "algo/neb/dataset.hpp"

namespace {

std::vector<uint8_t> set_file(const std::vector<std::pair<uint32_t, uint32_t>>& sets) {  // (arch, n)
  std::vector<uint8_t> f = {'N', 'M', 'D', 'S', 0, 0, 0, 0};
  le32(f.data() + 4, static_cast<uint32_t>(sets.size()));
  for (auto [arch, n] : sets) {
    size_t at = f.size();
    f.resize(at + 12);
    std::memcpy(f.data() + at, "NMD2", 4);
    le32(f.data() + at + 4, arch);
    le32(f.data() + at + 8, n);
    for (uint32_t i = 0; i < n; ++i) {
      for (int p = 0; p < kNin; ++p) f.push_back(static_cast<uint8_t>((i + p) & 7));
      f.push_back(static_cast<uint8_t>(i & 1));
    }
  }
  return f;
}

}  // namespace

TEST(neb_dataset_parses_set_file) {
  Datasets d;
  std::string err;
  CHECK(d.load_bytes(set_file({{1, 3}, {1, 2}}), err));
  CHECK_EQ(d.count(), size_t(2));
  DatasetView v;
  CHECK(d.view(0, v));
  CHECK_EQ(v.n, 3u);
  CHECK_EQ(static_cast<int>(v.rec[kRecord + 1]), 2);  // record 1, value 1 = (1 + 1) & 7
  CHECK(d.view(1, v));
  CHECK_EQ(v.n, 2u);
  CHECK(!d.view(2, v));
  CHECK_EQ(d.hash_hex().size(), size_t(64));
}

TEST(neb_dataset_rejects_bad_files) {
  std::string err;
  auto good = set_file({{1, 2}});
  {
    auto f = good;
    f[20 + 5] = 8;  // a value above 7 (records start at byte 20)
    Datasets d;
    CHECK(!d.load_bytes(f, err));
    CHECK(!err.empty());
  }
  {
    auto f = good;
    f[20 + kNin] = 2;  // a label above 1
    Datasets d;
    CHECK(!d.load_bytes(f, err));
  }
  {
    auto f = set_file({{2, 2}});  // RET2: not supported
    Datasets d;
    CHECK(!d.load_bytes(f, err));
  }
  {
    auto f = good;
    f.push_back(0);  // trailing byte
    Datasets d;
    CHECK(!d.load_bytes(f, err));
  }
  {
    auto f = good;
    std::memcpy(f.data() + 8, "NMD1", 4);  // a v1 dataset
    Datasets d;
    CHECK(!d.load_bytes(f, err));
  }
  {
    Datasets d;
    CHECK(!d.load_bytes(std::vector<uint8_t>(good.begin(), good.begin() + 20), err));  // truncated
  }
}

TEST(neb_dataset_hash_mismatch_is_fatal) {
  Datasets d;
  std::string err;
  CHECK(d.load_bytes(set_file({{1, 2}}), err));
  CHECK(d.check_hash(d.hash_hex(), err));
  CHECK(!d.check_hash(kMainnetDatasetHash, err));
  CHECK(err.find(kMainnetDatasetHash) != std::string::npos);
  CHECK(err.find(d.hash_hex()) != std::string::npos);
}

TEST(neb_dataset_real_file) {
  const std::string path = std::string(XM_TEST_VECTORS) + "/neb-datasets.bin";
  std::ifstream probe(path, std::ios::binary);
  if (!probe.good()) {
    std::printf("  (skipped: %s not present)\n", path.c_str());
    return;
  }
  Datasets d;
  std::string err;
  CHECK(d.load(path, err));
  CHECK_EQ(d.hash_hex(), std::string(kMainnetDatasetHash));
  DatasetView v;
  CHECK(d.view(0, v));
  CHECK_EQ(v.n, 13404u);
  CHECK(d.view(1, v));
  CHECK_EQ(v.n, 7089u);
}

// ---- work: header and rolling ----
#include <set>

#include "algo/neb/neb_gpu.hpp"
#include "algo/neb/work.hpp"

namespace {

std::vector<std::string> session_lines() {
  std::ifstream f(std::string(XM_TEST_VECTORS) + "/neb_2miners_session.txt");
  std::vector<std::string> v;
  std::string l;
  while (std::getline(f, l)) v.push_back(l);
  return v;
}

bool first_job(Job& job) {
  auto lines = session_lines();
  if (lines.empty()) return false;
  auto sub = nlohmann::json::parse(lines[0])["result"];
  for (auto& l : lines) {
    auto m = nlohmann::json::parse(l);
    if (m.value("method", "") == "mining.notify") {
      if (!parse_job(m["params"][0], job)) return false;
      std::string en1 = sub["extranonce1"];
      for (size_t i = 0; i < en1.size(); i += 2) job.extranonce1.push_back(uint8_t(std::stoul(en1.substr(i, 2), nullptr, 16)));
      return true;
    }
  }
  return false;
}

}  // namespace

// Expected values computed independently with the NEB project's pure-Python BLAKE3 oracle (pow/oracle/blake3_full.py)
// from the captured 2miners job 6ed9, extranonce2 = 00..0b, time = time_start + 5, nonce 0x12345678.
TEST(neb_header_matches_oracle) {
  Job job;
  CHECK(first_job(job));
  CHECK_EQ(job.id, std::string("6ed9"));
  CHECK_EQ(job.branch.size(), size_t(2));
  CHECK_EQ(job.tx_count, 4u);
  En2 en2;
  for (int i = 0; i < kExtranonce2; ++i) en2[i] = uint8_t(i);
  auto br = body_root(job, en2);
  CHECK_EQ(hexs(br.data(), 32), std::string("a0479cb0aa44aa1cef8531e61c7bfb23c3bfd47d93946269d4a9b12228f1e577"));
  auto h = header(job, br, job.time_start + 5, 0x12345678u);
  CHECK_EQ(hexs(h.data(), 80),
           std::string("01000000efe667742ee008fdf0c4cacc6358a074ec0464a8ade2d0e7d56f16dd88b63ac8a0479cb0aa44aa1cef8531e61c7bfb23"
                       "c3bfd47d93946269d4a9b12228f1e57788570e6be2f789ba78563412"));
  auto key = blake3::hash(h.data(), 80);
  CHECK_EQ(hexs(key.data(), 32), std::string("5e0692442cd88998cf0ffa263adb38ad425604e28ff6f4e0af4d1619aaecb52d"));
}

TEST(neb_parse_job_rejects_malformed) {
  Job job;
  CHECK(first_job(job));
  auto lines = session_lines();
  nlohmann::json j;
  for (auto& l : lines)
    if (l.find("mining.notify") != std::string::npos) {
      j = nlohmann::json::parse(l)["params"][0];
      break;
    }
  auto bad = j;
  bad.erase("parent");
  CHECK(!parse_job(bad, job));
  bad = j;
  bad["parent"] = "abcd";  // not 32 bytes
  CHECK(!parse_job(bad, job));
  bad = j;
  bad["branch"] = nlohmann::json::array({"zz"});
  CHECK(!parse_job(bad, job));
}

TEST(neb_work_rolls_extranonce_then_time) {
  Job job;
  job.time_start = 1000;
  job.time_window = 3;
  Roller r(job, 0xABCDEF0123456789ull);
  std::set<std::pair<std::string, uint32_t>> seen;
  En2 en2;
  uint32_t t = 0, first_t = 0;
  bool ok = r.next(en2, first_t);
  CHECK(ok);
  CHECK_EQ(first_t, 1000u);
  seen.insert({hexs(en2.data(), 12), first_t});
  for (uint32_t i = 1; i < Roller::kRollsPerTime + 10; ++i) {
    CHECK(r.next(en2, t));
    if (i < Roller::kRollsPerTime) CHECK_EQ(t, 1000u);  // extranonce2 changes first
    CHECK(seen.insert({hexs(en2.data(), 12), t}).second);
  }
  CHECK_EQ(t, 1001u);
  // exhausting the window: 4 seconds x kRollsPerTime
  size_t n = seen.size();
  while (r.next(en2, t)) {
    CHECK(t >= 1000u && t <= 1003u);
    ++n;
  }
  CHECK_EQ(n, size_t(4) * Roller::kRollsPerTime);
}

TEST(neb_engine_never_mixes_tables) {
  Job a, b;
  a.weights_hash[0] = 1;
  b.weights_hash[0] = 2;
  TableSwitch sw;
  CHECK(sw.needs(a));  // nothing built yet
  sw.built_for(a);
  CHECK(!sw.needs(a));
  CHECK(sw.needs(b));  // a job for another model must rebuild first
  sw.built_for(b);
  CHECK(!sw.needs(b));
  CHECK(sw.needs(a));
  Job c = b;
  c.slot = 1;  // the same weights on the other slot's dataset (review fix M1)
  CHECK(sw.needs(c));
  sw.invalidate();  // a failed build
  CHECK(sw.needs(b));
}

// Review fix I5: every GPU of a rig shares one table per (model, slot), built once.
TEST(neb_table_cache_builds_once) {
  auto rec = synthetic_dataset(64);
  DatasetView ds{rec.data(), 64};
  Model m;
  uint8_t seed[32] = {3};
  init_model(seed, m);
  H32 key{};
  key[0] = 7;
  const uint64_t before = table_builds();
  auto t1 = shared_table(m, ds, key, 0);
  auto t2 = shared_table(m, ds, key, 0);
  CHECK(t1 && t1 == t2);
  CHECK_EQ(table_builds() - before, uint64_t(1));
  auto t3 = shared_table(m, ds, key, 1);  // another slot: another table
  CHECK(t3 && t3 != t1);
  CHECK_EQ(table_builds() - before, uint64_t(2));
}

// 0.5.0c review fix: the v3 rows hold 16-bit sample indices and 27-bit block offsets; larger tables use another layout.
TEST(neb_v3_size_limits) {
  CHECK(v3_fits(13404, 10u << 20));
  CHECK(v3_fits(65536, (1u << 27) - 1));
  CHECK(!v3_fits(65537, 1u << 20));
  CHECK(!v3_fits(1000, size_t(1) << 27));
}
