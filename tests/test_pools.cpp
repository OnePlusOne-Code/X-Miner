// Pool message parsing that needs no network: Epic Cash jobs and targets, Zano getWork results (a HeroMiners reply
// captured 2026-10-28), and the wallet/worker login join.
#include <cstring>
#include <string>

#include "core/config.hpp"
#include "pool/epic_pool.hpp"
#include "pool/zano_pool.hpp"
#include "test.hpp"

using namespace xm;

TEST(epic_target_division) {
  CHECK_EQ(kawpow::hash_to_hex(epic_target(1)), std::string(64, 'f'));
  CHECK_EQ(kawpow::hash_to_hex(epic_target(2)), "7" + std::string(63, 'f'));
  // (2^256 - 1) / 200000 = 0x000053e2d6238da3c21187e7c06e19b9...
  CHECK_EQ(kawpow::hash_to_hex(epic_target(200000)).substr(0, 16), std::string("000053e2d6238da3"));
}

TEST(epic_job_parse) {
  kawpow::Job j;
  CHECK(epic_parse_job(R"({"algorithm":"randomx","difficulty":[["cuckoo",3],["randomx",20000],["progpow",200000]],
                          "height":3774291,"job_id":194123,"pre_pow":"0006"})", j));
  CHECK_EQ(j.id, std::string("3774291:194123"));
  CHECK_EQ(j.height, 3774291);
  CHECK(j.difficulty == 200000.0);
  const auto k = kawpow::keccak256(reinterpret_cast<const uint8_t*>("\x00\x06"), 2);
  CHECK(std::memcmp(j.header.data(), k.data(), 32) == 0);
  CHECK(j.seed == kawpow::epoch_seed(3774291 / 30000));
  kawpow::Job z;
  CHECK(!epic_parse_job(R"({"difficulty":[["progpow",0]],"height":1,"job_id":0,"pre_pow":"00"})", z));
}

TEST(zano_work_parse) {
  kawpow::Job j;
  CHECK(zano_parse_work(R"(["0xa81d78c03c272d8be8a46763d5e5830c3dbe0f75679c56bba93564be2327780f",
      "0x3868abc5dcee23341dee7f75f1be7f90ca9904961fef9e0f102cedba1171408d",
      "0x000000044b82fa09b5a52cb98b405447c4a98187eebb22f008d5d64f9c394ae9","0x00000000003b327e"])", j));
  CHECK_EQ(j.height, 0x3b327e);
  CHECK_EQ(kawpow::hash_to_hex(j.header), std::string("a81d78c03c272d8be8a46763d5e5830c3dbe0f75679c56bba93564be2327780f"));
  CHECK_EQ(kawpow::hash_to_hex(j.target).substr(0, 16), std::string("000000044b82fa09"));
  CHECK(j.difficulty > 0.999999e9 && j.difficulty < 1.000001e9);  // HeroMiners difficulty 1e9
  kawpow::Job k;
  CHECK(!zano_parse_work(R"(["0xa81d78c03c272d8be8a46763d5e5830c3dbe0f75679c56bba93564be2327780f",
      "0x3868abc5dcee23341dee7f75f1be7f90ca9904961fef9e0f102cedba1171408d",
      "0x000000044b82fa09b5a52cb98b405447c4a98187eebb22f008d5d64f9c394ae9"])", k));
}

TEST(login_join) {
  CHECK_EQ(join_login("krxABC", "rig1"), std::string("krxABC.rig1"));
  CHECK_EQ(join_login("krxABC.rig2", "rig1"), std::string("krxABC.rig2"));
  CHECK_EQ(join_login("esWj@epicbox.epiccash.com", "rig1"), std::string("esWj@epicbox.epiccash.com+rig1"));
  CHECK_EQ(join_login("esWj@epicbox.epiccash.com+rig2", "rig1"), std::string("esWj@epicbox.epiccash.com+rig2"));
  CHECK_EQ(join_login("karlsen:qq", ""), std::string("karlsen:qq"));
  CHECK_EQ(join_login("me@mail.com", "rig1"), std::string("me@mail.com"));  // an e-mail login is left alone
}

// ---- NEB neb-pool/1 (captured 2miners session, tests/vectors/neb_2miners_session.txt) ----
#include <fstream>

#include "algo/neb/dataset.hpp"
#include "pool/neb_pool.hpp"

namespace {

struct NebHarness {
  struct Result {
    bool ok;
    std::string err, job;
    int tag;
  };
  std::vector<Result> results;
  uint32_t unix_t = 1796102100;  // before the fixture jobs' expiry (1796102319..379)
  double mono_t = 0;
  NebPool pool;
  NebHarness()
      : pool({{"neb.example", 1, false}}, "WALLET.rig", "x",
             [this](bool ok, const std::string& e, const std::string& j, int tag, double) {
               results.push_back({ok, e, j, tag});
             }) {
    pool.set_clock_for_test([this] { return unix_t; }, [this] { return mono_t; });
  }
  void feed_fixture(size_t max_lines = 1000) {
    std::ifstream f(std::string(XM_TEST_VECTORS) + "/neb_2miners_session.txt");
    std::string l;
    for (size_t i = 0; i < max_lines && std::getline(f, l); ++i) pool.handle_line_for_test(l);
  }
};

std::vector<std::string> neb_fixture_lines() {
  std::ifstream f(std::string(XM_TEST_VECTORS) + "/neb_2miners_session.txt");
  std::vector<std::string> v;
  std::string l;
  while (std::getline(f, l)) v.push_back(l);
  return v;
}

std::string notify_line(const std::string& id, bool clean, const std::string& wh = "") {
  auto m = nlohmann::json::parse(neb_fixture_lines()[4]);
  m["params"][0]["job_id"] = id;
  m["params"][0]["clean"] = clean;
  if (!wh.empty()) m["params"][0]["weights_hash"] = wh;
  return m.dump();
}

neb::Share neb_share(const std::string& job, uint8_t ticket_top) {
  neb::Share s;
  s.job_id = job;
  for (int i = 0; i < 12; ++i) s.en2[i] = uint8_t(i);
  s.time = 5;
  s.nonce = 7;
  s.ticket[31] = ticket_top;
  return s;
}

}  // namespace

TEST(neb_pool_parses_2miners_session) {
  NebHarness h;
  h.feed_fixture();
  CHECK_EQ(h.pool.dataset_hash(), std::string(neb::kMainnetDatasetHash));
  neb::Job j;
  uint64_t v = 0;
  CHECK(h.pool.job(j, v));
  CHECK_EQ(j.id, std::string("6edb"));
  CHECK_EQ(j.slot, 0);
  CHECK_EQ(j.extranonce1.size(), size_t(4));
  CHECK_EQ(int(j.extranonce1[2]), 0x1a);
  CHECK_EQ(int(j.pool_target[27]), 0xff);  // ff..ff 00000000: top 4 bytes zero
  CHECK_EQ(int(j.pool_target[28]), 0);
  neb::Model m;
  int slot = -1;
  CHECK(h.pool.model(j.weights_hash, m, slot));
  CHECK_EQ(slot, 0);
  CHECK(neb::weights_hash(m) == j.weights_hash);
}

TEST(neb_pool_rejects_bad_model) {
  NebHarness h;
  auto lines = neb_fixture_lines();
  auto bad = nlohmann::json::parse(lines[3]);
  std::string wh = bad["params"][1];
  wh[0] = wh[0] == '0' ? '1' : '0';
  bad["params"][1] = wh;
  for (size_t i = 0; i < 3; ++i) h.pool.handle_line_for_test(lines[i]);
  h.pool.handle_line_for_test(bad.dump());
  h.pool.handle_line_for_test(notify_line("x1", true, wh));
  neb::Job j;
  uint64_t v = 0;
  CHECK(!h.pool.job(j, v));  // the job names a model whose hash did not verify
}

TEST(neb_pool_set_target_applies_to_later_jobs) {
  NebHarness h;
  auto lines = neb_fixture_lines();
  for (size_t i = 0; i < 5; ++i) h.pool.handle_line_for_test(lines[i]);  // ..., set_target A, model, notify 6ed9
  h.pool.handle_line_for_test(R"({"id":null,"method":"mining.set_target",)"
                              R"("params":["00000000000000000000000000000000000000000000000000000000ffff0000"]})");
  neb::Job j;
  uint64_t v = 0;
  CHECK(h.pool.job(j, v));
  CHECK_EQ(int(j.pool_target[0]), 0xff);  // still target A
  h.pool.handle_line_for_test(notify_line("later", false));
  CHECK(h.pool.job(j, v));
  CHECK_EQ(j.id, std::string("later"));
  CHECK_EQ(int(j.pool_target[0]), 0);  // target B
  CHECK_EQ(int(j.pool_target[29]), 0xff);
}

TEST(neb_pool_clean_drops_old_jobs) {
  NebHarness h;
  h.feed_fixture(5);  // up to job 6ed9
  h.pool.handle_line_for_test(notify_line("fresh", true));
  h.pool.submit(neb_share("6ed9", 1), 3);
  h.pool.pump_for_test();
  CHECK(h.pool.take_outbox_for_test().empty());
  CHECK_EQ(h.results.size(), size_t(1));
  CHECK(!h.results[0].ok);
  CHECK(h.results[0].err.find("expired") != std::string::npos);
}

TEST(neb_pool_expired_job_not_served) {
  NebHarness h;
  h.feed_fixture();
  h.unix_t += 301;  // the pool gives each job 300 s (expiry - time_start) from its arrival
  neb::Job j;
  uint64_t v = 0;
  CHECK(!h.pool.job(j, v));
  h.pool.submit(neb_share("6edb", 1), 0);
  h.pool.pump_for_test();
  CHECK(h.pool.take_outbox_for_test().empty());
  CHECK_EQ(h.results.size(), size_t(1));
  CHECK(!h.results[0].ok);
}

TEST(neb_pool_submit_format) {
  NebHarness h;
  h.feed_fixture();
  h.pool.take_outbox_for_test();
  h.pool.submit(neb_share("6edb", 1), 4);
  h.pool.pump_for_test();
  auto out = h.pool.take_outbox_for_test();
  CHECK_EQ(out.size(), size_t(1));
  auto m = nlohmann::json::parse(out.empty() ? "{}" : out[0]);
  CHECK_EQ(m.value("method", ""), std::string("mining.submit"));
  CHECK_EQ(m["params"].dump(), std::string(R"(["WALLET.rig","6edb","000102030405060708090a0b",5,7])"));
  const int id = m.value("id", 0);
  h.pool.handle_line_for_test(nlohmann::json({{"id", id}, {"result", true}, {"error", nullptr}}).dump());
  CHECK_EQ(h.results.size(), size_t(1));
  CHECK(!h.results.empty() && h.results[0].ok && h.results[0].tag == 4 && h.results[0].job == "6edb");
}

TEST(neb_pool_error_codes) {
  CHECK(neb_error_text(21).find("expired") != std::string::npos);
  CHECK(neb_error_text(22).find("duplicate") != std::string::npos);
  CHECK(neb_error_text(23).find("target") != std::string::npos);
  CHECK(neb_error_text(24).find("login") != std::string::npos);
  CHECK(neb_error_text(26).find("time") != std::string::npos);
  CHECK(neb_error_text(27).find("extranonce2") != std::string::npos);
  NebHarness h;
  h.feed_fixture();
  h.pool.take_outbox_for_test();
  h.pool.submit(neb_share("6edb", 1), 0);
  h.pool.pump_for_test();
  auto out = h.pool.take_outbox_for_test();
  const int id = nlohmann::json::parse(out.empty() ? "{}" : out[0]).value("id", 0);
  h.pool.handle_line_for_test(nlohmann::json({{"id", id}, {"result", false}, {"error", {21, "job not found"}}}).dump());
  CHECK_EQ(h.results.size(), size_t(1));
  CHECK(!h.results.empty() && !h.results[0].ok && h.results[0].err.find("expired") != std::string::npos);
}

TEST(neb_pool_rate_limits_submits) {
  NebHarness h;
  h.feed_fixture();
  h.pool.take_outbox_for_test();
  for (int i = 0; i < 100; ++i) h.pool.submit(neb_share("6edb", uint8_t(200 - i)), i);  // later = lower ticket
  h.pool.pump_for_test();
  auto out = h.pool.take_outbox_for_test();
  CHECK_EQ(out.size(), size_t(40));  // the burst
  CHECK_EQ(h.pool.dropped(), uint64_t(20));  // 60 left, at most 40 wait
  h.mono_t = 1.0;
  h.pool.pump_for_test();
  CHECK_EQ(h.pool.take_outbox_for_test().size(), size_t(8));  // 8 per second
}

TEST(neb_pool_dataset_mismatch_gives_no_work) {
  NebPool::set_expected_dataset(std::string(64, '0'));
  NebHarness h;
  h.feed_fixture();
  neb::Job j;
  uint64_t v = 0;
  CHECK(!h.pool.job(j, v));
  NebPool::set_expected_dataset(neb::kMainnetDatasetHash);
  NebHarness ok;
  ok.feed_fixture();
  CHECK(ok.pool.job(j, v));
  CHECK(j.model != nullptr);
  NebPool::set_expected_dataset("");
}

// The dev fee on NEB: a second NebPool (the fee window's) first asks the user's session to authorize the fee login
// (spec/pool.md section 4), and falls back to its own connection when that login is refused.
TEST(neb_fee_uses_user_session) {
  NebHarness user;
  user.feed_fixture();
  user.pool.take_outbox_for_test();
  std::vector<std::pair<bool, std::string>> fee_results;
  NebPool fee({{"neb.fee.example", 1, false}}, "FEEWALLET.xminer-fee", "x",
              [&](bool ok, const std::string&, const std::string& j, int, double) { fee_results.push_back({ok, j}); });
  fee.start();
  auto out = user.pool.take_outbox_for_test();
  CHECK_EQ(out.size(), size_t(1));
  auto auth = nlohmann::json::parse(out.empty() ? "{}" : out[0]);
  CHECK_EQ(auth.value("method", ""), std::string("mining.authorize"));
  CHECK_EQ(auth["params"][0].get<std::string>(), std::string("FEEWALLET.xminer-fee"));
  neb::Job j;
  uint64_t v = 0;
  CHECK(!fee.job(j, v));  // not attached until the pool answers
  user.pool.handle_line_for_test(nlohmann::json({{"id", auth.value("id", 0)}, {"result", true}, {"error", nullptr}}).dump());
  CHECK(fee.attached());
  CHECK(fee.job(j, v));
  CHECK_EQ(j.id, std::string("6edb"));
  fee.submit(neb_share("6edb", 1), 9);
  user.pool.submit(neb_share("6edb", 2), 1);
  user.pool.pump_for_test();
  out = user.pool.take_outbox_for_test();
  CHECK_EQ(out.size(), size_t(2));
  int fee_id = 0;
  for (auto& l : out) {
    auto m = nlohmann::json::parse(l);
    const std::string login = m["params"][0];
    CHECK(login == "FEEWALLET.xminer-fee" || login == "WALLET.rig");
    if (login == "FEEWALLET.xminer-fee") fee_id = m.value("id", 0);
  }
  user.pool.handle_line_for_test(nlohmann::json({{"id", fee_id}, {"result", true}, {"error", nullptr}}).dump());
  CHECK_EQ(fee_results.size(), size_t(1));
  CHECK(user.results.empty());  // the fee share's answer went to the fee pool, not the user's
  fee.stop();
}

TEST(neb_fee_falls_back_on_error_24) {
  NebHarness user;
  user.feed_fixture();
  user.pool.take_outbox_for_test();
  NebPool fee({{"127.0.0.1", 9, false}}, "FEEWALLET.xminer-fee", "x", [](bool, const std::string&, const std::string&, int, double) {});
  fee.start();
  auto out = user.pool.take_outbox_for_test();
  const int id = nlohmann::json::parse(out.empty() ? "{}" : out[0]).value("id", 0);
  user.pool.handle_line_for_test(
      nlohmann::json({{"id", id}, {"result", false}, {"error", {24, "login refused"}}}).dump());
  CHECK(!fee.attached());
  CHECK(fee.own_connection());  // its own connection to the fee endpoint
  fee.stop();
}

// Review fix I1: a fee window's pool can be destroyed while the user's session still waits for the answer to one of its
// shares; the answer must still reach the fee callback (which outlives the window), never the destroyed pool.
TEST(neb_fee_result_after_fee_pool_gone) {
  NebHarness user;
  user.feed_fixture();
  user.pool.take_outbox_for_test();
  int fee_answers = 0;
  {
    NebPool fee({{"neb.fee.example", 1, false}}, "FEEWALLET.xminer-fee", "x",
                [&](bool ok, const std::string&, const std::string&, int, double) { fee_answers += ok; });
    fee.start();
    auto out = user.pool.take_outbox_for_test();
    const int aid = nlohmann::json::parse(out.empty() ? "{}" : out[0]).value("id", 0);
    user.pool.handle_line_for_test(nlohmann::json({{"id", aid}, {"result", true}, {"error", nullptr}}).dump());
    fee.submit(neb_share("6edb", 1), 9);
    user.pool.pump_for_test();
    fee.stop();
  }  // the fee window ends: its pool is gone
  auto out = user.pool.take_outbox_for_test();
  CHECK_EQ(out.size(), size_t(1));
  const int sid = nlohmann::json::parse(out.empty() ? "{}" : out[0]).value("id", 0);
  user.pool.handle_line_for_test(nlohmann::json({{"id", sid}, {"result", true}, {"error", nullptr}}).dump());
  CHECK_EQ(fee_answers, 1);
  CHECK(user.results.empty());
}

// Review fix I3: job lifetimes are measured from when the job arrived, so a rig clock that runs fast or slow still mines.
TEST(neb_pool_job_lifetime_uses_local_receipt) {
  NebHarness h;
  h.unix_t = 1796102100 + 3600;  // the rig's clock is an hour fast
  h.feed_fixture();
  neb::Job j;
  uint64_t v = 0;
  CHECK(h.pool.job(j, v));
  h.unix_t += 301;  // the pool's 300 s lifetime is over
  CHECK(!h.pool.job(j, v));
}

// Review fix M1: both slots may carry the same weights (e.g. at genesis); each slot's job is still served.
TEST(neb_pool_same_weights_in_both_slots) {
  NebHarness h;
  auto lines = neb_fixture_lines();
  for (size_t i = 0; i < 4; ++i) h.pool.handle_line_for_test(lines[i]);  // subscribe, authorize, target, model slot 0
  auto m1 = nlohmann::json::parse(lines[3]);
  m1["params"][0] = 1;  // the same weights for slot 1
  h.pool.handle_line_for_test(m1.dump());
  auto n0 = nlohmann::json::parse(notify_line("s0", true));
  h.pool.handle_line_for_test(n0.dump());
  neb::Job j;
  uint64_t v = 0;
  CHECK(h.pool.job(j, v));
  CHECK_EQ(j.slot, 0);
  auto n1 = n0;
  n1["params"][0]["job_id"] = "s1";
  n1["params"][0]["slot"] = 1;
  h.pool.handle_line_for_test(n1.dump());
  CHECK(h.pool.job(j, v));
  CHECK_EQ(j.slot, 1);
}

// 0.6.0c Monero (RandomX) pools: XMRig-style JSON-RPC. Targets, job fields, login / submit lines, results.
#include <array>
#include <vector>

#include "pool/monero_pool.hpp"

namespace {
const std::string kSeed64 = "8b8d1f6b5c2d4a3e9f0718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d";
std::string rx_job_json(const std::string& id, const std::string& extra = "") {
  return R"({"blob":")" + std::string(152, '1') + R"(","job_id":")" + id +
         R"(","target":"f3220000","seed_hash":")" + kSeed64 + R"(","height":3300000)" + extra + "}";
}
bool has(const std::string& s, const std::string& sub) { return s.find(sub) != std::string::npos; }
struct RxResults {
  bool ok = false;
  std::string err, job;
  int tag = -1, calls = 0;
  double work = 0;
};
MoneroPool make_rx_pool(RxResults& r) {
  return MoneroPool({PoolEndpoint{"pool.invalid", 1, false}}, "W.rig", "x",
                    [&r](bool ok, const std::string& e, const std::string& j, int tag, double work) {
                      r.ok = ok, r.err = e, r.job = j, r.tag = tag, r.work = work, ++r.calls;
                    });
}
}  // namespace

TEST(rx_target_compact) {
  CHECK_EQ(rx::target_from_hex("f3220000"), 0xFFFFFFFFFFFFFFFFull / (0xFFFFFFFFull / 0x22f3ull));
}
TEST(rx_target_8byte) { CHECK_EQ(rx::target_from_hex("0000000000ffffff"), 0xffffff0000000000ull); }
TEST(rx_target_bad) {
  CHECK_EQ(rx::target_from_hex("abc"), 0ull);
  CHECK_EQ(rx::target_from_hex("zz220000"), 0ull);
  CHECK_EQ(rx::target_from_hex("00000000"), 0ull);
}
TEST(rx_meets_le_top8) {
  std::array<uint8_t, 32> h{};
  h[31] = 0x01;
  CHECK(rx::meets(h, 0x0200000000000000ull));
  CHECK(!rx::meets(h, 0x0100000000000000ull));
}
TEST(rx_parse_job_fields) {
  rx::Job job;
  CHECK(rx_parse_job(rx_job_json("abc", R"(,"algo":"rx/0")"), job));
  CHECK_EQ(job.blob.size(), size_t(76));
  CHECK_EQ(job.id, std::string("abc"));
  CHECK_EQ(job.height, uint64_t(3300000));
  CHECK_EQ(job.target, rx::target_from_hex("f3220000"));
  CHECK_EQ(int(job.seed[0]), 0x8b);
  CHECK_EQ(int(job.seed[31]), 0x6d);
}
TEST(rx_parse_job_rejects_missing_seed) {
  rx::Job job;
  CHECK(!rx_parse_job(R"({"blob":")" + std::string(152, '1') + R"(","job_id":"a","target":"f3220000"})", job));
}
TEST(rx_parse_job_rejects_other_algo) {
  rx::Job job;
  CHECK(!rx_parse_job(rx_job_json("a", R"(,"algo":"rx/wow")"), job));
}
TEST(rx_parse_job_rejects_short_blob) {
  rx::Job job;
  CHECK(!rx_parse_job(R"({"blob":")" + std::string(84, '1') + R"(","job_id":"a","target":"f3220000","seed_hash":")" +
                          kSeed64 + R"("})",
                      job));
}
TEST(monero_pool_login_line) {
  RxResults r;
  auto pool = make_rx_pool(r);
  const std::string line = pool.login_line();
  CHECK(has(line, "\"algo\":[\"rx/0\"]"));
  CHECK(has(line, "\"method\":\"login\""));
  CHECK(has(line, "\"login\":\"W.rig\""));
  CHECK(has(line, "\"agent\":\"X-Miner/"));
}
TEST(monero_pool_login_result_gives_job) {
  RxResults r;
  auto pool = make_rx_pool(r);
  pool.handle_line_for_test(R"({"id":1,"jsonrpc":"2.0","error":null,"result":{"id":"s1","job":)" + rx_job_json("abc") +
                            R"(,"status":"OK","extensions":["keepalive"]}})");
  rx::Job j;
  uint64_t v = 0;
  CHECK(pool.job(j, v));
  CHECK_EQ(j.id, std::string("abc"));
}
TEST(monero_pool_submit_format) {
  RxResults r;
  auto pool = make_rx_pool(r);
  pool.handle_line_for_test(R"({"id":1,"result":{"id":"s1","job":)" + rx_job_json("abc") + R"(,"status":"OK"}})");
  rx::Share s;
  s.job_id = "abc";
  s.nonce = 0x12345678;
  s.hash[0] = 0xab;
  pool.submit(s, 7);
  auto out = pool.take_outbox_for_test();
  CHECK_EQ(out.size(), size_t(1));
  if (out.empty()) return;
  CHECK(has(out[0], "\"nonce\":\"78563412\""));
  CHECK(has(out[0], "\"id\":\"s1\""));
  CHECK(has(out[0], "\"job_id\":\"abc\""));
  CHECK(has(out[0], "\"result\":\"ab" + std::string(62, '0') + "\""));
  CHECK(has(out[0], "\"method\":\"submit\""));
}
TEST(monero_pool_job_notify_replaces) {
  RxResults r;
  auto pool = make_rx_pool(r);
  pool.handle_line_for_test(R"({"id":1,"result":{"id":"s1","job":)" + rx_job_json("abc") + R"(,"status":"OK"}})");
  rx::Job j;
  uint64_t v1 = 0, v2 = 0;
  CHECK(pool.job(j, v1));
  pool.handle_line_for_test(R"({"jsonrpc":"2.0","method":"job","params":)" + rx_job_json("def") + "}");
  CHECK(pool.job(j, v2));
  CHECK_EQ(j.id, std::string("def"));
  CHECK(v2 > v1);
}
TEST(monero_pool_seedless_job_not_taken) {
  RxResults r;
  auto pool = make_rx_pool(r);
  pool.handle_line_for_test(R"({"id":1,"result":{"id":"s1","job":)" + rx_job_json("abc") + R"(,"status":"OK"}})");
  pool.handle_line_for_test(R"({"jsonrpc":"2.0","method":"job","params":{"blob":")" + std::string(152, '1') +
                            R"(","job_id":"nos","target":"f3220000"}})");
  rx::Job j;
  uint64_t v = 0;
  CHECK(pool.job(j, v));
  CHECK_EQ(j.id, std::string("abc"));
}
TEST(monero_pool_accept_credits_work) {
  RxResults r;
  auto pool = make_rx_pool(r);
  pool.handle_line_for_test(R"({"id":1,"result":{"id":"s1","job":)" + rx_job_json("abc") + R"(,"status":"OK"}})");
  rx::Share s;
  s.job_id = "abc";
  pool.submit(s, 3);
  auto out = pool.take_outbox_for_test();
  CHECK_EQ(out.size(), size_t(1));
  if (out.empty()) return;
  const int id = nlohmann::json::parse(out[0])["id"].get<int>();
  pool.handle_line_for_test(R"({"id":)" + std::to_string(id) + R"(,"jsonrpc":"2.0","error":null,"result":{"status":"OK"}})");
  CHECK(r.ok);
  CHECK_EQ(r.tag, 3);
  CHECK_NEAR(r.work, 18446744073709551615.0 / double(rx::target_from_hex("f3220000")), 1.0);
}
TEST(monero_pool_reject_reported) {
  RxResults r;
  auto pool = make_rx_pool(r);
  pool.handle_line_for_test(R"({"id":1,"result":{"id":"s1","job":)" + rx_job_json("abc") + R"(,"status":"OK"}})");
  rx::Share s;
  s.job_id = "abc";
  pool.submit(s, 1);
  auto out = pool.take_outbox_for_test();
  if (out.empty()) {
    CHECK(false);
    return;
  }
  const int id = nlohmann::json::parse(out[0])["id"].get<int>();
  pool.handle_line_for_test(R"({"id":)" + std::to_string(id) +
                            R"(,"jsonrpc":"2.0","error":{"code":-1,"message":"Low difficulty share"}})");
  CHECK(!r.ok);
  CHECK_EQ(r.err, std::string("Low difficulty share"));
}
TEST(monero_pool_nicehash_extension_marks_jobs) {
  RxResults r;
  auto pool = make_rx_pool(r);
  pool.handle_line_for_test(R"({"id":1,"result":{"id":"s1","job":)" + rx_job_json("abc") +
                            R"(,"status":"OK","extensions":["keepalive","nicehash"]}})");
  rx::Job j;
  uint64_t v = 0;
  CHECK(pool.job(j, v));
  CHECK(j.nicehash);
  RxResults r2;
  auto plain = make_rx_pool(r2);
  plain.handle_line_for_test(R"({"id":1,"result":{"id":"s1","job":)" + rx_job_json("abc") + R"(,"status":"OK"}})");
  CHECK(plain.job(j, v));
  CHECK(!j.nicehash);
}
// Kryptex answers "keepalived" without advertising the extension: send it anyway after 60 s of silence, so the
// 3-minute watchdog does not drop a healthy link between Monero blocks.
TEST(monero_pool_keepalive_without_extension) {
  RxResults r;
  auto pool = make_rx_pool(r);
  pool.handle_line_for_test(R"({"id":1,"result":{"id":"s1","job":)" + rx_job_json("abc") + R"(,"status":"OK"}})");
  CHECK(pool.idle_line(30).empty());
  const std::string ka = pool.idle_line(61);
  CHECK(has(ka, "\"method\":\"keepalived\""));
  CHECK(has(ka, "\"id\":\"s1\""));
  CHECK_EQ(pool.idle_limit_s(), 180);
}
TEST(monero_pool_keepalive_reply_is_not_a_share) {
  RxResults r;
  auto pool = make_rx_pool(r);
  pool.handle_line_for_test(R"({"id":1,"result":{"id":"s1","job":)" + rx_job_json("abc") + R"(,"status":"OK"}})");
  const int id = nlohmann::json::parse(pool.idle_line(61))["id"].get<int>();
  pool.handle_line_for_test(R"({"id":)" + std::to_string(id) + R"(,"result":{"status":"KEEPALIVED"},"error":null})");
  CHECK_EQ(r.calls, 0);
  CHECK(!pool.idle_line(61).empty());
}
TEST(monero_pool_keepalive_error_disables_it) {
  RxResults r;
  auto pool = make_rx_pool(r);
  pool.handle_line_for_test(R"({"id":1,"result":{"id":"s1","job":)" + rx_job_json("abc") + R"(,"status":"OK"}})");
  const int id = nlohmann::json::parse(pool.idle_line(61))["id"].get<int>();
  pool.handle_line_for_test(R"({"id":)" + std::to_string(id) +
                            R"(,"error":{"code":-1,"message":"Unknown method"}})");
  CHECK_EQ(r.calls, 0);
  CHECK(pool.idle_line(61).empty());
  CHECK_EQ(pool.idle_limit_s(), 600);  // no keepalive answers: allow long gaps between Monero blocks
}
