#include <optional>
#include <string>
#include <vector>

#include "algo/registry.hpp"
#include "core/config.hpp"
#include "core/devfee.hpp"
#include "core/run_plan.hpp"
#include "core/stats.hpp"
#include "gpu/kernels.hpp"
#include "test.hpp"

using namespace xm;

TEST(fee_is_one_percent_of_mining_time) {
  FeeSchedule f(1.0);
  CHECK_NEAR(f.window_seconds(), 60.0, 1e-9);
  // Tick in uneven steps for 10 full cycles.
  double t = 0;
  int i = 0;
  while (t < 10 * kCycleSeconds) {
    double dt = (i++ % 7) * 0.37 + 0.05;
    if (t + dt > 10 * kCycleSeconds) dt = 10 * kCycleSeconds - t;
    f.advance(dt);
    t += dt;
  }
  CHECK_NEAR(f.fee_seconds_total(), 600.0, 1e-6);
  CHECK_NEAR(f.mining_seconds_total(), 10 * kCycleSeconds, 1e-6);
}

TEST(fee_window_comes_at_end_of_cycle) {
  FeeSchedule f(1.0);
  CHECK(!f.advance(1000));
  CHECK_NEAR(f.seconds_to_window(), 4940.0, 1e-9);
  CHECK(!f.advance(4939.9));
  CHECK(f.advance(0.2));          // inside the 60-second window
  CHECK(f.advance(59.0));
  CHECK(!f.advance(1.0));         // cycle wrapped: back to the user
}

TEST(zero_fee_never_windows) {
  FeeSchedule f(0.0);
  for (int i = 0; i < 10000; ++i) CHECK(!f.advance(1.0));
  CHECK_NEAR(f.fee_seconds_total(), 0.0, 1e-12);
}

TEST(fee_targets_listed) {
  CHECK(fee_target("pearlhash") != nullptr);
  CHECK(fee_target("noid") != nullptr);
  CHECK(fee_target("tape") != nullptr && fee_target("tape")->wallet[0] != 0);
  CHECK_NEAR(fee_target("blake2b")->percent, 0.0, 0.0);
  CHECK(fee_target("nope") == nullptr);
  CHECK(std::string(fee_target("pearlhash")->password) == "x");
  CHECK(std::string(fee_target("evrprogpow")->password) == "c=LTC" && fee_target("evrprogpow")->wallet[0] != 0);
  CHECK(std::string(fee_target("meowpow")->password) == "c=LTC" && fee_target("meowpow")->wallet[0] != 0);
}

TEST(pool_list_parsing) {
  std::vector<PoolEndpoint> p;
  CHECK(!parse_pool_list("prl-us.kryptex.network:7048!stratum+ssl://prl.kryptex.network:8048", p));
  CHECK_EQ(p.size(), size_t(2));
  CHECK_EQ(p[0].host, std::string("prl-us.kryptex.network"));
  CHECK_EQ(p[0].port, 7048);
  CHECK(!p[0].tls);
  CHECK(p[1].tls);
  CHECK_EQ(p[1].port, 8048);
  std::vector<PoolEndpoint> bad;
  CHECK(parse_pool_list("nohost", bad).has_value());
  CHECK(parse_pool_list("a:99999", bad).has_value());
}

TEST(cli_srbminer_style_flags) {
  const char* argv[] = {"x-miner", "--algorithm", "pearlhash", "--pool", "a.b:1!c.d:2", "--wallet", "krxABC",
                        "--worker", "rig1", "--gpu-id", "0,2", "--api-port", "4000", "--no-color"};
  Config c;
  auto err = parse_args(14, const_cast<char**>(argv), c);
  CHECK(!err);
  CHECK_EQ(c.algorithm, std::string("pearlhash"));
  CHECK_EQ(c.pools.size(), size_t(2));
  CHECK_EQ(c.login(), std::string("krxABC.rig1"));
  CHECK_EQ(c.gpu_ids.size(), size_t(2));
  CHECK_EQ(c.gpu_ids[1], 2);
  CHECK_EQ(c.api_port, 4000);
  CHECK(!c.color);
  const char* bad[] = {"x-miner", "--frobnicate"};
  Config c2;
  CHECK(parse_args(2, const_cast<char**>(bad), c2).has_value());
}

// 0.6.0 swap mode: the second pool (Pearl) has its own pool, wallet and password; its worker defaults to --worker.
TEST(cli_second_pool_flags) {
  const char* argv[] = {"x-miner", "-a", "neb+pearl", "--pool", "n.example:1", "--wallet", "nebW", "--worker", "rig1",
                        "--pool2", "p.example:2", "--wallet2", "krxP", "--password2", "x2"};
  Config c;
  CHECK(!parse_args(15, const_cast<char**>(argv), c));
  CHECK(find_algorithm(c.algorithm) && std::string(find_algorithm(c.algorithm)->name) == "nebhash+pearlhash");
  CHECK_EQ(c.pools2.size(), size_t(1));
  CHECK_EQ(c.pools2[0].port, 2);
  CHECK_EQ(c.login2(), std::string("krxP.rig1"));
  CHECK_EQ(c.password2, std::string("x2"));
  c.worker2 = "rig2";
  CHECK_EQ(c.login2(), std::string("krxP.rig2"));
}

// 0.6.0 swap mode: rows of two algorithms keep separate totals (their rates do not add up); the first is the top level.
TEST(stats_groups_keep_separate_totals) {
  Stats st(2);
  st.set_group(0, 0, "nebhash", 0);
  st.set_group(1, 1, "pearlhash", 0);
  st.add_hashes(0, 4e8, 1.0);
  st.add_hashes(1, 1e14, 1.0);
  st.share(0, true, false, false, 2.0);
  st.share(1, true, false, false, 5.0);
  st.share(1, false, true, false);
  st.sensors(0, 150, 60, 50, 2000);
  st.sensors(1, 0, 60, 50, 2000);
  Snapshot s = st.snapshot();
  CHECK_EQ(s.groups.size(), size_t(2));
  CHECK_EQ(s.groups[1].name, std::string("pearlhash"));
  CHECK(s.groups[0].hr_1m > 3e8 && s.groups[0].hr_1m < 5e8);
  CHECK(s.groups[1].hr_1m > 9e13);
  CHECK(s.hr_1m == s.groups[0].hr_1m);
  CHECK_EQ(s.groups[1].accepted, uint64_t(1));
  CHECK_EQ(s.groups[1].stale, uint64_t(1));
  CHECK_EQ(s.accepted, uint64_t(1));
  CHECK(s.groups[0].eff_total > 0 && s.groups[1].eff_total > s.groups[0].eff_total);
  CHECK(s.groups[0].power_w == 150 && s.groups[1].power_w == 0);
  CHECK_EQ(s.devices[1].unit, 0);
  CHECK_EQ(s.devices[1].group, 1);
}

TEST(login_keeps_existing_worker) {
  Config c;
  c.wallet = "krxABC.XSF1";
  c.worker = "other";
  CHECK_EQ(c.login(), std::string("krxABC.XSF1"));
}

TEST(algorithm_aliases) {
  CHECK(find_algorithm("PearlHash") && std::string(find_algorithm("PearlHash")->name) == "pearlhash");
  CHECK(find_algorithm("parano1d") && std::string(find_algorithm("parano1d")->name) == "noid");
  CHECK(find_algorithm("RVN") && std::string(find_algorithm("RVN")->name) == "kawpow");
  CHECK(find_algorithm("ETHW") && std::string(find_algorithm("ETHW")->name) == "ethash");
  CHECK(find_algorithm("xna") && std::string(find_algorithm("xna")->name) == "neurai");
  CHECK(find_algorithm("NEXA") && std::string(find_algorithm("NEXA")->name) == "nexapow");
  CHECK(find_algorithm("nosuchalgo") == nullptr);
}

TEST(hashrate_formatting) {
  CHECK_EQ(format_hashrate(100.43e12), std::string("100.43 TH/s"));
  CHECK_EQ(format_hashrate(25.06e6), std::string("25.06 MH/s"));
  CHECK_EQ(format_hashrate(950), std::string("950.00 H/s"));
  set_hashrate_unit("g");  // Cuckaroo29: graphs per second
  CHECK_EQ(format_hashrate(8.9), std::string("8.90 g/s"));
  set_hashrate_unit("H");
  CHECK_EQ(format_duration(22320), std::string("6h 12m"));
}

TEST(hashrate_is_hashes_over_covered_time) {
  Stats st(1);
  for (int i = 0; i < 5; ++i) st.add_hashes(0, 2.0e12, 0.5);  // 4 TH/s in half-second reports
  auto snap = st.snapshot();
  CHECK_NEAR(snap.hr_now, 4.0e12, 1e3);
  CHECK_NEAR(snap.hr_1m, 4.0e12, 1e3);
}

#include "pool/pearl_pool.hpp"

TEST(pearl_pool_target_conversions) {
  // HeroMiners fixed diff 2^21 -> compact 0x1a07fff8 (spec 4.4), via difficulty and via target hex.
  CHECK_EQ(nbits_from_difficulty(2097152.0), 0x1a07fff8u);
  CHECK_EQ(nbits_from_target_hex("00000000000007fff80000000000000000000000000000000000000000000000"), 0x1a07fff8u);
  CHECK_EQ(nbits_from_difficulty(1.0), 0x1d00ffffu);
}

// gzip writer: CRC-32 check value, plus an optional dump (XM_GZIP_DUMP=dir) for decompression by an external tool.
#include <cstdlib>
#include <fstream>
#include "core/gzip.hpp"
TEST(gzip_crc32_and_framing) {
  const char* s = "123456789";
  CHECK_EQ(xm::crc32(reinterpret_cast<const uint8_t*>(s), 9), 0xCBF43926u);
  std::vector<uint8_t> data(200000);
  uint64_t x = 1;
  for (size_t i = 0; i < data.size(); ++i) {
    x = x * 6364136223846793005ull + 1442695040888963407ull;
    data[i] = i % 7 == 0 ? static_cast<uint8_t>(x >> 56) : static_cast<uint8_t>(((x >> 60) & 15) - 8);
  }
  auto gz = xm::gzip_compress(data.data(), data.size());
  CHECK(gz.size() > 18 && gz[0] == 0x1f && gz[1] == 0x8b && gz[2] == 8);
  CHECK(gz.size() < data.size() * 3 / 4);  // ~4.5 bits per byte for this mix
  if (const char* d = std::getenv("XM_GZIP_DUMP")) {
    std::ofstream(std::string(d) + "/raw.bin", std::ios::binary).write(reinterpret_cast<const char*>(data.data()), data.size());
    std::ofstream(std::string(d) + "/raw.bin.gz", std::ios::binary).write(reinterpret_cast<const char*>(gz.data()), gz.size());
  }
}

TEST(config_gpu_tuning_lists) {
  const char* argv[] = {"x-miner", "--gpu-plimit", "127,70%,-", "--gpu-cclock", "1500", "--gpu-intensity", "24,-,40"};
  xm::Config c;
  CHECK(!xm::parse_args(7, const_cast<char**>(argv), c));
  CHECK(c.tune_for(0).power_w && *c.tune_for(0).power_w == 127.0);
  CHECK(c.tune_for(1).power_pct && *c.tune_for(1).power_pct == 70.0);
  CHECK(!c.tune_for(2).power_w && !c.tune_for(2).power_pct);
  CHECK(c.tune_for(2).core_lock_mhz && *c.tune_for(2).core_lock_mhz == 1500);  // single value: every GPU
  CHECK_EQ(c.intensity_for(0), 24);
  CHECK_EQ(c.intensity_for(1), 0);
  CHECK_EQ(c.intensity_for(2), 40);
  const char* bad[] = {"x-miner", "--gpu-plimit", "5000"};
  xm::Config d;
  CHECK(xm::parse_args(3, const_cast<char**>(bad), d).has_value());
}

TEST(config_fan_and_thermal_pause) {
  const char* argv[] = {"x-miner", "--gpu-fan", "70,-", "--gpu-off-temperature", "85", "--gpu-resume-temperature", "-,70"};
  xm::Config c;
  CHECK(!xm::parse_args(7, const_cast<char**>(argv), c));
  CHECK(c.tune_for(0).fan_pct && *c.tune_for(0).fan_pct == 70);
  CHECK(!c.tune_for(1).fan_pct);
  CHECK_EQ(c.off_temp_for(1), 85);
  CHECK_EQ(c.resume_temp_for(0), 75);  // default: 10 below the off temperature
  CHECK_EQ(c.resume_temp_for(1), 70);
  xm::Config none;
  CHECK_EQ(none.off_temp_for(0), 0);
  const char* bad[] = {"x-miner", "--gpu-fan", "101"};
  xm::Config d;
  CHECK(xm::parse_args(3, const_cast<char**>(bad), d).has_value());
}

TEST(amd_chips_without_own_code_object_use_the_family_generic_one) {
  CHECK(gpu::amd_generic_arch("gfx1013") == "gfx10-1-generic");  // BC-250
  CHECK(gpu::amd_generic_arch("gfx1010") == "gfx10-1-generic");
  CHECK(gpu::amd_generic_arch("gfx1035") == "gfx10-3-generic");  // Radeon 680M
  CHECK(gpu::amd_generic_arch("gfx1103") == "gfx11-generic");    // Radeon 780M
  CHECK(gpu::amd_generic_arch("gfx1151") == "gfx11-generic");    // Strix Halo
  CHECK(gpu::amd_generic_arch("gfx1201") == "gfx12-generic");
  CHECK(gpu::amd_generic_arch("gfx1037").empty());
  CHECK(gpu::amd_generic_arch("gfx1250").empty());
  CHECK(gpu::amd_generic_arch("gfx906").empty());
  CHECK(gpu::amd_generic_arch("sm_86").empty());
  gpu::DeviceInfo apu{gpu::Vendor::Amd, 0, "APU", "gfx1103"};
  for (const char* name : {"pearlhash", "noid", "blake2b", "quantus"}) {
    const AlgorithmInfo* a = find_algorithm(name);
    CHECK(a != nullptr);
    if (a) CHECK(supports(*a, apu));
  }
}
// 0.6.0c CPU mining: run-mode rules (src/core/run_plan.hpp) and the --cpu-* / --disable-* flags.
namespace {
RunPlan plan_of(std::vector<const char*> args) {
  args.insert(args.begin(), "x-miner");
  Config c;
  auto e = parse_args(static_cast<int>(args.size()), const_cast<char**>(args.data()), c);
  CHECK(!e);
  const AlgorithmInfo* a = find_algorithm(c.algorithm);
  CHECK(a != nullptr);
  return a ? plan_run(c, *a) : RunPlan{};
}
std::optional<std::string> parse_of(std::vector<const char*> args, Config& c) {
  args.insert(args.begin(), "x-miner");
  return parse_args(static_cast<int>(args.size()), const_cast<char**>(args.data()), c);
}
}  // namespace

TEST(plan_run_cpu_algorithm_is_cpu_only) {
  auto p = plan_of({"-a", "randomx"});
  CHECK(p.cpu && !p.gpu && p.error.empty());
}
TEST(plan_run_alias_rx0) {
  CHECK(find_algorithm("rx/0") && std::string(find_algorithm("rx/0")->name) == "randomx");
  CHECK(find_algorithm("monero") && find_algorithm("monero")->cpu);
}
TEST(plan_run_gpu_algorithm_unchanged) {
  auto p = plan_of({"-a", "pearlhash"});
  CHECK(p.gpu && !p.cpu && p.warnings.empty() && p.error.empty());
}
TEST(plan_run_disable_cpu_on_cpu_algo) {
  CHECK_EQ(plan_of({"-a", "randomx", "--disable-cpu"}).error,
           std::string("randomx is a CPU algorithm and --disable-cpu is set: nothing to mine"));
}
TEST(plan_run_disable_gpu_on_gpu_algo) {
  CHECK_EQ(plan_of({"-a", "pearlhash", "--disable-gpu"}).error,
           std::string("pearlhash is a GPU algorithm and --disable-gpu is set: nothing to mine"));
}
TEST(plan_run_cpu_flags_ignored_warning) {
  auto p = plan_of({"-a", "pearlhash", "--cpu-threads", "4"});
  CHECK(p.gpu && !p.cpu);
  CHECK_EQ(p.warnings.size(), size_t(1));
  if (!p.warnings.empty())
    CHECK_EQ(p.warnings[0],
             std::string("--cpu-* options are only used with a CPU algorithm (-a randomx); ignored for pearlhash"));
}
TEST(cpu_flag_parsing) {
  Config c;
  CHECK(!parse_of({"-a", "randomx", "--cpu-threads", "6", "--cpu-priority", "3", "--cpu-affinity", "0-3",
                   "--cpu-huge-pages", "off"},
                  c));
  CHECK_EQ(c.cpu_threads, 6);
  CHECK_EQ(c.cpu_priority, 3);
  CHECK(c.cpu_affinity == std::vector<int>({0, 1, 2, 3}));
  CHECK(!c.cpu_huge_pages);
  CHECK(c.cpu_opts_given);
  Config d;
  CHECK(!parse_of({"-a", "randomx"}, d));
  CHECK_EQ(d.cpu_threads, 0);
  CHECK_EQ(d.cpu_priority, 0);
  CHECK(d.cpu_huge_pages && !d.cpu_opts_given && !d.disable_cpu && !d.disable_gpu);
}
TEST(cpu_flag_bad_values) {
  Config a, b, c, d;
  CHECK(parse_of({"--cpu-priority", "9"}, a).has_value());
  CHECK(parse_of({"--cpu-threads", "0"}, b).has_value());
  CHECK(parse_of({"--cpu-affinity", "3-1"}, c).has_value());
  CHECK(parse_of({"--cpu-huge-pages", "maybe"}, d).has_value());
}

// 0.6.0c: the CPU row is marked in the API, the randomx fee row, per-thread nonce slices, CPU routing.
#include "core/report.hpp"
#include "cpu/threads.hpp"

TEST(report_device_type) {
  Stats s(2);
  s.set_name(0, "RTX 3060", 3);
  s.set_name(1, "AMD Ryzen 7 9800X3D");
  s.set_type(1, "cpu");
  auto j = build_summary(s.snapshot(), RunState{});
  CHECK_EQ(j["x"]["devices"][0]["type"].get<std::string>(), std::string("gpu"));
  CHECK_EQ(j["x"]["devices"][1]["type"].get<std::string>(), std::string("cpu"));
}
TEST(fee_target_randomx) {
  auto* t = fee_target("randomx");
  CHECK(t != nullptr);
  if (!t) return;
  CHECK_EQ(std::string(t->pool), std::string("xmr-us.kryptex.network:7029"));
  CHECK_EQ(std::string(t->wallet), std::string("krxY9VNKGD"));
  CHECK_EQ(t->percent, 1.0);
}
TEST(cpu_nonce_slices) {
  CHECK_EQ(cpu::nonce_start(0, 4), 0u);
  CHECK_EQ(cpu::nonce_start(1, 4), 0x40000000u);
  CHECK_EQ(cpu::nonce_start(3, 4), 0xC0000000u);
  CHECK_EQ(cpu::nonce_start(0, 1), 0u);
  CHECK_EQ(cpu::nonce_slice(4), 0x40000000ull);
  CHECK_EQ(cpu::nonce_slice(1), 0x100000000ull);
}
TEST(cpu_mode_needs_no_gpu) {
  // Decided from Config + AlgorithmInfo only: main calls this before gpu::all_devices().
  Config c;
  c.algorithm = "rx/0";
  CHECK(route_for(c, *find_algorithm(c.algorithm)) == Route::Cpu);
  c.algorithm = "pearlhash";
  CHECK(route_for(c, *find_algorithm(c.algorithm)) == Route::Gpu);
  c.algorithm = "randomx";
  c.disable_cpu = true;
  CHECK(route_for(c, *find_algorithm(c.algorithm)) == Route::Error);
}
