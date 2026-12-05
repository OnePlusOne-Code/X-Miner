// CPU topology, the RandomX auto-thread rule, thread order and the affinity syntax.
#include <set>
#include <thread>
#include <vector>

#include "cpu/cpuinfo.hpp"
#include "cpu/threads.hpp"
#include "test.hpp"

using namespace xm;

TEST(cpu_info_consistent) {
  const auto& i = cpu::info();
  CHECK(i.logical == int(std::thread::hardware_concurrency()));
  std::set<int> seen;
  for (auto& c : i.cores)
    for (int l : c) CHECK(seen.insert(l).second);
  CHECK(int(seen.size()) == i.logical);
  CHECK(i.l3_bytes > 0);
  CHECK(!i.brand.empty());
}

TEST(rx_auto_threads_rule) {
  CHECK_EQ(cpu::rx_auto_threads(size_t(96) << 20, 16), 16);  // 9800X3D
  CHECK_EQ(cpu::rx_auto_threads(size_t(64) << 20, 24), 24);  // 5900X
  CHECK_EQ(cpu::rx_auto_threads(size_t(8) << 20, 8), 4);
  CHECK_EQ(cpu::rx_auto_threads(0, 8), 8);
}

TEST(spread_order_cores_first) {
  CHECK(cpu::spread_order({{0, 1}, {2, 3}, {4}}) == std::vector<int>({0, 2, 4, 1, 3}));
}

TEST(parse_affinity_forms) {
  CHECK(*cpu::parse_affinity("0,2,4-6") == std::vector<int>({0, 2, 4, 5, 6}));
  CHECK(*cpu::parse_affinity("0xA") == std::vector<int>({1, 3}));
  CHECK(!cpu::parse_affinity("3-1"));
  CHECK(!cpu::parse_affinity("x"));
  CHECK(!cpu::parse_affinity("0x0"));
  CHECK(!cpu::parse_affinity(""));
}

// Final-review fixes: dataset build threads must not inherit a worker's pinning / idle priority.
TEST(cpu_unpin_restores_all_cpus) {
  bool ok = true;
  std::thread([&] {
    cpu::pin_this_thread(0);
    cpu::unpin_this_thread();
    ok = cpu::this_thread_cpu_count() == cpu::info().logical;
  }).join();
  CHECK(ok);
}
