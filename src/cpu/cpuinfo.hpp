// CPU brand, features, topology (logical CPUs per physical core) and total L3 size, detected once.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace xm::cpu {

struct Info {
  std::string brand;
  int logical = 0;
  std::vector<std::vector<int>> cores;  // logical CPU ids per physical core
  size_t l3_bytes = 0;                  // sum over all L3 instances
  bool aes = false, avx2 = false, avx512f = false;
};

const Info& info();

// RandomX threads by default: one per 2 MiB of L3, at least 1, at most the logical CPU count.
int rx_auto_threads(size_t l3_bytes, int logical);

}  // namespace xm::cpu
