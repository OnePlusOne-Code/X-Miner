// --benchmark and --selftest for RandomX on the CPU.
#pragma once

#include <string>

#include "core/config.hpp"

namespace xm::rx {

// Full dataset, fixed seed and blob, the same threads / pinning / priority as mining; prints a rate every 10 s.
int benchmark(const Config& cfg);

// The light-mode reference vector through rx::Engine with the JIT; false with the reason in detail.
bool selftest(std::string& detail);

}  // namespace xm::rx
