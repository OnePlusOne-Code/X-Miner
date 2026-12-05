// CPU worker thread placement: core-first order, affinity syntax, pinning and priority.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace xm::cpu {

// First logical CPU of every core, then the second of every core, and so on.
std::vector<int> spread_order(const std::vector<std::vector<int>>& cores);

// "0,2,4-7" or a hex mask "0xF0"; sorted, unique. nullopt on bad input or an empty set.
std::optional<std::vector<int>> parse_affinity(const std::string& s);

// Thread k of n mines nonces [nonce_start(k, n), nonce_start(k, n) + nonce_slice(n)) of the 32-bit nonce space.
inline uint64_t nonce_slice(int n) { return n > 0 ? (uint64_t(1) << 32) / uint64_t(n) : uint64_t(1) << 32; }
inline uint32_t nonce_start(int k, int n) { return static_cast<uint32_t>(uint64_t(k) * nonce_slice(n)); }

bool pin_this_thread(int logical);
// Allows the calling thread on every logical CPU again (threads it creates then inherit that on Linux).
void unpin_this_thread();
// Logical CPUs the calling thread may run on.
int this_thread_cpu_count();

// 0 = idle (Windows THREAD_PRIORITY_IDLE, Linux nice 19) ... 5 = normal (THREAD_PRIORITY_NORMAL, nice 0).
void set_this_thread_priority(int level);

}  // namespace xm::cpu
