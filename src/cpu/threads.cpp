#include "cpu/threads.hpp"

#include <algorithm>
#include <cctype>
#include <set>

#ifdef _WIN32
#include <windows.h>
#else
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace xm::cpu {

namespace {
constexpr int kMaxCpu = 1024;
}

std::vector<int> spread_order(const std::vector<std::vector<int>>& cores) {
  std::vector<int> out;
  size_t depth = 0;
  for (auto& c : cores) depth = std::max(depth, c.size());
  for (size_t k = 0; k < depth; ++k)
    for (auto& c : cores)
      if (k < c.size()) out.push_back(c[k]);
  return out;
}

std::optional<std::vector<int>> parse_affinity(const std::string& s) {
  std::set<int> ids;
  if (s.size() > 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) {
    const std::string h = s.substr(2);
    if (h.size() * 4 > size_t(kMaxCpu)) return std::nullopt;
    for (size_t i = 0; i < h.size(); ++i) {
      const char c = static_cast<char>(std::tolower(static_cast<unsigned char>(h[h.size() - 1 - i])));
      int v;
      if (c >= '0' && c <= '9') v = c - '0';
      else if (c >= 'a' && c <= 'f') v = c - 'a' + 10;
      else return std::nullopt;
      for (int b = 0; b < 4; ++b)
        if (v & (1 << b)) ids.insert(int(i) * 4 + b);
    }
  } else {
    size_t pos = 0;
    while (pos <= s.size()) {
      size_t comma = s.find(',', pos);
      if (comma == std::string::npos) comma = s.size();
      const std::string part = s.substr(pos, comma - pos);
      if (part.empty()) return std::nullopt;
      const size_t dash = part.find('-');
      auto num = [](const std::string& t) -> int {
        if (t.empty() || t.size() > 4) return -1;
        for (char c : t)
          if (!std::isdigit(static_cast<unsigned char>(c))) return -1;
        return std::stoi(t);
      };
      const int a = num(part.substr(0, dash));
      const int b = dash == std::string::npos ? a : num(part.substr(dash + 1));
      if (a < 0 || b < 0 || b < a || b >= kMaxCpu) return std::nullopt;
      for (int k = a; k <= b; ++k) ids.insert(k);
      pos = comma + 1;
    }
  }
  if (ids.empty()) return std::nullopt;
  return std::vector<int>(ids.begin(), ids.end());
}

bool pin_this_thread(int logical) {
  if (logical < 0 || logical >= kMaxCpu) return false;
#ifdef _WIN32
  GROUP_AFFINITY ga{};
  ga.Group = static_cast<WORD>(logical / 64);
  ga.Mask = KAFFINITY(1) << (logical % 64);
  return SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr) != 0;
#else
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(logical, &set);
  return pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0;
#endif
}

void unpin_this_thread() {
#ifdef _WIN32
  GROUP_AFFINITY cur{};
  if (!GetThreadGroupAffinity(GetCurrentThread(), &cur)) return;
  GROUP_AFFINITY ga{};
  ga.Group = cur.Group;
  const DWORD n = GetActiveProcessorCount(cur.Group);
  ga.Mask = n >= 64 ? ~KAFFINITY(0) : ((KAFFINITY(1) << n) - 1);
  SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr);
#else
  cpu_set_t set;
  CPU_ZERO(&set);
  const long n = sysconf(_SC_NPROCESSORS_CONF);
  for (long i = 0; i < n && i < CPU_SETSIZE; ++i) CPU_SET(i, &set);
  pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#endif
}

int this_thread_cpu_count() {
#ifdef _WIN32
  GROUP_AFFINITY cur{};
  if (!GetThreadGroupAffinity(GetCurrentThread(), &cur)) return 0;
  int c = 0;
  for (KAFFINITY m = cur.Mask; m; m &= m - 1) ++c;
  return c;
#else
  cpu_set_t set;
  CPU_ZERO(&set);
  if (pthread_getaffinity_np(pthread_self(), sizeof(set), &set) != 0) return 0;
  return CPU_COUNT(&set);
#endif
}

void set_this_thread_priority(int level) {
  level = std::clamp(level, 0, 5);
#ifdef _WIN32
  static const int prio[6] = {THREAD_PRIORITY_IDLE,         THREAD_PRIORITY_LOWEST,       THREAD_PRIORITY_LOWEST,
                              THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_NORMAL};
  SetThreadPriority(GetCurrentThread(), prio[level]);
#else
  static const int nice_of[6] = {19, 15, 10, 5, 2, 0};
  // Linux: setpriority on a thread id sets that thread's nice value only. Raising priority may be refused
  // without privileges; that is fine (the thread keeps the process's nice value).
  setpriority(PRIO_PROCESS, static_cast<id_t>(syscall(SYS_gettid)), nice_of[level]);
#endif
}

}  // namespace xm::cpu
