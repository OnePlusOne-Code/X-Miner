#include "cpu/cpuinfo.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <thread>

#ifdef _WIN32
#include <intrin.h>
#include <windows.h>
#else
#include <cpuid.h>
#endif

namespace xm::cpu {
namespace {

void cpuid(unsigned leaf, unsigned sub, unsigned r[4]) {
#ifdef _WIN32
  int v[4];
  __cpuidex(v, static_cast<int>(leaf), static_cast<int>(sub));
  for (int i = 0; i < 4; ++i) r[i] = static_cast<unsigned>(v[i]);
#else
  __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
}

void detect_features(Info& i) {
  unsigned r[4];
  cpuid(0, 0, r);
  const unsigned max_leaf = r[0];
  if (max_leaf >= 1) {
    cpuid(1, 0, r);
    i.aes = (r[2] >> 25) & 1;
  }
  if (max_leaf >= 7) {
    cpuid(7, 0, r);
    i.avx2 = (r[1] >> 5) & 1;
    i.avx512f = (r[1] >> 16) & 1;
  }
  cpuid(0x80000000u, 0, r);
  if (r[0] >= 0x80000004u) {
    char b[49] = {};
    for (unsigned k = 0; k < 3; ++k) {
      cpuid(0x80000002u + k, 0, r);
      std::memcpy(b + 16 * k, r, 16);
    }
    std::string s(b);
    const auto a = s.find_first_not_of(' ');
    const auto e = s.find_last_not_of(' ');
    i.brand = a == std::string::npos ? "" : s.substr(a, e - a + 1);
  }
  if (i.brand.empty()) i.brand = "CPU";
}

#ifdef _WIN32
std::vector<int> mask_ids(WORD group, KAFFINITY m) {
  std::vector<int> v;
  for (int b = 0; b < 64; ++b)
    if (m & (KAFFINITY(1) << b)) v.push_back(int(group) * 64 + b);
  return v;
}

void detect_topology(Info& i) {
  DWORD len = 0;
  GetLogicalProcessorInformationEx(RelationAll, nullptr, &len);
  std::vector<char> buf(len);
  auto* p = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data());
  if (!len || !GetLogicalProcessorInformationEx(RelationAll, p, &len)) return;
  for (DWORD off = 0; off < len;) {
    auto* e = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
    if (e->Relationship == RelationProcessorCore) {
      std::vector<int> ids;
      for (WORD g = 0; g < e->Processor.GroupCount; ++g) {
        auto v = mask_ids(e->Processor.GroupMask[g].Group, e->Processor.GroupMask[g].Mask);
        ids.insert(ids.end(), v.begin(), v.end());
      }
      if (!ids.empty()) i.cores.push_back(ids);
    } else if (e->Relationship == RelationCache && e->Cache.Level == 3) {
      i.l3_bytes += e->Cache.CacheSize;
    }
    off += e->Size;
  }
}
#else
std::string slurp(const std::string& path) {
  std::ifstream f(path);
  std::stringstream s;
  s << f.rdbuf();
  return s.str();
}

std::vector<int> parse_list(const std::string& s) {  // "0-3,8"
  std::vector<int> v;
  std::stringstream ss(s);
  std::string part;
  while (std::getline(ss, part, ',')) {
    if (part.empty() || part[0] == '\n') continue;
    const auto d = part.find('-');
    try {
      const int a = std::stoi(part.substr(0, d));
      const int b = d == std::string::npos ? a : std::stoi(part.substr(d + 1));
      for (int k = a; k <= b; ++k) v.push_back(k);
    } catch (...) {
    }
  }
  return v;
}

void detect_topology(Info& i) {
  std::map<std::vector<int>, bool> cores;
  std::set<std::vector<int>> l3_seen;
  for (int c = 0; c < 4096; ++c) {
    const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(c);
    const std::string sib = slurp(base + "/topology/thread_siblings_list");
    if (sib.empty()) {
      if (c >= i.logical) break;
      continue;
    }
    auto ids = parse_list(sib);
    if (!ids.empty()) cores[ids] = true;
    for (int k = 0; k < 8; ++k) {
      const std::string ci = base + "/cache/index" + std::to_string(k);
      const std::string lvl = slurp(ci + "/level");
      if (lvl.empty()) break;
      if (std::atoi(lvl.c_str()) != 3) continue;
      auto shared = parse_list(slurp(ci + "/shared_cpu_list"));
      if (!l3_seen.insert(shared).second) continue;
      const std::string sz = slurp(ci + "/size");  // "32768K"
      size_t n = std::strtoull(sz.c_str(), nullptr, 10);
      if (sz.find('K') != std::string::npos) n <<= 10;
      if (sz.find('M') != std::string::npos) n <<= 20;
      i.l3_bytes += n;
    }
  }
  for (auto& kv : cores) i.cores.push_back(kv.first);
  std::sort(i.cores.begin(), i.cores.end());
}
#endif

Info detect() {
  Info i;
  i.logical = static_cast<int>(std::thread::hardware_concurrency());
  if (i.logical < 1) i.logical = 1;
  detect_features(i);
  detect_topology(i);
  // Fallback: unknown topology -> one core per logical CPU.
  std::set<int> seen;
  for (auto& c : i.cores) seen.insert(c.begin(), c.end());
  if (int(seen.size()) != i.logical) {
    i.cores.clear();
    for (int l = 0; l < i.logical; ++l) i.cores.push_back({l});
  }
  return i;
}

}  // namespace

const Info& info() {
  static const Info i = detect();
  return i;
}

int rx_auto_threads(size_t l3_bytes, int logical) {
  if (logical < 1) logical = 1;
  if (l3_bytes == 0) return logical;
  const size_t n = l3_bytes / (size_t(2) << 20);
  return static_cast<int>(std::clamp<size_t>(n, 1, size_t(logical)));
}

}  // namespace xm::cpu
