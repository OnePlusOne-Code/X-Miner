// NEB digest by parts. See subset.hpp.
#include "algo/neb/subset.hpp"

#include <algorithm>
#include <atomic>
#include <new>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <cstring>
#include <thread>

namespace xm::neb {

namespace {

constexpr int kActiveEntries = kSubsetEntries;  // conv layers 1-4 and layer 5: everything but layer 6

inline int32_t clip(int32_t v) { return v < -kClip ? -kClip : (v > kClip ? kClip : v); }

}  // namespace

SampleParts sample_parts(const Model& m, const uint8_t* record) {
  SampleParts p;
  thread_local std::vector<int32_t> g;  // 104 KB per sample: reused, not reallocated, across a table build
  g.assign(kWeights, 0);
  int8_t fac[kFactors];
  sample_grad(m, record, record[kNin], g.data(), fac, true);  // inactive samples skip the conv layers
  for (int o = 0; o < 32; ++o) p.active |= fac[o] != 0;
  if (p.active) p.grad.assign(g.begin(), g.begin() + kActiveEntries);
  std::memcpy(p.d6, fac + 800, 2);
  std::memcpy(p.x6, fac + 802, 32);
  return p;
}

Lanes active_part(const std::vector<const SampleParts*>& active) {
  Lanes d{};
  const auto& A = kep1_layers();
  for (int i = 0; i < 5; ++i) {
    const uint32_t k0 = 7919u * uint32_t(i + 1);
    for (int f = 0; f < A[i].nw; ++f) {
      int32_t g = 0;
      for (const SampleParts* s : active) g += s->grad[size_t(A[i].w_off + f)];
      d[f & 7] += uint32_t(clip(g)) ^ (uint32_t(f) + k0);
    }
  }
  return d;
}

Lanes layer6_part(const SampleParts* const all[kNb]) {
  Lanes d{};
  const uint32_t k0 = 7919u * 6u;
  for (int o = 0; o < 2; ++o)
    for (int q = 0; q < 32; ++q) {
      int32_t g = 0;
      for (int b = 0; b < kNb; ++b) g += int32_t(all[b]->d6[o]) * all[b]->x6[q];
      const int f = o * 32 + q;
      d[f & 7] += uint32_t(clip(g)) ^ (uint32_t(f) + k0);
    }
  return d;
}

Lanes add_lanes(const Lanes& a, const Lanes& b) {
  Lanes d;
  for (int i = 0; i < 8; ++i) d[i] = a[i] + b[i];
  return d;
}

blake3::Hash digest_bytes(const Lanes& d) {
  blake3::Hash h{};
  for (int i = 0; i < 8; ++i)
    for (int k = 0; k < 4; ++k) h[4 * i + k] = uint8_t(d[i] >> (8 * k));
  return h;
}

size_t SubsetTable::pair_index(int r1, int r2) const {
  if (r1 > r2) std::swap(r1, r2);
  return 1 + size_t(actives) + size_t(r2) * size_t(r2 - 1) / 2 + size_t(r1);
}

Lanes SubsetTable::lookup(std::initializer_list<int> ranks) const {
  const int* r = ranks.begin();
  switch (ranks.size()) {
    case 0: return t[0];
    case 1: return t[1 + size_t(r[0])];
    default: return t[pair_index(r[0], r[1])];
  }
}

double eval_fraction(double p) {
  const double q = 1 - p;
  double q14 = 1;
  for (int i = 0; i < 14; ++i) q14 *= q;
  return q14 * q * q + 16 * p * q14 * q + 120 * p * p * q14;
}

namespace {
// Runs f(begin, end) on contiguous slices of [0, n) on all CPU threads.
template <class F>
void parallel_slices(size_t n, F&& f) {
  const size_t nt = std::max<size_t>(1, std::min<size_t>(std::thread::hardware_concurrency(), n));
  std::vector<std::thread> th;
  for (size_t t = 0; t < nt; ++t) th.emplace_back([&, t] { f(n * t / nt, n * (t + 1) / nt); });
  for (auto& x : th) x.join();
}

struct EntryConstants {
  std::vector<uint32_t> kf;
  std::vector<uint8_t> lane;
  EntryConstants() {
    const auto& A = kep1_layers();
    for (int i = 0; i < 5; ++i)
      for (int f = 0; f < A[i].nw; ++f) {
        kf.push_back(uint32_t(f) + 7919u * uint32_t(i + 1));
        lane.push_back(uint8_t(f & 7));
      }
  }
};
const EntryConstants& entry_constants() {
  static const EntryConstants c;  // thread-safe initialisation
  return c;
}
}  // namespace

const std::vector<uint32_t>& subset_entry_constants() { return entry_constants().kf; }
const std::vector<uint8_t>& subset_entry_lanes() { return entry_constants().lane; }

bool build_subset_table(const Model& m, const DatasetView& ds, SubsetTable& out, double min_eval, bool host_pairs) {
  const auto& kf = entry_constants().kf;
  const auto& lane = entry_constants().lane;
  auto h = [&](size_t e, int32_t g) { return uint32_t(clip(g)) ^ kf[e]; };
  const uint32_t n = ds.n;
  const auto tp0 = std::chrono::steady_clock::now();
  auto ms = [&] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count(); };
  const bool prof = std::getenv("XM_NEB_PROFILE") != nullptr;
  if (n > 65536) return false;  // the kernels pack sample indices in 16 bits
  if (min_eval > 0 && n >= 512) {
    // Estimate the active fraction on every 8th sample first: a model that cannot pass (Kepler, ~38% active) is turned
    // down before the active samples' gradients (~104 KB each, ~0.5 GB on Kepler) are computed and held.
    std::atomic<uint32_t> act8{0};
    parallel_slices(size_t(n / 8), [&](size_t a, size_t b) {
      std::vector<int32_t> g(kWeights);
      int8_t fac[kFactors];
      uint32_t c = 0;
      for (size_t k = a; k < b; ++k) {
        const uint8_t* rec = ds.rec + k * 8 * kRecord;
        sample_grad(m, rec, rec[kNin], g.data(), fac, true);
        bool any = false;
        for (int o = 0; o < 32; ++o) any |= fac[o] != 0;
        c += any;
      }
      act8 += c;
    });
    // 20% margin: the estimate only screens out models far below the bar; the exact test follows below
    if (eval_fraction(double(act8) / double(n / 8)) < 0.8 * min_eval) {
      out.actives = int(double(act8) / double(n / 8) * n);
      return false;
    }
  }
  std::vector<SampleParts> parts(n);
  {
    unsigned nt = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> th;
    std::atomic<bool> out_of_memory{false};
    for (unsigned t = 0; t < nt; ++t)
      th.emplace_back([&, t] {
        try {  // an exception escaping a thread would terminate the miner: report it to the caller instead
          for (uint32_t i = t; i < n && !out_of_memory; i += nt) parts[i] = sample_parts(m, ds.rec + size_t(i) * kRecord);
        } catch (const std::bad_alloc&) {
          out_of_memory = true;
        }
      });
    for (auto& x : th) x.join();
    if (out_of_memory) throw std::bad_alloc();
  }
  if (prof) std::fprintf(stderr, "subset: parts %.0f ms\n", ms());
  out.l6.assign(size_t(n) * kL6Row, 0);
  for (uint32_t i = 0; i < n; ++i) {
    subset_l6_row(parts[i], out.l6.data() + size_t(i) * kL6Row);
  }
  out.rank.assign(n, -1);
  std::vector<uint32_t> act;
  for (uint32_t i = 0; i < n; ++i)
    if (parts[i].active) {
      out.rank[i] = int32_t(act.size());
      act.push_back(i);
    }
  const int na = int(act.size());
  out.actives = na;
  if (eval_fraction(double(na) / double(n)) < min_eval) return false;
  out.gpu_pairs = !host_pairs;
  out.t.assign(host_pairs ? out.entries() : 1 + size_t(na), Lanes{});
  out.t[0] = active_part({});
  // the non-zero entries of each active sample
  std::vector<std::vector<uint32_t>> nz(static_cast<size_t>(na));
  parallel_slices(size_t(na), [&](size_t r0, size_t r1) {
    for (size_t r = r0; r < r1; ++r) {
      const auto& g = parts[act[r]].grad;
      for (uint32_t e = 0; e < uint32_t(kActiveEntries); ++e)
        if (g[e]) nz[r].push_back(e);
      Lanes d = out.t[0];
      for (uint32_t e : nz[r]) d[lane[e]] += h(e, g[e]) - h(e, 0);
      out.t[1 + r] = d;
    }
  });
  if (prof) std::fprintf(stderr, "subset: singles %.0f ms\n", ms());
  if (!host_pairs) {
    // entry-major: dense[e * actives + r]; every element written. 16 bits when every gradient fits (the GPU pair
    // build reads this array ~actives / 2 times: half the bytes, ~10% less build time on a 3060)
    int32_t big = 0;
    for (int r = 0; r < na; ++r)
      for (uint32_t e : nz[size_t(r)]) big = std::max(big, std::abs(parts[act[size_t(r)]].grad[e]));
    static const bool force32 = std::getenv("XM_NEB_DENSE32") != nullptr;  // developer: test the 32-bit path
    auto fill = [&](auto& dense) {
      dense.resize(size_t(na) * kActiveEntries);
      parallel_slices(size_t(kActiveEntries), [&](size_t e0, size_t e1) {
        for (size_t e = e0; e < e1; ++e) {
          auto* row = dense.data() + e * size_t(na);
          for (int r = 0; r < na; ++r) row[r] = static_cast<typename std::decay_t<decltype(dense)>::value_type>(parts[act[size_t(r)]].grad[e]);
        }
      });
    };
    if (big <= 32767 && !force32) fill(out.dense16);
    else fill(out.dense);
    // CSR grouped by digest lane (e & 7 for every conv/layer-5 entry): sample r's entries of lane l are
    // nz_idx[nz_off[8 r + l] .. nz_off[8 r + l + 1]), so the GPU adds each lane's corrections to a fixed register
    std::vector<uint32_t> count(size_t(na) * 8, 0);
    for (int r = 0; r < na; ++r)
      for (uint32_t e : nz[size_t(r)]) ++count[size_t(r) * 8 + lane[e]];
    out.nz_off.assign(size_t(na) * 8 + 1, 0);
    for (size_t j = 0; j < count.size(); ++j) out.nz_off[j + 1] = out.nz_off[j] + count[j];
    out.nz_idx.resize(out.nz_off.back());
    parallel_slices(size_t(na), [&](size_t r0, size_t r1) {
      for (size_t r = r0; r < r1; ++r) {
        uint32_t at[8];
        for (int l = 0; l < 8; ++l) at[l] = out.nz_off[r * 8 + size_t(l)];
        for (uint32_t e : nz[r]) out.nz_idx[at[lane[e]]++] = uint16_t(e);
      }
    });
    return true;
  }
  // pairs: both singles minus T0, corrected where both samples are non-zero
  unsigned nt = std::max(1u, std::thread::hardware_concurrency());
  std::vector<std::thread> th;
  for (unsigned t = 0; t < nt; ++t)
    th.emplace_back([&, t] {
      for (int r2 = 1 + int(t); r2 < na; r2 += int(nt)) {
        const auto& g2 = parts[act[size_t(r2)]].grad;
        for (int r1 = 0; r1 < r2; ++r1) {
          const auto& g1 = parts[act[size_t(r1)]].grad;
          const std::vector<uint32_t>& fewer = nz[size_t(r1)].size() < nz[size_t(r2)].size() ? nz[size_t(r1)] : nz[size_t(r2)];
          Lanes d;
          for (int l = 0; l < 8; ++l) d[l] = out.t[1 + size_t(r1)][l] + out.t[1 + size_t(r2)][l] - out.t[0][l];
          for (uint32_t e : fewer) {
            const int32_t a = g1[e], b = g2[e];
            if (a && b) d[lane[e]] += h(e, a + b) - h(e, a) - h(e, b) + h(e, 0);
          }
          out.t[out.pair_index(r1, r2)] = d;
        }
      }
    });
  for (auto& x : th) x.join();
  if (prof) std::fprintf(stderr, "subset: pairs %.0f ms\n", ms());
  return true;
}

void subset_l6_row(const SampleParts& p, uint8_t row[kL6Row]) {
  std::memcpy(row, p.d6, 2);
  row[2] = row[3] = 0;
  for (int q = 0; q < 32; ++q) row[4 + q] = uint8_t(int(p.x6[q]) + 8);
}

std::vector<int32_t> subset_rank_upload(const std::vector<int32_t>& rank) {
  std::vector<int32_t> up(rank);
  up.resize(rank.size() + (rank.size() + 31) / 32, 0);
  for (size_t i = 0; i < rank.size(); ++i)
    if (rank[i] >= 0) up[rank.size() + i / 32] |= int32_t(1u << (i % 32));
  return up;
}

}  // namespace xm::neb
