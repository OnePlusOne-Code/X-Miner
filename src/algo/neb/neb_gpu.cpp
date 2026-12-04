#include "algo/neb/neb_gpu.hpp"

#include <algorithm>
#include <cmath>
#include <atomic>
#include <bitset>
#include <condition_variable>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <cstring>
#include <string>
#include <thread>

#include "algo/neb/subset.hpp"
#include "gpu/kernels.hpp"

namespace xm::neb {

namespace {

constexpr uint32_t kWarps = 8;  // attempts per block (WARPS in kernels/neb/neb.cu)

// Must match struct NebArgs in kernels/neb/neb.cu.
struct NebArgs {
  uint32_t cv[8];
  uint32_t m1[3];
  uint32_t target[8];
  uint32_t base5[8];
  uint32_t n;
  uint32_t row;
  uint32_t conv_at[4], conv_nw[4], conv_wide[4];
  uint32_t d5_at, x5_at, d6_at, x6_at, mask_at;
  uint32_t esc_at;
  uint32_t escmask_at;
};

uint32_t ld32(const uint8_t* p) {
  return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}

uint64_t splitmix(uint64_t& x) {
  uint64_t z = (x += 0x9e3779b97f4a7c15ull);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

double work_of(const H32& target) {
  double t = 0;
  for (int i = 31; i >= 0; --i) t = t * 256.0 + target[i];
  return t > 0 ? std::ldexp(1.0, 256) / t : 0.0;
}

}  // namespace

bool v3_fits(uint32_t n, size_t bytes) { return n <= 65536u && bytes < (size_t(1) << 27); }

TableLayout build_table(const Model& m, const DatasetView& ds, std::vector<uint8_t>& rows) {
  const auto& A = kep1_layers();
  const uint32_t n = ds.n;
  const int conv_w = A[4].w_off;  // 1,360 conv weights come first
  std::vector<int32_t> conv(size_t(n) * conv_w);
  std::vector<int8_t> fac(size_t(n) * kFactors);
  unsigned nt = std::max(1u, std::thread::hardware_concurrency());
  std::atomic<bool> failed{false};
  std::vector<std::thread> th;
  for (unsigned t = 0; t < nt; ++t)
    th.emplace_back([&, t] {
      try {
      std::vector<int32_t> g(kWeights);
      for (uint32_t i = t; i < n; i += nt) {
        const uint8_t* r = ds.rec + size_t(i) * kRecord;
        sample_grad(m, r, r[kNin], g.data(), fac.data() + size_t(i) * kFactors);
        std::memcpy(conv.data() + size_t(i) * conv_w, g.data(), size_t(conv_w) * 4);
      }
      } catch (const std::exception&) {
        failed = true;  // e.g. bad_alloc: reported by the caller, never std::terminate
      }
    });
  for (auto& x : th) x.join();
  if (failed) {
    rows.clear();
    return TableLayout{};  // row 0: the build failed
  }
  TableLayout L;
  // Compact rows (xm_neb_mine8) unless some sample has more conv values outside -127..127 than its escape list holds.
  size_t most = 0;
  for (uint32_t s = 0; s < n; ++s) {
    size_t e = 0;
    for (int f = 0; f < conv_w; ++f) {
      const int32_t v = conv[size_t(s) * conv_w + f];
      e += v <= -128 || v > 127;
    }
    most = std::max(most, e);
  }
  const char* force_wide = std::getenv("XM_NEB_WIDE");  // developer: the int16 layout
  const char* lay_env = std::getenv("XM_NEB_LAYOUT");    // developer: "compact" or "wide" instead of the v3 rows
  const std::string lay = lay_env ? lay_env : "";
  if (lay.empty() && !(force_wide && force_wide[0] == '1') && v3_fits(n, 0)) {
    // v3 (kernels/neb/neb_v3.h): channel-compacted variable-length rows behind a row-offset table
    L.v3 = true;
    rows.assign(512, 0);  // the zero block
    std::vector<uint32_t> off(n);
    auto put16 = [](std::vector<uint8_t>& r, size_t at, uint32_t v) { r[at] = uint8_t(v); r[at + 1] = uint8_t(v >> 8); };
    auto put32 = [](std::vector<uint8_t>& r, size_t at, uint32_t v) {
      for (int i = 0; i < 4; ++i) r[at + i] = uint8_t(v >> (8 * i));
    };
    auto nib = [](uint8_t* p, int e, int v) { p[e / 2] |= uint8_t((v & 15) << (4 * (e & 1))); };
    for (uint32_t s = 0; s < n; ++s) {
      const int32_t* g = conv.data() + size_t(s) * conv_w;
      const int8_t* fc = fac.data() + size_t(s) * kFactors;
      uint32_t l5 = 0, chm = 0, escblk = 0, flags = 0;
      for (int o = 0; o < 32; ++o)
        if (fc[o]) l5 |= 1u << o;
      for (int ch = 0; ch < 32; ++ch) {
        const int base = A[ch < 16 ? 1 : 3].w_off + (ch & 15) * 40;
        for (int k = 0; k < 40; ++k)
          if (g[base + k]) {
            chm |= 1u << ch;
            break;
          }
      }
      std::vector<uint32_t> esc;  // (conv index | value << 16)
      auto byte_of = [&](int gi, bool& escaped) -> uint8_t {
        const int32_t v = g[gi];
        if (v <= -128 || v > 127) {
          escaped = true;
          esc.push_back(uint32_t(gi) | uint32_t(uint16_t(int16_t(v))) << 16);
          return 0x80;
        }
        return uint8_t(int8_t(v));
      };
      for (int ch = 0; ch < 32; ++ch) {  // blocks with a value outside int8 get a high plane (80 bytes)
        if (!(chm >> ch & 1)) continue;
        const int base = A[ch < 16 ? 1 : 3].w_off + (ch & 15) * 40;
        for (int k = 0; k < 40; ++k)
          if (g[base + k] < -128 || g[base + k] > 127) {
            escblk |= 1u << ch;
            break;
          }
      }
      const uint32_t blk_at = l5 ? 136u + 384u : 136u;
      std::vector<uint8_t> r(
          blk_at + 40u * uint32_t(std::bitset<32>(chm).count() + std::bitset<32>(escblk).count()), 0);
      for (int o = 0; o < 32; ++o) nib(r.data() + 20, o, fc[o]);
      for (int o = 0; o < 2; ++o) nib(r.data() + 36, o, fc[800 + o]);
      for (int q = 0; q < 32; ++q) nib(r.data() + 40, q, fc[802 + q]);
      bool e13 = false;
      for (int f = 0; f < 40; ++f) r[56 + f] = byte_of(A[0].w_off + f, e13);
      for (int f = 0; f < 40; ++f) r[96 + f] = byte_of(A[2].w_off + f, e13);
      if (e13) flags |= 1;
      if (l5)  // layer-5 inputs biased: x + 8 in 0..15 (the kernel subtracts 8 x the error sum)
        for (int q = 0; q < 768; ++q) nib(r.data() + 136, q, fc[32 + q] + 8);
      uint32_t at = blk_at;
      for (int ch = 0; ch < 32; ++ch) {
        if (!(chm >> ch & 1)) continue;
        const int base = A[ch < 16 ? 1 : 3].w_off + (ch & 15) * 40;
        const bool hi = escblk >> ch & 1;
        for (int k = 0; k < 40; ++k) {
          const int32_t v = g[base + k];
          const int8_t lo = int8_t(uint8_t(v & 0xFF));  // v = lo + 256 hi, exact
          r[at + k] = uint8_t(lo);
          if (hi) r[at + 40 + k] = uint8_t(int8_t((v - lo) / 256));
        }
        at += hi ? 80 : 40;
      }
      const uint32_t esc_at = (uint32_t(r.size()) + 3) & ~3u;
      r.resize(esc_at + 4 + 4 * esc.size(), 0);
      put16(r, esc_at, uint32_t(esc.size()));
      for (size_t i = 0; i < esc.size(); ++i) put32(r, esc_at + 4 + 4 * i, esc[i]);
      put32(r, 0, l5);
      put32(r, 4, chm);
      put32(r, 8, escblk);
      put32(r, 12, flags);
      put16(r, 16, blk_at);
      put16(r, 18, esc_at);
      r.resize((r.size() + 15) & ~size_t(15), 0);
      off[s] = uint32_t(rows.size());
      rows.insert(rows.end(), r.begin(), r.end());
    }
    if (!v3_fits(n, rows.size())) {  // too big for the kernel's 27-bit block offsets: another layout below
      rows.clear();
      L = TableLayout{};
    } else {
    L.rowoff_at = uint32_t(rows.size());
    rows.resize(rows.size() + 4 * size_t(n));
    std::memcpy(rows.data() + L.rowoff_at, off.data(), 4 * size_t(n));
    L.row = uint32_t(L.rowoff_at / n);  // average bytes per row (benchmark output)
    return L;
    }
  }
  if (most <= kMaxEscapes && !(force_wide && force_wide[0] == '1') && lay != "wide") {
    const uint32_t cap = uint32_t(std::max<size_t>(most, 1) + 3) & ~3u;  // escape entries per row
    L.compact = true;
    for (int i = 0; i < 4; ++i) {
      L.conv_at[i] = uint32_t(A[i].w_off);  // contiguous int8 at the row start: conv index = byte offset
      L.conv_nw[i] = uint32_t(A[i].nw);
    }
    L.esc_at = uint32_t(conv_w);  // 1,360: 4-aligned
    L.d5_at = L.esc_at + 4 + 4 * cap;
    L.x5_at = L.d5_at + 16;
    L.d6_at = L.x5_at + 384;
    L.x6_at = L.d6_at + 1;
    L.mask_at = (L.x6_at + 16 + 3) & ~3u;
    L.escmask_at = L.mask_at + 4;
    L.row = (L.escmask_at + 2 + 15) & ~15u;
    rows.assign(size_t(n) * L.row, 0);
    // the kernel's conv passes: 128 entries of one layer each (layers of 40, 640, 40, 640 entries: 1 + 5 + 1 + 5)
    int pass_of_layer[4], p = 0;
    for (int i = 0; i < 4; ++i) {
      pass_of_layer[i] = p;
      p += (A[i].nw + 127) / 128;
    }
    auto nib = [](uint8_t* p, int e, int v) { p[e / 2] |= uint8_t((v & 15) << (4 * (e & 1))); };
    for (uint32_t s = 0; s < n; ++s) {
      uint8_t* row = rows.data() + size_t(s) * L.row;
      const int32_t* g = conv.data() + size_t(s) * conv_w;
      uint32_t ne = 0;
      for (int f = 0; f < conv_w; ++f) {
        const int32_t v = g[f];
        if (v <= -128 || v > 127) {
          row[f] = 0x80;
          int li = 3;
          while (f < A[li].w_off) --li;
          const uint16_t bit = uint16_t(1u << (pass_of_layer[li] + (f - A[li].w_off) / 128));
          uint16_t em;
          std::memcpy(&em, row + L.escmask_at, 2);
          em |= bit;
          std::memcpy(row + L.escmask_at, &em, 2);
          const uint32_t ent = uint32_t(f) | uint32_t(uint16_t(int16_t(v))) << 16;
          std::memcpy(row + L.esc_at + 4 + 4 * ne, &ent, 4);
          ++ne;
        } else {
          row[f] = uint8_t(int8_t(v));
        }
      }
      row[L.esc_at] = uint8_t(ne);
      const int8_t* fc = fac.data() + size_t(s) * kFactors;
      uint32_t mask = 0;
      for (int o = 0; o < 32; ++o) {
        nib(row + L.d5_at, o, fc[o]);
        if (fc[o]) mask |= 1u << o;
      }
      for (int q = 0; q < 768; ++q) nib(row + L.x5_at, q, fc[32 + q]);
      for (int o = 0; o < 2; ++o) nib(row + L.d6_at, o, fc[800 + o]);
      for (int q = 0; q < 32; ++q) nib(row + L.x6_at, q, fc[802 + q]);
      std::memcpy(row + L.mask_at, &mask, 4);
    }
    return L;
  }
  uint32_t at = 0;
  for (int i = 0; i < 4; ++i) {
    bool wide = false;
    for (uint32_t s = 0; s < n && !wide; ++s)
      for (int f = 0; f < A[i].nw; ++f) {
        const int32_t v = conv[size_t(s) * conv_w + A[i].w_off + f];
        if (v < -32768 || v > 32767) {
          wide = true;
          break;
        }
      }
    L.conv_at[i] = at;
    L.conv_nw[i] = uint32_t(A[i].nw);
    L.conv_wide[i] = wide;
    at += (wide ? 4u : 2u) * uint32_t(A[i].nw);
    at = (at + 3) & ~3u;
  }
  L.d5_at = at;
  L.x5_at = at + 32;
  L.d6_at = L.x5_at + 768;
  L.x6_at = L.d6_at + 2;
  L.mask_at = (L.x6_at + 32 + 3) & ~3u;
  L.row = (L.mask_at + 4 + 15) & ~15u;
  rows.assign(size_t(n) * L.row, 0);
  for (uint32_t s = 0; s < n; ++s) {
    uint8_t* row = rows.data() + size_t(s) * L.row;
    const int32_t* g = conv.data() + size_t(s) * conv_w;
    for (int i = 0; i < 4; ++i)
      for (int f = 0; f < A[i].nw; ++f) {
        const int32_t v = g[A[i].w_off + f];
        if (L.conv_wide[i])
          std::memcpy(row + L.conv_at[i] + 4 * f, &v, 4);
        else {
          const int16_t h = int16_t(v);
          std::memcpy(row + L.conv_at[i] + 2 * f, &h, 2);
        }
      }
    const int8_t* fc = fac.data() + size_t(s) * kFactors;
    std::memcpy(row + L.d5_at, fc, 32);
    std::memcpy(row + L.x5_at, fc + 32, 768);
    std::memcpy(row + L.d6_at, fc + 800, 2);
    std::memcpy(row + L.x6_at, fc + 802, 32);
    uint32_t mask = 0;
    for (int o = 0; o < 32; ++o)
      if (fc[o]) mask |= 1u << o;
    std::memcpy(row + L.mask_at, &mask, 4);
  }
  return L;
}

namespace {
std::mutex g_tables_mu;
std::condition_variable g_tables_cv;
struct CachedTable {
  H32 hash;
  int slot;
  const uint8_t* ds;
  std::shared_ptr<const BuiltTable> table;  // null while another GPU's thread builds it
  bool failed;
};
std::deque<CachedTable> g_tables;  // the last few (both slots of the current and previous block)
std::atomic<uint64_t> g_builds{0};
}  // namespace

std::shared_ptr<const BuiltTable> shared_table(const Model& m, const DatasetView& ds, const H32& weights_hash, int slot) {
  std::unique_lock<std::mutex> lk(g_tables_mu);
  for (;;) {
    auto it = std::find_if(g_tables.begin(), g_tables.end(), [&](const CachedTable& c) {
      return c.hash == weights_hash && c.slot == slot && c.ds == ds.rec;
    });
    if (it == g_tables.end()) break;
    if (it->table || it->failed) return it->table;
    g_tables_cv.wait(lk);  // another GPU is building this table: wait for it instead of building it again
  }
  g_tables.push_back({weights_hash, slot, ds.rec, nullptr, false});
  // 3 tables: the current TESS and Kepler models plus one recent TESS model (they recur a few blocks apart); a subset
  // table holds its active samples' gradients for the GPU pair builds (~150 MB), so the cache stays small
  while (g_tables.size() > 3 && (g_tables.front().table || g_tables.front().failed)) g_tables.pop_front();
  lk.unlock();
  std::shared_ptr<BuiltTable> t;
  try {
    t = build_any_table(m, ds, 0);
  } catch (const std::exception&) {  // bad_alloc: the caller reports "not enough memory"
    t.reset();
  }
  ++g_builds;
  lk.lock();
  for (auto& c : g_tables)
    if (c.hash == weights_hash && c.slot == slot && c.ds == ds.rec && !c.table && !c.failed) {
      c.table = t;
      c.failed = !t;
    }
  g_tables_cv.notify_all();
  return t;
}

uint64_t table_builds() { return g_builds.load(); }

Engine::Engine(gpu::Device& dev, uint64_t seed) : dev_(dev), seed_(seed) {}

Engine::~Engine() {
  dev_.free(d_rows_);
  dev_.free(d_hits_);
  dev_.free(d_rank_);
  dev_.free(d_tab_);
  dev_.free(d_l6_);
  dev_.free(d_kf_);
  dev_.free(d_lane_);
}

bool Engine::init(std::string& err) {
  dev_.make_current();
  if (!gpu::load_kernels(dev_, "neb", err)) return false;
  d_hits_ = dev_.alloc((1 + kMaxHits + 1) * 4);  // count, nonces, evaluated attempts (subset mode)
  if (!d_hits_) {
    err = dev_.last_error();
    return false;
  }
  return true;
}

std::shared_ptr<BuiltTable> build_any_table(const Model& m, const DatasetView& ds, int policy) {
  if (const char* sm = std::getenv("XM_NEB_SUBSET")) policy = sm[0] == '1' ? 1 : sm[0] == '0' ? -1 : policy;
  auto t = std::make_shared<BuiltTable>();
  // the pairs are built on each GPU (set_table): the CPU would take 1-2 s per model
  if (policy >= 0 && build_subset_table(m, ds, t->sub, policy > 0 ? 0.0 : kSubsetMinEval, false)) {
    t->subset = true;
    return t;
  }
  t->sub = SubsetTable{};
  t->layout = build_table(m, ds, t->rows);
  if (!t->layout.row) t.reset();
  return t;
}

bool Engine::set_model(const Model& m, const DatasetView& ds, std::string& err) {
  std::shared_ptr<BuiltTable> t;
  try {
    t = build_any_table(m, ds, subset_policy_);
  } catch (const std::exception&) {
    t.reset();
  }
  return set_table(t, m, ds, err);
}

bool Engine::set_table(const std::shared_ptr<const BuiltTable>& t, const Model& m, const DatasetView& ds, std::string& err) {
  have_model_ = false;  // until the new table is fully on the GPU (a failed upload may have freed the old one)
  if (!t) {
    err = "not enough memory to build the NEB table";
    return false;
  }
  if (t->subset) {
    const SubsetTable& st = t->sub;
    auto up = [&](gpu::DevPtr& p, const void* src, size_t bytes) {
      dev_.free(p);
      p = dev_.alloc(bytes);
      return p && dev_.upload(p, src, bytes);
    };
    const std::vector<int32_t> rk = subset_rank_upload(st.rank);
    if (!up(d_rank_, rk.data(), rk.size() * 4) || !up(d_l6_, st.l6.data(), st.l6.size())) {
      err = "not enough GPU memory for the NEB subset table: " + dev_.last_error();
      return false;
    }
    const size_t tab_bytes = st.entries() * sizeof(Lanes);
    dev_.free(d_tab_);
    d_tab_ = dev_.alloc(tab_bytes);
    if (!d_tab_ || !dev_.upload(d_tab_, st.t.data(), st.t.size() * sizeof(Lanes))) {
      err = "not enough GPU memory for the NEB subset table: " + dev_.last_error();
      return false;
    }
    if (st.gpu_pairs && st.actives > 1) {
      // the pairs on this GPU (kernels/neb/neb_pairs.h): the CPU would take 1-2 s, longer than many TESS blocks
      if (!d_kf_) {
        const auto& kf = subset_entry_constants();
        const auto& ln = subset_entry_lanes();
        d_kf_ = dev_.alloc(kf.size() * 4);
        d_lane_ = dev_.alloc(ln.size());
        if (!d_kf_ || !d_lane_ || !dev_.upload(d_kf_, kf.data(), kf.size() * 4) ||
            !dev_.upload(d_lane_, ln.data(), ln.size())) {
          err = "not enough GPU memory for the NEB subset table: " + dev_.last_error();
          return false;
        }
      }
      const auto tq = std::chrono::steady_clock::now();
      const bool prof = std::getenv("XM_NEB_PROFILE") != nullptr;
      gpu::DevPtr d_dense = 0, d_off = 0, d_idx = 0;
      auto release = [&] {
        dev_.free(d_dense);
        dev_.free(d_off);
        dev_.free(d_idx);
      };
      const bool d16 = !st.dense16.empty();
      if (!(d16 ? up(d_dense, st.dense16.data(), st.dense16.size() * 2) : up(d_dense, st.dense.data(), st.dense.size() * 4)) || !up(d_off, st.nz_off.data(), st.nz_off.size() * 4) ||
          !up(d_idx, st.nz_idx.data(), std::max<size_t>(2, st.nz_idx.size() * 2))) {
        err = "not enough GPU memory for the NEB subset table: " + dev_.last_error();
        release();
        return false;
      }
      if (prof && dev_.wait())
        std::fprintf(stderr, "subset: upload %.0f ms\n",
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tq).count());
      uint32_t na = uint32_t(st.actives);
      void* args[] = {&d_dense, &d_off, &d_idx, &d_kf_, &d_lane_, &d_tab_, &na};
      const bool ok = dev_.launch(d16 ? "xm_neb_pairs16" : "xm_neb_pairs", na, 1, 1, 256, 1, 1, 0, args) && dev_.wait();
      if (prof)
        std::fprintf(stderr, "subset: gpu pairs done %.0f ms\n",
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tq).count());
      release();
      if (!ok) {
        err = "NEB subset pairs: " + dev_.last_error();
        return false;
      }
    }
    actives_ = uint32_t(st.actives);
    subset_ = true;
    layout_ = TableLayout{};
    layout_.row = 1;
    model_ = m;
    ds_ = ds;
    have_model_ = true;
    return true;
  }
  subset_ = false;
  const std::vector<uint8_t>& rows = t->rows;
  layout_ = t->layout;
  if (rows.size() != rows_bytes_) {
    dev_.free(d_rows_);
    d_rows_ = dev_.alloc(rows.size());
    rows_bytes_ = d_rows_ ? rows.size() : 0;
    if (!d_rows_) {
      err = "not enough GPU memory for the NEB table: " + dev_.last_error();
      return false;
    }
  }
  if (!dev_.upload(d_rows_, rows.data(), rows.size())) {
    err = dev_.last_error();
    return false;
  }
  model_ = m;
  ds_ = ds;
  have_model_ = true;
  return true;
}

bool Engine::set_job(const Job& job, std::string&) {
  job_ = job;
  roller_ = std::make_unique<Roller>(job, splitmix(seed_));
  have_job_ = true;
  have_header_ = false;
  share_work_ = work_of(job.pool_target);
  return true;
}

bool Engine::scan(const std::array<uint8_t, 80>& header, uint32_t start, uint32_t count, const H32& bound,
                  std::vector<uint32_t>& nonces, std::string& err, uint32_t* evaluated) {
  if (evaluated) *evaluated = count;
  if (!have_model_) {
    err = "no model";
    return false;
  }
  NebArgs a{};
  const auto out = blake3::compress(blake3::kIV, header.data(), 0, 64, blake3::CHUNK_START);
  for (int i = 0; i < 8; ++i) a.cv[i] = out[i];
  for (int i = 0; i < 3; ++i) a.m1[i] = ld32(header.data() + 64 + 4 * i);
  for (int i = 0; i < 8; ++i) a.target[i] = ld32(bound.data() + 4 * i);
  const uint32_t k5 = 7919u * 5u;
  for (uint32_t f = 0; f < 24576; ++f) a.base5[f & 7] += f + k5;
  a.n = ds_.n;
  a.row = layout_.row;
  for (int i = 0; i < 4; ++i) {
    a.conv_at[i] = layout_.conv_at[i];
    a.conv_nw[i] = layout_.conv_nw[i];
    a.conv_wide[i] = layout_.conv_wide[i];
  }
  a.d5_at = layout_.d5_at;
  a.x5_at = layout_.x5_at;
  a.d6_at = layout_.d6_at;
  a.x6_at = layout_.x6_at;
  a.mask_at = layout_.mask_at;
  a.esc_at = layout_.esc_at;
  a.escmask_at = layout_.escmask_at;
  uint32_t maxh = kMaxHits;
  if (subset_) {
    // xm_neb_sub2 (compacted, 8 nonces per thread) unless XM_NEB_SUBK=1 asks for the one-nonce-per-thread kernel
    static const bool old_sub = [] {
      const char* e = std::getenv("XM_NEB_SUBK");
      return e && e[0] == '1';
    }();
    gpu::DevPtr d_evals = d_hits_ + 4 * (1 + kMaxHits);
    void* sargs[] = {&a, &d_rank_, &d_tab_, &d_l6_, &actives_, &start, &d_hits_, &maxh, &count, &d_evals};
    std::vector<uint32_t> found(1 + kMaxHits);
    uint32_t ev = 0;
    if (!dev_.memset(d_hits_, 0, 4) || !dev_.memset(d_evals, 0, 4) ||
        !(old_sub ? dev_.launch("xm_neb_sub", (count + 255) / 256, 1, 1, 256, 1, 1, 0, sargs)
                  : dev_.launch("xm_neb_sub2", (count + 2047) / 2048, 1, 1, 256, 1, 1, 0, sargs)) || !dev_.wait() ||
        !dev_.download(found.data(), d_hits_, found.size() * 4) || !dev_.download(&ev, d_evals, 4)) {
      err = dev_.last_error();
      return false;
    }
    if (evaluated) *evaluated = ev;
    const uint32_t nh = std::min(found[0], kMaxHits);
    nonces.assign(found.begin() + 1, found.begin() + 1 + nh);
    return true;
  }
  gpu::DevPtr d_off = d_rows_ + layout_.rowoff_at;
  void* args_v3[] = {&a, &d_rows_, &d_off, &start, &d_hits_, &maxh, &count};
  void* args_v2[] = {&a, &d_rows_, &start, &d_hits_, &maxh, &count};
  void** args = layout_.v3 ? args_v3 : args_v2;
  std::vector<uint32_t> found(1 + kMaxHits);
  if (!dev_.memset(d_hits_, 0, 4) ||
      !dev_.launch(layout_.v3 ? "xm_neb_mine9" : layout_.compact ? "xm_neb_mine8" : "xm_neb_mine",
                   layout_.v3 ? (count + 32 * kWarps - 1) / (32 * kWarps) : (count + kWarps - 1) / kWarps, 1, 1, 32 * kWarps, 1, 1, 0, args) || !dev_.wait() ||
      !dev_.download(found.data(), d_hits_, found.size() * 4)) {
    err = dev_.last_error();
    return false;
  }
  const uint32_t n = std::min(found[0], kMaxHits);
  nonces.assign(found.begin() + 1, found.begin() + 1 + n);
  return true;
}

double Engine::iterate(uint32_t batch, std::vector<Share>& shares, std::string& err) {
  // The subset kernel skips ~2/3 of the nonces and a launch of 2^20 lasts under 1 ms, so launch overhead dominated
  // (9070 XT TESS: 2^20 524 MH/s, 2^22 847, 2^24 955): scan 16x the batch there, at most 2^24.
  if (subset_) batch = uint32_t(std::min<uint64_t>(uint64_t(batch) << 4, 1ull << 24));
  if (!have_job_ || !have_model_) {
    err = "no job";
    return 0;
  }
  if (!have_header_ || next_nonce_ + batch > 0x100000000ull) {
    En2 en2;
    uint32_t time = 0;
    if (!roller_->next(en2, time)) {
      err = "the job's extranonce and time space is exhausted";
      have_job_ = false;
      return 0;
    }
    header_ = header(job_, body_root(job_, en2), time, 0);
    cur_en2_ = en2;
    cur_time_ = time;
    next_nonce_ = 0;
    have_header_ = true;
  }
  std::vector<uint32_t> hits;
  uint32_t evaluated = batch;
  if (!scan(header_, uint32_t(next_nonce_), batch, job_.pool_target, hits, err, &evaluated)) return 0;
  next_nonce_ += batch;
  for (uint32_t nonce : hits) {
    auto h = header_;
    std::memcpy(h.data() + 76, &nonce, 4);
    const auto key = blake3::hash(h.data(), 80);
    const Attempt at = attempt(model_, ds_, key.data());
    if (!ticket_le(at.ticket, job_.pool_target.data())) {
      ++cpu_rejects_;
      continue;
    }
    Share s;
    s.job_id = job_.id;
    s.en2 = cur_en2_;
    s.time = cur_time_;
    s.nonce = nonce;
    s.ticket = at.ticket;
    s.is_block = ticket_le(at.ticket, job_.target.data());
    s.work = share_work_;
    shares.push_back(s);
  }
  return evaluated;  // the attempts actually evaluated (subset mode skips the others)
}

}  // namespace xm::neb
