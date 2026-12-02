#include "algo/selftest.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "algo/autolykos/autolykos_gpu.hpp"
#include "algo/blake2b/blake2b_gpu.hpp"
#include "algo/etchash/etchash_gpu.hpp"
#include "algo/fishhash/fishhash_gpu.hpp"
#include "algo/kawpow/kawpow_gpu.hpp"
#include "algo/quantus/quantus_gpu.hpp"
#include "algo/xelis/xelis_gpu.hpp"
#include "algo/qhash/qhash_gpu.hpp"
#include "algo/nexa/nexa_gpu.hpp"
#include "algo/beam/beam_gpu.hpp"
#include "algo/c29/c29_gpu.hpp"
#include "algo/neb/dataset.hpp"
#include "algo/neb/neb_gpu.hpp"
#include "algo/neb/subset.hpp"
#include "algo/noid/noid_gpu.hpp"
#include "algo/octopus/octopus_gpu.hpp"
#include "algo/pearl/pearl_gpu.hpp"
#include "algo/registry.hpp"
#include "core/console.hpp"
#include "crypto/secp256k1.hpp"
#include "crypto/sha256.hpp"
#include "gpu/kernels.hpp"

namespace xm {

namespace {

// Pipeline check: the xm_smoke kernel against the same expression on the CPU.
bool smoke(gpu::Device& dev, std::string& detail) {
  if (!gpu::load_kernels(dev, "smoke", detail)) return false;
  const unsigned n = 1u << 20;
  std::vector<unsigned> a(n), b(n), out(n, 0), want(n);
  uint32_t x = 12345;
  for (unsigned i = 0; i < n; ++i) {
    x = x * 1664525u + 1013904223u;
    a[i] = x;
    b[i] = x >> 7;
    want[i] = a[i] * b[i] + (i ^ 0x5a5a5a5au);
  }
  size_t bytes = n * sizeof(unsigned);
  gpu::DevPtr da = dev.alloc(bytes), db = dev.alloc(bytes), dout = dev.alloc(bytes);
  bool ok = da && db && dout && dev.upload(da, a.data(), bytes) && dev.upload(db, b.data(), bytes) &&
            dev.memset(dout, 0, bytes);
  unsigned nn = n;
  void* args[] = {&da, &db, &dout, &nn};
  auto t0 = std::chrono::steady_clock::now();
  ok = ok && dev.launch("xm_smoke", (n + 255) / 256, 1, 1, 256, 1, 1, 0, args) && dev.sync() &&
       dev.download(out.data(), dout, bytes);
  double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  dev.free(da);
  dev.free(db);
  dev.free(dout);
  if (!ok) {
    detail = dev.last_error();
    return false;
  }
  unsigned bad = 0;
  for (unsigned i = 0; i < n; ++i) bad += out[i] != want[i];
  char buf[96];
  std::snprintf(buf, sizeof buf, "%u/%u words match (%.1f ms)", n - bad, n, ms);
  detail = buf;
  return bad == 0;
}

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// Pearl: one 1024 x 1024 x 8192 pass with a target every tile meets. The engine re-computes each reported tile's
// transcript on the CPU (host matrices + CPU noise), so this checks noise, GEMM, fold and hash against the reference.
bool pearl_check(gpu::Device& dev, std::string& detail) {
  pearl::Engine eng(dev, 1024, 1024, 0x5e1f7e57);
  pearl::Job job;
  job.id = "selftest";
  for (int i = 0; i < 76; ++i) job.header[i] = static_cast<uint8_t>(i * 37 + 11);
  job.share_nbits = 0x2000ffff;  // 2^248: the bound saturates, so every tile is a share
  auto t0 = std::chrono::steady_clock::now();
  std::vector<pearl::Share> shares;
  if (!eng.init(detail) || !eng.set_job(job, detail) || eng.iterate(shares, detail) == 0) return false;
  char buf[128];
  std::snprintf(buf, sizeof buf, "%zu tiles match the CPU reference, %llu mismatches (%.0f ms)", shares.size(),
                static_cast<unsigned long long>(eng.cpu_rejects()), ms_since(t0));
  detail = buf;
  return !shares.empty() && eng.cpu_rejects() == 0;
}

// Parano1d: 2^18 nonces of a known-answer header against target 2^246 (about 256 hits expected). Every GPU hit is
// re-hashed with the CPU reference digest.
bool noid_check(gpu::Device& dev, std::string& detail) {
  noid::Engine eng(dev, 0x5e1f7e57);
  noid::Job job;
  job.id = "selftest";
  for (int i = 0; i < 16; ++i) job.fields[i] = {0x9e3779b97f4a7c15ull * (i + 1), 0xbf58476d1ce4e5b9ull ^ uint64_t(i)};
  job.share_target[30] = 0x40;
  job.nonce_prefix = 0x0123456789abcdefull;
  auto t0 = std::chrono::steady_clock::now();
  std::vector<noid::Share> shares;
  if (!eng.init(detail) || !eng.set_job(job, detail) || eng.iterate(1u << 18, shares, detail) == 0) return false;
  char buf[128];
  std::snprintf(buf, sizeof buf, "%zu hits verified by the CPU reference, %llu rejected (%.0f ms)", shares.size(),
                static_cast<unsigned long long>(eng.cpu_rejects()), ms_since(t0));
  detail = buf;
  return shares.size() >= 128 && shares.size() <= 512 && eng.cpu_rejects() == 0;
}

// NEB: for each model (initial, all 7, all -8, alternating on the synthetic test dataset, and both slots of
// neb-datasets.bin when it is next to the executable), the GPU hit set of 1,024 nonces at bounds taken at five ranks of
// the CPU reference tickets equals the CPU set, and 4 exact-ticket bounds hit while ticket - 1 does not.
bool neb_check(gpu::Device& dev, std::string& detail) {
  auto t0 = std::chrono::steady_clock::now();
  neb::Engine eng(dev, 0x0eb5e1f7);
  if (!eng.init(detail)) return false;
  constexpr uint32_t kN = 1024;
  const auto syn = neb::synthetic_dataset(2048);
  struct Case {
    std::string name;
    neb::DatasetView ds;
    neb::Model m;
  };
  std::vector<Case> cases;
  const neb::DatasetView sv{syn.data(), 2048};
  {
    Case c{"initial", sv, {}};
    uint8_t seed[32] = {9};
    neb::init_model(seed, c.m);
    cases.push_back(c);
    const char* names[3] = {"all 7", "all -8", "alternating"};
    for (int x = 0; x < 3; ++x) {
      Case e{names[x], sv, {}};
      for (int f = 0; f < neb::kWeights; ++f) e.m.w[f] = int8_t(x == 0 ? 7 : x == 1 ? -8 : (f % 2 ? 7 : -8));
      cases.push_back(e);
    }
  }
  neb::Datasets real;
  std::string why;
  if (real.load(neb::default_dataset_path(), why))
    for (int s = 0; s < 2; ++s) {
      Case c{s ? "TESS slot" : "Kepler slot", {}, {}};
      real.view(s, c.ds);
      uint8_t seed[32] = {uint8_t(s + 1)};
      neb::init_model(seed, c.m);
      cases.push_back(c);
    }
  std::array<uint8_t, 80> header{};
  for (int i = 0; i < 80; ++i) header[i] = uint8_t(i * 37 + 11);
  auto le = [](const neb::H32& a, const neb::H32& b) {
    for (int i = 31; i >= 0; --i)
      if (a[i] != b[i]) return a[i] < b[i];
    return true;
  };
  for (const auto& c : cases) {
    if (!eng.set_model(c.m, c.ds, detail)) return false;
    std::vector<neb::H32> t(kN);
    for (uint32_t k = 0; k < kN; ++k) {
      auto h = header;
      std::memcpy(h.data() + 76, &k, 4);
      const auto key = blake3::hash(h.data(), 80);
      t[k] = neb::attempt(c.m, c.ds, key.data()).ticket;
    }
    auto sorted = t;
    std::sort(sorted.begin(), sorted.end(), [&](const neb::H32& a, const neb::H32& b) { return le(a, b) && a != b; });
    for (uint32_t rank : {0u, 3u, 50u, 255u, kN - 1}) {
      std::vector<uint32_t> got;
      if (!eng.scan(header, 0, kN, sorted[rank], got, detail)) return false;
      std::vector<uint32_t> want;
      for (uint32_t k = 0; k < kN; ++k)
        if (le(t[k], sorted[rank])) want.push_back(k);
      std::sort(got.begin(), got.end());
      if (got != want) {
        detail = c.name + ": " + std::to_string(got.size()) + " GPU hits instead of " + std::to_string(want.size()) +
                 " at rank " + std::to_string(rank) + " (1 wrong results)";
        return false;
      }
    }
    for (uint32_t k = 0; k < 4; ++k) {
      neb::H32 below = t[k];
      int i = 0;
      while (i < 32 && below[i] == 0) below[i++] = 0xFF;
      if (i < 32) below[i]--;
      std::vector<uint32_t> at, under;
      if (!eng.scan(header, k, 1, t[k], at, detail) || !eng.scan(header, k, 1, below, under, detail)) return false;
      if (at.size() != 1 || !under.empty()) {
        detail = c.name + ": exact ticket of nonce " + std::to_string(k) + " (1 wrong results)";
        return false;
      }
    }
  }
  // The subset kernel (kernels/neb/neb_sub.h) evaluates only the nonces with at most 2 distinct active samples: over
  // 2^18 nonces (2^11 on real TESS data) its hits must equal the CPU's among exactly those nonces, and its evaluated count must be exact. The
  // model has layer-5 rows 2-31 saturated and rows 0-1 alternating +-1 (about half the samples active, so about 0.2%
  // of the nonces qualify, with K = 0, 1 and 2 all present).
  std::vector<Case> sub;
  {
    Case c{"subset synthetic", sv, {}};
    uint8_t seed[32] = {9};
    neb::init_model(seed, c.m);
    for (int o = 0; o < 32; ++o)
      for (int q = 0; q < 768; ++q) c.m.w[1360 + o * 768 + q] = int8_t(o >= 2 ? 7 : ((q & 1) ? 1 : -1));
    sub.push_back(c);
    neb::DatasetView tess;
    if (real.count() > 1 && real.view(1, tess)) {
      // on real data the active fraction depends on the model: row 0 of layer 5 alternating +-1, row 1 alternating
      // on its first m inputs and saturated on the rest, rows 2-31 saturated; take the first m (doubling) that leaves
      // at least 5% of the samples active (on the 2026-11 TESS data: m = 256, 8% active, 87% of the nonces evaluable,
      // a quarter of them with K = 2; 2^11 nonces keep the CPU side short)
      for (int m = 8; m <= 768; m *= 2) {
        Case r{"subset TESS", tess, c.m};
        for (int q = 0; q < 768; ++q) r.m.w[1360 + 768 + q] = int8_t(q >= m ? 7 : ((q & 1) ? 1 : -1));
        uint32_t na = 0, ns = 0;
        for (uint32_t i = 0; i < tess.n; i += 7, ++ns)
          na += neb::sample_parts(r.m, tess.rec + size_t(i) * neb::kRecord).active;
        const double ef = neb::eval_fraction(double(na) / double(ns));
        if (double(na) >= 0.05 * double(ns) && ef >= 0.02) {
          sub.push_back(r);
          break;
        }
      }
    }
  }
  eng.set_subset_policy(1);
  size_t evaluated_total = 0;
  for (const auto& c : sub) {
    if (!eng.set_model(c.m, c.ds, detail)) return false;
    std::vector<int8_t> active(c.ds.n);
    for (uint32_t i = 0; i < c.ds.n; ++i) active[i] = neb::sample_parts(c.m, c.ds.rec + size_t(i) * neb::kRecord).active;
    const uint32_t kS = c.ds.n == sv.n ? 1u << 18 : 1u << 11;
    std::vector<uint32_t> ev;
    std::vector<neb::H32> tk;
    for (uint32_t k = 0; k < kS; ++k) {
      auto h = header;
      std::memcpy(h.data() + 76, &k, 4);
      const auto key = blake3::hash(h.data(), 80);
      uint32_t idx[neb::kNb];
      neb::indices(key.data(), c.ds.n, idx);
      int na = 0;
      uint32_t first = 0;
      bool dup = false;
      for (int b = 0; b < neb::kNb; ++b)
        if (active[idx[b]]) {
          if (na == 1 && idx[b] == first) dup = true;
          if (na == 0) first = idx[b];
          ++na;
        }
      if (na > 2 || dup) continue;
      ev.push_back(k);
      tk.push_back(neb::attempt(c.m, c.ds, key.data()).ticket);
    }
    evaluated_total += ev.size();
    if (ev.size() < 8) {
      detail = c.name + ": only " + std::to_string(ev.size()) + " evaluable nonces (1 wrong results)";
      return false;
    }
    auto sorted = tk;
    std::sort(sorted.begin(), sorted.end(), [&](const neb::H32& a, const neb::H32& b) { return le(a, b) && a != b; });
    for (size_t rank : {size_t(0), size_t(3), std::min(sorted.size() / 2, size_t(1000)), std::min(sorted.size() - 1, size_t(4000))}) {
      std::vector<uint32_t> got, want;
      uint32_t evaluated = 0;
      if (!eng.scan(header, 0, kS, sorted[rank], got, detail, &evaluated)) return false;
      for (size_t i = 0; i < ev.size(); ++i)
        if (le(tk[i], sorted[rank])) want.push_back(ev[i]);
      std::sort(got.begin(), got.end());
      if (got != want || evaluated != ev.size()) {
        detail = c.name + ": " + std::to_string(got.size()) + " GPU hits instead of " + std::to_string(want.size()) +
                 ", " + std::to_string(evaluated) + " evaluated instead of " + std::to_string(ev.size()) +
                 " (1 wrong results)";
        return false;
      }
    }
  }
  eng.set_subset_policy(0);
  char buf[160];
  std::snprintf(buf, sizeof buf, "%zu models x %u nonces, %zu subset models (%zu evaluable nonces) equal to the CPU (%.0f ms)",
                cases.size(), kN, sub.size(), evaluated_total, ms_since(t0));
  detail = buf;
  return true;
}

// NEB + Pearl swap: both engines on one GPU, initialised as the swap mode does (Pearl's kernels load in place of NEB's,
// which are then added back). A NEB subset scan of 2^16 nonces against a bound every attempt meets must report
// exactly the evaluated nonces, and a Pearl pass must still match the CPU.
bool swap_check(gpu::Device& dev, std::string& detail) {
  auto t0 = std::chrono::steady_clock::now();
  neb::Engine neb_eng(dev, 0x5a9e1f7);
  pearl::Engine prl(dev, 1024, 1024, 0x5e1f7e57);
  if (!neb_eng.init(detail) || !prl.init(detail)) return false;
  if (!gpu::add_kernels(dev, "neb", detail)) return false;
  const auto syn = neb::synthetic_dataset(2048);
  const neb::DatasetView sv{syn.data(), 2048};
  neb::Model m;
  uint8_t seed[32] = {9};
  neb::init_model(seed, m);
  for (int o = 0; o < 32; ++o)
    for (int q = 0; q < 768; ++q) m.w[1360 + o * 768 + q] = int8_t(o >= 2 ? 7 : ((q & 1) ? 1 : -1));
  neb_eng.set_subset_policy(1);
  if (!neb_eng.set_model(m, sv, detail)) return false;
  std::array<uint8_t, 80> header{};
  for (int i = 0; i < 80; ++i) header[i] = uint8_t(i * 29 + 5);
  neb::H32 all;
  all.fill(0xff);
  std::vector<uint32_t> got;
  uint32_t evaluated = 0;
  if (!neb_eng.scan(header, 0, 1u << 16, all, got, detail, &evaluated)) return false;
  if (got.size() != evaluated || evaluated == 0) {
    detail = "NEB next to Pearl: " + std::to_string(got.size()) + " hits for " + std::to_string(evaluated) +
             " evaluated attempts (1 wrong results)";
    return false;
  }
  pearl::Job job;
  job.id = "selftest";
  for (int i = 0; i < 76; ++i) job.header[i] = static_cast<uint8_t>(i * 37 + 11);
  job.share_nbits = 0x2000ffff;
  std::vector<pearl::Share> shares;
  if (!prl.set_job(job, detail) || prl.iterate(shares, detail) == 0) return false;
  if (shares.empty() || prl.cpu_rejects()) {
    detail = "Pearl next to NEB: " + std::to_string(prl.cpu_rejects()) + " tiles differ from the CPU (1 wrong results)";
    return false;
  }
  char buf[128];
  std::snprintf(buf, sizeof buf, "NEB subset (%u attempts) and Pearl (%zu tiles) on one GPU (%.0f ms)", evaluated,
                shares.size(), ms_since(t0));
  detail = buf;
  return true;
}

// BLAKE2b: 2^24 nonces of a random header against target 2^240 (about 256 hits expected). Every GPU hit is re-hashed
// with the CPU reference digest.
bool blake2b_check(gpu::Device& dev, std::string& detail) {
  b2b::Engine eng(dev, 0xb2b5e1f7);
  b2b::Job job;
  job.id = "selftest";
  for (size_t i = 0; i < job.prevhash.size(); ++i) job.prevhash[i] = static_cast<uint8_t>(i * 37 + 11);
  for (size_t i = 0; i < job.coinb1.size(); ++i) job.coinb1[i] = static_cast<uint8_t>(i * 91 + 5);
  job.ntime[0] = 0x5a;
  job.share_target[30] = 0x01;
  auto t0 = std::chrono::steady_clock::now();
  std::vector<b2b::Share> shares;
  if (!eng.init(detail) || !eng.set_job(job, detail) || eng.iterate(1u << 24, shares, detail) == 0) return false;
  char buf[128];
  std::snprintf(buf, sizeof buf, "%zu hits verified by the CPU reference, %llu rejected (%.0f ms)", shares.size(),
                static_cast<unsigned long long>(eng.cpu_rejects()), ms_since(t0));
  detail = buf;
  return shares.size() >= 128 && shares.size() <= 512;
}

// Quantus: 2^20 nonces of a fixed header against target 2^500 (about 256 hits expected). Every GPU hit is re-hashed
// with the CPU reference.
bool quantus_check(gpu::Device& dev, std::string& detail) {
  qtc::Engine eng(dev, 0x97a5e1f7);
  qtc::Job job;
  job.id = "selftest";
  for (size_t i = 0; i < job.mining_hash.size(); ++i) job.mining_hash[i] = static_cast<uint8_t>(i * 29 + 7);
  job.extranonce = {0xa1, 0xb2, 0xc3, 0xd4};
  job.share_target[1] = 0x10;
  auto t0 = std::chrono::steady_clock::now();
  std::vector<qtc::Share> shares;
  if (!eng.init(detail) || !eng.set_job(job, detail) || eng.iterate(1u << 20, shares, detail) == 0) return false;
  char buf[128];
  std::snprintf(buf, sizeof buf, "%zu hits verified by the CPU reference, %llu rejected (%.0f ms)", shares.size(),
                static_cast<unsigned long long>(eng.cpu_rejects()), ms_since(t0));
  detail = buf;
  return shares.size() >= 128 && shares.size() <= 512;
}

// ProgPoW family (KawPow, FiroPow, Epic ProgPoW 0.9.2, ProgPowZ): epoch 0 (a 1-1.5 GB DAG generated on the GPU), one period's program compiled at run time, 2^20 nonces against
// a 2^-12 target (about 256 hits). Every GPU hit is re-hashed with the CPU reference (light cache).
bool progpow_check(gpu::Device& dev, std::string& detail, const kawpow::Variant& v, int height, int force_nt = -1) {
  kawpow::Engine eng(dev, 0x6a77e1f7, v);
  eng.force_dag_nt(force_nt);
  kawpow::Job job;
  job.id = "selftest";
  job.height = height;
  uint8_t* h = reinterpret_cast<uint8_t*>(job.header.data());
  for (int i = 0; i < 32; ++i) h[i] = static_cast<uint8_t>(i * 53 + 3);
  reinterpret_cast<uint8_t*>(job.target.data())[1] = 0x10;
  job.nonce_prefix = 0xabcdefull << 40;
  job.prefix_bits = 24;
  auto t0 = std::chrono::steady_clock::now();
  std::vector<kawpow::Share> shares;
  if (!eng.init(detail) || !eng.set_job(job, detail)) return false;
  const double setup = ms_since(t0);
  t0 = std::chrono::steady_clock::now();
  if (eng.iterate(1u << 20, shares, detail) == 0) return false;
  char buf[160];
  std::snprintf(buf, sizeof buf, "%zu hits verified by the CPU reference, %llu rejected (DAG + compile %.0f ms, %.0f ms)",
                shares.size(), static_cast<unsigned long long>(eng.cpu_rejects()), setup, ms_since(t0));
  detail = buf;
  return shares.size() >= 128 && shares.size() <= 256 && eng.cpu_rejects() == 0;
}
// RDNA4 mines DAGs of 3.5 GB and more with non-temporal DAG loads, which the epoch-0 DAG never selects: KawPow also runs
// once with them forced, so that program variant is checked too.
bool kawpow_check(gpu::Device& dev, std::string& d) {
  if (!progpow_check(dev, d, kawpow::kKawpow, 1234)) return false;
  if (!kawpow::nt_amd(dev.info())) return true;
  std::string d2;
  const bool ok = progpow_check(dev, d2, kawpow::kKawpow, 1234, 1);
  d += "; non-temporal DAG loads: " + d2;
  return ok;
}
bool evrmore_check(gpu::Device& dev, std::string& d) { return progpow_check(dev, d, kawpow::kEvrprogpow, 1234); }
bool meowpow_check(gpu::Device& dev, std::string& d) { return progpow_check(dev, d, kawpow::kMeowpow, 1234); }
bool firopow_check(gpu::Device& dev, std::string& d) { return progpow_check(dev, d, kawpow::kFiropow, 1234); }
bool epic_check(gpu::Device& dev, std::string& d) { return progpow_check(dev, d, kawpow::kProgpow092, 1234); }
bool zano_check(gpu::Device& dev, std::string& d) { return progpow_check(dev, d, kawpow::kProgpowZ, 1234); }

// Etchash: epoch 0 (1 GB DAG), 2^20 nonces against a 2^-12 target (about 256 hits), every hit re-hashed on the CPU.
bool etchash_check(gpu::Device& dev, std::string& detail) {
  etchash::Engine eng(dev, 0xe7c5e1f7);
  etchash::Job job;
  job.id = "selftest";
  job.height = 1234;
  uint8_t* h = reinterpret_cast<uint8_t*>(job.header.data());
  for (int i = 0; i < 32; ++i) h[i] = static_cast<uint8_t>(i * 41 + 9);
  reinterpret_cast<uint8_t*>(job.target.data())[1] = 0x10;
  job.nonce_prefix = 0x0f57ull << 48;
  job.prefix_bits = 16;
  auto t0 = std::chrono::steady_clock::now();
  std::vector<etchash::Share> shares;
  if (!eng.init(detail) || !eng.set_job(job, detail)) return false;
  const double setup = ms_since(t0);
  t0 = std::chrono::steady_clock::now();
  if (eng.iterate(1u << 20, shares, detail) == 0) return false;
  char buf[160];
  std::snprintf(buf, sizeof buf, "%zu hits verified by the CPU reference, %llu rejected (DAG + compile %.0f ms, %.0f ms)",
                shares.size(), static_cast<unsigned long long>(eng.cpu_rejects()), setup, ms_since(t0));
  detail = buf;
  return shares.size() >= 128 && shares.size() <= 256 && eng.cpu_rejects() == 0;
}

// Autolykos v2: a small height (N = 2^26, a 2 GB table built on the GPU) and 4096 consecutive nonces against
// b = 2^251 (about 128 hits). Every nonce is also hashed on the CPU: the GPU must report exactly the CPU's hits.
bool autolykos_check(gpu::Device& dev, std::string& detail) {
  autolykos::Engine eng(dev, 0xa1c5e1f7);
  autolykos::Job job;
  job.id = "selftest";
  job.height = 500000;
  for (int i = 0; i < 32; ++i) job.msg[i] = static_cast<uint8_t>(i * 37 + 5);
  job.b[0] = 0x08;  // about 128 hits: below the 256-candidate buffer
  job.nonce_prefix = 0xdf26ull << 48;
  job.prefix_bits = 16;
  auto t0 = std::chrono::steady_clock::now();
  std::vector<autolykos::Share> shares;
  if (!eng.init(detail) || !eng.set_job(job, detail)) return false;
  const double setup = ms_since(t0);
  t0 = std::chrono::steady_clock::now();
  const uint64_t first = eng.next_nonce();
  if (eng.iterate(4096, shares, detail) == 0) return false;
  size_t want = 0, missing = 0;
  for (uint64_t k = 0; k < 4096; ++k) {
    if (!autolykos::less_than(autolykos::hit(job.msg, first + k, job.height), job.b)) continue;
    ++want;
    bool got = false;
    for (const auto& s : shares) got = got || s.nonce == first + k;
    missing += !got;
  }
  char buf[200];
  std::snprintf(buf, sizeof buf, "%zu of %zu CPU hits found in 4096 nonces, %llu wrong (table + compile %.0f ms, %.0f ms)",
                shares.size(), want, static_cast<unsigned long long>(eng.cpu_rejects()), setup, ms_since(t0));
  detail = buf;
  return want >= 64 && missing == 0 && shares.size() == want && eng.cpu_rejects() == 0;
}

// Octopus: stage 0 (a 4 GB DAG) and 1024 consecutive nonces (32 nonce groups) against a 2^-4 boundary (about 64
// hits). Every nonce is also hashed on the CPU: the GPU must report exactly the CPU's hits.
bool octopus_check(gpu::Device& dev, std::string& detail) {
  octopus::Engine eng(dev, 0x0c75e1f7);
  octopus::Job job;
  job.id = "selftest";
  job.height = 1234;
  uint8_t* h = reinterpret_cast<uint8_t*>(job.header.data());
  for (int i = 0; i < 32; ++i) h[i] = static_cast<uint8_t>(i * 29 + 3);
  reinterpret_cast<uint8_t*>(job.boundary.data())[0] = 0x10;
  auto t0 = std::chrono::steady_clock::now();
  if (!eng.init(detail) || !eng.set_job(job, detail)) return false;
  const double setup = ms_since(t0);
  const auto light = octopus::make_light(0);
  // Three batches of 2048 (the matrix path's unit): the first computes its own polynomial values, the second uses the
  // values computed ahead during the first, the third follows a job change (new header, values recomputed).
  size_t want = 0, missing = 0, got_total = 0;
  double gpu_ms = 0;
  for (int b = 0; b < 3; ++b) {
    if (b == 2) {
      h[0] ^= 0x5a;
      if (!eng.set_job(job, detail)) return false;
    }
    octopus::Points pts;
    octopus::make_points(job.header, pts);
    std::vector<octopus::Share> shares;
    const uint64_t first = eng.next_nonce();
    t0 = std::chrono::steady_clock::now();
    if (eng.iterate(2048, shares, detail) == 0) return false;
    gpu_ms += ms_since(t0);
    for (uint64_t k = 0; k < 2048; ++k) {
      if (!octopus::below(octopus::hash(*light, pts, job.header, first + k), job.boundary)) continue;
      ++want;
      bool got = false;
      for (const auto& s : shares) got = got || s.nonce == first + k;
      missing += !got;
    }
    got_total += shares.size();
  }
  char buf[200];
  std::snprintf(buf, sizeof buf,
                "%zu of %zu CPU hits found in 3 x 2048 nonces, %llu wrong (DAG + compile %.0f ms, %.0f ms)", got_total,
                want, static_cast<unsigned long long>(eng.cpu_rejects()), setup, gpu_ms);
  detail = buf;
  return want >= 96 && missing == 0 && got_total == want && eng.cpu_rejects() == 0;
}

// FishHash / KarlsenHashV2: the fixed 4.5 GB dataset and 256 consecutive nonces against a 2^-3 target (about 32
// hits). Every nonce is also hashed on the CPU: the GPU must report exactly the CPU's hits.
bool fish_check(gpu::Device& dev, std::string& detail, fishhash::Variant v) {
  const bool iron = v == fishhash::Variant::Iron;
  fishhash::Engine eng(dev, 0xf15e1f7, v);
  fishhash::Job job;
  job.id = "selftest";
  for (int i = 0; i < 180; ++i) job.header[i] = static_cast<uint8_t>(i * 29 + 3);
  for (int i = 0; i < 32; ++i) job.pre_pow[i] = static_cast<uint8_t>(i * 41 + 9);
  job.timestamp = 5435345234ull;
  job.target[iron ? 0 : 31] = 0x20;
  job.nonce_prefix = 0x0766ull << 48;
  job.prefix_bits = 16;
  auto t0 = std::chrono::steady_clock::now();
  std::vector<fishhash::Share> shares;
  if (!eng.init(detail) || !eng.set_job(job, detail)) return false;
  const double setup = ms_since(t0);
  t0 = std::chrono::steady_clock::now();
  const uint64_t first = eng.next_nonce();
  if (eng.iterate(256, shares, detail) == 0) return false;
  const double gpu_ms = ms_since(t0);
  const auto light = fishhash::make_light();
  size_t want = 0, missing = 0;
  for (uint64_t k = 0; k < 256; ++k) {
    const uint64_t n = first + k;
    fishhash::Bytes32 h;
    if (iron) {
      uint8_t header[180];
      std::memcpy(header, job.header, 172);
      for (int b = 0; b < 8; ++b) header[172 + b] = static_cast<uint8_t>(n >> (56 - 8 * b));
      h = fishhash::iron_hash(*light, header, 180);
    } else {
      h = fishhash::karlsen_hash(*light, job.pre_pow, job.timestamp, n);
    }
    if (!(iron ? fishhash::be_less_equal(h, job.target) : fishhash::le_less_equal(h, job.target))) continue;
    ++want;
    bool got = false;
    for (const auto& s : shares) got = got || s.nonce == n;
    missing += !got;
  }
  char buf[200];
  std::snprintf(buf, sizeof buf, "%zu of %zu CPU hits found in 256 nonces, %llu wrong (dataset + compile %.0f ms, %.0f ms)",
                shares.size(), want, static_cast<unsigned long long>(eng.cpu_rejects()), setup, gpu_ms);
  detail = buf;
  return want >= 12 && missing == 0 && shares.size() == want && eng.cpu_rejects() == 0;
}
bool fishhash_check(gpu::Device& dev, std::string& d) { return fish_check(dev, d, fishhash::Variant::Iron); }
bool karlsen_check(gpu::Device& dev, std::string& d) { return fish_check(dev, d, fishhash::Variant::Karlsen); }

// XelisHash v3: 256 consecutive nonces (256 scratchpads) against difficulty 8 (about 32 hits). Every nonce is also
// hashed on the CPU: the GPU must report exactly the CPU's hits.
bool xelis_check(gpu::Device& dev, std::string& detail) {
  xelis::Engine eng(dev, 0x8e15e1f7, 256);
  xelis::Job job;
  job.id = "selftest";
  for (int i = 0; i < xelis::kInputSize; ++i) job.work.bytes[i] = static_cast<uint8_t>(i * 29 + 3);
  job.difficulty = 8;
  auto t0 = std::chrono::steady_clock::now();
  std::vector<xelis::Share> shares;
  if (!eng.init(detail) || !eng.set_job(job, detail)) return false;
  const double setup = ms_since(t0);
  t0 = std::chrono::steady_clock::now();
  const uint64_t first = eng.next_nonce();
  if (eng.iterate(shares, detail) == 0) return false;
  const double gpu_ms = ms_since(t0);
  std::vector<uint64_t> scratch;
  size_t want = 0, missing = 0;
  for (uint64_t k = 0; k < eng.threads(); ++k) {
    xelis::Work w = job.work;
    w.set_nonce(first + k);
    if (!xelis::meets_difficulty(xelis::hash(w.bytes, xelis::kInputSize, scratch), job.difficulty)) continue;
    ++want;
    bool got = false;
    for (const auto& s : shares) got = got || s.nonce == first + k;
    missing += !got;
  }
  char buf[200];
  std::snprintf(buf, sizeof buf, "%zu of %zu CPU hits found in %u nonces, %llu wrong (compile %.0f ms, %.0f ms)",
                shares.size(), want, eng.threads(), static_cast<unsigned long long>(eng.cpu_rejects()), setup, gpu_ms);
  detail = buf;
  return want >= 12 && missing == 0 && shares.size() == want && eng.cpu_rejects() == 0;
}

// QHash: 2^18 consecutive nonces against difficulty 2^-19 (about 30 hits), every nonce also hashed on the CPU. The
// double kernel must report exactly the CPU's hits; the float kernel (the default) may miss a hit whose Q15 rounding
// differs (~0.7% of hashes) but must never report a wrong one.
bool qhash_one(gpu::Device& dev, int precision, std::string& detail) {
  qhash::Engine eng(dev, 0x5a17c0de, 1u << 18, precision);
  qhash::Job job;
  job.id = "selftest";
  for (int i = 0; i < 50; ++i) job.tpl.coinb1.push_back(static_cast<uint8_t>(i * 29 + 3));
  for (int i = 0; i < 30; ++i) job.tpl.coinb2.push_back(static_cast<uint8_t>(i * 71 + 1));
  job.tpl.extranonce1 = {1, 2, 3, 4};
  job.tpl.version = 0x20000000;
  job.tpl.nbits = 0x1a0de1e9;
  job.tpl.ntime = 0x6ae35509;
  job.ntime_hex = "6ae35509";
  job.difficulty = 1.0 / 524288;
  auto t0 = std::chrono::steady_clock::now();
  std::vector<qhash::Share> shares;
  if (!eng.init(detail) || !eng.set_job(job, detail)) return false;
  const double setup = ms_since(t0);
  const uint64_t first = eng.next_nonce();
  t0 = std::chrono::steady_clock::now();
  if (eng.iterate(shares, detail) == 0) return false;
  const double gpu_ms = ms_since(t0);
  uint8_t hdr[qhash::kHeaderSize];
  qhash::header(job.tpl, first >> 32, hdr);
  const qhash::Target target = qhash::target_from_difficulty(job.difficulty);
  size_t want = 0, missing = 0;
  for (uint32_t k = 0; k < eng.batch(); ++k) {
    const uint32_t n = uint32_t(first) + k;
    for (int i = 0; i < 4; ++i) hdr[76 + i] = uint8_t(n >> (8 * i));
    if (!qhash::meets(qhash::hash(hdr), target)) continue;
    ++want;
    bool got = false;
    for (const auto& s : shares) got = got || s.nonce == n;
    missing += !got;
  }
  char buf[200];
  std::snprintf(buf, sizeof buf, "%s %zu of %zu CPU hits in %u nonces, %llu wrong (compile %.0f ms, %.1f ms)",
                eng.fp64() ? "fp64" : "fp32", shares.size(), want, eng.batch(),
                static_cast<unsigned long long>(eng.cpu_rejects()), setup, gpu_ms);
  detail = buf;
  const size_t allowed = eng.fp64() ? 0 : 1 + want / 20;
  return want >= 12 && missing <= allowed && shares.size() + missing == want && eng.cpu_rejects() == 0;
}
bool qhash_check(gpu::Device& dev, std::string& detail) {
  std::string a, b;
  const bool ok = qhash_one(dev, 1, a) && qhash_one(dev, 0, b);
  detail = a + (b.empty() ? "" : "; " + b);
  return ok;
}

// NexaPow: mainnet block 300000 (12-byte nonce = extranonce1 | 8 miner bytes) as the first of 512 nonces, every
// powHash and signature compared with the CPU reference (debug dump), then a search launch at an easy difficulty
// whose hits must all pass the CPU check.
bool nexa_check(gpu::Device& dev, std::string& detail) {
  nexa::Engine eng(dev, 0x6e65786100000001ull, 1u << 16);
  nexa::Job job;
  job.id = "selftest";
  const char* hc = "a196578a9aa2f79ef4881a141ca31c18a6e76a6c58c2da4210f8a2b052d98c5d";
  for (int i = 0; i < 32; ++i) job.commitment[i] = uint8_t(std::stoi(std::string(hc + 2 * i, 2), nullptr, 16));
  job.extranonce1 = {0x1c, 0xa2, 0x86, 0xd4};
  job.nbits = 0x1a2ea9a0;
  job.difficulty = 1.0 / 65536;  // ~2^16 hashes per hit
  auto t0 = std::chrono::steady_clock::now();
  if (!eng.init(detail) || !eng.set_job(job, detail)) return false;
  const double setup = ms_since(t0);
  const uint64_t base = 0x63379acefed278aeull;  // block 300000's miner bytes ae78d2fece9a3763, little-endian
  std::vector<uint32_t> out;
  t0 = std::chrono::steady_clock::now();
  uint32_t ncheck = 512;  // developer: XM_NEXA_SELFTEST_N checks more signatures (one launch of that many nonces)
  if (const char* e = std::getenv("XM_NEXA_SELFTEST_N")) ncheck = std::max(256u, uint32_t(std::strtoul(e, nullptr, 10)));
  if (!eng.dump(base, ncheck, out, detail)) return false;
  const double dump_ms = ms_since(t0);
  size_t bad = 0, bad_rx = 0, bad_s = 0, n = out.size() / 24;
  for (size_t k = 0; k < n; ++k) {
    const auto nb = nexa::nonce_bytes(job, base + k);
    nexa::Hash h{};
    const bool ok = nexa::pow_hash(job.commitment, nb.data(), nb.size(), h);
    for (int i = 0; ok && i < 8; ++i) {
      const uint32_t w = uint32_t(h[4 * i]) << 24 | uint32_t(h[4 * i + 1]) << 16 | uint32_t(h[4 * i + 2]) << 8 | h[4 * i + 3];
      if (w != out[24 * k + i]) {
        ++bad;
        if (bad == 1) {
          char b[160];
          std::snprintf(b, sizeof b, "nonce %zu: GPU powHash word %d %08x, CPU %08x (R.x %08x.., s %08x..); ", k, i,
                        out[24 * k + i], w, out[24 * k + 8], out[24 * k + 16]);
          detail += b;
        }
        // which half is wrong: R.x (R = k G) or s (P = x G enters through e)
        const nexa::Hash mh = nexa::mining_hash(job.commitment, nb.data(), nb.size());
        const nexa::Hash h1 = crypto::sha256(mh.data(), 32);
        uint8_t sig[64];
        crypto::secp256k1::schnorr_sign_bch(h1.data(), mh.data(), sig);
        for (int half = 0; half < 2; ++half)
          for (int j = 0; j < 8; ++j) {
            const uint8_t* q = sig + 32 * half + 4 * j;
            if ((uint32_t(q[0]) << 24 | uint32_t(q[1]) << 16 | uint32_t(q[2]) << 8 | q[3]) != out[24 * k + 8 + 8 * half + j]) {
              ++(half ? bad_s : bad_rx);
              break;
            }
          }
        break;
      }
    }
  }
  if (bad) detail += "(R.x wrong in " + std::to_string(bad_rx) + ", s in " + std::to_string(bad_s) + ") ";
  const bool block_ok = out.size() >= 24 && out[0] == 0xe7d6c80cu;  // powHash of block 300000 starts e7d6c80c
  std::vector<nexa::Share> shares;
  t0 = std::chrono::steady_clock::now();
  if (eng.iterate(shares, detail) == 0) return false;
  const double gpu_ms = ms_since(t0);
  char buf[320];
  // The search kernel tests the powHash of both candidate signatures (s = k + e x and e x - k) instead of the R.y
  // quadratic-residue test, so the CPU drops about one candidate per real hit; the signatures above stay exact.
  std::snprintf(buf, sizeof buf, "%zu of %zu signatures match the CPU, block 300000 %s; %zu hits in %u nonces (%llu "
                "other-signature candidates dropped by the CPU) (W %d, setup %.0f ms, %.0f ms + %.0f ms)", n - bad, n,
                block_ok ? "ok" : "WRONG", shares.size(), eng.batch(),
                static_cast<unsigned long long>(eng.cpu_rejects()), eng.window(), setup, dump_ms, gpu_ms);
  detail += buf;
  return bad == 0 && block_ok && !shares.empty();
}

// Cuckaroo29: the graph of a Tari test vector (mining hash 93e43a39.., nonce ab30dc99fd054f57) holds a known 42-cycle
// (tari-project/tari cuckaroo_pow.rs, test_edge_generation_example4); the GPU solver has to find it.
bool c29_check(gpu::Device& dev, std::string& detail) {
  c29::Engine eng(dev, 1);
  auto t0 = std::chrono::steady_clock::now();
  if (!eng.init(detail)) return false;
  const double setup = ms_since(t0);
  c29::Hash mh{};
  const char* hx = "93e43a39b44f0875af830b6fd4cc69a421b1f5f0c5efd1b6c2e16d439bfd238c";
  for (int i = 0; i < 32; ++i) mh[i] = uint8_t(std::stoi(std::string(hx + 2 * i, 2), nullptr, 16));
  const c29::Keys k = c29::sip_keys(mh, 0xab30dc99fd054f57ull);
  std::vector<c29::Proof> proofs;
  c29::SolveStats st;
  t0 = std::chrono::steady_clock::now();
  if (!eng.solve(k, proofs, st, detail)) return false;
  const double solve_ms = ms_since(t0);
  bool known = false;
  for (const auto& pf : proofs) known = known || (pf[0] == 1252665u && pf[41] == 534561363u);
  char buf[200];
  std::snprintf(buf, sizeof buf, "%zu proofs (%s the known 42-cycle), %u edges left after %d rounds, %u cycles%s (setup %.0f ms, %.0f ms)",
                proofs.size(), known ? "with" : "WITHOUT", st.remaining, eng.rounds(), st.cycles,
                st.overflow ? ", OVERFLOW" : "", setup, solve_ms);
  detail = buf;
  return known && !st.overflow && eng.cpu_rejects() == 0;
}

// BeamHash III: input 10 13 16 .. (0x10 + 3 i), nonce 01 00 .. 00 holds exactly these four solutions (found and
// verified by our CPU solver, beam::solve_cpu, XM_BEAM_CPU_SOLVE=1 in xm_tests); the GPU has to find all of them.
bool beam_check(gpu::Device& dev, std::string& detail) {
  beam::Engine eng(dev, 1);
  auto t0 = std::chrono::steady_clock::now();
  if (!eng.init(detail)) return false;
  const double setup = ms_since(t0);
  uint8_t input[32], nonce[8] = {1, 0, 0, 0, 0, 0, 0, 0};
  for (int i = 0; i < 32; ++i) input[i] = uint8_t(0x10 + 3 * i);
  static const char* kKnown[] = {
      "18b604d8ba0e132ca1a3e46f98f43941707aeb5886119dfdac6a074340e7fef951574b1faccbd0040851bdb050c44cba27d5aa560c0a7fac8b3e6eb96aa3b946eb67a753dcfacbce202dcf82775b0408e83ec336bbde07ca4fe405b0513d1b5e188e08d600000000",
      "95840436f1a504301210667a2e2331e89b5bde93a34064b4c9d0cb37cc1711433c3c6ae19cfc361ea5d9165cd95ad04981aa3ddc37d2a87081a754538ccffefc88e8a8b237f60cbea90b8bd41c40a0bc84e8fc0e0aa6dc7e012f47514c35caeabdd22ec600000000",
      "be6206ae57ca0a075492d262cd61226777d4ed317761deb5ced0aab55cac0cc64c053e60ca5eeab1ecf764bac6573415b49c546e0fba50729ba52c924d4e7511f10530a2e29e0d98067a59d715b2de5837c2e411e3732f68d9286efe6f3888ea3b51d88700000000",
      "365314108b8b15fea40c6b59caf3c4f2f6e12d69a1548ffae7ce1418e48cf4c1a963c861216c0d3be4db132d82f5afe8fcbcf61d44d0f78e5c8584aa591ad86e742b8f34ae7cfb39e71ffd1fcd51d061b8851499ba475def9d900ba2291a6b7a686de6d600000000"};
  std::vector<beam::Solution> sols;
  beam::SolveStats st;
  t0 = std::chrono::steady_clock::now();
  if (!eng.solve(input, nonce, sols, st, detail)) return false;
  const double solve_ms = ms_since(t0);
  int known = 0;
  for (const char* hx : kKnown) {
    beam::Solution want{};
    for (size_t i = 0; i < want.size(); ++i) want[i] = uint8_t(std::stoi(std::string(hx + 2 * i, 2), nullptr, 16));
    known += std::find(sols.begin(), sols.end(), want) != sols.end();
  }
  char buf[200];
  std::snprintf(buf, sizeof buf, "%zu solutions, %d of the 4 known, %u candidates, %u elements over bucket capacity (setup %.0f ms, %.0f ms)",
                sols.size(), known, st.candidates, st.overflow, setup, solve_ms);
  detail = buf;
  return known == 4 && sols.size() == 4;
}

// The number of results that disagreed with the CPU in a check's detail line ("12 rejected", "3 wrong",
// "5 mismatches"); 0 when the check failed for another reason (no kernel, out of memory, too few hits).
long wrong_results(const std::string& detail) {
  long n = 0;
  for (const char* key : {" rejected", " wrong", " mismatch"})
    for (size_t at = detail.find(key); at != std::string::npos; at = detail.find(key, at + 1)) {
      size_t b = at;
      while (b > 0 && std::isdigit(static_cast<unsigned char>(detail[b - 1]))) --b;
      if (b < at) n += std::strtol(detail.c_str() + b, nullptr, 10);
    }
  return n;
}

void report(size_t i, const gpu::DeviceInfo& d, const std::string& what, int state, const std::string& detail) {
  static const char* kState[] = {"FAIL  ", "PASS  ", "SKIP  "};
  Console::get().line({{Tone::Radar, "  [GPU " + std::to_string(i) + " ] "},
                       {Tone::Plain, d.name + "  "},
                       {Tone::Dim, what + " (" + d.arch + ")  "},
                       {state == 1 ? Tone::Ok : state == 0 ? Tone::Red : Tone::Dim, kState[state]},
                       {Tone::Dim, detail}});
}

}  // namespace

int run_selftest(const std::vector<gpu::DeviceInfo>& devices, const std::vector<size_t>& ids) {
  int failures = 0;
  struct Check {
    const char* algo;
    bool (*fn)(gpu::Device&, std::string&);
  };
  const Check checks[] = {{"pearlhash", pearl_check}, {"noid", noid_check}, {"blake2b", blake2b_check}, {"quantus", quantus_check}, {"kawpow", kawpow_check}, {"firopow", firopow_check}, {"evrprogpow", evrmore_check}, {"meowpow", meowpow_check}, {"progpow-epic", epic_check}, {"progpowz", zano_check}, {"etchash", etchash_check}, {"autolykos2", autolykos_check}, {"octopus", octopus_check}, {"fishhash", fishhash_check}, {"karlsenhashv2", karlsen_check}, {"xelishashv3", xelis_check}, {"qhash", qhash_check}, {"nexapow", nexa_check}, {"cuckaroo29", c29_check}, {"beamhash3", beam_check}, {"nebhash", neb_check}, {"nebhash+pearlhash", swap_check}};
  for (size_t i = 0; i < devices.size(); ++i) {
    const size_t id = i < ids.size() ? ids[i] : i;
    auto dev = gpu::open(devices[i]);
    std::string detail;
    bool ok = smoke(*dev, detail);
    failures += !ok;
    report(id, devices[i], "pipeline", ok, detail);
    int wrong = 0;  // kernels that ran but disagreed with the CPU
    const char* only = std::getenv("XM_SELFTEST_ALGO");  // developer: one algorithm
    for (const auto& c : checks) {
      if (only && std::string(only) != c.algo) continue;
      const AlgorithmInfo* a = find_algorithm(c.algo);
      if (!a || !supports(*a, devices[i])) {
        report(id, devices[i], c.algo, 2, "no kernel for this GPU");
        continue;
      }
      detail.clear();
      ok = c.fn(*dev, detail);
      if (!ok && detail.find("not enough GPU memory") != std::string::npos) {
        report(id, devices[i], c.algo, 2, detail);  // the algorithm needs a bigger GPU: not a fault
        continue;
      }
      failures += !ok;
      wrong += !ok && wrong_results(detail) > 0;
      report(id, devices[i], c.algo, ok, detail);
    }
    if (wrong)
      Console::get().line({{Tone::Radar, "  [GPU " + std::to_string(id) + " ] "},
                           {Tone::Gold, "wrong results: if they change from run to run, the GPU is unstable at its current "
                                        "clocks (core offset / undervolt, memory timing tools such as the GDDR5X pill). "
                                        "Re-run --selftest at stock clocks."}});
  }
  return failures;
}

}  // namespace xm
