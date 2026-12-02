// --benchmark for nebhash: the dataset next to the executable (or --neb-dataset), one model per slot, a fixed header
// and a target of about one share per 2^24 attempts; every GPU share is re-checked with the CPU reference.
// XM_NEB_MODEL / XM_NEB_MODEL1 (developer): packed models instead of the initial state, e.g. a live pool's, whose
// sparsity (and so speed) differs from an untrained one.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>

#include "algo/neb/dataset.hpp"
#include "algo/neb/neb_gpu.hpp"
#include "core/config.hpp"
#include "core/console.hpp"
#include "core/stats.hpp"
#include "core/stop.hpp"
#include "gpu/sensors.hpp"

namespace xm::neb {

int benchmark(const xm::Config& cfg, const std::vector<gpu::DeviceInfo>& devs) {
  Datasets data;
  std::string err;
  const std::string path = cfg.neb_dataset.empty() ? default_dataset_path() : cfg.neb_dataset;
  if (!data.load(path, err)) {
    error("NEB", err);
    return 2;
  }
  Model models[2];
  uint8_t seed[32] = {0x5e, 0xb0};
  init_model(seed, models[0]);
  // XM_NEB_MODEL (both slots) and XM_NEB_MODEL1 (slot 1 only): 13,000-byte packed models, e.g. a pool's live ones
  for (int s = 0; s < 2; ++s) {
    const char* mf = std::getenv(s ? "XM_NEB_MODEL1" : "XM_NEB_MODEL");
    if (!mf) {
      if (s) models[1] = models[0];
      continue;
    }
    std::ifstream f(mf, std::ios::binary);
    std::vector<uint8_t> p((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (!unpack_model(p.data(), p.size(), models[s])) {
      error("NEB", std::string("not a 13,000-byte packed model: ") + mf);
      return 2;
    }
    if (!s) models[1] = models[0];
    info("NEB", std::string("model from ") + mf + (s ? " (slot 1)" : ""));
  }
  Job job;
  job.id = "bench";
  job.version = 1;
  job.time_start = 1796000000;
  job.time_window = 3600;
  job.tx_count = 1;
  for (int i = 0; i < 32; ++i) job.parent[i] = uint8_t(i * 29 + 3);
  // 2^232: about one share per 2^24 attempts. Every share is re-checked on the CPU (about 1 ms each), so an easy
  // target would measure the CPU, not the GPU.
  job.pool_target[29] = 0x01;
  int failures = 0;
  gpu::Sensors sensors(devs);
  for (size_t d = 0; d < devs.size() && !stop_requested(); ++d) {
    auto dev = gpu::open(devs[d]);
    Engine eng(*dev, 0xbe0c0000 + d);
    if (!eng.init(err)) {
      error("GPU", "GPU " + std::to_string(d) + " " + devs[d].name + ": " + err);
      ++failures;
      continue;
    }
    const uint32_t batch = batch_attempts(cfg.intensity_for(d));
    for (int slot = 0; slot < int(data.count()) && slot < 2 && !stop_requested(); ++slot) {
      DatasetView ds;
      data.view(slot, ds);
      auto tb = std::chrono::steady_clock::now();
      if (!eng.set_model(models[slot], ds, err) || !eng.set_job(job, err)) {
        error("GPU", err);
        ++failures;
        break;
      }
      const double build_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb).count();
      char head[200];
      char table[64];
      if (eng.subset())
        std::snprintf(table, sizeof table, "subset table (%d active samples)", eng.subset_actives());
      else
        std::snprintf(table, sizeof table, "%s table %u B/row",
                      eng.layout().v3 ? "v3" : eng.layout().compact ? "compact" : "wide", eng.layout().row);
      std::snprintf(head, sizeof head, "GPU %zu %s: nebhash slot %d (%s, %u samples), %s, %.0f ms, %d s", d,
                    devs[d].name.c_str(), slot, slot ? "TESS" : "Kepler", ds.n, table, build_ms, cfg.benchmark_seconds);
      info("BENCH", head);
      auto t0 = std::chrono::steady_clock::now(), last = t0;
      double total = 0, window = 0, watts = 0;
      int samples = 0;
      size_t shares = 0;
      while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < cfg.benchmark_seconds &&
             !stop_requested()) {
        std::vector<Share> found;
        const double n = eng.iterate(batch, found, err);
        if (n == 0) {
          error("GPU", err);
          ++failures;
          break;
        }
        total += n;
        window += n;
        shares += found.size();
        const auto now = std::chrono::steady_clock::now();
        const double dt = std::chrono::duration<double>(now - last).count();
        if (dt >= 5) {
          auto r = sensors.read(d);
          if (r.power_w > 0) {
            watts += r.power_w;
            ++samples;
          }
          log_line(Tone::Radar, "RATE", format_hashrate(window / dt) +
                                            (r.power_w > 0 ? "  " + std::to_string(int(r.power_w)) + " W" : "") +
                                            "  shares " + std::to_string(shares));
          window = 0;
          last = now;
        }
      }
      if (total == 0) continue;
      const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      const double expected = total / 16777216.0;
      char line[220];
      std::snprintf(line, sizeof line, "slot %d: %s average over %.0f s; %zu shares (expected %.0f), %llu CPU rejects%s",
                    slot, format_hashrate(total / secs).c_str(), secs, shares, expected,
                    static_cast<unsigned long long>(eng.cpu_rejects()),
                    samples ? (", " + std::to_string(int(watts / samples)) + " W").c_str() : "");
      const bool plausible = eng.cpu_rejects() == 0 && (expected < 20 || (shares > expected * 0.7 && shares < expected * 1.3));
      log_line(plausible ? Tone::Ok : Tone::Red, "DONE", line);
      if (!plausible) ++failures;
    }
  }
  return failures ? 1 : 0;
}

}  // namespace xm::neb
