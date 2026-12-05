#include "core/stats.hpp"

#include <algorithm>
#include <cstdio>

namespace xm {

Stats::Stats(size_t devices) : devs_(devices) {}

void Stats::set_name(int dev, std::string name, int bus) {
  std::lock_guard<std::mutex> lk(mu_);
  devs_.at(dev).name = std::move(name);
  devs_.at(dev).bus = bus;
}

void Stats::set_type(int dev, std::string type) {
  std::lock_guard<std::mutex> lk(mu_);
  devs_.at(dev).type = std::move(type);
}

void Stats::set_group(int dev, int group, const std::string& group_name, int unit) {
  std::lock_guard<std::mutex> lk(mu_);
  devs_.at(dev).group = group;
  devs_.at(dev).unit = unit;
  if (group >= static_cast<int>(group_names_.size())) {
    group_names_.resize(group + 1);
    credit_.resize(group + 1);
  }
  group_names_[group] = group_name;
}

void Stats::add_hashes(int dev, double hashes, double seconds) {
  auto now = Clock::now();
  std::lock_guard<std::mutex> lk(mu_);
  auto& s = devs_.at(dev).samples;
  // Merge short GPU passes into ~0.25 s buckets: rates are ratios of summed hashes and summed time, so merging
  // keeps them exact, and an hour of history stays ~15k samples instead of one per pass (~150k on fast cards).
  if (!s.empty() && s.back().seconds + seconds <= 0.25 && now - s.back().t < std::chrono::milliseconds(500)) {
    s.back().hashes += hashes;
    s.back().seconds += seconds;
    s.back().t = now;
  } else {
    s.push_back({now, hashes, seconds});
  }
  while (!s.empty() && now - s.front().t > std::chrono::hours(1)) s.pop_front();
}

void Stats::share(int dev, bool accepted, bool stale, bool fee_window, double work) {
  std::lock_guard<std::mutex> lk(mu_);
  auto& d = devs_.at(dev);
  if (accepted) {
    ++d.accepted;
    if (fee_window) {
      ++fee_accepted_;
    } else if (work > 0) {
      auto now = Clock::now();
      auto& c = credit_.at(d.group);
      c.recent.push_back({now, work});
      c.total += work;
      while (!c.recent.empty() && now - c.recent.front().first > std::chrono::hours(24)) c.recent.pop_front();
    }
  } else if (stale) {
    ++d.stale;
  } else {
    ++d.rejected;
  }
}

void Stats::sensors(int dev, double power_w, double temp_c, double fan_pct, double core_mhz) {
  std::lock_guard<std::mutex> lk(mu_);
  auto& d = devs_.at(dev);
  d.power_w = power_w;
  d.temp_c = temp_c;
  d.fan_pct = fan_pct;
  d.core_mhz = core_mhz;
}

double Stats::rate(const std::deque<Sample>& s, Clock::time_point now, double window_s) {
  // Hashes divided by the work time those samples cover, using the samples that ended inside the window.
  // Each sample carries its own duration, so the result does not depend on where the window edge falls.
  double hashes = 0, secs = 0;
  auto cutoff = now - std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(window_s));
  for (auto it = s.rbegin(); it != s.rend() && it->t > cutoff; ++it) {
    hashes += it->hashes;
    secs += it->seconds;
  }
  // A device that stopped reporting is idle: stretch the covered time to the window so its rate decays.
  if (!s.empty()) {
    double since_last = std::chrono::duration<double>(now - s.back().t).count();
    if (since_last > 2.0) secs += std::min(since_last, window_s);
  }
  return secs > 0 ? hashes / secs : 0.0;
}

Snapshot Stats::snapshot() const {
  auto now = Clock::now();
  std::lock_guard<std::mutex> lk(mu_);
  Snapshot out;
  out.uptime_s = std::chrono::duration<double>(now - start_).count();
  out.fee_accepted = fee_accepted_;
  auto credited = [&](const Credit& c, double window_s) {
    auto cutoff = now - std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(window_s));
    double w = 0;
    for (auto it = c.recent.rbegin(); it != c.recent.rend() && it->first > cutoff; ++it) w += it->second;
    double span = std::min(window_s, out.uptime_s);
    return span > 0 ? w / span : 0.0;
  };
  out.groups.resize(group_names_.size());
  for (size_t g = 0; g < group_names_.size(); ++g) {
    out.groups[g].name = group_names_[g];
    out.groups[g].eff_1h = credited(credit_[g], 3600);
    out.groups[g].eff_24h = credited(credit_[g], 86400);
    out.groups[g].eff_total = out.uptime_s > 0 ? credit_[g].total / out.uptime_s : 0.0;
  }
  for (size_t i = 0; i < devs_.size(); ++i) {
    const auto& d = devs_[i];
    DeviceSnapshot ds;
    ds.id = static_cast<int>(i);
    ds.unit = d.unit >= 0 ? d.unit : static_cast<int>(i);
    ds.group = d.group;
    ds.name = d.name;
    ds.type = d.type;
    ds.bus = d.bus;
    ds.hr_now = rate(d.samples, now, 10);
    ds.hr_1m = rate(d.samples, now, 60);
    ds.hr_15m = rate(d.samples, now, 900);
    ds.hr_1h = rate(d.samples, now, 3600);
    ds.accepted = d.accepted;
    ds.rejected = d.rejected;
    ds.stale = d.stale;
    ds.power_w = d.power_w;
    ds.temp_c = d.temp_c;
    ds.fan_pct = d.fan_pct;
    ds.core_mhz = d.core_mhz;
    GroupTotals& g = out.groups.at(d.group);
    g.hr_now += ds.hr_now;
    g.hr_1m += ds.hr_1m;
    g.hr_15m += ds.hr_15m;
    g.hr_1h += ds.hr_1h;
    g.accepted += ds.accepted;
    g.rejected += ds.rejected;
    g.stale += ds.stale;
    if (ds.power_w > 0) g.power_w += ds.power_w;
    out.devices.push_back(ds);
  }
  const GroupTotals& first = out.groups.front();
  out.hr_now = first.hr_now;
  out.hr_1m = first.hr_1m;
  out.hr_15m = first.hr_15m;
  out.hr_1h = first.hr_1h;
  out.accepted = first.accepted;
  out.rejected = first.rejected;
  out.stale = first.stale;
  out.eff_1h = first.eff_1h;
  out.eff_24h = first.eff_24h;
  out.eff_total = first.eff_total;
  return out;
}

namespace {
std::string& unit_store() {
  static std::string u = "H";
  return u;
}
}  // namespace

void set_hashrate_unit(const std::string& unit) { unit_store() = unit; }
const std::string& hashrate_unit() { return unit_store(); }

std::string format_hashrate(double hps) {
  static const char* prefixes[] = {"", "k", "M", "G", "T", "P", "E"};
  int u = 0;
  while (hps >= 1000.0 && u < 6) {
    hps /= 1000.0;
    ++u;
  }
  char buf[48];
  std::snprintf(buf, sizeof buf, "%.2f %s%s/s", hps, prefixes[u], unit_store().c_str());
  return buf;
}

std::string format_duration(double seconds) {
  long s = static_cast<long>(seconds);
  char buf[32];
  if (s >= 86400) std::snprintf(buf, sizeof buf, "%ldd %ldh", s / 86400, (s % 86400) / 3600);
  else if (s >= 3600) std::snprintf(buf, sizeof buf, "%ldh %ldm", s / 3600, (s % 3600) / 60);
  else if (s >= 60) std::snprintf(buf, sizeof buf, "%ldm %lds", s / 60, s % 60);
  else std::snprintf(buf, sizeof buf, "%lds", s);
  return buf;
}

}  // namespace xm
