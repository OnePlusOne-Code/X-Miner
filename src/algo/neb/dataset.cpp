// NEB dataset file. See dataset.hpp.
#include "algo/neb/dataset.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>

#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace xm::neb {

namespace {

uint32_t ld32(const uint8_t* p) {
  return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}

std::string hex(const uint8_t* b, size_t n) {
  static const char* x = "0123456789abcdef";
  std::string s;
  for (size_t i = 0; i < n; ++i) {
    s += x[b[i] >> 4];
    s += x[b[i] & 15];
  }
  return s;
}

}  // namespace

bool Datasets::load(const std::string& path, std::string& err) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    err = "cannot open the NEB dataset file " + path + " (neb-datasets.bin from the NEB v1.0.12 release; --neb-dataset)";
    return false;
  }
  std::vector<uint8_t> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  if (!load_bytes(std::move(b), err)) {
    err = path + ": " + err;
    return false;
  }
  return true;
}

bool Datasets::load_bytes(std::vector<uint8_t> bytes, std::string& err) {
  views_.clear();
  bytes_ = std::move(bytes);
  const size_t size = bytes_.size();
  const uint8_t* p = bytes_.data();
  if (size < 8 || std::memcmp(p, "NMDS", 4) != 0) {
    err = "not a NEB dataset set file (NMDS)";
    return false;
  }
  const uint32_t n = ld32(p + 4);
  if (n < 1 || n > 16) {
    err = "bad dataset count " + std::to_string(n);
    return false;
  }
  size_t at = 8;
  std::vector<DatasetView> views;
  for (uint32_t i = 0; i < n; ++i) {
    if (size - at < 12) {
      err = "truncated dataset header " + std::to_string(i);
      return false;
    }
    if (std::memcmp(p + at, "NMD2", 4) != 0) {
      err = "dataset " + std::to_string(i) + " is not an NMD2 (v2) dataset";
      return false;
    }
    const uint32_t arch = ld32(p + at + 4), count = ld32(p + at + 8);
    if (arch != 1) {
      err = "dataset " + std::to_string(i) + " has architecture " + std::to_string(arch) + "; only KEP1 (1) is supported";
      return false;
    }
    at += 12;
    if (count < 1 || (size - at) / kRecord < count) {
      err = "dataset " + std::to_string(i) + " is truncated";
      return false;
    }
    for (uint32_t r = 0; r < count; ++r) {
      const uint8_t* rec = p + at + size_t(r) * kRecord;
      for (int v = 0; v < kNin; ++v)
        if (rec[v] > 7) {
          err = "dataset " + std::to_string(i) + " has a value above 7";
          return false;
        }
      if (rec[kNin] > 1) {
        err = "dataset " + std::to_string(i) + " has a label above 1";
        return false;
      }
    }
    views.push_back({p + at, count});
    at += size_t(count) * kRecord;
  }
  if (at != size) {
    err = "bytes after the last dataset";
    return false;
  }
  views_ = std::move(views);
  hash_ = blake3::hash(bytes_.data(), bytes_.size());
  return true;
}

std::string Datasets::hash_hex() const { return hex(hash_.data(), hash_.size()); }

bool Datasets::view(int index, DatasetView& out) const {
  if (index < 0 || size_t(index) >= views_.size()) return false;
  out = views_[size_t(index)];
  return true;
}

bool Datasets::check_hash(const std::string& pool_hex, std::string& err) const {
  std::string want;
  for (char c : pool_hex) want += char(std::tolower(static_cast<unsigned char>(c)));
  if (want == hash_hex()) return true;
  err = "the pool's NEB dataset is " + want + " but neb-datasets.bin is " + hash_hex() +
        ": get the dataset file the network now uses (and an X-Miner that supports it)";
  return false;
}

std::string default_dataset_path() {
#ifdef _WIN32
  wchar_t buf[MAX_PATH];
  DWORD n = GetModuleFileNameW(nullptr, buf, MAX_PATH);
  std::filesystem::path exe(std::wstring(buf, n));
#else
  char buf[4096];
  ssize_t n = readlink("/proc/self/exe", buf, sizeof buf - 1);
  std::filesystem::path exe(std::string(buf, n > 0 ? size_t(n) : 0));
#endif
  return (exe.parent_path() / "neb-datasets.bin").string();
}

}  // namespace xm::neb
