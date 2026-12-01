// NEB dataset file (spec/shares.md 11.6, spec/nebhash-v2.md 2): "NMDS" || LE32(n) || n datasets, each
// "NMD2" || LE32(arch) || LE32(N) || N records of 785 bytes (784 values 0..7, label 0..1). Mainnet: two KEP1
// datasets (slot 0 Kepler 13,404 samples, slot 1 TESS 7,089). The pool names the file by its BLAKE3 hash.
#pragma once

#include <string>
#include <vector>

#include "algo/neb/neb.hpp"

namespace xm::neb {

// The mainnet file of release v1.0.12.
constexpr const char* kMainnetDatasetHash = "790b57fbd830f3dcbe7de9d1146aa89a0a20799118e30dd48a343a5c98f19e72";
constexpr size_t kMainnetDatasetSize = 16087037;

class Datasets {
 public:
  bool load(const std::string& path, std::string& err);
  bool load_bytes(std::vector<uint8_t> bytes, std::string& err);
  const blake3::Hash& hash() const { return hash_; }
  std::string hash_hex() const;
  size_t count() const { return views_.size(); }
  bool view(int index, DatasetView& out) const;
  // False (with err naming both hashes) when the pool's dataset_hash is not this file's.
  bool check_hash(const std::string& pool_hex, std::string& err) const;

 private:
  std::vector<uint8_t> bytes_;
  std::vector<DatasetView> views_;
  blake3::Hash hash_{};
};

// neb-datasets.bin next to the executable.
std::string default_dataset_path();

}  // namespace xm::neb
