// NEB mining engine for one GPU: per-model factor table built on the CPU and uploaded, nonce search on the GPU
// (kernels/neb/neb.cu), every hit re-checked with the CPU reference before it becomes a share.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "algo/neb/neb.hpp"
#include "algo/neb/subset.hpp"
#include "algo/neb/work.hpp"
#include "gpu/gpu.hpp"

namespace xm::neb {

// The row layout of the factor table for a model (see kernels/neb/neb.cu).
constexpr uint32_t kMaxEscapes = 64;  // conv values outside -127..127 a compact row may hold (else wide rows)

struct TableLayout {
  bool v3 = false;       // channel-compacted variable rows + offset table (xm_neb_mine9), the default
  bool compact = false;  // int8 conv + escape list + nibble factors (xm_neb_mine8), else int16/int32 (xm_neb_mine)
  uint32_t rowoff_at = 0;  // v3: byte offset of the u32 row-offset table in the buffer
  uint32_t esc_at = 0, escmask_at = 0;
  uint32_t row = 0;
  uint32_t conv_at[4]{}, conv_nw[4]{}, conv_wide[4]{};
  uint32_t d5_at = 0, x5_at = 0, d6_at = 0, x6_at = 0, mask_at = 0;
};

// Whether v3 rows can address a table of n samples and `bytes` bytes (16-bit sample indices, 27-bit block offsets).
bool v3_fits(uint32_t n, size_t bytes);

// Builds the rows of every sample of ds for model m (all CPU threads). Returns the layout and the bytes.
TableLayout build_table(const Model& m, const DatasetView& ds, std::vector<uint8_t>& rows);

constexpr double kSubsetMinEval = 0.10;

// A built table, shared by every GPU of the rig: the subset table (src/algo/neb/subset.hpp) when the model allows it,
// else the factor rows.
struct BuiltTable {
  bool subset = false;
  SubsetTable sub;
  TableLayout layout;
  std::vector<uint8_t> rows;
};
// Builds the table of model m on ds. policy: 0 = the subset table when at least kSubsetMinEval of the nonces can be
// evaluated with it, 1 = always the subset table, -1 = never (XM_NEB_SUBSET=1/0 overrides). Null when out of memory.
std::shared_ptr<BuiltTable> build_any_table(const Model& m, const DatasetView& ds, int policy);
// The table of (model, slot) on ds (policy 0), built once per process and shared (the last few are kept); null if the
// build ran out of memory.
std::shared_ptr<const BuiltTable> shared_table(const Model& m, const DatasetView& ds, const H32& weights_hash, int slot);
uint64_t table_builds();  // tables built so far (tests)

// --gpu-intensity N: 2^N attempts per launch (14-24); 0 = auto (2^20).
inline uint32_t batch_attempts(int intensity) {
  return 1u << (intensity <= 0 ? 20 : intensity < 14 ? 14 : intensity > 24 ? 24 : intensity);
}

class Engine {
 public:
  Engine(gpu::Device& dev, uint64_t seed);
  ~Engine();
  bool init(std::string& err);
  // Builds and uploads the table of a model on a dataset (the view must outlive the engine's use of it).
  bool set_model(const Model& m, const DatasetView& ds, std::string& err);
  // Uploads a table built by shared_table (one per rig) for that model and dataset.
  bool set_table(const std::shared_ptr<const BuiltTable>& t, const Model& m, const DatasetView& ds, std::string& err);
  bool set_job(const Job& job, std::string& err);
  // Raw scan: the nonces start .. start+count-1 of an 80-byte header (nonce bytes ignored) whose ticket <= bound.
  // In subset mode only the nonces with at most 2 active samples are evaluated; *evaluated (if given) gets their count.
  bool scan(const std::array<uint8_t, 80>& header, uint32_t start, uint32_t count, const H32& bound,
            std::vector<uint32_t>& nonces, std::string& err, uint32_t* evaluated = nullptr);
  // Mines `batch` attempts of the current job; appends CPU-verified shares; returns attempts done (0 = error).
  double iterate(uint32_t batch, std::vector<Share>& shares, std::string& err);
  uint64_t cpu_rejects() const { return cpu_rejects_; }
  bool subset() const { return subset_; }
  int subset_actives() const { return int(actives_); }
  // The subset kernel is used for a model when at least kSubsetMinEval of the nonces can be evaluated by it (TESS:
  // ~38%, Kepler: ~3%). policy: 0 auto, 1 always, -1 never (XM_NEB_SUBSET=1/0 overrides).
  void set_subset_policy(int policy) { subset_policy_ = policy; }
  const TableLayout& layout() const { return layout_; }

 private:
  gpu::Device& dev_;
  uint64_t seed_;
  gpu::DevPtr d_rows_ = 0, d_hits_ = 0;
  // subset mode (kernels/neb/neb_sub.h)
  bool subset_ = false;
  int subset_policy_ = 0;
  gpu::DevPtr d_rank_ = 0, d_tab_ = 0, d_l6_ = 0;
  gpu::DevPtr d_kf_ = 0, d_lane_ = 0;  // per-entry digest constants and lanes (subset pair builds)
  size_t tab_bytes_ = 0;
  uint32_t actives_ = 0;
  size_t rows_bytes_ = 0;
  TableLayout layout_;
  Model model_;
  DatasetView ds_;
  bool have_model_ = false, have_job_ = false, have_header_ = false;
  Job job_;
  std::unique_ptr<Roller> roller_;
  std::array<uint8_t, 80> header_{};
  En2 cur_en2_{};
  uint32_t cur_time_ = 0;
  uint64_t next_nonce_ = 0;
  double share_work_ = 0;
  uint64_t cpu_rejects_ = 0;
  static constexpr uint32_t kMaxHits = 4096;
};

}  // namespace xm::neb
