// NEB digest by parts (0.6.0). A sample whose 32 layer-5 errors are all zero has a zero gradient in every layer but
// the last (its error never reaches layer 5), so the digest of an attempt is
//   active_part(the attempt's samples with layer-5 errors)  +  layer6_part(all 16 samples)
// lane by lane: the conv and layer-5 entries (and their constants for zero entries) depend only on the active
// samples, the 64 layer-6 entries on everyone. The active part of a subset of 0, 1 or 2 (or 3) samples can be
// tabulated per model, so an attempt with few active samples costs a table read, two hashes and layer 6.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "algo/neb/neb.hpp"

namespace xm::neb {

using Lanes = std::array<uint32_t, 8>;

struct SampleParts {
  bool active = false;           // some layer-5 error is non-zero
  std::vector<int32_t> grad;     // the conv + layer-5 gradient (1,360 + 24,576 entries), empty when inactive
  int8_t d6[2]{}, x6[32]{};      // layer 6: output errors and inputs
};

SampleParts sample_parts(const Model& m, const uint8_t* record);
// The conv + layer-5 digest lanes of the clipped sum of the given samples' gradients (constants of zero entries
// included): the same for any attempt whose active samples are exactly these.
Lanes active_part(const std::vector<const SampleParts*>& active);
// The layer-6 digest lanes of 16 samples.
Lanes layer6_part(const SampleParts* const all[kNb]);
Lanes add_lanes(const Lanes& a, const Lanes& b);
blake3::Hash digest_bytes(const Lanes& d);

// The active part of every subset of 0, 1 or 2 active samples of a model: T0, then T1 per rank, then T2 per pair
// (rank r1 < r2 at r2 (r2 - 1) / 2 + r1). rank[i] is sample i's rank among the active samples, or -1.
constexpr size_t kL6Row = 36;  // kernels/neb/neb_sub.h: neb_l6_lanes

struct SubsetTable {
  std::vector<int32_t> rank;
  int actives = 0;
  std::vector<Lanes> t;  // T0, T1[actives], T2[actives (actives - 1) / 2]
  std::vector<uint8_t> l6;  // per sample kL6Row bytes (subset_l6_row): errors (2), padding (2), inputs + 8 (32)
  // Pairs left to the GPU (build_subset_table with host_pairs = false): t holds T0 and T1 only, and the GPU computes
  // T2 from the active samples' gradients (dense, entry-major) and their non-zero entries (CSR).
  bool gpu_pairs = false;
  std::vector<int16_t> dense16;   // [kSubsetEntries][actives] (entry-major: the GPU reads it coalesced), when every
                                  // gradient fits 16 bits (live models: |g| <= ~540); else dense (32 bits)
  std::vector<int32_t> dense;
  std::vector<uint32_t> nz_off;   // [8 actives + 1]: sample r's lane-l entries start at nz_off[8 r + l]
  std::vector<uint16_t> nz_idx;   // entry indices, by sample, then by digest lane, ascending
  int32_t dense_at(size_t e, int r) const {  // whichever layout was built
    const size_t i = e * size_t(actives) + size_t(r);
    return dense16.empty() ? dense[i] : dense16[i];
  }
  size_t pair_index(int r1, int r2) const;  // r1 != r2
  size_t entries() const { return 1 + size_t(actives) + size_t(actives) * size_t(actives > 0 ? actives - 1 : 0) / 2; }
  Lanes lookup(std::initializer_list<int> ranks) const;
};
// A sample's layer-6 row for the GPU: errors as int8 in bytes 0-1, bytes 2-3 zero, inputs + 8 in bytes 4-35 (the
// model clips layer-6 inputs and errors to -8..7, so a biased input is 0..15 and the kernel packs two per 16-bit
// pair with one AND or byte permute).
void subset_l6_row(const SampleParts& p, uint8_t row[kL6Row]);
// The GPU's rank buffer: rank[n], then ceil(n / 32) words with bit i % 32 of word i / 32 set when sample i is active
// (xm_neb_sub2 filters on the bitmask in LDS and reads rank[] only for active samples).
std::vector<int32_t> subset_rank_upload(const std::vector<int32_t>& rank);
// The conv + layer-5 entries of the active part, and per entry its digest constant and lane.
constexpr int kSubsetEntries = 1360 + 24576;
const std::vector<uint32_t>& subset_entry_constants();
const std::vector<uint8_t>& subset_entry_lanes();
// Builds the table; returns false (and builds no pairs) when fewer than min_eval of the nonces would have at most 2
// distinct active samples. host_pairs = false leaves the pairs to the GPU (see SubsetTable::gpu_pairs).
bool build_subset_table(const Model& m, const DatasetView& ds, SubsetTable& out, double min_eval = 0.0,
                        bool host_pairs = true);
// P(K <= 2) for 16 draws when a fraction p of the samples is active.
double eval_fraction(double p);

}  // namespace xm::neb
