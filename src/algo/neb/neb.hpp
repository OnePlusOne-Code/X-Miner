// NEB (Neural Engine Byte) proof of work, nebhash v2 on the KEP1 network: CPU reference.
//
// Ported from the NEB C reference (github.com/SilasEigen/neb @7dd1dd2, pow/ref/nebhash2.c, chacha8.c, shares.c,
// Apache-2.0); spec/nebhash-v2.md and spec/shares.md. An attempt evaluates one training share: 16 samples chosen by
// ChaCha8(key), the forward and backward pass of each, the sum of their integer gradients clipped to +-256, an 8-lane
// digest of that gradient, and ticket = BLAKE3(digest || key). Integer arithmetic only, bit-exact with the reference.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "crypto/blake3.hpp"

namespace xm::neb {

constexpr int kNin = 784;          // inputs of a KEP1 sample
constexpr int kRecord = kNin + 1;  // a dataset record: 784 values in 0..7, then the label 0..1
constexpr int kWeights = 26000;
constexpr int kLayers = 6;
constexpr int kNb = 16;      // samples per attempt
constexpr int kClip = 256;   // gradient clip
constexpr int kPacked = kWeights / 2;  // 13,000 bytes of 4-bit weights
constexpr int kTPos = 7, kTNeg = -8;   // output targets

enum LayerKind { kConv1d = 1, kLinear = 3 };

struct Layer {
  int kind, cin, cout, k, stride, pad, pool;
  int s, sb, su;
  int in_len, in_off, nsrc, src[2];
  int conv_len, out_len, nw, w_off;
};

// spec/nebhash-v2.md section 3.1 (KEP1), with the derived fields written out as in the reference.
const std::array<Layer, kLayers>& kep1_layers();

struct Model {
  std::array<int8_t, kWeights> w{};   // -8..7, layer order, each tensor row-major
  std::array<int32_t, kWeights> r{};  // residuals of the model step (not needed to mine)
};

// Records of kRecord bytes.
struct DatasetView {
  const uint8_t* rec = nullptr;
  uint32_t n = 0;
};

struct Attempt {
  blake3::Hash digest{}, ticket{};
  uint32_t idx[kNb]{};
};

void chacha8_stream(const uint8_t key[32], uint8_t* out, size_t n);
void indices(const uint8_t key[32], uint32_t n, uint32_t idx[kNb]);

// The initial state of a 32-byte seed (spec/nebhash-v2.md section 6).
void init_model(const uint8_t seed[32], Model& m);
// The 13,000-byte packing of the weights (low nibble = even entry) and back; unpack fails unless len == kPacked.
std::vector<uint8_t> pack_model(const Model& m);
bool unpack_model(const uint8_t* packed, size_t len, Model& m);
blake3::Hash weights_hash(const Model& m);   // BLAKE3("neb-model-weights" || pack)
blake3::Hash residual_hash(const Model& m);  // BLAKE3("neb-model-residual" || LE32 residuals)
// The model step: gs = entry-wise sums of clipped share gradients.
void apply_step(Model& m, const int32_t* gs);

// The gradient of one sample before the clip (g: kWeights entries). fac (nullable) receives, for layers 5 and 6 in
// order, the cout errors then the cin inputs (32 + 768 + 2 + 32 = 834 bytes): their outer product is the gradient.
constexpr int kFactors = 32 + 768 + 2 + 32;
// skip_dead: stop the backward pass after layer 5 when every layer-5 error is zero (the remaining gradient is then
// zero, so g is unchanged); for the 0.6.0 subset table, where ~80% of the samples are such.
void sample_grad(const Model& m, const uint8_t* x, int label, int32_t* g, int8_t* fac, bool skip_dead = false);

// One attempt for a key. g (nullable) receives the clipped gradient.
Attempt attempt(const Model& m, const DatasetView& ds, const uint8_t key[32], int32_t* g = nullptr);

// The KEP1 test dataset of spec/nebhash-v2.md section 8 (n records): class prototypes plus per-sample noise.
std::vector<uint8_t> synthetic_dataset(uint32_t n);

// ticket <= target, both 256-bit little-endian.
bool ticket_le(const blake3::Hash& ticket, const uint8_t target[32]);

}  // namespace xm::neb
