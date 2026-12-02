// NEB nebhash v2 (KEP1) CPU reference. See neb.hpp. Ported from pow/ref/nebhash2.c of github.com/SilasEigen/neb
// @7dd1dd2 (Apache-2.0), KEP1 path only (1D convolutions and linear layers).
#include "algo/neb/neb.hpp"

#include <algorithm>
#include <cstring>

namespace xm::neb {

namespace {

inline uint32_t ld32(const uint8_t* p) {
  return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}
inline void st32(uint8_t* p, uint32_t v) {
  p[0] = uint8_t(v);
  p[1] = uint8_t(v >> 8);
  p[2] = uint8_t(v >> 16);
  p[3] = uint8_t(v >> 24);
}
inline int clipi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline int32_t rshift(int32_t x, int n) { return n == 0 ? x : (x + (int32_t(1) << (n - 1))) >> n; }

inline uint32_t rotl(uint32_t v, int n) { return (v << n) | (v >> (32 - n)); }
void chacha8_block(const uint8_t key[32], uint64_t counter, uint8_t out[64]) {
  uint32_t s[16], x[16];
  s[0] = 0x61707865u;
  s[1] = 0x3320646eu;
  s[2] = 0x79622d32u;
  s[3] = 0x6b206574u;
  for (int i = 0; i < 8; i++) s[4 + i] = ld32(key + 4 * i);
  s[12] = uint32_t(counter);
  s[13] = uint32_t(counter >> 32);
  s[14] = 0;
  s[15] = 0;
  std::memcpy(x, s, sizeof s);
  auto qr = [&](int a, int b, int c, int d) {
    x[a] += x[b]; x[d] = rotl(x[d] ^ x[a], 16);
    x[c] += x[d]; x[b] = rotl(x[b] ^ x[c], 12);
    x[a] += x[b]; x[d] = rotl(x[d] ^ x[a], 8);
    x[c] += x[d]; x[b] = rotl(x[b] ^ x[c], 7);
  };
  for (int r = 0; r < 4; r++) {
    qr(0, 4, 8, 12); qr(1, 5, 9, 13); qr(2, 6, 10, 14); qr(3, 7, 11, 15);
    qr(0, 5, 10, 15); qr(1, 6, 11, 12); qr(2, 7, 8, 13); qr(3, 4, 9, 14);
  }
  for (int i = 0; i < 16; i++) st32(out + 4 * i, x[i] + s[i]);
}

int in_size(const Layer& L) { return L.cin * L.in_len; }
int conv_size(const Layer& L) { return L.cout * L.conv_len; }
int out_size(const Layer& L) { return L.cout * L.out_len; }

// Per-layer buffers of one sample.
struct Buf {
  std::vector<int8_t> in, a, out;
  std::vector<int32_t> y, arg, e, d, mm;
};

struct Work {
  std::array<Buf, kLayers> b;
  Work() {
    const auto& A = kep1_layers();
    for (int i = 0; i < kLayers; i++) {
      const Layer& L = A[i];
      Buf& B = b[i];
      B.in.assign(in_size(L), 0);
      B.mm.assign(in_size(L), 0);
      B.a.assign(conv_size(L), 0);
      B.y.assign(conv_size(L), 0);
      B.d.assign(conv_size(L), 0);
      B.out.assign(out_size(L), 0);
      B.arg.assign(out_size(L), 0);
      B.e.assign(out_size(L), 0);
    }
  }
};

void gather_input(Work& W, int i, const uint8_t* x) {
  const Layer& L = kep1_layers()[i];
  int8_t* in = W.b[i].in.data();
  if (L.nsrc == 0) {
    for (int j = 0; j < in_size(L); j++) in[j] = int8_t(x[L.in_off + j]);
    return;
  }
  int at = 0;
  for (int s = 0; s < L.nsrc; s++) {
    const Buf& S = W.b[L.src[s]];
    std::memcpy(in + at, S.out.data(), S.out.size());
    at += int(S.out.size());
  }
}

void forward_layer(const int8_t* wl, Work& W, int i) {
  const Layer& L = kep1_layers()[i];
  Buf& B = W.b[i];
  const int8_t* in = B.in.data();
  if (L.kind == kLinear) {
    for (int o = 0; o < L.cout; o++) {
      int32_t z = 0;
      const int8_t* w = wl + size_t(o) * L.cin;
      for (int j = 0; j < L.cin; j++) z += int32_t(w[j]) * in[j];
      B.y[o] = rshift(z, L.s);
      B.a[o] = int8_t(clipi(B.y[o], -8, 7));
      B.out[o] = B.a[o];
      B.arg[o] = o;
    }
    return;
  }
  const int n = L.in_len, cl = L.conv_len, k = L.k, st = L.stride, pad = L.pad;
  for (int o = 0; o < L.cout; o++)
    for (int p = 0; p < cl; p++) {
      int32_t z = 0;
      for (int c = 0; c < L.cin; c++) {
        const int8_t* w = wl + (size_t(o) * L.cin + c) * k;
        const int8_t* row = in + size_t(c) * n;
        for (int t = 0; t < k; t++) {
          const int q = p * st + t - pad;
          if (q >= 0 && q < n) z += int32_t(w[t]) * row[q];
        }
      }
      const int g = o * cl + p;
      B.y[g] = rshift(z, L.s);
      B.a[g] = int8_t(clipi(B.y[g], -8, 7));
    }
  const int ol = L.out_len, pl = L.pool;
  for (int o = 0; o < L.cout; o++)
    for (int j = 0; j < ol; j++) {
      int best = o * cl + j * pl;
      for (int t = 1; t < pl; t++)
        if (B.a[o * cl + j * pl + t] > B.a[best]) best = o * cl + j * pl + t;
      B.out[o * ol + j] = B.a[best];
      B.arg[o * ol + j] = best;
    }
}

void backward_layer(const int8_t* wl, int32_t* gl, Work& W, int i) {
  const Layer& L = kep1_layers()[i];
  Buf& B = W.b[i];
  const int nc = conv_size(L), no = out_size(L), ni = in_size(L);
  std::fill(B.d.begin(), B.d.end(), 0);
  for (int j = 0; j < no; j++) B.d[B.arg[j]] = B.e[j];
  if (i != kLayers - 1)
    for (int g = 0; g < nc; g++)
      if (B.y[g] < -8 || B.y[g] > 7) B.d[g] = 0;
  const int8_t* in = B.in.data();
  const bool send = L.nsrc > 0;
  if (send) std::fill(B.mm.begin(), B.mm.begin() + ni, 0);
  if (L.kind == kLinear) {
    for (int o = 0; o < L.cout; o++) {
      const int32_t d = B.d[o];
      if (d == 0) continue;
      int32_t* g = gl + size_t(o) * L.cin;
      const int8_t* w = wl + size_t(o) * L.cin;
      for (int j = 0; j < L.cin; j++) g[j] += d * in[j];
      if (send)
        for (int j = 0; j < L.cin; j++) B.mm[j] += d * w[j];
    }
  } else {
    const int n = L.in_len, cl = L.conv_len, k = L.k, st = L.stride, pad = L.pad;
    for (int o = 0; o < L.cout; o++)
      for (int p = 0; p < cl; p++) {
        const int32_t d = B.d[o * cl + p];
        if (d == 0) continue;
        for (int c = 0; c < L.cin; c++) {
          const size_t wo = (size_t(o) * L.cin + c) * k;
          for (int t = 0; t < k; t++) {
            const int q = p * st + t - pad;
            if (q < 0 || q >= n) continue;
            gl[wo + t] += d * in[c * n + q];
            if (send) B.mm[c * n + q] += d * wl[wo + t];
          }
        }
      }
  }
  if (!send) return;
  int at = 0;
  for (int s = 0; s < L.nsrc; s++) {
    Buf& S = W.b[L.src[s]];
    for (size_t j = 0; j < S.e.size(); j++) S.e[j] = clipi(rshift(B.mm[at + j], L.sb), -8, 7);
    at += int(S.e.size());
  }
}

// Forward and backward of one sample, adding its gradient to g.
void one_sample(const Model& m, Work& W, const uint8_t* x, int label, int32_t* g, bool skip_dead = false) {
  const auto& A = kep1_layers();
  for (int i = 0; i < kLayers; i++) {
    gather_input(W, i, x);
    forward_layer(m.w.data() + A[i].w_off, W, i);
  }
  Buf& last = W.b[kLayers - 1];
  for (int o = 0; o < 2; o++) last.e[o] = clipi(last.out[o] - (o == label ? kTPos : kTNeg), -8, 7);
  for (int i = kLayers - 1; i >= 0; i--) {
    backward_layer(m.w.data() + A[i].w_off, g + A[i].w_off, W, i);
    if (skip_dead && i == kLayers - 2) {  // layer 5's errors (d) are set by its own backward step
      bool any = false;
      for (int o = 0; o < A[i].cout; o++) any |= W.b[i].d[o] != 0;
      if (!any) return;  // the conv layers would only add zeros
    }
  }
}

}  // namespace

const std::array<Layer, kLayers>& kep1_layers() {
  // kind, cin, cout, k, stride, pad, pool, s, sb, su, in_len, in_off, nsrc, src, conv_len, out_len, nw, w_off
  static const std::array<Layer, kLayers> l{{
      {kConv1d, 1, 8, 5, 1, 2, 4, 2, 0, 15, 583, 0, 0, {0, 0}, 583, 145, 40, 0},
      {kConv1d, 8, 16, 5, 1, 2, 4, 4, 5, 15, 145, 0, 1, {0, 0}, 145, 36, 640, 40},
      {kConv1d, 1, 8, 5, 1, 2, 4, 3, 0, 15, 201, 583, 0, {0, 0}, 201, 50, 40, 680},
      {kConv1d, 8, 16, 5, 1, 2, 4, 4, 4, 15, 50, 0, 1, {2, 0}, 50, 12, 640, 720},
      {kLinear, 768, 32, 1, 1, 0, 1, 5, 5, 15, 1, 0, 2, {1, 3}, 1, 1, 24576, 1360},
      {kLinear, 32, 2, 1, 1, 0, 1, 4, 3, 12, 1, 0, 1, {4, 0}, 1, 1, 64, 25936},
  }};
  return l;
}

void chacha8_stream(const uint8_t key[32], uint8_t* out, size_t n) {
  uint8_t blk[64];
  for (uint64_t counter = 0; n > 0; counter++) {
    const size_t m = n < 64 ? n : 64;
    chacha8_block(key, counter, blk);
    std::memcpy(out, blk, m);
    out += m;
    n -= m;
  }
}

void indices(const uint8_t key[32], uint32_t n, uint32_t idx[kNb]) {
  uint8_t u[64];
  chacha8_block(key, 0, u);
  for (int j = 0; j < kNb; j++) idx[j] = uint32_t((uint64_t(ld32(u + 4 * j)) * n) >> 32);
}

void init_model(const uint8_t seed[32], Model& m) {
  uint8_t in[14 + 32];
  std::memcpy(in, "neb-model-init", 14);
  std::memcpy(in + 14, seed, 32);
  const auto key = blake3::hash(in, sizeof in);
  std::vector<uint8_t> s(kWeights);
  chacha8_stream(key.data(), s.data(), s.size());
  for (int k = 0; k < kWeights; k++) {
    const int b = s[k];
    m.w[k] = int8_t((b & 3) + ((b >> 2) & 3) + ((b >> 4) & 3) + ((b >> 6) & 3) - 6);
  }
  m.r.fill(0);
}

std::vector<uint8_t> pack_model(const Model& m) {
  std::vector<uint8_t> p(kPacked);
  for (int j = 0; j < kPacked; j++) p[j] = uint8_t((m.w[2 * j] & 15) | ((m.w[2 * j + 1] & 15) << 4));
  return p;
}

bool unpack_model(const uint8_t* packed, size_t len, Model& m) {
  if (len != size_t(kPacked)) return false;
  for (int e = 0; e < kWeights; e++) {
    const int v = (e & 1) ? packed[e / 2] >> 4 : packed[e / 2] & 15;
    m.w[e] = int8_t(v < 8 ? v : v - 16);
  }
  return true;
}

blake3::Hash weights_hash(const Model& m) {
  static const char tag[] = "neb-model-weights";
  std::vector<uint8_t> buf(tag, tag + sizeof tag - 1);
  const auto p = pack_model(m);
  buf.insert(buf.end(), p.begin(), p.end());
  return blake3::hash(buf.data(), buf.size());
}

blake3::Hash residual_hash(const Model& m) {
  static const char tag[] = "neb-model-residual";
  std::vector<uint8_t> buf(tag, tag + sizeof tag - 1);
  const size_t at = buf.size();
  buf.resize(at + 4 * size_t(kWeights));
  for (int f = 0; f < kWeights; f++) st32(buf.data() + at + 4 * f, uint32_t(m.r[f]));
  return blake3::hash(buf.data(), buf.size());
}

void apply_step(Model& m, const int32_t* gs) {
  for (const Layer& L : kep1_layers()) {
    const int su = L.su;
    const int32_t unit = int32_t(1) << su;
    for (int f = L.w_off; f < L.w_off + L.nw; f++) {
      int32_t v = m.r[f] + gs[f];
      const int32_t q = v >= 0 ? (v >> su) : -((-v) >> su);
      const int32_t d = clipi(q, -1, 1);
      v -= d * unit;
      m.r[f] = clipi(v, -unit, unit);
      m.w[f] = int8_t(clipi(m.w[f] - d, -8, 7));
    }
  }
}

void sample_grad(const Model& m, const uint8_t* x, int label, int32_t* g, int8_t* fac, bool skip_dead) {
  Work W;
  std::fill(g, g + kWeights, 0);
  one_sample(m, W, x, label, g, skip_dead);
  if (!fac) return;
  for (int i = 0; i < kLayers; i++) {
    const Layer& L = kep1_layers()[i];
    if (L.kind != kLinear) continue;
    for (int o = 0; o < L.cout; o++) *fac++ = int8_t(W.b[i].d[o]);
    std::memcpy(fac, W.b[i].in.data(), size_t(L.cin));
    fac += L.cin;
  }
}

Attempt attempt(const Model& m, const DatasetView& ds, const uint8_t key[32], int32_t* g_out) {
  Attempt a;
  indices(key, ds.n, a.idx);
  std::vector<int32_t> gv(kWeights, 0);
  int32_t* g = g_out ? g_out : gv.data();
  std::fill(g, g + kWeights, 0);
  Work W;
  for (int b = 0; b < kNb; b++) {
    const uint8_t* r = ds.rec + size_t(a.idx[b]) * kRecord;
    one_sample(m, W, r, r[kNin], g);
  }
  uint32_t D[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  const auto& A = kep1_layers();
  for (int i = 0; i < kLayers; i++) {
    int32_t* gl = g + A[i].w_off;
    for (int f = 0; f < A[i].nw; f++) {
      const int32_t c = clipi(gl[f], -kClip, kClip);
      gl[f] = c;
      D[f & 7] += uint32_t(c) ^ (uint32_t(f) + 7919u * uint32_t(i + 1));
    }
  }
  for (int d = 0; d < 8; d++) st32(a.digest.data() + 4 * d, D[d]);
  uint8_t in[64];
  std::memcpy(in, a.digest.data(), 32);
  std::memcpy(in + 32, key, 32);
  a.ticket = blake3::hash(in, 64);
  return a;
}

std::vector<uint8_t> synthetic_dataset(uint32_t n) {
  std::vector<uint8_t> rec(size_t(n) * kRecord);
  uint8_t proto[2][kNin];
  for (int c = 0; c < 2; ++c) {
    uint8_t in[16];
    std::memcpy(in, "neb-syn2-proto", 14);
    in[14] = 1;  // KEP1
    in[15] = uint8_t(c);
    const auto key = blake3::hash(in, 16);
    chacha8_stream(key.data(), proto[c], kNin);
  }
  for (uint32_t i = 0; i < n; ++i) {
    uint8_t in[20], noise[kNin];
    std::memcpy(in, "neb-syn2-sample", 15);
    in[15] = 1;
    st32(in + 16, i);
    const auto key = blake3::hash(in, 20);
    chacha8_stream(key.data(), noise, kNin);
    uint8_t* r = rec.data() + size_t(i) * kRecord;
    for (int p = 0; p < kNin; ++p) r[p] = uint8_t(clipi((proto[i % 2][p] & 7) + (noise[p] & 3) - 1, 0, 7));
    r[kNin] = uint8_t(i % 2);
  }
  return rec;
}

bool ticket_le(const blake3::Hash& t, const uint8_t target[32]) {
  for (int i = 31; i >= 0; i--)
    if (t[i] != target[i]) return t[i] < target[i];
  return true;
}

}  // namespace xm::neb
