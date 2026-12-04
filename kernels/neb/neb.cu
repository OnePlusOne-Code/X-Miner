// NEB nebhash v2 (KEP1) nonce search from a table of per-sample factors. One warp (CUDA) / wave32 (RDNA) per attempt.
//
// For one model the host evaluates every sample of the dataset once and stores a row per sample:
//   conv layers 1-4: the sample's gradient entries (int16, or int32 for a layer whose values do not fit),
//   layer 5 (768 -> 32): the 32 errors d and the 768 inputs x (int8): its gradient is the outer product d x,
//   layer 6 (32 -> 2): the 2 errors and the 32 inputs,
//   a 32-bit mask of the non-zero layer-5 errors.
// An attempt: key = BLAKE3(header) (block 0 is a host midstate), 16 sample indices from ChaCha8(key), the sum of the
// 16 rows' gradients clipped to +-256, the digest lanes D[f & 7] += clip(G_f) ^ (f + 7919 (layer + 1)), and
// ticket = BLAKE3(digest || key). Layer-5 rows whose 16 errors are all zero have G = 0: their part of the digest is a
// constant (base5) the host adds, so only active rows are computed, as corrections (clip(G) ^ k) - k.
// Every lane handles entries f = lane + 32 j, so its digest lane is always lane & 7.
#if defined(__HIP__)
#include <hip/hip_runtime.h>
#endif
#include <stdint.h>

#ifdef __HIPCC__  // wave32 on RDNA
#define SHFL_XOR(x, m) __shfl_xor((x), (m), 32)
#define SHFL(x, l) __shfl((x), (l), 32)
#define WARP_SYNC() __builtin_amdgcn_wave_barrier()
#define BALLOT(p) __ballot((int)(p))
#if defined(__GFX11__) || defined(__GFX12__)  // RDNA3/4: v_dot4_i32_iu8
__device__ __forceinline__ int dp4(int a, int b, int c) { return __builtin_amdgcn_sudot4(true, a, true, b, c, false); }
#elif defined(__gfx1011__) || defined(__gfx1012__) || defined(__gfx1030__) || defined(__gfx1031__) ||     defined(__gfx1032__) || defined(__gfx1034__)  // v_dot4_i32_i8
__device__ __forceinline__ int dp4(int a, int b, int c) { return __builtin_amdgcn_sdot4(a, b, c, false); }
#else  // RDNA1 gfx1010 and the family-generic objects: no dot instructions
__device__ __forceinline__ int dp4(int a, int b, int c) {
  return c + (int8_t)a * (int8_t)b + (int8_t)(a >> 8) * (int8_t)(b >> 8) + (int8_t)(a >> 16) * (int8_t)(b >> 16) +
         (int8_t)(a >> 24) * (int8_t)(b >> 24);
}
#endif
#else
#define SHFL_XOR(x, m) __shfl_xor_sync(0xffffffffu, (x), (m))
#define SHFL(x, l) __shfl_sync(0xffffffffu, (x), (l))
#define WARP_SYNC() __syncwarp()
#define BALLOT(p) __ballot_sync(0xffffffffu, (int)(p))
__device__ __forceinline__ int dp4(int a, int b, int c) { return __dp4a(a, b, c); }
#endif

#define NEB_NB 16
#ifndef NEB_B3_UNROLL
#define NEB_B3_UNROLL 7  // BLAKE3 rounds unrolled (rolled, 3060 TESS -7.5%)
#endif
#ifndef NEB_CC_UNROLL  // ChaCha8 double rounds unrolled (3060 TESS 4 -> 2: 344.4 -> 348.0 MH/s; 9070 XT: a tie, kept at 4)
#if defined(__CUDA_ARCH__)
#define NEB_CC_UNROLL 2
#else
#define NEB_CC_UNROLL 4
#endif
#endif
#define NEB_CLIP 256
#define WARPS 8  // attempts per block

// Must match struct NebArgs in src/algo/neb/neb_gpu.cpp.
struct NebArgs {
  uint32_t cv[8];      // BLAKE3 chaining value after header block 0 (bytes 0..63)
  uint32_t m1[3];      // header block 1 words 0..2 (body_root[28..32], time, bits); word 3 is the nonce
  uint32_t target[8];  // pool target, little-endian words (word 7 most significant)
  uint32_t base5[8];   // sum over layer 5 of (f + 7919 * 5), per digest lane
  uint32_t n;          // samples in the dataset
  uint32_t row;        // bytes per row
  uint32_t conv_at[4], conv_nw[4], conv_wide[4];  // byte offset, entries, int32 (1) or int16 (0)
  uint32_t d5_at, x5_at, d6_at, x6_at, mask_at;   // byte offsets in a row
  uint32_t esc_at;  // compact rows (xm_neb_mine8): the escape list of conv values outside -127..127
  uint32_t escmask_at;  // compact rows: u16, bit k = the row has escapes in conv pass k
};

__device__ __constant__ uint32_t kIV[8] = {0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
                                          0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u};

__device__ __forceinline__ uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
__device__ __forceinline__ uint32_t rotl(uint32_t x, int n) { return (x << n) | (x >> (32 - n)); }

#define G3(a, b, c, d, mx, my)                          \
  v[a] = v[a] + v[b] + (mx); v[d] = rotr(v[d] ^ v[a], 16); \
  v[c] = v[c] + v[d];        v[b] = rotr(v[b] ^ v[c], 12); \
  v[a] = v[a] + v[b] + (my); v[d] = rotr(v[d] ^ v[a], 8);  \
  v[c] = v[c] + v[d];        v[b] = rotr(v[b] ^ v[c], 7);

// One BLAKE3 compression, counter 0; returns the first 8 words of the output.
__device__ void b3(const uint32_t cv[8], uint32_t m[16], uint32_t blen, uint32_t flags, uint32_t out[8]) {
  uint32_t v[16];
  for (int i = 0; i < 8; i++) v[i] = cv[i];
  v[8] = kIV[0]; v[9] = kIV[1]; v[10] = kIV[2]; v[11] = kIV[3];
  v[12] = 0; v[13] = 0; v[14] = blen; v[15] = flags;
  const uint8_t perm[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
#pragma unroll NEB_B3_UNROLL
  for (int r = 0; r < 7; r++) {
    G3(0, 4, 8, 12, m[0], m[1]) G3(1, 5, 9, 13, m[2], m[3]) G3(2, 6, 10, 14, m[4], m[5]) G3(3, 7, 11, 15, m[6], m[7])
    G3(0, 5, 10, 15, m[8], m[9]) G3(1, 6, 11, 12, m[10], m[11]) G3(2, 7, 8, 13, m[12], m[13]) G3(3, 4, 9, 14, m[14], m[15])
    if (r < 6) {
      uint32_t t[16];
#pragma unroll
      for (int i = 0; i < 16; i++) t[i] = m[perm[i]];
#pragma unroll
      for (int i = 0; i < 16; i++) m[i] = t[i];
    }
  }
  for (int i = 0; i < 8; i++) out[i] = v[i] ^ v[i + 8];
}

#define QR(a, b, c, d) \
  x[a] += x[b]; x[d] = rotl(x[d] ^ x[a], 16); x[c] += x[d]; x[b] = rotl(x[b] ^ x[c], 12); \
  x[a] += x[b]; x[d] = rotl(x[d] ^ x[a], 8);  x[c] += x[d]; x[b] = rotl(x[b] ^ x[c], 7);

// First 16 words of ChaCha8 block 0 (zero nonce) for a 32-byte key.
__device__ void chacha8(const uint32_t key[8], uint32_t out[16]) {
  uint32_t s[16], x[16];
  s[0] = 0x61707865u; s[1] = 0x3320646eu; s[2] = 0x79622d32u; s[3] = 0x6b206574u;
  for (int i = 0; i < 8; i++) s[4 + i] = key[i];
  s[12] = s[13] = s[14] = s[15] = 0;
  for (int i = 0; i < 16; i++) x[i] = s[i];
#pragma unroll NEB_CC_UNROLL
  for (int r = 0; r < 4; r++) {
    QR(0, 4, 8, 12) QR(1, 5, 9, 13) QR(2, 6, 10, 14) QR(3, 7, 11, 15)
    QR(0, 5, 10, 15) QR(1, 6, 11, 12) QR(2, 7, 8, 13) QR(3, 4, 9, 14)
  }
  for (int i = 0; i < 16; i++) out[i] = x[i] + s[i];
}

__device__ __forceinline__ int clipg(int g) { return g < -NEB_CLIP ? -NEB_CLIP : (g > NEB_CLIP ? NEB_CLIP : g); }

// Packs byte `at` of the 16 rows into 4 words, sample b in byte b % 4 of word b / 4.
__device__ __forceinline__ void pack16(const uint8_t* const rp[NEB_NB], uint32_t at, int w[4]) {
#pragma unroll
  for (int q = 0; q < 4; q++)
    w[q] = (int)((uint32_t)rp[4 * q][at] | (uint32_t)rp[4 * q + 1][at] << 8 | (uint32_t)rp[4 * q + 2][at] << 16 |
                 (uint32_t)rp[4 * q + 3][at] << 24);
}

extern "C" __global__ void __launch_bounds__(32 * WARPS) xm_neb_mine(NebArgs a, const uint8_t* __restrict__ rows,
                                                                    uint32_t nonce_base, uint32_t* __restrict__ hits,
                                                                    uint32_t max_hits, uint32_t count) {
  __shared__ int sd5[WARPS][32][4];
  __shared__ int sd6[WARPS][2][4];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (blockIdx.x * WARPS + warp >= count) return;  // whole warps only
  const uint32_t nonce = nonce_base + blockIdx.x * WARPS + warp;

  // key = BLAKE3(header): block 1 = header bytes 64..79 (16 bytes), CHUNK_END | ROOT
  uint32_t key[8];
  {
    uint32_t m[16] = {a.m1[0], a.m1[1], a.m1[2], nonce, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    b3(a.cv, m, 16, 2u | 8u, key);
  }
  const uint8_t* rp[NEB_NB];
  {
    uint32_t u[16];
    chacha8(key, u);
#pragma unroll
    for (int b = 0; b < NEB_NB; b++) rp[b] = rows + (size_t)(uint32_t)(((unsigned long long)u[b] * a.n) >> 32) * a.row;
  }

  // active layer-5 rows: OR of the 16 masks
  uint32_t mask = lane < NEB_NB ? *(const uint32_t*)(rp[lane] + a.mask_at) : 0u;
  mask |= SHFL_XOR(mask, 1); mask |= SHFL_XOR(mask, 2); mask |= SHFL_XOR(mask, 4); mask |= SHFL_XOR(mask, 8);
  mask = SHFL(mask, 0);

  // the errors of layers 5 and 6, packed 4 samples per word
  {
    int w[4];
    pack16(rp, a.d5_at + lane, w);
    for (int q = 0; q < 4; q++) sd5[warp][lane][q] = w[q];
    if (lane < 2) {
      pack16(rp, a.d6_at + lane, w);
      for (int q = 0; q < 4; q++) sd6[warp][lane][q] = w[q];
    }
  }
  WARP_SYNC();

  uint32_t acc = 0;
  // conv layers 1-4: every entry
#pragma unroll 1
  for (int i = 0; i < 4; i++) {
    const uint32_t k0 = 7919u * (uint32_t)(i + 1), at = a.conv_at[i];
    if (a.conv_wide[i]) {
      for (uint32_t f = lane; f < a.conv_nw[i]; f += 32) {
        int g = 0;
#pragma unroll
        for (int b = 0; b < NEB_NB; b++) g += *(const int32_t*)(rp[b] + at + 4 * f);
        acc += (uint32_t)clipg(g) ^ (f + k0);
      }
    } else {
      for (uint32_t f = lane; f < a.conv_nw[i]; f += 32) {
        int g = 0;
#pragma unroll
        for (int b = 0; b < NEB_NB; b++) g += *(const int16_t*)(rp[b] + at + 2 * f);
        acc += (uint32_t)clipg(g) ^ (f + k0);
      }
    }
  }
  // layer 5: the active rows only, as corrections to base5
  {
    const uint32_t k0 = 7919u * 5u;
#pragma unroll 1
    for (int j = 0; j < 24; j++) {
      const uint32_t q = (uint32_t)lane + 32u * (uint32_t)j;
      int x[4];
      pack16(rp, a.x5_at + q, x);
      uint32_t m = mask;
      while (m) {
        const int o = __ffs(m) - 1;
        m &= m - 1;
        int g = dp4(sd5[warp][o][0], x[0], 0);
        g = dp4(sd5[warp][o][1], x[1], g);
        g = dp4(sd5[warp][o][2], x[2], g);
        g = dp4(sd5[warp][o][3], x[3], g);
        const uint32_t kf = (uint32_t)o * 768u + q + k0;
        acc += ((uint32_t)clipg(g) ^ kf) - kf;
      }
    }
  }
  // layer 6 (2 x 32): lane = input
  {
    const uint32_t k0 = 7919u * 6u;
    int x[4];
    pack16(rp, a.x6_at + lane, x);
#pragma unroll
    for (int o = 0; o < 2; o++) {
      int g = dp4(sd6[warp][o][0], x[0], 0);
      g = dp4(sd6[warp][o][1], x[1], g);
      g = dp4(sd6[warp][o][2], x[2], g);
      g = dp4(sd6[warp][o][3], x[3], g);
      acc += (uint32_t)clipg(g) ^ ((uint32_t)o * 32u + (uint32_t)lane + k0);
    }
  }
  // digest lanes: D[l] = sum of acc over lanes l, l+8, l+16, l+24, plus base5
  acc += SHFL_XOR(acc, 8);
  acc += SHFL_XOR(acc, 16);
  if (lane < 8) acc += a.base5[lane];
  uint32_t m[16];
#pragma unroll
  for (int i = 0; i < 8; i++) {
    m[i] = SHFL(acc, i);
    m[8 + i] = key[i];
  }
  if (lane != 0) return;
  uint32_t t[8];
  b3(kIV, m, 64, 1u | 2u | 8u, t);
  bool ok = true;
  for (int k = 7; k >= 0; k--)
    if (t[k] != a.target[k]) {
      ok = t[k] < a.target[k];
      break;
    }
  if (ok) {
    const uint32_t at = atomicAdd(hits, 1u);
    if (at < max_hits) hits[1 + at] = nonce;
  }
}

#include "neb/neb_compact.h"
#include "neb/neb_v3.h"
#include "neb/neb_sub.h"
#include "neb/neb_pairs.h"
