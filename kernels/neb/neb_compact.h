// NEB compact rows (xm_neb_mine8), included at the end of kernels/neb/neb.cu.
// conv layers 1-4: int8 per entry (0x80 = escape: the exact value is in the row's escape list), the layer-5 errors
// and inputs and the layer-6 errors and inputs as signed nibbles (entry e in byte e / 2, low nibble for even e),
// the mask, and the escape list: u8 count, then up to 64 entries (the table's capacity) {u16 conv index (0..1359), i16 value} at esc_at + 4.
// About 1.8 KB per row instead of 3.6 KB: the RTX 3060 is bound by the bytes it reads per attempt.

__device__ __forceinline__ int sx4(uint32_t n) { return (int)((n & 15u) ^ 8u) - 8; }

__device__ int esc_value(const uint8_t* row, uint32_t esc_at, uint32_t f) {
  const uint32_t n = row[esc_at];
  const uint32_t* e = (const uint32_t*)(row + esc_at + 4);
  for (uint32_t i = 0; i < n; i++)
    if ((e[i] & 0xFFFFu) == f) return (int)(int16_t)(e[i] >> 16);
  return -128;
}

// Nibble (lo or hi) of byte `at` of the 16 rows, packed into 4 words of sign-extended bytes (sample b in byte b % 4
// of word b / 4).
__device__ __forceinline__ void pack16n(const uint8_t* __restrict__ rows, const uint32_t* ro, uint32_t at, int hi,
                                        int w[4]) {
#pragma unroll
  for (int q = 0; q < 4; q++) {
    uint32_t v = 0;
#pragma unroll
    for (int k = 0; k < 4; k++) v |= ((uint32_t)sx4((uint32_t)rows[ro[4 * q + k] + at] >> (4 * hi)) & 0xFFu) << (8 * k);
    w[q] = (int)v;
  }
}

// Both nibbles of byte `at`: lo -> w0, hi -> w1.
__device__ __forceinline__ void pack16nn(const uint8_t* __restrict__ rows, const uint32_t* ro, uint32_t at, int w0[4],
                                         int w1[4]) {
#pragma unroll
  for (int q = 0; q < 4; q++) {
    uint32_t v0 = 0, v1 = 0;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const uint32_t b = rows[ro[4 * q + k] + at];
      v0 |= ((uint32_t)sx4(b) & 0xFFu) << (8 * k);
      v1 |= ((uint32_t)sx4(b >> 4) & 0xFFu) << (8 * k);
    }
    w0[q] = (int)v0;
    w1[q] = (int)v1;
  }
}

extern "C" __global__ void __launch_bounds__(32 * WARPS) xm_neb_mine8(NebArgs a, const uint8_t* __restrict__ rows,
                                                                     uint32_t nonce_base, uint32_t* __restrict__ hits,
                                                                     uint32_t max_hits, uint32_t count) {
  __shared__ int sd5[WARPS][32][4];
  __shared__ int sd6[WARPS][2][4];
  __shared__ uint32_t sro[WARPS][NEB_NB];  // byte offset of each sample's row
  __shared__ uint32_t skey[WARPS][8];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (blockIdx.x * WARPS + warp >= count) return;  // whole warps only
  const uint32_t nonce = nonce_base + blockIdx.x * WARPS + warp;
  const uint32_t* ro = sro[warp];
  {
    uint32_t key[8];
    uint32_t m[16] = {a.m1[0], a.m1[1], a.m1[2], nonce, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    b3(a.cv, m, 16, 2u | 8u, key);
    uint32_t u[16];
    chacha8(key, u);
    if (lane < 8) skey[warp][lane] = key[lane];
#pragma unroll
    for (int b = 0; b < NEB_NB; b++)
      if (lane == b) sro[warp][b] = (uint32_t)(((unsigned long long)u[b] * a.n) >> 32) * a.row;
  }
  WARP_SYNC();
  // Active layer-5 rows: the OR of the 16 masks. (Precomputing the rows with a single contributing sample per sample
  // made rows bigger and ran slower on the RTX 3060: 2026-12-01.)
  uint32_t mask = lane < NEB_NB ? *(const uint32_t*)(rows + ro[lane] + a.mask_at) : 0u;
  mask |= SHFL_XOR(mask, 1); mask |= SHFL_XOR(mask, 2); mask |= SHFL_XOR(mask, 4); mask |= SHFL_XOR(mask, 8);
  mask = SHFL(mask, 0);
  {
    int w[4];
    pack16n(rows, ro, a.d5_at + (lane >> 1), lane & 1, w);
    for (int q = 0; q < 4; q++) sd5[warp][lane][q] = w[q];
    if (lane < 2) {
      pack16n(rows, ro, a.d6_at, lane, w);
      for (int q = 0; q < 4; q++) sd6[warp][lane][q] = w[q];
    }
  }
  WARP_SYNC();

  // conv layers: 4 entries per 32-bit load; entry f = 4 lane + 128 j + i goes to digest lane 4 (lane & 1) + i
  // Bytes are summed biased (+128 each, so unsigned) two per 32-bit add: even bytes in se, odd bytes in so, 16-bit
  // halves (16 x 255 fits). Escapes: each row's escape passes (bit k: conv pass k, see build_table) say which rows a
  // pass must check, so most passes check none. (A sparse bitmap layout read fewer bytes but ran slower: 2026-12-01.)
  const uint32_t escm = lane < NEB_NB ? (uint32_t) * (const uint16_t*)(rows + ro[lane] + a.escmask_at) : 0u;
  uint32_t c4[4] = {0, 0, 0, 0};
  int pass = 0;
#pragma unroll 1
  for (int i = 0; i < 4; i++) {
    const uint32_t k0 = 7919u * (uint32_t)(i + 1), at = a.conv_at[i];  // int8 entries: conv index = byte offset
    for (uint32_t f0 = 0; f0 < a.conv_nw[i]; f0 += 128u, pass++) {
      const uint32_t f = f0 + 4u * (uint32_t)lane;
      uint32_t escb = (uint32_t)BALLOT((escm >> pass) & 1u) & 0xFFFFu;
      if (f >= a.conv_nw[i]) continue;
      uint32_t se = 0, so = 0;
#pragma unroll
      for (int b = 0; b < NEB_NB; b++) {
        const uint32_t u = *(const uint32_t*)(rows + ro[b] + at + f) ^ 0x80808080u;
        se += u & 0x00FF00FFu;
        so += (u >> 8) & 0x00FF00FFu;
      }
      int g0 = (int)(se & 0xFFFFu) - 2048, g2 = (int)(se >> 16) - 2048;
      int g1 = (int)(so & 0xFFFFu) - 2048, g3 = (int)(so >> 16) - 2048;
      while (escb) {
        const int b = __ffs(escb) - 1;
        escb &= escb - 1;
        const uint8_t* rb = rows + ro[b];
        const uint32_t w = *(const uint32_t*)(rb + at + f);
        if ((uint8_t)w == 0x80) g0 += esc_value(rb, a.esc_at, at + f) + 128;
        if ((uint8_t)(w >> 8) == 0x80) g1 += esc_value(rb, a.esc_at, at + f + 1) + 128;
        if ((uint8_t)(w >> 16) == 0x80) g2 += esc_value(rb, a.esc_at, at + f + 2) + 128;
        if ((uint8_t)(w >> 24) == 0x80) g3 += esc_value(rb, a.esc_at, at + f + 3) + 128;
      }
      c4[0] += (uint32_t)clipg(g0) ^ (f + k0);
      c4[1] += (uint32_t)clipg(g1) ^ (f + 1 + k0);
      c4[2] += (uint32_t)clipg(g2) ^ (f + 2 + k0);
      c4[3] += (uint32_t)clipg(g3) ^ (f + 3 + k0);
    }
  }
  // layer 5: inputs q0 = 2 lane + 64 j and q0 + 1 (one byte), digest lanes 2 (lane & 3) and 2 (lane & 3) + 1
  // Each active row adds clip(G) ^ kf; the sum of kf over the lane's entries of the active rows is subtracted once
  // below (the zero rows' kf are in base5). Three input pairs per pass, so each row's errors are read once per pass.
  uint32_t e5 = 0, o5 = 0;
  {
    const uint32_t k0 = 7919u * 5u;
#pragma unroll 1
    for (int jj = 0; jj < 12; jj += 3) {
      int x0[3][4], x1[3][4];
#pragma unroll
      for (int t = 0; t < 3; t++)
        pack16nn(rows, ro, a.x5_at + (uint32_t)lane + 32u * (uint32_t)(jj + t), x0[t], x1[t]);
      const uint32_t qb = 2u * (uint32_t)lane + 64u * (uint32_t)jj + k0;
      uint32_t m = mask;
      while (m) {
        const int o = __ffs(m) - 1;
        m &= m - 1;
        const int d0 = sd5[warp][o][0], d1 = sd5[warp][o][1], d2 = sd5[warp][o][2], d3 = sd5[warp][o][3];
        const uint32_t kb = (uint32_t)o * 768u + qb;
#pragma unroll
        for (int t = 0; t < 3; t++) {
          int g = dp4(d0, x0[t][0], 0);
          g = dp4(d1, x0[t][1], g);
          g = dp4(d2, x0[t][2], g);
          g = dp4(d3, x0[t][3], g);
          int h = dp4(d0, x1[t][0], 0);
          h = dp4(d1, x1[t][1], h);
          h = dp4(d2, x1[t][2], h);
          h = dp4(d3, x1[t][3], h);
          const uint32_t kf = kb + 64u * (uint32_t)t;
          e5 += (uint32_t)clipg(g) ^ kf;
          o5 += (uint32_t)clipg(h) ^ (kf + 1u);
        }
      }
    }
    // sum of kf = o 768 + q0 + k0 over active rows o and the lane's 12 q0 = 2 lane + 64 j
    const uint32_t cnt = (uint32_t)__popc(mask);
    uint32_t so = 0;
    for (uint32_t m = mask; m; m &= m - 1) so += (uint32_t)(__ffs(m) - 1);
    const uint32_t ke = 12u * 768u * so + cnt * (24u * (uint32_t)lane + 64u * 66u + 12u * k0);
    e5 -= ke;
    o5 -= ke + 12u * cnt;
  }
  // layer 6 (2 x 32): lane = input, digest lane lane & 7
  uint32_t c6 = 0;
  {
    const uint32_t k0 = 7919u * 6u;
    int x[4];
    pack16n(rows, ro, a.x6_at + (lane >> 1), lane & 1, x);
#pragma unroll
    for (int o = 0; o < 2; o++) {
      int g = dp4(sd6[warp][o][0], x[0], 0);
      g = dp4(sd6[warp][o][1], x[1], g);
      g = dp4(sd6[warp][o][2], x[2], g);
      g = dp4(sd6[warp][o][3], x[3], g);
      c6 += (uint32_t)clipg(g) ^ ((uint32_t)o * 32u + (uint32_t)lane + k0);
    }
  }
  // reductions: conv over lanes with equal (lane & 1); layer 5 over equal (lane & 3); layer 6 over equal (lane & 7)
#pragma unroll
  for (int i = 0; i < 4; i++) {
    c4[i] += SHFL_XOR(c4[i], 2);
    c4[i] += SHFL_XOR(c4[i], 4);
    c4[i] += SHFL_XOR(c4[i], 8);
    c4[i] += SHFL_XOR(c4[i], 16);
  }
  e5 += SHFL_XOR(e5, 4); e5 += SHFL_XOR(e5, 8); e5 += SHFL_XOR(e5, 16);
  o5 += SHFL_XOR(o5, 4); o5 += SHFL_XOR(o5, 8); o5 += SHFL_XOR(o5, 16);
  c6 += SHFL_XOR(c6, 8); c6 += SHFL_XOR(c6, 16);
  uint32_t m[16];
#pragma unroll
  for (int l = 0; l < 8; l++) {
    const uint32_t cv = SHFL(c4[l & 3], l >> 2);  // digest lane l: conv sums held by lane l >> 2
    const uint32_t e = SHFL(e5, l >> 1), o = SHFL(o5, l >> 1);
    m[l] = cv + ((l & 1) ? o : e) + SHFL(c6, l) + a.base5[l];
    m[8 + l] = skey[warp][l];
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
