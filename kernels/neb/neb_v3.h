// NEB channel-compacted rows (xm_neb_mine9), included at the end of kernels/neb/neb.cu.
//
// The gradient of conv layer 2 or 4 for one output channel is 40 contiguous entries (8 inputs x kernel 5), and it is
// all zero when that channel's error is zero for the sample: 68% (Kepler) to 81% (TESS) of these blocks are dead. A
// sample whose 32 layer-5 errors are all zero (59-80% of samples) adds nothing to layer 5, so its 384 bytes of inputs
// are never needed. Rows therefore have variable length, found through a table of row offsets:
//   0  u32 layer-5 mask (non-zero errors)     4  u32 alive-channel mask (bits 0-15 layer 2, 16-31 layer 4)
//   8  u32 alive channels whose block has a high plane  12 u32 flags (bit 0: layers 1/3 have an escaped value)
//   16 u16 offset of the alive blocks          18 u16 offset of the escape list
//   20 layer-5 errors (32 nibbles)  36 layer-6 errors (2 nibbles)  40 layer-6 inputs (32 nibbles)
//   56 layers 1 and 3 (80 int8, 0x80 = escaped)  136 layer-5 inputs (768 nibbles, stored as x + 8), only when the
//   layer-5 mask is set
//   then the alive blocks in channel order: 40 int8 entries, or 80 bytes (low bytes, then high bytes: value = low +
//   256 high) for a block with a value outside -128..127; then the escape list of layers 1/3: u16 count, entries at +4
//   {u16 conv index, i16 value}. The first 512 bytes of the table are zero: padded block reads and absent inputs point there.
#define V3_L5MASK 0
#define V3_CHMASK 4
#define V3_ESCBLK 8
#define V3_FLAGS 12
#define V3_BLKAT 16
#define V3_ESCAT 18
#define V3_D5 20
#define V3_D6 36
#define V3_X6 40
#define V3_C13 56
#define V3_X5 136

// Byte `at` of 4 rows (samples 4q..4q+3) as one word, then its low and high nibbles: the inputs are stored biased
// (x + 8, 0..15), so each nibble is already a valid signed byte and no sign extension is needed.
__device__ __forceinline__ void pack16b(const uint8_t* __restrict__ rows, const uint32_t* ro, uint32_t at, int w0[4],
                                        int w1[4]) {
#pragma unroll
  for (int q = 0; q < 4; q++) {
    const uint32_t v = (uint32_t)rows[ro[4 * q] + at] | (uint32_t)rows[ro[4 * q + 1] + at] << 8 |
                       (uint32_t)rows[ro[4 * q + 2] + at] << 16 | (uint32_t)rows[ro[4 * q + 3] + at] << 24;
    w0[q] = (int)(v & 0x0F0F0F0Fu);
    w1[q] = (int)((v >> 4) & 0x0F0F0F0Fu);
  }
}

__device__ int esc_value16(const uint8_t* row, uint32_t f) {
  const uint32_t at = *(const uint16_t*)(row + V3_ESCAT);
  const uint32_t n = *(const uint16_t*)(row + at);
  const uint32_t* e = (const uint32_t*)(row + at + 4);
  for (uint32_t i = 0; i < n; i++)
    if ((e[i] & 0xFFFFu) == f) return (int)(int16_t)(e[i] >> 16);
  return -128;
}

// Layer 5 for NW words of 4 contributing samples (the samples with layer-5 errors are packed first; NW = ceil(K / 4)),
// one compiled copy per NW so the inner loop has no branches. Inputs q0 = 2 lane + 64 j and q0 + 1, digest lanes
// 2 (lane & 3) and 2 (lane & 3) + 1. Rows in `safe` cannot reach the clip and skip it. Adds clip(G) ^ kf per entry.
template <int NW>
__device__ __forceinline__ void l5_rows(const uint8_t* __restrict__ rows, const uint32_t* xo, const int (*sd)[5],
                                        uint32_t mask, uint32_t safe, int lane, uint32_t& e5, uint32_t& o5) {
  const uint32_t k0 = 7919u * 5u;
#pragma unroll 1
  for (int jj = 0; jj < 12; jj += 3) {
    int x0[3][NW], x1[3][NW];
#pragma unroll
    for (int t = 0; t < 3; t++) {
      const uint32_t at = (uint32_t)lane + 32u * (uint32_t)(jj + t);
#pragma unroll
      for (int q = 0; q < NW; q++) {
        const uint32_t v = (uint32_t)rows[xo[4 * q] + at] | (uint32_t)rows[xo[4 * q + 1] + at] << 8 |
                           (uint32_t)rows[xo[4 * q + 2] + at] << 16 | (uint32_t)rows[xo[4 * q + 3] + at] << 24;
        x0[t][q] = (int)(v & 0x0F0F0F0Fu);
        x1[t][q] = (int)((v >> 4) & 0x0F0F0F0Fu);
      }
    }
    const uint32_t qb = 2u * (uint32_t)lane + 64u * (uint32_t)jj + k0;
    for (uint32_t m = safe; m; m &= m - 1) {
      const int o = __ffs(m) - 1;
      int d[NW];
#pragma unroll
      for (int q = 0; q < NW; q++) d[q] = sd[o][q];
      const int bz = sd[o][4];
      const uint32_t kb = (uint32_t)o * 768u + qb;
#pragma unroll
      for (int t = 0; t < 3; t++) {
        int g = bz, h = bz;
#pragma unroll
        for (int q = 0; q < NW; q++) {
          g = dp4(d[q], x0[t][q], g);
          h = dp4(d[q], x1[t][q], h);
        }
        const uint32_t kf = kb + 64u * (uint32_t)t;
        e5 += (uint32_t)g ^ kf;
        o5 += (uint32_t)h ^ (kf + 1u);
      }
    }
    for (uint32_t m = mask & ~safe; m; m &= m - 1) {
      const int o = __ffs(m) - 1;
      int d[NW];
#pragma unroll
      for (int q = 0; q < NW; q++) d[q] = sd[o][q];
      const int bz = sd[o][4];
      const uint32_t kb = (uint32_t)o * 768u + qb;
#pragma unroll
      for (int t = 0; t < 3; t++) {
        int g = bz, h = bz;
#pragma unroll
        for (int q = 0; q < NW; q++) {
          g = dp4(d[q], x0[t][q], g);
          h = dp4(d[q], x1[t][q], h);
        }
        const uint32_t kf = kb + 64u * (uint32_t)t;
        e5 += (uint32_t)clipg(g) ^ kf;
        o5 += (uint32_t)clipg(h) ^ (kf + 1u);
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(32 * WARPS) xm_neb_mine9(NebArgs a, const uint8_t* __restrict__ rows,
                                                                     const uint32_t* __restrict__ rowoff,
                                                                     uint32_t nonce_base, uint32_t* __restrict__ hits,
                                                                     uint32_t max_hits, uint32_t count) {
  __shared__ int sd5[WARPS][32][5];  // 4 words of errors (4 samples each) and -8 x (sum of the 16 errors)
  __shared__ int sd6[WARPS][2][4];
  __shared__ uint32_t sro[WARPS][NEB_NB];   // row offsets
  __shared__ uint32_t s5r[WARPS][NEB_NB];   // rows of the samples with layer-5 errors first, then the zero block
  __shared__ uint32_t s5x[WARPS][NEB_NB];   // their layer-5 inputs
  __shared__ uint32_t slist[WARPS][32][NEB_NB];  // per alive channel: block offset | sample << 27 | high plane << 31
  __shared__ uint32_t scnt[WARPS][32];
  __shared__ uint32_t sdig[WARPS][8];
  // Each thread hashes one nonce (key, 16 row indices) into shared memory; each warp then evaluates 32 attempts one
  // after another; each thread finally hashes its attempt's digest. Hashing once per nonce instead of once per lane.
  __shared__ uint32_t bkey[WARPS * 32][8];
  __shared__ uint32_t bidx[WARPS * 32][8];  // 16 u16 row indices; then the attempt's 8 digest words
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const uint32_t first = blockIdx.x * WARPS * 32u;
  {
    const uint32_t ai = first + threadIdx.x;
    if (ai < count) {
      uint32_t key[8];
      uint32_t m[16] = {a.m1[0], a.m1[1], a.m1[2], nonce_base + ai, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
      b3(a.cv, m, 16, 2u | 8u, key);
      uint32_t u[16];
      chacha8(key, u);
#pragma unroll
      for (int i = 0; i < 8; i++) {
        bkey[threadIdx.x][i] = key[i];
        bidx[threadIdx.x][i] = (uint32_t)(((unsigned long long)u[2 * i] * a.n) >> 32) |
                               (uint32_t)(((unsigned long long)u[2 * i + 1] * a.n) >> 32) << 16;
      }
    }
  }
  __syncthreads();
  const uint32_t* ro = sro[warp];
#pragma unroll 1
  for (int s = 0; s < 32; s++) {
    const int att = warp * 32 + s;
    if (first + (uint32_t)att >= count) break;  // whole warps
    uint32_t mine = 0, chm = 0, escb = 0, blkat = 0, flags = 0;
    int sabs = 0;  // lane o: sum over the 16 samples of |error o|
    if (lane < 8) sdig[warp][lane] = 0;
    if (lane < NEB_NB) {
      const uint32_t idx = (bidx[att][lane >> 1] >> (16 * (lane & 1))) & 0xFFFFu;
      const uint32_t r = rowoff[idx];
      const uint8_t* rb = rows + r;
      mine = *(const uint32_t*)(rb + V3_L5MASK);
      chm = *(const uint32_t*)(rb + V3_CHMASK);
      escb = *(const uint32_t*)(rb + V3_ESCBLK);
      flags = *(const uint32_t*)(rb + V3_FLAGS);
      blkat = *(const uint16_t*)(rb + V3_BLKAT);
      sro[warp][lane] = r;
    }
    // Only the samples with layer-5 errors (59-80% have none) take part in layer 5: packed first, so a layer-5 sum
    // needs nw = ceil(K / 4) dot products instead of 4.
    const uint32_t cm = (uint32_t)BALLOT(mine != 0u) & 0xFFFFu;
    const int nw = (__popc(cm) + 3) >> 2;
    WARP_SYNC();
    if (lane < NEB_NB) {
      const uint32_t below = (1u << lane) - 1u;
      const int k = mine ? __popc(cm & below) : __popc(cm) + __popc(~cm & 0xFFFFu & below);
      s5r[warp][k] = mine ? sro[warp][lane] : 0u;
      s5x[warp][k] = mine ? sro[warp][lane] + V3_X5 : 0u;
    }
    WARP_SYNC();
    uint32_t mask = mine;
    mask |= SHFL_XOR(mask, 1); mask |= SHFL_XOR(mask, 2); mask |= SHFL_XOR(mask, 4); mask |= SHFL_XOR(mask, 8);
    mask = SHFL(mask, 0);
    {
      int w[4];
      pack16n(rows, s5r[warp], V3_D5 + (lane >> 1), lane & 1, w);
      int sd = 0, sa = 0;
      for (int q = 0; q < 4; q++) {
        sd5[warp][lane][q] = w[q];
        sd = dp4(w[q], 0x01010101, sd);
        for (int k = 0; k < 4; k++) {
          const int v = (int)(int8_t)(w[q] >> (8 * k));
          sa += v < 0 ? -v : v;
        }
      }
      sd5[warp][lane][4] = -8 * sd;  // the inputs are stored as x + 8
      sabs = sa;
      if (lane < 2) {
        pack16n(rows, ro, V3_D6, lane, w);
        for (int q = 0; q < 4; q++) sd6[warp][lane][q] = w[q];
      }
    }
    // The contributor list of each layer-2/4 channel (lane = channel), padded reads go to the zero block.
    {
      uint32_t n = 0;
      for (int b = 0; b < NEB_NB; b++) {
        const uint32_t cb = SHFL(chm, b), eb = SHFL(escb, b), ab = SHFL(blkat, b), rb = ro[b];
        if ((cb >> lane) & 1u) {
          const uint32_t below = (1u << lane) - 1u;  // blocks with a large value are 80 bytes: low plane, high plane
          const uint32_t off = rb + ab + 40u * (uint32_t)__popc(cb & below) + 40u * (uint32_t)__popc(eb & below);
          slist[warp][lane][n++] = off | ((uint32_t)b << 27) | (((eb >> lane) & 1u) << 31);
        }
      }
      scnt[warp][lane] = n;
    }
    const uint32_t flags13 = SHFL(flags, 0) | SHFL(flags, 1) | SHFL(flags, 2) | SHFL(flags, 3) | SHFL(flags, 4) |
                             SHFL(flags, 5) | SHFL(flags, 6) | SHFL(flags, 7) | SHFL(flags, 8) | SHFL(flags, 9) |
                             SHFL(flags, 10) | SHFL(flags, 11) | SHFL(flags, 12) | SHFL(flags, 13) | SHFL(flags, 14) |
                             SHFL(flags, 15);
    WARP_SYNC();

    // Conv entries, 4 per lane per word: digest lane 4 ((word % 10) & 1) + i, collected in sdig.
    uint32_t c4[4] = {0, 0, 0, 0};
    // layers 1 and 3: 80 bytes at V3_C13, lanes 0-19 one word each
    if (lane < 20) {
      const uint32_t w = (uint32_t)lane, layer = w < 10 ? 0u : 2u, f = 4u * (w % 10u);
      const uint32_t k0 = 7919u * (layer + 1u), gbase = layer == 0 ? 0u : 680u;
      uint32_t se = 0, so = 0;
  #pragma unroll
      for (int b = 0; b < NEB_NB; b++) {
        const uint32_t u = *(const uint32_t*)(rows + ro[b] + V3_C13 + 4u * w) ^ 0x80808080u;
        se += u & 0x00FF00FFu;
        so += (u >> 8) & 0x00FF00FFu;
      }
      int g0 = (int)(se & 0xFFFFu) - 2048, g2 = (int)(se >> 16) - 2048;
      int g1 = (int)(so & 0xFFFFu) - 2048, g3 = (int)(so >> 16) - 2048;
      if (flags13 & 1u)
        for (int b = 0; b < NEB_NB; b++) {
          const uint8_t* rb = rows + ro[b];
          const uint32_t v = *(const uint32_t*)(rb + V3_C13 + 4u * w);
          if ((uint8_t)v == 0x80) g0 += esc_value16(rb, gbase + f) + 128;
          if ((uint8_t)(v >> 8) == 0x80) g1 += esc_value16(rb, gbase + f + 1) + 128;
          if ((uint8_t)(v >> 16) == 0x80) g2 += esc_value16(rb, gbase + f + 2) + 128;
          if ((uint8_t)(v >> 24) == 0x80) g3 += esc_value16(rb, gbase + f + 3) + 128;
        }
      c4[0] += (uint32_t)clipg(g0) ^ (f + k0);
      c4[1] += (uint32_t)clipg(g1) ^ (f + 1 + k0);
      c4[2] += (uint32_t)clipg(g2) ^ (f + 2 + k0);
      c4[3] += (uint32_t)clipg(g3) ^ (f + 3 + k0);
    }
    // layers 2 and 4: three channels per pass, lanes 0-29 = (channel within the pass, word of the block)
  #pragma unroll 1
    for (int p = 0; p < 11; p++) {
      const int ch = 3 * p + lane / 10, k = lane % 10;
      if (lane >= 30 || ch >= 32) continue;
      const uint32_t n = scnt[warp][ch];
      const uint32_t* lst = slist[warp][ch];
      uint32_t se = 0, so = 0, he = 0, ho = 0, nh = 0;
      for (uint32_t j = 0; j < n; j++) {
        const uint32_t e = lst[j];
        const uint8_t* bp = rows + (e & 0x07FFFFFFu) + 4u * (uint32_t)k;
        const uint32_t u = *(const uint32_t*)bp ^ 0x80808080u;
        se += u & 0x00FF00FFu;
        so += (u >> 8) & 0x00FF00FFu;
        if (e >> 31) {  // a block with a value outside -128..127: value = low byte + 256 x high byte
          const uint32_t h = *(const uint32_t*)(bp + 40) ^ 0x80808080u;
          he += h & 0x00FF00FFu;
          ho += (h >> 8) & 0x00FF00FFu;
          nh++;
        }
      }
      const int bias = (int)(128u * n), hb = (int)(128u * nh);
      const int g0 = (int)(se & 0xFFFFu) - bias + 256 * ((int)(he & 0xFFFFu) - hb);
      const int g2 = (int)(se >> 16) - bias + 256 * ((int)(he >> 16) - hb);
      const int g1 = (int)(so & 0xFFFFu) - bias + 256 * ((int)(ho & 0xFFFFu) - hb);
      const int g3 = (int)(so >> 16) - bias + 256 * ((int)(ho >> 16) - hb);
      const uint32_t layer = ch < 16 ? 1u : 3u, o = (uint32_t)(ch & 15);
      const uint32_t f = o * 40u + 4u * (uint32_t)k;
      const uint32_t k0 = 7919u * (layer + 1u);
      c4[0] += (uint32_t)clipg(g0) ^ (f + k0);
      c4[1] += (uint32_t)clipg(g1) ^ (f + 1 + k0);
      c4[2] += (uint32_t)clipg(g2) ^ (f + 2 + k0);
      c4[3] += (uint32_t)clipg(g3) ^ (f + 3 + k0);
    }
    {
      const int par = (lane % 10) & 1;
  #pragma unroll
      for (int i = 0; i < 4; i++)
        if (c4[i]) atomicAdd(&sdig[warp][4 * par + i], c4[i]);
    }

    // layer 5 (l5_rows): a row whose 16 errors sum to at most 32 in absolute value cannot reach the clip (|x| <= 8)
    const uint32_t safe = (uint32_t)BALLOT(sabs <= 32) & mask;
    uint32_t e5 = 0, o5 = 0;
    {
      const uint32_t k0 = 7919u * 5u;
      switch (nw) {
        case 1: l5_rows<1>(rows, s5x[warp], sd5[warp], mask, safe, lane, e5, o5); break;
        case 2: l5_rows<2>(rows, s5x[warp], sd5[warp], mask, safe, lane, e5, o5); break;
        case 3: l5_rows<3>(rows, s5x[warp], sd5[warp], mask, safe, lane, e5, o5); break;
        case 4: l5_rows<4>(rows, s5x[warp], sd5[warp], mask, safe, lane, e5, o5); break;
        default: break;  // no sample has layer-5 errors: every row is zero (base5)
      }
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
      pack16n(rows, ro, V3_X6 + (lane >> 1), lane & 1, x);
  #pragma unroll
      for (int o = 0; o < 2; o++) {
        int g = dp4(sd6[warp][o][0], x[0], 0);
        g = dp4(sd6[warp][o][1], x[1], g);
        g = dp4(sd6[warp][o][2], x[2], g);
        g = dp4(sd6[warp][o][3], x[3], g);
        c6 += (uint32_t)clipg(g) ^ ((uint32_t)o * 32u + (uint32_t)lane + k0);
      }
    }
    e5 += SHFL_XOR(e5, 4); e5 += SHFL_XOR(e5, 8); e5 += SHFL_XOR(e5, 16);
    o5 += SHFL_XOR(o5, 4); o5 += SHFL_XOR(o5, 8); o5 += SHFL_XOR(o5, 16);
    c6 += SHFL_XOR(c6, 8); c6 += SHFL_XOR(c6, 16);
    WARP_SYNC();
#pragma unroll
    for (int l = 0; l < 8; l++) {
      const uint32_t e = SHFL(e5, l >> 1), o = SHFL(o5, l >> 1);
      const uint32_t d = sdig[warp][l] + ((l & 1) ? o : e) + SHFL(c6, l) + a.base5[l];
      if (lane == l) bidx[att][l] = d;
    }
    WARP_SYNC();
  }
  __syncthreads();
  {
    const uint32_t ai = first + threadIdx.x;
    if (ai >= count) return;
    uint32_t m[16];
#pragma unroll
    for (int i = 0; i < 8; i++) {
      m[i] = bidx[threadIdx.x][i];
      m[8 + i] = bkey[threadIdx.x][i];
    }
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
      if (at < max_hits) hits[1 + at] = nonce_base + ai;
    }
  }
}
