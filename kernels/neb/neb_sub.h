// NEB by subset lookup (xm_neb_sub), included at the end of kernels/neb/neb.cu.
//
// A sample whose layer-5 errors are all zero has no gradient outside layer 6, so an attempt's conv + layer-5 digest
// lanes depend only on its active samples (19% of TESS samples, 38% of Kepler's): the host tabulates them per model
// for every subset of 0, 1 or 2 active samples (src/algo/neb/subset.cpp). One thread per nonce: key, the 16 sample
// indices, the number K of active samples; a nonce with K > 2 (or the same active sample twice) is skipped, the
// others read their table entry, add layer 6 (all 16 samples, 2 x 32 entries) and hash. Skipping costs no shares:
// every evaluated attempt has the same chance as any other.
//   rank[i]   sample i's rank among the active samples, or -1
//   tab       8-word lane entries: T0, T1[rank], T2[r2 (r2 - 1) / 2 + r1] (r1 < r2), from tab + 8 (1 + actives)
//   l6        per sample 36 bytes (src/algo/neb/subset.cpp subset_l6_row): layer-6 errors (2 int8), 2 bytes zero,
//             inputs + 8 (32 bytes, 0..15: the model clips layer-6 inputs and errors to -8..7)
//             (0.6.0 tried storing two biased inputs per word, 68-byte rows: 3060 287 -> 196 MH/s; reverted)

// Adds the 64 layer-6 digest entries of 16 samples to d: G[o][q] = sum over the samples of error o x input q.
// Two inputs per multiply: x & 0x00ff00ff holds biased inputs 4w and 4w + 2 in 16-bit halves (byte permute 0x4341
// gives 4w + 1 and 4w + 3), and e x (that pair) adds e x' to each half. |e x'| <= 120, so 16 samples stay within
// +-1920 per half: the low half is the sign-extended low 16 bits, the high half (sum - low) >> 16. The bias comes
// off at the end: G = sum e x' - 8 sum e. (dot4 over 4 samples after byte transposes was tried in 0.6.0: 3060
// 287 -> 144 MH/s.)
#ifndef NEB_L6_PAIR
// Two layer-6 products per 32-bit multiply on NVIDIA (3060 TESS +3%); one per multiply on AMD (9070 XT TESS:
// paired 1.07/1.05, unpaired 1.11/1.10 GH/s).
#ifdef __CUDA_ARCH__
#define NEB_L6_PAIR 1
#else
#define NEB_L6_PAIR 0
#endif
#endif
#if !NEB_L6_PAIR
__device__ __forceinline__ void neb_l6_lanes(const uint8_t* __restrict__ l6, const uint32_t ix[NEB_NB], uint32_t d[8]) {
  int g[2][32];
#pragma unroll
  for (int q = 0; q < 32; q++) g[0][q] = g[1][q] = 0;
#pragma unroll 1
  for (int b = 0; b < NEB_NB; b++) {
    const uint32_t* s = (const uint32_t*)(l6 + 36u * ix[b]);
    const uint32_t h = s[0];
    const int e0 = (int)(int8_t)h, e1 = (int)(int8_t)(h >> 8);
#pragma unroll
    for (int w = 0; w < 8; w++) {
      const uint32_t x = s[1 + w];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int v = (int)((x >> (8 * j)) & 255u) - 8;
        g[0][4 * w + j] += e0 * v;
        g[1][4 * w + j] += e1 * v;
      }
    }
  }
  const uint32_t k6 = 7919u * 6u;
#pragma unroll
  for (int o = 0; o < 2; o++)
#pragma unroll
    for (int q = 0; q < 32; q++) {
      const int f = 32 * o + q;
      d[f & 7] += (uint32_t)clipg(g[o][q]) ^ ((uint32_t)f + k6);
    }
}
#else
__device__ __forceinline__ void neb_l6_lanes(const uint8_t* __restrict__ l6, const uint32_t ix[NEB_NB], uint32_t d[8]) {
  int pa[2][8], pb[2][8];  // [error o][word w]: pairs (4w, 4w + 2) and (4w + 1, 4w + 3)
#pragma unroll
  for (int w = 0; w < 8; w++) pa[0][w] = pa[1][w] = pb[0][w] = pb[1][w] = 0;
  int se0 = 0, se1 = 0;
#pragma unroll 1
  for (int b = 0; b < NEB_NB; b++) {
    const uint32_t* s = (const uint32_t*)(l6 + 36u * ix[b]);
    const uint32_t h = s[0];
    const int e0 = (int)(int8_t)h, e1 = (int)(int8_t)(h >> 8);
    se0 += e0;
    se1 += e1;
#pragma unroll
    for (int w = 0; w < 8; w++) {
      const uint32_t x = s[1 + w];
      const int lo = (int)(x & 0x00ff00ffu), hi = (int)__byte_perm(x, 0u, 0x4341u);
      pa[0][w] += e0 * lo;
      pb[0][w] += e0 * hi;
      pa[1][w] += e1 * lo;
      pb[1][w] += e1 * hi;
    }
  }
  const uint32_t k6 = 7919u * 6u;
#pragma unroll
  for (int o = 0; o < 2; o++) {
    const int bias = 8 * (o ? se1 : se0);
#pragma unroll
    for (int w = 0; w < 8; w++) {
#pragma unroll
      for (int j = 0; j < 2; j++) {
        const int p = j ? pb[o][w] : pa[o][w];
        const int g_lo = (int)(int16_t)p, g_hi = (p - g_lo) >> 16;
        const int q_lo = 4 * w + j, q_hi = q_lo + 2;  // input index of each half
        const int f_lo = 32 * o + q_lo, f_hi = 32 * o + q_hi;
        d[f_lo & 7] += (uint32_t)clipg(g_lo - bias) ^ ((uint32_t)f_lo + k6);
        d[f_hi & 7] += (uint32_t)clipg(g_hi - bias) ^ ((uint32_t)f_hi + k6);
      }
    }
  }
}
#endif

extern "C" __global__ void __launch_bounds__(256) xm_neb_sub(NebArgs a, const int* __restrict__ rank,
                                                            const uint32_t* __restrict__ tab,
                                                            const uint8_t* __restrict__ l6, uint32_t actives,
                                                            uint32_t nonce_base, uint32_t* __restrict__ hits,
                                                            uint32_t max_hits, uint32_t count,
                                                            uint32_t* __restrict__ evals) {
  const uint32_t ai = blockIdx.x * 256u + threadIdx.x;
  const uint32_t nonce = nonce_base + ai;
  uint32_t key[8];
  {
    uint32_t m[16] = {a.m1[0], a.m1[1], a.m1[2], nonce, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    b3(a.cv, m, 16, 2u | 8u, key);
  }
  uint32_t idx[NEB_NB];
  int k = 0, r0 = -1, r1 = -1;
  {
    uint32_t u[16];
    chacha8(key, u);
#pragma unroll
    for (int b = 0; b < NEB_NB; b++) {
      idx[b] = (uint32_t)(((unsigned long long)u[b] * a.n) >> 32);
      const int r = rank[idx[b]];
      if (r >= 0) {
        if (k == 0) r0 = r;
        else if (k == 1) r1 = r;
        k++;
      }
    }
  }
  // tabulated: up to two distinct active samples; the evaluated attempts are counted (the miner's hashrate)
  const bool eval = ai < count && !(k > 2 || (k == 2 && r0 == r1));
  const uint32_t em = (uint32_t)BALLOT(eval);
  if ((threadIdx.x & 31) == 0 && em) atomicAdd(evals, (uint32_t)__popc(em));
  if (!eval) return;
  size_t e = 0;
  if (k == 1) e = 1 + (size_t)r0;
  if (k == 2) {
    const uint32_t lo = r0 < r1 ? r0 : r1, hi = r0 < r1 ? r1 : r0;
    e = 1 + (size_t)actives + (size_t)hi * (hi - 1) / 2 + lo;
  }
  uint32_t d[8];
  {
    const uint4* t = (const uint4*)(tab + 8 * e);
    const uint4 t0 = t[0], t1 = t[1];
    d[0] = t0.x; d[1] = t0.y; d[2] = t0.z; d[3] = t0.w;
    d[4] = t1.x; d[5] = t1.y; d[6] = t1.z; d[7] = t1.w;
  }
  // layer 6: G[o][q] = sum over the 16 samples of error o x input q
  neb_l6_lanes(l6, idx, d);
  uint32_t m[16];
#pragma unroll
  for (int i = 0; i < 8; i++) {
    m[i] = d[i];
    m[8 + i] = key[i];
  }
  uint32_t t[8];
  b3(kIV, m, 64, 1u | 2u | 8u, t);
  for (int i = 7; i >= 0; i--)
    if (t[i] != a.target[i]) {
      if (t[i] > a.target[i]) return;
      break;
    }
  const uint32_t at = atomicAdd(hits, 1u);
  if (at < max_hits) hits[1 + at] = nonce;
}

// xm_neb_sub2: the same search with the evaluable nonces compacted before the heavy part. In xm_neb_sub a wave runs
// layer 6 and the second hash whenever any of its lanes has an evaluable nonce, so ~2/3 of the lanes idle through the
// expensive half. Here each block filters NEB_SUB_R nonces per thread (key, indices, K) into a ring of candidates in
// LDS, and runs the heavy part in rounds of 256 candidates: every lane busy except in the final partial round. One
// global atomic per block counts the evaluated attempts. Block b covers nonces [b * 256 R, (b + 1) * 256 R) of the
// launch, clipped to count.
#define NEB_SUB_R 8
#ifndef NEB_SUB_Q
#define NEB_SUB_Q 512  // ring capacity: < 256 left over after a heavy round, plus <= 256 from one filter round
#endif
#ifndef NEB_SUB_MASK
#define NEB_SUB_MASK 1  // active-sample bitmask filter (0: rank[] lookup per sample, the 0.6.0 kernel)
#endif

struct NebCand {
  uint32_t key[8];
  uint32_t idx[8];  // 16 sample indices, 16 bits each
  uint32_t entry, nonce;
};

__device__ __forceinline__ void neb_sub_heavy(const NebArgs& a, const NebCand& c, const uint32_t* __restrict__ tab,
                                              const uint8_t* __restrict__ l6, uint32_t* __restrict__ hits,
                                              uint32_t max_hits) {
  uint32_t d[8];
  {
    const uint4* t = (const uint4*)(tab + 8 * (size_t)c.entry);
    const uint4 t0 = t[0], t1 = t[1];
    d[0] = t0.x; d[1] = t0.y; d[2] = t0.z; d[3] = t0.w;
    d[4] = t1.x; d[5] = t1.y; d[6] = t1.z; d[7] = t1.w;
  }
  {
    uint32_t ix[NEB_NB];
#pragma unroll
    for (int b = 0; b < NEB_NB; b++) ix[b] = (c.idx[b >> 1] >> (16 * (b & 1))) & 0xffffu;
    neb_l6_lanes(l6, ix, d);
  }
  uint32_t m[16];
#pragma unroll
  for (int i = 0; i < 8; i++) {
    m[i] = d[i];
    m[8 + i] = c.key[i];
  }
  uint32_t t[8];
  b3(kIV, m, 64, 1u | 2u | 8u, t);
  for (int i = 7; i >= 0; i--)
    if (t[i] != a.target[i]) {
      if (t[i] > a.target[i]) return;
      break;
    }
  const uint32_t at = atomicAdd(hits, 1u);
  if (at < max_hits) hits[1 + at] = c.nonce;
}

#ifndef NEB_SUB2_MINB
#define NEB_SUB2_MINB 1
#endif
extern "C" __global__ void __launch_bounds__(256, NEB_SUB2_MINB) xm_neb_sub2(NebArgs a, const int* __restrict__ rank,
                                                             const uint32_t* __restrict__ tab,
                                                             const uint8_t* __restrict__ l6, uint32_t actives,
                                                             uint32_t nonce_base, uint32_t* __restrict__ hits,
                                                             uint32_t max_hits, uint32_t count,
                                                             uint32_t* __restrict__ evals) {
  __shared__ NebCand q[NEB_SUB_Q];
  __shared__ uint32_t q_tail;
#if NEB_SUB_MASK
  // Active-sample bitmask (after rank[n] in the same buffer): for n <= 16384 the filter tests the 16 samples of a
  // nonce against LDS and reads rank[] only for the few active ones; larger models read rank[] for every sample.
  __shared__ uint32_t act[512];
  const bool use_mask = a.n <= 16384u;
  if (use_mask)
    for (uint32_t i = threadIdx.x; i < (a.n + 31u) / 32u; i += 256u) act[i] = (uint32_t)rank[a.n + i];
#endif
  uint32_t head = 0;  // the same in every thread: advanced in lockstep after each heavy round
  if (threadIdx.x == 0) q_tail = 0;
  __syncthreads();
  const uint32_t first = blockIdx.x * 256u * NEB_SUB_R;
  for (uint32_t r = 0; r < NEB_SUB_R; r++) {
    const uint32_t ai = first + r * 256u + threadIdx.x;
    if (ai < count) {
      const uint32_t nonce = nonce_base + ai;
      uint32_t key[8];
      {
        uint32_t m[16] = {a.m1[0], a.m1[1], a.m1[2], nonce, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        b3(a.cv, m, 16, 2u | 8u, key);
      }
      uint32_t u[16];
      chacha8(key, u);
      uint32_t pk[8];
      int k = 0, r0 = -1, r1 = -1;
#pragma unroll
      for (int b = 0; b < NEB_NB; b++) {
        const uint32_t ix = (uint32_t)(((unsigned long long)u[b] * a.n) >> 32);
        if (b & 1) pk[b >> 1] |= ix << 16;
        else pk[b >> 1] = ix;
#if NEB_SUB_MASK
        if (use_mask ? ((act[ix >> 5] >> (ix & 31)) & 1u) : rank[ix] >= 0) {
          if (k == 0) r0 = (int)ix;
          else if (k == 1) r1 = (int)ix;
          k++;
        }
      }
      if (k == 2 && r0 == r1) k = 3;  // the same active sample twice: not covered
      if (k <= 2) {
        if (k >= 1) r0 = rank[r0];
        if (k == 2) r1 = rank[r1];
#else
        const int rr = rank[ix];
        if (rr >= 0) {
          if (k == 0) r0 = rr;
          else if (k == 1) r1 = rr;
          k++;
        }
      }
      if (!(k > 2 || (k == 2 && r0 == r1))) {
#endif
        uint32_t e = 0;
        if (k == 1) e = 1u + (uint32_t)r0;
        if (k == 2) {
          const uint32_t lo = r0 < r1 ? r0 : r1, hi = r0 < r1 ? r1 : r0;
          e = 1u + actives + hi * (hi - 1u) / 2u + lo;  // < 2^32 for actives < 92,000
        }
        const uint32_t slot = atomicAdd(&q_tail, 1u) % NEB_SUB_Q;
        NebCand& c = q[slot];
#pragma unroll
        for (int i = 0; i < 8; i++) {
          c.key[i] = key[i];
          c.idx[i] = pk[i];
        }
        c.entry = e;
        c.nonce = nonce;
      }
    }
    __syncthreads();
    const uint32_t tail = q_tail;
    __syncthreads();  // everyone read q_tail before a later filter round moves it
    if (tail - head >= 256u) {
      neb_sub_heavy(a, q[(head + threadIdx.x) % NEB_SUB_Q], tab, l6, hits, max_hits);
      head += 256u;
      __syncthreads();  // the round's slots are free again
    }
  }
  const uint32_t tail = q_tail;
  if (threadIdx.x < tail - head) neb_sub_heavy(a, q[(head + threadIdx.x) % NEB_SUB_Q], tab, l6, hits, max_hits);
  if (threadIdx.x == 0 && tail) atomicAdd(evals, tail);
}
