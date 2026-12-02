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
//   l6        per sample 36 bytes: layer-6 errors (2 int8), 2 bytes padding, inputs (32 int8)
//             (packing two biased inputs per word was tried in 0.6.0: 3060 287 -> 196 MH/s, 9070 XT -4%; reverted)

// Adds the 64 layer-6 digest entries of 16 samples to d: G[o][q] = sum over the samples of error o x input q.
// (Tried in 0.6.0 and reverted: dot4 over 4 samples after byte transposes, 3060 287 -> 144 MH/s, 9070 XT unchanged.)
__device__ __forceinline__ void neb_l6_lanes(const uint8_t* __restrict__ l6, const uint32_t ix[NEB_NB], uint32_t d[8]) {
  int acc[64];
#pragma unroll
  for (int i = 0; i < 64; i++) acc[i] = 0;
#pragma unroll 1
  for (int b = 0; b < NEB_NB; b++) {
    const uint32_t* s = (const uint32_t*)(l6 + 36u * ix[b]);
    const uint32_t h = s[0];
    const int e0 = (int)(int8_t)h, e1 = (int)(int8_t)(h >> 8);
#pragma unroll
    for (int w = 0; w < 8; w++) {
      const uint32_t x = s[1 + w];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int v = (int)(int8_t)(x >> (8 * i));
        acc[4 * w + i] += e0 * v;
        acc[32 + 4 * w + i] += e1 * v;
      }
    }
  }
  const uint32_t k6 = 7919u * 6u;
#pragma unroll
  for (int f = 0; f < 64; f++) d[f & 7] += (uint32_t)clipg(acc[f]) ^ ((uint32_t)f + k6);
}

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
#define NEB_SUB_Q 512  // ring capacity: < 256 left over after a heavy round, plus <= 256 from one filter round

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

extern "C" __global__ void __launch_bounds__(256) xm_neb_sub2(NebArgs a, const int* __restrict__ rank,
                                                             const uint32_t* __restrict__ tab,
                                                             const uint8_t* __restrict__ l6, uint32_t actives,
                                                             uint32_t nonce_base, uint32_t* __restrict__ hits,
                                                             uint32_t max_hits, uint32_t count,
                                                             uint32_t* __restrict__ evals) {
  __shared__ NebCand q[NEB_SUB_Q];
  __shared__ uint32_t q_tail;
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
        const int rr = rank[ix];
        if (rr >= 0) {
          if (k == 0) r0 = rr;
          else if (k == 1) r1 = rr;
          k++;
        }
      }
      if (!(k > 2 || (k == 2 && r0 == r1))) {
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
