// The pair entries T2 of the NEB subset table (xm_neb_pairs), included at the end of kernels/neb/neb.cu; the host
// reference is the pair loop of build_subset_table (src/algo/neb/subset.cpp).
//
// T2(r1, r2) = T1(r1) + T1(r2) - T0, corrected on every entry where both samples' gradients are non-zero:
//   lane(e) += h(a + b) - h(a) - h(b) + h(0),  h(g) = clip(g) ^ kf(e)
// One block per r2, one thread per r1 < r2: the block walks r2's non-zero entries (the same entry for every thread)
// lane by lane (the host groups each sample's entries by digest lane), so each correction goes to a fixed register,
// and each thread reads its r1's gradient there, which the entry-major layout makes a coalesced read.
//   dense   [NEB_SUB_E][actives] gradients (32 or 16 bits)        nz_off/nz_idx  per sample and lane its non-zero entries (CSR:
//                                                  sample r lane l at nz_off[8 r + l])
//   kf      [NEB_SUB_E] digest constants           lane           unused (= entry & 7), kept for the launch signature
//   tab     8-word entries: T0, T1[actives], then pair r2 (r2 - 1) / 2 + r1 (written here)

template <class G>
__device__ __forceinline__ void neb_pairs_body(const G* __restrict__ dense,
                                                              const uint32_t* __restrict__ nz_off,
                                                              const uint16_t* __restrict__ nz_idx,
                                                              const uint32_t* __restrict__ kf,
                                                              const uint8_t* __restrict__ lane,
                                                              uint32_t* __restrict__ tab, uint32_t actives) {
  const uint32_t r2 = blockIdx.x;
  const uint32_t* t0 = tab;
  const uint32_t* tb = tab + 8u * (1u + r2);
  const uint32_t* off = nz_off + 8u * r2;
  for (uint32_t r1 = threadIdx.x; r1 < r2; r1 += 256u) {
    const uint32_t* ta = tab + 8u * (1u + r1);
    uint32_t* out = tab + 8ull * (1ull + actives + (unsigned long long)r2 * (r2 - 1) / 2 + r1);
#pragma unroll
    for (int l = 0; l < 8; l++) {
      uint32_t acc = ta[l] + tb[l] - t0[l];
      for (uint32_t i = off[l], end = off[l + 1]; i < end; i++) {
        const uint32_t e = nz_idx[i];
        const int a = (int)dense[(size_t)e * actives + r1];
        if (a == 0) continue;
        const int b = (int)dense[(size_t)e * actives + r2];
        const uint32_t k = kf[e];
        acc += (((uint32_t)clipg(a + b) ^ k) - ((uint32_t)clipg(a) ^ k)) - ((uint32_t)clipg(b) ^ k) + k;
      }
      out[l] = acc;
    }
  }
}

// dense as int32 (any model) or int16 (every gradient fits 16 bits: half the memory traffic)
#define NEB_PAIRS_KERNEL(name, G)                                                                                    extern "C" __global__ void __launch_bounds__(256)                                                                      name(const G* __restrict__ dense, const uint32_t* __restrict__ nz_off, const uint16_t* __restrict__ nz_idx,             const uint32_t* __restrict__ kf, const uint8_t* __restrict__ lane, uint32_t* __restrict__ tab,                    uint32_t actives) {                                                                                         neb_pairs_body<G>(dense, nz_off, nz_idx, kf, lane, tab, actives);                                                }
NEB_PAIRS_KERNEL(xm_neb_pairs, int)
NEB_PAIRS_KERNEL(xm_neb_pairs16, short)
