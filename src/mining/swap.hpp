// nebhash+pearlhash swap mode: which half a GPU mines, from what the NEB and Pearl pools offer (src/mining/neb_run.cpp).
#pragma once

#include <cstdint>

#include "algo/neb/work.hpp"
#include "algo/pearl/pearl_gpu.hpp"

namespace xm {

constexpr int kTessSlot = 1;

struct SwapJob {
  bool pearl = false;  // which half: the Pearl job, else the NEB job
  neb::Job neb;
  pearl::Job prl;
  uint32_t neb_height = 0;  // the NEB block that decided (0: no NEB job)
  int neb_slot = -1;
  bool has_prl = false;     // prl holds the Pearl pool's job (also on NEB jobs: the fallback if NEB fails)
};

// TESS blocks: NEB (the subset table). Kepler blocks: Pearl, or NEB while the Pearl pool has no job; no NEB job: Pearl.
// The swap's job source: the version is the half's own version, tagged with the half (bit 0) so a switch is a new job.
inline bool pick_swap_job(bool neb_ok, const neb::Job& nj, uint64_t nv, bool prl_ok, const pearl::Job& pj, uint64_t pv,
                          SwapJob& out, uint64_t& version) {
  out.neb_height = neb_ok ? nj.height : 0;
  out.neb_slot = neb_ok ? nj.slot : -1;
  out.has_prl = prl_ok;
  if (prl_ok) out.prl = pj;
  const bool tess = neb_ok && nj.slot == kTessSlot;
  if (tess || (neb_ok && !prl_ok)) {
    out.pearl = false;
    out.neb = nj;
    version = nv << 1;
    return true;
  }
  if (!prl_ok) return false;
  out.pearl = true;
  version = pv << 1 | 1;
  return true;
}

}  // namespace xm
