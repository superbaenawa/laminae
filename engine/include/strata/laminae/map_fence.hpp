// Copyright (C) 2026 BaeNAWA
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// include/strata/laminae/map_fence.hpp - STRATA_MAP_FENCE: hold the host until a VMM grant is in the page tables.
//
// VmmRange::commit_run grants a run of freshly mapped chunks and returns; the first thing that touches them is
// a shader (layer.cpp's `cudaMemset` after map_range, expert_cache.cpp's first write).  On ROCm the grant is
// queued, not applied, so that shader can arrive before the entries exist.  map_fence() is the wait the grant
// does not do.  src/laminae/map_fence.cpp carries the evidence, the ordering and what it costs.
//
// A no-op off HIP-on-Linux and when STRATA_MAP_FENCE=0 (the A arm: same binary, switch at run time).

#if STRATA_LAMINAE

namespace strata::laminae {

/// Returns once the page-table work queued by the grant that just succeeded has been applied for the device.
void map_fence();

}   // namespace strata::laminae

#endif
