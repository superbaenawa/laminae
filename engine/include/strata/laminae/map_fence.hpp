// Copyright (C) 2026 BaeNAWA
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// STRATA_MAP_FENCE: after a VMM grant, have KFD invalidate the GPU TLB before a shader touches the new chunks.
// Called from VmmRange::commit_run; a no-op off HIP-on-Linux and when STRATA_MAP_FENCE=0 (same binary, A/B).
// ticket 55, ticket 92; the ordering rule is in src/laminae/map_fence.cpp, the evidence in laminae/map-fence.md.

#if STRATA_LAMINAE

namespace strata::laminae {

/// Returns after a KFD map has invalidated this process's GPU TLB, ordering it after the grant just made.
void map_fence();

}   // namespace strata::laminae

#endif
