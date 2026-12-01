// Copyright (C) 2026 BaeNAWA
// SPDX-License-Identifier: GPL-3.0-or-later
// include/strata/laminae/combine_cpu.hpp - STRATA_COMBINE_CPU / STRATA_WAIT_FUSE: the MoE combine reading the
// CPU experts' rows where the window left them.
//
// With CPU experts the window runs three launches before the combine: a wait on the host flag, a copy of the
// mapped rows into `parts`, and the add of the GPU's hit rows.  This layer's combine reads each part where it
// already is - the GPU's from `hit`, the CPU's from the mapped buffer - so the copy and the add do not run at
// all, and with STRATA_WAIT_FUSE the wait folds in as well.  Bitwise what those launches produced.
#pragma once

#include <cstdint>
#include <string>

namespace strata::laminae {

/// STRATA_WAIT_FUSE: the window's wait on the host flag folded into the combine above, so that launch goes too.
/// False unless the switch is on AND the device can acquire at system scope from inside a kernel - see the
/// definition (src/laminae/verify_hooks.cpp) for why that second half is not a tuning question.
bool wait_fuse_combine();

/// The shapes the kernel takes: 10 ranks, a row that is a multiple of 4 wide, and 16-byte aligned buffers.
bool combine_cpu_supported(const float* host_rows, const float* gpu_rows, const float* side_rows,
                           const float* dst, int64_t row_len, int64_t k, int tokens);

/// The combine reading each part in place - the GPU's rows (those listed in dst[0, *count), entry index =
/// token * 10 + rank) from `hit`, the CPU's from the mapped buffer `cpu` - with no copy_rows_from_mapped and no
/// moe_hit_add before it.
///
/// `wait_flag` non-null (STRATA_WAIT_FUSE): the kernel also waits for *wait_flag >= wait_value before it reads
/// the mapped rows, replacing the wait_flag_ge launch; a token that routes no CPU row never reads the flag.
/// `shared_gate` non-null: as native_moe_combine_multi_hits_gated, the row scaled by sigmoid(shared_gate[t]).
/// False with `why` filled when the shapes are not the kernel's or the launch failed, so the hook in the engine's
/// verify.cpp is one call and carries no handling of this layer's failures.
///
/// `build` picks the kernel: kSwitch (the engine's call) reads STRATA_COMBINE_WAVE once a process - nonzero for
/// fused_combine_wave, unset or 0 for fused_combine - and the other two pin a kernel, which is how the parity test
/// runs both in one process.  Both write the same bits.
enum class CombineBuild { kSwitch, kPlain, kWave };
bool combine_multi_cpu(const float* host_rows, const float* gpu_rows, const int32_t* gpu_row_ids,
                       const int32_t* gpu_row_count, const float* rank_weight, const float* side_rows,
                       const float* side_gate, float* dst, int64_t row_len, int tokens, void* queue,
                       const uint32_t* host_flag, uint32_t host_target, std::string& why,
                       CombineBuild build = CombineBuild::kSwitch);

}  // namespace strata::laminae
