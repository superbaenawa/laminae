// include/strata/laminae/combine_cpu.hpp - STRATA_COMBINE_CPU / STRATA_WAIT_FUSE: the MoE combine reading the
// CPU experts' rows where the window left them.
//
// With CPU experts the window runs three launches before the combine: a wait on the host flag, a copy of the
// mapped rows into `parts`, and the add of the GPU's hit rows.  This layer's combine reads each part where it
// already is - the GPU's from `hit`, the CPU's from the mapped buffer - so the copy and the add do not run at
// all, and with STRATA_WAIT_FUSE the wait folds in as well.  Bitwise what those launches produced.
#pragma once

#include <cstdint>

namespace strata::laminae {

/// STRATA_WAIT_FUSE: the window's wait on the host flag folded into the combine above, so that launch goes too.
/// False unless the switch is on AND the device can acquire at system scope from inside a kernel - see the
/// definition (src/laminae/verify_hooks.cpp) for why that second half is not a tuning question.
bool wait_fuse_combine();

/// The shapes the kernel takes: 10 ranks, a row that is a multiple of 4 wide, and 16-byte aligned buffers.
bool combine_cpu_supported(const float* cpu, const float* hit, const float* shared, const float* output,
                           int64_t n_embd, int64_t k, int n_tok);

/// The combine reading each part in place - the GPU's rows (those listed in dst[0, *count), entry index =
/// token * 10 + rank) from `hit`, the CPU's from the mapped buffer `cpu` - with no copy_rows_from_mapped and no
/// moe_hit_add before it.
///
/// `wait_flag` non-null (STRATA_WAIT_FUSE): the kernel also waits for *wait_flag >= wait_value before it reads
/// the mapped rows, replacing the wait_flag_ge launch; a token that routes no CPU row never reads the flag.
/// `shared_gate` non-null: as native_moe_combine_multi_hits_gated, the row scaled by sigmoid(shared_gate[t]).
void combine_multi_cpu(const float* cpu, const float* hit, const int32_t* hit_rows, const int32_t* count,
                       const float* weights, const float* shared, const float* shared_gate, float* output,
                       int64_t n_embd, int n_tok, void* stream, const uint32_t* wait_flag, uint32_t wait_value);

}  // namespace strata::laminae
