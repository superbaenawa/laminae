// Copyright (C) 2026 BaeNAWA
// SPDX-License-Identifier: GPL-3.0-or-later
// src/laminae/cuda/wave_mmvq.cu - a wavefront-per-row decode GEMV on gfx1100..gfx1201 for the four 32-element
// formats (Q4_0, Q5_0, Q8_0, IQ4_NL), covering the shapes native_mmvq.cu's small_mmvq serves:
//   - exact_kernel<Codec, COLS>:  the generic layout's four warp-group partial sums gathered in ONE Wave32's
//     registers, so every output is BITWISE what the generic EXACT layout produces - no LDS exchange, no barrier
//   - rows_kernel<Codec, COLS, ROWS>:  one Wave32 per ROWS rows, the plain wavefront walk.  NOT bitwise the
//     generic layout: a lane's blocks are strided by the wavefront, so the partial sums bundle differently
//
// OFF unless STRATA_RDNA_MMVQ_WAVE says otherwise; declining returns false and the caller keeps its own layout.
//   STRATA_RDNA_MMVQ_WAVE=1  every shape, rows_kernel
//   STRATA_RDNA_MMVQ_WAVE=2  the measured shapes only (the screen below), rows_kernel
//   STRATA_RDNA_MMVQ_WAVE=3  those shapes, exact_kernel - the arm that carries a bitwise claim
//   STRATA_MMVQ_R=2|4        rows a wavefront takes in modes 1 and 2 (multi-column calls); mode 3 ignores it
//
// WHY A TRANSLATION UNIT OF ITS OWN, rather than more kernels inside native_mmvq.cu: the kernels here call the
// format codecs, and adding call sites to them inside that file moved its own inliner cost model and repacked
// (VOPD) 142 of its 504 kernels - the same arithmetic, different instruction packing, but no longer byte for
// byte the ISA the switch-off engine was measured with.  A second translation unit cannot do that, and in this
// layer it cannot even be tempted to: native_mmvq.cu keeps every line it had but the one hook.
//
// The codecs are this directory's wave_mmvq_small.cuh; see that file for what its arithmetic may and may not do.
#include "strata/laminae/wave_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
#include "wave_mmvq_small.cuh"
#include "../../kernels/cuda/s26_tsum.cuh"   // the engine's cross-lane token sum, used here as the generic tail uses it
#endif

namespace strata::laminae {

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
namespace {

namespace s26ts = ::strata::kernels::s26ts;

// A Wave32 per row, 256 threads a block: the launch shape rdna_mmvq.cu's own wavefront-per-row kernels use on
// this architecture.  The wavefront is kWave wide by construction - the reduction below is s26ts::tsum, which is
// that wide - and a wave64 target is served by native_mmvq.cu's gfx906 arm, not by this file.
constexpr int kWaveShift = 5;
constexpr int kBlockThreads = 256;
constexpr int kWavesPerBlock = kBlockThreads / kWave;
static_assert(kWave == 1 << kWaveShift);

// Column counts this layer takes.  Accumulators are [ROWS][COLS], and [kGroups][COLS] in the exact kernel, so
// register cost grows with the column count; past these a call declines and the generic layout runs, splitting a
// wide window into chunks of its own (launch_multi).  Measured with -Rpass-analysis=kernel-resource-usage on
// gfx1100 across the four formats: the exact kernel and ROWS = 1 spill nothing up to 16 columns and hold 12
// waves/SIMD or better, so every column count the switch has stays here; the multi-row arms lose occupancy with
// ROWS and start spilling (Q4_0, 16 columns, ROWS = 2: 4 VGPRs to scratch), so they stop at 16 columns-times-rows.
constexpr int kRowColsCeiling = 16;

// Read at FIRST USE, not at static initialisation: the per-architecture default table (core/gfx11_extra.hpp,
// applied in main once the device is known) puts its value in the environment after this unit's statics run.
// The value, not the presence, decides - STRATA_RDNA_MMVQ_WAVE=0 is off, as is anything outside 1..3.
struct Mode { bool exact, screen, off; };
const Mode& mode() {
    static const Mode m = [] {
        const char* set = std::getenv("STRATA_RDNA_MMVQ_WAVE");
        const int level = set != nullptr ? std::atoi(set) : 0;
        Mode picked{};
        picked.exact = level == 3;
        picked.screen = level == 2 || level == 3;
        picked.off = level < 1 || level > 3;
        return picked;
    }();
    return m;
}

// Rows a wavefront takes in modes 1 and 2.  Anything but 2 or 4 is one row.
int row_batch() {
    static const int batch = [] {
        const char* set = std::getenv("STRATA_MMVQ_R");
        const int want = set != nullptr ? std::atoi(set) : 1;
        return want == 2 || want == 4 ? want : 1;
    }();
    return batch;
}

// The gfx1100 screen of modes 2 and 3: short output matrices lose occupancy with one wavefront per row, and
// 6144-wide projections were tied, so those keep the layout they have.  It reads the SHAPE only, never the number
// of verify tokens, so a window's column count does not change which layout a projection runs on.
bool shape_admitted(int k, int rows) { return k <= 1024 || (k <= 2560 && rows >= 1024); }

// ---- mode 3: the generic layout's partial sums, in one wavefront's registers --------------------------------
//
// native_mmvq.cu's native_mmvq_multi_kernel<F, NCOLS, WARPS, 1> hands thread tid = WARP * threadIdx.y +
// threadIdx.x the blocks kbx = tid / F::T, + F::BPI, + 2 * F::BPI, ... of its row, adds the four warps' partial
// sums in warp order (((t0 + t1) + t2) + t3) and reduces across the 32 lanes with an xor butterfly.  Here group g
// of one wavefront holds what thread lane + g * kWave held, the groups are added in that same order, and the lane
// reduction is the same tree, so every output is bitwise that kernel's - and bitwise native_small_mmvq_kernel's
// for one column, which uses the same mapping.  (Against the layout with native_mmvq_set_multi_exact(false) the
// bits do NOT match: that one scales its blocks per iteration with a warp count of 2 above four columns.)
//
// Two identities say what a group's work is without forming tid at all.  kLanes divides kWave, so for every g
//     chunk_of(lane + g * kWave) == chunk_of(lane)  and  (lane + g * kWave) / kLanes == lane / kLanes + g * span,
// with span = kWave / kLanes, and kBlocksPerSweep == kGroups * span.  So group g walks lane / kLanes + g * span,
// + kBlocksPerSweep, ...: one chunk_of and one division for the whole kernel instead of one per group.
//
// The groups stay FOUR passes over the row on purpose.  Interleaving them - one loop stepping kGroups * span with
// the four group loads unrolled in the body - keeps the same accumulation order and puts four weight loads in
// flight instead of one, but it also keeps four Regs live: measured on gfx1100 with
// -Rpass-analysis=kernel-resource-usage that cost 8 or 9 waves/SIMD at 8 columns against 16 (and spilled 14 VGPRs
// at Q8_0 with 15), and merging two groups was no better.  One Regs live wins; the loads of ONE pass are
// independent of each other anyway, which is the parallelism the unroller can reach without holding more state.
template <typename Codec, int COLS>
__launch_bounds__(kBlockThreads)
__global__ void exact_kernel(const typename Codec::Block* __restrict__ wgt, const ActBlock* __restrict__ act,
                             float* __restrict__ out, int k, int rows) {
    static_assert(kWave % Codec::kLanes == 0, "a wavefront's lanes must tile the lanes that share a block");
    constexpr int kSpan = kWave / Codec::kLanes;
    static_assert(Codec::kBlocksPerSweep == kGroups * kSpan, "the generic layout's blocks per iteration");
    const int lane = int(threadIdx.x) & (kWave - 1);
    const int row = int(blockIdx.x) * kWavesPerBlock + (int(threadIdx.x) >> kWaveShift);
    if (rows <= row) return;
    const int nblocks = k / Codec::kBlockLen;
    const int act_stride = k / kActLen;
    const int sub = chunk_of<Codec::kLanes>(lane);   // g-invariant, as is the division below (see above)
    const typename Codec::Block* __restrict__ wrow = wgt + std::size_t(row) * nblocks;
    float part[kGroups][COLS] = {};
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
        for (int kb = lane / Codec::kLanes + g * kSpan; kb < nblocks; kb += Codec::kBlocksPerSweep) {
            const typename Codec::Regs wv = Codec::fetch(wrow + kb, sub);
#pragma unroll
            for (int c = 0; c < COLS; ++c) {
                part[g][c] += Codec::dot(wv, act + std::size_t(c) * act_stride + kb * Codec::kActPerBlock, sub);
            }
        }
    }
    // s26ts::tsum (s26_tsum.cuh) runs the COLS lane reductions in one pass: bitwise the COLS separate xor
    // butterflies, with P - 1 + (5 - log2 P) cross-lane moves instead of 5 * COLS, as DPP row_xmask /
    // permlanex16 rather than ds_bpermute.  It is what the generic kernel's own tail does under STRATA_TSUM,
    // which the gfx11 default table turns on, and the padding slots cannot reach a real one: every level adds
    // the xor partner's copy of the SAME slot.
    constexpr int kSlots = s26ts::pow2_ceil(COLS);
    float slot[kSlots];
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
        float acc = part[0][c];
#pragma unroll
        for (int g = 1; g < kGroups; ++g) acc += part[g][c];
        slot[c] = acc;
    }
#pragma unroll
    for (int c = COLS; c < kSlots; ++c) slot[c] = 0.0f;
    const float total = s26ts::tsum<kSlots>(slot, lane);
    const int col = s26ts::tsum_token<kSlots>(lane);
    if (lane == s26ts::tsum_lane<kSlots>(col) && col < COLS) out[std::size_t(col) * rows + row] = total;
}

// ---- modes 1 and 2: one wavefront per ROWS rows -------------------------------------------------------------
//
// A lane walks its row with stride kWave / kLanes instead of the generic kBlocksPerSweep, so the partial sums
// bundle differently and the result equals the generic layout's only to float rounding.  What it does keep: the
// SAME kernel serves every column count, so a column's value does not depend on how many verify tokens rode along
// with it.  ROWS rows a wavefront share one pass over the activations.
template <typename Codec, int COLS, int ROWS>
__launch_bounds__(kBlockThreads)
__global__ void rows_kernel(const typename Codec::Block* __restrict__ wgt, const ActBlock* __restrict__ act,
                            float* __restrict__ out, int k, int rows) {
    static_assert(kWave % Codec::kLanes == 0, "a wavefront's lanes must tile the lanes that share a block");
    constexpr int kStep = kWave / Codec::kLanes;
    const int lane = int(threadIdx.x) & (kWave - 1);
    const int first = (int(blockIdx.x) * kWavesPerBlock + (int(threadIdx.x) >> kWaveShift)) * ROWS;
    if (first >= rows) return;
    // One row a wavefront needs no tail test at all - first < rows above already decided it.  Above one, the
    // count is uniform across the wavefront, so the test below is a scalar compare against a constant index.
    const int taken = ROWS == 1 ? 1 : (rows - first < ROWS ? rows - first : ROWS);
    const int nblocks = k / Codec::kBlockLen;
    const int act_stride = k / kActLen;
    const int sub = chunk_of<Codec::kLanes>(lane);
    float part[ROWS][COLS] = {};
    for (int kb = lane / Codec::kLanes; kb < nblocks; kb += kStep) {
        const ActBlock* ab = act + kb * Codec::kActPerBlock;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            if (ROWS == 1 || r < taken) {
                const typename Codec::Regs wv = Codec::fetch(wgt + std::size_t(first + r) * nblocks + kb, sub);
#pragma unroll
                for (int c = 0; c < COLS; ++c) part[r][c] += Codec::dot(wv, ab + std::size_t(c) * act_stride, sub);
            }
        }
    }
    constexpr int kSlots = s26ts::pow2_ceil(COLS);
    const int col = s26ts::tsum_token<kSlots>(lane);
    const bool writes = lane == s26ts::tsum_lane<kSlots>(col) && col < COLS;
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float slot[kSlots];
#pragma unroll
        for (int c = 0; c < COLS; ++c) slot[c] = part[r][c];
#pragma unroll
        for (int c = COLS; c < kSlots; ++c) slot[c] = 0.0f;
        const float total = s26ts::tsum<kSlots>(slot, lane);
        if (writes && (ROWS == 1 || r < taken)) out[std::size_t(col) * rows + first + r] = total;
    }
}

// ---- the launchers ------------------------------------------------------------------------------------------

template <typename Codec, int COLS, int ROWS>
void launch_rows(const typename Codec::Block* wgt, const ActBlock* act, float* out, int k, int rows,
                 cudaStream_t hip) {
    constexpr int kRowsPerBlock = kWavesPerBlock * ROWS;
    const unsigned grid = unsigned((std::size_t(rows) + kRowsPerBlock - 1) / kRowsPerBlock);
    rows_kernel<Codec, COLS, ROWS><<<grid, kBlockThreads, 0, hip>>>(wgt, act, out, k, rows);
}

template <typename Codec, int COLS>
void launch_cols(const void* weights, const void* acts, float* out, int k, int rows, cudaStream_t hip) {
    const auto* wgt = static_cast<const typename Codec::Block*>(weights);
    const auto* act = static_cast<const ActBlock*>(acts);
    // The EXACT arm wins.  (C5 reads STRATA_MMVQ_R first, which takes mode 3 off the bitwise kernel whenever
    // both are set - a configuration whose numbers then answer a different question than the one asked.)
    if (mode().exact) {
        const unsigned grid = unsigned((std::size_t(rows) + kWavesPerBlock - 1) / kWavesPerBlock);
        exact_kernel<Codec, COLS><<<grid, kBlockThreads, 0, hip>>>(wgt, act, out, k, rows);
        return;
    }
    if constexpr (COLS > 1 && COLS * 2 <= kRowColsCeiling) {
        if (row_batch() == 2) {
            launch_rows<Codec, COLS, 2>(wgt, act, out, k, rows, hip);
            return;
        }
    }
    if constexpr (COLS > 1 && COLS * 4 <= kRowColsCeiling) {
        if (row_batch() == 4) {
            launch_rows<Codec, COLS, 4>(wgt, act, out, k, rows, hip);
            return;
        }
    }
    launch_rows<Codec, COLS, 1>(wgt, act, out, k, rows, hip);
}

// One instantiation per column count up to kMaxCols, chosen at run time.  A recursive walk rather than a hand-kept
// case list: the ceiling is a build constant, and the walk follows it on its own.  Past it nothing is instantiated
// and the call declines, the way the engine's own rdna_*_mmvq entries decline - native_mmvq.cu then runs the
// layout it would have run anyway.
template <typename Codec, int N>
bool dispatch_cols(const void* weights, const void* acts, float* out, int k, int rows, int cols,
                   cudaStream_t hip) {
    if constexpr (N > kMaxCols) {
        return false;
    } else {
        if (cols == N) {
            launch_cols<Codec, N>(weights, acts, out, k, rows, hip);
            return true;
        }
        return dispatch_cols<Codec, N + 1>(weights, acts, out, k, rows, cols, hip);
    }
}

}  // namespace

bool wave_mmvq(int ggml_type, const void* weights, const void* acts, float* out, int k, int rows, int cols,
               void* raw_stream) {
    const Mode& m = mode();
    if (m.off || cols < 1 || cols > kMaxCols) return false;
    if (k % 32 != 0 || k <= 0 || rows <= 0) return false;
    if (m.screen && !shape_admitted(k, rows)) return false;
    const auto hip = static_cast<cudaStream_t>(raw_stream);
    if (ggml_type == CodecQ40::kType)   return dispatch_cols<CodecQ40, 1>(weights, acts, out, k, rows, cols, hip);
    if (ggml_type == CodecQ50::kType)   return dispatch_cols<CodecQ50, 1>(weights, acts, out, k, rows, cols, hip);
    if (ggml_type == CodecQ80::kType)   return dispatch_cols<CodecQ80, 1>(weights, acts, out, k, rows, cols, hip);
    if (ggml_type == CodecIQ4NL::kType) return dispatch_cols<CodecIQ4NL, 1>(weights, acts, out, k, rows, cols, hip);
    return false;
}

#else

bool wave_mmvq(int, const void*, const void*, float*, int, int, int, void*) { return false; }

#endif

}  // namespace strata::laminae
