// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/laminae/cuda/wave_mmvq.cu - RDNA3/RDNA3.5/RDNA4 (gfx1100..gfx1201) wavefront-per-row decode GEMV for the
// four 32-element formats (Q4_0, Q5_0, Q8_0, IQ4_NL), the shapes native_mmvq.cu's small_mmvq serves:
//   - wave_exact_kernel<F, NCOLS>: the generic layout's four-warp partial sums reproduced in ONE Wave32's
//     registers, so every output is BITWISE the generic EXACT layout's, without the LDS exchange or the barrier
//   - wave_kernel<F, NCOLS, R>:    one Wave32 per R rows, the plain wavefront layout (NOT bitwise the generic
//     layout: a lane's blocks are strided WARP / F::T apart, so the partial sums bundle differently)
//
// OFF unless STRATA_RDNA_MMVQ_WAVE is set; a declining call returns false and the caller keeps the layout it had.
//   STRATA_RDNA_MMVQ_WAVE=1  every shape, wave_kernel
//   STRATA_RDNA_MMVQ_WAVE=2  the measured shapes only (the screen below), wave_kernel
//   STRATA_RDNA_MMVQ_WAVE=3  those shapes, wave_exact_kernel - the arm with a bitwise claim
//   STRATA_MMVQ_R=2|4        rows a wavefront takes in modes 1 and 2 (multi-column calls); mode 3 ignores it
//
// Why a translation unit of its own, rather than more kernels inside native_mmvq.cu: the kernels here call
// SmallTraits::load / ::apply, and adding call sites to them inside that file moved its own inliner cost model
// and repacked (VOPD) 142 of its 504 kernels - the same arithmetic, different instruction packing, but no longer
// byte for byte the ISA the switch-off engine was measured with.  A second translation unit cannot do that, and
// in this layer it cannot even be tempted to: native_mmvq.cu keeps every line it had but the one hook.
//
// The traits come from this directory's own wave_mmvq_small.cuh, a transcription of the upstream ones (see that
// file for why a copy, and for the parity test that catches it drifting).
#include "strata/laminae/wave_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
#include "wave_mmvq_small.cuh"
#include "../../kernels/cuda/s26_tsum.cuh"   // the engine's cross-lane token sum, used here exactly as the generic tail uses it
#endif

namespace strata::laminae {

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
namespace {

namespace s26ts = ::strata::kernels::s26ts;

// A Wave32 per row, 256 threads a block: the launch shape rdna_mmvq.cu's own wavefront-per-row kernels use on
// this architecture.  WAVE is WARP here by construction - the reduction below is s26ts::tsum, which is WARP
// wide - and a wave64 target is served by native_mmvq.cu's own gfx906 arm, not by this file.
constexpr int WAVE = WARP;
constexpr int WAVE_LOG2 = 5;
constexpr int WAVE_BLOCK = 256;
constexpr int WAVES_PER_BLOCK = WAVE_BLOCK / WAVE;
static_assert(WAVE == 1 << WAVE_LOG2);

// Column counts this layer takes.  The accumulators are tmp[R][NCOLS], and tmp[WARPS][NCOLS] in the exact kernel,
// so the register cost grows with the column count; above these a call declines and the generic layout runs, which
// splits a wide window into chunks of its own (launch_multi).  Measured with -Rpass-analysis=kernel-resource-usage
// on gfx1100 over the four formats: the exact kernel and R = 1 spill nothing up to 16 columns and hold 12
// waves/SIMD or better, so every column count the switch has stays here; the R arms lose occupancy with R and
// start spilling (Q4_0, 16 columns, R = 2: 4 VGPRs to scratch), so they stop at 16 columns-times-rows.
constexpr int WAVE_MAX_NCOLS = MAX_NCOLS;
constexpr int WAVE_MAX_ROW_COLS = 16;

// Read at FIRST USE, not at static initialisation: the per-architecture default table (core/gfx11_extra.hpp,
// applied in main once the device is known) puts its value in the environment after this unit's statics run.
// The value, not the presence, decides - STRATA_RDNA_MMVQ_WAVE=0 is off, as is anything outside 1..3.
struct Mode { bool exact, screen, off; };
const Mode& mode() {
    static const Mode m = [] {
        const char* e = std::getenv("STRATA_RDNA_MMVQ_WAVE");
        const int v = e != nullptr ? std::atoi(e) : 0;
        Mode r{};
        r.exact = v == 3;
        r.screen = v == 2 || v == 3;
        r.off = v < 1 || v > 3;
        return r;
    }();
    return m;
}

// Rows a wavefront takes in modes 1 and 2.  Anything but 2 or 4 is one row.
int wave_rows() {
    static const int r = [] {
        const char* v = std::getenv("STRATA_MMVQ_R");
        const int n = v != nullptr ? std::atoi(v) : 1;
        return n == 2 || n == 4 ? n : 1;
    }();
    return r;
}

// The gfx1100 screen of modes 2 and 3: short output matrices lose occupancy with one wavefront per row, and
// 6144-wide projections were tied, so those keep the layout they have.  It reads the SHAPE only, never the number
// of verify tokens, so a window's column count does not change which layout a projection runs on.
bool shape_admitted(int n_in, int n_out) { return n_in <= 1024 || (n_in <= 2560 && n_out >= 1024); }

// ---- mode 3: the generic layout's partial sums, in one wavefront's registers --------------------------------
//
// native_mmvq.cu's native_mmvq_multi_kernel<F, NCOLS, WARPS, 1> gives thread tid = WARP * threadIdx.y + threadIdx.x the blocks
// kbx = tid / F::T, + F::BPI, + 2 * F::BPI, ... of its row, adds the four warps' partial sums in warp order
// (((t0 + t1) + t2) + t3) and reduces across the 32 lanes with an xor butterfly.  Here group g of one wavefront
// holds what thread lane + g * WARP held, the groups are added in that same order, and the lane reduction is the
// same tree, so every output is bitwise that kernel's - and bitwise native_small_mmvq_kernel's for one column,
// which uses the same mapping.  (Against the layout with native_mmvq_set_multi_exact(false) the bits do NOT
// match: that one scales its blocks per iteration with a warp count of 2 above four columns.)
//
// Two identities say what a group's work is without going through tid at all.  F::T divides WARP, so for every g
//     F::kqs(lane + g * WARP) == F::kqs(lane)   and   (lane + g * WARP) / F::T == lane / F::T + g * (WARP / F::T),
// and F::BPI == WARPS * (WARP / F::T).  So with G = WARP / F::T group g walks lane / F::T + g * G, + F::BPI, ...:
// one F::kqs and one division for the whole kernel instead of one per group, and no tid to form.
//
// The groups stay FOUR passes over the row on purpose.  Interleaving them - one loop stepping WARPS * G with the
// four group loads unrolled in the body - keeps the same accumulation order and puts four weight loads in flight
// instead of one, but it also keeps four F::W live: measured on gfx1100 with -Rpass-analysis=kernel-resource-usage
// that cost 8 or 9 waves/SIMD at 8 columns against 16 (and spilled 14 VGPRs at Q8_0 with 15), and merging two
// groups was no better.  One F::W live wins; the loads of ONE pass are independent of each other anyway, which is
// the parallelism the unroller can reach without holding more state.
template <typename F, int NCOLS>
__launch_bounds__(WAVE_BLOCK)
__global__ void wave_exact_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                                       float* __restrict__ y, int n_in, int n_out) {
    static_assert(WARP % F::T == 0, "a warp's lanes must tile the threads that share a weight block");
    static_assert(F::BPI == WARPS * (WARP / F::T), "the generic layout's blocks per iteration");
    constexpr int G = WARP / F::T;   // blocks a warp-group's lanes cover, so F::BPI == WARPS * G
    const int lane = int(threadIdx.x) & (WAVE - 1);
    const int row = int(blockIdx.x) * WAVES_PER_BLOCK + (int(threadIdx.x) >> WAVE_LOG2);
    if (row >= n_out) return;
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;
    const int kqs = F::kqs(lane);   // one F::kqs and no division per group: both are g-invariant (above)
    const typename F::Block* __restrict__ wrow = w + std::size_t(row) * blocks_per_row;
    float tmp[WARPS][NCOLS] = {};
#pragma unroll
    for (int g = 0; g < WARPS; ++g) {
        for (int kbx = lane / F::T + g * G; kbx < blocks_per_row; kbx += F::BPI) {
            const typename F::W wv = F::load(wrow + kbx, kqs);
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                tmp[g][j] += F::apply(wv, x + std::size_t(j) * x_stride + kbx * F::KBY, kqs);
            }
        }
    }
    // s26ts::tsum (s26_tsum.cuh) runs the NCOLS lane reductions in one pass: bitwise the NCOLS separate xor
    // butterflies, with P - 1 + (5 - log2 P) cross-lane moves instead of 5 * NCOLS, as DPP row_xmask /
    // permlanex16 rather than ds_bpermute.  It is what the generic kernel's own tail does under STRATA_TSUM,
    // which the gfx11 default table turns on, and the padding slots cannot reach a real one: every level adds
    // the xor partner's copy of the SAME slot.
    constexpr int P = s26ts::pow2_ceil(NCOLS);
    float v[P];
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        float s = tmp[0][j];
#pragma unroll
        for (int g = 1; g < WARPS; ++g) s += tmp[g][j];
        v[j] = s;
    }
#pragma unroll
    for (int j = NCOLS; j < P; ++j) v[j] = 0.0f;
    const float sum = s26ts::tsum<P>(v, lane);
    const int k = s26ts::tsum_token<P>(lane);
    if (lane == s26ts::tsum_lane<P>(k) && k < NCOLS) y[std::size_t(k) * n_out + row] = sum;
}

// ---- modes 1 and 2: one wavefront per R rows ----------------------------------------------------------------
//
// A lane walks its row with stride WARP / F::T instead of the generic F::BPI, so the partial sums bundle
// differently and the result is the generic layout's only to float rounding.  What it does keep: the SAME kernel
// serves every column count, so a column's value does not depend on how many verify tokens rode along with it.
// R rows a wavefront share one pass over the activations.
template <typename F, int NCOLS, int R>
__launch_bounds__(WAVE_BLOCK)
__global__ void wave_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                                 float* __restrict__ y, int n_in, int n_out) {
    static_assert(WAVE % F::T == 0, "a wavefront's lanes must tile the threads that share a weight block");
    constexpr int BPIW = WAVE / F::T;
    const int lane = int(threadIdx.x) & (WAVE - 1);
    const int row0 = (int(blockIdx.x) * WAVES_PER_BLOCK + (int(threadIdx.x) >> WAVE_LOG2)) * R;
    if (row0 >= n_out) return;
    // One row a wavefront needs no tail test at all - row0 < n_out above already decided it.  Above one, the
    // count is uniform across the wavefront, so the test below is a scalar compare against a constant index.
    const int rows = R == 1 ? 1 : (n_out - row0 < R ? n_out - row0 : R);
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;
    const int kqs = F::kqs(lane);
    float tmp[R][NCOLS] = {};
    for (int kbx = lane / F::T; kbx < blocks_per_row; kbx += BPIW) {
        const Q81Block* xb = x + kbx * F::KBY;
#pragma unroll
        for (int i = 0; i < R; ++i) {
            if (R == 1 || i < rows) {
                const typename F::W wv = F::load(w + std::size_t(row0 + i) * blocks_per_row + kbx, kqs);
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) tmp[i][j] += F::apply(wv, xb + std::size_t(j) * x_stride, kqs);
            }
        }
    }
    constexpr int P = s26ts::pow2_ceil(NCOLS);
    const int k = s26ts::tsum_token<P>(lane);
    const bool writer = lane == s26ts::tsum_lane<P>(k) && k < NCOLS;
#pragma unroll
    for (int i = 0; i < R; ++i) {
        float v[P];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) v[j] = tmp[i][j];
#pragma unroll
        for (int j = NCOLS; j < P; ++j) v[j] = 0.0f;
        const float sum = s26ts::tsum<P>(v, lane);
        if (writer && (R == 1 || i < rows)) y[std::size_t(k) * n_out + row0 + i] = sum;
    }
}

// ---- the launchers ------------------------------------------------------------------------------------------

template <typename F, int NCOLS, int R>
void launch_rows(const typename F::Block* w, const Q81Block* x, float* y, int n_in, int n_out, cudaStream_t s) {
    constexpr int ROWS_PER_BLOCK = WAVES_PER_BLOCK * R;
    const unsigned blocks = unsigned((std::size_t(n_out) + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK);
    wave_kernel<F, NCOLS, R><<<blocks, WAVE_BLOCK, 0, s>>>(w, x, y, n_in, n_out);
}

template <typename F, int NCOLS>
void launch_cols(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, cudaStream_t s) {
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    // The EXACT arm wins.  (C5 reads STRATA_MMVQ_R first, which takes mode 3 off the bitwise kernel whenever
    // both are set - a configuration whose numbers then answer a different question than the one asked.)
    if (mode().exact) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WAVES_PER_BLOCK - 1) / WAVES_PER_BLOCK);
        wave_exact_kernel<F, NCOLS><<<blocks, WAVE_BLOCK, 0, s>>>(w, x, y, n_in, n_out);
        return;
    }
    if constexpr (NCOLS > 1 && NCOLS * 2 <= WAVE_MAX_ROW_COLS) {
        if (wave_rows() == 2) {
            launch_rows<F, NCOLS, 2>(w, x, y, n_in, n_out, s);
            return;
        }
    }
    if constexpr (NCOLS > 1 && NCOLS * 4 <= WAVE_MAX_ROW_COLS) {
        if (wave_rows() == 4) {
            launch_rows<F, NCOLS, 4>(w, x, y, n_in, n_out, s);
            return;
        }
    }
    launch_rows<F, NCOLS, 1>(w, x, y, n_in, n_out, s);
}

// Above WAVE_MAX_NCOLS nothing is instantiated and the call declines, the way the engine's own rdna_*_mmvq
// entries decline - native_mmvq.cu then runs the layout it would have run anyway.
template <typename F>
bool launch(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
#define STRATA_LAMINAE_WAVE_CASE(N)                                                  \
    case N:                                                                  \
        if constexpr (N <= WAVE_MAX_NCOLS) {                                 \
            launch_cols<F, N>(w, x, y, n_in, n_out, s);                      \
            return true;                                                     \
        } else {                                                             \
            return false;                                                    \
        }
    switch (ncols) {
        STRATA_LAMINAE_WAVE_CASE(1)
        STRATA_LAMINAE_WAVE_CASE(2)
        STRATA_LAMINAE_WAVE_CASE(3)
        STRATA_LAMINAE_WAVE_CASE(4)
        STRATA_LAMINAE_WAVE_CASE(5)
        STRATA_LAMINAE_WAVE_CASE(6)
        STRATA_LAMINAE_WAVE_CASE(7)
        STRATA_LAMINAE_WAVE_CASE(8)
#if STRATA_VERIFY_MAX_T > 8
        STRATA_LAMINAE_WAVE_CASE(9)
        STRATA_LAMINAE_WAVE_CASE(10)
        STRATA_LAMINAE_WAVE_CASE(11)
        STRATA_LAMINAE_WAVE_CASE(12)
#if STRATA_VERIFY_MAX_T > 12
        STRATA_LAMINAE_WAVE_CASE(13)
        STRATA_LAMINAE_WAVE_CASE(14)
        STRATA_LAMINAE_WAVE_CASE(15)
        STRATA_LAMINAE_WAVE_CASE(16)
#endif
#endif
        default: return false;
    }
#undef STRATA_LAMINAE_WAVE_CASE
}

}  // namespace

bool wave_mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols,
               void* stream) {
    const Mode& m = mode();
    if (m.off || ncols < 1 || ncols > WAVE_MAX_NCOLS) return false;
    if (n_in % 32 != 0 || n_in <= 0 || n_out <= 0) return false;
    if (m.screen && !shape_admitted(n_in, n_out)) return false;
    const auto s = static_cast<cudaStream_t>(stream);
    switch (type) {
        case SmallTraits<Q40Block, 4>::TYPE: return launch<SmallTraits<Q40Block, 4>>(w, xq, y, n_in, n_out, ncols, s);
        case SmallTraits<Q50Block, 4>::TYPE: return launch<SmallTraits<Q50Block, 4>>(w, xq, y, n_in, n_out, ncols, s);
        case SmallTraits<Q80Block, 8>::TYPE: return launch<SmallTraits<Q80Block, 8>>(w, xq, y, n_in, n_out, ncols, s);
        case SmallTraits<IQ4NLBlock, 4>::TYPE:
            return launch<SmallTraits<IQ4NLBlock, 4>>(w, xq, y, n_in, n_out, ncols, s);
        default: return false;
    }
}

#else

bool wave_mmvq(int, const void*, const void*, float*, int, int, int, void*) { return false; }

#endif

}  // namespace strata::laminae
