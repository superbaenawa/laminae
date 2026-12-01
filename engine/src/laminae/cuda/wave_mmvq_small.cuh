// Copyright (C) 2026 BaeNAWA
// SPDX-License-Identifier: GPL-3.0-or-later
// src/laminae/cuda/wave_mmvq_small.cuh - how this layer's wavefront GEMV reads the four 32-element GGUF weight
// formats (Q4_0, Q5_0, Q8_0, IQ4_NL) and the Q8_1 activation blocks they are dotted against.
//
// WHY THE LAYER CARRIES ITS OWN.  The engine decodes the same formats inside the anonymous namespace of
// src/kernels/cuda/native_mmvq.cu, where a second translation unit cannot reach it, and hoisting it into a
// shared header would turn every rebase of that file into a file-sized merge instead of a hook-sized one.  So
// the decode lives here, written for this layer's needs rather than lifted from there.
//
// WHAT MAY NOT MOVE.  src/laminae/cuda/wave_mmvq.cu claims its EXACT arm is bitwise the engine's generic layout,
// and that claim rests on the FLOAT arithmetic below: the order the STRATA_DP4A accumulations are issued in, and
// the association of the two scale products in `fold_biased` / `fold_plain`.  Integer decode may be shaped
// however reads best - AND, OR and shift are exact - but a reassociated float product is a different number.
//
// WHAT CATCHES DRIFT.  An engine-side change to those formats does not reach this file, so the two decodes can
// part company silently at a rebase.  src/laminae/tests/wave_mmvq_parity.cpp runs both on the same bytes and
// compares outputs bit for bit, so a divergence fails mmvq_wave_parity instead of reaching a model.
//
// Internal linkage throughout (`namespace strata::laminae`'s own anonymous namespace): no ODR relationship with
// the engine's definitions at all.
#pragma once

#include "strata/kernels/dp4a.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#ifndef STRATA_VERIFY_MAX_T
#error "define STRATA_VERIFY_MAX_T from the build - left undefined it reads as 0 inside #if and goes quiet"
#endif

#if !defined(__HIPCC__)
#error "this header decodes with AMDGCN permutes; wave_mmvq.cu includes it on the HIP arm only"
#endif

namespace strata::laminae {
namespace {

// Lanes in a Wave32, warp groups the engine's generic layout splits a row across, and the element count of one
// activation block.  The first two only appear in kBlocksPerSweep, which is what makes a group's walk line up
// with the generic kernel's.
constexpr int kWave = 32;
constexpr int kGroups = 4;
constexpr int kActLen = 32;

// A lane takes its block four quant bytes at a time, and takes two such groups; a 32-bit group is four bytes.
constexpr int kPairs = 2;
constexpr int kQuadBytes = 4;

// Columns one launch may take.  Eight was the 0.2.7 ceiling; wide verify windows raise it (window_limits.hpp).
// Above this the layer declines and native_mmvq.cu chunks the window itself.
constexpr int kMaxCols = STRATA_VERIFY_MAX_T < 8 ? 8 : STRATA_VERIFY_MAX_T;

// ---- the blocks, as they sit in the GGUF buffer --------------------------------------------------------------
//
// Field names are this layer's; the LAYOUT is the file format's and is pinned by the asserts below.

struct ActBlock {     // Q8_1: a scale and the block's own sum, then 32 signed bytes
    half2 dsum;
    int8_t val[32];
};
struct WgtQ40 {       // 32 unsigned nibbles around a zero point of 8
    half scale;
    uint8_t nib[16];
};
struct WgtQ50 {       // the same, with each nibble's fifth bit held apart
    half scale;
    uint8_t top[4];
    uint8_t nib[16];
};
struct WgtQ80 {       // 32 signed bytes
    half scale;
    int8_t val[32];
};
struct WgtIQ4NL {     // 32 nibbles, each an index into a 16-entry nonlinear codebook
    half scale;
    uint8_t nib[16];
};

static_assert(sizeof(ActBlock) == 36 && alignof(ActBlock) == 4, "Q8_1 block layout");
static_assert(sizeof(WgtQ40) == 18 && alignof(WgtQ40) == 2, "Q4_0 block layout");
static_assert(sizeof(WgtQ50) == 22 && alignof(WgtQ50) == 2, "Q5_0 block layout");
static_assert(sizeof(WgtQ80) == 34 && alignof(WgtQ80) == 2, "Q8_0 block layout");
static_assert(sizeof(WgtIQ4NL) == 18 && alignof(WgtIQ4NL) == 2, "IQ4_NL block layout");
static_assert(offsetof(WgtQ40, nib) == 2 && offsetof(WgtIQ4NL, nib) == 2, "quants follow the scale");
static_assert(offsetof(WgtQ50, top) == 2 && offsetof(WgtQ50, nib) == 6, "Q5_0 keeps its fifth bits first");
static_assert(offsetof(WgtQ80, val) == 2, "quants follow the scale");

// ---- reading four quant bytes at a time ------------------------------------------------------------------
//
// A block's quants are only two-byte aligned (Q3_K's 110-byte stride leaves every other block that way), so a
// 32-bit read has to be spelled out.  RDNA4 lowers an align-2 __builtin_memcpy straight to one unaligned global
// load; everywhere else it is the pinned pair of 16-bit loads and a little-endian join.
__device__ __forceinline__ int quad(const void* base, int index) {
    const auto* pair = static_cast<const uint16_t*>(base) + 2 * index;
#if defined(__gfx1200__) || defined(__gfx1201__)
    int out;
    __builtin_memcpy(&out, pair, sizeof out);
    return out;
#else
    return int(pair[0]) | (int(pair[1]) << 16);
#endif
}

// The activation bytes a lane's chunk needs, as four-byte groups.
__device__ __forceinline__ const int* act_quads(const ActBlock* __restrict__ a, int chunk) {
    return reinterpret_cast<const int*>(a->val) + chunk;
}

// ---- the IQ4_NL codebook ------------------------------------------------------------------------------------
//
// Sixteen levels, aligned so the expansion below can read them as four 32-bit words.
__device__ __align__(4) int8_t kIq4nlLevels[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113
};

// Eight packed nibbles to eight levels, as two four-byte groups: the even nibbles and the odd ones.  Each half
// takes three v_perm_b32 - two to gather the low and high eight levels by the nibble's bottom three bits, one to
// pick between them on the fourth bit.  Pure byte shuffling, so the result is exact by construction.
__device__ __forceinline__ int2 iq4nl_expand(int packed) {
    const uint32_t* levels = reinterpret_cast<const uint32_t*>(kIq4nlLevels);
    const uint32_t nib[kPairs] = { uint32_t(packed), uint32_t(packed) >> 4 };
    uint32_t out[kPairs];
#pragma unroll
    for (int h = 0; h < kPairs; ++h) {
        const uint32_t pick = nib[h] & 0x07070707u;
        const uint32_t lower = __builtin_amdgcn_perm(levels[1], levels[0], pick);
        const uint32_t upper = __builtin_amdgcn_perm(levels[3], levels[2], pick);
        out[h] = __builtin_amdgcn_perm(upper, lower, 0x03020100u | ((nib[h] & 0x08080808u) >> 1));
    }
    return make_int2(int(out[0]), int(out[1]));
}

// ---- the two accumulation shapes ------------------------------------------------------------------------
//
// ORDER IS LOAD-BEARING (see the header note).  A split format issues lo, hi, lo, hi; a byte format issues its
// two groups in order.  Both match what the engine's generic kernel does for the same block.

__device__ __forceinline__ int dot_split(const int (&lo)[2], const int (&hi)[2], const int* q8) {
    int sum32 = 0;
#pragma unroll
    for (int p = 0; p < kPairs; ++p) {
        sum32 = STRATA_DP4A(lo[p], q8[p], sum32);
        sum32 = STRATA_DP4A(hi[p], q8[p + kQuadBytes], sum32);
    }
    return sum32;
}

__device__ __forceinline__ int dot_bytes(const int (&v)[2], const int* q8) {
    int sum32 = 0;
#pragma unroll
    for (int p = 0; p < kPairs; ++p) sum32 = STRATA_DP4A(v[p], q8[p], sum32);
    return sum32;
}

// ---- and the two scale tails ----------------------------------------------------------------------------
//
// ASSOCIATION IS LOAD-BEARING.  Q4_0 and Q5_0 hold unsigned quants around a zero point, so the block's integer
// dot carries a bias that the activation block's own sum pays off; Q8_0 and IQ4_NL are symmetric and need only
// the product of the two block scales.

__device__ __forceinline__ float fold_biased(float wd, int acc, half2 dsum, float zero) {
    const float2 a = __half22float2(dsum);
    return wd * (acc * a.x - zero * a.y);
}

__device__ __forceinline__ float fold_plain(float wd, int acc, half2 dsum) {
    return wd * __low2float(dsum) * float(acc);
}

// ---- the codecs -------------------------------------------------------------------------------------------
//
// One per format, each a plain struct (no specialisation chain): the kernels take it as a template argument and
// reach kBlockLen / kLanes / kActPerBlock / kBlocksPerSweep, Regs, fetch and dot.
//   kBlockLen       weights one block holds
//   kLanes          lanes that share a block, so each takes 32 / kLanes of it
//   kActPerBlock    activation blocks one weight block spans (one, at 32 weights each)
//   kBlocksPerSweep blocks the four warp groups cover between them in one pass - what makes a group's walk line
//                   up with the generic kernel's, and so what the EXACT arm's bitwise claim needs
//   kType           the stable GGML type id, which the hook in native_mmvq.cu dispatches on

template <int Lanes>
__device__ __forceinline__ int chunk_of(int lane) {
    return 2 * (lane % Lanes);
}

struct CodecQ40 {
    using Block = WgtQ40;
    static constexpr int kType = 2;
    static constexpr int kBlockLen = 32, kLanes = 2, kActPerBlock = 1;
    static constexpr int kBlocksPerSweep = kGroups * (kWave / kLanes);
    struct Regs { int lo[2], hi[2]; float scale; };

    __device__ static Regs fetch(const Block* __restrict__ b, int chunk) {
        Regs r;
#pragma unroll
        for (int p = 0; p < kPairs; ++p) {
            const int packed = quad(b->nib, chunk + p);
            r.lo[p] = packed & 0x0f0f0f0f;
            r.hi[p] = (packed >> 4) & 0x0f0f0f0f;
        }
        r.scale = __half2float(b->scale);
        return r;
    }
    __device__ static float dot(const Regs& r, const ActBlock* __restrict__ a, int chunk) {
        return fold_biased(r.scale, dot_split(r.lo, r.hi, act_quads(a, chunk)), a->dsum, 4.0f);
    }
};

struct CodecQ50 {
    using Block = WgtQ50;
    static constexpr int kType = 6;
    static constexpr int kBlockLen = 32, kLanes = 2, kActPerBlock = 1;
    static constexpr int kBlocksPerSweep = kGroups * (kWave / kLanes);
    struct Regs { int lo[2], hi[2]; float scale; };

    // The fifth bit of each quant sits in the block's `top` word, one bit per quant: bit q for the low nibble of
    // byte q, bit 16 + q for the high one.  Both land in bit 4 of their byte.
    __device__ static Regs fetch(const Block* __restrict__ b, int chunk) {
        Regs r;
        const int top = quad(b->top, 0);
#pragma unroll
        for (int p = 0; p < kPairs; ++p) {
            const int packed = quad(b->nib, chunk + p);
            const int bits = top >> (4 * (chunk + p));
            int lo = packed & 0x0f0f0f0f;
            int hi = (packed >> 4) & 0x0f0f0f0f;
#pragma unroll
            for (int q = 0; q < kQuadBytes; ++q) {
                lo |= ((bits >> q) & 1) << (8 * q + 4);
                hi |= ((bits >> (16 + q)) & 1) << (8 * q + 4);
            }
            r.lo[p] = lo;
            r.hi[p] = hi;
        }
        r.scale = __half2float(b->scale);
        return r;
    }
    __device__ static float dot(const Regs& r, const ActBlock* __restrict__ a, int chunk) {
        return fold_biased(r.scale, dot_split(r.lo, r.hi, act_quads(a, chunk)), a->dsum, 8.0f);
    }
};

struct CodecQ80 {
    using Block = WgtQ80;
    static constexpr int kType = 8;
    static constexpr int kBlockLen = 32, kLanes = 4, kActPerBlock = 1;
    static constexpr int kBlocksPerSweep = kGroups * (kWave / kLanes);
    struct Regs { int v[2]; float scale; };

    __device__ static Regs fetch(const Block* __restrict__ b, int chunk) {
        Regs r;
#pragma unroll
        for (int p = 0; p < kPairs; ++p) r.v[p] = quad(b->val, chunk + p);
        r.scale = __half2float(b->scale);
        return r;
    }
    __device__ static float dot(const Regs& r, const ActBlock* __restrict__ a, int chunk) {
        return fold_plain(r.scale, dot_bytes(r.v, act_quads(a, chunk)), a->dsum);
    }
};

struct CodecIQ4NL {
    using Block = WgtIQ4NL;
    static constexpr int kType = 20;
    static constexpr int kBlockLen = 32, kLanes = 2, kActPerBlock = 1;
    static constexpr int kBlocksPerSweep = kGroups * (kWave / kLanes);
    struct Regs { int lo[2], hi[2]; float scale; };

    __device__ static Regs fetch(const Block* __restrict__ b, int chunk) {
        Regs r;
#pragma unroll
        for (int p = 0; p < kPairs; ++p) {
            const int2 level = iq4nl_expand(quad(b->nib, chunk + p));
            r.lo[p] = level.x;
            r.hi[p] = level.y;
        }
        r.scale = __half2float(b->scale);
        return r;
    }
    __device__ static float dot(const Regs& r, const ActBlock* __restrict__ a, int chunk) {
        return fold_plain(r.scale, dot_split(r.lo, r.hi, act_quads(a, chunk)), a->dsum);
    }
};

}  // namespace
}  // namespace strata::laminae
