// Copyright (C) 2026 BaeNAWA
// SPDX-License-Identifier: GPL-3.0-or-later
// src/laminae/cpu/iq_rows.cpp - Laminae's CPU expert rows for the i-quant weight formats.
//
// Four kernels live here.  Each one stands in for a row the engine would otherwise compute somewhere else and
// reproduces that row's arithmetic exactly - the same integer lanes, the same fma operands in the same order, the
// same horizontal-sum tree - so turning one on can change how long a decode window takes and nothing else:
//
//   IQ3_S / IQ3_XXS gate and up rows, one token.  ggml-cpu's dot rebuilds every 8-byte grid entry from eight
//   scalar loads.  Here the grid lives as four byte planes and a superblock's 64 indices resolve with vpermt2b,
//   which costs no load per entry.
//
//   IQ2_S gate and up rows, one token.  That grid holds three distinct byte values, so an entry fits in eight
//   2-bit codes and a gate row's and an up row's 64 groups resolve in the same lookup.
//
//   The STRATA_IQ_REGGRID rows (opt-in).  IQ3_XXS, IQ3_S and IQ2_S with the whole packed grid held in zmm
//   registers, for one token and for up to four at a time.
//
//   IQ4_NL down rows against Q8_0 activations, in 512-bit lanes.
//
// Scalar loads, scale expansion and the horizontal sum are written here rather than pulled out of the upstream
// i-quant unit: that unit keeps its own and the layer does not touch it.
//
// Build note: cmake/laminae.cmake compiles this file with the AVX-512 flag set of the upstream i-quant unit plus
// -mavx512bitalg (the IQ3_XXS sign parity below needs vpopcntb).  That makes start-up code dangerous - a probe or
// a table builder runs before any dispatch decision, and GCC will happily vectorize a global initializer with zmm
// moves, which kills an AVX2-only machine before main().  Everything reachable that early carries
// STRATA_AVX512_SAFE_INIT, which subtracts the AVX-512 features again and forbids inlining.
#include "strata/laminae/iq_rows.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

namespace strata::laminae {
namespace {

#if defined(_MSC_VER) && !defined(__clang__)
#define LAM_INLINE __forceinline              // left as a call, MSVC spills the accumulators around it
#define LAM_OUTLINE __declspec(noinline)
#else
#define LAM_INLINE inline __attribute__((always_inline))
#define LAM_OUTLINE __attribute__((noinline))
#endif

#if defined(__GNUC__) && !defined(__clang__)
#define STRATA_AVX512_SAFE_INIT \
    __attribute__((noinline)) __attribute__((target("no-avx512f,no-avx512vl,no-avx512bw,no-avx512dq,no-avx512vnni,no-avx512vbmi")))
#else
#define STRATA_AVX512_SAFE_INIT
#endif

// ======================= pieces every kernel below shares =======================

/// one half-precision weight scale as a float; F16C, so the conversion is exact
inline float fp16(uint16_t raw) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) raw)));
}

/// an unaligned scalar read out of a packed block; every compiler folds the memcpy to one load
template <typename W>
inline W ld(const uint8_t* at) {
    W held;
    std::memcpy(&held, at, sizeof(W));
    return held;
}

/// SwiGLU of one gate/up pair, as the engine's own ff loop writes it
inline float swiglu(float gate, float up) {
    return (gate / (1.f + std::exp(-gate))) * up;
}

/// How far ahead of the row cursor to prefetch, in bytes; STRATA_IQ_PREFETCH=0 switches it off.  Expert rows are
/// streamed once and never revisited, so the hardware prefetcher has no stride history to work from.
const int pf_bytes = [] {
    const char* set = std::getenv("STRATA_IQ_PREFETCH");
    return set != nullptr ? std::atoi(set) : 2048;
}();

/// pull the two cache lines that hold the block `pf_bytes` further down this row
inline void pf_block(const uint8_t* cursor) {
    if (pf_bytes > 0) {
        _mm_prefetch((const char*) cursor + pf_bytes, _MM_HINT_T0);
        _mm_prefetch((const char*) cursor + pf_bytes + 64, _MM_HINT_T0);
    }
}

/// ggml-cpu's hsum_float_8: the two 128-bit halves, then the upper pair, then the odd element.  Every kernel that
/// has to land on a ggml row ends here and nowhere else - this sum is never reassociated.
inline float hsum_ps8(__m256 wide) {
    __m128 half = _mm_add_ps(_mm256_extractf128_ps(wide, 1), _mm256_castps256_ps128(wide));
    half = _mm_add_ps(half, _mm_movehl_ps(half, half));
    half = _mm_add_ss(half, _mm_movehdup_ps(half));
    return _mm_cvtss_f32(half);
}

/// Four int16 scales spread so that zmm word lanes 0-7 hold `s0`, 8-15 `s1`, 16-23 `s2` and 24-31 `s3` - the shape
/// a maddubs result (two products to an int16 lane) wants before vpmaddwd folds it down to int32.
inline __m512i spread_scales(int s0, int s1, int s2, int s3) {
    const uint64_t first = (uint64_t) (uint16_t) s0 | ((uint64_t) (uint16_t) s1 << 16);
    const uint64_t second = (uint64_t) (uint16_t) s2 | ((uint64_t) (uint16_t) s3 << 16);
    const uint64_t quad = first | (second << 32);
    const __m512i pick = _mm512_set_epi16(3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2,
                                          1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    return _mm512_permutexvar_epi16(pick, _mm512_set1_epi64((long long) quad));
}

/// what CPUID leaf 7 subleaf 0 answers; AVX2-safe, it is read before any dispatch has happened
struct Leaf7 {
    unsigned ebx;
    unsigned ecx;
};
STRATA_AVX512_SAFE_INIT
Leaf7 cpuid7() noexcept {
#if defined(_MSC_VER)
    int regs[4];
    __cpuidex(regs, 7, 0);
    return Leaf7{(unsigned) regs[1], (unsigned) regs[2]};
#else
    unsigned leaf = 0, feat_b = 0, feat_c = 0, feat_d = 0;
    __cpuid_count(7, 0, leaf, feat_b, feat_c, feat_d);
    (void) leaf;
    (void) feat_d;
    return Leaf7{feat_b, feat_c};
#endif
}
inline bool has(unsigned reg, int n) {
    return ((reg >> n) & 1u) != 0;
}

// ======================= IQ3_S and IQ3_XXS, one token =======================
//
// What has to come out is ggml-cpu's AVX2 dot, which keeps eight int32 lanes a superblock: lane k accumulates,
// over the eight sub-blocks, scale(sb) * entry_k(sb) . act.  Those lane values are the contract; how they get
// filled is free, because integer addition is exact in any order.
//
// The filling here: byte b of every grid word goes into its own plane, so a plane answers a superblock's 64
// indices with four vpermt2b (128 entries each) plus a blend tree on the high index bits - bit 7 from the qs
// byte's sign, bit 8 (IQ3_S only) from the qh bitmap.  Two rounds of byte-then-word unpacking interleave the four
// planes into `grp[m]`, whose dword (lane L, slot q) carries entry 16L + 4m + q.  The activations are shuffled
// into that order once a call, the sign bitmap transposed with one vpermw.  Everything after that - the maddubs
// and madd, the single fma a superblock, the final hsum - is ggml's own, operand for operand.

alignas(64) uint8_t g3s_plane[4][512];
alignas(64) uint8_t g3x_plane[4][256];
alignas(64) uint8_t g3x_signbits[128];   // ksigns_iq2xs: bit w of entry s is the sign of that group's weight w

STRATA_AVX512_SAFE_INIT
bool g3s_planes_built() noexcept {
    static const bool done = [] {
        for (int ent = 0; ent < 512; ++ent) {
            const uint32_t word = iq3s_grid[ent];
            for (int b = 0; b < 4; ++b) g3s_plane[b][ent] = (uint8_t) (word >> (8 * b));
        }
        return true;
    }();
    return done;
}

STRATA_AVX512_SAFE_INIT
bool g3x_planes_built() noexcept {
    static const bool done = [] {
        for (int ent = 0; ent < 256; ++ent) {
            const uint32_t word = iq3xxs_grid[ent];
            for (int b = 0; b < 4; ++b) g3x_plane[b][ent] = (uint8_t) (word >> (8 * b));
        }
        for (int s = 0; s < 128; ++s) g3x_signbits[s] = ksigns_iq2xs[s];
        return true;
    }();
    return done;
}

/// the activations of one Q8_K row in grp order: slot 256 i + 64 m + 16 L + j takes y[i].qs[64 L + 16 m + j]
inline void q8_regroup(const block_q8_K* y, int nblk, int8_t* dst) {
    for (int blk = 0; blk < nblk; ++blk)
        for (int sub = 0; sub < 4; ++sub)
            for (int quarter = 0; quarter < 4; ++quarter)
                std::memcpy(dst + 256 * blk + 64 * sub + 16 * quarter,
                            y[blk].qs + 64 * quarter + 16 * sub, 16);
}

/// the regrouped activations in a per-thread buffer, or nullptr for a row wider than the buffer holds
inline const int8_t* q8_regrouped(const block_q8_K* y, int nblk, int n_embd) {
    constexpr int kCap = 16384;
    alignas(64) thread_local int8_t held[kCap];
    if (n_embd > kCap) return nullptr;
    q8_regroup(y, nblk, held);
    return held;
}

/// one IQ3_S row against one Q8_K row, bit for bit ggml_vec_dot_iq3_s_q8_K
inline float dot_iq3s(const uint8_t* wrow, int nblk, const block_q8_K* act, const int8_t* ygrp) {
    const __m512i nul = _mm512_setzero_si512();
    const __m256i trans = _mm256_setr_epi16(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    const __m512i* pl0 = (const __m512i*) g3s_plane[0];
    const __m512i* pl1 = (const __m512i*) g3s_plane[1];
    const __m512i* pl2 = (const __m512i*) g3s_plane[2];
    const __m512i* pl3 = (const __m512i*) g3s_plane[3];
    __m256 acc8 = _mm256_setzero_ps();
    for (int i = 0; i < nblk; ++i) {
        const uint8_t* blk = wrow + (size_t) i * 110;   // d | qs[64] | qh[8] | signs[32] | scales[4]
        pf_block(blk);
        const __m512i code = _mm512_loadu_si512((const void*) (blk + 2));
        const __mmask64 hi7 = _mm512_movepi8_mask(code);
        const __mmask64 hi8 = _cvtu64_mask64(ld<uint64_t>(blk + 66));
        auto gather = [&](const __m512i* pl) {
            const __m512i h0 = _mm512_permutex2var_epi8(_mm512_load_si512(pl + 0), code, _mm512_load_si512(pl + 1));
            const __m512i h1 = _mm512_permutex2var_epi8(_mm512_load_si512(pl + 2), code, _mm512_load_si512(pl + 3));
            const __m512i h2 = _mm512_permutex2var_epi8(_mm512_load_si512(pl + 4), code, _mm512_load_si512(pl + 5));
            const __m512i h3 = _mm512_permutex2var_epi8(_mm512_load_si512(pl + 6), code, _mm512_load_si512(pl + 7));
            return _mm512_mask_blend_epi8(hi8, _mm512_mask_blend_epi8(hi7, h0, h1),
                                          _mm512_mask_blend_epi8(hi7, h2, h3));
        };
        const __m512i by0 = gather(pl0);
        const __m512i by1 = gather(pl1);
        const __m512i by2 = gather(pl2);
        const __m512i by3 = gather(pl3);
        const __m512i w0 = _mm512_unpacklo_epi8(by0, by1);
        const __m512i w1 = _mm512_unpackhi_epi8(by0, by1);
        const __m512i w2 = _mm512_unpacklo_epi8(by2, by3);
        const __m512i w3 = _mm512_unpackhi_epi8(by2, by3);
        const __m512i grp0 = _mm512_unpacklo_epi16(w0, w2);
        const __m512i grp1 = _mm512_unpackhi_epi16(w0, w2);
        const __m512i grp2 = _mm512_unpacklo_epi16(w1, w3);
        const __m512i grp3 = _mm512_unpackhi_epi16(w1, w3);
        alignas(32) uint64_t sgn[4];
        _mm256_store_si256((__m256i*) sgn, _mm256_permutexvar_epi16(
                                               trans, _mm256_loadu_si256((const __m256i*) (blk + 74))));
        const uint8_t p0 = blk[106], p1 = blk[107], p2 = blk[108], p3 = blk[109];
        const __m512i sc_even = spread_scales(2 * (p0 & 15) + 1, 2 * (p1 & 15) + 1,
                                              2 * (p2 & 15) + 1, 2 * (p3 & 15) + 1);
        const __m512i sc_odd = spread_scales(2 * (p0 >> 4) + 1, 2 * (p1 >> 4) + 1,
                                             2 * (p2 >> 4) + 1, 2 * (p3 >> 4) + 1);
        const int8_t* ya = ygrp + 256 * i;
        auto fold = [&](const __m512i& grp, int m, const __m512i& sc) {
            const __m512i raw = _mm512_loadu_si512((const void*) (ya + 64 * m));
            const __m512i qy = _mm512_mask_sub_epi8(raw, _cvtu64_mask64(sgn[m]), nul, raw);
            return _mm512_madd_epi16(_mm512_maddubs_epi16(grp, qy), sc);
        };
        const __m512i k03 = _mm512_add_epi32(fold(grp0, 0, sc_even), fold(grp2, 2, sc_odd));
        const __m512i k47 = _mm512_add_epi32(fold(grp1, 1, sc_even), fold(grp3, 3, sc_odd));
        const __m256i a8 = _mm256_add_epi32(_mm512_castsi512_si256(k03), _mm512_extracti64x4_epi64(k03, 1));
        const __m256i b8 = _mm256_add_epi32(_mm512_castsi512_si256(k47), _mm512_extracti64x4_epi64(k47, 1));
        const __m128i a4 = _mm_add_epi32(_mm256_castsi256_si128(a8), _mm256_extracti128_si256(a8, 1));
        const __m128i b4 = _mm_add_epi32(_mm256_castsi256_si128(b8), _mm256_extracti128_si256(b8, 1));
        const __m256i lanes = _mm256_set_m128i(b4, a4);
        const float dw = fp16(ld<uint16_t>(blk)) * act[i].d;
        acc8 = _mm256_fmadd_ps(_mm256_set1_ps(dw), _mm256_cvtepi32_ps(lanes), acc8);
    }
    return hsum_ps8(acc8);
}

/// one IQ3_XXS row against one Q8_K row, bit for bit ggml_vec_dot_iq3_xxs_q8_K.  Same plane decode over a
/// 256-entry grid (two vpermt2b and one blend to a plane); the sign bytes come from the four 7-bit keven_signs
/// indices packed in each pair of u32, picked apart with one vpmultishiftqb and looked up in the sign-bit table.
inline float dot_iq3xxs(const uint8_t* wrow, int nblk, const block_q8_K* act, const int8_t* ygrp) {
    const __m512i nul = _mm512_setzero_si512();
    const __m256i trans = _mm256_setr_epi16(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    // byte offsets 0, 7, 14 and 21 inside each 32-bit half: where a sub-block's four 7-bit sign indices start
    const __m512i cut7 = _mm512_set1_epi64(0x352E2720150E0700ll);
    const __m512i low7 = _mm512_set1_epi8(127);
    const __m512i sgA = _mm512_load_si512((const void*) g3x_signbits);
    const __m512i sgB = _mm512_load_si512((const void*) (g3x_signbits + 64));
    const __m512i* pl0 = (const __m512i*) g3x_plane[0];
    const __m512i* pl1 = (const __m512i*) g3x_plane[1];
    const __m512i* pl2 = (const __m512i*) g3x_plane[2];
    const __m512i* pl3 = (const __m512i*) g3x_plane[3];
    __m256 acc8 = _mm256_setzero_ps();
    for (int i = 0; i < nblk; ++i) {
        const uint8_t* blk = wrow + (size_t) i * 98;   // d | qs[64] grid bytes | 8 x u32 (signs + scale)
        pf_block(blk);
        const __m512i code = _mm512_loadu_si512((const void*) (blk + 2));
        const __mmask64 hi7 = _mm512_movepi8_mask(code);
        auto gather = [&](const __m512i* pl) {
            const __m512i h0 = _mm512_permutex2var_epi8(_mm512_load_si512(pl + 0), code, _mm512_load_si512(pl + 1));
            const __m512i h1 = _mm512_permutex2var_epi8(_mm512_load_si512(pl + 2), code, _mm512_load_si512(pl + 3));
            return _mm512_mask_blend_epi8(hi7, h0, h1);
        };
        const __m512i by0 = gather(pl0);
        const __m512i by1 = gather(pl1);
        const __m512i by2 = gather(pl2);
        const __m512i by3 = gather(pl3);
        const __m512i w0 = _mm512_unpacklo_epi8(by0, by1);
        const __m512i w1 = _mm512_unpackhi_epi8(by0, by1);
        const __m512i w2 = _mm512_unpacklo_epi8(by2, by3);
        const __m512i w3 = _mm512_unpackhi_epi8(by2, by3);
        const __m512i grp0 = _mm512_unpacklo_epi16(w0, w2);
        const __m512i grp1 = _mm512_unpackhi_epi16(w0, w2);
        const __m512i grp2 = _mm512_unpacklo_epi16(w1, w3);
        const __m512i grp3 = _mm512_unpackhi_epi16(w1, w3);
        // 32 sign bytes in natural order (weights 8j..8j+7 of sub-block sb land at byte 4 sb + j), then grp order
        const __m256i packed = _mm256_loadu_si256((const __m256i*) (blk + 66));
        const __m512i keys = _mm512_and_si512(
            _mm512_multishift_epi64_epi8(cut7, _mm512_castsi256_si512(packed)), low7);
        const __m512i sbytes = _mm512_permutex2var_epi8(sgA, keys, sgB);
        alignas(32) uint64_t sgn[4];
        _mm256_store_si256((__m256i*) sgn,
                           _mm256_permutexvar_epi16(trans, _mm512_castsi512_si256(sbytes)));
        uint32_t head[8];
        std::memcpy(head, blk + 66, 32);
        const __m512i sc_even = spread_scales(2 * (int) (head[0] >> 28) + 1, 2 * (int) (head[2] >> 28) + 1,
                                              2 * (int) (head[4] >> 28) + 1, 2 * (int) (head[6] >> 28) + 1);
        const __m512i sc_odd = spread_scales(2 * (int) (head[1] >> 28) + 1, 2 * (int) (head[3] >> 28) + 1,
                                             2 * (int) (head[5] >> 28) + 1, 2 * (int) (head[7] >> 28) + 1);
        const int8_t* ya = ygrp + 256 * i;
        auto fold = [&](const __m512i& grp, int m, const __m512i& sc) {
            const __m512i raw = _mm512_loadu_si512((const void*) (ya + 64 * m));
            const __m512i qy = _mm512_mask_sub_epi8(raw, _cvtu64_mask64(sgn[m]), nul, raw);
            return _mm512_madd_epi16(_mm512_maddubs_epi16(grp, qy), sc);
        };
        const __m512i k03 = _mm512_add_epi32(fold(grp0, 0, sc_even), fold(grp2, 2, sc_odd));
        const __m512i k47 = _mm512_add_epi32(fold(grp1, 1, sc_even), fold(grp3, 3, sc_odd));
        const __m256i a8 = _mm256_add_epi32(_mm512_castsi512_si256(k03), _mm512_extracti64x4_epi64(k03, 1));
        const __m256i b8 = _mm256_add_epi32(_mm512_castsi512_si256(k47), _mm512_extracti64x4_epi64(k47, 1));
        const __m128i a4 = _mm_add_epi32(_mm256_castsi256_si128(a8), _mm256_extracti128_si256(a8, 1));
        const __m128i b4 = _mm_add_epi32(_mm256_castsi256_si128(b8), _mm256_extracti128_si256(b8, 1));
        const __m256i lanes = _mm256_set_m128i(b4, a4);
        const float dw = fp16(ld<uint16_t>(blk)) * act[i].d;
        acc8 = _mm256_fmadd_ps(_mm256_set1_ps(dw), _mm256_cvtepi32_ps(lanes), acc8);
    }
    return 0.25f * hsum_ps8(acc8);
}

}  // namespace

STRATA_AVX512_SAFE_INIT
bool iq3xxs_1t_supported() noexcept {
    return iq3s_1t_supported() && g3x_planes_built();
}

STRATA_AVX512_SAFE_INIT
bool iq3s_1t_supported() noexcept {
    static const bool isa = [] {
        const Leaf7 id = cpuid7();
        return has(id.ebx, 16) && has(id.ebx, 30) && has(id.ecx, 1);   // AVX512F, AVX512BW, AVX512_VBMI
    }();
    return isa && g3s_planes_built();
}

void iq3xxs_gu_rows_1t(const uint8_t* blob, size_t row_stride, size_t up_at, int n_embd, const void* act, float* out,
                       int beg, int end) {
    const auto* y = static_cast<const block_q8_K*>(act);
    const int nblk = n_embd / QK_K;
    const int8_t* ygrp = q8_regrouped(y, nblk, n_embd);
    if (ygrp == nullptr) return;
    for (int r = beg; r < end; ++r) {
        const uint8_t* at = blob + (size_t) r * row_stride;
        const float gate = dot_iq3xxs(at, nblk, y, ygrp);
        const float up = dot_iq3xxs(at + up_at, nblk, y, ygrp);
        out[r] = swiglu(gate, up);
    }
}

void iq3s_gu_rows_1t(const uint8_t* blob, size_t row_stride, size_t up_at, int n_embd, const void* act, float* out,
                     int beg, int end) {
    const auto* y = static_cast<const block_q8_K*>(act);
    const int nblk = n_embd / QK_K;
    const int8_t* ygrp = q8_regrouped(y, nblk, n_embd);
    if (ygrp == nullptr) return;
    for (int r = beg; r < end; ++r) {
        const uint8_t* at = blob + (size_t) r * row_stride;
        const float gate = dot_iq3s(at, nblk, y, ygrp);
        const float up = dot_iq3s(at + up_at, nblk, y, ygrp);
        out[r] = swiglu(gate, up);
    }
}

void iq3s_rows_1t(const uint8_t* w, size_t row_stride, int n_embd, const void* act, float* out, int beg, int end) {
    const auto* y = static_cast<const block_q8_K*>(act);
    const int nblk = n_embd / QK_K;
    const int8_t* ygrp = q8_regrouped(y, nblk, n_embd);
    if (ygrp == nullptr) return;
    for (int r = beg; r < end; ++r) out[r] = dot_iq3s(w + (size_t) r * row_stride, nblk, y, ygrp);
}

namespace {

// ======================= STRATA_IQ_REGGRID: packed grids in registers (opt-in) =======================
//
// Decoding a 256-weight block of IQ3_XXS (18), IQ3_S (21) or IQ2_S (22) costs eight or sixteen scalar grid
// lookups a chunk, which MSVC turns into ~90 instructions with spills around them.  The grids are tiny in
// content though - IQ3_S uses the odd values 1..15, IQ3_XXS eight values, IQ2_S three - so an entry packs into
// one 16-bit word of 4-bit or 2-bit codes and a whole grid into 8, 16 or 32 zmm registers.  A block's indices
// then resolve with vpermt2b / vpermt2w (128 or 64 entries a pair of tables) and a blend tree on the upper index
// bits; vpmultishiftqb spreads the codes back to bytes and one vpshufb maps them to the values.  The four chunks'
// scales come out of one small vector by vpermw, and IQ3_XXS's sign masks from popcounts.
//
// Magnitudes, sign masks and scales come out bit identical to the default kernels' decode, and the sums below
// are the default kernels' sums - row_dot for several tokens, row_dot_x (ggml-cpu's order) for one - so these
// rows are the default rows.  STRATA_IQ_REGGRID=1 turns them on; off, nothing here is reached.

alignas(64) uint16_t pk2_word[1024];                     // IQ2_S: an entry is eight 2-bit codes
alignas(64) uint8_t pk3x_lo[256], pk3x_hi[256];          // IQ3_XXS: an entry is four 4-bit codes, split by byte
alignas(64) uint8_t pk3s_lo[512], pk3s_hi[512];          // IQ3_S likewise, over twice as many entries
alignas(64) uint8_t pk3x_val[64], pk2_val[64];           // code -> byte value, repeated in each 128-bit lane

bool pk_isa_ok() {
    const Leaf7 id = cpuid7();
    // VBMI (vpermt2b, vpmultishiftqb), BITALG (vpopcntb), VPOPCNTDQ - Zen 4 and Zen 5, Ice Lake and later
    return has(id.ecx, 1) && has(id.ecx, 12) && has(id.ecx, 14);
}

/// Pack `n` grid entries of `nval` bytes each into words of `bits`-bit codes, with the sorted distinct byte
/// values written to `lut`.  Returns false if the grid names more values than the codes can index, which would
/// mean a different ggml build; the caller then leaves the default kernels in place.
template <typename G>
bool pk_encode(const G* grid, int n, int nval, int bits, uint16_t* words, uint8_t* lut) {
    bool used[256] = {};
    for (int ent = 0; ent < n; ++ent)
        for (int k = 0; k < nval; ++k) used[(uint8_t) (grid[ent] >> (8 * k))] = true;
    uint8_t to_code[256] = {};
    int ncode = 0;
    for (int v = 0; v < 256; ++v) {
        if (!used[v]) continue;
        if (ncode >= (1 << bits) || ncode >= 16) return false;
        to_code[v] = (uint8_t) ncode;
        for (int rep = 0; rep < 4; ++rep) lut[16 * rep + ncode] = (uint8_t) v;
        ++ncode;
    }
    for (int ent = 0; ent < n; ++ent) {
        uint16_t packed = 0;
        for (int k = 0; k < nval; ++k)
            packed = (uint16_t) (packed | (to_code[(uint8_t) (grid[ent] >> (8 * k))] << (bits * k)));
        words[ent] = packed;
    }
    return true;
}

/// Kept out of line on purpose: the loops above vectorize under this file's AVX-512 flags, and none of that may
/// end up folded into the start-up initializer, which every CPU executes.
LAM_OUTLINE bool pk_build() {
    uint16_t pk3x[256], pk3s[512];
    uint8_t unused_lut[64];
    if (!pk_encode(iq3xxs_grid, 256, 4, 4, pk3x, pk3x_val)) return false;
    if (!pk_encode(iq2s_grid, 1024, 8, 2, pk2_word, pk2_val)) return false;
    if (!pk_encode(iq3s_grid, 512, 4, 4, pk3s, unused_lut)) return false;
    for (int ent = 0; ent < 256; ++ent) {
        pk3x_lo[ent] = (uint8_t) pk3x[ent];
        pk3x_hi[ent] = (uint8_t) (pk3x[ent] >> 8);
    }
    // IQ3_S is special: its byte values are already 4-bit, so the value itself serves as the code and the
    // vpshufb after the lookup drops out.  pk_encode's own packing of this grid is only the range check.
    for (int ent = 0; ent < 512; ++ent) {
        uint16_t packed = 0;
        for (int nib = 0; nib < 4; ++nib) {
            const uint32_t val = (iq3s_grid[ent] >> (8 * nib)) & 0xff;
            if (val > 15) return false;
            packed = (uint16_t) (packed | (val << (4 * nib)));
        }
        pk3s_lo[ent] = (uint8_t) packed;
        pk3s_hi[ent] = (uint8_t) (packed >> 8);
    }
    return true;
}

/// A switch of this file: unset or 0 is off, any other number on.  Read where it is first asked for, not by a
/// start-up initializer - this file is compiled for AVX-512 and nothing in it may run before main().
STRATA_AVX512_SAFE_INIT
bool switch_set(const char* name) {
    const char* const raw = std::getenv(name);
    return raw != nullptr && std::atoi(raw) != 0;
}

/// Order matters: the environment switch first, then the CPU (cpu_avx512_ok covers F/BW/VL/VNNI/VBMI, the OS
/// having enabled the zmm state and the ISA cap) and only then the tables, which need AVX-512 to build.  The tables
/// are built at the first call (an expert row's dispatch), once per process.
STRATA_AVX512_SAFE_INIT
bool pk_on() {
    static const bool tables_ready =
        switch_set("STRATA_IQ_REGGRID") && kernels::cpu::cpu_avx512_ok() && pk_isa_ok() && pk_build();
    return tables_ready;
}

#define PK_W(k) _mm512_permutex2var_epi16(_mm512_load_si512(tab + 2 * (k)), want, _mm512_load_si512(tab + 2 * (k) + 1))
/// 32 word indices into a 512-entry word table: four vpermt2w pairs and a blend tree on index bits 6, 7 and 8
LAM_INLINE __m512i pk_word512(__m512i want, const uint16_t* from) {
    const __m512i* tab = (const __m512i*) from;
    const __mmask32 s6 = _mm512_test_epi16_mask(want, _mm512_set1_epi16(64));
    const __mmask32 s7 = _mm512_test_epi16_mask(want, _mm512_set1_epi16(128));
    const __mmask32 s8 = _mm512_test_epi16_mask(want, _mm512_set1_epi16(256));
    const __m512i q0 = _mm512_mask_blend_epi16(s6, PK_W(0), PK_W(1));
    const __m512i q1 = _mm512_mask_blend_epi16(s6, PK_W(2), PK_W(3));
    const __m512i q2 = _mm512_mask_blend_epi16(s6, PK_W(4), PK_W(5));
    const __m512i q3 = _mm512_mask_blend_epi16(s6, PK_W(6), PK_W(7));
    const __m512i h0 = _mm512_mask_blend_epi16(s7, q0, q1);
    const __m512i h1 = _mm512_mask_blend_epi16(s7, q2, q3);
    return _mm512_mask_blend_epi16(s8, h0, h1);
}
/// the same for IQ2_S's 1024 entries: two halves and one more blend on index bit 9
LAM_INLINE __m512i pk_word1024(__m512i want, const uint16_t* from) {
    const __m512i first = pk_word512(want, from);
    const __m512i second = pk_word512(want, from + 512);
    return _mm512_mask_blend_epi16(_mm512_test_epi16_mask(want, _mm512_set1_epi16(512)), first, second);
}
#undef PK_W

// 64 byte indices to 64 table bytes.  vpermt2b reads index bits 0-6 (bit 6 selecting the second table of a
// pair), so bit 7 and - for a 512-entry grid - the separately supplied bit 8 pick which pair answered.
#define PK_B(k) _mm512_permutex2var_epi8(_mm512_load_si512(tab + 2 * (k)), want, _mm512_load_si512(tab + 2 * (k) + 1))
LAM_INLINE __m512i pk_byte256(__m512i want, __mmask64 s7, const uint8_t* from) {
    const __m512i* tab = (const __m512i*) from;
    return _mm512_mask_blend_epi8(s7, PK_B(0), PK_B(1));
}
LAM_INLINE __m512i pk_byte512(__m512i want, __mmask64 s7, __mmask64 s8, const uint8_t* from) {
    const __m512i* tab = (const __m512i*) from;
    const __m512i q0 = _mm512_mask_blend_epi8(s7, PK_B(0), PK_B(1));
    const __m512i q1 = _mm512_mask_blend_epi8(s7, PK_B(2), PK_B(3));
    return _mm512_mask_blend_epi8(s8, q0, q1);
}
#undef PK_B

// The STRATA_PK_PERM lookups: the same answers without the blend tree.  A table pair overwrites only the
// bytes its upper index bits point at (vpermi2b under a merge mask, the index register as the destination), so
// the register turns from indices into answers one pair at a time and no table is copied to be permuted into.
#define PK_M(k, mine) \
    _mm512_mask2_permutex2var_epi8(_mm512_load_si512(tab + 2 * (k)), got, (mine), _mm512_load_si512(tab + 2 * (k) + 1))
LAM_INLINE __m512i pk_byte256_merge(__m512i want, __mmask64 s7, const uint8_t* from) {
    const __m512i* tab = (const __m512i*) from;
    __m512i got = want;
    got = PK_M(0, _knot_mask64(s7));
    got = PK_M(1, s7);
    return got;
}
LAM_INLINE __m512i pk_byte512_merge(__m512i want, __mmask64 s7, __mmask64 s8, const uint8_t* from) {
    const __m512i* tab = (const __m512i*) from;
    __m512i got = want;
    got = PK_M(0, _knot_mask64(_kor_mask64(s7, s8)));
    got = PK_M(1, _kandn_mask64(s8, s7));
    got = PK_M(2, _kandn_mask64(s7, s8));
    got = PK_M(3, _kand_mask64(s7, s8));
    return got;
}
#undef PK_M

/// Shuffle controls the compiler folds into the binary (constexpr), never filled at start-up - see the note at
/// the top of the file about what runs before dispatch.
struct PkCtl {
    uint8_t pairs[4][64];   // vpermt2b: chunk j's two code bytes per qword, lo from the first table, hi the second
    uint8_t by4[64];        // vpmultishiftqb: eight 4-bit codes out of a qword
    uint8_t by2[64];        // the same for 2-bit codes
    uint8_t by7[32];        // four 7-bit sign indices out of each 32-bit half
    constexpr PkCtl() : pairs{}, by4{}, by2{}, by7{} {
        for (int chunk = 0; chunk < 4; ++chunk)
            for (int at = 0; at < 64; ++at) {
                const int qword = at / 8, slot = at % 8;
                pairs[chunk][at] =
                    (uint8_t) (slot < 4 ? (16 * chunk + 2 * qword + (slot >> 1)) | ((slot & 1) << 6) : 0);
            }
        for (int at = 0; at < 64; ++at) {
            by4[at] = (uint8_t) (4 * (at % 8));
            by2[at] = (uint8_t) (2 * (at % 8));
        }
        for (int at = 0; at < 32; ++at)
            by7[at] = (uint8_t) (at % 8 < 4 ? 7 * (at % 8) : 32 + 7 * (at % 8 - 4));
    }
};
alignas(64) constexpr PkCtl pk_ctl;   // the members land on 64-byte boundaries (offsets 256, 320, 384)

/// chunk j of a block out of its 64 low and 64 high code bytes: a qword gets (lo, hi) of two entries, then
/// vpmultishiftqb lays their eight 4-bit codes out one to a byte
LAM_INLINE __m512i pk_nibbles(__m512i lo, __m512i hi, int j) {
    const __m512i paired = _mm512_permutex2var_epi8(lo, _mm512_load_si512(pk_ctl.pairs[j]), hi);
    return _mm512_and_si512(_mm512_multishift_epi64_epi8(_mm512_load_si512(pk_ctl.by4), paired),
                            _mm512_set1_epi8(0x0f));
}
/// eight words of eight 2-bit codes to 64 code bytes
LAM_INLINE __m512i pk_duets(__m128i eight) {
    return _mm512_and_si512(
        _mm512_multishift_epi64_epi8(_mm512_load_si512(pk_ctl.by2), _mm512_cvtepu16_epi64(eight)),
        _mm512_set1_epi8(3));
}

// a chunk whose two halves carry one scale each: word lanes 0-15 take scale 2j, lanes 16-31 take 2j + 1
alignas(64) const uint16_t pk_scale_half[4][32] = {
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
     1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
    {2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
     3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3},
    {4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
     5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5},
    {6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
     7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7},
};
// IQ2_S has four scales to a chunk: word lanes 0-7 take 4j, 8-15 take 4j + 1, 16-23 4j + 2, 24-31 4j + 3
alignas(64) const uint16_t pk_scale_quarter[4][32] = {
    {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
     2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3},
    {4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5,
     6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7},
    {8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9,
     10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11},
    {12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13,
     14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15},
};
// IQ2_S index bits 8 and 9: which qh byte feeds group g, and how far to rotate it down
alignas(32) const uint8_t pk_qh_pick[32] = {
    0, 0, 0, 0,
    1, 1, 1, 1,
    2, 2, 2, 2,
    3, 3, 3, 3,
    4, 4, 4, 4,
    5, 5, 5, 5,
    6, 6, 6, 6,
    7, 7, 7, 7,
};
alignas(64) const uint16_t pk_qh_rot[32] = {
    0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6,
    0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6,
};

/// 2 * nibble + 1 as 16 words: byte i's low nibble lands at word 2i, its high nibble at word 2i + 1
LAM_INLINE __m256i odd_nibbles(__m128i bytes) {
    const __m128i keep = _mm_set1_epi8(0x0f);
    const __m128i lo = _mm_and_si128(bytes, keep);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), keep);
    const __m256i wide = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(lo, hi));
    return _mm256_or_si256(_mm256_add_epi16(wide, wide), _mm256_set1_epi16(1));
}

/// odd_nibbles left as 16 bytes (a scale is at most 31): byte i's low nibble at byte 2i, its high one at 2i + 1
LAM_INLINE __m128i odd_nibble_bytes(__m128i bytes) {
    const __m128i keep = _mm_set1_epi8(0x0f);
    const __m128i both = _mm_unpacklo_epi8(_mm_and_si128(bytes, keep), _mm_and_si128(_mm_srli_epi16(bytes, 4), keep));
    return _mm_or_si128(_mm_add_epi8(both, both), _mm_set1_epi8(1));
}

/// pk_scale_half done inside each 128-bit lane: vpshufb controls that give word lanes 0-15 of chunk j scale 2j and
/// lanes 16-31 scale 2j + 1, zero-extended.  `bytes` reads the scales as bytes 0..7, `words` as the low bytes of
/// words 0..7.
struct PkHalfPick {
    uint8_t bytes[4][64];
    uint8_t words[4][64];
    constexpr PkHalfPick() : bytes{}, words{} {
        for (int chunk = 0; chunk < 4; ++chunk)
            for (int at = 0; at < 64; ++at) {
                const int scale = 2 * chunk + at / 32;
                bytes[chunk][at] = (uint8_t) (at % 2 ? 0x80 : scale);
                words[chunk][at] = (uint8_t) (at % 2 ? 0x80 : 2 * scale);
            }
    }
};
alignas(64) constexpr PkHalfPick pk_half_pick;

/// per-format block geometry and decode; `post` is the constant the format's dot multiplies in at the very end
template <int FMT> struct PkFmt;

template <> struct PkFmt<21> {   // IQ3_S: d | qs[64] | qh[8] | signs[32] | scales[4]
    static constexpr int stride = 110;
    static constexpr float post = 1.0f;
    template <bool MERGE = false>
    static LAM_INLINE void unpack(const uint8_t* blk, __m512i* grid, __mmask64* sign, __m512i* sc) {
        const __m512i want = _mm512_loadu_si512((const void*) (blk + 2));
        const __mmask64 s7 = _mm512_movepi8_mask(want);
        const __mmask64 s8 = _cvtu64_mask64(ld<uint64_t>(blk + 66));
        const __m512i lo = MERGE ? pk_byte512_merge(want, s7, s8, pk3s_lo) : pk_byte512(want, s7, s8, pk3s_lo);
        const __m512i hi = MERGE ? pk_byte512_merge(want, s7, s8, pk3s_hi) : pk_byte512(want, s7, s8, pk3s_hi);
        grid[0] = pk_nibbles(lo, hi, 0);
        grid[1] = pk_nibbles(lo, hi, 1);
        grid[2] = pk_nibbles(lo, hi, 2);
        grid[3] = pk_nibbles(lo, hi, 3);
        sign[0] = _cvtu64_mask64(ld<uint64_t>(blk + 74));
        sign[1] = _cvtu64_mask64(ld<uint64_t>(blk + 82));
        sign[2] = _cvtu64_mask64(ld<uint64_t>(blk + 90));
        sign[3] = _cvtu64_mask64(ld<uint64_t>(blk + 98));
        if constexpr (MERGE) {
            const __m512i all = _mm512_broadcast_i32x4(
                odd_nibble_bytes(_mm_cvtsi32_si128((int) ld<uint32_t>(blk + 106))));
            for (int j = 0; j < 4; ++j) sc[j] = _mm512_shuffle_epi8(all, _mm512_load_si512(pk_half_pick.bytes[j]));
            return;
        }
        const __m512i all = _mm512_broadcast_i64x4(
            odd_nibbles(_mm_cvtsi32_si128((int) ld<uint32_t>(blk + 106))));
        sc[0] = _mm512_permutexvar_epi16(_mm512_load_si512(pk_scale_half[0]), all);
        sc[1] = _mm512_permutexvar_epi16(_mm512_load_si512(pk_scale_half[1]), all);
        sc[2] = _mm512_permutexvar_epi16(_mm512_load_si512(pk_scale_half[2]), all);
        sc[3] = _mm512_permutexvar_epi16(_mm512_load_si512(pk_scale_half[3]), all);
    }
};

template <> struct PkFmt<18> {   // IQ3_XXS: d | qs[64] grid bytes | 8 x u32 (four 7-bit sign ids + a 4-bit scale)
    static constexpr int stride = 98;
    static constexpr float post = 0.25f;
    template <bool MERGE = false>
    static LAM_INLINE void unpack(const uint8_t* blk, __m512i* grid, __mmask64* sign, __m512i* sc) {
        const __m512i want = _mm512_loadu_si512((const void*) (blk + 2));
        const __mmask64 s7 = _mm512_movepi8_mask(want);
        const __m512i lo = MERGE ? pk_byte256_merge(want, s7, pk3x_lo) : pk_byte256(want, s7, pk3x_lo);
        const __m512i hi = MERGE ? pk_byte256_merge(want, s7, pk3x_hi) : pk_byte256(want, s7, pk3x_hi);
        const __m512i vals = _mm512_load_si512(pk3x_val);
        grid[0] = _mm512_shuffle_epi8(vals, pk_nibbles(lo, hi, 0));
        grid[1] = _mm512_shuffle_epi8(vals, pk_nibbles(lo, hi, 1));
        grid[2] = _mm512_shuffle_epi8(vals, pk_nibbles(lo, hi, 2));
        grid[3] = _mm512_shuffle_epi8(vals, pk_nibbles(lo, hi, 3));
        // the sign mask of a group is its keven_signs index with the parity in bit 7, which is a byte popcount
        const __m256i head = _mm256_loadu_si256((const __m256i*) (blk + 66));
        const __m256i ids = _mm256_and_si256(
            _mm256_multishift_epi64_epi8(_mm256_load_si256((const __m256i*) pk_ctl.by7), head),
            _mm256_set1_epi8(0x7f));
        const __m256i full = _mm256_or_si256(
            ids, _mm256_and_si256(_mm256_slli_epi16(_mm256_popcnt_epi8(ids), 7), _mm256_set1_epi8((char) 0x80)));
        sign[0] = _cvtu64_mask64((uint64_t) _mm256_extract_epi64(full, 0));
        sign[1] = _cvtu64_mask64((uint64_t) _mm256_extract_epi64(full, 1));
        sign[2] = _cvtu64_mask64((uint64_t) _mm256_extract_epi64(full, 2));
        sign[3] = _cvtu64_mask64((uint64_t) _mm256_extract_epi64(full, 3));
        const __m256i top = _mm256_srli_epi32(head, 28);
        const __m128i odd = _mm256_cvtepi32_epi16(
            _mm256_or_si256(_mm256_add_epi32(top, top), _mm256_set1_epi32(1)));
        const __m512i all = _mm512_broadcast_i32x4(odd);
        if constexpr (MERGE) {
            for (int j = 0; j < 4; ++j) sc[j] = _mm512_shuffle_epi8(all, _mm512_load_si512(pk_half_pick.words[j]));
            return;
        }
        sc[0] = _mm512_permutexvar_epi16(_mm512_load_si512(pk_scale_half[0]), all);
        sc[1] = _mm512_permutexvar_epi16(_mm512_load_si512(pk_scale_half[1]), all);
        sc[2] = _mm512_permutexvar_epi16(_mm512_load_si512(pk_scale_half[2]), all);
        sc[3] = _mm512_permutexvar_epi16(_mm512_load_si512(pk_scale_half[3]), all);
    }
};

template <> struct PkFmt<22> {   // IQ2_S: d | qs[64] = 32 grid bytes + 32 sign bytes | qh[8] | scales[8]
    static constexpr int stride = 82;
    static constexpr float post = 0.125f;
    static LAM_INLINE void unpack(const uint8_t* blk, __m512i* grid, __mmask64* sign, __m512i* sc) {
        // a 10-bit index: the grid byte plus bits 2(i%4) and 2(i%4)+1 of qh[i/4]
        const __m256i spread = _mm256_shuffle_epi8(
            _mm256_broadcastq_epi64(_mm_loadl_epi64((const __m128i*) (blk + 66))),
            _mm256_load_si256((const __m256i*) pk_qh_pick));
        const __m512i top = _mm512_and_si512(
            _mm512_srlv_epi16(_mm512_cvtepu8_epi16(spread), _mm512_load_si512(pk_qh_rot)), _mm512_set1_epi16(3));
        const __m512i want = _mm512_or_si512(
            _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*) (blk + 2))), _mm512_slli_epi16(top, 8));
        const __m512i words = pk_word1024(want, pk2_word);
        const __m512i vals = _mm512_load_si512(pk2_val);
        grid[0] = _mm512_shuffle_epi8(vals, pk_duets(_mm512_castsi512_si128(words)));
        grid[1] = _mm512_shuffle_epi8(vals, pk_duets(_mm512_extracti32x4_epi32(words, 1)));
        grid[2] = _mm512_shuffle_epi8(vals, pk_duets(_mm512_extracti32x4_epi32(words, 2)));
        grid[3] = _mm512_shuffle_epi8(vals, pk_duets(_mm512_extracti32x4_epi32(words, 3)));
        sign[0] = _cvtu64_mask64(ld<uint64_t>(blk + 34));
        sign[1] = _cvtu64_mask64(ld<uint64_t>(blk + 42));
        sign[2] = _cvtu64_mask64(ld<uint64_t>(blk + 50));
        sign[3] = _cvtu64_mask64(ld<uint64_t>(blk + 58));
        const __m512i all = _mm512_broadcast_i64x4(
            odd_nibbles(_mm_loadl_epi64((const __m128i*) (blk + 74))));
        sc[0] = _mm512_permutexvar_epi16(_mm512_load_si512(pk_scale_quarter[0]), all);
        sc[1] = _mm512_permutexvar_epi16(_mm512_load_si512(pk_scale_quarter[1]), all);
        sc[2] = _mm512_permutexvar_epi16(_mm512_load_si512(pk_scale_quarter[2]), all);
        sc[3] = _mm512_permutexvar_epi16(_mm512_load_si512(pk_scale_quarter[3]), all);
    }
};

/// STRATA_PK_PERM's IQ3_XXS and IQ3_S: a format code with this bit set decodes through the merge-masked
/// lookups and the in-lane scale shuffle.  The block bytes, the integer lanes and every float step are the plain
/// format's, so pk_row / pk_row_1t over either code give the same bits.
constexpr int pk_merge = 0x100;
template <int FMT> struct PkMerged : PkFmt<FMT> {
    static LAM_INLINE void unpack(const uint8_t* blk, __m512i* grid, __mmask64* sign, __m512i* sc) {
        PkFmt<FMT>::template unpack<true>(blk, grid, sign, sc);
    }
};
template <> struct PkFmt<18 | pk_merge> : PkMerged<18> {};
template <> struct PkFmt<21 | pk_merge> : PkMerged<21> {};

/// one block decoded once and dotted against NTOK tokens: four vpdpwssd a token, folded in pairs.  Integers, so
/// the pairing is free.
template <int FMT, int NTOK>
LAM_INLINE void pk_block(const uint8_t* blk, const block_q8_K* const* y, int i, __m512i* lanes) {
    __m512i grid[4], sc[4];
    __mmask64 sign[4];
    PkFmt<FMT>::unpack(blk, grid, sign, sc);
    const __m512i nul = _mm512_setzero_si512();
    for (int t = 0; t < NTOK; ++t) {
        const int8_t* qa = y[t][i].qs;
        const __m512i y0 = _mm512_loadu_si512((const void*) qa);
        const __m512i y1 = _mm512_loadu_si512((const void*) (qa + 64));
        const __m512i y2 = _mm512_loadu_si512((const void*) (qa + 128));
        const __m512i y3 = _mm512_loadu_si512((const void*) (qa + 192));
        __m512i even = _mm512_dpwssd_epi32(
            nul, _mm512_maddubs_epi16(grid[0], _mm512_mask_sub_epi8(y0, sign[0], nul, y0)), sc[0]);
        __m512i odd = _mm512_dpwssd_epi32(
            nul, _mm512_maddubs_epi16(grid[1], _mm512_mask_sub_epi8(y1, sign[1], nul, y1)), sc[1]);
        even = _mm512_dpwssd_epi32(
            even, _mm512_maddubs_epi16(grid[2], _mm512_mask_sub_epi8(y2, sign[2], nul, y2)), sc[2]);
        odd = _mm512_dpwssd_epi32(
            odd, _mm512_maddubs_epi16(grid[3], _mm512_mask_sub_epi8(y3, sign[3], nul, y3)), sc[3]);
        lanes[t] = _mm512_add_epi32(even, odd);
    }
}

/// several tokens: row_dot<FMT, NTOK>'s sums - 16 float lanes reduced with _mm512_reduce_add_ps
template <int FMT, int NTOK>
inline void pk_row(const uint8_t* wrow, int nblk, const block_q8_K* const* y, float* res) {
    __m512 acc[NTOK];
    for (int t = 0; t < NTOK; ++t) acc[t] = _mm512_setzero_ps();
    for (int i = 0; i < nblk; ++i) {
        const uint8_t* blk = wrow + (size_t) i * PkFmt<FMT>::stride;
        pf_block(blk);
        __m512i lanes[NTOK];
        pk_block<FMT, NTOK>(blk, y, i, lanes);
        const float dw = fp16(ld<uint16_t>(blk)) * PkFmt<FMT>::post;
        for (int t = 0; t < NTOK; ++t)
            acc[t] = _mm512_fmadd_ps(_mm512_set1_ps(dw * y[t][i].d), _mm512_cvtepi32_ps(lanes[t]), acc[t]);
    }
    for (int t = 0; t < NTOK; ++t) res[t] = _mm512_reduce_add_ps(acc[t]);
}

/// one token, in ggml-cpu's order: row_dot_x<FMT, 1>'s sums, so eight float lanes and hsum_ps8 at the end
template <int FMT>
inline float pk_row_1t(const uint8_t* wrow, int nblk, const block_q8_K* y) {
    __m256 acc8 = _mm256_setzero_ps();
    const block_q8_K* one[1] = {y};
    for (int i = 0; i < nblk; ++i) {
        const uint8_t* blk = wrow + (size_t) i * PkFmt<FMT>::stride;
        pf_block(blk);
        __m512i lanes[1];
        pk_block<FMT, 1>(blk, one, i, lanes);
        const float dw = fp16(ld<uint16_t>(blk));
        const __m256i eight = _mm256_add_epi32(_mm512_castsi512_si256(lanes[0]),
                                               _mm512_extracti64x4_epi64(lanes[0], 1));
        acc8 = _mm256_fmadd_ps(_mm256_set1_ps(dw * y[i].d), _mm256_cvtepi32_ps(eight), acc8);
    }
    return PkFmt<FMT>::post * hsum_ps8(acc8);
}

template <int FMT, int NTOK>
void pk_gu(const uint8_t* blob, size_t row_stride, size_t up_at, int n_embd, const void* const* act,
           float* const* out, int beg, int end) {
    const block_q8_K* y[NTOK];
    for (int t = 0; t < NTOK; ++t) y[t] = (const block_q8_K*) act[t];
    const int nblk = n_embd / QK_K;
    float gate[NTOK], up[NTOK];
    for (int r = beg; r < end; ++r) {
        const uint8_t* at = blob + (size_t) r * row_stride;
        pk_row<FMT, NTOK>(at, nblk, y, gate);
        pk_row<FMT, NTOK>(at + up_at, nblk, y, up);
        for (int t = 0; t < NTOK; ++t) out[t][r] = swiglu(gate[t], up[t]);
    }
}

/// A token's sums do not depend on which group it was computed in, so the batch size is free; four at a time is
/// what the register file holds without spilling the accumulators.
template <int FMT>
void pk_gu_batch(int nt, const uint8_t* blob, size_t row_stride, size_t up_at, int n_embd, const void* const* act,
                 float* const* out, int beg, int end) {
    for (int first = 0; first < nt; first += 4) {
        const int left = nt - first;
        switch (left < 4 ? left : 4) {
            case 1: pk_gu<FMT, 1>(blob, row_stride, up_at, n_embd, act + first, out + first, beg, end); break;
            case 2: pk_gu<FMT, 2>(blob, row_stride, up_at, n_embd, act + first, out + first, beg, end); break;
            case 3: pk_gu<FMT, 3>(blob, row_stride, up_at, n_embd, act + first, out + first, beg, end); break;
            default: pk_gu<FMT, 4>(blob, row_stride, up_at, n_embd, act + first, out + first, beg, end); break;
        }
    }
}

}  // namespace

bool iq512_fast_on() noexcept {
    return pk_on();
}

bool iq512_fast_gu_rows_1t(int type, const uint8_t* blob, size_t row_stride, size_t up_at, int n_embd,
                           const void* act, float* out, int beg, int end) {
    if (!pk_on() || (type != 18 && type != 21 && type != 22)) return false;
    const auto* y = static_cast<const block_q8_K*>(act);
    const int nblk = n_embd / QK_K;
    for (int r = beg; r < end; ++r) {
        const uint8_t* at = blob + (size_t) r * row_stride;
        float gate, up;
        switch (type) {
            case 18:
                gate = pk_row_1t<18>(at, nblk, y);
                up = pk_row_1t<18>(at + up_at, nblk, y);
                break;
            case 21:
                gate = pk_row_1t<21>(at, nblk, y);
                up = pk_row_1t<21>(at + up_at, nblk, y);
                break;
            default:
                gate = pk_row_1t<22>(at, nblk, y);
                up = pk_row_1t<22>(at + up_at, nblk, y);
                break;
        }
        out[r] = swiglu(gate, up);
    }
    return true;
}

namespace {

// ======================= IQ2_S gate/up rows, one token =======================
//
// ggml-cpu's IQ2_S dot walks an 8 KB grid with one scalar load per eight weights, which a single core drains at
// roughly 6 GB/s.  Every byte in that grid is 0x08, 0x19 or 0x2b, so an entry is eight 2-bit codes - two 1 KB
// byte planes hold the lot, and one vpermt2b sweep answers 64 lookups at a time, which is a gate row's and an up
// row's 32 groups of the same superblock.  vpmultishiftqb and vpshufb expand the codes back to bytes.
//
// From the expanded weights on it is ggml's arithmetic unchanged: the same eight int32 lanes a superblock (exact
// integer sums), fma(d, lane, acc) in superblock order, hsum_float_8, times 0.125.

#define LAM_F16_EXACT(h) _cvtsh_ss((unsigned short) (h))   // F16C, exact

STRATA_AVX512_SAFE_INIT
bool s2_isa_ok() noexcept {
    static const bool isa = [] {
        const Leaf7 id = cpuid7();
        // AVX512F, AVX512BW, AVX512VL, AVX512_VBMI
        return has(id.ebx, 16) && has(id.ebx, 30) && has(id.ebx, 31) && has(id.ecx, 1);
    }();
    return isa;
}

/// the grid as 2-bit codes: `lo[e]` carries bytes 0-3 of entry e, `hi[e]` bytes 4-7
struct S2Codes {
    alignas(64) uint8_t low[1024];    // the codes of bytes 0-3 of an entry
    alignas(64) uint8_t high[1024];   // the codes of bytes 4-7
    bool ok = false;
};

const S2Codes& s2_codes() {
    static const S2Codes built = [] {
        S2Codes made;
        made.ok = true;
        for (int ent = 0; ent < 1024; ++ent) {
            const uint64_t entry = iq2s_grid[ent];
            uint8_t packed_lo = 0, packed_hi = 0;
            for (int at = 0; at < 8; ++at) {
                const uint8_t byte = (uint8_t) (entry >> (8 * at));
                const int code = byte == 0x08 ? 0 : byte == 0x19 ? 1 : byte == 0x2b ? 2 : -1;
                if (code < 0) made.ok = false;
                if (at < 4) packed_lo = (uint8_t) (packed_lo | ((code & 3) << (2 * at)));
                else packed_hi = (uint8_t) (packed_hi | ((code & 3) << (2 * (at - 4))));
            }
            made.low[ent] = packed_lo;
            made.high[ent] = packed_hi;
        }
        return made;
    }();
    return built;
}

// How a superblock pair's 64 lookups are laid out (gate g, up u; 128-bit lane j = 0..3, byte k = 0..15 of it):
//   k < 8   gate entry 2j + (k >> 2) + 8 (k & 3)
//   k >= 8  up entry   2j + ((k - 8) >> 2) + 8 ((k - 8) & 3)
// With that order a vpunpcklbw / vpunpckhbw of the two looked-up code planes leaves, per row, the 16-bit entry of
// group q + 8w at word w of qword q - and then vpmultishiftqb can read chunk p's 64 codes straight out of word p
// of every qword, with no gather anywhere.  Compiler constants (constexpr); nothing here is filled at start-up.
struct S2Ctl {
    uint8_t perm[64];       // vpermt2b over the pair's grid bytes (table 1 = gate qs, table 2 = up qs)
    uint8_t qh_rot[64];     // vpmultishiftqb over the (qh_g, qh_u) qwords: group e's two qh bits to bits 1-2
    uint8_t code_shift[4][64];   // vpmultishiftqb: chunk p sits in word p of each qword, code j at bit 16p + 2j
    uint8_t scale_pick[4][64];   // vpshufb over the 16 scale bytes: chunk p's 32 int16 scale lanes
    constexpr S2Ctl() : perm{}, qh_rot{}, code_shift{}, scale_pick{} {
        for (int at = 0; at < 64; ++at) {
            const int lane = at >> 4, byte = at & 15, half = byte & 7;
            const int entry = 2 * lane + (half >> 2) + 8 * (half & 3);
            perm[at] = (uint8_t) ((byte < 8 ? 0 : 64) + entry);
            qh_rot[at] = (uint8_t) ((2 * entry - 1) & 63);
        }
        for (int chunk = 0; chunk < 4; ++chunk)
            for (int at = 0; at < 64; ++at) {
                code_shift[chunk][at] = (uint8_t) (16 * chunk + 2 * (at & 7));
                // word lanes 8j..8j+7 take scale 4*chunk + j; 0x80 zeroes the odd byte of each word
                scale_pick[chunk][at] = (uint8_t) ((at & 1) ? 0x80 : 4 * chunk + (at >> 4));
            }
    }
};
alignas(64) constexpr S2Ctl s2_ctl;

/// the 16 scales (2 * nibble + 1) of a superblock as bytes 0..15 of every 128-bit lane, ready for vpshufb
inline __m512i s2_scale_bytes(const block_iq2_s& x) {
    uint64_t packed;
    std::memcpy(&packed, x.scales, 8);
    const __m128i raw = _mm_cvtsi64_si128((long long) packed);
    const __m128i low = _mm_and_si128(raw, _mm_set1_epi8(0xf));
    const __m128i high = _mm_and_si128(_mm_srli_epi16(raw, 4), _mm_set1_epi8(0xf));
    const __m128i nibbles = _mm_unpacklo_epi8(low, high);
    return _mm512_broadcast_i32x4(_mm_or_si128(_mm_add_epi8(nibbles, nibbles), _mm_set1_epi8(1)));
}

/// gate . act and up . act of one row pair, in ggml's order
inline void s2_pair_dot(const uint8_t* grow, const uint8_t* urow, int nblk, const block_q8_K* y, float& gate,
                        float& up) {
    const S2Codes& codes = s2_codes();
    alignas(64) static const uint8_t value_b[16] = {0x08, 0x19, 0x2b, 0, 0, 0, 0, 0,
                                                    0,    0,    0,    0, 0, 0, 0, 0};
    const __m512i mask2 = _mm512_set1_epi8(3);
    const __m512i values = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i*) value_b));
    const auto* xg = (const block_iq2_s*) grow;
    const auto* xu = (const block_iq2_s*) urow;
    __m256 acc_g = _mm256_setzero_ps(), acc_u = _mm256_setzero_ps();
    // The eight 128-byte slices of the code planes are loaded once a batch of superblocks and every row of the
    // batch is passed over them, which is 128 lookups a slice visit.  The pair's grid bytes go through one
    // vpermt2b (bit 7 survives - vpermt2b only reads bits 0-6) and the slice number, ggml's index bits 7-9,
    // comes out of a vpmultishiftqb over the qh qwords combined with that leftover bit 7.
    //
    // The register names below are spelled out instead of indexed because with `Ls[j]` / `Hs[j]` GCC 15 parks the
    // batch's two code planes on the stack and reads them back through a runtime `j` - four 64-byte stores and
    // two indexed loads a batch.
    const __m512i mask6 = _mm512_set1_epi8(6), mask1 = _mm512_set1_epi8(1);
// the pair's 64 grid bytes in S2Ctl's layout (into v_) and their slice selector (into sl_)
#define S2_INDEX(i_, v_, sl_)                                                                           \
    {                                                                                                   \
        const int at = (i_);                                                                            \
        v_ = _mm512_permutex2var_epi8(_mm512_loadu_si512((const void*) xg[at].qs),                       \
                                      _mm512_load_si512(s2_ctl.perm),                                    \
                                      _mm512_loadu_si512((const void*) xu[at].qs));                      \
        const __m128i both = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*) xg[at].qh),             \
                                                _mm_loadl_epi64((const __m128i*) xu[at].qh));            \
        const __m512i rot = _mm512_multishift_epi64_epi8(_mm512_load_si512(s2_ctl.qh_rot),               \
                                                         _mm512_broadcast_i32x4(both));                  \
        /* slice = (qh bits << 1) | grid bit 7, i.e. (rot & 6) | ((v >> 7) & 1) */                       \
        sl_ = _mm512_ternarylogic_epi32(_mm512_and_si512(rot, mask6), _mm512_srli_epi16(v_, 7), mask1,   \
                                        0xF8);                                                           \
    }
// one superblock's two code planes take whatever slice `want` currently holds
#define S2_SLICE(lo_, hi_, sl_)                                        \
    {                                                                  \
        const __mmask64 pick = _mm512_cmpeq_epi8_mask(sl_, want);      \
        lo_ = _mm512_mask2_permutex2var_epi8(la, lo_, pick, lb);       \
        hi_ = _mm512_mask2_permutex2var_epi8(ha, hi_, pick, hb);       \
    }
// all eight slices, each loaded once and offered to every row of the batch
#define S2_SWEEP(...)                                                              \
    for (int sl = 0; sl < 8; ++sl) {                                               \
        const __m512i la = _mm512_load_si512(codes.low + 128 * sl);                 \
        const __m512i lb = _mm512_load_si512(codes.low + 128 * sl + 64);            \
        const __m512i ha = _mm512_load_si512(codes.high + 128 * sl);                 \
        const __m512i hb = _mm512_load_si512(codes.high + 128 * sl + 64);            \
        const __m512i want = _mm512_set1_epi8((char) sl);                          \
        __VA_ARGS__                                                                \
    }
#define S2_SUM(i_, lo_, hi_)                                                                                   \
    {                                                                                                          \
        const int at = (i_);                                                                                   \
        /* the rows' 16-bit entries: word w of qword q is group q + 8w, gate from the lanes' low halves */      \
        const __m512i eg = _mm512_unpacklo_epi8(lo_, hi_);                                                      \
        const __m512i eu = _mm512_unpackhi_epi8(lo_, hi_);                                                      \
        const float dg = LAM_F16_EXACT(xg[at].d) * y[at].d;                                                     \
        const float du = LAM_F16_EXACT(xu[at].d) * y[at].d;                                                     \
        const __m512i sbg = s2_scale_bytes(xg[at]);                                                             \
        const __m512i sbu = s2_scale_bytes(xu[at]);                                                             \
        const uint8_t* sign_g = xg[at].qs + QK_K / 8;                                                           \
        const uint8_t* sign_u = xu[at].qs + QK_K / 8;                                                           \
        __m512i sum_g = _mm512_setzero_si512();                                                                 \
        __m512i sum_u = _mm512_setzero_si512();                                                                 \
        for (int chunk = 0; chunk < 4; ++chunk) {                                                               \
            const __m512i q8 = _mm512_loadu_si512((const void*) (y[at].qs + 64 * chunk));                       \
            const __m512i sp = _mm512_load_si512(s2_ctl.scale_pick[chunk]); /* in-lane vpshufb, not vpermw */   \
            const __m512i cp = _mm512_load_si512(s2_ctl.code_shift[chunk]);                                     \
            uint64_t bg, bu;                                                                                    \
            std::memcpy(&bg, sign_g + 8 * chunk, 8);                                                            \
            std::memcpy(&bu, sign_u + 8 * chunk, 8);                                                            \
            const __m512i wg =                                                                                  \
                _mm512_shuffle_epi8(values, _mm512_and_si512(_mm512_multishift_epi64_epi8(cp, eg), mask2));      \
            const __m512i wu =                                                                                  \
                _mm512_shuffle_epi8(values, _mm512_and_si512(_mm512_multishift_epi64_epi8(cp, eu), mask2));      \
            const __m512i pg = _mm512_maddubs_epi16(                                                            \
                wg, _mm512_mask_sub_epi8(q8, (__mmask64) bg, _mm512_setzero_si512(), q8));                      \
            const __m512i pu = _mm512_maddubs_epi16(                                                            \
                wu, _mm512_mask_sub_epi8(q8, (__mmask64) bu, _mm512_setzero_si512(), q8));                      \
            /* vpdpwssd folds ggml's vpmaddwd and the following add into one; the int32 lanes are the same,    \
               and nothing saturates: |pg| <= 11008, a scale is at most 31, four chunks */                      \
            sum_g = _mm512_dpwssd_epi32(sum_g, pg, _mm512_shuffle_epi8(sbg, sp));                               \
            sum_u = _mm512_dpwssd_epi32(sum_u, pu, _mm512_shuffle_epi8(sbu, sp));                               \
        }                                                                                                       \
        acc_g = _mm256_fmadd_ps(_mm256_set1_ps(dg),                                                             \
                                _mm256_cvtepi32_ps(_mm256_add_epi32(_mm512_castsi512_si256(sum_g),              \
                                                                    _mm512_extracti64x4_epi64(sum_g, 1))),      \
                                acc_g);                                                                         \
        acc_u = _mm256_fmadd_ps(_mm256_set1_ps(du),                                                             \
                                _mm256_cvtepi32_ps(_mm256_add_epi32(_mm512_castsi512_si256(sum_u),              \
                                                                    _mm512_extracti64x4_epi64(sum_u, 1))),      \
                                acc_u);                                                                         \
    }
    int i = 0;
    for (; i + 2 <= nblk; i += 2) {
        __m512i v0, sl0, v1, sl1;
        S2_INDEX(i, v0, sl0)
        S2_INDEX(i + 1, v1, sl1)
        __m512i lo0 = v0, hi0 = v0, lo1 = v1, hi1 = v1;
        S2_SWEEP(S2_SLICE(lo0, hi0, sl0) S2_SLICE(lo1, hi1, sl1))
        S2_SUM(i, lo0, hi0)
        S2_SUM(i + 1, lo1, hi1)
    }
    for (; i < nblk; ++i) {
        __m512i v0, sl0;
        S2_INDEX(i, v0, sl0)
        __m512i lo0 = v0, hi0 = v0;
        S2_SWEEP(S2_SLICE(lo0, hi0, sl0))
        S2_SUM(i, lo0, hi0)
    }
#undef S2_SUM
    gate = 0.125f * hsum_ps8(acc_g);
    up = 0.125f * hsum_ps8(acc_u);
}

/// STRATA_IQ2S_PLANES: a gate/up row pair for NTOK tokens, decoded by the code-plane lookup above and summed
/// the way pk_row<22, NTOK> sums it - sixteen float lanes a token, fma(d_w * post * d_y, lanes, acc) block after
/// block, _mm512_reduce_add_ps at the end.  The sixteen int32 lanes are pk_block's: chunk j's weights, its scale
/// word lanes and its sign qword land where pk_block puts them, and integer sums are free to be chained here where
/// pk_block folds them in pairs.
template <int NTOK>
inline void s2_pair_rows(const uint8_t* grow, const uint8_t* urow, int nblk, const block_q8_K* const* y,
                         float* gsum, float* usum) {
    const S2Codes& codes = s2_codes();
    alignas(64) static const uint8_t value_b[16] = {0x08, 0x19, 0x2b, 0, 0, 0, 0, 0,
                                                    0,    0,    0,    0, 0, 0, 0, 0};
    const __m512i mask2 = _mm512_set1_epi8(3);
    const __m512i values = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i*) value_b));
    const __m512i mask6 = _mm512_set1_epi8(6), mask1 = _mm512_set1_epi8(1);
    const auto* xg = (const block_iq2_s*) grow;
    const auto* xu = (const block_iq2_s*) urow;
    __m512 fg[NTOK], fu[NTOK];
    for (int t = 0; t < NTOK; ++t) fg[t] = fu[t] = _mm512_setzero_ps();
// one superblock of the pair against every token; pk_row prefetches each row's block at the same distance
#define S2_TOKENS(i_, lo_, hi_)                                                                                \
    {                                                                                                          \
        const int at = (i_);                                                                                   \
        pf_block((const uint8_t*) (xg + at));                                                                  \
        pf_block((const uint8_t*) (xu + at));                                                                  \
        const __m512i eg = _mm512_unpacklo_epi8(lo_, hi_);                                                      \
        const __m512i eu = _mm512_unpackhi_epi8(lo_, hi_);                                                      \
        const __m512i sbg = s2_scale_bytes(xg[at]);                                                             \
        const __m512i sbu = s2_scale_bytes(xu[at]);                                                             \
        __m512i ig[NTOK], iu[NTOK];                                                                             \
        for (int t = 0; t < NTOK; ++t) ig[t] = iu[t] = _mm512_setzero_si512();                                  \
        for (int j = 0; j < 4; ++j) {                                                                           \
            const __m512i cp = _mm512_load_si512(s2_ctl.code_shift[j]);                                         \
            const __m512i sp = _mm512_load_si512(s2_ctl.scale_pick[j]);                                         \
            const __m512i wg =                                                                                  \
                _mm512_shuffle_epi8(values, _mm512_and_si512(_mm512_multishift_epi64_epi8(cp, eg), mask2));      \
            const __m512i wu =                                                                                  \
                _mm512_shuffle_epi8(values, _mm512_and_si512(_mm512_multishift_epi64_epi8(cp, eu), mask2));      \
            const __m512i kg = _mm512_shuffle_epi8(sbg, sp);                                                    \
            const __m512i ku = _mm512_shuffle_epi8(sbu, sp);                                                    \
            const __mmask64 ng = _cvtu64_mask64(ld<uint64_t>(xg[at].qs + QK_K / 8 + 8 * j));                     \
            const __mmask64 nu = _cvtu64_mask64(ld<uint64_t>(xu[at].qs + QK_K / 8 + 8 * j));                     \
            for (int t = 0; t < NTOK; ++t) {                                                                    \
                const __m512i q = _mm512_loadu_si512((const void*) (y[t][at].qs + 64 * j));                     \
                const __m512i zero = _mm512_setzero_si512();                                                    \
                ig[t] = _mm512_dpwssd_epi32(ig[t], _mm512_maddubs_epi16(wg, _mm512_mask_sub_epi8(q, ng, zero, q)), kg); \
                iu[t] = _mm512_dpwssd_epi32(iu[t], _mm512_maddubs_epi16(wu, _mm512_mask_sub_epi8(q, nu, zero, q)), ku); \
            }                                                                                                   \
        }                                                                                                       \
        const float wdg = fp16(xg[at].d) * PkFmt<22>::post;                                                     \
        const float wdu = fp16(xu[at].d) * PkFmt<22>::post;                                                     \
        for (int t = 0; t < NTOK; ++t) {                                                                        \
            fg[t] = _mm512_fmadd_ps(_mm512_set1_ps(wdg * y[t][at].d), _mm512_cvtepi32_ps(ig[t]), fg[t]);        \
            fu[t] = _mm512_fmadd_ps(_mm512_set1_ps(wdu * y[t][at].d), _mm512_cvtepi32_ps(iu[t]), fu[t]);        \
        }                                                                                                       \
    }
    int i = 0;
    for (; i + 2 <= nblk; i += 2) {
        __m512i v0, sl0, v1, sl1;
        S2_INDEX(i, v0, sl0)
        S2_INDEX(i + 1, v1, sl1)
        __m512i lo0 = v0, hi0 = v0, lo1 = v1, hi1 = v1;
        S2_SWEEP(S2_SLICE(lo0, hi0, sl0) S2_SLICE(lo1, hi1, sl1))
        S2_TOKENS(i, lo0, hi0)
        S2_TOKENS(i + 1, lo1, hi1)
    }
    if (i < nblk) {
        __m512i v0, sl0;
        S2_INDEX(i, v0, sl0)
        __m512i lo0 = v0, hi0 = v0;
        S2_SWEEP(S2_SLICE(lo0, hi0, sl0))
        S2_TOKENS(i, lo0, hi0)
    }
#undef S2_TOKENS
    for (int t = 0; t < NTOK; ++t) {
        gsum[t] = _mm512_reduce_add_ps(fg[t]);
        usum[t] = _mm512_reduce_add_ps(fu[t]);
    }
}
#undef S2_INDEX
#undef S2_SLICE
#undef S2_SWEEP

/// pk_gu_batch<22>'s rows through s2_pair_rows, four tokens at a time like it
LAM_OUTLINE void s2_gu_rows(int nt, const uint8_t* blob, size_t row_stride, size_t up_at, int n_embd,
                            const void* const* act, float* const* out, int beg, int end) {
    const int nblk = n_embd / QK_K;
    const auto rows = [&](auto ntok, int first) {
        constexpr int NTOK = decltype(ntok)::value;
        const block_q8_K* y[NTOK];
        for (int t = 0; t < NTOK; ++t) y[t] = (const block_q8_K*) act[first + t];
        float gate[NTOK], up[NTOK];
        for (int r = beg; r < end; ++r) {
            const uint8_t* at = blob + (size_t) r * row_stride;
            s2_pair_rows<NTOK>(at, at + up_at, nblk, y, gate, up);
            for (int t = 0; t < NTOK; ++t) out[first + t][r] = swiglu(gate[t], up[t]);
        }
    };
    for (int first = 0; first < nt; first += 4) {
        switch (nt - first) {
            case 1: rows(std::integral_constant<int, 1>{}, first); break;
            case 2: rows(std::integral_constant<int, 2>{}, first); break;
            case 3: rows(std::integral_constant<int, 3>{}, first); break;
            default: rows(std::integral_constant<int, 4>{}, first); break;
        }
    }
}

}  // namespace

bool iq2s_1t_supported() noexcept {
    return s2_isa_ok() && s2_codes().ok;
}

void iq2s_gu_rows_1t(const uint8_t* blob, size_t row_stride, size_t up_at, int n_embd, const void* act, float* out,
                     int beg, int end) {
    const auto* y = static_cast<const block_q8_K*>(act);
    const int nblk = n_embd / QK_K;
    for (int r = beg; r < end; ++r) {
        float gate, up;
        s2_pair_dot(blob + (size_t) r * row_stride, blob + up_at + (size_t) r * row_stride, nblk, y, gate, up);
        out[r] = swiglu(gate, up);
    }
}

void iq2s_pair_rows_1t(const uint8_t* blob, size_t row_stride, size_t up_at, int n_embd, const void* act,
                       float* gate_out, float* up_out, int beg, int end) {
    const auto* y = static_cast<const block_q8_K*>(act);
    const int nblk = n_embd / QK_K;
    for (int r = beg; r < end; ++r) {
        s2_pair_dot(blob + (size_t) r * row_stride, blob + up_at + (size_t) r * row_stride, nblk, y, gate_out[r],
                    up_out[r]);
    }
}

namespace {

// ======================= IQ4_NL down rows (type 20) against Q8_0, 512-bit =======================
//
// One token reproduces ggml-cpu's ggml_vec_dot_iq4_nl_q8_0 (its x86 AVX2 path): block 2k lands in lanes 0-7
// (ggml's accum1), block 2k+1 in lanes 8-15 (accum2), one fma(d_y * d_x, float(lane)) a block, then
// hsum_float_8(accum1 + accum2).  Several tokens reproduce iq4nl256_down_rows instead: two rows to a register
// (row r in lanes 0-7, row r+1 in 8-15), one 8-lane accumulator a row over its blocks in order, closed with the
// AVX-2 kernel's own hsum8.
//
// Each int32 lane holds exactly ggml's integer (four w*y products): the codebook is looked up as w + 128 so the
// unsigned vpdpbusd applies, and the -128 * (that lane's four y) correction is computed once a call.  What this
// buys is not width - Zen 4 splits a zmm op into two 256-bit halves and retires one zmm load a cycle - but fewer
// operations and fewer 64-byte loads a block: no abs/sign work per block, unmasked loads inside a quad of four
// blocks (72 bytes), one vpermb (vpermi2b for a row pair) for a block pair's nibbles and one more for the
// codebook, several blocks' scales converted and scaled by d_y together, the y side read once for two rows, and
// both rows' horizontal sums living in one register.

/// ggml's hsum_float_8(accum1 + accum2) for two rows at once: element 0 is row `ra`'s sum, element 8 row `rb`'s.
/// The same additions in the same order, done lane-parallel.
LAM_INLINE __m512 nl_hsum_ggml_x2(__m512 ra, __m512 rb) {
    __m512 acc = _mm512_add_ps(_mm512_shuffle_f32x4(ra, rb, _MM_SHUFFLE(1, 0, 1, 0)),
                               _mm512_shuffle_f32x4(ra, rb, _MM_SHUFFLE(3, 2, 3, 2)));
    acc = _mm512_add_ps(_mm512_shuffle_f32x4(acc, acc, _MM_SHUFFLE(2, 3, 0, 1)), acc);
    acc = _mm512_add_ps(acc, _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(acc), _mm512_castps_pd(acc))));
    return _mm512_add_ps(acc, _mm512_movehdup_ps(acc));
}

/// the AVX-2 kernel's hsum8, of lanes 0-7 into element 0 and lanes 8-15 into element 8; its two hadds spelled
/// out as movehdup and unpackhi
LAM_INLINE __m512 nl_hsum_avx2_x2(__m512 both) {
    __m512 acc = _mm512_add_ps(both, _mm512_shuffle_f32x4(both, both, _MM_SHUFFLE(2, 3, 0, 1)));
    acc = _mm512_add_ps(acc, _mm512_movehdup_ps(acc));
    return _mm512_add_ps(acc, _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(acc), _mm512_castps_pd(acc))));
}

inline void nl_prefetch(const uint8_t* at, size_t span) {
    if (pf_bytes <= 0) return;
    for (size_t off = 0; off < span; off += 64) _mm_prefetch((const char*) at + pf_bytes + off, _MM_HINT_T0);
}

/// kvalues_iq4nl shifted to unsigned (+128) in every 128-bit lane, which is what vpdpbusd wants
inline __m512i nl_codebook() {
    return _mm512_xor_si512(_mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) kvalues_iq4nl)),
                            _mm512_set1_epi8((char) 0x80));
}

/// vpermb control for 64 nibble bytes laid out [a 0-15, a 0-15, b 0-15, b 0-15]: block a's 16 qs bytes begin at
/// source byte `at_a`, block b's at `at_b` (for vpermi2b, 64 + the byte names the second source)
inline __m512i nl_byte_perm(int at_a, int at_b) {
    alignas(64) uint8_t ctl[64];
    for (int byte = 0; byte < 16; ++byte) {
        ctl[byte] = ctl[16 + byte] = (uint8_t) (at_a + byte);
        ctl[32 + byte] = ctl[48 + byte] = (uint8_t) (at_b + byte);
    }
    return _mm512_load_si512(ctl);
}

/// vpermps control [a x 8, b x 8]
inline __m512i nl_float_perm(int half_lo, int half_hi) {
    return _mm512_inserti64x4(_mm512_set1_epi32(half_lo), _mm256_set1_epi32(half_hi), 1);
}

/// 64 nibble bytes, the high-nibble halves still unshifted, to 64 codebook values + 128
LAM_INLINE __m512i nl_decode(__m512i nib, __m512i book) {
    nib = _mm512_mask_srli_epi16(nib, 0xFF00FF00u, nib, 4);   // bytes 16-31 and 48-63 carry the high nibbles
    return _mm512_permutexvar_epi8(nib, book);   // vpermb reads 6 index bits and the table repeats every 16
}

/// -128 * (the four y of each lane), the constant half of the unsigned dot product
LAM_INLINE __m512i nl_bias(__m512i yq) {
    return _mm512_sub_epi32(_mm512_setzero_si512(),
                            _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_set1_epi8((char) 0x80), yq));
}

constexpr int kNlPairCap = 64;      // one token: n_ff up to 4096; wider rows fall back to ggml / the AVX-2 path
constexpr int kNlStackBlocks = 32;  // several tokens: n_ff up to 1024 keeps the y side on the stack

/// the per-call constants of the one-token sweep, built once and carried into the row loop
struct NlConst {
    __m512i book;
    __m512i perm_lo;
    __m512i perm_hi;
    __m512i scale_pick;
    __m512i dup[4];
};

/// one block pair of one row: `nib` its 64 nibble bytes, `dx` = [d_a x 8, d_b x 8] already multiplied by d_y
LAM_INLINE __m512 nl_pair_fma(__m512 acc, __m512i nib, __m512i book, __m512i bias, __m512i yq, __m512 dx) {
    return _mm512_fmadd_ps(dx, _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bias, nl_decode(nib, book), yq)), acc);
}

/// ROWS rows at a time, each with its own accumulator in the row's own order; the y side is loaded once for all of
/// them.  A step is an octet - 8 blocks, 144 bytes - read as two quads of 72: a quad's first pair starts at its
/// byte 0 and the second at byte 8 (blocks at 28 and 46), so every 64-byte load stays inside the row and needs
/// no mask.  The octet's eight scales (words 0, 9, 18, 27 of bytes 0-63 and 4, 13, 22, 31 of bytes 64-127) are
/// converted and scaled by d_y as one ymm, and a vpermps a pair puts [d_a x 8, d_b x 8] where it belongs.  A
/// quad and then a masked pair finish a row that has them.
template <int ROWS>
LAM_INLINE void nl_rows_1t(const uint8_t* base, size_t stride, int npair, const __m512i* yblk, const __m512i* bias,
                           const float* dyf, const NlConst& k, float* dst) {
    __m512 acc[ROWS];
    for (int ri = 0; ri < ROWS; ++ri) acc[ri] = _mm512_setzero_ps();
    int pair = 0;
    for (; pair + 4 <= npair; pair += 4) {
        __m512i b0 = bias[pair], b1 = bias[pair + 1], b2 = bias[pair + 2], b3 = bias[pair + 3];
        __m512i y0 = yblk[pair], y1 = yblk[pair + 1], y2 = yblk[pair + 2], y3 = yblk[pair + 3];
        const __m256 dy = _mm256_loadu_ps(dyf + 2 * pair);
        for (int ri = 0; ri < ROWS; ++ri) {
            const uint8_t* at = base + (size_t) ri * stride + (size_t) pair * 2 * sizeof(block_iq4_nl);
            __m512i head = _mm512_loadu_si512(at);
            const __m512 dx = _mm512_castps256_ps512(_mm256_mul_ps(
                dy, _mm256_cvtph_ps(_mm512_castsi512_si128(
                        _mm512_permutex2var_epi16(head, k.scale_pick, _mm512_loadu_si512(at + 64))))));
            acc[ri] = nl_pair_fma(acc[ri], _mm512_permutexvar_epi8(k.perm_lo, head), k.book, b0, y0,
                                 _mm512_permutexvar_ps(k.dup[0], dx));
            acc[ri] = nl_pair_fma(acc[ri], _mm512_permutexvar_epi8(k.perm_hi, _mm512_loadu_si512(at + 8)), k.book,
                                 b1, y1, _mm512_permutexvar_ps(k.dup[1], dx));
            acc[ri] = nl_pair_fma(acc[ri], _mm512_permutexvar_epi8(k.perm_lo, _mm512_loadu_si512(at + 72)), k.book,
                                 b2, y2, _mm512_permutexvar_ps(k.dup[2], dx));
            acc[ri] = nl_pair_fma(acc[ri], _mm512_permutexvar_epi8(k.perm_hi, _mm512_loadu_si512(at + 80)), k.book,
                                 b3, y3, _mm512_permutexvar_ps(k.dup[3], dx));
        }
    }
    if (pair + 2 <= npair) {
        __m512i b0 = bias[pair], b1 = bias[pair + 1], y0 = yblk[pair], y1 = yblk[pair + 1];
        const __m128 dy = _mm_loadu_ps(dyf + 2 * pair);
        for (int ri = 0; ri < ROWS; ++ri) {
            const uint8_t* at = base + (size_t) ri * stride + (size_t) pair * 2 * sizeof(block_iq4_nl);
            __m512i head = _mm512_loadu_si512(at);
            const __m512 dx = _mm512_castps128_ps512(_mm_mul_ps(
                dy, _mm_cvtph_ps(_mm512_castsi512_si128(_mm512_permutexvar_epi16(k.scale_pick, head)))));
            acc[ri] = nl_pair_fma(acc[ri], _mm512_permutexvar_epi8(k.perm_lo, head), k.book, b0, y0,
                                 _mm512_permutexvar_ps(k.dup[0], dx));
            acc[ri] = nl_pair_fma(acc[ri], _mm512_permutexvar_epi8(k.perm_hi, _mm512_loadu_si512(at + 8)), k.book,
                                 b1, y1, _mm512_permutexvar_ps(k.dup[1], dx));
        }
        pair += 2;
    }
    if (pair < npair) {   // an odd pair count leaves the row's last 36 bytes, read masked
        const __m128 dy = _mm_loadu_ps(dyf + 2 * pair);
        for (int ri = 0; ri < ROWS; ++ri) {
            const uint8_t* at = base + (size_t) ri * stride + (size_t) pair * 2 * sizeof(block_iq4_nl);
            const __m512i head = _mm512_maskz_loadu_epi8((1ull << 36) - 1, at);
            const __m512 dx = _mm512_castps128_ps512(_mm_mul_ps(
                dy, _mm_cvtph_ps(_mm512_castsi512_si128(_mm512_permutexvar_epi16(k.scale_pick, head)))));
            acc[ri] = nl_pair_fma(acc[ri], _mm512_permutexvar_epi8(k.perm_lo, head), k.book, bias[pair], yblk[pair],
                                 _mm512_permutexvar_ps(k.dup[0], dx));
        }
    }
    for (int ri = 0; ri + 1 < ROWS; ri += 2) {
        const __m512 both = nl_hsum_ggml_x2(acc[ri], acc[ri + 1]);
        _mm_store_ss(dst + ri, _mm512_castps512_ps128(both));
        _mm_store_ss(dst + ri + 1, _mm512_extractf32x4_ps(both, 2));
    }
    if (ROWS & 1)
        dst[ROWS - 1] = hsum_ps8(_mm256_add_ps(_mm512_castps512_ps256(acc[ROWS - 1]),
                                            _mm512_extractf32x8_ps(acc[ROWS - 1], 1)));
}

LAM_INLINE void nl_1t_sweep(const uint8_t* w, size_t stride, int nblk, const block_q8_0* y, float* dst, int beg,
                            int end) {
    const int npair = nblk / 2;
    const NlConst k = {nl_codebook(),
                       nl_byte_perm(2, 20),
                       nl_byte_perm(30, 48),
                       // words 0, 9, 18, 27 of the first load and 4, 13, 22, 31 of the second (hence +32)
                       _mm512_zextsi128_si512(_mm_setr_epi16(0, 9, 18, 27, 36, 45, 54, 63)),
                       {nl_float_perm(0, 1), nl_float_perm(2, 3), nl_float_perm(4, 5), nl_float_perm(6, 7)}};
    __m512i yblk[kNlPairCap], bias[kNlPairCap];
    float dyf[2 * kNlPairCap + 8];   // d_y a block, zeroes past the last one
    for (int pair = 0; pair < npair; ++pair) {
        yblk[pair] = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*) y[2 * pair].qs)),
            _mm256_loadu_si256((const __m256i*) y[2 * pair + 1].qs), 1);
        bias[pair] = nl_bias(yblk[pair]);
    }
    for (int ib = 0; ib < nblk + 8; ++ib) dyf[ib] = ib < nblk ? fp16(y[ib].d) : 0.0f;
    int r = beg;
    for (; r + 2 <= end; r += 2) {
        const uint8_t* base = w + (size_t) r * stride;
        nl_prefetch(base, 2 * stride);
        nl_rows_1t<2>(base, stride, npair, yblk, bias, dyf, k, dst + r);
    }
    if (r < end) {
        const uint8_t* base = w + (size_t) r * stride;
        nl_prefetch(base, stride);
        nl_rows_1t<1>(base, stride, npair, yblk, bias, dyf, k, dst + r);
    }
}

void nl_1t_entry(const uint8_t* w, size_t stride, int nblk, const block_q8_0* y, float* dst, int beg, int end) {
    // n_ff 640 in packed rows (Flash-Next's down projection) is the shape that matters: pass it as constants so
    // the trip counts are known
    constexpr size_t kPacked640 = 20 * sizeof(block_iq4_nl);
    if (nblk == 20 && stride == kPacked640) nl_1t_sweep(w, kPacked640, 20, y, dst, beg, end);
    else nl_1t_sweep(w, stride, nblk, y, dst, beg, end);
}

/// one block of two rows for NTOK tokens: `nib` its 64 nibble bytes, `dx[t]` the quad's four d_x * d_y for row a
/// in the low half and row b in the high half
template <int NTOK>
LAM_INLINE void nl_mt_block(__m512* acc, __m512i nib, __m512i book, const __m512* dx, __m512i pick,
                            const __m512i* yv, size_t ystep) {
    const __m512i wq = nl_decode(nib, book);
    for (int t = 0; t < NTOK; ++t, yv += ystep)
        acc[t] = _mm512_fmadd_ps(_mm512_permutexvar_ps(pick, dx[t]),
                                 _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(yv[1], wq, yv[0])), acc[t]);
}

/// Two rows to a register and a quad - 4 blocks, 72 bytes - a step: one 64-byte load a row covers the quad's
/// blocks 0-2 and all four scales, a second one at byte 8 covers block 3.  vpermi2b places one block of both
/// rows, vpermi2w their eight scales.
template <int NTOK>
void nl_mt_sweep(const uint8_t* w, size_t stride, int nblk, const block_q8_0* const* y, float* const* dst,
                 int beg, int end) {
    const int nquad = (nblk + 3) / 4;
    // Per token and block: y broadcast into both halves plus its correction (yv).  Per token and quad: d_y of
    // its four blocks, twice over (dyv).  No allocation on a call - the pool hands out row ranges - so the stack
    // carries it, with a thread_local buffer for rows too wide for that.
    __m512i ystack[NTOK * kNlStackBlocks * 2];
    __m256 dstack[NTOK * ((kNlStackBlocks + 3) / 4)];
    __m512i* yv = ystack;
    __m256* dyv = dstack;
    if (nblk > kNlStackBlocks) {
        static thread_local std::vector<uint8_t> spill;
        spill.resize((size_t) NTOK * nblk * 2 * sizeof(__m512i) + (size_t) NTOK * nquad * sizeof(__m256) + 64);
        yv = (__m512i*) (((uintptr_t) spill.data() + 63) & ~(uintptr_t) 63);
        dyv = (__m256*) (yv + (size_t) NTOK * nblk * 2);
    }
    for (int t = 0; t < NTOK; ++t) {
        for (int ib = 0; ib < nblk; ++ib) {
            const __m512i both = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*) y[t][ib].qs));
            yv[((size_t) t * nblk + ib) * 2] = both;
            yv[((size_t) t * nblk + ib) * 2 + 1] = nl_bias(both);
        }
        for (int iq = 0; iq < nquad; ++iq) {
            float four[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int i = 0; i < 4 && iq * 4 + i < nblk; ++i) four[i] = fp16(y[t][iq * 4 + i].d);
            dyv[(size_t) t * nquad + iq] = _mm256_broadcast_ps((const __m128*) four);
        }
    }
    const size_t ystep = (size_t) nblk * 2;
    const __m512i book = nl_codebook();   // the constants after the allocations: gcc then keeps them in registers
    const __m512i n0 = nl_byte_perm(2, 66), n1 = nl_byte_perm(20, 84);
    const __m512i n2 = nl_byte_perm(38, 102), n3 = nl_byte_perm(48, 112);
    const __m512i p0 = nl_float_perm(0, 4), p1 = nl_float_perm(1, 5);
    const __m512i p2 = nl_float_perm(2, 6), p3 = nl_float_perm(3, 7);
    const __m512i wsel = _mm512_zextsi128_si512(_mm_setr_epi16(0, 9, 18, 27, 32, 41, 50, 59));
    for (int r = beg; r < end; r += 2) {
        const bool paired = r + 1 < end;
        const uint8_t* rowa = w + (size_t) r * stride;
        const uint8_t* rowb = paired ? rowa + stride : rowa;   // a lone last row is done twice, the copy dropped
        nl_prefetch(rowa, paired ? 2 * stride : stride);
        __m512 acc[NTOK], dx[NTOK];
        for (int t = 0; t < NTOK; ++t) acc[t] = _mm512_setzero_ps();
        const __m512i* yv_at = yv;
        const __m256* dy_at = dyv;
        const uint8_t *pa = rowa, *pb = rowb;
        for (int iq = 0; iq < nblk / 4;
             ++iq, yv_at += 8, ++dy_at, pa += 4 * sizeof(block_iq4_nl), pb += 4 * sizeof(block_iq4_nl)) {
            const __m512i la = _mm512_loadu_si512(pa);
            const __m512i lb = _mm512_loadu_si512(pb);
            const __m256 dw = _mm256_cvtph_ps(_mm512_castsi512_si128(_mm512_permutex2var_epi16(la, wsel, lb)));
            for (int t = 0; t < NTOK; ++t)
                dx[t] = _mm512_castps256_ps512(_mm256_mul_ps(dw, dy_at[(size_t) t * nquad]));
            nl_mt_block<NTOK>(acc, _mm512_permutex2var_epi8(la, n0, lb), book, dx, p0, yv_at, ystep);
            nl_mt_block<NTOK>(acc, _mm512_permutex2var_epi8(la, n1, lb), book, dx, p1, yv_at + 2, ystep);
            nl_mt_block<NTOK>(acc, _mm512_permutex2var_epi8(la, n2, lb), book, dx, p2, yv_at + 4, ystep);
            nl_mt_block<NTOK>(acc, _mm512_permutex2var_epi8(_mm512_loadu_si512(pa + 8), n3,
                                                          _mm512_loadu_si512(pb + 8)),
                            book, dx, p3, yv_at + 6, ystep);
        }
        if (const int rest = nblk % 4) {   // 1-3 blocks left over, which one masked load a row covers
            const __mmask64 keep = (1ull << (rest * sizeof(block_iq4_nl))) - 1;
            const __m512i la = _mm512_maskz_loadu_epi8(keep, pa), lb = _mm512_maskz_loadu_epi8(keep, pb);
            const __m256 dw = _mm256_cvtph_ps(_mm512_castsi512_si128(_mm512_permutex2var_epi16(la, wsel, lb)));
            for (int t = 0; t < NTOK; ++t)
                dx[t] = _mm512_castps256_ps512(_mm256_mul_ps(dw, dy_at[(size_t) t * nquad]));
            nl_mt_block<NTOK>(acc, _mm512_permutex2var_epi8(la, n0, lb), book, dx, p0, yv_at, ystep);
            if (rest > 1) nl_mt_block<NTOK>(acc, _mm512_permutex2var_epi8(la, n1, lb), book, dx, p1, yv_at + 2, ystep);
            if (rest > 2) nl_mt_block<NTOK>(acc, _mm512_permutex2var_epi8(la, n2, lb), book, dx, p2, yv_at + 4, ystep);
        }
        for (int t = 0; t < NTOK; ++t) {
            const __m512 both = nl_hsum_avx2_x2(acc[t]);
            _mm_store_ss(dst[t] + r, _mm512_castps512_ps128(both));
            if (paired) _mm_store_ss(dst[t] + r + 1, _mm512_extractf32x4_ps(both, 2));
        }
    }
}

}  // namespace

bool iq4nl512_down_rows(const uint8_t* w, size_t stride, int n_ff, const void* const* hq, int nt, bool multi,
                        float* const* dst, int beg, int end) {
    const int nblk = n_ff / QK4_NL;
    // ggml keeps a scalar tail for an odd last block, which this sweep has no shape for
    if (n_ff % QK4_NL != 0 || (!multi && (nblk % 2 != 0 || nblk / 2 > kNlPairCap))) return false;
    const auto* const* yrow = (const block_q8_0* const*) hq;
    if (!multi) {
        for (int tok = 0; tok < nt; ++tok) nl_1t_entry(w, stride, nblk, yrow[tok], dst[tok], beg, end);
        return true;
    }
    for (int first = 0; first < nt; first += 8) {   // the weights decode once for up to 8 tokens (the pool's MAXT)
        const int left = nt - first;
        switch (left < 8 ? left : 8) {
            case 1: nl_mt_sweep<1>(w, stride, nblk, yrow + first, dst + first, beg, end); break;
            case 2: nl_mt_sweep<2>(w, stride, nblk, yrow + first, dst + first, beg, end); break;
            case 3: nl_mt_sweep<3>(w, stride, nblk, yrow + first, dst + first, beg, end); break;
            case 4: nl_mt_sweep<4>(w, stride, nblk, yrow + first, dst + first, beg, end); break;
            case 5: nl_mt_sweep<5>(w, stride, nblk, yrow + first, dst + first, beg, end); break;
            case 6: nl_mt_sweep<6>(w, stride, nblk, yrow + first, dst + first, beg, end); break;
            case 7: nl_mt_sweep<7>(w, stride, nblk, yrow + first, dst + first, beg, end); break;
            default: nl_mt_sweep<8>(w, stride, nblk, yrow + first, dst + first, beg, end); break;
        }
    }
    return true;
}

namespace {

// ======================= decode variants behind their own switches (opt-in) =======================
//
// Both sit inside the STRATA_IQ_REGGRID rows and change how a block is decoded, never what it sums to: the
// integer lanes come out the same and the float steps are untouched, so a switch moves time and nothing else.
// Unset or 0, the entry points below take exactly the rows they took before the switches existed - the variants
// are separate instances, and the default ones are not touched.
//
//   STRATA_IQ2S_PLANES=1   IQ2_S rows for two or more tokens through the one-token kernel's code planes
//                                  (s2_gu_rows) instead of the 32-register word grid.
//   STRATA_PK_PERM=1       IQ3_XXS and IQ3_S rows, one token and several: merge-masked table lookups
//                                  instead of a blend tree, and scales spread by vpshufb inside each lane instead
//                                  of vpermw across the register.

STRATA_AVX512_SAFE_INIT
bool iq2s_planes_on() {
    static const bool wanted = switch_set("STRATA_IQ2S_PLANES");
    return wanted;
}
STRATA_AVX512_SAFE_INIT
bool pk_merge_on() {
    static const bool wanted = switch_set("STRATA_PK_PERM");
    return wanted;
}

/// iq512_fast_gu_rows_1t for IQ3_XXS / IQ3_S under STRATA_PK_PERM; false for any other type
LAM_OUTLINE bool pk_merge_gu_rows_1t(int type, const uint8_t* blob, size_t row_stride, size_t up_at, int n_embd,
                                     const void* act, float* out, int beg, int end) {
    const auto* y = static_cast<const block_q8_K*>(act);
    const int nblk = n_embd / QK_K;
    const auto rows = [&](auto fmt) {
        constexpr int FMT = decltype(fmt)::value | pk_merge;
        for (int r = beg; r < end; ++r) {
            const uint8_t* at = blob + (size_t) r * row_stride;
            const float gate = pk_row_1t<FMT>(at, nblk, y);
            out[r] = swiglu(gate, pk_row_1t<FMT>(at + up_at, nblk, y));
        }
    };
    if (type == 18) rows(std::integral_constant<int, 18>{});
    else if (type == 21) rows(std::integral_constant<int, 21>{});
    else return false;
    return true;
}

/// the several-token rows a switch above claims; false leaves the type to the default switch in iq_rows_gu_rows
LAM_OUTLINE bool switched_gu_rows(int type, const uint8_t* blob, size_t row_stride, size_t up_at, int n_embd,
                                  const void* const* act, int nt, float* const* out, int beg, int end) {
    if (type == 22 && iq2s_planes_on() && iq2s_1t_supported()) {
        s2_gu_rows(nt, blob, row_stride, up_at, n_embd, act, out, beg, end);
        return true;
    }
    if (!pk_merge_on()) return false;
    if (type == 18) pk_gu_batch<18 | pk_merge>(nt, blob, row_stride, up_at, n_embd, act, out, beg, end);
    else if (type == 21) pk_gu_batch<21 | pk_merge>(nt, blob, row_stride, up_at, n_embd, act, out, beg, end);
    else return false;
    return true;
}

}  // namespace

// ======================= the three hook entry points =======================
//
// Each one carries the whole decision of the upstream branch it stands in front of, so the hook left in the
// upstream file is a single call and an `if (...) return;`.  The two gate/up entries first offer the rows to the
// switched decode variants above and otherwise run their default bodies, which are kept as separate functions
// so that the code they compile to is the code the entries compiled to before the switches.

namespace {

/// native_gu_rows_impl's lone-token i-quant branches, in the order they sat there - that order is the priority.
///
/// Written differently from the donor in one place: there each branch's `static const bool` froze the whole
/// conjunction - the environment switch AND the caller's `avx512` AND the CPU probe - on the first call.  Here
/// the static holds the environment switch alone, while `avx512` (a parameter now) and the probe are read every
/// call.  The values cannot come out different: `avx512` is itself a function-local `static const` in the
/// caller's translation unit and every *_1t_supported() caches its probe.  The cost is one guard load a call,
/// not a row.
LAM_OUTLINE bool default_gu_rows_1t(int gu_type, const uint8_t* blob, size_t row_stride, size_t up_at, size_t tail_off,
                                    int n_embd, const void* act, float* out, int beg, int end, int nt, int mt_min,
                                    bool avx512, bool arith_default) {
    if (!arith_default || nt != 1 || nt >= mt_min) return false;
    // STRATA_IQ_REGGRID=1 (opt-in) takes a lone token of IQ3_XXS / IQ3_S through the register-resident grid in
    // ggml-cpu's order - the same bits as the kernels below.  IQ2_S is excluded on purpose: its code-plane
    // one-token kernel below runs 1.17x ggml on Zen 4 where the packed-grid row managed 0.94x.
    if (tail_off == 0 && avx512 && iq512_fast_on() && gu_type != 22 &&
        iq512_fast_gu_rows_1t(gu_type, blob, row_stride, up_at, n_embd, act, out, beg, end))
        return true;
    // IQ3_S below the multi-token rule: the byte-plane kernel, bit for bit ggml-cpu's dot (2.6x a core on
    // Zen 5).  STRATA_IQ3S_1T=0 hands it back to ggml.
    static const bool want_iq3s = [] {
        const char* set = std::getenv("STRATA_IQ3S_1T");
        return set == nullptr || std::atoi(set) != 0;
    }();
    if (gu_type == 21 && avx512 && want_iq3s && iq3s_1t_supported()) {
        iq3s_gu_rows_1t(blob, row_stride, up_at, n_embd, act, out, beg, end);
        return true;
    }
    // IQ2_S the same way, bit for bit ggml_vec_dot_iq2_s_q8_K, with the grid as 2-bit code planes behind
    // vpermt2b.  STRATA_IQ2S_1T=0 hands it back to ggml.
    static const bool want_iq2s = [] {
        const char* set = std::getenv("STRATA_IQ2S_1T");
        return set == nullptr || std::atoi(set) != 0;
    }();
    if (gu_type == 22 && tail_off == 0 && avx512 && want_iq2s && iq2s_1t_supported()) {
        iq2s_gu_rows_1t(blob, row_stride, up_at, n_embd, act, out, beg, end);
        return true;
    }
    // IQ3_XXS the same way, bit for bit ggml_vec_dot_iq3_xxs_q8_K.  STRATA_IQ3XXS_1T=0 hands it back to ggml.
    static const bool want_iq3xxs = [] {
        const char* set = std::getenv("STRATA_IQ3XXS_1T");
        return set == nullptr || std::atoi(set) != 0;
    }();
    if (gu_type == 18 && avx512 && want_iq3xxs && iq3xxs_1t_supported()) {
        iq3xxs_gu_rows_1t(blob, row_stride, up_at, n_embd, act, out, beg, end);
        return true;
    }
    return false;
}

/// The several-token STRATA_IQ_REGGRID rows, taken ahead of iq512_gu_rows' own switch.
///
/// The decision sits at native_gu_rows_impl's call site rather than inside iq512_gu_rows, where the donor patch
/// put it.  The engine only reaches iq512_gu_rows from that one place, so the same decision is made at the same
/// point in the same order; what moving it up gives away is that `STRATA_IQ_REGGRID=1 native_expert_parity` now
/// times the default kernel on its throughput line instead of this one.  No check is lost: that binary's
/// accuracy comparison runs iq512_rows, and its bit-for-bit width-invariance check runs native_gu_rows, which
/// still arrives here.
LAM_OUTLINE bool default_gu_rows(int type, const uint8_t* blob, size_t row_stride, size_t up_at, int n_embd,
                                 const void* const* act, int nt, float* const* out, int beg, int end) {
    if (!iq512_fast_on()) return false;
    switch (type) {
        case 18: pk_gu_batch<18>(nt, blob, row_stride, up_at, n_embd, act, out, beg, end); return true;
        case 21: pk_gu_batch<21>(nt, blob, row_stride, up_at, n_embd, act, out, beg, end); return true;
        case 22: pk_gu_batch<22>(nt, blob, row_stride, up_at, n_embd, act, out, beg, end); return true;
        default: break;
    }
    return false;
}

}  // namespace

bool iq_rows_gu_rows_1t(int gu_type, const uint8_t* blob, size_t row_stride, size_t up_at, size_t tail_off,
                        int n_embd, const void* act, float* out, int beg, int end, int nt, int mt_min,
                        bool avx512, bool arith_default) {
    // ahead of default_gu_rows_1t's first branch, under the same conditions
    if (pk_merge_on() && arith_default && nt == 1 && nt < mt_min && tail_off == 0 && avx512 && iq512_fast_on() &&
        pk_merge_gu_rows_1t(gu_type, blob, row_stride, up_at, n_embd, act, out, beg, end))
        return true;
    return default_gu_rows_1t(gu_type, blob, row_stride, up_at, tail_off, n_embd, act, out, beg, end, nt, mt_min,
                              avx512, arith_default);
}

bool iq_rows_gu_rows(int type, const uint8_t* blob, size_t row_stride, size_t up_at, int n_embd,
                     const void* const* act, int nt, float* const* out, int beg, int end) {
    if ((iq2s_planes_on() || pk_merge_on()) && iq512_fast_on() &&
        switched_gu_rows(type, blob, row_stride, up_at, n_embd, act, nt, out, beg, end))
        return true;
    return default_gu_rows(type, blob, row_stride, up_at, n_embd, act, nt, out, beg, end);
}

/// native_down_rows_impl's AVX-512 IQ4_NL down rows, the same bits as the two paths they stand in front of:
/// ggml's dot below the multi-token rule, the AVX-2 multi-token rows from it on.  STRATA_NO_IQ4NL512=1 leaves
/// both in place.
bool iq_rows_down_rows(int d_type, const uint8_t* w, size_t stride, size_t tail_off, int n_ff,
                       const void* const* hq, int nt, bool multi, float* const* out, int beg, int end,
                       bool arith_default) {
    static const bool enabled = kernels::cpu::cpu_avx512_ok() && std::getenv("STRATA_NO_IQ4NL512") == nullptr;
    return arith_default && enabled && d_type == 20 && tail_off == 0 &&
           iq4nl512_down_rows(w, stride, n_ff, hq, nt, multi, out, beg, end);
}

}  // namespace strata::laminae
