// src/kernels/cpu/iq_avx512.cpp - plan v0.3 P6: the i-quant expert rows in 512-bit lanes, several tokens at once.
//
// ggml-cpu's x86 dot products for these formats are AVX2 and single-token: every token re-decodes the weights
// and a sign is applied with five instructions per 32 values.  Here 64 values are decoded once (8 or 16 grid
// lookups, one 64-bit sign mask, one vector of scales) and every token applies them with a masked subtract, a
// `maddubs` and a `madd`.  The arithmetic is ggml's (ggml-cpu/quants.c, the `_generic` references): integer sums
// per block, times d_x * d_y * the format's constant - only the order of the float additions differs.
//
// Formats: IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ3_S (21), IQ2_S (22).  IQ1_M stays on ggml-cpu (no shipped
// model has IQ1_M expert rows: the 'Coder IQ1_M' pack's gate/up are IQ2_S / IQ3_XXS / IQ3_S).
#include "strata/kernels/cpu/iq_avx512.hpp"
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
#include <vector>

namespace strata::kernels::cpu {
namespace {
#if defined(_MSC_VER) && !defined(__clang__)
#define STRATA_IQ512_FORCEINLINE __forceinline   // MSVC leaves it a call otherwise, with the accumulators spilled around it
#define STRATA_IQ512_NOINLINE __declspec(noinline)
#else
#define STRATA_IQ512_FORCEINLINE inline __attribute__((always_inline))
#define STRATA_IQ512_NOINLINE __attribute__((noinline))
#endif

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }
inline uint32_t u32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint16_t u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint64_t u64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }

// E-2: the IQ3 grids by one AVX-512 gather (the same words, the same results) - measured 3-5% SLOWER than the scalar
// lookups on a Ryzen 5 7600 (Zen 4 gathers are microcoded), so opt-in: STRATA_IQ_GATHER=1
// 0.2.5: DEFAULT on where gathers are fast (Intel server and HEDT cores with AVX-512: cpu_gather_fast), off on Zen 4 (microcoded);
// STRATA_IQ_GATHER=1 / 0 force it either way.  The same words are loaded, so the results are bit for bit the scalar decode's.
const bool gather = [] {
    const char* v = std::getenv("STRATA_IQ_GATHER");
    return v != nullptr && v[0] != '\0' ? std::atoi(v) != 0 : cpu_gather_fast();
}();
// the grid lookups by one 64-bit gather of eight entries (IQ2_XXS / IQ2_XS / IQ2_S): `idx` = eight 32-bit indices
inline __m512i gather64(__m256i idx, const void* grid) { return _mm512_i32gather_epi64(idx, grid, 8); }
// E-2: software prefetch distance in bytes (STRATA_IQ_PREFETCH; 0 = off): -2-3% gate/up time on IQ3_S decode
// (the rows are read at ~30 GB/s by 6 cores, near what DDR5 with 4 KB pages gives: the pool is memory-bound)
const int prefetch_ahead = [] {
    const char* v = std::getenv("STRATA_IQ_PREFETCH");
    return v ? std::atoi(v) : 2048;
}();

// lanes 0-7 -> s0, 8-15 -> s1, 16-23 -> s2, 24-31 -> s3 (int16 lanes of a maddubs result: two values each)
inline __m512i scales4(int s0, int s1, int s2, int s3) {
    const __m512i idx = _mm512_set_epi16(3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1,
                                         0, 0, 0, 0, 0, 0, 0, 0);
    const uint64_t packed = (uint64_t) (uint16_t) s0 | ((uint64_t) (uint16_t) s1 << 16) |
                            ((uint64_t) (uint16_t) s2 << 32) | ((uint64_t) (uint16_t) s3 << 48);
    return _mm512_permutexvar_epi16(idx, _mm512_set1_epi64((long long) packed));
}

// ---- per format: 64 values (chunk j of a 256-value block) -> grid magnitudes, sign mask, scales
template <int TY> struct Fmt;

template <> struct Fmt<16> {   // IQ2_XXS: d, qs[32] u16
    static constexpr int bytes = 66;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
        const uint32_t a0 = u32(q), a1 = u32(q + 4), b0 = u32(q + 8), b1 = u32(q + 12);
        g = gather ? gather64(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long) ((uint64_t) a0 | ((uint64_t) b0 << 32)))), iq2xxs_grid)
                   : _mm512_set_epi64((long long) iq2xxs_grid[b0 >> 24], (long long) iq2xxs_grid[(b0 >> 16) & 255],
                             (long long) iq2xxs_grid[(b0 >> 8) & 255], (long long) iq2xxs_grid[b0 & 255],
                             (long long) iq2xxs_grid[a0 >> 24], (long long) iq2xxs_grid[(a0 >> 16) & 255],
                             (long long) iq2xxs_grid[(a0 >> 8) & 255], (long long) iq2xxs_grid[a0 & 255]);
        const uint64_t s = (uint64_t) ksigns_iq2xs[a1 & 127] | ((uint64_t) ksigns_iq2xs[(a1 >> 7) & 127] << 8) |
                           ((uint64_t) ksigns_iq2xs[(a1 >> 14) & 127] << 16) | ((uint64_t) ksigns_iq2xs[(a1 >> 21) & 127] << 24) |
                           ((uint64_t) ksigns_iq2xs[b1 & 127] << 32) | ((uint64_t) ksigns_iq2xs[(b1 >> 7) & 127] << 40) |
                           ((uint64_t) ksigns_iq2xs[(b1 >> 14) & 127] << 48) | ((uint64_t) ksigns_iq2xs[(b1 >> 21) & 127] << 56);
        m = _cvtu64_mask64(s);
        const int sa = 2 * (int) (a1 >> 28) + 1, sb = 2 * (int) (b1 >> 28) + 1;
        sc = scales4(sa, sa, sb, sb);
    }
};

template <> struct Fmt<17> {   // IQ2_XS: d, qs[32] u16 (9-bit grid index + 7-bit sign index), scales[8]
    static constexpr int bytes = 74;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
        uint16_t v[8];
        std::memcpy(v, q, 16);
        g = gather ? gather64(_mm256_and_si256(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) q)), _mm256_set1_epi32(511)), iq2xs_grid)
                   : _mm512_set_epi64((long long) iq2xs_grid[v[7] & 511], (long long) iq2xs_grid[v[6] & 511],
                             (long long) iq2xs_grid[v[5] & 511], (long long) iq2xs_grid[v[4] & 511],
                             (long long) iq2xs_grid[v[3] & 511], (long long) iq2xs_grid[v[2] & 511],
                             (long long) iq2xs_grid[v[1] & 511], (long long) iq2xs_grid[v[0] & 511]);
        uint64_t s = 0;
        for (int l = 0; l < 8; ++l) s |= (uint64_t) ksigns_iq2xs[v[l] >> 9] << (8 * l);
        m = _cvtu64_mask64(s);
        const uint8_t s0 = b[66 + 2 * j], s1 = b[66 + 2 * j + 1];
        sc = scales4(2 * (s0 & 15) + 1, 2 * (s0 >> 4) + 1, 2 * (s1 & 15) + 1, 2 * (s1 >> 4) + 1);
    }
};

template <> struct Fmt<22> {   // IQ2_S: d, qs[64] (32 grid bytes, 32 sign bytes), qh[8], scales[8]
    static constexpr int bytes = 82;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* qs = b + 2 + 8 * j;
        const uint8_t h0 = b[66 + 2 * j], h1 = b[66 + 2 * j + 1];
        if (gather) {   // the 10-bit indices: the byte plus two high bits from qh (h0 for lanes 0-3, h1 for 4-7), one 64-bit gather
            const __m256i hi = _mm256_and_si256(_mm256_sllv_epi32(_mm256_setr_epi32(h0, h0, h0, h0, h1, h1, h1, h1),
                                                                   _mm256_setr_epi32(8, 6, 4, 2, 8, 6, 4, 2)), _mm256_set1_epi32(0x300));
            g = gather64(_mm256_or_si256(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) qs)), hi), iq2s_grid);
        } else
        g = _mm512_set_epi64((long long) iq2s_grid[qs[7] | ((h1 << 2) & 0x300)], (long long) iq2s_grid[qs[6] | ((h1 << 4) & 0x300)],
                             (long long) iq2s_grid[qs[5] | ((h1 << 6) & 0x300)], (long long) iq2s_grid[qs[4] | ((h1 << 8) & 0x300)],
                             (long long) iq2s_grid[qs[3] | ((h0 << 2) & 0x300)], (long long) iq2s_grid[qs[2] | ((h0 << 4) & 0x300)],
                             (long long) iq2s_grid[qs[1] | ((h0 << 6) & 0x300)], (long long) iq2s_grid[qs[0] | ((h0 << 8) & 0x300)]);
        m = _cvtu64_mask64(u64(b + 2 + 32 + 8 * j));
        const uint8_t s0 = b[74 + 2 * j], s1 = b[74 + 2 * j + 1];
        sc = scales4(2 * (s0 & 15) + 1, 2 * (s0 >> 4) + 1, 2 * (s1 & 15) + 1, 2 * (s1 >> 4) + 1);
    }
};

template <> struct Fmt<18> {   // IQ3_XXS: d, qs[64] grid bytes, 8 x u32 (4 x 7-bit sign index + 4-bit scale)
    static constexpr int bytes = 98;
    static constexpr float K = 0.25f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
        // E-2: one gather of the 16 grid words (the scalar lookups assembled with set_epi32 cost ~30 uops)
        g = gather ? _mm512_i32gather_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) q)), iq3xxs_grid, 4)
                   : _mm512_set_epi32((int) iq3xxs_grid[q[15]], (int) iq3xxs_grid[q[14]], (int) iq3xxs_grid[q[13]], (int) iq3xxs_grid[q[12]],
                             (int) iq3xxs_grid[q[11]], (int) iq3xxs_grid[q[10]], (int) iq3xxs_grid[q[9]], (int) iq3xxs_grid[q[8]],
                             (int) iq3xxs_grid[q[7]], (int) iq3xxs_grid[q[6]], (int) iq3xxs_grid[q[5]], (int) iq3xxs_grid[q[4]],
                             (int) iq3xxs_grid[q[3]], (int) iq3xxs_grid[q[2]], (int) iq3xxs_grid[q[1]], (int) iq3xxs_grid[q[0]]);
        const uint32_t a = u32(b + 2 + 64 + 8 * j), c = u32(b + 2 + 64 + 8 * j + 4);
        const uint64_t s = (uint64_t) ksigns_iq2xs[a & 127] | ((uint64_t) ksigns_iq2xs[(a >> 7) & 127] << 8) |
                           ((uint64_t) ksigns_iq2xs[(a >> 14) & 127] << 16) | ((uint64_t) ksigns_iq2xs[(a >> 21) & 127] << 24) |
                           ((uint64_t) ksigns_iq2xs[c & 127] << 32) | ((uint64_t) ksigns_iq2xs[(c >> 7) & 127] << 40) |
                           ((uint64_t) ksigns_iq2xs[(c >> 14) & 127] << 48) | ((uint64_t) ksigns_iq2xs[(c >> 21) & 127] << 56);
        m = _cvtu64_mask64(s);
        const int sa = 2 * (int) (a >> 28) + 1, sb = 2 * (int) (c >> 28) + 1;
        sc = scales4(sa, sa, sb, sb);
    }
};

template <> struct Fmt<21> {   // IQ3_S: d, qs[64], qh[8], signs[32], scales[4]
    static constexpr int bytes = 110;
    static constexpr float K = 1.0f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
        const uint32_t h0 = b[66 + 2 * j], h1 = b[66 + 2 * j + 1];
        if (gather) {   // E-2: the 9-bit indices (the high bit from qh under a mask), one gather
            __m512i idx = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) q));
            idx = _mm512_mask_add_epi32(idx, (__mmask16) (h0 | (h1 << 8)), idx, _mm512_set1_epi32(256));
            g = _mm512_i32gather_epi32(idx, iq3s_grid, 4);
        } else {
#define G3(k, h, kk) (int) iq3s_grid[q[k] | (((h >> kk) & 1) << 8)]
        g = _mm512_set_epi32(G3(15, h1, 7), G3(14, h1, 6), G3(13, h1, 5), G3(12, h1, 4),
                             G3(11, h1, 3), G3(10, h1, 2), G3(9, h1, 1), G3(8, h1, 0),
                             G3(7, h0, 7), G3(6, h0, 6), G3(5, h0, 5), G3(4, h0, 4),
                             G3(3, h0, 3), G3(2, h0, 2), G3(1, h0, 1), G3(0, h0, 0));
#undef G3
        }
        m = _cvtu64_mask64(u64(b + 74 + 8 * j));
        const uint8_t s = b[106 + j];
        const int sa = 2 * (s & 15) + 1, sb = 2 * (s >> 4) + 1;
        sc = scales4(sa, sa, sb, sb);
    }
};

// IQ4_XS (23): d, scales_h (u16), scales_l[4], qs[128].  Chunk j = the 64 values of two 32-value sub-blocks (2j, 2j+1): the
// table lookup of the nibbles is one vpshufb in 512-bit lanes (kvalues_iq4nl broadcast to every lane), laid out as ggml's AVX2 dot lays
// out its two 256-bit halves (low nibbles of 16 bytes, then the high nibbles), so the integer lanes line up with that dot's.
// The decode of the nibble planes follows the layout of PR #5243 (bsorensen110); only this format's part is taken.
template <> struct Fmt<23> {
    static constexpr int bytes = 136;
    static constexpr float K = 1.0f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const __m128i b0 = _mm_loadu_si128((const __m128i*) (b + 8 + 32 * j));
        const __m128i b1 = _mm_loadu_si128((const __m128i*) (b + 24 + 32 * j));
        const __m128i m4 = _mm_set1_epi8(0x0f);
        const __m256i n0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(b0, m4)), _mm_and_si128(_mm_srli_epi16(b0, 4), m4), 1);
        const __m256i n1 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(b1, m4)), _mm_and_si128(_mm_srli_epi16(b1, 4), m4), 1);
        const __m512i nib = _mm512_inserti64x4(_mm512_castsi256_si512(n0), n1, 1);
        const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) kvalues_iq4nl));
        const __m512i q4 = _mm512_shuffle_epi8(lut, nib);
        g = _mm512_abs_epi8(q4);
        m = _mm512_movepi8_mask(q4);
        const uint8_t sl = b[4 + j];
        const uint16_t sh = (uint16_t) (u16(b + 2) >> (4 * j));
        const int ls0 = ((sl & 0x0f) | ((sh << 4) & 0x30)) - 32;
        const int ls1 = ((sl >> 4) | ((sh << 2) & 0x30)) - 32;
        sc = scales4(ls0, ls0, ls1, ls1);
    }
};

template <bool Singleton> struct RowAccumulator;
template <> struct RowAccumulator<false> { using Type = __m512; };
template <> struct RowAccumulator<true> { using Type = __m256; };

template <int TY, int NT, bool Singleton = false>
inline void row_dot(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) {
    // Decode weights once for the group; select the accumulation order at compile time.
    using Acc = typename RowAccumulator<Singleton>::Type;
    Acc accf[NT];
    for (int t = 0; t < NT; ++t) {
        if constexpr (Singleton) accf[t] = _mm256_setzero_ps();
        else accf[t] = _mm512_setzero_ps();
    }
    const __m512i zero = _mm512_setzero_si512();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * Fmt<TY>::bytes;
        // E-2: the weight rows stream from DRAM (4 KB pages when large pages are refused): ask for the bytes a few
        // blocks ahead (the next row's start included) before the decode needs them
        if (prefetch_ahead > 0) {
            const uint8_t* ahead = blk + (size_t) prefetch_ahead;
            _mm_prefetch((const char*) ahead, _MM_HINT_T0);
            _mm_prefetch((const char*) ahead + 64, _MM_HINT_T0);
        }
        __m512i acci[NT];
        for (int t = 0; t < NT; ++t) acci[t] = _mm512_setzero_si512();
        for (int j = 0; j < 4; ++j) {
            __m512i g, sc;
            __mmask64 m;
            Fmt<TY>::decode(blk, j, g, m, sc);
            for (int t = 0; t < NT; ++t) {
                const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                const __m512i ys = _mm512_mask_sub_epi8(yv, m, zero, yv);
                acci[t] = _mm512_dpwssd_epi32(acci[t], _mm512_maddubs_epi16(g, ys), sc);
            }
        }
        if constexpr (Singleton) {
            const float dx = h2f(u16(blk));
            for (int t = 0; t < NT; ++t) {
                // Preserve ggml AVX2's eight integer lanes BEFORE floating conversion.
                const __m256i folded = _mm256_add_epi32(_mm512_castsi512_si256(acci[t]),
                                                       _mm512_extracti64x4_epi64(acci[t], 1));
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d),
                                         _mm256_cvtepi32_ps(folded), accf[t]);
            }
        } else {
            const float dx = h2f(u16(blk)) * Fmt<TY>::K;
            for (int t = 0; t < NT; ++t)
                accf[t] = _mm512_fmadd_ps(_mm512_set1_ps(dx * y[t][i].d), _mm512_cvtepi32_ps(acci[t]), accf[t]);
        }
    }
    if constexpr (Singleton) {
        for (int t = 0; t < NT; ++t) {
            __m128 sum = _mm256_extractf128_ps(accf[t], 1);
            sum = _mm_add_ps(sum, _mm256_castps256_ps128(accf[t]));
            sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
            sum = _mm_add_ss(sum, _mm_movehdup_ps(sum));
            res[t] = Fmt<TY>::K * _mm_cvtss_f32(sum);
        }
    } else {
        for (int t = 0; t < NT; ++t) res[t] = _mm512_reduce_add_ps(accf[t]);
    }
}

template <int TY, int NT, bool Singleton = false>
void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, float* const* ff,
             int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    const int nb = n / QK_K;
    float g[NT], u[NT];
    for (int r = r0; r < r1; ++r) {
        row_dot<TY, NT, Singleton>(blob + (size_t) r * gu_row, nb, y, g);
        row_dot<TY, NT, Singleton>(blob + up_off + (size_t) r * gu_row, nb, y, u);
        for (int t = 0; t < NT; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
    }
}

template <int TY, int NT>
void dot_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    float res[NT];
    for (int r = r0; r < r1; ++r) {
        row_dot<TY, NT>(w + (size_t) r * row_bytes, n / QK_K, y, res);
        for (int t = 0; t < NT; ++t) out[t][r] = res[t];
    }
}

template <int TY, bool Singleton = false>
void gu_rows_nt(int nt, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                float* const* ff, int r0, int r1) {
    switch (nt) {
        case 1: gu_rows<TY, 1, Singleton>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 2: gu_rows<TY, 2, Singleton>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 3: gu_rows<TY, 3, Singleton>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 4: gu_rows<TY, 4, Singleton>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 5: gu_rows<TY, 5, Singleton>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 6: gu_rows<TY, 6, Singleton>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 7: gu_rows<TY, 7, Singleton>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        default: gu_rows<TY, 8, Singleton>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
    }
}

template <int TY>
void dot_rows_nt(int nt, const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0,
                 int r1) {
    switch (nt) {
        case 1: dot_rows<TY, 1>(w, row_bytes, n, act, out, r0, r1); break;
        case 2: dot_rows<TY, 2>(w, row_bytes, n, act, out, r0, r1); break;
        case 3: dot_rows<TY, 3>(w, row_bytes, n, act, out, r0, r1); break;
        case 4: dot_rows<TY, 4>(w, row_bytes, n, act, out, r0, r1); break;
        default: for (int t0 = 0; t0 < nt; t0 += 4) {
            const int k = nt - t0 < 4 ? nt - t0 : 4;
            dot_rows_nt<TY>(k, w, row_bytes, n, act + t0, out + t0, r0, r1);
        }
    }
}

// ---- IQ3_S, one token, bitwise ggml-cpu (2026-10-15)
// ggml's AVX2 dot builds each 8-entry grid vector from 8 scalar loads (~2 uops an entry) and keeps 8 int32 lanes:
// lane k = sum over the block's 8 sub-blocks of scale_sb * (entry k of sub-block sb) . (its 4 activations).  Here the
// grid is split into 4 byte planes (byte b of every word), each looked up for the block's 64 indices with 4 vpermt2b
// and 3 masked blends (index bit 7 from the qs byte, bit 8 from qh).  Two unpack rounds turn the planes into vectors
// u_m whose dword (lane L, q) is entry 16L + 4m + q; the activation is permuted to match once per call and the
// signs by one word transpose.  The integer sums land in exactly ggml's 8 lanes (integer adds are exact in any
// order) and the float FMA and horizontal sum are ggml's, so every result is ggml's to the bit.
alignas(64) uint8_t iq3s_plane[4][512];
#if defined(__GNUC__) && !defined(__clang__)
// This translation unit is compiled with AVX-512 enabled.  Keep support probes and table builders AVX2-safe:
// they can be called before dispatch, and a global table initializer is vectorized with ZMM moves on GCC.
#define STRATA_AVX512_SAFE_INIT \
    __attribute__((target("no-avx512f,no-avx512bw,no-avx512vl,no-avx512dq,no-avx512vnni,no-avx512vbmi"), noinline))
#else
#define STRATA_AVX512_SAFE_INIT
#endif
STRATA_AVX512_SAFE_INIT static bool iq3s_planes_ready() noexcept {
    static const bool ready = [] {
        for (int e = 0; e < 512; ++e)
            for (int b = 0; b < 4; ++b) iq3s_plane[b][e] = (uint8_t) (iq3s_grid[e] >> (8 * b));
        return true;
    }();
    return ready;
}

inline float hsum_float_8_ggml(const __m256 x) {   // ggml-cpu/arch/x86/quants.c hsum_float_8, verbatim
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

// yp[256 i + 64 m + 16 L + j] = y[i].qs[64 L + 16 m + j]: the activations in u_m's order
inline void iq3s_permute_act(const block_q8_K* y, int nb, int8_t* yp) {
    for (int i = 0; i < nb; ++i)
        for (int m = 0; m < 4; ++m)
            for (int L = 0; L < 4; ++L) std::memcpy(yp + 256 * i + 64 * m + 16 * L, y[i].qs + 64 * L + 16 * m, 16);
}

inline float iq3s_row_1t(const uint8_t* row, int nb, const block_q8_K* y, const int8_t* yp) {
    const __m512i zero = _mm512_setzero_si512();
    const __m256i widx = _mm256_setr_epi16(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    const __m512i* T0 = (const __m512i*) iq3s_plane[0];
    const __m512i* T1 = (const __m512i*) iq3s_plane[1];
    const __m512i* T2 = (const __m512i*) iq3s_plane[2];
    const __m512i* T3 = (const __m512i*) iq3s_plane[3];
    __m256 accf = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* b = row + (size_t) i * 110;   // d, qs[64], qh[8], signs[32], scales[4]
        if (prefetch_ahead > 0) {
            _mm_prefetch((const char*) b + prefetch_ahead, _MM_HINT_T0);
            _mm_prefetch((const char*) b + prefetch_ahead + 64, _MM_HINT_T0);
        }
        const __m512i qs = _mm512_loadu_si512((const void*) (b + 2));
        const __mmask64 m7 = _mm512_movepi8_mask(qs);
        const __mmask64 m8 = _cvtu64_mask64(u64(b + 66));
        auto plane = [&](const __m512i* T) {
            const __m512i r0 = _mm512_permutex2var_epi8(_mm512_load_si512(T + 0), qs, _mm512_load_si512(T + 1));
            const __m512i r1 = _mm512_permutex2var_epi8(_mm512_load_si512(T + 2), qs, _mm512_load_si512(T + 3));
            const __m512i r2 = _mm512_permutex2var_epi8(_mm512_load_si512(T + 4), qs, _mm512_load_si512(T + 5));
            const __m512i r3 = _mm512_permutex2var_epi8(_mm512_load_si512(T + 6), qs, _mm512_load_si512(T + 7));
            return _mm512_mask_blend_epi8(m8, _mm512_mask_blend_epi8(m7, r0, r1), _mm512_mask_blend_epi8(m7, r2, r3));
        };
        const __m512i p0 = plane(T0), p1 = plane(T1), p2 = plane(T2), p3 = plane(T3);
        const __m512i t0 = _mm512_unpacklo_epi8(p0, p1), t1 = _mm512_unpackhi_epi8(p0, p1);
        const __m512i t2 = _mm512_unpacklo_epi8(p2, p3), t3 = _mm512_unpackhi_epi8(p2, p3);
        const __m512i u0 = _mm512_unpacklo_epi16(t0, t2), u1 = _mm512_unpackhi_epi16(t0, t2);
        const __m512i u2 = _mm512_unpacklo_epi16(t1, t3), u3 = _mm512_unpackhi_epi16(t1, t3);
        alignas(32) uint64_t sm[4];
        _mm256_store_si256((__m256i*) sm,
                           _mm256_permutexvar_epi16(widx, _mm256_loadu_si256((const __m256i*) (b + 74))));
        const uint8_t s0 = b[106], s1 = b[107], s2 = b[108], s3 = b[109];
        const __m512i sce = scales4(2 * (s0 & 15) + 1, 2 * (s1 & 15) + 1, 2 * (s2 & 15) + 1, 2 * (s3 & 15) + 1);
        const __m512i sco = scales4(2 * (s0 >> 4) + 1, 2 * (s1 >> 4) + 1, 2 * (s2 >> 4) + 1, 2 * (s3 >> 4) + 1);
        const int8_t* a = yp + 256 * i;
        auto part = [&](const __m512i& u, int m, const __m512i& sc) {
            const __m512i yv = _mm512_loadu_si512((const void*) (a + 64 * m));
            const __m512i ys = _mm512_mask_sub_epi8(yv, _cvtu64_mask64(sm[m]), zero, yv);
            return _mm512_madd_epi16(_mm512_maddubs_epi16(u, ys), sc);
        };
        const __m512i lo = _mm512_add_epi32(part(u0, 0, sce), part(u2, 2, sco));   // entries k = 0..3
        const __m512i hi = _mm512_add_epi32(part(u1, 1, sce), part(u3, 3, sco));   // entries k = 4..7
        const __m256i l2 = _mm256_add_epi32(_mm512_castsi512_si256(lo), _mm512_extracti64x4_epi64(lo, 1));
        const __m256i h2 = _mm256_add_epi32(_mm512_castsi512_si256(hi), _mm512_extracti64x4_epi64(hi, 1));
        const __m128i l4 = _mm_add_epi32(_mm256_castsi256_si128(l2), _mm256_extracti128_si256(l2, 1));
        const __m128i h4 = _mm_add_epi32(_mm256_castsi256_si128(h2), _mm256_extracti128_si256(h2, 1));
        const __m256i sumi = _mm256_set_m128i(h4, l4);
        const float d = h2f(u16(b)) * y[i].d;
        accf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), accf);
    }
    return hsum_float_8_ggml(accf);
}

// ---- IQ3_XXS, one token, bitwise ggml-cpu's ggml_vec_dot_iq3_xxs_q8_K AVX2 path (2026-10-15)
// The same byte-plane decode with a 256-entry grid (2 vpermt2b + 1 blend a plane), the sign bytes from the 7-bit
// keven_signs indices with one vpmultishiftqb and one vpermt2b into a table of their sign bits, ggml's lanes,
// FMA order and final 0.25 * hsum.
alignas(64) uint8_t iq3xxs_plane[4][256];
alignas(64) uint8_t ksigns_bits[128];   // ksigns_iq2xs: bit b = the sign of weight b (ggml-cpu's keven_signs_q2xs bytes)
STRATA_AVX512_SAFE_INIT static bool iq3xxs_tables_ready() noexcept {
    static const bool ready = [] {
        for (int e = 0; e < 256; ++e)
            for (int b = 0; b < 4; ++b) iq3xxs_plane[b][e] = (uint8_t) (iq3xxs_grid[e] >> (8 * b));
        for (int i = 0; i < 128; ++i) ksigns_bits[i] = ksigns_iq2xs[i];
        return true;
    }();
    return ready;
}

inline float iq3xxs_row_1t(const uint8_t* row, int nb, const block_q8_K* y, const int8_t* yp) {
    const __m512i zero = _mm512_setzero_si512();
    const __m256i widx = _mm256_setr_epi16(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    // byte offsets 0, 7, 14, 21 of each 32-bit half: the four 7-bit sign indices of a sub-block
    const __m512i msh = _mm512_set1_epi64(0x352E2720150E0700ll);
    const __m512i T7 = _mm512_set1_epi8(127);
    const __m512i sbA = _mm512_load_si512((const void*) ksigns_bits), sbB = _mm512_load_si512((const void*) (ksigns_bits + 64));
    const __m512i* T0 = (const __m512i*) iq3xxs_plane[0];
    const __m512i* T1 = (const __m512i*) iq3xxs_plane[1];
    const __m512i* T2 = (const __m512i*) iq3xxs_plane[2];
    const __m512i* T3 = (const __m512i*) iq3xxs_plane[3];
    __m256 accf = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* b = row + (size_t) i * 98;   // d, qs[64] grid indices, 8 x u32 signs + scale
        if (prefetch_ahead > 0) {
            _mm_prefetch((const char*) b + prefetch_ahead, _MM_HINT_T0);
            _mm_prefetch((const char*) b + prefetch_ahead + 64, _MM_HINT_T0);
        }
        const __m512i qs = _mm512_loadu_si512((const void*) (b + 2));
        const __mmask64 m7 = _mm512_movepi8_mask(qs);
        auto plane = [&](const __m512i* T) {
            const __m512i r0 = _mm512_permutex2var_epi8(_mm512_load_si512(T + 0), qs, _mm512_load_si512(T + 1));
            const __m512i r1 = _mm512_permutex2var_epi8(_mm512_load_si512(T + 2), qs, _mm512_load_si512(T + 3));
            return _mm512_mask_blend_epi8(m7, r0, r1);
        };
        const __m512i p0 = plane(T0), p1 = plane(T1), p2 = plane(T2), p3 = plane(T3);
        const __m512i t0 = _mm512_unpacklo_epi8(p0, p1), t1 = _mm512_unpackhi_epi8(p0, p1);
        const __m512i t2 = _mm512_unpacklo_epi8(p2, p3), t3 = _mm512_unpackhi_epi8(p2, p3);
        const __m512i u0 = _mm512_unpacklo_epi16(t0, t2), u1 = _mm512_unpackhi_epi16(t0, t2);
        const __m512i u2 = _mm512_unpacklo_epi16(t1, t3), u3 = _mm512_unpackhi_epi16(t1, t3);
        // the 32 sign bytes (weights 8j..8j+7 of sub-block sb at byte 4 sb + j) in natural order, then u_m's masks
        const __m256i aux = _mm256_loadu_si256((const __m256i*) (b + 66));
        const __m512i sidx = _mm512_and_si512(_mm512_multishift_epi64_epi8(msh, _mm512_castsi256_si512(aux)), T7);
        const __m512i sbits = _mm512_permutex2var_epi8(sbA, sidx, sbB);
        alignas(32) uint64_t sm[4];
        _mm256_store_si256((__m256i*) sm, _mm256_permutexvar_epi16(widx, _mm512_castsi512_si256(sbits)));
        uint32_t a32[8];
        std::memcpy(a32, b + 66, 32);
        const __m512i sce = scales4(2 * (int) (a32[0] >> 28) + 1, 2 * (int) (a32[2] >> 28) + 1, 2 * (int) (a32[4] >> 28) + 1,
                                    2 * (int) (a32[6] >> 28) + 1);
        const __m512i sco = scales4(2 * (int) (a32[1] >> 28) + 1, 2 * (int) (a32[3] >> 28) + 1, 2 * (int) (a32[5] >> 28) + 1,
                                    2 * (int) (a32[7] >> 28) + 1);
        const int8_t* a = yp + 256 * i;
        auto part = [&](const __m512i& u, int m, const __m512i& sc) {
            const __m512i yv = _mm512_loadu_si512((const void*) (a + 64 * m));
            const __m512i ys = _mm512_mask_sub_epi8(yv, _cvtu64_mask64(sm[m]), zero, yv);
            return _mm512_madd_epi16(_mm512_maddubs_epi16(u, ys), sc);
        };
        const __m512i lo = _mm512_add_epi32(part(u0, 0, sce), part(u2, 2, sco));
        const __m512i hi = _mm512_add_epi32(part(u1, 1, sce), part(u3, 3, sco));
        const __m256i l2 = _mm256_add_epi32(_mm512_castsi512_si256(lo), _mm512_extracti64x4_epi64(lo, 1));
        const __m256i h2 = _mm256_add_epi32(_mm512_castsi512_si256(hi), _mm512_extracti64x4_epi64(hi, 1));
        const __m128i l4 = _mm_add_epi32(_mm256_castsi256_si128(l2), _mm256_extracti128_si256(l2, 1));
        const __m128i h4 = _mm_add_epi32(_mm256_castsi256_si128(h2), _mm256_extracti128_si256(h2, 1));
        const __m256i sumi = _mm256_set_m128i(h4, l4);
        const float d = h2f(u16(b)) * y[i].d;
        accf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), accf);
    }
    return 0.25f * hsum_float_8_ggml(accf);
}

// The sign masks of IQ2_XXS / IQ2_XS / IQ3_XXS come from a 7-bit index whose 8th bit is the parity of the other seven (ksigns_iq2xs[i] =
// i | parity(i) << 7).  The table needs a load and a few shifts and ors a group of eight values; popcount does it for all eight groups
// of 64 values in one vector: measured on Zen 5, one-token IQ2_XXS rows 33 -> 45-50 GB/s (16 threads, DRAM-sized), cache-resident 16.8 -> 13.4 ns a block.
// (AVX512_VPOPCNTDQ + VL: Zen 4, Zen 5, Ice Lake and later; iq512x_supported() asks for it.)
inline __mmask64 sign_mask_from_idx(__m256i si) {
    const __m256i par = _mm256_slli_epi32(_mm256_and_si256(_mm256_popcnt_epi32(si), _mm256_set1_epi32(1)), 7);
    return _cvtu64_mask64((uint64_t) _mm_cvtsi128_si64(_mm256_cvtepi32_epi8(_mm256_or_si256(si, par))));
}
inline __m256i sign_idx_xxs(uint32_t lo4, uint32_t hi4) {   // four 7-bit fields of each of two words -> eight dwords
    const __m256i w = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi32((int) lo4)), _mm_set1_epi32((int) hi4), 1);
    return _mm256_and_si256(_mm256_srlv_epi32(w, _mm256_setr_epi32(0, 7, 14, 21, 0, 7, 14, 21)), _mm256_set1_epi32(127));
}

template <int TY> struct FmtX : Fmt<TY> {};
template <> struct FmtX<16> : Fmt<16> {
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
        const uint32_t a0 = u32(q), a1 = u32(q + 4), b0 = u32(q + 8), b1 = u32(q + 12);
        g = gather ? gather64(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long) ((uint64_t) a0 | ((uint64_t) b0 << 32)))), iq2xxs_grid)
                   : _mm512_set_epi64((long long) iq2xxs_grid[b0 >> 24], (long long) iq2xxs_grid[(b0 >> 16) & 255],
                             (long long) iq2xxs_grid[(b0 >> 8) & 255], (long long) iq2xxs_grid[b0 & 255],
                             (long long) iq2xxs_grid[a0 >> 24], (long long) iq2xxs_grid[(a0 >> 16) & 255],
                             (long long) iq2xxs_grid[(a0 >> 8) & 255], (long long) iq2xxs_grid[a0 & 255]);
        m = sign_mask_from_idx(sign_idx_xxs(a1, b1));
        const int sa = 2 * (int) (a1 >> 28) + 1, sb = 2 * (int) (b1 >> 28) + 1;
        sc = scales4(sa, sa, sb, sb);
    }
};
template <> struct FmtX<17> : Fmt<17> {
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
        uint16_t v[8];
        std::memcpy(v, q, 16);
        g = gather ? gather64(_mm256_and_si256(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) q)), _mm256_set1_epi32(511)), iq2xs_grid)
                   : _mm512_set_epi64((long long) iq2xs_grid[v[7] & 511], (long long) iq2xs_grid[v[6] & 511],
                             (long long) iq2xs_grid[v[5] & 511], (long long) iq2xs_grid[v[4] & 511],
                             (long long) iq2xs_grid[v[3] & 511], (long long) iq2xs_grid[v[2] & 511],
                             (long long) iq2xs_grid[v[1] & 511], (long long) iq2xs_grid[v[0] & 511]);
        m = sign_mask_from_idx(_mm256_srli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) q)), 9));
        const uint8_t s0 = b[66 + 2 * j], s1 = b[66 + 2 * j + 1];
        sc = scales4(2 * (s0 & 15) + 1, 2 * (s0 >> 4) + 1, 2 * (s1 & 15) + 1, 2 * (s1 >> 4) + 1);
    }
};
template <> struct FmtX<18> : Fmt<18> {
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
        g = gather ? _mm512_i32gather_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) q)), iq3xxs_grid, 4)
                   : _mm512_set_epi32((int) iq3xxs_grid[q[15]], (int) iq3xxs_grid[q[14]], (int) iq3xxs_grid[q[13]], (int) iq3xxs_grid[q[12]],
                             (int) iq3xxs_grid[q[11]], (int) iq3xxs_grid[q[10]], (int) iq3xxs_grid[q[9]], (int) iq3xxs_grid[q[8]],
                             (int) iq3xxs_grid[q[7]], (int) iq3xxs_grid[q[6]], (int) iq3xxs_grid[q[5]], (int) iq3xxs_grid[q[4]],
                             (int) iq3xxs_grid[q[3]], (int) iq3xxs_grid[q[2]], (int) iq3xxs_grid[q[1]], (int) iq3xxs_grid[q[0]]);
        const uint32_t a = u32(b + 2 + 64 + 8 * j), c = u32(b + 2 + 64 + 8 * j + 4);
        m = sign_mask_from_idx(sign_idx_xxs(a, c));
        const int sa = 2 * (int) (a >> 28) + 1, sb = 2 * (int) (c >> 28) + 1;
        sc = scales4(sa, sa, sb, sb);
    }
};

// ---- the DeepSeek CPU lane's exact rows (iq512x_rows): the same 64-value decode, but summed as ggml's AVX2 dots sum, so a
// token's row is ggml-cpu's vec_dot bit for bit at any number of tokens: the integer sums of a block fold to ggml's eight lanes
// (low half = the even 32-value chunk, high half = the odd one), the block scale is f16(d) * y.d, eight float lanes accumulate
// across blocks, and K * ggml's hsum comes last.  vpdpwssd is the madd and the add in one.
inline __m256i fold256(__m512i a) { return _mm256_add_epi32(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64(a, 1)); }

inline float hsum8_ggml(__m256 x) {
    __m128 s = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

template <int TY, int NT>
inline void row_dot_x(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) {
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    const __m512i zero = _mm512_setzero_si512();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * FmtX<TY>::bytes;
        if (prefetch_ahead > 0) {
            const uint8_t* ahead = blk + (size_t) prefetch_ahead;
            _mm_prefetch((const char*) ahead, _MM_HINT_T0);
            _mm_prefetch((const char*) ahead + 64, _MM_HINT_T0);
        }
        __m512i acci[NT];
        for (int t = 0; t < NT; ++t) acci[t] = _mm512_setzero_si512();
        for (int j = 0; j < 4; ++j) {
            __m512i g, sc;
            __mmask64 m;
            FmtX<TY>::decode(blk, j, g, m, sc);
            for (int t = 0; t < NT; ++t) {
                const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                const __m512i ys = _mm512_mask_sub_epi8(yv, m, zero, yv);
                acci[t] = _mm512_dpwssd_epi32(acci[t], _mm512_maddubs_epi16(g, ys), sc);
            }
        }
        const float dx = h2f(u16(blk));
        for (int t = 0; t < NT; ++t)
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(fold256(acci[t])), accf[t]);
    }
    for (int t = 0; t < NT; ++t) res[t] = FmtX<TY>::K * hsum8_ggml(accf[t]);
}

template <int TY, int NT>
void dot_rows_x(const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    float res[NT];
    for (int r = r0; r < r1; ++r) {
        row_dot_x<TY, NT>(w + (size_t) r * row_bytes, n / QK_K, y, res);
        for (int t = 0; t < NT; ++t) out[t][r] = res[t];
    }
}

// many tokens an expert (the prompt): signed int8 weights decoded once per block, activations as u8 (q8 + 128, once a call),
// sum(w * q) = sum(w * (q + 128)) - 128 * sum(w) with the second sum once a weight block; tokens in tiles of 16 and rows in
// groups of 8 so the tile's slice of a block and the group's accumulators stay in L1 (the AVX2 form's layout)
template <int TY>
void dot_rows_wide(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int T, float* const* out, int r0, int r1) {
    constexpr int kTile = 16, kRows = 8;
    const int nb = n / QK_K;
    static thread_local std::vector<uint8_t> ubuf;
    static thread_local std::vector<float> accb;
    ubuf.resize((size_t) (T < kTile ? T : kTile) * n);
    accb.resize((size_t) kRows * kTile * 8);
    const __m512i zero = _mm512_setzero_si512(), one8 = _mm512_set1_epi8(1), flip = _mm512_set1_epi8((char) 0x80);
    for (int t0 = 0; t0 < T; t0 += kTile) {
        const int tt = T - t0 < kTile ? T - t0 : kTile;
        const block_q8_K* y[kTile];
        for (int t = 0; t < tt; ++t) {
            y[t] = (const block_q8_K*) act[t0 + t];
            uint8_t* u = ubuf.data() + (size_t) t * n;
            for (int i = 0; i < nb; ++i)
                for (int j = 0; j < 4; ++j)
                    _mm512_storeu_si512((void*) (u + (size_t) i * 256 + 64 * j),
                                        _mm512_xor_si512(_mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j)), flip));
        }
        for (int rg = r0; rg < r1; rg += kRows) {
            const int rr = r1 - rg < kRows ? r1 - rg : kRows;
            for (int k = 0; k < rr * tt; ++k) _mm256_storeu_ps(&accb[(size_t) k * 8], _mm256_setzero_ps());
            for (int i = 0; i < nb; ++i)
                for (int q = 0; q < rr; ++q) {
                    const uint8_t* blk = w + (size_t) (rg + q) * row_bytes + (size_t) i * FmtX<TY>::bytes;
                    if (prefetch_ahead > 0) {
                        _mm_prefetch((const char*) blk + prefetch_ahead, _MM_HINT_T0);
                        _mm_prefetch((const char*) blk + prefetch_ahead + 64, _MM_HINT_T0);
                    }
                    __m512i w8[4], sc[4];
                    __m512i corr = zero;
                    for (int j = 0; j < 4; ++j) {
                        __m512i g, s;
                        __mmask64 m;
                        FmtX<TY>::decode(blk, j, g, m, s);
                        w8[j] = _mm512_mask_sub_epi8(g, m, zero, g);
                        sc[j] = s;
                        corr = _mm512_dpwssd_epi32(corr, _mm512_maddubs_epi16(one8, w8[j]), s);
                    }
                    const __m256i corr128 = _mm256_slli_epi32(fold256(corr), 7);
                    const float dx = h2f(u16(blk));
                    float* accq = &accb[(size_t) q * tt * 8];
                    for (int t = 0; t < tt; ++t) {
                        const uint8_t* u = ubuf.data() + (size_t) t * n + (size_t) i * 256;
                        __m512i a = zero;
                        for (int j = 0; j < 4; ++j)
                            a = _mm512_dpwssd_epi32(a, _mm512_maddubs_epi16(_mm512_loadu_si512((const void*) (u + 64 * j)), w8[j]), sc[j]);
                        const __m256i s = _mm256_sub_epi32(fold256(a), corr128);
                        float* ap = accq + (size_t) t * 8;
                        _mm256_storeu_ps(ap, _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(s), _mm256_loadu_ps(ap)));
                    }
                }
            for (int q = 0; q < rr; ++q)
                for (int t = 0; t < tt; ++t)
                    out[t0 + t][rg + q] = FmtX<TY>::K * hsum8_ggml(_mm256_loadu_ps(&accb[((size_t) q * tt + t) * 8]));
        }
    }
}

template <int TY>
void dot_rows_x_nt(int nt, const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1) {
    switch (nt) {
        case 1: dot_rows_x<TY, 1>(w, row_bytes, n, act, out, r0, r1); break;
        case 2: dot_rows_x<TY, 2>(w, row_bytes, n, act, out, r0, r1); break;
        case 3: dot_rows_x<TY, 3>(w, row_bytes, n, act, out, r0, r1); break;
        case 4: dot_rows_x<TY, 4>(w, row_bytes, n, act, out, r0, r1); break;
        case 5: dot_rows_x<TY, 5>(w, row_bytes, n, act, out, r0, r1); break;
        case 6: dot_rows_x<TY, 6>(w, row_bytes, n, act, out, r0, r1); break;
        default: dot_rows_wide<TY>(w, row_bytes, n, act, nt, out, r0, r1); break;
    }
}


// ---- IQ1_M (29), AVX-512, 1..6 tokens: ggml's dot lane for lane.  The grid indices come out of two pdep (as ggml's BMI2 path), the
// +-1 delta signs out of one pext into an 8-bit mask a 64-value step; the signed grid bytes are split into |g| and a negative mask;
// the delta dot is the pair sums of the activation (made once a call) times +-scale.  d is f16 in the top nibbles of the scales.
inline void iq1m_pre(const block_q8_K* y, int nb, int16_t* p) {
    const __m256i one8 = _mm256_set1_epi8(1);
    for (int i = 0; i < nb; ++i)
        for (int c = 0; c < 8; ++c)
            _mm256_storeu_si256((__m256i*) (p + ((size_t) i * 8 + c) * 16),
                                _mm256_maddubs_epi16(one8, _mm256_loadu_si256((const __m256i*) (y[i].qs + 32 * c))));
}

template <int NT>
void rows_m(const uint8_t* w, size_t rb, int n, const block_q8_K* const* y, const int16_t* const* P, float* const* out, int r0, int r1) {
    const int nb = n / QK_K;
    const __m256i mask = _mm256_set1_epi16(0x7), mone = _mm256_set1_epi16(1), mtwo8 = _mm256_set1_epi8(2);
    const __m256i scales_shift = _mm256_set_epi64x(9, 3, 6, 0);
    const __m512i zero = _mm512_setzero_si512();
    // the 32 scale words a 64-weight step (8 each of chunks 4 it .. 4 it + 3) out of the 16 decoded scales (their order: 4 e + j for
    // shift e, word j): one vpermw a step instead of two vpshufb + adds + an insert
    __m512i sidx[4];
    for (int it = 0; it < 4; ++it)
        sidx[it] = _mm512_set_epi16(12 + it, 12 + it, 12 + it, 12 + it, 12 + it, 12 + it, 12 + it, 12 + it, 4 + it, 4 + it, 4 + it, 4 + it, 4 + it, 4 + it,
                                    4 + it, 4 + it, 8 + it, 8 + it, 8 + it, 8 + it, 8 + it, 8 + it, 8 + it, 8 + it, it, it, it, it, it, it, it, it);
    for (int r = r0; r < r1; ++r) {
        __m256 a1[NT], a2[NT];
        for (int t = 0; t < NT; ++t) a1[t] = a2[t] = _mm256_setzero_ps();
        const uint8_t* row = w + (size_t) r * rb;
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = row + (size_t) i * 56;
            const uint8_t* qs = blk;
            const uint8_t* qh = blk + 32;
            const uint8_t* scb = blk + 48;
            if (prefetch_ahead > 0) {
                _mm_prefetch((const char*) blk + prefetch_ahead, _MM_HINT_T0);
                _mm_prefetch((const char*) blk + prefetch_ahead + 64, _MM_HINT_T0);
            }
            const uint16_t sc0 = u16(scb), sc1 = u16(scb + 2), sc2 = u16(scb + 4), sc3 = u16(scb + 6);
            const uint16_t d16 = (uint16_t) ((sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000));
            __m256i scales = _mm256_set1_epi64x((long long) u64(scb));
            scales = _mm256_srlv_epi64(scales, scales_shift);
            scales = _mm256_add_epi16(_mm256_slli_epi16(_mm256_and_si256(scales, mask), 1), mone);
            const __m512i sctab = _mm512_castsi256_si512(scales);
            __m512i s1[NT], s2[NT];
            for (int t = 0; t < NT; ++t) s1[t] = s2[t] = zero;
            for (int it = 0; it < 4; ++it) {
                const uint32_t qh32 = u32(qh + 4 * it);
                const uint64_t p1 = _pdep_u64(u32(qs + 8 * it), 0x00ff00ff00ff00ffULL) | _pdep_u64(qh32 & 0x7777, 0x0f000f000f000f00ULL);
                const uint64_t p2 = _pdep_u64(u32(qs + 8 * it + 4), 0x00ff00ff00ff00ffULL) | _pdep_u64((qh32 >> 16) & 0x7777, 0x0f000f000f000f00ULL);
                uint16_t ix[8];
                std::memcpy(ix, &p1, 8);
                std::memcpy(ix + 4, &p2, 8);
                const __m512i g = _mm512_set_epi64((long long) iq1s_grid[ix[7]], (long long) iq1s_grid[ix[6]], (long long) iq1s_grid[ix[5]],
                                                   (long long) iq1s_grid[ix[4]], (long long) iq1s_grid[ix[3]], (long long) iq1s_grid[ix[2]],
                                                   (long long) iq1s_grid[ix[1]], (long long) iq1s_grid[ix[0]]);
                const __m512i sc = _mm512_permutexvar_epi16(sidx[it], sctab);
                // the delta sign of each 8-weight group (bit 3 of its qh nibble) negates that group's 4 scale words
                const __mmask32 dneg = (__mmask32) (_pdep_u32(_pext_u32(qh32, 0x88888888u), 0x11111111u) * 15u);
                const __m512i ssc = _mm512_mask_sub_epi16(sc, dneg, zero, sc);
                const __m512i ag = _mm512_abs_epi8(g);
                const __mmask64 gneg = _mm512_movepi8_mask(g);
                for (int t = 0; t < NT; ++t) {
                    const __m512i q8 = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * it));
                    const __m512i pp = _mm512_loadu_si512((const void*) (P[t] + ((size_t) i * 8 + 2 * it) * 16));
                    const __m512i ys = _mm512_mask_sub_epi8(q8, gneg, zero, q8);
                    s1[t] = _mm512_dpwssd_epi32(s1[t], _mm512_maddubs_epi16(ag, ys), sc);
                    s2[t] = _mm512_dpwssd_epi32(s2[t], pp, ssc);
                }
            }
            const float dx = h2f(d16);
            for (int t = 0; t < NT; ++t) {
                const __m256 d = _mm256_set1_ps(y[t][i].d * dx);
                a1[t] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(fold256(s1[t])), a1[t]);
                a2[t] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(fold256(s2[t])), a2[t]);
            }
        }
        for (int t = 0; t < NT; ++t) out[t][r] = hsum8_ggml(a1[t]) + 0.125f * hsum8_ggml(a2[t]);
    }
}

void rows_m_nt(int nt, const uint8_t* w, size_t rb, int n, const void* const* act, float* const* out, int r0, int r1) {
    const int nb = n / QK_K;
    static thread_local std::vector<int16_t> pre;
    for (int t0 = 0; t0 < nt; t0 += 6) {
        const int k = nt - t0 < 6 ? nt - t0 : 6;
        const block_q8_K* y[6];
        const int16_t* P[6];
        float* o[6];
        pre.resize((size_t) k * n);
        for (int t = 0; t < k; ++t) {
            y[t] = (const block_q8_K*) act[t0 + t];
            iq1m_pre(y[t], nb, pre.data() + (size_t) t * n);
            P[t] = pre.data() + (size_t) t * n;
            o[t] = out[t0 + t];
        }
        switch (k) {
            case 1: rows_m<1>(w, rb, n, y, P, o, r0, r1); break;
            case 2: rows_m<2>(w, rb, n, y, P, o, r0, r1); break;
            case 3: rows_m<3>(w, rb, n, y, P, o, r0, r1); break;
            case 4: rows_m<4>(w, rb, n, y, P, o, r0, r1); break;
            case 5: rows_m<5>(w, rb, n, y, P, o, r0, r1); break;
            default: rows_m<6>(w, rb, n, y, P, o, r0, r1); break;
        }
    }
}

}  // namespace

STRATA_AVX512_SAFE_INIT bool iq3xxs_1t_supported() noexcept {
    return iq3s_1t_supported() && iq3xxs_tables_ready();
}

void iq3xxs_gu_rows_1t(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* act, float* ff, int r0,
                       int r1) {
    const block_q8_K* y = (const block_q8_K*) act;
    const int nb = n / QK_K;
    alignas(64) thread_local int8_t yp[16384];
    if (n > 16384) return;
    iq3s_permute_act(y, nb, yp);
    for (int r = r0; r < r1; ++r) {
        const float g = iq3xxs_row_1t(blob + (size_t) r * gu_row, nb, y, yp);
        const float u = iq3xxs_row_1t(blob + up_off + (size_t) r * gu_row, nb, y, yp);
        ff[r] = (g / (1.f + std::exp(-g))) * u;
    }
}

STRATA_AVX512_SAFE_INIT bool iq3s_1t_supported() noexcept {
    static const bool ok = [] {
        unsigned a = 0, b = 0, c = 0, d = 0;
#if defined(_MSC_VER)
        int x[4];
        __cpuidex(x, 7, 0);
        a = (unsigned) x[0]; b = (unsigned) x[1]; c = (unsigned) x[2]; d = (unsigned) x[3];
#else
        __cpuid_count(7, 0, a, b, c, d);
#endif
        return ((b >> 30) & 1u) && ((b >> 16) & 1u) && ((c >> 1) & 1u);   // AVX512BW, F, VBMI
    }();
    return ok && iq3s_planes_ready();
}

void iq3s_gu_rows_1t(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* act, float* ff, int r0,
                     int r1) {
    const block_q8_K* y = (const block_q8_K*) act;
    const int nb = n / QK_K;
    alignas(64) thread_local int8_t yp[16384];
    if (n > 16384) return;
    iq3s_permute_act(y, nb, yp);
    for (int r = r0; r < r1; ++r) {
        const float g = iq3s_row_1t(blob + (size_t) r * gu_row, nb, y, yp);
        const float u = iq3s_row_1t(blob + up_off + (size_t) r * gu_row, nb, y, yp);
        ff[r] = (g / (1.f + std::exp(-g))) * u;
    }
}

void iq3s_rows_1t(const uint8_t* w, size_t row_bytes, int n, const void* act, float* out, int r0, int r1) {
    const block_q8_K* y = (const block_q8_K*) act;
    const int nb = n / QK_K;
    alignas(64) thread_local int8_t yp[16384];
    if (n > 16384) return;
    iq3s_permute_act(y, nb, yp);
    for (int r = r0; r < r1; ++r) out[r] = iq3s_row_1t(w + (size_t) r * row_bytes, nb, y, yp);
}

// ---- STRATA_IQ_FAST=1 (opt-in): the gate/up rows of IQ3_XXS (18), IQ3_S (21) and IQ2_S (22) with a 256-value block decoded
// at once and no scalar table lookup.  The entries of these grids hold few distinct byte values (IQ3_S: odd 1..15; IQ3_XXS:
// 8 values; IQ2_S: 3 values), so an entry packs into one 16-bit word of 4-bit or 2-bit codes and a whole grid into 8 / 16 /
// 32 zmm registers: the indices of a block are looked up by vpermt2b / vpermt2w (128 / 64 entries each) and a blend tree on
// the upper index bits, the codes are spread to bytes by vpmultishiftqb and mapped to the values by one vpshufb.  The scales of the four chunks of
// a block come from one small vector by vpermw, the IQ3_XXS sign masks from popcounts (as FmtX<18>).  The decoded
// magnitudes, sign masks and scales are bit for bit those of Fmt<TY>::decode, and the sums are those of row_dot (several
// tokens) or row_dot_x (one token, the order of ggml-cpu): the rows are bitwise the default kernels' rows.
// Why: MSVC assembles the 8 or 16 scalar lookups of a chunk with ~90 instructions and spills around them; a GTX 1080 Ti
// box with a Ryzen 5 9600X spends a third of a decode window in these rows, compute-bound.
namespace {

alignas(64) uint16_t fast_t22[1024];                                        // IQ2_S: a word of eight 2-bit codes an entry
alignas(64) uint8_t fast_lo18[256], fast_hi18[256], fast_lo21[512], fast_hi21[512];   // IQ3: two bytes of two 4-bit codes an entry
alignas(64) uint8_t fast_lut18[64], fast_lut22[64];

bool fast_cpu_ok() {
#if defined(_MSC_VER)
    int r[4];
    __cpuidex(r, 7, 0);
    const unsigned c = (unsigned) r[2];
#else
    unsigned a, b, c, d;
    __cpuid_count(7, 0, a, b, c, d);
#endif
    // AVX512_VBMI (vpermt2b, vpmultishiftqb), AVX512_BITALG (vpopcntb), AVX512_VPOPCNTDQ: Zen 4 / Zen 5, Ice Lake and later
    return ((c >> 1) & 1u) != 0 && ((c >> 12) & 1u) != 0 && ((c >> 14) & 1u) != 0;
}

// entries of `nval` bytes each -> words of `bits`-bit codes into `out`, the distinct byte values (sorted) into `lut`;
// false when the grid holds more distinct values than the codes can name (another ggml: the default kernels then stay)
template <typename E>
bool fast_pack(const E* grid, int n, int nval, int bits, uint16_t* out, uint8_t* lut) {
    bool seen[256] = {};
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < nval; ++k) seen[(uint8_t) (grid[i] >> (8 * k))] = true;
    uint8_t code[256] = {};
    int nc = 0;
    for (int v = 0; v < 256; ++v)
        if (seen[v]) {
            if (nc >= (1 << bits) || nc >= 16) return false;
            code[v] = (uint8_t) nc;
            for (int lane = 0; lane < 4; ++lane) lut[16 * lane + nc] = (uint8_t) v;
            ++nc;
        }
    for (int i = 0; i < n; ++i) {
        uint16_t w = 0;
        for (int k = 0; k < nval; ++k) w = (uint16_t) (w | (code[(uint8_t) (grid[i] >> (8 * k))] << (bits * k)));
        out[i] = w;
    }
    return true;
}

// Its own function, never inlined: this file is compiled for AVX-512 and the compiler vectorizes these loops, so nothing
// of them may sit in the start-up code below, which every CPU runs (an AVX2-only CPU died there before main()).
STRATA_IQ512_NOINLINE bool fast_tables_build() {
    uint16_t w18[256], w21[512];
    uint8_t lut21[64];
    if (!fast_pack(iq3xxs_grid, 256, 4, 4, w18, fast_lut18)) return false;
    if (!fast_pack(iq2s_grid, 1024, 8, 2, fast_t22, fast_lut22)) return false;
    if (!fast_pack(iq3s_grid, 512, 4, 4, w21, lut21)) return false;
    for (int i = 0; i < 256; ++i) { fast_lo18[i] = (uint8_t) w18[i]; fast_hi18[i] = (uint8_t) (w18[i] >> 8); }
    // IQ3_S: the values themselves as the codes (odd 1..15), so no vpshufb after the lookup
    for (int i = 0; i < 512; ++i) {
        uint16_t w = 0;
        for (int k = 0; k < 4; ++k) {
            const uint32_t b = (iq3s_grid[i] >> (8 * k)) & 0xff;
            if (b > 15) return false;
            w = (uint16_t) (w | (b << (4 * k)));
        }
        fast_lo21[i] = (uint8_t) w;
        fast_hi21[i] = (uint8_t) (w >> 8);
    }
    return true;
}

// runs at start on every CPU: the variable, then the CPU (cpu_avx512_ok: F / BW / VL / VNNI / VBMI, the zmm state enabled
// by the OS, the ISA cap), and only then the tables
const bool fast_on = [] {
    const char* v = std::getenv("STRATA_IQ_FAST");
    if (v == nullptr || std::atoi(v) == 0) return false;
    if (!cpu_avx512_ok() || !fast_cpu_ok()) return false;
    return fast_tables_build();
}();

#define FAST_P(k) _mm512_permutex2var_epi16(_mm512_load_si512(T + 2 * (k)), idx, _mm512_load_si512(T + 2 * (k) + 1))
// 32 word indices -> 32 table words (IQ2_S: 1024 entries, two 512-entry halves)
STRATA_IQ512_FORCEINLINE __m512i fast_lookup9(__m512i idx, const uint16_t* tbl) {
    const __m512i* T = (const __m512i*) tbl;
    const __mmask32 k6 = _mm512_test_epi16_mask(idx, _mm512_set1_epi16(64));
    const __mmask32 k7 = _mm512_test_epi16_mask(idx, _mm512_set1_epi16(128));
    const __mmask32 k8 = _mm512_test_epi16_mask(idx, _mm512_set1_epi16(256));
    const __m512i a0 = _mm512_mask_blend_epi16(k6, FAST_P(0), FAST_P(1));
    const __m512i a1 = _mm512_mask_blend_epi16(k6, FAST_P(2), FAST_P(3));
    const __m512i a2 = _mm512_mask_blend_epi16(k6, FAST_P(4), FAST_P(5));
    const __m512i a3 = _mm512_mask_blend_epi16(k6, FAST_P(6), FAST_P(7));
    const __m512i b0 = _mm512_mask_blend_epi16(k7, a0, a1);
    const __m512i b1 = _mm512_mask_blend_epi16(k7, a2, a3);
    return _mm512_mask_blend_epi16(k8, b0, b1);
}
STRATA_IQ512_FORCEINLINE __m512i fast_lookup10(__m512i idx, const uint16_t* tbl) {
    const __m512i lo = fast_lookup9(idx, tbl);
    const __m512i hi = fast_lookup9(idx, tbl + 512);
    return _mm512_mask_blend_epi16(_mm512_test_epi16_mask(idx, _mm512_set1_epi16(512)), lo, hi);
}
#undef FAST_P

// 64 byte indices (bit 8 of each in `k8`) -> 64 table bytes; the table holds 256 (two pairs) or 512 (four pairs) entries.
// vpermt2b reads index bits 0-6 (bit 6 picks the second table of the pair), bit 7 and `k8` pick the pair.
#define FAST_PB(k) _mm512_permutex2var_epi8(_mm512_load_si512(T + 2 * (k)), idx, _mm512_load_si512(T + 2 * (k) + 1))
STRATA_IQ512_FORCEINLINE __m512i fast_blookup8(__m512i idx, __mmask64 k7, const uint8_t* tbl) {
    const __m512i* T = (const __m512i*) tbl;
    return _mm512_mask_blend_epi8(k7, FAST_PB(0), FAST_PB(1));
}
STRATA_IQ512_FORCEINLINE __m512i fast_blookup9(__m512i idx, __mmask64 k7, __mmask64 k8, const uint8_t* tbl) {
    const __m512i* T = (const __m512i*) tbl;
    const __m512i a0 = _mm512_mask_blend_epi8(k7, FAST_PB(0), FAST_PB(1));
    const __m512i a1 = _mm512_mask_blend_epi8(k7, FAST_PB(2), FAST_PB(3));
    return _mm512_mask_blend_epi8(k8, a0, a1);
}
#undef FAST_PB

// chunk j of a block from the 64 low and 64 high code bytes of its indices: each qword gets (lo, hi) of two indices,
// vpmultishiftqb then puts their eight 4-bit codes in the eight bytes
// Constants of the compiler (constexpr), not filled at start: start-up code of this file runs on every CPU.
struct FastCtl {
    uint8_t pair[4][64];
    uint8_t shift4[64], shift2[64], shift7[32];
    constexpr FastCtl() : pair{}, shift4{}, shift2{}, shift7{} {
        for (int j = 0; j < 4; ++j)
            for (int p = 0; p < 64; ++p) {
                const int q = p / 8, b = p % 8;
                pair[j][p] = (uint8_t) (b < 4 ? (16 * j + 2 * q + (b >> 1)) | ((b & 1) << 6) : 0);
            }
        for (int p = 0; p < 64; ++p) {
            shift4[p] = (uint8_t) (4 * (p % 8));
            shift2[p] = (uint8_t) (2 * (p % 8));
        }
        for (int p = 0; p < 32; ++p) shift7[p] = (uint8_t) (p % 8 < 4 ? 7 * (p % 8) : 32 + 7 * (p % 8 - 4));
    }
};
alignas(64) constexpr FastCtl fast_ctl;   // every member starts on a 64-byte boundary (256, 320, 384)
STRATA_IQ512_FORCEINLINE __m512i fast_codes4(__m512i lo, __m512i hi, int j) {
    const __m512i z = _mm512_permutex2var_epi8(lo, _mm512_load_si512(fast_ctl.pair[j]), hi);
    return _mm512_and_si512(_mm512_multishift_epi64_epi8(_mm512_load_si512(fast_ctl.shift4), z), _mm512_set1_epi8(0x0f));
}
// 8 words of eight 2-bit codes -> 64 bytes
STRATA_IQ512_FORCEINLINE __m512i fast_spread2(__m128i w8) {
    return _mm512_and_si512(_mm512_multishift_epi64_epi8(_mm512_load_si512(fast_ctl.shift2), _mm512_cvtepu16_epi64(w8)), _mm512_set1_epi8(3));
}

// word lanes 0-15 -> word 2j, 16-31 -> word 2j + 1   (a chunk whose two halves carry one scale each)
alignas(64) const uint16_t fast_sc2[4][32] = {
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
    {2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3},
    {4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5},
    {6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7}};
// word lanes 0-7 -> 4j, 8-15 -> 4j + 1, 16-23 -> 4j + 2, 24-31 -> 4j + 3   (IQ2_S: four scales a chunk)
alignas(64) const uint16_t fast_sc4[4][32] = {
    {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3},
    {4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7},
    {8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11},
    {12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13, 14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15}};
alignas(32) const uint8_t fast_qh_shuf[32] = {0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7};
alignas(64) const uint16_t fast_qh_shift[32] = {0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6};

// 2 * nibble + 1 as words: the low nibble of byte i at word 2i, the high nibble at word 2i + 1 (8 bytes -> 16 words)
STRATA_IQ512_FORCEINLINE __m256i fast_nibble_scales(__m128i bytes) {
    const __m128i m4 = _mm_set1_epi8(0x0f);
    const __m128i lo = _mm_and_si128(bytes, m4), hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), m4);
    const __m256i w = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(lo, hi));
    return _mm256_or_si256(_mm256_add_epi16(w, w), _mm256_set1_epi16(1));
}

template <int TY> struct FastFmt;

template <> struct FastFmt<21> {   // IQ3_S: d, qs[64], qh[8], signs[32], scales[4]
    static constexpr int bytes = 110;
    static constexpr float K = 1.0f;
    static STRATA_IQ512_FORCEINLINE void decode_block(const uint8_t* b, __m512i* g, __mmask64* m, __m512i* sc) {
        const __m512i idx = _mm512_loadu_si512((const void*) (b + 2));
        const __mmask64 k7 = _mm512_movepi8_mask(idx), k8 = _cvtu64_mask64(u64(b + 66));
        const __m512i lo = fast_blookup9(idx, k7, k8, fast_lo21), hi = fast_blookup9(idx, k7, k8, fast_hi21);
        g[0] = fast_codes4(lo, hi, 0);
        g[1] = fast_codes4(lo, hi, 1);
        g[2] = fast_codes4(lo, hi, 2);
        g[3] = fast_codes4(lo, hi, 3);
        m[0] = _cvtu64_mask64(u64(b + 74));
        m[1] = _cvtu64_mask64(u64(b + 82));
        m[2] = _cvtu64_mask64(u64(b + 90));
        m[3] = _cvtu64_mask64(u64(b + 98));
        const __m512i s = _mm512_broadcast_i64x4(fast_nibble_scales(_mm_cvtsi32_si128((int) u32(b + 106))));
        sc[0] = _mm512_permutexvar_epi16(_mm512_load_si512(fast_sc2[0]), s);
        sc[1] = _mm512_permutexvar_epi16(_mm512_load_si512(fast_sc2[1]), s);
        sc[2] = _mm512_permutexvar_epi16(_mm512_load_si512(fast_sc2[2]), s);
        sc[3] = _mm512_permutexvar_epi16(_mm512_load_si512(fast_sc2[3]), s);
    }
};

template <> struct FastFmt<18> {   // IQ3_XXS: d, qs[64] grid bytes, 8 x u32 (4 x 7-bit sign index + 4-bit scale)
    static constexpr int bytes = 98;
    static constexpr float K = 0.25f;
    static STRATA_IQ512_FORCEINLINE void decode_block(const uint8_t* b, __m512i* g, __mmask64* m, __m512i* sc) {
        const __m512i idx = _mm512_loadu_si512((const void*) (b + 2));
        const __mmask64 k7 = _mm512_movepi8_mask(idx);
        const __m512i lo = fast_blookup8(idx, k7, fast_lo18), hi = fast_blookup8(idx, k7, fast_hi18);
        const __m512i lut = _mm512_load_si512(fast_lut18);
        g[0] = _mm512_shuffle_epi8(lut, fast_codes4(lo, hi, 0));
        g[1] = _mm512_shuffle_epi8(lut, fast_codes4(lo, hi, 1));
        g[2] = _mm512_shuffle_epi8(lut, fast_codes4(lo, hi, 2));
        g[3] = _mm512_shuffle_epi8(lut, fast_codes4(lo, hi, 3));
        // the 8 sign / scale words: 4 x 7-bit sign index (+ the parity as bit 7, ksigns_iq2xs) and a 4-bit scale each
        const __m256i v = _mm256_loadu_si256((const __m256i*) (b + 66));
        const __m256i si = _mm256_and_si256(_mm256_multishift_epi64_epi8(_mm256_load_si256((const __m256i*) fast_ctl.shift7), v), _mm256_set1_epi8(0x7f));
        const __m256i sg = _mm256_or_si256(si, _mm256_and_si256(_mm256_slli_epi16(_mm256_popcnt_epi8(si), 7), _mm256_set1_epi8((char) 0x80)));
        m[0] = _cvtu64_mask64((uint64_t) _mm256_extract_epi64(sg, 0));
        m[1] = _cvtu64_mask64((uint64_t) _mm256_extract_epi64(sg, 1));
        m[2] = _cvtu64_mask64((uint64_t) _mm256_extract_epi64(sg, 2));
        m[3] = _cvtu64_mask64((uint64_t) _mm256_extract_epi64(sg, 3));
        const __m256i s32 = _mm256_srli_epi32(v, 28);
        const __m128i s16 = _mm256_cvtepi32_epi16(_mm256_or_si256(_mm256_add_epi32(s32, s32), _mm256_set1_epi32(1)));
        const __m512i s = _mm512_broadcast_i32x4(s16);
        sc[0] = _mm512_permutexvar_epi16(_mm512_load_si512(fast_sc2[0]), s);
        sc[1] = _mm512_permutexvar_epi16(_mm512_load_si512(fast_sc2[1]), s);
        sc[2] = _mm512_permutexvar_epi16(_mm512_load_si512(fast_sc2[2]), s);
        sc[3] = _mm512_permutexvar_epi16(_mm512_load_si512(fast_sc2[3]), s);
    }
};

template <> struct FastFmt<22> {   // IQ2_S: d, qs[64] (32 grid bytes, 32 sign bytes), qh[8], scales[8]
    static constexpr int bytes = 82;
    static constexpr float K = 0.125f;
    static STRATA_IQ512_FORCEINLINE void decode_block(const uint8_t* b, __m512i* g, __mmask64* m, __m512i* sc) {
        // the 10-bit indices: the grid byte plus two bits of qh (index i: bits 2 (i % 4) and 2 (i % 4) + 1 of qh[i / 4])
        const __m256i hq = _mm256_shuffle_epi8(_mm256_broadcastq_epi64(_mm_loadl_epi64((const __m128i*) (b + 66))),
                                               _mm256_load_si256((const __m256i*) fast_qh_shuf));
        const __m512i hi = _mm512_and_si512(_mm512_srlv_epi16(_mm512_cvtepu8_epi16(hq), _mm512_load_si512(fast_qh_shift)),
                                            _mm512_set1_epi16(3));
        const __m512i idx = _mm512_or_si512(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*) (b + 2))), _mm512_slli_epi16(hi, 8));
        const __m512i w = fast_lookup10(idx, fast_t22);
        const __m512i lut = _mm512_load_si512(fast_lut22);
        g[0] = _mm512_shuffle_epi8(lut, fast_spread2(_mm512_castsi512_si128(w)));
        g[1] = _mm512_shuffle_epi8(lut, fast_spread2(_mm512_extracti32x4_epi32(w, 1)));
        g[2] = _mm512_shuffle_epi8(lut, fast_spread2(_mm512_extracti32x4_epi32(w, 2)));
        g[3] = _mm512_shuffle_epi8(lut, fast_spread2(_mm512_extracti32x4_epi32(w, 3)));
        m[0] = _cvtu64_mask64(u64(b + 34));
        m[1] = _cvtu64_mask64(u64(b + 42));
        m[2] = _cvtu64_mask64(u64(b + 50));
        m[3] = _cvtu64_mask64(u64(b + 58));
        const __m512i s = _mm512_broadcast_i64x4(fast_nibble_scales(_mm_loadl_epi64((const __m128i*) (b + 74))));
        sc[0] = _mm512_permutexvar_epi16(_mm512_load_si512(fast_sc4[0]), s);
        sc[1] = _mm512_permutexvar_epi16(_mm512_load_si512(fast_sc4[1]), s);
        sc[2] = _mm512_permutexvar_epi16(_mm512_load_si512(fast_sc4[2]), s);
        sc[3] = _mm512_permutexvar_epi16(_mm512_load_si512(fast_sc4[3]), s);
    }
};

// one block: the integer sums of each token (four vpdpwssd; integers, so the order is free)
template <int TY, int NT>
STRATA_IQ512_FORCEINLINE void fast_block(const uint8_t* blk, const block_q8_K* const* y, int i, __m512i* acci) {
    __m512i g[4], sc[4];
    __mmask64 m[4];
    FastFmt<TY>::decode_block(blk, g, m, sc);
    const __m512i zero = _mm512_setzero_si512();
    for (int t = 0; t < NT; ++t) {
        const int8_t* q = y[t][i].qs;
        const __m512i y0 = _mm512_loadu_si512((const void*) q), y1 = _mm512_loadu_si512((const void*) (q + 64));
        const __m512i y2 = _mm512_loadu_si512((const void*) (q + 128)), y3 = _mm512_loadu_si512((const void*) (q + 192));
        __m512i a = _mm512_dpwssd_epi32(zero, _mm512_maddubs_epi16(g[0], _mm512_mask_sub_epi8(y0, m[0], zero, y0)), sc[0]);
        __m512i c = _mm512_dpwssd_epi32(zero, _mm512_maddubs_epi16(g[1], _mm512_mask_sub_epi8(y1, m[1], zero, y1)), sc[1]);
        a = _mm512_dpwssd_epi32(a, _mm512_maddubs_epi16(g[2], _mm512_mask_sub_epi8(y2, m[2], zero, y2)), sc[2]);
        c = _mm512_dpwssd_epi32(c, _mm512_maddubs_epi16(g[3], _mm512_mask_sub_epi8(y3, m[3], zero, y3)), sc[3]);
        acci[t] = _mm512_add_epi32(a, c);
    }
}

// several tokens: the sums of row_dot<TY, NT> (16 float lanes, _mm512_reduce_add_ps)
template <int TY, int NT>
inline void fast_row(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) {
    __m512 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm512_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * FastFmt<TY>::bytes;
        if (prefetch_ahead > 0) {
            const uint8_t* ahead = blk + (size_t) prefetch_ahead;
            _mm_prefetch((const char*) ahead, _MM_HINT_T0);
            _mm_prefetch((const char*) ahead + 64, _MM_HINT_T0);
        }
        __m512i acci[NT];
        fast_block<TY, NT>(blk, y, i, acci);
        const float dx = h2f(u16(blk)) * FastFmt<TY>::K;
        for (int t = 0; t < NT; ++t)
            accf[t] = _mm512_fmadd_ps(_mm512_set1_ps(dx * y[t][i].d), _mm512_cvtepi32_ps(acci[t]), accf[t]);
    }
    for (int t = 0; t < NT; ++t) res[t] = _mm512_reduce_add_ps(accf[t]);
}

// one token in the order of ggml-cpu: the sums of row_dot_x<TY, 1>
template <int TY>
inline float fast_row_x(const uint8_t* row, int nblocks, const block_q8_K* y) {
    __m256 accf = _mm256_setzero_ps();
    const block_q8_K* yp[1] = {y};
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * FastFmt<TY>::bytes;
        if (prefetch_ahead > 0) {
            const uint8_t* ahead = blk + (size_t) prefetch_ahead;
            _mm_prefetch((const char*) ahead, _MM_HINT_T0);
            _mm_prefetch((const char*) ahead + 64, _MM_HINT_T0);
        }
        __m512i acci[1];
        fast_block<TY, 1>(blk, yp, i, acci);
        const float dx = h2f(u16(blk));
        const __m256i folded = _mm256_add_epi32(_mm512_castsi512_si256(acci[0]), _mm512_extracti64x4_epi64(acci[0], 1));
        accf = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[i].d), _mm256_cvtepi32_ps(folded), accf);
    }
    __m128 s = _mm_add_ps(_mm256_extractf128_ps(accf, 1), _mm256_castps256_ps128(accf));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return FastFmt<TY>::K * _mm_cvtss_f32(s);
}

template <int TY, int NT>
void fast_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, float* const* ff, int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    const int nb = n / QK_K;
    float g[NT], u[NT];
    for (int r = r0; r < r1; ++r) {
        fast_row<TY, NT>(blob + (size_t) r * gu_row, nb, y, g);
        fast_row<TY, NT>(blob + up_off + (size_t) r * gu_row, nb, y, u);
        for (int t = 0; t < NT; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
    }
}

template <int TY>
void fast_gu_rows_nt(int nt, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, float* const* ff, int r0, int r1) {
    for (int t0 = 0; t0 < nt; t0 += 4) {   // the sums of a token do not depend on the group it is computed in
        switch (nt - t0 < 4 ? nt - t0 : 4) {
            case 1: fast_gu_rows<TY, 1>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1); break;
            case 2: fast_gu_rows<TY, 2>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1); break;
            case 3: fast_gu_rows<TY, 3>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1); break;
            default: fast_gu_rows<TY, 4>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1); break;
        }
    }
}

template <int TY>
void fast_rows_x1(const uint8_t* w, size_t row_bytes, int n, const void* act, float* out, int r0, int r1) {
    for (int r = r0; r < r1; ++r) out[r] = fast_row_x<TY>(w + (size_t) r * row_bytes, n / QK_K, (const block_q8_K*) act);
}

}  // namespace

bool iq512_fast_on() noexcept { return fast_on; }

void iq512_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1) {
    if (fast_on) {
        switch (type) {
            case 18: fast_gu_rows_nt<18>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); return;
            case 21: fast_gu_rows_nt<21>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); return;
            case 22: fast_gu_rows_nt<22>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); return;
            default: break;
        }
    }
    switch (type) {
        case 16: gu_rows_nt<16>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 17: gu_rows_nt<17>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 18: gu_rows_nt<18>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 21: gu_rows_nt<21>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 22: gu_rows_nt<22>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        default: break;
    }
}

// The linked ggml AVX2 singleton order, for the formats validated against its production dot.
void iq512_reference_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                             const void* const* act, int nt, float* const* ff, int r0, int r1) {
    switch (type) {
        case 18: gu_rows_nt<18, true>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 21: gu_rows_nt<21, true>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 22: gu_rows_nt<22, true>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 23: gu_rows_nt<23, true>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
    }
}

void iq512_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
    switch (type) {
        case 16: dot_rows_nt<16>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 17: dot_rows_nt<17>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 18: dot_rows_nt<18>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 21: dot_rows_nt<21>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 22: dot_rows_nt<22>(nt, w, row_bytes, n, act, out, r0, r1); break;
        default: break;
    }
}

static bool has_vpopcnt() {
    static const bool ok = [] {
#if defined(_MSC_VER)
        int r[4];
        __cpuidex(r, 7, 0);
        return ((r[2] >> 14) & 1) != 0;   // AVX512_VPOPCNTDQ
#else
        unsigned a, b, c, d;
        __cpuid_count(7, 0, a, b, c, d);
        return ((c >> 14) & 1u) != 0;
#endif
    }();
    return ok;
}

bool iq512_gather_on() noexcept { return gather; }

bool iq512x_supported(int type) noexcept {
    return has_vpopcnt() && (type == 16 || type == 17 || type == 18 || type == 21 || type == 22 || type == 29);
}

void iq512x_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                 int r0, int r1) {
    switch (type) {
        case 16: dot_rows_x_nt<16>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 17: dot_rows_x_nt<17>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 18: dot_rows_x_nt<18>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 21: dot_rows_x_nt<21>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 22: dot_rows_x_nt<22>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 23: dot_rows_x_nt<23>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 29: rows_m_nt(nt, w, row_bytes, n, act, out, r0, r1); break;
        default: break;
    }
}

// rdna3 port of #6085: one token's gate/up rows of IQ3_XXS / IQ3_S / IQ2_S through fast_row_x (ggml-cpu's
// order, the same bits as the one-token rows), for native_gu_rows' lone-token path when STRATA_IQ_FAST=1
bool iq512_fast_gu_rows_1t(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* act, float* ff,
                           int r0, int r1) {
    if (!fast_on || (type != 18 && type != 21 && type != 22)) return false;
    const block_q8_K* y = (const block_q8_K*) act;
    const int nb = n / QK_K;
    for (int r = r0; r < r1; ++r) {
        float g, u;
        switch (type) {
            case 18: g = fast_row_x<18>(blob + (size_t) r * gu_row, nb, y); u = fast_row_x<18>(blob + up_off + (size_t) r * gu_row, nb, y); break;
            case 21: g = fast_row_x<21>(blob + (size_t) r * gu_row, nb, y); u = fast_row_x<21>(blob + up_off + (size_t) r * gu_row, nb, y); break;
            default: g = fast_row_x<22>(blob + (size_t) r * gu_row, nb, y); u = fast_row_x<22>(blob + up_off + (size_t) r * gu_row, nb, y); break;
        }
        ff[r] = (g / (1.f + std::exp(-g))) * u;
    }
    return true;
}

// ---- gate + up in ONE pass over the activations (the idea of PR 5243's row_gu_dot, bsorensen110): the weights of the two rows are decoded side by
// side and each token's 64 activation bytes are loaded once and applied to both.  The sums are ggml's AVX2 dot's (the integer lanes folded to eight,
// f16 scale times y.d, eight float lanes, its hsum, K last), so a token's gate and up are ggml-cpu's vec_dot bit for bit at any token count: the
// same bits as the one-token path of native_expert.cpp (which runs ggml's dot), and the 2+ token rows differ from the 16-lane i-quant rows by
// rounding only.  The sign masks of IQ2_XXS / IQ2_XS / IQ3_XXS come from VPOPCNTDQ (FmtX).
namespace {

template <int TY, int NT>
void gu_fused(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, float* const* ff, int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    const int nb = n / QK_K;
    const __m512i zero = _mm512_setzero_si512();
    for (int r = r0; r < r1; ++r) {
        const uint8_t* gr = blob + (size_t) r * gu_row;
        const uint8_t* ur = blob + up_off + (size_t) r * gu_row;
        __m256 ag[NT], au[NT];
        for (int t = 0; t < NT; ++t) ag[t] = au[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* gb = gr + (size_t) i * FmtX<TY>::bytes;
            const uint8_t* ub = ur + (size_t) i * FmtX<TY>::bytes;
            if (prefetch_ahead > 0) {
                _mm_prefetch((const char*) gb + prefetch_ahead, _MM_HINT_T0);
                _mm_prefetch((const char*) gb + prefetch_ahead + 64, _MM_HINT_T0);
                _mm_prefetch((const char*) ub + prefetch_ahead, _MM_HINT_T0);
                _mm_prefetch((const char*) ub + prefetch_ahead + 64, _MM_HINT_T0);
            }
            __m512i ig[NT], iu[NT];
            for (int t = 0; t < NT; ++t) ig[t] = iu[t] = zero;
            for (int j = 0; j < 4; ++j) {
                __m512i gg, gs, ug, us;
                __mmask64 gm, um;
                FmtX<TY>::decode(gb, j, gg, gm, gs);
                FmtX<TY>::decode(ub, j, ug, um, us);
                for (int t = 0; t < NT; ++t) {
                    const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                    ig[t] = _mm512_dpwssd_epi32(ig[t], _mm512_maddubs_epi16(gg, _mm512_mask_sub_epi8(yv, gm, zero, yv)), gs);
                    iu[t] = _mm512_dpwssd_epi32(iu[t], _mm512_maddubs_epi16(ug, _mm512_mask_sub_epi8(yv, um, zero, yv)), us);
                }
            }
            const float dg = h2f(u16(gb)), du = h2f(u16(ub));
            for (int t = 0; t < NT; ++t) {
                const float yd = y[t][i].d;
                ag[t] = _mm256_fmadd_ps(_mm256_set1_ps(dg * yd), _mm256_cvtepi32_ps(fold256(ig[t])), ag[t]);
                au[t] = _mm256_fmadd_ps(_mm256_set1_ps(du * yd), _mm256_cvtepi32_ps(fold256(iu[t])), au[t]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float g = FmtX<TY>::K * hsum8_ggml(ag[t]), u = FmtX<TY>::K * hsum8_ggml(au[t]);
            ff[t][r] = (g / (1.f + std::exp(-g))) * u;
        }
    }
}

template <int TY>
void gu_fused_nt(int nt, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, float* const* ff, int r0, int r1) {
    switch (nt) {
        case 1: gu_fused<TY, 1>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 2: gu_fused<TY, 2>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 3: gu_fused<TY, 3>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 4: gu_fused<TY, 4>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        default:
            for (int t0 = 0; t0 < nt; t0 += 4) {
                const int k = nt - t0 < 4 ? nt - t0 : 4;
                gu_fused_nt<TY>(k, blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1);
            }
    }
}

}  // namespace

bool iq512f_supported(int type) noexcept { return has_vpopcnt() && (type == 16 || type == 17 || type == 18 || type == 21 || type == 22); }

void iq512_fused_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                         float* const* ff, int r0, int r1) {
    switch (type) {
        case 16: gu_fused_nt<16>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 17: gu_fused_nt<17>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 18: gu_fused_nt<18>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 21: gu_fused_nt<21>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 22: gu_fused_nt<22>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        default: break;
    }
}

// ---- Q5_0 (6) down rows in 512-bit lanes: two 32-value blocks a vector, the weights of a block pair decoded once for
// every token.  The arithmetic is ggml-cpu's AVX2 dot, order for order: per block the 8 integer lanes (values 4l .. 4l+3 of the
// block, one vpdpbusd lane each), converted, scaled by f16(dx) * f16(dy) and fused into ONE eight-lane float accumulator in block order,
// hsum last: a token's row is ggml-cpu's dot bit for bit.  An odd block count ends on a 256-bit block.  (An IQ4_NL version of the same
// shape measured 5-11% SLOWER than iq4nl256_down_rows on Zen 4 at 2-4 tokens and was dropped.)
namespace {

inline __m512i pair_q8_0(const block_q8_0* a, const block_q8_0* b) {
    return _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*) a->qs)),
                              _mm256_loadu_si256((const __m256i*) b->qs), 1);
}

// 32 signed weights of a Q5_0 block: the nibble (low plane, then high plane) minus 16 where the fifth bit is clear
inline __m256i q50_weights(const block_q5_0* x) {
    const __m128i bits = _mm_loadu_si128((const __m128i*) x->qs);
    const __m128i m4 = _mm_set1_epi8(0x0f);
    const __m256i nib = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(bits, m4)), _mm_and_si128(_mm_srli_epi16(bits, 4), m4), 1);
    uint32_t qh;
    std::memcpy(&qh, x->qh, 4);
    return _mm256_mask_sub_epi8(nib, (__mmask32) ~qh, nib, _mm256_set1_epi8(16));
}

template <int NT>
void qd_rows(const uint8_t* w, size_t row_bytes, int n, const block_q8_0* const* y, float* const* out, int r0, int r1) {
    constexpr size_t kBlk = sizeof(block_q5_0);
    const int nb = n / 32;
    const int pf = prefetch_ahead;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * row_bytes;
        __m256 acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
        int ib = 0;
        for (; ib + 1 < nb; ib += 2) {
            const uint8_t* b0 = row + (size_t) ib * kBlk;
            if (pf > 0) { _mm_prefetch((const char*) b0 + pf, _MM_HINT_T0); _mm_prefetch((const char*) b0 + pf + 64, _MM_HINT_T0); }
            const __m512i wq = _mm512_inserti64x4(_mm512_castsi256_si512(q50_weights((const block_q5_0*) b0)), q50_weights((const block_q5_0*) (b0 + kBlk)), 1);
            const float d0 = h2f(((const block_q5_0*) b0)->d);
            const float d1 = h2f(((const block_q5_0*) (b0 + kBlk))->d);
            const __m512i aw = _mm512_abs_epi8(wq);
            const __mmask64 neg = _mm512_movepi8_mask(wq);
            for (int t = 0; t < NT; ++t) {
                const __m512i yv = pair_q8_0(&y[t][ib], &y[t][ib + 1]);
                const __m512i p = _mm512_dpbusd_epi32(_mm512_setzero_si512(), aw, _mm512_mask_sub_epi8(yv, neg, _mm512_setzero_si512(), yv));
                const __m256 lo = _mm256_cvtepi32_ps(_mm512_castsi512_si256(p));
                const __m256 hi = _mm256_cvtepi32_ps(_mm512_extracti64x4_epi64(p, 1));
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d0 * h2f(y[t][ib].d)), lo, acc[t]);
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d1 * h2f(y[t][ib + 1].d)), hi, acc[t]);
            }
        }
        if (ib < nb) {
            const uint8_t* b0 = row + (size_t) ib * kBlk;
            const __m256i wq = q50_weights((const block_q5_0*) b0);
            const float d0 = h2f(((const block_q5_0*) b0)->d);
            for (int t = 0; t < NT; ++t) {
                const __m256i yv = _mm256_loadu_si256((const __m256i*) y[t][ib].qs);
                const __m256i p = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_abs_epi8(wq), _mm256_sign_epi8(yv, wq));
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d0 * h2f(y[t][ib].d)), _mm256_cvtepi32_ps(p), acc[t]);
            }
        }
        for (int t = 0; t < NT; ++t) out[t][r] = hsum8_ggml(acc[t]);
    }
}

void qd_rows_nt(int nt, const uint8_t* w, size_t row_bytes, int n, const void* const* hq, float* const* out, int r0, int r1) {
    const block_q8_0* y[8];
    for (int t = 0; t < nt; ++t) y[t] = (const block_q8_0*) hq[t];
    switch (nt) {
        case 1: qd_rows<1>(w, row_bytes, n, y, out, r0, r1); break;
        case 2: qd_rows<2>(w, row_bytes, n, y, out, r0, r1); break;
        case 3: qd_rows<3>(w, row_bytes, n, y, out, r0, r1); break;
        case 4: qd_rows<4>(w, row_bytes, n, y, out, r0, r1); break;
        default:
            for (int t0 = 0; t0 < nt; t0 += 4) {
                const int k = nt - t0 < 4 ? nt - t0 : 4;
                qd_rows_nt(k, w, row_bytes, n, hq + t0, out + t0, r0, r1);
            }
    }
}

}  // namespace

void q50_512_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt, float* const* out, int r0, int r1) {
    qd_rows_nt(nt, w, row_bytes, n, hq, out, r0, r1);
}

}  // namespace strata::kernels::cpu

// ======== helpers of the IQ2_S one-token kernel below, 2026-11-17 ========
#define GGML_CPU_FP16_TO_FP32_LOCAL(h) _cvtsh_ss((unsigned short) (h))   // exact (F16C)
namespace strata::kernels::cpu {
namespace {
STRATA_AVX512_SAFE_INIT bool iq2s_cpu_ok() noexcept {
    static const bool ok = [] {
        unsigned a = 0, b = 0, c = 0, d = 0;
#if defined(_MSC_VER)
        int x[4];
        __cpuidex(x, 7, 0);
        a = (unsigned) x[0]; b = (unsigned) x[1]; c = (unsigned) x[2]; d = (unsigned) x[3];
#else
        __cpuid_count(7, 0, a, b, c, d);
#endif
        return ((b >> 16) & 1u) && ((b >> 30) & 1u) && ((b >> 31) & 1u) && ((c >> 1) & 1u);   // AVX512 F, BW, VL, VBMI
    }();
    return ok;
}
}  // namespace
}  // namespace strata::kernels::cpu

// ======== IQ2_S x Q8_K, one token (gate/up of the IQ2_S layers), 2026-11-17 ========
// ggml-cpu's IQ2_S dot (x86: its AVX2 path) reads the 8 KB grid with one scalar load per 8 weights, ~6 GB/s per core.
// Every grid byte is 0x08, 0x19 or 0x2b, so an entry is 8 two-bit codes (16 bits); the codes are kept as two 1 KB byte
// planes and looked up 64 at a time (a gate row's and an up row's 32 groups of a superblock) with vpermt2b over eight
// 128-byte tables, then expanded with vpmultishiftqb + vpshufb.  The rest is ggml's arithmetic: the same 8 int32 lanes
// per superblock (exact integer sums), fma(d, lane, accumf) in superblock order, hsum_float_8, x 0.125 - bit for bit.
namespace strata::kernels::cpu {
namespace {
inline float iq2s_hsum8(const __m256 x) {   // ggml's hsum_float_8, the same adds in the same order
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

struct Iq2sPlanes {
    alignas(64) uint8_t lo[1024];   // codes of bytes 0-3 of entry e (2 bits each)
    alignas(64) uint8_t hi[1024];   // codes of bytes 4-7
    bool ok = false;
};
const Iq2sPlanes& iq2s_planes() {
    static const Iq2sPlanes P = [] {
        Iq2sPlanes p;
        p.ok = true;
        for (int e = 0; e < 1024; ++e) {
            const uint64_t v = iq2s_grid[e];
            uint8_t lo = 0, hi = 0;
            for (int k = 0; k < 8; ++k) {
                const uint8_t b = (uint8_t) (v >> (8 * k));
                const int c = b == 0x08 ? 0 : b == 0x19 ? 1 : b == 0x2b ? 2 : -1;
                if (c < 0) p.ok = false;
                if (k < 4) lo |= (uint8_t) ((c & 3) << (2 * k));
                else hi |= (uint8_t) ((c & 3) << (2 * (k - 4)));
            }
            p.lo[e] = lo;
            p.hi[e] = hi;
        }
        return p;
    }();
    return P;
}

// 32 group indices of one superblock as 16-bit lanes: qs[g] | ((qh[g/4] >> 2*(g%4)) & 3) << 8
inline __m512i iq2s_idx(const block_iq2_s& x) {
    alignas(64) static const uint16_t qh_sel_b[32] = {0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3,
                                                      4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7};
    alignas(64) static const uint16_t qh_sh_b[32] = {0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6,
                                                     0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6};
    const __m512i qsw = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*) x.qs));
    const __m512i qhw = _mm512_permutexvar_epi16(_mm512_load_si512(qh_sel_b),
                                                 _mm512_castsi256_si512(_mm256_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*) x.qh))));
    return _mm512_or_si512(qsw, _mm512_slli_epi16(_mm512_and_si512(_mm512_srlv_epi16(qhw, _mm512_load_si512(qh_sh_b)),
                                                                   _mm512_set1_epi16(3)), 8));
}

// the 16 scales (2 * nibble + 1) of a superblock as int16 lanes 0..15
inline __m512i iq2s_scales(const block_iq2_s& x) {
    uint64_t sc8;
    std::memcpy(&sc8, x.scales, 8);
    const __m128i sb = _mm_cvtsi64_si128((long long) sc8);
    const __m128i lo = _mm_and_si128(sb, _mm_set1_epi8(0xf)), hi = _mm_and_si128(_mm_srli_epi16(sb, 4), _mm_set1_epi8(0xf));
    return _mm512_castsi256_si512(_mm256_add_epi16(_mm256_slli_epi16(_mm256_cvtepu8_epi16(_mm_unpacklo_epi8(lo, hi)), 1),
                                                   _mm256_set1_epi16(1)));
}

// Byte layout of a superblock pair's 64 lookups (gate g, up u; lane j = 0..3, byte k = 0..15 of the lane):
//   k < 8:  gate entry 2j + (k >> 2) + 8 (k & 3)        k >= 8: up entry 2j + ((k - 8) >> 2) + 8 ((k - 8) & 3)
// so that vpunpcklbw / vpunpckhbw of the two looked-up code planes give, per row, the 16-bit entry of group q + 8w
// at word w of qword q, and vpmultishiftqb reads chunk p's 64 codes straight from word p of every qword (no gather).
// Constants of the compiler (constexpr), not filled at start.
struct Iq2sCtl {
    uint8_t perm[64];       // vpermt2b: the pair's grid bytes (table 1 = gate qs, table 2 = up qs) into that layout
    uint8_t qh_rot[64];     // vpmultishiftqb over (qh_g, qh_u) qwords: group e's two qh bits to bits 1-2
    uint8_t codes[4][64];   // vpmultishiftqb: chunk p = word p of each qword, code j at bits 16p + 2j
    uint8_t scales[4][64];  // vpshufb over the 16 scale bytes (broadcast to the lanes): chunk p's 32 int16 scale lanes
    constexpr Iq2sCtl() : perm{}, qh_rot{}, codes{}, scales{} {
        for (int b = 0; b < 64; ++b) {
            const int j = b >> 4, k = b & 15, kk = k & 7;
            const int e = 2 * j + (kk >> 2) + 8 * (kk & 3);
            perm[b] = (uint8_t) ((k < 8 ? 0 : 64) + e);
            qh_rot[b] = (uint8_t) ((2 * e - 1) & 63);
        }
        for (int p = 0; p < 4; ++p)
            for (int b = 0; b < 64; ++b) {
                codes[p][b] = (uint8_t) (16 * p + 2 * (b & 7));
                scales[p][b] = (uint8_t) ((b & 1) ? 0x80 : 4 * p + (b >> 4));   // word lanes 8j..8j+7 take scale 4p + j
            }
    }
};

// the 16 scales (2 * nibble + 1) of a superblock as bytes 0..15, in every 128-bit lane (vpshufb source)
inline __m512i iq2s_scale_bytes(const block_iq2_s& x) {
    uint64_t sc8;
    std::memcpy(&sc8, x.scales, 8);
    const __m128i sb = _mm_cvtsi64_si128((long long) sc8);
    const __m128i lo = _mm_and_si128(sb, _mm_set1_epi8(0xf)), hi = _mm_and_si128(_mm_srli_epi16(sb, 4), _mm_set1_epi8(0xf));
    const __m128i s = _mm_unpacklo_epi8(lo, hi);
    return _mm512_broadcast_i32x4(_mm_or_si128(_mm_add_epi8(s, s), _mm_set1_epi8(1)));
}
alignas(64) constexpr Iq2sCtl iq2s_ctl;

// gate . a and up . a of one row pair, ggml's order
inline void iq2s_pair_1t(const uint8_t* grow, const uint8_t* urow, int nb, const block_q8_K* y, float& go, float& uo) {
    const Iq2sPlanes& P = iq2s_planes();
    alignas(64) static const uint16_t sc_idx_b[4][32] = {
        {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3},
        {4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7},
        {8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11},
        {12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13, 14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15}};
    // expansion control: output qword q of group-block b takes lookup b+q's lo code byte (table 1) and hi (table 2)
    alignas(64) static uint8_t ex_b[8][64];
    alignas(64) static const uint8_t lut_b[16] = {0x08, 0x19, 0x2b, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    static const bool ex_init = [] {
        for (int b = 0; b < 8; ++b)
            for (int q = 0; q < 8; ++q)
                for (int k = 0; k < 8; ++k) ex_b[b][8 * q + k] = k == 0 ? (uint8_t) (8 * b + q) : k == 1 ? (uint8_t) (64 + 8 * b + q) : 0;
        return true;
    }();
    (void) ex_init;
    const __m512i shifts = _mm512_set1_epi64(0x0e0c0a0806040200LL);
    const __m512i m3 = _mm512_set1_epi8(3), m7f = _mm512_set1_epi16(0x7f);
    const __m512i lut = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i*) lut_b));
    const block_iq2_s* xg = (const block_iq2_s*) grow;
    const block_iq2_s* xu = (const block_iq2_s*) urow;
    __m256 accg = _mm256_setzero_ps(), accu = _mm256_setzero_ps();
#if defined(_MSC_VER) && !defined(__clang__)
    // two superblocks per pass of the tables with named registers (L0/H0, L1/H1), no lambda and no register
    // arrays: MSVC kept those in memory (Zen 5, MSVC 19.44: 186-201 us per expert, ggml 143-163; this form 102-103 -
    // MozgiDev's rewrite on Niko1221/Strata#6085).  The per-superblock arithmetic is unchanged, so the bits are.
    const __m512i zero = _mm512_setzero_si512();
#define STRATA_IQ2S_SPLIT(i_, i7_, h3_) \
    { \
        const __m512i ig = iq2s_idx(xg[i_]), iu = iq2s_idx(xu[i_]); \
        i7_ = _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi16_epi8(_mm512_and_si512(ig, m7f))), \
                                 _mm512_cvtepi16_epi8(_mm512_and_si512(iu, m7f)), 1); \
        h3_ = _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi16_epi8(_mm512_srli_epi16(ig, 7))), \
                                 _mm512_cvtepi16_epi8(_mm512_srli_epi16(iu, 7)), 1); \
    }
#define STRATA_IQ2S_BLOCK(i_, L_, H_) \
    { \
        const int i = i_; \
        const __m512i L = L_, H = H_; \
        const float dg = GGML_CPU_FP16_TO_FP32_LOCAL(xg[i].d) * y[i].d; \
        const float du = GGML_CPU_FP16_TO_FP32_LOCAL(xu[i].d) * y[i].d; \
        const __m512i scg = iq2s_scales(xg[i]), scu = iq2s_scales(xu[i]); \
        const uint8_t* sgn_g = xg[i].qs + QK_K / 8; \
        const uint8_t* sgn_u = xu[i].qs + QK_K / 8; \
        __m512i ag = _mm512_setzero_si512(), au = _mm512_setzero_si512(); \
        for (int p = 0; p < 4; ++p) { \
            const __m512i q8 = _mm512_loadu_si512((const void*) (y[i].qs + 64 * p)); \
            const __m512i sidx = _mm512_load_si512(sc_idx_b[p]); \
            uint64_t sg, su; \
            std::memcpy(&sg, sgn_g + 8 * p, 8); \
            std::memcpy(&su, sgn_u + 8 * p, 8); \
            const __m512i wg = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_multishift_epi64_epi8(shifts, \
                                   _mm512_permutex2var_epi8(L, _mm512_load_si512(ex_b[p]), H)), m3)); \
            const __m512i wu = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_multishift_epi64_epi8(shifts, \
                                   _mm512_permutex2var_epi8(L, _mm512_load_si512(ex_b[4 + p]), H)), m3)); \
            const __m512i dg8 = _mm512_maddubs_epi16(wg, _mm512_mask_sub_epi8(q8, (__mmask64) sg, _mm512_setzero_si512(), q8)); \
            const __m512i du8 = _mm512_maddubs_epi16(wu, _mm512_mask_sub_epi8(q8, (__mmask64) su, _mm512_setzero_si512(), q8)); \
            ag = _mm512_add_epi32(ag, _mm512_madd_epi16(dg8, _mm512_permutexvar_epi16(sidx, scg))); \
            au = _mm512_add_epi32(au, _mm512_madd_epi16(du8, _mm512_permutexvar_epi16(sidx, scu))); \
        } \
        accg = _mm256_fmadd_ps(_mm256_set1_ps(dg), _mm256_cvtepi32_ps(_mm256_add_epi32(_mm512_castsi512_si256(ag), _mm512_extracti64x4_epi64(ag, 1))), accg); \
        accu = _mm256_fmadd_ps(_mm256_set1_ps(du), _mm256_cvtepi32_ps(_mm256_add_epi32(_mm512_castsi512_si256(au), _mm512_extracti64x4_epi64(au, 1))), accu); \
    }
    for (int i2 = 0; i2 < nb; i2 += 2) {
        const bool two = i2 + 1 < nb;
        __m512i i7a, h3a, i7b = zero, h3b = zero;
        STRATA_IQ2S_SPLIT(i2, i7a, h3a)
        if (two) STRATA_IQ2S_SPLIT(i2 + 1, i7b, h3b)
        __m512i L0 = i7a, H0 = i7a, L1 = i7b, H1 = i7b;
            const __mmask64 m0 = _mm512_cmpeq_epi8_mask(h3a, kk), m1 = _mm512_cmpeq_epi8_mask(h3b, kk);
            L0 = _mm512_mask2_permutex2var_epi8(la, L0, m0, lb);
            H0 = _mm512_mask2_permutex2var_epi8(ha, H0, m0, hb);
            L1 = _mm512_mask2_permutex2var_epi8(la, L1, m1, lb);
            H1 = _mm512_mask2_permutex2var_epi8(ha, H1, m1, hb);
        STRATA_IQ2S_BLOCK(i2, L0, H0)
        if (two) STRATA_IQ2S_BLOCK(i2 + 1, L1, H1)
#undef STRATA_IQ2S_SPLIT
#undef STRATA_IQ2S_BLOCK
#else
    // GCC / Clang: the eight tables are walked once per batch of superblocks (128 lookups a batch), the indices built
    // as bytes in the Iq2sCtl layout: one vpermt2b over the pair's grid bytes (bit 7 stays - vpermt2b reads bits 0-6),
    // the slice (bits 7-9 of ggml's index) from vpmultishiftqb over the qh qwords and bit 7 of the grid byte.
    // Named registers, no array and no lambda: with `Ls[j]`/`Hs[j]` GCC 15 put the batch's two code planes on the
    // stack and read them back through a runtime `j` (four 64-byte stores and two indexed loads a batch) - the same
    // reason the MSVC branch above is written this way.
    const __m512i m6 = _mm512_set1_epi8(6), m1 = _mm512_set1_epi8(1);
    // the pair's 64 grid bytes in the Iq2sCtl layout (v_) and their 8-slice selector (h3_)
#define STRATA_IQ2S_IDX(i_, v_, h3_) \
    { \
        const int ii = (i_); \
        v_ = _mm512_permutex2var_epi8(_mm512_loadu_si512((const void*) xg[ii].qs), _mm512_load_si512(iq2s_ctl.perm), \
                                      _mm512_loadu_si512((const void*) xu[ii].qs)); \
        const __m128i qh2 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*) xg[ii].qh), \
                                               _mm_loadl_epi64((const __m128i*) xu[ii].qh)); \
        const __m512i ms = _mm512_multishift_epi64_epi8(_mm512_load_si512(iq2s_ctl.qh_rot), _mm512_broadcast_i32x4(qh2)); \
        /* slice = (qh bits << 1) | grid bit 7:  (ms & 6) | (v >> 7 & 1) */ \
        h3_ = _mm512_ternarylogic_epi32(_mm512_and_si512(ms, m6), _mm512_srli_epi16(v_, 7), m1, 0xF8); \
    }
    // one superblock's two code planes take slice k's 128 bytes
#define STRATA_IQ2S_ROW(L_, H_, h3_) \
    { \
        const __mmask64 m = _mm512_cmpeq_epi8_mask(h3_, kk); \
        L_ = _mm512_mask2_permutex2var_epi8(la, L_, m, lb); \
        H_ = _mm512_mask2_permutex2var_epi8(ha, H_, m, hb); \
    }
    // the eight slices, loaded once for every row of the batch
#define STRATA_IQ2S_PASS(...) \
    for (int k = 0; k < 8; ++k) { \
        const __m512i la = _mm512_load_si512(P.lo + 128 * k), lb = _mm512_load_si512(P.lo + 128 * k + 64); \
        const __m512i ha = _mm512_load_si512(P.hi + 128 * k), hb = _mm512_load_si512(P.hi + 128 * k + 64); \
        const __m512i kk = _mm512_set1_epi8((char) k); \
        __VA_ARGS__ \
    }
#define STRATA_IQ2S_ARITH(i_, L_, H_) \
    { \
        const int ii = (i_); \
        /* the rows' 16-bit entries: word w of qword q = group q + 8w (gate from the lanes' low halves, up from the high) */ \
        const __m512i eg = _mm512_unpacklo_epi8(L_, H_), eu = _mm512_unpackhi_epi8(L_, H_); \
        const float dg = GGML_CPU_FP16_TO_FP32_LOCAL(xg[ii].d) * y[ii].d; \
        const float du = GGML_CPU_FP16_TO_FP32_LOCAL(xu[ii].d) * y[ii].d; \
        const __m512i sbg = iq2s_scale_bytes(xg[ii]), sbu = iq2s_scale_bytes(xu[ii]); \
        const uint8_t* sgn_g = xg[ii].qs + QK_K / 8; \
        const uint8_t* sgn_u = xu[ii].qs + QK_K / 8; \
        __m512i ag = _mm512_setzero_si512(), au = _mm512_setzero_si512(); \
        for (int p = 0; p < 4; ++p) { \
            const __m512i q8 = _mm512_loadu_si512((const void*) (y[ii].qs + 64 * p)); \
            const __m512i sp = _mm512_load_si512(iq2s_ctl.scales[p]);   /* in-lane vpshufb instead of vpermw */ \
            const __m512i cp = _mm512_load_si512(iq2s_ctl.codes[p]); \
            uint64_t sg, su; \
            std::memcpy(&sg, sgn_g + 8 * p, 8); \
            std::memcpy(&su, sgn_u + 8 * p, 8); \
            const __m512i wg = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_multishift_epi64_epi8(cp, eg), m3)); \
            const __m512i wu = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_multishift_epi64_epi8(cp, eu), m3)); \
            const __m512i dg8 = _mm512_maddubs_epi16(wg, _mm512_mask_sub_epi8(q8, (__mmask64) sg, _mm512_setzero_si512(), q8)); \
            const __m512i du8 = _mm512_maddubs_epi16(wu, _mm512_mask_sub_epi8(q8, (__mmask64) su, _mm512_setzero_si512(), q8)); \
            /* vpdpwssd: ggml's madd and the add in one (the same int32 lane sums - integers, no saturation: |dg8| <= 11008, */ \
            /* scale <= 31, four chunks) */ \
            ag = _mm512_dpwssd_epi32(ag, dg8, _mm512_shuffle_epi8(sbg, sp)); \
            au = _mm512_dpwssd_epi32(au, du8, _mm512_shuffle_epi8(sbu, sp)); \
        } \
        accg = _mm256_fmadd_ps(_mm256_set1_ps(dg), _mm256_cvtepi32_ps(_mm256_add_epi32(_mm512_castsi512_si256(ag), _mm512_extracti64x4_epi64(ag, 1))), accg); \
        accu = _mm256_fmadd_ps(_mm256_set1_ps(du), _mm256_cvtepi32_ps(_mm256_add_epi32(_mm512_castsi512_si256(au), _mm512_extracti64x4_epi64(au, 1))), accu); \
    }
    int i = 0;
    for (; i + 2 <= nb; i += 2) {
        __m512i v0, h30, v1, h31;
        STRATA_IQ2S_IDX(i, v0, h30)
        STRATA_IQ2S_IDX(i + 1, v1, h31)
        __m512i L0 = v0, H0 = v0, L1 = v1, H1 = v1;
        STRATA_IQ2S_PASS(STRATA_IQ2S_ROW(L0, H0, h30) STRATA_IQ2S_ROW(L1, H1, h31))
        STRATA_IQ2S_ARITH(i, L0, H0)
        STRATA_IQ2S_ARITH(i + 1, L1, H1)
    }
    for (; i < nb; ++i) {
        __m512i v0, h30;
        STRATA_IQ2S_IDX(i, v0, h30)
        __m512i L0 = v0, H0 = v0;
        STRATA_IQ2S_PASS(STRATA_IQ2S_ROW(L0, H0, h30))
        STRATA_IQ2S_ARITH(i, L0, H0)
    }
#undef STRATA_IQ2S_IDX
#undef STRATA_IQ2S_ROW
#undef STRATA_IQ2S_PASS
#undef STRATA_IQ2S_ARITH
#endif
    go = 0.125f * iq2s_hsum8(accg);
    uo = 0.125f * iq2s_hsum8(accu);
}
}  // namespace

bool iq2s_1t_supported() noexcept { return iq2s_cpu_ok() && iq2s_planes().ok; }

void iq2s_gu_rows_1t(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* act, float* ff, int r0,
                     int r1) {
    const block_q8_K* y = (const block_q8_K*) act;
    const int nb = n / QK_K;
    for (int r = r0; r < r1; ++r) {
        float g, u;
        iq2s_pair_1t(blob + (size_t) r * gu_row, blob + up_off + (size_t) r * gu_row, nb, y, g, u);
        ff[r] = (g / (1.f + std::exp(-g))) * u;
    }
}

void iq2s_pair_rows_1t(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* act, float* g_out,
                       float* u_out, int r0, int r1) {
    const block_q8_K* y = (const block_q8_K*) act;
    const int nb = n / QK_K;
    for (int r = r0; r < r1; ++r)
        iq2s_pair_1t(blob + (size_t) r * gu_row, blob + up_off + (size_t) r * gu_row, nb, y, g_out[r], u_out[r]);
}

// ---- IQ4_NL down rows (type 20) in 512-bit lanes, against Q8_0 activations.
// One token: bit for bit ggml-cpu's ggml_vec_dot_iq4_nl_q8_0 (its x86 AVX2 path): block 2k in lanes 0-7 (ggml's
// accum1), block 2k+1 in lanes 8-15 (accum2), fma(d_y * d_x, float(lane)), then hsum_float_8(accum1 + accum2).
// Several tokens: bit for bit iq4nl256_down_rows (iq_avx2_rows.inl iq4nl_rows): two rows per register (row r in lanes
// 0-7, row r+1 in 8-15), each row one 8-lane accumulator over its blocks in order, then iq_avx2's hsum8.
// Each int32 lane is the same integer as ggml's (sum of 4 products w*y): the codebook is looked up as w + 128 (u8)
// and vpdpbusd starts from -128 * (the lane's 4 y), computed once per call - Zen 4 runs a zmm op as two 256-bit
// halves (and loads one zmm a cycle), so what pays is fewer vector operations and fewer 64-byte loads a block, not the
// width: no abs/sign per block, unmasked loads inside a quad of 4 blocks (72 bytes), one vpermb (vpermi2b for two
// rows) for a block pair's nibbles and one more for the codebook, several blocks' scales converted and multiplied by
// d_y at once, the y side read once for two rows, both rows' horizontal sums in one register.
#if defined(_MSC_VER) && !defined(__clang__)
#define STRATA_IQ512_FORCEINLINE __forceinline   // MSVC leaves it a call otherwise, with the accumulators spilled around it
#else
#define STRATA_IQ512_FORCEINLINE inline __attribute__((always_inline))
#endif
namespace {
// ggml-cpu's hsum_float_8(accum1 + accum2) of two rows at once (a, b = their 16-lane accumulators): element 0 = row
// a's sum, element 8 = row b's.  The same additions in the same order, lane-parallel.
STRATA_IQ512_FORCEINLINE __m512 iq4nl_ggml_hsum8x2(__m512 a, __m512 b) {
    __m512 s = _mm512_add_ps(_mm512_shuffle_f32x4(a, b, _MM_SHUFFLE(1, 0, 1, 0)), _mm512_shuffle_f32x4(a, b, _MM_SHUFFLE(3, 2, 3, 2)));
    s = _mm512_add_ps(_mm512_shuffle_f32x4(s, s, _MM_SHUFFLE(2, 3, 0, 1)), s);
    s = _mm512_add_ps(s, _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(s), _mm512_castps_pd(s))));
    return _mm512_add_ps(s, _mm512_movehdup_ps(s));
}
// iq_avx2.cpp's hsum8 of lanes 0-7 (-> element 0) and of lanes 8-15 (-> element 8); its two hadds as movehdup / unpackhi
STRATA_IQ512_FORCEINLINE __m512 iq4nl_avx2_hsum8x2(__m512 v) {
    __m512 s = _mm512_add_ps(v, _mm512_shuffle_f32x4(v, v, _MM_SHUFFLE(2, 3, 0, 1)));
    s = _mm512_add_ps(s, _mm512_movehdup_ps(s));
    return _mm512_add_ps(s, _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(s), _mm512_castps_pd(s))));
}
inline void iq4nl_rows_ahead(const uint8_t* p, size_t bytes) {
    if (prefetch_ahead <= 0) return;
    for (size_t o = 0; o < bytes; o += 64) _mm_prefetch((const char*) p + prefetch_ahead + o, _MM_HINT_T0);
}
inline __m512i iq4nl_tbl128() {   // kvalues_iq4nl + 128 as u8, in every 128-bit lane
    return _mm512_xor_si512(_mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) kvalues_iq4nl)), _mm512_set1_epi8((char) 0x80));
}
// vpermb index for 64 nibble bytes [a 0-15, a 0-15, b 0-15, b 0-15]: block a's 16 qs bytes start at source byte `a`,
// block b's at `b` (vpermi2b: 64 + the byte in the second source)
inline __m512i iq4nl_idx2(int a, int b) {
    alignas(64) uint8_t v[64];
    for (int i = 0; i < 16; ++i) v[i] = v[16 + i] = (uint8_t) (a + i), v[32 + i] = v[48 + i] = (uint8_t) (b + i);
    return _mm512_load_si512(v);
}
inline __m512i iq4nl_idx_ps(int a, int b) {   // vpermps index [a x 8, b x 8]
    return _mm512_inserti64x4(_mm512_set1_epi32(a), _mm256_set1_epi32(b), 1);
}
// 64 nibble bytes (the high-nibble halves still unshifted) -> 64 codebook values + 128
STRATA_IQ512_FORCEINLINE __m512i iq4nl_lookup(__m512i n, __m512i tbl) {
    n = _mm512_mask_srli_epi16(n, 0xFF00FF00u, n, 4);   // bytes 16-31 and 48-63: the high nibbles
    return _mm512_permutexvar_epi8(n, tbl);   // vpermb reads index bits 0-5 and the table repeats every 16: no mask
}
STRATA_IQ512_FORCEINLINE __m512i iq4nl_corr(__m512i yy) {   // -128 * (4 y a lane)
    return _mm512_sub_epi32(_mm512_setzero_si512(), _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_set1_epi8((char) 0x80), yy));
}
constexpr int kIq4nlMaxPairs = 64;   // one token: n_ff up to 4096 (larger: ggml / AVX-2 paths)
constexpr int kIq4nlMtStack = 32;    // several tokens: n_ff up to 1024 keeps its y side on the stack

struct Iq4nl1tK {
    __m512i tbl, n0, n1, w8, ip[4];
};
// one block pair of one row: n = its 64 nibble bytes, d = [d_a x 8, d_b x 8] (d_x * d_y)
STRATA_IQ512_FORCEINLINE __m512 iq4nl512_1t_pair(__m512 acc, __m512i n, __m512i tbl, __m512i cr, __m512i yy, __m512 d) {
    return _mm512_fmadd_ps(d, _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(cr, iq4nl_lookup(n, tbl), yy)), acc);
}
// R rows at once (each its own accumulator, the row's order kept; the y side is loaded once for them).  An octet =
// 8 blocks = 144 bytes a step, as two quads of 72: a quad's first pair is read at its byte 0, the second at byte 8 (its
// blocks at 28 and 46), so every 64-byte load stays inside the row and needs no mask.  The octet's eight scales (words
// 0, 9, 18, 27 of bytes 0-63 and 4, 13, 22, 31 of bytes 64-127) are converted and multiplied by d_y as one ymm, then a
// vpermps a pair puts [d_a x 8, d_b x 8] in place.  Then a quad, then a masked pair, if the row has them.
template <int R>
STRATA_IQ512_FORCEINLINE void iq4nl512_1t_group(const uint8_t* row, size_t row_bytes, int np, const __m512i* yy,
                                                const __m512i* cr, const float* dyf, const Iq4nl1tK& c, float* out) {
    __m512 acc[R];
    for (int i = 0; i < R; ++i) acc[i] = _mm512_setzero_ps();
    int k = 0;
    for (; k + 4 <= np; k += 4) {
        __m512i c0 = cr[k], c1 = cr[k + 1], c2 = cr[k + 2], c3 = cr[k + 3];
        __m512i y0 = yy[k], y1 = yy[k + 1], y2 = yy[k + 2], y3 = yy[k + 3];
        const __m256 dy = _mm256_loadu_ps(dyf + 2 * k);
        for (int i = 0; i < R; ++i) {
            const uint8_t* p = row + (size_t) i * row_bytes + (size_t) k * 2 * sizeof(block_iq4_nl);
            __m512i s0 = _mm512_loadu_si512(p);
            const __m512 d = _mm512_castps256_ps512(_mm256_mul_ps(
                dy, _mm256_cvtph_ps(_mm512_castsi512_si128(_mm512_permutex2var_epi16(s0, c.w8, _mm512_loadu_si512(p + 64))))));
            acc[i] = iq4nl512_1t_pair(acc[i], _mm512_permutexvar_epi8(c.n0, s0), c.tbl, c0, y0, _mm512_permutexvar_ps(c.ip[0], d));
            acc[i] = iq4nl512_1t_pair(acc[i], _mm512_permutexvar_epi8(c.n1, _mm512_loadu_si512(p + 8)), c.tbl, c1, y1,
                                      _mm512_permutexvar_ps(c.ip[1], d));
            acc[i] = iq4nl512_1t_pair(acc[i], _mm512_permutexvar_epi8(c.n0, _mm512_loadu_si512(p + 72)), c.tbl, c2, y2,
                                      _mm512_permutexvar_ps(c.ip[2], d));
            acc[i] = iq4nl512_1t_pair(acc[i], _mm512_permutexvar_epi8(c.n1, _mm512_loadu_si512(p + 80)), c.tbl, c3, y3,
                                      _mm512_permutexvar_ps(c.ip[3], d));
        }
    }
    if (k + 2 <= np) {
        __m512i c0 = cr[k], c1 = cr[k + 1], y0 = yy[k], y1 = yy[k + 1];
        const __m128 dy = _mm_loadu_ps(dyf + 2 * k);
        for (int i = 0; i < R; ++i) {
            const uint8_t* p = row + (size_t) i * row_bytes + (size_t) k * 2 * sizeof(block_iq4_nl);
            __m512i s0 = _mm512_loadu_si512(p);
            const __m512 d = _mm512_castps128_ps512(
                _mm_mul_ps(dy, _mm_cvtph_ps(_mm512_castsi512_si128(_mm512_permutexvar_epi16(c.w8, s0)))));
            acc[i] = iq4nl512_1t_pair(acc[i], _mm512_permutexvar_epi8(c.n0, s0), c.tbl, c0, y0, _mm512_permutexvar_ps(c.ip[0], d));
            acc[i] = iq4nl512_1t_pair(acc[i], _mm512_permutexvar_epi8(c.n1, _mm512_loadu_si512(p + 8)), c.tbl, c1, y1,
                                      _mm512_permutexvar_ps(c.ip[1], d));
        }
        k += 2;
    }
    if (k < np) {   // an odd pair count: the row's last 36 bytes, masked
        const __m128 dy = _mm_loadu_ps(dyf + 2 * k);
        for (int i = 0; i < R; ++i) {
            const uint8_t* p = row + (size_t) i * row_bytes + (size_t) k * 2 * sizeof(block_iq4_nl);
            const __m512i s0 = _mm512_maskz_loadu_epi8((1ull << 36) - 1, p);
            const __m512 d = _mm512_castps128_ps512(
                _mm_mul_ps(dy, _mm_cvtph_ps(_mm512_castsi512_si128(_mm512_permutexvar_epi16(c.w8, s0)))));
            acc[i] = iq4nl512_1t_pair(acc[i], _mm512_permutexvar_epi8(c.n0, s0), c.tbl, cr[k], yy[k], _mm512_permutexvar_ps(c.ip[0], d));
        }
    }
    for (int i = 0; i + 1 < R; i += 2) {
        const __m512 h = iq4nl_ggml_hsum8x2(acc[i], acc[i + 1]);
        _mm_store_ss(out + i, _mm512_castps512_ps128(h));
        _mm_store_ss(out + i + 1, _mm512_extractf32x4_ps(h, 2));
    }
    if (R & 1) out[R - 1] = hsum8_ggml(_mm256_add_ps(_mm512_castps512_ps256(acc[R - 1]), _mm512_extractf32x8_ps(acc[R - 1], 1)));
}

STRATA_IQ512_FORCEINLINE void iq4nl512_rows_1t_any(const uint8_t* w, size_t row_bytes, int nb, const block_q8_0* y, float* out,
                                                   int r0, int r1) {
    const int np = nb / 2;
    const Iq4nl1tK c = {iq4nl_tbl128(), iq4nl_idx2(2, 20), iq4nl_idx2(30, 48),
                        _mm512_zextsi128_si512(_mm_setr_epi16(0, 9, 18, 27, 32 + 4, 32 + 13, 32 + 22, 32 + 31)),
                        {iq4nl_idx_ps(0, 1), iq4nl_idx_ps(2, 3), iq4nl_idx_ps(4, 5), iq4nl_idx_ps(6, 7)}};
    __m512i yy[kIq4nlMaxPairs], cr[kIq4nlMaxPairs];
    float dyf[2 * kIq4nlMaxPairs + 8];   // d_y a block, zeros behind the last
    for (int k = 0; k < np; ++k) {
        yy[k] = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*) y[2 * k].qs)),
                                   _mm256_loadu_si256((const __m256i*) y[2 * k + 1].qs), 1);
        cr[k] = iq4nl_corr(yy[k]);
    }
    for (int ib = 0; ib < nb + 8; ++ib) dyf[ib] = ib < nb ? h2f(y[ib].d) : 0.0f;
    int r = r0;
    for (; r + 2 <= r1; r += 2) {
        const uint8_t* row = w + (size_t) r * row_bytes;
        iq4nl_rows_ahead(row, 2 * row_bytes);
        iq4nl512_1t_group<2>(row, row_bytes, np, yy, cr, dyf, c, out + r);
    }
    if (r < r1) {
        const uint8_t* row = w + (size_t) r * row_bytes;
        iq4nl_rows_ahead(row, row_bytes);
        iq4nl512_1t_group<1>(row, row_bytes, np, yy, cr, dyf, c, out + r);
    }
}

void iq4nl512_rows_1t(const uint8_t* w, size_t row_bytes, int nb, const block_q8_0* y, float* out, int r0, int r1) {
    // n_ff 640 in packed rows (Flash-Next's down projection): the loop counts as constants
    if (nb == 20 && row_bytes == 20 * sizeof(block_iq4_nl)) iq4nl512_rows_1t_any(w, 20 * sizeof(block_iq4_nl), 20, y, out, r0, r1);
    else iq4nl512_rows_1t_any(w, row_bytes, nb, y, out, r0, r1);
}

// one block of two rows for NT tokens: n = its 64 nibble bytes, d[t] = [d_x * d_y of the quad's 4 blocks: row a | row b]
template <int NT>
STRATA_IQ512_FORCEINLINE void iq4nl512_mt_block(__m512* acc, __m512i n, __m512i tbl, const __m512* d, __m512i pi,
                                                const __m512i* v, size_t vstep) {
    const __m512i q = iq4nl_lookup(n, tbl);
    for (int t = 0; t < NT; ++t, v += vstep)
        acc[t] = _mm512_fmadd_ps(_mm512_permutexvar_ps(pi, d[t]), _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(v[1], q, v[0])), acc[t]);
}

// Two rows a register, a quad = 4 blocks = 72 bytes a step: one 64-byte load a row holds the quad's blocks 0-2 and its
// four scales, a second one at byte 8 the block 3; vpermi2b places a block of both rows, vpermi2w their eight scales.
template <int NT>
void iq4nl512_rows_mt(const uint8_t* w, size_t row_bytes, int nb, const block_q8_0* const* y, float* const* out,
                      int r0, int r1) {
    const int nq = (nb + 3) / 4;
    // per token and block: y broadcast to both halves, its correction (yv); per token and quad: d_y of its four blocks,
    // twice (dyv).  No allocation a call (the pool's tasks are row ranges): the stack, a thread_local buffer above it.
    __m512i ys[NT * kIq4nlMtStack * 2];
    __m256 ds[NT * ((kIq4nlMtStack + 3) / 4)];
    __m512i* yv = ys;
    __m256* dyv = ds;
    if (nb > kIq4nlMtStack) {
        static thread_local std::vector<uint8_t> buf;
        buf.resize((size_t) NT * nb * 2 * sizeof(__m512i) + (size_t) NT * nq * sizeof(__m256) + 64);
        yv = (__m512i*) (((uintptr_t) buf.data() + 63) & ~(uintptr_t) 63);
        dyv = (__m256*) (yv + (size_t) NT * nb * 2);
    }
    for (int t = 0; t < NT; ++t) {
        for (int ib = 0; ib < nb; ++ib) {
            const __m512i v = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*) y[t][ib].qs));
            yv[((size_t) t * nb + ib) * 2] = v;
            yv[((size_t) t * nb + ib) * 2 + 1] = iq4nl_corr(v);
        }
        for (int iq = 0; iq < nq; ++iq) {
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int i = 0; i < 4 && iq * 4 + i < nb; ++i) d[i] = h2f(y[t][iq * 4 + i].d);
            dyv[(size_t) t * nq + iq] = _mm256_broadcast_ps((const __m128*) d);
        }
    }
    const size_t vstep = (size_t) nb * 2;
    const __m512i tbl = iq4nl_tbl128();   // the constants after the allocations: gcc keeps them in registers
    const __m512i n0 = iq4nl_idx2(2, 66), n1 = iq4nl_idx2(20, 84), n2 = iq4nl_idx2(38, 102), n3 = iq4nl_idx2(48, 112);
    const __m512i p0 = iq4nl_idx_ps(0, 4), p1 = iq4nl_idx_ps(1, 5), p2 = iq4nl_idx_ps(2, 6), p3 = iq4nl_idx_ps(3, 7);
    const __m512i wi = _mm512_zextsi128_si512(_mm_setr_epi16(0, 9, 18, 27, 32, 41, 50, 59));
    for (int r = r0; r < r1; r += 2) {
        const bool two = r + 1 < r1;
        const uint8_t* ra = w + (size_t) r * row_bytes;
        const uint8_t* rb = two ? ra + row_bytes : ra;   // a lone last row: computed twice, the copy dropped
        iq4nl_rows_ahead(ra, two ? 2 * row_bytes : row_bytes);
        __m512 acc[NT], d[NT];
        for (int t = 0; t < NT; ++t) acc[t] = _mm512_setzero_ps();
        const __m512i* v = yv;
        const __m256* dy = dyv;
        const uint8_t *pa = ra, *pb = rb;
        for (int iq = 0; iq < nb / 4; ++iq, v += 8, ++dy, pa += 4 * sizeof(block_iq4_nl), pb += 4 * sizeof(block_iq4_nl)) {
            const __m512i la = _mm512_loadu_si512(pa), lb = _mm512_loadu_si512(pb);
            const __m256 dx = _mm256_cvtph_ps(_mm512_castsi512_si128(_mm512_permutex2var_epi16(la, wi, lb)));
            for (int t = 0; t < NT; ++t) d[t] = _mm512_castps256_ps512(_mm256_mul_ps(dx, dy[(size_t) t * nq]));
            iq4nl512_mt_block<NT>(acc, _mm512_permutex2var_epi8(la, n0, lb), tbl, d, p0, v, vstep);
            iq4nl512_mt_block<NT>(acc, _mm512_permutex2var_epi8(la, n1, lb), tbl, d, p1, v + 2, vstep);
            iq4nl512_mt_block<NT>(acc, _mm512_permutex2var_epi8(la, n2, lb), tbl, d, p2, v + 4, vstep);
            iq4nl512_mt_block<NT>(acc, _mm512_permutex2var_epi8(_mm512_loadu_si512(pa + 8), n3, _mm512_loadu_si512(pb + 8)), tbl,
                                  d, p3, v + 6, vstep);
        }
        if (const int m = nb % 4) {   // 1-3 blocks left: one masked load a row holds them
            const __mmask64 k = (1ull << (m * sizeof(block_iq4_nl))) - 1;
            const __m512i la = _mm512_maskz_loadu_epi8(k, pa), lb = _mm512_maskz_loadu_epi8(k, pb);
            const __m256 dx = _mm256_cvtph_ps(_mm512_castsi512_si128(_mm512_permutex2var_epi16(la, wi, lb)));
            for (int t = 0; t < NT; ++t) d[t] = _mm512_castps256_ps512(_mm256_mul_ps(dx, dy[(size_t) t * nq]));
            iq4nl512_mt_block<NT>(acc, _mm512_permutex2var_epi8(la, n0, lb), tbl, d, p0, v, vstep);
            if (m > 1) iq4nl512_mt_block<NT>(acc, _mm512_permutex2var_epi8(la, n1, lb), tbl, d, p1, v + 2, vstep);
            if (m > 2) iq4nl512_mt_block<NT>(acc, _mm512_permutex2var_epi8(la, n2, lb), tbl, d, p2, v + 4, vstep);
        }
        for (int t = 0; t < NT; ++t) {
            const __m512 h = iq4nl_avx2_hsum8x2(acc[t]);
            _mm_store_ss(out[t] + r, _mm512_castps512_ps128(h));
            if (two) _mm_store_ss(out[t] + r + 1, _mm512_extractf32x4_ps(h, 2));
        }
    }
}
}  // namespace

bool iq4nl512_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt, bool multi,
                        float* const* out, int r0, int r1) {
    const int nb = n / QK4_NL;
    if (n % QK4_NL != 0 || (!multi && (nb % 2 != 0 || nb / 2 > kIq4nlMaxPairs))) return false;   // ggml's odd last block: a scalar tail
    const block_q8_0* const* y = (const block_q8_0* const*) hq;
    if (!multi) {
        for (int t = 0; t < nt; ++t) iq4nl512_rows_1t(w, row_bytes, nb, y[t], out[t], r0, r1);
        return true;
    }
    for (int t0 = 0; t0 < nt; t0 += 8) {   // the weights are decoded once for up to 8 tokens (the pool's MAXT)
        switch (nt - t0 < 8 ? nt - t0 : 8) {
            case 1: iq4nl512_rows_mt<1>(w, row_bytes, nb, y + t0, out + t0, r0, r1); break;
            case 2: iq4nl512_rows_mt<2>(w, row_bytes, nb, y + t0, out + t0, r0, r1); break;
            case 3: iq4nl512_rows_mt<3>(w, row_bytes, nb, y + t0, out + t0, r0, r1); break;
            case 4: iq4nl512_rows_mt<4>(w, row_bytes, nb, y + t0, out + t0, r0, r1); break;
            case 5: iq4nl512_rows_mt<5>(w, row_bytes, nb, y + t0, out + t0, r0, r1); break;
            case 6: iq4nl512_rows_mt<6>(w, row_bytes, nb, y + t0, out + t0, r0, r1); break;
            case 7: iq4nl512_rows_mt<7>(w, row_bytes, nb, y + t0, out + t0, r0, r1); break;
            default: iq4nl512_rows_mt<8>(w, row_bytes, nb, y + t0, out + t0, r0, r1); break;
        }
    }
    return true;
}
}  // namespace strata::kernels::cpu
