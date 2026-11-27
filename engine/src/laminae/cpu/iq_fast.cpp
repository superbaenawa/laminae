// src/laminae/cpu/iq_fast.cpp - the layer's one-token CPU expert kernels and the opt-in STRATA_IQ_FAST rows.
//
// What used to sit inside src/kernels/cpu/iq_avx512.cpp:
//   - IQ3_S and IQ3_XXS gate/up rows for one token through 4 byte planes (vpermt2b) instead of the scalar grid
//     lookups, bit for bit ggml-cpu's AVX2 vec_dot;
//   - IQ2_S gate/up rows for one token with the grid as 2-bit code planes, a gate and an up row's 64 groups per
//     lookup, bit for bit ggml-cpu's AVX2 vec_dot;
//   - STRATA_IQ_FAST=1 (opt-in): the gate/up rows of types 18, 21 and 22 with in-register grid lookups, for one
//     token and for several, bit for bit the default 512-bit kernels' rows;
//   - IQ4_NL down rows in 512-bit lanes, bit for bit ggml-cpu's dot at one token and iq4nl256_down_rows from two.
//
// The arithmetic is unchanged from that file: the helpers it shares with the upstream kernels (h2f / u32 / u16 / u64,
// prefetch_ahead, scales4) are copied here verbatim rather than exported, so the upstream translation unit keeps
// its own and stays what upstream wrote.  The copies read the same environment variable and compute the same values.
//
// The translation unit is compiled with the AVX-512 flags of src/kernels/cpu/iq_avx512.cpp plus -mavx512bitalg (the
// IQ3_XXS sign parity of the IQ_FAST rows uses vpopcntb), see cmake/laminae.cmake.  Nothing here runs before the
// CPU has been probed: the start-up code below is kept AVX2-safe on purpose (STRATA_AVX512_SAFE_INIT).
#include "strata/laminae/iq_fast.hpp"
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

namespace strata::laminae {

using strata::kernels::cpu::cpu_avx512_ok;

namespace {
#if defined(_MSC_VER) && !defined(__clang__)
#define STRATA_IQ512_FORCEINLINE __forceinline   // MSVC leaves it a call otherwise, with the accumulators spilled around it
#define STRATA_IQ512_NOINLINE __declspec(noinline)
#else
#define STRATA_IQ512_FORCEINLINE inline __attribute__((always_inline))
#define STRATA_IQ512_NOINLINE __attribute__((noinline))
#endif

// ---- copies of the file-local helpers of src/kernels/cpu/iq_avx512.cpp (that file keeps its own)

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }
inline uint32_t u32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint16_t u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint64_t u64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }

// E-2: software prefetch distance in bytes (STRATA_IQ_PREFETCH; 0 = off): -2-3% gate/up time on IQ3_S decode
// (the rows are read at ~30 GB/s by 6 cores, near what DDR5 with 4 KB pages gives: the pool is memory-bound)
const int prefetch_ahead = [] {
    const char* v = std::getenv("STRATA_IQ_PREFETCH");
    return v ? std::atoi(v) : 2048;
}();

// ggml-cpu's hsum_float_8 (the same adds in the same order)
inline float hsum8_ggml(__m256 x) {
    __m128 s = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

// lanes 0-7 -> s0, 8-15 -> s1, 16-23 -> s2, 24-31 -> s3 (int16 lanes of a maddubs result: two values each)
inline __m512i scales4(int s0, int s1, int s2, int s3) {
    const __m512i idx = _mm512_set_epi16(3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1,
                                         0, 0, 0, 0, 0, 0, 0, 0);
    const uint64_t packed = (uint64_t) (uint16_t) s0 | ((uint64_t) (uint16_t) s1 << 16) |
                            ((uint64_t) (uint16_t) s2 << 32) | ((uint64_t) (uint16_t) s3 << 48);
    return _mm512_permutexvar_epi16(idx, _mm512_set1_epi64((long long) packed));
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

// rdna3 port of upstream 6085: one token's gate/up rows of IQ3_XXS / IQ3_S / IQ2_S through fast_row_x (ggml-cpu's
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


}  // namespace strata::laminae

// ======== helpers of the IQ2_S one-token kernel below, 2026-11-17 ========
#define GGML_CPU_FP16_TO_FP32_LOCAL(h) _cvtsh_ss((unsigned short) (h))   // exact (F16C)
namespace strata::laminae {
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
}  // namespace strata::laminae

// ======== IQ2_S x Q8_K, one token (gate/up of the IQ2_S layers), 2026-11-17 ========
// ggml-cpu's IQ2_S dot (x86: its AVX2 path) reads the 8 KB grid with one scalar load per 8 weights, ~6 GB/s per core.
// Every grid byte is 0x08, 0x19 or 0x2b, so an entry is 8 two-bit codes (16 bits); the codes are kept as two 1 KB byte
// planes and looked up 64 at a time (a gate row's and an up row's 32 groups of a superblock) with vpermt2b over eight
// 128-byte tables, then expanded with vpmultishiftqb + vpshufb.  The rest is ggml's arithmetic: the same 8 int32 lanes
// per superblock (exact integer sums), fma(d, lane, accumf) in superblock order, hsum_float_8, x 0.125 - bit for bit.
namespace strata::laminae {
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
}  // namespace strata::laminae

namespace strata::laminae {

// ---- the hooks' entry points: the whole decision of each upstream branch, so the hook itself is one call

// native_gu_rows_impl: the four lone-token branches, in the order they sat there (the order is the priority).
// Written differently from the donor in one place: each branch's `static const bool` used to freeze the whole
// conjunction - the environment switch AND `avx512` AND the CPU probe - on the first call, and here the static
// holds the environment switch alone while `avx512` (a parameter now) and the probe are read per call.  The
// values cannot differ: the caller's `avx512` is itself a function-local `static const` of its translation unit,
// and each *_1t_supported() is a cached probe.  What it costs is a guard load per call, not per row.
bool iq_fast_gu_rows_1t(int gu_type, const uint8_t* blob, size_t gu_row, size_t up_off, size_t tail_off, int n_embd,
                        const void* act, float* ff, int r0, int r1, int nt, int mt_min, bool avx512,
                        bool arith_default) {
    if (!arith_default || nt != 1 || nt >= mt_min) return false;
    // rdna3 port of upstream 6085: STRATA_IQ_FAST=1 (opt-in) takes a lone token of IQ3_XXS / IQ3_S / IQ2_S through
    // the in-register-lookup rows in ggml-cpu's order (the same bits as the one-token rows below and ggml's dot)
    // IQ2_S keeps the code-plane one-token rows below (iq2s_gu_rows_1t: 1.17x ggml on Zen 4, where fast_row_x<22> was 0.94x)
    if (tail_off == 0 && avx512 && iq512_fast_on() && gu_type != 22 &&
        iq512_fast_gu_rows_1t(gu_type, blob, gu_row, up_off, n_embd, act, ff, r0, r1))
        return true;
    // IQ3_S below the multi-token rule: the byte-plane kernel, bit for bit ggml-cpu's dot here (2.6x per core on Zen 5).
    // STRATA_IQ3S_1T=0: ggml's.
    static const bool iq3s_1t = [] { const char* v = std::getenv("STRATA_IQ3S_1T"); return v == nullptr || std::atoi(v) != 0; }();
    if (gu_type == 21 && avx512 && iq3s_1t && iq3s_1t_supported()) {
        iq3s_gu_rows_1t(blob, gu_row, up_off, n_embd, act, ff, r0, r1);
        return true;
    }
    // IQ2_S the same way (bit for bit ggml's ggml_vec_dot_iq2_s_q8_K, the grid as 2-bit code planes through
    // vpermt2b).  STRATA_IQ2S_1T=0: ggml's.
    static const bool iq2s_1t = [] { const char* v = std::getenv("STRATA_IQ2S_1T"); return v == nullptr || std::atoi(v) != 0; }();
    if (gu_type == 22 && tail_off == 0 && avx512 && iq2s_1t && iq2s_1t_supported()) {
        iq2s_gu_rows_1t(blob, gu_row, up_off, n_embd, act, ff, r0, r1);
        return true;
    }
    // IQ3_XXS the same way (bit for bit ggml's ggml_vec_dot_iq3_xxs_q8_K).  STRATA_IQ3XXS_1T=0: ggml's.
    static const bool iq3xxs_1t = [] { const char* v = std::getenv("STRATA_IQ3XXS_1T"); return v == nullptr || std::atoi(v) != 0; }();
    if (gu_type == 18 && avx512 && iq3xxs_1t && iq3xxs_1t_supported()) {
        iq3xxs_gu_rows_1t(blob, gu_row, up_off, n_embd, act, ff, r0, r1);
        return true;
    }
    return false;
}

// iq512_gu_rows: the several-token IQ_FAST rows, ahead of its own switch
// Taken at native_gu_rows_impl's call site rather than inside iq512_gu_rows, which is where the donor patch put
// it.  The engine reaches iq512_gu_rows from that one place, so the decision is made at the same point in the
// same order; what the move gives up is that `STRATA_IQ_FAST=1 native_expert_parity` times the default kernel on
// its throughput line instead of this one.  No check moves: that binary's accuracy comparison runs iq512_rows,
// and its bit-for-bit width-invariance check runs native_gu_rows, which still comes through here.
bool iq_fast_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                     int nt, float* const* ff, int r0, int r1) {
    if (!iq512_fast_on()) return false;
    switch (type) {
        case 18: fast_gu_rows_nt<18>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); return true;
        case 21: fast_gu_rows_nt<21>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); return true;
        case 22: fast_gu_rows_nt<22>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); return true;
        default: return false;
    }
}

// native_down_rows_impl: the AVX-512 IQ4_NL down rows (upstream PR 6262 kernel, 2026-11-19) - the same bits as the
// two paths they replace: ggml's dot below the upstream 152 rule, the AVX-2 multi-token rows from it on.
// STRATA_NO_IQ4NL512=1: those paths.
bool iq_fast_down_rows(int d_type, const uint8_t* w, size_t row_bytes, size_t tail_off, int n_ff,
                       const void* const* hq, int nt, bool multi, float* const* out, int r0, int r1,
                       bool arith_default) {
    static const bool iq4nl512 = cpu_avx512_ok() && std::getenv("STRATA_NO_IQ4NL512") == nullptr;
    return arith_default && iq4nl512 && d_type == 20 && tail_off == 0 &&
           iq4nl512_down_rows(w, row_bytes, n_ff, hq, nt, multi, out, r0, r1);
}

}  // namespace strata::laminae
