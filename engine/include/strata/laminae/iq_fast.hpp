// include/strata/laminae/iq_fast.hpp - the layer's one-token CPU expert kernels (src/laminae/cpu/iq_fast.cpp).
//
// Three entry points carry the whole decision, so an upstream source holds nothing but the call: the environment
// switches, the CPU probes and the type comparisons live in the layer.  Each returns true when it did the rows, so a
// hook is one `if (...) return;` and the upstream path below it is untouched.
//
// The kernels themselves are bit for bit what they replace - ggml-cpu's vec_dot for the one-token rows, the default
// 512-bit kernels for the several-token IQ_FAST rows - so a hook changes timing, never a result.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::laminae {

/// native_gu_rows_impl's lone-token i-quant branches, in the order they were written: STRATA_IQ_FAST (types 18 / 21),
/// then IQ3_S (21), IQ2_S (22) and IQ3_XXS (18) on their own one-token kernels.  `mt_min` is native_gu_mt_min(gu_type),
/// `avx512` the caller's AVX-512 gate, `arith_default` whether Arithmetic is NativeArithmetic::Default.
/// Returns true when a branch took the rows (nothing is written when it returns false).
bool iq_fast_gu_rows_1t(int gu_type, const uint8_t* blob, size_t gu_row, size_t up_off, size_t tail_off, int n_embd,
                        const void* act, float* ff, int r0, int r1, int nt, int mt_min, bool avx512,
                        bool arith_default);

/// native_gu_rows_impl's several-token AVX-512 branch, ahead of iq512_gu_rows: STRATA_IQ_FAST=1 takes IQ3_XXS (18),
/// IQ3_S (21) and IQ2_S (22) through the in-register grid lookups, bit for bit the default kernels' rows.
/// False = the type is not one of those, or the switch is off, and then the caller runs iq512_gu_rows as before.
bool iq_fast_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                     int nt, float* const* ff, int r0, int r1);

/// native_down_rows_impl's IQ4_NL branch: the 512-bit down rows, bit for bit ggml-cpu's dot at one token and
/// iq4nl256_down_rows from two.  `multi` is the caller's `nt >= mt_min && iq4nl_mt`.
bool iq_fast_down_rows(int d_type, const uint8_t* w, size_t row_bytes, size_t tail_off, int n_ff,
                       const void* const* hq, int nt, bool multi, float* const* out, int r0, int r1,
                       bool arith_default);

// ---- the kernels behind those three, declared here because they call one another across the translation unit

/// IQ3_S gate/up rows for ONE token, bit for bit ggml-cpu's ggml_vec_dot_iq3_s_q8_K (its x86 AVX2 path: the same
/// integer lanes, the same FMA order and horizontal sum), with the grid read through byte planes (vpermt2b) instead
/// of 16 scalar lookups per 64 weights.  Needs AVX512-VBMI (iq3s_1t_supported).  `act` is one block_q8_K row.
bool iq3s_1t_supported() noexcept;
void iq3s_gu_rows_1t(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* act, float* ff, int r0,
                     int r1);
/// IQ3_XXS gate/up rows for one token, bit for bit ggml-cpu's ggml_vec_dot_iq3_xxs_q8_K (the same byte planes)
bool iq3xxs_1t_supported() noexcept;
void iq3xxs_gu_rows_1t(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* act, float* ff, int r0,
                       int r1);
/// the same IQ3_S dot for single rows (out[r] = w_r . a), rows [r0, r1)
void iq3s_rows_1t(const uint8_t* w, size_t row_bytes, int n, const void* act, float* out, int r0, int r1);

/// rdna3 port of upstream 6085 (STRATA_IQ_FAST=1, opt-in): IQ3_XXS / IQ3_S / IQ2_S gate/up rows with in-register
/// grid lookups, the same bits as the default rows.  iq_fast_gu_rows takes them for several tokens when on; for one
/// token iq_fast_gu_rows_1t calls iq512_fast_gu_rows_1t (false = not taken).
bool iq512_fast_on() noexcept;
bool iq512_fast_gu_rows_1t(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* act,
                           float* ff, int r0, int r1);
/// IQ2_S gate/up rows for ONE token, bit for bit ggml-cpu's ggml_vec_dot_iq2_s_q8_K (its x86 AVX2 path:
/// the same 8 int32 lanes per superblock, fma(d, lane, accumf), hsum_float_8, x 0.125), with the grid read as 2-bit
/// code planes through vpermt2b (a gate and an up row's 64 groups at once) and 64 weights per maddubs/madd.  Needs AVX512 F/BW/VL/VBMI (iq2s_1t_supported).
void iq2s_gu_rows_1t(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* act, float* ff, int r0,
                     int r1);
bool iq2s_1t_supported() noexcept;
/// the gate and up dots themselves (for the parity check): g_out[r], u_out[r]
void iq2s_pair_rows_1t(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* act, float* g_out,
                       float* u_out, int r0, int r1);
// IQ4_NL down rows, 512-bit: ggml-cpu's dot bit for bit (multi = false), iq4nl256_down_rows bit for bit (multi = true).
// False (nothing written) for a shape it does not take: n not a multiple of 32, or one token with an odd block count or n > 4096.
bool iq4nl512_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt, bool multi,
                        float* const* out, int r0, int r1);

}  // namespace strata::laminae
