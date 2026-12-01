// Copyright (C) 2026 BaeNAWA
// SPDX-License-Identifier: GPL-3.0-or-later
// include/strata/laminae/iq_rows.hpp - the layer's CPU expert kernels for the i-quant formats.
//
// src/laminae/cpu/iq_rows.cpp holds the kernels.  Three of the declarations below are the hook entry points: each
// one owns the entire decision of the upstream branch it fronts - the environment switches, the CPU probes, the
// type comparisons - so the upstream source carries a call and nothing else.  They answer true when they did the
// rows, which makes a hook one `if (...) return;` with the upstream path below it untouched.
//
// Every kernel reproduces, bit for bit, the row it stands in for: ggml-cpu's vec_dot for the one-token rows, the
// default 512-bit kernels for the several-token STRATA_IQ_REGGRID rows.  A hook moves timing, never a value.
//
// The rest of the declarations are the kernels themselves.  They are reachable from outside the translation unit
// so that a parity harness can call one directly and compare it against the row it replaces.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::laminae {

// ---------------- hook entry points ----------------

/// native_gu_rows_impl's lone-token i-quant branches, tried in the order they were written there: STRATA_IQ_REGGRID
/// (types 18 and 21) first, then the dedicated one-token kernels for IQ3_S (21), IQ2_S (22) and IQ3_XXS (18).
/// `mt_min` is native_gu_mt_min(gu_type), `avx512` the caller's AVX-512 gate and `arith_default` whether
/// Arithmetic is NativeArithmetic::Default.  True means a branch wrote the rows; on false nothing was written.
bool iq_rows_gu_rows_1t(int gu_type, const uint8_t* blob, size_t row_stride, size_t up_at, size_t tail_off,
                        int n_embd, const void* act, float* out, int beg, int end, int nt, int mt_min,
                        bool avx512, bool arith_default);

/// native_gu_rows_impl's several-token AVX-512 branch, taken ahead of iq512_gu_rows: with STRATA_IQ_REGGRID=1 the
/// gate/up rows of IQ3_XXS (18), IQ3_S (21) and IQ2_S (22) go through the register-resident grid lookups and come
/// out bit for bit the default kernels' rows.  False means the switch is off or the type is none of those, and
/// the caller then runs iq512_gu_rows as before.
bool iq_rows_gu_rows(int type, const uint8_t* blob, size_t row_stride, size_t up_at, int n_embd,
                     const void* const* act, int nt, float* const* out, int beg, int end);

/// native_down_rows_impl's IQ4_NL branch: the 512-bit down rows, bit for bit ggml-cpu's dot at one token and
/// iq4nl256_down_rows from two.  `multi` is the caller's `nt >= mt_min && iq4nl_mt`.
bool iq_rows_down_rows(int d_type, const uint8_t* w, size_t stride, size_t tail_off, int n_ff,
                       const void* const* hq, int nt, bool multi, float* const* out, int beg, int end,
                       bool arith_default);

// ---------------- the kernels behind them ----------------

/// AVX512 F/BW/VBMI plus the grid planes: what the IQ3_S and IQ3_XXS one-token kernels need
[[nodiscard]] bool iq3s_1t_supported() noexcept;
[[nodiscard]] bool iq3xxs_1t_supported() noexcept;

/// IQ3_S gate/up rows for ONE token, bit for bit ggml-cpu's ggml_vec_dot_iq3_s_q8_K on x86 (its AVX2 path: the
/// same integer lanes, the same fma order, the same horizontal sum).  The grid is read through four byte planes
/// with vpermt2b instead of 16 scalar lookups per 64 weights.  `act` is one block_q8_K row.
void iq3s_gu_rows_1t(const uint8_t* blob, size_t row_stride, size_t up_at, int n_embd, const void* act,
                     float* out, int beg, int end);

/// IQ3_XXS gate/up rows for one token, the same byte-plane decode, bit for bit ggml_vec_dot_iq3_xxs_q8_K
void iq3xxs_gu_rows_1t(const uint8_t* blob, size_t row_stride, size_t up_at, int n_embd, const void* act,
                       float* out, int beg, int end);

/// that same IQ3_S dot over plain rows: out[r] = w_r . act, for r in [beg, end)
void iq3s_rows_1t(const uint8_t* w, size_t row_stride, int n_embd, const void* act, float* out, int beg, int end);

/// Whether the opt-in packed-grid rows are live: STRATA_IQ_REGGRID=1, the CPU has what they need and the packed
/// tables built.  iq_rows_gu_rows takes them for several tokens; for one token iq_rows_gu_rows_1t goes through
/// iq512_fast_gu_rows_1t, which answers false for a type it does not handle.
[[nodiscard]] bool iq512_fast_on() noexcept;
bool iq512_fast_gu_rows_1t(int type, const uint8_t* blob, size_t row_stride, size_t up_at, int n_embd,
                           const void* act, float* out, int beg, int end);

/// AVX512 F/BW/VL/VBMI plus the 2-bit code planes: what the IQ2_S one-token kernel needs
[[nodiscard]] bool iq2s_1t_supported() noexcept;

/// IQ2_S gate/up rows for ONE token, bit for bit ggml-cpu's ggml_vec_dot_iq2_s_q8_K on x86 (its AVX2 path: eight
/// int32 lanes a superblock, fma(d, lane, acc), hsum_float_8, times 0.125).  The grid is held as 2-bit code
/// planes and read with vpermt2b - a gate row's and an up row's 64 groups in one lookup - and 64 weights go
/// through each maddubs/madd.
void iq2s_gu_rows_1t(const uint8_t* blob, size_t row_stride, size_t up_at, int n_embd, const void* act,
                     float* out, int beg, int end);

/// the gate and the up dot on their own, for a parity comparison that wants them before the SwiGLU
void iq2s_pair_rows_1t(const uint8_t* blob, size_t row_stride, size_t up_at, int n_embd, const void* act,
                       float* gate_out, float* up_out, int beg, int end);

/// IQ4_NL down rows in 512-bit lanes: ggml-cpu's dot bit for bit when `multi` is false, iq4nl256_down_rows bit
/// for bit when it is true.  False, with nothing written, for a shape it has no sweep for - n_ff not a multiple
/// of 32, or one token with an odd block count or n_ff above 4096.
bool iq4nl512_down_rows(const uint8_t* w, size_t stride, int n_ff, const void* const* hq, int nt, bool multi,
                        float* const* out, int beg, int end);

}  // namespace strata::laminae
