// Copyright (C) 2026 BaeNAWA
// SPDX-License-Identifier: GPL-3.0-or-later
// include/strata/laminae/wave_supply.hpp - the layer's launch-shape switches for the decode chain's GEMV kernels.
//
// Each kernel below is launched at a shape its call site fixes, and each carries a template parameter that
// decides only WHICH warp or block computes WHICH output rows: every row's dot product, lane slice and warp
// reduction are the same whatever its value, so the outputs are bitwise the same and only the launch shape
// moves.  The hooks read the value from here instead of the constant, and with no variable set they launch
// exactly what upstream launches.  Defined in src/laminae/wave_supply.cpp.
//
// What these switches are for, and what they are not for.  They were added to test whether the chain's GEMV
// launches are short of resident waves on a gfx1100.  They are not: 1,408 waves over 192 SIMDs is already a
// queue on every SIMD, and a grid of 176 blocks at occupancy 12 is resident in full (6 blocks a WGP x 48 =
// 288), so residency never bound these launches.  A wave count against the 3,072-slot maximum says nothing
// about whether the machine is busy.
//
// The two axes differ in what they cost, which is why one of them paid and the others did not:
//
//   rows a warp / rows a block   moves the BLOCK COUNT.  Each block re-reads a staging chunk that does not
//                                shrink with its rows, so more blocks buy waves with L2 traffic, and the
//                                measured arms came out flat (gr_down) or worse (the mmvf rows).
//   threads a block              moves the WAVES AT A FIXED BLOCK COUNT.  The staging is read the same number
//                                of times and a block's serial prologue splits over twice the threads.  This
//                                is the one that paid: gr_up at 1024 is -1.3 to -1.5% of the decode window's
//                                GPU wait, twice over, and is the only switch set in laminae.env.
//
// The arm that held the work fixed and doubled the waves (gr_down at 512 threads and 2 rows a warp: the same
// 176 blocks and the same 7.54 MB a launch) came out at 1.002 [0.996, 1.008], so for gr_down the wave count
// is not the axis.  The switches stay because they are the instrument that showed it and the ruler for the
// kernels' share of the window; they are not candidates for laminae.env.
#pragma once

namespace strata::laminae {

/// STRATA_GR_DOWN_RPW: down rows a warp of gr_down_q8_fast_kernel (src/kernels/cuda/fused_gr.cu), the HC Q8_0
/// down read with the prefetched staging (STRATA_TSUM=1 + STRATA_GR_Q8_PFS=1, the gfx11 defaults).  4 is
/// upstream's; halving it doubles the row-group blocks, and every one of them re-reads the same 23,040 B
/// staging chunk of its column, so a launch's load bytes go 7.54 -> 11.22 -> 18.6 MB at 4 -> 2 -> 1 rows
/// while the weights stay at 3.48 MB.  Measured flat at 2 (1.004 [1.000, 1.008]).  Unset or any other
/// value: 4.
int gr_down_rpw();

/// STRATA_GR_DOWN_THREADS: threads a block of the same kernel.  256 is upstream's (8 warps, 176 blocks of 8
/// waves at 4 rows a warp).  512 runs 16 warps a block: at upstream's 4 rows a warp that halves the blocks to
/// 96 and the load to 5.69 MB a launch (0.998 [0.991, 1.006]), and at 2 rows a warp it keeps upstream's 176
/// blocks and 7.54 MB while doubling the waves to 2,816 - the arm that moves waves with the work held fixed
/// (1.002 [0.996, 1.008]).  The staging pass is one chunk a thread at either width (Q8_KC / 4 = 160 <= 256),
/// so a thread holds the same column and the same square, and the warps past the staging ones contribute an
/// exact 0.0f to the ssg sum: bitwise unchanged.  Unset or any other value: 256.
int gr_down_threads();

/// STRATA_GR_UP_THREADS: threads a block of gr_up_q8_q32_kernel (fused_gr.cu), the HC Q8_0 up read that owns
/// a q8_1 group of 32 columns.  512 is upstream's (16 warps x 8 rows, 80 blocks = 1,280 waves); 1024 runs the
/// same 80 blocks at 32 warps x 4 rows (2,560 waves) and halves the per-block prologue, the reduction of the
/// partial rows at T * PR = 972 entries a block.  -1.3 to -1.5% of the window's GPU wait, measured twice; set
/// in laminae.env.  Unset or any other value: 512.
int gr_up_q32_threads();

/// STRATA_MMVF_RPB: output rows a block of bf16_f32_mmvf_rows_kernel (src/kernels/cuda/native_bf16.cu, the
/// STRATA_MMVF_ROWS=1 BF16 GEMV).  Upstream's 4 is the better shape and this switch only makes it worse on
/// purpose: the parameter exists to amortize the activation read over RPB rows (the kernel says so above its
/// definition), so 2 and 1 multiply that read by 2 and 4 and measure +0.7% and +1.5% of the window's GPU
/// wait.  It is kept as an instrument - a known multiple of a kernel's work is the only ruler we have for its
/// share of the window without a profiler - and is not a candidate for laminae.env.  Unset, any other value,
/// or an n_out of 1536 and more: 4 (the guard the measurements were taken with).
int mmvf_rows_rpb(int n_out);

}  // namespace strata::laminae
