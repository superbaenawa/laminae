// Copyright (C) 2026 BaeNAWA
// SPDX-License-Identifier: GPL-3.0-or-later
// include/strata/laminae/wave_mmvq.hpp - the layer's RDNA wavefront-per-row MMVQ entry point.
//
// The upstream src/kernels/cuda/native_mmvq.cu carries one `#if STRATA_LAMINAE` hook, in small_mmvq, that calls
// this.  It declines (returns false, nothing launched) for every architecture, type, shape and column count it
// does not serve, and the caller then runs the layout it would have run anyway, so the hook is a single `if`
// and the decision stays in the layer.  Defined in src/laminae/cuda/wave_mmvq.cu.
#pragma once

namespace strata::laminae {

// `type` is the stable GGML type id of the weight format: Q4_0 = 2, Q5_0 = 6, Q8_0 = 8, IQ4_NL = 20.  Anything
// else is declined.  `stream` is a cudaStream_t / hipStream_t.
bool wave_mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);

}  // namespace strata::laminae
