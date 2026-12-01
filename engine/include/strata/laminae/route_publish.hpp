// Copyright (C) 2026 BaeNAWA
// SPDX-License-Identifier: GPL-3.0-or-later
// include/strata/laminae/route_publish.hpp - STRATA_ROUTE_PUBLISH: the CPU experts' doorbell folded into the
// batched router launch.
//
// The window's top-10 and the publish that rings the pool's ring are two launches, one after the other, on the
// critical path to the CPU experts.  This layer does both in one, so the ring is rung a launch earlier.
#pragma once

#include <cstdint>

namespace strata::laminae {

/// native_router_top10_multi's rows and then doorbell_publish_res(x, ids, d_res, ...) in one launch (1..8 rows),
/// the launch ahead of the CPU experts' doorbell removed.  `row` is n_embd; x / x_out hold n_tok rows of it.
/// per_token: publish only the rows of the tokens that route a non-resident expert (every consumer that can
/// change an output reads a row only for a pair it computes).
///
/// `build` picks the kernel: kSwitch (the engine's call) reads STRATA_ROUTE_DPP once a process - 1 for the
/// DPP-exchange kernel, anything else for the shuffle one - and the other two pin a kernel, which is how the parity
/// test runs both in one process.  Both publish the same bits.
enum class RouteBuild { kSwitch, kShuffle, kDpp };
void route_top10_publish_res(const float* logits, int32_t* ids, float* weights, int n_tok, const float* x,
                             const int32_t* d_res, int n_expert, int64_t row, float* x_out, int32_t* ids_out,
                             uint32_t* seq, bool per_token, void* stream, RouteBuild build = RouteBuild::kSwitch);

}  // namespace strata::laminae
