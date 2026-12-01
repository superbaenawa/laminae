// Copyright (C) 2026 BaeNAWA
// SPDX-License-Identifier: GPL-3.0-or-later
// include/strata/laminae/verify_notes.hpp - the dispatch-stats notes the layer's paths change.
//
// A note line names what the window actually did, so a line that mentions the layer's arms has to be written by
// the layer: with STRATA_LAMINAE off, src/core/verify.cpp emits upstream's line unchanged.  These take the
// values rather than a format string because strata::dispatch::notef carries three arguments and these lines
// need four - formatting here keeps that count out of the upstream header.
#pragma once

namespace strata::laminae {

/// "router layer: ..." with the doorbell-in-the-router-launch column (0 off, 1 the window's rows, 2 per token)
void note_router_layer(bool batched, bool sg_ready, bool route_prior, int publish);

/// "experts layer: cpu rows via ..." with the two arms this layer adds (2 = read by the combine, 3 = and its wait)
void note_experts_rows(int via, bool hits_in_combine);

/// "combine layer: kind ..." with this layer's kind 4 (multi + cpu rows)
void note_combine_kind(int kind);

}  // namespace strata::laminae
