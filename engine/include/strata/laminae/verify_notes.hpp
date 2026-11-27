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

}  // namespace strata::laminae
