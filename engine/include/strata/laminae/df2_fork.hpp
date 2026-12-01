// Copyright (C) 2026 BaeNAWA
// SPDX-License-Identifier: GPL-3.0-or-later
// include/strata/laminae/df2_fork.hpp - STRATA_DF2_FORK: the DFlash2 round's second branch.
//
// The branch is a build-time default (on for CUDA, off for HIP) that the drafter reads twice: once to decide
// whether the round graph forks, and once - earlier - to decide whether the stream that branch would run on is
// created at all.  A stream holds a hardware queue whether or not it ever receives a command, and a card hands a
// process a fixed number of compute queue slots (gfx1100: 8), so an idle high-priority stream costs one of them.
#pragma once

namespace strata::laminae {

/// The context update (fc, the keys and values) and the block's front run side by side: they meet before each
/// layer's attention.  Measured: -0.3 ms a round on an RTX 3060, +0.0..0.7 on a Strix Halo (gfx1151), so the HIP
/// builds keep one stream.  STRATA_DF2_FORK=1 / 0 overrides either way.
bool df2_fork_on();

}  // namespace strata::laminae
