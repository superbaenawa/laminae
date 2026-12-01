// Copyright (C) 2026 BaeNAWA
// SPDX-License-Identifier: GPL-3.0-or-later
// include/strata/laminae/pcie_off.hpp - --pcie-frac 0: the PCIe share path left out of the window graphs.
//
// The pool plans no PCIe share, so the captured window can leave that path out entirely - no flag-B wait, no
// staging copy, no empty launch.  The choice is captured INTO the graphs, which is why it is a call and not a
// flag read: changing it destroys the graphs that hold the other shape (Verifier::set_pcie_off).
#pragma once

#include <functional>

namespace strata::core { class Verifier; }

namespace strata::laminae {

/// serve: the windows' shape for a share of `frac`, applied to `ver` and to every further verifier `more`
/// hands out (a layer split tells every stage's at once; `more(i)` returns nullptr past the last).
///
/// Returns what the windows NOW CARRY, not what was asked: a verifier that could not be changed (a prelaunched
/// window is pending) keeps the shape it has.  The caller plans the pool's share from this return value, so a
/// graph that still skips the path is never given a share whose rows it would not compute - that would be a
/// silently wrong `hit_out`, the failure this whole path exists to avoid.  `announce`: say so on stderr when the
/// windows end up without the path (the start-up call; a per-request call stays quiet).
bool pcie_off_apply(double frac, bool frac_auto, bool has_peer, strata::core::Verifier& ver,
                    const std::function<strata::core::Verifier*(int)>& more, bool announce = false);

/// generate: one card, no per-request share, so the shape is decided once.  False (after saying why on stderr)
/// when the verifier refused - the caller exits, because this loop has no later call to try again with.
bool pcie_off_once(strata::core::Verifier& ver, double frac, bool frac_auto, bool one_card, bool has_peer);

}  // namespace strata::laminae
