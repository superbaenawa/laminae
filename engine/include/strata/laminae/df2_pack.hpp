// Copyright (C) 2026 BaeNAWA
// SPDX-License-Identifier: GPL-3.0-or-later
// include/strata/laminae/df2_pack.hpp - STRATA_DF2_PACK2: a second DFlash2 pack, picked per request.
//
// Two packs of the same drafter differ only in their weights, and which one drafts better depends on how the
// request is sampled: on this card the --draft-model pack wins greedy decoding and the second one wins sampled
// decoding.  Both packs have the same index, so their weights occupy the same bytes at the same offsets, and
// the drafter keeps all of them in ONE device allocation whose address every captured graph has baked in.  So a
// change of pack is a write over that allocation - no free, no allocation, no recapture, no change in VRAM.
//
// What the write costs is the K/V ring, which the replaced pack produced and the new one cannot read: the ring
// starts over (Dflash2Drafter::reset), and so does the host log the ring is rebuilt from, including the parked
// lineages, every row of which was logged through the pack being replaced.  That loss is free for a request
// that reuses no prefix - its own prompt fills the window again - and real for one that does, so by default a
// swap is taken only at the free points (STRATA_DF2_PACK2_SWAP=always takes it either way).
#pragma once

#include <string>

namespace strata::core { class Dflash2Drafter; }

namespace strata::laminae {

/// Start-up, once the drafter's pack is on the card: reads STRATA_DF2_PACK2 and, when it names a pack whose
/// index matches `pack1`'s byte for byte, keeps both packs' device images in pinned host memory (324 MiB each
/// on Flash-Next).  `on` false - DFlash2 is not running - or `shared_blob` true - batch slots are drafting off
/// this pack, so a write would move the ground under their rings too - leaves the feature off.  Every refusal
/// is one line on stderr and nothing else: the engine runs as it would without the variable.
void df2_pack_arm(core::Dflash2Drafter& df2, bool on, bool shared_blob, const std::string& pack1);

/// A request has been parsed and prefill has not started: the pack this request wants (STRATA_DF2_PACK2_FOR)
/// against the one on the card.  Swaps when they differ and the swap is free (or STRATA_DF2_PACK2_SWAP=always).
/// `resume` is the prompt prefix this request reuses - what the ring would lose.  Does nothing unless armed.
void df2_pack_pick(core::Dflash2Drafter& df2, bool df2_active, bool greedy, long long resume);

}  // namespace strata::laminae
