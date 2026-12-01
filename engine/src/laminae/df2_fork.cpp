// Copyright (C) 2026 BaeNAWA
// SPDX-License-Identifier: GPL-3.0-or-later
// src/laminae/df2_fork.cpp - STRATA_DF2_FORK (include/strata/laminae/df2_fork.hpp).
//
// Upstream reads the switch where the round graph is captured, as a function-local static inside capture().
// This layer reads it from one place instead, because make_streams - which runs long before capture - needs the
// same answer to decide whether to create the branch's stream at all.
#include "strata/laminae/df2_fork.hpp"

#if STRATA_LAMINAE

#include <cstdlib>

namespace strata::laminae {

bool df2_fork_on() {
#if defined(STRATA_USE_HIP)
    constexpr bool kUnsetMeans = false;   // measured a loss on this card; CUDA keeps upstream's answer
#else
    constexpr bool kUnsetMeans = true;
#endif
    static const bool forked = [] {
        const char* set = std::getenv("STRATA_DF2_FORK");
        if (set == nullptr || set[0] == '\0') return kUnsetMeans;
        return set[0] == '1';
    }();
    return forked;
}

}  // namespace strata::laminae

#endif  // STRATA_LAMINAE
