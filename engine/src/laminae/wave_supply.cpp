// Copyright (C) 2026 BaeNAWA
// SPDX-License-Identifier: GPL-3.0-or-later
// src/laminae/wave_supply.cpp - STRATA_GR_DOWN_RPW, STRATA_GR_DOWN_THREADS, STRATA_GR_UP_THREADS,
// STRATA_MMVF_RPB (include/strata/laminae/wave_supply.hpp, which says what each is for and what was measured).
//
// Four switches, one file: each is a launch shape of a chain GEMV that upstream pins at the call site, read
// once a process the way upstream reads its own switches (a function-local static).  The admitted values are
// the ones instantiated at the hooks; anything else is upstream's value, so a typo cannot launch a shape that
// does not exist.
#include "strata/laminae/wave_supply.hpp"

#if STRATA_LAMINAE

#include <cstdlib>

namespace strata::laminae {

namespace {

int env_int(const char* name, int unset) {
    const char* set = std::getenv(name);
    return (set != nullptr && set[0] != '\0') ? std::atoi(set) : unset;
}

}  // namespace

int gr_down_rpw() {
    static const int rpw = [] {
        const int v = env_int("STRATA_GR_DOWN_RPW", 4);
        return (v == 1 || v == 2) ? v : 4;
    }();
    return rpw;
}

int gr_down_threads() {
    static const int thr = [] {
        const int v = env_int("STRATA_GR_DOWN_THREADS", 256);
        return v == 512 ? 512 : 256;
    }();
    return thr;
}

int gr_up_q32_threads() {
    static const int thr = [] {
        const int v = env_int("STRATA_GR_UP_THREADS", 512);
        return v == 1024 ? 1024 : 512;
    }();
    return thr;
}

int mmvf_rows_rpb(int n_out) {
    static const int rpb = [] {
        const int v = env_int("STRATA_MMVF_RPB", 4);
        return (v == 1 || v == 2) ? v : 4;
    }();
    // The guard the measurements were taken with: at 4 rows a block the kernel runs 8 waves per 4 rows, so an
    // n_out of 1536 and more is 3,072 waves and the switch leaves those launches at upstream's shape.  The
    // threshold is from the first (wrong) reading of the slot count and is kept only so the arms stay
    // comparable with ticket 47 - it is not a claim about where the kernel runs out of parallelism.
    constexpr int wave_slots = 3072;
    if (2 * n_out >= wave_slots) return 4;
    return rpb;
}

}  // namespace strata::laminae

#endif  // STRATA_LAMINAE
