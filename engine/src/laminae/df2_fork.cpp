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
    static const bool fork_default = false;
#else
    static const bool fork_default = true;
#endif
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_FORK");
        return e && e[0] ? e[0] == '1' : fork_default;
    }();
    return on;
}

}  // namespace strata::laminae

#endif  // STRATA_LAMINAE
