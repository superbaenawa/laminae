// Copyright (C) 2026 BaeNAWA
// SPDX-License-Identifier: GPL-3.0-or-later
// STRATA_MAP_FENCE (on by default, =0 leaves it out): one host allocation taken and freed after each VMM grant,
// so KFD invalidates the GPU TLB before a shader fills the new chunks. Called from VmmRange::commit_run.
// ticket 55, ticket 92; mechanism, kernel citations and measurements in laminae/map-fence.md.

#include "strata/laminae/map_fence.hpp"

#if STRATA_LAMINAE

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(_WIN32)
#include <hip/hip_runtime.h>
#define STRATA_LAMINAE_MAP_FENCE 1
#endif

namespace strata::laminae {

#if defined(STRATA_LAMINAE_MAP_FENCE)
namespace {

// Host first: ROCr does not suballocate pinned host memory, so every call reaches KFD, and it adds no VRAM
// pressure on a card the expert cache keeps full. Device memory reaches KFD only above ROCr's 2 MiB block.
constexpr std::size_t HOST_BYTES = 64u << 10;    // not suballocated, so the size only has to be a page or two
constexpr std::size_t DEVICE_BYTES = 4u << 20;   // fallback: above ROCr's 2 MiB suballocation block

/// Read once a process, like the engine's own switches.
bool fence_off() {
    static const bool left_out = [] {
        const char* set = std::getenv("STRATA_MAP_FENCE");
        return set != nullptr && set[0] == '0';
    }();
    return left_out;
}

double first_us = 0.0;   // what one fence costs on this machine, from the first one
bool said_cached = false;

/// The first fence reports the path and the time; a later one that is far quicker never reached the driver.
void report(const char* path, double us) {
    if (first_us == 0.0) {
        first_us = us;
        std::fprintf(stderr, "strata: the VMM map fence is on (%s, %.0f us); STRATA_MAP_FENCE=0 leaves it out\n",
                     path, us);
    } else if (!said_cached && us * 4.0 < first_us) {
        said_cached = true;
        std::fprintf(stderr, "strata: the VMM map fence returned in %.0f us against %.0f us for the first one: "
                             "the allocation was served without the driver, so this fence waited for nothing\n",
                     us, first_us);
    }
}

}   // namespace
#endif

// INVARIANT(order): a grant that lays a 2 MiB entry over an older 4 KiB page table leaves its TLB invalidate
// queued to a kernel worker; the GEM_VA ioctl returns first and ROCr gets no fence for it, so a fill right after
// the grant can still use a stale directory entry. KFD's map ioctl, reached by the allocation below, invalidates
// synchronously before it returns, and is not skipped because the grant moved the VM's TLB sequence. So this
// runs after the grant and before the first kernel touches the chunk: it closes the gap by order, not by time.
// An allocation that never reaches KFD orders nothing, hence report(). ticket 92.
void map_fence() {
#if defined(STRATA_LAMINAE_MAP_FENCE)
    if (fence_off()) return;
    const auto started = std::chrono::steady_clock::now();
    const auto spent_us = [&] {
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - started).count();
    };
    const auto drop_error = [] { static_cast<void>(hipGetLastError()); };
    void* block = nullptr;
    if (hipHostMalloc(&block, HOST_BYTES, hipHostMallocMapped) == hipSuccess) {
        static_cast<void>(hipHostFree(block));
        report("host", spent_us());
        return;
    }
    drop_error();
    if (hipMalloc(&block, DEVICE_BYTES) == hipSuccess) {   // no host memory to pin: same KFD map, device block
        static_cast<void>(hipFree(block));
        report("device", spent_us());
        return;
    }
    drop_error();
#endif
}

}   // namespace strata::laminae

#endif
