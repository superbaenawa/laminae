// Copyright (C) 2026 BaeNAWA
// SPDX-License-Identifier: GPL-3.0-or-later
// src/laminae/map_fence.cpp - STRATA_MAP_FENCE (include/strata/laminae/map_fence.hpp).
//
// WHAT THE GRANT LEAVES UNDONE.  `hipMemMap` writes no page tables at all: it exports the handle's dmabuf,
// imports it on the render node and records the piece with no access.  The entries are written by
// `hipMemSetAccess`, which ends in libdrm's `amdgpu_bo_va_op(..., AMDGPU_VA_OP_MAP)` - amdgpu's GEM_VA ioctl,
// not KFD's.  Three things about that ioctl, each read off the driver rather than inferred from the symptom:
//
//   - It writes the entries before it returns.  With the whole of VRAM visible the driver picks CPU updates
//     for a compute context, and a KFD process's VM is one; it stores the entries, orders them and flushes
//     the host data path on the way out, handing back no fence because there is nothing left to wait for.
//     Nothing about the writing itself is deferred on this card.
//   - It invalidates nothing, and on this path nothing else does either.  A fresh map asks for no flush at
//     all - the driver raises one only when it is clearing a mapping or re-pointing a moved one - so the
//     invalidate is never even created, and when it is created it is a work item handed to the system queue
//     rather than a step the caller waits through.  From the first chunk to the last, nothing tells the card
//     to look again.
//   - While the VM is flagged as evicting it returns having done nothing, and says nothing: it hands back a
//     stub and writes no line to the kernel log.  TTM raises that flag merely by *asking* whether a page
//     table is worth evicting, and only a validate lowers it, which nothing here performs.  What rules this
//     one out is not the driver but where the failure lands: a flag that stays up would strike whichever
//     array was unlucky and every array after it, and the fault is always on the last chunk mapped.
//
// So the shader that fills a fresh chunk can reach it while the card is still working from what it knew:
//
//   [gfxhub] page fault ... UTCL2 client TCP, PERMISSION_FAULTS 0x5, MAPPING_ERROR 0x0, RW 0x1
//
// Everything after it fails with hipErrorIllegalAddress, which is sticky, so the start is lost.  (The kernel
// prints those fields raw and documents none of them, and rate limits the line, so read it as a signature to
// match - not as a reading of what the walker found, and not as a count of the pages that faulted.)
//
// WHAT THE FENCE DOES.  Ordinary memory takes the OTHER kernel path.  KFD's `kfd_ioctl_map_memory_to_gpu`
// waits for the VM's queued page-table work, invalidates the context's translation caches ("Flush TLBs after
// waiting for the page table updates to complete") and validates the page tables, which lowers the evicting
// flag - all three before it returns.  One allocation taken and given back after a grant therefore covers
// every way the grant can leave the card behind, without us having to know which one we are living through.
//
// WHAT HAS NOT BEEN SHOWN: which of the three is the one that matters.  Waiting the same length of time and
// calling nothing at all - a spin of 250 us, the allocation's own measured mean - takes most of the failures
// away: 2 starts in 150 against 14 in 150 with no fence, where the fence gives 0 in 150, all alternated on one
// card under one condition.  An ordering argument does not predict that, and 0 against 2 does not separate at
// this many starts.  So the fence is kept for being the superset of the spin, not because the measurement
// picked it out, and what follows is a measurement on this machine rather than a constant anyone promised:
// 19/150 and 14/150 without it, 0/150 with it, which bounds what is left at 2.0% (one-sided 95%) against a
// base of 12.7%.  A later start that wants this re-opened should read that pair of numbers first.
//
// WHY HOST MEMORY FIRST (this is where we part from the obvious reading of the problem).  A device allocation
// is the first thing that comes to mind, and it works, but it is the wrong primary here for two reasons of our
// own:
//
//   - It feeds the condition we suspect.  The fault turns up late in a long run of grants, as `hipMemCreate`
//     carves VRAM 2 MiB at a time; a device allocation on every fence adds to that pressure about 45 times
//     during a start.  A fence should not push on the thing it is there to survive.
//   - It is refused exactly where it is needed most.  The grow path runs with the card deliberately full (the
//     expert cache is sized to fill it), so that is where a device allocation fails and the fence silently
//     does nothing.
//
// Host memory has neither problem, and one more property decides it: ROCr suballocates ordinary VRAM out of
// 2 MiB blocks, so a device allocation only reaches the kernel when it is larger than one - and nothing
// guarantees a freed block is not handed straight back the next time, which would turn later fences into
// no-ops without a word.  Host memory is not suballocated there, so any size reaches KFD every time.  That is
// why the primary path is a small host allocation and the device one is the fallback.
//
// WHY IT SAYS SO OUT LOUD.  The whole fence rests on "this allocation reached the driver", and the way it
// fails is silence.  The first fence prints what it did and how long it took; a later fence that returns in a
// small fraction of that time has been served without the kernel, and says so once.  A start that is fenced
// for real and a start that only thinks it is look the same otherwise.
//
// WHERE IT SITS.  VmmRange::commit_run, which is the one place both users of a VmmRange - the elastic K/V
// pools (layer.cpp) and the expert cache (expert_cache.cpp) - pass through after a successful grant.  After
// the grant and before the fill that reads it; the same point is also ahead of the next run's allocations,
// which is where the evicting flag would go up, so one call stands in both places.  A fence ahead of a run
// instead of after it would stand in only the second.
//
// COST.  One fence per run of newly mapped chunks: about 45 during a start, one per array that gains chunks on
// a grow.  It allocates and frees; it writes nothing any kernel reads, so no output changes.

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
    if (hipMalloc(&block, DEVICE_BYTES) == hipSuccess) {   // no host memory to pin: the device path still waits
        static_cast<void>(hipFree(block));
        report("device", spent_us());
        return;
    }
    drop_error();
#endif
}

}   // namespace strata::laminae

#endif
