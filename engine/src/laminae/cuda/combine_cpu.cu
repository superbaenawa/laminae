// Copyright (C) 2026 BaeNAWA
// SPDX-License-Identifier: GPL-3.0-or-later
// src/laminae/cuda/combine_cpu.cu - STRATA_COMBINE_CPU / STRATA_WAIT_FUSE
// (include/strata/laminae/combine_cpu.hpp).
//
// The engine reaches the same result in three launches: copy_rows_from_mapped stages the CPU experts' rows into a
// `parts` buffer, moe_hit_add folds the GPU's rows onto it, and combine_k10_vec4 (src/kernels/cuda/native_moe.cu)
// weights and sums.  The kernel below does it in ONE, reading each part where the window already left it: a GPU
// rank straight out of `hit4`, a CPU rank straight out of the mapped buffer.  Bitwise the same numbers - staging
// writes +0.0 into a hit row before the add, which is the `0.0f +` on the load here, and a CPU row is the mapped
// bytes on either path - so what the fuse removes is two launches and a round trip, not an operation.
//
// WHAT MAY NOT MOVE: the weighted sum starts from rank 0 scaled, folds ranks 1.. by fmaf in rank order, and adds
// the shared-expert vector last; the gate is computed with contraction off.  Anything else here is this layer's.
//
// STRATA_WAIT_FUSE (wait_flag != nullptr) folds in the wait_flag_ge launch as well.  Two things are deliberately
// not the donor kernel's, both aimed at what made the upstream rows-wait a loss on a discrete PCIe card:
//   - 128 threads a block, the width the combine this replaces already launches with, not 64: half as many
//     blocks poll the host flag across PCIe for the same parallelism over the row
//   - a block whose token routes no CPU row does not poll at all, and the blocks that do poll only after their
//     VRAM hit rows are loaded, so the flag's PCIe latency overlaps the reads that do not depend on it
//
// Folding the wait in is only sound where a shader can ACQUIRE at system scope; the caller's gate decides that
// (src/laminae/verify_hooks.cpp, ticket 42).
//
// STRATA_COMBINE_WAVE=1 launches fused_combine_wave instead of fused_combine: the same numbers in the same
// order, reached with fewer round trips.  Unset or 0 keeps fused_combine, which is left exactly as
// it was so the switch-off arm runs the kernel it always ran.  What the wave kernel does differently:
//   - the hit list is read by every wavefront for itself, a lane taking every 32nd entry, and the lanes' findings
//     are ORed into one bit per rank by DPP moves - no shared memory, and no barrier unless the block waits
//   - the resident rows are all requested before any is used, with one wait for the lot, then staged with the
//     same `0.0f +`; the mapped rows follow, so the PCIe reads do not queue behind one another
#include "strata/laminae/combine_cpu.hpp"

#if STRATA_LAMINAE

#include "strata/kernels/dp4a.hpp"
#include "strata/core/geometry.hpp"
#include <cuda_runtime.h>
#include "../../kernels/cuda/s26_tsum.cuh"   // the engine's DPP lane exchange (row_xmask / permlanex16)
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace strata::laminae {
namespace {

// The compiled model's top-k.  The kernel holds one part per rank in registers and one hit flag per rank in a
// shared int, so the bound is what an int mask can carry.
constexpr int kRanks = strata::core::kCompiledGeometry.n_expert_used;
static_assert(kRanks >= 1 && kRanks <= 16, "laminae combine: top-k must be 1..16");

constexpr int kLanesPerBlock = 128;   // the width the combine this replaces already launches with

__device__ __forceinline__ void sync_block() { __syncthreads(); }
__device__ __forceinline__ void acquire_system() { __threadfence_system(); }
__device__ __forceinline__ void spin_until(const volatile uint32_t* flag, uint32_t target) {
    while (*flag < target) strata_spin_pause();
}

// The weighted sum and the shared expert: rank 0 scaled, then ranks 1.. by fmaf in rank order, then the
// shared-expert vector (gated or not).  Both kernels below end here, so the order the bits rest on is written once.
template <bool WITH_GATE>
__device__ __forceinline__ void weigh_and_store(const float4 (&part)[kRanks], const float* weight, const float4* shared,
                                                const float* gate, float4* out, int64_t token, int64_t vec_len,
                                                int64_t vec) {
    weight += token * kRanks;
    const float w0 = __ldg(weight + 0);
    float4 acc = make_float4(part[0].x * w0, part[0].y * w0, part[0].z * w0, part[0].w * w0);
#pragma unroll
    for (int e = 1; e < kRanks; ++e) {
        const float we = __ldg(weight + e);
        acc.x = fmaf(part[e].x, we, acc.x);
        acc.y = fmaf(part[e].y, we, acc.y);
        acc.z = fmaf(part[e].z, we, acc.z);
        acc.w = fmaf(part[e].w, we, acc.w);
    }

    float4 side = shared[token * vec_len + vec];
    if constexpr (WITH_GATE) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
        const float sigmoid = __fdividef(1.0f, 1.0f + __expf(-gate[token]));
        side.x *= sigmoid;
        side.y *= sigmoid;
        side.z *= sigmoid;
        side.w *= sigmoid;
        acc.x += side.x;
        acc.y += side.y;
        acc.z += side.z;
        acc.w += side.w;
    } else {
        acc.x += side.x;
        acc.y += side.y;
        acc.z += side.z;
        acc.w += side.w;
    }
    out[token * vec_len + vec] = acc;
}

template <bool WITH_GATE>
__global__ void fused_combine(const volatile float4* mapped, const float4* __restrict__ resident,
                              const int32_t* __restrict__ resident_rows, const int32_t* __restrict__ resident_count,
                              const float* __restrict__ weight, const float4* __restrict__ shared,
                              const float* __restrict__ gate, float4* __restrict__ out, int64_t vec_len,
                              const volatile uint32_t* wait_flag, uint32_t wait_value) {
    const int64_t token = blockIdx.y;

    // Which of this token's ranks the GPU already computed.  One lane per rank scans the hit list; a rank that is
    // not in it has to come from the mapped buffer, which is what makes the block wait on the host.
    __shared__ int on_gpu[kRanks];
    __shared__ int needs_host;
    if (threadIdx.x == 0) needs_host = 0;
    sync_block();
    if (int(threadIdx.x) < kRanks) {
        const int rank_row = int(token) * kRanks + int(threadIdx.x);
        const int listed = *resident_count;
        int already = 0;
        for (int i = 0; i < listed; ++i) already |= resident_rows[i] == rank_row;
        on_gpu[threadIdx.x] = already;
        if (!already) atomicOr(&needs_host, 1);
    }
    sync_block();

    const int64_t vec = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool in_range = vec < vec_len;

    // The VRAM parts first: they do not depend on the host flag, so their latency overlaps the poll below.
    float4 part[kRanks];
#pragma unroll
    for (int e = 0; e < kRanks; ++e) {
        if (in_range && on_gpu[e]) {
            const float4 got = resident[(token * kRanks + e) * vec_len + vec];
            part[e] = make_float4(0.0f + got.x, 0.0f + got.y, 0.0f + got.z, 0.0f + got.w);
        }
    }

    if (wait_flag != nullptr && needs_host && threadIdx.x == 0) {
        spin_until(wait_flag, wait_value);
        acquire_system();
    }
    sync_block();
    if (wait_flag != nullptr && needs_host) acquire_system();   // every wave acquires the mapped rows for itself
    if (!in_range) return;

#pragma unroll
    for (int e = 0; e < kRanks; ++e) {
        if (!on_gpu[e]) part[e] = const_cast<const float4*>(mapped)[(token * kRanks + e) * vec_len + vec];
    }

    weigh_and_store<WITH_GATE>(part, weight, shared, gate, out, token, vec_len, vec);
}

// ---- STRATA_COMBINE_WAVE ---------------------------------------------------------------------------------

constexpr int kWaveLanes = 32;
constexpr int kEveryRank = (1 << kRanks) - 1;

// OR of a value over the wavefront, by DPP moves; every lane leaves with the same word.
template <int PARTNER>
__device__ __forceinline__ int across(int v) {
    return __float_as_int(::strata::kernels::s26ts::xmov<PARTNER>(__int_as_float(v)));
}
__device__ __forceinline__ int wave_or(int v) {
    v |= across<16>(v);
    v |= across<8>(v);
    v |= across<4>(v);
    v |= across<2>(v);
    v |= across<1>(v);
#if defined(__HIP_PLATFORM_AMD__)
    return __builtin_amdgcn_readfirstlane(v);   // the same in every lane: let the compiler know it is uniform
#else
    return v;
#endif
}

// Every outstanding vector-memory load has landed.  The gfx11 S_WAITCNT simm16 is expcnt [2:0], lgkmcnt [9:4],
// vmcnt [15:10] (gfx10 and gfx12 lay it out differently): vmcnt(0), the other two left at their maximum (no wait).
// Elsewhere nothing - the compiler then places its own waits, the same order, only not as early.
__device__ __forceinline__ void loads_landed() {
#if defined(__HIP_PLATFORM_AMD__) && defined(__GFX11__)
    __builtin_amdgcn_s_waitcnt(0x7 | (0x3f << 4));
#endif
}

template <bool WITH_GATE>
__global__ void fused_combine_wave(const volatile float4* mapped, const float4* __restrict__ resident,
                                   const int32_t* __restrict__ resident_rows,
                                   const int32_t* __restrict__ resident_count, const float* __restrict__ weight,
                                   const float4* __restrict__ shared, const float* __restrict__ gate,
                                   float4* __restrict__ out, int64_t vec_len, const volatile uint32_t* wait_flag,
                                   uint32_t wait_value) {
    const int64_t token = blockIdx.y;

    // Which of this token's ranks the GPU already computed, as a bit per rank.  Every wavefront reads the hit list
    // for itself, a lane taking every 32nd entry, and ORs what its lanes found, so the list is read in one or two
    // parallel loads instead of entry by entry.  A rank that is not in the list has to come from the mapped
    // buffer, which is what makes the block wait on the host.
    int found = 0;
    {
        const int listed = *resident_count;
        const int first_row = int(token) * kRanks;
        for (int i = int(threadIdx.x) & (kWaveLanes - 1); i < listed; i += kWaveLanes) {
            const unsigned rank = unsigned(resident_rows[i] - first_row);
            if (rank < unsigned(kRanks)) found |= 1 << rank;
        }
    }
    const int on_gpu = wave_or(found);
    const bool needs_host = on_gpu != kEveryRank;

    const int64_t vec = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool in_range = vec < vec_len;

    // The VRAM parts first: they do not depend on the host flag, so their latency overlaps the poll below.  Only
    // the loads are issued here - nothing consumes them yet, so they go out back to back.
    float4 part[kRanks];
#pragma unroll
    for (int e = 0; e < kRanks; ++e) {
        if (in_range && ((on_gpu >> e) & 1)) part[e] = resident[(token * kRanks + e) * vec_len + vec];
    }

    if (wait_flag != nullptr && needs_host && threadIdx.x == 0) {
        spin_until(wait_flag, wait_value);
        acquire_system();
    }
    if (wait_flag != nullptr) sync_block();   // the only barrier: nothing is shared but the poll's outcome
    if (wait_flag != nullptr && needs_host) acquire_system();   // every wave acquires the mapped rows for itself
    if (!in_range) return;

    // One wait for all the resident loads, then their `0.0f +`.  Said explicitly because the mapped loads below
    // reuse the registers of the ranks the host owns: left to itself the compiler cannot tell that no load is
    // pending on those and waits before each one, which would line the PCIe reads up behind each other.
    loads_landed();
#pragma unroll
    for (int e = 0; e < kRanks; ++e) {
        if ((on_gpu >> e) & 1) {
            part[e] = make_float4(0.0f + part[e].x, 0.0f + part[e].y, 0.0f + part[e].z, 0.0f + part[e].w);
        }
    }
#pragma unroll
    for (int e = 0; e < kRanks; ++e) {
        if (!((on_gpu >> e) & 1)) part[e] = const_cast<const float4*>(mapped)[(token * kRanks + e) * vec_len + vec];
    }

    weigh_and_store<WITH_GATE>(part, weight, shared, gate, out, token, vec_len, vec);
}

// Read once a process, at the first launch.
bool wave_combine() {
    static const bool wave_on = [] {
        const char* set = std::getenv("STRATA_COMBINE_WAVE");
        return set != nullptr && std::atoi(set) != 0;
    }();
    return wave_on;
}

}  // namespace

bool combine_cpu_supported(const float* host_rows, const float* gpu_rows, const float* side_rows,
                           const float* dst, int64_t row_len, int64_t k, int tokens) {
    if (k != kRanks || tokens < 1 || row_len <= 0 || (row_len & 3) != 0) return false;
    if (host_rows == nullptr || gpu_rows == nullptr || side_rows == nullptr || dst == nullptr) return false;
    const uintptr_t ends = uintptr_t(host_rows) | uintptr_t(gpu_rows) | uintptr_t(side_rows) | uintptr_t(dst);
    return (ends & 15u) == 0;
}

bool combine_multi_cpu(const float* host_rows, const float* gpu_rows, const int32_t* gpu_row_ids,
                       const int32_t* gpu_row_count, const float* rank_weight, const float* side_rows,
                       const float* side_gate, float* dst, int64_t row_len, int tokens, void* queue,
                       const uint32_t* host_flag, uint32_t host_target, std::string& why, CombineBuild build) {
    if (queue == nullptr || !combine_cpu_supported(host_rows, gpu_rows, side_rows, dst, row_len, kRanks, tokens)) {
        why = "verify combine: the cpu-row combine needs a stream, 10 ranks and aligned rows a multiple of 4 wide";
        return false;
    }
    const int64_t vec_len = row_len >> 2;
    const dim3 grid(unsigned((vec_len + kLanesPerBlock - 1) / kLanesPerBlock), unsigned(tokens));
    const auto on = static_cast<cudaStream_t>(queue);
    const auto* mapped = reinterpret_cast<const volatile float4*>(host_rows);
    const auto* resident = reinterpret_cast<const float4*>(gpu_rows);
    const auto* side = reinterpret_cast<const float4*>(side_rows);
    auto* out = reinterpret_cast<float4*>(dst);
    const auto* flag = reinterpret_cast<const volatile uint32_t*>(host_flag);
    const bool wave = build == CombineBuild::kWave || (build == CombineBuild::kSwitch && wave_combine());
    if (wave) {
        if (side_gate != nullptr) {
            fused_combine_wave<true><<<grid, kLanesPerBlock, 0, on>>>(mapped, resident, gpu_row_ids, gpu_row_count,
                                                                      rank_weight, side, side_gate, out, vec_len,
                                                                      flag, host_target);
        } else {
            fused_combine_wave<false><<<grid, kLanesPerBlock, 0, on>>>(mapped, resident, gpu_row_ids, gpu_row_count,
                                                                       rank_weight, side, nullptr, out, vec_len,
                                                                       flag, host_target);
        }
    } else if (side_gate != nullptr) {
        fused_combine<true><<<grid, kLanesPerBlock, 0, on>>>(mapped, resident, gpu_row_ids, gpu_row_count,
                                                             rank_weight, side, side_gate, out, vec_len, flag,
                                                             host_target);
    } else {
        fused_combine<false><<<grid, kLanesPerBlock, 0, on>>>(mapped, resident, gpu_row_ids, gpu_row_count,
                                                              rank_weight, side, nullptr, out, vec_len, flag,
                                                              host_target);
    }
    const auto launched = cudaGetLastError();
    if (launched != cudaSuccess) {
        why = std::string("verify combine: ") + cudaGetErrorString(launched);
        return false;
    }
    return true;
}

}  // namespace strata::laminae

#endif  // STRATA_LAMINAE
