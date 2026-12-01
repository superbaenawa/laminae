// Copyright (C) 2026 BaeNAWA
// SPDX-License-Identifier: GPL-3.0-or-later
// src/laminae/cuda/route_publish.cu - STRATA_ROUTE_PUBLISH: the batched top-10 and the CPU experts' doorbell in
// one launch (include/strata/laminae/route_publish.hpp).
//
// route_one below selects the same ten experts and the same ten weights as the engine's route_multi
// (src/kernels/cuda/native_router.cu), BIT FOR BIT, and is written here in the layer's own terms rather than
// lifted from that file.  What it may not change is the arithmetic ORDER, which is what the bits rest on:
//   - the running softmax sum is accumulated over a lane's sixteen experts in index order
//   - every cross-lane fold pairs lanes 16, 8, 4, 2, 1 apart, in that order
//   - the ten selected weights are summed in rank order on the lane that owns each winner
//   - the floor on that sum and the reciprocal that follows are applied exactly where they are below
// Names, helper boundaries and control flow are this layer's; those four orders are not.  Why the engine's own
// file does NOT factor this out the same way: hoisting route_multi's body into a shared __forceinline__ moved
// that kernel's instruction selection, and the switch-off arm has to leave the shipped kernel byte for byte as
// it is so an A/B measures the fuse and nothing else.  Here there is no such constraint - this is a kernel of
// the layer's own, and its gate is src/laminae/tests/route_publish_parity.cpp, which runs route_multi and this
// kernel on the same logits and compares the published ids and weights bit for bit.
//
// STRATA_ROUTE_DPP=1 launches route_publish_res_dpp instead: the same ids and weights, the same rows
// published, the same single doorbell step.  Unset or 0 keeps route_publish_res, which compiles to
// what it always did.  What the DPP kernel does differently:
//   - every cross-lane exchange is a DPP move (one VALU instruction) rather than __shfl_xor_sync, which HIP lowers
//     to ds_bpermute on the LDS pipeline; same partners, same order, so the same value arrives
//   - the tokens that missed are one shared word, a bit per token, read after a plain barrier, rather than a
//     shared flag per token and __syncthreads_or
#include "strata/laminae/route_publish.hpp"

#if STRATA_LAMINAE

#include <cuda_runtime.h>
#include "../../kernels/cuda/s26_tsum.cuh"   // the engine's DPP lane exchange (row_xmask / permlanex16)
#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace strata::laminae {
namespace {

constexpr int kWarp = 32;             // lanes that route one token together
constexpr int kRowExperts = 512;         // experts in a row
constexpr int kTopK = 10;             // experts published per token
constexpr int kPerLane = kRowExperts / kWarp;
constexpr int kMaxTokens = 8;         // the widest verify window this fused launch serves
constexpr int kThreads = 1024;        // threads in the single block (see the kernel note)
constexpr unsigned kAllLanes = 0xffffffffu;
constexpr float kWeightFloor = 6.103515625e-5f;   // 2^-14: keeps the weight normalisation off zero

// Cross-lane folds.  THE PAIRING ORDER IS PART OF THE RESULT: the same values folded in a different order land
// on different bits, and these have to land on route_multi's.
__device__ __forceinline__ float lane_sum(float acc) {
#pragma unroll
    for (int partner = kWarp / 2; partner > 0; partner >>= 1) {
        acc += __shfl_xor_sync(kAllLanes, acc, partner, kWarp);
    }
    return acc;
}

__device__ __forceinline__ float lane_peak(float acc) {
#pragma unroll
    for (int partner = kWarp / 2; partner > 0; partner >>= 1) {
        acc = fmaxf(acc, __shfl_xor_sync(kAllLanes, acc, partner, kWarp));
    }
    return acc;
}

// The same two folds and the (value, id) tournament of the top-k rounds, with the exchange done by DPP moves
// (STRATA_ROUTE_DPP).  Same partners in the same order.
template <int PARTNER>
__device__ __forceinline__ float across(float v) { return ::strata::kernels::s26ts::xmov<PARTNER>(v); }
template <int PARTNER>
__device__ __forceinline__ int across(int v) { return __float_as_int(across<PARTNER>(__int_as_float(v))); }

template <bool BY_DPP>
__device__ __forceinline__ float fold_sum(float acc) {
    if constexpr (BY_DPP) {
        acc += across<16>(acc);
        acc += across<8>(acc);
        acc += across<4>(acc);
        acc += across<2>(acc);
        acc += across<1>(acc);
        return acc;
    } else {
        return lane_sum(acc);
    }
}

template <bool BY_DPP>
__device__ __forceinline__ float fold_peak(float acc) {
    if constexpr (BY_DPP) {
        acc = fmaxf(acc, across<16>(acc));
        acc = fmaxf(acc, across<8>(acc));
        acc = fmaxf(acc, across<4>(acc));
        acc = fmaxf(acc, across<2>(acc));
        acc = fmaxf(acc, across<1>(acc));
        return acc;
    } else {
        return lane_peak(acc);
    }
}

template <int PARTNER>
__device__ __forceinline__ void take_rival(float& best, int& winner) {
    const float rival = across<PARTNER>(best);
    const int rival_id = across<PARTNER>(winner);
    if (rival > best || (rival == best && rival_id < winner)) { best = rival; winner = rival_id; }
}

// Named for what they guard rather than for the primitive: the warp barrier that makes a lane's sixteen logits
// readable, the block barrier that makes the miss flags readable, and the fence that has to retire every store a
// consumer may read before the doorbell moves.
__device__ __forceinline__ void sync_block() { __syncthreads(); }
__device__ __forceinline__ void sync_lanes() { __syncwarp(); }
__device__ __forceinline__ void publish_fence() { __threadfence_system(); }

// Host-side sanity for a buffer the kernel will index: present, 4-byte aligned, and its span does not wrap.
bool addressable(const void* ptr, size_t bytes) {
    const auto base = reinterpret_cast<uintptr_t>(ptr);
    return ptr != nullptr && base % 4 == 0 && bytes <= UINTPTR_MAX - base;
}

// One token's routing, by one warp.  Lane L holds experts L, L + 32, ... L + 480.
template <bool BY_DPP>
__device__ __forceinline__ void route_one(const float* __restrict__ logits, int32_t* __restrict__ ids,
                                          float* __restrict__ weights, int token) {
    const int lane = int(threadIdx.x);
    logits += size_t(token) * kRowExperts;
    ids += size_t(token) * kTopK;
    weights += size_t(token) * kTopK;

    float prob[kPerLane];
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) prob[i] = logits[lane + i * kWarp];
    sync_lanes();

    // Softmax over the row: shift by the row maximum, then normalise by the row sum.
    float peak = -INFINITY;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) peak = fmaxf(peak, prob[i]);
    peak = fold_peak<BY_DPP>(peak);
    float mass = 0.0f;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
        prob[i] = expf(prob[i] - peak);
        mass += prob[i];
    }
    const float norm = 1.0f / fold_sum<BY_DPP>(mass);
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
        prob[i] *= norm;
        if (__isnanf(prob[i])) prob[i] = -FLT_MAX;   // a NaN has to lose every comparison below, not win them
    }

    // Ten rounds of argmax across the warp.  Equal probabilities go to the lower expert id, so a duplicate does
    // not publish a different row depending on which lane happened to hold it.  The winner's own lane retires it
    // and banks its weight, so the selected sum accumulates in rank order.
    float mine = 0.0f, picked = 0.0f;
    for (int rank = 0; rank < kTopK; ++rank) {
        float best = prob[0];
        int winner = lane;
#pragma unroll
        for (int i = 1; i < kPerLane; ++i) {
            if (prob[i] > best) { best = prob[i]; winner = lane + i * kWarp; }
        }
        if constexpr (BY_DPP) {
            take_rival<16>(best, winner);
            take_rival<8>(best, winner);
            take_rival<4>(best, winner);
            take_rival<2>(best, winner);
            take_rival<1>(best, winner);
        } else {
#pragma unroll
            for (int partner = kWarp / 2; partner > 0; partner >>= 1) {
                const float rival = __shfl_xor_sync(kAllLanes, best, partner, kWarp);
                const int rival_id = __shfl_xor_sync(kAllLanes, winner, partner, kWarp);
                if (rival > best || (rival == best && rival_id < winner)) { best = rival; winner = rival_id; }
            }
        }
        if ((winner & (kWarp - 1)) == lane) {
            prob[winner / kWarp] = -INFINITY;
            ids[rank] = winner;
            picked += best;
        }
        if (rank == lane) mine = best;   // lane r carries rank r's weight to the store below
    }
    picked = fmaxf(fold_sum<BY_DPP>(picked), kWeightFloor);
    const float scale = 1.0f / picked;
    if (lane < kTopK) weights[lane] = mine * scale;
}

// The second half of both kernels below: once any token missed, the activation rows (with per_token, only those of
// the tokens `missed` names), the fence that retires them (or, with nothing to copy, the stores of ids_out), then
// one barrier and the doorbell step.
template <typename Missed>
__device__ __forceinline__ void publish_and_ring(bool any_missed, Missed missed, int per_token, const float* x,
                                                 float* x_out, int n_tok, int row, int slot, int published,
                                                 uint32_t* seq) {
    if (any_missed) {
        for (int tok = 0; tok < n_tok; ++tok) {
            if (per_token && !missed(tok)) continue;
            const int base = tok * row;
            const uintptr_t ends = reinterpret_cast<uintptr_t>(x + base) | reinterpret_cast<uintptr_t>(x_out + base);
            if ((row & 3) == 0 && (ends & 15u) == 0) {
                const float4* src = reinterpret_cast<const float4*>(x + base);
                float4* dst = reinterpret_cast<float4*>(x_out + base);
                for (int i = slot; i < row / 4; i += kThreads) dst[i] = src[i];
            } else {
                for (int i = slot; i < row; i += kThreads) x_out[base + i] = x[base + i];
            }
        }
        publish_fence();
    } else if (slot < published) {
        publish_fence();
    }
    sync_block();

    if (slot == 0) {
        *(volatile uint32_t*) seq = *(volatile uint32_t*) seq + 1u;
#if defined(__HIPCC__)  // upstream 697: HIP only; on RDNA4 the volatile store alone can sit in L2 until the stream syncs
        publish_fence();
#endif
    }
}

// The window's routing and then doorbell_publish_res's copies in ONE launch - the launch before the CPU experts'
// doorbell, removed from the critical path to the pool.  One block (the ring increment has to be last and a
// grid-wide order is not expressible), 32 warps: warps 0..7 route the window's 1..8 tokens, all 1024 threads
// copy.  Three things are deliberately not the donor kernel's:
//   - 1024 threads, not 256: the width doorbell_publish_res_kernel already launches with, so the merge does not
//     quietly narrow the publish to a quarter of the stores in flight over PCIe
//   - float4 stores when the row and both pointers allow, which the scalar doorbell_publish_res_kernel never had
//   - per_token: only the rows of the tokens that route a non-resident expert, not the whole window on any miss.
//     The pool reads a token's row only for the (token, expert) pairs it computes; the lookahead and the L3
//     prefetch read it as a prediction, which "never changes which experts are computed or how", so both modes
//     publish the same bits to every consumer that can change an output.
__launch_bounds__(kThreads, 1)
__global__ void route_publish_res(const float* __restrict__ logits, int32_t* __restrict__ ids,
                                  float* __restrict__ weights, int n_tok, const float* __restrict__ x,
                                  const int32_t* __restrict__ d_res, int n_expert, int row, float* x_out,
                                  int32_t* ids_out, uint32_t* seq, int per_token) {
    const int token = int(threadIdx.y);
    if (token < n_tok) route_one<false>(logits, ids, weights, token);

    __shared__ int token_missed[kMaxTokens];
    const int slot = int(threadIdx.y) * kWarp + int(threadIdx.x);
    const int published = n_tok * kTopK;
    if (slot < n_tok) token_missed[slot] = 0;
    sync_block();

    int missed = 0;
    for (int i = slot; i < published; i += kThreads) {
        const int32_t expert = ids[i];
        ids_out[i] = expert;
        if (d_res == nullptr || expert < 0 || expert >= n_expert || d_res[expert] < 0) {
            missed = 1;
            atomicOr(&token_missed[i / kTopK], 1);
        }
    }

    // __syncthreads_or is also a barrier: token_missed is complete when it returns
    publish_and_ring(__syncthreads_or(missed), [&](int tok) { return token_missed[tok]; }, per_token, x, x_out, n_tok,
                     row, slot, published, seq);
}

// STRATA_ROUTE_DPP: route_publish_res with the exchanges done by DPP moves and the missed tokens kept as one
// shared word.  Launched the same way, and publishes the same things.
__launch_bounds__(kThreads, 1)
__global__ void route_publish_res_dpp(const float* __restrict__ logits, int32_t* __restrict__ ids,
                                      float* __restrict__ weights, int n_tok, const float* __restrict__ x,
                                      const int32_t* __restrict__ d_res, int n_expert, int row, float* x_out,
                                      int32_t* ids_out, uint32_t* seq, int per_token) {
    static_assert(kMaxTokens <= 32, "a bit per token in one int");
    const int token = int(threadIdx.y);
    if (token < n_tok) route_one<true>(logits, ids, weights, token);

    __shared__ int missed_tokens;   // bit t: token t routes an expert that is not resident
    const int slot = int(threadIdx.y) * kWarp + int(threadIdx.x);
    const int published = n_tok * kTopK;
    if (slot == 0) missed_tokens = 0;
    sync_block();

    for (int i = slot; i < published; i += kThreads) {
        const int32_t expert = ids[i];
        ids_out[i] = expert;
        if (d_res == nullptr || expert < 0 || expert >= n_expert || d_res[expert] < 0) {
            atomicOr(&missed_tokens, 1 << (i / kTopK));
        }
    }

    sync_block();   // missed_tokens is complete here
    const int missed = missed_tokens;
    publish_and_ring(missed != 0, [&](int tok) { return (missed >> tok) & 1; }, per_token, x, x_out, n_tok, row, slot,
                     published, seq);
}

// STRATA_ROUTE_DPP, read once a process at the first launch.
bool dpp_switch() {
    static const bool dpp_on = [] {
        const char* set = std::getenv("STRATA_ROUTE_DPP");
        return set != nullptr && std::atoi(set) != 0;
    }();
    return dpp_on;
}

}  // namespace

void route_top10_publish_res(const float* logits, int32_t* ids, float* weights, int n_tok, const float* x,
                             const int32_t* d_res, int n_expert, int64_t row, float* x_out, int32_t* ids_out,
                             uint32_t* seq, bool per_token, void* stream, RouteBuild build) {
    const bool usable = stream != nullptr && n_tok >= 1 && n_tok <= kMaxTokens && row >= 1 && row <= INT32_MAX &&
                        addressable(logits, size_t(n_tok) * kRowExperts * sizeof(float)) &&
                        addressable(ids, size_t(n_tok) * kTopK * sizeof(int32_t)) &&
                        addressable(weights, size_t(n_tok) * kTopK * sizeof(float));
    if (!usable) {
        throw std::invalid_argument("native router + publish requires a stream, 1..8 tokens and aligned buffers");
    }
    const bool dpp = build == RouteBuild::kDpp || (build == RouteBuild::kSwitch && dpp_switch());
    if (dpp) {
        route_publish_res_dpp<<<1, dim3(kWarp, kThreads / kWarp), 0, static_cast<cudaStream_t>(stream)>>>(
            logits, ids, weights, n_tok, x, d_res, n_expert, (int) row, x_out, ids_out, seq, per_token ? 1 : 0);
    } else {
        route_publish_res<<<1, dim3(kWarp, kThreads / kWarp), 0, static_cast<cudaStream_t>(stream)>>>(
            logits, ids, weights, n_tok, x, d_res, n_expert, (int) row, x_out, ids_out, seq, per_token ? 1 : 0);
    }
    const auto launched = cudaGetLastError();
    if (launched != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(launched));
    }
}

}  // namespace strata::laminae

#endif  // STRATA_LAMINAE
