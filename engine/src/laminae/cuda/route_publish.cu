// src/laminae/cuda/route_publish.cu - STRATA_ROUTE_PUBLISH: the batched top-10 and the CPU experts' doorbell in
// one launch (include/strata/laminae/route_publish.hpp).
//
// route_row below is route_multi's row (src/kernels/cuda/native_router.cu), character for character.  It is a
// COPY and not a refactor on purpose: lifting that body into a shared __forceinline__ changed route_multi's own
// instruction selection (commutative v_add_f32 / v_mul_f32 operands swapped), and the switch-off arm has to
// leave the shipped kernel byte for byte as it is so an A/B measures the fuse and nothing else.  The same goes
// for warp_sum / warp_max and the pointer check: this layer carries its own copies rather than making the
// upstream file export them.  Edit both when the donor changes - and note that this kernel's own gate is a
// bitwise one (the parity of the published rows), so a drift shows up as a wrong result, not as a slow one.
#include "strata/laminae/route_publish.hpp"

#if STRATA_LAMINAE

#include <cuda_runtime.h>
#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace strata::laminae {
namespace {

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value += __shfl_xor_sync(0xffffffffu, value, mask, 32);
    return value;
}
__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, mask, 32));
    return value;
}
bool valid(const void* p, size_t bytes) {
    const auto address = reinterpret_cast<uintptr_t>(p);
    return p && address % 4 == 0 && bytes <= UINTPTR_MAX - address;
}

// route_multi's row, character for character (see the file header)
__device__ __forceinline__ void route_row(const float* __restrict__ logits, int32_t* __restrict__ ids,
                                          float* __restrict__ weights, int tk) {
    logits += (size_t) tk * 512; ids += (size_t) tk * 10; weights += (size_t) tk * 10;
    const int lane = threadIdx.x;
    float values[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) values[i] = logits[lane + i * 32];
    __syncwarp();
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < 10; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 16; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = expert;
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < 10) weights[lane] = selected * inverse_selected_sum;
}

// route_multi's rows and then doorbell_publish_res's copies in ONE launch - the launch before the CPU experts'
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
__launch_bounds__(1024, 1)
__global__ void route_publish_res(const float* __restrict__ logits, int32_t* __restrict__ ids,
                                  float* __restrict__ weights, int n_tok, const float* __restrict__ x,
                                  const int32_t* __restrict__ d_res, int n_expert, int row, float* x_out,
                                  int32_t* ids_out, uint32_t* seq, int per_token) {
    const int tk = (int) threadIdx.y;
    if (tk < n_tok) route_row(logits, ids, weights, tk);
    __shared__ int miss_tok[8];
    const int t = (int) (threadIdx.y * 32 + threadIdx.x), k = n_tok * 10;
    if (t < n_tok) miss_tok[t] = 0;
    __syncthreads();
    int any_miss = 0;
    for (int i = t; i < k; i += 1024) {
        const int32_t id = ids[i];
        ids_out[i] = id;
        if (d_res == nullptr || id < 0 || id >= n_expert || d_res[id] < 0) {
            any_miss = 1;
            atomicOr(&miss_tok[i / 10], 1);
        }
    }
    if (__syncthreads_or(any_miss)) {   // a barrier: miss_tok is complete here
        for (int tt = 0; tt < n_tok; ++tt) {
            if (per_token && !miss_tok[tt]) continue;
            const int base = tt * row;
            if ((row & 3) == 0 &&
                ((reinterpret_cast<uintptr_t>(x + base) | reinterpret_cast<uintptr_t>(x_out + base)) & 15u) == 0) {
                const float4* src = reinterpret_cast<const float4*>(x + base);
                float4* dst = reinterpret_cast<float4*>(x_out + base);
                for (int i = t; i < row / 4; i += 1024) dst[i] = src[i];
            } else {
                for (int i = t; i < row; i += 1024) x_out[base + i] = x[base + i];
            }
        }
        __threadfence_system();
    } else if (t < k) {
        __threadfence_system();
    }
    __syncthreads();
    if (t == 0) {
        *(volatile uint32_t*) seq = *(volatile uint32_t*) seq + 1u;
#if defined(__HIPCC__)  // upstream 697: HIP only; on RDNA4 the volatile store alone can sit in L2 until the stream syncs
        __threadfence_system();
#endif
    }
}

}  // namespace

void route_top10_publish_res(const float* logits, int32_t* ids, float* weights, int n_tok, const float* x,
                             const int32_t* d_res, int n_expert, int64_t row, float* x_out, int32_t* ids_out,
                             uint32_t* seq, bool per_token, void* stream) {
    if (!stream || n_tok < 1 || n_tok > 8 || row < 1 || row > INT32_MAX ||
        !valid(logits, (size_t) n_tok * 512 * 4) || !valid(ids, (size_t) n_tok * 10 * 4) ||
        !valid(weights, (size_t) n_tok * 10 * 4))
        throw std::invalid_argument("native router + publish requires a stream, 1..8 tokens and aligned buffers");
    route_publish_res<<<1, dim3(32, 32), 0, static_cast<cudaStream_t>(stream)>>>(
        logits, ids, weights, n_tok, x, d_res, n_expert, (int) row, x_out, ids_out, seq, per_token ? 1 : 0);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

}  // namespace strata::laminae

#endif  // STRATA_LAMINAE
