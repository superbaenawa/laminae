// src/laminae/cuda/combine_cpu.cu - STRATA_COMBINE_CPU / STRATA_WAIT_FUSE
// (include/strata/laminae/combine_cpu.hpp).
//
// combine_cpu_k10_vec4 is combine_k10_vec4 (src/kernels/cuda/native_moe.cu) reading every part where the window
// left it - the GPU's rows in `hit4` and the CPU's in the mapped buffer - instead of from a `parts` buffer that
// copy_rows_from_mapped and moe_hit_add had to fill first.  Bitwise those two launches: copy_rows_from_mapped
// writes +0.0 into a hit row and moe_hit_add then adds hit_out onto it, which is what `0.0f + h` is here; a CPU
// row is the mapped bytes either way.
//
// STRATA_WAIT_FUSE (wait_flag != nullptr): the wait_flag_ge launch folded in as well.  Two things are
// deliberately not the donor kernel's, both aimed at what made the upstream rows-wait a loss on a discrete PCIe
// card:
//   - 128 threads a block, the width the combine this replaces already launches with, not 64: half as many
//     blocks poll the host flag across PCIe for the same parallelism over the row
//   - a block whose token routes no CPU row does not poll at all, and the blocks that do poll only after their
//     VRAM hit rows are loaded, so the flag's PCIe latency overlaps the reads that do not depend on it
//
// Folding the wait in is only sound where a shader can ACQUIRE at system scope; the caller's gate decides that
// (src/laminae/verify_hooks.cpp, ticket 42).
#include "strata/laminae/combine_cpu.hpp"

#if STRATA_LAMINAE

#include "strata/kernels/dp4a.hpp"
#include "strata/core/geometry.hpp"
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace strata::laminae {
namespace {

// the donor's rank count: the kernel is written for exactly this many ranks (<= 16: the hit mask is an int)
constexpr int KU = strata::core::kCompiledGeometry.n_expert_used;
static_assert(KU >= 1 && KU <= 16, "laminae combine: top-k must be 1..16");

template <bool GATED>
__global__ void combine_cpu_k10_vec4(const volatile float4* cpu4, const float4* __restrict__ hit4,
                                     const int32_t* __restrict__ hit_rows, const int32_t* __restrict__ count,
                                     const float* __restrict__ weights, const float4* __restrict__ shared4,
                                     const float* __restrict__ sg, float4* __restrict__ output4, int64_t n4,
                                     const volatile uint32_t* wait_flag, uint32_t wait_value) {
    const int64_t tk = blockIdx.y;
    __shared__ int hit[KU];
    __shared__ int want_cpu;
    if (threadIdx.x == 0) want_cpu = 0;
    __syncthreads();
    if ((int) threadIdx.x < KU) {
        const int row = (int) tk * KU + (int) threadIdx.x, c = *count;
        int h = 0;
        for (int i = 0; i < c; ++i) h |= hit_rows[i] == row;
        hit[threadIdx.x] = h;
        if (!h) atomicOr(&want_cpu, 1);
    }
    __syncthreads();
    const int64_t c4 = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool live = c4 < n4;
    float4 p[KU];
#pragma unroll
    for (int e = 0; e < KU; ++e)
        if (live && hit[e]) {
            const float4 h = hit4[(tk * KU + e) * n4 + c4];
            p[e] = make_float4(0.0f + h.x, 0.0f + h.y, 0.0f + h.z, 0.0f + h.w);
        }
    // the host flag, after the reads that do not need it; a token with no CPU row never looks at it
    if (wait_flag != nullptr && want_cpu && threadIdx.x == 0) {
        while (*wait_flag < wait_value) strata_spin_pause();
        __threadfence_system();
    }
    __syncthreads();
    if (wait_flag != nullptr && want_cpu) __threadfence_system();   // every wave's acquire of the mapped rows
    if (!live) return;
#pragma unroll
    for (int e = 0; e < KU; ++e)
        if (!hit[e]) p[e] = const_cast<const float4*>(cpu4)[(tk * KU + e) * n4 + c4];
    weights += tk * KU;
    const float w0 = __ldg(weights + 0);
    float4 sum = make_float4(p[0].x * w0, p[0].y * w0, p[0].z * w0, p[0].w * w0);
#pragma unroll
    for (int e = 1; e < KU; ++e) {
        const float w = __ldg(weights + e);
        sum.x = fmaf(p[e].x, w, sum.x);
        sum.y = fmaf(p[e].y, w, sum.y);
        sum.z = fmaf(p[e].z, w, sum.z);
        sum.w = fmaf(p[e].w, w, sum.w);
    }
    float4 sh = shared4[tk * n4 + c4];
    if constexpr (GATED) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
        const float g = __fdividef(1.0f, 1.0f + __expf(-sg[tk]));
        sh.x *= g; sh.y *= g; sh.z *= g; sh.w *= g;
        sum.x += sh.x; sum.y += sh.y; sum.z += sh.z; sum.w += sh.w;
    } else {
        sum.x += sh.x; sum.y += sh.y; sum.z += sh.z; sum.w += sh.w;
    }
    output4[tk * n4 + c4] = sum;
}

}  // namespace

bool combine_cpu_supported(const float* cpu, const float* hit, const float* shared, const float* output,
                           int64_t n_embd, int64_t k, int n_tok) {
    return k == KU && n_tok >= 1 && n_embd > 0 && (n_embd & 3) == 0 && cpu != nullptr && hit != nullptr &&
           shared != nullptr && output != nullptr &&
           ((((uintptr_t) cpu | (uintptr_t) hit | (uintptr_t) shared | (uintptr_t) output) & 15u) == 0);
}

void combine_multi_cpu(const float* cpu, const float* hit, const int32_t* hit_rows, const int32_t* count,
                       const float* weights, const float* shared, const float* shared_gate, float* output,
                       int64_t n_embd, int n_tok, void* stream, const uint32_t* wait_flag, uint32_t wait_value) {
    if (!stream || !combine_cpu_supported(cpu, hit, shared, output, n_embd, KU, n_tok))
        throw std::invalid_argument("native MoE combine (cpu rows) requires a stream, 10 ranks, aligned rows of a width of 4s");
    const int64_t n4 = n_embd >> 2;
    const dim3 grid(unsigned((n4 + 127) / 128), (unsigned) n_tok);
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (shared_gate != nullptr)
        combine_cpu_k10_vec4<true><<<grid, 128, 0, st>>>(
            reinterpret_cast<const volatile float4*>(cpu), reinterpret_cast<const float4*>(hit), hit_rows, count,
            weights, reinterpret_cast<const float4*>(shared), shared_gate, reinterpret_cast<float4*>(output), n4,
            reinterpret_cast<const volatile uint32_t*>(wait_flag), wait_value);
    else
        combine_cpu_k10_vec4<false><<<grid, 128, 0, st>>>(
            reinterpret_cast<const volatile float4*>(cpu), reinterpret_cast<const float4*>(hit), hit_rows, count,
            weights, reinterpret_cast<const float4*>(shared), nullptr, reinterpret_cast<float4*>(output), n4,
            reinterpret_cast<const volatile uint32_t*>(wait_flag), wait_value);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

}  // namespace strata::laminae

#endif  // STRATA_LAMINAE
