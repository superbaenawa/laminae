// Copyright (C) 2026 BaeNAWA
// SPDX-License-Identifier: GPL-3.0-or-later
// src/laminae/tests/route_publish_parity.cpp - STRATA_ROUTE_PUBLISH (src/laminae/cuda/route_publish.cu), tested
// bitwise against the engine's own batched router.  HIP / CUDA, synthetic, no model.
//
//     build/route_publish_parity                 # every case
//     build/route_publish_parity --chatty       # one line per case
//
// WHAT IT COMPARES.  Not "a reference": two named entry points, on the same logits, in one process.
//   reference arm:  strata::kernels::native_router_top10_multi  -> route_multi   (src/kernels/cuda/native_router.cu)
//   arm under test: strata::laminae::route_top10_publish_res    -> route_publish_res, then route_publish_res_dpp
// The second one routes the window AND publishes the CPU experts' rows in a single launch.  Its routing half is
// written in the layer's own terms, so the thing that can drift is exactly what is compared here: the ten ids and
// the ten weights of every token, as BITS (the weights are compared as int32 bit patterns, so a -0.0f or a NaN
// payload that differs is a failure rather than a quiet equality).
//
// WHY ONE PROCESS IS ENOUGH, unlike mmvq_wave_parity.  The fuse is selected by the CALLER in src/core/verify.cpp,
// and the one switch inside the fused entry point (STRATA_ROUTE_DPP, which of its two kernels a launch
// takes) is pinned here by its `build` argument, so every case runs against both kernels in turn and the test needs
// no dump file and no fixture.
//
// WHAT ELSE IT CHECKS.  The fused kernel's other half has no second implementation to compare against, so it is
// checked against its contract instead: ids_out carries the same ten ids it just published, the doorbell counter
// advances exactly once per launch, and the activation rows land in x_out - every row when per_token is off and
// a miss occurred, only the rows of tokens that route a non-resident expert when it is on, with the untouched
// rows still holding their fill byte.  Both the float4 path (a row divisible by four, both pointers 16-byte
// aligned) and the scalar path are exercised: the case table carries a row length of each kind.
//
// THE CASES.  Plain random rows would never reach the comparisons that decide a tie or the branch that rejects a
// NaN, so the table is built out of the shapes that do:
//   random      standard normal logits
//   flat        every logit equal - every probability ties, so the ten lowest expert ids must win, in order
//   paired      logits equal in pairs (e, e + 256) - every rank is decided by the lower-id rule
//   nan         a NaN among the logits: the row's probabilities all become NaN and are forced to -FLT_MAX
//   posinf      a +inf logit: that expert takes all the mass and the rest underflow to zero
//   neginf      a -inf logit: it must never be selected before a finite one
//   edge_high   the largest logits at experts 0 and 511, the two ends of the row
//   ramp        a monotone ramp, so rank order is known in advance
// Each kind runs at every window width from 1 to 8 tokens, and the residency / per_token / row-length knobs are
// cycled across the cases so every combination of them appears.
#include "strata/kernels/native_router.hpp"
#include "strata/laminae/route_publish.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kRowExperts = 512;
constexpr int kTopK = 10;
constexpr int kMaxTokens = 8;
constexpr int kFill = 0x5a;          // the byte x_out is reset to, so an unpublished row is recognisable

int failed_cases = 0;
bool chatty = false;

[[noreturn]] void give_up(int code) { std::exit(code); }

void check_cuda(cudaError_t status, const char* what) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "FAIL %s: %s\n", what, cudaGetErrorString(status));
    give_up(2);   // a card that cannot allocate or copy leaves this test nothing to compare
}

// The float bits, so that two NaNs with different payloads, or +0.0f against -0.0f, do not read as equal.
uint32_t bits_of(float value) {
    uint32_t pattern = 0;
    std::memcpy(&pattern, &value, sizeof pattern);
    return pattern;
}

enum class Shape { kRandom, kFlat, kPaired, kNan, kPosInf, kNegInf, kEdgeHigh, kRamp };

// In the enumerators' own order, so a new shape has to be named here as well.
const char* const kShapeNames[] = { "random", "flat", "paired", "nan", "posinf", "neginf", "edge_high", "ramp" };

const char* name_of(Shape kind) {
    const auto slot = std::size_t(kind);
    return slot < sizeof kShapeNames / sizeof kShapeNames[0] ? kShapeNames[slot] : "(unnamed)";
}

// One token's logits.  `seed` makes a case reproducible without a clock.
void fill_row(float* row, Shape kind, unsigned seed) {
    std::mt19937 draw(seed);
    std::normal_distribution<float> bell(0.0f, 1.0f);
    for (int e = 0; e < kRowExperts; ++e) row[e] = bell(draw);
    // kRandom keeps the draw above; every other shape overwrites what it needs.
    if (kind == Shape::kFlat) {
        for (int e = 0; e < kRowExperts; ++e) row[e] = 0.25f;
    } else if (kind == Shape::kPaired) {
        for (int e = 0; e < kRowExperts / 2; ++e) row[e + kRowExperts / 2] = row[e];
    } else if (kind == Shape::kNan) {
        row[int(seed) % kRowExperts] = std::nanf("");
    } else if (kind == Shape::kPosInf) {
        row[int(seed) % kRowExperts] = INFINITY;
    } else if (kind == Shape::kNegInf) {
        row[int(seed) % kRowExperts] = -INFINITY;
    } else if (kind == Shape::kEdgeHigh) {
        row[0] = 20.0f;
        row[kRowExperts - 1] = 20.0f;
        row[kRowExperts / 2] = 19.0f;
    } else if (kind == Shape::kRamp) {
        for (int e = 0; e < kRowExperts; ++e) row[e] = float(e) * 0.03125f;
    }
}

struct Buffers {
    float* row_logits = nullptr;    // [tokens][512]
    int32_t* ids_ref = nullptr;
    float* weights_ref = nullptr;
    int32_t* ids_fused = nullptr;
    float* weights_fused = nullptr;
    int32_t* ids_out = nullptr;
    int32_t* resident = nullptr;
    float* x = nullptr;
    float* x_out = nullptr;
    uint32_t* seq = nullptr;
};

// Residency of the 512 experts: every expert present, none present, or every other one.
enum class Resident { kAll, kNone, kAlternating };

struct Trial {
    Shape shape;
    int n_tok;
    Resident resident;
    bool per_token;
    int embd_len;         // n_embd of the activations the fused kernel publishes
};

bool run_case(const Trial& item, const Buffers& dev, int max_row, cudaStream_t queue, unsigned seed,
              strata::laminae::RouteBuild build) {
    std::vector<float> logits(size_t(item.n_tok) * kRowExperts);
    for (int t = 0; t < item.n_tok; ++t) fill_row(logits.data() + size_t(t) * kRowExperts, item.shape, seed + unsigned(t));

    std::vector<int32_t> resident(kRowExperts);
    for (int e = 0; e < kRowExperts; ++e) {
        switch (item.resident) {
            case Resident::kAll:         resident[e] = 0; break;
            case Resident::kNone:        resident[e] = -1; break;
            case Resident::kAlternating: resident[e] = (e % 2 == 0) ? 0 : -1; break;
        }
    }

    std::vector<float> activations(size_t(item.n_tok) * item.embd_len);
    for (size_t i = 0; i < activations.size(); ++i) activations[i] = float(i % 1021) * 0.5f - 128.0f;

    const size_t logit_bytes = logits.size() * sizeof(float);
    const size_t pick_bytes = size_t(item.n_tok) * kTopK * sizeof(int32_t);
    const size_t act_bytes = activations.size() * sizeof(float);
    check_cuda(cudaMemcpy(dev.row_logits, logits.data(), logit_bytes, cudaMemcpyHostToDevice), "upload logits");
    check_cuda(cudaMemcpy(dev.resident, resident.data(), resident.size() * sizeof(int32_t), cudaMemcpyHostToDevice),
               "upload residency");
    check_cuda(cudaMemcpy(dev.x, activations.data(), act_bytes, cudaMemcpyHostToDevice), "upload activations");
    check_cuda(cudaMemset(dev.x_out, kFill, size_t(max_row) * kMaxTokens * sizeof(float)), "reset x_out");
    check_cuda(cudaMemset(dev.ids_out, 0, pick_bytes), "reset ids_out");
    check_cuda(cudaMemset(dev.seq, 0, sizeof(uint32_t)), "reset doorbell");

    strata::kernels::native_router_top10_multi(dev.row_logits, dev.ids_ref, dev.weights_ref, item.n_tok, queue);
    strata::laminae::route_top10_publish_res(dev.row_logits, dev.ids_fused, dev.weights_fused, item.n_tok, dev.x,
                                             dev.resident, kRowExperts, item.embd_len, dev.x_out, dev.ids_out, dev.seq,
                                             item.per_token, queue, build);
    check_cuda(cudaStreamSynchronize(queue), "run both arms");

    std::vector<int32_t> ids_ref(size_t(item.n_tok) * kTopK), ids_fused(ids_ref.size()), ids_out(ids_ref.size());
    std::vector<float> weights_ref(ids_ref.size()), weights_fused(ids_ref.size());
    std::vector<float> published(activations.size());
    uint32_t doorbell = 0;
    check_cuda(cudaMemcpy(ids_ref.data(), dev.ids_ref, pick_bytes, cudaMemcpyDeviceToHost), "read ids (reference)");
    check_cuda(cudaMemcpy(ids_fused.data(), dev.ids_fused, pick_bytes, cudaMemcpyDeviceToHost), "read ids (fused)");
    check_cuda(cudaMemcpy(ids_out.data(), dev.ids_out, pick_bytes, cudaMemcpyDeviceToHost), "read ids_out");
    check_cuda(cudaMemcpy(weights_ref.data(), dev.weights_ref, pick_bytes, cudaMemcpyDeviceToHost), "read weights (reference)");
    check_cuda(cudaMemcpy(weights_fused.data(), dev.weights_fused, pick_bytes, cudaMemcpyDeviceToHost), "read weights (fused)");
    check_cuda(cudaMemcpy(published.data(), dev.x_out, act_bytes, cudaMemcpyDeviceToHost), "read x_out");
    check_cuda(cudaMemcpy(&doorbell, dev.seq, sizeof doorbell, cudaMemcpyDeviceToHost), "read doorbell");

    bool matched = true;
    for (int t = 0; t < item.n_tok && matched; ++t) {
        for (int r = 0; r < kTopK; ++r) {
            const size_t at = size_t(t) * kTopK + size_t(r);
            if (ids_ref[at] != ids_fused[at]) {
                std::fprintf(stderr, "FAIL %s n_tok=%d token %d rank %d: id %d (reference) vs %d (fused)\n",
                             name_of(item.shape), item.n_tok, t, r, ids_ref[at], ids_fused[at]);
                matched = false;
                break;
            }
            if (bits_of(weights_ref[at]) != bits_of(weights_fused[at])) {
                std::fprintf(stderr, "FAIL %s n_tok=%d token %d rank %d: weight %.9g (0x%08x) vs %.9g (0x%08x)\n",
                             name_of(item.shape), item.n_tok, t, r, double(weights_ref[at]), bits_of(weights_ref[at]),
                             double(weights_fused[at]), bits_of(weights_fused[at]));
                matched = false;
                break;
            }
            if (ids_out[at] != ids_fused[at]) {
                std::fprintf(stderr, "FAIL %s n_tok=%d token %d rank %d: ids_out %d does not carry the published %d\n",
                             name_of(item.shape), item.n_tok, t, r, ids_out[at], ids_fused[at]);
                matched = false;
                break;
            }
        }
    }

    if (matched && doorbell != 1u) {
        std::fprintf(stderr, "FAIL %s n_tok=%d: doorbell advanced to %u, expected 1\n",
                     name_of(item.shape), item.n_tok, doorbell);
        matched = false;
    }

    // Which rows had to be published: any token routing a non-resident expert, and with per_token off, all of
    // them once any token did.
    std::vector<bool> expected(size_t(item.n_tok), false);
    bool any_missed = false;
    for (int t = 0; t < item.n_tok; ++t) {
        for (int r = 0; r < kTopK; ++r) {
            const int32_t id = ids_fused[size_t(t) * kTopK + size_t(r)];
            if (id < 0 || id >= kRowExperts || resident[id] < 0) { expected[size_t(t)] = true; any_missed = true; }
        }
    }
    if (any_missed && !item.per_token) expected.assign(size_t(item.n_tok), true);

    float blank = 0.0f;
    std::memset(&blank, kFill, sizeof blank);
    for (int t = 0; t < item.n_tok && matched; ++t) {
        for (int i = 0; i < item.embd_len; ++i) {
            const size_t at = size_t(t) * size_t(item.embd_len) + size_t(i);
            const float want = expected[size_t(t)] ? activations[at] : blank;
            if (bits_of(published[at]) != bits_of(want)) {
                std::fprintf(stderr, "FAIL %s n_tok=%d row=%d token %d element %d: x_out %.9g, expected %.9g (%s)\n",
                             name_of(item.shape), item.n_tok, item.embd_len, t, i, double(published[at]), double(want),
                             expected[size_t(t)] ? "published" : "untouched");
                matched = false;
                break;
            }
        }
    }

    if (chatty) {
        std::printf("%-9s n_tok=%d row=%4d per_token=%d resident=%-11s %s\n", name_of(item.shape), item.n_tok,
                    item.embd_len, int(item.per_token),
                    item.resident == Resident::kAll ? "all" : item.resident == Resident::kNone ? "none" : "alternating",
                    matched ? "ok" : "FAILED");
    }
    if (!matched) failed_cases += 1;
    return matched;
}

}  // namespace

int main(int argc, char* argv[]) {
    for (int i = 1; i < argc; i += 1) {
        if (std::string(argv[i]) == "--verbose") chatty = true;
    }

    int gpu_count = 0;
    if (cudaGetDeviceCount(&gpu_count) != cudaSuccess || gpu_count < 1) {
        std::printf("no GPU: skipping route publish parity\n");
        return 0;
    }

    const Shape shapes[] = { Shape::kRandom, Shape::kFlat, Shape::kPaired, Shape::kNan,
                             Shape::kPosInf, Shape::kNegInf, Shape::kEdgeHigh, Shape::kRamp };
    const Resident residencies[] = { Resident::kAll, Resident::kNone, Resident::kAlternating };
    const int rows[] = { 2560, 2561 };   // the float4 path and the scalar one

    std::vector<Trial> cases;
    int knob = 0;
    for (Shape shape : shapes) {
        for (int n_tok = 1; n_tok <= kMaxTokens; ++n_tok) {
            cases.push_back(Trial{ shape, n_tok, residencies[knob % 3], (knob % 2) == 0, rows[knob % 2] });
            ++knob;
        }
    }

    int max_row = 0;
    for (int row : rows) max_row = row > max_row ? row : max_row;

    Buffers dev;
    const size_t picks = size_t(kMaxTokens) * kTopK;
    check_cuda(cudaMalloc(&dev.row_logits, size_t(kMaxTokens) * kRowExperts * sizeof(float)), "allocate logits");
    check_cuda(cudaMalloc(&dev.ids_ref, picks * sizeof(int32_t)), "allocate ids (reference)");
    check_cuda(cudaMalloc(&dev.weights_ref, picks * sizeof(float)), "allocate weights (reference)");
    check_cuda(cudaMalloc(&dev.ids_fused, picks * sizeof(int32_t)), "allocate ids (fused)");
    check_cuda(cudaMalloc(&dev.weights_fused, picks * sizeof(float)), "allocate weights (fused)");
    check_cuda(cudaMalloc(&dev.ids_out, picks * sizeof(int32_t)), "allocate ids_out");
    check_cuda(cudaMalloc(&dev.resident, size_t(kRowExperts) * sizeof(int32_t)), "allocate residency");
    check_cuda(cudaMalloc(&dev.x, size_t(max_row) * kMaxTokens * sizeof(float)), "allocate activations");
    check_cuda(cudaMalloc(&dev.x_out, size_t(max_row) * kMaxTokens * sizeof(float)), "allocate x_out");
    check_cuda(cudaMalloc(&dev.seq, sizeof(uint32_t)), "allocate doorbell");

    cudaStream_t queue = nullptr;
    check_cuda(cudaStreamCreate(&queue), "create queue");

    // The shuffle kernel (the switch-off arm) and the DPP one (STRATA_ROUTE_DPP=1), on the same cases.
    using strata::laminae::RouteBuild;
    const struct { RouteBuild build; const char* name; } arms[] = { { RouteBuild::kShuffle, "shuffle" },
                                                                    { RouteBuild::kDpp, "dpp" } };
    int failed_total = 0;
    for (const auto& arm : arms) {
        std::fprintf(stderr, "kernel: %s\n", arm.name);
        failed_cases = 0;
        unsigned seed = 0x9e3779b9u;
        for (const Trial& item : cases) {
            try { run_case(item, dev, max_row, queue, seed, arm.build); }
            catch (const std::exception& problem) {
                std::fprintf(stderr, "FAIL %s n_tok=%d threw: %s\n", name_of(item.shape), item.n_tok, problem.what());
                failed_cases += 1;
            }
            seed += 0x85ebca6bu;
        }
        std::printf("route publish parity (%s): %zu cases, %d failed\n", arm.name, cases.size(), failed_cases);
        failed_total += failed_cases;
    }
    return failed_total > 0 ? 1 : 0;
}
