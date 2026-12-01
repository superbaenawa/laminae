// Copyright (C) 2026 BaeNAWA
// SPDX-License-Identifier: GPL-3.0-or-later
// src/laminae/tests/combine_cpu_parity.cpp - STRATA_COMBINE_WAVE (src/laminae/cuda/combine_cpu.cu): the two combine
// kernels of the cpu-row combine, bitwise against each other.  HIP / CUDA, synthetic, no model.
//
//     build/combine_cpu_parity                 # every case
//     build/combine_cpu_parity --verbose       # one line per case
//
// WHAT IT COMPARES.  strata::laminae::combine_multi_cpu twice on the same inputs, in one process:
//   CombineBuild::kPlain  -> fused_combine       (the switch-off arm)
//   CombineBuild::kWave   -> fused_combine_wave  (STRATA_COMBINE_WAVE=1)
// The kernel is named by the `build` argument, so STRATA_COMBINE_WAVE is never read and no dump file is needed.
// Every output float is compared as bits; the output buffer is reset to a different fill byte before each arm, so
// an element one kernel leaves unwritten cannot match by accident.
//
// THE SECOND ORACLE.  Two kernels agreeing does not say which one is right when they do not, so each output is
// also compared with a host computation in the order the kernels must keep: rank 0 scaled, ranks 1.. folded by
// fmaf in rank order, the shared-expert row added last; a GPU-resident part is staged as `0.0f + x`, a mapped
// part is used as it is.  The resident and the mapped buffer both hold a full set of rows with DIFFERENT values,
// so a kernel that takes a rank from the wrong side is caught here too.  Some elements are -0.0f in every part
// and in the shared row, which is where the staging's `0.0f +` shows in the bits.
//
// The gated kernel's sigmoid uses the device's __expf / __fdividef, approximations the host cannot reproduce in
// general.  A gate of 0 is the exception - exp2(-0) is 1 and 1 / 2 is 0.5, exactly, on either side - and
// multiplying by 0.5 is exact, so fused or not the add rounds the same.  The gated cases therefore give the even
// tokens a gate of 0 and check them against the host; the odd tokens get a random gate and are compared between
// the two kernels only.
//
// THE CASES.  Every combination of
//   tokens     1..8
//   hits       all     every rank of every token is on the GPU (the list is 10..80 long)
//              none    an empty list: every rank comes from the mapped buffer
//              mixed   a random subset of the rows, shuffled
//              one     a single entry
//              split   even tokens all on the GPU, odd tokens all on the host - blocks that wait next to blocks
//                      that do not
//              long    the rows of tokens outside the launch first, a duplicate, then a random subset of the
//                      launched tokens' rows, so the list is longer than a wavefront and a token's own rows sit
//                      past entry 32
//   wait       none (wait_flag == nullptr), or a flag already at the target, or already past it - the poll
//              passes at once, since no host thread writes it here
//   gate       absent or present (the two template instances)
//   row        2560 (the model's width) and lengths whose vec4 count is not a multiple of the 128-lane block:
//              4, 132, 508, 516, 2564
#include "strata/core/geometry.hpp"
#include "strata/laminae/combine_cpu.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kRanks = int(strata::core::kCompiledGeometry.n_expert_used);
constexpr int kMaxTokens = 8;
constexpr int kMaxList = kMaxTokens * kRanks + 4;   // every row, plus room for the duplicate of the `long` list
constexpr int kZeroEvery = 61;                       // elements that are -0.0f everywhere: index % 61 == 7

bool chatty = false;

void check_cuda(cudaError_t status, const char* what) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "FAIL %s: %s\n", what, cudaGetErrorString(status));
    std::exit(2);   // a card that cannot allocate or copy leaves this test nothing to compare
}

uint32_t bits_of(float value) {
    uint32_t pattern = 0;
    std::memcpy(&pattern, &value, sizeof pattern);
    return pattern;
}

// A cheap reproducible stream (Marsaglia's xorshift64, seed forced odd so it is never zero): the inputs are a few
// hundred thousand floats a case, too many for std::mt19937 to draw quickly.
struct Draw {
    uint64_t state;
    explicit Draw(uint64_t seed) : state(seed | 1u) {}
    uint64_t next() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return state;
    }
    float value() { return float(int32_t(next() >> 40) - (1 << 23)) * (1.0f / float(1 << 22)); }   // [-2, 2)
};

enum class Hits { kAll, kNone, kMixed, kOne, kSplit, kLong };
const char* const kHitNames[] = { "all", "none", "mixed", "one", "split", "long" };

enum class Wait { kNone, kAtTarget, kPastTarget };
const char* const kWaitNames[] = { "none", "at", "past" };

struct Trial {
    int tokens;
    Hits hits;
    Wait wait;
    bool gated;
    int row;
};

// The hit list: entry = token * kRanks + rank, the order the engine's list does not promise.
std::vector<int32_t> hit_list(const Trial& item, Draw& draw) {
    std::vector<int32_t> own;
    for (int t = 0; t < item.tokens; ++t) {
        for (int e = 0; e < kRanks; ++e) {
            const int32_t id = t * kRanks + e;
            switch (item.hits) {
                case Hits::kAll:   own.push_back(id); break;
                case Hits::kSplit: if (t % 2 == 0) own.push_back(id); break;
                case Hits::kMixed:
                case Hits::kLong:  if (draw.next() & 1) own.push_back(id); break;
                default: break;
            }
        }
    }
    if (item.hits == Hits::kOne) own.push_back(int32_t(draw.next() % uint64_t(item.tokens * kRanks)));
    std::mt19937 order(uint32_t(draw.next()));
    std::shuffle(own.begin(), own.end(), order);
    if (item.hits != Hits::kLong) return own;

    std::vector<int32_t> list;
    for (int32_t id = item.tokens * kRanks; id < kMaxTokens * kRanks; ++id) list.push_back(id);
    if (!own.empty()) list.push_back(own.front());
    list.insert(list.end(), own.begin(), own.end());
    return list;
}

struct Device {
    float* resident{};      // [kMaxTokens * kRanks][row], VRAM
    float* mapped_host{};   // the same shape, mapped host memory as the engine allocates it
    float* mapped{};        // its device address
    uint32_t* flag_host{};  // the host flag, mapped the same way
    uint32_t* flag_dev{};
    int32_t* hit_ids{};
    int32_t* hit_count{};
    float* weights{};       // [kMaxTokens][kRanks]
    float* side{};          // [kMaxTokens][row]
    float* gates{};         // [kMaxTokens]
    float* output{};        // [kMaxTokens][row]
};

struct Tally {
    long cases = 0;
    long values = 0;
    long differ = 0;
    long checked = 0;              // values the host oracle covers
    long wrong_plain = 0;
    long wrong_wave = 0;
};

// The host oracle for one output element, in the kernels' order.  Plain IEEE single precision: fmaf where the
// kernels fold, a separate multiply and add elsewhere.
float expected_at(const std::vector<float>& resident, const std::vector<float>& mapped, const std::vector<char>& on_gpu,
                  const std::vector<float>& weight, const std::vector<float>& side, float sigmoid, bool gated, int t,
                  int row, int i) {
    float part[kRanks];
    for (int e = 0; e < kRanks; ++e) {
        const size_t at = (size_t(t) * kRanks + size_t(e)) * size_t(row) + size_t(i);
        part[e] = on_gpu[size_t(t) * kRanks + size_t(e)] ? 0.0f + resident[at] : mapped[at];
    }
    const float* w = weight.data() + size_t(t) * kRanks;
    float acc = part[0] * w[0];
    for (int e = 1; e < kRanks; ++e) acc = std::fmaf(part[e], w[e], acc);
    float shared = side[size_t(t) * size_t(row) + size_t(i)];
    if (gated) shared = shared * sigmoid;   // sigmoid is 0.5 here: the product is exact
    return acc + shared;
}

bool run_case(const Trial& item, const Device& dev, cudaStream_t queue, uint64_t seed, Tally& tally) {
    Draw draw(seed);
    const int row = item.row;
    const size_t rank_rows = size_t(item.tokens) * kRanks;
    const size_t part_floats = rank_rows * size_t(row);
    const size_t token_floats = size_t(item.tokens) * size_t(row);

    std::vector<float> resident(part_floats), mapped(part_floats), side(token_floats);
    for (size_t at = 0; at < part_floats; ++at) {
        const bool zero = (at % size_t(row)) % kZeroEvery == 7;
        resident[at] = zero ? -0.0f : draw.value();
        mapped[at] = zero ? -0.0f : draw.value() * 8.0f;   // a different scale: a part taken from the wrong side shows
    }
    for (size_t at = 0; at < token_floats; ++at) side[at] = (at % size_t(row)) % kZeroEvery == 7 ? -0.0f : draw.value();
    std::vector<float> weight(rank_rows);
    for (float& w : weight) w = draw.value() * 0.5f;
    std::vector<float> gate(size_t(item.tokens));
    for (int t = 0; t < item.tokens; ++t) gate[size_t(t)] = (t % 2 == 0) ? 0.0f : draw.value() * 3.0f;

    const std::vector<int32_t> list = hit_list(item, draw);
    const int32_t listed = int32_t(list.size());
    std::vector<char> on_gpu(rank_rows, 0);
    for (int32_t id : list) {
        if (size_t(id) < rank_rows) on_gpu[size_t(id)] = 1;
    }

    check_cuda(cudaMemcpy(dev.resident, resident.data(), part_floats * sizeof(float), cudaMemcpyHostToDevice),
               "upload resident rows");
    std::memcpy(dev.mapped_host, mapped.data(), part_floats * sizeof(float));
    check_cuda(cudaMemcpy(dev.side, side.data(), token_floats * sizeof(float), cudaMemcpyHostToDevice),
               "upload shared rows");
    check_cuda(cudaMemcpy(dev.weights, weight.data(), rank_rows * sizeof(float), cudaMemcpyHostToDevice),
               "upload weights");
    check_cuda(cudaMemcpy(dev.gates, gate.data(), gate.size() * sizeof(float), cudaMemcpyHostToDevice), "upload gates");
    if (listed > 0) {
        check_cuda(cudaMemcpy(dev.hit_ids, list.data(), size_t(listed) * sizeof(int32_t), cudaMemcpyHostToDevice),
                   "upload hit list");
    }
    check_cuda(cudaMemcpy(dev.hit_count, &listed, sizeof listed, cudaMemcpyHostToDevice), "upload hit count");

    // The poll must pass at once: nothing on the host advances the flag while the kernel runs.
    const uint32_t target = 7u + uint32_t(seed & 0xffu);
    *dev.flag_host = item.wait == Wait::kPastTarget ? target + 5u : target;
    const uint32_t* wait_flag = item.wait == Wait::kNone ? nullptr : dev.flag_dev;

    using strata::laminae::CombineBuild;
    const struct { CombineBuild build; int fill; } arms[] = { { CombineBuild::kPlain, 0x5a },
                                                               { CombineBuild::kWave, 0xa5 } };
    std::vector<float> got[2] = { std::vector<float>(token_floats), std::vector<float>(token_floats) };
    for (int arm : { 0, 1 }) {
        check_cuda(cudaMemset(dev.output, arms[arm].fill, size_t(kMaxTokens) * size_t(row) * sizeof(float)),
                   "reset output");
        std::string why;
        if (!strata::laminae::combine_multi_cpu(dev.mapped, dev.resident, dev.hit_ids, dev.hit_count, dev.weights,
                                                dev.side, item.gated ? dev.gates : nullptr, dev.output, row,
                                                item.tokens, queue, wait_flag, target, why, arms[arm].build)) {
            std::fprintf(stderr, "FAIL tokens=%d row=%d hits=%s: launch refused: %s\n", item.tokens, row,
                         kHitNames[int(item.hits)], why.c_str());
            std::exit(2);
        }
        check_cuda(cudaStreamSynchronize(queue), "run the combine");
        check_cuda(cudaMemcpy(got[arm].data(), dev.output, token_floats * sizeof(float), cudaMemcpyDeviceToHost),
                   "read the output");
    }

    long differ = 0, wrong_plain = 0, wrong_wave = 0, checked = 0;
    for (int t = 0; t < item.tokens; ++t) {
        const bool oracle = !item.gated || gate[size_t(t)] == 0.0f;
        for (int i = 0; i < row; ++i) {
            const size_t at = size_t(t) * size_t(row) + size_t(i);
            const uint32_t plain = bits_of(got[0][at]), wave = bits_of(got[1][at]);
            if (plain != wave) {
                if (differ == 0) {
                    std::fprintf(stderr, "DIFF tokens=%d row=%d hits=%s wait=%s gate=%d token %d element %d: "
                                         "plain %.9g (0x%08x) vs wave %.9g (0x%08x)\n",
                                 item.tokens, row, kHitNames[int(item.hits)], kWaitNames[int(item.wait)],
                                 int(item.gated), t, i, double(got[0][at]), plain, double(got[1][at]), wave);
                }
                ++differ;
            }
            if (!oracle) continue;
            ++checked;
            const uint32_t want = bits_of(expected_at(resident, mapped, on_gpu, weight, side, 0.5f, item.gated, t,
                                                      row, i));
            if (plain != want) {
                if (wrong_plain == 0) {
                    std::fprintf(stderr, "WRONG plain tokens=%d row=%d hits=%s wait=%s gate=%d token %d element %d: "
                                         "0x%08x, host 0x%08x\n", item.tokens, row, kHitNames[int(item.hits)],
                                 kWaitNames[int(item.wait)], int(item.gated), t, i, plain, want);
                }
                ++wrong_plain;
            }
            if (wave != want) {
                if (wrong_wave == 0) {
                    std::fprintf(stderr, "WRONG wave tokens=%d row=%d hits=%s wait=%s gate=%d token %d element %d: "
                                         "0x%08x, host 0x%08x\n", item.tokens, row, kHitNames[int(item.hits)],
                                 kWaitNames[int(item.wait)], int(item.gated), t, i, wave, want);
                }
                ++wrong_wave;
            }
        }
    }

    tally.cases += 1;
    tally.values += long(token_floats);
    tally.differ += differ;
    tally.checked += checked;
    tally.wrong_plain += wrong_plain;
    tally.wrong_wave += wrong_wave;
    const bool ok = differ == 0 && wrong_plain == 0 && wrong_wave == 0;
    if (chatty) {
        std::printf("tokens=%d row=%4d hits=%-5s list=%2d wait=%-4s gate=%d  differ %ld, host-wrong %ld/%ld  %s\n",
                    item.tokens, row, kHitNames[int(item.hits)], int(listed), kWaitNames[int(item.wait)],
                    int(item.gated), differ, wrong_plain, wrong_wave, ok ? "ok" : "FAILED");
    }
    return ok;
}

}  // namespace

int main(int argc, char* argv[]) {
    for (int i = 1; i < argc; i += 1) {
        if (std::string(argv[i]) == "--verbose") chatty = true;
    }

    int gpu_count = 0;
    if (cudaGetDeviceCount(&gpu_count) != cudaSuccess || gpu_count < 1) {
        std::printf("no GPU: skipping cpu-row combine parity\n");
        return 0;
    }

    const int rows[] = { 2560, 4, 132, 508, 516, 2564 };
    const Hits hit_kinds[] = { Hits::kAll, Hits::kNone, Hits::kMixed, Hits::kOne, Hits::kSplit, Hits::kLong };
    const Wait waits[] = { Wait::kNone, Wait::kAtTarget, Wait::kPastTarget };
    int max_row = 0;
    for (int row : rows) max_row = std::max(max_row, row);

    Device dev;
    const size_t part_bytes = size_t(kMaxTokens) * kRanks * size_t(max_row) * sizeof(float);
    const size_t token_bytes = size_t(kMaxTokens) * size_t(max_row) * sizeof(float);
    check_cuda(cudaMalloc(&dev.resident, part_bytes), "allocate resident rows");
    check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&dev.mapped_host), part_bytes, cudaHostAllocMapped),
               "allocate mapped rows");
    check_cuda(cudaHostGetDevicePointer(reinterpret_cast<void**>(&dev.mapped), dev.mapped_host, 0), "map rows");
    check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&dev.flag_host), 64, cudaHostAllocMapped), "allocate flag");
    check_cuda(cudaHostGetDevicePointer(reinterpret_cast<void**>(&dev.flag_dev), dev.flag_host, 0), "map flag");
    check_cuda(cudaMalloc(&dev.hit_ids, size_t(kMaxList) * sizeof(int32_t)), "allocate hit list");
    check_cuda(cudaMalloc(&dev.hit_count, sizeof(int32_t)), "allocate hit count");
    check_cuda(cudaMalloc(&dev.weights, size_t(kMaxTokens) * kRanks * sizeof(float)), "allocate weights");
    check_cuda(cudaMalloc(&dev.side, token_bytes), "allocate shared rows");
    check_cuda(cudaMalloc(&dev.gates, size_t(kMaxTokens) * sizeof(float)), "allocate gates");
    check_cuda(cudaMalloc(&dev.output, token_bytes), "allocate output");

    cudaStream_t queue = nullptr;
    check_cuda(cudaStreamCreate(&queue), "create queue");

    Tally tally;
    long failed = 0;
    uint64_t seed = 0x2545f4914f6cdd1dull;
    for (int row : rows) {
        for (int tokens = 1; tokens <= kMaxTokens; ++tokens) {
            for (Hits hits : hit_kinds) {
                for (Wait wait : waits) {
                    for (bool gated : { false, true }) {
                        if (!run_case(Trial{ tokens, hits, wait, gated, row }, dev, queue, seed, tally)) ++failed;
                        seed += 0x9e3779b97f4a7c15ull;
                    }
                }
            }
        }
    }

    std::printf("kPlain vs kWave: %ld cases, %ld values, differ %ld\n", tally.cases, tally.values, tally.differ);
    std::printf("host order oracle: %ld values checked, plain wrong %ld, wave wrong %ld\n", tally.checked,
                tally.wrong_plain, tally.wrong_wave);
    std::printf("cpu-row combine parity: %ld cases, %ld failed\n", tally.cases, failed);
    return failed > 0 ? 1 : 0;
}
