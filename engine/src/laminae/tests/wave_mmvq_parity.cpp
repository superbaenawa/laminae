// Copyright (C) 2026 BaeNAWA
// SPDX-License-Identifier: GPL-3.0-or-later
// src/laminae/tests/wave_mmvq_parity.cpp - STRATA_RDNA_MMVQ_WAVE=3 (the exact wavefront-per-row layout), tested bitwise
// against the layout the engine runs with the switch off.  RDNA (STRATA_ENABLE_HIP) only; synthetic, no model.
//
//     build/mmvq_wave_parity --mode 0 --dump ref.bin        # the reference arm, dumped
//     build/mmvq_wave_parity --mode 3 --ref ref.bin --expect same
//     build/mmvq_wave_parity --mode 2 --ref ref.bin --expect screen
//     build/mmvq_wave_parity --mode 1 --ref ref.bin --expect differ
//
// WHAT IT COMPARES.  Not "a reference": two named kernels, one from the upstream native_mmvq.cu and one from
// the layer in src/laminae/cuda/wave_mmvq.cu, on the same weights and the same Q8_1 activation bytes.
//
//   reference arm (--mode 0, STRATA_RDNA_MMVQ_WAVE=0, the switch off):
//       ncols == 1 : native_small_mmvq_kernel<Weight, Qi, SmallK>      (small_mmvq's own one-column launch)
//       ncols >  1 : native_mmvq_multi_kernel<SmallTraits<Weight, Qi>, NCOLS, WARPS, ROWS, TS, false>
//                    through launch_multi / launch_multi_n, with g_multi_exact true (the EXACT layout).
//                    ROWS is 2, or 1 where --rows1 is given and the shape allows it (n_in / 32 >= F::BPI);
//                    each row of the ROWS = 2 kernel keeps its own partial sums and its own reduction, which is
//                    what native_mmvq.cu states makes a row's value independent of its neighbour.
//   arm under test (--mode 3):
//       wave_exact_kernel<SmallTraits<Weight, Qi>, NCOLS>  (src/laminae/cuda/wave_mmvq.cu), on the shapes that
//       layer's own screen admits.  The two arms read SmallTraits from DIFFERENT files - upstream's from inside
//       native_mmvq.cu, the layer's from src/laminae/cuda/wave_mmvq_small.cuh, which transcribes it so that the
//       hook into the upstream file can stay one call.  That is what this test is for and not a weakness of it:
//       a transcription is the thing that can drift at a rebase, and a bitwise comparison of the two kernels'
//       outputs is what says it has not.
//   controls (--mode 2 and --mode 1):
//       wave_kernel<SmallTraits<Weight, Qi>, NCOLS, 1> - the NON-exact wavefront-per-row kernel, on the
//       screened shapes (mode 2) or on every shape (mode 1).
//
// WHY A SECOND PROCESS.  mode() in src/laminae/cuda/wave_mmvq.cu is a function-local `static const`: it reads
// STRATA_RDNA_MMVQ_WAVE once, at the first 32-element native_mmvq call, and keeps it.  One process therefore runs
// ONE mode, by design (the comment there says why the read is deferred to first use: the per-architecture default
// table lands in the environment after this translation unit's statics run).  So the reference arm dumps every
// output it produced and a second process reads that dump back and compares in its own address space - which is
// what lets a failure name the type, the shape, the column count and the output index, as `cmp` on two files
// could not.  The inputs are seeded from the case, not from the clock, so both processes build the same bytes;
// the dump carries FNV-1a hashes of the weights, the activations and the device Q8_1 bytes, and a mismatch there
// fails BEFORE any output is compared, so a divergence in input generation can never read as an output
// divergence.
//
// WHY THE CONTROLS.  "mode 3 matches" would also be the answer if the wave kernel never ran.  Mode 2 uses the SAME
// shape screen as mode 3 with the non-exact kernel, so it must differ exactly on the shapes the screen admits and
// match on the shapes it rejects; mode 1 lifts the screen, so it must differ on every shape, which shows the
// rejected shapes are quiet under mode 2 because of the screen and not because the layout happens not to matter
// there.  The grouping that makes them differ: wave_kernel strides WARP / F::T = 64 / Qi blocks per lane
// where the generic layout strides F::BPI = 256 / Qi over 128 threads, so the partial sums are bundled
// differently whenever n_in / 32 exceeds 64 / Qi - every shape below does.
//
// THE CONFOUNDERS.  Everything else that steers this path is fixed by the test itself, in main, before the first
// kernel call, and printed; nothing is left to the harness (see fix_environment).  STRATA_MMVQ_R is cleared even
// though this layer puts the exact arm AHEAD of the R arms, so that mode 3 runs the exact kernel whatever R says:
// the test states the configuration it means rather than leaning on that ordering, and against a build with the
// opposite order (C5's) it then fails loudly instead of quietly measuring mode 1.
// STRATA_RDNA_Q80_WMMA / STRATA_RDNA_Q6K / STRATA_HIP_FAST_DEC matter next: Q8_0 with 8 or more columns
// reaches rdna_q80_wmma_mmvq before small_mmvq, and STRATA_HIP_FAST_DEC=1 is a gfx1100 default, so leaving it
// alone would send both arms to the same WMMA kernel and make those column counts prove nothing.
// STRATA_DENSE_I8_TC is native_mmvq's very first branch, ahead of the type switch, and it claims Q8_0 and IQ4_NL
// at n_out >= 1024 with 3 or more columns; on HIP dense_i8_tc_supported() is false (current_cc() returns 0 there,
// dense_i8_tc.cu), so it declines anyway, but the test fixes it rather than relying on that.
//
// WHAT IS NOT AN ORACLE HERE.  strata::dispatch records kDense with var 0 for this whole dispatcher and has no
// variant for the wavefront arm, so the dispatch counters cannot say which of these kernels ran.  The modes 2 and
// 1 controls are what stands in for that.
//
// THE DATA.  The weights are random bytes except each block's fp16 scale `d`, rewritten as a normal fp16 in
// +-[2^-10, 2^-5): random bytes there would put inf and NaN in the outputs, and a canonical NaN compares equal
// whatever produced it, so a NaN output proves nothing.  Activations are standard normal.  Every output must be
// finite; a non-finite one fails the run.
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <random>
#include <string>
#include <vector>

namespace {

// ---- the environment the test owns -------------------------------------------------------------------------

void put_env(const char* key, const char* text) {
#if defined(_WIN32)
    _putenv_s(key, text);
#else
    setenv(key, text, 1);
#endif
}
void drop_env(const char* key) {
#if defined(_WIN32)
    _putenv_s(key, "");
#else
    unsetenv(key);
#endif
}

// Fixed in main before the first native_mmvq call, so both arms see the same values whatever the harness or a
// per-architecture default table would have set.  Every one of these is read through a function-local static or
// at call time in native_mmvq.cu / rdna_mmvq.cu / wave_mmvq.cu, so setting them here is in time; the one
// namespace-scope read in those files (g_wave_off) is native_mmvq.cu's gfx906 arm, which this is not built for.
void fix_environment(const char* wave_mode, int tsum, bool rows1) {
    put_env("STRATA_RDNA_MMVQ_WAVE", wave_mode);   // the switch under test
    drop_env("STRATA_MMVQ_R");                    // modes 1 and 2 only here; stated, not assumed (see header)
    drop_env("STRATA_MMVQ_WAVE");                 // the gfx906 switch; no effect here, cleared so it cannot be read
    put_env("STRATA_TSUM", tsum ? "1" : "0");      // the generic kernel's tail: warp_sum or s26ts::tsum
    if (rows1) put_env("STRATA_NO_MMVQ_ROWS2", "1");
    else drop_env("STRATA_NO_MMVQ_ROWS2");
    put_env("STRATA_B6_MMVQ_ROWS", "0");           // b6_launch is launch_multi_n's first branch
    put_env("STRATA_Q80_ROWS1", "0");
    put_env("STRATA_RDNA_Q80_WMMA", "0");          // else Q8_0 with >= 8 columns leaves small_mmvq
    put_env("STRATA_RDNA_Q6K", "0");
    put_env("STRATA_HIP_FAST_DEC", "0");           // a gfx1100 default that turns rdna_q6k_enabled on
    put_env("STRATA_DENSE_I8_TC", "0");             // native_mmvq's FIRST branch, before the type switch
    drop_env("STRATA_DENSE_I8_TC_MIN_T");
    put_env("STRATA_Q8_PACKED", "0");
    put_env("STRATA_Q6_PACKED", "0");
    put_env("STRATA_LFUSE", "0");
    put_env("STRATA_DF_PDL", "0");
    put_env("STRATA_Q8_V70", "0");
    put_env("STRATA_Q8_INPLACE", "0");
}

const char* const FIXED_NAMES[] = {
    "STRATA_RDNA_MMVQ_WAVE", "STRATA_MMVQ_R", "STRATA_MMVQ_WAVE", "STRATA_TSUM", "STRATA_NO_MMVQ_ROWS2",
    "STRATA_B6_MMVQ_ROWS", "STRATA_Q80_ROWS1", "STRATA_RDNA_Q80_WMMA", "STRATA_RDNA_Q6K", "STRATA_HIP_FAST_DEC",
    "STRATA_DENSE_I8_TC", "STRATA_DENSE_I8_TC_MIN_T", "STRATA_Q8_PACKED", "STRATA_Q6_PACKED", "STRATA_LFUSE",
    "STRATA_DF_PDL", "STRATA_Q8_V70", "STRATA_Q8_INPLACE",
};

void print_environment() {
    std::printf("fixed environment:");
    for (const char* key : FIXED_NAMES) {
        const char* set = std::getenv(key);
        std::printf(" %s=%s", key, set != nullptr ? set : "<unset>");
    }
    std::putchar('\n');
}

// ---- the cases ---------------------------------------------------------------------------------------------

struct Trial {
    const char* label;
    int ggml_fmt;      // stable GGML type id, from the list in native_mmvq.hpp
    int bytes_per_block;   // bytes of one 32-element weight block in native_mmvq.cu's block structs
    int cols_in;
    int rows_out;
};

// The four 32-element formats small_mmvq serves (native_q4_0_mmvq, native_q5_0_mmvq, native_q8_0_mmvq,
// native_iq4_nl_mmvq).  Each block carries its fp16 `d` at offset 0.
struct Format { const char* name; int type; int block_bytes; };
const Format FORMATS[] = {
    {"Q4_0",   2, 18},   // Q40Block:   half d; uint8_t qs[16]
    {"Q5_0",   6, 22},   // Q50Block:   half d; uint8_t qh[4]; uint8_t qs[16]
    {"Q8_0",   8, 34},   // Q80Block:   half d; int8_t  qs[32]
    {"IQ4_NL", 20, 18},  // IQ4NLBlock: half d; uint8_t qs[16]
};

// The layer's screen for modes 2 and 3 admits a shape when
//     n_in <= 1024 || (n_in <= 2560 && n_out >= 1024)
// (src/laminae/cuda/wave_mmvq.cu, shape_admitted, read by wave_mmvq before it dispatches on the type).  The table
// below carries shapes on BOTH sides of it: the admitted ones are where mode 3's bit-exactness has to hold, the
// rejected ones are the control group that must keep the layout they had.  Restated here on purpose - a test
// states its own expectation rather than asking the code under test what it expects.
struct Shape { int n_in, n_out; };
const Shape kShapes[] = {
    {1024, 512},    // admitted: n_in <= 1024.  Also the one-column kernel's SmallK arm for Qi = 4 (n_in/32 < BPI)
    {2048, 2048},   // admitted: n_in <= 2560 and n_out >= 1024
    {2560, 1024},   // admitted: both bounds exactly on their edge
    {2048, 512},    // rejected: n_in > 1024, and n_out < 1024 at n_in <= 2560
    {4096, 1024},   // rejected: n_in > 2560
};

bool shape_admitted(int n_in, int n_out) { return n_in <= 1024 || (n_in <= 2560 && n_out >= 1024); }

// Every column count the layer has a case for; STRATA_VERIFY_MAX_T is 16 in the HIP build, and 9..16 is the
// range the port widened, so it is the range this test most needs to cover.
constexpr int MAX_T = STRATA_VERIFY_MAX_T;

// ---- dump format -------------------------------------------------------------------------------------------

constexpr char kMagic[8] = {'S', 'W', 'A', 'V', 'E', 'P', '0', '1'};

struct DumpHeader {
    char tag[8];
    uint32_t verify_max_t;
    uint32_t n_formats;
    uint32_t n_shapes;
    uint32_t tsum;
    uint32_t rows1;
    uint32_t mode;       // 0 for the reference arm
    uint32_t spare;
};

struct Record {           // one (format, shape, ncols)
    uint32_t tag;         // 'WAVE'
    int32_t type, n_in, n_out, ncols;
    uint64_t w_hash, x_hash, xq_hash;
    uint64_t n_vals;
    // float vals[n_vals] follow
};

constexpr uint32_t RECORD_TAG = 0x57415645u;

uint64_t fnv1a(const void* data, std::size_t bytes) {
    const auto* byte = static_cast<const uint8_t*>(data);
    uint64_t rolling = 1469598103934665603ull;
    for (std::size_t i = 0; i < bytes; ++i) {
        rolling ^= byte[i];
        rolling *= 1099511628211ull;
    }
    return rolling;
}

// ---- helpers -----------------------------------------------------------------------------------------------

bool gpu_ok(cudaError_t status, const char* what) {
    const bool fine = status == cudaSuccess;
    if (!fine) std::printf("GPU: %s: %s\n", what, cudaGetErrorString(status));
    return fine;
}

// a normal fp16 in +-[2^-10, 2^-5): exponent field 5..9 (bias 15), any mantissa, either sign
uint16_t modest_half(std::mt19937& rng) {
    const uint32_t draw = rng();
    return (uint16_t) (((draw >> 31) << 15) | ((5u + (draw >> 10) % 5u) << 10) | (draw & 0x3ffu));
}

// The two spellings this test takes, printed where an argument is not one of them.
int print_usage() {
    std::printf("usage: mmvq_wave_parity --mode 0 --dump FILE [--tsum 0|1] [--rows1]\n"
                "       mmvq_wave_parity --mode 1|2|3 --ref FILE --expect same|screen|differ "
                "[--tsum 0|1] [--rows1]\n");
    return 2;
}

struct Diff {
    long long compared = 0;
    long long bits = 0;        // outputs whose 32 bits differ
    long long not_finite = 0;
    int first_index = -1;
    uint32_t first_ref = 0, first_got = 0;
};

}  // namespace

int main(int argc, char* argv[]) {
    const char* mode = nullptr;
    const char* dump_path = nullptr;
    const char* ref_path = nullptr;
    std::string expect;
    int tsum = 1;        // the gfx1100 default (core/gfx11_extra.hpp)
    bool rows1 = false;  // the operational default: launch_multi_n's two-rows-per-block arm

    for (int i = 1; i < argc; i += 1) {
        const std::string flag = argv[i];
        const char* next = i + 1 < argc ? argv[i + 1] : nullptr;
        if (flag == "--mode" && next) { mode = next; i += 1; }
        else if (flag == "--dump" && next) { dump_path = next; i += 1; }
        else if (flag == "--ref" && next) { ref_path = next; i += 1; }
        else if (flag == "--expect" && next) { expect = next; i += 1; }
        else if (flag == "--tsum" && next) { tsum = std::atoi(next) != 0; i += 1; }
        else if (flag == "--rows1") { rows1 = true; }
        else return print_usage();
    }
    if (!mode || (!dump_path && !ref_path) || (dump_path && ref_path) || (ref_path && expect.empty())) {
        std::printf("mmvq_wave_parity: --mode plus exactly one of --dump (the reference arm) or "
                    "--ref with --expect\n");
        return 2;
    }
    if (!ref_path && std::string(mode) != "0") {
        std::printf("mmvq_wave_parity: only --mode 0 dumps a reference (the arm the switch is off in)\n");
        return 2;
    }
    if (ref_path && expect != "same" && expect != "screen" && expect != "differ") {
        std::printf("mmvq_wave_parity: --expect takes same, screen or differ\n");
        return 2;
    }

    // BEFORE any native_mmvq call: wave_mmvq.cu's mode() and the rest read the environment at first use.
    fix_environment(mode, tsum, rows1);
    std::printf("mmvq_wave_parity: STRATA_RDNA_MMVQ_WAVE=%s, %s, verify window %d columns\n", mode,
                ref_path ? ("comparing against " + std::string(ref_path) + ", expecting " + expect).c_str()
                         : ("dumping to " + std::string(dump_path)).c_str(),
                MAX_T);
    print_environment();

    // g_multi_exact is a flag, not an environment variable: the bit-exactness argued for the exact kernel is
    // against the EXACT generic layout, and with it off the generic layout takes NW = NCOLS <= 4 ? 4 : 2 warps and
    // a different blocks-per-iteration, so the comparison would be against a different kernel.
    if (!strata::kernels::native_mmvq_multi_exact()) {
        std::printf("mmvq_wave_parity: native_mmvq_multi_exact() is false; this test compares against the exact "
                    "generic layout only\n");
        return 2;
    }

    std::FILE* out = nullptr;
    std::FILE* in = nullptr;
    if (dump_path) {
        out = std::fopen(dump_path, "wb");
        if (!out) { std::printf("mmvq_wave_parity: cannot write %s\n", dump_path); return 2; }
        DumpHeader head{};
        std::memcpy(head.tag, kMagic, sizeof head.tag);
        head.verify_max_t = (uint32_t) MAX_T;
        head.n_formats = (uint32_t) (sizeof FORMATS / sizeof FORMATS[0]);
        head.n_shapes = (uint32_t) (sizeof kShapes / sizeof kShapes[0]);
        head.tsum = (uint32_t) tsum;
        head.rows1 = rows1 ? 1u : 0u;
        head.mode = 0;
        if (std::fwrite(&head, sizeof head, 1, out) != 1) { std::printf("mmvq_wave_parity: short write\n"); return 2; }
    } else {
        in = std::fopen(ref_path, "rb");
        if (!in) { std::printf("mmvq_wave_parity: cannot read %s\n", ref_path); return 2; }
        DumpHeader head{};
        if (std::fread(&head, sizeof head, 1, in) != 1 || std::memcmp(head.tag, kMagic, sizeof head.tag) != 0) {
            std::printf("mmvq_wave_parity: %s is not a reference dump of this test\n", ref_path);
            return 2;
        }
        if (head.verify_max_t != (uint32_t) MAX_T || head.n_formats != sizeof FORMATS / sizeof FORMATS[0] ||
            head.n_shapes != sizeof kShapes / sizeof kShapes[0] || head.tsum != (uint32_t) tsum ||
            head.rows1 != (rows1 ? 1u : 0u) || head.mode != 0) {
            std::printf("mmvq_wave_parity: %s was produced by a different configuration (window %u vs %d, "
                        "%u formats, %u shapes, STRATA_TSUM=%u vs %d, rows1=%u vs %d, mode %u): the two arms must "
                        "differ in STRATA_RDNA_MMVQ_WAVE and nothing else\n",
                        ref_path, head.verify_max_t, MAX_T, head.n_formats, head.n_shapes, head.tsum, tsum, head.rows1,
                        rows1 ? 1 : 0, head.mode);
            return 2;
        }
    }

    cudaStream_t queue = nullptr;
    if (!gpu_ok(cudaStreamCreate(&queue), "stream create")) return 2;

    int failures = 0, errors = 0;
    long long total_compared = 0, total_bits = 0, total_nonfinite = 0;
    std::printf("\n%-8s %6s %6s %4s %4s %10s %10s %10s  %s\n", "type", "n_in", "n_out", "scr", "T", "outputs",
                "bits diff", "nonfinite", "verdict");

    for (const Format& f : FORMATS) {
        if (!strata::kernels::native_mmvq_supported(f.type)) {
            std::printf("%-8s: native_mmvq_supported() says no; this test is for the formats small_mmvq serves\n",
                        f.name);
            errors += 1;
            continue;
        }
        for (const Shape& sh : kShapes) {
            const Trial c{f.name, f.type, f.block_bytes, sh.n_in, sh.n_out};
            const bool admitted = shape_admitted(c.cols_in, c.rows_out);

            // One weight matrix per case, reused by every column count: regenerating it per column count would
            // cost far more host time than the kernels themselves.
            const std::size_t wbytes = strata::kernels::native_mmvq_weight_bytes(c.ggml_fmt, c.cols_in, c.rows_out);
            const std::size_t n_blocks = (std::size_t) c.rows_out * (std::size_t) (c.cols_in / 32);
            if (n_blocks * (std::size_t) c.bytes_per_block != wbytes) {
                std::printf("%-8s %6d %6d: %zu blocks of %d bytes are not the %zu weight bytes native_mmvq "
                            "expects\n", c.label, c.cols_in, c.rows_out, n_blocks, c.bytes_per_block, wbytes);
                errors += 1;
                continue;
            }
            std::mt19937 wrng(90210u + (unsigned) c.ggml_fmt * 7919u + (unsigned) c.cols_in * 31u + (unsigned) c.rows_out);
            std::vector<uint8_t> weights(wbytes);
            for (std::size_t i = 0; i + 4 <= wbytes; i += 4) {
                const uint32_t r = wrng();
                std::memcpy(&weights[i], &r, 4);
            }
            for (std::size_t i = wbytes & ~std::size_t(3); i < wbytes; ++i) weights[i] = (uint8_t) (wrng() & 0xff);
            for (std::size_t k = 0; k < n_blocks; ++k) {   // the fp16 `d` at offset 0 of every block struct
                const uint16_t h = modest_half(wrng);
                std::memcpy(&weights[k * (std::size_t) c.bytes_per_block], &h, 2);
            }
            const uint64_t w_hash = fnv1a(weights.data(), wbytes);

            void* d_weights = nullptr;
            if (!gpu_ok(cudaMalloc(&d_weights, wbytes), "malloc w") ||
                !gpu_ok(cudaMemcpy(d_weights, weights.data(), wbytes, cudaMemcpyHostToDevice), "copy w"))
                return 2;

            long long case_bits = 0;
            bool case_ok = true;
            for (int T = 1; T <= MAX_T; ++T) {
                const std::size_t qall = strata::kernels::native_q8_1_bytes(c.cols_in, T);
                std::mt19937 xrng(4242u + (unsigned) c.ggml_fmt * 97u + (unsigned) c.cols_in + (unsigned) c.rows_out * 13u +
                                  (unsigned) T * 1000003u);
                std::vector<float> acts((std::size_t) T * c.cols_in);
                std::normal_distribution<float> bell(0.0f, 1.0f);
                for (auto& value : acts) value = bell(xrng);
                const uint64_t x_hash = fnv1a(acts.data(), acts.size() * sizeof(float));

                void* d_q8 = nullptr;
                float* d_acts = nullptr;
                float* d_result = nullptr;
                const std::size_t ybytes = (std::size_t) T * c.rows_out * sizeof(float);
                if (!gpu_ok(cudaMalloc(&d_q8, qall), "malloc xq") || !gpu_ok(cudaMalloc(&d_acts, acts.size() * 4), "malloc x") ||
                    !gpu_ok(cudaMalloc(&d_result, ybytes), "malloc y") ||
                    !gpu_ok(cudaMemcpy(d_acts, acts.data(), acts.size() * 4, cudaMemcpyHostToDevice), "copy x") ||
                    // poisoned with NaN, not a finite pattern: an output no kernel wrote then shows up in the
                    // non-finite count instead of comparing equal in both arms
                    !gpu_ok(cudaMemset(d_result, 0xff, ybytes), "poison y"))
                    return 2;

                // ONE quantization: it is not what is under test, and its bytes are hashed into the dump so the
                // two processes cannot silently feed the kernels different activations.
                strata::kernels::quantize_q8_1_rows(d_acts, T, c.cols_in, d_q8, queue);
                if (!gpu_ok(cudaStreamSynchronize(queue), "quantize")) return 2;
                std::vector<uint8_t> xq_host(qall);
                if (!gpu_ok(cudaMemcpy(xq_host.data(), d_q8, qall, cudaMemcpyDeviceToHost), "read xq")) return 2;
                const uint64_t xq_hash = fnv1a(xq_host.data(), qall);

                bool launched_ok = true;
                try { strata::kernels::native_mmvq(c.ggml_fmt, d_weights, d_q8, d_result, c.cols_in, c.rows_out, T, queue); }
                catch (const std::exception& problem) {
                    std::printf("%-8s %6d %6d %4s %4d: %s\n", c.label, c.cols_in, c.rows_out,
                                admitted ? "in" : "out", T, problem.what());
                    launched_ok = false;
                    errors += 1;
                    case_ok = false;
                }
                if (launched_ok && !gpu_ok(cudaStreamSynchronize(queue), "mmvq")) return 2;

                std::vector<uint32_t> got((std::size_t) T * c.rows_out);
                if (launched_ok && !gpu_ok(cudaMemcpy(got.data(), d_result, ybytes, cudaMemcpyDeviceToHost), "read y")) {
                    return 2;
                }

                static_cast<void>(cudaFree(d_q8));
                static_cast<void>(cudaFree(d_acts));
                static_cast<void>(cudaFree(d_result));
                if (!launched_ok) continue;

                Diff d;
                d.compared = (long long) got.size();
                for (uint32_t bits : got) {
                    float as_float = 0.0f;
                    std::memcpy(&as_float, &bits, 4);
                    if (!std::isfinite(as_float)) d.not_finite += 1;
                }

                if (out != nullptr) {
                    Record r{RECORD_TAG, c.ggml_fmt, c.cols_in, c.rows_out, T, w_hash, x_hash, xq_hash, got.size()};
                    if (std::fwrite(&r, sizeof r, 1, out) != 1 ||
                        std::fwrite(got.data(), sizeof(uint32_t), got.size(), out) != got.size()) {
                        std::printf("mmvq_wave_parity: short write to the dump\n");
                        return 2;
                    }
                } else {
                    Record r{};
                    if (std::fread(&r, sizeof r, 1, in) != 1 || r.tag != RECORD_TAG) {
                        std::printf("mmvq_wave_parity: the reference dump ends early or is corrupt at %s "
                                    "%d x %d T=%d\n", c.label, c.cols_in, c.rows_out, T);
                        return 2;
                    }
                    if (r.type != c.ggml_fmt || r.n_in != c.cols_in || r.n_out != c.rows_out || r.ncols != T ||
                        r.n_vals != got.size()) {
                        std::printf("mmvq_wave_parity: the reference dump's case order differs (expected %s "
                                    "%d x %d T=%d with %zu outputs, found type %d %d x %d T=%d with %llu)\n",
                                    c.label, c.cols_in, c.rows_out, T, got.size(), r.type, r.n_in, r.n_out, r.ncols,
                                    (unsigned long long) r.n_vals);
                        return 2;
                    }
                    if (r.w_hash != w_hash || r.x_hash != x_hash || r.xq_hash != xq_hash) {
                        std::printf("mmvq_wave_parity: the two arms were given different inputs at %s %d x %d "
                                    "T=%d (weights %s, activations %s, q8_1 %s): the comparison would be "
                                    "meaningless\n", c.label, c.cols_in, c.rows_out, T,
                                    r.w_hash == w_hash ? "equal" : "DIFFER",
                                    r.x_hash == x_hash ? "equal" : "DIFFER",
                                    r.xq_hash == xq_hash ? "equal" : "DIFFER");
                        return 2;
                    }
                    std::vector<uint32_t> ref(got.size());
                    if (std::fread(ref.data(), sizeof(uint32_t), ref.size(), in) != ref.size()) {
                        std::printf("mmvq_wave_parity: the reference dump ends inside %s %d x %d T=%d\n", c.label,
                                    c.cols_in, c.rows_out, T);
                        return 2;
                    }
                    for (std::size_t i = 0; i < ref.size(); ++i) {
                        if (ref[i] != got[i]) {
                            if (d.bits == 0) { d.first_index = (int) i; d.first_ref = ref[i]; d.first_got = got[i]; }
                            ++d.bits;
                        }
                    }
                }

                total_compared += d.compared;
                total_bits += d.bits;
                total_nonfinite += d.not_finite;
                case_bits += d.bits;

                const char* verdict = "dumped";
                if (in != nullptr) {
                    if (expect == "same") verdict = d.bits == 0 ? "ok" : "FAIL (differs)";
                    else if (expect == "screen")
                        verdict = admitted ? (d.bits > 0 ? "control sees it" : "no power at this T")
                                           : (d.bits == 0 ? "ok (screened out)" : "FAIL (screen leaked)");
                    else verdict = d.bits > 0 ? "control sees it" : "no power at this T";
                    if (expect == "same" && d.bits != 0) { case_ok = false; }
                    if (expect == "screen" && !admitted && d.bits != 0) { case_ok = false; }
                }
                if (d.not_finite != 0) case_ok = false;
                std::printf("%-8s %6d %6d %4s %4d %10lld %10lld %10lld  %s\n", c.label, c.cols_in, c.rows_out,
                            admitted ? "in" : "out", T, d.compared, d.bits, d.not_finite, verdict);
                if (d.bits != 0 && d.first_index >= 0 &&
                    (expect == "same" || (expect == "screen" && !admitted))) {
                    float fr, fg;
                    std::memcpy(&fr, &d.first_ref, 4);
                    std::memcpy(&fg, &d.first_got, 4);
                    std::printf("    first difference: output %d (column %d, row %d): reference 0x%08x (%.9g) vs "
                                "0x%08x (%.9g)\n", d.first_index, d.first_index / c.rows_out,
                                d.first_index % c.rows_out, d.first_ref, (double) fr, d.first_got, (double) fg);
                }
            }

            static_cast<void>(cudaFree(d_weights));
            if (!case_ok) failures += 1;
            // The controls are asserted per case, not per column count: a layout difference need not reach every
            // column count, but a case where it reaches none cannot tell the two layouts apart at all.
            if (in && case_bits == 0 && ((expect == "differ") || (expect == "screen" && admitted))) {
                std::printf("%-8s %6d %6d %4s    *: no output differs at ANY column count, so this comparison "
                            "cannot tell the wavefront layout from the generic one here and mode 3's agreement "
                            "on it would prove nothing\n", c.label, c.cols_in, c.rows_out, admitted ? "in" : "out");
                failures += 1;
            }
        }
    }

    if (out != nullptr) std::fclose(out);
    if (in != nullptr) {
        Record tail{};
        if (std::fread(&tail, sizeof tail, 1, in) == 1) {
            std::printf("mmvq_wave_parity: the reference dump has records this run did not compare\n");
            errors += 1;
        }
        std::fclose(in);
    }
    static_cast<void>(cudaStreamDestroy(queue));

    std::printf("\n%lld outputs, %lld differ bitwise, %lld non-finite\n", total_compared, total_bits,
                total_nonfinite);
    if (total_nonfinite > 0) {
        std::printf("mmvq_wave_parity: FAILED. %lld non-finite outputs from finite scales and activations: the "
                    "bit comparison is only meaningful on finite outputs.\n", total_nonfinite);
        return 1;
    }
    if (errors > 0) {
        std::printf("mmvq_wave_parity: FAILED. %d case(queue) did not run.\n", errors);
        return 1;
    }
    if (failures > 0) {
        std::printf("mmvq_wave_parity: FAILED. %d case(queue) did not meet --expect %s.\n", failures,
                    expect.empty() ? "(dump)" : expect.c_str());
        return 1;
    }
    if (out != nullptr) {
        std::printf("mmvq_wave_parity: reference dumped (STRATA_RDNA_MMVQ_WAVE off, the generic exact layout).\n");
        return 0;
    }
    if (expect == "same") {
        std::printf("mmvq_wave_parity: ok. Every output of wave_exact_kernel is bitwise the generic "
                    "exact layout's, over %d formats x %d shapes x %d column counts.\n",
                    (int) (sizeof FORMATS / sizeof FORMATS[0]), (int) (sizeof kShapes / sizeof kShapes[0]), MAX_T);
    } else if (expect == "screen") {
        std::printf("mmvq_wave_parity: ok. The non-exact wavefront kernel differs from the generic layout on "
                    "every shape the layer's screen admits and on none it rejects, so the screen routes what it "
                    "says it routes and the wave arm really runs where mode 3 claims bit-exactness.\n");
    } else {
        std::printf("mmvq_wave_parity: ok. With the screen lifted the non-exact wavefront kernel differs on every "
                    "shape, so the shapes the screen rejects are quiet under mode 2 because of the screen, not "
                    "because the layout makes no difference there.\n");
    }
    return 0;
}
