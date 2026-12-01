// Copyright (C) 2026 BaeNAWA
// SPDX-License-Identifier: GPL-3.0-or-later
// src/laminae/df2_pack.cpp - STRATA_DF2_PACK2 (include/strata/laminae/df2_pack.hpp).
//
// Three pieces: the pack index (read from the FILE, so the layer never reaches into the drafter to learn what
// it loaded), the host image of a pack's weights as the card holds them, and the two drafter members the hooks
// in core/dflash2.hpp declare.
//
// THE IMAGE IS NOT THE FILE.  A matrix reaches the card TILED - the int8 or nibble plane first, the fp16 scale
// plane after it, the same total bytes as the GGUF blocks it came from - and the tiling runs on the GPU.  So
// an image is built by reading the file into it and then replacing each matrix with its tiled self through a
// pair of scratch buffers one tensor wide, which is also why building one costs a few tens of MiB of VRAM for
// as long as it takes and nothing afterwards.  Everything that is not a matrix (the f32 norms, the selector's
// two codebooks) reaches the card as it sits in the file and is already in place after the read.
//
// WHETHER THE LAYER TILES THE WAY THE ENGINE DOES is checked rather than argued: at start-up the layer builds
// an image of the pack the engine ALREADY loaded and compares it with the bytes read back off the card.  They
// differ - the feature turns itself off before it has written anything.
#include "strata/laminae/df2_pack.hpp"

#if STRATA_LAMINAE

#include "strata/core/dflash2.hpp"
#include "strata/core/on_device.hpp"
#include "strata/kernels/dflash2.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

namespace strata::core {

bool Dflash2Drafter::laminae_pack_read(void* host, uint64_t bytes, std::string& err) {
    uint64_t want = 0;
    for (const Tensor& t : tensors_) want = std::max(want, t.off + t.bytes);
    if (blob_ == nullptr || want != bytes) { err = "the pack on the card is not the size its file's index asks for"; return false; }
    const OnDevice dev_scope(device_);
    if (cudaMemcpy(host, blob_, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) { err = "reading the pack back off the card failed"; return false; }
    return true;
}

bool Dflash2Drafter::laminae_pack_write(const void* host, uint64_t bytes, std::string& err) {
    uint64_t want = 0;
    for (const Tensor& t : tensors_) want = std::max(want, t.off + t.bytes);
    if (blob_ == nullptr || blob_shared_ || want != bytes) { err = "the pack on the card is not this drafter's to replace"; return false; }
    const OnDevice dev_scope(device_);
    const bool drained = context_wait(err);
    if (!drained) return false;
    if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = "the drafter's stream did not drain before the pack was replaced"; return false; }
    if (cudaMemcpy(blob_, host, bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "writing the second pack to the card failed"; return false; }
    reset();   // every K/V slot and every logged row came through the pack that is no longer there
    return true;
}

}  // namespace strata::core

namespace strata::laminae {
namespace {

enum Form { kPlain, kQ8, kQ4 };   ///< how a tensor reaches the card: as it lies in the file, or tiled

struct PackTensor {
    Form form = kPlain;
    int64_t rows = 0, cols = 0;
    uint64_t off = 0;
    uint64_t bytes = 0;
};

struct PackIndex {
    std::vector<std::string> text_lines;   ///< the index's cfg and t lines, in order, exactly as written
    std::vector<PackTensor> tensors;
    uint64_t blob = 0;                ///< the device allocation the index asks for
    long data = 0;                    ///< where the tensor data begins in the file
};

bool read_index(const std::string& path, PackIndex& ix, std::string& err) {
    std::FILE* const f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) { err = path + " cannot be opened"; return false; }
    struct Shut { std::FILE* f; ~Shut() { std::fclose(f); } } shut{f};
    uint32_t head[3] = {};
    if (std::fread(head, 4, 3, f) != 3 || std::memcmp(head, "DF2P", 4) != 0 || head[1] != 1) { err = path + " is not a DF2P v1 pack"; return false; }
    std::string text(head[2], '\0');
    if (std::fread(text.data(), 1, head[2], f) != head[2]) { err = path + " stops inside its index"; return false; }
    ix.data = 12 + (long) head[2];
    std::istringstream index(text);
    for (std::string line; std::getline(index, line);) {
        std::istringstream fields{line};
        std::string kind, name;
        fields >> kind;
        if (kind != "cfg" && kind != "t") continue;
        ix.text_lines.push_back(line);
        if (kind == "cfg") continue;
        PackTensor t;
        std::string dtype;
        fields >> name >> dtype >> t.rows >> t.cols >> t.off >> t.bytes;
        if (!fields) { err = path + ": the index line \"" + line + "\" is not a tensor"; return false; }
        if (dtype == "q8_0") t.form = kQ8;
        else if (dtype == "q4_0" && name.find("_codebook") == std::string::npos) t.form = kQ4;
        ix.tensors.push_back(t);
        ix.blob = std::max(ix.blob, t.off + t.bytes);
    }
    if (ix.tensors.empty()) { err = path + " names no tensor"; return false; }
    return true;
}

/// The first line the two indexes do not share, for the refusal message; empty when they are the same index.
std::string first_difference(const PackIndex& a, const PackIndex& b) {
    const size_t common = std::min(a.text_lines.size(), b.text_lines.size());
    for (size_t i = 0; i < common; ++i)
        if (a.text_lines[i] != b.text_lines[i]) return "\"" + a.text_lines[i] + "\" against \"" + b.text_lines[i] + "\"";
    if (a.text_lines.size() != b.text_lines.size())
        return std::to_string(a.text_lines.size()) + " index lines against " + std::to_string(b.text_lines.size());
    return {};
}

/// `img` (ix.blob bytes) gets the pack's weights as the card holds them.  Costs two tensor-wide device buffers
/// while it runs and nothing after.
bool build_image(const PackIndex& ix, const std::string& path, uint8_t* img, std::string& err) {
    std::FILE* const f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) { err = path + " cannot be opened"; return false; }
    struct Shut { std::FILE* f; ~Shut() { std::fclose(f); } } shut{f};
    // the file lays the tensors out at the offsets its index gives, so one read puts every one of them where
    // the card wants it and the tiled ones are then replaced in place
    if (std::fseek(f, ix.data, SEEK_SET) != 0 || std::fread(img, 1, ix.blob, f) != ix.blob) { err = path + " is shorter than its index"; return false; }
    uint64_t widest = 0;
    for (const PackTensor& t : ix.tensors) widest = std::max(widest, t.bytes);
    uint8_t* blocks = nullptr;
    uint8_t* tiled = nullptr;
    struct Give { uint8_t** a; uint8_t** b; ~Give() { cudaFree(*a); cudaFree(*b); } } give{&blocks, &tiled};
    if (cudaMalloc((void**) &blocks, widest) != cudaSuccess || cudaMalloc((void**) &tiled, widest) != cudaSuccess) {
        err = "there is no room on the card for the " + std::to_string(widest >> 20) + " MiB the tiling works in";
        return false;
    }
    for (const PackTensor& t : ix.tensors) {
        if (t.form == kPlain) continue;
        if (cudaMemcpy(blocks, img + t.off, t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "a tensor did not reach the card to be tiled"; return false; }
        if (t.form == kQ8) kernels::df2_q8_tile(blocks, tiled, tiled + t.rows * t.cols, (int) t.cols, t.rows * t.cols / 32, nullptr);
        else kernels::df2_q4_tile(blocks, tiled, tiled + t.rows * t.cols / 2, (int) t.cols, t.rows * t.cols / 32, nullptr);
        if (cudaMemcpy(img + t.off, tiled, t.bytes, cudaMemcpyDeviceToHost) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
            err = "tiling a tensor failed";
            return false;
        }
    }
    return true;
}

struct Packs {
    bool armed = false;
    bool pack2_greedy = false;   ///< STRATA_DF2_PACK2_FOR=greedy: the second pack serves the greedy requests
    bool swap_always = false;    ///< STRATA_DF2_PACK2_SWAP=always: take a swap that costs the ring
    uint64_t bytes = 0;
    void* image[2] = {};         ///< [0] the --draft-model pack, [1] STRATA_DF2_PACK2
    int on_card = 0;
    long long swaps = 0, kept = 0;
};

Packs& packs() {
    static Packs p;
    return p;
}

void give_back(void* a, void* b) {
    cudaFreeHost(a);
    cudaFreeHost(b);
}

}  // namespace

void df2_pack_arm(core::Dflash2Drafter& df2, bool on, bool shared_blob, const std::string& pack1) {
    const char* second = std::getenv("STRATA_DF2_PACK2");
    if (second == nullptr || second[0] == '\0') return;   // unset: the engine drafts from one pack, as upstream does
    const char* no = !on                 ? "DFlash2 is not drafting here"
                     : shared_blob       ? "the batch slots draft from this pack and would not see it change"
                     : pack1.empty()     ? "there is no --draft-model pack for it to stand beside"
                                         : nullptr;
    PackIndex first, alt;
    std::string err;
    if (no == nullptr && (!read_index(pack1, first, err) || !read_index(second, alt, err))) no = err.c_str();
    std::string differs;
    if (no == nullptr) {
        differs = first_difference(first, alt);
        if (!differs.empty()) {
            differs = "the two packs are laid out differently (" + differs + "), so one cannot be written over the other";
            no = differs.c_str();
        }
    }
    if (no != nullptr) { std::fprintf(stderr, "strata laminae: STRATA_DF2_PACK2 is off: %s\n", no); return; }

    const core::OnDevice on_device(df2.device());
    void* live = nullptr;
    void* alternate = nullptr;
    if (cudaHostAlloc(&live, first.blob, cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc(&alternate, first.blob, cudaHostAllocPortable) != cudaSuccess) {
        give_back(live, alternate);
        std::fprintf(stderr, "strata laminae: STRATA_DF2_PACK2 is off: two %.0f MiB pinned images do not fit in host memory\n", (double) first.blob / 1048576.0);
        return;
    }
    const std::chrono::steady_clock::time_point began = std::chrono::steady_clock::now();
    bool ok = df2.laminae_pack_read(live, first.blob, err);
    // the layer's tiling against the engine's: an image of the pack that is ALREADY on the card, built the way
    // the second one will be, has to be the bytes that came back off it
    static const bool prove = [] { const char* e = std::getenv("STRATA_DF2_PACK2_CHECK"); return !(e != nullptr && e[0] == '0'); }();
    if (ok && prove) {
        std::vector<uint8_t> mine(first.blob);
        ok = build_image(first, pack1, mine.data(), err);
        if (ok && std::memcmp(mine.data(), live, first.blob) != 0) {
            err = "the layer builds " + pack1 + " differently from the engine, so it cannot be trusted with the second pack";
            ok = false;
        }
    }
    if (ok) ok = build_image(alt, second, (uint8_t*) alternate, err);
    if (!ok) {
        give_back(live, alternate);
        std::fprintf(stderr, "strata laminae: STRATA_DF2_PACK2 is off: %s\n", err.c_str());
        return;
    }

    Packs& p = packs();
    p.bytes = first.blob;
    p.image[0] = live;
    p.image[1] = alternate;
    p.on_card = 0;
    const char* whose = std::getenv("STRATA_DF2_PACK2_FOR");
    p.pack2_greedy = whose != nullptr && whose[0] == 'g';
    const char* when = std::getenv("STRATA_DF2_PACK2_SWAP");
    p.swap_always = when != nullptr && when[0] == 'a';
    p.armed = true;
    std::fprintf(stderr, "strata laminae: STRATA_DF2_PACK2: %s drafts the %s requests, %s the rest; both packs are %.0f MiB of pinned host memory, "
                 "read and checked in %.1f s; a request whose pack is not the one on the card swaps it %s\n",
                 second, p.pack2_greedy ? "greedy" : "sampled", pack1.c_str(), (double) first.blob / 1048576.0,
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count(),
                 p.swap_always ? "always" : "only when it reuses no prompt prefix, so that the ring the swap clears was going to be refilled anyway");
}

void df2_pack_pick(core::Dflash2Drafter& df2, bool df2_active, bool greedy, long long resume) {
    Packs& p = packs();
    if (!p.armed || !df2_active) return;
    const int wants = greedy == p.pack2_greedy ? 1 : 0;
    if (wants == p.on_card) return;
    if (resume > 0 && !p.swap_always) { ++p.kept; return; }   // the ring holds rows this request would have read

    const std::chrono::steady_clock::time_point began = std::chrono::steady_clock::now();
    std::string err;
    if (!df2.laminae_pack_write(p.image[wants], p.bytes, err)) {
        p.armed = false;
        std::fprintf(stderr, "strata laminae: STRATA_DF2_PACK2: %s: this request and every one after it draft from the pack on the card\n", err.c_str());
        return;
    }
    p.on_card = wants;
    ++p.swaps;
    char since[96] = "";
    if (p.kept > 0) std::snprintf(since, sizeof(since), " (%lld requests before it kept the pack they found)", p.kept);
    p.kept = 0;
    std::fprintf(stderr, "strata laminae: DFlash2 pack %d of 2 for this %s request, written in %.1f ms; the drafter's ring starts over%s\n",
                 wants + 1, greedy ? "greedy" : "sampled",
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count(), since);
}

}  // namespace strata::laminae

#endif  // STRATA_LAMINAE
