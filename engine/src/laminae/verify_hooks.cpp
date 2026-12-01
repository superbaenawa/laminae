// Copyright (C) 2026 BaeNAWA
// SPDX-License-Identifier: GPL-3.0-or-later
// src/laminae/verify_hooks.cpp - the Laminae layer's half of the verify windows.
//
// The hooks in src/core/verify.cpp are calls and nothing else; the reasoning and the state they need live here.
// Verifier member functions may be defined in any translation unit, so this file can reach the engine's private
// state without the upstream source carrying a line of this layer's logic (include/strata/laminae/laminae.hpp).
//
// What is here:
//   - set_pcie_off and the two graph hooks it needs (the PCIe share path left out of the captured windows)
//   - the start-up / per-request decision that drives it (include/strata/laminae/pcie_off.hpp)
//   - the gate that decides whether a window takes the fused router publish (STRATA_ROUTE_PUBLISH)
//   - the gates for the CPU-row combine and its fused wait (STRATA_COMBINE_CPU, STRATA_WAIT_FUSE)
//   - the dispatch-stats note lines the layer's arms add a column to
#include "strata/core/verify.hpp"

#if STRATA_LAMINAE

#include "strata/laminae/pcie_off.hpp"
#include "strata/laminae/combine_cpu.hpp"
#include "strata/laminae/verify_notes.hpp"
#include "strata/core/dispatch_stats.hpp"
#include "strata/core/on_device.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

// The layer's switches are all read the same two ways, so each gate below states only its own rule.
int switch_value(const char* name) {
    const char* set = std::getenv(name);
    return set != nullptr ? std::atoi(set) : 0;
}
bool switch_leads_with(const char* name, char digit) {
    const char* set = std::getenv(name);
    return set != nullptr && set[0] == digit;
}

// What the operator sees when the PCIe share path is left out of the window graphs; the two entry points below
// print it under their own command name.
constexpr const char* kPcieOffNotice = "--pcie-frac 0: the verify windows skip the PCIe share path";

}  // namespace

namespace strata::core {

// --pcie-frac 0: the pool plans no PCIe share, so the window graph leaves that path out - no flag-B wait, no
// staging copy, no empty launch.  The choice is captured INTO the graphs, so changing it has to destroy the ones
// already captured; they are taken again on the next window of each shape.  A no-op when the value does not
// change, and a refusal (false, with `err`) while a prelaunched window is pending - pcie_path_dropped_ then stays with the
// graphs that are still there, which is what lets the caller plan the pool's share from what the windows NOW
// carry rather than from what it asked for.  A graph that still skips the path must never be given a share whose
// rows it would not compute: that is a silently wrong `hit_out`, the failure this whole path exists to avoid.
bool Verifier::set_pcie_off(bool off, std::string& err) {
    if (off == pcie_path_dropped_) return true;
    int retired = 0;   // the captured graphs hold the shape this is changing
    if (!drop_window_graphs(retired, err)) return false;
    pcie_path_dropped_ = off;
    return true;
}

// drop_window_graphs's hook.  The batch layouts' window graphs are record_window's too (capture_batch), so they
// hold the same shape.  Their commit graphs go with them: evict_batch_graph destroys a key's window graph and its
// commit graph together and looks the key up in exec_bm_ only, so a commit graph left behind here is one no
// eviction can ever reach - it holds its VRAM for good.  stage_batch takes the pair back (capture_batch /
// capture_commit_batch are no-ops when the graph is there), so this costs a capture on the next window of each
// layout.
//
// save_bm_ / dcommit_bm_ are left alone on purpose: capture_deferred builds them outside record_window, so they
// carry no window shape, and batch_commit_rows needs the entry its batch_launch_rows captured.
namespace {
// Destroy every graph exec a map holds, count what went, and leave the map empty.
template <typename Graphs>
void retire_graph_execs(Graphs& graphs, int& dropped) {
    for (auto& entry : graphs) {
        if (entry.second == nullptr) continue;
        static_cast<void>(cudaGraphExecDestroy(entry.second));
        dropped += 1;
    }
    graphs.clear();
}
}  // namespace

void Verifier::lam_drop_batch_graphs(int& dropped) {
    retire_graph_execs(exec_bm_, dropped);
    bm_used_ = {};   // the LRU stamps of the layouts just retired
    retire_graph_execs(commit_bm_, dropped);
    static_cast<void>(cudaGetLastError());
}

// pl_launch's hook.  set_pcie_off dropped the graphs captured with the other shape, and capture_all runs at
// start-up only, so a pipelined window has no other way back: capture it again here, into the slot pl_launch is
// about to launch (capture takes exec_[sel_long_][T] when ar_off_ is false, and the pipelined windows always run
// that variant).
bool Verifier::lam_recapture_window(int sl, int T, std::string& err) {
    const bool restore_ar = ar_off_;
    const int restore_sel = sel_long_;
    ar_off_ = false, sel_long_ = sl;   // the variant pl_launch is about to run
    const bool captured = capture(T, err);
    ar_off_ = restore_ar;
    sel_long_ = restore_sel;
    if (!captured) {
        return false;
    }
    if (exec_[sl][T] == nullptr) {
        err = "verify: pipelined window not prepared (capture)";
        return false;
    }
    return true;
}

// STRATA_ROUTE_PUBLISH (opt-in, bitwise): the batched top-10 and the CPU experts' doorbell publish in ONE launch
// (laminae/route_publish.hpp) instead of two, so the ring the pool spins on is rung a launch earlier.  1 = the
// window's rows on any miss, as doorbell_publish_res does; 2 = only the rows of the tokens that route a
// non-resident expert.
//
// Only the doorbell_publish_res arm is replaceable: the publishes that carry the routing weights (remote_opt_ /
// always_publish_ / DOORBELL_STORE) keep their own launch, and so does every path that rewrites ids_ after the
// router (ROUTE_PRIOR, ROUTE_RESIDENT) or plans on the device.  ROUTE_TAIL_RENORM is compatible: it writes only
// the weights, which this arm does not publish.
int Verifier::lam_route_publish_mode(bool dec_batch, int n, bool has_router, int n_expert, int k, bool dev_hits,
                                     float route_prior, float resident_margin, bool doorbell_store) const {
    static const int mode = switch_value("STRATA_ROUTE_PUBLISH");
    if (mode <= 0) return 0;
#if defined(STRATA_USE_HIP)
    if (doorbell_store) return 0;
#else
    (void) doorbell_store;
#endif
    const bool take = dec_batch && n > 1 && n <= 8 && has_router && strata::kernels::native_router_enabled() &&
                      n_expert == 512 && k == 10 && !ar_on() && !device_plan_ && !dev_hits && !remote_opt_ &&
                      !always_publish_ && route_prior <= 0.0f && resident_margin <= 0.0f;
    return take ? (mode >= 2 ? 2 : 1) : 0;
}

// STRATA_COMBINE_CPU (opt-in, bitwise): with CPU experts, the combine reads the CPU rows from the mapped buffer
// and the GPU's from hit_out, so copy_rows_from_mapped and moe_hit_add do not run at all (two launches a
// layer-group); STRATA_WAIT_FUSE folds the wait_flag_ge spin in as well (a third).
//
// Where it applies.  sg_gated_ (STRATA_LFUSE) is excluded by the caller - that path is off here and the gated
// combine keeps its own kernel.
bool Verifier::lam_combine_cpu_applies(bool dec_batch, int n, int k, bool dev_hits, int64_t n_embd) const {
    static const bool on = switch_leads_with("STRATA_COMBINE_CPU", '1');
    return on && !ar_on() && !device_plan_ && !dev_hits && !remote_opt_ && !prof_on_ && k == 10 &&
           strata::kernels::native_moe_combine_enabled() && dec_batch && n > 1 && n <= 8 && m_bal_ == nullptr &&
           strata::kernels::cpu::expert_layout().native && (n_embd & 3) == 0;
}

// The experts hook's whole question, so the upstream file's branch is one call: the switch and the shapes above,
// the gated path the caller excludes, and the buffers the kernel will take.
bool Verifier::lam_cpu_rows_in_combine(bool dec_batch, int n, int k, bool dev_hits, int64_t n_embd, bool gated,
                                       const float* mapped, const float* hit_out, const float* shared,
                                       const float* out) const {
    if (gated) return false;   // STRATA_LFUSE keeps its own gated combine
    if (!lam_combine_cpu_applies(dec_batch, n, k, dev_hits, n_embd)) return false;
    return strata::laminae::combine_cpu_supported(mapped, hit_out, shared, out, n_embd, k, n);
}

}  // namespace strata::core

namespace strata::laminae {

// STRATA_WAIT_FUSE is OFF by default on purpose - ticket 12 measured the upstream rows-wait
// (copy_rows_from_mapped_after, STRATA_FUSE_WAIT) as a loss on this kind of machine, every polling block reading
// the flag over PCIe; the fused combine polls from fewer blocks and only for a token that has a CPU row, but it
// is the same family and has to be measured on its own.
//
// It also needs the device to be able to ACQUIRE at system scope from inside a kernel, and that is an
// ARCHITECTURE property, not a tuning one.  Folding the spin in replaces the acquire the command processor runs
// at the combine's dispatch (the AQL packet's system-scope scacquire) with an in-kernel __threadfence_system().
// On gfx10 / gfx11 those are not the same fence: __threadfence_system() lowers to `buffer_gl1_inv;
// buffer_gl0_inv`, byte for byte what agent scope lowers to, because the ISA has no L2 invalidate and no L2
// bypass bit (LLVM SIGfx10CacheControl::insertAcquire treats SYSTEM and AGENT alike; its volatile path says
// outright that "there is no L2 cache coherent bypass control at the ISA level").  gfx12 added one -
// `global_inv scope:SCOPE_SYS` - which is why verify.cpp's fuse_wait_on() enables the sibling construction
// (copy_rows_from_mapped_after) on gfx12 only.  So the fused combine wait follows the same gate: `=1` means
// "where a shader can acquire at system scope", and `=2` forces it on anywhere for A/B work.  Measured on
// gfx1100 with `=1` ungated: the first multi-token window that routes a CPU expert row diverges from the unfused
// arm (ticket 42).
namespace {
// true where a kernel can acquire at system scope on its own, so a host handshake may be folded into it
bool shader_system_acquire() {
#if defined(STRATA_USE_HIP)
    enum Answer : signed char { kUnasked = 0, kNo = 1, kYes = 2 };
    constexpr int kDeviceSlots = 64;
    static signed char answered[kDeviceSlots];   // asked once per device, not once per window
    int which = -1;
    if (cudaGetDevice(&which) != cudaSuccess) return false;
    if (which < 0 || which >= kDeviceSlots) return false;
    if (answered[which] == kUnasked) {
        cudaDeviceProp props;
        const bool known = cudaGetDeviceProperties(&props, which) == cudaSuccess;
        answered[which] = (known && strata::kernels::gfx_arch_is_gfx12(props.gcnArchName)) ? kYes : kNo;
    }
    return answered[which] == kYes;
#else
    return true;   // CUDA: membar.sys reaches L2
#endif
}
}  // namespace

bool wait_fuse_combine() {
    static const int level = switch_value("STRATA_WAIT_FUSE");
    if (level <= 0) return false;
    if (level >= 2) return true;   // forced: for A/B only, the acquire may be too weak (see above)
    return shader_system_acquire();
}

// strata::dispatch::notef formats at most three values into a buffer of this size; the router line below needs a
// fourth, so the layer's notes format here and hand strata::dispatch::note a finished line.
namespace {
template <typename... Values>
void note_formatted(const char* shape, Values... values) {
    constexpr std::size_t kNoteBytes = 200;
    char line[kNoteBytes];
    std::snprintf(line, sizeof line, shape, values...);
    strata::dispatch::note(line);
}
}  // namespace

void note_router_layer(bool batched, bool sg_ready, bool route_prior, int publish) {
    note_formatted("router layer: batched native router=%ld, shared-expert gate in the router launch=%ld, "
                   "route_prior=%ld, doorbell in the router launch=%ld (2 = per token)",
                   (long) batched, (long) sg_ready, (long) route_prior, (long) publish);
}

void note_experts_rows(int via, bool hits_in_combine) {
    note_formatted("experts layer: cpu rows via %ld (1 = fused wait+copy, 0 = wait then copy, 2 = read by the "
                   "combine, 3 = and its wait), hits in combine=%ld",
                   (long) via, (long) hits_in_combine);
}

void note_combine_kind(int kind) {
    note_formatted("combine layer: kind %ld (0 per-token, 1 multi, 2 multi+hits, 3 multi+hits gated, "
                   "4 multi+cpu rows)",
                   (long) kind);
}

namespace {
// STRATA_PCIE_OFF=0 keeps the path in the graphs (A/B measurement)
bool pcie_off_blocked() {
    static const bool blocked = switch_leads_with("STRATA_PCIE_OFF", '0');
    return blocked;
}
// off when the share rounds to no rows (pcie_num_of's rule): a share under 1/512 plans none either
bool share_is_none(double frac, bool frac_auto, bool has_peer) {
    return (int) (frac * 256.0 + 0.5) <= 0 && !frac_auto && !has_peer;
}
}  // namespace

bool pcie_off_apply(double frac, bool frac_auto, bool has_peer, strata::core::Verifier& ver,
                    const std::function<strata::core::Verifier*(int)>& more, bool announce) {
    // device_hits_active() (set_no_pcie_share): the windows take the device_hits_plan branch, which carries no
    // PCIe path at all and whose pool share is forced to 0 beside it - so `off` stays true there whatever a
    // request asks, sparing a drop and recapture of every window graph each time a request's share crosses 0 for
    // nothing.  (It reads false at start-up: set_no_pcie_share runs after the first call.)
    const bool off = !pcie_off_blocked() && (ver.device_hits_active() || share_is_none(frac, frac_auto, has_peer));
    std::string why{};
    bool applied = ver.set_pcie_off(off, why);
    bool any_off = ver.pcie_off();
    for (int i = 0;; ++i) {
        strata::core::Verifier* also = more(i);
        if (also == nullptr) break;
        applied = also->set_pcie_off(off, why) && applied;
        any_off = any_off || also->pcie_off();
    }
    if (!applied) {   // a window was prelaunched: the graphs keep their shape and the next call tries again
        std::fprintf(stderr, "strata serve: the PCIe share path could not be changed in the verify windows "
                             "(%s); no PCIe share is planned while they carry the other shape\n", why.c_str());
    }
    if (announce && any_off) {
        std::fprintf(stderr, "strata serve: %s\n", kPcieOffNotice);
    }
    return any_off;
}

bool pcie_off_once(strata::core::Verifier& ver, double frac, bool frac_auto, bool one_card, bool has_peer) {
    const bool off = !pcie_off_blocked() && one_card && share_is_none(frac, frac_auto, has_peer);
    std::string why{};
    if (!ver.set_pcie_off(off, why)) {
        std::fprintf(stderr, "strata generate: --pcie-frac 0: %s\n", why.c_str());
        return false;
    }
    if (off) std::fprintf(stderr, "strata generate: %s\n", kPcieOffNotice);
    return true;
}

}  // namespace strata::laminae

#endif  // STRATA_LAMINAE
