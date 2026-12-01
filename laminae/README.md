# Laminae

Tuned Strata layer for RX 7900 XTX (gfx1100). Private working tree; not for upstream submission.

- Base: `Niko1221/Strata` `b28ca95e3` (Release 0.2.22, engines 0.1.69). Rebased from `2e87c08db` (0.2.20, 0.1.66) on 2026-11-27; the 0.1.66 branch is tag `laminae-0.1.66`.
- Source citations (`file:line`) point at the upstream file at the base commit; with `STRATA_LAMINAE=OFF` that is the file the engine builds, and the hooks shift the line numbers only in the ON tree.
- Branch: `laminae` (one commit per patch, then this config)
- Production: Laminae since 2026-11-27 (user service `laminae.service`; exe built from this branch, named `strata-laminae-<commit>`). C5 (`superbaenawa/Strata-rdna3` line, `strata-bq1pipe-m10-iq2e`) is retired and kept only as a rollback.
- Bit reference for adoption: the A2 production config, m3 specfixed 512 run `r60n_1` (see Rules).
- Tickets: "ticket N" below refers to our internal tracker (not public).

## Patches (in order)

| # | Commit subject | Source (internal ticket/file) | Switch | Layer file |
|---|---|---|---|---|
| 1 | Port the dynamic PCIe-off expert path to 0.1.66 | `9/02` | `--pcie-frac 0` path | `src/laminae/verify_hooks.cpp` |
| 2 | ~~Fix a HIP include in rdna_mmvq.cu for local builds~~ (dropped at the 0.1.69 rebase: upstream `0435d6950` has the same fix) | `9/03` | build | - |
| 3 | Port the one-token CPU expert kernels to the 0.1.66 engine | `13/10` | `STRATA_IQ_REGGRID=1` | `src/laminae/cpu/iq_rows.cpp` |
| 4 | IQ2_S one-token CPU kernel: named-register rewrite (E) | `15/10` | (under IQ_REGGRID) | `src/laminae/cpu/iq_rows.cpp` |
| 5 | Fold the CPU experts' doorbell into the batched router launch | `16/10` | `STRATA_ROUTE_PUBLISH=2` | `src/laminae/cuda/route_publish.cu` |
| 6 | Let the combine read the CPU rows in place | `16/11` | `STRATA_COMBINE_CPU=1`, `STRATA_WAIT_FUSE=1` | `src/laminae/cuda/combine_cpu.cu` |
| 7 | Add an RDNA wavefront-per-row MMVQ layer for the 32-element formats | `21/04` | `STRATA_RDNA_MMVQ_WAVE=3` | `src/laminae/cuda/wave_mmvq.cu` |
| 8 | Add a bitwise parity test for STRATA_RDNA_MMVQ_WAVE | `21/05` | test (`mmvq_wave_parity`) | `src/laminae/tests/wave_mmvq_parity.cpp` |
| 9 | Let an idle AMD card runtime-suspend while the engine is unloaded | `25/01` | control (with `idle_unload_s`) | `terminal/serve/laminae_idle_power.py` |
| 10 | Create the DFlash2 fork stream only when the fork runs | `28/20` | (with `STRATA_DF2_PRIO=1`) | `src/laminae/df2_fork.cpp` |
| 11 | Fold the combine wait in only where a shader can acquire at system scope | `42/06` | `STRATA_WAIT_FUSE` (`=1`: gfx12 only, gfx1100 keeps the separate wait launch; `=2`: forced, A/B only) | `src/laminae/verify_hooks.cpp` |
| 12 | Add the Laminae launch-shape switches for the chain's GEMV kernels | `47/13` | `STRATA_GR_UP_THREADS=1024` (set below: -1.3 to -1.5% of the window's GPU wait). `STRATA_GR_DOWN_RPW=1\|2`, `STRATA_GR_DOWN_THREADS=512`, `STRATA_MMVF_RPB=1\|2` are the instrument, not settings - all three measured flat or worse, and unset every switch is upstream's shape | `src/laminae/wave_supply.cpp` |
| 13 | Wait for the page tables after each VMM grant before a kernel touches the chunk | `55/06` | `STRATA_MAP_FENCE` (on by default; `=0` leaves it out, A/B only) | `src/laminae/map_fence.cpp` |
| 14 | Retry the same start when the elastic K/V pools fail to come up | `55/14` | control (same argv, `STRATA_START_RETRIES`; on the A/B path only when the map fence is off or misses) | `terminal/serve/laminae_start_retry.py` |
| 15 | Swap the DFlash2 pack per request (greedy / sampled), in place | `63/01` + `04` | `STRATA_DF2_PACK2=<second pack>` (opt-in, **unset in production**; `STRATA_DF2_PACK2_FOR=sampled\|greedy`, `STRATA_DF2_PACK2_SWAP=free\|always`, `STRATA_DF2_PACK2_CHECK=0`). Both packs' device images sit in pinned host memory (2 x 324 MiB); a swap writes over the drafter's one allocation (24 ms, no VRAM change, no recapture) and resets the ring, by default only for a request that reuses no prefix. Measured (ticket 63): the swap itself is bit-transparent, but mixed traffic S5 + incoai gave 0.984 [0.959, 1.007] vs S5 alone, so it stays off until a pack pair differs more | `src/laminae/df2_pack.cpp` |
| 16 | Add wavefront-parallel variants of the combine and the router publish (opt-in) | `71/01` | `STRATA_COMBINE_WAVE=1`, `STRATA_ROUTE_DPP=1` (opt-in, read once per process; unset or 0, both launch the kernels they always ran, whose ISA is unchanged). Bit-identical by construction: the same values in the same order, reached with fewer round trips. `fused_combine_wave`: every wavefront scans the GPU hit list in parallel and ORs a rank bitmask by DPP (no LDS; a barrier only where the block waits on the host), issues the resident rows back to back with one gfx11 `vmcnt(0)` before the `0.0f +` staging, so the mapped (PCIe) reads that follow do not queue behind each other. `route_publish_res_dpp`: the cross-lane folds and the top-k tournament exchange by `s26ts::xmov` (DPP / permlanex16) instead of `__shfl_xor_sync` (which HIP lowers to `ds_bpermute`), same partners in the same order; the missed tokens are one LDS word and a plain barrier instead of a flag per token and `__syncthreads_or`. gfx1100: combine VGPR 47-49, LDS 44 -> 0 B; route VGPR 73 -> 67, LDS 288 -> 4 B; spill 0, occupancy 16 for all. `route_publish_parity` runs every case against both router kernels and `combine_cpu_parity` every case against both combine kernels, each kernel named by argument (no switch read) | `src/laminae/cuda/combine_cpu.cu`, `src/laminae/cuda/route_publish.cu` |
| 17 | Add two decode variants of the one-token / few-token i-quant rows (opt-in) | `71/02` | `STRATA_IQ2S_PLANES=1`, `STRATA_PK_PERM=1` (opt-in, meaningful only with `STRATA_IQ_REGGRID=1`; unset or 0, the rows run as before - the former entry bodies moved verbatim into `default_gu_rows` / `default_gu_rows_1t`, instruction-identical, and every other function of the file is unchanged). Bit-identical: integer lanes and the float order per row are the same. `STRATA_IQ2S_PLANES`: IQ2_S gate/up rows for two or more tokens decode through the one-token kernel's code planes and visit gate/up superblocks pairwise, instead of the packed-grid permutes (154 -> 109 instructions per block at two tokens, 207 -> 156 at four). `STRATA_PK_PERM`: IQ3_XXS / IQ3_S rows (one and several tokens) resolve the grid with merge-masked `vpermi2b` chains instead of a blend tree and spread the scales with in-lane `vpshufb` instead of `vpermw` (IQ3_S one token 96 -> 84 per block). Parity: 330,300 values against the unchanged rows, differ 0 in all four switch combinations. The file's switches (these two and `STRATA_IQ_REGGRID`) are read at their first use, in functions kept free of AVX-512 code, instead of by start-up initializers: the file is compiled for AVX-512 and nothing in it may run before main() on an AVX2-only CPU. As a consequence the `STRATA_IQ_REGGRID` tables are built at the first expert-row dispatch rather than at start-up (once per process, thread-safe); the numbers are unchanged | `src/laminae/cpu/iq_rows.cpp` |

Each patch moved into that file in a commit of its own, titled "Move … into the Laminae layer"; the layer
itself is described below.

Later commits on the layer as a whole or its rules (no new switch; config-only commits are described under Configuration):

| Commit | Ticket | What |
|---|---|---|
| `0de9a62f1` | ticket 60 | Adoption gate: max KL 0.01, greedy 512 compared on the answer, speed gain needs a CI and a cost column (Rules below) |
| `3d6ae1e3d` | ticket 65 | hipBLASLt table retuned in full by our own tuner (Configuration below) |
| `069ff2089`, `85ea080bf` | ticket 66 | `copy_scan.py`: the check that no layer line is transcribed from upstream, C5 or a PR |
| `b193126ce`, `5ebed1b93` | ticket 64 | Layer files rewritten in their own form (bit-identical; `copy_scan.py` clean) |
| `3185f2bc0` | ticket 67 | `iq_fast` -> `iq_rows`, `STRATA_IQ_FAST` -> `STRATA_IQ_REGGRID` (names only; the old switch name is no longer read) |

## Layer (`STRATA_LAMINAE`, default ON)

Our code lives under `engine/src/laminae` / `engine/include/strata/laminae` and `terminal/serve/laminae_*.py`;
`engine/cmake/laminae.cmake` holds the option, the source lists and the tests.  An upstream source carries
nothing but a short `#if STRATA_LAMINAE` hook, so `-DSTRATA_LAMINAE=OFF` builds the upstream translation units
and links none of our objects.  Two rules keep that true:

- A hook never changes an upstream line.  Where one has to be altered, the `#if` carries an `#else` with the
  upstream text verbatim.
- Where a hook needs engine state, the layer adds a MEMBER FUNCTION to the engine class (declared in the
  upstream header inside `#if STRATA_LAMINAE`, defined in a layer translation unit).  A member function may be
  defined in any translation unit, so the body lives in the layer and the hook stays one call.

Checkable, and worth re-running after every rebase: evaluate `#if STRATA_LAMINAE` as false in each upstream
file we touch and diff against the base commit - the result must be identical.  The Metal and SYCL builds are
separate CMake projects that never define `STRATA_LAMINAE`, so they compile the upstream sources as they are
and need no stubs for the layer's entry points.

## Configuration

- `laminae.env`: the engine environment Laminae runs with (U4 set + `IQ_REGGRID` + R5 switches + `STRATA_Q6_PACKED=0` + `STRATA_RDNA_MMVQ_WAVE=3` + hipBLASLt table below; the patch 16/17 switches `STRATA_COMBINE_WAVE`, `STRATA_ROUTE_DPP`, `STRATA_IQ2S_PLANES`, `STRATA_PK_PERM` on since ticket 71 - bit-identical, solo decode 1.015 [1.003, 1.027] with all four).
- `engine-args.txt`: engine argv (preset "UP 256K" + `--draft-conf 0.5` + `--draft-model` san-digital pack + `--adapt-swaps 192 --adapt-decay 0.92` + `--kv-resident 0 --kv-grow --adapt-async 1`).
- Control config: `"idle_unload_s": 600` (unload the model after 10 min without requests; with patch 9 the card then runtime-suspends).
- hipBLASLt table: `gfx1100-hipblaslt-100200-laminae.txt` (this directory), copied to the path in `STRATA_HIPBLASLT_TUNING` (this machine: `<data>/hipblaslt/`). Every row is our own `tune_hipblaslt` output (ticket 65, 2026-12-01: all 32 shapes retuned on this card; none copied from the bundled table). The shape set is the bundled `build-hip/tuning/gfx1100-hipblaslt-100200.txt` (26 shapes) plus bf16 N10240 K2560 at T 1024..32768, a prefill GEMM the bundled table lacks (it fell back to hipBLAS at every T; nearest-T lookup covers T<1024 and >32768). Against the earlier table only bf16 N4 K10240 T8192 picked another solution (539 for 542, 0.2124 vs 0.2201 ms); this model never resolves that shape (VERBOSE 1K..64K), and m3 specfixed 512 is 36/36 identical, KL 0. ticket 17: 16K-32K prefill +1.3-1.5%, TTFT 14K -1.1%, decode neutral; KL 0.000414, top-1 36/36, not bit-identical to the bundled table. V1 solution IDs are tied to hipBLASLt 100200: on an engine/hipBLASLt bump re-check shapes with `STRATA_HIPBLASLT_VERBOSE=1` and retune (`tune_hipblaslt`). Without a table prefill GEMMs differ and window hashes diverge from window 0.
- `STRATA_PF_F16=2`: 128-token pair FP16 WMMA prefill kernel (`native_h11p_kernel`). Same value as the gfx11 WMMA default table today, written explicitly so a table change on an engine bump does not move it. ticket 29: vs `=1` prefill 16K +0.8% [1.006, 1.010], 32K +1.1% [1.003, 1.018], 4K and decode neutral; KL 0.000216, top-1 36/36, not bit-identical to `=1`.
- `STRATA_ADAPT_OVERLAP=1`: the adaptive tier's expert swap copies overlap the decode loop instead of blocking it (single GPU, plain RAM arena only). Opt-in on every backend upstream (Niko1221/Strata 2010), so it must be written explicitly or it is off. Token-identical by design (`generate.cpp:2253-2258`: "what changes is only when the bytes arrive"). ticket 41 R2-0: turning it off costs solo decode 6.4% (0.936 [0.910, 0.963]), nd/tok 1.091 [1.074, 1.109], adapt wait 0.36 -> 2.27 ms/window; off-vs-on KL 0.000002, below the on-vs-on repeat KL 0.000082 (that repeat spread comes from the ticket 42 fused-wait defect, not from this switch).
- `STRATA_ADAPT_MID=1`, `STRATA_DOT_X4=1`: the 0.1.66 behaviour, written explicitly because 0.1.69 turned both off by default on HIP. `STRATA_ADAPT_MID=1`: the upstream 4870 mid-coverage curve (this card's cache holds 9148 of 24576 expert slots = 37.2%, inside the 15-65% band: `--adapt-swaps 96 -> 192`, `--adapt-decay 0.70 -> 0.92`; `--adapt-every 1` is explicit). `STRATA_DOT_X4=1`: the 4-row dot kernels of the native CPU expert path (bit-identical, speed only). Measured here (ticket 30): adapt 96/0.70 and 32/0.70 vs 192/0.92 n.s., `STRATA_NO_DOT_X4=1` n.s.; the 0.1.69 rebase A/B (5 rounds) was taken with both on. Since ticket 40 the curve values are also explicit argv (`--adapt-swaps 192 --adapt-decay 0.92`, see `engine-args.txt`): explicit args win over the coverage rule, so a cache size outside the band (ticket 35 arms) or an upstream default change cannot move them; the upstream 4870 start line no longer prints.
- `--adapt-async 1` + `--kv-resident 0 --kv-grow` (argv, ticket 50): the asynchronous adaptive tier and the elastic K/V. HIP builds never pick the asynchronous tier by themselves (`adapt_async_default.hpp:45`, "not a CUDA build"), so it must be explicit; it turns `STRATA_ADAPT_OVERLAP=1` off (`generate.cpp:15125`). Measured (n=6 rotated, vs the overlap tier with `--kv-resident 32768`): solo decode 1.078 [1.049, 1.108], long (14K prompt) 1.094 [1.050, 1.140], nd/tok n.s. (1.012). The gain is the DF2 drafter: with the overlap or the blocking tier the draft goes from 1.75 to 3.2-4.1 ms per window in the middle of a session (5 of 6 runs, and in the production log), with the asynchronous tier it stays at 1.6 ms (12 of 12). Costs: expert-cache hit rate -1.0 pt, CPU ms per token +10%. The elastic K/V gives back the 3.09 GiB of pinned K/V RAM (RssShmem 4.64 -> 1.39 GiB; 16384 cells in VRAM, grown from the expert cache as the context grows, `ticket 48`: 9148 -> 7685 slots at 254K cells). Quality (M3, specfixed): mean KL 0.000271, max 0.00215, top-1 36/36, diverging greedy pairs read (wording only); `--adapt-async 1` alone 0.000235, `--kv-grow` alone 0.000258; with fixed draft costs the asynchronous tier is deterministic run to run (36/36).
- `STRATA_ROUTE_TAIL_SKIP=0`: exact routing - a missed expert that every token of a verify window routes at rank 7 or lower is still computed, not dropped. Off is the upstream default since engine 0.1.63 (`generate.cpp:14934`; 0.1.42-0.1.62 set rank 7 by default on CUDA), written explicitly so a default change or an inherited env cannot turn it on. It is a speed-for-quality trade we do not take: on this card (C5 prod config, adaptation on, vs `=0`) skip 7 / 8 / 9 gave decode +8.1% / +6.0% / +2.6% at mean KL 0.056 / 0.044 / 0.035 (agent transcripts 0.144 / 0.117 / 0.092); with adaptation off skip 7 kept top-1 on only 92.8% of positions. PPL moves only +0.4%, so a PPL-only check misses it; KL 0.056 is the size of the whole UD-Q4_K_XL-vs-Q8_0 gap in the upstream table, about one quant step (IQ3_S -> IQ3_XXS level) added on top of the pack's own error, worst on tool-call text. When comparing against other builds, check this switch first: a decode number taken with it on is not comparable to Laminae's.
  **Platform-dependent, not a universal win.** `generate.cpp:2272-2276` records +5.5..8.3% on an A4000 and +4.4% on a P100 (both bare-metal Linux CUDA), but -2.6% on a Windows RTX 5070 and -21% on an RTX 5090 *Laptop* under WSL2 with `--expert-cache-per-layer` - that one point is why upstream turned the Linux CUDA default off. Every win measured so far is on a bare-metal Linux box, and this machine is one. On a HIP build Windows refuses the switch anyway (`kWinHip`, `win_hip_risky.hpp`), so WSL2 is the untested platform here. Re-measure before moving it to WSL2 or another card, **and whenever `--expert-cache` changes**: the gain is hidden adapt wait, so it shrinks as the CPU expert pool grows (see ticket 35).
  `STRATA_ARENA_MMAP=1` silently refuses it (`generate.cpp:15127`, "not with page-locked swap sources"); that branch has no override, which is what bounded the mmap arena at solo 0.936 in ticket 41.

## Drafter

DFlash2 drafter = san-digital pack, conf 0.5 (ticket 27: solo decode +4.7% [1.014, 1.081] vs the incoai pack; long 14K, prefill, TTFT unchanged; conf 0.4/0.3, `--spec 8` and a calibrated stop rule did not beat 0.5).

- Source: HF `san-digital/Qwen3.8-Flash-Next-DFlash2` rev `f2e039a6` (`model.safetensors` sha256 `a75fee73e46545c71e40808d3de14f8b45d4237763e768aaf4aa78db914f433c`). Licence: Qwen Community 1.0 + Apache 2.0 (check before any public release).
- Convert (`terminal/tools/dflash2_pack.py`):
  - `python -I dflash2_pack.py model.safetensors config.json sd.q4_0.pack --q4_0`
  - `python -I dflash2_pack.py --convert-selector sd.q4_0.pack sd.q4_0-selq4.pack`
- Result `sd.q4_0-selq4.pack` sha256 `dc39f76a5a0bda812e590d66523d6ce4c6ad68c79a524db0dd929cd9b6a4397b`; its vocab index is identical to the incoai pack's.
- Pass `--draft-model` and `--draft-conf` in the control config `user_args`; control rewrites them in the preset argv.
- `STRATA_DF2_PRIO=1`: the drafter streams at high priority (HIP builds leave them at default priority; CUDA builds default to high). Without it `draft` in `strata decode timing` is ~1.8 or ~3.9 ms/window depending on the engine start (the round queues behind the verifier's async commit). ticket 28: fast mode 1/6 -> 5/6 runs, solo decode +8.2% [1.036, 1.130], bit-identical (first-logit dumps 36/36). One run in six still lands slow. Patch 10 is needed with it: without it the unused fork stream `cs2_` holds a second high-priority queue, the process opens 9 compute queues on a card that gives it 8 slots, and the loaded-idle card stays 100% busy at ~77-81 W instead of ~13-20 W (ticket 28 N1: 8 queues, fast mode kept 7/10 vs 3/10 without PRIO, bits at the self-compare floor).

Code defaults that are on without any env (not visible in `/proc/<pid>/environ`):

- gfx11 table (17 switches): `CVEC_FUSE TOPK_REG_MIN_BLOCKS Q8_PACKED Q6_PACKED MMVF_ROWS ATTN_LANECELL ATTN_MERGE_V2 EXPERT_V2 EXPERT_V2K EXPDEC TSUM LFUSE GDN_SPLIT PLE_BATCH SMALL_UNR GR_Q32_G GR_Q8_PFS` (Laminae overrides `Q6_PACKED=0`)
- `HC_Q8` on for discrete RDNA3 (`native_dense.cpp`, logs "8-bit hyper-connection weights are on")

## License

Two licenses, split by file:

| Files | License | Text |
|---|---|---|
| Upstream `Niko1221/Strata` files, including the short `#if STRATA_LAMINAE` hooks inside them | MIT (upstream's terms, unchanged) | `LICENSE` |
| Laminae layer: `engine/src/laminae/`, `engine/include/strata/laminae/`, `engine/cmake/laminae.cmake`, `laminae/`, `terminal/serve/laminae_*.py`, `terminal/serve/test_laminae_*.py` | GPL-3.0-or-later | `COPYING` |

Each layer file opens with `Copyright (C) 2026 BaeNAWA` and `SPDX-License-Identifier: GPL-3.0-or-later`; upstream files keep their own headers. BaeNAWA publishes on GitHub as `superbaenawa`. A build with the layer (`STRATA_LAMINAE=ON`, the default) is a combined work under GPL-3.0-or-later; `-DSTRATA_LAMINAE=OFF` compiles no layer file. `laminae/license_scan.py` checks the split (exit 0 = every added file has the header, no upstream license line touched, `LICENSE` equal to the base's, `COPYING` present).

## Rules

- Quality first, then speed. A switch is adopted only if it is bit-identical to the path it replaces, or (for upstream-side defaults and other bit-changing items) passes, on the m3 harness with fixed draft costs, mean KL <= 0.001 AND max KL <= 0.01 over the 36 dumps, top-1 36/36, and every diverging greedy pair read in full. The greedy requests run to 512 tokens and are compared on the answer (content), not on the reasoning prefix; every one must end with finish_reason "stop" on both sides, or the record is incomplete. Reference and arm use the same greedy length: the generated length changes the engine state later requests see, so it is part of the bit reference.
- A speed gain is adopted only when its paired-ratio CI95 excludes 1.0 and its cost column is filled in (VRAM slots or bytes, maintenance surface). The ratio is stated with its metric (tok/s, window GPU wait, prefill tok/s); there is no flat ratio floor. Bit-identical switches with no measured loss stay on without a significant gain (other models and quant types may need them).
- Lossy shortcuts (routing approximations such as `STRATA_ROUTE_TAIL_SKIP`, skipped experts, lower-precision substitutes) are not adopted however large the speedup; every speed number in this directory is taken at full quality.
- Ports from C5 are optimized rewrites, never structure copies; leftovers close to C5 are rewrite targets.
- Nothing in the layer is transcribed from upstream, C5 or a third-party pull request either (ticket 64). Where bits must match a donor, keep its order of arithmetic and write the text anew. `laminae/copy_scan.py` checks it and is part of every adoption record ("copy scan 0"):

      python3 laminae/copy_scan.py --source c5=<C5 tree> --source pr6085=<PR 6085 head>

  It takes every line the layer adds over the base (new files and hooks), drops comments, bare structural lines and lines under 20 characters, and counts per file the lines found verbatim in the base commit and, beyond the base, in each `--source` (a directory or a git revision); any hit exits 1, `--show <file>` prints them. Sources this machine checks: C5 = `superbaenawa/Strata-rdna3` tree as deployed (`<C5 tree>`, `b707985e4` + its uncommitted prod patch), `pr6085` = `Niko1221/Strata` PR 6085 head `ff583f0bd` (MozgiDev). Add a source whenever code arrives from a new place. Tuner output (`gfx1100-hipblaslt-100200-laminae.txt`, all rows measured here, ticket 65) is data and is not scanned.
- Keep edits to existing files minimal (hooks); put our code in separate files, behind `STRATA_LAMINAE` (see
  the Layer section above).
- Every engine bump: diff the gfx11 default table and dispatch order, profile-check changed switches.
