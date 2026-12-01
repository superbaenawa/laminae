# Laminae

Laminae is a set of patches and settings on top of [Strata](https://github.com/Niko1221/Strata) (`Niko1221/Strata`),
tuned for one machine class: an AMD Radeon RX 7900 XTX (gfx1100, 24 GB) on bare-metal Linux, running the
Qwen3.8-Flash-Next GSQ-RCO IQ3_S model.  It is a personal project, not affiliated with or endorsed by the Strata
project, and it comes as is, without support.  A problem that also shows on an upstream build belongs upstream;
one that shows only here is ours, and we may or may not get to it.

- Base: `Niko1221/Strata` `b28ca95e3` (Release 0.2.22, engines 0.1.69).
- Source citations (`file:line`) point at the upstream file at the base commit.  With `STRATA_LAMINAE=OFF` that is
  the file the engine builds; in the ON tree the hooks shift line numbers.
- History: one commit per patch, then the configuration and the layer-wide changes.  "ticket N" in commit
  messages refers to our private tracker; the measurements it holds are summarised here.

## This directory

| File | What |
|---|---|
| `laminae.env` | Engine environment (switches) Laminae runs with |
| `engine-args.txt` | Engine command line (reference: control builds it from its preset plus `user_args`) |
| `gfx1100-hipblaslt-100200-laminae.txt` | hipBLASLt tuning table for gfx1100 / hipBLASLt 100200, every row tuned on this card |
| `copy_scan.py` | Check: no layer line copied from upstream or another source |
| `license_scan.py` | Check: layer files GPL-3.0-or-later, upstream files untouched MIT |
| `off_is_upstream.py` | Check: with `STRATA_LAMINAE` off, every upstream file we hook is upstream's |

## Patches (in order)

| # | Patch | Switch | Layer file |
|---|---|---|---|
| 1 | Dynamic PCIe-off expert path | `--pcie-frac 0` path | `src/laminae/verify_hooks.cpp` |
| 2 | ~~HIP include fix in rdna_mmvq.cu~~ (dropped at the 0.1.69 rebase: upstream `0435d6950` has the same fix) | build | - |
| 3 | One-token CPU expert kernels for the i-quant formats (AVX-512) | `STRATA_IQ_REGGRID=1` | `src/laminae/cpu/iq_rows.cpp` |
| 4 | IQ2_S one-token CPU kernel, named-register form | (under `STRATA_IQ_REGGRID`) | `src/laminae/cpu/iq_rows.cpp` |
| 5 | CPU experts' doorbell folded into the batched router launch | `STRATA_ROUTE_PUBLISH=2` | `src/laminae/cuda/route_publish.cu` |
| 6 | The combine reads the CPU rows in place | `STRATA_COMBINE_CPU=1`, `STRATA_WAIT_FUSE=1` | `src/laminae/cuda/combine_cpu.cu` |
| 7 | RDNA wavefront-per-row MMVQ for the 32-element formats | `STRATA_RDNA_MMVQ_WAVE=3` | `src/laminae/cuda/wave_mmvq.cu` |
| 8 | Bitwise parity test for patch 7 | test (`mmvq_wave_parity`) | `src/laminae/tests/wave_mmvq_parity.cpp` |
| 9 | An idle AMD card runtime-suspends while the engine is unloaded | control (with `idle_unload_s`) | `terminal/serve/laminae_idle_power.py` |
| 10 | The DFlash2 fork stream is created only when the fork runs | (with `STRATA_DF2_PRIO=1`) | `src/laminae/df2_fork.cpp` |
| 11 | The combine wait is folded in only where a shader can acquire at system scope | `STRATA_WAIT_FUSE` (`=1`: gfx12 only, gfx1100 keeps the separate wait launch; `=2`: forced, A/B only) | `src/laminae/verify_hooks.cpp` |
| 12 | Launch-shape switches for the decode chain's GEMV kernels | `STRATA_GR_UP_THREADS=1024` (-1.3 to -1.5% of the window's GPU wait). `STRATA_GR_DOWN_RPW=1\|2`, `STRATA_GR_DOWN_THREADS=512`, `STRATA_MMVF_RPB=1\|2` are measuring instruments, not settings: all measured flat or worse; unset, every kernel keeps upstream's shape | `src/laminae/wave_supply.cpp` |
| 13 | Wait for the page tables after each VMM grant before a kernel touches the chunk | `STRATA_MAP_FENCE` (on by default; `=0` leaves it out, A/B only) | `src/laminae/map_fence.cpp` |
| 14 | Retry the same start when the elastic K/V pools fail to come up | control (same argv, `STRATA_START_RETRIES`) | `terminal/serve/laminae_start_retry.py` |
| 15 | Swap the DFlash2 pack per request (greedy / sampled), in place | `STRATA_DF2_PACK2=<second pack>` (opt-in, off by default) | `src/laminae/df2_pack.cpp` |
| 16 | Wavefront-parallel combine and router publish | `STRATA_COMBINE_WAVE=1`, `STRATA_ROUTE_DPP=1` | `src/laminae/cuda/combine_cpu.cu`, `src/laminae/cuda/route_publish.cu` |
| 17 | Two decode variants of the one-token / few-token i-quant rows | `STRATA_IQ2S_PLANES=1`, `STRATA_PK_PERM=1` | `src/laminae/cpu/iq_rows.cpp` |

Each patch passed the quality check under Rules against the path it replaces; patches 13, 15 (unset), 16 and 17
were checked bit-identical (first-logit dumps and greedy answers equal).  Notes on the larger ones:

- **15** Both packs' device images sit in pinned host memory (2 x 324 MiB); a swap writes over the drafter's one
  allocation (24 ms, no VRAM change, no graph recapture) and resets the ring, by default only for a request that
  reuses no prefix (`STRATA_DF2_PACK2_FOR=sampled|greedy`, `STRATA_DF2_PACK2_SWAP=free|always`,
  `STRATA_DF2_PACK2_CHECK=0`).  The swap is bit-transparent, but mixed traffic with the two packs we have gave
  0.984 [0.959, 1.007] against the better pack alone, so it stays off until a pack pair differs more.
- **16** Off or unset, both kernels are the ones upstream launches, ISA unchanged.  `fused_combine_wave`: every
  wavefront scans the GPU hit list in parallel and ORs a rank bitmask by DPP (no LDS; a barrier only where the
  block waits on the host), and issues the resident rows back to back with one gfx11 `vmcnt(0)` before the
  `0.0f +` staging, so the mapped (PCIe) reads that follow do not queue behind each other.
  `route_publish_res_dpp`: the cross-lane folds and the top-k tournament exchange by DPP / permlanex16 instead of
  `__shfl_xor_sync` (which HIP lowers to `ds_bpermute`), same partners in the same order.  gfx1100: combine VGPR
  47-49, LDS 44 -> 0 B; route VGPR 73 -> 67, LDS 288 -> 4 B; no spills, occupancy 16.  The parity tests run every
  case against both kernels of each pair.
- **17** Off or unset, the rows run as before (the former bodies moved verbatim into `default_gu_rows` /
  `default_gu_rows_1t`).  `STRATA_IQ2S_PLANES`: IQ2_S gate/up rows for two or more tokens decode through the
  one-token kernel's code planes, gate/up superblocks pairwise (154 -> 109 instructions per block at two tokens,
  207 -> 156 at four).  `STRATA_PK_PERM`: IQ3_XXS / IQ3_S rows resolve the grid with merge-masked `vpermi2b`
  chains instead of a blend tree and spread the scales with in-lane `vpshufb` instead of `vpermw` (IQ3_S one token
  96 -> 84 per block).  Parity: 330,300 values, 0 differ in all four switch combinations.  The file is compiled for
  AVX-512, so its switches are read at first use from functions without AVX-512 code, never by start-up
  initializers: nothing in it runs before `main()` on an AVX2-only CPU.
- All four patch 16/17 switches together: solo decode 1.015 [1.003, 1.027].

## Layer (`STRATA_LAMINAE`, default ON)

Our code lives under `engine/src/laminae` / `engine/include/strata/laminae` and `terminal/serve/laminae_*.py`;
`engine/cmake/laminae.cmake` holds the option, the source lists and the tests.  An upstream source carries
nothing but a short `#if STRATA_LAMINAE` hook, so `-DSTRATA_LAMINAE=OFF` builds the upstream translation units
and links none of our objects.  Two rules keep that true:

- A hook never changes an upstream line.  Where one has to be altered, the `#if` carries an `#else` with the
  upstream text verbatim.
- Where a hook needs engine state, the layer adds a member function to the engine class (declared in the
  upstream header inside `#if STRATA_LAMINAE`, defined in a layer translation unit), so the body lives in the
  layer and the hook stays one call.

`off_is_upstream.py` checks it: it evaluates `#if STRATA_LAMINAE` as false in each upstream file we touch and
diffs against the base commit; the result must be identical.  The Metal and SYCL builds are separate CMake
projects that never define `STRATA_LAMINAE`, so they compile the upstream sources as they are.

## Configuration

Release default = the configuration measured as "Laminae + incoai" in the release benchmark: `laminae.env`,
`engine-args.txt`, the hipBLASLt table, and upstream's own DFlash2 drafter (the incoai pack that Strata
downloads) at `--draft-conf 0.5`.

- `laminae.env`: upstream switches set to the values measured best on this card, plus the layer's switches.
  `STRATA_HIPBLASLT_TUNING` must hold the absolute path of the table file wherever you put it.
- `engine-args.txt`: the engine argv, written out.  Control builds it from the preset "UP 256K" and the config's
  `user_args`: `--draft-conf 0.5 --expert-cache 7000 --adapt-swaps 192 --adapt-decay 0.92` in `user_args`, and
  `--kv-resident 0 --kv-grow --adapt-async 1` in `args` (in place of the preset's `--kv-resident 32768`).
- Control config: `"idle_unload_s": 600` unloads the model after 10 minutes without requests; with patch 9 the
  card then runtime-suspends.
- Host: `vm.compaction_proactiveness = 0` (see Host settings).

Why the settings that are not plain defaults:

- **hipBLASLt table** (`gfx1100-hipblaslt-100200-laminae.txt`): all 32 rows are our own `tune_hipblaslt` output
  on this card, none copied from the bundled table.  The shape set is the bundled
  `build-hip/tuning/gfx1100-hipblaslt-100200.txt` (26 shapes) plus bf16 N10240 K2560 at T 1024..32768, a prefill
  GEMM the bundled table lacks (it fell back to hipBLAS at every T).  Against the bundled table: 16K-32K prefill
  +1.3-1.5%, TTFT 14K -1.1%, decode neutral; KL 0.000414, top-1 36/36 (not bit-identical: another GEMM solution).
  Solution IDs are tied to hipBLASLt 100200; after a hipBLASLt change, check the shapes with
  `STRATA_HIPBLASLT_VERBOSE=1` and retune.
- **`STRATA_PF_F16=2`**: the 128-token pair FP16 WMMA prefill kernel.  Today the same value as the gfx11 default
  table, written out so a table change cannot move it.  Against `=1`: prefill 16K +0.8% [1.006, 1.010], 32K +1.1%
  [1.003, 1.018], 4K and decode neutral; KL 0.000216, top-1 36/36.
- **`STRATA_ADAPT_OVERLAP=1`**: the adaptive tier's expert copies overlap decoding instead of blocking it
  (single GPU, plain RAM arena).  Opt-in upstream on every backend.  Token-identical by design
  (`generate.cpp:2253-2258`).  Off costs solo decode 6.4% (0.936 [0.910, 0.963]).
  `--adapt-async 1` (below) turns it off again; it is kept for runs without the asynchronous tier.
- **`STRATA_ADAPT_MID=1`, `STRATA_DOT_X4=1`**: the engine 0.1.66 behaviour, which 0.1.69 turned off by default
  on HIP.  `STRATA_ADAPT_MID=1` is upstream's mid-coverage adaptation curve (this card's cache holds 9148 of
  24576 expert slots, 37.2%, inside its 15-65% band); the curve values are also written out as argv
  (`--adapt-swaps 192 --adapt-decay 0.92`) so a cache size outside the band or an upstream default change cannot
  move them.  `STRATA_DOT_X4=1`: the 4-row dot kernels of the CPU expert path (bit-identical).
- **`--adapt-async 1` + `--kv-resident 0 --kv-grow`**: the asynchronous adaptive tier and the elastic K/V.  HIP
  builds never pick the asynchronous tier by themselves (`adapt_async_default.hpp:45`).  Against the overlap tier
  with `--kv-resident 32768` (n=6 rotated): solo decode 1.078 [1.049, 1.108], long (14K prompt) 1.094
  [1.050, 1.140].  The gain is the drafter: with the other tiers its draft time goes from 1.75 to 3.2-4.1 ms per
  window partway through a session; with the asynchronous tier it stays at 1.6 ms.  Costs: expert-cache hit rate
  -1.0 point, CPU ms per token +10%.  The elastic K/V gives back 3.09 GiB of pinned RAM (16384 cells in VRAM,
  grown from the expert cache as the context grows: 9148 -> 7685 slots at 254K cells).  Quality: mean KL
  0.000271, max 0.00215, top-1 36/36, diverging greedy answers read (wording only).
- **`STRATA_GDN_CHUNKED=1`** (upstream gfx11 default: off): cold prefill 32K +5.3% / 64K +7.1% / 128K +6.0%.
  Cost: KL against the upstream default 0.00012 at 4K, 0.00017 at 16K, but 0.023 at 46K (above the 0.016 that
  upstream's own comment states).  Turn it off if your prompts run past ~40K and you value those tokens' exactness
  over prefill speed.
- **`STRATA_ROUTE_TAIL_SKIP=0`**: exact routing (a missed expert routed at rank 7 or lower is still computed).
  Off is the upstream default since engine 0.1.63; written out so an inherited environment cannot turn it on.  On
  an earlier build on this card skip 7 / 8 / 9 gave decode +8.1% / +6.0% / +2.6% at mean KL 0.056 / 0.044 / 0.035
  (agent transcripts 0.144 / 0.117 / 0.092), while PPL moved only +0.4%.  KL 0.056 is about one quant step on top
  of the pack's own error.  When comparing decode numbers with other builds, check this switch first.
- **`STRATA_DF2_PRIO=1`** (drafter streams at high priority; HIP builds leave them at default priority): without
  it the draft takes ~1.8 or ~3.9 ms per window depending on the engine start.  Fast mode 1/6 -> 5/6 starts, solo
  decode +8.2% [1.036, 1.130], bit-identical.  Patch 10 is needed with it: otherwise the unused fork stream holds
  a ninth high-priority queue on a card that gives the process 8, and the loaded idle card stays busy at ~77-81 W
  instead of ~13-20 W.
- **`STRATA_Q6_PACKED=0`**: one gfx11 table default turned off (KL against on: 1e-14 on engine 0.1.69); the
  other gfx11 table defaults stay on.

Values tied to this machine (24 GB VRAM, 64 GB RAM, 16 threads): `--expert-cache 7000` (a byte budget in MiB,
capped by free VRAM; 9148 expert slots here), `--conversation-cache-mib`, `STRATA_PREFILL_CPU_SHARE`,
`STRATA_PREFILL_CPU_SHARE_MAX`, `GPU_MAX_HW_QUEUES=6`.  With less VRAM or RAM, start from upstream's values for
these and measure.

## Drafter

Default: upstream's DFlash2 pack (incoai), which Strata downloads itself, at `--draft-conf 0.5`.

Optional: the san-digital DFlash2 pack.  On this card, solo decode +4.7% [1.014, 1.081] over the incoai pack;
long prompts the other way (incoai +1.7%); prefill and TTFT unchanged.  We do not redistribute it; convert it
yourself:

- Source: Hugging Face `san-digital/Qwen3.8-Flash-Next-DFlash2`, revision `f2e039a6` (`model.safetensors` sha256
  `a75fee73e46545c71e40808d3de14f8b45d4237763e768aaf4aa78db914f433c`).  License: Qwen Community License 1.0 (with
  Apache-2.0 parts); per its model card, read sections 1 and 2 before any commercial use.
- Convert with upstream's `terminal/tools/dflash2_pack.py`:
  - `python -I dflash2_pack.py model.safetensors config.json sd.q4_0.pack --q4_0`
  - `python -I dflash2_pack.py --convert-selector sd.q4_0.pack sd.q4_0-selq4.pack`
- Result `sd.q4_0-selq4.pack` sha256 `dc39f76a5a0bda812e590d66523d6ce4c6ad68c79a524db0dd929cd9b6a4397b`; its
  vocabulary index is identical to the incoai pack's.
- Put `--draft-model <path to sd.q4_0-selq4.pack>` in the control config's `user_args`: control rewrites a
  `--draft-model` in the preset argv.

## Host settings

- `vm.compaction_proactiveness = 0` (e.g. `/etc/sysctl.d/90-laminae-compaction.conf`).  The kernel's proactive
  compaction moves pages the GPU has registered, and the driver then pauses the GPU queues (here 0.5-1.6 s, about a
  minute after the engine starts; the engine holds ~52 GB of a 64 GB machine).  With 0 the pause still happens on most
  starts but is shorter (0.3-1.1 s).  A request in the first minute after a start can take that much longer.

## Rules

How a change gets in:

- Quality first, then speed.  A change is adopted only if it is bit-identical to the path it replaces, or (for
  bit-changing settings) passes our quality set: 12 requests with the speculative draft costs fixed, first-token
  logits at 36 positions, mean KL <= 0.001 and max KL <= 0.01, top-1 36/36, and every greedy answer (512 tokens,
  compared on the answer, all ending with finish_reason "stop") that differs read in full.
- A speed gain counts only when its paired-ratio CI95 excludes 1.0 and its cost (VRAM, RAM, maintenance) is
  stated.  Bit-identical switches with no measured loss stay on without a significant gain (other models and
  quant types may need them).
- Lossy shortcuts (routing approximations such as `STRATA_ROUTE_TAIL_SKIP`, skipped experts, lower-precision
  substitutes) are not adopted however large the speedup; every speed number here is taken at full quality.
- Nothing in the layer is transcribed from upstream, from C5 (our earlier private build, where the first ports
  came from) or from a third-party pull request.  Where bits must match a donor, the order of arithmetic is kept
  and the text is written anew.  `copy_scan.py` checks it:

      python3 laminae/copy_scan.py --source c5=<C5 tree> --source pr6085=<upstream PR 6085 head>

  It takes every line the layer adds over the base (new files and hooks), drops comments, bare structural lines
  and lines under 20 characters, and counts per file the lines found verbatim in the base commit and in each
  `--source` (a directory or a git revision); any hit exits 1, `--show <file>` prints them.  `pr6085` is upstream
  PR 6085's head `ff583f0bd`.  The hipBLASLt table is tuner output measured here and is not scanned.
- Edits to upstream files stay hooks; our code goes in the layer, behind `STRATA_LAMINAE`.
- On every engine bump: diff the gfx11 default table and the dispatch order, and profile-check changed switches.

## License

Two licenses, split by file:

| Files | License | Text |
|---|---|---|
| Upstream `Niko1221/Strata` files, including the short `#if STRATA_LAMINAE` hooks inside them | MIT (upstream's terms, unchanged) | `LICENSE` |
| Laminae layer: `engine/src/laminae/`, `engine/include/strata/laminae/`, `engine/cmake/laminae.cmake`, `laminae/`, `terminal/serve/laminae_*.py`, `terminal/serve/test_laminae_*.py` | GPL-3.0-or-later | `COPYING` |

Each layer file opens with `Copyright (C) 2026 BaeNAWA` and `SPDX-License-Identifier: GPL-3.0-or-later`; upstream
files keep their own headers.  BaeNAWA publishes on GitHub as `superbaenawa`.  A build with the layer
(`STRATA_LAMINAE=ON`, the default) is a combined work under GPL-3.0-or-later; `-DSTRATA_LAMINAE=OFF` compiles no
layer file.  `license_scan.py` checks the split.
