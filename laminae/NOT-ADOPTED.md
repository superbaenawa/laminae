# Tried and not adopted

Everything I measured for Laminae and left out, with the number that decided it. Same machine, model and
method as the main README (Performance, Rules): ratios are paired per round against the arm in use at the
time, CI95 in brackets, `*` = the CI excludes 1.0, n.s. = it does not. Measured on the Laminae engine of the
day (0.1.66 or 0.1.69 base), so a few numbers predate later patches; none of the verdicts depends on that.

Kept here so nobody (me included) measures the same thing twice. A row is not a claim that the idea is bad
elsewhere: other cards, models or quant types may well come out differently.

## Lost quality

Faster, but not at full quality.

| Change | Decisive numbers | Why not |
|---|---|---|
| `STRATA_ROUTE_TAIL_SKIP=7/8/9` (drop the last routed experts) | decode +8.1 / +6.0 / +2.6%, first-token KL 0.056 / 0.044 / 0.035 (agent/tool text 0.144 / 0.117 / 0.092), perplexity unchanged | About one quant step of quality, worst on tool calls; perplexity does not show it. Some builds ship it on: check this switch before comparing speeds |
| `STRATA_HC_Q8=0 STRATA_HC_REQ8=1` (8-bit hyper-connection weights, upstream code) | window -0.33 ms (1.3%), but tokens per window 0.964 [0.936, 0.993]*, solo decode 0.985 n.s., 8 of 12 greedy answers differ | Coarser weights shorten acceptance and cancel the window gain; the bit-identical alternative (hc up planes, below) was too small |
| `STRATA_GDN_CHUNKED=1` (was in Laminae, reverted before release) | prefill 32K-128K +5-7%*; KL <= 0.0003 up to 16K, 0.00096 at 39K, 0.023 at 46K; quality set KL mean 0.00042 / max 0.0034, 9 of 12 greedy answers differ | KL grows with prompt length. Quality first: back to upstream's default (0) |
| IQ3_XXS pack instead of IQ3_S | prefill 4K +8.5%, decode about equal; KL against IQ3_S 0.0038 mean / 0.029 max, 2 of 12 answers equal | Lower quality for a small gain |
| `STRATA_PLE_BATCH=0` | bits 0/36, prefill -9 / -15% | Slower and different |

## No gain, or a loss

Bit-identical or quality-neutral, but not faster.

| Change | Decisive numbers | Why not |
|---|---|---|
| `HSA_ENABLE_SDMA=0` | window time 1.138 (slower), prefill 16K 0.844, TTFT 14K 1.187 | Loss everywhere |
| Upstream `STRATA_FUSE_WAIT` / `STRATA_FUSE_HITS` (off on gfx11) | solo decode 0.971 [0.946, 0.997]*, 0.980 n.s., 0.989 n.s. | No gain, one arm a significant loss |
| Forcing upstream's fused gated-residual path past its gate (this card has too few slots for its grid) | 0.978 [0.959, 0.998]* | Loss |
| Adaptive cache curve 96 / 0.70 and 32 / 0.70 instead of 192 / 0.92 | decode n.s. at n=10 (a +5.4% at n=5 vanished), CPU +13-16% | No gain; 192 / 0.92 is now written out in `engine-args.txt` |
| `STRATA_NO_DOT_X4=1` | n.s., bit-identical | No gain |
| `--expert-cache 7250` (9,477 slots) | 268 MiB VRAM left, the drafter falls to its slow mode, solo -4.2%* | Loss: 7000 is the ceiling on 24 GB |
| `--kv-resident 20480` (with or without `--expert-cache 7059`) | 0.989 n.s. / 1.013 n.s. | No gain |
| `--kv-grow` alone | 0.976* (adaptive wait 0.31 -> 1.03 ms a window) | Loss alone; adopted later together with `--adapt-async 1` |
| `--vram-reserve-mib 400 --expert-cache 7118` | 9,305 slots, 1.002 n.s. | No gain |
| Smaller RAM footprint for the expert arena (`STRATA_ARENA_MMAP=1`, `--resident-experts`, `STRATA_ADAPT_OVERLAP=0`) | 0.549, 0.756-0.805, 0.936* | Large losses |
| `GPU_MAX_HW_QUEUES=2` | prefill 16K -32% | Loss |
| `GPU_MAX_HW_QUEUES=4` + `STRATA_HIP_QUEUE_PRIME` (fixes the drafter's queue placement) | bits 36/36, solo 0.993 n.s., decode after 14K 0.959* | Fixes the slow drafter mode on the blocking adaptive tier, but the async tier Laminae runs already avoids it |
| `STRATA_DF2_FORK=1` | solo 0.865 / 0.931 (with `STRATA_DF2_PRIO=1`), one more GPU queue, ~75 W at idle | Loss |
| `--spec 8`, draft confidence 0.4 / 0.6 / 0.7 (san-digital drafter) | 0.4: 1.033 n.s. (decode after 14K 0.989); 0.6: 1.026 n.s.; 0.7: 1.013 n.s.; spec 8 no gain | Confidence 0.5 kept |
| Drafter selector calibration | simulated +1-2% (an oracle that never drafts a rejected row: +17%) | The gap is discrimination, not calibration |
| MTP drafter instead of DFlash2 (upstream's, and a tuned third-party dense file) | upstream MTP about equal to DFlash2; the tuned file against the san-digital DFlash2 drafter at 6 draft tokens: solo 1.005 n.s., decode after 14K 0.945 [0.892, 1.001] | No gain |
| Switching drafter by prompt length (DFlash2 <-> MTP) | no crossover length; MTP wins only Korean prose (+5-10%) | Length is the wrong axis |

## Written, measured, dropped

Code that was written in full, passed its own checks, and still lost.

| Change | What the code did | Decisive numbers | Status |
|---|---|---|---|
| k-quant weights for upstream's persistent GDN chain (`STRATA_MEGAKERNEL`) | The chain runs a GDN layer's five stages in one persistent kernel, but its three GEMVs read Q8_0 only, so no layer of this model ever entered it. Weight traits for Q4_K / Q5_K / Q6_K (256-element super-blocks of eight 32-element sub-blocks, a per-column half dot) made the GEMV body format-agnostic; the format triplets this pack actually has were instantiated from a list; the layer-entry test became "is this triplet compiled in" instead of "is it Q8_0". The grid was sized from the VGPR rule, not the runtime occupancy call, which is wrong on gfx1100. About 510 lines, +8.3 MB of exe | 26 of 36 GDN layers entered; KL mean 0.00023 / max 0.0016, top-1 36/36 (passes), but GPU wait 1.059 [1.054, 1.064]*, solo decode 0.963 [0.950, 0.975]*. The chain saves only graph nodes (about 0.35 ms a window at best), not stage time | Not committed |
| Plane layout for the hyper-connection `up` read | Q8_0 stores fp16 scale + 32 codes interleaved in 34-byte blocks. At load the Q8_0 copy was split once into two planes (int8 codes at the element index, one f32 scale per 32 values) and a new read kernel multiplied in the same order, so bits stay identical. Parity tests for 4 shapes. About 610 lines | bits 36/36, -0.085 ms a window (0.36%) for +337.5 MiB VRAM (about 174 expert slots) | Not committed |
| DFlash2 drafter weight swap per request (greedy -> san-digital, sampled -> incoai) | Both packs on the host; a pre-request hook copies the chosen one into the same VRAM buffer (24 ms a swap, no VRAM or slot change); the test uses only deterministic request fields | swap itself bit-transparent (8/8), mixed traffic 0.984 [0.959, 1.007] n.s. | In Laminae as opt-in `STRATA_DF2_PACK2` (patch 15), off, for a better future pack |
| Launch-shape switches for three decode GEMVs (`STRATA_GR_DOWN_RPW`, `STRATA_MMVF_RPB`, `STRATA_GR_DOWN_THREADS`) | Change only which warp computes which rows (per-row dot, lane slice and reduction unchanged, so bit-identical), read from the layer instead of upstream's fixed template arguments | rows-a-warp 1.015 / 1.007 (slower: the staging is re-read per extra block), equal blocks and bytes with twice the waves 1.002 n.s. | In Laminae as switches, unset (patch 12); the same patch's `STRATA_GR_UP_THREADS=1024` was adopted |
| Re-assigning cache misses to the GPU within a step | Upstream's cache never admits once full; the test became "does the GPU finish this expert sooner" (only when the layer's CPU wait exceeds the 85.5 us a slot fill costs), with a per-layer profile to decide | moving unconditionally costs +54 us a window (breaks even only above 75 GB/s PCIe); the oracle ceiling +0.75% is below what the benchmark resolves | Not committed |
| Q2_0 down AVX-512 kernel | SIMD down kernel, bitwise parity on 2,664 cases, 2.5x the scalar kernel alone | engine n.s. (0.986 [0.969, 1.003]): the engine never sends Q2_0 down through that path; the existing kernel already runs at 37.4 GB/s. My harness had measured a path the engine does not take | Dropped |
| IQ2_S gate/up, four super-blocks a batch | On top of the adopted variant (lookup tables in named registers instead of a stack array), the 2 KB table read once for four rows instead of two | 58.4 GB/s against 60.3 for the two-row batch | Dropped; the two-row variant is patch 4 |

## Closed before measuring

| Idea | Why it was closed |
|---|---|
| Re-laying out IQ3_S weights so the 110-byte blocks align | The premise was split loads on the odd half of the blocks. The gfx1100 ISA already loads `qs` as one `flat_load_b64`, and declaring 16-byte alignment produces byte-identical code |
| Pre-expanding lookup tables into the pack | Nothing static is re-expanded per token: the hyper-connection Q8_0 -> bf16 conversion runs in prefill only; decode reads Q8_0 directly |
| More shared-expert GEMVs on the wavefront-per-row kernel (patch 7) | All 352 candidate shapes fail the existing `n_out >= 1024` screen; this model has none to gain |
