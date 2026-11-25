# Lamina (working name)

Tuned Strata layer for RX 7900 XTX (gfx1100). Private working tree; not for upstream submission.

- Base: `Niko1221/Strata` `2e87c08db` (Release 0.2.20, engines 0.1.66)
- Branch: `lamina` (one commit per patch, then this config)
- Baseline it is measured against: C5 (production, `strata-bq1pipe-m10-iq2e`)

## Patches (in order)

| # | Commit subject | Source (Gitea BaeNAWA/strata) | Switch |
|---|---|---|---|
| 1 | Port the dynamic PCIe-off expert path to 0.1.66 | `issues/9/02` | `--pcie-frac 0` path |
| 2 | Fix a HIP include in rdna_mmvq.cu for local builds | `issues/9/03` | build |
| 3 | Port the one-token CPU expert kernels to the 0.1.66 engine | `issues/13/10` | `STRATA_IQ_FAST=1` |
| 4 | IQ2_S one-token CPU kernel: named-register rewrite (E) | `issues/15/10` | (under IQ_FAST) |
| 5 | Fold the CPU experts' doorbell into the batched router launch | `issues/16/10` | `STRATA_ROUTE_PUBLISH=2` |
| 6 | Let the combine read the CPU rows in place | `issues/16/11` | `STRATA_COMBINE_CPU=1`, `STRATA_WAIT_FUSE=1` |
| 7 | Add an RDNA wavefront-per-row MMVQ layer for the 32-element formats | `issues/21/04` | `STRATA_RDNA_MMVQ_WAVE=3` |
| 8 | Add a bitwise parity test for STRATA_RDNA_MMVQ_WAVE | `issues/21/05` | test (`mmvq_wave_parity`) |
| 9 | Let an idle AMD card runtime-suspend while the engine is unloaded | `issues/25/01` | control (with `idle_unload_s`) |

## Configuration

- `lamina.env`: the engine environment Lamina runs with (U4 set + `IQ_FAST` + R5 switches + `STRATA_Q6_PACKED=0` + `STRATA_RDNA_MMVQ_WAVE=3`).
- `engine-args.txt`: engine argv (preset "UP 256K" + `--draft-conf 0.5`).
- Control config: `"idle_unload_s": 600` (unload the model after 10 min without requests; with patch 9 the card then runtime-suspends).
- hipBLASLt table: `build-hip/tuning/gfx1100-hipblaslt-100200.txt` must sit beside the exe (`STRATA_HIPBLASLT_TABLE=on`); without it prefill GEMMs differ and window hashes diverge from window 0.

Code defaults that are on without any env (not visible in `/proc/<pid>/environ`):

- gfx11 table (17 switches): `CVEC_FUSE TOPK_REG_MIN_BLOCKS Q8_PACKED Q6_PACKED MMVF_ROWS ATTN_LANECELL ATTN_MERGE_V2 EXPERT_V2 EXPERT_V2K EXPDEC TSUM LFUSE GDN_SPLIT PLE_BATCH SMALL_UNR GR_Q32_G GR_Q8_PFS` (Lamina overrides `Q6_PACKED=0`)
- `HC_Q8` on for discrete RDNA3 (`native_dense.cpp`, logs "8-bit hyper-connection weights are on")

## Rules

- Ports from C5 are optimized rewrites, never structure copies; leftovers close to C5 are rewrite targets.
- Keep edits to existing files minimal (hooks); put our code in separate files.
- Every engine bump: diff the gfx11 default table and dispatch order, profile-check changed switches.
