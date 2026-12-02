<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/laminae-wordmark-dark.png">
    <img src="assets/laminae-wordmark-light.png" alt="Laminae" width="420">
  </picture>
</p>

Patches and settings on top of [Strata](https://github.com/Niko1221/Strata) for one machine class: an AMD
Radeon RX 7900 XTX (gfx1100, 24 GB) on bare-metal Linux, running Qwen3.8-Flash-Next GSQ-RCO IQ3_S.

This is a personal project by BaeNAWA (GitHub `superbaenawa`). It is not affiliated with or endorsed by the
Strata project, and it comes as is: no support, issues and discussions are off. A problem that also shows on an
upstream build belongs upstream (the repository's `SECURITY.md` and contributing files are upstream's and point
there); problems of this fork's own I may or may not get to.

| This machine, release benchmark (mean of 5 rounds) | Upstream defaults | **Laminae** | Laminae + optional drafter |
|---|---|---|---|
| Decode, short prompts (tok/s) | 74.9 | **103.3** (1.38x) | 110.2 (1.47x) |
| Decode after a 14K prompt (tok/s) | 75.5 | **104.4** (1.38x) | 103.6 (1.37x) |
| TTFT, 14K prompt (s) | 6.60 | **5.64** | 5.50 |
| Prefill 16K / 128K (tok/s) | 2,273 / 3,095 | **2,656 / 3,347** | 2,658 / 3,353 |

Speed-ups are the mean of the per-round ratios against upstream defaults (arm order rotated each round).

Quality first: every change is bit-identical to the path it replaces or passes a fixed KL / top-1 / greedy-answer
gate; lossy shortcuts are not taken, whatever they would gain.

- Base: `Niko1221/Strata` Release 0.2.22, engine and control 0.1.69. One commit per patch.
- The Laminae code is a thin, separate layer, hence the name (`engine/src/laminae`,
  `terminal/serve/laminae_*.py`), behind the CMake option `STRATA_LAMINAE`; upstream files carry only short
  hooks, and `-DSTRATA_LAMINAE=OFF` builds upstream's sources.
- Releases: a gfx1100 Linux engine plus an installer that sits beside an existing upstream Strata install and
  leaves it unchanged.

Everything else (requirements, install, build, measurements and method, every patch and setting with its
numbers, known issues): [`laminae/README.md`](../laminae/README.md).
What I tried and left out, with the numbers: [`laminae/NOT-ADOPTED.md`](../laminae/NOT-ADOPTED.md).

## License

Upstream files, including the hooks in them: MIT (`LICENSE`, upstream's terms). The Laminae layer:
GPL-3.0-or-later (`COPYING`). A build with the layer is a combined work under GPL-3.0-or-later.
The Laminae name and logo (`assets/`) are not covered by the code licenses; you may use them unmodified to
refer to this project.
