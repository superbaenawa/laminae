# Copyright (C) 2026 BaeNAWA
# SPDX-License-Identifier: GPL-3.0-or-later
"""Laminae: let an AMD card runtime-suspend while the engine is unloaded (idle_unload_s).

Every read of an amdgpu card's sysfs (gpu_busy_percent, mem_info_vram_*, hwmon) resumes the device, so the
once-a-second /metrics sampler alone keeps an idle card out of runtime suspend.  While the engine is unloaded
nothing on the card is ours to watch: the sampler skips the GPU and /metrics shows no GPU figures until the
next request loads the model again.

This is a layer file: serve/server.py imports it inside a suppressed ImportError, so deleting it restores the
upstream behaviour exactly.  It changes the sampler the same way - by wrapping each reader's `ok()` rather
than by editing Telemetry.sample, whose GPU block is guarded by `self.gpu.ok()` and nothing else.  Wrapping the
readers is also the only form that is safe with the sampler thread running: it adds no state that has to be put
back after the call."""


def pause_gpu_reads_while_unloaded(svc):
    # Anything but an AMD card, or no telemetry yet, leaves nothing to wrap: getattr below then yields ().
    tel = getattr(svc, "telemetry", None) if getattr(svc, "backend", None) == "hip" else None

    def paused():
        return bool(getattr(getattr(svc, "engine", None), "unloaded", False))

    for _, reader in getattr(tel, "gpus", ()):
        base_ok = getattr(reader, "ok", None)
        if base_ok is not None and not getattr(reader, "_laminae_idle", False):
            reader.ok = lambda base_ok=base_ok: not paused() and base_ok()
            reader._laminae_idle = True
