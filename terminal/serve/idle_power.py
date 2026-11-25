"""Idle power: let an AMD card runtime-suspend while the engine is unloaded (idle_unload_s).

Every read of an amdgpu card's sysfs (gpu_busy_percent, mem_info_vram_*, hwmon) resumes the device, so the
once-a-second /metrics sampler alone keeps an idle card out of runtime suspend.  While the engine is unloaded
nothing on the card is ours to watch: the sampler skips the GPU and /metrics shows no GPU figures until the
next request loads the model again.
"""


def pause_gpu_reads_while_unloaded(svc):
    if getattr(svc, "backend", None) != "hip":
        return
    svc.telemetry.gpu_paused = lambda: bool(getattr(getattr(svc, "engine", None), "unloaded", False))
