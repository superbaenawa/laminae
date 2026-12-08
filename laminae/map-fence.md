# VMM map fence (patch 13, `STRATA_MAP_FENCE`)

Notes behind `engine/src/laminae/map_fence.cpp`. The code comments keep only the ordering rule; the mechanism's
sources, the measurements and the history are here. "#N" is a ticket in my private tracker.

## The failure

With `--kv-grow`, a start sometimes fails while the elastic K/V pools come up. The shader that fills a freshly
granted 2 MiB chunk takes a GPU page fault (`[gfxhub] page fault ... UTCL2 client TCP, PERMISSION_FAULTS 0x5,
MAPPING_ERROR 0x0, RW 0x1`), and everything after it fails with the sticky `hipErrorIllegalAddress`. On the
production argv it is the 11th of 12 pools, the V-scale array (grant upstream 109 of 120 in start order); the error only
surfaces at the 12th reservation because the tail of the pool setup drops two return codes.

## Mechanism (ticket 92)

Kernel citations are against Ubuntu's `resolute` kernel tree, tag `Ubuntu-7.0.0-44.44` (the kernel the failures
were measured on). ROCr and thunk citations are against `ROCm/rocm-systems`, tag `therock-7.10`, under `projects/rocr-runtime/`.

1. `hipMemMap` writes no page tables. `hipMemSetAccess` does, through libdrm's `amdgpu_bo_va_op` - amdgpu's GEM_VA
   ioctl, not KFD's (ROCr `KfdDriver::Map`, `runtime/hsa-runtime/core/driver/kfd/amd_kfd_driver.cpp:454-468`). With resizable BAR the entries are
   written by the CPU before the ioctl returns.
2. If the 2 MiB range already had a 4 KiB page table under it (left by an earlier, smaller mapping of the same VA),
   writing the 2 MiB entry over it frees that table and marks the update as needing a TLB flush
   (`drivers/gpu/drm/amd/amdgpu/amdgpu_vm_pt.c:926-937`). The CPU commit then advances the VM's TLB sequence
   (`amdgpu_vm_cpu.c:115-116`).
3. On a compute VM (`need_tlb_fence`, `amdgpu_vm.c:2759`) that flush becomes a TLB fence whose work item does the
   invalidate later (`amdgpu_vm.c:1242-1243`, `:1089-1095`; `amdgpu_vm_tlb_fence.c:104-108`). The ioctl returns
   without waiting for it. The driver itself holds the freed tables back until that fence signals, i.e. it expects
   the GPU may still walk the old tables until then (`amdgpu_vm.c:1092-1094`).
4. GEM_VA hands that fence to user space only through a VM timeline syncobj (`amdgpu_gem.c:820-833`); the libdrm
   call ROCr uses has no such argument, so nothing above the driver can wait for it.
5. So the fill shader can start before the invalidate and use a stale directory entry for the new chunk.

Why the fence closes it: `hipHostMalloc` (and `hipMalloc` above ROCr's 2 MiB block) maps through KFD's
`kfd_ioctl_map_memory_to_gpu`, which flushes the process's TLB synchronously before returning
(`drivers/gpu/drm/amd/amdkfd/kfd_chardev.c:1358-1364`, `amdgpu_vm.c:1705-1735`). That flush is skipped only when
the TLB sequence has not moved since KFD's last flush (`amdgpu_vm.c:1721`); step 2 moved it, so it runs. The fence
therefore orders an invalidate between the grant and the fill. It does not rely on how long it takes.

## Evidence

ftrace, 20 starts of the 0.2.28 engine with `STRATA_MAP_FENCE=0`, production argv, ASLR off (ticket 92):

| What | Result |
|---|---|
| Grant upstream 109 followed by a TLB fence creation on the same thread | 19/20 |
| 4 KiB page-table updates over upstream 109's 2 MiB before the grant | 19/20 (93-123 updates) |
| Grants that created a TLB fence (of 120) | 7 in 17 starts, 6 in 1, 8 in the start below |
| Fence creation to end of the invalidate work item | 88-99 us (13 starts), 361-389 us (6 starts) |
| Start outcome | 20 pass, 0 fail (no trace of a failing start) |

The 20th start had the whole pool block placed 64 MiB away. There upstream 109 had no earlier 4 KiB history and no TLB
fence, and the fences moved to other grants: the fence follows the VA's history, not the pool position.

Which fenced grant faults: the observed rule is "a single-chunk grant whose immediately preceding fill walked the
same 64 B line of the page directory". In the usual layout it picks upstream 109 only. In the moved layout it picks ticket 69,
at VA `0x7ffc77e00000`, which is the address of three faults ticket 55 saw and set aside as "not a K/V chunk" (that
those three starts had the moved layout is inferred from the address alone).

Failure rates (ticket 55, one card, alternated arms, 150 starts each):

| Arm | Failed starts |
|---|---|
| No fence | 19/150, 14/150 |
| Fence (host allocation) | 0/150 (one-sided 95% upper bound 2.0%) |
| Spin 250 us after the grant, no driver call | 2/150 |

Spin sweep, same series: 0 us 11.0%, 25 us 10.7%, 100 us 14.0%, 250 us 1.3%; `hipDeviceSynchronize` (3-8 us,
no invalidate) 6.0%, not separated from no fence. A queued invalidate that a long enough wait outlasts is the
reading that fits a driver-free wait helping at all; the sweep's knee (100-250 us) is not matched number for
number by the traced work-item times above (traced under ftrace, on other starts).

Later, production argv on 0.2.28, draft run (reference only, no preregistered definition): no fence 8/150 (5.3%),
fence 0/150 (ticket 92).

## What is still a hypothesis

- That the GPU's L2 caches page-directory entries per 64 B line, neighbours included, so that the preceding fill
  leaves the stale entry for the next chunk in cache. It explains why only one of the fenced grants faults, but no
  public source or document confirms it.
- Why a stale entry is used in only a fraction of the starts where upstream 109 is fenced.
- The link "fenced upstream 109 grant, then fault" was not seen in one run: the 20 traced starts all passed.
- Why a 100 us spin did not help when the traced invalidate often took 88-99 us.

## Earlier reading (ticket 55), now superseded

ticket 55 read the same code path as "a fresh map asks for no flush at all, and nothing else invalidates", and kept the
fence as the superset of the spin without knowing why the spin worked. Both premises were wrong for this kernel:
a fresh map does ask for a flush when it replaces a 4 KiB table, and the flush is queued, not absent. ticket 55 also
weighed the VM's evicting flag; it was not reread for 7.0.0-44.

## Why host memory first

- ROCr does not suballocate pinned host memory, so every 64 KiB `hipHostMalloc` reaches KFD. Device memory is
  suballocated from 2 MiB blocks; only a larger allocation reaches the kernel, and a recycled block would make a
  fence a silent no-op.
- A device allocation adds VRAM pressure about 45 times per start, and on a grow the card is full on purpose (the
  expert cache sizes itself to it), so that is where a device allocation fails. The device path is the fallback.
- A fence that is served without the kernel orders nothing. The first fence logs its path and time
  (`the VMM map fence is on (host, N us)`); a later one more than 4 times quicker logs once that it reached no
  driver.

## Where and cost

`VmmRange::commit_run`, after a successful grant and before the fill; both users of a `VmmRange` (the elastic K/V
pools and the expert cache) pass through it. One fence per run of newly mapped chunks: about 45 per start, one
per array that gains chunks on a grow. It allocates and frees and writes nothing any kernel reads.

## Alternatives that do not work from the layer

- Re-allowing an already mapped host buffer to trigger only the KFD flush: the thunk skips nodes that are already
  mapped and makes no ioctl (`libhsakmt/src/fmm.c:4447-4462`).
- Waiting for the GEM_VA TLB fence through a syncobj: needs a change in ROCr, not in the engine.

## Limits

- Kernel reading is for Ubuntu 7.0.0-44; mainline was compared for `amdgpu_vm.c` only (same structure).
- Cards without resizable BAR (SDMA page-table updates) were not examined; the ordering argument may differ.
- Only gfx1100 with the production argv was traced.
