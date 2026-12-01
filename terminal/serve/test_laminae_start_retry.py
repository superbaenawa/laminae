# Copyright (C) 2026 BaeNAWA
# SPDX-License-Identifier: GPL-3.0-or-later
"""serve/test_laminae_start_retry.py: the Laminae layer that lets the launcher start the same engine again when the
elastic K/V lost the race against its own page grants, instead of falling back to the other drafter for the life of
that engine.  No GPU and no engine: transient_start_failure is given the log a failed start leaves behind.

The log a real failure leaves is not three lines.  The pools are set up late, so a start that reaches them has
already written about a dozen lines about the pack, the weights and the profile; PRELUDE below is those lines as
four real failed starts wrote them, with the paths they name replaced by neutral ones (the lines are read by their
leading words, so what the paths say cannot change a verdict).

This is a layer file (serve/laminae_start_retry.py); deleting both restores the upstream behaviour."""
import sys
import tempfile
import unittest
from pathlib import Path

SERVE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SERVE_ROOT))
from serve import server as S  # noqa: E402

STARTED = "[strata] 2026-11-29 01:02:03 engine started: /opt/strata/strata --serve --pack /packs/iq3_s --kv-grow\n"

# The lines before the failure, as a start that reaches the elastic K/V writes them.  None of them says anything
# about this failure, and the point of the test is that none of them may be read as if it did.
PRELUDE = (
    "strata: gfx11 (RDNA3): 16 exact speed switches on by default (STRATA_GFX11_DEFAULTS=0 turns them off; a switch "
    "you set is kept): CVEC_FUSE TOPK_REG_MIN_BLOCKS Q8_PACKED MMVF_ROWS ATTN_LANECELL ATTN_MERGE_V2 EXPERT_V2 EXP\n",
    "strata: gfx11 (RDNA3): 5 matrix-core prompt & MoE switches on by default (STRATA_GFX11_WMMA_DEFAULTS=0 or "
    "STRATA_GFX11_DEFAULTS=0 turns them off; NAME=0 turns one off): PF_DM16 PF_P1A PF_P1A_L2 DFLASH_WMMA HIP_FAST_DEC\n",
    "strata generate: memory guard: limit 60.9 GiB (source: meminfo), current 2.8 GiB, reclaimable cache credited "
    "0.0 GiB; available 58.0 GiB (MemAvailable 58.0 GiB), floor 2560 MiB\n",
    "strata generate: native pack: /packs/iq3_s experts (largest blob 2.66 MB), token embedding IQ4_XS in mapped "
    "host memory (322 MiB, 0.3 s)\n",
    "strata: gfx11 (RDNA3): 8-bit hyper-connection weights are on (quantized at load, decode faster, answers can "
    "differ slightly); STRATA_HC_Q8=0 or STRATA_GFX11_DEFAULTS=0 keeps the bf16 read\n",
    "strata generate: 266 MiB of weights loaded from /packs/iq3_s in 0.2 s (494 canonical tensors skipped: served "
    "natively)\n",
    "strata: STRATA_HC_Q8=1: 0.62 GiB of Q8_0 hyper-connection projections for the verify read\n",
    "strata generate: 496 native projection matrices, 2656.38 MiB of weights, in 1.9 s\n",
    "strata generate: PLE direct read probe: 91636 rows/s (fine)\n",
    "strata generate: the SSD is kept awake while rows are read: one page of the table after 100 ms without a read, "
    "until 60 s after the last request (STRATA_SSD_KEEPALIVE=0 turns it off)\n",
    "strata generate: profile /share/strata/control/data/expert-profile.bin: 24576 ranked pairs, built for 24576 "
    "slots\n",
)

VMM = "strata: HIP virtual memory: hipMemAddressReserve failed: an illegal memory access was encountered\n"
POOLS = "strata: the elastic K/V could not reserve or map its pools\n"
CHUNK = "strata: the elastic K/V could not clear a chunk: an illegal memory access was encountered\n"
SESSION = "strata generate: session_init failed\n"
CARD_FULL = "strata: the elastic K/V could not map 4 chunks (the driver has no VRAM left)\n"


def wrote(*lines):
    """A log file holding one start's lines; returns (path, offset) the way a start records them."""
    handle = tempfile.NamedTemporaryFile("w", suffix=".log", delete=False, encoding="utf-8")
    with handle:
        handle.write("[strata] an earlier start\n")
        offset = handle.tell()
        handle.write("".join(lines))
    return handle.name, offset


def transient(*lines, elapsed=3.0, rc=1):
    path, offset = wrote(*lines)
    try:
        return S.transient_start_failure(path, offset, elapsed, rc)
    finally:                      # the log is a temporary file this helper owns
        Path(path).unlink()


def a_real_start(*failure_lines, elapsed=4.0, rc=1):
    """What the four failures of 2026-11-28 left behind: the start's own lines, then the failure's."""
    return transient(STARTED, *PRELUDE, *failure_lines, elapsed=elapsed, rc=rc)


class ElasticKvStartFault(unittest.TestCase):

    def test_the_fault_is_started_again(self):
        """The shape all four real failures have: a dozen lines of a normal start, then the three of the fault."""
        self.assertTrue(a_real_start(VMM, POOLS, SESSION))

    def test_the_lines_before_the_failure_are_not_read_as_the_failure(self):
        """What the first patch got wrong: it asked every line of the start to be one of the failure's."""
        self.assertTrue(a_real_start(VMM, POOLS, SESSION))
        self.assertTrue(transient(STARTED, VMM, POOLS, SESSION))        # and a start with no lines of its own

    def test_the_sticky_error_may_land_on_any_call(self):
        self.assertTrue(a_real_start(POOLS, SESSION))                   # it showed up inside the setup itself
        self.assertTrue(a_real_start(CHUNK, POOLS, SESSION))
        self.assertTrue(a_real_start(VMM, VMM, VMM, POOLS, SESSION))    # the helper prints up to 8 of them

    def test_a_full_card_is_not_started_again(self):
        """A standing condition, and the launcher's own answer to it (start with no drafter) is the better one."""
        self.assertFalse(a_real_start(CARD_FULL, POOLS, SESSION))
        self.assertFalse(a_real_start("strata: HIP virtual memory: hipMemCreate failed: out of memory\n",
                                      POOLS, SESSION))

    def test_an_illegal_access_on_its_own_is_not_enough(self):
        """What upstream 2324 warns about: a kernel that faults every time must not be started three times as a transient."""
        self.assertFalse(a_real_start("strata: an illegal memory access was encountered\n", SESSION))
        self.assertFalse(a_real_start(VMM, SESSION))                    # no line of the elastic K/V's own

    def test_a_start_that_got_further_is_not_this_race(self):
        """The guard the tail carries: a line after the failure that is not the failure's ends it."""
        self.assertFalse(a_real_start(POOLS, "strata: the expert cache could not be built\n", SESSION))
        self.assertFalse(a_real_start(VMM, POOLS, SESSION, "strata generate: the window could not be sized\n"))

    def test_a_crash_is_not_started_again(self):
        self.assertFalse(a_real_start(VMM, POOLS, SESSION, rc=-11))     # SIGSEGV

    def test_the_time_window_still_holds(self):
        self.assertFalse(a_real_start(VMM, POOLS, SESSION, elapsed=31.0))

    def test_upstream_classifications_are_unchanged(self):
        self.assertTrue(transient(STARTED, "terminate called after throwing an instance of 'hsa_exception'\n"))
        self.assertFalse(transient(STARTED, "strata: the pack could not be read\n"))
        self.assertFalse(a_real_start("strata: the pack could not be read\n"))
        self.assertTrue(transient(STARTED, rc=2))               # it exited without a line of its own


class RetryNotice(unittest.TestCase):

    def test_it_names_the_failure(self):
        from serve.laminae_start_retry import start_retry_notice
        lines = [x.strip() for x in ("".join(PRELUDE) + VMM + POOLS + SESSION).splitlines() if x.strip()]
        line = start_retry_notice(lines)
        self.assertIn("elastic K/V", line)
        self.assertNotIn("wrote anything", line)

    def test_it_says_nothing_about_other_failures(self):
        from serve.laminae_start_retry import start_retry_notice
        self.assertIsNone(start_retry_notice(["strata: the pack could not be read"]))


if "__main__" == __name__:
    unittest.main()
