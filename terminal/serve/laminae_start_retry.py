# Copyright (C) 2026 BaeNAWA
# SPDX-License-Identifier: GPL-3.0-or-later
"""Laminae: start a card's engine again when the elastic K/V pools failed to come up.

Setting up the elastic K/V maps its pools a chunk at a time and clears each new chunk with a shader.  The grant
that makes a chunk writable is queued, not applied, when the driver call returns, so the clearing shader can
reach a page whose table entry is not written yet: the start dies with a page fault, and every call after it
returns the same sticky error.  It is a race - the next start of the same engine almost always comes up - but
the launcher reads the failure as "this engine cannot run" and starts the fallback one instead, which then
serves at a third less decode for as long as it lives.

This is the launcher's own retry (STRATA_START_RETRIES, same arguments, 2/4/8 s), which the engine already has
for the GPU runtime's start failures; the elastic K/V fault just does not match what it looks for.  The engine
writes its reason, so `transient_start_failure` never sees the "it exited without a line" shape either.

WHAT THE LINES LOOK LIKE.  The pools are set up late: a start that reaches them has already written a dozen
lines about the pack, the weights and the profile, and those lines say nothing about this failure.  So the
shape to look for is a *tail*, not a whole log - from the first line of the failure to the last line the engine
wrote, nothing but this failure.  Two things have to hold, and the second one is what keeps a real fault out:

  * the elastic K/V said it could not set its pools up, and not because a card is full - a full card is a
    standing condition, and the start without a drafter is the right answer to it; and
  * from that failure on, every line the engine wrote belongs to it.  A start that got past the failure and
    died somewhere else is not this race, whatever the error says.

So an illegal access on its own never counts: without the elastic K/V's own line there is no failure to read.
That is deliberate - a kernel that faults every time would otherwise be started three times over and reported
as a transient one (upstream 2324 is the same mistake).  A setup that fails every time still costs only the
three waits before the fallback start that used to happen at once.

This is a layer file: serve/server.py imports it inside a suppressed ImportError, so deleting it restores the
upstream behaviour exactly."""

# The engine's own lines for this failure.  The setup prints one of SETUP_FAILED, the virtual-memory helper
# prints VMM_FAILED for the call that returned the sticky error (up to 8 of them), and the session gives up
# with SESSION_FAILED.
SETUP_FAILED = ("strata: the elastic K/V could not reserve or map its pools",
                "strata: the elastic K/V could not clear a chunk",
                "strata: the elastic K/V could not map ")
VMM_FAILED = "strata: HIP virtual memory: "
SESSION_FAILED = "strata generate: session_init failed"

# A card with nothing left to give says so in the same lines.  That is not a race: it reads the same on every
# try, and the launcher's own answer to it (start again without a drafter) is the better one.
CARD_FULL = ("the driver has no VRAM left", "out of memory")


def _of_the_failure(line: str) -> bool:
    return line.startswith(SETUP_FAILED) or line.startswith(VMM_FAILED) or line.startswith(SESSION_FAILED)


def elastic_kv_setup_fault(engine_lines) -> bool:
    """True when these are the lines of an elastic K/V setup that lost the race against its own page grants."""
    lines = list(engine_lines)
    opened_at = next((i for i, x in enumerate(lines) if _of_the_failure(x)), None)
    tail = lines[opened_at:] if opened_at is not None else []        # the start's lines from the failure on
    named_by_setup = any(x.startswith(SETUP_FAILED) for x in tail)   # an illegal access alone is not ours
    card_was_full = any(full in x for x in tail for full in CARD_FULL)
    # and it died here rather than further on; an empty tail fails named_by_setup above
    return named_by_setup and not card_was_full and all(_of_the_failure(x) for x in tail)


def start_retry_notice(engine_lines) -> str | None:
    """The one line a retry says about this failure, or None when it is not ours to explain."""
    notice = ("the engine stopped while the elastic K/V was mapping its pools (a page the driver had not "
              "finished granting), which the next start almost always gets past")
    return notice if elastic_kv_setup_fault(engine_lines) else None
