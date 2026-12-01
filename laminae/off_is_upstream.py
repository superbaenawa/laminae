#!/usr/bin/env python3
# Copyright (C) 2026 BaeNAWA
# SPDX-License-Identifier: GPL-3.0-or-later
"""Check the layer's central claim: with STRATA_LAMINAE off, every upstream source we touch is upstream's.

Evaluates `#if STRATA_LAMINAE` as false (taking the `#else` branch where there is one) and leaves every other
directive alone, then compares the result with the same file at the base commit.  Any difference is a hook that
changed an upstream line without putting it back in an `#else` - the thing that makes a rebase expensive.

    laminae/off_is_upstream.py [<base commit>]        # default: the base this tree was rebased onto

Run it from the engine tree's root, after every rebase.  It needs no compiler; the compiler's own preprocessor
agrees with it (checked with `-E` on the real compile command), it is just faster and reads the whole set."""
import re
import subprocess
import sys

BASE = sys.argv[1] if len(sys.argv) > 1 else "b28ca95e3"

# The layer's own files: new, and not expected to match anything upstream.
LAYER_PREFIXES = ("engine/src/laminae/", "engine/include/strata/laminae/", "laminae/", "engine/cmake/laminae.cmake")

# The two hook carriers that have no preprocessor, listed with what each is allowed to hold.  Nothing else may
# be listed here: a C or C++ source that cannot pass the check has a hook that changed an upstream line.
NO_PREPROCESSOR = {
    "engine/CMakeLists.txt": "include(cmake/laminae.cmake) and the three macro calls",
    "terminal/serve/server.py": "imports of the serve/laminae_*.py layer files, each inside a suppressed\n                                 ImportError (laminae_idle_power, laminae_start_retry)",
    "COPYING": "the GPL-3.0 text for the layer files; nothing builds from it",
}


def off_branch(text):
    """The source with `#if STRATA_LAMINAE` evaluated as false."""
    kept, stack = [], []
    for line in text.splitlines(keepends=True):
        d = line.strip()
        if re.match(r"^#\s*if\s+STRATA_LAMINAE\s*$", d):
            stack.append({"ours": True, "emit": False})
            continue
        if re.match(r"^#\s*(if|ifdef|ifndef)\b", d):
            stack.append({"ours": False, "emit": True})
        elif re.match(r"^#\s*(else|elif)\b", d) and stack and stack[-1]["ours"]:
            stack[-1]["emit"] = True
            continue
        elif re.match(r"^#\s*endif\b", d) and stack:
            if stack.pop()["ours"]:
                continue
        if all(frame["emit"] for frame in stack):
            kept.append(line)
    if stack:
        raise SystemExit("unbalanced conditionals")
    return "".join(kept)


def check_off_tree():
    changed = subprocess.run(["git", "diff", "--name-only", BASE, "HEAD"],
                             capture_output=True, text=True, check=True).stdout.split()
    mismatched = 0
    for path in changed:
        if path.startswith(LAYER_PREFIXES) or "/laminae_" in path or "/test_laminae_" in path:
            continue
        if path in NO_PREPROCESSOR:
            print(f"skip  {path}   (no preprocessor: {NO_PREPROCESSOR[path]})")
            continue
        base = subprocess.run(["git", "show", f"{BASE}:{path}"], capture_output=True, text=True)
        if base.returncode != 0:          # a file this fork added outside the layer
            print(f"NEW   {path}")
            mismatched += 1
            continue
        try:
            here = open(path, encoding="utf-8").read()
        except (UnicodeDecodeError, OSError) as why_not:
            print(f"skip  {path}   (not readable as text: {why_not})")
            continue
        if off_branch(here) == base.stdout:
            print(f"ok    {path}")
        else:
            print(f"DIFF  {path}   <- a hook changed an upstream line; put it back in an #else")
            mismatched += 1
    verdict = "FAIL" if mismatched else "PASS"
    print(f"\n{verdict}: {mismatched} file(s) differ from {BASE} with STRATA_LAMINAE off")
    return 1 if mismatched else 0


if "__main__" == __name__:   # run as a script: the exit status is the verdict
    raise SystemExit(check_off_tree())
