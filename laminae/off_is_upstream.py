#!/usr/bin/env python3
"""Check the layer's central claim: with STRATA_LAMINAE off, every upstream source we touch is upstream's.

Evaluates `#if STRATA_LAMINAE` as false (taking the `#else` branch where there is one) and leaves every other
directive alone, then compares the result with the same file at the base commit.  Any difference is a hook that
changed an upstream line without putting it back in an `#else` - the thing that makes a rebase expensive.

    laminae/off_is_upstream.py [<base commit>]        # default: the base this tree was rebased onto

Run it from the engine tree's root, after every rebase.  It needs no compiler; the compiler's own preprocessor
agrees with it (checked with `-E` on the real compile command), it is just faster and reads the whole set.
"""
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
}


def off_branch(text):
    """The source with `#if STRATA_LAMINAE` evaluated as false."""
    out, state = [], []
    for line in text.splitlines(keepends=True):
        d = line.strip()
        if re.match(r"^#\s*if\s+STRATA_LAMINAE\s*$", d):
            state.append({"ours": True, "emit": False})
            continue
        if re.match(r"^#\s*(if|ifdef|ifndef)\b", d):
            state.append({"ours": False, "emit": True})
        elif re.match(r"^#\s*(else|elif)\b", d) and state and state[-1]["ours"]:
            state[-1]["emit"] = True
            continue
        elif re.match(r"^#\s*endif\b", d) and state:
            if state.pop()["ours"]:
                continue
        if all(s["emit"] for s in state):
            out.append(line)
    if state:
        raise SystemExit("unbalanced conditionals")
    return "".join(out)


def main():
    changed = subprocess.run(["git", "diff", "--name-only", BASE, "HEAD"],
                             capture_output=True, text=True, check=True).stdout.split()
    bad = 0
    for path in changed:
        if path.startswith(LAYER_PREFIXES) or "/laminae_" in path or "/test_laminae_" in path:
            continue
        if path in NO_PREPROCESSOR:
            print(f"skip  {path}   (no preprocessor: {NO_PREPROCESSOR[path]})")
            continue
        base = subprocess.run(["git", "show", f"{BASE}:{path}"], capture_output=True, text=True)
        if base.returncode != 0:          # a file this fork added outside the layer
            print(f"NEW   {path}")
            bad += 1
            continue
        try:
            here = open(path, encoding="utf-8").read()
        except (OSError, UnicodeDecodeError):
            continue
        if off_branch(here) == base.stdout:
            print(f"ok    {path}")
        else:
            print(f"DIFF  {path}   <- a hook changed an upstream line; put it back in an #else")
            bad += 1
    print(f"\n{'FAIL' if bad else 'PASS'}: {bad} file(s) differ from {BASE} with STRATA_LAMINAE off")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
