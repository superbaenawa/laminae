#!/usr/bin/env python3
# Copyright (C) 2026 BaeNAWA
# SPDX-License-Identifier: GPL-3.0-or-later
"""Find code the Laminae layer carries over line for line from somewhere else.

The layer's rule (ticket 64): nothing in it is transcribed from upstream, from C5 or from a
third-party pull request - where bits must match, only the order of the arithmetic is kept and the text is ours.
This scans every line the layer adds on top of its upstream base (new files and the hooks inside upstream files)
and reports, per file and per source, how many of those lines appear verbatim in that source and the longest
stretch of consecutive ones.  Any hit makes the exit status 1.

    python3 laminae/copy_scan.py                                     # base from laminae/README.md, upstream only
    python3 laminae/copy_scan.py --source c5=/path/to/Strata-rdna3 --source pr6085=ff583f0bd
    python3 laminae/copy_scan.py --show iq_rows.cpp                  # print the matching lines of one file

A source is a directory (read as it is on disk) or a git revision of this repository.  Lines the upstream base
also has are charged to upstream only, so a C5 or PR count is what that source added, not the upstream code it
was built on.

What a "line" is: stripped of indentation, comments (// in C-family files, # in Python/CMake/env) and runs of
blanks; at least MIN_LEN characters; and not a bare structural line (preprocessor guards and #include, braces,
`namespace x {`, `return;`, Python imports, ...), which every file shares and which say nothing about copying.
Data that a tool generated on this machine is not code and is listed in DATA_FILES with the reason.
"""
import argparse
import os
import re
import subprocess
import sys

MIN_LEN = 20
SCAN_DIRS = ("engine", "terminal", "laminae")
CODE_EXT = (".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".hip", ".inc", ".py", ".cmake", ".txt", ".env")
HASH_COMMENT_EXT = (".py", ".cmake", ".txt", ".env")
# Generated data: the rows are what the tuner measured on this card, so identical rows are the same measurement,
# not a copy (all 32 rows retuned here, ticket 65).
DATA_FILES = {"laminae/gfx1100-hipblaslt-100200-laminae.txt"}
STRUCTURAL = re.compile(
    r"#\s*(include|if|ifdef|ifndef|elif|else|endif|define|undef|pragma)\b.*"
    r"|[{}()\[\];,:\s]*"
    r"|(namespace\s+[\w:]*\s*\{|\}\s*//.*|\}\s*else\s*\{|else\s*\{|return\s*\w*\s*;|break\s*;|continue\s*;)"
    r"|(import\s.+|from\s+\S+\s+import\s.+|pass|else:|try:|finally:)"
)


def run_git(*args):
    out = subprocess.run(("git",) + args, capture_output=True, text=True, errors="replace")
    if out.returncode != 0:
        sys.exit(f"copy_scan: git {' '.join(args)}: {out.stderr.strip()}")
    return out.stdout


def canon(raw, path):
    """The comparable form of one source line, or '' when it does not count."""
    text = raw.strip()
    if path.endswith(HASH_COMMENT_EXT):
        if text.startswith("#"):
            return ""
        text = re.sub(r"\s#\s.*$", "", text)
    else:
        if text.startswith(("//", "/*", "*")):
            return ""
        text = re.sub(r"\s//.*$", "", text)
    text = " ".join(text.split())
    if len(text) < MIN_LEN or STRUCTURAL.fullmatch(text):
        return ""
    return text


def lines_of_tree(spec):
    """Canonical lines of every code file in a directory or at a git revision."""
    found = set()
    if os.path.isdir(spec):
        for root, dirs, files in os.walk(spec):
            dirs[:] = [d for d in dirs if d != ".git" and not d.startswith("build")]
            for name in files:
                if name.endswith(CODE_EXT):
                    path = os.path.join(root, name)
                    with open(path, errors="replace") as fh:
                        found.update(filter(None, (canon(l, name) for l in fh)))
        return found
    names = [n for n in run_git("ls-tree", "-r", "--name-only", spec).splitlines() if n.endswith(CODE_EXT)]
    for name in names:
        found.update(filter(None, (canon(l, name) for l in run_git("show", f"{spec}:{name}").splitlines())))
    return found


def added_lines(base, head):
    """{path: [line, ...]} for every line head adds over base under SCAN_DIRS (renames off: a move is an add)."""
    per_file, path = {}, None
    for row in run_git("diff", "--no-renames", "-U0", base, head, "--", *SCAN_DIRS).splitlines():
        if row.startswith("+++ "):
            path = None if row == "+++ /dev/null" else row[6:]
        elif row.startswith("+") and path and path.endswith(CODE_EXT) and path not in DATA_FILES:
            per_file.setdefault(path, []).append(row[1:])
    return per_file


def base_from_readme():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "README.md")) as fh:
        hit = re.search(r"Base: `Niko1221/Strata` `([0-9a-f]{7,40})`", fh.read())
    if not hit:
        sys.exit("copy_scan: no 'Base: `Niko1221/Strata` `<hash>`' line in laminae/README.md; pass --base")
    return hit.group(1)


def main():
    ap = argparse.ArgumentParser(prog="copy_scan", description=__doc__.partition("\n")[0])
    ap.add_argument("--base", help="upstream base commit (default: the one laminae/README.md names)")
    ap.add_argument("--head", default="HEAD")
    ap.add_argument("--source", action="append", default=[], metavar="NAME=DIR|REV",
                    help="another origin to check against (C5 tree, a PR head); repeatable")
    ap.add_argument("--show", metavar="SUBSTR", help="print the matching lines of files whose path contains this")
    opt = ap.parse_args()
    base = opt.base or base_from_readme()

    upstream = lines_of_tree(base)
    sources = [("upstream", upstream)]
    for item in opt.source:
        name, _, spec = item.partition("=")
        if not spec:
            sys.exit(f"copy_scan: --source wants NAME=DIR|REV, got {item!r}")
        sources.append((name, lines_of_tree(spec) - upstream))

    added = added_lines(base, opt.head)
    print(f"copy_scan: {opt.head} over {base}, {len(added)} files, sources: {', '.join(n for n, _ in sources)}")
    dirty = 0
    for path in sorted(added):
        canon_lines = [c for c in (canon(l, path) for l in added[path]) if c]
        cells = []
        for name, known in sources:
            hits, run, longest = 0, 0, 0
            for c in canon_lines:
                run = run + 1 if c in known else 0
                hits += c in known
                longest = max(longest, run)
            if hits:
                cells.append(f"{name} {hits} (run {longest})")
        if cells:
            dirty += 1
            print(f"  {path}: {len(canon_lines)} lines; " + "; ".join(cells))
            if opt.show and opt.show in path:
                for c in canon_lines:
                    owners = [n for n, known in sources if c in known]
                    if owners:
                        print(f"      [{','.join(owners)}] {c}")
    print(f"copy_scan: {dirty} file(s) with copied lines" if dirty else "copy_scan: clean")
    return 1 if dirty else 0


if "__main__" == __name__:  # run as a script: the exit status is the verdict
    sys.exit(main())
