#!/usr/bin/env python3
# Copyright (C) 2026 BaeNAWA
# SPDX-License-Identifier: GPL-3.0-or-later
"""Check the license split: layer files GPL-3.0-or-later, upstream files and hooks MIT as upstream left them.

    python3 laminae/license_scan.py            # base from laminae/README.md
    python3 laminae/license_scan.py --base <upstream commit>

Every file HEAD adds over the base (Markdown, images and COPYING aside) must open, after an optional #! line, with the two header
lines below in its own comment style.  Files the base already has must not gain or lose a Copyright / SPDX
line (a hook stays under the file's MIT terms).  LICENSE (MIT) must equal the base's, and COPYING must be the
GPL version 3 text.  Any problem exits 1.
"""
import argparse
import re
import subprocess

from copy_scan import base_from_readme

HEADER = ("Copyright (C) 2026 BaeNAWA", "SPDX-License-Identifier: GPL-3.0-or-later")
IMAGE_EXT = (".png", ".jpg", ".svg")
SLASH_EXT = (".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".hip", ".inc")
LICENSE_LINE = re.compile(r"^[-+].*\b(Copyright|SPDX-License-Identifier)\b")


def git(*args):
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout


def header_problem(path, text):
    lead = "// " if path.endswith(SLASH_EXT) else "# "
    rows = text.split("\n")
    top = rows[1:3] if rows[0].startswith("#!") else rows[:2]
    want = [lead + h for h in HEADER]
    return None if top == want else f"header is {top!r}, want {want!r}"


def main():
    ap = argparse.ArgumentParser(prog="license_scan", description=__doc__.partition("\n")[0])
    ap.add_argument("--base", help="upstream base commit (default: the one laminae/README.md names)")
    ap.add_argument("--head", default="HEAD")
    opt = ap.parse_args()
    base = opt.base or base_from_readme()
    problems = []

    for row in git("diff", "--no-renames", "--name-status", base, opt.head).splitlines():
        status, path = row.split("\t", 1)
        if status == "A" and not path.endswith((".md",) + IMAGE_EXT) and path != "COPYING":
            why = header_problem(path, git("show", f"{opt.head}:{path}"))
            if why:
                problems.append(f"{path}: {why}")
        elif status == "M":
            for line in git("diff", "-U0", base, opt.head, "--", path).splitlines()[4:]:
                if LICENSE_LINE.match(line):
                    problems.append(f"{path}: upstream file's license line changed: {line}")

    if git("rev-parse", f"{base}:LICENSE") != git("rev-parse", f"{opt.head}:LICENSE"):
        problems.append("LICENSE differs from the base's (it must stay upstream's MIT text)")
    shown = subprocess.run(["git", "show", f"{opt.head}:COPYING"], capture_output=True, text=True)
    copying = shown.stdout.split("\n") if shown.returncode == 0 else []
    if [l.strip() for l in copying[:2]] != ["GNU GENERAL PUBLIC LICENSE", "Version 3, 29 June 2007"]:
        problems.append("COPYING is missing or is not the GPL version 3 text")

    for p in problems:
        print(p)
    print(f"license_scan: {opt.head} over {base}: {'clean' if not problems else f'{len(problems)} problems'}")
    return int(bool(problems))


if "__main__" == __name__:  # script entry: the exit status is the verdict
    verdict = main()
    raise SystemExit(verdict)
