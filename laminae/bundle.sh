#!/bin/sh
# Copyright (C) 2026 BaeNAWA
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Makes the Laminae release archive from this tree and an engine build:
#   sh laminae/bundle.sh BUILD_DIR TAG [OUT_DIR]
# BUILD_DIR is a STRATA_PORTABLE=ON, STRATA_LAMINAE=ON HIP build (gfx1100).  Writes
# OUT_DIR/laminae-TAG-linux-x86_64-gfx1100.tar.gz and its .sha256.
set -eu
[ $# -ge 2 ] || { echo "usage: sh laminae/bundle.sh BUILD_DIR TAG [OUT_DIR]" >&2; exit 2; }
TREE=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)
BUILD=$(CDPATH= cd -- "$1" && pwd -P); TAG=$2; OUT=${3:-.}
grep -q '^STRATA_PORTABLE:BOOL=ON' "$BUILD/CMakeCache.txt" || { echo "$BUILD is not a STRATA_PORTABLE build" >&2; exit 1; }
grep -q '^STRATA_LAMINAE:BOOL=ON' "$BUILD/CMakeCache.txt" || { echo "$BUILD is not a STRATA_LAMINAE build" >&2; exit 1; }
grep -qx "CMAKE_HOME_DIRECTORY:INTERNAL=$TREE/engine" "$BUILD/CMakeCache.txt" || { echo "$BUILD was not built from $TREE" >&2; exit 1; }
VERSION=$(sed -n 's/^CMAKE_PROJECT_VERSION:STATIC=//p' "$BUILD/CMakeCache.txt")
NAME=laminae-$TAG-linux-x86_64-gfx1100
WORK=$(mktemp -d); trap 'rm -rf "$WORK"' EXIT
D=$WORK/$NAME; mkdir -p "$D/bin" "$D/control/serve"
cp "$BUILD/strata" "$D/bin/"
COMMIT=$(git -C "$TREE" rev-parse --short=9 HEAD)$(git -C "$TREE" status --porcelain --untracked-files=no | grep -q . && echo -dirty || true)
printf '{\n "version": "%s",\n "source": "laminae %s",\n "backend": "hip",\n "archs": ["gfx1100"],\n "portable": true\n}\n' \
  "$VERSION" "$COMMIT" > "$D/bin/BUILD.json"
for f in server.py laminae_start_retry.py laminae_idle_power.py; do cp "$TREE/terminal/serve/$f" "$D/control/serve/"; done
cp "$TREE/laminae/install.sh" "$TREE/laminae/s5.sh" "$TREE/laminae/laminae.env" "$TREE/laminae/engine-args.txt" \
   "$TREE/laminae/gfx1100-hipblaslt-100200-laminae.txt" "$TREE/LICENSE" "$TREE/COPYING" "$D/"
cp "$TREE/laminae/README.md" "$D/README.md"
( cd "$D" && find . -type f ! -name SHA256SUMS | sed 's|^\./||' | sort | xargs sha256sum > SHA256SUMS )
mkdir -p "$OUT"
tar -C "$WORK" --owner=0 --group=0 --numeric-owner -czf "$OUT/$NAME.tar.gz" "$NAME"
( cd "$OUT" && sha256sum "$NAME.tar.gz" > "$NAME.tar.gz.sha256" )
echo "$OUT/$NAME.tar.gz ($COMMIT)"
