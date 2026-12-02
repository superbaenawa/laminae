#!/bin/sh
# Copyright (C) 2026 BaeNAWA
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Optional drafter: switches an installed Laminae (install.sh) to the san-digital DFlash2 pack, or back to upstream's.
# The pack is not redistributed: this downloads the pinned revision from Hugging Face, checks it, and converts it with
# the upstream control's own tools/dflash2_pack.py.  License: Qwen Community License 1.0 (with Apache-2.0 parts); read
# its sections 1 and 2 before any commercial use (see README, "Drafter").
#
#   sh s5.sh on [--from DIR]    DIR = a folder that already holds model.safetensors + config.json of that revision
#   sh s5.sh off                back to upstream's (incoai) pack
# Restart the service afterwards: systemctl --user restart laminae.service
# Run it again after install.sh (a reinstall writes the default drafter back).
set -eu

REPO=san-digital/Qwen3.8-Flash-Next-DFlash2
REV=f2e039a694c85db59c1403c1e2c6d3ad8e98e437
SUM_MODEL=a75fee73e46545c71e40808d3de14f8b45d4237763e768aaf4aa78db914f433c
SUM_CONFIG=74b388fb752a0b55515b8cc1d47fdf8211e686a38da1086e6b9b0679eeb460e7
SUM_PACK=dc39f76a5a0bda812e590d66523d6ce4c6ad68c79a524db0dd929cd9b6a4397b

SHARE=${XDG_DATA_HOME:-$HOME/.local/share}
STATE=${XDG_STATE_HOME:-$HOME/.local/state}
DEST=$SHARE/laminae
CONF=$STATE/laminae/config.json
PY=$DEST/control/python/bin/python3
PACK=$DEST/data/sd.q4_0-selq4.pack

fail() { echo "laminae s5: $*" >&2; exit 1; }
[ -f "$CONF" ] && [ -x "$PY" ] || fail "no Laminae install ($CONF, $PY): run install.sh first"
MODE=${1:-}; [ $# -gt 0 ] && shift
SRC=
while [ $# -gt 0 ]; do
  case $1 in
    --from) SRC=$2; shift ;;
    *) fail "unknown option: $1" ;;
  esac
  shift
done

# Sets --draft-model in both args and user_args (control lets user_args win); with no path, upstream's pack next to
# the model pack (<data>/packs/iq3_s -> <data>/dflash2/...).
set_drafter() {
  "$PY" -I - "$CONF" "${1:-}" <<'PY'
import json, os, sys
from pathlib import Path
conf, path = sys.argv[1], sys.argv[2]
c = json.loads(Path(conf).read_text(encoding="utf-8"))
if not path:
    a = c["args"]
    path = str(Path(a[a.index("--pack") + 1]).parents[1] / "dflash2" / "qwen3.8-flash-next-dflash2.q4_0-selq4.pack")
for key in ("args", "user_args"):
    a = c.setdefault(key, [])
    if "--draft-model" in a:
        a[a.index("--draft-model") + 1] = path
    else:
        a += ["--draft-model", path]
tmp = conf + ".new"
fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
with os.fdopen(fd, "w", encoding="utf-8") as f:
    f.write(json.dumps(c, indent=1) + "\n")
os.replace(tmp, conf)
print(f"drafter: {path}")
PY
}

case $MODE in
  off) set_drafter "" ;;
  on)
    if ! { [ -f "$PACK" ] && echo "$SUM_PACK  $PACK" | sha256sum -c --quiet 2>/dev/null; }; then
      mkdir -p "$DEST/data"; WORK=$(mktemp -d "$DEST/data/.s5.XXXXXX"); trap 'rm -rf "$WORK"' EXIT
      if [ -n "$SRC" ]; then
        ln -s "$(CDPATH= cd -- "$SRC" && pwd -P)/model.safetensors" "$WORK/model.safetensors"
        ln -s "$(CDPATH= cd -- "$SRC" && pwd -P)/config.json" "$WORK/config.json"
      else
        for f in config.json model.safetensors; do
          echo "downloading $REPO@$REV $f"
          curl -fL --retry 3 -o "$WORK/$f" "https://huggingface.co/$REPO/resolve/$REV/$f" || fail "download of $f failed"
        done
      fi
      printf '%s  %s\n%s  %s\n' "$SUM_MODEL" "$WORK/model.safetensors" "$SUM_CONFIG" "$WORK/config.json" |
        sha256sum -c --quiet || fail "model.safetensors / config.json do not match the pinned revision"
      TOOL=$DEST/control/tools/dflash2_pack.py
      [ -f "$TOOL" ] || fail "$TOOL not found"
      "$PY" -I "$TOOL" "$WORK/model.safetensors" "$WORK/config.json" "$WORK/sd.q4_0.pack" --q4_0
      "$PY" -I "$TOOL" --convert-selector "$WORK/sd.q4_0.pack" "$WORK/sd.q4_0-selq4.pack"
      echo "$SUM_PACK  $WORK/sd.q4_0-selq4.pack" | sha256sum -c --quiet || fail "converted pack has an unexpected sha256"
      mv "$WORK/sd.q4_0-selq4.pack" "$PACK"
    fi
    set_drafter "$PACK" ;;
  *) fail "usage: sh s5.sh on [--from DIR] | off" ;;
esac
echo "Restart to use it: systemctl --user restart laminae.service"
