#!/bin/sh
# Copyright (C) 2026 BaeNAWA
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Laminae installer (Linux, gfx1100).  Run from the unpacked release folder.
#
# Needs an upstream Strata Terminal install that has already run the IQ3_S model once (`strata launch`), so the model,
# pack, drafter and MTP files are on disk, plus the upstream engine and control of the version below.  It reads that
# run config for the file paths, copies the Laminae engine and the upstream control (with the Laminae serve files) into
# its own folders, writes its own config and a systemd user service.  Nothing of the upstream install is changed.
#
#   sh install.sh [--from NAME] [--port N] [--dry-run]     install (NAME = run config under ~/.local/state/strata/launch)
#   sh install.sh --uninstall                               stop the service, delete the Laminae folders
set -eu

UP_VERSION=0.1.69                                  # upstream engine + control this release is built against
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
SHARE=${XDG_DATA_HOME:-$HOME/.local/share}
STATE=${XDG_STATE_HOME:-$HOME/.local/state}
COMPONENTS=$SHARE/strata/components
DEST=$SHARE/laminae
CONF_DIR=$STATE/laminae
UNIT=${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/laminae.service

FROM= PORT=8080 DRY=0 UNINSTALL=0
while [ $# -gt 0 ]; do
  case $1 in
    --from) FROM=$2; shift ;;
    --port) PORT=$2; shift ;;
    --dry-run) DRY=1 ;;
    --uninstall) UNINSTALL=1 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

if [ $UNINSTALL = 1 ]; then
  systemctl --user disable --now laminae.service 2>/dev/null || true
  rm -f "$UNIT"; systemctl --user daemon-reload 2>/dev/null || true
  rm -rf "$DEST"
  echo "Removed $DEST and the service. Kept $CONF_DIR (config, log, API key); delete it by hand if you want."
  exit 0
fi

fail() { echo "laminae install: $*" >&2; exit 1; }
( cd "$HERE" && sha256sum -c --quiet SHA256SUMS ) || fail "files of this folder do not match SHA256SUMS"
ENGINE=$(ls -d "$COMPONENTS/engine/$UP_VERSION-linux-x86_64-hip-"* 2>/dev/null | grep -v -- -local | head -1) ||
  true
[ -n "$ENGINE" ] && [ -f "$ENGINE/libhipblaslt.so.1" ] ||
  fail "no upstream HIP engine $UP_VERSION in $COMPONENTS/engine (its ROCm libraries are used). Install it with upstream Strata."
CONTROL=$COMPONENTS/control/$UP_VERSION
[ -x "$CONTROL/python/bin/python3" ] || fail "no upstream control $UP_VERSION in $COMPONENTS/control"
PY=$CONTROL/python/bin/python3

# The run config the upstream launch wrote for the IQ3_S model (its paths are reused as they are).
LAUNCH=$STATE/strata/launch
if [ -z "$FROM" ]; then
  FROM=$(grep -l -- '/packs/iq3_s"' "$LAUNCH"/*.json 2>/dev/null | head -1 || true)
  [ -n "$FROM" ] || fail "no upstream run config for IQ3_S in $LAUNCH: run \`strata launch\` with the IQ3_S model once, or give --from"
else
  case $FROM in /*) ;; *) FROM=$LAUNCH/${FROM%.json}.json ;; esac
fi
[ -f "$FROM" ] || fail "$FROM not found"

CFG=$("$PY" -I - "$FROM" "$HERE" "$DEST" "$CONF_DIR" "$ENGINE" "$CONTROL" "$PORT" <<'PY'
import json, secrets, sys
from pathlib import Path
src, here, dest, conf_dir, engine, control, port = sys.argv[1:]
up = json.loads(Path(src).read_text(encoding="utf-8"))
a = [str(x) for x in up.get("args") or []]
def val(flag):
    if flag not in a or a.index(flag) + 1 >= len(a):
        sys.exit(f"laminae install: {src} has no {flag}")
    return a[a.index(flag) + 1]
pack, native, ple = val("--pack"), val("--native"), val("--ple-gguf")
data = Path(pack).parents[1]
draft = data / "dflash2" / "qwen3.8-flash-next-dflash2.q4_0-selq4.pack"
vocab = data / "mtp" / "rt" / "draft_vocab.bin"
for f in (Path(native), Path(ple), draft, vocab):
    if not f.is_file():
        sys.exit(f"laminae install: missing {f} (let upstream `strata launch` / `strata drafting fetch` download it)")
env = {}
for line in Path(here, "laminae.env").read_text(encoding="utf-8").splitlines():
    line = line.strip()
    if line and not line.startswith("#"):
        k, v = line.split("=", 1)
        env[k] = v
env["STRATA_HIPBLASLT_TUNING"] = f"{dest}/data/gfx1100-hipblaslt-100200-laminae.txt"
old = Path(conf_dir, "config.json")
key = json.loads(old.read_text(encoding="utf-8")).get("api_key") if old.is_file() else None
cfg = {
    "exe": f"{dest}/bin/strata",
    "args": ["--pack", pack, "--native", native, "--ple-gguf", ple,
             "--expert-profile", f"{dest}/control/data/expert-profile.bin",
             "--expert-cache", "auto", "--prefill", "auto", "--max-context", "262144", "--kv", "int8",
             "--kv-resident", "0", "--pcie-frac", "0", "--ple-io", "direct", "--adapt-every", "1",
             "--draft", "dflash2", "--draft-model", str(draft), "--draft-fallback", "none",
             "--mtp-draft-vocab", str(vocab), "--spec", "6", "--kv-grow", "--adapt-async", "1"],
    "user_args": ["--draft-conf", "0.5", "--conversation-cache-mib", "2048", "--expert-cache", "7000",
                  "--draft-model", str(draft), "--adapt-swaps", "192", "--adapt-decay", "0.92"],
    "cwd": f"{dest}/control",
    "tokenizer": up.get("tokenizer") or f"{pack}/tokenizer",
    "model_name": up.get("model_name") or "qwen3.8-flash-next-iq3_s",
    "log": f"{conf_dir}/engine.log",
    "lib_dirs": [engine],
    "backend": "hip", "gpu": up.get("gpu", 0), "gpus_asked": True,
    "host": "127.0.0.1", "port": int(port), "open_browser": False, "idle_unload_s": 600,
    "api_key": key or "sk-laminae-" + secrets.token_urlsafe(24),
    "env": env,
}
print(json.dumps(cfg, indent=1))
PY
)

if [ $DRY = 1 ]; then
  echo "$CFG"; echo "(dry run: nothing written; upstream run config $FROM, engine $ENGINE)" >&2; exit 0
fi

systemctl --user stop laminae.service 2>/dev/null || true
rm -rf "$DEST.new"; mkdir -p "$DEST.new/bin" "$DEST.new/data"
cp -a "$CONTROL" "$DEST.new/control"
cp "$HERE"/control/serve/*.py "$DEST.new/control/serve/"
cp "$HERE/bin/strata" "$HERE/bin/BUILD.json" "$DEST.new/bin/"
cp "$HERE/gfx1100-hipblaslt-100200-laminae.txt" "$DEST.new/data/"
rm -rf "$DEST"; mv "$DEST.new" "$DEST"
mkdir -p "$CONF_DIR" "$(dirname "$UNIT")"
[ -f "$CONF_DIR/config.json" ] && cp "$CONF_DIR/config.json" "$CONF_DIR/config.json.bak"
umask 077; printf '%s\n' "$CFG" > "$CONF_DIR/config.json"; umask 022
cat > "$UNIT" <<EOF
[Unit]
Description=Laminae server (Strata-based, gfx1100) on :$PORT

[Service]
Type=simple
WorkingDirectory=$DEST/control
ExecStart=$DEST/control/python/bin/python3 serve/server.py --engine strata --config $CONF_DIR/config.json --host 127.0.0.1 --port $PORT
Restart=on-failure
RestartSec=20
TimeoutStopSec=60

[Install]
WantedBy=default.target
EOF
systemctl --user daemon-reload
echo "Installed: engine $DEST/bin/strata, control $DEST/control, config $CONF_DIR/config.json"
echo "Start:     systemctl --user enable --now laminae.service   (stop upstream Strata first if it uses port $PORT)"
echo "API key:   in $CONF_DIR/config.json (\"api_key\"); endpoint http://127.0.0.1:$PORT"
echo "Remove:    sh $HERE/install.sh --uninstall"
