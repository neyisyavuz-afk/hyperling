#!/bin/sh
# HyperLing: one command after `git clone`.  The first run checks this PC, builds maya-ling, downloads Ling-3.2-air
# Maya-L (IQ3_S) and its vision file from Hugging Face (the pinned revision, sha256-checked, an interrupted download
# goes on where it stopped), writes the config with HyperLing's engine profile (configs/ling-3.2-air-24gb-64gb.json)
# and starts the server: an OpenAI-compatible API and the dashboard on http://localhost:8080.  Later runs start it
# right away.  ./hyperling.sh --setup sets up again; other options go to Maya's setup (./maya.sh --help), e.g.
# --models-dir DIR (where the 60 GB go), --port N, --host 0.0.0.0 --api-key KEY, --no-start.
cd "$(dirname "$0")" || exit 1
PROFILE=configs/ling-3.2-air-24gb-64gb.json
CONFIG=maya-ling-3.2-air-maya-l.json
die() { printf 'HyperLing: %s\n' "$*" >&2; exit 1; }

if [ -f "$CONFIG" ] && [ "${1:-}" != "--setup" ]; then
  exec ./maya.sh --config "$CONFIG" "$@"
fi
[ "${1:-}" = "--setup" ] && shift

# what the profile was measured for; Maya's setup then checks the CUDA toolkit, the compiler, the disk and the fit.
# HYPERLING_SKIP_CHECKS=1 skips these (another PC: the profile may not fit it - see README.md, "Other PCs")
if [ -z "${HYPERLING_SKIP_CHECKS:-}" ]; then
  [ "$(uname -s)" = Linux ] || die "this one-command setup is for Linux. Windows: START-MAYA.bat --setup --model ling-3.2-air-maya-l --engine-profile $PROFILE"
  command -v nvidia-smi >/dev/null 2>&1 || die "no NVIDIA driver found (nvidia-smi). Install the driver and the CUDA toolkit (12.4 or newer), then run ./hyperling.sh again."
  vram=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | sort -n | tail -1 | tr -d ' ')
  [ -n "$vram" ] || die "nvidia-smi does not answer: is the NVIDIA driver loaded? (nvidia-smi should list your card)"
  [ "$vram" -ge 23000 ] || die "the largest NVIDIA card has $vram MiB; HyperLing's profile is made for a 24 GB card (RTX 3090 / 3090 Ti / 4090 / 5090 or larger). A smaller card: plain Maya, ./maya.sh --setup --model ling-3.2-air-maya-s"
  ram=$(awk '/^MemTotal:/ {print int($2 / 1048576)}' /proc/meminfo)
  [ "$ram" -ge 58 ] || die "this PC has $ram GiB of RAM; HyperLing's profile needs 64 GB (the model is 59 GB, most of it in RAM). Less RAM: plain Maya, ./maya.sh --setup --model ling-3.2-air-maya-s"
  echo "HyperLing: $vram MiB VRAM, $ram GiB RAM - ok. Setting up Ling-3.2-air Maya-L (a 60 GB download the first time)."
fi
exec ./maya.sh --setup --model ling-3.2-air-maya-l --context 262144 --engine-profile "$PROFILE" \
     --yes --download-model "$@"
