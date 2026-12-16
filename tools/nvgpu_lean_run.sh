#!/bin/bash
# CMD... on emulated GPUs (nvgpu-lean, the bundle tools/nvgpu_lean.json pins), the lifted kernels run on this
# machine's own GPU (its accelerated mode): the main tier's "emulated" kind runs its tier runner so.
#   NVGPU_LEAN_CACHE  the emulator's kept cache (the pinned bundle, modules, lifted and compiled kernels)
#   NVGPU_LEAN_TOOLS  the CUDA compiler tools the bundle's cuda-install.sh puts there (at first use; the
#                     user's own cache, this machine's alone, unless set)
#   NVGPU_LEAN_HOME   an unpacked bundle's nvgpu-lean/ (the pinned one, unpacked into the cache, unless set)
#   NVGPU_LEAN_GPU    the emulated parts (h100x2 unless set)
set -euo pipefail
: "${NVGPU_LEAN_CACHE:?}"
NVGPU_LEAN_TOOLS=${NVGPU_LEAN_TOOLS:-${XDG_CACHE_HOME:-$HOME/.cache}/nvgpu-lean-tools}
mkdir -p "$NVGPU_LEAN_CACHE"
if [ -z "${NVGPU_LEAN_HOME:-}" ]; then
  pin=$(dirname "$(readlink -f "$0")")/nvgpu_lean.json
  read -r url sha < <(python3 -c 'import json, sys; p = json.load(open(sys.argv[1])); print(p["url"], p["sha256"])' "$pin")
  NVGPU_LEAN_HOME=$NVGPU_LEAN_CACHE/bundle-${sha:0:12}/nvgpu-lean
  if [ ! -f "$NVGPU_LEAN_HOME/env.sh" ]; then
    tmp=$(mktemp -d "$NVGPU_LEAN_CACHE/.bundle.XXXXXX")
    # A download that stops moving (GitHub's release CDN stalls near the end from Colab) is resumed;
    # one that is slow but moving is left to finish.
    for _ in 1 2 3 4 5 6 7 8; do
      curl -fsSL -C - --speed-limit 1 --speed-time 60 -o "$tmp/b.tgz" "$url" && break
    done
    echo "$sha  $tmp/b.tgz" | sha256sum -c --quiet
    tar xzf "$tmp/b.tgz" -C "$tmp" && rm "$tmp/b.tgz"
    # A task sharing the cache (another machine's) that published it first published it whole: it is kept.
    mv -T "$tmp" "$NVGPU_LEAN_CACHE/bundle-${sha:0:12}" 2>/dev/null || rm -rf "$tmp"
  fi
fi
# This GPU's accelerated mode first: accel.sh asks the host's nvidia-smi, which env.sh then shadows.
. "$NVGPU_LEAN_HOME/accel.sh" "$NVGPU_LEAN_TOOLS"
. "$NVGPU_LEAN_HOME/env.sh"
# cuDNN, which a GPU's convolutions run as, from the cuda12 lock's own pinned wheel: the suite's environment,
# which an emulated task runs in, is the CPU lock's, whose CUDA plugin comes without it, and XLA compiling a
# convolution at the highest precision dereferences the missing library (a segfault). Installed once a machine
# into the user's cache, keyed by its lock entry, its libraries first on the library path.
entry=$(awk '/^nvidia-cudnn-cu12==/ { held = 1 } held { print; if (!/\\$/) exit }' \
  "$(dirname "$(readlink -f "$0")")/../locks/cuda12.txt")
key=$(printf '%s %s' "$entry" "$(uname -m)" | sha256sum | cut -c1-16)
cudnn=${XDG_CACHE_HOME:-$HOME/.cache}/dew/cudnn-$key
if [ ! -d "$cudnn" ]; then
  mkdir -p "$(dirname "$cudnn")"
  tmp=$(mktemp -d "$cudnn.XXXXXX")
  printf '%s\n' "$entry" > "$tmp.txt"
  uv pip install -q --no-deps --require-hashes --target "$tmp" --python python3 -r "$tmp.txt"
  rm "$tmp.txt"
  # A task on this machine that installed it first installed it whole: it is kept.
  mv -T "$tmp" "$cudnn" 2>/dev/null || rm -rf "$tmp"
fi
export LD_LIBRARY_PATH=$cudnn/nvidia/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export NVGPU_LEAN_GPU=${NVGPU_LEAN_GPU:-h100x2} JAX_PLATFORMS=cuda,cpu NVGPU_LEAN_CACHE
# A lifted kernel that does not finish fails its launch, naming it, rather than holding the part.
export NVGPU_LEAN_ACCEL_TIMEOUT=${NVGPU_LEAN_ACCEL_TIMEOUT:-300}
exec "$@"
