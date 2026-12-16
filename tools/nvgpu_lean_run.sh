#!/bin/bash
# CMD... on emulated GPUs (nvgpu-lean, the bundle tools/nvgpu_lean.json pins), the lifted kernels run on this
# machine's own GPU (its accelerated mode): the main tier's "emulated" kind runs its tier runner so.
#   NVGPU_LEAN_CACHE  the emulator's kept cache (the pinned bundle, modules, lifted and compiled kernels, and
#                     the cuDNN it installs or found whole): all a launch writes, the tools aside
#   NVGPU_LEAN_TOOLS  the CUDA compiler tools the bundle's cuda-install.sh puts there (at first use; the
#                     user's own cache, this machine's alone, unless set)
#   NVGPU_LEAN_HOME   an unpacked bundle's nvgpu-lean/ (the pinned one, unpacked into the cache, unless set)
#   NVGPU_LEAN_GPU    the emulated parts (h100x2 unless set)
set -euo pipefail
export NVGPU_LEAN_CACHE=${NVGPU_LEAN_CACHE:?}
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
# cuDNN, which a GPU's convolutions run as, the environment's CUDA plugin's own, from one directory both where
# the plugin preloads its core and where the core and XLA find the rest of it on the library path, which comes
# before the core's own directory (tools/nvgpu_lean_cudnn.py; rows 17097, 17157: a cuDNN of another CUDA
# either way mixed its core and engines across CUDA majors, and XLA's compile aborted). Where the environment
# carries it whole there, that directory goes first on the library path. Else (the CPU lock's environment,
# which a train's emulated rows run in, installs none for its plugin, and XLA compiling a convolution at the
# highest precision dereferences the missing library, a segfault) the runner installs the distribution's
# pinned wheel from its plugin's CUDA lock, once a machine into the emulator's cache (and none into uv's: row
# 17205, a host's read-only user cache failed a launch whose own caches were writable), keyed by its lock
# entry and the package shim below, and puts it first on Python's path, where its `nvidia` shim (pkgutil's
# extend_path: a host's regular `nvidia` package cannot shadow it, and its other packages stay importable)
# makes it nvidia.cudnn's first path, and first on the library path.
tools=$(dirname "$(readlink -f "$0")")
read -r major library < <(python3 "$tools/nvgpu_lean_cudnn.py" carried)
if [ "$library" = - ]; then
  entry=$(awk -v name="nvidia-cudnn-cu$major==" \
    'index($0, name) == 1 { held = 1 } held { print; if (!/\\$/) exit }' \
    "$tools/../locks/cuda$major.txt")
  shim='__path__ = __import__("pkgutil").extend_path(__path__, __name__)'
  key=$(printf '%s %s %s' "$entry" "$(uname -m)" "$shim" | sha256sum | cut -c1-16)
  cudnn=$NVGPU_LEAN_CACHE/cudnn-$key
  if [ ! -d "$cudnn" ]; then
    tmp=$(mktemp -d "$cudnn.XXXXXX")
    printf '%s\n' "$entry" > "$tmp.txt"
    uv pip install -q --no-cache --no-deps --require-hashes --target "$tmp" --python python3 -r "$tmp.txt"
    rm "$tmp.txt"
    printf '%s\n' "$shim" > "$tmp/nvidia/__init__.py"
    # A task on this machine that installed it first installed it whole: it is kept.
    mv -T "$tmp" "$cudnn" 2>/dev/null || rm -rf "$tmp"
  fi
  library=$(python3 "$tools/nvgpu_lean_cudnn.py" library "$cudnn" "nvidia-cudnn-cu$major")
  export PYTHONPATH=$cudnn${PYTHONPATH:+:$PYTHONPATH}
fi
export LD_LIBRARY_PATH=$library${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export NVGPU_LEAN_GPU=${NVGPU_LEAN_GPU:-h100x2} JAX_PLATFORMS=cuda,cpu
# XLA's autotuner off where the program states no level of its own, its flags (a file of them read once) kept
# as Dew's lexer reads them (src/dew/_xla_flags.py): the emulator cannot yet run what it launches. Its timer's
# delay kernel spins on pinned host memory, and a cuBLASLt candidate (nvjet_sm103) faults in accelerated mode;
# each failed launch fails every launch after it, a run's memory exhausted in the cascade. Until a pinned
# bundle runs both.
XLA_FLAGS=$(python3 -c '
import importlib.util, os, sys
spec = importlib.util.spec_from_file_location("xla_flags", sys.argv[1])
flags = importlib.util.module_from_spec(spec)
spec.loader.exec_module(flags)
inherited = flags.inline(os.environ.get("XLA_FLAGS", ""))
stated = flags.flag(inherited, "xla_gpu_autotune_level") is not None
print(inherited if stated else flags.appended(inherited, "--xla_gpu_autotune_level=0"))
' "$tools/../src/dew/_xla_flags.py")
export XLA_FLAGS
# A lifted kernel that does not finish fails its launch, naming it, rather than holding the part.
export NVGPU_LEAN_ACCEL_TIMEOUT=${NVGPU_LEAN_ACCEL_TIMEOUT:-300}
exec "$@"
