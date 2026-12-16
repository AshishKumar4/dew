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
# cuDNN, which a GPU's convolutions run as, the one of the environment's CUDA plugin (nvidia-cudnn-cu<major>),
# from one directory both where the plugin preloads its core (jax_plugins' `_load`: nvidia.cudnn's first
# path's lib/libcudnn.so.9, by absolute path) and where the core and XLA find the rest of it on the library
# path, which comes before the core's own directory: a cuDNN of another CUDA either way mixes its core and
# engines across CUDA majors (row 17097: a cuda13 environment's libcudnn_graph loaded the cuda12 wheel's
# engines, and XLA's compile aborted; row 17157: a host's cuda12 nvidia.cudnn preloaded beside a cuda13 one on
# the library path). A GPU lock's environment (cuda12, cuda13) installs it with its plugin, and that directory
# is taken where every file of the distribution's there is its own, by its RECORD's sha256, hashed once for
# the files as they stand (two wheels installed into one place share their paths, and the one installed last
# wins each file). The CPU lock's, which a train's emulated rows run in, installs none for its plugin, and XLA
# compiling a convolution at the highest precision dereferences the missing library (a segfault). Wherever the
# preload would take any other directory, the runner installs the distribution's pinned wheel from its
# plugin's CUDA lock, once a machine into the user's cache, keyed by its lock entry and the package shim
# below, and puts it first on Python's path, where its `nvidia` shim (pkgutil's extend_path, so a host's
# regular `nvidia` package cannot shadow it and its other packages stay importable) makes it nvidia.cudnn's
# first path. Either directory goes first on the library path.
probe=$(python3 - <<'PY'
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from base64 import urlsafe_b64encode
from pathlib import Path

STAMPS = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "dew" / "cudnn-owned"
"""A stamp a set of library files found whole, named by their identities (`identity`): a launch over the same
files reads none of them again (row 17167: each launch hashed every library of an unchanged install)."""


def distribution(name):
    try:
        return importlib.metadata.distribution(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def preloaded():
    """Where the plugin's `_load("cudnn", ...)` loads libcudnn.so.9 from: nvidia.cudnn's first path's lib/."""
    try:
        spec = importlib.util.find_spec("nvidia.cudnn")
    except ModuleNotFoundError:
        return None
    return None if spec is None else Path(list(spec.submodule_search_locations)[0]) / "lib"


def sha256(path):
    with path.open("rb") as read:
        return urlsafe_b64encode(hashlib.file_digest(read, "sha256").digest()).rstrip(b"=").decode()


def identity(held):
    """The files `held` (RECORD entry, installed path) as they stand: each one's path, recorded hash, and the
    size, modification time and inode of what it reads (through a link), which a file written over changes."""
    stood = []
    for file, path in held:
        status = path.stat()
        stood.append((str(path), file.hash.value, status.st_size, status.st_mtime_ns, status.st_dev,
                      status.st_ino))
    return hashlib.sha256(json.dumps(sorted(stood)).encode()).hexdigest()


def owns(dist, lib):
    """Whether `lib` holds `dist`'s libraries whole, the core among them, each as its RECORD hashes it: hashed
    once for the files as they stand, then held by their stamp (`STAMPS`)."""
    files = [(file, Path(dist.locate_file(file))) for file in dist.files or ()]
    held = [(file, path) for file, path in files if path.parent.resolve() == lib.resolve()]
    if not any(file.name == "libcudnn.so.9" for file, _ in held) or not all(
            file.hash and file.hash.mode == "sha256" and path.is_file() for file, path in held):
        return False
    stamp = STAMPS / identity(held)
    if stamp.is_file():
        return True
    if not all(sha256(path) == file.hash.value for file, path in held):
        return False
    STAMPS.mkdir(parents=True, exist_ok=True)
    stamp.touch()
    return True


major = 13 if distribution("jax-cuda13-plugin") else 12
own, lib = distribution(f"nvidia-cudnn-cu{major}"), preloaded()
carried = own is not None and lib is not None and lib.is_dir() and owns(own, lib)
print(major, lib.resolve() if carried else "-")
PY
)
read -r major library <<< "$probe"
if [ "$library" = - ]; then
  entry=$(awk -v name="nvidia-cudnn-cu$major==" \
    'index($0, name) == 1 { held = 1 } held { print; if (!/\\$/) exit }' \
    "$(dirname "$(readlink -f "$0")")/../locks/cuda$major.txt")
  shim='__path__ = __import__("pkgutil").extend_path(__path__, __name__)'
  key=$(printf '%s %s %s' "$entry" "$(uname -m)" "$shim" | sha256sum | cut -c1-16)
  cudnn=${XDG_CACHE_HOME:-$HOME/.cache}/dew/cudnn-$key
  if [ ! -d "$cudnn" ]; then
    mkdir -p "$(dirname "$cudnn")"
    tmp=$(mktemp -d "$cudnn.XXXXXX")
    printf '%s\n' "$entry" > "$tmp.txt"
    uv pip install -q --no-deps --require-hashes --target "$tmp" --python python3 -r "$tmp.txt"
    rm "$tmp.txt"
    printf '%s\n' "$shim" > "$tmp/nvidia/__init__.py"
    # A task on this machine that installed it first installed it whole: it is kept.
    mv -T "$tmp" "$cudnn" 2>/dev/null || rm -rf "$tmp"
  fi
  library=$(python3 - "$cudnn" "nvidia-cudnn-cu$major" <<'PY'
import importlib.metadata, sys
target, name = sys.argv[1:]
dist, = (each for each in importlib.metadata.distributions(path=[target])
         if each.metadata["Name"].lower().replace("_", "-") == name)
print(next(dist.locate_file(file).parent for file in dist.files if file.name == "libcudnn.so.9"))
PY
)
  export PYTHONPATH=$cudnn${PYTHONPATH:+:$PYTHONPATH}
fi
export LD_LIBRARY_PATH=$library${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export NVGPU_LEAN_GPU=${NVGPU_LEAN_GPU:-h100x2} JAX_PLATFORMS=cuda,cpu NVGPU_LEAN_CACHE
# A lifted kernel that does not finish fails its launch, naming it, rather than holding the part.
export NVGPU_LEAN_ACCEL_TIMEOUT=${NVGPU_LEAN_ACCEL_TIMEOUT:-300}
exec "$@"
