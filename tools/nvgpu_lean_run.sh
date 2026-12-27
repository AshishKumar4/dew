#!/bin/bash
# CMD... on emulated GPUs (nvgpu-lean, the bundle tools/nvgpu_lean.json pins), the lifted kernels run on this
# machine's own GPU (its accelerated mode): the main tier's "emulated" kind runs its tier runner so.
#   NVGPU_LEAN_CACHE  the emulator's kept cache (the pinned bundle, modules, lifted and compiled kernels, and
#                     the cuDNN it installs or found whole): all a launch writes, the tools aside
#   NVGPU_LEAN_TOOLS  the CUDA compiler tools the bundle's cuda-install.sh puts there (at first use; the
#                     user's own cache, this machine's alone, unless set)
#   NVGPU_LEAN_HOME   an unpacked bundle's nvgpu-lean/ (the pinned one, unpacked into the cache, unless set)
#   NVGPU_LEAN_GPU    the emulated parts (h100x2 unless set)
#   NVGPU_LEAN_EXIT_STATUS  exit code for a failed context on an otherwise successful process
set -euo pipefail

# One deadline parser shared across bootstrap and the lane: derive an absolute epoch deadline
# (`DEW_TASK_DEADLINE_AT`) before bootstrap so download, extraction, accel/env setup, cuDNN install, and
# lane testing spend one budget under one supervisor.
if [ -z "${DEW_TASK_DEADLINE_AT:-}" ]; then
  _deadline_at=$(python3 -c '
import sys, time
args = sys.argv[1:]
val = None
for i, arg in enumerate(args):
    if arg.startswith("--task-deadline="):
        val = arg.split("=", 1)[1]
    elif arg == "--task-deadline" and i + 1 < len(args):
        val = args[i + 1]
if val is not None:
    print(f"{time.time() + float(val):.6f}")
' "$@")
  [ -z "$_deadline_at" ] || export DEW_TASK_DEADLINE_AT=$_deadline_at
fi

# Resume a partial download if the release CDN stops moving. When no bytes came in,
# surface the transfer failure instead of asking for the same range again.
_download() {
  local rc received=0 size
  until curl -fsSL -C - --speed-limit 1 --speed-time 60 -o "$2" "$1"; do
    rc=$?
    [ -s "$2" ] || return "$rc"
    size=$(stat -c %s "$2")
    [ "$size" -gt "$received" ] || return "$rc"
    received=$size
  done
}

# The bundle and cuDNN are both installed into a shared cache. Only a competing
# publication of the same directory makes losing the atomic rename a success.
_publish() {
  python3 - "$_stage_tmp" "$1" <<'PY'
import errno, os, shutil, sys
source, destination = sys.argv[1:]
try:
    os.rename(source, destination)
except OSError as error:
    if error.errno not in (errno.EEXIST, errno.ENOTEMPTY) or not os.path.isdir(destination):
        raise
    shutil.rmtree(source)
PY
  _stage_tmp=""
}

_bootstrap() {
  export NVGPU_LEAN_CACHE=${NVGPU_LEAN_CACHE:?}
  # Burst hosts reserve memory per task without imposing a hard cgroup limit. Let the emulator
  # divide that reservation among its compilers, respecting a smaller caller budget.
  if [ -n "${ARMADA_MEMORY_BYTES:-}" ] &&
      [ "$ARMADA_MEMORY_BYTES" -le "${NVGPU_LEAN_MEMORY_BYTES:-$ARMADA_MEMORY_BYTES}" ]; then
    export NVGPU_LEAN_MEMORY_BYTES=$ARMADA_MEMORY_BYTES
  fi
  NVGPU_LEAN_TOOLS=${NVGPU_LEAN_TOOLS:-${XDG_CACHE_HOME:-$HOME/.cache}/nvgpu-lean-tools}
  mkdir -p "$NVGPU_LEAN_CACHE"
  stage_base=${NVGPU_LEAN_STAGE_ROOT:-$NVGPU_LEAN_CACHE}
  _stage_tmp=""
  trap 'rm -rf "${_stage_tmp:-}" "${_stage_tmp:+${_stage_tmp}.txt}"' EXIT
  if [ -z "${NVGPU_LEAN_HOME:-}" ]; then
    pin=$(dirname "$(readlink -f "$0")")/nvgpu_lean.json
    read -r url sha < <(python3 -c 'import json, sys; p = json.load(open(sys.argv[1])); print(p["url"], p["sha256"])' "$pin")
    NVGPU_LEAN_HOME=$NVGPU_LEAN_CACHE/bundle-${sha:0:12}/nvgpu-lean
    if [ ! -f "$NVGPU_LEAN_HOME/env.sh" ]; then
      tmp=$(mktemp -d "$stage_base/.bundle.XXXXXX")
      _stage_tmp=$tmp
      _download "$url" "$tmp/b.tgz"
      echo "$sha  $tmp/b.tgz" | sha256sum -c --quiet
      tar xzf "$tmp/b.tgz" -C "$tmp"
      rm -f "$tmp/b.tgz"
      _publish "$NVGPU_LEAN_CACHE/bundle-${sha:0:12}"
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
      tmp=$(mktemp -d "$stage_base/.cudnn-$key.XXXXXX")
      _stage_tmp=$tmp
      printf '%s\n' "$entry" > "$tmp.txt"
      uv pip install -q --no-cache --no-deps --require-hashes --target "$tmp" --python python3 -r "$tmp.txt"
      rm -f "$tmp.txt"
      printf '%s\n' "$shim" > "$tmp/nvidia/__init__.py"
      _publish "$cudnn"
    fi
    library=$(python3 "$tools/nvgpu_lean_cudnn.py" library "$cudnn" "nvidia-cudnn-cu$major")
    export PYTHONPATH=$cudnn${PYTHONPATH:+:$PYTHONPATH}
  fi
  export LD_LIBRARY_PATH=$library${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
  export NVGPU_LEAN_GPU=${NVGPU_LEAN_GPU:-h100x2} JAX_PLATFORMS=cuda,cpu
  # A device failure can outlive pytest's last report. The emulator preserves a
  # nonzero application exit and reports a failed context on a successful one.
  export NVGPU_LEAN_EXIT_STATUS=${NVGPU_LEAN_EXIT_STATUS:-70}
  # The emulator owns the per-launch default. A budgeted lane spends at most its
  # remaining time on a launch, subject to its own shorter or disabled timer.
  if [ -n "${DEW_TASK_DEADLINE_AT:-}" ]; then
    rem=$(python3 -c 'import math, os, time; print(max(1, math.ceil(float(os.environ["DEW_TASK_DEADLINE_AT"]) - time.time())))')
    if [ -z "${NVGPU_LEAN_ACCEL_TIMEOUT:-}" ] || [ "$rem" -lt "$NVGPU_LEAN_ACCEL_TIMEOUT" ]; then
      export NVGPU_LEAN_ACCEL_TIMEOUT=$rem
    fi
  fi
}

if [ "${_NVGPU_LEAN_BOOT_ONLY:-}" = "1" ]; then
  _bootstrap
  env -0 > "${_NVGPU_LEAN_ENV_OUT:?}"
  exit 0
fi

if [ -n "${DEW_TASK_DEADLINE_AT:-}" ]; then
  # Reuse Armada's process-group/lifeline owner (`tools/armada/child_groups.py`) for bootstrap launch,
  # teardown, non-reentrant signal unwinding, staging cleanup, and stale-verdict handoff (row 19208).
  exec python3 -c '
import importlib.util, os, pathlib, shutil, signal, subprocess, sys, tempfile, time

class Cancelled(BaseException):
    def __init__(self, sig):
        self.sig = sig

script, cmd = sys.argv[1], sys.argv[2:]
deadline_at = float(os.environ["DEW_TASK_DEADLINE_AT"])
rem = deadline_at - time.time()
if rem <= 0:
    os.execvpe(cmd[0], cmd, dict(os.environ))
cg_path = pathlib.Path(script).resolve().parent / "armada" / "child_groups.py"
spec = importlib.util.spec_from_file_location("armada_child_groups", cg_path)
assert spec is not None and spec.loader is not None
child_groups = importlib.util.module_from_spec(spec)
spec.loader.exec_module(child_groups)
cache = os.environ["NVGPU_LEAN_CACHE"]
os.makedirs(cache, exist_ok=True)
stage_root = None
proc = None
stopped = False
surviving = []
raw = None

def on_signal(signum, _frame):
    global pending_sig, raise_on_signal
    pending_sig = signum
    if raise_on_signal:
        raise_on_signal = False
        raise Cancelled(signum)

raise_on_signal = False
pending_sig = None
signal.signal(signal.SIGTERM, on_signal)
signal.signal(signal.SIGINT, on_signal)
expired = False
rc = 0
try:
    if pending_sig is not None:
        raise Cancelled(pending_sig)
    stage_root = tempfile.mkdtemp(prefix=".boot-stage.", dir=cache)
    env_out = pathlib.Path(stage_root) / "env.bin"
    boot_env = {
        **os.environ,
        "_NVGPU_LEAN_BOOT_ONLY": "1",
        "_NVGPU_LEAN_ENV_OUT": str(env_out),
        "NVGPU_LEAN_STAGE_ROOT": stage_root,
    }
    proc = child_groups.start(["bash", script], env=boot_env)
    try:
        raise_on_signal = True
        if pending_sig is not None:
            raise_on_signal = False
            raise Cancelled(pending_sig)
        rc = proc.wait(timeout=rem)
    finally:
        raise_on_signal = False
    if pending_sig is None and rc == 0:
        raw = env_out.read_bytes()
except subprocess.TimeoutExpired:
    expired = True
    if proc is not None:
        surviving = child_groups.stop([proc], grace=5.0, interrupt=signal.SIGTERM)
        stopped = True
    rc = 124
except Cancelled as exc:
    if proc is not None:
        surviving = child_groups.stop([proc], grace=5.0, interrupt=exc.sig)
        stopped = True
    rc = 128 + exc.sig
finally:
    raise_on_signal = False
    if proc is not None and not stopped:
        surviving = child_groups.stop([proc])
    if stage_root is not None and not surviving:
        shutil.rmtree(stage_root, ignore_errors=True)
signal.signal(signal.SIGTERM, signal.SIG_DFL)
signal.signal(signal.SIGINT, signal.SIG_DFL)
if surviving:
    print(
        f"nvgpu_lean_run: bootstrap process(es) {surviving} outlived SIGKILL; refusing handoff",
        file=sys.stderr,
    )
    raise SystemExit(125)
if pending_sig is not None:
    raise SystemExit(128 + pending_sig)
if expired:
    stale_env = {**os.environ, "DEW_TASK_DEADLINE_AT": "0"}
    os.execvpe(cmd[0], cmd, stale_env)
if rc != 0:
    raise SystemExit(rc)
run_env = {}
drop = {"_NVGPU_LEAN_BOOT_ONLY", "_NVGPU_LEAN_ENV_OUT", "NVGPU_LEAN_STAGE_ROOT"}
for item in raw.split(b"\0"):
    if not item:
        continue
    k, sep, v = item.partition(b"=")
    if sep:
        key = os.fsdecode(k)
        if key not in drop:
            run_env[key] = os.fsdecode(v)
os.execvpe(cmd[0], cmd, run_env)
' "$0" "$@"
fi

_bootstrap
exec "$@"
