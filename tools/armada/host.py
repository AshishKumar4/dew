"""The host a process runs on, as the CI's records, the tests' shared compilation cache and its XLA
bundles key it: a tool, not Dew's library, which keys nothing by its host."""

import functools
import hashlib
import importlib.util
import os
import platform
import re
import subprocess
from pathlib import Path

_X86 = ("vendor_id", "cpu family", "model")
_ARM = ("CPU implementer", "CPU architecture", "CPU part")
CPUINFO = Path("/proc/cpuinfo")
"""Linux's description of the host's processors."""
_FLOATS = re.compile("sse|avx|amx|fma|f16c")
"""The x86 instruction sets floats are computed with, among `CPUINFO`'s flags."""


@functools.cache
def cgroups():
    """Dew's raw cgroup (v2) reader, src/dew/_cgroups.py, the standard library alone, loaded once by its
    path where a limit is read: CI keys a host before Dew is importable (row 4161)."""
    spec = importlib.util.spec_from_file_location(
        "dew_cgroups", Path(__file__).resolve().parents[2] / "src" / "dew" / "_cgroups.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cgroup_root() -> Path:
    """Where the cgroup (v2) hierarchy is mounted: DEW_CGROUP_ROOT, else /sys/fs/cgroup."""
    return Path(os.environ.get("DEW_CGROUP_ROOT", "/sys/fs/cgroup"))


def limit(name: str) -> str:
    """The execution limit `name` names that binds this process ("limit:cpu", its CPU quota in vCPUs;
    "limit:memory", its configured memory limit in bytes, v2's or v1's): the least over its own cgroup and
    each ancestor up to the root (`cgroup_root`), read by Dew's own reader (`cgroups`), or "max" where none
    binds. CI keys the limit as configured; Dew's `Host.current` bounds loading by what the memory limit
    leaves."""
    reader, root = cgroups(), cgroup_root()
    if name == "limit:memory":
        found = [stated for _, stated in reader.memory_limits(root)]
    else:
        levels = reader.levels(reader.own(root), root)
        found = [cpus for level in levels if (cpus := reader.cpus(level)) is not None]
    return str(min(found)) if found else "max"


LOAD = ("/proc/loadavg", "/proc/pressure/cpu", "/proc/pressure/memory")
"""The host's load and its CPU and memory pressure, as `state` reads them."""
HELD = ("cpu.max", "cpu.stat", "memory.max", "memory.current", "memory.events")
"""A cgroup's CPU quota and its throttling, its memory limit, use and events, as `state` reads them."""
PS_SECONDS = 10.0
"""How long `state` gives `ps` to list the host's processes: a stalled host's record keeps the rest without
them."""


def state() -> str:
    """The host as this process stands on it: its CPUs and this process's, its load and pressure (`LOAD`),
    its own cgroup's quota, throttling and memory (`HELD`), and every process it sees, what each runs and
    has used: a stalled task's record (stalls.py's `kept`)."""
    lines = [f"cpus {os.cpu_count()}, this process's {len(os.sched_getaffinity(0))}"]
    group = cgroups().own(cgroup_root())
    for path in (*map(Path, LOAD), *(group / name for name in HELD)):
        try:
            lines += [f"--- {path}", path.read_text().rstrip()]
        except OSError as error:
            lines.append(f"--- {path}: {error.strerror}")
    try:
        listed = subprocess.run(["ps", "-eo", "pid,ppid,stat,etimes,pcpu,rss,args"], capture_output=True,
                                text=True, timeout=PS_SECONDS)
        processes = listed.stdout or listed.stderr
    except (subprocess.TimeoutExpired, OSError) as error:
        processes = f"ps listed nothing: {error}"
    return "\n".join([*lines, "--- ps", processes])


def described(cpuinfo: str | None) -> dict[str, str]:
    """The first processor `cpuinfo` (/proc/cpuinfo's text, the host's own by default) describes."""
    if cpuinfo is None:
        cpuinfo = CPUINFO.read_text() if CPUINFO.is_file() else ""
    fields: dict[str, str] = {}
    for line in cpuinfo.splitlines():
        key, _, value = line.partition(":")
        fields.setdefault(key.strip(), value.strip())
    return fields


def arithmetic(cpuinfo: str | None = None) -> str:
    """What one commit's float results depend on here: this host's `cpu_class` and a digest of the
    instruction sets its kernel offers for floats (on Arm all it lists). A virtual machine may mask some of
    its model's, and XLA:CPU then tunes the same program for another CPU: of GitHub's runners of
    AuthenticAMD-25-17, one computed other digits than the rest."""
    fields = described(cpuinfo)
    offered = [name for name in fields.get("flags", "").split() if _FLOATS.search(name)]
    sets = " ".join(sorted({*offered, *fields.get("Features", "").split()}))
    return f"{cpu_class(cpuinfo)}-{hashlib.sha256(sets.encode()).hexdigest()[:8]}"


def cpu_class(cpuinfo: str | None = None) -> str:
    """This host's CPU microarchitecture: on x86 its vendor, family and model (`AuthenticAMD-25-17`),
    on Arm its implementer, architecture and part, read from `cpuinfo` (/proc/cpuinfo's text, the
    host's own by default); elsewhere its system, machine and processor. XLA:CPU compiles a program
    for the features of the host that compiles it, so a program compiled on one class need not link
    or run on another; and hardware estimate instructions (vrsqrtps) differ between classes, so
    float32 results, and thus numerical verdicts, belong to the class that produced them."""
    fields = described(cpuinfo)
    if "vendor_id" in fields:
        return "-".join(fields.get(key, "unknown") for key in _X86)
    if "CPU implementer" in fields:
        return "-".join(fields.get(key, "unknown") for key in _ARM)
    named = "-".join((platform.system(), platform.machine(), platform.processor()))
    return re.sub(r"[^A-Za-z0-9.]+", "-", named)


def gpu_query(field: str, *, timeout: float | None = None) -> list[str]:
    """`nvidia-smi`'s `field` of each GPU this process sees (`CUDA_VISIBLE_DEVICES`, when set)."""
    given = os.environ.get("CUDA_VISIBLE_DEVICES")
    return subprocess.run(["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits",
                           *(["-i", given] if given else [])], capture_output=True, text=True,
                          check=True, timeout=timeout).stdout.split("\n")[:-1]


def device_class(network: bool = False, *, cpu: str | None = None, timeout: float | None = None) -> str:
    """The class a task's results belong to: on a CUDA lane (`JAX_PLATFORMS`, as tests/lane_environment.py
    reads it) the models of the GPUs it sees as the driver names them, before the CPU's class (`cpu`, this
    host's by default), whose float32 the lane's CPU devices compute (`cpu_class`); else the CPU's class
    alone. A network lane's (`gpu_lane`) is a class of its own, `network` after it: its records hold the
    network-marked tests alone, run with the Hub open, apart from the same file's other tests and their
    peaks. Here, not among the CI's keys: every check-1 draw records its class (tests/map_judge.py), and
    keys on each tool it loads to name it."""
    held = cpu_class() if cpu is None else cpu
    if "cuda" in os.environ.get("JAX_PLATFORMS", "").split(","):
        models = gpu_query("name", timeout=timeout)
        held = "-".join([*(re.sub(r"[^A-Za-z0-9.]+", "-", model) for model in sorted(set(models))), held])
    return f"{held}-network" if network else held
