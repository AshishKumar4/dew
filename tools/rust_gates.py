"""Rime's Rust gates, tools/check_gates' rust-* lines, each a gate of train CI's lint, run from the checkout's
root:

    python3 tools/rust_gates.py test               # cargo test over the workspace, warnings denied
    python3 tools/rust_gates.py miri -p rime-ffi   # tools/miri.sh's tests of these crates (--miriflags=...)
    python3 tools/rust_gates.py lean               # tools/aeneas_lean.sh: extraction compared, proofs built
    python3 tools/rust_gates.py kani --shard 3/12  # the third of twelve shares of every Kani harness
    python3 tools/rust_gates.py keys               # each rust gate of tools/check_gates, its key and family

A gate's green is kept by its key (`key`): rust/, rust-toolchain.toml, tools/rust_toolchain.sh, this file and
the gate's own tool script as git reads them in the checkout, with the gate's arguments and the machine's
architecture. A key green before is not checked again, so a commit that leaves those alone runs no Rust tool.
Green keys are kept on this machine (`VERDICTS`) and, where the run holds the CI store's token, in the store
every fleet machine reads (tools/armada/records.py); train CI's GitHub runners read the ones main's push
kept in GitHub's cache (.github/workflows/train-gha.yml's warm-rust) and run no gate kept there. Each tool
keeps its installs where its script does (DEW_RUST_HOME, DEW_KANI_HOME, DEW_VERIFY_HOME), which GitHub's cache
and a fleet machine both hold across runs.
"""

import argparse
import contextlib
import fcntl
import hashlib
import importlib.util
import json
import os
import platform
import shlex
import signal
import subprocess
import sys
import time
import tomllib
import types
from collections.abc import Callable, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMON = ("rust", "rust-toolchain.toml", "tools/rust_toolchain.sh", "tools/rust_gates.py")
"""What every gate's verdict rests on: the crates, their toolchain and its install, and this file."""
SCRIPTS = {"test": (), "miri": ("tools/miri.sh",), "lean": ("tools/aeneas_lean.sh",),
           "kani": ("tools/kani.sh",)}
"""Each gate's own tool script, which its key reads beside `COMMON`."""
VERDICTS = Path(os.environ.get("DEW_RUST_VERDICTS", Path.home() / ".cache/dew/rust-verdicts"))
"""This machine's green keys, a file each."""
STORE = "rust-gates"
"""The CI store's prefix for each green key (tools/armada/records.py)."""
UNSET = ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "MIRIFLAGS", "RUSTUP_TOOLCHAIN")
"""The environment's words to rustc, Miri and rustup, which no key reads: a gate runs without them, the flags
it states its own."""
TARGET = Path.home() / ".cache/dew/rust-target"
"""Where the gates' Cargo builds (test, Miri, Kani), outside the checkout, whose files every key reads, and
apart from the toolchains GitHub's cache keeps (`environment`)."""
OOM_FIRST = 'echo 1000 > /proc/self/oom_score_adj 2>/dev/null; exec "$@"'
"""A command's prefix (`sh -c OOM_FIRST sh ARGV...`) that makes it, and every process it starts, the kernel's
first choice out of memory (oom_score_adj 1000, which any process may raise on itself; where /proc has none,
the command runs as it is), then runs it."""
LISTING = Path.home() / ".cache/dew/kani-list.lock"
"""The lock one Kani list at a time on this machine holds (`listed`): Kani writes its list where it runs."""
INSTALLS = {"test": ("sh", "tools/rust_toolchain.sh", "true"), "miri": ("sh", "tools/miri.sh", "--version"),
            "lean": ("sh", "tools/aeneas_lean.sh", "--setup"),
            "kani": ("sh", "tools/kani.sh", "--version")}
"""Each gate's tools installed, nothing checked: what it fetches over the network, apart from its check."""
FETCH = ("sh", "tools/rust_toolchain.sh", "cargo", "fetch", "--manifest-path", "rust/Cargo.toml", "--locked")
"""rust/'s locked dependencies fetched beside a gate's tools, so its check builds them offline (`OFFLINE`);
tools/aeneas_lean.sh fetches them in its own setup."""
OFFLINE = {"CARGO_NET_OFFLINE": "true"}
"""A check's words to Cargo: it fetches nothing, its install having fetched all it builds."""
INSTALL_TRIES = 3
"""How many times a gate's install is tried, a minute apart then two, before the gate is infrastructure's."""
INFRA = 75
"""A gate's exit where its tools could not be installed: EX_TEMPFAIL, infrastructure's, as Dew's gates say."""
KANI_SECONDS = 50 * 60
"""A Kani shard's time, its build and every harness of its share: within train CI's hour for the job."""


def described(root: Path, paths: Sequence[str]) -> bytes:
    """`paths` as git reads them in the checkout at `root`: their index entries (path, mode, blob), the change
    the working tree makes to them, and each untracked file's path and bytes."""
    def git(*args: str) -> bytes:
        return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True).stdout

    others = git("ls-files", "-z", "--others", "--exclude-standard", "--", *paths).split(b"\0")
    return (git("ls-files", "-s", "--", *paths) + git("diff", "HEAD", "--binary", "--", *paths)
            + b"".join(name + b"\0" + (root / os.fsdecode(name)).read_bytes() for name in others if name))


def key(root: Path, args: Sequence[str]) -> str:
    """The key of the gate `args` names (`main`'s arguments, subcommand first) in the checkout at `root`."""
    digest = hashlib.sha256(described(root, (*COMMON, *SCRIPTS[args[0]])))
    digest.update(json.dumps([*args, platform.machine()]).encode())
    return digest.hexdigest()[:32]


def keys(root: Path) -> dict[str, dict[str, str]]:
    """Each gate of `root`'s tools/check_gates this file runs: its key and family (its subcommand)."""
    found = {}
    for line in (root / "tools/check_gates").read_text().splitlines():
        if line.startswith("#") or "\t" not in line:
            continue
        name, command = line.split("\t", 1)
        words = shlex.split(command)
        if "tools/rust_gates.py" in words:
            args = words[words.index("tools/rust_gates.py") + 1:]
            found[name] = {"key": key(root, args), "family": args[0]}
    return found


def store() -> tuple[types.ModuleType, str] | None:
    """tools/armada/records.py, the CI store, with this run's token, or None where the run holds none."""
    token = os.environ.get("DEW_XLA_CACHE_TOKEN")
    if not token or not os.environ.get("DEW_XLA_CACHE_URL"):
        return None
    spec = importlib.util.spec_from_file_location("armada_records", ROOT / "tools/armada/records.py")
    assert spec is not None and spec.loader is not None
    records = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(records)
    return records, token


def gated(gate_key: str, check: Callable[[], int], records: tuple[types.ModuleType, str] | None) -> int:
    """`check`'s exit, or 0 where `gate_key` is green before, on this machine or in `records` (the CI
    store); a green check keeps its key in both."""
    if (VERDICTS / gate_key).is_file() or (
            records is not None and records[0].recorded(f"{STORE}/{gate_key}", records[1]) is not None):
        print(f"green before at {gate_key}: not checked again", flush=True)
        return 0
    code = check()
    if code == 0:
        VERDICTS.mkdir(parents=True, exist_ok=True)
        (VERDICTS / gate_key).touch()
        if records is not None:
            records[0].written(f"{STORE}/{gate_key}", records[1], b"{}")
    return code


def environment(**given: str) -> dict[str, str]:
    """This process's environment without its words to the Rust tools (`UNSET`), `given` beside it, and
    Cargo's builds outside the checkout (`TARGET`, where CARGO_TARGET_DIR names none), so no gate's key reads
    another's build."""
    return {**{name: value for name, value in os.environ.items() if name not in UNSET},
            "CARGO_TARGET_DIR": os.environ.get("CARGO_TARGET_DIR") or str(TARGET), **given}


def ran(argv: Sequence[str], **given: str) -> int:
    """`argv`'s exit, run from the checkout's root in `environment(**given)`."""
    return subprocess.run(argv, cwd=ROOT, env=environment(**given)).returncode


def installed(gate: str) -> bool:
    """Whether `gate`'s tools are installed (`INSTALLS`), tried `INSTALL_TRIES` times: a download a release
    server failed (a GitHub 504 for Kani's bundle) is no red of the commit's."""
    for attempt in range(INSTALL_TRIES):
        if attempt:
            time.sleep(60 * attempt)
        if ran(INSTALLS[gate]) == 0 and (gate == "lean" or ran(FETCH) == 0):
            return True
    print(f"infra: {gate}'s tools were not installed in {INSTALL_TRIES} tries", flush=True)
    return False


def checked(gate: str, check: Callable[[], int]) -> int:
    """`check`'s exit once `gate`'s tools are installed, or `INFRA` where they could not be."""
    return check() if installed(gate) else INFRA


def crates() -> list[tuple[str, Path, bool]]:
    """The workspace's crates (rust/Cargo.toml's members): each its name, its directory, and whether it
    declares the `kani-pure` feature its harnesses build with (portable code, no SIMD intrinsic for Kani)."""
    held = []
    for member in tomllib.loads((ROOT / "rust/Cargo.toml").read_text())["workspace"]["members"]:
        manifest = tomllib.loads((ROOT / "rust" / member / "Cargo.toml").read_text())
        held.append((manifest["package"]["name"], ROOT / "rust" / member,
                     "kani-pure" in manifest.get("features", {})))
    return held


def shard_of(spelled: str) -> tuple[int, int]:
    """`--shard K/N`'s K and N, 1 <= K <= N."""
    index, _, count = spelled.partition("/")
    if not (index.isdigit() and count.isdigit() and 1 <= int(index) <= int(count)):
        raise argparse.ArgumentTypeError(f"--shard takes K/N with 1 <= K <= N, not {spelled!r}")
    return int(index), int(count)


def bounded(argv: Sequence[str], cwd: Path, until: float) -> int | None:
    """`argv`'s exit, run offline (`OFFLINE`) from `cwd` in a process group of its own, its output passed
    on; or None where it ran past `until` (a `time.monotonic` instant). However it ends, past its time or
    interrupted (Ctrl-C) among them, its whole group is killed and reaped: a compiler or solver it started
    goes with it, and an interruption is raised on. It and all it starts are the kernel's first to kill out of
    memory (`OOM_FIRST`), never the runner that waits on them: a solver past the machine's memory ends its
    gate red, its harness named in its output (2026-12-17: a Kani shard's solver took GitHub's runner down
    with it, three runs running)."""
    process = subprocess.Popen(["sh", "-c", OOM_FIRST, "sh", *argv], cwd=cwd, env=environment(**OFFLINE),
                               start_new_session=True)
    try:
        return process.wait(timeout=max(0.0, until - time.monotonic()))
    except subprocess.TimeoutExpired:
        print(f"{shlex.join(argv)} ran past its time: its process group killed", flush=True)
        return None
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def listed(crate: Path, until: float) -> list[str] | None:
    """Every Kani harness of the crate at `crate`, contracts' among them, as Kani's own compiler finds them
    (`cargo kani list --format json`, which takes no package, features or manifest but the crate's where it
    runs, and writes its kani-list.json there: one list at a time on this machine, `LISTING` held, the file
    read and gone before the next, so shards run at once each read their own), with the unstable features
    the workspace's Kani metadata enables (`[workspace.metadata.kani.unstable]`, which a run over the
    crate's own manifest does not read: a `kani::stub` needs `stubbing`); None where Kani could not list
    them by `until`."""
    metadata = tomllib.loads((ROOT / "rust/Cargo.toml").read_text()).get("workspace", {}).get("metadata", {})
    unstable = [word for name, on in metadata.get("kani", {}).get("unstable", {}).items() if on
                for word in ("-Z", name)]
    LISTING.parent.mkdir(parents=True, exist_ok=True)
    out = crate / "kani-list.json"
    with LISTING.open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        try:
            kani = ["sh", str(ROOT / "tools/kani.sh"), "list", "--format", "json", *unstable]
            if bounded(kani, crate, until) != 0:
                return None
            found = json.loads(out.read_text())
        finally:
            out.unlink(missing_ok=True)
    return [name for kind in ("standard-harnesses", "contract-harnesses")
            for names in found[kind].values() for name in names]


def verified(index: int, count: int) -> int:
    """Kani over shard `index` of `count`: of every harness of every crate as Kani lists it (`listed`), sorted
    by crate and path, each `count`-th from the index-th, a crate's share in one run of tools/kani.sh over the
    workspace's manifest (whose `workspace.metadata.kani` Kani reads) by their exact names, with the crate's
    `kani-pure` feature where it declares one. Red where Kani fails or cannot list, or where the shard outruns
    `KANI_SECONDS` or the suite's own deadline (DEW_SUITE_DEADLINE): a harness CI cannot verify in its time
    is the commit's to make smaller."""
    until = time.monotonic() + KANI_SECONDS
    if deadline := os.environ.get("DEW_SUITE_DEADLINE"):
        until = min(until, time.monotonic() + float(deadline) - time.time() - 60)
    if not installed("kani"):
        return INFRA
    every = []
    for crate in crates():
        if (names := listed(crate[1], until)) is None:
            print(f"{crate[0]}: Kani could not list its harnesses", flush=True)
            return 1
        every += [(crate, name) for name in names]
    share = sorted(every)[index - 1::count]
    print(f"kani shard {index}/{count}: {len(share)} of {len(every)} harnesses", flush=True)
    for name, _, pure in dict.fromkeys(crate for crate, _ in share):
        wanted = [harness for crate, harness in share if crate[0] == name]
        print(f"kani: {name}: verifying {', '.join(wanted)}", flush=True)
        code = bounded(["sh", "tools/kani.sh", "--manifest-path", "rust/Cargo.toml", "-p", name,
                        *(["--features", "kani-pure"] if pure else []), "--exact",
                        *[word for harness in wanted for word in ("--harness", harness)]], ROOT, until)
        if code is None:
            print(f"{name}: Kani ran past the shard's time verifying {', '.join(wanted)}", flush=True)
            return 1
        if code != 0:
            return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    gates = parser.add_subparsers(dest="gate", required=True)
    gates.add_parser("test", help="cargo test over the workspace, warnings denied")
    miri = gates.add_parser("miri", help="tools/miri.sh's tests of the crates named")
    miri.add_argument("-p", dest="crates", action="append", required=True,
                      help="a crate whose unsafe code Miri runs")
    miri.add_argument("--miriflags", default="", help="MIRIFLAGS, as --miriflags=-Zmiri-disable-isolation")
    gates.add_parser("lean", help="tools/aeneas_lean.sh: the extraction compared, the proofs built")
    gates.add_parser("kani", help="a shard of every Kani harness").add_argument(
        "--shard", type=shard_of, required=True, help="K/N: the K-th of N shards")
    gates.add_parser("keys", help="each rust gate of tools/check_gates, its key and family, as JSON")
    given = sys.argv[1:] if argv is None else list(argv)
    args = parser.parse_args(given)
    if args.gate == "keys":
        print(json.dumps(keys(ROOT)))
        return 0
    checks: dict[str, Callable[[], int]] = {
        "test": lambda: checked("test", lambda: ran(
            ["sh", "tools/rust_toolchain.sh", "cargo", "test", "--manifest-path", "rust/Cargo.toml",
             "--workspace", "--locked"], RUSTFLAGS="-D warnings", **OFFLINE)),
        "miri": lambda: checked("miri", lambda: ran(
            ["sh", "tools/miri.sh", "test", "--manifest-path", "rust/Cargo.toml",
             *[word for crate in args.crates for word in ("-p", crate)]],
            MIRIFLAGS=args.miriflags, **OFFLINE)),
        "lean": lambda: checked("lean", lambda: ran(["sh", "tools/aeneas_lean.sh", "--check"], **OFFLINE)),
        "kani": lambda: verified(*args.shard),
    }
    return gated(key(ROOT, given), checks[args.gate], store())


if __name__ == "__main__":
    sys.exit(main())
