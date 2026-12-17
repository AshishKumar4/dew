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
import hashlib
import importlib.util
import json
import os
import platform
import re
import shlex
import subprocess
import sys
import threading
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
INSTALLS = {"test": ("sh", "tools/rust_toolchain.sh", "true"), "miri": ("sh", "tools/miri.sh", "--version"),
            "lean": ("sh", "tools/aeneas_lean.sh", "--setup"),
            "kani": ("sh", "tools/kani.sh", "--version")}
"""Each gate's tools installed, nothing checked: what it fetches over the network, apart from its check."""
INSTALL_TRIES = 3
"""How many times a gate's install is tried, a minute apart then two, before the gate is infrastructure's."""
INFRA = 75
"""A gate's exit where its tools could not be installed: EX_TEMPFAIL, infrastructure's, as Dew's gates say."""
HARNESS = re.compile(r"#\s*\[\s*kani\s*::\s*proof(?:_for_contract)?\b")
"""A Kani harness's attribute: `#[kani::proof]`, or a contract's `#[kani::proof_for_contract(...)]`."""
TOKEN = re.compile(rf"\bmod\s+(\w+)\s*[{{;]|[{{}}]|{HARNESS.pattern}|\bfn\s+(\w+)")
"""What `harnesses` reads of a crate's code: a module declared (inline where a brace opens it), a brace, a
harness's attribute, a function's name."""
MENTION = re.compile(r"kani\s*::\s*proof")
"""A mention of Kani's harness attribute in code, each of which must be a harness `harnesses` read."""
KANI_SECONDS = 50 * 60
"""A Kani shard's time, its build and every harness of its share: within train CI's hour for the job."""
CHECKING = re.compile(r"^Checking harness (\S+)\.\.\.$")
"""The line Kani prints as it starts verifying a harness, with its name."""
LITERAL = re.compile(
    r"//[^\n]*"  # a line comment
    r'|b?r(#*)"[\s\S]*?"\1'  # a raw string, its hashes matched
    r'|b?"(?:\\[\s\S]|[^"\\])*"'  # a string, its escapes skipped
    r"|b?'(?:\\(?:x[0-9a-fA-F]{2}|u\{[0-9a-fA-F]{1,6}\}|.)|[^\\'\n])'"  # a character, never a lifetime
)
"""Rust's line comments and literals, which `scrubbed` blanks (block comments, which nest, it reads apart)."""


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
    """This process's environment without its words to the Rust tools (`UNSET`), `given` beside it."""
    return {**{name: value for name, value in os.environ.items() if name not in UNSET}, **given}


def ran(argv: Sequence[str], **given: str) -> int:
    """`argv`'s exit, run from the checkout's root in `environment(**given)`."""
    return subprocess.run(argv, cwd=ROOT, env=environment(**given)).returncode


def installed(gate: str) -> bool:
    """Whether `gate`'s tools are installed (`INSTALLS`), tried `INSTALL_TRIES` times: a download a release
    server failed (a GitHub 504 for Kani's bundle) is no red of the commit's."""
    for attempt in range(INSTALL_TRIES):
        if attempt:
            time.sleep(60 * attempt)
        if ran(INSTALLS[gate]) == 0:
            return True
    print(f"infra: {gate}'s tools were not installed in {INSTALL_TRIES} tries", flush=True)
    return False


def checked(gate: str, check: Callable[[], int]) -> int:
    """`check`'s exit once `gate`'s tools are installed, or `INFRA` where they could not be."""
    return check() if installed(gate) else INFRA


def scrubbed(text: str) -> str:
    """Rust source `text` with its comments and its string, byte and character literals blanked, its lines
    kept, so what `harnesses` reads of it is code alone."""
    out = list(text)
    index = 0
    while index < len(text):
        if text.startswith("/*", index):
            depth, end = 1, index + 2
            while end < len(text) and depth:
                depth += 1 if text.startswith("/*", end) else -1 if text.startswith("*/", end) else 0
                end += 2 if text.startswith(("/*", "*/"), end) else 1
        elif (found := LITERAL.match(text, index)) is not None and not (
                text[index] in "br" and index and (text[index - 1].isalnum() or text[index - 1] == "_")):
            end = found.end()
        else:
            index += 1
            continue
        out[index:end] = [char if char == "\n" else " " for char in text[index:end]]
        index = end
    return "".join(out)


def harnesses(source: Path) -> list[str]:
    """Every Kani harness under the crate source directory `source` by its path from the crate's root, as Kani
    names it: its file's modules, the inline `mod`s around it, its `fn`'s name. A mention of `kani::proof`
    that is no harness's attribute on a `fn` (a `cfg_attr`'s, a macro's) refuses the crate, so no harness of
    it goes unverified unseen."""
    found, unread = [], []
    for path in sorted(source.rglob("*.rs")):
        parts = path.relative_to(source).with_suffix("").parts
        modules = [*parts[:-1], *([] if parts[-1] in ("lib", "main", "mod") else [parts[-1]])]
        code = scrubbed(path.read_text())
        inline: list[str | None] = []
        attributed: list[range] = []
        pending = None
        for token in TOKEN.finditer(code):
            if token.group(2) is not None:
                if pending is not None:
                    found.append("::".join([*modules, *filter(None, inline), token.group(2)]))
                    attributed.append(pending)
                pending = None
            elif HARNESS.fullmatch(token.group(0)):
                pending = range(*token.span())
            else:
                pending = None
                if token.group(0) == "}":
                    inline.pop()
                elif token.group(0).endswith("{"):
                    inline.append(token.group(1))
        unread += [f"{path}:{code.count(chr(10), 0, mention.start()) + 1}"
                   for mention in MENTION.finditer(code)
                   if not any(mention.start() in span for span in attributed)]
    if unread:
        raise SystemExit(f"rust_gates.py: a kani::proof is no harness on a fn: {', '.join(unread)}")
    return found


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


def verified(index: int, count: int) -> int:
    """Kani over shard `index` of `count`: of every harness of every crate, sorted by crate and path, each
    `count`-th from the index-th, a crate's share in one run of tools/kani.sh over the workspace's manifest
    (whose `workspace.metadata.kani` Kani reads), with the crate's `kani-pure` feature where it declares one.
    Red where Kani is, where it checked no harness of the share it was given, or where the share outran
    `KANI_SECONDS`: a harness CI cannot verify in its time is the commit's to make smaller."""
    every = sorted((crate, harness) for crate in crates() for harness in harnesses(crate[1] / "src"))
    share = every[index - 1::count]
    print(f"kani shard {index}/{count}: {len(share)} of {len(every)} harnesses", flush=True)
    if not share:
        return 0
    if not installed("kani"):
        return INFRA
    code, until = 0, time.monotonic() + KANI_SECONDS
    for name, _, pure in dict.fromkeys(crate for crate, _ in share):
        wanted = [harness for crate, harness in share if crate[0] == name]
        argv = ["sh", "tools/kani.sh", "--manifest-path", "rust/Cargo.toml", "-p", name,
                *(["--features", "kani-pure"] if pure else []), "--exact",
                *[word for harness in wanted for word in ("--harness", harness)]]
        process = subprocess.Popen(argv, cwd=ROOT, env=environment(), stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, errors="replace")
        assert process.stdout is not None
        ended = threading.Timer(max(0.0, until - time.monotonic()), process.kill)
        ended.start()
        checked: list[str] = []
        for line in process.stdout:
            print(line, end="", flush=True)
            if (started := CHECKING.match(line.rstrip("\n"))) is not None:
                checked.append(started.group(1))
        ended.cancel()
        if process.wait() != 0:
            code = 1
        if time.monotonic() >= until:
            where = checked[-1] if checked else "its build"
            print(f"{name}: Kani ran past the shard's {KANI_SECONDS} s in {where}", flush=True)
            return 1
        if unchecked := [harness for harness in wanted if harness not in checked]:
            print(f"{name}: Kani checked no {', '.join(unchecked)}", flush=True)
            code = 1
    return code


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
             "--workspace", "--locked"], RUSTFLAGS="-D warnings")),
        "miri": lambda: checked("miri", lambda: ran(
            ["sh", "tools/miri.sh", "test", "--manifest-path", "rust/Cargo.toml",
             *[word for crate in args.crates for word in ("-p", crate)]], MIRIFLAGS=args.miriflags)),
        "lean": lambda: checked("lean", lambda: ran(["sh", "tools/aeneas_lean.sh"])),
        "kani": lambda: verified(*args.shard),
    }
    return gated(key(ROOT, given), checks[args.gate], store())


if __name__ == "__main__":
    sys.exit(main())
