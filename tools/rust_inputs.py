"""Canonical input sets for Rust native extension builds and Rime verification gates (rows 17586, 17704).

One source of truth feeding:
- `tools/build_rust.sh` (local mirror key via `extension-digest` and `sync_tree.py` exclusions via `sync-except`),
- `tools/armada/digests.py` (`NATIVE_BUILD` / `native_build()` result-cache keys for `_rime.abi3.so`),
- `tools/rust_gates.py` (Cargo gates `test`/`miri`/`kani` vs Lean proof gate `lean`), and
- `.github/workflows/train-gha.yml` (push warmer paths and `rust-artifacts` cache key).

`rust/lean/` holds Lean 4 proofs that never enter Cargo compilation of `_rime.abi3.so`; `licenses/highs-LICENSE`
is read verbatim by `rust/crates/rime-highs/build.rs`.
"""

import hashlib
import os
import stat
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

RUST_ROOT = "rust"
CARGO_EXCLUDED_SUBDIRS = ("target", "lean")
"""Top-level directories under `rust/` excluded from Cargo builds and extension cache keys."""
CARGO_EXCLUDED_DIR_NAMES = ("target", "__pycache__")
"""Directory names excluded at any depth under Cargo build inputs (`iter_files`, `sync_tree`, sdist)."""
CARGO_EXCLUDED_SUFFIXES = (".pyc", ".pyo")
"""File suffixes excluded at any depth under Cargo build inputs (ignored Python bytecode)."""
CARGO_EXTRA_FILES = ("rust-toolchain.toml", "licenses/highs-LICENSE")
"""Repository files outside `rust/` read by Cargo / `build.rs` when compiling the workspace."""
EXTENSION_TOOL_FILES = ("tools/build_rust.sh", "tools/sync_tree.py", "tools/rust_toolchain.sh",
                        "tools/rust_inputs.py")
"""Every script executed or read while building `src/_rime.abi3.so`."""
EXTENSION_BUILD = (RUST_ROOT, *CARGO_EXTRA_FILES, *EXTENSION_TOOL_FILES)
"""Complete inputs that determine `src/_rime.abi3.so` (`digests.native_build` and `tools/build_rust.sh`)."""
GATE_CARGO_COMMON = (RUST_ROOT, *CARGO_EXTRA_FILES, "tools/rust_toolchain.sh", "tools/rust_gates.py",
                     "tools/rust_inputs.py")
"""Inputs shared by every Cargo-based Rust gate (`test`, `miri`, `kani`), excluding `rust/lean/`."""
LEAN_PATHS = ("rust/lean",)
"""Inputs read only by the Lean 4 proof gate (`tools/rust_gates.py lean`)."""
_CHUNK_BYTES = 1 << 16


def git_cargo_pathspecs(paths: tuple[str, ...], *, include_lean: bool = False) -> tuple[str, ...]:
    """`paths` with git pathspec exclusions for build outputs (`rust/lean` unless `include_lean=True`,
    and `CARGO_EXCLUDED_DIR_NAMES` / `CARGO_EXCLUDED_SUFFIXES` at any depth)."""
    top_excluded = () if include_lean else tuple(s for s in CARGO_EXCLUDED_SUBDIRS if s not in CARGO_EXCLUDED_DIR_NAMES)
    exclusions = tuple(f":!{RUST_ROOT}/{sub}" for sub in top_excluded) if RUST_ROOT in paths else ()
    deep = (
        *(f":(exclude,glob)**/{name}/**" for name in CARGO_EXCLUDED_DIR_NAMES),
        *(f":(exclude,glob)**/*{suffix}" for suffix in CARGO_EXCLUDED_SUFFIXES),
    )
    return (*paths, *exclusions, *deep)


def _raise_walk_error(exc: OSError) -> None:
    raise exc


def iter_files(root: Path, paths: tuple[str, ...], *, exclude_rust_subdirs: bool = True) -> Iterator[Path]:
    """Yield files under `root` belonging to `paths` in deterministic sorted order, pruning excluded
    subdirectories (`rust/target`, `rust/lean`, and any nested `target`) BEFORE descending. Missing
    optional root entries are skipped; inaccessible directories or broken inputs raise `OSError`."""
    excluded = set(CARGO_EXCLUDED_SUBDIRS) if exclude_rust_subdirs else set()
    for name in paths:
        target = root / name
        try:
            os.lstat(target)
        except FileNotFoundError:
            continue
        st = os.stat(target)
        if stat.S_ISREG(st.st_mode):
            yield target
            continue
        if not stat.S_ISDIR(st.st_mode):
            continue
        for dirpath, dirnames, filenames in os.walk(target, followlinks=False, onerror=_raise_walk_error):
            current = Path(dirpath)
            at_rust_root = name == RUST_ROOT and current == target
            dirnames[:] = sorted(
                d for d in dirnames
                if d not in CARGO_EXCLUDED_DIR_NAMES and not (at_rust_root and d in excluded)
            )
            for fname in sorted(filenames):
                if fname.endswith(CARGO_EXCLUDED_SUFFIXES):
                    continue
                candidate = current / fname
                if stat.S_ISREG(os.stat(candidate).st_mode):
                    yield candidate


def extension_digest(root: Path = Path(".")) -> bytes:
    """Stream-hash every file in `EXTENSION_BUILD` under `root` (pruning `CARGO_EXCLUDED_SUBDIRS` before
    descent)."""
    digest = hashlib.sha256()
    for path in iter_files(root, EXTENSION_BUILD, exclude_rust_subdirs=True):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        with path.open("rb") as fh:
            while chunk := fh.read(_CHUNK_BYTES):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.digest()


WORKFLOW_PATH = Path(".github/workflows/train-gha.yml")
MANIFEST_PATH = Path("MANIFEST.in")
_WORKFLOW_BEGIN = "# BEGIN rust_inputs.gha_extension_globs (sync via: python3 tools/rust_inputs.py sync-workflow)"
_WORKFLOW_END = "# END rust_inputs.gha_extension_globs"
_MANIFEST_BEGIN = "# BEGIN rust_inputs.EXTENSION_BUILD (sync via: python3 tools/rust_inputs.py sync-manifest)"
_MANIFEST_END = "# END rust_inputs.EXTENSION_BUILD"


def gha_extension_globs() -> tuple[str, ...]:
    """GitHub Actions `push.paths` trigger patterns matching `EXTENSION_BUILD` exactly."""
    return (
        f"{RUST_ROOT}/**",
        *(f"!{RUST_ROOT}/{sub}/**" for sub in CARGO_EXCLUDED_SUBDIRS if sub != "target"),
        *CARGO_EXTRA_FILES,
        *EXTENSION_TOOL_FILES,
    )


def _replace_marked_block(text: str, begin_marker: str, end_marker: str, body: list[str]) -> str:
    lines = text.splitlines(keepends=True)
    begin = next((i for i, line in enumerate(lines) if line.strip() == begin_marker), None)
    end = next((i for i, line in enumerate(lines) if line.strip() == end_marker), None)
    if begin is None or end is None or end <= begin:
        raise ValueError(f"missing {begin_marker!r} .. {end_marker!r} markers")
    indent = lines[begin][: len(lines[begin]) - len(lines[begin].lstrip(" "))]
    rendered = [f"{indent}{entry}\n" for entry in body]
    return "".join((*lines[: begin + 1], *rendered, *lines[end:]))


def render_workflow_paths(text: str) -> str:
    """Rewrite the generated extension trigger-path block in `.github/workflows/train-gha.yml` from
    `gha_extension_globs()`, preserving surrounding lines and indentation."""
    entries = [f"- '{glob}'" if glob.startswith("!") else f"- {glob}" for glob in gha_extension_globs()]
    return _replace_marked_block(text, _WORKFLOW_BEGIN, _WORKFLOW_END, entries)


def render_manifest(text: str) -> str:
    """Rewrite the generated Rust source-package block in `MANIFEST.in` from `EXTENSION_BUILD`,
    `CARGO_EXCLUDED_SUBDIRS`, `CARGO_EXCLUDED_DIR_NAMES`, and `CARGO_EXCLUDED_SUFFIXES` (rows 17987, 18814)."""
    top_only = tuple(s for s in CARGO_EXCLUDED_SUBDIRS if s not in CARGO_EXCLUDED_DIR_NAMES)
    entries = [
        f"graft {RUST_ROOT}",
        *(f"prune {RUST_ROOT}/{sub}" for sub in top_only),
        *(f"prune {RUST_ROOT}/**/{name}" for name in CARGO_EXCLUDED_DIR_NAMES),
        "global-exclude " + " ".join(f"*{s}" for s in CARGO_EXCLUDED_SUFFIXES),
        "include " + " ".join((*CARGO_EXTRA_FILES, *EXTENSION_TOOL_FILES)),
    ]
    return _replace_marked_block(text, _MANIFEST_BEGIN, _MANIFEST_END, entries)


def _sync_file(target: Path, renderer: Callable[[str], str]) -> None:
    current = target.read_text()
    updated = renderer(current)
    if updated != current:
        target.write_text(updated)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "extension-digest":
        print(extension_digest(Path(".")).hex())
    elif cmd == "sync-except":
        print("\n".join(CARGO_EXCLUDED_SUBDIRS))
    elif cmd == "sync-args":
        args = [
            *(f"--except\n{sub}" for sub in CARGO_EXCLUDED_SUBDIRS),
            *(f"--exclude-dir\n{name}" for name in CARGO_EXCLUDED_DIR_NAMES),
            *(f"--exclude-suffix\n{suffix}" for suffix in CARGO_EXCLUDED_SUFFIXES),
        ]
        print("\n".join(args))
    elif cmd == "sync-workflow":
        _sync_file(Path(sys.argv[2]) if len(sys.argv) > 2 else WORKFLOW_PATH, render_workflow_paths)
    elif cmd == "sync-manifest":
        _sync_file(Path(sys.argv[2]) if len(sys.argv) > 2 else MANIFEST_PATH, render_manifest)
    else:
        raise SystemExit(
            "usage: rust_inputs.py <extension-digest|sync-except|sync-args|sync-workflow|sync-manifest [path]>"
        )
