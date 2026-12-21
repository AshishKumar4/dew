"""JAX-free, NumPy-free CLI over `_rime`'s `RIMEDER1` verdict verifier.

Lives at top level beside `_rime` so `python -m _rime_store verify ...` never runs
`dew/__init__.py` (which imports `dew._cache` and `jax`).
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from collections.abc import Sequence
from pathlib import Path

import rime as _rime

_JSON_VERDICT_STEM_RE = re.compile(r"[0-9a-f]{40}")
_BIN_VERDICT_STEM_RE = re.compile(r"[0-9a-f]{64}")


def verify_verdict_path(raw_path: str) -> tuple[bool, str | None]:
    """Validates one verdict path (`verdicts/<64-hex>.bin` or `verdicts/<40-hex>.json`) via `_rime`."""
    path = Path(raw_path)
    if path.parent.name != "verdicts":
        return False, "not a verdict"
    if path.suffix == ".bin":
        if _BIN_VERDICT_STEM_RE.fullmatch(path.stem) is None:
            return False, "not a verdict"
    elif path.suffix == ".json":
        if _JSON_VERDICT_STEM_RE.fullmatch(path.stem) is None:
            return False, "not a verdict"
    else:
        return False, "not a verdict"
    if _rime.algebra_store_verify_verdict_file(path.stem, raw_path):
        return True, None
    return False, "invalid verdict"


def _read_nul_paths() -> list[str]:
    raw = sys.stdin.buffer.read()
    if not raw:
        return []
    parts = raw.split(b"\0")
    if parts and parts[-1] == b"":
        parts.pop()
    return [os.fsdecode(part) for part in parts]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="_rime_store")
    subparsers = parser.add_subparsers(dest="command", required=True)
    verify = subparsers.add_parser("verify", help="Verify RIMEDER1 verdict files")
    verify.add_argument(
        "-z",
        "--null",
        action="store_true",
        help="Read NUL-delimited file paths from stdin",
    )
    verify.add_argument("paths", nargs="*", help="Verdict file paths to verify")
    subparsers.add_parser("limit", help="Print maximum verdict frame size in bytes")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "limit":
        sys.stdout.write(f"{_rime.ALGEBRA_MAX_VERDICT_BYTES}\n")
        sys.stdout.flush()
        return 0
    paths: list[str] = list(args.paths)
    if args.null:
        paths.extend(_read_nul_paths())
    out = sys.stdout
    for raw_path in paths:
        if "\n" in raw_path or "\r" in raw_path or "\t" in raw_path:
            sys.stderr.write(f"_rime_store: path contains control whitespace: {raw_path!r}\n")
            return 2
        ok, reason = verify_verdict_path(raw_path)
        if ok:
            out.write(f"ok\t{raw_path}\n")
        else:
            out.write(f"bad\t{raw_path}\t{reason}\n")
    out.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
