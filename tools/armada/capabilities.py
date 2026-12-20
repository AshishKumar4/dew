"""Pinned Git-tree capability reader shared by train CI (`dew-ops`) and GitHub Actions shards (row 17995).

Reads `tools/armada/capabilities.json` strictly as a regular blob from a pinned commit via `git ls-tree` and
`git cat-file` without opening candidate-controlled checkout paths or following symlinks outside the repo.
Standard library only so both Dew workflows and `dew-ops` supervisors can load this module directly by path.
"""

import json
import subprocess
import sys
from pathlib import Path

CAPABILITIES_PATH = "tools/armada/capabilities.json"


def gang_rust_ready(repo: Path, sha: str) -> bool:
    """Return True iff pinned commit `sha` in `repo` declares `gang_rust_ready == 1` in a regular blob at
    `tools/armada/capabilities.json`.

    Absence of the tree entry or absence of a supported integer opt-in means a legacy commit (returns False).
    A non-regular entry (symlink, tree, gitlink), Git read error, invalid UTF-8/JSON, non-object JSON, or
    non-integer/negative `gang_rust_ready` raises `OSError`, `subprocess.SubprocessError`, or `ValueError`.
    """
    listed = subprocess.run(
        ["git", "-C", str(repo), "ls-tree", sha, "--", CAPABILITIES_PATH],
        check=True, capture_output=True, text=True, timeout=30,
    ).stdout.splitlines()
    if not listed:
        return False
    if len(listed) != 1:
        raise ValueError(f"unexpected ls-tree output ({len(listed)} entries)")
    header, _, _ = listed[0].partition("\t")
    mode, kind, oid = header.split()
    if kind != "blob" or mode not in ("100644", "100755"):
        raise ValueError(f"must be a regular file blob, got {mode} {kind}")
    raw = subprocess.run(
        ["git", "-C", str(repo), "cat-file", "blob", oid],
        check=True, capture_output=True, timeout=30,
    ).stdout
    caps = json.loads(raw.decode("utf-8"))
    if not isinstance(caps, dict):
        raise ValueError("must contain a JSON object")
    if "gang_rust_ready" not in caps:
        return False
    val = caps["gang_rust_ready"]
    if type(val) is not int or val < 0:
        raise ValueError(f"gang_rust_ready must be a non-negative integer, got {val!r}")
    return val == 1


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "gang-rust-ready":
        raise SystemExit("usage: capabilities.py gang-rust-ready <repo> <sha>")
    print("true" if gang_rust_ready(Path(sys.argv[2]), sys.argv[3]) else "false")
