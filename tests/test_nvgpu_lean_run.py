"""tools/nvgpu_lean_run.sh's install of the pinned nvgpu-lean bundle into a cache that tasks on several
machines share at once."""

import hashlib
import io
import os
import shutil
import subprocess
import tarfile
from pathlib import Path


def bundle(files: dict[str, str]) -> bytes:
    """A gzipped tarball of `files` under nvgpu-lean/, as the pinned release lays its bundle out."""
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as tar:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(f"nvgpu-lean/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return out.getvalue()


def test_a_bundle_another_machine_published_first_is_kept_and_the_task_runs(tmp_path):
    """Two tasks sharing the cache both find the bundle absent and fetch it; the one whose publish (a rename)
    comes second keeps the first one's whole bundle, drops its own copy and runs its command."""
    tgz = bundle({"accel.sh": "export FROM_ACCEL=first\n", "env.sh": "export FROM_ENV=first\n"})
    sha = hashlib.sha256(tgz).hexdigest()
    tools = tmp_path / "tools"
    tools.mkdir()
    shutil.copy(Path(__file__).parents[1] / "tools/nvgpu_lean_run.sh", tools)
    (tools / "nvgpu_lean.json").write_text(f'{{"url": "https://example.invalid/b.tgz", "sha256": "{sha}"}}')
    (tmp_path / "b.tgz").write_bytes(tgz)
    cache = tmp_path / "cache"
    published = cache / f"bundle-{sha[:12]}"
    # The fetch (curl) during which the other task publishes its bundle first: the same release, whole.
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "curl").write_text(f"""#!/bin/sh
while [ "$1" != -o ]; do shift; done
cp {tmp_path}/b.tgz "$2"
mkdir {tmp_path}/other && tar xzf {tmp_path}/b.tgz -C {tmp_path}/other && mv -T {tmp_path}/other {published}
""")
    (bin_ / "curl").chmod(0o755)
    environ = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "NVGPU_LEAN_CACHE": str(cache),
               "NVGPU_LEAN_TOOLS": str(tmp_path / "cuda")}
    environ.pop("NVGPU_LEAN_HOME", None)
    ran = subprocess.run(["bash", str(tools / "nvgpu_lean_run.sh"), "sh", "-c", "echo $FROM_ACCEL $FROM_ENV"],
                         env=environ, capture_output=True, text=True, check=False)
    assert ran.returncode == 0, ran.stderr
    assert ran.stdout.split() == ["first", "first"]
    assert sorted(path.name for path in cache.iterdir()) == [published.name]
