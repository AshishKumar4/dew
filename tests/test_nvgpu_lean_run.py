"""tools/nvgpu_lean_run.sh's install of the pinned nvgpu-lean bundle into a cache that tasks on several
machines share at once, and of the cuda12 lock's cuDNN into this machine's own cache."""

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


CUDNN = ("nvidia-cudnn-cu12=={version} ; sys_platform == 'linux' \\\n"
         "    --hash=sha256:06e9b0026f3bad97d2b58666330fabec04fe1672f776661ecb0ce0029c27f142\n"
         "    # via jax-cuda12-plugin\n")
"""The cuda12 lock's cuDNN entry, as uv's export writes it: its hashes, then the line saying what needs it."""


def checkout(tmp_path: Path, version: str = "9.27.0.42") -> tuple[Path, dict[str, str]]:
    """A checkout holding tools/nvgpu_lean_run.sh and a cuda12 lock whose cuDNN is `version`, and the
    environment it runs in: this machine's cache under `tmp_path`, and a stand-in uv on the PATH that lays out
    the wheel it is asked for (nvidia/cudnn/lib) and logs each call (uv.log) with its requirements
    (uv-<n>.txt)."""
    tools, locks, bin_ = tmp_path / "tools", tmp_path / "locks", tmp_path / "bin"
    for made in (tools, locks, bin_):
        made.mkdir(exist_ok=True)
    shutil.copy(Path(__file__).parents[1] / "tools/nvgpu_lean_run.sh", tools)
    neighbours = "absl-py==2.5.1 \\\n    --hash=sha256:00\n", "numpy==2.3.0 \\\n    --hash=sha256:11\n"
    (locks / "cuda12.txt").write_text(neighbours[0] + CUDNN.format(version=version) + neighbours[1])
    (bin_ / "uv").write_text(f"""#!/bin/sh
echo "$@" >> {tmp_path}/uv.log
while [ $# -gt 0 ]; do case "$1" in --target) target=$2; shift ;; -r) req=$2; shift ;; esac; shift; done
cp "$req" {tmp_path}/uv-$(wc -l < {tmp_path}/uv.log).txt
mkdir -p "$target/nvidia/cudnn/lib" && : > "$target/nvidia/cudnn/lib/libcudnn.so.9"
""")
    (bin_ / "uv").chmod(0o755)
    environ = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "XDG_CACHE_HOME": str(tmp_path / "home"),
               "NVGPU_LEAN_TOOLS": str(tmp_path / "cuda")}
    environ.pop("NVGPU_LEAN_HOME", None)
    return tools / "nvgpu_lean_run.sh", environ


def test_a_bundle_another_machine_published_first_is_kept_and_the_task_runs(tmp_path):
    """Two tasks sharing the cache both find the bundle absent and fetch it; the one whose publish (a rename)
    comes second keeps the first one's whole bundle, drops its own copy and runs its command."""
    tgz = bundle({"accel.sh": "export FROM_ACCEL=first\n", "env.sh": "export FROM_ENV=first\n"})
    sha = hashlib.sha256(tgz).hexdigest()
    script, environ = checkout(tmp_path)
    pin = f'{{"url": "https://example.invalid/b.tgz", "sha256": "{sha}"}}'
    (script.parent / "nvgpu_lean.json").write_text(pin)
    (tmp_path / "b.tgz").write_bytes(tgz)
    cache = tmp_path / "cache"
    published = cache / f"bundle-{sha[:12]}"
    # The fetch (curl) during which the other task publishes its bundle first: the same release, whole.
    bin_ = tmp_path / "bin"
    (bin_ / "curl").write_text(f"""#!/bin/sh
while [ "$1" != -o ]; do shift; done
cp {tmp_path}/b.tgz "$2"
mkdir {tmp_path}/other && tar xzf {tmp_path}/b.tgz -C {tmp_path}/other && mv -T {tmp_path}/other {published}
""")
    (bin_ / "curl").chmod(0o755)
    environ["NVGPU_LEAN_CACHE"] = str(cache)
    ran = subprocess.run(["bash", str(script), "sh", "-c", "echo $FROM_ACCEL $FROM_ENV"],
                         env=environ, capture_output=True, text=True, check=False)
    assert ran.returncode == 0, ran.stderr
    assert ran.stdout.split() == ["first", "first"]
    assert sorted(path.name for path in cache.iterdir()) == [published.name]


def test_the_cuda12_locks_cudnn_is_installed_once_a_machine_first_on_the_library_path_and_anew_for_a_new_pin(
        tmp_path):
    """The emulated task's environment, the CPU lock's, holds no cuDNN, which XLA's convolutions need: the
    runner installs the cuda12 lock's own entry, its hashes required, into this machine's cache once, and its
    command finds the libraries first on its library path; a lock that pins another cuDNN installs that one
    beside it."""
    home = tmp_path / "bundle"
    home.mkdir()
    (home / "accel.sh").write_text("")
    (home / "env.sh").write_text("")

    def ran(version: str) -> str:
        script, environ = checkout(tmp_path, version)
        environ.update(NVGPU_LEAN_HOME=str(home), NVGPU_LEAN_CACHE=str(tmp_path / "cache"),
                       LD_LIBRARY_PATH="/elsewhere")
        done = subprocess.run(["bash", str(script), "sh", "-c", "echo $LD_LIBRARY_PATH"], env=environ,
                              capture_output=True, text=True, check=False)
        assert done.returncode == 0, done.stderr
        return done.stdout.strip()

    first, again, bumped = ran("9.27.0.42"), ran("9.27.0.42"), ran("9.29.0.40")
    calls = (tmp_path / "uv.log").read_text().splitlines()
    assert len(calls) == 2, calls
    assert all("--no-deps" in call and "--require-hashes" in call for call in calls), calls
    assert (tmp_path / "uv-1.txt").read_text() == CUDNN.format(version="9.27.0.42").split("    #")[0]
    assert first == again and first.endswith(":/elsewhere") and bumped != first
    for path in (first, bumped):
        lib = Path(path.split(":")[0])
        assert lib.is_relative_to(tmp_path / "home") and (lib / "libcudnn.so.9").is_file(), path
