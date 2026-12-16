"""tools/nvgpu_lean_run.sh's install of the pinned nvgpu-lean bundle into a cache that tasks on several
machines share at once, and of its CUDA plugin's cuDNN into this machine's own cache where the environment
lacks it."""

import hashlib
import io
import os
import shutil
import subprocess
import sys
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


def installed(site: Path, name: str, version: str, files: tuple[str, ...] = ()) -> None:
    """Distribution `name` at `version` in `site`, as a wheel installs it: its .dist-info's METADATA and the
    RECORD of its `files`, which it lays out empty."""
    info = site / f"{name.replace('-', '_')}-{version}.dist-info"
    info.mkdir(parents=True, exist_ok=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    (info / "RECORD").write_text("".join(f"{file},,\n" for file in files))
    for file in files:
        (site / file).parent.mkdir(parents=True, exist_ok=True)
        (site / file).touch()


def checkout(tmp_path: Path, version: str = "9.27.0.42",
             distributions: tuple[str, ...] = ("jax-cuda12-plugin",)) -> tuple[Path, dict[str, str]]:
    """A checkout holding tools/nvgpu_lean_run.sh and a cuda12 lock whose cuDNN is `version`, and the
    environment it runs in: an interpreter of its own whose packages are `distributions` alone (the CPU lock's
    CUDA 12 plugin by default), this machine's cache under `tmp_path`, and a stand-in uv on the PATH that lays
    out the wheel it is asked for (its libraries under nvidia/cudnn/lib, recorded) and logs each call (uv.log)
    with its requirements (uv-<n>.txt)."""
    tools, locks, bin_, env = tmp_path / "tools", tmp_path / "locks", tmp_path / "bin", tmp_path / "env"
    for made in (tools, locks, bin_):
        made.mkdir(exist_ok=True)
    if not env.exists():
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(env)], check=True)
    site, = env.glob("lib/python*/site-packages")
    for name in distributions:
        installed(site, name, "1")
    shutil.copy(Path(__file__).parents[1] / "tools/nvgpu_lean_run.sh", tools)
    neighbours = "absl-py==2.5.1 \\\n    --hash=sha256:00\n", "numpy==2.3.0 \\\n    --hash=sha256:11\n"
    (locks / "cuda12.txt").write_text(neighbours[0] + CUDNN.format(version=version) + neighbours[1])
    (bin_ / "uv").write_text(f"""#!/bin/sh
echo "$@" >> {tmp_path}/uv.log
while [ $# -gt 0 ]; do case "$1" in --target) target=$2; shift ;; -r) req=$2; shift ;; esac; shift; done
cp "$req" {tmp_path}/uv-$(wc -l < {tmp_path}/uv.log).txt
spec=$(head -1 "$req" | cut -d' ' -f1)
name=${{spec%%==*}}
info="$target/$(echo "$name" | tr - _)-${{spec#*==}}.dist-info"
mkdir -p "$target/nvidia/cudnn/lib" "$info" && : > "$target/nvidia/cudnn/lib/libcudnn.so.9"
printf 'Metadata-Version: 2.1\\nName: %s\\nVersion: %s\\n' "$name" "${{spec#*==}}" > "$info/METADATA"
echo 'nvidia/cudnn/lib/libcudnn.so.9,,' > "$info/RECORD"
""")
    (bin_ / "uv").chmod(0o755)
    environ = {**os.environ, "PATH": f"{bin_}:{env / 'bin'}:{os.environ['PATH']}",
               "XDG_CACHE_HOME": str(tmp_path / "home"), "NVGPU_LEAN_TOOLS": str(tmp_path / "cuda")}
    for name in ("NVGPU_LEAN_HOME", "PYTHONPATH", "VIRTUAL_ENV"):
        environ.pop(name, None)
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


def runs_with(tmp_path: Path, distributions: tuple[str, ...]) -> str:
    """The library path the runner gives its command in an environment of `distributions` (each installed with
    a cuDNN library where it is a cuDNN wheel), the pinned bundle in place."""
    home = tmp_path / "bundle"
    home.mkdir(exist_ok=True)
    (home / "accel.sh").write_text("")
    (home / "env.sh").write_text("")
    script, environ = checkout(tmp_path, distributions=())
    site, = (tmp_path / "env").glob("lib/python*/site-packages")
    for name in distributions:
        cudnn = name.startswith("nvidia-cudnn")
        lib = (f"nvidia/{name.rpartition('-')[2]}/lib/libcudnn.so.9",) if cudnn else ()
        installed(site, name, "9.27.0.42", lib)
    environ.update(NVGPU_LEAN_HOME=str(home), NVGPU_LEAN_CACHE=str(tmp_path / "cache"),
                   LD_LIBRARY_PATH="/elsewhere")
    done = subprocess.run(["bash", str(script), "sh", "-c", "echo $LD_LIBRARY_PATH"], env=environ,
                          capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def test_a_cuda13_environment_runs_on_its_own_cudnn_and_installs_none(tmp_path):
    """The main tier's emulated runs on a Colab L4 run in the cuda13 lock's environment, which installs cuDNN
    with its plugin: the runner adds no other (row 17097: the cuda12 wheel first on the path aborted XLA)."""
    assert runs_with(tmp_path, ("jax-cuda13-plugin", "nvidia-cudnn-cu13")) == "/elsewhere"
    assert not (tmp_path / "uv.log").exists()


def test_a_cuda12_plugin_beside_a_cuda13_cudnn_is_given_its_own(tmp_path):
    """Another CUDA's cuDNN in reach (a host's, through system site packages) is not the plugin's: the runner
    installs the cuda12 lock's entry and puts it first, as for an environment that has none."""
    path = runs_with(tmp_path, ("jax-cuda12-plugin", "nvidia-cudnn-cu13"))
    lib = Path(path.split(":")[0])
    assert path.endswith(":/elsewhere") and lib.is_relative_to(tmp_path / "home")
    assert (lib / "libcudnn.so.9").is_file()
    assert "nvidia-cudnn-cu12==9.27.0.42" in (tmp_path / "uv-1.txt").read_text()
