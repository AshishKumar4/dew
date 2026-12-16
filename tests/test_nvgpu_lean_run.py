"""tools/nvgpu_lean_run.sh's install of the pinned nvgpu-lean bundle into a cache that tasks on several
machines share at once, and of its CUDA plugin's cuDNN into this machine's own cache where the environment
lacks it."""

import base64
import hashlib
import importlib.metadata
import importlib.util
import io
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

from dew import _xla_flags as xla_flags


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


CUDNN = ("nvidia-cudnn-cu{major}=={version} ; sys_platform == 'linux' \\\n"
         "    --hash=sha256:06e9b0026f3bad97d2b58666330fabec04fe1672f776661ecb0ce0029c27f142\n"
         "    # via jax-cuda{major}-plugin\n")
"""A CUDA lock's cuDNN entry, as uv's export writes it: its hashes, then the line saying what needs it."""


def installed(site: Path, name: str, version: str, files: tuple[str, ...] = ()) -> None:
    """Distribution `name` at `version` in `site`, as a wheel installs it: its .dist-info's METADATA and the
    RECORD of its `files` with their hashes, each written holding the distribution's name (a later one at the
    same path replaces it, as a second wheel installed there does)."""
    info = site / f"{name.replace('-', '_')}-{version}.dist-info"
    info.mkdir(parents=True, exist_ok=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    content = f"{name}\n".encode()
    digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).rstrip(b"=").decode()
    (info / "RECORD").write_text("".join(f"{file},sha256={digest},{len(content)}\n" for file in files))
    for file in files:
        (site / file).parent.mkdir(parents=True, exist_ok=True)
        (site / file).write_bytes(content)


def checkout(tmp_path: Path, version: str = "9.27.0.42",
             distributions: tuple[str, ...] = ("jax-cuda12-plugin",)) -> tuple[Path, dict[str, str]]:
    """A checkout holding tools/nvgpu_lean_run.sh and cuda12 and cuda13 locks whose cuDNN is `version`, and
    the environment it runs in: an interpreter of its own whose packages are `distributions` alone (the CPU
    lock's CUDA 12 plugin by default), the user's cache unwritable (a file where it goes: a launch writes in
    its own caches alone, row 17205), and a stand-in uv on the PATH that opens its cache as uv does (the
    user's, unless told none or another), lays out the wheel it is asked for (its libraries under
    nvidia/cudnn/lib, recorded) and logs each call (uv.log) with its requirements (uv-<n>.txt)."""
    tools, locks, bin_, env = tmp_path / "tools", tmp_path / "locks", tmp_path / "bin", tmp_path / "env"
    for made in (tools, locks, bin_):
        made.mkdir(exist_ok=True)
    if not env.exists():
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(env)], check=True)
    site, = env.glob("lib/python*/site-packages")
    for name in distributions:
        installed(site, name, "1")
    for tool in ("nvgpu_lean_run.sh", "nvgpu_lean_cudnn.py"):
        shutil.copy(Path(__file__).parents[1] / "tools" / tool, tools)
    (tmp_path / "src/dew").mkdir(parents=True, exist_ok=True)
    shutil.copy(xla_flags.__file__, tmp_path / "src/dew")
    neighbours = "absl-py==2.5.1 \\\n    --hash=sha256:00\n", "numpy==2.3.0 \\\n    --hash=sha256:11\n"
    for major in (12, 13):
        (locks / f"cuda{major}.txt").write_text(
            neighbours[0] + CUDNN.format(major=major, version=version) + neighbours[1])
    (bin_ / "uv").write_text(f"""#!/bin/sh
echo "$@" >> {tmp_path}/uv.log
# uv's cache, as uv opens it: the user's (XDG_CACHE_HOME/uv) unless a command says none or another.
case " $* " in *" --no-cache "*|*" --cache-dir "*) ;; *) [ -n "${{UV_CACHE_DIR:-}}" ] ||
  mkdir -p "${{XDG_CACHE_HOME:-$HOME/.cache}}/uv" || exit 2 ;; esac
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
    (tmp_path / "user-cache").write_text("")
    environ = {**os.environ, "PATH": f"{bin_}:{env / 'bin'}:{os.environ['PATH']}",
               "XDG_CACHE_HOME": str(tmp_path / "user-cache"), "NVGPU_LEAN_TOOLS": str(tmp_path / "cuda")}
    for name in ("NVGPU_LEAN_HOME", "PYTHONPATH", "VIRTUAL_ENV", "UV_CACHE_DIR"):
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
    assert sorted(path.name for path in cache.iterdir() if "bundle" in path.name) == [published.name]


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
    entry = CUDNN.format(major=12, version="9.27.0.42")
    assert (tmp_path / "uv-1.txt").read_text() == entry.split("    #")[0]
    assert first == again and first.endswith(":/elsewhere") and bumped != first
    for path in (first, bumped):
        lib = Path(path.split(":")[0])
        assert lib.is_relative_to(tmp_path / "cache") and (lib / "libcudnn.so.9").is_file(), path


LIB, ENGINES = "nvidia/cudnn/lib/libcudnn.so.9", "nvidia/cudnn/lib/libcudnn_engines_precompiled.so.9"
"""Where each cuDNN wheel (cu12, cu13) lays its core library and one of its engines'."""

LOADER = ("import importlib, importlib.util, pathlib; m = importlib.import_module('nvidia.cudnn'); "
          "print(pathlib.Path(m.__path__[0]) / 'lib'); "
          "print(importlib.util.find_spec('nvidia.cublas') is not None)")
"""The library directory JAX's CUDA plugin preloads cuDNN from (jax_plugins' `_load`: nvidia.cudnn's first
path's lib/, loaded by absolute path), and whether a host's other nvidia package still imports."""


def loaded(tmp_path: Path, populate, inherited: str = "/elsewhere") -> tuple[str, Path, bool]:
    """In an environment of its own that `populate` lays out (given its site-packages, where a host's packages
    would be), the pinned bundle in place and `inherited` its library path: the library path the runner gives
    its command, the directory the plugin's preload takes cuDNN from, and whether nvidia.cublas imports."""
    home = tmp_path / "bundle"
    home.mkdir(exist_ok=True)
    (home / "accel.sh").write_text("")
    (home / "env.sh").write_text("")
    script, environ = checkout(tmp_path, distributions=())
    site, = (tmp_path / "env").glob("lib/python*/site-packages")
    populate(site)
    environ.update(NVGPU_LEAN_HOME=str(home), NVGPU_LEAN_CACHE=str(tmp_path / "cache"),
                   LD_LIBRARY_PATH=inherited)
    command = ["sh", "-c", 'echo "$LD_LIBRARY_PATH"; python3 -c "$0"', LOADER]
    done = subprocess.run(["bash", str(script), *command], env=environ, capture_output=True, text=True,
                          check=False)
    assert done.returncode == 0, done.stderr
    path, preload, cublas = done.stdout.split()
    return path, Path(preload), cublas == "True"


def linked(site: Path, files: tuple[str, ...], cache: Path) -> None:
    """`files` of `site` moved into `cache` and linked back in place, as `uv --link-mode=symlink` installs."""
    cache.mkdir(exist_ok=True)
    for file in files:
        (site / file).replace(cache / Path(file).name)
        (site / file).symlink_to(cache / Path(file).name)


def test_a_cuda13_environment_runs_on_its_own_cudnn_first_on_both_paths(tmp_path):
    """The main tier's emulated runs on a Colab L4 run in the cuda13 lock's environment, which installs cuDNN
    with its plugin (its files linked from uv's cache or not): the plugin preloads that one, and its directory
    goes ahead of an inherited one holding the cuda12 libraries on the library path, which the core looks up
    its engines on before its own directory (row 17097: cuda12 engines beside a cuda13 core aborted XLA's
    compile); nothing is installed."""
    foreign = tmp_path / "foreign"
    installed(foreign, "nvidia-cudnn-cu12", "9.27.0.42", (LIB, ENGINES))

    def populate(site):
        installed(site, "jax-cuda13-plugin", "1")
        installed(site, "nvidia-cudnn-cu13", "9.27.0.42", (LIB, ENGINES))
        linked(site, (LIB, ENGINES), tmp_path / "uv-cache")

    inherited = str(foreign / "nvidia/cudnn/lib")
    path, preload, _ = loaded(tmp_path, populate, inherited)
    site, = (tmp_path / "env").glob("lib/python*/site-packages")
    assert preload == site / "nvidia/cudnn/lib" and path == f"{preload}:{inherited}"
    assert not (tmp_path / "uv.log").exists()


def given_its_own(tmp_path: Path, path: str, preload: Path, major: int) -> None:
    """The runner installed the plugin's cuDNN (the CUDA `major` lock's entry) into this machine's cache and
    put it first on both paths: the plugin preloads the very directory the library path finds first."""
    assert path.endswith(":/elsewhere") and Path(path.split(":")[0]) == preload
    assert preload.is_relative_to(tmp_path / "cache") and (preload / "libcudnn.so.9").is_file()
    assert f"nvidia-cudnn-cu{major}==9.27.0.42" in (tmp_path / "uv-1.txt").read_text()


def test_a_cuda12_plugin_beside_a_cuda13_cudnn_is_given_its_own(tmp_path):
    """Another CUDA's cuDNN in reach is not the plugin's: the runner installs the cuda12 lock's entry and puts
    it first, as for an environment that has none."""
    def populate(site):
        installed(site, "jax-cuda12-plugin", "1")
        installed(site, "nvidia-cudnn-cu13", "9.27.0.42", (LIB,))

    given_its_own(tmp_path, *loaded(tmp_path, populate)[:2], 12)


def test_a_hosts_regular_nvidia_package_cannot_put_its_cudnn_under_the_plugins_preload(tmp_path):
    """A cuda13 plugin whose environment lacks its cuDNN, on a host whose packages hold the cuda12 one in a
    regular `nvidia` package (a Colab runtime's has nvidia/__init__.py), which Python imports ahead of any
    namespace portion: the preload takes the installed cuda13 wheel, not the host's (row 17157: the host's
    cuda12 core preloaded beside cuda13 engines on the library path), and the host's other nvidia packages
    still import."""
    def populate(site):
        installed(site, "jax-cuda13-plugin", "1")
        installed(site, "nvidia-cudnn-cu12", "9.27.0.42", (LIB,))
        (site / "nvidia/__init__.py").write_text("")
        (site / "nvidia/cublas").mkdir()
        (site / "nvidia/cublas/__init__.py").write_text("")

    path, preload, cublas = loaded(tmp_path, populate)
    given_its_own(tmp_path, path, preload, 13)
    assert cublas


def test_a_cudnn_another_wheel_overwrote_is_not_the_plugins(tmp_path):
    """Both CUDAs' cuDNN wheels installed into one place (a Colab runtime's packages hold both) share the
    core's path, and the file there is the one installed last: the cuda13 distribution is present, but the
    library the preload would take is the cuda12 wheel's, so the runner installs the cuda13 one."""
    def populate(site):
        installed(site, "jax-cuda13-plugin", "1")
        installed(site, "nvidia-cudnn-cu13", "9.24.0.43", (LIB,))
        installed(site, "nvidia-cudnn-cu12", "9.29.0.40", (LIB,))

    given_its_own(tmp_path, *loaded(tmp_path, populate)[:2], 13)


def test_a_cudnn_whose_engines_another_wheel_overwrote_is_not_the_plugins(tmp_path):
    """A cuda13 cuDNN whose core is its own but whose engines a cuda12 wheel installed over is not whole: the
    runner installs the cuda13 one rather than preload a core beside another CUDA's engines."""
    def populate(site):
        installed(site, "jax-cuda13-plugin", "1")
        installed(site, "nvidia-cudnn-cu13", "9.27.0.42", (LIB, ENGINES))
        installed(site, "nvidia-cudnn-cu12", "9.27.0.42", (ENGINES,))

    given_its_own(tmp_path, *loaded(tmp_path, populate)[:2], 13)


def test_a_cudnn_whose_linked_engines_are_another_wheels_is_not_the_plugins(tmp_path):
    """A cuda13 cuDNN whose core is its own file but whose engines are a link to a cuda12 wheel's is not whole
    either: each of its files is read through its link, and the runner installs the cuda13 one."""
    foreign = tmp_path / "foreign"
    installed(foreign, "nvidia-cudnn-cu12", "9.27.0.42", (ENGINES,))

    def populate(site):
        installed(site, "jax-cuda13-plugin", "1")
        installed(site, "nvidia-cudnn-cu13", "9.27.0.42", (LIB, ENGINES))
        (site / ENGINES).unlink()
        (site / ENGINES).symlink_to(foreign / ENGINES)

    given_its_own(tmp_path, *loaded(tmp_path, populate)[:2], 13)


def test_a_carried_cudnn_written_over_in_place_is_hashed_again_and_refused(tmp_path):
    """A launch after one that found the cuda13 install whole, an engine since written over in place with the
    cuda12 wheel's bytes, its size and modification time kept (as a sync keeping times leaves it), hashes the
    install again: the write changed the engine's change time, and the cuda13 wheel is installed."""
    def populate(site):
        installed(site, "jax-cuda13-plugin", "1")
        installed(site, "nvidia-cudnn-cu13", "9.27.0.42", (LIB, ENGINES))

    loaded(tmp_path, populate)
    site, = (tmp_path / "env").glob("lib/python*/site-packages")
    engines, before = site / ENGINES, (site / ENGINES).stat()
    with engines.open("r+b") as file:
        file.write(b"nvidia-cudnn-cu12\n")
    os.utime(engines, ns=(before.st_atime_ns, before.st_mtime_ns))
    given_its_own(tmp_path, *loaded(tmp_path, lambda site: None)[:2], 13)


def test_a_launch_over_an_unchanged_cudnn_reads_none_of_its_libraries(tmp_path, monkeypatch):
    """The install a launch found whole is held by its stamp after (row 17167: every launch hashed each
    library of an unchanged install): the next launch over the same files reads none of them."""
    spec = importlib.util.spec_from_file_location(
        "nvgpu_lean_cudnn", Path(__file__).parents[1] / "tools/nvgpu_lean_cudnn.py")
    cudnn = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cudnn)
    site = tmp_path / "site"
    installed(site, "nvidia-cudnn-cu13", "9.27.0.42", (LIB, ENGINES))
    dist, = importlib.metadata.distributions(path=[str(site)])
    read, hashed = [], cudnn.sha256
    monkeypatch.setenv("NVGPU_LEAN_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(cudnn, "sha256", lambda path: read.append(path.name) or hashed(path))
    lib = site / "nvidia/cudnn/lib"
    assert cudnn.owns(dist, lib) and sorted(read) == sorted(Path(file).name for file in (LIB, ENGINES))
    read.clear()
    assert cudnn.owns(dist, lib) and read == []


def test_an_emulated_program_compiles_untuned_unless_its_own_flags_say_how(tmp_path):
    """The emulator cannot yet run what XLA's autotuner launches: a program runs with the autotuner off, its
    own flags kept as XLA reads them, and one whose flags (a file of them, as XLA_FLAGS may name) state a
    level keeps its own."""
    home = tmp_path / "bundle"
    home.mkdir()
    (home / "accel.sh").write_text("")
    (home / "env.sh").write_text("")

    def flags_of(given: str | None) -> str:
        script, environ = checkout(tmp_path, distributions=("jax-cuda13-plugin",))
        site, = (tmp_path / "env").glob("lib/python*/site-packages")
        installed(site, "nvidia-cudnn-cu13", "9.27.0.42", (LIB,))
        environ.update(NVGPU_LEAN_HOME=str(home), NVGPU_LEAN_CACHE=str(tmp_path / "cache"))
        environ.pop("XLA_FLAGS", None)
        environ.update({} if given is None else {"XLA_FLAGS": given})
        done = subprocess.run(["bash", str(script), "sh", "-c", 'printf %s "$XLA_FLAGS"'], env=environ,
                              capture_output=True, text=True, check=False)
        assert done.returncode == 0, done.stderr
        return done.stdout

    assert xla_flags.flag(flags_of(None), "xla_gpu_autotune_level") == "0"
    inline = flags_of("--xla_dump_to=/tmp/dumps")
    assert xla_flags.flag(inline, "xla_gpu_autotune_level") == "0"
    assert xla_flags.flag(inline, "xla_dump_to") == "/tmp/dumps"
    (tmp_path / "xla.flags").write_text("--xla_gpu_autotune_level=4 --xla_dump_to=/tmp/dumps\n")
    filed = flags_of(str(tmp_path / "xla.flags"))
    assert xla_flags.flag(filed, "xla_gpu_autotune_level") == "4"
    assert xla_flags.flag(filed, "xla_dump_to") == "/tmp/dumps"
