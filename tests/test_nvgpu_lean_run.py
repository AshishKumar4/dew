"""tools/nvgpu_lean_run.sh's install of the pinned nvgpu-lean bundle into a cache that tasks on several
machines share at once, and of its CUDA plugin's cuDNN into this machine's own cache where the environment
lacks it."""

import base64
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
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
    armada_link = tools / "armada"
    if not armada_link.exists():
        armada_link.symlink_to(Path(__file__).parents[1] / "tools/armada")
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
if [ ! -s "$2" ]; then head -c 5 {tmp_path}/b.tgz > "$2"; exit 18; fi
tail -c +6 {tmp_path}/b.tgz >> "$2"
mkdir {tmp_path}/other && tar xzf {tmp_path}/b.tgz -C {tmp_path}/other && mv -T {tmp_path}/other {published}
""")
    (bin_ / "curl").chmod(0o755)
    environ["NVGPU_LEAN_CACHE"] = str(cache)
    # The emulator can see the whole host. The job's reservation and its own smaller memory
    # budget must both reach the launched command, including through the deadline supervisor.
    reservation = 36 << 30
    environ["ARMADA_MEMORY_BYTES"] = str(reservation)
    for requested in (None, 12 << 30, 48 << 30):
        if requested is None:
            environ.pop("NVGPU_LEAN_MEMORY_BYTES", None)
        else:
            environ["NVGPU_LEAN_MEMORY_BYTES"] = str(requested)
        ran = subprocess.run(["bash", str(script), "sh", "-c",
                              "echo $FROM_ACCEL $FROM_ENV $NVGPU_LEAN_MEMORY_BYTES", "--task-deadline=30"],
                             env=environ, capture_output=True, text=True, check=False)
        assert ran.returncode == 0, ran.stderr
        assert ran.stdout.split() == ["first", "first", str(min(requested or reservation, reservation))]
    assert sorted(path.name for path in cache.iterdir() if "bundle" in path.name) == [published.name]
    # With no bytes to resume, propagate curl's HTTP failure and publish nothing.
    (bin_ / "curl").write_text("#!/bin/sh\nexit 22\n")
    missing = tmp_path / "missing"
    began = time.monotonic()
    failed = subprocess.run(["bash", str(script), "true", "--task-deadline=30"],
                            env={**environ, "NVGPU_LEAN_CACHE": str(missing)})
    reached = time.monotonic() - began
    assert failed.returncode == 22 and not list(missing.iterdir())
    # A bootstrap download that stalls past `--task-deadline` tears down its whole child process group
    # through `tools/armada/child_groups.py`, removes staging, and hands off `DEW_TASK_DEADLINE_AT=0` (19208).
    # The deadline leaves this machine three times what it just took to reach a download.
    stall_cache = tmp_path / "stall-cache"
    child_pid_file = tmp_path / "stall-child.pid"
    (bin_ / "curl").write_text(f"""#!/bin/sh
sleep 60 &
echo $! > {child_pid_file}
wait
""")
    (bin_ / "curl").chmod(0o755)
    stall_env = {**environ, "NVGPU_LEAN_CACHE": str(stall_cache)}
    stall_env.pop("DEW_TASK_DEADLINE_AT", None)
    stalled = subprocess.run(
        ["bash", str(script), "sh", "-c", "echo $DEW_TASK_DEADLINE_AT", f"--task-deadline={1 + 3 * reached}"],
        env=stall_env, capture_output=True, text=True, check=False, timeout=30 + 3 * reached,
    )
    assert stalled.returncode == 0, stalled.stderr
    assert stalled.stdout.strip() == "0"
    assert not list(stall_cache.glob(".boot-stage.*"))
    import process_support

    child_pid = int(child_pid_file.read_text().strip())
    assert not process_support.running(child_pid)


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


def test_a_launch_over_an_unchanged_cudnn_reads_none_of_its_libraries(tmp_path):
    """The install a launch found whole is held by its stamp after (row 17167: every launch hashed each
    library of an unchanged install): the next launch over the same files opens none of them, as the
    interpreter's own audit of every file it opens says; one written over in place, its size and modification
    time kept, is read again and no longer held."""
    site = tmp_path / "site"
    installed(site, "nvidia-cudnn-cu13", "9.27.0.42", (LIB, ENGINES))
    # Each launch's check in a process of its own, auditing the files it opens in the libraries' directory.
    probe = (
        "import importlib.metadata, importlib.util, json, os, sys\n"
        "from pathlib import Path\n"
        "tool, site, launches = sys.argv[1], sys.argv[2], int(sys.argv[3])\n"
        "spec = importlib.util.spec_from_file_location('nvgpu_lean_cudnn', tool)\n"
        "cudnn = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(cudnn)\n"
        "lib = Path(site) / 'nvidia/cudnn/lib'\n"
        "dist, = importlib.metadata.distributions(path=[site])\n"
        "opened = []\n"
        "def audited(event, args):\n"
        "    path = args[0] if event == 'open' else None\n"
        "    if isinstance(path, (str, os.PathLike)) and Path(path).parent == lib:\n"
        "        opened.append(Path(path).name)\n"
        "sys.addaudithook(audited)\n"
        "said = []\n"
        "for _ in range(launches):\n"
        "    opened.clear()\n"
        "    said.append([cudnn.owns(dist, lib), sorted(opened)])\n"
        "print(json.dumps(said))\n")

    def launched(times: int) -> list:
        ran = subprocess.run(
            [sys.executable, "-c", probe, str(Path(__file__).parents[1] / "tools/nvgpu_lean_cudnn.py"),
             str(site), str(times)], env={**os.environ, "NVGPU_LEAN_CACHE": str(tmp_path / "cache")},
            capture_output=True, text=True, timeout=120)
        assert ran.returncode == 0, ran.stderr
        return json.loads(ran.stdout)

    names = sorted(Path(file).name for file in (LIB, ENGINES))
    assert launched(2) == [[True, names], [True, []]]
    engines = site / ENGINES
    before = engines.stat()
    with engines.open("r+b") as file:
        file.write(b"nvidia-cudnn-cu12\n")
    os.utime(engines, ns=(before.st_atime_ns, before.st_mtime_ns))
    [(held, read)] = launched(1)
    assert not held and read
