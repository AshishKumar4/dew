"""A run's setup stops a process whose JAX opened on the CPU beside an NVIDIA
GPU, with the install that fixes it (`dew._devices`), and `import dew`
does not. The GPU is nvidia-smi's answer, its CUDA version the user-mode
driver's (libcuda's `cuDriverGetVersion`) and JAX's CUDA builds the plugins
installed, so stand-ins for nvidia-smi, the driver library and the plugins
play every machine on a host without one. `import dew` keeps every rounding a
program states, unless the run or a backend opened before it decided
otherwise."""

import os
import shutil
import subprocess
import sys

import pytest
from process_support import selected_platforms

from dew._builds import CUDA_BUILDS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def ahead(*directories: str) -> str:
    """A PYTHONPATH that reads `directories` first: this checkout's Dew ahead of any the environment
    installs, and its test helpers."""
    return os.pathsep.join(filter(None, (*directories, os.environ.get("PYTHONPATH"))))


def stand_in(directory, printed: str, status: int = 0):
    smi = directory / "nvidia-smi"
    smi.write_text(f"#!/bin/sh\nprintf '{printed}'\nexit {status}\n")
    smi.chmod(0o755)
    return f"{directory}{os.pathsep}{os.environ.get('PATH', '')}"


@pytest.mark.parametrize("gpu", ["cuda", "rime_cuda"])
def test_a_cpu_default_does_not_hide_the_other_client_a_run_can_use(tmp_path, monkeypatch, gpu):
    """A process with an open accelerator client may place programs on the CPU too."""
    import jax
    import optax
    from affine_run import Counting, Regression
    from jax.extend import backend

    from dew.training import CPUOnlyJax, Trainer

    devices = jax.devices("cpu")
    opened = {"cpu": devices[0].client}
    monkeypatch.setattr(backend, "backends", lambda: opened)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("PATH", stand_in(tmp_path, "580.82.07, 9.0\\n"))
    trainer = Trainer(Regression(), optax.sgd(.01))
    with selected_platforms(f"cpu,{gpu}"):
        with pytest.raises(CPUOnlyJax):
            trainer.initial_state()
        opened[gpu] = devices[0].client
        state = trainer.fit(next(Counting()), steps=1, log_every=1)
    assert int(state.updates) == 1


def test_the_installer_touches_only_environments_with_native_wheels(tmp_path):
    """A CPU install still needs the native compiler. Reject an unsupported machine before bootstrapping."""
    script = os.path.join(ROOT, "site", "public", "install.sh")
    invoked = tmp_path / "invoked"
    target = tmp_path / "venv"
    (target / "bin").mkdir(parents=True)
    for path, source in (
        (tmp_path / "uname", 'case "$1" in -s) echo "$SYSTEM" ;; -m) echo "$MACHINE" ;; esac'),
        (target / "bin/python", 'echo "$@" >> "$INVOKED"'),
    ):
        path.write_text(f"#!/bin/sh\n{source}\n")
        path.chmod(0o755)
    env = {**os.environ, "PATH": stand_in(tmp_path, ""), "INVOKED": str(invoked)}
    for system, machine, supported in (
        ("Linux", "x86_64", True), ("Linux", "aarch64", True), ("Linux", "ppc64le", False),
        ("Darwin", "arm64", False), ("MINGW64_NT", "x86_64", False),
    ):
        invoked.unlink(missing_ok=True)
        result = subprocess.run(["sh", script, "-y", "--cpu", "--pip", "--venv", target],
                                env={**env, "SYSTEM": system, "MACHINE": machine}, capture_output=True)
        assert (result.returncode == 0, invoked.exists()) == (supported, supported), result.stderr


def stand_in_driver(directory, version: int) -> str:
    """The loader's path to a user-mode CUDA driver library, libcuda.so.1, whose `cuDriverGetVersion`
    reports `version` (13.0 as 13000), built in `directory` by the host's C compiler."""
    compiler = shutil.which("cc")
    assert compiler is not None, "the stand-in driver library is built by the host's C compiler, cc"
    source = directory / "libcuda.c"
    source.write_text(f"int cuDriverGetVersion(int *version) {{ *version = {version}; return 0; }}\n")
    subprocess.run([compiler, "-shared", "-fPIC", "-o", str(directory / "libcuda.so.1"), str(source)],
                   check=True)
    return os.pathsep.join(filter(None, (str(directory), os.environ.get("LD_LIBRARY_PATH"))))


REFUSED = 3
"""The status the script ends with where the run's setup refuses the machine."""

READIED = f"""
import logging
import sys

import dew
assert not logging.getLogger("dew").handlers, "import dew configured Dew's logger"
sys.path.insert(0, "tests")


def run():
    if sys.argv[1] == "cpu":
        import jax
        jax.config.update("jax_platforms", "cpu")
    if sys.argv[1] in ("prepare", "cpu"):
        from dew.training import prepare_process
        prepare_process(multi_host=False)
    from affine_training import fit_one_step
    fit_one_step()


from dew.training import CPUOnlyJax

try:
    run()
except CPUOnlyJax as refused:
    with open(sys.argv[2], "w") as said:
        said.write(str(refused))
    sys.exit({REFUSED})
finally:
    assert logging.getLogger("dew").handlers, "the run left Dew's logger without its handler"
"""


def readied(directory, entry: str, **environment: str) -> tuple[subprocess.CompletedProcess, str | None]:
    """A fresh process's run (`READIED`), set up by `prepare_process` and a step after it, or by a
    `Trainer.fit` alone, or by `prepare_process` past JAX's live selection of the CPU (`entry`), on
    `environment` over this one's, without its JAX_PLATFORMS and
    with a device no host has, which leaves the GPUs to JAX by name: its CUDA plugin opens none, on a
    host with GPUs too, and JAX falls back to the CPU. The process, and the refusal it stopped with."""
    env = {key: value for key, value in os.environ.items() if key != "JAX_PLATFORMS"}
    env["CUDA_VISIBLE_DEVICES"] = "999"
    env["PYTHONPATH"] = ahead(os.path.join(ROOT, "src"))
    env.update(environment)
    said = directory / "refusal"
    done = subprocess.run([sys.executable, "-c", READIED, entry, str(said)], capture_output=True, text=True,
                          env=env, timeout=300, cwd=ROOT)
    return done, said.read_text() if said.is_file() else None


def stand_in_builds(directory, builds) -> str:
    """The PYTHONPATH entry of JAX's CUDA builds `builds` installed, in place of this environment's,
    as `cuda_builds` and JAX's plugin discovery find them: a `jax_plugins` package over the namespace
    one, each build's plugin in it registering no backend, as a build that opens no GPU here."""
    plugins = directory / "jax_plugins"
    plugins.mkdir()
    (plugins / "__init__.py").write_text("")
    for build in builds:
        (plugins / f"xla_{build}").mkdir()
        (plugins / f"xla_{build}" / "__init__.py").write_text("def initialize():\n    pass\n")
    return str(directory)


MACHINES = {
    # nvidia-smi's rows, the CUDA version the user-mode driver reports, the builds that run there,
    # newest first, and the builds installed.
    "a-580-driver-runs-cuda-13-itself": ("580.82.07, 9.0\\n580.82.07, 9.0\\n", 13000,
                                         ("cuda13", "cuda12"), ()),
    "a-570-under-nvidias-cuda-compat": ("570.124.06, 9.0\\n", 13000, ("cuda13", "cuda12"), ()),
    "the-same-570-without-it": ("570.124.06, 9.0\\n", 12080, ("cuda12",), ("cuda13",)),
    "the-least-sm-of-the-gpus": ("580.82.07, 8.9\\n580.82.07, 7.0\\n", 13000, ("cuda12",), ("cuda13",)),
    "a-cuda-no-build-runs-on": ("520.61.05, 8.0\\n", 11080, (), ()),
    "an-installed-build-that-runs": ("580.82.07, 9.0\\n", 13000, ("cuda13", "cuda12"), ("cuda13",)),
}


@pytest.mark.parametrize("machine", sorted(MACHINES))
def test_a_runs_setup_installs_the_cuda_build_the_user_mode_driver_runs(tmp_path, machine):
    """`prepare_process` on a machine whose GPUs nvidia-smi lists and whose driver library reports a
    CUDA version, JAX having opened on the CPU, refuses it with the install that runs there: JAX's
    cuda13 build where that version is 13.0 or newer, as its plugin checks, a 580 driver's own or a
    570's under NVIDIA's cuda-compat, whose kernel driver's major is then no bar; the cuda12 build
    alone under CUDA 12.8, or beside a GPU older than cuda13's least SM, in place of an installed
    cuda13 that cannot run; and none where no build runs, nor where an installed build runs, whose JAX
    should have opened the GPU."""
    printed, cuda, runs, installed = MACHINES[machine]
    for part in ("driver", "plugins"):
        (tmp_path / part).mkdir()
    done, refusal = readied(tmp_path, "prepare", PATH=stand_in(tmp_path, printed),
                            LD_LIBRARY_PATH=stand_in_driver(tmp_path / "driver", cuda),
                            PYTHONPATH=ahead(stand_in_builds(tmp_path / "plugins", installed),
                                             os.path.join(ROOT, "src")))
    assert done.returncode == REFUSED and refusal is not None, done.stderr[-2000:]
    installs = {build for build, *_ in CUDA_BUILDS if f"dewml[{build}]" in refusal}
    replaced = {build for build, *_ in CUDA_BUILDS if f"jax-{build}-plugin" in refusal}
    expected = set() if set(runs) & set(installed) else set(runs[:1])
    assert (installs, replaced) == (expected, set(installed) if expected else set()), refusal


def test_a_run_selecting_the_cpu_through_jaxs_configuration_is_not_refused(tmp_path):
    """`prepare_process` in a process that selected the CPU through JAX's live configuration
    (`jax.config.update("jax_platforms", "cpu")`, no JAX_PLATFORMS), on a machine whose GPUs nvidia-smi lists
    and whose driver a CUDA build runs on: an intentional CPU run, which trains (row 21716), where the same
    process selecting nothing is refused."""
    printed, cuda, _, installed = MACHINES["a-580-driver-runs-cuda-13-itself"]
    for part in ("driver", "plugins"):
        (tmp_path / part).mkdir()
    environment = {"PATH": stand_in(tmp_path, printed),
                   "LD_LIBRARY_PATH": stand_in_driver(tmp_path / "driver", cuda),
                   "PYTHONPATH": ahead(stand_in_builds(tmp_path / "plugins", installed),
                                       os.path.join(ROOT, "src"))}
    for entry, refused in (("prepare", True), ("cpu", False)):
        (tmp_path / entry).mkdir()
        done, refusal = readied(tmp_path / entry, entry, **environment)
        assert (done.returncode, refusal is not None) == ((REFUSED, True) if refused else (0, False)), (
            entry, refusal, done.stderr[-2000:])
