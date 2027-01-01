"""A run's XLA flags hold where XLA_FLAGS carried them before the process loaded jaxlib
(`dew._devices.flags_hold`): one holds where XLA would read its value; a process prepared with flags after
its backend opened is refused (`dew.training.prepare_process`), not appended to no effect, one prepared
with them before is warned they are unproven where jaxlib had loaded, and one whose flags already hold is
prepared again as often as its run asks (row 1901)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STATED = "--xla_dump_hlo_pass_re=fusion=all --xla_dump_hlo_as_text"
"""Flags no lane sets (tests/lane_environment.py), one valued with an '=' of its own."""


SET_LATE = """
import json, os, sys
import dew
import jax
from dew.training import prepare_process

flags = sys.argv[1]
jax.devices()
os.environ["XLA_FLAGS"] = f"{os.environ.get('XLA_FLAGS', '')} {flags}".strip()
try:
    prepare_process(xla_flags=flags)
except ValueError:
    print(json.dumps("refused"))
else:
    print(json.dumps("prepared"))
"""
"""A fresh process whose backend opened without the run's flags, which then writes them into its
environment itself and prepares with them."""


def test_flags_written_into_the_environment_after_the_backend_opened_do_not_hold(tmp_path):
    """Flags written into the environment after the backend opened match the environment and nothing
    the backend runs with, so preparing with them is refused (row 1984). Before, the environment alone
    was read, and the run went on without them."""
    env = {**os.environ, "XLA_FLAGS": os.environ.get("XLA_FLAGS", ""),
           "PYTHONPATH": os.pathsep.join(filter(None, (str(ROOT / "src"), os.environ.get("PYTHONPATH"))))}
    done = subprocess.run([sys.executable, "-c", SET_LATE, STATED], capture_output=True, text=True, env=env,
                          cwd=ROOT, check=False)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.strip().splitlines()[-1]) == "refused"


OPENED_ON = """
import json, os, sys
import dew
import jax
from dew._devices import flags_hold
from dew.training import prepare_process

imported, opened = sys.argv[1], sys.argv[2]
os.environ["XLA_FLAGS"] = opened
jax.devices()
held = [flags_hold(opened), flags_hold(imported)]
try:
    prepare_process(xla_flags=opened)
except ValueError:
    held.append("refused")
else:
    held.append("prepared")
print(json.dumps(held))
"""
"""A fresh process imported under one XLA_FLAGS whose backend opens under others, written by hand between
Dew's import, which loaded jaxlib, and the opening."""


def test_flags_written_by_hand_after_jaxlib_loaded_are_unproven():
    """XLA parses XLA_FLAGS once per runtime it loads, at its first use of its debug options, which can
    come before a backend opens: flags in the environment before the process loaded jaxlib hold, and flags
    written by hand after it are unproven, so a process prepared with them once its backend opened is
    refused (row 2047). Dew no longer watches JAX open its backend."""
    imported, opened = "--xla_dump_hlo_pass_re=imported", "--xla_dump_hlo_pass_re=opened"
    env = {**os.environ, "XLA_FLAGS": imported,
           "PYTHONPATH": os.pathsep.join(filter(None, (str(ROOT / "src"), os.environ.get("PYTHONPATH"))))}
    done = subprocess.run([sys.executable, "-c", OPENED_ON, imported, opened], capture_output=True, text=True,
                          env=env, cwd=ROOT, check=False)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.strip().splitlines()[-1]) == [False, True, "refused"]


APPLIED_BY_IMPORT = """
import json, os
import dew
from dew._devices import APPLIED, run_flag, xla_flag

print(json.dumps([os.environ.get(APPLIED, ""), run_flag("xla_cpu_experimental_ynn_fusion_type"),
                  xla_flag("xla_gpu_enable_command_buffer"), run_flag("xla_gpu_enable_command_buffer"),
                  run_flag("xla_gpu_enable_libnvjitlink"), xla_flag("xla_gpu_enable_libnvjitlink")]))
"""
"""A fresh process importing Dew under the XLA_FLAGS it is given, then telling which policy flags its import
appended and what the run itself named for YNNPACK's routes and CUDA graph loops."""


YNN_DEFAULT = "--xla_cpu_experimental_ynn_fusion_type=-individual_dot"
"""Dew's own setting of XLA:CPU's YNNPACK routes (`dew._devices._POLICY`'s)."""


_CHECK_LOOP_POLICY_HOLD = (
    "import json, os, dew, jax; "
    "from dew._devices import APPLIED, flags_hold, run_flag, xla_flag; "
    "print(json.dumps([os.environ.get(APPLIED), xla_flag('xla_gpu_enable_command_buffer'), "
    "run_flag('xla_gpu_enable_command_buffer'), "
    "flags_hold('--xla_gpu_enable_command_buffer=+WHILE'), "
    "flags_hold('--xla_gpu_enable_command_buffer=-WHILE --xla_gpu_enable_command_buffer=+WHILE')]))"
)


def _check_cuda_loop_policy_children(env: dict[str, str], applied: str, want_applied: str, tmp_path) -> None:
    """Verify a TPU's children skip `+WHILE` and strip inherited Dew-tagged `+WHILE` from both `XLA_FLAGS`
    and `_UNPARSED` (`flags_hold` after `import jax`), while a child opening the CPU alone, Rime's plugin or
    seeing no GPU, which XLA's CUDA compiler may compile for (`compiles_cuda`), holds it and computes on the
    CPU under it (row 21720); and preserve unmarked pins, later caller overrides, and the flags of a child
    that replaced XLA_FLAGS under a parent's provenance (row 21664)."""
    for override, compiles in (
        ({"JAX_PLATFORMS": "cpu"}, True),
        ({"JAX_PLATFORMS": "rime_cuda,cpu"}, True),
        ({"JAX_PLATFORMS": "tpu"}, False),
        ({"CUDA_VISIBLE_DEVICES": ""}, True),
        ({"CUDA_VISIBLE_DEVICES": "-1"}, True),
    ):
        got = _printed(APPLIED_BY_IMPORT, {**env, **override})
        held = (want_applied, "+WHILE", None) if compiles else (applied, None, None)
        assert (got[0], got[2], got[3]) == held, (override, got)
    assert _printed(COMPUTED_ON_THE_CPU, {**env, "JAX_PLATFORMS": "cpu"}) == ["+WHILE", 6.0, "cpu"]

    def _run_hold(extra: dict[str, str]) -> list:
        return _printed(_CHECK_LOOP_POLICY_HOLD, {**env, **extra})

    for override, compiles in (
        ({"JAX_PLATFORMS": "tpu"}, False),
        ({"JAX_PLATFORMS": "cpu"}, True),
        ({"JAX_PLATFORMS": "rime_cuda,cpu"}, True),
        ({"CUDA_VISIBLE_DEVICES": ""}, True),
    ):
        assert _run_hold({
            **override, "XLA_FLAGS": "--xla_gpu_enable_command_buffer=+WHILE",
            **_inherited("--xla_gpu_enable_command_buffer=+WHILE"),
        }) == ([want_applied, "+WHILE", None, True, False] if compiles
               else [applied, None, None, False, False]), override
    assert _run_hold({
        "JAX_PLATFORMS": "tpu", "XLA_FLAGS": "--xla_gpu_enable_command_buffer=+WHILE",
    }) == [applied, "+WHILE", "+WHILE", True, False]
    repeated = ("--xla_gpu_enable_command_buffer=+WHILE --xla_gpu_enable_command_buffer=-WHILE "
                "--xla_gpu_enable_command_buffer=+WHILE")
    assert _run_hold({
        "JAX_PLATFORMS": "tpu", "XLA_FLAGS": repeated,
        **_inherited("--xla_gpu_enable_command_buffer=+WHILE"),
    }) == [applied, "+WHILE", "+WHILE", True, True]
    assert _run_hold({
        "XLA_FLAGS": repeated, **_inherited("--xla_gpu_enable_command_buffer=+WHILE"),
    }) == [want_applied, "+WHILE", "+WHILE", True, True]
    assert _run_hold({
        "JAX_PLATFORMS": "tpu",
        "XLA_FLAGS": "--xla_gpu_enable_command_buffer=+WHILE --xla_gpu_enable_command_buffer=-CUBLAS",
        **_inherited("--xla_gpu_enable_command_buffer=+WHILE"),
    }) == [applied, "-CUBLAS", "-CUBLAS", False, False]
    # A child that replaced XLA_FLAGS, with flags of its own or a file of them (its parent's very flags among
    # them), under the provenance its parent's Dew wrote: its `+WHILE` is its own, never stripped (row 21664).
    flags_file = tmp_path / "flags"
    flags_file.write_text("--xla_gpu_enable_command_buffer=+WHILE")
    for written, replaced in (
            ("--xla_allow_excess_precision=false --xla_gpu_enable_command_buffer=+WHILE",
             "--xla_gpu_enable_command_buffer=+WHILE"),
            ("--xla_allow_excess_precision=false --xla_gpu_enable_command_buffer=+WHILE", str(flags_file)),
            ("--xla_gpu_enable_command_buffer=+WHILE", str(flags_file))):
        assert _run_hold({"JAX_PLATFORMS": "tpu", "XLA_FLAGS": replaced, **_inherited(written)}) == [
            applied, "+WHILE", "+WHILE", True, False], (written, replaced)


COMPUTED_ON_THE_CPU = (
    "import json, dew, jax, jax.numpy as jnp; "
    "from dew._devices import xla_flag; "
    "print(json.dumps([xla_flag('xla_gpu_enable_command_buffer'), float(jnp.arange(4.0).sum()), "
    "jax.default_backend()]))"
)
"""A fresh process importing Dew, computing on its backend, and telling the CUDA loop flag it holds."""


def _printed(code: str, env: dict[str, str]):
    """What a fresh process running `code` under `env` printed last, read as JSON."""
    child = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=ROOT,
                           check=False)
    assert child.returncode == 0, (code, child.stderr)
    return json.loads(child.stdout.strip().splitlines()[-1])


def _inherited(written: str) -> dict[str, str]:
    """The provenance a parent's Dew passes its children of the CUDA loop default it appended to the flags it
    wrote, `written` (`dew._devices.APPLIED`, `POLICY_FLAGS`)."""
    return {"DEW_XLA_POLICY_APPLIED": "xla_gpu_enable_command_buffer", "DEW_XLA_POLICY_FLAGS": written}


@pytest.mark.parametrize(("given", "applied", "named"), [
    ("", "xla_allow_excess_precision xla_cpu_experimental_ynn_fusion_type xla_gpu_enable_libnvjitlink", None),
    (YNN_DEFAULT, "xla_allow_excess_precision", "-individual_dot")])
def test_a_policy_flag_the_run_named_is_its_own_though_it_is_dews_value(given, applied, named, tmp_path):
    """`import dew` names in the environment the policy flags it appended to XLA_FLAGS itself
    (`dew._devices.APPLIED`), which a program's compiler options may take over (`run_flag`); a run that named
    one before importing Dew, Dew's own value though it is, keeps it its own (the pin's confirm review: an
    identical flag a caller exported read as Dew's, and a program's options turned every YNNPACK fusion
    off). CUDA graph loop capture (`+WHILE`) applies wherever XLA's CUDA compiler may compile
    (`compiles_cuda`: a CPU-only or a Rime process too, which may compile for a GPU; row 21720), records its
    provenance in `APPLIED` so child processes distinguish it from an explicit pin, and stays off under
    `tpu` (rows 21577, 21637, 21659)."""
    from dew._devices import cuda_plugin

    py_paths = [str(ROOT / "src")]
    if not cuda_plugin():
        stub = tmp_path / "jax_plugins" / "xla_cuda12"
        stub.mkdir(parents=True)
        (stub / "__init__.py").write_text("")
        py_paths.append(str(tmp_path))
    if existing := os.environ.get("PYTHONPATH"):
        py_paths.append(existing)
    loops = "+WHILE"
    loops_run = "+WHILE" if given else None
    want_applied = (
        " ".join(sorted({*applied.split(), "xla_gpu_enable_command_buffer"})) if not given else applied)
    flags = (f"{given} --xla_gpu_enable_command_buffer={loops} --xla_gpu_enable_libnvjitlink=true"
             if given else given)
    env = {**os.environ, "XLA_FLAGS": flags, "PYTHONPATH": os.pathsep.join(py_paths)}
    env.pop("DEW_XLA_POLICY_APPLIED", None)
    env.pop("DEW_XLA_POLICY_FLAGS", None)
    env.pop("JAX_PLATFORMS", None)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    done = subprocess.run([sys.executable, "-c", APPLIED_BY_IMPORT], capture_output=True, text=True, env=env,
                          cwd=ROOT, check=False)
    assert done.returncode == 0, done.stderr
    provider = ("true", "true") if given else (None, "false")
    assert json.loads(done.stdout.strip().splitlines()[-1]) == [
        want_applied, named, loops, loops_run, *provider]
    if not given:
        _check_cuda_loop_policy_children(env, applied, want_applied, tmp_path)


BUILT_FOR_AN_H100 = (
    "import json, dew; "
    "from dew.nn.kernels.generation import built_target; "
    "from dew.training.ahead import BuildTarget; "
    "print(json.dumps(list(BuildTarget.built(built_target('sm90'), 1).flags)))"
)
"""A fresh process importing Dew and telling the flags a build of its programs for an H100 states."""


def test_a_step_compiled_ahead_on_a_cpu_host_states_the_flags_its_gpu_run_holds(tmp_path, monkeypatch):
    """A CUDA build's flags (`BuildTarget.built`, which its loader holds against its own) in a process opening
    the CPU alone, as a step compiled ahead on a CPU host is, are a process opening XLA's CUDA backend's, the
    run loading it: Dew's CUDA loop default among both (`compiles_cuda`), where the CPU host's build left it
    out and the GPU's run refused the build (row 21720). A build Rime's PJRT plugin compiles, and a CPU's or a
    TPU's, states none of XLA's GPU compiler's flags, which decide nothing its programs compute
    (`computation_flags`): it holds alike where a process holds Dew's default and where one does not."""
    from types import SimpleNamespace

    from dew._devices import cuda_plugin
    from dew._xla_flags import computation_flags
    from dew.nn.kernels.generation import built_target
    from dew.training.ahead import BuildTarget

    py_paths = [str(ROOT / "src")]
    if not cuda_plugin():
        stub = tmp_path / "jax_plugins" / "xla_cuda12"
        stub.mkdir(parents=True)
        (stub / "__init__.py").write_text("")
        py_paths.append(str(tmp_path))
    env = {key: value for key, value in os.environ.items()
           if key not in ("JAX_PLATFORMS", "CUDA_VISIBLE_DEVICES", "XLA_FLAGS")
           and not key.startswith("DEW_XLA_POLICY_")}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (*py_paths, os.environ.get("PYTHONPATH"))))

    on_the_cpu, on_the_gpu = _printed(BUILT_FOR_AN_H100, {**env, "JAX_PLATFORMS": "cpu"}), _printed(
        BUILT_FOR_AN_H100, env)
    assert on_the_cpu == on_the_gpu and "--xla_gpu_enable_command_buffer=+WHILE" in on_the_gpu, (
        on_the_cpu, on_the_gpu)
    precision = "--xla_allow_excess_precision=false"
    plugin = f"{precision} --xla_gpu_enable_libnvjitlink=false --xla_gpu_enable_command_buffer=+WHILE"
    assert computation_flags(plugin, gpu=False) == computation_flags(precision, gpu=False) == (precision,)
    rime = SimpleNamespace(platform="rime_cuda", client=SimpleNamespace(platform_version="rime"))
    rime_builds = []
    for flags in (plugin, precision):
        monkeypatch.setenv("XLA_FLAGS", flags)
        rime_builds.append(BuildTarget.built(built_target("sm90"), 1, compiled_on=rime).flags)
    assert rime_builds == [(precision,), (precision,)], rime_builds


DISPATCH = """
import json, os
import dew
import jax
jax.devices()
print(json.dumps(os.environ.get("PJRT_GPU_ENABLE_ASYNC_DISPATCH")))
"""
"""A fresh process importing Dew, opening its backend, and telling the GPU client's dispatch switch it opened
with."""


@pytest.mark.parametrize(("given", "opened"), [(None, "1"), ("0", "0")])
def test_a_process_dispatches_its_gpu_calls_from_the_clients_thread_unless_its_run_set_it(given, opened):
    """`import dew` has XLA's GPU client run each call from a thread of its own
    (`dew._devices.dispatch_asynchronously`), where from the calling thread a training step's host work
    between its microbatch calls ran with the GPU idle (row 15740); a run that set the switch keeps its
    own."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, (str(ROOT / "src"),
                                                                       os.environ.get("PYTHONPATH"))))}
    env.pop("PJRT_GPU_ENABLE_ASYNC_DISPATCH", None)
    if given is not None:
        env["PJRT_GPU_ENABLE_ASYNC_DISPATCH"] = given
    done = subprocess.run([sys.executable, "-c", DISPATCH], capture_output=True, text=True, env=env, cwd=ROOT,
                          check=False)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.strip().splitlines()[-1]) == opened


ORDERED = """
import dew
from dew._devices import flags_hold
print(flags_hold("--xla_gpu_enable_command_buffer=FUSION,CUBLAS --xla_gpu_enable_command_buffer=-CUBLAS"),
      flags_hold("--xla_gpu_enable_command_buffer=-CUBLAS"))
"""
"""A process whose XLA_FLAGS take CUBLAS out of the command buffers, asking whether a run's flags setting them
to FUSION and CUBLAS and then taking CUBLAS out hold, and whether its own one flag does."""


def test_a_list_flags_occurrences_hold_only_where_the_process_applied_them_in_turn():
    """A process whose XLA_FLAGS took CUBLAS out of XLA's default command buffers holds its own flag, but
    not a run's that sets them to FUSION and CUBLAS and then takes CUBLAS out, whose last occurrence alone
    it carries: XLA applies each occurrence in turn, so the run's leaves FUSION alone where the process's
    leaves every other default (row 15451: compared by last values, it held, and the command never ran
    again with the run's flags)."""
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": str(ROOT / "src"),
           "XLA_FLAGS": "--xla_gpu_enable_command_buffer=-CUBLAS"}
    ran = subprocess.run([sys.executable, "-c", ORDERED], env=env, capture_output=True, text=True, check=True,
                         timeout=120)
    assert ran.stdout.split() == ["False", "True"], ran.stderr


SIZED = """
import json
from dew import communicators
one = {0: (80 << 30, 80 << 30)}
sized = communicators.sized_pool(measure=lambda: None, memories=lambda: one, opened=False, processes=2)
print(json.dumps(sized is not None))
"""


@pytest.mark.parametrize(("platforms", "sized"), [("cpu", False), ("rime_cuda", False), ("cuda", True)])
def test_a_pool_is_sized_for_nccl_where_its_process_opens_xla_cuda_alone(platforms, sized, tmp_path):
    """A process of a pool of two, one GPU its own, JAX's CUDA plugin installed: its pool sized for the first
    cross-process collective's communicators (`communicators.sized_pool`) where its live platform selection
    opens XLA's CUDA backend, and none where it selects the CPU or Rime's plugin alone, whose join barrier
    runs on its own backend (`joined`; row 21766)."""
    from dew._devices import cuda_plugin

    py_paths = [str(ROOT / "src")]
    if not cuda_plugin():
        stub = tmp_path / "jax_plugins" / "xla_cuda12"
        stub.mkdir(parents=True)
        (stub / "__init__.py").write_text("")
        py_paths.append(str(tmp_path))
    env = {**os.environ, "JAX_PLATFORMS": platforms, "PYTHONPATH": os.pathsep.join(py_paths)}
    assert _printed(SIZED, env) is sized



JOINED = """
import json, os
from dew import _coordination, communicators
needs = communicators.Needs({}, {}, {}, {}, {}, 0.)
communicators.hold(communicators.Sizing(needs, 0.95, 0.9, {}, {}))
met = []
with _coordination.round_through(lambda phase, word: [word, os.environ["DEW_TEST_PEER"] or word]):
    communicators.joined(lambda: met.append("barrier"))
print(json.dumps(met))
"""


@pytest.mark.parametrize(("platforms", "peer", "met"), [
    ("cpu", "cpu", ["barrier"]), ("cpu", "cuda", []), (None, None, ["barrier"])])
def test_a_sized_process_meets_its_pool_on_the_backend_every_process_names(platforms, peer, met, tmp_path):
    """A pool's join route is agreed before any process enters a collective (`communicators.joined`), each
    process naming a backend it opened: a process holding a sizing, selecting the CPU, meets a peer (its word
    stated) naming the CPU at the CPU's barrier, and one that opened XLA's CUDA client, no backend common to
    them, by the agreement's round alone, entering no CUDA collective and no barrier on its own backend the
    peer would never meet; a pool of processes whose CUDA plugin found no GPU to open (no platform selected;
    its peer this process's like) at the CPU's barrier, never CUDA's collective (row 21790)."""
    from dew._devices import cuda_plugin

    py_paths = [str(ROOT / "src")]
    if not cuda_plugin():
        stub = tmp_path / "jax_plugins" / "xla_cuda12"
        stub.mkdir(parents=True)
        (stub / "__init__.py").write_text("")
        py_paths.append(str(tmp_path))
    env = {name: value for name, value in os.environ.items() if name != "JAX_PLATFORMS"}
    env |= {"PYTHONPATH": os.pathsep.join(py_paths),
            "DEW_TEST_PEER": "" if peer is None else f"= {json.dumps(peer)}",
            **({} if platforms is None else {"JAX_PLATFORMS": platforms})}
    assert _printed(JOINED, env) == met

def test_a_shared_keys_target_is_read_of_this_processs_own_device():
    """A key every process of a pool shares (a restart's, a kept step's, a rung's) resolves its target from
    the device this process holds among a mesh's (`generation.own_device`), whichever is first: over two
    hosts' compile-only H100s laid the second host's first, this process's (row 21791)."""
    from dew.nn.kernels import generation

    first, second = generation.compile_only_gpus("sm90", 2, hosts=2)
    assert (first.process_index, second.process_index) == (0, 1)
    assert generation.own_device((second, first)) is first


def test_a_host_whose_driver_answers_no_gpus_memory_sizes_no_pool(monkeypatch):
    """A host whose driver answers none of its GPUs' memory (`gpu_memory` None for each, so `gpu_memories`
    holds none) while its communicators' needs are measured sizes no pool (`communicators.sized_pool`), never
    reading a share of no GPU's free bytes (row 21825)."""
    from dew import communicators

    monkeypatch.delenv("XLA_PYTHON_CLIENT_ALLOCATOR", raising=False)
    needs = communicators.Needs({}, {}, {}, {}, {}, 0.)
    assert communicators.sized_pool(measure=lambda: needs, memories=dict, cuda=True, opened=False,
                                    processes=2) is None
