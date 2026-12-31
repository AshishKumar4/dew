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
    """Verify non-CUDA children skip `+WHILE`, strip inherited Dew-tagged `+WHILE` from both `XLA_FLAGS` and
    `_UNPARSED` (`flags_hold` after `import jax`), and preserve unmarked pins, later caller overrides, and the
    flags of a child that replaced XLA_FLAGS under a parent's provenance (row 21664)."""
    for override in (
        {"JAX_PLATFORMS": "cpu"},
        {"JAX_PLATFORMS": "rime_cuda,cpu"},
        {"JAX_PLATFORMS": "tpu"},
        {"CUDA_VISIBLE_DEVICES": ""},
        {"CUDA_VISIBLE_DEVICES": "-1"},
    ):
        child = subprocess.run([sys.executable, "-c", APPLIED_BY_IMPORT], capture_output=True, text=True,
                               env={**env, **override}, cwd=ROOT, check=False)
        assert child.returncode == 0, (override, child.stderr)
        got = json.loads(child.stdout.strip().splitlines()[-1])
        assert got[0] == applied and got[2] is None and got[3] is None, (override, got)

    def _run_hold(extra: dict[str, str]) -> list:
        child = subprocess.run([sys.executable, "-c", _CHECK_LOOP_POLICY_HOLD], capture_output=True,
                               text=True, env={**env, **extra}, cwd=ROOT, check=False)
        assert child.returncode == 0, (extra, child.stderr)
        return json.loads(child.stdout.strip().splitlines()[-1])

    for override in (
        {"JAX_PLATFORMS": "tpu"},
        {"JAX_PLATFORMS": "cpu"},
        {"JAX_PLATFORMS": "rime_cuda,cpu"},
        {"CUDA_VISIBLE_DEVICES": ""},
    ):
        assert _run_hold({
            **override, "XLA_FLAGS": "--xla_gpu_enable_command_buffer=+WHILE",
            **_inherited("--xla_gpu_enable_command_buffer=+WHILE"),
        }) == [applied, None, None, False, False], override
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
    off). CUDA graph loop capture (`+WHILE`) applies only when opening XLA CUDA (`opens_cuda`), records its
    provenance in `APPLIED` so child processes distinguish it from an explicit pin, and stays off under
    `JAX_PLATFORMS=cpu`, `rime_cuda,cpu`, or `tpu` (rows 21577, 21637, 21659)."""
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
