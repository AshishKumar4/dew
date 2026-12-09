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
from dew._devices import APPLIED, run_flag

print(json.dumps([os.environ.get(APPLIED, ""), run_flag("xla_cpu_experimental_ynn_fusion_type")]))
"""
"""A fresh process importing Dew under the XLA_FLAGS it is given, then telling which policy flags its import
appended and what the run itself named for YNNPACK's routes."""


YNN_DEFAULT = "--xla_cpu_experimental_ynn_fusion_type=-individual_dot"
"""Dew's own setting of XLA:CPU's YNNPACK routes (`dew._devices._POLICY`'s)."""


@pytest.mark.parametrize(("given", "applied", "named"), [
    ("", "xla_allow_excess_precision xla_cpu_experimental_ynn_fusion_type", None),
    (YNN_DEFAULT, "xla_allow_excess_precision", "-individual_dot")])
def test_a_policy_flag_the_run_named_is_its_own_though_it_is_dews_value(given, applied, named):
    """`import dew` names in the environment the policy flags it appended to XLA_FLAGS itself
    (`dew._devices.APPLIED`), which a program's compiler options may take over (`run_flag`); a run that named
    one before importing Dew, Dew's own value though it is, keeps it its own (the pin's confirm review: an
    identical flag a caller exported read as Dew's, and a program's options turned every YNNPACK fusion
    off)."""
    env = {**os.environ, "XLA_FLAGS": given,
           "PYTHONPATH": os.pathsep.join(filter(None, (str(ROOT / "src"), os.environ.get("PYTHONPATH"))))}
    env.pop("DEW_XLA_POLICY_APPLIED", None)
    done = subprocess.run([sys.executable, "-c", APPLIED_BY_IMPORT], capture_output=True, text=True, env=env,
                          cwd=ROOT, check=False)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.strip().splitlines()[-1]) == [applied, named]


LAUNCHED = {"JAX_COORDINATOR_ADDRESS": "host-0:8476", "DEW_PROCESS_COUNT": "8", "DEW_PROCESS_ID": "3"}
"""A process `dew launch --processes-per-host 8` started (`dew.clusters.Launched`), but its accelerators."""

SLURM_TASK = {"SLURM_JOB_ID": "7", "SLURM_STEP_NODELIST": "node-0", "SLURM_NTASKS": "8", "SLURM_PROCID": "3",
              "SLURM_LOCALID": "3"}
"""A Slurm step's task of eight on one node, its GPU the one at its local rank, as JAX places it."""


@pytest.mark.parametrize(("env", "counted", "held"), [
    ({"CUDA_VISIBLE_DEVICES": "0,1"}, None, True),
    ({"CUDA_VISIBLE_DEVICES": "0"}, None, False),
    # A place a pool would pin the process to narrows nothing (row 12761's review): `dew launch`'s rank and
    # a Slurm task open every GPU they see where they join no pool (`multi_host=False`), and a Slurm step of
    # one task joins none (`joins_pool`).
    ({**LAUNCHED, "JAX_LOCAL_DEVICE_IDS": "3", "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7"}, None, True),
    ({**SLURM_TASK, "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7"}, None, True),
    ({**SLURM_TASK, "SLURM_NTASKS": "1", "SLURM_PROCID": "0", "SLURM_LOCALID": "0",
      "CUDA_VISIBLE_DEVICES": "0,1"}, None, True),
    ({}, 2, True),
    ({}, 1, False),
    ({}, None, False),
    ({"CUDA_VISIBLE_DEVICES": "0,1", "XLA_FLAGS": "--xla_gpu_enable_command_buffer=FUSION,CUBLAS"}, None,
     False),
    ({"CUDA_VISIBLE_DEVICES": "0,1", "XLA_FLAGS": "--xla_gpu_enable_command_buffer="}, None, False),
])
def test_a_process_that_may_open_more_than_one_gpu_graphs_only_its_held_commands_unless_its_run_named_them(
        env, counted, held):
    """`import dew` graphs only the commands an executable records before its GPUs' rendezvous
    (`MULTI_GPU_GRAPHED`) in a process that may open more than one GPU, where both GPUs' host threads hung
    instantiating graphs (row 12714): its visible GPUs, else those its CUDA driver counts
    (`dew._pool.local_gpus`), never a place a pool it may not join would pin it to; one GPU, an uncounted
    host or a run naming the commands keeps XLA's list. An environment that names its GPUs is read by Dew's
    own count; one that names none, by the driver's count `counted` (None uncounted).
    `prepare_process(multi_host=False)` under a Slurm step of eight tasks joins no pool, so its process opens
    every GPU it sees, as the eight-task row reads it."""
    from dew import _pool
    from dew._devices import MULTI_GPU_GRAPHED, multi_gpu_graphs_held

    assert MULTI_GPU_GRAPHED == "--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUBLASLT,CUDNN"
    named = "CUDA_VISIBLE_DEVICES" in env
    uncounted = None if counted is None else tuple(range(counted))
    opens = _pool.local_gpus if named else lambda selected, environ: uncounted
    assert multi_gpu_graphs_held(env, opens) is held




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
