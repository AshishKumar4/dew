"""A run's XLA flags hold where XLA_FLAGS carried them before the process loaded jaxlib
(`dew._devices.flags_hold`): one holds where XLA would read its value; a process prepared with flags after
its backend opened is refused (`dew.training.prepare_process`), not appended to no effect, one prepared
with them before is warned they are unproven where jaxlib had loaded, and one whose flags already hold is
prepared again as often as its run asks (row 1901)."""

import dataclasses
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import jax
import pytest

from dew.training import prepare_process

ROOT = Path(__file__).resolve().parents[1]
STATED = "--xla_dump_hlo_pass_re=fusion=all --xla_dump_hlo_as_text"
"""Flags no lane sets (tests/lane_environment.py), one valued with an '=' of its own."""


HOLDS = """
import json, sys
from dew._devices import flags_hold

print(json.dumps([flags_hold(flags) for flags in sys.argv[1:]]))
"""
"""A fresh process, its backend never opened, asking whether each set of flags holds."""


def test_a_flag_holds_as_xla_reads_it_its_last_occurrence_winning():
    """A flag holds where XLA would read the value asked of it: a later occurrence overrides an earlier
    one, in XLA_FLAGS and in the flags asked alike, a bare flag reads as true, and a value may hold
    an '='; text asked past the flags, which XLA reads no more of, asks nothing."""
    env = {**os.environ, "XLA_FLAGS": "--xla_dump_hlo_pass_re=x --xla_dump_hlo_as_text "
                                      "--xla_dump_hlo_pass_re=fusion=all",
           "PYTHONPATH": os.pathsep.join(filter(None, (str(ROOT / "src"), os.environ.get("PYTHONPATH"))))}
    asked = ["--xla_dump_hlo_pass_re=x", STATED, "--xla_dump_hlo_pass_re=x --xla_dump_hlo_pass_re=fusion=all",
             "--xla_dump_hlo_as_text stray"]
    done = subprocess.run([sys.executable, "-c", HOLDS, *asked], capture_output=True, text=True, env=env,
                          cwd=ROOT, check=False)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.strip().splitlines()[-1]) == [False, True, True, True]


def test_flags_that_do_not_hold_after_the_backend_opened_are_refused_where_the_process_is_prepared(
        monkeypatch):
    """Once JAX's backend opened, preparing the process with flags that do not hold is refused, not
    appended to no effect."""
    jax.devices()
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    monkeypatch.setenv("XLA_FLAGS", "--xla_dump_hlo_as_text")
    with pytest.raises(ValueError):
        prepare_process(xla_flags=STATED)
    assert os.environ["XLA_FLAGS"] == "--xla_dump_hlo_as_text"


PREPARED = """
import json, sys
import jax
from dew._devices import xla_flag
from dew.training import prepare_process

flags, cache = sys.argv[1], sys.argv[2]
jax.devices()
for _ in range(2):
    prepare_process(xla_flags=flags, compilation_cache_dir=cache)
print(json.dumps({"pass": xla_flag("xla_dump_hlo_pass_re"), "text": xla_flag("xla_dump_hlo_as_text"),
                  "cache": jax.config.jax_compilation_cache_dir}))
"""
"""A fresh process started with the run's flags, its backend opened, prepared twice with them and a
compilation cache, as a recipe and its `run()` each prepare it: what XLA reads, and the cache."""


def test_a_process_started_with_its_runs_flags_is_prepared_again_after_its_backend_opened(tmp_path):
    """A process whose flags were set before it started carries them: prepared with them twice after
    its backend opened, as a recipe and then its run prepare it, it is refused neither time, and the
    flags and the cache directory it keeps are the run's."""
    cache = str(tmp_path / "cache")
    env = {**os.environ, "XLA_FLAGS": f"{os.environ.get('XLA_FLAGS', '')} {STATED}".strip(),
           "PYTHONPATH": os.pathsep.join(filter(None, (str(ROOT / "src"), os.environ.get("PYTHONPATH"))))}
    done = subprocess.run([sys.executable, "-c", PREPARED, STATED, cache], capture_output=True, text=True,
                          env=env, cwd=ROOT, check=False)
    assert done.returncode == 0, done.stderr
    kept = json.loads(done.stdout.strip().splitlines()[-1])
    assert kept == {"pass": "fusion=all", "text": "true", "cache": cache}
    # jax came first, so the flags are unproven, and the process is told so, naming them, once however
    # often it is prepared.
    assert done.stderr.count(STATED) == 1


BY_HAND = """
import json, os, sys
import dew
from dew.training import prepare_process

flags = sys.argv[1]
os.environ["XLA_FLAGS"] = f"{os.environ.get('XLA_FLAGS', '')} {flags}".strip()
for _ in range(2):
    prepare_process(xla_flags=flags)
print(json.dumps("prepared"))
"""
"""A fresh process that writes the run's flags into XLA_FLAGS by hand after importing Dew, then prepares
with them twice, its backend opening in the first."""


def test_flags_written_by_hand_before_the_backend_opened_are_prepared_with_again_after_it():
    """Flags XLA_FLAGS carried while the backend was closed are what a backend that opened since may have
    read: a process prepared with them before its backend opened is prepared with them again after."""
    env = {**os.environ, "XLA_FLAGS": "",
           "PYTHONPATH": os.pathsep.join(filter(None, (str(ROOT / "src"), os.environ.get("PYTHONPATH"))))}
    done = subprocess.run([sys.executable, "-c", BY_HAND, STATED], capture_output=True, text=True, env=env,
                          cwd=ROOT, check=False)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.strip().splitlines()[-1]) == "prepared"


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


OWN_FLAGS = """
import json, sys
if sys.argv[1] == "jax first":
    import jax
import dew
from dew._devices import flags_hold

print(json.dumps(flags_hold("--xla_allow_excess_precision=false")))
"""
"""A fresh process importing Dew, after jax where asked."""


@pytest.mark.parametrize(("order", "held"), [("dew first", True), ("jax first", False)])
def test_dews_own_flags_hold_where_dew_is_imported_before_jax(order, held):
    """`import dew` writes its own flags into XLA_FLAGS before anything it imports loads jaxlib, so they hold
    for every runtime the process loads; where jax was imported first, they are unproven."""
    env = {**os.environ, "XLA_FLAGS": "",
           "PYTHONPATH": os.pathsep.join(filter(None, (str(ROOT / "src"), os.environ.get("PYTHONPATH"))))}
    done = subprocess.run([sys.executable, "-c", OWN_FLAGS, order], capture_output=True, text=True, env=env,
                          cwd=ROOT, check=False)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.strip().splitlines()[-1]) is held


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


LATE = """
import json, logging, sys
import dew
from dew._devices import flags_hold, xla_flag
from dew.training import prepare_process

logging.basicConfig(level=logging.WARNING)
prepare_process(xla_flags=sys.argv[1])
print(json.dumps([flags_hold(sys.argv[1]), xla_flag("xla_dump_hlo_pass_re")]))
"""
"""A fresh process importing Dew, which loads jaxlib, then preparing with the run's flags before its
backend opens: a library caller's late flags."""


def test_a_library_caller_preparing_with_flags_after_jaxlib_loaded_is_told_they_are_unproven():
    """Flags a process is prepared with after it loaded jaxlib and before its backend opened are written
    into XLA_FLAGS, as XLA may still read them, and the process is warned that they are unproven, where
    setting XLA_FLAGS before the process starts would make them certain."""
    env = {**os.environ, "XLA_FLAGS": "",
           "PYTHONPATH": os.pathsep.join(filter(None, (str(ROOT / "src"), os.environ.get("PYTHONPATH"))))}
    done = subprocess.run([sys.executable, "-c", LATE, STATED], capture_output=True, text=True, env=env,
                          cwd=ROOT, check=False)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.strip().splitlines()[-1]) == [False, "fusion=all"]
    # The warning names the flags it cannot prove, once.
    assert done.stderr.count(STATED) == 1


HELD = """
import json, sys
import dew
from dew._devices import flags_hold, hold_xla_flags

hold_xla_flags(sys.argv[1])
print(json.dumps(flags_hold(sys.argv[1])))
"""
"""A fresh process importing Dew, which loads jaxlib, then asking for the run's flags to hold, as Dew's
command line does before it trains a run."""


def test_a_command_lines_flags_hold_as_it_runs_again_with_them_set_before_jaxlib_loads():
    """`hold_xla_flags` runs the process again from its start with the flags in XLA_FLAGS where they do not
    hold, as `dew train` does with a run's `diagnostics.xla_flags`: the process that goes on holds them."""
    env = {**os.environ, "XLA_FLAGS": "",
           "PYTHONPATH": os.pathsep.join(filter(None, (str(ROOT / "src"), os.environ.get("PYTHONPATH"))))}
    done = subprocess.run([sys.executable, "-c", HELD, STATED], capture_output=True, text=True, env=env,
                          cwd=ROOT, check=False)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip().splitlines() == ["true"]


LAUNCHED = {"JAX_COORDINATOR_ADDRESS": "host-0:8476", "DEW_PROCESS_COUNT": "8", "DEW_PROCESS_ID": "3"}
"""A process `dew launch --processes-per-host 8` started (`dew.clusters.Launched`), but its accelerators."""

SLURM_TASK = {"SLURM_JOB_ID": "7", "SLURM_STEP_NODELIST": "node-0", "SLURM_NTASKS": "8", "SLURM_PROCID": "3",
              "SLURM_LOCALID": "3"}
"""A Slurm step's task of eight on one node, its GPU the one at its local rank, as JAX places it."""


@pytest.mark.parametrize(("env", "counted", "ungraphed"), [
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
def test_a_process_that_may_open_more_than_one_gpu_graphs_nothing_unless_its_run_named_the_commands(
        env, counted, ungraphed):
    """`import dew` keeps every command out of XLA's CUDA graphs in a process that may open more than one
    GPU, where both GPUs' host threads hung instantiating graphs (row 12714): its visible GPUs, else those its
    CUDA driver counts
    (`dew._pool.local_gpus`), never a place a pool it may not join would pin it to; one GPU, an uncounted
    host or a run naming the commands keeps XLA's list. An environment that names its GPUs is read by Dew's
    own count; one that names none, by the driver's count `counted` (None uncounted).
    `prepare_process(multi_host=False)` under a Slurm step of eight tasks joins no pool, so its process opens
    every GPU it sees, as the eight-task row reads it."""
    from dew import _pool
    from dew._devices import multi_gpu_ungraphed

    named = "CUDA_VISIBLE_DEVICES" in env
    uncounted = None if counted is None else tuple(range(counted))
    opens = _pool.local_gpus if named else lambda selected, environ: uncounted
    assert multi_gpu_ungraphed(env, opens) is ungraphed


def test_a_quoted_dump_path_naming_a_flag_is_no_flag_of_a_programs_target(tmp_path):
    """A dump path quoted in XLA_FLAGS that names a flag is no flag (dew._xla_flags, as XLA reads it): it
    states nothing of what a program computes (`computation_flags`), whose target a path naming
    --xla_gpu_deterministic_ops refused compatible artifacts by, nor does text past the flags (a flags file's
    comment, which refused them by its words); and a run given `dumps` drops the dump flag whole, its quoted
    path with it."""
    from dew.training.ahead import BuildTarget, computation_flags, dumps

    quoted = '--xla_dump_to="/logs/a --xla_gpu_deterministic_ops b"'
    assert computation_flags(f"{quoted} --xla_allow_excess_precision=false") == (
        "--xla_allow_excess_precision=false",)
    # A flags file's comment past its flags, which XLA reads none of, states nothing of the target either,
    # and programs an earlier Dew saved with one in their target load here (`held`) as saved, unpickled.
    flagged = tmp_path / "xla.flags"
    flagged.write_text("--xla_allow_excess_precision=false\n# the lane's rounding\n")
    assert computation_flags(str(flagged)) == ("--xla_allow_excess_precision=false",)
    here = BuildTarget.of(jax.devices("cpu"))
    saved = dataclasses.replace(here, flags=(*here.flags, "# the lane's rounding\n"))
    pickle.loads(pickle.dumps(saved)).held(jax.devices("cpu"))
    assert computation_flags(quoted) == computation_flags("")
    given = dumps(tmp_path / "dumps", {"XLA_FLAGS": f"{quoted} --xla_allow_excess_precision=false"})
    xla = tmp_path / "dumps" / "xla"
    assert given["XLA_FLAGS"] == f"--xla_allow_excess_precision=false --xla_dump_to={xla}"



FILED = """
import sys
import dew
from dew._devices import hold_xla_flags
import jax

hold_xla_flags(sys.argv[1])
jax.jit(lambda x: x + 1)(1.0).block_until_ready()
print(jax.local_device_count())
"""
"""A fresh process importing Dew, asking for a run's flags to hold (run again from its start with them,
before jaxlib loads), then compiling a program and counting its devices."""


def test_a_runs_flags_join_a_flags_file_xla_flags_names_and_xla_reads_both(tmp_path):
    """XLA_FLAGS naming a file of flags (a value that is no flag, xla/parse_flags_from_env.cc's
    `SetArgvFromEnv`) is set to the file's flags as `import dew` records them (`dew._devices._seen`), and a
    run's flags join them (`dew._xla_flags.appended`): XLA reads both, the file's dump directory written as
    the program compiles and the run's host device count the process's, where Dew's flags joined after the
    file's name made XLA read the whole value as the name of a file none answered to, ending the process."""
    dumped = tmp_path / "dumped"
    flags = tmp_path / "xla.flags"
    flags.write_text(f"--xla_dump_to={dumped}\n")
    env = {**os.environ, "XLA_FLAGS": str(flags), "JAX_PLATFORMS": "cpu",
           "PYTHONPATH": os.pathsep.join(filter(None, (str(ROOT / "src"), os.environ.get("PYTHONPATH"))))}
    done = subprocess.run([sys.executable, "-c", FILED, "--xla_force_host_platform_device_count=2"],
                          capture_output=True, text=True, env=env, cwd=ROOT, check=False)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip().splitlines()[-1] == "2"
    assert any(dumped.iterdir())


UNBUDGETED_BY_IMPORT = """
import json, os
import dew
from dew._devices import backend_option
print(json.dumps([backend_option("xla_cpu_max_fusion_operands"), backend_option("-nvptx-prec-divf32"),
                  os.environ.get("XLA_FLAGS", "")]))
"""
"""A fresh process importing Dew under the XLA_FLAGS and platforms it is given, then telling the CPU fusion
operand budget and the GPU division XLA's backend options hold."""


@pytest.mark.parametrize(("given", "platforms", "budget"), [
    ("", "cpu", "0"), ("--xla_backend_extra_options=xla_cpu_max_fusion_operands=96", "cpu", "96"),
    ("--xla_backend_extra_options=-nvptx-prec-divf32=1", "cpu", "0"), ("", "tpu,cpu", None)],
    ids=["unnamed", "named-by-the-run", "another-option-named", "tpu"])
def test_importing_dew_leaves_xla_cpus_fusions_unbudgeted_unless_the_run_names_one(given, platforms, budget):
    """`import dew` holds XLA:CPU's loop fusions to no operand budget (`dew._devices.unbudget_cpu_fusion`): an
    operand cap outside multi-output fusion split the sampler walk into 582 fusions recomputing their inputs
    (train 1544). A budget the run names is kept, another backend option the run names leaves it to Dew (XLA
    merges them all into one map), and a TPU's process gets none, its libtpu reading XLA_FLAGS too; the GPU
    division the run named stays the run's."""
    env = {**os.environ, "XLA_FLAGS": given, "JAX_PLATFORMS": platforms,
           "PYTHONPATH": os.pathsep.join(filter(None, (str(ROOT / "src"), os.environ.get("PYTHONPATH"))))}
    done = subprocess.run([sys.executable, "-c", UNBUDGETED_BY_IMPORT], capture_output=True, text=True,
                          env=env, cwd=ROOT, check=False)
    assert done.returncode == 0, done.stderr
    held, divided, flags = json.loads(done.stdout.strip().splitlines()[-1])
    assert held == budget, flags
    if "-nvptx-prec-divf32=1" in given:
        assert divided == "1", flags
