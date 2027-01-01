"""The step a run compiled, kept for the run's next process (`dew.training.kept_steps`)."""

import functools
import itertools
import json
import shutil
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax._src.lru_cache import LRUCache
from process_support import run_pool
from scenario_contract import checkpointed
from test_plan import BATCH, LIMIT, Displayed, lm, token_files

from dew.nn.kernels import restarts

WORKER = Path(__file__).with_name("kept_steps_worker.py")


@pytest.fixture
def ran(tmp_path):
    """A run named so, of `processes` with a device each, trained to `steps` in new processes over the
    compilation cache named `kept`, from what its directory holds or, `afresh`, from its first step: what each
    process says of it (`kept_steps_worker.mode_run`)."""
    corpus, starts = token_files(tmp_path), itertools.count()

    def run(name, steps, *, rate=1e-2, room=LIMIT, kept="kept", processes=1, accumulation=2, share="0.9",
            phased=False, diloco=False, afresh=False, failing=None, sparse=False, slow_keep=False):
        if afresh:
            shutil.rmtree(tmp_path / name)
        return run_pool(
            "run", tmp_path / f"start-{next(starts)}", processes, timeout=300, script=WORKER,
            devices=2 if diloco else 1, run_dir=tmp_path / name, train=corpus.train, val=corpus.val,
            steps=steps, rate=rate, room=room, accumulation=accumulation, phased=phased or None,
            diloco=diloco or None, failing=failing, sorted=sparse or None, slow_keep=slow_keep or None,
            environment={"JAX_COMPILATION_CACHE_DIR": str(tmp_path / kept),
                         "JAX_RAISE_PERSISTENT_CACHE_ERRORS": str(failing is not None),
                         "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "0",
                         "XLA_PYTHON_CLIENT_MEM_FRACTION": share,
                         # As a task loaded in a pool has it (`dew._cache.agree_cache_reads`).
                         "JAX_AGREE_CACHE_READS_BETWEEN_HOSTS": "true"})
    return run


def test_a_steps_digest_states_the_pool_its_run_asked_for_not_the_share_a_process_measured(monkeypatch):
    """Two processes whose XLA pools Dew sized to their own GPUs, within one bound, state one pool, and a run
    that names another share another, by either of the variables JAX reads one from."""
    from jax.sharding import Mesh

    from dew import _devices, communicators
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.training.rungs import _pool_asked

    monkeypatch.setenv(_devices.FRACTIONS[1], "0.95")
    monkeypatch.setenv(_devices.WRITTEN, "")
    communicators.hold(None)
    mesh, needs = Mesh(np.array(compile_only_gpus("sm90", 1)), ("data",)), communicators.Needs(
        {}, {}, {}, {}, {}, 0.)
    named, stated = _pool_asked(mesh), []
    for share in (0.93, 0.941):
        _devices.write_share(share, "sized")
        communicators.hold(communicators.Sizing(needs, 0.95, share, {}, {}))
        stated.append(_pool_asked(mesh))
    assert stated == [named, named]
    communicators.hold(None)
    monkeypatch.delenv(_devices.FRACTIONS[1])
    shares = []
    for variable, share in itertools.product(_devices.FRACTIONS, ("0.5", "0.95")):
        with monkeypatch.context() as naming:
            naming.setenv(variable, share)
            shares.append(_pool_asked(mesh))
    assert shares[0] == shares[2] != shares[1] == shares[3] == named


def test_a_kept_step_is_found_by_a_start_with_other_refusals_and_memory_and_no_other_fact(tmp_path):
    """A step whose search was refused a launch, on a device of other memory than the next start's: that start
    finds it with no launch refused yet, as the step holds the refusals and is admitted by the memory there
    is. Where another fact its trace read answers another way, as JAX's matmul precision, it finds none."""
    import threading

    from jax.sharding import Mesh

    from dew import _facts
    from dew.nn.kernels import generation, refusals
    from dew.training import kept_steps

    mesh, name = Mesh(np.array(jax.devices()[:1]), ("data",)), f"kept-{hash(tmp_path)}"
    with _facts.recording() as reads, refusals.scope():
        refusals.refuse([("a launch", 1, frozenset({"kernel"}))])
        assert refusals.refusal_snapshot()
        _facts.matmul_precision()
        with generation.assumed("sm90"):
            assert not generation.device_holds(2**60)
        packaged = kept_steps.packaged(jax.jit(jnp.sin).lower(1.0).compile(), {}, need=None, key={}, links={},
                                       copies={}, plan={"autotuned": True}, mesh=mesh)
    kept_steps.keep(name, lambda: packaged, mesh, reads, asked=name)
    for thread in threading.enumerate():
        if thread.name == "dew-kept-step":
            thread.join()
    found = kept_steps.found(name, mesh)
    assert found is not None and [launch for launch, *_ in found.refusals] == ["a launch"]
    with jax.default_matmul_precision("tensorfloat32"):
        assert kept_steps.found(name, mesh) is None


def assert_taken(*reports):
    """Each process took its step from the cache: it traced none, and compiled nothing the cache lacked."""
    for report in reports:
        assert "step" not in report["traced"], report["traced"]
        assert not report["missed"], report["missed"]


def test_a_run_started_again_takes_the_step_its_earlier_process_compiled(ran, tmp_path):
    """A run resumed in a new process, and one started afresh in its directory, trace and compile no step an
    earlier process of the run compiled, and end holding what a run that traced its own does, bit for bit.
    Another run of the same configuration compiles its own, and so does the run at another learning rate, or
    where its process answers another way a fact the first's trace read of its own, as one whose kernels
    measured faster since does. Each update pools two steps, so a resumed state holds a window and a fresh
    one none."""
    ran("alone", 4, kept="other")
    (first,), (another,), (resumed,) = ran("run", 2), ran("another", 2), ran("run", 4)
    ends = [checkpointed(tmp_path / name) for name in ("alone", "run")]
    (afresh,) = ran("run", 4, afresh=True)
    ends.append(checkpointed(tmp_path / "run"))
    (changed,) = ran("run", 2, rate=2e-2, afresh=True)
    told = LRUCache(str(tmp_path / "kept"), max_size=-1)
    for name in {path.name.removesuffix("-cache") for path in (tmp_path / "kept").glob("dew-step-*-cache")}:
        facts, _, step = restarts.entry(told, name, called="a step").partition(b"\n")
        (fact, *others) = json.loads(facts)
        restarts.put_entry(told, name, json.dumps([[*fact[:2], "another answer"], *others]).encode()
                           + b"\n" + step, called="a step")
    (later,) = ran("run", 2, afresh=True)
    for own in (first, another, changed, later):
        assert "step" in own["traced"], own["traced"]
    assert_taken(resumed, afresh)
    assert ends[0] == ends[1] == ends[2]


def test_a_run_whose_groups_each_pool_a_window_takes_its_step_when_resumed(ran, tmp_path):
    """A DiLoCo run whose every update pools two steps, resumed: it takes the step its earlier process kept,
    building each group's window for it, and ends as the run nobody stopped. The step was handed a state with
    no window, which a resumed run holds none of, and its call raised."""
    ran("alone", 4, kept="other", diloco=True)
    ran("run", 2, diloco=True)
    assert_taken(*ran("run", 4, diloco=True))
    assert checkpointed(tmp_path / "run") == checkpointed(tmp_path / "alone")


def test_a_run_over_two_phases_takes_each_phases_step_and_one_its_cache_served(ran, tmp_path):
    """A run over two phases of batches of one shape, started afresh: each phase finds the step its own trace
    left, where the two went by one name and the first phase traced again. Where JAX's cache holds the run's
    executables and its kept steps are gone, the second phase's step, loaded from that cache on the thread
    that plans it as the first phase runs, is kept as one the run built is: the run resumed in that phase
    takes it, tracing none, and runs it (row 19776: a step kept so failed its first call)."""
    phased = functools.partial(ran, accumulation=1, phased=True)
    phased("built", 4)
    built = checkpointed(tmp_path / "built")
    assert_taken(*phased("built", 4, afresh=True))
    assert checkpointed(tmp_path / "built") == built
    for kind in ("step", "start"):
        for held in (tmp_path / "kept").glob(f"dew-{kind}-*"):
            held.unlink()
    phased("loaded", 4)
    assert_taken(*phased("loaded", 6))


def test_a_cpu_step_that_sorts_is_kept_before_it_first_runs_and_its_next_process_takes_it(ran):
    """A CPU run whose step sorts (a sparse decoder's tokens by expert, `expert_routes.expert_order`), its
    packaging slower than its first step, keeps the step for its next process, which takes it, tracing and
    compiling none: the step serializes after its sort ran (JAX 0.12.2.post54; under post53 XLA:CPU refused,
    "`LessThan` is not serializable", row 20835's review)."""
    ran("sorted", 2, accumulation=1, sparse=True, slow_keep=True)
    (resumed,) = ran("sorted", 4, accumulation=1, sparse=True)
    assert_taken(resumed)


def test_a_run_whose_first_kept_step_fails_ends_once_its_next_is_written(ran):
    """A run over two phases whose cache refuses the first phase's step and is slow to take the second's: it
    raises that refusal, as JAX is asked to, once the second is written. It raised at the first of the writes
    to fail, and left the other's thread writing past the run."""
    (report,) = ran("run", 4, accumulation=1, phased=True, failing="first")
    assert report == {"raised": "OSError", "begun": 2, "ended": 1}


def test_a_run_with_less_room_resumes_at_the_step_its_search_settled_on_and_searches_again_afresh(ran):
    """A run whose devices had less room than the first to keep a step, so its search took another split or
    recomputed: resumed, it takes the step that search settled on, the one candidate it says it judged, and
    started afresh it makes its own search, over the memory it finds. Each update is one step's, and a
    window's commit is one program at every split."""
    whole = functools.partial(ran, accumulation=1)
    (first,) = whole("run", 2)
    short = LIMIT - first["headroom"] - 1
    (climbed,), (again,) = whole("climbed", 2, room=short), whole("climbed", 4, room=short)
    (anew,), (resumed,) = whole("climbed", 2, afresh=True), whole("run", 4)
    assert climbed["plan"] == again["plan"] != first["plan"] == resumed["plan"]
    for own in (climbed, anew):
        assert "step" in own["traced"], own["traced"]
    assert_taken(resumed, again)
    assert not climbed["probes"][0][-1] and again["probes"] == [[*climbed["plan"], True]]


@pytest.mark.distributed
def test_a_pools_processes_take_the_step_its_first_process_kept(ran, tmp_path):
    """A run over two processes resumed in two new ones: its first process alone writes the step it compiled,
    and both take it, tracing none, and end as the pool that nobody stopped. The share of a GPU's memory each
    would have its own pool take, by what each finds of its host's GPUs, is no part of a CPU's step. Where one
    process cannot read the cache and JAX raises that, both raise, neither left waiting for the other; so do
    both where the first cannot write its step there, which its writer's thread kept to itself (row 19994),
    in a run that returns its best model: its peer went on to that model's restore, which the first, its
    write's failure raised as its loop ended, never joined (row 20965)."""
    ran("alone", 4, kept="other", processes=2)
    first = ran("run", 2, processes=2)
    assert all("step" in report["traced"] for report in first), first
    assert_taken(*ran("run", 4, processes=2, share="0.8"))
    assert checkpointed(tmp_path / "run") == checkpointed(tmp_path / "alone")
    # The write in a cache of its own, which holds no step the run would take and write none.
    raised = {failing: [each.get("raised") for each in ran(name, 6, kept=kept, processes=2, failing=failing)]
              for name, kept, failing in (("run", "kept", "get"), ("unwritten", "unwritten", "replace"))}
    assert raised == {"get": ["PeerFailure", "OSError"], "replace": ["OSError", "PeerFailure"]}


def test_a_cpu_runs_rung_and_kept_step_hold_alike_whether_its_host_sets_xla_gpu_compilers_flags(monkeypatch):
    """A CPU run's rung (`rung_key`) and its kept step's name (`kept_steps.name`, beside what its traces read
    of their process, `restarts.surroundings`, as a program kept for a restart states it) hold alike on a host
    whose XLA_FLAGS hold a flag of XLA's GPU compiler (JAX's CUDA plugin's loop default) and on one whose
    hold none, and a run assumed on a GPU XLA's CUDA compiler compiles for states it (row 21744), as does a
    step kept for a mesh of such a GPU's devices, whatever this process's default device (row 21769)."""
    import os

    from jax.sharding import Mesh

    from dew import _xla_flags
    from dew.nn.kernels.generation import assumed, compile_only_gpus
    from dew.nn.kernels.targets import TARGETS
    from dew.training import kept_steps
    from dew.training.rungs import rung_key

    trainer = lm()
    state, _, _ = trainer.place()
    mesh = trainer.device_mesh

    def stated() -> tuple:
        rung = rung_key([Displayed(4)], (state, BATCH), [1, 2], mesh, settings=trainer._settings())
        return rung, kept_steps.name("step", mesh, rung, run="run")

    gpus = Mesh(np.array(compile_only_gpus("sm90", 1)), ("data",))
    base = _xla_flags.without(os.environ.get("XLA_FLAGS", ""), "--xla_gpu_enable_command_buffer")
    held, on_gpu, on_gpus = [], [], []
    for flags in (base, f"{base} --xla_gpu_enable_command_buffer=+WHILE"):
        monkeypatch.setenv("XLA_FLAGS", flags)
        held.append(stated())
        with assumed(TARGETS["sm90"]):
            on_gpu.append(stated())
        on_gpus.append(kept_steps.name("step", gpus, {"rung": 1}, run="run"))
    assert None not in held[0] and held[0] == held[1], held
    assert None not in on_gpu[0] and all(a != b for a, b in zip(*on_gpu, strict=True)), on_gpu
    assert None not in on_gpus and on_gpus[0] != on_gpus[1], on_gpus
