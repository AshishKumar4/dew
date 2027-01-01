"""The step a run compiled, kept for the run's next process (`dew.training.kept_steps`)."""

import functools
import itertools
import json
import shutil
from pathlib import Path

import pytest
from jax._src.lru_cache import LRUCache
from process_support import run_pool
from scenario_contract import checkpointed
from test_plan import LIMIT, token_files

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
