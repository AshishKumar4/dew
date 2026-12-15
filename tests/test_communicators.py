"""The room NCCL's communicators take outside XLA's pool (ledger 2901): measured once per configuration by a
child process before the backend opens and kept in Dew's cache, the pool's share held to leave it at NCCL's
full speed, the run's share its upper bound, and a compiled program whose communicators need more room than
Dew left them refused before it runs, never left to stall in a collective. The measurement itself needs two
GPUs, which a two-GPU run of the check makes; here it is the child's report, as the parent reads it."""

import itertools
import json
import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dew import communicators
from dew._code import code_digest
from dew.communicators import Collectives, CommunicatorRoom, Needs
from dew.training import TrainerAdvanced

AT_RUN = "its programs compiled and admitted as it runs them, against the GPU's live room, no check-1 site"
"""Why a test here compiles at its run (`compiles_at_run`): what it checks is a program's admission against
the room its GPU holds as each compile runs, which a part's prepare, its device computing nothing, has none
of to compile ahead (rows 12622 to 12628)."""

GIB = 2**30

def connected(gpus: int, send: int, receive: int) -> dict[tuple[int, int], tuple[int, int, int]]:
    """Each directed pair of `gpus` GPUs connected by `send` bytes on its source and `receive` on its
    target and none on any other GPU, as NCCL's direct peer transports allocate."""
    return dict.fromkeys(itertools.permutations(range(gpus), 2), (send, receive, 0))


NEEDS = Needs(collective={2: GIB}, exchanged={2: GIB // 4}, permuted={2: GIB},
              connections=connected(2, GIB // 2, GIB // 2), runtime={0: GIB // 2, 1: GIB // 2}, seconds=4.0)
"""Two GPUs' measurement: a collective's communicator over both takes 1 GiB on each, an all-to-all's
connections to its peer a quarter more, a permute's communicator 1 GiB on each member and half a GiB for
each send and each receive, the runtime half."""

EVERY = Collectives(groups=frozenset({(0, 1)}), exchanges=frozenset({(0, 1)}),
                    permutes={(0, 1): frozenset({(0, 1), (1, 0)})})
"""What Dew leaves room for before a program compiles: a collective's communicator over both GPUs, its
all-to-all's connections to every peer, and a permute along every pair."""

MEMORY = {0: (79 * GIB, 80 * GIB), 1: (76 * GIB, 80 * GIB)}
"""Each GPU's free and total bytes before the backend opens: 79 and 76 of 80 GiB free."""

FOUR = Needs(collective={2: GIB, 4: 2 * GIB}, exchanged={2: GIB // 4, 4: GIB // 2}, permuted={4: GIB},
             connections=connected(4, GIB // 4, GIB // 8), runtime=dict.fromkeys(range(4), GIB // 2),
             seconds=8.0)
"""Four GPUs' measurement: a collective's communicator over two of them 1 GiB on each, over all four 2 GiB;
a permute's over four 1 GiB on each member, a quarter for each send and an eighth for each receive."""


@pytest.mark.compiles_at_run(reason=AT_RUN)
def test_a_program_released_before_it_ran_leaves_its_communicators_unmade_and_charged_to_no_other():
    """A program admitted that never runs is charged ahead of every later one only while it lives: its
    executable released (a search's passed-over rung), what it would have loaded and connected is no
    other's charge, never taken as made, and its identity anyone's again; one run through Dew's compile
    point (`Resident.dispatched`) is free memory's to read from then on, its communicators made (review of
    row 12131: both stayed charged for ever, and a loser's communicators were taken as made)."""
    import gc

    floor = communicators.PROGRAM_FLOOR
    room = dict.fromkeys(range(4), 8 * GIB)
    every = Collectives(groups=frozenset({(0, 1, 2, 3)}))
    resident = communicators.Resident()
    loser = jax.jit(lambda x: x + 1).lower(jnp.ones(2)).compile()
    resident.watch(id(loser), loser)
    resident.admit(every, FOUR, room, lambda gpu: 2 * GIB + floor,
                   communicators.Loaded((0, 1, 2, 3), id(loser)))
    ran = communicators.Loaded((1,), 7)
    # GPU 1's room past the loser's communicators and load, which it has not made: its own load besides.
    resident.admit(Collectives(), FOUR, room, lambda gpu: 2 * GIB + 2 * floor, ran)
    probe = communicators.Loaded((0, 1), 9)
    with pytest.raises(CommunicatorRoom) as both:
        resident.admit(Collectives(), FOUR, room, lambda gpu: 0, probe)
    assert both.value.needed == {0: 2 * floor + 2 * GIB, 1: 3 * floor + 2 * GIB, 2: 0, 3: 0}
    del loser
    gc.collect()
    resident.dispatched(ran.key)
    with pytest.raises(CommunicatorRoom) as alone:
        resident.admit(Collectives(), FOUR, room, lambda gpu: 0, probe)
    assert alone.value.needed == {0: floor, 1: floor, 2: 0, 3: 0}
    assert resident.held == Collectives()


def test_a_first_run_that_brought_up_communicators_charges_no_later_program_its_collective_memory():
    """A program whose first run brought up communicators the process held none of made its collective
    memory too (XLA's and NCCL's, outside its pool, once a process): what the GPUs lost over that run is
    no measure of what loading a program takes (`Resident.ran`), so the next program's admission charges
    its load alone, where it charged the collective memory again and was refused (an expert-parallel run's
    first step over eight B300s lost 27 to 37 GiB so). A first run that made nothing new measures its load,
    which a program after it is charged."""
    floor = communicators.PROGRAM_FLOOR
    room = dict.fromkeys(range(4), 8 * GIB)
    every = Collectives(groups=frozenset({(0, 1, 2, 3)}))
    resident = communicators.Resident()
    first = communicators.Loaded((0, 1, 2, 3), 1)
    resident.admit(every, FOUR, room, lambda gpu: 40 * GIB, first)
    lost = dict.fromkeys(range(4), 30 * GIB)
    resident.ran(first.key, dict.fromkeys(range(4), 40 * GIB), dict.fromkeys(range(4), 10 * GIB), {})
    # Past the first run, a program on GPU 0 with its load's room alone beside what is free.
    resident.admit(every, FOUR, room, lambda gpu: floor, communicators.Loaded((0,), 2))
    resident.ran(2, {0: 10 * GIB}, {0: 10 * GIB - 3 * floor}, {})
    with pytest.raises(CommunicatorRoom) as refused:
        resident.admit(every, FOUR, room, lambda gpu: 2 * floor, communicators.Loaded((0,), 3))
    assert refused.value.needed[0] == 3 * floor, (refused.value.needed, lost)


@pytest.fixture
def compilation_cache(tmp_path):
    """The process's compilation cache named at a directory of the test's own while it runs, as a process that
    sets JAX_COMPILATION_CACHE_DIR names it; nothing compiles in it."""
    named = jax.config.jax_compilation_cache_dir
    jax.config.update("jax_compilation_cache_dir", str(tmp_path / "xla"))
    yield tmp_path / "xla"
    jax.config.update("jax_compilation_cache_dir", named)


@pytest.mark.gpu(reason="a program's admission charges a GPU's room outside XLA's pool alone")
@pytest.mark.compiles_at_run(reason=AT_RUN)
def test_a_step_whose_admission_refuses_every_candidate_is_refused_by_its_search_naming_it():
    """A fit search whose every candidate's admission refuses it (`dew.communicators.CommunicatorRoom`: the
    runtime's need past the room the pool left) asks each candidate as a step that misses, and refuses the
    step naming that admission, never ending at the first candidate's (row 12131's review: a losing rung's
    admission ended the search), nor recording any rung it asked as fitting (`PlanRefused.asked`, what the
    search says of each rung, `FitSearch.said`; review of row 12131: a refused rung with no shortfall was
    said to fit)."""
    import numpy as np
    import optax

    from dew.objectives.lm import LMObjective
    from dew.registry import models
    from dew.training import Trainer
    from dew.training.planning import PlanRefused

    device = jax.devices()[0]
    gpu = communicators.ordinal(device)
    starved = communicators.Needs(collective={}, exchanged={}, permuted={}, connections={},
                                  runtime={gpu: 2 * GIB}, seconds=1.0)
    model = models.build("causal_transformer", vocab_size=64, emb_features=32, num_layers=2, num_heads=2,
                         mlp_features=64, max_seq_len=8)
    trainer = Trainer(LMObjective(model, seq_len=8), optax.sgd(0.1), key=jax.random.key(0))
    trainer.device_mesh = jax.sharding.Mesh(np.array([device]), ("data",))
    # Its state placed under the process's own sizing: the starved one holds the step's search alone.
    state, _, _ = trainer.place()
    held = communicators.held()
    communicators.hold(communicators.Sizing(starved, 0.95, 0.9, {gpu: 2 * GIB}, {gpu: GIB}))
    try:
        with pytest.raises(PlanRefused) as refused:
            trainer.compile(state, {"text": np.zeros((2, 9), np.int32)})
    finally:
        communicators.hold(held)
    assert isinstance(refused.value.__cause__, CommunicatorRoom), refused.value.__cause__
    outcomes = [asked["outcome"] for asked in refused.value.asked]
    assert outcomes and "fits" not in outcomes, refused.value.asked


@pytest.mark.compiles_at_run(reason=AT_RUN)
def test_a_program_whose_keywords_are_named_as_its_own_call_runs():
    """Both call paths pass keywords through to a locally defined program after warming it."""
    from typing import NamedTuple

    from dew.nn.kernels import options

    class Loss(NamedTuple):
        value: jax.Array

    def named(x, *, args, kwargs, executable):
        return Loss(x * args + kwargs - executable)

    compiled = options.program(named)
    given = {"args": jnp.float32(2.0), "kwargs": jnp.float32(3.0), "executable": jnp.float32(1.0)}
    x = jnp.arange(3.0)
    with options.collecting() as warm:
        compiled(x, **given)
    # Its local result class cannot be exported, but a warm pass still admits the executable it runs.
    executable, *_ = compiled.resolved(x, **given)
    assert not warm and warm.live[id(executable)] is executable
    for call in (compiled, options.Fetched(compiled)):
        ran = call(x, **given)
        assert jax.device_get(ran.value).tolist() == [2., 4., 6.]


@pytest.mark.gpu(reason="a program's admission charges a GPU's room outside XLA's pool alone")
@pytest.mark.compiles_at_run(reason=AT_RUN)
def test_a_first_run_that_fails_raises_to_its_caller_and_stays_charged_as_not_run():
    """A program's first run that fails on its devices, as an asynchronous one does where its outputs are
    awaited, raises its error to its caller (`communicators.called`), whoever calls it, never swallowed,
    and the program stays charged as not run (review of row 12131's P0: the error was handed back as
    outputs, a caller discarding them never told)."""
    class Refused:
        """Outputs whose run the devices refused, as a GPU reports it once they are awaited."""

        def block_until_ready(self):
            raise jax.errors.JaxRuntimeError("RESOURCE_EXHAUSTED: the devices refused the run")

    gpu = communicators.ordinal(jax.devices()[0])
    roomy = communicators.Needs(collective={}, exchanged={}, permuted={}, connections={}, runtime={gpu: 0},
                                seconds=1.0)
    probe = jax.jit(lambda x: x * 3.0).lower(jnp.ones(2)).compile()
    program = jax.jit(lambda x: x * 2.0).lower(jnp.ones(2)).compile()
    held = communicators.held()
    communicators.hold(communicators.Sizing(roomy, 0.95, 0.9, {gpu: 0}, {gpu: 1 << 40}))
    try:
        communicators.admit(program, free=lambda gpu: 1 << 40)
        ahead = _charged(probe, gpu)
        with pytest.raises(jax.errors.JaxRuntimeError):
            communicators.called(program, Refused)
        assert _charged(probe, gpu) == ahead
    finally:
        communicators.hold(held)


def _charged(program, gpu: int) -> int:
    """What admitting `program` charges on `gpu` past its free bytes, none free: the refusal's need."""
    with pytest.raises(CommunicatorRoom) as refused:
        communicators.admit(program, free=lambda gpu: 0)
    return refused.value.needed[gpu]


@pytest.mark.gpu(reason="a program's admission charges a GPU's room outside XLA's pool alone")
@pytest.mark.compiles_at_run(reason=AT_RUN)
def test_a_settled_plan_charges_no_later_program_for_one_its_search_passed_over(monkeypatch):
    """A fit whose search compiled the step whole, which missed, and split, which fits, and ran the split
    step charges every later program its own load alone, what the step's first run measured: never the
    passed-over rung's, released with its executable, nor the step's or the programs its state was placed
    by, which ran (row 12131: 24 kept beside a 4B run's step left an all-reduce no room; review: losers and
    programs that ran stayed charged for ever)."""
    import gc

    from affine_run import Replaying
    from test_plan import BATCH, ROWS, free, lm, needs

    from dew.data.dataset import Loader
    from dew.nn.kernels import options

    whole, halves = needs(monkeypatch, lm(split=1)), needs(monkeypatch, lm(split=2))
    assert halves < whole, (halves, whole)
    free(monkeypatch, (whole + halves) // 2)
    options.release()
    gc.collect()
    gpu = communicators.ordinal(jax.devices()[0])
    roomy = communicators.Needs(collective={}, exchanged={}, permuted={}, connections={}, runtime={gpu: 0},
                                seconds=1.0)

    def compiled(scale: float):
        return jax.jit(lambda x: x * scale).lower(jnp.ones(2)).compile()

    probe = compiled(2.0)
    held = communicators.held()
    communicators.hold(communicators.Sizing(roomy, 0.95, 0.9, {gpu: 0}, {gpu: 1 << 40}))
    try:
        alone = _charged(probe, gpu)
        # One program admitted and not run: the charge each such program adds to a later admission.
        pending = compiled(3.0)
        communicators.admit(pending, free=lambda gpu: 1 << 40)
        each = _charged(probe, gpu) - alone
        del pending
        gc.collect()
        assert _charged(probe, gpu) == alone
        # A fit whose search compiles the step whole, which misses, and split, which fits, its first run's
        # completion seen (`dew.training.memory.first_run`): its passed-over rung released, its plan's run, so
        # nothing is charged ahead of a later program, which is charged its own load alone, what that first
        # run measured.
        trainer = lm()
        rows = Replaying(lambda position: {"text": jax.device_get(BATCH["text"])})
        trainer.fit(Loader(lambda partition: rows, None, None, ROWS), steps=1)
        assert len(trainer.plan["probes"]) >= 2 and trainer.plan["split"] > 1, trainer.plan["probes"]
        gc.collect()
        measured = communicators._RESIDENT.cost.get(gpu, communicators.PROGRAM_FLOOR)
        assert _charged(probe, gpu) == measured, (alone, each, measured)
    finally:
        communicators.hold(held)


@pytest.mark.gpu(reason="a program's admission charges a GPU's room outside XLA's pool alone")
@pytest.mark.compiles_at_run(reason=AT_RUN)
def test_an_inspected_runs_sampled_step_is_taken_as_run_once_it_completes():
    """A run inspecting every other step runs its plain step on its first step and its sampled step, a
    program of its own, on its second: each is taken as run as its own first run completes, at the runner
    that calls it (`dew.communicators.called`), so neither is charged ahead of a later program once both
    ran (review of row 12131's P0: the sampled step, run after the fit's one first-run wait, stayed
    charged for ever)."""
    import gc

    import optax
    from affine_run import Replaying
    from test_plan import BATCH, ROWS

    from dew.data.dataset import Loader
    from dew.nn.kernels import options
    from dew.objectives.lm import LMObjective
    from dew.registry import models
    from dew.training import Trainer
    from dew.training.inspection import Inspection

    options.release()
    gc.collect()
    gpu = communicators.ordinal(jax.devices()[0])
    roomy = communicators.Needs(collective={}, exchanged={}, permuted={}, connections={}, runtime={gpu: 0},
                                seconds=1.0)
    probe = jax.jit(lambda x: x * 2.0).lower(jnp.ones(2)).compile()

    held = communicators.held()
    communicators.hold(communicators.Sizing(roomy, 0.95, 0.9, {gpu: 0}, {gpu: 1 << 40}))
    try:
        model = models.build("causal_transformer", vocab_size=64, emb_features=16, num_layers=1, num_heads=2,
                             mlp_features=32, max_seq_len=16)
        trainer = Trainer(LMObjective(model, seq_len=16), optax.sgd(0.1), key=jax.random.key(0),
                          advanced=TrainerAdvanced(inspection=Inspection(every=2)))
        rows = Replaying(lambda position: {"text": jax.device_get(BATCH["text"])})
        trainer.fit(Loader(lambda partition: rows, None, None, ROWS), steps=2)
        gc.collect()
        measured = communicators._RESIDENT.cost.get(gpu, communicators.PROGRAM_FLOOR)
        assert _charged(probe, gpu) == measured, measured
    finally:
        communicators.hold(held)


def test_the_sized_pool_is_recorded_with_what_it_left_room_for(monkeypatch):
    """Budget every group once, including the cross-rank group already created by the join."""
    monkeypatch.setenv("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.97")
    monkeypatch.delenv("XLA_PYTHON_CLIENT_PREALLOCATE", raising=False)
    sized = communicators.sized_pool(measure=lambda: NEEDS, memories=lambda: MEMORY, cuda=True, opened=False)
    assert sized is not None and sized.bound == 0.97
    assert float(os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"]) == sized.share < 0.97
    assert sized.needed == NEEDS.needed(EVERY, MEMORY, runtime=True)
    assert sized.room == {gpu: free - int(sized.share * total) for gpu, (free, total) in MEMORY.items()}
    assert sized.record()["room"] == {str(gpu): room for gpu, room in sized.room.items()}
    joined = communicators.sized_pool(measure=lambda: NEEDS, memories=lambda: MEMORY, cuda=True,
                                      opened=False, processes=2)
    assert joined is not None and joined.share < sized.share
    assert joined.needed == {gpu: taken + NEEDS.collective[2] for gpu, taken in sized.needed.items()}
    one = communicators.sized_pool(measure=lambda: None, memories=lambda: {0: MEMORY[0]}, cuda=True,
                                   opened=False, processes=2)
    assert one is not None and one.room[0] == MEMORY[0][0] - int(one.share * MEMORY[0][1])
    # Simulate rank one. The barrier consumed 1 GiB and the allocator grew by 1 GiB.
    resident = communicators.Resident()
    used = resident.joined(one, (-1, 0), 2, ({0: 2 * GIB}, {0: 0}), ({0: 0}, {0: GIB}))
    assert used.needed == {0: GIB}
    resident.admit(Collectives(frozenset({(-1, 0)})), used.needs, used.room, lambda _: 0)
    with pytest.raises(CommunicatorRoom):
        resident.admit(Collectives(frozenset({(0, -1)})), used.needs, used.room, lambda _: 0)


def a_program_on_this_gpu_is_admitted_against_the_room_its_pool_left(tmp_path):
    """A GPU flow's cell (tests/test_gpu_training.py): a program compiled through Dew's compile point
    (`options.program`) on this host's GPU is admitted against the sizing the process holds: refused before
    it runs, naming the GPU's bytes, where the room left outside XLA's pool holds less than the runtime
    needs, and admitted with its code held to what the GPU has free where the room holds it."""
    import jax.numpy as jnp

    from dew.nn.kernels import options

    gpu = jax.devices("gpu")[0]
    ordinal = communicators.ordinal(gpu)
    needs = Needs(collective={}, exchanged={}, permuted={}, connections={}, runtime={ordinal: 2**20},
                  seconds=1.0)
    rows = jax.device_put(jnp.ones(8), gpu)
    held = communicators.held()
    try:
        communicators.hold(communicators.Sizing(needs, 0.95, 0.9, {ordinal: 1}, {ordinal: 1}))
        with pytest.raises(CommunicatorRoom) as refused:
            options.program(lambda x: x * 3.0).compiled(rows)
        assert refused.value.room == {ordinal: 1}
        communicators.hold(communicators.Sizing(needs, 0.95, 0.9, {ordinal: GIB}, {ordinal: GIB}))
        assert float(options.program(lambda x: x * 5.0)(rows)[0]) == 5.0
    finally:
        communicators.hold(held)


COMPILED_ON_GPU = """\
import json

import jax
import jax.numpy as jnp

events = []
jax.monitoring.register_event_listener(lambda event, **_: events.append(event))
from dew import communicators
from dew.communicators import Needs
from dew.nn.kernels import options


def tripled(rows):
    return rows * 3.0


gpu = jax.devices("gpu")[0]
ordinal = communicators.ordinal(gpu)
needs = Needs(collective={}, exchanged={}, permuted={}, connections={}, runtime={ordinal: 2**20}, seconds=1.0)
communicators.hold(communicators.Sizing(needs, 0.95, 0.9, {ordinal: 2**30}, {ordinal: 2**30}))
assert float(options.program(tripled)(jax.device_put(jnp.ones(8), gpu))[0]) == 3.0
print(json.dumps([events.count("/jax/compilation_cache/compile_requests_use_cache"),
                  events.count("/jax/compilation_cache/cache_hits")]))
"""
"""A process that compiles a program on its GPU through Dew's compile point under a sizing that admits it,
printing its compilation-cache requests and hits."""


def a_program_loaded_from_the_compilation_cache_is_admitted_from_its_kept_communicators(tmp_path):
    """A GPU flow's cell (tests/test_gpu_training.py): a program a process compiled and admitted on its GPU
    keeps its communicators in Dew's cache under its executable's fingerprint (`collectives_kept`), and a
    second process that loads it from the compilation cache, every request a hit, admits it from that
    record as it is, the file neither rewritten nor replaced (row 3316, 3474)."""
    cache, compiled = tmp_path / "cache", tmp_path / "xla"
    environment = {**os.environ, "XDG_CACHE_HOME": str(cache), "JAX_COMPILATION_CACHE_DIR": str(compiled),
                   "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "0",
                   "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES": "0"}
    kept = compiled / "dew-communicators" / str(code_digest("dew.communicators"))

    def ran() -> tuple[list[int], dict[str, tuple[int, int]]]:
        done = subprocess.run([sys.executable, "-c", COMPILED_ON_GPU], check=True, env=environment,
                              capture_output=True, text=True)
        requests = json.loads(done.stdout.strip().splitlines()[-1])
        return requests, {path.name: (path.stat().st_ino, path.stat().st_mtime_ns) for path in kept.iterdir()}

    _, written = ran()
    (requests, hits), read = ran()
    assert len(written) == 1 and read == written
    assert requests and hits == requests




def stated_of(program: jax.stages.Lowered) -> communicators.Stated:
    """What a GPU compile reads of `program`'s collectives, an operation at a time
    (`compiling._requirements`)."""
    from jax.extend.mlir import ir

    read = communicators.Stated()

    def visit(op):
        if op.name in communicators.STATED:
            read.read(op)
        return ir.WalkResult.ADVANCE

    program.compiler_ir("stablehlo").operation.walk(visit)
    return read


@pytest.mark.mesh(devices=4)
def test_a_program_whose_module_goes_unread_is_admitted_by_its_shardings_and_its_own_collectives():
    """A compiled step whose module is beyond what XLA serializes (a large model's) is admitted by what it is
    estimated to make (`split_over`): a group along its weights' axis, one along its batch's and every
    device together, the collectives its partitioner writes, which hold those its module states; and the
    all-to-all its manual region states (an expert exchange's), read off the lowering Dew compiled it from.
    One whose lowering went unread (a compilation cache's) has each group taken as an exchange's too."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    mesh = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("data", "fsdp"))
    devices = tuple(range(4))

    def step(weights, batch):
        def exchanged(rows):
            return jax.lax.all_to_all(rows, "fsdp", 0, 0, tiled=True)

        routed = jax.shard_map(exchanged, mesh=mesh, in_specs=PartitionSpec("fsdp"),
                               out_specs=PartitionSpec("fsdp"))(batch)
        return jnp.sum(routed @ weights)

    weights = jax.ShapeDtypeStruct((8, 8), jnp.float32, sharding=NamedSharding(mesh, PartitionSpec("fsdp")))
    batch = jax.ShapeDtypeStruct((4, 8), jnp.float32, sharding=NamedSharding(mesh, PartitionSpec("data")))
    program = jax.jit(step).lower(weights, batch)
    compiled = program.compile()
    place = {device: position for position, device in enumerate(mesh.devices.flat)}
    fsdp = {tuple(sorted(place[device] for device in row)) for row in mesh.devices}
    along = fsdp | {tuple(sorted(place[device] for device in row)) for row in mesh.devices.T} | {devices}
    unread = communicators.split_over(compiled, devices)
    assert unread.estimated and {tuple(sorted(group)) for group in unread.groups} == along
    assert {tuple(sorted(group)) for group in unread.exchanges} == along
    read = stated_of(program)
    assert read.collectives() is not None, read
    communicators.lowered(compiled, read)
    stated = communicators.split_over(compiled, devices)
    assert {tuple(sorted(group)) for group in stated.exchanges} == fsdp, stated
    made = communicators.collectives_of(compiled, devices)
    assert {tuple(sorted(group)) for group in made.groups | made.exchanges} <= along, (made, stated)


@pytest.mark.mesh(devices=8)
def test_a_program_whose_module_goes_unread_is_charged_its_permutes_past_neighbours_on_every_device():
    """A program whose module goes unread, split over its data alone, whose manual region sends along its
    mesh's other axis past a neighbour (a scan's shift of two, each first device's to its third alone) and
    sums along it is charged that pair: where its lowering went unread, every directed pair along each axis
    of its mesh, one no argument splits over too (its shardings' axes' neighbours alone were); where it was
    read, its pairs on a clique of every device of the program, as a module's reader charges a permute
    (`collectives_of`), those past the highest it names among them (they were left out, charged on no
    GPU)."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    mesh = Mesh(np.asarray(jax.devices()[:8]).reshape(2, 4), ("data", "sequence"))
    devices = tuple(range(8))

    def step(rows):
        def shifted(rows):
            return jax.lax.psum(jax.lax.ppermute(rows, "sequence", [(0, 2)]), "sequence")

        return jax.shard_map(shifted, mesh=mesh, in_specs=PartitionSpec("data"),
                             out_specs=PartitionSpec("data"))(rows)

    rows = jax.ShapeDtypeStruct((4, 8), jnp.float32, sharding=NamedSharding(mesh, PartitionSpec("data")))
    program = jax.jit(step).lower(rows)
    compiled = program.compile()
    unread = communicators.split_over(compiled, devices)
    assert unread.estimated and {(0, 2), (4, 6)} <= unread.permutes[devices], unread
    read = stated_of(program)
    assert read.collectives() is not None, read
    communicators.lowered(compiled, read)
    assert communicators.split_over(compiled, devices).permutes == {devices: frozenset({(0, 2), (4, 6)})}
