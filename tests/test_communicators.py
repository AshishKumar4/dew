"""The room NCCL's communicators take outside XLA's pool (ledger 2901): measured once per configuration by a
child process before the backend opens and kept in Dew's cache, the pool's share held to leave it at NCCL's
full speed, the run's share its upper bound, and a compiled program whose communicators need more room than
Dew left them refused before it runs, never left to stall in a collective. The measurement itself needs two
GPUs, which a two-GPU run of the check makes; here it is the child's report, as the parent reads it."""

import json
import os
import subprocess
import sys

import jax
import pytest

from dew import communicators
from dew._code import code_digest
from dew.communicators import Collectives, CommunicatorRoom, Needs

AT_RUN = "its programs compiled and admitted as it runs them, against the GPU's live room, no check-1 site"
"""Why a test here compiles at its run (`compiles_at_run`): what it checks is a program's admission against
the room its GPU holds as each compile runs, which a part's prepare, its device computing nothing, has none
of to compile ahead (rows 12622 to 12628)."""

GIB = 2**30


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


EVALUATED = {"two nodes' data, fsdp within each": {"fsdp": 8}, "fsdp across both nodes": {"fsdp": 16},
             "experts apart": {"fsdp": 4, "expert": 2}, "tensor pairs": {"fsdp": 4, "tensor": 2},
             "sequence pairs": {"fsdp": 4, "sequence": 2}}
"""The meshes over two nodes of eight H100s a run's evaluation is compiled on beside its training step
(`test_a_runs_evaluation_makes_no_communicator_its_training_step_does_not`): their axes, the data axis the
rest; with experts, the decoder's feed-forward a mixture."""


@pytest.mark.parametrize("mesh", list(EVALUATED))
def test_a_runs_evaluation_makes_no_communicator_its_training_step_does_not(mesh):
    """A run's evaluation, its scoring and loss programs and the gather of what they return to the host
    (`dew.collective.collective_host`'s planned groups and their replicating programs), as XLA's GPU compiler
    compiles them for two nodes of eight GPUs, each a host of its own, makes no communicator its training
    step does not (`communicators.collectives_of`): its first collective, hours into a run, brings up no NCCL
    connection across the nodes for XLA's first-run rendezvous to wait out (rows 16109, 19832)."""
    import optax
    from jax.sharding import NamedSharding, PartitionSpec
    from model_support import memory_limited_to
    from token_support import token_rows

    from dew.collective import gather_groups, replicated_whole
    from dew.data.dataset import Loader, replayed
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_block import Mixture
    from dew.nn.kernels import generation, refusals
    from dew.nn.kernels.options import collecting
    from dew.objectives.lm import LMObjective, Perplexity
    from dew.training import MeshSpec, Trainer, ahead
    from dew.training.distributed import trainer_scope

    axes = EVALUATED[mesh]
    rows = token_rows(256, 16, 33)
    data = Loader(replayed(lambda partition: iter([rows] * 4)), replayed(lambda partition: iter([rows])),
                  batch=16, records=None)
    model = CausalTransformer(vocab_size=256, num_layers=2, emb_features=64, num_heads=2, head_dim=32,
                              mlp_features=128, max_seq_len=32,
                              mixture=Mixture(experts=4, top_k=2) if "expert" in axes else None)
    devices = generation.compile_only_gpus("sm90", 16, memory_limited_to(2**36), hosts=2)
    trainer = Trainer(LMObjective(model, 32), optax.adamw(1e-3), key=0, mesh=MeshSpec(**axes).build(devices))
    with (trainer_scope(trainer), ahead.stepping_whole(), generation.assumed("sm90", portable=True),
          refusals.certifying(devices[0])):
        plan = trainer._fit_plan(data, steps=2, eval_every=1, log_every=1, metrics=[Perplexity()])
        trainer._reading(data, steps=2)
        start = trainer._started()
        planned = trainer._compiled_plan(start.abstract, ahead.step_batch(trainer, rows), None,
                                         placed=start.placed_variables)
        trained = ahead.started(trainer, start, planned, None)
        scoring = ahead.started(trainer, start, planned, plan)
        evaluated = [compiled for digest, (compiled, _) in scoring.items() if digest not in trained]
        # What each scoring program returns sharded over the mesh, its scores laid out as its batch rows
        # are: gathered whole to every host in the groups `collective_host` plans, each by its one
        # replicating program (`dew.collective.replicated_whole`).
        for compiled in list(evaluated):
            sharded = [jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=leaf.sharding)
                       for leaf in jax.tree.leaves(compiled.out_info)
                       if isinstance(leaf.sharding, NamedSharding) and leaf.sharding.spec != PartitionSpec()]
            for group in gather_groups(sharded):
                with collecting() as collected:
                    replicated_whole([sharded[position] for position in group])
                evaluated += collected.values()

    def made(compiled) -> Collectives:
        placed = next(leaf for leaf in jax.tree.leaves((compiled.input_shardings, compiled.output_shardings))
                      if isinstance(leaf, NamedSharding))
        return communicators.collectives_of(compiled, tuple(device.id for device in placed.mesh.devices.flat))

    held = made(planned.executable)
    assert evaluated and held.groups
    added = [made(compiled).beyond(held) for compiled in evaluated]
    assert added == [Collectives()] * len(evaluated), added
