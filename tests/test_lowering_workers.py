"""Worker isolation, Triton lowering reuse and launch placement."""

import contextlib
import dataclasses
import types

import jax
import jax.numpy as jnp
import kernel_compile as kc
import numpy as np
import pytest
from generation_support import COMPILES_FOR_TPU, COMPILES_ON_CPU
from process_support import fresh

from dew.nn.kernels import chunked_launch, fla_gdn, generation, launch_names, lowering_workers

SOLVE = {"chunk": 64, "sub": 16, "interpret": False}
"""fla's kkt solve's options (`fla_gdn.KktSolve`): a Triton launch over 64-token chunks."""


def _solve_shapes(tokens: int, sharding) -> tuple[jax.ShapeDtypeStruct, ...]:
    """fla's kkt solve's operands over a row of `tokens` on `sharding`: bf16 keys `[1, tokens, 1, 64]`, the
    fp32 cumulated decay and the bf16 write gate `[1, tokens, 2]`."""
    return (jax.ShapeDtypeStruct((1, tokens, 1, 64), jnp.bfloat16, sharding=sharding),
            jax.ShapeDtypeStruct((1, tokens, 2), jnp.float32, sharding=sharding),
            jax.ShapeDtypeStruct((1, tokens, 2), jnp.bfloat16, sharding=sharding))


def _solved(op, k, g, beta, *, bound: bool = False):
    """`op` (a `fla_gdn.KktSolve`) over keys `k`, decay `g` and write gate `beta`, the rows' own chunks
    (`chunked_launch.sequences`), as `SOLVE` launches it: called, or bound (`KernelOp.bind`) where `bound`."""
    spans = chunked_launch.sequences(*k.shape[:2], chunk=SOLVE["chunk"])
    return (op.bind if bound else op)(k, g, None, beta, *spans, **SOLVE)


def test_a_replayed_launch_is_typed_as_its_call_its_weakly_typed_operands_among_them():
    """A launch's call replayed alone on a mesh none of its axes map (`replay.replayed`, as a certification's
    capture replays it): its program takes each operand as the call typed it, a weakly typed one weak, as a
    lowering worker's recipe states it (`lowering_workers._Array`); its kernels' names read its operands'
    weak types, so a replay typing every operand strongly named them apart from its worker's (row 19911)."""
    from dew.nn.kernels import replay

    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("launch",))
    whole = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    closed = jax.make_jaxpr(lambda weak, strong: weak * strong)(
        jax.ShapeDtypeStruct((8,), jnp.float32, weak_type=True, sharding=whole),
        jax.ShapeDtypeStruct((8,), jnp.float32, sharding=whole))
    placed = lowering_workers.Certifying(mesh, frozenset(), concrete=True, checked=False)
    lowered = replay.replayed(closed, placed, name="replayed")
    assert [each.weak_type for each in jax.tree.leaves(lowered.in_avals)] == [True, False]

SETTINGS = ("every slot read", "slots reached", "staged verify", "held rows", "fanned streams",
            "part of a model", "watched positions", "live rows", "discovered probes", "loss scale",
            "moving weights", "example groups", "admitted batch", "host rate", "padded tables")
"""What a served or a training step states for its own layers, and a checkpoint's read for its host tables
(`_stating`)."""


def _stating(setting: str):
    """The context a step, or a checkpoint's read, makes to state `setting` (`SETTINGS`)."""
    from flax import linen as nn

    from dew import quantization
    from dew.distributed.held_rows import HeldRows, TableRows
    from dew.nn import inspection, kv_cache, scoped
    from dew.training import compiler, memory, transaction

    rows = jnp.zeros(2, bool)
    return dict(zip(SETTINGS, (
        lambda: kv_cache.reaching(None), lambda: kv_cache.reaching(40), kv_cache.staged,
        lambda: kv_cache.holding(rows), lambda: scoped.fanned_streams(nn.Dense(1, parent=None), 2),
        lambda: inspection.component("backbone"), lambda: inspection.watched_positions(rows),
        lambda: inspection.counted(rows), inspection.discovering,
        lambda: inspection.unscaled(jnp.float32(2)), quantization.moving_weights,
        lambda: transaction.example_groups(2, 0), compiler.host_admitted,
        lambda: memory.host_memory_stated(1e10),
        lambda: HeldRows((TableRows(("embedding",), 0, 6, 8),)).reading()), strict=True))[setting]()


@pytest.mark.parametrize("setting", SETTINGS)
def test_a_kernel_keeps_its_portable_context_in_each_setting_a_step_makes_of_its_layers(setting):
    """The contexts a kernel is priced and named in (`options.price_context`, `kernel_context`) within each
    setting a step's own layers or a checkpoint's read take and no kernel does: those outside it, so a
    price, a verdict or a lowering another process kept is read. One such setting unregistered left every
    kernel traced in it without a context, priced and lowered afresh."""
    from dew.nn.kernels import options

    outside = options.price_context(), options.kernel_context()
    with _stating(setting):
        inside = options.price_context(), options.kernel_context()
    assert None not in outside and inside == outside


def test_a_solvers_model_call_keeps_its_portable_context_within_marked_arithmetic():
    """A model a solver's step calls within arithmetic marked to round alone (`precision.rounding_alone`),
    the mark lifted for it (`rounding_as_compiled`): its kernels priced and named in the contexts they have
    outside it, the mark's setting at its default as one never set and its operations' attributes none; and
    within a block marking its operations with others, in one that states them."""
    from jax.experimental.xla_metadata import set_xla_metadata

    from dew.nn import precision
    from dew.nn.kernels import options

    outside = options.price_context(), options.kernel_context()
    with precision.rounding_alone(), precision.rounding_as_compiled():
        assert (options.price_context(), options.kernel_context()) == outside
    with set_xla_metadata(stage="solver"):
        marked = options.price_context()
    assert None not in (*outside, marked) and marked != outside[0]


@pytest.mark.parametrize("block", [None, 3], ids=["sampled", "speculative"])
def test_every_projection_a_served_step_traces_is_priced_in_a_portable_context(block, tmp_path):
    """A paged server's admitting and decoding steps, sampled and drawing speculative blocks: every projection
    their programs trace reads a portable price context (`options.price_context`), none left without one by
    what a step states of its cache's reads (the slots its rows reach, `kv_cache.reaching`) and writes (a
    staged verify), so its kernels' prices and lowerings are kept and read across processes. Its steps are
    traced here, under a cache of its own: no earlier process's restart (`restarts.kept_here`) hands them over
    untraced."""
    from model_support import decoder, initialized
    from serving_support import projections_priced

    from dew._cache import enable_compilation_cache
    from dew.inference import PagedKV, Server, TextGeneration
    from dew.sampling import Sampling, Speculative

    model = decoder().clone(max_seq_len=128, num_nextn_predict_layers=2)
    lone = TextGeneration(model, initialized(model, jnp.ones((1, 4), jnp.int32)),
                          sampling=Sampling(
                              temperature=0.0, strategy=None if block is None else Speculative(block=block)))
    shared = jax.config.jax_compilation_cache_dir
    enable_compilation_cache(str(tmp_path))
    try:
        with projections_priced() as priced:
            server = Server.from_task(lone, slots=2, capacity=64, cache=PagedKV(page_size=4, pages=40))
            prompts = [(1, 2, 3, 4, 5), (6, 7)]
            tickets = [server.submit(prompt, 9, key=key) for key, prompt in enumerate(prompts)]
            server.run()
    finally:
        enable_compilation_cache(shared)
    assert all(ticket.result() is not None for ticket in tickets)
    assert priced and None not in priced, len(priced)


class _Attached:
    """A GPU of a running backend as a parent's step holds it: `device`'s platform, kind and id, on another
    host's process, its client no compile-only runtime's (`_devices.deviceless`)."""

    def __init__(self, device) -> None:
        self.platform, self.device_kind, self.id = device.platform, device.device_kind, device.id
        self.process_index = device.process_index + 1
        self.client = types.SimpleNamespace(runtime_type="stream_executor")


def test_a_kernels_context_states_a_parents_attached_gpus_as_the_compile_only_ones_its_workers_rebuild():
    """A parent's mesh of attached GPUs, on its hosts' processes, and the mesh its lowering workers rebuild
    of it, compile-only GPUs of their kind and ids in the worker's own process (`Placement.mesh`): one mesh
    as a kernel's context states it (`options.price_context`'s `provenance`, `kernel_context`'s), two as a
    program's price does, whose XLA compile tunes on an attached GPU alone. A kernel's context stated where
    each device ran, so a parent on its own GPUs named every kernel its workers lowered apart from theirs,
    and lowered each again."""
    from dew.nn.kernels import options

    parent = kc._device("sm90")
    taken = lowering_workers.Certifying(parent, frozenset(), concrete=True, checked=False)
    rebuilt = lowering_workers.Placement.of(taken).mesh()
    attached = types.SimpleNamespace(empty=False, shape=parent.shape, axis_types=parent.axis_types,
                                     devices=np.vectorize(_Attached, otypes=[object])(parent.devices))
    assert options._price_mesh(attached, provenance=False) == options._price_mesh(rebuilt, provenance=False)
    assert options._price_mesh(attached) != options._price_mesh(rebuilt)


@COMPILES_FOR_TPU
@pytest.mark.usefixtures("libtpu_shared")
@pytest.mark.parametrize(("chip", "widths"), [("v5e", (2, 16)), ("v5p", (8, 16))])
def test_a_map_certified_on_a_tpu_is_placed_over_compile_only_tpus_of_a_topology_holding_it(chip, widths):
    """A map staged on a TPU's abstract mesh, certified on a TPU of its generation, is placed over
    compile-only TPUs of the smallest topology of the generation holding it (`generation.tpu_topology`), wider
    than the generation's catalog topology among them: a v5e's sixteen over v5e:4x4's chips (row 17416: a CUDA
    target was asked for a v5e's compile facts)."""
    tpu = generation.compile_only_tpus(kc.TPU_TOPOLOGIES[chip])[0]
    manual = jax.sharding.AxisType.Manual
    for width in widths:
        held = jax.sharding.AbstractMesh((width,), ("x",), axis_types=(manual,))
        mapped = lowering_workers.Placement.mapped(tpu, held, checked=False).mesh()
        assert mapped.shape == {"x": width}, (chip, width)
        assert {device.device_kind for device in mapped.devices.flat} == {tpu.device_kind}


_PRICED_AFTER = """
import json, sys
if sys.argv[1] == "pallas first":
    from jax.experimental import pallas
import dew._cache
from jax.experimental import pallas
from dew.nn.kernels import options
print(json.dumps(repr(options.price_context())))
"""


def test_a_kernels_price_context_is_one_whichever_of_pallas_and_dew_a_process_imported_first():
    """The context a kernel is named in (`options.price_states`) in a process that imported Pallas before
    Dew, whose states JAX placed before Dew's contexts, and in one that imported it after, as a lowering
    worker does: one context. Each state read by its place, every kernel a worker lowered for a parent that
    imported Pallas first was named apart from its parent's and lowered again (a cold MLA step's 42)."""
    first, after = (fresh(_PRICED_AFTER, order) for order in ("pallas first", "dew first"))
    assert first == after != "None"


@COMPILES_ON_CPU
def test_a_lowering_workers_provider_is_asked_for_its_launchs_triton_lowerings():
    """A worker intercepts the launch and keys the real Triton lowering for reuse by the parent."""
    from dew.nn.kernels import kept_lowerings

    asked = []

    class Asked(kept_lowerings.PallasLowerings):
        def lookup(self, request):
            asked.append(self.keyed(request))

    mesh = jax.sharding.Mesh(generation.compile_only_gpus("sm90")[:1], ("data",))
    placed = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    keys = jax.ShapeDtypeStruct((1, 128, 2, 64), jnp.bfloat16, sharding=placed)
    decay = jax.ShapeDtypeStruct((1, 128, 2), jnp.float32, sharding=placed)
    beta = jax.ShapeDtypeStruct((1, 128, 2), jnp.bfloat16, sharding=placed)
    with (generation.assumed("sm90"), jax.sharding.use_abstract_mesh(generation.gpu_mesh(mesh, "sm90")),
          kept_lowerings.holding(Asked(None, launch_names.kernel_identity))):
        jax.jit(fla_gdn.kkt_solve).trace(keys, decay, beta).lower()
    assert asked and all(asked)


@COMPILES_ON_CPU
@pytest.mark.parametrize("standalone", [True, False], ids=["offered", "called"])
def test_a_certification_keeps_the_callers_precision_through_settlement(standalone):
    """Certify the same Triton launch at two precisions before draining its block. Both
    binaries must correspond to the calls that supplied them, including a standalone
    certification requested after the call was already lowered."""
    import contextvars

    from dew import _records
    from dew.nn.kernels import compiling, options as kernel_options, refusals, report
    from dew.nn.kernels.lowered import kernel_calls

    op = fla_gdn.KktSolve()

    def requested(k, g, beta):
        if not standalone:
            return _solved(op, k, g, beta)
        bound = _solved(op, k, g, beta, bound=True)
        config = bound.heuristics_config
        values = _solved(dataclasses.replace(op, config=config), k, g, beta)
        report.certified(op, bound, config)
        return values

    mesh = kc._device("sm90")
    whole = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    args = _solve_shapes(192 if standalone else 320, whole)
    with kc.compiling_for("sm90", mesh), jax.default_matmul_precision("default"):
        before = {id(launch) for launch in report.certifications()}
        names = set()
        with kc.certifying_aside_afresh(mesh.devices.flat[0]):
            for precision in ("default", "highest"):
                with jax.default_matmul_precision(precision):
                    lowered = jax.jit(requested).lower(*args)
                    names.update(call.name for call in kernel_calls(lowered) if call.kind == "triton")
        certified = {binary.traced for launch in report.certifications() if id(launch) not in before
                     for binary in launch.kernels}
        assert len(names) == 2 and names == certified, (names, certified)

        bound = _solved(op, *args, bound=True)
        opaque = contextvars.ContextVar("custom_state")
        with refusals.scope():
            first = op.remaining(bound)
            for scope in (contextlib.nullcontext(), _records.scoped(opaque, object())):
                with scope:
                    assert op.remaining(bound) == first
                    refusals.refuse_launch(op, bound, first, {op.NAME})
                    relief = op.remaining(bound)
                    assert relief != first
                    # The active scope keeps even an unportable refusal through eviction.
                    kernel_options._local_kernel.cache_clear()
                    with jax.default_matmul_precision("highest"):
                        assert op.remaining(bound) == first
                    assert op.remaining(bound) == relief
            with _records.scoped(opaque, object()):
                assert op.remaining(bound) == first

        # A plain compile begins after its lowering's settlement ended. An intervening eviction
        # may forget the cache entry, but must not make the same program lose a spill.
        with _records.scoped(opaque, object()):
            program = kernel_options.owned_program(requested)
            lowered = program.lower(*args)
            refusals.refuse_launch(op, bound, first, {op.NAME})
            kernel_options._local_kernel.cache_clear()
            assert op.remaining(bound) == relief
            executable = compiling.compiled(lowered, relower=lambda: program.lower(*args))
            del lowered
            kernel_options._local_kernel.cache_clear()
            assert executable is not None and op.remaining(bound) == relief


@COMPILES_ON_CPU
def test_an_aside_spill_takes_relief_when_every_trace_has_a_new_opaque_context():
    import contextvars

    from test_kernel_compile_registers import _shared_refusal

    from dew import _records
    from dew.nn.kernels import options, refusals, report

    mesh = kc._device("sm90")
    whole = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    args = _solve_shapes(256, whole)
    op = fla_gdn.KktSolve()
    opaque = contextvars.ContextVar("client")
    contexts = iter((object(), object()))
    refusal = _shared_refusal()

    def constrained(lowered, compile_it):
        if any(config == first for _, config in refusals._launches(lowered)):
            raise refusal
        return compile_it(lowered)

    def step(k, g, beta):
        with _records.scoped(opaque, next(contexts)):
            return _solved(op, k, g, beta)

    with kc.compiling_for("sm90", mesh), refusals.scope(), kc.certifying_aside_afresh(mesh.devices.flat[0]):
        first = op.remaining(_solved(op, *args, bound=True))
        with report.compiling_alone(constrained):
            lowered = options.owned_program(step).lower(*args)
        launched = refusals._launches(lowered)
        assert launched and all(config != first for _, config in launched)
        assert any(miss.config == first and miss.stepped for miss in refusals.misses())


def test_a_launch_offered_where_no_lowering_worker_can_start_is_lowered_here():
    """A process whose OS refuses it a lowering worker (no memory, no process left): a launch offered to its
    workers is told not lowered there at once, so it is lowered here, never left waiting on a worker none will
    be (a start that failed raised out of the pool, or out of the thread replacing a lost worker, leaving the
    launches queued behind it unresolved)."""
    from concurrent.futures import Future

    pool = lowering_workers._Workers(2, started=lambda: None)
    try:
        offered: Future = Future()
        pool.offer(None, offered)
        with pytest.raises(lowering_workers.NotLowered):
            offered.result(timeout=5)
    finally:
        pool.released()


def _recipe(mesh, arguments=None, states=(), context=None, bound=None) -> lowering_workers.Recipe:
    """The recipe of a launch shipped with `arguments`, the trace `states` and the context variables of
    `context` (none where not given) on `mesh` to a worker holding the bound tables `bound` records (none
    where not given; `lowering_workers._recipe`)."""
    import contextvars

    return lowering_workers._recipe(lowering_workers._Taken(
        op=None, arguments=types.SimpleNamespace(arguments=dict(arguments or {})), config=None,
        target=None, placement=lowering_workers.Certifying(mesh, frozenset(), concrete=True, checked=False),
        states=states, context=contextvars.Context() if context is None else context, axes=()),
        {} if bound is None else bound)


def test_a_recipe_carries_its_placements_own_device_and_none_of_another_clients_of_the_same_id():
    """A shipped launch's states as its recipe carries them (`lowering_workers._recipe`): the compile-only GPU
    its placement holds as the default device, carried by its id for its worker's device of that id, and a
    CPU device of the same id, another client's, left out rather than taken for the GPU (a captured CPU 0
    became the worker's GPU 0 where devices were matched by their ids alone)."""
    import pickle

    from jax._src import config as jax_config

    (gpu,) = generation.compile_only_gpus("sm90", 1)
    cpu = jax.devices("cpu")[0]
    assert cpu.id == gpu.id
    mesh = jax.sharding.Mesh(np.array([gpu]), ("data",))

    def carried(device):
        recipe = _recipe(mesh, states=((jax_config.default_device, device),))
        return [pickle.loads(value) for *_, value in recipe.states]

    assert carried(gpu) == [lowering_workers._Placed(gpu.id)]
    assert carried(cpu) == []


_BANK = ("params", "layers_0", "moe", "wi")
"""An expert bank's parameter path, as a run's tables bind its axes and its dispatch."""

_ENTERED: list[tuple] = []
"""What each `_TablesRead` lowering read: its kernels' context (`options.kernel_context`), the bank's axes
and its dispatch."""


@dataclasses.dataclass(frozen=True)
class _TablesRead(fla_gdn.KktSolve):
    """fla's kkt solve whose lowering, wherever it runs, notes the tables it lowers under (`_ENTERED`)."""

    def lowering(self, arguments, config):
        from dew.nn import sharding
        from dew.nn.kernels import options

        keys = tuple(jax.tree_util.DictKey(name) for name in _BANK)
        _ENTERED.append((options.kernel_context().key, sharding.boxed_at(_BANK),
                         sharding.declared_dispatch(keys)))
        return super().lowering(arguments, config)


def test_consecutive_launches_under_a_runs_tables_ship_them_once_and_lower_under_them():
    """Two launches in a row from within a run's bound tables (`sharding.boxed`: a parameter's axes, an expert
    bank's dispatch), each sent to one worker (`lowering_workers._sent`) that lowers it as a worker's process
    does (`lowered_by_worker`): the first's recipe carries the tables whole, the second's their digests alone,
    its worker holding them (`_Binding`, the tables `_sent` records it took), one size however large the
    tables; and where each launch's op lowers (`_TablesRead`, within its placement: `report.lowered_launch`),
    its worker reads the axes and the dispatch its parent bound and names its kernels as its parent does at
    that point (`options.kernel_context`)."""
    import contextvars

    from flax import linen as nn

    from dew import _cache
    from dew.nn import sharding
    from dew.nn.kernels import options
    from dew.nn.programs import meshless

    (gpu,) = generation.compile_only_gpus("sm90", 1)
    mesh = jax.sharding.Mesh(np.array([gpu]), ("data",))
    whole = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    op = _TablesRead()
    operands = _solve_shapes(192, whole)
    bank = _BANK
    many = {("params", f"layers_{layer}", "mlp", "kernel"): ("embed", "mlp") for layer in range(4096)}
    ambient, sizes = contextvars.copy_context(), {}

    class Worker:
        """A worker's process: each recipe it takes run in a context of its own, its size kept (`sent`)."""

        def __init__(self, sent: list[int]):
            self.sent = sent

        def call(self, function, recipe: bytes):
            self.sent.append(len(recipe))
            return ambient.copy().run(function, recipe)

    def taken(table) -> tuple:
        with (sharding.boxed({bank: ("embed", "mlp"), **table}, {bank: "exchange"}),
              generation.assumed("sm90")):
            bound = _solved(op, *operands, bound=True)
            # The kernels' context where the launch's lowering reads it (`report.lowered_launch`).
            parent = meshless(lambda: options.kernel_context().key, mesh)
            return parent, lowering_workers._Taken(
                op, bound, bound.heuristics_config, generation.gpu_target(),
                lowering_workers.Certifying(mesh, frozenset(), concrete=True, checked=False),
                _cache.trace_states(), contextvars.copy_context(), nn.get_logical_axis_rules())

    def named(axes: dict, dispatch: dict):
        # The kernels' context a launch under these tables lowers in, at its lowering's placement.
        with sharding.boxed(axes, dispatch), generation.assumed("sm90"):
            return meshless(lambda: options.kernel_context().key, mesh)

    for name, table in (("few", {}), ("many", many)):
        held: dict = {}
        for _ in range(2):
            parent, launch = taken(table)
            # The bank's axes name its kernels; its dispatch, read where the launch runs, names none.
            assert named({bank: ("embed", "mlp"), **table}, {}) == parent != named(table, {bank: "exchange"})
            made = lowering_workers._sent(Worker(sizes.setdefault(name, [])), launch, held)
            assert made.error is None, made.error
            assert _ENTERED.pop() == (parent, ("embed", "mlp"), "exchange")
    assert sizes["many"][1] == sizes["few"][1] < sizes["few"][0] < sizes["many"][0], sizes


def test_a_recipe_carries_a_launchs_host_constants_as_themselves_and_its_arrays_by_their_types():
    """A shipped launch's arguments as its recipe carries them (`lowering_workers._recipe`): a call's stated
    group sizes, a NumPy array, as themselves, which its worker's launch reads as its parent's did
    (`row_tiles.whole_tiles`, its tables made on the host), and an array by its shape and dtype (an A100's
    summed forms were refused in its worker, where its sizes shipped as their type alone)."""
    (gpu,) = generation.compile_only_gpus("sm90", 1)
    sizes, tokens = np.full((2,), 1024, np.int32), jnp.zeros((2048, 128), jnp.bfloat16)
    carried = _recipe(jax.sharding.Mesh(np.array([gpu]), ("data",)), {"tokens": tokens, "sizes": sizes})
    assert carried.arguments["sizes"] is sizes
    stated = lowering_workers._Array((2048, 128), "bfloat16", jax.typeof(tokens).mat)
    assert carried.arguments["tokens"] == stated


@pytest.mark.parametrize("activation", ["sigmoid", "silu"])
def test_a_gated_attentions_output_hook_reaches_a_lowering_worker_as_the_function_it_is(activation):
    """A gated attention's output hook (`mixers.attention._gate_of`), which a launch's recipe holds, pickled
    and read back as a lowering worker's recipe ships it, gates alike (row 20065: a closure local to
    `_gate_of` held no name a worker could import, and the recipe did not pickle)."""
    import pickle

    from dew.nn.mixers.attention import _gate_of

    hook = _gate_of(activation)
    shipped = pickle.loads(pickle.dumps(hook))
    keys = jax.random.split(jax.random.key(0))
    output, gate = (jax.random.normal(key, (4, 8), jnp.bfloat16) for key in keys)
    np.testing.assert_array_equal(np.asarray(shipped(output, gate), np.float32),
                                  np.asarray(hook(output, gate), np.float32))

