"""Certification's Mosaic GPU lowerings made by processes of their own (`lowering_workers`): a block
certifying launches beside its trace ships them to lowering workers, and its certification of each reads every
kernel they lowered, lowering none of them again under the interpreter lock its trace runs under."""

import collections
import contextlib
import dataclasses
import json
import subprocess
import sys
import time
import types

import jax
import jax.numpy as jnp
import kernel_compile as kc
import numpy as np
import pytest
from generation_support import COMPILES_FOR_TPU, COMPILES_ON_CPU
from process_support import fresh

from dew.nn.kernels import gemm, generation
from dew.nn.kernels.templates import kept_lowerings, launch_names, lowering_workers


def _certified_aside(rows: int, *, portable: bool = False, assumed: bool = True, meshed: bool = True,
                     placed: bool = True, stand_in: tuple[int, str] | None = None,
                     within=lambda sizes: contextlib.nullcontext()) -> collections.Counter:
    """The lowering workers' and the lowerings' events told as a block certifies a grouped up and down
    projection's gradient over `rows` rows beside its trace on a compile-only sm90 (`portable`, `assumed`,
    `meshed`, `placed` and `stand_in`, `_told`'s), its launches traced in the context `within` makes of its
    traced group sizes."""
    def loss(lhs, up, down, sizes):
        hidden = gemm.gemm(lhs, up, sizes, out_dtype=jnp.bfloat16)
        return gemm.gemm(hidden, down, sizes, out_dtype=jnp.bfloat16).astype(jnp.float32).sum()

    def gradient(lhs, up, down, sizes):
        with within(sizes):
            return jax.grad(loss, argnums=(0, 1, 2))(lhs, up, down, sizes)

    with generation.chosen(grouped_matmul="mosaic"):
        return _told(gradient, (
            ((rows, 2048), jnp.bfloat16), ((8, 2048, 1024), jnp.bfloat16), ((8, 1024, 2048), jnp.bfloat16),
            ((8,), jnp.int32)), portable=portable, assumed=assumed, meshed=meshed, placed=placed,
            stand_in=stand_in)



def _served_aside(widths: list[int]) -> collections.Counter:
    """The lowering workers' and the lowerings' events told as a block certifies a served step's products
    beside its trace on a compile-only sm90: a grouped and a dense projection of each of `widths`, their
    matrices stated settled as an engine's step states its weights (`bodies.settled`)."""
    from dew.nn.kernels.templates import bodies

    def step(rows, sizes, *matrices):
        with bodies.settled(*matrices):
            return [gemm.gemm(rows, matrix, sizes if matrix.ndim == 3 else None, out_dtype=jnp.bfloat16)
                    for matrix in matrices]

    banks = [shape for width in widths for shape in ((8, 2048, width), (2048, width))]
    with generation.chosen(grouped_matmul="mosaic"):
        return _told(step, (((1280, 2048), jnp.bfloat16), ((8,), jnp.int32),
                            *((shape, jnp.bfloat16) for shape in banks)))

def _told(gradient, shapes: tuple, *, portable: bool = False, assumed: bool = True,
          meshed: bool = True, placed: bool = True,
          stand_in: tuple[int, str] | None = None) -> collections.Counter:
    """The lowering workers' and the lowerings' events told as a block certifies `gradient` beside its trace
    on a compile-only sm90, over operands of `shapes` (each a shape and dtype) placed whole on it; `portable`,
    for any GPU of its generation, as a compile ahead lowers (`dew.training.ahead.lowering_for`); not
    `assumed`, with no GPU assumed, its target read off the device its call is placed on, as a process on
    its own GPU traces (`generation.gpu_target`); not `meshed`, traced under no mesh, its operands placed on
    the GPU alone, as a served step traces its layers; not `placed`, its operands' types naming no device, as
    a served step's on its one GPU; certified for the part `stand_in` names (its multiprocessors and kind)
    where given, else for the mesh's device. Certified past the verdicts any earlier run kept
    (`kernel_compile.certifying_aside_afresh`)."""
    mesh = kc._device("sm90")
    certifying = (mesh.devices.flat[0] if stand_in is None else generation.compile_only_gpus(
        "sm90", 1, multiprocessors=stand_in[0], device_kind=stand_in[1])[0])
    whole = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()) if placed else None
    operands = tuple(jax.ShapeDtypeStruct(shape, dtype, sharding=whole) for shape, dtype in shapes)
    tracing = (_placed_alone(mesh) if not assumed else kc.compiling_for("sm90", mesh) if meshed
               else _unmeshed("sm90"))
    with (tracing,
          generation.assumed(generation.gpu_target("sm90"), portable=True) if portable
          else contextlib.nullcontext(),
          kc.certifying_aside_afresh(certifying) as told):
        jax.jit(gradient).trace(*operands)
    return told


@COMPILES_ON_CPU
def test_a_block_certifying_launches_beside_its_trace_reads_each_kernel_its_lowering_workers_lowered():
    """A grouped up and down projection's gradient, certified beside its trace on a compile-only sm90: its
    block asks for six launches, ships those past its first few to processes of their own, every state their
    traces read carried (the device they certify on by its id), and reads every kernel they lowered, lowering
    none again (a cold sm103 step lowered each launch here, 57 s of its 171 s, its trace waiting 23 s on
    them)."""
    told = _certified_aside(4096)
    # Lowered by its workers, or read by them where they or another process lowered it before.
    assert told["workers/shipped"] >= 2 and told["workers/lowered"] + told["workers/read"] >= 2, told
    assert not (told["workers/failed"] or told["workers/unshipped"] or told["lowerings/unshared"]
                or told["workers/left out"]), told


@COMPILES_ON_CPU
def test_lowering_workers_found_ended_while_idle_are_replaced_and_lower_the_next_blocks_launches():
    """Lowering workers an earlier block's launches started, killed while idle (an out-of-memory kill, a
    crash): the next block's launch sent to each is told failed and lowered here, its worker replaced, and its
    other launches lowered by the new workers, none sent to a dead one again (a dead worker's broken pipe left
    it counted idle, every later launch sent to it and lowered here)."""
    _certified_aside(4096)
    dead = [worker for pool in lowering_workers._POOL for worker in pool.workers.values()]
    for worker in dead:
        worker.kill()
    while any(worker.status is None for worker in dead):
        time.sleep(0.01)
    told = _certified_aside(2048)
    assert dead and told["workers/failed"] <= len(dead), told
    assert told["workers/lowered"] + told["workers/read"] >= 1 and not told["lowerings/unshared"], told


_CERTIFIED_AGAIN = """
import json
from test_lowering_workers import _certified_aside
print(json.dumps(dict(_certified_aside(4096))))
"""


@COMPILES_ON_CPU
def test_a_block_certifying_aside_ships_its_launches_in_a_run_after_one_that_kept_their_verdicts(tmp_path):
    """Two runs of one tree certifying a grouped projection's gradient beside its trace over one compilation
    cache, beside which each keeps its verdicts: the second ships its launches to its lowering workers as the
    first did. Reading the first run's verdicts from the host's store, it had nothing to certify and shipped
    nothing (a CI host's second commit over main, `Counter()`)."""
    first, second = (fresh(_CERTIFIED_AGAIN, cache_dir=tmp_path / "cache") for _ in range(2))
    assert first.get("workers/shipped", 0) >= 2 and second.get("workers/shipped", 0) >= 2, (first, second)


_READ_FROM_FRESH_WORKERS = """
import json
import sys

import test_lowering_workers as case

print(json.dumps(case._read_from_fresh_workers(sys.argv[1], *map(json.loads, sys.argv[2:]))))
"""


def _read_from_fresh_workers(certified: str, arguments: list, modes: dict) -> dict:
    """The certification this module's function `certified` makes (`_certified_aside`, `_served_aside`) of
    `arguments` in `modes` (`within` named as a function of this module), with lowering workers started
    afresh for it and ended after it: what its process made, took, read and kept of the kernels they lowered
    (`kept_lowerings.watched`), and what it and they told."""
    if "within" in modes:
        modes = {**modes, "within": globals()[modes["within"]]}
    if "stand_in" in modes:
        modes = {**modes, "stand_in": tuple(modes["stand_in"])}
    for pool in list(lowering_workers._POOL):
        pool.released()
    try:
        with kept_lowerings.watched() as ledger:
            told = globals()[certified](*arguments, **modes)
    finally:
        for pool in list(lowering_workers._POOL):
            pool.released()
    return {"made": sorted(ledger.made), "taken": sorted(ledger.taken), "read": sorted(ledger.read),
            "kept": sorted(ledger.kept), "told": dict(told)}


def _assert_read_from_fresh_workers(cache_dir, certified: str, *arguments, **modes) -> None:
    """The certification `certified` makes (`_read_from_fresh_workers`) of `arguments` in `modes`, in a
    process of its own over its own compilation cache `cache_dir`, so no certification, lowering or verdict
    another case left in a process or a cache serves it, with lowering workers started afresh for it and
    ended after it: its process reads each
    kernel they lowered under that kernel's own key (`kept_lowerings.watched`), and each they read of its
    directory it read or kept there itself; and neither names a kernel without a key."""
    found = fresh(_READ_FROM_FRESH_WORKERS, certified, json.dumps(arguments), json.dumps(modes),
                  cache_dir=cache_dir)
    made, taken, read, kept = (set(found[name]) for name in ("made", "taken", "read", "kept"))
    told = found["told"]
    assert made | taken, told
    assert made <= read and taken <= read | kept, found
    assert not (told.get("workers/unkeyed") or told.get("lowerings/unkeyed")
                or told.get("lowerings/unshared")), told



@COMPILES_ON_CPU
def test_a_served_steps_products_of_settled_weights_are_read_from_the_processes_that_lowered_them(tmp_path):
    """A served step's grouped and dense projections, their weights settled (`_served_aside`), certified
    beside its trace, its launches past its first few shipped to lowering workers just started: the parent
    reads each kernel they lowered, none told unshared. A launch reads whether its matrix is settled and
    whether its operands are weakly typed as it traces, which its kernels' names take; a recipe stated
    neither, and shipped the launch as a derivation's stand-ins of its operands rather than as its call, so
    each worker lowered every grouped GEMM under another name and the parent lowered each again (row
    19911)."""
    _assert_read_from_fresh_workers(tmp_path / "cache", "_served_aside", [512, 1024, 1536])


def test_a_replayed_launch_is_typed_as_its_call_its_weakly_typed_operands_among_them():
    """A launch's call replayed alone on a mesh none of its axes map (`replay.replayed`, as a certification's
    capture replays it): its program takes each operand as the call typed it, a weakly typed one weak, as a
    lowering worker's recipe states it (`lowering_workers._Array`); its kernels' names read its operands'
    weak types, so a replay typing every operand strongly named them apart from its worker's (row 19911)."""
    from dew.nn.kernels.templates import replay

    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("launch",))
    whole = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    closed = jax.make_jaxpr(lambda weak, strong: weak * strong)(
        jax.ShapeDtypeStruct((8,), jnp.float32, weak_type=True, sharding=whole),
        jax.ShapeDtypeStruct((8,), jnp.float32, sharding=whole))
    placed = lowering_workers.Certifying(mesh, frozenset(), concrete=True, checked=False)
    lowered = replay.replayed(closed, placed, reverse=False, name="replayed")
    assert [each.weak_type for each in jax.tree.leaves(lowered.in_avals)] == [True, False]

@contextlib.contextmanager
def _unmeshed(gpu: str):
    """Within the block, a program traced for a compile-only GPU of `gpu` under no mesh, within its block of
    shared memory (`kernel_compile.compiling_for`'s, its mesh aside)."""
    from jax.experimental.mosaic.gpu import core as mgpu_core

    shared = generation.gpu_target(gpu).shared_limit
    with generation.assumed(gpu), mgpu_core.artificial_shared_memory_limit(shared):
        yield


@contextlib.contextmanager
def _placed_alone(mesh):
    """Within the block, a program placed on `mesh`'s compile-only GPU with none assumed, within its block of
    shared memory (`kernel_compile.compiling_for`'s, its assumption aside)."""
    from jax.experimental.mosaic.gpu import core as mgpu_core

    shared = generation.gpu_target(mesh.devices.flat[0].device_kind).shared_limit
    with jax.set_mesh(mesh), mgpu_core.artificial_shared_memory_limit(shared):
        yield


class _Kept:
    """A process's lowering workers as a test stands for them: each launch shipped kept (`taken`) and lowered
    by the process itself (`NotLowered`)."""

    def __init__(self) -> None:
        self.taken: list = []

    def offer(self, taken, future) -> None:
        self.taken.append(taken)
        future.set_exception(lowering_workers.NotLowered("kept by the test"))


def _attention_taken(monkeypatch, tokens: int):
    """An attention gradient's first launch over rows of `tokens` as a block certifying it beside its trace
    ships it (`lowering_workers._Taken`), certified afresh past the verdicts an earlier run of this tree kept,
    which it would read alone (its tokens a test's own: a launch this process certified ships none)."""
    from dew.nn.attention import scaled_dot_product_attention

    def loss(query, key, value):
        attended = scaled_dot_product_attention(query, key, value, causal=True, implementation="template")
        return attended.astype(jnp.float32).sum()

    kept = _Kept()
    with monkeypatch.context() as shipping:
        shipping.setattr(lowering_workers, "_workers", lambda asked: kept)
        _told(jax.grad(loss, argnums=(0, 1, 2)), tuple(
            ((1, tokens, heads, 64), jnp.bfloat16) for heads in (4, 2, 2)))
    return kept.taken[0]


@COMPILES_ON_CPU
def test_a_lowering_worker_sends_back_the_kernels_of_its_first_launch_whose_trace_sets_up_its_lowerings(
        tmp_path, monkeypatch):
    """An attention gradient's launch sent to a worker just started, whose environment names JAX's
    compilation cache (JAX_COMPILATION_CACHE_DIR, as a launcher's does): each kernel it made or read is sent
    back. The launch's trace sets its process's lowerings up at its first kernel (`mosaic.kernel`,
    `dew._cache.keep_lowerings`), which took Mosaic GPU's lowerings from the worker's provider for its first
    launch: none sent back, the launch lowered by its parent again (a cold recurrent step's one worker
    lowered its backward's ten kernels for nothing)."""
    taken = _attention_taken(monkeypatch, 512)
    monkeypatch.setenv("JAX_COMPILATION_CACHE_DIR", str(tmp_path))
    with lowering_workers._started() as worker:
        lowered = lowering_workers._sent(worker, taken)
    assert lowered.parts and not lowered.unkeyed, lowered.notes


@COMPILES_ON_CPU
def test_a_lowering_worker_lowers_on_its_own_cpu_backend_whatever_backend_its_parent_names(monkeypatch):
    """An attention gradient's launch sent to a worker just started from a parent whose JAX states name the
    CUDA backend (`jax_platforms`, which a CUDA host's parent leaves to its plugins): the worker lowers it on
    its own CPU backend (`_ON_THE_CPU`), its target assumed, never read off its devices. Taken from its
    parent's states, its first launch opened the CUDA backend its hidden GPUs refuse ("No visible GPU
    devices": a B300 host's workers each failed, every launch lowered by their parent)."""
    from jax._src import config as jax_config

    taken = _attention_taken(monkeypatch, 384)
    taken = dataclasses.replace(taken, states=(*taken.states, (jax_config.jax_platforms, "cuda")))
    with lowering_workers._started() as worker:
        lowered = lowering_workers._sent(worker, taken)
    assert lowered.parts and not lowered.unkeyed, lowered.notes


@COMPILES_ON_CPU
def test_a_portable_compile_aheads_lowering_workers_lower_its_kernels_under_its_own_keys(tmp_path):
    """A grouped up and down projection's gradient certified beside its trace for a portable compile ahead
    (`assumed(..., portable=True)`, `training.ahead.lowering_for`'s), its launches past its first few
    shipped to lowering workers just started: each worker lowers them in its parent's modes, so the parent
    reads each kernel they lowered under its own key, none told unshared. A worker assuming the recipe's
    target afresh dropped the mode, which a kernel's identity reads, and its parent lowered them again."""
    _assert_read_from_fresh_workers(tmp_path / "cache", "_certified_aside", 3072, portable=True)


@COMPILES_ON_CPU
def test_lowering_workers_kernels_are_read_by_a_parent_tracing_on_its_own_gpu(tmp_path):
    """A grouped up and down projection's gradient certified beside its trace by a parent with no GPU
    assumed, its target its own device's (a CUDA host's run), its launches past its first few shipped to
    lowering workers just started: each worker, assuming that target, names the kernels it lowers as its
    parent does (`options._lowering_mode`), so the parent reads each under its own key, none told unshared.
    Its unassumed context stated no mode where the worker's assumption stated one, and every kernel it was
    sent was lowered again."""
    _assert_read_from_fresh_workers(tmp_path / "cache", "_certified_aside", 1024, assumed=False)


@COMPILES_ON_CPU
def test_lowering_workers_kernels_are_read_by_a_parent_whose_operands_name_no_device(tmp_path):
    """A grouped up and down projection's gradient certified beside a trace under no mesh over operands whose
    types name no device (a served step's, on its one GPU), its launches past its first few shipped to
    lowering workers just started, which type them on their stand-in for its GPU: each lowering is keyed by
    what its module is made for (`kept_lowerings._given`: its inputs' architecture and its launch's
    identity), never the devices its operands' types name, so the parent reads each kernel they lowered under
    its own key, none lowered again. Keyed by those devices, every kernel's key differed and its parent
    lowered it again on its own thread (an H100 served step's eleven, row 19820)."""
    _assert_read_from_fresh_workers(tmp_path / "cache", "_certified_aside", 2560, meshed=False, placed=False)


@COMPILES_ON_CPU
def test_lowering_workers_kernels_are_read_by_a_parent_certifying_for_a_part_of_its_generation(tmp_path):
    """A CPU process assuming a generation (`assumed("sm90")`) whose meshless trace over operands naming no
    device certifies for a part of it no canonical one, an H100 PCIe (114 multiprocessors), its workers
    lowering on their stand-in for that part: each lowering keyed by what its module is made for, its
    parent reads every kernel they lowered under its own key, where the device each side named (the
    generation's canonical target, the part's stand-in) keyed them apart."""
    _assert_read_from_fresh_workers(tmp_path / "cache", "_certified_aside", 2560, meshed=False, placed=False,
                                    stand_in=(114, "NVIDIA H100 PCIe"))


@COMPILES_ON_CPU
def test_lowering_workers_kernels_are_read_by_a_parent_tracing_under_no_mesh(tmp_path):
    """A grouped up and down projection's gradient certified beside a trace that holds no mesh (a served
    step's), its launches past its first few shipped to lowering workers just started: certification holds a
    mesh of its own on the device as no concrete one, as the call's trace held none, so each worker names the
    kernels it lowers as its parent does, and the parent reads each under its own key, none told unshared.
    Certified on that mesh held as JAX's concrete one, every kernel a worker lowered was named apart and its
    parent lowered each again on its own thread."""
    _assert_read_from_fresh_workers(tmp_path / "cache", "_certified_aside", 2560, meshed=False)


@contextlib.contextmanager
def _served_step(sizes):
    """What a served step's layers trace under: the slots its rows reach, a staged verify, rows it holds, by
    a traced operand, a looped call's streams, and the part of the model it runs."""
    from flax import linen as nn

    from dew.nn import inspection, kv_cache, scoped

    with (kv_cache.reaching(64), kv_cache.staged(), kv_cache.holding(sizes > 0),
          scoped.fanned_streams(nn.Dense(1, parent=None), 2), inspection.component("backbone")):
        yield


@COMPILES_ON_CPU
def test_a_served_steps_kernels_are_read_from_the_processes_that_lowered_them(tmp_path):
    """A grouped up and down projection's gradient traced as a served step traces its layers
    (`_served_step`), certified beside its trace, its launches past its first few shipped to lowering workers
    just started: the parent reads each kernel they lowered, under one key in both processes, none told
    unshared. The settings a served step makes of its cache's reads and writes were registered as none a
    price leaves out, so no kernel traced in one had a key, and every process lowered each again."""
    _assert_read_from_fresh_workers(tmp_path / "cache", "_certified_aside", 1536, within="_served_step")


SETTINGS = ("every slot read", "slots reached", "staged verify", "held rows", "fanned streams",
            "part of a model", "watched positions", "live rows", "discovered probes", "loss scale",
            "moving weights", "example groups", "admitted batch", "host rate", "padded tables")
"""What a served or a training step states for its own layers, and a checkpoint's read for its host tables
(`_stating`)."""


def _stating(setting: str):
    """The context a step, or a checkpoint's read, makes to state `setting` (`SETTINGS`)."""
    from flax import linen as nn

    from dew import quantization
    from dew.distributed.held_rows import HeldRows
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
        lambda: HeldRows(((("embedding",), 0, 6, 8),)).reading()), strict=True))[setting]()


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
def test_every_projection_a_served_step_traces_is_priced_in_a_portable_context(block):
    """A paged server's admitting and decoding steps, sampled and drawing speculative blocks: every projection
    their programs trace reads a portable price context (`options.price_context`), none left without one by
    what a step states of its cache's reads (the slots its rows reach, `kv_cache.reaching`) and writes (a
    staged verify), so its kernels' prices and lowerings are kept and read across processes."""
    from model_support import decoder, initialized
    from serving_support import projections_priced

    from dew.inference import PagedKV, Server, TextGeneration
    from dew.sampling import Sampling, Speculative

    model = decoder().clone(max_seq_len=128, num_nextn_predict_layers=2)
    lone = TextGeneration(model, initialized(model, jnp.ones((1, 4), jnp.int32)),
                          sampling=Sampling(
                              temperature=0.0, strategy=None if block is None else Speculative(block=block)))
    with projections_priced() as priced:
        server = Server.from_task(lone, slots=2, capacity=64, cache=PagedKV(page_size=4, pages=40))
        tickets = [server.submit(prompt, 9, key=key) for key, prompt in enumerate([(1, 2, 3, 4, 5), (6, 7)])]
        server.run()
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
    """A Pallas Triton launch (a row norm's, `norm_swiglu.rms_norm`) lowered within a lowering worker's hold
    (`kept_lowerings.holding`) asks the worker's provider for its lowerings, as a Mosaic GPU launch does, so
    the worker sends them back: held for Mosaic GPU's alone, they asked its process's own provider, which sent
    none, and its parent lowered each again (a cold MLA step's row norms, forward and backward)."""
    from dew.nn.kernels import norm_swiglu
    from dew.nn.kernels.templates import kept_lowerings

    asked: list[str] = []

    def plain(rows, scale):
        wide = rows.astype(jnp.float32)
        normed = wide * jax.lax.rsqrt(jnp.mean(wide * wide, -1, keepdims=True) + 1e-6)
        return (normed * scale).astype(rows.dtype)

    class Asked(kept_lowerings.PallasLowerings):
        def lookup(self, request):
            asked.append(type(request).__module__)

    mesh = jax.sharding.Mesh(generation.compile_only_gpus("sm90")[:1], ("data",))
    placed = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    rows = jax.ShapeDtypeStruct((88, 1000), jnp.bfloat16, sharding=placed)
    scale = jax.ShapeDtypeStruct((1000,), jnp.float32, sharding=placed)
    with (generation.assumed("sm90"), jax.sharding.use_abstract_mesh(generation.gpu_mesh(mesh, "sm90")),
          kept_lowerings.holding(Asked(None, launch_names.kernel_identity))):
        jax.jit(lambda rows, scale: norm_swiglu.rms_norm(rows, scale, 1e-6, jnp.bfloat16, offset=False,
                                                         after_cast=False, portable=plain)
                ).trace(rows, scale).lower()
    assert kept_lowerings._PROVIDERS["triton lowering"] in asked, asked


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


def _recipe(mesh, arguments=None, states=()) -> lowering_workers.Recipe:
    """The recipe of a launch shipped with `arguments` and the trace `states` on `mesh`
    (`lowering_workers._recipe`)."""
    import contextvars

    return lowering_workers._recipe(lowering_workers._Taken(
        op=None, arguments=types.SimpleNamespace(arguments=dict(arguments or {})), config=None, reverse=False,
        target=None, placement=lowering_workers.Certifying(mesh, frozenset(), concrete=True, checked=False),
        states=states, context=contextvars.Context(), axes=(), inputs=None))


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


def test_dews_kernels_import_where_the_system_states_no_resource_module():
    """Dew's dense layers and kernels (a projection's GEMM, its tuning and certification, which reach the
    lowering workers) import in a process whose system has no `resource` module (Windows, a supported
    install): only a worker reads its peak memory through it. Imported with the module's, the import
    failed (`ModuleNotFoundError`) before any kernel ran."""
    # `None` in `sys.modules` refuses the import, as a system with no such module does.
    program = ("import sys; sys.modules['resource'] = None; "
               "import dew.nn.dense, dew.nn.projections, dew.nn.kernels.templates.lowering_workers")
    ran = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, check=False)
    assert ran.returncode == 0, ran.stderr[-2000:]
