"""What a layout's validation reports before a run's first step, read against the state the run then places.

`Trainer.validate` reads the state `fit` would place without placing anything: where each
leaf splits and the part each device holds, the bytes each device keeps between steps, the axes
a batch's rows split over, and the logical axes no rule names. Each claim is held to the arrays
`fit` then places on the eight simulated CPU devices, as is fit's own validation, and a capacity
those bytes overflow is refused, as a CPU mesh standing in for GPUs states it. The collectives it
says a step runs over each axis are the GPU's: each is held to a step compiled by XLA's CUDA backend
for compile-only GPUs on this CPU (tests/kernel_compile.py), whose partitioner sums a gradient into
shares as a GPU does, where XLA:CPU sums it whole.
"""


import math
from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import linen as nn
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from kernel_compile import compile_only_gpus
from model_support import TINY_DECODER, memory_limited_to
from sharded import collective_axes
from test_parallelism import BoxedReadout
from token_support import repeated_token_batch, token_rows

from dew.data.dataset import Loader
from dew.distributed.placement import placed_shapes
from dew.mesh import DEFAULT_RULES, LayoutRefused, mesh_axes
from dew.nn.kernels.generation import assumed
from dew.objectives.base import Step
from dew.objectives.lm import LMObjective
from dew.optim import Adam, OptimConfig
from dew.registry import models
from dew.training import Layout, MeshSpec, Trainer, TrainerAdvanced
from dew.training.distributed import STEP_BATCH
from dew.training.memory import step_compiler_options

pytestmark = pytest.mark.mesh

# A vocabulary no other dimension of the tiny decoder shares, so a shard that holds it whole says so.
VOCAB = 96
SEQ_LEN = 16
BATCH = 8
TINY_SHARD = 256


def native(devices: Sequence | None = None) -> Mesh:
    """A mesh of its own axes over eight `devices`, this process's first by default: a replica axis
    beside two fsdp levels, all three splitting the rows."""
    return Mesh(np.asarray(jax.devices()[:8] if devices is None else devices).reshape(2, 2, 2),
                ("replica", "zero", "zero2"))


NATIVE = Layout(rules={"embed": ("zero", "zero2"), "mlp": "zero", "heads": "zero", "kv": "zero",
                       "vocab": "zero", "linear": "zero"},
                data_axes=("replica", "zero", "zero2"), min_shard=TINY_SHARD)

CASES = {
    # Between them the meshes place a state over fsdp alone, beside tensor, beside sequence (which
    # holds the state with fsdp) and beside pipeline stages, over a native mesh's own axes, with the
    # optimizer state and the EMA in pinned host memory, and with the gradient accumulator of two steps.
    "fsdp": (lambda: MeshSpec(fsdp=8), Layout(min_shard=TINY_SHARD), 1),
    "fsdp_tensor_accumulating": (lambda: MeshSpec(fsdp=4, tensor=2), Layout(min_shard=TINY_SHARD), 2),
    "fsdp_host_accumulating": (lambda: MeshSpec(fsdp=8),
                               Layout(min_shard=TINY_SHARD, host=("opt_state", "ema")), 2),
    "fsdp_sequence": (lambda: MeshSpec(fsdp=4, sequence=2), Layout(min_shard=TINY_SHARD), 1),
    "fsdp_stage": (lambda: MeshSpec(fsdp=2, stage=2), Layout(min_shard=TINY_SHARD), 1),
    "native_accumulating": (native, NATIVE, 2),
}


def fine_tune(mesh, layout, accumulation=1, optimizer=None):
    """A tiny decoder's fine-tune over `mesh`, its step's batch read whole (`FitPolicy.split`), one
    microbatch a pipeline stage where the mesh has stages."""
    model = models.build("causal_transformer", vocab_size=VOCAB, **TINY_DECODER, num_kv_heads=2)
    return Trainer(LMObjective(model, SEQ_LEN, ema_decay=0.999), optimizer or optax.adam(1e-3),
                   key=jax.random.key(0), mesh=mesh, advanced=TrainerAdvanced(layout=layout),
                   accumulation=accumulation,
                   split=1)


def step_batch():
    return token_rows(VOCAB, BATCH, SEQ_LEN + 1)


def leaf_path(path) -> str:
    return jax.tree_util.keystr(path, simple=True, separator="/")


def test_a_validated_batch_holding_a_scalar_and_a_host_field_reads_as_its_arrays_alone():
    """A fine-tune validated over a batch holding, beside its token rows, a nested Python number (a device
    field with no dtype of its own) and a field of strings no device holds reports what it reports over the
    rows alone: the batch read as the run places it, its scalar and host field as they are (review of the
    T83 follow-up: a Python number's `dtype` was read, and raised)."""
    mesh = MeshSpec().build(jax.devices()[:1])
    rows = step_batch()
    plain = fine_tune(mesh, Layout()).validate(rows)
    mixed = fine_tune(mesh, Layout()).validate({**rows, "meta": {"weight": 1.0},
                                                "names": [f"row {index}" for index in range(BATCH)]})
    assert mixed.device_bytes == plain.device_bytes, (mixed.device_bytes, plain.device_bytes)


@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize("case", list(CASES))
def test_a_validated_fine_tune_is_placed_and_held_as_its_report_said(case):
    """The report read before launch, and fit's own once it compiled its step, name every leaf of
    the state the run then holds, each placed as reported; each device holds, byte for byte, what
    they said it would of the leaves in its own memory; the step reads its batch's rows split over
    the reported axes; and it names a collective for every axis above one."""
    mesh, layout, accumulation = CASES[case]
    run = fine_tune(mesh(), layout, accumulation)
    report = run.validate(step_batch())
    state = run.fit(Loader(train=lambda partition: repeated_token_batch(VOCAB, BATCH, SEQ_LEN + 1),
                           val=None, records=None, batch=BATCH), steps=2 * accumulation)
    # The state as the step holds it (`Trainer.staged`): a one-stage scan's runs stacked, which fit returns
    # on their stored layers.
    state = run._as_step(state)

    leaves = jax.tree_util.tree_flatten_with_path(state)[0]
    held = dict.fromkeys(run.device_mesh.device_ids.ravel().tolist(), 0)
    whole = 0
    for _, leaf in leaves:
        if leaf.sharding.memory_kind == "device":
            whole += leaf.nbytes
            for shard in leaf.addressable_shards:
                held[shard.device.id] += shard.data.nbytes
    # The mesh splits the state: no device holds all of it.
    assert max(held.values()) < whole
    for validation in (report, run.validation):
        assert list(validation.leaves) == [leaf_path(path) for path, _ in leaves]
        for (_, leaf), placed in zip(leaves, validation.leaves.values(), strict=True):
            assert (placed.spec, placed.shard_shape, placed.memory_kind) == (
                leaf.sharding.spec, leaf.sharding.shard_shape(leaf.shape), leaf.sharding.memory_kind)
        assert validation.device_bytes == held

    arguments, _ = run.executable.input_shardings
    rows = {mesh_axes(sharding.spec[0]) for sharding in jax.tree.leaves(arguments[STEP_BATCH])
            if sharding.spec}
    assert rows == {report.batch_axes}
    assert set(report.collectives) == {axis for axis, size in run.device_mesh.shape.items() if size > 1}


PLACEMENT = ("all-gather", "all-reduce", "reduce-scatter")
"""The collectives a placement implies (`Layout.validate`'s), beside those a model chooses itself (an
attention's or an expert dispatch's exchange) and a pipeline's hand-offs."""


GPU_STEPS = {
    # The 8-GPU wave's rows (ledger 1306): eight A100s over fsdp alone and beside two tensor shards,
    # four H100s over fsdp alone and two beside two tensor shards. Then the sequence axis holding
    # the state in shares (ledger 156), alone on two H100s and beside fsdp, the stage axis's
    # hand-offs beside fsdp, and a native mesh's own axes. Each builds its mesh over that many
    # compile-only GPUs of the generation (`compile_only_gpus`).
    "a100_fsdp8": ("sm80", 8, MeshSpec(fsdp=8).build, Layout(min_shard=TINY_SHARD)),
    "a100_fsdp4_tensor2": ("sm80", 8, MeshSpec(fsdp=4, tensor=2).build, Layout(min_shard=TINY_SHARD)),
    "h100_fsdp4": ("sm90", 4, MeshSpec(fsdp=4).build, Layout(min_shard=TINY_SHARD)),
    "h100_fsdp2_tensor2": ("sm90", 4, MeshSpec(fsdp=2, tensor=2).build, Layout(min_shard=TINY_SHARD)),
    "h100_sequence2": ("sm90", 2, MeshSpec(sequence=2).build, Layout(min_shard=TINY_SHARD)),
    "h100_fsdp2_sequence2": ("sm90", 4, MeshSpec(fsdp=2, sequence=2).build, Layout(min_shard=TINY_SHARD)),
    "h100_fsdp2_stage2": ("sm90", 4, MeshSpec(fsdp=2, stage=2).build, Layout(min_shard=TINY_SHARD)),
    "a100_native": ("sm80", 8, native, NATIVE),
}


def adam_step(objective, optimizer):
    """A fine-tune's step over its variables and a batch: the objective's loss, its gradient and the
    optimizer's update applied to the parameters."""
    def step(variables, batch):
        def loss(params):
            at = Step(step=jnp.zeros((), jnp.int32), key=jax.random.key(3), ema=None)
            return objective.scalar_loss({**variables, "params": params}, batch, at)[0]

        params = variables["params"]
        updates, _ = optimizer.update(jax.grad(loss)(params), optimizer.init(params), params)
        return optax.apply_updates(params, updates)

    return step


@pytest.mark.parametrize("case", list(GPU_STEPS))
def test_a_gpu_step_runs_the_collectives_its_layout_plans(case):
    """A fine-tune's step (its forward, backward and Adam update over the placed state, under the
    step's XLA options for those GPUs) compiled for compile-only GPUs runs every collective its
    layout's report says an axis implies, over that axis; and over each axis whose devices compute
    their own share of a batch and hold the state in shares (fsdp's rows, sequence's positions, a
    native mesh's fsdp levels), the placement's collectives are the report's: it gathers each
    weight whole and sums each gradient into its shares, which a sequence axis's report left out."""
    generation, count, build, layout = GPU_STEPS[case]
    mesh = build(compile_only_gpus(generation, count))
    model = models.build("causal_transformer", vocab_size=VOCAB, **TINY_DECODER, num_kv_heads=2)
    objective, optimizer = LMObjective(model, SEQ_LEN), optax.adam(1e-3)
    ids = jnp.ones((1, SEQ_LEN), jnp.int32)
    variables = jax.eval_shape(lambda: nn.unbox(model.init(jax.random.key(0), ids)))
    shardings = layout.shardings(mesh, variables)
    placed = placed_shapes(variables, shardings)
    report = layout.validate(mesh, placed)
    rows = NamedSharding(mesh, P(report.batch_axes))
    batch = {"text": jax.ShapeDtypeStruct((BATCH, SEQ_LEN + 1), jnp.int32, sharding=rows)}

    step = adam_step(objective, optimizer)

    with assumed(generation), jax.set_mesh(mesh), nn.logical_axis_rules(layout.axis_rules):
        options = step_compiler_options(objective, BATCH * SEQ_LEN, frozen=False, devices=mesh.size)
        compiled = jax.jit(step, out_shardings=shardings["params"]).trace(placed, batch).lower().compile(
            compiler_options=options)
    ran = collective_axes(compiled, mesh)
    for axis, ops in report.collectives.items():
        for op in ops:
            assert any(kind == op and axis in axes for kind, axes in ran), (axis, op)
    split = {axis for leaf in report.leaves.values() for entry in leaf.spec for axis in mesh_axes(entry)}
    for axis in split & {*report.batch_axes, "sequence"}:
        assert {kind for kind, axes in ran if axis in axes and kind in PLACEMENT} == set(
            report.collectives[axis]), axis


def holding(spec: MeshSpec, limit: int):
    """`spec` built over eight compile-only H100s whose stated memory limits each's allocator to `limit`
    bytes (`compile_only_gpus`, `memory_limited_to`): GPUs a run is checked for on a host that holds none."""
    return spec.build(compile_only_gpus("sm90", 8, memory_limited_to(limit)))


def test_cpu_devices_standing_in_for_gpus_hold_a_layout_to_the_memory_stated_for_them():
    """Where JAX's CUDA plugin does not install, a host's CPU devices stand in for the GPUs a run is checked
    for (`stand_in_gpus`): `validate` holds the state each keeps between steps to the allocator limit their
    stated memory gives, refusing one byte under it and passing at it, and the CPU devices state nothing
    once the block ends."""
    from dew._devices import device_memory
    from dew.training.ahead import stand_in_gpus

    cpus = jax.devices("cpu")[:2]
    layout = Layout(min_shard=1, tolerance=1.0)
    whole = max(fine_tune(MeshSpec(fsdp=2).build(cpus), layout).validate(step_batch()).device_bytes.values())
    with stand_in_gpus(cpus, memory_limited_to(whole - 1)) as gpus, pytest.raises(LayoutRefused):
        fine_tune(MeshSpec(fsdp=2).build(gpus), layout).validate(step_batch())
    with stand_in_gpus(cpus, memory_limited_to(whole)) as gpus:
        fine_tune(MeshSpec(fsdp=2).build(gpus), layout).validate(step_batch())
    assert device_memory(cpus[0]) == {}


def decision_step(backbone, scan: str) -> list:
    """The collectives of a decision model's fit step over `backbone`, its layers `scan` (`layer_scan`),
    compiled for two compile-only H100s splitting its state over fsdp as a trainer's step traces it
    (`tracing`: the layout and the axes the objective's modules declare, `Objective.parameter_axes`), each
    as its optimized module holds it (`hlo_instructions`)."""
    from decision_support import decision_rows

    from dew.data.dataset import DataPartition
    from dew.data.text import ByteTokenizer
    from dew.decision import Choice, DecisionObjective, Example, Specials
    from dew.decision.layout import SegmentLayout
    from dew.nn.kernels import generation
    from dew.nn.sharding import boxed, tracing
    from dew.telemetry.instrumentation import hlo_instructions
    from dew.telemetry.trace import collective

    team = Choice("Which team?", ["billing", "technical"])
    examples = [Example(text, {"team": team}, {"team": label})
                for text, label in (("charged twice", 0), ("site down", 1))] * 2
    objective = DecisionObjective(
        backbone, tokenizer=ByteTokenizer(), specials=Specials(None, 10, 0, "\x00", 255),
        layout=SegmentLayout.state_first_row(max_len=32, head_max_len=24, option_tokens=6))
    rows = next(decision_rows(examples, 2, objective=objective.data()).train(DataPartition()))
    mesh = MeshSpec(fsdp=2).build(compile_only_gpus("sm90", 2, 40 * 2**30))
    layout = Layout(min_shard=TINY_SHARD)
    # Placed by the axes the objective's modules declare, as a trainer places its state (`Trainer._declared`).
    with generation.chosen(layer_scan=scan), boxed(objective.parameter_axes):
        variables = objective.drawn_shapes()
        shardings = layout.shardings(mesh, variables)
        placed = placed_shapes(variables, shardings)
        split = NamedSharding(mesh, P(layout.validate(mesh, placed).batch_axes))
    batch = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(np.shape(leaf), np.asarray(leaf).dtype,
                                                           sharding=split), rows)
    with (assumed("sm90"), generation.chosen(layer_scan=scan), jax.set_mesh(mesh),
          tracing(layout, layout.axis_rules, None, {}, boxed(objective.parameter_axes))):
        options = step_compiler_options(objective, 2 * 32, frozen=False, devices=mesh.size)
        compiled = jax.jit(adam_step(objective, optax.adam(1e-3)), out_shardings=shardings["params"]).trace(
            placed, batch).lower().compile(compiler_options=options)
    return [instruction for instruction in hlo_instructions(compiled).values()
            if collective(instruction.op) is not None and not instruction.op.endswith("-start")]


@pytest.mark.parametrize("scan", ["scanned", "plain"])
def test_a_gpu_step_over_fsdp_combines_its_parameter_gathers_a_layer_at_a_time(scan):
    """A step over fsdp 2 on compile-only H100s, a six-layer hybrid decoder repeating a three-layer period
    (two sliding-window layers and a full-attention one, 4.2M parameters each computed in bf16 over fp32),
    under the step's options (`step_compiler_options`, its gathers combined up to its largest layer's
    parameters as stored, `gathered_layer_bytes`): no all-gather of the compiled step moves more than that
    layer's bytes (a whole MiB over them), where the 1 GiB of the collective options alone combines a
    period's layers past it (IG-SCALING-2XH100: 4.7 of Qwen3.5-4B's layers a gather, 5 GiB more held).
    Like layers under a scan hold only one layer inside the loop body, so even 1 GiB gathers a layer at a
    time; a periodic run puts its period's layers in one body, where the threshold still caps them.

    And a trainer's step over fsdp 2 of a decision model, whose backbone it applies apart from itself, its
    layers scanned or unrolled (`layer_scan`): no all-to-all moves a backbone weight, or a run's bank of
    them, and no backbone weight's gradient is summed whole by an all-reduce: each projection taken per
    shard reads its weight where the layout stores it, gathering it in its map, its gradient leaving the
    map in its shares (row 14433: read by paths the layout's table holds under other names, every weight
    was resharded by all-to-all on each call, a scanned run's whole bank on each iteration; the gathers
    this witness held alone missed it)."""
    from dew.nn.kernels import generation
    from dew.nn.sharding import abstract
    from dew.telemetry.instrumentation import hlo_instructions
    from dew.telemetry.trace import collective
    from dew.training.memory import layer_gathers

    mesh = MeshSpec(fsdp=2).build(compile_only_gpus("sm90", 2, 40 * 2**30))
    layout = Layout(min_shard=TINY_SHARD)
    model = models.build("causal_transformer", vocab_size=VOCAB, emb_features=512, num_layers=6, num_heads=8,
                         mlp_features=2048, max_seq_len=SEQ_LEN, dtype=jnp.bfloat16,
                         layer_types=("sliding_attention", "sliding_attention", "full_attention") * 2,
                         kinds={"sliding_attention": {"window": 4}})
    objective, optimizer = LMObjective(model, SEQ_LEN), optax.adam(1e-3)
    ids = jnp.ones((1, SEQ_LEN), jnp.int32)
    variables = jax.eval_shape(lambda: nn.unbox(model.init(jax.random.key(0), ids)))
    shardings = layout.shardings(mesh, variables)
    placed = placed_shapes(variables, shardings)
    rows = NamedSharding(mesh, P(layout.validate(mesh, placed).batch_axes))
    batch = {"text": jax.ShapeDtypeStruct((BATCH, SEQ_LEN + 1), jnp.int32, sharding=rows)}

    step = adam_step(objective, optimizer)

    with assumed("sm90"):
        layer = layer_gathers(objective, placed, mesh.size)
    assert layer is not None

    def largest_gather(gathered):
        with assumed("sm90"), jax.set_mesh(mesh), nn.logical_axis_rules(layout.axis_rules):
            options = step_compiler_options(objective, BATCH * SEQ_LEN, frozen=False, devices=mesh.size,
                                            gathered=gathered)
            compiled = jax.jit(step, out_shardings=shardings["params"]).trace(placed, batch).lower().compile(
                compiler_options=options)
        # The executable's own module: its text, printed from a step whose memory is stated, carries
        # attributes (an all-reduce's output_to_operand_aliasing) XLA's text parser refuses.
        return max(sum(instruction.buffers) for instruction in hlo_instructions(compiled).values()
                   if collective(instruction.op) == "all-gather" and not instruction.op.endswith("-start"))

    with generation.chosen(layer_scan=scan):
        assert largest_gather(layer) <= -(-layer // 2 ** 20) * 2 ** 20 < largest_gather(None)

    backbone = models.build("causal_transformer", vocab_size=260, emb_features=512, num_layers=4, num_heads=4,
                            head_dim=128, mlp_features=1024, max_seq_len=64, dtype=jnp.bfloat16)
    kernels = {math.prod(np.shape(leaf)) for path, leaf in jax.tree_util.tree_leaves_with_path(
        abstract(lambda: nn.unbox(backbone.init(jax.random.key(0), jnp.ones((1, 8), jnp.int32)))))
        if jax.tree_util.keystr(path).endswith("['kernel']")}
    moved = {count * layers for count in kernels for layers in (1, backbone.num_layers)}
    step = decision_step(backbone, scan)
    resharded = [instruction.shapes for instruction in step if collective(instruction.op) == "all-to-all"
                 and any(math.prod(shape) in moved for shape in instruction.shapes)]
    summed = [instruction.shapes for instruction in step if collective(instruction.op) == "all-reduce"
              and any(math.prod(shape) in kernels for shape in instruction.shapes)]
    assert not resharded and not summed, (resharded, summed)


@pytest.mark.mesh(devices=8)
def test_a_fine_tune_over_a_devices_capacity_is_refused_before_anything_is_placed():
    """A configured optimizer's run, read as `fit` builds it over its steps. Between what a device
    holds of the state alone and of the state with the accumulator its steps pool, the state alone
    passes and the whole is refused, and exactly the whole passes."""
    mesh, layout, accumulation = CASES["fsdp_tensor_accumulating"]
    run = fine_tune(mesh(), layout, accumulation, OptimConfig(optimizer=Adam(), lr=1e-3))
    alone = max(run.validate(steps=8).device_bytes.values())
    whole = max(run.validate(step_batch(), steps=8).device_bytes.values())
    assert alone < whole
    optimizer = OptimConfig(optimizer=Adam(), lr=1e-3)
    short = fine_tune(holding(mesh(), whole - 1), layout, accumulation, optimizer)
    short.validate(steps=8)
    with pytest.raises(LayoutRefused):
        short.validate(step_batch(), steps=8)
    fine_tune(holding(mesh(), whole), layout, accumulation, optimizer).validate(step_batch(), steps=8)


INITIALIZED: list[bool] = []
"""One entry each time a `Watched` objective's initializer runs on the devices."""


class Watched(LMObjective):
    """An LM objective that notes each time its initializer runs on the devices (`INITIALIZED`), which
    tracing it for shapes never does."""

    def init(self, key, variables=None):
        jax.debug.callback(lambda: INITIALIZED.append(True))
        return nn.unbox(super().init(key, variables))


TRACED: list[bool] = []
"""One entry each time a `Traced` objective's initializer is traced."""


class Traced(LMObjective):
    """An LM objective that notes each time its initializer is traced (`TRACED`)."""

    def init(self, key, variables=None):
        TRACED.append(True)
        return super().init(key, variables)


def test_a_fresh_state_is_built_from_the_one_trace_of_its_init():
    """Placing a fresh state traces the objective's init once: its shapes, the run's layout read off its
    draw's shapes (`Objective.drawn_shapes`, `StageLocal.of`) and the program that builds it on the devices
    come from one trace (`traced_draw`), the program replaying it, where a 4B decoder's start traced its
    draw for the layout and again for the shapes (9.5 and 6.2 s on a CPU host), and once more for the
    program (36 s on a B200 host)."""
    model = models.build("causal_transformer", vocab_size=VOCAB, **TINY_DECODER, num_kv_heads=2)
    run = Trainer(Traced(model, SEQ_LEN), optax.adam(1e-3), key=jax.random.key(0),
                  mesh=MeshSpec().build(jax.devices()[:1]), split=1)
    TRACED.clear()
    state, _, _ = run.place()
    assert len(TRACED) == 1 and int(state.step) == 0


@pytest.mark.parametrize("bound", [{"steps": 2}, {"examples": 2 * BATCH}])
def test_a_fresh_fit_compiles_its_step_and_its_start_once_each_before_placing_its_state(bound):
    """A fresh run's first step is planned and compiled over its state's shapes before the state is placed
    (`Trainer._planned_unplaced`), its start's program compiling beside it in a thread of its own
    (`start_compiling`), where the start compiled, ran, and only then did the step compile: the loop's
    first compile takes that plan, so the step and the start each compile once, a run bounded in steps
    and one on the examples clock, whose batch is marked whether it closes its window, alike."""
    from dew.data import Memory
    from dew.data.pipeline import Pipeline
    from dew.telemetry.compiles import Compiles

    model = models.build("causal_transformer", vocab_size=VOCAB, **TINY_DECODER, num_kv_heads=2)
    run = Trainer(LMObjective(model, SEQ_LEN), optax.adam(1e-3), key=jax.random.key(0),
                  mesh=MeshSpec().build(jax.devices()[:1]), split=1)
    # A chain of four batches, bounded as a run on the examples clock reads one.
    chain = Pipeline(Memory(token_rows(VOCAB, 4 * BATCH, SEQ_LEN + 1))).batch(BATCH)
    with Compiles("step") as steps, Compiles("joined") as starts:
        assert int(run.fit(chain, **bound).step) == 2
    assert steps.count == 1 and starts.count == 1


@pytest.mark.mesh(devices=8)
def test_a_fit_whose_whole_state_overflows_its_devices_is_refused_before_it_initializes_any():
    """`fit` reads its first batch before it places the state, and checks against it the whole state
    its steps keep (the accumulator its window pools beside the parameters, optimizer state and EMA):
    on devices that hold the state alone but not the whole, it is refused before the objective's
    initializer runs, not after the base is placed."""
    mesh, layout, accumulation = CASES["fsdp_tensor_accumulating"]
    whole = max(fine_tune(mesh(), layout, accumulation).validate(step_batch()).device_bytes.values())
    model = models.build("causal_transformer", vocab_size=VOCAB, **TINY_DECODER, num_kv_heads=2)
    run = Trainer(Watched(model, SEQ_LEN, ema_decay=0.999), optax.adam(1e-3), key=jax.random.key(0),
                  mesh=holding(mesh(), whole - 1), advanced=TrainerAdvanced(layout=layout),
                  accumulation=accumulation,
                  split=1)
    INITIALIZED.clear()
    with pytest.raises(LayoutRefused):
        run.fit(Loader(train=lambda partition: repeated_token_batch(VOCAB, BATCH, SEQ_LEN + 1), val=None,
                       records=None, batch=BATCH), steps=2 * accumulation)
    jax.effects_barrier()
    assert INITIALIZED == []


@pytest.mark.mesh(devices=8)
def test_a_fit_given_a_state_whose_whole_overflows_its_devices_is_refused_before_placing_it():
    """A run given its state (`fit(state=)`) is checked against its first batch as a fresh one is
    (docs/design/training.md: fit validates the state it builds, restores or is given before placing
    it): on devices that hold the given state alone but not the whole its steps keep, the accumulator
    its window pools beside it, it is refused before the state is placed on them."""
    mesh, layout, accumulation = CASES["fsdp_tensor_accumulating"]
    whole = max(fine_tune(mesh(), layout, accumulation).validate(step_batch()).device_bytes.values())
    given, _, _ = fine_tune(mesh(), layout, accumulation).place()
    run = fine_tune(holding(mesh(), whole - 1), layout, accumulation)
    with pytest.raises(LayoutRefused):
        run.fit(Loader(train=lambda partition: repeated_token_batch(VOCAB, BATCH, SEQ_LEN + 1), val=None,
                       records=None, batch=BATCH), steps=2 * accumulation, state=given)


@pytest.mark.mesh(devices=8)
def test_the_check_before_placing_reads_a_run_in_the_splits_its_plan_may_take():
    """The whole state a run is checked for before anything is placed is read in the splits its plan
    may take: a run left to the plan in its first that fits, here the batch whole, which pools no
    accumulator; a run fixed to two microbatches in those two, whose window pools one. On devices that
    hold the whole batch's state, the first passes and the second is refused (`Trainer.validate`, as
    `fit` checks)."""
    mesh, layout, _ = CASES["fsdp_tensor_accumulating"]

    def peak(split: int | str, limit: int | None = None) -> int:
        model = models.build("causal_transformer", vocab_size=VOCAB, **TINY_DECODER, num_kv_heads=2)
        trainer = Trainer(LMObjective(model, SEQ_LEN, ema_decay=0.999), optax.adam(1e-3),
                          key=jax.random.key(0), mesh=mesh() if limit is None else holding(mesh(), limit),
                          advanced=TrainerAdvanced(layout=layout), split=split)
        return max(trainer.validate(step_batch()).device_bytes.values())

    whole = peak(1)
    assert peak(2) > whole
    assert peak("auto", limit=whole) == whole
    with pytest.raises(LayoutRefused):
        peak(2, limit=whole)


@pytest.mark.mesh(devices=8)
def test_rules_naming_an_absent_axis_are_refused_and_a_logical_axis_no_rule_names_is_reported():
    """A rule naming an axis the mesh lacks fails validation, the trainer's and the layout's own
    over a placed state, where the same rule naming an axis it has passes. Dropping the
    vocabulary's rule unbinds that axis alone, and every leaf the report lists under it holds the
    vocabulary whole on each device, where the rule split it."""
    mesh = MeshSpec(fsdp=4, tensor=2)
    present = Layout(rules=(("embed", "fsdp"), *DEFAULT_RULES), min_shard=TINY_SHARD)
    absent = Layout(rules=(("embed", "context"), *DEFAULT_RULES), min_shard=TINY_SHARD)
    run = fine_tune(mesh, present)
    before = jax.live_arrays()
    run.validate(step_batch())
    # Validating places nothing: no array outlives it.
    assert {id(array) for array in jax.live_arrays()} <= {id(array) for array in before}
    with pytest.raises(ValueError):
        fine_tune(mesh, absent).validate()
    state = jax.eval_shape(run.initial_state)
    placed = placed_shapes(state, run.shardings(state))
    present.validate(run.device_mesh, placed)
    with pytest.raises(ValueError):
        absent.validate(run.device_mesh, placed)

    bound = fine_tune(mesh, Layout(min_shard=TINY_SHARD)).validate()
    unbound = fine_tune(mesh, Layout(rules=tuple(rule for rule in DEFAULT_RULES if rule[0] != "vocab"),
                                     min_shard=TINY_SHARD)).validate()
    assert set(unbound.unbound) - set(bound.unbound) == {"vocab"}
    listed = unbound.unbound["vocab"]
    assert all(VOCAB in unbound.leaves[path].shard_shape for path in listed)
    assert any(VOCAB not in bound.leaves[path].shard_shape for path in listed)


@pytest.mark.mesh(devices=8)
def test_a_parameter_boxed_with_names_no_rule_places_reports_every_one_of_them():
    """A Flax module's kernel boxed with two names the rules lack takes the shape heuristic,
    and the report names both; a rule for one of them names the other alone."""
    def validated(rules):
        return Trainer(BoxedReadout(), optax.adam(1e-3), key=jax.random.key(0), mesh=MeshSpec(fsdp=2),
                       advanced=TrainerAdvanced(layout=Layout(min_shard=1, rules=rules))).validate()

    loose = validated((("vocab", "fsdp"),))
    named = validated((("vocab", "fsdp"), ("foreign_a", "fsdp")))
    assert set(loose.unbound) - set(named.unbound) == {"foreign_a"}
    assert loose.unbound["foreign_a"] == loose.unbound["foreign_b"] == named.unbound["foreign_b"]


def test_a_layout_places_a_parameter_with_no_declared_axes_by_its_shape_and_names_it():
    """A parameter whose module declares no logical axes (the plain `readout` under `decoder`) is placed
    by the shape heuristic, its largest dimension fsdp divides, never refused, and the layout's report
    names it, and only it: the boxed ones, whose names a rule places or not, are declared (training.md,
    the layout; the owner's ruling on row 6664)."""
    validation = Trainer(BoxedReadout(), optax.adam(1e-3), key=jax.random.key(0), mesh=MeshSpec(fsdp=2),
                         advanced=TrainerAdvanced(layout=Layout(min_shard=1, rules=(("vocab", "fsdp"),
                                                                                    )))).validate()
    assert validation.by_shape == ("params/decoder/readout/kernel",)
    assert validation.leaves["variables/params/decoder/readout/kernel"].spec == P("fsdp")
