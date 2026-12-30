"""Every parameter of every model Dew builds is placed by the axes its module declares, as the layout's rules
place them (`dew.distributed.placement.Layout.shardings`), held to the layout's typed invariants rather than
to a recorded rendering of its placement (ledger 4423): each split names only mesh axes its declared axes'
rules name, divides its dimension and claims a mesh axis once; a leaf below the layout's floor stays whole,
and one a rule can split is split; a leaf no module declares splits its largest dimension fsdp divides; a
trainer's optimizer state and EMA sit as their parameters do. A step so placed trains on par with the same
step on one device, and a pipeline's load on a mesh holds the values and the placement of its training
state's (sharded against unsharded, on the same flows)."""

import contextlib
import functools
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from diffusion_support import source_objective
from flax import linen as nn
from interop_support import extract_fixture
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec, PartitionSpec as P, UnreducedKind
from model_support import attending
from placement_cases import LAYOUT, MIN_SHARD, TRAINED, cases, declared
from reference_error import assert_rows_near
from test_compile_ahead import fine_tune, gpus

from dew import _facts
from dew.batch import unboxed
from dew.checkpoints._legacy import row_free
from dew.checkpoints._state_trees import _planes_sharding
from dew.decision.walking import _placing
from dew.distributed.placement import EXPERTS, UNSPLIT_AXES, Layout, placed_shapes
from dew.inference.banks import bank_sharding, row_sharding
from dew.mesh import (
    DEFAULT_RULES,
    EXPERT_AXIS,
    FSDP_AXIS,
    SEQUENCE_AXIS,
    TENSOR_AXIS,
    axis_rules,
    batch_axes,
    bound_rules,
    inferred_like,
    mesh_axes,
    slice_sequence,
    spec_axes,
    sums_taken,
)
from dew.nn import programs
from dew.nn.aligned import _may_split
from dew.nn.attention_masks import whole_beside
from dew.nn.backbones.layer_names import StoredRow
from dew.nn.backbones.loop_gathering import handed_copies
from dew.nn.backbones.loop_stopping import _placed_groups, _slots_as
from dew.nn.fake_quant import _held_codes, fp8_codes
from dew.nn.inputs import ModelInputs
from dew.nn.kernels import generation, projections
from dew.nn.kernels.formats import NvFp4
from dew.nn.kernels.options import program_digest, shapes_of
from dew.nn.linear import causal_conv1d, entered_conv1d, held_conv1d
from dew.nn.mixers.mamba import _readout
from dew.nn.norms import OutputNorm, output_normed
from dew.nn.precision import _spread
from dew.nn.projections import _leading_whole
from dew.nn.scatter import token_placed
from dew.nn.sharding import (
    boxed,
    boxed_axes,
    drop_leading,
    leading_row,
    looked_up,
    placing,
    prefix_whole,
    with_partitions,
)
from dew.objectives.lm import LMObjective
from dew.quantization import QUANTIZATION, _resident_window, bf16_windows
from dew.sampling.decoding import nucleus_kept, top_k_kept, top_k_top_p_kept
from dew.telemetry import hlo
from dew.telemetry.compiles import Compiles
from dew.telemetry.instrumentation import element_type, hlo_instructions
from dew.training import Trainer, TrainerAdvanced
from dew.training.diloco import on_groups, shared_by_groups
from dew.training.distributed import ruled, start_compiled
from dew.training.memory import splits_parameter
from dew.training.narrow import GATHERED_COPY, handed_in
from dew.training.stages import _sharded

RULES = Layout().axis_rules


def spec_of(leaf) -> PartitionSpec:
    """How `leaf` lies over its mesh."""
    assert isinstance(leaf.sharding, NamedSharding)
    return leaf.sharding.spec


def assert_placed(name: str, tree, placement, mesh, table=None) -> None:
    """Each leaf of `tree`, as `placement` places it on `mesh`, holds the layout's invariants for the axes its
    module declares (`declared`, read through `table` where the run's table names them)."""
    axes = declared(tree, table)
    leaves = jax.tree_util.tree_leaves_with_path(unboxed(tree))
    for (path, leaf), sharding in zip(leaves, jax.tree.leaves(placement), strict=True):
        where = f"{name} {jax.tree_util.keystr(path)} {tuple(leaf.shape)}"
        assert isinstance(sharding, NamedSharding) and sharding.mesh == mesh, where
        assert sharding.memory_kind == "device", where
        spec = tuple(sharding.spec)
        assert len(spec) <= leaf.ndim, (where, spec)
        per_dim = [mesh_axes(entry) for entry in spec] + [()] * (leaf.ndim - len(spec))
        used = [axis for entry in per_dim for axis in entry]
        assert len(used) == len(set(used)), (where, spec)
        assert set(used) <= set(mesh.axis_names) and not set(used) & set(UNSPLIT_AXES), (where, spec)
        for size, entry in zip(leaf.shape, per_dim, strict=False):
            assert size % math.prod(mesh.shape[axis] for axis in entry) == 0, (where, spec)
        elements = math.prod(leaf.shape)
        named = axes[jax.tree_util.keystr(path)]
        if elements < MIN_SHARD:
            assert not used, (where, spec)
            continue
        if named is None:
            # The shape's: fsdp, with expert beside it (`placement.STATE_AXES`), on its largest dimension
            # the two divide, else fsdp alone on its largest fsdp divides, where one does.
            assert set(used) <= {EXPERT_AXIS, FSDP_AXIS, SEQUENCE_AXIS}, (where, spec)
            for group in (mesh.shape[FSDP_AXIS] * mesh.shape[EXPERT_AXIS], mesh.shape[FSDP_AXIS]):
                divisible = [dim for dim, size in enumerate(leaf.shape) if size % group == 0]
                if divisible and group > 1:
                    largest = max(leaf.shape[dim] for dim in divisible)
                    (dim,) = [dim for dim, entry in enumerate(per_dim) if entry]
                    assert leaf.shape[dim] == largest, (where, spec)
                    break
            else:
                assert not used, (where, spec)
        else:
            # Each dimension is split by the first rule of its name, in the layout's order, whose live axes
            # divide it and are held by no other dimension: none stays whole while such a rule is left, none
            # is split by a later rule or over axes no rule of its name names (`dew.mesh.logical_spec`: a
            # declared leaf takes no shape fallback, and flax gives each axis to one dimension). A leaf whose
            # rules split it over no expert axis is stored over expert with fsdp, the two read as one fsdp
            # axis of both sizes (`placement.state_spec`), so each expert device holds a share of it.
            sizes = dict(mesh.shape)
            stored = [EXPERT_AXIS in entry and name != EXPERTS
                      for entry, name in zip(per_dim, named, strict=True)]
            if any(stored):
                sizes.update({FSDP_AXIS: sizes[FSDP_AXIS] * sizes[EXPERT_AXIS], EXPERT_AXIS: 1})
                per_dim = [entry if not joined else
                           tuple(FSDP_AXIS if axis == EXPERT_AXIS else axis for axis in entry
                                 if axis != EXPERT_AXIS or FSDP_AXIS not in entry)
                           for entry, joined in zip(per_dim, stored, strict=True)]
            for dim, (entry, size) in enumerate(zip(per_dim, leaf.shape, strict=True)):
                held = {axis for other, axes in enumerate(per_dim) if other != dim for axis in axes}
                assert entry == first_free(named[dim], size, sizes, held), (where, named, spec)
            joinable = (not any(stored) and EXPERT_AXIS not in used and FSDP_AXIS in used
                        and leaf.shape[next(dim for dim, entry in enumerate(per_dim) if FSDP_AXIS in entry)]
                        % (mesh.shape[FSDP_AXIS] * mesh.shape[EXPERT_AXIS]) == 0)
            assert not joinable, (where, named, spec)


def first_free(name: str | None, size: int, sizes, held: set[str]) -> tuple[str, ...]:
    """The live mesh axes of the first rule of `name` over a mesh of axis `sizes` whose axes divide `size` and
    none of which `held` holds, in the rule's order; empty for an undeclared dimension, a name whose rule
    keeping it whole comes first, or one no such rule is left of (`dew.mesh.logical_spec` drops the axes of
    size one and sets aside a rule that does not divide its dimension)."""
    for rule, assignment in RULES if name is not None else ():
        if rule != name:
            continue
        if assignment is None:
            return ()
        live = tuple(axis for axis in mesh_axes(assignment) if sizes.get(axis, 1) > 1)
        if live and not set(live) & held and size % math.prod(sizes[axis] for axis in live) == 0:
            return live
    return ()


def placed_case(name: str):
    """`name`'s variables, shapes alone, and their placement over `LAYOUT` on the suite's first eight
    devices."""
    mesh = LAYOUT.build(jax.devices()[:8])
    module, args, kwargs = cases()[name]()
    variables = jax.eval_shape(functools.partial(module.init, **kwargs), jax.random.key(0), *args)
    return mesh, module, args, variables, Layout(min_shard=MIN_SHARD).shardings(mesh, variables)


@attending("reference")
@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize("name", sorted(cases()))
def test_each_parameter_is_placed_by_its_declared_axes(name):
    """Every leaf of the case's variables, over a layout of fsdp, expert and tensor of two each, holds the
    layout's invariants for the axes its module declares; a trainer's optimizer state and EMA, where the
    case is trained, sit as their parameters do, and its step count whole."""
    mesh, module, args, variables, placement = placed_case(name)
    assert_placed(name, variables, placement, mesh)
    if name not in TRAINED:
        return
    trainer = Trainer(LMObjective(module, args[0].shape[1], ema_decay=0.9), optax.adamw(1e-3),
                      key=jax.random.key(0), mesh=LAYOUT,
                      advanced=TrainerAdvanced(layout=Layout(min_shard=MIN_SHARD)), tracker=None)
    trainer.device_mesh = mesh
    state = jax.eval_shape(trainer.initial_state)
    placed = trainer.shardings(state)
    assert_placed(name, state.variables, placed.variables, mesh, trainer.objective.parameter_axes)
    adam = placed.opt_state[0]
    for moment in (adam.mu, adam.nu):
        assert jax.tree.leaves(moment) == jax.tree.leaves(placed.variables["params"]), name
    assert jax.tree.leaves(placed.ema) == jax.tree.leaves(placed.variables), name
    assert tuple(adam.count.spec) == (), name


@pytest.mark.mesh(devices=8)
def test_an_expert_meshs_dense_state_is_stored_in_shares_over_its_expert_devices():
    """On a mesh whose only parameter axis is expert (a mixture's expert parallelism), each leaf the layout
    splits is split over the expert devices: the experts of a bank apart, and every dense weight, the
    embedding and the head stored in shares as fsdp would store them (row 16509: the rules placed them on
    fsdp alone, which such a mesh has none of, so each device held them whole)."""
    from dew.distributed.placement import MeshSpec

    mesh = MeshSpec(expert=4).build(jax.devices()[:8])
    module, args, kwargs = cases()["decoder+shared_gate"]()
    variables = jax.eval_shape(functools.partial(module.init, **kwargs), jax.random.key(0), *args)
    placement = Layout(min_shard=MIN_SHARD).shardings(mesh, variables)
    assert_placed("decoder+shared_gate", variables, placement, mesh)
    leaves = jax.tree_util.tree_leaves_with_path(unboxed(variables))
    whole = [jax.tree_util.keystr(path) for (path, leaf), sharding in zip(leaves, jax.tree.leaves(placement),
                                                                          strict=True)
             if math.prod(leaf.shape) >= MIN_SHARD and any(size % 4 == 0 for size in leaf.shape)
             and EXPERT_AXIS not in spec_axes(sharding.spec)]
    assert not whole, whole


@pytest.mark.mesh(devices=8)
def test_a_leaf_is_placed_by_its_own_declaration_never_by_one_declared_under_another_path():
    """A leaf whose own path declares no axes, an unboxed rank-three `params/a/kernel`, is placed as it is
    with no table at all, though a boxed rank-two `params/outer/a/kernel` ending in the same names declares
    its own (train 1554's review of row 14433's head: a suffix's match gave the rank-three leaf the other's
    two axes);
    and the declared leaf keeps its own placement."""
    mesh = LAYOUT.build(jax.devices()[:8])
    declared_tree = {"params": {"outer": {"a": {"kernel": nn.Partitioned(
        jnp.zeros((256, 512)), names=("embed", "mlp"))}}}}
    variables = {"params": {"outer": {"a": {"kernel": jnp.zeros((256, 512))}},
                            "a": {"kernel": jnp.zeros((4, 256, 512))}}}
    layout = Layout(min_shard=MIN_SHARD)
    alone = layout.shardings(mesh, {"params": {"a": variables["params"]["a"]}})["params"]["a"]["kernel"]
    with boxed(boxed_axes(declared_tree)):
        placed = layout.shardings(mesh, variables)["params"]
        owned = layout.shardings(mesh, {"params": {"outer": variables["params"]["outer"]}})["params"]
    assert placed["a"]["kernel"].spec == alone.spec
    assert placed["outer"]["a"]["kernel"].spec == owned["outer"]["a"]["kernel"].spec


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("handed", [False, True], ids=["read", "handed"])
def test_a_weights_placement_read_in_a_trace_holds_under_every_table_that_boxes_it_alike(handed):
    """What a trace reads of one weight's placement (`Layout.leaf_spec`) is that weight's own box, not the
    run's whole table: the trace is taken again under a model of other layers, and made afresh where the
    weight is boxed otherwise. So is a trace that hands a gathered loop its copy of the weight, which it
    holds unboxed (`handed_copies`, row 21059)."""
    mesh = Mesh(np.asarray(jax.devices()[:2]), (FSDP_AXIS,))
    layer, other = (("params", name, "kernel") for name in ("layer", "other"))
    path, kernel = tuple(map(jax.tree_util.DictKey, layer)), jax.ShapeDtypeStruct((32, 64), jnp.float32)
    layout = Layout(min_shard=1)

    def read():
        if not handed:
            return layout.leaf_spec(mesh, path, kernel)
        with jax.set_mesh(mesh), placing(layout):
            return jax.eval_shape(lambda held: handed_copies(
                held, (FSDP_AXIS,), jax.sharding.get_abstract_mesh(), lambda *_: True, scope=("params",)),
                {"layer": {"kernel": kernel}})

    with boxed({layer: ("embed", "mlp")}), _facts.recording() as reads:
        first = read()
    with boxed({layer: ("embed", "mlp"), other: ("mlp", "embed")}):
        assert _facts.still(reads) and read() == first
    with boxed({layer: ("mlp", "embed")}):
        assert not _facts.still(reads)


@pytest.mark.mesh(devices=2)
def test_a_box_whose_names_no_rule_places_leaves_its_weight_to_its_shape():
    """A module that boxes its weight in names of its own, none of which a rule mentions, has it placed as an
    unboxed weight is, by its shape; a factored moment of one a rule does name keeps to that box, though the
    name it holds is one no rule places."""
    mesh = Mesh(np.asarray(jax.devices()[:2]), (FSDP_AXIS,))
    key, layout = ("params", "layer", "kernel"), Layout(rules=(("wide", FSDP_AXIS),), min_shard=1)
    path = tuple(map(jax.tree_util.DictKey, key))

    def placed(shape, table):
        with boxed(table):
            return layout.leaf_spec(mesh, path, jax.ShapeDtypeStruct(shape, jnp.float32))

    by_shape = placed((32, 64), {})
    assert placed((32, 64), {key: ("rows", "columns")}) == by_shape == PartitionSpec(None, FSDP_AXIS)
    assert not spec_axes(placed((64,), {key: ("wide", "columns")})) and spec_axes(placed((64,), {}))


@pytest.mark.mesh(devices=5)
def test_coded_policy_and_adapter_inputs_split_their_codes_and_scales_by_vocabulary():
    from dew.distributed.held_rows import HeldRows
    from dew.lora import LoRA
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.objectives import DistillationObjective
    from dew.objectives.rl import PPOObjective, ValueHead
    from dew.quantization import coded_tables
    from dew.training import MeshSpec

    model = CausalTransformer(vocab_size=129, emb_features=16, num_heads=2, num_layers=1,
                              max_seq_len=8, mlp_features=32, tie_embeddings=False)
    variables = nn.unbox(model.init(jax.random.key(0), jnp.zeros((1, 4), jnp.int32)))
    adapter = LoRA(rank=2, modules=("q_proj",)).apply(model, variables, key=0)
    coded = coded_tables(variables, sites=("embed_tokens",))
    policy = PPOObjective(model, 7, critic=ValueHead(model), variables=coded)
    frozen = LMObjective(adapter.model, 7, variables=coded_tables(adapter.variables, sites=("embed_tokens",)))
    distilling = DistillationObjective(LMObjective(model, 7, variables=variables),
                                       LMObjective(model, 7, variables=coded))
    mesh = MeshSpec(fsdp=5).build(jax.devices()[:5])
    for objective, location in ((policy, (QUANTIZATION, "policy")), (frozen, (QUANTIZATION,)),
                                (distilling, ("teacher", QUANTIZATION))):
        path = "/".join((*location, "embed_tokens", "embedding"))
        layout = Layout(host_parameters=(path,), min_shard=1, tolerance=1.)
        trainer = Trainer(objective, optax.sgd(0.01), key=4, mesh=mesh,
                          advanced=TrainerAdvanced(layout=layout))
        with objective.boxes():
            held = trainer.place()[0].variables
        if objective is distilling:
            rows = HeldRows.placed(held, lambda: jax.eval_shape(distilling.init, jax.random.key(0), {}))
            own = rows.trimmed(held)["teacher"][QUANTIZATION]
            jax.tree.map(np.testing.assert_array_equal, own, coded[QUANTIZATION])
        for key in location:
            held = held[key]
        table = held["embed_tokens"]["embedding"]
        for plane in (table.codes, table.scales):
            assert plane.sharding.memory_kind == "pinned_host"
            assert {shard.data.shape[0] for shard in plane.addressable_shards} == {26}


def test_a_lookup_reads_a_split_packed_banks_fields_by_the_bank_they_pack():
    """A split packed bank's fields (`NvFp4`'s, each a tree path ending in its field's attribute key) are
    read by the bank's own path (`sharding.looked_up`): an expert bank's packed fields are no lookup table,
    its declared axes the bank's experts', and no field's key is lost from its path."""
    declared_tree = {"params": {"experts": {"w": nn.Partitioned(jnp.zeros((2, 256, 64)),
                                                                names=("exp", "embed", "mlp"))}}}
    packed = {"params": {"experts": {"w": NvFp4.quantized(jnp.ones((2, 256, 64)))}}}
    fields = jax.tree_util.tree_leaves_with_path(packed)
    assert any(isinstance(path[-1], jax.tree_util.GetAttrKey) for path, _ in fields)
    with boxed(boxed_axes(declared_tree)):
        assert not any(looked_up(path, jnp.ndim(leaf)) for path, leaf in fields)


def pipeline_placed(name: str, source):
    """The placement on an eight-device mesh of `LAYOUT` of the training state of the pipeline at `source`
    (`diffusion_support.source_objective`), held to the layout's invariants (`assert_placed`)."""
    _, objective = source_objective(source)
    mesh = LAYOUT.build(jax.devices()[:8])
    trainer = Trainer(objective, optax.adamw(1e-3), key=jax.random.key(0), mesh=LAYOUT,
                      advanced=TrainerAdvanced(layout=Layout(min_shard=MIN_SHARD)), tracker=None)
    trainer.device_mesh = mesh
    state = jax.eval_shape(trainer.initial_state)
    placed = trainer.shardings(state)
    assert_placed(name, state.variables, placed.variables, mesh, objective.parameter_axes)
    return placed


@attending("xla")
@pytest.mark.mesh(devices=8)
def test_a_pipelines_frozen_language_tower_is_split_as_its_draw_declares(tmp_path):
    """Qwen-Image's frozen language tower, held under its encoder's `text_encoder`, is placed by the axes
    its draw declares, its heads and MLP split over the tensor axis, as the layout's invariants hold them,
    not by the shape heuristic, which splits nothing over tensor (row 4407: the tower's table named its
    parameters by paths its held tree lays out otherwise, so none of them was found)."""
    source = extract_fixture(Path(__file__).with_name("fixtures") / "qwen_image_source.tar.xz", tmp_path)
    placed = pipeline_placed("qwen-image", source)
    tower = [sharding for path, sharding in jax.tree_util.tree_leaves_with_path(placed.variables)
             if "text_encoder" in jax.tree_util.keystr(path)]
    assert tower and any(TENSOR_AXIS in mesh_axes(entry) for sharding in tower for entry in sharding.spec)


@attending("xla")
def test_a_fresh_starts_program_for_a_gpu_draws_through_rolled_loops():
    """A fresh run's start program compiled for a GPU (`start_compiled`, as a run compiled ahead and a run
    starting compile it) draws through threefry's rounds as loops (`dew.training.distributed.drawing`), a
    loop for each draw, the start program's contract (docs/design/training.md), where every draw's twenty
    rounds were unrolled into hash arithmetic, the program's whole compile (row 6740: a DiT's start
    compiled several times slower unrolled than rolled). Its bits are the default lowering's
    (`test_gpu_compile_ahead`'s fresh state on a GPU)."""
    from dew.training import MeshSpec

    trainer = fine_tune(MeshSpec().build(gpus("sm90")))
    start = trainer._started()
    compiled = start_compiled(start.placing, start.initializer, shapes_of(start.key), start.abstract,
                              start.shardings, trainer.device_mesh)
    # Its optimized module's instructions, read through XLA's own schema.
    (module,) = compiled.runtime_executable().hlo_modules()
    loops = sum(1 for instruction in hlo.instructions(module) if instruction.opcode == "while")
    drawn = sum(1 for leaf in jax.tree.leaves(start.abstract.variables["params"]) if leaf.ndim > 1)
    assert loops >= drawn > 0, (loops, drawn)


def test_a_weak_typed_leafs_placed_shape_lowers_the_program_its_array_is_called_with():
    """A weakly typed leaf (a step's count made from a Python scalar) placed as its shape as a host step's
    pass places it (`placed_shapes`'s `weak`) keeps its weak type, so a program lowered over the shape is
    the program its call over the placed array lowers, by Dew's fingerprint, the key a file of programs
    and its compiles are held to (`options.program_digest`): a host step's pass over shapes compiles the
    programs its steps take (row 8381, where a copy of `placed_shapes` kept the weak type it dropped)."""
    sharding = NamedSharding(jax.sharding.Mesh(np.asarray(jax.devices()[:1]), ("data",)), PartitionSpec())
    count = jax.device_put(jnp.asarray(3), sharding)
    assert jax.typeof(count).weak_type
    shape = placed_shapes(count, sharding, weak=True)
    stepped = jax.jit(lambda count: count + 1)
    assert program_digest(stepped.trace(shape).lower()) == program_digest(stepped.trace(count).lower())


@pytest.mark.mesh(devices=8)
def test_a_layouts_empty_rule_table_splits_a_batchs_rows_over_no_axis():
    """A layout whose rule table is empty (`Layout(rules=())`) splits a batch's rows over no mesh axis, as a
    trainer binds it (`dew.training.distributed.ruled`), where the default table splits them over the data
    axes (row 15454: an empty table bound read as none, the default table's in its place)."""

    class Owner:
        def __init__(self, layout):
            self.layout = layout

        @ruled
        def rows(self, mesh):
            return batch_axes(mesh)

    mesh = jax.make_mesh((8,), ("data",))
    assert "data" in Owner(Layout()).rows(mesh)
    assert Owner(Layout(rules=())).rows(mesh) == ()


def test_a_function_traced_under_a_layouts_empty_rule_table_traces_again_under_none():
    """One jitted function reading the rules in context (`axis_rules`), traced under a layout's empty table
    (`bound_rules(())`), traces again where no layout's are bound (`bound_rules(None)`) and reads the default
    table: both bind the same empty table in Flax's context, and whether a layout's are bound is part of
    JAX's trace context (row 15511: the second call ran the first's program)."""
    counted = jax.jit(lambda value: value + len(axis_rules()))
    with bound_rules(()):
        assert int(counted(0)) == 0
    with bound_rules(None):
        assert int(counted(0)) == len(DEFAULT_RULES)


# --- specs naming axes a value is a sum over ------------------------------------

DATA = {"data"}


def explicit(**axes: int) -> Mesh:
    """A mesh of `axes`' sizes, each Explicit, over the first devices."""
    count = math.prod(axes.values())
    return Mesh(np.asarray(jax.devices()[:count]).reshape(tuple(axes.values())), tuple(axes),
                axis_types=(AxisType.Explicit,) * len(axes))


def shaped(mesh, spec, *shape: int, dtype=jnp.float32) -> jax.ShapeDtypeStruct:
    return jax.ShapeDtypeStruct(shape, dtype, sharding=NamedSharding(mesh, spec))


def summed(mesh, spec, *parts) -> jax.Array:
    """The sum of `parts`, one held on each device of the data axis and not yet taken (`unreduced`), its
    dimensions split by `spec`."""
    stacked = jax.device_put(jnp.stack(parts), NamedSharding(mesh, P("data", *spec)))
    return jax.shard_map(lambda held: held[0], mesh=mesh, in_specs=P("data", *spec),
                         out_specs=P(*spec, unreduced=DATA), check_vma=False)(stacked)


# Each transform of a sharding, a spec's partitions it takes and the ones it gives.
TRANSFORMS = {
    "a row freed": (lambda held: row_free(held, axis=0), ("fsdp", None), (None, None)),
    "a delta's planes": (_planes_sharding, ("fsdp", None), (None, "fsdp", None)),
    "a bank of it": (lambda held: bank_sharding(held, memory_kind=None), ("fsdp", None),
                     (None, "fsdp", None)),
    "a row of its bank": (lambda held: row_sharding(bank_sharding(held, memory_kind=None)), ("fsdp", None),
                          ("fsdp", None)),
    "whole dimensions before it": (lambda held: _leading_whole(held, 2), ("fsdp", None),
                                   (None, None, "fsdp", None)),
    "fewer dimensions": (lambda held: _sharded(held, held.mesh, ("fsdp",)), ("fsdp", None), ("fsdp",)),
    "a stored bank's row": (lambda held: StoredRow(jax.ShapeDtypeStruct(
        (2, 4, 8), jnp.float32, sharding=held), (0,)).sharding, (None, "fsdp", None), ("fsdp", None)),
    "offsets put beside it": (lambda held: _placing(held)[1](
        jax.ShapeDtypeStruct((2, 4, 8), jnp.float32)).sharding, ("fsdp", None), (None, "fsdp", None)),
    "prefixed and dropped": (lambda held: drop_leading(prefix_whole(held, 2), 2), ("fsdp", None),
                             ("fsdp", None)),
}


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("over",
                         [{"reduced": DATA}, {"unreduced": DATA, "unreduced_kind": UnreducedKind.max}],
                         ids=["reduced", "unreduced"])
@pytest.mark.parametrize("transform", TRANSFORMS)
def test_a_shardings_transform_keeps_the_axes_its_value_is_a_sum_over(transform, over):
    """Every consumer that derives one sharding from another reads its partitions alone and keeps the axes
    its value is summed over and how (rows 17984, 18823)."""
    derive, given, expected = TRANSFORMS[transform]
    assert derive(NamedSharding(explicit(fsdp=2, data=2), P(*given, **over))).spec == P(*expected, **over)


@pytest.mark.mesh(devices=4)
def test_a_value_laid_as_another_takes_its_partitions_and_keeps_its_own_sum():
    """A traced value placed as another lies (tokens, slots, groups, a key beside its query) takes the other's
    split and keeps the axes it is itself summed over; an aligned read splits by the ones it is not whole
    over; and a layout's check, a sampler and a group's DiLoCo copies read a reduced spec."""
    mesh = explicit(fsdp=2, data=2)
    own = {"unreduced": DATA, "unreduced_kind": UnreducedKind.max}
    with jax.set_mesh(mesh):
        for place, split, shape, laid in ((token_placed, (None, "fsdp", None), (2, 4, 8), None),
                                          (_slots_as, (None, "fsdp", None), (2, 4, 8), None),
                                          (_placed_groups, ("fsdp", None), (2, 4), None),
                                          (lambda key, query: whole_beside(query, key),
                                           (None, "fsdp", None, None),
                                           (2, 4, 2, 4), (None,) * 4)):
            value = shaped(mesh, P(*(split if laid else (None,) * len(shape)), **own), *shape)
            beside = shaped(mesh, P(*split, reduced=DATA), *shape)
            assert jax.eval_shape(place, value, beside).sharding.spec == P(*(laid or split), **own)
        split = []
        for over in ({"reduced": DATA}, {"unreduced": DATA}):
            jax.eval_shape(lambda limb: split.append(_may_split([limb])),
                           shaped(mesh, P(None, None, **over), 2, 4))
        assert split == [False, True]
        reduced = shaped(mesh, P("fsdp", None, None, None, reduced=DATA), 2, 4, 4, 2)
        assert jax.eval_shape(functools.partial(_readout, 4), reduced,
                              shaped(mesh, P(), 2, 4, 2)).shape == (2, 4, 4)
    leaf = shaped(mesh, P("fsdp", None, reduced=DATA), 4, 8)
    assert splits_parameter(leaf) and handed_in({GATHERED_COPY: {"k": leaf.sharding}}) is not None
    layout = Layout(min_shard=1)
    layout.check({"params": {"w": nn.Partitioned(jax.ShapeDtypeStruct((4, 8), jnp.float32),
                                                 ("embed", None))}},
                 {"params": {"w": leaf.sharding}}, mesh)
    assert "variables/params/w" in layout.validate(mesh, {"variables": {"params": {"w": leaf}}}).leaves
    groups = NamedSharding(explicit(diloco=2, data=2), P(None, None, reduced=DATA))
    assert shared_by_groups(groups, jax.ShapeDtypeStruct((4, 8), jnp.float32)).spec == P(
        "diloco", None, reduced=DATA)
    assert on_groups(groups).spec == P("diloco", None, None, reduced=DATA)
    # A dimension left to the partitioner stays so, and axes no longer summed over are named no more.
    mixed = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("stage", "data"),
                 axis_types=(AxisType.Explicit, AxisType.Auto))
    free = NamedSharding(mixed, P("stage", P.UNCONSTRAINED))
    assert prefix_whole(free).spec == bank_sharding(free, memory_kind=None).spec == P(
        None, "stage", P.UNCONSTRAINED)
    assert with_partitions(free.spec, ("stage", P.UNCONSTRAINED)) == free.spec
    assert with_partitions(P("fsdp", None, **own), ("fsdp", None), over=("fsdp",)) == P("fsdp", None)


def _drawn(seed: int, *shape: int, scale: float = 1.0, dtype=jnp.float32) -> jax.Array:
    return jnp.asarray(np.random.default_rng(seed).normal(size=shape) * scale, dtype)


def _projected(project):
    weight, blocks = _drawn(1, 1, 128, 128, scale=0.1, dtype=jnp.bfloat16), jnp.asarray([1], jnp.int32)
    return lambda x: project(x, weight, blocks, out_dtype=jnp.bfloat16)


SCORES = (jnp.asarray([[0.0, 5.0, 4.0, 0.0], [1.0, 0.0, 0.0, 5.0]]),
          jnp.asarray([[6.0, -4.0, -3.0, 5.0], [4.0, 6.0, 0.0, -4.0]]))
BLOCKS = tuple(_drawn(seed, 128, 128, dtype=jnp.bfloat16) for seed in (2, 3))
BANKS = tuple(sign * _drawn(4, 2, 32, 32, scale=4.0) + _drawn(5, 2, 32, 32, scale=0.25) for sign in (1, -1))
CONVOLVED = tuple(share * _drawn(6, 4, 8, 4) for share in (0.3, 0.7))
NONLINEAR = {
    "a sampler's top k and nucleus": (lambda x: top_k_top_p_kept(x, 2, 0.2), (None, "fsdp"), SCORES),
    "a sampler's nucleus": (lambda x: nucleus_kept(x, 0.2), (None, "fsdp"), SCORES),
    "a sampler's top k": (lambda x: top_k_kept(x, 2), (None, "fsdp"), SCORES),
    "fp8 codes": (fp8_codes, ("fsdp", None), (jnp.full((4, 16), 500.0), jnp.full((4, 16), -499.0))),
    "an fp8 projection by blocks": (_projected(projections.blockwise_fp8_projection), (None, None), BLOCKS),
    "an mxfp8 projection": (_projected(projections.mxfp8_projection), (None, None), BLOCKS),
    "nvfp4 words and scales": (NvFp4.quantized, (None, None, None), BANKS),
    "an activated convolution": (lambda x: causal_conv1d(x, _drawn(7, 4, 1, 3), activation=True,
                                                         bias=_drawn(8, 4)),
                                 ("fsdp", None, None), CONVOLVED),
}


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("read", NONLINEAR)
def test_a_sum_not_yet_taken_is_taken_before_it_is_read_nonlinearly(read):
    """A value held as its terms on the devices of an axis reads as the value itself, never as each term
    alone (rows 17984, 18766)."""
    function, spec, parts = NONLINEAR[read]
    mesh = explicit(fsdp=2, data=2)
    with jax.set_mesh(mesh):
        got = jax.jit(function)(summed(mesh, spec, *parts))
        held, term = (jax.jit(function)(jax.device_put(value, NamedSharding(mesh, P())))
                      for value in (sum(parts), parts[0]))
    pairs = list(zip(jax.tree.leaves(got), jax.tree.leaves(held), strict=True))
    for mine, theirs in pairs:
        assert not spec_of(mine).unreduced
        if read == "an activated convolution":
            assert_rows_near(np.asarray(mine).reshape(-1, 4), np.asarray(theirs).reshape(-1, 4), read,
                             scaled=1e-5)
        else:
            np.testing.assert_array_equal(np.asarray(mine), np.asarray(theirs))
    assert any(not np.array_equal(one, other) for one,
               other in zip(jax.tree.leaves(term), jax.tree.leaves(held),
                                                                   strict=True)), "the first term reads alike"


@pytest.mark.mesh(devices=4)
def test_a_bf16_kernels_words_are_its_sums_and_lie_as_it_does():
    """A resident kernel's bf16 words (`Bf16Window`), its split dimension theirs: a reduced one's keep its
    spec, and one not yet summed is summed before it is encoded, through the public `bf16_windows` too."""
    mesh = explicit(fsdp=2, data=2)
    reduced = NamedSharding(mesh, P(None, "fsdp", reduced=DATA))
    window = _resident_window(jax.device_put(jnp.ones((128, 4), jnp.bfloat16), reduced), reduced, "w",
                              agree=False)
    assert spec_of(window.words) == P("fsdp", None, reduced=DATA)
    parts = [jnp.broadcast_to(jnp.asarray(row, jnp.bfloat16), (128, 4))
             for row in ([1.0, 1.25, 1.5, 1.75], [2.0, 2.5, 3.0, 3.5])]
    kernel = summed(mesh, (None, "fsdp"), *parts)
    window = _resident_window(kernel, kernel.sharding, "w", agree=False)
    assert spec_of(window.words) == spec_of(window.meta) == P("fsdp", None)
    public = bf16_windows({"params": {"w": {"kernel": kernel}}}, sites=("w",))[QUANTIZATION]["w"]["kernel"]
    for held in (window, public):
        np.testing.assert_array_equal(np.asarray(held.decoded()), np.asarray(sum(parts)))


@pytest.mark.mesh(devices=4)
def test_a_reduced_values_reading_stays_reduced():
    """A value alike on every device of an axis it was summed over stays named so through a sampler's keep
    mask and FP8's codes, whose values are the whole one's."""
    mesh = explicit(fsdp=2, data=2)
    with jax.set_mesh(mesh):
        for read, spec, value in ((lambda x: top_k_top_p_kept(x, 2, 0.2), P(None, "fsdp", reduced=DATA),
                                   SCORES[1]),
                                  (fp8_codes, P("fsdp", None, reduced=DATA), jnp.full((4, 16), 1.5))):
            got = jax.jit(read)(jax.device_put(value, NamedSharding(mesh, spec)))
            assert spec_of(got) == spec
            np.testing.assert_array_equal(np.asarray(got), np.asarray(read(value)))
        held = shaped(mesh, P("fsdp", None, reduced=DATA), 4, 16, dtype=jnp.float8_e4m3fn)
        assert jax.eval_shape(_held_codes, held).sharding.spec == held.sharding.spec


@pytest.mark.mesh(devices=4)
def test_a_spread_values_cotangent_is_summed_wide_over_a_reduced_axis():
    """`precision._spread`'s transpose sums a row's cotangents in a wider width on a CPU: 1e7, 1 and -1e7 sum
    to 1, over a value reduced over an axis too, whose cotangent is each device's term (row 18767)."""
    mesh = explicit(fsdp=2, data=2)

    def over_data(value, **out):
        return jax.shard_map(lambda x: x, mesh=mesh, axis_names=frozenset(DATA), in_specs=P(),
                             out_specs=P(**out),
                             check_vma=False)(value)

    rows = NamedSharding(mesh, P("fsdp", None))
    value = jax.device_put(jnp.ones((4, 1)), rows)
    cotangent = jax.device_put(jnp.tile(jnp.asarray([1e7, 1.0, -1e7, 0, 0, 0, 0, 0], jnp.float32), (4, 1)),
                               rows)

    @jax.jit
    def run(value, cotangent):
        out, pull = jax.vjp(lambda x: _spread(x, (4, 8), None), value)
        return out, pull(cotangent)[0]

    out, gradient = run(value, cotangent)
    np.testing.assert_array_equal(np.asarray(gradient), np.ones((4, 1)))
    reduced, terms = run(over_data(value, reduced=DATA), over_data(cotangent, unreduced=DATA))
    assert (spec_of(reduced), spec_of(terms)) == (P("fsdp", None, reduced=DATA),
                                                            P("fsdp", None, unreduced=DATA))
    np.testing.assert_array_equal(np.asarray(reduced), np.asarray(out))
    np.testing.assert_array_equal(np.asarray(sums_taken(terms)), np.full((4, 1), mesh.shape["data"]))


@pytest.mark.parametrize("over", [{}, {"reduced": DATA}, {"unreduced": DATA}],
                         ids=["plain", "reduced", "unreduced"])
def test_a_b200s_fp8_codes_are_stored_as_packed_words(over):
    """FP8 codes compiled for four B200s leave their fusion as packed 32-bit words, never bytes, and are
    reduced over an axis only where their input is not yet summed over it."""
    mesh = Mesh(np.asarray(gpus("sm100", 4)).reshape(2, 2), ("fsdp", "data"),
                axis_types=(AxisType.Explicit,) * 2)
    with jax.set_mesh(mesh):
        compiled = jax.jit(fp8_codes).lower(shaped(mesh, P("fsdp", None, **over), 4, 16)).compile()
    [module] = compiled.runtime_executable().hlo_modules()
    instructions = list(hlo.instructions(module))
    fused = {(element_type(held.proto.shape), math.prod(held.proto.shape.dimensions))
             for held in instructions if held.entry and held.opcode == "fusion"}
    assert ("u32", 8) in fused and "f8e4m3fn" not in {element for element, _ in fused}, fused
    assert any(held.opcode == "all-reduce" for held in instructions) is ("unreduced" in over)
    assert compiled.output_shardings.spec == P("fsdp", None, **({} if "unreduced" in over else over))


# --- convolutions, slices and rows over an Explicit mesh ------------------------

FIELDS = {"x": ("row", "position", "channel"), "kernel": ("channel", "unit", None), "bias": ("channel",),
          "valid": ("row", "position"), "documents": ("row", "position"), "held": ("row", None, "channel"),
          "entering": ("row", None, None, "channel"), "entered": ("row", None)}
"""What each dimension of a convolution's operands ranges over."""
CONVOLUTIONS = {
    "causal": lambda x, kernel, bias, **_: causal_conv1d(x, kernel, None, bias),
    "by document": lambda x, kernel, valid, documents,
    **_: causal_conv1d(x, kernel, valid=valid, segments=documents),
    "held": lambda x, kernel, valid, held, **_: held_conv1d(x, kernel, valid, held, right_padded=True),
    "entered": lambda x, kernel, valid, documents, entering, entered, **_: entered_conv1d(
        x, kernel, valid, documents, entering, entered),
}
SPLITS = {
    # A row's convolution is its device's own, whatever axis lies beside its rows', Auto or Explicit (rows
    # 18819, 18979).
    "rows": ({"fsdp": 2}, {"row": "fsdp"}, None),
    "rows beside an idle axis": ({"fsdp": 2, "data": 2}, {"row": "fsdp"}, None),
    "rows beside an Auto axis": ({"data": 2, "fsdp": 2}, {"row": "fsdp"}, None),
    "rows and positions": ({"fsdp": 2, "sequence": 2}, {"row": "fsdp", "position": "sequence"}, None),
    # Alike over a third axis they were summed over (row 19013).
    "rows and channels, reduced": ({"fsdp": 2, "tensor": 2, "sequence": 2},
                                   {"row": "fsdp", "channel": "tensor"},
                                   "sequence"),
}


@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize("split", SPLITS)
@pytest.mark.parametrize("kind", CONVOLUTIONS)
def test_a_convolution_over_a_split_mesh_is_the_whole_ones(kind, split):
    """Each of `dew.nn.linear`'s causal convolutions, its operands split over an Explicit mesh, gives the
    unsplit outputs and gradients, split as its input is, and exchanges nothing where its rows alone are over
    an Explicit mesh, the one that enters histories reading each row's where it lies (row 19664); beside an
    Auto axis a row's convolution is split over that axis too."""
    axes, over, reduced = SPLITS[split]
    mesh = explicit(**axes)
    if "Auto" in split:
        mesh = Mesh(mesh.devices, mesh.axis_names, axis_types=(AxisType.Auto, AxisType.Explicit))
    sizes = {"row": 4, "position": 8, "channel": 4, "unit": 1}
    drawn = {name: _drawn(at,
                          *(sizes.get(ranged, {"kernel": 3, "entered": 1}.get(name, 2)) for ranged in ranges))
             for at, (name, ranges) in enumerate(FIELDS.items())}
    drawn |= {"valid": jnp.ones((4, 8), bool), "documents": jnp.ones((4, 8), jnp.int32),
              "entering": drawn["entering"][:, :1], "entered": jnp.ones((4, 1), jnp.int32)}
    weights = _drawn(9, 4, 8, 4)

    def run(trained, fields, weights):
        def loss(trained):
            given = {**fields, **trained}
            summed = reduced and not jax.typeof(given["x"]).sharding.mesh.empty
            if summed:
                for name in ("x", "held", "entering"):
                    spec = jax.typeof(given[name]).sharding.spec
                    given[name] = jax.sharding.reshard(given[name],
                                                       NamedSharding(mesh, spec.update(reduced={reduced})))
            out = jax.tree.leaves(CONVOLUTIONS[kind](**given))
            if summed:
                out = [jax.sharding.reshard(leaf, jax.typeof(leaf).sharding.spec.update(reduced=frozenset()))
                       for leaf in out]
            return jnp.sum(out[0] * weights), out

        (_, out), gradient = jax.value_and_grad(loss, has_aux=True)(trained)
        return out, gradient

    def parted(place):
        fields = {name: place(leaf, FIELDS[name]) for name, leaf in drawn.items()}
        trained = {name: fields.pop(name) for name in ("x", "kernel")}
        return trained, fields, place(weights, FIELDS["x"])

    held = jax.jit(run)(*parted(lambda leaf, _: leaf))
    with jax.set_mesh(mesh):
        given = parted(lambda leaf, ranges: jax.device_put(
            leaf, NamedSharding(mesh, P(*(over.get(ranged) for ranged in ranges)))))
        got = jax.jit(run)(*given)
        fields = {**given[0], **given[1]}
        forward = jax.jit(lambda fields: CONVOLUTIONS[kind](**fields)).lower(fields).compile()
        if "Auto" in split and kind == "causal":
            with bound_rules(DEFAULT_RULES):
                traced = jax.make_jaxpr(lambda fields: CONVOLUTIONS[kind](**fields))(fields)
            assert ("data", "fsdp") in [equation.params["in_specs"][0][0] for equation in programs.equations(
                traced.jaxpr) if equation.primitive.name == "shard_map"]
    for mine, theirs in zip(jax.tree.leaves(got), jax.tree.leaves(held), strict=True):
        assert_rows_near(np.asarray(mine).reshape(-1, mine.shape[-1]),
                         np.asarray(theirs).reshape(-1, mine.shape[-1]), f"{kind} over {split}", scaled=1e-5)
    assert spec_of(got[0][0]) == P(*(over.get(ranged) for ranged in FIELDS["x"]))
    moved = {instruction.op for instruction in hlo_instructions(forward).values()} & {
        "all-gather", "all-reduce", "collective-permute", "all-to-all"}
    assert set(over) != {"row"} or "Auto" in split or not moved, moved


@pytest.mark.mesh(devices=4)
def test_a_convolution_mapped_over_a_split_axis_and_one_of_split_documents_are_the_whole_ones():
    """A convolution mapped over an Explicit stage axis (row 19016), and one whose documents are split over
    positions its activations are whole over, their width with the kernel's two taps odd."""
    stages = explicit(stage=2, fsdp=2)
    bank, kernels = _drawn(1, 2, 2, 4, 4), _drawn(2, 2, 4, 1, 3)
    with jax.set_mesh(stages):
        got = jax.jit(jax.vmap(causal_conv1d, spmd_axis_name="stage"))(
            jax.device_put(bank, NamedSharding(stages, P("stage", "fsdp"))),
            jax.device_put(kernels, NamedSharding(stages, P("stage"))))
    held = jnp.stack([causal_conv1d(*pair) for pair in zip(bank, kernels, strict=True)])
    assert_rows_near(np.asarray(got).reshape(-1, 4), np.asarray(held).reshape(-1, 4), "stages", scaled=1e-5)
    mesh, x, kernel = explicit(fsdp=2, sequence=2), _drawn(3, 2, 8, 4), _drawn(4, 4, 1, 2)
    ones = jnp.ones((2, 8), jnp.int32)
    held = CONVOLUTIONS["by document"](x, kernel, ones.astype(bool), ones)
    with jax.set_mesh(mesh):
        given = [jax.device_put(leaf, NamedSharding(mesh, spec)) for leaf, spec in (
            (x, P("fsdp")), (kernel, P()), (ones.astype(bool), P("fsdp", "sequence")),
            (ones, P("fsdp", "sequence")))]
        got = jax.jit(lambda *fields: CONVOLUTIONS["by document"](*fields))(*given)
    assert spec_of(got) == P("fsdp", None, None)
    assert_rows_near(np.asarray(got).reshape(-1, 4), np.asarray(held).reshape(-1, 4), "documents",
                     scaled=1e-5)

    # Replicated `x` with Explicit row-sharded `segments` inherits the peer batch split on 2 GPUs
    # (launching `rime.short_conv` under `short_conv='rime'` without refusal) and matches 1-device VJP.
    from dew.nn.kernels.lowered import reached_operations, rime_launch

    mesh_d = explicit(data=2)
    x_rep, k_rep = _drawn(11, 2, 8, 4), _drawn(12, 4, 1, 3)
    segs = jnp.asarray([[1, 1, 1, 2, 2, 2, 2, 2], [1, 1, 2, 2, 3, 3, 3, 3]], jnp.int32)

    def loss_conv(a, w, s):
        return jnp.sum(causal_conv1d(a, w, segments=s, activation=False))

    want_v, want_g = jax.value_and_grad(loss_conv, argnums=(0, 1))(x_rep, k_rep, segs)
    got_v, got_g = jax.jit(jax.value_and_grad(loss_conv, argnums=(0, 1)))(
        jax.device_put(x_rep, NamedSharding(mesh_d, P())),
        jax.device_put(k_rep, NamedSharding(mesh_d, P())),
        jax.device_put(segs, NamedSharding(mesh_d, P("data", None))),
    )
    assert_rows_near(np.asarray(got_g[0]).reshape(-1, 4), np.asarray(want_g[0]).reshape(-1, 4),
                     "peer_conv_dx", scaled=1e-5)
    assert_rows_near(np.asarray(got_g[1]).reshape(-1, 3), np.asarray(want_g[1]).reshape(-1, 3),
                     "peer_conv_dw", scaled=1e-5)
    assert_rows_near(np.asarray([[float(got_v)]]), np.asarray([[float(want_v)]]),
                     "peer_conv_val", scaled=1e-5)
    gpu_d = Mesh(np.asarray(generation.compile_only_gpus("sm90", count=2)), ("data",),
                 axis_types=(AxisType.Explicit,))
    with generation.assumed("sm90"), generation.chosen(short_conv="rime"):
        low_peer = jax.jit(jax.value_and_grad(loss_conv, argnums=(0, 1))).lower(
            jax.ShapeDtypeStruct((4, 16, 32), jnp.bfloat16, sharding=NamedSharding(gpu_d, P())),
            jax.ShapeDtypeStruct((32, 1, 4), jnp.bfloat16, sharding=NamedSharding(gpu_d, P())),
            jax.ShapeDtypeStruct((4, 16), jnp.int32, sharding=NamedSharding(gpu_d, P("data", None))),
        )
        assert {"rime.depthwise_conv1d_fwd", "rime.depthwise_conv1d_bwd"} <= set(
            reached_operations(low_peer, rime_launch))
        low_peer.compile()


@pytest.mark.mesh(devices=4)
def test_a_groups_norm_split_across_its_heads_is_the_whole_ones():
    """Mamba's grouped output norm (`output_normed`), its heads split over devices across its groups, stays
    split and gives the unsplit outputs and gradients."""
    mesh, norm = explicit(fsdp=2, data=2), OutputNorm(1e-6, heads=4)
    heads = P(None, None, "fsdp", None)
    given = tuple((_drawn(seed, *shape, scale=0.3) + shift, spec) for seed,
                  (shape, shift, spec) in enumerate((
        ((2, 4, 4, 8), 0.0, heads), ((2, 4, 4, 8), 0.0, heads), ((4, 8), 1.0, P("fsdp", None)))))
    weights = _drawn(9, 2, 4, 4, 8)

    def run(*operands):
        def loss(*operands):
            out = output_normed(norm, *operands, jnp.float32, jnp.float32)
            return jnp.sum(out * weights), out
        return jax.value_and_grad(loss, argnums=(0, 1, 2), has_aux=True)(*operands)

    held = jax.jit(run)(*(leaf for leaf, _ in given))
    with jax.set_mesh(mesh):
        got = jax.jit(run)(*(jax.device_put(leaf, NamedSharding(mesh, spec)) for leaf, spec in given))
    assert spec_of(got[0][1]) == heads
    for mine, theirs in zip(jax.tree.leaves(got), jax.tree.leaves(held), strict=True):
        assert_rows_near(np.asarray(mine).reshape(-1, 8 if mine.ndim else 1),
                         np.asarray(theirs).reshape(-1, 8 if mine.ndim else 1), "a split norm", scaled=1e-5)


@pytest.mark.mesh(devices=4)
def test_an_inferred_result_lies_on_its_split_operands_mesh_and_takes_a_shared_sum_once():
    """`inferred_like` with no mesh set reads the mesh of its split operand, not of what it is laid like (row
    18822), and one operand not yet summed, given twice, is summed by one exchange (rows 18980, 18981)."""
    first, second = (Mesh(np.asarray(jax.devices()[at:at + 2]), (name,), axis_types=(AxisType.Explicit,))
                     for at, name in ((0, "fsdp"), (2, "data")))
    value = jax.device_put(jnp.arange(8.0).reshape(2, 4), NamedSharding(second, P("data")))
    out = inferred_like(lambda x: x + 1, jax.device_put(jnp.zeros((2, 4)), NamedSharding(first, P())))(value)
    assert isinstance(out.sharding, NamedSharding) and out.sharding.mesh == second
    np.testing.assert_array_equal(np.asarray(out), np.asarray(value) + 1)
    terms = jax.device_put(jnp.asarray([[1.0, 2.0], [3.0, 4.0]]), NamedSharding(first, P("fsdp")))

    def twice(terms):
        partial = jax.shard_map(lambda held: held[0], mesh=first, in_specs=P("fsdp"),
                                out_specs=P(None, unreduced={"fsdp"}), check_vma=False)(terms)
        return inferred_like(lambda one, other: one + other, P(None))(partial, partial)

    with jax.set_mesh(first):
        compiled = jax.jit(twice).lower(terms).compile()
        np.testing.assert_array_equal(np.asarray(compiled(terms)), [8.0, 12.0])
    assert sum(instruction.op == "all-reduce" for instruction in hlo_instructions(compiled).values()) == 1


@pytest.mark.mesh(devices=4)
def test_a_slice_of_split_positions_gathers_them_only_where_it_does_not_divide():
    """A slice of positions split over two devices whose length they divide stays split and gathers nothing
    (row 19014), beside an axis its values are reduced over too, and one whose length they do not is whole."""
    mesh = explicit(fsdp=2, sequence=2)
    tokens = np.arange(16, dtype=np.int32).reshape(2, 8)
    for values, spec in ((tokens, P("fsdp", "sequence")), (_drawn(1, 2, 8, 4), P(None, "sequence", None,
                                                                                 reduced={"fsdp"}))):
        for start, stop in ((0, 4), (1, 5), (0, 3)):
            with jax.set_mesh(mesh):
                split = jax.device_put(values, NamedSharding(mesh, spec))
                compiled = jax.jit(lambda held,
                                   ends=(start, stop): slice_sequence(held, *ends)).lower(split).compile()
                got = compiled(split)
            np.testing.assert_array_equal(np.asarray(got), np.asarray(values)[:, start:stop])
            divides = (stop - start) % 2 == 0
            assert (spec_of(got) == spec) is divides, (start, stop)
            assert not divides or not any(held.op == "all-gather"
                                          for held in hlo_instructions(compiled).values())
    with jax.set_mesh(mesh):
        inputs = ModelInputs(tokens=jax.device_put(tokens, NamedSharding(mesh, P("fsdp", "sequence"))))
        got = jax.jit(lambda inputs: inputs.slice_tokens(stop=4))(inputs).tokens
    assert spec_of(got) == P("fsdp", "sequence")
    np.testing.assert_array_equal(np.asarray(got), tokens[:, :4])


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_a_row_of_a_bank_split_by_stage_is_read_alone_bit_for_bit(dtype):
    """One row of a bank split over stages (`leading_row`) reaches every device by moving that row, a
    negative zero's sign with it, by one program whatever row is read, in a compiled step as well (row
    19015)."""
    mesh, bank = explicit(stage=2, fsdp=2), _drawn(1, 8, 2, 4, dtype=dtype).at[5, 0, 0].set(-0.0)
    split = jax.device_put(bank, NamedSharding(mesh, P("stage", "fsdp", None)))
    with jax.set_mesh(mesh):
        rows = [leading_row(split, (5,))]
        with Compiles(None) as second:
            rows.append(leading_row(split, (2,)))
        compiled = jax.jit(lambda bank: leading_row(bank, (5,))).lower(split).compile()
        rows.append(compiled(split))
    assert second.count == 0, second.programs
    for row, at in zip(rows, (5, 2, 5), strict=True):
        assert spec_of(row) == P("fsdp", None)
        assert np.asarray(row).tobytes() == np.asarray(bank[at]).tobytes()
    moved = [held.dims for held in hlo_instructions(compiled).values()
             if held.op in ("all-reduce", "all-gather", "collective-permute")]
    assert moved and all(8 not in (dims or ()) for dims in moved), moved


def _batched_dg_step(mod, k_, x_):
    """Scalar loss and output of a batched `DenseGeneral` for VJP compile checks."""
    out = jnp.asarray(mod.apply({"params": {"kernel": k_}}, x_))
    return jnp.sum(out.astype(jnp.float32)), out


@pytest.mark.mesh(devices=4)
def test_offmesh_packed_conv_and_sharded_batched_dense_general():
    """Verify off-mesh Explicit packed `causal_conv1d` and Explicit/Auto/mixed/biased batched
    `DenseGeneral(axis=-1, batch_dims=(0,))` compile, match unsharded VJP, and keep zero all-gathers."""
    _assert_explicit_offmesh_packed_causal_conv1d()
    _assert_explicit_batched_dense_general()


def _assert_explicit_offmesh_packed_causal_conv1d():
    """Public `causal_conv1d(x, taps, segments=...)` on committed Explicit row-sharded operands outside
    `jax.set_mesh` resolves and enters the operand mesh around planning and mapping (zero `RecursionError`),
    with CPU forward+backward parity and `sm90` compiled Rime launches on 1-GPU and 2-GPU Explicit meshes."""
    from dew.nn.kernels.lowered import reached_operations, rime_launch

    row_spec = PartitionSpec("data", None, None)
    seg_spec = PartitionSpec("data", None)
    repl_spec = PartitionSpec()

    def conv_step(x_, w_, seg_):
        out = causal_conv1d(x_, w_, segments=seg_)
        return jnp.sum(out.astype(jnp.float32)), out

    # CPU value + gradient parity without an ambient `jax.set_mesh` (2-device Explicit row mesh).
    rng = np.random.default_rng(21115)
    x_cpu = jnp.asarray(rng.standard_normal((2, 16, 32)), jnp.float32)
    w_cpu = jnp.asarray(rng.standard_normal((32, 1, 4)), jnp.float32)
    seg_cpu = jnp.asarray([[0] * 8 + [1] * 8, [0] * 6 + [1] * 10], jnp.int32)
    (_, want_out), want_grads = jax.value_and_grad(conv_step, argnums=(0, 1), has_aux=True)(
        x_cpu, w_cpu, seg_cpu)
    cpu_mesh = Mesh(np.asarray(jax.devices()[:2]), ("data",), axis_types=(AxisType.Explicit,))
    x_sh = jax.device_put(x_cpu, NamedSharding(cpu_mesh, row_spec))
    w_sh = jax.device_put(w_cpu, NamedSharding(cpu_mesh, repl_spec))
    seg_sh = jax.device_put(seg_cpu, NamedSharding(cpu_mesh, seg_spec))
    (_, got_out), got_grads = jax.jit(
        lambda a, b, s: jax.value_and_grad(conv_step, argnums=(0, 1), has_aux=True)(a, b, s)
    )(x_sh, w_sh, seg_sh)
    assert got_out.sharding.spec == row_spec and got_grads[0].sharding.spec == row_spec
    assert_rows_near(got_out.reshape(-1, 32), want_out.reshape(-1, 32), "offmesh_conv_out", scaled=1e-5)
    assert_rows_near(got_grads[0].reshape(-1, 32), want_grads[0].reshape(-1, 32), "offmesh_conv_dx",
                     scaled=1e-5)
    assert_rows_near(got_grads[1].reshape(32, 4), want_grads[1].reshape(32, 4), "offmesh_conv_dw",
                     scaled=1e-5)

    # Compile-only sm90 1-GPU and 2-GPU packed forward + backward without ambient `jax.set_mesh`.
    for count in (1, 2):
        mesh_g = Mesh(np.asarray(generation.compile_only_gpus("sm90", count=count)), ("data",),
                      axis_types=(AxisType.Explicit,))
        x_g = jax.ShapeDtypeStruct((4, 64, 64), jnp.bfloat16, sharding=NamedSharding(mesh_g, row_spec))
        w_g = jax.ShapeDtypeStruct((64, 1, 4), jnp.bfloat16, sharding=NamedSharding(mesh_g, repl_spec))
        s_g = jax.ShapeDtypeStruct((4, 64), jnp.int32, sharding=NamedSharding(mesh_g, seg_spec))
        with generation.assumed("sm90"), generation.chosen(short_conv="rime"):
            low = jax.jit(
                lambda a, b, s: jax.value_and_grad(conv_step, argnums=(0, 1), has_aux=True)(a, b, s)
            ).lower(x_g, w_g, s_g)
            launches = set(reached_operations(low, rime_launch))
            assert {"rime.depthwise_conv1d_fwd", "rime.depthwise_conv1d_bwd"} <= launches, (count, launches)
            comp = low.compile()
            (mod,) = hlo.compiled_modules(comp)
            assert hlo.scheduled(mod)
            assert not any(op.opcode.startswith("all-gather") for op in hlo.instructions(mod)), count
            (_, out_sh), (dx_sh, _) = comp.output_shardings
            assert out_sh.spec == row_spec and dx_sh.spec == row_spec, (count, out_sh, dx_sh)

def _batched_vjp_compile_check(step_fn, k_s, x_s, want_ops: set[str]):
    """Lower and compile `jax.value_and_grad(step_fn)` on `sm90`, verifying Rime launches and zero gathers."""
    from dew.nn.kernels.lowered import reached_operations, rime_launch

    low = jax.jit(
        lambda k_, x_: jax.value_and_grad(step_fn, argnums=(0, 1), has_aux=True)(k_, x_)
    ).lower(k_s, x_s)
    launches = set(reached_operations(low, rime_launch))
    assert want_ops <= launches, (want_ops, launches)
    comp = low.compile()
    (mod,) = hlo.compiled_modules(comp)
    assert hlo.scheduled(mod)
    assert not any(op.opcode.startswith("all-gather") for op in hlo.instructions(mod))
    return comp

def _assert_explicit_batched_dense_general():
    """Public `DenseGeneral(axis=-1, batch_dims=(0,), features=(64,))` with bf16 inputs and weights split on
    the same Explicit leading group axis runs per shard on Rime (size-1, 2-GPU grouped, and 4-GPU dense, both
    in-mesh and off-mesh), while genuinely unsupported splits route through the selector (raising
    `KernelRefused` under forced `grouped_matmul='rime'` instead of silently overriding to XLA)."""
    from dew.mesh import spec_partitions
    from dew.nn.dense import DenseGeneral

    layer = DenseGeneral(features=(64,), axis=-1, batch_dims=(0,), use_bias=False, dtype=jnp.bfloat16,
                         param_dtype=jnp.bfloat16)
    col_layer = DenseGeneral(features=(128,), axis=-1, batch_dims=(0,), use_bias=False, dtype=jnp.bfloat16,
                             param_dtype=jnp.bfloat16)
    grp_spec = PartitionSpec("data", None, None)

    step = functools.partial(_batched_dg_step, layer)
    col_step = functools.partial(_batched_dg_step, col_layer)

    # CPU value + gradient parity on size-1 Explicit mesh.
    rng = np.random.default_rng(21117)
    x_cpu = jnp.asarray(rng.standard_normal((4, 16, 64)) * 0.25, jnp.bfloat16)
    k_cpu = jnp.asarray(rng.standard_normal((4, 64, 64)) * 0.25, jnp.bfloat16)
    (_, want_o), want_g = jax.value_and_grad(step, argnums=(0, 1), has_aux=True)(k_cpu, x_cpu)
    cpu_mesh = Mesh(np.asarray(jax.devices()[:1]), ("data",), axis_types=(AxisType.Explicit,))
    with jax.set_mesh(cpu_mesh):
        (_, got_o), got_g = jax.jit(
            lambda k_, x_: jax.value_and_grad(step, argnums=(0, 1), has_aux=True)(k_, x_)
        )(jax.device_put(k_cpu, NamedSharding(cpu_mesh, grp_spec)),
          jax.device_put(x_cpu, NamedSharding(cpu_mesh, grp_spec)))
    assert got_o.sharding.spec == grp_spec and got_g[0].sharding.spec == grp_spec
    assert_rows_near(got_o.reshape(-1, 64), want_o.reshape(-1, 64), "batched_dg_out", scaled=1e-2)
    assert_rows_near(got_g[0].reshape(-1, 64), want_g[0].reshape(-1, 64), "batched_dg_dk", scaled=2e-2)
    assert_rows_near(got_g[1].reshape(-1, 64), want_g[1].reshape(-1, 64), "batched_dg_dx", scaled=2e-2)

    # Compile-only sm90: size-1 (4 groups), 2-GPU (2 groups), and 4-GPU (1 group -> dense gemm).
    for count, want_op, ambient in ((1, "rime.grouped_gmm", True), (1, "rime.grouped_gmm", False),
                                    (2, "rime.grouped_gmm", True), (4, "rime.gemm", True)):
        mesh_g = Mesh(np.asarray(generation.compile_only_gpus("sm90", count=count)), ("data",),
                      axis_types=(AxisType.Explicit,))
        x_g = jax.ShapeDtypeStruct((4, 64, 64), jnp.bfloat16, sharding=NamedSharding(mesh_g, grp_spec))
        k_g = jax.ShapeDtypeStruct((4, 64, 64), jnp.bfloat16, sharding=NamedSharding(mesh_g, grp_spec))
        ctx = jax.set_mesh(mesh_g) if ambient else contextlib.nullcontext()
        with ctx, generation.assumed("sm90"), generation.chosen(grouped_matmul="rime"), (
                jax.default_matmul_precision("default")):
            comp = _batched_vjp_compile_check(step, k_g, x_g, {want_op, "rime.grouped_tgmm"})
            (_, out_sh), (dk_sh, dx_sh) = comp.output_shardings
            assert out_sh.spec == grp_spec and dk_sh.spec == grp_spec and dx_sh.spec == grp_spec

    # RHS output-column split (`P(None, None, 'tensor')`, 128 -> 64/shard) runs natively on Rime.
    mesh_tp = Mesh(np.asarray(generation.compile_only_gpus("sm90", count=2)), ("tensor",),
                   axis_types=(AxisType.Explicit,))
    col_spec = PartitionSpec(None, None, "tensor")
    x_tp = jax.ShapeDtypeStruct((4, 64, 64), jnp.bfloat16, sharding=NamedSharding(mesh_tp, PartitionSpec()))
    k_tp = jax.ShapeDtypeStruct((4, 64, 128), jnp.bfloat16, sharding=NamedSharding(mesh_tp, col_spec))
    with (jax.set_mesh(mesh_tp), generation.assumed("sm90"), generation.chosen(grouped_matmul="rime"),
          jax.default_matmul_precision("default")):
        col_comp = _batched_vjp_compile_check(col_step, k_tp, x_tp, {"rime.grouped_gmm", "rime.grouped_tgmm"})
        (_, col_out_sh), (col_dk_sh, col_dx_sh) = col_comp.output_shardings
        assert col_out_sh.spec == col_spec and col_dk_sh.spec == col_spec
        assert spec_partitions(col_dx_sh.spec, 3) == (None, None, None), col_dx_sh

    _assert_explicit_batched_dense_general_edge_cases(step, col_step, grp_spec, mesh_tp)

def _assert_explicit_batched_dense_general_edge_cases(step, col_step, grp_spec, mesh_tp):
    """Mixed Explicit+Auto meshes (replicated and Auto-column-placed via `Layout`), `reduced` metadata, and
    populated BF16 `unreduced` cancellation stay admitted on Rime (resolving `unreduced` partials before the
    narrow BF16 store), while genuinely non-local contracted splits route through the selector."""
    from dew.mesh import spec_partitions
    from dew.nn.dense import DenseGeneral
    from dew.nn.kernels import selection
    from dew.nn.kernels.lowered import reached_operations, rime_launch

    mesh_mix = Mesh(np.asarray(generation.compile_only_gpus("sm90", count=2)).reshape(1, 2),
                    ("auto1", "data"), axis_types=(AxisType.Auto, AxisType.Explicit))
    mesh_mix2 = Mesh(np.asarray(generation.compile_only_gpus("sm90", count=4)).reshape(2, 2),
                     ("data", "tensor"), axis_types=(AxisType.Explicit, AxisType.Auto))
    mesh_dt = Mesh(np.asarray(generation.compile_only_gpus("sm90", count=4)).reshape(2, 2),
                   ("data", "tensor"), axis_types=(AxisType.Explicit, AxisType.Explicit))
    red_spec = PartitionSpec("data", None, None, reduced={"tensor"})
    unred_spec = PartitionSpec("data", None, None, unreduced={"tensor"})
    for mesh_c, x_sp in ((mesh_mix, grp_spec), (mesh_dt, red_spec), (mesh_dt, unred_spec)):
        x_c = jax.ShapeDtypeStruct((4, 64, 64), jnp.bfloat16, sharding=NamedSharding(mesh_c, x_sp))
        k_c = jax.ShapeDtypeStruct((4, 64, 64), jnp.bfloat16, sharding=NamedSharding(mesh_c, grp_spec))
        with (jax.set_mesh(mesh_c), generation.assumed("sm90"), generation.chosen(grouped_matmul="rime"),
              jax.default_matmul_precision("default")):
            low_c = jax.jit(lambda k_, x_: step(k_, x_)[1]).lower(k_c, x_c)
            assert "rime.grouped_gmm" in set(reached_operations(low_c, rime_launch))
            assert low_c.compile().output_shardings.spec == grp_spec

    # Mixed 2x2 (Explicit 'data', Auto 'tensor') with Auto Layout placing rhs columns on 'tensor'.
    k_mc = jax.ShapeDtypeStruct((4, 64, 128), jnp.bfloat16,
                                sharding=NamedSharding(mesh_mix2, PartitionSpec("data", None, "tensor")))
    x_mc = jax.ShapeDtypeStruct((4, 64, 64), jnp.bfloat16, sharding=NamedSharding(mesh_mix2, grp_spec))
    with (jax.set_mesh(mesh_mix2), nn.logical_axis_rules(DEFAULT_RULES), placing(Layout(min_shard=1)),
          boxed({("params", "kernel"): (None, None, "mlp")}), generation.assumed("sm90"),
          generation.chosen(grouped_matmul="rime"), jax.default_matmul_precision("default")):
        _batched_vjp_compile_check(col_step, k_mc, x_mc, {"rime.grouped_gmm", "rime.grouped_tgmm"})

    # Populated BF16 `unreduced={'tensor'}` cancellation witness on 2 CPU devices under forced Rime
    # (interpreted): partials `[1, 2^-8, 0..]` and `[-1, 0, 0..]` must sum before the BF16 store (`-> 2^-8`).
    mesh_u = Mesh(np.asarray(jax.devices()[:2]).reshape(1, 2), ("data", "tensor"),
                  axis_types=(AxisType.Explicit, AxisType.Explicit))
    u_layer = DenseGeneral(features=(64,), axis=-1, batch_dims=(0,), use_bias=False, dtype=jnp.bfloat16,
                           param_dtype=jnp.bfloat16)
    p0 = jnp.zeros((2, 64, 64), jnp.bfloat16).at[:, :, 0].set(jnp.bfloat16(1.0)).at[:, :, 1].set(
        jnp.bfloat16(2.0**-8))
    p1 = jnp.zeros((2, 64, 64), jnp.bfloat16).at[:, :, 0].set(jnp.bfloat16(-1.0))
    partials = jnp.stack([p0, p1], axis=0)
    k_u = jnp.zeros((2, 64, 64), jnp.bfloat16).at[:, :2, :].set(jnp.bfloat16(1.0))
    p_spec = PartitionSpec("tensor", "data", None, None)

    def run_unreduced(parts_, k_):
        x_u = jax.shard_map(
            lambda t: t[0], in_specs=p_spec, out_specs=unred_spec, axis_names={"tensor", "data"},
            check_vma=False,
        )(parts_)
        return u_layer.apply({"params": {"kernel": k_}}, x_u)

    with (jax.set_mesh(mesh_u), generation.assumed("sm90"),
          generation.chosen(grouped_matmul="rime"), jax.default_matmul_precision("default")):
        got_u = jax.jit(run_unreduced)(
            jax.device_put(partials, NamedSharding(mesh_u, p_spec)),
            jax.device_put(k_u, NamedSharding(mesh_u, grp_spec)),
        )
    assert got_u.sharding.spec == grp_spec
    want_u = jnp.full((2, 64, 64), jnp.bfloat16(2.0**-8), jnp.bfloat16)
    np.testing.assert_array_equal(np.asarray(got_u), np.asarray(want_u))

    # Genuinely non-local contracted-dimension split routes through the selector: forced Rime raises
    # `KernelRefused`, while default falls back cleanly to XLA.
    x_con = jax.ShapeDtypeStruct((4, 64, 64), jnp.bfloat16,
                                 sharding=NamedSharding(mesh_tp, PartitionSpec(None, None, "tensor")))
    k_con = jax.ShapeDtypeStruct((4, 64, 64), jnp.bfloat16,
                                 sharding=NamedSharding(mesh_tp, PartitionSpec(None, "tensor", None)))
    with (jax.set_mesh(mesh_tp), generation.assumed("sm90"), generation.chosen(grouped_matmul="rime"),
          pytest.raises(selection.KernelRefused)):
        jax.jit(lambda k_, x_: step(k_, x_)[1]).lower(k_con, x_con)
    with jax.set_mesh(mesh_tp), generation.assumed("sm90"):
        xla_comp = jax.jit(lambda k_, x_: step(k_, x_)[1]).lower(k_con, x_con).compile()
        assert spec_partitions(xla_comp.output_shardings.spec, 3) == (None, None, None)

    _assert_batched_dense_general_gradients_auto_and_bias()

def _assert_batched_dense_general_gradients_auto_and_bias():
    """Follow-up contracts for batched `DenseGeneral(axis=-1, batch_dims=(0,))`:
    (1) column-parallel and free-row-parallel BF16 maps accumulate cross-shard `dX`/`dW` partials in FP32
    before rounding once (`widened_whole`: exact `2^-8` under cancellation, never `0`);
    (2) pure Auto `MeshSpec(tensor=2)` with `P('tensor', None, None)` leading group split runs native Rime
    under forced `grouped_matmul='rime'`;
    (3) default-biased BF16 `DenseGeneral` with FP32 params routes through `_grouped_product` + fused bias
    epilogue preserving single rounding (`2^-8` vs `0`) and native Rime launches."""
    from dew.nn.dense import DenseGeneral
    from dew.training import MeshSpec

    # 1. Column-parallel BF16 `dX` and free-row-parallel BF16 `dW` cancellation (`2^-8` vs `0`).
    mesh_tp = Mesh(np.asarray(jax.devices()[:2]), ("tensor",), axis_types=(AxisType.Explicit,))
    col_dg = DenseGeneral(features=(128,), axis=-1, batch_dims=(0,), use_bias=False, dtype=jnp.bfloat16,
                          param_dtype=jnp.bfloat16)
    x_c = jnp.zeros((2, 8, 64), jnp.bfloat16)
    k_c = jnp.zeros((2, 64, 128), jnp.bfloat16).at[:, 0, 0].set(jnp.bfloat16(1.0)).at[:, 0, 1].set(
        jnp.bfloat16(1.0)).at[:, 0, 64].set(jnp.bfloat16(1.0))
    ct_c = jnp.zeros((2, 8, 128), jnp.bfloat16).at[:, :, 0].set(jnp.bfloat16(1.0)).at[:, :, 1].set(
        jnp.bfloat16(2.0**-8)).at[:, :, 64].set(jnp.bfloat16(-1.0))
    with (jax.set_mesh(mesh_tp), generation.assumed("sm90"),
          generation.chosen(grouped_matmul="rime"), jax.default_matmul_precision("default")):
        dx_c, _ = jax.jit(lambda x_, k_, ct_: jax.vjp(
            lambda a, w: col_dg.apply({"params": {"kernel": w}}, a), x_, k_
        )[1](ct_))(
            jax.device_put(x_c, NamedSharding(mesh_tp, PartitionSpec())),
            jax.device_put(k_c, NamedSharding(mesh_tp, PartitionSpec(None, None, "tensor"))),
            jax.device_put(ct_c, NamedSharding(mesh_tp, PartitionSpec(None, None, "tensor"))),
        )
    assert float(dx_c[0, 0, 0]) == float(jnp.bfloat16(2.0**-8)), dx_c[0, 0, 0]

    row_dg = DenseGeneral(features=(64,), axis=-1, batch_dims=(0,), use_bias=False, dtype=jnp.bfloat16,
                          param_dtype=jnp.bfloat16)
    x_r = jnp.zeros((2, 8, 64), jnp.bfloat16).at[:, 0, 0].set(jnp.bfloat16(1.0)).at[:, 1, 0].set(
        jnp.bfloat16(1.0)).at[:, 4, 0].set(jnp.bfloat16(1.0))
    k_r = jnp.zeros((2, 64, 64), jnp.bfloat16)
    ct_r = jnp.zeros((2, 8, 64), jnp.bfloat16).at[:, 0, 0].set(jnp.bfloat16(1.0)).at[:, 1, 0].set(
        jnp.bfloat16(2.0**-8)).at[:, 4, 0].set(jnp.bfloat16(-1.0))
    with (jax.set_mesh(mesh_tp), generation.assumed("sm90"),
          generation.chosen(grouped_matmul="rime"), jax.default_matmul_precision("default")):
        _, dk_r = jax.jit(lambda x_, k_, ct_: jax.vjp(
            lambda a, w: row_dg.apply({"params": {"kernel": w}}, a), x_, k_
        )[1](ct_))(
            jax.device_put(x_r, NamedSharding(mesh_tp, PartitionSpec(None, "tensor", None))),
            jax.device_put(k_r, NamedSharding(mesh_tp, PartitionSpec())),
            jax.device_put(ct_r, NamedSharding(mesh_tp, PartitionSpec(None, "tensor", None))),
        )
    assert float(dk_r[0, 0, 0]) == float(jnp.bfloat16(2.0**-8)), dk_r[0, 0, 0]

    # 2. Pure Auto `MeshSpec(tensor=2)` with `P('tensor', None, None)` leading group split runs Rime.
    auto_gpu = MeshSpec(tensor=2).build(generation.compile_only_gpus("sm90", count=2))
    auto_dg = DenseGeneral(features=(64,), axis=-1, batch_dims=(0,), use_bias=False, dtype=jnp.bfloat16,
                           param_dtype=jnp.bfloat16, kernel_axes=("mlp", None, None))
    k_ag = jax.ShapeDtypeStruct((4, 64, 64), jnp.bfloat16,
                                sharding=NamedSharding(auto_gpu, PartitionSpec("tensor", None, None)))
    x_ag = jax.ShapeDtypeStruct((4, 64, 64), jnp.bfloat16,
                                sharding=NamedSharding(auto_gpu, PartitionSpec("tensor", None, None)))
    with (jax.set_mesh(auto_gpu), nn.logical_axis_rules(DEFAULT_RULES), placing(Layout(min_shard=1)),
          boxed({("params", "kernel"): ("mlp", None, None)}), generation.assumed("sm90"),
          generation.chosen(grouped_matmul="rime"), jax.default_matmul_precision("default")):
        _batched_vjp_compile_check(functools.partial(_batched_dg_step, auto_dg), k_ag, x_ag,
                                   {"rime.grouped_gmm", "rime.grouped_tgmm"})

    # Pure Auto concrete operand placement without `Layout` or `boxed` (both inside and outside `set_mesh`).
    auto_cpu = MeshSpec(tensor=2).build(jax.devices()[:2])
    auto_plain = DenseGeneral(features=(64,), axis=-1, batch_dims=(0,), use_bias=False, dtype=jnp.bfloat16,
                              param_dtype=jnp.bfloat16)
    rng_a = np.random.default_rng(73)
    x_a = jnp.asarray(rng_a.standard_normal((4, 8, 64)) * 0.25, jnp.bfloat16)
    k_a = jnp.asarray(rng_a.standard_normal((4, 64, 64)) * 0.25, jnp.bfloat16)
    want_a = jnp.asarray(auto_plain.apply({"params": {"kernel": k_a}}, x_a))
    x_ash = jax.device_put(x_a, NamedSharding(auto_cpu, PartitionSpec("tensor", None, None)))
    k_ash = jax.device_put(k_a, NamedSharding(auto_cpu, PartitionSpec("tensor", None, None)))
    for ctx_a in (contextlib.nullcontext(), jax.set_mesh(auto_cpu)):
        with ctx_a, generation.assumed("sm90"), generation.chosen(grouped_matmul="rime"):
            got_a = jnp.asarray(auto_plain.apply({"params": {"kernel": k_ash}}, x_ash))
        assert_rows_near(got_a.reshape(-1, 64), want_a.reshape(-1, 64), "auto_concrete_grouped", scaled=1e-2)
    # Closed-over concrete Auto weight inside `jax.jit` with no ambient mesh uses abstract mesh safely.
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="rime"):
        got_closed = jnp.asarray(
            jax.jit(lambda a_: auto_plain.apply({"params": {"kernel": k_ash}}, a_))(x_ash))
    assert_rows_near(got_closed.reshape(-1, 64), want_a.reshape(-1, 64), "auto_closed_jit", scaled=1e-2)

    _assert_batched_dense_general_2d_splits(auto_plain, x_a, k_a, want_a)
    _assert_batched_dense_general_biased_2d_splits(x_a, k_a)
    _assert_batched_dense_general_bias_and_recipe()

def _assert_batched_dense_general_biased_2d_splits(x_a, k_a):
    """Biased BF16 `DenseGeneral` with FP32 bias on dual-jit mixed `Explicit data x Auto tensor` keeps
    exact output shape `[B, M, N]` (for both `B=4` and `B=1`), single rounding, exact forward/bias VJP
    parity, native `__rime$kernel`, and zero `all-gather`s on both spare and split Auto arms."""
    from dew.mesh import spec_partitions
    from dew.nn.dense import DenseGeneral

    bias_dg = DenseGeneral(features=(64,), axis=-1, batch_dims=(0,), dtype=jnp.bfloat16)
    want_dt = PartitionSpec(None, "data", "tensor")
    grp_spec = PartitionSpec("data", None, None)

    def run_b(kw, bw, xw, gw):
        o_, p_ = jax.vjp(lambda k_, b_, a_: bias_dg.apply({"params": {"kernel": k_, "bias": b_}}, a_),
                         kw, bw, xw)
        return o_, p_(gw)

    gpu_mix = Mesh(np.asarray(generation.compile_only_gpus("sm103", count=4)).reshape(2, 2),
                   ("data", "tensor"), axis_types=(AxisType.Explicit, AxisType.Auto))
    for tag, x_sp, k_sp, b_sp, out_sp in (
        ("bias_spare", grp_spec, grp_spec, PartitionSpec("data", None), grp_spec),
        ("bias_split", PartitionSpec(None, "data", None), PartitionSpec(None, None, "tensor"),
         PartitionSpec(None, "tensor"), want_dt),
    ):
        x_g = jax.ShapeDtypeStruct((4, 64, 64), jnp.bfloat16, sharding=NamedSharding(gpu_mix, x_sp))
        k_g = jax.ShapeDtypeStruct((4, 64, 64), jnp.float32, sharding=NamedSharding(gpu_mix, k_sp))
        b_g = jax.ShapeDtypeStruct((4, 64), jnp.float32, sharding=NamedSharding(gpu_mix, b_sp))
        ct_g = jax.ShapeDtypeStruct((4, 64, 64), jnp.bfloat16, sharding=NamedSharding(gpu_mix, out_sp))
        with (jax.set_mesh(gpu_mix), generation.assumed("sm103"), generation.chosen(grouped_matmul="rime"),
              jax.default_matmul_precision("default")):
            comp_b = jax.jit(run_b).lower(k_g, b_g, x_g, ct_g).compile()
            (mod_b,) = hlo.compiled_modules(comp_b)
            insts_b = list(hlo.instructions(mod_b))
            assert not any(op.opcode == "all-gather" for op in insts_b), (tag, mod_b)
            assert any(op.custom_call_target == "__rime$kernel" for op in insts_b), (tag, mod_b)
            out_sh, (dk_sh, db_sh, dx_sh) = comp_b.output_shardings
            assert spec_partitions(out_sh.spec, 3) == spec_partitions(out_sp, 3), (tag, out_sh)
            assert spec_partitions(dk_sh.spec, 3) == spec_partitions(k_sp, 3), (tag, dk_sh)
            assert spec_partitions(db_sh.spec, 2) == spec_partitions(b_sp, 2), (tag, db_sh)
            assert spec_partitions(dx_sh.spec, 3) == spec_partitions(x_sp, 3), (tag, dx_sh)

    dt_mix = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("data", "tensor"),
                  axis_types=(AxisType.Explicit, AxisType.Auto))
    rng_b = np.random.default_rng(75)
    for b_sz, x_sp, k_sp, b_sp, out_sp in (
        (4, grp_spec, grp_spec, PartitionSpec("data", None), grp_spec),
        (4, PartitionSpec(None, "data", None), PartitionSpec(None, None, "tensor"),
         PartitionSpec(None, "tensor"), want_dt),
        (1, PartitionSpec(None, "data", None), PartitionSpec(None, None, "tensor"),
         PartitionSpec(None, "tensor"), want_dt),
    ):
        x_cur = x_a[:b_sz]
        k_cur = k_a[:b_sz].astype(jnp.float32)
        b_cur = jnp.asarray(rng_b.standard_normal((b_sz, 64)) * 0.25, jnp.float32)
        ct_cur = jnp.asarray(rng_b.standard_normal(x_cur.shape) * 0.25, jnp.bfloat16)
        want_o, want_g = run_b(k_cur, b_cur, x_cur, ct_cur)
        with jax.set_mesh(dt_mix), generation.assumed("sm103"), generation.chosen(grouped_matmul="rime"):
            got_o, got_g = jax.jit(run_b)(
                jax.device_put(k_cur, NamedSharding(dt_mix, k_sp)),
                jax.device_put(b_cur, NamedSharding(dt_mix, b_sp)),
                jax.device_put(x_cur, NamedSharding(dt_mix, x_sp)),
                jax.device_put(ct_cur, NamedSharding(dt_mix, out_sp)),
            )
        assert got_o.shape == x_cur.shape, (b_sz, got_o.shape)
        assert_rows_near(np.asarray(got_o).reshape(-1, 64), np.asarray(want_o).reshape(-1, 64),
                         f"bias_2d_b{b_sz}_out", scaled=1e-2)
        for idx_g, (gg, wg) in enumerate(zip(got_g, want_g, strict=True)):
            assert_rows_near(np.asarray(gg).reshape(-1, 64), np.asarray(wg).reshape(-1, 64),
                             f"bias_2d_b{b_sz}_g{idx_g}", scaled=2e-2)

def _assert_batched_dense_general_2d_splits(auto_plain, x_a, k_a, want_a):
    """Independent 2D free-row (`data`) + column (`tensor`) and true-spare Auto splits:
    (1) dual-jit-arg mixed `Explicit data x Auto tensor` (no Layout) preserves BOTH true spare Auto
        `P(data,None,None)` and true column-split Auto `P(None,data,None) x P(None,None,tensor)` with
        compiled `sm103` native `__rime$kernel` at exact per-shard shapes and zero `all-gather`s;
    (2) pure Auto `data x tensor` (`jit` closed/dynamic and eager) preserves both splits with native
        `__rime$kernel` and zero `all-gather`s."""
    from dew.mesh import spec_partitions

    want_dt = PartitionSpec(None, "data", "tensor")
    grp_spec = PartitionSpec("data", None, None)

    def same_spec(got, want) -> bool:
        return spec_partitions(got.spec, 3) == spec_partitions(want, 3)

    def check_compiled_native(comp, want_spec, want_shape: tuple[int, ...], tag: str):
        (mod,) = hlo.compiled_modules(comp)
        insts = list(hlo.instructions(mod))
        assert not any(op.opcode == "all-gather" for op in insts), (tag, mod)
        rime_shapes = {
            tuple(op.proto.shape.dimensions) for op in insts
            if op.custom_call_target == "__rime$kernel" and not op.proto.shape.tuple_shapes
        }
        assert want_shape in rime_shapes, (tag, rime_shapes)
        assert same_spec(comp.output_shardings, want_spec), (tag, comp.output_shardings)

    # Compiled sm103 HLO: mixed Explicit `data` x Auto `tensor` (both spare and split) + pure Auto 2D.
    gpu_mix = Mesh(np.asarray(generation.compile_only_gpus("sm103", count=4)).reshape(2, 2),
                   ("data", "tensor"), axis_types=(AxisType.Explicit, AxisType.Auto))
    gpu_auto = Mesh(np.asarray(generation.compile_only_gpus("sm103", count=4)).reshape(2, 2),
                    ("data", "tensor"))
    for tag, mesh_g, x_sp, k_sp, out_sp, local_sh, want_bwd in (
        ("mix_spare", gpu_mix, grp_spec, grp_spec, grp_spec, (2, 64, 64), {(2, 64, 64)}),
        ("mix_split", gpu_mix, PartitionSpec(None, "data", None), PartitionSpec(None, None, "tensor"),
         want_dt, (4, 32, 32), {(4, 32, 32), (4, 32, 64)}),
        ("auto_split", gpu_auto, PartitionSpec(None, "data", None), PartitionSpec(None, None, "tensor"),
         want_dt, (4, 32, 32), {(4, 32, 32), (4, 32, 64)}),
    ):
        x_g = jax.ShapeDtypeStruct((4, 64, 64), jnp.bfloat16, sharding=NamedSharding(mesh_g, x_sp))
        k_g = jax.ShapeDtypeStruct((4, 64, 64), jnp.bfloat16, sharding=NamedSharding(mesh_g, k_sp))
        ct_g = jax.ShapeDtypeStruct((4, 64, 64), jnp.bfloat16, sharding=NamedSharding(mesh_g, out_sp))
        with (jax.set_mesh(mesh_g), generation.assumed("sm103"), generation.chosen(grouped_matmul="rime"),
              jax.default_matmul_precision("default")):
            comp_g = jax.jit(
                lambda k_, a_: auto_plain.apply({"params": {"kernel": k_}}, a_)
            ).lower(k_g, x_g).compile()
            check_compiled_native(comp_g, out_sp, local_sh, tag)
            comp_vjp = jax.jit(lambda k_, a_, g_: (
                (lambda o_, p_: (o_, p_(g_)))(*jax.vjp(
                    lambda kw, xw: auto_plain.apply({"params": {"kernel": kw}}, xw), k_, a_))
            )).lower(k_g, x_g, ct_g).compile()
            (mod_vjp,) = hlo.compiled_modules(comp_vjp)
            vjp_insts = list(hlo.instructions(mod_vjp))
            assert not any(op.opcode == "all-gather" for op in vjp_insts), (tag, mod_vjp)
            vjp_rime = [
                tuple(op.proto.shape.dimensions) for op in vjp_insts
                if op.custom_call_target == "__rime$kernel" and not op.proto.shape.tuple_shapes
            ]
            assert len(vjp_rime) >= 3 and want_bwd <= set(vjp_rime), (tag, vjp_rime)
            out_sh, (dk_sh, dx_sh) = comp_vjp.output_shardings
            assert same_spec(out_sh, out_sp) and same_spec(dk_sh, k_sp) and same_spec(dx_sh, x_sp), (
                tag, out_sh, dk_sh, dx_sh)

    # CPU forward+VJP numerical parity + zero-gather check (pure Auto + mixed dynamic spare & split).
    rng_ct = np.random.default_rng(74)
    ct_a = jnp.asarray(rng_ct.standard_normal((4, 8, 64)) * 0.25, jnp.bfloat16)
    want_v_o, want_v_pull = jax.vjp(lambda kw, xw: auto_plain.apply({"params": {"kernel": kw}}, xw), k_a, x_a)
    want_v_g = want_v_pull(ct_a)
    dt_auto = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("data", "tensor"))
    x_dt = jax.device_put(x_a, NamedSharding(dt_auto, PartitionSpec(None, "data", None)))
    k_dt = jax.device_put(k_a, NamedSharding(dt_auto, PartitionSpec(None, None, "tensor")))
    with generation.assumed("sm103"), generation.chosen(grouped_matmul="rime"):
        comp_dt = jax.jit(lambda a_: auto_plain.apply({"params": {"kernel": k_dt}}, a_)).lower(x_dt).compile()
        (mod_dt,) = hlo.compiled_modules(comp_dt)
        assert not any(op.opcode == "all-gather" for op in hlo.instructions(mod_dt)), mod_dt
        assert same_spec(comp_dt.output_shardings, want_dt), comp_dt.output_shardings
        assert_rows_near(jnp.asarray(comp_dt(x_dt)).reshape(-1, 64), want_a.reshape(-1, 64),
                         "auto_2d_closed", scaled=1e-2)
        got_eager_dt = jnp.asarray(auto_plain.apply({"params": {"kernel": k_dt}}, x_dt))
        assert same_spec(got_eager_dt.sharding, want_dt), got_eager_dt.sharding
        assert_rows_near(got_eager_dt.reshape(-1, 64), want_a.reshape(-1, 64), "auto_2d_eager", scaled=1e-2)

    dt_mix = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("data", "tensor"),
                  axis_types=(AxisType.Explicit, AxisType.Auto))
    for tag, x_sp, k_sp, out_sp in (
        ("mix_spare_cpu", grp_spec, grp_spec, grp_spec),
        ("mix_split_cpu", PartitionSpec(None, "data", None), PartitionSpec(None, None, "tensor"), want_dt),
    ):
        x_dm = jax.device_put(x_a, NamedSharding(dt_mix, x_sp))
        k_dm = jax.device_put(k_a, NamedSharding(dt_mix, k_sp))
        ct_dm = jax.device_put(ct_a, NamedSharding(dt_mix, out_sp))
        with jax.set_mesh(dt_mix), generation.assumed("sm103"), generation.chosen(grouped_matmul="rime"):
            got_o, got_g = jax.jit(lambda kw, xw, gw: (
                (lambda o_, p_: (o_, p_(gw)))(*jax.vjp(
                    lambda k_, a_: auto_plain.apply({"params": {"kernel": k_}}, a_), kw, xw))
            ))(k_dm, x_dm, ct_dm)
        assert same_spec(got_o.sharding, out_sp), (tag, got_o.sharding)
        assert_rows_near(np.asarray(got_o).reshape(-1, 64), np.asarray(want_v_o).reshape(-1, 64),
                         f"{tag}_out", scaled=1e-2)
        for idx_g, (gg, wg) in enumerate(zip(got_g, want_v_g, strict=True)):
            assert_rows_near(np.asarray(gg).reshape(-1, 64), np.asarray(wg).reshape(-1, 64),
                             f"{tag}_g{idx_g}", scaled=2e-2)

def _assert_batched_dense_general_bias_and_recipe():
    """Default-biased BF16 `DenseGeneral(axis=-1, batch_dims=(0,))` with FP32 params keeps single rounding
    (`2^-8`) and native Rime launches when no recipe applies, while deferring cleanly to active MXFP8 and
    delayed-scaling NVFP4 recipes (`recipe_general` + FP32 bias sum)."""
    from dew.nn.dense import DenseGeneral
    from dew.nn.kernels.lowered import reached_operations, rime_launch
    from dew.nn.numerics import DTYPE_PRESETS, LowPrecision, Numerics, projection_role

    bias_dg = DenseGeneral(features=(64,), axis=-1, batch_dims=(0,), dtype=jnp.bfloat16)
    x_b = jnp.zeros((2, 8, 64), jnp.bfloat16).at[:, :, 0].set(jnp.bfloat16(1.0)).at[:, :, 1].set(
        jnp.bfloat16(2.0**-8))
    k_b = jnp.zeros((2, 64, 64), jnp.float32).at[:, :2, :].set(1.0)
    b_b = jnp.full((2, 64), -1.0, jnp.float32)
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="rime"):
        got_b = jnp.asarray(bias_dg.apply({"params": {"kernel": k_b, "bias": b_b}}, x_b))
    assert float(got_b[0, 0, 0]) == float(jnp.bfloat16(2.0**-8)), got_b[0, 0, 0]

    gpu_1 = Mesh(np.asarray(generation.compile_only_gpus("sm90", count=2)), ("data",),
                 axis_types=(AxisType.Explicit,))
    with (jax.set_mesh(gpu_1), generation.assumed("sm90"), generation.chosen(grouped_matmul="rime"),
          jax.default_matmul_precision("default")):
        low_b = jax.jit(lambda k_, b_, x_: jax.value_and_grad(
            lambda kw, bw, a: jnp.sum(jnp.asarray(
                bias_dg.apply({"params": {"kernel": kw, "bias": bw}}, a), jnp.float32)),
            argnums=(0, 1, 2),
        )(k_, b_, x_)).lower(
            jax.ShapeDtypeStruct((4, 64, 64), jnp.float32,
                                 sharding=NamedSharding(gpu_1, PartitionSpec("data", None, None))),
            jax.ShapeDtypeStruct((4, 64), jnp.float32,
                                 sharding=NamedSharding(gpu_1, PartitionSpec("data", None))),
            jax.ShapeDtypeStruct((4, 64, 64), jnp.bfloat16,
                                 sharding=NamedSharding(gpu_1, PartitionSpec("data", None, None))),
        )
        ops_b = set(reached_operations(low_b, rime_launch))
        assert {"rime.grouped_gmm", "rime.grouped_tgmm"} <= ops_b, ops_b
        low_b.compile()

    b300 = generation.compile_only_gpus("sm103")[0]
    rec_dg = DenseGeneral(features=(128,), axis=-1, batch_dims=(0,), dtype=jnp.bfloat16)
    x_rec = jax.ShapeDtypeStruct((4, 64, 128), jnp.bfloat16)
    rec_key = jax.random.key(0)
    for recipe, want_choice in (
        (LowPrecision(recipe="mxfp8"), generation.Choice.MXFP8),
        (LowPrecision(recipe="nvfp4", tensor_scaling="delayed"), generation.Choice.NVFP4_BLOCK),
    ):
        with (generation.assumed("sm103"), jax.default_device(b300),
              generation.run_precision(Numerics(DTYPE_PRESETS["bf16-mixed"], low_precision=recipe)),
              projection_role("mlp")):
            rec_vars = jax.tree.map(
                lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype),
                nn.unbox(jax.eval_shape(rec_dg.init, rec_key, x_rec)),
            )
            with generation.routes() as found:
                low_rec = jax.jit(lambda v_, x_: rec_dg.apply(v_, x_)).lower(rec_vars, x_rec)
            choices = {route.choice for route in found}
            assert want_choice in choices and generation.Choice.GROUPED_MATMUL not in choices, found
            low_rec.compile()
