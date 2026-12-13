"""Every parameter of every model Dew builds is placed by the axes its module declares, as the layout's rules
place them (`dew.distributed.placement.Layout.shardings`), held to the layout's typed invariants rather than
to a recorded rendering of its placement (ledger 4423): each split names only mesh axes its declared axes'
rules name, divides its dimension and claims a mesh axis once; a leaf below the layout's floor stays whole,
and one a rule can split is split; a leaf no module declares splits its largest dimension fsdp divides; a
trainer's optimizer state and EMA sit as their parameters do. A step so placed trains on par with the same
step on one device, and a pipeline's load on a mesh holds the values and the placement of its training
state's (sharded against unsharded, on the same flows)."""

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from jax.sharding import NamedSharding
from model_support import attending
from placement_cases import LAYOUT, MIN_SHARD, TRAINED, cases, declared

from dew.batch import unboxed
from dew.distributed.placement import EXPERTS, UNSPLIT_AXES, Layout
from dew.mesh import EXPERT_AXIS, FSDP_AXIS, SEQUENCE_AXIS, mesh_axes
from dew.objectives.lm import LMObjective
from dew.training import Trainer, TrainerAdvanced

RULES = Layout().axis_rules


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
    from dew.mesh import spec_axes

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
    from flax import linen as nn

    from dew.nn.sharding import boxed, boxed_axes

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


def test_a_lookup_reads_a_split_packed_banks_fields_by_the_bank_they_pack():
    """A split packed bank's fields (`NvFp4`'s, each a tree path ending in its field's attribute key) are
    read by the bank's own path (`sharding.looked_up`): an expert bank's packed fields are no lookup table,
    its declared axes the bank's experts', and no field's key is lost from its path."""
    from flax import linen as nn

    from dew.nn.kernels.formats import NvFp4
    from dew.nn.sharding import boxed, boxed_axes, looked_up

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
    from diffusion_support import source_objective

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
    from pathlib import Path

    from interop_support import extract_fixture

    from dew.mesh import TENSOR_AXIS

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
    from test_compile_ahead import fine_tune, gpus

    from dew.nn.kernels.options import shapes_of
    from dew.telemetry import hlo
    from dew.training import MeshSpec
    from dew.training.distributed import start_compiled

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
    from jax.sharding import PartitionSpec

    from dew.distributed.placement import placed_shapes
    from dew.nn.kernels.options import program_digest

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
    from dew.mesh import batch_axes
    from dew.training.distributed import ruled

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
    from dew.mesh import DEFAULT_RULES, axis_rules, bound_rules

    counted = jax.jit(lambda value: value + len(axis_rules()))
    with bound_rules(()):
        assert int(counted(0)) == 0
    with bound_rules(None):
        assert int(counted(0)) == len(DEFAULT_RULES)
