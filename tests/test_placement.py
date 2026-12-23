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


def _check_sharding_transform_specs(mesh, P, uk_max) -> None:
    """Verify sharding-transform helpers across Training, Distributed, Checkpoints, Inference, and NN
    accept Explicit `PartitionSpec`s carrying `reduced`/`unreduced` metadata and preserve it."""
    from dew.checkpoints._legacy import row_free
    from dew.checkpoints._state_trees import _planes_sharding
    from dew.decision.walking import _placing
    from dew.inference.banks import bank_sharding, row_sharding
    from dew.nn.backbones.layer_names import StoredRow
    from dew.nn.projections import _leading_whole
    from dew.training.diloco import on_groups, shared_by_groups
    from dew.training.memory import splits_parameter
    from dew.training.narrow import GATHERED_COPY, handed_in
    from dew.training.stages import _piece_sharding, _sharded

    def spec_of(sharding):
        assert isinstance(sharding, NamedSharding), type(sharding)
        return sharding.spec

    reduced_spec = P("fsdp", None, reduced={"data"})
    unreduced_spec = P("fsdp", None, unreduced={"data"}, unreduced_kind=uk_max)
    s_red = NamedSharding(mesh, reduced_spec)
    s_unred = NamedSharding(mesh, unreduced_spec)

    leaf_red = jax.ShapeDtypeStruct((4, 8), jnp.float32, sharding=s_red)
    assert splits_parameter(leaf_red) is True
    assert handed_in({GATHERED_COPY: {"k": s_red}}) is not None
    stored_row = StoredRow(jax.ShapeDtypeStruct((2, 4, 8), jnp.float32, sharding=NamedSharding(
        mesh, P(None, "fsdp", None, reduced={"data"}))), (0,))
    assert spec_of(stored_row.sharding) == reduced_spec
    assert spec_of(row_free(s_unred, axis=0)) == P(None, None, unreduced={"data"}, unreduced_kind=uk_max)
    assert spec_of(_planes_sharding(s_unred)) == P(
        None, "fsdp", None, unreduced={"data"}, unreduced_kind=uk_max)
    _, put_offsets = _placing(s_red)
    assert spec_of(put_offsets(jax.ShapeDtypeStruct((2, 4, 8), jnp.float32)).sharding) == P(
        None, "fsdp", None, reduced={"data"})
    banked = bank_sharding(s_unred, memory_kind=None)
    assert banked.spec == P(None, "fsdp", None, unreduced={"data"}, unreduced_kind=uk_max)
    assert row_sharding(banked).spec == unreduced_spec
    assert spec_of(_leading_whole(s_unred, 2)) == P(
        None, None, "fsdp", None, unreduced={"data"}, unreduced_kind=uk_max)
    assert _piece_sharding(s_unred, mesh, 2).spec == P(
        None, None, "fsdp", None, unreduced={"data"}, unreduced_kind=uk_max)
    assert _sharded(s_red, mesh, ("fsdp",)).spec == P("fsdp", reduced={"data"})
    sub_mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:2]), ("fsdp",),
                                 axis_types=(jax.sharding.AxisType.Explicit,))
    assert _sharded(s_unred, sub_mesh, ("fsdp",)).spec == P("fsdp")

    # Layout.check and Layout.validate handle reduced specs without crashing.
    from flax import linen as nn

    layout = Layout(min_shard=1)
    boxed_w = nn.Partitioned(jax.ShapeDtypeStruct((4, 8), jnp.float32), ("embed", None))
    layout.check({"params": {"w": boxed_w}}, {"params": {"w": s_red}}, mesh)
    report = layout.validate(mesh, {"variables": {"params": {"w": leaf_red}}})
    assert "variables/params/w" in report.leaves

    # DiLoCo shared_by_groups and on_groups preserve unrelated reduced metadata.
    ax = jax.sharding.AxisType.Explicit
    diloco_mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("diloco", "data"),
                                    axis_types=(ax, ax))
    d_sharding = NamedSharding(diloco_mesh, P(None, None, reduced={"data"}))
    assert shared_by_groups(d_sharding, jax.ShapeDtypeStruct((4, 8), jnp.float32)).spec == P(
        "diloco", None, reduced={"data"})
    assert on_groups(d_sharding).spec == P("diloco", None, None, reduced={"data"})

    # Live resident BF16 window encoding preserves reduced metadata and materializes unequal unreduced terms.
    from dew.nn.kernels.formats import Bf16Window
    from dew.quantization import QUANTIZATION, _resident_window, bf16_windows

    w_sharding = NamedSharding(mesh, P(None, "fsdp", reduced={"data"}))
    kernel = jax.device_put(jnp.ones((128, 4), jnp.bfloat16), w_sharding)
    windowed = _resident_window(kernel, w_sharding, "w", agree=False)
    assert isinstance(windowed.words, jax.Array) and isinstance(windowed.words.sharding, NamedSharding)
    assert windowed.words.sharding.spec == P("fsdp", None, reduced={"data"})
    part0 = jnp.broadcast_to(jnp.asarray([1.0, 1.25, 1.5, 1.75], jnp.bfloat16), (128, 4))
    part1 = jnp.broadcast_to(jnp.asarray([2.0, 2.5, 3.0, 3.5], jnp.bfloat16), (128, 4))
    kernel_unred = jax.shard_map(
        lambda x: x[0],
        mesh=mesh,
        in_specs=P("data", None, "fsdp"),
        out_specs=P(None, "fsdp", unreduced={"data"}),
        check_vma=False,
    )(jax.device_put(jnp.stack([part0, part1], axis=0), NamedSharding(mesh, P("data", None, "fsdp"))))
    assert isinstance(kernel_unred.sharding, NamedSharding)
    res_unred = _resident_window(kernel_unred, kernel_unred.sharding, "w", agree=False)
    assert isinstance(res_unred.words, jax.Array) and isinstance(res_unred.words.sharding, NamedSharding)
    assert isinstance(res_unred.meta, jax.Array) and isinstance(res_unred.meta.sharding, NamedSharding)
    assert res_unred.words.sharding.spec == P("fsdp", None)
    assert res_unred.meta.sharding.spec == P("fsdp", None)
    np.testing.assert_array_equal(np.asarray(res_unred.decoded()), np.asarray(part0 + part1))
    pub_vars = bf16_windows({"params": {"w": {"kernel": kernel_unred}}}, sites=("w",))
    pub_win = pub_vars[QUANTIZATION]["w"]["kernel"]
    assert isinstance(pub_win, Bf16Window)
    np.testing.assert_array_equal(np.asarray(pub_win.decoded()), np.asarray(part0 + part1))


def _check_unreduced_sampling_and_blackwell_fp8_packing(mesh, P, ax) -> None:
    """Verify unreduced Explicit logits/FP8 inputs materialize logical sums before nonlinear ops and
    preserve compiled Blackwell (sm100) packed u32 word barriers for reduced and unreduced inputs."""
    from test_compile_ahead import gpus

    from dew.nn.fake_quant import fp8_codes
    from dew.sampling.decoding import _explicitly_split, nucleus_kept, top_k_kept, top_k_top_p_kept
    from dew.telemetry import hlo
    from dew.telemetry.instrumentation import _element

    with jax.set_mesh(mesh):
        # Live multi-device Explicit sampling over vocabulary split + reduced data axis.
        raw_scores = jnp.asarray([[0.1, 2.0, 0.5, 1.5], [1.2, 0.3, 2.5, 0.4]], jnp.float32)
        scores_red = jax.device_put(raw_scores, NamedSharding(mesh, P(None, "fsdp", reduced={"data"})))
        assert _explicitly_split(scores_red)
        got_kept = jax.jit(lambda s: top_k_top_p_kept(s, 2, 0.2))(scores_red)
        assert isinstance(got_kept.sharding, NamedSharding)
        assert got_kept.sharding.spec == P(None, "fsdp", reduced={"data"})
        ref_kept = top_k_top_p_kept(jax.device_put(raw_scores, NamedSharding(mesh, P())), 2, 0.2)
        np.testing.assert_array_equal(np.asarray(got_kept), np.asarray(ref_kept))

        # Live unreduced Explicit sampling: materializes logical sums before nonlinear ranking/nucleus.
        part0 = jnp.asarray([[0.0, 5.0, 4.0, 0.0], [1.0, 0.0, 0.0, 5.0]], jnp.float32)
        part1 = jnp.asarray([[6.0, -4.0, -3.0, 5.0], [4.0, 6.0, 0.0, -4.0]], jnp.float32)
        stacked_scores = jax.device_put(
            jnp.stack([part0, part1], axis=0), NamedSharding(mesh, P("data", None, "fsdp"))
        )
        scores_unred = jax.shard_map(
            lambda x: x[0],
            mesh=mesh,
            in_specs=P("data", None, "fsdp"),
            out_specs=P(None, "fsdp", unreduced={"data"}),
            check_vma=False,
        )(stacked_scores)
        logical_scores = jax.device_put(part0 + part1, NamedSharding(mesh, P()))
        got_unred = jax.jit(lambda s: top_k_top_p_kept(s, 2, 0.2))(scores_unred)
        assert isinstance(got_unred.sharding, NamedSharding)
        assert got_unred.sharding.spec == P(None, "fsdp")
        np.testing.assert_array_equal(
            np.asarray(got_unred), np.asarray(top_k_top_p_kept(logical_scores, 2, 0.2))
        )
        np.testing.assert_array_equal(
            np.asarray(jax.jit(lambda s: nucleus_kept(s, 0.2))(scores_unred)),
            np.asarray(nucleus_kept(logical_scores, 0.2)),
        )
        np.testing.assert_array_equal(
            np.asarray(jax.jit(lambda s: top_k_kept(s, 2))(scores_unred)),
            np.asarray(top_k_kept(logical_scores, 2)),
        )

        # Live unreduced Explicit FP8 quantization materializes sums before nonlinear clip/rounding.
        fp8_partials = jax.device_put(
            jnp.stack([jnp.full((4, 16), 500.0, jnp.float32), jnp.full((4, 16), -499.0, jnp.float32)]),
            NamedSharding(mesh, P("data", "fsdp", None)),
        )
        fp8_unred = jax.shard_map(
            lambda x: x[0],
            mesh=mesh,
            in_specs=P("data", "fsdp", None),
            out_specs=P("fsdp", None, unreduced={"data"}),
            check_vma=False,
        )(fp8_partials)
        got_fp8 = jax.jit(fp8_codes)(fp8_unred)
        assert isinstance(got_fp8.sharding, NamedSharding)
        assert not got_fp8.sharding.spec.unreduced
        np.testing.assert_array_equal(np.asarray(got_fp8), np.full((4, 16), 1.0, np.float32))
        fp8_red = jax.device_put(
            jnp.full((4, 16), 1.5, jnp.float32),
            NamedSharding(mesh, P("fsdp", None, reduced={"data"})),
        )
        got_red = jax.jit(fp8_codes)(fp8_red)
        assert isinstance(got_red.sharding, NamedSharding)
        assert got_red.sharding.spec == P("fsdp", None, reduced={"data"})
        np.testing.assert_array_equal(np.asarray(got_red), np.full((4, 16), 1.5, np.float32))

    # Compiled Blackwell (sm100) packing parity: reduced and unreduced inputs emit packed u32 word
    # fusions without degrading to byte stores, with all-reduce only on unreduced inputs.
    b200_mesh = jax.sharding.Mesh(
        np.asarray(gpus("sm100", 4)).reshape(2, 2), ("fsdp", "data"), axis_types=(ax, ax)
    )
    with jax.set_mesh(b200_mesh):
        def _check_blackwell_fp8(spec, *, expect_all_reduce: bool):
            abstract = jax.ShapeDtypeStruct((4, 16), jnp.float32, sharding=NamedSharding(b200_mesh, spec))
            compiled = jax.jit(fp8_codes).lower(abstract).compile()
            (module,) = compiled.runtime_executable().hlo_modules()
            instructions = list(hlo.instructions(module))
            fusions = [
                (_element(inst.proto.shape), tuple(inst.proto.shape.dimensions))
                for inst in instructions
                if inst.entry and inst.opcode == "fusion"
            ]
            assert any(elem == "u32" and int(np.prod(dims)) == 8 for elem, dims in fusions), fusions
            assert not any(elem == "f8e4m3fn" for elem, _ in fusions), fusions
            assert any(inst.opcode == "all-reduce" for inst in instructions) is expect_all_reduce
            return compiled.output_shardings

        plain_out = _check_blackwell_fp8(P("fsdp", None), expect_all_reduce=False)
        red_out = _check_blackwell_fp8(P("fsdp", None, reduced={"data"}), expect_all_reduce=False)
        unred_out = _check_blackwell_fp8(P("fsdp", None, unreduced={"data"}), expect_all_reduce=True)
        assert isinstance(plain_out, NamedSharding) and plain_out.spec == P("fsdp", None)
        assert isinstance(red_out, NamedSharding) and red_out.spec == P("fsdp", None, reduced={"data"})
        assert isinstance(unred_out, NamedSharding) and not unred_out.spec.unreduced


@pytest.mark.mesh(devices=4)
def test_explicit_specs_with_reduced_and_unreduced_axes_preserve_metadata_across_consumers():
    """Explicit `PartitionSpec`s carrying non-empty `reduced` or `unreduced` axes never raise on direct
    spec indexing/unpacking across Models, Training, Distributed, Sampling, Quantization, Checkpoints, and
    Inference, and preserve `reduced`/`unreduced`/`unreduced_kind` metadata (row 17984)."""
    from jax.sharding import AxisType, Mesh, PartitionSpec as P, UnreducedKind

    from dew.nn.aligned import _may_split
    from dew.nn.attention_masks import whole_beside
    from dew.nn.backbones.loop_stopping import _placed_groups, _slots_as
    from dew.nn.fake_quant import _held_codes
    from dew.nn.mixers.mamba import _readout
    from dew.nn.precision import _spread
    from dew.nn.scatter import token_placed

    ax = AxisType.Explicit
    uk_max = UnreducedKind.max
    mesh = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("fsdp", "data"), axis_types=(ax, ax))
    _check_sharding_transform_specs(mesh, P, uk_max)

    # Traced Explicit mesh consumers (`scatter`, `linear`, `aligned`, `loop_stopping`, `decoding`).
    with jax.set_mesh(mesh):
        like = jax.ShapeDtypeStruct((2, 4, 8), jnp.float32,
                                    sharding=NamedSharding(mesh, P(None, "fsdp", None, reduced={"data"})))
        vals = jax.ShapeDtypeStruct((2, 4, 8), jnp.float32, sharding=NamedSharding(
            mesh, P(None, None, None, unreduced={"data"}, unreduced_kind=uk_max)))
        placed_tok = jax.eval_shape(token_placed, vals, like)
        assert isinstance(placed_tok.sharding, NamedSharding)
        assert placed_tok.sharding.spec == P(
            None, "fsdp", None, unreduced={"data"}, unreduced_kind=uk_max)

        slots_out = jax.eval_shape(_slots_as, vals, like)
        assert isinstance(slots_out.sharding, NamedSharding)
        assert slots_out.sharding.spec == P(
            None, "fsdp", None, unreduced={"data"}, unreduced_kind=uk_max)

        grp_like = jax.ShapeDtypeStruct((2, 4), jnp.float32,
                                        sharding=NamedSharding(mesh, P("fsdp", None, reduced={"data"})))
        grp_vals = jax.ShapeDtypeStruct((2, 4), jnp.float32, sharding=NamedSharding(
            mesh, P(None, None, unreduced={"data"}, unreduced_kind=uk_max)))
        grp_out = jax.eval_shape(_placed_groups, grp_vals, grp_like)
        assert isinstance(grp_out.sharding, NamedSharding)
        assert grp_out.sharding.spec == P("fsdp", None, unreduced={"data"}, unreduced_kind=uk_max)

        red_limb = jax.ShapeDtypeStruct((2, 4), jnp.float32,
                                        sharding=NamedSharding(mesh, P(None, None, reduced={"data"})))
        unred_limb = jax.ShapeDtypeStruct((2, 4), jnp.float32,
                                          sharding=NamedSharding(mesh, P(None, None, unreduced={"data"})))
        seen_split: list[bool] = []
        jax.eval_shape(lambda a, b: (seen_split.extend([_may_split([a]), _may_split([b])]), a)[1],
                       red_limb, unred_limb)
        assert seen_split == [False, True], seen_split

        # Sibling NN consumers (`attention_masks`, `fake_quant`, `norms`, `precision`, `mamba`).
        q_red = jax.ShapeDtypeStruct(
            (2, 4, 2, 4),
            jnp.float32,
            sharding=NamedSharding(mesh, P(None, "fsdp", None, None, reduced={"data"})),
        )
        k_unred = jax.ShapeDtypeStruct(
            (2, 4, 2, 4),
            jnp.float32,
            sharding=NamedSharding(
                mesh, P(None, "fsdp", None, None, unreduced={"data"}, unreduced_kind=uk_max)
            ),
        )
        k_whole = jax.eval_shape(whole_beside, q_red, k_unred)
        assert isinstance(k_whole.sharding, NamedSharding)
        assert k_whole.sharding.spec == P(
            None, None, None, None, unreduced={"data"}, unreduced_kind=uk_max)

        fp8_reduced = jax.ShapeDtypeStruct(
            (4, 16), jnp.float8_e4m3fn, sharding=NamedSharding(mesh, P("fsdp", None, reduced={"data"}))
        )
        held_reduced = jax.eval_shape(_held_codes, fp8_reduced)
        assert held_reduced.shape == (4, 16)
        assert isinstance(held_reduced.sharding, NamedSharding)
        assert held_reduced.sharding.spec == P("fsdp", None, reduced={"data"})
        spread_in = jax.ShapeDtypeStruct(
            (4, 1), jnp.float32, sharding=NamedSharding(mesh, P("fsdp", None, reduced={"data"}))
        )
        assert jax.eval_shape(lambda x: _spread(x, (4, 8), None), spread_in).shape == (4, 8)
        _check_spread_and_quant_unreduced(mesh, P)

        states_red = jax.ShapeDtypeStruct(
            (2, 4, 4, 2),
            jnp.float32,
            sharding=NamedSharding(mesh, P("fsdp", None, None, None, reduced={"data"})),
        )
        c_plain = jax.ShapeDtypeStruct((2, 4, 2), jnp.float32, sharding=NamedSharding(mesh, P()))
        assert jax.eval_shape(lambda s, c: _readout(4, s, c), states_red, c_plain).shape == (2, 4, 4)

    _check_unreduced_sampling_and_blackwell_fp8_packing(mesh, P, ax)
    _check_row_conv_grouped_norm_and_anchor_scope(mesh, P, ax, uk_max)


def _check_row_conv_grouped_norm_and_anchor_scope(mesh, P, ax, uk_max) -> None:
    """Rows 18819, 18807, 18822, 18823: real public row-local `causal_conv1d` work/output/gradient parity,
    grouped Mamba `output_normed` crossing group boundaries, single-anchor `anchor_mesh_scope` /
    `inferred_like` resolution, and shared `with_partitions`/`prefix_whole`/`drop_leading` metadata."""
    from jax.sharding import Mesh
    from reference_error import assert_rows_near

    from dew.nn import programs as dew_programs
    from dew.nn.linear import causal_conv1d

    rng = np.random.default_rng(18819)
    # 1. Public `causal_conv1d` row-local shard_map on 1D Explicit `fsdp` (work + output + gradients),
    #    and non-splitting under 2D `P("fsdp", None, None, reduced={"data"})` (no double-counted `dk`/`db`).
    mesh1 = Mesh(np.asarray(jax.devices()[:2]), ("fsdp",), axis_types=(ax,))
    x_raw = jnp.asarray(rng.normal(size=(4, 8, 8)) * 0.25, jnp.float32)
    k_raw = jnp.asarray(rng.normal(size=(8, 4)) * 0.25, jnp.float32)
    b_raw = jnp.asarray(rng.normal(size=(8,)) * 0.25, jnp.float32)
    w_out = jnp.asarray(rng.normal(size=(4, 8, 8)) * 0.25, jnp.float32)

    def conv_loss(x, k, b, w):
        return jnp.sum(causal_conv1d(x, k, None, b) * w)

    def _check_vg(got_v, got_g, ref_v, ref_g, label: str) -> None:
        from dew.nn.sharding import sums_taken

        assert_rows_near(np.asarray([[sums_taken(got_v)]], np.float64), np.asarray([[ref_v]], np.float64),
                         f"{label} value", scaled=1e-5)
        for got, ref in zip(got_g, ref_g, strict=True):
            g, r = np.asarray(sums_taken(got), np.float64), np.asarray(ref, np.float64)
            assert_rows_near(g.reshape(-1, g.shape[-1]), r.reshape(-1, r.shape[-1]),
                             f"{label} grad", scaled=1e-5)

    def _run_row_conv(target_mesh):
        with jax.set_mesh(target_mesh):
            x_sh = jax.device_put(x_raw, NamedSharding(target_mesh, P("fsdp", None, None)))
            k_sh = jax.device_put(k_raw, NamedSharding(target_mesh, P()))
            b_sh = jax.device_put(b_raw, NamedSharding(target_mesh, P()))
            w_sh = jax.device_put(w_out, NamedSharding(target_mesh, P("fsdp", None, None)))
            jx_conv = jax.make_jaxpr(jax.value_and_grad(conv_loss, argnums=(0, 1, 2)))(
                x_sh, k_sh, b_sh, w_sh)
            assert any(eqn.primitive.name == "shard_map" for eqn in dew_programs.equations(jx_conv.jaxpr))
            cv, cg = jax.jit(jax.value_and_grad(conv_loss, argnums=(0, 1, 2)))(x_sh, k_sh, b_sh, w_sh)
            assert isinstance(cg[0].sharding, NamedSharding)
            assert cg[0].sharding.spec == P("fsdp", None, None)
            return cv, cg

    ref_cv, ref_cg = jax.jit(jax.value_and_grad(conv_loss, argnums=(0, 1, 2)))(x_raw, k_raw, b_raw, w_out)
    got_cv, got_cg = _run_row_conv(mesh1)
    _check_vg(got_cv, got_cg, ref_cv, ref_cg, "row-local causal_conv1d")

    # Row-local shard_map stays active when non-row Explicit axes (`data`) merely replicate rows.
    part_cv, part_cg = _run_row_conv(mesh)
    _check_vg(part_cv, part_cg, ref_cv, ref_cg, "2d-mesh row-local causal_conv1d")

    with jax.set_mesh(mesh):
        k_rep = jax.device_put(k_raw, NamedSharding(mesh, P()))
        b_rep = jax.device_put(b_raw, NamedSharding(mesh, P()))
        w_part = jax.device_put(w_out, NamedSharding(mesh, P("fsdp", None, None)))
        # Actual `reduced={"data"}` input keeps `shard_map`, preserves `reduced` on output, and produces
        # partial `unreduced={"data"}` cotangents matching unsharded gradients once summed.
        x_red = jax.device_put(x_raw, NamedSharding(mesh, P("fsdp", None, None, reduced={"data"})))

        def reduced_conv_loss(x_in, k_in, b_in, w_in):
            y_red = causal_conv1d(x_in, k_in, None, b_in)
            assert jax.typeof(y_red).sharding.spec == P("fsdp", None, None, reduced={"data"})
            return jnp.sum(jax.sharding.reshard(y_red, P("fsdp", None, None)) * w_in)

        jx_red = jax.make_jaxpr(jax.value_and_grad(reduced_conv_loss, argnums=(0, 1, 2)))(
            x_red, k_rep, b_rep, w_part)
        assert any(eqn.primitive.name == "shard_map" for eqn in dew_programs.equations(jx_red.jaxpr))
        red_cv, red_cg = jax.jit(jax.value_and_grad(reduced_conv_loss, argnums=(0, 1, 2)))(
            x_red, k_rep, b_rep, w_part)
        assert isinstance(red_cg[0].sharding, NamedSharding)
        assert red_cg[0].sharding.spec == P("fsdp", None, None, unreduced={"data"})
        # Actual `unreduced={"data"}` activation partial sums (as from a row-parallel contraction) resolve
        # once before padding/SiLU while retaining the `fsdp` row-local `shard_map`, matching
        # `causal_conv1d(h0 + h1, ...)`.
        half0 = x_raw * 0.3
        half1 = x_raw * 0.7
        x_pair = jax.device_put(jnp.stack([half0, half1], axis=0),
                                NamedSharding(mesh, P("data", "fsdp", None, None)))
        ones_d = jax.device_put(jnp.ones((2,), jnp.float32), NamedSharding(mesh, P("data")))

        def unreduced_conv_loss(pair_in, k_in, b_in, w_in):
            x_part = jnp.einsum("dbsc,d->bsc", pair_in, ones_d,
                                out_sharding=P("fsdp", None, None, unreduced={"data"}))
            y_out = causal_conv1d(x_part, k_in, activation=True, bias=b_in)
            assert not jax.typeof(y_out).sharding.spec.unreduced, jax.typeof(y_out).sharding
            return jnp.sum(y_out * w_in)

        jx_unred = jax.make_jaxpr(unreduced_conv_loss)(x_pair, k_rep, b_rep, w_part)
        # Expect `causal_conv1d`'s row-local `shard_map` to stay active after resolving `unreduced`.
        assert any(eqn.primitive.name == "shard_map" for eqn in dew_programs.equations(jx_unred.jaxpr))
        unred_cv, unred_cg = jax.jit(jax.value_and_grad(unreduced_conv_loss, argnums=(0, 1, 2)))(
            x_pair, k_rep, b_rep, w_part)
    _check_vg(red_cv, red_cg, ref_cv, ref_cg, "2d-mesh reduced causal_conv1d")
    ref_silu_cv, ref_silu_cg = jax.jit(
        jax.value_and_grad(lambda x, k, b, w: jnp.sum(causal_conv1d(x, k, activation=True, bias=b) * w),
                           argnums=(0, 1, 2)))(x_raw, k_raw, b_raw, w_out)
    unred_pair_g = np.asarray(unred_cg[0])
    _check_vg(unred_cv, (unred_pair_g[0], unred_cg[1], unred_cg[2]), ref_silu_cv, ref_silu_cg,
              "2d-mesh unreduced silu causal_conv1d")
    _check_vg(unred_cv, (unred_pair_g[1], unred_cg[1], unred_cg[2]), ref_silu_cv, ref_silu_cg,
              "2d-mesh unreduced silu causal_conv1d shard 1")
    _check_mixed_mesh_conv_and_aliased_inferred_like(
        P, ax, x_raw, k_raw, b_raw, w_out, conv_loss, ref_cv, ref_cg, _check_vg)
    _check_unconstrained_and_norm_anchor_scope(mesh, mesh1, P, ax, uk_max, rng, _check_vg)


def _check_mixed_mesh_conv_and_aliased_inferred_like(
    P, ax, x_raw, k_raw, b_raw, w_out, conv_loss, ref_cv, ref_cg, _check_vg,
) -> None:
    """Rows 18979, 18980, 18981: mixed Auto+Explicit mesh row-local `causal_conv1d` splits rows on both
    `data` and `fsdp`, and `inferred_like` resolves replicated/aliased `unreduced` operands once via shared
    `dew.mesh.sums_taken`."""
    from jax.sharding import AxisType, Mesh

    from dew.mesh import DEFAULT_RULES, bound_rules, inferred_like, sums_taken
    from dew.nn import programs as dew_programs
    from dew.nn.sharding import sums_taken as sharding_sums_taken

    assert sums_taken is sharding_sums_taken
    mixed_df = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("data", "fsdp"),
                    axis_types=(AxisType.Auto, ax))
    with jax.set_mesh(mixed_df), bound_rules(DEFAULT_RULES):
        x_sh = jax.device_put(x_raw, NamedSharding(mixed_df, P("fsdp", None, None)))
        k_sh = jax.device_put(k_raw, NamedSharding(mixed_df, P()))
        b_sh = jax.device_put(b_raw, NamedSharding(mixed_df, P()))
        w_sh = jax.device_put(w_out, NamedSharding(mixed_df, P("fsdp", None, None)))
        jx_mixed = jax.make_jaxpr(jax.value_and_grad(conv_loss, argnums=(0, 1, 2)))(x_sh, k_sh, b_sh, w_sh)
        smaps = [eqn for eqn in dew_programs.equations(jx_mixed.jaxpr) if eqn.primitive.name == "shard_map"]
        assert smaps, "mixed-mesh causal_conv1d must emit row-local shard_map"
        row_specs = [eqn.params["in_specs"][0] for eqn in smaps]
        assert any(spec[0] == ("data", "fsdp") for spec in row_specs), row_specs
        m_cv, m_cg = jax.jit(jax.value_and_grad(conv_loss, argnums=(0, 1, 2)))(x_sh, k_sh, b_sh, w_sh)
    _check_vg(m_cv, m_cg, ref_cv, ref_cg, "mixed-mesh row-local causal_conv1d")

    # Rows 18979 & 18981: replicated `unreduced={"fsdp"}` aliased twice into `inferred_like` resolves once
    # via shared `sums_taken` without entering `auto_axes`.
    mesh1 = Mesh(np.asarray(jax.devices()[:2]), ("fsdp",), axis_types=(ax,))
    pair = jax.device_put(np.stack([np.asarray(b_raw) * 0.25, np.asarray(b_raw) * 0.75], axis=0),
                          NamedSharding(mesh1, P("fsdp", None)))

    def aliased_inferred(stacked):
        partial = jax.shard_map(
            lambda s: s[0], mesh=mesh1, in_specs=(P("fsdp", None),),
            out_specs=P(None, unreduced={"fsdp"}), check_vma=False)(stacked)
        return inferred_like(lambda a, b: a + b, P(None))(partial, partial)

    with jax.set_mesh(mesh1):
        jx_alias = jax.make_jaxpr(aliased_inferred)(pair)
        eqns = list(dew_programs.equations(jx_alias.jaxpr))
        assert not any(eqn.primitive.name == "auto_axes" for eqn in eqns), eqns
        # Expect one collective resolution (`shard_map`/`sharding_constraint`/reshard) for the aliased leaf.
        reshards = [eqn for eqn in eqns if eqn.primitive.name == "reshard"]
        assert len(reshards) == 1, reshards
        got_alias = jax.jit(aliased_inferred)(pair)
    from reference_error import assert_rows_near

    assert_rows_near(np.asarray(got_alias)[None, :], (2.0 * np.asarray(b_raw))[None, :],
                     "aliased replicated unreduced inferred_like", scaled=1e-5)


def _check_unconstrained_and_norm_anchor_scope(mesh, mesh1, P, ax, uk_max, rng, _check_vg) -> None:
    """Rows 18819, 18822, 18823: preserve `P.UNCONSTRAINED` across rank transforms, keep grouped Mamba
    `output_normed` sharded across group boundaries, and resolve single-anchor mesh scope."""
    from jax.sharding import AxisType, Mesh

    from dew.inference.banks import bank_sharding, row_sharding
    from dew.mesh import inferred_like
    from dew.nn.norms import OutputNorm, output_normed
    from dew.nn.sharding import drop_leading, prefix_whole, with_partitions

    mixed_mesh = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("stage", "data"),
                      axis_types=(ax, AxisType.Auto))
    unconstrained = NamedSharding(mixed_mesh, P("stage", P.UNCONSTRAINED))
    prefixed = prefix_whole(unconstrained)
    assert prefixed.spec == P(None, "stage", P.UNCONSTRAINED), prefixed
    assert drop_leading(prefixed).spec == unconstrained.spec
    banked_unc = bank_sharding(unconstrained, memory_kind=None)
    assert banked_unc.spec == P(None, "stage", P.UNCONSTRAINED), banked_unc
    assert row_sharding(banked_unc).spec == unconstrained.spec
    assert with_partitions(unconstrained.spec, ("stage", P.UNCONSTRAINED)) == unconstrained.spec

    # 2. Public grouped Mamba `output_normed` whose head split (`fsdp=2` over `Hv=4, heads=4 -> groups=1`)
    #    crosses group boundaries: keeps outputs sharded along `fsdp` and matches unsharded fwd + bwd.
    norm = OutputNorm(1e-6, heads=4)
    o_raw = jnp.asarray(rng.normal(size=(2, 4, 4, 8)) * 0.3, jnp.float32)
    z_raw = jnp.asarray(rng.normal(size=(2, 4, 4, 8)) * 0.3, jnp.float32)
    wt_raw = jnp.asarray(rng.uniform(0.5, 1.5, size=(4, 8)), jnp.float32)
    nc_raw = jnp.asarray(rng.normal(size=(2, 4, 4, 8)) * 0.2, jnp.float32)

    def norm_loss(o, z, wt, cot):
        return jnp.sum(output_normed(norm, o, z, wt, jnp.float32, jnp.float32) * cot)

    ref_nv, ref_ng = jax.jit(jax.value_and_grad(norm_loss, argnums=(0, 1, 2)))(
        o_raw, z_raw, wt_raw, nc_raw)
    with jax.set_mesh(mesh):
        h_sh = NamedSharding(mesh, P(None, None, "fsdp", None))
        o_sh = jax.device_put(o_raw, h_sh)
        z_sh = jax.device_put(z_raw, h_sh)
        wt_sh = jax.device_put(wt_raw, NamedSharding(mesh, P("fsdp", None)))
        nc_sh = jax.device_put(nc_raw, h_sh)
        y_sh = jax.jit(lambda o, z, wt: output_normed(norm, o, z, wt, jnp.float32, jnp.float32))(
            o_sh, z_sh, wt_sh)
        assert isinstance(y_sh.sharding, NamedSharding) and y_sh.sharding.spec.partitions[2] == "fsdp"
        got_nv, got_ng = jax.jit(jax.value_and_grad(norm_loss, argnums=(0, 1, 2)))(o_sh, z_sh, wt_sh, nc_sh)
    _check_vg(got_nv, got_ng, ref_nv, ref_ng, "grouped cross-shard output_normed")

    # 3. Single-anchor mesh resolution (row 18822): meshless `inferred_like` resolves both concrete and
    #    abstract mesh from its chosen split operand rather than mixing another anchor's concrete mesh.
    mesh_b = Mesh(np.asarray(jax.devices()[2:4]), ("data",), axis_types=(ax,))
    like_a = jax.device_put(jnp.zeros((2, 4), jnp.float32), NamedSharding(mesh1, P()))
    x_b = jax.device_put(jnp.arange(8.0, dtype=jnp.float32).reshape(2, 4),
                         NamedSharding(mesh_b, P("data", None)))
    out_b = inferred_like(lambda t: t + 1.0, like_a)(x_b)
    assert isinstance(out_b.sharding, NamedSharding) and out_b.sharding.mesh == mesh_b
    np.testing.assert_array_equal(np.asarray(out_b), np.asarray(x_b) + 1.0)

    # 4. Shared metadata-preserving rank & reduction transforms (rows 18807, 18823, 19015).
    u_spec = P("fsdp", None, unreduced={"data"}, unreduced_kind=uk_max)
    assert with_partitions(u_spec, ("fsdp", None), over=("fsdp",)) == P("fsdp", None)
    s_u = NamedSharding(mesh, u_spec)
    assert drop_leading(prefix_whole(s_u, 2), 2).spec == u_spec
    _check_explicit_conv_slice_and_vmap_seams(P)


def _check_explicit_conv_slice_and_vmap_seams(P) -> None:
    """Rows 19013-19016: reduced-metadata conv ingress on mixed 3D Explicit meshes, direct divisible
    sequence slicing, shared `leading_row`/`drop_leading` rank transforms, and Explicit vmap over
    `causal_conv1d` without passing vmap-owned axes into `manual_map`."""
    from jax.sharding import NamedSharding

    from dew.distributed.placement import MeshSpec
    from dew.mesh import slice_sequence
    from dew.nn.inputs import ModelInputs
    from dew.nn.linear import causal_conv1d, entered_conv1d, held_conv1d
    from dew.nn.sharding import drop_leading, leading_row

    # Row 19013: `P('fsdp', None, 'tensor', reduced={'sequence'})` into portable `causal_conv1d`,
    # `held_conv1d`, and `entered_conv1d` on an 8-device Explicit mesh.
    mesh3 = MeshSpec(fsdp=2, tensor=2, sequence=2, explicit=("fsdp", "tensor", "sequence")).build(
        jax.devices()[:8])
    rng = np.random.default_rng(19013)
    x_np = rng.standard_normal((2, 6, 4)).astype(np.float32)
    k_np = rng.standard_normal((4, 3)).astype(np.float32)
    h_np = rng.standard_normal((2, 2, 4)).astype(np.float32)
    docs_np = np.ones((2, 6), np.int32)
    valid_np = np.ones((2, 6), bool)
    ent_np = np.ones((2, 1), np.int32)
    eh_np = h_np[:, None, :, :]

    ref_c = np.asarray(causal_conv1d(jnp.asarray(x_np), jnp.asarray(k_np)))
    ref_h, ref_hs = held_conv1d(jnp.asarray(x_np), jnp.asarray(k_np), jnp.asarray(valid_np),
                                jnp.asarray(h_np), right_padded=True)
    ref_e = np.asarray(entered_conv1d(jnp.asarray(x_np), jnp.asarray(k_np), jnp.asarray(valid_np),
                                      jnp.asarray(docs_np), jnp.asarray(eh_np), jnp.asarray(ent_np)))

    sh_x = jax.device_put(jnp.asarray(x_np), NamedSharding(mesh3, P("fsdp", None, "tensor")))
    sh_k = jax.device_put(jnp.asarray(k_np), NamedSharding(mesh3, P("tensor", None)))
    sh_h = jax.device_put(jnp.asarray(h_np), NamedSharding(mesh3, P("fsdp", None, "tensor")))
    sh_eh = jax.device_put(jnp.asarray(eh_np), NamedSharding(mesh3, P("fsdp", None, None, "tensor")))
    sh_v = jax.device_put(jnp.asarray(valid_np), NamedSharding(mesh3, P("fsdp", None)))
    sh_d = jax.device_put(jnp.asarray(docs_np), NamedSharding(mesh3, P("fsdp", None)))
    sh_ent = jax.device_put(jnp.asarray(ent_np), NamedSharding(mesh3, P("fsdp", None)))

    def _arr_spec(arr):
        assert isinstance(arr.sharding, NamedSharding)
        return arr.sharding.spec

    with jax.set_mesh(mesh3):
        def _tag_reduced(arr):
            sp = jax.typeof(arr).sharding.spec
            return jax.sharding.reshard(arr, NamedSharding(mesh3, sp.update(reduced={"sequence"})))

        got_c = jax.jit(lambda x, k: causal_conv1d(_tag_reduced(x), k))(sh_x, sh_k)
        got_h, got_hs = jax.jit(
            lambda x, k, v, h: held_conv1d(_tag_reduced(x), k, v, _tag_reduced(h), right_padded=True)
        )(sh_x, sh_k, sh_v, sh_h)
        got_e = jax.jit(
            lambda x, k, v, d, eh, en: entered_conv1d(_tag_reduced(x), k, v, d, _tag_reduced(eh), en)
        )(sh_x, sh_k, sh_v, sh_d, sh_eh, sh_ent)
    from reference_error import assert_rows_near

    from dew.telemetry.instrumentation import hlo_instructions

    for got, ref, label in ((got_c, ref_c, "conv1d"), (got_h, ref_h, "held_conv1d"),
                            (got_hs, ref_hs, "held_conv1d state"), (got_e, ref_e, "entered_conv1d")):
        g, r = np.asarray(got, np.float64), np.asarray(ref, np.float64)
        assert_rows_near(g.reshape(-1, g.shape[-1]), r.reshape(-1, r.shape[-1]), label, scaled=1e-5)

    # Row 19664: over a mesh that splits only the rows (data x fsdp), each device reads its own rows'
    # histories: the compiled call holds no collective.
    rows_mesh = MeshSpec(fsdp=2).build(jax.devices()[:4])  # its data axis the other two

    split = NamedSharding(rows_mesh, P(("data", "fsdp")))

    def rows(a):
        return jax.device_put(jnp.asarray(np.concatenate([a, a])), split)

    with jax.set_mesh(rows_mesh):
        compiled = jax.jit(entered_conv1d).lower(rows(x_np), jnp.asarray(k_np), rows(valid_np), rows(docs_np),
                                                 rows(eh_np), rows(ent_np)).compile()
    moved = {i.op for i in hlo_instructions(compiled).values()} & {
        "all-gather", "all-reduce", "collective-permute", "all-to-all", "reduce-scatter"}
    assert not moved, moved

    # Row 19014: divisible `ModelInputs.slice_tokens` / `slice_sequence` preserves Explicit `sequence=2`
    # directly without gathering (indivisible slices still fall back via `whole_along`).
    seq_mesh = MeshSpec(fsdp=2, sequence=2, explicit=("fsdp", "sequence")).build(jax.devices()[:4])
    tok_sh = jax.device_put(jnp.arange(16, dtype=jnp.int32).reshape(2, 8),
                            NamedSharding(seq_mesh, P("fsdp", "sequence")))
    with jax.set_mesh(seq_mesh):
        mi = ModelInputs(tokens=tok_sh)
        div_sliced = jax.jit(lambda m: m.slice_tokens(stop=4))(mi)
        shifted_div = jax.jit(lambda t: slice_sequence(t, 1, 5))(tok_sh)
        indiv = jax.jit(lambda t: slice_sequence(t, 0, 3))(tok_sh)
        div_exe = jax.jit(lambda t: slice_sequence(t, 0, 4)).lower(tok_sh).compile()
    assert _arr_spec(div_sliced.tokens) == P("fsdp", "sequence")
    assert _arr_spec(shifted_div) == P("fsdp", "sequence")
    assert _arr_spec(indiv) == P("fsdp", None)
    assert not [i for i in hlo_instructions(div_exe).values() if i.op == "all-gather"]
    np.testing.assert_array_equal(np.asarray(div_sliced.tokens), np.arange(16).reshape(2, 8)[:, :4])
    np.testing.assert_array_equal(np.asarray(shifted_div), np.arange(16).reshape(2, 8)[:, 1:5])
    np.testing.assert_array_equal(np.asarray(indiv), np.arange(16).reshape(2, 8)[:, :3])

    # Row 19015 + 19016: `leading_row` routes placement through `drop_leading`, and vmapping
    # `causal_conv1d` over an Explicit `stage` axis never passes vmap-owned `stage` into `manual_map`.
    stage_mesh = MeshSpec(stage=2, fsdp=2, explicit=("stage", "fsdp")).build(jax.devices()[:4])
    bank_np = rng.standard_normal((2, 2, 4, 4)).astype(np.float32)
    kern_np = rng.standard_normal((2, 4, 3)).astype(np.float32)
    bank_sh = jax.device_put(jnp.asarray(bank_np), NamedSharding(stage_mesh, P("stage", "fsdp", None, None)))
    kern_sh = jax.device_put(jnp.asarray(kern_np), NamedSharding(stage_mesh, P("stage", None, None)))
    with jax.set_mesh(stage_mesh):
        row0 = jax.jit(lambda b: leading_row(b, (0,)))(bank_sh)
        expected_spec = drop_leading(NamedSharding(stage_mesh, P("stage", "fsdp", None, None)), 1).spec
        assert _arr_spec(row0) == expected_spec
        vmapped = jax.jit(
            jax.vmap(causal_conv1d, in_axes=(0, 0), out_axes=0, spmd_axis_name="stage")
        )(bank_sh, kern_sh)
    ref_vmap = np.stack([np.asarray(causal_conv1d(jnp.asarray(bank_np[i]), jnp.asarray(kern_np[i])))
                         for i in range(2)], axis=0)
    gv, rv = np.asarray(vmapped, np.float64), np.asarray(ref_vmap, np.float64)
    assert_rows_near(gv.reshape(-1, gv.shape[-1]), rv.reshape(-1, rv.shape[-1]), "vmap conv1d", scaled=1e-5)
    _check_sequence_conv_reduced_slice_and_stage_row(P, seq_mesh, stage_mesh, rng)


def _check_sequence_conv_reduced_slice_and_stage_row(P, seq_mesh, stage_mesh, rng) -> None:
    """Verify Explicit `sequence=2` `entered_conv1d`/`causal_conv1d`, `slice_sequence` preserving `reduced`
    without gather, and `leading_row` communicating only a single indexed row across Explicit `stage=2`."""
    from jax.sharding import NamedSharding
    from reference_error import assert_rows_near

    from dew.mesh import slice_sequence
    from dew.nn.linear import causal_conv1d, entered_conv1d
    from dew.nn.sharding import leading_row
    from dew.telemetry.instrumentation import hlo_instructions

    x_np = rng.standard_normal((2, 8, 4)).astype(np.float32)
    k_np = rng.standard_normal((4, 3)).astype(np.float32)
    h_np = rng.standard_normal((2, 1, 2, 4)).astype(np.float32)
    v_np = np.ones((2, 8), bool)
    d_np = np.ones((2, 8), np.int32)
    e_np = np.ones((2, 1), np.int32)
    ref_c = np.asarray(causal_conv1d(jnp.asarray(x_np), jnp.asarray(k_np), valid=jnp.asarray(v_np),
                                     segments=jnp.asarray(d_np)))
    ref_e = np.asarray(entered_conv1d(jnp.asarray(x_np), jnp.asarray(k_np), jnp.asarray(v_np),
                                      jnp.asarray(d_np), jnp.asarray(h_np), jnp.asarray(e_np)))
    sp_3d = NamedSharding(seq_mesh, P("fsdp", "sequence", None))
    sp_2d = NamedSharding(seq_mesh, P("fsdp", "sequence"))
    sh_x = jax.device_put(jnp.asarray(x_np), sp_3d)
    sh_k = jax.device_put(jnp.asarray(k_np), NamedSharding(seq_mesh, P()))
    sh_h = jax.device_put(jnp.asarray(h_np), NamedSharding(seq_mesh, P("fsdp", None, None, None)))
    sh_v, sh_d = jax.device_put(jnp.asarray(v_np), sp_2d), jax.device_put(jnp.asarray(d_np), sp_2d)
    sh_e = jax.device_put(jnp.asarray(e_np), NamedSharding(seq_mesh, P("fsdp", None)))
    with jax.set_mesh(seq_mesh):
        got_c = jax.jit(lambda x, k, v, d: causal_conv1d(x, k, valid=v, segments=d))(sh_x, sh_k, sh_v, sh_d)
        got_e = jax.jit(entered_conv1d)(sh_x, sh_k, sh_v, sh_d, sh_h, sh_e)
        # Sequence-replicated activations with Explicit sequence-sharded document IDs must still normalize
        # the padded metadata operand (e.g. 2-tap conv on sequence=2 where padded width is odd).
        sh_x_rep = jax.device_put(jnp.asarray(x_np), NamedSharding(seq_mesh, P("fsdp", None, None)))
        sh_k2 = jax.device_put(jnp.asarray(k_np[:, :2]), NamedSharding(seq_mesh, P()))
        ref_rep = np.asarray(causal_conv1d(jnp.asarray(x_np), jnp.asarray(k_np[:, :2]),
                                           valid=jnp.asarray(v_np), segments=jnp.asarray(d_np)))
        got_rep = jax.jit(lambda x, k, v, d: causal_conv1d(x, k, valid=v, segments=d))(
            sh_x_rep, sh_k2, sh_v, sh_d)
        # Divisible `slice_sequence` on `P(None, 'sequence', None, reduced={'fsdp'})` stays gather-free.
        plain_seq = jax.device_put(jnp.asarray(x_np), NamedSharding(seq_mesh, P(None, "sequence", None)))
        red_sh = NamedSharding(seq_mesh, P(None, "sequence", None, reduced={"fsdp"}))

        def _slice_reduced_in_jit(t):
            red = jax.sharding.reshard(t, red_sh)
            sliced = slice_sequence(red, 0, 4)
            assert jax.typeof(sliced).sharding.spec == red_sh.spec
            return jax.sharding.reshard(sliced, NamedSharding(seq_mesh, P(None, "sequence", None)))

        red_sliced = jax.jit(_slice_reduced_in_jit)(plain_seq)
        red_exe = jax.jit(_slice_reduced_in_jit).lower(plain_seq).compile()
    exp_seq_mesh = jax.sharding.Mesh(
        np.asarray(jax.devices()[:4]).reshape(2, 2), ("fsdp", "sequence"),
        axis_types=(jax.sharding.AxisType.Explicit, jax.sharding.AxisType.Explicit))
    with jax.set_mesh(exp_seq_mesh):
        exp_red = jax.device_put(
            jnp.asarray(x_np), NamedSharding(exp_seq_mesh, P(None, "sequence", None, reduced={"fsdp"})))
        exp_sliced = jax.jit(lambda t: slice_sequence(t, 0, 4))(exp_red)
    assert isinstance(exp_sliced.sharding, NamedSharding)
    assert exp_sliced.sharding.spec == P(None, "sequence", None, reduced={"fsdp"})
    np.testing.assert_allclose(np.asarray(exp_sliced), x_np[:, :4], rtol=0, atol=0)
    assert isinstance(got_c.sharding, NamedSharding) and got_c.sharding.spec == P("fsdp", "sequence", None)
    assert isinstance(got_e.sharding, NamedSharding) and got_e.sharding.spec == P("fsdp", "sequence", None)
    assert isinstance(got_rep.sharding, NamedSharding) and got_rep.sharding.spec == P("fsdp", None, None)
    assert not [i for i in hlo_instructions(red_exe).values() if i.op == "all-gather"]
    np.testing.assert_allclose(np.asarray(red_sliced), x_np[:, :4], rtol=0, atol=0)
    assert_rows_near(np.asarray(got_c, np.float64).reshape(-1, 4), ref_c.reshape(-1, 4),
                     "sequence causal_conv1d", scaled=1e-5)
    assert_rows_near(np.asarray(got_e, np.float64).reshape(-1, 4), ref_e.reshape(-1, 4),
                     "sequence entered_conv1d", scaled=1e-5)
    assert_rows_near(np.asarray(got_rep, np.float64).reshape(-1, 4), ref_rep.reshape(-1, 4),
                     "replicated-x sequence-doc causal_conv1d", scaled=1e-5)

    # Eager and jitted `leading_row` on a multi-row `stage=2` bank communicate 1 row, reuse one option-aware
    # `options.program` across distinct row indices (honoring `compiler_options`), and preserve `-0.0` bits.
    from dew.nn import sharding as sharding_mod
    from dew.nn.kernels import options as options_mod
    from dew.telemetry.compiles import Compiles

    bank8 = rng.standard_normal((8, 2, 4)).astype(np.float32)
    bank8[5, 0, 0] = np.float32(-0.0)
    bank8_sh = jax.device_put(jnp.asarray(bank8), NamedSharding(stage_mesh, P("stage", "fsdp", None)))
    bank8_bf = jax.device_put(jnp.asarray(bank8, jnp.bfloat16),
                              NamedSharding(stage_mesh, P("stage", "fsdp", None)))
    with jax.set_mesh(stage_mesh):
        eager_r5 = leading_row(bank8_sh, (5,))
        with Compiles(None) as second_read:
            eager_r2 = leading_row(bank8_sh, (2,))
        eager_bf5 = leading_row(bank8_bf, (5,))
        lead_exe = jax.jit(lambda b: leading_row(b, (5,))).lower(bank8_sh).compile()
    assert second_read.count == 0, second_read.programs
    assert (options_mod.program(sharding_mod._take_stage_row, static_argnums=(2,))
            is not options_mod.program(sharding_mod._take_stage_row,
                                       step=options_mod.UNGRAPHED_OPTIONS, static_argnums=(2,)))
    assert isinstance(eager_r5.sharding, NamedSharding) and eager_r5.sharding.spec == P("fsdp", None)
    assert np.array_equal(np.asarray(eager_r5).view(np.uint32), bank8[5].view(np.uint32))
    assert np.array_equal(np.asarray(eager_r2).view(np.uint32), bank8[2].view(np.uint32))
    assert bool(np.signbit(np.asarray(eager_bf5, np.float32)[0, 0]))
    lead_comms = [i for i in hlo_instructions(lead_exe).values()
                  if i.op in ("all-reduce", "all-gather", "collective-permute")]
    assert lead_comms and all(8 not in (i.dims or ()) for i in lead_comms), lead_comms


def _check_spread_and_quant_unreduced(mesh, P) -> None:
    """Rows 18766 & 18767: `_spread` keeps wide/blocked CPU outer-product transpose on Explicit `reduced`,
    and FP8/MXFP8 block quantizers resolve Explicit `unreduced` sums before scaling in `recipe_projection`."""
    from jax.sharding import NamedSharding

    from dew.nn.kernels import projections
    from dew.nn.precision import _spread

    sp_val = jnp.ones((4, 1), jnp.float32)
    # Cancelling terms `[1e7, 1.0, -1e7]` lose `1.0` under plain fp32 broadcast reduction, while wide CPU
    # outer-product accumulation (`DEW_WIDE_CPU_ARITHMETIC`) preserves `1.0` exactly.
    sp_cot = jnp.broadcast_to(
        jnp.asarray([[1e7, 1.0, -1e7, 0.0, 0.0, 0.0, 0.0, 0.0]], jnp.float32), (4, 8))
    plain_sp = jax.device_put(sp_val, NamedSharding(mesh, P("fsdp", None)))
    red_sp = jax.shard_map(
        lambda x: x, mesh=mesh, axis_names=frozenset({"data"}),
        in_specs=P(), out_specs=P(reduced={"data"}), check_vma=False)(plain_sp)
    cot_plain = jax.device_put(sp_cot, NamedSharding(mesh, P("fsdp", None)))
    cot_unred = jax.shard_map(
        lambda x: x, mesh=mesh, axis_names=frozenset({"data"}),
        in_specs=P(), out_specs=P(unreduced={"data"}), check_vma=False)(cot_plain)

    def run_vjp(inp, cot):
        out, pulled = jax.vjp(lambda x: _spread(x, (4, 8), None), inp)
        return out, pulled(cot)[0]

    ref_out, ref_grad = jax.jit(run_vjp)(plain_sp, cot_plain)
    red_out, red_grad = jax.jit(run_vjp)(red_sp, cot_unred)
    assert red_out.sharding.spec == P("fsdp", None, reduced={"data"})
    assert red_grad.sharding.spec == P("fsdp", None, unreduced={"data"})
    resolved_grad = jax.jit(
        jax.shard_map(
            lambda x: jax.lax.psum(x, "data"), mesh=mesh, axis_names=frozenset({"data"}),
            in_specs=P(unreduced={"data"}), out_specs=P(), check_vma=False))(red_grad)
    np.testing.assert_array_equal(np.asarray(red_out), np.asarray(ref_out))
    np.testing.assert_array_equal(np.asarray(ref_grad), np.ones((4, 1), np.float32))
    np.testing.assert_array_equal(np.asarray(resolved_grad), np.asarray(ref_grad) * mesh.shape["data"])

    q_rng = np.random.default_rng(18766)
    part_a = jnp.asarray(q_rng.normal(size=(128, 128)), jnp.bfloat16)
    part_b = jnp.asarray(q_rng.normal(size=(128, 128)), jnp.bfloat16)
    weight = jax.device_put(
        jnp.asarray(q_rng.normal(size=(1, 128, 128)) * 0.1, jnp.bfloat16), NamedSharding(mesh, P()))
    group_blocks = jax.device_put(jnp.asarray([1], jnp.int32), NamedSharding(mesh, P()))
    stacked = jax.device_put(
        jnp.stack((part_a, part_b), axis=0), NamedSharding(mesh, P("data", None, None)))
    unred_x = jax.shard_map(
        lambda s: s[0], mesh=mesh, axis_names=frozenset({"data"}),
        in_specs=P("data", None, None), out_specs=P(unreduced={"data"}), check_vma=False)(stacked)
    resolved_x = jax.device_put(part_a + part_b, NamedSharding(mesh, P()))
    for proj_fn in (projections.blockwise_fp8_projection, projections.mxfp8_projection):
        got_y = jax.jit(lambda inp, w, fn=proj_fn: fn(inp, w, group_blocks, out_dtype=jnp.bfloat16))(
            unred_x, weight)
        want_y = jax.jit(lambda inp, w, fn=proj_fn: fn(inp, w, group_blocks, out_dtype=jnp.bfloat16))(
            resolved_x, weight)
        np.testing.assert_array_equal(np.asarray(got_y, np.float32), np.asarray(want_y, np.float32))

    # Row 18766: `NvFp4.quantized` also resolves Explicit `unreduced` resident expert banks before tensor and
    # block scaling (cancelling halves yield a strictly smaller tensor/block scale than either half alone).
    from dew.nn.kernels.formats import NvFp4

    bank_base = jnp.asarray(q_rng.normal(size=(2, 32, 32)) * 4.0, jnp.float32)
    bank_rem = jnp.asarray(q_rng.normal(size=(2, 32, 32)) * 0.25, jnp.float32)
    bank_a, bank_b = bank_base + bank_rem, -bank_base + bank_rem
    bank_stack = jax.device_put(
        jnp.stack((bank_a, bank_b), axis=0), NamedSharding(mesh, P("data", None, None, None)))
    unred_bank = jax.shard_map(
        lambda s: s[0], mesh=mesh, axis_names=frozenset({"data"}),
        in_specs=P("data", None, None, None), out_specs=P(unreduced={"data"}), check_vma=False)(bank_stack)
    resolved_bank = jax.device_put(bank_a + bank_b, NamedSharding(mesh, P()))
    got_q = jax.jit(NvFp4.quantized)(unred_bank)
    want_q = jax.jit(NvFp4.quantized)(resolved_bank)
    np.testing.assert_array_equal(np.asarray(got_q.words), np.asarray(want_q.words))
    np.testing.assert_array_equal(np.asarray(got_q.scales), np.asarray(want_q.scales))
    np.testing.assert_array_equal(np.asarray(got_q.scale), np.asarray(want_q.scale))
    np.testing.assert_array_equal(np.asarray(got_q.decoded(), np.float32),
                                  np.asarray(want_q.decoded(), np.float32))
