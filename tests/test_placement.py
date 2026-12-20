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
    from dew.sampling.decoding import _vocabulary_axes, nucleus_kept, top_k_kept, top_k_top_p_kept
    from dew.telemetry import hlo
    from dew.telemetry.instrumentation import _element

    with jax.set_mesh(mesh):
        # Live multi-device Explicit sampling over vocabulary split + reduced data axis.
        raw_scores = jnp.asarray([[0.1, 2.0, 0.5, 1.5], [1.2, 0.3, 2.5, 0.4]], jnp.float32)
        scores_red = jax.device_put(raw_scores, NamedSharding(mesh, P(None, "fsdp", reduced={"data"})))
        assert _vocabulary_axes(scores_red) == "fsdp"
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
    from dew.nn.linear import _row_split
    from dew.nn.mixers.mamba import _readout
    from dew.nn.norms import _cuts_groups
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

        row_x = jax.ShapeDtypeStruct((2, 4, 8), jnp.float32,
                                     sharding=NamedSharding(mesh, P("fsdp", None, None, reduced={"data"})))
        assert jax.eval_shape(lambda x: jnp.asarray(_row_split(x) is None), row_x) is not None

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
        assert jax.eval_shape(lambda x: jnp.asarray(_cuts_groups(x, -2, 2)), row_x) is not None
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
