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

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec, PartitionSpec as P
from model_support import attending
from placement_cases import LAYOUT, MIN_SHARD, TRAINED, cases, declared
from reference_error import assert_rows_near

from dew.batch import unboxed
from dew.distributed.placement import EXPERTS, UNSPLIT_AXES, Layout
from dew.mesh import DEFAULT_RULES, EXPERT_AXIS, FSDP_AXIS, SEQUENCE_AXIS, bound_rules, mesh_axes, spec_axes
from dew.nn import programs
from dew.nn.fake_quant import fp8_codes
from dew.nn.kernels import generation, projections
from dew.nn.kernels.formats import NvFp4
from dew.nn.linear import causal_conv1d, entered_conv1d, held_conv1d
from dew.nn.norms import OutputNorm, output_normed
from dew.objectives.lm import LMObjective
from dew.sampling.decoding import nucleus_kept, top_k_kept, top_k_top_p_kept
from dew.telemetry import hlo
from dew.telemetry.instrumentation import hlo_instructions
from dew.training import Trainer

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
                      layout=Layout(min_shard=MIN_SHARD), tracker=None)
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


# --- specs naming axes a value is a sum over ------------------------------------

DATA = {"data"}


def explicit(**axes: int) -> Mesh:
    """A mesh of `axes`' sizes, each Explicit, over the first devices."""
    count = math.prod(axes.values())
    return Mesh(np.asarray(jax.devices()[:count]).reshape(tuple(axes.values())), tuple(axes),
                axis_types=(AxisType.Explicit,) * len(axes))


def summed(mesh, spec, *parts) -> jax.Array:
    """The sum of `parts`, one held on each device of the data axis and not yet taken (`unreduced`), its
    dimensions split by `spec`."""
    stacked = jax.device_put(jnp.stack(parts), NamedSharding(mesh, P("data", *spec)))
    return jax.shard_map(lambda held: held[0], mesh=mesh, in_specs=P("data", *spec),
                         out_specs=P(*spec, unreduced=DATA), check_vma=False)(stacked)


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


def _batched_dg_step(mod, k_, x_):
    """Scalar loss and output of a batched `DenseGeneral` for VJP compile checks."""
    out = jnp.asarray(mod.apply({"params": {"kernel": k_}}, x_))
    return jnp.sum(out.astype(jnp.float32)), out


@pytest.mark.mesh(devices=4)
def test_offmesh_packed_conv_and_sharded_batched_dense_general():
    """Verify off-mesh Explicit packed `causal_conv1d` and Explicit batched `DenseGeneral(axis=-1,
    batch_dims=(0,))` compile, match unsharded VJP, and keep zero all-gathers."""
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
    in-mesh and off-mesh), and its output columns split over a tensor axis run per shard too."""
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
