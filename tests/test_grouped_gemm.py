"""Grouped products, expert dispatch and native GEMM arithmetic contracts."""



import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import rime_routes
from jax.sharding import Mesh

from dew.nn.kernels import gemm, generation
from dew.nn.kernels.hooks import Hook, Side

pytestmark = pytest.mark.kernel


ROWS, DEPTH, WIDTH = 200, 128, 256
"""The rows a draw holds at least (`operands`): its groups' rows where they are more (`tile-boundaries`: 400,
groups that start inside a 128-row tile, end past one, and an empty one between)."""


def rounded(values, dtype) -> np.ndarray:
    """`values` rounded to `dtype` and held in float64, on the host (a GPU tier's prepare computes on no
    device)."""
    return np.asarray(values).astype(dtype).astype(np.float64)


def operands(sizes, dtype, seed=0, tail=0):
    """Rows (`ROWS`, or the groups' and `tail` more where they are more), per-group matrices and a cotangent,
    rounded to `dtype`, and the group of each row (-1 past the routed ones)."""
    rng = np.random.default_rng(seed)
    rows = max(ROWS, sum(sizes) + tail)
    x = rounded(rng.normal(size=(rows, DEPTH)), dtype)
    w = rounded(rng.normal(size=(len(sizes), DEPTH, WIDTH)) / np.sqrt(DEPTH), dtype)
    dy = rounded(rng.normal(size=(rows, WIDTH)), dtype)
    group = np.full(rows, -1)
    group[:sum(sizes)] = np.repeat(np.arange(len(sizes)), sizes)
    return x, w, dy, group


def held(got, admitted, label):
    """Every element of `got` a finite value within its products' `admitted` ends (`ends`), as
    `native_dot_holds` holds a native GEMM's output."""
    got = np.asarray(got, np.float64)
    low, high = admitted
    found = np.isfinite(got) & (got >= low) & (got <= high)
    assert np.all(found), f"{label}: {np.size(found) - np.count_nonzero(found)} elements past their products"


def routed(got, group, admitted, label):
    """A grouped product's routed rows held to their products' `admitted` ends (`held`), its unrouted rows
    zero."""
    got = np.asarray(got, np.float64)
    assert not np.any(got[group < 0]), f"{label}: an unrouted row is not zero"
    held(got[group >= 0], admitted, label)


def test_a_grouped_calls_groups_sharing_one_matrix_read_it_once_and_sum_its_gradient():
    """A grouped call of three groups (40, 0 and 70 rows of 160, the last 50 past them) whose groups read one
    matrix (`[1, 64, 128]`, `grouped_rows.shares_matrix`): its groups its epilogue's coordinates alone, a
    column vector a group added to its rows' products (an adapted read's batch rows'), on XLA's route: every
    routed row its product with the one matrix plus its
    group's vector, and a row past the groups unrouted, its epilogue the last group's vector on no product
    as any grouped call's (`axes.at_rows`, row 17891); the matrix's gradient one sum over the routed rows,
    no gradient a group (none of the rows past them), the rows' theirs (zero past the groups), the vectors'
    each its rows' cotangents' sum; exact (row 17847). A stack of two such layers (`[2, 1, 64, 128]`) read
    at each `layer` alike: every group the layer's one matrix (none the next layer's), its gradient the
    stack's there, zero at the other layer."""
    rng = np.random.default_rng(17847)
    sizes = np.asarray([40, 0, 70], np.int32)
    rows = jnp.asarray(rng.integers(-2, 3, (160, 64)), jnp.bfloat16)
    stack = jnp.asarray(rng.integers(-2, 3, (2, 1, 64, 128)) / 4, jnp.bfloat16)
    vectors = jnp.asarray(rng.integers(-4, 5, (3, 128)) / 4, jnp.float32)
    cotangent = jnp.asarray(rng.integers(-2, 3, (160, 128)), jnp.float32)

    def added(acc, vector):
        return acc + vector

    def call(rows, matrix, vectors, layer):
        hook = Hook(added, (Side(vectors, ("groups", "columns")),))
        with generation.chosen(grouped_matmul="xla"):
            return gemm.gemm(rows, matrix, sizes, epilogue=hook, out_dtype=jnp.float32, layer=layer)

    def stepped(rows, matrix, vectors, layer):
        out, pull = jax.vjp(lambda *operands: call(*operands, layer), rows, matrix, vectors)
        return out, *pull(cotangent)

    routed_rows = int(sizes.sum())
    owner = np.repeat(np.arange(3), sizes)
    every_owner = np.concatenate([owner, np.full(160 - routed_rows, 2)])  # past the groups, the last's
    routed = np.asarray(rows, np.float32)[:routed_rows]
    dy = np.asarray(cotangent)[:routed_rows]
    want_vectors = np.stack([np.asarray(cotangent)[every_owner == group].sum(0) for group in range(3)])
    for layer in (None, 0, 1):
        matrix = stack[0] if layer is None else stack
        with generation.assumed("sm90"):
            got = jax.jit(stepped)(rows, matrix, vectors, None if layer is None else jnp.int32(layer))
        read = np.asarray(stack[layer or 0, 0], np.float32)
        # Every row: a row past the groups no product's, its epilogue the last group's vector (row 17891).
        want_out = (np.concatenate([routed @ read, np.zeros((160 - routed_rows, 128), np.float32)])
                    + np.asarray(vectors)[every_owner])
        want_rows = np.concatenate([dy @ read.T, np.zeros((50, 64), np.float32)])
        summed = (routed.T @ dy)[None]
        want_matrix = summed if layer is None else np.stack(
            [summed if at == layer else np.zeros_like(summed) for at in range(2)])
        out, *grads = (np.asarray(each, np.float32) for each in got)
        for found, expected in zip((out, *grads),
                                   (want_out, want_rows, want_matrix, want_vectors), strict=True):
            np.testing.assert_array_equal(found, expected.astype(np.float32), err_msg=f"layer {layer}")

    # Native `rime.grouped_gmm` `shared_matrix` (row 20922): single `[1, 64, 128]` matrix shared across
    # 3 logical groups with compact `("groups", "columns")` epilogue compiles natively on `sm103` (zero
    # spills, zero declined launches) and its composite decomposition matches exact truth incl. tail rows.
    from kernel_compile import lowered_for

    from dew.nn.kernels import assembled, refusals
    from dew.telemetry.instrumentation import declined_launches

    def rime_call(rows_in, matrix_in, vectors_in):
        hook = Hook(added, (Side(vectors_in, ("groups", "columns")),))
        with generation.chosen(grouped_matmul="rime"):
            return gemm.gemm(rows_in, matrix_in, sizes, epilogue=hook, out_dtype=jnp.float32,
                             precision=jax.lax.Precision.DEFAULT)

    with generation.assumed("sm103"), refusals.scope():
        decomp_out, *decomp_grads = jax.jit(
            lambda r_in, m_in, v_in: (
                (res := jax.vjp(rime_call, r_in, m_in, v_in))[0], *res[1](cotangent))
        )(rows, stack[0], vectors)
        compiled_sm103 = lowered_for(
            rime_call,
            tuple(jax.ShapeDtypeStruct(a.shape, a.dtype) for a in (rows, stack[0], vectors)),
            "sm103").compile()
        sm103_bins = assembled.binaries(compiled_sm103)
    assert not declined_launches(compiled_sm103), declined_launches(compiled_sm103)
    rime_bins = [b for b in sm103_bins if b.kind == "rime"]
    assert any(b.kernel.startswith("rime_gmm_") for b in rime_bins), rime_bins
    assert all(b.frame == 0 and b.registers > 0 for b in rime_bins), rime_bins
    read0 = np.asarray(stack[0, 0], np.float32)
    want_out0 = (np.concatenate([routed @ read0, np.zeros((160 - routed_rows, 128), np.float32)])
                 + np.asarray(vectors)[every_owner])
    want_rows0 = np.concatenate([dy @ read0.T, np.zeros((50, 64), np.float32)])
    want_mat0 = (routed.T @ dy)[None]
    for found, expected in zip(
            (np.asarray(decomp_out, np.float32), *(np.asarray(g, np.float32) for g in decomp_grads)),
            (want_out0, want_rows0, want_mat0, want_vectors), strict=True):
        np.testing.assert_array_equal(found, expected.astype(np.float32), err_msg="rime shared_matrix")


def test_routed_expert_projections_accumulate_their_input_gradient_in_place():
    """The gate and up input gradients stay wide until the routes sum back into tokens.
    The second product can consume the first product's buffer at its last use."""
    from kernel_compile import lowered_for
    from reference_error import with_gradients

    from dew.nn.expert_routes import Gathered
    from dew.nn.moe import gated_experts
    from dew.telemetry import hlo
    from dew.telemetry.instrumentation import element_type

    tokens, routes, experts, width, hidden = 32768, 8, 256, 2048, 768
    rows = tokens * routes
    shape = jax.ShapeDtypeStruct
    bank = shape((experts, width, hidden), jnp.bfloat16)
    args = (shape((tokens, width), jnp.bfloat16), bank, bank, shape((experts, hidden, width), jnp.bfloat16),
            shape((experts,), jnp.int32), shape((rows,), jnp.int32), shape((tokens, routes), jnp.int32),
            shape((rows, width), jnp.bfloat16))

    def project(x, gate, up, down, sizes, order, inverse):
        inputs = Gathered(x, order, None, by_token=inverse)
        return gated_experts(inputs, gate, up, down, sizes, x.dtype, "auto", jax.lax.Precision.DEFAULT,
                             "swiglu", None)

    with generation.chosen(grouped_matmul="rime"), jax.default_matmul_precision("tensorfloat32"):
        compiled = lowered_for(with_gradients(project), args, "sm103").compile()
    module, = hlo.compiled_modules(compiled)
    entry = {op.name: op for op in hlo.instructions(module) if op.entry}
    partials = [op for op in entry.values() if op.custom_call_target == "__rime$kernel"
                and tuple(op.proto.shape.dimensions) == (rows, width)
                and element_type(op.proto.shape) == "f32"
                and any(tuple(entry[name].proto.shape.dimensions) == bank.shape for name in op.operands)]
    # Follow the actual producer edge. Aliasing a copy would still allocate a second full buffer.
    reused = {op.operands[a.operand_index] for op in partials for a in op.proto.output_operand_aliasing}
    wide_f32 = [op for op in entry.values()
                if tuple(op.proto.shape.dimensions) == (rows, width) and element_type(op.proto.shape) == "f32"
                and op.opcode in ("custom-call", "add", "copy")]
    # Under a fused two-bank grouped GEMM, one launch reads both distinct banks into a single wide f32
    # buffer, leaving no second wide partial, add, or copy to alias.
    fused = (len(partials) == 1 and len(wide_f32) == 1
             and len({name for name in partials[0].operands
                      if tuple(entry[name].proto.shape.dimensions) == bank.shape}) == 2)
    assert fused or (reused & {op.name for op in partials}), (
        reused, [(op.name, op.operands) for op in partials], [op.name for op in wide_f32])


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("axes", ["explicit", "explicit-beside-auto", "auto"])
def test_a_pullbacks_rows_split_across_devices_take_the_rows_launch_each_shard_its_own(axes):
    """Rows 16796 and 17491: the prologue pullback's row map (`pulled.launched`) on devices whose axes
    split its operands' rows: an Explicit axis, alone or beside an Auto one, or the public default's Auto
    data axis alone, the rows laid as a call's rows lie (`sharding.rows_on_mesh`: their type's Explicit
    axes and the Auto ones the residual stream's layout lays rows by, `DEFAULT_RULES`): each shard pulls
    back its own rows (`sharding.manual_map`, the grouped row mask split along the rows alone), the route
    Rime's row map, every cotangent bitwise one device's and typed as its operand is; operands an Explicit
    type places apart (the cotangent split, the rows whole) leave the pullback to XLA (None)."""
    from flax import linen as nn
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.mesh import DEFAULT_RULES
    from dew.nn.activations import gated_hook
    from dew.nn.kernels._gemm import pulled

    draw = np.random.default_rng(16799)
    d, gate, up = (jnp.asarray(draw.standard_normal((16, 64)), jnp.bfloat16) for _ in range(3))
    sizes = jnp.asarray([5, 6, 3], jnp.int32)  # two rows past the routed ones

    def pulled_back(d, gate, up):
        return pulled.launched(gated_hook("swiglu"), jnp.bfloat16, d, gate, (up,), sizes)

    devices = np.asarray(jax.devices()[:4])
    mesh, axis = {"explicit": (Mesh(devices[:2], ("fsdp",), axis_types=(AxisType.Explicit,)), "fsdp"),
                  "explicit-beside-auto": (Mesh(devices.reshape(2, 2), ("fsdp", "data"),
                                                axis_types=(AxisType.Explicit, AxisType.Auto)), "fsdp"),
                  "auto": (Mesh(devices[:2], ("data",), axis_types=(AxisType.Auto,)), "data")}[axes]
    with rime_routes("sm90"):
        alone = jax.jit(pulled_back)(d, gate, up)
        rows = NamedSharding(mesh, PartitionSpec(axis, None))
        with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES), generation.routes() as routes:
            split = [jax.device_put(each, rows) for each in (d, gate, up)]
            together = jax.jit(pulled_back)(*split)
            apart = None if axes == "auto" else jax.eval_shape(pulled_back, split[0], gate, up)
    taken = {each.kernel for each in routes if each.choice is generation.Choice.PROLOGUE_PULLBACK}
    assert apart is None and "rime" in taken, (apart, taken)
    for got, want in zip(together, alone, strict=True):
        assert jax.typeof(got).sharding.spec == jax.typeof(split[1]).sharding.spec, jax.typeof(got)
        np.testing.assert_array_equal(np.asarray(got, np.float32), np.asarray(want, np.float32))


@pytest.mark.mesh(devices=8)
def test_a_ragged_products_portable_route_places_its_output_on_an_explicit_mesh():
    """`xla_products.ragged_placement`: JAX infers no placement for a ragged dot, so each states its own.
    Integers, so exact against the unplaced program; the route a fused producer's analysis replays."""
    from dew.distributed.placement import MeshSpec

    rng = np.random.default_rng(23)
    tokens = jnp.asarray(rng.integers(-3, 4, size=(64, 32)), jnp.float32)
    kernel = jnp.asarray(rng.integers(-3, 4, size=(2, 32, 16)), jnp.float32)
    cotangent = jnp.asarray(rng.integers(-3, 4, size=(64, 16)), jnp.float32)

    def products(tokens, cotangent, sizes):
        forward, pull = jax.vjp(lambda t, k: gemm.gemm(t, k, sizes, out_dtype=jnp.float32), tokens, kernel)
        return (forward, *pull(cotangent), gemm.gemm_t(tokens, cotangent, sizes, out_dtype=jnp.float32))

    sizes = jnp.asarray([40, 24], jnp.int32)
    expected = jax.jit(products)(tokens, cotangent, sizes)
    mesh = MeshSpec(explicit=("data",)).build(jax.devices()[:8])
    with jax.set_mesh(mesh):
        rows = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data", None))
        split = jax.jit(products)(jax.device_put(tokens, rows), jax.device_put(cotangent, rows), sizes)
        forward, input_gradient, kernel_gradient, gradient = split
        assert jax.typeof(forward).sharding.spec[0] == "data"
        assert jax.typeof(input_gradient).sharding.spec[0] == "data"
        for whole_sum in (kernel_gradient, gradient):
            assert all(entry is None for entry in jax.typeof(whole_sum).sharding.spec)
        whole = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
        replicated = jax.jit(products)(jax.device_put(tokens, whole), jax.device_put(cotangent, whole), sizes)
    # Only the counts carry the mesh here. Both directions still need an Explicit output placement.
    counted = jax.jit(products)(tokens, cotangent, jax.device_put(sizes, whole))
    for found in (split, replicated, counted):
        for got, want in zip(found, expected, strict=True):
            np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    empty = jax.jit(products)(tokens[:0], cotangent[:0], jnp.zeros((2,), jnp.int32))
    for got, want in zip(empty, (cotangent[:0], tokens[:0], jnp.zeros_like(kernel), jnp.zeros_like(kernel)),
                         strict=True):
        assert got.dtype == want.dtype
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
