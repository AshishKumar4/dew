"""The GEMM template's per-group side operands (`axes.GROUPS`, kernel-templates.md Appendix C row 10):
epilogue bias and prologue scale read at each tile's group; sides of a zero-row product (row 7610)."""


import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import generations
from reference_error import assert_as_exact
from test_gemm_template import DEPTH, ROUTED, ROWS, SEEDS, SIZES, WIDTH, _draw, biased_row

from dew.nn.kernels import gemm, generation
from dew.nn.kernels.templates.hooks import Hook, Side


@pytest.mark.parametrize("generation_name", generations("sm80", "sm90"))
def test_a_per_group_side_operand_and_its_gradient_hold_check_1(generation_name):
    """`Side` on `('groups', 'columns')`, an expert's bias (kernel-templates.md §3, Appendix C row 10),
    its gradient a sum over each group's rows; the side operand's groups axis was refused (row 3642)."""
    sizes = jnp.asarray(SIZES)

    def draw(seed):
        x, w, *_ = _draw(seed)
        rng = np.random.default_rng(seed + 3000)
        return x, w, jnp.asarray(rng.normal(size=(len(SIZES), WIDTH)), jnp.float32)

    def dew(x, w, b):
        def loss(b):
            # The groups axis reaches the hook as rows: each row's tile of its group's bias.
            out = gemm.gemm(x, w, sizes, epilogue=Hook(biased_row, (Side(b, ("groups", "columns")),)),
                            out_dtype=jnp.float32,
                                interpret_on_cpu=True)
            return jnp.sum(out[:ROUTED] ** 2), out
        (_, out), grad = jax.value_and_grad(loss, has_aux=True)(b)
        return out[:ROUTED], grad

    def plain(x, w, b, wide=jnp.float32):
        def loss(b):
            # The matrix in the rows' dtype, as the template multiplies it.
            matrix = w.astype(x.dtype).astype(wide)
            product = jax.lax.ragged_dot(x.astype(wide), matrix, sizes, preferred_element_type=wide)
            out = product + jnp.repeat(b.astype(wide), sizes, axis=0, total_repeat_length=ROWS)
            return jnp.sum(out[:ROUTED] ** 2), out
        (_, out), grad = jax.value_and_grad(loss, has_aux=True)(b)
        return out[:ROUTED], grad

    with generation.assumed(generation_name):
        assert_as_exact(jax.jit(dew), jax.jit(plain), draw, "a per-group bias", seeds=SEEDS,
                        truth_fn=functools.partial(plain, wide=jnp.float64))


@jax.custom_jvp
def _doubled(b):
    return 2 * b


@_doubled.defjvp
def _doubled_jvp(primals, tangents):
    (b,), (db,) = primals, tangents
    return 2 * b, 2 * db


@jax.custom_jvp
def _tripled(acc):
    return 3 * acc


@_tripled.defjvp
def _tripled_jvp(primals, tangents):
    (acc,), (d_acc,) = primals, tangents
    return 3 * acc, 3 * d_acc


def _row_and_depth_scaled(x, r, g):
    return x * r[:, None] * g[None, :]


def test_an_amperes_prologue_reads_its_16_bit_side_vectors_whole():
    """`gemm.gemm`'s prologue `Side` (row 15309: a bf16 depth vector's slice from global memory took no
    whole 32-byte sector); each side read at fp32, rounded to its own dtype before the prologue sees it."""
    from kernel_compile import lowered_for

    draw = np.random.default_rng(71)
    x = jnp.asarray(draw.integers(-3, 4, (128, 128)), jnp.bfloat16)
    w = jnp.asarray(draw.integers(-3, 4, (128, 128)), jnp.bfloat16)
    r = jnp.asarray(draw.integers(-2, 3, (128,)), jnp.bfloat16)
    g = jnp.asarray(draw.integers(-2, 3, (128,)), jnp.bfloat16)

    def product(x, w, r, g):
        prologue = Hook(_row_and_depth_scaled, (Side(r, ('rows',)), Side(g, ('depth',))))
        return gemm.gemm(x, w, prologue=prologue, out_dtype=jnp.float32, interpret_on_cpu=True)

    with generation.chosen(grouped_matmul="mosaic"):
        lowered_for(product, (x, w, r, g), "sm80")
    with generation.assumed("sm80"), generation.chosen(grouped_matmul="xla"):
        expected = jax.jit(product)(x, w, r, g)
    with generation.assumed("sm80"), generation.chosen(grouped_matmul="mosaic"):
        actual = jax.jit(product)(x, w, r, g)
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


@pytest.mark.parametrize(("kernel", "x64", "capable"), [("cutlass", False, False), ("mosaic", False, True),
                                                        ("mosaic", True, False)],
                         ids=["cutlass", "template", "template under x64"])
def test_epilogue_capable_answers_for_the_epilogue_a_call_hands_it(kernel, x64, capable):
    """`gemm.epilogue_capable` over `projections.bias_epilogue`'s `[1, N]` fp32 side: CUTLASS takes none,
    the template takes it, and the template under x64 refuses the product itself: False, not a raise."""
    from dew.nn.kernels.projections import bias_epilogue

    rows = jax.ShapeDtypeStruct((ROWS, DEPTH), jnp.bfloat16)
    matrix = jax.ShapeDtypeStruct((DEPTH, WIDTH), jnp.bfloat16)
    hook = bias_epilogue(jnp.zeros((WIDTH,), jnp.bfloat16), WIDTH, jnp.bfloat16)
    with (jax.enable_x64(new_val=x64), generation.assumed("sm90"), generation.chosen(grouped_matmul=kernel),
          generation.routes() as found):
        assert gemm.epilogue_capable(rows, matrix, out_dtype=jnp.bfloat16, epilogue=hook) is capable
    assert not found


SIDE_EPILOGUES = {
    "summed over its rows": (lambda acc, b: acc + b.sum(axis=0), 2.0),
    "branching on its shape": (lambda acc, b: acc + b if b.shape[0] == 1 else acc + 2 * b, 2.0),
    "of a custom derivative": (lambda acc, b: acc + _doubled(b), 4.0),
}
"""Epilogues of a `[1, width]` side: spread to every row, its sum took every row's copy (row 15193),
a re-call with it spread to every row took the other shape branch (row 15207); a staged replay of
`jax.custom_jvp` bound its equations without their parameters (row 15222)."""


@pytest.mark.parametrize("epilogue", SIDE_EPILOGUES)
def test_a_side_an_epilogue_reads_keeps_its_own_gradient(epilogue):
    """`SIDE_EPILOGUES`: the reverse pass differentiates the program its forward ran, by JAX at the
    hook's own signature, the side never given it at another shape; each column's cotangents read once."""
    read, expected = SIDE_EPILOGUES[epilogue]
    x = jnp.ones((2, 8), jnp.float32)
    w = jnp.ones((8, 4), jnp.float32)
    bias = jnp.zeros((1, 4), jnp.float32)

    def hooked(bias):
        return gemm.gemm(x, w, epilogue=Hook(read, (Side(bias, (None, 'columns')),)), out_dtype=jnp.float32)

    (got,) = jax.vjp(hooked, bias)[1](jnp.ones((2, 4), jnp.float32))
    np.testing.assert_array_equal(np.asarray(got), np.full((1, 4), expected, np.float32))


def test_an_epilogue_of_a_custom_derivative_on_its_accumulator_differentiates_both_paths():
    """`jax.custom_jvp` (`_tripled`) on the epilogue's accumulator: the rows' and matrix's gradients
    through the accumulator's path, the side's through its own (row 15227)."""
    draw = np.random.default_rng(43)
    x = jnp.asarray(draw.integers(-3, 4, (64, 32)), jnp.float32)
    w = jnp.asarray(draw.integers(-3, 4, (32, 16)), jnp.float32)
    bias = jnp.asarray(draw.integers(-3, 4, (1, 16)), jnp.float32)
    dy = jnp.asarray(draw.integers(-3, 4, (64, 16)), jnp.float32)

    def hooked(x, w, bias):
        epilogue = Hook(lambda acc, b: _tripled(acc) + b, (Side(bias, (None, 'columns')),))
        return gemm.gemm(x, w, epilogue=epilogue, out_dtype=jnp.float32)

    def plain(x, w, bias):
        return 3 * (x @ w) + bias

    got = jax.vjp(hooked, x, w, bias)[1](dy)
    want = jax.vjp(plain, x, w, bias)[1](dy)
    for each, expected in zip(got, want, strict=True):
        np.testing.assert_array_equal(np.asarray(each), np.asarray(expected))


@pytest.mark.parametrize(("width", "saved"), [(2048, False), (128, False), (2048, True)])
def test_a_hoppers_hyper_connection_read_runs_one_launch_reading_each_stream_where_it_lies(width, saved):
    """A four-stream hyper-connection's read (`test_gemm_tcgen05._streams_read`, row 16710) lowered for an
    H100: one Mosaic GPU launch, its epilogue reading each stream's tile beside the gates' runs split where
    their registers lie (`wide.split`), each tile's copy at an origin stated a multiple of its width
    (`axes.run_columns`), where Mosaic's layout inference found no layout for a copy of unknown alignment
    and the read ran XLA's program, its gates' `[rows, 4 * width]` product written and read back; at a
    4B's width and at one tile's; its rounded product saved beside its read too (`saved`, a gated site's,
    `wide.Narrowed.saved`)."""
    from kernel_compile import lowered_for
    from test_gemm_tcgen05 import _streams_read

    from dew.nn.kernels.lowered import kernel_calls

    product, shapes = _streams_read(rows=4096, width=width, saved=saved)
    with generation.assumed("sm90"):
        lowered = lowered_for(product, shapes, "sm90")
    assert [call.kind for call in kernel_calls(lowered, unrun=True)] == ["mosaic_gpu"]


@pytest.mark.parametrize(("sizes", "kernel", "devices", "dtype"), [
    (None, "mosaic", 1, jnp.bfloat16), ((128, 128), "mosaic", 1, jnp.bfloat16),
    (None, "xla", 1, jnp.bfloat16), (None, "mosaic", 1, jnp.float32),
    pytest.param(None, None, 2, jnp.bfloat16, marks=pytest.mark.mesh(devices=2)),
    pytest.param((96, 0, 160), None, 2, jnp.bfloat16, marks=pytest.mark.mesh(devices=2))],
    ids=["dense", "grouped", "xla", "fp32 at the highest precision", "dense, its rows split over two devices",
         "grouped, its rows split over two devices"])
def test_a_products_rows_cotangents_consumers_run_in_its_input_gradients_launch(sizes, kernel, devices,
                                                                                 dtype):
    """A product (`gemm.gemm`, an H100's launch interpreted) differentiated through its compile point
    (`dew.jit`): its rows' cotangent's consumers (another contribution added, the sum scaled by its row's
    scale, narrowed) run as its input gradient's epilogue (its pullback hooked, `Realization.hooked`:
    `hooks.RowsCotangent`), its sides read by the cotangent's dimensions they span, a tile and a value a row,
    and compute the step as written (`jax.jit`: the input gradient stored, then its consumers), bit for bit:
    an add then a multiply, which no compiler contracts into one rounding (a multiply then an add, XLA's CPU
    fusion contracts as written and an interpreted epilogue does not). A product XLA runs takes no hook
    (`gemm_route.consumed`): its hook refused, the program kept as written. An fp32 product at the highest
    precision takes them in the one launch forming its operands' bf16 parts (`gemm_route.parts_route`). Its
    rows split over two devices (Auto, no axes stated, the kernel the selector's), each device's launch takes
    its own rows' consumers, its sides split as its rows, a grouped product's over its share of each group
    (`projections.local_sizes`: a group crossing the devices' edge, an empty one): bitwise the step as written
    on one device."""
    import contextlib

    import dew
    from dew.nn.kernels import grouped_matmul, tuning

    bf16, f32 = dtype, jnp.float32
    precision = jax.lax.Precision.HIGHEST if dtype == f32 else None
    keys = jax.random.split(jax.random.key(16062), 5)
    rows, depth, width = 256, 128, 192
    shape = (depth, width) if sizes is None else (len(sizes), depth, width)
    sizes = None if sizes is None else np.array(sizes, np.int32)
    operands = (jax.random.normal(keys[0], (rows, depth), bf16),
                (jax.random.normal(keys[1], shape) / depth ** 0.5).astype(bf16),
                jax.random.normal(keys[2], (rows, width), bf16),
                jax.random.normal(keys[3], (rows, depth), bf16), jax.random.normal(keys[4], (rows,), f32))

    def step(x, w, dy, other, scale):
        _, pull = jax.vjp(lambda x: gemm.gemm(x, w, sizes, out_dtype=bf16, interpret_on_cpu=True,
                                              precision=precision), x)
        (dx,) = pull(dy)
        return ((dx.astype(f32) + other.astype(f32)) * scale[:, None]).astype(bf16)

    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:devices]), ("data",),
                             axis_types=(jax.sharding.AxisType.Auto,))
    named = contextlib.nullcontext() if kernel is None else generation.chosen(grouped_matmul=kernel)
    with generation.assumed("sm90", interpreted=True), named:
        written = jax.jit(step)(*operands)
        with jax.set_mesh(mesh), tuning.seen() as launches:
            split = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data"))
            hooked = dew.jit(step)(*(jax.device_put(each, split) if each.shape[0] == rows else each
                                     for each in operands))
    # The hooked launches: those reading the consumers' two sides (the other contribution, the row scale).
    epilogues = {each.arguments.arguments["tokens"].shape[0] for each in launches
                 if isinstance(each.op, grouped_matmul.MosaicGmm)
                 and len(each.arguments.arguments.get("epilogue_operands", ())) == 2}
    assert epilogues == ({rows // devices} if kernel != "xla" else set()), launches
    np.testing.assert_array_equal(np.asarray(hooked), np.asarray(written))


@pytest.mark.parametrize(("kernel", "split", "trained"), [
    ("mosaic", (), False), pytest.param(None, ("data",), False, marks=pytest.mark.mesh(devices=2)),
    pytest.param(None, ("data",), True, marks=pytest.mark.mesh(devices=2)),
    pytest.param(None, ("fsdp", "sequence"), True, marks=pytest.mark.mesh(devices=4))],
    ids=["one device", "its rows split over two devices", "its rows split, its weight trained",
         "its batch and its sequence split, its weight trained"])
def test_a_decoder_dense_projections_rows_cotangents_consumers_run_in_its_input_gradients_launch(kernel,
                                                                                                split,
                                                                                                trained):
    """A decoder's bf16 `Dense` projection of `[batch, sequence, hidden]` rows (`dew.nn.dense.Dense`, its
    product the template's of the rows viewed `[batch * sequence, hidden]`, `projections.dot_general`)
    differentiated through its compile point (`dew.jit`): its rows' cotangent, shaped back to `[batch,
    sequence, hidden]` before its consumers read it (a residual's contribution added, the sum scaled by its
    row's scale, narrowed), runs them as its input gradient's epilogue, each consumer and side taken through
    the rows' view (`algebra.hooked`), the residual read as it is held and widened in the hook, on an H100's
    launch interpreted, one device's or each device's own rows where a mesh splits the batch, or the batch and
    the sequence both (each side handed the map in the view and merged on each device's own rows), traced as a
    trainer's step traces it (`sharded.layer_scope`: a run's layout, which maps the projection per shard,
    `projections.mapped_shards`, its weight gathered in the map, the kernel the selector's), its input's
    cotangent read through the reverse tying it to its weight's (`derivatives.formed_together`,
    `views.fence`), the weight's gradient too where the step trains it, the hook's read (stored in float32
    there) fenced with it as the cotangent was: bitwise the step as written (`jax.jit`)."""
    import contextlib

    from sharded import layer_scope

    import dew
    from dew.nn import dense
    from dew.nn.kernels import grouped_matmul, tuning

    bf16, f32 = jnp.bfloat16, jnp.float32
    keys = jax.random.split(jax.random.key(17634), 5)
    batch, sequence, depth, width = 2, 128, 128, 192
    layer = dense.Dense(width, use_bias=False, dtype=bf16, param_dtype=bf16)
    operands = (jax.random.normal(keys[0], (batch, sequence, depth), bf16),
                (jax.random.normal(keys[1], (depth, width)) / depth ** 0.5).astype(bf16),
                jax.random.normal(keys[2], (batch, sequence, width), bf16),
                jax.random.normal(keys[3], (batch, sequence, depth), bf16),
                jax.random.normal(keys[4], (batch, sequence), f32))

    def step(x, w, dy, residual, scale):
        if trained:
            _, pull = jax.vjp(lambda x, w: layer.apply({"params": {"kernel": w}}, x), x, w)
            dx, dw = pull(dy)
        else:
            _, pull = jax.vjp(lambda x: layer.apply({"params": {"kernel": w}}, x), x)
            (dx,), dw = pull(dy), None
        read = (dx.astype(f32) + residual.astype(f32)) * scale[..., None]
        # Trained, the read stored in float32: a value the fence holds told from the bf16 cotangent.
        return read.astype(bf16) if dw is None else (read, dw)

    devices = 2 ** len(split)
    names = split or ("data",)
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:devices]).reshape((2,) * len(split) or (1,)), names,
                             axis_types=(jax.sharding.AxisType.Auto,) * len(names))
    named = contextlib.nullcontext() if kernel is None else generation.chosen(grouped_matmul=kernel)
    rows = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(*split))
    placed = tuple(jax.device_put(each, rows) if each.shape[0] == batch else each for each in operands)
    with generation.assumed("sm90", interpreted=True), named:
        written = jax.jit(step)(*operands)
        with jax.set_mesh(mesh), contextlib.nullcontext() if devices == 1 else layer_scope():
            with tuning.seen() as launches:
                hooked = dew.jit(step)(*placed)
            if trained:
                # The weight's gradient summed on each device's rows, then over the devices: as written there.
                written = jax.jit(step)(*placed)
                lowered = dew.jit(step).trace(*placed).lower()
    # The hooked launches: those reading the consumers' two sides (the residual's, the row scale) in the rows'
    # view, a device's rows each.
    epilogues = {each.arguments.arguments["tokens"].shape[0] for each in launches
                 if isinstance(each.op, grouped_matmul.MosaicGmm)
                 and len(each.arguments.arguments.get("epilogue_operands", ())) == 2}
    assert epilogues == {batch * sequence // devices}, launches
    # The residual's contribution read as the step holds it (bf16) and widened in the hook, beside the row
    # scale's fp32: never written widened before the launch reads it.
    hooked_sides = [each.arguments.arguments.get("epilogue_operands", ()) for each in launches
                    if isinstance(each.op, grouped_matmul.MosaicGmm)]
    read = {jnp.dtype(side.dtype) for sides in hooked_sides if len(sides) == 2 for side in sides}
    assert read == {jnp.dtype(bf16), jnp.dtype(f32)}, read
    for got, expected in zip(jax.tree.leaves(hooked), jax.tree.leaves(written), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))
    if trained:
        # What the hook makes (the float32 read, not the bf16 cotangent it reads) leaves its launch fenced
        # with the weight's gradient, as the input's cotangent left the input's gradient
        # (`derivatives.formed_together`): one barrier holding both.
        from test_lowering import _operations

        fences = [op[2] for op in _operations(lowered) if op[0] == "stablehlo.optimization_barrier"]
        assert any(((depth, width), "bf16") in held and ((batch, sequence, depth), "f32") in held
                   for held in fences), fences


@pytest.mark.parametrize("split", [pytest.param(("data",), marks=pytest.mark.mesh(devices=2)),
                                   pytest.param(("data", "sequence"), marks=pytest.mark.mesh(devices=4))],
                         ids=["one map", "a map within a map"])
def test_a_mapped_pullback_returning_its_flat_result_beside_its_view_stores_both_from_its_hooked_launch(
        split):
    """A bf16 product's pullback a manual mesh's map runs on each device's rows (`jax.shard_map`), the map
    returning its input gradient flat (`[rows, depth]`) beside its rows' view (`[batch, sequence, depth]`)
    whose consumers (a residual's contribution added, the sum scaled by its row's scale, narrowed) run as its
    launch's epilogue through the view (`algebra.hooked`), differentiated through its compile point
    (`dew.jit`) on an H100's launch interpreted: the hook stores the flat result too, which the map returns
    from that store (`_Reached.stores_first`), both results bitwise the step as written (`jax.jit`); and so
    within a map over another axis handing both results on as they are, the view and the store its inner
    map's (each map splitting the rows by its own axis, the inner one merging its sides)."""
    import dew
    from dew.nn.kernels import grouped_matmul, tuning

    bf16, f32 = jnp.bfloat16, jnp.float32
    keys = jax.random.split(jax.random.key(17719), 5)
    devices = 2 ** len(split)
    batch, sequence, depth, width = devices, 128, 128, 192
    operands = (jax.random.normal(keys[0], (batch * sequence, depth), bf16),
                (jax.random.normal(keys[1], (depth, width)) / depth ** 0.5).astype(bf16),
                jax.random.normal(keys[2], (batch * sequence, width), bf16),
                jax.random.normal(keys[3], (batch, sequence, depth), bf16),
                jax.random.normal(keys[4], (batch, sequence), f32))
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:devices]).reshape((2,) * len(split)), split,
                             axis_types=(jax.sharding.AxisType.Auto,) * len(split))
    whole = jax.sharding.PartitionSpec()

    def pulled(x, w, dy):
        _, pull = jax.vjp(lambda x: gemm.gemm(x, w, out_dtype=bf16, interpret_on_cpu=True), x)
        (dx,) = pull(dy)
        return dx, dx.reshape(-1, sequence, depth)

    # The innermost map the pullback's, each around it over its own axis, its rows that axis's, each over
    # the mesh the step runs on (`jax.set_mesh`), the inner one's its outer one's manual view of it.
    mapped = pulled
    for axis in reversed(split):
        rows = jax.sharding.PartitionSpec(axis)
        mapped = jax.shard_map(mapped, in_specs=(rows, whole, rows), out_specs=(rows, rows),
                               axis_names={axis})

    def step(x, w, dy, residual, scale):
        flat, viewed = mapped(x, w, dy)
        read = (viewed.astype(f32) + residual.astype(f32)) * scale[..., None]
        return read.astype(bf16), flat

    # The weight whole on each device, every other operand split by its rows over the outer map's axis.
    outer = jax.sharding.PartitionSpec(split[0])
    placed = tuple(jax.device_put(each, jax.sharding.NamedSharding(mesh, whole if at == 1 else outer))
                   for at, each in enumerate(operands))
    chosen = generation.chosen(grouped_matmul="mosaic")
    with generation.assumed("sm90", interpreted=True), chosen, jax.set_mesh(mesh):
        written = jax.jit(step)(*placed)
        with tuning.seen() as launches:
            hooked = dew.jit(step)(*placed)
    epilogues = {each.arguments.arguments["tokens"].shape[0] for each in launches
                 if isinstance(each.op, grouped_matmul.MosaicGmm)
                 and len(each.arguments.arguments.get("epilogue_operands", ())) == 2}
    assert epilogues == {sequence}, launches
    for got, expected in zip(jax.tree.leaves(hooked), jax.tree.leaves(written), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))


def test_a_square_products_consumer_of_both_its_gradients_stays_outside_its_input_gradients_hook():
    """A square bf16 product (`gemm.gemm`, its rows, depth and width alike) differentiated in both operands
    through its compile point (`dew.jit`) on an H100's launch interpreted, a consumer adding its input's
    gradient and its weight's, each widened: the weight's gradient is another result of the input gradient's
    launch, which no hook of it reads (`hooked._hooked`: a side as the launch reads it, past its cast, none
    of the pullback's results), so that consumer runs after the launch and the step computes as written
    (`jax.jit`), bit for bit."""
    import dew

    bf16, f32 = jnp.bfloat16, jnp.float32
    keys = jax.random.split(jax.random.key(17720), 3)
    size = 128
    x = jax.random.normal(keys[0], (size, size), bf16)
    w = (jax.random.normal(keys[1], (size, size)) / size ** 0.5).astype(bf16)
    dy = jax.random.normal(keys[2], (size, size), bf16)

    def step(x, w, dy):
        _, pull = jax.vjp(lambda x, w: gemm.gemm(x, w, out_dtype=bf16, interpret_on_cpu=True), x, w)
        dx, dw = pull(dy)
        return (dx.astype(f32) + dw.astype(f32)).astype(bf16)

    with generation.assumed("sm90", interpreted=True), generation.chosen(grouped_matmul="mosaic"):
        hooked, written = dew.jit(step)(x, w, dy), jax.jit(step)(x, w, dy)
    np.testing.assert_array_equal(np.asarray(hooked), np.asarray(written))


def test_a_gathered_products_fused_matrix_update_leaves_fenced_with_its_rows_cotangent():
    """A gathered grouped product's pullback with both its gradients live whose matrix's update a step writes
    beside it (`w - 0.125 * dw`, an optimizer's): the pass runs the update in the kernel gradient's launch
    (`gemm._matrix_hooked`), and the updated matrix leaves through the one fence the rows' cotangent leaves
    by (`derivatives.with_gradients_formed`: one barrier holding both), so no layer below runs ahead of the
    update (row 17789)."""
    from test_lowering import _operations

    import dew
    from dew.nn.kernels import grouped_matmul, tuning

    rng = np.random.default_rng(17789)
    tokens, routed, depth, width = 96, 192, 128, 128
    x = jnp.asarray(rng.standard_normal((tokens, depth)), jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal((2, depth, width)) / 16, jnp.float32)
    table = jnp.asarray(rng.integers(0, tokens, routed), jnp.int32)
    sizes = jnp.asarray([96, 96], jnp.int32)
    dy = jnp.asarray(rng.standard_normal((routed, width)), jnp.float32)

    def step(x, w, table, sizes, dy):
        def loss(x, w):
            out = gemm.gemm(x, w.astype(jnp.bfloat16), sizes, gather=table, out_dtype=jnp.float32)
            return jnp.sum(out * dy)
        dx, dw = jax.grad(loss, argnums=(0, 1))(x, w)
        return dx, w - 0.125 * dw

    with (generation.assumed("sm90", interpreted=True), generation.chosen(grouped_matmul="mosaic"),
          tuning.seen() as launched):
        lowered = dew.jit(step).trace(x, w, table, sizes, dy).lower()
    updates = [each for each in launched if isinstance(each.op, grouped_matmul.MosaicTgmm)
               and each.arguments.arguments["hooks"].epilogue is not None]
    assert updates, launched
    fences = [op[2] for op in _operations(lowered) if op[0] == "stablehlo.optimization_barrier"]
    assert any(((tokens, depth), "bf16") in held and ((2, depth, width), "f32") in held
               for held in fences), fences
