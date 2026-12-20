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


@pytest.mark.parametrize(("split", "explicit_replicated"), [
    pytest.param(("data",), False, marks=pytest.mark.mesh(devices=2)),
    pytest.param(("data", "sequence"), False, marks=pytest.mark.mesh(devices=4)),
    pytest.param(("data",), True, marks=pytest.mark.mesh(devices=2)),
], ids=["one map", "a map within a map", "Explicit replicated residual"])
def test_a_mapped_pullback_returning_its_flat_result_beside_its_view_stores_both_from_its_hooked_launch(
        split, explicit_replicated):
    """A bf16 product's pullback a manual mesh's map runs on each device's rows (`jax.shard_map`), the map
    returning its input gradient flat (`[rows, depth]`) beside its rows' view (`[batch, sequence, depth]`)
    whose consumers (a residual's contribution added, the sum scaled by its row's scale, narrowed) run as its
    launch's epilogue through the view (`algebra.hooked`), differentiated through its compile point
    (`dew.jit`) on an H100's launch interpreted: the hook stores the flat result too, which the map returns
    from that store (`_Reached.stores_first`), both results bitwise the step as written (`jax.jit`); so
    within a map over another axis handing both results on as they are, the view and the store its inner
    map's (each map splitting the rows by its own axis, the inner one merging its sides); and on an Explicit
    data mesh where the outside residual and scale are replicated, `_held_call` places them via
    `sharding.placed_for_map` for the map's newly manual axes without raising (row 17846)."""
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
    axis_type = jax.sharding.AxisType.Explicit if explicit_replicated else jax.sharding.AxisType.Auto
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:devices]).reshape((2,) * len(split)), split,
                             axis_types=(axis_type,) * len(split))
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

    # The weight whole on each device (and, on Explicit, the outside residual and scale replicated); every
    # other operand split by its rows over the outer map's axis.
    outer = jax.sharding.PartitionSpec(split[0])
    replicated_at = {1, 3, 4} if explicit_replicated else {1}
    placed = tuple(
        jax.device_put(each, jax.sharding.NamedSharding(mesh, whole if at in replicated_at else outer))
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
    if explicit_replicated:
        _check_unreduced_and_reduced_shard_map_specs(mesh, bf16, f32)


def _check_unreduced_and_reduced_shard_map_specs(mesh, bf16, f32) -> None:
    """`algebra.hooked` and `sharding` handle Explicit `PartitionSpec`s carrying non-empty `unreduced` or
    `reduced` axes without raising on `*spec` unpacking (row 17929): semantically local pre-reduction casts
    on `unreduced` outputs hook while keeping post-reduction ops outside the reduction, `reduced` outputs
    and their `reduced` side operands fuse cleanly, and `sharding` helpers preserve `unreduced`, `reduced`,
    and `unreduced_kind`."""
    import dew
    from dew.nn import sharding
    from dew.nn.kernels import grouped_matmul, tuning

    P = jax.sharding.PartitionSpec
    keys = jax.random.split(jax.random.key(17929), 4)
    rows, depth, width = 128, 128, 192

    def split(key, features):
        # Exact fp32 sums in any contraction order (128 terms of at most 127² / 64²).
        # Each shard still rounds to bf16 before the psum, so moving the cast changes the result.
        value = jax.random.randint(key, (rows, features), -127, 128).astype(bf16) / 64
        return jax.device_put(value, jax.sharding.NamedSharding(mesh, P("data", None)))

    x, dy = split(keys[0], depth), split(keys[2], width)
    w = jax.device_put((jax.random.normal(keys[1], (depth, width)) / depth ** 0.5).astype(bf16),
                       jax.sharding.NamedSharding(mesh, P()))
    bias_raw = jax.random.normal(keys[3], (depth, width), f32)
    bias_rep = jax.device_put(bias_raw, jax.sharding.NamedSharding(mesh, P()))
    bias_red = jax.device_put(bias_raw, jax.sharding.NamedSharding(mesh, P(None, None, reduced={"data"})))

    def dw_pull(x_s, w_s, dy_s):
        _, pull = jax.vjp(lambda weight: gemm.gemm(x_s, weight, out_dtype=bf16, interpret_on_cpu=True), w_s)
        return pull(dy_s)[0]

    unreduced_dw = jax.shard_map(dw_pull, in_specs=(P("data", None), P(), P("data", None)),
                                 out_specs=P(None, None, unreduced={"data"}), axis_names={"data"},
                                 check_vma=False)
    reduced_dw = jax.shard_map(dw_pull, in_specs=(P(), P(), P()),
                               out_specs=P(None, None, reduced={"data"}), axis_names={"data"},
                               check_vma=False)
    reduce_dw = jax.shard_map(
        lambda a: jax.lax.psum(a, "data"),
        in_specs=P(None, None, unreduced={"data"}),
        out_specs=P(),
        axis_names={"data"},
        check_vma=False,
    )

    def unreduced_step(x_a, w_a, dy_a, bias_a):
        dw = unreduced_dw(x_a, w_a, dy_a)
        # Pre-psum bf16->f32 cast stays local to each shard and hooks onto the unreduced output;
        # the post-psum bias add must stay strictly after the reduction (never added once per shard).
        return reduce_dw(dw.astype(f32)) + bias_a

    def reduced_step(x_a, w_a, dy_a, bias_a):
        return (reduced_dw(x_a, w_a, dy_a).astype(f32) + bias_a).astype(bf16)

    x_rep = jax.device_put(np.asarray(x), jax.sharding.NamedSharding(mesh, P()))
    dy_rep = jax.device_put(np.asarray(dy), jax.sharding.NamedSharding(mesh, P()))
    chosen = generation.chosen(grouped_matmul="mosaic")
    with generation.assumed("sm90", interpreted=True), chosen, jax.set_mesh(mesh):
        with tuning.seen() as plain:
            ref_unred = jax.jit(unreduced_step)(x, w, dy, bias_rep)
        [summation] = [each.arguments.arguments["exact_sums"] for each in plain
                       if isinstance(each.op, grouped_matmul.MosaicTgmm)]
        with tuning.seen() as unred_launches:
            got_unred = dew.jit(unreduced_step)(x, w, dy, bias_rep)
        unred_hooked = [each for each in unred_launches if isinstance(each.op, grouped_matmul.MosaicTgmm)
                        and each.arguments.arguments["hooks"].epilogue is not None]
        assert unred_hooked and all(
            jnp.dtype(each.arguments.arguments["out_dtype"]) == jnp.dtype(f32)
            and each.arguments.arguments["exact_sums"] == summation
            and not each.arguments.arguments.get("epilogue_operands")
            for each in unred_hooked), unred_launches
        np.testing.assert_array_equal(np.asarray(got_unred), np.asarray(ref_unred))

        ref_red = jax.jit(reduced_step)(x_rep, w, dy_rep, bias_red)
        with tuning.seen() as red_launches:
            got_red = dew.jit(reduced_step)(x_rep, w, dy_rep, bias_red)
        red_hooked = [each for each in red_launches if isinstance(each.op, grouped_matmul.MosaicTgmm)
                      and each.arguments.arguments["hooks"].epilogue is not None]
        assert red_hooked and any(
            len(each.arguments.arguments.get("epilogue_operands", ())) == 1
            for each in red_hooked), red_launches
        np.testing.assert_array_equal(np.asarray(got_red), np.asarray(ref_red))

    assert sharding.spec_partitions(P("seq", unreduced={"data"}), 3) == ("seq", None, None)
    assert sharding.spec_partitions(P(None, "seq", reduced={"data"}), 2) == (None, "seq")
    _check_sharding_reduction_metadata_preserved(f32)


def _check_sharding_reduction_metadata_preserved(f32) -> None:
    """`leading_row`, `whole_along`, `on_shards`, and `gathered_over` preserve `reduced`, `unreduced`, and
    `unreduced_kind` on unrelated axes when updating Explicit `PartitionSpec` partitions (row 17929)."""
    from dew.nn import sharding
    from dew.nn.kernels.generation import compile_only_gpus

    P = jax.sharding.PartitionSpec
    ax = jax.sharding.AxisType.Explicit
    uk_max = jax.sharding.UnreducedKind.max
    mesh2x2 = jax.sharding.Mesh(np.asarray(compile_only_gpus("sm90", 4)).reshape(2, 2), ("seq", "data"),
                                axis_types=(ax, ax))
    mesh3 = jax.sharding.Mesh(np.asarray(compile_only_gpus("sm90", 8)).reshape(2, 2, 2),
                              ("fsdp", "seq", "data"), axis_types=(ax, ax, ax))
    with jax.set_mesh(mesh2x2):
        max_spec = P("seq", None, unreduced={"data"}, unreduced_kind=uk_max)
        stacked_spec = P(None, "seq", None, unreduced={"data"}, unreduced_kind=uk_max)
        a_max = jax.ShapeDtypeStruct((4, 8), f32, sharding=jax.sharding.NamedSharding(mesh2x2, max_spec))
        a_stacked = jax.ShapeDtypeStruct((2, 4, 8), f32,
                                         sharding=jax.sharding.NamedSharding(mesh2x2, stacked_spec))
        lead_out = jax.eval_shape(lambda v: sharding.leading_row(v, (0,)), a_stacked)
        assert lead_out.sharding.spec == max_spec, lead_out
        whole_out = jax.eval_shape(lambda v: sharding.whole_along(v, 0), a_max)
        assert whole_out.sharding.spec == P(None, None, unreduced={"data"}, unreduced_kind=uk_max), whole_out
        shards_out = jax.eval_shape(lambda v: sharding.on_shards(lambda s: s, max_spec, (v,)), a_max)
        assert shards_out.sharding.spec == max_spec, shards_out
    with jax.set_mesh(mesh3):
        w_spec = P(("fsdp", "seq"), None, unreduced={"data"}, unreduced_kind=uk_max)
        w_arr = jax.ShapeDtypeStruct((8, 8), f32, sharding=jax.sharding.NamedSharding(mesh3, w_spec))
        gath_out = jax.eval_shape(lambda v: sharding.gathered_over(v, w_spec, "fsdp"), w_arr)
        assert gath_out.sharding.spec == P("seq", None, reduced={"fsdp"}, unreduced={"data"},
                                           unreduced_kind=uk_max), gath_out
    _check_reduced_spec_consumers(f32, mesh2x2, uk_max)


def _check_reduced_spec_consumers(f32, mesh2x2, uk_max) -> None:
    """Algebra, attention, recurrence, and Mamba spec readers handle `PartitionSpec` with non-empty
    `reduced`/`unreduced` via `spec_partitions`/`with_partitions` without crashing or dropping reduction
    metadata on unrelated axes (row 17983)."""
    from dew.algebra import fusion, leaves
    from dew.nn import attention_masks, scatter, sharding
    from dew.nn.kernels import recurrence_chunk, recurrence_inner
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.mixers import mamba

    P = jax.sharding.PartitionSpec
    NS = jax.sharding.NamedSharding
    auto, exp = jax.sharding.AxisType.Auto, jax.sharding.AxisType.Explicit
    mixed_mesh = jax.sharding.Mesh(np.asarray(compile_only_gpus("sm90", 8)).reshape(2, 2, 2),
                                   ("auto_ax", "seq", "data"), axis_types=(auto, exp, exp))
    with jax.set_mesh(mixed_mesh):
        # 1. algebra/leaves._stated_spec preserves reduced metadata and refuses unreduced specs cleanly on
        # both operand types and Auto sharding_constraint producers.
        red2 = P("seq", None, reduced={"data"})
        a_red2 = jax.ShapeDtypeStruct((4, 8), f32, sharding=NS(mixed_mesh, red2))
        closed_red = jax.make_jaxpr(lambda v: v)(a_red2)
        assert leaves._stated_spec(
            fusion.Index(closed_red.jaxpr), closed_red.jaxpr.invars[0], mixed_mesh
        ) == P("seq", reduced={"data"})
        unred2 = P("seq", None, unreduced={"data"}, unreduced_kind=uk_max)
        a_unred2 = jax.ShapeDtypeStruct((4, 8), f32, sharding=NS(mixed_mesh, unred2))
        closed_unred = jax.make_jaxpr(lambda v: v)(a_unred2)
        assert leaves._stated_spec(
            fusion.Index(closed_unred.jaxpr), closed_unred.jaxpr.invars[0], mixed_mesh) is None
        a_red_auto = jax.ShapeDtypeStruct(
            (4, 8), f32, sharding=NS(mixed_mesh, P(None, None, reduced={"data"})))
        closed_c = jax.make_jaxpr(
            lambda v: jax.lax.with_sharding_constraint(v, NS(mixed_mesh, P("auto_ax", None)))
        )(a_red_auto)
        assert leaves._stated_spec(
            fusion.Index(closed_c.jaxpr), closed_c.jaxpr.outvars[0], mixed_mesh
        ) == P("auto_ax", reduced={"data"})

    with jax.set_mesh(mesh2x2):
        # 2. attention_masks.whole_beside gathers query's sequence split while preserving reduced metadata.
        q_spec = P(None, "seq", None, None, reduced={"data"})
        q_arr = jax.ShapeDtypeStruct((2, 4, 2, 4), f32, sharding=NS(mesh2x2, q_spec))
        k_arr = jax.ShapeDtypeStruct((2, 4, 2, 4), f32, sharding=NS(mesh2x2, q_spec))
        whole_k = jax.eval_shape(lambda q, k: attention_masks.whole_beside(q, k), q_arr, k_arr)
        assert whole_k.sharding.spec == P(None, None, None, None, reduced={"data"}), whole_k

        # 3. sharding.rows_like, recurrence_chunk._mapped_alike, and _rows_local preserve reduced metadata.
        rec_spec = P("seq", None, None, None, reduced={"data"})
        rec_arr = jax.ShapeDtypeStruct((2, 2, 2, 4), f32, sharding=NS(mesh2x2, rec_spec))
        rep_arr = jax.ShapeDtypeStruct((2, 2, 2, 4), f32, sharding=NS(mesh2x2, P()))
        red_rep = jax.ShapeDtypeStruct((2, 2, 2, 4), f32, sharding=NS(mesh2x2, P(reduced={"data"})))
        rows_out = jax.eval_shape(lambda x, like: sharding.rows_like(x, like), red_rep, rec_arr)
        assert rows_out.sharding.spec == rec_spec, rows_out
        mapped_red, mapped_rep = jax.eval_shape(
            lambda a, b: recurrence_chunk._mapped_alike((a, b)), rec_arr, rep_arr)
        assert mapped_red.sharding.spec == rec_spec, mapped_red
        assert mapped_rep.sharding.spec == P("seq", None, None, None), mapped_rep
        row_out = jax.eval_shape(
            lambda a: recurrence_chunk._rows_local(lambda x, y: x, a)(a, a), rec_arr)
        assert row_out.sharding.spec == rec_spec, row_out

        # 4. recurrence_inner.placed_alike preserves reduced metadata on operands.
        aff_arr = jax.ShapeDtypeStruct((2, 1, 4), f32, sharding=NS(mesh2x2, P()))
        (aff_out,), (op_red, op_rep) = jax.eval_shape(
            lambda af, a, b: recurrence_inner.placed_alike((af,), a, b), aff_arr, rec_arr, rep_arr)
        assert aff_out.sharding.spec == P(None, None, None), aff_out
        assert op_red.sharding.spec == rec_spec and op_rep.sharding.spec == P("seq", None, None, None)

        # 5. mamba._readout aligns C's spread with reduced states without raw spec unpacking.
        c_spec = P("seq", None, None, reduced={"data"})
        st_arr = jax.ShapeDtypeStruct((2, 4, 4, 2), f32, sharding=NS(mesh2x2, rec_spec))
        c_arr = jax.ShapeDtypeStruct((2, 4, 2), f32, sharding=NS(mesh2x2, c_spec))
        read_out = jax.eval_shape(lambda st, c: mamba._readout(4, st, c), st_arr, c_arr)
        assert read_out.sharding.spec == P("seq", None, None), read_out

        # 6. scatter.token_placed preserves reduced metadata on values.
        like3 = jax.ShapeDtypeStruct((2, 4, 4), f32, sharding=NS(mesh2x2, P("seq", None, None)))
        val3 = jax.ShapeDtypeStruct(
            (2, 4, 4), f32, sharding=NS(mesh2x2, P(None, None, None, reduced={"data"})))
        placed3 = jax.eval_shape(lambda v, like: scatter.token_placed(v, like), val3, like3)
        assert placed3.sharding.spec == P("seq", None, None, reduced={"data"}), placed3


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
    dy = jnp.asarray(rng.standard_normal((routed, width)), jnp.bfloat16)

    def step(x, w, table, sizes, dy):
        _, pull = jax.vjp(lambda x, w: gemm.gemm(x, w.astype(jnp.bfloat16), sizes, gather=table,
                                                 out_dtype=jnp.bfloat16), x, w)
        dx, dw = pull(dy)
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


def _sm103_tgmm_compiled(fn, operands: tuple):
    """Compile `dew.jit(fn)` and `jax.jit(fn)` directly for `sm103` (keeping `dew.jit` top-level so
    `LOWERED_AS_REWRITTEN` runs), verify zero spills on every Mosaic kernel, and return
    `(dew_outputs, jax_outputs, dew_temp_bytes, jax_temp_bytes)` from compiled HLO."""
    from kernel_compile import compiling_for

    import dew
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.kernels.templates import assembled
    from dew.telemetry.instrumentation import PALLAS, custom_call_kind, hlo_instructions

    def pallas_outputs(executable) -> list[tuple[tuple[int, ...], str]]:
        return [(shape, dtype) for inst in hlo_instructions(executable).values()
                if inst.op == "custom-call" and custom_call_kind(inst.target) in PALLAS
                for shape, dtype in zip(inst.shapes, inst.arrays, strict=True)]

    b300 = jax.sharding.Mesh(compile_only_gpus("sm103", 1), ("data",))
    sharded = jax.sharding.NamedSharding(b300, jax.sharding.PartitionSpec())
    specs = tuple(jax.ShapeDtypeStruct(arr.shape, arr.dtype, sharding=sharded) for arr in operands)
    with compiling_for("sm103", b300), generation.chosen(grouped_matmul="mosaic"):
        dew_exec = dew.jit(fn).trace(*specs).lower().compile()
        jax_exec = jax.jit(fn).trace(*specs).lower().compile()
    entries = assembled.carried_entries(assembled.executable_thunks(dew_exec))
    assert entries and all(not binary.spills for binary, _ in entries), entries
    return (pallas_outputs(dew_exec), pallas_outputs(jax_exec),
            dew_exec.memory_analysis().temp_size_in_bytes, jax_exec.memory_analysis().temp_size_in_bytes)


def test_a_paired_products_shared_matrix_casts_fuse_into_one_gradient_launch_and_never_one_alone():
    """A gathered paired product (`gemm.gemm(paired=, gather=)`, an MoE gate/up projection) differentiated in
    its rows and both `float32` master matrices through `dew.jit`: each matrix gradient's `bf16 -> f32` cast
    (the longest shared side-free prefix before distinct per-matrix moment updates) fuses into the pair's one
    `MosaicTgmm` launch (`hooked._hooked_together`, `ColumnLocal`, row 17770), storing `float32` directly and
    leaving the distinct moment updates outside, bitwise `jax.jit`; where only one matrix has a consumer, the
    pair is left unsplit with no hook epilogue."""
    from kernel_compile import compiling_for
    from test_lowering import _operations

    import dew
    from dew.nn.kernels import grouped_matmul, tuning
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.kernels.lowered import kernel_calls

    bf16, f32 = jnp.bfloat16, jnp.float32
    rows, depth, width, groups = 256, 128, 128, 2
    sizes = np.array([128, 128], np.int32)
    rng = np.random.default_rng(17770)
    gather = jnp.asarray(rng.permutation(rows), jnp.int32)

    def small(shape, dtype):
        return jnp.asarray(rng.integers(-2, 3, shape), dtype)

    operands = (small((rows, depth), bf16), small((groups, depth, width), f32),
                small((groups, depth, width), f32), small((rows, width), bf16), small((rows, width), bf16),
                small((groups, depth, width), f32), small((groups, depth, width), f32))

    def make_step(*, interpret: bool):
        def step(x, gate, up, dy_gate, dy_up, m_gate, m_up):
            _, pull = jax.vjp(lambda x, g, u: gemm.gemm(x, g.astype(bf16), sizes, paired=u.astype(bf16),
                                                        gather=gather, out_dtype=bf16,
                                                        out_dtypes=(bf16, bf16), interpret_on_cpu=interpret),
                              x, gate, up)
            dx, d_gate, d_up = pull((dy_gate, dy_up))
            return dx, m_gate * 0.875 + d_gate * 0.125, m_up * 0.875 + d_up * 0.125

        return step

    step = make_step(interpret=True)

    def make_one_cast(*, interpret: bool):
        def one_cast(x, gate, up, dy_gate, dy_up):
            _, pull = jax.vjp(lambda g, u: gemm.gemm(x, g, sizes, paired=u, gather=gather, out_dtype=bf16,
                                                     out_dtypes=(bf16, bf16), interpret_on_cpu=interpret),
                              gate, up)
            d_gate, d_up = pull((dy_gate, dy_up))
            return d_gate.astype(f32), d_up

        return one_cast

    one_cast_interp = make_one_cast(interpret=True)
    with generation.assumed("sm90", interpreted=True), generation.chosen(grouped_matmul="mosaic"):
        with tuning.seen() as launches:
            hooked = dew.jit(step)(*operands)
        written = jax.jit(step)(*operands)
        bf16_ops = (operands[0], operands[1].astype(bf16), operands[2].astype(bf16), operands[3], operands[4])
        with tuning.seen() as alone_launches:
            alone_hooked = dew.jit(one_cast_interp)(*bf16_ops)
        alone_written = jax.jit(one_cast_interp)(*bf16_ops)
    tgmms = [launch.arguments.arguments for launch in launches
             if isinstance(launch.op, grouped_matmul.MosaicTgmm)]
    fused = [args for args in tgmms if args.get("beside") and args["hooks"].epilogue is not None]
    assert fused, tgmms
    assert all(str(jnp.dtype((args["hooks"].out_dtypes or (args["out_dtype"],))[0])) == "float32"
               for args in fused), fused
    for got, expected in zip(hooked, written, strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))
    alone_tgmms = [launch.arguments.arguments for launch in alone_launches
                   if isinstance(launch.op, grouped_matmul.MosaicTgmm)]
    assert any(args.get("beside") and args["hooks"].epilogue is None for args in alone_tgmms), alone_tgmms
    assert not any(args.get("beside") and args["hooks"].epilogue is not None
                   for args in alone_tgmms), alone_tgmms
    dew_outs, jax_outs, _, _ = _sm103_tgmm_compiled(make_step(interpret=False), operands)
    assert dew_outs.count(((groups, depth, width), "f32")) == 2, dew_outs
    assert ((groups, depth, width), "bf16") not in dew_outs, dew_outs
    assert jax_outs.count(((groups, depth, width), "bf16")) == 2, jax_outs

    b300 = jax.sharding.Mesh(compile_only_gpus("sm103", 1), ("data",))
    alone_specs = tuple(jax.ShapeDtypeStruct(arr.shape, arr.dtype) for arr in bf16_ops)
    with compiling_for("sm103", b300), generation.chosen(grouped_matmul="mosaic"):
        alone_lowered = dew.jit(make_one_cast(interpret=False)).trace(*alone_specs).lower()
    alone_calls = [call.name.split("__")[0] for call in kernel_calls(alone_lowered, unrun=True)
                   if "tgmm" in call.name.lower()]
    assert len(alone_calls) == 1, alone_calls
    alone_converts = [op for op in _operations(alone_lowered) if op[0] == "stablehlo.convert"
                      and any(shape == (groups, depth, width) for shape, _ in op[2])
                      and any(dtype == "f32" for _, dtype in op[3])]
    assert len(alone_converts) == 1, alone_converts
    for got, expected in zip(alone_hooked, alone_written, strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))


@pytest.mark.mesh(devices=2)
def test_side_by_side_unequal_width_matrix_consumers_fuse_via_column_local_and_respect_nonunit_psum():
    """Unequal-width matrices side by side (`gemm.gemm(beside=)`, GQA widths 128/64/64) differentiated
    through `dew.jit` on flat spans, wrapped calls (`_held_pullback`), and a `derivatives.formed_together`
    fence: matching side-free entrywise chains (`bf16 -> f32`, literal scale) fuse into one `ColumnLocal`
    `MosaicTgmm` launch storing `float32` (row 17770), bitwise `jax.jit` (and verified on `sm103` AOT without
    residual `bf16 -> f32` weight casts); a 2-device `shard_map` `psum` over `bf16` gradients is never crossed
    by an outer `float32` cast."""
    from test_lowering import _operations

    import dew
    from dew.nn import derivatives
    from dew.nn.kernels import grouped_matmul, tuning

    bf16, f32 = jnp.bfloat16, jnp.float32
    rows, depth = 256, 128
    rng = np.random.default_rng(17771)

    def small(shape, dtype):
        return jnp.asarray(rng.integers(-2, 3, shape), dtype)

    x = small((rows, depth), bf16)
    wq, wk, wv = small((depth, 128), f32), small((depth, 64), f32), small((depth, 64), f32)
    dq, dk, dv = small((rows, 128), bf16), small((rows, 64), bf16), small((rows, 64), bf16)

    def make_flat_step(*, interpret: bool):
        def flat_step(x, wq, wk, wv, dq, dk, dv):
            def fwd(x, q, k, v):
                x, (qb, kb, vb) = derivatives.formed_together(
                    x, (q.astype(bf16), k.astype(bf16), v.astype(bf16)))
                return gemm.gemm(x, qb, beside=(kb, vb), out_dtype=bf16, interpret_on_cpu=interpret)

            _, pull = jax.vjp(fwd, x, wq, wk, wv)
            dx, gq, gk, gv = pull((dq, dk, dv))
            return dx, gq * 0.5, gk * 0.5, gv * 0.5

        return flat_step

    flat_step = make_flat_step(interpret=True)

    with generation.assumed("sm90", interpreted=True), generation.chosen(grouped_matmul="mosaic"):
        with tuning.seen() as launches:
            hooked = dew.jit(flat_step)(x, wq, wk, wv, dq, dk, dv)
        written = jax.jit(flat_step)(x, wq, wk, wv, dq, dk, dv)
    fused = [launch.arguments.arguments for launch in launches
             if isinstance(launch.op, grouped_matmul.MosaicTgmm)
             and len(launch.arguments.arguments.get("beside") or ()) == 2
             and launch.arguments.arguments["hooks"].epilogue is not None]
    assert fused, launches
    assert all(str(jnp.dtype((args["hooks"].out_dtypes or (args["out_dtype"],))[0])) == "float32"
               for args in fused), fused
    for got, expected in zip(hooked, written, strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))

    dew_outs, jax_outs, dew_temp, jax_temp = _sm103_tgmm_compiled(
        make_flat_step(interpret=False), (x, wq, wk, wv, dq, dk, dv))
    assert dew_outs.count(((1, depth, 128), "f32")) == 1 and dew_outs.count(((1, depth, 64), "f32")) == 2, (
        dew_outs)
    assert ((1, depth, 128), "bf16") not in dew_outs and ((1, depth, 64), "bf16") not in dew_outs, dew_outs
    assert jax_outs.count(((1, depth, 128), "bf16")) == 1 and jax_outs.count(((1, depth, 64), "bf16")) == 2, (
        jax_outs)
    assert dew_temp <= jax_temp, (dew_temp, jax_temp)

    # Unit-axis shard_map (`_held_pullback` + `_held_call`): outer bf16->f32 casts fuse across unit psum.
    one = jax.sharding.Mesh(np.asarray(jax.devices()[:1]), ("data",),
                            axis_types=(jax.sharding.AxisType.Auto,))
    whole, split = jax.sharding.PartitionSpec(), jax.sharding.PartitionSpec("data")

    def mapped_fwd(x, q, k):
        return gemm.gemm(x, q, beside=(k,), out_dtype=bf16, interpret_on_cpu=True)

    def mapped_step(mapped):
        def step(x, wq, wk, dq, dk):
            _, pull = jax.vjp(lambda q, k: mapped(x, q.astype(bf16), k.astype(bf16)), wq, wk)
            return pull((dq, dk))

        return step

    unit_map = jax.shard_map(mapped_fwd, mesh=one, in_specs=(split, whole, whole),
                             out_specs=(split, split), axis_names={"data"})
    unit_step = mapped_step(unit_map)

    with generation.assumed("sm90", interpreted=True), generation.chosen(grouped_matmul="mosaic"):
        with jax.set_mesh(one), tuning.seen() as unit_launches:
            unit_hooked = dew.jit(unit_step)(x, wq, wk, dq, dk)
        with jax.set_mesh(one):
            unit_written = jax.jit(unit_step)(x, wq, wk, dq, dk)
    unit_fused = [launch.arguments.arguments for launch in unit_launches
                  if isinstance(launch.op, grouped_matmul.MosaicTgmm)
                  and launch.arguments.arguments.get("beside")
                  and launch.arguments.arguments["hooks"].epilogue is not None]
    assert unit_fused, [(type(launch.op).__name__, bool(launch.arguments.arguments.get("beside")),
                         launch.arguments.arguments["hooks"].epilogue is not None
                         if "hooks" in launch.arguments.arguments else None) for launch in unit_launches]
    for got, expected in zip(unit_hooked, unit_written, strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))

    # Non-unit 2-device shard_map psum in bf16 must NOT be crossed by an outer bf16->f32 cast.
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:2]), ("data",),
                             axis_types=(jax.sharding.AxisType.Auto,))
    sharded = jax.shard_map(mapped_fwd, mesh=mesh, in_specs=(split, whole, whole),
                            out_specs=(split, split), axis_names={"data"})
    sharded_step = mapped_step(sharded)

    x_s = jax.ShapeDtypeStruct(x.shape, bf16, sharding=jax.sharding.NamedSharding(mesh, split))
    dq_s = jax.ShapeDtypeStruct(dq.shape, bf16, sharding=jax.sharding.NamedSharding(mesh, split))
    dk_s = jax.ShapeDtypeStruct(dk.shape, bf16, sharding=jax.sharding.NamedSharding(mesh, split))
    wq_s = jax.ShapeDtypeStruct(wq.shape, f32, sharding=jax.sharding.NamedSharding(mesh, whole))
    wk_s = jax.ShapeDtypeStruct(wk.shape, f32, sharding=jax.sharding.NamedSharding(mesh, whole))
    with (generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"),
          jax.set_mesh(mesh), tuning.seen() as sharded_launches):
        sharded_lowered = dew.jit(sharded_step).trace(x_s, wq_s, wk_s, dq_s, dk_s).lower()
    sharded_tgmms = [launch.arguments.arguments for launch in sharded_launches
                     if isinstance(launch.op, grouped_matmul.MosaicTgmm)]
    assert sharded_tgmms and all(args["hooks"].epilogue is None for args in sharded_tgmms), sharded_tgmms
    kept_converts = [op for op in _operations(sharded_lowered) if op[0] == "stablehlo.convert"
                     and any(shape in ((depth, 128), (depth, 64)) for shape, _ in op[2])
                     and any(dtype == "f32" for _, dtype in op[3])]
    assert len(kept_converts) == 2, kept_converts


def test_partially_frozen_side_by_side_live_cohorts_and_xla_metadata_consumers():
    """On a partially frozen side-by-side QKV product, hooking follows the live gradient cohort: a single live
    matrix (whether Q at index 0 or K at index 1) fuses its cast and sided moment update into one `MosaicTgmm`
    launch without splitting anything, and a 2-of-3 live subset (Q+K with V frozen) co-hooks into one
    side-by-side launch; a direct entrywise consumer carrying `set_xla_metadata` on one gradient is never
    replayed without its metadata in either single-matrix or co-hooked launches."""
    from jax.experimental.xla_metadata import set_xla_metadata

    import dew
    from dew.nn.kernels import grouped_matmul, tuning

    bf16, f32 = jnp.bfloat16, jnp.float32
    rows, depth = 256, 128
    rng = np.random.default_rng(17772)

    def small(shape, dtype):
        return jnp.asarray(rng.integers(-2, 3, shape), dtype)

    x = small((rows, depth), bf16)
    wq, wk, wv = small((depth, 128), f32), small((depth, 64), f32), small((depth, 64), f32)
    dq, dk, dv = small((rows, 128), bf16), small((rows, 64), bf16), small((rows, 64), bf16)
    mq, mk = small((depth, 128), f32), small((depth, 64), f32)

    def only_q(x, q, k, v, dq, dk, dv, m):
        _, pull = jax.vjp(lambda q: gemm.gemm(x, q.astype(bf16), beside=(k, v), out_dtype=bf16,
                                              interpret_on_cpu=True), q)
        (gq,) = pull((dq, dk, dv))
        return m * 0.875 + gq * 0.125

    def only_k(x, q, k, v, dq, dk, dv, m):
        _, pull = jax.vjp(lambda k: gemm.gemm(x, q, beside=(k.astype(bf16), v), out_dtype=bf16,
                                              interpret_on_cpu=True), k)
        (gk,) = pull((dq, dk, dv))
        return m * 0.875 + gk * 0.125

    def q_and_k(x, q, k, v, dq, dk, dv):
        _, pull = jax.vjp(lambda q, k: gemm.gemm(x, q.astype(bf16), beside=(k.astype(bf16), v),
                                                 out_dtype=bf16, interpret_on_cpu=True), q, k)
        gq, gk = pull((dq, dk, dv))
        return gq * 0.5, gk * 0.5

    def aux_qk_loss(x, q, k, v, dq, dk):
        def loss(x, q, k, v):
            yq, yk, _yv = gemm.gemm(x, q.astype(bf16), beside=(k.astype(bf16), v.astype(bf16)),
                                    out_dtype=bf16, interpret_on_cpu=True)
            return jnp.sum(yq * dq) + jnp.sum(yk * dk)

        dx, gq, gk, gv = jax.grad(loss, argnums=(0, 1, 2, 3))(x, q, k, v)
        return dx, gq * 0.5, gk * 0.5, gv * 0.5

    def dce_dropped_v(x, q, k, v, dq, dk, dv):
        _, pull = jax.vjp(lambda q, k, v: gemm.gemm(x, q.astype(bf16),
                                                    beside=(k.astype(bf16), v.astype(bf16)),
                                                    out_dtype=bf16, interpret_on_cpu=True), q, k, v)
        gq, gk, _gv = pull((dq, dk, dv))
        return gq * 0.5, gk * 0.5

    def marked_second(x, q, k, dq, dk):
        _, pull = jax.vjp(lambda q, k: gemm.gemm(x, q, beside=(k,), out_dtype=bf16,
                                                 interpret_on_cpu=True), q, k)
        gq, gk = pull((dq, dk))
        with set_xla_metadata(no_contract="1"):
            gk_f32 = gk.astype(f32)
        return gq.astype(f32), gk_f32

    with generation.assumed("sm90", interpreted=True), generation.chosen(grouped_matmul="mosaic"):
        for label, fn, args, expect_beside in (
            ("only_q", only_q, (x, wq, wk.astype(bf16), wv.astype(bf16), dq, dk, dv, mq), False),
            ("only_k", only_k, (x, wq.astype(bf16), wk, wv.astype(bf16), dq, dk, dv, mk), False),
            ("q_and_k", q_and_k, (x, wq, wk, wv.astype(bf16), dq, dk, dv), True),
            ("aux_qk_loss", aux_qk_loss, (x, wq, wk, wv, dq, dk), True),
            ("dce_dropped_v", dce_dropped_v, (x, wq, wk, wv, dq, dk, dv), True),
        ):
            with tuning.seen() as launches:
                got = dew.jit(fn)(*args)
            want = jax.jit(fn)(*args)
            fused = [each.arguments.arguments for each in launches
                     if isinstance(each.op, grouped_matmul.MosaicTgmm)
                     and each.arguments.arguments["hooks"].epilogue is not None
                     and bool(each.arguments.arguments.get("beside")) == expect_beside]
            assert fused, (label, launches)
            for one, other in zip(jax.tree.leaves(got), jax.tree.leaves(want), strict=True):
                np.testing.assert_array_equal(np.asarray(one), np.asarray(other), err_msg=label)

        with tuning.seen() as marked_launches:
            marked_lowered = dew.jit(marked_second).trace(
                x, wq.astype(bf16), wk.astype(bf16), dq, dk).lower()
    from dew.nn.kernels.lowered import frontend_attributes, read_operations

    marked_tgmms = [each.arguments.arguments for each in marked_launches
                    if isinstance(each.op, grouped_matmul.MosaicTgmm)]
    assert marked_tgmms and all(args["hooks"].epilogue is None for args in marked_tgmms), marked_tgmms
    marked_ops = read_operations(
        marked_lowered,
        lambda op: op.name if frontend_attributes(op).get("no_contract") == "1" else None,
    )
    assert "stablehlo.convert" in marked_ops, marked_ops


def _interpolated(acc, tables, weights, shares, *values):
    """An epilogue reading packed tables held whole (`axes.WHOLE_AXIS`): each source's table each row's
    interpolation of its knots' (`tables[knot * sources + source]`, a value a column, weighed by
    `weights[knot]`, a value a row), times its share (`shares[source]`) of its value tile, added to the
    product: an adapted read's bias term (row 17943), each held side the tuple of its entries."""
    sources = len(values)
    out = acc
    for source, value in enumerate(values):
        mixed = sum(weight[:, None] * tables[knot * sources + source][None, :]
                    for knot, weight in enumerate(weights))
        out = out + shares[source][:, None] * (1.0 + mixed) * value
    return out


def _entries_joined(acc, tables, more):
    """A hook reading two whole sides' entries as one tuple (`tables + more`), each entry weighted by its
    place in it: their entries handed as arrays, their sum raises."""
    return acc + sum((place + 1) * entry for place, entry in enumerate(tables + more))


def _first_table_centred(acc, tables):
    """A hook adding its first table to each row and taking off the row's largest value: a hook reading its
    whole row, which no fragment of its columns computes."""
    out = acc + tables[0]
    return out - jnp.max(out, axis=-1, keepdims=True)


def _interpolation_drawn(seed: int, *, depth: int = 64, scaled: bool = False) -> tuple:
    """An interpolation's operands (`_interpolated`'s), small integers: 256 rows of `depth` into 256
    columns, its packed tables of three knots of two sources, each row's knot weights and sources' shares (a
    row's scale `[rows, 1]` beside them where `scaled`, `_scaled_interpolated`'s), its sources' values, and a
    cotangent of its output."""
    rows, width, knots, sources = 256, 256, 3, 2
    draw = np.random.default_rng(seed)

    def drawn(low, high, shape):
        return jnp.asarray(draw.integers(low, high, shape), jnp.float32)

    x = drawn(-2, 3, (rows, depth)).astype(jnp.bfloat16)
    w = drawn(-2, 3, (depth, width)).astype(jnp.bfloat16)
    sides = (drawn(-2, 3, (knots * sources, width)), drawn(0, 3, (knots, rows)),
             drawn(-2, 3, (sources, rows)), *((drawn(1, 3, (rows, 1)),) if scaled else ()),
             *(drawn(-3, 4, (rows, width)) for _ in range(sources)))
    return x, w, sides, drawn(-2, 3, (rows, width))


def _interpolation_plain(x, w, fn):
    """The plain program of `fn` (`_interpolated`'s or `_scaled_interpolated`'s) on `x @ w`, its packed
    sides' entries as tuples."""
    def plain(tables, weights, shares, *rest):
        acc = jnp.dot(x.astype(jnp.float32), w.astype(jnp.float32))
        return fn(acc, tuple(tables), tuple(weights), tuple(shares), *rest)

    return plain


def _interpolation_pulled(fn, sides: tuple, cotangent) -> tuple:
    """`fn`'s output at `sides` and its pullback of `cotangent`."""
    out, pull = jax.vjp(fn, *sides)
    return out, pull(cotangent)


@pytest.mark.parametrize("generation_name", generations("sm80", "sm90", "sm100"))
def test_an_epilogues_sides_held_whole_reach_it_entry_by_entry_and_differentiate_as_their_slices(
        generation_name):
    """A product's epilogue reading an interpolation's packed tables (`[knots * sources, columns]` on
    `('whole', 'columns')`) and each row's knot weights and sources' shares (`[knots, rows]`,
    `[sources, rows]` on `('whole', 'rows')`), each staged whole beside its tile (`axes.WHOLE_AXIS`) and
    taken entry by entry (`axes.entries`) by a hook declaring each row and column its own: its launch,
    interpreted on the GPU named (a B200's tile read out in two chunks, its tables in two stagings,
    `Tiles.side_slots`), stores exactly the plain program's output of these small integers, and its
    gradients of the tables, weights, shares and values are the plain program's, each entry's cotangent its
    slice's."""
    from dew.nn.kernels import grouped_matmul, tuning
    from dew.nn.kernels.templates.gemm import tiling
    from dew.nn.kernels.templates.gemm.hooks import ColumnLocal

    x, w, sides, cotangent = _interpolation_drawn(17972)
    pinned = {} if generation_name != "sm100" else {
        grouped_matmul.MosaicGmm: tiling.Tiles(128, 128, 64, 2, 1, family="tcgen05", side_slots=2)}

    def dew(tables, weights, shares, *values):
        hook = Hook(ColumnLocal(_interpolated, rows_local=True), (
            Side(tables, ("whole", "columns")), Side(weights, ("whole", "rows")),
            Side(shares, ("whole", "rows")), *(Side(value, ("rows", "columns")) for value in values)))
        with generation.chosen(grouped_matmul="mosaic"), tuning.pinned(pinned):
            return gemm.gemm(x, w, None, epilogue=hook, out_dtype=jnp.float32, interpret_on_cpu=True)

    with generation.assumed(generation_name), tuning.seen() as launches:
        got = _interpolation_pulled(dew, sides, cotangent)
    assert any(isinstance(each.op, grouped_matmul.MosaicGmm) for each in launches), launches
    want = _interpolation_pulled(_interpolation_plain(x, w, _interpolated), sides, cotangent)
    for found, expected in zip(jax.tree.leaves(got), jax.tree.leaves(want), strict=True):
        np.testing.assert_array_equal(np.asarray(found), np.asarray(expected))
    with pytest.raises(ValueError):
        gemm.gemm(x, w, None, epilogue=Hook(_interpolated, (Side(sides[1].T, ("rows", "whole")),)),
                  out_dtype=jnp.float32)


def _scaled_interpolated(acc, tables, weights, shares, scale, *values):
    """`_interpolated` scaled by a row's value of an ordinary side of a dimension of one (`[rows, 1]`)."""
    return _interpolated(acc, tables, weights, shares, *values) * scale


@pytest.mark.parametrize(("name", "route"), [("sm100", "xla"), ("sm100", "mosaic"), ("sm80", "mosaic")])
def test_a_hook_reading_a_whole_side_and_its_whole_row_runs_on_every_route(name, route):
    """A grouped product's hook adding its packed tables' first entry (`Side(tables, ('whole', 'columns'))`)
    and taking off each row's largest value (`_first_table_centred`), declaring nothing, on a B200 whose
    call names XLA's program or Mosaic's launch, and an A100's naming Mosaic's: its binding traces the
    side's entries through its whole program's restriction (`locality.bound`, `_entries_regrouped`), which
    no fragment computes, so the hook is handed off whole after the launch's unfused product, the launch
    bound and qualified as the bare product, with exactly the plain
    program's output, where binding the launch refused the hook before either route was chosen, and an
    A100 refused every tile of the side it no longer reads (row 18021)."""
    from dew.nn.kernels.templates.gemm import hooks, quantized

    draw = np.random.default_rng(18021)
    x = jnp.asarray(draw.integers(-2, 3, (256, 64)), jnp.bfloat16)
    w = jnp.asarray(draw.integers(-2, 3, (2, 64, 128)), jnp.bfloat16)
    tables = jnp.asarray(draw.integers(-3, 4, (6, 128)), jnp.float32)
    sizes = jnp.asarray([100, 156], jnp.int32)
    hook = Hook(_first_table_centred, (Side(tables, ("whole", "columns")),))
    summed = hooks.StatedEpilogue(_first_table_centred, (), out_forms=(
        quantized.Form(32, transposed=True, summed=True),))
    order = jnp.asarray(draw.permutation(256), jnp.int32)

    def reduced(lhs):
        return gemm.gemm(lhs, w, sizes, epilogue=Hook(summed, hook.sides), out_dtype=jnp.float32,
                         scatter=order, interpret_on_cpu=True)

    with generation.assumed(name), generation.chosen(grouped_matmul=route):
        got = gemm.gemm(x, w, sizes, epilogue=hook, out_dtype=jnp.float32, interpret_on_cpu=True)
        partials, pull = jax.vjp(reduced, x)
        weights = jnp.asarray(draw.integers(-2, 3, (4, 256)), jnp.float32)
        (dx,) = pull(weights)
    acc = jax.lax.ragged_dot(x.astype(jnp.float32), w.astype(jnp.float32), sizes)
    expected = np.asarray(_first_table_centred(acc, tuple(tables)))
    np.testing.assert_array_equal(got, expected)
    np.testing.assert_array_equal(partials[:, order], expected.reshape(256, 4, 32).sum(axis=-1).T)

    def reference(lhs):
        full = jax.lax.ragged_dot(lhs.astype(jnp.float32), w.astype(jnp.float32), sizes)
        terms = _first_table_centred(full, tuple(tables)).reshape(256, 4, 32)
        return jnp.sum(terms.sum(-1) * weights[:, order].T)

    np.testing.assert_array_equal(dx, jax.grad(reference)(x))


@pytest.mark.parametrize(("chip", "n"), [("sm80", 2), ("sm103", 257)])
def test_a_whole_column_side_crosses_the_copy_boundary_in_one_launch(chip, n):
    """Each table is read at its own entry, including the first after a full TMA box."""
    from dew.nn.kernels import grouped_matmul, tuning
    from dew.nn.kernels.templates.gemm.hooks import ColumnLocal

    def add(acc, entries):
        return acc + entries[0] + entries[-1]

    x = jnp.ones((256, 128), jnp.bfloat16)
    w = jnp.ones((128, 64), jnp.bfloat16)
    table = jnp.arange(n * 64, dtype=jnp.float32).reshape(n, 64)
    hook = Hook(ColumnLocal(add, rows_local=True), (Side(table, ("whole", "columns")),))
    with generation.assumed(chip), generation.chosen(grouped_matmul="mosaic"), tuning.seen() as seen:
        y = gemm.gemm(x, w, None, epilogue=hook, out_dtype=jnp.float32, interpret_on_cpu=True)
    assert any(isinstance(each.op, grouped_matmul.MosaicGmm)
               and each.arguments.arguments["hooks"].epilogue is not None for each in seen)
    np.testing.assert_array_equal(y, jnp.broadcast_to(128 + table[0] + table[-1], y.shape))

    from dew.nn.kernels.templates import axes
    from dew.nn.kernels.templates.gemm import allocations, linear_ce, pricing, syrk

    [call] = [each for each in seen if isinstance(each.op, grouped_matmul.MosaicGmm)]
    tile = call.config
    family = pricing.family_of(tile, x.dtype, generation.gpu_target(chip))
    plan = allocations.gmm_allocations(
        tile, family, dtype=x.dtype, rhs_dtype=w.dtype, transpose_rhs=False,
        prologue_axes=(), prologue_dtypes=(), epilogue_axes=((axes.whole_axis(n), 'columns'),),
        epilogue_dtypes=(table.dtype,), dtypes=(y.dtype,))
    gradient = allocations.tgmm_allocations(
        tile, family, lhs_dtype=x.dtype, rhs_dtype=w.dtype, out_dtype=y.dtype,
        prologue_axes=(('depth',),), prologue_dtypes=(table.dtype,),
        epilogue_axes=(('columns',),), epilogue_dtypes=(table.dtype,))
    loss = linear_ce.linear_ce_allocations(tile, family, dtype=x.dtype, transpose_rhs=True, has_bias=True)
    gram = syrk.syrk_allocations(tile, family, dtype=x.dtype, out_dtype=y.dtype,
                                 transpose=False, polynomial=True)
    signals = [*plan.staged[1], *gradient.staged[1], *gradient.staged[3], *loss.staged[1], *gram.staged[1]]
    assert len(signals) == 6 and all((value is None) == (chip == "sm80") for value in signals)


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("case", ["its tables split on a mesh axis", "no depth",
                                  "beside a side of a dimension of one"])
def test_whole_sides_reach_every_route_as_their_entries(case):
    """The interpolation of `_interpolated` (row 17972's review): its packed tables placed split on an
    Explicit axis along their whole axis, its entries taken off one gather of it on XLA's program and its
    derivatives (`sharding.whole_along`, where indexing the split axis raised); a call of no depth, its hook
    on zero accumulators joining two whole sides' entries into one tuple (`_entries_joined`), handed them as
    every route hands them (`axes.entries`), where a launch's outputs of no depth handed the arrays; or a
    declared hook beside an ordinary side of a dimension of one (`[rows, 1]` on `('rows', None)`), bound as
    declared on a B200's launch, interpreted, that dimension given back as one (`locality._ones_restored`),
    where its broadcast refused the whole side. Each exactly the plain program's, its gradients too."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    from dew.nn.kernels.templates.gemm import mosaic_gpu, tiling
    from dew.nn.kernels.templates.gemm.hooks import ColumnLocal

    scaled = case == "beside a side of a dimension of one"
    x, w, sides, cotangent = _interpolation_drawn(17973, depth=0 if case == "no depth" else 64, scaled=scaled)
    fn = _scaled_interpolated if scaled else _interpolated
    axes_of = (("whole", "columns"), ("whole", "rows"), ("whole", "rows"),
               *((("rows", None),) if scaled else ()), ("rows", "columns"), ("rows", "columns"))

    def dew(*operands, fn=fn, axes_of=axes_of):
        hook = Hook(ColumnLocal(fn, rows_local=True), tuple(map(Side, operands, axes_of)))
        return gemm.gemm(x, w, None, epilogue=hook, out_dtype=jnp.float32, interpret_on_cpu=True)

    want = _interpolation_pulled(_interpolation_plain(x, w, fn), sides, cotangent)
    if case == "its tables split on a mesh axis":
        mesh = Mesh(np.asarray(jax.devices()[:2]), ("fsdp",), axis_types=(AxisType.Explicit,))
        with jax.set_mesh(mesh), generation.assumed("sm100"), generation.chosen(grouped_matmul="xla"):
            split = jax.device_put(sides[0], NamedSharding(mesh, PartitionSpec("fsdp", None)))
            got = _interpolation_pulled(jax.jit(dew), (split, *sides[1:]), cotangent)
    elif case == "no depth":
        # XLA's program (a call of no depth launches no tile, `grouped_matmul`'s `extents`), and a launch's
        # own outputs of no depth (`mosaic_gpu._no_depth_outputs`): its hook's on zero accumulators, the
        # tables' six entries and the shares' two (their rows as many as the columns) joined.
        joined, joined_axes = (sides[0], sides[2]), (("whole", "columns"), ("whole", "columns"))
        joined_dew = functools.partial(dew, fn=_entries_joined, axes_of=joined_axes)

        def joined_plain(tables, more):
            zeros = jnp.zeros((x.shape[0], w.shape[1]), jnp.float32)
            return _entries_joined(zeros, tuple(tables), tuple(more))

        want = _interpolation_pulled(joined_plain, joined, cotangent)
        with generation.assumed("sm100"):
            got = _interpolation_pulled(joined_dew, joined, cotangent)
            launched = mosaic_gpu.gmm(
                x, w[None], jnp.asarray([x.shape[0]], jnp.int32), tiles=tiling.Tiles(128, 128, 64, 2, 1,
                                                                                    family="tcgen05"),
                transpose_rhs=False, out_dtype=jnp.float32, multiprocessors=148, dense=True, interpret=True,
                epilogue=_entries_joined, epilogue_operands=joined, epilogue_axes=joined_axes)
        np.testing.assert_array_equal(np.asarray(launched), np.asarray(want[0]))
    else:
        with generation.assumed("sm100"), generation.chosen(grouped_matmul="mosaic"):
            got = _interpolation_pulled(dew, sides, cotangent)
    for found, expected in zip(jax.tree.leaves(got), jax.tree.leaves(want), strict=True):
        np.testing.assert_array_equal(np.asarray(found), np.asarray(expected))
