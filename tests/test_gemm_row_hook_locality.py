"""A grouped hook runs the public whole-array program, including across an unaligned group boundary."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dew.nn.kernels import gemm, generation
from dew.nn.kernels.templates.hooks import Hook, Side


def _reads_first(x):
    return x + x[:1]


def _from_first_group(x, scales):
    return x * scales[:1]


@pytest.mark.parametrize("route", ["mosaic", "triton"])
@pytest.mark.parametrize("site", ["prologue", "epilogue", "groups side"])
def test_hooks_see_their_portable_rows_on_a_non_aligned_expert_boundary(route, site):
    sizes = jnp.array([7, 65], jnp.int32)
    x = (1 + jnp.arange(72, dtype=jnp.int32)[:, None] % 3 + jnp.arange(64)[None, :] % 3).astype(
        jnp.bfloat16
    )
    w = jnp.stack([jnp.eye(64, dtype=jnp.bfloat16), 2 * jnp.eye(64, dtype=jnp.bfloat16)])
    scale = jnp.stack([jnp.ones((64,), jnp.bfloat16), jnp.full((64,), 4, jnp.bfloat16)])

    def project(x, w, scale):
        hooks = (
            {"epilogue": Hook(_from_first_group, (Side(scale, ("groups", "columns")),))}
            if site == "groups side"
            else {site: Hook(_reads_first)}
        )
        return gemm.gemm(x, w, sizes, out_dtype=jnp.float32, interpret_on_cpu=True, **hooks)

    with generation.assumed("sm90"), generation.chosen(grouped_matmul="xla"):
        expected = jax.jit(project)(x, w, scale)
    with (
        generation.assumed("sm90"),
        generation.chosen(grouped_matmul=route),
        generation.routes() as routes,
    ):
        got = jax.jit(project)(x, w, scale)
    sel = [r.kernel for r in routes if r.choice == "grouped_matmul"]
    np.testing.assert_array_equal(
        np.asarray(got), np.asarray(expected), err_msg=f"{route=} {site=} {sel=}"
    )


@pytest.mark.parametrize("route", ["mosaic", "triton"])
@pytest.mark.parametrize("site", ["prologue", "epilogue", "kernel gradient"])
def test_a_local_hooks_whole_shape_choice_survives_tiling(route, site):
    # At the whole shape this hook is local. Re-running its Python body at a fragment's shape would
    # choose the opposite arithmetic. Its per-group side becomes a distinct value on each logical row.
    size = jnp.array([7, 65], jnp.int32)
    x = (jnp.arange(72 * 64).reshape(72, 64) % 3).astype(jnp.bfloat16)
    w = jnp.stack([jnp.eye(64, dtype=x.dtype), jnp.eye(64, dtype=x.dtype)])
    scale = jnp.stack([jnp.ones((64,), x.dtype), jnp.full((64,), 2, x.dtype)])

    def shaped(a, v):
        return a + v if a.shape == (72, 64) else a - v

    def product(x, w, scale):
        axis = "columns" if site == "epilogue" else "depth"
        h = Hook(shaped, (Side(scale, ("groups", axis)),))
        if site == "kernel gradient":
            return gemm.gemm_t(x, x, size, prologue=h, out_dtype=jnp.float32, interpret_on_cpu=True)
        return gemm.gemm(x, w, size, out_dtype=jnp.float32, interpret_on_cpu=True, **{site: h})

    with generation.assumed("sm90"), generation.chosen(grouped_matmul="xla"):
        expected = jax.jit(product)(x, w, scale)
    with (
        generation.assumed("sm90"),
        generation.chosen(grouped_matmul=route),
        generation.routes() as routes,
    ):
        actual = jax.jit(product)(x, w, scale)
    np.testing.assert_array_equal(actual, expected)
    assert any(r.choice == "grouped_matmul" and r.kernel == route for r in routes), routes


@pytest.mark.parametrize("route", ["mosaic", "triton"])
def test_unrouted_hook_pullback_uses_the_full_operand(route):
    """The last routed row's output depends on the final, *unrouted* input. Its cotangent must reach
    that input. Compare to a direct JAX expression, not gemm's own custom VJP on its portable route."""
    rows, depth = 72, 64
    x = (jnp.arange(rows * depth).reshape(rows, depth) % 3).astype(jnp.bfloat16)
    w = jnp.stack([jnp.eye(depth, dtype=x.dtype), 2 * jnp.eye(depth, dtype=x.dtype)])
    sizes = jnp.array([7, 64], jnp.int32)
    factors = jnp.ones((2, depth), jnp.float32)
    dy = jnp.zeros((rows, depth), jnp.float32).at[-2].set(1)
    def multiplied(a):
        return a * a[-1:]

    def step(x, w, side):
        def value(x, w, side):
            return gemm.gemm(
                x,
                w,
                sizes,
                out_dtype=jnp.float32,
                interpret_on_cpu=True,
                prologue=Hook(multiplied),
                epilogue=Hook(_from_first_group, (Side(side, ("groups", "columns")),)),
            )

        y, pull = jax.vjp(value, x, w, side)
        return y, *pull(dy)

    def reference(a, b, side):
        formed = multiplied(a).astype(jnp.float32)
        first = formed[:7] @ b[0].astype(jnp.float32)
        second = formed[7:-1] @ b[1].astype(jnp.float32)
        return jnp.concatenate((first, second, jnp.zeros_like(first[:1]))) * side[:1]
    y, pull = jax.vjp(reference, x, w, factors)
    expected = (y, *pull(dy))
    assert np.any(np.asarray(expected[1][-1]) != 0)
    with generation.assumed("sm90"), generation.chosen(grouped_matmul=route):
        got = jax.jit(step)(x, w, factors)
    for actual, want in zip(got, expected, strict=True):
        np.testing.assert_array_equal(actual, want)


@pytest.mark.parametrize("route", ["mosaic", "triton"])
def test_a_hook_reading_its_row_position_cannot_use_tile_relative_indices(route):
    rows, depth = 72, 64
    x = jnp.ones((rows, depth), jnp.bfloat16)
    matrix = jnp.broadcast_to(jnp.eye(depth, dtype=x.dtype), (2, depth, depth))
    sizes = jnp.array([7, 65], jnp.int32)

    def numbered(acc):
        return acc + jax.lax.broadcasted_iota(jnp.int32, acc.shape, 0)

    def run(x, w):
        return gemm.gemm(
            x, w, sizes, epilogue=Hook(numbered), out_dtype=jnp.float32, interpret_on_cpu=True
        )

    with (
        generation.assumed("sm90"),
        generation.chosen(grouped_matmul=route),
        generation.routes() as routes,
    ):
        out = jax.jit(run)(x, matrix)
    np.testing.assert_array_equal(out, 1 + np.broadcast_to(np.arange(rows)[:, None], (rows, depth)))
    assert all(r.kernel != route for r in routes if r.choice == "grouped_matmul"), routes


@pytest.mark.parametrize('route', ['mosaic','triton'])
def test_a_captured_dynamic_row_gets_the_whole_hook(route):
    at = jnp.asarray(11, jnp.int32)
    x = jnp.broadcast_to(jnp.arange(72, dtype=jnp.bfloat16)[:, None], (72, 64))
    w = jnp.stack([jnp.eye(64, dtype=x.dtype), jnp.eye(64, dtype=x.dtype)])
    def hooked(v):
        return v + jax.lax.dynamic_slice_in_dim(v, at, 1)
    with generation.assumed('sm90'), generation.chosen(grouped_matmul=route):
        out = jax.jit(lambda a,b:gemm.gemm(a,b,jnp.array([7,65]),epilogue=Hook(hooked),
                                           out_dtype=jnp.float32,interpret_on_cpu=True))(x,w)
    np.testing.assert_array_equal(out, np.asarray(x, np.float32) + 11)


@pytest.mark.parametrize('custom_reverse', [False, True], ids=['row reduction', 'reverse only'])
def test_an_unrouted_zero_row_does_not_break_a_whole_width_prologues_vjp(custom_reverse):
    rows = jnp.ones((4, 16), jnp.float32).at[-1].set(0)
    if custom_reverse:
        @jax.custom_vjp
        def before(x):
            return x / x.sum(axis=1, keepdims=True)
        def forward(x):
            s = x.sum(axis=1, keepdims=True)
            return x/s, (x,s)
        def backward(held, dy):
            x,s = held
            return (dy/s - (dy*x).sum(axis=1, keepdims=True)/(s*s),)
        before.defvjp(forward, backward)
    else:
        def before(x):
            return x / x.sum(axis=1, keepdims=True)
    matrix = jnp.eye(16, dtype=jnp.float32)[None]
    cot = jnp.broadcast_to(jnp.arange(16, dtype=jnp.float32), rows.shape)
    def run(x):
        return gemm.gemm(x, matrix, jnp.array([3]), prologue=Hook(before), out_dtype=jnp.float32)
    with generation.chosen(grouped_matmul='xla'):
        (_, pull) = jax.vjp(run, rows)
        actual, = pull(cot)
    _, plain = jax.vjp(before, rows[:-1])
    expect = jnp.concatenate((plain(cot[:-1])[0], jnp.zeros_like(rows[-1:])))
    np.testing.assert_array_equal(actual, expect)


def test_a_singleton_row_side_is_shared_in_a_grouped_pullback():
    x = jnp.arange(64, dtype=jnp.float32).reshape(4, 16)
    side = jnp.ones((1, 16), x.dtype)
    matrix = jnp.eye(16, dtype=x.dtype)[None]
    def total(a, weight):
        hook = Hook(lambda y, s: y * s, (Side(weight, ('rows','depth')),))
        return gemm.gemm(a, matrix, jnp.array([3]), prologue=hook, out_dtype=a.dtype).sum()
    with generation.chosen(grouped_matmul='xla'):
        dx, ds = jax.grad(total, (0,1))(x, side)
    expected = jnp.ones_like(x).at[-1].set(0)
    np.testing.assert_array_equal(dx, expected)
    np.testing.assert_array_equal(ds, np.asarray(x[:3]).sum(axis=0,keepdims=True))


def test_a_shared_scale_over_an_unrouted_zero_norm_has_only_routed_gradients():
    # Nonuniform positive rows with exact power-of-two sums, then one unrouted zero row.
    x = jnp.broadcast_to(jnp.array([1., 2., 4., 0.])[:, None], (4, 16))
    x = x.at[:3,0].multiply(0.5).at[:3,-1].multiply(1.5)
    side = jnp.ones((1, 16), x.dtype)
    matrix = jnp.eye(16, dtype=x.dtype)[None]
    dy = jnp.broadcast_to(jnp.arange(16, dtype=x.dtype), x.shape)
    def scaled(a, w):
        return w * (a / a.sum(axis=1, keepdims=True))
    def run(a, w):
        return gemm.gemm(a, matrix, jnp.array([3]), out_dtype=a.dtype,
                         prologue=Hook(scaled, (Side(w, ('rows', 'depth')),)))
    with generation.chosen(grouped_matmul='xla'):
        dx, dw = jax.vjp(run, x, side)[1](dy)
    want_dx, want_dw = jax.vjp(scaled, x[:3], side)[1](dy[:3])
    np.testing.assert_array_equal(dx, jnp.concatenate((want_dx, jnp.zeros_like(x[-1:]))))
    np.testing.assert_array_equal(dw, want_dw)


def test_a_custom_pullback_can_send_a_cotangent_to_an_unrouted_row():
    @jax.custom_vjp
    def identity(x):
        return x
    def forward(x):
        return x, ()
    def backward(_, dy):
        # Linear in the cotangent's values, but not in their derivative. A second AD transform of
        # this pullback erases the routing that matters to its first reverse pass.
        return (jnp.roll(jax.lax.stop_gradient(dy), -1, axis=0),)
    identity.defvjp(forward, backward)
    x = jnp.ones((4, 16), jnp.float32)
    matrix = jnp.eye(16, dtype=x.dtype)[None]
    dy = jnp.zeros_like(x).at[0].set(1)
    def product(x):
        return gemm.gemm(x, matrix, jnp.array([3]), prologue=Hook(identity), out_dtype=x.dtype)
    with generation.chosen(grouped_matmul='xla'):
        got, = jax.vjp(product, x)[1](dy)
    expect, = jax.vjp(identity, x)[1](dy)
    np.testing.assert_array_equal(got, expect)


@pytest.mark.parametrize('axis',[0,1],ids=['rows','features'])
def test_reversed_rows_and_features_have_distinct_shared_scale_pullbacks(axis):
    # Feature reversal leaves each row independent. Row reversal does not: the unrouted final input
    # becomes the first projection row. For that control every input row therefore has a finite norm.
    x = np.array([[1.,2.,1.,4.],[2.,2.,3.,1.],[4.,1.,1.,2.],[2.,3.,2.,1.]],np.float32)
    if axis==1:
        x[-1]=0
    s = jnp.asarray([1.,2.,4.,1.],jnp.float32)
    dy = jnp.broadcast_to(jnp.array([1.,-2.,3.,-4.],jnp.float32),x.shape)
    def scaled(a, scale):
        flipped = jax.lax.rev(a,(axis,))
        return (flipped/flipped.sum(axis=1,keepdims=True))*scale
    dx, ds = _routed_gradients(scaled, x, s, dy, 3)
    selected = np.flip(x.astype(np.float64),axis=axis)[:3]
    v = np.asarray(dy[:3],np.float64)*np.asarray(s,np.float64)
    sums=selected.sum(axis=1,keepdims=True)
    grad=v/sums - (v*selected).sum(1,keepdims=True)/(sums*sums)
    expected_dx=np.flip(np.concatenate((grad,np.zeros_like(grad[:1]))),axis=axis)
    np.testing.assert_array_equal(dx,expected_dx.astype(np.float32))
    np.testing.assert_array_equal(ds,(np.asarray(dy[:3],np.float64)*selected/sums).sum(0).astype(np.float32))


@pytest.mark.parametrize('view', ['reversed', 'rotated', 'padded', 'zero column'])
def test_a_feature_view_before_a_shared_scale_norm_keeps_only_routed_gradients(view):
    """A prologue moving each row's features (a reversal, a rotation by slices and a concatenation, a
    slice padded back) before normalizing the row by its sum and scaling it by a shared side: three
    routed rows and an unrouted zero row, whose 0 / 0 slope must reach neither its own cotangent nor the
    shared scale's (rows 15064, 15066), each gradient exactly the routed rows' own."""
    # Each routed row's feature sums, whole or less its last, are powers of two: every gradient exact.
    x = np.array([[1., 1., 2., 4.], [2., 2., 4., 8.], [1., 3., 4., 8.], [0., 0., 0., 0.]], np.float32)
    s = jnp.asarray([1., 2., 4., 1.], jnp.float32)
    dy = jnp.broadcast_to(jnp.array([1., -2., 3., -4.], jnp.float32), x.shape)
    moves = {'reversed': lambda a: jax.lax.rev(a, (1,)),
             'rotated': lambda a: jnp.concatenate((a[:, 1:], a[:, :1]), axis=1),
             'padded': lambda a: jnp.pad(a[:, :3], ((0, 0), (0, 1))) + jnp.pad(a[:, 3:], ((0, 0), (3, 0))),
             'zero column': lambda a: jnp.concatenate((a[:, :-1], jnp.zeros((a.shape[0], 1), a.dtype)),
                                                      axis=1)}

    def scaled(a, scale):
        moved = moves[view](a)
        return (moved / moved.sum(axis=1, keepdims=True)) * scale

    dx, ds = _routed_gradients(scaled, x, s, dy, 3)
    want_dx, want_ds = jax.vjp(scaled, jnp.asarray(x[:3]), s)[1](dy[:3])
    np.testing.assert_array_equal(dx, jnp.concatenate((want_dx, jnp.zeros_like(want_dx[:1]))))
    np.testing.assert_array_equal(ds, want_ds)


@pytest.mark.parametrize('divisor', ['positions', 'captured positions', 'filled', 'features'])
def test_a_prologue_dividing_by_a_value_of_no_rows_keeps_routed_gradients(divisor):
    """A prologue dividing a shared scale by each row plus a value no row's input makes: its rows'
    positions (an iota over a 2 x 2 grid read as four rows, which no extent test finds; a nested program's
    captured column, a literal once inlined), whose substitution for unrouted rows would keep their own
    positions (rows 2 and 3: the routed row's -1 plus 1, a 0 / 0 in the shared scale's cotangent), so its
    pullback is the whole program's; or a value the same along the rows (a constant fill, a features'
    iota: 3 less each feature's index, whose unrouted rows' own entries would divide by zero), whose
    substituted pullback is exact. Only row 0 is routed: each gradient its own, every routed divisor a
    power of two (rows 13734, 15064)."""
    features = np.arange(4, dtype=np.float32)
    unrouted = features - 3. if divisor == 'features' else np.ones(4, np.float32)
    x = jnp.asarray(np.stack([features - 4. if divisor == 'features' else -np.ones(4, np.float32),
                              unrouted, unrouted, unrouted]))
    s = jnp.asarray([1., 2., 4., 8.], jnp.float32)
    dy = jnp.broadcast_to(jnp.array([1., -2., 3., -4.], jnp.float32), x.shape)

    def scaled(a, scale):
        if divisor == 'positions':
            offset = jax.lax.broadcasted_iota(a.dtype, (2, 2), 0).reshape(4, 1)
        elif divisor == 'captured positions':
            return jax.jit(lambda b: scale / (b + jnp.asarray([[0.], [0.], [1.], [1.]], b.dtype)))(a)
        elif divisor == 'features':
            offset = 3. - jax.lax.broadcasted_iota(a.dtype, a.shape, 1)
        else:
            offset = jnp.full_like(a, 3.)
        return scale / (a + offset)

    dx, ds = _routed_gradients(scaled, x, s, dy, 1)
    # The routed row's own gradients: the whole program's where unrouted rows' divisors are finite, else
    # (a value the same along the rows) the program over the routed row substituted for each unrouted one.
    reference = x if 'positions' in divisor else x.at[1:].set(x[0])
    want_dx, want_ds = jax.vjp(scaled, reference, s)[1](dy.at[1:].set(0))
    np.testing.assert_array_equal(dx, want_dx)
    np.testing.assert_array_equal(ds, want_ds)


def test_a_prologue_selecting_by_a_shared_sides_mask_keeps_its_whole_pullback():
    """A prologue choosing each row's divisor by a mask its depth-indexed side holds (false on row 0 alone
    of a four-row, four-deep call): a side no row tracks but whose entries vary along the rows, so a routed
    row substituted for the others would take their mask (row 0's -1 plus 1, a 0 / 0 in the shared
    scale's cotangent); its pullback is the whole program's, each gradient routed row 0's own (row 13734).
    """
    x = jnp.asarray([[-1.] * 4] + [[1.] * 4] * 3, jnp.float32)
    s = jnp.asarray([1., 2., 4., 8.], jnp.float32)
    mask = jnp.asarray([[False], [True], [True], [True]])
    w = jnp.eye(4, dtype=jnp.float32)[None]
    dy = jnp.broadcast_to(jnp.array([1., -2., 3., -4.], jnp.float32), x.shape)

    def scaled(a, scale, chosen):
        return scale / jnp.broadcast_to(jax.lax.select(chosen, a[:, :1] + 1, a[:, :1]), a.shape)

    def step(a, scale):
        sides = (Side(scale, ('depth',)), Side(mask, ('depth', None)))
        return gemm.gemm(a, w, jnp.array([1]), prologue=Hook(scaled, sides), out_dtype=a.dtype)

    with generation.chosen(grouped_matmul='xla'):
        dx, ds = jax.vjp(step, x, s)[1](dy)
    want_dx, want_ds = jax.vjp(lambda a, scale: scaled(a, scale, mask), x, s)[1](dy.at[1:].set(0))
    np.testing.assert_array_equal(dx, want_dx)
    np.testing.assert_array_equal(ds, want_ds)


def _routed_gradients(scaled, x, s, dy, routed: int):
    """The gradients of a one-group GEMM of `routed` rows of `x` by the identity, its prologue `scaled`
    with a shared depth-indexed side `s`, at cotangent `dy`, by XLA's program: `(dx, ds)`."""
    w = jnp.eye(x.shape[1], dtype=x.dtype)[None]

    def step(a, scale):
        return gemm.gemm(a, w, jnp.array([routed]), prologue=Hook(scaled, (Side(scale, ('depth',)),)),
                         out_dtype=a.dtype)

    with generation.chosen(grouped_matmul='xla'):
        return jax.vjp(step, jnp.asarray(x), s)[1](dy)


def _adds_its_rows_sum(a, b):
    """Column- and row-local: each row plus the sum of its `[1, width]` side's one row."""
    return a + b.sum(0)


@pytest.mark.parametrize("route", ["mosaic", "triton"])
def test_a_declared_local_hook_reads_its_broadcast_side_at_its_own_shape(route):
    """An epilogue declared row- and column-local (`ColumnLocal(rows_local=True)`, honoured: each row reads
    its own row and the side's one row) summing its `[1, width]` side over its rows: the tiled launch's value
    is XLA's exactly (row 15229: bound as it was, the side reached it spread across a tile's rows, each copy
    summed)."""
    from dew.nn.kernels.templates.gemm.hooks import ColumnLocal

    x = (jnp.arange(72 * 64).reshape(72, 64) % 3).astype(jnp.bfloat16)
    w = jnp.eye(64, dtype=jnp.bfloat16)
    bias = (jnp.arange(64) % 5).astype(jnp.float32)[None, :]

    def product(x, w, bias):
        epilogue = Hook(ColumnLocal(_adds_its_rows_sum, rows_local=True), (Side(bias, (None, "columns")),))
        return gemm.gemm(x, w, epilogue=epilogue, out_dtype=jnp.float32, interpret_on_cpu=True)

    with generation.assumed("sm90"), generation.chosen(grouped_matmul="xla"):
        expected = jax.jit(product)(x, w, bias)
    with generation.assumed("sm90"), generation.chosen(grouped_matmul=route):
        actual = jax.jit(product)(x, w, bias)
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


def _asserts_its_rows(a):
    """An epilogue valid at its call's 72 rows alone."""
    assert a.shape[0] == 72, a.shape
    return a + 1


@pytest.mark.parametrize("route", ["mosaic", "triton"])
def test_a_keyed_pin_never_traces_a_grouped_epilogue_at_a_tiles_rows(route):
    """A grouped product whose epilogue holds only at its call's 72 rows, a keyed tuning pin in scope (any:
    its lookup keys the launch before the epilogue is bound to a tile): its value XLA's, the hook never
    called at a tile's rows (row 15228: the key traced it at 16)."""
    from dew.nn.kernels import grouped_triton, tuning

    sizes = jnp.array([7, 65], jnp.int32)
    x = (jnp.arange(72 * 64).reshape(72, 64) % 3).astype(jnp.bfloat16)
    w = jnp.stack([jnp.eye(64, dtype=jnp.bfloat16), 2 * jnp.eye(64, dtype=jnp.bfloat16)])

    def product(x, w):
        return gemm.gemm(x, w, sizes, epilogue=Hook(_asserts_its_rows), out_dtype=jnp.float32,
                         interpret_on_cpu=True)

    with generation.assumed("sm90"), generation.chosen(grouped_matmul="xla"):
        expected = jax.jit(product)(x, w)
    with (generation.assumed("sm90"), generation.chosen(grouped_matmul=route),
          tuning.pinned({(grouped_triton.Gmm(), "elsewhere"): 0})):
        actual = jax.jit(product)(x, w)
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
