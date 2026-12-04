"""The visible grouped epilogue's domain is every logical output row, including the unrouted tail."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dew.nn.kernels import gemm, generation
from dew.nn.kernels.templates.hooks import Hook, Side

OPERANDS = ("accumulator", "expanded group side", "shared side", "unrouted tail", "tail reads first")
"""What an epilogue reads of the product: its accumulator, a side by group or shared, and the rows past
every group's."""

EPILOGUE_CELLS = [(target, route, operand) for i, operand in enumerate(OPERANDS)
                  for target, route in ((("sm90", "mosaic"), ("sm80", "triton")) if i % 2 == 0
                                        else (("sm90", "triton"), ("sm80", "mosaic")))]
"""Each operand twice, on each GPU and each route, the GPUs' routes by turns: every pair of a GPU, a route and
an operand meets in some cell (a covering of their pairs), 10 cells where their product took 20."""


@pytest.mark.parametrize(("target", "route", "operand"), EPILOGUE_CELLS,
                         ids=["-".join(cell) for cell in EPILOGUE_CELLS])
def test_a_grouped_epilogue_and_its_pullback_see_the_whole_product(target, route, operand):
    # Group 1 starts within the first row tile; the 73rd row is outside both groups, not padding in
    # a compiler tile. Its product is zero but the epilogue and its side's derivative still exist. On an
    # A100 too, whose launches plan an epilogue's reduction scratch on a tile: a whole-output epilogue is
    # handed off before any such plan traces it (row 15319).
    m = 73 if operand in ("unrouted tail", "tail reads first") else 72
    x = (1 + jnp.arange(m)[:, None] % 3 + jnp.arange(64)[None, :] % 3).astype(jnp.bfloat16)
    weights = jnp.stack([jnp.eye(64, dtype=x.dtype), 2 * jnp.eye(64, dtype=x.dtype)])
    sizes = jnp.array([7, 65], jnp.int32)
    shared = jnp.arange(64, dtype=jnp.float32) % 4 + 1
    factor = jnp.stack([shared, shared + 3]) if operand == "expanded group side" else shared

    def finish(v, s):
        if operand == "accumulator":
            return v + v[:1] + s
        if operand == "expanded group side":
            return v * s[:1]
        if operand == "shared side":
            return v + v[-1:] * s
        if operand == "tail reads first":
            return v + v[:1] * s
        return v + s

    axes = ("groups", "columns") if operand == "expanded group side" else ("columns",)

    def routed(a, b, side):
        return gemm.gemm(
            a,
            b,
            sizes,
            out_dtype=jnp.float32,
            epilogue=Hook(finish, (Side(side, axes),)),
            interpret_on_cpu=True,
        )

    def reference(a, b, side):
        acc = jnp.concatenate(
            [
                a[:7].astype(jnp.float32) @ b[0].astype(jnp.float32),
                a[7:72].astype(jnp.float32) @ b[1].astype(jnp.float32),
                jnp.zeros((m - 72, 64), jnp.float32),
            ]
        )
        s = side
        if operand == "expanded group side":
            s = side[(jnp.arange(m) >= 7).astype(jnp.int32)]
        return finish(acc, s)

    cot = jnp.zeros((m, 64), jnp.float32).at[-1].set((jnp.arange(64) % 3) - 1)
    want, grad = jax.vjp(reference, x, weights, factor)
    with generation.assumed(target), generation.chosen(grouped_matmul=route):
        out, back = jax.vjp(routed, x, weights, factor)
        gradients = back(cot)
    np.testing.assert_array_equal(out, want)
    for o, w in zip(gradients, grad(cot), strict=True):
        np.testing.assert_array_equal(o, w)


@pytest.mark.parametrize("route", ["mosaic", "triton"])
def test_a_proven_shape_dependent_epilogue_remains_in_its_grouped_kernel(route):
    x = jnp.ones((72, 64), jnp.bfloat16)
    w = jnp.stack([jnp.eye(64, dtype=x.dtype)] * 2)

    def epilogue(a, s):
        return a + s if a.shape == (72, 64) else a - s

    def run(a, b, s):
        return gemm.gemm(
            a,
            b,
            jnp.array([7, 65]),
            epilogue=Hook(epilogue, (Side(s, ("groups", "columns")),)),
            out_dtype=jnp.float32,
            interpret_on_cpu=True,
        )

    side = jnp.stack([jnp.ones(64), jnp.full((64,), 5.0)])
    with (
        generation.assumed("sm90"),
        generation.chosen(grouped_matmul=route),
        generation.routes() as routes,
    ):
        y = jax.jit(run)(x, w, side)
    np.testing.assert_array_equal(y, 1 + np.asarray(side)[(np.arange(72) >= 7).astype(np.int32)])
    assert any(r.choice == "grouped_matmul" and r.kernel == route for r in routes), routes


def test_a_scattered_tail_keeps_the_array_epilogue_and_its_own_group_side():
    # The unclaimed last row lands in the first slot and reads the last group's side, as axes.at_rows
    # specifies. Its gradient is the side's; no kernel/input cotangent comes from a zero accumulator.
    m, k = 73, 64
    x = jnp.ones((m,k), jnp.bfloat16)
    w = jnp.stack([jnp.eye(k,dtype=x.dtype)]*2)
    s = jnp.stack([jnp.ones(k),jnp.full((k,),3.)])
    permutation = jnp.arange(m-1,-1,-1,dtype=jnp.int32)
    def run(x,w,s):
        return gemm.gemm(x,w,jnp.array([7,65]),scatter=permutation,
                         epilogue=Hook(lambda a,b:a+b,(Side(s,('groups','columns')),)),
                         out_dtype=jnp.float32,interpret_on_cpu=True)
    with generation.assumed('sm90'),generation.chosen(grouped_matmul='mosaic'):
        y,back=jax.vjp(run,x,w,s)
        dx,dw,ds=back(jnp.zeros_like(y).at[0].set(2))
    np.testing.assert_array_equal(y[0],s[1])
    np.testing.assert_array_equal(dx,0)
    np.testing.assert_array_equal(dw,0)
    np.testing.assert_array_equal(ds,jnp.zeros_like(s).at[1].set(2))


def test_a_float32_parts_product_checks_only_its_final_user_epilogue():
    x = jnp.broadcast_to(jnp.arange(72,dtype=jnp.float32)[:,None]+1,(72,64))
    w = jnp.stack([jnp.eye(64,dtype=x.dtype)]*2)
    def run(x,w):
        return gemm.gemm(x,w,jnp.asarray([7,65]),precision=jax.lax.Precision.HIGHEST,
                         epilogue=Hook(lambda a:a+a[:1]),out_dtype=x.dtype,interpret_on_cpu=True)
    with generation.assumed('sm90'),generation.chosen(grouped_matmul='mosaic'):
        y = jax.jit(run)(x,w)
    np.testing.assert_array_equal(y,x+x[:1])


def test_a_nonlocal_output_does_not_hide_a_rejected_grouped_launch_pin():
    from dew.nn.kernels import grouped_matmul, tuning
    from dew.nn.kernels.templates.gemm.tiling import Tiles

    x = jnp.ones((128, 128), jnp.bfloat16)
    matrix = jnp.ones((2, 128, 128), x.dtype)
    forbidden = Tiles(64, 128, 64, 3, 8, warpgroups=1, splits=2, family='wgmma')
    def run(x, matrix):
        return gemm.gemm(x, matrix, jnp.array([64, 64]), epilogue=Hook(lambda a:a+a[:1]),
                         out_dtype=jnp.float32, interpret_on_cpu=True)
    with (generation.assumed('sm90'), generation.chosen(grouped_matmul='mosaic'),
          tuning.pinned({grouped_matmul.MosaicGmm: forbidden}), pytest.raises(tuning.Unpinnable)):
        jax.jit(run)(x, matrix)



def test_a_bare_calls_exact_pin_never_reaches_a_handed_off_epilogues_call():
    """An exact pin taken for a bare grouped call's Triton launch, illegal on a Hopper (16-row tiles), never
    reaches the same call with an epilogue no fragment computes (`a + a[:1]`), which hands its whole output
    to XLA (row 15324: bound with no epilogue, it read the bare call's key and raised `Unpinnable`)."""
    import dataclasses

    from dew.nn.kernels import tuning

    x = jnp.ones((128, 128), jnp.bfloat16)
    w = jnp.ones((2, 128, 64), x.dtype)
    sizes = jnp.array([64, 64])

    def run(x, w, **hooked):
        return gemm.gemm(x, w, sizes, out_dtype=jnp.float32, interpret_on_cpu=True, **hooked)

    with generation.assumed('sm90'), generation.chosen(grouped_matmul='triton'):
        with tuning.seen() as emitted:
            jax.jit(run)(x, w)
        pins = {tuning._launch_key(obs.keyed): dataclasses.replace(obs.config, block_m=16) for obs in emitted}
        assert pins
        with tuning.pinned(pins):
            got = jax.jit(lambda x, w: run(x, w, epilogue=Hook(lambda a: a + a[:1])))(x, w)
    np.testing.assert_array_equal(np.asarray(got), np.full((128, 64), 256.0, np.float32))


def test_a_scaled_grouped_products_whole_output_epilogue_runs_on_its_sums():
    """A grouped blockwise FP8 product named to the template, its epilogue one no fragment computes
    (`a + a[:1]`): the epilogue takes its whole sums (row 15323: the template's scaled launch hands no
    epilogue off, and ran the bare product, 512 an entry)."""
    rows, depth, width, groups = 256, 512, 256, 4
    codes = jnp.ones((rows, depth), jnp.float8_e4m3fn)
    bank = jnp.ones((groups, width, depth), jnp.float8_e4m3fn)
    row_scales = jnp.ones((depth // 128, rows), jnp.float32)
    column_scales = jnp.ones((groups, depth // 128, width // 128), jnp.float32)

    def run(x, w):
        return gemm.blockwise_fp8_finished(x, w, jnp.full((groups,), rows // groups, jnp.int32), row_scales,
                                           column_scales, epilogue=Hook(lambda a: a + a[:1]),
                                           out_dtypes=(jnp.float32,), interpret_on_cpu=True)

    with generation.assumed('sm90'), generation.chosen(blockwise_fp8='mosaic'):
        (got,) = jax.jit(run)(codes, bank)
    np.testing.assert_array_equal(np.asarray(got), np.full((rows, width), 2.0 * depth, np.float32))


@pytest.mark.parametrize('legal', [False, True], ids=['invalid exact pin', 'valid exact pin'])
def test_a_local_epilogue_reads_the_exact_pin_of_its_restricted_launch(legal):
    """A grouped call's local epilogue reads the exact pin keyed by the launch it emits (its restricted
    program), an illegal one refused (`Unpinnable`), a legal one taken over its kind's pin."""
    import dataclasses

    from dew.nn.kernels import grouped_matmul, tuning

    x = jnp.ones((128, 128), jnp.bfloat16)
    w = jnp.ones((2, 128, 64), x.dtype)
    b = jnp.arange(64, dtype=jnp.float32)[None, :]
    sizes = jnp.array([64, 64])

    def run(x, w, b):
        h = Hook(lambda acc, bias: acc + bias, (Side(b, (None, 'columns')),))
        return gemm.gemm(x, w, sizes, epilogue=h, out_dtype=jnp.float32, interpret_on_cpu=True)

    with generation.assumed('sm90'), generation.chosen(grouped_matmul='mosaic'):
        with grouped_matmul.weighed() as calls, tuning.seen() as emitted:
            jax.jit(run)(x, w, b)
        call, name = calls[0]
        op, bound = call.bound[name]
        base = op.derived(bound, call.target)
        # grid_block_n changes the traversal without changing tile legality; split depth forbids this
        # hooked call.
        tile = dataclasses.replace(base, grid_block_n=1 if base.grid_block_n != 1 else 2,
                                   splits=1 if legal else 2)
        pins = {tuning._launch_key(obs.keyed): tile for obs in emitted}
        assert pins
        with tuning.pinned({type(op): base, **pins}), tuning.seen() as held:
            if not legal:
                with pytest.raises(tuning.Unpinnable):
                    jax.jit(run)(x, w, b)
                return
            got = jax.jit(run)(x, w, b)
        np.testing.assert_array_equal(got, np.broadcast_to(128 + np.asarray(b), got.shape))
        assert held and all(obs.config == tile for obs in held), held


def test_an_exact_pin_of_one_hooks_call_never_reaches_anothers():
    """Two grouped calls of the same operands, their epilogues `a + 1` and `2 a`: an exact pin taken for the
    first's launch, illegal for any hooked call (split depth), never refuses the second (row 15303: their
    unbound hooks keyed alike), and the first refuses it."""
    import dataclasses

    from dew.nn.kernels import grouped_matmul, tuning

    x = jnp.ones((128, 128), jnp.bfloat16)
    w = jnp.ones((2, 128, 64), x.dtype)
    sizes = jnp.array([64, 64])

    def run(x, w, hook):
        return gemm.gemm(x, w, sizes, epilogue=Hook(hook), out_dtype=jnp.float32, interpret_on_cpu=True)

    def first(x, w):
        return run(x, w, lambda a: a + 1)

    def second(x, w):
        return run(x, w, lambda a: 2 * a)

    with generation.assumed('sm90'), generation.chosen(grouped_matmul='mosaic'):
        with grouped_matmul.weighed() as calls, tuning.seen() as emitted:
            jax.jit(first)(x, w)
        call, name = calls[0]
        op, bound = call.bound[name]
        tile = dataclasses.replace(op.derived(bound, call.target), splits=2)
        pins = {tuning._launch_key(obs.keyed): tile for obs in emitted}
        with tuning.pinned(pins):
            got = jax.jit(second)(x, w)
            with pytest.raises(tuning.Unpinnable):
                jax.jit(first)(x, w)
    np.testing.assert_array_equal(np.asarray(got), np.full((128, 64), 256.0, np.float32))


@pytest.mark.parametrize('nonlocal_read', [True,False],ids=['whole epilogue','table only'])
def test_table_transport_is_retried_only_for_a_transport_handoff(nonlocal_read):
    from dew.nn.kernels import grouped_matmul

    tone='sm90' if nonlocal_read else 'sm80'
    x=jnp.broadcast_to(jnp.arange(72,dtype=jnp.bfloat16)[:,None],(72,64))
    w=jnp.stack([jnp.eye(64,dtype=x.dtype),2*jnp.eye(64,dtype=x.dtype)])
    gather=(2*jnp.arange(72,dtype=jnp.int32))%72
    scatter=jnp.roll(jnp.arange(72,dtype=jnp.int32),7)
    def run(x,w,g,s):
        hook=Hook(lambda a:a+a[-1:]) if nonlocal_read else Hook(lambda a:a+1)
        return gemm.gemm(x,w,jnp.asarray([7,65]),gather=g,scatter=s,epilogue=hook,
                         out_dtype=jnp.float32,interpret_on_cpu=True)
    with (generation.assumed(tone), generation.chosen(grouped_matmul='mosaic'),
          grouped_matmul.weighed() as calls):
        y=jax.jit(run)(x,w,gather,scatter)
    acc=np.asarray(x[np.asarray(gather)],np.float32)*np.where(np.arange(72)[:,None]<7,1,2)
    plain=acc+(acc[-1:] if nonlocal_read else 1)
    np.testing.assert_array_equal(y,plain[np.argsort(np.asarray(scatter))])
    paths=[(c.bound['mosaic'][1].arguments.get('scatter') is not None,name) for c,name in calls]
    assert (True,'xla') in paths
    if nonlocal_read:
        assert all(tabled for tabled,_ in paths),paths
    else:
        assert (False,'mosaic') in paths,paths


def test_two_hooks_of_one_call_shape_derive_apart():
    """Two grouped calls of the same operands, their epilogues `a + 1` and `2 a`: each launch's derivation
    reads its own restricted epilogue (`report.derivation_inputs`' identity), never one shared by their
    shapes (row 15311: an unbound hook's key shared a derivation, its scratch or tile the first hook's)."""
    from dew.nn.kernels import grouped_matmul
    from dew.nn.kernels.templates import report

    x = jnp.ones((128, 128), jnp.bfloat16)
    w = jnp.ones((2, 128, 64), x.dtype)
    sizes = jnp.array([64, 64])

    def identity_of(hook):
        def run(x, w):
            return gemm.gemm(x, w, sizes, epilogue=Hook(hook), out_dtype=jnp.float32, interpret_on_cpu=True)

        with grouped_matmul.weighed() as calls:
            jax.jit(run)(x, w)
        call, name = calls[0]
        op, bound = call.bound[name]
        return report.derivation_inputs(op, bound, call.target)[0]

    with generation.assumed('sm90'), generation.chosen(grouped_matmul='mosaic'):
        added, doubled = identity_of(lambda a: a + 1), identity_of(lambda a: 2 * a)
    assert added != doubled
