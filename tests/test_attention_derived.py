"""Attention's forward derived from its declaration (theme A, `attention_algebra.declaration`,
`dew.algebra.derive`) beside the template's own forms (`attention_algebra.plain_step`, `merge`,
`finish`), the oracle: both walk the same template-formed tiles (scaled logits, a mask, values), a split
walk merged, and are held on par against the float64 truth (check 1). The derived forms replace the oracle
only on par with it and no slower in the kernel."""


import contextlib
import dataclasses
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from algebra_support import shaped, walked
from generation_support import COMPILES_ON_CPU
from jax.extend import core as jcore
from reference_error import assert_as_exact

from dew.algebra import SATURATION, derive
from dew.nn.kernels import decode_launch, generation
from dew.nn.kernels.templates import attention as template, attention_algebra as algebra, attention_portable
from dew.nn.precision import float32_einsum

SOURCE = Path(__file__).resolve().parents[1] / "src"


ROWS, KEYS, WIDTH, TILE = 16, 96, 32, 32


QUERY_PLACES = jnp.arange(ROWS) * (KEYS // ROWS)


KEY_PLACES = jnp.arange(KEYS)


MASKS = {
    "full": lambda: jnp.ones((ROWS, KEYS), bool),
    "causal": lambda: KEY_PLACES[None, :] <= QUERY_PLACES[:, None],
    # The last tile half padding, and a query past every key it may see: a row of no key.
    "padded": lambda: (KEY_PLACES[None, :] < KEYS - TILE // 2) & (QUERY_PLACES[:, None] < KEYS - 8),
}


def draw(seed):
    """Logits spanning six decades across rows, so a row's maximum moves from tile to tile, and values."""
    rng = np.random.default_rng(seed)
    scale = 10.0 ** rng.uniform(-1, 2, (ROWS, 1))
    return (jnp.asarray(rng.standard_normal((ROWS, KEYS)) * scale, jnp.float32),
            jnp.asarray(rng.standard_normal((KEYS, WIDTH)), jnp.float32))


def tiles(values: dict, tile: int) -> dict:
    """The operands' keys of key tile `tile`."""
    keys = slice(tile * TILE, (tile + 1) * TILE)
    return {"logits": values["logits"][:, keys], "values": values["values"][keys]}


def attended(logits: jax.Array, seen: jax.Array, values: jax.Array) -> jax.Array:
    """Each query's softmax over the keys it sees of its natural `logits` (XLA's, `jax.nn.softmax`), its
    weights' product with the `values`; a query that sees no key, zeros."""
    return float32_einsum("qk,kd->qd", jax.nn.softmax(logits, axis=-1, where=seen), values)


FACTOR = float(np.float32(0.0883883 * np.log2(np.e)))
"""A d128 call's factor, its scale times log2(e) as the fold rounds it (`Forward.factor`)."""


def _scaled_walk(*, undifferentiated: bool):
    """The fold's derived forms over raw products times `FACTOR` (`declaration`'s `factor`), with the
    rewrites only undifferentiated forms take or without them, each tile's maxima, totals and sums."""
    declared = dataclasses.replace(algebra.declaration(base2=True, factor=FACTOR),
                                   undifferentiated=undifferentiated)
    forms = derive.derive(declared, accurate=False, saturation=SATURATION)

    def run(products, value):
        values = {"logits": products, "values": value}
        states, state = [], forms.init(shaped(tiles(values, 0)))
        for tile in range(KEYS // TILE):
            state = forms.step(state, tiles(values, tile))
            states.append(state)
        return states

    return run


def _bits(value) -> np.ndarray:
    """A float array's bits, so signed zeros and NaN payloads compare apart."""
    held = np.asarray(value)
    return held.view(np.dtype(f"uint{8 * held.dtype.itemsize}"))


def _raw_peaks(program) -> list[bool]:
    """For each tile maximum (a `reduce_max` over a `[ROWS, TILE]` tile) of `program`, whether it reads a
    walk's input tile as it is, its products, and only a multiply by a literal reads its result."""
    made = {out: equation for equation in program.eqns for out in equation.outvars}
    readers: dict = {}
    for equation in program.eqns:
        for atom in equation.invars:
            if isinstance(atom, jcore.Var):
                readers.setdefault(atom, []).append(equation)

    def sliced(atom) -> bool:
        # The input itself, or a slice of it (a tile of the walk's products).
        while (equation := made.get(atom)) is not None:
            if equation.primitive.name not in ("slice", "dynamic_slice", "squeeze", "reshape"):
                return False
            atom = equation.invars[0]
        return atom in program.invars

    found = []
    for equation in program.eqns:
        if (equation.primitive is jax.lax.reduce_max_p
                and getattr(equation.invars[0].aval, "shape", None) == (ROWS, TILE)):
            raw = sliced(equation.invars[0])
            scaled = list(readers.get(equation.outvars[0], []))
            found.append(raw and bool(scaled) and all(
                reader.primitive is jax.lax.mul_p and any(isinstance(atom, jcore.Literal)
                                                           for atom in reader.invars) for reader in scaled))
    return found


def test_an_undifferentiated_fold_takes_its_tiles_maxima_once_a_row_to_the_same_bits():
    """Attention's forward forms, which nothing differentiates, take a tile's maximum over its raw products
    and scale it once a row (`rules.UNDIFFERENTIATED`, FA3's arithmetic), where without the rule the maximum
    reads the scaled logits (M-NA-95b: a multiply a logit fed it alone); every state of the walk the same
    bits as without it, masked keys at -inf, a row of no key, rows of zeros of either sign and a row whose
    products pass float32's largest at the scale included."""
    logits, value = draw(7)
    seen = MASKS["padded"]() & MASKS["causal"]()
    products = (jnp.where(seen, logits, -jnp.inf).at[3].set(-jnp.inf).at[4].set(-0.0).at[5].set(0.0)
                .at[6].set(jnp.float32(3e38)))
    once = jax.jit(_scaled_walk(undifferentiated=True))(products, value)
    each = jax.jit(_scaled_walk(undifferentiated=False))(products, value)
    for step, (ours, theirs) in enumerate(zip(once, each, strict=True)):
        for mine, other in zip(jax.tree.leaves(ours), jax.tree.leaves(theirs), strict=True):
            np.testing.assert_array_equal(_bits(mine), _bits(other), err_msg=f"step {step}")
    rewritten = _raw_peaks(jax.make_jaxpr(_scaled_walk(undifferentiated=True))(products, value).jaxpr)
    written = _raw_peaks(jax.make_jaxpr(_scaled_walk(undifferentiated=False))(products, value).jaxpr)
    assert rewritten and all(rewritten), rewritten
    assert written and not any(written), written


def test_an_accurate_walk_over_raw_products_at_a_subnormal_scale_derives():
    """Row 15214: the accurate form over raw products at a subnormal scale (float32's 2^-127, the
    declaration's `raw`), its weights `exp((s - max s) c)`, derives (its walk reads the scale's positivity,
    which no flushing extremum reads) and walks finite where the reference is: only the extremum's rewrite
    needs a normal scale (`rules.normal_scale`)."""
    raw = float(np.float32(2.0 ** -127))
    forms = derive.derive(algebra.declaration(base2=False, natural=True, raw=raw), accurate=True,
                          saturation=SATURATION)
    logits, value = draw(3)
    state = walked(forms, [tiles({"logits": logits, "values": value}, tile) for tile in range(KEYS // TILE)])
    finished = forms.finish(state, {"logits": logits, "values": value}, shapes=shaped(tiles(
        {"logits": logits, "values": value}, 0)))
    assert all(np.isfinite(np.asarray(leaf)).all() for leaf in jax.tree.leaves(finished))


LENGTH, DEPTH, BLOCK = 64, 32, 16


SCALE = DEPTH ** -0.5


SPANS = {"full": {}, "causal": {"causal": True},
         # Its first queries before the keys' start: rows of no key.
         "started": {"causal": True, "starts": jnp.array([LENGTH // 8])}}


TILES = attention_portable.Tiles(BLOCK, BLOCK, BLOCK)


@contextlib.contextmanager
def fast(forms: str = "fast"):
    """Within the block, the run's `forms` (the fast ones' base-2 fold, or the accurate ones' natural logits,
    each the declaration states)."""
    with generation.run_precision(dataclasses.replace(generation.numerics(), forms=forms)):
        yield


CALLS = {"plain": {}, "residuals": {"residuals": True}, "dropped": {"drop": 0.25}}
"""The forward calls the derived walk serves: a call's output, a training call's with its residuals (the
training walk's step, `training_step`, taking the derived softmax), and a dropping call's."""


FRESH = """
import dataclasses
import jax, jax.numpy as jnp
from dew.nn.kernels import decode_attention, generation
from dew.nn.kernels.templates import attention as template, attention_portable

operands = [jnp.full((1, 16, 1, 8), 0.1 * (index + 1), jnp.float16) for index in range(3)]
fast = dataclasses.replace(generation.numerics(), forms="fast")
with generation.run_precision(fast):
    out = attention_portable.xla_mainloop(attention_portable.Tiles(8, 8, 8), *operands,
                                          template.spans(16, 16, 1), residuals=True)
print(bool(jnp.all(jnp.isfinite(out[0]))))
"""
"""A fresh process's first derived walk: a training call's forward, its step the training walk's, by the
derived forms' softmax."""


def tempered(s, q_pos, k_pos, temperature):
    """A score hook dividing each query's logits by its temperature, a query parameter."""
    del q_pos, k_pos
    return s / temperature


def test_a_split_decodes_states_merge_and_finish_by_the_derived_forms():
    """A split decode's slices' states (`[rows, splits, queries, heads]`, `decode_launch._combined`) of an
    fp16 call under the run's fast forms, merged and finished by the derived forms over every row whatever
    the states' leading axes: on par with XLA's merge in one sum against float64's (check 1)."""
    spec = decode_launch._spec(0.25, 1.0, None, natural=False, dtype=jnp.float16, sinks=False,
                                  stored=jnp.float16)

    def states(seed):
        rng = np.random.default_rng(seed)
        return (jnp.asarray(rng.standard_normal((2, 3, 4, 2, 16)), jnp.float32),
                jnp.asarray(rng.standard_normal((2, 3, 4, 2)), jnp.float32),
                jnp.asarray(rng.uniform(0.5, 2.0, (2, 3, 4, 2)), jnp.float32))

    def combined(sums, peaks, totals):
        with fast():
            return decode_launch._combined(spec, sums, peaks, totals, axis=1)

    def exact(sums, peaks, totals):
        # XLA's merge of the states in one sum, in base 2 (`spec.base2`): raw products' peaks (`spec.raw`)
        # differ by the scale times log2(e).
        factor = spec.scale * np.log2(np.e) if spec.raw else 1.0
        weights = jnp.exp2((peaks - jnp.max(peaks, axis=1, keepdims=True)) * factor)
        return (jnp.sum(weights[..., None] * sums, axis=1)
                / jnp.sum(weights * totals, axis=1)[..., None])

    assert_as_exact(jax.jit(combined), jax.jit(exact), states, "a split decode's combine", seeds=16)


@COMPILES_ON_CPU
@pytest.mark.kernel
@pytest.mark.usefixtures("without_deterministic_ops")
@pytest.mark.parametrize("width", [256, 64, 128])
def test_sm90_roofline_forward_and_fused_backward_compile_spill_free(width):
    """Row 5272: sm90 compute-bound causal forward (d64/d128, d256 single-launch) and fused dK/dV backward
    (overlapped scaled dP/dV WGMMAs via `product_with` + double-buffered TMA dQ adds at d128) derive and
    compile spill-free, a width a case (row 12410: the five in one took 131 s)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    from dew.nn.kernels.templates import attention_mosaic

    spans = template.spans(4096, 4096, 2, causal=True)
    heads, kv_heads = (16, 4) if width == 256 else (32, 8)
    q = jax.ShapeDtypeStruct((2, 4096, heads, width), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((2, 4096, kv_heads, width), jnp.bfloat16)
    cases = [KernelCase(f"sm90-fwd-d{width}", lambda: (
        lambda query, key, value: attention_mosaic.forward(
            query, key, value, spans, None, residuals=template.Kept.NONE), (q, k, k)))]
    with generation.assumed("sm90"):
        if width == 256:
            op, args = attention_mosaic._forward_call(q, k, k, spans, None, scale=None,
                                                      natural=attention_mosaic.NATURAL)
            bound = op.bind(*args, residuals=template.Kept.NONE, interpret=False)
            config = op.derived(bound, generation.gpu_target())
            assert config is not None and op.takes(bound, config, generation.gpu_target()), config
        else:
            zero_row = jax.ShapeDtypeStruct((2, heads, 4096), jnp.float32)
            zero_idx = jax.ShapeDtypeStruct((2, heads, 4096), jnp.int32)
            res = (zero_row, zero_row, zero_idx, template.Split(
                jax.ShapeDtypeStruct((2, heads, 4096, width), jnp.float32), zero_row, zero_row, zero_row))
            cases.append(KernelCase(f"sm90-bwd-d{width}", lambda: (
                lambda query, key, value, dout, r: attention_mosaic.backward(
                    query, key, value, spans, None, dout, residuals=r, accurate=False), (q, k, k, q, res))))
    found = compile_mosaic_kernels(cases, "sm90")
    assert not mosaic_failures(found), "\n".join(mosaic_failures(found))


def _offered_at(offered, block_q: int, block_k: int, columns: int | None) -> int | None:
    """The place in a derivation's `offered` configs of the first `block_q x block_k` tile at `columns`."""
    return next((at for at, config in enumerate(offered)
                 if (config.block_q, config.block_k, config.columns) == (block_q, block_k, columns)), None)


@COMPILES_ON_CPU
def test_tcgen05_rows_prices_natural_exp_and_defers_same_residency_column_splits():
    """Rows 5535, 12210: `forward_registers` for `tcgen05.rows` (`places_on_role`) charges `natural_exp`
    when `natural=True`, and the natural 128x64 forward at d256 compiles spill-free on a compile-only B200.
    The derivation offers a column split that changes no residency (128x64 at `columns=128`, the whole tile
    fitting shared and tensor memory) after the whole tile, where a pin can still take it, and it lowers
    pinned; a whole tile past shared memory (128x128) is offered nowhere."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    from dew.nn.kernels import tuning
    from dew.nn.kernels.templates import attention_mosaic, attention_mosaic_program as program
    from dew.nn.kernels.templates.attention_mosaic_registers import forward_registers

    spans = template.spans(1024, 1024, 1, causal=True)
    q = jax.ShapeDtypeStruct((1, 1024, 16, 256), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((1, 1024, 4, 256), jnp.bfloat16)
    with generation.assumed("sm100"):
        target = generation.gpu_target()
        tiles_64 = attention_mosaic.Tiles(128, 64, 2, 1, family="tcgen05.rows")
        tiles_128 = attention_mosaic.Tiles(128, 128, 2, 1, family="tcgen05.rows")
        rows_family = program.bundle_of(tiles_64, jnp.bfloat16, target=target)
        folded_regs = forward_registers(rows_family, tiles_64, 256, jnp.bfloat16,
                                        residuals=False, natural=False)
        natural_regs = forward_registers(rows_family, tiles_64, 256, jnp.bfloat16,
                                         residuals=False, natural=True)
        assert natural_regs > folded_regs, (folded_regs, natural_regs)
        op_nat, args_nat = attention_mosaic._forward_call(q, k, k, spans, None, scale=None, natural=True)
        ba_nat = op_nat.bind(*args_nat, residuals=template.Kept.NONE, interpret=False)
        op_fold, args_fold = attention_mosaic._forward_call(q, k, k, spans, None, scale=None, natural=False)
        ba_fold = op_fold.bind(*args_fold, residuals=template.Kept.NONE, interpret=False)
        assert op_nat.registers(ba_nat, tiles_64, target=target) == natural_regs
        assert op_fold.registers(ba_fold, tiles_64, target=target) == folded_regs
        offered = op_nat.offered(ba_nat, rows_family, target)
        whole, split = _offered_at(offered, 128, 64, None), _offered_at(offered, 128, 64, 128)
        assert whole is not None and split is not None and whole < split, offered
        assert op_fold.staged_bytes(ba_fold, tiles_128, target) > op_fold.program_shared(tiles_128, target)
        folded_offered = op_fold.offered(ba_fold, rows_family, target)
        assert _offered_at(folded_offered, 128, 128, None) is None, folded_offered

        def natural_fwd(query, key, value):
            return attention_mosaic.forward(query, key, value, spans, None, natural=True)

        with tuning.pinned({attention_mosaic.MosaicForward: offered[split]}):
            jax.jit(natural_fwd).trace(q, k, k).lower(lowering_platforms=("cuda",))
        found = compile_mosaic_kernels(
            [KernelCase("natural-128x64", lambda: (natural_fwd, (q, k, k)))], "sm100")
    assert not (failed := mosaic_failures(found)), "\n".join(failed)
