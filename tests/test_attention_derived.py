"""Attention forward algebra derivation witnesses (`attention_algebra.declaration`, `dew.algebra.walks`)."""

import contextlib
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
from algebra_support import shaped, walked
from jax.extend import core as jcore
from reference_error import assert_as_exact

from dew.algebra import SATURATION, walks
from dew.nn.kernels import decode_launch, generation
from dew.nn.kernels.templates import attention_algebra as algebra

ROWS, KEYS, WIDTH, TILE = 16, 96, 32, 32
QUERY_PLACES = jnp.arange(ROWS) * (KEYS // ROWS)
KEY_PLACES = jnp.arange(KEYS)
FACTOR = float(np.float32(0.0883883 * np.log2(np.e)))


def draw(seed):
    rng = np.random.default_rng(seed)
    scale = 10.0 ** rng.uniform(-1, 2, (ROWS, 1))
    return (jnp.asarray(rng.standard_normal((ROWS, KEYS)) * scale, jnp.float32),
            jnp.asarray(rng.standard_normal((KEYS, WIDTH)), jnp.float32))


def tiles(values: dict, tile: int) -> dict:
    keys = slice(tile * TILE, (tile + 1) * TILE)
    return {"logits": values["logits"][:, keys], "values": values["values"][keys]}


def _bits(value) -> np.ndarray:
    held = np.asarray(value)
    return held.view(np.dtype(f"uint{8 * held.dtype.itemsize}"))


def _raw_peaks(program) -> list[bool]:
    made = {out: eqn for eqn in program.eqns for out in eqn.outvars}
    readers: dict = {}
    for eqn in program.eqns:
        for atom in eqn.invars:
            if isinstance(atom, jcore.Var):
                readers.setdefault(atom, []).append(eqn)

    def sliced(atom) -> bool:
        while (eqn := made.get(atom)) is not None:
            if eqn.primitive.name not in ("slice", "dynamic_slice", "squeeze", "reshape"):
                return False
            atom = eqn.invars[0]
        return atom in program.invars

    found = []
    for eqn in program.eqns:
        if (eqn.primitive is jax.lax.reduce_max_p
                and getattr(eqn.invars[0].aval, "shape", None) == (ROWS, TILE)):
            scaled = list(readers.get(eqn.outvars[0], []))
            found.append(sliced(eqn.invars[0]) and bool(scaled) and all(
                r.primitive is jax.lax.mul_p and any(isinstance(a, jcore.Literal) for a in r.invars)
                for r in scaled))
    return found


def test_an_undifferentiated_fold_takes_its_tiles_maxima_once_a_row_to_the_same_bits():
    """Undifferentiated forward forms take raw-product tile maxima once per row to the same bits."""
    logits, value = draw(7)
    seen = (KEY_PLACES[None, :] < KEYS - TILE // 2) & (QUERY_PLACES[:, None] < KEYS - 8) & (
        KEY_PLACES[None, :] <= QUERY_PLACES[:, None])
    products = (jnp.where(seen, logits, -jnp.inf).at[3].set(-jnp.inf).at[4].set(-0.0).at[5].set(0.0)
                .at[6].set(jnp.float32(3e38)))

    def scaled_walk(*, undifferentiated: bool):
        declared = dataclasses.replace(algebra.declaration(base2=True, factor=FACTOR),
                                       undifferentiated=undifferentiated)
        forms = walks.derive(declared, accurate=False, saturation=SATURATION)

        def run(p, v):
            values = {"logits": p, "values": v}
            states, state = [], forms.init(shaped(tiles(values, 0)))
            for tile in range(KEYS // TILE):
                state = forms.step(state, tiles(values, tile))
                states.append(state)
            return states

        return run

    once_walk, each_walk = scaled_walk(undifferentiated=True), scaled_walk(undifferentiated=False)
    for step, (ours, theirs) in enumerate(zip(jax.jit(once_walk)(products, value),
                                              jax.jit(each_walk)(products, value), strict=True)):
        for mine, other in zip(jax.tree.leaves(ours), jax.tree.leaves(theirs), strict=True):
            np.testing.assert_array_equal(_bits(mine), _bits(other), err_msg=f"step {step}")
    rewritten = _raw_peaks(jax.make_jaxpr(once_walk)(products, value).jaxpr)
    written = _raw_peaks(jax.make_jaxpr(each_walk)(products, value).jaxpr)
    assert rewritten and all(rewritten) and written and not any(written), (rewritten, written)


def test_an_accurate_walk_over_raw_products_at_a_subnormal_scale_derives():
    """Row 15214: accurate raw-product walk derives and stays finite at subnormal scale `2^-127`."""
    forms = walks.derive(algebra.declaration(base2=False, natural=True, raw=float(np.float32(2.0 ** -127))),
                         accurate=True, saturation=SATURATION)
    logits, value = draw(3)
    values = {"logits": logits, "values": value}
    state = walked(forms, [tiles(values, tile) for tile in range(KEYS // TILE)])
    finished = forms.finish(state, values, shapes=shaped(tiles(values, 0)))
    assert all(np.isfinite(np.asarray(leaf)).all() for leaf in jax.tree.leaves(finished))


@contextlib.contextmanager
def fast(forms: str = "fast"):
    with generation.run_precision(dataclasses.replace(generation.numerics(), forms=forms)):
        yield


def test_a_split_decodes_states_merge_and_finish_by_the_derived_forms():
    """Split decode merge (`decode_launch._combined`) is on par with single-sum XLA merge (check 1)."""
    spec = decode_launch._spec(0.25, 1.0, None, dtype=jnp.float16, sinks=False, stored=jnp.float16)

    def states(seed):
        rng = np.random.default_rng(seed)
        return (jnp.asarray(rng.standard_normal((2, 3, 4, 2, 16)), jnp.float32),
                jnp.asarray(rng.standard_normal((2, 3, 4, 2)), jnp.float32),
                jnp.asarray(rng.uniform(0.5, 2.0, (2, 3, 4, 2)), jnp.float32))

    def combined(sums, peaks, totals):
        with fast():
            return decode_launch._combined(spec, sums, peaks, totals, axis=1)

    def exact(sums, peaks, totals):
        factor = spec.scale * np.log2(np.e) if spec.raw else 1.0
        weights = jnp.exp2((peaks - jnp.max(peaks, axis=1, keepdims=True)) * factor)
        return jnp.sum(weights[..., None] * sums, axis=1) / jnp.sum(weights * totals, axis=1)[..., None]

    assert_as_exact(jax.jit(combined), jax.jit(exact), states, "a split decode's combine", seeds=16)
