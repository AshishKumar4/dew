"""fla_gdn's test support: each kernel's math in XLA, per chunk, with the kernel's casts, and its declared
tiles as abstract calls for the compile test, with Kimi delta attention's and the short conv's kernels at
their training shapes."""

import dataclasses
import functools
from collections.abc import Callable, Iterator, Mapping
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
from gdn_cases import CASES

from dew.nn.kernels import chunked_launch, fla_gdn, fla_kda, generation, recurrence, short_conv, tuning
from dew.nn.kernels.templates import resources
from dew.nn.precision import l2norm

if TYPE_CHECKING:
    from kernel_compile import Expected

COMPILED_SHAPES = {**{name: CASES[name] for name in ("0.8b", "9b", "27b")},
                   "wide keys": {**CASES["wide keys"], "width": fla_gdn.WIDEST_KEYS,
                                 "columns": fla_gdn.WIDEST}}
"""The shapes every declared config compiles at (`gdn_cases`): the training shapes, and the widest keys and
values the port declares it takes (`fla_gdn.WIDEST_KEYS`, `fla_gdn.WIDEST`), so the compile boundary moves
with the declared support."""


class KernelCase(NamedTuple):
    """One declared kernel call for the compile test (tests/kernel_compile.py): the kernel with its
    config, and abstract operands at a training shape."""

    name: str
    call: Callable[[], tuple[Callable, tuple[jax.ShapeDtypeStruct, ...]]]
    models: Mapping[str, resources.RegisterModel] | None = None
    """Each of its Mosaic GPU kernels' register decision by its template's model, by kernel name
    (`resources.RegisterModel`), which the compile gate decides on as it decides on ptxas's need
    (`kernel_compile.mosaic_failures`)."""
    required: bool = True
    """A launch the runtime admits. False marks a rejected configuration compiled only for model evidence."""
    expected: "Expected | None" = None
    """What its program shows compiled on a mesh of the GPUs where it is a public route's
    (`kernel_compile.Expected`: its launches, each one's shards, its collectives), else None."""
    trace_evidence: Callable[[jax.stages.Traced], object] | None = None
    """Optional JSON-serializable facts from the trace actually lowered; read them on the accepted build record."""


def _pinned(launch, entry: Callable, tiles, *args, compensated: bool = False, terms: bool = False, **kwargs):
    """`entry`, the function the rule calls as `launch`'s kernel, on `args`, pinned to `tiles`
    (`tuning.pinned`); where `compensated`, the last of `args` the decay prefix's remainder (`g_lo`), and
    where `terms`, the two before it the query side's decay terms (the WY backward's)."""
    if compensated:
        *args, kwargs["g_lo"] = args
    if terms:
        *args, pairs, after = args
        kwargs["terms"] = (pairs, after)
    with tuning.pinned({type(launch): tiles}):
        return entry(*args, **kwargs)


def _case_call(launch, tiles, shape, dtype, *, reverse=False):
    kernel = launch.NAME
    batch, length, key_heads, value_heads = (shape[name] for name in
                                            ("batch", "length", "key_heads", "value_heads"))
    width, columns, chunk = (shape[name] for name in ("width", "columns", "chunk"))
    narrow = jnp.dtype(dtype)
    keyed = jax.ShapeDtypeStruct((batch, length, key_heads, width), narrow)
    weighted = jax.ShapeDtypeStruct((batch, length, value_heads, width), narrow)
    valued = jax.ShapeDtypeStruct((batch, length, value_heads, columns), narrow)
    gated = jax.ShapeDtypeStruct((batch, length, value_heads), jnp.float32)
    beta = jax.ShapeDtypeStruct(gated.shape, narrow)
    inverse = jax.ShapeDtypeStruct((batch, length, value_heads, chunk), narrow)
    # The query side's pair terms, fp32 as the rule passes them (`chunk_bwd_dqkwg`'s, summed over key blocks).
    pairs = jax.ShapeDtypeStruct(inverse.shape, jnp.float32)
    entered = jax.ShapeDtypeStruct((batch * (length // chunk), value_heads, width, columns), narrow)
    state = jax.ShapeDtypeStruct((batch, value_heads, width, columns), jnp.float32)
    # Each launch's entry as the rule calls it, and its operands.
    entries = {
        "cumulated": (recurrence.cumulated, (gated,)),
        "kkt_solve": (fla_gdn.kkt_solve, (keyed, gated, beta)),
        "recompute_w_u": (fla_gdn.recompute_w_u, (keyed, valued, beta, inverse, gated)),
        "chunk_fwd_h": (fla_gdn.chunk_fwd_h, (keyed, weighted, valued, gated, state)),
        "chunk_fwd_o": (fla_gdn.chunk_fwd_o, (keyed, keyed, valued, entered, gated)),
        "chunk_bwd_dv_local": (fla_gdn.chunk_bwd_dv_local, (keyed, keyed, gated, valued)),
        "chunk_bwd_dhu": (fla_gdn.chunk_bwd_dhu, (keyed, keyed, weighted, gated, state, valued, valued)),
        "chunk_bwd_dqkwg": (fla_gdn.chunk_bwd_dqkwg,
                            (keyed, keyed, valued, weighted, gated, entered, valued, valued, entered)),
        "prepare_wy_repr_bwd": (fla_gdn.prepare_wy_repr_bwd,
                                (keyed, valued, beta, gated, inverse, weighted, valued, keyed, pairs, gated)),
    }
    entry, operands = entries[kernel]
    kwargs = {"chunk": chunk, "interpret": False}
    if kernel == "cumulated":
        kwargs.update(scale=fla_gdn.RCP_LN2, reverse=reverse)
    elif kernel in ("chunk_fwd_o", "chunk_bwd_dv_local", "chunk_bwd_dhu", "chunk_bwd_dqkwg"):
        kwargs["scale"] = width ** -0.5
    # Each launch as the rule calls it, the decay's prefix compensated: its remainder the last operand.
    compensated = kernel != "cumulated"
    return (functools.partial(_pinned, launch, entry, tiles, compensated=compensated,
                              terms=kernel == "prepare_wy_repr_bwd", **kwargs),
            operands + ((gated,) if compensated else ()))


def kernel_cases(target: str, dtypes: tuple[str, ...] = ("bfloat16", "float32")) -> Iterator[KernelCase]:
    """Each kernel pinned to the tiles `target` runs it with (its launch's `PICKS`, the reverse
    recurrence's `WIDE_KEYS_PICK` past `WIDEST` keys) for each of `dtypes` at each shape, and the reverse
    cumsum, for the compile test."""
    with generation.assumed(target):
        wide = chunked_launch._wide()
    for dtype in dtypes:
        launches = [*vars(fla_gdn).values(), *vars(chunked_launch).values()]
        for launch in (x for x in launches if isinstance(x, chunked_launch._Launch)):
            for shape_name, shape in COMPILED_SHAPES.items():
                if shape["width"] > fla_gdn.WIDEST and dtype == "float32":
                    continue
                kernel, tiles = launch.NAME, launch.PICKS[dtype, wide]
                if shape["width"] > fla_gdn.WIDEST and isinstance(launch, fla_gdn.ChunkBwdDhu):
                    tiles = launch.WIDE_KEYS_PICK
                config = {field: value for field, value in dataclasses.asdict(tiles).items() if value}
                flags = "-".join(f"{key}{value}" for key, value in sorted(config.items()))
                for reverse in ((False, True) if kernel == "cumulated" else (False,)):
                    name = f"{target}/{kernel}/{dtype}/{flags}/{shape_name}" + "/reverse" * reverse
                    yield KernelCase(name, functools.partial(_case_call, launch, tiles, shape, dtype,
                                                             reverse=reverse))


def delta_operands(seed: int, batch: int, length: int, key_heads: int, value_heads: int, width: int,
                   columns: int, dtype=jnp.float32, *, per_key: bool = False, decay_shift: float = 3.0):
    """A delta rule's operands and cotangents as a layer hands them over, the one draw every test of the
    rule's kernels takes: l2-normalised queries and keys, values, a natural-log decay a head (or a key
    dimension where `per_key`) `-exp(N - decay_shift)`, beta, an initial memory, and the output's and the
    final memory's cotangents, `(q, k, v, g, beta, h0, do, dht)`, from `seed`'s eight keys; the queries,
    keys, values, beta and the output's cotangent in `dtype`."""
    keys = jax.random.split(jax.random.key(seed), 8)
    q, k = (l2norm(jax.random.normal(key, (batch, length, key_heads, width))).astype(dtype)
            for key in keys[:2])
    v = jax.random.normal(keys[2], (batch, length, value_heads, columns)).astype(dtype)
    g = -jnp.exp(jax.random.normal(keys[3], (batch, length, value_heads, *(width,) * per_key)) - decay_shift)
    beta = jax.nn.sigmoid(jax.random.normal(keys[4], (batch, length, value_heads))).astype(dtype)
    h0 = 0.1 * jax.random.normal(keys[5], (batch, value_heads, width, columns))
    do = jax.random.normal(keys[6], (batch, length, value_heads, columns)).astype(dtype)
    dht = 0.1 * jax.random.normal(keys[7], (batch, value_heads, width, columns))
    return q, k, v, g, beta, h0, do, dht


def computed_at(*arrays):
    """The width a reference computes `arrays` at: fp32, or float64 where any is (check 1's truth, each
    reference run on its arms' inputs widened), so the same expression is each arm's and its truth."""
    return jnp.result_type(*(x.dtype for x in arrays), jnp.float32)


def head_chunks(x, chunk: int):
    """`x` `[B, T, H, ...]` as `[B, T / chunk, H, chunk, ...]`: each head's tokens in chunks."""
    batch, length, heads = x.shape[:3]
    return jnp.moveaxis(x.reshape(batch, length // chunk, chunk, heads, *x.shape[3:]), 3, 2)


def scanned_chunks(x, chunk: int):
    """`x` `[B, T, ...]` as `[T / chunk, B, chunk, ...]`: the chunks in the order a scan takes them."""
    batch, length = x.shape[:2]
    return jnp.moveaxis(x.reshape(batch, length // chunk, chunk, *x.shape[2:]), 1, 0)


def pairwise(g):
    """`g_s - g_t` for every pair of a chunk's last-axis positions, `[..., C, C]`."""
    return g[..., :, None] - g[..., None, :]


def solve_inverse(kc, bc, gc):
    """The inverse of `I + tril(beta k k^T exp2(g_s - g_t), -1)` of chunked keys, beta and cumulated decay
    (`head_chunks`' layout), each chunk and head's, by a direct inverse (`jnp.linalg.inv`) in whatever dtype
    they are given: the reference every test of the solve and the WY products reads, written apart from
    the port's and the template's forward substitution."""
    lower = jnp.tril(jnp.einsum('bnhsk,bnhtk->bnhst', kc, kc, precision=jax.lax.Precision.HIGHEST)
                     * jnp.exp2(pairwise(gc)) * bc[..., :, None], -1)
    return jnp.linalg.inv(jnp.eye(kc.shape[-2], dtype=kc.dtype) + lower)


def wy(kc, vc, bc, gc):
    """The WY representation `(w, u, inverse)` of chunked keys, values, beta and cumulated decay
    (`solve_inverse`'s), in whatever dtype they are given."""
    inverse = solve_inverse(kc, bc, gc)
    return inverse @ (kc * (bc * jnp.exp2(gc))[..., None]), inverse @ (vc * bc[..., None]), inverse


def _slotted(passing, rows):
    """Memories passing between a row's chunks `[B, C - 1, ...]` and a row's own `[B, ...]` at their
    slots (`chunked_launch.Sequences`): the passing ones row by row, then the rows'."""
    return jnp.concatenate([passing.reshape(-1, *passing.shape[2:]), rows])


def entered_states(per_chunk):
    """Per-chunk memories `[B, C, HV, K, V]`, each the one a chunk enters, at the slots the port
    stores them in: each row's chunks' past its first, then each row's initial memory."""
    return _slotted(per_chunk[:, 1:], per_chunk[:, 0])


def left_grads(per_chunk):
    """Per-chunk memory gradients `[B, C, HV, K, V]`, each of the memory a chunk leaves, at the slots
    the port stores them in: each row's chunks' but its last, then each row's final memory's."""
    return _slotted(per_chunk[:, :-1], per_chunk[:, -1])


def reference_o(q, k, v, h, g, *, scale: float, chunk: int = 64):
    """`fla_gdn.chunk_fwd_o`'s math in XLA, per chunk, for the tests: the same dtypes and casts, at fp32
    (`computed_at`)."""
    f32 = computed_at(q, k, v, h, g)
    batch, length, key_heads, _ = q.shape
    value_heads = v.shape[2]
    group = value_heads // key_heads
    q, k = (jnp.repeat(x, group, axis=2) for x in (q, k))

    def chunks(x):
        return x.reshape(batch, length // chunk, chunk, *x.shape[2:])

    # Widened before the products: exact for bf16, and XLA:CPU has no bf16 x bf16 -> fp32 dot.
    qc, kc, vc = (chunks(x).astype(f32) for x in (q, k, v))
    gc = jnp.moveaxis(chunks(g).astype(f32), 3, 2)
    h = h.astype(f32)
    out = jnp.einsum('bnchk,bnhkv->bnchv', qc, h, preferred_element_type=f32)
    out = out * jnp.moveaxis(jnp.exp2(gc), 2, 3)[..., None]
    scores = jnp.einsum('bnshk,bnthk->bnhst', qc, kc, preferred_element_type=f32)
    scores = scores * jnp.exp2(pairwise(gc))
    index = jnp.arange(chunk)
    scores = jnp.where(index[:, None] >= index[None, :], scores, 0.0)
    out = out * scale + jnp.einsum('bnhst,bnthv->bnshv', scores.astype(v.dtype).astype(f32), vc,
                                   preferred_element_type=f32) * scale
    return out.reshape(v.shape).astype(v.dtype)


def reference_w_u(k, v, beta, a, g, *, chunk: int = 64):
    """`recompute_w_u`'s math in XLA, for the tests: the same roundings, products widened (exact), at fp32
    (`computed_at`)."""
    f32 = computed_at(k, v, beta, a, g)
    group = v.shape[2] // k.shape[2]
    k = jnp.repeat(k, group, axis=2)
    batch, length = v.shape[:2]

    def chunks(x):
        return x.reshape(batch, length // chunk, chunk, *x.shape[2:]).astype(f32)

    inverse = chunks(a)
    scaled_v = (v * beta[..., None]).astype(v.dtype)
    scaled_k = (k * beta[..., None] * jnp.exp2(g.astype(f32))[..., None]).astype(k.dtype)
    u = jnp.einsum('bnshc,bnchv->bnshv', inverse, chunks(scaled_v), precision=jax.lax.Precision.HIGHEST)
    w = jnp.einsum('bnshc,bnchk->bnshk', inverse, chunks(scaled_k), precision=jax.lax.Precision.HIGHEST)
    return w.reshape(*k.shape[:3], k.shape[-1]).astype(k.dtype), u.reshape(v.shape).astype(v.dtype)


def reference_kkt_solve(k, g, beta, *, chunk: int = 64):
    """`kkt_solve`'s math in XLA, for the tests: a direct inverse of the same matrix, at fp32
    (`computed_at`)."""
    f32 = computed_at(k, g, beta)
    group = beta.shape[2] // k.shape[2]
    dtype = k.dtype
    k = jnp.repeat(k, group, axis=2).astype(f32)
    batch, length, heads = beta.shape

    kc, bc = head_chunks(k, chunk), head_chunks(beta.astype(f32), chunk)
    gc = head_chunks(g.astype(f32), chunk)
    inverse = solve_inverse(kc, bc, gc)
    return jnp.moveaxis(inverse, 2, 3).reshape(batch, length, heads, chunk).astype(dtype)


def reference_h(k, w, u, g, h0, *, chunk: int = 64):
    """`chunk_fwd_h`'s math in XLA, a scan over chunks with the same roundings, products widened. A
    `g` per key dimension `[B, T, HV, K]` decays the memory's rows and gates no value (fla's USE_GK)."""
    f32 = computed_at(k, w, u, g, h0)
    per_key = g.ndim == 4
    group = u.shape[2] // k.shape[2]
    dtype = k.dtype
    k = jnp.repeat(k, group, axis=2)
    exact = jax.lax.Precision.HIGHEST

    def step(state, inputs):
        keys, weights, values, gate = inputs
        entered = state.astype(dtype)
        predicted = jnp.einsum('bchk,bhkv->bchv', weights.astype(f32),
                               state.astype(weights.dtype).astype(f32), precision=exact)
        corrected = values.astype(f32) - predicted
        last = gate[:, -1]
        gated = corrected if per_key else corrected * jnp.exp2(last[:, None] - gate)[..., None]
        # The gated values round once to the keys' dtype before their product (fla's b_v.to(k.dtype)).
        update = jnp.einsum('bchk,bchv->bhkv', keys.astype(f32), gated.astype(dtype).astype(f32),
                            precision=exact)
        decay = jnp.exp2(last)[..., None] if per_key else jnp.exp2(last)[..., None, None]
        state = state * decay + update
        return state, (entered, corrected.astype(u.dtype))

    chunked = tuple(scanned_chunks(x, chunk) for x in (k, w, u, g.astype(f32)))
    final, (h, corrected) = jax.lax.scan(step, h0.astype(f32), chunked)
    return jnp.moveaxis(h, 0, 1), jnp.moveaxis(corrected, 0, 1).reshape(u.shape), final


def reference_dhu(q, k, w, g, dht, do, dv, *, scale: float, chunk: int = 64):
    """`chunk_bwd_dhu`'s math in XLA, a reverse scan over chunks with the same roundings. A `g` per
    key dimension `[B, T, HV, K]` decays the gradient's rows and gates neither the values' gradient
    nor the queries (fla's USE_GK)."""
    f32 = computed_at(q, k, w, g, dht, do, dv)
    per_key = g.ndim == 4
    group = do.shape[2] // q.shape[2]
    q_dtype, k_dtype = q.dtype, k.dtype
    q, k = (jnp.repeat(x, group, axis=2) for x in (q, k))
    exact = jax.lax.Precision.HIGHEST

    def step(grad, inputs):
        queries, keys, weights, gate, out_grad, local = inputs
        stored = grad.astype(q_dtype)
        last = gate[:, -1]
        full = jnp.einsum('bchk,bhkv->bchv', keys.astype(f32),
                          grad.astype(k_dtype).astype(f32), precision=exact)
        if not per_key:
            full = full * jnp.exp2(last[:, None] - gate)[..., None]
        full = full + local.astype(f32)
        read = queries.astype(f32) * (1.0 if per_key else jnp.exp2(gate)[..., None])
        grad = (grad * (jnp.exp2(last)[..., None] if per_key else jnp.exp2(last)[..., None, None])
                + jnp.einsum('bchk,bchv->bhkv', read, out_grad.astype(f32), precision=exact) * scale
                - jnp.einsum('bchk,bchv->bhkv', weights.astype(f32),
                             full.astype(weights.dtype).astype(f32), precision=exact))
        return grad, (stored, full.astype(dv.dtype))

    initial, (dh, dv2) = jax.lax.scan(
        step, dht.astype(f32),
        tuple(scanned_chunks(x, chunk) for x in (q, k, w, g.astype(f32), do, dv)),
        reverse=True)
    return jnp.moveaxis(dh, 0, 1), initial, jnp.moveaxis(dv2, 0, 1).reshape(dv.shape)


def reference_dv_local(q, k, g, do, *, scale: float, chunk: int = 64):
    """`chunk_bwd_dv_local`'s math in XLA, per chunk, with the same casts."""
    f32 = computed_at(q, k, g, do)
    group = do.shape[2] // q.shape[2]
    q, k = (jnp.repeat(x, group, axis=2).astype(f32) for x in (q, k))
    batch, length = do.shape[:2]

    def chunks(x):
        return x.reshape(batch, length // chunk, chunk, *x.shape[2:])

    gc = jnp.moveaxis(chunks(g.astype(f32)), 3, 2)
    exact = jax.lax.Precision.HIGHEST
    scores = jnp.einsum('bnshk,bnthk->bnhst', chunks(k), chunks(q), precision=exact) * scale
    scores = scores * jnp.exp2(-pairwise(gc))
    index = jnp.arange(chunk)
    scores = jnp.where(index[:, None] <= index[None, :], scores, 0.0).astype(do.dtype).astype(f32)
    dv = jnp.einsum('bnhst,bnthv->bnshv', scores, chunks(do).astype(f32), precision=exact)
    return dv.reshape(do.shape).astype(do.dtype)


def reference_dqkwg(q, k, v, w, g, h, dv, do, dh, *, scale: float, chunk: int = 64):
    """`chunk_bwd_dqkwg`'s math in XLA, per chunk, with the same casts, products widened, and a key
    head's value heads summed in fp32 before `dq` and `dk` round. The decay's gradient is its terms,
    the pairs `[B, T, HV, BT]` and each token's from its chunk's start `[B, T, HV]`, as the kernel
    leaves them for the WY backward to sum (`fla_gdn._dqkwg_kernel`)."""
    key_heads = q.shape[2]
    group = v.shape[2] // key_heads
    q_dtype, k_dtype = q.dtype, k.dtype
    batch, length, heads = v.shape[:3]
    exact = jax.lax.Precision.HIGHEST
    f32 = computed_at(q, k, v, w, g, h, dv, do, dh)
    q, k = (jnp.repeat(x, group, axis=2) for x in (q, k))

    def chunks(x):
        return x.reshape(batch, length // chunk, chunk, *x.shape[2:])

    qc, kc, vc, doc, dvc = (chunks(x) for x in (q, k, v, do, dv))
    gc = chunks(g.astype(f32))
    last = gc[:, :, -1]
    dg_last = jnp.sum((h * dh).astype(f32), axis=(-2, -1)) * jnp.exp2(last)
    ds = jnp.einsum('bnshv,bnthv->bnhst', doc.astype(f32), vc.astype(f32), precision=exact)
    dq = jnp.einsum('bnshv,bnhkv->bnshk', doc.astype(f32), h.astype(do.dtype).astype(f32), precision=exact)
    dk = jnp.einsum('bnshv,bnhkv->bnshk', vc.astype(f32), dh.astype(v.dtype).astype(f32), precision=exact)
    dw = -jnp.einsum('bnshv,bnhkv->bnshk', dvc.astype(v.dtype).astype(f32), h.astype(v.dtype).astype(f32),
                     precision=exact)
    dq = dq * jnp.exp2(gc)[..., None] * scale
    dk = dk * jnp.exp2(last[:, :, None] - gc)[..., None]
    gh = jnp.moveaxis(gc, 3, 2)
    index = jnp.arange(chunk)
    causal = index[:, None] >= index[None, :]
    strict = index[:, None] > index[None, :]
    ds = jnp.where(causal, ds * jnp.exp2(pairwise(gh)), 0.0) * scale
    scores = jnp.einsum('bnshk,bnthk->bnhst', qc.astype(f32), kc.astype(f32), precision=exact)
    leaving = jnp.moveaxis(jnp.einsum('bnshk,bnshk->bnsh', dk, kc.astype(f32)), 3, 2)
    pairs = jnp.where(strict, ds * scores, 0.0)
    pairs = pairs.at[..., -1, :].add(jnp.where(index < chunk - 1, leaving, 0.0))
    after = jnp.moveaxis(jnp.einsum('bnshk,bnshk->bnsh', dq, qc.astype(f32)), 3, 2)
    after = after.at[..., -1].add(dg_last)
    terms = (jnp.moveaxis(pairs, 2, 3).reshape(batch, length, heads, chunk),
             jnp.moveaxis(after, 2, 3).reshape(batch, length, heads))
    ds = ds.astype(k_dtype).astype(f32)
    dq = dq + jnp.einsum('bnhst,bnthk->bnshk', ds, kc.astype(f32), precision=exact)
    dk = dk + jnp.einsum('bnhst,bnshk->bnthk', ds, qc.astype(f32), precision=exact)
    shape = (batch, length, key_heads, group, q.shape[-1])
    dq, dk = dq.reshape(shape).sum(3).astype(q_dtype), dk.reshape(shape).sum(3).astype(k_dtype)
    return dq, dk, dw.reshape(w.shape).astype(w.dtype), terms


def reference_wy_bwd(k, v, beta, g, a, dw, du, dk=None, terms=None, *, chunk: int = 64):
    """`prepare_wy_repr_bwd`'s math in XLA, per chunk and head, with fla's roundings (wy_fast.py:119-243):
    with `A` the stored inverse `a` (`[B, T, HV, BT]`), `w = A (beta k exp2 g)` and `u = A (beta v)`, the
    keys', values', beta's and each token's decay gradients under `dw`, `du`, with the keys' gradient so far
    `dk` (in fp32 before the one rounding) and the query side's decay terms `terms` (pairs `[B, T, HV, BT]`
    and each token's `[B, T, HV]`, `reference_dqkwg`'s) where given. The
    scaled values and keys round to their dtype before their products, `dA` to `A`'s before each of its two
    products with `A`, and `dL` to the keys'; a key head's value heads' gradients sum in fp32 before their
    one rounding. The decay's gradient is fla's: each cumulated decay's, its row sums less its column
    sums, summed back from the chunk's end, in the natural-log units the caller's gate is in. At fp32
    (`computed_at`)."""
    f32 = computed_at(k, v, beta, g, a, dw, du)
    earlier = dk
    batch, length, heads = beta.shape
    key_heads = k.shape[2]
    group = heads // key_heads
    exact = jax.lax.Precision.HIGHEST
    keys = jnp.repeat(k, group, axis=2)

    def chunks(x):
        return head_chunks(x, chunk)

    inverse = jnp.moveaxis(a.reshape(batch, length // chunk, chunk, heads, chunk), 3, 2)
    a_dtype, k_dtype, v_dtype = a.dtype, k.dtype, v.dtype
    kc, vc, bc, dwc, duc = (chunks(x) for x in (keys, v, beta, dw, du))
    gc = chunks(g.astype(f32))
    decay = jnp.exp2(gc)
    transposed = jnp.swapaxes(inverse, -1, -2).astype(f32)

    def product(spec, *operands):
        return jnp.einsum(spec, *(x.astype(f32) for x in operands), precision=exact)

    scaled_k = kc.astype(f32) * (bc.astype(f32) * decay)[..., None]
    d_scaled_k = product('...st,...tk->...sk', transposed, dwc)
    d_x = product('...sk,...tk->...st', dwc, scaled_k.astype(dwc.dtype))
    d_beta = jnp.sum(d_scaled_k * kc.astype(f32) * decay[..., None], axis=-1)
    d_gate = jnp.sum(d_scaled_k * scaled_k, axis=-1)
    scaled_v = (vc.astype(f32) * bc.astype(f32)[..., None]).astype(v_dtype)
    d_scaled_v = product('...st,...tv->...sv', transposed, duc)
    dv = (d_scaled_v * bc.astype(f32)[..., None]).astype(v_dtype)
    d_x = d_x + product('...sv,...tv->...st', duc, scaled_v)
    d_beta = d_beta + jnp.sum(d_scaled_v * vc.astype(f32), axis=-1)
    index = jnp.arange(chunk)
    strict = index[:, None] > index[None, :]
    d_x = jnp.where(strict, d_x, 0.0)
    d_x = product('...st,...tu->...su', d_x.astype(a_dtype), transposed)
    d_x = product('...st,...tu->...su', transposed, d_x.astype(a_dtype))
    d_x = d_x * jnp.exp2(pairwise(gc))
    d_l = jnp.where(strict, -d_x, 0.0).astype(k_dtype)
    products = product('...sk,...tk->...st', kc, kc)
    d_key = product('...st,...tk->...sk', d_l, kc)
    scaled = (kc.astype(f32) * bc.astype(f32)[..., None]).astype(k_dtype)
    through_w = d_scaled_k * (decay * bc.astype(f32))[..., None]
    dk = through_w + d_key * bc.astype(f32)[..., None] + product('...ts,...tk->...sk', d_l, scaled)
    d_beta = d_beta + jnp.sum(d_key * kc.astype(f32), axis=-1)
    weighted = d_l.astype(f32) * (products * bc.astype(f32)[..., None])
    if terms is not None:
        pairs, after = terms
        weighted = weighted + jnp.moveaxis(pairs.reshape(batch, length // chunk, chunk, heads, chunk), 3, 2)
        d_gate = d_gate + chunks(after.astype(f32))
    cumulated = d_gate + jnp.sum(weighted, axis=-1) - jnp.sum(weighted, axis=-2)
    dg = jnp.flip(jnp.cumsum(jnp.flip(cumulated, -1), axis=-1), -1)

    def tokens(x):
        return jnp.moveaxis(x, 2, 3).reshape(batch, length, heads, *x.shape[4:])

    dk = tokens(dk).reshape(batch, length, key_heads, group, k.shape[-1]).sum(3)
    if earlier is not None:
        dk = dk + earlier.astype(f32)
    return (dk.astype(k_dtype), tokens(dv), tokens(d_beta).astype(beta.dtype), tokens(dg).astype(g.dtype))


def fla_prefix(g, chunk: int = 64):
    """fla's cumulated decay (`chunk_local_cumsum`): each chunk's natural-log decays summed in fp32 (at
    `computed_at`) from its start, then scaled to base 2 (`fla_gdn.RCP_LN2`)."""
    batch, length = g.shape[:2]
    tokens = g.astype(computed_at(g)).reshape(batch, length // chunk, chunk, *g.shape[2:])
    return (jnp.cumsum(tokens, axis=2) * fla_gdn.RCP_LN2).reshape(g.shape)


@functools.partial(jax.custom_vjp, nondiff_argnums=(6,))
def reference_rule(q, k, v, g, beta, h0, scale: float):
    """fla's chunked gated delta rule in XLA with fla's roundings, `(o, final)`: the decay cumulated as
    fla does (`fla_prefix`), the inverse, `w` and `u`, the memory across chunks, then the output, each this
    module's reference of its kernel; its derivative through the same references in the order fla's
    backward takes them (chunk.py:126-250), the arithmetic the port runs (`fla_gdn.chunk_gated_delta_rule`)
    written apart from it. A whole number of chunks."""
    return _reference_rule_fwd(q, k, v, g, beta, h0, scale)[0]


def _reference_rule_fwd(q, k, v, g, beta, h0, scale: float):
    prefix = fla_prefix(g)
    a = reference_kkt_solve(k, prefix, beta)
    w, u = reference_w_u(k, v, beta, a, prefix)
    h, corrected, final = reference_h(k, w, u, prefix, h0)
    o = reference_o(q, k, corrected, h, prefix, scale=scale)
    return (o, final), (q, k, v, prefix, beta, a, w, h, corrected)


def _reference_rule_bwd(scale: float, residual, cotangent):
    q, k, v, prefix, beta, a, w, h, corrected = residual
    do, dht = cotangent
    dv = reference_dv_local(q, k, prefix, do, scale=scale)
    dh, dh0, dv = reference_dhu(q, k, w, prefix, dht, do, dv, scale=scale)
    dq, dk, dw, terms = reference_dqkwg(q, k, corrected, w, prefix, h, dv, do, dh, scale=scale)
    dk, dv, db, dg = reference_wy_bwd(k, v, beta, prefix, a, dw, dv, dk, terms)
    return dq, dk, dv, dg, db, dh0


reference_rule.defvjp(_reference_rule_fwd, _reference_rule_bwd)


KDA_TRAINING = (1, 4096, 32, 128)
"""Batch, length, heads, head width: Kimi Linear's KDA layer (32 heads of 128) at a 4096-token row."""


def kda_training_cases() -> Iterator[KernelCase]:
    """The port's forward and backward in bf16 through the rule's VJP: at the training shape, and with
    keys of 256, the widest 16-bit keys the port takes (`fla_gdn.WIDEST_KEYS`)."""
    batch, length, heads, width = KDA_TRAINING

    def case(name, width, columns, heads):
        def call():
            keys = jax.ShapeDtypeStruct((batch, length, heads, width), jnp.bfloat16)
            values = jax.ShapeDtypeStruct((batch, length, heads, columns), jnp.bfloat16)
            decay = jax.ShapeDtypeStruct((batch, length, heads, width), jnp.float32)
            beta = jax.ShapeDtypeStruct((batch, length, heads), jnp.bfloat16)
            state = jax.ShapeDtypeStruct((batch, heads, width, columns), jnp.float32)

            def grads(q, k, v, g, beta, h0):
                def loss(*args):
                    out, final = fla_kda.chunk_kda(*args, None, width ** -0.5, 64, interpret=False)
                    return jnp.sum(out.astype(jnp.float32)) + jnp.sum(final)
                return jax.grad(loss, argnums=(0, 1, 2, 3, 4, 5))(q, k, v, g, beta, h0)

            return grads, (keys, keys, values, decay, beta, state)

        return KernelCase(name, call)

    yield case("kda", width, width, heads)
    yield case("kda/keys of 256", fla_gdn.WIDEST_KEYS, width, 4)


CONV_SHAPES = {
    # Qwen3.5-0.8B: 16 key and 16 value heads of 128.
    "0.8b": ((8, 3072), ((2048, 128), (2048, 128), (2048, None))),
    # Qwen3.5-9B: 16 key heads, 32 value heads.
    "9b": ((4, 3072), ((2048, 128), (2048, 128), (4096, None))),
}


def _conv_case(name, shape, parts, out, bias, valid, packed) -> KernelCase:
    """Both kernels through the conv's VJP over bf16 rows `shape` into `parts` in `out`, each launch at
    its config."""
    def call():
        x = jax.ShapeDtypeStruct((*shape, sum(width for width, _ in parts)), jnp.bfloat16)
        weights = jax.ShapeDtypeStruct((x.shape[-1], 4), jnp.float32)
        shift = jax.ShapeDtypeStruct((x.shape[-1],), jnp.float32) if bias else None
        kept = jax.ShapeDtypeStruct(shape, jnp.int8) if valid else None
        segments = jax.ShapeDtypeStruct(shape, jnp.int32) if packed else None

        def grads(x, weights, shift, kept, segments):
            def loss(x, weights, shift):
                out_ = short_conv.conv(x, weights, shift, kept, segments, parts, activation=True,
                                       eps=1e-6, dtype=jnp.dtype(out), interpret=False)
                return sum(jnp.sum(piece.astype(jnp.float32)) for piece in out_)
            return jax.grad(loss, argnums=(0, 1, 2))(x, weights, shift)
        return grads, (x, weights, shift, kept, segments)
    return KernelCase(name, call)


def conv_training_cases() -> Iterator[KernelCase]:
    """Both kernels, through the conv's VJP, at each training shape: a delta net's bf16 conv into bf16
    pieces over right-padded rows and over packed ones, and Mamba's fp32 output with a bias and no norm
    over whole rows and packed ones."""
    for model, (shape, parts) in sorted(CONV_SHAPES.items()):
        yield _conv_case(f"{model}/delta", shape, parts, jnp.bfloat16, bias=False, valid=True, packed=False)
        yield _conv_case(f"{model}/packed", shape, parts, jnp.bfloat16, bias=False, valid=False, packed=True)
    for packed in (False, True):
        yield _conv_case("mamba/packed" if packed else "mamba", (8, 3072), ((3072, None),), jnp.float32,
                         bias=True, valid=False, packed=packed)
