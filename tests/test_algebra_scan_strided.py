"""Strided-readout chunk forms (`dew.algebra.scan.Scan.readout_stride > 1`, row 9715): DeltaProduct
(`substeps > 1`, scalar and per-key decays) and untied-erase (`stride=2`) updates that step `stride` times per
logical token while emitting `T // stride` outputs, consuming `T // stride` readout operands and cotangents,
issuing rectangular `(T // stride, ...)` readout matmuls, preserving update-space `SUB` per-key factorization
boundaries, handling declared resets and unused walked operands cleanly, and preserving update-space forked
`window` / `walked` hook indices."""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from reference_error import assert_as_exact
from test_algebra_scan import (
    DECLARED,
    GATED,
    KEY,
    KIMI,
    RWKV,
    RWKV_KEYED,
    TOKENS,
    VALUE,
    WIDTH,
    draw,
    gated_delta,
    gated_draw,
    gated_readout,
    kimi_delta,
    kimi_draw,
    operands,
    rwkv_draw,
    rwkv_erase,
    rwkv_readout,
    stacked_chunks,
)

from dew.algebra import SATURATION, linear_scan, scan
from dew.algebra.forms import Refused
from dew.nn.kernels import generation, recurrence_algebra
from dew.nn.kernels.recurrence_algebra import STATE_PRECISION
from dew.nn.precision import float32_matmul


def _strided_draw(draw_fn, stride: int, total: int, q_index: int = 0):
    """Wrap a token draw so the readout-only operand at `q_index` keeps only every `stride`-th row."""
    def drawn(seed):
        parts = [part[:total] for part in draw_fn(seed)]
        parts[q_index] = parts[q_index][stride - 1::stride]
        return tuple(parts)

    return drawn


def _strided_chunk_of(values: dict, index: int, axes: dict, chunk: int, stride: int,
                      readout_names: frozenset[str] = frozenset({"q", "C"})) -> dict:
    """Slice chunk `index` with update operands of length `chunk` and readout-only operands of length
    `chunk // stride`."""
    readouts = chunk // stride
    update_slice = slice(index * chunk, (index + 1) * chunk)
    readout_slice = slice(index * readouts, (index + 1) * readouts)
    return {
        name: value[readout_slice if name in readout_names else update_slice]
        if axes[name][:1] == ("time",) else value
        for name, value in values.items()
    }


def _strided_tokenwise(update_fn, readout_fn, stride: int, state_shape=(KEY, VALUE), q_index: int = 0):
    """Exact strided tokenwise reference: `stride` state updates per token, readout at `stride - 1`."""
    def run(*xs):
        q = xs[q_index]
        readouts = q.shape[0]
        grouped = [part if index == q_index else part.reshape(readouts, stride, *part.shape[1:])
                   for index, part in enumerate(xs)]

        def group(h, step):
            q_r = step[q_index]
            out = jnp.zeros((state_shape[1],), q.dtype)
            for substep in range(stride):
                token = [q_r if index == q_index else part[substep] for index, part in enumerate(step)]
                h = update_fn(h, *token)
                if substep == stride - 1:
                    out = readout_fn(h, *token)
            return h, out

        final, outputs = jax.lax.scan(group, jnp.zeros(state_shape, q.dtype), tuple(grouped))
        return outputs, final

    return run


@pytest.mark.parametrize(("update_fn", "readout_fn", "op_axes", "draw_fn", "stride", "chunk", "target"), [
    (gated_delta, gated_readout, GATED, gated_draw, 2, 32, "sm90"),
    (gated_delta, gated_readout, GATED, gated_draw, 3, 24, "sm90"),
    (gated_delta, gated_readout, GATED, gated_draw, 3, 24, "sm86"),
    (kimi_delta, gated_readout, KIMI, kimi_draw, 2, 32, "sm90"),
    (kimi_delta, gated_readout, KIMI, kimi_draw, 3, 24, "sm90"),
    (rwkv_erase, rwkv_readout, RWKV, rwkv_draw, 2, 32, "sm90"),
    (rwkv_erase, rwkv_readout, RWKV_KEYED, functools.partial(rwkv_draw, per_key=True), 2, 32, "sm90"),
], ids=["gated-s2-sm90", "gated-s3-sm90", "gated-s3-sm86", "kimi-s2-sm90", "kimi-s3-sm90",
        "rwkv-s2-sm90", "rwkv-keyed-s2-sm90"])
def test_strided_readout_chunks_and_adjoint_match_tokenwise(
    update_fn, readout_fn, op_axes, draw_fn, stride, chunk, target,
):
    """DeltaProduct (`stride=2, 3`, including per-key `stride=3` not dividing `SUB=16` and sm86 token-loop
    extraction) and untied erase (`rwkv_erase`, `stride=2`) emit `T // stride` outputs and consume
    `T // stride` queries and cotangents, on par with exact strided tokenwise scans (check 1)."""
    names = tuple(op_axes)
    total = (TOKENS // chunk) * chunk
    readouts = total // stride
    drawn = _strided_draw(draw_fn, stride, total)
    reference = _strided_tokenwise(update_fn, readout_fn, stride)
    declared = scan.Scan(update_fn, readout_fn, op_axes, walked="time",
                         state=((KEY, VALUE), jnp.float32), readout_stride=stride)
    with generation.assumed(target):
        forms = scan.derive_scan(declared, saturation=SATURATION)

        def walked(*xs):
            values = dict(zip(names, xs, strict=True))
            chunks = stacked_chunks(
                functools.partial(_strided_chunk_of, axes=op_axes, chunk=chunk, stride=stride),
                values, range(total // chunk))

            def step_chunk(state, piece):
                prepared = forms.prepare(piece)
                emitted = forms.mapped(prepared, state)
                following, _ = forms.step(state, prepared)
                return following, emitted

            state, outputs = jax.lax.scan(step_chunk, forms.init({}), chunks)
            return jnp.concatenate(outputs), forms.finish(state, values)

        assert_as_exact(jax.jit(walked), jax.jit(reference), drawn,
                        f"{update_fn.__name__} stride={stride} {target}", seeds=8)

    def adjoint_run(*xs):
        *primals, d_out, d_final = xs
        values = dict(zip(names, primals, strict=True))
        chunks = stacked_chunks(
            functools.partial(_strided_chunk_of, axes=op_axes, chunk=chunk, stride=stride),
            values, range(total // chunk))

        def forward_one(h, piece):
            prepared = forms.prepare(piece)
            return forms.step(h, prepared)[0], h[1]

        _, entering = jax.lax.scan(forward_one, forms.init({}), chunks)
        d_out_chunks = d_out.reshape(total // chunk, chunk // stride, VALUE)

        def back_one(d_h, item):
            piece, h_in, d_y = item
            return forms.backward(piece, (None, h_in), d_h, d_y)

        _, d_chunks = jax.lax.scan(back_one, d_final, (chunks, entering, d_out_chunks), reverse=True)
        return tuple(jnp.concatenate(d_chunks[name]) for name in names)

    def ref_adjoint(*xs):
        *primals, d_out, d_final = xs
        _, pull = jax.vjp(reference, *primals)
        return pull((d_out, d_final))

    def adj_draw(seed):
        rng = np.random.default_rng([9715, seed])
        return (*drawn(seed),
                jnp.asarray(rng.standard_normal((readouts, VALUE)), jnp.float32),
                jnp.asarray(rng.standard_normal((KEY, VALUE)), jnp.float32))

    with generation.assumed(target):
        assert_as_exact(jax.jit(adjoint_run), jax.jit(ref_adjoint), adj_draw,
                        f"{update_fn.__name__} stride={stride} adjoint {target}", seeds=8)


def test_strided_readout_issuer_uses_rectangular_readout_shapes_and_prices_cheaper():
    """On `sm90` pairwise extraction with `readout_stride=3`, scalar-decay (`gated_delta`) and per-key
    (`kimi_delta`) forms issue rectangular readout matmuls (rows `<= T // 3`, never `T`) and price strictly
    below `stride=1` on both marginal readout work and total extracted cost."""
    stride, chunk = 3, 24
    readouts = chunk // stride

    def record_shapes(update_fn, op_axes, draw_fn):
        declared = scan.Scan(update_fn, gated_readout, op_axes, walked="time",
                             state=((KEY, VALUE), jnp.float32), readout_stride=stride)
        forms = scan.derive_scan(declared, saturation=SATURATION)
        names = tuple(op_axes)
        drawn = _strided_draw(draw_fn, stride, chunk)

        def issued_run(*xs):
            products: dict[str, list[tuple[jax.Array, jax.Array]]] = {}

            def issue(role, left, right):
                products.setdefault(role, []).append((left, right))
                return float32_matmul(left, right, precision=STATE_PRECISION)

            piece = dict(zip(names, xs, strict=True))
            state = forms.init(())
            prep = forms.prepare(piece, issue)
            out = forms.mapped(prep, state, None, issue)
            return (out, forms.step(state, prep, issue)[0][1]), products

        reference = _strided_tokenwise(update_fn, gated_readout, stride)
        assert_as_exact(jax.jit(lambda *xs: issued_run(*xs)[0]), jax.jit(reference), drawn,
                        f"issued {update_fn.__name__} stride={stride}", seeds=8)

        # An emitted output also needs the full-width correction of the entering state. Both state
        # products have the same issuer role; only the readout's operands change with the query.
        issued = jax.jit(lambda *xs: issued_run(*xs)[1])
        query, *updates = drawn(0)
        first, second = jax.device_get((issued(query, *updates), issued(-query, *updates)))
        reads = {(left.shape, right.shape) for role, products in first.items()
                 for (left, right), (other_left, other_right) in zip(products, second[role], strict=True)
                 if not np.array_equal(left, other_left) or not np.array_equal(right, other_right)}
        return reads, {(left.shape, right.shape) for left, right in first["gram"]}

    with generation.assumed("sm90"):
        for update, axes, draw_fn in ((gated_delta, GATED, gated_draw), (kimi_delta, KIMI, kimi_draw)):
            reads, grams = record_shapes(update, axes, draw_fn)
            assert ((readouts, KEY), (KEY, VALUE)) in reads
            assert ((readouts, chunk), (chunk, VALUE)) in reads
            assert all(left[0] <= readouts for left, _ in reads), reads
            scores = {(left, right) for left, right in reads if right[1] != VALUE}
            if update is gated_delta:
                assert scores == {((readouts, KEY), (KEY, chunk))}
                assert grams == {((chunk, KEY), (KEY, chunk))}
            else:
                assert scores and all(left[1] == right[0] == KEY for left, right in scores)

        for decay_keys in (1, KEY):
            full_ext = linear_scan.Extents(chunk, KEY, VALUE, decay_keys, readout_stride=1)
            strided_ext = linear_scan.Extents(chunk, KEY, VALUE, decay_keys, readout_stride=stride)
            full = scan._form(full_ext, corrected=True, saturation=SATURATION)
            strided = scan._form(strided_ext, corrected=True, saturation=SATURATION)
            assert strided.price.value < full.price.value
            q_gram = linear_scan.Chunk.gram(
                linear_scan.Chunk.token("Q"), linear_scan.Chunk.token("B"), 0,
                linear_scan.decayed_by("between"))
            full_work = linear_scan._work(
                q_gram, full_ext, lambda c: (chunk, KEY), STATE_PRECISION)
            strided_work = linear_scan._work(
                q_gram, strided_ext,
                lambda c: (readouts, KEY) if c == linear_scan.Chunk.token("Q") else (chunk, KEY),
                STATE_PRECISION)
            assert strided_work.operations < full_work.operations


def test_strided_per_key_factored_preserves_update_space_tile_reference():
    """At `stride=3` (`SUB` update-space tiles), the pair from write row 0 to the first emitting row past
    `SUB` must factor around update row `SUB - 1` (not shifted earlier): log decays `-60` at rows `SUB - 1`
    and `SUB`, with `k[0, 0] = 2^100` (inside `scores = Q B^T exp(...)`) and O(1) `v` and `q`, retain a finite
    contribution (`~9.7e-23`) instead of flushing the score contraction to zero; also exercises `stride > SUB`
    empty emitting tiles (`stride = 2 * SUB, chunk = 4 * SUB`)."""
    sub = recurrence_algebra.SUB
    stride = 3
    emit_row = sub // stride + 1
    chunk = (emit_row + 2) * stride
    readouts = chunk // stride

    def per_key_plain(h, q, k, v, g):
        del q
        return jnp.exp(g)[:, None] * h + k[:, None] * v[None, :]

    def per_key_readout(h, q, k, v, g):
        del k, v, g
        return q @ h

    ops = {"q": ("time", "key"), "k": ("time", "key"), "v": ("time", "value"), "g": ("time", "key")}
    declared = scan.Scan(per_key_plain, per_key_readout, ops, walked="time",
                         state=((KEY, VALUE), jnp.float32), readout_stride=stride)
    reference = _strided_tokenwise(per_key_plain, per_key_readout, stride)

    def draw_boundary(seed):
        rng = np.random.default_rng([97153, seed])
        g = np.zeros((chunk, KEY), np.float32)
        g[sub - 1, 0] = -60.0 + float(rng.uniform(-0.25, 0.25))
        g[sub, 0] = -60.0 + float(rng.uniform(-0.25, 0.25))
        k = np.zeros((chunk, KEY), np.float32)
        k[0, 0] = np.float32(2.0 ** 100 * rng.uniform(0.5, 1.5))
        v = np.zeros((chunk, VALUE), np.float32)
        v[0, 0] = float(rng.uniform(0.5, 1.5))
        q = np.zeros((readouts, KEY), np.float32)
        q[emit_row, 0] = float(rng.uniform(0.5, 1.5))
        return tuple(jnp.asarray(x) for x in (q, k, v, g))

    with generation.assumed("sm90"):
        form = scan._form(linear_scan.Extents(chunk, KEY, VALUE, KEY, readout_stride=stride),
                          corrected=False, saturation=SATURATION)
        assert not linear_scan.looped((form.outputs, form.state))
        forms = scan.derive_scan(declared, saturation=SATURATION)

        def chunk_run(q, k, v, g):
            prep = forms.prepare({"q": q, "k": k, "v": v, "g": g})
            return forms.mapped(prep, forms.init(()))

        out_sample = jax.jit(chunk_run)(*draw_boundary(0))
        assert float(np.asarray(out_sample)[emit_row, 0]) > 1e-24
        assert_as_exact(jax.jit(chunk_run), jax.jit(lambda *xs: reference(*xs)[0]), draw_boundary,
                        "strided per-key SUB reference boundary", seeds=8)

        big_stride, big_chunk = 2 * sub, 4 * sub
        big_forms = scan.derive_scan(dataclasses.replace(declared, readout_stride=big_stride),
                                     saturation=SATURATION)
        big_ref = _strided_tokenwise(per_key_plain, per_key_readout, big_stride)

        def big_draw(seed):
            rng = np.random.default_rng([97154, seed])
            return (jnp.asarray(rng.standard_normal((big_chunk // big_stride, KEY)), jnp.float32),
                    jnp.asarray(rng.standard_normal((big_chunk, KEY)) / np.sqrt(KEY), jnp.float32),
                    jnp.asarray(rng.standard_normal((big_chunk, VALUE)), jnp.float32),
                    jnp.asarray(-rng.uniform(0.05, 0.25, (big_chunk, KEY)), jnp.float32))

        def big_run(q, k, v, g):
            prep = big_forms.prepare({"q": q, "k": k, "v": v, "g": g})
            return big_forms.mapped(prep, big_forms.init(())), big_forms.step(big_forms.init(()), prep)[0][1]

        assert_as_exact(jax.jit(big_run), jax.jit(big_ref), big_draw, "strided per-key stride>SUB", seeds=8)


@pytest.mark.parametrize(("stride", "origin", "through"), [
    (2, 2, 21), (3, 3, 20), (3, 2, 21),
], ids=["s2-aligned", "s3-aligned", "s3-offstride"])
def test_strided_readout_window_and_forked_hooks_match_unstrided(stride, origin, through):
    """Forked document segments (`prepare(chunk, window=(origin, through))`, `replay` and `backward` with
    `walked` hooks) under `readout_stride > 1`, including a declared `reset` operand (`_unreset`) and
    off-stride boundaries, keep update-space indices while emitting and differentiating `T // stride` rows."""
    chunk = 24
    readouts = chunk // stride
    names = tuple(GATED)
    ops_reset = {**GATED, "first": ("time",)}
    declared = scan.Scan(gated_delta, gated_readout, ops_reset, walked="time",
                         state=((KEY, VALUE), jnp.float32), reset="first", readout_stride=stride)
    forms_full = scan.derive_scan(dataclasses.replace(declared, readout_stride=1), saturation=SATURATION)
    forms_strided = scan.derive_scan(declared, saturation=SATURATION)
    first_mask = jnp.zeros((chunk,), bool).at[origin].set(True)

    def window_draw(seed):
        rng = np.random.default_rng([97151, stride, origin, seed])
        parts = [part[:chunk] for part in gated_draw(seed)]
        return (*parts, jnp.asarray(rng.standard_normal((KEY, VALUE)), jnp.float32))

    def strided_window(*xs):
        *parts, h0 = xs
        chunk_map = {**dict(zip(names, parts, strict=True)), "first": first_mask}
        strided_map = {**chunk_map, "q": chunk_map["q"][stride - 1::stride]}
        st0 = (jnp.zeros((KEY,), h0.dtype), h0)
        prep = forms_strided.prepare(strided_map, window=(origin, through))
        out = forms_strided.mapped(prep, st0)
        assert out.shape == (readouts, VALUE)
        return out, forms_strided.step(st0, prep)[0][1]

    def window_ref(*xs):
        q, k, v, g, beta, h0 = xs

        def step(h, token):
            t, qt, kt, vt, gt, bt = token
            inside = (t >= origin) & (t <= through)
            h_next = jnp.where(inside, gated_delta(h, qt, kt, vt, gt, bt), h)
            y = jnp.where(inside, gated_readout(h_next, qt, kt, vt, gt, bt), jnp.zeros((VALUE,), h.dtype))
            return h_next, y

        final, outs = jax.lax.scan(step, h0, (jnp.arange(chunk), q, k, v, g, beta))
        return outs[stride - 1::stride], final

    assert_as_exact(jax.jit(strided_window), jax.jit(window_ref), window_draw,
                    f"strided window stride={stride} origin={origin}", seeds=8)

    def before(t, h, step, carried):
        return jnp.where(t == origin, carried[0], h), step, carried

    def after(t, h, out, carried):
        return out, (carried[0], jnp.where(t == through, h, carried[1]))

    def forked_draw(seed):
        rng = np.random.default_rng([97152, stride, origin, seed])
        parts = [part[:chunk] for part in gated_draw(seed)]
        return (
            *parts,
            jnp.asarray(rng.standard_normal((KEY, VALUE)), jnp.float32),
            jnp.asarray(rng.standard_normal((KEY, VALUE)), jnp.float32),
            jnp.asarray(rng.standard_normal((readouts, VALUE)), jnp.float32),
            jnp.asarray(rng.standard_normal((KEY, VALUE)), jnp.float32),
            jnp.asarray(rng.standard_normal((KEY, VALUE)), jnp.float32),
        )

    def run_forked(forms, xs, *, strided: bool):
        *parts, h0, slot, d_out_s, d_h, d_slot = xs
        chunk_map = {**dict(zip(names, parts, strict=True)), "first": first_mask}
        carried0 = (slot, jnp.zeros_like(slot))
        if strided:
            fed = {**chunk_map, "q": chunk_map["q"][stride - 1::stride]}
            d_out = d_out_s
        else:
            fed = chunk_map
            d_out = jnp.zeros((chunk, VALUE), d_out_s.dtype).at[stride - 1::stride].set(d_out_s)
        out, h, own = forms.replay(fed, h0, (before, after, carried0))
        dh, dops, down = forms.backward(
            fed, (None, h0), d_h, d_out, (before, after, carried0, (jnp.zeros_like(slot), d_slot)))
        if strided:
            assert out.shape == (readouts, VALUE) and dops["q"].shape == (readouts, KEY)
            return (out, h, own[1], dh, dops["q"], *(dops[n] for n in ("k", "v", "g", "beta")), down[0])
        return (out[stride - 1::stride], h, own[1], dh, dops["q"][stride - 1::stride],
                *(dops[n] for n in ("k", "v", "g", "beta")), down[0])

    def forked_ref(*xs):
        q, k, v, g, beta, h0, slot, d_out_s, d_h, d_slot = xs
        carried0 = (slot, jnp.zeros_like(slot))

        def fwd(q_in, k_in, v_in, g_in, beta_in, h_in, carried_in):
            def step(state, token):
                h, own = state
                t, qt, kt, vt, gt, bt = token
                # The replay's hooks (`before(t, h, step, carried)`, `after(t, h, out, carried)`), the step
                # unread here.
                h, _, own = before(t, h, None, own)
                h = gated_delta(h, qt, kt, vt, gt, bt)
                out, own = after(t, h, gated_readout(h, qt, kt, vt, gt, bt), own)
                return (h, own), out

            (h_end, own_end), outs = jax.lax.scan(
                step, (h_in, carried_in), (jnp.arange(chunk), q_in, k_in, v_in, g_in, beta_in))
            return outs[stride - 1::stride], h_end, own_end[1]

        (out_f, h_f, own_f), pull = jax.vjp(fwd, q, k, v, g, beta, h0, carried0)
        dq_f, dk_f, dv_f, dg_f, dbeta_f, dh_f, down_f = pull((d_out_s, d_h, d_slot))
        return out_f, h_f, own_f, dh_f, dq_f[stride - 1::stride], dk_f, dv_f, dg_f, dbeta_f, down_f[0]

    assert_as_exact(jax.jit(lambda *xs: run_forked(forms_strided, xs, strided=True)),
                    jax.jit(lambda *xs: run_forked(forms_full, xs, strided=False)), forked_draw,
                    f"strided forked hooks stride={stride} origin={origin}", seeds=8,
                    truth_fn=jax.jit(forked_ref))


def test_strided_readout_shared_unused_and_subnormal_reader_scale():
    """Strided readouts handle shared update+readout operands (`skip * x`), unused walked operands (`aux`
    kept out of validation with zero cotangent), and subnormal static reader scales (`_unlanded_split`)."""
    stride, chunk = 2, 16
    forms_full = scan.derive_scan(DECLARED, saturation=SATURATION)
    forms_strided = scan.derive_scan(dataclasses.replace(DECLARED, readout_stride=stride),
                                     saturation=SATURATION)

    def ssd_draw(seed):
        return tuple(part[:chunk] for part in draw(seed))

    def ssd_strided(x, dt, B, C):
        vals = operands(x, dt, B, C)
        out = forms_strided.mapped(forms_strided.prepare({**vals, "C": C[stride - 1::stride]}),
                                   forms_strided.init({}))
        assert out.shape == (chunk // stride, WIDTH)
        return out

    def ssd_full(x, dt, B, C):
        return forms_full.mapped(forms_full.prepare(operands(x, dt, B, C)), forms_full.init({}))[
            stride - 1::stride]

    assert_as_exact(jax.jit(ssd_strided), jax.jit(ssd_full), ssd_draw,
                    "strided SSD shared skip operand", seeds=8)

    # Unused walked operand (`aux`) with update length must not fail readout-length validation.
    def update_with_aux(h, q, k, v, g, beta, aux):
        del aux
        return gated_delta(h, q, k, v, g, beta)

    def readout_with_aux(h, q, k, v, g, beta, aux):
        del aux
        return gated_readout(h, q, k, v, g, beta)

    aux_ops = {**GATED, "aux": ("time",)}
    forms_aux = scan.derive_scan(scan.Scan(update_with_aux, readout_with_aux, aux_ops, walked="time",
                                           state=((KEY, VALUE), jnp.float32), readout_stride=stride),
                                 saturation=SATURATION)
    q, k, v, g, beta = (part[:chunk] for part in gated_draw(4))
    piece = {"q": q[stride - 1::stride], "k": k, "v": v, "g": g, "beta": beta,
             "aux": jnp.ones((chunk,), jnp.float32)}
    out_aux = forms_aux.mapped(forms_aux.prepare(piece), forms_aux.init(()))
    assert out_aux.shape == (chunk // stride, VALUE)
    _, dops_aux = forms_aux.backward(
        piece, (None, jnp.zeros((KEY, VALUE), jnp.float32)), jnp.ones((KEY, VALUE), jnp.float32),
        jnp.ones((chunk // stride, VALUE), jnp.float32))
    assert dops_aux["aux"].shape == (chunk,)
    np.testing.assert_array_equal(np.asarray(dops_aux["aux"]), np.zeros((chunk,), np.float32))

    tiny = np.float32(2.0 ** -140)

    def tiny_readout(h, q, k, v, g, beta):
        del k, v, g, beta
        return (q @ h) * tiny

    f_full = scan.derive_scan(scan.Scan(gated_delta, tiny_readout, GATED, walked="time",
                                        state=((KEY, VALUE), jnp.float32)), saturation=SATURATION)
    f_strided = scan.derive_scan(scan.Scan(gated_delta, tiny_readout, GATED, walked="time",
                                           state=((KEY, VALUE), jnp.float32), readout_stride=stride),
                                 saturation=SATURATION)

    def tiny_draw(seed):
        q, k, v, g, beta = (part[:chunk] for part in gated_draw(seed))
        return q, k, v * jnp.float32(2.0 ** 100), g, beta

    def tiny_strided(q, k, v, g, beta):
        piece_g = {"q": q[stride - 1::stride], "k": k, "v": v, "g": g, "beta": beta}
        out = f_strided.mapped(f_strided.prepare(piece_g), f_strided.init(()))
        assert out.shape == (chunk // stride, VALUE)
        return out

    def tiny_full(q, k, v, g, beta):
        piece_g = {"q": q, "k": k, "v": v, "g": g, "beta": beta}
        return f_full.mapped(f_full.prepare(piece_g), f_full.init(()))[stride - 1::stride]

    assert_as_exact(jax.jit(tiny_strided), jax.jit(tiny_full), tiny_draw,
                    "strided subnormal reader scale", seeds=8)


def test_strided_readout_unwalked_query_and_reset_only_clock():
    """Unwalked shared queries (`q: ("key",)`, empty `readout_along` needing `axis_size=count // stride`) and
    reset-only update timelines (sole walked update operand surviving `_unreset`) work across `prepare`,
    `replay`, and `backward`."""
    stride, chunk = 2, 16
    shared_ops = {**GATED, "q": ("key",)}
    shared_forms = scan.derive_scan(scan.Scan(gated_delta, gated_readout, shared_ops, walked="time",
                                              state=((KEY, VALUE), jnp.float32), readout_stride=stride),
                                    saturation=SATURATION)

    def shared_draw(seed):
        rng = np.random.default_rng([97155, seed])
        q0, k0, v0, g0, b0 = (part[:chunk] for part in gated_draw(seed))
        return (q0[0], k0, v0, g0, b0,
                jnp.asarray(rng.standard_normal((chunk // stride, VALUE)), jnp.float32),
                jnp.asarray(rng.standard_normal((KEY, VALUE)), jnp.float32))

    def shared_run(q_one, k0, v0, g0, b0, d_out, d_h):
        piece = {"q": q_one, "k": k0, "v": v0, "g": g0, "beta": b0}
        st = shared_forms.init(())
        prep = shared_forms.prepare(piece)
        out_p = shared_forms.mapped(prep, st)
        out_r, h_r = shared_forms.replay(piece, st[1])
        _, dops = shared_forms.backward(piece, (None, st[1]), d_h, d_out)
        assert out_p.shape == (chunk // stride, VALUE) and dops["q"].shape == (KEY,)
        return out_p, out_r, h_r, dops["q"]

    def shared_ref(q_one, k0, v0, g0, b0, d_out, d_h):
        def fwd(q_v, k_v, v_v, g_v, b_v):
            q_rep = jnp.broadcast_to(q_v, (chunk // stride, KEY))
            return _strided_tokenwise(gated_delta, gated_readout, stride)(q_rep, k_v, v_v, g_v, b_v)

        (out_f, h_f), pull = jax.vjp(fwd, q_one, k0, v0, g0, b0)
        dq, *_ = pull((d_out, d_h))
        return out_f, out_f, h_f, dq

    assert_as_exact(jax.jit(shared_run), jax.jit(shared_ref), shared_draw,
                    "strided unwalked shared query", seeds=8)

    def const_update(h, q, k, v, g):
        del q
        return jnp.exp(g) * h + k[:, None] * v[None, :]

    def const_readout(h, q, k, v, g):
        del k, v, g
        return q @ h

    clock_ops = {"q": ("time", "key"), "k": ("key",), "v": ("value",), "g": (), "first": ("time",)}
    clock_forms = scan.derive_scan(scan.Scan(const_update, const_readout, clock_ops, walked="time",
                                             state=((KEY, VALUE), jnp.float32), reset="first",
                                             readout_stride=stride), saturation=SATURATION)
    q, k, v, g, _ = (part[:chunk] for part in gated_draw(6))
    clock_piece = {"q": q[stride - 1::stride], "k": k[0], "v": v[0], "g": g[0],
                   "first": jnp.zeros((chunk,), bool)}
    h0 = jnp.zeros((KEY, VALUE), jnp.float32)
    prep_w = clock_forms.prepare(clock_piece, window=(0, chunk - 1))
    assert clock_forms.mapped(prep_w, clock_forms.init(())).shape == (chunk // stride, VALUE)
    hooks = (lambda t, h, step, c: (h, step, c), lambda t, h, y, c: (y, c), ())
    out_c, _, _ = clock_forms.replay(clock_piece, h0, hooks)
    assert out_c.shape == (chunk // stride, VALUE)


def test_strided_readout_validation_refusals():
    """Invalid `readout_stride` configurations refuse cleanly at both `scan` and `linear_scan` boundaries."""
    with pytest.raises(Refused):
        scan.derive_scan(scan.Scan(gated_delta, gated_readout, GATED, walked="time",
                                   state=((KEY, VALUE), jnp.float32), readout_stride=0),
                         saturation=SATURATION)
    with pytest.raises(Refused):
        scan.derive_scan(scan.Scan(gated_delta, gated_readout, GATED, walked="time",
                                   state=(((KEY, VALUE), jnp.float32), ((KEY, VALUE), jnp.float32)),
                                   readout_stride=2), saturation=SATURATION)

    chunk = 16
    drawn = {name: part[:chunk] for name, part in zip(GATED, gated_draw(0), strict=True)}
    forms_s3 = scan.derive_scan(scan.Scan(gated_delta, gated_readout, GATED, walked="time",
                                          state=((KEY, VALUE), jnp.float32), readout_stride=3),
                                saturation=SATURATION)
    with pytest.raises(Refused):
        forms_s3.prepare({**drawn, "q": drawn["q"][:5]})

    forms_s2 = scan.derive_scan(scan.Scan(gated_delta, gated_readout, GATED, walked="time",
                                          state=((KEY, VALUE), jnp.float32), readout_stride=2),
                                saturation=SATURATION)
    with pytest.raises(Refused):
        forms_s2.prepare(drawn)

    forms_before = scan.derive_scan(scan.Scan(gated_delta, gated_readout, GATED, walked="time",
                                              state=((KEY, VALUE), jnp.float32), reads="before",
                                              readout_stride=2), saturation=SATURATION)
    with pytest.raises(Refused):
        forms_before.prepare({**drawn, "q": drawn["q"][::2]})

    def values_readout(h, q, k, v, g, beta):
        del k, v, g, beta
        return h @ q

    v_ops = {**GATED, "q": ("time", "value")}
    forms_vr = scan.derive_scan(scan.Scan(gated_delta, values_readout, v_ops, walked="time",
                                          state=((KEY, VALUE), jnp.float32), readout_stride=2),
                                saturation=SATURATION)
    with pytest.raises(Refused):
        forms_vr.prepare({**drawn, "q": jnp.zeros((chunk // 2, VALUE), jnp.float32)})

    with generation.assumed("sm90"):
        for bad in (
            linear_scan.Extents(8, KEY, VALUE, 1, across=True, readout_stride=2),
            linear_scan.Extents(8, KEY, VALUE, 1, values_read=True, readout_stride=2),
            linear_scan.Extents(9, KEY, VALUE, 1, readout_stride=2),
        ):
            with pytest.raises(Refused):
                scan._form(bad, corrected=False, saturation=SATURATION)
