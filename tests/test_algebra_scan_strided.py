"""Strided-readout chunk forms (`dew.algebra.scan.Scan.readout_stride > 1`, row 9715): DeltaProduct
(`substeps > 1`, scalar and per-key decays) and untied-erase (`stride=2`) updates that step `stride` times per
logical token while emitting `T // stride` outputs, consuming `T // stride` readout operands and cotangents,
issuing rectangular `(T // stride, ...)` readout matmuls, pricing strictly below unstrided forms, and
preserving update-space forked `window` / `walked` hook indices."""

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
from dew.nn.precision import float32_matmul


def _strided_draw(draw_fn, stride: int, total: int, q_index: int = 0):
    """Wrap a token draw so the readout-only operand at `q_index` keeps only every `stride`-th row."""
    def drawn(seed):
        parts = list(draw_fn(seed))
        parts = [part[:total] for part in parts]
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


def _chunk_step(forms, state, piece):
    prepared = forms.prepare(piece)
    return forms.step(state, prepared)[0], forms.mapped(prepared, state)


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
            state, outputs = jax.lax.scan(functools.partial(_chunk_step, forms), forms.init({}), chunks)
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
    """With `readout_stride=3`, scalar-decay (`gated_delta`) and per-key (`kimi_delta`) forms issue
    rectangular `(T // 3, ...)` readout matmuls and `linear_scan.derive` prices strictly below `stride=1`."""
    stride, chunk = 3, 24
    readouts = chunk // stride
    sub = recurrence_algebra.SUB

    def record_shapes(update_fn, op_axes, draw_fn):
        declared = scan.Scan(update_fn, gated_readout, op_axes, walked="time",
                             state=((KEY, VALUE), jnp.float32), readout_stride=stride)
        forms = scan.derive_scan(declared, saturation=SATURATION)
        piece = dict(zip(op_axes, _strided_draw(draw_fn, stride, chunk)(0), strict=True))
        shapes: dict[str, list[tuple[tuple[int, ...], tuple[int, ...]]]] = {}

        def issue(role, left, right):
            shapes.setdefault(role, []).append((left.shape, right.shape))
            return float32_matmul(left, right)

        state = forms.init(())
        plain = forms.prepare(piece)
        expected = forms.mapped(plain, state), forms.step(state, plain)[0][1]
        issued = forms.prepare(piece, issue)
        made = forms.mapped(issued, state, None, issue), forms.step(state, issued, issue)[0][1]
        assert made[0].shape == (readouts, VALUE)
        np.testing.assert_array_equal(np.asarray(made[0]), np.asarray(expected[0]))
        np.testing.assert_array_equal(np.asarray(made[1]), np.asarray(expected[1]))
        return shapes

    scalar_shapes = record_shapes(gated_delta, GATED, gated_draw)
    assert any(left == (readouts, KEY) and right == (KEY, chunk) for left, right in scalar_shapes["scores"])
    assert any(left == (chunk, KEY) and right == (KEY, chunk) for left, right in scalar_shapes["gram"])
    assert any(left == (readouts, KEY) and right == (KEY, VALUE)
               for left, right in scalar_shapes["readout_memory"])
    assert any(left == (readouts, chunk) and right == (chunk, VALUE)
               for left, right in scalar_shapes["readout_local"])

    per_key_shapes = record_shapes(kimi_delta, KIMI, kimi_draw)
    sub_rows = max(1, sub // stride)
    assert any(left == (sub_rows, KEY) and right == (KEY, sub_rows * stride)
               for left, right in per_key_shapes["scores"])
    assert all(left == (sub, KEY) and right == (KEY, sub) for left, right in per_key_shapes["gram"])
    assert any(left == (readouts, KEY) and right == (KEY, VALUE)
               for left, right in per_key_shapes["readout_memory"])
    assert any(left == (readouts, chunk) and right == (chunk, VALUE)
               for left, right in per_key_shapes["readout_local"])

    with generation.assumed("sm90"):
        for decay_keys in (1, KEY):
            full = scan._form(linear_scan.Extents(chunk, KEY, VALUE, decay_keys, readout_stride=1),
                              corrected=True, saturation=SATURATION)
            strided = scan._form(linear_scan.Extents(chunk, KEY, VALUE, decay_keys, readout_stride=stride),
                                 corrected=True, saturation=SATURATION)
            assert strided.price.value < full.price.value


@pytest.mark.parametrize("stride", [2, 3], ids=["s2", "s3"])
def test_strided_readout_window_and_forked_hooks_match_unstrided(stride):
    """Forked document segments (`prepare(chunk, window=(origin, through))`, `replay` and `backward` with
    `walked` hooks) under `readout_stride > 1` keep update-space boundaries and hook indices while emitting
    and differentiating `T // stride` outputs (check 1)."""
    chunk = 24
    readouts = chunk // stride
    origin, through = stride, chunk - stride - 1
    names = tuple(GATED)
    base = scan.Scan(gated_delta, gated_readout, GATED, walked="time",
                     state=((KEY, VALUE), jnp.float32), readout_stride=1)
    forms_full = scan.derive_scan(base, saturation=SATURATION)
    forms_strided = scan.derive_scan(dataclasses.replace(base, readout_stride=stride), saturation=SATURATION)

    def window_draw(seed):
        rng = np.random.default_rng([97151, stride, seed])
        parts = [part[:chunk] for part in gated_draw(seed)]
        return (*parts, jnp.asarray(rng.standard_normal((KEY, VALUE)), jnp.float32))

    def strided_window(*xs):
        *parts, h0 = xs
        chunk_map = dict(zip(names, parts, strict=True))
        strided_map = {**chunk_map, "q": chunk_map["q"][stride - 1::stride]}
        st0 = (jnp.zeros((KEY,), h0.dtype), h0)
        prep = forms_strided.prepare(strided_map, window=(origin, through))
        out = forms_strided.mapped(prep, st0)
        assert out.shape == (readouts, VALUE)
        return out, forms_strided.step(st0, prep)[0][1]

    def full_window(*xs):
        *parts, h0 = xs
        chunk_map = dict(zip(names, parts, strict=True))
        st0 = (jnp.zeros((KEY,), h0.dtype), h0)
        prep = forms_full.prepare(chunk_map, window=(origin, through))
        return forms_full.mapped(prep, st0)[stride - 1::stride], forms_full.step(st0, prep)[0][1]

    assert_as_exact(jax.jit(strided_window), jax.jit(full_window), window_draw,
                    f"strided window stride={stride}", seeds=8)

    def before(t, h, carried):
        return jnp.where(t == origin, carried[0], h), carried

    def after(t, h, carried):
        return (carried[0], jnp.where(t == through, h, carried[1]))

    def forked_draw(seed):
        rng = np.random.default_rng([97152, stride, seed])
        parts = [part[:chunk] for part in gated_draw(seed)]
        return (
            *parts,
            jnp.asarray(rng.standard_normal((KEY, VALUE)), jnp.float32),
            jnp.asarray(rng.standard_normal((KEY, VALUE)), jnp.float32),
            jnp.asarray(rng.standard_normal((readouts, VALUE)), jnp.float32),
            jnp.asarray(rng.standard_normal((KEY, VALUE)), jnp.float32),
            jnp.asarray(rng.standard_normal((KEY, VALUE)), jnp.float32),
        )

    def strided_forked(*xs):
        *parts, h0, slot, d_out_s, d_h, d_slot = xs
        chunk_map = dict(zip(names, parts, strict=True))
        strided_map = {**chunk_map, "q": chunk_map["q"][stride - 1::stride]}
        carried0 = (slot, jnp.zeros_like(slot))
        out_s, h_s, own_s = forms_strided.replay(strided_map, h0, (before, after, carried0))
        dh_s, dops_s, down_s = forms_strided.backward(
            strided_map, (None, h0), d_h, d_out_s, (before, after, carried0, (jnp.zeros_like(slot), d_slot)))
        assert out_s.shape == (readouts, VALUE)
        assert dops_s["q"].shape == (readouts, KEY)
        return (out_s, h_s, own_s[1], dh_s, dops_s["q"],
                *(dops_s[n] for n in ("k", "v", "g", "beta")), down_s[0])

    def full_forked(*xs):
        *parts, h0, slot, d_out_s, d_h, d_slot = xs
        chunk_map = dict(zip(names, parts, strict=True))
        carried0 = (slot, jnp.zeros_like(slot))
        out_f, h_f, own_f = forms_full.replay(chunk_map, h0, (before, after, carried0))
        d_out_f = jnp.zeros((chunk, VALUE), d_out_s.dtype).at[stride - 1::stride].set(d_out_s)
        dh_f, dops_f, down_f = forms_full.backward(
            chunk_map, (None, h0), d_h, d_out_f, (before, after, carried0, (jnp.zeros_like(slot), d_slot)))
        return (out_f[stride - 1::stride], h_f, own_f[1], dh_f, dops_f["q"][stride - 1::stride],
                *(dops_f[n] for n in ("k", "v", "g", "beta")), down_f[0])

    assert_as_exact(jax.jit(strided_forked), jax.jit(full_forked), forked_draw,
                    f"strided forked hooks stride={stride}", seeds=8)


def test_strided_readout_shared_operand_and_subnormal_reader_scale():
    """A strided readout reading both a readout-only operand (`C`) and an update-rate operand (`x` in SSD's
    skip), plus a subnormal static reader scale (`_unlanded_split`) with `readout_stride=2` (check 1)."""
    stride, chunk = 2, 16
    forms_full = scan.derive_scan(DECLARED, saturation=SATURATION)
    forms_strided = scan.derive_scan(dataclasses.replace(DECLARED, readout_stride=stride),
                                     saturation=SATURATION)

    def ssd_draw(seed):
        return tuple(part[:chunk] for part in draw(seed))

    def ssd_strided(x, dt, B, C):
        vals = operands(x, dt, B, C)
        st = forms_strided.init({})
        out = forms_strided.mapped(forms_strided.prepare({**vals, "C": C[stride - 1::stride]}), st)
        assert out.shape == (chunk // stride, WIDTH)
        return out

    def ssd_full(x, dt, B, C):
        return forms_full.mapped(forms_full.prepare(operands(x, dt, B, C)), forms_full.init({}))[
            stride - 1::stride]

    assert_as_exact(jax.jit(ssd_strided), jax.jit(ssd_full), ssd_draw,
                    "strided SSD shared skip operand", seeds=8)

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
        piece = {"q": q[stride - 1::stride], "k": k, "v": v, "g": g, "beta": beta}
        out = f_strided.mapped(f_strided.prepare(piece), f_strided.init(()))
        assert out.shape == (chunk // stride, VALUE)
        return out

    def tiny_full(q, k, v, g, beta):
        piece = {"q": q, "k": k, "v": v, "g": g, "beta": beta}
        return f_full.mapped(f_full.prepare(piece), f_full.init(()))[stride - 1::stride]

    assert_as_exact(jax.jit(tiny_strided), jax.jit(tiny_full), tiny_draw,
                    "strided subnormal reader scale", seeds=8)


def test_strided_readout_validation_refusals():
    """Invalid `readout_stride` configurations refuse cleanly."""
    with pytest.raises(Refused, match="at least 1"):
        scan.derive_scan(scan.Scan(gated_delta, gated_readout, GATED, walked="time",
                                   state=((KEY, VALUE), jnp.float32), readout_stride=0),
                         saturation=SATURATION)
    with pytest.raises(Refused, match="coupled pair"):
        scan.derive_scan(scan.Scan(gated_delta, gated_readout, GATED, walked="time",
                                   state=(((KEY, VALUE), jnp.float32), ((KEY, VALUE), jnp.float32)),
                                   readout_stride=2), saturation=SATURATION)

    chunk = 16
    drawn = {name: part[:chunk] for name, part in zip(GATED, gated_draw(0), strict=True)}
    forms_s3 = scan.derive_scan(scan.Scan(gated_delta, gated_readout, GATED, walked="time",
                                          state=((KEY, VALUE), jnp.float32), readout_stride=3),
                                saturation=SATURATION)
    with pytest.raises(Refused, match="not divisible by readout_stride=3"):
        forms_s3.prepare({**drawn, "q": drawn["q"][:5]})

    forms_s2 = scan.derive_scan(scan.Scan(gated_delta, gated_readout, GATED, walked="time",
                                          state=((KEY, VALUE), jnp.float32), readout_stride=2),
                                saturation=SATURATION)
    with pytest.raises(Refused, match="expected 8"):
        forms_s2.prepare(drawn)

    forms_before = scan.derive_scan(scan.Scan(gated_delta, gated_readout, GATED, walked="time",
                                              state=((KEY, VALUE), jnp.float32), reads="before",
                                              readout_stride=2), saturation=SATURATION)
    with pytest.raises(Refused, match="requires reads='after'"):
        forms_before.prepare({**drawn, "q": drawn["q"][::2]})

    def values_readout(h, q, k, v, g, beta):
        del k, v, g, beta
        return h @ q

    v_ops = {**GATED, "q": ("time", "value")}
    forms_vr = scan.derive_scan(scan.Scan(gated_delta, values_readout, v_ops, walked="time",
                                          state=((KEY, VALUE), jnp.float32), readout_stride=2),
                                saturation=SATURATION)
    with pytest.raises(Refused, match="values or value decay"):
        forms_vr.prepare({**drawn, "q": jnp.zeros((chunk // 2, VALUE), jnp.float32)})
