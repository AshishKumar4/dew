"""Structural `readout_stride` on the Mosaic GPU recurrence template (row 9715, DeltaProduct `substeps`):
keeps queries and outputs at length `S` instead of `m * S`, scales output/score FLOPs by `1/m`, enables fused
`OutputNorm` epilogues for `substeps in (2, 4)`, holds check 1 against `token_by_token`/`document_by_document`
(fp32 accurate) and `fla` (bf16), and compiles spill-free across sm80/sm90/sm100."""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU, lowers
from jax.sharding import Mesh
from reference_error import FEWEST_SEEDS, assert_as_exact, with_gradients
from test_recurrence_chunk import (
    CHUNK,
    LENGTH,
    PACKED_DOCUMENTS,
    Chunk,
    chunk_on,
    cotangents,
    document_by_document,
    draw,
    entered_draw,
    entering_documents,
    marked,
    token_by_token,
)

from dew.nn import norms
from dew.nn.kernels import generation, recurrence, recurrence_chunk
from dew.nn.kernels.lowered import kernel_launches
from dew.nn.kernels.templates.recurrence import mainloop, template

pytestmark = pytest.mark.kernel


def _differentiated(fn):
    """`fn` wrapped with its VJP for check-1 accuracy comparisons."""
    return jax.jit(with_gradients(fn))


def _hooks(substeps: int, *, output: norms.OutputNorm | None = None) -> recurrence.Hooks:
    """DeltaProduct hooks with `substeps` updates per token."""
    return recurrence.Hooks(decay="scalar", l2norm=True, substeps=substeps, output=output)


def _cast_bf16(operands: Chunk) -> Chunk:
    """Cast low-precision operands to bf16 while keeping log_decay and state in fp32."""
    return dataclasses.replace(
        operands,
        query=operands.query.astype(jnp.bfloat16),
        key=operands.key.astype(jnp.bfloat16),
        value=operands.value.astype(jnp.bfloat16),
        beta=None if operands.beta is None else operands.beta.astype(jnp.bfloat16),
        z=None if operands.z is None else operands.z.astype(jnp.bfloat16),
        weight=None if operands.weight is None else operands.weight.astype(jnp.bfloat16),
    )


def _substep_draw(hooks: recurrence.Hooks, *, length: int, bf16: bool = False, forked: bool = False):
    """Draw `(operands, cotangents)` of `length` tokens (`length * hooks.substeps` updates)."""
    every = hooks.substeps

    def one(seed: int):
        if forked:
            raw, (out, final) = entered_draw(hooks, seed, entries=True, length=length * every)
        else:
            (raw,) = draw(hooks, packed=False, seed=seed, length=length * every, key_width=32, value_width=32)
            out, final = cotangents(raw, seed)
        operands = dataclasses.replace(raw, query=raw.query[:, ::every], log_decay=raw.log_decay[:, ::every],
                                       z=None if raw.z is None else raw.z[:, ::every])
        out = out[:, ::every]
        if bf16:
            operands, out = _cast_bf16(operands), out.astype(jnp.bfloat16)
        return operands, (out, final)

    return one


@pytest.mark.parametrize('substeps, mode, precision', [
    pytest.param(2, 'unforked', 'fp32', id='fp32-unforked-2',
                 marks=pytest.mark.check1_shards(seeds=8, per_task=8)),
    pytest.param(4, 'unforked', 'fp32', id='fp32-unforked-4',
                 marks=pytest.mark.check1_shards(seeds=8, per_task=8)),
    pytest.param(2, 'ragged', 'fp32', id='fp32-ragged-2',
                 marks=pytest.mark.check1_shards(seeds=8, per_task=8)),
    pytest.param(4, 'ragged', 'fp32', id='fp32-ragged-4',
                 marks=pytest.mark.check1_shards(seeds=8, per_task=8)),
    pytest.param(2, 'packed', 'fp32', id='fp32-packed-2',
                 marks=pytest.mark.check1_shards(seeds=8, per_task=8)),
    pytest.param(4, 'packed', 'fp32', id='fp32-packed-4',
                 marks=pytest.mark.check1_shards(seeds=8, per_task=8)),
    pytest.param(2, 'forked', 'fp32', id='fp32-forked-2',
                 marks=pytest.mark.check1_shards(seeds=8, per_task=8)),
    pytest.param(4, 'forked', 'fp32', id='fp32-forked-4',
                 marks=pytest.mark.check1_shards(seeds=8, per_task=8)),
    pytest.param(2, 'normed_fwd', 'fp32', id='fp32-normed_fwd-2',
                 marks=pytest.mark.check1_shards(seeds=8, per_task=8)),
    pytest.param(4, 'normed_fwd', 'fp32', id='fp32-normed_fwd-4',
                 marks=pytest.mark.check1_shards(seeds=8, per_task=8)),
    pytest.param(2, 'normed_bwd', 'fp32', id='fp32-normed_bwd-2',
                 marks=pytest.mark.check1_shards(seeds=8, per_task=8)),
    pytest.param(4, 'normed_bwd', 'fp32', id='fp32-normed_bwd-4',
                 marks=pytest.mark.check1_shards(seeds=8, per_task=8)),
    pytest.param(2, 'unforked', 'bf16', id='bf16-unforked-2',
                 marks=pytest.mark.check1_shards(seeds=8, per_task=2)),
    pytest.param(4, 'unforked', 'bf16', id='bf16-unforked-4',
                 marks=pytest.mark.check1_shards(seeds=8, per_task=2)),
    pytest.param(2, 'ragged', 'bf16', id='bf16-ragged-2',
                 marks=pytest.mark.check1_shards(seeds=8, per_task=2)),
    pytest.param(4, 'ragged', 'bf16', id='bf16-ragged-4',
                 marks=pytest.mark.check1_shards(seeds=8, per_task=2)),
    pytest.param(2, 'packed', 'bf16', id='bf16-packed-2',
                 marks=pytest.mark.check1_shards(seeds=8, per_task=2)),
    pytest.param(4, 'packed', 'bf16', id='bf16-packed-4',
                 marks=pytest.mark.check1_shards(seeds=8, per_task=2)),
    pytest.param(2, 'forked', 'bf16', id='bf16-forked-2',
                 marks=pytest.mark.check1_shards(seeds=8, per_task=2)),
    pytest.param(4, 'forked', 'bf16', id='bf16-forked-4',
                 marks=pytest.mark.check1_shards(seeds=8, per_task=2)),
    pytest.param(2, 'normed_fwd', 'bf16', id='bf16-normed_fwd-2',
                 marks=pytest.mark.check1_shards(seeds=8, per_task=2)),
    pytest.param(4, 'normed_fwd', 'bf16', id='bf16-normed_fwd-4',
                 marks=pytest.mark.check1_shards(seeds=8, per_task=2)),
    pytest.param(2, 'normed_bwd', 'bf16', id='bf16-normed_bwd-2',
                 marks=pytest.mark.check1_shards(seeds=8, per_task=2)),
    pytest.param(4, 'normed_bwd', 'bf16', id='bf16-normed_bwd-4',
                 marks=pytest.mark.check1_shards(seeds=8, per_task=2)),
])
def test_structural_readout_stride_matches_the_token_recurrence(substeps, mode, precision):
    """Check the public structural path's output, final state and adjoint against independent token steps.

    Accurate fp32 runs the actual selector: the exact delta solve exceeds the register budget of a
    Mosaic CTA. BF16 names Mosaic; its oracle is the FLA port, each forked document run on its own,
    with the individual fp64 token updates as truth.
    """
    narrow = precision == 'bf16'
    norm = (norms.OutputNorm(1e-6, read_in='bfloat16' if narrow else None)
            if mode.startswith('normed') else None)
    hooks = _hooks(substeps, output=norm)
    exact = dataclasses.replace(hooks, output=dataclasses.replace(norm, read_in=None)) if norm else hooks
    length = LENGTH if mode == 'forked' else 45 if mode == 'ragged' else 64
    starts = marked(PACKED_DOCUMENTS, length) if mode == 'packed' else None
    policy = generation.numerics()
    if not narrow:
        policy = dataclasses.replace(policy, forms='accurate')

    def arguments(operands):
        if mode == 'forked':
            return entering_documents(operands, by_firsts=False)
        return dataclasses.replace(operands, starts=starts)

    def ours(operands):
        with generation.run_precision(policy):
            if narrow:
                return chunk_on('mosaic_gpu', hooks, arguments(operands), chunk_size=CHUNK)
            return recurrence_chunk.chunk(hooks, arguments(operands), chunk_size=CHUNK)

    def tokens(hooks, operands):
        if mode == 'forked':
            return document_by_document(hooks, operands)
        return token_by_token(hooks, arguments(operands))

    def reference(operands):
        if narrow:
            port = functools.partial(chunk_on, 'fla', chunk_size=CHUNK)
            if mode == 'forked':
                return document_by_document(hooks, operands, run=port)
            return port(hooks, arguments(operands))
        return tokens(hooks, operands)

    transform = jax.jit if mode == 'normed_fwd' else _differentiated
    sample = _substep_draw(hooks, length=length, bf16=narrow, forked=mode == 'forked')
    drawing = (lambda seed: (sample(seed)[0],)) if mode == 'normed_fwd' else sample
    truth = transform(functools.partial(tokens, exact)) if narrow else None
    assert_as_exact(transform(ours), transform(reference), drawing, f'stride {substeps} {precision} {mode}',
                    truth_fn=truth, seeds=FEWEST_SEEDS)




@pytest.mark.check1_shards(seeds=8, per_task=2)
def test_non_power_of_two_substeps_stays_exact():
    """`Hooks(substeps=3)` falls cleanly through padded substeps without regressing (row 9715)."""
    hooks = _hooks(3)
    accurate = dataclasses.replace(generation.numerics(), forms="accurate")

    def selected(operands):
        with generation.run_precision(accurate):
            return recurrence_chunk.chunk(hooks, operands, chunk_size=CHUNK)

    assert_as_exact(_differentiated(selected),
                    _differentiated(functools.partial(token_by_token, hooks)),
                    _substep_draw(hooks, length=24),
                    "substeps=3 padded control", seeds=FEWEST_SEEDS)


@pytest.mark.parametrize('length, reset, bound', [(4, 1, None), (132, 3, 1)])
def test_packed_strided_readout_keeps_global_update_phase(length, reset, bound):
    """A reset between readouts belongs to the next emitted row, including its gate derivative."""
    shape = (1, length, 1, 64)
    k = jnp.zeros(shape, jnp.bfloat16).at[..., 0].set(1)
    q = k[:, 1::2]
    v = jnp.zeros_like(k).at[..., 0].set(1)
    g = jnp.zeros(shape[:-1], jnp.float32)
    beta = jnp.ones(shape[:-1], jnp.bfloat16)
    starts = jnp.arange(length)[None, :] == reset
    tiles = mainloop.Tiles(block_v=32, stages=1, chunk=64)

    def forward(beta):
        y, _ = template.mosaic_rule(q, k, v, g, beta, starts=starts, max_segments=bound, tiles=tiles,
                                    readout_stride=2, scale=1., delta=False, rounded=True)
        return y[0, :, 0, 0]

    y, back = jax.vjp(forward, beta)
    ends = np.arange(1, length, 2)
    begins = np.where(ends < reset, 0, reset)
    np.testing.assert_array_equal(y, ends + 1 - begins)
    t = np.arange(length)[:, None]
    (dbeta,) = back(jnp.ones_like(y))
    np.testing.assert_array_equal(dbeta[0, :, 0], ((begins <= t) & (t <= ends)).sum(axis=1))


def test_off_grid_document_peels_its_last_real_write():
    """Peeling the middle write instead overflows the two positive terms before they cancel."""
    k = jnp.zeros((1, 4, 1, 64), jnp.bfloat16).at[..., 0].set(1)
    big = np.float32(2.0 ** 127)
    v = jnp.zeros_like(k).at[0, :, 0, 0].set(jnp.array([0, big, -big, big], jnp.bfloat16))
    g = jnp.zeros(k.shape[:-1], jnp.float32)
    _, final = template.mosaic_rule(
        jnp.zeros_like(k[:, 1::2]), k, v, g, jnp.ones_like(g),
        starts=jnp.array([[False, True, False, False]]),
        max_segments=1, tiles=mainloop.Tiles(block_v=32, stages=1, chunk=64), readout_stride=2,
        delta=False, scale=1.)
    np.testing.assert_array_equal(final[0, 0, 0, 0], big)


def test_readout_stride_structural_shapes_flops_and_selector():
    """Verify structural `readout_stride` keeps `query`/`out`/`dq` at length `S` (not `m * S`), scales
    `recurrence_output` FLOPs by `1/m`, bypasses `m=1` `PortCase.cell`, and rejects `before + apart`."""
    target = generation.gpu_target("sm90")
    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")
    batch, s, hk, hv, dk, dv = 2, 64, 2, 4, 64, 64

    def output_model_flops(stride: int, *, padded: bool = False) -> float:
        q_len = s * stride if padded else s
        r_stride = 1 if padded else stride
        q = jax.ShapeDtypeStruct((batch, q_len, hk, dk), jnp.bfloat16)
        k = jax.ShapeDtypeStruct((batch, s * stride, hk, dk), jnp.bfloat16)
        v = jax.ShapeDtypeStruct((batch, s * stride, hv, dv), jnp.bfloat16)
        g = jax.ShapeDtypeStruct((batch, q_len, hv), jnp.float32)
        beta = jax.ShapeDtypeStruct((batch, s * stride, hv), jnp.bfloat16)

        def fn(q_, k_, v_, g_, beta_):
            inputs = Chunk(q_, k_, v_, log_decay=g_, beta=beta_)
            return chunk_on('mosaic_gpu', _hooks(r_stride), inputs)[0]

        with generation.assumed(target), jax.sharding.use_abstract_mesh(mesh):
            lowered = jax.jit(fn).trace(q, k, v, g, beta).lower(lowering_platforms=('cuda',))
        out_calls = [(call, times) for call, times in kernel_launches(lowered)
                     if call.kind == "mosaic_gpu" and "output" in call.name]
        assert len(out_calls) == 1, out_calls
        call, times = out_calls[0]
        assert call.model_flops is not None
        return float(call.model_flops) * times

    # Structural readout_stride performs 1/m the output launch FLOPs of m-fold zero-padded queries.
    for stride in (2, 4):
        structural_flops = output_model_flops(stride, padded=False)
        padded_flops = output_model_flops(stride, padded=True)
        assert structural_flops * stride == padded_flops, (stride, structural_flops, padded_flops)
        case = recurrence_chunk.PortCase(
            varying=False, dtype=np.dtype(jnp.bfloat16), key_width=128, heads=(16, 48, 128),
            extent=recurrence_chunk.TIMED, device="sm100", product="forward", delta=True, decayed=True,
            readout_stride=stride,
        )
        assert case.cell == ("sm100", None)

    # Contradictory before + apart must raise ValueError at the direct selector boundary.
    q0 = jnp.zeros((1, 64, 2, 64), jnp.bfloat16)
    k0 = jnp.zeros((1, 64, 2, 64), jnp.bfloat16)
    v0 = jnp.zeros((1, 64, 4, 64), jnp.bfloat16)
    g0 = jnp.zeros((1, 64, 4), jnp.float32)
    b0 = jnp.ones((1, 64, 4), jnp.bfloat16)
    with pytest.raises(ValueError):
        recurrence_chunk.port_kernel(q0, k0, v0, g0, b0, delta=False, before=True, apart=1)


@COMPILES_ON_CPU
@pytest.mark.parametrize("target", [pytest.param(name, marks=lowers(name))
                                    for name in ("sm80", "sm90", "sm100")])
@pytest.mark.parametrize("substeps", [2, 4])
def test_readout_stride_compiles_spill_free(target, substeps):
    """Structural `readout_stride` forward + backward compiles spill-free on sm80/sm90/sm100 (row 9715)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    hooks = _hooks(substeps)
    batch, s, hk, hv, dk, dv = 2, 256, 4, 8, 64, 64
    operands = (
        jax.ShapeDtypeStruct((batch, s, hk, dk), jnp.bfloat16),
        jax.ShapeDtypeStruct((batch, s * substeps, hk, dk), jnp.bfloat16),
        jax.ShapeDtypeStruct((batch, s * substeps, hv, dv), jnp.bfloat16),
        jax.ShapeDtypeStruct((batch, s, hv), jnp.float32),
        jax.ShapeDtypeStruct((batch, s * substeps, hv), jnp.bfloat16),
    )

    def make():
        def trained(q, k, v, g, beta):
            def fn(q_, k_, v_, g_, beta_):
                with generation.chosen(gated_delta_rule="mosaic_gpu"):
                    return recurrence_chunk.chunk(
                        hooks, Chunk(q_, k_, v_, log_decay=g_, beta=beta_))[0]

            out, pull = jax.vjp(fn, q, k, v, g, beta)
            return pull(out)

        return trained, operands

    (record,) = compile_mosaic_kernels([KernelCase(f"readout_stride={substeps}", make)], target)
    assert not mosaic_failures([record]), mosaic_failures([record])
    assert [k for k in record["kernels"] if "recurrence_output" in k["kernel"]], record
    assert [k for k in record["kernels"] if "recurrence_query_key" in k["kernel"]], record
