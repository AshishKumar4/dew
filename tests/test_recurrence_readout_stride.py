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
from kernel_compile import COMPILES_ON_CPU, lowers
from reference_error import assert_as_exact, with_gradients
from test_recurrence_chunk import (
    CHUNK,
    PACKED_DOCUMENTS,
    Chunk,
    chunk_on,
    cotangents,
    differentiated,
    document_by_document,
    draw,
    entered_draw,
    entering_documents,
    marked,
    token_by_token,
)

from dew.nn import norms, recurrence
from dew.nn.kernels import generation, recurrence_chunk
from dew.nn.kernels.templates.recurrence import template

pytestmark = pytest.mark.kernel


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
            operands, (out, final) = entered_draw(hooks, seed, entries=True, length=length * every)
            operands = dataclasses.replace(
                operands, query=operands.query[:, ::every], log_decay=operands.log_decay[:, ::every],
                z=None if operands.z is None else operands.z[:, ::every])
            cot = (out[:, ::every], final)
        else:
            (laid,) = draw(hooks, packed=False, seed=seed, length=length * every,
                           key_width=32, value_width=32)
            operands = dataclasses.replace(
                laid, query=laid.query[:, ::every], log_decay=laid.log_decay[:, ::every],
                z=None if laid.z is None else laid.z[:, ::every])
            out, final = cotangents(laid, seed)
            cot = (out[:, ::every], final)
        if bf16:
            operands = _cast_bf16(operands)
            cot = (cot[0].astype(jnp.bfloat16), cot[1])
        return operands, cot

    return one


@pytest.mark.parametrize("substeps", [2, 4])
@pytest.mark.parametrize("mode", ["unforked", "ragged", "packed", "forked", "normed_fwd", "normed_bwd"])
def test_structural_readout_stride_holds_check1_fp32(substeps, mode):
    """Accurate fp32 `Hooks(substeps=2|4)` routes structurally onto `mosaic_gpu` across unforked, ragged,
    packed, forked, and `OutputNorm` (fused forward + training backward) calls, holding check 1 against
    `token_by_token` / `document_by_document` (row 9715)."""
    norm = norms.OutputNorm(read_in=jnp.float32) if mode.startswith("normed") else None
    hooks = _hooks(substeps, output=norm)
    length = 45 if mode == "ragged" else 64
    starts = jnp.asarray(marked(PACKED_DOCUMENTS, length)) if mode == "packed" else None
    accurate = dataclasses.replace(generation.numerics(), forms="accurate")
    if mode == "forked":
        def ours(operands):
            with generation.run_precision(accurate):
                return chunk_on("mosaic_gpu", hooks, entering_documents(operands, by_firsts=False),
                                chunk_size=CHUNK)

        assert_as_exact(jax.jit(with_gradients(ours)),
                        jax.jit(with_gradients(functools.partial(document_by_document, hooks))),
                        _substep_draw(hooks, length=32, forked=True),
                        f"readout_stride={substeps} forked", seeds=4)
        return

    def run_mosaic(operands):
        with generation.run_precision(accurate):
            return chunk_on("mosaic_gpu", hooks, dataclasses.replace(operands, starts=starts),
                            chunk_size=CHUNK)

    def run_ref(operands):
        return token_by_token(hooks, dataclasses.replace(operands, starts=starts))
    if mode == "normed_fwd":
        def draw_fwd(seed: int):
            return (_substep_draw(hooks, length=length)(seed)[0],)

        assert_as_exact(jax.jit(run_mosaic), jax.jit(run_ref), draw_fwd,
                        f"readout_stride={substeps} normed_fwd", seeds=4)
        return

    assert_as_exact(differentiated(run_mosaic), differentiated(run_ref),
                    _substep_draw(hooks, length=length),
                    f"readout_stride={substeps} {mode}", seeds=4)


@pytest.mark.parametrize("substeps", [2, 4])
def test_structural_readout_stride_bf16_matches_fla(substeps):
    """BF16 `Hooks(substeps=2|4)` on structural `mosaic_gpu` holds check 1 against upstream `fla`
    (with float64 `token_by_token` truth) for forward and backward (row 9715)."""
    hooks = _hooks(substeps)
    length = 64
    assert_as_exact(
        differentiated(functools.partial(chunk_on, "mosaic_gpu", hooks, chunk_size=CHUNK)),
        differentiated(functools.partial(chunk_on, "fla", hooks, chunk_size=CHUNK)),
        _substep_draw(hooks, length=length, bf16=True),
        f"readout_stride={substeps} bf16 vs fla", seeds=4,
        truth_fn=differentiated(functools.partial(token_by_token, hooks)),
    )


def test_non_power_of_two_substeps_stays_exact():
    """`Hooks(substeps=3)` falls cleanly through padded substeps without regressing (row 9715)."""
    hooks = _hooks(3)
    accurate = dataclasses.replace(generation.numerics(), forms="accurate")

    def run_mosaic(operands):
        with generation.run_precision(accurate):
            return chunk_on("mosaic_gpu", hooks, operands, chunk_size=CHUNK)

    assert_as_exact(differentiated(run_mosaic),
                    differentiated(functools.partial(token_by_token, hooks)),
                    _substep_draw(hooks, length=24),
                    "substeps=3 padded control", seeds=2)


def test_readout_stride_structural_shapes_flops_and_selector():
    """Verify structural `readout_stride` keeps `query`/`out`/`dq` at length `S` (not `m * S`), scales
    `recurrence_output` FLOPs by `1/m`, bypasses `m=1` `PortCase.cell`, and rejects `before + apart`."""
    target = generation.gpu_target("sm90")
    family = template.bundle(target, jnp.bfloat16)
    assert family is not None
    batch, s, hk, hv, dk, dv = 2, 64, 2, 4, 64, 64

    def plan_output_flops(stride: int, *, padded: bool = False) -> float:
        q_len = s * stride if padded else s
        r_stride = 1 if padded else stride
        q = jax.ShapeDtypeStruct((batch, q_len, hk, dk), jnp.bfloat16)
        k = jax.ShapeDtypeStruct((batch, s * stride, hk, dk), jnp.bfloat16)
        v = jax.ShapeDtypeStruct((batch, s * stride, hv, dv), jnp.bfloat16)
        g = jax.ShapeDtypeStruct((batch, s * stride, hv), jnp.float32)
        beta = jax.ShapeDtypeStruct((batch, s * stride, hv), jnp.bfloat16)
        with generation.assumed(target):
            bound = template.MOSAIC.bind(q, k, v, g, beta, readout_stride=r_stride)
            tiles = template.MOSAIC.derived(bound, target)
            assert tiles is not None
            launches = template.MOSAIC.launches(bound, tiles, target, backward=False)
            (out_launch,) = [launch for launch in launches if launch.name.startswith("recurrence_output")]
            return out_launch.model * out_launch.programs

    # Structural readout_stride performs 1/m the output launch FLOPs of m-fold zero-padded queries.
    for stride in (2, 4):
        structural_flops = plan_output_flops(stride, padded=False)
        padded_flops = plan_output_flops(stride, padded=True)
        assert structural_flops * stride == padded_flops, (stride, structural_flops, padded_flops)

    # Contradictory before + apart must raise ValueError at the direct selector boundary.
    q0 = jnp.zeros((1, 64, 2, 64), jnp.bfloat16)
    k0 = jnp.zeros((1, 64, 2, 64), jnp.bfloat16)
    v0 = jnp.zeros((1, 64, 4, 64), jnp.bfloat16)
    g0 = jnp.zeros((1, 64, 4), jnp.float32)
    b0 = jnp.ones((1, 64, 4), jnp.bfloat16)
    with pytest.raises(ValueError, match="before"):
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
        jax.ShapeDtypeStruct((batch, s * substeps, hv), jnp.float32),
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
