"""A depth read's sources scored and mixed in one pass over them (dew.nn.kernels.mixed_sources): interpreted
on Mosaic GPU's warpgroups against the read's float64 truth, forward and reverse, and compiled for the
Blackwell GPUs a looped model's reads run on."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU
from jax.experimental import enable_x64
from kernel_compile import lowered_for

from dew.nn.kernels import generation, mixed_sources
from dew.nn.kernels.lowered import kernel_calls
from dew.nn.kernels.templates import assembled, compiling, refusals

pytestmark = [pytest.mark.kernel, COMPILES_ON_CPU]

SOURCES, ROWS_R, WIDTH = 3, 2, 256
"""A read's sources, its table rows and its width: two column tiles of a warpgroup's 128 threads."""


def _operands(kind: str, lead=(2, 4, 2), *, stacked: bool = False, known: bool = True, valid: bool = False,
              dtype=np.float32):
    """A read's operands of `kind`, drawn so every share is far from its neighbours' rounding: sources over
    `lead` rows, row weights a batch row's (`[B, 1, 1, r]`), its queries, starts, bias, identity table and
    valid sources."""
    rng = np.random.default_rng(len(kind))
    values = rng.normal(size=(*lead, SOURCES, WIDTH)).astype(dtype)
    sources = values if stacked else tuple(values[..., s, :] for s in range(SOURCES))
    at = rng.uniform(size=(lead[0], 1, 1, ROWS_R)).astype(dtype)
    operands = {"queries": rng.normal(size=(ROWS_R, WIDTH)).astype(dtype) * 0.1,
                "known": rng.normal(size=(ROWS_R, SOURCES)).astype(dtype) if known else None,
                "valid": np.array([1.0, 0.0, 1.0], dtype) if valid else None}
    if kind in ("anchored", "mixture"):
        operands["starts"] = np.array([0.25, 0.5, 0.25], dtype)
    if kind == "anchored":
        operands["bias"] = rng.normal(size=(ROWS_R, SOURCES, WIDTH)).astype(dtype) * 0.1
    if kind == "rectified":
        operands["bias"] = rng.normal(size=(SOURCES, WIDTH)).astype(dtype) * 0.1
    return sources, at, operands


def _read(kind, sources, at, operands, *, stream: bool, normalize: bool, interpret):
    def read(sources, queries, starts, bias, known):
        given = dict(operands, queries=queries, starts=starts, bias=bias, known=known)
        out = mixed_sources.mixed_sources(sources, at, kind=kind, norm_eps=1e-6, scaled=True,
                                          normalize_values=normalize, stream=stream, interpret=interpret,
                                          **given)
        return out if stream else (out,)
    return read


def _pulled(kind, sources, at, operands, *, stream, normalize, interpret):
    """The read's outputs and every differentiable operand's cotangent at fixed output cotangents."""
    read = _read(kind, sources, at, operands, stream=stream, normalize=normalize, interpret=interpret)
    args = (sources, operands["queries"], operands.get("starts"), operands.get("bias"), operands["known"])
    out, pullback = jax.vjp(read, *args)
    rng = np.random.default_rng(7)
    bars = tuple(jnp.asarray(rng.normal(size=o.shape), o.dtype) for o in out)
    return out, pullback(bars)


@pytest.mark.parametrize(("kind", "stream", "normalize", "valid", "stacked"), [
    ("anchored", True, False, False, False), ("anchored", False, False, True, False),
    ("mixture", True, False, False, False), ("softmax", False, True, False, True),
    ("softmax", False, False, False, True), ("rectified", False, True, False, True)])
def test_a_mixed_reads_forward_and_reverse_hold_to_its_float64_truth(kind, stream, normalize, valid,
                                                                     stacked):
    """A read of three sources over a width of two column tiles, its row weights a batch row's, interpreted
    on Mosaic GPU's warpgroups: its mixture (and the stream its starts weigh), each source's cotangent and the
    queries', starts', bias's and identity table's within a float32 sum's rounding of the read's float64
    truth (XLA's arithmetic on float64 operands)."""
    sources, at, operands = _operands(kind, stacked=stacked, valid=valid)
    with generation.assumed("sm90", interpreted=True):
        got = _pulled(kind, jax.tree.map(jnp.asarray, sources), jnp.asarray(at),
                      jax.tree.map(lambda x: None if x is None else jnp.asarray(x), operands),
                      stream=stream, normalize=normalize, interpret=True)
    with enable_x64():
        wide = functools.partial(np.asarray, dtype=np.float64)
        truth = _pulled(kind, jax.tree.map(wide, sources), wide(at),
                        jax.tree.map(lambda x: None if x is None else wide(x), operands),
                        stream=stream, normalize=normalize, interpret=None)
    for g, t in zip(jax.tree.leaves(got), jax.tree.leaves(truth), strict=True):
        t = np.asarray(t)
        scale = max(1.0, float(np.max(np.abs(t))))
        np.testing.assert_allclose(np.asarray(g, np.float64), t, rtol=0, atol=2e-5 * scale)


def test_a_mixed_reads_row_weights_take_no_tangent():
    """A read's row weights' tangent is refused where its reverse forms none, not dropped as a zero."""
    sources, at, operands = _operands("anchored")
    with generation.assumed("sm90", interpreted=True), pytest.raises(ValueError, match="row weights"):
        jax.jvp(lambda weights: mixed_sources.mixed_sources(
            tuple(map(jnp.asarray, sources)), weights, kind="anchored", norm_eps=1e-6, scaled=True,
            interpret=True, **jax.tree.map(lambda x: None if x is None else jnp.asarray(x), operands)),
            (jnp.asarray(at),), (jnp.ones_like(at),))


@pytest.mark.parametrize("chip", ["sm100", "sm103"])
def test_a_looped_models_anchored_read_compiles_unspilled_reading_each_source_once_a_pass(chip):
    """A looped model's anchored read at its widths (six sources of 2048, eight table rows, a batch row's
    weights, four streams a token), its forward and reverse compiled for a compile-only B200 and B300: four
    launches, the forward's sums and mixture and the reverse's, each source an operand of each once, none
    spilling a register."""
    lead, n, r, width = (2, 64, 4), 6, 8, 2048
    sources = tuple(jax.ShapeDtypeStruct((*lead, width), jnp.bfloat16) for _ in range(n))
    at = jax.ShapeDtypeStruct((lead[0], 1, 1, r), jnp.float32)
    tables = (jax.ShapeDtypeStruct((r, width), jnp.float32), jax.ShapeDtypeStruct((n,), jnp.float32),
              jax.ShapeDtypeStruct((r, n, width), jnp.float32), jax.ShapeDtypeStruct((r, n), jnp.float32))

    def step(sources, at, queries, starts, bias, known):
        def read(sources, queries, starts, bias, known):
            out, flowing = mixed_sources.mixed_sources(sources, at, queries, kind="anchored", starts=starts,
                                                       bias=bias, known=known, norm_eps=1e-6, scaled=True,
                                                       stream=True)
            return jnp.sum(out) + jnp.sum(flowing)
        return jax.grad(read, argnums=(0, 1, 2, 3, 4))(sources, queries, starts, bias, known)

    with generation.assumed(chip), refusals.scope():
        def lower():
            return lowered_for(step, (sources, at, *tables), chip)

        lowered = lower()
        calls = [call for call in kernel_calls(lowered, unrun=True) if call.name.startswith("mixed_")]
        assert len(calls) == 4, [call.name for call in calls]
        executable = compiling.compiled(lowered, relower=lower)
        assert not refusals.misses()
        binaries = assembled.binaries(executable)
    spilled = {binary.kernel: (binary.registers, binary.frame)
               for binary in binaries if binary.kernel.startswith("mixed_")}
    assert len(spilled) == 4 and not any(bytes_ for _, bytes_ in spilled.values()), spilled
