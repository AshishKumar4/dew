"""Every output a launch declares is written on every path (the unwritten-output audit, Main 11-08: an output
some program skips trips `jax_debug_nans` wherever the launch runs alone, and holds whatever memory held).
The fused norms' and SiLU products' Triton launches, the TPU's GEMM launches, interpreted on a CPU over
finite operands, forward and reverse, at the shapes that take their less common paths: a row past the norm's
register tile, a residual stream, a gate, an activation after the norm, ragged groups with an empty one and
rows past them; and Mosaic GPU's grouped GEMM launches, the class's one gate. `kernel_outputs`'
`launched_outputs` runs each launch alone and reads every output it declares, those its caller slices away
too; an element it never wrote holds the interpreter's NaN."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest
from kernel_outputs import launched_outputs, unwritten

from dew.nn.kernels import generation, norm_swiglu
from dew.nn.norms import stream_rms_normalized


def pulled(function, *operands):
    """`function`'s value and its operands' gradients at an all-ones cotangent: its forward's launches
    and its reverse's."""
    value, pull = jax.vjp(function, *operands)
    return value, pull(jax.tree.map(jnp.ones_like, value))


def assert_written(function, *operands, launches: int = 1):
    """Every launch `function(*operands)` runs writes every output it declares, at least `launches` of
    them."""
    found = launched_outputs(function, *operands)
    assert len(found) >= launches, [name for name, _ in found]
    assert unwritten(found) == []


def drawn(*shapes, dtype=jnp.bfloat16):
    rng = np.random.default_rng(4880)
    return tuple(jnp.asarray(rng.standard_normal(shape), dtype) for shape in shapes)


def seam(*, epilogue=None):
    def portable(x, branch, scale):
        return stream_rms_normalized(x, branch, scale, 1e-5, jnp.bfloat16, scale_offset=False,
                                     scale_after_cast=False, fp32_statistics=True, implementation="xla",
                                     activation=epilogue)

    return lambda x, branch, scale: norm_swiglu.stream_rms_norm(x, branch, scale, 1e-5, jnp.bfloat16,
                                                               offset=False, after_cast=False,
                                                               portable=portable, epilogue=epilogue)


@pytest.mark.parametrize("far", [False, True], ids=["plain", "a-row-rewalked"])
def test_a_decode_steps_attention_launches_write_every_output(far):
    """A decode step through the attention template (`attention_decode.attend`, interpreted as an H100's):
    its plain launch, its slices' merge, and its masked rewalk into the plain launch's outputs in place,
    which declares none of its own (a step whose rows need no rewalk, and one whose first row's query is
    2^16 times a drawn one, past the fold's reach) write every output they declare (M-NS-27's red)."""
    from dew.nn.kernels.templates import attention as template, attention_decode

    query, key, value = drawn((2, 1, 8, 64), (2, 256, 2, 64), (2, 256, 2, 64))
    if far:
        query = query.at[0].multiply(2.0 ** 16)
    spans = template.spans(1, 256, 2, lengths=jnp.asarray([200, 37], jnp.int32),
                           starts=jnp.asarray([0, 16], jnp.int32))
    with generation.assumed("sm90"):
        assert_written(lambda q, k, v: attention_decode.attend(q, k, v, spans, interpret=True), query, key,
                       value)


@pytest.mark.parametrize("tokens", [256, 512])
def test_the_attention_certify_launch_writes_every_record(tokens):
    """The attention forward's certify form (`attention_mosaic.certified`, interpreted as an H100's) over a
    causal call of `tokens` (512, the native witness's draw, tests/attention_witness.py): its records past
    each query block's walked key tiles hold the empty state its refs start from, so every output it
    declares is written."""
    from dew.nn.kernels.templates import attention as template, attention_mosaic

    query, key, value = drawn(*((1, tokens, 2, 64),) * 3)
    spans = template.spans(tokens, tokens, 1, causal=True)
    with generation.assumed("sm90"):
        assert_written(lambda q, k, v: attention_mosaic.certified(q, k, v, spans, interpret=True)[1],
                       query, key, value)


