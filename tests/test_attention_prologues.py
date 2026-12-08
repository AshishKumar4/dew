"""The template's query and key prologues (`Hooks.query`, `Hooks.key`: kernel-templates.md's forward,
row 5743): QK-norm and RoPE as a Qwen3 block writes them, taken where each mainloop loads its operands or as
XLA's program before the launch, and their pullbacks past the kernels, on par with the prologue written out
in plain JAX before the reference (check 1)."""


import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU, INTERPRETS
from reference_error import assert_as_exact, with_gradients
from test_attention_mosaic import SEEDS, WGMMA, _device, _pinned

from dew.nn.attention import scaled_dot_product_attention
from dew.nn.kernels import generation
from dew.nn.kernels.templates import (
    attention as template,
    attention_mosaic,
    attention_mosaic_certified,
    attention_mosaic_registers,
    attention_route,
)
from dew.nn.kernels.templates.hooks import NO_HOOK, Hook, Side

ROWS, TOKENS, HEADS, KV_HEADS = 1, 128, 2, 1
"""A call's rows, tokens and heads, its draws each case's `SEEDS` (8, test_attention_mosaic's): the count
`reference_error.seeds_for` sizes, paired with Dew's arm, at the route's call in fp32 and bf16 and the Mosaic
forward's fused prologue alike (armada, 2026-11-14, et-prologue-seeds)."""


EPSILON = 1e-6


def normed(x, positions, weight):
    """QK-norm as a model writes it: the row's root mean square over its width in fp32 at least, times its
    weight, in the operand's dtype; the positions unread."""
    del positions
    wide = x.astype(jnp.promote_types(x.dtype, jnp.float32))
    return (wide * jax.lax.rsqrt(jnp.mean(wide * wide, axis=-1, keepdims=True) + EPSILON)
            * weight).astype(x.dtype)


def rotated(x, positions, weight, frequencies):
    """QK-norm, then RoPE's rotation of the width's halves at each row's position, `frequencies` `[1, D]`
    the halves' frequencies twice over (Qwen3's order), in the operand's dtype."""
    wide = normed(x, positions, weight)
    wide = wide.astype(jnp.promote_types(wide.dtype, jnp.float32))
    half = x.shape[-1] // 2
    angles = positions.astype(wide.dtype) * frequencies[:, :half].astype(wide.dtype)
    cos, sin = jnp.cos(angles), jnp.sin(angles)
    first, second = wide[:, :half], wide[:, half:]
    return jnp.concatenate([first * cos - second * sin, second * cos + first * sin], axis=-1).astype(x.dtype)


def weighed(x, positions, weight, frequencies):
    """A light prologue: each entry times its width's weight and its row's position's term, an eighth added,
    in the operand's dtype (a tile's few fp32 values live at once, which a consumer holds where it loads the
    query at its own config; the eighth makes it no function a power of two passes through, so a launch's
    prescale taken before it differs); the frequencies unread."""
    del frequencies
    wide = jnp.promote_types(x.dtype, jnp.float32)
    taken = 1.0 + positions.astype(wide) / 1024.0
    return (x.astype(wide) * weight.astype(wide) * taken + 0.125).astype(x.dtype)


def rounded(x, positions, weight, frequencies):
    """A light prologue in its operands' own arithmetic: each entry times its width's weight twice, each
    product in the promotion of the operand's and the weight's dtypes (bf16 both, `ROUNDED`, so each product
    rounds), so a weight a launch widened to fp32 rounds once where the reference rounds twice; the positions
    and frequencies unread."""
    del positions, frequencies
    return (x * weight) * weight


PROLOGUES = {"weighed": weighed, "rotated": rotated, "rounded": rounded}
"""The prologues the Mosaic forward is checked under: light ones its consumers take where they load the
query, and Qwen3's QK-norm and RoPE, which its derivation places where its consumers hold it at their own
config, else before the launch."""


ROUNDED = {"rounded": jnp.bfloat16}
"""The prologues whose weights a call passes narrower than fp32, each its dtype."""


def frequencies(width: int) -> np.ndarray:
    """RoPE's frequencies at base 10,000 for a head `width` wide, `[1, D]` fp32, the halves' twice over: a
    constant of the call, as a model holds it."""
    half = (10_000.0 ** (-np.arange(width // 2) / (width // 2))).astype(np.float32)
    return np.concatenate([half, half])[None, :]


def written_out(operand: jax.Array, weight: jax.Array, frequency: jax.Array) -> jax.Array:
    """`rotated` over a whole `[B, T, H, D]` operand in plain JAX, no hook machinery: each token at its
    index along the sequence, each head reading `weight` `[1 or H, D]`."""
    wide = operand.astype(jnp.promote_types(operand.dtype, jnp.float32))
    scale = jax.lax.rsqrt(jnp.mean(wide * wide, axis=-1, keepdims=True) + EPSILON)
    normed_ = (wide * scale * weight[None, None]).astype(operand.dtype).astype(wide.dtype)
    half = operand.shape[-1] // 2
    angles = (jnp.arange(operand.shape[1], dtype=wide.dtype)[None, :, None, None]
              * frequency[0, :half].astype(wide.dtype))
    cos, sin = jnp.cos(angles), jnp.sin(angles)
    first, second = normed_[..., :half], normed_[..., half:]
    return jnp.concatenate([first * cos - second * sin, second * cos + first * sin],
                           axis=-1).astype(operand.dtype)


def written_reference(spans, width: int):
    """The reference over the query and keys under QK-norm and RoPE written out in plain JAX (`written_out`),
    as `(query, key, value, query_weight, key_weight)` takes them."""
    def reference(query, key, value, query_weight, key_weight):
        frequency = frequencies(width)
        return template.reference(written_out(query, query_weight, frequency),
                                  written_out(key, key_weight, frequency), value, spans)

    return reference


def hooks(query_weight, key_weight, width: int, prologue=rotated) -> template.Hooks:
    """The query's and key's prologues (`rotated` by default), each its own weight `[1, D]` and the
    frequencies, width parameters (`template.Kind.WIDTH`)."""
    frequency = Side(frequencies(width), template.Kind.WIDTH)
    return template.Hooks(query=Hook(prologue, (Side(query_weight, template.Kind.WIDTH), frequency)),
                          key=Hook(prologue, (Side(key_weight, template.Kind.WIDTH), frequency)))


def drawing(dtype, width: int):
    """A draw `(query, key, value, query_weight, key_weight, dout)` by seed: unit Gaussians in `dtype`, the
    norms' weights about one in fp32."""
    def draw(seed):
        streams = jax.random.split(jax.random.key(seed), 6)
        shapes = ((ROWS, TOKENS, HEADS, width), (ROWS, TOKENS, KV_HEADS, width),
                  (ROWS, TOKENS, KV_HEADS, width))
        operands = [jax.random.normal(stream, shape, jnp.float32).astype(dtype)
                    for stream, shape in zip(streams[:3], shapes, strict=True)]
        weights = [1.0 + 0.1 * jax.random.normal(stream, (1, width), jnp.float32) for stream in streams[3:5]]
        dout = jax.random.normal(streams[5], (ROWS, TOKENS, HEADS, width), jnp.float32).astype(dtype)
        return (*operands, *weights, dout)

    return draw


@COMPILES_ON_CPU
@pytest.mark.parametrize("prologue", PROLOGUES)
@pytest.mark.parametrize("kept", [template.Kept.SPLIT, template.Kept.NONE], ids=["training", "inference"])
def test_a_prologued_forward_compiles_spill_free_at_its_derived_config(kept, prologue):
    """An attention forward under its query and key prologues (`PROLOGUES`) over causal tokens, at the config
    its derivation gives on a compile-only H100 (Qwen3-8B's 32 heads over 8, 128 wide, 4,096 tokens): every
    launch compiled by ptxas spilling nothing (`compiled_spill_free`), with the query prologue fused into the
    kernel for both inference and `Kept.SPLIT` training (including `rotated`'s in-kernel trigonometry); a
    B200's cells are tests/test_attention_prologues_b200.py's."""
    compiled_spill_free("sm90", (4096, 32, 8, 128), kept, prologue, fused=True)


@COMPILES_ON_CPU
def test_a_prologue_reading_no_positions_lowers_where_its_consumers_take_it():
    """A query prologue that reads its rows' positions not at all (each entry times its width's weight),
    taken where an H100's consumers load the query at the config they derive (Qwen3-8B's heads, 128 wide):
    its launch lowers, where an unread positions iota left Mosaic GPU no layout to infer (row 15127)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, failures

    def scaled(x, positions, weight, frequency):
        del positions, frequency
        return x * weight

    tokens, heads, kv_heads, width = 4096, 32, 8, 128
    spans = template.spans(tokens, tokens, 1, causal=True)
    query = jax.ShapeDtypeStruct((1, tokens, heads, width), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((1, tokens, kv_heads, width), jnp.bfloat16)
    weight = jax.ShapeDtypeStruct((1, width), jnp.float32)

    def forward(query, key, value, query_weight, key_weight):
        hooked = hooks(query_weight, key_weight, width, scaled)
        return attention_mosaic.forward(query, key, value, spans, hooked, residuals=template.Kept.NONE)

    with generation.assumed("sm90"):
        zeros = [jnp.zeros(array.shape, array.dtype) for array in (query, key, key)]
        ones = jnp.ones((1, width))
        op, _ = attention_mosaic._forward_call(*zeros, spans, hooks(ones, ones, width, scaled), scale=None,
                                               natural=attention_mosaic.NATURAL, residuals=template.Kept.NONE)
        assert op.query_mod is not None  # its consumers take it
        found = compile_mosaic_kernels([KernelCase("scaled prologue", lambda: (
            forward, (query, key, key, weight, weight)))], "sm90")
    assert not failures(found), failures(found)


def qwen3_hooks(query_weight, key_weight, cos, sin, tokens: int, width: int) -> template.Hooks:
    """A Qwen3 layer's query and key prologues as its mixer forms them: the per-head norm's rows (`RowNorm`,
    cast before its weight) then the rotation of its halves (`rotation_prologue`), its angles `cos` and `sin`
    `[tokens, D / 2]` at their own columns, each norm's weight `[D]`."""
    from dew.nn.norms import RowNorm
    from dew.nn.rope import rotation_prologue

    norm = RowNorm(epsilon=EPSILON, dtype="bfloat16", scale_offset=False, scale_after_cast=True)
    query_hook, key_hook = (rotation_prologue(cos, sin, width, tokens, norm=norm, weight=weight)
                            for weight in (query_weight, key_weight))
    return template.Hooks(query=query_hook, key=key_hook)


def qwen3_angles(tokens: int, width: int) -> tuple[jax.Array, jax.Array]:
    """RoPE's `cos` and `sin` `[tokens, D / 2]` at base 10,000."""
    turned = jnp.arange(tokens, dtype=jnp.float32)[:, None] * frequencies(width)[:, :width // 2]
    return jnp.cos(turned), jnp.sin(turned)


@INTERPRETS
@pytest.mark.parametrize("width", [64, 128])
def test_the_mosaic_forward_takes_qwen3s_prologues_where_it_loads_the_query_interpreted(width):
    """The Mosaic forward on wgmma under Qwen3's query and key prologues as its mixer forms them
    (`qwen3_hooks`: the norm's weight, then the angles at their own columns, each loaded where the prologue
    first reads it), under the interpreter for both plain and training walks: each output on par with the
    shared reference's, which takes them over the whole operands (check 1)."""
    spans = template.spans(TOKENS, TOKENS, ROWS, causal=True)
    tiles = attention_mosaic.Tiles(64, 64, 2, 2, family=WGMMA)
    target = generation.gpu_target("sm90")
    walks = (("plain", template.Kept.NONE), ("training", template.Kept.SPLIT))
    names = tuple(name for name, _ in walks)

    def ours(query, key, value, query_weight, key_weight, cos, sin):
        hooked = qwen3_hooks(query_weight[0], key_weight[0], cos, sin, TOKENS, width)
        results = {}
        with _device(interpret=True, target=target), _pinned(tiles):
            for name, kept in walks:
                out = attention_mosaic.forward(query, key, value, spans, hooked, residuals=kept,
                                               interpret=True)
                results[name] = out if kept is template.Kept.NONE else out[0]
        return results

    def reference(query, key, value, query_weight, key_weight, cos, sin):
        hooked = qwen3_hooks(query_weight[0], key_weight[0], cos, sin, TOKENS, width)
        return dict.fromkeys(names, template.reference(query, key, value, spans, hooked))

    def draw(seed):
        return (*drawing(jnp.bfloat16, width)(seed)[:5], *qwen3_angles(TOKENS, width))

    assert_as_exact(jax.jit(ours), jax.jit(reference), draw, f"mosaic plain+training forward qwen3 {width}",
                    seeds=SEEDS)


@COMPILES_ON_CPU
@pytest.mark.parametrize("kept", [template.Kept.SPLIT, template.Kept.NONE], ids=["training", "inference"])
def test_qwen3s_norm_and_rotation_compile_spill_free_at_their_derived_config(kept):
    """A causal forward under Qwen3's prologues as its mixer forms them (`qwen3_hooks`) at Qwen3-8B's heads,
    32 over 8, 128 wide, 4,096 tokens, at the config its derivation gives on a compile-only H100: every launch
    compiled by ptxas spilling nothing, the query prologue taken in it where it holds it."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    tokens, heads, kv_heads, width = 4096, 32, 8, 128
    spans = template.spans(tokens, tokens, 1, causal=True)
    shapes = [((1, tokens, heads, width), jnp.bfloat16), *[((1, tokens, kv_heads, width), jnp.bfloat16)] * 2,
              *[((width,), jnp.float32)] * 2, *[((tokens, width // 2), jnp.float32)] * 2]

    def forward(query, key, value, query_weight, key_weight, cos, sin):
        hooked = qwen3_hooks(query_weight, key_weight, cos, sin, tokens, width)
        return attention_mosaic.forward(query, key, value, spans, hooked, residuals=kept)

    specs = tuple(jax.ShapeDtypeStruct(*shape) for shape in shapes)
    with generation.assumed("sm90"):
        seen: list[attention_mosaic.MosaicForward] = []

        def check(q, k, v, qw, kw, cos, sin):
            op, _ = attention_mosaic._forward_call(
                q, k, v, spans, qwen3_hooks(qw, kw, cos, sin, tokens, width),
                scale=None, natural=attention_mosaic.NATURAL, residuals=kept)
            seen.append(op)
            return q

        jax.eval_shape(check, *specs)
        assert seen[0].query_mod is not None, kept
        case = KernelCase("qwen3 prologued forward", lambda: (forward, specs))
        found = compile_mosaic_kernels([case], "sm90")
    failed = mosaic_failures(found)
    assert not failed, "\n".join(failed)


def compiled_spill_free(generation_name: str, shape: tuple[int, int, int, int], kept: template.Kept,
                        prologue: str, *, fused: bool = False) -> None:
    """The forward under `prologue` at `shape` (tokens, heads, key heads, width; causal) at its derived config
    on a compile-only `generation_name`: every launch compiled by ptxas spilling nothing, the query prologue
    taken in it where it holds it (`mosaic_failures`). A process compiles one GPU's kernels
    (`kernel_compile.compile_mosaic_kernels`; another's in a process of its own, a cell's whole cost again),
    so each GPU's cells are a module's of their own."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    tokens, heads, kv_heads, width = shape
    spans = template.spans(tokens, tokens, 1, causal=True)
    query = jax.ShapeDtypeStruct((1, tokens, heads, width), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((1, tokens, kv_heads, width), jnp.bfloat16)
    weight = jax.ShapeDtypeStruct((1, width), jnp.float32)

    def forward(query, key, value, query_weight, key_weight):
        return attention_mosaic.forward(query, key, value, spans,
                                        hooks(query_weight, key_weight, width, PROLOGUES[prologue]),
                                        residuals=kept)

    with generation.assumed(generation_name):
        if fused:
            seen: list[attention_mosaic.MosaicForward] = []

            def check(q, k, v, qw, kw):
                op, _ = attention_mosaic._forward_call(
                    q, k, v, spans, hooks(qw, kw, width, PROLOGUES[prologue]),
                    scale=None, natural=attention_mosaic.NATURAL, residuals=kept)
                seen.append(op)
                return q

            jax.eval_shape(check, query, key, key, weight, weight)
            assert seen[0].query_mod is not None, (generation_name, shape, kept, prologue)
            if prologue == "rotated":
                assert seen[0].query_trig, (generation_name, shape, kept, prologue)
        case = KernelCase("prologued forward", lambda: (forward, (query, key, key, weight, weight)))
        found = compile_mosaic_kernels([case], generation_name)
    failed = mosaic_failures(found)
    assert not failed, "\n".join(failed)


@INTERPRETS
@pytest.mark.parametrize(("dtype", "side"), [(jnp.bfloat16, "key"), (jnp.bfloat16, "both"),
                                             (jnp.float32, "both")], ids=["key", "both", "fp32"])
def test_the_certify_form_takes_its_prologues_as_the_forward_does_interpreted(dtype, side):
    """The forward's certify form (`attention_mosaic_certified.certified`) under a key prologue alone, and
    beside a query prologue, interpreted on a Hopper's tiles: its output on par with the reference's under the
    same prologues (check 1), its operands taken under them as the forward takes them (`key_prologue_taken`,
    `_forward_call`); an fp32 call, whose launch takes its operands as 16-bit parts and its query prologue
    before them, refused by the certify form, which walks 16-bit operands alone (`certified_walk`), not run
    over another call's parts."""
    width = 64
    spans = template.spans(TOKENS, TOKENS, ROWS, causal=True)

    def given(query_weight, key_weight):
        hooked = hooks(query_weight, key_weight, width, weighed)
        return hooked if side == "both" else dataclasses.replace(hooked, query=NO_HOOK)

    def ours(query, key, value, query_weight, key_weight):
        # The certify form's own refusal of fp32, at the precision the Mosaic parts take (`MosaicForward`).
        with generation.assumed("sm90"), jax.default_matmul_precision("default"):
            _, (out, _, _) = attention_mosaic_certified.certified(query, key, value, spans,
                                                                  given(query_weight, key_weight),
                                                                  interpret=True)
        return out

    def reference(query, key, value, query_weight, key_weight):
        return template.reference(query, key, value, spans, given(query_weight, key_weight))

    def draw(seed):
        return drawing(dtype, width)(seed)[:5]

    if dtype == jnp.float32:
        with pytest.raises(NotImplementedError):
            ours(*draw(0))
        return
    assert_as_exact(ours, jax.jit(reference), draw, f"certified {side} prologue {jnp.dtype(dtype).name}",
                    seeds=SEEDS)


def angled(x, positions, weight, cos, sin):
    """QK-norm, then RoPE at angles the call gives a row at a time (`Kind.OUTPUT`, `[rows, D]`, each half's
    angles twice over, as a model's rotary table holds them), in the operand's dtype: a mixer's prologue."""
    wide = normed(x, positions, weight)
    wide = wide.astype(jnp.promote_types(wide.dtype, jnp.float32))
    half = x.shape[-1] // 2
    first, second = wide[:, :half], wide[:, half:]
    cos, sin = cos[:, :half].astype(wide.dtype), sin[:, :half].astype(wide.dtype)
    return jnp.concatenate([first * cos - second * sin, second * cos + first * sin], axis=-1).astype(x.dtype)


def angles(width: int, tokens: int = TOKENS) -> tuple[Side, Side]:
    """The rotation's cosines and sines `[1, T, 1, D]` at each token's index, shared by every row and head
    (`Kind.OUTPUT`)."""
    turned = np.arange(tokens, dtype=np.float32)[:, None] * frequencies(width)
    cos, sin = (jnp.asarray(f(turned))[None, :, None, :] for f in (np.cos, np.sin))
    return Side(cos, template.Kind.OUTPUT), Side(sin, template.Kind.OUTPUT)


def test_a_public_call_takes_its_prologues_alike_on_every_route():
    """`scaled_dot_product_attention` under a query and a key prologue reading a row's angles (`angled`): the
    template's kernels take them, every other route before its call, so each route's output and its
    gradients of the query, key, value and both norms' weights are on par with the prologues written out in
    plain JAX before the reference (check 1)."""
    width = 32
    spans = template.spans(TOKENS, TOKENS, ROWS, causal=True)
    cos, sin = angles(width)
    routes = ("template", "reference", "xla")

    def call_on(implementation: str):
        return with_gradients(lambda query, key, value, query_weight, key_weight:
                              scaled_dot_product_attention(
                                  query, key, value, causal=True, implementation=implementation,
                                  query_prologue=Hook(angled, (Side(query_weight, template.Kind.WIDTH),
                                                               cos, sin)),
                                  key_prologue=Hook(angled, (Side(key_weight, template.Kind.WIDTH),
                                                             cos, sin))))

    arms = {route: call_on(route) for route in routes}
    ref = with_gradients(written_reference(spans, width))
    assert_as_exact(jax.jit(lambda *xs: {route: fn(*xs) for route, fn in arms.items()}),
                    jax.jit(lambda *xs: dict.fromkeys(routes, ref(*xs))),
                    drawing(jnp.float32, width), "public prologued routes", seeds=SEEDS)


@INTERPRETS
def test_the_mosaic_forward_reads_a_query_prologues_row_angles_interpreted():
    """The Mosaic forward's consumers take a query prologue reading a row's angles (`angled`, `Kind.OUTPUT`
    sides) where they load the query, under the interpreter on wgmma: on par with the reference's (check
    1)."""
    width = 64
    spans = template.spans(TOKENS, TOKENS, ROWS, causal=True)
    tiles = attention_mosaic.Tiles(64, 64, 2, 2, family=WGMMA)
    target = generation.gpu_target("sm90")
    cos, sin = angles(width)

    def given(query_weight):
        return template.Hooks(query=Hook(angled, (Side(query_weight, template.Kind.WIDTH), cos, sin)))

    def ours(query, key, value, query_weight):
        with _device(interpret=True, target=target), _pinned(tiles):
            return attention_mosaic.forward(query, key, value, spans, given(query_weight), interpret=True)

    def reference(query, key, value, query_weight):
        return template.reference(query, key, value, spans, given(query_weight))

    def draw(seed):
        return drawing(jnp.bfloat16, width)(seed)[:4]

    assert_as_exact(jax.jit(ours), jax.jit(reference), draw, "mosaic forward angled", seeds=SEEDS)


def gated(out, gate):
    """Qwen3.5's output gate: the output times its gate's sigmoid, in fp32 at least, in the output's dtype."""
    wide = jnp.promote_types(out.dtype, jnp.float32)
    return (out.astype(wide) * jax.nn.sigmoid(gate.astype(wide))).astype(out.dtype)


@pytest.mark.parametrize("implementation", ["template", "reference", "xla"])
def test_a_public_call_takes_its_output_hook_alike_on_every_route(implementation):
    """`scaled_dot_product_attention` under an output gate (`gated`, a `Kind.OUTPUT` side `[B, S, H, Dv]`):
    each route's output and its gradients of the query, key, value and the gate on par with the gate written
    out in plain JAX after the reference (check 1): the template's route differentiates through its hook."""
    width = 32
    spans = template.spans(TOKENS, TOKENS, ROWS, causal=True)

    def ours(query, key, value, gate):
        return scaled_dot_product_attention(query, key, value, causal=True, implementation=implementation,
                                            output_hook=Hook(gated, (Side(gate, template.Kind.OUTPUT),)))

    def written(query, key, value, gate):
        return gated(template.reference(query, key, value, spans), gate)

    def draw(seed):
        query, key, value, _, _, dout = drawing(jnp.float32, width)(seed)
        gate = jax.random.normal(jax.random.key(seed + 1000), query.shape, jnp.float32)
        return query, key, value, gate, dout

    assert_as_exact(jax.jit(with_gradients(ours)), jax.jit(with_gradients(written)), draw,
                    f"public gated {implementation}", seeds=SEEDS)


def _rotated_shifted(x, positions, weight, freqs):
    """`rotated` shifted by 100,000 positions so naive single-float pi/2 range reduction loses phase precision
    while exact-product 4-bit Cody-Waite stays on par with float64."""
    return rotated(x, positions + np.int32(100_000), weight, freqs)


@INTERPRETS
@pytest.mark.parametrize("accurate", [False, True], ids=["fast", "accurate"])
def test_the_mosaic_training_step_computes_trigonometric_rotation_in_kernel_interpreted(accurate):
    """A `Kept.SPLIT` Mosaic training forward and backward at width 128 under `_rotated_shifted` (rows 15337,
    15338): the forward fuses the trigonometric rotation in registers (`op.query_mod` and `op.query_trig`),
    and the combined forward output and all five input/weight gradients match the eager reference in both the
    fast and accurate forms (check 1)."""
    width = 128
    spans = template.spans(TOKENS, TOKENS, ROWS, causal=True)
    target = generation.gpu_target("sm90")
    q_spec = jax.ShapeDtypeStruct((ROWS, TOKENS, HEADS, width), jnp.bfloat16)
    k_spec = jax.ShapeDtypeStruct((ROWS, TOKENS, KV_HEADS, width), jnp.bfloat16)
    w_spec = jax.ShapeDtypeStruct((1, width), jnp.float32)
    seen: list[attention_mosaic.MosaicForward] = []

    def check(q, k, v, qw, kw):
        op, _ = attention_mosaic._forward_call(
            q, k, v, spans, hooks(qw, kw, width, _rotated_shifted), scale=None, natural=accurate,
            residuals=template.Kept.SPLIT)
        seen.append(op)
        return q

    with _device(interpret=True, target=target):
        jax.eval_shape(check, q_spec, k_spec, k_spec, w_spec, w_spec)
    assert seen[0].query_mod is not None and seen[0].query_trig

    def ours(query, key, value, query_weight, key_weight, dout):
        hooked = hooks(query_weight, key_weight, width, _rotated_shifted)
        with _device(interpret=True, target=target):
            out, *residuals = attention_mosaic.forward(
                query, key, value, spans, hooked, natural=accurate, residuals=template.Kept.SPLIT,
                interpret=True)
            grads = attention_mosaic.backward(
                query, key, value, spans, hooked, dout, residuals=tuple(residuals), natural=accurate,
                accurate=accurate, interpret=True)
        dq, (dq_weight, _) = attention_route._pulled(query, _rotated_shifted, hooked.query.sides, grads.query)
        dk, (dk_weight, _) = attention_route._pulled(key, _rotated_shifted, hooked.key.sides, grads.key)
        return out, dq, dk, grads.value, dq_weight, dk_weight

    def reference(query, key, value, query_weight, key_weight):
        return template.reference(query, key, value, spans, hooks(query_weight, key_weight, width,
                                                                  _rotated_shifted))

    assert_as_exact(jax.jit(ours), jax.jit(with_gradients(reference)), drawing(jnp.bfloat16, width),
                    f"mosaic split trig training {'accurate' if accurate else 'fast'}", seeds=SEEDS)


@INTERPRETS
def test_the_mosaic_forward_preserves_signed_zero_in_trigonometric_prologue_interpreted():
    """In-kernel trigonometric prologue lowering preserves IEEE-754 `-0.0` on `sin` and `tan`: a hook
    branching on `signbit(sin(phase))` and `signbit(tan(phase))` with a host `-0.0`/`+0.0` side matches eager
    attention in the accurate route (check 1)."""
    width = 128
    half, quarter = width // 2, width // 4
    spans = template.spans(TOKENS, TOKENS, ROWS, causal=False)
    side_vals = np.concatenate([np.full((1, quarter), -0.0, np.float32),
                                np.full((1, width - quarter), 0.0, np.float32)], axis=-1)

    def signed_zero_trig(x, positions, side):
        wide = jnp.promote_types(x.dtype, jnp.float32)
        phase = positions.astype(jnp.float32) * side[:, :half].astype(jnp.float32)
        s_neg = jnp.signbit(jnp.sin(phase))
        t_neg = jnp.signbit(jnp.tan(phase))
        delta = jnp.where(s_neg & t_neg, np.float32(0.5), np.float32(-0.5)).astype(wide)
        return jnp.concatenate([(x[:, :half].astype(wide) + delta).astype(x.dtype), x[:, half:]], axis=-1)

    hooked = template.Hooks(query=Hook(signed_zero_trig, (Side(side_vals, template.Kind.WIDTH),)))
    target = generation.gpu_target("sm90")
    k_pos = jnp.concatenate([jnp.ones((quarter,), jnp.bfloat16), -jnp.ones((quarter,), jnp.bfloat16),
                             jnp.zeros((half,), jnp.bfloat16)])
    k_base = jnp.broadcast_to(
        jnp.where((jnp.arange(TOKENS) % 2 == 0)[:, None], k_pos, -k_pos)[None, :, None, :],
        (ROWS, TOKENS, KV_HEADS, width))
    v_sign = jnp.where((jnp.arange(TOKENS) % 2 == 0)[:, None],
                       jnp.ones((width,), jnp.bfloat16),
                       -jnp.ones((width,), jnp.bfloat16))[None, :, None, :]

    def draw(seed):
        q_raw, k_raw, v_raw = drawing(jnp.bfloat16, width)(seed)[:3]
        q = (np.float32(0.05) * q_raw.astype(jnp.float32)).astype(jnp.bfloat16)
        k = (k_base.astype(jnp.float32) + np.float32(0.05) * k_raw.astype(jnp.float32)).astype(jnp.bfloat16)
        v = (v_sign.astype(jnp.float32) + np.float32(0.1) * v_raw.astype(jnp.float32)).astype(jnp.bfloat16)
        return q, k, v

    q0, k0, v0 = draw(0)
    with _device(interpret=True, target=target):
        op, _ = attention_mosaic._forward_call(q0, k0, v0, spans, hooked, scale=None, natural=True)
        assert op.query_mod is not None and op.query_trig

    def ours(query, key, value):
        with _device(interpret=True, target=target):
            return attention_mosaic.forward(query, key, value, spans, hooked, natural=True, interpret=True)

    def reference(query, key, value):
        return template.reference(query, key, value, spans, hooked)

    assert_as_exact(jax.jit(ours), jax.jit(reference), draw, "mosaic forward signed zero trig", seeds=SEEDS)


def test_out_of_range_and_unproved_trigonometric_prologues_stay_eager():
    """Trigonometric query prologues fuse only when every surviving trig op is real 16/32-bit float statically
    proved within `TRIG_DOMAIN` from host bounds (row 15338): out-of-range shifts (`1 << 30`, including
    `1 / sin(angles)`), query-dependent arguments, `lax.iota`, complex64, and float64 operands stay eager."""
    width = 128
    spans = template.spans(TOKENS, TOKENS, ROWS, causal=True)
    q = jnp.ones((ROWS, TOKENS, HEADS, width), jnp.bfloat16)
    k = jnp.ones((ROWS, TOKENS, KV_HEADS, width), jnp.bfloat16)
    w = jnp.ones((1, width), jnp.float32)

    def huge_reciprocal_sin(x, positions, weight, freqs):
        del weight
        angles = (positions + np.int32(1 << 30)).astype(jnp.float32) * freqs.astype(jnp.float32)
        return (x.astype(jnp.float32) + 1.0 / jnp.sin(angles)).astype(x.dtype)

    def data_sin(x, positions):
        del positions
        return jnp.sin(x.astype(jnp.float32)).astype(x.dtype)

    def iota_sin(x, positions):
        del positions
        phase = jax.lax.iota(jnp.float32, x.shape[0])[:, None]
        return (x.astype(jnp.float32) + jnp.sin(phase)).astype(x.dtype)

    def complex_sin(x, positions):
        angles = (positions.astype(jnp.float32) + 1j).astype(jnp.complex64)
        return (x.astype(jnp.float32) + jnp.sin(angles).real).astype(x.dtype)

    def f64_sin(x, positions):
        return (x.astype(jnp.float32) + jnp.sin(positions.astype(jnp.float64)).astype(jnp.float32)
                ).astype(x.dtype)

    with generation.assumed("sm90"):
        for kept in (template.Kept.NONE, template.Kept.SPLIT):
            op, _ = attention_mosaic._forward_call(
                q, k, k, spans, hooks(w, w, width, _rotated_shifted), scale=None,
                natural=attention_mosaic.NATURAL, residuals=kept)
            assert op.query_mod is not None and op.query_trig, kept

        huge_hooks = hooks(w, w, width, huge_reciprocal_sin)
        op_huge, args_huge = attention_mosaic._forward_call(
            q, k, k, spans, huge_hooks, scale=None, natural=attention_mosaic.NATURAL,
            residuals=template.Kept.NONE)
        assert op_huge.query_mod is None
        expected = template.prologued(q, huge_reciprocal_sin, huge_hooks.query.sides)
        assert bool(jnp.all(jnp.isfinite(args_huge[0])))
        np.testing.assert_array_equal(np.asarray(args_huge[0]), np.asarray(expected))

        for fn in (data_sin, iota_sin, complex_sin):
            op, _ = attention_mosaic._forward_call(
                q, k, k, spans, template.Hooks(query=Hook(fn)), scale=None,
                natural=attention_mosaic.NATURAL, residuals=template.Kept.NONE)
            assert op.query_mod is None, fn.__name__

        with jax.enable_x64(new_val=True):
            op_f64, _ = attention_mosaic._forward_call(
                q, k, k, spans, template.Hooks(query=Hook(f64_sin)), scale=None,
                natural=attention_mosaic.NATURAL, residuals=template.Kept.NONE)
            assert op_f64.query_mod is None


def test_trigonometric_prologue_proof_checks_actual_launch_geometry_and_host_bounds():
    """Trigonometric proof rejects device-resident `jax.Array` sides without host transfer, declines
    runtime-traced sides without retaining tracers in `_STAGED_PROLOGUES`, and proves every emitted launch
    geometry rather than a fixed 64-row tile."""
    from jax.core import Tracer

    width = 128
    spans = template.spans(TOKENS, TOKENS, ROWS, causal=True)
    q = jnp.ones((ROWS, TOKENS, HEADS, width), jnp.bfloat16)
    k = jnp.ones((ROWS, TOKENS, KV_HEADS, width), jnp.bfloat16)
    w = jnp.ones((1, width), jnp.float32)

    def shape_branching_sin(x, positions, freqs):
        shift = np.int32(0 if x.shape[0] == 64 else (1 << 30))
        angles = (positions + shift).astype(jnp.float32) * freqs[:, :width // 2].astype(jnp.float32)
        return jnp.concatenate([(x[:, :width // 2].astype(jnp.float32) + jnp.sin(angles)).astype(x.dtype),
                                x[:, width // 2:]], axis=-1)

    branch_hooks = template.Hooks(query=Hook(shape_branching_sin,
                                             (Side(frequencies(width), template.Kind.WIDTH),)))
    with generation.assumed("sm90"):
        dev_hooks = template.Hooks(query=Hook(rotated, (Side(w, template.Kind.WIDTH),
                                                        Side(jnp.asarray(frequencies(width)),
                                                             template.Kind.WIDTH))))
        op_dev, _ = attention_mosaic._forward_call(
            q, k, k, spans, dev_hooks, scale=None, natural=attention_mosaic.NATURAL,
            residuals=template.Kept.NONE)
        assert op_dev.query_mod is None

        op_64, _ = attention_mosaic._forward_call(
            q, k, k, spans, branch_hooks, scale=None, natural=attention_mosaic.NATURAL,
            residuals=template.Kept.NONE)
        assert op_64.query_mod is not None and op_64.query_trig

        traced_ops: list[attention_mosaic.MosaicForward] = []

        class _Box:
            def __init__(self, value):
                self.value = value

        @jax.jit
        def with_traced_freq(freq, bias):
            box = _Box(bias)

            def closing(x, positions, *, held=box):
                del positions
                return (x.astype(jnp.float32) + held.value).astype(x.dtype)

            attention_mosaic_registers.staged_prologue_for(
                64, width, q.dtype, closing, (), (), (), rewrite_trig=False)
            h = template.Hooks(query=Hook(rotated, (Side(w, template.Kind.WIDTH),
                                                    Side(freq, template.Kind.WIDTH))))
            op, _ = attention_mosaic._forward_call(
                q, k, k, spans, h, scale=None, natural=attention_mosaic.NATURAL,
                residuals=template.Kept.NONE)
            traced_ops.append(op)
            return freq

        with_traced_freq(jnp.asarray(frequencies(width)), jnp.float32(0.5))
        assert traced_ops[0].query_mod is None

    q_short = jnp.ones((ROWS, 32, HEADS, width), jnp.bfloat16)
    k_short = jnp.ones((ROWS, 32, KV_HEADS, width), jnp.bfloat16)
    spans_short = template.spans(32, 32, ROWS, causal=True)
    with generation.assumed("sm80"):
        plain_op, plain_args = attention_mosaic._forward_call(
            q_short, k_short, k_short, spans_short, None, scale=None, natural=attention_mosaic.NATURAL)
        plain_cfg = plain_op.taken(plain_op.bind(*plain_args, residuals=template.Kept.NONE, interpret=False))
        assert isinstance(plain_cfg, attention_mosaic.Tiles) and plain_cfg.block_q != 64
        op_short, _ = attention_mosaic._forward_call(
            q_short, k_short, k_short, spans_short, branch_hooks, scale=None,
            natural=attention_mosaic.NATURAL, residuals=template.Kept.NONE)
        assert op_short.query_mod is None

    for held in attention_mosaic_registers._STAGED_PROLOGUES.values():
        program = held[0][0]
        assert not any(isinstance(const, Tracer) for const in program.consts)


@COMPILES_ON_CPU
def test_short_rotated_forward_compiles_spill_free_on_sm86():
    """Two-token causal forwards of 32- and 64-wide heads under `rope.rotation_prologue` on a compile-only
    sm86 GPU (`block_q=16`, `m_warps=1`, `sliced_columns=32`): 32-wide heads decline 16-column prologue
    fusion before certification (`MosaicForward._launch_legal`) and compile through the public route;
    64-wide heads admit fused 32-column rotation and stage the query tile through `Family.staged` without
    an optimized store from split-column accumulator warps (`attention_mosaic_forward._prologued`, row
    5264)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    from dew.nn.rope import rotation_prologue

    tokens = 2
    spans = template.spans(tokens, tokens, 1, causal=True)

    def make_case(width: int) -> tuple[list[attention_mosaic.MosaicForward], KernelCase]:
        query = jax.ShapeDtypeStruct((1, tokens, 4, width), jnp.bfloat16)
        key = jax.ShapeDtypeStruct((1, tokens, 2, width), jnp.bfloat16)
        angles = jax.ShapeDtypeStruct((tokens, width // 2), jnp.float32)
        seen: list[attention_mosaic.MosaicForward] = []

        def check(q, k, v, cos, sin):
            hook = template.Hooks(query=rotation_prologue(cos, sin, width, tokens))
            op, _ = attention_mosaic._forward_call(
                q, k, v, spans, hook, scale=None, natural=attention_mosaic.NATURAL,
                residuals=template.Kept.NONE)
            seen.append(op)
            return q

        jax.eval_shape(check, query, key, key, angles, angles)

        def forward(q, k, v, cos, sin):
            prologue = rotation_prologue(cos, sin, width, tokens)
            if width == 32:
                return scaled_dot_product_attention(
                    q, k, v, causal=True, implementation="template", query_prologue=prologue)
            return attention_mosaic.forward(
                q, k, v, spans, template.Hooks(query=prologue), residuals=template.Kept.NONE)

        return seen, KernelCase(
            f"sm86-short-rot-{width}", lambda: (forward, (query, key, key, angles, angles)))

    with generation.assumed("sm86"):
        seen32, case32 = make_case(32)
        seen64, case64 = make_case(64)
        assert seen32[0].query_mod is None
        assert seen64[0].query_mod is not None
        found = compile_mosaic_kernels([case32, case64], "sm86")
    assert found and all(run["kernels"] for run in found), found
    failed = mosaic_failures(found)
    assert not failed, "\n".join(failed)
