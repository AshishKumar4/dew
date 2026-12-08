"""The attention template's Mosaic GPU mainloop compiled at the tiles its models decide
(dew.nn.kernels.templates.attention_mosaic): each launch, forward, backward and decode step, compiled by XLA's
CUDA backend for a compile-only A100 and H100 on the CPU (tests/kernel_compile.py), within its block and
spill-free; an A100's launches counting the shared memory their lowering asks for; and the launches lowered
for an H100 and a v5e: each stating its outputs' dimensions, a hook's approximated operations exact, every
score hook's lowering. The mainloop's values are tests/test_attention_mosaic.py's."""


import dataclasses
import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from fla_gdn_support import KernelCase
from generation_support import COMPILES_FOR_TPU, COMPILES_ON_CPU, lowers
from jax.sharding import Mesh
from kernel_compile import (
    compile_mosaic_kernels,
    failing_runs,
    gate_generations,
    lowered_for,
    mosaic_failures,
    runs,
    spills,
)
from test_attention_mosaic import BACKWARD_HOOKS, _pinned, _residuals
from test_attention_template import CASES, ROWS, arguments, geometry as core_geometry
from test_attention_triton import SCORE_HOOKS, score_hooks

from dew._devices import cuda_builds
from dew.nn.attention import scaled_dot_product_attention
from dew.nn.kernels import generation, targets, tuning
from dew.nn.kernels.templates import (
    assembled,
    attention as template,
    attention_mosaic,
    attention_mosaic_program,
    attention_route,
    bundles,
)
from dew.nn.kernels.templates.hooks import Hook, Side

pytestmark = pytest.mark.kernel


GATED = gate_generations(scoped=True, tpu=True,
                         needs=lambda family, architecture: attention_mosaic_program.qualified(family))
"""The GPUs whose launches the resource gates compile: one of each architecture whose bundle the mainloop
runs on (`kernel_compile.gate_generations`, its launches' flags, the bundle qualified for it,
`attention_mosaic_program.qualified`: a family whose consumers issue their products)."""


FAMILY_GPUS = ("sm80", "sm86", "sm90", "sm100", "sm120")
"""One GPU of each family's distinct facts, the hooked and cached gate cells' (row 12438): an A100's mma.sync
at 164 KiB of shared memory, an A10's at 99 KiB, an H100's wgmma, a B200's tcgen05, consumer Blackwell's;
an L4 (sm89) is an A10's family and shared memory for every 16-bit call the gates compile
(`targets.GpuTarget`), so its hookless cells alone are its own."""


BACKWARD_GATED = gate_generations(tpu=True, needs=lambda family, architecture: (
    attention_mosaic_program.runs_backward(family)))
"""The GPUs whose backward launches the gate compiles: one of each architecture with a bundle the backward
runs on (its launches scope no product scratch: `runs_backward`), a B200's and consumer Blackwell's the
mma.sync rings their consumers feed, the one launch's alone."""


FP32_GATED = gate_generations(scoped=True, tpu=True, needs=lambda family, architecture: (
    attention_mosaic_program.qualified(family) and attention_mosaic_program.loads_parts(family)))
"""The GPUs whose fp32 forwards the gate compiles: one of each architecture whose bundle the mainloop runs on
and loads a forward's fp32 parts (`loads_parts`); every other's fp32 call takes another mainloop."""


@functools.cache
def _hook_has_params(hooks: str) -> bool:
    return hooks != "none" and bool(score_hooks(SCORE_HOOKS[hooks], 8, 8, 64, rows=1, heads=4)[1])


def _takes(generation_name: str, accurate: bool, hooks: str) -> bool:
    """Whether the backward takes a gate call of `accurate`'s form under `hooks` on `generation_name`: every
    form where its bundle's dQ launch has a producer, the one launch's forms (`fuses`) where it has none."""
    family = attention_mosaic_program.backward_bundle(generation_name, jnp.bfloat16)
    parametrized = _hook_has_params(hooks)
    return not attention_mosaic_program.split_queries(family) or attention_mosaic_program.fuses(accurate,
                                                                                                 parametrized)


COMPILED_HOOKS = [hooks for hooks in BACKWARD_HOOKS if hooks not in ("none", "resumed")]
"""The score hooks whose launches the gates compile: every one but a resumed partial, an initial state as
sinks are (`template.sinks`: a numerator of zeros), which a launch reads as arrays whatever their values, so
its every kernel is the sinks' (the same module hash at each gate cell, 2026-11-12)."""


FORWARD_HOOKS = [hooks for hooks in COMPILED_HOOKS if hooks != "custom-vjp"]
"""`COMPILED_HOOKS` whose forward is distinct: `custom_softcap`'s forward is `softcap`'s."""


INFERENCE_HOOKS = ("tile-bias", "band-bias", "key-bias", "row-indexed", "softcap-sinks-alibi")
"""The score hooks an H100 compiles in its inference forward (`Kept.NONE`), covering every parameter `Kind`,
softcap, initial state and row-indexed coordinates; its training forward compiles all of `FORWARD_HOOKS`."""


BACKWARD_GATE = [(generation_name, width, False, "none") for generation_name in BACKWARD_GATED
                 for width in (64, 128, 256)]


BACKWARD_GATE += [(generation_name, 128, True, "none") for generation_name in BACKWARD_GATED]


BACKWARD_GATE += [("sm90", 128, False, hooks) for hooks in COMPILED_HOOKS]


BACKWARD_GATE += [(generation_name, 128, accurate, hooks) for generation_name in BACKWARD_GATED
                  if generation_name in FAMILY_GPUS for accurate in (False, True)
                  for hooks in ("row-indexed", "tile-bias") if (generation_name, accurate) != ("sm90", False)]


BACKWARD_GATE += [("sm90", 256, False, "softcap")]


BACKWARD_GATE = [case for case in BACKWARD_GATE if _takes(case[0], case[2], case[3])]
"""The backward resource gate's cases, each a form its GPU's bundles take (`_takes`; a form of two launches
refused by its typed fact where the bundle's dQ launch has no producer): each GPU whose family the backward
runs on (`BACKWARD_GATED`), a causal call's head widths in the fast form and 128 in the accurate one,
hookless; each score hook 128 wide on an H100 in the fast form, and a row-indexed and a tile bias in each
form on each family's GPU (`FAMILY_GPUS`, row 12438; row 2281: its live set beside the step's;
FS-A100CHECK1d: the accurate form under a row-indexed hook failed an A100's layout inference, a case no
fast-form gate lowered); and Gemma 2's, a softcap 256 wide on
an H100, whose one launch's consumers share a key block within its block where its hook reserves no
reduction scratch (row 3704, `hook_reduces`)."""


def _gated_hooks(hooks: str, queries: int, width: int):
    """The gate's score hook `SCORE_HOOKS[hooks]` over `queries` queries and keys, four query heads, its
    parameters' first draw (`score_hooks`), as `template.Hooks`; None for none; `'dropout'` for fp16/bf16
    probability dropout at rate 0.1 (row 9526)."""
    if hooks == "none":
        return None
    if hooks == "dropout":
        return template.Hooks(drop=template.Dropout(
            jax.random.key_data(jax.random.key(0)),
            jnp.arange(1, dtype=jnp.int32), jnp.arange(4, dtype=jnp.int32), 0.1))
    score_mod, kinds, draw_hooks = score_hooks(SCORE_HOOKS[hooks], queries, queries, width, rows=1, heads=4)
    params, initial = draw_hooks(0)
    return template.Hooks(score=Hook(score_mod, tuple(Side(value, kind)
                                                      for value, kind in zip(params, kinds, strict=True))),
                          initial=initial)


def _gated_backward(generation_name: str, width: int, accurate: bool, hooks: str = "none",
                    dtype=jnp.bfloat16):
    """The resource gate's backward op, bound arguments and derived config: a causal call of 512 queries,
    four query heads over two key heads `width` wide, in `dtype` (bf16 by default), in the form `accurate`
    names, under the score hook `hooks` names (`_gated_hooks`), for `generation_name`."""
    queries = 512
    spans = template.spans(queries, queries, 1, causal=True)
    query = jnp.zeros((1, queries, 4, width), dtype)
    key = jnp.zeros((1, queries, 2, width), dtype)
    hooked = _gated_hooks(hooks, queries, width)
    with generation.assumed(generation_name):
        op, args = attention_mosaic._backward_call(query, key, key, spans, hooked, query,
                                                   _residuals(query.shape), accurate=accurate, scale=None,
                                                   natural=attention_mosaic.NATURAL)
        ba = op.bind(*args, interpret=False)
        return op, ba, op.derived(ba, generation.gpu_target())


def _least_beyond(op, ba, generation_name: str):
    """The tile `op`'s derivation takes for `ba` on `generation_name` grown by the least factor that holds one
    (its block's shared memory that many times its own, bisected up to four), or None where none at four
    holds one: the least the model says its launches stage."""
    with generation.assumed(generation_name):
        target = generation.gpu_target()
        own = targets.shared_budget(target)

    def fits(factor: float) -> bool:
        grown = dataclasses.replace(target, shared_limit=int(own * factor))
        with generation.assumed(generation_name):
            return op._has_config(ba, grown)

    low, high = 1.0, 4.0
    if not fits(high):
        return None
    while high - low > 1 / 256:
        middle = (low + high) / 2
        low, high = (low, middle) if fits(middle) else (middle, high)
    grown = dataclasses.replace(target, shared_limit=int(own * high))
    with generation.assumed(generation_name):
        return op.derived(ba, grown)


DROPPING = tuple(generation_name for generation_name in GATED
                 if (family := bundles.of(generation_name, jnp.float16, scoped=True, tpu=True)) is not None
                 and not family.places_on_role)
"""`GATED`'s GPUs whose family's mainloop drops: every one but those whose products a role places, whose walk
takes no dropout (`MosaicForward._placed_refusal`)."""


REPRESENTATIVE_HOOKS = ("tile-bias", "band-bias", "row-indexed", "softcap-sinks-alibi")
"""The score hooks a family other than the H100's compiles under: a tile's and a band's parameter loads, a
hook reading its rows' coordinates, and a softcap, sinks and slopes at once (the largest live set of a
row's state); the H100 compiles every one (`COMPILED_HOOKS`)."""


FORWARD_GATE = [(generation_name, width, training, "none") for generation_name in GATED
                for width in (64, 128, 256) for training in (template.Kept.NONE, template.Kept.SPLIT)]


FORWARD_GATE += [(generation_name, 128, template.Kept.OUTPUT, "none") for generation_name in GATED]


FORWARD_GATE += [("sm90", 128, template.Kept.NONE, hooks) for hooks in INFERENCE_HOOKS]
FORWARD_GATE += [("sm90", 128, template.Kept.SPLIT, hooks) for hooks in FORWARD_HOOKS]


FORWARD_GATE += [(generation_name, 128, template.Kept.SPLIT, hooks) for generation_name in GATED
                 if generation_name in FAMILY_GPUS and generation_name != "sm90"
                 for hooks in REPRESENTATIVE_HOOKS]


FORWARD_GATE += [(generation_name, 256, template.Kept.NONE, "softcap") for generation_name in GATED
                 if generation_name in ("sm90", "sm100")]


FORWARD_GATE = [(*case, jnp.bfloat16) for case in FORWARD_GATE]


FORWARD_GATE += [(generation_name, width, template.Kept.SPLIT, "none", jnp.float16)
                 for generation_name in GATED for width in (64, 128)]


FORWARD_GATE += [(generation_name, 128, template.Kept.SPLIT, "dropout", jnp.float16)
                 for generation_name in DROPPING]


"""The forward resource gate's cases: each GPU whose family the mainloop qualifies (`GATED`), a causal call's
head widths, inference and the anchor's split sums (training's largest live set), the 16-bit fast path's
output at 128, hookless; each score hook 128 wide on an H100 in both, and the representative hooks
(`REPRESENTATIVE_HOOKS`) in the split sums on each other family's GPU (`FAMILY_GPUS`; row 2281: its live
set beside the walk's; row 12438); a softcap's inference forward 256 wide (Gemma's) on an H100 and a B200,
all in bf16; and fp16's training forwards
(row 3514: an A100's fp16 training forward at width 64 spilled 24 bytes), hookless and dropping where the
mainloop drops (`DROPPING`: its kept weights' two parts beside the step, `weight_parts`; row 9526: an
sm100's split training forward at width 128 spilled 20 bytes, its warpgroup selector and walk bound held
across the register move, none with each consumer a static branch, its draw unpriced); and a B200's bf16
forwards on tcgen05's chunks (products into scoped tensor memory, read back into registers, the weights
staged for the values' product: the Blackwell fold's H1)."""


def _template_step(query, key, value):
    """A training step's attention on the public call's template route, causal: its output's sum's gradients
    in the query, key and value."""

    def loss(query, key, value):
        out = scaled_dot_product_attention(query, key, value, implementation="template", causal=True)
        return out.astype(jnp.float32).sum()
    return jax.grad(loss, argnums=(0, 1, 2))(query, key, value)


def staged_widths(generation_name: str, dtype) -> tuple[int, ...]:
    """The head widths the mainloop stages for operands of `dtype` on a GPU of `generation_name`, every
    bundle of its taking them (`bundles.layouts`, `attention_mosaic_program.refused`): each power of two a
    call's width rounds up to, in whole swizzled rows (`attention_mosaic_program._width`), up to the widest
    a bundle copies; the widths the route takes and stages, each a distinct launch."""
    from dew.nn.kernels.templates.attention_mosaic_program import _width, refused

    with generation.assumed(generation_name):
        families = bundles.layouts(generation_name, dtype, 1, scoped=True)
        return tuple(sorted({_width(2 ** power, family, dtype) for family in families for power in range(3, 9)
                             if refused(dtype, 2 ** power, 2 ** power, None, backward=False, family=family)
                             is None}))


WORK_LISTS = (("decode", 1, 32, 8), ("prefill", 100, 4, 2))
"""The work list's calls the gate lowers: a decode step's one position over 32 query heads of 8 key heads,
and an inference call of 100 causal positions over 4 of 2, which the template route serves as the work list
where its packed rows stream (`attention_decode.serves`; IG-FINAL3-h100's 32-wide call, no case of a
decode-only gate)."""


def _served(generation_name: str, positions: int, heads: int, kv_heads: int, width: int, stored: str) -> bool:
    """Whether the template route runs a non-quantized call of `positions` causal positions over `heads`
    query heads of `kv_heads`, `width` wide, its cache `stored`, as the work list on a GPU of
    `generation_name`: the Mosaic forward takes it (`attention_mosaic.forward_declined`) and the work list
    serves it (`attention_decode.serves`), the route's own declarations (`attention_route`)."""
    from dew.nn.kernels.templates import attention_decode

    rows, keys = 2, 2048 if positions == 1 else positions
    dtype = jnp.float32 if stored == "float32" else jnp.bfloat16
    query = jax.ShapeDtypeStruct((rows, positions, heads, width), dtype)
    key = jax.ShapeDtypeStruct((rows, keys, kv_heads, width), dtype)
    with generation.assumed(generation_name):
        target = generation.gpu_target()
        if not attention_decode.serves(query, key, None, natural=False, target=target):
            return False
        declined: list[object] = []
        jax.eval_shape(
            lambda q, k: (declined.append(attention_mosaic.forward_declined(
                q, k, k, template.spans(positions, keys, rows, causal=positions > 1))), q)[1],
            query, key)
        return declined[0] is None


WORK_LIST_GPUS = tuple(name for name in GATED if staged_widths(name, jnp.bfloat16))
"""One GPU of each architecture whose bundles stage a head for the Mosaic mainloop (`GATED`,
`staged_widths`), each the work list's gate compiles for."""


DECODE_GATE = [(generation_name, width, stored, call) for generation_name in WORK_LIST_GPUS
               if generation_name in FAMILY_GPUS
               for width in staged_widths(generation_name, jnp.bfloat16)
               if generation_name == "sm90" or width == max(staged_widths(generation_name, jnp.bfloat16))
               for stored in ("bfloat16", "int8", "float32")
               if stored == "bfloat16" or generation_name == "sm90"
               or (stored, generation_name) == ("int8", "sm80")
               for call, positions, heads, kv_heads in WORK_LISTS
               if stored == "bfloat16" or call == "decode"]
"""The work list gate's cells: each family's GPU the route serves the work list on (`WORK_LIST_GPUS`,
`FAMILY_GPUS`), at its widest staged head and on an H100 each width its bundles stage (row 12438;
`staged_widths`, the declarations the route's legality reads: a 32-wide call's mma.sync launch was no case
of the gate's 64 and 128, and its magnitudes' transposed load failed on an H100, IG-FINAL3), a bf16 decode
step and inference call, and on an H100 (an A100 too for int8) each other cache of a decode step (int8
codes, an fp32 query's parts); a cell decides as it
runs whether the route serves it as the work list (`_served`), so collecting the gate derives no tiles (its
96 derivations took 59 of the module's 67 s import, every CI shard's)."""


@COMPILES_ON_CPU
@pytest.mark.parametrize(("generation_name", "width", "stored", "call"), DECODE_GATE,
                         ids=[f"{g}-{w}-{s}-{c}" for g, w, s, c in DECODE_GATE])
def test_a_decode_step_compiles_spill_free_at_its_plans_tiles(generation_name, width, stored, call):
    """A decode step (`attention_decode.attend`: its plain launch at the plan's streaming key tile and
    slices, `MosaicForward.streaming`, and its masked rewalk's launches), 32 query heads over 8 key heads
    `width` wide, two rows of 4096 keys, its cache bf16, int8 codes with their scales (each slot converted
    in registers, `_Codes`) or float32 under a float32 query (its parts, `MosaicForward.parts`), lowered
    and compiled by ptxas for `generation_name` on this CPU (tests/kernel_compile.py): every launch within
    its shared memory and spilling nothing (`mosaic_failures`), where the forward gate's prefill calls
    derive their own tiles."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    from dew.nn.kernels.templates import attention_decode

    positions, heads, kv_heads = next(shape for name, *shape in WORK_LISTS if name == call)
    quantized = stored == "int8"
    served = True if quantized else _served(generation_name, positions, heads, kv_heads, width, stored)
    rows, keys = 2, 2048 if positions == 1 else positions
    query = jax.ShapeDtypeStruct((rows, positions, heads, width),
                                 jnp.float32 if stored == "float32" else jnp.bfloat16)
    key = jax.ShapeDtypeStruct((rows, keys, kv_heads, width), jnp.dtype(stored))
    scale = jax.ShapeDtypeStruct((rows, kv_heads, keys), jnp.float32)
    spans = (template.spans(1, keys, rows, lengths=jnp.asarray([keys, keys - 77], jnp.int32))
             if positions == 1 else template.spans(positions, keys, rows, causal=True))

    def decode(query, key, value, *scales):
        # A 16-bit or fp32 cache the work list does not serve runs as the route runs it (`_served`), the
        # cell compiling that; an int8 cache's refusal is certified below.
        if served or quantized:
            return attention_decode.attend(query, key, value, spans, scales=scales or None)
        return attention_route.attend(query, key, value, spans, natural=False)

    operands = (query, key, key, *((scale, scale) if quantized else ()))
    with generation.assumed(generation_name):
        found = compile_mosaic_kernels([KernelCase(f"decode-{width}-{call}", lambda: (decode, operands))],
                                       generation_name)
    failed = mosaic_failures(found)
    if failed and stored == "int8":
        record = found[0]
        # Refused as every build's GPUs refuse it, each build's run on its own judged evidence: no build's run
        # lowers a program the gate failed.
        for run in failing_runs(record):
            offered = [cert for cert in run.get("certifications", ()) if cert["op"] == "MosaicForward"]
            assert "derives no config" in run.get("error", ""), "\n".join(failed)
            assert not run.get("uncertified") and not run.get("unjudged") and not run.get("rejected"), run
            assert offered and all(any(refused for _, _, refused in cert["kernels"].values())
                                   for cert in offered), "\n".join(failed)
    else:
        assert not failed, "\n".join(failed)


@COMPILES_ON_CPU
@pytest.mark.parametrize(("generation_name", "width"), [("sm80", 64), ("sm100", 256)])
def test_a_public_fp32_decode_fallback_reports_every_plain_forward_kernels_resources(generation_name, width):
    """A public fp32 decode whose head width or GPU falls back to Pallas-Triton plain-forward
    kernels (`attention_route.attend`: sm80 64-wide, sm90/sm100 256-wide) reports every Triton kernel's
    shared bytes, registers, spills and TMEM usage through `compile_mosaic_kernels` / `mosaic_failures` with
    zero unread fields, in every build's run; a run of a build this process does not compile with names each
    Triton kernel unqualified, using this process's own compile figures."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    from dew.nn.kernels.templates import attention_route

    rows, keys = 2, 4096
    query = jax.ShapeDtypeStruct((rows, 1, 32, width), jnp.float32)
    key = jax.ShapeDtypeStruct((rows, keys, 8, width), jnp.float32)
    spans = template.spans(1, keys, rows, causal=False)

    def decode(query, key, value):
        return attention_route.attend(query, key, value, spans, natural=False)

    with generation.assumed(generation_name):
        found = compile_mosaic_kernels([KernelCase("decode", lambda: (decode, (query, key, key)))],
                                       generation_name)
    for run in runs(found):
        kernels = run["kernels"]
        assert kernels and all(k["kind"] == "triton" for k in kernels), kernels
        names = {k["kernel"] for k in kernels}
        assert "attention_forward" in names and "attention_forward_scaled" in names, names
        assert all(not k["unread"] for k in kernels), kernels
        # Another build's run assembles no Triton kernel (no PTX of it printed): each of its program's is
        # named unqualified (beside its certifications' own), its figures this process's compile's, never
        # that build's evidence.
        if run["build"] not in cuda_builds():
            named = {assembled.launch_name(k["kernel"], k["launch"]) for k in kernels}
            assert named <= set(run["unqualified"]), (named, run["unqualified"])
    failed = mosaic_failures(found)
    assert not failed, "\n".join(failed)


@COMPILES_ON_CPU
@pytest.mark.parametrize("generation_name", FAMILY_GPUS)
@pytest.mark.parametrize("page", [16, 1], ids=["p16", "p1"])
def test_a_paged_decode_step_compiles_spill_free_at_its_plans_tiles(generation_name, page):
    """A decode step over a paged cache of 16- or 1-key pages (`attention_decode.attend` over pools
    `[KV, P, page, D]` and a table), 32 query heads over 8 key heads 64 wide, its key tile of several pages
    gathered through the table (`attention_mosaic_forward.paged_reads`): 16-key pages over 16 rows of 4096
    keys (split-slice + merge on Hopper and Blackwell, single-slice on Ampere), and 1-key pages over 32 rows
    of 512 keys (single-slice across every family), lowered and compiled by ptxas for `generation_name` on
    this CPU, every launch within its shared memory and spilling nothing (`mosaic_failures`)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    from dew.nn.kernels.templates import attention_decode

    rows, keys, width = (16, 4096, 64) if page == 16 else (32, 512, 64)
    query = jax.ShapeDtypeStruct((rows, 1, 32, width), jnp.bfloat16)
    pool = jax.ShapeDtypeStruct((8, rows * keys // page, page, width), jnp.bfloat16)
    table = jax.ShapeDtypeStruct((rows, keys // page), jnp.int32)
    spans = template.spans(1, keys, rows, lengths=jnp.full((rows,), keys - 77, jnp.int32))

    def decode(query, key, value, table):
        return attention_decode.attend(query, key, value, spans, table=table)

    cases = [KernelCase(f"paged-decode-p{page}", lambda: (decode, (query, pool, pool, table)))]
    with generation.assumed(generation_name):
        found = compile_mosaic_kernels(cases, generation_name)
    failed = mosaic_failures(found)
    assert not failed, "\n".join(failed)


@COMPILES_ON_CPU
@pytest.mark.parametrize("generation_name", ["sm80", "sm90"])
def test_a_narrow_heads_rotation_on_a_decode_steps_rows_compiles(generation_name):
    """A decode token's query of 32-wide heads under its rotation (`rope.rotation_prologue`, its angles and
    halves 16 columns), over 64 cached keys, through the public call on the template, lowered and compiled
    by ptxas for `generation_name` on this CPU: every launch within its shared memory and spilling nothing.
    Its 16-row tile's mma.sync layout tiles 32 columns, which lay out no 16-column value, so its launches
    take the rotation where their layout holds it or before the launch (`MosaicForward._launch_legal`);
    held at 16 rows, its certification raised as it lowered, a bf16 decoder's decode step on an H100 and an
    A100 (rows 15358, 15364)."""
    from dew.nn.rope import rotation_prologue

    width, keys = 32, 64
    query = jax.ShapeDtypeStruct((1, 1, 4, width), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((1, keys, 2, width), jnp.bfloat16)
    angles = jax.ShapeDtypeStruct((1, width // 2), jnp.float32)

    def decode(query, key, value, cos, sin):
        return scaled_dot_product_attention(query, key, value, implementation="template",
                                            query_prologue=rotation_prologue(cos, sin, width, 1))

    with generation.assumed(generation_name):
        found = compile_mosaic_kernels(
            [KernelCase(f"rotated-decode-{width}", lambda: (decode, (query, key, key, angles, angles)))],
            generation_name)
    failed = mosaic_failures(found)
    assert not failed, "\n".join(failed)


@COMPILES_ON_CPU
@pytest.mark.parametrize(("generation_name", "width", "training", "hooks", "dtype"), FORWARD_GATE,
                         ids=[f"{g}-{w}-{t.name}-{jnp.dtype(d).name}-{h}"
                              for g, w, t, h, d in FORWARD_GATE])
def test_the_forward_compiles_spill_free_as_its_model_decides(generation_name, width, training, hooks,
                                                              dtype):
    """The forward, the training forward where `training`, at its derived tiles of a causal call `width`
    wide under `hooks`, in `dtype`, lowered and compiled by ptxas for `generation_name` on this CPU
    (tests/kernel_compile.py): every launch within its shared memory, spilling nothing (`mosaic_failures`)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    queries = 512
    spans = template.spans(queries, queries, 1, causal=True)
    query = jax.ShapeDtypeStruct((1, queries, 4, width), dtype)
    key = jax.ShapeDtypeStruct((1, queries, 2, width), dtype)
    with generation.assumed(generation_name):
        hooked = _gated_hooks(hooks, queries, width)

        def forward(query, key, value):
            return attention_mosaic.forward(query, key, value, spans, hooked, residuals=training)

        found = compile_mosaic_kernels([KernelCase(f"forward-{hooks}", lambda: (forward, (query, key, key)))],
                                       generation_name)
    failed = mosaic_failures(found)
    assert not failed, "\n".join(failed)


FP32_GATED_WIDTHS = [(gen, w) for gen in FP32_GATED for w in ((64, 128, 256) if gen == "sm90" else (64, 128))]


@COMPILES_ON_CPU
@pytest.mark.parametrize(("generation_name", "width"), FP32_GATED_WIDTHS,
                         ids=[f"{g}-{w}" for g, w in FP32_GATED_WIDTHS])
def test_an_fp32_forward_compiles_spill_free_as_its_model_decides(generation_name, width):
    """An fp32 call's inference forward (`MosaicForward.parts`: its operands bf16 parts) at its derived tiles
    of a causal call 64, 128 (and 256 on Hopper, row 6508) wide, lowered and compiled by ptxas for
    `generation_name` on this CPU: every launch within its shared memory, spilling nothing."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    queries = 512
    spans = template.spans(queries, queries, 1, causal=True)
    query = jax.ShapeDtypeStruct((1, queries, 4, width), jnp.float32)
    key = jax.ShapeDtypeStruct((1, queries, 2, width), jnp.float32)
    # Its parts are the default precision's alone (`MosaicForward.refusal`); the suite runs at HIGHEST.
    with generation.assumed(generation_name), jax.default_matmul_precision("default"):
        def forward(query, key, value):
            return attention_mosaic.forward(query, key, value, spans, None)

        found = compile_mosaic_kernels([KernelCase(f"fp32-forward-{width}",
                                                   lambda: (forward, (query, key, key)))], generation_name)
    failed = mosaic_failures(found)
    assert not failed, "\n".join(failed)


@COMPILES_ON_CPU
@pytest.mark.parametrize("deterministic", [False, True], ids=["one-launch", "deterministic"])
@pytest.mark.parametrize("tokens", [16, 32])
def test_a_short_training_calls_backward_compiles_spill_free_for_an_a100(tokens, deterministic, request):
    """A bf16 training step's template attention over fewer tokens than a role's 64 rows, four query heads
    over two 32 wide, its backward one launch or, under --xla_gpu_deterministic_ops, two, lowered and
    compiled by ptxas for an A100 on this CPU, within its shared memory and spilling nothing: a backward's
    tiles hold a role's rows of keys however few the call's (`attention_mosaic_derivation._role_rows`), where
    a forward's few-query tile (`query_rows`) under 64 query rows lowered in neither launch ("Cannot cast to
    layout" of 16 key rows to a consumer's 64; at 32 the one launch's "cannot relayout"; row 5326)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    if deterministic:
        request.getfixturevalue("with_deterministic_ops")
    query = jax.ShapeDtypeStruct((8, tokens, 4, 32), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((8, tokens, 2, 32), jnp.bfloat16)
    case = KernelCase("short step", lambda: (_template_step, (query, key, key)), {})
    found = compile_mosaic_kernels([case], "sm80")
    assert not mosaic_failures(found), "\n".join(mosaic_failures(found))


def _check_backward_case(generation_name: str, width: int, accurate: bool, hooks: str) -> None:
    """Compile and check one backward gate cell `(generation_name, width, accurate, hooks)`."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    queries = 512
    spans = template.spans(queries, queries, 1, causal=True)
    query = jax.ShapeDtypeStruct((1, queries, 4, width), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((1, queries, 2, width), jnp.bfloat16)
    residuals = _residuals(query.shape)
    shapes = jax.tree.map(lambda array: jax.ShapeDtypeStruct(array.shape, array.dtype), residuals)

    mandatory = (generation_name in ("sm86", "sm89") and width == 64 and not accurate
                 and hooks == "temperature")
    hooked = _gated_hooks(hooks, queries, width)
    with generation.assumed(generation_name):
        op, args = attention_mosaic._backward_call(query, key, key, spans, hooked, query, shapes,
                                                   accurate=accurate, scale=None,
                                                   natural=attention_mosaic.NATURAL)
        ba = op.bind(*args, interpret=False)
        has_config = op._has_config(ba, generation.gpu_target())
    if not has_config:
        assert not mandatory, (f"mandatory Mosaic backward cell derived no config: "
                               f"{generation_name} {width} {hooks}")
        least = _least_beyond(op, ba, generation_name)
        assert least is not None, (f"the Mosaic backward derives no config {width} wide on "
                                   f"{generation_name} ({hooks})")
        with generation.assumed(generation_name):
            beyond_found = compile_mosaic_kernels(
                [KernelCase(f"beyond-{hooks}", lambda: op.lowering(ba, least))], generation_name)
        # Every build's run (`runs`) past its block or spilling: one build that holds it would derive it.
        every = runs(beyond_found)
        assert every and all(run.get("shared", 0) > run["limit"] or run["name"] in spills([run])
                             for run in every), beyond_found
        return

    def backward(query, key, value, dout, residuals):
        grads = attention_mosaic.backward(query, key, value, spans, hooked, dout,
                                          residuals=residuals, accurate=accurate)
        return grads.query, grads.key, grads.value

    with generation.assumed(generation_name):
        found = compile_mosaic_kernels(
            [KernelCase(f"backward-{hooks}", lambda: (backward, (query, key, key, query, shapes)))],
            generation_name)

    def kernels(cert: dict) -> str:
        return ", ".join(f"{kernel} {registers} registers {frame} bytes"
                         f"{' serialized' if refused and not frame else ''}"
                         for kernel, (registers, frame, refused) in cert["kernels"].items())

    record = found[0]
    failed = mosaic_failures([record])
    offered = [cert for cert in record.get("certifications", ()) if cert["op"] == type(op).__name__]
    print(f"GATE backward {generation_name} {width} {'accurate' if accurate else 'fast'} {hooks}: "
          + ("claimed" if not failed else "declined " + "; ".join(f"{cert['config']}: {kernels(cert)}"
                                                                   for cert in offered)))
    if not failed:
        return
    if mandatory:
        assert not failed, "\n".join(failed)
    # Declined as every build's GPUs decline it, each build's run on its own judged evidence: each run that
    # fails exhausted its derivation, every config it offered refused, none taken ungated where another
    # build holds a config (row 10766).
    for run in failing_runs(record):
        refusals = [cert for cert in run.get("certifications", ()) if cert["op"] == type(op).__name__]
        assert run.get("exhausted"), "\n".join(failed)
        assert not run.get("uncertified") and not run.get("unjudged") and not run.get("rejected"), run
        assert refusals and all(any(refused for _, _, refused in cert["kernels"].values())
                                for cert in refusals), "\n".join(failed)


@COMPILES_ON_CPU
@pytest.mark.parametrize(("generation_name", "width", "accurate", "hooks"), BACKWARD_GATE,
                         ids=[f"{g}-{w}-{'acc' if a else 'fast'}-{h}" for g, w, a, h in BACKWARD_GATE])
def test_the_backward_compiles_spill_free_as_its_model_decides(generation_name, width, accurate, hooks):
    """The backward at its derived tiles of a causal call `width` wide in the form `accurate` names under
    `hooks`, lowered and compiled by ptxas for `generation_name` on this CPU (tests/kernel_compile.py):
    every launch within its shared memory, spilling nothing (`mosaic_failures`)."""
    _check_backward_case(generation_name, width, accurate, hooks)


@COMPILES_ON_CPU
@pytest.mark.parametrize("kept", [template.Kept.SPLIT, template.Kept.NONE], ids=["training", "inference"])
def test_the_4b_steps_forward_compiles_spill_free_on_tensor_memory_for_a_b200(kept):
    """Qwen3.5-4B's attention forward (16 query heads over 4, 256 wide, 12,288 causal tokens, two rows and
    one) at the config its derivation gives on a compile-only B200: every launch compiled by ptxas spilling
    nothing (`mosaic_failures`), where a derivation stepping through spilling chunk forwards landed on the
    Ampere family's."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    tokens, heads, kv_heads, width = 12288, 16, 4, 256
    spans = template.spans(tokens, tokens, 2, causal=True)
    query = jax.ShapeDtypeStruct((2, tokens, heads, width), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((2, tokens, kv_heads, width), jnp.bfloat16)

    def forward(query, key, value):
        return attention_mosaic.forward(query, key, value, spans, None, residuals=kept)

    with generation.assumed("sm100"), tuning.seen() as seen:
        found = compile_mosaic_kernels([KernelCase("4B forward", lambda: (forward, (query, key, key)))],
                                       "sm100")
        chosen = [entry.config for entry in seen
                  if isinstance(entry.op, attention_mosaic.MosaicForward)
                  and isinstance(entry.config, attention_mosaic.Tiles) and not entry.op.scaled]
        assert chosen
        one_spans = template.spans(tokens, tokens, 1, causal=True)
        one_q = jax.ShapeDtypeStruct((1, tokens, heads, width), jnp.bfloat16)
        one_k = jax.ShapeDtypeStruct((1, tokens, kv_heads, width), jnp.bfloat16)
        one_op, one_args = attention_mosaic._forward_call(one_q, one_k, one_k, one_spans, None, scale=None,
                                                          natural=attention_mosaic.NATURAL)
        one_ba = one_op.bind(*one_args, residuals=kept, interpret=False)
        assert one_op.takes(one_ba, chosen[-1], generation.gpu_target()), chosen[-1]
    failed = mosaic_failures(found)
    assert not failed, "\n".join(failed)


@COMPILES_ON_CPU
@pytest.mark.parametrize("width", [128, 256])
def test_the_walked_backward_of_the_4b_heads_compiles_spill_free_on_a_b200(width):
    """Qwen3.5-4B's heads (16 query heads over 4, 12,288 causal tokens) at widths 128 and 256 on a
    compile-only B200: the call has a backward whose launches tcgen05's walked placements take
    (`MosaicBackward.walked`, row 4839: the derivation's search of them by what fits, the one launch keys
    first or the two), and pinned there, its training step's every launch compiles by ptxas spilling nothing
    (`mosaic_failures`). Today's dQ on mma.sync held 340 registers at width 256, past a thread's 248, and the
    4B backward ran on Triton."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    from dew.nn.kernels import tuning

    tokens, heads, kv_heads = 12288, 16, 4
    spans = template.spans(tokens, tokens, 1, causal=True)
    query = jax.ShapeDtypeStruct((1, tokens, heads, width), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((1, tokens, kv_heads, width), jnp.bfloat16)

    def trained(query, key, value):
        return attention_mosaic.forward(query, key, value, spans, None, residuals=template.Kept.SPLIT)

    def step(query, key, value, dout):
        _, *residuals = trained(query, key, value)
        return attention_mosaic.backward(query, key, value, spans, None, dout, residuals=tuple(residuals))

    with generation.assumed("sm100"):
        _, *residuals = jax.eval_shape(trained, query, key, key)
        op, args = attention_mosaic._backward_call(query, key, key, spans, None, query, tuple(residuals),
                                                   scale=None, natural=attention_mosaic.NATURAL,
                                                   accurate=attention_mosaic.ACCURATE)
        config = op.walked(op.bind(*args, interpret=False), generation.gpu_target())
        assert config is not None
        with tuning.pinned({attention_mosaic.MosaicBackward: config}):
            found = compile_mosaic_kernels([KernelCase("4B step", lambda: (step, (query, key, key, query)))],
                                           "sm100")
    failed = mosaic_failures(found)
    assert not failed, "\n".join(failed)


@COMPILES_FOR_TPU
@pytest.mark.usefixtures("libtpu_shared")
@pytest.mark.parametrize("case_name", ["v5e-fwd", "v5e-step", "v5e-fwd-d64", "v5e-step-8192",
                                       "v6e-fwd-512", "v6e-step"])
def test_bf16_template_compiles_for_a_v5e(case_name):
    """Sub-32-bit TPU arrays whose head width divides the TPU lane unit (`column_unit`, 128 lanes) bitcast
    `[B, S, H, D]` to `[B, S, H * D]` (`head_flat`) with zero XLA transposes on both v5e and v6e; narrower
    widths fall back to `head_first`, fp32 lowers in place, and every case compiles cleanly through `libtpu`
    (rows 6993, 10152, 10683)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_tpu_kernels, failures

    query = jax.ShapeDtypeStruct((1, 256, 4, 128), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((1, 256, 2, 128), jnp.bfloat16)
    query_512 = jax.ShapeDtypeStruct((1, 512, 4, 128), jnp.bfloat16)
    key_512 = jax.ShapeDtypeStruct((1, 512, 2, 128), jnp.bfloat16)
    query_d64 = jax.ShapeDtypeStruct((1, 256, 4, 64), jnp.bfloat16)
    key_d64 = jax.ShapeDtypeStruct((1, 256, 2, 64), jnp.bfloat16)
    long_q = jax.ShapeDtypeStruct((1, 8192, 32, 128), jnp.bfloat16)
    long_k = jax.ShapeDtypeStruct((1, 8192, 8, 128), jnp.bfloat16)

    def fwd(q, k, v):
        with generation.chosen(attention_mainloop="mosaic"):
            return scaled_dot_product_attention(q, k, v, causal=True, implementation="template")

    def step(q, k, v, dout):
        with generation.chosen(attention_mainloop="mosaic"):
            out, pull = jax.vjp(fwd, q, k, v)
            return out, *pull(dout)

    if case_name == "v5e-fwd":
        tpu_family = attention_mosaic_program.bundle("v5e", jnp.bfloat16)
        assert tpu_family is not None
        assert attention_mosaic_program.head_flat(tpu_family, jnp.bfloat16, 128)
        assert attention_mosaic_program.head_flat(tpu_family, jnp.bfloat16, 256)
        assert not attention_mosaic_program.head_flat(tpu_family, jnp.bfloat16, 64)
        assert not attention_mosaic_program.head_flat(tpu_family, jnp.float32, 128)
        assert not attention_mosaic_program.head_first(tpu_family, jnp.bfloat16, 128)
        assert attention_mosaic_program.head_first(tpu_family, jnp.bfloat16, 64)
        assert not attention_mosaic_program.head_first(tpu_family, jnp.float32, 64)

    cases = {
        "v5e-fwd": ("v5e", KernelCase("v5e-bf16-fwd", lambda: (fwd, (query, key, key)))),
        "v5e-step": ("v5e", KernelCase("v5e-bf16-step", lambda: (step, (query, key, key, query)))),
        "v5e-fwd-d64": ("v5e", KernelCase("v5e-bf16-fwd-d64", lambda: (fwd, (query_d64, key_d64, key_d64)))),
        "v5e-step-8192": ("v5e", KernelCase("v5e-bf16-step-8192",
                                            lambda: (step, (long_q, long_k, long_k, long_q)))),
        "v6e-fwd-512": ("v6e", KernelCase("v6e-bf16-fwd-512", lambda: (fwd, (query_512, key_512, key_512)))),
        "v6e-step": ("v6e", KernelCase("v6e-bf16-step", lambda: (step, (query, key, key, query)))),
    }
    gen, case = cases[case_name]
    found = compile_tpu_kernels([case], gen)
    assert not failures(found), "\n".join(failures(found))


@COMPILES_ON_CPU
@pytest.mark.parametrize("backend, target", [("mosaic", "sm90"), ("triton", "sm80")],
                         ids=["mosaic sm90", "triton sm80"])
def test_an_output_hook_taking_erf_lowers(backend, target):
    """An output hook taking erf (a GELU gate, `o * Φ(o)`) lowers in the Mosaic forward for an H100, whose
    warpgroup layout inference had no rule for math.erf ('No layout inference rule defined for math.erf
    vector<64x64xf32>'), and in the Triton forward for an A100, Pallas Triton lowering it by libdevice's erf
    where it had no rule for lax.erf (row 12426; Dew's fork from post134)."""
    from dew.nn.kernels.templates import attention_triton

    forward = attention_mosaic.forward if backend == "mosaic" else attention_triton.forward
    shape = jax.ShapeDtypeStruct((1, 256, 2, 64), jnp.bfloat16)
    hooks = template.Hooks(output=Hook(lambda o: o * 0.5 * (1.0 + jax.lax.erf(o * 0.7071067811865476))))
    spans = template.spans(256, 256, 1, causal=True)
    lowered_for(lambda q, k, v: forward(q, k, v, spans, hooks), (shape,) * 3, target)


@lowers("sm90")
@pytest.mark.parametrize("hooks", ("none", *COMPILED_HOOKS))
def test_the_backward_under_every_score_hook_lowers_for_an_h100(hooks):
    """The backward under each distinct score hook (both default and accurate forms) lowers for an H100 on
    any host, as the GPU gate runs it: each hook parameter and the initial state read per tile by the dQ and
    dK/dV programs."""
    _hooked_backward_lowers(hooks, accurate=(False, True))


def _hooked_backward_lowers(hooks: str, *, accurate: bool | tuple[bool, ...] = False, pin=None) -> None:
    """The backward under the score hook `SCORE_HOOKS[hooks]`, through the route, lowered for an H100 on
    any host (its config `pin`'s where given), as the GPU gate runs it."""
    forms = accurate if isinstance(accurate, tuple) else (accurate,)
    case = CASES["causal-documents-window"]
    queries, keys = core_geometry(case)
    spans = template.spans(queries, keys, ROWS, **arguments(case))
    q = jax.ShapeDtypeStruct((ROWS, queries, 4, 128), jnp.bfloat16)
    kv = jax.ShapeDtypeStruct((ROWS, keys, 2, 128), jnp.bfloat16)
    rows_shape = jax.ShapeDtypeStruct((ROWS, 4, queries), jnp.float32)
    split = template.Split(jax.ShapeDtypeStruct((ROWS, 4, queries, 128), jnp.float32), rows_shape,
                           rows_shape, rows_shape)
    residuals = (rows_shape, rows_shape, jax.ShapeDtypeStruct((ROWS, 4, queries), jnp.int32), split)
    score_mod, kinds, draw_hooks = score_hooks(SCORE_HOOKS[hooks], queries, keys, 128)
    params, initial = draw_hooks(0)

    def backward_of(q, k, v, dout, residuals, params, initial):
        sides = tuple(Side(value, kind) for value, kind in zip(params, kinds, strict=True))
        hooked = template.Hooks(score=Hook(score_mod, sides), initial=initial)
        return tuple(attention_route.backward(q, k, v, spans, hooked, dout, residuals=residuals,
                                              accurate=form) for form in forms)

    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")
    pins = {} if pin is None else {attention_mosaic.MosaicBackward: pin}
    with generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh), tuning.pinned(pins):
        jax.jit(backward_of).trace(q, kv, kv, q, residuals, params, initial).lower(
            lowering_platforms=("cuda",))


@lowers("sm90")
@pytest.mark.parametrize("width", [64, 128])
@pytest.mark.parametrize("hooks", ("none", *FORWARD_HOOKS))
def test_the_training_forward_under_every_score_hook_lowers_for_an_h100(hooks, width):
    """The training forward that supplies each hooked backward's residuals lowers for an H100 at the GPU
    cells' head widths, in both folded and natural forms: a row-indexed hook's unit column of its query
    places found no layout beside the walk's split on mma.sync (row 5279)."""
    case = CASES["causal-documents-window"]
    queries, keys = core_geometry(case)
    spans = template.spans(queries, keys, ROWS, **arguments(case))
    q = jax.ShapeDtypeStruct((ROWS, queries, 4, width), jnp.bfloat16)
    kv = jax.ShapeDtypeStruct((ROWS, keys, 2, width), jnp.bfloat16)
    score_mod, kinds, draw_hooks = score_hooks(SCORE_HOOKS[hooks], queries, keys, width)
    params, initial = draw_hooks(0)

    def trained(q, k, v, params, initial):
        sides = tuple(Side(value, kind) for value, kind in zip(params, kinds, strict=True))
        hooked = template.Hooks(score=Hook(score_mod, sides), initial=initial)
        return tuple(attention_mosaic.forward(q, k, v, spans, hooked, natural=natural,
                                              residuals=template.Kept.SPLIT)
                     for natural in (False, True))

    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")
    with generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh):
        jax.jit(trained).trace(q, kv, kv, params, initial).lower(lowering_platforms=("cuda",))


@COMPILES_ON_CPU
@pytest.mark.parametrize("axis", [0, 1])
def test_a_hook_that_forms_a_unit_axis_compiles_for_an_h100(axis):
    """A score hook that forms a unit column (`q_pos[:, :1]`, `axis` 0) or a unit row (`k_pos[:1, :]`, 1,
    which Mosaic GPU selects by a reduction across warps, its scratch the launch's warpgroups reserve,
    ledger 1428), the training forward and the backward lowered and compiled by ptxas for an H100 on this
    CPU (tests/kernel_compile.py), within its shared memory (`failures`: no lowering error, no block past
    it). Its registers at the derived tiles are the template's register model's (ledger 1617), hooked or
    not."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, failures

    queries = 256
    spans = template.spans(queries, queries, 1, causal=True)
    def score_mod(s, q_pos, k_pos):
        return s + 0.01 * (q_pos[:, :1] if axis == 0 else k_pos[:1, :]).astype(s.dtype)

    hooks = template.Hooks(score=Hook(score_mod))
    query = jax.ShapeDtypeStruct((1, queries, 4, 128), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((1, queries, 2, 128), jnp.bfloat16)

    def trained(query, key, value):
        return attention_mosaic.forward(query, key, value, spans, hooks, residuals=template.Kept.SPLIT)

    def backward(query, key, value, dout):
        residuals = trained(query, key, value)[1:]
        grads = attention_mosaic.backward(query, key, value, spans, hooks, dout, residuals=residuals)
        return grads.query, grads.key, grads.value

    found = compile_mosaic_kernels([KernelCase("step", lambda: (backward, (query, key, key, query)))],
                                   "sm90")
    assert not failures(found), "\n".join(failures(found))


@COMPILES_ON_CPU
@pytest.mark.parametrize("generation_name", ["sm90", "sm80"])
def test_an_int8_cache_decode_at_width_256_derives_and_compiles_spill_free(generation_name):
    """Row 5449: an int8 KV-cache decode at width 256 derives a legal config and compiles spill-free once
    `Family.converted` converts at most `CONVERT_COLUMNS` (128) columns at a time."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    from dew.nn.kernels.templates import attention_decode

    rows, keys, heads, kv_heads, width = 1, 512, 8, 2, 256
    spans = template.spans(1, keys, rows)
    query = jax.ShapeDtypeStruct((rows, 1, heads, width), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((rows, keys, kv_heads, width), jnp.int8)
    scales = (jax.ShapeDtypeStruct((rows, keys, kv_heads), jnp.float32),
              jax.ShapeDtypeStruct((rows, keys, kv_heads), jnp.float32))

    def decoded(query, key, value, k_scale, v_scale):
        return attention_decode.attend(query, key, value, spans, scales=(k_scale, v_scale))

    with generation.assumed(generation_name):
        found = compile_mosaic_kernels(
            [KernelCase("int8-w256-decode", lambda: (decoded, (query, key, key, *scales)))],
            generation_name)
    assert not mosaic_failures(found), "\n".join(mosaic_failures(found))


@COMPILES_ON_CPU
@pytest.mark.parametrize("stored", [jnp.float8_e4m3fn, jnp.float8_e5m2], ids=["e4m3fn", "e5m2"])
def test_an_fp8_cache_decode_on_sm80_derives_and_compiles_spill_free(stored):
    """Row 8549: an FP8 KV-cache decode on sm80 decodes via `bits.decoded` integer arithmetic (no sm_89
    `cvt.e4m3x2`/`e5m2x2` instruction) and compiles spill-free with ptxas."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    from dew.nn.kernels.templates import attention_decode

    rows, keys, heads, kv_heads, width = 1, 512, 8, 2, 128
    spans = template.spans(1, keys, rows)
    query = jax.ShapeDtypeStruct((rows, 1, heads, width), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((rows, keys, kv_heads, width), stored)
    scales = (jax.ShapeDtypeStruct((rows, keys, kv_heads), jnp.float32),
              jax.ShapeDtypeStruct((rows, keys, kv_heads), jnp.float32))

    def decoded(query, key, value, k_scale, v_scale):
        return attention_decode.attend(query, key, value, spans, scales=(k_scale, v_scale))

    with generation.assumed("sm80"):
        found = compile_mosaic_kernels(
            [KernelCase("fp8-sm80-decode", lambda: (decoded, (query, key, key, *scales)))], "sm80")
    assert not mosaic_failures(found), "\n".join(mosaic_failures(found))


@COMPILES_ON_CPU
def test_an_a100_d128_and_d256_forward_use_whole_row_warps_and_high_residency():
    """An A100's 64x64 forward at width 128 keeps four warps along rows (no relay or cross-warp softmax)
    and omits unused vector staging (`CpAsync.stages_vectors`), fitting two resident programs per SM
    spill-free (compiled in `FORWARD_GATE`); width 256 at columns=128 caps its natural rewalk at columns=128
    and compiles spill-free (rows 5272, 5273)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    with generation.assumed("sm80"):
        target = generation.gpu_target()
        spans = template.spans(512, 512, 1, causal=True)
        q128 = jax.ShapeDtypeStruct((1, 512, 4, 128), jnp.bfloat16)
        k128 = jax.ShapeDtypeStruct((1, 512, 2, 128), jnp.bfloat16)
        op128, args128 = attention_mosaic._forward_call(q128, k128, k128, spans, None, scale=None,
                                                        natural=attention_mosaic.NATURAL)
        ba128 = op128.bind(*args128, residuals=template.Kept.NONE, interpret=False)
        cfg128 = op128._launchable(ba128, attention_mosaic.Tiles(64, 64, 2, 1, family="mma.sync"), target)
        assert cfg128 is not None
        assert attention_mosaic_program.bundle_of(cfg128, jnp.bfloat16).rows_whole
        assert op128.resident(ba128, cfg128, target) >= 2

        q256 = jax.ShapeDtypeStruct((1, 512, 4, 256), jnp.bfloat16)
        k256 = jax.ShapeDtypeStruct((1, 512, 2, 256), jnp.bfloat16)
        op256, args256 = attention_mosaic._forward_call(q256, k256, k256, spans, None, scale=None,
                                                        natural=attention_mosaic.NATURAL)
        ba256 = op256.bind(*args256, residuals=template.Kept.NONE, interpret=False)
        cfg256 = op256._launchable(
            ba256, attention_mosaic.Tiles(64, 64, 2, 1, family="mma.sync", columns=128), target)
        assert cfg256 is not None

        found = compile_mosaic_kernels([
            KernelCase("sm80-d256-64x64-c128", lambda: op256.lowering(ba256, cfg256)),
        ], "sm80")
        assert not mosaic_failures(found), "\n".join(mosaic_failures(found))


@COMPILES_ON_CPU
@pytest.mark.parametrize("gen", ["sm90", "sm80"])
@pytest.mark.parametrize(("label", "residuals"),
                         [("infer", template.Kept.NONE), ("train", template.Kept.OUTPUT)],
                         ids=["infer", "train"])
def test_sm90_d256_forward_fits_single_launch_without_spills(gen, label, residuals):
    """Rows 5272, 11965, 11990: narrow 32-col TMA epilogue staging lets d256 bf16 causal forward
    (inference and training) compile at its derived tiles with 0 spills, and an H100's inference forward at
    whole-width `columns=None` (including 2-consumer FA3 ping-pong) with 1 primary launch, physical scope
    verified from typed emitted/certification records. An H100's training forward (its output kept) compiles
    spill-free as derived without certification fallback (row 15609)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import Report, compile_mosaic_kernels, mosaic_failures

    from dew.nn.kernels.lowered import kernel_calls

    spans = template.spans(4096, 4096, 1, causal=True)
    q = jax.ShapeDtypeStruct((4, 4096, 8, 256), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((4, 4096, 2, 256), jnp.bfloat16)
    with generation.assumed(gen):
        target = generation.gpu_target()
        op, args = attention_mosaic._forward_call(q, k, k, spans, None, scale=None,
                                                  natural=attention_mosaic.NATURAL)
        ba = op.bind(*args, residuals=residuals, interpret=False)
        whole_cfg: attention_mosaic.Tiles | None = None
        if gen == "sm90" and residuals is template.Kept.NONE:
            derived = op.derived(ba, target)
            assert derived is not None and op.takes(ba, derived, target), (gen, derived)
            whole_cfg = op.completed(ba, dataclasses.replace(
                derived, consumers=2, columns=None, relaunch_k=None, relaunch_consumers=None,
                relaunch_columns=None, relaunch_family=None, relaunch_q=None))
            assert op.takes(ba, whole_cfg, target), (gen, whole_cfg)

        def forward(query, key, value):
            if whole_cfg is not None:
                with tuning.pinned({attention_mosaic.MosaicForward: whole_cfg}):
                    return attention_mosaic.forward(query, key, value, spans, None, residuals=residuals)
            return attention_mosaic.forward(query, key, value, spans, None, residuals=residuals)

        with tuning.seen() as seen:
            found = compile_mosaic_kernels([KernelCase(f"{gen}-d256-{label}", lambda: (forward, (q, k, k)))],
                                           gen)
        assert not mosaic_failures(found), "\n".join(mosaic_failures(found))
        if whole_cfg is None:
            chosen = [entry.config for entry in seen
                      if isinstance(entry.op, attention_mosaic.MosaicForward)
                      and isinstance(entry.config, attention_mosaic.Tiles) and not entry.op.scaled]
            assert chosen, seen
            cfg = chosen[-1]
            assert op.legal(ba, cfg, target) and op.takes(ba, cfg, target), (gen, cfg)
            if gen == "sm90" and residuals is template.Kept.OUTPUT:
                # Compiles spill-free as derived without certification fallback (no MosaicForward refusal).
                for run in runs(found):
                    certs = [cert for cert in run.get("certifications", ())
                             if cert["op"] == "MosaicForward"]
                    assert all(not refused for cert in certs
                               for _, _, refused in cert["kernels"].values()), certs
        else:
            cfg = whole_cfg
            lowered = lowered_for(forward, (q, k, k), gen)
            primary_calls = [call for call in kernel_calls(lowered, unrun=True)
                             if call.kind == "mosaic_gpu" and call.name == "attention_forward"]
            assert len(primary_calls) == 1, primary_calls
            assert q.shape in primary_calls[0].operands and k.shape in primary_calls[0].operands, (
                primary_calls[0].operands)
        primary_name = ("attention_forward" if whole_cfg is not None or cfg.columns is None
                        else f"attention_forward_columns{cfg.columns}")
        for record in found:
            reports = [Report(**{k_name: v for k_name, v in item.items()
                                 if k_name in {f.name for f in dataclasses.fields(Report)}})
                       for item in record.get("kernels", ())]
            assert reports and all(r.spilled == 0 and r.registers is not None and r.registers <= 255
                                   for r in reports), record
            primary = [r for r in reports if r.kernel == primary_name]
            assert len(primary) == 1, (primary_name, reports)
            main = primary[0]
            assert main.failure(record["limit"], record["tmem_limit"]) is None, main
            assert main.shared is not None and 0 < main.shared <= record["limit"], main
            if isinstance(whole_cfg, attention_mosaic.Tiles):
                assert main.threads == (whole_cfg.consumers + 1) * 128, main


def test_sm90_forward_deepens_pipeline_stages_without_losing_residency_and_compiles_spill_free():
    """Row 5272: compute-bound multi-consumer sm90 forward deepens its TMA ring to `consumers + 1` stages
    when SMEM holds it without reducing SM residency at d64, d128 and d256 (`FORWARD_GATE` compiles each
    spill-free)."""
    with generation.assumed("sm90"):
        target = generation.gpu_target()
        spans = template.spans(4096, 4096, 1, causal=True)
        for label, heads, kv_heads, width in (("sm90-mha-d64", 16, 16, 64),
                                              ("sm90-qwen-d128", 32, 8, 128),
                                              ("sm90-qwen-d256", 8, 2, 256)):
            q = jax.ShapeDtypeStruct((2, 4096, heads, width), jnp.bfloat16)
            k = jax.ShapeDtypeStruct((2, 4096, kv_heads, width), jnp.bfloat16)
            op, args = attention_mosaic._forward_call(q, k, k, spans, None, scale=None,
                                                      natural=attention_mosaic.NATURAL)
            ba = op.bind(*args, residuals=template.Kept.NONE, interpret=False)
            cfg = op.derived(ba, target)
            assert cfg is not None and op.takes(ba, cfg, target), (label, cfg)
            # Row 12074: check explicit shallow/deepened schedule legality and residency without pinning
            # the unpinned planner's stage count.
            shallow = dataclasses.replace(cfg, stages=2)
            assert op.takes(ba, shallow, target), (label, shallow)
            deep = op._deepened(ba, shallow, target)
            assert op.takes(ba, deep, target), (label, deep)
            assert op.resident(ba, deep, target) == op.resident(ba, shallow, target), (label, shallow, deep)
            next_stage = dataclasses.replace(shallow, stages=3)
            if op.takes(ba, next_stage, target) and (
                    op.resident(ba, next_stage, target) == op.resident(ba, shallow, target)):
                assert deep.stages >= next_stage.stages, (label, shallow, deep)


def _fast_backward_compile_case(name: str, q, k, spans, shapes, config=None):
    """Build a `KernelCase` for fast-form Mosaic backward compilation, at `config` where given (pinned), else
    the derived one."""
    from fla_gdn_support import KernelCase

    def backward(query, key, value, dout, residuals):
        with tuning.pinned({attention_mosaic.MosaicBackward: config} if config is not None else {}):
            grads = attention_mosaic.backward(query, key, value, spans, None, dout,
                                              residuals=residuals, accurate=False)
        return grads.query, grads.key, grads.value

    return KernelCase(name, lambda: (backward, (q, k, k, q, shapes)))


@COMPILES_ON_CPU
@pytest.mark.parametrize("gen", ["sm90", "sm80"])
def test_d128_fused_backward_deepens_its_ring_without_losing_residency(gen):
    """Row 5272: qwen3-8b d128 fused backward deepens its ring past 2 stages whenever SMEM holds a 3rd
    stage without losing SM residency (always true on sm90; on sm80 64 x 32 c2 keeps its coalesced fp32 add
    staging at 2 stages), and compiles spill-free."""
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    with generation.assumed(gen):
        target = generation.gpu_target()
        spans = template.spans(4096, 4096, 1, causal=True)
        q = jax.ShapeDtypeStruct((2, 4096, 32, 128), jnp.bfloat16)
        k = jax.ShapeDtypeStruct((2, 4096, 8, 128), jnp.bfloat16)
        shapes = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype), _residuals(q.shape))
        op, args = attention_mosaic._backward_call(q, k, k, spans, None, q, residuals=shapes,
                                                   scale=None, natural=attention_mosaic.NATURAL,
                                                   accurate=False)
        ba = op.bind(*args, interpret=False)
        # The fused launch the derivation prices beside the two (`MosaicBackward.candidates`).
        cfg = next(config for config in op.candidates(ba, target) if config.fused)
        assert op.takes(ba, cfg, target), (gen, cfg)
        shallow = dataclasses.replace(cfg, stages=2)
        deep = op._deepened(ba, shallow, target)
        assert op.takes(ba, deep, target), (gen, deep)
        assert op.resident(ba, deep, target) == op.resident(ba, shallow, target)
        next_stage = dataclasses.replace(shallow, stages=3)
        if gen == "sm90" or (op.takes(ba, next_stage, target)
                             and op.resident(ba, next_stage, target) == op.resident(ba, shallow, target)):
            assert deep.stages >= next_stage.stages, (gen, shallow, deep, cfg)
        else:
            assert deep.stages == shallow.stages, (gen, shallow, deep, cfg)
        case = _fast_backward_compile_case(f"{gen}-fused-d128-3stage", q, k, spans, shapes, cfg)
        found = compile_mosaic_kernels([case], gen)
        assert not mosaic_failures(found), "\n".join(mosaic_failures(found))


@pytest.mark.parametrize("ambient", ["sm80", "sm90"])
def test_an_h100s_fast_backward_derives_the_same_under_any_gpu_in_effect(ambient):
    """An H100's fast backward of a plain bf16 causal call 64 wide (Llama 3.2 1B's heads, 32 over 8, 4,096
    tokens) derived for an explicit H100 target under another GPU in effect (an A100's, which raises no
    registers) is the one derived under the H100 itself, and legal there: its layout order reads the
    target's multiprocessor (`attention_mosaic.producer_raised`), not the ambient one's."""
    h100 = generation.gpu_target("sm90")
    spans = template.spans(4096, 4096, 1, causal=True)
    q = jax.ShapeDtypeStruct((1, 4096, 32, 64), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((1, 4096, 8, 64), jnp.bfloat16)
    shapes = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype), _residuals(q.shape))

    def derived():
        op, args = attention_mosaic._backward_call(q, k, k, spans, None, q, residuals=shapes, scale=None,
                                                   natural=attention_mosaic.NATURAL, accurate=False)
        ba = op.bind(*args, interpret=False)
        return op, ba, op.derived(ba, h100)

    # The ambient GPU's derivation first: a derivation the H100's own made first is read back.
    with generation.assumed(ambient):
        op, ba, config = derived()
    with generation.assumed("sm90"):
        _, _, own = derived()
    assert config is not None and config == own and op.legal(ba, config, h100), (config, own)


@COMPILES_ON_CPU
def test_a_long_decode_compiles_spill_free_at_two_and_three_stages_of_one_residency():
    """Row 5274: long-context decode (B8 K4096 d128) compiles spill-free at its plan's tiles pinned at 2 and
    3 stages, both legal at the same SM residency on sm90."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    from dew.nn.kernels.templates import attention_decode

    with generation.assumed("sm90"):
        target = generation.gpu_target()
        spans = template.spans(1, 4096, 8, causal=False)
        qd = jax.ShapeDtypeStruct((8, 1, 32, 128), jnp.bfloat16)
        kd = jax.ShapeDtypeStruct((8, 4096, 8, 128), jnp.bfloat16)
        work, rows, row_spans, whole = attention_decode.planned(
            jnp.zeros(qd.shape, qd.dtype), kd, kd, spans, template.Hooks())
        assert work is not None, work
        base = work["plain"].config
        cfg2 = dataclasses.replace(base, stages=2)
        cfg3 = dataclasses.replace(base, stages=3)
        op, args = attention_mosaic._forward_call(
            rows, kd, kd, row_spans, whole, scale=None, natural=False,
            out_dtype=jnp.float32 if work["plain"].slices > 1 else None, masked=True,
            splits=work["plain"].slices, subtracted=True)
        kept = template.Kept.OUTPUT if work["plain"].slices > 1 else template.Kept.NONE
        ba = op.bind(*args, residuals=kept, interpret=False)
        assert op.takes(ba, base, target) and op.takes(ba, cfg2, target) and op.takes(ba, cfg3, target)
        assert op.resident(ba, cfg3, target) == op.resident(ba, cfg2, target)
        def forward_pinned(cfg):
            def run(*operands):
                with tuning.pinned({attention_mosaic.MosaicForward: cfg}):
                    return op(*operands, residuals=kept, interpret=False)
            return run
        cases = [
            KernelCase("sm90-dec-b8-d128-2stage", lambda: (forward_pinned(cfg2), args)),
            KernelCase("sm90-dec-b8-d128-3stage", lambda: (forward_pinned(cfg3), args)),
        ]
        found = compile_mosaic_kernels(cases, "sm90")
        assert not mosaic_failures(found), "\n".join(mosaic_failures(found))


@COMPILES_ON_CPU
@pytest.mark.parametrize("gen", ["sm90", "sm100"])
def test_forward_registers_charges_prescale_only_when_non_unit(gen):
    """Rows 5272, 11789: `ForwardRegisters.at` prices the pre-walk prescale fragment only when
    `spec.prescale != 1.0`, and wide non-unit prescale forward compiles spill-free on sm90 and sm100."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    from dew.nn.kernels.templates import attention_mosaic_program as program

    with generation.assumed(gen):
        spans = template.spans(512, 512, 1, causal=True)
        q = jax.ShapeDtypeStruct((1, 512, 4, 256), jnp.bfloat16)
        k = jax.ShapeDtypeStruct((1, 512, 2, 256), jnp.bfloat16)
        op_folded, _ = attention_mosaic._forward_call(
            q, k, k, spans, None, scale=None, natural=False)
        op_scaled, _ = attention_mosaic._forward_call(
            q, k, k, spans, None, scale=None, natural=True)
        op_unit, _ = attention_mosaic._forward_call(
            q, k, k, spans, None, scale=1.0, natural=True)
        reg_folded = op_folded.registered(q, k, (), template.Kept.NONE)
        reg_scaled = op_scaled.registered(q, k, (), template.Kept.NONE)
        reg_unit = op_unit.registered(q, k, (), template.Kept.NONE)
        assert not reg_folded.prescaled and reg_folded.rewalk_prescaled
        assert reg_scaled.prescaled and not reg_unit.prescaled
        family = program.bundle(gen, jnp.bfloat16)
        wide_reg_folded = dataclasses.replace(reg_folded, width=576, value_width=128)
        wide_reg_scaled = dataclasses.replace(reg_scaled, width=576, value_width=128)
        wide_reg_unit = dataclasses.replace(reg_unit, width=576, value_width=128)
        tiles = program.Tiles(64, 64, 2, 1, family=family.name)
        if family.budgets_registers and program.query_swizzle(family) is None:
            scaled_regs = wide_reg_scaled.at(family, tiles, peaks=True)
            folded_regs = wide_reg_folded.at(family, tiles, peaks=True)
            unit_regs = wide_reg_unit.at(family, tiles, peaks=True)
            assert scaled_regs is not None and folded_regs is not None and unit_regs is not None
            assert scaled_regs > unit_regs and folded_regs == unit_regs
        def forward_scaled(query, key, value):
            return attention_mosaic.forward(query, key, value, spans, None, residuals=template.Kept.NONE,
                                            natural=True)
        found = compile_mosaic_kernels(
            [KernelCase(f"{gen}-prescaled-d256", lambda: (forward_scaled, (q, k, k)))], gen)
        assert not mosaic_failures(found), "\n".join(mosaic_failures(found))


def test_paged_forward_emitted_work_counts_table_bytes():
    """Row 11737: a public paged forward's emitted `Work.device_bytes` equals `stored` of Q/K/V/table and of
    the outputs it writes (row 14206)."""
    from dew.nn import programs
    from dew.nn.kernels.templates import attention_decode, cost, emission

    rows, keys, page, width = 32, 256, 16, 64
    q = jax.ShapeDtypeStruct((rows, 1, 32, width), jnp.bfloat16)
    pool = jax.ShapeDtypeStruct((8, rows * keys // page, page, width), jnp.bfloat16)
    table = jax.ShapeDtypeStruct((rows, keys // page), jnp.int32)
    spans = template.spans(1, keys, rows)
    with generation.assumed("sm90"):
        traced = jax.make_jaxpr(lambda q, k, v, t: attention_decode.attend(q, k, v, spans, table=t))(
            q, pool, pool, table).jaxpr
    eq, work = next((eq, w) for eq in programs.equations(traced)
                    if eq.primitive in programs.NATIVE_KERNELS and (w := emission.work_of(eq)) is not None)
    q_a, k_a, v_a = (var.aval for var in eq.invars[:3])
    t_a = next(var.aval for var in eq.invars[3:] if var.aval.dtype == jnp.int32 and var.aval.ndim == 2)
    assert work.device_bytes == cost.stored(q_a, k_a, v_a, t_a, *(var.aval for var in eq.outvars))


def test_step_live_tiles_tracks_hooks_dropout_accuracy_and_nested_subjaxprs():
    """`step_live_tiles` traces the emitted step at its spec (score hook, dropout, accurate form, dtype)
    and counts nested sub-jaxpr transients via `programs.live` (rows 11652, 11993, 11999)."""
    from dew.nn.kernels.templates import attention_algebra as algebra, attention_mosaic_scores
    from dew.nn.kernels.templates.attention_mosaic_scores import step_live_tiles

    causal_spec = algebra.Forward("causal", 128, ids=False, scale=1.0 / 8.0)

    def nested_hook(logits, _q, _k, bias):
        def branch(x):
            a = jnp.sin(x)
            b = jnp.cos(x)
            c = jnp.tanh(x + bias)
            return (a + b) * c + bias
        return jax.lax.cond(jnp.any(logits > 0), branch, lambda x: x + bias, logits)

    plain_fwd = len(step_live_tiles(64, 64, spec=causal_spec))
    hooked_fwd = len(step_live_tiles(64, 64, spec=causal_spec, score_mod=nested_hook,
                                     score_types=((template.Kind.TILE, "float32"),)))
    dropped_fwd = len(step_live_tiles(64, 64, spec=causal_spec, dropped=True))
    assert hooked_fwd > plain_fwd, (hooked_fwd, plain_fwd)
    assert dropped_fwd >= plain_fwd, (dropped_fwd, plain_fwd)

    plain_bwd = len(step_live_tiles(64, 64, spec=causal_spec, backward=True))
    acc_bwd = len(step_live_tiles(64, 64, spec=causal_spec, backward=True, accurate=True))
    hooked_bwd = len(step_live_tiles(64, 64, spec=causal_spec, backward=True, score_mod=nested_hook,
                                     score_types=((template.Kind.TILE, "float32"),)))
    assert hooked_bwd > plain_bwd, (hooked_bwd, plain_bwd)
    # The accurate form is its own step, whichever is traced first (its cache key apart): neither count
    # bounds the other, the TPU's fast cotangents holding their anchor's place beside them (`_scores`'
    # `at_anchor`, e8f6005cb04: 7 tiles, its accurate step's 6).
    attention_mosaic_scores._STEP_TILE_CACHE.clear()
    assert len(step_live_tiles(64, 64, spec=causal_spec, backward=True, accurate=True)) == acc_bwd
    assert len(step_live_tiles(64, 64, spec=causal_spec, backward=True)) == plain_bwd


@COMPILES_ON_CPU
@pytest.mark.usefixtures("without_deterministic_ops")
def test_sm90_d256_gqa_forward_and_shared_keys_backward_compile_spill_free():
    """sm90 d256 GQA (16:4) causal shared-keys cooperative backward derives and compiles without spills or
    wasted step-downs (`test_sm90_d256_forward_fits_single_launch_without_spills[sm90-train]` compiles the
    matching `Kept.OUTPUT` forward)."""
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    spans = template.spans(4096, 4096, 1, causal=True)
    q = jax.ShapeDtypeStruct((2, 4096, 16, 256), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((2, 4096, 4, 256), jnp.bfloat16)
    res = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype), _residuals(q.shape))

    found = compile_mosaic_kernels([_fast_backward_compile_case("sm90-d256-gqa-bwd", q, k, spans, res)],
                                   "sm90")
    assert not mosaic_failures(found), "\n".join(mosaic_failures(found))


PAIRED = attention_mosaic.BackwardTiles(64, 64, 2, 2, fused=True, family="mma.sync")
"""An A100's fast backward in one launch on two consumers sharing one cp.async pipeline (`mosaic_sm80`'s
`shared_consumers`), each its own 64 keys of a 128-key block, a query tile's dQ summed between them before
its one add (`attention_mosaic_fused.dq_summed`)."""


@lowers("sm120")
@pytest.mark.parametrize("call", ["full", "causal"])
def test_a_g4s_fused_backward_over_padded_tiles_lowers(call, without_deterministic_ops):
    """A G4's (sm120) training step over 333 queries and keys (12 heads 64 wide, bf16), its backward the fused
    one-warpgroup launch (`BackwardTiles` pinned, 64 x 64 on mma.sync's fed rings): a full call's padded
    edge tiles take their mask by its walk's segments (`_Program.whole_run`), as a causal call's do, where
    their mask chosen at run time left Mosaic GPU's layout inference no layout ("Failed to infer a possible
    set of layouts", row 14034: simple-mmdit-b's step on one device)."""
    shape = jax.ShapeDtypeStruct((1, 333, 12, 64), jnp.bfloat16)
    tiles = attention_mosaic.BackwardTiles(block_q=64, block_k=64, stages=3, consumers=1, fused=True,
                                           family="mma.sync.fed", columns=1)

    def step(q, k, v):
        def loss(q, k, v):
            out = scaled_dot_product_attention(q, k, v, causal=call == "causal", implementation="template")
            return jnp.sum(out.astype(jnp.float32))
        return jax.grad(loss, argnums=(0, 1, 2))(q, k, v)

    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm120")
    with (generation.assumed("sm120"), jax.sharding.use_abstract_mesh(mesh),
          tuning.pinned({attention_mosaic.MosaicBackward: tiles}), tuning.seen() as found):
        jax.jit(step).trace(shape, shape, shape).lower(lowering_platforms=("cuda",))
    # The fused launch the pin names traced, the one-warpgroup walk row 14034's step took.
    taken = [entry.config for entry in found if isinstance(entry.op, attention_mosaic.MosaicBackward)]
    assert taken == [tiles], taken


def _training_attention(spans) -> Callable:
    """A training step's attention over `spans`, `(query, key, value, dout) -> (dQ, dK, dV)`: the forward
    keeping its split sums, then the fast backward from them, each launch at its derivation's config or a
    pin's, which a compile witness compiles."""
    def step(query, key, value, dout):
        _, *residuals = attention_mosaic.forward(query, key, value, spans, None,
                                                 residuals=template.Kept.SPLIT)
        return attention_mosaic.backward(query, key, value, spans, None, dout, residuals=tuple(residuals),
                                         accurate=False)

    return step


@COMPILES_ON_CPU
def test_a_training_forward_at_64_by_128_sums_its_weights_spill_free_on_an_h100():
    """The split training forward at width 128 on an H100 (2 rows of 2,048 tokens, 32 query heads over 8,
    causal) pinned to 64 x 128, two stages, two consumers, compiled by ptxas for a compile-only H100: every
    launch spilling nothing on every build the gate judges, because `attention_algebra.anchored_step` sums
    weights and their narrowed copies before issuing products so they do not stay live across the matmuls."""
    tokens, width = 2048, 128
    spans = template.spans(tokens, tokens, 1, causal=True)
    query = jax.ShapeDtypeStruct((2, tokens, 32, width), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((2, tokens, 8, width), jnp.bfloat16)

    def forward(query, key, value):
        return attention_mosaic.forward(query, key, value, spans, None, residuals=template.Kept.SPLIT)

    with generation.assumed("sm90"), _pinned(forward=attention_mosaic.Tiles(64, 128, 2, 2, family="wgmma")):
        found = compile_mosaic_kernels([KernelCase("forward", lambda: (forward, (query, key, key)))], "sm90")
    failed = mosaic_failures(found)
    assert not failed, "\n".join(failed)


@COMPILES_ON_CPU
def test_a_wide_fp32_output_training_forward_derives_whole_width_spill_free_on_an_h100():
    """The differentiated public output-hook route (`attention_route.attend(..., Hooks(output=...))`)
    selects `Kept.SPLIT` whenever its output widens to float32 (`attention_route._planned`), exercising the
    anchored split-sum staging path (`attention_mosaic_forward._forward_allocations`). On an H100 at width
    256, chunking that fp32 split-sum stage (`Family.stores_chunks`) keeps shared memory within budget so the
    training forward derives a single whole-width two-consumer launch (`attention_training`) and compiles
    spill-free across every judged build."""
    tokens, width = 4096, 256
    spans = template.spans(tokens, tokens, 1, causal=True)
    query = jax.ShapeDtypeStruct((1, tokens, 16, width), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((1, tokens, 4, width), jnp.bfloat16)

    def forward(query, key, value):
        return jax.vjp(
            lambda q, k, v: attention_route.attend(q, k, v, spans, template.Hooks(output=Hook(jnp.tanh))),
            query, key, value)[0]

    with generation.assumed("sm90"), tuning.seen() as seen:
        found = compile_mosaic_kernels([KernelCase("training", lambda: (forward, (query, key, key)))], "sm90")
    failed = mosaic_failures(found)
    assert not failed, "\n".join(failed)
    chosen = [(entry.op.out_dtype, entry.config) for entry in seen
              if isinstance(entry.op, attention_mosaic.MosaicForward)
              and isinstance(entry.config, attention_mosaic.Tiles) and not entry.op.scaled]
    assert chosen and all(
        out_dtype == "float32" and cfg.columns is None and cfg.consumers == 2
        for out_dtype, cfg in chosen), chosen
    for run in runs(found):
        carried = [binary["kernel"] for binary in run.get("binaries", ())]
        assert "attention_peaks" in carried and "attention_training" in carried, (run["build"], carried)


@COMPILES_ON_CPU
def test_a_packed_d256_backward_derives_its_one_shared_keys_launch_spill_free_on_an_h100():
    """Qwen3.5-4B's training attention backward on an H100 (row 12844): width 256, 16 query heads over 4,
    causal, its 4096 tokens packed as four documents (segment ids), derived and compiled by ptxas for a
    compile-only H100: its one launch of shared keys (`attention_dkv_shared`), spilling nothing, where its
    documents' bounds and ids, read ahead of S's product beside its register operand, spilled 68 bytes at
    255 and it stepped down to a launch of dQ and one of dK and dV, each in two column halves."""
    import numpy as np

    tokens, width = 4096, 256
    ids = np.repeat(np.arange(1, 5, dtype=np.int32), tokens // 4)[None]
    spans = template.spans(tokens, tokens, 1, causal=True, segment_ids=jnp.asarray(ids))
    query = jax.ShapeDtypeStruct((1, tokens, 16, width), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((1, tokens, 4, width), jnp.bfloat16)

    step = _training_attention(spans)
    with generation.assumed("sm90"):
        found = compile_mosaic_kernels([KernelCase("backward", lambda: (step, (query, key, key, query)))],
                                       "sm90")
    failed = mosaic_failures(found)
    assert not failed, "\n".join(failed)
    # On each build the gate judges (`runs`): its one shared-keys launch, not a split backward.
    for run in runs(found):
        carried = [binary["kernel"] for binary in run.get("binaries", ())]
        assert "attention_dkv_shared" in carried, (run["build"], carried)


@COMPILES_ON_CPU
def test_sm90_shared_keys_backward_rings_dq_buffers_with_shallow_douts():
    """On an H100 (`Wgmma`, `stages >= 2`) with chunked fp32 dQ adds, `attention_dkv_shared` allocates a
    single-slot `douts` stream beside the multi-stage `queries` stream so its freed shared memory holds a
    3-buffer `out_smem` ring (`(2, 3, 64, 32)`) and compiles spill-free across every judged build
    (row 15735)."""
    from dew.nn import programs

    tokens, width = 1024, 256
    spans = template.spans(tokens, tokens, 1, causal=True)
    query = jax.ShapeDtypeStruct((1, tokens, 16, width), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((1, tokens, 4, width), jnp.bfloat16)
    shapes = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype), _residuals(query.shape))

    def backward(query, key, value, dout, residuals):
        grads = attention_mosaic.backward(query, key, value, spans, None, dout, residuals=residuals,
                                          accurate=False)
        return grads.query, grads.key, grads.value

    with generation.assumed("sm90"):
        traced = jax.make_jaxpr(backward)(query, key, key, query, shapes).jaxpr
        found = compile_mosaic_kernels(
            [KernelCase("sm90-d256-coop", lambda: (backward, (query, key, key, query, shapes)))], "sm90")
    failed = mosaic_failures(found)
    assert not failed, "\n".join(failed)
    for run in runs(found):
        carried = [binary["kernel"] for binary in run.get("binaries", ())]
        assert "attention_dkv_shared" in carried, (run["build"], carried)
    smem_shapes = {
        (tuple(inner.shape), inner.dtype)
        for eq in programs.equations(traced)
        if eq.primitive.name == "run_scoped"
        for var in eq.params["jaxpr"].invars[len(eq.invars):]
        if (inner := getattr(var.aval, "inner_aval", None)) is not None and hasattr(inner, "shape")
    }
    assert ((2, 3, 64, 32), jnp.dtype(jnp.float32)) in smem_shapes, smem_shapes
    assert ((1, 64, 256), jnp.dtype(jnp.bfloat16)) in smem_shapes, smem_shapes
    assert ((2, 64, 256), jnp.dtype(jnp.bfloat16)) in smem_shapes, smem_shapes


@COMPILES_ON_CPU
def test_a_causal_d256_shared_keys_backward_compiles_spill_free_at_64x64_on_an_a100():
    """A 256-wide causal bf16 shared-keys backward at 64x64 s1 on an A100 compiles spill-free across every
    judged build: running consumers in one shared walk without `per_role` duplication keeps each
    cross-consumer barrier at one site instead of duplicating whole and masked copies per role (row 15721)."""
    tokens, width = 1024, 256
    spans = template.spans(tokens, tokens, 1, causal=True)
    query = jax.ShapeDtypeStruct((1, tokens, 16, width), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((1, tokens, 4, width), jnp.bfloat16)
    shapes = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype), _residuals(query.shape))
    config = attention_mosaic.BackwardTiles(64, 64, 1, 2, fused=True, shared_keys=True, family="mma.sync")

    def backward(query, key, value, dout, residuals):
        with _pinned(backward=config):
            grads = attention_mosaic.backward(query, key, value, spans, None, dout, residuals=residuals,
                                              accurate=False)
        return grads.query, grads.key, grads.value

    with generation.assumed("sm80"):
        found = compile_mosaic_kernels(
            [KernelCase("causal-64x64s1", lambda: (backward, (query, key, key, query, shapes)))], "sm80")
    failed = mosaic_failures(found)
    assert not failed, "\n".join(failed)
    for run in runs(found):
        carried = [binary["kernel"] for binary in run.get("binaries", ())]
        assert "attention_dkv_shared" in carried, (run["build"], carried)


@COMPILES_ON_CPU
def test_a_wide_fp32_output_forward_derives_whole_width_spill_free_on_an_h100():
    """A direct 256-wide bf16 `attention_mosaic.forward` writing float32 output with `Kept.OUTPUT` residuals
    derives a single whole-width two-consumer launch on an H100 and compiles spill-free across every judged
    build: chunking its fp32 output stage to one TMA swizzle width (`Family.stores_chunks`) keeps shared
    memory within budget instead of dropping to one consumer or splitting across column launches."""
    tokens, width = 4096, 256
    spans = template.spans(tokens, tokens, 1, causal=True)
    query = jax.ShapeDtypeStruct((1, tokens, 16, width), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((1, tokens, 4, width), jnp.bfloat16)

    def forward(query, key, value):
        return attention_mosaic.forward(query, key, value, spans, None, out_dtype=jnp.float32,
                                        residuals=template.Kept.OUTPUT)

    with generation.assumed("sm90"), tuning.seen() as seen:
        found = compile_mosaic_kernels([KernelCase("forward", lambda: (forward, (query, key, key)))], "sm90")
    failed = mosaic_failures(found)
    assert not failed, "\n".join(failed)
    chosen = [entry.config for entry in seen
              if isinstance(entry.op, attention_mosaic.MosaicForward)
              and isinstance(entry.config, attention_mosaic.Tiles) and not entry.op.scaled]
    assert chosen and all(cfg.columns is None and cfg.consumers == 2 for cfg in chosen), chosen
    for run in runs(found):
        carried = [binary["kernel"] for binary in run.get("binaries", ())]
        assert "attention_forward" in carried, (run["build"], carried)


@COMPILES_ON_CPU
def test_a_wide_output_hooked_training_forward_derives_whole_width_spill_free_on_an_h100():
    """A differentiated public `attention_route.attend` call with a 256-wide bf16 output hook sets a float32
    `out_dtype`, selects anchored `Kept.SPLIT` residuals (`attention_training`), and derives a single
    whole-width two-consumer launch on an H100 that compiles spill-free across every judged build: chunking
    the fp32 split-sum output stage via `Family.stores_chunks` prevents dropping to one consumer or column
    splitting."""
    from dew.nn.kernels.templates import attention_route
    from dew.nn.mixers.attention import _gate_of

    tokens, width = 4096, 256
    spans = template.spans(tokens, tokens, 1, causal=True)
    query = jax.ShapeDtypeStruct((1, tokens, 16, width), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((1, tokens, 4, width), jnp.bfloat16)
    gate_fn = _gate_of("sigmoid")

    def forward(query, key, value, gate):
        def attended(q, k, v, g):
            hooks = template.Hooks(output=Hook(gate_fn, (Side(g, template.Kind.OUTPUT),)))
            return attention_route.attend(q, k, v, spans, hooks)

        out, pullback = jax.vjp(attended, query, key, value, gate)
        return out, jax.tree.leaves(pullback)

    with generation.assumed("sm90"), tuning.seen() as seen:
        found = compile_mosaic_kernels(
            [KernelCase("split-forward", lambda: (forward, (query, key, key, query)))], "sm90")
    failed = mosaic_failures(found)
    assert not failed, "\n".join(failed)
    chosen = [entry.config for entry in seen
              if isinstance(entry.op, attention_mosaic.MosaicForward)
              and isinstance(entry.config, attention_mosaic.Tiles) and not entry.op.scaled]
    assert chosen and all(cfg.columns is None and cfg.consumers == 2 for cfg in chosen), chosen
    for run in runs(found):
        carried = [binary["kernel"] for binary in run.get("binaries", ())]
        assert "attention_training" in carried, (run["build"], carried)


@COMPILES_ON_CPU
@pytest.mark.usefixtures("without_deterministic_ops")
def test_a_wide_or_hooked_forward_uses_the_rare_epilogue_spill_free_on_an_h100():
    """Chunked (`write_chunks`, 256-wide) and output-hooked register epilogues take `rarely_settled`'s
    row-reciprocal multiply on the common path instead of element-wise divisions (so 64 x 256 emits one
    reciprocal per row rather than 16,384 divisions), and both plain and sigmoid-gated 256-wide H100 forwards
    compile spill-free across every judged build."""
    from dew.nn import programs
    from dew.nn.kernels.templates import emission
    from dew.nn.mixers.attention import _gate_of

    q_small = jax.ShapeDtypeStruct((1, 64, 1, 256), jnp.bfloat16)
    spans_small = template.spans(64, 64, 1)

    def scale_hook(out, scale):
        return out * scale

    with generation.assumed("sm90"):
        for label, hooked in (("plain", False), ("hooked", True)):
            def call(q, k, v, side=None, *, hooked=hooked):
                hooks = (template.Hooks(output=Hook(scale_hook, (Side(side, template.Kind.OUTPUT),)))
                         if hooked else None)
                return attention_mosaic.forward(q, k, v, spans_small, hooks)

            args = (q_small, q_small, q_small, q_small) if hooked else (q_small, q_small, q_small)
            traced = jax.make_jaxpr(call)(*args).jaxpr
            work = next(w for eq in programs.equations(traced)
                        if eq.primitive in programs.NATIVE_KERNELS
                        and (w := emission.work_of(eq)) is not None)
            # 64x64 softmax exp2 (~4,096) + 64 row reciprocals << 64*256 (16,384) per-element divisions.
            assert work.exponentials < 64 * 256, (label, work.exponentials)

    spans = template.spans(4096, 4096, 1, causal=True)
    q = jax.ShapeDtypeStruct((1, 4096, 16, 256), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((1, 4096, 4, 256), jnp.bfloat16)

    def gated_fwd(query, key, value, gate):
        hook = Hook(_gate_of("sigmoid"), (Side(gate, template.Kind.OUTPUT),))
        return attention_mosaic.forward(query, key, value, spans, template.Hooks(output=hook))

    found = compile_mosaic_kernels([
        KernelCase("sm90-d256-gated-rare", lambda: (gated_fwd, (q, k, k, q))),
    ], "sm90")
    assert not mosaic_failures(found), "\n".join(mosaic_failures(found))
