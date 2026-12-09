"""The attention template's Mosaic GPU mainloop compiled at the tiles its models decide
(dew.nn.kernels.templates.attention_mosaic): each launch, forward, backward and decode step, compiled by XLA's
CUDA backend for a compile-only A100 and H100 on the CPU (tests/kernel_compile.py), within its block and
spill-free; an A100's launches counting the shared memory their lowering asks for; and the launches lowered
for an H100 and a v5e: each stating its outputs' dimensions, a hook's approximated operations exact, every
score hook's lowering. The mainloop's values are tests/test_attention_mosaic.py's."""


import dataclasses
import functools
from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tokamax
from fla_gdn_support import KernelCase
from generation_support import COMPILES_FOR_TPU, COMPILES_ON_CPU, lowers
from jax.core import ShapedArray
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
its every kernel is the sinks' (the same module hash at each gate cell)."""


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


def _decode_gate_batches() -> list[tuple[str, str, tuple[tuple[int, str, str], ...]]]:
    """Group `DECODE_GATE` into balanced per-`(generation, stored)` compile batches of at most 4 cases."""
    grouped: dict[tuple[str, str], list[tuple[int, str, str]]] = {}
    for generation_name, width, stored, call in DECODE_GATE:
        grouped.setdefault((generation_name, stored), []).append((width, stored, call))
    batches: list[tuple[str, str, tuple[tuple[int, str, str], ...]]] = []
    for (generation_name, stored), cells in grouped.items():
        if len(cells) <= 4:
            batches.append((generation_name, f"{generation_name}-{stored}", tuple(cells)))
        else:
            mid = len(cells) // 2
            batches.append((generation_name, f"{generation_name}-{stored}-a", tuple(cells[:mid])))
            batches.append((generation_name, f"{generation_name}-{stored}-b", tuple(cells[mid:])))
    return batches


DECODE_GATE_BATCHES = _decode_gate_batches()


@COMPILES_ON_CPU
@pytest.mark.parametrize(("generation_name", "cells"),
                         [(gen, cells) for gen, _, cells in DECODE_GATE_BATCHES],
                         ids=[label for _, label, _ in DECODE_GATE_BATCHES])
def test_a_decode_step_compiles_spill_free_at_its_plans_tiles(generation_name, cells):
    """A decode step (`attention_decode.attend`: its plain launch at the plan's streaming key tile and
    slices, `MosaicForward.streaming`, and its masked rewalk's launches), 32 query heads over 8 key heads
    `width` wide, two rows of 2048 keys, its cache bf16, int8 codes with their scales (each slot converted
    in registers, `_Codes`) or float32 under a float32 query (its parts, `MosaicForward.parts`), lowered
    and compiled by ptxas for `generation_name` on this CPU (tests/kernel_compile.py): every launch within
    its shared memory and spilling nothing (`mosaic_failures`), where the forward gate's prefill calls
    derive their own tiles."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    from dew.nn.kernels.templates import attention_decode

    cases: list[KernelCase] = []
    for width, stored, call in cells:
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

        def decode(query, key, value, *scales, served=served, quantized=quantized, spans=spans):
            # A 16-bit or fp32 cache the work list does not serve runs as the route runs it (`_served`), the
            # cell compiling that; an int8 cache's refusal is certified below.
            if served or quantized:
                return attention_decode.attend(query, key, value, spans, scales=scales or None)
            return attention_route.attend(query, key, value, spans, natural=False)

        operands = (query, key, key, *((scale, scale) if quantized else ()))
        cases.append(KernelCase(f"decode-{width}-{stored}-{call}",
                                lambda decode=decode, operands=operands: (decode, operands)))
    with generation.assumed(generation_name):
        found = compile_mosaic_kernels(cases, generation_name)
    for record, (_, stored, _) in zip(found, cells, strict=True):
        failed = mosaic_failures([record])
        if failed and stored == "int8":
            # Refused as every build's GPUs refuse it, each build's run on its own judged evidence: no
            # build's run lowers a program the gate failed.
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
def test_a_paged_decode_step_compiles_spill_free_at_its_plans_tiles(generation_name):
    """A decode step over a paged cache of 16- and 1-key pages (`attention_decode.attend` over pools
    `[KV, P, page, D]` and a table), 32 query heads over 8 key heads 64 wide, its key tile of several pages
    gathered through the table (`attention_mosaic_forward.paged_reads`): 16-key pages over 16 rows of 4096
    keys (split-slice + merge on Hopper and Blackwell, single-slice on Ampere), and 1-key pages over 32 rows
    of 512 keys (single-slice across every family), lowered and compiled by ptxas for `generation_name` on
    this CPU, every launch within its shared memory and spilling nothing (`mosaic_failures`)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    from dew.nn.kernels.templates import attention_decode

    cases: list[KernelCase] = []
    for page in (16, 1):
        rows, keys, width = (16, 4096, 64) if page == 16 else (32, 512, 64)
        query = jax.ShapeDtypeStruct((rows, 1, 32, width), jnp.bfloat16)
        pool = jax.ShapeDtypeStruct((8, rows * keys // page, page, width), jnp.bfloat16)
        table = jax.ShapeDtypeStruct((rows, keys // page), jnp.int32)
        spans = template.spans(1, keys, rows, lengths=jnp.full((rows,), keys - 77, jnp.int32))

        def decode(query, key, value, table, *, spans=spans):
            return attention_decode.attend(query, key, value, spans, table=table)

        cases.append(KernelCase(f"paged-decode-p{page}",
                                lambda decode=decode, ops=(query, pool, pool, table): (decode, ops)))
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


def _forward_gate_batches() -> list[tuple[str, str, tuple]]:
    """Group `FORWARD_GATE` into balanced per-generation batches (at most 7 cases each) so same-generation
    cells share compile-only setup, cold algebra derivation, and hookless `forward_price_work`."""
    batches: list[tuple[str, str, tuple]] = []
    for gen in GATED:
        own = [c for c in FORWARD_GATE if c[0] == gen]
        bf16_plain = tuple(c for c in own if c[4] == jnp.bfloat16 and c[3] == "none")
        fp16_all = tuple(c for c in own if c[4] == jnp.float16)
        bf16_hooks = [c for c in own if c[4] == jnp.bfloat16 and c[3] != "none"]
        if bf16_plain:
            batches.append((gen, f"{gen}-bf16-plain", bf16_plain))
        if fp16_all:
            batches.append((gen, f"{gen}-fp16", fp16_all))
        if gen == "sm90" and bf16_hooks:
            infer = tuple(c for c in bf16_hooks if c[2] is template.Kept.NONE)
            train = [c for c in bf16_hooks if c[2] is not template.Kept.NONE]
            mid = len(train) // 2
            if infer:
                batches.append((gen, "sm90-infer-hooks", infer))
            if train[:mid]:
                batches.append((gen, "sm90-train-hooks-a", tuple(train[:mid])))
            if train[mid:]:
                batches.append((gen, "sm90-train-hooks-b", tuple(train[mid:])))
        elif bf16_hooks:
            batches.append((gen, f"{gen}-hooks", tuple(bf16_hooks)))
    return batches


FORWARD_GATE_BATCHES = _forward_gate_batches()


@COMPILES_ON_CPU
@pytest.mark.parametrize(("generation_name", "cells"),
                         [(gen, cells) for gen, _, cells in FORWARD_GATE_BATCHES],
                         ids=[label for _, label, _ in FORWARD_GATE_BATCHES])
def test_the_forward_compiles_spill_free_as_its_model_decides(generation_name, cells):
    """The forward, the training forward where `training`, at its derived tiles of a causal call `width`
    wide under `hooks`, in `dtype`, lowered and compiled by ptxas for `generation_name` on this CPU
    (tests/kernel_compile.py): every launch within its shared memory, spilling nothing (`mosaic_failures`)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    queries = 512
    spans = template.spans(queries, queries, 1, causal=True)
    with generation.assumed(generation_name):
        cases: list[KernelCase] = []
        for _, width, training, hooks, dtype in cells:
            query = jax.ShapeDtypeStruct((1, queries, 4, width), dtype)
            key = jax.ShapeDtypeStruct((1, queries, 2, width), dtype)
            hooked = _gated_hooks(hooks, queries, width)

            def forward(query, key, value, *, hooked=hooked, training=training):
                return attention_mosaic.forward(query, key, value, spans, hooked, residuals=training)

            cases.append(KernelCase(f"forward-{width}-{training.name}-{jnp.dtype(dtype).name}-{hooks}",
                                    lambda forward=forward, ops=(query, key, key): (forward, ops)))
        found = compile_mosaic_kernels(cases, generation_name)
    failed = mosaic_failures(found)
    assert not failed, "\n".join(failed)


FP32_GATED_WIDTHS = [(gen, (64, 128, 256) if gen == "sm90" else (64, 128)) for gen in FP32_GATED]


@COMPILES_ON_CPU
@pytest.mark.parametrize(("generation_name", "widths"), FP32_GATED_WIDTHS,
                         ids=[gen for gen, _ in FP32_GATED_WIDTHS])
def test_an_fp32_forward_compiles_spill_free_as_its_model_decides(generation_name, widths):
    """An fp32 call's inference forward (`MosaicForward.parts`: its operands bf16 parts) at its derived tiles
    of a causal call 64, 128 (and 256 on Hopper, row 6508) wide, lowered and compiled by ptxas for
    `generation_name` on this CPU: every launch within its shared memory, spilling nothing."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    queries = 512
    spans = template.spans(queries, queries, 1, causal=True)
    # Its parts are the default precision's alone (`MosaicForward.refusal`); the suite runs at HIGHEST.
    with generation.assumed(generation_name), jax.default_matmul_precision("default"):
        cases = []
        for width in widths:
            query = jax.ShapeDtypeStruct((1, queries, 4, width), jnp.float32)
            key = jax.ShapeDtypeStruct((1, queries, 2, width), jnp.float32)

            def forward(query, key, value):
                return attention_mosaic.forward(query, key, value, spans, None)

            cases.append(KernelCase(f"fp32-forward-{width}",
                                    lambda forward=forward, ops=(query, key, key): (forward, ops)))
        found = compile_mosaic_kernels(cases, generation_name)
    failed = mosaic_failures(found)
    assert not failed, "\n".join(failed)


@COMPILES_ON_CPU
@pytest.mark.parametrize("deterministic", [False, True], ids=["one-launch", "deterministic"])
def test_a_short_training_calls_backward_compiles_spill_free_for_an_a100(deterministic, request):
    """A bf16 training step's template attention over fewer tokens (16 and 32) than a role's 64 rows, four
    query heads over two 32 wide, its backward one launch or, under --xla_gpu_deterministic_ops, two, lowered
    and compiled by ptxas for an A100 on this CPU, within its shared memory and spilling nothing: a backward's
    tiles hold a role's rows of keys however few the call's (`attention_mosaic_derivation._role_rows`), where
    a forward's few-query tile (`query_rows`) under 64 query rows lowered in neither launch ("Cannot cast to
    layout" of 16 key rows to a consumer's 64; at 32 the one launch's "cannot relayout"; row 5326)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    if deterministic:
        request.getfixturevalue("with_deterministic_ops")
    cases = []
    for tokens in (16, 32):
        query = jax.ShapeDtypeStruct((8, tokens, 4, 32), jnp.bfloat16)
        key = jax.ShapeDtypeStruct((8, tokens, 2, 32), jnp.bfloat16)
        cases.append(KernelCase(f"short-step-{tokens}",
                                lambda ops=(query, key, key): (_template_step, ops), {}))
    found = compile_mosaic_kernels(cases, "sm80")
    assert not mosaic_failures(found), "\n".join(mosaic_failures(found))


def _assert_backward_run_record(generation_name: str, cell: tuple[str, int, bool, str], op,
                                mandatory: bool, record: dict) -> None:
    """Assert one `BACKWARD_GATE` compiled record either passes or cleanly exhausts certifications."""
    _, width, accurate, hooks = cell

    def kernels(cert: dict) -> str:
        return ", ".join(f"{kernel} {registers} registers {frame} bytes"
                         f"{' serialized' if refused and not frame else ''}"
                         for kernel, (registers, frame, refused) in cert["kernels"].items())

    failed = mosaic_failures([record])
    offered = [cert for cert in record.get("certifications", ()) if cert["op"] == type(op).__name__]
    print(f"GATE backward {generation_name} {width} {'accurate' if accurate else 'fast'} "
          f"{hooks}: " + ("claimed" if not failed else "declined " + "; ".join(
              f"{cert['config']}: {kernels(cert)}" for cert in offered)))
    if not failed:
        return
    if mandatory:
        assert not failed, "\n".join(failed)
    for run in failing_runs(record):
        refusals = [cert for cert in run.get("certifications", ()) if cert["op"] == type(op).__name__]
        assert run.get("exhausted"), "\n".join(failed)
        assert not (run.get("uncertified") or run.get("unjudged") or run.get("rejected")), run
        assert refusals and all(any(refused for _, _, refused in cert["kernels"].values())
                                for cert in refusals), "\n".join(failed)


def _check_backward_batch(generation_name: str, cells: Sequence[tuple[str, int, bool, str]]) -> None:
    """Compile and check a same-generation batch of `BACKWARD_GATE` cells."""
    queries = 512
    spans = template.spans(queries, queries, 1, causal=True)
    beyond_specs: list[tuple[tuple[str, int, bool, str], KernelCase]] = []
    run_specs: list[tuple[tuple[str, int, bool, str], object, bool, KernelCase]] = []
    for cell in cells:
        _, width, accurate, hooks = cell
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
            beyond_specs.append((cell, KernelCase(
                f"beyond-{width}-{'acc' if accurate else 'fast'}-{hooks}",
                lambda op=op, ba=ba, least=least: op.lowering(ba, least))))
        else:
            def backward(query, key, value, dout, residuals, *, hooked=hooked, accurate=accurate):
                grads = attention_mosaic.backward(query, key, value, spans, hooked, dout,
                                                  residuals=residuals, accurate=accurate)
                return grads.query, grads.key, grads.value

            run_specs.append((cell, op, mandatory, KernelCase(
                f"backward-{width}-{'acc' if accurate else 'fast'}-{hooks}",
                lambda backward=backward, ops=(query, key, key, query, shapes): (backward, ops))))

    with generation.assumed(generation_name):
        if beyond_specs:
            beyond_found = compile_mosaic_kernels([case for _, case in beyond_specs], generation_name)
            for ((_, width, _, hooks), _), record in zip(beyond_specs, beyond_found, strict=True):
                every = runs([record])
                assert every and all(run.get("shared", 0) > run["limit"] or run["name"] in spills([run])
                                     for run in every), (generation_name, width, hooks, record)
        if run_specs:
            found = compile_mosaic_kernels([case for *_, case in run_specs], generation_name)
            for (cell, op, mandatory, _), record in zip(run_specs, found, strict=True):
                _assert_backward_run_record(generation_name, cell, op, mandatory, record)


def _backward_gate_batches() -> list[tuple[str, str, tuple]]:
    """Group `BACKWARD_GATE` into balanced per-generation batches (at most 6 cases each)."""
    batches: list[tuple[str, str, tuple]] = []
    for gen in BACKWARD_GATED:
        own = [c for c in BACKWARD_GATE if c[0] == gen]
        plain = tuple(c for c in own if c[3] == "none")
        hooked = [c for c in own if c[3] != "none"]
        if plain:
            batches.append((gen, f"{gen}-plain", plain))
        if gen == "sm90" and hooked:
            chunk = max(1, (len(hooked) + 2) // 3)
            for idx, start in enumerate(range(0, len(hooked), chunk)):
                batches.append((gen, f"sm90-hooks-{idx}", tuple(hooked[start:start + chunk])))
        elif hooked:
            batches.append((gen, f"{gen}-hooks", tuple(hooked)))
    return batches


BACKWARD_GATE_BATCHES = _backward_gate_batches()


@COMPILES_ON_CPU
@pytest.mark.parametrize(("generation_name", "cells"),
                         [(gen, cells) for gen, _, cells in BACKWARD_GATE_BATCHES],
                         ids=[label for _, label, _ in BACKWARD_GATE_BATCHES])
def test_the_backward_compiles_spill_free_as_its_model_decides(generation_name, cells):
    """The backward at its derived tiles of a causal call `width` wide in the form `accurate` names under
    `hooks`, lowered and compiled by ptxas for `generation_name` on this CPU (tests/kernel_compile.py):
    every launch within its shared memory, spilling nothing (`mosaic_failures`)."""
    _check_backward_batch(generation_name, cells)


@COMPILES_ON_CPU
def test_the_4b_steps_forward_compiles_spill_free_on_tensor_memory_for_a_b200():
    """Qwen3.5-4B's attention forward (16 query heads over 4, 256 wide, 12,288 causal tokens, two rows and
    one), both training (`Kept.SPLIT`) and inference (`Kept.NONE`), at the config its derivation gives on a
    compile-only B200: every launch compiled by ptxas spilling nothing (`mosaic_failures`), where a
    derivation stepping through spilling chunk forwards landed on the Ampere family's."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    tokens, heads, kv_heads, width = 12288, 16, 4, 256
    spans = template.spans(tokens, tokens, 2, causal=True)
    query = jax.ShapeDtypeStruct((2, tokens, heads, width), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((2, tokens, kv_heads, width), jnp.bfloat16)
    one_spans = template.spans(tokens, tokens, 1, causal=True)
    one_q = jax.ShapeDtypeStruct((1, tokens, heads, width), jnp.bfloat16)
    one_k = jax.ShapeDtypeStruct((1, tokens, kv_heads, width), jnp.bfloat16)
    kept_modes = (template.Kept.SPLIT, template.Kept.NONE)
    seen_by_kept: dict[template.Kept, list] = {}
    cases = []
    for kept in kept_modes:
        def forward(query, key, value, *, kept=kept):
            with tuning.seen() as seen:
                out = attention_mosaic.forward(query, key, value, spans, None, residuals=kept)
            seen_by_kept[kept] = list(seen)
            return out

        cases.append(KernelCase(f"4B-forward-{kept.name}",
                                lambda forward=forward: (forward, (query, key, key))))
    with generation.assumed("sm100"):
        found = compile_mosaic_kernels(cases, "sm100")
        for kept in kept_modes:
            chosen = [entry.config for entry in seen_by_kept.get(kept, ())
                      if isinstance(entry.op, attention_mosaic.MosaicForward)
                      and isinstance(entry.config, attention_mosaic.Tiles) and not entry.op.scaled]
            assert chosen, (kept, seen_by_kept)
            one_op, one_args = attention_mosaic._forward_call(one_q, one_k, one_k, one_spans, None,
                                                              scale=None, natural=attention_mosaic.NATURAL)
            one_ba = one_op.bind(*one_args, residuals=kept, interpret=False)
            assert one_op.takes(one_ba, chosen[-1], generation.gpu_target()), (kept, chosen[-1])
    failed = mosaic_failures(found)
    assert not failed, "\n".join(failed)


@COMPILES_ON_CPU
def test_the_walked_backward_of_the_4b_heads_compiles_spill_free_on_a_b200():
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
    cases = []
    with generation.assumed("sm100"):
        for width in (128, 256):
            query = jax.ShapeDtypeStruct((1, tokens, heads, width), jnp.bfloat16)
            key = jax.ShapeDtypeStruct((1, tokens, kv_heads, width), jnp.bfloat16)

            def trained(query, key, value):
                return attention_mosaic.forward(query, key, value, spans, None, residuals=template.Kept.SPLIT)

            _, *residuals = jax.eval_shape(trained, query, key, key)
            op, args = attention_mosaic._backward_call(query, key, key, spans, None, query, tuple(residuals),
                                                       scale=None, natural=attention_mosaic.NATURAL,
                                                       accurate=attention_mosaic.ACCURATE)
            config = op.walked(op.bind(*args, interpret=False), generation.gpu_target())
            assert config is not None, width

            def step(query, key, value, dout, *, config=config, trained=trained):
                with tuning.pinned({attention_mosaic.MosaicBackward: config}):
                    _, *res = trained(query, key, value)
                    return attention_mosaic.backward(query, key, value, spans, None, dout,
                                                     residuals=tuple(res))

            cases.append(KernelCase(f"4B-step-{width}",
                                    lambda step=step, ops=(query, key, key, query): (step, ops)))
        found = compile_mosaic_kernels(cases, "sm100")
    failed = mosaic_failures(found)
    assert not failed, "\n".join(failed)


@COMPILES_FOR_TPU
@pytest.mark.usefixtures("libtpu_shared")
@pytest.mark.parametrize("gen", ["v5e", "v6e"])
def test_bf16_template_compiles_for_a_v5e(gen):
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

    if gen == "v5e":
        tpu_family = attention_mosaic_program.bundle("v5e", jnp.bfloat16)
        assert tpu_family is not None
        assert attention_mosaic_program.head_flat(tpu_family, jnp.bfloat16, 128)
        assert attention_mosaic_program.head_flat(tpu_family, jnp.bfloat16, 256)
        assert not attention_mosaic_program.head_flat(tpu_family, jnp.bfloat16, 64)
        assert not attention_mosaic_program.head_flat(tpu_family, jnp.float32, 128)
        assert not attention_mosaic_program.head_first(tpu_family, jnp.bfloat16, 128)
        assert attention_mosaic_program.head_first(tpu_family, jnp.bfloat16, 64)
        assert not attention_mosaic_program.head_first(tpu_family, jnp.float32, 64)
        cases = [
            KernelCase("v5e-bf16-fwd", lambda: (fwd, (query, key, key))),
            KernelCase("v5e-bf16-step", lambda: (step, (query, key, key, query))),
            KernelCase("v5e-bf16-fwd-d64", lambda: (fwd, (query_d64, key_d64, key_d64))),
            KernelCase("v5e-bf16-step-8192", lambda: (step, (long_q, long_k, long_k, long_q))),
        ]
    else:
        cases = [
            KernelCase("v6e-bf16-fwd-512", lambda: (fwd, (query_512, key_512, key_512))),
            KernelCase("v6e-bf16-step", lambda: (step, (query, key, key, query))),
        ]
    found = compile_tpu_kernels(cases, gen)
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


_ALL_BACKWARD_HOOKS = ("none", *COMPILED_HOOKS)


@lowers("sm90")
@pytest.mark.parametrize("batch", [_ALL_BACKWARD_HOOKS[:len(_ALL_BACKWARD_HOOKS) // 2],
                                   _ALL_BACKWARD_HOOKS[len(_ALL_BACKWARD_HOOKS) // 2:]],
                         ids=["part-a", "part-b"])
def test_the_backward_under_every_score_hook_lowers_for_an_h100(batch):
    """The backward under each distinct score hook (both default and accurate forms) lowers for an H100 on
    any host, as the GPU gate runs it: each hook parameter and the initial state read per tile by the dQ and
    dK/dV programs."""
    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")
    with generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh):
        for hooks in batch:
            _hooked_backward_lowers(hooks, accurate=(False, True), mesh=mesh)


def _hooked_backward_lowers(hooks: str, *, accurate: bool | tuple[bool, ...] = False, pin=None,
                            mesh=None) -> None:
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

    mesh = mesh or generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")
    pins = {} if pin is None else {attention_mosaic.MosaicBackward: pin}
    with generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh), tuning.pinned(pins):
        jax.jit(backward_of).trace(q, kv, kv, q, residuals, params, initial).lower(
            lowering_platforms=("cuda",))


@lowers("sm90")
def test_the_training_forward_under_every_score_hook_lowers_for_an_h100():
    """The training forward that supplies each hooked backward's residuals lowers for an H100 at the GPU
    cells' head widths (64 and 128), in both folded and natural forms: a row-indexed hook's unit column of
    its query places found no layout beside the walk's split on mma.sync (row 5279)."""
    case = CASES["causal-documents-window"]
    queries, keys = core_geometry(case)
    spans = template.spans(queries, keys, ROWS, **arguments(case))
    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")
    with generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh):
        for width in (64, 128):
            q = jax.ShapeDtypeStruct((ROWS, queries, 4, width), jnp.bfloat16)
            kv = jax.ShapeDtypeStruct((ROWS, keys, 2, width), jnp.bfloat16)
            for hooks in ("none", *FORWARD_HOOKS):
                score_mod, kinds, draw_hooks = score_hooks(SCORE_HOOKS[hooks], queries, keys, width)
                params, initial = jax.eval_shape(draw_hooks, 0)

                def trained(q, k, v, params, initial, *, score_mod=score_mod, kinds=kinds):
                    sides = tuple(Side(value, kind) for value, kind in zip(params, kinds, strict=True))
                    hooked = template.Hooks(score=Hook(score_mod, sides), initial=initial)
                    return tuple(attention_mosaic.forward(q, k, v, spans, hooked, natural=natural,
                                                          residuals=template.Kept.SPLIT)
                                 for natural in (False, True))

                jax.jit(trained).trace(q, kv, kv, params, initial).lower(lowering_platforms=("cuda",))


@COMPILES_ON_CPU
def test_a_hook_that_forms_a_unit_axis_compiles_for_an_h100():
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
    query = jax.ShapeDtypeStruct((1, queries, 4, 128), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((1, queries, 2, 128), jnp.bfloat16)
    cases = []
    for axis in (0, 1):
        def score_mod(s, q_pos, k_pos, *, axis=axis):
            return s + 0.01 * (q_pos[:, :1] if axis == 0 else k_pos[:1, :]).astype(s.dtype)

        hooks = template.Hooks(score=Hook(score_mod))

        def backward(query, key, value, dout, *, hooks=hooks):
            residuals = attention_mosaic.forward(query, key, value, spans, hooks,
                                                 residuals=template.Kept.SPLIT)[1:]
            grads = attention_mosaic.backward(query, key, value, spans, hooks, dout, residuals=residuals)
            return grads.query, grads.key, grads.value

        cases.append(KernelCase(f"step-axis{axis}", lambda backward=backward: (backward,
                                                                               (query, key, key, query))))
    found = compile_mosaic_kernels(cases, "sm90")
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
def test_an_fp8_cache_decode_on_sm80_derives_and_compiles_spill_free():
    """Row 8549: FP8 (`e4m3fn` and `e5m2`) KV-cache decodes on sm80 decode via `bits.decoded` integer
    arithmetic (no sm_89 `cvt.e4m3x2`/`e5m2x2` instruction) and compile spill-free with ptxas."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    from dew.nn.kernels.templates import attention_decode

    rows, keys, heads, kv_heads, width = 1, 512, 8, 2, 128
    spans = template.spans(1, keys, rows)
    query = jax.ShapeDtypeStruct((rows, 1, heads, width), jnp.bfloat16)
    scales = (jax.ShapeDtypeStruct((rows, keys, kv_heads), jnp.float32),
              jax.ShapeDtypeStruct((rows, keys, kv_heads), jnp.float32))

    def decoded(query, key, value, k_scale, v_scale):
        return attention_decode.attend(query, key, value, spans, scales=(k_scale, v_scale))

    cases = []
    for label, stored in (("e4m3fn", jnp.float8_e4m3fn), ("e5m2", jnp.float8_e5m2)):
        key = jax.ShapeDtypeStruct((rows, keys, kv_heads, width), stored)
        cases.append(KernelCase(f"fp8-sm80-{label}",
                                lambda ops=(query, key, key, *scales): (decoded, ops)))
    with generation.assumed("sm80"):
        found = compile_mosaic_kernels(cases, "sm80")
    assert not mosaic_failures(found), "\n".join(mosaic_failures(found))


def _sm80_d256_c128_launchable(target: targets.GpuTarget):
    """Build and verify the sm80 d256 causal 64x64 `columns=128` launchable config."""
    spans = template.spans(512, 512, 1, causal=True)
    q256 = jax.ShapeDtypeStruct((1, 512, 4, 256), jnp.bfloat16)
    k256 = jax.ShapeDtypeStruct((1, 512, 2, 256), jnp.bfloat16)
    op256, args256 = attention_mosaic._forward_call(q256, k256, k256, spans, None, scale=None,
                                                    natural=attention_mosaic.NATURAL)
    ba256 = op256.bind(*args256, residuals=template.Kept.NONE, interpret=False)
    cfg256 = op256._launchable(
        ba256, attention_mosaic.Tiles(64, 64, 2, 1, family="mma.sync", columns=128), target)
    assert cfg256 is not None
    return op256, ba256, cfg256


def _assert_d256_forward_record(gen: str, label: str, residuals: template.Kept,
                                op: attention_mosaic.MosaicForward, ba: tokamax.BoundArguments,
                                whole_cfg: attention_mosaic.Tiles | None, target: targets.GpuTarget,
                                q: jax.ShapeDtypeStruct, k: jax.ShapeDtypeStruct,
                                seen_entries: Sequence, record: dict) -> None:
    """Assert derived/pinned config legality, certification, and primary binary limits for one d256 mode."""
    from kernel_compile import Report

    if whole_cfg is None:
        chosen = [entry.config for entry in seen_entries
                  if isinstance(entry.op, attention_mosaic.MosaicForward)
                  and isinstance(entry.config, attention_mosaic.Tiles) and not entry.op.scaled]
        assert chosen, (label, seen_entries)
        cfg = chosen[-1]
        assert op.legal(ba, cfg, target) and op.takes(ba, cfg, target), (gen, label, cfg)
        if gen == "sm90" and residuals is template.Kept.OUTPUT:
            for run in runs([record]):
                certs = [cert for cert in run.get("certifications", ()) if cert["op"] == "MosaicForward"]
                assert all(not refused for cert in certs
                           for _, _, refused in cert["kernels"].values()), certs
    else:
        cfg = whole_cfg
        for run in runs([record]):
            primary_calls = run["trace_evidence"]
            assert len(primary_calls) == 1, primary_calls
            assert q.shape in primary_calls[0] and k.shape in primary_calls[0], primary_calls[0]
    primary_name = ("attention_forward" if whole_cfg is not None or cfg.columns is None
                    else f"attention_forward_columns{cfg.columns}")
    report_fields = {f.name for f in dataclasses.fields(Report)}
    reports = [Report(**{k_name: v for k_name, v in item.items() if k_name in report_fields})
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


def test_an_a100_d128_and_d256_forward_use_whole_row_warps_and_high_residency():
    """An A100's 64x64 forward at width 128 keeps four warps along rows (no relay or cross-warp softmax)
    and omits unused vector staging (`CpAsync.stages_vectors`), fitting two resident programs per SM
    spill-free (compiled in `FORWARD_GATE`); width 256 at columns=128 caps its natural rewalk at columns=128
    (compiled spill-free in `test_sm90_d256_forward_fits_single_launch_without_spills[sm80]`; rows 5272,
    5273)."""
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
        _sm80_d256_c128_launchable(target)


@COMPILES_ON_CPU
@pytest.mark.parametrize("gen", ["sm90", "sm80"])
def test_sm90_d256_forward_fits_single_launch_without_spills(gen):
    """Rows 5272, 11965, 11990: narrow 32-col TMA epilogue staging lets d256 bf16 causal forward
    (inference and training) compile at its derived tiles with 0 spills, and an H100's inference forward at
    whole-width `columns=None` (including 2-consumer FA3 ping-pong) with 1 primary launch, physical scope
    verified from typed emitted/certification records. An H100's training forward (its output kept) compiles
    spill-free as derived without certification fallback (row 15609); an A100 also compiles its 64x64 c128
    forward spill-free (row 5273)."""
    from jax._src.pallas import mpmd

    from dew.nn import programs

    spans = template.spans(4096, 4096, 1, causal=True)
    q = jax.ShapeDtypeStruct((4, 4096, 8, 256), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((4, 4096, 2, 256), jnp.bfloat16)
    modes = (("infer", template.Kept.NONE), ("train", template.Kept.OUTPUT))
    with generation.assumed(gen):
        target = generation.gpu_target()
        seen_by_label: dict[str, list] = {}
        mode_meta: list[tuple[str, template.Kept, attention_mosaic.MosaicForward,
                              tokamax.BoundArguments, attention_mosaic.Tiles | None]] = []
        cases: list[KernelCase] = []
        for label, residuals in modes:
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

            def forward(query, key, value, *, whole_cfg=whole_cfg, residuals=residuals, label=label):
                with tuning.seen() as seen:
                    if whole_cfg is not None:
                        with tuning.pinned({attention_mosaic.MosaicForward: whole_cfg}):
                            out = attention_mosaic.forward(query, key, value, spans, None,
                                                           residuals=residuals)
                    else:
                        out = attention_mosaic.forward(query, key, value, spans, None, residuals=residuals)
                seen_by_label[label] = list(seen)
                return out

            def evidence(traced):
                return [
                    tuple(tuple(var.aval.shape) for var in eq.invars
                          if isinstance(var.aval, ShapedArray))
                    for eq in programs.equations(traced.jaxpr.jaxpr)
                    if eq.primitive is mpmd.mpmd_map_p
                    and assembled.kernel_of(eq.params["meshes"][0].kernel_name)[0] == "attention_forward"
                ]

            mode_meta.append((label, residuals, op, ba, whole_cfg))
            cases.append(KernelCase(
                f"{gen}-d256-{label}",
                lambda forward=forward: (forward, (q, k, k)),
                trace_evidence=evidence if whole_cfg is not None else None))

        if gen == "sm80":
            op256, ba256, cfg256 = _sm80_d256_c128_launchable(target)
            cases.append(KernelCase("sm80-d256-64x64-c128",
                                    lambda op256=op256, ba256=ba256, cfg256=cfg256: op256.lowering(ba256,
                                                                                                   cfg256)))

        found = compile_mosaic_kernels(cases, gen)
        assert not mosaic_failures(found), "\n".join(mosaic_failures(found))
        for record, (label, residuals, op, ba, whole_cfg) in zip(found[:len(mode_meta)], mode_meta,
                                                                 strict=True):
            _assert_d256_forward_record(gen, label, residuals, op, ba, whole_cfg, target, q, k,
                                        seen_by_label.get(label, ()), record)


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


PAIRED = attention_mosaic.BackwardTiles(64, 64, 2, 2, fused=True, family="mma.sync")
"""An A100's fast backward in one launch on two consumers sharing one cp.async pipeline (`mosaic_sm80`'s
`shared_consumers`), each its own 64 keys of a 128-key block, a query tile's dQ summed between them before
its one add (`attention_mosaic_fused.dq_summed`)."""


@lowers("sm120")
def test_a_g4s_fused_backward_over_padded_tiles_lowers(without_deterministic_ops):
    """A G4's (sm120) training step over 333 queries and keys (12 heads 64 wide, bf16), full and causal, its
    backward the fused one-warpgroup launch (`BackwardTiles` pinned, 64 x 64 on mma.sync's fed rings): a full
    call's padded edge tiles take their mask by its walk's segments (`_Program.whole_run`), as a causal call's
    do, where their mask chosen at run time left Mosaic GPU's layout inference no layout ("Failed to infer a
    possible set of layouts", row 14034: simple-mmdit-b's step on one device)."""
    shape = jax.ShapeDtypeStruct((1, 333, 12, 64), jnp.bfloat16)
    tiles = attention_mosaic.BackwardTiles(block_q=64, block_k=64, stages=3, consumers=1, fused=True,
                                           family="mma.sync.fed", columns=1)
    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm120")
    with (generation.assumed("sm120"), jax.sharding.use_abstract_mesh(mesh),
          tuning.pinned({attention_mosaic.MosaicBackward: tiles})):
        for call in ("full", "causal"):
            def step(q, k, v, *, call=call):
                def loss(q, k, v):
                    out = scaled_dot_product_attention(q, k, v, causal=call == "causal",
                                                       implementation="template")
                    return jnp.sum(out.astype(jnp.float32))
                return jax.grad(loss, argnums=(0, 1, 2))(q, k, v)

            with tuning.seen() as found:
                jax.jit(step).trace(shape, shape, shape).lower(lowering_platforms=("cuda",))
            taken = [entry.config for entry in found if isinstance(entry.op, attention_mosaic.MosaicBackward)]
            assert taken == [tiles], (call, taken)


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
@pytest.mark.usefixtures("without_deterministic_ops")
def test_sm90_shared_keys_backward_rings_dq_buffers_with_shallow_douts():
    """On an H100 (`Wgmma`, `stages >= 2`) with chunked fp32 dQ adds, `attention_dkv_shared` allocates a
    single-slot `douts` stream beside the multi-stage `queries` stream so its freed shared memory holds a
    3-buffer `out_smem` ring (`(2, 3, 64, 32)`) and compiles spill-free for both dense GQA 16:4 (`2 x 4096`)
    and 4-document packed sequences (`1 x 4096`, rows 12844, 15735)."""
    from dew.nn import programs

    tokens, width = 4096, 256
    spans_dense = template.spans(tokens, tokens, 1, causal=True)
    q_dense = jax.ShapeDtypeStruct((2, tokens, 16, width), jnp.bfloat16)
    k_dense = jax.ShapeDtypeStruct((2, tokens, 4, width), jnp.bfloat16)
    res_dense = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype),
                             _residuals(q_dense.shape))

    def dense_backward(query, key, value, dout, residuals):
        grads = attention_mosaic.backward(query, key, value, spans_dense, None, dout, residuals=residuals,
                                          accurate=False)
        return grads.query, grads.key, grads.value

    ids = np.repeat(np.arange(1, 5, dtype=np.int32), tokens // 4)[None]
    spans_packed = template.spans(tokens, tokens, 1, causal=True, segment_ids=jnp.asarray(ids))
    q_packed = jax.ShapeDtypeStruct((1, tokens, 16, width), jnp.bfloat16)
    k_packed = jax.ShapeDtypeStruct((1, tokens, 4, width), jnp.bfloat16)
    packed_step = _training_attention(spans_packed)

    with generation.assumed("sm90"):
        traced = jax.make_jaxpr(dense_backward)(q_dense, k_dense, k_dense, q_dense, res_dense).jaxpr
        found = compile_mosaic_kernels([
            KernelCase("sm90-d256-coop", lambda: (dense_backward, (q_dense, k_dense, k_dense, q_dense,
                                                                   res_dense))),
            KernelCase("sm90-d256-packed", lambda: (packed_step, (q_packed, k_packed, k_packed, q_packed))),
        ], "sm90")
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
@pytest.mark.usefixtures("without_deterministic_ops")
def test_wide_fp32_and_hooked_forwards_derive_whole_width_and_rare_epilogue_spill_free_on_an_h100():
    """256-wide bf16 H100 forwards writing fp32 outputs (`Kept.OUTPUT` direct, differentiated `tanh` and
    sigmoid-gated `attention_route.attend` selecting `Kept.SPLIT`, and sigmoid-gated inference) chunk their
    epilogue stage (`Family.stores_chunks`) to derive a single whole-width two-consumer launch, take
    `_rarely_settled`'s row-reciprocal multiply on the common path instead of element-wise divisions, and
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

    tokens, width = 4096, 256
    spans = template.spans(tokens, tokens, 1, causal=True)
    query = jax.ShapeDtypeStruct((1, tokens, 16, width), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((1, tokens, 4, width), jnp.bfloat16)
    gate_fn = _gate_of("sigmoid")
    seen_by_case: dict[str, list] = {}

    def tanh_training(query, key, value):
        with tuning.seen() as seen:
            out = jax.vjp(
                lambda q, k, v: attention_route.attend(q, k, v, spans, template.Hooks(output=Hook(jnp.tanh))),
                query, key, value)[0]
        seen_by_case["tanh-training"] = list(seen)
        return out

    def direct_fp32_output(query, key, value):
        with tuning.seen() as seen:
            out = attention_mosaic.forward(query, key, value, spans, None, out_dtype=jnp.float32,
                                           residuals=template.Kept.OUTPUT)
        seen_by_case["direct-fp32"] = list(seen)
        return out

    def gated_training(query, key, value, gate):
        def attended(q, k, v, g):
            hooks = template.Hooks(output=Hook(gate_fn, (Side(g, template.Kind.OUTPUT),)))
            return attention_route.attend(q, k, v, spans, hooks)

        with tuning.seen() as seen:
            out, pullback = jax.vjp(attended, query, key, value, gate)
        seen_by_case["gated-training"] = list(seen)
        return out, jax.tree.leaves(pullback)

    def gated_infer(query, key, value, gate):
        hook = Hook(gate_fn, (Side(gate, template.Kind.OUTPUT),))
        return attention_mosaic.forward(query, key, value, spans, template.Hooks(output=hook))

    with generation.assumed("sm90"):
        found = compile_mosaic_kernels([
            KernelCase("tanh-training", lambda: (tanh_training, (query, key, key))),
            KernelCase("direct-fp32", lambda: (direct_fp32_output, (query, key, key))),
            KernelCase("gated-training", lambda: (gated_training, (query, key, key, query))),
            KernelCase("sm90-d256-gated-rare", lambda: (gated_infer, (query, key, key, query))),
        ], "sm90")
    failed = mosaic_failures(found)
    assert not failed, "\n".join(failed)

    def primary_chosen(name: str):
        return [(entry.op.out_dtype, entry.config) for entry in seen_by_case[name]
                if isinstance(entry.op, attention_mosaic.MosaicForward)
                and isinstance(entry.config, attention_mosaic.Tiles) and not entry.op.scaled]

    tanh_chosen = primary_chosen("tanh-training")
    assert tanh_chosen and all(
        out_dtype == "float32" and cfg.columns is None and cfg.consumers == 2
        for out_dtype, cfg in tanh_chosen), tanh_chosen
    for run in runs([found[0]]):
        carried = [binary["kernel"] for binary in run.get("binaries", ())]
        assert "attention_peaks" in carried and "attention_training" in carried, (run["build"], carried)

    direct_chosen = primary_chosen("direct-fp32")
    assert direct_chosen and all(
        cfg.columns is None and cfg.consumers == 2 for _, cfg in direct_chosen), direct_chosen
    for run in runs([found[1]]):
        carried = [binary["kernel"] for binary in run.get("binaries", ())]
        assert "attention_forward" in carried, (run["build"], carried)

    gated_chosen = primary_chosen("gated-training")
    assert gated_chosen and all(
        cfg.columns is None and cfg.consumers == 2 for _, cfg in gated_chosen), gated_chosen
    for run in runs([found[2]]):
        carried = [binary["kernel"] for binary in run.get("binaries", ())]
        assert "attention_training" in carried, (run["build"], carried)


@COMPILES_ON_CPU
def test_a_gated_d256_forward_takes_its_whole_width_on_a_b200_spill_free():
    """Row 15423: a gated 256-wide causal attention call (16 query heads over 4, bf16, sigmoid output hook,
    both `Kept.NONE` and `Kept.OUTPUT`) derives its whole width on a B200's tcgen05 chunks with its gate in
    the epilogue (one primary launch instead of column launches), and every compiled kernel compiles
    spill-free."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures, runs

    from dew.nn.mixers.attention import gated

    tokens = 12288
    spans = template.spans(tokens, tokens, 1, causal=True)
    q = jax.ShapeDtypeStruct((1, tokens, 16, 256), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((1, tokens, 4, 256), jnp.bfloat16)

    def hooks(gate):
        return template.Hooks(output=Hook(lambda output, side: gated(output, side, "sigmoid"),
                                          (Side(gate, template.Kind.OUTPUT),)))

    cases = []
    with generation.assumed("sm100"):
        target = generation.gpu_target()
        for residuals in (template.Kept.NONE, template.Kept.OUTPUT):
            op, args = attention_mosaic._forward_call(q, k, k, spans, hooks(q), scale=None,
                                                      natural=attention_mosaic.NATURAL, residuals=residuals)
            ba = op.bind(*args, residuals=residuals, interpret=False)
            cfg = op.derived(ba, target)
            assert cfg is not None and cfg.family == "tcgen05.chunks" and cfg.columns is None, cfg
            plain_regs = op.registers(ba, cfg, target=target)
            s_op, s_args = attention_mosaic._forward_call(q, k, k, spans, hooks(q), scale=None,
                                                          natural=attention_mosaic.NATURAL,
                                                          residuals=residuals, scaled=True)
            s_ba = s_op.bind(*s_args, residuals=residuals, interpret=False)
            scaled_regs = s_op.registers(s_ba, cfg, target=target)
            assert plain_regs is not None and scaled_regs is not None and scaled_regs > plain_regs, (
                plain_regs, scaled_regs)

            def forward(query, key, value, gate, *, residuals=residuals):
                return attention_mosaic.forward(query, key, value, spans, hooks(gate), residuals=residuals)

            cases.append(KernelCase(f"sm100-d256-gated-{residuals.name.lower()}",
                                    lambda forward=forward: (forward, (q, k, k, q))))
        found = compile_mosaic_kernels(cases, "sm100")
    assert not mosaic_failures(found), "\n".join(mosaic_failures(found))
    for run in runs(found):
        binaries = run.get("binaries", ())
        assert binaries and all(item.get("spilled") == 0 for item in binaries), (run["build"], binaries)
        assert [item["kernel"] for item in binaries].count("attention_forward") == 1, binaries


@COMPILES_ON_CPU
def test_blackwell_ultra_forward_and_natural_rewalk_compile_spill_free():
    """Row 16013: on Blackwell Ultra (`sm103`), placed `tcgen05.rows` inference forwards (`Kept.NONE`, causal,
    full, and packed spans at `d128`/`d256`) and their `tcgen05.chunks` natural rewalks
    (`attention_forward_natural_columns128`, including pinned `consumers=1, columns=None` with
    `relaunch_consumers` in `{2, 1}` and `consumers=2, columns=32`) raise consumer registers above the
    3-warpgroup 168-register cliff (`RegisterModel.moves`) and compile spill-free."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures, runs

    tokens = 4096
    causal = template.spans(tokens, tokens, 1, causal=True)
    full = template.spans(tokens, tokens, 1, causal=False)
    docs = jnp.concatenate([jnp.ones((1, tokens // 2), jnp.int32),
                            jnp.full((1, tokens // 2), 2, jnp.int32)], axis=1)
    packed = template.spans(tokens, tokens, 1, causal=True, segment_ids=docs)
    cases = []
    seen_cfgs: set[tuple[str, int, attention_mosaic.Tiles]] = set()
    with generation.assumed("sm103"):
        target = generation.gpu_target()
        for label, width, spans in (("d128-causal", 128, causal), ("d256-causal", 256, causal),
                                    ("d256-full", 256, full), ("d256-spans", 256, packed)):
            q = jax.ShapeDtypeStruct((1, tokens, 16, width), jnp.bfloat16)
            k = jax.ShapeDtypeStruct((1, tokens, 4, width), jnp.bfloat16)
            op, args = attention_mosaic._forward_call(q, k, k, spans, None, scale=None, natural=False)
            ba = op.bind(*args, residuals=template.Kept.NONE, interpret=False)
            cfg = op.derived(ba, target)
            assert cfg is not None and cfg.family == "tcgen05.rows", (label, cfg)
            regs = op.registers(ba, cfg, target=target)
            assert regs is not None and regs > 168, (label, cfg, regs)
            rewalk_regs = op.registers(ba, cfg.relaunch, target=target)
            assert rewalk_regs is not None and rewalk_regs > 168, (label, cfg.relaunch, rewalk_regs)
            seen_cfgs.add((label.split("-", 1)[1], width, cfg))

            def fwd(query, key, value, *, spans=spans):
                return attention_mosaic.forward(query, key, value, spans, None, residuals=template.Kept.NONE)

            cases.append(KernelCase(f"sm103-{label}", lambda f=fwd, ops=(q, k, k): (f, ops)))

        q256 = jax.ShapeDtypeStruct((1, tokens, 16, 256), jnp.bfloat16)
        k256 = jax.ShapeDtypeStruct((1, tokens, 4, 256), jnp.bfloat16)
        pinned_cfgs = (
            ("c1-whole-rc2", attention_mosaic.Tiles(
                128, 64, 2, 1, family="tcgen05.rows", relaunch_family="tcgen05.chunks", relaunch_q=64,
                relaunch_k=64, relaunch_consumers=2, relaunch_columns=128, mode=(False, False))),
            ("c1-whole-rc1", attention_mosaic.Tiles(
                128, 64, 2, 1, family="tcgen05.rows", relaunch_family="tcgen05.chunks", relaunch_q=64,
                relaunch_k=64, relaunch_consumers=1, relaunch_columns=128, mode=(False, False))),
            ("c2-cols32-rc2", attention_mosaic.Tiles(
                128, 64, 2, 2, family="tcgen05.rows", columns=32, relaunch_family="tcgen05.chunks",
                relaunch_q=64, relaunch_k=64, relaunch_consumers=2, relaunch_columns=128,
                mode=(False, False))),
        )
        for form_name, spans in (("causal", causal), ("full", full)):
            op, args = attention_mosaic._forward_call(q256, k256, k256, spans, None, scale=None,
                                                      natural=False)
            ba = op.bind(*args, residuals=template.Kept.NONE, interpret=False)
            for tag, cfg in pinned_cfgs:
                assert op.legal(ba, cfg, target), (form_name, tag, cfg)
                if cfg.columns is None:
                    regs = op.registers(ba, cfg, target=target)
                    assert regs is not None and regs > 168, (form_name, tag, regs)
                rewalk_regs = op.registers(ba, cfg.relaunch, target=target)
                assert rewalk_regs is not None and rewalk_regs > 168, (form_name, tag, rewalk_regs)
                if (form_name, 256, cfg) in seen_cfgs or (form_name == "full" and tag != "c1-whole-rc2"):
                    continue

                def pinned_fwd(query, key, value, *, cfg=cfg, spans=spans):
                    with tuning.pinned({attention_mosaic.MosaicForward: cfg}):
                        return attention_mosaic.forward(query, key, value, spans, None,
                                                        residuals=template.Kept.NONE)

                cases.append(KernelCase(f"sm103-pin-{form_name}-{tag}",
                                        lambda f=pinned_fwd, ops=(q256, k256, k256): (f, ops)))

        found = compile_mosaic_kernels(cases, "sm103")
    assert not mosaic_failures(found), "\n".join(mosaic_failures(found))
    for run in runs(found):
        binaries = run.get("binaries", ())
        assert binaries and all(item.get("spilled") == 0 for item in binaries), (run["build"], binaries)


@COMPILES_ON_CPU
def test_sm120_d256_and_d128_two_consumer_fused_backward_compile_spill_free():
    """On consumer Blackwell (`sm120`, 99 KiB SMEM), `one_launch` searches `fewer_rows` on consumer-fed fused
    layouts so `d128` derives a 2-consumer fused backward and `d256` derives a single-launch (`columns=1`)
    2-consumer `shared_keys=True` fused backward instead of 4-launch `columns=2`, both compiling spill-free
    on `sm120` `ptxas`."""
    from kernel_compile import compile_mosaic_kernels, mosaic_failures, runs

    with generation.assumed("sm120"):
        target = generation.gpu_target()
        spans = template.spans(4096, 4096, 1, causal=True)
        cases = []
        for width in (128, 256):
            q = jax.ShapeDtypeStruct((1, 4096, 16, width), jnp.bfloat16)
            k = jax.ShapeDtypeStruct((1, 4096, 4, width), jnp.bfloat16)
            shapes = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype), _residuals(q.shape))
            op, args = attention_mosaic._backward_call(
                q, k, k, spans, None, q, residuals=shapes, scale=None,
                natural=attention_mosaic.NATURAL, accurate=False)
            ba = op.bind(*args, interpret=False)
            cfg = op.derived(ba, target)
            assert cfg is not None and cfg.fused and cfg.columns == 1 and op.legal(ba, cfg, target), (
                width, cfg)
            family = attention_mosaic.bundle_of(cfg, jnp.bfloat16, target=target)
            assert cfg.consumers == family.consumers, (width, cfg)
            if width == 256:
                assert cfg.shared_keys, cfg
            cases.append(_fast_backward_compile_case(f"sm120-fused-d{width}", q, k, spans, shapes, cfg))
        found = compile_mosaic_kernels(cases, "sm120")
    assert not mosaic_failures(found), "\n".join(mosaic_failures(found))
    for run in runs(found):
        binaries = run.get("binaries", ())
        assert binaries and all(item.get("spilled") == 0 for item in binaries), (run["build"], binaries)


@COMPILES_ON_CPU
def test_sm80_two_consumer_shared_forward_compiles_spill_free():
    """On an A100 (`sm80`), derived two-consumer shared-KV `64x64` forwards (`d128` at `stages=2` and `d256`
    at `stages=1`, both inference and `Kept.SPLIT` chunked split-sums training) compile spill-free on `sm80`
    `ptxas`."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures, runs

    with generation.assumed("sm80"):
        target = generation.gpu_target()
        spans = template.spans(4096, 4096, 1, causal=True)
        cases = []
        for width, kept in ((128, template.Kept.NONE), (256, template.Kept.NONE), (256, template.Kept.SPLIT)):
            q = jax.ShapeDtypeStruct((1, 4096, 16, width), jnp.bfloat16)
            k = jax.ShapeDtypeStruct((1, 4096, 4, width), jnp.bfloat16)
            op, args = attention_mosaic._forward_call(q, k, k, spans, None, scale=None, natural=False)
            ba = op.bind(*args, residuals=kept, interpret=False)
            cfg = op.derived(ba, target)
            assert cfg is not None and op.legal(ba, cfg, target), (width, kept, cfg)
            family = attention_mosaic.bundle_of(cfg, jnp.bfloat16, target=target)
            assert cfg.consumers == family.shared_consumers and cfg.block_q == family.role_rows, (
                width, kept, cfg)

            def fwd(query, key, value, *, kept=kept):
                return attention_mosaic.forward(query, key, value, spans, None, residuals=kept)

            cases.append(KernelCase(f"sm80-c2-d{width}-{kept.name.lower()}",
                                    lambda f=fwd, ops=(q, k, k): (f, ops)))
        found = compile_mosaic_kernels(cases, "sm80")
    assert not mosaic_failures(found), "\n".join(mosaic_failures(found))
    for run in runs(found):
        binaries = run.get("binaries", ())
        assert binaries and all(item.get("spilled") == 0 for item in binaries), (run["build"], binaries)
