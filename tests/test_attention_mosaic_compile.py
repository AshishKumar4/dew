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
from fla_gdn_support import KernelCase
from generation_support import COMPILES_FOR_TPU, COMPILES_ON_CPU, lowers
from jax.core import ShapedArray
from jax.sharding import Mesh
from kernel_compile import (
    compile_mosaic_kernels,
    failing_runs,
    failures,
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


GATED = gate_generations(scoped=True, tpu=True, by_facts=True,
                         needs=lambda family, architecture: attention_mosaic_program.qualified(family))
"""The GPUs whose launches the resource gates compile: one of each architecture whose bundle the mainloop
runs on (`kernel_compile.gate_generations`, its launches' flags, the bundle qualified for it,
`attention_mosaic_program.qualified`: a family whose consumers issue their products)."""


FAMILY_GPUS = ("sm80", "sm86", "sm90", "sm100", "sm120")
"""One GPU of each family's distinct facts, the hooked and cached gate cells' (row 12438): an A100's mma.sync
at 164 KiB of shared memory, an A10's at 99 KiB, an H100's wgmma, a B200's tcgen05, consumer Blackwell's;
an L4 (sm89) is an A10's family and shared memory for every 16-bit call the gates compile
(`targets.GpuTarget`), so its hookless cells alone are its own."""


BACKWARD_GATED = gate_generations(tpu=True, by_facts=True, needs=lambda family, architecture: (
    attention_mosaic_program.runs_backward(family)))
"""The GPUs whose backward launches the gate compiles: one of each architecture with a bundle the backward
runs on (its launches scope no product scratch: `runs_backward`), a B200's and consumer Blackwell's the
mma.sync rings their consumers feed, the one launch's alone."""


ULTRA = ("sm103",)
"""Blackwell Ultra: a B200's family (tcgen05) assembled for its own ptxas target, whose launches spill where a
B200's do not (row 16013), and which no receipt declares, so its every call takes the template: the gates'
cells compile for it beside `GATED`'s and `BACKWARD_GATED`'s, one of each family."""


FP32_GATED = gate_generations(scoped=True, tpu=True, by_facts=True, needs=lambda family, architecture: (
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


BACKWARD_GATE += [(*ULTRA, width, False, "none") for width in (64, 128, 256)]
BACKWARD_GATE += [(*ULTRA, 128, accurate, hooks)
                  for accurate, hooks in ((True, "none"), (False, "row-indexed"), (True, "row-indexed"))]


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


FORWARD_GATE = [(generation_name, width, template.Kept.SPLIT, "none") for generation_name in GATED
                for width in (64, 128, 256)]
FORWARD_GATE += [(generation_name, 128, kept, "none") for generation_name in GATED
                 for kept in (template.Kept.NONE, template.Kept.OUTPUT)]


FORWARD_GATE += [("sm90", 128, template.Kept.NONE, hooks) for hooks in INFERENCE_HOOKS]
FORWARD_GATE += [("sm90", 128, template.Kept.SPLIT, hooks) for hooks in FORWARD_HOOKS]


FORWARD_GATE += [(generation_name, 128, template.Kept.SPLIT, hooks) for generation_name in GATED
                 if generation_name in FAMILY_GPUS and generation_name != "sm90"
                 for hooks in REPRESENTATIVE_HOOKS]


FORWARD_GATE += [(generation_name, 256, template.Kept.NONE, "softcap") for generation_name in GATED
                 if generation_name in ("sm90", "sm100")]


FORWARD_GATE = [(*case, jnp.bfloat16) for case in FORWARD_GATE]


FORWARD_GATE += [(*ULTRA, width, template.Kept.SPLIT, "none", jnp.bfloat16) for width in (64, 128, 256)]
FORWARD_GATE += [(*ULTRA, 128, kept, "none", jnp.bfloat16)
                 for kept in (template.Kept.NONE, template.Kept.OUTPUT)]
FORWARD_GATE += [(*ULTRA, 128, template.Kept.SPLIT, hooks, jnp.bfloat16) for hooks in REPRESENTATIVE_HOOKS]


FORWARD_GATE += [(generation_name, 64, template.Kept.SPLIT, "none", jnp.float16) for generation_name in GATED]


FORWARD_GATE += [(generation_name, 128, template.Kept.SPLIT, "dropout", jnp.float16)
                 for generation_name in DROPPING]


"""The forward resource gate's cases: each GPU whose family the mainloop qualifies (`GATED`), a causal call's
head widths in the anchor's split sums (training's largest live set), inference and the 16-bit fast path's
output once each at 128, hookless; each score hook 128 wide on an H100 in both, and the representative hooks
(`REPRESENTATIVE_HOOKS`) in the split sums on each other family's GPU (`FAMILY_GPUS`; row 2281: its live
set beside the walk's; row 12438); a softcap's inference forward 256 wide (Gemma's) on an H100 and a B200,
all in bf16; and fp16's training forwards at width 64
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


DECODE_GATE = [(generation_name, width, "bfloat16", call) for generation_name in WORK_LIST_GPUS
               if generation_name in FAMILY_GPUS
               for width in staged_widths(generation_name, jnp.bfloat16)
               if generation_name == "sm90" or width == max(staged_widths(generation_name, jnp.bfloat16))
               for call, positions, heads, kv_heads in WORK_LISTS]
DECODE_GATE += [("sm90", 64, stored, "decode") for stored in ("int8", "float32")
                if "sm90" in WORK_LIST_GPUS]
DECODE_GATE += [("sm89", 128, "bfloat16", "prefill")]
"""The work list gate's cells: each family's GPU the route serves the work list on (`WORK_LIST_GPUS`,
`FAMILY_GPUS`), at its widest staged head and on an H100 each width its bundles stage (row 12438;
`staged_widths`, the declarations the route's legality reads: a 32-wide call's mma.sync launch was no case
of the gate's 64 and 128, and its magnitudes' transposed load failed on an H100, IG-FINAL3), a bf16 decode
step and inference call, and on an H100 once each other cache of a decode step (int8 codes, an fp32
query's parts; a 256-wide int8 cache's is `_edge_decode_rows`');
an L4's bf16 prefill at 128, which its own assembler spilled where an A10's did not (row 5760); a cell
decides as it runs whether the route serves it as the work list (`_served`), so collecting the gate derives
no tiles (its 96 derivations took 59 of the module's 67 s import, every CI shard's)."""


Judge = Callable[[dict], None]


@dataclasses.dataclass(frozen=True)
class Row:
    """One case of the compile flow (`test_each_launch_compiles_within_its_resources`): a program compiled by
    ptxas for `generation` on this CPU (tests/kernel_compile.py), `build` giving its case and the judge of
    its record, built under the GPU in effect, its typed legality and resource facts asserted as it builds;
    None judges it as the gates do (`_spill_free`). `ops` the deterministic-ops flags its launches trace
    under: the lane's, or a test's `with` or `without` them (conftest's fixtures), one batch each."""

    generation: str
    label: str
    build: Callable[[], tuple[KernelCase, Judge | None]]
    ops: str = "lane"


def _spill_free(record: dict) -> None:
    """Every launch of `record` within its shared memory, spilling nothing, certified (`mosaic_failures`)."""
    failed = mosaic_failures([record])
    assert not failed, "\n".join(failed)


def _spill_free_binaries(record: dict, *, carries: str | None = None, primary: str | None = None) -> None:
    """`_spill_free`, and every build's run of `record` assembling binaries none of which spills, among them
    `carries` where named, and `primary` once where named."""
    _spill_free(record)
    for run in runs([record]):
        binaries = run.get("binaries", ())
        assert binaries and all(item.get("spilled") == 0 for item in binaries), (run["build"], binaries)
        names = [item["kernel"] for item in binaries]
        assert carries is None or carries in names, (run["build"], names)
        assert primary is None or names.count(primary) == 1, (run["build"], names)


def _row(generation_name: str, label: str, call: Callable[[], tuple[Callable, tuple]],
         judge: Judge | None = None, *, ops: str = "lane", **case) -> Row:
    """A row whose case is `call` (`KernelCase.call`), judged by `judge`."""
    return Row(generation_name, label, lambda: (KernelCase(label, call, **case), judge), ops)


def _forward_rows() -> list[Row]:
    """`FORWARD_GATE`'s cells: the forward at its derived tiles of a causal call of 512 queries, four query
    heads over two `width` wide, its residuals `training`, under `hooks`, in `dtype`."""
    queries = 512
    spans = template.spans(queries, queries, 1, causal=True)
    found = []
    for generation_name, width, training, hooks, dtype in FORWARD_GATE:
        query = jax.ShapeDtypeStruct((1, queries, 4, width), dtype)
        key = jax.ShapeDtypeStruct((1, queries, 2, width), dtype)

        def call(query=query, key=key, width=width, training=training, hooks=hooks):
            hooked = _gated_hooks(hooks, queries, width)

            def forward(query, key, value):
                return attention_mosaic.forward(query, key, value, spans, hooked, residuals=training)
            return forward, (query, key, key)

        found.append(_row(generation_name, f"forward-{width}-{training.name}-{jnp.dtype(dtype).name}-{hooks}",
                          call))
    # An fp32 call's inference forward (`MosaicForward.parts`: its operands bf16 parts), 64 and 128 wide
    # (and 256 on Hopper, row 6508): its parts are the default precision's alone (`MosaicForward.refusal`;
    # the suite runs at HIGHEST).
    for generation_name in FP32_GATED:
        for width in (64, 128, 256) if generation_name == "sm90" else (64, 128):
            shape = jax.ShapeDtypeStruct((1, queries, 4, width), jnp.float32)
            kv = jax.ShapeDtypeStruct((1, queries, 2, width), jnp.float32)

            def fp32(query, key, value):
                with jax.default_matmul_precision("default"):
                    return attention_mosaic.forward(query, key, value, spans, None)

            found.append(_row(generation_name, f"fp32-forward-{width}",
                              lambda fp32=fp32, ops=(shape, kv, kv): (fp32, ops)))
    return found


def _backward_judge(generation_name: str, cell: tuple[str, int, bool, str], op) -> Judge:
    """A `BACKWARD_GATE` record's judge: spill-free, or, where its derivation's every config is declined, each
    build's run exhausting certifications whose every refusal its kernels state."""
    def judge(record: dict) -> None:
        _, width, accurate, hooks = cell
        failed = mosaic_failures([record])
        if not failed:
            return
        assert not (generation_name in ("sm86", "sm89") and width == 64 and not accurate
                    and hooks == "temperature"), "\n".join(failed)
        for run in failing_runs(record):
            refusals = [cert for cert in run.get("certifications", ()) if cert["op"] == type(op).__name__]
            assert run.get("exhausted"), "\n".join(failed)
            assert not (run.get("uncertified") or run.get("unjudged") or run.get("rejected")), run
            assert refusals and all(any(refused for _, _, refused in cert["kernels"].values())
                                    for cert in refusals), "\n".join(failed)
    return judge


def _backward_rows() -> list[Row]:
    """`BACKWARD_GATE`'s cells: the backward at its derived tiles of a causal call of 512 queries, four query
    heads over two `width` wide, in the form `accurate` names, under `hooks`. A cell whose derivation takes
    no config compiles the tile its block would hold if grown least (`_least_beyond`), which must then stage
    past its block or spill: the model and the assembler agree it does not fit."""
    queries = 512
    spans = template.spans(queries, queries, 1, causal=True)
    found = []
    for cell in BACKWARD_GATE:
        generation_name, width, accurate, hooks = cell

        def build(generation_name=generation_name, width=width, accurate=accurate, hooks=hooks, cell=cell):
            query = jax.ShapeDtypeStruct((1, queries, 4, width), jnp.bfloat16)
            key = jax.ShapeDtypeStruct((1, queries, 2, width), jnp.bfloat16)
            shapes = jax.tree.map(lambda array: jax.ShapeDtypeStruct(array.shape, array.dtype),
                                  _residuals(query.shape))
            hooked = _gated_hooks(hooks, queries, width)
            op, args = attention_mosaic._backward_call(query, key, key, spans, hooked, query, shapes,
                                                       accurate=accurate, scale=None,
                                                       natural=attention_mosaic.NATURAL)
            ba = op.bind(*args, interpret=False)
            label = f"{width}-{'acc' if accurate else 'fast'}-{hooks}"
            if op._has_config(ba, generation.gpu_target()):
                def backward(query, key, value, dout, residuals):
                    grads = attention_mosaic.backward(query, key, value, spans, hooked, dout,
                                                      residuals=residuals, accurate=accurate)
                    return grads.query, grads.key, grads.value

                return (KernelCase(f"backward-{label}", lambda: (backward, (query, key, key, query, shapes))),
                        _backward_judge(generation_name, cell, op))
            least = _least_beyond(op, ba, generation_name)
            assert least is not None, f"the Mosaic backward derives no config {label} on {generation_name}"

            def beyond(record: dict) -> None:
                every = runs([record])
                assert every and all(run.get("shared", 0) > run["limit"] or run["name"] in spills([run])
                                     for run in every), (generation_name, label, record)
            return KernelCase(f"beyond-{label}", lambda: op.lowering(ba, least)), beyond

        found.append(Row(generation_name, f"backward-{width}-{'acc' if accurate else 'fast'}-{hooks}", build))
    return found


def _decode_rows() -> list[Row]:
    """`DECODE_GATE`'s cells: a decode step (`attention_decode.attend`: its plain launch at the plan's
    streaming key tile and slices, `MosaicForward.streaming`, and its masked rewalk's launches), 32 query
    heads over 8 key heads `width` wide, two rows of 2048 keys, its cache bf16, int8 codes with their scales
    (each slot converted in registers, `_Codes`) or float32 under a float32 query (its parts,
    `MosaicForward.parts`), or a prefill of 100 causal positions over 4 of 2, where the forward gate's
    prefill calls derive their own tiles. An int8 cache its GPU's builds refuse is refused by each, on its
    own judged evidence: no build's run lowers a program the gate failed."""
    from dew.nn.kernels.templates import attention_decode

    def refused_or_spill_free(record: dict) -> None:
        failed = mosaic_failures([record])
        for run in failing_runs(record):
            offered = [cert for cert in run.get("certifications", ()) if cert["op"] == "MosaicForward"]
            assert "derives no config" in run.get("error", ""), "\n".join(failed)
            assert not run.get("uncertified") and not run.get("unjudged") and not run.get("rejected"), run
            assert offered and all(any(refused for _, _, refused in cert["kernels"].values())
                                   for cert in offered), "\n".join(failed)

    found = []
    for generation_name, width, stored, call in DECODE_GATE:
        def build(generation_name=generation_name, width=width, stored=stored, call=call):
            positions, heads, kv_heads = next(shape for name, *shape in WORK_LISTS if name == call)
            quantized = stored == "int8"
            served = quantized or _served(generation_name, positions, heads, kv_heads, width, stored)
            rows, keys = 2, 2048 if positions == 1 else positions
            query = jax.ShapeDtypeStruct((rows, positions, heads, width),
                                         jnp.float32 if stored == "float32" else jnp.bfloat16)
            key = jax.ShapeDtypeStruct((rows, keys, kv_heads, width), jnp.dtype(stored))
            scale = jax.ShapeDtypeStruct((rows, kv_heads, keys), jnp.float32)
            spans = (template.spans(1, keys, rows, lengths=jnp.asarray([keys, keys - 77], jnp.int32))
                     if positions == 1 else template.spans(positions, keys, rows, causal=True))

            def decode(query, key, value, *scales):
                # A 16-bit or fp32 cache the work list does not serve runs as the route runs it (`_served`).
                if served:
                    return attention_decode.attend(query, key, value, spans, scales=scales or None)
                return attention_route.attend(query, key, value, spans, natural=False)

            operands = (query, key, key, *((scale, scale) if quantized else ()))
            return (KernelCase(f"decode-{width}-{stored}-{call}", lambda: (decode, operands)),
                    refused_or_spill_free if quantized else None)

        found.append(Row(generation_name, f"decode-{width}-{stored}-{call}", build))

    # A decode step over a paged cache of 16- and 1-key pages (`attention_decode.attend` over pools
    # `[KV, P, page, D]` and a table), 32 query heads over 8 key heads 64 wide, its key tile of several pages
    # gathered through the table (`attention_mosaic_forward.paged_reads`): 16-key pages over 16 rows of 4096
    # keys (split-slice and merge on Hopper and Blackwell, single-slice on Ampere), and on an H100 1-key pages
    # over 32 rows of 512 keys (single-slice).
    for generation_name in FAMILY_GPUS:
        for page in (16, 1) if generation_name == "sm90" else (16,):
            rows, keys = (16, 4096) if page == 16 else (32, 512)
            query = jax.ShapeDtypeStruct((rows, 1, 32, 64), jnp.bfloat16)
            pool = jax.ShapeDtypeStruct((8, rows * keys // page, page, 64), jnp.bfloat16)
            table = jax.ShapeDtypeStruct((rows, keys // page), jnp.int32)
            spans = template.spans(1, keys, rows, lengths=jnp.full((rows,), keys - 77, jnp.int32))

            def paged(query, key, value, table, *, spans=spans):
                return attention_decode.attend(query, key, value, spans, table=table)

            found.append(_row(generation_name, f"paged-decode-p{page}",
                              lambda paged=paged, ops=(query, pool, pool, table): (paged, ops)))

    # A public fp32 decode whose head width or GPU falls back to Pallas-Triton's plain-forward kernels
    # (`attention_route.attend`: an A100's 64 wide, a B200's 256): every Triton kernel's shared bytes,
    # registers, spills and tensor memory reported with no field unread, in every build's run; a build this
    # process does not compile with names each Triton kernel unqualified, its figures this process's own.
    def reports_every_triton_kernel(record: dict) -> None:
        _spill_free(record)
        for run in runs([record]):
            kernels = run["kernels"]
            assert kernels and all(k["kind"] == "triton" for k in kernels), kernels
            names = {k["kernel"] for k in kernels}
            assert "attention_forward" in names and "attention_forward_scaled" in names, names
            assert all(not k["unread"] for k in kernels), kernels
            if run["build"] not in cuda_builds():
                named = {assembled.launch_name(k["kernel"], k["launch"]) for k in kernels}
                assert named <= set(run["unqualified"]), (named, run["unqualified"])

    for generation_name, width in (("sm80", 64), ("sm100", 256)):
        query = jax.ShapeDtypeStruct((2, 1, 32, width), jnp.float32)
        key = jax.ShapeDtypeStruct((2, 4096, 8, width), jnp.float32)
        spans = template.spans(1, 4096, 2, causal=False)

        def fallback(query, key, value, *, spans=spans):
            return attention_route.attend(query, key, value, spans, natural=False)

        found.append(_row(generation_name, f"fp32-decode-fallback-{width}",
                          lambda fallback=fallback, ops=(query, key, key): (fallback, ops),
                          reports_every_triton_kernel))
    return found


def _edge_decode_rows() -> list[Row]:
    """Edge decode caches and schedules: a 32-wide rotated decode (`rope.rotation_prologue`, rows 15358,
    15364), a 256-wide int8 cache (`Family.converted`, row 5449), an A100's FP8 `e4m3fn` and `e5m2` integer
    decoding (`bits.decoded`, row 8549), and an H100's long-context decode pinned at 2 and 3 stages of equal
    multiprocessor residency (row 5274), each on an A100 and an H100."""
    from dew.nn.kernels.templates import attention_decode
    from dew.nn.rope import rotation_prologue

    rot_q = jax.ShapeDtypeStruct((1, 1, 4, 32), jnp.bfloat16)
    rot_key = jax.ShapeDtypeStruct((1, 64, 2, 32), jnp.bfloat16)
    angles = jax.ShapeDtypeStruct((1, 16), jnp.float32)

    def rotated_decode(query, key, value, cos, sin):
        return scaled_dot_product_attention(query, key, value, implementation="template",
                                            query_prologue=rotation_prologue(cos, sin, 32, 1))

    spans512 = template.spans(1, 512, 1)
    scales = (jax.ShapeDtypeStruct((1, 512, 2), jnp.float32),) * 2

    def quantized_decode(query, key, value, k_scale, v_scale):
        return attention_decode.attend(query, key, value, spans512, scales=(k_scale, v_scale))

    q256 = jax.ShapeDtypeStruct((1, 1, 8, 256), jnp.bfloat16)
    k256 = jax.ShapeDtypeStruct((1, 512, 2, 256), jnp.int8)
    found = []
    for generation_name in ("sm80", "sm90"):
        found.append(_row(generation_name, "rotated-decode-32",
                          lambda: (rotated_decode, (rot_q, rot_key, rot_key, angles, angles))))
        found.append(_row(generation_name, "int8-w256-decode",
                          lambda: (quantized_decode, (q256, k256, k256, *scales))))
    q128 = jax.ShapeDtypeStruct((1, 1, 8, 128), jnp.bfloat16)
    for label, stored in (("e4m3fn", jnp.float8_e4m3fn), ("e5m2", jnp.float8_e5m2)):
        k_fp8 = jax.ShapeDtypeStruct((1, 512, 2, 128), stored)
        found.append(_row("sm80", f"fp8-sm80-{label}",
                          lambda ops=(q128, k_fp8, k_fp8, *scales): (quantized_decode, ops)))

    for stages in (2, 3):
        def staged(stages=stages):
            target = generation.gpu_target()
            spans_long = template.spans(1, 4096, 8, causal=False)
            qd = jax.ShapeDtypeStruct((8, 1, 32, 128), jnp.bfloat16)
            kd = jax.ShapeDtypeStruct((8, 4096, 8, 128), jnp.bfloat16)
            work, row_q, row_spans, whole = attention_decode.planned(
                jnp.zeros(qd.shape, qd.dtype), kd, kd, spans_long, template.Hooks())
            assert work is not None, work
            base = work["plain"].config
            config = dataclasses.replace(base, stages=stages)
            op, args = attention_mosaic._forward_call(
                row_q, kd, kd, row_spans, whole, scale=None, natural=False,
                out_dtype=jnp.float32 if work["plain"].slices > 1 else None, masked=True,
                splits=work["plain"].slices, subtracted=True)
            kept = template.Kept.OUTPUT if work["plain"].slices > 1 else template.Kept.NONE
            ba = op.bind(*args, residuals=kept, interpret=False)
            assert op.takes(ba, base, target) and op.takes(ba, config, target), (base, config)
            assert op.resident(ba, config, target) == op.resident(ba, dataclasses.replace(base, stages=2),
                                                                  target)

            def run(*operands):
                with tuning.pinned({attention_mosaic.MosaicForward: config}):
                    return op(*operands, residuals=kept, interpret=False)
            return KernelCase(f"sm90-dec-b8-d128-{stages}stage", lambda: (run, args)), None

        found.append(Row("sm90", f"sm90-dec-b8-d128-{stages}stage", staged))
    return found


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


def _chosen(seen: Sequence) -> list[tuple[attention_mosaic.MosaicForward, attention_mosaic.Tiles]]:
    """Each unscaled Mosaic forward a trace took (`tuning.seen`) and its config, in order."""
    found = []
    for entry in seen:
        op, config = entry.op, entry.config
        if isinstance(op, attention_mosaic.MosaicForward) and isinstance(config, attention_mosaic.Tiles):
            found += [] if op.scaled else [(op, config)]
    return found


def _report_of(record: dict, name: str):
    """`record`'s every kernel report spill-free within a thread's 255 registers, and its one kernel `name`'s
    (`kernel_compile.Report`), within its block's shared and tensor memory."""
    from kernel_compile import Report

    fields = {field.name for field in dataclasses.fields(Report)}
    reports = [Report(**{key: value for key, value in item.items() if key in fields})
               for item in record.get("kernels", ())]
    assert reports and all(r.spilled == 0 and r.registers is not None and r.registers <= 255
                           for r in reports), record
    primary = [r for r in reports if r.kernel == name]
    assert len(primary) == 1, (name, reports)
    assert primary[0].failure(record["limit"], record["tmem_limit"]) is None, primary[0]
    assert primary[0].shared is not None and 0 < primary[0].shared <= record["limit"], primary[0]
    return primary[0]


def _d256_rows() -> list[Row]:
    """Rows 5272, 11965, 11990, 15609: a 256-wide bf16 causal forward (4 rows of 4,096, 8 query heads
    over 2) on an H100 and an A100, inference and training (its output kept), at its derived tiles; an
    H100's inference at the whole width (`columns=None`, two consumers: FA3's ping-pong) in one primary
    launch whose trace calls it once at the call's shapes, its training forward never declined by a
    certification; an A100's 64x64 forward over 128 columns (row 5273)."""
    spans4k = template.spans(4096, 4096, 1, causal=True)
    found = []
    q = jax.ShapeDtypeStruct((4, 4096, 8, 256), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((4, 4096, 2, 256), jnp.bfloat16)
    for generation_name in ("sm90", "sm80"):
        for label, kept in (("infer", template.Kept.NONE), ("train", template.Kept.OUTPUT)):
            def build(generation_name=generation_name, label=label, kept=kept):
                from jax._src.pallas import mpmd

                from dew.nn import programs

                target = generation.gpu_target()
                op, args = attention_mosaic._forward_call(q, k, k, spans4k, None, scale=None,
                                                          natural=attention_mosaic.NATURAL)
                ba = op.bind(*args, residuals=kept, interpret=False)
                whole = None
                if generation_name == "sm90" and kept is template.Kept.NONE:
                    derived = op.derived(ba, target)
                    assert derived is not None and op.takes(ba, derived, target), derived
                    whole = op.completed(ba, dataclasses.replace(
                        derived, consumers=2, columns=None, relaunch_k=None, relaunch_consumers=None,
                        relaunch_columns=None, relaunch_family=None, relaunch_q=None))
                    assert isinstance(whole, attention_mosaic.Tiles) and op.takes(ba, whole, target), whole
                seen: list = []

                def forward(query, key, value):
                    with tuning.seen() as traced, tuning.pinned(
                            {} if whole is None else {attention_mosaic.MosaicForward: whole}):
                        out = attention_mosaic.forward(query, key, value, spans4k, None, residuals=kept)
                    seen[:] = list(traced)
                    return out

                def evidence(traced):
                    return [tuple(tuple(var.aval.shape) for var in eq.invars
                                  if isinstance(var.aval, ShapedArray))
                            for eq in programs.equations(traced.jaxpr.jaxpr)
                            if eq.primitive is mpmd.mpmd_map_p and assembled.kernel_of(
                                eq.params["meshes"][0].kernel_name)[0] == "attention_forward"]

                def judge(record: dict) -> None:
                    _spill_free(record)
                    if whole is None:
                        config = _chosen(seen)[-1][1]
                        assert op.legal(ba, config, target) and op.takes(ba, config, target), config
                        if generation_name == "sm90":
                            for run in runs([record]):
                                assert all(not refused for cert in run.get("certifications", ())
                                           if cert["op"] == "MosaicForward"
                                           for _, _, refused in cert["kernels"].values()), run
                    else:
                        config = whole
                        for run in runs([record]):
                            calls = run["trace_evidence"]
                            assert len(calls) == 1 and q.shape in calls[0] and k.shape in calls[0], calls
                    primary = _report_of(record, "attention_forward" if whole is not None or config.columns
                                         is None else f"attention_forward_columns{config.columns}")
                    assert whole is None or primary.threads == (whole.consumers + 1) * 128, primary
                return (KernelCase(f"{generation_name}-d256-{label}", lambda: (forward, (q, k, k)),
                                   trace_evidence=evidence if whole is not None else None), judge)

            found.append(Row(generation_name, f"d256-{label}", build))

    def c128():
        op, ba, config = _sm80_d256_c128_launchable(generation.gpu_target())
        return KernelCase("sm80-d256-64x64-c128", lambda: op.lowering(ba, config)), None

    found.append(Row("sm80", "d256-64x64-c128", c128))

    return found


def _prescaled_rows() -> list[Row]:
    """Rows 5272, 11789: a 256-wide forward prescaled before its walk (`natural`), on an H100 and a B200."""
    found = []
    spans512 = template.spans(512, 512, 1, causal=True)
    q512 = jax.ShapeDtypeStruct((1, 512, 4, 256), jnp.bfloat16)
    k512 = jax.ShapeDtypeStruct((1, 512, 2, 256), jnp.bfloat16)
    for generation_name in ("sm90", "sm100"):
        def prescaled():
            from dew.nn.kernels.templates import attention_mosaic_program as program

            ops = {name: attention_mosaic._forward_call(q512, k512, k512, spans512, None, scale=scale,
                                                        natural=natural)[0].registered(
                                                            q512, k512, (), template.Kept.NONE)
                   for name, scale, natural in (("folded", None, False), ("scaled", None, True),
                                                ("unit", 1.0, True))}
            assert not ops["folded"].prescaled and ops["folded"].rewalk_prescaled
            assert ops["scaled"].prescaled and not ops["unit"].prescaled
            family = program.bundle(generation.gpu_target().generation, jnp.bfloat16)
            if family.budgets_registers and program.query_swizzle(family) is None:
                tiles = program.Tiles(64, 64, 2, 1, family=family.name)
                regs = {name: dataclasses.replace(registered, width=576, value_width=128).at(
                    family, tiles, peaks=True) for name, registered in ops.items()}
                assert None not in regs.values() and regs["scaled"] > regs["unit"] == regs["folded"], regs

            def forward(query, key, value):
                return attention_mosaic.forward(query, key, value, spans512, None,
                                                residuals=template.Kept.NONE, natural=True)
            return KernelCase("prescaled-d256", lambda: (forward, (q512, k512, k512))), None

        found.append(Row(generation_name, "prescaled-d256", prescaled))
    return found


def _training_tile_rows() -> list[Row]:
    """The split training forward 128 wide on an H100 (2 rows of 2,048, 32 over 8) pinned at 64 x 128,
    two stages and two consumers: `attention_algebra.anchored_step` sums the weights and their narrowed
    copies before its products, so none stays live across them."""
    found = []
    spans2k = template.spans(2048, 2048, 1, causal=True)
    q2k = jax.ShapeDtypeStruct((2, 2048, 32, 128), jnp.bfloat16)
    k2k = jax.ShapeDtypeStruct((2, 2048, 8, 128), jnp.bfloat16)

    def pinned_64x128(query, key, value):
        with _pinned(forward=attention_mosaic.Tiles(64, 128, 2, 2, family="wgmma")):
            return attention_mosaic.forward(query, key, value, spans2k, None, residuals=template.Kept.SPLIT)

    found.append(_row("sm90", "training-64x128", lambda: (pinned_64x128, (q2k, k2k, k2k))))
    return found


def _walked_depth_rows() -> list[Row]:
    """Row 15735: an H100's forward at FlashAttention 3's tiles, its keys stepped at wgmma's own depth
    (`attention_mosaic_program.steps_at_depth`): 256 wide at 64 x 80 and 128 wide at 64 x 176, 64 queries a
    consumer on two, causal over 4,096 tokens, 16 query heads over 4, inference and training (its sums
    split), each a config the derivation takes (`takes`), compiled spilling nothing, unserialized."""
    spans = template.spans(4096, 4096, 1, causal=True)
    found = []
    for width, block_k in ((256, 80), (128, 176)):
        for kept in (template.Kept.NONE, template.Kept.SPLIT):
            def build(width=width, block_k=block_k, kept=kept):
                target = generation.gpu_target()
                query = jax.ShapeDtypeStruct((1, 4096, 16, width), jnp.bfloat16)
                key = jax.ShapeDtypeStruct((1, 4096, 4, width), jnp.bfloat16)
                op, args = attention_mosaic._forward_call(query, key, key, spans, None, scale=None,
                                                          natural=attention_mosaic.NATURAL)
                ba = op.bind(*args, residuals=kept, interpret=False)
                config = op.completed(ba, attention_mosaic.Tiles(64, block_k, 2, 2, family="wgmma"))
                assert op.takes(ba, config, target), config
                return KernelCase(f"fa3-{width}x{block_k}-{kept.name}", lambda: op.lowering(ba, config)), None

            found.append(Row("sm90", f"fa3-{width}x{block_k}-{kept.name.lower()}", build))
    return found


def _qwen_forward_rows() -> list[Row]:
    """Qwen3.5-4B's forward on a B200 (16 query heads over 4, 256 wide, 12,288 tokens, two rows),
    training and inference, at a config one row's call takes too, where a derivation stepping through
    spilling chunk forwards landed on the Ampere family's."""
    tokens = 12288
    found = []
    spans12k = template.spans(tokens, tokens, 2, causal=True)
    q12k = jax.ShapeDtypeStruct((2, tokens, 16, 256), jnp.bfloat16)
    k12k = jax.ShapeDtypeStruct((2, tokens, 4, 256), jnp.bfloat16)
    for kept in (template.Kept.SPLIT, template.Kept.NONE):
        def qwen(kept=kept):
            seen: list = []

            def forward(query, key, value):
                with tuning.seen() as traced:
                    out = attention_mosaic.forward(query, key, value, spans12k, None, residuals=kept)
                seen[:] = list(traced)
                return out

            def judge(record: dict) -> None:
                _spill_free(record)
                one_q = jax.ShapeDtypeStruct((1, tokens, 16, 256), jnp.bfloat16)
                one_k = jax.ShapeDtypeStruct((1, tokens, 4, 256), jnp.bfloat16)
                with generation.assumed("sm100"):
                    op, args = attention_mosaic._forward_call(
                        one_q, one_k, one_k, template.spans(tokens, tokens, 1, causal=True), None, scale=None,
                        natural=attention_mosaic.NATURAL)
                    ba = op.bind(*args, residuals=kept, interpret=False)
                    assert op.takes(ba, _chosen(seen)[-1][1], generation.gpu_target()), _chosen(seen)
            return KernelCase(f"4B-forward-{kept.name}", lambda: (forward, (q12k, k12k, k12k))), judge

        found.append(Row("sm100", f"4B-forward-{kept.name}", qwen))
    return found


def _shared_forward_rows() -> list[Row]:
    """An A100's derived two-consumer shared-KV 64x64 forwards (128 wide at two stages, 256 at one,
    inference and the split sums' training): each consumer its role's rows."""
    spans4k = template.spans(4096, 4096, 1, causal=True)
    found = []
    for width, kept in ((128, template.Kept.NONE), (256, template.Kept.NONE), (256, template.Kept.SPLIT)):
        def shared(width=width, kept=kept):
            target = generation.gpu_target()
            q16 = jax.ShapeDtypeStruct((1, 4096, 16, width), jnp.bfloat16)
            k4 = jax.ShapeDtypeStruct((1, 4096, 4, width), jnp.bfloat16)
            op, args = attention_mosaic._forward_call(q16, k4, k4, spans4k, None, scale=None, natural=False)
            ba = op.bind(*args, residuals=kept, interpret=False)
            config = op.derived(ba, target)
            assert config is not None and op.legal(ba, config, target), config
            family = attention_mosaic.bundle_of(config, jnp.bfloat16, target=target)
            assert config.consumers == family.shared_consumers and config.block_q == family.role_rows, config

            def forward(query, key, value):
                return attention_mosaic.forward(query, key, value, spans4k, None, residuals=kept)
            return (KernelCase(f"c2-d{width}-{kept.name.lower()}", lambda: (forward, (q16, k4, k4))),
                    _spill_free_binaries)

        found.append(Row("sm80", f"c2-d{width}-{kept.name.lower()}", shared))
    return found


def _gated_rows() -> list[Row]:
    """Row 15423: a gated 256-wide causal call (16 over 4, a sigmoid output hook), inference and
    training, on a B200 and a B300, its whole width on tcgen05's chunks with its gate in the epilogue, in
    one primary launch, its prescaled walk holding more registers than its plain one."""
    tokens = 12288
    found = []
    spans12k1 = template.spans(tokens, tokens, 1, causal=True)
    q_gate = jax.ShapeDtypeStruct((1, tokens, 16, 256), jnp.bfloat16)
    k_gate = jax.ShapeDtypeStruct((1, tokens, 4, 256), jnp.bfloat16)
    for generation_name in ("sm100", "sm103"):
        for kept in (template.Kept.NONE, template.Kept.OUTPUT):
            def gated(kept=kept):
                from dew.nn.mixers.attention import gated as gate

                def hooks(side):
                    return template.Hooks(output=Hook(lambda output, side: gate(output, side, "sigmoid"),
                                                      (Side(side, template.Kind.OUTPUT),)))

                target = generation.gpu_target()
                bound = []
                for scaled in (False, True):
                    op, args = attention_mosaic._forward_call(q_gate, k_gate, k_gate, spans12k1,
                                                              hooks(q_gate),
                                                              scale=None, natural=attention_mosaic.NATURAL,
                                                              residuals=kept, scaled=scaled)
                    bound.append((op, op.bind(*args, residuals=kept, interpret=False)))
                config = bound[0][0].derived(bound[0][1], target)
                assert (isinstance(config, attention_mosaic.Tiles) and config.family == "tcgen05.chunks"
                        and config.columns is None), config
                registers = [op.registers(ba, config, target=target) for op, ba in bound]
                assert None not in registers and registers[1] > registers[0], registers

                def forward(query, key, value, side):
                    return attention_mosaic.forward(query, key, value, spans12k1, hooks(side), residuals=kept)
                return (KernelCase(f"d256-gated-{kept.name.lower()}",
                                   lambda: (forward, (q_gate, k_gate, k_gate, q_gate))),
                        functools.partial(_spill_free_binaries, primary="attention_forward"))

            found.append(Row(generation_name, f"d256-gated-{kept.name.lower()}", gated))
    return found


def _ultra_rows() -> list[Row]:
    """Row 16013: a B300's (sm103) placed `tcgen05.rows` inference forwards, causal, full and packed, 128
    and 256 wide, and their `tcgen05.chunks` natural rewalks (pinned at one consumer and the whole width
    with a rewalk of two or one, and at two consumers over 32 columns), their registers above the
    three-warpgroup cliff of 168 (`RegisterModel.moves`)."""
    spans4k = template.spans(4096, 4096, 1, causal=True)
    found = []
    docs = jnp.concatenate([jnp.ones((1, 2048), jnp.int32), jnp.full((1, 2048), 2, jnp.int32)], axis=1)
    forms = {"causal": spans4k, "full": template.spans(4096, 4096, 1, causal=False),
             "spans": template.spans(4096, 4096, 1, causal=True, segment_ids=docs)}
    for label, width, form in (("d128-causal", 128, "causal"), ("d256-causal", 256, "causal"),
                               ("d256-full", 256, "full"), ("d256-spans", 256, "spans")):
        def placed(width=width, form=form, label=label):
            target = generation.gpu_target()
            q16 = jax.ShapeDtypeStruct((1, 4096, 16, width), jnp.bfloat16)
            k4 = jax.ShapeDtypeStruct((1, 4096, 4, width), jnp.bfloat16)
            op, args = attention_mosaic._forward_call(q16, k4, k4, forms[form], None, scale=None,
                                                      natural=False)
            ba = op.bind(*args, residuals=template.Kept.NONE, interpret=False)
            config = op.derived(ba, target)
            assert config is not None and config.family == "tcgen05.rows", (label, config)
            for each in (config, config.relaunch):
                registers = op.registers(ba, each, target=target)
                assert registers is not None and registers > 168, (label, each, registers)

            def forward(query, key, value):
                return attention_mosaic.forward(query, key, value, forms[form], None,
                                                residuals=template.Kept.NONE)
            return KernelCase(f"sm103-{label}", lambda: (forward, (q16, k4, k4))), _spill_free_binaries

        found.append(Row("sm103", label, placed))
    pinned = (("causal", "c1-whole-rc2", 1, None, 2), ("causal", "c1-whole-rc1", 1, None, 1),
              ("causal", "c2-cols32-rc2", 2, 32, 2), ("full", "c1-whole-rc2", 1, None, 2))
    for form, tag, consumers, columns, rewalk in pinned:
        def rewalked(form=form, tag=tag, consumers=consumers, columns=columns, rewalk=rewalk):
            target = generation.gpu_target()
            q16 = jax.ShapeDtypeStruct((1, 4096, 16, 256), jnp.bfloat16)
            k4 = jax.ShapeDtypeStruct((1, 4096, 4, 256), jnp.bfloat16)
            config = attention_mosaic.Tiles(128, 64, 2, consumers, family="tcgen05.rows", columns=columns,
                                            relaunch_family="tcgen05.chunks", relaunch_q=64, relaunch_k=64,
                                            relaunch_consumers=rewalk, relaunch_columns=128,
                                            mode=(False, False))
            op, args = attention_mosaic._forward_call(q16, k4, k4, forms[form], None, scale=None,
                                                      natural=False)
            ba = op.bind(*args, residuals=template.Kept.NONE, interpret=False)
            assert op.legal(ba, config, target), (form, tag, config)
            for each in (config, config.relaunch) if columns is None else (config.relaunch,):
                registers = op.registers(ba, each, target=target)
                assert registers is not None and registers > 168, (form, tag, registers)

            def forward(query, key, value):
                with tuning.pinned({attention_mosaic.MosaicForward: config}):
                    return attention_mosaic.forward(query, key, value, forms[form], None,
                                                    residuals=template.Kept.NONE)
            return (KernelCase(f"sm103-pin-{form}-{tag}", lambda: (forward, (q16, k4, k4))),
                    _spill_free_binaries)

        found.append(Row("sm103", f"pin-{form}-{tag}", rewalked))
    return found




def _deferring_rows() -> list[Row]:
    """An H100's forward deferring its weighted values on two consumers (64 x 128 on three stages at widths 64
    and 128, and 64 x 64 on two at width 256: FlashAttention 3's overlap, `Tiles.ahead`), launched persistent
    by default or a program a query tile, unpaired by default or with paired turns where pinned: certified,
    its warpgroup MMAs not serialized (`mosaic_failures`), where issuing the next logits ahead serialized them
    at width 128 (C7514) and spilled at 64 (C7511)."""
    spans = template.spans(8192, 8192, 1, causal=True)
    found = []
    for label, width, block_k, stages, persistent, turns in (
            ("64", 64, 128, 3, None, None), ("128", 128, 128, 3, None, None),
            ("128-per-tile", 128, 128, 3, False, None), ("128-paired", 128, 128, 3, None, True),
            ("256-s2", 256, 64, 2, None, None)):
        def build(label=label, width=width, block_k=block_k, stages=stages, persistent=persistent,
                  turns=turns):
            query = jax.ShapeDtypeStruct((1, 8192, 32, width), jnp.bfloat16)
            key = jax.ShapeDtypeStruct((1, 8192, 8, width), jnp.bfloat16)
            op, args = attention_mosaic._forward_call(query, key, key, spans, None, scale=None,
                                                      natural=attention_mosaic.NATURAL)
            ba = op.bind(*args, residuals=template.Kept.NONE, interpret=False)
            config = op.completed(ba, attention_mosaic.Tiles(64, block_k, stages, 2, family="wgmma",
                                                             ahead=True, persistent=persistent, turns=turns))
            return KernelCase(f"deferring-{label}", lambda: op.lowering(ba, config)), None

        found.append(Row("sm90", f"deferring-{label}", build))
    return found


def _roofline_rows() -> list[Row]:
    """Row 5272: an H100's compute-bound causal forward (64 and 128 wide, and 256 in one launch) and its fused
    dK/dV backward (its scaled dP and dV products overlapped, `product_with`, and dQ's TMA adds double
    buffered, 128 wide), at their derived tiles, each forward's primary launch among its kernels; and rows
    5535 and 12210: a B200's natural 128 x 64 forward 256 wide, its `tcgen05.rows` registers charging
    `natural_exp` (`forward_registers`), the derivation offering the column split that changes no residency
    (`columns=128`) after the whole tile, which a pin can still take and lower, and no whole 128 x 128 tile
    past shared memory."""
    spans = template.spans(4096, 4096, 2, causal=True)
    found = []

    def forwards(record: dict) -> None:
        _spill_free(record)
        assert any(kernel["kernel"].startswith("attention_forward") for kernel in record["kernels"]), record

    for width in (256, 64, 128):
        heads, kv_heads = (16, 4) if width == 256 else (32, 8)
        q = jax.ShapeDtypeStruct((2, 4096, heads, width), jnp.bfloat16)
        k = jax.ShapeDtypeStruct((2, 4096, kv_heads, width), jnp.bfloat16)

        def forward(query, key, value):
            return attention_mosaic.forward(query, key, value, spans, None, residuals=template.Kept.NONE)

        found.append(_row("sm90", f"roofline-fwd-d{width}",
                          lambda q=q, k=k, forward=forward: (forward, (q, k, k)), forwards, ops="without"))
        if width != 256:
            row = jax.ShapeDtypeStruct((2, heads, 4096), jnp.float32)
            residuals = (row, row, jax.ShapeDtypeStruct((2, heads, 4096), jnp.int32), template.Split(
                jax.ShapeDtypeStruct((2, heads, 4096, width), jnp.float32), row, row, row))
            found.append(Row("sm90", f"roofline-bwd-d{width}",
                             lambda q=q, k=k, residuals=residuals, width=width: (_fast_backward_case(
                                 f"roofline-bwd-d{width}", q, k, spans, residuals), None), ops="without"))

    def natural():
        from dew.nn.kernels.templates.attention_mosaic_registers import forward_registers

        spans1k = template.spans(1024, 1024, 1, causal=True)
        q = jax.ShapeDtypeStruct((1, 1024, 16, 256), jnp.bfloat16)
        k = jax.ShapeDtypeStruct((1, 1024, 4, 256), jnp.bfloat16)
        target = generation.gpu_target()
        tiles_64 = attention_mosaic.Tiles(128, 64, 2, 1, family="tcgen05.rows")
        tiles_128 = attention_mosaic.Tiles(128, 128, 2, 1, family="tcgen05.rows")
        family = attention_mosaic_program.bundle_of(tiles_64, jnp.bfloat16, target=target)
        ops = {}
        for natural in (False, True):
            op, args = attention_mosaic._forward_call(q, k, k, spans1k, None, scale=None, natural=natural)
            ba = op.bind(*args, residuals=template.Kept.NONE, interpret=False)
            registers = forward_registers(family, tiles_64, 256, jnp.bfloat16, residuals=False,
                                          natural=natural)
            assert op.registers(ba, tiles_64, target=target) == registers
            ops[natural] = op, ba, registers
        (op_fold, ba_fold, folded), (op_nat, ba_nat, naturals) = ops[False], ops[True]
        assert naturals > folded, (folded, naturals)
        offered = op_nat.offered(ba_nat, family, target)
        at = {columns: next((index for index, config in enumerate(offered)
                             if (config.block_q, config.block_k, config.columns) == (128, 64, columns)), None)
              for columns in (None, 128)}
        assert at[None] is not None and at[128] is not None and at[None] < at[128], offered
        assert op_fold.staged_bytes(ba_fold, tiles_128, target) > op_fold.program_shared(tiles_128, target)
        assert all((config.block_q, config.block_k, config.columns) != (128, 128, None)
                   for config in op_fold.offered(ba_fold, family, target))

        def forward(query, key, value):
            return attention_mosaic.forward(query, key, value, spans1k, None, natural=True)

        with tuning.pinned({attention_mosaic.MosaicForward: offered[at[128]]}):
            jax.jit(forward).trace(q, k, k).lower(lowering_platforms=("cuda",))
        return KernelCase("natural-128x64", lambda: (forward, (q, k, k))), None

    found.append(Row("sm100", "natural-128x64", natural))
    return found


def _prologue_rows() -> list[Row]:
    """Forwards under query and key prologues over causal tokens:
    - on an H100 at their derived config (Qwen3-8B's 32 heads over 8, 128 wide, 4,096 tokens), each form of
      `test_attention_prologues.PROLOGUES` once but the rotation's (a weight's under training, a narrowed
      weight's under inference, the rotation's in-kernel trigonometry under both), and Qwen3's mixer's
      (`qwen3_hooks`) under the training forward a 16-bit fast call takes: each query prologue fused into
      the kernel (row 15127);
    - on an sm86 two tokens 32 and 64 wide under `rope.rotation_prologue` (`block_q=16`, `m_warps=1`,
      `sliced_columns=32`): 32-wide heads decline the 16-column prologue's fusion before certification
      (`MosaicForward._launch_legal`) and compile through the public route; 64-wide heads fuse the 32-column
      rotation and stage the query tile through `Family.staged` with no optimized store from split-column
      accumulator warps (`attention_mosaic_forward._prologued`, row 5264)."""
    from test_attention_prologues import PROLOGUES, hooks, qwen3_hooks

    from dew.nn.rope import rotation_prologue

    spans = template.spans(4096, 4096, 1, causal=True)
    query = jax.ShapeDtypeStruct((1, 4096, 32, 128), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((1, 4096, 8, 128), jnp.bfloat16)
    weight = jax.ShapeDtypeStruct((1, 128), jnp.float32)
    angles = jax.ShapeDtypeStruct((4096, 64), jnp.float32)
    vector = jax.ShapeDtypeStruct((128,), jnp.float32)

    def fused(make_hooks, kept, operands, *, trig: bool = False):
        def build():
            seen = []

            def check(*args):
                seen.append(attention_mosaic._forward_call(
                    *args[:3], spans, make_hooks(*args[3:]), scale=None, natural=attention_mosaic.NATURAL,
                    residuals=kept)[0])
                return args[0]

            jax.eval_shape(check, *operands)
            assert seen[0].query_mod is not None and (not trig or seen[0].query_trig), seen[0]

            def forward(query, key, value, *args):
                return attention_mosaic.forward(query, key, value, spans, make_hooks(*args), residuals=kept)
            return KernelCase("prologued", lambda: (forward, operands)), None
        return build

    found = [Row("sm90", f"{name}-{kept.name.lower()}", fused(
                 lambda qw, kw, fn=PROLOGUES[name]: hooks(qw, kw, 128, fn), kept,
                 (query, key, key, weight, weight), trig=name == "rotated"))
             for name, kept in (("rotated", template.Kept.SPLIT), ("rotated", template.Kept.NONE),
                                ("weighed", template.Kept.SPLIT), ("rounded", template.Kept.NONE))]
    found.append(Row("sm90", "qwen3-output", fused(
        lambda qw, kw, cos, sin: qwen3_hooks(qw, kw, cos, sin, 4096, 128), template.Kept.OUTPUT,
        (query, key, key, vector, vector, angles, angles))))

    short = template.spans(2, 2, 1, causal=True)
    for width in (32, 64):
        def rotated(width=width):
            query = jax.ShapeDtypeStruct((1, 2, 4, width), jnp.bfloat16)
            key = jax.ShapeDtypeStruct((1, 2, 2, width), jnp.bfloat16)
            turns = jax.ShapeDtypeStruct((2, width // 2), jnp.float32)
            seen = []

            def check(q, k, v, cos, sin):
                seen.append(attention_mosaic._forward_call(
                    q, k, v, short, template.Hooks(query=rotation_prologue(cos, sin, width, 2)), scale=None,
                    natural=attention_mosaic.NATURAL, residuals=template.Kept.NONE)[0])
                return q

            jax.eval_shape(check, query, key, key, turns, turns)
            assert (seen[0].query_mod is None) == (width == 32), seen[0]

            def forward(q, k, v, cos, sin):
                prologue = rotation_prologue(cos, sin, width, 2)
                if width == 32:
                    return scaled_dot_product_attention(q, k, v, causal=True, implementation="template",
                                                        query_prologue=prologue)
                return attention_mosaic.forward(q, k, v, short, template.Hooks(query=prologue),
                                                residuals=template.Kept.NONE)

            def judge(record: dict) -> None:
                _spill_free(record)
                assert record["kernels"], record
            return KernelCase(f"short-rot-{width}", lambda: (forward, (query, key, key, turns, turns))), judge

        found.append(Row("sm86", f"short-rot-{width}", rotated))

    return found


def _runs_rows() -> list[Row]:
    """Forwards over key runs: row 6766, a causal forward over 1, 2 and 3 key runs a query (eight heads 64
    wide over 2 x 2,048 tokens, runs a call's operand) on an H100, no kernel its derivation certifies spilled
    or refused (its runs' union counted, one select an entry, `attention_algebra.seen`; each run's bounds
    priced as the rows its walk holds, `attention_mosaic_registers._runs_bounds`); and an interpreted test's
    runs call in training on an H100's fed rings at 64 x 32 on one consumer."""
    found = []
    q_runs = jax.ShapeDtypeStruct((2, 2048, 8, 64), jnp.bfloat16)

    def over_runs(q, k, v, runs):
        return scaled_dot_product_attention(q, k, v, causal=True, key_runs=runs, implementation="template")

    def certifies_none_spilled(record: dict) -> None:
        _spill_free(record)
        forwards = [cert for cert in record.get("certifications", []) if cert["op"] == "MosaicForward"]
        spilled = {name: kernel for cert in forwards for name, kernel in cert["kernels"].items()
                   if kernel[1] or kernel[2]}
        assert forwards and not spilled, (record["name"], forwards)

    # An interpreted test's runs call (`test_attention_template.RUN_CASES['runs-causal']`) in training on an
    # H100's register-fed rings at 64 x 32 on one consumer, 32 columns, where its scaled natural rewalk holds
    # 255 registers a thread by the hand model (`_held_registers`): every launch compiled spilling nothing.
    from test_attention_template import RUN_CASES

    runs_call = RUN_CASES["runs-causal"]
    run_queries, run_keys = core_geometry(runs_call)
    run_spans = template.spans(run_queries, run_keys, ROWS, **arguments(runs_call))
    run_q = jax.ShapeDtypeStruct((ROWS, run_queries, 2, 64), jnp.bfloat16)
    run_k = jax.ShapeDtypeStruct((ROWS, run_keys, 1, 64), jnp.bfloat16)
    fed = attention_mosaic.Tiles(64, 32, 2, 1, family="mma.sync.fed", relaunch_k=32, relaunch_consumers=1,
                                 relaunch_columns=32, columns=32)

    def fed_runs(query, key, value):
        with _pinned(forward=fed):
            return attention_mosaic.forward(query, key, value, run_spans, None, residuals=template.Kept.SPLIT)

    found.append(_row("sm90", "fed-runs-64x32", lambda: (fed_runs, (run_q, run_k, run_k)),
                      _spill_free_binaries))
    found.extend(_row("sm90", f"{count}-runs", lambda count=count: (
        over_runs, (q_runs, q_runs, q_runs, jax.ShapeDtypeStruct((2, 2048, count, 2), jnp.int32))),
        certifies_none_spilled, ops="without") for count in (1, 2, 3))
    return found


def _fast_backward_case(name: str, q, k, spans, shapes, config=None) -> KernelCase:
    """The fast-form Mosaic backward's case, at `config` where given (pinned), else the derived one."""
    def backward(query, key, value, dout, residuals):
        with tuning.pinned({attention_mosaic.MosaicBackward: config} if config is not None else {}):
            grads = attention_mosaic.backward(query, key, value, spans, None, dout,
                                              residuals=residuals, accurate=False)
        return grads.query, grads.key, grads.value

    return KernelCase(name, lambda: (backward, (q, k, k, q, shapes)))


def _shapes(query) -> tuple:
    """The abstract training residuals of a call whose query is `query`."""
    return jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype), _residuals(query.shape))


def _deepened_rows() -> list[Row]:
    """Row 5272: Qwen3-8B's fused backward 128 wide (2 rows of 4,096, 32 query heads over 8) deepens its
    ring past two stages wherever a third holds without losing multiprocessor residency (always on an
    H100; on an A100 its 64 x 32 c2 keeps its coalesced fp32 add staging at two stages)."""
    spans4k = template.spans(4096, 4096, 1, causal=True)
    found = []
    for generation_name in ("sm90", "sm80"):
        def deepened(generation_name=generation_name):
            target = generation.gpu_target()
            q = jax.ShapeDtypeStruct((2, 4096, 32, 128), jnp.bfloat16)
            k = jax.ShapeDtypeStruct((2, 4096, 8, 128), jnp.bfloat16)
            op, args = attention_mosaic._backward_call(q, k, k, spans4k, None, q, residuals=_shapes(q),
                                                       scale=None, natural=attention_mosaic.NATURAL,
                                                       accurate=False)
            ba = op.bind(*args, interpret=False)
            config = next(config for config in op.candidates(ba, target) if config.fused)
            assert op.takes(ba, config, target), config
            shallow = dataclasses.replace(config, stages=2)
            deep = op._deepened(ba, shallow, target)
            assert op.takes(ba, deep, target) and op.resident(ba, deep, target) == op.resident(ba, shallow,
                                                                                               target)
            third = dataclasses.replace(shallow, stages=3)
            if generation_name == "sm90" or (op.takes(ba, third, target)
                                             and op.resident(ba, third, target) == op.resident(ba, shallow,
                                                                                               target)):
                assert deep.stages >= third.stages, (shallow, deep, config)
            else:
                assert deep.stages == shallow.stages, (shallow, deep, config)
            return _fast_backward_case("fused-d128-3stage", q, k, spans4k, _shapes(q), config), None

        found.append(Row(generation_name, "fused-d128-3stage", deepened))
    return found


def _walked_rows() -> list[Row]:
    """Qwen3.5-4B's heads (16 over 4, 12,288 causal tokens) 128 and 256 wide on a B200: the call has a
    backward whose launches tcgen05's walked placements take (`MosaicBackward.walked`, row 4839), and its
    training step pinned there compiles (dQ on mma.sync held 340 registers at 256, past a thread's 248)."""
    found = []
    tokens = 12288
    spans12k = template.spans(tokens, tokens, 1, causal=True)
    for width in (128, 256):
        def walked(width=width):
            query = jax.ShapeDtypeStruct((1, tokens, 16, width), jnp.bfloat16)
            key = jax.ShapeDtypeStruct((1, tokens, 4, width), jnp.bfloat16)

            def trained(query, key, value):
                return attention_mosaic.forward(query, key, value, spans12k, None,
                                                residuals=template.Kept.SPLIT)

            _, *residuals = jax.eval_shape(trained, query, key, key)
            op, args = attention_mosaic._backward_call(query, key, key, spans12k, None, query,
                                                       tuple(residuals),
                                                       scale=None, natural=attention_mosaic.NATURAL,
                                                       accurate=attention_mosaic.ACCURATE)
            config = op.walked(op.bind(*args, interpret=False), generation.gpu_target())
            assert config is not None, width

            def step(query, key, value, dout):
                with tuning.pinned({attention_mosaic.MosaicBackward: config}):
                    _, *res = trained(query, key, value)
                    return attention_mosaic.backward(query, key, value, spans12k, None, dout,
                                                     residuals=tuple(res))
            return KernelCase(f"4B-step-{width}", lambda: (step, (query, key, key, query))), None

        found.append(Row("sm100", f"4B-step-{width}", walked))
    return found


def _fed_rows() -> list[Row]:
    """Consumer Blackwell (`sm120`, 99 KiB) searches `fewer_rows` on its fed fused layouts: 128 wide
    derives a two-consumer fused backward, 256 a one-launch (`columns=1`) two-consumer shared-keys one,
    not four launches of `columns=2`."""
    spans4k = template.spans(4096, 4096, 1, causal=True)
    found = []
    for width in (128, 256):
        def fed(width=width):
            target = generation.gpu_target()
            q = jax.ShapeDtypeStruct((1, 4096, 16, width), jnp.bfloat16)
            k = jax.ShapeDtypeStruct((1, 4096, 4, width), jnp.bfloat16)
            op, args = attention_mosaic._backward_call(q, k, k, spans4k, None, q, residuals=_shapes(q),
                                                       scale=None, natural=attention_mosaic.NATURAL,
                                                       accurate=False)
            ba = op.bind(*args, interpret=False)
            config = op.derived(ba, target)
            assert (config is not None and config.fused and config.columns == 1
                    and op.legal(ba, config, target)), config
            family = attention_mosaic.bundle_of(config, jnp.bfloat16, target=target)
            assert config.consumers == family.consumers, config
            assert width != 256 or config.shared_keys, config
            return (_fast_backward_case(f"sm120-fused-d{width}", q, k, spans4k, _shapes(q), config),
                    _spill_free_binaries)

        found.append(Row("sm120", f"fused-d{width}", fed))
    return found


def _shared_keys_rows() -> list[Row]:
    """An H100's shared-keys backward 256 wide with chunked fp32 dQ adds stages a one-slot `douts` stream
    beside its queries', so its freed shared memory holds a three-buffer `out_smem` ring (`(2, 3, 64,
    32)`), dense (GQA 16:4, 2 x 4,096) and over four packed documents (rows 12844, 15735); and an A100's
    causal shared-keys backward 256 wide pinned at 64 x 64 over one stage (row 15721): its consumers in
    one walk keep each cross-consumer barrier at one site, no whole and masked copy a role."""
    spans4k = template.spans(4096, 4096, 1, causal=True)
    found = []
    q_dense = jax.ShapeDtypeStruct((2, 4096, 16, 256), jnp.bfloat16)
    k_dense = jax.ShapeDtypeStruct((2, 4096, 4, 256), jnp.bfloat16)
    ids = np.repeat(np.arange(1, 5, dtype=np.int32), 1024)[None]
    spans_packed = template.spans(4096, 4096, 1, causal=True, segment_ids=jnp.asarray(ids))
    q_packed = jax.ShapeDtypeStruct((1, 4096, 16, 256), jnp.bfloat16)
    k_packed = jax.ShapeDtypeStruct((1, 4096, 4, 256), jnp.bfloat16)

    def ringed():
        from dew.nn import programs

        case = _fast_backward_case("d256-coop", q_dense, k_dense, spans4k, _shapes(q_dense))
        backward, operands = case.call()
        staged = {(tuple(inner.shape), inner.dtype)
                  for eq in programs.equations(jax.make_jaxpr(backward)(*operands).jaxpr)
                  if eq.primitive.name == "run_scoped"
                  for var in eq.params["jaxpr"].invars[len(eq.invars):]
                  if (inner := getattr(var.aval, "inner_aval", None)) is not None and hasattr(inner, "shape")}
        for shape, dtype in (((2, 3, 64, 32), jnp.float32), ((1, 64, 256), jnp.bfloat16),
                             ((2, 64, 256), jnp.bfloat16)):
            assert (shape, jnp.dtype(dtype)) in staged, staged
        return case, functools.partial(_spill_free_binaries, carries="attention_dkv_shared")

    found.append(Row("sm90", "d256-coop", ringed, ops="without"))
    found.append(_row("sm90", "d256-packed",
                      lambda: (_training_attention(spans_packed), (q_packed, k_packed, k_packed, q_packed)),
                      functools.partial(_spill_free_binaries, carries="attention_dkv_shared"), ops="without"))

    spans1k = template.spans(1024, 1024, 1, causal=True)
    q1k = jax.ShapeDtypeStruct((1, 1024, 16, 256), jnp.bfloat16)
    k1k = jax.ShapeDtypeStruct((1, 1024, 4, 256), jnp.bfloat16)
    shared_keys = attention_mosaic.BackwardTiles(64, 64, 1, 2, fused=True, shared_keys=True,
                                                 family="mma.sync")
    found.append(Row("sm80", "causal-64x64s1", lambda: (
        _fast_backward_case("causal-64x64s1", q1k, k1k, spans1k, _shapes(q1k), shared_keys),
        functools.partial(_spill_free_binaries, carries="attention_dkv_shared"))))
    return found


def _unit_axis_rows() -> list[Row]:
    """A score hook forming a unit column (`q_pos[:, :1]`) or a unit row (`k_pos[:1, :]`, which Mosaic
    GPU selects by a reduction across warps, its scratch its warpgroups reserve, ledger 1428), its
    training forward and backward on an H100. The two hooks, one function a loop defined apart from its
    `axis` default, and two lambdas begun on one line apart from a constant, each compile as their own
    kernels: a held launch's kernels named by its form read a local function by its name alone, so each
    pair took one name and the second was refused as the first launch's (row 14179's check, a graded run on
    1f1b804059)."""
    spans256 = template.spans(256, 256, 1, causal=True)
    q256 = jax.ShapeDtypeStruct((1, 256, 4, 128), jnp.bfloat16)
    k256 = jax.ShapeDtypeStruct((1, 256, 2, 128), jnp.bfloat16)
    mods = {}
    for axis in (0, 1):
        def unit_axis(s, q_pos, k_pos, *, axis=axis):
            return s + 0.01 * (q_pos[:, :1] if axis == 0 else k_pos[:1, :]).astype(s.dtype)

        mods[f"step-axis{axis}"] = unit_axis
    mods["near"], mods["far"] = lambda s, q, k: s + 0.01 * q[:, :1], lambda s, q, k: s + 0.02 * q[:, :1]

    def within_shared(record: dict) -> None:
        assert not failures([record]), "\n".join(failures([record]))

    found = []
    for name, score_mod in mods.items():
        def step(query, key, value, dout, *, score_mod=score_mod):
            hooks = template.Hooks(score=Hook(score_mod))
            residuals = attention_mosaic.forward(query, key, value, spans256, hooks,
                                                 residuals=template.Kept.SPLIT)[1:]
            grads = attention_mosaic.backward(query, key, value, spans256, hooks, dout, residuals=residuals)
            return grads.query, grads.key, grads.value

        found.append(_row("sm90", name, lambda step=step: (step, (q256, k256, k256, q256)), within_shared))
    return found


def _wide_output_rows() -> list[Row]:
    """256-wide bf16 H100 forwards writing fp32 outputs (`Kept.OUTPUT` direct, a differentiated `tanh` and a
    sigmoid-gated `attention_route.attend` keeping their output and rows alike, and a sigmoid-gated inference)
    chunk their epilogue stage (`Family.stores_chunks`) to derive a single whole-width two-consumer launch,
    and take `_rarely_settled`'s row-reciprocal multiply on the common path, not division element by
    element: a 64 x 256 tile's emitted exponentials are its softmax's and its rows' reciprocals, fewer
    than its 64 x 256 elements, hooked or not."""
    from dew.nn import programs
    from dew.nn.kernels.templates import emission
    from dew.nn.mixers.attention import _gate_of

    spans = template.spans(4096, 4096, 1, causal=True)
    query = jax.ShapeDtypeStruct((1, 4096, 16, 256), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((1, 4096, 4, 256), jnp.bfloat16)
    gate_fn = _gate_of("sigmoid")

    def tanh_training(query, key, value):
        hooks = template.Hooks(output=Hook(jnp.tanh))
        return jax.vjp(lambda q, k, v: attention_route.attend(q, k, v, spans, hooks), query, key, value)[0]

    def direct_fp32(query, key, value):
        return attention_mosaic.forward(query, key, value, spans, None, out_dtype=jnp.float32,
                                        residuals=template.Kept.OUTPUT)

    def gated_training(query, key, value, gate):
        def attended(q, k, v, g):
            hooks = template.Hooks(output=Hook(gate_fn, (Side(g, template.Kind.OUTPUT),)))
            return attention_route.attend(q, k, v, spans, hooks)
        out, pullback = jax.vjp(attended, query, key, value, gate)
        return out, jax.tree.leaves(pullback)

    def gated_infer(query, key, value, gate):
        return attention_mosaic.forward(query, key, value, spans, template.Hooks(
            output=Hook(gate_fn, (Side(gate, template.Kind.OUTPUT),))))

    def whole_width(call, operands, *, fp32: bool, exponentials: bool = False):
        def build():
            small = jax.ShapeDtypeStruct((1, 64, 1, 256), jnp.bfloat16)
            for hooked in (False, True) if exponentials else ():
                def forward(q, k, v, *side, hooked=hooked):
                    hooks = (template.Hooks(output=Hook(lambda out, scale: out * scale,
                                                        (Side(side[0], template.Kind.OUTPUT),)))
                             if hooked else None)
                    return attention_mosaic.forward(q, k, v, template.spans(64, 64, 1), hooks)

                traced = jax.make_jaxpr(forward)(small, small, small, *(small,) * hooked).jaxpr
                work = next(w for eq in programs.equations(traced) if eq.primitive in programs.NATIVE_KERNELS
                            and (w := emission.work_of(eq)) is not None)
                assert work.exponentials < 64 * 256, (hooked, work.exponentials)
            seen: list = []

            def traced_call(*args):
                with tuning.seen() as taken:
                    out = call(*args)
                seen[:] = [(op.out_dtype, config) for op, config in _chosen(list(taken))]
                return out

            def judge(record: dict) -> None:
                _spill_free(record)
                assert seen and all(config.columns is None and config.consumers == 2
                                    and (not fp32 or out_dtype == "float32")
                                    for out_dtype, config in seen), seen
            return KernelCase(call.__name__, lambda: (traced_call, operands)), judge
        return build

    return [Row("sm90", "tanh-training",
                whole_width(tanh_training, (query, key, key), fp32=True, exponentials=True), ops="without"),
            Row("sm90", "direct-fp32", whole_width(direct_fp32, (query, key, key), fp32=False),
                ops="without"),
            Row("sm90", "gated-training", whole_width(gated_training, (query, key, key, query), fp32=False),
                ops="without"),
            _row("sm90", "d256-gated-rare", lambda: (gated_infer, (query, key, key, query)), ops="without")]


def _short_rows() -> list[Row]:
    """A bf16 training step's template attention over fewer tokens (16 and 32) than a role's 64 rows, four
    query heads over two 32 wide, on an A100, its backward one launch or, under --xla_gpu_deterministic_ops,
    two: a backward's tiles hold a role's rows of keys however few the call's
    (`attention_mosaic_derivation._role_rows`), where a forward's few-query tile (`query_rows`) under 64 query
    rows lowered in neither launch ("Cannot cast to layout" of 16 key rows to a consumer's 64; at 32 the one
    launch's "cannot relayout"; row 5326)."""
    found = []
    for tokens in (16, 32):
        query = jax.ShapeDtypeStruct((8, tokens, 4, 32), jnp.bfloat16)
        key = jax.ShapeDtypeStruct((8, tokens, 2, 32), jnp.bfloat16)
        found += [_row("sm80", f"short-step-{tokens}-{ops}",
                       lambda operands=(query, key, key): (_template_step, operands), ops=ops, models={})
                  for ops in ("lane", "with")]
    return found


COMPILE_ROWS: list[Row] = [*_forward_rows(), *_backward_rows(), *_decode_rows(), *_edge_decode_rows(),
                   *_d256_rows(), *_prescaled_rows(), *_training_tile_rows(), *_walked_depth_rows(),
                   *_qwen_forward_rows(), *_shared_forward_rows(), *_gated_rows(), *_ultra_rows(),
                   *_deferring_rows(), *_roofline_rows(), *_prologue_rows(), *_runs_rows(),
                   *_deepened_rows(), *_walked_rows(), *_fed_rows(), *_shared_keys_rows(),
                   *_unit_axis_rows(), *_wide_output_rows(), *_short_rows()]
"""Every row of the compile flow (`Row`), built as the flow compiles it: one list, so a program two rows
compile is assembled once in their batch and judged by each."""


ROW_BATCH = 6
"""The most rows one batch compiles: a batch is a test of its own, its compile-only session's setup and its
programs' derivations shared by its rows."""


def _row_batches() -> list[tuple[str, str, str, tuple[Row, ...]]]:
    """`COMPILE_ROWS` grouped by GPU and deterministic-ops flags, in their order, at most `ROW_BATCH` a
    batch: its GPU, its flags, its label and its rows."""
    grouped: dict[tuple[str, str], list[Row]] = {}
    for row in COMPILE_ROWS:
        grouped.setdefault((row.generation, row.ops), []).append(row)
    return [(generation_name, ops, f"{generation_name}-{ops}-{start // ROW_BATCH}",
             tuple(rows[start:start + ROW_BATCH]))
            for (generation_name, ops), rows in grouped.items() for start in range(0, len(rows), ROW_BATCH)]


ROW_BATCHES = _row_batches()


@COMPILES_ON_CPU
@pytest.mark.parametrize(("generation_name", "ops", "rows"), [batch[:2] + batch[3:] for batch in ROW_BATCHES],
                         ids=[label for _, _, label, _ in ROW_BATCHES])
def test_each_launch_compiles_within_its_resources(generation_name, ops, rows, request):
    """Each row's program (`Row`: the gates' forward, backward and decode cells, and each wide or edge launch
    its typed facts held) lowered and compiled by ptxas for `generation_name` on this CPU
    (tests/kernel_compile.py), the batch's rows in one compile-only session, and judged: every launch within
    its shared memory and spilling nothing unless the row's judge says otherwise."""
    if ops != "lane":
        request.getfixturevalue(f"{ops}_deterministic_ops")
    with generation.assumed(generation_name):
        built = [row.build() for row in rows]
        found = compile_mosaic_kernels([case for case, _ in built], generation_name)
    for (_, judge), record in zip(built, found, strict=True):
        (judge or _spill_free)(record)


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


@lowers("sm90")
def test_the_training_forward_under_a_row_indexed_hook_lowers_for_an_h100():
    """The training forward under a row-indexed hook lowers for an H100 over documents in a window at the GPU
    cells' head widths (64 and 128), in both folded and natural forms: its unit column of its query places
    found no layout beside the walk's split on mma.sync (row 5279). Every other hook's training forward is
    the forward gate's (`FORWARD_GATE`), compiled."""
    case = CASES["causal-documents-window"]
    queries, keys = core_geometry(case)
    spans = template.spans(queries, keys, ROWS, **arguments(case))
    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")
    with generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh):
        for width in (64, 128):
            q = jax.ShapeDtypeStruct((ROWS, queries, 4, width), jnp.bfloat16)
            kv = jax.ShapeDtypeStruct((ROWS, keys, 2, width), jnp.bfloat16)
            for hooks in ("none", "row-indexed"):
                score_mod, kinds, draw_hooks = score_hooks(SCORE_HOOKS[hooks], queries, keys, width)
                params, initial = jax.eval_shape(draw_hooks, 0)

                def trained(q, k, v, params, initial, *, score_mod=score_mod, kinds=kinds):
                    sides = tuple(Side(value, kind) for value, kind in zip(params, kinds, strict=True))
                    hooked = template.Hooks(score=Hook(score_mod, sides), initial=initial)
                    return tuple(attention_mosaic.forward(q, k, v, spans, hooked, natural=natural,
                                                          residuals=template.Kept.SPLIT)
                                 for natural in (False, True))

                jax.jit(trained).trace(q, kv, kv, params, initial).lower(lowering_platforms=("cuda",))


def test_an_a100_d128_and_d256_forward_use_whole_row_warps_and_high_residency():
    """An A100's 64x64 forward at width 128 keeps four warps along rows (no relay or cross-warp softmax)
    and omits unused vector staging (`CpAsync.stages_vectors`), fitting two resident programs per SM
    spill-free (compiled in `FORWARD_GATE`); width 256 at columns=128 caps its natural rewalk at columns=128
    (compiled spill-free as `_d256_rows`' `d256-64x64-c128`; rows 5272,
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
