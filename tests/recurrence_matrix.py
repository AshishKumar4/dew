"""The recurrence's check-1 matrix (tests/kernel_matrix.py): the chunked recurrence's training step on par
with the upstream's, through each kernel its routes name.

Its cells run generation.CHOICES' `gated_delta_rule` and `ssd`. Each takes the chunked op
(`recurrence_chunk.chunk`) of a form, forward and backward in one program as a layer's training step takes
them, with the kernel the cell names (`generation.chosen`):
- the recurrence template ('mosaic_gpu');
- the portable math ('xla', the template's plain-JAX mainloop).

Its output, final memory and every operand's gradient are held to its family's independent oracle at the
cell's dtype (check 1; docs/design/testing.md, kernel-templates.md 9), the recurrence a token at a time in
float64 the truth: the upstream's own code where the family has a release (fla's for the delta rule's forms,
mamba_ssm's for the rated scan, `FORM_RELEASES`), live in
the GPU tier's reference interpreters (`DEW_FLA_PYTHON`'s, `DEW_MAMBA_PYTHON`'s), else the recurrence a token
at a time. Dew's own chunk math is no cell's reference: a cell's distance from it is reported beside the
verdict, with the forms the call took. What a kernel serves is the route's own: the step traced under the
cell's generation, its selectors deciding (`recurrence_chunk.port_kernel`, `scan_kernel`), a named kernel
insisting on the call and refusing what it does not take (`KernelRefused`).
"""

import contextlib
import dataclasses
import functools
import json
import os
from collections.abc import Mapping
from pathlib import Path

import generation_support
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tier_wire
from delta_rule_support import fla_layer_side
from gpu_flow import cell
from kernel_matrix import AXES
from reference_error import (
    FEWEST_SEEDS,
    assert_as_exact,
    indexed_recording,
    recorded_names,
    recording,
    with_gradients,
)
from ssd_support import MAMBA_SSM, mamba_side
from test_recurrence_chunk import (
    FORMED,
    LENGTH,
    PACKED_DOCUMENTS,
    VALUE_HEADS,
    against_the_portable_math,
    chunk_on,
    draw,
    hosted,
    marked,
    oracle,
    release,
    token_by_token,
)
from upstream_support import upstream_arm

from dew.nn.kernels import generation, recurrence, recurrence_chunk
from dew.nn.kernels.selection import KernelRefused
from dew.parity import MOST_SEEDS
from dew.parity_stages import REDRAW

FORMS = {"gated delta net": FORMED[0], "kimi delta attention": FORMED[2], "write gate": FORMED[1],
         "rated scan": FORMED[4]}
"""Each `form` axis value's hooks (test_recurrence_chunk's): Qwen3.5's gated delta net (its gates and l2
norm), Kimi Linear's decay a key dimension with its output norm, a step write gate without the delta rule,
and Mamba-2's rated scan with its skip."""

OPS = {op.choice: op for op in (recurrence_chunk.GATED_DELTA, recurrence_chunk.SCAN)}
"""The chunked op's selectors by their choice's name, each declaring its kernels."""

CHOICES = frozenset(OPS)
"""The generation.CHOICES entries the family's cells run (row 184): the chunked op's selectors'."""

KERNELS = {choice: frozenset(kernel.name for kernel in op.kernels) for choice, op in OPS.items()}
"""The kernels each choice's cells run under test (row 4513), its selector's every kernel, each taken by its
route (the cell asserts it): a kernel added to an op is the matrix's without a second edit."""

FLA_LAYERS = {"gated delta net": "gdn", "kimi delta attention": "kda"}
"""fla's own layer each delta rule form is (`delta_rule_support.FLA_LAYER_SIDE`): Qwen3.5's gated delta net
and Kimi Linear's."""

FORM_RELEASES = {form: found for form, hooks in FORMS.items() if (found := release(hooks)) is not None}
"""The upstream library each form's family has a release of (`test_recurrence_chunk.release`): fla's layers
for the delta rule's forms, mamba_ssm's scan for Mamba-2's rated scan; the step write gate's form has
none."""


def _fla(named: dict[str, str], leaves: dict, cotangents: tuple, starts) -> dict:
    """fla's own layer of `named`'s form on stacked draws (`FLA_LAYERS`, `fla_layer_side`)."""
    hooks = FORMS[named["form"]]
    return fla_layer_side(FLA_LAYERS[named["form"]], leaves, cotangents, starts, jnp.dtype(named["dtype"]),
                          epsilon=0.0 if hooks.output is None else hooks.output.epsilon)


def _mamba(named: dict[str, str], leaves: dict, cotangents: tuple, starts) -> dict:
    """mamba_ssm's own scan on stacked draws (`mamba_side`), in the chunks the cell's call takes."""
    del named
    return mamba_side(leaves, cotangents, starts, recurrence.CHUNK_SIZE)


UPSTREAMS = {"fla": _fla, "mamba_ssm": _mamba}
"""Each upstream library a form's family has a release of (`FORM_RELEASES`), run on a cell's stacked draws in
its GPU tier reference interpreter."""

RECORDED = {"fla": Path(__file__).resolve().parent / "fixtures" / "fla" / "matrix_seeded.npz",
            "mamba_ssm": Path(__file__).resolve().parent / "fixtures" / "mamba2" / "matrix_seeded.npz"}
"""Each upstream's recording of the cells a host without its GPU tier reference judges (a CPU lane's
interpreted cells; tools/matrix_reference.py), the same upstream at its pinned release as a live run's."""

INTERPRETERS = {"fla": "DEW_FLA_PYTHON", "mamba_ssm": "DEW_MAMBA_PYTHON"}
"""The variable naming each upstream's GPU tier reference interpreter, where a host holds one."""


def tier_release(upstream: str) -> str:
    """The release of `upstream` its GPU tier's reference interpreter runs, which a recording of it states
    and is held to (`_on_par_recorded`; tools/matrix_reference.py refuses to record another): fla-core's
    cohort pin (tools/reference_releases.py), mamba_ssm's release wheel (`ssd_support.MAMBA_SSM`), not its
    cohort's git pin (row 12216)."""
    from tool_support import load

    if upstream == "mamba_ssm":
        return MAMBA_SSM
    return load("reference_releases").RELEASES[upstream][f"{upstream}-core"]

UPSTREAM_SEEDS = 8 * MOST_SEEDS
"""The most of a cell's seeds its upstream runs (`_upstream`): every seed a sizing reads (`seeds_for`'s
reference against itself reads four times its count, from offsets past it)."""



def _op(hooks) -> generation.Choice:
    """The choice a form's call takes its kernel from: the rated scan's (`recurrence_chunk.SCAN`) or the
    delta rule's (`GATED_DELTA`)."""
    op = recurrence_chunk.SCAN if hooks.rated and not hooks.delta else recurrence_chunk.GATED_DELTA
    return op.choice




PARAMETER_HEADS = 16
"""The value heads an fp32 cell and a TPU cell draw (`_drawn`): its per-head parameters' gradients (a
gate's `log_a` and `bias`, a rate) an element a head, which at the draw's two left three fp32 cells' paired
ratios unresolved within 512 seeds (M-JS-75d), and a v6e's bf16 rated scan's rate's its reference against
itself (M-JS-298); a GPU's 16-bit cell's rounding resolves at two."""


MODEL_WIDTHS = {"Qwen3.5-27B": {"key_heads": 16, "value_heads": 48, "key_width": 128, "value_width": 128,
                                "length": 256, "rows": 1}}
"""A model's gated delta net widths a cell may draw at (`_drawn`'s `widths`): Qwen3.5-27B's 16 key heads
and 48 value heads of 128 (tools/benchmark_recurrence.py's shape, its fixture's config.json) over 256
tokens, four of its template's chunks, one row. Its float64 truth a token at a time keeps a memory a token
walked whole: two rows over 1,024 tokens asked 40.37 GiB of an A100's 40 (row 13580); walked in segments
(`_truth`, `_segmented`), a memory a segment."""


def _drawn(case: dict[str, str], seed: int):
    """`case`'s operands from `seed` (`draw`, its queries, keys and values and write gate in the case's
    dtype; an fp32 cell's and a TPU cell's over `PARAMETER_HEADS` value heads; a case naming `widths` at a
    model's, `MODEL_WIDTHS`) and fp32 cotangents of its output and final memory."""
    hooks = FORMS[case["form"]]
    heads = PARAMETER_HEADS if case["dtype"] == "float32" or case["kernel"] == "tpu" else VALUE_HEADS
    widths = MODEL_WIDTHS[case["widths"]] if "widths" in case else {"value_heads": heads}
    (operands,) = draw(hooks, packed=case["documents"] == "packed", seed=seed, **widths)
    narrow = jnp.dtype(case["dtype"])
    operands = dataclasses.replace(operands, starts=None, **{
        name: getattr(operands, name).astype(narrow) for name in ("query", "key", "value", "beta")
        if getattr(operands, name) is not None})
    batch, length, heads, width = operands.value.shape
    # Host NumPy's, as the operands are (`hosted`): a recording's draws digest alike on any host.
    normal = np.random.default_rng([seed, 101]).standard_normal
    return operands, (hosted(normal((batch, length, heads, width))),
                      hosted(normal((batch, heads, operands.key.shape[-1], width))))


def _inputs(case: dict[str, str], seed: int) -> dict[str, np.ndarray]:
    """`case`'s draw at `seed` (`_drawn`) as a recording reads it: its operands' arrays by name (a static
    field, `Chunk.held`, no operand) and its cotangents (`d_out`, `d_final`), host arrays."""
    operands, (d_out, d_final) = _drawn(case, seed)
    arrays = jax.tree_util.tree_leaves_with_path(operands)
    return {**{path[0].name: np.asarray(value) for path, value in arrays},
            "d_out": np.asarray(d_out), "d_final": np.asarray(d_final)}


def _split(case: dict[str, str], inputs: dict) -> tuple:
    """A recording's draw (`_inputs`) as `case`'s step takes it: its operands and cotangents."""
    operands = dataclasses.replace(_drawn(case, 0)[0], **{name: jnp.asarray(value) for name, value in
                                                          inputs.items() if name not in ("d_out", "d_final")})
    return operands, (jnp.asarray(inputs["d_out"]), jnp.asarray(inputs["d_final"]))


def _leaves(results) -> dict:
    """A step's results (`_step`'s output, final memory and operand gradients) by the names a recording keeps
    them under: `out`, `final` and `d_<operand>`."""
    (out, final), grads = results
    return {"out": out, "final": final, **{f"d_{path[0].name}": value for path, value in
                                            jax.tree_util.tree_leaves_with_path(grads)}}


def _starts(case: dict[str, str]):
    """`case`'s documents' first tokens (`draw`'s, `PACKED_DOCUMENTS`, the same for every seed), None for one
    sequence: the host's NumPy marks, which place nothing on a device before a site (row 7868)."""
    if case["documents"] != "packed":
        return None
    return marked(PACKED_DOCUMENTS, LENGTH)


def _step(case: dict[str, str], kernel: str):
    """`case`'s training step through the chunked op on `kernel`: the output and final memory, and every
    operand's gradient under their cotangents (`with_gradients`)."""
    hooks, starts = FORMS[case["form"]], _starts(case)

    def ours(operands):
        return _wide(chunk_on(kernel, hooks, dataclasses.replace(operands, starts=starts)))

    return with_gradients(ours)


def _wide(results):
    """A call's output and final memory in at least fp32, as its cotangents are drawn (float64 in the truth,
    which widens them): the cast's pullback rounds them to the call's own dtypes."""
    return jax.tree.map(lambda x: x.astype(jnp.promote_types(x.dtype, jnp.float32)), results)


@functools.cache
def _routed(case: tuple[tuple[str, str], ...], kernel: str) -> frozenset | None:
    """The routes (`generation.routes`: choice and kernel) `case`'s training step on `kernel` takes under its
    generation, traced (`jax.eval_shape`), the route's own selectors deciding; None where a named kernel
    refuses it (`KernelRefused`)."""
    named = dict(case)
    traced = False
    # A named kernel refusing the call serves it not: no routes.
    with generation.assumed(named["generation"]), generation.routes() as found, \
            contextlib.suppress(KernelRefused):
        jax.eval_shape(_step(named, kernel), *_drawn(named, 0))
        traced = True
    return frozenset((route.choice, route.kernel) for route in found) if traced else None


def _reference(case: dict[str, str]) -> str:
    """`case`'s family's independent oracle at its dtype: the upstream's own code (`upstream <library>`,
    `UPSTREAMS`) where its form's family has a release the run's declaration admits for the dtype
    (`test_recurrence_chunk.oracle`), whatever kernel the cell names; else the recurrence a token at a time
    ('token': a step write gate's form, which no release runs, and a call declared above what the release
    computes, testing.md). Taken from whether Dew's port routed the call, a released family's cell would have
    dropped its upstream wherever the port refused for any other reason (row 6150)."""
    found = oracle(FORMS[case["form"]], case["dtype"])
    return "token" if found is None else f"upstream {found}"


def supported(case: dict[str, str]) -> bool:
    """Whether the route serves `case` (tests/kernel_matrix.py): its kernel takes the case's training call
    (`_routed`, the route's own selectors: not refused, nor handed to another kernel); a kernel of another
    op's (`KERNELS`) is none of its form's."""
    if case["kernel"] not in KERNELS[_op(FORMS[case["form"]])]:
        return False
    taken = _routed(tuple(case.items()), case["kernel"])
    return taken is not None and any(kernel == case["kernel"] for _, kernel in taken)


CASES = (
    ('sm90', 'gated delta net', 'mosaic_gpu', 'bfloat16', 'one'),
    ('sm90', 'rated scan', 'pallas', 'bfloat16', 'packed'),
    ('sm80', 'gated delta net', 'fla', 'bfloat16', 'packed'),
    ('sm80', 'rated scan', 'pallas', 'bfloat16', 'one'),
    ('sm80', 'rated scan', 'mosaic_gpu', 'bfloat16', 'one'),
    ('sm90', 'kimi delta attention', 'xla', 'float32', 'one'),
    ('sm80', 'write gate', 'xla', 'float32', 'packed'),
    ('sm80', 'kimi delta attention', 'mosaic_gpu', 'bfloat16', 'packed'),
    ('sm90', 'write gate', 'xla', 'bfloat16', 'one'),
    ('sm90', 'kimi delta attention', 'fla', 'bfloat16', 'one'),
    ('sm90', 'gated delta net', 'xla', 'float32', 'one'),
    ('sm90', 'rated scan', 'xla', 'float32', 'one'),
    ('sm90', 'write gate', 'mosaic_gpu', 'bfloat16', 'one'),
    ('sm90', 'rated scan', 'mosaic_gpu', 'float32', 'one'),
)
"""The cells' cases, each its axis values in `AXES`' order: every pair of axis values the route serves
(`kernel_matrix.covering("recurrence")`, regenerated where the axes or the route's support change), under
the suite's lane environment: at its 'highest' an fp32 training call is served by the portable math alone,
the reference, but the rated scan's, which the template's fp32 fast backward serves on an H100 (row 7673),
its one cell added beside the covering's others."""

SEEDS = {
    ('sm90', 'gated delta net', 'mosaic_gpu', 'bfloat16', 'one'): 256,
    ('sm90', 'rated scan', 'pallas', 'bfloat16', 'packed'): 8,
    ('sm80', 'gated delta net', 'fla', 'bfloat16', 'packed'): 64,
    ('sm80', 'rated scan', 'pallas', 'bfloat16', 'one'): 8,
    ('sm80', 'rated scan', 'mosaic_gpu', 'bfloat16', 'one'): 64,
    ('sm90', 'kimi delta attention', 'xla', 'float32', 'one'): 128,
    ('sm80', 'write gate', 'xla', 'float32', 'packed'): 64,
    ('sm80', 'kimi delta attention', 'mosaic_gpu', 'bfloat16', 'packed'): 8,
    ('sm90', 'write gate', 'xla', 'bfloat16', 'one'): 64,
    ('sm90', 'kimi delta attention', 'fla', 'bfloat16', 'one'): 8,
    ('sm90', 'gated delta net', 'xla', 'float32', 'one'): 256,
    ('sm90', 'rated scan', 'xla', 'float32', 'one'): 512,
    ('sm90', 'write gate', 'mosaic_gpu', 'bfloat16', 'one'): 64,
    ('sm90', 'rated scan', 'mosaic_gpu', 'float32', 'one'): 512,
}
"""Each cell's declared seeds, sized by `seeds_for` on its own GPU, paired against its oracle (`_reference`,
the upstream run live or the token recurrence; an H100 and an A100, M-JS-75d at b44df0fea0e, and the fp32
cells over `PARAMETER_HEADS` on an A100 and a GH200, M-JS-77 and M-JS-77b at 89af07e0eda); a cell the covering
took for its red row at fdb49a44d0a its form, kernel and dtype's sized cell's until its own GPU sizes it, and
the write gate's on the template (its bf16 training on it since 55cd6a126de) and the rated scan's fp32 one
(row 7673) its form and dtype's on the portable math's until an H100 sizes it."""

TPU_CASES = (
    ('v6e', 'rated scan', 'tpu', 'bfloat16', 'one'),
    ('v5e', 'rated scan', 'tpu', 'float32', 'packed'),
    ('v6e', 'rated scan', 'tpu', 'bfloat16', 'packed'),
    ('v6e', 'rated scan', 'tpu', 'float32', 'one'),
    ('v5e', 'rated scan', 'tpu', 'bfloat16', 'one'),
)
"""The TPU cells' cases (`kernel_matrix.covering("recurrence_tpu")`)."""


def upstream_block(named: dict[str, str], starts, operands: list[dict],
                   cotangents: list[tuple]) -> list[dict]:
    """The upstream's own computation of `named`'s cell (its form's release's, `FORM_RELEASES`,
    `UPSTREAMS`) on a block of draws as one call, each draw's operands by name and its cotangents stacked:
    each draw's results by name (`out`, `final`, `d_<operand>`), host arrays. The live arm's (`_upstream`)
    and a recording's (tools/matrix_reference.py), one conversion."""
    run = UPSTREAMS[FORM_RELEASES[named["form"]]]
    found = run(named, {name: np.stack([each[name] for each in operands]) for name in operands[0]},
                tuple(np.stack(parts) for parts in zip(*cotangents, strict=True)), starts)
    return [{name: value[index] for name, value in found.items()} for index in range(len(operands))]


def _upstream(named: dict[str, str], block: int, *, first: int = 0):
    """The upstream's own computation of `named`'s cell at its dtype (`upstream_support.upstream_arm`,
    `upstream_block`) on the cell's draws, read back a draw at a time, the same tree as the cell's own step,
    up to `UPSTREAM_SEEDS` past `first`, and the cell's draw through it: `(arm, drawn)`."""
    starts = _starts(named)

    def run_block(drawn):
        # The draw's arrays alone: a static field (`Chunk.held`) is no operand of the upstream's.
        names = [path[0].name for path, _ in jax.tree_util.tree_leaves_with_path(drawn[0][0])]
        found = upstream_block(named, starts, [{name: getattr(operands, name) for name in names}
                                               for operands, _ in drawn], [c for _, c in drawn])
        return [((jnp.asarray(each["out"]), jnp.asarray(each["final"])),
                 dataclasses.replace(operands, **{
                     name: jnp.asarray(each[f"d_{name}"], getattr(operands, name).dtype) for name in names}))
                for each, (operands, _) in zip(found, drawn, strict=True)]

    return upstream_arm(run_block, functools.partial(_drawn, named), block, most=UPSTREAM_SEEDS, first=first,
                        keyed=lambda operands, cotangents: operands)


def _on_par(family: str, case: tuple[str, ...], seeds: int = FEWEST_SEEDS, *, widths: str | None = None
            ) -> None:
    """The chunked op's training step of `case` on its GPU, its kernel named, on par with its reference's
    (`_reference`; check 1, the recurrence a token at a time in float64 the truth) over `seeds` draws: the
    output, the final memory and every operand's gradient, drawn at a model's `widths` where named
    (`MODEL_WIDTHS`). Its routes are its family's (`CHOICES`). A cell reports its distance from Dew's own
    chunk math and the forms its call took."""
    named = dict(zip(AXES[family], case, strict=True)) | ({} if widths is None else {"widths": widths})
    # One label for its recording, its compiled truths and its verdict: a model's widths' cell its own beside
    # the drawn widths' cell of the same axes (`truths_ahead` refuses two sites of one label).
    site = "-".join(named.values())
    truth = _truth(named)

    step = jax.jit(_step(named, named["kernel"]))
    # A GPU tier part's prepare compiles the cell's sites on a device that computes nothing: the routes' run
    # and the portable math's report are its run's, where a step run here deferred the cell, every site, to
    # its GPU (row 7868: an A100 tier's prepare reached none of its six cells' sites).
    run = not tier_wire.preparing()
    if run:
        # Its routes read from one draw's step: a check-1 site's judge pools its map tasks' records, running
        # none.
        with generation.routes() as found:
            jax.block_until_ready(step(*_drawn(named, 0)))
        assert {route.choice for route in found} <= CHOICES
        assert any(route.kernel == named["kernel"] for route in found)
    reference = _reference(named)
    upstream = reference.removeprefix("upstream ") if reference.startswith("upstream ") else None
    if _held_to_a_recording(upstream, site):
        _on_par_recorded(named, step, with_gradients(truth), upstream, seeds)
        return
    held_to, drawn = ((jax.jit(with_gradients(truth)), functools.partial(_drawn, named)) if upstream is None
                      else _upstream(named, (1 + REDRAW) * seeds))
    if run and named["kernel"] != "xla" and (distance := against_the_portable_math(
            site, _step(named, named["kernel"]), _step(named, "xla"),
            functools.partial(_drawn, named), with_gradients(truth), FEWEST_SEEDS)) is not None:
        print(f"{site} under the {generation.numerics().forms} forms, its distance against Dew's "
              f"own chunk math's: {distance}", flush=True)
    assert_as_exact(step, held_to, drawn, site, seeds=seeds, truth_fn=with_gradients(truth))


SEGMENT = 32
"""The tokens a model's widths' truth walks between the memories its gradient keeps (`_truth`)."""

UNTOKENED = frozenset({"state", "log_a", "bias", "skip", "weight", "rate", "own"})
"""A call's operands with no token axis, which every segment of its walk takes whole (`_segmented`)."""


def _truth(case: dict[str, str]):
    """`case`'s truth: its recurrence a token at a time (`token_by_token`) on its documents, its output and
    final memory at least fp32 (`_wide`); at a model's widths (`MODEL_WIDTHS`) walked in segments of
    `SEGMENT` tokens (`_segmented`), on the GPU's FP64 units (bible §8)."""
    hooks, starts = FORMS[case["form"]], _starts(case)
    walk = functools.partial(token_by_token, hooks)

    def truth(operands):
        operands = dataclasses.replace(operands, starts=starts)
        return _wide(_segmented(walk, operands) if "widths" in case else walk(operands))

    return truth


def _segmented(walk, operands):
    """`walk` (`token_by_token`'s) over `operands`' tokens a segment of `SEGMENT` at a time, each segment
    rematerialized (`jax.checkpoint`) and its memory the next's: the same float64 steps in the same order,
    the gradient keeping a memory a segment and a segment's tokens rather than one a token. Walked whole, a
    token-at-a-time truth at Qwen3.5-27B's widths asked 3.28 GiB of its A100 lane's share beside its arms
    (rows 15367, 15368: RESOURCE_EXHAUSTED)."""
    # One sequence a row (a model's widths' cells' alone): no document starts or forks within a segment.
    assert all(getattr(operands, name) is None for name in ("starts", "firsts", "loads", "stores", "adds")), (
        "a segmented truth walks one sequence a row")
    length = operands.query.shape[1]
    arrays = {field.name: getattr(operands, field.name) for field in dataclasses.fields(operands)
              if field.name not in UNTOKENED and getattr(operands, field.name) is not None}
    tokened = [name for name, x in arrays.items() if jnp.ndim(x) >= 2 and jnp.shape(x)[1] == length]
    outs, state = [], operands.state
    for begin in range(0, length, SEGMENT):
        piece = {name: getattr(operands, name)[:, begin:begin + SEGMENT] for name in tokened}
        out, state = jax.checkpoint(walk)(dataclasses.replace(operands, **piece, state=state))
        outs.append(out)
    return jnp.concatenate(outs, axis=1), state


def _held_to_a_recording(upstream: str | None, site: str, environ: Mapping[str, str] = os.environ) -> bool:
    """Whether a cell of `upstream` (None: none) at `site` is held to its recording (`_on_par_recorded`): on
    a host of `environ` without its GPU tier reference interpreter (`INTERPRETERS`), but in a GPU tier part's
    prepare of a site no recording holds (`RECORDED`, `_recorded`), which prepares the site its run, where
    the interpreter runs, holds it at (`_upstream`, an arm the gate runs as given): asserted against a
    recording there, a mamba_ssm cell left its site unprepared and its run red (train 1282, `sm90-rated
    scan-pallas`)."""
    if upstream is None or environ.get(INTERPRETERS[upstream]):
        return False
    return _recorded(upstream, site) or not tier_wire.preparing(environ)


def _recorded(upstream: str, site: str) -> bool:
    """Whether `upstream`'s recording (`RECORDED`) holds `site` (`indexed_recording`'s `<site>.` arrays)."""
    return upstream in RECORDED and any(
        name.startswith(f"{site}.") for name in recorded_names(RECORDED[upstream]))


def _on_par_recorded(named: dict[str, str], step, truth, upstream: str, seeds: int) -> None:
    """`_on_par` of a cell on a host without its upstream's GPU tier reference, over its declared `seeds`:
    held to the upstream's recording of it (`RECORDED`, a summary over at least their staged draws, which
    `indexed_recording` refuses short of), its draws drawn again on this host (`_inputs`, NumPy's) and Dew's
    float64 truth held to the recorded truth's sketch; a recording of another release than the tier's pin
    is stale, refused."""
    site = "-".join(named.values())
    # Only the recorded sites are held here: another's is its GPU tier's alone.
    assert _recorded(upstream, site), (f"{site}: no recording of it on {upstream}; its cell runs where "
                                       f"{INTERPRETERS[upstream]} names its reference interpreter")
    stored = recording(RECORDED[upstream])
    recorded = json.loads(str(stored["provenance"]))["revision"]
    pinned = tier_release(upstream)
    assert recorded == pinned, f"{site}: recorded on {upstream} {recorded}, the tier pins {pinned}: stale"
    drawn, reference, recorded_truth = indexed_recording(
        stored, site, seeds, inputs_of=functools.partial(_inputs, named),
        truth_fn=lambda inputs: _leaves(truth(*_split(named, inputs))))
    assert_as_exact(lambda index, inputs: _leaves(step(*_split(named, inputs))), reference, drawn, site,
                    seeds=seeds, truth_fn=recorded_truth)


@cell("recurrence", covers=lambda case: dict(zip(AXES["recurrence"], case, strict=True)))
@pytest.mark.parametrize("case", [pytest.param(case, marks=generation_support.pinned(case[0]))
    for case in CASES], ids="-".join)
def a_recurrences_training_step_is_on_par(case: tuple[str, ...]) -> None:
    """`_on_par` of a GPU's case at its declared seeds (`SEEDS`)."""
    _on_par("recurrence", case, SEEDS[case])


@cell("recurrence_tpu", covers=lambda case: dict(zip(AXES["recurrence_tpu"], case, strict=True)))
@pytest.mark.parametrize("case", [pytest.param(case, marks=generation_support.pinned(case[0]))
    for case in TPU_CASES], ids="-".join)
def a_recurrences_training_step_on_a_tpu_is_on_par(case: tuple[str, ...]) -> None:
    """`_on_par` of a TPU's case (the TPU tier's flow, tests/test_ssd_kernel.py)."""
    _on_par("recurrence_tpu", case)

def a_gated_delta_nets_training_step_at_a_models_widths_is_on_par(generation_name: str) -> None:
    """`_on_par` of the gated delta net's 16-bit training step on the template, on `generation_name`'s GPU,
    at Qwen3.5-27B's widths (`MODEL_WIDTHS`): on mma.sync (an A100's, an RTX PRO 6000's) its solve's merges
    issue their supports' instructions alone (`recurrence_algebra.doubled`), which an interpreter issues
    whole (row 13234)."""
    _on_par("recurrence", (generation_name, "gated delta net", "mosaic_gpu", "bfloat16", "one"),
            widths="Qwen3.5-27B")


SHARDED_SEEDS = 8
"""The per-shard cells' declared draws (check 1, `sharded.assert_runs_per_shard`)."""


def per_shard(choice: str, kernel: str) -> dict:
    """`kernel`'s per-shard cells (`sharded.Shard`, tests/test_per_shard.py): `choice`'s form (the delta
    rule's Qwen3.5 gated delta net, the turned forked call for `gated_delta_rule` on TPU, the scan's Mamba-2
    rated scan) over packed rows, through the chunked op on `kernel` (`chunk_on`) over the rows a two-device
    mesh splits as data or fsdp parallelism does, every operand led by its rows split (queries, keys, values,
    gates, steps, entries, cotangents) and each per-head parameter whole: the output, the final memory and
    every operand's gradient on par with one device's from the recurrence a token at a time in float64, as an
    H100's, a TPU's as a v6e's over fp32."""
    from jax.sharding import PartitionSpec
    from sharded import Shard

    if choice == recurrence_chunk.GATED_DELTA.choice and kernel == "tpu":
        from test_recurrence_chunk import TURNED, document_by_document, entered_draw, entering_documents

        target, hooks = "v6e", TURNED

        def turned_step(operands, cotangents):
            return with_gradients(
                lambda given: _wide(chunk_on(kernel, hooks, entering_documents(given), chunk_size=64))
            )(operands, cotangents)

        def turned_truth(operands, cotangents):
            return with_gradients(
                lambda given: _wide(document_by_document(hooks, given))
            )(operands, cotangents)

        def turned_specs(axis: str):
            def placed(leaf) -> PartitionSpec:
                return PartitionSpec(axis) if leaf.ndim >= 2 else PartitionSpec()

            def laid(mesh) -> list:
                del mesh
                operands, cotangents = entered_draw(hooks, 0, entries=True)
                return [jax.tree.map(placed, operands), jax.tree.map(placed, cotangents)]

            return laid

        return {axis: Shard(turned_step, functools.partial(entered_draw, hooks, entries=True),
                            turned_specs(axis), turned_truth, SHARDED_SEEDS, axis, target=target)
                for axis in ("data", "fsdp")}

    form = "rated scan" if choice == recurrence_chunk.SCAN.choice else "gated delta net"
    # A TPU's scan over fp32, as its cases run it (`TPU_CASES`).
    target, dtype = ("v6e", "float32") if kernel == "tpu" else ("sm90", "bfloat16")
    case = {"generation": target, "form": form, "kernel": kernel, "dtype": dtype, "documents": "packed"}

    def specs(axis: str):
        def placed(leaf) -> PartitionSpec:
            return PartitionSpec(axis) if leaf.ndim >= 3 else PartitionSpec()

        def laid(mesh) -> list:
            del mesh
            operands, cotangents = _drawn(case, 0)
            return [jax.tree.map(placed, operands), jax.tree.map(placed, cotangents)]

        return laid

    return {axis: Shard(_step(case, kernel), functools.partial(_drawn, case), specs(axis),
                        with_gradients(_truth(case)), SHARDED_SEEDS, axis, target=target)
            for axis in ("data", "fsdp")}
