"""The attention template's backward pricing its one launch and its two (`MosaicBackward.price_config`), which
its derivation takes the cheaper of (`MosaicBackward.derived`, row 12752), and the bytes each launch states
its device memory's (row 14206)."""

import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU, INTERPRETS
from jax._src.state import types as state_types
from kernel_compile import lowered_for
from test_attention_mosaic import FED, FORM_WIDTHS, WGMMA, _backward_call, _pinned

from dew.nn import programs
from dew.nn.kernels import generation, tuning
from dew.nn.kernels.templates import (
    attention as template,
    attention_mosaic,
    attention_mosaic_derivation,
    attention_mosaic_program,
    attention_mosaic_registers,
    cost,
)

pytestmark = pytest.mark.kernel

CELLS = {
    # M-NA-13-a100 (9c25a2088): the two launches measured faster, the fused dQ adds throttled on the global
    # queue (M-NA-9-a100).
    ("sm80", "Llama 3.2 1B"): ((2, 4096, 32, 8), 64),
    ("sm80", "Qwen3.5 d256"): ((4, 4096, 8, 2), 256),
    # ET-A05AB3-h100: the fused launch measured faster.
    ("sm90", "Qwen3-8B"): ((1, 4096, 32, 8), 128),
    # The H100 training step a program certifies (tests/test_attention_mosaic_compile.py's), whose two
    # launches' dQ ptxas refused at 248 registers and 696 bytes of stack.
    ("sm90", "a certified step"): ((1, 1600, 4, 2), 128),
    # An RTX 3090, which states no rate of the fused launch's dQ adds
    # (`Architecture.global_reduction_requests_per_clock`).
    ("sm86", "Llama 3.2 1B"): ((2, 4096, 32, 8), 64),
}
"""Each cell's call (rows, tokens, query heads, key heads) and head width."""


def _priced(cell, target: generation.GpuTarget | None = None, under: str | None = None):
    """The plain bf16 causal fast backward at `cell` on its GPU (or `target`): its candidates, each one's
    price asked with `under`'s GPU in effect (the cell's where None), and its derived config."""
    name, _ = cell
    shape, width = CELLS[cell]
    with generation.assumed(target or name):
        target = generation.gpu_target()
        op, ba = _backward_call(shape, width, accurate=False)
        candidates = op.candidates(ba, target)
        derived = op.derived(ba, target)
    with generation.assumed(under or target):
        prices = [op.price_config(ba, config, target) for config in candidates]
    return op, ba, target, candidates, prices, derived


@pytest.mark.parametrize("cell", list(CELLS), ids=[" ".join(cell) for cell in CELLS])
def test_a_backward_derives_a_legal_launch_from_prices_its_gpu_states(cell, without_deterministic_ops):
    """Each cell's backward derives a launch it takes, from both candidates' prices; a price is its target's
    whatever GPU is in effect where it is asked (an H100's launches priced with an A100 in effect, which has
    no `setmaxnreg` its WGMMA models read, and an A100's with an H100's)."""
    op, ba, target, candidates, prices, derived = _priced(cell)
    assert derived is not None and op.takes(ba, derived, target), derived
    assert len(candidates) == 2 and all(price is not None for price in prices), (candidates, prices)
    other = "sm80" if target.generation != "sm80" else "sm90"
    assert _priced(cell, under=other)[4] == prices


def test_a_launch_past_its_registers_or_at_a_rate_unstated_is_never_priced_whole(without_deterministic_ops):
    """A candidate whose work lies at a rate its GPU states none of, or whose registers its model holds past
    their cap, is priced unpriced, so a derivation never takes it beside one priced whole: the RTX 3090's
    fused launch (its dQ adds), the H100 certified step's two launches (their dQ refused for spilling), every
    launch on a GPU whose memory's bandwidth is unknown, each launch's device bytes then priced at none."""
    for cell, fused in ((("sm86", "Llama 3.2 1B"), True), (("sm90", "a certified step"), False)):
        _, _, _, candidates, prices, _ = _priced(cell)
        flagged = [unpriced for config, (unpriced, _) in zip(candidates, prices, strict=True)
                   if config.fused == fused]
        assert flagged == [True], (cell, candidates, prices)
    with generation.assumed("sm90"):
        target = generation.gpu_target()
    measured = {name: dataclasses.replace(part, bytes_per_second=None)
                for name, part in target.measured.items()}
    blind = dataclasses.replace(target, memory_bandwidth=None, measured=measured)
    assert blind.memory_rate is None
    _, _, _, candidates, prices, _ = _priced(("sm90", "Qwen3-8B"), target=blind)
    assert candidates and all(unpriced for unpriced, _ in prices), prices


@pytest.mark.parametrize("accurate, pin, launches, width", [
    (True, None, ("attention_dq", "attention_dkv"), 128),
    (False, attention_mosaic.BackwardTiles(64, 64, 2, 2, fused=True, family="wgmma.fed"),
     ("attention_dkv_fused",), 128),
    (False, attention_mosaic.BackwardTiles(128, 64, 2, 1, fused=True, family=WGMMA, **FED),
     ("attention_dkv_fused",), FORM_WIDTHS["fused-keys-first"]),
    (False, attention_mosaic.BackwardTiles(64, 64, 2, 2, fused=True, family=FED["dkv_family"],
                                           shared_keys=True), ("attention_dkv_shared",),
     FORM_WIDTHS["fused-shared-keys"]),
], ids=["dq-dkv", "fused", "fused-keys-first", "fused-shared-keys"])
def test_each_launch_of_a_training_attention_states_its_outputs_beside_its_operands(accurate, pin, launches,
                                                                                    width):
    """Every launch of a grouped causal attention's training forward and backward traced for an H100 (the
    accurate form's dQ and dK/dV launches, or a fused launch pinned: queries first, keys first, or keys
    shared by its consumers) moves its outputs' bytes and the gradients' it adds into in place beside the
    operands its role reads, each once: a peak walk its query and keys (no values), the training walk every
    operand it takes, the peak walk's rows among them, and a backward launch at least its query, keys,
    values and output gradient and the forward's peak, total and delta rows, at most every operand (a
    statistic its walk leaves dead, a call's anchor no dropout reads, none of its traffic): audit C3, row
    14238, a statement of their arrays left the rows they read unpriced.
    What it writes is compulsory traffic its device memory prices, every route alike (row 14206; Train
    1513's review)."""
    shape = jax.ShapeDtypeStruct((1, 1024, 16, width), jnp.bfloat16)
    shared = jax.ShapeDtypeStruct((1, 1024, 4, width), jnp.bfloat16)
    spans = template.spans(1024, 1024, 4, causal=True)

    def trained(query, key, value):
        out, *residuals = attention_mosaic.forward(query, key, value, spans, natural=False,
                                                   residuals=template.Kept.SPLIT)
        with _pinned(backward=pin):
            return attention_mosaic.backward(query, key, value, spans, None, out, residuals=residuals,
                                             natural=False, accurate=accurate)

    with generation.assumed("sm90"):
        traced = jax.make_jaxpr(jax.jit(trained))(shape, shared, shared).jaxpr
        stating = [equation for equation in programs.equations(traced)
                   if (cost := equation.params.get("cost_estimate")) is not None and cost.bytes_accessed]
    # Each priced launch by its kernel's name (`name__l<its launch>`): the training forward's two and the
    # route's own, no other.
    names = [str(equation.params.get("name")).split("__")[0] for equation in stating]
    assert sorted(names) == sorted(("attention_peaks", "attention_training", *launches)), names

    def stored(variables) -> int:
        return sum(int(np.prod(var.aval.shape)) * var.aval.dtype.itemsize for var in variables)

    for equation, name in zip(stating, names, strict=True):
        written = [var for var in equation.invars if isinstance(var.aval, state_types.AbstractRef)]
        operands = [var for var in equation.invars if var not in written]
        moved = equation.params["cost_estimate"].bytes_accessed - stored(equation.outvars) - stored(written)
        if name == "attention_peaks":
            assert moved == stored(operands[:2]), name
        elif name == "attention_training":
            assert moved == stored(operands), name
        else:
            # Its query, keys, values, output gradient, peak and total rows, then its delta rows (past its
            # anchor's).
            assert stored(operands[:6]) + stored(operands[7:8]) <= moved <= stored(operands), name


def test_a_portable_choice_reads_no_parts_l2():
    """An RTX PRO 6000's priced attention choice reads its generation's canonical facts with no L2 read
    plateau, on the Server Edition measured at one (M-FS-113) and on the Workstation part measured at none
    alike: a part's L2 is its own (kernel-templates.md §6, Train 1508's F2)."""
    server, workstation = (generation.gpu_target(f"NVIDIA RTX PRO 6000 Blackwell {edition} Edition")
                           for edition in ("Server", "Workstation"))
    assert server.l2_rate is not None and workstation.l2_rate is None
    for target in (server, workstation):
        assert cost.rates(attention_mosaic_derivation._priced(target), device=True).l2 == math.inf


def test_a_forward_prices_each_launch_at_the_residency_it_compiles():
    """An H100's d64 causal inference forward (B2 S8192, 32 query heads over 8) at Tiles(64, 64, s, 2): three
    stages and six stage its keys and values in 67 and 116 KB, so its register model holds two programs a
    multiprocessor at three and one at six (`MosaicForward.resident`), but each launch compiles for one (no
    attention launch states a `min_blocks_per_sm`, `emission.resident_of`) over the same steps, so three
    stages price no less than six, which hide at least as much of a step's copies (`cost.Chain`), where
    three stages priced at two programs priced at half six's (row 14308: the 64 x 64 tile priced at two led
    M-NA-60's issued pick, +19.4% on a GH200)."""
    from test_attention_mosaic import _forward_call

    from dew.nn.kernels.templates import attention as template

    target = generation.gpu_target("NVIDIA GH200 480GB")
    op, ba = _forward_call((2, 8192, 32, 8), 64, 64, template.Kept.NONE)
    held, staged = (attention_mosaic.Tiles(64, 64, stages, 2, family=WGMMA) for stages in (3, 6))
    with generation.assumed("sm90"):
        assert (op.resident(ba, held, target), op.resident(ba, staged, target)) == (2, 1)
        prices = [op.price_config(ba, config, target) for config in (held, staged)]
        assert prices[0] >= prices[1], prices


def test_a_full_forwards_three_consumer_step_is_counted_at_its_whole_tiles():
    """An H100's d64 full inference forward (B2 S8192, 32 query heads over 8) at 64 x 128 and three consumers
    a program, whose every tile is whole but a tile of padded queries': its kernel's counted integer
    operations (`Work.integer_operations`, from its emission) those of its whole steps, as the two-consumer
    64 x 64 walk's, where its step's run-time choice of the masked form counted that form's 64 x 128 compare
    and select at every step, 29 times the two-consumer kernel's (4.5G against 155M), which a GH200's executed
    hot loop holds none of (M-FS-121b, row 14350: it priced the 64 x 128 tile behind the 64 x 64 one that
    ran 12% slower)."""
    from dew.nn import programs
    from dew.nn.kernels.templates import attention as template, emission

    spans = template.spans(8192, 8192, 2, causal=False)
    query = jax.ShapeDtypeStruct((2, 8192, 32, 64), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((2, 8192, 8, 64), jnp.bfloat16)

    def integers(config) -> float:
        with generation.assumed("sm90"), tuning.pinned({attention_mosaic.MosaicForward: config}):
            traced = jax.make_jaxpr(lambda q, k: attention_mosaic.forward(
                q, k, k, spans, None, residuals=template.Kept.NONE))(query, key)
        (work,) = [work for equation in programs.equations(traced.jaxpr)
                   if equation.primitive in programs.NATIVE_KERNELS
                   and (work := emission.work_of(equation)) is not None]
        return work.integer_operations

    three = integers(attention_mosaic.Tiles(64, 128, 4, 3, family=WGMMA))
    assert three < 2 * integers(attention_mosaic.Tiles(64, 64, 4, 2, family=WGMMA)), three


@INTERPRETS
@pytest.mark.parametrize("kept", list(template.Kept))
def test_a_rewalk_on_fewer_consumers_reads_the_last_query_and_its_own_keys(kept):
    """Row 129 is in a third consumer's tile but requires a second two-consumer group on the rewalk."""
    queries, keys = 129, 193
    q = jnp.zeros((1, queries, 4, 64), jnp.bfloat16).at[:, -1, :, 0].set(2**20)
    k = jnp.zeros((1, keys, 2, 64), q.dtype).at[..., 0].set(1).at[:, -1, :, 0].set(2)
    heads = jnp.asarray([1, 2], q.dtype)[:, None]
    v = jnp.broadcast_to(heads, k.shape).at[:, 64:].multiply(8).at[:, -1].set(-4 * heads)
    qids = jnp.ones((1, queries), jnp.int32).at[:, -1].set(2)
    kids = jnp.ones((1, keys), jnp.int32).at[:, 64:].set(2)
    spans = template.KeySpans(jnp.zeros_like(qids), jnp.full_like(qids, keys), qids, kids, keys)
    tiles = attention_mosaic.Tiles(64, 64, 2, 3, family=WGMMA, relaunch_k=64, relaunch_consumers=2)
    with generation.assumed("sm90", interpreted=True), _pinned(tiles):
        result = attention_mosaic.forward(q, k, v, spans, residuals=kept, interpret=True)
    out = result if kept is template.Kept.NONE else result[0]
    expected = jnp.broadcast_to(jnp.repeat(heads, 2, axis=0), q.shape).at[:, -1].multiply(-4)
    np.testing.assert_array_equal(out, expected)
    if kept is not template.Kept.NONE:
        _, maximum, total, anchors, split = result
        assert maximum.shape == total.shape == anchors.shape == (1, 4, queries)
        assert split.others.shape == (1, 4, queries, 64)
        np.testing.assert_array_equal(total[0, :, -1], 1)


def _forward_grids(config, queries: int, keys: int, **call) -> dict[str, int]:
    """The programs each forward launch of a pinned fp16 call (4/2 heads, width 64, its values bounded so no
    scaled launch beside it) traced for an H100 launches (`emission.launch_programs`): its main walk's and its
    natural rewalk's."""
    from dew.nn.kernels.templates import emission

    rows = jax.ShapeDtypeStruct((1, queries, 4, 64), jnp.float16)
    key = jax.ShapeDtypeStruct((1, keys, 2, 64), jnp.float16)
    spans = template.spans(queries, keys, 1)
    with generation.assumed("sm90"), _pinned(config):
        traced = jax.make_jaxpr(
            lambda q, k, v: attention_mosaic.forward(q, k, v, spans, bounded=True, **call))(rows, key, key)
    return {"natural" if "natural" in str(eq.params.get("name")) else "main": emission.launch_programs(eq)
            for eq in programs.equations(traced.jaxpr)
            if eq.primitive in programs.NATIVE_KERNELS and "attention_forward" in str(eq.params.get("name"))}


def test_a_split_plans_the_query_grid_shared_with_its_rewalk():
    """A split decode's programs as its plan counts them (`attention_decode.launch_programs`, over the query
    extent its rewalk shares) are its main launch's, each slice's."""
    from dew.nn.kernels.templates import attention_decode

    config = attention_mosaic.Tiles(64, 64, 2, 3, family=WGMMA, relaunch_k=64, relaunch_consumers=2)
    grids = _forward_grids(config, 129, 256, splits=2, residuals=template.Kept.OUTPUT)
    # The launch's rows as it walks them: a row's query heads each (4), 129 queries.
    rows = jax.ShapeDtypeStruct((1, 129, 4, 64), jnp.float16)
    assert grids["main"] == 2 * attention_decode.launch_programs(rows, config), grids


def test_a_rewalk_prices_the_grid_its_parents_operands_hold():
    """A rewalk on fewer consumers (Q64 on one) of a two-consumer parent pads no query or key apart from it:
    both walks' launches cover one padded extent (the rewalk's programs twice the parent's at half its rows
    a program), and the rewalk's priced padding is the parent's (`Tiles.shared`), not its own tiles' alone."""
    config = attention_mosaic.Tiles(64, 128, 4, 2, family=WGMMA, relaunch_k=64, relaunch_consumers=1)
    grids = _forward_grids(config, 129, 192, natural=False)
    assert grids["natural"] == 2 * grids["main"], grids
    query, key = (jnp.zeros((1, rows, heads, 64), jnp.float16) for rows, heads in ((129, 4), (192, 2)))
    with generation.assumed("sm90"):
        op, args = attention_mosaic._forward_call(query, key, key, template.spans(129, 192, 1), None,
                                                  scale=None, natural=False)
        ba = op.bind(*args, residuals=template.Kept.NONE, interpret=False)
    assert op.padded(ba, config.relaunch) == op.padded(ba, config) == 1 - 129 * 192 / (256 * 256)


@COMPILES_ON_CPU
def test_a_natural_rewalk_plans_the_shared_memory_its_lowering_asks_for_over_its_parents_operands():
    """A fold's 64-key natural rewalk over 192 keys its parent's 128-key tile pads to 256 (fp16: no scaled
    launch beside them): each launch's plan, its ring slots its reachable keys' (`ring_stages`), counts the
    bytes its lowering asks for."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels

    spans = template.spans(129, 192, 1)
    config = attention_mosaic.Tiles(64, 128, 4, 2, family="wgmma", relaunch_k=64)
    with generation.assumed("sm90"):
        query, key = (jnp.zeros((1, rows, heads, 64), jnp.float16) for rows, heads in ((129, 4), (192, 2)))
        op, args = attention_mosaic._forward_call(query, key, key, spans, None, scale=None, natural=False)
        ba = op.bind(*args, residuals=template.Kept.NONE, interpret=False)
        target = generation.gpu_target()
        planned = {"natural": op.staged_bytes(ba, config.relaunch, target),
                   "plain": op.staged_bytes(ba, config, target)}
        (found,) = compile_mosaic_kernels([KernelCase("forward", lambda: op.lowering(ba, config))], "sm90")
    kernels = [binary["kernel"] for binary in found["binaries"]]
    shared = {("natural" if "natural" in binary["kernel"] else "plain"): binary["shared"]
              for binary in found["binaries"]}
    assert len(kernels) == len(planned) and shared == planned, (kernels, shared, planned)


@COMPILES_ON_CPU
@pytest.mark.parametrize("device, queries, keys, config, natural, bounded, dtype", [
    ("sm90", 256, 256, attention_mosaic.Tiles(64, 128, 4, 3, family="wgmma"), False, True, jnp.bfloat16),
    ("sm90", 128, 128, attention_mosaic.Tiles(64, 64, 2, 2, family="wgmma", relaunch_k=96), True, True,
     jnp.bfloat16),
    ("sm100", 128, 64, attention_mosaic.Tiles(128, 64, 2, 1, family="tcgen05.rows"), True, False,
     jnp.float16),
], ids=["three-consumers", "inactive-rewalk", "single-tile-issuer"])
def test_a_forward_does_not_copy_aligned_keys_to_fill_a_query_group(device, queries, keys, config, natural,
                                                                      bounded, dtype):
    """The pin runs over the original K/V: neither extra query consumers, a dormant natural-rewalk tile,
    nor the separate tcgen05 issuer's two ring slots require more input keys."""
    from dew.nn.kernels.lowered import custom_calls
    from dew.telemetry.instrumentation import custom_call_kind

    q = jax.ShapeDtypeStruct((2, queries, 4, 64), dtype)
    kv = jax.ShapeDtypeStruct((2, keys, 2, 64), q.dtype)

    def attend(q, k, v):
        with _pinned(config):
            return attention_mosaic.forward(q, k, v, template.spans(queries, keys, 2), natural=natural,
                                            bounded=bounded)

    calls = [call for call in custom_calls(lowered_for(attend, (q, kv, kv), device))
             if custom_call_kind(call.target) == "mosaic_gpu"]
    assert calls
    for call in calls:
        assert call.operands.count(kv.shape) == 2, call.operands


def test_fused_keys_first_register_model_counts_dq_product():
    """`_keys_first_registers` includes the fused `dQ = dS^T @ K` product fragments beside `step[0]` and
    the dQ accumulator (row 6944): on `sm80` (`mma.sync`, `operands_in_registers=True`, `in_flight=0`),
    at `128x64` width 128 (`split=True`), `fused=True` counts strictly more registers than `fused=False`."""
    with generation.assumed("sm80"):
        family = attention_mosaic_program.bundle("sm80", jnp.bfloat16)
        fused = attention_mosaic.BackwardTiles(
            128, 64, 2, 1, fused=True, family=family.name, dkv_family=family.name, dkv_consumers=2,
            narrow=True)
        unfused = dataclasses.replace(fused, fused=False)
        dkv_family = attention_mosaic_program.bundle_of(fused.dkv, jnp.bfloat16)
        reg_fused = attention_mosaic_registers.backward_registers(
            dkv_family, fused.dkv, 128, 128, jnp.bfloat16, accurate=False, dq=False, split=True)
        reg_unfused = attention_mosaic_registers.backward_registers(
            dkv_family, unfused.dkv, 128, 128, jnp.bfloat16, accurate=False, dq=False, split=True)
        assert reg_fused > reg_unfused, (reg_fused, reg_unfused)
