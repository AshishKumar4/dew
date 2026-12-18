"""Blackwell tcgen05 placed attention walks (`placed.ROWS`, `placed.KEYS`, `placed.QUERIES`): ring-protocol
verification, TMEM Q/CORRECTION residency, `in_key`, width-256 backward, and spill-free fused B200 compile."""

import dataclasses
import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU, INTERPRETS, here
from reference_error import assert_as_exact
from test_attention_mosaic import (
    CALLS,
    SEEDS,
    _abstract_residuals,
    _bound_backward,
    _check_spans,
    _gated_output,
    _pinned,
    _residuals,
    _sd,
)

from dew.nn import programs
from dew.nn.kernels import generation, tuning
from dew.nn.kernels.templates import (
    assembled,
    attention as template,
    attention_mosaic,
    corrections,
    kernel_names,
    placed,
    refusals,
)
from dew.nn.kernels.templates.attention_mosaic_program import dq_joined
from dew.nn.kernels.templates.hooks import Hook, Side

pytestmark = pytest.mark.kernel

ROWS_TILES = attention_mosaic.Tiles(128, 64, 2, 1, family="tcgen05.rows")
ROWS_PAIR_TILES = attention_mosaic.Tiles(128, 64, 2, 2, family="tcgen05.rows")

KEYS_TILES = {
    "two launches": attention_mosaic.BackwardTiles(64, 32, 2, 1, family="mma.sync.produced",
                                                   dkv_family="tcgen05.keys", dkv_consumers=2,
                                                   dkv_blocks=(64, 128)),
    "fused": attention_mosaic.BackwardTiles(64, 64, 2, 1, fused=True, family="mma.sync.produced",
                                            dkv_family="tcgen05.keys", dkv_consumers=2,
                                            dkv_blocks=(64, 128)),
    "walked dq": attention_mosaic.BackwardTiles(128, 64, 2, 1, family="tcgen05.queries",
                                                dkv_family="tcgen05.keys", dkv_consumers=2,
                                                dkv_blocks=(64, 128)),
    "paired": attention_mosaic.BackwardTiles(128, 64, 2, 1, family="tcgen05.queries",
                                             dkv_family="tcgen05.keys.pair", dkv_consumers=2,
                                             dkv_blocks=(64, 128)),
    "paired fused": attention_mosaic.BackwardTiles(64, 64, 2, 1, fused=True, family="mma.sync.produced",
                                                   dkv_family="tcgen05.keys.pair", dkv_consumers=2,
                                                   dkv_blocks=(64, 128)),
    "paired 64": attention_mosaic.BackwardTiles(128, 64, 2, 1, family="tcgen05.queries",
                                                dkv_family="tcgen05.keys.pair64", dkv_consumers=2,
                                                dkv_blocks=(64, 64)),
}


def _walked_warpgroups(tiles: attention_mosaic.BackwardTiles) -> int:
    """A placed dK/dV launch's warpgroups: its compute warpgroups, a fused walk's dQ reader (`dq_joined`) and
    the last one of its warp roles."""
    return tiles.dkv_consumers + len(dq_joined(tiles.fused)) + 1


def _placed_forward(tiles: attention_mosaic.Tiles, spans: template.KeySpans,
                    hooks: template.Hooks | None = None):
    def forward(query, key):
        with generation.assumed("sm100"), _pinned(tiles):
            return attention_mosaic.forward(query, key, key, spans, hooks, interpret=False)

    return forward


def _placed_backward(tiles: attention_mosaic.BackwardTiles, spans: template.KeySpans, target="sm100"):
    def backward(query, key, dout, residuals):
        with generation.assumed(target), _pinned(backward=tiles):
            return attention_mosaic.backward(query, key, key, spans, None, dout, residuals=residuals,
                                             accurate=False, interpret=False)

    return backward


def _tmem_q_copies(issuer) -> list[tuple[int, object, object]]:
    copies = []
    for pos, event in enumerate(issuer):
        if (event.kind == "write" and pos + 1 < len(issuer)
                and issuer[pos + 1].kind == "product" and len(issuer[pos + 1].argument) == 1):
            copies.append((pos, event.at, issuer[pos + 1].argument[0]))
    return copies


def _consumer_q_smem(threads, consumers: int) -> dict[int, object]:
    found = {}
    for c in range(consumers):
        loads = [event.at for event in threads[c] if event.kind == "load"]
        assert len(loads) == 1, f"consumer {c} expected one Q load, got {loads}"
        found[c] = loads[0]
    return found


def test_a_rows_forward_under_a_key_bias_holds_every_property_in_every_interleaving():
    """A forward on tcgen05's rows under a key bias (a KEY side, an attention bias's over keys) walking four
    key tiles, twice its stages: its consumer reads the bias where its step does, so no ring of it fills
    past what any role empties, every walk ending."""
    from ring_protocol import explore, programs

    bias = Side(jnp.zeros((1, 1, 256), jnp.float32), template.Kind.KEY)
    hooks = template.Hooks(score=Hook(lambda s, _q, _k, b: s + b.astype(s.dtype), (bias,)))
    forward = _placed_forward(ROWS_TILES, template.spans(256, 256, 1), hooks)
    query = key = jnp.ones((1, 256, 1, 128), jnp.bfloat16)
    # Its consumer, its correction warpgroup (`corrections.CORRECTION`) and its producer's and issuer's warps.
    assert explore(*programs(forward, query, key, threads=ROWS_TILES.consumers + 2)) > 0


def test_a_rows_forwards_tmem_store_and_load_wait_mutations_are_caught():
    """Dropping/reordering `tmem_store`, `tmem_commit`, or `tmem_load_wait` is caught by `explore`."""
    from ring_protocol import Violation, explore, programs

    query = key = jnp.ones((1, 256, 1, 128), jnp.bfloat16)
    threads, arrivals = programs(_placed_forward(ROWS_TILES, template.spans(256, 256, 1)), query, key,
                                 threads=ROWS_TILES.consumers + 1)
    assert explore(threads, arrivals) > 0
    (consumer,) = [pos for pos, prog in enumerate(threads) if any(ev.kind == "tmem_store" for ev in prog)]
    base = list(threads[consumer])
    stores = [pos for pos, ev in enumerate(base) if ev.kind == "tmem_store"]
    mutations = (
        ("left out", "unwritten"), ("published early", "unwritten"), ("reused turn left out", "unwritten"),
        ("load wait left out", "unordered"), ("late wait", "unordered"),
    )
    for mutation, expected in mutations:
        prog = list(base)
        if mutation == "left out":
            del prog[stores[0]]
        elif mutation == "published early":
            commit = next(pos for pos in range(stores[0], len(prog)) if prog[pos].kind == "tmem_commit")
            arrival = next(pos for pos in range(commit, len(prog)) if prog[pos].kind == "arrive")
            prog.insert(arrival, prog.pop(commit))
        elif mutation == "reused turn left out":
            del prog[stores[2]]
        elif mutation == "load wait left out":
            del prog[next(pos for pos, ev in enumerate(prog) if ev.kind == "tmem_load_wait")]
        else:
            wait = next(pos for pos, ev in enumerate(prog) if ev.kind == "tmem_load_wait")
            prog.insert(stores[0], prog.pop(wait))
        with pytest.raises(Violation) as found:
            explore([*threads[:consumer], prog, *threads[consumer + 1:]], arrivals)
        assert found.value.kind == expected, mutation


def test_a_rows_forwards_query_prologue_releases_its_issuer_once_formed_in_every_interleaving():
    """A query prologue on tcgen05's rows: its consumer forms the loaded query in place (`_prologued`) and
    then releases its issuer (`_query_ready`), every interleaving holding; its release moved before its
    first store of the formed query is caught, the issuer's product reading the query as the consumer
    writes it."""
    from ring_protocol import Violation, explore, programs

    weight = Side(jnp.ones((1, 128), jnp.float32), template.Kind.WIDTH)
    hooks = template.Hooks(query=Hook(lambda x, _positions, w: (x * w).astype(x.dtype), (weight,)))
    query = key = jnp.ones((1, 256, 1, 128), jnp.bfloat16)
    threads, arrivals = programs(_placed_forward(ROWS_TILES, template.spans(256, 256, 1), hooks), query, key,
                                 threads=ROWS_TILES.consumers + 1)
    assert explore(threads, arrivals) > 0
    consumer = list(threads[0])
    written = next(pos for pos, ev in enumerate(consumer)
                   if ev.kind == "write" and ev.at[0].startswith("smem"))
    released = next(pos for pos in range(written, len(consumer)) if consumer[pos].kind == "arrive")
    consumer.insert(written, consumer.pop(released))
    with pytest.raises(Violation) as found:
        explore([consumer, *threads[1:]], arrivals)
    assert found.value.kind in {"unordered", "unfenced"}, found.value


@pytest.mark.parametrize(("tiles", "width", "call"),
                         [(ROWS_TILES, 256, "full"), (ROWS_PAIR_TILES, 64, "causal")],
                         ids=["one-d256-full", "two-d64-causal"])
def test_the_forward_on_tcgen05s_rows_at_d256_holds_every_property_in_every_interleaving(tiles, width, call):
    """Q-in-TMEM forward placements (1-consumer d256 and 2-consumer d64): consumer-owned Q copies and every
    interleaving hold under `ring_protocol.explore`."""
    from ring_protocol import explore, programs

    from dew.nn.kernels.templates import attention_mosaic_forward as forward_mod

    tmem = generation.gpu_target("sm100").tmem_columns
    if tiles == ROWS_TILES:
        for candidate, cand_width, expected in ((ROWS_TILES, 256, True), (ROWS_PAIR_TILES, 64, True),
                                                (ROWS_PAIR_TILES, 128, False)):
            products = forward_mod.forward_products(placed.ROWS, candidate, cand_width, jnp.bfloat16,
                                                    ahead=True, query_width=cand_width, tmem_columns=tmem)
            with generation.assumed("sm90"):
                scratch = placed.ROWS.product_scratch(*products)
            assert (placed.QUERY in scratch) is expected
            cols = placed.ROWS.product_columns(products)
            assert cols <= tmem
            assert (placed.FACTORS in scratch) is placed.ROWS.corrects(candidate.consumers, cols, tmem)
    query = key = jnp.ones((1, 256, 1, width), jnp.bfloat16)
    spans = template.spans(256, 256, 1, **CALLS[call])
    launch_products = forward_mod.forward_products(placed.ROWS, tiles, width, jnp.bfloat16, ahead=True,
                                                   query_width=width, tmem_columns=tmem)
    launch_tmem = placed.ROWS.product_columns(launch_products)
    threads, arrivals = programs(
        _placed_forward(tiles, spans), query, key,
        threads=tiles.consumers + 1 + len(corrections.joined(placed.ROWS, tiles.consumers, launch_tmem,
                                                             tmem)),
        rare=False)
    (issuer,) = [thread for thread in threads if any(ev.kind == "product" for ev in thread)]
    q_smem = _consumer_q_smem(threads, tiles.consumers)
    waiters: dict[object, set[int]] = {}
    for c in range(tiles.consumers):
        for ev in threads[c]:
            if ev.kind == "wait":
                waiters.setdefault(ev.at[0], set()).add(c)
    owner_of = {barrier: next(iter(owners)) for barrier, owners in waiters.items() if len(owners) == 1}
    committed_bars = {ev.at[0] for ev in issuer if ev.kind == "committed"}
    scored_of = {
        next(ev.at[0] for ev in threads[c]
             if ev.kind == "wait" and owner_of.get(ev.at[0]) == c and ev.at[0] in committed_bars): c
        for c in range(tiles.consumers)}
    copies = _tmem_q_copies(issuer)
    assert len(copies) == tiles.consumers
    written_at = {dst: pos for pos, dst, _ in copies}
    tmem_source = {dst: src for _, dst, src in copies}
    assert set(tmem_source.values()) == set(q_smem.values())
    score_mmas = []
    for pos, ev in enumerate(issuer):
        if ev.kind == "product" and len(ev.argument) == 2:
            next_commit = next((later for later in issuer[pos + 1:] if later.kind == "committed"), None)
            if next_commit is not None and next_commit.at[0] in scored_of:
                score_mmas.append((pos, ev, scored_of[next_commit.at[0]]))
    assert len(score_mmas) >= tiles.consumers
    seen_consumers = set()
    for pos, ev, consumer in score_mmas:
        q_srcs = [src for src in ev.argument if src in written_at]
        assert len(q_srcs) == 1 and written_at[q_srcs[0]] < pos
        assert tmem_source[q_srcs[0]] == q_smem[consumer]
        seen_consumers.add(consumer)
    assert seen_consumers == set(range(tiles.consumers))
    assert explore(threads, arrivals) > 0


def test_an_empty_walk_on_tcgen05s_rows_skips_the_q_tmem_copy():
    """Empty consumers issue zero `async_copy_smem_to_tmem` copies while live consumers still issue theirs."""
    from ring_protocol import explore, programs

    query = key = jnp.ones((1, 256, 1, 64), jnp.bfloat16)
    spans_mixed = template.KeySpans(
        start=jnp.zeros((1, 256), jnp.int32),
        end=jnp.concatenate([jnp.zeros((1, 128), jnp.int32), jnp.full((1, 128), 128, jnp.int32)], axis=1),
        query_ids=None, key_ids=None, keys=256)
    mixed_maps = {5: np.array([[0, 0]], np.int32), 6: np.array([[0, 2]], np.int32),
                  7: np.array([[0, 0]], np.int32), 8: np.array([[0, 2]], np.int32)}
    threads, arrivals = programs(_placed_forward(ROWS_PAIR_TILES, spans_mixed), query, key,
                                 threads=ROWS_PAIR_TILES.consumers + 1, rare=False,
                                 known=lambda pos, _aval: mixed_maps.get(pos))
    (issuer,) = [thread for thread in threads if any(ev.kind == "product" for ev in thread)]
    q_smem = _consumer_q_smem(threads, ROWS_PAIR_TILES.consumers)
    copies = _tmem_q_copies(issuer)
    assert len(copies) == 1 and copies[0][2] == q_smem[1] and copies[0][2] != q_smem[0]
    assert explore(threads, arrivals) > 0

    q1 = k1 = jnp.ones((1, 128, 1, 64), jnp.bfloat16)
    spans_empty = template.KeySpans(start=jnp.zeros((1, 128), jnp.int32), end=jnp.zeros((1, 128), jnp.int32),
                                    query_ids=None, key_ids=None, keys=128)
    empty_maps = {5: np.array([[0]], np.int32), 6: np.array([[0]], np.int32),
                  7: np.array([[0]], np.int32), 8: np.array([[0]], np.int32)}
    threads_e, arrivals_e = programs(_placed_forward(ROWS_TILES, spans_empty), q1, k1,
                                     threads=ROWS_TILES.consumers + 1, rare=False,
                                     known=lambda pos, _aval: empty_maps.get(pos))
    assert all(_tmem_q_copies(thread) == [] for thread in threads_e) and explore(threads_e, arrivals_e) > 0


def test_placed_forward_uses_rounded_tmem_residency_for_query_placement():
    """Placed forward uses rounded TMEM/SMEM residency for Q-in-TMEM, nonuniform tails, `CORRECTION`, and
    short-circuiting `proposes`."""
    from jax._src.pallas.mosaic_gpu import primitives as gpu_primitives


    def has_tmem_copy(jaxpr) -> bool:
        return any(eq.primitive is gpu_primitives.async_copy_smem_to_tmem_p
                   for eq in programs.equations(jaxpr))

    def traced_models(jaxpr) -> list:
        found = []
        for eq in programs.equations(jaxpr):
            name = eq.params.get("name")
            if isinstance(name, str):
                kernel, launch, _ = kernel_names.kernel_of(name)
                if (launch is not None and (record := refusals.traced(launch)) is not None
                        and getattr(record.config, "family", None) == "tcgen05.rows"
                        and kernel in record.kernels):
                    found.append(record.kernels[kernel])
        return found

    target = generation.gpu_target("sm100")
    spans = template.spans(128, 256, 1)
    v32_tiles = dataclasses.replace(ROWS_TILES, columns=32)
    smem_tiles = dataclasses.replace(ROWS_TILES, stages=5)
    for q_width, v_width, pinned, expect_cols, expect_copy, expect_most in (
            (64, 32, v32_tiles, 192, True, 2), (128, 128, ROWS_TILES, 256, False, 2),
            (128, 64, smem_tiles, 256, True, 1)):
        q = jnp.ones((1, 128, 1, q_width), jnp.bfloat16)
        k = jnp.ones((1, 256, 1, q_width), jnp.bfloat16)
        v = jnp.ones((1, 256, 1, v_width), jnp.bfloat16)
        op = attention_mosaic.MosaicForward(scale=q_width ** -0.5, keys=256, form="full", natural=True)
        ba = op.bind(q, k, v, None, None, None, None, (), (), None,
                     residuals=template.Kept.NONE, interpret=False)
        with generation.assumed("sm100"), _pinned(pinned):
            assert op.tmem_columns(ba, pinned, target) == expect_cols
            assert op.resident(ba, pinned, target) == expect_most
            traced = jax.make_jaxpr(lambda q_, k_, v_: attention_mosaic.forward(
                q_, k_, v_, spans, natural=True, interpret=False))(q, k, v).jaxpr
        assert has_tmem_copy(traced) is expect_copy
        models = traced_models(traced)
        assert models and all(model.most == expect_most for model in models), models

    def block_copies(jaxpr) -> dict[int, bool]:
        return {
            eq.invars[2].aval.shape[-1]: any(
                has_tmem_copy(sub) for sub in jax.extend.core.jaxprs_in_params(eq.params))
            for eq in programs.equations(jaxpr)
            if (isinstance(name := eq.params.get("name"), str)
                and (launch := kernel_names.kernel_of(name)[1]) is not None
                and (record := refusals.traced(launch)) is not None
                and getattr(record.config, "family", None) == "tcgen05.rows")}

    q64, k64 = jnp.ones((1, 128, 1, 64), jnp.float16), jnp.ones((1, 256, 1, 64), jnp.float16)
    for v_width, expected_blocks in ((192, {192: True, 64: True}), (320, {192: True, 128: False})):
        v_arr = jnp.ones((1, 256, 1, v_width), jnp.float16)
        with generation.assumed("sm100"), _pinned(dataclasses.replace(ROWS_TILES, columns=192)):
            tail_traced = jax.make_jaxpr(lambda q_, k_, v_: attention_mosaic.forward(
                q_, k_, v_, spans, natural=True, interpret=False))(q64, k64, v_arr).jaxpr
        assert block_copies(tail_traced) == expected_blocks
    v192 = jnp.ones((1, 256, 1, 192), jnp.float16)
    op_192 = attention_mosaic.MosaicForward(scale=64 ** -0.5, keys=256, form="full", natural=True)
    ba_192 = op_192.bind(q64, k64, v192, None, None, None, None, (), (), None,
                         residuals=template.Kept.NONE, interpret=False)
    with generation.assumed("sm100"):
        assert op_192.planned_roles(ba_192, dataclasses.replace(ROWS_TILES, columns=192), target) == (
            ((corrections.CORRECTION, 1),), None)
        assert op_192.planned_roles(ba_192, dataclasses.replace(ROWS_TILES, columns=128), target) == (
            (), None)
    bwd = attention_mosaic.MosaicBackward(scale=128 ** -0.5, keys=256, form="full")
    called = False

    def boom() -> bool:
        nonlocal called
        called = True
        return False

    assert bwd.proposes(ba, KEYS_TILES["fused"], target, held=boom) is True and not called


@INTERPRETS
def test_the_forward_on_tcgen05s_rows_streams_values_its_keys_columns_as_handed_interpreted():
    """`in_key=True` forward on `tcgen05.rows` holds Check 1 against reference under the interpreter."""
    shape = (1, 128, 1, 64)
    spans = template.spans(shape[1], shape[1], shape[0], causal=True)

    def draw(seed: int):
        return tuple(jax.random.normal(stream, shape, jnp.float32).astype(jnp.bfloat16)
                     for stream in jax.random.split(jax.random.key(seed), 2))

    def ours(query, key):
        with generation.assumed("sm100"), tuning.pinned({attention_mosaic.MosaicForward: ROWS_TILES}):
            return attention_mosaic.forward(query, key, key, spans, None, interpret=True, in_key=True)

    assert_as_exact(jax.jit(ours), jax.jit(lambda q, k: template.reference(q, k, k, spans)),
                    draw, "tcgen05.rows in_key forward", seeds=SEEDS)


@INTERPRETS
def test_a_training_hooked_or_sunk_forward_on_tcgen05s_rows_holds_check_1_interpreted():
    """A training forward under a softcap keeping its output rows (`Kept.OUTPUT`), the gated models' training
    walk whose gate the route applies past it, and its anchored training walk (`Kept.SPLIT`, its peaks found
    on its relaunch family's walk), an inference forward storing an fp32 output, one under an
    output gate taking each block of columns as it leaves tensor memory, and one starting from its sinks'
    valueless state, over keys and where a consumer's rows see none (its sums no product's, zeros), each
    on `tcgen05.rows`, hold Check 1 against the reference under the interpreter."""
    shape, kv = (1, 256, 2, 64), (1, 256, 1, 64)
    spans = template.spans(shape[1], shape[1], shape[0], causal=True)
    capped = template.Hooks(score=Hook(template.Capped(30.0)))
    sunk = template.Hooks(initial=template.sinks(jnp.linspace(-1.0, 1.0, shape[2]), shape[0], shape[1],
                                                 shape[3]))
    unwalked = template.KeySpans(
        start=jnp.zeros((1, 256), jnp.int32), query_ids=None, key_ids=None, keys=256,
        end=jnp.concatenate([jnp.zeros((1, 128), jnp.int32), jnp.full((1, 128), 128, jnp.int32)], axis=1))

    def draw(seed: int):
        streams = jax.random.split(jax.random.key(seed), 4)
        return tuple(jax.random.normal(stream, size, jnp.float32).astype(jnp.bfloat16)
                     for stream, size in zip(streams, (shape, kv, kv, shape), strict=True))

    def ours(q, k, v, gate):
        with generation.assumed("sm100"), tuning.pinned({attention_mosaic.MosaicForward: ROWS_TILES}):
            trained = attention_mosaic.forward(q, k, v, spans, capped, residuals=template.Kept.OUTPUT,
                                               interpret=True)[0]
            wide = attention_mosaic.forward(q, k, v, spans, None, interpret=True, out_dtype="float32")
            anchored = attention_mosaic.forward(q, k, v, spans, capped, residuals=template.Kept.SPLIT,
                                                interpret=True)[0]
            walked = {"trained": trained, "wide": wide, "anchored": anchored,
                      "gated": attention_mosaic.forward(q, k, v, spans, _gated_output(gate), interpret=True),
                      "sunk": attention_mosaic.forward(q, k, v, spans, sunk, interpret=True)}
        # Its first consumer's rows see no key: its walk of no step stores its sink's zeros.
        with generation.assumed("sm100"), tuning.pinned({attention_mosaic.MosaicForward: ROWS_PAIR_TILES}):
            unwalked_out = attention_mosaic.forward(q, k, v, unwalked, sunk, interpret=True)
        return {**walked, "sunk-unwalked": unwalked_out}

    def reference(q, k, v, gate):
        # The fp32 output's truth the reference's own at the inputs' width (float64 for the truth's).
        return {"trained": template.reference(q, k, v, spans, capped),
                "anchored": template.reference(q, k, v, spans, capped),
                "wide": template.reference(q, k, v, spans),
                "gated": template.reference(q, k, v, spans, _gated_output(gate)),
                "sunk": template.reference(q, k, v, spans, sunk),
                "sunk-unwalked": template.reference(q, k, v, unwalked, sunk)}

    assert_as_exact(jax.jit(ours), jax.jit(reference), draw, "tcgen05.rows hooked and sunk forwards",
                    seeds=SEEDS)


@INTERPRETS
def _turned_quarter(x, positions, weight, cos, sin):
    """QSA's heads' prologue: normed, a quarter of each turned by its rows' angles, the rest as normed."""
    from test_attention_prologues import normed

    wide = normed(x, positions, weight).astype(jnp.promote_types(x.dtype, jnp.float32))
    quarter = x.shape[-1] // 4
    half = quarter // 2
    first, second, rest = wide[:, :half], wide[:, half:quarter], wide[:, quarter:]
    cos, sin = cos[:, :half].astype(wide.dtype), sin[:, :half].astype(wide.dtype)
    return jnp.concatenate([first * cos - second * sin, second * cos + first * sin, rest],
                           axis=-1).astype(x.dtype)


@INTERPRETS
def test_a_forward_on_tcgen05s_rows_forms_its_query_prologue_before_its_issuer_reads_it_interpreted():
    """A query prologue on `tcgen05.rows`, its consumer's to form in place 64 rows at a time before its issuer
    reads the query (`_prologued`, `_query_ready`): a normed rotation (QK-norm and RoPE), a weighing by
    position, and QSA's quarter turned by its rows' angles (`Kind.OUTPUT` sides), on one consumer and two, an
    inference walk and a training walk keeping its output rows, each launch taking the prologue in its kernel
    (`_forward_call`), hold Check 1 against the reference under the interpreter."""
    from test_attention_prologues import _angles, drawing, frequencies, rotated, weighed

    tokens, width = 256, 64
    spans = template.spans(tokens, tokens, 1, causal=True)
    cos, sin = _angles(width, tokens)
    launches = (("rotated", ROWS_TILES, template.Kept.NONE), ("weighed", ROWS_TILES, template.Kept.NONE),
                ("turned", ROWS_TILES, template.Kept.OUTPUT), ("turned", ROWS_PAIR_TILES, template.Kept.NONE))

    def prologues(qw):
        weight, turns = Side(qw, template.Kind.WIDTH), Side(frequencies(width), template.Kind.WIDTH)
        return {"rotated": template.Hooks(query=Hook(rotated, (weight, turns))),
                "weighed": template.Hooks(query=Hook(weighed, (weight, turns))),
                "turned": template.Hooks(query=Hook(_turned_quarter, (weight, cos, sin)))}

    def named(name, tiles, kept) -> str:
        return f"{name}-c{tiles.consumers}-{kept.name.lower()}"

    def ours(q, k, v, qw):
        hooks, found = prologues(qw), {}
        for name, tiles, kept in launches:
            with generation.assumed("sm100"), tuning.pinned({attention_mosaic.MosaicForward: tiles}):
                out = attention_mosaic.forward(q, k, v, spans, hooks[name], residuals=kept, interpret=True)
            found[named(name, tiles, kept)] = out if kept is template.Kept.NONE else out[0]
        return found

    def reference(q, k, v, qw):
        hooks = prologues(qw)
        return {named(name, tiles, kept): template.reference(q, k, v, spans, hooks[name])
                for name, tiles, kept in launches}

    def draw(seed: int):
        return drawing(jnp.bfloat16, width, tokens)(seed)[:4]

    q, k, v, qw = draw(0)
    for name, tiles, kept in launches:
        with generation.assumed("sm100"), tuning.pinned({attention_mosaic.MosaicForward: tiles}):
            op, _ = attention_mosaic.bind_forward(q, k, v, spans, prologues(qw)[name], scale=None,
                                                  natural=attention_mosaic.NATURAL, residuals=kept,
                                                  in_key=False)
        assert op.query_mod is not None, named(name, tiles, kept)
    assert_as_exact(jax.jit(ours), jax.jit(reference), draw, "tcgen05.rows query prologues", seeds=SEEDS)


def test_a_ragged_training_walk_on_tcgen05s_rows_finds_a_maximum_in_its_last_keys_interpreted():
    """A capped anchored training walk on `tcgen05.rows` over 192 keys, its walk on 64-key tiles and its peaks
    on a 128-key relaunch tile (a completed config's own, kept), finds each row's maximum in its last 64 keys:
    the call padded to both tiles' multiple, Check 1 against the reference."""
    shape, kv = (1, 128, 2, 64), (1, 192, 1, 64)
    spans = template.spans(shape[1], kv[1], shape[0])
    capped = template.Hooks(score=Hook(template.Capped(30.0)))
    pin = attention_mosaic.Tiles(128, 64, 2, 1, family="tcgen05.rows", relaunch_family="tcgen05.chunks",
                                 relaunch_q=64, relaunch_k=128, relaunch_consumers=1)

    def draw(seed: int):
        streams = jax.random.split(jax.random.key(seed), 3)
        q, k, v = (jax.random.normal(stream, size, jnp.float32)
                   for stream, size in zip(streams, (shape, kv, kv), strict=True))
        # Each row's largest logits in the keys past the relaunch's first tile.
        k = k.at[:, 160:].multiply(4.0)
        return tuple(array.astype(jnp.bfloat16) for array in (q, k, v))

    def ours(q, k, v):
        with generation.assumed("sm100"), tuning.pinned({attention_mosaic.MosaicForward: pin}):
            return attention_mosaic.forward(q, k, v, spans, capped, residuals=template.Kept.SPLIT,
                                            interpret=True)[0]

    assert_as_exact(jax.jit(ours), jax.jit(lambda q, k, v: template.reference(q, k, v, spans, capped)), draw,
                    "tcgen05.rows ragged anchored walk", seeds=SEEDS)


def test_a_blackwell_forward_moves_part_of_its_exponentials_onto_the_lanes():
    """A B200's fast 16-bit forward at width 32 walking 128-key tiles, whose step its special-function units
    bound past its other work, splits each step's exponentials with the fp32 lanes
    (`attention_mosaic_launch.emulated_unit`, `exponentials.split_launch`: FlashAttention 4's mix): its walk
    takes 2^x of fewer columns of a logit tile than its key tile on those units, on either tcgen05 family."""
    spans = template.spans(1024, 1024, 1, causal=True)
    q, k = _sd(1, 1024, 4, 32, dtype=jnp.bfloat16), _sd(1, 1024, 2, 32, dtype=jnp.bfloat16)
    for tiles in (attention_mosaic.Tiles(128, 128, 2, 1, family="tcgen05.rows"),
                  attention_mosaic.Tiles(64, 128, 3, 2, family="tcgen05.chunks")):
        with generation.assumed("sm100"), tuning.pinned({attention_mosaic.MosaicForward: tiles}):
            traced = jax.make_jaxpr(lambda q, k: attention_mosaic.forward(q, k, k, spans))(q, k)
        widths = {programs.shape_of(eqn.invars[0])[-1] for eqn in programs.equations(traced.jaxpr)
                  if eqn.primitive is jax.lax.exp2_p and len(programs.shape_of(eqn.invars[0])) == 2}
        assert widths and max(widths) < tiles.block_k, (tiles.family, widths)


@INTERPRETS
def test_the_walked_backward_at_width_256_holds_check_1_interpreted():
    """Causal B200 walked backward at width 256 holds Check 1 interpreted (`tcgen05.queries` whole-width +
    `tcgen05.keys` apart by output: a pass of dK, its scores and their cotangents, and one of dV, its scores
    alone, each its sum's whole width in tensor memory, where dK and dV together pass it); natively derived
    over a pair at 64 key rows a CTA, dK and dV in one launch (`placed.Tcgen05PairedKeys64`), which no
    interpreted launch takes."""
    spans = template.spans(256, 256, 1, **CALLS["causal"])
    target = generation.gpu_target("sm100")
    with generation.assumed(target):
        op, ba = _bound_backward(_sd(1, 256, 2, 256), _sd(1, 256, 1, 256), spans)
        # Natively its dK/dV launch is priced on one CTA and over a pair (`placed.Tcgen05PairedKeys`, and at
        # 64 key rows a CTA, `placed.Tcgen05PairedKeys64`), which no interpreted launch takes.
        offered = {config.dkv.family for config in op._offered(ba, target)}
        derived = op.derived(ba, target)
    assert offered == {"tcgen05.keys", "tcgen05.keys.pair", "tcgen05.keys.pair64"}
    assert (derived is not None and derived.family == "tcgen05.queries" and derived.columns == 1
            and derived.dkv.family == "tcgen05.keys.pair64" and derived.dkv.columns == 1
            and not derived.outputs), derived
    _check_spans("causal", spans, (1, 256, 2, 1), interpret=True, backward=True, width=256,
                 pins=(None, None), target=target)


@INTERPRETS
@pytest.mark.parametrize("form", ["fused", "two launches"])
def test_a_placed_keys_first_backward_in_the_folded_form_holds_check_1_interpreted(form):
    """A B200's keys-first dK/dV walk (`KEYS_TILES`), fused and in two launches, at width 128 in the folded
    fast form (`folds`: each score's weight its power of two less its row's normalizer, its cotangent about
    its row's centre, two rows' statistics a score of the plain form's four) holds Check 1 interpreted over
    a causal call of two query heads a key head."""
    spans = template.spans(256, 256, 1, **CALLS["causal"])
    _check_spans("causal", spans, (1, 256, 2, 1), interpret=True, backward=True, width=128,
                 pins=(None, KEYS_TILES[form]), target=generation.gpu_target("sm100"))


@INTERPRETS
@pytest.mark.parametrize(("hooks", "width"), [("softcap", 128), ("softcap", 256), ("alibi", 128),
                                              ("key-bias", 128), ("temperature", 128),
                                              ("softcap-sinks-alibi", 128), ("tile-bias", 128),
                                              ("band-bias", 128)])
def test_a_blackwell_hooked_training_backward_walks_tcgen05_and_holds_check_1_interpreted(hooks, width):
    """A B200's hooked training backward (a softcap, Gemma 2's and Inkling's; ALiBi's head slopes, BLOOM's; a
    key's bias; a query's temperature; a bias over every score, a tile's, and one over a band of them, T5's
    and Swin's) derives tcgen05's role-placed walks, its dQ queries first and its dK and dV keys first, each
    reading its hook's parameters a part at a time, summing their slopes and storing a tile's gradient a part
    at a time, not mma.sync's, and its forward and backward hold Check 1 interpreted over a causal call of two
    query heads a key head."""
    from test_attention_mosaic_compile import _gated_backward
    from test_attention_triton import SCORE_HOOKS

    *_, derived = _gated_backward("sm100", width, accurate=False, hooks=hooks)
    assert (derived is not None and derived.family == "tcgen05.queries"
            and derived.dkv.family.startswith("tcgen05.keys")), derived
    spans = template.spans(256, 256, 1, **CALLS["causal"])
    _check_spans("causal", spans, (1, 256, 2, 1), interpret=True, backward=True, include_forward=True,
                 width=width, score=SCORE_HOOKS[hooks], pins=(None, None),
                 target=generation.gpu_target("sm100"))


@INTERPRETS
def test_a_key_biased_blackwell_backward_in_two_dkv_column_shares_holds_check_1_interpreted():
    """A B200's key-biased width-128 training backward on tcgen05's placed walks, its dK/dV launch in two
    column shares (`dkv_columns`), the first alone summing the key's slopes, each of its consumers its own
    copy: its forward and backward hold Check 1 interpreted over a causal call of two query heads a key
    head (a later share summed slopes it holds no gradient of, and its trace raised)."""
    from test_attention_triton import SCORE_HOOKS

    pin = attention_mosaic.BackwardTiles(128, 32, 2, 1, family="tcgen05.queries", dkv_family="tcgen05.keys",
                                         dkv_consumers=2, dkv_blocks=(64, 128), dkv_columns=2)
    spans = template.spans(256, 256, 1, **CALLS["causal"])
    _check_spans("causal", spans, (1, 256, 2, 1), interpret=True, backward=True, include_forward=True,
                 width=128, score=SCORE_HOOKS["key-bias"], pins=(None, pin),
                 target=generation.gpu_target("sm100"))


@INTERPRETS
def test_the_shared_keys_chunks_backward_at_width_256_holds_check_1_interpreted(without_deterministic_ops):
    """Fused shared-keys `tcgen05.chunks` backward at width 256 with sigmoid gate `output_mod`, GQA shared
    KV rows, and packed document resets crossing tile and consumer boundaries holds Check 1."""
    from test_attention_mosaic import _drawn, gated_step

    from dew.nn.kernels.templates.hooks import Side
    from dew.nn.mixers.attention import gated as gate_fn

    del without_deterministic_ops
    docs = jnp.asarray([[*[1] * 96, *[2] * 64, *[3] * 32]], jnp.int32)
    spans = template.spans(192, 192, 1, causal=True, segment_ids=docs)
    coop = attention_mosaic.BackwardTiles(64, 64, 2, 2, fused=True, family="tcgen05.chunks",
                                          shared_keys=True)
    target = generation.gpu_target("sm103")

    draw = _drawn((1, 192, 4, 2), jnp.bfloat16, width=256, gate=True)

    def apply_gate(out, gate):
        return template.output_hooked_rows(
            out, lambda o, s: gate_fn(o, s, "sigmoid"), (Side(gate, template.Kind.OUTPUT),)).astype(
            gate.dtype)

    def ours(query, key, value, gate, dout):
        with generation.assumed(target, interpreted=True), _pinned(backward=coop):
            fwd = attention_mosaic.forward(
                query, key, value, spans, None, residuals=template.Kept.OUTPUT, out_dtype=jnp.float32,
                interpret=True)
            assert not isinstance(fwd, attention_mosaic.SplitOutput)
            raw, peak, total, *_ = fwd
            gated, pull_gate = jax.vjp(apply_gate, raw, gate)
            dout_raw, dgate = pull_gate(dout)
            grads = attention_mosaic.backward(
                query, key, value, spans, None, dout_raw.astype(query.dtype),
                residuals=template.OutputResiduals(raw, peak, total), accurate=False, interpret=True)
            return gated, grads.query, grads.key, grads.value, dgate

    assert_as_exact(jax.jit(ours), jax.jit(gated_step(template.reference, spans)), draw,
                    "tcgen05.chunks shared-keys d256 gated packed GQA backward", seeds=SEEDS)


@INTERPRETS
def test_a_keys_first_walk_of_each_key_heads_group_holds_check_1_interpreted():
    """A B200's keys-first dK/dV walk of a GQA call takes its key head's group of query heads in turn, one
    walk of their steps, their sums in tensor memory across them (`walked_group`, on a GPU of one
    multiprocessor so its key heads' programs fill it): fused and as two launches it holds Check 1."""
    lone = dataclasses.replace(generation.gpu_target("sm100"), multiprocessors=1)
    spans = template.spans(256, 256, 1, **CALLS["causal"])
    for tiles in (KEYS_TILES["fused"], KEYS_TILES["two launches"]):
        _check_spans("causal", spans, (1, 256, 4, 1), interpret=True, backward=True, pins=(None, tiles),
                     target=lone)


@pytest.mark.parametrize("family", ["tcgen05.keys", "tcgen05.keys.pair"])
def test_a_folded_placed_walk_reads_its_rows_statistics_from_its_rings_alone(family):
    """A B300's fused keys-first backward in the folded form, its dK/dV walked on one CTA or a pair
    (`streamed_statistics`): its compute warpgroups read each step's rows' normalizer and centre from the
    slot its producer loaded a step ahead, so its launch's body loads none of the rows' statistics from
    device memory, where each part of each step loaded them there, its warpgroups waiting on each first use
    (a B300's 32 query heads over 8 at 32768 tokens: long scoreboard 63% of their samples)."""
    tokens = 512
    spans = template.spans(tokens, tokens, 1, causal=True)
    query, key = _sd(1, tokens, 4, 128), _sd(1, tokens, 2, 128)
    tiles = (KEYS_TILES["fused"] if family == "tcgen05.keys"
             else _paired_offer(query, key, lambda: spans, "sm103", fused=True))

    def backward(q, k, v, dout, saved):
        with tuning.pinned({attention_mosaic.MosaicBackward: tiles}):
            grads = attention_mosaic.backward(q, k, v, spans, None, dout, residuals=saved, accurate=False)
        return grads.query, grads.key, grads.value

    with generation.assumed("sm103"):
        traced = jax.make_jaxpr(backward)(query, key, key, query, _abstract_residuals(query.shape))
    bodies = [eq.params["jaxpr"] for eq in programs.equations(traced.jaxpr)
              if eq.primitive in programs.NATIVE_KERNELS and "dkv" in str(eq.params.get("name", ""))]
    assert bodies, "the backward launches its dK/dV walk"
    # A row statistic's array, `[batch, heads, queries]` in fp32, where its rings' slots are `[stages, rows]`.
    read = [inner.primitive.name for body in bodies
            for inner in programs.equations(getattr(body, "jaxpr", body))
            if inner.primitive.name in ("load", "get") and inner.invars
            and len(getattr(inner.invars[0].aval, "shape", ())) == 3
            and getattr(inner.invars[0].aval, "dtype", None) == jnp.float32]
    assert not read, read


def test_a_fused_walks_dq_ring_and_its_reducer_hold_every_property_in_every_interleaving():
    """Fused keys-first backward (`KEYS_TILES["fused"]`) dQ ring + reducer warps hold every interleaving."""
    from ring_protocol import explore, programs

    query = key = jnp.ones((1, 128, 1, 64), jnp.bfloat16)
    spans = template.spans(128, 128, 1, **CALLS["causal"])
    with generation.assumed("sm100"), _pinned(attention_mosaic.Tiles(64, 64, 2, 2, family="tcgen05.chunks")):
        _, *residuals = jax.eval_shape(lambda q, k, v: attention_mosaic.forward(
            q, k, v, spans, None, residuals=template.Kept.SPLIT), query, key, key)

    residuals = jax.tree.map(lambda shaped: jnp.zeros(shaped.shape, shaped.dtype), tuple(residuals))
    threads, arrivals = programs(_placed_backward(KEYS_TILES["fused"], spans), query, key, query, residuals,
                                 threads=_walked_warpgroups(KEYS_TILES["fused"]))
    assert explore(threads, arrivals) > 0


def test_a_fused_walk_of_each_key_heads_group_holds_every_property_in_every_interleaving():
    """A fused keys-first walk of a key head's group of two query heads (`walked_group`, on a GPU of one
    multiprocessor): its loader's, issuer's, compute warpgroups' and dQ reducers' turns run on from one
    head's steps into the next's, every interleaving holding."""
    from ring_protocol import explore, programs

    query, key = jnp.ones((1, 128, 2, 64), jnp.bfloat16), jnp.ones((1, 128, 1, 64), jnp.bfloat16)
    spans = template.spans(128, 128, 1, **CALLS["causal"])
    with generation.assumed("sm100"), _pinned(attention_mosaic.Tiles(64, 64, 2, 2, family="tcgen05.chunks")):
        _, *residuals = jax.eval_shape(lambda q, k, v: attention_mosaic.forward(
            q, k, v, spans, None, residuals=template.Kept.SPLIT), query, key, key)

    residuals = jax.tree.map(lambda shaped: jnp.zeros(shaped.shape, shaped.dtype), tuple(residuals))
    lone = dataclasses.replace(generation.gpu_target("sm100"), multiprocessors=1)
    threads, arrivals = programs(_placed_backward(KEYS_TILES["fused"], spans, lone), query, key, query,
                                 residuals, threads=_walked_warpgroups(KEYS_TILES["fused"]))
    assert explore(threads, arrivals) > 0


@pytest.mark.parametrize(("pair", "width"), [("paired", 64), ("paired 64", 128)])
def test_the_paired_keys_walk_holds_every_property_in_every_interleaving(pair, width):
    """The dK/dV walk over a pair of CTAs (`KEYS_TILES["paired"]`, `placed.Tcgen05PairedKeys`; at 64 key rows
    a CTA, `["paired 64"]`, `placed.Tcgen05PairedKeys64`, its turns read whole in the collective layout, its
    lefts staged in shared memory and given past their stores' fence, each sum stored through the stage its
    resident keys and values hold, `plgpu.RefUnion`, once the walk's last products are done): each CTA's
    resident keys copied partitioned onto the leader's barrier, its halves of each step's streams, the
    leader's products over both CTAs and their commits on both, and both CTAs' given lefts at the leader's
    barrier hold every interleaving of a step (one tile of queries: a second's interleavings over the pair's
    eight programs pass the checker's bounds); with the partner's given lefts withheld the leader's products
    wait."""
    from ring_protocol import Violation, explore, programs

    query, key = jnp.ones((1, 64, 1, width), jnp.bfloat16), jnp.ones((1, 256, 1, width), jnp.bfloat16)
    spans = template.spans(64, 256, 1)
    # The dK/dV launch, after the dQ launch's.
    threads, arrivals = programs(_placed_backward(KEYS_TILES[pair], spans), query, key, query,
                                 _residuals(query.shape), threads=3, launch=1, cluster=2)
    assert explore(threads, arrivals) > 0
    partner = range(len(threads) // 2, len(threads))
    thread, position = next((thread, position) for thread in partner
                            for position, event in enumerate(threads[thread])
                            if event.kind == "arrive" and event.at[0].startswith("c0."))
    withheld = [*threads[:thread], threads[thread][:position] + threads[thread][position + 1:],
                *threads[thread + 1:]]
    with pytest.raises(Violation):
        explore(withheld, arrivals)


def test_the_fused_paired_keys_walk_holds_every_property_in_every_interleaving():
    """The fused dK/dV and dQ walk over a pair of CTAs (`KEYS_TILES["paired fused"]`): each CTA's compute
    warpgroup exchanging its score cotangents' halves with its peer's (`handoffs.PeerBuffers`), both CTAs'
    slots whole before the leader's dQᵀ products read them, those products over the turn's scores' tensor
    memory only once their reads of it are done, and each CTA's reducer adding its half of dQᵀ, hold every
    interleaving of a step; with the leader's wait for the slots withheld its products race the partner's
    stores."""
    from ring_protocol import Violation, explore, programs, raced

    query, key = jnp.ones((1, 64, 1, 128), jnp.bfloat16), jnp.ones((1, 256, 1, 128), jnp.bfloat16)
    spans = template.spans(64, 256, 1)
    threads, arrivals = programs(_placed_backward(KEYS_TILES["paired fused"], spans), query, key, query,
                                 _residuals(query.shape), cluster=2,
                                 threads=_walked_warpgroups(KEYS_TILES["paired fused"]))
    assert explore(threads, arrivals, limit=PAIRED_FUSED_STATES) > 0
    # The leader's product warp's last wait before a product: the step's slots whole (`PeerRef.get`), past
    # its resident tiles' and its lefts' (`formed`).
    thread = next(thread for thread in range(len(threads) // 2)
                  if any(event.kind == "product" for event in threads[thread]))
    issued = threads[thread]
    position = [at for at in range(len(issued) - 1)
                if issued[at].kind == "wait" and issued[at + 1].kind == "product"][-1]
    withheld = [*threads[:thread], issued[:position] + issued[position + 1:], *threads[thread + 1:]]
    # Its race in the happens-before order of one execution (`raced`), which any schedule keeps.
    with pytest.raises(Violation) as raised:
        raced(withheld, arrivals)
    assert raised.value.kind == "unordered", raised.value


def test_the_fused_paired_keys_walk_reuses_a_turn_once_both_ctas_read_its_dq():
    """Over three steps of the fused pair's walk (`KEYS_TILES["paired fused"]`), the third reusing the first's
    turn, the leader's products into a turn follow both CTAs' reads of the dQᵀ it held (`freed` at the
    leader's barrier), in the happens-before order of an execution (`ring_protocol.raced`: its states past
    the checker's)."""
    from ring_protocol import programs, raced

    query, key = jnp.ones((1, 192, 1, 128), jnp.bfloat16), jnp.ones((1, 256, 1, 128), jnp.bfloat16)
    spans = template.spans(192, 256, 1)
    raced(*programs(_placed_backward(KEYS_TILES["paired fused"], spans), query, key, query,
                    _residuals(query.shape), cluster=2,
                    threads=_walked_warpgroups(KEYS_TILES["paired fused"])))


PAIRED_FUSED_STATES = 16_000_000
"""The states a fused pair's one step reaches past the checker's default bound (`ring_protocol.explore`):
both CTAs' compute warpgroups, issuers and reducers, the exchange's stores on both and the leader's dQᵀ."""


# The rung cuda13's assembler holds the fused pair's four warpgroups at: its issuer's warpgroup raised to 152
# a thread, its dQ reader lowered to 56, its compute warpgroups 152 (its derived 152 / 72 / 128 spills 520
# bytes there, none under jaxlib's).
HELD_PAIR = {"reader": 56, "lowered": 152}


def test_a_fused_walk_whose_reader_is_refused_is_offered_again_at_its_next_rung():
    """A B200's width-128 training backward over 4096 causal tokens derives its fused keys-first walk on one
    CTA, its dQ read on a warpgroup of its own; that config refused (its reader's split dropping its lowered
    warpgroup to 120, which spilled 40 bytes on a B200), its derivation offers the same walk at its next
    reader rung (`MosaicBackward.rungs`), as its certification climbed to it, again and again past each
    refused rung. Re-derived past the refusal alone, the step took the pair's walk and then two launches,
    1.488 ms against the 1.152 its one-CTA walk ran with no reader."""

    spans = template.spans(4096, 4096, 1, causal=True)
    query, key = _sd(1, 4096, 32, 128), _sd(1, 4096, 8, 128)
    with generation.assumed("sm100"), refusals.scope():
        target = generation.gpu_target()
        op, ba = _bound_backward(query, key, spans, _abstract_residuals(query.shape))
        derived = op.derived(ba, target)
        rungs = list(op.rungs(ba, derived))
        assert derived.fused and derived.dkv_family == "tcgen05.keys" and rungs, (derived, rungs)
        offered = []
        for refused in (derived, *rungs[:-1]):
            refusals.refuse_launch(op, ba, refused, {"attention_dkv_fused"})
            offered.append(op.derived(ba, target))
    assert offered == rungs, (offered, rungs)


@pytest.mark.parametrize(("rung", "held"), [({}, (152, 128)), (HELD_PAIR, (152, 152))],
                         ids=["derived", "held"])
def test_the_fused_pairs_admission_models_the_registers_its_kernel_takes(rung, held):
    """A width-128 training backward fused over a pair of CTAs, at its derived dQ reader budgets (152 / 72 /
    128) and at a rung past them (`HELD_PAIR`, 152 / 56 / 152): the register model its admission and pricing
    read (`_launch_models`: `over_cap`, residency) holds its dK/dV launch's compute warpgroups at the share
    its kernel moves them to beside its reader and its lowered warpgroup (`dq_reader_budget`), not a
    quarter-weight reader's beside the least; its residency's model (`resident_model`, which deepening and
    config preference read) its lowered warpgroup's too."""
    tokens = 512
    spans = template.spans(tokens, tokens, 1, causal=True)
    query, key = _sd(1, tokens, 4, 128), _sd(1, tokens, 2, 128)
    tiles = dataclasses.replace(_paired_offer(query, key, lambda: spans, "sm100", fused=True), **rung)
    with generation.assumed("sm100"):
        op, ba = _bound_backward(query, key, spans, _abstract_residuals(query.shape))
        launches = op._launch_models(ba, tiles, generation.gpu_target())
        resident = op.resident_model(ba, tiles, generation.gpu_target())
    models = [model for _, _, model in launches if model.joined]
    assert [(model.cap(1), model.producer) for model in models] == [held], models
    assert resident.producer == held[1], resident


@COMPILES_ON_CPU
def test_the_fused_pairs_machine_code_names_each_register_move_by_its_role():
    """A width-128 training backward fused over a pair of CTAs at its derived budgets on a B200: its compute
    warpgroups raised to 152, its dQ reader dropped to 72 below the entry share and its lowered warpgroup
    (its issuer's) at the entry's 128. Its kernel's machine code names each move by the role its schedule
    moves to that count (`sass.roles_moved`): its lowered warpgroup's 128 and its raised roles' most, 152
    (`Binary.decreased`, `raised`), never by the way it moves, which took the reader's drop for the
    producer's and laid a spill in the issuer's code to the consumers' ladder (row 16946)."""
    from kernel_compile import compile_mosaic_kernels
    from test_attention_mosaic_compile import _fast_backward_case

    tokens = 512
    spans = template.spans(tokens, tokens, 1, causal=True)
    query, key = _sd(1, tokens, 4, 128), _sd(1, tokens, 2, 128)
    offered = _paired_offer(query, key, lambda: spans, "sm100", fused=True)
    with generation.assumed("sm100"):
        case = _fast_backward_case("paired-fused-d128-derived", query, key, spans,
                                   _abstract_residuals(query.shape), offered)
        (found,) = compile_mosaic_kernels([case], "sm100")
    paired = [kernel for kernel in found["kernels"] if 72 in (kernel["moved"] or ())]
    assert [(kernel["decreased"], kernel["raised"]) for kernel in paired] == [(128, 152)], found["kernels"]


@COMPILES_ON_CPU
@pytest.mark.parametrize("target", ["sm100", "sm103"])
@pytest.mark.parametrize("rung", ["reader", "none"])
def test_the_fused_paired_keys_walk_compiles_spill_free_on_blackwell(target, rung):
    """A width-128 training backward fused over a pair of CTAs as the derivation offers it
    (`placed.Tcgen05PairedKeys`, its dQᵀ a product over the pair, its score cotangents exchanged), at a rung
    its certification climbs to (`MosaicBackward.rungs`) compiles spill-free on a B200 and a B300 under every
    build: its dQ read on a warpgroup of its own at the budgets every assembler holds (`HELD_PAIR`), and at
    its last rung, its compute warpgroups reading their own dQ (`BackwardTiles.reader` 0)."""
    from kernel_compile import compile_mosaic_kernels, mosaic_failures
    from test_attention_mosaic_compile import _fast_backward_case

    tokens = 512
    spans = template.spans(tokens, tokens, 1, causal=True)
    query, key = _sd(1, tokens, 4, 128), _sd(1, tokens, 2, 128)
    offered = _paired_offer(query, key, lambda: spans, target, fused=True)
    with generation.assumed(target):
        op, ba = _bound_backward(query, key, spans, _abstract_residuals(query.shape))
        rungs = list(op.rungs(ba, offered))
    tiles = dataclasses.replace(offered, **(HELD_PAIR if rung == "reader" else {"reader": 0}))
    assert tiles in rungs and (rung == "reader" or tiles == rungs[-1]), (tiles, rungs)
    with generation.assumed(target):
        case = _fast_backward_case(f"paired-fused-d128-{rung}", query, key, spans,
                                   _abstract_residuals(query.shape), tiles)
        found = compile_mosaic_kernels([case], target)
    assert not (failed := mosaic_failures(found)), "\n".join(failed)


@COMPILES_ON_CPU
@pytest.mark.parametrize("target", ["sm100", "sm103"])
@pytest.mark.parametrize("apart", [True, False], ids=["outputs", "columns"])
def test_the_paired_keys_walk_compiles_spill_free_on_blackwell(target, apart):
    """A width-256 training backward's walked launches with its dK/dV over a pair of CTAs
    (`placed.Tcgen05PairedKeys`, its tensor memory allocated over the pair) compile spill-free on a B200 and
    a B300: as the derivation offers them, its dK/dV apart by output (a pass of dK and one of dV,
    `BackwardTiles.outputs`, dK and dV together past the pair's tensor memory), and in two column shares.
    Apart by output, each pass is priced at its own walk (`MosaicBackward._launch_registers`, its register
    model's), dK's below dV's (half a part of its turns a step, `Tcgen05Walked.step_part`), the call's
    registers the most of its launches'."""
    from kernel_compile import compile_mosaic_kernels, mosaic_failures
    from test_attention_mosaic_compile import _fast_backward_case

    tokens = 512
    spans = template.spans(tokens, tokens, 1, causal=True)
    query, key = _sd(1, tokens, 4, 256), _sd(1, tokens, 2, 256)
    offered = _paired_offer(query, key, lambda: spans, target)
    assert offered.outputs, offered
    tiles = offered if apart else dataclasses.replace(offered, outputs=False, dkv_columns=2)
    if apart:
        priced = {}

        def price():
            op, ba = _bound_backward(query, key, spans)
            gpu = generation.gpu_target()
            priced.update(launches=[(placed.walked(entry.layout).kept_sums, registers)
                                    for entry, registers in op._launch_registers(ba, tiles, gpu)],
                          most=op.registers(ba, tiles, target=gpu))
            return jnp.zeros(())

        with generation.assumed(target):
            jax.eval_shape(price)
        passes = dict(priced["launches"])
        assert passes[(placed.DK,)] < passes[(placed.DV,)], priced
        assert priced["most"] == max(registers for _, registers in priced["launches"]), priced
    with generation.assumed(target):
        case = _fast_backward_case(f"paired-d256-{'outputs' if apart else 'columns'}", query, key, spans,
                                   _abstract_residuals(query.shape), tiles)
        found = compile_mosaic_kernels([case], target)
    assert not (failed := mosaic_failures(found)), "\n".join(failed)


@COMPILES_ON_CPU
@pytest.mark.parametrize("target", ["sm100", "sm103"])
def test_the_64_row_paired_keys_walk_compiles_spill_free_on_blackwell(target):
    """A width-256 training backward's walked launches with its dK/dV over a pair of CTAs at 64 key rows a CTA
    (`placed.Tcgen05PairedKeys64`), as the derivation offers it, compile spill-free on a B200 and a B300: its
    dK and dV together in one launch, its turns and sums in the collective layout within the pair's tensor
    memory, its lefts and its output stage within its shared memory."""
    from kernel_compile import compile_mosaic_kernels, mosaic_failures
    from test_attention_mosaic_compile import _fast_backward_case

    tokens = 512
    spans = template.spans(tokens, tokens, 1, causal=True)
    query, key = _sd(1, tokens, 4, 256), _sd(1, tokens, 2, 256)
    tiles = _paired_offer(query, key, lambda: spans, target, family="tcgen05.keys.pair64")
    assert not tiles.outputs, tiles
    with generation.assumed(target):
        case = _fast_backward_case("paired64-d256", query, key, spans, _abstract_residuals(query.shape),
                                   tiles)
        found = compile_mosaic_kernels([case], target)
    assert not (failed := mosaic_failures(found)), "\n".join(failed)


@pytest.mark.gpu(reason="a pair of CTAs' collective products, which no interpreter runs")
@pytest.mark.generations("sm100", "sm103")
@pytest.mark.skipif(here() not in ("sm100", "sm103"),
                    reason="a pair of CTAs' tensor memory is a B200's or a B300's")
def test_the_64_row_paired_keys_walk_holds_check_1_natively():
    """A causal width-256 training backward with its dK/dV walked over a pair of CTAs at 64 key rows a CTA as
    the derivation offers it (`placed.Tcgen05PairedKeys64`, pinned) holds Check 1 on a B200 or a B300."""
    tokens = 1024
    spans = functools.partial(template.spans, tokens, tokens, 1, **CALLS["causal"])
    tiles = _paired_offer(_sd(1, tokens, 4, 256), _sd(1, tokens, 2, 256), spans, here(),
                          family="tcgen05.keys.pair64")
    _check_spans("causal", spans, (1, tokens, 4, 2), [(here(), tiles)], interpret=False, backward=True,
                 width=256, routed=False, keys=tokens)


@pytest.mark.gpu(reason="a pair of CTAs' collective products, which no interpreter runs")
@pytest.mark.generations("sm100", "sm103")
@pytest.mark.skipif(here() not in ("sm100", "sm103"),
                    reason="a pair of CTAs' tensor memory is a B200's or a B300's")
def test_the_paired_keys_walk_holds_check_1_natively():
    """A causal width-256 training backward with its dK/dV walked over a pair of CTAs as the derivation offers
    it (`placed.Tcgen05PairedKeys`, pinned, as its choice may take one CTA) holds Check 1 on a B200 or a B300:
    each CTA of a pair its own key block, the pair walking the union of both blocks' query steps, several of
    them past each diagonal, distinct keys and values, two query heads a key head."""
    tokens = 1024
    spans = functools.partial(template.spans, tokens, tokens, 1, **CALLS["causal"])
    tiles = _paired_offer(_sd(1, tokens, 4, 256), _sd(1, tokens, 2, 256), spans, here())
    _check_spans("causal", spans, (1, tokens, 4, 2), [(here(), tiles)], interpret=False, backward=True,
                 width=256, routed=False, keys=tokens)


@pytest.mark.gpu(reason="a pair of CTAs' collective products, which no interpreter runs")
@pytest.mark.generations("sm100", "sm103")
@pytest.mark.skipif(here() not in ("sm100", "sm103"),
                    reason="a pair of CTAs' tensor memory is a B200's or a B300's")
def test_the_fused_paired_keys_walk_holds_check_1_natively(without_deterministic_ops):
    """A causal width-128 training backward fused over a pair of CTAs as the derivation offers it (pinned:
    its dQᵀ a product over the pair, each CTA its half of the head's columns, the step's score cotangents
    exchanged between the pair) holds Check 1 on a B200 or a B300 over several steps past each diagonal,
    distinct keys and values, two query heads a key head. Its atomic dQ is offered outside deterministic
    ops alone: a cuda lane's `REPEATABLE_GPU_FLAGS` refuse it, and Wave 6's B200 found no fused offer."""
    tokens = 1024
    spans = functools.partial(template.spans, tokens, tokens, 1, **CALLS["causal"])
    tiles = _paired_offer(_sd(1, tokens, 4, 128), _sd(1, tokens, 2, 128), spans, here(), fused=True)
    _check_spans("causal", spans, (1, tokens, 4, 2), [(here(), tiles)], interpret=False, backward=True,
                 width=128, routed=False, keys=tokens)


def _paired_offer(query, key, spans: Callable[[], template.KeySpans], target: str, *,
                  fused: bool = False, family: str = "tcgen05.keys.pair") -> attention_mosaic.BackwardTiles:
    """The derivation's offer of a training backward on `target` whose dK/dV walk a pair of CTAs takes
    (`family`'s), its dQ fused or in a launch of its own: its call's `spans` built as it traces
    (`jax.eval_shape`), so a test prepared on a compile-only device runs nothing on it eagerly
    (`truths_ahead`)."""
    found = []

    def offer():
        op, ba = _bound_backward(query, key, spans())
        found.extend(config for config in op._offered(ba, generation.gpu_target())
                     if config.dkv.family == family and config.fused == fused)
        return jnp.zeros(())

    with generation.assumed(target):
        jax.eval_shape(offer)
    (tiles,) = found
    return tiles


@COMPILES_ON_CPU
@pytest.mark.parametrize("kept", [template.Kept.SPLIT, template.Kept.OUTPUT], ids=["split", "output"])
def test_a_b300s_width_256_training_forward_over_documents_launches_unspilled(kept):
    """A B300's width-256 training forward over run-time documents (16 heads over 4, 12288 tokens): its rows
    walk holds its tile's key ids beside its logits (288 bytes spilled), which its compile refuses, so it
    launches a walk that spills none; no width refuses the rows walk ahead of its compile."""
    from kernel_compile import lowered_for

    from dew.nn.kernels.templates import compiling

    q, k = (jax.ShapeDtypeStruct((2, 12288, heads, 256), jnp.bfloat16) for heads in (16, 4))

    def trained(query, key, segments):
        spans = template.spans(12288, 12288, 2, causal=True, segment_ids=segments)
        return attention_mosaic.forward(query, key, key, spans, None, residuals=kept)

    with generation.assumed("sm103"), refusals.scope():
        compiled = compiling.xla_compiled(lowered_for(jax.jit(trained), (
            q, k, jax.ShapeDtypeStruct((2, 12288), jnp.int32)), "sm103"), None)
    found = [binary for binary in assembled.binaries(compiled) if "attention_" in binary.kernel]
    assert found and all(binary.spills == 0 for binary in found), found


@COMPILES_ON_CPU
def test_a_b300s_width_128_training_backward_over_documents_launches_its_first_derived_tiles():
    """A B300's width-128 training backward over run-time documents (16 query heads over 4, 8192 tokens): its
    pair's walk, priced faster but past its register cap, ranks after the one-CTA walk held within its own
    (`MosaicBackward.price_config`), so no compile refuses a launch its derivation offers (the pair was
    refused at each of its five rungs) and every kernel it launches is unspilled."""
    from kernel_compile import lowered_for

    from dew.nn.kernels.templates import compiling

    tokens = 8192
    q, k = (jax.ShapeDtypeStruct((1, tokens, heads, 128), jnp.bfloat16) for heads in (16, 4))

    def trained(query, key, dout, segments):
        spans = template.spans(tokens, tokens, 1, causal=True, segment_ids=segments)
        _, *saved = attention_mosaic.forward(query, key, key, spans, None, residuals=template.Kept.SPLIT)
        grads = attention_mosaic.backward(query, key, key, spans, None, dout, residuals=tuple(saved),
                                          accurate=False)
        return grads.query, grads.key, grads.value

    with generation.assumed("sm103"), refusals.scope():
        compiled = compiling.xla_compiled(lowered_for(jax.jit(trained), (
            q, k, q, jax.ShapeDtypeStruct((1, tokens), jnp.int32)), "sm103"), None)
        refused = refusals.refused_launches()
    assert refused == (), refused
    found = [binary for binary in assembled.binaries(compiled) if "attention_" in binary.kernel]
    assert found and all(binary.spills == 0 for binary in found), found


@COMPILES_ON_CPU
@pytest.mark.parametrize(("width", "hooks"), [
    *((width, hooks) for width in (64, 128)
      for hooks in ("sinks", "softcap", "alibi", "key-bias", "temperature")), (64, "softcap-sinks-alibi"),
    (128, "tile-bias"), (128, "band-bias")])
@pytest.mark.parametrize("target", ["sm100", "sm103"])
def test_a_hooked_training_step_compiles_its_tcgen05_walks_spill_free_on_blackwell(target, width, hooks):
    """A training step under attention sinks (gpt-oss's, its heads 64 wide), a softcap (Gemma 2's), ALiBi's
    head slopes (BLOOM's), a key's bias, a query's temperature, at width 64 a softcap, sinks and ALiBi at
    once, or at width 128 a tile's or a band's bias (4 query heads over 2, 4096 causal tokens) on a B200 and a
    B300: its backward takes tcgen05's walks, its dK and dV keys first and its dQ, apart, queries first (a
    tile's bias took mma.sync's, a band's did not lower), a hook applied, its parameters read and a tile's
    gradient stored a part at a time, and they lower and compile with no launch refused and every kernel
    unspilled. (At width 128 the three at once spilled at every placed dQ walk on a B200, 64 to 572 bytes,
    its launch stepping down at its first compile.)
    Its pair at 64 key rows a CTA takes a power-of-two step of queries alone, which its collective layout
    tiles (a width-64 walk's 192-query step did not lower), its register model reading its turn whole (a
    width-128 walk's 128-query step spilled 504 bytes under sinks and 3 KB under a softcap, refused); its dQ
    walk under a hook's parameters holds its walked tile's every column (a width-128 ALiBi walk's 96-key step
    spilled)."""
    from kernel_compile import lowered_for
    from test_attention_mosaic_compile import _gated_hooks

    from dew.nn.kernels.templates import compiling

    tokens = 4096
    q, k = (jax.ShapeDtypeStruct((1, tokens, heads, width), jnp.bfloat16) for heads in (4, 2))
    hooked = _gated_hooks(hooks, tokens, width)

    def trained(query, key, dout):
        spans = template.spans(tokens, tokens, 1, causal=True)
        _, *saved = attention_mosaic.forward(query, key, key, spans, hooked, residuals=template.Kept.SPLIT)
        grads = attention_mosaic.backward(query, key, key, spans, hooked, dout, residuals=tuple(saved),
                                          accurate=False)
        return grads.query, grads.key, grads.value, grads.score_params

    with generation.assumed(target), refusals.scope(), tuning.seen() as seen:
        compiled = compiling.xla_compiled(lowered_for(jax.jit(trained), (q, k, q), target), None)
        refused = refusals.refused_launches()
    assert refused == (), refused
    taken = [each.config for each in seen if isinstance(each.config, attention_mosaic.BackwardTiles)]
    assert taken and all(config.dkv.family.startswith("tcgen05.keys")
                         and (config.fused or config.family == "tcgen05.queries") for config in taken), taken
    found = [binary for binary in assembled.binaries(compiled) if "attention_" in binary.kernel]
    assert found and all(binary.spills == 0 for binary in found), found


@COMPILES_ON_CPU
def test_a_gated_sunk_or_anchored_forward_on_tcgen05s_rows_compiles_spill_free_on_a_b200():
    """`tcgen05.rows` forwards under an output gate, its sides read in the layout its sums leave tensor memory
    in, from sinks' valueless state, and its anchored training walk, its peaks on its relaunch family's walk,
    compile spill-free on a B200."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    spans = template.spans(256, 256, 1, causal=True)
    query, key = (jax.ShapeDtypeStruct((1, 256, heads, 64), jnp.bfloat16) for heads in (2, 1))
    sunk = template.Hooks(initial=template.sinks(jnp.linspace(-1.0, 1.0, 2), 1, 256, 64))

    def gated(q, k, v, gate):
        return attention_mosaic.forward(q, k, v, spans, _gated_output(gate))

    def sunken(q, k, v):
        return attention_mosaic.forward(q, k, v, spans, sunk)

    def anchored(q, k, v):
        return attention_mosaic.forward(q, k, v, spans, None, residuals=template.Kept.SPLIT)

    cases = [KernelCase("gated", lambda: (gated, (query, key, key, query))),
             KernelCase("sunk", lambda: (sunken, (query, key, key))),
             KernelCase("anchored", lambda: (anchored, (query, key, key)))]
    with generation.assumed("sm100"), _pinned(forward=ROWS_TILES):
        found = compile_mosaic_kernels(cases, "sm100")
    assert not (failed := mosaic_failures(found)), "\n".join(failed)


@COMPILES_ON_CPU
def test_a_fused_walk_and_its_dq_reducer_compile_spill_free_on_a_b200():
    """Fused keys-first backward (`KEYS_TILES["fused"]`) compiles spill-free at widths 64 and 128 on B200."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures
    from test_attention_mosaic_compile import _training_attention

    tokens = 512
    step = _training_attention(template.spans(tokens, tokens, 1, causal=True))

    def make_case(width: int) -> KernelCase:
        query = jax.ShapeDtypeStruct((1, tokens, 4, width), jnp.bfloat16)
        key = jax.ShapeDtypeStruct((1, tokens, 2, width), jnp.bfloat16)
        return KernelCase(f"fused-d{width}", lambda: (step, (query, key, key, query)))

    with generation.assumed("sm100"), _pinned(backward=KEYS_TILES["fused"]):
        found = compile_mosaic_kernels([make_case(width) for width in (64, 128)], "sm100")
    assert not (failed := mosaic_failures(found)), "\n".join(failed)


@pytest.mark.parametrize(("call", "moves"), [("full", False), ("causal", True)],
                         ids=["full-kept", "causal-moved"])
def test_the_correction_warpgroup_at_d256_holds_protocol_in_every_interleaving(call, moves):
    """`CORRECTION` warpgroup at d256 holds every interleaving (5 steps + 0/1-step) and catches race."""
    from ring_protocol import Violation, explore, programs

    query, key = jnp.ones((1, 256, 1, 256), jnp.bfloat16), jnp.ones((1, 320, 1, 256), jnp.bfloat16)
    spans = template.spans(256, 320, 1, **CALLS[call])
    threads, arrivals = programs(_placed_forward(ROWS_TILES, spans), query, key, threads=3, rare=moves)
    consumer_writes = {ev.at[0] for ev in threads[0] if ev.kind == "write" and ev.at[0].startswith("smem")}
    assert any(ev.kind == "read" and ev.at[0] in consumer_writes for ev in threads[1])
    assert explore(threads, arrivals) > 0
    factor_ready = next(ev.at[0] for ev in threads[1] if ev.kind == "wait")
    mutated = list(threads)
    mutated[1] = [ev for ev in threads[1] if not (ev.kind == "wait" and ev.at[0] == factor_ready)]
    with pytest.raises(Violation):
        explore(mutated, arrivals)
    if call == "full":
        q1 = k1 = jnp.ones((1, 128, 1, 256), jnp.bfloat16)
        for steps in (0, 1):
            short = template.KeySpans(start=jnp.zeros((1, 128), jnp.int32),
                                      end=jnp.full((1, 128), steps * 64, jnp.int32),
                                      query_ids=None, key_ids=None, keys=128)
            short_maps = {5: np.array([[0]], np.int32), 6: np.array([[steps]], np.int32),
                          7: np.array([[0]], np.int32), 8: np.array([[steps]], np.int32)}
            short_threads, short_arrivals = programs(
                _placed_forward(ROWS_TILES, short), q1, k1, threads=3, rare=False,
                known=lambda pos, _aval, m=short_maps: m.get(pos))
            assert explore(short_threads, short_arrivals) > 0
