"""The Mosaic attention mainloop's walks placed on tcgen05 (`placed`): a walk whose declared products a role
of their own issues, a step ahead of the warpgroups that read them, their accumulators in tensor memory
(FlashAttention 4's structure): the forward's rows (`placed.ROWS`, row 5368) and the backward's launches
keys first and queries first (`placed.KEYS`, `placed.QUERIES`, row 4839), each pinned, under the interpreter
for a B200 or lowered for one."""


import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU, INTERPRETS
from reference_error import assert_as_exact
from test_attention_mosaic import CALLS, SEEDS, _check_spans, _pinned

from dew.nn import programs
from dew.nn.kernels import generation, tuning
from dew.nn.kernels.templates import assembled, attention as template, attention_mosaic

pytestmark = pytest.mark.kernel


ROWS_TILES = attention_mosaic.Tiles(128, 64, 2, 1, family="tcgen05.rows")
"""tcgen05's rows' one tile (`placed.ROWS`): a product's 128 rows, a row a consumer thread, 64 keys
a step."""


ROWS_PAIR_TILES = attention_mosaic.Tiles(128, 64, 2, 2, family="tcgen05.rows")
"""tcgen05's rows at two consumers: two query tiles of 128 rows a program over its one key walk, their
products issued in turn (FlashAttention 4's two softmax warpgroups), each turn's weights over its logits."""


def _placed_forward(tiles: attention_mosaic.Tiles, spans: template.KeySpans):
    """A traced sm100 forward call pinned at `tiles` over `spans` for `ring_protocol.programs`."""
    def forward(query, key):
        with generation.assumed("sm100"), _pinned(tiles):
            return attention_mosaic.forward(query, key, key, spans, interpret=False)

    return forward


MOVES = {"kept": None, "moved": None, "moved after kept": lambda role, step: step % 2 == 1,
         "partners apart": lambda role, step: role == 0}
"""Which steps of each consumer move its sums (`ring_protocol.programs`' `moves`): every step alike (the run's
rare verdict, kept or moved), every second step, or one consumer's every step and its partner's none."""


def test_a_rows_forwards_tmem_store_and_load_wait_mutations_are_caught():
    """The forward's launch on a B200's tcgen05 rows at one consumer (`ROWS_TILES`) over 256 queries and keys
    (four 64-key tiles: turns 0, 1, 0, 1): its consumer loads each step's logits (`async_load_tmem` +
    `wait_load_tmem`), writes its weights over the same aliased tensor-memory allocation (`async_store_tmem`),
    and publishes them to the issuer by a commit, then an arrival (`Tcgen05Issuer.published`). Dropping the
    first weights store, moving its commit past the arrival, dropping the third weights store (reused turn 0,
    after the third logits MMA overwrote the aliased ref), dropping `wait_load_tmem`, or moving
    `wait_load_tmem` past `tmem_store` is each caught by the explorer (row 8980)."""
    from ring_protocol import Violation, explore, programs

    query, key = jnp.ones((1, 256, 1, 128), jnp.bfloat16), jnp.ones((1, 256, 1, 128), jnp.bfloat16)
    spans = template.spans(256, 256, 1)
    threads, arrivals = programs(_placed_forward(ROWS_TILES, spans), query, key,
                                 threads=ROWS_TILES.consumers + 1)
    assert explore(threads, arrivals) > 0
    (consumer,) = [index for index, program in enumerate(threads)
                   if any(event.kind == "tmem_store" for event in program)]
    base = list(threads[consumer])
    stores = [position for position, event in enumerate(base) if event.kind == "tmem_store"]
    mutations = (
        ("left out", "unwritten"),
        ("published early", "unwritten"),
        ("reused turn left out", "unwritten"),
        ("load wait left out", "unordered"),
        ("late wait", "unordered"),
    )
    for mutation, expected in mutations:
        program = list(base)
        if mutation == "left out":
            del program[stores[0]]
        elif mutation == "published early":
            commit = next(position for position in range(stores[0], len(program))
                          if program[position].kind == "tmem_commit")
            arrival = next(position for position in range(commit, len(program))
                           if program[position].kind == "arrive")
            program.insert(arrival, program.pop(commit))
        elif mutation == "reused turn left out":
            del program[stores[2]]
        elif mutation == "load wait left out":
            wait = next(position for position, event in enumerate(program)
                        if event.kind == "tmem_load_wait")
            del program[wait]
        else:
            wait = next(position for position, event in enumerate(program)
                        if event.kind == "tmem_load_wait")
            program.insert(stores[0], program.pop(wait))
        with pytest.raises(Violation) as found:
            explore([*threads[:consumer], program, *threads[consumer + 1:]], arrivals)
        assert found.value.kind == expected, mutation


def _tmem_q_copies(issuer) -> list[tuple[int, object, object]]:
    """Each `(position, tmem_dst, smem_src)` pair emitted by `async_copy_smem_to_tmem` in `issuer`."""
    copies = []
    for i, event in enumerate(issuer):
        if (event.kind == "write" and i + 1 < len(issuer)
                and issuer[i + 1].kind == "product" and len(issuer[i + 1].argument) == 1):
            copies.append((i, event.at, issuer[i + 1].argument[0]))
    return copies


def _consumer_q_smem(threads, consumers: int) -> dict[int, object]:
    """Each consumer `c`'s Q SMEM ref from its `copy_gmem_to_smem` load event."""
    found = {}
    for c in range(consumers):
        loads = [event.at for event in threads[c] if event.kind == "load"]
        assert len(loads) == 1, f"consumer {c} expected one Q load, got {loads}"
        found[c] = loads[0]
    return found


@pytest.mark.parametrize(("tiles", "width"), [(ROWS_TILES, 256), (ROWS_PAIR_TILES, 64)],
                         ids=["one-d256", "two-d64"])
@pytest.mark.parametrize("call", ["full", "causal"])
def test_the_forward_on_tcgen05s_rows_at_d256_holds_every_property_in_every_interleaving(tiles, width, call):
    """The forward on a B200's tcgen05 rows where Q fits in TMEM (1-consumer d256 and 2-consumer d64, rows
    5368, 9103-9105, 9474): every interleaving explored (`ring_protocol.explore`), each consumer's own SMEM Q
    copied to a TMEM ref before any score MMA for that consumer reads it, and every score MMA signaling a
    consumer reading the TMEM tile filled from that consumer's own SMEM Q."""
    from ring_protocol import explore, programs

    from dew.nn.kernels.templates import attention_mosaic_forward as forward_mod, placed

    tmem = generation.gpu_target("sm100").tmem_columns
    if call == "full" and tiles == ROWS_TILES:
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
    # Three 64-key tiles exercise full 2-stage ring wraparound (turns 0, 1, 0) without 4-step 2-consumer
    # interleaving explosion on `full-two-d64`; causal keeps 256 keys for asymmetric 2- vs 4-tile walks.
    keys = 192 if (call == "full" and tiles == ROWS_PAIR_TILES) else 256
    query = jnp.ones((1, 256, 1, width), jnp.bfloat16)
    key = jnp.ones((1, keys, 1, width), jnp.bfloat16)
    spans = template.spans(256, keys, 1, **CALLS[call])
    launch_products = forward_mod.forward_products(placed.ROWS, tiles, width, jnp.bfloat16, ahead=True,
                                                   query_width=width, tmem_columns=tmem)
    launch_tmem = placed.ROWS.product_columns(launch_products)
    threads, arrivals = programs(
        _placed_forward(tiles, spans), query, key,
        threads=tiles.consumers + 1 + len(placed.correction_roles(placed.ROWS, tiles.consumers, launch_tmem,
                                                                  tmem)),
        rare=False)
    (issuer,) = [thread for thread in threads if any(event.kind == "product" for event in thread)]
    q_smem = _consumer_q_smem(threads, tiles.consumers)
    # Map each consumer-exclusive barrier name to its consumer index so each score MMA's `scored` arrival
    # identifies which consumer receives that MMA's logits (row 9474).
    waiters: dict[object, set[int]] = {}
    for c in range(tiles.consumers):
        for event in threads[c]:
            if event.kind == "wait":
                waiters.setdefault(event.at[0], set()).add(c)
    owner_of = {barrier: next(iter(owners)) for barrier, owners in waiters.items() if len(owners) == 1}
    committed_bars = {event.at[0] for event in issuer if event.kind == "committed"}
    # Each consumer's first exclusive waited barrier that the issuer commits to is its `scored` barrier
    # (`placed.py:321`; excluding the Q-load barrier which the issuer waits on but never commits to).
    scored_of = {
        next(event.at[0] for event in threads[c]
             if event.kind == "wait" and owner_of.get(event.at[0]) == c and event.at[0] in committed_bars): c
        for c in range(tiles.consumers)}

    copies = _tmem_q_copies(issuer)
    assert len(copies) == tiles.consumers
    written_at = {dst: pos for pos, dst, _ in copies}
    tmem_source = {dst: src for _, dst, src in copies}
    assert set(tmem_source.values()) == set(q_smem.values())

    # Identify every score MMA independently by its following `scored` commit (so a score MMA reading Q
    # directly from SMEM cannot be filtered out), and verify it reads the TMEM tile copied from its
    # consumer's own Q SMEM ref (row 9474).
    score_mmas = []
    for i, event in enumerate(issuer):
        if event.kind == "product" and len(event.argument) == 2:
            next_commit = next((later for later in issuer[i + 1:] if later.kind == "committed"), None)
            if next_commit is not None and next_commit.at[0] in scored_of:
                score_mmas.append((i, event, scored_of[next_commit.at[0]]))
    assert len(score_mmas) >= tiles.consumers
    seen_consumers = set()
    for i, event, consumer in score_mmas:
        q_srcs = [src for src in event.argument if src in written_at]
        assert len(q_srcs) == 1 and written_at[q_srcs[0]] < i
        assert tmem_source[q_srcs[0]] == q_smem[consumer]
        seen_consumers.add(consumer)
    assert seen_consumers == set(range(tiles.consumers))
    assert explore(threads, arrivals) > 0


def test_an_empty_walk_on_tcgen05s_rows_skips_the_q_tmem_copy():
    """Concrete empty and live reaches traced with `ring_protocol.programs`: only the live consumer issues
    `async_copy_smem_to_tmem`, while an empty consumer issues none (changing `placed.py:349` `<` to `<=`
    fails, row 9473)."""
    from ring_protocol import explore, programs

    query = jnp.ones((1, 256, 1, 64), jnp.bfloat16)
    key = jnp.ones((1, 256, 1, 64), jnp.bfloat16)
    # Consumer 0 empty (0..0), consumer 1 live (0..2 tiles of 64 keys).
    spans_mixed = template.KeySpans(
        start=jnp.zeros((1, 256), jnp.int32),
        end=jnp.concatenate([jnp.zeros((1, 128), jnp.int32), jnp.full((1, 128), 128, jnp.int32)], axis=1),
        query_ids=None, key_ids=None, keys=256)
    mixed_maps = {5: np.array([[0, 0]], np.int32), 6: np.array([[0, 2]], np.int32),
                  7: np.array([[0, 0]], np.int32), 8: np.array([[0, 2]], np.int32)}
    threads, arrivals = programs(_placed_forward(ROWS_PAIR_TILES, spans_mixed), query, key,
                                 threads=ROWS_PAIR_TILES.consumers + 1, rare=False,
                                 known=lambda idx, _aval: mixed_maps.get(idx))
    (issuer,) = [thread for thread in threads if any(event.kind == "product" for event in thread)]
    q_smem = _consumer_q_smem(threads, ROWS_PAIR_TILES.consumers)
    copies = _tmem_q_copies(issuer)
    assert len(copies) == 1 and copies[0][2] == q_smem[1] and copies[0][2] != q_smem[0]
    assert explore(threads, arrivals) > 0

    # All-empty 1-consumer walk: zero Q copies issued.
    q1 = jnp.ones((1, 128, 1, 64), jnp.bfloat16)
    k1 = jnp.ones((1, 128, 1, 64), jnp.bfloat16)
    spans_empty = template.KeySpans(start=jnp.zeros((1, 128), jnp.int32), end=jnp.zeros((1, 128), jnp.int32),
                                    query_ids=None, key_ids=None, keys=128)
    empty_maps = {5: np.array([[0]], np.int32), 6: np.array([[0]], np.int32),
                  7: np.array([[0]], np.int32), 8: np.array([[0]], np.int32)}
    threads_e, arrivals_e = programs(_placed_forward(ROWS_TILES, spans_empty), q1, k1,
                                     threads=ROWS_TILES.consumers + 1, rare=False,
                                     known=lambda idx, _aval: empty_maps.get(idx))
    for thread in threads_e:
        assert _tmem_q_copies(thread) == []
    assert explore(threads_e, arrivals_e) > 0


def test_placed_forward_uses_rounded_tmem_residency_for_query_placement():
    """Placed-forward derivation uses rounded TMEM and SMEM residency (`resources.register_model`) when
    deciding whether to place Q in TMEM, proved through the public `attention_mosaic.forward` route and its
    emitted `RegisterModel` (rows 9105, 9475, 9479, 9527, 9530):
    - `q64/v32` (`columns=32`, 48 KiB SMEM): 160 base cols -> 256 rounded, 192 with Q -> 256 rounded; raw
      `512 // 160 = 3` vs rounded `512 // 256 = 2`; keeps Q in TMEM and emits `RegisterModel.most == 2`.
    - `q128/v128` (256 base cols -> 256 rounded = 2 CTAs/SM, 320 with Q -> 512 rounded = 1 CTA/SM): drops
      residency 2 -> 1, so Q stays in SMEM and emits `RegisterModel.most == 2`.
    - `q128/v64` (`stages=5`, >120 KiB K/V rings): 192 base cols -> 256 with Q (2 CTAs/SM by TMEM and
      registers) while SMEM caps residency at 1; keeps Q in TMEM and emits `RegisterModel.most == 1`."""
    from jax._src.pallas.mosaic_gpu import primitives as gpu_primitives

    from dew.nn.kernels.templates import report

    def has_tmem_copy(jaxpr) -> bool:
        return any(eq.primitive is gpu_primitives.async_copy_smem_to_tmem_p
                   for eq in programs.equations(jaxpr))

    def traced_models(jaxpr) -> list:
        found = []
        for eq in programs.equations(jaxpr):
            name = eq.params.get("name")
            if isinstance(name, str):
                kernel, launch, _ = assembled.kernel_of(name)
                if (launch is not None and (record := report.traced(launch)) is not None
                        and getattr(record.config, "family", None) == "tcgen05.rows"
                        and kernel in record.kernels):
                    found.append(record.kernels[kernel])
        return found

    target = generation.gpu_target("sm100")
    spans = template.spans(128, 256, 1)
    v32_tiles = dataclasses.replace(ROWS_TILES, columns=32)
    smem_tiles = dataclasses.replace(ROWS_TILES, stages=5)
    # q64/v32 (48 KiB SMEM, 4 CTAs/SM SMEM cap): 160 base cols -> 256 rounded (2 CTAs) vs raw 512//160=3;
    # 192 with Q -> 256 rounded (2 CTAs) vs raw 512//192=2; distinguishes rounded from raw residency.
    # q128/v128: 256 base cols (2 CTAs) vs 320 with Q -> 512 rounded (1 CTA); rejects Q in TMEM.
    # q128/v64 (stages=5, >120 KiB rings): TMEM (192->256) and registers allow 2 CTAs, SMEM caps to 1.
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
            traced = jax.make_jaxpr(lambda q, k, v: attention_mosaic.forward(
                q, k, v, spans, natural=True, interpret=False))(q, k, v).jaxpr
        assert has_tmem_copy(traced) is expect_copy
        models = traced_models(traced)
        assert models and all(model.most == expect_most for model in models), models

    def block_copies(jaxpr) -> dict[int, bool]:
        """Map each tcgen05.rows kernel's V-block width (operand 2's last dim) to whether it copies Q."""
        return {
            eq.invars[2].aval.shape[-1]: any(
                has_tmem_copy(sub) for sub in jax.extend.core.jaxprs_in_params(eq.params))
            for eq in programs.equations(jaxpr)
            if (isinstance(name := eq.params.get("name"), str)
                and (launch := assembled.kernel_of(name)[1]) is not None
                and (record := report.traced(launch)) is not None
                and getattr(record.config, "family", None) == "tcgen05.rows")}

    # Nonuniform legal column pins:
    # - q64/v192 (padded 256, columns=192 -> blocks 192 and 64): both 192 and 64 tail place Q in TMEM.
    # - q64/v320 (padded 320, columns=192 -> blocks 192 and 128): 192 copies Q (1 CTA/SM), 128 tail omits Q
    #   (96 KiB SMEM -> 2 CTAs/SM, 256 -> 288 TMEM cols would drop residency 2 -> 1).
    q64 = jnp.ones((1, 128, 1, 64), jnp.float16)
    k64 = jnp.ones((1, 256, 1, 64), jnp.float16)
    for v_width, expected_blocks in ((192, {192: True, 64: True}), (320, {192: True, 128: False})):
        v_arr = jnp.ones((1, 256, 1, v_width), jnp.float16)
        with generation.assumed("sm100"), _pinned(dataclasses.replace(ROWS_TILES, columns=192)):
            tail_traced = jax.make_jaxpr(lambda q, k, v: attention_mosaic.forward(
                q, k, v, spans, natural=True, interpret=False))(q64, k64, v_arr).jaxpr
        assert block_copies(tail_traced) == expected_blocks
    # Row 9788: CORRECTION is derived from TMEM-capped residency (192 cols -> 352 TMEM -> 512 rounded = 1
    # CTA/SM joins CORRECTION; 128 cols -> 256 TMEM -> 2 CTAs/SM does not).
    from dew.nn.kernels.templates import placed

    v192 = jnp.ones((1, 256, 1, 192), jnp.float16)
    op_192 = attention_mosaic.MosaicForward(scale=64 ** -0.5, keys=256, form="full", natural=True)
    ba_192 = op_192.bind(q64, k64, v192, None, None, None, None, (), (), None,
                         residuals=template.Kept.NONE, interpret=False)
    with generation.assumed("sm100"):
        assert op_192.joined_roles(ba_192, dataclasses.replace(ROWS_TILES, columns=192), target) == (
            (placed.CORRECTION, 1),)
        assert op_192.joined_roles(ba_192, dataclasses.replace(ROWS_TILES, columns=128), target) == ()
    # Rank-only `proposes` must short-circuit before calling `held` (row 9477).
    bwd = attention_mosaic.MosaicBackward(scale=128 ** -0.5, keys=256, form="full")
    called = False

    def boom() -> bool:
        nonlocal called
        called = True
        return False

    assert bwd.proposes(ba, KEYS_TILES["fused"], target, held=boom) is True
    assert not called


@INTERPRETS
def test_the_forward_on_tcgen05s_rows_streams_values_its_keys_columns_as_handed_interpreted():
    """A forward whose values are its keys' leading columns (`in_key`) on a B200's tcgen05 rows, whose
    issuing role declares the values' stream (`MosaicForward.reads_key_slot`), holds check 1 against the
    reference over seeded draws under the interpreter (rows 6643, 6695)."""
    shape = (1, 128, 1, 64)
    spans = template.spans(shape[1], shape[1], shape[0], causal=True)

    def draw(seed: int):
        query, key = (jax.random.normal(stream, shape, jnp.float32).astype(jnp.bfloat16)
                      for stream in jax.random.split(jax.random.key(seed), 2))
        return query, key

    def ours(query, key):
        with generation.assumed("sm100"), tuning.pinned({attention_mosaic.MosaicForward: ROWS_TILES}):
            return attention_mosaic.forward(query, key, key, spans, None, interpret=True, in_key=True)

    def reference(query, key):
        return template.reference(query, key, key, spans)

    assert_as_exact(jax.jit(ours), jax.jit(reference), draw, "tcgen05.rows in_key forward", seeds=SEEDS)


KEYS_TILES = {
    "two launches": attention_mosaic.BackwardTiles(64, 32, 2, 1, family="mma.sync.produced",
                                                   dkv_family="tcgen05.keys", dkv_consumers=2,
                                                   dkv_blocks=(64, 128)),
    "fused": attention_mosaic.BackwardTiles(64, 64, 2, 1, fused=True, family="mma.sync.produced",
                                            dkv_family="tcgen05.keys", dkv_consumers=2,
                                            dkv_blocks=(64, 128)),
    "walked dq": attention_mosaic.BackwardTiles(128, 64, 2, 1, family="tcgen05.queries",
                                                dkv_family="tcgen05.keys", dkv_consumers=2,
                                                dkv_blocks=(64, 128))}
"""A B200's backward with its dK/dV keys first on tcgen05 (`placed.KEYS`, row 4839): 128 keys a program, a
step of 64 queries, its two compute warpgroups in turn; its dQ launch on mma.sync's producer rings at 64 x 32
(at 64 x 64 its threads hold 254 registers, past the 248 they have), or its dQ its own (`fused`,
FlashAttention 4's: each step's `dS K` over its freed turns, added into dQ), or its dQ launch queries first
on tcgen05 too (`walked dq`, `placed.QUERIES`: 128 queries a step of 64 keys, dQ kept in tensor memory)."""


@INTERPRETS
@pytest.mark.parametrize("call", ["full", "causal"])
def test_the_walked_backward_at_width_256_holds_check_1_interpreted(call):
    """The backward at width 256 pinned on a B200's walked placements as 16 heads over 4's search finds them
    (`MosaicBackward.walked`: the one launch's resident keys and values and its query streams past the
    block there, the two launches, dQ queries first a step of 32 keys, dK/dV keys first a step of 32
    queries, dK's and dV's columns two shares of 128), over 256 tokens, under the interpreter: every
    gradient on par with the reference (check 1)."""
    tiles = attention_mosaic.BackwardTiles(128, 32, 2, 1, family="tcgen05.queries", columns=2,
                                           dkv_family="tcgen05.keys", dkv_consumers=2, dkv_blocks=(32, 128))
    spans = template.spans(256, 256, 1, **CALLS[call])
    _check_spans(call, spans, (1, 256, 2, 1), interpret=True, backward=True, width=256,
                 pins=(None, tiles), target=generation.gpu_target("sm100"))


@pytest.mark.parametrize("call", ["full", "causal"])
def test_a_fused_walks_dq_ring_and_its_reducer_hold_every_property_in_every_interleaving(call):
    """The fused keys-first dK/dV launch on a B200 (`KEYS_TILES["fused"]` at width 64: each compute
    warpgroup's step's dQ filled a slot at a time into its ring, which its reducer warp's TMA adds read, a
    slot's fill and free a barrier's phase each, `attention_mosaic_backward._PlacedDq`), traced as a B200
    builds it over 128 keys and two query steps, the full call's and the causal's (whose program walks fewer):
    every interleaving of its compute warpgroups, its load, issuer and two reducer warps and its copies'
    landings explored (`ring_protocol.explore`), no deadlock, every barrier's phase whole and observed, and
    no slot written while an add still reads it. Two query steps, each its dQ's chunks through the two slots
    (three's and four's interleavings passed the checker's bound once its stores' groups and fills were
    events)."""
    from ring_protocol import explore, programs

    tokens, width = 128, 64
    query = jnp.ones((1, tokens, 1, width), jnp.bfloat16)
    key = jnp.ones((1, 128, 1, width), jnp.bfloat16)
    spans = template.spans(tokens, 128, 1, **CALLS[call])
    with generation.assumed("sm100"), _pinned(attention_mosaic.Tiles(64, 64, 2, 2, family="tcgen05.chunks")):
        _, *residuals = jax.eval_shape(lambda q, k, v: attention_mosaic.forward(
            q, k, v, spans, None, residuals=template.Kept.SPLIT), query, key, key)

    def backward(query, key, dout, residuals):
        with generation.assumed("sm100"), _pinned(backward=KEYS_TILES["fused"]):
            return attention_mosaic.backward(query, key, key, spans, None, dout, residuals=residuals,
                                             accurate=False, interpret=False)

    residuals = jax.tree.map(lambda shaped: jnp.zeros(shaped.shape, shaped.dtype), tuple(residuals))
    threads, arrivals = programs(backward, query, key, query, residuals, threads=3)
    assert explore(threads, arrivals) > 0


@COMPILES_ON_CPU
def test_a_fused_walk_and_its_dq_reducer_compile_spill_free_on_a_b200():
    """The fused keys-first backward (`KEYS_TILES["fused"]`: its dQ rings drained by their reducer warps' TMA
    adds, `attention_mosaic_backward._PlacedDq`) at widths 64 and 128 over 512 causal tokens, four query heads
    over two, compiled by ptxas for a compile-only B200: its launch lowers, the reducer's barrier waits,
    adds and arrivals among it, and spills nothing (`mosaic_failures`)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures
    from test_attention_mosaic_compile import _training_attention

    tokens = 512
    spans = template.spans(tokens, tokens, 1, causal=True)
    step = _training_attention(spans)

    def make_case(width: int) -> KernelCase:
        query = jax.ShapeDtypeStruct((1, tokens, 4, width), jnp.bfloat16)
        key = jax.ShapeDtypeStruct((1, tokens, 2, width), jnp.bfloat16)
        return KernelCase(f"fused-d{width}", lambda: (step, (query, key, key, query)))

    with generation.assumed("sm100"), _pinned(backward=KEYS_TILES["fused"]):
        found = compile_mosaic_kernels([make_case(width) for width in (64, 128)], "sm100")
    failed = mosaic_failures(found)
    assert not failed, "\n".join(failed)


@pytest.mark.parametrize("moves", [False, True], ids=["kept", "moved"])
@pytest.mark.parametrize("call", ["full", "causal"])
def test_the_correction_warpgroup_at_d256_holds_protocol_in_every_interleaving(call, moves):
    """Row 5368: at d256 on 1-consumer `tcgen05.rows`, the dedicated `CORRECTION` warpgroup rescales kept
    sums in TMEM off the softmax warpgroup's critical path: every interleaving of consumer, correction, and
    producer/issuer holds without deadlock or race over 5 steps (reusing both factor slots) and at 0- and
    1-step reaches, both when rescales are skipped (`kept`) and taken (`moved`), and dropping a `factor_ready`
    wait before reading `factors` is caught as a race."""
    from ring_protocol import Violation, explore, programs

    query, key = jnp.ones((1, 256, 1, 256), jnp.bfloat16), jnp.ones((1, 320, 1, 256), jnp.bfloat16)
    spans = template.spans(256, 320, 1, **CALLS[call])
    threads, arrivals = programs(_placed_forward(ROWS_TILES, spans), query, key, threads=3, rare=moves)
    consumer_writes = {e.at[0] for e in threads[0] if e.kind == "write" and e.at[0].startswith("smem")}
    factor_reads = [e for e in threads[1] if e.kind == "read" and e.at[0] in consumer_writes]
    assert factor_reads, "correction factor load must be traced"
    assert explore(threads, arrivals) > 0
    # Negative control: dropping the correction warpgroup's factor_ready waits lets the factor read race
    # with the consumer's factor write.
    factor_ready = next(e.at[0] for e in threads[1] if e.kind == "wait")
    mutated = list(threads)
    mutated[1] = [e for e in threads[1] if not (e.kind == "wait" and e.at[0] == factor_ready)]
    with pytest.raises(Violation):
        explore(mutated, arrivals)
    if call == "full" and not moves:
        q1, k1 = jnp.ones((1, 128, 1, 256), jnp.bfloat16), jnp.ones((1, 128, 1, 256), jnp.bfloat16)
        for steps in (0, 1):
            short = template.KeySpans(start=jnp.zeros((1, 128), jnp.int32),
                                      end=jnp.full((1, 128), steps * 64, jnp.int32),
                                      query_ids=None, key_ids=None, keys=128)
            short_maps = {5: np.array([[0]], np.int32), 6: np.array([[steps]], np.int32),
                          7: np.array([[0]], np.int32), 8: np.array([[steps]], np.int32)}
            short_threads, short_arrivals = programs(_placed_forward(ROWS_TILES, short), q1, k1, threads=3,
                                                     rare=False,
                                                     known=lambda idx, _aval, m=short_maps: m.get(idx))
            assert explore(short_threads, short_arrivals) > 0
