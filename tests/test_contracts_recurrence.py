"""Float-range and nested-derivative contracts of the recurrences' seams: the chunked delta rule and its
ports, the decode step, the SSD scan on Rime and the TPU, the short convolution, and the chunk forms
the portable route writes (`recurrence_forms`; ledger 2641; the harness is tests/contract_support.py)."""


import functools
import itertools
import os

import delta_rule_support
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from check1_wire import DRAWS, RECORDS
from contract_support import (
    BOUND_ORDERS,
    INTERPRETED_REMAT,
    LEAST,
    ORDER_SETS,
    PRODUCT_ORDER_SETS,
    REVERSE_ONLY,
    SCALES,
    assert_contract,
    assert_drawn_contract,
    normal_draw,
    order_set,
)
from generation_support import interprets
from map_judge import marked_seeds, sharded
from reference_error import assert_as_exact
from ssd_support import rime_rated_scan, stepwise_scan

from dew.nn.kernels import (
    decays,
    diagonal,
    generation,
    preconditioned,
    recurrence,
    recurrence_chunk,
    recurrence_forms,
    recurrence_inner,
    recurrence_mainloop,
    recurrence_selective,
    recurrence_turned,
    rwkv4,
    ssd,
)
from dew.nn.linear import causal_conv1d
from dew.nn.mixers.mamba2 import chunk_ssd
from dew.nn.programs import equations, high_expansion, scan_counts
from dew.nn.sharding import manual_map

DELTA_RULE_EDGES = {"normal": 1.0, "the largest its chunk holds": 2.0**62, "near the largest": 2.0**63,
                    "near the least normal": 2.0**-63}
"""The chunked delta rule's edges. Near float32's largest its chunk's own products overflow at entries the
token recurrence keeps finite, as fla's chunked form's do at the same entries (`precedent_chunked`, on an
H100: ledger 2470), which that edge compares it with in place of the recurrence."""


def draw_stream(salt: int, seed: int, at: int, *, fixture: int | None = None) -> int | list[int]:
    """The seed of a contract cell's draw `at` at seed `seed` (`normal_draw`'s, NumPy's): seed zero's its
    fixture's (`fixture`, by default `salt + at`: the cell's own inputs, their streams as its contract was
    measured), a later seed's `[salt, seed, at]` (`SeedSequence` entropy), each of the cell's draws a stream
    of its own, where `salt + at + 4096 seed` gave two of a cell's draws one: the KDA port's query direction
    and cotangent, the turned call's turns and primals (row 8449)."""
    if seed == 0:
        return salt + at if fixture is None else fixture
    return [salt, seed, at]


def tangent_keys(key: jax.Array, count: int, seed: int) -> tuple:
    """A cell's `count` operands' tangent keys from its one tangent key `key`: seed zero's that key for each
    (its fixture's, as its contract was measured), a later seed's each operand its own (`jax.random.split`),
    where one key drew every operand's tangent, a call's queries', keys' and values' the same (row 8449)."""
    return (key,) * count if seed == 0 else tuple(jax.random.split(key, count))


def seeded_key(seed: int) -> jax.Array:
    """`jax.random.key(seed)` with every bit of `seed`: formed with 64-bit integers on (its draws taken after,
    in float32), where a 32-bit one wrapped a draw's `salt + 4096 seed` past 2^32 onto a smaller seed's, the
    sizing's pilot seeds (from 2^20, `reference_error.SIZING_FROM`) onto the verdict's (seed zero's key
    unchanged)."""
    with jax.enable_x64(new_val=True):
        return jax.random.key(seed)


INTERPRETED = interprets()
"""The ported kernels interpret off a GPU."""


def flattened(fn):
    """`fn`'s outputs as one vector, which the orders through its gradient sum against one cotangent."""
    return lambda *operands: jnp.concatenate([out.ravel() for out in jax.tree.leaves(fn(*operands))])


def precedent_chunked(query, key, value, g, beta, *, chunk_size: int, starts=None):
    """fla's upstream chunked gated delta rule as it is written (`naive_chunk_gated_delta_rule`,
    fla/ops/gated_delta_rule/naive.py), in JAX for its derivatives, over each packed document alone as fla
    runs a varlen batch's sequences: the precedent the chunked rule's largest edge compares with. Its row
    correction one row at a time and its masks filled after their products, as fla's are; `g` `[B, S, H, 1]`,
    from a zero memory."""
    if starts is not None:
        begun = np.flatnonzero(np.asarray(starts)[0])
        # A spare zero chunk can multiply an overflowed carry by zero on the largest edge.
        groups = {}
        for span in delta_rule_support.document_spans((begun,), query.shape[1]):
            _, start, end = span
            padded = -(-(end - start) // chunk_size) * chunk_size
            groups.setdefault(padded, []).append(span)
        pieces = {}
        for padded, spans in groups.items():
            inputs = (delta_rule_support.stacked_documents(x, spans, padded)
                      for x in (query, key, value, g, beta))
            out = precedent_chunked(*inputs, chunk_size=chunk_size)
            for i, (_, start, end) in enumerate(spans):
                pieces[start] = out[i, :end - start]
        return jnp.concatenate([pieces[i] for i in sorted(pieces)])[None]
    batch, length, heads, width = query.shape
    pad = (-length) % chunk_size
    q, k, v = (jnp.pad(jnp.moveaxis(x, 1, 2), [(0, 0), (0, 0), (0, pad), (0, 0)])
               for x in (query, key, value))
    beta, g = (jnp.pad(jnp.moveaxis(x, 1, 2), [(0, 0), (0, 0), (0, pad)]) for x in (beta, g[..., 0]))
    q, v, keyed = q * width ** -0.5, v * beta[..., None], k * beta[..., None]
    chunks = (length + pad) // chunk_size
    q, k, v, keyed = (x.reshape(batch, heads, chunks, chunk_size, -1) for x in (q, k, v, keyed))
    decay = jnp.cumsum(g.reshape(batch, heads, chunks, chunk_size), axis=-1)
    upper = jnp.triu(jnp.ones((chunk_size, chunk_size), bool))
    weights = jnp.tril(jnp.exp(jnp.tril(decay[..., :, None] - decay[..., None, :])))
    system = -jnp.where(upper, 0.0, (keyed @ jnp.swapaxes(k, -1, -2)) * weights)
    for row in range(1, chunk_size):
        system = system.at[..., row, :row].set(
            system[..., row, :row] + jnp.sum(system[..., row, :row, None] * system[..., :row, :row], axis=-2))
    system = system + jnp.eye(chunk_size)
    v, written = system @ v, system @ (keyed * jnp.exp(decay)[..., None])
    memory = jnp.zeros((batch, heads, width, v.shape[-1]))
    strict = jnp.triu(jnp.ones((chunk_size, chunk_size), bool), 1)

    def step(memory, part):
        q, k, v, written, decay, weight = part
        scores = jnp.where(strict, 0.0, (q @ jnp.swapaxes(k, -1, -2)) * weight)
        corrected = v - written @ memory
        read = (q * jnp.exp(decay[..., None])) @ memory
        last = decay[..., -1]
        keys = k * jnp.exp(last[..., None] - decay)[..., None]
        updated = memory * jnp.exp(last)[..., None, None] + jnp.swapaxes(keys, -1, -2) @ corrected
        return updated, read + scores @ corrected

    parts = tuple(jnp.moveaxis(x, 2, 0) for x in (q, k, v, written, decay, weights))
    _, outputs = jax.lax.scan(step, memory, parts)
    out = jnp.moveaxis(outputs, 0, 2).reshape(batch, heads, chunks * chunk_size, -1)[:, :, :length]
    return jnp.moveaxis(out, 1, 2)


SIZED_SEEDS = 8
"""The draws each normal-edge drawn contract here declares for its orders' check 1 on the training mesh
(`contract_support._on_a_mesh`), as `seeds_for` sized them; one sequence's second jvps of the chunked delta
rule twice it, the wkv4 scan's by order set (`WKV4_SEEDS`)."""


CHECK1_SHARDS = {
    "test_the_selective_scan_holds_its_orders[first-orders]": {"seeds": 8, "per_task": 8},
    "test_the_selective_scan_holds_its_orders[jvp-of-grad]": {"seeds": 8, "per_task": 8},
}
"""The normal-draw sites' shards by node id, a literal the CI plan reads as it reads a mark's
(tools/armada/ci.py): the selective scan's order sets, eight draws in one map task."""


def _order_cells(label, cases, check):
    """Each shard takes full contract cells. Check 1 within a cell keeps its own seeds and looks."""
    def held(start, stop):
        saved = {name: os.environ.pop(name) for name in (DRAWS, RECORDS) if name in os.environ}
        try:
            for case in cases[start:stop]:
                check(*case)
        finally:
            os.environ.update(saved)
        return stop - start

    sharded(label, held, len(cases))


DELTA_UNITS = tuple(itertools.product((False, True), ORDER_SETS))
"""Two forms of a call over each group of orders. A shard compiles its programs once across edges."""

PORT_UNITS = tuple(itertools.product((False, True), PRODUCT_ORDER_SETS))
"""The delta rule ports' forms over the order sets an op bound per product runs (`PRODUCT_ORDER_SETS`)."""


@pytest.mark.shards(units=16, per_task=2)
def test_the_chunked_delta_rule_holds_every_order():
    def check(packed, taken):
        seeds = 2 * SIZED_SEEDS if not packed and taken.startswith("second jvp") else SIZED_SEEDS
        for edge in DELTA_RULE_EDGES:
            assert_chunked_delta_contract(packed, edge, taken, seeds)

    _order_cells("the chunked delta rule's units", DELTA_UNITS, check)


def assert_chunked_delta_contract(packed: bool, edge: str, taken: str, seeds: int) -> None:
    """The token recurrence supplies the float64 truth on every draw. Only the largest
    edge uses FLA's chunked arithmetic as its finite-domain precedent (row 2470).
    """
    rows, length, heads, width = CHUNKED_DELTA_GEOMETRY

    def draw(seed, scale):
        keys = jax.random.split(seeded_key(1861 + 4096 * seed), 8)
        query, key, value = (jax.random.normal(k, (rows, length, heads, width)) * scale for k in keys[:3])
        g = -jax.nn.softplus(jax.random.normal(keys[3], (rows, length, heads, 1)))
        beta = jax.nn.sigmoid(jax.random.normal(keys[4], (rows, length, heads)))
        primals = (query, key, value, g, beta)
        direction = tuple(jax.random.normal(along, x.shape) * (scale if at < 3 else 1.0) for at, (along, x)
                          in enumerate(zip(tangent_keys(keys[6], len(primals), seed), primals, strict=True)))
        return primals, direction, jax.random.normal(keys[7], query.shape)

    rule, recurrence, precedent = _chunked_delta_arms(packed)
    plain = precedent if edge == "near the largest" else recurrence
    assert_drawn_contract(rule, draw, DELTA_RULE_EDGES[edge], f"the chunked delta rule {edge}",
                          truth_fn=recurrence, plain_fn=plain, taking=ORDER_SETS[taken], seeds=seeds)


CHUNKED_DELTA_GEOMETRY = (1, 37, 2, 8)
"""The chunked delta rule's contract cells' rows, tokens, heads and width."""


@functools.cache
def _chunked_delta_arms(packed: bool) -> tuple:
    """The chunked delta rule's contract arms, `(rule, recurrence, precedent)`, each jitted once a process for
    its documents (`packed`: a site constant, the starts its draws lay their operands about), so the order
    programs `contract_support` makes once a function (`_mesh_program`) serve every edge and order set
    (each order one program: run op by op, an order's eager dispatch compiles thousands of programs of one
    or two ops, row 4433)."""
    rows, length, _, width = CHUNKED_DELTA_GEOMETRY
    starts = (jax.random.bernoulli(jax.random.split(jax.random.key(1861), 8)[5], 0.1, (rows, length))
              if packed else None)

    def rule(query, key, value, g, beta):
        return recurrence_mainloop.xla_mainloop(recurrence_mainloop.Tiles(16), query, key, value, g[..., 0],
                                                beta, None, starts, scale=width ** -0.5, delta=True,
                                                dtype=jnp.float32)[0]

    def recurrence(query, key, value, g, beta):
        return recurrence_chunk.recurrent_delta_rule(query, key, value, g, beta, starts=starts)[0]

    return (jax.jit(rule), jax.jit(recurrence),
            jax.jit(functools.partial(precedent_chunked, chunk_size=16, starts=starts)))


def delta_rule_draw(salt: int, seed: int, scale: float, *, key_heads: int, value_heads: int, width: int,
                    length: int, per_key: bool, unit_keys: bool = False, fixture: int | None = None,
                    memory: bool = True, own: bool = False):
    """A delta rule's operands `(query, key, value, g, beta, state)`, their direction and the outputs'
    cotangents, a cell's draws 0 to 2 at `seed` (`draw_stream`, its `salt`; seed zero's from `fixture` where
    another cell's fixture is its own): queries, values and memory at `scale`, keys at it or of unit norm, a
    log decay in (-inf, 0) a head or a key dimension, write gates in (0, 1), and with `own` a weight of a
    token's own write `[Hv, Dk]` (RWKV6's bonus) after them."""
    def stream(at):
        return draw_stream(salt, seed, at, fixture=None if fixture is None else fixture + at)

    q = (1, length, key_heads, width)
    v = (1, length, value_heads, width)
    state = ((1, value_heads, width, width),) if memory else ()
    weights = ((value_heads, width),) if own else ()
    query, key, value, decay, gate, *rest = normal_draw(
        stream(0), q, q, v, v if per_key else v[:-1], v[:-1], *state, *weights)
    initial, weight = rest[:len(state)], rest[len(state):]
    key = key / jnp.linalg.norm(key, axis=-1, keepdims=True) if unit_keys else key * scale
    primals = (query * scale, key, value * scale, -jax.nn.softplus(decay), jax.nn.sigmoid(gate),
               *(x * scale for x in initial), *(0.5 * x for x in weight))
    drawn = normal_draw(stream(1), *(x.shape for x in primals))
    direction = tuple(along * (scale if at in (0, 2, 5) or (at == 1 and not unit_keys) else 1.0)
                      for at, along in enumerate(drawn))
    cotangent = normal_draw(stream(2), v, *state) if memory else None
    return primals, direction, cotangent


@pytest.mark.mesh
@pytest.mark.parametrize("taken", list(ORDER_SETS))
def test_a_split_convs_bias_holds_its_orders(taken):
    """A conv over a sequence split four ways (`linear.sequence_conv` under `over_sequence`), its replicated
    bias read widened on every shard (`sharding.widened_whole`: the map's transpose adds the shards' partial
    sums in fp32 and rounds their total once), on packed rows: every order finite wherever float64's are
    normal float32s and the unsplit conv's are, at activations and biases scaled to the edge."""
    from sequence_split_support import SPLIT_ROWS

    from dew.nn.linear import Heads, held_conv1d, over_sequence, sequence_conv
    from dew.training import MeshSpec

    valid, segments = (jnp.asarray(np.broadcast_to(field, (2, 32))) for field in SPLIT_ROWS["packed"])
    mixed, direction, cotangent = normal_draw(2169, (2, 32, 8), (2, 32, 8), (2, 32, 8))
    taps, bias = normal_draw(2170, (8, 1, 4), (8,))
    mesh = MeshSpec(sequence=4).build(jax.devices()[:4])

    def split(mixed, bias):
        return over_sequence(lambda mixed, valid, segments, taps, bias: sequence_conv(
            mixed, taps, bias, segments, valid), 4, (mixed, valid, segments),
            (taps.astype(mixed.dtype), bias), heads=Heads(8, 8, {0: 2, 3: 0, 4: 0}))

    def whole(mixed, bias):
        return held_conv1d(mixed, taps.astype(mixed.dtype), valid, bias=bias, segments=segments)[0]

    # The mesh set around the contract, whose orders trace the split inside their own programs.
    with jax.set_mesh(mesh):
        assert_contract(split, (mixed, bias), (direction, jnp.ones_like(bias)), cotangent,
                        "a split conv's bias", truth_fn=whole, plain_fn=whole, taking=ORDER_SETS[taken])


def _selective_order(taken):
    ident = taken.replace(",", "").replace(" ", "-")
    site = f"test_the_selective_scan_holds_its_orders[{ident}]"
    return pytest.param(taken, id=ident, marks=pytest.mark.check1_shards(**CHECK1_SHARDS[site]))


@pytest.mark.parametrize("taken", [_selective_order(taken) for taken in PRODUCT_ORDER_SETS])
def test_the_selective_scan_holds_its_orders(taken, request):
    """Mamba's selective scan on Rime's walk and the portable scan from the same empty state, its step
    biased (`dt_bias`, the step `softplus(pre + bias)`) over two packed documents."""
    edge = "normal"

    def draw(seed, scale):
        x, pre, a, b, c, skip, bias = normal_draw(2977 + 4096 * seed, (1, 64, 128), (1, 64, 128), (128, 16),
                                                  (1, 64, 16), (1, 64, 16), (128,), (128,))
        primals = (x * scale, pre - 3.0, -jnp.exp(0.5 * a), b, c, skip, bias)
        drawn = normal_draw(2978 + 4096 * seed, *(operand.shape for operand in primals))
        return primals, (drawn[0] * scale, *drawn[1:]), normal_draw(2979 + 4096 * seed, x.shape)[0]

    scanned, plain = _selective_arms()
    assert_drawn_contract(scanned, draw, SCALES[edge], f"the selective scan {edge}",
                          truth_fn=plain, plain_fn=plain,
                          taking=order_set(taken, INTERPRETED_REMAT, PRODUCT_ORDER_SETS),
                          without=INTERPRETED_REMAT, seeds=marked_seeds(request))


@functools.cache
def _delta_arms(kernel: str):
    """The delta rule on `kernel` from a zero memory and its token oracle."""
    state = jnp.zeros((1, 2, 64, 64), jnp.float32)

    def run(*operands):
        with generation.chosen(gated_delta_rule=kernel):
            return recurrence_chunk.chunk_gated_delta_rule(*operands, state)[0]

    def recurrent(*operands):
        return delta_rule_support.recurrence(*operands, state.astype(operands[0].dtype))[0]

    return jax.jit(run), jax.jit(recurrent)


@functools.cache
def _selective_arms() -> tuple:
    """Rime's selective walk (planned for an sm90 and lowered to its composites' meaning off a GPU) and the
    portable scan of the same step, its documents' starts the draw's constant, reused across order sets. The
    walk's arm unjitted, as the Rime delta rule's is (`_rime_delta_arms`): a derivative traces it through its
    Python, its training launches selected within the target it assumes, where a jitted arm's jaxpr would
    select them after the assumption has closed."""
    from dew.nn.kernels.recurrence_algebra import selective_step
    from dew.nn.mixers.mamba import selective_scan as portable

    starts = jnp.zeros((1, 64), bool).at[0, 23].set(True)

    def scanned(x, pre, a, b, c, skip, bias):
        with (generation.assumed("sm90" if INTERPRETED else None, interpreted=False),
              generation.chosen(selective_scan="rime")):
            return recurrence_selective.selective_scan(x, pre, a, b, c, skip, None, starts, portable=portable,
                                                       dt_bias=bias)[0]

    def plain(x, pre, a, b, c, skip, bias):
        return portable(x, selective_step(pre, bias), a, b, c, skip, None, starts, chunk_size=32)[0]

    return scanned, jax.jit(plain)


def ssd_draw(seed: int, scale: float, rows: int = 1, heads: int = 2):
    """Mamba2's operands `(x, dt, a, b, c, skip, state)` over `rows` rows of `heads` heads (one group), their
    direction and the outputs' cotangents: inputs, the groups' input gates and the state at `scale`, positive
    steps, decays under zero."""
    x, steps, decay, b, c, skip, state = normal_draw(
        seed, (rows, 64, heads, 16), (rows, 64, heads), (heads,), (rows, 64, 1, 16), (rows, 64, 1, 16),
        (heads,), (rows, heads, 16, 16))
    primals = (x * scale, jax.nn.softplus(steps), -jnp.exp(decay), b * scale, c, skip, state * scale)
    drawn = normal_draw(seed + 1, *(t.shape for t in primals))
    direction = tuple(along * (scale if at in (0, 3, 6) else 1.0) for at, along in enumerate(drawn))
    return primals, direction, normal_draw(seed + 2, x.shape, state.shape)


def test_the_short_conv_holds_every_order():
    """The short conv on Rime's route (`short_conv.conv`, bound as a launch of XLA's conv by
    `derivatives.bind`; its composites' decompositions off a GPU) as a layer reaches them
    (`linear.causal_conv1d`, the route named, on an interpreted H100), with its bias and silu: every order
    finite wherever float64 is a normal float32 and the causal depthwise conv as its definition sums it is,
    at inputs and taps whose products near float32's ends. Two rows, which a mesh's data axis splits as the
    layer launches the kernels per shard of its rows (`linear._per_row_shard`)."""
    def draw(seed, scale):
        x, taps, bias = normal_draw(2677 + 4096 * seed, (2, 12, 128), (128, 1, 4), (128,))
        primals = (x * scale, taps, bias * scale)
        drawn = normal_draw(2678 + 4096 * seed, x.shape, taps.shape, bias.shape)
        direction = tuple(along * (scale if at != 1 else 1.0) for at, along in enumerate(drawn))
        return primals, direction, normal_draw(2679 + 4096 * seed, x.shape)[0]

    assert_drawn_contract(_short_conv_kernel, draw, 1.0, "the short conv",
                          truth_fn=_short_conv_plain, plain_fn=_short_conv_plain, without=INTERPRETED_REMAT,
                          seeds=SIZED_SEEDS)


def _short_conv_kernel(x, taps, bias):
    """The short conv on Rime's route, lowered for an H100 off a GPU (`generation.assumed`), its composites
    their decompositions there: a module function, so the order programs `contract_support` makes once a
    function (`_mesh_program`) serve every edge."""
    with generation.assumed("sm90" if INTERPRETED else None), generation.chosen(short_conv="rime"):
        return causal_conv1d(x, taps, activation=True, bias=bias)


def _short_conv_plain(x, taps, bias):
    """The causal depthwise conv as its definition sums it, with its bias and silu (`_short_conv_kernel`'s
    plain arm and truth), its taps `[D, 1, K]` as their module stores them."""
    width = taps.shape[-1]
    padded = jnp.pad(x, ((0, 0), (width - 1, 0), (0, 0)))
    summed = sum(padded[:, tap:tap + x.shape[1]] * taps[:, 0, tap] for tap in range(width)) + bias
    return jax.nn.silu(summed)


@pytest.mark.parametrize("taken", list(PRODUCT_ORDER_SETS))
def test_the_diagonal_scan_holds_its_orders(taken):
    """Two spans of HGRN, each log decay serving a group of 32 channels (a preconditioned key head's), with
    each token and the final state checked against a token walk."""
    def draw(seed, scale):
        x, g, state = normal_draw(1453 + 4096 * seed, (2, 70, 128), (2, 70, 4), (2, 128))
        primals = (x * scale, -jax.nn.softplus(-(g + 2.0)), state * scale)
        drawn = normal_draw(1454 + 4096 * seed, x.shape, g.shape, state.shape)
        direction = (drawn[0] * scale, drawn[1], drawn[2] * scale)
        return primals, direction, normal_draw(1455 + 4096 * seed, (2, 71, 128))[0]

    kernel, plain = _channel_arms(diagonal.diagonal_scan, diagonal.DIAGONAL_SCAN.choice, "rime")
    assert_drawn_contract(kernel, draw, 1.0, "the diagonal scan", truth_fn=plain,
                          plain_fn=plain, taking=order_set(taken, INTERPRETED_REMAT, PRODUCT_ORDER_SETS),
                          without=INTERPRETED_REMAT, seeds=SIZED_SEEDS)


WKV4_SEEDS = {"jvp of grad": 256}
"""The wkv4 scan's declared draws by order set where they are not `SIZED_SEEDS`: the jvp of its gradient
sized 256 on the mesh."""


@pytest.mark.parametrize("taken", list(PRODUCT_ORDER_SETS))
def test_the_wkv4_scan_holds_its_orders(taken):
    """RWKV4's normalized walk from fla's carry, its every order finite where fla's own recurrence's
    (`walk_matrix.fla_rwkv4`) in the inputs' precision and in float64 are, each final carry read as fla's
    (`walk_matrix.as_fla`); its values are held to that recurrence by check 1
    (`test_the_wkv4_walk_is_on_par_with_flas_own_recurrence`)."""
    def draw(seed, scale):
        decay, bonus, key, value, numerator, beta, top = normal_draw(
            1455 + 4096 * seed, (128,), (128,), (2, 9, 128), (2, 9, 128), (2, 128), (2, 128), (2, 128))
        state = jnp.stack([numerator * scale, jnp.exp(beta), top], axis=1)
        primals = (decay, bonus, 2.0 * key, value * scale, state)
        drawn = normal_draw(1456 + 4096 * seed, *(operand.shape for operand in primals))
        direction = (*drawn[:3], drawn[3] * scale, drawn[4])
        return primals, direction, normal_draw(1457 + 4096 * seed, (2, 12, 128))[0]

    from walk_matrix import as_fla

    kernel, truth = _channel_arms(as_fla(rwkv4.wkv4), rwkv4.WKV4.choice, "rime")
    assert_drawn_contract(kernel, draw, SCALES["normal"], "the wkv4 scan normal", truth_fn=truth,
                          plain_fn=truth,
                          taking=order_set(taken, INTERPRETED_REMAT, PRODUCT_ORDER_SETS),
                          without=INTERPRETED_REMAT, seeds=WKV4_SEEDS.get(taken, SIZED_SEEDS))


@pytest.mark.parametrize("packed", [False, True], ids=["whole", "packed"])
@pytest.mark.parametrize("kernel", ["rime", "xla"])
def test_the_wkv4_walk_is_on_par_with_flas_own_recurrence(kernel, packed):
    """RWKV4's walk on Rime's composites (their meaning off a GPU) and on the portable route, from fla's
    carry over one sequence or packed documents, held by check 1 to fla's own recurrence a token at a time
    (`walk_matrix.fla_rwkv4`, its running maximum decayed by adding the decay, apart from Dew's walk), its
    float64 run the truth: the outputs, the final carry read as fla's (`walk_matrix.as_fla`) and every
    operand's gradient (row 21103: the walk's contract measures a function against itself, its arms only
    its finiteness's, so a walk that dropped its bonus held it)."""
    from walk_matrix import as_fla, differentiated, fla_rwkv4, wkv4_draw

    def walked(*operands):
        with (generation.assumed("sm90" if INTERPRETED else None, interpreted=False),
              generation.chosen(wkv4=kernel)):
            return as_fla(rwkv4.wkv4)(*operands)

    assert_as_exact(jax.jit(differentiated(walked)), jax.jit(differentiated(fla_rwkv4)),
                    functools.partial(wkv4_draw, length=64, dtype=np.float32, packed=packed),
                    f"the wkv4 walk on {kernel}, packed={packed}", seeds=8)


def _joined_carry(scan_fn):
    """`scan_fn`'s output and final carry in one array, one token per field of the carry, so one loss holds
    both."""
    def joined(*operands):
        out, final = scan_fn(*operands)
        carry = final.reshape(out.shape[0], -1, out.shape[-1]).astype(out.dtype)
        return jnp.concatenate([out, carry], axis=1)

    return joined


@functools.cache
def _channel_arms(scan_fn, choice, named: str):
    """A channel walk on its `named` kernel (Rime's walks, planned for an sm90 and lowered to each
    composites' meaning off a GPU) and its token oracle (`walk_matrix.TRUTHS`), each output beside its final
    carry (`_joined_carry`)."""
    from walk_matrix import TRUTHS

    def walked(*operands):
        with (generation.assumed("sm90" if INTERPRETED else None, interpreted=False),
              generation.chosen(**{choice: named})):
            return scan_fn(*operands)

    return _joined_carry(walked), _joined_carry(lambda *operands: TRUTHS[choice](*operands, None))


def _gated(h, q, k, v, g, beta):
    """The delta rule decayed per key, each key's old value corrected toward the new one: `g` a scalar (the
    gated delta rule) or a vector of the keys' own (Kimi's delta attention)."""
    del q
    decayed = jnp.exp(g)[..., None] * h if g.ndim else jnp.exp(g) * h
    return decayed + beta * jnp.outer(k, v - k @ decayed)


def _read(h, q, k, v, g, beta):
    del k, v, g, beta
    return q @ h


@pytest.mark.mesh(devices=2)
@pytest.mark.shards(units=16, per_task=2)
def test_the_derived_delta_rule_chunks_hold_their_orders():
    """All orders through the scalar and per-key chunk rules near float32's least normal."""
    _order_cells("the derived delta rule's chunks", DELTA_UNITS, assert_derived_delta_contract)


def _derived_inputs(draws, scale, per_key):
    tokens, _, keys_, values = DERIVED_DELTA_GEOMETRY
    q, k, v = (jax.random.normal(d, (tokens, n)) * scale
               for d, n in zip(draws[:3], (keys_, keys_, values), strict=True))
    g = -jax.nn.softplus(jax.random.normal(draws[3], (tokens, keys_) if per_key else (tokens,)))
    beta = jax.nn.sigmoid(jax.random.normal(draws[4], (tokens,)))
    return q, k, v, g, beta


def assert_derived_delta_contract(per_key: bool, taken: str) -> None:
    def draw(seed, scale):
        draws = jax.random.split(seeded_key(3311 + per_key + 4096 * seed), 7)
        primals = _derived_inputs(draws, scale, per_key)
        tangents = tangent_keys(draws[5], len(primals), seed)
        direction = tuple(jax.random.normal(along, x.shape)
                          for along, x in zip(tangents, primals, strict=True))
        return primals, direction, jax.random.normal(draws[6], primals[2].shape)

    derived, scanned = _derived_delta_arms(per_key)
    edge = "near the least normal"
    # The training mesh's program alone: each order's unpartitioned one compiled as long again (a per-key
    # second order's tens of seconds); the seam's unpartitioned orders are the binder's bound-seam witnesses'
    # (test_contracts_algebra) and its chunk adjoint's, which takes both placements.
    assert_drawn_contract(derived, draw, SCALES[edge], f"the derived delta rule {edge}",
                          truth_fn=scanned, plain_fn=scanned, taking=ORDER_SETS[taken], placement="mesh")


DERIVED_DELTA_GEOMETRY = (24, 8, 4, 6)
"""The derived delta rule's contract cells' tokens, chunk, keys and values."""


def _chunks(tree, chunk: int):
    return jax.tree.map(lambda x: x.reshape(-1, chunk, *x.shape[1:]), tree)


@functools.cache
def _derived_delta(per_key: bool):
    """One transition's chunk forms for the forward and the explicit adjoint over the same chunk geometry: the
    delta rule `_gated` steps, read as `_read` reads."""
    _, chunk, keys_, values = DERIVED_DELTA_GEOMETRY
    shapes = {"q": (chunk, keys_), "k": (chunk, keys_), "v": (chunk, values),
              "g": (chunk, keys_) if per_key else (chunk,), "beta": (chunk,)}
    operands = {name: jax.ShapeDtypeStruct(shape, jnp.float32) for name, shape in shapes.items()}
    return recurrence_forms.forms(recurrence_forms.Transition.of(operands, delta=True, scale=1.0))


def _tokenwise(q, k, v, g, beta):
    def one(h, token):
        h = _gated(h, *token)
        return h, _read(h, *token)

    zero = jnp.zeros((k.shape[-1], v.shape[-1]), q.dtype)
    return jax.lax.scan(one, zero, (q, k, v, g, beta))[1]


@functools.cache
def _derived_delta_arms(per_key: bool, *, adjoint=False):
    """Keep a single chunk body for the forward and for the explicit query adjoint."""
    forms = _derived_delta(per_key)
    tokens, chunk, keys_, values = DERIVED_DELTA_GEOMETRY
    d_out = (jax.random.normal(jax.random.split(jax.random.key(3312), 6)[5], (tokens, values))
             if adjoint else None)

    def walked(state, part):
        prepared = forms.prepare(part)
        next_state, kept = forms.step(state, prepared)
        return next_state, state if adjoint else forms.mapped(prepared, state, kept)

    def backward(d_state, given):
        part, state, d_chunk = given
        d_state, d_part = forms.backward(part, state, d_state, d_chunk)
        return d_state, d_part["q"]

    def derived(q, k, v, g, beta):
        parts = _chunks({"q": q, "k": k, "v": v, "g": g, "beta": beta}, chunk)
        _, outputs = jax.lax.scan(walked, jnp.zeros((keys_, values)), parts)
        if not adjoint:
            return outputs.reshape(tokens, values)
        given = (parts, outputs, _chunks(d_out, chunk))
        _, d_queries = jax.lax.scan(backward, jnp.zeros((keys_, values)), given, reverse=True)
        return d_queries.reshape(tokens, keys_)

    if adjoint:
        return derived, jax.grad(lambda *args: jnp.sum(_tokenwise(*args) * d_out))
    return jax.jit(derived), jax.jit(_tokenwise)


@pytest.mark.shards(units=8, per_task=1)
def test_the_derived_delta_rules_chunk_adjoint_holds_its_orders():
    _order_cells("the derived delta rule's chunk adjoint", tuple((taken,) for taken in ORDER_SETS),
                 assert_derived_adjoint_contract)


def assert_derived_adjoint_contract(taken: str) -> None:
    """Differentiate the explicit reverse walk over the same three chunks as the forward."""
    draws = jax.random.split(jax.random.key(3312), 6)
    primals = _derived_inputs(draws, 1.0, per_key=False)
    gradient, tokenwise = _derived_delta_arms(per_key=False, adjoint=True)
    direction = tuple(jax.random.normal(draws[5], x.shape) for x in primals)
    cotangent = jax.random.normal(draws[0], primals[0].shape)
    assert_contract(gradient, primals, direction, cotangent, "the derived delta-rule adjoint",
                    truth_fn=tokenwise, plain_fn=tokenwise, taking=ORDER_SETS[taken])


TURNED_STARTS = np.zeros((1, 40), bool)


TURNED_STARTS[0, [0, 17]] = True
"""The turned call's contract's two packed documents."""


def _framed_scores(query, key, value, starts):
    """A turned call's `(output, final memory in its last frame)` in plain arithmetic from its frames' keys
    and queries (`query`, `key` `[B, T, H, K]`), its decay `exp(-0.05)` a token, write gate one, scale one, a
    readout after its update: every pair of one document summed whole, no chunk."""
    length = query.shape[1]
    ids = jnp.cumsum(jnp.asarray(starts, jnp.int32), axis=1)
    same = (ids[:, :, None] == ids[:, None, :]) & jnp.tril(jnp.ones((length, length), bool))[None]
    lag = jnp.arange(length)[:, None] - jnp.arange(length)[None, :]
    weight = jnp.where(same, jnp.exp(-0.05 * lag)[None], 0.0)
    out = jnp.einsum('bsu,bshk,buhk,buhv->bshv', weight, query, key, value)
    last = (ids == ids[:, -1:]) * jnp.exp(-0.05 * (length - 1 - jnp.arange(length)))[None]
    return out, jnp.einsum('bu,buhk,buhv->bhkv', last, key, value)


def _turned_plainly(query, key, value, turn):
    """`_framed_scores` of keys and queries turned by their documents' summed turns, each plainly (the
    contract's truth and plain formula)."""
    ids = jnp.cumsum(jnp.asarray(TURNED_STARTS, jnp.int32), axis=1)
    within = (ids[:, :, None] == ids[:, None, :]) & jnp.tril(jnp.ones((ids.shape[1],) * 2, bool))[None]
    angle = jnp.einsum('bsu,buha->bsha', within.astype(turn.dtype), turn)
    cos, sin = jnp.cos(angle), jnp.sin(angle)
    out, held = _framed_scores(*(decays.rotated(x, cos, sin) for x in (query, key)), value, TURNED_STARTS)
    return out, decays.rotated(held, cos[:, -1, :, None], -sin[:, -1, :, None], axis=-2)


@pytest.mark.parametrize("taken", list(ORDER_SETS))
def test_a_turned_call_holds_every_order(taken):
    """A turned call (`recurrence_turned.call`: its keys and queries in their documents' frames, its turns'
    gradient in the crossing form) over a plain launch of an unturned call's arithmetic (`_framed_scores`),
    its keys, queries and values at `edge` and its turns of up to 3 radians: every order finite where the
    plain formula's is (`_turned_plainly`, its float64 the truth; row 7419),
    forward mode through its launch's own tangent (row 8573), an order set a case (`ORDER_SETS`)."""
    shapes = ((1, 40, 1, 6),) * 2 + ((1, 40, 1, 2),)
    def draw(seed, scale):
        operands = normal_draw(draw_stream(7419, seed, 0), *shapes, scale=scale)
        turns = np.random.default_rng(draw_stream(7419, seed, 1, fixture=7419))
        turn = jnp.asarray(turns.uniform(-3.0, 3.0, (1, 40, 1, 2)), jnp.float32)
        direction = normal_draw(draw_stream(7419, seed, 2, fixture=7420), *shapes, (1, 40, 1, 2), scale=scale)
        return ((*operands, turn), direction,
                normal_draw(draw_stream(7419, seed, 3, fixture=7421), (1, 40, 1, 2), (1, 1, 6, 2)))
    rule, plainly = _turned_arms()
    assert_drawn_contract(rule, draw, 1.0, "a turned call",
                          truth_fn=plainly, plain_fn=plainly, taking=ORDER_SETS[taken], seeds=SIZED_SEEDS)


@functools.cache
def _turned_arms() -> tuple:
    """`test_a_turned_call_holds_every_order`'s arms, `(rule, plainly)`, each jitted once a
    process, so the order programs `contract_support` makes once a function (`_mesh_program`) serve every
    edge and order set."""
    ones, decays = jnp.ones((1, 40, 1), jnp.float32), jnp.full((1, 40, 1), -0.05, jnp.float32)

    def launch(context, query, key, value, g, beta, state, skip, entry, turning):
        del context, g, beta, state, skip, entry, turning
        return _framed_scores(query, key, value, TURNED_STARTS)

    def rule(query, key, value, turn):
        return recurrence_turned.call(launch, query, key, value, decays, ones, None, None, turn,
                                      TURNED_STARTS, scale=1.0, group=1)

    return jax.jit(rule), jax.jit(_turned_plainly)


def test_the_squash_holds_every_order():
    """ATK's squash `r / (1 + |r|)` (`preconditioned._squash`, its tangent `dr / (1 + |r|)^2` divided twice,
    its primal itself): every order finite wherever float64 is a normal float32 and wherever the plain
    quotient is, at values near float32's ends, where it saturates and `1 + |r|` rounds to `|r|`."""
    primals = normal_draw(1458, (64,))
    direction = normal_draw(1459, (64,))
    (cotangent,) = normal_draw(1460, (64,))

    def plain(r):
        return r / (1.0 + jnp.abs(r))

    assert_contract(preconditioned._squash, primals, direction, cotangent, "ATK's squash",
                    plain_fn=plain)


def _squash_emitted(primals: jax.Array, along: jax.Array) -> tuple[jax.Array, jax.Array]:
    """ATK's squash's emitted tangent at `primals` along `along` and that form's transpose of `along`, as its
    binding dispatches it (`tangents.tangent`, its generated form at the operands' width, under the
    numerics in force)."""
    from dew.nn.derived import tangents

    value = preconditioned._squash(primals)

    def emitted(moving):
        found = tangents.tangent("squash", "elementwise", (primals,), (moving,), value)
        return jax.tree.leaves(found)[0]

    (transposed,) = jax.linear_transpose(emitted, along)(along)
    return emitted(along), transposed


@pytest.mark.parametrize("forms", ["fast", "accurate"])
@pytest.mark.parametrize(("dtype", "r", "direction", "slope"), [
    (jnp.float32, 2.0 ** 80, 2.0 ** 100, 2.0 ** -60), (jnp.float64, 2.0 ** 60, 1.0, 2.0 ** -120)],
    ids=["float32", "float64"])
def test_the_squashs_derivative_divides_its_direction_where_it_saturates(forms, dtype, r, direction, slope):
    """ATK's squash (`preconditioned._squash`) where `1 + |r|` rounds to `|r|`, under either policy: its
    tangent and its cotangent the direction divided by `1 + |r|` twice, exactly `slope` here, through its
    binding and as its emitted form computes them (`tangents.tangent`, its generated tangent and that form's
    transpose at the declaration's own width). A float32 `r` of 2^80 with a direction and a cotangent of 2^100
    gives 2^-60, which a coefficient `1 / (1 + |r|)^2` rounded before the direction meets it (2^-160) loses
    to zero; a float64 `r` of 2^60 with a unit direction gives 2^-120, which float64's own quotient rule
    `((1 + |r|) - |r|) dr / (1 + |r|)^2` cancels to zero."""
    import dataclasses

    from dew.nn.kernels import generation

    with (jax.enable_x64(new_val=jnp.dtype(dtype) == jnp.float64),
          generation.run_precision(dataclasses.replace(generation.numerics(), forms=forms))):
        primals, along = jnp.full((4,), r, dtype), jnp.full((4,), direction, dtype)
        _, tangent = jax.jvp(preconditioned._squash, (primals,), (along,))
        (pulled,) = jax.vjp(preconditioned._squash, primals)[1](along)
        formed, transposed = _squash_emitted(primals, along)
    for found in (tangent, pulled, formed, transposed):
        np.testing.assert_array_equal(np.asarray(found), np.full((4,), slope, dtype))


@pytest.mark.parametrize("forms", ["fast", "accurate"])
@pytest.mark.parametrize("scale", [4.0, 2.0 ** 60], ids=["ordinary", "saturated"])
def test_the_squashs_float64_tangent_holds_its_derivative_as_dispatched(forms, scale):
    """ATK's squash's float64 tangent and its transpose as dispatched (`tangents.tangent`, its generated
    float64 form), under either policy, within the roundings of its chain and its truth's of the derivative
    `dr / (1 + |r|)^2` computed apart in NumPy's float64 (three each), on ordinary draws and on draws where
    `1 + |r|` rounds to `|r|`: a finite, nonzero wrong magnitude that range alone admits fails here."""
    import dataclasses

    from reference_error import assert_within_roundings

    from dew.nn.kernels import generation

    rng = np.random.default_rng(6731)
    r = rng.uniform(-scale, scale, 256)
    direction = rng.standard_normal(256)
    truth = direction / (1.0 + np.abs(r)) ** 2
    with (jax.enable_x64(new_val=True),
          generation.run_precision(dataclasses.replace(generation.numerics(), forms=forms))):
        emitted = _squash_emitted(jnp.asarray(r, jnp.float64), jnp.asarray(direction, jnp.float64))
    for found in emitted:
        assert_within_roundings(found, truth, roundings=6, dtype=np.float64)


def _momentum_walk_contract(real: jax.Array, label: str) -> None:
    """`recurrence_inner.momentum_walk` over two rows of `real`'s tokens, three entries a token, holding
    every derivative order against the walk a token at a time in float64 (`assert_contract`)."""
    length = real.shape[1]
    mu, a = normal_draw(14203, (2, length), (2, length))
    update, momentum, weights = normal_draw(14204, (2, length, 3), (2, 3), (2, 3), scale=1.0)
    d_mu, d_a = normal_draw(14205, (2, length), (2, length))
    d_update, d_momentum, d_weights = normal_draw(14206, (2, length, 3), (2, 3), (2, 3), scale=1.0)
    w_ct = normal_draw(14207, (2, length, 3), (2, length, 3))

    def plain_walk(m_gate, a_gate, u_step, m_init, w_init):
        def step(carry, inputs):
            s, w = carry
            m_t, a_t, live_t, u_t = inputs
            s_next = jnp.where(live_t[:, None], m_t[:, None] * s + u_t, s)
            w_next = jnp.where(live_t[:, None], a_t[:, None] * w + s_next, w)
            return (s_next, w_next), (s_next, w_next)

        _, (ss, ws) = jax.lax.scan(
            step, (m_init, w_init),
            (jnp.moveaxis(m_gate, 1, 0), jnp.moveaxis(a_gate, 1, 0),
             jnp.moveaxis(real, 1, 0), jnp.moveaxis(u_step, 1, 0)))
        return jnp.moveaxis(ss, 0, 1), jnp.moveaxis(ws, 0, 1)

    assert_contract(lambda m_gate, a_gate, u_step, m_init, w_init: recurrence_inner.momentum_walk(
        m_gate, a_gate, real, u_step, m_init, w_init),
        (mu, a, update, momentum, weights), (d_mu, d_a, d_update, d_momentum, d_weights), w_ct,
        label, truth_fn=plain_walk, plain_fn=plain_walk)


@pytest.mark.parametrize(("length", "stepped"), [(4, True), (32, False)], ids=["short", "long"])
def test_a_walk_traced_for_a_gpu_steps_a_short_walks_tokens_in_turn_and_holds_every_order(length, stepped):
    """`momentum_walk` traced for an sm90 (`generation.assumed`): a walk of an in-context memory's 4-token
    chunk, within `recurrence_inner.SEQUENTIAL_WALK`, steps its tokens in one scan carrying its states, as
    a CPU steps every walk, holding every derivative order against the walk a token at a time (the momentum
    walk seam's contract, as a GPU runs it); a 32-token one composes them as an associative tree, no such
    scan in its program (row 16546: the tree's heights are a step's graph again)."""
    real = jnp.asarray(np.random.default_rng(16546).random((2, length)) > 0.25)
    with generation.assumed("sm90"):
        program = jax.make_jaxpr(lambda update: recurrence_inner.momentum_walk(
            jnp.full((2, length), 0.5), jnp.full((2, length), 0.9), real, update, jnp.zeros((2, 3)),
            jnp.zeros((2, 3))))(jnp.ones((2, length, 3)))
        def walked(jaxpr) -> bool:
            # The walk's own loop, within the linear map its expansion runs (`generation.linear_map`): a scan
            # over its tokens carrying its states, not a map over stacked values.
            return any((equation.primitive is jax.lax.scan_p and equation.params["length"] == length
                        and scan_counts(equation)[1] > 0)
                       or ((expansion := high_expansion(equation)) is not None and walked(expansion))
                       for equation in equations(jaxpr))

        assert walked(program.jaxpr) == stepped
        if stepped:
            _momentum_walk_contract(real, f"a {length}-token momentum walk as an sm90 walks it")


@pytest.mark.parametrize("seam", ("prefix", "momentum walk", "scaled ratio", "layer norm"))
def test_a_mini_batched_memorys_prefixes_and_norm_hold_every_order(seam):
    """`recurrence_inner`'s scaled double-float prefix (`_prefix_added`), lower-triangular momentum walk
    (`_lower_tri_walk` via `momentum_walk`) and scaled LayerNorm quotient (`_scaled_ratio` directly and via
    `layer_normed`): every derivative order finite wherever float64 is a normal float32 and the plain formula
    is (row 14200), the scaled ratio, bound through the binder to its meaning and saving nothing of its own,
    at its bound orders (`BOUND_ORDERS`), alone and in the layer norm it divides (testing.md's bound seam)."""
    scale = 1.0
    if seam == "prefix":
        entering, steps = normal_draw(14200, (2, 3), (2, 4, 3), scale=scale)
        p_dirs = normal_draw(14201, (2, 3), (2, 4, 3), scale=scale)
        (p_ct,) = normal_draw(14202, (2, 4, 3))

        def plain_prefix(held, delta):
            return jnp.expand_dims(held, 1) + jnp.cumsum(delta, axis=1)

        assert_contract(functools.partial(recurrence_inner._prefix_added, 1), (entering, steps), p_dirs, p_ct,
                        "mini-batched prefix", truth_fn=plain_prefix, plain_fn=plain_prefix)
        return
    if seam == "momentum walk":
        _momentum_walk_contract(jnp.asarray([[True, True, False, True], [True, False, True, True]]),
                                "mini-batched momentum walk")
        return
    (weight,) = normal_draw(14209, (3, 4))
    (d_weight,) = normal_draw(14211, (3, 4))
    (r_ct,) = normal_draw(14212, (2, 3, 4))
    if seam == "scaled ratio":
        root_raw, centered = normal_draw(14208, (2, 3, 1), (2, 3, 4), scale=scale)
        root = jnp.abs(root_raw) + jnp.asarray(LEAST, root_raw.dtype)
        d_root, d_centered = normal_draw(14210, (2, 3, 1), (2, 3, 4), scale=scale)

        def plain_ratio(r, x, w):
            return (x / r) * w

        assert_contract(
            lambda r, x, w: recurrence_inner._scaled_ratio(1, r, x, w),
            (root, centered, weight), (d_root, d_centered, d_weight), r_ct,
            "mini-batched scaled ratio", truth_fn=plain_ratio, plain_fn=plain_ratio,
            taking=BOUND_ORDERS)
        return
    x_in, b_in = normal_draw(14213, (2, 3, 4), (3, 4), scale=scale)
    dx_in, db_in = normal_draw(14214, (2, 3, 4), (3, 4), scale=scale)

    def plain_norm(x, w, b):
        c = x - jnp.mean(x, axis=-1, keepdims=True)
        return (c / jnp.sqrt(jnp.mean(c * c, axis=-1, keepdims=True) + 1.0)) * w + b

    assert_contract(lambda x, w, b: recurrence_inner.layer_normed(x, w, b, 1.0),
                    (x_in, weight, b_in), (dx_in, d_weight, db_in), r_ct,
                    "mini-batched layer norm", truth_fn=plain_norm, plain_fn=plain_norm,
                    taking=BOUND_ORDERS)


def test_a_run_updating_in_its_backward_moves_as_its_step_would():
    """A scanned run that updates its weights in its backward (`dew.nn.in_backward.scanned_run`, a rule whose
    weights' cotangent is the step's new weights, row 4796), over three layers of a tanh projection and an
    SGD step: its primal and its one reverse pass finite wherever its float64 run is a normal float32. It
    runs inside a step alone, which takes it once in reverse: no other order (`REVERSE_ONLY`)."""
    from dew.nn import in_backward

    def update(path, index, gradient, weights, moments):
        return jax.tree.map(lambda w, g: w - 0.5 * g, weights, gradient), {}

    def layer(weights, x, key, metadata):
        return jnp.tanh(x @ weights["kernel"])

    def run(kernel, x):
        norms = {"sumsq": jnp.zeros((3,), kernel.dtype), "nonfinite": jnp.zeros((3,), kernel.dtype)}
        with in_backward.planned(in_backward.InBackward(update=update, moments=())):
            return in_backward.scanned_run(("layers_0_2",), layer, {"kernel": kernel}, None, {}, norms, x,
                                           None, (None,))

    def draw(seed, scale):
        primals = normal_draw(4796 + 4096 * seed, (3, 4, 4), (2, 4), scale=scale)
        direction = normal_draw(4797 + 4096 * seed, (3, 4, 4), (2, 4), scale=scale)
        return primals, direction, normal_draw(4798 + 4096 * seed, (2, 4))[0]

    assert_drawn_contract(run, draw, 1.0, "a run updating in its backward",
                          without=REVERSE_ONLY, seeds=SIZED_SEEDS)


def test_scaled_exp_holds_every_order():
    """`decays.scaled_exp`, a value decayed by `exp` of an exponent at most 0, its derivatives JAX's: its
    orders (`BOUND_ORDERS`) finite wherever float64 is a normal float32 and the plain `value * exp(exponent)`
    is, at decays from 0 to past fp32's least normal."""
    value, direction, cotangent = normal_draw(1707, (6,), (6,), (6,))
    exponent = -jnp.asarray([0.0, 0.5, 3.0, 40.0, 90.0, 150.0], jnp.float32)
    (rate,) = normal_draw(1708, (6,))
    assert_contract(decays.scaled_exp, (value, exponent), (direction, rate), cotangent, "scaled exp",
                    plain_fn=lambda value, exponent: value * jnp.exp(exponent), taking=BOUND_ORDERS)


@pytest.mark.mesh(devices=2)
def test_a_guarded_product_holds_every_order():
    """`log_linear._product`, a product of two operands summed in fp32 bound to its meaning, the contraction
    of its operands' finite parts (each order a product again), its first-order reverse stated (each
    operand's dot of the cotangent with the other's finite part, from its operands held), the meaning's
    transpose at an infinite entry too: every order finite wherever float64 is a normal float32 and the plain
    product's is, the truth an unrestricted einsum's in float64; each operand's
    cotangent placed as the operand where an Explicit mesh splits a reader's key axis and a memory's value
    axis, which each transpose contracts; a zero cotangent annihilates an infinite operand's term at the
    seam, and a log-linear call's read overflowed above its level (a bf16 query of 2^70 against a write of
    2^35 by 2^35 in the chunk before it, within the stated range) where no cotangent reaches it leaves every
    gradient as it is without that query: its written key's and value's, which a selected reader's
    cotangent reaches through the same memory, nonzero."""
    from dew.nn.kernels import log_linear

    a, b, seeded, along_a, along_b = normal_draw(1466, (2, 3, 4), (2, 5, 4), (2, 3, 5), (2, 3, 4), (2, 5, 4))
    product = functools.partial(log_linear._product, 'btk,bpk->btp')
    einsum = functools.partial(jnp.einsum, 'btk,bpk->btp')
    assert_contract(product, (a, b), (along_a, along_b), seeded, "a guarded product", plain_fn=einsum,
                    truth_fn=einsum)
    infinite, ones = jnp.asarray([[[np.inf], [2.0]]]), jnp.ones((1, 1, 1))
    _, pulled = jax.vjp(product, infinite, ones)
    assert float(pulled(jnp.asarray([[[0.0], [1.0]]]))[1][0, 0, 0]) == 2.0
    along = jnp.asarray([[[1.0], [0.0]]])
    _, tangent = jax.jvp(product, (infinite, ones), (along, jnp.zeros_like(ones)))
    assert float(tangent[0, 0, 0]) == float(pulled(along)[0][0, 0, 0]) == 1.0
    explicit = (jax.sharding.AxisType.Explicit,)
    mesh = jax.make_mesh((2,), ("x",), axis_types=explicit, devices=jax.devices()[:2])
    placements = (jax.sharding.PartitionSpec(None, None, "x"), jax.sharding.PartitionSpec(None, "x", None))
    with jax.set_mesh(mesh):
        split = [jax.device_put(jnp.ones((1, 4, 4), jnp.bfloat16), jax.sharding.NamedSharding(mesh, spec))
                 for spec in placements]
        out, pull = jax.vjp(product, *split)
        cotangents = pull(jnp.ones_like(out))
    assert tuple(jax.typeof(c).sharding.spec for c in cotangents) == placements
    assert all(np.all(np.asarray(c, np.float32) == 4) for c in cotangents)
    q, w, ct = np.zeros((1, 128, 1, 16)), np.ones((1, 128, 1, 8)), np.zeros((1, 128, 1, 16))
    k, v = np.random.default_rng(1466).standard_normal((2, 1, 128, 1, 16)) / 4
    k[0, 10, 0, 0], v[0, 10, 0, 0], w[0, 100] = 2.0 ** 35, 2.0 ** 35, 2.0
    q[0, 101, 0, 0], ct[0, 101] = 1.0, 1.0

    def gradients(discarded):
        reads = q.copy()
        reads[0, 100, 0, 0] = discarded
        _, pull = jax.vjp(lambda *x: log_linear.log_linear_attention(*x, jnp.zeros((1, 128, 1)), w),
                          *(jnp.asarray(x, jnp.bfloat16) for x in (reads, k, v)))
        return [np.asarray(d, np.float32) for d in pull(jnp.asarray(ct, jnp.bfloat16))]

    overflowed, plain = gradients(2.0 ** 70), gradients(0.0)
    assert all(np.array_equal(d, e) for d, e in zip(overflowed, plain, strict=True))
    assert overflowed[1][0, 10, 0, 0] != 0 and overflowed[2][0, 10, 0, 0] != 0


@pytest.mark.shards(units=4, per_task=2)
def test_the_delta_rule_ports_hold_their_orders():
    def check(per_key, taken):
        for edge in ("normal", "near the least normal"):
            assert_delta_rule_port_contract(per_key, edge, taken, SIZED_SEEDS)

    _order_cells("the delta rule ports' units", PORT_UNITS, check)


def assert_delta_rule_port_contract(per_key: bool, edge: str, taken: str, seeds: int) -> None:
    """fla's chunked gated delta rule and Kimi delta attention on the ported kernels
    (`fla_gdn.chunk_gated_delta_rule`, `fla_kda.chunk_kda`, custom VJPs over Triton kernels, interpreted off a
    GPU) at unit inputs and near float32's least normal. Each port runs on two heads so its mesh
    vjp resolves against the independent token recurrence."""
    def draw(seed, scale):
        operands, direction, _ = delta_rule_draw(
            2661 + per_key, seed, scale, key_heads=2, value_heads=2, width=64, length=64, per_key=per_key,
            memory=False)
        cotangent = normal_draw(draw_stream(2661 + per_key, seed, 3, fixture=2663), operands[2].shape)[0]
        return operands, direction, cotangent

    ported, recurrent = _delta_arms("fla")
    assert_drawn_contract(ported, draw, SCALES[edge], f"the {'kda' if per_key else 'gdn'} port {edge}",
                          truth_fn=recurrent, plain_fn=recurrent, taking=PRODUCT_ORDER_SETS[taken],
                          seeds=seeds)


RIME_READOUTS = ((False, True, True, 'before', True), (False, False, True, 'apart', False),
                 (True, False, False, 'before', False))
"""The Rime chunked rules' cells reading another state than after each update (the rule, a key dimension's
decay, packed documents, the readout, an own write's weight): the linear rule before the update along a key
dimension's decay, its own write weighed (RWKV6's), apart from its own write under a head's (Mamba-3's), and
the delta rule before the update."""

RIME_FORWARD = {"primal": ("primal",)}
"""The order Rime's launches hold of the linear rule under a decay a head (the cells' linear rule's,
Mamba-3's): its forward alone, its decay's training refused until its launches give each step's decay
gradient its own (ledger 21335, `recurrence_chunk._trains_decay`)."""


def _rime_orders(delta: bool, per_key: bool) -> dict:
    """The order sets Rime's launches hold of a cell's rule (`RIME_FORWARD` for the linear rule's decay a
    head)."""
    return PRODUCT_ORDER_SETS if delta or per_key else RIME_FORWARD


RIME_DELTA_UNITS = (
    tuple((delta, per_key, packed, 'after', False, taken)
          for delta, per_key, packed in itertools.product((True, False), (False, True), (False, True))
          for taken in _rime_orders(delta, per_key))
    + tuple((*cell, taken) for cell in RIME_READOUTS for taken in _rime_orders(*cell[:2])))
"""The Rime chunked rules' cells: the delta rule or the linear rule, a head's decay or a key dimension's, a
row whole or packed documents, read after each update or in `RIME_READOUTS`' readouts, over the order sets a
rule bound per product runs (`PRODUCT_ORDER_SETS`), the linear rule's decay a head its forward alone."""

RIME_DELTA_CUTS = (0, 30, 101)
"""The packed cells' documents' first tokens over 130: a tail alone, a chunk and a tail, a tail; the row's
first continuing its entering state."""


@pytest.mark.shards(units=19, per_task=2)
def test_the_rime_delta_rule_holds_its_orders():
    """The chunked delta rule on Rime's launches (`rime_delta.rule`; its composites' decompositions off a GPU,
    lowered for an H100) as a layer's route reaches it (`recurrence_chunk.chunk_gated_delta_rule`, the route
    named, its queries, keys and values handed over in bf16 as a layer rounds them for a kernel), or the
    linear rule's as GLA's and Mamba-2's reach it (`recurrence_chunk.chunk` without the delta rule, its
    write at its gate): two value heads reading one key head of 64, from an entering state, over 130 tokens
    (two chunks and a tail), whole or as packed documents each a chunk table's chunks of its own
    (`RIME_DELTA_CUTS`), a head's decay or a key dimension's, each query reading the state after its token's
    update, before it (its own write weighed, RWKV6's) or apart from its own write (`RIME_READOUTS`); its
    output and final state against the token recurrence, beside the portable route's on the same operands,
    at unit inputs and near float32's least normal."""
    def check(delta, per_key, packed, readout, own, taken):
        for edge in ("normal", "near the least normal"):
            assert_rime_delta_contract(per_key, packed, edge, taken, SIZED_SEEDS, delta=delta,
                                       readout=readout, own=own)

    _order_cells("the Rime delta rule's units", RIME_DELTA_UNITS, check)


def assert_rime_delta_contract(per_key: bool, packed: bool, edge: str, taken: str, seeds: int, *,
                               delta: bool = True, readout: str = 'after', own: bool = False) -> None:
    salt = 2690 + 2 * per_key + packed + 4 * (not delta) + 8 * ('after', 'before', 'apart').index(readout)

    def draw(seed, scale):
        primals, direction, cotangent = delta_rule_draw(
            salt, seed, scale, key_heads=1, value_heads=2, width=64, length=130, per_key=per_key, own=own)
        return primals, direction, jnp.concatenate([part.ravel() for part in cotangent])

    rule, portable, recurrent = _rime_delta_arms(packed, delta, readout, own)
    form = ('kda' if per_key else 'gdn') if delta else f"linear ({'key' if per_key else 'head'} decay)"
    label = (f"the rime {form} rule read {readout}{', its own write weighed' if own else ''}"
             f"{' of packed documents' if packed else ''} {edge}")
    assert_drawn_contract(rule, draw, SCALES[edge], label, truth_fn=recurrent, plain_fn=portable,
                          taking={**PRODUCT_ORDER_SETS, **RIME_FORWARD}[taken], seeds=seeds)


@functools.cache
def _rime_delta_arms(packed: bool, delta: bool = True, readout: str = 'after', own: bool = False) -> tuple:
    """The Rime delta rule's arms, or the linear rule's (`delta` false), each query reading the state
    `readout` names, its own write weighed by the last operand where `own` (`Hooks.own_weight`), `(rule,
    portable, recurrence)`, each its output and final state flattened, made once a process for its documents
    (`packed`: a site constant), so the order programs `contract_support` makes once a function serve every
    edge and order set: Rime's route and the portable one on the queries, keys and values a layer hands a
    kernel, in bf16, and the token recurrence. The routes unjitted: a derivative traces each through its
    Python, its launches' rules selecting within the target it assumes, where a jitted arm's jaxpr would run
    them after the assumption has closed."""
    starts = (jnp.zeros((1, 130), bool).at[0, list(RIME_DELTA_CUTS[1:])].set(True) if packed else None)
    segments = len(RIME_DELTA_CUTS) if packed else None

    def routed(kernel):
        def run(query, key, value, g, beta, state, *weight):
            tokens = tuple(x.astype(jnp.bfloat16) for x in (query, key, value))
            with (generation.assumed("sm90" if INTERPRETED else None),
                  generation.chosen(gated_delta_rule=kernel)):
                if delta and readout == 'after':
                    out, final = recurrence_chunk.chunk_gated_delta_rule(
                        *tokens, g, beta, state, starts=starts, max_segments=segments)
                else:
                    hooks = recurrence.Hooks(scale=query.shape[-1] ** -0.5, delta=delta, write_gate=not delta,
                                             decay='vector' if g.ndim == 4 else 'scalar', reads=readout,
                                             own_weight=own)
                    gated = dict(log_decay=g, beta=beta, **({'own': weight[0]} if own else {}))
                    out, final = recurrence_chunk.chunk(
                        hooks, recurrence_chunk.Chunk(*tokens, state=state, starts=starts, **gated),
                        max_segments=segments)
            return out.astype(jnp.float32), final

        return flattened(run)

    def recurrent(*operands):
        operands, weight = operands[:6], operands[6:]
        rule = functools.partial(delta_rule_support.rule_math, delta=delta, readout=readout,
                                 own=weight[0] if own else None)
        cuts = (RIME_DELTA_CUTS,) if packed else None
        return delta_rule_support.recurrence(*operands, cuts=cuts, rule=rule)

    return routed("rime"), routed("xla"), jax.jit(flattened(recurrent))


@pytest.mark.check1_shards(seeds=8, per_task=8)
def test_the_chunked_op_holds_every_order(request):
    """Every order of a scaled delta rule with a skip, from an empty memory, against the token walk."""
    hooks = recurrence.Hooks(decay="scalar", skip=True, scale=8 ** -0.5)

    def draw(seed, scale):
        operands, direction, _ = delta_rule_draw(
            2680, seed, scale, key_heads=2, value_heads=2, width=8, length=12, per_key=False,
            fixture=2664, memory=False)
        skip, along = _skip_draw(2680, seed, 2667)
        return ((*operands, skip), (*direction, along),
                normal_draw(draw_stream(2680, seed, 5, fixture=2669), operands[2].shape)[0])

    def chunked(q, k, v, g, beta, skip):
        inputs = recurrence_chunk.Chunk(q, k, v, log_decay=g, beta=beta, skip=skip)
        return recurrence_chunk.chunk(hooks, inputs, chunk_size=4)[0]

    def recurrent(q, k, v, g, beta, skip):
        out, _ = delta_rule_support.recurrence(q, k, v, g, beta, jnp.zeros((1, 2, 8, 8), q.dtype))
        return out + skip[:, None] * v

    assert_drawn_contract(chunked, draw, SCALES["normal"], "the chunked op normal",
                          truth_fn=recurrent, plain_fn=recurrent, seeds=marked_seeds(request))


def _skip_draw(salt, seed, fixture):
    return tuple(normal_draw(draw_stream(salt, seed, 3 + i, fixture=fixture + i), (2,))[0]
                 for i in range(2))


def test_the_rime_ssd_scan_holds_its_orders():
    """Mamba-2's SSD in fp32 on Rime's linear rule (its composites' decompositions off a GPU, lowered for an
    H100) at its kernel boundary (`_rime_ssd`), the skip added after, against the token recurrence: its
    primal and reverse orders, a custom VJP's, whose forward mode its selector's binding gives
    (`recurrence_chunk._per_product`), which trains it on Rime nowhere until its launches give each step's
    decay gradient its own (ledger 21335)."""
    def draw(seed, scale):
        return ssd_draw(2674 + 4096 * seed, scale, heads=1)

    assert_drawn_contract(_rime_ssd, draw, 1.0, "the rime ssd scan", truth_fn=plain_ssd,
                          plain_fn=plain_ssd, taking=("primal", "vjp"), seeds=SIZED_SEEDS)


@pytest.mark.parametrize("taken", list(PRODUCT_ORDER_SETS))
def test_the_automatic_ssd_scan_holds_its_orders(taken):
    """Every order of Mamba-2's SSD in fp32 as its layer reaches it at an H100's facts (`mamba2.chunk_ssd`,
    the scan's selector choosing; its composites' decompositions off a GPU): its primal on the kernel the
    selector takes, every derivative on the binding's (`recurrence_chunk._per_product`, which trains the
    scan off Rime's linear rule until its launches give each step's decay gradient its own, ledger 21335),
    the skip added after, against the token recurrence."""
    def draw(seed, scale):
        return ssd_draw(2674 + 4096 * seed, scale, heads=1)

    assert_drawn_contract(_automatic_ssd, draw, 1.0, "the automatic ssd scan", truth_fn=plain_ssd,
                          plain_fn=plain_ssd, taking=PRODUCT_ORDER_SETS[taken], seeds=SIZED_SEEDS)


def _automatic_ssd(*operands):
    """`mamba2.chunk_ssd` on the scan's selector's route at an H100's facts, unjitted as the Rime delta rule's
    arms are (`_rime_delta_arms`): a derivative traces it through its Python, its launches selected within
    the target it assumes."""
    with generation.assumed("sm90" if INTERPRETED else None):
        return chunk_ssd(*operands, chunk_size=64)


def _rime_ssd(x, dt, A, B, C, D, state=None):
    """`mamba2.chunk_ssd` on Rime's linear rule at its kernel boundary (`ssd_support.rime_rated_scan`), the
    native path whose training the scan's selector refuses until its launches give each step's decay
    gradient its own (ledger 21335); unjitted as the Rime delta rule's arms are (`_rime_delta_arms`): a
    derivative traces it through its Python, its launches lowered for the target it assumes."""
    held = None if state is None else jnp.swapaxes(state, -1, -2)
    with generation.assumed("sm90" if INTERPRETED else None):
        out, final = rime_rated_scan(x, dt, A, B, C, D, held)
    return out, jnp.swapaxes(final, -1, -2)


def test_the_tpu_ssd_scan_holds_its_orders():
    """Mamba2's chunked scan on a TPU's Pallas kernel (`ssd._chunk_scan`, a custom VJP, interpreted off a
    TPU), its operands the inputs scaled by their steps, each head's gates and each step's decay `A dt`: its
    primal and reverse derivative finite wherever float64 is a normal float32 and the recurrence a token at a
    time is (`ssd_support.stepwise_scan`), at inputs, gates and states whose products near float32's least
    normal. Its other orders are its route's, the products' wrapper the other kernels' contracts hold
    (`_per_product`, row 2655), which a CPU cannot reach: its selector takes the kernel on a TPU alone, and
    under an assumed one it lowers the kernel itself (`ssd._interpreting`). Two rows, which a mesh's data axis
    splits as the rated scan launches the kernel (`ssd.ssd_specs`)."""
    def draw(seed, scale):
        # The kernel's operands: the inputs scaled by their steps, each group's gates a head's, `A dt`.
        (x, steps, decay, b, c, _, state), direction, cotangent = ssd_draw(2677 + 4096 * seed, scale, rows=2)
        heads = tuple(jnp.repeat(t, 2, axis=2) for t in (b, c))
        primals = (x * steps[..., None], *heads, steps * decay, state)
        along = (direction[0], *(jnp.repeat(t, 2, axis=2) for t in direction[3:5]), direction[1],
                 direction[6])
        return primals, along, cotangent

    def tpu(x, b, c, a, state):
        # Launched per shard as the rated scan launches it: a kernel takes no axis the partitioner holds.
        def local(x, b, c, a, state, documents):
            return ssd._chunk_scan(x, b, c, a, state, documents, 64, "tpu")

        return manual_map(local, *ssd.ssd_specs(x.shape))(x, b, c, a, state, None)

    assert_drawn_contract(tpu, draw, 1.0, "the TPU ssd scan", truth_fn=stepwise_scan,
                          plain_fn=stepwise_scan, without=REVERSE_ONLY, seeds=SIZED_SEEDS)


@jax.jit
def plain_ssd(x, dt, a, b, c, skip, state):
    """Mamba2's state space recurrence a token at a time: `h_t = exp(dt_t a) h_{t-1} + dt_t x_t b_t`,
    `y_t = h_t c_t + skip x_t` (`ssd_support.stepwise_scan` of the inputs scaled by their steps), `x`
    `[B, S, H, P]`, `dt` `[B, S, H]`, `a` and `skip` `[H]`, `b` and `c` `[B, S, G, N]` each serving
    `H // G` heads, `state` `[B, H, P, N]`. Returns `y` and the final state."""
    group = x.shape[2] // b.shape[2]
    b, c = (jnp.repeat(t, group, axis=2) for t in (b, c))
    y, final = stepwise_scan(dt[..., None] * x, b, c, dt * a, state)
    return y + skip[:, None] * x, final


TAKEN_SETS = tuple(name for name, held in ORDER_SETS.items() if set(held) - {*INTERPRETED_REMAT})
"""The order sets (`ORDER_SETS`) a lane's kernels take: an interpreted kernel's none of the remat sets."""


@pytest.mark.parametrize("taken", TAKEN_SETS)
@pytest.mark.parametrize("tokens", [1, 3])
def test_the_decode_step_holds_every_order(tokens, taken):
    """A 128-channel decode step with a skip, and a staged call's three in one launch (`recurrence.steps`),
    against as many tokens of the recurrence, an order set a case (`TAKEN_SETS`): every order in one case
    took up to 296 s for a step and 270 to 280 s for a staged call's three (row 20282)."""
    hooks = recurrence.Hooks(decay="scalar", skip=True)

    def draw(seed, scale):
        (query, key, value, g, beta, state), direction, cotangent = delta_rule_draw(
            2669, seed, scale, key_heads=1, value_heads=2, width=128, length=tokens, per_key=False)
        flat = jnp.concatenate([part.ravel() for part in cotangent])
        skip, along = _skip_draw(2669, seed, 2672)
        return (query, key, value, g, beta, state, skip), (*direction, along), flat

    def stepped(query, key, value, g, beta, state, skip):
        if tokens > 1:
            out, _, states = recurrence.steps(hooks, recurrence.Step(
                state, query, key, value, log_decay=g, beta=beta, skip=skip))
            return out, states[-1]
        out, _, updated = recurrence.step(hooks, recurrence.Step(
            state, query[:, 0], key[:, 0], value[:, 0], log_decay=g[:, 0], beta=beta[:, 0], skip=skip))
        return out, updated

    def plain(query, key, value, g, beta, state, skip):
        rule = functools.partial(delta_rule_support.rule_math, scale=1.0)
        out, final = delta_rule_support.recurrence(query, key, value, g, beta, state, rule=rule)
        return out + skip[:, None] * value, final

    oracle = flattened(plain)
    label = "the decode step normal" if tokens == 1 else "a staged call's decode steps normal"
    assert_drawn_contract(flattened(stepped), draw, SCALES["normal"], label, truth_fn=oracle, plain_fn=oracle,
                          taking=ORDER_SETS[taken], seeds=SIZED_SEEDS)


@pytest.mark.mesh(devices=2)
def test_a_skips_gradient_over_rows_an_explicit_axis_splits_is_placed_as_its_skip():
    """`recurrence.skip_added`'s pullback with its values' rows split over an Explicit axis of two and its
    skip `D` replicated: `D`'s gradient (a bias's sum over the split rows, `_skip_backward`) placed as `D` is
    and the values' as they are, each as the unsplit pullback's."""
    # Small integers, every product and sum exact: the split's partial sums equal the whole's sum.
    rng = np.random.default_rng(16511)
    value, cotangent = (jnp.asarray(rng.integers(-4, 5, (4, 8, 2, 16)), jnp.float32) for _ in range(2))
    skip = jnp.asarray([3.0, -2.0], jnp.float32)

    @jax.jit
    def pulled(skip, value, cotangent):
        def added(skip, value):
            return recurrence.skip_added(jnp.zeros_like(value), skip, value, jnp.float32)

        return jax.vjp(added, skip, value)[1](cotangent)

    whole = pulled(skip, value, cotangent)
    rows = jax.sharding.PartitionSpec("data")
    mesh = jax.make_mesh((2,), ("data",), axis_types=(jax.sharding.AxisType.Explicit,),
                         devices=jax.devices()[:2])
    with jax.set_mesh(mesh):
        placed = jax.device_put(skip, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()))
        values, cotangents = (jax.sharding.reshard(x, rows) for x in (value, cotangent))
        split = pulled(placed, values, cotangents)
        assert jax.typeof(split[0]).sharding.spec == jax.typeof(placed).sharding.spec
        assert jax.typeof(split[1]).sharding.spec == jax.typeof(values).sharding.spec
    for found, expected in zip(split, whole, strict=True):
        np.testing.assert_array_equal(np.asarray(found), np.asarray(expected))


def test_deltaformers_corrected_values_hold_every_order():
    """`deltaformer._corrected`, DeltaFormer's corrected values a step of 16 tokens at a time, its pullback a
    reverse walk over the final values (its realization's), every other order its steps' own: every order
    finite wherever float64 is a normal float32 and the dense triangular solve's is, over two steps and a
    document starting inside the second."""
    from jax.scipy.linalg import solve_triangular

    from dew.nn.kernels import deltaformer

    shape, scale = (1, 32, 2, 8), 8 ** -0.5
    q, k, v, d_q, d_k, d_v, cotangent = normal_draw(1450, *[shape] * 7)
    gates, d_gates = normal_draw(1451, shape[:3], shape[:3])
    gates = jax.nn.sigmoid(gates)
    first = jnp.where(jnp.arange(32) >= 20, 20, 0)[None].astype(jnp.int32)

    def corrected(q, k, v, gates):
        return deltaformer._corrected(q, k, v, gates, first, chunk=16, scale=scale)

    def plain(q, k, v, gates):
        tokens = jnp.arange(32)
        strict = (tokens[None, :] < tokens[:, None]) & (tokens[None, :] >= first[0][:, None])
        weights = deltaformer.masked_softmax(jnp.einsum('bthd,bshd->bhts', q, k) * scale, strict[None, None])
        system = jnp.eye(32, dtype=q.dtype) + jnp.moveaxis(gates, 2, 1)[..., None] * weights
        return jnp.moveaxis(solve_triangular(system, jnp.moveaxis(v, 2, 1), lower=True, unit_diagonal=True),
                            1, 2)

    assert_contract(corrected, (q, k, v, gates), (d_q, d_k, d_v, d_gates), cotangent,
                    "DeltaFormer's corrected values", truth_fn=plain, plain_fn=plain)
