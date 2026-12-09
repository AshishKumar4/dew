"""Float-range and nested-derivative contracts of the recurrences' seams: the chunked delta rule, its ports
and template, the decode step, the SSD port and the TPU scan, the short convolution, and the chunk forms
`dew.algebra.scan` derives (ledger 2641; the harness is tests/contract_support.py)."""


import functools
import itertools

import delta_rule_support
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from contract_support import (
    EDGES,
    FORWARD_ORDERS,
    INTERPRETED_REMAT,
    LEAST,
    ORDER_SETS,
    REVERSE_ONLY,
    assert_contract,
    assert_drawn_contract,
    normal_draw,
    order_set,
)
from generation_support import interprets
from map_judge import marked_seeds, sharded
from ssd_support import stepwise_scan

from dew.algebra import SATURATION, scan
from dew.nn.kernels import (
    diagonal,
    generation,
    preconditioned,
    recurrence,
    recurrence_chunk,
    recurrence_inner,
    rwkv4,
    short_conv,
    ssd,
)
from dew.nn.kernels.templates.recurrence import turned
from dew.nn.linear import causal_conv1d
from dew.nn.mixers.mamba2 import chunk_ssd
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
    and cotangent, the template's, the turned call's turns and primals (row 8449)."""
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
        cuts = [0, *begun[begun > 0].tolist(), query.shape[1]]
        pieces = [precedent_chunked(*(x[:, a:b] for x in (query, key, value, g, beta)), chunk_size=chunk_size)
                  for a, b in itertools.pairwise(cuts) if b > a]
        return jnp.concatenate(pieces, axis=1)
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
    outputs = []
    for index in range(chunks):
        scores = jnp.where(strict, 0.0, (q[:, :, index] @ jnp.swapaxes(k[:, :, index], -1, -2))
                           * weights[:, :, index])
        corrected = v[:, :, index] - written[:, :, index] @ memory
        read = (q[:, :, index] * jnp.exp(decay[:, :, index, :, None])) @ memory
        outputs.append(read + scores @ corrected)
        last = decay[:, :, index, -1]
        memory = memory * jnp.exp(last)[..., None, None] + jnp.swapaxes(
            k[:, :, index] * jnp.exp(last[..., None] - decay[:, :, index])[..., None], -1, -2) @ corrected
    out = jnp.stack(outputs, axis=2).reshape(batch, heads, chunks * chunk_size, -1)[:, :, :length]
    return jnp.moveaxis(out, 1, 2)


SIZED_SEEDS = 8
"""The draws each normal-edge drawn contract here declares for its orders' check 1 on the training mesh
(`contract_support._on_a_mesh`), the count `seeds_for` sized for every one of its orders under a
qualification (DEW_CHECK1_QUALIFY, the delta rule ports' two heads), one
sequence's second jvps of the chunked delta rule twice it, the wkv4 scan's by order set (`WKV4_SEEDS`):
undeclared, each run sized them again, the pilot draws and their confirming block two thirds of the draws
its interpreted kernels evaluated."""


CHECK1_SHARDS = {
    "test_the_selective_scan_holds_its_orders_over_normal_draws[first-orders]": {"seeds": 8, "per_task": 8},
    "test_the_selective_scan_holds_its_orders_over_normal_draws[jvp-of-grad]": {"seeds": 8, "per_task": 8},
    "test_the_selective_scan_holds_its_orders_over_normal_draws[second-jvp]": {"seeds": 8, "per_task": 8},
    "test_the_selective_scan_holds_its_orders_over_normal_draws[grad-of-grad]": {"seeds": 8, "per_task": 8},
    "test_the_selective_scan_holds_its_orders_over_normal_draws[jvp-of-grad-remat]":
        {"seeds": 8, "per_task": 8},
    "test_the_selective_scan_holds_its_orders_over_normal_draws[second-jvp-remat]":
        {"seeds": 8, "per_task": 8},
    "test_the_selective_scan_holds_its_orders_over_normal_draws[jvp-of-grad-nested-jit]":
        {"seeds": 8, "per_task": 8},
    "test_the_selective_scan_holds_its_orders_over_normal_draws[jvp-of-grad-scanned]":
        {"seeds": 8, "per_task": 8},
    "test_the_delta_rule_ports_hold_their_orders_over_normal_draws[fla_gdn-first-orders]":
        {"seeds": 8, "per_task": 8},
    "test_the_delta_rule_ports_hold_their_orders_over_normal_draws[fla_gdn-jvp-of-grad]":
        {"seeds": 8, "per_task": 8},
    "test_the_delta_rule_ports_hold_their_orders_over_normal_draws[fla_gdn-second-jvp]":
        {"seeds": 8, "per_task": 8},
    "test_the_delta_rule_ports_hold_their_orders_over_normal_draws[fla_gdn-grad-of-grad]":
        {"seeds": 8, "per_task": 8},
    "test_the_delta_rule_ports_hold_their_orders_over_normal_draws[fla_gdn-jvp-of-grad-remat]":
        {"seeds": 8, "per_task": 8},
    "test_the_delta_rule_ports_hold_their_orders_over_normal_draws[fla_gdn-second-jvp-remat]":
        {"seeds": 8, "per_task": 8},
    "test_the_delta_rule_ports_hold_their_orders_over_normal_draws[fla_gdn-jvp-of-grad-nested-jit]":
        {"seeds": 8, "per_task": 8},
    "test_the_delta_rule_ports_hold_their_orders_over_normal_draws[fla_gdn-jvp-of-grad-scanned]":
        {"seeds": 8, "per_task": 8},
    "test_the_delta_rule_ports_hold_their_orders_over_normal_draws[fla_kda-first-orders]":
        {"seeds": 8, "per_task": 8},
    "test_the_delta_rule_ports_hold_their_orders_over_normal_draws[fla_kda-jvp-of-grad]":
        {"seeds": 8, "per_task": 8},
    "test_the_delta_rule_ports_hold_their_orders_over_normal_draws[fla_kda-second-jvp]":
        {"seeds": 8, "per_task": 8},
    "test_the_delta_rule_ports_hold_their_orders_over_normal_draws[fla_kda-grad-of-grad]":
        {"seeds": 8, "per_task": 8},
    "test_the_delta_rule_ports_hold_their_orders_over_normal_draws[fla_kda-jvp-of-grad-remat]":
        {"seeds": 8, "per_task": 8},
    "test_the_delta_rule_ports_hold_their_orders_over_normal_draws[fla_kda-second-jvp-remat]":
        {"seeds": 8, "per_task": 8},
    "test_the_delta_rule_ports_hold_their_orders_over_normal_draws[fla_kda-jvp-of-grad-nested-jit]":
        {"seeds": 8, "per_task": 8},
    "test_the_delta_rule_ports_hold_their_orders_over_normal_draws[fla_kda-jvp-of-grad-scanned]":
        {"seeds": 8, "per_task": 8},
    "test_the_chunked_delta_rule_holds_every_order_over_normal_draws[one-sequence-first-orders]":
        {"seeds": 8, "per_task": 8},
    "test_the_chunked_delta_rule_holds_every_order_over_normal_draws[one-sequence-jvp-of-grad]":
        {"seeds": 8, "per_task": 8},
    "test_the_chunked_delta_rule_holds_every_order_over_normal_draws[one-sequence-second-jvp]":
        {"seeds": 16, "per_task": 16},
    "test_the_chunked_delta_rule_holds_every_order_over_normal_draws[one-sequence-grad-of-grad]":
        {"seeds": 8, "per_task": 8},
    "test_the_chunked_delta_rule_holds_every_order_over_normal_draws[one-sequence-jvp-of-grad-remat]":
        {"seeds": 8, "per_task": 8},
    "test_the_chunked_delta_rule_holds_every_order_over_normal_draws[one-sequence-second-jvp-remat]":
        {"seeds": 16, "per_task": 16},
    "test_the_chunked_delta_rule_holds_every_order_over_normal_draws[one-sequence-jvp-of-grad-nested-jit]":
        {"seeds": 8, "per_task": 8},
    "test_the_chunked_delta_rule_holds_every_order_over_normal_draws[one-sequence-jvp-of-grad-scanned]":
        {"seeds": 8, "per_task": 8},
    "test_the_chunked_delta_rule_holds_every_order_over_normal_draws[packed-first-orders]":
        {"seeds": 8, "per_task": 8},
    "test_the_chunked_delta_rule_holds_every_order_over_normal_draws[packed-jvp-of-grad]":
        {"seeds": 8, "per_task": 8},
    "test_the_chunked_delta_rule_holds_every_order_over_normal_draws[packed-second-jvp]":
        {"seeds": 8, "per_task": 8},
    "test_the_chunked_delta_rule_holds_every_order_over_normal_draws[packed-grad-of-grad]":
        {"seeds": 8, "per_task": 8},
    "test_the_chunked_delta_rule_holds_every_order_over_normal_draws[packed-jvp-of-grad-remat]":
        {"seeds": 8, "per_task": 8},
    "test_the_chunked_delta_rule_holds_every_order_over_normal_draws[packed-second-jvp-remat]":
        {"seeds": 8, "per_task": 8},
    "test_the_chunked_delta_rule_holds_every_order_over_normal_draws[packed-jvp-of-grad-nested-jit]":
        {"seeds": 8, "per_task": 8},
    "test_the_chunked_delta_rule_holds_every_order_over_normal_draws[packed-jvp-of-grad-scanned]":
        {"seeds": 8, "per_task": 8},
}
"""The selective scan's normal-draw sites, an order set each (`ORDER_SETS`), by node id, a literal the CI plan
reads as it reads a mark's (tools/armada/ci.py): a map task compiles a set's programs once for its draws (an
interpreted second order's compile outweighs all eight draws, and the five sets in two tasks ran past a
task's budget), the eight in one task; and the template rule's normal-draw sites, an order
set each (`TEMPLATE_ORDER_SETS`), sized each run in one cell past a task's budget (row 12405), four draws a
task; and the derived delta rule's, a form and an order set each (`derived_delta_cases`): Kimi's second
orders, its per-key derivatives' scaled pairs compiled once a map task, past a task's budget a case over
their draws in one (row 13309), two draws a task; the gated delta rule's and Kimi's first orders, every draw
in one; and the delta rule ports' and the chunked delta rule's, a form and an order set each, every draw in
one map task (cold, a file task compiling one form's sets after another ran past its deadline)."""


def normal_order_cases(test: str, sets: dict, forms: dict | None = None) -> list:
    """`sets`' order sets (`ORDER_SETS`, `TEMPLATE_ORDER_SETS`) as `test`'s normal-draw parameters, each
    marked from `CHECK1_SHARDS`; over `forms` where given, each a form's id and the test's first argument,
    a site a form and an order set."""
    cases = [(taken, taken.replace(",", "").replace(" ", "-")) for taken in sets]
    formed = [((), "")] if forms is None else [((value,), f"{form}-") for form, value in forms.items()]
    return [pytest.param(*given, taken, id=f"{prefix}{ident}",
                         marks=pytest.mark.check1_shards(**CHECK1_SHARDS[f"{test}[{prefix}{ident}]"]))
            for given, prefix in formed for taken, ident in cases]


def _chunked_delta_seeds(packed: bool, taken: str) -> int:
    """The draws a chunked delta rule cell declares: one sequence's second jvps 16, every other set 8
    (`SIZED_SEEDS`)."""
    return 2 * SIZED_SEEDS if not packed and taken.startswith("second jvp") else SIZED_SEEDS


@pytest.mark.parametrize("taken", list(ORDER_SETS))
@pytest.mark.parametrize(("packed", "edge"), list(itertools.product(
    (False, True), [edge for edge in DELTA_RULE_EDGES if edge != "normal"])),
                         ids=lambda value: {False: "one sequence", True: "packed"}.get(value, value))
def test_the_chunked_delta_rule_holds_every_order(packed, edge, taken):
    """`assert_chunked_delta_contract` at an edge of float32's range."""
    assert_chunked_delta_contract(packed, edge, taken, _chunked_delta_seeds(packed, taken))


@pytest.mark.parametrize(("packed", "taken"), normal_order_cases(
    "test_the_chunked_delta_rule_holds_every_order_over_normal_draws", ORDER_SETS,
    {"one-sequence": False, "packed": True}))
def test_the_chunked_delta_rule_holds_every_order_over_normal_draws(packed, taken, request):
    """`assert_chunked_delta_contract` in the normal domain, check 1 over its declared draws: a site of its
    own, an order set a map task, apart from the file's tasks (cold, the packed order sets compiled one after
    another in one of them ran past a task's deadline)."""
    assert_chunked_delta_contract(packed, "normal", taken, marked_seeds(request))


def assert_chunked_delta_contract(packed: bool, edge: str, taken: str, seeds: int) -> None:
    """`recurrence_chunk.xla_mainloop` (the recurrence template's plain-JAX mainloop, the portable route, its
    derivatives the derived forms' rules, `dew.algebra.scan`): every order runs, its boolean document starts a
    residual with no tangent space, and each is finite wherever float64 is a normal float32 and JAX's own
    derivatives of the token recurrence are (`recurrent_delta_rule`, an independent formula of the same
    rule, in float64 the truth too: the chunk's own float64 run excused its float32 NaNs wherever it was NaN
    itself), near float32's largest of fla's own chunked form (`precedent_chunked`), at queries, keys and
    values whose products near float32's ends, the decays and gates as drawn (`DELTA_RULE_EDGES`). A pair
    the chunk weighs zero once multiplied its overflowed tangent by zero, the queries' second derivative NaN
    from 2^48 (ledger 2470).

    Packed documents sharing chunks hold the same orders, including forward over reverse through the replay's
    gradient. Reverse over reverse at 2^63 retains the accepted overflow-only difference (ledger
    2470)."""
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
    marked = jax.random.bernoulli(jax.random.split(jax.random.key(1861), 8)[5], 0.1, (rows, length))
    starts = marked if packed else None

    def rule(query, key, value, g, beta):
        return recurrence_chunk.xla_mainloop(recurrence_chunk.Tiles(16), query, key, value, g[..., 0], beta,
                                             None, starts, scale=width ** -0.5, delta=True,
                                             dtype=jnp.float32)[0]

    def recurrence(query, key, value, g, beta):
        return recurrence_chunk.recurrent_delta_rule(query, key, value, g, beta, starts=starts)[0]

    return (jax.jit(rule), jax.jit(recurrence),
            jax.jit(functools.partial(precedent_chunked, chunk_size=16, starts=starts)))


def plain_delta_rule(query, key, value, g, beta, state, scale):
    """The gated delta rule a token at a time (`delta_rule_support.recurrence` over `rule_math`, the
    oracle its kernels' tests share), the query scaled by `scale`: the output `[B, S, Hv, Dv]` and the final
    memory `[B, Hv, Dk, Dv]`, key heads serving `Hv // Hk` value heads each."""
    return delta_rule_support.recurrence(query, key, value, g, beta, state,
                                         rule=functools.partial(delta_rule_support.rule_math, scale=scale))


def delta_rule_draw(salt: int, seed: int, scale: float, *, key_heads: int, value_heads: int, width: int,
                    length: int, per_key: bool, unit_keys: bool = False, fixture: int | None = None):
    """A delta rule's operands `(query, key, value, g, beta, state)`, their direction and the outputs'
    cotangents, a cell's draws 0 to 2 at `seed` (`draw_stream`, its `salt`; seed zero's from `fixture` where
    another cell's fixture is its own): queries, values and memory at `scale`, keys at it or of unit norm, a
    log decay in (-inf, 0) a head or a key dimension, write gates in (0, 1)."""
    def stream(at):
        return draw_stream(salt, seed, at, fixture=None if fixture is None else fixture + at)

    query, key, value, decay, gate, state = normal_draw(
        stream(0), (1, length, key_heads, width), (1, length, key_heads, width),
        (1, length, value_heads, width), (1, length, value_heads, *((width,) if per_key else ())),
        (1, length, value_heads),
        (1, value_heads, width, width))
    key = key / jnp.linalg.norm(key, axis=-1, keepdims=True) if unit_keys else key * scale
    primals = (query * scale, key, value * scale, -jax.nn.softplus(decay), jax.nn.sigmoid(gate),
               state * scale)
    drawn = normal_draw(stream(1), *(x.shape for x in primals))
    direction = tuple(along * (scale if at in (0, 2, 5) or (at == 1 and not unit_keys) else 1.0)
                      for at, along in enumerate(drawn))
    cotangent = normal_draw(stream(2), value.shape, state.shape)
    return primals, direction, cotangent


@pytest.mark.mesh
@pytest.mark.parametrize("edge", sorted(EDGES))
def test_a_split_convs_bias_holds_its_orders(edge):
    """A conv over a sequence split four ways (`linear.sequence_conv` under `over_sequence`), its replicated
    bias read through `_shards_summed` (a custom VJP whose backward adds the shards' partial sums in one
    rounding), on packed rows: the primal and every reverse order finite wherever float64's are normal
    float32s and the unsplit conv's are, at activations and biases scaled to the edge. Forward mode does
    not run (`FORWARD_ORDERS`, a custom VJP's)."""
    from sequence_split_support import SPLIT_ROWS

    from dew.nn.linear import Heads, held_conv1d, over_sequence, sequence_conv
    from dew.training import MeshSpec

    valid, segments = (jnp.asarray(np.broadcast_to(field, (2, 32))) for field in SPLIT_ROWS["packed"])
    mixed, direction, cotangent = normal_draw(2169, (2, 32, 8), (2, 32, 8), (2, 32, 8), scale=EDGES[edge])
    taps, bias = normal_draw(2170, (8, 4), (8,))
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
                        f"a split conv's bias {edge}", truth_fn=whole, plain_fn=whole, without=FORWARD_ORDERS)


TEMPLATE_ORDER_SETS = {"primal and jvp": ("primal", "jvp"), "vjp": ("vjp",),
                       **{name: held for name, held in ORDER_SETS.items() if name != "first orders"}}
"""The template rule's order sets: `ORDER_SETS`' with its first orders two cases, the primal and its forward
derivative, and its reverse one, whose interpreted launches compile apart: together at normal draws they
exceed a task's budget (row 9776)."""


@pytest.mark.parametrize("taken", list(TEMPLATE_ORDER_SETS))
def test_the_template_rule_holds_its_orders(taken):
    """`assert_template_contract` near float32's least normal over an order set (`TEMPLATE_ORDER_SETS`)."""
    assert_template_contract("near the least normal", taken)


def assert_template_contract(edge: str, taken: str, seeds: int | None = None) -> None:
    """The recurrence template's chunked rule (`template.mosaic_rule`, a custom VJP over the
    mainloop's launches, interpreted off a GPU) as every caller reaches it: the delta rule's op with the
    template named, whose products' wrapper takes every order through the portable math (`_per_product`, row
    2655), a 16-bit call with its chunk inverse's declared bound (keys of unit norm, write gates at most one:
    its domain), from a zero memory: each order of `taken`'s set finite wherever float64 is a normal float32
    and the delta rule a token at a time is (`plain_delta_rule`), at `edge`'s queries and values (`EDGES`)."""
    def draw(seed, scale):
        (query, key, value, g, beta, _), direction, _ = delta_rule_draw(
            2664, seed, scale, key_heads=1, value_heads=1, width=64, length=64, per_key=False,
            unit_keys=True)
        primals = (query.astype(jnp.bfloat16), key.astype(jnp.bfloat16), value.astype(jnp.bfloat16), g,
                   beta.astype(jnp.bfloat16))
        direction = tuple(along.astype(operand.dtype)
                          for along, operand in zip(direction, primals, strict=False))
        return primals, direction, normal_draw(draw_stream(2664, seed, 3, fixture=2665), value.shape)[0]

    rule, recurrent = _template_arms()
    assert_drawn_contract(rule, draw, EDGES[edge], f"the template rule {edge}",
                          truth_fn=recurrent, plain_fn=recurrent,
                          taking=order_set(taken, INTERPRETED_REMAT, TEMPLATE_ORDER_SETS),
                          without=INTERPRETED_REMAT, seeds=seeds)


EDGES_BEYOND = [edge for edge in EDGES if edge != "normal"]
"""The edges whose cells measure no draws (`contract_support.assert_drawn_contract`): the normal domain's,
which check 1 measures, are cells of their own, their declared seeds sharded across CI's map tasks
(`check1_shards`): sized each run, a normal case exceeds a task's budget (rows 8414, 8488, 8525, 8552,
8553, 8558); each of their sites sizes 8 (DEW_CHECK1_QUALIFY)."""


@pytest.mark.parametrize("taken", list(ORDER_SETS))
@pytest.mark.parametrize("edge", EDGES_BEYOND)
def test_the_selective_scan_holds_its_orders(edge, taken):
    """`assert_selective_contract` at an edge of float32's range."""
    assert_selective_contract(edge, order_set(taken, INTERPRETED_REMAT))


@pytest.mark.parametrize("taken", normal_order_cases(
    "test_the_selective_scan_holds_its_orders_over_normal_draws", ORDER_SETS))
def test_the_selective_scan_holds_its_orders_over_normal_draws(taken, request):
    """`assert_selective_contract` in the normal domain over an order set (`ORDER_SETS`), check 1 over its
    declared draws (`CHECK1_SHARDS`); the remat orders, which an interpreted kernel takes none of
    (`INTERPRETED_REMAT`, `order_set`: their sets skip there), beside the nested one."""
    assert_selective_contract("normal", order_set(taken, INTERPRETED_REMAT), seeds=marked_seeds(request))


def assert_selective_contract(edge: str, taken: tuple[str, ...], seeds: int | None = None) -> None:
    """Mamba's selective scan on the recurrence template (`selective.selective_scan`, a custom VJP over its
    forward and backward launches, interpreted off a GPU) as every caller reaches it: the scan's route with
    the template named (`recurrence_chunk.selective_scan`), whose products' wrapper takes every order through
    the portable scan (`_per_product`, row 2655), fp32 over one block of 128 channels and 16 states from no
    state: each order of `taken` finite wherever float64 is a normal float32 and the portable scan is
    (`dew.nn.mixers.mamba.selective_scan`, in float64 the truth), at inputs and skips scaled to the edge."""
    def draw(seed, scale):
        x, dt, a, b, c, skip = normal_draw(2977 + 4096 * seed, (1, 64, 128), (1, 64, 128), (128, 16),
                                           (1, 64, 16), (1, 64, 16), (128,))
        primals = (x * scale, jax.nn.softplus(dt - 3.0), -jnp.exp(0.5 * a), b, c, skip)
        drawn = normal_draw(2978 + 4096 * seed, *(operand.shape for operand in primals))
        return primals, (drawn[0] * scale, *drawn[1:]), normal_draw(2979 + 4096 * seed, x.shape)[0]

    scanned, plain = _selective_arms()
    assert_drawn_contract(scanned, draw, EDGES[edge], f"the selective scan {edge}",
                          truth_fn=plain, plain_fn=plain,
                          taking=taken, without=INTERPRETED_REMAT, seeds=seeds)


@functools.cache
def _template_arms() -> tuple:
    """`assert_template_contract`'s arms, `(rule, recurrent)`, each jitted once a process, so the order
    programs `contract_support` makes once a function (`_mesh_program`) serve every edge and order set."""
    def rule(*operands):
        with generation.chosen(gated_delta_rule="mosaic_gpu"):
            return recurrence_chunk.chunk_gated_delta_rule(*operands, write_bound=1.0)[0]

    def recurrent(*operands):
        operands = tuple(x.astype(jnp.promote_types(x.dtype, jnp.float32)) for x in operands)
        return plain_delta_rule(*operands, jnp.zeros((1, 1, 64, 64), operands[0].dtype), 64 ** -0.5)[0]

    return jax.jit(rule), jax.jit(recurrent)


@functools.cache
def _selective_arms() -> tuple:
    """`assert_selective_contract`'s arms, `(scanned, plain)`, each jitted once a process, so the order
    programs `contract_support` makes once a function (`_mesh_program`) serve every edge and order set."""
    from dew.nn.mixers.mamba import selective_scan as portable

    def scanned(*operands):
        with generation.chosen(selective_scan="mosaic_gpu"):
            return recurrence_chunk.selective_scan(*operands, None, None, portable=portable)[0]

    def plain(*operands):
        return portable(*operands, None, None, chunk_size=32)[0]

    return jax.jit(scanned), jax.jit(plain)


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


@pytest.mark.parametrize("edge", EDGES)
def test_the_short_conv_holds_every_order(edge):
    """The short conv on its kernels (`short_conv.conv`, bound as a launch of XLA's conv by
    `derivatives.bind`; interpreted off a GPU) as a layer reaches them (`linear.causal_conv1d`, the
    kernels named, on an interpreted H100), with its bias and silu: every order finite wherever float64 is a
    normal float32 and the causal depthwise conv as its definition sums it is, at inputs and taps whose
    products near float32's ends. Two rows, which a mesh's data axis splits as the layer launches the kernels
    per shard of its rows (`linear._per_row_shard`)."""
    def draw(seed, scale):
        # A warpgroup's channels, the kernels' block (`templates.recurrence.conv.fits`).
        x, taps, bias = normal_draw(2677 + 4096 * seed, (2, 12, 128), (128, 4), (128,))
        primals = (x * scale, taps, bias * scale)
        drawn = normal_draw(2678 + 4096 * seed, x.shape, taps.shape, bias.shape)
        direction = tuple(along * (scale if at != 1 else 1.0) for at, along in enumerate(drawn))
        return primals, direction, normal_draw(2679 + 4096 * seed, x.shape)[0]

    assert_drawn_contract(_short_conv_kernel, draw, EDGES[edge], f"the short conv {edge}",
                          truth_fn=_short_conv_plain, plain_fn=_short_conv_plain, without=INTERPRETED_REMAT,
                          seeds=SIZED_SEEDS)


def _short_conv_kernel(x, taps, bias):
    """The short conv on its kernels, interpreted off a GPU at an H100's facts (`generation.assumed`'s
    `interpreted`): a module function, so the order programs `contract_support` makes once a function
    (`_mesh_program`) serve every edge."""
    with (generation.assumed("sm90" if INTERPRETED else None, interpreted=INTERPRETED),
          generation.chosen(short_conv="mosaic_gpu")):
        return causal_conv1d(x, taps, activation=True, bias=bias)


def _short_conv_plain(x, taps, bias):
    """The causal depthwise conv as its definition sums it, with its bias and silu (`_short_conv_kernel`'s
    plain arm and truth)."""
    width = taps.shape[1]
    padded = jnp.pad(x, ((0, 0), (width - 1, 0), (0, 0)))
    summed = sum(padded[:, tap:tap + x.shape[1]] * taps[:, tap] for tap in range(width)) + bias
    return jax.nn.silu(summed)


@pytest.mark.parametrize("taken", list(ORDER_SETS))
@pytest.mark.parametrize("edge", EDGES)
def test_the_diagonal_scan_holds_its_orders(edge, taken):
    """The diagonal scan on the template's kernels (`templates.recurrence.diagonal`, a custom VJP over its
    launches, interpreted off a GPU) as every caller reaches it (`kernels.diagonal.diagonal_scan` with the
    kernels named, whose products' wrapper takes every order through the portable math, `_per_product`),
    over two spans of 64 tokens at an interpreted H100's facts from a state: each token's output and the
    final state finite at every order of the set `taken` (`ORDER_SETS`) wherever float64 is a normal
    float32 and the recurrence a token at a time is, at writes and states scaled to the edge, the log forget
    gates HGRN's. A case an order set: every order in one, each compiled interpreted, exceeds a task's budget
    at the normal edge (row 12779)."""
    def draw(seed, scale):
        x, g, state = normal_draw(1453 + 4096 * seed, (2, 70, 128), (2, 70, 128), (2, 128))
        primals = (x * scale, -jax.nn.softplus(-(g + 2.0)), state * scale)
        drawn = normal_draw(1454 + 4096 * seed, x.shape, g.shape, state.shape)
        direction = (drawn[0] * scale, drawn[1], drawn[2] * scale)
        return primals, direction, normal_draw(1455 + 4096 * seed, (2, 71, 128))[0]

    assert_drawn_contract(_diagonal_kernel, draw, EDGES[edge], f"the diagonal scan {edge}",
                          truth_fn=_diagonal_plain, plain_fn=_diagonal_plain,
                          taking=order_set(taken, INTERPRETED_REMAT), without=INTERPRETED_REMAT,
                          seeds=SIZED_SEEDS)


def _diagonal_joined(out, final):
    """The diagonal scan's outputs and final state as one array, its last token the state."""
    return jnp.concatenate([out, final[:, None].astype(out.dtype)], axis=1)


def _diagonal_kernel(x, g, state):
    """The diagonal scan on the template's kernels, a module function so the order programs
    `contract_support` makes once a function (`_mesh_program`) serve every edge and order set."""
    with (generation.assumed("sm90" if INTERPRETED else None, interpreted=INTERPRETED),
          generation.chosen(diagonal_scan="mosaic_gpu")):
        return _diagonal_joined(*diagonal.diagonal_scan(x, g, state))


def _diagonal_plain(x, g, state):
    """The diagonal recurrence a token at a time (`_diagonal_kernel`'s plain arm and truth)."""
    def step(h, token):
        h = jnp.exp(token[1]) * h + token[0]
        return h, h

    final, out = jax.lax.scan(step, state, (jnp.moveaxis(x, 1, 0), jnp.moveaxis(g, 1, 0)))
    return _diagonal_joined(jnp.moveaxis(out, 0, 1), final)


@pytest.mark.parametrize("edge", EDGES_BEYOND)
def test_the_wkv4_scan_holds_its_orders(edge):
    """`assert_wkv4_contract` at an edge of float32's range, every order at once."""
    assert_wkv4_contract(edge)


WKV4_SEEDS = {"jvp of grad": 256, "jvp of grad, nested jit": 256, "jvp of grad, scanned": 256}
"""The wkv4 scan's normal-draw sites' declared draws by order set where they are not `SIZED_SEEDS`: each
jvp of its gradient on the mesh sized 256 under a qualification, every other order 8. One cell of every order
sized each run exceeds a task's budget, its three jvps of the gradient each doubling to 256 with a confirming
block."""


@pytest.mark.parametrize("taken", list(ORDER_SETS))
def test_the_wkv4_scan_holds_its_orders_over_normal_draws(taken):
    """`assert_wkv4_contract` in the normal domain over an order set (`ORDER_SETS`), check 1 over its
    declared draws (`WKV4_SEEDS`, else `SIZED_SEEDS`); the remat orders, which an interpreted kernel takes
    none of (`INTERPRETED_REMAT`), beside the nested one."""
    assert_wkv4_contract("normal", order_set(taken, INTERPRETED_REMAT), WKV4_SEEDS.get(taken, SIZED_SEEDS))


def assert_wkv4_contract(edge: str, taking: tuple[str, ...] | None = None, seeds: int | None = None) -> None:
    """RWKV4's WKV on the template's channel walk (`templates.recurrence.wkv4`, a custom VJP over its
    launches, interpreted off a GPU) as every caller reaches it (`kernels.rwkv4.wkv4` with the kernels named,
    whose products' wrapper takes every order through the portable scan, `_per_product`), over one span of
    nine tokens from a carry (the spans' joins held by check 1, tests/test_wkv4.py; over two spans its four
    interpreted launches ran past the suite's limit): each token's output and the final carry finite
    at every order wherever float64 is a normal float32 and fla's recurrence a token at a time is
    (`rwkv4.recurrent_wkv4`), at values and numerators scaled to the edge, the keys a few units apart."""
    def draw(seed, scale):
        decay, bonus, key, value, numerator, beta, top = normal_draw(
            1455 + 4096 * seed, (128,), (128,), (2, 9, 128), (2, 9, 128), (2, 128), (2, 128), (2, 128))
        state = jnp.stack([numerator * scale, jnp.exp(beta), top], axis=1)
        primals = (decay, bonus, 2.0 * key, value * scale, state)
        drawn = normal_draw(1456 + 4096 * seed, *(operand.shape for operand in primals))
        direction = (*drawn[:3], drawn[3] * scale, drawn[4])
        return primals, direction, normal_draw(1457 + 4096 * seed, (2, 12, 128))[0]

    assert_drawn_contract(_wkv4_kernel, draw, EDGES[edge], f"the wkv4 scan {edge}", truth_fn=_wkv4_plain,
                          plain_fn=_wkv4_plain, taking=taking, without=INTERPRETED_REMAT, seeds=seeds)


def _wkv4_joined(out, final):
    """The wkv4 scan's outputs and final carry as one array, the carry its last tokens."""
    return jnp.concatenate([out, final.astype(out.dtype)], axis=1)


def _wkv4_kernel(*operands):
    """RWKV4's WKV on the template's channel walk, interpreted off a GPU at an H100's facts: a module
    function, so the order programs `contract_support` makes once a function (`_mesh_program`) serve every
    edge and order set."""
    with (generation.assumed("sm90" if INTERPRETED else None, interpreted=INTERPRETED),
          generation.chosen(wkv4="mosaic_gpu")):
        return _wkv4_joined(*rwkv4.wkv4(*operands))


def _wkv4_plain(*operands):
    """fla's recurrence a token at a time (`_wkv4_kernel`'s plain arm and truth)."""
    return _wkv4_joined(*rwkv4.recurrent_wkv4(*operands))


def _gated(h, q, k, v, g, beta):
    """The delta rule decayed per key, each key's old value corrected toward the new one: `g` a scalar (the
    gated delta rule) or a vector of the keys' own (Kimi's delta attention)."""
    del q
    decayed = jnp.exp(g)[..., None] * h if g.ndim else jnp.exp(g) * h
    return decayed + beta * jnp.outer(k, v - k @ decayed)


def _read(h, q, k, v, g, beta):
    del k, v, g, beta
    return q @ h


DERIVED_DELTA_UNITS = tuple((per_key, taken) for per_key in (False, True) for taken in ORDER_SETS)
"""The derived delta rule's contract cells near float32's least normal, a form (the gated delta rule's, then
Kimi's) and an order set each: the units of `test_the_derived_delta_rule_chunks_hold_their_orders`."""


@pytest.mark.shards(units=16, per_task=2)
def test_the_derived_delta_rule_chunks_hold_their_orders():
    """`assert_derived_delta_contract` near float32's least normal, a form and an order set a unit
    (`DERIVED_DELTA_UNITS`), two units a map task (`map_judge.sharded`): cold, its derivations stored none,
    a file task compiling a form's order sets one after another ran past its deadline. Run whole, every unit
    in turn."""
    assert len(DERIVED_DELTA_UNITS) == 16, "the shards mark counts each unit"

    def held(start: int, stop: int) -> int:
        for per_key, taken in DERIVED_DELTA_UNITS[start:stop]:
            assert_derived_delta_contract(per_key, "near the least normal", taken)
        return stop - start

    sharded("the derived delta rule's chunks", held, len(DERIVED_DELTA_UNITS))


def assert_derived_delta_contract(per_key: bool, edge: str, taken: str, seeds: int | None = None) -> None:
    """`dew.algebra.scan`'s chunk forms of the delta rule, its decay a scalar (the gated delta rule) or each
    key's own (Kimi's delta attention), walked over three chunks from a zero state through their custom
    derivatives (the decays' range sums, `_decays_of`; the solve's inverse, `_lowered`): every order of
    `taken` (`ORDER_SETS`), forward mode among them, finite wherever float64 is a normal float32 and the
    token-by-token scan's are, at `edge`: unit queries, keys and values (check 1 over `seeds` draws) or ones
    whose products near float32's least normal."""
    tokens, _, keys_, values = DERIVED_DELTA_GEOMETRY
    def draw(seed, scale):
        draws = jax.random.split(seeded_key(3311 + per_key + 4096 * seed), 7)
        q, k, v = (jax.random.normal(d, (tokens, n)) * scale
                   for d, n in zip(draws[:3], (keys_, keys_, values), strict=True))
        g = -jax.nn.softplus(jax.random.normal(draws[3], (tokens, keys_) if per_key else (tokens,)))
        beta = jax.nn.sigmoid(jax.random.normal(draws[4], (tokens,)))
        primals = (q, k, v, g, beta)
        tangents = tangent_keys(draws[5], len(primals), seed)
        direction = tuple(jax.random.normal(along, x.shape)
                          for along, x in zip(tangents, primals, strict=True))
        return primals, direction, jax.random.normal(draws[6], (tokens, values))
    derived, scanned = _derived_delta_arms(per_key)
    assert_drawn_contract(derived, draw, EDGES[edge], f"the derived delta rule {edge}",
                          truth_fn=scanned, plain_fn=scanned, taking=ORDER_SETS[taken], seeds=seeds)


DERIVED_DELTA_GEOMETRY = (24, 8, 4, 6)
"""The derived delta rule's contract cells' tokens, chunk, keys and values."""


@functools.cache
def _derived_delta_arms(per_key: bool) -> tuple:
    """`assert_derived_delta_contract`'s arms, `(derived, scanned)`: its chunk forms derived and each arm
    jitted once a process for its decay's form, so the order programs `contract_support` makes once a
    function (`_mesh_program`) serve every edge and order set."""
    tokens, chunk, keys_, values = DERIVED_DELTA_GEOMETRY
    axes = {"q": ("time", "key"), "k": ("time", "key"), "v": ("time", "value"),
            "g": ("time", "key") if per_key else ("time",), "beta": ("time",)}
    forms = scan.derive_scan(scan.Scan(_gated, _read, axes, walked="time",
                                       state=((keys_, values), jnp.float32)), saturation=SATURATION)

    def derived(q, k, v, g, beta):
        values_ = {"q": q, "k": k, "v": v, "g": g, "beta": beta}
        state, outputs = forms.init({}), []
        for index in range(tokens // chunk):
            part = {name: value[index * chunk:(index + 1) * chunk] for name, value in values_.items()}
            prepared = forms.prepare(part)
            outputs.append(forms.mapped(prepared, state))
            state = forms.step(state, prepared)[0]
        return jnp.concatenate(outputs)

    def tokenwise(q, k, v, g, beta):
        def one(h, token):
            h = _gated(h, *token)
            return h, _read(h, *token)
        return jax.lax.scan(one, jnp.zeros((keys_, values), q.dtype), (q, k, v, g, beta))[1]

    return jax.jit(derived), jax.jit(tokenwise)


DERIVED_ADJOINT_UNITS = tuple((edge, taken) for taken in ORDER_SETS for edge in EDGES)
"""The derived chunk adjoint's contract cells, an order set (`ORDER_SETS`, every order among them) and an edge
(`EDGES`) each, a set's three edges in turn: the units of
`test_the_derived_delta_rules_chunk_adjoint_holds_its_orders`."""


@pytest.mark.shards(units=24, per_task=3)
def test_the_derived_delta_rules_chunk_adjoint_holds_its_orders():
    """`assert_derived_adjoint_contract` at each order set and edge (`DERIVED_ADJOINT_UNITS`), a set's three
    edges a map task (`map_judge.sharded`), its programs compiled once for them (`_derived_adjoint_arms`):
    cold, every order's in one task, each program a second order of its three chunks' walks, took past a
    task's deadline. Run whole, every unit in turn."""
    assert len(DERIVED_ADJOINT_UNITS) == 24, "the shards mark counts each unit"

    def held(start: int, stop: int) -> int:
        for edge, taken in DERIVED_ADJOINT_UNITS[start:stop]:
            assert_derived_adjoint_contract(edge, taken)
        return stop - start

    sharded("the derived delta rule's chunk adjoint", held, len(DERIVED_ADJOINT_UNITS))


def assert_derived_adjoint_contract(edge: str, taken: str) -> None:
    """`dew.algebra.scan`'s chunk adjoint (`backward`, its token update replayed per chunk) walked back over
    three chunks of the gated delta rule: the queries' gradient, and each order of `taken`'s set of it,
    forward mode among them, finite wherever float64 is a normal float32 and the token-by-token scan's
    gradient is, at `edge`."""
    tokens, _, keys_, values = DERIVED_ADJOINT_GEOMETRY
    draws = jax.random.split(jax.random.key(3312), 6)
    scale = EDGES[edge]
    q, k, v = (jax.random.normal(d, (tokens, n)) * scale for d, n in zip(draws[:3], (keys_, keys_, values),
                                                                         strict=True))
    g = -jax.nn.softplus(jax.random.normal(draws[3], (tokens,)))
    beta = jax.nn.sigmoid(jax.random.normal(draws[4], (tokens,)))
    gradient, tokenwise = _derived_adjoint_arms()
    primals = (q, k, v, g, beta)
    direction = tuple(jax.random.normal(draws[5], x.shape) for x in primals)
    cotangent = jax.random.normal(draws[0], (tokens, keys_))
    assert_contract(gradient, primals, direction, cotangent, f"the derived delta-rule adjoint {edge}",
                    truth_fn=tokenwise, plain_fn=tokenwise, taking=ORDER_SETS[taken])


DERIVED_ADJOINT_GEOMETRY = (24, 8, 4, 6)
"""The derived chunk adjoint's contract cells' tokens, chunk, keys and values."""


@functools.cache
def _derived_adjoint_arms() -> tuple:
    """`test_the_derived_delta_rules_chunk_adjoint_holds_its_orders`' arms, `(gradient, tokenwise)`: the
    queries' gradient through the chunk adjoint and through the token scan, at one output cotangent, made once
    a process, so the order programs `contract_support` makes once a function (`_mesh_program`) serve every
    edge."""
    tokens, chunk, keys_, values = DERIVED_ADJOINT_GEOMETRY
    d_out = jax.random.normal(jax.random.split(jax.random.key(3312), 6)[5], (tokens, values))
    axes = {"q": ("time", "key"), "k": ("time", "key"), "v": ("time", "value"), "g": ("time",),
            "beta": ("time",)}
    forms = scan.derive_scan(scan.Scan(_gated, _read, axes, walked="time",
                                       state=((keys_, values), jnp.float32)), saturation=SATURATION)

    def gradient(q, k, v, g, beta):
        values_ = {"q": q, "k": k, "v": v, "g": g, "beta": beta}
        parts = [{name: value[index * chunk:(index + 1) * chunk] for name, value in values_.items()}
                 for index in range(tokens // chunk)]
        states = [forms.init({})]
        for part in parts:
            states.append(forms.step(states[-1], forms.prepare(part))[0])
        d_state, d_queries = jnp.zeros((keys_, values)), []
        for index in reversed(range(len(parts))):
            d_state, d_chunk = forms.backward(parts[index], states[index], d_state,
                                              d_out[index * chunk:(index + 1) * chunk])
            d_queries.append(d_chunk["q"])
        return jnp.concatenate(d_queries[::-1])

    def tokenwise(q, k, v, g, beta):
        def one(h, token):
            h = _gated(h, *token)
            return h, _read(h, *token)

        def loss(q):
            outputs = jax.lax.scan(one, jnp.zeros((keys_, values), q.dtype), (q, k, v, g, beta))[1]
            return jnp.sum(outputs * d_out)
        return jax.grad(loss)(q)

    return gradient, tokenwise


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
    out, held = _framed_scores(*(scan.rotated(x, cos, sin) for x in (query, key)), value, TURNED_STARTS)
    return out, scan.rotated(held, cos[:, -1, :, None], -sin[:, -1, :, None], axis=-2)


@pytest.mark.parametrize("taken", list(ORDER_SETS))
@pytest.mark.parametrize("edge", EDGES)
def test_a_turned_template_call_holds_every_order(edge, taken):
    """A turned call on the template (`templates.recurrence.turned.call`: its keys and queries in their
    documents' frames, its turns' gradient in the crossing form) over a plain launch of the template's
    arithmetic (`_framed_scores`), its keys, queries and values at `edge` and its turns of up to 3 radians:
    every order finite where the plain formula's is (`_turned_plainly`, its float64 the truth; row 7419),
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
    assert_drawn_contract(rule, draw, EDGES[edge], f"a turned template call {edge}",
                          truth_fn=plainly, plain_fn=plainly, taking=ORDER_SETS[taken], seeds=SIZED_SEEDS)


@functools.cache
def _turned_arms() -> tuple:
    """`test_a_turned_template_call_holds_every_order`'s arms, `(rule, plainly)`, each jitted once a
    process, so the order programs `contract_support` makes once a function (`_mesh_program`) serve every
    edge and order set."""
    ones, decays = jnp.ones((1, 40, 1), jnp.float32), jnp.full((1, 40, 1), -0.05, jnp.float32)

    def launch(context, query, key, value, g, beta, state, skip, entry, turning):
        del context, g, beta, state, skip, entry, turning
        return _framed_scores(query, key, value, TURNED_STARTS)

    def rule(query, key, value, turn):
        return turned.call(launch, query, key, value, decays, ones, None, None, turn, TURNED_STARTS,
                           scale=1.0, group=1)

    return jax.jit(rule), jax.jit(_turned_plainly)


@pytest.mark.parametrize("edge", EDGES)
def test_the_squash_holds_every_order(edge):
    """ATK's squash `r / (1 + |r|)` (`preconditioned._squash`, its tangent `dr / (1 + |r|)^2` divided twice,
    its primal itself): every order finite wherever float64 is a normal float32 and wherever the plain
    quotient is, at values near float32's ends, where it saturates and `1 + |r|` rounds to `|r|`."""
    primals = normal_draw(1458, (64,), scale=EDGES[edge])
    direction = normal_draw(1459, (64,), scale=EDGES[edge])
    (cotangent,) = normal_draw(1460, (64,))

    def plain(r):
        return r / (1.0 + jnp.abs(r))

    assert_contract(preconditioned._squash, primals, direction, cotangent, f"ATK's squash {edge}",
                    plain_fn=plain)


def _squash_emitted(primals: jax.Array, along: jax.Array) -> tuple[jax.Array, jax.Array]:
    """ATK's squash's emitted tangent at `primals` along `along` and that form's transpose of `along`, as its
    binding dispatches it (`tangents.tangent`, its generated form at the operands' width, under the
    numerics in force)."""
    from dew.algebra import tangents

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


@pytest.mark.parametrize("seam", ("prefix", "momentum walk", "scaled ratio", "layer norm"))
@pytest.mark.parametrize("edge", EDGES)
def test_a_mini_batched_memorys_prefixes_and_norm_hold_every_order(seam, edge):
    """`recurrence_inner`'s scaled double-float prefix (`_prefix_added`), lower-triangular momentum walk
    (`_lower_tri_walk` via `momentum_walk`) and scaled LayerNorm quotient (`_scaled_ratio` directly and via
    `layer_normed`): every derivative order finite wherever float64 is a normal float32 and the plain formula
    is (row 14200)."""
    scale = EDGES[edge]
    if seam == "prefix":
        entering, steps = normal_draw(14200, (2, 3), (2, 4, 3), scale=scale)
        p_dirs = normal_draw(14201, (2, 3), (2, 4, 3), scale=scale)
        (p_ct,) = normal_draw(14202, (2, 4, 3))

        def plain_prefix(held, delta):
            return jnp.expand_dims(held, 1) + jnp.cumsum(delta, axis=1)

        assert_contract(functools.partial(recurrence_inner._prefix_added, 1), (entering, steps), p_dirs, p_ct,
                        f"mini-batched prefix {edge}", truth_fn=plain_prefix, plain_fn=plain_prefix)
        return
    if seam == "momentum walk":
        mu, a = normal_draw(14203, (2, 4), (2, 4))
        update, momentum, weights = normal_draw(14204, (2, 4, 3), (2, 3), (2, 3), scale=scale)
        d_mu, d_a = normal_draw(14205, (2, 4), (2, 4))
        d_update, d_momentum, d_weights = normal_draw(14206, (2, 4, 3), (2, 3), (2, 3), scale=scale)
        w_ct = normal_draw(14207, (2, 4, 3), (2, 4, 3))
        real = jnp.asarray([[True, True, False, True], [True, False, True, True]])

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
            f"mini-batched momentum walk {edge}", truth_fn=plain_walk, plain_fn=plain_walk)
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
            f"mini-batched scaled ratio {edge}", truth_fn=plain_ratio, plain_fn=plain_ratio)
        return
    x_in, b_in = normal_draw(14213, (2, 3, 4), (3, 4), scale=scale)
    dx_in, db_in = normal_draw(14214, (2, 3, 4), (3, 4), scale=scale)

    def plain_norm(x, w, b):
        c = x - jnp.mean(x, axis=-1, keepdims=True)
        return (c / jnp.sqrt(jnp.mean(c * c, axis=-1, keepdims=True) + 1.0)) * w + b

    assert_contract(lambda x, w, b: recurrence_inner.layer_normed(x, w, b, 1.0),
                    (x_in, weight, b_in), (dx_in, d_weight, db_in), r_ct,
                    f"mini-batched layer norm {edge}", truth_fn=plain_norm, plain_fn=plain_norm)


@pytest.mark.parametrize("edge", EDGES)
def test_a_run_updating_in_its_backward_moves_as_its_step_would(edge):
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

    assert_drawn_contract(run, draw, EDGES[edge], f"a run updating in its backward {edge}",
                          without=REVERSE_ONLY, seeds=SIZED_SEEDS)


@pytest.mark.parametrize("edge", sorted(EDGES))
def test_scaled_exp_holds_every_order(edge):
    """`scan.scaled_exp`, a value decayed by `exp` of an exponent at most 0 through split factors, its
    derivatives declared (`_scaled_exp_tangent`): every order finite wherever float64 is a normal float32 and
    the plain `value * exp(exponent)` is, at values scaled to the edge and decays from 0 to past fp32's
    least normal."""
    value, direction, cotangent = normal_draw(1707, (6,), (6,), (6,), scale=EDGES[edge])
    exponent = -jnp.asarray([0.0, 0.5, 3.0, 40.0, 90.0, 150.0], jnp.float32)
    (rate,) = normal_draw(1708, (6,))
    assert_contract(scan.scaled_exp, (value, exponent), (direction, rate), cotangent, f"scaled exp {edge}",
                    plain_fn=lambda value, exponent: value * jnp.exp(exponent))


@pytest.mark.parametrize("edge", sorted(EDGES))
def test_a_decayed_sum_of_products_holds_every_order(edge):
    """`scan._decayed_terms`, a sum of products times `exp` of an exponent at most 0, each product with the
    decay a scaled value's and the terms summed as such, landed once (`_times_decayed`'s derivatives,
    `scaled_exp`'s second ones, every one another such sum): every order finite wherever float64 is a
    normal float32 and the plain `(a * b + c) * exp(exponent)` is, at operands scaled to the edge and
    decays from 0 to past fp32's least normal."""
    left, right, third, cotangent, along_left, along_right, along_third = normal_draw(
        1709, *[(6,)] * 7, scale=EDGES[edge])
    exponent = -jnp.asarray([0.0, 0.5, 3.0, 40.0, 90.0, 150.0], jnp.float32)
    (rate,) = normal_draw(1710, (6,))
    assert_contract(functools.partial(scan._decayed_terms, ((0, 1), (2,))), (exponent, left, right, third),
                    (rate, along_left, along_right, along_third), cotangent,
                    f"a decayed sum of products {edge}",
                    plain_fn=lambda exponent, a, b, c: (a * b + c) * jnp.exp(exponent))


@pytest.mark.parametrize("edge", sorted(EDGES))
def test_a_decayed_value_times_factors_holds_every_order(edge):
    """`scan._times_decayed`, a value decayed by `exp` of an exponent at most 0 and then times two factors in
    turn (`scaled_exp`'s exponent derivative's form), its derivatives declared (each the form again, the
    decay applied before two directions meet): every order finite wherever float64 is a normal float32 and
    the plain `value * exp(exponent) * a * b` is, at values and factors scaled to the edge and decays from 0
    to past fp32's least normal."""
    value, left, right, cotangent, along, along_left, along_right = normal_draw(
        1709, *[(6,)] * 7, scale=EDGES[edge])
    exponent = -jnp.asarray([0.0, 0.5, 3.0, 40.0, 90.0, 150.0], jnp.float32)
    (rate,) = normal_draw(1710, (6,))
    assert_contract(scan._times_decayed, (exponent, value, left, right),
                    (rate, along, along_left, along_right), cotangent,
                    f"a decayed value times factors {edge}",
                    plain_fn=lambda exponent, value, a, b: value * jnp.exp(exponent) * a * b)


@pytest.mark.parametrize("edge", sorted(EDGES))
def test_a_guarded_product_holds_every_order(edge):
    """`log_linear._product`, a product of two operands summed in fp32, its derivatives' terms each a zero
    factor annihilates (`_product_value`'s guarded form), declared (each order a product again): every order
    finite wherever float64 is a normal float32 and the plain product's is, at operands scaled to the edge,
    the truth an unrestricted einsum's in float64."""
    from dew.nn.kernels import log_linear

    a, b, seeded, along_a, along_b = normal_draw(1466, (2, 3, 4), (2, 5, 4), (2, 3, 5), (2, 3, 4), (2, 5, 4),
                                                 scale=EDGES[edge])

    def product(a, b):
        return log_linear._product('btk,bpk->btp', log_linear.PLAIN, None, a, b)

    def einsum(a, b):
        return jnp.einsum('btk,bpk->btp', a, b)

    assert_contract(product, (a, b), (along_a, along_b), seeded, f"a guarded product {edge}", plain_fn=einsum,
                    truth_fn=einsum)


@pytest.mark.parametrize("edge", sorted(EDGES))
def test_a_convs_bias_holds_every_order(edge):
    """A conv's bias spread over its rows and tokens (`short_conv.conv_bias`: reverse mode one compensated
    sum, row 1710): every order runs, finite wherever float64 is a normal float32 and the plain broadcast
    is."""
    conv_bias = short_conv.conv_bias
    def draw(seed, scale):
        return (normal_draw(1710 + 4096 * seed, (8,), scale=scale),
                normal_draw(1711 + 4096 * seed, (8,), scale=scale),
                normal_draw(1712 + 4096 * seed, (2, 5, 8))[0])

    assert_drawn_contract(lambda bias: conv_bias(bias, (2, 5)), draw, EDGES[edge], f"a conv's bias {edge}",
                          plain_fn=lambda bias: jnp.broadcast_to(bias, (2, 5, 8)), seeds=SIZED_SEEDS)


@pytest.mark.parametrize("taken", list(ORDER_SETS))
@pytest.mark.parametrize("per_key", [False, True], ids=["fla_gdn", "fla_kda"])
def test_the_delta_rule_ports_hold_their_orders(per_key, taken):
    """`assert_delta_rule_port_contract` near float32's least normal."""
    assert_delta_rule_port_contract(per_key, "near the least normal", taken, SIZED_SEEDS)


@pytest.mark.parametrize(("per_key", "taken"), normal_order_cases(
    "test_the_delta_rule_ports_hold_their_orders_over_normal_draws", ORDER_SETS,
    {"fla_gdn": False, "fla_kda": True}))
def test_the_delta_rule_ports_hold_their_orders_over_normal_draws(per_key, taken, request):
    """`assert_delta_rule_port_contract` in the normal domain, check 1 over its declared draws: a site of its
    own, an order set a map task, apart from the file's tasks (cold, a form's order sets compiled one after
    another in one of them ran past a task's deadline)."""
    assert_delta_rule_port_contract(per_key, "normal", taken, marked_seeds(request))


def assert_delta_rule_port_contract(per_key: bool, edge: str, taken: str, seeds: int) -> None:
    """fla's chunked gated delta rule and Kimi delta attention on the ported kernels
    (`fla_gdn.chunk_gated_delta_rule`, `fla_kda.chunk_kda`, custom VJPs over Triton kernels, interpreted off a
    GPU) as every caller reaches them: the delta rule's op with the port named
    (`recurrence_chunk.chunk_gated_delta_rule`), whose products' wrapper takes every order through the
    portable math (`_per_product`, row 2655), from a zero memory: each order of `taken`'s set finite
    wherever float64 is a normal float32 and the delta rule a token at a time is (`plain_delta_rule`, in
    float64 the truth), at `edge`: unit queries, keys and values (check 1 over `seeds` draws) or ones whose
    products near float32's least normal. Two heads: at one, the vjp's check 1 on the mesh resolved its pooled
    ratio only at 512 seeds (the gated delta rule's) or not within them (Kimi's)."""
    def draw(seed, scale):
        (query, key, value, g, beta, _), direction, _ = delta_rule_draw(
            2661 + per_key, seed, scale, key_heads=2, value_heads=2, width=64, length=64, per_key=per_key)
        cotangent = normal_draw(draw_stream(2661 + per_key, seed, 3, fixture=2663), value.shape)[0]
        return (query, key, value, g, beta), direction[:5], cotangent

    ported, recurrent = _delta_rule_port_arms()
    assert_drawn_contract(ported, draw, EDGES[edge], f"the {'kda' if per_key else 'gdn'} port {edge}",
                          truth_fn=recurrent, plain_fn=recurrent, taking=ORDER_SETS[taken], seeds=seeds)


@functools.cache
def _delta_rule_port_arms() -> tuple:
    """`test_the_delta_rule_ports_hold_their_orders`' arms, `(ported, recurrent)`, from a zero memory of two
    heads 64 wide, each jitted once a process, so the order programs `contract_support` makes once a
    function (`_mesh_program`) serve every edge and order set, the per-key ports' shapes their own traces."""
    memory = jnp.zeros((1, 2, 64, 64), jnp.float32)

    def ported(*operands):
        with generation.chosen(gated_delta_rule="fla"):
            return recurrence_chunk.chunk_gated_delta_rule(*operands, memory)[0]

    def recurrent(*operands):
        return plain_delta_rule(*operands, memory.astype(operands[0].dtype), 64 ** -0.5)[0]

    return jax.jit(ported), jax.jit(recurrent)


@pytest.mark.parametrize("edge", EDGES_BEYOND)
def test_the_chunked_op_holds_every_order(edge):
    """`assert_chunked_op_contract` at an edge of float32's range."""
    assert_chunked_op_contract(edge, SIZED_SEEDS)


@pytest.mark.check1_shards(seeds=8, per_task=8)
def test_the_chunked_op_holds_every_order_over_normal_draws(request):
    """`assert_chunked_op_contract` in the normal domain, check 1 over its declared draws (`SIZED_SEEDS`): a
    site of its own, apart from the file's tasks (cold, its edges compiled one after another in one ran
    past a task's deadline)."""
    assert_chunked_op_contract("normal", marked_seeds(request))


def assert_chunked_op_contract(edge: str, seeds: int) -> None:
    """The chunked op (`recurrence_chunk.chunk`: its kernel a product, `_per_product`, differentiated
    through the portable math, and the skip `D v`, `recurrence.skipped`, each through
    `generation.linear_tangent`), the gated delta rule with a decay a head, its queries scaled, and the skip,
    from a zero memory: every order of its output finite wherever float64 is a normal float32 and the rule a
    token at a time with its skip is (`plain_delta_rule`, in float64 the truth), at queries, keys and values
    whose products near float32's ends; near float32's largest wherever fla's own chunked form with the skip
    is (`precedent_chunked`, as the portable rule's edge: ledger 2470)."""
    def draw(seed, scale):
        # Its own streams past seed zero (2680), its fixture the template cell's (2664).
        (query, key, value, g, beta, _), direction, _ = delta_rule_draw(
            2680, seed, scale, key_heads=2, value_heads=2, width=8, length=12, per_key=False, fixture=2664)
        (skip,) = normal_draw(draw_stream(2680, seed, 3, fixture=2667), (2,))
        (skip_direction,) = normal_draw(draw_stream(2680, seed, 4, fixture=2668), (2,))
        return ((query, key, value, g, beta, skip), (*direction[:5], skip_direction),
                normal_draw(draw_stream(2680, seed, 5, fixture=2669), value.shape)[0])
    plain = _chunked_op_precedent if edge == "near the largest" else _chunked_op_recurrent
    assert_drawn_contract(_chunked_op, draw, EDGES[edge], f"the chunked op {edge}",
                          truth_fn=_chunked_op_recurrent, plain_fn=plain, seeds=seeds)


CHUNKED_OP_HOOKS = recurrence.Hooks(decay="scalar", skip=True, scale=8 ** -0.5)
"""The chunked op's contract cells' rule: the gated delta rule with a decay a head, its queries scaled, and
the skip."""


def _chunked_op(query, key, value, g, beta, skip):
    """The chunked op (`recurrence_chunk.chunk`) of `CHUNKED_OP_HOOKS` from a zero memory: a module function,
    so the order programs `contract_support` makes once a function (`_mesh_program`) serve every edge."""
    operands = recurrence_chunk.Chunk(query, key, value, log_decay=g, beta=beta, skip=skip)
    return recurrence_chunk.chunk(CHUNKED_OP_HOOKS, operands, chunk_size=4)[0]


def _chunked_op_recurrent(query, key, value, g, beta, skip):
    """The rule a token at a time with its skip (`plain_delta_rule`), `_chunked_op`'s truth."""
    out, _ = plain_delta_rule(query, key, value, g, beta, jnp.zeros((1, 2, 8, 8), query.dtype), 8 ** -0.5)
    return out + skip[:, None] * value


def _chunked_op_precedent(query, key, value, g, beta, skip):
    """fla's own chunked form with the skip (`precedent_chunked`), `_chunked_op`'s plain arm near float32's
    largest."""
    return precedent_chunked(query, key, value, g[..., None], beta, chunk_size=4) + skip[:, None] * value


@pytest.mark.parametrize("edge", EDGES_BEYOND)
def test_the_decode_step_holds_every_order(edge):
    """`assert_decode_contract` at an edge of float32's range."""
    assert_decode_contract(edge)


@pytest.mark.parametrize("taken", list(ORDER_SETS))
@pytest.mark.parametrize("edge", [edge for edge in EDGES if edge != "near the largest"])
def test_the_ssd_port_holds_its_orders(edge, taken):
    """Mamba2's chunked scan on the port of mamba_ssm's kernels (`mamba_ssd.ssd_scan`, a custom VJP over
    Triton kernels, interpreted off a GPU) as every caller reaches it: Mamba-2's scan with the port named
    (`mamba2.chunk_ssd`), whose products' wrapper takes every order through the portable math
    (`_per_product`, row 2655): each order of `taken`'s set finite wherever float64 is a normal float32 and
    the recurrence a token at a time is (`plain_ssd`), at inputs, gates and states whose products near
    float32's least normal. One head of one chunk: the orders' route is the call's whatever its heads, and
    two interpreted each cell's ported kernels twice (262 recorded s over the 16 cells)."""
    def draw(seed, scale):
        return ssd_draw(2674 + 4096 * seed, scale, heads=1)

    ported, plain = _ssd_port_arms()
    assert_drawn_contract(ported, draw, EDGES[edge], f"the ssd port {edge}", truth_fn=plain, plain_fn=plain,
                          taking=ORDER_SETS[taken], seeds=SIZED_SEEDS)


@functools.cache
def _ssd_port_arms() -> tuple:
    """`test_the_ssd_port_holds_its_orders`' arms, `(ported, plain)`, each jitted once a process, so the order
    programs `contract_support` makes once a function (`_mesh_program`) serve every edge and order set."""
    def ported(*operands):
        with generation.chosen(ssd="pallas"):
            return chunk_ssd(*operands, chunk_size=64)

    return jax.jit(ported), jax.jit(plain_ssd)


@pytest.mark.parametrize("edge", [edge for edge in EDGES if edge != "near the largest"])
def test_the_tpu_ssd_scan_holds_its_orders(edge):
    """Mamba2's chunked scan on a TPU's Pallas kernel (`ssd._chunk_scan`, a custom VJP, interpreted off a
    TPU), its operands the inputs scaled by their steps, each head's gates and each step's decay `A dt`: its
    primal and reverse derivative finite wherever float64 is a normal float32 and the recurrence a token at a
    time is (`ssd_support.stepwise_scan`), at inputs, gates and states whose products near float32's least
    normal. Its other orders are its route's, the products' wrapper the other kernels' contracts hold
    (`_per_product`, row 2655), which a CPU cannot reach: its selector takes the kernel on a TPU alone, and
    under an assumed one it lowers the kernel itself (`ssd._interpreting`). Two rows, which a mesh's data axis
    splits as the rated scan launches the kernel (`recurrence_chunk.ssd_specs`)."""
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

        return manual_map(local, *recurrence_chunk.ssd_specs(x.shape))(x, b, c, a, state, None)

    assert_drawn_contract(tpu, draw, EDGES[edge], f"the TPU ssd scan {edge}", truth_fn=stepwise_scan,
                          plain_fn=stepwise_scan, without=REVERSE_ONLY, seeds=SIZED_SEEDS)


def plain_ssd(x, dt, a, b, c, skip, state):
    """Mamba2's state space recurrence a token at a time: `h_t = exp(dt_t a) h_{t-1} + dt_t x_t b_t`,
    `y_t = h_t c_t + skip x_t` (`ssd_support.stepwise_scan` of the inputs scaled by their steps), `x`
    `[B, S, H, P]`, `dt` `[B, S, H]`, `a` and `skip` `[H]`, `b` and `c` `[B, S, G, N]` each serving
    `H // G` heads, `state` `[B, H, P, N]`. Returns `y` and the final state."""
    group = x.shape[2] // b.shape[2]
    b, c = (jnp.repeat(t, group, axis=2) for t in (b, c))
    y, final = stepwise_scan(dt[..., None] * x, b, c, dt * a, state)
    return y + skip[:, None] * x, final


def assert_decode_contract(edge: str, seeds: int | None = None) -> None:
    """A decode token in one launch (`recurrence.step`, the launch differentiated through its reference by
    `generation.linear_tangent`; interpreted off a GPU), the gated delta rule with a decay a head and the
    skip: every order of its output and updated memory finite wherever float64 is a normal float32 and the
    token's update as the rule states it is (`plain_delta_rule` over one token), at queries, keys, values
    and memory whose products near float32's ends, at a model's 128 keys and values a head (the launch's
    warpgroup takes a value column a thread)."""
    def draw(seed, scale):
        (query, key, value, g, beta, state), direction, cotangent = delta_rule_draw(
            2669, seed, scale, key_heads=1, value_heads=2, width=128, length=1, per_key=False)
        (skip,) = normal_draw(draw_stream(2669, seed, 3, fixture=2672), (2,))
        (skip_direction,) = normal_draw(draw_stream(2669, seed, 4, fixture=2673), (2,))
        flat = jnp.concatenate([cotangent[0][:, 0].ravel(), cotangent[1].ravel()])
        return (query, key, value, g, beta, state, skip), (*direction, skip_direction), flat
    hooks = recurrence.Hooks(decay="scalar", skip=True)

    def stepped(query, key, value, g, beta, state, skip):
        operands = recurrence.Step(state, query[:, 0], key[:, 0], value[:, 0], log_decay=g[:, 0],
                                   beta=beta[:, 0], skip=skip)
        out, _, updated = recurrence.step(hooks, operands)
        return out, updated

    def plain(query, key, value, g, beta, state, skip):
        out, final = plain_delta_rule(query, key, value, g, beta, state, 1.0)
        return out[:, 0] + skip[:, None] * value[:, 0], final

    assert_drawn_contract(flattened(stepped), draw, EDGES[edge], f"the decode step {edge}",
                          truth_fn=flattened(plain), plain_fn=flattened(plain), without=INTERPRETED_REMAT,
                          seeds=seeds)
