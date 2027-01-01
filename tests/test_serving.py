"""A served request draws what the same request draws alone.

A server keeps a resident cache and moves rows in and out of it. Each flow here (`serving_support.Flow`) is
one server and what comes to it, over a task whose draws hang on every state it reads: prompts in pieces,
prefixes read from pages, blocks verified beside prompts, rows that outgrow their pool, weights on a mesh. The
likelihoods are held to a full forward's by check 1, over each arithmetic a server's steps run.
"""

import contextlib
import dataclasses
import functools
import threading
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_arithmetic import float64_held
from flax import linen as nn
from map_judge import marked_seeds
from model_support import attending, decoder, initialized, moved, serving_task as task
from reference_error import as_given, assert_as_exact, assert_rows_near, dew_path
from serving_support import (
    BUDGETS,
    PROMPTS,
    VOCAB,
    Flow,
    Served,
    assert_drawn_alone,
    assert_flows,
    assert_same_draws,
    assert_same_generation,
    assert_served_as_exact,
    assert_served_through_its_cache_as_exact,
    clocked,
    drew,
    flow_task,
    hybrid_model,
    hybrid_task,
    kernels_of,
    narrowing,
    padded,
    paged_rows,
    parallel_hybrid_model,
    placed,
    served,
    stepped,
    submitted,
)
from sharded import assert_sharded

from dew.inference import TextGeneration
from dew.inference.banks import HeldBanks
from dew.inference.serving import DenseKV, PagedKV, Server
from dew.inference.serving_kernel import joined
from dew.mesh import BATCH_AXES
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_block import Mixture
from dew.nn.kv_cache import POOLED, KVCache, leaf_name
from dew.sampling import Sampling, Speculative
from dew.training import MeshSpec

PAGES = PagedKV(page_size=4, pages=40, prefix_cache=True)
"""Pages of four prompt tokens, shared."""
SHARED = (1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3)
"""Three pages of prompt."""
PREFIXED = ((((*SHARED, 4, 5, 6), 12),), (((*SHARED, 4, 5, 7, 8), 9), ((*SHARED, 9), 12), (SHARED, 9)))
"""A prompt, then three that begin with its first three pages, one of them agreeing past them, one ending
there."""
APART = (((*SHARED, 4), 12), ((5, 6), 9), ((7, 8, 9, 1, 2), 12), ((*SHARED, 5, 6, 7), 9), ((3,), 12))
"""Five requests of unlike lengths and budgets, more than the slots. Every budget here is one that a lone call
rounds up to sixteen, so what each request draws alone compiles one program (`padded`)."""
ASKED = tuple(((*SHARED, *question), 5) for question in (
    (4, 5, 6, 7, 8), (5, 6, 7, 8, 9, 1), (6, 7, 8, 9, 1, 2), (7, 8, 9, 1, 2)))
"""Four questions past one system prompt's three pages, a page and more each, no two of which begin alike."""
SHORT = tuple((tuple(map(int, prompt)), budget)
              for prompt, budget in zip(PROMPTS, (9, 12, 9, 12, 9), strict=True))
OUTGROWING = tuple((prompt, 12) for prompt, _ in SHORT)
"""Five requests whose rows seat in a pool of eight pages of four and draw past it."""
LAUNCHED = ((tuple(1 + at * 5 % 11 for at in range(40)), 2),
            *((prompt, budget) for (prompt, _), budget in zip(SHORT[1:], (3, 2, 3, 2), strict=True)))
"""Requests of a few tokens each, for a flow that runs each launch's meaning, and one whose prompt fills more
than a tile of the launch's queries (`kv_cache.PieceTiles`)."""



def laned(*asked: tuple[int, int]) -> tuple:
    """Prompts of so many tokens and their budgets, each the first tokens of the longest, whose every lane
    (`StepSizes.lane`) holds pairs of tokens no other does."""
    return tuple((tuple(1 + (at ** 3 // 5 + at) % 11 for at in range(length)), budget)
                 for length, budget in asked)


LANES = laned((100, 3), (70, 4), (3, 5), (66, 2), (120, 3))
UNLIKE = laned((120, 5), (9, 3), (13, 2))
"""Prompts of a lane or two."""
CROSSING = laned((110, 5), (78, 5), (14, 6), (66, 5))
"""Prompts of a lane or two, three of which draw past the page they end in."""
IN_LANES = {"admission": None, "capacity": 128}
"""A server that chooses what a step takes, so its prompts lie in lanes."""


def states(first: tuple[int, ...], *flips: tuple[int, ...]) -> tuple:
    """Rounds of one request each: `first`, then it with each of `flips`' places changed."""
    return tuple(((tuple(token + 5 if at in flip else token for at, token in enumerate(first)), 7),)
                 for flip in ((), *flips))


def unshared(pages: int, page_size: int = 4) -> PagedKV:
    """A pool of `pages` whose prompts share none."""
    return PagedKV(page_size=page_size, pages=pages, prefix_cache=False)


def held(pages: int, **tier) -> PagedKV:
    """A pool of `pages` of four, its prefixes' pages and recurrent states kept as `tier` says."""
    return PagedKV(page_size=4, pages=pages, prefix_cache=True, **tier)


NINE, TWELVE = (1, 2, 3, 4, 1, 2, 3, 4, 1), (1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4)
THIRTEEN = tuple(tuple(1 + (at * step + start) % 11 for at in range(13))
                 for start, step in ((0, 1), (3, 2), (7, 5)))
"""Three prompts of three pages and a token, no two of which begin alike."""
ONE_SLOT = {"slots": 1, "admission": 1}
SCANNED = {"layer_scan": "scanned"}
"""A flow's layers stacked, against each request's own draw, whose layers run apart (`drawn_alone`)."""
FLOWS = {
    # Speculative rows: prompts in pieces, prefixes read from pages, or both, as a whole prefill leaves its
    # drafter's keys and states.
    "pieces": Flow("depths", PREFIXED, {"chunk": 3}, idle=4, prepared=True),
    # Its last piece as wide as the others only where each is cut as a step runs it.
    "pieces, prepared for none": Flow("depths", ((((*SHARED, 9, 4), 12),),), {"cache": PAGES, "chunk": 2},
                                      idle=6),
    "pieces of a token": Flow("depths", (APART[:2],), {"chunk": 1, "cache": unshared(32)}, slots=2),
    "prefix": Flow("depths", PREFIXED, {"cache": PAGES}, hits=28, chosen=SCANNED),
    "prefix, pieces": Flow("depths", PREFIXED, {"cache": PAGES, "chunk": 2, "decode_steps": 2}, hits=28,
                           idle=7, prepared=True),
    "recurrent prefix": Flow("hybrid depths", PREFIXED, {"cache": PAGES, "chunk": 5}, hits=20, idle=3,
                             prepared=True),
    "loop prefix": Flow("loop", PREFIXED, {"cache": PAGES, "chunk": 5}, hits=32),
    "drafter prefix": Flow("drafter", PREFIXED, {"cache": PAGES, "chunk": 5}, hits=32),
    # A drafter's window ring beside paged layers: each row's own, admitted a few rows at a time, read by a
    # prefix's rows from the state its prompt left, and sent to the host and back.
    "ring drafter": Flow("ring drafter", PREFIXED, {"cache": PAGES, "chunk": 5}, admission=1, hits=24,
                         prepared=True),
    "drafters, a few rows at a time": Flow("drafter", (APART,), {"cache": DenseKV()}, admission=1),
    "ring drafter, dense": Flow("ring drafter", (APART,), {"cache": DenseKV()}, admission=1),
    "ring drafter, spilled": Flow("ring drafter", states(TWELVE, (1,), ()), {"cache": held(
        8, prefix_states=1, host_pages=6)}, hits=(0, 0, 8), **ONE_SLOT),
    "apart, ring drafter": Flow("ring drafter", PREFIXED, {"cache": PAGES}, apart=True, hits=24),
    # Prompts prefilled on a mesh of their own, a piece that begins with a page writing behind it.
    "apart": Flow("depths", PREFIXED, {"cache": PAGES, "chunk": 4}, apart=True, hits=28, chosen=SCANNED),
    "apart, recurrent": Flow("hybrid depths", PREFIXED, {"cache": PAGES, "chunk": 5}, apart=True, hits=20),
    "apart, drafter": Flow("drafter", PREFIXED, {"cache": PAGES}, admission=1, apart=True, hits=32),
    "apart, sampled": Flow("sampled", PREFIXED, {"chunk": 5}, apart=True),
    "apart, launched": Flow("wide", (LAUNCHED[:4],), apart=True, target="sm90"),
    # A block's verify over pages, whose queries read them where they lie (`CausalSelfAttention._lists`).
    "drafted, launched": Flow("wide depths", (LAUNCHED[:3],), {"cache": unshared(16, page_size=16)},
                              slots=2, target="sm90"),
    # A step and an admission under a relative bias, whose queries read a dense cache's rows where they lie.
    "biased, launched": Flow("biased", (LAUNCHED[:3],), {"cache": DenseKV()}, slots=2, target="sm90"),
    # Weights on a mesh, a group of rows a device.
    "groups": Flow("depths", (APART,), {"cache": PAGES, "chunk": 5}, mesh="groups"),
    # Two prompts a group at once, each cut into tiles of the launch's queries (row 20154).
    "groups, launched": Flow("wide", (LAUNCHED,), {"cache": DenseKV()}, mesh="groups", slots=4, admission=4,
                             target="sm90"),
    # Each device's launch over its group's rows and pieces, its heads and the pages they lie in (row 20132).
    "tensor, launched": Flow("wide", (LAUNCHED,), {"cache": unshared(32)}, mesh="tensor", slots=4,
                             admission=4, target="sm90"),
    # Prompts of unlike lengths laid end to end, two lanes of one in a step, over whole rows; over pages,
    # whose prompts name the pages one before them writes in that step, and which their draws outgrow; and in
    # each of two groups (row 20219). Each draw reads its row's whole history, which its lanes write (row
    # 20221).
    "lanes, launched": Flow("wide", (LANES,), {"cache": DenseKV(), **IN_LANES}, target="sm90"),
    "lanes, loop passes": Flow("wide loop", (UNLIKE,), {"cache": DenseKV(), **IN_LANES}, target="sm90"),
    "shorter than a lane": Flow("wide", (UNLIKE,), {"cache": DenseKV(), "chunk": 16, **IN_LANES},
                                target="sm90", prepared=True),
    "lanes over pages, launched": Flow("wide", (CROSSING,), {"cache": PagedKV(
        page_size=16, pages=10, prefix_cache=True), **IN_LANES}, hits=192, preempts=True, target="sm90"),
    "lanes in groups, launched": Flow("wide", (LANES,), {"cache": PagedKV(
        page_size=16, pages=40, prefix_cache=True), **IN_LANES}, mesh="groups", target="sm90"),
    # Rows that draft: a prompt's lanes hand its depths' states on in one step, and its slot keeps the last's.
    "lanes drafted, launched": Flow("wide depths", (laned((104, 12), (72, 10), (8, 10), (66, 10)),), {
        "cache": PagedKV(page_size=16, pages=10, prefix_cache=True), **IN_LANES}, preempts=True,
        target="sm90"),
    "lanes drafted in groups, launched": Flow("wide depths", (LANES,), {"cache": PagedKV(
        page_size=16, pages=40, prefix_cache=True), **IN_LANES}, mesh="groups", target="sm90"),
    # Rows of a recurrent state, which each lane of a prompt hands the next, and the last its row; over pages,
    # a later prompt going on in lanes from the state one before it left at a page's end, and its rows
    # outgrowing them; and in each of two groups.
    "lanes, recurrent, launched": Flow("hybrid bf16", (UNLIKE,), {"cache": DenseKV(), **IN_LANES},
                                       target="sm90"),
    "lanes, recurrent, drafted": Flow("hybrid bf16 depth", (UNLIKE,), {
        "cache": unshared(32, page_size=16), **IN_LANES}, target="sm90"),
    "lanes, recurrent, over pages, launched": Flow(
        "hybrid bf16", (laned((110, 5)), laned((104, 5), (78, 5), (66, 5))), {"cache": PagedKV(
            page_size=16, pages=10, prefix_cache=True, prefix_states=8), **IN_LANES}, hits=(0, 224),
        preempts=True, target="sm90"),
    # A convolution that reaches past its first lane's beginning into a real captured prefix.
    "lanes, recurrent, long convolution, launched": Flow(
        "long hybrid", (laned((70, 5)), laned((184, 5), (9, 3), (13, 2)), laned((150, 5))),
        {"cache": PagedKV(page_size=16, pages=40, prefix_cache=True, prefix_states=8), "admission": None,
         "capacity": 256}, slots=3, target="sm90"),
    # The portable walk named for the recurrence.
    "lanes, recurrent, portable, launched": Flow("hybrid bf16", (UNLIKE,), {
        "cache": DenseKV(), **IN_LANES}, target="sm90", chosen={"gated_delta_rule": "xla"}),
    "lanes, recurrent, in groups, launched": Flow("hybrid bf16", (
        tuple(each for prompt in UNLIKE for each in (prompt, prompt)),),
        {"cache": unshared(48, page_size=16), **IN_LANES}, slots=6, mesh="groups", target="sm90"),
    # Pieces of fewer tokens than the heads over a key head, on the vector kernels an fp32 step takes.
    "short pieces, launched": Flow("wide fp32", (LAUNCHED[1:4],), {"cache": DenseKV(), "chunk": 2}, slots=2,
                                   target="sm90"),
    # A block's verify whose queries each have sinks of their own, on their rows' and heads' devices.
    "sinks, launched": Flow("sunk depths", (LAUNCHED[:4],), {"cache": DenseKV()}, mesh="tensor", slots=4,
                            target="sm90"),
    "tensor": Flow("sampled", (APART, ((SHORT[2]),)), {"cache": PAGES, "chunk": 3}, mesh="tensor", slots=8),
    # Each prompt's chunk and cache whole on its positions' axis, over which Rime's attention maps
    # (row 17061).
    "sequence": Flow("sampled", (APART,), {"cache": PAGES, "chunk": 4}, mesh="sequence", slots=8,
                     chosen={"attention": "rime"}),
    "experts": Flow("experts", (APART,), {"decode_steps": 4}, mesh="experts", slots=8, admission=8),
    # Pools their rows outgrow, and fill to the last page.
    "tight": Flow("guided", (OUTGROWING,), {"cache": PagedKV(page_size=4, pages=8), "decode_steps": 2},
                  slots=3, preempts=True),
    "tight, drafted": Flow("depths", ((((1, 2, 3, 4, 5, 6, 7), 24), ((1, 2, 3), 24)), OUTGROWING),
                           {"cache": unshared(11), "decode_steps": 4}, slots=3, preempts=True, impl="rbg",
                           chosen=SCANNED),
    "seated as preempted": Flow("depths", tuple((((1, 2, 3, 4), 14), ((5, 6, 7, 8, 9, 1)[:length], 14))
                                                for length in range(1, 7)),
                                {"cache": unshared(26, page_size=1)}, slots=3, preempts=True),
    "a page": Flow("sampled", ((((1, 2, 3, 4), 1),),), {"cache": unshared(1)}, **ONE_SLOT),
    "to the last slot": Flow("sampled", ((((SHARED * 6)[:64], 1),),), {"cache": unshared(16)}, **ONE_SLOT),
    # A recurrent state kept beside a prefix's pages: where one is kept, by which prompt, and on the host.
    "states": Flow("hybrid", states(TWELVE, (), (9,), (1,), (), (6,)), {"cache": PAGES},
                   hits=(0, 8, 16, 16, 24, 24), chosen=SCANNED),
    "states every page": Flow("hybrid", states(TWELVE, (6,)), {"cache": held(40, prefix_state_every=1)},
                              hits=(0, 4)),
    # Kept where a prompt parts from the one before it, for each after it, come one by one or all at once.
    "states where prompts part": Flow("hybrid", tuple((asked,) for asked in ASKED), {"cache": PAGES},
                                      hits=(0, 0, 12, 24)),
    "states where prompts part, at once": Flow("hybrid depths", (ASKED,), {"cache": PAGES, "chunk": 5},
                                               admission=4, hits=16, prepared=True),
    "states booked twice": Flow("hybrid", (states(TWELVE)[0], states(TWELVE)[0] * 2), {"cache": PAGES},
                                admission=1, hits=(0, 16)),
    "state evicted": Flow("hybrid", states(TWELVE, (1,), ()), {"cache": held(8, prefix_states=1)},
                          hits=(0, 0, 0), **ONE_SLOT),
    "state without its pages": Flow(
        "hybrid", (*states(NINE), *states(TWELVE, (0,), (0, 1))[1:], *states(NINE)),
        {"cache": held(8, prefix_states=4, host_pages=1)}, hits=(0, 0, 0, 0), **ONE_SLOT),
    "pages from the host": Flow("hybrid", states(TWELVE, (0,), ()), {"cache": held(
        6, prefix_states=4, host_pages=8)}, hits=(0, 0, 8), **ONE_SLOT),
    "state from the host": Flow("hybrid", states(NINE, (0,), ()), {"cache": held(
        8, prefix_states=1, host_pages=6)}, hits=(0, 0, 8), **ONE_SLOT),
    # A prompt seated beside one that has just taken its prefix's pages and state, read back from the host in
    # the step that sent them there: to an empty place there, then to one another prefix left.
    "taken as another is seated": Flow(
        "hybrid", (((THIRTEEN[0], 2),), ((THIRTEEN[1], 2),), ((THIRTEEN[2], 2), (THIRTEEN[0], 2)),
                   ((THIRTEEN[1], 2), (THIRTEEN[2], 2)), ((THIRTEEN[0], 2), (THIRTEEN[1], 2))),
        {"cache": held(8, prefix_states=2, host_pages=6)}, slots=2, hits=(0, 0, 12, 36, 48)),
    "states past the host's pages": Flow("thin hybrid", states(NINE, (0,), (0, 1), (0, 2), (0, 1), (0,)),
                                         {"cache": held(8, prefix_states=1, host_pages=2)}, **ONE_SLOT),
    # What the weights and the cache are held as.
    "int8 weights": Flow("int8", (SHORT,)), "fp8 weights": Flow("fp8", (SHORT,)),
    # A served mixture's experts quantized.
    "int8 expert weights": Flow("int8 experts", (SHORT,)),
    "past the default cache": Flow("context", (SHORT,)),
    "offloaded": Flow("hybrid", (SHORT,), {"cache": DenseKV(KVCache(offloaded=True))}, chosen=SCANNED),
    "offloaded, drafted": Flow("depths", (SHORT,), {"cache": PagedKV(
        layout=KVCache(page_size=16, offloaded=True))}, chosen=SCANNED),
    # Its depths' keys stacked alike on the prefill's mesh, which holds none in host memory, and its own.
    "apart, offloaded, drafted": Flow("depths", (SHORT,), {"chunk": 5, "cache": PagedKV(
        layout=KVCache(page_size=16, offloaded=True))}, apart=True, chosen=SCANNED),
}
"""Each flow, by what it is there for."""


@pytest.mark.parametrize("name", [pytest.param(name, marks=pytest.mark.mesh(devices=flow.devices))
                                  if flow.devices > 1 else name for name, flow in FLOWS.items()])
def test_a_flow_of_requests_draws_what_each_draws_alone(name):
    """Each of `FLOWS`: every request draws what it draws alone, whatever came with it (`assert_flows`).

    A prediction depth holds token `t` past `t - 1`'s place, so a page's last keys at each depth are the
    tokens after it: two prompts that part right after a page share up to the page before, where a sampled
    row, a loop's drafts or a block drafter's windows share it, and a stack with a recurrent state shares a
    prefix as deep as one was kept, the first piece of a prompt reaching back over what its depths read past
    the pages. A prompt that parts from the ones before it short of a state leaves its own there, and those
    that share as much wait for it: only the first two after one system prompt compute it. A step runs its
    rows' blocks and its prompts' pieces in one forward, over one group of rows or several (row 19415), and
    pieces that end no prompt beside no row that draws run no block; prompts of unlike lengths lie end to end
    in it, one that does not fit going on in the next. A row whose budget's last token would land past its
    pages writes no slot past them, and one preempted seats again holding its last draw unfed, its key,
    history and grammar where they were; a slot is charged for each token a step feeds, not for each draw. A
    state goes with its prefix's deepest page alone, the later booking's where two prompts leave one
    together; a store of one entry evicts it or sends it to the host's tier, which reads nothing back without
    its pages."""
    flow = FLOWS[name]
    server = assert_flows(flow)
    if "weights" not in name and flow.kind not in ("biased", "sunk depths") and not flow.apart:
        # Prompts prefill in the rows' own forward.
        assert server.mixed_refusal is None, server.mixed_refusal
    assert (server.sizes.lane is not None) == (name.startswith("lanes") or name == "shorter than a lane")
    if name.startswith("lanes") and name != "lanes, recurrent, over pages, launched":
        assert any(size.laned for _, size in server.programs.calls if size)
    if name == "lanes, recurrent, long convolution, launched":
        assert server.prefix_hits >= 64
    if server.sizes.lane is not None:
        # A lane brings its own tokens, not its prompt's or its row's history.
        lanes = jax.tree.leaves(server.programs.blank(server.sizes.laned(4, counted=False)))
        assert max(leaf.size // leaf.shape[0] for leaf in lanes) == server.sizes.lane < server.capacity
        # Its policy reads what its rows hold, so the tokens they share are written there.
        cache = flow.options["cache"]
        remembers = isinstance(cache, PagedKV) and (cache.prefix_cache or server.rows.placement.plan)
        assert ("remembered" in server.programs.movers) == bool(remembers)
    if name.startswith("offloaded"):
        pooled = [leaf for path, leaf in jax.tree_util.tree_leaves_with_path(server.cache)
                  if leaf_name(path) in POOLED]
        assert pooled and all(leaf.sharding.memory_kind == "pinned_host" for leaf in pooled)
    if name == "states past the host's pages":
        assert server.rows.pages[0].states.host.slots > flow.options["cache"].host_pages


def test_a_recurrence_hands_its_state_from_lane_to_lane_only_where_its_kernel_walks_them():
    """A layer's prompts lie in lanes where the kernel that takes its pieces a row each returns what each
    leaves in lanes too, whether the stack states the dtype it computes in or its weights do: not on a kernel
    the caller names that does not, nor on the one an XLA run's accurate forms take."""
    from dew.nn.kernels import generation
    from dew.nn.numerics import Numerics

    served = flow_task("hybrid bf16")
    stack, params = served.model, jax.tree.map(
        lambda leaf: leaf.astype(jnp.bfloat16), served.variables["params"])
    # The TPU scan hands a delta rule on to the portable walk even when named.
    named = [generation.chosen(gated_delta_rule=kernel) for kernel in ("fla", "tpu", "rime", "xla")]
    with generation.assumed("sm90"):
        for stated in (stack, stack.clone(dtype=None)):
            assert stated.lane_states(params) == {"conv_state", "recurrent_state"}
        left = []
        for scope in (*named, generation.run_precision(Numerics(forms="accurate"))):
            with scope:
                left.append(bool(stack.lane_states(params)))
    assert left == [False, True, True, True, False]


def test_a_server_whose_recurrence_names_a_kernel_that_walks_no_lanes_serves_on_it():
    """A server that lays its prompts in lanes pads them, a row each, where its caller names fla's kernels for
    the recurrence, which run a call's documents apart: it draws what they draw of each alone."""
    from generation_support import rime_routes

    from dew.nn.kernels import generation

    flow = Flow("hybrid bf16", (LAUNCHED[1:4],), {"cache": DenseKV(), **IN_LANES}, slots=2)
    with rime_routes("sm90"):
        assert flow.opened().sizes.lane is not None
        with generation.chosen(gated_delta_rule="fla"):
            assert assert_flows(flow).sizes.lane is None


def test_a_hybrid_prompt_that_switches_to_lanes_keeps_its_earlier_history():
    """The opening chunk runs alone. The next call packs its last two lanes with two short prompts."""
    from process_support import compiled_while

    from dew.inference.serving_kernel import joined

    task = flow_task("hybrid bf16")
    first, second, third = requests = laned((248, 3), (9, 2), (13, 2))
    with kernels_of("sm90"):
        server = Server.from_task(dataclasses.replace(task, model=task.model.clone(max_seq_len=256)),
                                  slots=3, capacity=256, cache=DenseKV(), chunk=128)
        clocked(server, drawing=1, prompt={n: n * 2 ** -10 for n in range(64, 513, 64)})
        server.prepare([len(prompt) for prompt, _ in requests])
        server.submit(*first, key=0)
        server.step()
        assert not any(size.laned for _, size in server.programs.calls if size)
        server.submit(*second, key=1)
        server.submit(*third, key=2)
        with compiled_while(Server, "step") as compiled:
            server.step()
        assert not compiled
        assert any(size.laned for _, size in server.programs.calls if size)
        held = joined(server._resident, server._carried)
        for slot, (prompt, _) in enumerate(requests):
            valid = np.asarray(held.valid[slot, :server.capacity])
            np.testing.assert_array_equal(np.asarray(held.tokens[slot, :server.capacity])[valid], prompt)
        server.run()


def test_a_hybrid_step_with_less_room_than_a_lane_keeps_prefilling():
    """The room left on a device can hold a narrower padded piece of the same prompt."""
    from serving_support import admission_bytes

    from dew.training.ahead import stand_in_gpus

    task = flow_task("hybrid bf16")
    with kernels_of("sm90"):
        server = Server.from_task(task, slots=3, capacity=128, cache=DenseKV())
        lane = sum(server.programs.terms(server.sizes.laned(1, counted=False))[0])
        limit = min(lane, admission_bytes(server, 1, 64)) - 1
        with stand_in_gpus(jax.devices()[:1], limit, share=1.0):
            tickets = submitted(server, UNLIKE)
            server.run()
        assert [int(ticket.result().lengths[0]) for ticket in tickets] == [budget for _, budget in UNLIKE]
        assert all(size.piece.width < server.sizes.lane for _, size in server.programs.calls if size)


@pytest.mark.parametrize("kind, state", [("wide depths", "mtp"), ("hybrid bf16", "recurrent_state"),
                                         ("long hybrid", "conv_state")])
def test_a_prompts_lanes_in_one_step_leave_what_a_piece_a_step_does(kind, state):
    """A prompt of two lanes, both in one step, leaves the pages of its layers and its prediction depths, and
    its row's recurrent memory and conv history, as a piece of a lane a step leaves them, to a few units of
    the dtype they round in, in a slot another request left, whose state is none of its lanes'. A draw hardly
    hangs on the one entry a depth makes of the state before a lane, nor on what a long convolution's lane
    reads past the lane before it, so no flow sees those taken from anywhere else."""
    flow, prompt = Flow(kind, (), target="sm90"), laned((120, 1))[0][0]
    left = []
    with kernels_of(flow.target):
        for steps, options in ((1, IN_LANES), (2, {"admission": 3, "capacity": 128, "chunk": 64})):
            server = dataclasses.replace(flow, slots=3, options={"cache": unshared(24, page_size=16),
                                                                 **options}).opened()
            assert (server.sizes.lane is None) == (steps == 2)
            # Both lanes in one step on any machine: a prompt's tokens cost little beside an iteration.
            clocked(server, drawing=1, prompt={n: n * 2 ** -10 for n in range(64, 513, 64)})
            # Leave identical old pages in both pools. The former occupant's prefill
            # fits a single piece in either layout.
            server.submit(prompt[63::-1], 2, key=1)
            server.run()
            if kind != "wide depths":
                assert all(not size.laned for _, size in server.programs.calls if size is not None)
            # Two short prompts beside the long one fill four lanes, versus four rows padded
            # to two lanes apiece. Both layouts must seat the whole cohort. The previous
            # occupant's one-row program alone would leave the short prompts waiting.
            server.prepare([120, 9, 13])
            server.submit(prompt, 8, key=0)
            if steps == 2:
                server.step()
            # All three prompts end in the same call. A speculative block would
            # otherwise have fed the shorter two before the long one was ready.
            server.submit(prompt[:9], 1, key=2)
            server.submit(prompt[:13], 1, key=3)
            server.step()
            assert sorted(row.prefilled for row in server._rows.values()) == [9, 13, 120]
            assert any(size.laned for _, size in server.programs.calls if size is not None) == (steps == 1)
            left.append({jax.tree_util.keystr(path): np.asarray(leaf.astype(jnp.float32))
                         for path, leaf in jax.tree_util.tree_leaves_with_path(server.cache)})
    lanes, pieces = left
    assert lanes.keys() == pieces.keys() and any(state in name for name in lanes)
    for name, held in pieces.items():
        width = held.shape[-1] if held.ndim > 1 else 1
        assert_rows_near(lanes[name].reshape(-1, width), held.reshape(-1, width), name, scaled=2 ** -5)


def test_a_step_is_handed_its_rows_counts_and_pages_once_whatever_its_layers():
    """Layers that lie apart hold one count of each row's tokens and one page table between them: a step of
    five layers takes as many integer arrays as one of three. Each layer brought its own two, so a call
    passed two more a layer, and the step worked out the same places, positions and rotary angles in each
    (row 20125)."""
    from dew.nn.kernels import generation
    from dew.nn.kernels.options import keeping

    def handed(layers: int) -> set[int]:
        """How many integer arrays each of a server's compiled steps takes."""
        counts = set()

        def heard(program, lowered, executable):
            if program.called.endswith("._stepped"):
                counts.add(sum(jnp.issubdtype(given.dtype, jnp.signedinteger)
                               for given in jax.tree.leaves(executable.in_avals)))

        model = decoder().clone(max_seq_len=64, num_layers=layers, mlp_features=24)
        lone = TextGeneration(model, initialized(model, jnp.ones((1, 4), jnp.int32)),
                              sampling=Sampling(temperature=0, eos_token_ids=None))
        with generation.chosen(layer_scan="plain"), keeping(heard):
            served(Server.from_task(lone, slots=2, capacity=64, cache=PAGES), SHORT[:2])
        return counts

    three, five = handed(3), handed(5)
    assert three and three == five


def test_rows_draft_as_deep_as_it_pays_and_draw_the_same_at_any_width():
    """Rows whose untrained depths draft what the target seldom keeps, each drafting as deep as its own kept
    candidates pay for (`Speculative.price`), over a pool too small for them: the steps narrow as the deepest
    row does, those that admit prompts beside the rows among them (row 19427), a step of pieces alone is one
    program whatever the widths of the blocks beside the others, and every request draws what the lone call
    draws, whose every block is as wide as the plan's. The server counts the tokens its rows took alone
    (`Server.survival`), none of a block a row was preempted out of, which it draws again."""
    requests = (((*SHARED, 4, 5, 6), 24), ((9, 8), 24), ((5, 6, 7, 1), 24))
    server = assert_flows(Flow("priced", (requests,), {"cache": unshared(12), "chunk": 8}, slots=3,
                               admission=1, preempts=True, prepared=True, narrows=True))
    calls = [call for call in server.programs.calls.values() if (call.placement.width or 6) < 6]
    assert {call.size is not None for call in calls} == {True, False}
    alone = {each for size, compiled in server.programs.over.admits.items() if size.alone
             for each in compiled}
    assert alone == {server.sizes.whole}
    assert server.preempted and server.survival.emitted == sum(budget for _, budget in requests)


def test_a_schedule_narrows_the_blocks_as_rows_join_and_widens_them_as_they_leave():
    """A server whose blocks feed four tokens to a row alone, two to each of two or three and one to each of
    more (`Speculative.schedule`). In steps as wide as the plan's block, over weights whose every draft is
    kept, each block feeds a row as many tokens as the schedule gives the rows that draw in it, one more drawn
    as the row begins. Where narrower steps compile as rows come to them, a row draws alone, three join it,
    and it draws on alone once they end, each decoding step as wide as that many rows are scheduled, and every
    request draws the greedy tokens the lone call draws, whose one row takes the longest blocks. Pairs that
    name no order of counts, or a block past the plan's, are refused."""
    from process_support import compiled_while

    lone = flow_task("depths")
    lone = dataclasses.replace(lone, sampling=dataclasses.replace(
        lone.sampling, temperature=0.0, strategy=Speculative(block=4, schedule=((2, 2), (4, 1), (8, 3)))))
    server = Server.from_task(lone.bind(jax.tree.map(jnp.zeros_like, lone.variables)), slots=4, capacity=128,
                              cache=DenseKV())
    reads, budgets = list[dict[int, int]](), (8, 12, 20, 36)
    for key, budget in enumerate(budgets):
        server.submit((5, 6, 7), budget, key=key).add_tokens_callback(
            lambda ticket, key=key: reads[-1].update({key: len(ticket.tokens)}))
    while server.busy:
        reads.append({})
        server.step()
    held = dict.fromkeys(range(4), 0)
    for read in reads:
        for key, drawn in read.items():
            most = {1: 4, 2: 2, 3: 2, 4: 1}[len(read)] + (held[key] == 0)
            assert drawn - held[key] == most or drawn == budgets[key] < held[key] + most, reads
            held[key] = drawn
    assert {len(read) for read in reads} >= {1, 2, 3, 4}, reads
    assert {call.placement.width for call in server.programs.calls.values()} == {None}

    def widths() -> set[int]:
        return {call.placement.width or 4 for call in server.programs.calls.values() if call.size is None}

    requests = [((5, 6, 7), 60), ((9, 8, 1), 8), ((1, 2, 3), 8), ((4, 4, 2), 20)]
    server.reload(lone.variables)
    narrowing(server)
    tickets = submitted(server, requests[:1])
    for _ in range(3):
        stepped(server)
    assert widths() == {4}
    tickets += submitted(server, requests[1:], first=1)
    while server.busy:
        stepped(server)
    assert widths() == {4, 2, 1}
    assert_drawn_alone(tickets, lone, requests)

    # The same schedule in a pool that holds only two rows. Preparing it should compile no step
    # for four or eight rows, nor a one-row decode narrowed for two.
    small = Server.from_task(lone, slots=2, capacity=64, cache=unshared(32), repeatable=True)
    small.prepare([3])
    pair = [requests[3], requests[1]]
    with compiled_while(Server, "step") as compiled:
        tickets = served(small, pair)
    assert not compiled, compiled
    assert_drawn_alone(tickets, lone, pair)
    programs = small.programs.over
    assert {(h.rows, h.tokens) for h in programs.decodes | {small.sizes.whole}} == {(1, 4), (2, 2), (2, 4)}
    assert {h.tokens for held in programs.admits.values() for h in held} == {2, 4}

    for schedule in (((1, 2),), ((4, 2), (2, 1)), ((2, 2), (2, 1)), ((2, 5),), ((2, 0),)):
        with pytest.raises(ValueError):
            Speculative(block=4, schedule=schedule)


def test_a_prompt_asked_again_drafts_from_the_places_its_first_did():
    """A prompt of two lanes asked twice of a server whose policy reads no row's tokens, so that none are
    written to its rows' histories: the second starts past the pages the first wrote, none of whose tokens is
    in a piece of its own, and its row still counts every token it holds, which places its depths' drafts
    after them, so its blocks propose and keep what the first's did (`Server.survival`)."""
    lone = flow_task("wide depths")
    lone = dataclasses.replace(lone, sampling=Sampling(temperature=0, pad_token_id=0,
                                                       strategy=Speculative(block=3)))
    ((prompt, budget),) = laned((104, 14))
    told = []
    with kernels_of("sm90"):
        server = Server.from_task(lone, slots=2, cache=PagedKV(page_size=16, pages=20, prefix_cache=True),
                                  **IN_LANES)
        assert server.sizes.lane is not None and not server.programs.recalls
        for _ in range(2):
            (ticket,) = submitted(server, [(prompt, budget)])
            server.run()
            state = joined(server._resident, server._carried)
            assert int(state.valid.sum(axis=1).max()) == len(prompt) + budget
            told.append((server.survival, ticket.result()))
    assert server.prefix_hits == 96
    (first, asked), (both, again) = told
    assert_same_draws(again, asked)
    for field in dataclasses.fields(first):
        np.testing.assert_array_equal(getattr(both, field.name), 2 * getattr(first, field.name), field.name)


@pytest.mark.parametrize("decode_steps, read", [(4, [1, 5, 9, 10]), (1, list(range(1, 11)))],
                         ids=["four", "one"])
def test_a_requests_first_draw_is_read_alone_and_a_calls_together(decode_steps, read):
    """The tokens a request has as its caller hears of them (`Ticket.add_tokens_callback`): its first as the
    call that prefilled it ends, whatever a decoding call runs, then a call's at once, the last call's only as
    many as its budget had left; and they are what it draws alone."""
    server = Server.from_task(flow_task("sampled"), slots=2, capacity=64, decode_steps=decode_steps)
    heard = []
    ticket = server.submit((1, 2, 3, 4, 5, 6, 7), 10, key=0)
    ticket.add_tokens_callback(lambda held: heard.append(len(held.tokens)))
    server.run()
    assert heard == read
    assert_drawn_alone([ticket], flow_task("sampled"), [((1, 2, 3, 4, 5, 6, 7), 10)])


def test_a_result_that_misstates_its_count_or_its_stop_is_not_what_its_request_draws_alone():
    """Requests of two budgets, whose lone draws share the larger and are cut back (`drew_first`): the results
    of calls of their own budgets pass, and one of the right tokens fails where it counts a draw past its
    budget, says a stop ended it, or both."""
    lone, requests = flow_task("sampled"), [((1, 2, 3), 3), ((5, 6), 5)]
    results = [lone(padded(prompt), budget, key=key).host() for key, (prompt, budget) in enumerate(requests)]

    def held(*made) -> None:
        assert_drawn_alone([SimpleNamespace(result=lambda each=each: each) for each in made], lone, requests)

    held(*results)
    for at, result in enumerate(results):
        past, stopped = {"lengths": result.lengths + 1}, {"terminated": ~result.terminated}
        for misstated in (past, stopped, past | stopped):
            with pytest.raises(AssertionError):
                held(*results[:at], dataclasses.replace(result, **misstated), *results[at + 1:])


def test_a_prompt_continuing_a_row_its_draft_stopped_draws_as_it_draws_alone():
    """Rows of a looped stack of recurrent and attention layers, some ended by a stop their verify accepted
    among a block's candidates, others by one drawn after them: a finished row's state is kept as its history
    without its last token leaves it, so a prompt that goes on from the row reads that state and then the
    stop, where a state that had read the stop would read it twice."""
    # Pages of one token, so every history ends at a page's end, where a state is kept.
    server = Flow("looped hybrid", (), {"cache": PagedKV(page_size=1, pages=256, prefix_cache=True,
                                                         prefix_states=64)}).opened()
    prompts = [((1 + index, 2, 3, 4), 24) for index in range(8)]
    histories = [ticket.result().host().tokens[0].tolist() for ticket in served(server, prompts)]
    ended = [each[:each.index(5, 4) + 1] for each in histories if 5 in each[4:]]
    assert len(ended) > 3 and not server.prefix_hits
    again = [((*each, 6, 7), 7) for each in ended]
    tickets = served(server, again, first=50)
    assert server.prefix_hits >= sum(len(each) - 1 for each in ended)
    assert_drawn_alone(tickets, flow_task("looped hybrid"), again, first=50)


@pytest.mark.parametrize("kind, options", [("sampled", {}), ("depths", {"cache": PAGES, "chunk": 5})],
                         ids=["sampled", "drafted, paged, in pieces"])
def test_a_reload_under_running_rows_draws_on_as_the_new_weights_read_all_before(kind, options):
    """Weights reloaded as rows draw, one of them still waiting for a slot: the tokens read before are the old
    weights' greedy walk, and every one after the walk the new weights take from the prompt and those tokens.
    A row that went on over keys, states or scores of the old weights would leave that walk."""
    old = flow_task(kind)
    old = dataclasses.replace(old, sampling=dataclasses.replace(old.sampling, temperature=0.0))
    new = old.bind(initialized(old.model, jnp.ones((1, 4), jnp.int32), key=1))
    requests = [((*SHARED, 4, 5, 6), 20), ((*SHARED, 9), 20), ((5, 6), 20)]
    server = narrowing(Server.from_task(old, slots=2, capacity=64, admission=2, **options))
    tickets = submitted(server, requests)
    # Until the first prompt draws, each step that takes a piece of it compiled before the next step looks.
    while not tickets[0].tokens:
        stepped(server)
    server.reload(new.variables)
    before = [list(ticket.tokens) for ticket in tickets]
    # Over shared pages the second prompt waits for the first one's, and the third takes its slot.
    assert sum(map(bool, before)) == 2
    server.run()
    for ticket, held_before, (prompt, budget) in zip(tickets, before, requests, strict=True):
        drawn, _, _ = drew(ticket.result(), budget)
        kept = len(held_before)
        assert drawn[:kept] == drew(old([prompt], budget, key=0), budget)[0][:kept]
        on = [(*prompt, *held_before)]
        assert drawn[kept:] == drew(new(on, budget, key=0), budget)[0][:budget - kept]


def test_a_multimodal_model_serves_over_its_language_models_cache():
    """A wrapper that conditions its language model on images holds its cache in that language model, whose
    layout a server replaces through the wrapper (`Layered.with_kv_cache`): every served row of a text prompt
    over a paged one is the greedy continuation a fresh full forward gives at each token."""
    from model_support import greedy_walk
    from tiny_models import build_model, tiny_inputs

    model = build_model("multimodal_transformer", dtype="float32").with_cache_capacity(128)
    args, fields = tiny_inputs("multimodal_transformer", jax.random.key(0))
    params = initialized(model, *args, key=1, **fields)
    server = Server.from_task(TextGeneration(model, params, sampling=GREEDY), slots=4, capacity=128,
                              cache=PagedKV(page_size=16, pages=12))
    for ticket, (prompt, budget) in zip(served(server, SHORT), SHORT, strict=True):
        walked = greedy_walk(model, params, np.asarray([prompt], np.int32), budget)
        np.testing.assert_array_equal(ticket.result().host().tokens, walked)


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.mesh(devices=4)
def test_a_chunked_server_over_row_groups_shares_pages_below_the_crossover():
    """A server sharing prompts' pages (`PagedKV(shared=True)`) whose prompts prefill in pieces over a mesh's
    two row groups keeps its pages below the measured crossover, which is no choice for prompts in pieces (row
    13539), its weights a scanned mixture's banks; each row draws what the task alone draws. A pool of named
    pages its groups cannot split whole (five over two) is refused."""
    from dew.inference.serving_caches import SHARED_PAGES_FROM

    scanned = decoder().clone(num_layers=4, max_seq_len=128, mixture=Mixture(experts=4, top_k=2))
    weights = jax.jit(scanned.init)(jax.random.key(0), jnp.ones((1, 2), jnp.int32))
    lone, grouped = (TextGeneration(scanned, HeldBanks(weights).place(
        scanned, mesh=MeshSpec(fsdp=len(devices)).build(devices)), sampling=GREEDY)
        for devices in (jax.devices()[:1], jax.devices()[2:4]))
    server = Server.from_task(grouped, slots=4, capacity=128, cache=PagedKV(shared=True), chunk=16)
    assert SHARED_PAGES_FROM > 128 and server.groups == 2 and paged_rows(server)
    with pytest.raises(ValueError):
        Server.from_task(grouped, slots=4, capacity=128, cache=PagedKV(page_size=4, pages=5))
    assert_drawn_alone(served(server, SHORT), lone, SHORT)


# --- requests withdrawn, and rows that end ------------------------------------------------------------------

LONG = [tuple((start + at) % 9 + 1 for at in range(33)) for start in range(3)]
"""Prompts of 33 tokens, each seated with its first draw in three pages of 16, its 24 draws in a fourth: a
pool of four holds one request at a time."""


def test_a_request_withdrawn_as_it_draws_gives_its_slot_and_pages_to_the_next():
    """A request withdrawn as it draws (row 17628): the next step retires it, its ticket settled cancelled,
    and the request waiting for its pages seats in them and draws what it draws alone; the server steps none
    of the budget the withdrawn row no longer draws. One withdrawn as it waits never seats, and a wait on
    every ticket ends. Of a one-slot server's running request withdrawn, the next seats at its first step (row
    17650), and with the one behind it cancelled too, the step runs no call (row 17725)."""
    from concurrent.futures import CancelledError, wait

    lone = task(Sampling(temperature=0.0))
    server = Server.from_task(lone, slots=3, capacity=128, cache=PagedKV(page_size=16, pages=4))
    running, waiting, dropped = submitted(server, [(prompt, 24) for prompt in LONG])
    server.step()
    server.step()
    assert running.running() and (server.occupancy, server.queued) == (1, 2)
    server.cancel(dropped)
    server.cancel(running)
    server.run()
    with pytest.raises(CancelledError):
        running.result()
    assert dropped.cancelled() and not wait([running, waiting, dropped], timeout=0).not_done
    assert_drawn_alone([waiting], lone, [(LONG[1], 24)], first=1)
    assert server.steps < 2 * 24, server.steps

    single = Server.from_task(lone, slots=1, capacity=128)

    def withdrawn_running():
        (ticket,) = submitted(single, [((9, 8), 24)])
        single.step()
        single.step()
        assert ticket.running()
        single.cancel(ticket)

    withdrawn_running()
    single.run()
    (after,) = submitted(single, [((3, 2, 1), 24)])
    single.step()
    assert after.running() and (single.occupancy, single.queued) == (1, 0)
    single.run()
    assert_drawn_alone([after], lone, [((3, 2, 1), 24)])
    withdrawn_running()
    (queued,) = submitted(single, [((3, 2, 1), 24)])
    queued.cancel()
    steps = single.steps
    single.step()
    assert single.steps == steps and (single.occupancy, single.queued) == (0, 0), single.steps


def test_a_request_of_two_continuations_withdrawn_with_one_seated_retires_both():
    """A request of two continuations withdrawn with one seated: the step retiring them seats the request
    behind in the slot they left, its call driving it (row 17684); and a failure after it settles every other
    request and leaves the withdrawn one's outcome."""
    from concurrent.futures import CancelledError

    paired = Server.from_task(dataclasses.replace(task(), n=2), slots=1, capacity=128)
    both, behind = submitted(paired, [((9, 8), 24), ((3, 2, 1), 24)])
    paired.step()
    paired.step()
    assert both.running() and (paired.occupancy, paired.queued) == (1, 3)
    paired.cancel(both)
    paired.step()
    assert behind.running() and (paired.occupancy, paired.queued) == (1, 1)
    failure = RuntimeError("a device check failed")
    paired.fail(failure)
    with pytest.raises(CancelledError):
        both.result()
    assert behind.exception() is failure


def test_a_prompt_seated_behind_a_withdrawn_writer_of_its_page_computes_its_own_keys():
    """One prompt a step over pages of four: of three requests seated in one step the first prefills, and the
    second, whose full first page the third shares, is withdrawn before its own: the third reads no page the
    second never wrote, and draws what it draws alone."""
    lone = flow_task("sampled")
    requests = [((9, 8, 7, 6, 5), 7), ((1, 2, 3, 4, 5, 6, 7), 7), ((1, 2, 3, 4, 5, 6, 8), 7)]
    server = Server.from_task(lone, slots=3, capacity=128, admission=1, cache=held(24))
    first, second, third = submitted(server, requests)
    server.step()
    server.cancel(second)
    server.run()
    assert server.prefix_hits == 0
    for key, ticket in ((0, first), (2, third)):
        assert_drawn_alone([ticket], lone, [requests[key]], first=key)


def test_a_one_slot_hybrid_server_seats_the_request_behind_a_finished_rows_kept_state_at_once():
    """A one-slot server of a hybrid decoder keeping prefix states: a request of one page and a budget of one
    is sure to finish in the call that admits it, its slot held until its state at the page's end is kept; the
    step after reads that call before it makes another, keeps the state and seats the request behind, which
    draws in that step's call (row 17726)."""
    server = Server.from_task(hybrid_task(), slots=1, capacity=64, cache=held(8, prefix_states=4))
    first, second = submitted(server, [((1, 2, 3, 4), 1), ((5, 6, 7), 4)])
    server.step()
    assert not first.done()
    server.step()
    assert first.done() and second.running() and server.occupancy == 1
    server.run()
    assert second.result() is not None


def test_a_cancelled_prompt_rollout_withdraws_its_draw_from_dews_server():
    """A prompt rollout its scheduler cancels (row 17628) withdraws its draw from Dew's own server, whose
    pages a rollout submitted after it draws in, stepping none of the cancelled draw's budget past its
    withdrawal; and a wait on the cancelled rollout, or on a draw cancelled on the server, ends. A rollout
    server ends its draws on its policy's EOS ids alone: a caller's criterion naming one of them beside the
    policy's own is taken, one naming another id refused."""
    from concurrent.futures import wait

    from dew.data.prompts import PromptRecord
    from dew.inference.rollouts import NativeRolloutServer
    from dew.objectives.rl.sessions import Status, Task
    from dew.objectives.rl.sources import PromptSource
    from dew.sampling.decoding import EndOfSequence

    inner = Server.from_task(task(Sampling(temperature=0.0)), slots=3, capacity=128,
                             cache=PagedKV(page_size=16, pages=4))
    server = NativeRolloutServer(inner)
    source = PromptSource(server, lambda text, record: 0.0, decode=str, max_new_tokens=24)
    cancelled, later = (Task(name, {"prompt": prompt, "record": PromptRecord()})
                        for name, prompt in (("cancelled", (1, 2, 3, 4, 5, 6, 7)), ("later", (9, 8))))
    try:
        rollouts = source.submit(cancelled, 1, version=0, key=jax.random.key(0))
        source.cancel(rollouts)
        (drawn,) = source.submit(later, 1, version=0, key=jax.random.key(1))
        # Drawn to its budget, no policy's EOS ending it.
        assert drawn.result().status is Status.TRUNCATED
        draw = server.submit((1, 2, 3), 24, key=2)
        draw.cancel()
        assert not wait([*rollouts, draw], timeout=60).not_done
    finally:
        source.close()
        server.close()
    assert inner.steps < 2 * 24, inner.steps
    for also in (1, 3):
        policy = Sampling(eos_token_ids=(1, 2), stopping=(EndOfSequence(jnp.asarray([also], jnp.int32)),))
        with contextlib.nullcontext() if also == 1 else pytest.raises(ValueError):
            NativeRolloutServer(Server.from_task(task(policy), slots=2, capacity=128))


def test_two_threads_that_load_a_deferred_rollout_server_first_build_one():
    """A server built at its first load, a second thread loading a later version as the first still builds:
    one server is built, and the later version is the one it serves and its draws report (row 19921)."""
    from dew.inference.rollouts import NativeRolloutServer

    lone, building, built = task(Sampling(temperature=0.0)), threading.Event(), []

    def build(variables, version):
        building.set()
        built.append(version)
        threading.Event().wait(0.5)  # The second load begins meanwhile.
        return Server.from_task(lone.bind(variables), slots=1, capacity=128)

    server = NativeRolloutServer.deferred(build, lone.sampling)
    first = threading.Thread(target=server.load, args=(lone.variables, 0))
    first.start()
    try:
        assert building.wait(60)
        server.load(lone.variables, 1)
        first.join(60)
        assert (built, server.version) == ([0], 1)
        assert server.submit((1, 2, 3), 2, key=0).result(timeout=120).version == 1
    finally:
        server.close()


def loading_as_it_draws(lone: TextGeneration, reading, **options):
    """A rollout server of `lone` that waits for `ready` before its first step and takes version 1 after its
    second, and the list it then puts what `reading` says in. Both are on the thread that steps it, so no step
    falls between, however late the test's own thread runs, which found a draw it asked after ended."""
    from dew.inference.rollouts import NativeRolloutServer

    ready, said = threading.Event(), []

    class Loading(Server):
        def step(self) -> None:
            ready.wait()
            super().step()
            if self.steps >= 2 and not said:
                server.load(lone.variables, 1)
                said.append(reading())

    server = NativeRolloutServer(Loading.from_task(lone, slots=1, **options))
    return server, ready, said


def test_a_draw_that_waits_as_weights_load_reports_the_version_that_draws_it():
    """Two rollouts of one prompt on Dew's own server of one slot, new weights loaded as the first draws: the
    first reports the version it began under, and the second, which waited for it, the one loaded meanwhile,
    no rollout of either refused by its prompt source. So does a long prompt whose slot it had, its pieces
    still prefilling as the weights load, which prefills again under them (row 19887)."""
    from dew.data.prompts import PromptRecord
    from dew.objectives.rl.sessions import Status, Task
    from dew.objectives.rl.sources import PromptSource

    server, ready, said = loading_as_it_draws(
        task(Sampling(temperature=0.0)), lambda: [source.oldest_version(rollout) for rollout in rollouts],
        capacity=128)
    source = PromptSource(server, lambda text, record: 0.0, decode=str, max_new_tokens=96)
    try:
        rollouts = source.submit(Task("both", {"prompt": (1, 2, 3), "record": PromptRecord()}), 2, version=0,
                                 key=jax.random.key(0))
        ready.set()
        sessions = [rollout.result() for rollout in rollouts]
    finally:
        ready.set()
        source.close()
        server.close()
    assert said == [[0, None]]
    assert [session.status for session in sessions] == [Status.TRUNCATED] * 2
    assert [call.version for session in sessions for call in session.calls] == [0, 1]

    server, ready, said = loading_as_it_draws(
        task(Sampling(temperature=0.0), 1024), lambda: server.drawing_version(draw), capacity=1024, chunk=2)
    try:
        draw = server.submit([1 + at % 9 for at in range(800)], 2, key=1)
        ready.set()
        assert draw.result().version == 1
    finally:
        ready.set()
        server.close()
    assert said == [None]


# --- the weights a server draws with ------------------------------------------------------------------------

GREEDY = Sampling(temperature=0, pad_token_id=0)
"""A greedy draw that stops at its budget alone."""


def test_a_server_draws_at_its_tasks_progress_and_at_each_version_it_loads():
    """A server built from a task that draws at a run's progress (a DEX decoder half way through its anneal)
    draws as the task does, and reloaded at another version's as the task at that progress does; one built at
    the run's end serves that end, refusing a run's progress, and a rollout server, which loads each run
    version at its progress, refuses it (ledger 2695)."""
    from dew.inference.rollouts import NativeRolloutServer
    from dew.nn.dex import DifferentialExtension
    from dew.nn.progress import END, Progress

    model = decoder().clone(max_seq_len=128).with_dex(DifferentialExtension(((0, (0, 1)),), anneal_steps=10))
    params = moved(initialized(model), jax.random.key(1), 0.3)
    half, begun = (Progress(jnp.asarray(step, jnp.int32)) for step in (5, 1))

    def at(progress) -> TextGeneration:
        return TextGeneration(model, params, sampling=Sampling(pad_token_id=0), progress=progress)

    requests, drew = [(prompt, 24) for prompt, _ in SHORT[:2]], []
    server = Server.from_task(at(half), slots=2, capacity=128)
    for progress in (half, begun):
        tickets = served(server, requests)
        assert_drawn_alone(tickets, at(progress), requests)
        drew.append([np.asarray(ticket.result().tokens).tolist() for ticket in tickets])
        server.reload(params, begun)
    assert drew[0] != drew[1]
    ended = Server.from_task(at(END), slots=2, capacity=128)
    for refused in (lambda: ended.reload(params, begun), lambda: NativeRolloutServer(ended)):
        with pytest.raises(ValueError):
            refused()


def test_an_interrupt_at_each_point_of_a_rollout_servers_load_leaves_its_weights_and_version_one():
    """An interrupt landing on the main thread at each place in a native rollout server's load, a snapshot's
    reading and placing beside the one served (`Server.prepared`) and its taking its place (`_reloaded`) among
    them, leaves the server on one snapshot whole, the last or the new: the next draw is that version's own,
    under the version the server reports (row 21033's review: one landing past the weights' swap left them
    under the old cache, or the old version's name)."""
    from process_support import an_interrupt_at

    from dew.inference.engine import Engine
    from dew.inference.rollouts import NativeRolloutServer

    lone = TextGeneration(decoder(), initialized(decoder()), sampling=GREEDY)
    snapshots = (lone.variables, jax.tree.map(jnp.negative, lone.variables))
    prompt, budget = SHORT[0]
    drawn = [tuple(drew(lone.bind(weights)(padded(prompt), budget, key=0), budget)[0])
             for weights in snapshots]
    assert drawn[0] != drawn[1]
    server = NativeRolloutServer(Server.from_task(lone, slots=1, capacity=lone.model.max_seq_len))
    try:
        landing, landed, versions = 0, True, []
        while landed:
            asked = server.version + 1
            with an_interrupt_at(landing, NativeRolloutServer.load, Engine.reload, Server.reload,
                                 Server.prepared, Server._reloaded, once=True) as events, contextlib.suppress(
                                     KeyboardInterrupt):
                server.load(snapshots[asked % 2], asked)
            landed = events[0] > landing
            draw = server.submit(prompt, budget, key=0).result(timeout=120)
            assert draw.version == server.version and draw.tokens == drawn[draw.version % 2], landing
            versions.append(draw.version == asked)
            landing += 1
    finally:
        server.close()
    assert len(set(versions)) == 2 and versions[-1], versions


def test_an_interrupt_at_each_point_of_a_requests_withdrawal_leaves_it_withdrawn_or_running():
    """An interrupt landing on the main thread at each place in the withdrawal of a running request
    (`Server.cancel`) and in the step that retires it (`_retired`) leaves the request running, to end with its
    draws, or withdrawn, to end cancelled at a step after; one whose withdrawal returned ends so, its slot
    free, never with its cancellation lost to a step an interrupt cut short (row 21033's review)."""
    from concurrent.futures import CancelledError

    from process_support import an_interrupt_at

    lone = TextGeneration(decoder(), initialized(decoder()), sampling=GREEDY)
    server = Server.from_task(lone, slots=1, capacity=lone.model.max_seq_len)
    prompt, budget = SHORT[0]
    landing, landed, ends = 0, True, set()
    while landed:
        ticket = server.submit(prompt, budget, key=0)
        while not server.occupancy:
            server.step()
        withdrawn = False
        with an_interrupt_at(landing, Server.cancel.__wrapped__, Server._stepped, Server._retired,
                             once=True) as events, contextlib.suppress(KeyboardInterrupt):
            server.cancel(ticket)
            withdrawn = True
            server.step()
        landed = events[0] > landing
        while server.busy:
            server.step()
        assert ticket.done() and not server.occupancy, landing
        cancelled = isinstance(ticket.exception(), CancelledError)
        assert cancelled or not withdrawn, landing
        ends.add(cancelled)
        landing += 1
    assert landing > 2 and True in ends, ends


def test_a_released_server_keeps_no_weight_and_reuses_its_programs_over_the_next():
    """Released, a server holds none of the weights its programs were bound to; handed weights of the same
    shapes, it draws what they draw by the same programs, compiling none. A program bound to weights keeps a
    leaf it never reads its place."""
    from process_support import compiled_while

    from dew.inference.serving_kernel import _bound_weights
    from dew.nn.kernels.options import program

    lone = TextGeneration(decoder(), initialized(decoder()), sampling=GREEDY)
    server = Server.from_task(lone, slots=1, capacity=lone.model.max_seq_len)
    served(server, SHORT[:1])
    programs = set(server.programs.bindings)
    server.release()
    assert programs and not server.programs.bindings
    changed = lone.bind(jax.tree.map(jnp.negative, lone.variables))
    server.reload(changed.variables)
    with compiled_while(Server, "step") as compiled:
        tickets = served(server, SHORT[:1])
    assert set(server.programs.bindings) == programs and not compiled, compiled
    assert_drawn_alone(tickets, changed, SHORT[:1])
    inputs = jnp.arange(12, dtype=jnp.float32).reshape(3, 4)
    first = {"unused": inputs, "weight": jnp.eye(4)}
    ready = program(lambda weights, x: x @ weights["weight"], keep_unused=True).executable(first, inputs)
    for sign in (1, -1):
        bound = _bound_weights(ready, {**first, "weight": sign * first["weight"]})
        np.testing.assert_array_equal(bound(inputs), sign * inputs)


@pytest.mark.parametrize("boxes", [False, True], ids=["arrays", "a draw's boxes"])
def test_a_server_over_weights_its_caller_keeps_reads_their_projections_packed(boxes):
    """A server of weights a caller keeps on the devices, a layer at a time, or a draw's own tree, its leaves
    boxed with their axes' names, holds every projection group its model reads packed, from its start and
    through a reload, beside the caller's arrays, none given up; it draws what the task draws, and the
    reloaded server the same bits."""
    from dew.nn.projections import pending, projection_groups

    model = measured_decoder()
    params = jax.jit(model.init)(jax.random.key(0), jnp.ones((1, 2), jnp.int32))
    bound = TextGeneration(model, params if boxes else nn.unbox(params), sampling=GREEDY)
    kept = jax.tree.leaves(bound.variables)
    assert projection_groups(bound.model, bound.variables)
    server, requests, drawn = Server.from_task(bound, slots=2, capacity=64), SHORT[2:4], []
    for _ in range(2):
        assert not pending(bound.model, server.variables)
        drawn.append(served(server, requests))
        server.reload(bound.variables)
    assert_drawn_alone(drawn[0], bound, requests)
    for first, again in zip(*drawn, strict=True):
        assert_same_generation(again.result(), first.result())
    assert not any(leaf.is_deleted() for leaf in kept)


PACKED_SEEDS = {"kv_shared": 8, "k_eq_v": 8, "output_gate": 8, "gated_streams": 8, "qkvz": 8}
"""Each case's declared draws of the packed layout against the plain one (check 1), sized by `seeds_for` on
an EPYC 7713 (x86-64-v3, the level that needs most) and a 9684X, the decoder's heads 16 wide."""


@attending("reference")
@pytest.mark.parametrize("case", PACKED_SEEDS)
def test_inference_projection_layout_preserves_special_attention_logits(case):
    """The inference layout of a decoder's projections (`inference_projections`, packed) over a decoder that
    shares its last layer's keys and values, reads its values from its keys, gates its attention's output, or
    carries gated streams and an n-gram lookup beside a gated delta net: every logit on par with the plain
    layout's from the plain model in float64 (check 1), the logits whole and each a leaf of its own, so no
    other logit's rounding buys budget for one wrong one's; and unpacked, the weights it was packed from."""
    from model_support import float64_twin

    from dew.nn.projections import inference_projections, projection_groups, unpacked

    streamed = case in ("gated_streams", "qkvz")
    model = CausalTransformer(
        vocab_size=VOCAB, emb_features=32, num_layers=2, num_heads=2, num_kv_heads=1, head_dim=16,
        mlp_features=64, max_seq_len=64, kv_shared_layers=(1,) if case == "kv_shared" else None,
        attention_k_eq_v=case == "k_eq_v", v_norm=case == "k_eq_v", output_gate=case == "output_gate")
    if streamed:
        from dew.nn.engram import Engram
        from dew.nn.hyper_connections import HyperConnections
        from dew.nn.mixers.gated_delta_net import GatedDeltaNetMixer

        mixer = GatedDeltaNetMixer(linear_num_key_heads=2, linear_num_value_heads=4,
                                   linear_key_head_dim=8, linear_value_head_dim=8,
                                   linear_conv_kernel_dim=4, fused_in_proj=case == "qkvz")
        lookup = Engram(layer_ids=(0,), num_embeddings=(), max_ngram_size=2, vocab_size=32, n_heads=2,
                        head_dim=8, compressed_vocab_size=32, ple_conv_kernel_size=2)
        model = model.clone(vocab_size=32, dtype=jnp.bfloat16, mixer=mixer, pre_norms=False, engram=lookup,
                            hyper_connections=HyperConnections(hc_mult=4, head="gated", hc_lowrank=16),
                            final_norm=False)
    init = jax.jit(lambda key, tokens: nn.unbox(model.init(key, tokens)))

    def draw(seed):
        """A seed's weights, their inference layout, packed once as a server packs them, and tokens."""
        tokens = jax.random.randint(jax.random.fold_in(jax.random.key(5), seed), (2, 8), 0, VOCAB)
        variables = init(jax.random.fold_in(jax.random.key(13), seed), tokens)
        return variables, inference_projections(model, variables), tokens

    def logits(module, variables, tokens):
        out = module.apply(variables, tokens)
        return {"logits": out, "each": tuple(out.reshape(-1))}

    original, packed, _ = draw(0)
    if streamed:
        assert {"down_inject_proj", "in_proj_all", "kv_proj"} <= {
            group.packed for group in projection_groups(model, original)}
    jax.tree.map(np.testing.assert_array_equal, unpacked(model, packed), original)
    wide = float64_twin(model)
    assert_as_exact(lambda variables, packed, tokens: logits(model, packed, tokens),
                    dew_path(lambda variables, packed, tokens: logits(model, variables, tokens)), draw,
                    f"{case} packed projections", seeds=PACKED_SEEDS[case],
                    truth_fn=lambda variables, packed, tokens: logits(wide, variables, tokens))


# --- a server's arithmetic, by check 1 ----------------------------------------------------------------------

def measured_decoder(**fields) -> CausalTransformer:
    """The mixed step's decoder: 256 words, 32 wide and two layers, whose scores spread enough to measure."""
    return CausalTransformer(vocab_size=256, emb_features=32, num_layers=2, num_heads=2, mlp_features=64,
                             max_seq_len=64, dtype="float32", **fields)


def measured_task(model: CausalTransformer, sampling: Sampling = GREEDY) -> TextGeneration:
    """A task over `model`'s drawn weights that stops at its budget alone, greedy unless `sampling` says."""
    return TextGeneration(model, initialized(model), sampling=sampling)


THREE = (Served(7), Served(5), Served(9))
ARITHMETIC = {
    "sampled": (lambda: measured_task(measured_decoder(), Sampling(temperature=0.8, top_k=5, pad_token_id=0)),
                {"slots": 3}, THREE, 3, 256),
    "several-steps-over-pages": (lambda: measured_task(measured_decoder()),
                                 {"slots": 3, "cache": PagedKV(page_size=16, pages=12), "decode_steps": 3},
                                 THREE, 8, 64),
    "a-parallel-hybrid": (lambda: measured_task(parallel_hybrid_model(vocab_size=256)),
                          {"slots": 2, "cache": PagedKV(page_size=4, pages=40)},
                          (Served(12), Served(9), Served(12, flipped=(6,))), 8, 128),
    "a-prefill-mesh": (lambda: measured_task(measured_decoder()), {"slots": 3}, THREE, 8, 64),
    "speculative-blocks": (lambda: measured_task(
        measured_decoder(num_nextn_predict_layers=1),
        dataclasses.replace(GREEDY, strategy=Speculative(block=3))), {"slots": 3}, THREE, 8, 64),
    "a-restored-state-in-pieces": (lambda: measured_task(hybrid_model(vocab_size=512, width=64)),
                                   {"slots": 2, "cache": PAGES, "chunk": 3},
                                   (Served(12), Served(12), Served(12, flipped=(9,))), 16, 256),
}
"""The cells of a server's arithmetic (`assert_served_as_exact`), by name: the task, the serving options, the
requests, the tokens each draws and the site's declared seeds, sized paired by `seeds_for`. A served
likelihood is the server's own program's, so the flows hold their draws to the lone task's exactly and these
cells hold the likelihoods over the dimensions that change the server's sums: the cache's layout, a prefill
whole or in pieces, a prefix read or not, one decode step a call or several, a greedy draw or a sampled one
(whose behavior likelihood is held too), a row of attention alone or with a layered or a parallel recurrent
state, a prefill on devices of its own, speculative blocks, and a mesh
(`test_a_server_on_a_mesh_scores_its_draws_as_a_full_forward`). At fewer words, narrower, or with fewer draws
a request, the hybrid's scores leave their paired ratio unresolved. The weights' form (packed, quantized,
adapted, reloaded) is none of them: served and lone run the same weights. A quantized cache, which rounds
every step's attention operands, has cells of its own (`QUANTIZED_CACHES`)."""


@attending("reference")
@pytest.mark.parametrize("cell", [
    "sampled", "several-steps-over-pages", "a-parallel-hybrid",
    pytest.param("a-prefill-mesh", marks=pytest.mark.mesh(devices=3)),
    # Drawn in CI's map tasks, each paying its setup and compiles once.
    pytest.param("speculative-blocks", id="speculative-blocks",
                 marks=pytest.mark.check1_shards(seeds=64, per_task=32)),
    pytest.param("a-restored-state-in-pieces", id="a-restored-state-in-pieces",
                 marks=pytest.mark.check1_shards(seeds=256, per_task=64))])
def test_a_server_scores_its_draws_as_a_full_forward_over_its_arithmetic(cell):
    """Each cell of `ARITHMETIC`: every request draws what the lone task draws, and its likelihoods are on par
    with a full forward's from the float64 twin (check 1), a repeated prompt's from the state and the pages
    the first one's prompt left."""
    bound, serving, requests, budget, seeds = ARITHMETIC[cell]
    if cell == "a-prefill-mesh":
        serving = {**serving, "prefill_mesh": MeshSpec(fsdp=2).build(jax.devices()[1:3])}
    assert_served_as_exact(bound(), requests, f"served arithmetic: {cell}",
                           serving={"capacity": 64, **serving}, budget=budget, seeds=(seeds,) * 2,
                           hits=(0, 8, 16) if cell == "a-restored-state-in-pieces" else None)


QUANTIZED_CACHES = {
    "float8-over-pages": ({"decode_steps": 3, "cache": PagedKV(
        layout=KVCache(quantized="float8_e4m3fn", page_size=4, pages=12), prefix_cache=False)}, THREE, None),
    "int8-over-a-shared-prefix": ({"cache": PagedKV(
        layout=KVCache(quantized="int8", page_size=4, pages=24), prefix_cache=True)},
        (Served(7), Served(5), Served(9, flipped=(4,))), (0, 4, 4)),
}
"""The cells of a server over a quantized cache, by name: its serving options, its requests, served one a
round, and where it keeps a prefix cache, the prompt tokens each round reads from earlier rounds' pages. Each
format's own arithmetic: float8 codes of the keys as given, whose scales a read gathers through each row's
table, three decode steps a call; and int8 codes of keys in the Hadamard rotation, which every query takes, in
pages a later prompt reads where an earlier request wrote them (ledger 6007)."""


@attending("reference")
@pytest.mark.parametrize("cell", [
    pytest.param("float8-over-pages", id="float8-over-pages",
                 marks=pytest.mark.check1_shards(seeds=64, per_task=32)),
    pytest.param("int8-over-a-shared-prefix", id="int8-over-a-shared-prefix",
                 marks=pytest.mark.check1_shards(seeds=128, per_task=32))])
def test_a_server_scores_its_draws_over_a_quantized_cache_as_its_rounding_does(cell, request):
    """Each cell of `QUANTIZED_CACHES`: the server's draws score on par with the decoder's own cached decode
    of them through a cache of the same format, each held to the float64 forward that reads the codes and
    scales its cache held (check 1, followed), over its mark's declared seeds, sized paired by `seeds_for`."""
    serving, requests, hits = QUANTIZED_CACHES[cell]
    assert_served_through_its_cache_as_exact(
        measured_task(measured_decoder()), requests, f"served arithmetic: a quantized cache, {cell}",
        serving={"slots": 2, "capacity": 64, **serving}, budget=8, seeds=marked_seeds(request), hits=hits)



@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("spec", [MeshSpec(tensor=2), MeshSpec(fsdp=2)], ids=["tensor", "fsdp"])
def test_a_paged_server_on_a_mesh_types_its_rows_for_a_gpu_that_splits_their_keys(spec):
    """A server over FP8 pages on a two-device mesh types its rows' states as it starts
    (`serving_kernel.admitted_types`), tracing a prefill whose attention asks the paged selector for an H100's
    launch under the server's mesh, its axis automatic: Rime's paged decode takes the step, and the states
    are typed as on any device. A merge's launch traced under the server's mesh was refused
    (`sharding.per_shard`), so no such server started (row 19910)."""
    from dew.inference.serving_kernel import AdmittedSize, Piece, admitted_types
    from dew.nn.kernels import generation

    model = CausalTransformer(vocab_size=VOCAB, emb_features=128, num_layers=1, num_heads=4, num_kv_heads=2,
                              head_dim=64, mlp_features=128, max_seq_len=4096, dtype="bfloat16")
    bound = placed(TextGeneration(model, initialized(model), sampling=GREEDY), spec.build(jax.devices()[:2]))
    server = Server.from_task(bound, slots=2, capacity=4096, cache=PagedKV(
        layout=KVCache(page_size=64, quantized="float8_e4m3fn")))
    programs = server.programs
    # Inside the server's context, which holds the devices its programs were made for.
    with programs.context(), generation.assumed("sm90"), generation.routes() as routes:
        types = admitted_types(server.model, server.variables, server.pad_id,
                               programs.blank(AdmittedSize(programs.sizes.share, Piece(1))),
                               programs.rows.placement,
                               server.progress)
    assert types == programs.types
    assert {route.kernel for route in routes
            if route.choice is generation.Choice.PAGED_DECODE} == {"rime"}, routes

@pytest.mark.mesh(devices=4)
def test_a_server_on_a_mesh_scores_its_draws_as_a_full_forward():
    """Weights placed on a mesh of FSDP and tensor axes serve on it, the slots and the pool's pages split over
    the row axes, one group of rows per device group, the heads over the tensor axis, four steps a call: over
    weights drawn from each declared seed every row's tokens, length and termination, its behavior
    log-likelihoods (the greedy policy's, exactly zero) and the likelihood arrays' fill past its length are
    the lone single-device call's bit for bit, and its log-likelihoods are as exact as the lone call's (check
    1), truth the float64 model's on the lone call's tokens."""
    mesh = MeshSpec(fsdp=2, tensor=2).build(jax.devices()[:4])
    requests = list(zip(PROMPTS, BUDGETS, strict=True))

    @functools.cache
    def drawn(seed):
        """The lone calls' and the mesh server's rows over the weights `seed` draws."""
        bound = task()
        bound = bound.bind(initialized(bound.model, key=seed))
        over = placed(bound, mesh)
        server = Server.from_task(over, slots=8, capacity=128, admission=8, decode_steps=4,
                                  cache=PagedKV(page_size=16, pages=16))
        tickets = served(server, requests)
        assert_sharded(over.variables["params"], server.mesh)
        assert server.groups == 2 and server.mixed_refusal is None, server.mixed_refusal
        pool = next(leaf for leaf in jax.tree.leaves(server.cache) if leaf.ndim == 4)
        assert np.atleast_1d(pool.sharding.spec[1]).tolist() == [
            axis for axis in BATCH_AXES if server.mesh.shape[axis] > 1]
        alone = [bound(prompt, budget, key=key).host() for key, (prompt, budget) in enumerate(requests)]
        return bound, alone, [ticket.result().host() for ticket in tickets]

    def likelihoods(generations):
        return {"raw": np.concatenate([each.raw_log_probs[0, :each.lengths[0]] for each in generations])}

    @as_given
    def ours(seed):
        _, alone, rows = drawn(int(seed))
        for row, lone in zip(rows, alone, strict=True):
            for field in ("tokens", "lengths", "terminated", "behavior_log_probs"):
                np.testing.assert_array_equal(getattr(row, field), getattr(lone, field))
            np.testing.assert_array_equal(row.raw_log_probs[0, row.lengths[0]:],
                                          lone.raw_log_probs[0, lone.lengths[0]:])
        return likelihoods(rows)

    @as_given
    def truth(seed):
        """The float64 model's raw log-likelihood of each lone row's tokens, teacher-forced."""
        bound, alone, _ = drawn(int(seed))
        picked = []
        with jax.enable_x64(new_val=True):
            model, params = bound.model.clone(dtype=jnp.float64), float64_held(bound.variables)
            for lone in alone:
                end = lone.prompt_width + lone.lengths[0]
                sequence, at = jnp.asarray(lone.tokens[:, :end]), np.arange(lone.prompt_width, end)
                log_probs = jax.nn.log_softmax(model.apply(params, sequence)[0], axis=-1)
                picked.append(np.asarray(log_probs[at - 1, lone.tokens[0, at]]))
        return {"raw": np.concatenate(picked)}

    assert_as_exact(ours, as_given(lambda seed: likelihoods(drawn(int(seed))[1])),
                    lambda seed: (np.int32(seed),), "a server on a mesh", seeds=16, truth_fn=truth)


# --- apart from a server ------------------------------------------------------------------------------------

def test_a_greedy_openai_request_takes_the_truncations_its_argmax_never_runs():
    """A greedy request takes its argmax, which no top-k or min-p truncation moves, so an OpenAI completion
    takes a policy naming them and sends neither; a sampled request, which they would move, is refused, and so
    is a greedy one's repetition penalty. A policy recording its sampler's head, which no remote engine or
    transformers generation config records, is refused by an OpenAI-compatible completion, an Ollama one and
    the config's export alike, before any request (row 17695)."""
    from openai import OpenAI

    from dew.inference.clients import OpenAICompletion, _ollama_budget
    from dew.interop.generation_config import generation_config_of
    from dew.sampling.strategies import Sample

    headed = Sampling(temperature=0.0, head=4)
    with OpenAI(api_key="test") as client:
        completion = OpenAICompletion("a-model", client=client, provider="openai")
        # A plain draw's strategy, named as the client passes it to the policy's active controls.
        greedy = Sampling(strategy=Sample(), temperature=0.0, top_k=5, min_p=0.1, typical_p=0.5)
        fields = completion._parameters({"sampling": greedy})
        sent = {"top_k", "min_p", "typical_p", "extra_body"} & fields.keys()
        assert fields["temperature"] == 0.0 and not sent, fields
        # A sampled request a truncation would move, typical sampling's among them, is refused.
        for refused in (Sampling(temperature=1.0, top_k=5), Sampling(temperature=0.7, typical_p=0.5),
                        Sampling(temperature=0.0, repetition_penalty=1.2), headed):
            with pytest.raises(ValueError):
                completion._parameters({"sampling": refused})
    for refused in (lambda: _ollama_budget(None, 4, None, headed), lambda: generation_config_of(headed)):
        with pytest.raises(ValueError):
            refused()


def test_a_host_tier_keeps_a_digest_it_holds_in_the_slot_that_holds_it():
    """A host tier asked to keep a digest it holds already hands back the slot that holds it, kept most
    recently, so its two slots hold two entries (row 12173: the second slot it took was never freed, and the
    next entry evicted the first)."""
    from dew.inference.pages import HostTier

    tier = HostTier(2)
    first = tier.kept(b"a")
    assert tier.kept(b"a") == first
    tier.kept(b"b")
    assert b"a" in tier and b"b" in tier
    assert tier.kept(b"c") != tier.slot(b"b") and b"a" not in tier


def test_a_servers_programs_are_kept_by_their_admissions_trees():
    """A server keeps a program by its admission as the program reads it: two admissions whose leaves are
    shaped alike, one carrying a prompt's image groups and the other its block groups, or alike but in a
    leaf's dtype, each run their own (row 19396: the second ran the first's executable)."""
    from dew.inference.serving_kernel import Dispatched
    from dew.nn.kernels.options import program

    def weighed(weight, admission):
        scale = 2 if "image_groups" in admission else 3
        return weight * scale + sum(jnp.sum(leaf) for leaf in jax.tree.leaves(admission))

    dispatched = Dispatched(program(weighed), varying=(1,))
    tokens, weight = jnp.ones((2, 4), jnp.int32), jnp.float32(10)
    for name, scale in (("image_groups", 2), ("block_groups", 3)):
        for ids in (tokens, tokens.astype(jnp.int16), tokens + 1):
            admission = {"tokens": ids, name: jnp.zeros((2, 4), jnp.int32)}
            assert float(dispatched(weight, admission)) == 10 * scale + int(jnp.sum(ids))
