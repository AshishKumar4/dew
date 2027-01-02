"""A served request draws what the same request draws alone.

A server keeps a resident cache and moves rows in and out of it. Each flow here (`serving_support.Flow`) is
one server and what comes to it, over a task whose draws hang on every state it reads: prompts in pieces,
prefixes read from pages, blocks verified beside prompts, rows that outgrow their pool, weights on a mesh. The
likelihoods are held to a full forward's by check 1, over each arithmetic a server's steps run.
"""

import dataclasses
import functools
import threading

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_arithmetic import float64_held
from map_judge import marked_seeds
from model_support import attending, decoder, initialized, serving_task as task
from reference_error import as_given, assert_as_exact, assert_computes_the_oracle
from serving_support import (
    BUDGETS,
    PROMPTS,
    Flow,
    Served,
    assert_drawn_alone,
    assert_flows,
    assert_served_as_exact,
    assert_served_through_its_cache_as_exact,
    drew,
    flow_task,
    hybrid_model,
    narrowing,
    parallel_hybrid_model,
    placed,
    served,
    stepped,
    submitted,
)
from sharded import assert_sharded

from dew.inference import TextGeneration
from dew.inference.serving import DenseKV, PagedKV, Server
from dew.mesh import BATCH_AXES
from dew.nn.backbones.causal_transformer import CausalTransformer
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
ONE_SLOT = {"slots": 1, "admission": 1}
SCANNED = {"layer_scan": "scanned"}
"""A flow's layers stacked, against each request's own draw, whose layers run apart (`drawn_alone`)."""
FLOWS = {
    # Speculative rows: prompts in pieces, prefixes read from pages, or both, as a whole prefill leaves its
    # drafter's keys and states.
    "pieces": Flow("depths", PREFIXED, {"chunk": 3}, idle=4, prepared=True),
    "prefix": Flow("depths", PREFIXED, {"cache": PAGES}, hits=28, chosen=SCANNED),
    "recurrent prefix": Flow("hybrid depths", PREFIXED, {"cache": PAGES, "chunk": 5}, hits=20, idle=3,
                             prepared=True),
    "loop prefix": Flow("loop", PREFIXED, {"cache": PAGES, "chunk": 5}, hits=32),
    # A drafter's window ring beside paged layers: each row's own, admitted a few rows at a time, read by a
    # prefix's rows from the state its prompt left, and sent to the host and back.
    "ring drafter": Flow("ring drafter", PREFIXED, {"cache": PAGES, "chunk": 5}, admission=1, hits=24,
                         prepared=True),
    "ring drafter, spilled": Flow("ring drafter", states(TWELVE, (1,), ()), {"cache": held(
        8, prefix_states=1, host_pages=6)}, hits=(0, 0, 8), **ONE_SLOT),
    # Prompts prefilled on a mesh of their own, a piece that begins with a page writing behind it.
    "apart": Flow("depths", PREFIXED, {"cache": PAGES, "chunk": 4}, apart=True, hits=28, chosen=SCANNED),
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
    # Prompts of unlike lengths laid end to end, two lanes of one in a step, over whole rows; and over pages,
    # whose prompts name the pages one before them writes in that step, and which their draws outgrow. Each
    # draw reads its row's whole history, which its lanes write (row 20221).
    "lanes, launched": Flow("wide", (LANES,), {"cache": DenseKV(), **IN_LANES}, target="sm90"),
    "lanes, loop passes": Flow("wide loop", (UNLIKE,), {"cache": DenseKV(), **IN_LANES}, target="sm90"),
    "shorter than a lane": Flow("wide", (UNLIKE,), {"cache": DenseKV(), "chunk": 16, **IN_LANES},
                                target="sm90", prepared=True),
    "lanes over pages, launched": Flow("wide", (CROSSING,), {"cache": PagedKV(
        page_size=16, pages=10, prefix_cache=True), **IN_LANES}, hits=192, preempts=True, target="sm90"),
    # Rows that draft: a prompt's lanes hand its depths' states on in one step, and its slot keeps the last's.
    "lanes drafted, launched": Flow("wide depths", (laned((104, 12), (72, 10), (8, 10), (66, 10)),), {
        "cache": PagedKV(page_size=16, pages=10, prefix_cache=True), **IN_LANES}, preempts=True,
        target="sm90"),
    # Rows of a recurrent state, which each lane of a prompt hands the next, and the last its row; and over
    # pages, a later prompt going on in lanes from the state one before it left at a page's end, and its rows
    # outgrowing them.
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
    "seated as preempted": Flow("depths", tuple((((1, 2, 3, 4), 14), ((5, 6, 7, 8, 9, 1)[:length], 14))
                                                for length in range(1, 7)),
                                {"cache": unshared(26, page_size=1)}, slots=3, preempts=True),
    # A recurrent state kept beside a prefix's pages: where one is kept, by which prompt, and on the host.
    "states": Flow("hybrid", states(TWELVE, (), (9,), (1,), (), (6,)), {"cache": PAGES},
                   hits=(0, 8, 16, 16, 24, 24), chosen=SCANNED),
    # Kept where a prompt parts from the one before it, for each after it.
    "states where prompts part": Flow("hybrid", tuple((asked,) for asked in ASKED), {"cache": PAGES},
                                      hits=(0, 0, 12, 24)),
    "state evicted": Flow("hybrid", states(TWELVE, (1,), ()), {"cache": held(8, prefix_states=1)},
                          hits=(0, 0, 0), **ONE_SLOT),
    "state without its pages": Flow(
        "hybrid", (*states(NINE), *states(TWELVE, (0,), (0, 1))[1:], *states(NINE)),
        {"cache": held(8, prefix_states=4, host_pages=1)}, hits=(0, 0, 0, 0), **ONE_SLOT),
    "pages from the host": Flow("hybrid", states(TWELVE, (0,), ()), {"cache": held(
        6, prefix_states=4, host_pages=8)}, hits=(0, 0, 8), **ONE_SLOT),
    # What the weights and the cache are held as.
    "int8 weights": Flow("int8", (SHORT,)), "fp8 weights": Flow("fp8", (SHORT,)),
    "past the default cache": Flow("context", (SHORT,)),
    "offloaded": Flow("hybrid", (SHORT,), {"cache": DenseKV(KVCache(offloaded=True))}, chosen=SCANNED),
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


def test_a_float64_models_server_reports_raw_likelihoods_at_their_own_width():
    """A float64 decoder's server gives each drawn token the raw likelihood its lone call gives it, to fp64's
    roundings, and an empty answer's in the same dtype."""
    with jax.enable_x64(new_val=True):
        narrow = task(Sampling(temperature=0.0))
        wide = dataclasses.replace(narrow, model=narrow.model.clone(dtype=jnp.float64),
                                   variables=float64_held(narrow.variables))
        lone = wide([[1, 2, 3]], 6, key=0).host()
        drew, empty = (ticket.result().host() for ticket in served(
            Server.from_task(wide, slots=2, capacity=64), [((1, 2, 3), 6), ((1, 2, 3), 0)]))
    assert drew.raw_log_probs.dtype == empty.raw_log_probs.dtype == np.float64
    np.testing.assert_array_equal(drew.tokens, lone.tokens)
    assert_computes_the_oracle(drew.raw_log_probs, lone.raw_log_probs, "a float64 server's raw likelihoods",
                               roundings=1024)


def test_a_rollout_server_refuses_a_task_that_draws_several_continuations():
    """A rollout's draw holds one continuation, so a task of two is refused as the server takes it."""
    from dew.inference.rollouts import NativeRolloutServer

    several = dataclasses.replace(task(Sampling(temperature=0.0)), n=2)
    with pytest.raises(ValueError):
        NativeRolloutServer(Server.from_task(several, slots=2, capacity=64))


# --- apart from a server ------------------------------------------------------------------------------------
