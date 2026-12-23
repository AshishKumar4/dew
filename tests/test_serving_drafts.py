"""What a server of speculative rows shares with one of sampled rows: prompts in pieces, reused prefixes, a
prefill mesh, weights reloaded under rows that run, and blocks as deep as each row's drafts have paid for."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from model_support import decoder, initialized
from serving_support import admission_bytes, assert_drawn_alone, assert_same_draws, served, submitted
from test_serving import hybrid_model
from test_speculative import longrope_drafter

from dew.inference import TextGeneration
from dew.inference.serving import Server
from dew.inference.serving_caches import PagedKV
from dew.sampling import Sampling, Speculative

PAGES = PagedKV(page_size=4, pages=40, prefix_cache=True)
"""Pages of four prompt tokens, shared."""
SHARED = [1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3]
"""Three pages of prompt the requests begin with."""


def drawn_weights(model, key: int = 0):
    """`model`'s drawn weights, over more tokens than it has prediction depths."""
    return initialized(model, jnp.ones((1, 4), jnp.int32), key=key)


def drafting(kind: str, temperature: float = 1.0, stop: int | None = None, **plan) -> TextGeneration:
    """A task drawing speculative blocks over drawn weights: a decoder with two prediction depths (`depths`),
    a stack of recurrent and attention layers with one (`hybrid`), a block drafter's (`drafter`), or a loop
    drafting with its first passes (`loop`), of recurrent and attention layers too (`looped-hybrid`).
    Sampled, its draws hang on what the drafter proposes: a drafter reading one wrong key draws other
    tokens. `stop` ends a row."""
    from dew.nn.backbones.decoder_stack import Loop

    if kind in ("loop", "looped-hybrid"):
        held = decoder().clone(max_seq_len=128) if kind == "loop" else hybrid_model()
        model = held.clone(loop=Loop(3, step_norm=False))
        plan = {"draft_passes": 2, **plan}
    elif kind == "drafter":
        model = longrope_drafter().clone(rope_scaling=None)
    elif kind == "hybrid":
        model = hybrid_model().clone(num_nextn_predict_layers=1)
    else:
        model = decoder().clone(max_seq_len=128, num_nextn_predict_layers=2)
    return TextGeneration(model, drawn_weights(model), sampling=Sampling(
        temperature=temperature, eos_token_ids=stop, pad_token_id=0,
        strategy=Speculative(**{"block": 3, **plan})))


@pytest.mark.parametrize("kind, options, hits", [
    ("depths", {"chunk": 3}, 0),
    ("depths", {"cache": PAGES}, 28),
    ("depths", {"cache": PAGES, "chunk": 5, "decode_steps": 2}, 28),
    ("hybrid", {"cache": PAGES, "chunk": 5}, 12),
    ("loop", {"cache": PAGES, "chunk": 5}, 32),
    ("drafter", {"cache": PAGES, "chunk": 5}, 32),
], ids=["pieces", "prefix", "prefix-in-pieces", "recurrent-prefix", "loop-prefix", "drafter-prefix"])
def test_speculative_rows_prefill_in_pieces_and_after_prefixes_as_a_lone_call(kind, options, hits):
    """A prompt prefilled a few tokens a step, after pages an earlier prompt left, or both, draws what the
    lone call draws, its drafter reading every token's keys and states as a whole prefill leaves them. A depth
    holds token `t` past `t - 1`'s place, so a page's last keys at each depth are the tokens after it: two
    prompts that part right after a page share up to the page before, where a sampled row, a loop's drafts or
    a block drafter's windows, which hold each token at its own place, share it; and a stack that keeps a
    recurrent state reads a prefix as deep as one was kept, its drafter's last states among it."""
    lone = drafting(kind)
    server = Server.from_task(lone, slots=4, capacity=64, admission=2, **options)
    first = [([*SHARED, 4, 5, 6], 9)]
    after = [([*SHARED, 4, 5, 7, 8], 7), ([*SHARED, 9], 12), (SHARED, 5)]
    tickets = served(server, first) + served(server, after, first=1)
    assert server.prefix_hits == hits
    assert_drawn_alone(tickets, lone, first + after)


@pytest.mark.parametrize("kind, options, alone", [
    ("depths", {"chunk": 3}, 3), ("hybrid", {"chunk": 3}, 3),
    ("depths", {"cache": PAGES, "chunk": 4, "decode_steps": 2}, 2),
    ("hybrid", {"cache": PAGES}, 1), ("hybrid", {"cache": PAGES, "chunk": 5}, 2),
], ids=["dense", "recurrent", "paged", "kept-states", "kept-states-in-pieces"])
def test_pieces_that_end_no_prompt_run_no_block_where_no_row_draws(kind, options, alone):
    """Two prompts of 14 and 11 tokens prefilled a few tokens a step into a server of no other row: the steps
    before the shorter's last piece run the pieces and no iteration (`Server.steps` counts none), a drafter's
    and a recurrent layer's states going on from piece to piece, and each request draws what the lone call
    draws. A row that keeps its state at its prompt's last page boundary ends a piece there, whatever the
    pieces' length. `Server.prepare` compiled every one of those steps, so none compiles."""
    from process_support import compiled_while

    lone = drafting(kind)
    requests = [([*SHARED, 4, 5], 9), ([9, 8, 7, 6, 5, 4, 3, 2, 1, 2, 3], 12)]
    server = Server.from_task(lone, slots=3, capacity=64, admission=2, **options)
    server.prepare([len(prompt) for prompt, _ in requests])
    tickets = submitted(server, requests)
    with compiled_while(Server, "step") as compiled:
        for _ in range(alone):
            server.step()
        assert server.steps == 0 and not any(ticket.tokens for ticket in tickets)
        server.step()
        assert server.steps == server.decode_steps
        server.run()
    assert not compiled, compiled
    assert_drawn_alone(tickets, lone, requests)


def test_pieces_that_end_no_prompt_are_admitted_by_the_room_their_own_step_takes():
    """A prompt's first piece, on a device a byte short of the step that drafts and verifies beside it, and
    with room for the one that runs it alone: the server runs it whole, no iteration after it, where it was
    priced by the step it does not run and cut shorter. The rest prefills once the device has room, and the
    request draws what the lone call draws."""
    from dew.training.ahead import stand_in_gpus

    lone, chunk = drafting("depths"), 5
    prompt, options = [*SHARED, 4, 5], {"slots": 2, "capacity": 64, "cache": PAGES, "chunk": chunk}
    whole = Server.from_task(lone, **options)
    iterating, alone = (admission_bytes(whole, 1, chunk, alone=held) for held in (False, True))
    assert alone < iterating
    with stand_in_gpus(jax.devices()[:1], iterating - 1, share=1.0):
        server = Server.from_task(lone, **options)
        tickets = submitted(server, [(prompt, 9)])
        server.step()
        assert server.occupancy == 1 and server.steps == 0

    def steps_to_draw(server, ticket) -> int:
        """The steps `server` takes until `ticket`'s first token is read."""
        taken = 0
        while not ticket.tokens:
            server.step()
            taken += 1
        return taken

    # As many pieces as where the device has room for every step: the first was not cut.
    assert 1 + steps_to_draw(server, tickets[0]) == steps_to_draw(whole, *submitted(whole, [(prompt, 9)]))
    server.run()
    assert_drawn_alone(tickets, lone, [(prompt, 9)])


def test_pieces_alone_are_one_program_whatever_the_blocks_they_run_beside_none_of():
    """A server whose rows draft as deep as pays, prepared for a prompt it prefills in pieces: the step that
    runs pieces alone feeds no block, and compiles once for each size of them, not once for each width a
    block may have."""
    lone = drafting("depths", block=6, price=0.4)
    server = Server.from_task(lone, slots=2, capacity=64, admission=1, chunk=3)
    server.prepare([14])
    admits = server.programs.over.admits
    alone = {held for size, compiled in admits.items() if size.alone for held in compiled}
    beside = {held for size, compiled in admits.items() if not size.alone for held in compiled}
    assert alone == {server.sizes.whole} and len(beside) > 1


def test_a_server_prepares_the_piece_after_shared_pages_its_drafters_depths_reach_back_in():
    """A prompt prefilled two tokens a piece after the pages it shares: its first piece runs the tokens its
    two prediction depths reach past those pages too, three of them, whatever `chunk` asks. `Server.prepare`
    compiled every step it takes, and it draws what the lone call draws."""
    from process_support import compiled_while

    lone = drafting("depths")
    server = Server.from_task(lone, slots=2, capacity=64, admission=1, cache=PAGES, chunk=2)
    requests = [([*SHARED, 4, 5, 6], 5), ([*SHARED, 4, 5, 7, 8], 5)]
    server.prepare([len(prompt) for prompt, _ in requests])
    with compiled_while(Server, "step") as compiled:
        tickets = [ticket for key, request in enumerate(requests)
                   for ticket in served(server, [request], first=key)]
    assert server.prefix_hits and not compiled, compiled
    assert_drawn_alone(tickets, lone, requests)


def test_a_prompt_continuing_a_row_its_draft_stopped_draws_as_one_no_state_was_kept_for():
    """Rows of a looped stack of recurrent and attention layers, some ended by a stop their verify accepted
    among a block's candidates, others by one drawn after them: a finished row's state is kept as its history
    without its last token leaves it, as a sampled row's is, so a prompt that goes on from the row reads that
    state and then the stop, and draws what a server keeping nothing draws. A state that had read the stop
    would read it twice."""
    talk = drafting("looped-hybrid", stop=5)

    def serving(**kept) -> Server:
        # Pages of one token, so every history ends at a page's end, where a state is kept.
        return Server.from_task(talk, slots=4, capacity=64, cache=PagedKV(page_size=1, pages=256, **kept))

    kept, plain = serving(prefix_cache=True, prefix_states=64), serving(prefix_cache=False)
    prompts = [([1 + index % 9, 2 + index // 9, 3, 4], 24) for index in range(12)]
    histories = [np.asarray(ticket.result().tokens)[0].tolist() for ticket in served(kept, prompts)]
    ended = [held[:held.index(5, 4) + 1] for held in histories if 5 in held[4:]]
    assert len(ended) > 4 and not kept.prefix_hits
    again = [([*held, 6, 7], 8) for held in ended]
    for ours, theirs in zip(served(kept, again, first=50), served(plain, again, first=50), strict=True):
        assert_same_draws(ours.result(), theirs.result())
    assert kept.prefix_hits >= sum(len(held) - 1 for held in ended)


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("options", [{}, {"cache": PAGES, "chunk": 5}], ids=["dense", "paged-in-pieces"])
def test_speculative_rows_of_a_mesh_verify_beside_the_prompts_their_groups_admit(options):
    """A server whose slots split over two devices, a group of rows each (row 19415): its rows' blocks are
    verified and its prompts prefilled in one forward, the groups holding unlike rows and prompts at once,
    whole or in pieces over their own parts of a pool; every request draws what the lone call draws."""
    from jax.sharding import NamedSharding, PartitionSpec

    from dew.training import MeshSpec

    lone = drafting("depths")
    mesh = MeshSpec().build(jax.devices()[:2])
    placed = lone.bind(jax.device_put(lone.variables, NamedSharding(mesh, PartitionSpec())))
    requests = [([*SHARED, 4], 9), ([5, 6], 7), ([7, 8, 9, 1, 2], 11), ([*SHARED, 5, 6, 7], 6), ([3], 12)]
    server = Server.from_task(placed, slots=4, capacity=64, admission=2, **options)
    assert server.groups == 2 and server.mixed_refusal is None, server.mixed_refusal
    assert_drawn_alone(served(server, requests), lone, requests)


def test_speculative_rows_over_pages_prefill_in_pieces_of_a_token():
    """Prompts of speculative rows over pages no prompt shares, prefilled a token a step as their server's
    `chunk` asks (row 19438: every piece ran three, a token and those two prediction depths read past it),
    draw what the lone call draws, each piece's drafter going on from the states the last one left."""
    lone = drafting("depths")
    server = Server.from_task(lone, slots=2, capacity=64, chunk=1,
                              cache=PagedKV(page_size=4, pages=32, prefix_cache=False))
    requests = [([*SHARED, 4], 9), ([5, 6], 7)]
    tickets = served(server, requests)
    assert {call.size.piece.width for call in server.programs.calls.values() if call.size is not None} == {1}
    assert_drawn_alone(tickets, lone, requests)


@pytest.mark.mesh(devices=3)
@pytest.mark.parametrize("kind, options", [
    ("depths", {}), ("depths", {"chunk": 5}), ("depths", {"cache": PAGES}),
    ("depths", {"cache": PAGES, "chunk": 5}),
    # A piece that begins with a page, whose drafter's depths write behind it, in the page before.
    ("depths", {"cache": PAGES, "chunk": 4}), ("hybrid", {"cache": PAGES, "chunk": 5}),
    ("loop", {"cache": PAGES, "chunk": 5}), ("drafter", {"cache": PAGES}),
    ("sampled", {"chunk": 5}), ("sampled", {"cache": PAGES, "chunk": 3}),
    ("sampled-hybrid", {"cache": PAGES, "chunk": 5}),
], ids=lambda given: given if isinstance(given, str) else "-".join(
    f"{name}{value if isinstance(value, int) else ''}" for name, value in sorted(given.items())) or "whole")
def test_rows_prefilled_on_a_mesh_of_their_own_go_on_from_their_pieces_and_prefixes(kind, options):
    """Prompts prefilled on two devices of their own whole, in pieces, after pages an earlier prompt left on
    the decoding device, or both (row 19439: refused): each piece goes on from the keys, the recurrent states
    and the drafter's states its row holds there and hands back its own, prompts seated together that share
    pages among them, and every request draws what the lone call draws."""
    from dew.training import MeshSpec

    lone = drafting({"sampled": "depths", "sampled-hybrid": "hybrid"}.get(kind, kind))
    if kind.startswith("sampled"):
        lone = dataclasses.replace(lone, sampling=Sampling(temperature=1.0, pad_token_id=0))
    server = Server.from_task(lone, slots=4, capacity=64, admission=2, **options,
                              prefill_mesh=MeshSpec(fsdp=2).build(jax.devices()[1:3]))
    first = [([*SHARED, 4, 5, 6], 9)]
    after = [([*SHARED, 4, 5, 7, 8], 7), ([*SHARED, 9], 12), (SHARED, 5), ([*SHARED, 9], 6)]
    tickets = served(server, first) + served(server, after, first=1)
    assert bool(server.prefix_hits) == ("cache" in options)
    assert_drawn_alone(tickets, lone, first + after)


@pytest.mark.parametrize("options", [{}, {"cache": PAGES, "chunk": 5}], ids=["dense", "paged-in-pieces"])
@pytest.mark.parametrize("kind", ["sampled", "depths"])
def test_a_reload_under_running_rows_draws_on_as_the_new_weights_read_all_before(kind, options):
    """Weights reloaded as rows draw, one of them still waiting for a slot: the tokens read before are the old
    weights' greedy walk, and every one after the walk the new weights take from the prompt and those tokens,
    as a call given them all as its prompt walks. A row that went on over keys, states or scores of the old
    weights would leave that walk."""
    old = drafting("depths", temperature=0.0)
    if kind == "sampled":
        old = dataclasses.replace(old, sampling=Sampling(temperature=0.0))
    new = old.bind(drawn_weights(old.model, key=1))
    requests = [([*SHARED, 4, 5, 6], 20), ([*SHARED, 9], 24), ([5, 6], 16)]
    server = Server.from_task(old, slots=2, capacity=64, admission=2, **options)
    tickets = submitted(server, requests)
    # Until the first prompt draws, each step that takes a piece of it compiled before the next step looks.
    while not tickets[0].tokens:
        server.step()
        if server.programs.behind is not None:
            server.programs.behind[1].result()
    server.reload(new.variables)
    before = [list(ticket.tokens) for ticket in tickets]
    # Over shared pages the second prompt waits for the first one's, and the third takes its slot.
    assert sum(map(bool, before)) == 2
    server.run()
    for ticket, held, (prompt, budget) in zip(tickets, before, requests, strict=True):
        drawn = np.asarray(ticket.result().tokens)[0, len(prompt):].tolist()
        walked = [] if not held else np.asarray(
            old([prompt], len(held), key=0).tokens)[0, len(prompt):].tolist()
        assert drawn[:len(held)] == walked
        on = np.asarray(new([[*prompt, *held]], budget - len(held), key=0).tokens)[0]
        assert drawn[len(held):] == on[len(prompt) + len(held):].tolist()


@pytest.mark.parametrize("decode_steps, cache", [
    (1, None), (3, PagedKV(page_size=4, pages=12, prefix_cache=False))], ids=["dense", "tight-pages"])
def test_a_priced_draft_deepens_as_it_pays_and_draws_the_same_at_any_width(decode_steps, cache):
    """Rows whose untrained depths draft what the target seldom keeps, each drafting as deep as its own kept
    candidates pay for (`Speculative.price`): the server's steps narrow as its deepest row does, and every
    request draws what the lone call draws, whose every block is as wide as the plan's, beside whatever rows
    and through a preemption."""
    lone = drafting("depths", block=6, price=0.4)
    requests = [([*SHARED, 4, 5, 6], 24), ([9, 8], 30), ([5, 6, 7, 1], 20)]
    server = Server.from_task(lone, slots=3, capacity=64, decode_steps=decode_steps,
                              **({} if cache is None else {"cache": cache}))
    server.prepare([len(prompt) for prompt, _ in requests])
    tickets = served(server, requests)
    assert bool(server.preempted) == (cache is not None)
    assert_drawn_alone(tickets, lone, requests)
    if decode_steps == 1:
        # The steps that admit prompts beside the rows among them (row 19427).
        admitting = [call.size is not None for call in server.programs.calls.values()
                     if (call.placement.width or 6) < 6]
        assert True in admitting and False in admitting


def test_a_draft_pays_deeper_the_more_of_it_is_kept_and_the_less_a_token_costs():
    """A row that kept every candidate drafts its whole block at a price below a token's worth, one that kept
    none feeds its first token alone, and a free draft is always worth its block; and a server that times
    its steps prices a further token at its share of a step's time, its rows drawing over a full cache as they
    are timed, each drafting as many tokens as the step is wide in every block of it (row 19706), and writing
    none of the pages a prompt left, refuses to while a request runs or once released, and draws as before; a
    step whose device checks fail raises (row 19654: both steps' rows drafted a fresh row's two, and the
    failed check went unread)."""
    from jax.experimental import checkify

    from dew.inference.serving_kernel import joined
    from dew.nn.kv_cache import CURSOR, leaf_name
    from dew.sampling.strategies import draft_depth

    plan = Speculative(block=5, price=0.3)
    kept, tested = np.array([40.0, 0.0, 20.0]), np.array([40.0, 40.0, 40.0])
    whole, none, half = np.asarray(draft_depth(kept, tested, plan))
    assert whole == 5 and none == 1 and 1 < half < 5
    dear = np.asarray(draft_depth(kept, tested, dataclasses.replace(plan, price=0.9)))
    assert dear[2] < half
    assert (np.asarray(draft_depth(kept, tested, dataclasses.replace(plan, price=0.0))) == 5).all()
    lone, requests = drafting("depths", price=0.3), [(SHARED, 9)]
    server = Server.from_task(lone, slots=2, capacity=64,
                              cache=PagedKV(page_size=1, pages=60, prefix_cache=True))
    # Two prompts of 40 tokens over 60 pages: the second's begin where the first's end, over the pool's last.
    prompts = np.random.default_rng(0).integers(1, 10, (2, 40)).tolist()
    for prompt in prompts:
        served(server, [(prompt, 2)])
    kept, hits = [(prompts[1], 16)], server.prefix_hits

    def timed_depths(server) -> dict[int, list]:
        """The tokens each row drafts in every block of the steps `server` times, by the steps' width."""
        ran, depths = server.programs.run, {}

        def watched(call, variables, resident, carried):
            first = np.array(joined(resident, carried).decoder.acceptance)[None]
            failed, (*state, draws) = ran(call, variables, resident, carried)
            blocks = np.concatenate([first, np.asarray(draws.acceptance)[:-1]])
            depths[call.placement.width or 3] = blocks[..., 2].tolist()
            return failed, (*state, draws)

        server.programs.run = watched
        server.draft_price()
        server.programs.run = ran
        return depths

    assert timed_depths(server) == {1: [[1, 1]], 3: [[3, 3]]}
    # Two blocks a step, the second as deep as the first, at a price that pays for no draft.
    costly = Server.from_task(drafting("depths", price=1.2), slots=1, capacity=64, decode_steps=2)
    assert timed_depths(costly) == {1: [[1], [1]], 3: [[3], [3]]}
    cache = joined(server._resident, server._carried).decoder.cache
    # Each row's furthest: a prediction depth's cache holds a token fewer.
    reached = np.max([np.reshape(leaf, (-1, 2)).max(0) for path, leaf in
                      jax.tree_util.tree_leaves_with_path(cache) if leaf_name(path) == CURSOR], axis=0)
    assert (reached > 64 - server.sizes.written).all(), reached
    assert_drawn_alone(served(server, kept), lone, kept)
    assert server.prefix_hits > hits
    timed, took = server.programs.seconds, {1: 1.0, server.sizes.block: 1.5}

    def stated(held, variables, resident, carried):
        return took[held.tokens], resident, carried, checkify.checkify(int)()[0]

    server.programs.seconds = stated
    assert server.draft_price() == 0.25  # Two tokens past the first add half a step.
    server.programs.seconds = timed
    server.reload(jax.tree.map(lambda leaf: leaf * jnp.nan, lone.variables))
    with pytest.raises(checkify.JaxRuntimeError):
        server.draft_price()
    assert server.released
    server.reload(lone.variables)
    tickets = submitted(server, requests)
    with pytest.raises(ValueError):
        server.draft_price()
    server.run()
    assert_drawn_alone(tickets, lone, requests)
    server.release()
    with pytest.raises(ValueError):
        server.draft_price()
