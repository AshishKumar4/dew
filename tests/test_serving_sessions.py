"""What a server keeps between a conversation's requests: the pages a session owns until it is closed, and the
host tier its pages go to behind the steps and come back from ahead of the request that shares them."""

import dataclasses

import numpy as np
import pytest
from model_support import attending, decoder, initialized
from serving_support import assert_same_draws, assert_same_generation, hybrid_model

from dew.inference import TextGeneration
from dew.inference.serving import PagedKV, Server
from dew.inference.serving_sessions import Sessions
from dew.sampling import Sampling

BUDGET = 5
"""The tokens each request draws: after a prompt of twelve its history fills four pages of four, its last draw
fed by no step."""
NAME = "a conversation"


def prompt(seed: int) -> list[int]:
    """Three pages of prompt that share their first token with no other seed's below twelve."""
    return [(seed + 5 * place) % 12 + 1 for place in range(12)]


def greedy(kind: str = "attention") -> TextGeneration:
    """A greedy task over drawn weights: a decoder of attention, or a stack of recurrent layers and one of
    attention (`hybrid`), whose rows keep a state beside their pages."""
    model = hybrid_model() if kind == "hybrid" else decoder().clone(max_seq_len=128)
    return TextGeneration(model, initialized(model), sampling=Sampling(temperature=0.0, pad_token_id=0))


def serving(lone: TextGeneration, pages: int, slots: int = 1, **cache) -> Server:
    """A server of `lone` over a prefix cache of `pages` pages of four."""
    return Server.from_task(lone, slots=slots, capacity=64, cache=PagedKV(
        page_size=4, pages=pages, prefix_cache=True, **cache))


def turn(server: Server, lone: TextGeneration, asked: list[int], session: str | None = None
         ) -> tuple[int, list[int]]:
    """`asked` served alone, drawing what it draws alone: the prompt tokens it read off pages kept before it,
    and its prompt with its draws."""
    before = server.prefix_hits
    ticket = server.submit(asked, BUDGET, key=0, session_id=session)
    server.run()
    assert_same_draws(ticket.result(), lone([asked], BUDGET, key=0))
    return server.prefix_hits - before, np.asarray(ticket.result().tokens)[0].tolist()


@pytest.mark.parametrize("ending", [None, "closed", "expired"], ids=["open", "closed", "expired"])
def test_a_sessions_pages_give_way_after_every_others_until_it_ends(ending):
    """A pool of twelve pages, a conversation's first turn and two other requests filling it, and one more
    that takes four: from the other requests while the conversation's session is open, its next turn reading
    its whole history back; and from the session's own once it is closed (`Server.close_session`), or once it
    went longer with no request than the cache allows (`PagedKV.session_ttl`), the others' prompts then read
    back as deep as any repeat's."""
    lone = greedy()
    server = serving(lone, pages=12, session_ttl=1e-9 if ending == "expired" else None)
    _, history = turn(server, lone, prompt(0), NAME)
    for seed in (1, 2):
        turn(server, lone, prompt(seed))
    if ending == "closed":
        server.close_session(NAME)
    turn(server, lone, prompt(3))
    others = [turn(server, lone, prompt(seed))[0] for seed in (1, 2)]
    continued, _ = turn(server, lone, [*history, 3, 4, 5], NAME)
    if ending is None:
        assert continued == 16 and max(others) < 8, (continued, others)
    else:
        assert continued < 16 and others == [8, 8], (continued, others)


def test_a_session_lapses_by_the_time_between_its_requests():
    """A session bounded at ten seconds, last seen with a request at one: its next, submitted at 51, comes to
    a session that lapsed, and opens one that did not. One submitted within the bound goes on with it, as does
    one that was there all along, whatever a step took; and with no request it lapses past eleven."""
    sessions = Sessions([], ttl=10.0)
    sessions.seen(NAME, 1.0)
    assert sessions.lapsed({NAME: 51.0}, 51.0) == [(NAME, 1.0)]
    assert not sessions.lapsed({NAME: 9.0}, 51.0) and not sessions.lapsed({NAME: 0.5}, 51.0)
    assert not sessions.lapsed({}, 11.0) and sessions.lapsed({}, 11.5) == [(NAME, 1.0)]


@attending("reference")
@pytest.mark.parametrize("asleep", [False, True], ids=["reclaimed", "put-to-sleep"])
@pytest.mark.parametrize("kind", ["attention", "hybrid"])
def test_a_conversation_reads_its_history_back_from_the_host_to_the_bit(kind, asleep):
    """A conversation's pages leave a pool of eight for the host tier, two other requests each taking the
    whole pool, or its session put to sleep first (`Server.sleep_session`): its next turn reads its whole
    history back, its row's recurrent state with it, and generates what it does over pages that never left
    the devices, every field to the bit. One slot, so every step is one program's on both servers."""
    lone = greedy(kind)
    states = {"prefix_states": 12} if kind == "hybrid" else {}
    generations = []
    for server in (serving(lone, pages=64, **states), serving(lone, pages=8, host_pages=24, **states)):
        _, history = turn(server, lone, prompt(0), NAME)
        if asleep:
            server.sleep_session(NAME)
        for seed in (1, 2):
            server.submit([*prompt(seed), *prompt(seed + 4), *prompt(seed)][:32 - BUDGET], BUDGET, key=0)
            server.run()
        before = server.prefix_hits
        ticket = server.submit([*history, 3, 4, 5], BUDGET, key=0, session_id=NAME)
        server.run()
        assert server.prefix_hits - before == 16
        generations.append(ticket.result())
    assert_same_generation(*generations)


def test_a_conversations_next_turn_computes_the_rest_of_its_prompt_in_one_piece():
    """A hybrid's second turn starts from the state its first one's prompt left, past which the finished
    history holds a page no other prompt read. It keeps no state at that page's end (`Pages.parting`),
    which would cut its prompt in two: its first token comes in as many steps as that of a prompt
    sharing nothing."""
    lone = greedy("hybrid")
    server = serving(lone, pages=64, prefix_states=8)
    _, history = turn(server, lone, [*prompt(0), 3])

    def steps(asked: list[int]) -> int:
        """The steps `asked` waits for its first token."""
        ticket, waited = server.submit(asked, BUDGET, key=0), 0
        while not ticket.tokens:
            server.step()
            waited += 1
        server.run()
        return waited

    before = server.prefix_hits
    assert steps([*history, 3, 4, 5]) == steps([12, 11, *history[2:], 3, 4, 5])
    assert server.prefix_hits - before == 12


def test_a_native_rollout_servers_session_keeps_its_pages_until_it_closes():
    """A rollout server over Dew's own draws a session's calls as the server does: the conversation's pages
    outlive every other request's until it is closed, when they give way first. A server of no prefix cache
    draws the same and keeps none."""
    from dew.inference import NativeRolloutServer

    lone = dataclasses.replace(greedy(), sampling=Sampling(temperature=1.0, pad_token_id=0))

    def drawn(server: Server, closes: bool) -> tuple[list, int]:
        rollouts = NativeRolloutServer(server)
        try:
            def draw(asked, **session):
                return rollouts.submit(asked, BUDGET, key=0, **session).result(timeout=120).tokens

            first = draw(prompt(0), session_id=NAME)
            others = [draw(prompt(seed)) for seed in (1, 2)]
            if closes:
                rollouts.close_session(NAME)
            others.append(draw(prompt(3)))
            before = server.prefix_hits
            again = draw([*prompt(0), *first, 3, 4, 5], session_id=NAME)
            return [first, *others, again], server.prefix_hits - before
        finally:
            rollouts.close()

    kept, hits = drawn(serving(lone, pages=12), closes=False)
    closed, missed = drawn(serving(lone, pages=12), closes=True)
    dense, none = drawn(Server.from_task(lone, slots=1, capacity=64), closes=True)
    assert kept == closed == dense and hits == 16 and missed < 16 and none == 0, (hits, missed, none)
