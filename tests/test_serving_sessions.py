"""What a server keeps between a conversation's requests: the pages a session owns until it is closed, and the
host tier its pages go to behind the steps and come back from ahead of the request that shares them."""

import numpy as np
import pytest
from model_support import attending, decoder, initialized
from serving_support import assert_same_draws, assert_same_generation, hybrid_model, paged_rows

from dew.inference import TextGeneration
from dew.inference.pages import Pages, Transfers
from dew.inference.serving import DenseKV, PagedKV, Server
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


def test_a_closed_session_leaves_the_prefix_others_read_as_any_prefix():
    """A session whose prompt begins with two pages a request outside it read too, closed: its own pages are
    reclaimed first, and those two stay through three requests that share nothing, read by the next request
    that begins with them."""
    lone = greedy()
    server = serving(lone, pages=12)
    opening = prompt(0)[:8]
    turn(server, lone, [*opening, 1, 2, 3, 4], NAME)
    assert turn(server, lone, [*opening, 9, 9, 9, 9])[0] == 8
    server.close_session(NAME)
    for seed in (1, 2, 3):
        turn(server, lone, prompt(seed))
    assert turn(server, lone, [*opening, 7, 7, 7, 7])[0] == 8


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


def test_a_waiting_requests_prefix_comes_back_while_another_draws():
    """One slot, and a prompt whose pages lie on the host alone submitted behind a request that draws: its
    pages are on the device before its seat, and it draws what it draws alone."""
    lone = greedy()
    server = serving(lone, pages=8, host_pages=24)
    for seed in range(4):
        turn(server, lone, prompt(seed))
    (pool,) = paged_rows(server).pages
    asked = np.asarray(prompt(0), np.int32)
    assert min(pool.shared(asked)) < 0, "the prefix is on the device still"
    server.submit(prompt(5), 12, key=0)
    waiting = server.submit(prompt(0), BUDGET, key=0)
    server.step()
    assert server.queued == 1 and min(pool.shared(asked)) > 0
    server.run()
    assert_same_draws(waiting.result(), lone([prompt(0)], BUDGET, key=0))


def seated(pages: Pages, seed: int, session: str | None = None) -> tuple[int, Transfers]:
    """A request of `prompt(seed)` that holds four pages of `pages` for a step and gives them back, its
    prompt's named: the prompt tokens it read off pages kept before it, and the copies its step owed."""
    asked = np.asarray(prompt(seed), np.int32)
    reserved = pages.reserve(asked, 16, session=session)
    assert reserved is not None
    taken, shared, _, writing = reserved
    owed = pages.drained()
    pages.publish(asked, taken, session=session)
    pages.written(writing)
    pages.release(taken)
    return shared, owed


def test_pages_go_to_the_host_a_call_at_a_time_and_a_hit_on_the_device_copies_none():
    """Requests of four pages over a pool of six and a host tier of eight: the first page reclaimed takes the
    two next to give way along in its call, so their own reclaiming copies nothing; a prefix read back leaves
    its copies on the host, and a request that finds its pages on the device owes no copy either way, though
    the pages it reclaims held other prompts'."""
    pages = Pages(6, 4, prefix_cache=True, host=8, batch=4)
    assert seated(pages, 0) == (0, Transfers())
    _, first = seated(pages, 1)
    assert len(first.spills) == 3
    _, second = seated(pages, 2)
    assert len(second.spills) == 3 and not set(second.spills) & set(first.spills)
    shared, back = seated(pages, 0)
    assert shared == 8 and len(back.uploads) == 2
    assert seated(pages, 0) == (8, Transfers())


def test_a_sleeping_sessions_pages_leave_the_device_first_and_a_closed_ones_leave_no_copy():
    """Two requests' pages in a pool of eight. The session of the first put to sleep, its three pages go to
    the host two a step, no page reclaimed yet; the next request takes them with no copy and leaves the
    second's, and the session's next request reads its own back. Seated before any of them went, the next
    request takes them all the same, ahead of a page idle for longer. Closed instead, they are taken as they
    are, copied nowhere."""
    pages = Pages(8, 4, prefix_cache=True, host=8, batch=2)
    seated(pages, 0, NAME)
    seated(pages, 1)
    pages.asleep(NAME)
    assert [len(pages.drained().spills) for _ in range(3)] == [2, 1, 0]
    assert seated(pages, 2) == (0, Transfers())
    assert seated(pages, 1) == (8, Transfers())
    shared, back = seated(pages, 0, NAME)
    assert shared == 8 and back.uploads

    pages = Pages(8, 4, prefix_cache=True, host=8, batch=2)
    seated(pages, 1)
    seated(pages, 0, NAME)
    pages.asleep(NAME)
    seated(pages, 2)
    shared, back = seated(pages, 1)
    assert shared == 8 and not back.uploads
    shared, back = seated(pages, 0, NAME)
    assert shared == 8 and back.uploads

    pages = Pages(8, 4, prefix_cache=True, host=8, batch=2)
    seated(pages, 0, NAME)
    seated(pages, 1)
    pages.closed(NAME)
    assert seated(pages, 2) == (0, Transfers())
    assert seated(pages, 1) == (8, Transfers())


def test_a_session_is_refused_where_no_page_outlives_its_request():
    """A server whose rows lie whole, or whose pages no later prompt reads, keeps nothing between a session's
    requests and refuses one, and a bound on one; closing one there does nothing."""
    lone = greedy()
    for cache in (DenseKV(), PagedKV(page_size=4, pages=16, prefix_cache=False)):
        server = Server.from_task(lone, slots=1, capacity=64, cache=cache)
        with pytest.raises(ValueError):
            server.submit(prompt(0), BUDGET, key=0, session_id=NAME)
        server.close_session(NAME)
        turn(server, lone, prompt(0))
    with pytest.raises(ValueError):
        PagedKV(session_ttl=0.0)
    with pytest.raises(ValueError):
        Server.from_task(lone, slots=1, capacity=64, cache=PagedKV(prefix_cache=False, session_ttl=60.0))


def test_explicit_session_and_prefix_states_keep_pages_on_short_rows():
    """A session and a hybrid's intermediate states require pages below the automatic crossover."""
    asked = prompt(0)
    for kind, options in (("attention", {"session_ttl": 60.0}),
                          ("hybrid", {"prefix_states": 8, "prefix_state_every": 1})):
        lone = greedy(kind)
        server = Server.from_task(lone, slots=1, capacity=64,
                                  cache=PagedKV(shared=True, page_size=4, **options))
        turn(server, lone, asked, NAME)
        other = [*asked[:4], *prompt(1)[4:]]
        assert turn(server, lone, other, NAME)[0] == 4
