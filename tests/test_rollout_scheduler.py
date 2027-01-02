"""The rollout scheduler driving a real `Trainer`: a tiny model trains
through two-turn in-process environments on Dew's own server. A sandboxed
environment that runs past its wall clock on a first attempt is an
infrastructure failure the scheduler retries, and a verifier that returns a
non-finite reward stops the run instead of being retried. One run goes
through every way a rollout leaves its group, spare samples and early
admission included, and resumes from its checkpoint."""

import dataclasses


from dew.inference.serving import Server
from dew.inference.serving_caches import PagedKV
from dew.nn.kv_cache import KVCache


def test_a_server_whose_requests_repeat_prompts_shares_their_pages():
    """A server whose caller says its requests repeat prompts (`Server.from_task`'s `PagedKV(shared=True)`),
    as a served rollout's group of samples does, pages its cache where a server over pages keeps a prefix
    cache and pages pay (`SHARED_PAGES_FROM`'s crossover, the serving benchmark's to hold), so a group's
    samples of one prompt prefill it once (row 5375); one that names no layout pages its rows itself, each
    taking its pages as its draws reach them, and keeps no prefix cache, as prompts no two of which share
    reuse none; a model whose LongRoPE rebuilds a
    crossing request, one whose loop shares a cache its later passes rewrite, which shares no prompt over
    pages, and one whose max_seq_len holds no row in whole pages keep each row's cache whole."""
    from model_support import serving_task

    from dew.inference.serving import PagedRows
    from dew.inference.serving_caches import PAGE_SIZE, SHARED_PAGES_FROM, served_layout
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.rope import LongRopeScaling

    capacity = SHARED_PAGES_FROM
    task = serving_task(capacity=capacity)
    unnamed = Server.from_task(task, slots=2, capacity=capacity)
    assert isinstance(unnamed.rows, PagedRows) and not unnamed.reuses_prefixes
    # Pages a cache names itself are kept below the crossover, as the server lays them.
    named = PagedKV(shared=True, layout=KVCache(page_size=PAGE_SIZE))
    assert served_layout(task, capacity - PAGE_SIZE, named) is not None
    named_server = Server.from_task(task, slots=2, capacity=capacity - PAGE_SIZE, cache=named)
    assert isinstance(named_server.rows, PagedRows)
    server = Server.from_task(task, slots=2, capacity=capacity, cache=PagedKV(shared=True))
    assert server.reuses_prefixes
    prompt = [1 + index % 11 for index in range(PAGE_SIZE + 6)]
    server([prompt, prompt], 2, key=0)
    # The second sample of the prompt read its first page from the first's.
    assert server.prefix_hits == PAGE_SIZE
    # Factors for each of a head's 8 widths' rotated pairs.
    scaling = LongRopeScaling(short_factor=(1.0,) * 4, long_factor=(2.0,) * 4,
                              original_max_position_embeddings=16)
    looped = task.model.clone(loop=Loop(steps=2, shared_cache=True))
    for model in (task.model.clone(rope_scaling=scaling), looped):
        whole = Server.from_task(dataclasses.replace(task, model=model), slots=2, capacity=capacity,
                                 cache=PagedKV(shared=True))
        assert not isinstance(whole.rows, PagedRows) and not whole.reuses_prefixes
    short = Server.from_task(serving_task(capacity=12), slots=2, capacity=8, cache=PagedKV(shared=True))
    assert not isinstance(short.rows, PagedRows)
