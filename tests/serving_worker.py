"""One process of a pool serving text through one `Server` over a mesh that spans the pool, driven by
tests/test_serving.py's test_a_server_over_a_pool_draws_what_each_request_draws_alone. It records what it
drew into --out and asserts nothing, so the invariants stay in the test that reads the file back.
"""

from __future__ import annotations

from process_support import serve_mode, worker_parser

PROMPTS = ("12", "5", "1234567", "98", "321", "4444", "70", "123412341234", "12341234", "1234123412")
"""The pool's prompts, a request of every width among them, the last three sharing pages of their prefix."""
BUDGETS = (5, 9, 3, 2, 7, 4, 6, 12, 5, 3)


def mode_pooled_server(args) -> dict:
    """`PROMPTS` served through one server over the pool's mesh, each draw keyed by its prompt's place in
    the list, the pool stepping it together (`Server.run`), in two rounds: three requests on the last
    process alone, while the others submit nothing; then every process's share at once, the last
    process's widest and sharing a prefix with its first round's. With `paged` the model is a hybrid
    stack, whose rows keep recurrent state beside their pages, over a cache that shares prompt pages and
    the states at them. One process serves every prompt in both rounds."""
    import jax
    import jax.numpy as jnp
    from flax import linen as nn
    from model_support import serving_task
    from test_serving import hybrid_task

    from dew.inference import Engine
    from dew.inference.loading import place
    from dew.inference.serving import PagedKV, Server
    from dew.interop.decoder_parts import decoder_axes
    from dew.nn.sharding import boxed
    from dew.training import Layout, MeshSpec

    rank, processes = jax.process_index(), jax.process_count()
    if args.paged:
        bound = hybrid_task()
    else:
        bound = serving_task()
        bound = bound.bind(nn.unbox(bound.model.init(jax.random.key(3), jnp.ones((1, 2), jnp.int32))))
    if args.fsdp_size > 1:
        with boxed(decoder_axes(bound.model)):
            bound = bound.bind(place(bound.variables, MeshSpec(fsdp=args.fsdp_size),
                                     Layout(min_shard=1, tolerance=1.0)))
    paged = {"cache": PagedKV(page_size=4, pages=128, prefix_cache=True)} if args.paged else {}
    server = Server.from_task(bound, slots=4 * args.fsdp_size, capacity=128, admission=2 * args.fsdp_size,
                              **paged)
    first = [8, 1, 4]
    second = [index for index in range(len(PROMPTS)) if index not in first]
    # The last process's share of the second round: its widest prompt, sharing the first round's prefix.
    last = [7, 9]
    rest = [index for index in second if index not in last]
    if processes == 1:
        rounds = [first, second]
    elif rank == processes - 1:
        rounds = [first, last]
    else:
        rounds = [[], rest[rank::processes - 1]]
    drawn = []
    for mine in rounds:
        tickets = [(index, server.submit(PROMPTS[index], BUDGETS[index], key=index)) for index in mine]
        server.run()
        drawn += [(index, ticket.result().host()) for index, ticket in tickets]
    try:
        Engine(server)
        engine = "takes it"
    except ValueError:
        engine = "refuses it"
    return {"engine": engine, "shared": server.prefix_hits,
            "drawn": {str(index): {"tokens": generation.tokens[0].tolist(),
                                   "length": int(generation.lengths[0])}
                      for index, generation in drawn}}


def mode_pooled_host_tier(args) -> dict:
    """Each process's prompt served four rounds through one server over the pool's mesh with a host tier,
    a group of rows a process: the prompt, two others that take its group's pages, then the prompt again,
    which reads its prefix back from its process's host slots; one process serves every round's prompts."""
    import jax
    import jax.numpy as jnp
    from flax import linen as nn
    from model_support import serving_task

    from dew.inference.loading import place
    from dew.inference.serving import PagedKV, Server
    from dew.interop.decoder_parts import decoder_axes
    from dew.nn.sharding import boxed
    from dew.training import Layout, MeshSpec

    rank, processes = jax.process_index(), jax.process_count()
    bound = serving_task()
    bound = bound.bind(nn.unbox(bound.model.init(jax.random.key(3), jnp.ones((1, 2), jnp.int32))))
    if args.fsdp_size > 1:
        with boxed(decoder_axes(bound.model)):
            bound = bound.bind(place(bound.variables, MeshSpec(fsdp=args.fsdp_size),
                                     Layout(min_shard=1, tolerance=1.0)))
    groups = args.fsdp_size
    server = Server.from_task(bound, slots=groups, capacity=64, admission=groups,
                              cache=PagedKV(page_size=4, pages=8 * groups, prefix_cache=True,
                                            host_pages=2 * groups),
                              )
    shared = ["123456781", "432143211"]
    others = ["987654329876", "555544443333"]
    rounds = [shared, [others[0]] * 2, [others[1]] * 2, shared]
    drawn = []
    for number, prompts in enumerate(rounds):
        mine = range(len(prompts)) if processes == 1 else [rank]
        tickets = [(f"{number}/{index}", server.submit(prompts[index], 6, key=10 * number + index))
                   for index in mine]
        server.run()
        drawn += [(name, ticket.result().host()) for name, ticket in tickets]
    return {"shared": server.prefix_hits,
            "drawn": {name: {"tokens": generation.tokens[0].tolist(), "length": int(generation.lengths[0])}
                      for name, generation in drawn}}


def mode_pooled_prefill_apart(args) -> dict:
    """`PROMPTS` served through one server that decodes on a mesh of each process's first device and
    prefills on a mesh of each process's second, both over the pool, each process submitting its share,
    the pool stepping it together; one process serves every prompt, decoding on its first device and
    prefilling on its second."""
    import jax
    import jax.numpy as jnp
    from flax import linen as nn
    from model_support import serving_task

    from dew.inference.loading import place
    from dew.inference.serving import Server
    from dew.interop.decoder_parts import decoder_axes
    from dew.nn.sharding import boxed
    from dew.training import Layout, MeshSpec

    rank, processes = jax.process_index(), jax.process_count()
    devices = jax.devices()
    first = [device for device in devices if device.id % 2 == 0]
    second = [device for device in devices if device.id % 2 == 1]
    bound = serving_task()
    bound = bound.bind(nn.unbox(bound.model.init(jax.random.key(3), jnp.ones((1, 2), jnp.int32))))
    with boxed(decoder_axes(bound.model)):
        bound = bound.bind(place(bound.variables, MeshSpec(fsdp=len(first)).build(first),
                                 Layout(min_shard=1, tolerance=1.0)))
    server = Server.from_task(bound, slots=2 * len(first), capacity=128, admission=len(first),
                              prefill_mesh=MeshSpec(fsdp=len(second)).build(second))
    mine = range(rank, len(PROMPTS), processes)
    tickets = [(index, server.submit(PROMPTS[index], BUDGETS[index], key=index)) for index in mine]
    server.run()
    return {"drawn": {str(index): ticket.result().host().tokens[0].tolist() for index, ticket in tickets}}


def mode_pooled_release(args) -> dict:
    """A request queued on the first process alone of a server over the pool's mesh, every process asking it
    to release then: whether each was refused; then the pool's run settling it, every process releasing,
    reloading the weights it served and serving the request again. One process serves it once."""
    import jax
    import jax.numpy as jnp
    from flax import linen as nn
    from model_support import serving_task

    from dew.inference.loading import place
    from dew.inference.serving import Server
    from dew.interop.decoder_parts import decoder_axes
    from dew.nn.sharding import boxed
    from dew.training import Layout, MeshSpec

    bound = serving_task()
    bound = bound.bind(nn.unbox(bound.model.init(jax.random.key(3), jnp.ones((1, 2), jnp.int32))))
    if args.fsdp_size > 1:
        with boxed(decoder_axes(bound.model)):
            bound = bound.bind(place(bound.variables, MeshSpec(fsdp=args.fsdp_size),
                                     Layout(min_shard=1, tolerance=1.0)))
    server = Server.from_task(bound, slots=2 * args.fsdp_size, capacity=64, admission=args.fsdp_size)
    mine = [0] if jax.process_index() == 0 else []

    def submitted() -> list:
        return [server.submit(PROMPTS[index], BUDGETS[index], key=index) for index in mine]

    def drawn(tickets: list) -> list:
        server.run()
        return [ticket.result().host().tokens[0].tolist() for ticket in tickets]

    tickets = submitted()
    try:
        server.release()
        refused = False
    except ValueError:
        refused = True
    first = drawn(tickets)
    weights = server.variables
    server.release()
    server.reload(weights)
    return {"refused": refused, "drawn": first, "again": drawn(submitted())}


def mode_pooled_cohort_refusal(args) -> dict:
    """A served cohort (`EpisodeCollector.cache`) on every process of the pool, the first process's policy
    drawing two continuations a prompt (`TextGeneration.n`), which a served cohort refuses, the others' one:
    the error each process raises, by its type's name, or None where its cohort ran."""
    import jax
    import jax.numpy as jnp
    from flax import linen as nn
    from test_served_episodes import GREEDY, attention_model, collected, collector

    from dew.inference.serving import PagedKV

    model = attention_model()
    variables = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32)))
    served = collector(model, variables, GREEDY, n=2 if jax.process_index() == 0 else 1,
                       cache=PagedKV(page_size=2))
    try:
        collected(served, variables)
    except Exception as error:
        return {"raised": type(error).__name__}
    return {"raised": None}


MODES = {"pooled_server": mode_pooled_server, "pooled_host_tier": mode_pooled_host_tier,
         "pooled_prefill_apart": mode_pooled_prefill_apart, "pooled_release": mode_pooled_release,
         "pooled_cohort_refusal": mode_pooled_cohort_refusal}


if __name__ == "__main__":
    parser = worker_parser(MODES, __doc__)
    parser.add_argument("--paged", action="store_true")
    serve_mode(MODES, parser.parse_args())
