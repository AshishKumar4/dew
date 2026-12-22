"""One process of a pool serving text through one `Server` over a mesh that spans the pool, driven by
tests/test_serving_room.py's test_a_server_over_a_pool_draws_what_each_request_draws_alone, or alone over its own
device (tests/test_prefix_store.py). It records what it drew into --out and asserts nothing, so the
invariants stay in the test that reads the file back.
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
    from model_support import initialized, serving_task
    from test_serving import hybrid_task

    from dew.inference import Engine
    from dew.inference.loading import place
    from dew.inference.serving import Server
    from dew.inference.serving_caches import PagedKV
    from dew.interop.decoder_parts import decoder_axes
    from dew.nn.sharding import boxed
    from dew.training import Layout, MeshSpec

    rank, processes = jax.process_index(), jax.process_count()
    if args.paged:
        bound = hybrid_task()
    else:
        bound = serving_task()
        bound = bound.bind(initialized(bound.model, key=3))
    # Every device in the mesh as they come, or each process's in turn with the others'.
    devices = None if not args.interleaved else [device for each in zip(*(
        [device for device in jax.devices() if device.process_index == process]
        for process in range(processes)), strict=True) for device in each]
    if args.fsdp_size > 1:
        with boxed(decoder_axes(bound.model)):
            bound = bound.bind(place(bound.variables, MeshSpec(fsdp=args.fsdp_size).build(devices),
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


def mode_lone_store(args) -> dict:
    """The first process alone serves over its own device, its prefixes kept in a store beside --out, reloads
    other weights and serves them; the other takes part in nothing."""
    import jax
    from model_support import initialized, serving_task

    from dew.inference.serving import Server
    from dew.inference.serving_caches import PagedKV
    from dew.inference.serving_rows import PagedRows

    if jax.process_index():
        return {}
    bound = serving_task()
    path = args.out.parent / "prefixes"
    with jax.default_device(jax.local_devices()[0]):
        server = Server.from_task(bound, slots=2, capacity=128, cache=PagedKV(
            page_size=4, pages=64, prefix_cache=True, prefix_store=path))
        for variables in (None, initialized(bound.model, key=3)):
            if variables is not None:
                server.reload(variables)
            for _ in range(2):
                server.submit(PROMPTS[7], BUDGETS[7], key=0)
                server.run()
            assert isinstance(server.rows, PagedRows)
            store = server.rows.pages[0].store
            assert store is not None
            store.flush()
    directories = [each for each in path.iterdir() if each.is_dir()]
    return {"shared": server.prefix_hits, "directories": len(directories)}


MODES = {"pooled_server": mode_pooled_server, "lone_store": mode_lone_store}


if __name__ == "__main__":
    parser = worker_parser(MODES, __doc__)
    parser.add_argument("--paged", action="store_true")
    parser.add_argument("--interleaved", action="store_true")
    serve_mode(MODES, parser.parse_args())
