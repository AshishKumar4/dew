"""Workers for a pool of two processes that pads a host table each holds part of (`held_rows.padded_leaf`).

dew is imported inside the modes, as `multiprocess_worker`'s are, so the pool starts before JAX does.
"""

from __future__ import annotations

from collections.abc import Callable

from process_support import serve_mode, worker_parser


def padded(args) -> dict:
    """Each of two tables split over the two processes' devices padded or cut to another placement's rows:
    whether this process's shards hold its rows at their places. Both processes pad the one whose rows lie
    with the other (`across`); the first alone the one each process's devices hold all it needs of
    (`within`), the last taking no part, so a gather of it waits on a peer that never joins."""
    import jax

    del args
    found = {"across": _across(), "fit": _handoff(), "loaded": _loaded(), "local": _local(),
             "submesh": _submesh(), "reload": reloaded(pooled=True)}
    if not jax.process_index():
        found["within"] = _within()
        found["alone"] = reloaded(pooled=False)
    return found


def reloaded(*, pooled: bool, ranks: tuple[int, int] = (0, 1)) -> bool:
    """A local named mesh precedes the distributed table. Both processes assemble its stack together,
    while a local server reloads from its own shards alone."""
    import jax
    import numpy as np
    import pytest
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from test_serving_engine import Named, weights

    from dew.inference import engine
    from dew.inference.scoring import ScoringServer
    from dew.nn.backbones.layer_names import Stacked, StoredRow

    first, second = jax.local_devices()[:2]
    mesh = Mesh(np.array(_target(ranks)).reshape(2, -1), ("rank", "device"))
    rows = np.arange(16, dtype=np.float32).reshape(4, 4)

    def distributed(axis, grid=mesh, dtype=np.float32):
        return jax.make_array_from_callback(rows.shape, NamedSharding(grid, P(axis)),
                                            lambda i: rows[i].astype(dtype))

    shared = distributed("rank" if pooled else "device")

    def update(weight, source, other=None):
        # The first participant holds both operands together, the last on two devices.
        local_rows = [jax.device_put(rows + i, first if not i or jax.process_index() == ranks[0] else second)
                      for i in range(2)]
        return {**jax.device_put(weights(weight), second), "table": source, "local": source,
                "separate": Stacked(local_rows, (2,)),
                "stack": Stacked([source, rows + 1], (2,)),
                "joined": Stacked([source, source if other is None else other], (2,)),
                "bank": Stacked([StoredRow(shared, (i,)) for i in range(4)], (4,)),
                "selected": StoredRow(source, ())[-1]}

    old = {**weights(1.0), "table": rows, "stack": np.stack((rows, rows)), "joined": np.stack((rows, rows))}
    served = jax.device_put(old, first)
    served["bank"] = jax.device_put(np.zeros_like(rows), first)
    served["selected"] = jax.device_put(rows[0], first)
    local = NamedSharding(Mesh(np.array([second]), ("device",)), P())
    served["local"] = jax.device_put(np.zeros_like(rows), local)
    if pooled:
        served["table"] = distributed("rank")
    stack = np.stack((rows, rows + 1))
    served["separate"] = (jax.make_array_from_callback(stack.shape, NamedSharding(mesh, P("rank")),
                                                        lambda i: stack[i]) if pooled
                           else jax.device_put(stack, first))
    server = ScoringServer(Named("before"), served)
    other = None
    if len(ranks) < jax.process_count():
        # This server occupies one replica of the source. Its two ranks cover the leading dimension
        # together. A source split over all four ranks leaves half its rows out of reach.
        devices = [next(d for d in jax.devices() if d.process_index == rank)
                   for rank in range(jax.process_count())]
        training = Mesh(np.array(devices).reshape(-1, len(ranks)), ("data", "fsdp"))
        source = distributed("fsdp", training, np.float16)
        incomplete = distributed(("data", "fsdp"), training)
        if jax.process_index() == ranks[-1]:
            other = distributed("fsdp", training, np.float16)
    else:
        source = distributed("rank" if pooled else "device")
        incomplete = None if pooled else distributed("rank")
    transfers, copy = [], engine._local_copy

    def copied(leaf, *args):
        if leaf is shared:
            transfers.append(leaf)
        return copy(leaf, *args)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(engine, "_local_copy", copied)
        server.reload(Named("after"), update(2.0, source, other))
    assert len(transfers) == 1
    np.testing.assert_array_equal(server.variables["bank"], rows)
    for shard in server.variables["separate"].addressable_shards:
        np.testing.assert_array_equal(shard.data, stack[shard.index])
    if pooled:
        different = {**update(3.0, source), "selected": StoredRow(source, (jax.process_index(),))}
        with pytest.raises(ValueError):
            server.reload(Named("different"), different)
        # A partial row and an unsliced operand can share one distributed program.
        together = {**update(2.0, source), "separate": Stacked([
            StoredRow(served["separate"], (1,)), shared], (2,))}
        server.reload(Named("after"), together)
        for shard in server.variables["separate"].addressable_shards:
            np.testing.assert_array_equal(shard.data, stack[::-1][shard.index])
    if incomplete is not None:
        with pytest.raises(ValueError):
            server.reload(Named("incomplete"), update(3.0, incomplete))
        _partial(server, update(2.0, source), incomplete, rows, pooled=pooled)
        server.reload(Named("after"), update(2.0, source, other))
    np.testing.assert_array_equal(server.variables["stack"], np.stack((rows, rows + 1)))
    np.testing.assert_array_equal(server.variables["joined"], np.stack((rows, rows)))
    np.testing.assert_array_equal(server.variables["local"], rows)
    assert server.variables["local"].sharding == local
    np.testing.assert_array_equal(server.variables["selected"], rows[-1])
    for shard in server.variables["table"].addressable_shards:
        np.testing.assert_array_equal(shard.data, rows[shard.index])
    reply = server.submit("score")
    server.run()
    return reply.result() == ("after", "after", "score", 2.0) and server.variables["w"].devices() == {first}


def _partial(server, chosen, incomplete, rows, *, pooled):
    """A row or a run may be complete even though the bank holding it is not."""
    import numpy as np
    import pytest
    from test_serving_engine import Named

    from dew.nn.backbones.layer_names import Stacked, StoredRow

    chosen["selected"] = StoredRow(incomplete, (-1 if pooled else 0,))
    if pooled:
        # Ranks 2 and 3 own the last two rows. Repeat and reorder them in the target bank.
        order = [-1, -2, -1, -2, -2, -1, -2, -1]
        chosen["joined"] = Stacked([StoredRow(incomplete, (i,)) for i in order], (2, 4))
        server.reload(Named("after"), chosen)
        np.testing.assert_array_equal(server.variables["joined"], rows[order].reshape(2, 4, 4))
        with pytest.raises(ValueError):
            server.reload(Named("missing"), {**chosen, "selected": StoredRow(incomplete, (1,))})
    else:
        server.reload(Named("after"), chosen)
    np.testing.assert_array_equal(server.variables["selected"], rows[-1 if pooled else 0])


def _target(ranks=(0, 1)):
    import jax

    return [device for rank in ranks
            for device in [d for d in jax.devices() if d.process_index == rank][:4]]


def _handoff() -> bool:
    """Both ranks give a full optimizer state and typed PRNG key to a smaller mesh."""
    import jax
    import optax
    from affine_run import Counting, Regression

    from dew.data.dataset import Loader
    from dew.training import Layout, MeshSpec, Trainer, TrainerAdvanced

    def run(devices):
        return Trainer(Regression(), optax.adamw(0.01), key=4,
                       mesh=MeshSpec(fsdp=len(devices)).build(devices),
                       advanced=TrainerAdvanced(layout=Layout(tolerance=1.0)))

    state = run(jax.devices()).place()[0]
    target = _target()
    data = Loader(train=lambda part: Counting(len(target) // part.count), val=None, records=None,
                  batch=len(target))
    updated = run(target).fit(data, state=state, steps=1)
    return int(updated.step) == 1 and all(x.devices() == set(target) for x in jax.tree.leaves(updated))


def _loaded() -> bool:
    """Seed a fresh run with a policy placed on another global device set."""
    import jax
    import numpy as np
    import optax
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P

    from dew.objectives.lm import LMObjective
    from dew.registry import models
    from dew.training import Layout, MeshSpec, Trainer, TrainerAdvanced

    model = models.build("causal_transformer", vocab_size=160, emb_features=16, num_layers=1,
                         num_heads=2, mlp_features=32, max_seq_len=8)

    def place(devices, variables=None):
        return Trainer(LMObjective(model, 7, variables=variables, ema_decay=None), optax.sgd(0.01), key=4,
                       mesh=MeshSpec(fsdp=len(devices)).build(devices),
                       advanced=TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0))).place()[0]

    source = place(jax.devices())
    target = place(_target(), source.variables)
    whole = place(_target())
    # The actor the caller owns must remain readable when the trainer names
    # the physically identical placement with its own mesh axes.
    held = whole.variables["params"]["embed_tokens"]["embedding"]
    renamed = NamedSharding(Mesh(np.array(_target()), ("x",), axis_types=(AxisType.Auto,)), P("x", None))
    supplied = jax.device_put(held, renamed, may_alias=False)
    inputs = {**whole.variables, "params": {**whole.variables["params"],
                                           "embed_tokens": {"embedding": supplied}}}
    placed = place(_target(), inputs)
    jax.block_until_ready(placed)
    for shard, other in zip(supplied.addressable_shards, held.addressable_shards, strict=True):
        np.testing.assert_array_equal(shard.data, other.data)
    return all(np.array_equal(np.asarray(a.data), np.asarray(b.data))
               for left, right in zip(jax.tree.leaves(target.variables), jax.tree.leaves(whole.variables),
                                      strict=True)
               for a, b in zip(left.addressable_shards, right.addressable_shards, strict=True))


def _local() -> bool:
    """Each rank holds the same whole input. No peer exchange is needed to slice it."""
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from dew.telemetry.compiles import executable_only

    rows = np.arange(129 * 4, dtype=np.float32).reshape(129, 4)
    target = NamedSharding(Mesh(np.array(_target()), ("x",)), P("x"), memory_kind="pinned_host")
    source = jnp.asarray(rows)
    with executable_only():
        return _padded(source, (136, 4), target, rows)


def _submesh() -> bool:
    """A submesh has no shards on its peer, as source or destination."""
    import jax
    import numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from dew.distributed.host import place_leaf, put, snapshot, transfer
    from dew.training.distributed import transferred_copy

    rows = np.arange(130 * 4, dtype=np.float32).reshape(130, 4)
    source = NamedSharding(Mesh(np.array(_target()[:2]), ("source",)), P("source"),
                           memory_kind="pinned_host")
    placed = jax.make_array_from_callback(rows.shape, source, lambda index: rows[index], dtype=rows.dtype)
    target = NamedSharding(Mesh(np.array(_target()), ("x",)), P("x"), memory_kind="pinned_host")
    expanded = _padded(snapshot(placed)(), (136, 4), target, rows)
    local = jax.device_put(rows, jax.local_devices()[0])
    padded = _padded(local, (132, 4), source, rows)
    mine = Mesh(np.array(jax.local_devices()[:2]), ("source",))
    named = jax.device_put(rows, NamedSharding(mine, P("source"), memory_kind="pinned_host"))
    replica = NamedSharding(source.mesh, P(), memory_kind="pinned_host")
    copied = (transfer(local, source), put(rows, source), place_leaf(rows, source),
              transferred_copy(named, source), place_leaf(named, replica))
    return expanded and padded and all(
        np.array_equal(shard.data, rows[shard.index]) for copy in copied for shard in copy.addressable_shards)


def _across() -> bool:
    """A table of 170 rows, split over one device of each process in host memory, cut to 168 rows split over
    every device: the shards on the second process's first device begin at a row the first process holds."""
    import jax
    import numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from dew.nn.kernels.options import keeping

    rows = np.arange(170 * 4, dtype=np.float32).reshape(170, 4)
    firsts = [next(device for device in jax.devices() if device.process_index == process)
              for process in (0, 1)]
    source = jax.make_array_from_callback(
        rows.shape, NamedSharding(Mesh(np.array(firsts), ("x",)), P("x"), memory_kind="pinned_host"),
        lambda index: rows[index])
    every = NamedSharding(Mesh(np.array(_target()), ("x",)), P("x"), memory_kind="pinned_host")
    sizes = []
    with keeping(lambda _, __, program: sizes.append(program.memory_analysis().output_size_in_bytes)):
        correct = _padded(source, (168, 4), every, rows)
    return correct and max(sizes, default=0) <= source.addressable_data(0).nbytes


def _within() -> bool:
    """A table of 168 rows split over each process's devices, a process's half of its columns, padded to 170
    rows and placed with each process's half of the columns whole on each of its devices: what each
    process's shards read its own devices hold."""
    import jax
    import numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    rows = np.arange(168 * 4, dtype=np.float32).reshape(168, 4)
    mesh = Mesh(np.array(_target()).reshape(2, -1), ("process", "x"))
    source = jax.make_array_from_callback(rows.shape, NamedSharding(mesh, P("x", "process"),
                                                                    memory_kind="pinned_host"),
                                          lambda index: rows[index])
    return _padded(source, (170, 4), NamedSharding(mesh, P(None, "process"), memory_kind="pinned_host"), rows)


def _padded(source, shape: tuple[int, ...], sharding, rows) -> bool:
    """Whether each of this process's shards of `source` padded or cut to `shape` and placed by `sharding`
    (`held_rows.padded_leaf`) holds `rows` at its place, zeros past them."""
    import numpy as np

    from dew.distributed.held_rows import padded_leaf

    made_rows = np.zeros(shape, rows.dtype)
    made_rows[:min(shape[0], rows.shape[0])] = rows[:shape[0]]
    made = padded_leaf(source, shape, sharding)
    return all(np.array_equal(np.asarray(shard.data), made_rows[shard.index])
               for shard in made.addressable_shards)


MODES: dict[str, Callable[..., dict]] = {"padded": padded}


def main(argv=None) -> None:
    serve_mode(MODES, worker_parser(MODES, __doc__).parse_args(argv))


if __name__ == "__main__":
    main()
