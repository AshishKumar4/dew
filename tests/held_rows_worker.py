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
    found = {"across": _across(), "fit": _handoff()}
    if not jax.process_index():
        found["within"] = _within()
    return found


def _target():
    import jax

    return [device for rank in range(jax.process_count())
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


def _across() -> bool:
    """A table of 170 rows, split over one device of each process in host memory, cut to 168 rows split over
    every device: the shards on the second process's first device begin at a row the first process holds."""
    import jax
    import numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    rows = np.arange(170 * 4, dtype=np.float32).reshape(170, 4)
    firsts = [next(device for device in jax.devices() if device.process_index == process)
              for process in (0, 1)]
    source = jax.make_array_from_callback(
        rows.shape, NamedSharding(Mesh(np.array(firsts), ("x",)), P("x"), memory_kind="pinned_host"),
        lambda index: rows[index])
    every = NamedSharding(Mesh(np.array(_target()), ("x",)), P("x"), memory_kind="pinned_host")
    return _padded(source, (168, 4), every, rows)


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
