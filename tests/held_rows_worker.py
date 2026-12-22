"""Workers for a pool of two processes that pads a host table each holds part of (`held_rows.padded_leaf`).

dew is imported inside the modes, as `multiprocess_worker`'s are, so the pool starts before JAX does.
"""

from __future__ import annotations

from collections.abc import Callable

from process_support import serve_mode, worker_parser


def padded_across(args) -> dict:
    """Whether each of this process's shards of a table of 170 rows, split over one device of each process in
    host memory, cut to 168 rows split over every device holds the source's rows at its place: the shards
    on the second process's first device begin at a row the first process holds."""
    del args
    import jax
    import numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from dew.distributed.held_rows import padded_leaf

    rows = np.arange(170 * 4, dtype=np.float32).reshape(170, 4)
    firsts = [next(device for device in jax.devices() if device.process_index == process)
              for process in (0, 1)]
    source = jax.make_array_from_callback(
        rows.shape, NamedSharding(Mesh(np.array(firsts), ("x",)), P("x"), memory_kind="pinned_host"),
        lambda index: rows[index])
    every = NamedSharding(Mesh(np.array(jax.devices()), ("x",)), P("x"), memory_kind="pinned_host")
    made = padded_leaf(source, (168, 4), every)
    return {"held": all(np.array_equal(np.asarray(shard.data), rows[:168][shard.index])
                        for shard in made.addressable_shards)}


MODES: dict[str, Callable[..., dict]] = {"padded_across": padded_across}


def main(argv=None) -> None:
    serve_mode(MODES, worker_parser(MODES, __doc__).parse_args(argv))


if __name__ == "__main__":
    main()
