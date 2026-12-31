"""The configs a function's kernel launches take as they trace (dew.nn.kernels.generation.seen) and every
variant an opt-in tuning run may time (`KernelOp.variants`), which a kernel's float64 gate holds at
(dew.nn.kernels.tuning)."""

import dataclasses
from collections.abc import Collection

import jax

from dew.nn.kernels import generation, tuning, tuning_run


def _traced(function, *args) -> generation.Seen:
    """The launches `function(*args)` makes as it traces, and the config each takes."""
    with generation.seen() as found:
        jax.make_jaxpr(function)(*args)
    return found


def configs_by_kernel(function, *args, kernels: Collection[type] | None = None) -> dict:
    """Each pin of every kernel `function(*args)` launches (of `kernels` alone where named, no other's
    candidates certified), traced once, the gate holds its launches at: `(pin, config)`, the pin a launch's
    key (`tuning.pinned`'s `(op, key)`, as the store keys the launch), the config each its launches there
    take or a tuning run times of their variants there (`tuning_run._candidates`), which each of them may be
    pinned to and timed at (`tuning_run._timeable`); in key, op and field order."""
    by_launch: dict = {}
    for observed in _traced(function, *args):
        if kernels is None or type(observed.op) in kernels:
            # Each launch as the store keys it, its op whole: a scaled attention forward's tiles are not
            # its common op's at the same key.
            by_launch.setdefault(tuning._launch_key(observed.keyed), []).append(observed)
    pins: dict = {}
    for pin, launches in by_launch.items():
        offered = {observed.config for observed in launches}.union(
            *(tuning_run._candidates(observed.op, observed.keyed) for observed in launches)) - {None}
        held = [config for config in offered
                if all(tuning_run._timeable(observed.op, observed.arguments, config)
                       for observed in launches)]
        pins.setdefault(type(pin[0]), []).extend((pin, config) for config in held)
    return {kernel: sorted(found, key=lambda each: (repr(each[0][1]), repr(each[0][0]),
                                                    dataclasses.astuple(each[1])))
            for kernel, found in pins.items()}
