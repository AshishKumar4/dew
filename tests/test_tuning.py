"""`dew.nn.kernels.tuning`: a step's launches recorded as it traces, keyed by bucketed shape, resolved from
a pin, a stored pick or a heuristic, stored and read back in a fresh process, and measured on a GPU a
process has to itself."""

import dataclasses
import json
import os
from collections.abc import Hashable

import jax
import jax.numpy as jnp
import pytest
from lane_environment import DETERMINISTIC_OPS
from process_support import READ_ONLY, fresh, keeping_picks

from dew.nn.kernels import fla_gdn, generation, pick_store, refusals, tuning, tuning_run

CHUNK = 64
"""The rule's chunk (`fla_gdn`'s launches', 64 tokens)."""


def scan(q, k, v, g, beta, h0):
    """fla's chunked gated delta rule on its ported Pallas launches (`fla_gdn.chunk_gated_delta_rule`),
    interpreted where no CUDA GPU is targeted: its output and final state."""
    return fla_gdn.chunk_gated_delta_rule(q, k, v, g, beta, h0, None, q.shape[-1] ** -0.5, CHUNK,
                                          interpret=not generation.cuda_at_least(8, 0))


def loss(q, k, v, g, beta, h0):
    y, final = scan(q, k, v, g, beta, h0)
    return jnp.sum(y) + jnp.sum(final)


def step():
    """A step's gradient of the rule: its forward's launches and its reverse's."""
    return jax.jit(jax.grad(loss, argnums=(0, 1, 2, 3, 4, 5)))


def _shapes(rows: int, heads: int = 2, width: int = 64):
    """A row of `rows` tokens: bf16 queries and keys `[1, rows, 1, width]`, values `[1, rows, heads, width]`
    and write gates `[1, rows, heads]`, fp32 log decays `[1, rows, heads]` and the initial memory."""
    bf16, fp32 = jnp.bfloat16, jnp.float32
    return tuple(jax.ShapeDtypeStruct(shape, dtype) for shape, dtype in (
        ((1, rows, 1, width), bf16), ((1, rows, 1, width), bf16), ((1, rows, heads, width), bf16),
        ((1, rows, heads), fp32), ((1, rows, heads), bf16), ((1, heads, width, width), fp32)))


def traced(rows: int) -> list[tuning.Observed]:
    """The launches the step at `rows` tokens makes as it traces, each as the tuner records it
    (`generation.seen`)."""
    with generation.seen() as found:
        jax.make_jaxpr(step())(*_shapes(rows))
    return list(found)


def taken(rows: int) -> dict[str, list]:
    """The config each launch of the step at `rows` tokens takes as it traces, by its op's name, each as its
    fields."""
    return {type(each.op).__name__: list(dataclasses.astuple(each.config)) for each in traced(rows)}


def relief(launch: tuning.Observed) -> tuple[Hashable, ...]:
    """The config `launch` takes, then each its relief steps it to (`Relieved.relief`), each one it takes as
    a pin; the config alone where its op states no relief."""
    op = launch.op
    return op.relief(launch.arguments, launch.config) if isinstance(op, tuning.Relieved) else (launch.config,)


def stored_here(text: str) -> str:
    """The picks `text` (a store's JSON) written where this process reads its device's (`kernel_picks_path`,
    beside its compilation cache): the path."""
    from dew import _cache
    from dew._files import write_atomically

    path = _cache.kernel_picks_path(json.loads(text)["device_kind"])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_atomically(path, text)
    return path


READ = """
import json, sys
from test_tuning import taken, _shapes, step, stored_here
from dew.nn.kernels import generation, tuning, tuning_run
# The picks argv[1] holds stored first, where given, and the path they are stored at.
path = stored_here(sys.argv[1]) if len(sys.argv) > 1 else None
with tuning.reading():
    found = taken(64)
    # Whether every launch of the step has a stored pick, every process taking process 0's (`_settle`).
    with generation.seen() as traced:
        step().lower(*_shapes(64))
    reach = tuning_run.Reach(tuple(traced), ())
    settled = bool(traced) and not tuning_run._settle(reach, measurer=None)
print(json.dumps([found, settled, path]))
"""


@dataclasses.dataclass(frozen=True)
class _Other:
    """A config of no launch's type."""

    rows: int


def test_a_steps_launches_take_pins_stored_picks_and_heuristics(tmp_path):
    """A gated delta rule step's launches are recorded as it traces (`generation.seen`), each keyed at its
    operands' shapes. Each takes its heuristic; refused there, the next config its relief steps to, and
    refused at each, its last, kept; a pinned config of its type (another type raises, naming why); and in a
    fresh process reading picks (`tuning.reading`) its device's stored pick, beside another checkout's
    kernel, every launch then settled. Nothing measures on a CPU or beside other work; under deterministic
    ops a process reads none, launches its heuristics and settles nothing. (Each launch's space is its
    heuristic alone, so its stored pick is that config: a fresh process taking a stored pick other than
    a launch's heuristic is `test_a_fresh_process_takes_a_two_config_launchs_stored_pick_over_its_heuristic`.)
    """
    found, again = traced(64), traced(64)
    assert found and [each.keyed.autotuning_cache_key for each in found] == [
        each.keyed.autotuning_cache_key for each in again]
    with refusals.scope():
        for launch in found:
            op, ba = launch.op, launch.arguments
            assert isinstance(op, tuning.Relieved), op
            first = op.remaining(ba)
            walk = op.relief(ba, first)
            refusals.refuse_launch(op, ba, first, {"kernel"})
            assert op.remaining(ba) == walk[min(1, len(walk) - 1)], op
            for config in walk:
                refusals.refuse_launch(op, ba, config, {"kernel"})
            assert op.remaining(ba) == walk[-1] and op.keeps(ba, walk[-1]), op
            assert len(walk) == 1 or not op.keeps(ba, first), op
    heuristics = taken(64)
    # A pinned config of the launch's type wins, its others' launches their own; one of another type raises.
    spaced = next(launch for launch in found if len(relief(launch)) > 1)
    kind, pin = type(spaced.op), relief(spaced)[1]
    with tuning.pinned({kind: pin}):
        pinned = taken(64)
    assert pinned == {**heuristics, kind.__name__: list(dataclasses.astuple(pin))}, pinned
    with tuning.pinned({kind: _Other(1)}), pytest.raises(tuning.Unpinnable) as refused:
        taken(64)
    assert (refused.value.kernel, refused.value.config) == (kind.__name__, _Other(1))
    # The picks a GPU measured, stored for this device, as a fresh process finds them: each launch's config.
    timing = tuning.BenchmarkData(compile_time_ms=1.0, lower_time_ms=1.0, evaluation_times_ms=(1.0,),
                                   metadata={})
    picks = pick_store.dumps_picks(jax.devices()[0].device_kind, tuple(
        (launch.keyed, tuning.Timings({launch.config: timing})) for launch in found))
    flags = f"{keeping_picks()} {READ_ONLY}".strip()
    stored, tuned, path = fresh(READ, with_foreign(picks), cache_dir=tmp_path / "cache", flags=flags)
    assert path.startswith(str(tmp_path / "cache" / "autotune" / "jaxlib-")) and path.endswith(".json")
    assert stored == heuristics and tuned is True
    assert os.listdir(os.path.dirname(path)) == [os.path.basename(path)]
    repeatable, settled, _ = fresh(READ, cache_dir=tmp_path / "cache", flags=f"{flags} {DETERMINISTIC_OPS}")
    assert repeatable == heuristics and settled is False


READ_TWO = """
import json, sys
import jax
from test_tuning import stored_here
from test_tuning_store import TILE, _HookedKernel
from dew.nn.kernels import generation, tuning
# The picks argv[1] holds stored first, where given.
if len(sys.argv) > 1:
    stored_here(sys.argv[1])
with tuning.reading(), generation.seen() as found:
    jax.make_jaxpr(lambda x: _HookedKernel()(x, None))(TILE)
print(json.dumps([each.config for each in found]))
"""


def test_a_fresh_process_takes_a_two_config_launchs_stored_pick_over_its_heuristic(tmp_path):
    """A launch of two configs (test_tuning_store's `_HookedKernel`: its heuristic and one other), its
    device's stored pick the other: a fresh process reading picks (`tuning.reading`) launches the stored
    config, never its heuristic, which a process ignoring its picks would; under deterministic ops it reads
    none and launches its heuristic."""
    from test_tuning_store import TILE, _HookedKernel

    op = _HookedKernel()
    keyed = op.keyed(op.bind(TILE, None))
    heuristic = keyed.heuristics_config
    other = next(config for config in keyed.autotuning_configs if config != heuristic)
    timing = tuning.BenchmarkData(compile_time_ms=1.0, lower_time_ms=1.0, evaluation_times_ms=(1.0,),
                                   metadata={})
    picks = pick_store.dumps_picks(jax.devices()[0].device_kind, ((keyed, tuning.Timings({other: timing})),))
    flags = f"{keeping_picks()} {READ_ONLY}".strip()
    assert fresh(READ_TWO, picks, cache_dir=tmp_path / "cache", flags=flags) == [other]
    repeatable = fresh(READ_TWO, cache_dir=tmp_path / "cache", flags=f"{flags} {DETERMINISTIC_OPS}")
    assert repeatable == [heuristic]


def with_foreign(text: str) -> str:
    """Also offer an unknown kernel and one missing an operand from its current signature."""
    stored = json.loads(text)
    entry = stored["data"][0]
    arguments = entry["arguments"].copy()
    del arguments[next(iter(arguments))]
    unknown = {**entry["op"], "dataclass": "dew.nn.kernels.another_branch:Kernel"}
    stored["data"].extend(({**entry, "arguments": arguments}, {**entry, "op": unknown}))
    return json.dumps(stored)


def test_a_step_settles_each_distinct_launch_once():
    """A second scan with the same signatures adds calls without adding tuning work: a held span's replay
    reports its first launch to each scan's tuner, and a launch refused at its config takes another."""
    def scans(*args):
        return loss(*args) + loss(2 * args[0], *args[1:])

    def observed(function):
        with generation.assumed("sm80"), generation.seen() as calls:
            jax.make_jaxpr(jax.grad(function, argnums=(0, 1, 2, 3, 4, 5)))(*_shapes(64))
        return calls

    def signatures(calls):
        return [(type(call.op), call.keyed.autotuning_cache_key) for call in calls]

    with refusals.scope(), generation.assumed("sm80"):
        one = observed(loss)
        # A launch a refusal steps to another config (`Relieved.relief`), and each launch of its kind.
        kind = next(type(call.op) for call in one if len(relief(call)) > 1)

        def states(calls):
            return [call for call in calls if type(call.op) is kind]

        firsts = states(one)
        refusals.refuse([("unrelated", 1, {"another"})])
        two = observed(scans)
        # Replaying a held span reports its original keyed launch to each scan's tuner.
        both = states(two)
        assert firsts and len(both) == 2 * len(firsts)
        assert {id(each.keyed) for each in both} == {id(first.keyed) for first in firsts}
        first = firsts[0]
        refusals.refuse_launch(first.op, first.arguments, first.config, {"kernel"})
        assert states(observed(loss))[0].config != first.config
    expected = set(signatures(one))
    assert expected and len(two) > len(one)
    for calls in (one, two):
        reached = tuning_run.Reach(tuple(calls), ())
        choices = signatures(reached.launches)
        assert len(choices) == len(expected) and set(choices) == expected
        _, groups = tuning_run._agreed_reach(reached)
        assert signatures(group[0] for group in groups) == choices
