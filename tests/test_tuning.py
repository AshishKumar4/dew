"""`dew.nn.kernels.tuning`: a step's launches recorded as it traces, keyed by their operands' shapes, each
taking its pin or its heuristic past the configs it was refused."""

import dataclasses
from collections.abc import Hashable

import jax
import jax.numpy as jnp
import pytest

from dew.nn.kernels import fla_gdn, generation, refusals, tuning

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
    """The launches the step at `rows` tokens makes as it traces, each as it is recorded
    (`generation.seen`)."""
    with generation.seen() as found:
        jax.make_jaxpr(step())(*_shapes(rows))
    return list(found)


def taken(rows: int) -> dict[str, list]:
    """The config each launch of the step at `rows` tokens takes as it traces, by its op's name, each as its
    fields."""
    return {type(each.op).__name__: list(dataclasses.astuple(each.config)) for each in traced(rows)}


def configs(rows: int, kind: type[tuning.KernelOp]) -> dict[tuple, Hashable]:
    """The config each launch of `kind` takes at `rows` tokens, by its op and key, as a pin of it alone names
    it."""
    return {(each.keyed.op, each.keyed.key): each.config for each in traced(rows) if type(each.op) is kind}


def relief(launch: tuning.Observed) -> tuple[Hashable, ...]:
    """The config `launch` takes, then each its relief steps it to (`Relieved.relief`), each one it takes as
    a pin; the config alone where its op states no relief."""
    op = launch.op
    return op.relief(launch.arguments, launch.config) if isinstance(op, tuning.Relieved) else (launch.config,)


@dataclasses.dataclass(frozen=True)
class _Other:
    """A config of no launch's type."""

    rows: int


def test_a_steps_launches_take_pins_and_heuristics():
    """A gated delta rule step's launches are recorded as it traces (`generation.seen`), each keyed at its
    operands' shapes. Each takes its heuristic; refused there, the next config its relief steps to, and
    refused at each, its last, kept; and a pinned config of its type (another type raises, naming why), the
    one pinned at its own key before its kind's."""
    found, again = traced(64), traced(64)
    assert found and [each.keyed.key for each in found] == [
        each.keyed.key for each in again]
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
    # A launch pinned by its key takes its pin at its own operands alone, before its kind's.
    own, other = (spaced.keyed.op, spaced.keyed.key), relief(spaced)[-1]
    near, far = configs(64, kind), configs(128, kind)
    assert own in near and far and own not in far and other not in (pin, *far.values())
    with tuning.pinned({own: pin}):
        assert configs(64, kind) == {**near, own: pin} and configs(128, kind) == far
        with tuning.pinned({kind: other}):
            assert configs(64, kind) == {**dict.fromkeys(near, other), own: pin}
            assert configs(128, kind) == dict.fromkeys(far, other)


def test_a_held_spans_replay_records_its_first_launches_again():
    """A second scan with the same signatures records calls and no launch of another: a held span's replay
    records its first launch for each scan, and a launch refused at its config takes another."""
    def scans(*args):
        return loss(*args) + loss(2 * args[0], *args[1:])

    def observed(function):
        with generation.assumed("sm80"), generation.seen() as calls:
            jax.make_jaxpr(jax.grad(function, argnums=(0, 1, 2, 3, 4, 5)))(*_shapes(64))
        return calls

    def signatures(calls):
        return [(type(call.op), call.keyed.key) for call in calls]

    with refusals.scope(), generation.assumed("sm80"):
        one = observed(loss)
        # A launch a refusal steps to another config (`Relieved.relief`), and each launch of its kind.
        kind = next(type(call.op) for call in one if len(relief(call)) > 1)

        def states(calls):
            return [call for call in calls if type(call.op) is kind]

        firsts = states(one)
        refusals.refuse([("unrelated", 1, {"another"})])
        two = observed(scans)
        # Replaying a held span records its original keyed launch for each scan.
        both = states(two)
        assert firsts and len(both) == 2 * len(firsts)
        assert {id(each.keyed) for each in both} == {id(first.keyed) for first in firsts}
        first = firsts[0]
        refusals.refuse_launch(first.op, first.arguments, first.config, {"kernel"})
        assert states(observed(loss))[0].config != first.config
    expected = set(signatures(one))
    assert expected and len(two) > len(one) and set(signatures(two)) == expected
