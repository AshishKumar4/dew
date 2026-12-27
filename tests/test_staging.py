"""A commit's host-resident fields brought to the device a chunk at a time (`dew.training.staging`, row 3526).

The CPU backend exposes `pinned_host` beside `device`, so a staged commit runs here as written and is held to
the whole one bit for bit; what it saves of a device is a GPU's measurement, which one backend's single
memory cannot show (tests/test_host_placement.py): the GPU flow's cell
(`a_staged_commit_holds_two_layers_of_host_resident_moments_at_once`, tests/test_gpu_training.py)."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.sharding import make_single_device_sharding

from dew.training.inspection import Inspection, stacked, summaries
from dew.training.staging import chunks, flattened, staged

SHAPES = {"embedding": (64, 32), "bias": (32,), "kernel": (128, 16)}


def cut_of(optimizer: optax.GradientTransformation, *, flagged: bool) -> list[list[str]]:
    """Group optimizer leaves by update dependencies. A flagged commit also reports inspection
    summaries and checks the committed state for nonfinite values (`Transaction.committed_resting`)."""
    from dew.nn.finite import all_finite
    from dew.training.transaction import unfinite_state

    params = {name: jax.ShapeDtypeStruct(shape, jnp.float32) for name, shape in SHAPES.items()}
    state = jax.eval_shape(optimizer.init, params)
    paths, structure = jax.tree_util.tree_flatten_with_path(state)

    def update(fields, gradients, params):
        updates, state = optimizer.update(gradients, structure.unflatten(fields), params)
        moved = optax.apply_updates(params, updates)
        reported = summaries(Inspection(every=1), params, gradients, updates, moved) if flagged else {}
        kept = {"params": moved, "opt_state": state}
        flags = (all_finite(kept), unfinite_state(kept)) if flagged else None
        return jax.tree.leaves(state), stacked(reported, jnp.asarray(a=True)), flags

    traced = jax.make_jaxpr(update)([leaf for _, leaf in paths], params, params)
    equations, _ = flattened(traced.jaxpr, traced.jaxpr.invars, traced.consts)
    cut, _, _ = chunks(equations, traced.jaxpr.invars[:len(paths)],
                       [leaf.size * leaf.dtype.itemsize for _, leaf in paths])
    return [sorted(jax.tree_util.keystr(paths[index][0]) for index in chunk) for chunk in cut]


def test_a_commit_reading_its_states_finite_flags_brings_each_parameters_moments_apart():
    """An update reading its committed state's finiteness as a step's commit does (`all_finite`, and
    `transaction.unfinite_state`'s flag a leaf stacked with Adam's integer count's, a literal True) cuts its
    moments as it does without them (`chunks`): the flags are a few words of each leaf, a literal among them
    one of its own, and join no leaves. Read as joining them, a host-resident state came to the device in one
    chunk, its moments whole, and a spilled step held more temporaries than the same step with its moments on
    the device."""
    adam = optax.adam(1e-3)
    for optimizer in (adam, optax.MultiSteps(adam, 2).gradient_transformation()):
        plain = cut_of(optimizer, flagged=False)
        assert len(plain) == len(SHAPES)
        assert cut_of(optimizer, flagged=True) == plain

    # A callback and the conditional around it both return no values. The callback
    # must run once on its update and never on the other.
    seen = []
    device = jax.devices()[0]
    host = make_single_device_sharding(device, memory_kind="pinned_host")
    initial = jax.device_put(np.arange(4, dtype=np.float32), host)

    def report(moment, due):
        jax.lax.cond(due, lambda x: jax.debug.callback(seen.append, x.sum()), lambda _: None, moment)
        return moment + 1, ()

    update = jax.jit(lambda x, due: staged(report, x, host, (due,), due)[0])
    jax.block_until_ready(update(update(initial, due=False), due=True))
    jax.effects_barrier()
    assert list(map(float, seen)) == [10.0]


def _commit(params, state, shardings):
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.objectives.lm import LMObjective
    from dew.training.live_buffers import assignment_of
    from dew.training.memory import step_compiler_options

    optimizer = optax.adamw(1e-3)

    def commit(state, gradients, params):
        updates, new = optimizer.update(gradients, state, params)
        return new, optax.apply_updates(params, updates)

    def chunked(resting, gradients, params):
        return staged(commit, resting, shardings, (gradients, params), gradients)

    options = step_compiler_options(LMObjective(CausalTransformer(vocab_size=32), 8), 1,
                                    hosted={"opt_state": shardings})
    compiled = jax.jit(chunked).lower(state, params, params).compile(compiler_options=options)
    assignment = assignment_of(compiled)
    assert assignment is not None
    # The reservation includes tuple descriptors, alignment and Adam's scalar clocks.
    # Bound all live nonscalar temporaries by two layers of moments, with every peak reported.
    live, totals = assignment.peak()
    assert not totals["no_peak"]
    layer = jax.tree.leaves(params)[0]
    arrays = sum(item.bytes for item in live if item.kind == "temporary" and item.shape)
    assert 0 < arrays <= 2 * (2 * layer.size * layer.dtype.itemsize)
    return compiled


def test_a_commit_can_fetch_one_layers_moments_while_storing_anothers():
    """Use XLA's schedule to check that opposite copies can run concurrently."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    from dew.nn.kernels.generation import assumed, compile_only_gpus
    from dew.telemetry import hlo

    mesh = Mesh(np.array(compile_only_gpus("sm90", 1)), ("data",))
    device = NamedSharding(mesh, PartitionSpec())
    host = device.with_memory_kind("pinned_host")
    params = [jax.ShapeDtypeStruct((512, 512), jnp.float32, sharding=device) for _ in range(8)]
    moments = jax.eval_shape(optax.adamw(1e-3).init, params)
    state = jax.tree.map(
        lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=host if x.ndim else device), moments)
    with assumed("sm90"), jax.set_mesh(mesh):
        compiled = _commit(params, state, jax.tree.map(lambda x: x.sharding, state))
    module = hlo.walk(hlo.compiled_modules(compiled)[0])
    operations = {op.name: op for op in hlo.instructions(module)}
    # A single overlapping pair still serializes one of Adam's two moments in each direction.
    per_layer = sum(x.ndim > 0 for x in jax.tree.leaves(moments)) // len(params)
    paired = 0
    for order in hlo.scheduled(module).values():
        active = {}
        for name in order:
            op = operations[name]
            if op.opcode == "copy-start":
                source, target = op.proto.shape.tuple_shapes[1], op.proto.shape.tuple_shapes[0]
                active[name] = (source.layout.memory_space != 0) - (target.layout.memory_space != 0)
                directions = list(active.values())
                paired = max(paired, min(directions.count(1), directions.count(-1)))
            elif op.opcode == "copy-done":
                del active[op.operands[0]]
    assert paired == per_layer


def a_staged_commit_holds_two_layers_of_host_resident_moments_at_once():
    """AdamW over eight layers' pinned moments needs at most two layers' moments in device memory.
    Without the dependencies XLA fetched 11.5 MB of 16.8 on an H100 against 3.2 staged (row 3526)."""
    host = make_single_device_sharding(jax.devices()[0], memory_kind="pinned_host")
    params = {f"layer{index}": jnp.ones((512, 512), jnp.float32) for index in range(8)}
    state = jax.device_put(optax.adamw(1e-3).init(params), host)
    _commit(params, state, jax.tree.map(lambda _: host, state))
