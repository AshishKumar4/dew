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
from reference_error import assert_as_exact, dew_path

from dew.training.inspection import Inspection, stacked, summaries
from dew.training.staging import chunks, flattened, staged

SHAPES = {"embedding": (64, 32), "bias": (32,), "kernel": (128, 16)}


def drawn(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    return {name: jnp.asarray(rng.standard_normal(shape), jnp.float32) for name, shape in SHAPES.items()}


def cut_of(optimizer: optax.GradientTransformation, sampled: bool = False, flagged: bool = False
           ) -> list[list[str]]:
    """The chunks `chunks` cuts `optimizer`'s state into for its update, each by its leaves' paths; a
    `sampled` update's commit reports its summaries too, as a sampled step's does (`Transaction.commit`), and
    a `flagged` one its committed state's finite flags (`transaction.unfinite_state`)."""
    from dew.training.transaction import unfinite_state

    params = drawn(0)
    state = optimizer.init(params)
    paths, structure = jax.tree_util.tree_flatten_with_path(state)

    def update(fields, gradients, params):
        updates, state = optimizer.update(gradients, structure.unflatten(fields), params)
        moved = optax.apply_updates(params, updates)
        reported = summaries(Inspection(every=1), params, gradients, updates, moved) if sampled else {}
        flags = unfinite_state({"params": moved, "opt_state": state}) if flagged else None
        return jax.tree.leaves(state), stacked(reported, jnp.asarray(a=True)), flags

    traced = jax.make_jaxpr(update)([leaf for _, leaf in paths], params, params)
    equations, _ = flattened(traced.jaxpr, traced.jaxpr.invars, traced.consts)
    cut, _, _ = chunks(equations, traced.jaxpr.invars[:len(paths)],
                       [leaf.size * leaf.dtype.itemsize for _, leaf in paths])
    return [sorted(jax.tree_util.keystr(paths[index][0]) for index in chunk) for chunk in cut]


def test_a_commit_reading_its_states_finite_flags_brings_each_parameters_moments_apart():
    """An update reading its committed state's finite flags (`transaction.unfinite_state`: a flag a leaf,
    stacked with Adam's integer count's, a literal True) cuts its moments as it does without them
    (`chunks`): the flags are a few words of each leaf, a literal among them one of its own, and join no
    leaves. Read as joining them, a host-resident state came to the device in one chunk, its moments whole,
    and a spilled step held more temporaries than the same step with its moments on the device."""
    assert cut_of(optax.adam(1e-3), flagged=True) == cut_of(optax.adam(1e-3))
    assert len(cut_of(optax.adam(1e-3))) > 1


def rated() -> optax.GradientTransformation:
    """Updates scaled by a rate its state holds as a weakly typed scalar, as `optax.inject_hyperparams`
    holds a Python float's."""
    def update(updates, state, params=None):
        del params
        return jax.tree.map(lambda leaf: leaf * state["rate"], updates), state
    return optax.GradientTransformation(lambda params: {"rate": jnp.asarray(0.1)}, update)


def a_staged_commit_holds_two_layers_of_host_resident_moments_at_once():
    """On a GPU, whose pinned host memory is apart from its own: AdamW's commit over eight layers' moments in
    pinned host memory, staged a layer at a time, compiles to temporaries of at most two layers' moments, the
    two chunks its trace measures (`dew.training.staging.measured`). Its chunks' barriers hold it
    there: without them XLA fetched the moments ahead, as the whole fetch behind the gradient did, 11.5 MB of
    the 16.8 on an H100 against 3.2 staged, and 4.2 MB on an A100 (row 3526's residency probe)."""
    device = jax.devices()[0]
    host = make_single_device_sharding(device, memory_kind="pinned_host")
    params = {f"layer{index}": jnp.ones((512, 512), jnp.float32) for index in range(8)}
    optimizer = optax.adamw(1e-3)
    state = jax.device_put(optimizer.init(params), host)
    shardings = jax.tree.map(lambda _: host, state)

    def commit(state, gradients, params):
        updates, new = optimizer.update(gradients, state, params)
        return new, optax.apply_updates(params, updates)

    def chunked(resting, gradients, params):
        return staged(commit, resting, shardings, (gradients, params), gradients)

    memory = jax.jit(chunked).lower(state, params, params).compile().memory_analysis()
    assert memory is not None
    assert memory.temp_size_in_bytes <= 2 * (2 * 512 * 512 * 4)


def test_a_staged_commit_over_a_stacked_leaf_takes_it_a_layer_at_a_time_as_the_whole_commit():
    """AdamW's commit over a scanned stack's leaf, its eight layers' moments in pinned host memory beside a
    leaf of no layers, staged (`staged`: the stack's chunk a layer at a time, `layered`), is on par from
    float64 with the commit over the moments fetched whole (check 1): its parameters and both moments."""
    device = jax.devices()[0]
    host = make_single_device_sharding(device, memory_kind="pinned_host")
    optimizer = optax.adamw(1e-2)

    def draw(seed):
        rng = np.random.default_rng([7, seed])
        params = {"stack": jnp.asarray(rng.standard_normal((8, 16, 24)), jnp.float32),
                  "bias": jnp.asarray(rng.standard_normal((24,)), jnp.float32)}
        gradients = jax.tree.map(lambda leaf: jnp.asarray(rng.standard_normal(leaf.shape), jnp.float32),
                                 params)
        return optimizer.update(gradients, optimizer.init(params), params)[1], gradients, params

    def commit(state, gradients, params):
        updates, new = optimizer.update(gradients, state, params)
        return new, optax.apply_updates(params, updates)

    def chunked(state, gradients, params):
        shardings = jax.tree.map(lambda _: host, state)
        return staged(commit, jax.device_put(state, host), shardings, (gradients, params), gradients)

    assert_as_exact(jax.jit(chunked), dew_path(jax.jit(commit)), draw, "a stacked leaf's staged commit",
                    seeds=16)


def a_staged_commit_reads_a_stacked_leaf_a_layer_at_a_time():
    """On a GPU: AdamW's commit over a scanned stack's one leaf of eight layers, its moments in pinned host
    memory, staged, compiles to temporaries of at most two layers' moments: the stack's chunk is read a layer
    at a time (`staging.layered`), where a chunk of whole leaves held all eight layers' moments at once."""
    device = jax.devices()[0]
    host = make_single_device_sharding(device, memory_kind="pinned_host")
    params = {"stack": jnp.ones((8, 512, 512), jnp.float32)}
    optimizer = optax.adamw(1e-3)
    state = jax.device_put(optimizer.init(params), host)
    shardings = jax.tree.map(lambda _: host, state)

    def commit(state, gradients, params):
        updates, new = optimizer.update(gradients, state, params)
        return new, optax.apply_updates(params, updates)

    def chunked(resting, gradients, params):
        return staged(commit, resting, shardings, (gradients, params), gradients)

    memory = jax.jit(chunked).lower(state, params, params).compile().memory_analysis()
    assert memory is not None
    assert memory.temp_size_in_bytes <= 2 * (2 * 512 * 512 * 4), memory.temp_size_in_bytes
