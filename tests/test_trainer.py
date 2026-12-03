"""The general trainer on a small objective: the loop, checkpoints, resume,
validation, the rejected mixed-precision step and the custom step.

Nothing here knows a modality. The objective is a two-output affine map, the
data is synthetic, and what is asserted is what the trainer owns: the step
count, what lands on disk and when, what a resume restores, what reaches the
tracker, and what a failure does to the run.

Local resume combines Dew's run and data-position policies; Orbax oracles the stored state.
"""

import collections
import dataclasses
import itertools
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import BATCH, FEATURES, Counting, Features, Regression, dataset, raw_leaf, val_batches
from flax.core import freeze as frozen_dict
from recording import RecordingTracker, preempting
from reference_error import as_given, assert_as_exact
from token_support import write_token_corpus

from dew.data import Memory, presets
from dew.data.compile import compile
from dew.data.dataset import Loader
from dew.data.pipeline import Pipeline
from dew.data.sources.tokens import TokenFiles
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.objectives.base import Aux, Objective
from dew.objectives.lm import LMObjective
from dew.optim import Muon, OptimConfig
from dew.state import TrainState
from dew.training import Checkpoints, Layout, MeshSpec, Trainer, TrainerAdvanced
from dew.training.runtime import Preempted


def endless():
    """A stream without get_state."""
    source = Counting()
    while True:
        yield next(source)


def make_trainer(tmp_path=None, objective=None, optimizer=None, keep=3, advanced=None, **kwargs):
    checkpoints = None if tmp_path is None else Checkpoints(str(tmp_path / "run"), keep=keep)
    return Trainer(
        Regression() if objective is None else objective,
        optax.sgd(0.1) if optimizer is None else optimizer,
        key=jax.random.key(0),
        advanced=dataclasses.replace(advanced or LOOSE, layout=LOOSE.layout),
        checkpoints=checkpoints,
        **kwargs,
    )


# --------------------------------------------------------------------------
# The loop
# --------------------------------------------------------------------------

class TokenRegression(Regression):
    counts_tokens = True

    def scored_tokens(self, batch):
        return batch["index"] + 1


class PaddedTokenRegression(TokenRegression):
    """`TokenRegression` whose rows each hold four token positions (`row_tokens`, from the batch's shape),
    of which a row of step `k` scores `k + 1`."""

    def row_tokens(self, batch):
        return 4


def test_a_run_records_where_its_optimizers_split_sent_each_parameter():
    """A run whose optimizer splits by Muon's rule records, as it starts, where the split sent each
    parameter (`FitStarted.groups`, `dew.optim.muon_partition`): the regression's kernel to Muon, its bias
    to AdamW, each where the optimizer's own dimension numbers send it. A run of an optimizer it was
    handed built records none (row 2087)."""
    from dew.optim import muon_weight_dimension_numbers
    from dew.telemetry.records import FitStarted

    def started(optimizer):
        tracker = RecordingTracker()
        state = make_trainer(optimizer=optimizer, tracker=tracker).fit(dataset(), steps=1)
        (record,) = [value for _, value in tracker.artifacts if isinstance(value, FitStarted)]
        return record.groups, state.variables["params"]

    groups, params = started(OptimConfig(optimizer=Muon(), lr=1e-2))
    # Each parameter's dimension numbers whole, or None where Muon takes none.
    numbers = jax.tree_util.tree_leaves_with_path(muon_weight_dimension_numbers(params),
                                                  is_leaf=lambda leaf: not isinstance(leaf, Mapping))
    assert groups is not None
    muon = {jax.tree_util.keystr(path): leaf is not None for path, leaf in numbers}
    assert muon == {path: placed == "muon" for path, placed in groups.items()}
    assert sorted(placed == "muon" for placed in groups.values()) == [False, True]
    assert started(None)[0] is None


def test_a_runs_start_reports_each_phase_it_took_once():
    """A run's start reports each phase's seconds (data, state's start, first read, fit check, compile,
    placement, evaluations' warming) and the rest to its first step (`startup/other_seconds`) once, beside
    its first logged step's scalars; a fresh start that took the lowering begun beside its compile says so
    (`startup/start_overlapped`): its algebra passed once (row 6847)."""
    tracker = RecordingTracker()
    trainer = make_trainer(objective=Features(), tracker=tracker)
    trainer.fit(dataset(val=val_batches(3)), steps=3, log_every=1, eval_every=2)
    reported = [{name: value for name, value in scalars.items() if name.startswith("startup/")}
                for _, scalars in tracker.scalars]
    [first] = [phases for phases in reported if phases]
    seconds = {f"startup/{name}_seconds"
               for name in ("data", "start", "read", "check", "compile", "place", "warm", "other")}
    assert set(first) == seconds | {"startup/start_overlapped"} and first["startup/start_overlapped"] == 1
    assert all(first[name] >= 0 for name in seconds) and reported[0] == first
    # A run that logs no step reports its start with its outcome, once.
    quiet = RecordingTracker()
    make_trainer(objective=Features(), tracker=quiet).fit(dataset(), steps=2, log_every=100)
    started = [name for _, scalars in quiet.scalars for name in scalars if name.startswith("startup/")]
    assert sorted(started) == sorted(seconds | {"startup/start_overlapped"})


LOOSE = TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0))
LM_CONTEXT = 6
LM_ROWS = 8


def lm_data() -> Pipeline:
    """Batches of eight rows of seven real ids, read again and again: each step commits its rows'
    48 targets, the most they hold (`Objective.row_tokens`)."""
    rows = (np.arange(2 * LM_ROWS * (LM_CONTEXT + 1), dtype=np.int32) % 13).reshape(-1, LM_CONTEXT + 1)
    return Pipeline(Memory({"text": rows})).repeat().batch(LM_ROWS)


# The threads Orbax writes checkpoints on, by the names orbax-checkpoint 0.12 gives them: its
# asynchronous save, its metadata stores' executors, its deleter and the event loops it runs.
WRITERS = ("async_save", "metadata_store", "DeleterThread", "ScanThread", "_run_loop", "_run_event_loop")


class Keyed(Regression):
    """Loss scaled by the step key, so the key stream is observable in the parameters.

    Scaling multiplies the gradients, which a constant offset would not, so two
    runs that draw different keys land in different places.
    """

    def loss(self, variables, batch, step):
        base, aux = super().loss(variables, batch, step)
        factor = 1.0 + 0.01 * jax.random.normal(step.key, ())
        return base * factor, aux


def drawn(seed=0, opened=None, diverge=None):
    """A plain generator, without a position of its own: each batch drawn
    from `seed`'s stream, or from fresh entropy with `seed=None`. With
    `opened` (a list counting the generator's openings) and `diverge`, the
    batches past index `diverge` differ on each opening."""
    if opened is not None:
        opened.append(None)
    rng = np.random.default_rng(seed)
    for index in itertools.count():
        if diverge is not None and index == diverge + 1:
            rng = np.random.default_rng([seed, len(opened)])
        x = rng.normal(size=(BATCH, FEATURES)).astype(np.float32)
        yield {"x": x, "y": 2 * x[:, :2]}


def stream(reader):
    return Loader(reader, None, batch=BATCH, records=None)


def preempted(tmp_path, data, at=3, steps=6):
    """`data` trained toward `steps` and preempted when step `at` is logged, its checkpoint written."""
    with pytest.raises(Preempted):
        make_trainer(tmp_path).fit(data, steps=steps, log_every=1, observe=preempting(at))
    assert Checkpoints(str(tmp_path / "run")).latest is not None


# --------------------------------------------------------------------------
# Checkpoints: what lands, when, and what a resume gets back
# --------------------------------------------------------------------------


def held_lm_trainer(container=dict, advanced=None, **settings):
    """A one-layer LM trainer over held weights, which the objective holds
    in `container` (Flax's FrozenDict, say)."""
    model = CausalTransformer(vocab_size=32, emb_features=8, num_layers=1, num_heads=1,
                              mlp_features=16, max_seq_len=8)
    weights = jax.jit(LMObjective(model, seq_len=4).init)(jax.random.key(0))
    objective = LMObjective(model, seq_len=4, variables=container(weights), ema_decay=0.999)
    return Trainer(objective, optax.adam(1e-3), key=jax.random.key(0),
                   advanced=dataclasses.replace(advanced or LOOSE, layout=LOOSE.layout),
                   **settings), objective, weights


def test_native_frozen_variables_train_save_and_resume_as_plain_ones(tmp_path):
    """A FrozenDict of variables, Flax's own container, trains, saves and
    resumes as the same tree of dicts does, to the same numbers, and a
    supplied state holding one fits: the trainer holds every tree as dicts."""
    from flax.core import FrozenDict

    batch = {"text": jnp.tile(jnp.arange(1, 6, dtype=jnp.int32)[None], (jax.device_count(), 1))}

    def trained(container, directory, steps):
        trainer, _, _ = held_lm_trainer(container, checkpoints=Checkpoints(str(directory)))
        state, _, _ = trainer.place()
        step = trainer.compile(state, batch)
        for _ in range(steps):
            state, *_ = step(state, batch)
        trainer.checkpoints.save(int(state.step), state)
        trainer.checkpoints.wait()
        return trainer, state

    _, frozen = trained(FrozenDict, tmp_path / "frozen", 2)
    assert type(frozen.variables) is dict and type(frozen.variables["params"]) is dict
    _, resumed = trained(FrozenDict, tmp_path / "frozen", 2)
    _, plain = trained(dict, tmp_path / "plain", 4)
    assert int(resumed.step) == 4
    for got, want in zip(jax.tree.leaves((resumed.variables, resumed.opt_state)),
                         jax.tree.leaves((plain.variables, plain.opt_state)), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    regression = make_trainer(objective=Regression())
    supplied = regression.initial_state()
    assert int(regression.fit(dataset(), steps=1, state=supplied.replace(
        variables=FrozenDict(supplied.variables))).step) == 1


def test_a_runs_checkpoint_opens_with_orbax_alone(tmp_path):
    """A step is Orbax PyTree items, its model and the rest of its state: Orbax's own manager reads the
    state's fields by name, the PRNG key as its key data, which the implementation the step records
    (`custom["keys"]`) wraps back into the run's key, and an EMA leaf the metadata lists as byte
    planes decodes to the run's average bit for bit, as the checkpoint guide says."""
    import orbax.checkpoint as ocp

    trainer, _, _ = held_lm_trainer(checkpoints=Checkpoints(str(tmp_path)))
    state, _, _ = trainer.place()
    batch = {"text": jnp.tile(jnp.arange(1, 6, dtype=jnp.int32)[None], (jax.device_count(), 1))}
    step = trainer.compile(state, batch)
    for _ in range(2):
        state, *_ = step(state, batch)
    trainer.checkpoints.save(int(state.step), state)
    trainer.checkpoints.wait()

    items = ("model", "resume")
    manager = ocp.CheckpointManager(str(tmp_path), item_handlers={
        name: ocp.PyTreeCheckpointHandler() for name in items})
    read = manager.restore(manager.latest_step(), args=ocp.args.Composite(**{
        name: ocp.args.PyTreeRestore() for name in items}))
    tree = {name: value for item in items for name, value in dict(read[item]).items()}
    custom = manager.metadata(manager.latest_step()).custom_metadata
    deltas = custom["deltas"]["ema"]
    assert int(tree["step"]) == int(state.step) == 2
    (impl,) = custom["keys"].values()
    key = jax.random.wrap_key_data(tree["key"], impl=impl)
    assert key.dtype == state.key.dtype
    np.testing.assert_array_equal(jax.random.key_data(key), jax.random.key_data(state.key))
    for got, want in zip(jax.tree.leaves(tree["variables"]), jax.tree.leaves(state.variables), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    weights = {jax.tree_util.keystr(path): np.asarray(leaf)
               for path, leaf in jax.tree_util.tree_flatten_with_path(tree["variables"])[0]}
    averages = dict(jax.tree_util.tree_flatten_with_path(state.ema)[0])
    decoded = 0
    for path, stored in jax.tree_util.tree_flatten_with_path(tree["ema"])[0]:
        name, want = jax.tree_util.keystr(path), np.asarray(averages[path])
        if name in deltas:
            live = weights[name]
            unsigned = np.dtype(f"uint{8 * live.dtype.itemsize}")
            planes = np.asarray(stored)
            bits = sum(planes[k].astype(unsigned) << unsigned.type(8 * k) for k in range(len(planes)))
            stored, decoded = (live.view(unsigned) ^ bits).view(live.dtype), decoded + 1
        np.testing.assert_array_equal(np.asarray(stored), want)
    assert decoded == len(deltas) > 0


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def a_cuda_lm_repeats_and_resumes_bit_exactly_with_deterministic_ops(tmp_path, dtype):
    """Repeated token IDs share embedding-gradient updates. CUDA's default
    scatter-add order is not repeatable; conftest enables deterministic ops
    before the backend opens. Check every state leaf, not just parameters.
    bf16 at the default precision runs the head that rounds its logits and
    their gradient to bf16, and resumes bit-exactly too."""
    from dew.data import Loading

    corpus = write_token_corpus(tmp_path / "tokens", np.tile(np.arange(8), 256), tokenizer="symbols",
                                vocab_size=8)
    data = compile(TokenFiles(corpus.train).pipe(presets.token_windows, seq_len=16, batch=8).read(
        "memory").loading(Loading(workers=0)))
    model = CausalTransformer(vocab_size=8, emb_features=16, num_layers=1,
                              num_heads=2, mlp_features=32, max_seq_len=32, dtype=dtype)
    objective = LMObjective(model, seq_len=16, ema_decay=None)

    def trainer(checkpoints=None):
        return Trainer(objective, optax.adamw(1e-3), key=jax.random.key(0),
                       checkpoints=checkpoints)

    baseline = trainer().fit(data, steps=3)
    repeated = trainer().fit(data, steps=3)
    split = trainer(Checkpoints(str(tmp_path / "checkpoints")))
    prefix = split.fit(data, steps=2, checkpoint_every=1)
    restarted = trainer(Checkpoints(str(tmp_path / "checkpoints")))
    restored, _, position = restarted.place()
    assert position is not None
    resumed = restarted.fit(data, steps=3, checkpoint_every=1)
    for actual, expected in ((restored, prefix), (repeated, baseline), (resumed, baseline)):
        assert jax.tree.structure(actual) == jax.tree.structure(expected)
        for left, right in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
            np.testing.assert_array_equal(np.asarray(raw_leaf(left)), np.asarray(raw_leaf(right)))


REPEATED_CONV_STEPS = """
import sys

import jax
import numpy as np
import optax

from dew._cache import enable_compilation_cache
from dew.diffusion import presets
from dew.inputs import Field, InputSpec
from dew.objectives.diffusion import DiffusionObjective
from dew.nn.backbones import SimpleDiT
from dew.sampling import Euler
from dew.training import Trainer

enable_compilation_cache(sys.argv[2])
model = SimpleDiT(patch_size=2, emb_features=64, num_layers=2, num_heads=2, mlp_ratio=2)
objective = DiffusionObjective(model, presets.Flow()(), InputSpec(Field("image", (16, 16, 3))), guidance=None,
                               solver=Euler(), steps=2, ema_decay=None)
trainer = Trainer(objective, optax.adam(1e-3), key=jax.random.key(0))
state = trainer.initial_state()
batch = {"image": np.random.default_rng(0).integers(0, 256, (32, 16, 16, 3)).astype(np.uint8)}
step = trainer.compile(state, batch)
for _ in range(2):
    state, *_ = step(state, batch)
leaves = jax.tree.leaves(jax.tree.map(lambda leaf: jax.random.key_data(leaf)
                                      if jax.dtypes.issubdtype(leaf.dtype, jax.dtypes.prng_key)
                                      else leaf, state))
np.savez(sys.argv[1], *[np.asarray(leaf) for leaf in leaves])
"""


def a_conv_model_trains_to_the_bit_again_after_another_run_measured_kernels_into_its_cache(tmp_path):
    """XLA chooses a convolution's cuDNN algorithm and a GEMM's cuBLAS one per
    process, so only a second process shows whether it agrees. Two fresh
    processes train a DiT (a convolution embeds its patches) two Adam steps
    under the cuda lane's flags, with a run between them that measures its
    kernels, as XLA does by default, into their cache; every state leaf of
    the second agrees with the first's. JAX's executable cache is off, so
    each process compiles."""
    from lane_environment import REPEATABLE_GPU_FLAGS, without_flags

    root = Path(__file__).resolve().parents[1]
    # The lane's flags and the picks settings conftest and gpu-run named stay out of the three runs.
    named = (*(flag.split("=")[0] for flag in REPEATABLE_GPU_FLAGS),
             "--xla_gpu_per_fusion_autotune_cache_dir", "--xla_gpu_experimental_autotune_cache_mode")
    flags = without_flags(os.environ.get("XLA_FLAGS", ""), *named).split()
    environment = {**os.environ, "JAX_PLATFORMS": "cuda", "PYTHONPATH": str(root / "src"),
                   "JAX_ENABLE_COMPILATION_CACHE": "false"}
    lane = {**environment, "XLA_FLAGS": " ".join([*flags, *REPEATABLE_GPU_FLAGS])}
    measuring = {**environment, "XLA_FLAGS": " ".join(flags)}
    cache = tmp_path / "cache"

    def trained(name: str, env: dict[str, str]):
        out = tmp_path / f"{name}.npz"
        done = subprocess.run([sys.executable, "-c", REPEATED_CONV_STEPS, str(out), str(cache)], env=env,
                              capture_output=True, text=True, timeout=600)
        assert done.returncode == 0, done.stderr
        return np.load(out)

    first = trained("first", lane)
    trained("measuring", measuring)
    assert any((cache / "autotune").rglob("*.pb"))
    again = trained("again", lane)
    assert first.files == again.files
    for name in first.files:
        np.testing.assert_array_equal(first[name], again[name])


def held_state(params, ema):
    """A train state that holds `params` and `ema` and scalars beside them."""
    count = jnp.zeros((), jnp.int32)
    return TrainState(step=count, microstep=count, updates=count, variables=params,
                      opt_state={"count": count}, ema=ema,
                      key=jax.random.key_data(jax.random.key(0)), scale=None,
                      window_size=jnp.ones((), jnp.int32), accumulation=None)


# --------------------------------------------------------------------------
# Local checkpoints
# --------------------------------------------------------------------------

def local_trainer(tmp_path, advanced=None, **kwargs):
    return Trainer(
        Regression(), optax.sgd(0.1), key=jax.random.key(0),
        advanced=dataclasses.replace(advanced or LOOSE, layout=LOOSE.layout),
        checkpoints=Checkpoints(str(tmp_path / "run"), keep=4,
                                local_directory=str(tmp_path / "local"), local_every=2),
        **kwargs)


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# Divergence
# --------------------------------------------------------------------------

class Targeted(Objective):
    """A scalar `p` at 0 and the squared error of each row's `target`, the mean over its rows."""

    def fresh_variables(self, key, held):
        return {"params": {"p": jnp.zeros(())}}

    def loss(self, variables, batch, step):
        return jnp.square(batch["target"] - variables["params"]["p"]).mean(), Aux({})


# --------------------------------------------------------------------------
# The collections an objective writes back
# --------------------------------------------------------------------------

class Counted(Objective):
    """A `stats` collection the loss advances by one every step."""

    ema = None

    def fresh_variables(self, key, held):
        return {"params": {"w": jnp.ones((2,))}, "stats": {"seen": jnp.zeros(())}}

    def loss(self, variables, batch, step):
        loss = jnp.sum(variables["params"]["w"] ** 2)
        return loss, Aux({}, variables={"stats": {"seen": variables["stats"]["seen"] + 1}})


MAPPINGS = {"dict": dict, "frozen": frozen_dict, "ordered": collections.OrderedDict}
"""The kinds of mapping a caller's tree may hold its collections in."""


def held_count(kind: str, container: str, count) -> dict:
    """A `stats` collection of `count`, `{"count": count}` in a mapping of `kind`, as `container` holds
    it: the mapping itself, or in a list or a tuple."""
    node = MAPPINGS[kind]({"count": count})
    return {"seen": node if container == "mapping" else [node] if container == "list" else (node,)}


def counted(stats):
    """The count `held_count` holds."""
    seen = stats["seen"]
    return (seen if isinstance(seen, Mapping) else seen[0])["count"]


class Kinded(Counted):
    """`Counted`, its count starting in mappings of `started`'s kind and written back in `written`'s,
    each held as `container` holds it (`held_count`)."""

    def __init__(self, started: str, written: str, container: str):
        self.started, self.written, self.container = started, written, container

    def fresh_variables(self, key, held):
        stats = held_count(self.started, self.container, jnp.zeros(()))
        return {"params": {"w": jnp.ones((2,))}, "stats": stats}

    def loss(self, variables, batch, step):
        loss = jnp.sum(variables["params"]["w"] ** 2)
        stats = held_count(self.written, self.container, counted(variables["stats"]) + 1)
        return loss, Aux({}, variables={"stats": stats})


@pytest.mark.parametrize("container", ["mapping", "list", "tuple"])
@pytest.mark.parametrize("kind", list(MAPPINGS))
@pytest.mark.parametrize("entry", ["init", "supplied", "write-back"])
def test_a_tree_of_any_kind_of_mapping_is_held_as_dicts_where_it_enters(tmp_path, entry, kind, container):
    """A tree a run is handed holds its collections in any kind of mapping (a dict, a Flax
    `FrozenDict`, an `OrderedDict`), under a list or a tuple too: where the objective's init returns
    it, where a supplied state holds it and where the loss writes it back, the state holds it as
    dicts, so every step's tree has one structure and the run counts every step; the collection is no
    parameter the optimizer holds moments of, and its checkpoint restores its count."""
    objective = Kinded(kind if entry == "init" else "dict", kind if entry == "write-back" else "dict",
                       container)
    trainer = make_trainer(tmp_path, objective=objective, optimizer=optax.adamw(1e-2, weight_decay=1.0))
    supplied = None
    if entry == "supplied":
        initial = trainer.initial_state()
        stats = held_count(kind, container, counted(initial.variables["stats"]))
        supplied = dataclasses.replace(initial, variables={**initial.variables, "stats": stats})
    state = trainer.fit(dataset(), steps=3, log_every=1, state=supplied)
    others = [node for node in jax.tree.leaves(
        state, is_leaf=lambda node: isinstance(node, Mapping) and type(node) is not dict)
        if isinstance(node, Mapping)]
    assert not others and float(counted(state.variables["stats"])) == 3.0
    assert set(state.opt_state[0].mu) == {"w"}
    trainer.checkpoints.wait()
    restored, _ = trainer.checkpoints.restore()
    assert float(counted(restored["variables"]["stats"])) == 3.0


@jax.tree_util.register_pytree_node_class
class MomentumRecord(Mapping):
    """An optimizer's state that is a mapping of its own kind, read by attribute: its momentum."""

    def __init__(self, momentum):
        self.momentum = momentum

    def __getitem__(self, key):
        return {"momentum": self.momentum}[key]

    def __iter__(self):
        return iter(("momentum",))

    def __len__(self):
        return 1

    def tree_flatten(self):
        return (self.momentum,), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)


def recorded_momentum() -> optax.GradientTransformation:
    """Momentum kept in a `MomentumRecord`."""
    def init(params):
        return MomentumRecord(jax.tree.map(jnp.zeros_like, params))

    def update(updates, state, params=None):
        momentum = jax.tree.map(lambda held, gradient: 0.9 * held + gradient, state.momentum, updates)
        return jax.tree.map(lambda held: -1e-2 * held, momentum), MomentumRecord(momentum)

    return optax.GradientTransformation(init, update)


def test_a_supplied_state_keeps_an_optimizer_record_that_is_a_mapping_of_its_own_kind(tmp_path):
    """Only container mappings become dicts where a state enters: an optimizer's record that is a
    mapping of its own kind stays one, its fields read as its update reads them."""
    trainer = make_trainer(tmp_path, objective=Counted(), optimizer=recorded_momentum())
    state = trainer.fit(dataset(), steps=2, log_every=1, state=trainer.initial_state())
    assert int(state.step) == 2 and isinstance(state.opt_state, MomentumRecord)


# --------------------------------------------------------------------------
# The EMA over a subtree
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# The custom step
# --------------------------------------------------------------------------


def alternating(gen, disc):
    def make_step(objective, optimizer):
        def step(state, batch):
            trainable = state.variables["params"]

            def player(name, optimizer, loss_of):
                def turn(operand):
                    # One player's step: its loss's gradient through its own optimizer, the other held.
                    loss, grads = jax.value_and_grad(loss_of)(trainable, batch)
                    updates, moved = optimizer.update(grads[name], state.opt_state[name], trainable[name])
                    params = {**trainable, name: optax.apply_updates(trainable[name], updates)}
                    return params, {**state.opt_state, name: moved}, loss
                return turn

            params, opt_state, loss = jax.lax.cond(
                state.microstep % 2 == 0, player("gen", gen, objective.generator_loss),
                player("disc", disc, objective.discriminator_loss), None)
            new_state = state.replace(
                microstep=state.microstep + 1,
                updates=state.updates + 1,
                opt_state=opt_state,
                variables={**state.variables, "params": params},
            )
            return new_state, loss, Aux({"player": (state.microstep % 2).astype(jnp.float32)})
        return step
    return make_step


def test_a_step_compiles_from_its_arrays_shapes_before_they_are_placed():
    """Compiling reads the parameters', optimizer state's and key's shapes
    and shardings, not their values, so a run compiles its step ahead of
    time, into the persistent cache, before it holds them on devices; the
    trainer's own settings (the window, the scaler) stay values. The loss's
    shape once folded the step into the key eagerly, which a key known only
    by its shape cannot do (fd591eb1)."""
    trainer, _, _ = held_lm_trainer()
    state, shardings, _ = trainer.place()

    def shape(leaf, sharding):
        return jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=sharding)

    abstract = dataclasses.replace(
        state, variables=jax.tree.map(shape, state.variables, shardings.variables),
        opt_state=jax.tree.map(shape, state.opt_state, shardings.opt_state),
        key=shape(state.key, shardings.key))

    compiled = trainer.compile(abstract, {"text": jax.ShapeDtypeStruct((8, 5), jnp.int32)})
    batch = {"text": jnp.zeros((8, 5), jnp.int32)}
    # The same step compiled from placed arrays of the same values: one program, so the step compiled
    # from shapes alone computes its loss and its update bit for bit as it does.
    placed, _, _ = trainer.place()
    concrete = trainer.compile(placed, batch)
    advanced, loss, _, finite, _, _ = jax.block_until_ready(compiled(state, batch))
    again, their_loss, _, _, _, _ = jax.block_until_ready(concrete(placed, batch))
    assert np.array_equal(np.asarray(loss), np.asarray(their_loss))
    assert all(np.array_equal(np.asarray(mine), np.asarray(theirs)) for mine, theirs in
               zip(jax.tree.leaves(advanced.variables), jax.tree.leaves(again.variables), strict=True))
    assert int(advanced.step) == 1 and bool(finite)

    # And its loss is the objective's own: the shape-compiled step against `scalar_loss` on drawn
    # batches from a state placed afresh (check 1), each step on a copy of the state it consumes.
    from dew.objectives.base import Step

    fresh, _, _ = trainer.place()
    key = Step(fresh.microstep, jax.random.fold_in(fresh.key, fresh.step), None)
    weights = jax.device_get(fresh.variables)

    def draw(seed):
        return weights, np.random.default_rng([0x5E9, seed]).integers(0, 32, (8, 5)).astype(np.int32)

    @as_given
    def stepped(variables, text):
        return compiled(jax.tree.map(jnp.copy, fresh), {"text": jnp.asarray(text)})[1]

    def objective(variables, text):
        return trainer.objective.scalar_loss(variables, {"text": text}, key)[0]

    assert_as_exact(stepped, objective, draw, "the shape-compiled step's loss", seeds=8)


def test_a_state_built_from_a_held_tree_steps_without_freeing_the_tree():
    """A state the trainer builds eagerly from the objective's held tree (`Trainer.initial_state`),
    stepped on one device, whose step takes its arguments' shardings and donates them: the objective's
    held arrays stay alive, since the state holds buffers of its own, as a placed state does
    (`distributed.placed_held`)."""
    trainer, objective, _ = held_lm_trainer()
    trainer.device_mesh = MeshSpec().build(jax.devices()[:1])
    state = trainer.initial_state()
    batch = {"text": jnp.arange(1, 6, dtype=jnp.int32)[None]}
    stepped, *_ = trainer.compile(state, batch)(state, batch)
    jax.block_until_ready(stepped)
    assert not any(leaf.is_deleted() for leaf in jax.tree.leaves(objective.variables))


class PoisonedThird(Counting):
    """`Counting`'s batches, the third's features not finite: its loss and gradient are."""

    def __next__(self):
        batch = super().__next__()
        if batch["index"][0] == 2:
            batch = {**batch, "x": np.full_like(batch["x"], np.nan)}
        return batch
