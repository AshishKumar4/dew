"""The general training loop on a two-output affine model, including resume and custom steps.

Local resume combines Dew's run and data-position policies; Orbax oracles the stored state.
"""

import dataclasses
import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import Counting, Regression, dataset, raw_leaf, val_batches
from flax.core import freeze as frozen_dict
from recording import RecordingTracker
from reference_error import as_given, assert_as_exact, assert_fp32_reduction_bound, assert_rows_near
from room_support import Landing, Quoted, nospace, scheduled
from token_support import write_token_corpus

from dew.data import presets
from dew.data.compile import compile
from dew.data.sources.tokens import TokenFiles
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.objectives.base import Aux, Objective
from dew.objectives.lm import LMObjective
from dew.training import Best, Checkpoints, Cooldowns, Layout, MeshSpec, Plateau, ProfileWindow, Trainer


def make_trainer(tmp_path=None, objective=None, optimizer=None, keep=3, **kwargs):
    checkpoints = None if tmp_path is None else Checkpoints(str(tmp_path / "run"), keep=keep)
    return Trainer(
        Regression() if objective is None else objective,
        optax.sgd(0.1) if optimizer is None else optimizer,
        key=jax.random.key(0),
        checkpoints=checkpoints,
        **LOOSE,
        **kwargs,
    )


class TokenRegression(Regression):
    counts_tokens = True

    def scored_tokens(self, batch):
        return batch["index"] + 1


class PaddedTokenRegression(TokenRegression):
    """`TokenRegression` whose rows each hold four token positions (`row_tokens`, from the batch's shape),
    of which a row of step `k` scores `k + 1`."""

    def row_tokens(self, batch):
        return 4


class RowMeanRegression(Regression):
    """`Regression` whose loss is a mean over the batch's real rows (`Objective.row_mean`), which adds across
    a batch's parts as across a step's microbatches."""

    def loss(self, variables, batch, step):
        errors = jnp.mean((self.model.apply(variables, batch["x"]) - batch["y"]) ** 2, axis=-1)
        return self.row_mean(errors, batch), Aux({"probe": jnp.asarray(1.0)})


class Microbatched(RowMeanRegression):
    """`RowMeanRegression` whose loss traces no batch of more than eight rows: a 16-row step's microbatch at
    `split=2`, as every validation program of its run must read too."""

    def loss(self, variables, batch, step):
        assert batch["x"].shape[0] <= 8, batch["x"].shape
        return super().loss(variables, batch, step)


def test_a_run_scores_its_validation_a_training_microbatch_at_a_time():
    """A run whose step reads its 16-row batch in two microbatches (`split=2`) scores each 16-row validation
    batch, and a last one of 12 rows, a microbatch at a time (`Evaluator.microbatch`), in the shape its step
    trains in: its objective traces no batch of more than eight rows; its loss is the whole pass's, every row
    once, as float64 reads it from the weights the pass scores (the step's average). An 8 x B300 run's
    validation read twice a microbatch's rows a device."""
    def validated():
        source = Counting(16)
        for _ in range(3):
            yield next(source)
        tail = next(source)
        yield {name: column[:12] for name, column in tail.items()}

    tracker = RecordingTracker()
    state = make_trainer(objective=Microbatched(), tracker=tracker, split=2).fit(
        dataset(train=lambda: Counting(16), val=validated, batch=16), steps=4, log_every=1, eval_every=2)
    (loss,) = [scalars["val/loss"] for at, scalars in tracker.scalars if at == 4 and "val/loss" in scalars]
    dense = {name: np.asarray(value, np.float64)
             for name, value in state.averaged["params"]["Dense_0"].items()}
    errors = np.concatenate([
        np.mean((np.asarray(batch["x"], np.float64) @ dense["kernel"] + dense["bias"]
                 - np.asarray(batch["y"], np.float64)) ** 2, axis=-1) for batch in validated()])
    assert errors.shape == (60,)
    assert_fp32_reduction_bound([loss], [float(np.mean(errors))], [float(np.mean(np.abs(errors)))],
                                terms=60 * 2)


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("explicit", [(), ("data",)], ids=["auto", "explicit"])
def test_a_step_read_in_microbatches_over_rows_a_data_axis_splits_trains_as_it_trains_whole(explicit):
    """A run whose data axis splits each step's 16 rows over its devices, Auto or Explicit (its rows' types
    carrying the split), reads them in two microbatches (`split=2`) and lands at the weights the run reading
    them whole does (row 19888: an Explicit axis refused every split)."""
    def trained(split: int):
        mesh = MeshSpec(explicit=explicit)
        return make_trainer(objective=RowMeanRegression(), split=split, mesh=mesh).fit(
            dataset(train=lambda: Counting(16), batch=16), steps=3, log_every=3)

    whole, split = (jax.device_get(trained(count).variables["params"]) for count in (1, 2))
    for got, want in zip(jax.tree.leaves(split), jax.tree.leaves(whole), strict=True):
        assert_rows_near(np.asarray(got), np.asarray(want), "split", scaled=1e-5)


REFUSED = "CUDA_ERROR_INVALID_VALUE at a validation graph's build"


class FailingOnce(Regression):
    """A regression whose first live validation batch fails as a device refusing a program would."""

    failed = False
    seconds = 0.0

    def _validation_report(self, variables, batch, step, *, loss, evaluate):
        if not self.failed and not any(isinstance(leaf, jax.ShapeDtypeStruct)
                                       for leaf in jax.tree.leaves(variables)):
            type(self).failed = True
            time.sleep(self.seconds)
            raise RuntimeError(REFUSED)
        return super()._validation_report(variables, batch, step, loss=loss, evaluate=evaluate)


class InterruptedWarm(Regression):
    """A regression whose validation programs' compile over shapes (a warm's) an interrupt ends."""

    def _validation_report(self, variables, batch, step, *, loss, evaluate):
        if any(isinstance(leaf, jax.ShapeDtypeStruct) for leaf in jax.tree.leaves(variables)):
            raise KeyboardInterrupt
        return super()._validation_report(variables, batch, step, loss=loss, evaluate=evaluate)


class FailingWarm(Regression):
    """A regression whose validation programs fail to compile over shapes (a warm's), as a device refusing a
    program would, and score as any do over the live weights."""

    def _validation_report(self, variables, batch, step, *, loss, evaluate):
        if any(isinstance(leaf, jax.ShapeDtypeStruct) for leaf in jax.tree.leaves(variables)):
            raise RuntimeError(REFUSED)
        return super()._validation_report(variables, batch, step, loss=loss, evaluate=evaluate)


class Copying(Landing):
    """`Landing`, which keeps the steps its local tier copied, in order."""

    def __init__(self, *given, **options):
        super().__init__(*given, **options)
        self.copied: list[int] = []

    def save_local(self, step, *args, **kwargs):
        self.copied.append(step)
        return super().save_local(step, *args, **kwargs)


def saves(root: Path, kind=Checkpoints, *given, local=False, **options):
    """`kind` of checkpoints under `root`, with a local tier that copies every second step where `local`."""
    tier = {"local_directory": str(root / "local"), "local_every": 2} if local else {}
    return kind(str(root / "run"), *given, **options, **tier)


def copied(root: Path):
    return saves(root, local=True)


class Ending(NamedTuple):
    """A run `fit` as given over three validation batches, and what it leaves."""

    fit: dict
    left: dict
    objective: type[Regression] = Regression
    saves: Callable[[Path], Checkpoints] | None = None
    train: Callable = Counting
    live: bool = False
    """Whether the run asks for a profile window, whose run compiles no validation program beside training:
    the first evaluation compiles them on the live path."""


MIDWAY = {"steps": 6, "log_every": 1, "eval_every": 2}
FINAL = {"steps": 4, "log_every": 1, "eval_every": 100}
LOCAL = {"steps": 3, "eval_every": 2, "stop": Plateau("loss", evals=10, split="val")}
WARM_FIRST = {"steps": 4, "log_every": 1, "eval_every": 3}

ENDINGS = {
    # No step is held for programs no warm compiles, saved before the first evaluation or not (row 17286: a
    # run's step 1 waited on a live validation pass, out of the memory its collectives' buffers had left).
    "live": Ending(WARM_FIRST, {"warmed": [], "scored": [3, 4]}, live=True),
    "live, saved first": Ending({**WARM_FIRST, "checkpoint_every": 1}, {"warmed": [], "scored": [3, 4]},
                                 live=True, saves=saves),
    "cooldown fails": Ending({**FINAL, "cooldowns": Cooldowns(at=(2,), length=2)}, {
        "at": 4, "failed": [2], "failures": [1.0], "cooled": [], "scored": [4]}, FailingOnce, saves=saves),
    "final fails": Ending(FINAL, {"at": 4, "failed": [4], "failures": [1.0], "scored": []}, FailingOnce),
    # Said where the run next waits for its evaluations, each of which then compiles its programs itself.
    "warm fails": Ending(MIDWAY, {"at": 6, "failures": [1.0], "scored": [2, 4, 6]}, FailingWarm),
    # The step's local copy and its persistent save are one, so the late scores and stopping state published
    # for the one are what a resume from the other reads, a best step's weights kept alone too (row 17772).
    "live, local": Ending(LOCAL, {"published": (True, True)}, live=True, saves=copied),
    "best weights, local": Ending(
        {**LOCAL, "checkpoint_final": False, "best": Best("val/loss", mode="min", weights_only=True)},
        {"published": (True, True), "kept": "weights"}, saves=copied),
    # A landed local copy is not written over by a save that then lands short, nor its step evaluated; the
    # final evaluation's winner is written, whatever the run's saves are.
    "live, local, save short": Ending(
        {"steps": 3, "eval_every": 2, "checkpoint_final": False},
        {"copied": [2], "scored": [3], "committed": [3]}, live=True,
        saves=lambda root: saves(root, Copying, {2}, local=True, keep=10)),
    # A due save refused for room is not tried again for the evaluation, which waits for the next (row 17774);
    # a stream that ends on it lands it before a final validation that then fails.
    "live, save refused": Ending(
        {"steps": 5, "eval_every": 2, "checkpoint_every": 2},
        {"refused": [2], "committed": [4, 5], "scored": [4, 5]}, live=True,
        saves=lambda root: saves(root, Quoted, scheduled({2: 1}), nospace, keep=10)),
    "final fails, last save refused": Ending(
        {"steps": 6, "checkpoint_every": 2, "eval_every": 4}, {"at": 2, "committed": [2]}, FailingOnce,
        saves=lambda root: saves(root, Quoted, scheduled({2: 1}), nospace, keep=10), train=val_batches(2)),
    "final fails, last save short": Ending(
        {"steps": 6, "checkpoint_every": 2, "eval_every": 4}, {"at": 2, "committed": [2]}, FailingOnce,
        saves=lambda root: saves(root, Landing, {2}, keep=10), train=val_batches(2)),
}


def rated() -> optax.GradientTransformation:
    """SGD whose rate its state holds, which a cooldown scales."""
    return optax.inject_hyperparams(optax.sgd)(learning_rate=0.1)


def logged(tracker: RecordingTracker, name: str) -> list[int]:
    """The steps that logged a scalar whose name begins with `name`."""
    return sorted({at for at, scalars in tracker.scalars if any(key.startswith(name) for key in scalars)})


def local_steps(root: Path) -> list[int]:
    return sorted(int(held.name) for held in Path(copied(root).local_path).iterdir() if held.name.isdigit())


@pytest.mark.parametrize("case", ENDINGS)
def test_a_run_trains_past_an_evaluation_or_the_save_before_it_failing(tmp_path, case):
    """A run trains past an evaluation that fails, or a warm of its programs beside training, counted to its
    tracker (`Evaluator.survived`), as every run does (row 21655), losing no training: a checkpoint due there
    lands before a live compile that could fail, and a step whose save a full disk refused goes unscored."""
    fit, left, objective, saved, train, live = ENDINGS[case]
    FailingOnce.failed = False
    tracker, held = RecordingTracker(), saved and saved(tmp_path)
    # A window past the run's end, which opens no capture.
    window = ProfileWindow(str(tmp_path / "trace"), steps=1, warmup=1000, reports=False) if live else None
    trainer = Trainer(objective(), rated(), key=jax.random.key(0), checkpoints=held, tracker=tracker,
                      profile=window, **LOOSE)
    try:
        at = int(trainer.fit(dataset(train=train, val=val_batches(3)), **fit).step)
    except RuntimeError as failure:
        at = str(failure)

    def published():
        with saves(tmp_path) as persistent, copied(tmp_path) as both:
            told = persistent.control(2)
            return "plateau:val/loss" in told, both.control(2) == told

    found = {
        "at": lambda: at, "published": published, "local": lambda: local_steps(tmp_path),
        "warmed": lambda: logged(tracker, "warm/") + logged(tracker, "startup/warm_seconds"),
        "scored": lambda: logged(tracker, "val/loss"), "cooled": lambda: logged(tracker, "cooldown/"),
        "failed": lambda: logged(tracker, "evaluation/failures"),
        "failures": lambda: [scalars["evaluation/failures"] for _, scalars in tracker.scalars
                             if "evaluation/failures" in scalars],
        "committed": lambda: list(saves(tmp_path).committed()),
        "kept": lambda: {record.step: record.kind for record in saves(tmp_path).kept()}.get(2),
        "refused": lambda: vars(held)["refused"], "copied": lambda: vars(held)["copied"]}
    assert {name: found[name]() for name in left} == left, tracker.scalars


@pytest.mark.parametrize("local", [False, True], ids=["persistent", "local"])
def test_a_cooldown_pending_at_a_checkpoint_an_interrupt_landed_runs_first_on_resume(tmp_path, local):
    """A run an interrupt ends in its warm, at a step whose checkpoint and cooldown branch fall due: the
    checkpoint lands before the branch and the interrupt (row 17837), and a resume from it runs the pending
    branch first, only clearing its persisted marker on completion (row 18747)."""
    writes: list[object] = []

    class RecordingCheckpoints(Checkpoints):
        def cooling(self, pending):
            writes.append(pending)
            return super().cooling(pending)

    def fitted(objective, kind=Checkpoints, tracker=None, **settings):
        return Trainer(objective, rated(), key=jax.random.key(0), tracker=tracker,
                       checkpoints=saves(tmp_path, kind, local=local), **LOOSE, **settings).fit(
            dataset(val=val_batches(3)), steps=6, log_every=1, eval_every=4,
            cooldowns=Cooldowns(at=(2,), length=2), checkpoint_every=None if local else 2)

    with pytest.raises(KeyboardInterrupt):
        fitted(InterruptedWarm())
    landed = list(saves(tmp_path).committed()), local_steps(tmp_path) if local else []
    assert landed == (([], [2]) if local else ([2], [])), landed
    tracker = RecordingTracker()
    assert int(fitted(Regression(), RecordingCheckpoints, tracker).step) == 6
    assert logged(tracker, "cooldown/") == [2], tracker.scalars
    assert writes == [None] and saves(tmp_path).cooldown(2) is None, writes


LOOSE = {"layout": Layout(min_shard=1, tolerance=1.0)}
"""The trainer settings these tests run under: a layout that splits even a small model's leaves."""


@pytest.fixture
def held_lm():
    """Build independent trainers over the same initial arrays, in each source's container."""
    model = CausalTransformer(vocab_size=32, emb_features=8, num_layers=1, num_heads=1,
                              mlp_features=16, max_seq_len=8)
    weights = jax.jit(LMObjective(model, seq_len=4).init)(jax.random.key(0))

    def build(container=dict, **settings):
        objective = LMObjective(model, seq_len=4, variables=container(weights), ema_decay=0.999)
        return Trainer(objective, optax.adam(1e-3), key=jax.random.key(0), **LOOSE, **settings)

    return build


def test_native_frozen_variables_train_save_and_resume_as_plain_ones(tmp_path, held_lm):
    """Frozen and plain variables have the same placement and resumed training trajectory."""
    batch = {"text": jnp.tile(jnp.arange(1, 6, dtype=jnp.int32)[None], (jax.device_count(), 1))}

    def trained(container, name, steps):
        trainer = held_lm(container, checkpoints=Checkpoints(str(tmp_path / name)))
        state = trainer.place()[0]
        step = trainer.compile(state, batch)
        for _ in range(steps):
            state, *_ = step(state, batch)
        trainer.checkpoints.save(int(state.step), state)
        trainer.checkpoints.wait()
        return state

    def source(weights):
        return jax.tree.map(lambda leaf: leaf.astype(jnp.bfloat16), weights)

    shaped = held_lm(lambda weights: jax.eval_shape(source, weights))
    assert shaped.validate(batch).device_bytes == held_lm(source).validate(batch).device_bytes
    frozen = trained(frozen_dict, "frozen", 2)
    assert type(frozen.variables) is dict and type(frozen.variables["params"]) is dict
    assert_orbax_read(tmp_path / "frozen", frozen)
    resumed = trained(frozen_dict, "frozen", 2)
    plain = trained(dict, "plain", 4)
    assert int(resumed.step) == 4
    for got, want in zip(jax.tree.leaves((resumed.variables, resumed.opt_state)),
                         jax.tree.leaves((plain.variables, plain.opt_state)), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    regression = make_trainer(objective=Regression())
    supplied = regression.initial_state()
    assert int(regression.fit(dataset(), steps=1, state=supplied.replace(
        variables=frozen_dict(supplied.variables))).step) == 1


def assert_orbax_read(directory, state):
    """Restore both items with plain Orbax and decode the typed key and EMA bit for bit."""
    import orbax.checkpoint as ocp

    items = ("model", "resume")
    manager = ocp.CheckpointManager(str(directory), item_handlers={
        name: ocp.PyTreeCheckpointHandler() for name in items})
    read = manager.restore(manager.latest_step(), args=ocp.args.Composite(**{
        name: ocp.args.PyTreeRestore() for name in items}))
    tree = {name: value for item in items for name, value in dict(read[item]).items()}
    custom = manager.metadata(manager.latest_step()).custom_metadata
    manager.close()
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
    encoding = custom.get("delta_encoding", "xor")
    for path, stored in jax.tree_util.tree_flatten_with_path(tree["ema"])[0]:
        name, want = jax.tree_util.keystr(path), np.asarray(averages[path])
        if name in deltas:
            live = weights[name]
            width = live.dtype.itemsize
            unsigned = np.dtype(f"uint{8 * width}")
            planes = np.asarray(stored)
            bits = sum(planes[k].astype(unsigned) << unsigned.type(8 * k) for k in range(len(planes)))
            if encoding == "zigzag":
                sign = unsigned.type(1 << (8 * width - 1))
                ones = unsigned.type((1 << (8 * width)) - 1)
                lu = live.view(unsigned)
                ord_l = lu ^ np.where((lu & sign) != 0, ones, sign)
                diff = (bits >> unsigned.type(1)) ^ np.where((bits & unsigned.type(1)) != 0, ones,
                                                             unsigned.type(0))
                ord_a = ord_l + diff
                raw = ord_a ^ np.where((ord_a & sign) != 0, sign, ones)
            else:
                raw = live.view(unsigned) ^ bits
            stored, decoded = raw.view(live.dtype), decoded + 1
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

    # Repeated ids within a batch, different windows on either side of the saved cursor.
    tokens = np.random.default_rng(0).integers(0, 8, size=2048, dtype=np.int32)
    corpus = write_token_corpus(tmp_path / "tokens", tokens, tokenizer="symbols", vocab_size=8)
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


def local_trainer(tmp_path, **kwargs):
    return Trainer(
        Regression(), optax.sgd(0.1), key=jax.random.key(0), **LOOSE,
        checkpoints=Checkpoints(str(tmp_path / "run"), keep=4,
                                local_directory=str(tmp_path / "local"), local_every=2),
        **kwargs)


class Targeted(Objective):
    """A scalar `p` at 0 and the squared error of each row's `target`, the mean over its rows."""

    def fresh_variables(self, key, held):
        return {"params": {"p": jnp.zeros(())}}

    def loss(self, variables, batch, step):
        return jnp.square(batch["target"] - variables["params"]["p"]).mean(), Aux({})


def test_a_step_compiles_from_its_arrays_shapes_before_they_are_placed(held_lm):
    """Compile with abstract weights, optimizer and PRNG key, keeping window settings concrete."""
    trainer = held_lm()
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


class PoisonedThird(Counting):
    """`Counting`'s batches, the third's features not finite: its loss and gradient are."""

    def __next__(self):
        batch = super().__next__()
        if batch["index"][0] == 2:
            batch = {**batch, "x": np.full_like(batch["x"], np.nan)}
        return batch


def test_a_run_that_must_continue_is_refused_with_nothing_to_continue(tmp_path):
    """`resume='require'` starts nothing afresh: a trainer of no Checkpoints, or of a directory holding none,
    is refused wherever its first step is chosen, by a fit and by a compile ahead of it alike."""
    from dew.training.startup import resumed_step

    for trainer in (make_trainer(), make_trainer(tmp_path)):
        with pytest.raises(ValueError):
            resumed_step(trainer, "require")
        with pytest.raises(ValueError):
            trainer.fit(dataset(), steps=1, resume="require")
        assert resumed_step(trainer, "auto") is None
