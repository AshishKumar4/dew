"""Dew's language-model fine-tune step against transformers + torch's.

The reference runs in tools/reference_runs compare whole fine-tunes on real weights and GPUs. This is their
loop at a size the suite replays: the committed qwen3-tiny checkpoint, eight steps of drawn token rows,
cross entropy over every shifted target, global-norm clipping at 1.0 and AdamW (0.9/0.95, eps 1e-8,
decoupled decay 0.1 on all parameters) on optax's warmup-cosine schedule. tools/lm_steps_worker.py runs it
under transformers 5.16.1 and torch 2.14 on CPU in float64, the truth, and in float32, the reference, over
each seed's rows. Dew runs the trainer's own compiled step at fp32 and is held to check 1 over the seeds,
each step's loss and gradient norm a leaf's row. A different decay, clip, schedule or loss normalisation
moves every step after the first by far more than fp32 rounding does: on one draw Dew without the decay
landed 22,000 times torch's distance from float64, without the clip 4,000 times.
"""

import dataclasses
import functools
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import linen as nn
from model_support import attending
from process_support import device_flags
from recorded_runs import assert_arms_as_recorded
from tool_support import REPO_ROOT, load

from dew.batch import TEXT_KEY
from dew.interop import Pretrained
from dew.objectives.lm import LMObjective
from dew.optim import AdamW, Cosine, OptimConfig, ParamGroup
from dew.training import MeshSpec, Trainer

FIXTURES = Path(__file__).resolve().parent / "fixtures"


STEPS_FIXTURE = FIXTURES / "reference_runs" / "qwen3-tiny-steps.npz"
"""tools/venv_reference.py's `lm-steps` recording (tools/lm_steps_worker.py), its outputs whole."""
STEPS_SEEDS = 128
"""Its declared seeds, sized by `seeds_for` paired over margin-cleared draws (`steps_draw`)."""
STEPS, BATCH, WIDTH, VOCAB = 8, 8, 33, 256
OPTIONS = {"lr_peak": 1e-2, "lr_init": 1e-3, "lr_end": 1e-3, "warmup": 2}
FIRST_GRADIENT_MARGIN = 2e-6
"""The least ratio of a parameter's smallest first gradient to its largest (in magnitude) a draw admits:
AdamW's first update is near `g / |g|` per element, a selection of each element's sign that a gradient
under its rounding flips (one draw's v_proj element was +2.7e-8 in float32, -2.2e-8 in float64, its update
1.41 apart, the next step's loss error 8.6e-6). Over 256 draws the float32 gradients moved at most 7.9e-7
of their tensor's largest where it was under 1e-5 of it (median 2.3e-7); among the 118 draws clearing 1e-6
none flipped a sign, and 2e-6 draws resolved paired at 128 seeds where 1e-6 did not within 512 (row
4746)."""


def _steps_rows(seed: int) -> np.ndarray:
    return np.random.default_rng([45, seed]).integers(0, VOCAB, (STEPS, BATCH, WIDTH)).astype(np.int32)


def _first_gradient_margin(tokens: np.ndarray) -> float:
    """The smallest ratio, over qwen3-tiny's parameters, of its smallest first-step gradient to its largest
    (in magnitude), Dew's model in float64 on the rows' mean shifted cross entropy: how far the draw's first
    AdamW update is from flipping an element's sign by rounding."""
    with jax.enable_x64(new_val=True):
        return float(_first_gradients()(jnp.asarray(tokens[0])))


@functools.cache
def _first_gradients():
    """`_first_gradient_margin`'s program over a batch of rows, qwen3-tiny loaded and compiled once."""
    with jax.enable_x64(new_val=True):
        model = Pretrained.load(str(FIXTURES / "hf" / "qwen3-tiny"), dtype="float64")

        def loss(params, rows):
            logits = model.model.apply({**model.variables, "params": params}, rows[:, :-1])
            return optax.softmax_cross_entropy_with_integer_labels(logits, rows[:, 1:]).mean()

        @jax.jit
        def margin(rows):
            grads = jax.grad(loss)(model.variables["params"], rows)
            return jnp.min(jnp.stack([jnp.min(jnp.abs(g)) / jnp.max(jnp.abs(g))
                                      for g in jax.tree.leaves(grads)]))

        return margin


def steps_draw(seed: int) -> dict[str, np.ndarray]:
    """A seed's token rows, STEPS batches of BATCH rows over qwen3-tiny's vocabulary (VOCAB), redrawn until
    their first gradients clear `FIRST_GRADIENT_MARGIN` (testing.md's selection rule, `clearing`)."""
    from selection_margins import clearing

    def clears(drawn: dict) -> bool:
        return _first_gradient_margin(drawn["tokens"]) > FIRST_GRADIENT_MARGIN

    return clearing(lambda key: {"tokens": _steps_rows(key)}, clears, tries=64)(seed)


@functools.cache
def _fine_tuning(rows: tuple[int, ...], dtype: str):
    """qwen3-tiny's trainer and its step compiled for a batch of `rows`' shape in `dtype`, once a process:
    each draw places a fresh state and runs this step (`fine_tuned`)."""
    pretrained = Pretrained.load(str(FIXTURES / "hf" / "qwen3-tiny"), dtype="float32")
    objective = LMObjective(pretrained, WIDTH - 1, ema_decay=None)
    schedule = Cosine(peak_value=OPTIONS["lr_peak"], warmup_steps=OPTIONS["warmup"],
                      end_value=OPTIONS["lr_end"], init_value=OPTIONS["lr_init"])
    solver = OptimConfig(optimizer=AdamW(eps=1e-8, b1=0.9, b2=0.95, weight_decay=0.1), schedule=schedule,
                         clip=1.0, param_groups=(ParamGroup("all", ("*",)),)).build(STEPS)
    trainer = Trainer(objective, solver, key=jax.random.key(0), mesh=MeshSpec(), checkpoints=None,
                      tracker=None)
    state, _, _ = trainer.place()
    return trainer, trainer.compile(state, {TEXT_KEY: np.zeros(rows, dtype)})


def fine_tuned(_, inputs) -> dict:
    """Dew's trainer over a draw's rows: each step's loss and the global norm of the gradient it handed the
    solver (the value torch's `clip_grad_norm_` returns)."""
    tokens = inputs["tokens"]
    trainer, step = _fine_tuning(tokens[0].shape, str(tokens.dtype))
    state, _, _ = trainer.place()
    losses, norms = [], []
    for rows in tokens:
        state, loss, _, _, _, committed = step(state, {TEXT_KEY: rows})
        losses.append(float(loss))
        norms.append(float(committed.norm))
    return {"loss": np.asarray(losses, np.float32), "grad_norm": np.asarray(norms, np.float32)}


def pipeline_arms(_):
    """tools/venv_reference.py's `lm-steps` site: its recording, draw, Dew run and leaves."""
    return STEPS_FIXTURE, steps_draw, fine_tuned, ("loss", "grad_norm")


@attending("xla")
def test_lm_fine_tune_steps_are_as_exact_as_torch():
    """Eight AdamW steps of the trainer, each step's loss and gradient norm on par with torch's over drawn
    rows whose first update decides each element's sign (check 1), the truth torch's float64 run."""
    assert_arms_as_recorded(pipeline_arms(None), "lm-steps", STEPS_SEEDS, "LM fine-tune steps", host=True)


@attending("xla")
@pytest.mark.parametrize("family", ["qwen3-tiny", "mamba2-tiny", "mixtral-tiny", "qwen3-moe-tiny",
                                    "qwen35-tiny"])
def test_reference_work_is_the_trainers_training_flops_at_the_same_shape(tmp_path, monkeypatch, family):
    """A shifted target column is real data, but contributes no extra model token."""
    from dew.interop import translate_config
    from dew.telemetry.workload import WorkloadWork
    from dew.training.model_flops import TRAINING_FLOPS, prepare_counts

    monkeypatch.syspath_prepend(str(REPO_ROOT / "tools" / "reference_runs"))
    writer = load("reference_runs/work")
    args = writer.arguments(["lm", "--config", str(FIXTURES / "hf" / family / "config.json"),
                             "--batch", "2", "--seq", "4", "--dtype", "float32",
                             "--attention", "xla", "--out", str(tmp_path / "work.json")])
    work = args.count(args)
    import json

    fields = translate_config(json.loads(Path(args.config).read_text()))
    fields.update(dtype="float32")
    objective = LMObjective(fields.value, seq_len=4, ema_decay=None)
    batch = {TEXT_KEY: np.zeros((2, 5), np.int32)}
    trainer = Trainer(objective, optax.adamw(1e-3), key=jax.random.key(0), tracker=None, checkpoints=None)
    assert work.training_flops_per_step == trainer.objective.training_flops(None, batch)
    counted = prepare_counts(trainer.objective, batch, count_model=True)
    assert float(np.sum(counted[TRAINING_FLOPS])) == work.training_flops_per_step
    assert work.tokens_per_step == 8
    assert work.batch_shape == (2, 5)
    work.write(args.out)
    assert WorkloadWork.read(args.out) == work
    identity = json.loads(work.model_identity)
    assert identity["fields"]["emb_features"] == fields.value.emb_features


@attending("xla")
def test_packed_documents_give_every_step_the_work_counted_for_one(monkeypatch):
    """`common.documents` packs every window with the same documents, numbered
    from 1, each LOW to HIGH tokens long but the last, which the row's end
    cuts; so Dew's count of one batch of packed windows is every step's, and
    it counts attention within each document only."""
    import json

    from dew.batch import coordinates
    from dew.interop import translate_config

    monkeypatch.syspath_prepend(str(REPO_ROOT / "tools" / "reference_runs"))
    common = load("reference_runs/common")
    segments = common.documents((6, 33), "3:7")
    assert (segments == segments[0]).all()
    ids, lengths = np.unique(segments[0], return_counts=True)
    assert ids.tolist() == list(range(1, len(ids) + 1))
    assert all(3 <= length <= 7 for length in lengths[:-1]) and 1 <= lengths[-1] <= 7
    with pytest.raises(ValueError):
        common.documents((1, 4), "5:3")

    fields = translate_config(json.loads((FIXTURES / "hf" / "llama-tiny" / "config.json").read_text()))
    fields.update(dtype="float32")
    objective = LMObjective(fields.value, seq_len=32, ema_decay=None)
    windows = np.random.default_rng(0).integers(0, 256, (6, 33), dtype=np.int32)

    def counted(rows, packed=True):
        batch = {TEXT_KEY: windows[rows]}
        if packed:
            batch["text_coordinates"] = coordinates(segments=segments[rows], max_segments=int(segments.max()),
                                                    xp=np)
        return objective.training_flops(None, batch)

    assert counted([0, 1]) == counted([4, 5]) < counted([0, 1], packed=False)


@attending("xla")
def test_dit_work_includes_the_native_conditioning_geometry(monkeypatch):
    from dew.nn.backbones.dit import SimpleDiT

    monkeypatch.syspath_prepend(str(REPO_ROOT / "tools" / "reference_runs"))
    runner = load("reference_runs/diffusion")
    writer = load("reference_runs/work")
    objective = runner.counting_objective((8, 8, 3), "float32")
    batch = {"image": np.zeros((2, 8, 8, 3), np.uint8)}
    work = writer.measure(objective, batch)
    assert work.training_flops_per_step == objective.training_flops(None, batch)
    assert work.tokens_per_step == 8
    assert work.examples_per_step == 2
    model = SimpleDiT(**runner.MODEL)
    assert work.training_flops_per_step == 3 * model.image_flops(np.array([4, 4]), 3)


def test_qwen35_work_counts_the_shared_smoke_geometry(monkeypatch, tmp_path):
    """The config-only count must see the convolution that HF builds by default."""
    from dew.nn.flops import counted_flops
    from dew.telemetry.workload import WorkloadWork

    monkeypatch.syspath_prepend(str(REPO_ROOT / "tools" / "reference_runs"))
    writer = load("reference_runs/work")
    args = writer.arguments(["qwen35", "--smoke", "--dtype", "float32",
                             "--out", str(tmp_path / "work.json")])
    work = args.count(args)
    shared = load("reference_runs/qwen35")
    from dew.interop import translate_config

    model = translate_config(shared.config(smoke=True)).value
    assert work.training_flops_per_step == 3 * counted_flops(model, np.array([16, 16]))
    assert work.tokens_per_step == 32
    assert work.batch_shape == (2, 16)
    work.write(args.out)
    assert WorkloadWork.read(args.out) == work


@pytest.mark.parametrize("model, size, vocabulary", [
    ("causal_transformer", "small", None), ("causal_transformer", "small", 8192),
    ("causal_transformer", "large", None), ("simple_dit", "small", None), ("simple_dit", "large", None),
    ("unet", "small", None)])
def test_a_parity_case_is_counted_as_the_trainer_counts_its_batch(model, size, vocabulary, tmp_path,
                                                                  monkeypatch):
    """`work.py case` writes the count `tools/benchmark_torch.py` divides by: the
    parity case the torch port steps, at the torch side's batch size and
    vocabulary, counted as the trainer counts that case's batch for
    train/mfu. A U-Net, whose convolutions have no token geometry, counts no
    tokens rather than zero."""
    from dew.training.model_flops import TRAINING_FLOPS, prepare_counts

    monkeypatch.syspath_prepend(str(REPO_ROOT / "tools" / "reference_runs"))
    monkeypatch.syspath_prepend(str(REPO_ROOT / "tools"))
    writer = load("reference_runs/work")
    cases, models = load("benchmark_cases"), load("benchmark_models")
    vocab = [] if vocabulary is None else ["--vocab-size", str(vocabulary)]
    args = writer.arguments(["case", "--model", model, "--size", size, "--batch-size", "2", *vocab,
                             "--out", str(tmp_path / "work.json")])
    work = args.count(args)
    case = cases.parity_case(model, size, batch_size=2, vocab_size=vocabulary)
    case = dataclasses.replace(case, dtype="bfloat16")
    counted = prepare_counts(models.build_objective(case), models.global_batch(case), count_model=True)
    assert work.training_flops_per_step == pytest.approx(float(np.sum(counted[TRAINING_FLOPS])), rel=1e-6)
    assert work.examples_per_step == 2
    assert (work.tokens_per_step is None) == (model == "unet")


def test_reference_reads_work_without_importing_dew_or_jax(tmp_path):
    import subprocess
    import sys

    from dew.telemetry.workload import WorkloadWork

    work = WorkloadWork(1234.0, 8, "analytic, real tokens, causal half", "native-config", (2, 5))
    path = tmp_path / "work.json"
    work.write(path)
    script = (
        "import sys; sys.path.insert(0, sys.argv[1]); from common import WorkloadWork; "
        "record = WorkloadWork.read(sys.argv[2]); "
        "assert record.training_flops_per_step == 1234.0; "
        "assert record.tokens_per_step == 8; assert record.batch_shape == (2, 5); "
        "assert not ({\"dew\", \"jax\", \"flax\"} & sys.modules.keys())"
    )
    result = subprocess.run([sys.executable, "-c", script, str(REPO_ROOT / "tools" / "reference_runs"),
                             str(path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_reference_reads_after_importing_dew_keep_its_fact_types(monkeypatch):
    """The reference reader loaded in a process that imported Dew, twice: its target table's fact types are
    Dew's own module, not a second copy (row 14458: a reload replaced `dew.nn.kernels.multiprocessor`, so a
    target Dew made held a class the canonical import no longer was, and equal facts two identities)."""
    from dew.nn.kernels import generation, multiprocessor

    monkeypatch.syspath_prepend(str(REPO_ROOT / "tools" / "reference_runs"))
    target = generation.gpu_target("sm90")
    for _ in range(2):
        common = load("reference_runs/common")
        assert sys.modules["dew.nn.kernels.multiprocessor"] is multiprocessor
        assert isinstance(target.multiprocessor, multiprocessor.Multiprocessor)
        assert common.gpu_target("sm90").multiprocessor == target.multiprocessor


def test_a_reference_runs_traced_tail_is_a_dew_capture(tmp_path):
    """`TracedWindow` traces a run's last steps through `dew.Profiler`, Dew's one capture path: a Dew
    capture is running for exactly those steps, so a `dew.region` marks them, and it has stopped, its
    trace under the window's directory where `attach_xplane_profile` reads it, when the window closes."""
    from dew.telemetry.profile import active_profile

    common = load("reference_runs/common")
    window = common.TracedWindow(total=5, warmup=1, profiled=2, trace_dir=tmp_path / "trace")
    step = jax.jit(lambda value: value + 1)
    value, capturing = jax.numpy.zeros(()), []
    for index in range(5):
        window.before(index, value)
        capturing.append(active_profile() is not None)
        value = step(value)
    assert window.close(value) > 0
    assert capturing == [False, False, False, True, True]
    assert active_profile() is None
    assert list((tmp_path / "trace").rglob("*.xplane.pb"))


def test_the_dew_qwen35_runner_trains_its_compiled_step(tmp_path):
    """The Dew side of the matched pair runs the trainer's compiled step as it returns: a tiny
    Qwen3.5 backbone on one device, as the runner requires, warms up, times and samples a step
    each, updating and staying finite."""
    script = """
import sys
from types import SimpleNamespace
from pathlib import Path
import jax, jax.numpy as jnp
sys.path[:0] = [sys.argv[1] + "/tests", sys.argv[1] + "/tools/reference_runs"]
from tool_support import load
from dew.interop import translate_config
runner, shapes = load("reference_runs/dew_qwen35_step"), load("reference_runs/qwen35")
model = translate_config(shapes.config(smoke=True)).value.clone(remat=None)
variables = model.init(jax.random.key(17), jnp.zeros((1, 16), jnp.int32))
args = SimpleNamespace(smoke=True, seed=17, work=Path(sys.argv[2]), warmup=1, steps=1)
trainer, state, compiled, batch, _, _ = runner.compile_step(args, model, variables)
seconds, _, samples, record = runner.train(args, trainer, state, compiled, batch)
assert seconds > 0 and len(samples) == 1 and record["finite_losses"]
"""
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src"), "JAX_PLATFORMS": "cpu",
           "XLA_FLAGS": device_flags(1)}
    done = subprocess.run([sys.executable, "-c", script, str(REPO_ROOT), str(tmp_path / "work.json")],
                          env=env, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-3000:]


@attending("xla")
def test_dews_diffusion_reference_trains_dews_own_loss_on_its_batchs_draws(monkeypatch):
    """The objective Dew's side of the diffusion reference trains (`fixed_draws`) loses, on a batch
    holding its noise levels and noise, what Dew's own loss loses with those draws its step's tape: its
    numerator and its mass. Any attempt's key gives that loss, other draws another, and each microbatch
    of an update split in two, its rows at their places among the update's examples, loses what those
    rows lose alone."""
    from dew.objectives.base import Step

    monkeypatch.syspath_prepend(str(REPO_ROOT / "tools" / "reference_runs"))
    runner = load("reference_runs/diffusion")
    counted = runner.counting_objective((8, 8, 3), "float32")
    variables = nn.unbox(counted.init(jax.random.key(0)))
    trained = runner.fixed_draws(counted, variables, None)
    images = np.random.default_rng(0).integers(0, 255, (4, 8, 8, 3), dtype=np.uint8)
    levels, noise = runner.draws(0, 2, 4, (8, 8, 3))

    def step(key=0, places=None) -> Step:
        return Step(np.int32(0), jax.random.key(key), variables,
                    example_index=None if places is None else np.asarray(places, np.int32),
                    example_count=None if places is None else 4)

    def loss(levels, rows=(0, 1, 2, 3), key=0, places=None):
        """What the trained objective loses on the batch's `rows` under `levels`."""
        rows = list(rows)
        batch = {"image": images[rows], "t": levels[rows], "noise": noise[0][rows]}
        return trained.loss(variables, batch, step(key, places))[0]

    whole = loss(levels[0])
    own = counted.loss(variables, {"image": images}, step().replace(
        tape={"times": levels[0], "noise": noise[0]}))[0]
    assert (float(whole.total), float(whole.mass)) == (float(own.total), float(own.mass))
    assert float(loss(levels[0], key=7).total) == float(whole.total)
    assert float(loss(levels[1]).total) != float(whole.total)
    for rows in ((0, 1), (2, 3)):
        assert float(loss(levels[0], rows, 3, rows).total) == float(loss(levels[0], rows).total)
