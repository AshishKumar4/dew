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

import functools
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from model_support import attending
from recorded_runs import assert_arms_as_recorded
from tool_support import REPO_ROOT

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


def test_a_packed_lm_pair_resets_both_frameworks_at_the_same_documents(tmp_path):
    """Only within-document predictions contribute. Padding still has a physical THD span."""
    from tools.reference_runs.causal_lm import Decoder, Pack, Run, Weights, compare
    from tools.reference_runs.work import measure

    text = np.arange(14).reshape(2, 7)
    file = tmp_path / "data.npz"
    np.savez(file, text=text, segment_ids=[[1, 1, 1, 2, 2, 2, 2], [1, 1, 2, 2, 2, 0, 0]])
    spec = Decoder(4, 64, 128, 4, 2, 16, 128, 10000, 1e-6, (2, 4), 16)
    pack = Pack.read(file, spec)
    ends, positions = pack.thd()
    np.testing.assert_array_equal(ends, [0, 3, 6, 8, 11, 12])
    np.testing.assert_array_equal(positions, [0, 1, 2, 0, 1, 2, 0, 1, 0, 1, 2, 0])
    batch = pack.dew()
    objective = LMObjective(spec.dew(6), 6)
    work = measure(objective, batch)
    assert work.tokens_per_step == pack.tokens == 11
    np.testing.assert_array_equal(pack.targets.sum(axis=1), [5, 3])
    assert objective.scored_tokens(batch).sum() == pack.targets.sum()
    run = Run("tiny", 17, 1, 3, 1, str(file), "pair")
    weights = Weights(spec, run.seed)
    logical = dict(weights)
    packed = Weights(spec, run.seed)
    core = dict(packed.megatron())
    assert sum(t.size for t in core.values()) == weights.elements == packed.elements
    # A grouped GEMM on the fused TE columns must return each query, gate, key and value
    # in the order read by Megatron-Core's SelfAttention.
    x = np.arange(spec.width, dtype=np.float32)
    qkv = (core["decoder.layers.3.self_attention.linear_qkv.weight"] @ x).reshape(2, 6, 16)
    attention = logical["layers_3"]["self_attn"]
    query, gate = (x @ attention["q_proj"]["kernel"]).reshape(2, 2, 2, 16).transpose(2, 0, 1, 3)
    np.testing.assert_array_equal(qkv[:, :2], query)
    np.testing.assert_array_equal(qkv[:, 2:4], gate)
    for offset, name in enumerate(("k_proj", "v_proj"), 4):
        np.testing.assert_array_equal(qkv[:, offset], (x @ attention[name]["kernel"]).reshape(2, 16))
    gdn = logical["layers_0"]["self_attn"]
    projected = core["decoder.layers.0.self_attention.in_proj.weight"] @ x
    wanted = np.concatenate([x @ gdn["in_proj_" + name]["kernel"] for name in ("qkv", "z", "b", "a")])
    np.testing.assert_array_equal(projected, wanted)
    profile = {"profiled_steps": 1}
    precision = {"compute": "bfloat16", "rotary": "float32", "masters": ["float32"], "moments": ["float32"]}
    logs = np.ones(5), np.ones(5), work, {}, precision, {}
    dew = run.record("dew", pack, weights, "gpu", 12, 2., *logs) | {"profile": profile}
    other = run.record("megatron", pack, packed, "gpu", 10, 3., *logs) | {"profile": profile}
    pair = compare(dew, other, work.training_flops_per_step * 2)
    assert pair["arms"]["dew"]["mfu"] == .75
    assert pair["arms"]["megatron"]["real_tokens_per_s"] == 11
    assert pair["dew_over_megatron"] == 1.5
    np.savez(file, text=text, segment_ids=[[1, 1, 2, 2, 2, 2, 2], [1, 1, 2, 2, 2, 0, 0]])
    with pytest.raises(ValueError):
        compare(dew, run.record("megatron", Pack.read(file, spec), packed, "gpu", 10, 3.,
                                *logs) | {"profile": profile}, work.training_flops_per_step * 2)
    with pytest.raises(ValueError):
        run.record("megatron", pack, packed, "gpu", 10, 3., np.ones(5),
                   np.array([1., 1., 1., 1., np.inf]), work, {}, precision, {})
    # A graph run cannot flatten a document boundary or train on the first padding token.
    graph = Run("tiny", 17, 2, 3, 1, str(file), "graph", megatron_cuda_graph=True)
    for tail in (0, 2):
        segments = np.ones_like(text)
        segments[0, -1] = tail
        np.savez(file, text=text, segment_ids=segments)
        with pytest.raises(ValueError):
            graph.pack(spec)
    np.savez(file, text=text, segment_ids=np.ones_like(text))
    full = graph.pack(spec)
    assert full.tokens == full.targets.sum() == objective.scored_tokens({"text": text}).sum() == 12


@pytest.mark.parametrize("hybrid", [False, True])
def test_the_reference_draw_supplies_every_decoder_parameter_and_trains(hybrid):
    from flax import linen as nn

    from tools.reference_runs.causal_lm import Decoder, Weights

    spec = Decoder(4, 64, 128, 4, 2, 16, 128, 10000, 1e-6, (2, 4) if hybrid else None, 16)
    model = spec.dew(16)
    text = jnp.arange(16, dtype=jnp.int32)[None]
    shape = nn.unbox(jax.eval_shape(model.init, jax.random.key(3), text))
    draw = {"params": dict(Weights(spec, 4))}
    assert jax.tree.structure(shape) == jax.tree.structure(draw)
    for expected, given in zip(jax.tree.leaves(shape), jax.tree.leaves(draw), strict=True):
        assert (expected.shape, expected.dtype) == (given.shape, given.dtype)
    grad = jax.jit(jax.grad(lambda tree: jnp.mean(jnp.asarray(model.apply(tree, text), jnp.float32))))(draw)
    assert all(np.isfinite(leaf).all() for leaf in jax.tree.leaves(grad))
    assert np.any(np.asarray(grad["params"]["embed_tokens"]["embedding"]))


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


def test_reference_reads_work_without_importing_dew_or_jax(tmp_path):
    """Isolated reference helpers load `common` without importing `dew`, `jax`, `flax`, or `rime`;
    `torch_qwen35_step.py --requirements cuda` pins Dew's `rime` wheel and package index, while
    `--requirements cpu` stays `rime`-free."""
    from packaging.requirements import Requirement

    from dew.telemetry.workload import WorkloadWork

    constraints = (REPO_ROOT / "constraints.txt").read_text(encoding="utf-8").splitlines()
    rime_reqs = [req for raw in constraints
                 if (line := raw.split("#", 1)[0].strip()) and not line.startswith("-")
                 for req in (Requirement(line),) if req.name == "rime"]
    assert len(rime_reqs) == 1 and rime_reqs[0].marker is None, rime_reqs
    expected_rime = f"rime=={next(spec.version for spec in rime_reqs[0].specifier if spec.operator == '==')}"

    work = WorkloadWork(1234.0, 8, "analytic, real tokens, causal half", "native-config", (2, 5))
    path = tmp_path / "work.json"
    work.write(path)
    script = (
        "import importlib.abc, subprocess, sys\n"
        "from pathlib import Path\n"
        "class _BlockRime(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname == 'rime' or fullname.startswith('rime.'):\n"
        "            raise ModuleNotFoundError(f'blocked {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockRime())\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from common import WorkloadWork, host, register_plain_causal_sdpa, warmup_cosine\n"
        "record = WorkloadWork.read(sys.argv[2])\n"
        "assert record.training_flops_per_step == 1234.0\n"
        "assert record.tokens_per_step == 8 and record.batch_shape == (2, 5)\n"
        "assert warmup_cosine(1, init=0.0, peak=1.0, warmup=2, decay_steps=10, end=0.0) == 0.5\n"
        "assert isinstance(host(), dict) and callable(register_plain_causal_sdpa)\n"
        "assert not ({'dew', 'jax', 'flax', 'rime'} & sys.modules.keys())\n"
        "step_script = Path(sys.argv[1]) / 'torch_qwen35_step.py'\n"
        "def _reqs(mode):\n"
        "    out = subprocess.run(\n"
        "        [sys.executable, '-I', '-S', str(step_script), '--requirements', mode],\n"
        "        capture_output=True, text=True, check=True,\n"
        "    )\n"
        "    return out.stdout.splitlines()\n"
        "cpu_reqs = _reqs('cpu')\n"
        "cuda_reqs = _reqs('cuda')\n"
        "assert not any(line.startswith('rime==') for line in cpu_reqs)\n"
        "assert any(line.startswith('--extra-index-url https://pypi.dewml.dev/') for line in cuda_reqs)\n"
        "rime_lines = [line for line in cuda_reqs if line.startswith('rime==')]\n"
        "assert rime_lines == [sys.argv[3]], (rime_lines, sys.argv[3])\n"
    )
    result = subprocess.run([sys.executable, "-c", script, str(REPO_ROOT / "tools" / "reference_runs"),
                             str(path), expected_rime], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
