"""Effective-loss and checkpoint transactions over tiny deterministic objectives.

Replay and effect commits are Dew transaction policies; Optax and Flax oracle their arithmetic.
"""


import functools

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import linen as nn
from placement_parity import layouts_agree, widened_start, x64
from reference_error import as_given, assert_as_exact, widened

from dew.nn.numerics import Dtypes, Numerics
from dew.optim import OptimConfig
from dew.state import TrainState
from dew.training import Trainer


def _maxima(tree):
    """The `max_logits` leaves of a `qk` collection."""
    return [leaf for path, leaf in jax.tree_util.tree_flatten_with_path(tree)[0]
            if any(getattr(entry, "key", None) == "max_logits" for entry in path)]


QK_CLIP_SEEDS = 8
"""Check 1's declared seeds for the step's QK-Clip against the clip's own update."""


@pytest.mark.parametrize("staged", [False, pytest.param(True, marks=pytest.mark.mesh)],
                         ids=["whole", "staged"])
def test_a_masked_diffusion_run_clips_its_attention_at_its_pooled_maxima(staged):
    """Pool QK maxima over both orders of a spoken and a silent batch. Check the real step against
    the clip alone, including a pipeline that records layer geometry once per microbatch."""
    from dew.diffusion.discrete import MDLM
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.objectives.diffusion.masked import MaskedDiffusionObjective
    from dew.optim import post_step_order, scale_by_qk_clip, stepped
    from dew.training import MeshSpec

    # QK-Clip bounds logits only where no QK-norm divides the kernels' scale back out.
    model = CausalTransformer(vocab_size=16, emb_features=8, num_layers=2, num_heads=2, mlp_features=16,
                              max_seq_len=8, causal=False, qk_norm=False)
    silent, mask = 14, 15
    variables = nn.unbox(model.init(jax.random.key(0), jnp.zeros((1, 8), jnp.int32)))
    table = variables["params"]["embed_tokens"]["embedding"]
    variables = {**variables, "params": {**variables["params"], "embed_tokens": {
        "embedding": table.at[jnp.asarray([silent, mask])].set(0.0)}}}
    objective = MaskedDiffusionObjective(model, MDLM(mask_id=mask)(), seq_len=8, head_chunks=1,
                                         variables=variables, ema_decay=None)
    rows = 2 * jax.device_count()
    def said(seed):
        return {"text": jnp.asarray(np.random.default_rng([6, seed]).integers(0, silent, size=(rows, 8)),
                                    jnp.int32)}
    spoken = said(0)
    quiet = {"text": jnp.full((rows, 8), silent, jnp.int32)}
    placement = {"mesh": MeshSpec(fsdp=2, stage=2), "microbatches": 2} if staged else {}

    @functools.cache
    def clip(threshold):
        return optax.chain(optax.sgd(0.0), scale_by_qk_clip(threshold))

    def trained(threshold, first, second):
        train = Trainer(objective, clip(threshold), key=jax.random.PRNGKey(3), accumulation=2,
                        **placement)
        initial = train.initial_state()
        # The step consumes the state: what the expectation reads of it is taken first, each layer on its
        # stored layers as `stored` gives a stage-local state's.
        start = jax.tree.map(np.asarray, initial.variables["params"])
        opt_state = jax.tree.map(np.asarray, initial.opt_state)
        held = train._as_step(initial)
        run = train.compile(held, first)
        # A QK-Clip given built reads the maxima its forward reports, so a pipelined run keeps every layer
        # whole on every stage and says so (`whole_reading`, row 4035); a named Muon-Clip keeps them local.
        assert ("layers_whole_for" in train.plan) == staged
        partial, *_ = run(held, first)
        pooled = jax.tree.map(np.asarray, train.stored(partial).accumulation.qk_stats)
        final, *_ = run(partial, second)
        assert int(final.updates) == 1
        return start, opt_state, pooled, jax.tree.map(np.asarray, train.stored(final).variables["params"])

    _, _, first_quiet, _ = trained(.05, quiet, spoken)
    assert all(np.all(peak == 0) for peak in _maxima(first_quiet))
    start, _, pooled, final = trained(.05, spoken, quiet)
    assert max(float(np.max(peak)) for peak in _maxima(pooled)) > .05
    assert any(not np.array_equal(after, before) for after, before in
               zip(jax.tree.leaves(final), jax.tree.leaves(start), strict=True))

    def heard(pooled):
        """The window's per-head maxima as the clip reads them, a silent head's negative floor at zero."""
        return jax.tree_util.tree_map_with_path(
            lambda path, leaf: np.maximum(leaf, 0) if any(getattr(entry, "key", None) == "max_logits"
                                                          for entry in path) else leaf, pooled)

    def draw(seed):
        """A run over drawn spoken rows: its start, optimizer state, pooled maxima and stepped weights."""
        return trained(.05, said(seed), quiet)

    update = jax.jit(clip(.05).update)

    def clipped(start, opt_state, pooled, final):
        updates, after = update(jax.tree.map(jnp.zeros_like, start), opt_state, start,
                                qk_stats=heard(pooled))
        return stepped(start, updates, opt_state, after, post_step_order(clip(.05), start))

    assert_as_exact(as_given(lambda start, opt_state, pooled, final: final), as_given(clipped), draw,
                    "a QK-Clip at a window's pooled maxima", seeds=QK_CLIP_SEEDS,
                    truth_fn=as_given(lambda *drawn: clipped(*widened(drawn))))
    start, _, _, still = trained(1e30, spoken, quiet)
    jax.tree.map(np.testing.assert_array_equal, still, start)


def an_accumulating_step_updates_the_optimizer_in_its_commit_alone():
    """A window's microbatches before its last only accumulate: nothing in the
    step outside the commit's branch reads an Adam moment. XLA's conditional
    simplifier runs a branch of elementwise ops and reductions, as a clipped
    AdamW's update is (`OptimConfig`'s), on every call and selects its
    result; on Qwen3.5-0.8B that was the whole update every microbatch."""
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.objectives.lm import LMObjective
    from dew.telemetry.hlo import instructions

    model = CausalTransformer(vocab_size=64, emb_features=16, num_layers=1, num_heads=2, mlp_features=32,
                              max_seq_len=8)
    train = Trainer(LMObjective(model, 8), OptimConfig(lr=1e-3).build(10),
                    key=jax.random.PRNGKey(0), accumulation=2)
    state = train.initial_state()
    rows = jax.device_count()
    train.compile(state, {"text": np.arange(rows * 9, dtype=np.int32).reshape(rows, 9) % 64})
    moving = {"conditional", "tuple", "get-tuple-element", "bitcast", "copy", "parameter"}
    speculated = sorted(op.name for module in train.executable.runtime_executable().hlo_modules()
                        for op in instructions(module) if op.opcode not in moving
                        and any(".mu" in read or ".nu" in read for read in op.operands))
    assert not speculated, speculated


@pytest.mark.parametrize(("split", "accumulation", "steps"), [(2, 1, 3), (1, 2, 4), (2, 2, 4)])
def test_a_window_commits_once_when_it_fills(split, accumulation, steps):
    """Compare conditional and separate commits, including a copied mid-window state.
    Compile once per arithmetic and program. Every draw starts from its own key and fresh buffers."""
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.objectives.lm import LMObjective
    from dew.telemetry.hlo import instructions
    from dew.training.model_flops import prepare_counts

    programs = {}
    rows = split * jax.device_count()
    closing = ([0] * (accumulation - 1) + [1]) * (steps // accumulation)
    optimizer = optax.adamw(1e-2)

    def built(seed, skip, wide):
        model = CausalTransformer(vocab_size=64, emb_features=16, num_layers=1, num_heads=2,
                                  mlp_features=32, max_seq_len=8, dtype=jnp.float64 if wide else jnp.float32)
        return Trainer(LMObjective(model, 8), optimizer, key=jax.random.key(int(seed)),
                       split=split, accumulation=accumulation,
                       skip_nonfinite=skip, numerics=Numerics(Dtypes(params="float64")) if wide else None)

    def run(skip, seed):
        wide = x64()
        trainer = built(seed, skip, wide)
        drawn = np.random.default_rng([15740, int(seed)])
        batches = [prepare_counts(trainer.objective, {"text": drawn.integers(0, 64, (rows, 9), np.int32)},
                                  count_model=False) for _ in range(steps)]
        state = widened_start(built(seed, skip, wide=False) if wide else trainer)
        assert isinstance(state, TrainState)
        key = skip, wide, jax.config.jax_default_matmul_precision
        if key not in programs:
            programs[key] = trainer.compile(state, batches[0])
            loaded = trainer.executable.runtime_executable()
            ops = {op.opcode for module in loaded.hlo_modules() for op in instructions(module)}
            assert ("conditional" in ops) is skip, (skip, sorted(ops))
            assert (trainer._compiled.planned.commit is None) is skip
        losses, updates, tokens = [], [], []
        for index, batch in enumerate(batches):
            if index == 1:
                state = jax.tree.map(jnp.copy, state)
            state, loss, _, _, _, committed = programs[key](state, batch)
            losses.append(np.asarray(loss))
            updates.append(int(committed.count))
            tokens.append(np.asarray(committed.tokens))
        assert updates == closing
        assert [bool(np.sum(each)) for each in tokens] == list(map(bool, closing))
        return {"params": state.variables["params"], "losses": np.stack(losses),
                "updates": np.asarray(updates, np.int32), "tokens": np.stack(tokens)}

    label = ("a split step's window committed in a program of its own" if accumulation == 1 else
             f"a window of {accumulation} steps at {split} microbatches committed in a program of its own")
    layouts_agree(run, lambda seed: (np.int32(seed),), label, layout=False, reference=True)
