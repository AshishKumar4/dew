"""Block recomputation preserves training, stateful collections and checkpoints.

A recomputed block is the plain block's arithmetic in another order, so each claim is check 1 between
the two over drawn decoders, both from the plain block's float64 run: a committed step's variables,
optimizer state, loss, gradients, metrics and per-head QK maxima, on one device and across pipeline
stages, and each named policy's loss and gradients against `full`. Cached decoding is bitwise
identical, and a checkpoint restores across remat policies value for value. The offloaded policies run
on the CPU backend, whose lowering of a host transfer is the identity, so their residuals are typed in
host memory space and compile to the same program as their saved counterparts; the transfer itself
needs a GPU or TPU.
"""

import contextlib
import functools

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
import selection_margins
from flax import linen as nn
from model_support import largest_difference, stacked, unrolled
from reference_error import as_given, assert_as_exact, dew_path, without_ynn

from dew.checkpoints import Checkpoints
from dew.distributed.batches import shard_batch
from dew.distributed.placement import Layout, MeshSpec
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_block import REMAT_POLICIES
from dew.nn.sharding import pipeline_microbatches
from dew.objectives.base import Step, model_rngs
from dew.objectives.lm import LMObjective
from dew.objectives.routing import ExpertBalance
from dew.state import TrainState
from dew.training.transaction import write_back

SHAPES = {
    "dense": {"num_nextn_predict_layers": 1},
    "sparse": {"mixture": {"experts": 4, "top_k": 2, "bias": True},
               "num_nextn_predict_layers": 1},
    "shared": {"kv_shared_layers": (2, 3), "per_layer_input_dim": 8,
               "use_double_wide_mlp": True, "sandwich_norms": True},
    "altup": {"altup": {"num_inputs": 2}, "kv_shared_layers": (2, 3),
              "per_layer_input_dim": 8, "laurel_rank": 4},
    "mla": {"mixer": {"class": "mla", "fields": {"q_lora_rank": 16, "kv_lora_rank": 8,
                      "qk_nope_head_dim": 4, "qk_rope_head_dim": 4, "v_head_dim": 4}}},
}


def model_for(shape, **overrides):
    return CausalTransformer(
        vocab_size=32, emb_features=16, num_layers=4, num_heads=2,
        num_kv_heads=1, mlp_features=32, max_seq_len=16,
        **{"dropout_rate": 0.15, **SHAPES[shape], **overrides})


def batch():
    return {"text": jnp.asarray(np.random.default_rng(5).integers(1, 32, (8, 9)),
                                jnp.int32)}


def test_the_default_decoder_retains_a_named_gated_down_input():
    from jax._src.ad_checkpoint import saved_residuals
    from jax.core import ShapedArray

    from dew.nn.backbones.decoder_block import RematPolicy
    from dew.nn.residuals import Residual

    plain = CausalTransformer(vocab_size=32, emb_features=16, num_layers=1, num_heads=2,
                              num_kv_heads=1, mlp_features=32, max_seq_len=16)
    tokens = batch()["text"][:2, :4]
    params = plain.init(jax.random.key(9), tokens)["params"]
    named = RematPolicy(save=(Residual.GATED_PRODUCT,))

    def loss(policy):
        model = plain.clone(remat=policy)
        return unrolled(lambda weights: jnp.sum(model.apply({"params": weights}, tokens)))

    kept = saved_residuals(loss(named), params)
    dropped = saved_residuals(loss(RematPolicy()), params)
    expected = (*tokens.shape, plain.mlp_features)
    name = str(Residual.GATED_PRODUCT)
    shapes = [aval.shape for aval, source in kept if isinstance(aval, ShapedArray) and name in source]
    assert shapes == [expected]
    assert not any(name in source for _, source in dropped)
    for got, want in zip(jax.tree.leaves(jax.grad(loss(named))(params)),
                         jax.tree.leaves(jax.grad(loss(RematPolicy()))(params)), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def objective_for(model):
    sparse = model.mixture is not None
    return LMObjective(model, 8,
                       balance=ExpertBalance(balance_rate=0.01, aux_loss_alpha=0.001) if sparse else None,
                       mtp_weight=0.2 if model.num_nextn_predict_layers else None)


def training_step(model):
    """One committed step as the trainer takes it: the optimizer update, then
    sequential collection writes and the objective's deferred effects."""
    objective = objective_for(model)
    optimizer = optax.sgd(1e-3, momentum=0.9)

    def step(variables, state, tokens, key):
        info = Step(jnp.zeros((), jnp.int32), key, None, qk_stats=True)
        (loss, aux), grads = jax.value_and_grad(
            lambda params: objective.scalar_loss({**variables, "params": params},
                                       tokens, info),
            has_aux=True)(variables["params"])
        updates, state = optimizer.update(grads, state, variables["params"])
        moved = write_back({**variables, "params": optax.apply_updates(variables["params"], updates)},
                           aux.variables)
        if aux.effects is not None:
            moved = write_back(moved, objective.apply_effects(moved, aux.effects))
        return moved, state, loss, grads, aux

    return jax.jit(step), optimizer


def train_state(step, variables, opt_state, key):
    """A single-microbatch state after `step` committed updates."""
    count = jnp.asarray(step, jnp.int32)
    return TrainState(step=count, microstep=count, updates=count, variables=variables,
                      opt_state=opt_state, ema=None, key=key, scale=None,
                      window_size=jnp.asarray(1, jnp.int32))


STEP_SEEDS = 8
"""Check 1's declared seeds for a recomputed block's committed step against the plain block's (`seeds_for`,
paired: both arms are one decoder's arithmetic, saved or recomputed), and for its forward."""

SIZED_STEP_SEEDS = {("mla", True): 512, ("altup", True): 128}
"""The steps that size past STEP_SEEDS (`seeds_for`, paired): the scanned latent-attention block, whose
query norm's 16 scales spread its gradient's ratio across draws, and the scanned AltUp block, whose
initialized draws (zero momentum) spread its step's error wider."""


def wide_step(model):
    """`training_step` on `model` in float64: the truth of a remat check 1."""
    return training_step(model.clone(dtype=jnp.float64))[0]


def drawn_steps(plain, stepped, *, routed: bool, within=contextlib.nullcontext, place=None):
    """Each seed's draw of a committed step's inputs: the decoder initialized from the seed, its
    optimizer state, the batch and the step's key. An even seed's decoder is initialized, its momentum
    zero; an odd seed's has taken one plain step under its own key, its momentum a step's. A routed
    decoder takes the seed's first draw whose routing clears `selection_margins.MARGIN` in the step's
    own training forward (its dropout, its prediction depth) and in the inference forward the forward
    check reads, each `within` the step's context on the inputs as `place` lays them out, so its
    float32 runs and its float64 run route alike; routing
    near a tie is the router's own tests'. `stepped` is `training_step(plain)`, compiled once for the
    draws and the reference arm."""
    run, solver = stepped
    ids = batch()["text"][:, :-1]
    initialized = jax.jit(lambda key: nn.unbox(plain.init(key, ids)))
    objective = objective_for(plain)
    scored = jax.jit(lambda variables, tokens, key: objective.token_scores(
        variables, tokens, train=True, rngs=model_rngs(key, training=True), routing=True,
        depths=objective.mtp_weight is not None, qk_stats=True).routing)
    inferred = jax.jit(lambda variables, tokens: objective.token_scores(
        variables, tokens, routing=True).routing)

    def phase(primed: bool):
        def keyed(seed):
            variables = initialized(jax.random.key(seed))
            key = jax.random.key(seed + (1 << 20))
            state = solver.init(variables["params"])
            if primed:
                variables, state, *_ = run(variables, state, batch(), key)
            # The key travels as its bits, which a float64 truth's widening leaves as they are.
            return variables, state, batch(), jax.random.key_data(jax.random.fold_in(key, 1))
        return selection_margins.clearing(keyed, clears) if routed else keyed

    def clears(inputs):
        variables, _, tokens, key = inputs
        laid = (variables, tokens) if place is None else place(variables, tokens)
        with within():
            sown = [scored(laid[0], laid[1]["text"], jax.random.wrap_key_data(key)),
                    inferred(laid[0], laid[1]["text"])]
        return all(selection_margins.routing_margin(jax.device_get(one), variables.get("moe", {}), 2)
                   >= selection_margins.MARGIN for one in sown)

    initial, primed = phase(primed=False), phase(primed=True)
    return lambda seed: (primed if seed % 2 else initial)(seed)


def committed(step):
    """A step's committed values as check 1 compares them: the variables and optimizer state it leaves,
    its loss and gradients, and the metrics and per-head QK maxima it reports."""
    def run(variables, state, tokens, key):
        moved, next_state, loss, grads, aux = step(variables, state, tokens, jax.random.wrap_key_data(key))
        return moved, next_state, loss, grads, aux.metrics, aux.qk_stats
    return run


@pytest.mark.parametrize(("shape", "scan"), [(shape, scan) for scan in (False, True) for shape in SHAPES
                                             if (shape, scan) not in SIZED_STEP_SEEDS])
def test_recomputed_blocks_train_the_same_model(shape, scan):
    """`assert_recomputed_blocks_train_the_same_model` over every block but the scanned AltUp and latent-
    attention ones, whose sized seeds run as map tasks of their own
    (`test_a_recomputed_scanned_altup_block_trains_the_same_model`,
    `test_a_recomputed_scanned_latent_attention_block_trains_the_same_model`)."""
    assert_recomputed_blocks_train_the_same_model(shape, scan=scan)


@pytest.mark.check1_shards(seeds=128, per_task=32)
def test_a_recomputed_scanned_altup_block_trains_the_same_model():
    """`assert_recomputed_blocks_train_the_same_model` over the scanned AltUp block, its step's 128 sized
    seeds drawn in map tasks of 32 (ledger 3827: 141 s in one task)."""
    assert_recomputed_blocks_train_the_same_model("altup", scan=True)


@pytest.mark.check1_shards(seeds=512, per_task=128)
def test_a_recomputed_scanned_latent_attention_block_trains_the_same_model():
    """`assert_recomputed_blocks_train_the_same_model` over the scanned latent-attention block, its step's
    512 sized seeds drawn in map tasks of 128 (row 12444: 109 s in one task on armada, 125 s in CI)."""
    assert_recomputed_blocks_train_the_same_model("mla", scan=True)


def assert_recomputed_blocks_train_the_same_model(shape, *, scan):
    """Dropout, MTP, MoE balancing and shared K/V retain their derivatives.

    Both models start from the same initialized variables and the same
    plain forward, and over drawn decoders, one plain step on, the remat
    model's committed step (its variables, optimizer state, loss, gradients,
    metrics and QK maxima, the deferred router-bias effects included) is on
    par with the plain model's, both from the plain step's float64 run
    (check 1). The router's slot counts are integers, routed alike. Chains
    are compared a step at a time: recomputation changes rounding in the
    backward pass, and a token within rounding of a routing tie moves to
    another expert at the next step."""
    with stacked(scan):
        plain = model_for(shape)
        remat = plain.clone(remat='full')
        ids = batch()["text"][:, :-1]
        # Each initialized as one program (row 11760: traced op by op, each layer's span compiled its own).
        variables = nn.unbox(jax.jit(plain.init)(jax.random.key(0), ids))
        recomputed = nn.unbox(jax.jit(remat.init)(jax.random.key(0), ids))
        assert jax.tree.structure(variables) == jax.tree.structure(recomputed)
        assert largest_difference(variables, recomputed) == 0
        stepped = training_step(plain)
        run, _ = stepped
        rerun, _ = training_step(remat)
        draw = drawn_steps(plain, stepped, routed=shape == "sparse")
        wide = plain.clone(dtype=jnp.float64)
        assert_as_exact(lambda variables, *_: remat.apply(variables, ids),
                        dew_path(lambda variables, *_: plain.apply(variables, ids)), draw,
                        f"a recomputed {shape} block's forward, scan {scan}", seeds=STEP_SEEDS,
                        truth_fn=jax.jit(lambda variables, *_: wide.apply(variables, ids)))
        assert_as_exact(committed(rerun), dew_path(committed(run)), draw,
                        f"a recomputed {shape} block's step, scan {scan}",
                        seeds=SIZED_STEP_SEEDS.get((shape, scan), STEP_SEEDS),
                        truth_fn=committed(wide_step(plain)))
        moved, state, tokens, key = draw(0)
        key = jax.random.wrap_key_data(key)
        after, _, _, _, aux = run(moved, state, tokens, key)
        _, _, _, _, other_aux = rerun(moved, state, tokens, key)
        assert not np.array_equal(after["params"]["embed_tokens"]["embedding"],
                                  moved["params"]["embed_tokens"]["embedding"])
        if shape == "sparse":
            np.testing.assert_array_equal(jax.tree.leaves(aux.effects), jax.tree.leaves(other_aux.effects))
            assert not all(np.array_equal(a, b) for a, b in zip(
                jax.tree.leaves(after["moe"]), jax.tree.leaves(moved["moe"]), strict=True))


@pytest.mark.parametrize("shape", ["dense", "shared", "altup"])
@pytest.mark.parametrize("scan", [False, True])
def test_remat_prefills_and_appends_the_same_cache(shape, scan):
    with stacked(scan):
        plain = model_for(shape)
        remat = plain.clone(remat='full')
        ids = batch()["text"][:2]
        plain_vars = nn.unbox(plain.init(jax.random.key(0), ids[:, :2], decode=True))
        remat_vars = nn.unbox(remat.init(jax.random.key(0), ids[:, :2], decode=True))
        for start, end in [(0, 5), (5, 6), (6, 8)]:
            expected, cache = plain.apply(plain_vars, ids[:, start:end],
                                           decode=True, mutable=["cache"])
            actual, recomputed_cache = remat.apply(remat_vars, ids[:, start:end],
                                                   decode=True, mutable=["cache"])
            assert largest_difference(actual, expected) == 0

            plain_vars = {**plain_vars, **cache}
            remat_vars = {**remat_vars, **recomputed_cache}


@pytest.mark.mesh
@pytest.mark.parametrize("shape", ["dense", "sparse"])
@pytest.mark.parametrize("scan", [False, True])
def test_recomputed_pipeline_preserves_updates_and_sown_values(shape, scan):
    """Over drawn decoders, the remat model's committed step across two
    pipeline stages of two microbatches each, on par with the plain model's
    (check 1), both from the plain step's float64 run across the same
    stages."""
    with stacked(scan):
        plain = model_for(shape, num_nextn_predict_layers=0)
        remat = plain.clone(remat='full')
        # Eight rows split four ways over data x fsdp hold two a device, which
        # two microbatches divide.
        mesh = MeshSpec(fsdp=2, stage=2).build()
        stepped = training_step(plain)
        run, _ = stepped
        rerun, _ = training_step(remat)

        def place(variables, tokens):
            laid = jax.device_put(variables, Layout(min_shard=16).shardings(mesh, variables))
            return laid, shard_batch(mesh, tokens)

        @contextlib.contextmanager
        def staged():
            with jax.set_mesh(mesh), pipeline_microbatches(2):
                yield

        def placed(step):
            # Both arms are Dew's programs, each compiled once as the gate compiles two Dew arms (row 1801).
            compiled = without_ynn(committed(step))

            @as_given
            def on_mesh(variables, state, tokens, key):
                variables, tokens = place(variables, tokens)
                with staged():
                    return jax.device_get(compiled(variables, state, tokens, key))
            return on_mesh

        draw = drawn_steps(plain, stepped, routed=shape == "sparse", within=staged, place=place)
        assert_as_exact(as_given(placed(rerun)), as_given(placed(run)), draw,
                        f"a recomputed {shape} pipeline's step, scan {scan}", seeds=STEP_SEEDS,
                        truth_fn=placed(wide_step(plain)))


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.parametrize("saved_remat", [None, 'full'])
def test_checkpoint_resumes_with_remat_switched(tmp_path, saved_remat):
    """A checkpoint saved under one remat policy restores, value for value, into a template of the other,
    and the other model steps from it as from the state saved: the restore is exact, and so is the same
    program on the same values (that the two policies train alike is
    `assert_recomputed_blocks_train_the_same_model`'s)."""
    model = model_for("shared", remat=saved_remat)
    variables = nn.unbox(model.init(jax.random.key(0), batch()["text"][:, :-1]))
    run, optimizer = training_step(model)
    moved, opt_state, _, _, _ = run(
        variables, optimizer.init(variables["params"]), batch(), jax.random.key(3))
    state = train_state(1, moved, opt_state, jax.random.key(4))
    checkpoints = Checkpoints(str(tmp_path / "run"))
    checkpoints.save(1, state, None)
    checkpoints.wait()
    resumed_model = model.clone(remat='full' if saved_remat is None else None)
    template_vars = nn.unbox(resumed_model.init(jax.random.key(8), batch()["text"][:, :-1]))
    template = train_state(0, template_vars, optimizer.init(template_vars["params"]),
                           jax.random.key(0))
    template = jax.tree.map(lambda value: jax.ShapeDtypeStruct(
        value.shape, value.dtype, sharding=value.sharding), template)
    restored, position = checkpoints.restore(template)
    assert position is None
    assert int(restored.step) == 1 and int(restored.updates) == 1
    for saved, loaded in zip(jax.tree.leaves((state.variables, state.opt_state)),
                             jax.tree.leaves((restored.variables, restored.opt_state)), strict=True):
        np.testing.assert_array_equal(loaded, saved)
    resume, _ = training_step(resumed_model)
    actual = resume(restored.variables, restored.opt_state, batch(), restored.key)
    expected = resume(state.variables, state.opt_state, batch(), state.key)
    assert np.isfinite(actual[2])
    for got, want in zip(jax.tree.leaves(actual[:4]), jax.tree.leaves(expected[:4]), strict=True):
        np.testing.assert_array_equal(got, want)


NAMED = [name for name in REMAT_POLICIES if name != 'full']

POLICY_SEEDS = 8
"""Check 1's declared seeds for a named policy's loss and gradients against `full`'s (`seeds_for`,
paired)."""


def gradient_step(model):
    """The objective's loss, its reports and its gradient in the parameters, from drawn variables and a
    step key."""
    objective = objective_for(model)

    def step(variables, key):
        def loss(params):
            info = Step(jnp.zeros((), jnp.int32), jax.random.wrap_key_data(key), None, qk_stats=True)
            return objective.scalar_loss({**variables, "params": params}, batch(), info)

        (value, aux), grads = jax.value_and_grad(loss, has_aux=True)(variables["params"])
        # Perplexity is the cross entropy's exponential, which magnifies the same rounding; its
        # logarithm is the cross entropy itself, so the metrics compare in cross-entropy units.
        metrics = {name: jnp.log(metric) if name == "perplexity" else metric
                   for name, metric in aux.metrics.items()}
        return value, grads, metrics
    return step


@functools.cache
def against_full(scan):
    """`full`'s decoder, its draws, and its step compiled once for every policy: the reference arm and,
    in float64, the truth."""
    full = model_for("dense", remat="full")
    initialized = jax.jit(lambda key: nn.unbox(full.init(key, batch()["text"][:, :-1])))

    def draw(seed):
        return initialized(jax.random.key(seed)), jax.random.key_data(jax.random.key(seed + (1 << 20)))

    # Each arm run as the test's stack runs (`stacked`).
    arm = (lambda function: function) if scan else unrolled
    return (full, draw, arm(dew_path(gradient_step(full))),
            arm(jax.jit(gradient_step(full.clone(dtype=jnp.float64)))))


@pytest.mark.parametrize("policy", NAMED)
@pytest.mark.parametrize("scan", [False, True])
def test_named_policies_train_the_same_model_as_full(policy, scan):
    """Saved and offloaded residuals feed the backward pass the values the
    recomputation would have produced, dropout and MTP included: over drawn
    decoders and keys, a named policy's loss, gradients and metrics on par
    with `full`'s, both from `full`'s float64 run (check 1)."""
    with stacked(scan):
        full, draw, reference, truth = against_full(scan)
        assert_as_exact(gradient_step(full.clone(remat=policy)), reference, draw,
                        f"{policy} against full, scan {scan}", seeds=POLICY_SEEDS, truth_fn=truth)


@pytest.mark.parametrize("scan", ["plain", "scanned"])
def test_a_recomputed_steps_model_flops_are_its_unrecomputed_steps(scan):
    """A decoder's step compiled for a compile-only H100 with its blocks recomputed whole ('full') counts the
    model FLOPs its step recomputing nothing counts, its backward's products among them (at least the
    objective's own count of a training step's, three forwards), and its recompute's products in its
    hardware FLOPs alone, which exceed the model's by them (`hlo_flops`: the recompute read off the program
    by its `rematted_computation` scope; row 14609: read as unmarked under the pin, which a compile of
    either stack shows not)."""
    from test_compile_ahead import gpus

    from dew.nn.kernels import generation
    from dew.training import Trainer
    from dew.training.ahead import compile_ahead

    seq, rows, vocab = 128, 8, 512
    text = {"text": (np.arange(rows * (seq + 1)).reshape(rows, seq + 1) * 7 % vocab).astype(np.int32)}

    def compiled(remat: str | None):
        model = CausalTransformer(vocab_size=vocab, emb_features=128, num_layers=4, num_heads=2,
                                  mlp_features=512, max_seq_len=seq,
                                  **({} if remat is None else {"remat": remat}))
        trainer = Trainer(LMObjective(model, seq_len=seq), optax.sgd(1e-2), key=jax.random.key(0),
                          mesh=MeshSpec().build(gpus("sm90")), split=1)
        with generation.chosen(layer_scan=scan):
            flops = compile_ahead(trainer, text).flops
        assert flops is not None
        return flops, trainer.objective.training_flops(model, text)

    (whole, counted), (recomputed, _) = compiled(None), compiled("full")
    assert recomputed.model == whole.model >= counted, (recomputed, whole, counted)
    assert recomputed.hardware > whole.hardware, (recomputed, whole)

