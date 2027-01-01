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
import dataclasses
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

from dew.distributed.batches import shard_batch
from dew.distributed.placement import Layout, MeshSpec
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_block import REMAT_POLICIES
from dew.nn.residuals import MLP_RESIDUALS, Residual
from dew.nn.sharding import pipeline_microbatches
from dew.objectives.base import Step, model_rngs
from dew.objectives.lm import LMObjective
from dew.objectives.routing import ExpertBalance
from dew.training.keeping import RECURRENT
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
    "hybrid": {"layer_types": ("linear_attention", "full_attention") * 2, "kinds": {"linear_attention": {
        "mixer": {"class": "gated_delta_net", "fields": {
            "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 6,
            "linear_value_head_dim": 8, "linear_conv_kernel_dim": 4}}}}},
}


def model_for(shape, **overrides):
    return CausalTransformer(
        vocab_size=32, emb_features=16, num_layers=4, num_heads=2,
        num_kv_heads=1, mlp_features=32, max_seq_len=16,
        **{"dropout_rate": 0.15, **SHAPES[shape], **overrides})


def batch():
    return {"text": jnp.asarray(np.random.default_rng(5).integers(1, 32, (8, 9)),
                                jnp.int32)}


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


STEP_SEEDS = 8
"""Check 1's declared seeds for a recomputed block's committed step against the plain block's (`seeds_for`,
paired: both arms are one decoder's arithmetic, saved or recomputed), and for its forward."""

SIZED_STEP_SEEDS = {("mla", True): 512, ("altup", True): 128}
"""The steps that size past STEP_SEEDS (`seeds_for`, paired): the scanned latent-attention block, whose
query norm's 16 scales spread its gradient's ratio across draws, and the scanned AltUp block, whose
initialized draws (zero momentum) spread its step's error wider."""


STEP_CONDITIONING = {("altup", False): 512, ("mla", False): 256, ("shared", True): 256}
"""The weighed check's declared seeds for the steps whose unweighted check stays undecided at STEP_SEEDS
(`seeds_for(..., conditioning=True)` on the fleet, under the high-level calls' rounding rule, e47c4e8cfee):
each step's few-element leaves (a norm's scales, AltUp's coefficients) give one draw's error a ratio a
single number spreads; drawn in map tasks of their own (each test's `check1_shards`), the fleet's sizing run
at the declared count taking 1,237 s for AltUp's, 482 s for the latent-attention block's and 578 s for the
shared K/V one's in one task. The routed block's weighed sizing ran past 90 minutes unfinished: it stays
undecided at STEP_SEEDS until sized."""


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


@pytest.mark.parametrize(("shape", "scan"), [
    pytest.param("altup", False, id="altup-False", marks=pytest.mark.check1_shards(
        seeds=8, per_task=40, conditioning=512, conditioning_per_task=128)),
    pytest.param("mla", False, id="mla-False", marks=pytest.mark.check1_shards(
        seeds=8, per_task=40, conditioning=256, conditioning_per_task=128)),
    pytest.param("sparse", False, id="sparse-False"),
    pytest.param("shared", False, id="shared-False"),
    pytest.param("shared", True, id="shared-True", marks=pytest.mark.check1_shards(
        seeds=8, per_task=40, conditioning=256, conditioning_per_task=128)),
    pytest.param("mla", True, id="mla-True", marks=pytest.mark.check1_shards(seeds=512, per_task=128))])
def test_recomputed_blocks_train_the_same_model(shape, scan):
    """`assert_recomputed_blocks_train_the_same_model` over the blocks that went red in CI (Nov 6 to Dec 3)
    or a ledger row cites (the plain shared block: rows 5425, 5617), among them the one scanned
    latent-attention block recomputed whole, its 512 sized seeds drawn in map tasks of 128 (row 12444: 109 s
    in one task on armada), but the scanned AltUp one, whose sized seeds run as a test of their own
    (`test_a_recomputed_scanned_altup_block_trains_the_same_model`)."""
    assert_recomputed_blocks_train_the_same_model(shape, scan=scan)


@pytest.mark.check1_shards(seeds=128, per_task=32)
def test_a_recomputed_scanned_altup_block_trains_the_same_model():
    """`assert_recomputed_blocks_train_the_same_model` over the scanned AltUp block, its step's 128 sized
    seeds drawn in map tasks of 32 (ledger 3827: 141 s in one task)."""
    assert_recomputed_blocks_train_the_same_model("altup", scan=True)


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
                        truth_fn=committed(wide_step(plain)),
                        conditioning=STEP_CONDITIONING.get((shape, scan)))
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


def _policy_cases() -> list[tuple[str, str, bool]]:
    """The fewest named policies but `full` that keep, offload, recompute, and leave to the block's recompute
    beside values they keep, each value a policy names so, in a plain stack and a scanned one: a policy's step
    is its values' together. One naming a recurrence's (`RECURRENT`) runs on the hybrid of gated delta nets
    and attention, every other on the dense decoder, so each decoder makes the values its policies name."""
    held = {}
    for name, policy in REMAT_POLICIES.items():
        kept = {*policy.save, *policy.offload}
        shape = "hybrid" if {*kept, *policy.recompute} & RECURRENT else "dense"
        held[shape, name] = {(shape, way, value) for way in ("save", "offload", "recompute")
                             for value in getattr(policy, way)}, kept
    for (shape, _), (values, kept) in held.items():
        named = {value for (other, _), (_, some) in held.items() if other == shape for value in some}
        values |= {(shape, "replayed", value) for value in named - kept if kept}
    cases, left = [], set().union(*(values for values, _ in held.values()))
    while left:
        shape, name = max(held, key=lambda case: len(held[case][0] & left))
        left -= held[shape, name][0]
        cases += [(shape, name, scan) for scan in (False, True)]
    return cases


POLICY_SEEDS = {"dense": 8, "hybrid": 32}
"""Check 1's declared seeds for a named policy's loss and gradients against `full`'s, by its decoder
(`seeds_for`, paired)."""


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
def against_full(shape, scan):
    """`full`'s decoder of `shape`, its draws, and its step compiled once for every policy: the reference arm
    and, in float64, the truth."""
    full = model_for(shape, remat="full")
    initialized = jax.jit(lambda key: nn.unbox(full.init(key, batch()["text"][:, :-1])))

    def draw(seed):
        return initialized(jax.random.key(seed)), jax.random.key_data(jax.random.key(seed + (1 << 20)))

    # Each arm run as the test's stack runs (`stacked`).
    arm = (lambda function: function) if scan else unrolled
    return (full, draw, arm(dew_path(gradient_step(full))),
            arm(jax.jit(gradient_step(full.clone(dtype=jnp.float64)))))


@pytest.mark.parametrize(("shape", "policy", "scan"), _policy_cases())
def test_named_policies_train_the_same_model_as_full(shape, policy, scan):
    """Saved and offloaded residuals feed the backward pass the values the recomputation would have produced,
    dropout and MTP included: over drawn decoders and keys, a named policy's loss, gradients and metrics on
    par with `full`'s, both from `full`'s float64 run (check 1)."""
    with stacked(scan):
        full, draw, reference, truth = against_full(shape, scan)
        assert_as_exact(gradient_step(full.clone(remat=policy)), reference, draw,
                        f"{policy} against full, a {shape} decoder, scan {scan}", seeds=POLICY_SEEDS[shape],
                        truth_fn=truth)


def test_a_rungs_recomputed_names_key_the_traces_that_read_them():
    """A jitted callable that reads its rung's recomputed, retained and offloaded names as it traces
    (`residuals.recomputing`) traces again under another rung, never replaying the trace JAX cached under
    the first: all three are contexts JAX keys its traces on, as the gathered weights' are."""
    from dew.nn.residuals import OFFLOADED, RETAINED, Residual, recomputed_memory, recomputing

    traced = []

    @jax.jit
    def read(x):
        traced.append((recomputed_memory(), RETAINED.value, OFFLOADED.value))
        return x

    for names, retained, offloaded in [
        ((Residual.DELTA_MEMORY,), (), ()),
        (None, (), ()),
        (None, (Residual.CONV,), ()),
        (None, (Residual.CONV,), (Residual.CONV,)),
    ]:
        with recomputing(names, retained=retained, offloaded=offloaded):
            read(jnp.ones(()))
    assert traced == [
        (True, (), ()),
        (False, (), ()),
        (False, (Residual.CONV,), ()),
        (False, (Residual.CONV,), (Residual.CONV,)),
    ], traced


CONTEXT_RUNGS = sorted(name for name, policy in REMAT_POLICIES.items() if Residual.CONTEXT in policy.save)
"""The rungs keeping a mixer's output (`Residual.CONTEXT`): attention's context, a recurrence's scan."""


@pytest.mark.parametrize("rung", CONTEXT_RUNGS)
def test_a_rung_keeping_its_attentions_context_replays_none_of_its_attention(rung):
    """A block's rung keeping its attention's context keeps what the attention's kernel route kept beside its
    output for its backward (`Residual.ATTENTION_KEPT`: its softmax's peaks and totals, a few floats a
    query), so the backward reads the attention's forward as it ran: a step under it multiplies fewer
    products than one under its twin keeping no context, which replays the attention's whole forward to
    recover them, and where it keeps every product's output besides, as many as the step recomputing
    nothing."""
    import dataclasses

    from model_support import attending

    from dew.nn.programs import equations

    policy = REMAT_POLICIES[rung]
    saved = set(policy.save)
    attn_ctx = {Residual.CONTEXT, Residual.ATTENTION_KEPT}
    twin = dataclasses.replace(
        policy,
        save=tuple(name for name in policy.save if name not in attn_ctx),
        offload=tuple(name for name in policy.offload if name not in attn_ctx),
    )
    ids = batch()["text"]

    @attending("rime")
    def products(remat) -> int:
        model = model_for("dense", remat=remat, dropout_rate=0.0)
        variables = nn.unbox(model.init(jax.random.key(0), ids))

        def loss(params):
            return jnp.mean(model.apply({**variables, "params": params}, ids, train=True))
        traced = jax.make_jaxpr(jax.grad(loss))(variables["params"])
        return sum(eqn.primitive.name == "dot_general" for eqn in equations(traced.jaxpr))

    assert products(rung) < products(twin), (rung, twin)
    if saved >= set(MLP_RESIDUALS):
        assert products(rung) == products(None), rung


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


def test_a_quantized_models_template_attention_names_its_context_which_its_forward_keeps_none_of():
    """An int8 Qwix model's ungated template attention (`attention_quantized.attend`, under its rule's dynamic
    absmax activations), whose forward names no `ATTENTION_KEPT`, names its output `CONTEXT` under a rung
    offloading both (`minimal_with_context_offload_all`), so the rung offloads its context: coalescing it
    into the template forward's `ATTENTION_KEPT` dropped it, saved by no name (row 19290)."""
    qwix = pytest.importorskip("qwix")
    from model_support import attending

    from dew.nn.programs import equations
    from dew.quantization import entry_methods, quantize_with

    ids = batch()["text"]
    base = model_for("dense", remat="minimal_with_context_offload_all", dropout_rate=0.0, output_gate=False)
    rule = qwix.QtRule(module_path=".*", weight_qtype=jnp.int8, act_qtype=jnp.int8)
    model = quantize_with(base, qwix.QtProvider([rule]), methods=entry_methods(base))

    @attending("rime")
    def named() -> int:
        variables = nn.unbox(model.init(jax.random.key(0), ids))

        def loss(params):
            return jnp.mean(model.apply({**variables, "params": params}, ids, train=True) ** 2)

        traced = jax.make_jaxpr(jax.grad(loss))(variables["params"])
        return sum(eqn.primitive.name == "name" and eqn.params.get("name") == Residual.CONTEXT
                   for eqn in equations(traced.jaxpr))

    assert named() > 0


def test_body_and_backend_derived_scan_unroll_and_active_span_ownership():
    """CUDA training scans (`decoder_stack._scanned_run` and `spanned.spanned_run`) share `scan_unroll`,
    unrolling light short sub-runs (3:1 hybrid 3-GDN sub-run, 2-sub-block 2-layer and 3-sub-block 1-layer
    dense spans) with `prevent_cse=True` outside active `spanned_run` forwards while keeping wide periodic
    runs, routed MoE scans/spans, inner scans inside active `spanned_run` replays, and CPU/TPU traces
    rolled, matching the plain stack against float64 truth (check 1)."""
    from dew.nn.backbones.looping import Loop
    from dew.nn.kernels import generation
    from dew.nn.pass_rules import ResidualReads, TimeReads
    from dew.nn.programs import equations

    ids = batch()["text"][:, :-1]
    short_dense = model_for("dense", num_nextn_predict_layers=0, remat="minimal", dropout_rate=0.0).clone(
        num_layers=3)
    moe_short = model_for("sparse", num_nextn_predict_layers=0, remat="minimal", dropout_rate=0.0).clone(
        num_layers=3)
    hybrid = model_for(
        "hybrid",
        layer_types=("linear_attention", "linear_attention", "linear_attention", "full_attention"),
        remat="minimal", dropout_rate=0.0,
    )
    wide_periodic = hybrid.clone(
        num_layers=12,
        layer_types=("linear_attention", "linear_attention", "linear_attention", "full_attention") * 3,
    )

    def _train_jaxpr(model, *, target: str = "sm103"):
        variables = nn.unbox(jax.eval_shape(model.init, jax.random.key(0), ids))
        others = {k: v for k, v in variables.items() if k != "params"}
        with stacked(scanned=True), generation.assumed(target), generation.chosen(attention="xla"):
            return jax.make_jaxpr(jax.grad(
                lambda p, o, x_ids: jnp.mean(
                    jnp.asarray(model.apply({**o, "params": p}, x_ids, train=True), jnp.float32) ** 2),
                argnums=0,
            ))(variables["params"], others, ids).jaxpr

    def _train_unrolls(model, length: int, *, target: str = "sm103") -> list[int]:
        return [eqn.params.get("unroll") for eqn in equations(_train_jaxpr(model, target=target))
                if eqn.primitive.name == "scan" and eqn.params.get("length") == length]

    # Backend gate: light 3-layer dense unrolls on CUDA (`sm103`) and stays rolled on explicit CPU and TPU.
    cuda_dense_u = _train_unrolls(short_dense, 3, target="sm103")
    cpu_dense_u = _train_unrolls(short_dense, 3, target="cpu")
    tpu_dense_u = _train_unrolls(short_dense, 3, target="v6e")
    assert cuda_dense_u and all(u == 3 for u in cuda_dense_u), cuda_dense_u
    assert cpu_dense_u and all(u == 1 for u in cpu_dense_u), cpu_dense_u
    assert tpu_dense_u and all(u == 1 for u in tpu_dense_u), tpu_dense_u

    # Body-work gate: heavy MoE (`routed=True`) and wide 3x4 periodic hybrid stay rolled on CUDA.
    moe_u, wide_u = _train_unrolls(moe_short, 3), _train_unrolls(wide_periodic, 3)
    assert moe_u and all(u == 1 for u in moe_u), moe_u
    assert wide_u and all(u == 1 for u in wide_u), wide_u

    # Spanned runs: light 2x2 and 3x1 dense spans unroll in forward/reverse; heavy 2x2 MoE span stays rolled.
    span_2x2 = model_for(
        "dense", num_nextn_predict_layers=0, remat="minimal", dropout_rate=0.0,
        loop=Loop(steps=2, step_norm=False, remat=True, rule=ResidualReads(2, TimeReads(3))),
    )
    span_3x1 = short_dense.clone(
        loop=Loop(steps=2, step_norm=False, remat=True, rule=ResidualReads(1, TimeReads(3))),
    )
    span_moe = model_for(
        "sparse", num_nextn_predict_layers=0, remat="minimal", dropout_rate=0.0,
        loop=Loop(steps=2, step_norm=False, remat=True, rule=ResidualReads(2, TimeReads(3))),
    )
    j_2x2, j_moe = _train_jaxpr(span_2x2), _train_jaxpr(span_moe)
    u_2x2 = [e.params.get("unroll") for e in equations(j_2x2)
             if e.primitive.name == "scan" and e.params.get("length") == 2]
    u_3x1 = _train_unrolls(span_3x1, 3)
    u_moe = [e.params.get("unroll") for e in equations(j_moe)
             if e.primitive.name == "scan" and e.params.get("length") == 2]
    assert len(u_2x2) >= 2 and all(u == 2 for u in u_2x2), u_2x2
    assert len(u_3x1) >= 2 and all(u == 3 for u in u_3x1), u_3x1
    assert len(u_moe) >= 2 and all(u == 1 for u in u_moe), u_moe
    # Unrolled spanned runs skip `scanned_remat` (`prevent_cse=True`); rolled spans keep `prevent_cse=False`.
    r_2x2 = [e for e in equations(j_2x2) if e.primitive.name == "remat2"]
    r_moe = [e for e in equations(j_moe) if e.primitive.name == "remat2"]
    assert r_2x2 and all(e.params.get("prevent_cse", True) for e in r_2x2), r_2x2
    assert r_moe and any(not e.params.get("prevent_cse", True) for e in r_moe), r_moe

    # Active span ownership: non-looped `spanned_local=True` hybrid unrolls; active span stays rolled
    # both for its 2x3 spanned run and for any inner short scan traced inside `span_forward()`.
    from dew.nn.backbones.decoder_block import span_forward

    local_remat = dataclasses.replace(REMAT_POLICIES["minimal"], spanned_local=True)
    nh_u = _train_unrolls(hybrid.clone(remat=local_remat), 3)
    assert nh_u and all(u == 3 for u in nh_u), nh_u
    with span_forward():
        in_span_u = _train_unrolls(hybrid.clone(remat=local_remat), 3)
    assert in_span_u and all(u == 1 for u in in_span_u), in_span_u
    active_spanned = short_dense.clone(
        num_layers=6, remat=local_remat,
        loop=Loop(steps=2, step_norm=False, remat=True, rule=ResidualReads(3, TimeReads(3))),
    )
    as_u = _train_unrolls(active_spanned, 2)
    assert len(as_u) >= 2 and all(u == 1 for u in as_u), as_u

    _check_unbanked_cuda_stack_skip(ids, moe_short, short_dense, wide_periodic)

    # 3:1 GDN+attention hybrid: unrolls on CUDA with `prevent_cse=True` and matches plain stack (check 1).
    h_vars = nn.unbox(jax.jit(hybrid.init)(jax.random.key(0), ids))
    with stacked(scanned=True), generation.assumed("sm103"), generation.chosen(attention="xla"):
        h_jaxpr = jax.make_jaxpr(jax.grad(lambda p: jnp.mean(
            jnp.asarray(hybrid.apply({**h_vars, "params": p}, ids, train=True), jnp.float32) ** 2
        )))(h_vars["params"]).jaxpr
        layer_scans = [e for e in equations(h_jaxpr)
                       if e.primitive.name == "scan" and e.params.get("length") == 3]
        assert layer_scans and all(e.params.get("unroll") == 3 for e in layer_scans), layer_scans
        remats = [e for e in equations(h_jaxpr) if e.primitive.name == "remat2"]
        assert remats and all(e.params.get("prevent_cse", True) for e in remats), remats
        init_hybrid = jax.jit(lambda key: nn.unbox(hybrid.init(key, ids)))
        assert_as_exact(
            gradient_step(hybrid), unrolled(dew_path(gradient_step(hybrid))),
            lambda seed: (init_hybrid(jax.random.key(seed)),
                          jax.random.key_data(jax.random.key(seed + (1 << 20)))),
            "unrolled CUDA 3:1 hybrid training scan against plain stack", seeds=STEP_SEEDS,
            truth_fn=unrolled(jax.jit(gradient_step(hybrid.clone(dtype=jnp.float64)))))


def _check_unbanked_cuda_stack_skip(ids, moe_short, short_dense, wide_periodic) -> None:
    """Unbanked short CUDA runs (<= _UNROLL_WORK_LIMIT stacked layers, non-periodic) skip jnp.stack + scan
    by default on CUDA training, while forced scanned, CPU, periodic, and longer unbanked runs stay
    scanned."""
    from flax import linen as nn

    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.kernels import generation
    from dew.nn.programs import equations

    loop2 = Loop(steps=2, step_norm=False, remat=True)

    def _default_scans(model, length: int, *, target: str = "sm103", forced_scan: bool = False) -> list:
        looped_model = model.clone(loop=loop2)
        variables = nn.unbox(jax.eval_shape(looped_model.init, jax.random.key(0), ids))
        others = {k: v for k, v in variables.items() if k != "params"}
        scan_ctx = generation.chosen(layer_scan="scanned") if forced_scan else contextlib.nullcontext()
        with scan_ctx, generation.assumed(target), generation.chosen(attention="xla"):
            jaxpr = jax.make_jaxpr(jax.grad(
                lambda p, o, x_ids: jnp.mean(
                    jnp.asarray(looped_model.apply({**o, "params": p}, x_ids, train=True),
                                jnp.float32) ** 2),
                argnums=0,
            ))(variables["params"], others, ids).jaxpr
        return [eqn for eqn in equations(jaxpr)
                if eqn.primitive.name == "scan" and eqn.params.get("length") == length]

    assert not _default_scans(moe_short, 3, target="sm103")
    assert _default_scans(moe_short, 3, target="sm103", forced_scan=True)
    assert _default_scans(moe_short, 3, target="cpu")
    assert _default_scans(wide_periodic, 3, target="sm103")
    assert _default_scans(short_dense.clone(num_layers=6), 6, target="sm103")

    # 21827: a collection holding both a stored `layers_0_2` bank and individual `layers_N` leaves
    # (e.g. partially frozen weights beside a banked run) must still merge through `StackView` on CUDA.
    base_vars = nn.unbox(jax.jit(short_dense.init)(jax.random.key(7), ids))
    base_params = dict(base_vars["params"])
    stacked_rest = jax.tree.map(
        lambda *xs: jnp.stack(xs, axis=0),
        *({k: v for k, v in base_params[f"layers_{i}"].items() if k != "mlp"} for i in range(3)),
    )
    mixed_params = {
        **{k: v for k, v in base_params.items() if k not in ("layers_0", "layers_1", "layers_2")},
        "layers_0_2": stacked_rest,
        **{f"layers_{i}": {"mlp": base_params[f"layers_{i}"]["mlp"]} for i in range(3)},
    }
    mixed_vars = {**base_vars, "params": mixed_params}
    with generation.assumed("sm103"), generation.chosen(attention="xla"):
        ref_out = jax.jit(lambda v: short_dense.apply(v, ids, train=True))(base_vars)
        mixed_out = jax.jit(lambda v: short_dense.apply(v, ids, train=True))(mixed_vars)
    np.testing.assert_array_equal(np.asarray(mixed_out), np.asarray(ref_out))


