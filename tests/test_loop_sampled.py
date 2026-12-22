"""A looped model's pass count drawn per microbatch from a bounded law
(`dew.training.phase_passes.SampledPasses`, row 7660)."""

import dataclasses
import math

import flax
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from reference_error import assert_as_exact, dew_path
from scipy import integrate, optimize, special, stats
from test_pass_weights import PASS_SEEDS, looped, phased_trainer

from dew.batch import LOOP_PASSES
from dew.data.pipeline import DeviceStep
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_stack import Loop
from dew.objectives.base import Ratio, Step
from dew.objectives.lm.objective import LMObjective
from dew.training import TrainerAdvanced
from dew.training.compiler import StepCompiler
from dew.training.phase_passes import SampledPasses

LAWS = [SampledPasses(mean=2.0, dispersion=0.5, cap=4), SampledPasses(mean=4.0, dispersion=0.5, cap=8),
        SampledPasses(mean=3.0, dispersion=0.0, cap=6), SampledPasses(mean=32.0, dispersion=0.0, cap=3),
        SampledPasses(mean=32.0, dispersion=1.0, cap=3), SampledPasses(mean=1e6, dispersion=0.1, cap=2)]
"""The note's law (mean 2, dispersion 0.5, cap 4), a wider one, a Poisson count (no dispersion), and two
whose cap holds little of their unbounded mass (a Poisson count of mean 32 is at most 3 with chance
~2e-11: a count redrawn past the cap would be drawn ~5e10 times), and one whose counts' mass lies where its
rate is drawn far below its mean (each count's mode near a log rate of 6.6, its mean's 13.8, 47 of its
deviations away)."""

DRAWS = 2_500
"""The microbatches a seed's key draws a law's counts at."""

SEEDS = 8
"""The keys a law's shares are read over (`sampling_gate.assert_draws_as_declared`)."""


SPAN = 40
"""The standard deviations either side of a count's mode past which its integrand over the log rate,
log-concave and at least as narrow as the log rate's normal density, is 0 beside its peak in float64."""


def probabilities(law: SampledPasses) -> np.ndarray:
    """The bounded law's probability at each count 1 to its cap, from its statement alone: the Poisson's
    closed form where it has no dispersion, its log probabilities normalized in log space; else the Poisson's
    probability integrated over the log-normal rate (scipy's adaptive quadrature in float64), each count's
    integrand about its own mode (scipy's root of its log's derivative) scaled by its peak, over `SPAN` of
    the log rate's deviations either side; conditioned on the cap."""
    mean, dispersion = law.mean, law.dispersion
    assert mean is not None and dispersion is not None, "a log-normal Poisson law holds both"
    location = math.log(mean - 1) - dispersion ** 2 / 2
    if dispersion == 0:
        logs = stats.poisson.logpmf(np.arange(law.cap), math.exp(location))
    else:
        logs = []
        for n in range(law.cap):
            # A rate past float64's range is a probability of 0 at every count, as the largest rate's is.
            def log_integrand(x, n=n):
                return (n * x - math.exp(min(x, 709.0)) - special.gammaln(n + 1)
                        - ((x - location) / dispersion) ** 2 / 2)

            def slope(x, n=n):
                return n - math.exp(min(x, 709.0)) - (x - location) / dispersion ** 2

            reach = SPAN * dispersion
            mode = optimize.brentq(slope, min(location, math.log(max(n, 1))) - reach,
                                   max(location, math.log(max(n, 1))) + reach, xtol=1e-15)
            peak = log_integrand(mode)
            # Breakpoints a peak's width apart near it, and doubling out to the span below it, so the
            # quadrature samples a peak far narrower than the span.
            width = 1 / math.sqrt(math.exp(mode) + dispersion ** -2)
            points = sorted({mode + step * width for step in range(-60, 61)}
                            | {mode - 2.0 ** power * width for power in range(6, 64)
                               if 2.0 ** power * width < reach})
            logs.append(peak + math.log(integrate.quad(
                lambda x, f=log_integrand, peak=peak: math.exp(f(x) - peak), mode - reach, mode + reach,
                points=points, limit=4000)[0]))
        logs = np.asarray(logs)
    unbounded = np.exp(logs - logs.max())
    return unbounded / unbounded.sum()


CAP = 3
"""The cap of the trainer cells' law, the passes their tiny looped decoder holds
(`test_pass_weights.looped`)."""

TRAINED = SampledPasses(mean=2.0, dispersion=0.5, cap=CAP)
"""The trainer cells' law."""


def token_draw(seed: int = 2) -> np.ndarray:
    """Two rows a device of 17 tokens, int32, on the host: a run handed them places them as it steps,
    compiling nothing of its own to make them."""
    rows = jax.device_count() * 2
    return np.random.default_rng(seed).integers(0, 256, (rows, 17), dtype=np.int32)


def token_batch(seed: int = 2) -> dict:
    """`token_draw` on the default device."""
    return {"text": jnp.asarray(token_draw(seed))}


def words(key) -> tuple[int, ...]:
    """A key's words, as a draw reads them."""
    return tuple(int(word) for word in np.asarray(jax.random.key_data(key)).ravel())


WEIGHED = {"last": {}, "mean": {"pass_weights": "mean"}, "gated": {"exit_entropy": 0.1}}
"""The ways a looped decoder's loss reads its passes: its last pass's output alone, the mean of every pass's
exit, and its exit gate's distribution over them (`exit_entropy`, the model gating its exits)."""


def counted_gradient(objective, batch):
    """The loss and gradient of `objective` over `batch`, one batch, run at the count the call gives its rows
    (`LOOP_PASSES`, a traced input), or at its model's own where it gives None."""
    def run(variables, passes=None):
        given = batch if passes is None else {**batch, LOOP_PASSES: passes}

        def loss(params):
            return objective.scalar_loss({**variables, "params": params}, given,
                                         Step(jnp.asarray(0), jax.random.key(0), None))[0]
        return jax.value_and_grad(loss)(variables["params"])
    return run


def test_a_sampled_runs_step_trains_a_batch_holding_its_count_at_that_count():
    """A run drawing its pass count per microbatch steps a batch that already holds its rows' count
    (`LOOP_PASSES`, a rollout's drawn at the run's count for its step, `dew.training.rollout.PassDrawing`) at
    that count, whatever the step draws for its microbatches: every call's loss the same, at one pass, while
    the calls draw other counts (row 17291: the drawing step dealt its own draws over the rollout's)."""
    from dew.training import Layout, Trainer
    from dew.training.compiler import DrawingStep

    model = looped()
    sampled = SampledPasses(2.0, 0.5, model.loop.steps)
    trainer = Trainer(LMObjective(model, 16), optax.sgd(0.0), key=jax.random.key(0),
                      advanced=TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0),
                                               sampled_passes=sampled))
    state, _, _ = trainer.place()
    batch = token_batch()
    step = trainer.compile(state, batch)
    assert isinstance(step, DrawingStep)
    held = {**batch, LOOP_PASSES: np.ones(batch["text"].shape[0], np.int32)}
    losses, drawn = [], []
    for _ in range(4):
        # The step donates its state, its weights unmoved at a rate of zero.
        state, loss, *_ = step(state, held)
        losses.append(float(loss))
        drawn.extend(step.counts)
    assert set(drawn) != {1}, drawn
    assert len(set(losses)) == 1, (losses, drawn)
    _check_exit_coda_rng_keys_across_drivers()


def _check_exit_coda_rng_keys_across_drivers() -> None:
    """Row 17710: a looped decoder with deterministic attention layers in the loop block and a stochastic
    `InContextMemoryMixer` dropout head in the exit coda neither crashes in `traced_once` (`InvalidRngError`)
    under fixed-count training nor splits RNG keys apart across fixed vs traced-count drivers."""
    from flax import linen as nn

    from dew.nn.backbones.layer_plan import LayerKind
    from dew.nn.memory import InContextMemory, Objective
    from dew.nn.mixers.memory import InContextMemoryMixer

    class _DropoutMemory(nn.Module):
        dtype: jnp.dtype | None = None

        @nn.compact
        def __call__(self, x):
            return nn.Dense(x.shape[-1], use_bias=False)(nn.Dropout(rate=0.25, deterministic=False)(x))

    mem_mixer = InContextMemoryMixer(
        InContextMemory(network=_DropoutMemory(), heads=2, head_features=4, chunk=4,
                        objective=Objective("dot")))
    loop = Loop(8, layers=(0, 6), remat=True, exits=True, backprop_steps=1)
    model = CausalTransformer(
        vocab_size=32, emb_features=32, num_layers=7, num_heads=2, mlp_features=64, max_seq_len=16,
        loop=loop, dtype="float32", dropout_rate=0.0, attention_dropout_rate=0.0,
        layer_types=("attention",) * 6 + ("memory",), kinds={"memory": LayerKind(mixer=mem_mixer)})
    ids = jnp.asarray(np.random.default_rng(17710).integers(0, 32, (2, 8)), jnp.int32)
    tree = nn.unbox(model.init(jax.random.key(0), ids))
    cot = jnp.asarray(np.random.default_rng(17711).normal(size=(2, 8, 32)), jnp.float32)

    def step(passes, key_seed: int):
        extra = {} if passes is None else {"loop_passes": jnp.int32(passes)}

        def loss(params):
            out, sown = model.apply({**tree, "params": params}, ids, train=True, mutable=["exits"],
                                    rngs={"dropout": jax.random.key(key_seed)}, **extra)
            exit_states = jnp.stack(sown["exits"]["states"])
            return jnp.sum(out * cot) + 0.1 * jnp.sum(exit_states ** 2), (out, exit_states)

        return jax.jit(jax.value_and_grad(loss, has_aux=True))(tree["params"])

    (val_f, (out_f, ex_f)), grad_f = step(None, 42)
    (val_c, (out_c, ex_c)), grad_c = step(8, 42)
    (_, (out_other, _)), _ = step(None, 99)
    from reference_error import assert_rows_near

    assert not np.array_equal(np.asarray(out_f), np.asarray(out_other))
    assert_rows_near(np.asarray([[val_f]]), np.asarray([[val_c]]), "dropout val", scaled=1e-5)
    assert_rows_near(np.asarray(out_f).reshape(-1, out_f.shape[-1]),
                     np.asarray(out_c).reshape(-1, out_c.shape[-1]), "dropout out", scaled=1e-5)
    assert_rows_near(np.asarray(ex_f).reshape(-1, ex_f.shape[-1]),
                     np.asarray(ex_c).reshape(-1, ex_c.shape[-1]), "dropout exits", scaled=1e-5)
    for gf, gc in zip(jax.tree.leaves(grad_f), jax.tree.leaves(grad_c), strict=True):
        a, b = np.asarray(gf), np.asarray(gc)
        assert_rows_near(a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1]), "dropout grad",
                         scaled=1e-5)

    # A dropout-enabled LoRA adapter targeting an exit-coda projection on a dropout-free loop block must
    # preserve native Linen scan RNG splitting (`pass_rngs is None`) for exact resume compatibility.
    from dew.lora import LoRA
    from dew.nn.backbones import looping

    plain_model = CausalTransformer(
        vocab_size=32, emb_features=32, num_layers=7, num_heads=2, mlp_features=64, max_seq_len=16,
        loop=loop, dtype="float32", dropout_rate=0.0, attention_dropout_rate=0.0)
    plain_tree = nn.unbox(plain_model.init(jax.random.key(0), ids))
    adapted = LoRA(rank=2, modules=("q_proj",), dropout=0.2).apply(plain_model, plain_tree, key=0)
    seen_pass_rngs: list[object] = []
    orig_opened = looping._Passes.opened

    def _spy_opened(self, module, x):
        out = orig_opened(self, module, x)
        seen_pass_rngs.append(self.pass_rngs)
        return out

    looping._Passes.opened = _spy_opened
    try:
        adapted.model.apply(adapted.variables, ids, train=True, rngs={"dropout": jax.random.key(7)})
    finally:
        looping._Passes.opened = orig_opened
    assert seen_pass_rngs == [None], seen_pass_rngs


def check_singleton_window_skip_and_sm103_carry_aliasing(tiny, vocab: int, switches_fn,
                                                         handing_on_fn) -> None:
    """Rows 17145 & 17146: verify (1) singleton `backprop_steps=1` skips the later block at `count=1` on
    sharded FSDP (both unrematted and rematted) matching 1-device parity; (2) `sm103 x8 FSDP` compiled HLO
    for `Loop(8, layers=(4, 12), backprop_steps=4, remat=True, gathered=False)` emits zero copies in every
    `conditional` skip arm."""
    import functools

    from flax import linen as nn
    from reference_error import assert_rows_near

    from dew.distributed.placement import Layout
    from dew.mesh import DEFAULT_RULES
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.sharding import placing
    from dew.telemetry import hlo
    from dew.training import MeshSpec

    fsdp4 = MeshSpec(fsdp=4).build(jax.devices()[:4])
    layout = Layout(min_shard=1)
    ids = jnp.asarray(np.random.default_rng(17146).integers(0, vocab, (4, 8)), jnp.int32)
    cot = jnp.asarray(np.random.default_rng(17147).normal(size=(4, 8, vocab)), jnp.float32)

    def scored_step(params, count, *, mod, base):
        out = mod.apply({**base, "params": params}, ids, train=True, loop_passes=count)
        return jnp.sum(out * cot)

    for remat in (False, True):
        loop = Loop(4, layers=(1, 3), backprop_steps=1, remat=remat, gathered="sharded")
        model = tiny(num_layers=4, loop=loop, dtype="float32")
        tree = nn.unbox(model.init(jax.random.key(0), ids))
        with jax.set_mesh(fsdp4), nn.logical_axis_rules(DEFAULT_RULES), placing(layout):
            placed = jax.device_put(tree, layout.shardings(fsdp4, tree))
            sharded_loss = functools.partial(scored_step, mod=model, base=placed)
            v_sh, g_sh = jax.jit(jax.value_and_grad(sharded_loss))(placed["params"], jnp.int32(1))
            prog = jax.make_jaxpr(jax.value_and_grad(sharded_loss))(placed["params"], jnp.int32(1))
        skips = [eqn.params["branches"][0].jaxpr for eqn in switches_fn(prog.jaxpr)
                 if handing_on_fn(eqn.params["branches"][0].jaxpr)]
        assert len(skips) >= 2, (remat, len(skips))
        v_ref, g_ref = jax.value_and_grad(functools.partial(scored_step, mod=model, base=tree))(
            tree["params"], jnp.int32(1))
        assert_rows_near(np.asarray([[v_sh]]), np.asarray([[v_ref]]), f"singleton remat={remat} val",
                         scaled=1e-4)
        for gs, gr in zip(jax.tree.leaves(g_sh), jax.tree.leaves(g_ref), strict=True):
            a, b = np.asarray(gs), np.asarray(gr)
            assert_rows_near(a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1]),
                             f"singleton remat={remat} grad", scaled=1e-3)

    from jax.sharding import NamedSharding, PartitionSpec as P

    mesh8 = MeshSpec(fsdp=8).build(compile_only_gpus("sm103", 8))
    loop8 = Loop(8, layers=(4, 12), backprop_steps=4, remat=True, gathered=False)
    model8 = tiny(num_layers=14, loop=loop8, dtype="bfloat16", emb_features=64, num_heads=4,
                  mlp_features=128)
    ids8_raw = jax.ShapeDtypeStruct((8, 16), jnp.int32)
    key8 = jax.ShapeDtypeStruct((), jax.random.key(0).dtype)
    tree8 = jax.eval_shape(model8.init, key8, ids8_raw)
    raw8 = nn.unbox(tree8)
    ids8 = jax.ShapeDtypeStruct((8, 16), jnp.int32, sharding=NamedSharding(mesh8, P("fsdp", None)))
    count8 = jax.ShapeDtypeStruct((), jnp.int32, sharding=NamedSharding(mesh8, P()))
    with jax.set_mesh(mesh8), nn.logical_axis_rules(DEFAULT_RULES), placing(layout):
        placed8 = jax.tree.map(lambda leaf, sh: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=sh),
                               raw8, layout.shardings(mesh8, tree8))
        other8 = {name: subtree for name, subtree in placed8.items() if name != "params"}

        def loss8(p, rest, tokens, count):
            return jnp.sum(model8.apply({**rest, "params": p}, tokens, train=True, loop_passes=count),
                           dtype=jnp.float32)

        compiled8 = jax.jit(jax.value_and_grad(loss8)).lower(
            placed8["params"], other8, ids8, count8).compile()
    skip_copies: list[tuple[str, str, str, list[int]]] = []
    for mod in hlo.compiled_modules(compiled8):
        by_comp: dict[str, list[hlo.Instruction]] = {}
        for inst in hlo.instructions(mod):
            by_comp.setdefault(inst.computation, []).append(inst)
        for group in by_comp.values():
            for inst in group:
                if inst.opcode == "conditional" and inst.called:
                    skip_copies.extend(
                        (inst.name, inst.called[0], op.name, list(op.proto.shape.dimensions))
                        for op in by_comp.get(inst.called[0], ())
                        if op.opcode == "copy" and math.prod(op.proto.shape.dimensions) >= 1024
                    )
    assert not skip_copies, skip_copies


DISCRETE = SampledPasses(cap=4, law="discrete", choices=(1, 2, 4), weights=(0.5, 0.25, 0.25))
"""A discrete law over a loop of 4 passes: one, two or four, never three (row 17375)."""


def test_a_discrete_pass_law_draws_each_choice_at_its_weight_and_no_other_count():
    """A discrete law draws each of its choices at its weight over their sum, as a fair sampler would over
    `SEEDS` keys of `DRAWS` microbatches each, and never a count it names no weight for (row 17375)."""
    from sampling_gate import assert_draws_as_declared

    def counts_of(seed: int) -> list[int]:
        drawn = [DISCRETE.count([0, seed], position) for position in range(DRAWS)]
        assert set(drawn) <= set(DISCRETE.choices), sorted(set(drawn))
        return [drawn.count(choice) for choice in DISCRETE.choices]

    chances = np.asarray(DISCRETE.weights) / sum(DISCRETE.weights)
    assert_draws_as_declared(counts_of, chances, "a discrete pass law", seeds=SEEDS)


LEGACY = {"written": {"mean": 2.0, "dispersion": 0.0}, "other mean": {"mean": 3.0, "dispersion": 0.0},
          "no dispersion": {"mean": 2.0}, "dispersed": {"mean": 2.0, "dispersion": 0.5},
          "wider cap": {"mean": 2.0, "dispersion": 0.0, "cap": 5}}
"""The fields a discrete law's record held before it took no mean or dispersion: as it wrote them, and
records no such law wrote."""


@pytest.mark.parametrize("legacy", LEGACY.values(), ids=LEGACY)
def test_a_saved_run_whose_discrete_law_holds_its_mean_reads_as_the_law(legacy):
    """A saved run whose discrete pass law records a mean and a dispersion, as the law wrote them before it
    took neither (its choices' weighted mean, a dispersion of 0, its largest choice its cap), reads as the
    law (`SampledPasses.normalize_saved`, its class's record or its fields alone); one whose mean is no such
    mean, whose dispersion is missing or not 0, or whose cap passes its choices, is refused (row 17559:
    every such saved run was refused)."""
    from dew.config.lm import LMRunConfig

    def written(record):
        if isinstance(record, dict):
            held = {name: written(value) for name, value in record.items()}
            return {**held, **legacy} if record.get("law") == "discrete" else held
        return [written(value) for value in record] if isinstance(record, list) else record

    # A run's loop and passes run a pretrained decoder's block.
    run = LMRunConfig(pretrained="decoder", loop=Loop(4, layers=(0, 1)), passes=DISCRETE)
    saved = written(run.to_dict())
    bare = written(DISCRETE.record())
    if legacy == LEGACY["written"]:
        assert LMRunConfig._from_saved(saved).passes == DISCRETE
        assert SampledPasses.normalize_saved(bare) == DISCRETE.record()
        return
    assert SampledPasses.normalize_saved(bare) == bare
    with pytest.raises(ValueError):
        LMRunConfig._from_saved(saved)


def test_a_resume_under_another_discrete_law_is_another_computation_and_a_poisson_record_reads_alike():
    """A run's training record holds a discrete law's choices and weights, so a resume under other weights or
    choices differs from its checkpoint as another computation, which an exact resume refuses, and under
    its own does not; each law records the parameters it draws by alone, a log-normal Poisson law what it
    recorded before the discrete law, so its checkpoints resume alike; and a law given another's parameters,
    or that would draw no count, is refused as it is stated; a log-normal law reads as written before it, its
    mean, dispersion and cap in their places (row 17375)."""
    from dew.training.startup import training_differs

    def record(law: SampledPasses) -> dict:
        return {"sampled_passes": law.record()}

    reweighed = dataclasses.replace(DISCRETE, weights=(0.25, 0.25, 0.5))
    rechosen = dataclasses.replace(DISCRETE, choices=(1, 3, 4))
    assert training_differs(record(DISCRETE), record(reweighed))
    assert training_differs(record(DISCRETE), record(rechosen))
    assert not training_differs(record(DISCRETE), record(DISCRETE))
    assert set(LAWS[0].record()) == {"mean", "dispersion", "cap", "law"}
    assert SampledPasses(2.0, 0.5, 4) == LAWS[0]
    assert set(DISCRETE.record()) == {"cap", "law", "choices", "weights"}
    for stated in ({"law": "lognormal-poisson", "mean": 2.0, "dispersion": 0.5},
                   {"mean": 2.0}, {"dispersion": 0.5},
                   {"choices": (1, 5), "weights": (1.0, 1.0)}, {"choices": (1, 2), "weights": (1.0, -1.0)},
                   {"choices": (1, 2), "weights": (0.0, 0.0)}, {"choices": (1, 2), "weights": (1.0,)}):
        with pytest.raises(ValueError):
            SampledPasses(**{**dataclasses.asdict(DISCRETE), **stated})


def test_a_discrete_law_of_large_finite_weights_draws_each_choice_at_its_share():
    """A discrete law whose weights are finite but sum past float64's largest draws each choice at its share,
    their sum taken over the largest (row 17413: the sum overflowed, every chance 0, and the law drew its last
    choice alone); a run counts a step's work at the counts its law draws alone, none at a choice of no
    weight (row 17414)."""
    from dew.training import Trainer

    law = SampledPasses(cap=CAP, law="discrete", choices=(1, 2, CAP), weights=(1e308, 0.0, 1e308))
    assert law.cumulative.tolist() == [0.5, 0.5, 1.0]
    trainer = Trainer(LMObjective(looped(steps=CAP), 16), optax.sgd(0.1), key=jax.random.key(0),
                      advanced=TrainerAdvanced(sampled_passes=law))
    counted = trainer.phase_passes.counted()
    assert counted is not None and [each is not None for each in counted] == [True, False, True]


def test_a_checkpoint_resumes_only_as_its_run_counted_its_passes(tmp_path, monkeypatch):
    """A looped decoder's run at its fixed count of passes resumed drawing its count per microbatch by a
    discrete law, and one drawing it resumed at its fixed count: each is another computation, which a resume
    refuses, where a run resumed as it ran resumes (row 17412: the fixed run's record named no law, and a
    resume drawing one differed on no key both records held); and the drawing run, its steps split in two
    microbatches, resumed by a trainer of another key draws the counts it drew, so it ends where its run
    uninterrupted ends, bit for bit (row 17696: the resumed run drew them under its own trainer's key); and
    that trainer placing a checkpoint an earlier Dew wrote, which records no key, after it draws under its
    own again for that state, and still under the first's for the first's (its review: a placement kept the
    last one's key; row 17806: a placement rebound the state another placed)."""
    import itertools

    from dew.data.dataset import Loader, replayed
    from dew.training import Checkpoints, Trainer
    from dew.training.compiler import DrawingStep

    batch = token_batch()
    data = Loader(replayed(lambda partition: itertools.repeat(batch)), None, batch=batch["text"].shape[0],
                  records=None)
    law = SampledPasses(cap=CAP, law="discrete", choices=(1, CAP), weights=(1.0, 1.0))
    model, optimizer = looped(steps=CAP), optax.sgd(0.1)

    def trainer(name: str, sampled: SampledPasses | None, key: int = 0) -> Trainer:
        return Trainer(LMObjective(model, 16), optimizer, key=jax.random.key(key), split=2,
                       checkpoints=Checkpoints(str(tmp_path / name)),
                       advanced=TrainerAdvanced(sampled_passes=sampled))

    for name, written, resumed in (("fixed", None, law), ("drawn", law, None)):
        trainer(name, written).fit(data, steps=1, checkpoint_every=1, log_every=100)
        with pytest.raises(ValueError):
            trainer(name, resumed).fit(data, steps=2, resume="require", log_every=100)
    assert int(trainer("fixed", None).fit(data, steps=2, resume="require", log_every=100).step) == 2
    whole = trainer("whole", law).fit(data, steps=4, log_every=100)
    resuming = trainer("drawn", law, key=7)
    resumed_apart = resuming.fit(data, steps=4, resume="require", log_every=100)
    jax.tree.map(np.testing.assert_array_equal, jax.device_get(resumed_apart.variables),
                 jax.device_get(whole.variables))
    from dew.training.phase_passes import PhasePasses

    with monkeypatch.context() as patched:
        patched.setattr(PhasePasses, "drawn_record", lambda self, words: {})
        trainer("earlier", law).fit(data, steps=1, checkpoint_every=1, log_every=100)
    placing = trainer("drawn", law, key=7)
    placed = {}
    for directory in ("drawn", "earlier"):
        placing.checkpoints = Checkpoints(str(tmp_path / directory))
        placed[directory] = placing.place()[0]
    # Each placed state's step draws as its own placement bound it, and so does the step of the state it
    # steps to, the two runs' one run key binding neither to the other's (row 17806: a second placement's
    # key was drawn under by the first's state).
    held = {**batch, LOOP_PASSES: np.ones(batch["text"].shape[0], np.int32)}
    # The state a fit returns draws on as its run drew, its resumed checkpoint's key's.
    returned = resuming.compile(resumed_apart, batch)
    assert isinstance(returned, DrawingStep)
    first = [law.count(words(jax.random.key(0)), position) for position in range(16)]
    assert [returned.draw(position) for position in range(16)] == first
    for directory, key in (("drawn", 0), ("earlier", 7)):
        expected = [law.count(words(jax.random.key(key)), position) for position in range(16)]
        step = placing.compile(placed[directory], batch)
        assert isinstance(step, DrawingStep)
        stepped = step(placed[directory], held)[0]
        again = placing.compile(stepped, batch)
        assert isinstance(again, DrawingStep)
        for each in (step, again):
            assert [each.draw(position) for position in range(16)] == expected, directory


def test_a_cooldown_its_resume_runs_first_draws_as_its_run_drew(tmp_path, monkeypatch):
    """A run drawing its looped model's pass count per microbatch, preempted inside a cooldown branch (the
    branch pending at its saved step), resumed by a trainer of another key: the branch, run before the run's
    own step compiles, draws as the run drew, and so does the run after it, which lands where the run nobody
    stopped lands, bit for bit (row 17806's review: a branch's step drew under no key, and the run took it
    after)."""
    import itertools
    import signal

    import dew.training.trainer as fitting
    from dew.data.dataset import Loader, replayed
    from dew.training import Checkpoints, Cooldowns, Trainer
    from dew.training.runtime import Preempted, PreemptionNotice

    batch = token_batch()
    law = SampledPasses(cap=CAP, law="discrete", choices=(1, CAP), weights=(1.0, 1.0))

    def fit(name: str, key: int):
        # A cooldown scales the rate its optimizer's state holds, and scores its branch on a validation split.
        rated = optax.inject_hyperparams(optax.sgd)(learning_rate=0.1)
        trainer = Trainer(LMObjective(looped(steps=CAP), 16), rated, key=jax.random.key(key), split=2,
                          checkpoints=Checkpoints(str(tmp_path / name)),
                          advanced=TrainerAdvanced(sampled_passes=law))
        data = Loader(replayed(lambda partition: itertools.repeat(batch)),
                      lambda partition: iter([batch] * 2), batch=batch["text"].shape[0], records=None)
        return trainer.fit(data, steps=4, log_every=100, checkpoint_every=1, eval_every=100,
                           cooldowns=Cooldowns(at=(2,), length=2))

    checks = itertools.count(1)

    class Noticed(PreemptionNotice):
        def reached(self) -> bool:
            # Steps 1 and 2 check first; the third check is the branch's after its first step.
            if next(checks) == 3:
                signal.raise_signal(signal.SIGTERM)
            return super().reached()

    whole = fit("whole", 0)
    with monkeypatch.context() as patched, pytest.raises(Preempted):
        patched.setattr(fitting, "PreemptionNotice", Noticed)
        fit("cut", 0)
    assert Checkpoints(str(tmp_path / "cut")).cooldown(2) is not None
    resumed = fit("cut", 7)
    assert Checkpoints(str(tmp_path / "cut")).cooldown(2) is None
    jax.tree.map(np.testing.assert_array_equal, jax.device_get(resumed.variables),
                 jax.device_get(whole.variables))


def test_a_multimodal_wrappers_looped_decoder_trains_at_its_drawn_counts_and_resumes(tmp_path):
    """A multimodal wrapper over a looped decoder (`MultimodalTransformer`, its forward naming the count of
    passes a call runs) trains drawing its count per microbatch (`sampled_passes`) and resumes as it ran:
    its forward read as counted where its count was handed on by keyword alone and refused (row 17583)."""
    import itertools

    from dew.data.dataset import Loader, replayed
    from dew.nn.multimodal import MultimodalTransformer
    from dew.nn.vision import GemmaProjector, SiglipVision
    from dew.training import Checkpoints, Trainer

    batch = token_batch()
    data = Loader(replayed(lambda partition: itertools.repeat(batch)), None, batch=batch["text"].shape[0],
                  records=None)
    decoder = looped(steps=CAP)
    model = MultimodalTransformer(
        decoder, SiglipVision(hidden_size=16, intermediate_size=32, num_layers=1, num_heads=2, image_size=8,
                              patch_size=4),
        GemmaProjector(text_width=decoder.emb_features, patches_per_side=2, tokens_per_side=1),
        family="gemma3", image_token_id=1)
    law = SampledPasses(cap=CAP, law="discrete", choices=(1, CAP), weights=(1.0, 1.0))

    def trainer() -> Trainer:
        return Trainer(LMObjective(model, 16), optax.sgd(0.1), key=jax.random.key(0),
                       checkpoints=Checkpoints(str(tmp_path / "run")),
                       advanced=TrainerAdvanced(sampled_passes=law))

    trainer().fit(data, steps=1, checkpoint_every=1, log_every=100)
    assert int(trainer().fit(data, steps=2, resume="require", log_every=100).step) == 2


def test_a_sampled_run_whose_variables_are_on_the_host_is_refused_as_it_is_built():
    """A run drawing its pass count per microbatch whose stated layout keeps its variables on the host (a
    host-master run, which no plan of the devices steps) is refused as the trainer is built (rows 8271,
    8400), and on a part whose table prices the streamed step (an H100's) a run of the default layout is
    never offered the streamed host layout (`streaming.refusal`), where the same run drawing no count is
    (row 8441: on the CPU's own table no part prices it, which refused both alike)."""
    from test_host_training import assumed_on_cpu

    from dew.training import Layout, Trainer, streaming

    with pytest.raises(ValueError):
        Trainer(LMObjective(looped(steps=CAP), 16), optax.sgd(0.1), key=jax.random.key(0),
                advanced=TrainerAdvanced(layout=Layout(host=("variables",), min_shard=1, tolerance=1.0),
                                         sampled_passes=TRAINED))
    drawing, fixed = (Trainer(LMObjective(looped(steps=CAP), 16), optax.adam(0.1), key=jax.random.key(0),
                              advanced=given) for given in (TrainerAdvanced(sampled_passes=TRAINED),
                                                            TrainerAdvanced()))
    with assumed_on_cpu("sm90"):
        assert streaming.refusal(fixed, stated=False, ahead=False) is None
        assert streaming.refusal(drawing, stated=False, ahead=False) is not None


def unnormed() -> CausalTransformer:
    """A tiny decoder whose middle layer a loop of `CAP` passes runs, its queries and keys un-normed, whose
    scale QK-Clip bounds."""
    return CausalTransformer(vocab_size=256, emb_features=32, num_layers=3, num_heads=2, mlp_features=48,
                             max_seq_len=128, qk_norm=False,
                             loop=Loop(CAP, layers=(1, 2)))


class Replayed(LMObjective):
    """The LM objective, its statistics its loss's total and mass as a pair, no `Ratio`: a window replays
    them (`pooled_by_mean`), whatever the step's pass count."""

    def loss(self, variables, batch, step):
        stats, aux = super().loss(variables, batch, step)
        return (stats.total, stats.mass), aux

    def reduce_loss(self, stats):
        total, mass = stats
        return super().reduce_loss(Ratio(total, mass))


DECIDED = {**WEIGHED, "input-lm": {"input_lm": 0.5}}
"""A decision loss's readings of its backbone's passes (`WEIGHED`), and its last pass's beside the rows' own
next-token term (`input_lm`), whose causal read of the rows runs the backbone again."""


CONTEXT_CONDITIONING = 8
"""The weighed check's declared seeds for the context-encoding decision (`seeds_for(..., conditioning=True)`
on the fleet): its cross-attention's one-element gates (alpha_cross_attn, alpha_dense), beside the embedding
and a norm's scale, left the unweighted check undecided at its `PASS_SEEDS` and at 512 seeds over larger
inputs alike (a gate's single number spreads one draw's ratio; the gate's own hint, fewer shared factors),
where each element weighed by the reference's own rounding there decides at 8."""


@pytest.mark.parametrize("count", [3])
def test_a_decision_heads_cap_program_whose_backbone_encodes_its_context_runs_both_passes_at_the_count(count):
    """A decision run whose backbone encodes each row's context in a pass of its own (`context_encoder=
    "backbone"`), read by cross-attention before its first layer, drawing its pass count per microbatch:
    the context's pass and the answering pass both run the backbone's loop at the drawn count
    (`BackboneCall.loop_passes`), so its loss and every gradient are on par from float64 with the decision
    over the backbone of that count's own (`with_passes`, whose both passes run its count; check 1). A
    context encoded at the cap beside an answer at the count is another model's, which this holds apart."""
    from decision_support import decision_rows
    from test_decision_context import QUESTION, ROWS

    from dew.data import ByteTokenizer
    from dew.data.dataset import DataPartition
    from dew.decision import DecisionObjective, Example, Specials
    from dew.nn.cross_attention import CrossAttention

    def objective(over):
        return DecisionObjective(over, tokenizer=ByteTokenizer(), specials=Specials(None, 10, 0, "\x00", 255),
                                 context_encoder="backbone")

    model = looped(steps=CAP).clone(max_seq_len=512, cross_attention=CrossAttention((0,), 32))
    fixed = model.with_passes(count)
    capped = objective(model)
    rows = [Example(text, QUESTION, {"pick": label}, context=note) for text, label, note in ROWS[:4]]
    batch = next(decision_rows(rows, 2, objective=capped.data()).train(DataPartition()))
    passes = np.full((len(batch["labels"]),), count, np.int32)

    initialized = jax.jit(capped.init)

    def draw(seed):
        # Its tree unboxed, as a step holds it, which the context's pass reads leaf by leaf.
        return flax.linen.unbox(initialized(jax.random.key(seed))), passes

    def own(variables, _):
        return counted_gradient(objective(fixed), batch)(variables)

    def own_in_float64(variables, _):
        # The fixed-count backbone in the truth's own precision.
        return counted_gradient(objective(fixed.clone(dtype=jnp.float64)), batch)(variables)

    # Each count's own model is Dew's (`dew_path`): an invariance claim, held against it compiled alike.
    assert_as_exact(jax.jit(counted_gradient(capped, batch)), dew_path(jax.jit(own)), draw,
                    f"a context-encoding decision at {count} passes", seeds=PASS_SEEDS,
                    truth_fn=jax.jit(own_in_float64), conditioning=CONTEXT_CONDITIONING)


class _Kept(DeviceStep):
    """A device step that hands its batch on as it is, another program's than none."""

    def __call__(self, batch):
        return batch


def test_a_later_phase_of_a_sampled_run_planned_off_the_loop_lays_out_the_batch_its_boundary_steps():
    """A run drawing its pass count per microbatch whose phases end in other device steps plans its later
    phase's step off the loop over that phase's selection apart (`PhasePasses.apart`): the batch that compile
    lays its step out over holds the microbatches' drawn counts (`LOOP_PASSES`), as the batch the boundary
    steps does, so the program it warms is the boundary's, not the cap's static one."""
    sampled = phased_trainer(looped(steps=CAP), 0, None, advanced=TrainerAdvanced(sampled_passes=TRAINED))
    sampled.phase_passes.read([(), (_Kept(),)])
    apart = sampled.phase_passes.apart(1)
    off_loop = StepCompiler(apart.base, sampled._compiler.links(sampled.device_mesh), None, apart,
                            sampled.fit_policy.remat)
    batch = token_batch()
    assert set(off_loop.counted(batch)) == set(sampled._compiler.counted(batch))
