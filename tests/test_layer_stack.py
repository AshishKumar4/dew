"""The decoder's layer stack under flax's scan and over the stage axis.

A decoder groups consecutive layers that share a parameter shape and a
computation and runs each group as iterations of one body, unless a test unrolls
it (`model_support.unrolled`, `generation.chosen(layer_scan="plain")`); a stage axis on
the mesh in context runs the stack as a GPipe pipeline. Both read the
plain loop's variables tree through `StackView`, so the tests here hold the
tree, the logits, the decode path, the loss and the gradients to the plain
loop's, with the largest observed difference written beside each bound.
"""

import functools
import json
from pathlib import Path
from types import SimpleNamespace

import interop_support
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import selection_margins
from arm_arithmetic import float64_held, unrewritten
from flax import linen as nn
from model_support import attending, flat_tree, largest_difference, stepped_decode, steps_from, unrolled
from reference_error import (
    FEWEST_SEEDS,
    GateFailure,
    as_given,
    assert_as_exact,
    equations,
    seeds_for,
    widened,
    without_ynn,
)
from rounding_bound import rounding_scale
from sharded import assert_sharded
from token_support import token_rows

from dew.distributed.batches import shard_batch
from dew.inference.banks import HeldBanks
from dew.interop import Pretrained
from dew.interop.hf_decoders import translate_config
from dew.nn.backbones.decoder_stack import Loop, StackView
from dew.nn.backbones.layer_names import array_rows, stacked_rows, stored_layers
from dew.nn.mixers.attention import ATTENTION_AXES
from dew.nn.mlp import MLP_AXES
from dew.nn.moe import BANKED_EXPERTS, experts_apart
from dew.nn.sharding import boxed, boxed_axes, pipeline_microbatches
from dew.objectives.base import Step
from dew.objectives.lm import LMObjective
from dew.objectives.routing import ExpertBalance
from dew.registry import models
from dew.training import Layout, MeshSpec

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "hf"
VOCAB = 64
SEQ_LEN = 15
BATCH = 8
TINY_SHARD = 256
HOST_STACK_SEEDS = 512
"""The host-resident stack's check-1 seeds, sized by `seeds_for` on 2026-10-20 on armada."""

FIXTURE_NAMES = ("qwen3-tiny", "deepseek-v3-tiny", "gemma4-e2b", "gemma3n-tiny")


def fixture_pair(name, **overrides):
    """The fixture's model, which scans its stack, with the fixture's weights."""
    directory = FIXTURES / name
    pretrained = Pretrained.load(
        str(directory), dtype="float32", **overrides)
    return pretrained.model, pretrained.variables, directory


def paths(tree):
    return [jax.tree_util.keystr(path) for path, _ in jax.tree_util.tree_leaves_with_path(tree)]


@attending("reference")
@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.parametrize("name", sorted(FIXTURE_NAMES))
def test_a_scanned_fixture_scores_as_the_plain_loop(name):
    """The fixture's weights through the scanned stack: the runs the geometry
    implies, the same logits as the plain loop and the reference parity of
    tests/test_hf_decoders.py. Largest observed |logit difference| against
    the plain loop on CPU: qwen3-tiny 3.3e-06, and 0.0 for the three whose
    layers all differ from their neighbours."""
    model, variables, directory = fixture_pair(name)
    ids = jnp.asarray(np.load(directory / "input_ids.npy"), jnp.int32)
    reference = np.load(directory / "logits.npy")

    plain = np.asarray(unrolled(model.apply)(variables, ids))
    logits = np.asarray(model.apply(variables, ids))

    difference = float(np.max(np.abs(logits - plain)))
    assert difference < 1e-5, f"max |logit difference| {difference:.3e}"
    assert np.array_equal(np.argmax(logits, axis=-1), np.argmax(plain, axis=-1))
    assert float(np.max(np.abs(logits - reference))) < 1e-4


@attending("reference")
@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.parametrize("name", sorted(FIXTURE_NAMES))
def test_a_scanned_fixture_decodes_through_the_cache(name):
    """A prefill and single-token steps through the scanned stack's cache
    against the whole sequence at once. Largest observed difference on
    CPU: 3.4e-06 (qwen3-tiny)."""
    scanned, variables, directory = fixture_pair(name, max_seq_len=16)
    ids = jnp.asarray(np.load(directory / "input_ids.npy")[:1, :8], jnp.int32)
    whole = jnp.asarray(scanned.apply(variables, ids))

    state = nn.unbox(scanned.init(jax.random.key(0), ids[:, :1], decode=True))
    assert paths(state["cache"]) == paths(nn.unbox(unrolled(scanned.init)(jax.random.key(0), ids[:, :1],
                                                                          decode=True))["cache"])
    steps = []
    for position in range(ids.shape[1]):
        step, state = scanned.apply(
            {**variables, "cache": state["cache"]}, ids[:, position:position + 1],
            decode=True, mutable=["cache"])
        steps.append(step)

    difference = float(jnp.max(jnp.abs(jnp.concatenate(steps, axis=1) - whole)))
    assert difference < 1e-5, f"max |logit difference| {difference:.3e}"

    if name == "gemma4-e2b":
        np.testing.assert_array_equal(steps[-1][:, -1].argmax(-1), whole[:, -1].argmax(-1))


def gemma4_config(**overrides):
    """A gemma4-e2b shaped decoder twice the fixture's depth: runs of sliding
    layers, a full layer between them, four sharing layers at the end."""
    config = translate_config(json.loads((FIXTURES / "gemma4-e2b" / "config.json").read_text()))
    config.update(
        num_layers=12,
        layer_types=("sliding_attention",) * 5 + ("full_attention",)
        + ("sliding_attention",) * 5 + ("full_attention",),
        kv_shared_layers=(8, 9, 10, 11), max_seq_len=16)
    config.update(overrides)
    return config


def gemma3n_config(**overrides):
    """A gemma3n-tiny shaped decoder of ten layers: sparsity on the first
    five, one width, the last two sharing keys and values."""
    config = translate_config(json.loads((FIXTURES / "gemma3n-tiny" / "config.json").read_text()))
    config.update(
        num_layers=10,
        layer_types=("sliding_attention",) * 4 + ("full_attention",)
        + ("sliding_attention",) * 4 + ("full_attention",),
        mlp_features=(48,) * 10, activation_sparsity_pattern=(0.95,) * 5 + (0.0,) * 5,
        kv_shared_layers=(8, 9), max_seq_len=16)
    config.update(overrides)
    return config


def deepseek_config(**overrides):
    """A deepseek-v3-tiny shaped decoder of six layers, one dense then five routed."""
    config = translate_config(json.loads((FIXTURES / "deepseek-v3-tiny" / "config.json").read_text()))
    config.update(num_layers=6, layer_types=("full_attention",) * 6, max_seq_len=16)
    config["mixture"] = {**config["mixture"], "layers": (1, 2, 3, 4, 5)}
    config.update(overrides)
    return config


# Gemma 3n keeps the initialized forward check but checks gradients at
# reference-scale projections with a live per-layer-input residual; its
# default zero correction scales put that residual exactly at RMSNorm's
# epsilon floor. The resulting high-gain Jacobian is sensitive even to
# one-ULP weight perturbations without any sparse-ReLU branch changing.
def deepseek_widths_config(**overrides):
    """The DeepSeek-shaped stack with a dense width per layer beside the routed
    experts' own width, and no prediction depth, which would need one width."""
    return deepseek_config(**{"mlp_features": (32, 48, 40, 48, 32, 40), "num_nextn_predict_layers": 0,
                              **overrides})


SHAPE_CONFIGS = {"gemma4": gemma4_config, "gemma3n": gemma3n_config, "deepseek": deepseek_config,
                 "deepseek_widths": deepseek_widths_config}
"""Each shape's decoder record, its fields overridden by keyword."""


def shaped(shape: str):
    """A builder of `shape`'s decoder at a dtype, its fields overridden by keyword."""
    def build(dtype=jnp.float32, **overrides):
        return models.build("causal_transformer", SHAPE_CONFIGS[shape](**overrides), dtype=dtype)
    return build


SHAPES = {shape: shaped(shape) for shape in SHAPE_CONFIGS}

SCAN_WIDTHS = {"gemma3n": {"mlp_features": (192,) * 10}, "gemma4": {"per_layer_input_dim": 32}}
"""Each shape's widths for the scanned stack's check 1, where the fixture's leave a draw's error to a few
of its values: Gemma 3n's sparse layers keep about ten of 192 units a token at 0.95 sparsity, where 48
keep two, as the architectures cell found (tests/test_architectures.py); Gemma 4's per-layer inputs are
32 wide, where at the fixture's 8 Dew paired with the plain loop did not resolve within 4096 draws (the
released E2B's are 256)."""
SCAN_ROWS = {"gemma3n": 32}
"""Each shape's rows a draw where more than BATCH's make its check cheaper: at 8 rows Gemma 3n's plain
loop against itself resolved at 512 draws, a verdict of 417 s on armada, at 32 rows at 256, one of 57 s."""
SCAN_MARGIN = 5e-5
"""The least selection margin a scanned-stack draw of a routed shape admits (`selection_margins.margin`),
relative to the scale of what its routers select: ten times the largest distance float32 rounding moved
their inputs from their float64 values over 48 draws of both parameter sets, 4.9e-6 of the scale. A shape
that selects otherwise, Gemma 3n's gaussian top-k, admits `selection_margins.MARGIN`: a unit every run
keeps just above its cutoff holds an activation, its gate less the cutoff, that is mostly float32's
rounding of either, so a draw near that tie measures which run rounded it worse."""
SCAN_CONDITIONING = {"gemma3n": 32}
"""Each shape's weighed check's declared seeds (`assert_as_exact`'s `conditioning`, sized by
`seeds_for(..., conditioning=True)` on armada): Gemma 3n's, whose gaussian top-k keeps a unit active on one
token just above its cutoff on some admitted draws, so a block's down projection gradient row moves whole
with each ULP of rounding upstream of it (row 9780): such a row, a scalar multiple of its truth, is deferred
to the weighed check (`dew.parity`'s collinear deferral), judged per site."""

SCAN_SEEDS = {"gemma4": 64, "gemma3n": 128, "deepseek": 8, "deepseek_widths": 8}
"""Each shape's declared seeds for check 1 (`assert_as_exact`), sized by `seeds_for` paired with the scanned
stack, whose arms share every upstream rounding (the same weights, rows and arithmetic, the DeepSeek
shapes' bit for bit on a CPU), the most any platform gives: Gemma 3n's 128 on an A100 over its draws past
the selection margin (8 on armada); the others' on armada, whose errors are heavy-tailed across draws: the
four largest of 1024 draws hold up to 40% of a Gemma 4 leaf's pooled error, of 64 up to 43% of a DeepSeek
one's, which the plain loop against itself resolves within no 512 draws."""
def same_metrics(left: dict, right: dict, relative: float = 1e-5) -> bool:
    """Every metric within `relative` of the other run's; perplexity is exp
    of the cross entropy, so an absolute bound would say nothing about it."""
    return left.keys() == right.keys() and all(
        abs(left[name] - right[name]) <= relative * max(1.0, abs(left[name])) for name in left)


def scanned_pair(build):
    """`build`'s decoder, which a plain loop runs unrolled (`unrolled`) and which scans its stack by
    default, its variables and the ids it was initialized over: its initializer one program, where run op
    by op Gemma 3n's compiled 448 programs, 16 s of a cold test (row 7860)."""
    model = build()
    ids = jax.random.randint(jax.random.key(1), (2, 12), 0, VOCAB)
    variables = nn.unbox(jax.jit(model.init)(jax.random.key(0), ids))
    return model, model, variables, ids


class ScanCase:
    """A shape's scanned stack and plain loop over its declared draws (`draw`): their measured runs
    (`arms`) and their float64 truth, the plain loop's own in float64 on the CPU backend (every lane
    keeps one beside its accelerator, and a TPU has no float64). A shape that selects discretely (a
    mixture's routing, Gemma 3n's gaussian top-k) draws rows whose selections clear their margin
    (`SCAN_MARGIN`), so every run selects alike. `scanned` overrides the scanned stack's fields, a
    fault's way in."""

    def __init__(self, shape: str, **scanned):
        self.shape = shape
        self.build = functools.partial(SHAPES[shape], **SCAN_WIDTHS.get(shape, {}))
        self.plain, _, self.variables, _ = scanned_pair(self.build)
        self.scanned = self.build(**scanned)
        self.training = gemma3n_training_variables(self.variables) if shape == "gemma3n" else self.variables
        self.config = SHAPE_CONFIGS[shape](**SCAN_WIDTHS.get(shape, {}))
        rows = SCAN_ROWS.get(shape, BATCH)

        def drawn(key):
            """`rows` rows of SEQ_LEN token ids and the scalar loss's cotangent, one."""
            ids = np.random.default_rng([0x5CA7, key]).integers(0, VOCAB, (rows, SEQ_LEN)).astype(np.int32)
            return ids, np.float32(1.0)

        self.runs = {"scanned": self.measured(self.scanned, self.variables, self.training),
                     "plain": unrolled(self.measured(self.plain, self.variables, self.training))}
        self.scales: dict = {}
        self.drawn = drawn
        if selection_margins.selects(self.config):
            selected = unrolled(selection_margins.capture(self.plain))
            least = SCAN_MARGIN if selection_margins.routes(self.config) else selection_margins.MARGIN

            def clears(inputs):
                """Whether the draw's selections, in the forward of both parameter sets the arms read
                (the logits' and the loss's), clear the shape's margin."""
                ids = jnp.asarray(inputs[0])
                return all(selection_margins.margin(self.config, selected(tree, ids), shape) > least
                           for tree in (self.variables, self.training))

            self.draw = selection_margins.clearing(drawn, clears)
        else:
            self.draw = drawn
        self.cleared: dict = {}

    def site_draw(self):
        """`draw` for one site of those judged apart (`scans_as_the_loop`): each seed's draw found once for
        every site that asks it (its selections' forwards and margins were a third of a conditioned map
        task's time, drawn again a site, row 9780), and drawn again where this site asks a seed it asked
        already, as check 1's repeat of a draw to see it repeat asks (`_of_its_seed`, ledger 2641)."""
        seen: set = set()

        def draw(seed):
            if seed in seen or seed not in self.cleared:
                self.cleared[seed] = self.draw(seed)
            seen.add(seed)
            return self.cleared[seed]
        return draw

    def computed(self, model, forward, trained):
        """The logits under `forward`, and the loss with its gradients under `trained` and the draw's
        cotangent (as `with_gradients` gives them): the program both arms run (`measured`) and the plain
        loop's rounding scale traces (`weighed`)."""
        def run(ids, cotangent):
            def loss(params):
                logits = model.apply({**trained, "params": params}, ids)
                if self.shape == "gemma3n":
                    return next_token_cross_entropy(logits, ids)
                return jnp.mean(logits ** 2)
            value, pull = jax.vjp(loss, trained["params"])
            gradients, = pull(cotangent)
            return {"logits": model.apply(forward, ids), "loss": value, "gradients": gradients}
        return run

    def measured(self, model, forward, trained):
        """`computed`'s program compiled as both arms of a check between Dew's paths are (`without_ynn`)."""
        return without_ynn(self.computed(model, forward, trained))

    def sites(self) -> tuple[str, ...]:
        """The sites a draw's outputs are judged at apart (`site_of`): the logits and the loss, and each
        top-level parameter's gradients, a block's (`layers_i`) or the embedding's."""
        shapes = jax.eval_shape(self.computed(self.plain, self.variables, self.training), *self.drawn(0))
        return ("logits and loss", *sorted(shapes["gradients"]))

    def weighed(self, site: str):
        """The plain loop's rounding scale of `site`'s outputs at a draw (`rounding_bound.rounding_scale`),
        which its weighed check reads (`assert_as_exact`'s `conditioning_scale`): its part (`site_of`) of
        the scale of every output at that draw (`_scaled`), each element's scale the roundings upstream of
        it alone, so a site's part is its own."""
        return lambda inputs, seed: site_of(self._scaled(inputs, seed), site)

    def _scaled(self, inputs, seed: int):
        """The plain loop's rounding scale of every output at a draw, its own program replayed unrewritten
        (span-walked, `float64_terms.SPAN_STEPS`), walked once a draw for every site that asks it (row 9780,
        the accuracy gate's ruling: a walk a site, twenty a draw, ran a conditioned map task past its
        deadline; one a draw takes 128 s to compile and 1.3 s a draw after, 3.3 GiB at its peak), summed as
        the check's conditioning holds its arms (`summed_as_run`)."""
        key = (seed, *(np.asarray(value).tobytes() for value in jax.tree.leaves(inputs)))
        if key not in self.scales:
            if "written" not in self.runs:
                run = self.computed(self.plain, self.variables, self.training)
                self.runs["written"] = unrewritten(lambda ids, cotangent: run(ids, cotangent))
            self.scales[key] = unrolled(rounding_scale)(self.runs["written"], *inputs, seed=seed)[1]
        return self.scales[key]

    def arms(self):
        """The scanned stack's measured run and the plain loop's, and the plain loop's float64 truth."""
        @as_given
        def truth(ids, cotangent):
            with jax.enable_x64(new_val=True), jax.default_device(jax.devices("cpu")[0]):
                if "truth" not in self.runs:
                    self.runs["truth"] = unrolled(self.measured(
                        self.build(dtype=jnp.float64), widened(self.variables), widened(self.training)))
                return jax.device_get(self.runs["truth"](*widened((ids, cotangent))))

        def arm(name):
            # Each arm runs its program, compiled as two Dew arms are (`measured`), and fetches its outputs.
            return as_given(lambda ids, cotangent: jax.device_get(self.runs[name](ids, cotangent)))
        return arm("scanned"), arm("plain"), truth


def site_of(outputs, site: str):
    """`site`'s part of a draw's outputs (`ScanCase.sites`): the logits and the loss, or one top-level
    parameter's gradients."""
    if site == "logits and loss":
        return {"logits": outputs["logits"], "loss": outputs["loss"]}
    return outputs["gradients"][site]


def _held(arm):
    """`arm`, a host arm run on a draw's concrete inputs, run once a draw across the sites judged apart,
    each over every draw before the next site, which read one run of it a draw (`site_of`), every draw's
    kept (a task's draws of the tiny stack's outputs): a site's run (`at_site()`) that asks a draw it asked
    already runs the arm again, as a check that repeats a draw to see it repeat asks (`_of_its_inputs`)."""
    runs: dict = {}

    def at_site():
        seen: set = set()

        def run(ids, cotangent):
            key = (np.asarray(ids).tobytes(), float(cotangent))
            if key in seen or key not in runs:
                runs[key] = arm(ids, cotangent)
            seen.add(key)
            return runs[key]
        return run
    return at_site


def scans_as_the_loop(shape: str) -> None:
    """The scanned stack's logits, loss and gradients on a stack deep enough to scan are as near a float64
    run as the plain loop's, over the shape's declared draws of token rows (check 1, `assert_as_exact`):
    scanning reorders the loop's fp32 sums where an accelerator fuses a scanned layer apart from its
    neighbours, and is otherwise the same computation. A shape that selects discretely draws rows whose
    selections clear its margin (`SCAN_MARGIN`), the precondition on which check 1 compares one
    computation. A shape with a weighed check (`SCAN_CONDITIONING`) is judged a site at a time
    (`ScanCase.sites`): its logits and loss, and each block's gradients, each sizing and deciding apart,
    weighed by the plain loop's own rounding of that site alone (`ScanCase.weighed`) where it stays
    undecided."""
    case = ScanCase(shape)
    scanned, plain, truth = case.arms()
    conditioning = SCAN_CONDITIONING.get(shape)
    if conditioning is None:
        assert_as_exact(scanned, plain, case.draw, f"{shape} scanned stack", seeds=SCAN_SEEDS[shape],
                        truth_fn=truth)
        return
    held = [_held(arm) for arm in (scanned, plain, truth)]
    for site in case.sites():
        scanned_site, plain_site, truth_site = (
            as_given(lambda ids, cotangent, run=run, site=site: site_of(run(ids, cotangent), site))
            for run in (at_site() for at_site in held))
        assert_as_exact(scanned_site, plain_site, case.site_draw(), f"{shape} scanned stack, {site}",
                        seeds=SCAN_SEEDS[shape], truth_fn=truth_site, conditioning=conditioning,
                        conditioning_scale=case.weighed(site))


@attending("reference")
@pytest.mark.parametrize("shape", sorted(set(SHAPES) - {"gemma3n"}))
def test_runs_of_like_layers_scan_and_the_rest_unroll(shape):
    """`scans_as_the_loop` over each shape but Gemma 3n's, which CI's map tasks draw
    (`test_gemma3ns_runs_of_like_layers_scan_as_its_loop`)."""
    scans_as_the_loop(shape)


@attending("reference")
@pytest.mark.check1_shards(seeds=128, per_task=24, conditioning=32, conditioning_per_task=1)
def test_gemma3ns_runs_of_like_layers_scan_as_its_loop():
    """`scans_as_the_loop` over Gemma 3n's shape, its 128 seeds and their redraws drawn by CI's map tasks
    (`check1_shards`), 24 a task: tasks of 32 took 79 to 115 s on armada's 25/17 workers (f1c0868b8),
    each seed's rows redrawn until their selections clear the margin; its 32 weighed draws 1 a task (8 a
    task took 657 s in train 1180's CI, past its 633 s bound, row 11794; 4 a task took 651 to 724 s in
    train 1189's and later CIs, past their 652 s bound, row 11903; 2 a task took 321 to 601 s in train
    1261's, past its 615 s bound with its judge, row 12744)."""
    scans_as_the_loop("gemma3n")


@attending("reference")
def test_a_scanned_gate_at_another_sparsity_fails_check_1():
    """A Gemma 3n scanned stack whose sparse layers cut at 0.951 in place of 0.95 moves each cutoff about
    0.0035 of its row's deviation, far past the draws' margin: on the rows that clear it, it keeps other
    units than the plain loop and float64 do, and check 1 fails it over the fewest seeds it judges, a
    fault this large failing as surely there as over the site's declared ones."""
    case = ScanCase("gemma3n", activation_sparsity_pattern=(0.951,) * 5 + (0.0,) * 5)
    scanned, plain, truth = case.arms()
    with pytest.raises(AssertionError) as raised:
        assert_as_exact(scanned, plain, case.draw, "gemma3n scanned stack at 0.951",
                        seeds=FEWEST_SEEDS, truth_fn=truth)
    assert raised.type is GateFailure


def gemma3n_training_variables(variables):
    """Reference initializer scale, with the per-layer input branch active.

    LeCun kernels have variance 1/fan_in; Gemma 3n's reference config uses
    initializer_range=0.02. Only this gradient case rescales them. Init
    identity and fixture/initialized logits still use their original weights.
    """
    def rescale(path, value):
        if path[-1].key == "kernel":
            return value * np.float32(np.sqrt(value.shape[0]) * 0.02)
        if path[-1].key == "correct_output_scale":
            return jnp.ones_like(value)
        return value
    return jax.tree_util.tree_map_with_path(rescale, variables)


def next_token_loss(model, variables, ids):
    return next_token_cross_entropy(model.apply(variables, ids), ids)


def next_token_cross_entropy(logits, ids):
    """The mean cross entropy of each row's next token under `logits` of the row."""
    return -jnp.take_along_axis(jax.nn.log_softmax(logits[:, :-1]), ids[:, 1:, None], axis=-1).mean()


@attending("reference")
@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_a_scanned_init_is_the_plain_init(shape):
    """`init` draws the same way whether the stack runs scanned or unrolled (`unrolled`), so the tree
    holds the same leaves with the same values, each drawn in one program, and the scanned model reads a
    checkpoint of the plain one leaf for leaf (ledger 3178)."""
    model = SHAPES[shape]()
    ids = jnp.ones((1, 4), jnp.int32)
    drawn = jax.jit(lambda key: nn.unbox(model.init(key, ids)))
    first, second = unrolled(drawn)(jax.random.key(0)), drawn(jax.random.key(0))

    assert paths(first) == paths(second)
    assert all(jax.tree.leaves(jax.tree.map(
        lambda a, b: bool(jnp.array_equal(a, b)), first, second)))


@attending("reference")
@pytest.mark.usefixtures("scanned_stacks")
def test_a_scanned_moe_stack_sows_and_balances_like_the_plain_loop():
    """The routers sow through the scanned view, so the balance loss and the
    aux-loss-free bias move as they do under the plain loop. Observed loss
    difference on CPU 0.0, bias difference 0.0."""
    plain, scanned, variables, _ = scanned_pair(SHAPES["deepseek"])
    batch = {"text": jax.random.randint(jax.random.key(2), (BATCH, 12), 0, VOCAB)}
    step = Step(step=jnp.zeros((), jnp.int32), key=jax.random.key(3), ema=None)

    def outcome(model):
        objective = LMObjective(model, 11, balance=ExpertBalance(balance_rate=0.01, aux_loss_alpha=0.1))
        loss, aux = objective.scalar_loss(variables, batch, step)
        assert aux.effects is not None
        return (float(loss), {name: float(value) for name, value in aux.metrics.items()},
                objective.apply_effects(variables, aux.effects)["moe"])

    outcomes = [unrolled(outcome)(plain), outcome(scanned)]
    (loss, metrics, moe), (scanned_loss, scanned_metrics, scanned_moe) = outcomes

    assert abs(loss - scanned_loss) < 1e-5, (loss, scanned_loss)
    assert same_metrics(metrics, scanned_metrics), (metrics, scanned_metrics)
    assert paths(moe) == paths(scanned_moe)
    assert max(jax.tree.leaves(jax.tree.map(
        lambda a, b: float(jnp.max(jnp.abs(a - b))), moe, scanned_moe))) < 1e-6


TINY = {"vocab_size": VOCAB, "emb_features": 32, "num_layers": 4, "num_heads": 4,
            "num_kv_heads": 2, "mlp_features": 64, "max_seq_len": SEQ_LEN}


def tiny(**overrides):
    return models.build("causal_transformer", **{**TINY, **overrides})


def decoder_axes(layers):
    """The declared kernels of an unpacked attention and gated feed-forward decoder."""
    attention = ("q_proj", "k_proj", "v_proj", "o_proj")
    feedforward = ("gate_proj", "up_proj", "down_proj")
    return {("params", f"layers_{index}", module, name, "kernel"): table[name]
            for index in range(layers)
            for module, names, table in (("self_attn", attention, ATTENTION_AXES),
                                        ("mlp", feedforward, MLP_AXES))
            for name in names}


@pytest.mark.parametrize("stack_scan", ["plain", "scanned"], indirect=True)
@pytest.mark.parametrize("bank_layers", (None, 1))
def test_a_decoder_init_keeps_every_layers_declared_kernel_axes(stack_scan, bank_layers):
    """A layer's stored box names its own dimensions, whichever loop draws the layers; and the stack runs as
    the test's choice says (`stack_scan`): its two like layers one scan where scanned in one bank, no scan
    at all where plain."""
    model = tiny(num_layers=2, bank_layers=bank_layers)
    ids = jnp.ones((1, 4), jnp.int32)
    variables = jax.eval_shape(model.init, jax.random.key(0), ids)
    graph = jax.make_jaxpr(lambda tree: model.apply(tree, ids))(nn.unbox(variables))
    scans = any(equation.primitive.name == "scan" for equation in equations(graph))
    if stack_scan == "plain" or bank_layers is None:
        assert scans == (stack_scan == "scanned"), (stack_scan, bank_layers)
    expected = decoder_axes(2)
    actual = boxed_axes(variables)
    assert {path: actual[path] for path in expected if path in actual} == expected
    for path, names in expected.items():
        leaf = variables
        for key in path:
            leaf = leaf[key]
        assert isinstance(leaf, nn.LogicallyPartitioned)
        assert leaf.names == names
        assert len(leaf.names) == leaf.value.ndim


@pytest.mark.parametrize("period", (1, 2))
def test_a_banked_decoder_keeps_axes_when_its_layers_are_stacked_and_restored(period):
    """A bank or a period stores one extra unnamed axis and restores each layer's own axes."""
    model = tiny(bank_layers=1)
    ids = jnp.ones((1, 4), jnp.int32)
    variables = model.init(jax.random.key(0), ids)
    view = StackView(((0, 4),), periods=(period,))
    bank = view.stack(variables)
    expected = {("params", "layers_0_3", *(path[1:2] if period > 1 else ()), *path[2:]): (None, *names)
                for path, names in decoder_axes(period).items()}
    axes = boxed_axes(bank)
    assert {path: axes[path] for path in expected if path in axes} == expected
    assert boxed_axes(view.unstack(bank)) == boxed_axes(variables)
    assert boxed_axes(StackView(((0, 4),), banked=("params",)).stack(bank)) == axes


PERIODIC_SEEDS = 8
"""The periodic decode's check-1 seeds, sized by `seeds_for` on armada."""


def hybrid(periods: int, **overrides):
    """A stack of `periods` repeats of three windowed layers and one full one, Qwen3.5's pattern."""
    return tiny(num_layers=4 * periods, max_seq_len=16,
                layer_types=(("sliding_attention",) * 3 + ("full_attention",)) * periods,
                kinds={"sliding_attention": {"window": 4}}, **overrides)


def decoded(model, variables, ids):
    """Single-token steps through the cache (`stepped_decode`): the steps' logits, and the cache's paths."""
    steps, cache = stepped_decode(model, variables, ids)
    return steps, paths(cache)


def drawn_ids(stream: int, length: int):
    """A check-1 draw of two rows of `length` token ids from `stream`, a seed's own."""
    def draw(seed):
        return (np.random.default_rng([stream, seed]).integers(0, VOCAB, (2, length)).astype(np.int32),)
    return draw


@attending("reference")
@pytest.mark.usefixtures("scanned_stacks")
def test_a_decode_step_scans_a_periodic_stack_as_one_body_and_decodes_as_the_loop():
    """A decode step over resident weights scans a stack whose layers repeat one
    period as one body of the period's layers (`scan_groups(periodic=True)`): the step is one scan
    over the period's repeats, its body the same for two periods as for six, its cache held as its scan
    reads it, a layer at a time the plain loop's (row 14219), and its steps decode as exactly as the plain
    loop's, both from the loop's own float64 steps (check 1)."""
    ids = jax.random.randint(jax.random.key(1), (2, 10), 0, VOCAB)

    def program(model, variables):
        """The step's one scan: its length and its body's operations."""
        cache = nn.unbox(model.init(jax.random.key(0), ids[:, :1], decode=True))["cache"]
        graph = jax.make_jaxpr(lambda variables, cache: model.apply(
            {**variables, "cache": cache}, ids[:, :1], decode=True, mutable=["cache"]))(variables, cache)
        (scan,) = (equation for equation in graph.jaxpr.eqns if equation.primitive.name == "scan")
        body = sorted(str(equation.primitive) for equation in equations(scan.params["jaxpr"]))
        return scan.params["length"], body

    short, deep = hybrid(2), hybrid(6)
    (two, shallow), (six, body) = (program(model, nn.unbox(model.init(jax.random.key(0), ids)))
                                   for model in (short, deep))
    assert (two, six) == (2, 6) and shallow == body
    plain = hybrid(6)
    variables = nn.unbox(plain.init(jax.random.key(0), ids))
    (site,) = deep.stage_sites(variables, 1)
    held = stepped_decode(deep, variables, ids)[1]
    assert paths(site.view.layer_form(dict(held), array_rows)) == unrolled(decoded)(plain, variables, ids)[1]

    draw = drawn_ids(0x9E, 10)

    # The loop's float64 twin over its variables widened once, a program the gate compiles for every draw: a
    # truth that fetched its steps to the host ran eagerly, decoding each draw's ten steps op by op.
    with jax.enable_x64(new_val=True):
        twin, wide = hybrid(6, dtype=jnp.float64), float64_held(variables)

    @unrolled
    def truth(ids):
        return decoded(twin, wide, ids)[0]

    def steps(model):
        return lambda ids: decoded(model, variables, ids)[0]

    assert_as_exact(steps(deep), unrolled(steps(plain)), draw, "periodic decode steps", seeds=PERIODIC_SEEDS,
                    truth_fn=truth)


ONE_STAGE_SEEDS = 8
"""Check 1's declared seeds for a one-stage state's stack read in place against the per-layer store."""


@attending("reference")
@pytest.mark.usefixtures("scanned_stacks")
def test_a_one_stage_state_holds_a_scanned_stack_as_its_scan_reads_it():
    """On one stage a scanned decoder's stage-local state (`stage_sites` at one stage, `StackView.
    stage_form`) holds each run as the scan reads it, a periodic run stacked by position of its period,
    under the one stage's index: the stack reads it in place, its logits and its parameters' gradient,
    which comes back in the same form, on par with the per-layer store's (check 1), and its program holds
    fewer temporaries than the per-layer store's, which restacks the run every step (row 4098). Its
    layers come back as they were stored (`layer_form`, `stored_layers`)."""
    model = hybrid(3)
    ids = jax.random.randint(jax.random.key(1), (2, 10), 0, VOCAB)
    params = nn.unbox(model.init(jax.random.key(0), ids))["params"]
    (site,) = model.stage_sites({"params": params}, 1)
    assert (site.view.groups, site.view.periods) == (((0, 12),), (4,))
    staged = site.view.stage_form("params", dict(params), stacked_rows)
    assert set(staged) == {"embed_tokens", "norm", "stages"}
    assert set(staged["stages"]["layers_0_11"]) == {f"layers_{position}" for position in range(4)}

    def same(left, right):
        assert jax.tree.structure(left) == jax.tree.structure(right)
        for one, other in zip(jax.tree.leaves(left), jax.tree.leaves(right), strict=True):
            np.testing.assert_array_equal(np.asarray(one), np.asarray(other))

    same(site.view.layer_form(staged, array_rows), params)
    same(stored_layers(model, {"params": staged})["params"], params)
    gradient = jax.jit(jax.grad(lambda params: jnp.mean(model.apply({"params": params}, ids) ** 2)))

    def read(model, held, *, stage: bool):
        def run(ids):
            logits, back = jax.vjp(lambda params: model.apply({"params": params}, ids), held)
            grads = back(jnp.ones_like(logits) / logits.size)[0]
            return logits, site.view.layer_form(grads, array_rows) if stage else grads
        return jax.jit(run)

    def draw(seed):
        return (jax.random.randint(jax.random.key(seed), ids.shape, 0, VOCAB),)

    # Two programs, the stage form read in place and the per-layer store restacked: on par (check 1).
    wide = model.clone(dtype=jnp.float64)
    assert_as_exact(read(model, staged, stage=True), read(model, params, stage=False), draw,
                    "a one-stage state's stack", seeds=ONE_STAGE_SEEDS,
                    truth_fn=read(wide, float64_held(params), stage=False))
    staged_temporaries, layered_temporaries = (
        gradient.lower(tree).compile().memory_analysis().temp_size_in_bytes for tree in (staged, params))
    assert staged_temporaries < layered_temporaries, (staged_temporaries, layered_temporaries)


@attending("reference")
def test_a_stacks_layer_states_are_kept_by_the_one_layer_name_parser():
    """The capture that keeps every layer's output takes a module for a layer as the stack's one parser
    of its names does (`layer_names.group_layers`): a layer and a scanned run, and not a name that only
    starts as one does (row 4138: a prefix's reading kept `layers_auxiliary`)."""
    model = hybrid(1)
    for name, kept in (("layers_3", True), ("layers_3_7", True), ("layers_auxiliary", False),
                       ("layers_", False), (None, False)):
        assert model.capture_layers(SimpleNamespace(name=name), "__call__") is kept, name


BANKED_EXPERT_SEEDS = 8
"""The banked MoE decode's check-1 seeds, sized by `seeds_for` on armada."""


@pytest.mark.usefixtures("scanned_stacks")
def test_a_banked_moe_decode_pairs_each_layers_gate_and_up_at_the_layer():
    """A scanned MoE stack decoding over a bank (`HeldBanks.place`) projects each layer's gate and up as one
    paired product of the whole stacks at the layer's offset (`moe.paired_projections`): its experts'
    dispatch hands each kernel on as a tracer of its own (`derivatives.span`), which pairing by the layer's
    identity read as two layers and ran apart (row 12306's review)."""
    from dew.nn.kernels import grouped_matmul

    ids = jax.random.randint(jax.random.key(2), (2, 8), 0, VOCAB)
    routed = {"experts": 4, "top_k": 2, "expert_features": 16, "layers": tuple(range(4))}
    scanned = tiny(num_layers=4, max_seq_len=16, mixture=routed)
    banked = HeldBanks(tiny(num_layers=4, max_seq_len=16, mixture=routed).init(jax.random.key(0), ids)).place(
        scanned)
    stacks = {tuple(leaf.shape) for leaf in jax.tree.leaves(experts_apart(banked)[BANKED_EXPERTS])}
    whole = {(layers * experts, *matrix) for layers, experts, *matrix in stacks}
    cache = scanned.init(jax.random.key(0), ids[:, :1], decode=True)["cache"]
    with grouped_matmul.weighed() as calls:
        jax.make_jaxpr(lambda variables, cache: scanned.apply(
            {**variables, "cache": cache}, ids[:, :1], decode=True, mutable=["cache"]))(banked, cache)
    bound = [next(iter(call.bound.values()))[1].arguments for call, _ in calls]
    assert any(arguments["paired"] is not None and tuple(arguments["kernel"].shape) in whole
               and tuple(arguments["paired"].shape) in whole and arguments["first"] is not None
               for arguments in bound), [(tuple(arguments["kernel"].shape), arguments["paired"] is not None)
                                         for arguments in bound]


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.parametrize("held", ["resident", "banked"])
def test_a_moe_decode_reads_each_layers_experts_in_place_and_decodes_as_the_loop(held):
    """A scanned MoE stack decoding over its own variables, in device memory as a model holds them (resident),
    or over a bank in device memory (`HeldBanks.place`, every run's leaves one array), hands each layer the
    run's expert kernels whole and the layer's index, which the grouped matmul reads in place
    (`dew.nn.moe.Layered`): the step's loop takes every expert stack as a constant, whole, slicing none of
    them, and the grouped calls of its experts' projections take the whole stack, its layers' experts one
    axis, and the layer's offset into it (`grouped_matmul.weighed`: the launch boundary, past which a launch
    reads the layer where it lies; row 1346: sliced, each layer's experts were copied out every step, 45% of a
    Qwen3-30B-A3B decode step on an H100). A bank's every other leaf is read in the iteration that reads it,
    none staged a layer ahead in the loop's carry, which a bank in host memory alone needs, and a call keeping
    every collection open writes none of its kernels back. Its steps decode as exactly as the plain loop's,
    both from the loop's own float64 steps (check 1)."""
    from dew.nn.kernels import grouped_matmul

    ids = jax.random.randint(jax.random.key(2), (2, 8), 0, VOCAB)
    routed = {"experts": 4, "top_k": 2, "expert_features": 16, "layers": tuple(range(4))}
    scanned = tiny(num_layers=4, max_seq_len=16, mixture=routed)
    plain = tiny(num_layers=4, max_seq_len=16, mixture=routed)
    variables = plain.init(jax.random.key(0), ids)
    store = variables if held == "resident" else HeldBanks(variables).place(scanned)
    # The model holds each layer under its own name, a bank its run's layers stacked: the run's scan reads
    # its four layers' kernels stacked either way.
    stacks = {(4, *leaf.shape) if held == "resident" else tuple(leaf.shape)
              for leaf in jax.tree.leaves(experts_apart(store)[BANKED_EXPERTS])}
    assert stacks and all(len(stack) == 4 for stack in stacks)

    cache = scanned.init(jax.random.key(0), ids[:, :1], decode=True)["cache"]
    with grouped_matmul.weighed() as calls:
        graph = jax.make_jaxpr(lambda variables, cache: scanned.apply(
            {**variables, "cache": cache}, ids[:, :1], decode=True, mutable=["cache"]))(store, cache)
    loops = [equation for equation in equations(graph) if equation.primitive.name == "scan"]
    handed = [{tuple(operand.aval.shape) for operand in scan.params["ft_in"].update(scan.invars).unpack()[0]}
              for scan in loops]
    slices = {tuple(equation.invars[0].aval.shape) for scan in loops
              for equation in equations(scan.params["jaxpr"])
              if equation.primitive.name in ("dynamic_slice", "slice", "gather")}
    assert any(stacks <= whole for whole in handed) and not stacks & slices
    # The calls the experts' projections make take the whole stack, its layers' experts one axis, at the
    # layer's offset: a launch reads the layer there in place. (A target's portable product, XLA's on this
    # CPU, slices the layer from the stack past that boundary and weighs its call again, the layer's.)
    bound = [next(iter(call.bound.values()))[1].arguments for call, _ in calls]
    whole = {(layers * experts, *matrix) for layers, experts, *matrix in stacks}
    experts = [arguments for arguments in bound if tuple(arguments["kernel"].shape) in whole]
    assert experts and all(arguments["first"] is not None for arguments in experts), bound
    if held == "banked":
        # A call that keeps every collection open hands back none of the expert kernels it read in place.
        assert BANKED_EXPERTS not in scanned.apply(store, ids[:, :4], mutable=True)[1]
        carried = {tuple(operand.aval.shape) for scan in loops
                   for operand in scan.params["ft_in"].update(scan.invars).unpack()[1]}
        layer = {tuple(leaf.shape[1:]) for leaf in jax.tree.leaves(store["params"]["layers_0_3"])}
        assert not layer & carried, layer & carried

    draw = drawn_ids(0x1346 if held == "resident" else 0x1342, 8)
    # The plain loop's float64 twin over its variables widened once, which the gate compiles for every draw.
    with jax.enable_x64(new_val=True):
        wide, wide_variables = (tiny(num_layers=4, max_seq_len=16, mixture=routed, dtype=jnp.float64),
                                float64_held(variables))

    @unrolled
    def truth(ids):
        return decoded(wide, wide_variables, ids)[0]

    def steps(model, store):
        return lambda ids: decoded(model, store, ids)[0]

    assert_as_exact(steps(scanned, store), unrolled(steps(plain, variables)), draw,
                    f"{held} MoE decode steps", seeds=BANKED_EXPERT_SEEDS, truth_fn=truth)


BANKED_DECODE_SEEDS = 8
"""The banked decode's check-1 seeds, sized by `seeds_for` on armada."""


@pytest.mark.usefixtures("scanned_stacks")
def test_a_banked_decode_keeps_its_cache_banked_and_reads_its_layers_as_the_per_layer_cache():
    """A scanned MoE stack decoding over a banked store (`HeldBanks.place`) allocates its decode cache as
    the store holds the run's weights, the run's layers one array under the run's name, and every later
    call reads and writes that bank where it lies, each layer's keys and values at the call's own slots,
    rather than stacking the layers' caches into a bank and cutting them apart again each call. A prefill
    and single-token steps over it decode as the same stack's calls over the plain loop's per-layer cache,
    which the stack stacks and unstacks each call: their logits and each layer's cached keys and values,
    both from the plain loop's own float64 decode (check 1), two compiled programs being two orders of
    sums; and each layer of the bank holds the per-layer cache's slots and cursor, exactly."""
    routed = {"experts": 4, "top_k": 2, "expert_features": 16, "layers": tuple(range(4))}
    scanned = tiny(num_layers=4, max_seq_len=16, mixture=routed)
    plain = tiny(num_layers=4, max_seq_len=16, mixture=routed)
    # Each init and the allocating call one compiled program, where op by op they took most of the test's
    # 149 s (row 7456).
    variables = jax.jit(plain.init)(jax.random.key(0), jnp.zeros((2, 10), jnp.int32))
    banked = HeldBanks(variables).place(scanned)
    first = jnp.zeros((2, 1), jnp.int32)
    allocate = jax.jit(lambda store, ids: scanned.apply(store, ids, decode=True, mutable=["cache"])[1])
    allocated = allocate(banked, first)["cache"]
    assert "layers_0_3" in allocated and not any(f"layers_{index}" in allocated for index in range(4))

    def decoded(model, store, cache):
        """A prefill of five tokens, then a token a call: every call's logits, and each layer's cache they
        leave, a bank's by its rows, by the layer's leaf."""
        @jax.jit
        def run(ids):
            prefilled, state = model.apply({**store, "cache": cache}, ids[:, :5], decode=True,
                                           mutable=["cache"])
            steps, left = steps_from(model, store, state["cache"], ids[:, 5:])
            layers = ([jax.tree.map(lambda bank, index=index: bank[index], left["layers_0_3"])
                       for index in range(4)] if "layers_0_3" in left
                      else [left[f"layers_{index}"] for index in range(4)])
            held = {f"layers_{index}.{path}": leaf for index, layer in enumerate(layers)
                    for path, leaf in flat_tree(layer).items()}
            return {"logits": jnp.concatenate([prefilled, steps], axis=1), **held}
        return run

    def floating(run):
        """`run`'s floating outputs, which check 1 judges."""
        return lambda ids: {name: value for name, value in run(ids).items()
                            if jnp.issubdtype(value.dtype, jnp.floating)}

    per_layer = jax.jit(functools.partial(scanned.init, decode=True))(jax.random.key(0), first)["cache"]
    bank, layers = decoded(scanned, banked, allocated), decoded(scanned, banked, per_layer)
    def integral(run):
        """`run`'s slots and cursors, which both arms hold exactly."""
        return {name: np.asarray(value) for name, value in run(drawn_ids(0x4550, 10)(0)[0]).items()
                if not jnp.issubdtype(value.dtype, jnp.floating)}

    exact, held = integral(layers), integral(bank)
    assert exact and held.keys() == exact.keys(), (sorted(held), sorted(exact))
    for name, value in exact.items():
        np.testing.assert_array_equal(held[name], value, err_msg=name)

    # The plain loop's float64 twin, its variables and cache widened once, its decode one program the gate
    # compiles for every draw.
    with jax.enable_x64(new_val=True):
        wide = tiny(num_layers=4, max_seq_len=16, mixture=routed, dtype=jnp.float64)
        cache = jax.jit(functools.partial(wide.init, decode=True))(jax.random.key(0), first)["cache"]
        truth = floating(decoded(wide, float64_held(variables), float64_held(cache)))

    assert_as_exact(floating(bank), floating(layers), drawn_ids(0x4550, 10), "banked decode",
                    seeds=BANKED_DECODE_SEEDS, truth_fn=truth)


SOURCE_SCAN_SEEDS = 8
"""A loaded source's scanned decode's check-1 seeds, sized by `seeds_for` on armada."""


@attending("reference")
@pytest.mark.usefixtures("scanned_stacks")
def test_a_loaded_source_scans_its_periodic_stack_where_its_load_asks(tmp_path):
    """A loaded source scans its periodic stack in its decode step by itself (ledger 642, row 4074):
    qwen35-tiny's period of three delta nets and an attention layer, twice in its transformers checkpoint,
    decodes as one scan of the period's two repeats, its steps as exactly as the same load's unrolled
    (`unrolled`), both from its own float64 steps (check 1)."""
    import torch
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    config = json.loads((FIXTURES / "qwen35-tiny" / "config.json").read_text())
    config.update(num_hidden_layers=8, layer_types=config["layer_types"] * 2)
    torch.manual_seed(0)
    Qwen3_5ForCausalLM(Qwen3_5TextConfig(**config)).to(torch.float32).save_pretrained(tmp_path)
    plain = scanned = Pretrained.load(tmp_path, dtype="float32")
    ids = np.zeros((2, 1), np.int32)
    cache = nn.unbox(scanned.model.init(jax.random.key(0), ids, decode=True))["cache"]
    graph = jax.make_jaxpr(lambda variables, cache: scanned.model.apply(
        {**variables, "cache": cache}, ids, decode=True, mutable=["cache"]))(scanned.variables, cache)
    assert [equation.params["length"] for equation in graph.jaxpr.eqns
            if equation.primitive.name == "scan"] == [2]

    draw = interop_support.token_draw(0x642, config["vocab_size"], (2, 10))

    with jax.enable_x64(new_val=True):
        twin, wide = plain.model.clone(dtype=jnp.float64), float64_held(plain.variables)

    @unrolled
    def truth(ids):
        return decoded(twin, wide, ids)[0]

    def steps(source):
        return lambda ids: decoded(source.model, source.variables, ids)[0]

    assert_as_exact(steps(scanned), unrolled(steps(plain)), draw, "a loaded source's scanned decode",
                    seeds=SOURCE_SCAN_SEEDS, truth_fn=truth)


def bf16(**overrides):
    return models.build("causal_transformer", {**TINY, **overrides}, dtype="bfloat16")


@attending("xla")
@pytest.mark.usefixtures("scanned_stacks")
def test_a_scanned_stack_under_a_bf16_policy_scores_as_the_plain_loop_does():
    """Under a bf16 compute policy the plain loop's first layer returns the
    residual stream in fp32 and the scan takes it in fp32 from the start,
    so the first residual sum is rounded once less. Against the same
    weights at fp32 the scanned logits sit as far off as the plain loop's:
    observed on CPU 5.2e-02 against 5.0e-02 on logits of order 4, and
    3.1e-02 between the two. The fp32 tests above hold the two paths to
    fp32 tolerance."""
    plain, scanned = bf16(), bf16()
    exact = tiny()
    ids = jax.random.randint(jax.random.key(1), (2, 12), 0, VOCAB)
    variables = nn.unbox(unrolled(plain.init)(jax.random.key(0), ids))
    logits, scanned_logits = unrolled(plain.apply)(variables, ids), scanned.apply(variables, ids)
    reference = unrolled(exact.apply)(variables, ids)

    plain_distance = float(jnp.max(jnp.abs(logits - reference)))
    scanned_distance = float(jnp.max(jnp.abs(scanned_logits - reference)))
    assert scanned_distance < 1e-1 and scanned_distance < 1.25 * plain_distance, (
        plain_distance, scanned_distance)
    assert float(jnp.max(jnp.abs(logits - scanned_logits))) < 1e-1





# --------------------------------------------------------------------------
# The pipeline over the stage axis: the eight simulated devices
# --------------------------------------------------------------------------

mesh_lane = pytest.mark.mesh


def routed(**overrides):
    return tiny(mixture={"experts": 4, "top_k": 2, "bias": True}, **overrides)


def token_batch(rows: int = BATCH):
    return token_rows(VOCAB, rows, SEQ_LEN + 1)


# A pipeline of four microbatches over two stages beside a row axis of four
# shards (data2 x fsdp2 on the eight devices) needs a multiple of sixteen
# rows, so each microbatch takes a share of every device's.
PIPELINED_ROWS = 16


def loss_and_grads(objective, spec, variables, batch, devices=None, microbatches=None):
    """The objective's loss, metrics and gradients on `spec`'s mesh over
    `devices` (every device by default), with the pipeline's schedule of
    `microbatches` in context the way the trainer's compiled step puts it
    there (`stepping`'s, at one batch)."""
    return stepping(objective, spec, variables, devices, microbatches)(batch)


def stepping(objective, spec, variables, devices=None, microbatches=None):
    """A batch's loss, metrics and gradients (`loss_and_grads`'), the objective's variables placed on `spec`'s
    mesh once and its step compiled once for every batch of one shape, the batch its argument: a check's
    draws each one call, where each draw placed, traced and compiled its step anew (rows 10147, 10162: a
    pipelined arm's eight draws, 864 s of a CI task)."""
    mesh = spec.build(devices)
    layout = Layout(min_shard=TINY_SHARD)
    # The run's table of its parameters' axes, as the trainer holds it while it places and steps.
    with boxed(objective.parameter_axes):
        placed = jax.device_put(variables, layout.shardings(mesh, variables))
    assert_sharded(placed["params"], mesh)
    step = Step(step=jnp.zeros((), jnp.int32), key=jax.random.key(3), ema=None)

    def loss(params, batch):
        return objective.scalar_loss({**variables, "params": params}, batch, step)

    program = jax.jit(jax.value_and_grad(loss, has_aux=True))

    def run(batch):
        batch = shard_batch(mesh, batch)
        with jax.set_mesh(mesh), pipeline_microbatches(microbatches):
            (value, aux), grads = program(placed["params"], batch)
        return (float(value), {name: float(number) for name, number in aux.metrics.items()},
                jax.tree.map(np.asarray, grads))

    return run


def layer_states(model, variables, ids):
    """Every layer's output, as a reader of layer states keeps and reads it (`LayerStates`)."""
    _, kept = model.apply(variables, ids, capture_intermediates=model.capture_layers,
                          mutable=list(model.layer_collections))
    return [model.layer_state(kept, index) for index in range(model.num_layers)]


def layer_states_on(spec, model, variables, microbatches=None):
    """`layer_states` on `spec`'s mesh as a function of token rows, the weights and the rows placed as
    a step places them, with the pipeline's schedule of `microbatches` in context, compiled once
    (`without_ynn`)."""
    mesh = spec.build()
    placed = jax.device_put(variables, Layout(min_shard=TINY_SHARD).shardings(mesh, variables))
    compiled = without_ynn(lambda tree, rows: layer_states(model, tree, rows))

    @as_given
    def states(ids):
        rows = shard_batch(mesh, {"ids": ids})["ids"]
        with jax.set_mesh(mesh), pipeline_microbatches(microbatches):
            return [np.asarray(state) for state in compiled(placed, rows)]
    return states


def float64_layer_states(model, variables):
    """`layer_states` of the model computing in float64 over its weights widened, on the CPU, which
    every lane keeps for float64, as a function of token rows: the truth."""
    wide, held = model.clone(dtype=jnp.float64), widened(variables)

    @as_given
    def states(ids):
        with jax.enable_x64(new_val=True), jax.default_device(jax.devices("cpu")[0]):
            return [np.asarray(state) for state in layer_states(wide, held, np.asarray(ids))]
    return states


def token_draw(rows):
    """Seed `seed`'s `rows` token rows, `SEQ_LEN` long."""
    return lambda seed: (token_rows(VOCAB, rows, SEQ_LEN, seed=seed)["text"],)


PIPELINED_STATES_SEEDS = 8
"""The pipelined layer states' check-1 seeds, sized by `seeds_for` on armada (b11e684df)."""
FETCHED_STATES_SEEDS = 8
"""The host-fetched layer states' check-1 seeds, sized by `seeds_for` on armada (b11e684df)."""


def pipelined_layer_states():
    """The pipelined (dew) and fsdp (reference) layer-state functions of one model's weights and its
    float64 truth: two stages over four microbatches, microbatch m holding rows m, m + 4, ..."""
    model = tiny()
    variables = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, SEQ_LEN), jnp.int32)))
    return (layer_states_on(MeshSpec(fsdp=2, stage=2), model, variables, microbatches=4),
            unrolled(layer_states_on(MeshSpec(fsdp=4), model, variables)),
            unrolled(float64_layer_states(model, variables)))


@mesh_lane
def test_a_pipelines_layer_states_hold_the_batchs_rows():
    """Two stages over four microbatches, microbatch m holding rows m, m + 4, ... (`microbatched`):
    every layer's output a reader of layer states keeps comes back in the batch's rows, on par with
    the same forward's on the fsdp mesh, both measured from float64 (check 1). Laid out microbatch
    by microbatch, rows 1 to 3 would hold rows 4, 8 and 12."""
    piped, plain, truth = pipelined_layer_states()
    assert_as_exact(piped, plain, token_draw(PIPELINED_ROWS), "pipelined layer states",
                    seeds=PIPELINED_STATES_SEEDS, truth_fn=truth)


@mesh_lane
def test_a_pipeline_trains_an_exchange_dispatch():
    """Experts traded over the expert axis inside two stages, against the same
    exchange unpipelined: the dispatch's kernels, read as stored when nothing
    differentiates them, are widened for a pipeline, whose stages trace the
    dispatch inside their own manual axes."""
    model = tiny(mixture={"experts": 4, "top_k": 2, "dispatch": "exchange"})
    objective = LMObjective(model, SEQ_LEN)
    variables = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, SEQ_LEN), jnp.int32)))
    batch = token_batch(PIPELINED_ROWS)

    loss, _, grads = loss_and_grads(objective, MeshSpec(expert=2, fsdp=2), variables, batch)
    piped, _, piped_grads = loss_and_grads(
        objective, MeshSpec(expert=2, stage=2), variables, batch, microbatches=4)

    assert abs(loss - piped) < 1e-5, (loss, piped)
    difference = largest_difference(grads, piped_grads)
    assert difference < 1e-5, f"max |gradient difference| {difference:.3e}"


def router_counts_on(objective, spec, variables, batch, microbatches=None):
    """The router counts `objective`'s balancing bias takes over `batch` (`ExpertBalance.effects`) on
    `spec`'s mesh, placed as `loss_and_grads` places them, with the pipeline's schedule of `microbatches`
    in context."""
    mesh = spec.build()
    with boxed(objective.parameter_axes):
        placed = jax.device_put(variables, Layout(min_shard=TINY_SHARD).shardings(mesh, variables))
    batch = shard_batch(mesh, batch)
    step = Step(step=jnp.zeros((), jnp.int32), key=jax.random.key(3), ema=None)
    with jax.set_mesh(mesh), pipeline_microbatches(microbatches):
        effects = jax.jit(lambda tree: objective.scalar_loss(tree, batch, step)[1].effects)(placed)
    return {path: np.asarray(count) for path, count in flat_tree(effects).items()}


@mesh_lane
def test_a_pipelined_loop_counts_every_passs_routing():
    """A whole stack a loop runs twice, pipelined over two stages: each pass sows its routers' choices at
    its layers' own names entering none, so the pipeline's scan writes them (a collection entering it
    holding the first pass's sows is one it broadcasts, which no sow may change), and every router's
    counts are the slots both passes chose, each of a row's positions choosing `top_k` a pass, as the
    unpipelined loop's are (row 7885)."""
    model = routed(loop=Loop(2))
    top_k = model.mixture.top_k
    objective = LMObjective(model, SEQ_LEN, balance=ExpertBalance(balance_rate=0.01))
    variables = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, SEQ_LEN), jnp.int32)))
    batch = token_batch(PIPELINED_ROWS)

    plain = unrolled(router_counts_on)(objective, MeshSpec(fsdp=4), variables, batch)
    piped = router_counts_on(objective, MeshSpec(fsdp=2, stage=2), variables, batch, microbatches=4)
    assert plain.keys() == piped.keys() and len(piped) == TINY["num_layers"]
    for path, counts in piped.items():
        assert int(counts.sum()) == int(plain[path].sum()) == 2 * PIPELINED_ROWS * SEQ_LEN * top_k, path


@pytest.mark.usefixtures("scanned_stacks")
@mesh_lane
def test_a_scanned_pipeline_has_the_loss_and_gradient_of_the_plain_loop():
    """Stages of two like layers scan inside the pipeline; the loss and the
    gradients hold to the plain loop's. Largest observed differences on
    CPU: loss 0.0, gradients 1.6e-07 on leaves of order 0.2."""
    variables = nn.unbox(tiny().init(jax.random.key(0), jnp.ones((1, SEQ_LEN), jnp.int32)))
    batch = token_batch()

    loss, _, grads = unrolled(loss_and_grads)(LMObjective(tiny(), SEQ_LEN), MeshSpec(fsdp=4), variables,
                                              batch)
    piped, _, piped_grads = loss_and_grads(
        LMObjective(tiny(), SEQ_LEN),
        MeshSpec(fsdp=2, stage=2), variables, batch, microbatches=2)

    assert abs(loss - piped) < 1e-5, (loss, piped)
    difference = largest_difference(grads, piped_grads)
    assert difference < 1e-5, f"max |gradient difference| {difference:.3e}"


@attending("xla")
@mesh_lane
def test_a_pipeline_under_a_bf16_policy_trains_the_loss_of_the_plain_loop():
    """The stages hand the residual stream on in the dtype it settles in, so
    a bf16 policy pipelines as it scans: the loss within bf16 rounding of
    the plain loop's and every gradient finite. Observed loss difference on
    CPU: 3.4e-04 on a loss of order 5."""
    model = bf16()
    variables = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, SEQ_LEN), jnp.int32)))
    batch = token_batch(PIPELINED_ROWS)

    loss, _, _ = unrolled(loss_and_grads)(LMObjective(model, SEQ_LEN), MeshSpec(fsdp=4), variables, batch)
    piped, _, piped_grads = loss_and_grads(
        LMObjective(model, SEQ_LEN), MeshSpec(fsdp=2, stage=2), variables, batch, microbatches=4)

    assert abs(loss - piped) < 1e-2 * max(1.0, abs(loss)), (loss, piped)
    assert all(np.isfinite(leaf).all() for leaf in jax.tree.leaves(piped_grads))




@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("spec", [MeshSpec(stage=4), MeshSpec(stage=2, sequence=2)],
                         ids=["stage4", "stage2_sequence2"])
def test_a_pipeline_whose_rows_no_axis_splits_computes_the_whole_stacks_step(spec):
    """On four devices, four stages, or two beside a sequence axis of two,
    leave no mesh axis for the rows: every device holds all eight, so any
    microbatch count that divides them takes a share of every device's
    rows, and the pipeline runs. The refusal of microbatches that miss a
    device read the first axis of the rows' spec, which is empty there, and
    raised IndexError instead (layout_parity's stage4 and stage2_sequence2
    rows on four GPUs; eight devices put the rest on data and never showed
    it). Largest observed differences on CPU: loss 0.0, gradients 1.4e-07
    on leaves of order 0.1."""
    model = tiny(max_seq_len=16)
    variables = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 16), jnp.int32)))
    rng = np.random.default_rng(0)
    batch = {"text": rng.integers(0, VOCAB, size=(BATCH, 17)).astype(np.int32)}
    objective, four = LMObjective(model, 16), jax.devices()[:4]

    loss, _, grads = loss_and_grads(objective, MeshSpec(), variables, batch, four)
    piped, _, piped_grads = loss_and_grads(objective, spec, variables, batch, four, microbatches=4)

    assert abs(loss - piped) < 1e-5, (loss, piped)
    difference = largest_difference(grads, piped_grads)
    assert difference < 1e-5, f"max |gradient difference| {difference:.3e}"


FUSED_DELTA_STACK = {"layer_types": ("linear_attention",) * 4, "kinds": {
    "linear_attention": {"mixer": {"class": "gated_delta_net", "fields": {
        "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 8,
        "linear_value_head_dim": 8, "linear_conv_kernel_dim": 4, "fused_in_proj": True}}}}}
"""Four gated delta nets on Qwen3-Next's fused projections at a tiny width: no attention layer, whose query a
rule giving the heads the stage axis places on it, which a stage's vmap refuses."""


@pytest.mark.mesh(devices=4)
def test_a_pipeline_of_delta_nets_split_over_the_sequence_leaves_the_stage_axis_to_its_vmap():
    """Two stages beside a sequence axis of two, under rules giving the heads the stage axis, train a stack of
    gated delta nets (their fused projections, which place no heads) split over the sequence as the plain
    step does: the split places their heads over the axes the rows, the sequence and the stage's
    vmap leave (`linear.sequence_delta_rule`), where a placement naming the stage axis is one the stage's
    vmapped map refuses (row 1437 link 2's head review). Loss and gradients check 1's against the plain step
    from float64 on the host (no accelerator's emulated float64)."""
    from dew.mesh import DEFAULT_RULES

    model = tiny(max_seq_len=16, **FUSED_DELTA_STACK)
    variables = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 16), jnp.int32)))
    four = jax.devices()[:4]
    with jax.enable_x64(new_val=True):
        twin, wide = tiny(max_seq_len=16, dtype=jnp.float64, **FUSED_DELTA_STACK), float64_held(variables)

    def stepped(model, variables, spec, microbatches=None, devices=four):
        # Each arm placed and compiled on its own mesh at its first draw, in the context the check calls it
        # in (the truth's x64), and called as given at every draw after (`stepping` sets its mesh).
        held = []

        @as_given
        def step(text):
            if not held:
                held.append(stepping(LMObjective(model, 16), spec, variables, devices, microbatches))
            loss, _, grads = held[0]({"text": text})
            return np.float32(loss) if model is not twin else np.float64(loss), grads

        return step

    def draw(seed):
        return (np.random.default_rng([0x5EA, seed]).integers(0, VOCAB, size=(BATCH, 17)).astype(np.int32),)

    piped = stepped(model, variables, MeshSpec(stage=2, sequence=2), 4)
    plain = stepped(model, variables, MeshSpec())
    truth = stepped(twin, wide, MeshSpec(), devices=jax.devices("cpu")[:1])
    label = "delta nets piped over the sequence"
    with nn.logical_axis_rules((("activation_heads", "stage"), *DEFAULT_RULES)):
        # The draws its paired verdict needs, sized as it judges them (`seeds_for`): the fewest a site takes
        # left it Inconclusive under jax 0.12.1's schedule of the pipeline.
        seeds = seeds_for(plain, draw, label, truth_fn=truth, dew_fn=piped)
        assert_as_exact(piped, plain, draw, label, seeds=seeds, truth_fn=truth)


@pytest.mark.usefixtures("scanned_stacks")
@mesh_lane
def test_a_pipeline_past_a_dense_prefix_scans_its_stages_and_keeps_every_layers_statistics():
    """A dense first layer before eight routed ones over four stages runs the prefix beside the pipeline
    and scans two routed layers a stage, each at its own stored layer; asked for QK statistics, every
    layer sows its own, the prefix's as the plain loop sows it and each stage's layers per pipeline
    iteration, as a pipeline's sowing comes out."""
    routed = {"experts": 4, "top_k": 2, "expert_features": 16, "layers": tuple(range(1, 9))}
    model = tiny(num_layers=9, mixture=routed)
    ids = jnp.asarray(np.random.default_rng(0).integers(0, VOCAB, size=(BATCH, SEQ_LEN)), jnp.int32)
    variables = nn.unbox(model.init(jax.random.key(0), ids))
    _, plain = model.apply(variables, ids, mutable=["qk"])
    mesh = MeshSpec(stage=4).build(jax.devices()[:4])
    placed = jax.device_put(variables, Layout(min_shard=TINY_SHARD).shardings(mesh, variables))
    with jax.set_mesh(mesh), pipeline_microbatches(4):
        _, piped = jax.jit(lambda held, tokens: model.apply(held, tokens, mutable=["qk"]))(placed, ids)
    shapes, piped_shapes = jax.tree.map(jnp.shape, plain), jax.tree.map(jnp.shape, jax.device_get(piped))
    assert set(piped_shapes["qk"]) == set(shapes["qk"]) == {f"layers_{index}" for index in range(9)}
    assert piped_shapes["qk"]["layers_0"] == shapes["qk"]["layers_0"]


@pytest.mark.usefixtures("scanned_stacks")
def test_scanned_dropout_uses_the_supplied_rng():
    model = tiny(num_layers=3, dropout_rate=0.2)
    ids = jnp.asarray(token_batch()["text"][:2, :5])
    variables = nn.unbox(model.init(jax.random.key(0), ids))

    @jax.jit
    def loss_and_grad(params, key):
        def loss(weights):
            logits = model.apply({"params": weights}, ids, train=True,
                                 rngs={"dropout": key})
            return jnp.mean(logits ** 2)
        return jax.value_and_grad(loss)(params)

    first = loss_and_grad(variables["params"], jax.random.key(1))
    repeated = loss_and_grad(variables["params"], jax.random.key(1))
    changed = loss_and_grad(variables["params"], jax.random.key(2))

    for left, right in zip(jax.tree.leaves(first), jax.tree.leaves(repeated), strict=True):
        np.testing.assert_array_equal(left, right)
        assert np.isfinite(left).all()
    assert float(first[0]) != float(changed[0])
    assert largest_difference(first[1], changed[1]) > 1e-5


@pytest.mark.usefixtures("scanned_stacks")
def test_a_scanned_glm5_next_computes_its_unrolled_forward():
    """GLM-5-Next's first three layers (Kimi Delta Attention, a dense MLP,
    hyper-connections) scan as one run: the scanned forward is the
    unrolled one's (`unrolled`). XLA:CPU's XNNPACK matrix packer (at XLA's
    pinned 0a66ebb5) over-reads a zero matrix aliased as an all-zero-stride
    scalar view (ynnpack/subgraph/dot.cc:613-636, fixed in XNNPACK 0e7357e2):
    with the chunk loop's zero state fused there, the scan was off by 8.7,
    10.1 or NaN in about 60% of compilations (row 1701). Dew's zero state now
    reaches the loop materialized: 96 compilations ran right (jsf-1701)."""
    loaded = Pretrained.load(FIXTURES / "glm5-next-tiny", dtype="float32", param_dtype="float32")
    tokens = (jnp.arange(24, dtype=jnp.int32).reshape(2, 12) * 7) % 31 + 1
    plain = np.asarray(unrolled(jax.jit(loaded.model.apply))(loaded.variables, tokens), np.float64)
    got = np.asarray(jax.jit(loaded.model.apply)(loaded.variables, tokens), np.float64)
    assert np.abs(got - plain).max() <= 1e-4 * np.abs(plain).max()


def fetched_layer_states():
    """The host-fetched (dew) and resident (reference) layer-state functions of one scanned model's
    weights and its float64 truth, each arm compiled once (`without_ynn`)."""
    model = tiny()
    variables = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, SEQ_LEN), jnp.int32)))
    assert any(count > 1 for _, count in model.bind(variables).groups)
    host = jax.sharding.make_single_device_sharding(jax.devices()[0], memory_kind="pinned_host")
    layers = {name: jax.device_put(tree, host) for name, tree in variables["params"].items()
              if name.startswith("layers_")}
    on_host = {**variables, "params": {**variables["params"], **layers}}
    compiled = without_ynn(lambda tree, ids: layer_states(model, tree, ids))
    # Each arm runs the compiled program on its own weights, the host-resident ones kept in host memory.
    return (as_given(lambda ids: compiled(on_host, ids)), as_given(lambda ids: compiled(variables, ids)),
            float64_layer_states(model, variables))


@attending("reference")
@pytest.mark.usefixtures("scanned_stacks")
def test_a_host_resident_stacks_layer_states_are_a_resident_ones():
    """A stack whose layers sit in host memory, read by a caller that keeps intermediates, binds
    each row through Linen (`decoder_stack.run_stack`): every layer's output a reader of
    layer states keeps is there, on par with the resident stack's, both measured from float64
    (check 1), where a fetched scope of its own once kept none of it."""
    hosted, resident, truth = fetched_layer_states()
    assert_as_exact(hosted, resident, token_draw(2), "host-fetched layer states",
                    seeds=FETCHED_STATES_SEEDS, truth_fn=truth)


@attending("reference")
@pytest.mark.usefixtures("scanned_stacks")
def test_a_host_resident_stack_keeps_what_its_callers_own_filter_asks_for():
    """A caller's own capture filter, every layer's input norm and nothing else, reaches the layers
    a host-resident stack fetches: it keeps the sublayer outputs the resident stack keeps, at the
    same places, and no layer output nobody asked for. A layer norm runs its own call, where the
    default RMS norm runs fused into its seam."""
    model = tiny(norm_type="layer")
    variables = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, SEQ_LEN), jnp.int32)))
    host = jax.sharding.make_single_device_sharding(jax.devices()[0], memory_kind="pinned_host")
    on_host = {**variables, "params": {
        name: jax.device_put(tree, host) if name.startswith("layers_") else tree
        for name, tree in variables["params"].items()}}

    def norms(module, method):
        return method == "__call__" and module.name == "input_layernorm"

    ids = jnp.asarray(np.arange(2 * SEQ_LEN).reshape(2, SEQ_LEN) % VOCAB, jnp.int32)

    def kept(tree):
        _, collections = model.apply(tree, ids, capture_intermediates=norms, mutable=["intermediates"])
        return [(jax.tree_util.keystr(path), leaf.shape)
                for path, leaf in jax.tree_util.tree_flatten_with_path(collections)[0]]

    resident = kept(variables)
    assert resident and all("input_layernorm" in path for path, _ in resident)
    assert kept(on_host) == resident


@attending("reference")
def test_a_capture_filter_can_select_only_a_later_host_resident_layer():
    """Identical layer specs need not have identical capture policies: selecting one later layer
    keeps it even when the first layer's shape probe captured nothing, a layer at a time (`unrolled`)."""
    model = tiny()
    ids = jnp.ones((1, SEQ_LEN), jnp.int32)
    variables = nn.unbox(model.init(jax.random.key(0), ids))
    host = jax.sharding.make_single_device_sharding(jax.devices()[0], memory_kind="pinned_host")
    on_host = {**variables, "params": {
        name: jax.device_put(tree, host) if name.startswith("layers_") else tree
        for name, tree in variables["params"].items()}}

    def selected(module, method):
        return method == "__call__" and module.name == f"layers_{model.num_layers - 1}"

    captures = [unrolled(model.apply)(tree, ids, capture_intermediates=selected, mutable=["intermediates"])[1]
                for tree in (variables, on_host)]
    assert jax.tree.leaves(captures[0])
    assert jax.tree.structure(captures[1]) == jax.tree.structure(captures[0])


@attending("reference")
@pytest.mark.usefixtures("scanned_stacks")
def test_a_host_resident_key_sharing_stack_keeps_layer_states_through_cached_decoding():
    """A scanned stack whose later layers read the keys and values an earlier one provides, its
    layers in host memory, read by a caller that keeps every layer's output: decoding a prompt
    through its cache, it computes the resident stack's tokens and keeps the same layer outputs,
    the providers' writes carried out of the lifted scope that fetches them."""
    model = SHAPES["gemma4"]()
    tokens = jnp.asarray([[1, 2, 3, 4, 5, 6]], jnp.int32)
    variables = nn.unbox(model.init(jax.random.key(0), tokens))
    assert any(count > 1 for _, count in model.bind(variables).groups)
    host = jax.sharding.make_single_device_sharding(jax.devices()[0], memory_kind="pinned_host")
    on_host = {**variables, "params": {
        name: jax.device_put(tree, host) if name.startswith("layers_") else tree
        for name, tree in variables["params"].items()}}
    kept = [*model.layer_collections, "cache"]

    def run(tree):
        steps, cache = [], {}
        for position in range(tokens.shape[1]):
            logits, state = model.apply({**tree, **cache}, tokens[:, position:position + 1], decode=True,
                                        capture_intermediates=model.capture_layers, mutable=kept)
            steps.append((np.asarray(jnp.argmax(logits, -1)),
                          sorted(jax.tree_util.keystr(path) for path, _ in
                                 jax.tree_util.tree_flatten_with_path(state["intermediates"])[0])))
            cache = {"cache": state["cache"]}
        return steps

    resident, hosted = run(variables), run(on_host)
    assert all(paths for _, paths in resident)
    for (ours, our_paths), (theirs, their_paths) in zip(hosted, resident, strict=True):
        np.testing.assert_array_equal(ours, theirs)
        assert our_paths == their_paths


@attending("reference")
@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.check1_shards(seeds=512, per_task=128)
def test_a_scanned_stack_in_host_memory_reads_and_writes_its_callers_state_as_a_resident_one():
    """A scanned run of host-resident layers runs one layer at a time in a scope of its
    own (`decoder_stack.run_stack`, `_prefetched_run`), reading each layer's slice of
    every collection the caller opens and writing it back stacked: with the routers'
    balancing biases off zero, two calls and a decode through the cache they allocate
    and reuse give the resident stack's state, its routing exactly, and its logits, scores
    and cache as exact as the resident's own, both measured from the resident stack in
    float64 (tests/reference_error.py), the two paths compiling the same layers apart. Its
    512 seeds took 78 s alone cold, most of it their draws' arms and truth computing, on armada's CI
    CPU and 123 s in train 1021's CI: CI draws them in map tasks of 128 (row 7860). Each decode cache is
    compared a layer at a time: the resident stack opens its as its scan reads it (row 14219)."""
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_block import Mixture

    model = CausalTransformer(vocab_size=32, emb_features=16, num_layers=3, num_heads=2, num_kv_heads=2,
                              head_dim=8, mlp_features=32, max_seq_len=16, dtype=jnp.float32,

                              mixture=Mixture(experts=4, top_k=2, bias=True))
    tokens = jnp.asarray([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]], jnp.int32)
    variables = nn.unbox(jax.jit(model.init)(jax.random.key(0), tokens))
    variables = {**variables, "moe": jax.tree.map(lambda bias: bias + 4.0 * (jnp.arange(bias.shape[-1]) % 3),
                                                  variables["moe"])}
    assert any(count > 1 for _, count in model.bind(variables).groups)
    host = jax.sharding.make_single_device_sharding(jax.devices()[0], memory_kind="pinned_host")
    layers = {name: jax.device_put(tree, host) for name, tree in variables["params"].items()
              if name.startswith("layers_")}
    on_host = {**variables, "params": {**variables["params"], **layers}}
    opened = ["moe", "router"]

    def draw(seed):
        """The fixed tokens at seed 0, else tokens drawn uniformly from the vocabulary."""
        if seed == 0:
            return (tokens,)
        # A JAX array: a draw holding NumPy runs each arm once first (`arm_forms._refuse_numpy_arms`).
        drawn = np.random.default_rng(seed).integers(0, model.vocab_size, tokens.shape)
        return (jnp.asarray(drawn, jnp.int32),)

    def run(model, tree, tokens):
        calls = []
        for _ in range(2):
            logits, state = model.apply(tree, tokens, mutable=opened)
            calls.append((logits, state))
            tree = {**tree, **state}
        cache = {}
        for position in range(3):
            logits, state = model.apply({**tree, **cache}, tokens[:, position:position + 1],
                                        decode=True, mutable=["cache", *opened])
            calls.append((logits, state))
            cache = {"cache": state["cache"]}
        return calls

    (site,) = model.stage_sites(variables, 1)

    def layered(calls):
        """`calls` with each decode cache a layer at a time: the resident stack's opens as its scan reads it
        (row 14219), the host-resident one's a layer at a time, each layer's entries the same."""
        return [(logits, {**state, "cache": site.view.layer_form(dict(state["cache"]), array_rows)}
                 if site.view.formed(state.get("cache", {})) else state) for logits, state in calls]

    compiled = jax.jit(lambda tree, tokens: run(model, tree, tokens))
    resident, hosted = layered(compiled(variables, tokens)), layered(compiled(on_host, tokens))
    with jax.enable_x64(new_val=True):
        wide = model.clone(dtype=jnp.float64)
        wide_variables = widened(variables)
        wide_run = jax.jit(lambda tree, tokens: run(wide, tree, tokens))
    assert jax.tree.structure(hosted) == jax.tree.structure(resident)
    pairs = zip(jax.tree.leaves(hosted), jax.tree.leaves(resident), strict=True)
    exact = [(ours, theirs) for ours, theirs in pairs if not np.issubdtype(theirs.dtype, np.floating)]
    assert exact
    for ours, theirs in exact:
        np.testing.assert_array_equal(ours, theirs)

    def floating(tree):
        return [leaf for leaf in jax.tree.leaves(tree) if np.issubdtype(leaf.dtype, np.floating)]

    def dew_fn(tokens):
        return floating(layered(compiled(on_host, tokens)))

    def reference_fn(tokens):
        return floating(layered(compiled(variables, tokens)))

    def truth_fn(tokens):
        return floating(layered(wide_run(wide_variables, tokens)))

    assert_as_exact(dew_fn, reference_fn, draw, "host-resident scanned stack", seeds=HOST_STACK_SEEDS,
                    truth_fn=truth_fn)


def test_a_scanned_stack_under_a_scoped_capture_of_a_method_keeps_its_non_array_returns():
    """A stack of equal layers, which the default scans, under a caller's filter of a method by its layers'
    path (`_activation`, which returns the MLP's activation, no array, wherever the decoder scopes it): runs
    unrolled (`decoder_stages.stack`: a capture of any method may keep what no scan stacks), each layer's
    return kept under its own name as Flax keeps it, none refused by a scan stacking a non-array."""
    from dew.registry import models

    model = models.build("causal_transformer", vocab_size=64, emb_features=16, num_heads=2, num_kv_heads=2,
                         mlp_features=32, max_seq_len=16, num_layers=4)
    ids = jnp.zeros((2, 8), jnp.int32)
    variables = model.init(jax.random.key(0), ids)

    def scoped(module, method):
        return method == "_activation" and bool(module.path) and module.path[0].startswith("layers_")

    _, captured = model.apply(variables, ids, capture_intermediates=scoped, mutable=["intermediates"])
    kept = captured["intermediates"]
    layers = sorted(name for name in kept if name.startswith("layers_"))
    assert layers == [f"layers_{index}" for index in range(4)], layers
    for index in range(4):
        assert not isinstance(kept[f"layers_{index}"]["mlp"]["_activation"][0], jax.Array)
