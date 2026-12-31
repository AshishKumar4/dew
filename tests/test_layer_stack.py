"""The decoder's layer stack under flax's scan and over the stage axis.

A decoder groups consecutive layers that share a parameter shape and a
computation and runs each group as iterations of one body, unless a test unrolls
it (`model_support.unrolled`, `generation.chosen(layer_scan="plain")`); a stage axis on
the mesh in context runs the stack as a GPipe pipeline. Both read the
plain loop's variables tree through `StackView`, so the tests here hold the
tree, the logits, the decode path, the loss and the gradients to the plain
loop's, with the largest observed difference written beside each bound.
"""

import contextlib
import functools
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import selection_margins
from arm_arithmetic import float64_held, unrewritten
from flax import linen as nn
from model_support import attending, flat_tree, stepped_decode, steps_from, unrolled
from reference_error import (
    FEWEST_SEEDS,
    GateFailure,
    as_given,
    assert_as_exact,
    dew_path,
    widened,
    without_ynn,
)
from rounding_bound import rounding_scale
from sharded import assert_sharded

from dew.distributed.batches import shard_batch
from dew.inference.banks import HeldBanks
from dew.interop import Pretrained
from dew.interop.hf_decoders import translate_config
from dew.nn.backbones.layer_names import array_rows, stacked_rows, stored_layers
from dew.nn.sharding import boxed, pipeline_microbatches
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


def paths(tree):
    return [jax.tree_util.keystr(path) for path, _ in jax.tree_util.tree_leaves_with_path(tree)]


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


def scanned_pair(build):
    """Initialize one decoder for both the plain and scanned runs, in one compiled call."""
    model = build()
    ids = jax.random.randint(jax.random.key(1), (2, 12), 0, VOCAB)
    return model, nn.unbox(jax.jit(model.init)(jax.random.key(0), ids))


class ScanCase:
    """Compare the same draws and variables in a scan, a plain loop and a CPU float64 loop.
    The optional overrides inject faults into the scanned arm alone."""

    def __init__(self, shape: str, **scanned):
        self.shape = shape
        self.build = functools.partial(SHAPES[shape], **SCAN_WIDTHS.get(shape, {}))
        self.plain, self.variables = scanned_pair(self.build)
        self.scanned = self.build(**scanned) if scanned else self.plain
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

            trees = (self.variables,) if self.training is self.variables else (self.variables, self.training)

            def clears(inputs):
                ids = jnp.asarray(inputs[0])
                return all(selection_margins.margin(self.config, selected(tree, ids), shape) > least
                           for tree in trees)

            self.draw = selection_margins.clearing(drawn, clears)
        else:
            self.draw = drawn
        self.cleared: dict = {}

    def site_draw(self):
        """Share draws across sites. A repeat at the same site must still draw again."""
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
                    return next_token_cross_entropy(logits, ids), model.apply(forward, ids)
                return jnp.mean(logits ** 2), logits
            value, pull, logits = jax.vjp(loss, trained["params"], has_aux=True)
            gradients, = pull(cotangent)
            return {"logits": logits, "loss": value, "gradients": gradients}
        return run

    def measured(self, model, forward, trained):
        """`computed`'s program compiled as both arms of a check between Dew's paths are (`without_ynn`)."""
        return without_ynn(self.computed(model, forward, trained))

    def sites(self) -> tuple[str, ...]:
        """The sites a draw's outputs are judged at apart (`site_of`): the logits and the loss, and each
        top-level parameter's gradients, a block's (`layers_i`) or the embedding's."""
        return ("logits and loss", *sorted(self.training["params"]))

    def weighed(self, site: str):
        """Project a draw's rounding scale onto the outputs being compared."""
        return lambda inputs, seed: site_of(self._scaled(inputs, seed), site)

    def _scaled(self, inputs, seed: int):
        """Walk the unrewritten reference once per draw, sharing its scale across sites."""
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
        assert_as_exact(scanned, dew_path(plain), case.draw, f"{shape} scanned stack",
                        seeds=SCAN_SEEDS[shape], truth_fn=truth)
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


def next_token_cross_entropy(logits, ids):
    """The mean cross entropy of each row's next token under `logits` of the row."""
    return -jnp.take_along_axis(jax.nn.log_softmax(logits[:, :-1]), ids[:, 1:, None], axis=-1).mean()


MOE_SOWN_SEEDS = 128
"""The scanned MoE stack's declared draws of token rows for check 1 of its loss and metrics against the
plain loop's, sized by `seeds_for` paired with the plain loop on the CPU."""


@attending("reference")
@pytest.mark.usefixtures("scanned_stacks")
def test_a_scanned_moe_stack_sows_and_balances_like_the_plain_loop():
    """The routers sow through the scanned view, so the balance loss and the
    aux-loss-free bias move as they do under the plain loop: the loss and every metric on par with the plain
    loop's against its float64 twin (check 1), and the moved biases the plain loop's, bit for bit, as each
    moves by the sign of its expert's routed count against the mean (`moe`), which both arms route alike."""
    model, variables = scanned_pair(SHAPES["deepseek"])
    step = Step(step=jnp.zeros((), jnp.int32), key=jax.random.key(3), ema=None)
    balance = ExpertBalance(balance_rate=0.01, aux_loss_alpha=0.1)

    def sown(model, held):
        # One compiled program an arm, where op-by-op draws map a library each until the process runs out of
        # mappings (row 15061).
        objective = LMObjective(model, 11, balance=balance)

        @jax.jit
        def run(held, text):
            loss, aux = objective.scalar_loss(held, {"text": text}, step)
            assert aux.effects is not None
            return loss, aux.metrics, objective.apply_effects(held, aux.effects)["moe"]
        return functools.partial(run, held)

    def scored(run):
        return as_given(lambda text: run(text)[:2])

    with jax.enable_x64(new_val=True):
        twin, wide = model.clone(dtype=jnp.float64), float64_held(variables)
    truth = sown(twin, wide)
    scanned = sown(model, variables)
    plain = unrolled(scanned)

    @as_given
    def truth_scored(text):
        with jax.enable_x64(new_val=True), jax.default_device(jax.devices("cpu")[0]):
            return unrolled(truth)(text)[:2]

    draw = token_rows_draw(BATCH, 12, 0xD5)
    assert_as_exact(scored(scanned), dew_path(scored(plain)), draw,
                    "a scanned MoE stack's loss and metrics", seeds=MOE_SOWN_SEEDS, truth_fn=truth_scored)
    (text,) = draw(0)
    moe, scanned_moe = plain(text)[2], scanned(text)[2]
    assert paths(moe) == paths(scanned_moe)
    for scanned_leaf, leaf in zip(jax.tree.leaves(scanned_moe), jax.tree.leaves(moe), strict=True):
        np.testing.assert_array_equal(scanned_leaf, leaf)


TINY = {"vocab_size": VOCAB, "emb_features": 32, "num_layers": 4, "num_heads": 4,
            "num_kv_heads": 2, "mlp_features": 64, "max_seq_len": SEQ_LEN}


def tiny(**overrides):
    return models.build("causal_transformer", **{**TINY, **overrides})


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


ONE_STAGE_SEEDS = 8
"""Check 1's declared seeds for a one-stage state's stack read in place against the per-layer store."""


@attending("reference")
@pytest.mark.usefixtures("scanned_stacks")
def test_a_one_stage_state_holds_a_scanned_stack_as_its_scan_reads_it():
    """Stage one periodic stack. Check row edits, outputs, gradients and the allocation saved by
    reading parameters directly in the scan."""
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
    # A write to a middle repeat must preserve both its neighbours and the other positions.
    layer = params["layers_5"]
    part = next(iter(layer))
    same(site.view.stored_layer(staged, 5, part), layer[part])
    edited = jax.tree.map(lambda leaf: leaf + 1, layer[part])
    updated = site.view.with_stored_layer(staged, 5, part, edited)
    same(site.view.layer_form(updated, array_rows), {**params, "layers_5": {**layer, part: edited}})
    same(site.view.layer_form(staged, array_rows), params)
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
    assert_as_exact(read(model, staged, stage=True), dew_path(read(model, params, stage=False)), draw,
                    "a one-stage state's stack", seeds=ONE_STAGE_SEEDS,
                    truth_fn=read(wide, float64_held(params), stage=False))
    staged_temporaries, layered_temporaries = (
        gradient.lower(tree).compile().memory_analysis().temp_size_in_bytes for tree in (staged, params))
    assert staged_temporaries < layered_temporaries, (staged_temporaries, layered_temporaries)


BANKED_DECODE_SEEDS = 8
"""The banked decode's check-1 seeds, sized by `seeds_for` on armada."""


@pytest.mark.usefixtures("scanned_stacks")
def test_a_banked_decode_keeps_its_cache_banked_and_reads_its_layers_as_the_per_layer_cache():
    """Compare a banked cache with the same weights over per-layer entries. Check logits
    and keys and values against float64, and each layer's exact slot and cursor."""
    routed = {"experts": 4, "top_k": 2, "expert_features": 16, "layers": tuple(range(4))}
    scanned = tiny(num_layers=4, max_seq_len=16, mixture=routed)
    variables = jax.jit(scanned.init)(jax.random.key(0), jnp.zeros((2, 10), jnp.int32))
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

    assert_as_exact(floating(bank), dew_path(floating(layers)), drawn_ids(0x4550, 10), "banked decode",
                    seeds=BANKED_DECODE_SEEDS, truth_fn=truth)


def bf16(**overrides):
    return models.build("causal_transformer", {**TINY, **overrides}, dtype="bfloat16")


# --------------------------------------------------------------------------
# The pipeline over the stage axis: the eight simulated devices
# --------------------------------------------------------------------------

mesh_lane = pytest.mark.mesh


def routed(**overrides):
    return tiny(mixture={"experts": 4, "top_k": 2, "bias": True}, **overrides)


# A pipeline of four microbatches over two stages beside a row axis of four
# shards (data2 x fsdp2 on the eight devices) needs a multiple of sixteen
# rows, so each microbatch takes a share of every device's.
PIPELINED_ROWS = 16


def stepping(objective, spec, variables, devices=None, microbatches=None):
    """A batch's loss, metrics and gradients on `spec`'s mesh over `devices` (every device by default), with
    the pipeline's schedule of `microbatches` in context the way the trainer's compiled step puts it there,
    the objective's variables placed on `spec`'s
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


def stepped(objective, variables, spec, *, microbatches=None, devices=None, wide: bool = False):
    """A check-1 arm of `objective`'s step on `spec`'s mesh over `devices` (`stepping`): a draw's token rows
    to its loss and gradients, its variables placed and its step compiled at its first draw in the context
    the check calls it in (a truth's x64), and called as given at every draw after; the loss a float64 where
    `wide` (a float64 truth's), else a float32."""
    held = []

    @as_given
    def step(text):
        if not held:
            held.append(stepping(objective, spec, variables, devices, microbatches))
        loss, _, grads = held[0]({"text": text})
        return (np.float64 if wide else np.float32)(loss), grads

    return step


def stepped_twin(model, variables, seq_len: int, *, spec=None, unroll: bool = False):
    """`stepped`'s float64 truth: `model`'s float64 twin over `variables` widened (`float64_held`), its step
    over `seq_len` tokens in float64 on the host's CPU, which every lane keeps for float64 (no accelerator's
    emulated float64): on its one device, or on `spec`'s mesh over the host's devices where the model needs
    one (an exchange dispatch's expert axis), the stack a layer at a time where `unroll` (`unrolled`)."""
    with jax.enable_x64(new_val=True):
        twin, wide = model.clone(dtype=jnp.float64), float64_held(variables)
    devices = jax.devices("cpu") if spec else jax.devices("cpu")[:1]
    truth = stepped(LMObjective(twin, seq_len), wide, spec or MeshSpec(), devices=devices, wide=True)
    return unrolled(truth) if unroll else truth


def token_rows_draw(rows: int, length: int, salt: int):
    """A check-1 draw of `rows` token rows `length` long below `VOCAB`, each seed's its own under `salt`."""
    return lambda seed: (np.random.default_rng([salt, seed]).integers(0, VOCAB, size=(rows, length))
                         .astype(np.int32),)


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("explicit", [(), ("data",), ("stage",)],
                         ids=["auto", "explicit-data", "explicit-stage"])
def test_a_pipelines_boxed_parameters_train_as_its_unboxed_ones(explicit):
    """A decoder pipelined over two stages of two microbatches, its stages a mapped axis and its iterations a
    scan, each naming its stacked axis none (`decoder_stack.pipelined_blocks`), applied with the boxed
    variables its `init` returns on a mesh under the logical rules, its data or stage axis explicit or not:
    a training step's loss and gradients those of its unboxed variables (row 16971's sibling scans), its
    program the pipeline's: one scan of the microbatches' iterations through the stages (row 20953: over an
    Explicit stage axis its slots, weights and finished rows were placed on no axis or the wrong one, and
    its maps refused them)."""
    from dew.mesh import DEFAULT_RULES
    from dew.nn import programs

    model = tiny()
    ids = jnp.asarray(np.random.default_rng(16971).integers(0, VOCAB, size=(4, SEQ_LEN)), jnp.int32)

    def step(variables):
        def loss(params):
            return jnp.sum(model.apply({**variables, "params": params}, ids, train=True))

        return jax.value_and_grad(loss)(variables["params"])

    mesh = MeshSpec(stage=2, explicit=explicit).build(jax.devices()[:2])
    with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES), pipeline_microbatches(2):
        boxed = model.init(jax.random.key(0), ids)
        program = jax.make_jaxpr(step)(boxed).jaxpr
        boxed_step, plain_step = jax.jit(step)(boxed), jax.jit(step)(nn.unbox(boxed))
    # Two microbatches through two stages: three iterations.
    assert any(eqn.primitive is jax.lax.scan_p and eqn.params["length"] == 3
               for eqn in programs.equations(program))
    for got, want in zip(jax.tree.leaves(nn.unbox(boxed_step)), jax.tree.leaves(plain_step), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


PIPELINE_SEEDS = {"exchange": 32, "scanned": 16, "bf16": 8, "stage4": 16, "stage2_sequence2": 8, "depth": 16}
"""Each pipeline cell's declared draws of token rows for check 1 against its plain step's (`assert_as_exact`),
sized by `seeds_for` paired with the plain step on the CPU, which every lane keeps for float64."""


@mesh_lane
def test_a_pipeline_trains_an_exchange_dispatch():
    """Experts traded over the expert axis inside two stages, against the same
    exchange unpipelined: the dispatch's kernels, read as stored when nothing
    differentiates them, are widened for a pipeline, whose stages trace the
    dispatch inside their own manual axes. Its loss and gradients are on par with the unpipelined step's
    against the plain layout's float64 twin (check 1)."""
    model = tiny(mixture={"experts": 4, "top_k": 2, "dispatch": "exchange"})
    variables = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, SEQ_LEN), jnp.int32)))
    objective = LMObjective(model, SEQ_LEN)
    assert_as_exact(stepped(objective, variables, MeshSpec(expert=2, stage=2), microbatches=4),
                    dew_path(stepped(objective, variables, MeshSpec(expert=2, fsdp=2))),
                    token_rows_draw(PIPELINED_ROWS, SEQ_LEN + 1, 0xE7C), "an exchange dispatch piped",
                    seeds=PIPELINE_SEEDS["exchange"],
                    truth_fn=stepped_twin(model, variables, SEQ_LEN, spec=MeshSpec(expert=2, fsdp=2)))


@pytest.mark.usefixtures("scanned_stacks")
@mesh_lane
def test_a_scanned_pipeline_has_the_loss_and_gradient_of_the_plain_loop():
    """Stages of two like layers scan inside the pipeline; the loss and the
    gradients are on par with the plain loop's against its float64 twin (check 1)."""
    model = tiny()
    variables = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, SEQ_LEN), jnp.int32)))
    objective = LMObjective(model, SEQ_LEN)
    assert_as_exact(stepped(objective, variables, MeshSpec(fsdp=2, stage=2), microbatches=2),
                    dew_path(unrolled(stepped(objective, variables, MeshSpec(fsdp=4)))),
                    token_rows_draw(BATCH, SEQ_LEN + 1, 0x5CA), "a scanned pipeline",
                    seeds=PIPELINE_SEEDS["scanned"],
                    truth_fn=stepped_twin(model, variables, SEQ_LEN, unroll=True))


@attending("xla")
@mesh_lane
def test_a_pipeline_under_a_bf16_policy_trains_the_loss_of_the_plain_loop():
    """The stages hand the residual stream on in the dtype it settles in, so
    a bf16 policy pipelines as it scans: its loss and gradients on par with the plain loop's against its
    float64 twin (check 1), every gradient finite."""
    model = bf16()
    variables = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, SEQ_LEN), jnp.int32)))
    objective = LMObjective(model, SEQ_LEN)
    piped = stepped(objective, variables, MeshSpec(fsdp=2, stage=2), microbatches=4)
    draw = token_rows_draw(PIPELINED_ROWS, SEQ_LEN + 1, 0xBF1)
    assert_as_exact(piped, dew_path(unrolled(stepped(objective, variables, MeshSpec(fsdp=4)))), draw,
                    "a pipeline under a bf16 policy", seeds=PIPELINE_SEEDS["bf16"],
                    truth_fn=stepped_twin(model, variables, SEQ_LEN, unroll=True))
    assert all(np.isfinite(leaf).all() for leaf in jax.tree.leaves(piped(*draw(0))[1]))


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize(("spec", "cell"), [(MeshSpec(stage=4), "stage4"),
                                            (MeshSpec(stage=2, sequence=2), "stage2_sequence2")],
                         ids=["stage4", "stage2_sequence2"])
def test_a_pipeline_whose_rows_no_axis_splits_computes_the_whole_stacks_step(spec, cell):
    """On four devices, four stages, or two beside a sequence axis of two,
    leave no mesh axis for the rows: every device holds all eight, so any
    microbatch count that divides them takes a share of every device's
    rows, and the pipeline runs, its loss and gradients on par with the whole stack's step against its
    float64 twin (check 1). The refusal of microbatches that miss a
    device read the first axis of the rows' spec, which is empty there, and
    raised IndexError instead (layout_parity's stage4 and stage2_sequence2
    rows on four GPUs; eight devices put the rest on data and never showed
    it)."""
    model = tiny(max_seq_len=16)
    variables = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 16), jnp.int32)))
    objective, four = LMObjective(model, 16), jax.devices()[:4]
    assert_as_exact(stepped(objective, variables, spec, microbatches=4, devices=four),
                    dew_path(stepped(objective, variables, MeshSpec(), devices=four)),
                    token_rows_draw(BATCH, 17, 0x57A), f"a pipeline over {cell}", seeds=PIPELINE_SEEDS[cell],
                    truth_fn=stepped_twin(model, variables, 16))


LIGHTNING_STACK = {"layer_types": ("lightning",) * 4, "kinds": {"lightning": {"mixer": {
    "class": "lightning_attention", "fields": {"num_hidden_layers": 4, "block_size": 4}}}}}
"""Four of MiniMax's lightning layers, each computing its heads' rates by its place in the stack
(`MixerBase.reads_depth`)."""


@mesh_lane
def test_a_pipeline_of_layers_reading_their_depth_trains_the_loss_of_the_plain_loop():
    """Two stages of two lightning layers over four microbatches, each layer reading its place in the stack
    (`LayerInputs.depth`, one index a layer every row shares, `[1, 1, layers]`), which every microbatch takes
    whole (`sharding.layered_parts`), where cutting it by rows reshaped its one row into four microbatches'
    and the trace raised (the train review of layer_scan's head); its loss and gradients on par with the
    plain loop's against its float64 twin (check 1), each stage's layers reading their own places."""
    model = tiny(max_seq_len=16, **LIGHTNING_STACK)
    variables = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 16), jnp.int32)))
    objective = LMObjective(model, 16)
    assert_as_exact(stepped(objective, variables, MeshSpec(fsdp=2, stage=2), microbatches=4),
                    dew_path(stepped(objective, variables, MeshSpec(fsdp=4))),
                    token_rows_draw(PIPELINED_ROWS, 17, 0xDE9), "a pipeline of layers reading their depth",
                    seeds=PIPELINE_SEEDS["depth"], truth_fn=stepped_twin(model, variables, 16))


LIGHTNING_RIME = {"layer_types": ("lightning",) * 2, "kinds": {"lightning": {"mixer": {
    "class": "lightning_attention", "fields": {"num_hidden_layers": 2, "block_size": 64}}}}}
"""Two of MiniMax's lightning layers in Rime's chunks of 64."""


def test_a_lightning_stacks_training_step_takes_rimes_backward_launches():
    """Two bf16 lightning layers of two heads 64 wide (`LIGHTNING_RIME`) as the stack stages them for an H100:
    one scanned run under a remat policy recomputing each block (`RematPolicy()`), its training step traced.
    Its heads' decays are constants of each layer's place in the stack (`lightning.LightningAttention`'s
    slopes), which no derivative reaches through the scan or the remat, so Rime's refusal of a decay a head's
    gradient (`recurrence_chunk._trains_decay`, ledger 21335) leaves the step on Rime's backward launches."""
    from dew.nn import programs
    from dew.nn.backbones.decoder_block import RematPolicy
    from dew.nn.kernels import generation

    model = tiny(num_layers=2, emb_features=128, num_heads=2, num_kv_heads=2, max_seq_len=128,
                 dtype="bfloat16", remat=RematPolicy(), **LIGHTNING_RIME)
    ids = jnp.zeros((2, 128), jnp.int32)
    params = nn.unbox(jax.eval_shape(lambda: model.init(jax.random.key(0), ids)))["params"]

    def loss(params, ids):
        return jnp.mean(jnp.asarray(model.apply({"params": params}, ids), jnp.float32))

    with generation.assumed("sm90"), generation.chosen(layer_scan="scanned"):
        program = jax.make_jaxpr(jax.grad(loss))(params, jax.ShapeDtypeStruct(ids.shape, ids.dtype))
    launched = {each.params["name"] for each in programs.equations(program.jaxpr)
                if each.primitive.name == "composite" and each.params["name"].startswith("rime.")}
    assert {"rime.recurrence_chunk_bwd_dq_dh", "rime.recurrence_chunk_bwd_wy_key"} <= launched, launched


GLM5_SCAN_SEEDS = 8
"""GLM-5-Next's scanned forward's declared draws of tokens for check 1 against the unrolled one's, sized by
`seeds_for` paired with the unrolled forward on the CPU."""

FUSED_DELTA_STACK = {"layer_types": ("linear_attention",) * 4, "kinds": {
    "linear_attention": {"mixer": {"class": "gated_delta_net", "fields": {
        "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 8,
        "linear_value_head_dim": 8, "linear_conv_kernel_dim": 4, "fused_in_proj": True}}}}}
"""Four gated delta nets on Qwen3-Next's fused projections at a tiny width: no attention layer, whose query a
rule giving the heads the stage axis places on it, which a stage's vmap refuses."""

PIPED_DELTA_SEEDS = 512
"""The piped delta nets' declared draws of token rows for check 1 against the plain step's, sized by
`seeds_for` paired with the plain step on the CPU (its sizing, run at each call, was three quarters of the
test's time)."""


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
    four, objective = jax.devices()[:4], LMObjective(model, 16)
    draw = token_rows_draw(BATCH, 17, 0x5EA)
    piped = stepped(objective, variables, MeshSpec(stage=2, sequence=2), microbatches=4, devices=four)
    plain = dew_path(stepped(objective, variables, MeshSpec(), devices=four))
    truth = stepped_twin(model, variables, 16)
    label = "delta nets piped over the sequence"
    with nn.logical_axis_rules((("activation_heads", "stage"), *DEFAULT_RULES)):
        assert_as_exact(piped, plain, draw, label, seeds=PIPED_DELTA_SEEDS, truth_fn=truth)


@pytest.mark.usefixtures("scanned_stacks")
def test_a_scanned_glm5_next_computes_its_unrolled_forward():
    """GLM-5-Next's first three layers (Kimi Delta Attention, a dense MLP,
    hyper-connections) scan as one run: the scanned forward is the
    unrolled one's (`unrolled`). XLA:CPU's XNNPACK matrix packer (at XLA's
    pinned 0a66ebb5) over-reads a zero matrix aliased as an all-zero-stride
    scalar view (ynnpack/subgraph/dot.cc:613-636, fixed in XNNPACK 0e7357e2):
    with the chunk loop's zero state fused there, the scan was off by 8.7,
    10.1 or NaN in about 60% of compilations (row 1701). Dew's zero state now
    reaches the loop materialized: 96 compilations ran right (jsf-1701). The scanned logits are on par
    with the unrolled ones over drawn tokens against the model's float64 twin's (check 1)."""
    loaded = Pretrained.load(FIXTURES / "glm5-next-tiny", dtype="float32", param_dtype="float32")
    model, variables = loaded.model, loaded.variables
    with jax.enable_x64(new_val=True):
        twin, wide = model.clone(dtype=jnp.float64), float64_held(variables)
    forward = unrolled(jax.jit(twin.apply))

    @as_given
    def truth(tokens):
        with jax.enable_x64(new_val=True), jax.default_device(jax.devices("cpu")[0]):
            return np.asarray(forward(wide, tokens))

    def draw(seed):
        return (np.random.default_rng([0x615, seed]).integers(1, 32, (2, 12)).astype(np.int32),)

    scanned, plain = jax.jit(model.apply), unrolled(jax.jit(model.apply))
    assert_as_exact(lambda tokens: scanned(variables, tokens),
                    dew_path(lambda tokens: plain(variables, tokens)), draw,
                    "GLM-5-Next's scanned forward", seeds=GLM5_SCAN_SEEDS, truth_fn=truth)


@attending("reference")
@pytest.mark.usefixtures("scanned_stacks")
def test_a_host_resident_key_sharing_stack_keeps_layer_states_through_cached_decoding():
    """A scanned stack whose later layers read the keys and values an earlier one provides, its
    layers in host memory, read by a caller that keeps every layer's output: decoding a prompt
    through its cache, it computes the resident stack's tokens and keeps the same layer outputs,
    the providers' writes carried out of the lifted scope that fetches them. No loop over layers of
    either stack, the ones that read an earlier layer's keys among them, works out the token's rotary
    angles again for each (row 19974)."""
    from dew.nn import programs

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

    def stepped(tree, cache, position):
        return model.apply({**tree, **cache}, tokens[:, position:position + 1], decode=True,
                           mutable=["cache"])[1]

    steps = [jax.make_jaxpr(functools.partial(stepped, tree, position=1))(stepped(tree, {}, 0))
             for tree in (on_host, variables)]
    loops = [programs.scan_body(each) for step in steps for each in programs.equations(step.jaxpr)
             if each.primitive is jax.lax.scan_p]
    worked = {each.primitive.name for loop in loops for each in programs.equations(loop.jaxpr)}
    assert loops and not {"cos", "sin"} & worked, worked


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
        return (np.random.default_rng(seed).integers(0, model.vocab_size, tokens.shape).astype(np.int32),)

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

    assert_as_exact(dew_fn, dew_path(reference_fn), draw, "host-resident scanned stack",
                    seeds=HOST_STACK_SEEDS,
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


STORES = ("stacked", "diloco", "whole")
"""The stores a trainer keeps its state in: its runs stacked by default (`decoder_stages.trained`), and on
its layers in a DiLoCo run (its groups' copies stack apart) and one keeping every layer whole
(`Layout(stage_local=False)`)."""


def _advanced(store: str) -> dict:
    """The fields of a `TrainerAdvanced` keeping its state in `store` (`STORES`)."""
    from dew.training import DiLoCo

    return {"stacked": {}, "diloco": {"diloco": DiLoCo(every=2)},
            "whole": {"layout": Layout(stage_local=False)}}[store]


@pytest.mark.parametrize("store", STORES)
def test_a_trainers_step_scans_its_decoders_runs_where_its_state_stores_them_stacked(store):
    """A trainer's state stores its decoder's runs of like layers stacked as their scan reads them where
    nothing names a layer scan (`decoder_stages.trained`), and its step scans them where they lie so
    (`decoder_stages.scanned`): it loops over its layers as a step naming the scan does, where the unrolled
    reference arm's loops over none. A state its run keeps on its layers (`STORES`) steps as the reference
    arm does, stacking none of its layers in its step (the default's head review: each step stacked them
    all, a 4-layer 2048-wide step's temporaries 575 MB against 284 MB stored stacked). A run's config naming
    the unrolled loop is refused (`dew.config.Diagnostics`)."""
    import optax
    from model_support import stacked

    from dew.config import Diagnostics
    from dew.kernels import Kernels
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.training import Trainer, TrainerAdvanced

    model = CausalTransformer(vocab_size=VOCAB, emb_features=32, num_layers=4, num_heads=2, mlp_features=64,
                              max_seq_len=SEQ_LEN + 1)
    batch = {"text": np.tile(np.arange(1, SEQ_LEN + 2, dtype=np.int32), (BATCH, 1))}

    def compiled(scope: bool | None = None) -> tuple[int, bool]:
        trainer = Trainer(LMObjective(model, SEQ_LEN), optax.sgd(0.1), key=jax.random.key(0),
                          mesh=MeshSpec(), advanced=TrainerAdvanced(**_advanced(store)))
        trainer.device_mesh = MeshSpec().build(jax.devices()[:1])
        with contextlib.nullcontext() if scope is None else stacked(scope):
            state = trainer._as_step(trainer.initial_state())
            trainer.compile(state, batch)
        return trainer.executable.as_text().count(" while("), "stages" in state.variables["params"]

    (default, held), (reference, laid) = compiled(), compiled(scope=False)
    if store == "stacked":
        (named, stacks) = compiled(scope=True)
        assert default > reference < named and held and stacks and not laid, (default, named, reference)
    else:
        assert default == reference and not held and not laid, (default, reference)
    with pytest.raises(ValueError):
        Diagnostics(kernels=Kernels(layer_scan="plain"))


def test_a_rollout_run_keeps_its_state_on_its_layers_and_a_call_follows_its_store():
    """A run sampling its rollouts from its state (`TrainerAdvanced.rollout`) keeps it on its layers, where
    a decode's scan of a stacked store copies every layer out of it for a kernel XLA has no FFI handler for
    (row 19991; the default's head review: its sampler read the trainer's stacked state). Within a trainer's
    scope a call follows the store it is bound to (`decoder_stages.scanned`): a store on its layers runs them
    apart, as outside it, and one stacked by stage or banked by run (`dew.inference.banks`) scans them."""
    import optax
    from model_support import stacked as scanned_named

    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.objectives.rl import GRPOObjective, RolloutScheduler
    from dew.sampling import Sampling
    from dew.training import Trainer, TrainerAdvanced
    from dew.training.distributed import trainer_scope

    model = CausalTransformer(vocab_size=VOCAB, emb_features=32, num_layers=4, num_heads=2, mlp_features=64,
                              max_seq_len=SEQ_LEN + 1)
    objective = GRPOObjective(model, SEQ_LEN)
    rollout = RolloutScheduler.sampled(objective, lambda text, record: float(len(text)), groups=2,
                                       max_new_tokens=4, sampling=Sampling(temperature=1.0))

    def stacks(given) -> bool:
        policy = Trainer(objective, optax.sgd(0.1), key=jax.random.key(0), mesh=MeshSpec(),
                         advanced=TrainerAdvanced(rollout=given))
        policy.device_mesh = MeshSpec().build(jax.devices()[:1])
        params = policy._as_step(policy.initial_state()).variables["params"]
        return any(key.key == "stages" for path, _ in jax.tree_util.tree_leaves_with_path(params)
                   for key in path if isinstance(key, jax.tree_util.DictKey))

    assert stacks(None) and not stacks(rollout)

    trainer = Trainer(LMObjective(model, SEQ_LEN), optax.sgd(0.1), key=jax.random.key(0), mesh=MeshSpec())
    trainer.device_mesh = MeshSpec().build(jax.devices()[:1])
    tokens = jnp.ones((2, SEQ_LEN), jnp.int32)
    variables = model.init(jax.random.key(0), tokens)
    stacked = trainer._as_step(trainer.initial_state()).variables
    with scanned_named(scanned=True):  # banked by run as a scan plans them (`HeldBanks.place`), read unnamed
        banked = HeldBanks(variables).place(model)

    def scans(store) -> int:
        return str(jax.make_jaxpr(lambda held: model.apply(held, tokens))(store)).count("scan[")

    outside = scans(variables)
    with trainer_scope(trainer):
        apart, over = scans(variables), [scans({"params": stacked["params"]}), scans(banked)]
    assert outside == apart == 0 < min(over), (outside, apart, over)


def test_a_decode_within_a_trainers_scope_lays_out_its_store_by_its_own_layout():
    """A decode's copy of a state on its layers (`TextGeneration.placed`, an in-fit preview's over a DiLoCo
    run's state) within a trainer's scope stacks none of its runs: its store laid out by the decode's own
    layout (`decoder_stages.decoding`), not by the trainer's default stacking of its state (the default's
    train review: such a preview stacked a whole copy of the weights)."""
    import optax

    from dew.inference import TextGeneration
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.sampling import Sampling
    from dew.training import Trainer
    from dew.training.distributed import trainer_scope

    model = CausalTransformer(vocab_size=VOCAB, emb_features=32, num_layers=4, num_heads=2, mlp_features=64,
                              max_seq_len=SEQ_LEN + 1)
    variables = model.init(jax.random.key(0), jnp.ones((2, SEQ_LEN), jnp.int32))
    trainer = Trainer(LMObjective(model, SEQ_LEN), optax.sgd(0.1), key=jax.random.key(0), mesh=MeshSpec())
    with trainer_scope(trainer):
        placed = TextGeneration(model, variables, sampling=Sampling(temperature=0.0)).placed
    names = {key.key for path, _ in jax.tree_util.tree_leaves_with_path(placed) for key in path
             if isinstance(key, jax.tree_util.DictKey)}
    assert "stages" not in names and {f"layers_{index}" for index in range(4)} <= names, sorted(names)


def test_a_trainers_stacked_state_resumes_a_checkpoint_on_its_layers_and_reads_back_by_layer(tmp_path):
    """A run under a trainer's default scan, its step's state holding its runs stacked
    (`decoder_stages.stored_scanned`), resumes a checkpoint a run saved on its layers (an unrolled run's, as
    every run saved before the default) and trains on as that run does, to two programs' rounding, the state
    it returns on its layers (`Trainer.stored`, what an export writes) that run's tree; and an unrolled run
    resumes the checkpoint it saves to the same state."""
    import optax
    from model_support import stacked
    from reference_error import assert_rows_near

    from dew.checkpoints import Checkpoints
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.training import Trainer

    model = CausalTransformer(vocab_size=VOCAB, emb_features=32, num_layers=4, num_heads=2, mlp_features=64,
                              max_seq_len=SEQ_LEN + 1, dtype="float32")
    batch = {"text": np.tile(np.arange(1, SEQ_LEN + 2, dtype=np.int32), (BATCH, 1))}

    def run(directory=None) -> Trainer:
        trainer = Trainer(LMObjective(model, SEQ_LEN), optax.sgd(0.1), key=jax.random.key(0), mesh=MeshSpec(),
                          checkpoints=None if directory is None else Checkpoints(str(directory)))
        trainer.device_mesh = MeshSpec().build(jax.devices()[:1])
        return trainer

    with stacked(scanned=False):
        run(tmp_path / "run").fit(batch, steps=1, checkpoint_every=1, log_every=100)
        laid = run().fit(batch, steps=2, log_every=100)
    resumed = run(tmp_path / "run")
    state = resumed.fit(batch, steps=2, resume="require", checkpoint_every=1, log_every=100)
    assert int(state.step) == 2 and "stages" in resumed._as_step(state).variables["params"]
    with stacked(scanned=False):
        back = run(tmp_path / "run").fit(batch, steps=2, resume="require", log_every=100)
    stored = state.variables["params"]
    for read in (laid, back):
        assert jax.tree.structure(stored) == jax.tree.structure(read.variables["params"])
        for (path, got), want in zip(jax.tree_util.tree_leaves_with_path(stored),
                                     jax.tree.leaves(read.variables["params"]), strict=True):
            assert_rows_near(np.atleast_2d(np.asarray(got)), np.atleast_2d(np.asarray(want)),
                             jax.tree_util.keystr(path), scaled=2.0 ** -14)


def _check_one_pass_grouping(tokens, x):
    """Row 21662: `_one_pass` reuses `spanned.first_pass_runs`, so `block_size=1` over alternating layers and
    `steps=1` (no offsets formed) leave their spans plain instead of forcing `SCANNED_SPAN`."""
    from dew.nn import programs
    from dew.nn.backbones import loop_gathering
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.pass_rules import ResidualReads, TimeReads

    for loop_cfg in (
        Loop(3, layers=(2, 6), step_norm=False,
             rule=ResidualReads(block_size=1, read_at=TimeReads(knots=3)), gathered=True),
        Loop(1, layers=(2, 6), step_norm=False,
             rule=ResidualReads(block_size=2, read_at=TimeReads(knots=3)), gathered=True),
    ):
        alt = CausalTransformer(
            vocab_size=VOCAB, emb_features=32, num_layers=6, num_heads=2, mlp_features=64,
            max_seq_len=SEQ_LEN + 1, dtype="bfloat16",
            layer_types=("linear_attention", "full_attention") * 3, loop=loop_cfg,
        )
        alt_vars = alt.init(jax.random.key(0), tokens)

        def check_plain(mod):
            traced = jax.make_jaxpr(
                lambda h: loop_gathering._one_pass(
                    mod, h, span=(2, 6), train=True,
                    inputs={"per_layer_input": None, "attention_metadata": None}, store={})
            )(x)
            assert not any(eq.primitive.name == "scan" for eq in programs.equations(traced.jaxpr))
            return x

        alt.apply(alt_vars, method=check_plain)


def _check_warmed_to_intercepted_gathered_reads(model, tokens):
    """Warm `loop_gathering._READS` on a 2-device FSDP gathered loop (narrowing FP32 masters to BF16), then
    verify a Flax `nn.intercept_methods` interceptor reading a matrix in FP32 bypasses `_READS` and receives
    FP32 from `_gathered_params` rather than a prematurely narrowed BF16 copy."""
    from jax.sharding import NamedSharding, PartitionSpec as P

    from dew.mesh import DEFAULT_RULES
    from dew.nn.backbones import loop_gathering
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.pass_rules import ResidualReads, TimeReads
    from dew.nn.sharding import boxed, boxed_axes, placing
    from dew.training import Layout, MeshSpec

    gathered_m = model.clone(
        num_layers=4, layer_types=("linear_attention", "full_attention") * 2,
        loop=Loop(3, layers=(0, 4), step_norm=False,
                  rule=ResidualReads(block_size=2, read_at=TimeReads(knots=3)), gathered=True),
    )
    variables = gathered_m.init(jax.random.key(0), tokens)
    mesh = MeshSpec(fsdp=2).build(jax.devices()[:2])
    layout = Layout(min_shard=1)
    axes = boxed_axes(variables)
    unboxed = nn.unbox(variables)
    with boxed(axes):
        sh = layout.shardings(mesh, unboxed)
    v_sh = jax.device_put(unboxed, sh)
    t_sh = jax.device_put(tokens, NamedSharding(mesh, P("fsdp", None)))
    loop_gathering._READS.clear()
    with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES), placing(layout), boxed(axes):
        jax.eval_shape(lambda v, t: gathered_m.apply(v, t, train=True), v_sh, t_sh)
        assert len(loop_gathering._READS) >= 1
        seen_dtypes: list[jnp.dtype] = []

        def read_master_fp32(next_fun, args, kwargs, context):
            out = next_fun(*args, **kwargs)
            if context.method_name == "__call__" and context.module.name == "q_proj":
                kernel = context.module.get_variable("params", "kernel")
                seen_dtypes.append(jnp.dtype(kernel.dtype))
                return out + (jnp.sum(kernel.astype(jnp.float32)) * 0.0).astype(out.dtype)
            return out

        with nn.intercept_methods(read_master_fp32):
            jax.eval_shape(lambda v, t: gathered_m.apply(v, t, train=True), v_sh, t_sh)
    assert len(seen_dtypes) >= 2 and all(dt == jnp.float32 for dt in seen_dtypes), seen_dtypes


@pytest.mark.mesh(devices=2)
def test_scanned_read_dtypes_parity_and_cached_residual_dtype():
    """`loop_gathering.read_dtypes` scans homogeneous `ResidualReads` spans via `SCANNED_SPAN` with exact
    `PassReads` parity against an unrolled pass, and `CausalTransformer.residual_dtype` caches under
    `generation.drawing()` across like layers while separating layer indices when `INTERCEPTED` is active."""
    from dew import _cache
    from dew.nn.backbones import causal_transformer, loop_gathering
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.kernels import generation
    from dew.nn.pass_rules import ResidualReads, TimeReads

    model = CausalTransformer(
        vocab_size=VOCAB, emb_features=32, num_layers=6, num_heads=2, mlp_features=64,
        max_seq_len=SEQ_LEN + 1, dtype="bfloat16",
        layer_types=("linear_attention", "full_attention") * 3,
        loop=Loop(3, layers=(2, 6), step_norm=False,
                  rule=ResidualReads(block_size=2, read_at=TimeReads(knots=3)), gathered=True),
    )
    tokens = jnp.ones((2, SEQ_LEN), jnp.int32)
    variables = model.init(jax.random.key(0), tokens)
    x = jnp.ones((2, SEQ_LEN, 32), jnp.bfloat16)

    def probe_both(mod):
        loop_gathering._READS.clear()
        scanned_reads = loop_gathering.read_dtypes(
            mod, x, {"per_layer_input": None, "attention_metadata": None}, span=(2, 6), train=True, store={})
        orig_one_pass = loop_gathering._one_pass
        try:
            loop_gathering._READS.clear()
            loop_gathering._one_pass = (
                lambda m, h, *, span, train, inputs, store: m.stack(
                    h, span=span, train=train, decode=False, kv_store=store, **inputs))
            unrolled_reads = loop_gathering.read_dtypes(
                mod, x, {"per_layer_input": None, "attention_metadata": None},
                span=(2, 6), train=True, store={})
        finally:
            loop_gathering._one_pass = orig_one_pass
        assert scanned_reads == unrolled_reads, (scanned_reads, unrolled_reads)

        causal_transformer._RESIDUAL_DTYPE.clear()
        eval_calls: list[bool] = []
        orig_eval = jax.eval_shape

        def counting_eval(*args, **kwargs):
            eval_calls.append(generation.draws())
            return orig_eval(*args, **kwargs)

        jax.eval_shape = counting_eval
        try:
            d2 = mod.residual_dtype(x, train=True, decode=False, per_layer_input=None, first=2)
            after_first = len(eval_calls)
            assert after_first >= 1 and all(eval_calls), eval_calls
            d4 = mod.residual_dtype(x, train=True, decode=False, per_layer_input=None, first=4)
            assert d2 == d4 and len(eval_calls) == after_first
            assert len(causal_transformer._RESIDUAL_DTYPE) == 1
            with _cache.INTERCEPTED(new_value=True):
                d2_int = mod.residual_dtype(x, train=True, decode=False, per_layer_input=None, first=2)
                after_int2 = len(eval_calls)
                d4_int = mod.residual_dtype(x, train=True, decode=False, per_layer_input=None, first=4)
                after_int4 = len(eval_calls)
                d4_int_hit = mod.residual_dtype(x, train=True, decode=False, per_layer_input=None, first=4)
            assert d2_int == d4_int == d4_int_hit == d2
            assert after_int2 > after_first and after_int4 > after_int2 and len(eval_calls) == after_int4
            assert len(causal_transformer._RESIDUAL_DTYPE) == 3 and all(eval_calls)
        finally:
            jax.eval_shape = orig_eval
        # Verify `_one_pass` scans via `SCANNED_SPAN` under default auto scan and stays plain (zero `scan`
        # equations) under `generation.chosen(layer_scan="plain")`, with identical `PassReads`.
        from dew.nn import programs

        auto_traced = jax.make_jaxpr(
            lambda h: loop_gathering._one_pass(
                mod, h, span=(2, 6), train=True,
                inputs={"per_layer_input": None, "attention_metadata": None}, store={})
        )(x)
        assert any(eq.primitive.name == "scan" for eq in programs.equations(auto_traced.jaxpr))
        with generation.chosen(layer_scan="plain"):
            plain_traced = jax.make_jaxpr(
                lambda h: loop_gathering._one_pass(
                    mod, h, span=(2, 6), train=True,
                    inputs={"per_layer_input": None, "attention_metadata": None}, store={})
            )(x)
            assert not any(eq.primitive.name == "scan" for eq in programs.equations(plain_traced.jaxpr))
            loop_gathering._READS.clear()
            plain_reads = loop_gathering.read_dtypes(
                mod, x, {"per_layer_input": None, "attention_metadata": None},
                span=(2, 6), train=True, store={})
        assert plain_reads == scanned_reads, (plain_reads, scanned_reads)
        # An external Flax `nn.intercept_methods` interceptor bypasses `_RESIDUAL_DTYPE` so it observes
        # every call and any dtype change rather than returning a stale cached dtype.
        intercepted_calls: list[str] = []

        def widen_layer(next_fun, args, kwargs, context):
            out = next_fun(*args, **kwargs)
            if context.method_name == "__call__" and context.module.name == "layers_2":
                intercepted_calls.append(context.module.name)
                return out.astype(jnp.float32)
            return out

        with nn.intercept_methods(widen_layer):
            d2_w1 = mod.residual_dtype(x, train=True, decode=False, per_layer_input=None, first=2)
            d2_w2 = mod.residual_dtype(x, train=True, decode=False, per_layer_input=None, first=2)
        assert d2_w1 == d2_w2 == jnp.float32 and len(intercepted_calls) == 2, (
            d2_w1, d2_w2, intercepted_calls)
        return x

    model.apply(variables, method=probe_both)
    _check_one_pass_grouping(tokens, x)
    _check_warmed_to_intercepted_gathered_reads(model, tokens)
    _check_write_control_read_dtypes(tokens, x)


def _check_write_control_read_dtypes(tokens, x):
    """`loop_gathering._one_pass` shares `looping.first_pass_prior_bank` so `write_control=True` passes
    `WriteSpec` and agrees with plain `PassReads` (row 21670)."""
    from dew.nn.backbones import loop_gathering
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.kernels import generation
    from dew.nn.pass_rules import ResidualReads, TimeReads

    wc_model = CausalTransformer(
        vocab_size=VOCAB, emb_features=32, num_layers=6, num_heads=2, mlp_features=64,
        max_seq_len=SEQ_LEN + 1, dtype="bfloat16",
        layer_types=("linear_attention", "full_attention") * 3,
        loop=Loop(3, layers=(2, 6), step_norm=False,
                  rule=ResidualReads(block_size=2, read_at=TimeReads(knots=3), write_control=True),
                  gathered=True),
    )
    wc_vars = wc_model.init(jax.random.key(1), tokens)

    def probe_wc(mod):
        loop_gathering._READS.clear()
        scanned_wc = loop_gathering.read_dtypes(
            mod, x, {"per_layer_input": None, "attention_metadata": None},
            span=(2, 6), train=True, store={})
        with generation.chosen(layer_scan="plain"):
            loop_gathering._READS.clear()
            plain_wc = loop_gathering.read_dtypes(
                mod, x, {"per_layer_input": None, "attention_metadata": None},
                span=(2, 6), train=True, store={})
        assert scanned_wc == plain_wc, (scanned_wc, plain_wc)
        return x

    wc_model.apply(wc_vars, method=probe_wc)
