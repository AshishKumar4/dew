"""What a layout keeps in pinned host memory, and what reads it back.

`Layout.host` changes where the optimizer state and the EMA copy live, not
what they hold: the step fetches them to the device, runs the update it
always ran, and writes them back. JAX 0.11.1 types memory spaces, so a field
left on the host would fail the first device op that touched it, and a field
fetched but not written back would land on the device; the memory kinds on
the state leaves are asserted for that reason.

`Layout.host_parameters` keeps the layer stack's parameter banks there
instead, which only generation reads: the stack fetches one layer at a time
as it reaches it, so the values are the resident run's exactly and the device
memory is one layer's, not the model's. Those tests assert bitwise equality
against the same banks placed on the device, because where an array sits is
not a numerical choice, and they read the compiled module's own memory-space
assignment rather than trusting the placement they asked for.

The CPU backend exposes `pinned_host` beside `device`, so the placement, the
checkpoint round trip and the resume run here as written. What the CPU
backend does not do is account for the two spaces separately, since it has
one; the byte accounting of an offload is a GPU measurement, taken with
tools/benchmark_host_offload.py.
"""

import dataclasses
import functools
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import BATCH, Counting, Features, Replaying, Spread, val_batches
from flax import linen as nn
from generation_support import COMPILES_ON_CPU
from jax.core import ShapedArray
from model_support import attending, float64_twin
from placement_parity import layouts_agree, x64
from process_support import run_pool
from reference_error import assert_as_exact, assert_rows_near
from selection_margins import MARGIN, top_margin

from dew.data.dataset import Loader
from dew.inference.banks import HeldBanks
from dew.nn.kv_cache import row_axis
from dew.registry import models
from dew.sampling.text import Sampling, generate
from dew.training import Checkpoints, Layout, MeshSpec, Trainer, TrainerAdvanced

DEVICE = Layout(min_shard=1, tolerance=1.0)
HOST = Layout(min_shard=1, tolerance=1.0, host=("opt_state", "ema"))
BANKS = Layout(min_shard=1, tolerance=1.0, host_parameters=("params/layers_*",))


def fit(layout, directory, steps, optimizer=None, advanced=None, **options):
    checkpoints = Checkpoints(str(directory), keep=3)
    # A validation pass needs a consumer, so the objective that scores
    # features stands in for the plain regression and a metric reads them.
    trainer = Trainer(Features(), optimizer or optax.adam(0.1), key=jax.random.key(0),
                      advanced=dataclasses.replace(advanced or TrainerAdvanced(), layout=layout),
                      checkpoints=checkpoints, **options)
    data = Loader(
        train=lambda partition: Counting(), val=lambda partition: val_batches()(), records=None, batch=BATCH
    )
    state = trainer.fit(data, steps=steps, log_every=1, eval_every=2, checkpoint_every=2,
                        metrics=(Spread([]),))
    checkpoints.wait()
    return state


def trained(layout, seed, steps, optimizer=None, advanced=None, **options):
    """`steps` updates of the affine model from the start `seed` draws, without evaluation or checkpoints:
    a check-1 arm's run (`layouts_agree`), in float64 where the process runs in it."""
    wide = x64()

    def stream(partition):
        def held(value):
            floating = np.issubdtype(np.asarray(value).dtype, np.floating)
            return np.asarray(value, np.float64) if wide and floating else value
        return (jax.tree.map(held, batch) for batch in Counting())

    trainer = Trainer(Features(), optimizer or optax.adam(0.1), key=jax.random.key(int(seed)),
                      advanced=dataclasses.replace(advanced or TrainerAdvanced(), layout=layout,
                                                   param_dtype="float64" if wide else None),
                      **options)
    return trainer.fit(Loader(train=stream, val=None, records=None, batch=BATCH), steps=steps,
                       log_every=steps)


def identical(left, right):
    return all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(
        jax.tree.leaves(left), jax.tree.leaves(right), strict=True))


def memory_kinds(tree):
    return {leaf.sharding.memory_kind for leaf in jax.tree.leaves(tree)}


def test_host_resident_state_trains_the_same_model(tmp_path):
    """A run whose optimizer state and average sit in host memory trains the model, moments and average
    the device-resident run trains, by check 1 over drawn starts, the device's run in float64 the truth."""
    layouts_agree(lambda layout, seed: trained(layout, seed, 4), lambda seed: (np.int32(seed),),
                  "four updates with the optimizer state and average in host memory", HOST, DEVICE)
    on_device = fit(DEVICE, tmp_path / "device", 4)
    on_host = fit(HOST, tmp_path / "host", 4)
    assert memory_kinds(on_host.ema) == {"pinned_host"}
    assert memory_kinds(on_host.variables) == memory_kinds(on_device.opt_state) == {"device"}
    # Its moments on the host, its update count, a value the run reads, on the device (`hosted`).
    assert {(leaf.ndim > 0, leaf.sharding.memory_kind) for leaf in jax.tree.leaves(on_host.opt_state)} == {
        (True, "pinned_host"), (False, "device")}


def test_a_scheduled_optimizer_keeps_its_rates_on_the_device_and_trains_as_the_resident_run():
    """A run of Dew's own optimizer under a cosine schedule, its optimizer state on the host: its rate,
    horizons and update counts stay on the device, which the run computes its reported rate on before its
    first step (`with_horizons`), and it trains the resident run's model exactly (row 15761: every leaf
    on the host, a GH200's run failed XLA's host offload, E1200, before step 0)."""
    from recording import RecordingTracker

    from dew.optim import Cosine, OptimConfig

    def run(layout, tracker=None):
        return trained(layout, 0, 4, tracker=tracker, optimizer=OptimConfig(
            lr=0.1, schedule=Cosine(warmup_steps=1)))

    log = RecordingTracker()
    with jax.set_mesh(MeshSpec().build(jax.devices())):
        on_host = run(HOST, log)
    on_device = run(DEVICE)
    # The pinned draw starts after validating the whole state. Planning and placing overlap,
    # and the allocator sees the finished draw before the fit dispatches its first update.
    started = next(report for _, report in log.scalars if "startup/result_seconds" in report)
    assert started["startup/start_overlapped"] == 1
    assert (started["startup/check_end_s"] <= started["startup/compile_begin_s"]
            <= started["startup/draw_begin_s"] < started["startup/draw_end_s"]
            <= started["startup/place_end_s"] <= started["startup/dispatch_begin_s"])
    scalars = [leaf for leaf in jax.tree.leaves(on_host.opt_state) if leaf.ndim == 0]
    assert scalars and memory_kinds(scalars) == {"device"}
    assert identical(on_host.variables, on_device.variables)
    assert identical(jax.device_get(on_host.opt_state), jax.device_get(on_device.opt_state))


@attending("reference")
def test_a_multimodal_commit_moves_one_bank_of_moments_for_like_vision_blocks(tmp_path):
    """A tower trains on an image and resumes from its checkpoint under the stored block names."""
    from bank_support import identical as same_arrays

    from dew.batch import under
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.backbones.decoder_stages import decoding, stacking, trained
    from dew.nn.backbones.layer_names import scanned_store, staged_runs, stored_layers
    from dew.nn.dense import QUANTIZATION
    from dew.nn.inputs import ModelInputs
    from dew.nn.multimodal import MultimodalTransformer
    from dew.nn.pass_rules import PassReads, ResidualReads
    from dew.nn.vision import Qwen35Projector, Qwen35Vision
    from dew.objectives.base import EMASpec
    from dew.objectives.lm import LMObjective
    from dew.quantization import InputQuantization

    vision = Qwen35Vision(depth=3, hidden_size=16, num_heads=2, intermediate_size=32,
                          patch_size=2, num_position_embeddings=4)
    model = MultimodalTransformer(CausalTransformer(num_layers=2, **SHAPE), vision,
                                  Qwen35Projector(16, 2, 64, 16), family="qwen3_5", image_token_id=1)
    inputs = ModelInputs(jnp.asarray([[2, 1, 3, 4]]), {"image_indices": jnp.asarray([[-1, 0, -1, -1]])},
                         {"pixel_values": jnp.arange(48, dtype=jnp.float32).reshape(1, 1, 3, 4, 4)})
    checkpoints = Checkpoints(str(tmp_path))

    def trainer(directory=checkpoints, selected=None):
        task = LMObjective(model, 3)
        if selected is not None:
            task.ema = EMASpec(optax.constant_schedule(.99), select=selected)
        return Trainer(task, optax.adamw(1e-3), key=jax.random.key(0), split=1,
                       mesh=MeshSpec().build(jax.devices()[:1]), checkpoints=directory,
                       advanced=TrainerAdvanced(layout=HOST))

    data = Loader(train=lambda _: iter([{"text": inputs}]), val=None, batch=1, records=1)
    whole = trainer().fit(data, steps=1, log_every=1, checkpoint_every=1)
    checkpoints.wait()
    run = trainer()
    state = run.place()[0]
    for moments, layered in zip(state.opt_state[0][1:], whole.opt_state[0][1:], strict=True):
        held = moments["tower"]
        blocks = [layered["tower"][f"blocks_{i}"] for i in range(vision.depth)]
        assert memory_kinds(held) == {"pinned_host"}
        assert len(jax.tree.leaves(layered["tower"])) - len(jax.tree.leaves(held)) == (
            (vision.depth - 1) * len(jax.tree.leaves(blocks[0])))
        assert all(any(np.asarray(leaf).any() for leaf in jax.tree.leaves(block)) for block in blocks)
    same_arrays(stored_layers(model, state.variables), whole.variables)
    same_arrays(run.stored(state).opt_state, whole.opt_state)
    # A partial average of the tower leaves the text decoder banked. It follows exactly
    # the chosen block through an update and a new trainer's restore.
    partial = Checkpoints(str(tmp_path / "ema"))
    following = functools.partial(trainer, partial, under("params", "tower", "blocks_2"))
    first = following()
    initial = first.initial_state()
    averaged = first.fit(data, steps=1, log_every=1, checkpoint_every=1)
    partial.wait()
    restored = following()
    resumed = restored.place()[0]
    assert "stages" in resumed.variables["params"]["language_model"]
    assert memory_kinds(resumed.ema) == {"pinned_host"}
    assert jax.tree.structure(averaged.ema) == jax.tree.structure(
        {"params": {"tower": {"blocks_2": averaged.variables["params"]["tower"]["blocks_2"]}}})
    same_arrays(restored.stored(resumed).ema, averaged.ema)
    _check_vision_average(averaged.ema, initial.ema, averaged.variables["params"]["tower"]["blocks_2"])
    # On one device a loop cannot gather over FSDP. Its prelude and tower still travel as banks.
    loop = Loop(2, layers=(2, 4), step_norm=False, rule=ResidualReads(1, PassReads(2)))
    looped = model.clone(language_model=CausalTransformer(num_layers=4, loop=loop, **SHAPE))
    host = Trainer(LMObjective(looped, 3), optax.adamw(1e-3), mesh=run.device_mesh,
                   advanced=TrainerAdvanced(layout=HOST))
    placed = host.place()[0]
    stored = host.stored(placed)
    for moments, layered in zip(placed.opt_state[0][1:], stored.opt_state[0][1:], strict=True):
        for field in ("tower", "language_model"):
            bank, layers = moments[field], layered[field]
            assert memory_kinds(bank) == {"pinned_host"}
            assert len(jax.tree.leaves(bank)) < len(jax.tree.leaves(layers))
            assert sum(x.size for x in jax.tree.leaves(bank)) == sum(x.size for x in jax.tree.leaves(layers))
    # An older store kept vision blocks apart beside the stacked text decoder. Loading reads
    # those paths under eval_shape, before any array is placed.
    mixed = {**state.variables, "params": {**state.variables["params"],
                                           "tower": whole.variables["params"]["tower"]}}
    layered = jax.eval_shape(functools.partial(stored_layers, model), mixed)
    assert jax.tree.structure(layered) == jax.tree.structure(whole.variables)
    # A decode borrows the caller's tower. During training, scales on different sites
    # distinguish otherwise identical blocks even when every block has a scale.
    with decoding(model, stacking(model, lent=True)):
        borrowed = scanned_store(model, whole.variables)
        assert all(given is kept for given, kept in zip(jax.tree.leaves(whole.variables["params"]["tower"]),
                                                       jax.tree.leaves(borrowed["params"]["tower"]),
                                                       strict=True))
    sites = tuple((f"tower/blocks_{i}/mlp/{projection}_proj", "fp8")
                  for i, projection in enumerate(("up", "down", "up")))
    scaled = {**whole.variables, QUANTIZATION: InputQuantization(sites=sites).declared()}
    with trained():
        made = staged_runs(model.stage_sites(scaled, 1), scaled)
        same_arrays(stored_layers(model, made), scaled)
    # The serial tower does not consume its gradients during the scan. The decoder still
    # reports the first nonfinite layer in its backward, or -1 for this finite update.
    from dew.distributed.batches import shard_batch

    resident = Trainer(LMObjective(model, 3), optax.adamw(1e-3), key=jax.random.key(0), split=1,
                       mesh=run.device_mesh, advanced=TrainerAdvanced(layout=DEVICE))
    start = resident.place()[0]
    batch = shard_batch(run.device_mesh, {"text": inputs})
    *_, committed = resident.compile(start, batch)(start, batch)
    assert committed is not None and committed.unfinite_layer is not None
    assert int(committed.unfinite_layer) == -1


def _check_vision_average(ema, initial, block):
    weight = np.float32(.99)
    for average, start, updated in zip(*map(jax.tree.leaves, (ema, initial, block)), strict=True):
        expected = weight * np.asarray(start) + (1 - weight) * np.asarray(updated)
        assert_rows_near(np.reshape(average, (1, -1)), np.reshape(expected, (1, -1)),
                         "averaged vision block", scaled=3 * np.finfo(np.float32).eps)


# --------------------------------------------------------------------------
# The layer stack's parameter banks in pinned host memory
# --------------------------------------------------------------------------

VOCAB = 32
PROMPT = 5
SHAPE = {"vocab_size": VOCAB, "emb_features": 16, "num_heads": 4, "num_kv_heads": 2,
             "mlp_features": 32, "max_seq_len": 16}

# Every layer kind whose parameters a bank has to hold and a fetched run has
# to read: the dense block, the routed one, the two mixers with a state of
# their own, and the sparse indexer beside the latent attention. The last
# three shapes are about the grouping instead: runs of unequal length, a
# stack of nothing but runs of one, and one run cut into banks by
# bank_layers.
SHAPES = {
    "dense": {"num_layers": 4},
    "narrow": {"num_layers": 8, "emb_features": 4, "num_heads": 1, "num_kv_heads": 1, "mlp_features": 8},
    "moe": {"num_layers": 4, "mixture": {"experts": 4, "top_k": 2, "bias": True}},
    "gated_delta_net": {"num_layers": 4, "layer_types": ("linear_attention",) * 4,
                            "kinds": {"linear_attention": {
                                "mixer": {"class": "gated_delta_net", "fields": {}}}}},
    "latent_attention": {"num_layers": 4, "mixer": {
        "class": "mla", "fields": {"kv_lora_rank": 16, "q_lora_rank": 16, "qk_rope_head_dim": 4,
        "qk_nope_head_dim": 4, "v_head_dim": 8}}},
    "indexed_latent_attention": {"num_layers": 4, "mixer": {
        "class": "mla", "fields": {"kv_lora_rank": 16, "q_lora_rank": 16, "qk_rope_head_dim": 4,
        "qk_nope_head_dim": 4, "v_head_dim": 8, "index_n_heads": 2, "index_head_dim": 8,
        "index_topk": 4}}},
    "untied_head": {"num_layers": 4, "tie_embeddings": False},
    "unequal_runs": {"num_layers": 5, "layer_types": (
        "full_attention", "sliding_attention", "sliding_attention", "sliding_attention",
        "full_attention"), "kinds": {"sliding_attention": {"window": 8}}},
    "runs_of_one": {"num_layers": 3, "layer_types": (
        "full_attention", "sliding_attention", "full_attention"),
        "kinds": {"sliding_attention": {"window": 8}}},
    "capped_banks": {"num_layers": 6, "bank_layers": 2},
}

HOST_SCAN_SEEDS = 32
"""The drawn prompts a fetched stack's logits are judged over against the plain loop's from float64
(check 1, `assert_as_exact`)."""


CODED_HEAD_SEEDS = 8
"""The drawn prompts a tied head over its table's codes is judged over against its decoded table's from
float64 (check 1): one function in two programs, whose errors pair draw by draw, at the fewest seeds
(`FEWEST_SEEDS`)."""


PROMPTS = [np.arange(1, 8, dtype=np.int32) % VOCAB, np.arange(3, 12, dtype=np.int32) % VOCAB]
"""Two prompts a host table's servers draw from (`drawn`)."""


def drawn(server, prompts) -> list[np.ndarray]:
    """What `server` draws, eight tokens from each of `prompts`."""
    tickets = [server.submit(prompt, 8, key=key) for key, prompt in enumerate(prompts)]
    server.run()
    return [np.asarray(ticket.result().tokens) for ticket in tickets]


def pair(**overrides):
    """The plain decoder, its banked twin, and the weights of both."""
    fields = {**SHAPE, **overrides}
    plain = models.build("causal_transformer", **fields)
    scanned = models.build("causal_transformer", **fields)
    tokens = jnp.asarray(
        np.random.default_rng(0).integers(1, VOCAB, size=(2, PROMPT)), jnp.int32)
    return plain, scanned, nn.unbox(jax.jit(plain.init)(jax.random.key(0), tokens)), tokens


def stores(scanned, variables, **kwargs):
    """The same weights banked twice: resident, and with the layers on the host."""
    return (HeldBanks(variables).place(scanned, layout=DEVICE, **kwargs),
            HeldBanks(variables).place(scanned, layout=BANKS, **kwargs))


CHECK1_SHARDS = {
    "test_a_host_resident_bank_scores_what_a_resident_bank_scores[gated_delta_net]": {"seeds": 32,
                                                                                     "per_task": 8},
}
"""The cells whose draws run as CI's map tasks (`check1_shards`), by node id: the gated delta net's fetched
stack, its resident banks and its plain loop over 32 draws took 136 s in one task in train 1190's CI, 8 a
task (row 11916)."""


def _scored_shapes() -> list:
    """`SHAPES`' names as parameters, each marked from `CHECK1_SHARDS` by its node id."""
    test = "test_a_host_resident_bank_scores_what_a_resident_bank_scores"
    marked = {name: [pytest.mark.check1_shards(**counts)] for name, counts in CHECK1_SHARDS.items()}
    return [pytest.param(shape, id=shape, marks=marked.get(f"{test}[{shape}]", []))
            for shape in sorted(SHAPES)]


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.parametrize("shape", _scored_shapes())
def test_a_host_resident_bank_scores_what_a_resident_bank_scores(shape):
    """The logits of a stack whose banks are in host memory, against the same
    banks on the device and against the plain loop.

    On par from float64 over drawn prompts (check 1) with the resident banks,
    whose program differs by the fetch's copies alone (another compiled HLO,
    so no common bits are promised), and with the plain loop: the scan
    reassociates where the loop does not, and the fetching adds nothing to it
    (row 3950: an absolute bound measured on one machine stood in for the
    check).
    """
    plain, scanned, variables, tokens = pair(**SHAPES[shape])
    resident, on_host = stores(scanned, variables)
    banks = [name for name in on_host["params"] if name.startswith("layers_")]
    assert memory_kinds({name: on_host["params"][name] for name in banks}) == {"pinned_host"}
    assert memory_kinds(resident["params"]) == {"device"}
    # The caller's weights are its own still, which the plain loop reads below.
    assert all(not leaf.is_deleted() for leaf in jax.tree.leaves(variables))
    with jax.enable_x64(new_val=True):
        wide = jax.tree.map(lambda leaf: jnp.asarray(leaf, jnp.float64), variables)
        truth = jax.jit(float64_twin(plain).apply)

    def draw(seed):
        return (np.random.default_rng(seed).integers(1, VOCAB, size=tokens.shape).astype(np.int32),)

    def wide_logits(drawn):
        with jax.enable_x64(new_val=True):
            return truth(wide, jnp.asarray(drawn))

    # The fetched stack called as a caller calls it, its host-resident banks fetched per call.
    assert_as_exact(lambda drawn: scanned.apply(on_host, jnp.asarray(drawn)),
                    jax.jit(lambda drawn: plain.apply(variables, drawn)), draw,
                    f"{shape}: a fetched stack's logits", seeds=HOST_SCAN_SEEDS, truth_fn=wide_logits,
                    also={"resident banks": lambda drawn: scanned.apply(resident, jnp.asarray(drawn))})


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.parametrize("shape", ["indexed_latent_attention"])
def test_a_host_resident_bank_decodes_through_the_cache_it_allocates(shape):
    """A prefill and greedy steps through a fetched stack: the same
    continuation as the resident banks on each row whose every step's choice
    is decided, at least one, its top logit clearing the next by the selection margin
    (`selection_margins.MARGIN`; the two compile two programs, whose
    rounding may pick another token at a near tie), out of a cache the
    fetched run allocated and wrote itself.

    The cache comes back out as the store holds the stack, each run's
    layers one bank under the run's name and a run of one per layer, the
    batch after a bank's layers and first elsewhere (`row_axis`): what a
    caller between two steps holds, which the next step reads and writes
    where it lies.
    """
    _, scanned, variables, tokens = pair(**SHAPES[shape])
    resident, on_host = stores(scanned, variables)
    greedy = Sampling(temperature=0.0)
    fetched = generate(scanned, on_host, tokens, 4, key=0, sampling=greedy).host()
    held = generate(scanned, resident, tokens, 4, key=0, sampling=greedy).host()
    # Each step's logits: the resident run's prompt and continuation read back whole, its last token aside.
    decisions = np.asarray(scanned.apply(resident, jnp.asarray(held.tokens[:, :-1])),
                           np.float64)[:, held.prompt_width - 1:]
    decided = np.all(top_margin(decisions, 1) > MARGIN, axis=-1)
    assert decided.any(), f"{shape}: no row's continuation is decided at every step"
    np.testing.assert_array_equal(fetched.tokens[decided], held.tokens[decided])

    cache = scanned.apply(on_host, 2, method="init_cache", mutable=["cache"])[1]["cache"]
    assert sorted(cache) == sorted(name for name in on_host["params"] if name.startswith("layers_"))
    assert memory_kinds(cache) == {"device"}
    assert {leaf.shape[row_axis(path)] for path, leaf in jax.tree_util.tree_leaves_with_path(cache)} == {2}


# --------------------------------------------------------------------------
# A real pool: sharded banks, in host memory, on more than one process
# --------------------------------------------------------------------------

WORKER = Path(__file__).with_name("host_banks_worker.py")


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.distributed
@pytest.mark.mesh
def test_a_pool_reads_its_own_shards_of_a_host_resident_bank(tmp_path):
    """Two real processes, a mesh split over fsdp and tensor, and the layer
    banks in pinned host memory.

    Each process holds the shards of the banks its own devices address and no
    others, fetches those to its own devices and issues the collectives the
    resident run issues: the logits and the greedy continuation are the
    resident placement's, bitwise, shard for shard. Then the pool writes a
    checkpoint and reads it back bank by bank onto the same placement.
    """
    reports = run_pool("banked", tmp_path / "pool", processes=2, script=WORKER, devices=2, fsdp_size=2,
                       tensor_size=2, bank_layers=2, run_dir=str(tmp_path / "run"))
    for report in reports:
        assert report["processes"] == 2 and report["devices"] == 4
        assert report["local_devices"] == 2
        assert report["banks"] == ["embed_tokens", "layers_0_1", "layers_2_3", "norm"]
        assert report["logits_equal"] and report["logits_difference"] == 0.0
        assert report["tokens_equal"]
        assert report["restored_equal"] and report["restored_difference"] == 0.0
        assert report["restored_is_trained"]
        banks = {path: value for path, value in report["host_placement"].items()
                 if "layers_" in path}
        assert {value["kind"] for value in banks.values()} == {"pinned_host"}
        assert {value["addressable"] for value in banks.values()} == {2}
        # The layer axis is whole in front of the spec the rules gave the
        # leaf, and the shard is smaller than the bank on at least one of the
        # parameter axes.
        assert all(value["axes"][:1] == [None] for value in banks.values())
        assert any(value["shard"] != value["shape"] for value in banks.values())


@attending("reference")
@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.parametrize("kind", ["root", "multimodal"])
def test_synthetic_banks_keep_namespace_values_across_bank_sizes(kind):
    from bank_support import SelectedReads, fixture, host_layout, identical, scores, unpack

    from dew.nn.multimodal import MultimodalTransformer
    from tools.benchmark_host_offload import SyntheticBanks

    model, variables, tokens, indices, media = fixture(kind)
    sites = model.bank_sites(variables)
    source = SyntheticBanks(HeldBanks(variables).shapes(), seed=17)
    resident = source.place(model, layout=DEVICE)
    selected = SelectedReads(source, sites)
    hosted = selected.place(model, layout=host_layout(sites[0]))
    identical(scores(model, hosted, tokens, indices, media),
              scores(model, resident, tokens, indices, media))
    one = (model.clone(language_model=model.language_model.clone(bank_layers=1))
           if isinstance(model, MultimodalTransformer) else model.clone(bank_layers=1))
    separate = source.place(one, layout=DEVICE)
    identical(unpack(separate, one.bank_sites(variables), source.shapes()),
              unpack(resident, sites, source.shapes()))


@pytest.mark.parametrize(("holding", "skip", "scaled"), [
    (False, None, False), (True, None, False), (True, optax.skip_not_finite, False),
    (False, None, True), (True, optax.skip_not_finite, True),
], ids=["plain", "holding", "skipping", "scaled", "scaled-skipping"])
def test_an_accumulating_steps_host_optimizer_state_moves_only_in_its_commits_branch(holding, skip, scaled):
    """A causal decoder's step of four microbatches an update, its Adam state on the host, compiled ahead for
    one compile-only H100, plain, held back two updates at a time (`optax.MultiSteps`, taken whole or not on
    its new state finite) or under a dynamic loss scale (its committed state's first leaf not finite read):
    every move of the moments between host and device (XLA's copy-start) is inside the branch of the
    conditional that commits, none in the program a microbatch that commits nothing runs (row 15785:
    every microstep fetched and stored the whole optimizer state)."""
    import collections
    import itertools

    from test_compile_ahead import gpus

    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.objectives.lm import LMObjective
    from dew.telemetry import hlo
    from dew.training import MeshSpec
    from dew.training.ahead import compile_ahead

    seq, rows, vocab = 256, 8, 4096
    model = CausalTransformer(vocab_size=vocab, emb_features=256, num_heads=4, mlp_features=1024,
                              num_layers=2, max_seq_len=seq)
    optimizer = optax.adam(1e-3)
    if holding:
        optimizer = optax.MultiSteps(optimizer, 2, should_skip_update_fn=skip).gradient_transformation()
    trainer = Trainer(LMObjective(model, seq_len=seq), optimizer, key=jax.random.key(0), split=4,
                      mesh=MeshSpec().build(gpus("sm90", 1)),
                      advanced=TrainerAdvanced(layout=HOST, dynamic_scale=scaled))
    compile_ahead(trainer, {"text": (np.arange(rows * (seq + 1)).reshape(rows, seq + 1) * 7 % vocab
                                     ).astype(np.int32)})
    module = hlo.walk(trainer.executable.runtime_executable().hlo_modules()[0])
    # A held optimizer can choose between updating and skipping *inside* a commit. Check the
    # complete call tree of a noncommitting microbatch, including its conditional's false branch.
    moving = set()
    for computation in module.computations:
        for instruction in computation.instructions:
            calls = instruction.called_computation_ids
            if computation.id == module.entry_computation_id and instruction.opcode == "conditional":
                calls = calls[1:]
            if instruction.opcode == "copy-start" or moving.intersection(calls):
                moving.add(computation.id)
    assert moving and module.entry_computation_id not in moving
    if holding or scaled:
        # The transaction must not keep the whole optimizer on device until it can decide
        # whether to accept the candidate, even under both loss scaling and a skip condition.
        from dew.telemetry.instrumentation import array_bytes
        from dew.training.live_buffers import assignment_of

        buffers = assignment_of(trainer.executable).intervals()
        assert buffers is not None
        copied = {op.name for op in hlo.instructions(module) if op.opcode == "copy-start"
                  and op.proto.shape.tuple_shapes[1].layout.memory_space}
        changes = collections.Counter()
        for item in buffers:
            if item.kind == "temporary" and item.instruction in copied and item.charged:
                changes[item.timeline, item.start] += item.bytes
                changes[item.timeline, item.end] -= item.bytes
        peak = max(itertools.accumulate(changes[point] for point in sorted(changes)))
        pinned = sum(array_bytes(op.proto.shape) for op in hlo.instructions(module)
                     if op.entry and op.opcode == "parameter" and op.proto.shape.layout.memory_space)
        assert 0 < peak < pinned


def test_a_held_back_update_with_an_infinite_injected_bound_on_the_host_trains_as_on_the_device():
    """An optimizer held back two updates at a time (`optax.MultiSteps`) behind a clip whose injected bound
    is infinite, a legal control value (`checked` reads past it), its state on the host: its updates are
    taken, not rejected as not finite, and it trains the resident run's model exactly (review of row
    15785: the host fields' finiteness read raw rejected every attempt)."""
    import math

    def optimizer():
        return optax.MultiSteps(optax.chain(optax.inject_hyperparams(optax.clip)(max_delta=math.inf),
                                            optax.adam(0.1)), 2)

    on_host, on_device = (trained(layout, 0, 4, optimizer=optimizer().gradient_transformation())
                          for layout in (HOST, DEVICE))
    # Four steps, every second applying the update held back.
    assert int(on_host.updates) == int(on_device.updates) == 2, (on_host.updates, on_device.updates)
    assert identical(on_host.variables, on_device.variables)

    # Reject one nonfinite candidate moment after the finite first hold. The old moments,
    # held gradients, clocks and EMA must all survive the failed second input.
    multi = optimizer()

    def broken(gradient, state, params=None):
        updates, new = multi.update(gradient, state, params)
        leaves, tree = jax.tree.flatten(new.acc_grads)
        leaves[-1] = jnp.where(new.gradient_step > 0, jnp.nan, leaves[-1])
        return updates, new._replace(acc_grads=tree.unflatten(leaves))

    batch = next(Counting())
    for layout, scaled in ((HOST, False), (HOST, True), (DEVICE, True)):
        run = Trainer(Features(), optax.GradientTransformation(multi.init, broken), key=jax.random.key(0),
                      advanced=TrainerAdvanced(layout=layout, dynamic_scale=scaled), split=1)
        current = run.place()[0]
        step = run.compile(current, batch)
        current, _, _, finite, *_ = step(current, batch)
        assert bool(finite)
        saved = current.opt_state, current.variables, current.ema, current.updates
        before = jax.tree.map(lambda x: jax.device_put(x, x.sharding, may_alias=False), saved)
        after, _, _, finite, *_ = step(current, batch)
        assert not bool(finite)
        assert identical(before, (after.opt_state, after.variables, after.ema, after.updates))


TABLES = {"engram": {}, "per-layer embedding": {"ple_conv_kernel_size": 2, "table_parts": 2},
          "two engrams": {"layer_ids": (1, 2), "num_embeddings": (168, 240)}}
"""The lookup layers whose tables a layout may keep on the host: one table whole, one in two parts, and two
layers' of their own sizes, which no scanned run stacks."""


def looked_up_model(kind: str, dtype="float32", **options):
    """A decoder of three layers whose second looks n-grams up in a table of its own (and its third, where
    `kind` names two), built with `options` beside (a `loop`), its weights, those with the tables alone in
    host memory, as `Layout.host_parameters` names them, and the tables' paths."""
    from flax.traverse_util import flatten_dict, path_aware_map

    from dew.nn.engram import Engram
    from dew.nn.hyper_connections import HyperConnections

    lookup = Engram(**{"layer_ids": (1,), "num_embeddings": (168,), "max_ngram_size": 3, "vocab_size": VOCAB,
                       "n_heads": 2, "head_dim": 4, "compressed_vocab_size": VOCAB, **TABLES[kind]})
    model = models.build("causal_transformer", vocab_size=VOCAB, emb_features=16, num_layers=3, num_heads=2,
                         mlp_features=32, max_seq_len=32, dtype=dtype, engram=lookup,
                         hyper_connections=HyperConnections(hc_mult=2, head="weighted"), **options)
    variables = nn.unbox(jax.jit(model.init)(jax.random.key(0), jnp.zeros((1, 4), jnp.int32)))
    tables = [path for path in flatten_dict(variables["params"])
              if "engram" in path and path[-1] == "embedding"]
    assert len(tables) == len(lookup.layer_ids)

    def placed(path, leaf):
        return leaf if path not in tables else jax.device_put(
            leaf, leaf.sharding.with_memory_kind("pinned_host"))

    return model, variables, {**variables, "params": path_aware_map(placed, variables["params"])}, tables


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.parametrize("kind", list(TABLES))
def test_a_lookup_table_kept_on_the_host_serves_as_one_on_the_device_its_touched_rows_alone_crossing(kind):
    """A server whose decoder's n-gram table its layout keeps in host memory (row 19339: the table lay on the
    device whole, and named there its layer copied it whole each step): each request draws what it draws over
    a table on the device; its other weights lie packed and banked as that server's do; the step brings no
    array of the table's rows to the device; and a reload of a caller's device weights keeps the table where
    it was, the requests after it drawing by the new one."""
    from flax.traverse_util import flatten_dict

    from dew.inference import TextGeneration
    from dew.inference.serving import Server
    from dew.nn import programs

    model, variables, hosted, tables = looked_up_model(kind)
    weights = flatten_dict(variables["params"])
    entries = min(np.size(weights[table]) for table in tables)
    greedy = Sampling(temperature=0.0)
    resident, served = (Server.from_task(TextGeneration(model, held, sampling=greedy), slots=2, capacity=32)
                        for held in (variables, hosted))

    def kinds(server):
        return {jax.tree_util.keystr(path): leaf.sharding.memory_kind
                for path, leaf in jax.tree_util.tree_leaves_with_path(server.variables)}

    before = drawn(resident, PROMPTS)
    for mine, theirs in zip(drawn(served, PROMPTS), before, strict=True):
        np.testing.assert_array_equal(mine, theirs)
    on_host = [path for path, kept in kinds(served).items() if kept == "pinned_host"]
    assert kinds(served).keys() == kinds(resident).keys() and len(on_host) == len(tables), on_host

    tokens = jnp.asarray(PROMPTS[0])[None]
    traced = jax.make_jaxpr(model.apply)(hosted, tokens)
    moved = [eq.outvars[0].aval for eq in programs.equations(traced.jaxpr)
             if eq.primitive.name == "device_put"]
    crossed = [aval.size for aval in moved if isinstance(aval, ShapedArray)
               and aval.memory_space is jax.memory.Space.Device]
    assert crossed and max(crossed) < entries, crossed

    fresh = {**variables, "params": jax.tree.map(lambda leaf: jnp.roll(leaf, 1, axis=0), variables["params"])}
    for server in (resident, served):
        server.reload(fresh)
    after = drawn(resident, PROMPTS)
    for mine, theirs in zip(drawn(served, PROMPTS), after, strict=True):
        np.testing.assert_array_equal(mine, theirs)
    assert [path for path, kept in kinds(served).items() if kept == "pinned_host"] == on_host
    assert any(not np.array_equal(new, old) for new, old in zip(after, before, strict=True))


def test_a_residual_read_training_pass_leaves_a_layers_lookup_table_in_host_memory():
    """A loop whose passes read their residuals, its layers in host memory and one of them looking n-grams
    up in a frozen table there, differentiated as a training step differentiates it (row 19419: each
    training pass brought the table to the device whole with its layer): no array of the table's entries
    crosses to the device, and its gradient is the one over weights on the device."""
    from flax.traverse_util import flatten_dict, path_aware_map, unflatten_dict

    from dew.nn import programs
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.pass_rules import ResidualReads, TimeReads

    loop = Loop(2, layers=(0, 3), step_norm=False, rule=ResidualReads(1, TimeReads(3)))
    model, variables, _, (table,) = looked_up_model("engram", loop=loop)
    def placed(path, leaf):
        held = str(path[0]).startswith("layers_")
        return jax.device_put(leaf, leaf.sharding.with_memory_kind("pinned_host")) if held else leaf

    hosted = path_aware_map(placed, variables["params"])
    tokens = jnp.arange(8, dtype=jnp.int32)[None] % VOCAB

    def loss(trained, frozen):
        params = unflatten_dict({**flatten_dict(frozen), **flatten_dict(trained)})
        return jnp.sum(model.apply({**variables, "params": params}, tokens, train=True) ** 2)

    def split(params):
        flat = flatten_dict(params)
        return ({path: leaf for path, leaf in flat.items() if path != table},
                {path: leaf for path, leaf in flat.items() if path == table})

    def gradient(params):
        trained, frozen = (unflatten_dict(part) for part in split(params))
        return jax.grad(loss)(trained, frozen)

    traced = jax.make_jaxpr(gradient)(hosted)
    crossed = {eq.outvars[0].aval.shape for eq in programs.equations(traced.jaxpr)
               if eq.primitive.name == "device_put" and isinstance(eq.outvars[0].aval, ShapedArray)
               and eq.outvars[0].aval.memory_space is jax.memory.Space.Device}
    # Its layers' other weights cross as each pass reads them; the table's rows alone.
    assert crossed and np.shape(flatten_dict(variables["params"])[table]) not in crossed, crossed
    # Its gradient the resident one's, but for the order the fetched passes sum their rows in.
    mine, theirs = (gradient(held) for held in (hosted, variables["params"]))
    for got, want in zip(jax.tree.leaves(mine), jax.tree.leaves(theirs), strict=True):
        assert_rows_near(np.reshape(got, (1, -1)), np.reshape(want, (1, -1)), "residual-read gradient",
                         scaled=1e-5)


def fit_three_steps(objective, layout: Layout, checkpoints: Checkpoints | None = None,
                    devices: int | None = None, rows: int | None = None, optimizer=None,
                    accumulation: int = 1, diloco=None, **options):
    """`objective` trained three steps of `optimizer` (SGD where None) on `rows` rows (a row a device where
    None) of fixed tokens, each update of `accumulation` microbatches, placed by `layout` over `devices`
    devices split by fsdp (every device where None), saving into `checkpoints` where given, `options` the
    fit's."""
    rows = (jax.device_count() if devices is None else devices) if rows is None else rows
    tokens = (np.arange(8 * rows).reshape(rows, 8) % VOCAB).astype(np.int32)
    data = Loader(train=lambda partition: Replaying(lambda _: {"text": tokens}),
                  val=None, records=rows, batch=rows)
    mesh = MeshSpec() if devices is None else MeshSpec(fsdp=devices).build(jax.devices()[:devices])
    trainer = Trainer(objective, optimizer or optax.sgd(0.1), key=jax.random.key(3), checkpoints=checkpoints,
                      mesh=mesh, accumulation=accumulation,
                      advanced=TrainerAdvanced(layout=layout, diloco=diloco))
    start = int(options["state"].step) if "state" in options else 0
    return trainer.fit(data, steps=options.pop("steps", start + 3), log_every=3, **options)


def frozen_engram_run(*, coded=False):
    """A LoRA run over `looked_up_model`'s engram decoder, its n-gram table of 168 rows frozen, and the
    layout that keeps that table in host memory, by its path."""
    from dew.batch import FROZEN
    from dew.lora import LoRA
    from dew.nn.dense import QUANTIZATION
    from dew.objectives.lm import LMObjective
    from dew.quantization import coded_tables

    model, variables, _, tables = looked_up_model("engram")
    adapter = LoRA(rank=2, modules=("q_proj",)).apply(model, variables, key=0)
    held = (coded_tables(adapter.variables, sites=("/".join(tables[0][:-1]),)) if coded
            else adapter.variables)
    table = (QUANTIZATION if coded else FROZEN, *tables[0])
    layout = dataclasses.replace(DEVICE, host_parameters=("/".join(table),))
    return LMObjective(adapter.model, 7, variables=held, ema_decay=None), layout, table


def held_split(tree, table, rows: int, own: np.ndarray):
    """Assert `tree` holds `table` in host memory, `rows` of it split over its devices, its own rows `own`
    and zeros past them."""
    from flax.traverse_util import flatten_dict

    held = flatten_dict(tree)[table]
    assert isinstance(held, jax.Array)
    assert held.shape[0] == rows and held.sharding.memory_kind == "pinned_host", held.sharding
    split = rows // len(held.sharding.device_set)
    assert {shard.data.shape[0] for shard in held.addressable_shards} == {split}
    np.testing.assert_array_equal(np.asarray(held)[:len(own)], own)
    assert not np.asarray(held)[len(own):].any()


@pytest.mark.mesh
def test_a_host_table_its_devices_do_not_divide_is_held_split_and_restored_onto_another_count(tmp_path):
    """A LoRA run whose frozen n-gram table of 168 rows its layout keeps in host memory, its vocabulary split
    over five devices that do not divide it (row 19475: the table lay whole on every host): its placement
    holds the table split, padded with zero rows to 170, 34 a device; it trains as the run with the table on
    the device does; its checkpoint states the table's own 168 rows; a resume of it on four devices holds
    the table's own rows split there, the run it saved; and a read of its variables onto the devices holds
    the table's own rows."""
    from flax.traverse_util import flatten_dict

    objective, layout, table = frozen_engram_run()
    resident = fit_three_steps(objective, DEVICE, devices=5, rows=40)
    hosted = fit_three_steps(objective, layout, Checkpoints(str(tmp_path / "run")), 5, 40, checkpoint_every=3)
    own = np.asarray(flatten_dict(resident.variables)[table])
    held_split(hosted.variables, table, 170, own)
    assert identical(hosted.variables["params"], resident.variables["params"])
    assert np.shape(flatten_dict(Checkpoints(str(tmp_path / "run")).stored()["variables"])[table])[0] == 168
    resumed = fit_three_steps(objective, layout, Checkpoints(str(tmp_path / "run")), 4, 40, resume="require")
    held_split(resumed.variables, table, 168, own)
    assert identical(resumed.variables["params"], hosted.variables["params"])
    # A read of the step's variables onto a layout of the devices holds the table's own rows.
    read = Checkpoints(str(tmp_path / "run")).variables(mesh=MeshSpec(fsdp=4).build(jax.devices()[:4]),
                                                        layout=DEVICE)
    np.testing.assert_array_equal(np.asarray(flatten_dict(read)[table]), own)
    # A direct handoff has no checkpoint metadata. Execute the next update, so Flax reads
    # the supplied table against the four-device layout as well as the draw.
    snapshot = jax.device_get(hosted)
    unruled_input = jax.tree.map(lambda leaf: leaf.copy() if isinstance(leaf, jax.Array) else leaf, snapshot)
    continued = fit_three_steps(objective, layout, devices=4, rows=40, state=hosted)
    assert int(continued.step) == 6
    held_split(continued.variables, table, 168, own)
    restored = fit_three_steps(objective, layout, devices=4, rows=40, state=snapshot)
    assert identical(restored.variables, continued.variables)
    unruled = fit_three_steps(objective, dataclasses.replace(layout, rules=()), devices=4, rows=40,
                               state=unruled_input)
    held_split(unruled.variables, table, 168, own)
    assert int(unruled.updates) == int(continued.updates)


@pytest.mark.mesh(devices=5)
def test_a_placed_state_saved_outside_its_trainer_records_its_host_tables_own_rows(tmp_path):
    """A state placed with a host table its five devices hold padded past its own 168 rows to 170 (row 19475),
    saved by `Checkpoints.save` outside its trainer (row 20766: a direct save recorded no own rows, so the
    step read as a table of 170): its checkpoint states the table's own rows, a read of its variables holds
    them, and a resume of it on four devices holds them split there."""
    from flax.traverse_util import flatten_dict

    objective, layout, table = frozen_engram_run()
    run = Trainer(objective, optax.sgd(0.1), key=3, advanced=TrainerAdvanced(layout=layout),
                  mesh=MeshSpec(fsdp=5).build(jax.devices()[:5]))
    placed = run.place()[0]
    own = np.asarray(flatten_dict(run.stored(placed).variables)[table])
    assert own.shape[0] == 168
    held_split(placed.variables, table, 170, own)
    checkpoints = Checkpoints(str(tmp_path / "direct"))
    checkpoints.save(0, placed)
    checkpoints.wait()
    stored = Checkpoints(str(tmp_path / "direct")).stored()
    assert np.shape(flatten_dict(stored["variables"])[table])[0] == 168
    read = Checkpoints(str(tmp_path / "direct")).variables(mesh=MeshSpec(fsdp=4).build(jax.devices()[:4]),
                                                           layout=DEVICE)
    np.testing.assert_array_equal(np.asarray(flatten_dict(read)[table]), own)
    restored = Trainer(objective, optax.sgd(0.1), key=3, advanced=TrainerAdvanced(layout=layout),
                       mesh=MeshSpec(fsdp=4).build(jax.devices()[:4]),
                       checkpoints=Checkpoints(str(tmp_path / "direct"))).place()[0]
    held_split(restored.variables, table, 168, own)


@pytest.mark.mesh(devices=5)
@pytest.mark.parametrize("coded", [False, True], ids=["dense", "coded"])
def test_a_direct_restore_uses_the_saved_steps_rows_when_its_frozen_store_lies_elsewhere(tmp_path, coded):
    from dew.batch import at_path, placed_at

    objective, layout, table = frozen_engram_run(coded=coded)
    checkpoints = Checkpoints(str(tmp_path / "frozen"))
    train = functools.partial(fit_three_steps, objective, layout, checkpoints, rows=40, checkpoint_every=3)
    first = train(devices=4)
    second = train(devices=5, steps=6, resume="require")
    restored, _ = checkpoints.restore(second, 6)
    own = at_path(first.variables, table)
    if not coded:
        held_split(restored.variables, table, 170, np.asarray(own))
    assert identical(restored.variables, second.variables)
    # The same step as written before physical extents were recorded.
    path = tmp_path / "frozen" / "6" / "_CHECKPOINT_METADATA"
    record = json.loads(path.read_text())
    for entry in record["custom_metadata"]["held"]:
        del entry["held"]
    path.write_text(json.dumps(record))
    legacy = Checkpoints(str(tmp_path / "frozen"))
    assert identical(legacy.restore(second, 6)[0].variables, second.variables)
    mesh = MeshSpec(fsdp=5).build(jax.devices()[:5])
    if coded:
        for hosted, resident in (("codes", "scales"), ("scales", "codes")):
            mixed = dataclasses.replace(layout, host_parameters=("/".join((*table, hosted)),))
            placed = Trainer(objective, optax.sgd(0.1), key=3, advanced=TrainerAdvanced(layout=mixed),
                             mesh=mesh, checkpoints=legacy).place()[0]
            read = legacy.restore(placed, 6)[0]
            assert identical(read.variables, second.variables)
            planes = at_path(read.variables, table)
            held_split({hosted: getattr(planes, hosted)}, (hosted,), 170, np.asarray(getattr(own, hosted)))
            assert getattr(planes, resident).sharding.memory_kind == "device"
            # A mapping requesting the same paths reads the same two planes even
            # though their container differs from the checkpoint's CodedRows.
            fields = {key: getattr(planes, key) for key in (resident, hosted)}
            mapped, _ = legacy.restore({"variables": placed_at(placed.variables, table, fields)}, 6)
            for key, value in fields.items():
                plane = at_path(mapped["variables"], (*table, key))
                assert isinstance(plane, jax.Array) and plane.sharding == value.sharding
                np.testing.assert_array_equal(plane, value)
            partial, _ = legacy.restore({"variables": placed_at({}, table, {resident: fields[resident]})}, 6)
            selected = at_path(partial["variables"], (*table, resident))
            assert isinstance(selected, jax.Array) and selected.sharding == fields[resident].sharding
            np.testing.assert_array_equal(selected, fields[resident])
            changed = dataclasses.replace(planes, **{resident: getattr(own, resident)})
            wrong = placed_at(placed.variables, table, changed)
            with pytest.raises(ValueError):
                legacy.restore(dataclasses.replace(placed, variables=wrong), 6)
            fields[resident] = getattr(own, resident)
            with pytest.raises(ValueError):
                legacy.restore({"variables": placed_at({}, table, fields)}, 6)
        return
    # A layout can replicate a frozen table after sizing it for this mesh's
    # vocabulary rule. The legacy step did not record that physical extent.
    whole = dataclasses.replace(layout, frozen_whole=True)
    trainer = Trainer(objective, optax.sgd(0.1), key=3, advanced=TrainerAdvanced(layout=whole),
                      mesh=mesh, checkpoints=legacy)
    replicated = trainer.place()[0]
    assert identical(legacy.restore(replicated, 6)[0].variables, second.variables)
    active = at_path(replicated.variables, table)
    assert isinstance(active, jax.Array) and active.sharding.is_fully_replicated
    larger = jax.ShapeDtypeStruct((175, *active.shape[1:]), active.dtype, sharding=active.sharding)
    with pytest.raises(ValueError):
        legacy.restore(dataclasses.replace(replicated, variables=placed_at(replicated.variables, table,
                                                                          larger)), 6)


def test_a_prefix_stores_name_of_a_host_table_is_that_of_its_own_rows_however_many_devices_pad_it():
    """The name a prefix store keeps a server's pages under (`store_identity`) over the weights of a decoder
    whose n-gram table lies in host memory, padded past its own 168 rows to five devices' 170, as a server
    holds it (row 19475), and over the same weights at its own rows: one name, so pools of either size share
    the store; and another where a row of its own differs."""
    from flax.traverse_util import flatten_dict, unflatten_dict

    from dew.distributed.held_rows import NO_TABLES, HeldRows
    from dew.inference.prefix_store import store_identity
    from dew.nn.progress import END

    model, _, hosted, (table,) = looked_up_model("engram")
    flat = flatten_dict(hosted["params"])
    own = flat[table]
    assert isinstance(own, jax.Array)

    def named(rows, tables=NO_TABLES):
        variables = {**hosted, "params": unflatten_dict({**flat, table: jax.device_put(rows, own.sharding)})}
        return store_identity(model, variables, {}, progress=END, prng=None, lookahead=0,
                              devices=jax.devices(), alone=True, tables=tables)

    padded = HeldRows(((("params", *table), 0, own.shape[0], own.shape[0] + 2),))
    assert named(jnp.pad(own, ((0, 2), (0, 0))), padded) == named(own)
    assert named(own.at[0].add(1.0)) != named(own)


@pytest.mark.mesh
def test_a_checkpoint_of_a_host_table_at_its_own_rows_restores_onto_a_placement_that_pads_it(tmp_path):
    """A checkpoint written before a host table's placement padded it (row 19475: a run on the devices, its
    frozen table at its own 168 rows, no record of them) resumes onto five devices that pad the table to 170:
    the resume holds the table split, its own rows as written and zeros past them, and the run it saved."""
    from flax.traverse_util import flatten_dict

    objective, layout, table = frozen_engram_run()
    run = str(tmp_path / "run")
    written = fit_three_steps(objective, DEVICE, Checkpoints(run), 5, 40, checkpoint_every=3)
    own = np.asarray(flatten_dict(written.variables)[table])
    assert own.shape[0] == 168
    resumed = fit_three_steps(objective, layout, Checkpoints(run), 5, 40, resume="require")
    held_split(resumed.variables, table, 170, own)
    assert identical(resumed.variables["params"], written.variables["params"])


@pytest.mark.mesh
def test_a_server_of_a_runs_host_table_its_devices_do_not_divide_draws_and_reloads_as_on_the_device():
    """Servers of the policies of two LoRA runs whose frozen n-gram table of 168 rows their layout keeps in
    host memory, over five devices that hold it padded to 170 rows and four that hold its own (row 19475),
    and one of the five devices' prefilling on three others, whose copy holds the table's own rows split in
    host memory, draw what the policy of the run on the device draws; each takes a reload of the other run's
    weights, as the other's placement holds them on other devices, and, after a release, which holds the
    weights' shapes alone, a reload of the table at its own rows from the host, keeping the table split in
    host memory, the requests after each drawing by the new weights; a reload whose rows past the table's
    own hold values is refused. No read of a served table on the host keeps a copy of it beside it (JAX
    keeps a read's host copy on the array it read, `ArrayImpl._npy_value`)."""
    from flax.traverse_util import flatten_dict, unflatten_dict
    from jax._src.array import ArrayImpl

    from dew.inference.serving import Server

    objective, layout, table = frozen_engram_run()
    greedy = Sampling(temperature=0.0)
    resident = fit_three_steps(objective, DEVICE, devices=5, rows=40)
    runs = {170: fit_three_steps(objective, layout, devices=5, rows=40),
            168: fit_three_steps(objective, layout, devices=4, rows=40)}
    # Twenty slots, which the rows of five devices and of four divide; the five devices' run served again,
    # prefilling on the three other devices, which hold the table's own 168 rows split, 56 a device.
    on_device = Server.from_task(objective.policy(resident.variables, greedy), slots=20, capacity=32)
    servers = {rows: Server.from_task(objective.policy(run.variables, greedy), slots=20, capacity=32)
               for rows, run in runs.items()}
    apart = Server.from_task(objective.policy(runs[170].variables, greedy), slots=20, capacity=32,
                             prefill_mesh=MeshSpec(fsdp=3).build(jax.devices()[5:8]))

    def table_of(variables) -> jax.Array:
        # The served tree holds the frozen table among the weights it serves, under its own path.
        (held,) = [leaf for path, leaf in flatten_dict(variables).items() if path[-4:] == table[-4:]]
        assert isinstance(held, jax.Array)
        return held

    def agree():
        before = drawn(on_device, PROMPTS)
        for rows, server in (*servers.items(), (170, apart)):
            for mine, theirs in zip(drawn(server, PROMPTS), before, strict=True):
                np.testing.assert_array_equal(mine, theirs)
            held = table_of(server.variables)
            assert held.shape[0] == rows and held.sharding.memory_kind == "pinned_host", held.sharding
        assert apart.programs.apart is not None
        served = table_of(apart.variables)
        assert not [array for array in (served, *(shard.data for shard in served.addressable_shards))
                    if isinstance(array, ArrayImpl) and array._npy_value is not None]
        copied = table_of(apart.programs.apart.variables)
        assert copied.shape[0] == 168 and copied.sharding.memory_kind == "pinned_host", copied.sharding
        assert {shard.data.shape[0] for shard in copied.addressable_shards} == {56}

    def scaled(variables, by: float):
        # The policy's weights over `variables`, each scaled where it lies, a table's zero rows past its own
        # kept zero: what a run hands its rollout server.
        def scaled_leaf(leaf: jax.Array) -> jax.Array:
            return jax.device_put(np.asarray(leaf) * np.asarray(by, leaf.dtype), leaf.sharding)

        return objective.policy(jax.tree.map(scaled_leaf, variables), greedy).variables

    agree()
    on_device.reload(scaled(resident.variables, -1.5))
    for server, other in zip((*servers.values(), apart), (168, 170, 168), strict=True):
        server.reload(scaled(runs[other].variables, -1.5))
    agree()
    for server in (*servers.values(), apart):
        server.release()
    for server in (on_device, *servers.values(), apart):
        server.reload(jax.tree.map(np.asarray, scaled(resident.variables, 0.5)))
    agree()
    tail = jax.tree.map(np.asarray, scaled(resident.variables, 1.0))
    (path,) = [path for path in flatten_dict(tail) if path[-4:] == table[-4:]]
    own = np.asarray(flatten_dict(tail)[path])
    from dew.nn.backbones.layer_names import StoredRow

    # Only the row handed to the server is a parameter of this model. The same bank
    # also holds a table with values where this one's padding lies.
    clean = np.pad(own, ((0, 2), *((0, 0),) * (own.ndim - 1)))
    bank = np.stack((clean, clean.copy()))
    bank[1, -1] = 1
    servers[170].reload(unflatten_dict({**flatten_dict(tail), path: StoredRow(bank, (0,))}))
    np.testing.assert_array_equal(table_of(servers[170].variables), clean)
    with pytest.raises(ValueError):
        servers[170].reload(unflatten_dict({**flatten_dict(tail), path: StoredRow(bank, (-1,))}))
    # Refused as the only reload of a tree its shapes take is refused: by the values past the table's rows,
    # handed at the served rows too (row 19596: a table of the served shape went unread there).
    for rows in (170, 176):
        padded = np.concatenate([own, np.ones((rows - own.shape[0], *own.shape[1:]), own.dtype)])
        with pytest.raises(ValueError):
            servers[170].reload(unflatten_dict({**flatten_dict(tail), path: padded}))


@pytest.mark.mesh
def test_a_host_table_two_processes_hold_parts_of_is_padded_with_every_row_it_holds(tmp_path):
    """A host table split over two processes' devices padded or cut to another placement's rows
    (`held_rows.padded_leaf`, a reload's or a restore's): each process's shards hold the source's rows at
    their places, zeros past them. One of 170 rows over a device of each process cut to 168 rows over all
    eight reads rows the other process held, gathered first (row 19475: a shard reaching them read zeros
    there); one each process's devices hold all its new shards read of is made of them, by the first process
    while the last takes no part (row 19597: every table over several processes was gathered whole to every
    host, every process taking part)."""
    from process_support import run_pool

    reports = run_pool("padded", tmp_path / "pool", 2, devices=5, timeout=300,
                       script=Path(__file__).with_name("held_rows_worker.py"))
    both = dict.fromkeys(("across", "fit", "loaded", "local", "submesh", "reload"), True)
    assert reports == [{**both, "within": True, "alone": True}, both], reports


def trained_engram_run():
    """`looked_up_model`'s engram decoder trained whole, its n-gram table of 168 rows among the parameters
    the run trains, and the layout that keeps that table in host memory, by its path."""
    from dew.objectives.lm import LMObjective

    model, variables, _, tables = looked_up_model("engram")
    table = ("params", *tables[0])
    layout = dataclasses.replace(DEVICE, host_parameters=("/".join(table),))
    return LMObjective(model, 7, variables=variables, ema_decay=None), layout, table


def table_copies(opt_state, table) -> list:
    """The leaves of `opt_state` that copy `table` (its moments), by the path they end in."""
    from dew.nn.sharding import parameter_path

    return [leaf for path, leaf in jax.tree_util.tree_flatten_with_path(opt_state)[0]
            if tuple(parameter_path(path))[-(len(table) - 1):] == table[1:]]


@pytest.mark.mesh
@pytest.mark.parametrize("make", [trained_engram_run, frozen_engram_run])
def test_a_grouped_host_table_meets_and_moves_its_vocabulary_beside_the_replica_axis(tmp_path, make):
    from flax.traverse_util import flatten_dict

    from dew.training import DiLoCo

    objective, layout, table = make()
    run = functools.partial(fit_three_steps, objective, layout, rows=40, optimizer=optax.adamw(0.01),
                            diloco=DiLoCo(every=1))
    checkpoints = Checkpoints(str(tmp_path / "groups"))
    first = run(devices=5, checkpoints=checkpoints, checkpoint_every=3)
    same, _ = checkpoints.restore(first, 3)
    assert identical(same.variables, first.variables)
    assert identical(same.inner.variables, first.inner.variables)
    snapshots = run(devices=4, checkpoints=checkpoints, resume="require")
    continued = run(devices=4, state=first, checkpoints=checkpoints, checkpoint_every=3)
    assert int(continued.step) == 6
    # The second save may reuse a frozen store that still physically holds 170 rows.
    latest = run(devices=4, checkpoints=checkpoints, resume="require", steps=6)
    assert identical(continued.variables, latest.variables)
    for state in (snapshots, continued, latest):
        outer = np.asarray(flatten_dict(state.variables)[table])
        inner = np.asarray(flatten_dict(state.inner.variables)[table])
        assert outer.shape[0] == 168 and inner.shape == (1, *outer.shape)
        np.testing.assert_array_equal(outer, inner[0])
        moments = table_copies(state.inner.opt_state, table)
        assert [x.shape for x in moments] == ([inner.shape] * 2 if table[0] == "params" else [])


@pytest.mark.mesh
@pytest.mark.parametrize("grouped", [False, True])
def test_host_vocabulary_profiles_follow_their_weights_across_layouts(tmp_path, grouped):
    from flax.traverse_util import flatten_dict

    from dew.averaging import coefficients, exponent
    from dew.objectives.lm import LMObjective
    from dew.optim import power_profiles
    from dew.training import DiLoCo
    from dew.training.observe import Observe

    task, layout, table = trained_engram_run()
    task = LMObjective(task.model, 7, variables=task.held_variables(), ema_decay=0.75)
    checkpoints = Checkpoints(str(tmp_path / "averages"))
    stds = tuple(float(np.float32(std)) for std in (0.05, 0.1))
    run = functools.partial(fit_three_steps, task, rows=40, checkpoints=checkpoints,
                            optimizer=power_profiles(optax.adamw(0.01), stds),
                            diloco=DiLoCo(1) if grouped else None, checkpoint_every=3)
    first = run(DEVICE, devices=5)
    resumed = run(layout, devices=5, resume="require")
    held_split(resumed.ema, table, 170, np.asarray(flatten_dict(first.ema)[table]))
    later = run(layout, devices=5, resume="require", steps=6)
    assert int(later.step) == 6
    # The uninterrupted optimizer keeps no profiles. At a DiLoCo meeting the outer
    # step replaces the inner weights, but the group's ordinary EMA still saw exactly
    # the inner update: undo that one blend to recover the pre-meeting weights.
    def observed(state):
        current = state.inner.ema if grouped else state.variables
        return flatten_dict(current)[table]

    steps = Observe(1, observed)
    run(DEVICE, devices=5, steps=6, optimizer=optax.adamw(0.01), checkpoints=None,
        checkpoint_every=None, observe=steps)
    values = np.stack([value for _, value in steps.values]).astype(np.float64)
    if grouped:
        initial = np.asarray(flatten_dict(task.held_variables())[table])[None, None]
        values = 4 * values - 3 * np.concatenate((initial, values[:-1]))
    assert values.shape == ((6, 1, 168, 4) if grouped else (6, 168, 4))
    profiles = []
    for at in (3, 6):
        for std, snapshot in zip(stds, checkpoints.restore_profiles(at), strict=True):
            # Integrated mass of the power function over each of the update intervals.
            weights = np.diff((np.arange(at + 1) / at) ** (exponent(std) + 1))
            profiles.append(np.tensordot(weights, values[:at], axes=1))
            assert_rows_near(flatten_dict(snapshot)[table[1:]], profiles[-1], "restored vocabulary",
                             scaled=8 * np.finfo(np.float32).eps)
    blend = coefficients([(at, std) for at in (3, 6) for std in stds], 6, 0.08)
    expected = np.tensordot(blend, np.stack(profiles), axes=1)
    combined = flatten_dict(checkpoints.posthoc_ema(0.08))[table[1:]]
    assert_rows_near(combined, expected.mean(axis=0) if grouped else expected, "post-hoc vocabulary",
                     scaled=8 * np.finfo(np.float32).eps)


@pytest.mark.mesh
def test_students_held_rows_never_change_a_teachers_table_at_the_same_layer():
    from flax.traverse_util import flatten_dict

    from dew.objectives import DistillationObjective
    from dew.objectives.lm import LMObjective
    from dew.training.distributed import held_shapes

    student, layout, table = trained_engram_run()
    model = student.model.clone(engram=dataclasses.replace(student.model.engram, row_multiple=64,
                                                          num_embeddings=()))
    weights = nn.unbox(model.init(jax.random.key(13), jnp.zeros((1, 4), jnp.int32)))
    task = DistillationObjective(student, LMObjective(model, 7, variables=weights))
    mesh = MeshSpec(fsdp=5).build(jax.devices()[:5])
    trainer = Trainer(task, optax.adamw(0.001), key=0, mesh=mesh, advanced=TrainerAdvanced(layout=layout))
    start = trainer._started()
    expected = np.asarray(flatten_dict(weights)[table])
    assert np.shape(flatten_dict(start.abstract.variables["teacher"])[table]) == expected.shape
    args = held_shapes(start.initializer, start.abstract.variables, start.shardings.variables,
                       mesh, start.placing.shared)
    tables = [leaf for leaf in jax.tree.leaves(args) if leaf.shape in ((168, 4), (170, 4))]
    assert len(tables) == 1 and tables[0].shape == (170, 4)
    assert tables[0].sharding.memory_kind == "pinned_host"
    assert tables[0].sharding.shard_shape(tables[0].shape) == (34, 4)
    state = trainer.place()[0]
    held_split(state.variables, table, 170, np.asarray(flatten_dict(student.held_variables())[table]))
    np.testing.assert_array_equal(np.asarray(flatten_dict(state.variables["teacher"])[table]), expected)


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("vocab, width, heads", [(128, 256, 4), (129, 130, 5), (127, 130, 5)])
def test_a_vocabulary_keeps_its_logical_optimizer_axes_and_declared_extent(tmp_path, vocab, width, heads):
    from dew.objectives.lm import LMObjective

    model = models.build("causal_transformer", vocab_size=vocab, emb_features=width, num_heads=heads,
                         mlp_features=256, num_layers=1, max_seq_len=8, tie_embeddings=False,
                         padding_idx=0, head_bias=vocab == 129)
    objective = LMObjective(model, 7, ema_decay=None)
    checkpoints = Checkpoints(str(tmp_path / "factored"))
    names = ("params/embed_tokens/embedding",) + (("params/head_bias",) if vocab == 129 else ())
    layout = (dataclasses.replace(DEVICE, host_parameters=names)
              if vocab % 4 else DEVICE)
    state = fit_three_steps(objective, layout, checkpoints, devices=4, optimizer=optax.adafactor(1e-3))
    assert int(state.updates) == 3
    table = state.variables["params"]["embed_tokens"]["embedding"]
    # Padding 129 to 132 changes which dimension is larger. Padding 127 to 128
    # would make a previously unfactored table cross the optimizer's threshold.
    slots = table_copies(state.opt_state, ("params", "embed_tokens", "embedding"))
    if vocab == 129:
        from dew.mesh import DEFAULT_RULES

        assert sorted(x.shape for x in slots if x.size > 1) == [(129,), (130,)]
        bias = state.variables["params"]["head_bias"]
        assert bias.shape == (vocab,) and bias.sharding.memory_kind == "pinned_host"

        lookup = model.clone(head_bias=False)

        def read(weights, tokens):
            variables = {"params": {"embed_tokens": {"embedding": weights}}}
            rows = lookup.apply(variables, tokens, method=lookup.token_embeddings)
            return jnp.sum(rows), rows

        with jax.set_mesh(table.sharding.mesh), nn.logical_axis_rules(DEFAULT_RULES), objective.boxes():
            ids = jnp.asarray([[-1, vocab - 1, -vocab, 0]])
            (_, looked), gradient = jax.jit(jax.value_and_grad(read, has_aux=True))(table, ids)
            # A byte indexes every data token. The vocabulary and its padded size
            # are both larger than the byte's range.
            byte_model = lookup.clone(vocab_size=257)
            values = np.arange(260 * width, dtype=np.float32).reshape(260, width)
            held = jax.device_put(values, table.sharding)
            tokens = jnp.asarray([[0, 1, 255]], jnp.uint8)
            byte_rows = jax.jit(lambda x, indices: byte_model.apply(
                {"params": {"embed_tokens": {"embedding": x}}}, indices,
                method=byte_model.token_embeddings))(held, tokens)
            np.testing.assert_array_equal(byte_rows[0], values[[0, 1, 255]])
        np.testing.assert_array_equal(looked[0], np.asarray(table)[[vocab - 1, vocab - 1, 0, 0]])
        expected = np.zeros(table.shape, table.dtype)
        expected[vocab - 1] = 2
        np.testing.assert_array_equal(gradient, expected)
    elif vocab == 127:
        assert [x.shape for x in slots if x.size > 1] == [(128, 130)]
    if vocab % 4:
        _factored_donor(model, state, vocab)
    larger = jax.ShapeDtypeStruct((vocab + 4, width), table.dtype, sharding=table.sharding)
    with pytest.raises(ValueError):
        checkpoints.restore({"variables": {"params": {"embed_tokens": {"embedding": larger}}}})


def _factored_donor(model, donor, vocab):
    """The receiver's factor axes depend on logical rows even when only the donor pads them."""
    from dew.objectives.lm import LMObjective

    objective = LMObjective(model, 7, variables=donor.variables, ema_decay=None)
    mesh = MeshSpec(fsdp=4).build(jax.devices()[:4])
    optimizer = optax.adafactor(1e-3)
    trainer = Trainer(objective, optimizer, mesh=mesh, key=1,
                      advanced=TrainerAdvanced(layout=DEVICE))
    fresh = trainer.initial_state()
    trainer.validate()
    for state in (fresh, trainer.place()[0]):
        slots = table_copies(state.opt_state, ("params", "embed_tokens", "embedding"))
        assert sorted(x.shape for x in slots if x.size > 1) == (
            [(129,), (130,)] if vocab == 129 else [(127, 130)])
    actual = fit_three_steps(objective, DEVICE, devices=4, optimizer=optimizer,
                             state=fresh, steps=1)
    assert int(actual.updates) == 1
    if vocab == 129:
        def tables(params):
            return jax.tree.map(lambda x: x.shape == (vocab, 130), params)

        masked = optax.masked(optax.adam(1e-3), tables)
        state = Trainer(objective, masked, mesh=mesh, key=2).initial_state()
        moved = fit_three_steps(objective, DEVICE, devices=4, optimizer=masked, state=state, steps=1)
        slots = table_copies(moved.opt_state, ("params", "embed_tokens", "embedding"))
        assert len(slots) == 2 and all(x.shape == (vocab, 130) for x in slots)


HOST_TABLE_SEEDS: dict[tuple[str, int], int] = {("adamw", 1): 32, ("muon", 1): 128, ("adamw", 2): 8}
"""Each host-table case's declared seeds for check 1 (`layouts_agree`), by optimizer and window: the most
`seeds_for` sized paired (`dew_fn`, the host arm) on armada's CPUs and on GitHub's AMD runners. The host run
sums a duplicated row's gradient in another order than the device run (one scatter of the window's rows
against the device's per-shard scatters and their all-reduce), and the updates carry that rounding into the
hyper-connections' few-valued leaves, whose paired draws spread past what the default eight draws, extended
to forty, resolve on AMD's arithmetic (row 19627)."""


@pytest.mark.mesh
@pytest.mark.parametrize("spec, accumulation", list(HOST_TABLE_SEEDS))
def test_a_trained_host_table_trains_as_on_the_device_its_moments_in_host_memory_beside_it(
        spec, accumulation):
    """A run that trains its n-gram table of 168 rows, its layout keeping the table in host memory over five
    devices that hold it padded to 170 rows (row 19475), by a clipped AdamW with weight decay, or Muon, whose
    AdamW updates the table, each update of one microbatch or two: its table's gradient added into its rows
    on the host, pooled over the window there, and its update taken there, clipped by the whole gradient's
    norm (row 19525: a trained table in host memory was refused), it trains as the run with the table on
    the device does, by check 1 over two updates of drawn batches from one start (the first writing the
    table's moments to host memory, the second reading them back), the device run in float64 the truth; the
    table and its moments lie in host memory, split 34 rows a device, the rows past its own zero."""
    from flax.traverse_util import flatten_dict, unflatten_dict
    from placement_parity import widened_start
    from token_support import token_rows

    from dew.distributed.batches import shard_batch
    from dew.objectives.lm import LMObjective
    from dew.optim import AdamW, Muon, OptimConfig
    from dew.state import TrainState

    objective, layout, table = trained_engram_run()
    made = {"adamw": AdamW(weight_decay=0.1), "muon": Muon(weight_decay=0.1, adam_weight_decay=0.1)}[spec]
    mesh = MeshSpec(fsdp=5).build(jax.devices()[:5])
    optimizer = OptimConfig(optimizer=made, lr=0.05, clip=0.5)

    @functools.cache
    def trainer(placed: str, *, wide: bool) -> Trainer:
        model = float64_twin(objective.model) if wide else objective.model
        return Trainer(LMObjective(model, 7, variables=objective.held_variables(), ema_decay=None),
                       optimizer.build(3), key=jax.random.key(3), mesh=mesh,
                       accumulation=accumulation, checkpoints=None, tracker=None,
                       advanced=TrainerAdvanced(layout={"host": layout, "device": DEVICE}[placed],
                                                param_dtype="float64" if wide else None))

    steps: dict = {}
    last: dict[str, TrainState] = {}

    def run(placed: str, seed):
        wide = x64()
        stepping = trainer(placed, wide=wide)
        state = widened_start(trainer(placed, wide=False) if wide else stepping)
        for update in range(2):
            batch = shard_batch(mesh, token_rows(VOCAB, 40, 8, seed=2 * int(seed) + update))
            if (placed, wide) not in steps:
                steps[placed, wide] = stepping.compile(state, batch)
            state, *_ = steps[placed, wide](state, batch)
        assert isinstance(state, TrainState)
        last[placed] = state
        # The table and its moments at its own rows, as the device run holds them, read off the host.
        held = flatten_dict(state.variables["params"])
        copies = [np.asarray(copy)[:168] for copy in table_copies(state.opt_state, table)]
        return unflatten_dict({**held, table[1:]: np.asarray(held[table[1:]])[:168]}), copies

    layouts_agree(run, lambda seed: (np.int32(seed),), f"two {spec} updates of a host table, a window of "
                  f"{accumulation}", "host", "device", seeds=HOST_TABLE_SEEDS[spec, accumulation])
    hosted = last["host"]
    copies = [flatten_dict(hosted.variables)[table], *table_copies(hosted.opt_state, table)]
    assert len(copies) >= 3, copies
    for copy in copies:
        assert isinstance(copy, jax.Array)
        assert copy.shape[0] == 170 and copy.sharding.memory_kind == "pinned_host", copy.sharding
        assert {shard.data.shape[0] for shard in copy.addressable_shards} == {34}
        assert not np.asarray(copy)[168:].any()
    # A device-resident layout on the same mesh needs no padding. Keep every trained
    # row of the table and its moments, dropping only the two extra rows.
    resident = trainer("device", wide=False)._as_step(hosted)
    moved = [flatten_dict(resident.variables)[table], *table_copies(resident.opt_state, table)]
    for before, after in zip(copies, moved, strict=True):
        assert after.sharding.memory_kind == "device"
        np.testing.assert_array_equal(np.asarray(after), np.asarray(before)[:168])


def test_a_trained_host_tables_run_whose_update_reads_several_parameters_together_is_refused():
    """A run that trains its n-gram table in host memory by an update reading several parameters into one
    result, a global-norm clip other than Dew's (`optax.clip_by_global_norm` before Adam), is refused as its
    step is traced (`LayoutRefused`): the step updates the table on the host apart from the rest (row
    19525)."""
    from dew.mesh import LayoutRefused

    objective, layout, _ = trained_engram_run()
    with pytest.raises(LayoutRefused):
        fit_three_steps(objective, layout,
                        optimizer=optax.chain(optax.clip_by_global_norm(1.0), optax.adam(0.1)))


@COMPILES_ON_CPU
def test_a_host_tables_update_compiles_for_a_gpu_leaving_the_table_and_its_moments_in_host_memory():
    """A step's update of a 65536-row table in host memory (row 19525), its rows read, their gradient added
    into the table on the host and its clipped AdamW update with weight decay taken there
    (`optimizer_update`), compiled by XLA for a B300: the table and its moments are the program's host
    arguments and its host outputs, and the device's arguments and outputs a small part of the table's."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    from kernel_compile import compiling_for

    from dew.nn.host_memory import rows_at, shifted
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.sharding import parameter_path
    from dew.optim import AdamW, OptimConfig
    from dew.training.transaction import optimizer_update

    mesh = Mesh(np.array(compile_only_gpus("sm103")), ("data",))
    on_gpu = NamedSharding(mesh, PartitionSpec())
    on_host = on_gpu.with_memory_kind("pinned_host")
    path = ("layers_1", "engram", "embed", "embedding")
    table = jax.ShapeDtypeStruct((65536, 256), jnp.float32)
    shapes = {"layers_1": {"engram": {"embed": {"embedding": table}}},
              "head": jax.ShapeDtypeStruct((256, 256), jnp.float32)}
    optimizer = OptimConfig(optimizer=AdamW(weight_decay=0.1), lr=1e-3, clip=1.0).build(10)

    def placed(tree):
        return jax.tree_util.tree_map_with_path(lambda at, leaf: jax.ShapeDtypeStruct(
            leaf.shape, leaf.dtype, sharding=on_host if tuple(parameter_path(at))[-4:] == path else on_gpu),
            tree)

    params, opt_state = placed(shapes), placed(jax.eval_shape(optimizer.init, shapes))
    ids = jax.ShapeDtypeStruct((4, 8), jnp.int32, sharding=on_gpu)
    rows = jax.ShapeDtypeStruct((4, 8, 256), jnp.float32, sharding=on_gpu)

    def step(params, opt_state, ids, rows):
        def loss(params):
            looked = rows_at(params["layers_1"]["engram"]["embed"]["embedding"], ids)
            return jnp.sum(looked * rows) + jnp.sum(jnp.square(params["head"]))

        updates, opt_state = optimizer_update(optimizer, jax.grad(loss)(params), opt_state, params)
        return shifted(params, updates), opt_state

    with compiling_for("sm103", mesh):
        compiled = jax.jit(step).trace(params, opt_state, ids, rows).lower().compile()
    held, stats = table.size * table.dtype.itemsize, compiled.memory_analysis()
    assert stats is not None
    assert stats.host_argument_size_in_bytes == stats.host_output_size_in_bytes == 3 * held, stats
    assert stats.argument_size_in_bytes + stats.output_size_in_bytes < held // 10, stats


@pytest.mark.mesh
@pytest.mark.parametrize("coded", [False, True], ids=["float", "coded"])
def test_a_lora_runs_frozen_lookup_table_kept_on_the_host_trains_as_on_the_device(coded):
    """A LoRA run over a decoder whose n-gram table its frozen base holds, or holds as its rows' codes
    (`quantization.coded_tables`), its layout keeping that table in host memory (`Layout.host_parameters`
    over the frozen collection, `Layout.hosted`; row 19339: a fit's placement read no pattern, and a layer
    fetched a frozen base's table whole): it trains the factors the run with every weight on the device
    trains, exactly, and its table stays in host memory through it."""
    objective, layout, table = frozen_engram_run(coded=coded)
    resident = fit_three_steps(objective, DEVICE, devices=5)
    hosted = fit_three_steps(objective, layout, devices=5)
    assert identical(hosted.variables["params"], resident.variables["params"])
    kinds = {tuple(jax.tree_util.keystr((key,), simple=True) for key in path): leaf.sharding.memory_kind
             for path, leaf in jax.tree_util.tree_leaves_with_path(hosted.variables)}
    pinned = {path for path, kind in kinds.items() if kind == "pinned_host"}
    assert pinned and {path[:len(table)] for path in pinned} == {table}, kinds
    if coded:
        from flax.traverse_util import flatten_dict

        from dew.interop.drawn import held_tables
        from dew.lora import unadapted

        codes = flatten_dict(objective.held_variables())[table]
        tables = held_tables(unadapted(objective.model), hosted.variables)
        trimmed = flatten_dict(tables.trimmed(hosted.variables))[table]
        for plane in ("codes", "scales"):
            held_split({plane: getattr(flatten_dict(hosted.variables)[table], plane)}, (plane,), 170,
                       np.asarray(getattr(codes, plane)))
            np.testing.assert_array_equal(getattr(trimmed, plane), getattr(codes, plane))


@pytest.mark.mesh(devices=3)
def test_an_adapter_saves_a_host_table_it_trained_whole_at_its_own_rows(tmp_path):
    """An adapter that trains its token table whole (`LoRA.trained`) saves it from a live state whose three
    devices hold its 289 rows padded to 291: PEFT's file holds the vocabulary's rows."""
    from dew.interop.safetensors_io import read_file
    from dew.lora import LoRA
    from dew.objectives.lm import LMObjective

    model = models.build("causal_transformer", vocab_size=289, emb_features=16, num_layers=1, num_heads=2,
                         mlp_features=32, max_seq_len=8)
    variables = nn.unbox(model.init(jax.random.key(0), jnp.zeros((1, 4), jnp.int32)))
    adapter = LoRA(rank=2, modules=("q_proj",), trained=("embed_tokens",)).apply(model, variables, key=0)
    layout = dataclasses.replace(DEVICE, host_parameters=("params/embed_tokens/embedding",))
    state = Trainer(LMObjective(adapter.model, 7, variables=adapter.variables, ema_decay=None),
                    optax.sgd(0.1), key=3, mesh=MeshSpec(fsdp=3).build(jax.devices()[:3]),
                    advanced=TrainerAdvanced(layout=layout)).place()[0]
    own = np.asarray(variables["params"]["embed_tokens"]["embedding"])
    held_split(state.variables, ("params", "embed_tokens", "embedding"), 291, own)
    adapter.save(state.variables, tmp_path)
    tensors, _ = read_file(tmp_path / "adapter_model.safetensors")
    [table] = [tensor for name, tensor in tensors.items() if "embed_tokens" in name]
    np.testing.assert_array_equal(table, own)


@pytest.mark.mesh(devices=2)
def test_an_adam_moment_follows_the_axes_of_a_module_named_frozen():
    from dew.nn.sharding import boxed, boxed_axes

    mesh = MeshSpec(fsdp=2).build(jax.devices()[:2])
    layout = Layout(min_shard=1, frozen_whole=True, rules=(("columns", "fsdp"),))
    matrix = nn.with_logical_partitioning(jnp.ones, (None, "columns"))((8, 4))
    other = nn.with_logical_partitioning(jnp.ones, ("columns", None))((8, 4))
    variables = {"params": {"kernel": other, "frozen": {"kernel": matrix},
                            "block": {"frozen": {"kernel": matrix}}}}
    adam = optax.adam(0.01).init(nn.unbox(variables["params"]))
    with boxed(boxed_axes(variables)):
        weights = layout.shardings(mesh, nn.unbox(variables))["params"]
        assert weights["frozen"]["kernel"].shard_shape(matrix.value.shape) == (8, 2)
        assert weights["kernel"].shard_shape(other.value.shape) == (4, 4)
        for state in (adam, adam[0], {"frozen": adam}):
            placed = layout.shardings(mesh, state)
            moments = [shard for path, shard in jax.tree_util.tree_leaves_with_path(placed)
                       if path[-1] == jax.tree_util.DictKey("kernel")]
            assert moments == jax.tree.leaves(weights) * 2

    bank = {"frozen": {"bank": [matrix.value]}}
    hosted = dataclasses.replace(layout, host_parameters=("frozen/bank",))
    table = hosted.offloaded(mesh, bank)["frozen"]["bank"][0]
    assert table.memory_kind == "pinned_host"
    assert table.shard_shape(matrix.value.shape) == matrix.value.shape


@pytest.mark.mesh(devices=5)
@pytest.mark.parametrize("frozen", [False, True])
def test_a_fresh_run_recovers_a_dense_lookups_own_rows_from_another_mesh(frozen):
    from dew.batch import FROZEN, freeze
    from dew.objectives.lm import LMObjective

    model = models.build("causal_transformer", vocab_size=129, emb_features=16, num_heads=2,
                         mlp_features=32, num_layers=1, max_seq_len=8)
    variables = nn.unbox(model.init(jax.random.key(2), jnp.zeros((1, 2), jnp.int32)))
    if frozen:
        variables = freeze(variables, lambda path: "embed_tokens" not in path)
    table = (FROZEN if frozen else "params", "embed_tokens", "embedding")
    layout = dataclasses.replace(DEVICE, host_parameters=("/".join(table),), stage_local=False)

    def placed(tree, count):
        mesh = MeshSpec(fsdp=count).build(jax.devices()[:count])
        objective = LMObjective(model, 7, variables=tree, ema_decay=None)
        return Trainer(objective, optax.sgd(0.01), key=1, mesh=mesh,
                       advanced=TrainerAdvanced(layout=layout)).place()[0].variables

    def value(tree):
        return tree[table[0]]["embed_tokens"]["embedding"]

    donor = placed(variables, 4)
    held_split(placed(donor, 5), table, 130, np.asarray(value(variables)))
    if frozen:
        from dew.objectives import DistillationObjective

        objective = DistillationObjective(LMObjective(model, 7), LMObjective(model, 7, variables=donor))
        nested = dataclasses.replace(layout, host_parameters=("/".join(("teacher", *table)),))
        mesh = MeshSpec(fsdp=5).build(jax.devices()[:5])
        trainer = Trainer(objective, optax.sgd(0.01), key=1, mesh=mesh,
                          advanced=TrainerAdvanced(layout=nested))
        placed_tree = trainer.place()[0].variables
        held_split(placed_tree["teacher"], table, 130, np.asarray(value(variables)))
        student_table = objective.student_variables(placed_tree)["params"]["embed_tokens"]["embedding"]
        assert student_table.shape[0] == 129

        whole = dataclasses.replace(nested, frozen_whole=True)
        trainer = Trainer(objective, optax.sgd(0.01), key=1, mesh=mesh,
                          advanced=TrainerAdvanced(layout=whole))
        replicated = value(trainer.place()[0].variables["teacher"])
        assert replicated.shape[0] == 130 and replicated.sharding.is_fully_replicated
        np.testing.assert_array_equal(np.asarray(replicated)[:129], value(variables))
    bad = jax.tree.map(lambda x: np.array(x, copy=True), donor)
    value(bad)[-1] = 1
    with pytest.raises(ValueError):
        placed(bad, 5)


@pytest.mark.mesh(devices=5)
@pytest.mark.parametrize("plane", ["codes", "scales", None])
def test_coded_planes_move_together_from_a_padded_donor_into_a_fresh_run(plane):
    from dew.inference.serving_moves import on_mesh
    from dew.interop.drawn import held_tables
    from dew.mesh import DEFAULT_RULES
    from dew.objectives.lm import LMObjective
    from dew.quantization import coded_tables

    model = models.build("causal_transformer", vocab_size=129, emb_features=20, num_heads=2,
                         mlp_features=40, num_layers=1, max_seq_len=8)
    ids = jnp.asarray([[0, 5, 128]], jnp.int32)
    weights = coded_tables(nn.unbox(model.init(jax.random.key(5), ids)), sites=("embed_tokens",))
    name = "quantization/embed_tokens/embedding"
    layout = dataclasses.replace(DEVICE, host_parameters=(name if plane is None else f"{name}/{plane}",),
                                 stage_local=False)
    meshes = [MeshSpec(fsdp=n).build(jax.devices()[:n]) for n in (4, 5)]

    def placed(tree, mesh, destination=layout):
        task = LMObjective(model, 7, variables=tree, ema_decay=None)
        trainer = Trainer(task, optax.sgd(0.01), key=3, mesh=mesh,
                          advanced=TrainerAdvanced(layout=destination))
        return trainer.place()[0].variables

    def table(tree):
        return tree["quantization"]["embed_tokens"]["embedding"]

    def read(tree, mesh, rows):
        for part in ("codes", "scales"):
            value = getattr(table(tree), part)
            assert (value.sharding.memory_kind == "pinned_host") == (plane in (None, part))
            assert value.shape[0] == rows
            np.testing.assert_array_equal(np.asarray(value)[:129], getattr(table(weights), part))
            assert not np.asarray(value)[129:].any()
        with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES):
            looked = jax.jit(lambda x: model.apply(x, ids, method=model.token_embeddings))(tree)
        np.testing.assert_array_equal(looked, np.asarray(table(weights).decoded())[np.asarray(ids)])

    donor = placed(weights, meshes[0])
    read(donor, meshes[0], 132)
    read(placed(donor, meshes[1]), meshes[1], 130)
    read(on_mesh(donor, meshes[1], held_tables(model, donor)), meshes[1], 130)
    bad = jax.tree.map(lambda x: np.array(x, copy=True), donor)
    table(bad).scales[-1] = 1
    with pytest.raises(ValueError):
        placed(bad, meshes[1])
    if plane is None:
        from dew.objectives import DistillationObjective

        plain = table(placed(donor, meshes[1], DEVICE))
        np.testing.assert_array_equal(plain.decoded(), table(weights).decoded())
        with pytest.raises(ValueError):
            placed(bad, meshes[1], DEVICE)
        task = DistillationObjective(LMObjective(model, 7), LMObjective(model, 7, variables=donor))
        nested = dataclasses.replace(layout, host_parameters=(f"teacher/{name}",))
        trainer = Trainer(task, optax.sgd(0.01), key=3, mesh=meshes[1],
                          advanced=TrainerAdvanced(layout=nested))
        read(trainer.place()[0].variables["teacher"], meshes[1], 130)


@pytest.mark.mesh
def test_a_loaded_ppo_policy_places_the_actor_table_before_its_critic_is_drawn():
    from flax.traverse_util import flatten_dict

    from dew.objectives.rl import PPOObjective, ValueHead
    from dew.training.distributed import held_shapes, trainer_scope

    model, variables, _, tables = looked_up_model("engram")
    policy = PPOObjective(model, 7, critic=ValueHead(model), variables=variables)
    table = ("params", "policy", *tables[0])
    layout = dataclasses.replace(DEVICE, host_parameters=("/".join(table),))
    mesh = MeshSpec(fsdp=5).build(jax.devices()[:5])
    trainer = Trainer(policy, optax.sgd(0.1), key=3, mesh=mesh, advanced=TrainerAdvanced(layout=layout))
    with trainer_scope(trainer):
        start = trainer._started()
        inputs = held_shapes(start.initializer, start.abstract.variables, start.shardings.variables, mesh,
                             start.placing.shared)
    own = np.asarray(flatten_dict(variables["params"])[tables[0]])
    tables = [leaf for leaf in jax.tree.leaves(inputs) if leaf.sharding.memory_kind == "pinned_host"]
    assert [leaf.sharding.shard_shape(leaf.shape) for leaf in tables] == [(34, *own.shape[1:])]
    held_split(trainer.place()[0].variables, table, 170, own)


@pytest.mark.mesh
def test_a_packed_output_projection_keeps_its_columns_on_a_mesh_that_does_not_divide_them(tmp_path):
    from test_codec_checkpoints import _w4a16_qwen3

    from dew.interop import Pretrained
    from dew.interop.drawn import held_tables
    from dew.objectives.lm import LMObjective

    loaded = Pretrained.load(_w4a16_qwen3(tmp_path / "source", untied=0.01, activations=True),
                             dtype="bfloat16", packed_weights=True)
    objective = LMObjective(loaded.model, 7, variables=loaded.variables, ema_decay=None)
    mesh = MeshSpec(fsdp=5).build(jax.devices()[:5])
    layout = dataclasses.replace(DEVICE, host_parameters=("quantization/lm_head",), stage_local=False)
    state, _, _ = Trainer(objective, optax.sgd(0.01), key=3, mesh=mesh,
                          advanced=TrainerAdvanced(layout=layout)).place()
    packed = state.variables["quantization"]["lm_head"]["kernel"]
    assert packed.words.sharding.memory_kind == "pinned_host"
    assert packed.shape == loaded.variables["quantization"]["lm_head"]["kernel"].shape
    trimmed = held_tables(loaded.model, state.variables).trimmed(state.variables)
    ids = jnp.arange(7, dtype=jnp.int32)[None]
    apply = jax.jit(loaded.model.apply)
    np.testing.assert_array_equal(apply(trimmed, ids), apply(loaded.variables, ids))

    # The ordinary untied head reads its entire matrix just as the
    # packed one does. Its output columns aren't indexed table rows.
    from dew.interop.drawn import initialized

    decoder = models.build("causal_transformer", vocab_size=129, emb_features=16, num_heads=2,
                           num_layers=1, mlp_features=32, max_seq_len=8, tie_embeddings=False,
                           dtype="float32")
    variables = initialized(decoder, jax.random.key(0))
    dense = dataclasses.replace(layout, host_parameters=("params/lm_head/kernel",))
    hosted = jax.device_put(variables, dense.offloaded(mesh, variables))
    assert hosted["params"]["lm_head"]["kernel"].sharding.memory_kind == "pinned_host"
    scores = jax.jit(decoder.apply)
    np.testing.assert_array_equal(scores(hosted, ids), scores(variables, ids))


def test_a_distillations_shared_frozen_table_kept_on_the_host_is_one_copy_both_models_read():
    """A distillation whose student holds its n-gram table frozen and shares it with its teacher
    (`shared_frozen`), its layout keeping that table in host memory: the run holds one copy of it there, the
    teacher's tree none, and trains the student exactly as the run with the table on the device, both models
    reading their rows from it (row 19339)."""
    from dew.batch import FROZEN, freeze
    from dew.objectives import DistillationObjective
    from dew.objectives.lm import LMObjective

    model, variables, _, tables = looked_up_model("engram")
    path = tuple(tables[0])
    student = freeze(variables, lambda at: tuple(at[1:]) != path)
    objective = DistillationObjective(LMObjective(model, 7, variables=student, ema_decay=None),
                                      LMObjective(model, 7, variables=variables, ema_decay=None),
                                      shared_frozen=(path,))
    resident = fit_three_steps(objective, DEVICE)
    table = "/".join((FROZEN, *path))
    hosted = fit_three_steps(objective, dataclasses.replace(DEVICE, host_parameters=(table,)))
    assert identical(objective.student_variables(hosted.variables)["params"],
                     objective.student_variables(resident.variables)["params"])
    pinned = [jax.tree_util.keystr(at) for at, leaf in jax.tree_util.tree_leaves_with_path(hosted.variables)
              if leaf.sharding.memory_kind == "pinned_host"]
    assert len(pinned) == 1, pinned


def test_a_wider_table_reloaded_over_one_in_host_memory_is_rounded_into_host_memory():
    """A trainer's fp32 table on the device, reloaded over a bf16 one served from host memory
    (`engine.reloaded`): it lands there, each value rounded once."""
    from dew.inference.engine import reloaded

    device = jax.sharding.make_single_device_sharding(jax.devices()[0])
    trained = jax.device_put(jnp.arange(32, dtype=jnp.float32).reshape(8, 4) / 3, device)
    served = jax.device_put(jnp.zeros((8, 4), jnp.bfloat16), device.with_memory_kind("pinned_host"))
    table = reloaded({"table": trained}, {"table": served})["table"]
    assert table.sharding == served.sharding and table.dtype == jnp.bfloat16
    np.testing.assert_array_equal(table, trained.astype(jnp.bfloat16))


@pytest.mark.mesh(devices=2)
def test_a_prefill_mesh_keeps_a_lookup_table_in_host_memory_as_its_server_does():
    """A server that prefills on a mesh of its own over a decoder whose n-gram table lies in host memory: the
    copy of the weights there keeps the table in host memory too (it lay in that mesh's device memory whole),
    after a reload as before, and each request draws what it draws over a table on the device."""
    from dew.inference import TextGeneration
    from dew.inference.serving import Server
    from dew.nn.host_memory import on_host
    from dew.training import MeshSpec

    model, variables, hosted, tables = looked_up_model("engram")
    greedy = Sampling(temperature=0.0)
    lone = TextGeneration(model, variables, sampling=greedy)
    server = Server.from_task(TextGeneration(model, hosted, sampling=greedy), slots=2, capacity=32,
                              prefill_mesh=MeshSpec().build(jax.devices()[1:2]))
    prompts = [np.arange(1, 8, dtype=np.int32) % VOCAB, np.arange(3, 12, dtype=np.int32) % VOCAB]
    for reloads in range(2):
        assert server.programs.apart is not None
        kept = [leaf for leaf in jax.tree.leaves(server.programs.apart.variables) if on_host(leaf)]
        assert len(kept) == len(tables)
        tickets = [server.submit(prompt, 8, key=key) for key, prompt in enumerate(prompts)]
        server.run()
        for key, (ticket, prompt) in enumerate(zip(tickets, prompts, strict=True)):
            np.testing.assert_array_equal(np.asarray(ticket.result().tokens),
                                          np.asarray(lone(prompt[None], 8, key=key).tokens))
        if not reloads:
            server.reload(variables)


@COMPILES_ON_CPU
def test_a_host_tables_lookup_compiles_for_a_gpu_with_the_table_left_in_host_memory():
    """The rows of a 65536-row table in host memory (`host_memory.rows_at`), compiled by XLA for a B300: the
    table is the program's one host argument, and the device memory the whole program takes, its arguments,
    temporaries and outputs, is a small part of the table's."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    from kernel_compile import compiling_for

    from dew.nn.host_memory import rows_at
    from dew.nn.kernels.generation import compile_only_gpus

    mesh = Mesh(np.array(compile_only_gpus("sm103")), ("data",))
    on_gpu = NamedSharding(mesh, PartitionSpec())
    table = jax.ShapeDtypeStruct((65536, 256), jnp.bfloat16, sharding=on_gpu.with_memory_kind("pinned_host"))
    ids = jax.ShapeDtypeStruct((4, 8), jnp.int32, sharding=on_gpu)
    with compiling_for("sm103", mesh):
        compiled = jax.jit(rows_at).trace(table, ids).lower().compile()
    held, stats = table.size * table.dtype.itemsize, compiled.memory_analysis()
    assert stats is not None and stats.host_argument_size_in_bytes == held, stats
    on_device = stats.argument_size_in_bytes + stats.temp_size_in_bytes + stats.output_size_in_bytes
    assert on_device < held // 100, (stats, compiled.as_text())


def test_a_coded_table_reads_every_id_as_its_decoded_rows_on_the_host_the_device_and_a_mesh():
    """A table held as its rows' codes (`quantization.coded_tables`, `formats.CodedRows`), read by `rows_at`
    on the host and on the device, and by `blocks.host_rows` split over a mesh's tensor axis: each id's row
    its codes times its row's scale (the table decoded whole, read there), a negative id counted from its end
    and one past either end NaN through its scale, as a float table's (row 19339)."""
    from jax.sharding import NamedSharding, PartitionSpec

    from dew.mesh import DEFAULT_RULES
    from dew.nn.blocks import host_rows
    from dew.nn.host_memory import rows_at
    from dew.quantization import coded_tables
    from dew.training import MeshSpec

    rng = np.random.default_rng(19339)
    table = rng.standard_normal((24, 8)).astype(np.float32)
    stored = coded_tables({"params": {"embed": {"embedding": table}}}, sites=("embed",))
    coded = stored["quantization"]["embed"]["embedding"]
    decoded = np.asarray(coded.decoded())
    ids = jnp.asarray([[0, 23, -1], [-24, 24, -25]])
    on_device = jax.tree.map(lambda leaf: jax.device_put(leaf, jax.devices()[0]), coded)
    on_host = jax.tree.map(lambda leaf: jax.device_put(leaf, leaf.sharding.with_memory_kind("pinned_host")),
                           on_device)
    for where, held in (("device", on_device), ("pinned_host", on_host)):
        got = np.asarray(jax.jit(rows_at)(held, ids))
        np.testing.assert_array_equal(got[0], decoded[[0, 23, 23]])
        np.testing.assert_array_equal(got[1, 0], decoded[0])
        assert np.isnan(got[1, 1:]).all(), where
    mesh = MeshSpec(tensor=2).build(jax.devices()[:4])
    real = rng.integers(-24, 24, (2, 6)).astype(np.int32)
    with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES):
        split = NamedSharding(mesh, PartitionSpec("tensor"), memory_kind="pinned_host")
        hosted = jax.tree.map(lambda leaf: jax.device_put(np.asarray(leaf), split), coded)
        placed = jax.device_put(real, NamedSharding(mesh, PartitionSpec("data")))
        lookup = functools.partial(host_rows, dtype=jnp.float32, axes=("vocab", None))
        looked = jax.jit(lookup)(hosted, placed)
    np.testing.assert_array_equal(np.asarray(looked), decoded[real])


@pytest.mark.parametrize("dtype", [None, "bfloat16"], ids=["float32", "bfloat16"])
def test_a_tied_heads_token_table_held_as_its_rows_codes_scores_as_its_decoded_rows(dtype):
    """A tied decoder whose token table is held as its rows' codes (`quantization.coded_tables` over
    `embed_tokens`), on the device and in host memory, computing in float32 or bfloat16: its logits, its
    output table's over its final states (`head_table`, which the chunked loss scores), those logits'
    pullback to the states and a few labels' logits (`label_logits`, the table's columns) on par from
    float64 (check 1) with the decoder's over the decoded table, the rows decoded where the product reads
    them (`TokenEmbedding.contracted`; row 19592: the tied head sliced the codes' holder as a table); a bf16
    head's logits its product's rounding to bf16, as the decoded table's are (`precision.bf16_product`; row
    19623: its rows' scales multiplied that rounding, off bf16's grid). The labels' read decodes their rows
    alone: no value of the table's shape is formed or brought from the host, nor by the labels' rows a
    decision head's untied readout draws, which are the decoded table's (row 19631: the head decoded the
    whole table, every row of a host one crossing, before taking a label's columns; row 19652: its label
    rows so); and so of the decoded table held uncoded in host memory, its few rows the host's gather's
    (row 19660: such a table crossed whole)."""
    from arm_arithmetic import widened
    from arm_forms import dew_path
    from flax.traverse_util import flatten_dict, unflatten_dict

    from dew.nn import programs
    from dew.nn.protocols import head_table, label_logits
    from dew.quantization import coded_tables

    model = models.build("causal_transformer", vocab_size=VOCAB, emb_features=16, num_layers=1, num_heads=2,
                         mlp_features=32, max_seq_len=16, dtype=dtype)
    variables = nn.unbox(jax.jit(model.init)(jax.random.key(0), jnp.zeros((1, 4), jnp.int32)))
    coded = coded_tables(variables, sites=("embed_tokens",))
    held = coded["quantization"]["embed_tokens"]["embedding"]
    decoded = {**variables, "params": unflatten_dict({**flatten_dict(variables["params"]),
                                                      ("embed_tokens", "embedding"): held.decoded()})}
    hosted = {**coded, "quantization": jax.tree.map(
        lambda leaf: jax.device_put(leaf, leaf.sharding.with_memory_kind("pinned_host")),
        coded["quantization"])}
    # The decoded table itself, uncoded, in host memory (row 19660).
    table = held.decoded()
    table = jax.device_put(table, table.sharding.with_memory_kind("pinned_host"))
    plain = {**decoded, "params": unflatten_dict({**flatten_dict(decoded["params"]),
                                                  ("embed_tokens", "embedding"): table})}

    labels = ((3, 17), (5, 29))

    def scores(model, variables, tokens, cotangent) -> tuple[jax.Array, ...]:
        hidden = model.apply(variables, tokens, method="hidden_states")
        logits, pullback = jax.vjp(head_table(model, variables).logits, hidden)
        (states,) = pullback(cotangent.astype(logits.dtype))
        return model.apply(variables, tokens), logits, states, label_logits(model, variables, hidden, labels)

    def draw(seed):
        rng = np.random.default_rng(seed)
        return (rng.integers(0, VOCAB, (2, 6)).astype(np.int32),
                rng.standard_normal((2, 6, VOCAB)).astype(np.float32))

    def on_grid(scored, _drawn):
        # A bf16 head's logits are its product's rounding to bf16, nothing scaling them past it.
        for logits in scored[:2]:
            held = np.asarray(logits, np.float32)
            np.testing.assert_array_equal(held, held.astype(jnp.bfloat16).astype(np.float32))

    run = jax.jit(functools.partial(scores, model))
    truth = jax.jit(functools.partial(scores, float64_twin(model), widened(decoded)))
    hidden = jax.ShapeDtypeStruct((2, 6, 16), jnp.dtype(dtype or jnp.float32))
    ids = jnp.asarray(labels, jnp.int32).reshape(-1)

    def label_rows(tree):
        return head_table(model, tree).rows(ids)

    for where, placed in (("device", coded), ("pinned_host", hosted), ("pinned_host uncoded", plain)):
        # The labels' columns and their rows, a decision head's untied labels' (row 19652), read alone.
        for read in (jax.make_jaxpr(functools.partial(label_logits, model, ids=labels))(placed, hidden),
                     jax.make_jaxpr(label_rows)(placed)):
            whole = [eq.primitive.name for eq in programs.equations(read.jaxpr) for out in eq.outvars
                     if isinstance(out.aval, ShapedArray) and out.aval.shape == held.shape]
            assert not whole, (where, whole)
        np.testing.assert_array_equal(np.asarray(jax.jit(label_rows)(placed)), np.asarray(jax.jit(
            lambda tree: head_table(model, tree).rows())(decoded))[np.asarray(ids)])
    for where, placed in (("device", coded), ("pinned_host", hosted)):
        assert_as_exact(lambda *drawn, placed=placed: run(placed, *drawn),
                        dew_path(lambda *drawn: run(decoded, *drawn)), draw,
                        f"a tied head's table in {where} memory", seeds=CODED_HEAD_SEEDS, truth_fn=truth,
                        held=None if dtype is None else on_grid)


def test_a_part_moved_onto_another_platforms_devices_is_sent_by_a_device_of_theirs_in_its_holders_process():
    """The parts of an array a CPU-owned run's devices hold over two processes, moved onto a GPU mesh whose
    devices of each process take the other's rows (`regions.moved`'s exchange, a server's reload): each part
    sent by a GPU of its holder's process, copied there first, so every send and take of the exchange's one
    collective is a GPU's (row 19828: its mesh held both platforms' devices, which two clients hold)."""
    from dew.distributed.regions import _moves

    @dataclasses.dataclass(frozen=True)
    class Device:
        id: int
        platform: str
        process_index: int

    cpus, gpus = ([Device(first + index, platform, index // 2) for index in range(4)]
                  for first, platform in ((0, "cpu"), (8, "gpu")))
    rows = [((2 * index, 2 * index + 2), (0, 4)) for index in range(4)]
    moves = _moves(dict(zip(cpus, rows, strict=True)), dict(zip(gpus[::-1], rows, strict=True)))
    assert sorted(meet for *_, meet, _ in moves) == rows
    for sender, taker, part, meet, holder in moves:
        assert (sender.platform, taker.platform, holder.platform) == ("gpu", "gpu", "cpu")
        assert sender.process_index == holder.process_index != taker.process_index and part == meet


def test_a_shard_joined_of_parts_it_lands_beside_is_made_on_its_device():
    """A shard made of parts that two devices hold, and of rows none holds (a padded table's), is made on the
    device it lands on (`regions.joined_on`), as the host's join makes it (`regions.joined`), none of it
    read home (row 19920: a serving shard wider than the training FSDP shards round-tripped through host
    memory)."""
    import numpy as np

    from dew.distributed.regions import joined, joined_on

    first, second, target = jax.devices()[:3]
    values = np.arange(24, dtype=np.float32).reshape(6, 4)
    parts = {((0, 2), (0, 4)): jax.device_put(values[:2], first),
             ((2, 4), (0, 4)): jax.device_put(values[2:4], second)}
    region = ((1, 5), (0, 4))
    made = joined_on(parts, region, np.float32, target)
    assert made.devices() == {target}
    np.testing.assert_array_equal(np.asarray(made), joined(parts, region, np.float32))
