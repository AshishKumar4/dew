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
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import BATCH, Counting, Features, Spread, val_batches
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
from dew.training import Checkpoints, Layout, Trainer, TrainerAdvanced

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
    from dew.optim import Cosine, OptimConfig

    def run(layout):
        return trained(layout, 0, 4, optimizer=OptimConfig(lr=0.1, schedule=Cosine(warmup_steps=1)))

    on_host, on_device = run(HOST), run(DEVICE)
    scalars = [leaf for leaf in jax.tree.leaves(on_host.opt_state) if leaf.ndim == 0]
    assert scalars and memory_kinds(scalars) == {"device"}
    assert identical(on_host.variables, on_device.variables)
    assert identical(jax.device_get(on_host.opt_state), jax.device_get(on_device.opt_state))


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


def pair(**overrides):
    """The plain decoder, its banked twin, and the weights of both."""
    fields = {**SHAPE, **overrides}
    plain = models.build("causal_transformer", **fields)
    scanned = models.build("causal_transformer", **fields)
    tokens = jnp.asarray(
        np.random.default_rng(0).integers(1, VOCAB, size=(2, PROMPT)), jnp.int32)
    return plain, scanned, nn.unbox(plain.init(jax.random.key(0), tokens)), tokens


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
    before = np.asarray(plain.apply(variables, tokens))
    resident, on_host = stores(scanned, variables)
    banks = [name for name in on_host["params"] if name.startswith("layers_")]
    assert memory_kinds({name: on_host["params"][name] for name in banks}) == {"pinned_host"}
    assert memory_kinds(resident["params"]) == {"device"}
    assert all(not leaf.is_deleted() for leaf in jax.tree.leaves(variables))
    after = np.asarray(plain.apply(variables, tokens))
    np.testing.assert_array_equal(after, before)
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
        assert all(value["spec"].startswith("P(None") for value in banks.values())
        assert any(value["shard"] != value["shape"] for value in banks.values())


class RecordedBank:
    """A bank that records the shape of each piece of it read to the host (`np.asarray`), its pieces taken
    by indexing as an array's are."""

    def __init__(self, held: np.ndarray, read: list):
        self.held, self.read = held, read
        self.shape, self.dtype = held.shape, held.dtype

    def __getitem__(self, key):
        return RecordedBank(self.held[key], self.read)

    def __array__(self, dtype=None, copy=None):
        self.read.append(self.held.shape)
        return self.held if dtype is None else self.held.astype(dtype)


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


@pytest.mark.parametrize("mode", ["plain", "holding", "scaled"])
def test_an_accumulating_steps_host_optimizer_state_moves_only_in_its_commits_branch(mode):
    """A causal decoder's step of four microbatches an update, its Adam state on the host, compiled ahead for
    one compile-only H100, plain, held back two updates at a time (`optax.MultiSteps`, taken whole or not on
    its new state finite) or under a dynamic loss scale (its committed state's first leaf not finite read):
    every move of the moments between host and device (XLA's copy-start) is inside the branch of the
    conditional that commits, none in the program a microbatch that commits nothing runs (row 15785:
    every microstep fetched and stored the whole optimizer state)."""
    import collections

    from test_compile_ahead import gpus

    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.objectives.lm import LMObjective
    from dew.telemetry import hlo
    from dew.training import MeshSpec
    from dew.training.ahead import compile_ahead

    seq, rows, vocab = 256, 8, 4096
    model = CausalTransformer(vocab_size=vocab, emb_features=256, num_heads=4, mlp_features=1024,
                              num_layers=2, max_seq_len=seq)
    optimizer = (optax.MultiSteps(optax.adam(1e-3), 2).gradient_transformation() if mode == "holding"
                 else optax.adam(1e-3))
    trainer = Trainer(LMObjective(model, seq_len=seq), optimizer, key=jax.random.key(0), split=4,
                      mesh=MeshSpec().build(gpus("sm90", 1)),
                      advanced=TrainerAdvanced(layout=HOST, dynamic_scale=mode == "scaled"))
    compile_ahead(trainer, {"text": (np.arange(rows * (seq + 1)).reshape(rows, seq + 1) * 7 % vocab
                                     ).astype(np.int32)})
    module = hlo.walk(trainer.executable.runtime_executable().hlo_modules()[0])
    # A predicated conditional calls its true branch first.
    committing = {instruction.called_computation_ids[0] for computation in module.computations
                  for instruction in computation.instructions if instruction.opcode == "conditional"}
    moved = collections.Counter(computation.id for computation in module.computations
                                for instruction in computation.instructions
                                if instruction.opcode == "copy-start")
    assert moved and set(moved) <= committing, (moved, committing)


def test_a_held_back_update_with_an_infinite_injected_bound_on_the_host_trains_as_on_the_device():
    """An optimizer held back two updates at a time (`optax.MultiSteps`) behind a clip whose injected bound
    is infinite, a legal control value (`checked` reads past it), its state on the host: its updates are
    taken, not rejected as not finite, and it trains the resident run's model exactly (review of row
    15785: the host fields' finiteness read raw rejected every attempt)."""
    import math

    def optimizer():
        return optax.MultiSteps(optax.chain(optax.inject_hyperparams(optax.clip)(max_delta=math.inf),
                                            optax.adam(0.1)), 2).gradient_transformation()

    on_host, on_device = (trained(layout, 0, 4, optimizer=optimizer()) for layout in (HOST, DEVICE))
    # Four steps, every second applying the update held back.
    assert int(on_host.updates) == int(on_device.updates) == 2, (on_host.updates, on_device.updates)
    assert identical(on_host.variables, on_device.variables)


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
    prompts = [np.arange(1, 8, dtype=np.int32) % VOCAB, np.arange(3, 12, dtype=np.int32) % VOCAB]

    def drawn(server):
        tickets = [server.submit(prompt, 8, key=key) for key, prompt in enumerate(prompts)]
        server.run()
        return [np.asarray(ticket.result().tokens) for ticket in tickets]

    def kinds(server):
        return {jax.tree_util.keystr(path): leaf.sharding.memory_kind
                for path, leaf in jax.tree_util.tree_leaves_with_path(server.variables)}

    before = drawn(resident)
    for mine, theirs in zip(drawn(served), before, strict=True):
        np.testing.assert_array_equal(mine, theirs)
    on_host = [path for path, kept in kinds(served).items() if kept == "pinned_host"]
    assert kinds(served).keys() == kinds(resident).keys() and len(on_host) == len(tables), on_host

    tokens = jnp.asarray(prompts[0])[None]
    traced = jax.make_jaxpr(model.apply)(hosted, tokens)
    moved = [eq.outvars[0].aval for eq in programs.equations(traced.jaxpr)
             if eq.primitive.name == "device_put"]
    crossed = [aval.size for aval in moved if isinstance(aval, ShapedArray)
               and aval.memory_space is jax.memory.Space.Device]
    assert crossed and max(crossed) < entries, crossed

    fresh = {**variables, "params": jax.tree.map(lambda leaf: jnp.roll(leaf, 1, axis=0), variables["params"])}
    for server in (resident, served):
        server.reload(fresh)
    after = drawn(resident)
    for mine, theirs in zip(drawn(served), after, strict=True):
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


def fit_three_steps(objective, layout: Layout):
    """`objective` trained three steps of SGD on a row a device of fixed tokens, placed by `layout`."""
    rows = jax.device_count()
    tokens = (np.arange(8 * rows).reshape(rows, 8) % VOCAB).astype(np.int32)
    data = Loader(train=lambda partition: iter([{"text": tokens}] * 3), val=None, records=rows, batch=rows)
    trainer = Trainer(objective, optax.sgd(0.1), key=jax.random.key(3),
                      advanced=TrainerAdvanced(layout=layout))
    return trainer.fit(data, steps=3, log_every=3)


def test_a_fit_keeping_a_trained_lookup_table_in_host_memory_is_refused_naming_it():
    """A run that trains its n-gram table, its layout keeping that table in host memory, is refused as its
    step is placed, a layout it does not run (`LayoutRefused`): its layers read a table there by its rows,
    and the step's gradient of it lies on the device (row 19525), where the step failed on its gradient's
    memory space."""
    from dew.mesh import LayoutRefused
    from dew.objectives.lm import LMObjective

    model, variables, _, tables = looked_up_model("engram")
    objective = LMObjective(model, 7, variables=variables, ema_decay=None)
    layout = dataclasses.replace(DEVICE, host_parameters=("/".join(("params", *tables[0])),))
    with pytest.raises(LayoutRefused):
        fit_three_steps(objective, layout)


@pytest.mark.parametrize("coded", [False, True], ids=["float", "coded"])
def test_a_lora_runs_frozen_lookup_table_kept_on_the_host_trains_as_on_the_device(coded):
    """A LoRA run over a decoder whose n-gram table its frozen base holds, or holds as its rows' codes
    (`quantization.coded_tables`), its layout keeping that table in host memory (`Layout.host_parameters`
    over the frozen collection, `Layout.hosted`; row 19339: a fit's placement read no pattern, and a layer
    fetched a frozen base's table whole): it trains the factors the run with every weight on the device
    trains, exactly, and its table stays in host memory through it."""
    from dew.batch import FROZEN
    from dew.lora import LoRA
    from dew.nn.dense import QUANTIZATION
    from dew.objectives.lm import LMObjective
    from dew.quantization import coded_tables

    model, variables, _, tables = looked_up_model("engram")
    adapter = LoRA(rank=2, modules=("q_proj",)).apply(model, variables, key=0)
    held = (coded_tables(adapter.variables, sites=("/".join(tables[0][:-1]),)) if coded
            else adapter.variables)
    objective = LMObjective(adapter.model, 7, variables=held, ema_decay=None)
    table = (QUANTIZATION if coded else FROZEN, *tables[0])
    resident = fit_three_steps(objective, DEVICE)
    hosted = fit_three_steps(objective, dataclasses.replace(DEVICE, host_parameters=("/".join(table),)))
    assert identical(hosted.variables["params"], resident.variables["params"])
    kinds = {tuple(jax.tree_util.keystr((key,), simple=True) for key in path): leaf.sharding.memory_kind
             for path, leaf in jax.tree_util.tree_leaves_with_path(hosted.variables)}
    pinned = {path for path, kind in kinds.items() if kind == "pinned_host"}
    assert pinned and {path[:len(table)] for path in pinned} == {table}, kinds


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


def test_a_host_table_reads_every_id_as_a_device_table_does():
    """`host_memory.rows_at` over a table in host memory and over the same one on the device: a negative id
    counts from the table's end, and one past either end reads NaN, no other row."""
    from dew.nn.host_memory import rows_at

    table = jax.device_put(np.random.default_rng(19339).standard_normal((3, 4, 2)).astype(np.float32))
    hosted = jax.device_put(table, table.sharding.with_memory_kind("pinned_host"))
    ids = jnp.asarray([[0, 11, -1], [-12, 12, -13]])
    mine, theirs = (np.asarray(jax.jit(rows_at)(held, ids)) for held in (hosted, table))
    np.testing.assert_array_equal(mine, theirs)
    assert np.isnan(mine[1, 1:]).all() and np.isfinite(mine[0]).all() and np.isfinite(mine[1, 0]).all()


def test_a_host_table_split_over_a_mesh_reads_the_rows_the_whole_table_holds():
    """A lookup of a table in host memory whose rows a mesh's tensor axis splits (`blocks.host_rows`), its ids
    split over the data axis beside it: each device's rows are the whole table's, a negative id counted from
    its end, whether its rows are one axis of the table or two."""
    from jax.sharding import NamedSharding, PartitionSpec

    from dew.mesh import DEFAULT_RULES
    from dew.nn.blocks import host_rows
    from dew.training import MeshSpec

    mesh = MeshSpec(tensor=2).build(jax.devices()[:4])
    rng = np.random.default_rng(19339)
    whole = rng.standard_normal((24, 4)).astype(np.float32)
    ids = rng.integers(-24, 24, (2, 6)).astype(np.int32)
    for shape, axes in (((24, 4), ("vocab", None)), ((4, 6, 4), ("vocab", None, "embed"))):
        with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES):
            split = NamedSharding(mesh, PartitionSpec("tensor"), memory_kind="pinned_host")
            table = jax.device_put(whole.reshape(shape), split)
            placed = jax.device_put(ids, NamedSharding(mesh, PartitionSpec("data")))
            lookup = functools.partial(host_rows, dtype=jnp.float32, axes=axes)
            looked = jax.jit(lookup)(table, placed)
        np.testing.assert_array_equal(np.asarray(looked), whole[ids])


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
