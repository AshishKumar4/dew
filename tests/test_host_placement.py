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
from affine_run import BATCH, Counting, Features, Replaying, Spread, val_batches
from flax import linen as nn
from generation_support import COMPILES_ON_CPU
from jax.core import ShapedArray
from model_support import float64_twin
from placement_parity import layouts_agree, x64
from process_support import run_pool
from reference_error import assert_as_exact
from selection_margins import MARGIN, top_margin

from dew.data.dataset import Loader
from dew.inference.banks import HeldBanks
from dew.nn.kv_cache import row_axis
from dew.nn.numerics import Dtypes, Numerics
from dew.registry import models
from dew.sampling.text import Sampling, generate
from dew.training import Checkpoints, Layout, MeshSpec, Trainer

DEVICE = Layout(min_shard=1, tolerance=1.0)
HOST = Layout(min_shard=1, tolerance=1.0, host=("opt_state", "ema"))
BANKS = Layout(min_shard=1, tolerance=1.0, host_parameters=("params/layers_*",))


def fit(layout, directory, steps, optimizer=None, **options):
    checkpoints = Checkpoints(str(directory), keep=3)
    # A validation pass needs a consumer, so the objective that scores
    # features stands in for the plain regression and a metric reads them.
    trainer = Trainer(Features(), optimizer or optax.adam(0.1), key=jax.random.key(0),
                      layout=layout, checkpoints=checkpoints, **options)
    data = Loader(
        train=lambda partition: Counting(), val=lambda partition: val_batches()(), records=None, batch=BATCH
    )
    state = trainer.fit(data, steps=steps, log_every=1, eval_every=2, checkpoint_every=2,
                        metrics=(Spread([]),))
    checkpoints.wait()
    return state


def trained(layout, seed, steps, optimizer=None, **options):
    """`steps` updates of the affine model from the start `seed` draws, without evaluation or checkpoints:
    a check-1 arm's run (`layouts_agree`), in float64 where the process runs in it."""
    wide = x64()

    def stream(partition):
        def held(value):
            floating = np.issubdtype(np.asarray(value).dtype, np.floating)
            return np.asarray(value, np.float64) if wide and floating else value
        return (jax.tree.map(held, batch) for batch in Counting())

    trainer = Trainer(Features(), optimizer or optax.adam(0.1), key=jax.random.key(int(seed)),
                      layout=layout, numerics=Numerics(Dtypes(params="float64")) if wide else None, **options)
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
                      layout=layout, diloco=diloco)
    start = int(options["state"].step) if "state" in options else 0
    return trainer.fit(data, steps=options.pop("steps", start + 3), log_every=3, **options)


def frozen_engram_run(*, coded=False):
    """A LoRA run over `looked_up_model`'s engram decoder, its n-gram table of 168 rows frozen, and the
    layout that keeps that table in host memory, by its path."""
    from dew.batch import FROZEN
    from dew.lora import LoRA
    from dew.nn.dense import QUANTIZATION
    from dew.objectives.lm import LMObjective
    from dew.quantization import frozen_storage

    model, variables, _, tables = looked_up_model("engram")
    adapter = LoRA(rank=2, modules=("q_proj",)).apply(model, variables, key=0)
    held = (frozen_storage(adapter.model, adapter.variables, jnp.ones((1, 7), jnp.int32),
                           tables=("/".join(tables[0][:-1]),)) if coded else adapter.variables)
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
                       layout={"host": layout, "device": DEVICE}[placed],
                       numerics=Numerics(Dtypes(params="float64")) if wide else None)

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
    (`quantization.frozen_storage`), its layout keeping that table in host memory (`Layout.host_parameters`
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


def test_a_source_loads_with_its_token_table_in_host_memory():
    """`Layout.host_parameters` names a source's token table, which its layers read by its rows: the load
    places it in pinned host memory and every other weight where a layout naming none does, and the task
    draws the same. A layer's own weights, which nothing in a loaded model fetches, are refused before any
    weight moves."""
    from dew.inference import TextGeneration
    from dew.inference.loading import pipeline

    source = Path(__file__).parent / "fixtures" / "hf" / "llama-tiny"
    prompt = [[1, 2, 3, 4]]

    def served(*hosted: str):
        task = pipeline(str(source), mesh=MeshSpec(), dtype="float32",
                        layout=dataclasses.replace(DEVICE, host_parameters=hosted))
        assert isinstance(task, TextGeneration)
        kinds = {jax.tree_util.keystr(path): leaf.sharding.memory_kind
                 for path, leaf in jax.tree_util.tree_leaves_with_path(task.variables)}
        return kinds, np.asarray(task(prompt, max_new_tokens=4, key=0).tokens)

    resident, drawn = served()
    (table,) = [path for path in resident if "embed" in path]
    name = "/".join(part.strip("[]'") for part in table.split("']['"))
    hosted, mine = served(name)
    assert hosted == {**resident, table: "pinned_host"} and set(resident.values()) == {"device"}
    np.testing.assert_array_equal(mine, drawn)
    with pytest.raises(ValueError):
        served("params/layers_*")


def test_a_boxed_tree_names_its_own_token_table_for_host_memory():
    """A model's own draw, whose boxes carry its axes, places the table `Layout.host_parameters` names in
    host memory with no table of axes beside it, and a layer's weights are refused as a source's are."""
    from dew.inference.loading import place

    model = models.build("causal_transformer", vocab_size=VOCAB, emb_features=16, num_layers=1, num_heads=2,
                         mlp_features=32, max_seq_len=8, dtype="float32")
    boxed = jax.jit(model.init)(jax.random.key(0), jnp.zeros((1, 4), jnp.int32))
    layout = dataclasses.replace(DEVICE, host_parameters=("params/embed_tokens/embedding",))
    placed = jax.tree_util.tree_leaves_with_path(nn.unbox(place(boxed, MeshSpec(), layout)))
    assert [jax.tree_util.keystr(path) for path, leaf in placed
            if leaf.sharding.memory_kind == "pinned_host"] == ["['params']['embed_tokens']['embedding']"]
    with pytest.raises(ValueError):
        place(boxed, MeshSpec(), dataclasses.replace(DEVICE, host_parameters=("params/layers_*",)))


def test_a_sources_options_state_the_dtype_its_task_stores_it_in():
    """`pipeline(source, options=SourceOptions(param_dtype=...))` stores the source's parameters in the dtype
    its options state, as a run's `--source.param-dtype` does and as `param_dtype` itself; the two stated
    apart are refused."""
    from dew.config import SourceOptions
    from dew.inference import TextGeneration
    from dew.inference.loading import pipeline

    source = str(Path(__file__).parent / "fixtures" / "hf" / "llama-tiny")
    options = SourceOptions(param_dtype="bfloat16")

    def stored(**asked) -> set:
        task = pipeline(source, dtype="float32", **asked)
        assert isinstance(task, TextGeneration)
        return {leaf.dtype for leaf in jax.tree.leaves(task.variables["params"])}

    assert stored(options=options) == stored(param_dtype=jnp.bfloat16) == {jnp.dtype(jnp.bfloat16)}
    assert stored() != stored(options=options)
    with pytest.raises(ValueError):
        stored(options=options, param_dtype="float32")
