"""Distillation over banked layer stacks: a run whose CPU owns its variables (`Layout(host=...)`) over scanned
stacks, each run of layers a bank, its student sharing frozen rows with its teacher (`shared_frozen`); and a
fetched stack reading a leaf a row an iteration where each row lies (`decoder_stack.LAYER_ROWS`), a row of
another bank among them (`host_memory.BankRow`)."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import linen as nn
from flax.traverse_util import flatten_dict, unflatten_dict
from reference_error import assert_as_exact, assert_rows_near

from dew.batch import FROZEN, at_path, freeze, leaves_by_path
from dew.checkpoints import Checkpoints
from dew.distributed.host import companion_mesh
from dew.inference.banks import holds_banks, placed_rows, spread
from dew.nn import programs
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_stack import LAYER_ROWS, Loop, rowed
from dew.nn.backbones.layer_names import StoredRow, group_layers
from dew.nn.cross_pass import CrossPass
from dew.nn.host_memory import BankRow
from dew.nn.kernels import generation
from dew.nn.sharding import drop_leading
from dew.objectives import DistillationObjective
from dew.objectives.base import TEACHER, Step
from dew.objectives.lm import LMObjective
from dew.training import Layout, MeshSpec, Trainer, TrainerAdvanced
from dew.training.execution import HostExecution, stack_sites

MODEL = CausalTransformer(vocab_size=32, num_layers=2, emb_features=16, num_heads=2, num_kv_heads=2,
                          head_dim=8, mlp_features=32, max_seq_len=16, dtype="float32")
BATCH = {"text": jax.random.randint(jax.random.key(5), (2, 9), 0, 32)}
HOSTED = TrainerAdvanced(layout=Layout(host=("variables",), min_shard=1, tolerance=1.))
SHARING = {
    # Layer 0 frozen and shared alone, a row of the run (row 19304: the teacher's run lost it).
    "a run's row": (lambda path: "layers_0" not in path, MODEL),
    # Every norm frozen and shared, each run's whole (row 19303: each bank was left at every layer's path).
    "a run's rows whole": (lambda path: "norm" not in path[-2], MODEL),
    # Every layer frozen and shared, the student holding each a bank of its own: the teacher holds nothing
    # of the run its scan fetches them in.
    "a run's rows, each its own bank": (lambda path: not any(name.startswith("layers_") for name in path),
                                        MODEL.clone(bank_layers=1)),
}
"""What each case trains of the student, and the student's model."""
STEP_ROUNDING = 2.0 ** -14
"""One SGD step's float32 rounding between two programs reading the same weights, the teacher's rows read in
place against its own bank: a teacher reading another row moves its update by 1e-2 and more."""


def drawn():
    return nn.unbox(MODEL.init(jax.random.key(3), jnp.ones((1, 8), jnp.int32)))


def trainer(objective, **options) -> Trainer:
    return Trainer(objective, optax.sgd(1.0), key=jax.random.key(7),
                   mesh=MeshSpec().build(jax.devices()[:1]), **options)


def distilled(trainable, shared_frozen, model=MODEL):
    """A student frozen where `trainable` says not, beside a teacher of the same draw, sharing
    `shared_frozen`; and both objectives."""
    student = LMObjective(model, 8, ema_decay=None, variables=freeze(drawn(), trainable))
    teacher = LMObjective(MODEL, 8, ema_decay=None, variables=drawn())
    return DistillationObjective(student, teacher, alpha=0.25, shared_frozen=shared_frozen), student, teacher


@pytest.mark.parametrize("sharing", sorted(SHARING))
def test_a_hosted_distillation_reads_its_students_banked_rows_where_they_lie(sharing, monkeypatch, tmp_path):
    """A run whose CPU owns its variables over scanned stacks, its student sharing its frozen rows with its
    teacher (row 19304), steps as the run sharing none, each shared row read where the student's state holds
    it: a run's rows whole its bank itself, a run's row the bank's row read in place (`BankRow`), rows each
    its own bank those banks, no second bank of them made. The objectives it placed keep their layers'
    shapes (row 19303), are checked reading none of the rows their placed banks hold, and draw and seed
    another run the rows those banks hold: on two devices, where it names no layer scan, its teacher's runs
    banked as the hosted run banked them, each bank the held rows' own, and steps as a run naming plain
    layers, whose teacher keeps its layers; its loss over its banks bit for bit its loss over their layers;
    and a run resuming the plain run's checkpoint, its teacher stored on its layers, reads them into its
    banks (row 19635)."""
    trainable, model = SHARING[sharing]
    shared = tuple(sorted(leaves_by_path(freeze(drawn(), trainable)[FROZEN])))
    with generation.chosen(layer_scan="scanned"):
        objective, student, teacher = distilled(trainable, shared, model)
        hosted = trainer(objective, advanced=HOSTED)
        state = hosted.fit(BATCH, steps=1, log_every=100)
        unshared, _, _ = distilled(trainable, (), model)
        alone = trainer(unshared, advanced=HOSTED).fit(BATCH, steps=1, log_every=100)
    assert int(state.step) == int(alone.step) == 1
    for (path, got), want in zip(jax.tree_util.tree_leaves_with_path(state.variables["params"]),
                                 jax.tree.leaves(alone.variables["params"]), strict=True):
        assert_rows_near(np.asarray(got), np.asarray(want), jax.tree_util.keystr(path), scaled=STEP_ROUNDING)

    # The teacher's snapshot tree as its step reads it: the student's rows, not a copy of them.
    with generation.chosen(layer_scan="scanned"):
        sites = stack_sites(objective, objective.drawn_shapes())
        mesh = hosted.device_mesh
        execution = HostExecution(objective, hosted.layout, mesh, companion_mesh(mesh), sites)
        with jax.set_mesh(execution.cpu):
            store = execution.snapshot(state.variables)
        joined = objective._teacher_variables(store)
    (run,) = [name for site in sites if site.root for name in site.view.bank_names()
              if len(group_layers(name) or ()) > 1]
    banks = flatten_dict(store["params"].get(run, {}))
    for path in shared:
        if path[0] not in ("layers_0", "layers_1"):
            continue
        inner, row = path[1:], int(path[0][-1])
        if sharing == "a run's rows whole":
            assert flatten_dict(joined["params"][run])[inner] is banks[inner]
            continue
        read = flatten_dict(joined[LAYER_ROWS][run]["params"][LAYER_ROWS][str(row)])[inner]
        if model is MODEL:
            assert isinstance(read, BankRow) and read.bank is banks[inner] and read.index == (row,)
        else:
            assert read is at_path(store["params"], path)
        assert inner not in flatten_dict(joined["params"].get(run, {}))
        assert at_path(joined["params"], path) is None

    canonical = jax.tree.map(np.shape, drawn())
    assert jax.tree.map(np.shape, teacher.held_variables()) == canonical
    split = jax.tree.map(np.shape, freeze(drawn(), trainable))
    assert jax.tree.map(np.shape, student.held_variables()) == split

    def unread(*_):
        raise AssertionError("a check of a run's state read a placed bank's row")

    with monkeypatch.context() as patched, generation.chosen(layer_scan="scanned"):
        patched.setattr(StoredRow, "__array__", unread)
        patched.setattr(StoredRow, "__jax_array__", unread)
        trainer(DistillationObjective(student, teacher, alpha=0.25, shared_frozen=shared),
                advanced=HOSTED).validate()
    def placed(sharing=shared, **options) -> Trainer:
        return Trainer(DistillationObjective(student, teacher, alpha=0.25, shared_frozen=sharing),
                       optax.sgd(1.0), key=jax.random.key(7), mesh=MeshSpec(fsdp=2).build(jax.devices()[:2]),
                       **options)

    with generation.chosen(layer_scan="plain"):
        plain = placed(checkpoints=Checkpoints(str(tmp_path))).fit(BATCH, steps=1, checkpoint_every=1,
                                                                   log_every=100)
    again = placed()
    seeded = again.fit(BATCH, steps=1, log_every=100)
    resumed = placed(checkpoints=Checkpoints(str(tmp_path))).fit(BATCH, steps=2, resume="require",
                                                                 log_every=100)
    assert int(seeded.step) == 1 and int(resumed.step) == 2
    assert not holds_banks(plain.variables[TEACHER])
    hosted_teacher = jax.tree.structure(state.variables[TEACHER])
    assert jax.tree.structure(seeded.variables[TEACHER]) == jax.tree.structure(resumed.variables[TEACHER]) \
        == hosted_teacher
    teacher_banks = {keys: bank for keys, bank in flatten_dict(seeded.variables[TEACHER]["params"]).items()
                     if any(len(group_layers(name) or ()) > 1 for name in keys)}
    assert bool(teacher_banks) is (sharing == "a run's rows whole"), sorted(teacher_banks)
    for path, held in leaves_by_path(freeze(drawn(), trainable)[FROZEN]).items():
        np.testing.assert_array_equal(np.asarray(leaves_by_path(seeded.variables[FROZEN])[path]), held)
    for state in (seeded, resumed):
        for path, held in leaves_by_path(spread(state.variables[TEACHER]["params"], placed_rows)).items():
            np.testing.assert_array_equal(np.asarray(held), leaves_by_path(drawn()["params"])[path])
    for (path, got), want in zip(jax.tree_util.tree_leaves_with_path(seeded.variables["params"]),
                                 jax.tree.leaves(plain.variables["params"]), strict=True):
        assert_rows_near(np.asarray(got), np.asarray(want), jax.tree_util.keystr(path), scaled=STEP_ROUNDING)
    # Each bank the held rows' own: the teacher's objective holds the state's bank's row where each row was,
    # no copy of it made (a teacher sharing none, whose held tree is its objective's own).
    whole = placed(()).fit(BATCH, steps=1, log_every=100)
    banks = {keys: bank for keys, bank in flatten_dict(whole.variables[TEACHER]["params"]).items()
             if any(len(group_layers(name) or ()) > 1 for name in keys)}
    assert banks
    for keys, bank in banks.items():
        (run,) = [index for index, name in enumerate(keys) if len(group_layers(name) or ()) > 1]
        for offset, layer in enumerate(group_layers(keys[run]) or ()):
            row = at_path(teacher.held_variables()["params"],
                          (*keys[:run], f"layers_{layer}", *keys[run + 1:]))
            assert isinstance(row, StoredRow) and row.bank is bank and row.index == (offset,), keys
    # Its loss over its banks bit for bit its loss over their layers, each scanned.
    objective = again.objective
    layered = {**seeded.variables, TEACHER: {**seeded.variables[TEACHER], "params": spread(
        seeded.variables[TEACHER]["params"], placed_rows)}}
    step = Step(jnp.zeros((), jnp.int32), jax.random.key(6), None)
    with jax.set_mesh(again.device_mesh):
        (banked_loss, _), (layered_loss, _) = (jax.jit(objective.loss)(variables, BATCH, step)
                                               for variables in (seeded.variables, layered))
    for got, want in zip(jax.tree.leaves(banked_loss), jax.tree.leaves(layered_loss), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


@pytest.mark.usefixtures("scanned_stacks")
def test_a_fetched_run_reads_a_leaf_a_row_an_iteration_where_each_row_lies():
    """A stack fetched from its host banks, one leaf of its run read a row an iteration where each lies
    (`LAYER_ROWS`): rows of another host bank (`BankRow`) beside rows on the device. Its layers' shapes are
    its banks' whole; it scores on par from float64 with the banks it was cut from (check 1) and decodes
    their greedy tokens wherever each step's choice is decided; and its forward compiles for an sm103 GPU,
    each branch's fetch of its row taken by XLA's host offloading. Every run of it stages its next layer
    while it computes one, over two banks as from whole ones: its scans run a layer fewer than their banks
    hold, the last computed as the next bank's first is staged (one such row sent every bank of the stack
    to a scan staging nothing), a run held wholly as rows among them (it held no host bank, so its stack
    fetched nothing ahead)."""
    from model_support import float64_twin
    from selection_margins import MARGIN, top_margin
    from test_host_placement import HOST_SCAN_SEEDS, VOCAB, pair, stores

    from dew.sampling.text import Sampling, generate

    plain, scanned, variables, tokens = pair(num_layers=4)
    resident, on_host = stores(scanned, variables)
    (run,) = [name for name in on_host["params"] if len(group_layers(name) or ()) > 1]
    held = flatten_dict(on_host["params"][run])
    inner = sorted(held)[0]
    bank = held.pop(inner)
    assert isinstance(bank, jax.Array) and isinstance(bank.sharding, jax.sharding.NamedSharding)
    another = jax.device_put(np.asarray(bank), bank.sharding)
    on_device = drop_leading(bank.sharding, 1).with_memory_kind("device")
    rows = [BankRow(another, (row,)) if row % 2 == 0 else jax.device_put(np.asarray(bank)[row], on_device)
            for row in range(bank.shape[0])]
    mixed = {**on_host, "params": {**on_host["params"], run: unflatten_dict(held)},
             LAYER_ROWS: {run: {"params": rowed([unflatten_dict({inner: row}) for row in rows])}}}
    assert scanned.bind(mixed).layer_shapes() == scanned.bind(on_host).layer_shapes()

    with jax.enable_x64(new_val=True):
        wide = jax.tree.map(lambda leaf: jnp.asarray(leaf, jnp.float64), variables)
        truth = jax.jit(float64_twin(plain).apply)

    def draw(seed):
        return (np.random.default_rng(seed).integers(1, VOCAB, size=tokens.shape).astype(np.int32),)

    def wide_logits(drawn_tokens):
        with jax.enable_x64(new_val=True):
            return truth(wide, jnp.asarray(drawn_tokens))

    assert_as_exact(lambda drawn_tokens: scanned.apply(mixed, jnp.asarray(drawn_tokens)),
                    lambda drawn_tokens: scanned.apply(on_host, jnp.asarray(drawn_tokens)), draw,
                    "a fetched run reading a leaf's rows where they lie", seeds=HOST_SCAN_SEEDS,
                    truth_fn=wide_logits)

    split = scanned.clone(bank_layers=2)
    _, two_banks = stores(split, variables)
    (first, second) = sorted(name for name in two_banks["params"] if len(group_layers(name) or ()) > 1)
    lone = flatten_dict(two_banks["params"][first])
    row = lone.pop(inner)
    apart = {**two_banks, "params": {**two_banks["params"], first: unflatten_dict(lone)}, LAYER_ROWS: {
        first: {"params": rowed([unflatten_dict({inner: BankRow(row, (at,))}) for at in range(2)])}}}

    def scans(model, store):
        traced = jax.make_jaxpr(model.apply)(store, tokens)
        return [equation.params["length"] for equation in programs.equations(traced.jaxpr)
                if equation.primitive.name == "scan"]

    assert second in apart["params"] and scans(split, apart) == scans(split, two_banks)
    np.testing.assert_array_equal(split.apply(apart, tokens), split.apply(two_banks, tokens))

    # A run held wholly as rows of its host bank, no bank of its own (a teacher sharing every leaf of one of
    # its layers): it stages as its bank does, a scan a layer fewer than the run's layers.
    banks = flatten_dict(on_host["params"][run])
    (count,) = {np.shape(bank)[0] for bank in banks.values()}
    whole = {**on_host, "params": {name: tree for name, tree in on_host["params"].items() if name != run},
             LAYER_ROWS: {run: {"params": rowed([unflatten_dict({path: BankRow(bank, (at,))
                                                                 for path, bank in banks.items()})
                                                 for at in range(count)])}}}
    assert scans(scanned, whole) == scans(scanned, on_host) == [count - 1]
    np.testing.assert_array_equal(scanned.apply(whole, tokens), scanned.apply(on_host, tokens))

    greedy = Sampling(temperature=0.0)
    read = generate(scanned, mixed, tokens, 4, key=0, sampling=greedy).host()
    banked = generate(scanned, on_host, tokens, 4, key=0, sampling=greedy).host()
    decisions = np.asarray(scanned.apply(resident, jnp.asarray(banked.tokens[:, :-1])),
                           np.float64)[:, banked.prompt_width - 1:]
    decided = np.all(top_margin(decisions, 1) > MARGIN, axis=-1)
    assert decided.any(), "no row's continuation is decided at every step"
    np.testing.assert_array_equal(read.tokens[decided], banked.tokens[decided])

    gpus = jax.sharding.Mesh(np.asarray(generation.compile_only_gpus("sm103", 1)), ("data",))
    whole = jax.sharding.NamedSharding(gpus, jax.sharding.PartitionSpec())
    shapes = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(
        leaf.shape, leaf.dtype, sharding=whole.with_memory_kind(leaf.sharding.memory_kind)), mixed)
    with generation.assumed("sm103"), jax.set_mesh(gpus):
        jax.jit(scanned.apply).lower(shapes, jax.ShapeDtypeStruct(tokens.shape, tokens.dtype,
                                                                  sharding=whole)).compile()



@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.parametrize("adapted", [False, True], ids=["bare", "an adapter's queries"])
def test_a_hosted_looped_stacks_later_passes_stage_their_next_layer(adapted):
    """A loop passing messages over a stack whose layers lie in host banks, run for inference, bare or
    adapted at its queries (`LoRA`, its second factors drawn): each later pass, reading the bank of block
    summaries the pass before left (`prior_bank`), stages its next layer while it computes one, as its first
    pass does, its scan a layer fewer than its run's (row 19389: a later pass fetched each layer as it ran
    it, nothing staged), each layer called at its run's own scope, where an adapter meets its targets (a
    layer bound as a model of its own left the adapter's update out), and it scores as its resident banks
    do (check 1, the truth its unrolled float64 twin)."""
    from model_support import float64_twin
    from test_host_placement import HOST_SCAN_SEEDS, VOCAB, pair, stores

    from dew.lora import LoRA

    loop = Loop(2, step_norm=False, messages=CrossPass(block_size=4, rank=4))
    plain, scanned, variables, tokens = pair(num_layers=4, loop=loop)
    if adapted:
        spec, rng = LoRA(rank=2, modules=("q_proj",)), np.random.default_rng(3)
        adapter, base = spec.apply(scanned, variables, key=1), variables
        variables = jax.tree_util.tree_map_with_path(
            lambda path, leaf: (leaf + rng.normal(0.0, 0.1, leaf.shape).astype(leaf.dtype)
                                if "lora_B" in jax.tree_util.keystr(path) else leaf), adapter.variables)
        scanned, plain = adapter.model, spec.apply(plain, base, key=1).model
    resident, on_host = stores(scanned, variables)
    traced = jax.make_jaxpr(scanned.apply)(on_host, tokens)
    lengths = [equation.params["length"] for equation in programs.equations(traced.jaxpr)
               if equation.primitive.name == "scan"]
    assert 3 in lengths and 4 not in lengths, lengths

    with jax.enable_x64(new_val=True):
        wide = jax.tree.map(lambda leaf: jnp.asarray(leaf, jnp.float64), variables)
        truth = jax.jit(float64_twin(plain).apply)

    def draw(seed):
        return (np.random.default_rng(seed).integers(1, VOCAB, size=tokens.shape).astype(np.int32),)

    def wide_logits(drawn_tokens):
        with jax.enable_x64(new_val=True):
            return truth(wide, jnp.asarray(drawn_tokens))

    assert_as_exact(lambda drawn_tokens: scanned.apply(on_host, jnp.asarray(drawn_tokens)),
                    lambda drawn_tokens: scanned.apply(resident, jnp.asarray(drawn_tokens)), draw,
                    "a hosted loop's later passes staging their next layer", seeds=HOST_SCAN_SEEDS,
                    truth_fn=wide_logits)

@pytest.mark.parametrize("sharing", ["a run's row", "a run's rows whole"])
def test_a_hosted_looped_teacher_sharing_its_students_rows_steps_as_one_sharing_none(sharing):
    """A run whose CPU owns its variables over scanned stacks, its teacher a loop passing messages (each later
    pass reading the bank of block summaries the pass before left) of the student's draw, its student sharing
    frozen rows with it: one layer whole, held as rows of the run of its two layers (one block of messages),
    or every norm, the student's banks of the run. It steps as the run sharing none, which runs too, over the
    teacher's tree the first run placed (a forward fetching its layers refused a looped pass, and a teacher's
    run held as rows reached that refusal once its rows no longer sent every run to the scan; the second run
    stacked the rows the first left on the host and on the device into one bank, which their memories
    refused)."""
    trainable, _ = SHARING[sharing]
    looped = MODEL.clone(loop=Loop(2, step_norm=False, messages=CrossPass(block_size=2, rank=4)))
    # The student's draw looped, its messages' parameters its own: sharing rows moves no value it reads.
    own, student_drawn = (flatten_dict(tree) for tree in (
        nn.unbox(looped.init(jax.random.key(3), jnp.ones((1, 8), jnp.int32))), drawn()))
    teaching = unflatten_dict({path: student_drawn.get(path, leaf) for path, leaf in own.items()})
    shared = tuple(sorted(leaves_by_path(freeze(drawn(), trainable)[FROZEN])))

    def stepped(shared_frozen):
        student = LMObjective(MODEL, 8, ema_decay=None, variables=freeze(drawn(), trainable))
        teacher = LMObjective(looped, 8, ema_decay=None, variables=teaching)
        objective = DistillationObjective(student, teacher, alpha=0.25, shared_frozen=shared_frozen)
        with generation.chosen(layer_scan="scanned"):
            hosted = trainer(objective, advanced=HOSTED)
            state = hosted.fit(BATCH, steps=1, log_every=100)
            # The teacher's tree as its step reads it.
            mesh = hosted.device_mesh
            execution = HostExecution(objective, hosted.layout, mesh, companion_mesh(mesh),
                                      stack_sites(objective, objective.drawn_shapes()))
            with jax.set_mesh(execution.cpu):
                return state, objective._teacher_variables(execution.snapshot(state.variables))

    (state, joined), (alone, _) = stepped(shared), stepped(())
    # One run of both layers holds what is shared: a layer's rows where they lie, the norms' banks.
    held = joined[LAYER_ROWS] if sharing == "a run's row" else joined["params"]
    assert any(len(group_layers(name) or ()) > 1 for name in held), sorted(held)
    assert int(state.step) == int(alone.step) == 1
    for (path, got), want in zip(jax.tree_util.tree_leaves_with_path(state.variables["params"]),
                                 jax.tree.leaves(alone.variables["params"]), strict=True):
        assert_rows_near(np.asarray(got), np.asarray(want), jax.tree_util.keystr(path), scaled=STEP_ROUNDING)
