"""Distillation over banked layer stacks: a run whose CPU owns its variables (`Layout(host=...)`) over scanned
stacks, each run of layers a bank, its student sharing frozen rows with its teacher (`shared_frozen`); and a
fetched stack reading a leaf a row an iteration where each row lies (`decoder_stack.LAYER_ROWS`), a row of
another bank among them (`host_memory.BankRow`)."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax.traverse_util import flatten_dict, unflatten_dict
from model_support import float64_twin, initialized
from reference_error import assert_as_exact, assert_rows_near
from selection_margins import MARGIN, top_margin
from test_host_placement import HOST_SCAN_SEEDS, VOCAB, pair, stores

from dew.batch import FROZEN, at_path, freeze, leaves_by_path
from dew.checkpoints import Checkpoints
from dew.distributed.host import companion_mesh
from dew.inference.banks import spread
from dew.lora import LoRA
from dew.nn import programs
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.backbones.layer_names import LAYER_ROWS, StoredRow, group_layers, holds_banks, rowed
from dew.nn.cross_pass import CrossPass
from dew.nn.host_memory import BankRow
from dew.nn.kernels import generation
from dew.nn.sharding import drop_leading
from dew.objectives import DistillationObjective
from dew.objectives.base import TEACHER, Step
from dew.objectives.lm import LMObjective
from dew.sampling.text import Sampling, generate
from dew.training import Layout, MeshSpec, Trainer, TrainerAdvanced
from dew.training.execution import HostExecution, host_bank, stack_sites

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
LOOPED = MODEL.clone(loop=Loop(2, step_norm=False, messages=CrossPass(block_size=2, rank=4)))
"""A teacher whose later pass reads the bank of block summaries its first left."""
STEP_ROUNDING = 2.0 ** -14
"""One SGD step's float32 rounding between two programs reading the same weights, the teacher's rows read in
place against its own bank: a teacher reading another row moves its update by 1e-2 and more."""


@functools.cache
def _parameters(model) -> dict[tuple[str, ...], np.ndarray]:
    """`model`'s own parameters by path, drawn once and held on the host, where no run donates them."""
    own = initialized(model, jnp.ones((1, 8), jnp.int32), key=3)
    return {path: np.asarray(leaf) for path, leaf in flatten_dict(own).items()}


def drawn(model=MODEL):
    """`model`'s parameters, `MODEL`'s of one draw whatever else it holds: arrays of the caller's own."""
    base = _parameters(MODEL)
    return unflatten_dict({path: jnp.array(base.get(path, leaf))
                           for path, leaf in _parameters(model).items()})


def trainer(objective, **options) -> Trainer:
    return Trainer(objective, optax.sgd(1.0), key=jax.random.key(7),
                   mesh=MeshSpec().build(jax.devices()[:1]), **options)


@pytest.mark.parametrize(("sharing", "teaching"), [
    *((sharing, MODEL) for sharing in SHARING), ("a run's row", LOOPED), ("a run's rows whole", LOOPED),
], ids=[*SHARING, "a run's row, its teacher looped", "a run's rows whole, its teacher looped"])
def test_a_hosted_distillation_reads_its_students_banked_rows_where_they_lie(sharing, teaching, monkeypatch,
                                                                            tmp_path):
    """A run whose CPU owns its variables over scanned stacks, its student sharing its frozen rows with its
    teacher, a loop passing messages among them, steps as the run sharing none, each shared row read where
    the student's state holds it: a run's rows whole its bank itself, a run's row the bank's row in place
    (`BankRow`), rows each its own bank those banks, no second bank of them made. The objectives it placed
    keep their layers' shapes, are checked reading none of the rows their placed banks hold, and draw and
    seed another run the rows those banks hold: on two devices, where it names no layer scan, its teacher's
    runs banked as the hosted run banked them, each bank its start made taken over, no copy of it; stepping
    as a run naming plain layers, whose teacher keeps its layers; its loss over its banks to rounding its
    loss over their layers; and a run resuming the plain run's checkpoint, its teacher stored on its layers,
    reads them into its banks (row 19635)."""
    trainable, model = SHARING[sharing]
    shared = tuple(sorted(leaves_by_path(freeze(drawn(), trainable)[FROZEN])))
    student = LMObjective(model, 8, ema_decay=None, variables=freeze(drawn(), trainable))
    teacher = LMObjective(teaching, 8, ema_decay=None, variables=drawn(teaching))
    objective, unshared = (DistillationObjective(student, teacher, alpha=0.25, shared_frozen=paths)
                           for paths in (shared, ()))
    with generation.chosen(layer_scan="scanned"):
        hosted = trainer(objective, advanced=HOSTED)
        state, alone = (run.fit(BATCH, steps=1, log_every=100)
                        for run in (hosted, trainer(unshared, advanced=HOSTED)))
        # The teacher's tree as its step reads it: the student's rows, not a copy of them.
        sites, mesh = stack_sites(objective, objective.drawn_shapes()), hosted.device_mesh
        execution = HostExecution(objective, hosted.layout, mesh, companion_mesh(mesh), sites)
        with jax.set_mesh(execution.cpu):
            store = execution.snapshot(state.variables)
        joined = objective._teacher_variables(store)
    for (path, got), want in zip(jax.tree_util.tree_leaves_with_path(state.variables["params"]),
                                 jax.tree.leaves(alone.variables["params"]), strict=True):
        assert_rows_near(np.asarray(got), np.asarray(want), jax.tree_util.keystr(path), scaled=STEP_ROUNDING)
    (run,) = {name for site in sites if site.root for name in site.view.bank_names()
              if len(group_layers(name) or ()) > 1}
    banks = flatten_dict(store["params"].get(run, {}))
    for path in (path for path in shared if path[0] in ("layers_0", "layers_1")):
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

    for side, tree in ((teacher, drawn(teaching)), (student, freeze(drawn(), trainable))):
        assert jax.tree.map(np.shape, side.held_variables()) == jax.tree.map(np.shape, tree)

    def unread(*_):
        raise AssertionError("a check of a run's state read a placed bank's row")

    with monkeypatch.context() as patched, generation.chosen(layer_scan="scanned"):
        patched.setattr(StoredRow, "__array__", unread)
        patched.setattr(StoredRow, "__jax_array__", unread)
        trainer(objective, advanced=HOSTED).validate()
    seeded = trainer(objective).place()[0].variables
    for got, want in ((seeded[FROZEN], freeze(drawn(), trainable)[FROZEN]),
                      (spread(seeded[TEACHER]["params"], read_rows), drawn(teaching)["params"])):
        want = leaves_by_path(want)
        for path, held in leaves_by_path(got).items():
            np.testing.assert_array_equal(np.asarray(held), want[path])
    _banked_on_two_devices(student, teacher, shared, state, drawn(teaching), monkeypatch, tmp_path)


def _banked_on_two_devices(student, teacher, shared, hosted, held, monkeypatch, tmp_path) -> None:
    """`test_a_hosted_distillation_reads_its_students_banked_rows_where_they_lie`'s runs on two devices, the
    `hosted` run's state beside them, `held` the teacher's own parameters."""
    def placed(sharing=shared, **options) -> Trainer:
        return Trainer(DistillationObjective(student, teacher, alpha=0.25, shared_frozen=sharing),
                       optax.sgd(1.0), key=jax.random.key(7), mesh=MeshSpec(fsdp=2).build(jax.devices()[:2]),
                       **options)

    # The plain run's step saved persistently, its teacher in the frozen store, and locally, its teacher in
    # the step's own tree (`Checkpoints.save_local`), each resumed into banks (rows 19635, 19826).
    tiers = {"run": {}, "held": {"local_directory": str(tmp_path / "local"), "local_every": 1}}
    with generation.chosen(layer_scan="plain"):
        plain, _ = (placed(checkpoints=Checkpoints(str(tmp_path / name), **tier)).fit(
            BATCH, steps=1, checkpoint_every=1, log_every=100) for name, tier in tiers.items())
    again = placed()
    seeded = again.fit(BATCH, steps=1, log_every=100)
    resumed = [placed(checkpoints=Checkpoints(str(tmp_path / name), **tier)).fit(
        BATCH, steps=2, resume="require", log_every=100) for name, tier in tiers.items()]
    assert int(seeded.step) == 1 and not holds_banks(plain.variables[TEACHER])
    assert [int(state.step) for state in resumed] == [2, 2]
    assert {jax.tree.structure(state.variables[TEACHER]) for state in (seeded, *resumed, hosted)} == {
        jax.tree.structure(hosted.variables[TEACHER])}
    for state in (seeded, *resumed):
        for path, leaf in leaves_by_path(spread(state.variables[TEACHER]["params"], read_rows)).items():
            np.testing.assert_array_equal(np.asarray(leaf), leaves_by_path(held["params"])[path])
    for (path, got), want in zip(jax.tree_util.tree_leaves_with_path(seeded.variables["params"]),
                                 jax.tree.leaves(plain.variables["params"]), strict=True):
        assert_rows_near(np.asarray(got), np.asarray(want), jax.tree_util.keystr(path), scaled=STEP_ROUNDING)
    # Its loss over its banks its loss over their layers, each scanned, to two programs' rounding (a looped
    # teacher's passes fuse apart).
    layered = {**seeded.variables, TEACHER: {**seeded.variables[TEACHER], "params": spread(
        seeded.variables[TEACHER]["params"], read_rows)}}
    step = Step(jnp.zeros((), jnp.int32), jax.random.key(6), None)
    with jax.set_mesh(again.device_mesh):
        (banked_loss, _), (layered_loss, _) = (jax.jit(again.objective.loss)(variables, BATCH, step)
                                               for variables in (seeded.variables, layered))
    for got, want in zip(jax.tree.leaves(banked_loss), jax.tree.leaves(layered_loss), strict=True):
        assert_rows_near(np.atleast_2d(got), np.atleast_2d(want), "loss", scaled=STEP_ROUNDING)
    # Each bank its start stacked on the host taken over by the state, no copy of it made: every one donated
    # (a teacher sharing none, whose runs bank whole); one its held rows are the rows of, placed perhaps on
    # its own buffers, copied, the teacher's to read again (each run above).
    # The student's runs its stage-local state stacks, made the same way by their leading shape
    # (`execution.staged_held`), are taken over alike.
    made: list[tuple[jax.Array, set[int], tuple]] = []
    with monkeypatch.context() as patched:
        patched.setattr("dew.training.execution.host_bank", lambda rows, target, stacked, *shape: made.append(
            (host_bank(rows, target, stacked, *shape), stacked, shape)) or made[-1][0])
        whole = placed(()).fit(BATCH, steps=1, log_every=100)
    banks = [bank for keys, bank in flatten_dict(whole.variables[TEACHER]["params"]).items()
             if any(len(group_layers(name) or ()) > 1 for name in keys)]
    assert sum(not shape for _, _, shape in made) == len(banks), len(made)
    assert all(bank.is_deleted() == (id(bank) in stacked) for bank, stacked, _ in made)
    assert banks or teacher.model.loop is not None


def read_rows(bank: jax.Array, count: int) -> tuple[jax.Array, ...]:
    """A bank's rows read where it lies, the bank kept (`spread`'s `rows`; `banks.placed_rows` deletes it)."""
    return tuple(bank[index] for index in range(count))


def on_par(run, reference, plain, variables, tokens, label: str) -> None:
    """`run`'s logits on par from float64 with `reference`'s over drawn tokens (check 1), the truth `plain`'s
    unrolled float64 twin."""
    with jax.enable_x64(new_val=True):
        wide = jax.tree.map(lambda leaf: jnp.asarray(leaf, jnp.float64), variables)
        twin = jax.jit(float64_twin(plain).apply)

    def truth(tokens):
        with jax.enable_x64(new_val=True):
            return twin(wide, jnp.asarray(tokens))

    assert_as_exact(run, reference, lambda seed: (np.random.default_rng(seed).integers(
        1, VOCAB, size=tokens.shape).astype(np.int32),), label, seeds=HOST_SCAN_SEEDS, truth_fn=truth)


def scans(model, store, tokens) -> list[int]:
    """The lengths of the scans `model` runs over `store`."""
    return [equation.params["length"]
            for equation in programs.equations(jax.make_jaxpr(model.apply)(store, tokens).jaxpr)
            if equation.primitive.name == "scan"]


def as_rows(store, run: str, *paths):
    """`store` with `paths` of its `run`'s banks (every one by default) read a row an iteration where each
    lies (`LAYER_ROWS`), as rows of their host banks (`BankRow`)."""
    held = flatten_dict(store["params"][run])
    banks = {path: held.pop(path) for path in (paths or tuple(held))}
    (count,) = {np.shape(bank)[0] for bank in banks.values()}
    rows = rowed([unflatten_dict({path: BankRow(bank, (at,)) for path, bank in banks.items()})
                  for at in range(count)])
    kept = {name: tree for name, tree in store["params"].items() if name != run}
    return {**store, "params": {**kept, **({run: unflatten_dict(held)} if held else {})},
            LAYER_ROWS: {run: {"params": rows}}}


PLACED_ROWS = {
    "the bank's mesh": ((0, 1), (0, 1)), "another device": ((0,), (1,)),
    "its devices reversed": ((1, 0), (0, 1)), "its devices, another shape": ((0, 1), ((0, 1),)),
    "a split onto one device": ((0, 1), (1,)), "one device onto a split": ((1,), (0, 1))}
"""Where a run placed a frozen model's rows and where the bank a start holds them in lies, by the devices'
places (`test_a_frozen_models_placed_rows_stack_into_its_bank_wherever_a_run_placed_them`): a mesh's
devices, or its rows of devices for a two-axis mesh; a pool's, two processes', in
`multiprocess_worker.mode_placed_bank`."""


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("placed", list(PLACED_ROWS))
def test_a_frozen_models_placed_rows_stack_into_its_bank_wherever_a_run_placed_them(placed):
    """A frozen model's layers a run placed stack into the bank a start holds them in (`execution.host_bank`),
    at the bank's placement with its rows' values, wherever the two lie (`PLACED_ROWS`): on the bank's own
    mesh where they lie, and from another mesh, of other devices or its own in another order or shape,
    through the one placement every array takes (rows 19761, 19766)."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    def mesh(at):
        if isinstance(at[0], tuple):
            return Mesh(np.asarray([[jax.devices()[index] for index in row] for row in at]), ("r", "fsdp"))
        return Mesh(np.asarray([jax.devices()[index] for index in at]), ("fsdp",))

    rows_on, bank_on = PLACED_ROWS[placed]
    layers = [np.arange(8 * 4, dtype=np.float32).reshape(8, 4) + 100 * layer for layer in range(3)]
    rows = [jax.device_put(layer, NamedSharding(mesh(rows_on), P("fsdp"))) for layer in layers]
    target = NamedSharding(mesh(bank_on), P(None, "fsdp"))
    stacked: set[int] = set()
    bank = host_bank(rows, target, stacked)
    assert (bank.sharding, id(bank) in stacked) == (target, True)
    np.testing.assert_array_equal(np.asarray(bank), np.stack(layers))


@pytest.mark.usefixtures("scanned_stacks")
def test_a_fetched_run_reads_a_leaf_a_row_an_iteration_where_each_row_lies():
    """A stack fetched from its host banks, one leaf of its run read a row an iteration where each lies
    (`LAYER_ROWS`): rows of another host bank (`BankRow`) beside rows on the device. Its layers' shapes are
    its banks' whole; it scores on par from float64 with the banks it was cut from (check 1) and decodes
    their greedy tokens wherever each step's choice is decided; and its forward compiles for an sm103 GPU,
    each branch's fetch of its row taken by XLA's host offloading. Every run of it stages its next layer
    while it computes one, a scan a layer fewer than its banks hold, over two banks as from whole ones and
    held wholly as rows (one such row sent every bank of the stack to a scan staging nothing)."""
    plain, scanned, variables, tokens = pair(num_layers=4)
    resident, on_host = stores(scanned, variables)
    (run,) = [name for name in on_host["params"] if len(group_layers(name) or ()) > 1]
    held = flatten_dict(on_host["params"][run])
    inner = sorted(held)[0]
    bank = held.pop(inner)
    assert isinstance(bank, jax.Array)
    another = jax.device_put(np.asarray(bank), bank.sharding)
    on_device = drop_leading(bank.sharding, 1).with_memory_kind("device")
    rows = [BankRow(another, (row,)) if row % 2 == 0 else jax.device_put(np.asarray(bank)[row], on_device)
            for row in range(bank.shape[0])]
    mixed = {**on_host, "params": {**on_host["params"], run: unflatten_dict(held)},
             LAYER_ROWS: {run: {"params": rowed([unflatten_dict({inner: row}) for row in rows])}}}
    assert scanned.bind(mixed).layer_shapes() == scanned.bind(on_host).layer_shapes()
    on_par(lambda tokens: scanned.apply(mixed, jnp.asarray(tokens)),
           lambda tokens: scanned.apply(on_host, jnp.asarray(tokens)), plain, variables, tokens,
           "a fetched run reading a leaf's rows where they lie")

    split = scanned.clone(bank_layers=2)
    _, two_banks = stores(split, variables)
    first = min(name for name in two_banks["params"] if len(group_layers(name) or ()) > 1)
    for model, store, cut in ((split, two_banks, as_rows(two_banks, first, inner)),
                              (scanned, on_host, as_rows(on_host, run))):
        assert scans(model, cut, tokens) == scans(model, store, tokens)
        np.testing.assert_array_equal(model.apply(cut, tokens), model.apply(store, tokens))
    assert scans(scanned, on_host, tokens) == [bank.shape[0] - 1]

    greedy = Sampling(temperature=0.0)
    read, banked = (generate(scanned, store, tokens, 4, key=0, sampling=greedy).host()
                    for store in (mixed, on_host))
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
    """A loop passing messages over a stack whose layers lie in host banks, bare or adapted at its queries
    (`LoRA`, its second factors drawn): each later pass, reading the bank of block summaries the pass before
    left (`prior_bank`), stages its next layer while it computes one, as its first pass does (row 19389), each
    layer called at its run's own scope, where an adapter meets its targets, and it scores as its resident
    banks do (check 1)."""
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
    lengths = scans(scanned, on_host, tokens)
    assert 3 in lengths and 4 not in lengths, lengths
    on_par(lambda tokens: scanned.apply(on_host, jnp.asarray(tokens)),
           lambda tokens: scanned.apply(resident, jnp.asarray(tokens)), plain, variables, tokens,
           "a hosted loop's later passes staging their next layer")
