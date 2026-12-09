"""The narrow copies of the parameters the forward reads (`dew.training.narrow`)."""
import gc

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from arm_arithmetic import summed_as_run
from map_judge import drawing
from placement_parity import layouts_agree, x64

from dew.nn.kernels.generation import chosen
from dew.optim import Optax, OptimConfig
from dew.training import TrainerAdvanced
from dew.training.narrow import narrowed


def _keeping_gradients(optimizer):
    """`optimizer` after a transformation whose state is the last gradient
    the update read, so a run's state holds its gradient as committed."""
    kept = optax.GradientTransformation(lambda params: jax.tree.map(jnp.zeros_like, params),
                                        lambda gradient, state, params=None: (gradient, gradient))
    return optax.chain(kept, optimizer)


def keeping_sgd(learning_rate) -> optax.GradientTransformation:
    """SGD at `learning_rate` keeping the last gradient as its state (`_keeping_gradients`): the optimizer
    `KEEPING_SGD` states by its import path."""
    return _keeping_gradients(optax.sgd(learning_rate))


ADAM_2, ADAM_3 = (OptimConfig(optimizer=Optax('optax:adam'), lr=rate) for rate in (1e-2, 1e-3))
"""Optax's Adam at 1e-2 and 1e-3, as configs, which key the step."""

SGD = OptimConfig(optimizer=Optax('optax:sgd'), lr=0.5)
"""Optax's SGD at 0.5, as a config, which keys the step."""

KEEPING_SGD = OptimConfig(optimizer=Optax('test_narrow:keeping_sgd'), lr=0.5)
"""SGD at 0.5 keeping its last gradient, stated as a config, which keys the step (`Trainer._step_key`): every
draw's fits of one shape read the step the first traced and planned, where each built its own (row 5774:
61 plans and compiles, 542 s of a profiled 605)."""


def _decoder(*, scanned=False, remat=None, mixture=False, rows=8, dex=False, seed=0, dtype=jnp.bfloat16):
    """`_trained`'s tied decoder over fp32 parameters, computing in `dtype` (bf16), as its LM objective,
    and the batch of `rows` rows `seed` draws for it to train on; with `dex`, its first layer's two heads a
    differential pair whose lambda anneals over its first ten updates, the whole decoder training beside
    it."""
    from dew.batch import TEXT_KEY
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.objectives.lm import LMObjective
    from dew.objectives.routing import ExpertBalance
    model = CausalTransformer(vocab_size=64, emb_features=32, num_layers=4 if scanned else 2, num_heads=2,
                              num_kv_heads=1, mlp="swiglu", mlp_features=64, max_seq_len=16, qk_norm=True,
                              tie_embeddings=True, dtype=dtype, remat=remat,
                              mixture={"experts": 4, "top_k": 2} if mixture else None)
    if dex:
        from dew.nn.dex import DifferentialExtension

        model = model.with_dex(DifferentialExtension(((0, (0, 1)),), anneal_steps=10, trains="all"))
    objective = LMObjective(model, seq_len=8, pad_id=0,
                            balance=ExpertBalance(aux_loss_alpha=.01) if mixture else None)
    tokens = np.random.default_rng(seed).integers(1, 64, (rows, 9))
    return objective, {TEXT_KEY: jnp.asarray(tokens, jnp.int32)}


def _trained(optimizer, *, copies, steps=3, mesh=None, padded=0, accumulation=1, split="auto",
             mixture=False, rows=8, ragged=False, scanned=False, remat=None, longer=None, dex=False, seed=0,
             observe=None):
    """A tied bf16 decoder over fp32 parameters, trained `steps` steps on
    one batch and then `padded` steps on a batch of padding alone, with
    `copies` on or off on this device's generation, on `mesh` with every
    parameter split where it divides, `accumulation` steps an update of `split`
    microbatches each, over `rows` rows. A `mixture` routes its MLPs over
    four experts under a balance loss. A `ragged` run's even steps end
    every other row in padding, so no two neighbouring microbatches count
    as many tokens, whether a window reads steps or a step's parts. A
    `scanned` decoder of four layers runs them as one scan over their
    stacked weights, each layer's stored apart, and each block recomputes
    as `remat` names. With `longer`, every other step reads a batch of that
    many rows, whose shape the trainer plans apart. A `dex` decoder's first
    layer is a differential pair (`_decoder`). `seed` draws the batch and the
    start; a float64 process trains a float64 decoder (a check-1 truth,
    `_on_par_with_the_plain_update`). `observe(objective, state, batch)` sees
    each step's state and batch before the step. Returns the state, each
    step's loss and the trainer, its plan the last shape's."""
    from dew.batch import TEXT_KEY
    from dew.training import Layout, MeshSpec, Trainer
    wide = x64()
    objective, batch = _decoder(scanned=scanned, remat=remat, mixture=mixture, rows=rows, dex=dex, seed=seed,
                                dtype=jnp.float64 if wide else jnp.bfloat16)
    long = longer and {TEXT_KEY: jnp.asarray(np.random.default_rng(1).integers(1, 64, (longer, 9)),
                                             jnp.int32)}
    # A `scanned` decoder's stack scans, any other's runs a layer at a time (`generation.Choice.LAYER_SCAN`).
    with chosen(narrow_copies='on' if copies else 'off', layer_scan='scanned' if scanned else 'plain'):
        trainer = Trainer(objective, optimizer, key=jax.random.key(seed), mesh=mesh or MeshSpec(),
                          advanced=TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0),
                                                   param_dtype="float64" if wide else None),
                          accumulation=accumulation,
                          split=split)
        # A configured optimizer built over the run's updates, as a fit builds it.
        trainer._horizon((steps + padded) // accumulation)
        state = trainer.initial_state()
        steps_by = {False: (trainer.compile(state, batch), None)}
        if long:
            steps_by[True] = (trainer.compile(state, long), long)
    shorter = {TEXT_KEY: batch[TEXT_KEY].at[::2, -3:].set(0)}
    trained = [shorter if ragged and index % 2 == 0 else batch for index in range(steps)]
    losses = []
    for index, current in enumerate(trained + [{TEXT_KEY: jnp.zeros_like(batch[TEXT_KEY])}] * padded):
        step, read = steps_by[bool(long) and index % 2 == 1]
        if observe is not None:
            observe(objective, state, current if read is None else read)
        state, loss, *_ = step(state, current if read is None else read)
        losses.append(np.asarray(loss))
    return state, losses, trainer


def _on_par_with_the_plain_update(optimizer, label: str, **options):
    """`_trained`'s run through copies on par with the same run without them, its parameters, optimizer
    state (the last gradient, `_keeping_gradients`) and losses, over the starts and batches the seeds draw
    (check 1), the truth the run without copies in float64: the two compile two programs. A mixture's draws
    clear its routing margin (`selection_margins.clearing`, testing.md's selection rule)."""
    def run(copies, seed):
        state, losses, _ = _trained(optimizer(), copies=copies, seed=int(seed), **options)
        return {"state": (state.variables, state.opt_state), "losses": losses}

    def drawn(seed):
        return (np.int32(seed),)

    def clears(inputs):
        """Whether a mixture's run routes with a margin (`selection_margins.MARGIN`) at every step: the
        parameters each step reads and the batch it reads, through the training forward and the inference
        one, over the plain run. A top-2 flip between the arms and the float64 truth decides by rounding,
        which no precision bounds."""
        import selection_margins
        from arm_arithmetic import summed_as_run

        from dew.algebra import passes
        from dew.batch import TEXT_KEY
        from dew.objectives.base import model_rngs

        margins = []

        def observe(objective, state, current):
            scored = jax.jit(lambda tree, tokens, train: objective.token_scores(
                tree, tokens, routing=True, train=train,
                rngs=model_rngs(jax.random.key(0), training=train)).routing, static_argnums=2)
            variables = jax.device_get(state.variables)
            for train in (True, False):
                sown = jax.device_get(scored(variables, current[TEXT_KEY], train))
                margins.append(selection_margins.routing_margin(sown, variables.get("moe", {}), 2))

        # Under the reference arm's arithmetic (`summed_as_run`, the algebra pass off), so the steps it
        # checks are the ones the reference runs.
        with summed_as_run(), passes(on=False):
            _trained(optimizer(), copies=False, seed=int(inputs[0]), observe=observe, **options)
        return min(margins) >= selection_margins.MARGIN

    if options.get("mixture"):
        import selection_margins

        drawn = selection_margins.clearing(drawn, clears)
    layouts_agree(run, drawn, label, layout=True, reference=False)


def _copies_of(narrow):
    """`narrow`'s copies, each split as its parameter is, so a gather moves bf16, and the cast of the
    parameters the last update wrote, bit for bit: one exactly rounded cast of the same values. Returns
    the copies' paths under `params`."""
    masters = {tuple(key.key for key in path): leaf.sharding
               for path, leaf in jax.tree_util.tree_flatten_with_path(narrow.variables)[0]}
    paths = {}
    for path, leaf in jax.tree_util.tree_flatten_with_path(narrow.compute)[0]:
        keys = tuple(key.key for key in path)
        assert leaf.sharding.is_equivalent_to(masters[keys], leaf.ndim), keys
        paths[keys[1:]] = leaf.dtype
    for a, b in zip(jax.tree.leaves(narrow.compute), jax.tree.leaves(narrowed(narrow.variables, paths)),
                    strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    return paths


def test_the_fit_check_counts_the_copies_the_first_step_builds(monkeypatch):
    """The fit check reads the state's arguments as already on the devices;
    the copies are not yet when the first step compiles, since `run` builds
    them before its first call, so their bytes count beside the step with the
    prefetched batches: the headroom the check leaves is the step's own,
    `step_headroom` of the devices' free bytes, less the bytes held beside it."""
    from dew.distributed.placement import placed_bytes
    from dew.training.memory import step_headroom

    limit = 2 ** 40
    monkeypatch.setattr(jax.Device, "memory_stats", lambda device: {"bytes_limit": limit, "bytes_in_use": 0})
    held = []

    def trained(*, copies):
        state, _, trainer = _trained(ADAM_3, copies=copies, steps=1)
        devices = [device for device in trainer.device_mesh.devices.flat
                   if device.process_index == jax.process_index()]
        held.append(step_headroom(trainer.executable, devices) - trainer.plan["probes"][0]["headroom"])
        return state

    narrow = trained(copies=True)
    trained(copies=False)
    copies = placed_bytes(jax.tree.map(
        lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=leaf.sharding), narrow.compute))
    assert copies > 0 and held[0] - held[1] == copies


def test_a_fit_whose_state_fits_but_not_with_its_copies_trains_without_them(monkeypatch):
    """Row 1661's run (1765): devices that hold the state a run keeps between steps, its parameters,
    optimizer state and the window's accumulator, and that `validate` reports the same with the copies on
    as off: the copies are the plan's first rung, dropped where the step does not fit with them. Where the
    step's measured need without its copies is below its need with them (a CPU's), devices whose free
    bytes lie between the two train it without them, at its own rung; where dropping them frees nothing
    (a GPU's step, whose temporaries hold its fusions' casts either way: GH200 68.352 MB against 68.344 MB,
    row 6310), devices short of the need with them keep the copies and climb the ladder (row 8562)."""
    from model_support import allocating
    from token_support import repeated_token_batch

    from dew.data.dataset import Loader
    from dew.distributed.placement import placed_bytes
    from dew.telemetry.compiles import Compiles
    from dew.training import Layout, MeshSpec, Trainer

    # Every device an allocator counting what the run places on it, its copies as its search builds them
    # (`Building.fits`), `free` bytes free before the run: a need measured so holds all of the run's.
    free, limit = 2 ** 39, 2 ** 40

    def built() -> tuple[Trainer, dict]:
        # Sixteen rows (two per device on 8-way data parallel) give the scanned step at remat="full" enough
        # temporaries to leave room past twice the window's accumulator beside it (`memory.placeable_beside`).
        objective, batch = _decoder(remat="full", rows=16)
        return Trainer(objective, optax.adam(1e-3), key=jax.random.key(0), mesh=MeshSpec(),
                       advanced=TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0)), accumulation=2,
                       split=1), batch

    def streamed() -> Loader:
        return Loader(train=lambda partition: repeated_token_batch(64, 16, 9), val=None, records=None,
                      batch=16)

    def need(*, copies: bool) -> int:
        """The bytes the run's fit needs placed with or without its copies (its state and the batches it
        prefetches among them), as its plan measured them: each run apart, nothing of the one before it
        live. Its window of two steps commits in a program of its own (row 15740), which the plan runs
        beside the state as it runs the step, so its need is the larger of the two programs'."""
        gc.collect()
        allocating(monkeypatch, limit, limit, limit - free)
        run, _ = built()
        with chosen(narrow_copies='on' if copies else 'off'):
            run.fit(streamed(), steps=1)
        probe = run.plan["probes"][0]
        return free - min(probe["headroom"], probe["commit"])

    with_copies, without = need(copies=True), need(copies=False)
    narrow, _, _ = _trained(ADAM_3, copies=True, steps=1, accumulation=2, split=1, remat="full")
    copies = placed_bytes(jax.tree.map(
        lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=leaf.sharding), narrow.compute))
    del narrow

    def held(*, copies: bool) -> int:
        run, batch = built()
        with chosen(narrow_copies='on' if copies else 'off'):
            return max(run.validate(batch).device_bytes.values())

    state = held(copies=False)
    assert copies > 0 and held(copies=True) == state
    run, _ = built()
    # Devices free, before the run places anything, between the step's needs with and without its copies,
    # as each plan measured them (the state among them): the state fits (`validate` checks it alone against
    # the limit), the step fits only without its copies. Both stated from the needs the cell measured, not
    # the state's bytes, which a GPU step's temporaries dwarf (M-MC-22: a 349,744 B state, a 68 MB step).
    # The plan made before the state is placed (`Trainer._planned_unplaced`), which reads those bytes as
    # holding the state too, holds none, and the step is planned once the state is placed.
    frees = without < with_copies
    free = (with_copies + without) // 2 if frees else with_copies - 1
    assert state < free < with_copies, (without, free, with_copies, state)
    gc.collect()
    allocating(monkeypatch, limit, limit, limit - free)
    stream = streamed()
    with chosen(narrow_copies='on'):
        run.fit(stream, steps=2)
    probes = run.plan["probes"]
    rung = ("split", "remat", "head_tile", "head_fused", "xla_defaults")
    own = {key: probes[0][key] for key in rung} == {key: run.plan[key] for key in rung}
    assert probes[-1]["fits"] is True and not probes[0]["fits"]
    # Where dropping them freed what it was short, it trains without them at its own rung, nothing
    # recomputed for it; where it frees nothing, they come back and the ladder climbs past its own rung.
    assert (run.plan["narrow"], own) == ((False, True) if frees else (True, False)), run.plan
    # A pool grown to the state's size, half of it one free block, whose limit holds the state and the step
    # with its copies in all, the step in what the pool can still take: a fresh GH200 4B run's (M-MC-3m).
    # The step is planned before the state is placed on the pool's bytes in all, not on its largest block,
    # which placing the state reshapes, and judged on the allocator once the state is on it: compiled once,
    # beside the start, not again once the state is placed. Its growth holds the step with its copies
    # twice: a BFC pool whose largest block cannot take twice the bytes placed beside the temporaries
    # gives half its growth as one block (`memory.placeable_beside`), which a GPU's step, its temporaries
    # dwarfing its state, meets (row 5040: a GH200's step of 0.03 GiB of temporaries was refused on a
    # growth that held them once).
    grown = {"bytes_limit": state + 2 * with_copies + state // 2, "bytes_in_use": 0, "pool_bytes": state,
             "largest_free_block_bytes": state // 2}
    monkeypatch.setattr(jax.Device, "memory_stats", lambda device: grown)
    run, _ = built()
    with chosen(narrow_copies='on'), Compiles("step") as steps:
        run.fit(stream, steps=2)
    assert run.plan["narrow"] is True and steps.count == 1
    # Its own probe records the placed judgement whole: the headroom the placed devices hold and the bytes
    # that judgement placed beside the step, not the unplaced search's charge of the state it planned
    # before placing, which the placed step holds among its arguments (row 8962).
    # Here what it places beside the step, its outputs and its batches, is under the state's bytes.
    # Its admitted terms the placed judgement's too: what they place beside the step what it says it
    # placed (review of the T83 follow-up: the unplaced search's terms stood beside the placed figures).
    placed, own = run.plan["placed"], run.plan["probes"][0]
    assert own["headroom"] == placed["headroom"] and own["beside"] < state, (own, placed, state)
    assert own["admitted"] is not None and own["admitted"][1] == own["beside"], own


def test_a_fresh_fit_whose_placed_pool_holds_its_step_in_two_microbatches_splits_it_in_two(monkeypatch):
    """A fresh run's first step is planned before its state is placed, on the devices' free bytes in all,
    and judged on their allocators once the state is on them (`StepCompiler.compile`). A pool whose limit
    holds the state and the step whole, and whose largest block holds the step in two microbatches and not
    in one, takes the unplaced plan's one microbatch, refuses it once the state is placed, and plans afresh
    at the planner's own split, not the held plan's: two microbatches, where a run on the GH200 that
    re-planned at the held plan's split was refused (M-MC-3n)."""
    from token_support import repeated_token_batch

    from dew.data.dataset import Loader
    from dew.training import Layout, MeshSpec, Trainer
    from dew.training.memory import admitted

    free, limit = 2 ** 39, 2 ** 40
    monkeypatch.setattr(jax.Device, "memory_stats",
                        lambda device: {"bytes_limit": limit, "bytes_in_use": limit - free})
    # One device, whose batch of 16 rows splits in two, with enough activations at remat="full" for one
    # microbatch's temporaries to stand past twice two microbatches' window accumulator beside the step
    # (`memory.placeable_beside`).
    rows = 16
    device = MeshSpec().build(jax.devices()[:1])
    stream = Loader(train=lambda partition: repeated_token_batch(64, rows, 9), val=None, records=None,
                    batch=rows)

    def measured(split: int) -> tuple[int, int, int]:
        # Measured through the same fit and default stack as the run below.
        objective, _ = _decoder(remat="full", rows=rows)
        trainer = Trainer(objective, optax.adam(1e-3), key=jax.random.key(0), mesh=device,
                          advanced=TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0)), split=split)
        with chosen(narrow_copies='off'):
            trainer.fit(stream, steps=1)
        probe = trainer.plan["probes"][0]
        return free - probe["headroom"], probe["temp"], probe["beside"]

    (one, temp_one, beside_one), (two, temp_two, beside_two) = measured(1), measured(2)
    assert two < one, (one, two)
    objective, batch = _decoder(remat="full", rows=rows)
    run = Trainer(objective, optax.adam(1e-3), key=jax.random.key(0), mesh=device,
                  advanced=TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0)))
    with chosen(narrow_copies='off'):
        state = max(run.validate(batch).device_bytes.values())
    total = 2 * (state + one)

    def pool(room: int) -> dict[str, int]:
        # A pool grown to hold all but `room`, its largest free block and what it can still grow by.
        return {"bytes_limit": total, "bytes_in_use": 0, "pool_bytes": total - room,
                "largest_free_block_bytes": room}

    def admits(room: int, temp: int, beside: int) -> bool:
        # Whether the planner's admission of a placed step (`memory.admitted`) places `temp` temporaries
        # beside `beside` bytes on the allocator reading `pool(room)`.
        monkeypatch.setattr(jax.Device, "memory_stats", lambda device: pool(room))
        headroom = admitted(jax.devices()[:1], 0, beside, temp)
        assert headroom is not None
        return headroom >= 0

    def least(temp: int, beside: int) -> int:
        # The least room in which the admission places the step, which grows with the room.
        low, high = 0, total
        while low < high:
            middle = (low + high) // 2
            low, high = (low, middle) if admits(middle, temp, beside) else (middle + 1, high)
        return low

    # The room between the least each microbatch count's step is placed in: one microbatch refused, two
    # placed.
    placed_one, placed_two = least(temp_one, beside_one), least(temp_two, beside_two)
    assert placed_two < placed_one, ((one, temp_one, beside_one), (two, temp_two, beside_two))
    grown = pool((placed_one + placed_two) // 2)
    monkeypatch.setattr(jax.Device, "memory_stats", lambda device: grown)
    with chosen(narrow_copies='off'):
        run.fit(stream, steps=2)
    assert run.plan["split"] == 2, run.plan["probes"]


@pytest.mark.check1_shards(seeds=8, per_task=2)
def test_a_run_whose_shapes_plan_their_copies_apart_steps_each_as_its_plan_reads(monkeypatch):
    """Each shape a run meets plans its copies itself (`StepCompiler.at_base_rung`): where a longer batch
    fits only without them and a shorter one with them, the steps take turns, each reading the state as its
    own plan compiled it, the copies dropped before the longer batch's step and built again before the
    shorter's as the cast of the parameters the last update wrote (`_copies_of`), and under plain SGD the run
    lands on par with the parameters and losses of one without copies (check 1)."""
    free = 2 ** 39

    def stats(device):
        # A float64 truth's wider arrays planned in the whole memory, read from the planning thread's own
        # precision: the gate runs the truth beside the arms.
        return {"bytes_limit": 2 ** 40, "bytes_in_use": 2 ** 40 - (2 ** 39 if x64() else free)}
    monkeypatch.setattr(jax.Device, "memory_stats", stats)

    def trained(*, copies, rows=8, longer=None, steps=0):
        # Sized under the arithmetic check 1 runs its arms in (`summed_as_run`), whose float32 dots compile
        # to other footprints than the default precision's.
        with summed_as_run():
            return _trained(SGD, copies=copies, steps=steps, accumulation=2, split=1,
                            remat="full", rows=rows, longer=longer)

    def used(rows, *, copies):
        return free - trained(copies=copies, rows=rows)[2].plan["probes"][0]["headroom"]

    free = max(used(8, copies=True), used(64, copies=False))
    if not drawing():
        # The longer batch with its copies past that memory, and the run's own plan, which a map task's
        # draws need not see: its judge holds them, a map task sizing two plans where it sized three
        # (139 to 188 s a task of two draws on armada, row 6351).
        assert free < used(64, copies=True)
        narrow, _, trainer = trained(copies=True, longer=64, steps=3)
        assert not trainer.plan["narrow"] and narrow.compute is not None
        assert _copies_of(narrow)
    _on_par_with_the_plain_update(lambda: SGD, "a run whose shapes plan their copies apart",
                                  steps=3, accumulation=2, split=1, remat="full", rows=8, longer=64)


def test_a_fit_over_a_state_holding_a_packed_collection_of_attribute_leaves_steps_with_its_copies():
    """A fit whose state holds, beside its parameters, a collection of structured leaves its step reads no
    copy of (a packed checkpoint's `quantization`, an NvFp4 weight's attributes), and among its parameters
    one reached through attributes that its loss reads cast to bfloat16, as it reads a weight it copies,
    its narrow copies on, plans and steps: the step it runs builds copies of its mapped parameters alone
    (`held_copies`), none of the attribute-reached one, which it trains through its cast; the collection's
    leaves held through it as they were (row 11730: its first step raised on those attribute paths before
    it ran; rows 11779, 11773: its proof read the analysis alone)."""
    from typing import NamedTuple

    from token_support import repeated_token_batch

    from dew.data.dataset import Loader
    from dew.objectives.base import Ratio
    from dew.objectives.lm import LMObjective
    from dew.training import Layout, MeshSpec, Trainer
    from dew.training.narrow import held_copies

    class Packed(NamedTuple):
        """Leaves reached through attributes, as a packed weight's are."""
        values: jax.Array
        scale: jax.Array

    class Reading(LMObjective):
        """An LM whose loss reads the attribute-reached parameter's values cast to bfloat16, as a weight
        a copy is planned for is read: a read no copy's overlay reaches."""

        def loss(self, variables, batch, step):
            stats, aux = super().loss(variables, batch, step)
            assert isinstance(stats, Ratio), type(stats)
            read = jnp.sum(variables["params"]["attribute"].values.astype(jnp.bfloat16)).astype(jnp.float32)
            return Ratio(stats.total + read * stats.mass, stats.mass), aux

    plain, _ = _decoder()
    variables = dict(plain.init(jax.random.key(0)))
    variables["quantization"] = {"head": Packed(jnp.ones((4, 2), jnp.uint8), jnp.ones((4,), jnp.float32))}
    attribute = Packed(jnp.full((4, 2), 2.0, jnp.float32), jnp.ones((4,), jnp.float32))
    variables["params"] = {**variables["params"], "attribute": attribute}
    objective = Reading(plain.model, seq_len=8, pad_id=0, variables=variables)
    with chosen(narrow_copies="on"):
        trainer = Trainer(objective, optax.adam(1e-3), key=jax.random.key(0), mesh=MeshSpec(),
                          advanced=TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0)))
        state = trainer.fit(Loader(train=lambda partition: repeated_token_batch(64, 8, 9), val=None,
                                   records=None, batch=8), steps=1)
    assert int(state.step) == 1
    # The step a fit runs, called as compiled, returns the state its copies are built in (a fit's own state
    # holds none past its end): copies of its parameters alone, the packed collection's two leaves held
    # through the step as they were.
    _, batch = _decoder()
    # Where the fit left the attribute-reached parameter, read before the step donates the state.
    before = np.asarray(state.variables["params"]["attribute"].values)
    with chosen(narrow_copies="on"):
        stepped, *_ = trainer.compile(state, batch)(state, batch)
    copied = {path[0].key for path, _ in jax.tree_util.tree_flatten_with_path(stepped.compute or {})[0]}
    assert copied == {"params"}, copied
    copies = held_copies(stepped.compute)
    assert copies and not any(path[0] == "attribute" for path in copies), copies
    held = stepped.variables["quantization"]["head"]
    np.testing.assert_array_equal(np.asarray(held.values), np.ones((4, 2), np.uint8))
    np.testing.assert_array_equal(np.asarray(held.scale), np.ones(4))
    # Trained through its cast by its read, by the fit and again by the step.
    reached = stepped.variables["params"]["attribute"]
    assert not np.array_equal(before, np.full((4, 2), 2.0)), before
    assert not np.array_equal(np.asarray(reached.values), before), reached


def test_a_weight_a_stack_ties_at_a_layer_boundary_keeps_its_narrow_copy():
    """A weight passed through a stack's layer-boundary tie (`formed_together`, `layer_boundary`) before its
    one cast is read as the value the tie returns, its narrow copy kept (row 15471: the tie made the weight's
    first use a custom derivative's, which keeps its own dtype); a custom derivative of the identity of any
    other kind still holds its weight to its own dtype, its cotangent its rule's."""
    from dew.nn.derivative_kinds import Ordered, Protected
    from dew.nn.derivatives import declared_tangent, formed_together
    from dew.training.narrow import narrowed_paths

    def tied(params, x):
        x, held = formed_together(x, params)
        return (x.astype(jnp.bfloat16) @ held["kernel"].astype(jnp.bfloat16)).sum()

    doubled = declared_tangent(Protected(), lambda value: value,
                               lambda primals, tangents: (primals[0], 2 * tangents[0]))

    def other(params, x):
        return (x.astype(jnp.bfloat16) @ doubled(params["kernel"]).astype(jnp.bfloat16)).sum()

    # The tie's kind is its own, never a protected span's of another kind, by equality or hash.
    assert Ordered() != Protected() and hash(Ordered()) != hash(Protected())
    params, x = {"kernel": jnp.ones((4, 4), jnp.float32)}, jnp.ones((2, 4), jnp.float32)
    assert narrowed_paths(tied, params, x) == {("kernel",): jnp.dtype(jnp.bfloat16)}
    assert narrowed_paths(other, params, x) == {}
