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

ADAM_3 = OptimConfig(optimizer=Optax('optax:adam'), lr=1e-3)
SGD = OptimConfig(optimizer=Optax('optax:sgd'), lr=0.5)


def _decoder(*, remat=None, rows=8, seed=0, dtype=jnp.bfloat16, precision=None):
    from dew.batch import TEXT_KEY
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.objectives.lm import LMObjective

    model = CausalTransformer(vocab_size=64, emb_features=32, num_layers=2, num_heads=2,
                              num_kv_heads=1, mlp="swiglu", mlp_features=64, max_seq_len=16, qk_norm=True,
                              tie_embeddings=True, dtype=dtype, remat=remat, precision=precision)
    objective = LMObjective(model, seq_len=8, pad_id=0)
    tokens = np.random.default_rng(seed).integers(1, 64, (rows, 9))
    return objective, {TEXT_KEY: jnp.asarray(tokens, jnp.int32)}


def _trained(optimizer, *, copies, steps=3, accumulation=1, split="auto", rows=8,
             remat=None, longer=None, seed=0, dynamic_scale=False):
    """Alternate two real batch shapes where requested, with a float64 truth for numerical comparisons."""
    from dew.batch import TEXT_KEY
    from dew.training import Layout, MeshSpec, Trainer

    wide = x64()
    objective, batch = _decoder(remat=remat, rows=rows, seed=seed,
                                dtype=jnp.float64 if wide else jnp.bfloat16)
    long = longer and {TEXT_KEY: jnp.asarray(np.random.default_rng(1).integers(1, 64, (longer, 9)),
                                             jnp.int32)}
    with chosen(narrow_copies='on' if copies else 'off', layer_scan='plain'):
        trainer = Trainer(objective, optimizer, key=jax.random.key(seed), mesh=MeshSpec(),
                          advanced=TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0),
                                                   param_dtype="float64" if wide else None,
                                                   dynamic_scale=dynamic_scale),
                          accumulation=accumulation,
                          split=split)
        # A configured optimizer built over the run's updates, as a fit builds it.
        trainer._horizon(steps // accumulation)
        state = trainer.initial_state()
        batches = [batch, long] if long else [batch]
        programs = [trainer.compile(state, inputs) for inputs in batches]
    losses = []
    for index in range(steps):
        at = index % len(batches)
        state, loss, *_ = programs[at](state, batches[at])
        losses.append(np.asarray(loss))
    return state, losses, trainer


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
    `step_admitted` of the devices' free bytes, less the bytes held beside it."""
    from dew.distributed.placement import placed_bytes
    from dew.training.memory import step_admitted

    limit = 2 ** 40
    monkeypatch.setattr(jax.Device, "memory_stats", lambda device: {"bytes_limit": limit, "bytes_in_use": 0})
    held = []

    def trained(*, copies):
        state, _, trainer = _trained(ADAM_3, copies=copies, steps=1)
        devices = [device for device in trainer.device_mesh.devices.flat
                   if device.process_index == jax.process_index()]
        held.append(step_admitted(trainer.executable, devices)[0] - trainer.plan["probes"][0]["headroom"])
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
        # temporaries to leave room past twice the window's accumulator beside it (`room.placeable_beside`).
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
    # the state's bytes, which a GPU step's temporaries dwarf.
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
    # with its copies in all, the step in what the pool can still take: a fresh GPU run's.
    # The step is planned before the state is placed on the pool's bytes in all, not on its largest block,
    # which placing the state reshapes, and judged on the allocator once the state is on it: compiled once,
    # beside the start, not again once the state is placed. Its growth holds the step with its copies
    # twice: a BFC pool whose largest block cannot take twice the bytes placed beside the temporaries
    # gives half its growth as one block (`room.placeable_beside`), which a GPU's step, its temporaries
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
    re-planned at the held plan's split was refused."""
    from token_support import repeated_token_batch

    from dew.data.dataset import Loader
    from dew.training import Layout, MeshSpec, Trainer
    from dew.training.memory import admitted

    free, limit = 2 ** 39, 2 ** 40
    monkeypatch.setattr(jax.Device, "memory_stats",
                        lambda device: {"bytes_limit": limit, "bytes_in_use": limit - free})
    # One device, whose batch of 16 rows splits in two, with enough activations at remat="full" for one
    # microbatch's temporaries to stand past twice two microbatches' window accumulator beside the step
    # (`room.placeable_beside`).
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

    def run(copies, seed):
        state, losses, _ = _trained(SGD, copies=copies, seed=int(seed), accumulation=2, split=1,
                                    remat="full", rows=8, longer=64)
        return {"state": (state.variables, state.opt_state), "losses": losses}

    layouts_agree(run, lambda seed: (np.int32(seed),), "a run whose shapes plan their copies apart",
                  layout=True, reference=False)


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


def test_a_step_over_a_state_holding_a_frozen_collection_reads_copies_of_the_parameters_it_trains():
    """A run whose decoder's first layer is frozen (`freeze`: a frozen table or encoder beside the parameters
    it trains), its narrow copies on, steps through copies of the parameters it trains: the step builds them
    under `params` alone, none of the frozen collection, which it holds as it was (row 16704: a state
    holding a frozen collection took no copy of any parameter)."""
    from dew.batch import FROZEN, freeze
    from dew.objectives.lm import LMObjective
    from dew.training import Layout, MeshSpec, Trainer
    from dew.training.narrow import held_copies

    plain, batch = _decoder()
    variables = freeze(dict(plain.init(jax.random.key(0))), lambda path: "layers_0" not in path)
    objective = LMObjective(plain.model, seq_len=8, pad_id=0, variables=variables)
    with chosen(narrow_copies="on"):
        trainer = Trainer(objective, optax.adam(1e-3), key=jax.random.key(0), mesh=MeshSpec(),
                          advanced=TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0)))
        state = trainer.initial_state()
        frozen = jax.tree.map(np.asarray, state.variables[FROZEN])
        stepped, *_ = trainer.compile(state, batch)(state, batch)
    copied = {path[0].key for path, _ in jax.tree_util.tree_flatten_with_path(stepped.compute or {})[0]}
    assert copied == {"params"}, copied
    assert held_copies(stepped.compute)
    jax.tree.map(np.testing.assert_array_equal, jax.tree.map(np.asarray, stepped.variables[FROZEN]), frozen)


def test_a_weight_a_models_narrowing_read_takes_is_copied_however_often_and_however_it_is_read():
    """A weight some of whose reads are a model's narrowing reads (`narrow.read_through`: its cast under
    `NARROW_READ`, where a forward handed a copy reads it) is planned a copy however it reaches those reads:
    through a stack's layer-boundary tie (row 15471), a custom derivative's primal, two reads at once, a scan
    or a while loop reading it whole every iteration (closed over or carried as it entered), a per-shard
    map, or beside a read of it as stored,
    which reads the master (row 16708: each was refused, its reads' cotangents summed narrow, where a read
    now widens its own and every sum is fp32). A weight cast anywhere but such a read, or read from a scan's
    stacked outputs holding it, is planned none."""
    from dew.nn.derivative_kinds import Protected
    from dew.nn.derivatives import declared_tangent, formed_together
    from dew.nn.protocols import NARROW_READ
    from dew.training.narrow import program_reads

    def narrow(value):
        with jax.named_scope(NARROW_READ):
            return value.astype(jnp.bfloat16)

    def tied(params, x):
        x, held = formed_together(x, params)
        return (narrow(x) @ narrow(held["kernel"])).sum()

    doubled = declared_tangent(Protected(), lambda value: value,
                               lambda primals, tangents: (primals[0], 2 * tangents[0]))

    def derived(params, x):
        return (narrow(x) @ narrow(doubled(params["kernel"]))).sum()

    def twice(params, x):
        kernel = params["kernel"]
        return (narrow(x) @ narrow(kernel)).sum() + (narrow(x) @ narrow(kernel).T).sum()

    def looped(params, x):
        total, _ = jax.lax.scan(lambda carry, _: (carry + (narrow(x) @ narrow(params["kernel"])).sum(), None),
                                jnp.zeros((), jnp.bfloat16), None, length=3)
        return total

    def while_looped(params, x):
        def body(carry):
            step, total = carry
            return step + 1, total + (narrow(x) @ narrow(params["kernel"])).sum()

        return jax.lax.while_loop(lambda carry: carry[0] < 3, body, (0, jnp.zeros((), jnp.bfloat16)))[1]

    def while_carried(params, x):
        # The kernel carried as it entered, each iteration reading it; its predicate reads it too, so JAX
        # keeps it a carry (`while_loop` makes a carry its body forwards and its predicate never reads a
        # constant).
        def body(carry):
            step, kernel, total = carry
            return step + 1, kernel, total + (narrow(x) @ narrow(kernel)).sum()

        def going(carry):
            return (carry[0] < 3) & (narrow(carry[1])[0, 0] > -jnp.inf)

        return jax.lax.while_loop(going, body, (0, params["kernel"], jnp.zeros((), jnp.bfloat16)))[2]

    def mapped(params, x):
        mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("data",))
        local = jax.shard_map(lambda rows, kernel: narrow(rows) @ narrow(kernel), mesh=mesh,
                              in_specs=(jax.sharding.PartitionSpec("data"), jax.sharding.PartitionSpec()),
                              out_specs=jax.sharding.PartitionSpec("data"))
        return local(x, params["kernel"]).sum()

    def raw(params, x):
        return (narrow(x) @ params["kernel"].astype(jnp.bfloat16)).sum()

    def stacked(params, x):
        # A scan returning the kernel as each step's stacked output, which the step then reads narrowly.
        _, steps = jax.lax.scan(lambda carry, _: (carry, params["kernel"]), jnp.zeros(()), None, length=2)
        return (narrow(x) @ narrow(steps[0])).sum()

    def beside_stored(params, x):
        return (narrow(x) @ narrow(params["kernel"])).sum() + (x @ params["kernel"]).sum()

    params, x = {"kernel": jnp.ones((4, 4), jnp.float32)}, jnp.ones((2, 4), jnp.float32)

    def casts(loss) -> dict:
        return program_reads(jax.make_jaxpr(loss)(params, x), params).casts

    copied = {("kernel",): jnp.dtype(jnp.bfloat16)}
    for loss in (tied, derived, twice, looped, while_looped, while_carried, mapped, beside_stored):
        assert casts(loss) == copied, loss.__name__
    assert casts(raw) == casts(stacked) == {}


def test_a_narrow_gather_that_reads_the_master_is_planned_no_copy():
    """A gather moving a matrix in a float narrower than it is stored that reads the master (an expert
    dispatch's of a bank, `sharding.gathered_whole`: gpt-oss's fp32 banks under bf16) is no narrowing read,
    and its matrix is planned no copy (row 16824: a copy planned there that no read took, two bytes an
    element rewritten each update, the master cast all the same); one a step's copy takes the place of once
    a plan holds it (`sharding.narrowly`'s `copied`: a looped block's gathered read, `gathered_over`) is
    planned its copy."""
    from jax.sharding import PartitionSpec as P

    from dew.nn.sharding import gathered_whole, narrowly
    from dew.training.narrow import program_reads

    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("fsdp",))
    params, x = {"bank": jnp.ones((4, 4), jnp.float32)}, jnp.ones((2, 4), jnp.bfloat16)

    def planned(gather) -> dict:
        def loss(params, x):
            def local(rows, bank):
                return rows @ gather(bank).astype(jnp.bfloat16)

            return jax.shard_map(local, mesh=mesh, in_specs=(P(), P("fsdp")), out_specs=P(), check_vma=False)(
                x, params["bank"]).sum()

        return program_reads(jax.make_jaxpr(loss)(params, x), params).casts

    def read_through_copy(bank):
        return narrowly(lambda shard: jax.lax.all_gather(shard, "fsdp", axis=0, tiled=True), bank,
                        jnp.bfloat16, copied=True)

    assert planned(lambda bank: gathered_whole(bank, P("fsdp"), jnp.bfloat16)) == {}
    assert planned(read_through_copy) == {("bank",): jnp.dtype(jnp.bfloat16)}


def test_a_decoder_whose_lookup_and_head_read_one_table_steps_through_its_copy():
    """A decoder whose token lookup and vocabulary head read one table (`tie_embeddings`), its copies on and
    its products at the default precision, where its head rounds its operands to bf16 (`rounds_to_bf16`),
    steps through a compute copy of that table and of each matrix it reads narrow, none of a norm's scale,
    each copy the cast of the parameters its update wrote (`_copies_of`): the head's read takes the copy, the
    lookup gathers the master's rows, and their cotangents sum in fp32 (row 16708: a weight read twice took
    no copy, its casts run every step). A head asked for fp32 logits reads the table whole, and no copy."""
    from dew.training import Layout, MeshSpec, Trainer

    objective, batch = _decoder(precision="default")
    with chosen(narrow_copies="on"):
        trainer = Trainer(objective, optax.adam(1e-3), key=jax.random.key(0), mesh=MeshSpec(),
                          advanced=TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0)))
        state = trainer.initial_state()
        stepped, *_ = trainer.compile(state, batch)(state, batch)
    copies = _copies_of(stepped)
    assert any(path[-1] == "embedding" for path in copies), sorted(copies)
    assert not any("scale" in path or "norm" in path[-2] for path in copies), sorted(copies)


def test_a_parameter_the_steps_projection_computes_anew_is_planned_no_copy():
    """A step reads its parameters projected (`Objective.projected`: an AltUp layer's clamped prediction
    coefficients, or an objective's own constraint, here one clipping each query projection before the
    forward), so a copy of the stored value, or a window's stack of it, would hand the forward the unclipped
    one: a parameter the projection computes anew is planned no copy, its read casting the clipped value
    (`narrow.projected_anew`), and every other matrix the step reads narrow keeps its copy."""
    from dew.objectives.lm import LMObjective
    from dew.training import Layout, MeshSpec, Trainer
    from dew.training.narrow import held_copies

    class Clipped(LMObjective):
        def projected(self, params, *, updated: bool):
            def clipped(path, leaf):
                return jnp.clip(leaf, -0.01, 0.01) if "q_proj" in jax.tree_util.keystr(path) else leaf
            return params if updated else jax.tree_util.tree_map_with_path(clipped, params)

    objective, batch = _decoder()
    with chosen(narrow_copies="on"):
        trainer = Trainer(Clipped(objective.model, seq_len=8, pad_id=0), optax.adam(1e-3),
                          key=jax.random.key(0), mesh=MeshSpec(),
                          advanced=TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0)))
        state = trainer.initial_state()
        stepped, *_ = trainer.compile(state, batch)(state, batch)
    copies = held_copies(stepped.compute)
    assert copies and not any("q_proj" in path for path in copies), sorted(copies)


def test_only_a_weight_one_narrowing_read_reads_once_takes_its_gradient_at_its_copy():
    """A step takes a weight's gradient at its compute copy, in the copy's dtype, only where one narrowing
    read reads each of its elements once (`Reads.once`): a matrix read once, a stack each of whose layers a
    scan reads as its slice, one each branch of a conditional reads once, and one a call returns that its
    caller reads once. A table read twice (a tied lookup and head), a looped block's matrix each pass of its
    loop reads (a scan's, or a while loop's as often as it iterates, which no program states), and one read
    also outside a narrowing read sum two cotangents, which stay fp32, read through
    the master; and none at all in a window of more than one microbatch, under a loss scale, or in a window
    committed apart."""
    from dew.nn.protocols import NARROW_READ
    from dew.nn.sharding import narrowly
    from dew.training.narrow import at_copies, program_reads

    def read(weight):
        with jax.named_scope(NARROW_READ):
            return weight.astype(jnp.bfloat16)

    @jax.custom_jvp
    def handed(weight):
        # A program that returns its operand, which JAX inlines no further (a jit of no equation it does).
        return weight

    handed.defjvp(lambda primals, tangents: (primals[0], tangents[0]))

    def loss(variables, x):
        params = variables["params"]
        tied = x @ read(params["tied"]) + x @ read(params["tied"]).T
        stacked, _ = jax.lax.scan(lambda h, weight: (h @ read(weight), None), x, params["stack"])
        looped, _ = jax.lax.scan(lambda h, _: (h @ read(params["looped"]), None), x, None, length=3)
        _, repeated = jax.lax.while_loop(
            lambda carry: carry[0] < 3, lambda carry: (carry[0] + 1, carry[1] @ read(params["repeated"])),
            (0, x))
        branch = jax.lax.cond(x[0, 0] > 0, lambda: x @ read(params["branch"]),
                              lambda: x @ read(params["branch"]).T)
        mixed = x @ read(params["mixed"]) + x @ params["mixed"].astype(jnp.bfloat16)
        # Returned by a call its caller reads on.
        passed = x @ read(handed(params["passed"]))
        # This single cast serves the forward alone. The transpose
        # still moves the cotangent in the original dtype.
        moved = narrowly(jnp.transpose, params["moved"], jnp.bfloat16, copied=True)
        return jnp.sum(x @ read(params["once"]) + tied + stacked + looped + repeated + branch + mixed
                       + passed) + jnp.sum(moved)

    square = jax.ShapeDtypeStruct((8, 8), jnp.float32)
    stack = jax.ShapeDtypeStruct((2, 8, 8), jnp.float32)
    variables = {"params": {"once": square, "tied": square, "stack": stack, "looped": square, "moved": square,
                            "repeated": square, "branch": square, "mixed": square, "passed": square}}
    traced = jax.make_jaxpr(loss)(variables, jax.ShapeDtypeStruct((4, 8), jnp.bfloat16))
    reads = program_reads(traced, variables, ("params",))
    assert set(reads.casts) == {(name,) for name in variables["params"]}, reads.casts
    assert reads.once == {("once",), ("stack",), ("branch",), ("passed",)}, reads.once
    copies = dict.fromkeys(reads.casts, jnp.dtype(jnp.bfloat16))
    assert at_copies(reads.once, copies, window=1, scaled=False, apart=False) == reads.once
    for window, scaled, apart in [(2, False, False), (1, True, False), (1, False, True)]:
        assert not at_copies(reads.once, copies, window=window, scaled=scaled, apart=apart)


def test_a_matrix_a_while_loop_carries_meets_the_activations_only_where_an_iteration_mixes_them():
    """A weight a while loop reads beside the activations it carries (`program_reads`' `mixed`,
    `programs.mixed_reads`) meets them only where an iteration of the loop, or its result after none, puts a
    value of it beside theirs outside a product: contracted with them each iteration it meets them nowhere;
    handed through the carry to the place an iteration adds to the activations, on its second, it does; and
    returned by a loop whose body replaces it (by zeros, or by the activations themselves), then added to
    the activations, it does (a loop of no iteration returns it as it entered); that last result laid out
    and contracted with them, it does not."""
    from dew.training.narrow import program_reads

    def contracted(params, x):
        return jax.lax.while_loop(lambda carry: carry[0] < 3,
                                  lambda carry: (carry[0] + 1, carry[1] @ params["contracted"]), (0, x))[1]

    def rotated(params, x):
        def body(carry):
            step, first, second, h = carry
            return step + 1, second, first, h + second

        return jax.lax.while_loop(lambda carry: carry[0] < 3, body,
                                  (0, params["rotated"], jnp.zeros_like(x), x))[3]

    def replaced(params, x):
        _, kept = jax.lax.while_loop(lambda carry: carry[0] < 3,
                                     lambda carry: (carry[0] + 1, jnp.zeros_like(carry[1])),
                                     (0, params["replaced"]))
        return kept + x

    def overwritten(params, x, weight="overwritten"):
        # The body hands the carry the activations: the weight after no iteration, the activations after one.
        _, kept = jax.lax.while_loop(lambda carry: carry[0] > 0, lambda carry: (carry[0] - 1, x),
                                     (jnp.int32(x.shape[0]) - 8, params[weight]))
        return kept

    def contracted_after(params, x):
        # Either value laid out and contracted with the activations: no value of the weight beside theirs.
        return x @ overwritten(params, x, "contracted after").T

    square = jax.ShapeDtypeStruct((8, 8), jnp.float32)
    params = {"contracted": square, "rotated": square, "replaced": square, "overwritten": square,
              "contracted after": square}

    def loss(params, x):
        return jnp.sum(contracted(params, x) + rotated(params, x) + replaced(params, x)
                       + (overwritten(params, x) + x) + contracted_after(params, x))

    traced = jax.make_jaxpr(loss)(params, square)
    reads = program_reads(traced, params, mixed=True)
    assert reads.mixed == {("rotated",), ("replaced",), ("overwritten",)}, reads.mixed


@pytest.mark.check1_shards(seeds=8, per_task=2)
@pytest.mark.parametrize("optimizer", ["muon", "adamw"])
def test_a_step_taking_its_gradients_at_its_copies_trains_as_one_taking_them_at_its_masters(optimizer):
    """A step taking each weight one narrowing read reads once at its copy (`at_copies` of the copies the
    trainer holds and its model's reads: the decoder's layer matrices, its tied table read twice aside)
    holds that gradient in bfloat16 from the backward to the update and hands it over two ways
    (`transaction._handed`): as it arrived to a clipped optimizer, which widens each gradient in its own
    reads (`dew.optim.widens`), and widened to its parameter's float32 to the same optimizer wrapped in a
    chain, which reads its gradients as the step hands them over; the two train a decoder's parameters,
    copies and optimizer state bit for bit alike over three steps. Its parameters and losses are on par
    from float64 with a run under a unit loss scale, which takes every gradient at its
    master (`at_copies` takes none under a scale) and holds no copies, its products casting the masters
    themselves (check 1)."""
    from flax import linen as nn
    from flax.training.dynamic_scale import DynamicScale

    from dew.optim import AdamW, Muon
    from dew.training.narrow import at_copies, held_copies, program_reads

    config = OptimConfig(optimizer=Muon() if optimizer == "muon" else AdamW(), lr=1e-2, clip=1.0)
    if not drawing():
        taken, _, trainer = _trained(config, copies=True)
        chained, _, _ = _trained(optax.chain(config.build(3)), copies=True)
        tokens, variables = jnp.ones((1, 8), jnp.int32), nn.unbox(taken.variables)
        reads = program_reads(jax.make_jaxpr(trainer.objective.model.apply)(variables, tokens), variables,
                              ("params",))
        assert at_copies(reads.once, held_copies(taken.compute), window=1, scaled=False, apart=False), reads
        jax.tree.map(lambda ours, theirs: np.testing.assert_array_equal(np.asarray(ours), np.asarray(theirs)),
                     (taken.variables, taken.compute, jax.tree.leaves(taken.opt_state)),
                     (chained.variables, chained.compute, jax.tree.leaves(chained.opt_state)))

    def run(copies, seed):
        state, losses, _ = _trained(config, copies=True, seed=int(seed),
                                    dynamic_scale=False if copies else DynamicScale(scale=1.0))
        # Its moments held in float32 whatever its parameters' dtype (`OptimConfig`'s), so no float64 truth
        # of them: the hand-off arms above hold them bit for bit.
        return {"state": state.variables, "losses": losses}

    layouts_agree(run, lambda seed: (np.int32(seed),), f"{optimizer}'s gradients taken at the copies",
                  layout=True, reference=False)


def test_a_gathered_loops_sm103_step_gathers_each_matrix_as_its_compute_copy_alone():
    """A bf16 decoder's gathered loop over fp32 masters, its step compiled for eight compile-only sm103 GPUs
    under FSDP, each pass recomputed in its backward (`Loop.remat`), where the step holds the masters' bf16
    compute copies (`COPIES`, as on every GPU): each matrix the looped region gathers moves its copy's bf16
    shards alone (`gathered_over`'s `copy`), never its fp32 master beside them, which no forward of the
    region reads and XLA kept as a collective all the same (row 19288: a 12-layer block's attention and
    feed-forward masters gathered whole in fp32 beside their copies). The token table apart, whose lookup
    reads its fp32 rows as stored."""
    from sharded import between_devices
    from token_support import token_rows

    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_block import REMAT_POLICIES
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.objectives.lm import LMObjective
    from dew.optim import AdamW
    from dew.telemetry.trace import collective
    from dew.training import Layout, MeshSpec, Trainer
    from dew.training.ahead import compile_ahead

    vocabulary = 256
    model = CausalTransformer(vocab_size=vocabulary, emb_features=128, num_layers=4, num_heads=2, head_dim=64,
                              mlp_features=512, max_seq_len=64, dtype="bfloat16",
                              remat=REMAT_POLICIES["minimal_with_context"],
                              loop=Loop(2, layers=(1, 3), remat=True, gathered=True))
    trainer = Trainer(LMObjective(model, 64), OptimConfig(optimizer=AdamW(), lr=1e-3).build(4), key=0,
                      mesh=MeshSpec(fsdp=8).build(compile_only_gpus("sm103", 8, 2**36)),
                      advanced=TrainerAdvanced(layout=Layout(min_shard=1)), split=1)
    compile_ahead(trainer, token_rows(vocabulary, 8, 65))
    gathered = [(shape, element) for op in between_devices(trainer.executable)
                if collective(op.op) == "all-gather" and not op.op.endswith("-start")
                and any("looped" in traced.op_name for traced in op.traced)
                for shape, element in zip(op.shapes, op.arrays, strict=True)
                if len(shape) == 2 and vocabulary not in shape]
    assert gathered and {element for _, element in gathered} == {"bf16"}, gathered
