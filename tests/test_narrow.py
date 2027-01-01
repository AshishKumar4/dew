"""The narrow copies of the parameters the forward reads (`dew.training.narrow`)."""
import dataclasses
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
from dew.nn.numerics import Dtypes, Numerics
from dew.optim import Optax, OptimConfig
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
             remat=None, longer=None, seed=0, unit_scale=False):
    """Alternate two real batch shapes where requested, with a float64 truth for numerical comparisons, the
    loss scaled dynamically from a scale of one where `unit_scale` asks (its state's `DynamicScale`)."""
    from dew.batch import TEXT_KEY
    from dew.training import Layout, MeshSpec, Trainer

    wide = x64()
    objective, batch = _decoder(remat=remat, rows=rows, seed=seed,
                                dtype=jnp.float64 if wide else jnp.bfloat16)
    long = longer and {TEXT_KEY: jnp.asarray(np.random.default_rng(1).integers(1, 64, (longer, 9)),
                                             jnp.int32)}
    with chosen(narrow_copies='on' if copies else 'off', layer_scan='plain'):
        trainer = Trainer(objective, optimizer, key=jax.random.key(seed), mesh=MeshSpec(),
                          layout=Layout(min_shard=1, tolerance=1.0), accumulation=accumulation, split=split,
                          numerics=Numerics(Dtypes(params="float64") if wide else Dtypes(),
                                            loss_scaling="dynamic" if unit_scale else "auto"))
        # A configured optimizer built over the run's updates, as a fit builds it.
        trainer._horizon(steps // accumulation)
        state = trainer.initial_state()
        if unit_scale:
            unit = state.scale.replace(scale=jnp.ones_like(state.scale.scale))
            state = dataclasses.replace(state, scale=unit)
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
                       layout=Layout(min_shard=1, tolerance=1.0), accumulation=2,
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
        state, losses, _ = _trained(config, copies=True, seed=int(seed), unit_scale=not copies)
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
                      layout=Layout(min_shard=1), split=1)
    compile_ahead(trainer, token_rows(vocabulary, 8, 65))
    gathered = [(shape, element) for op in between_devices(trainer.executable)
                if collective(op.op) == "all-gather" and not op.op.endswith("-start")
                and any("looped" in traced.op_name for traced in op.traced)
                for shape, element in zip(op.shapes, op.arrays, strict=True)
                if len(shape) == 2 and vocabulary not in shape]
    assert gathered and {element for _, element in gathered} == {"bf16"}, gathered
