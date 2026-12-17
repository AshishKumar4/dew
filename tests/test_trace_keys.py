"""An objective states the value its loss traces by (`Objective.trace_key`): equal for two built alike, so
a refit or a resume in the same process reads the step its equal traced (row 3873), and apart for one
whose loss reads another setting, module or held tree, or a head at another policy."""

import dataclasses
import functools

import jax
import numpy as np
import pytest
from model_support import attending
from objective_cases import cases
from objective_data import corpus_windows

from dew.data.text import ByteTokenizer
from dew.decision import DecisionObjective, Specials
from dew.decision.layout import SegmentLayout
from dew.diffusion.discrete import MDLM
from dew.nn.backbones import CausalTransformer
from dew.objectives.base import HELD, UNKEYED, Objective, frozen_value, stated_trace
from dew.objectives.diffusion.masked import MaskedDiffusionObjective
from dew.objectives.lm.objective import LMObjective
from dew.objectives.rl.grpo import GRPOObjective
from dew.objectives.rl.preference import DPOObjective
from dew.optim import Adam


def tiny(**fields) -> CausalTransformer:
    return CausalTransformer(**{"vocab_size": 8, "emb_features": 16, "num_layers": 1, "num_heads": 2,
                                "max_seq_len": 8, **fields})


def deciding(**settings) -> DecisionObjective:
    """A decision objective over a tiny backbone, its rows a state first, read by bytes."""
    backbone = CausalTransformer(vocab_size=256, emb_features=16, num_layers=1, num_heads=2, max_seq_len=96)
    specials = Specials(begin=None, separator=10, marker=0, marker_text="\x00", pad=255)
    layout = SegmentLayout.state_first_row(max_len=96, head_max_len=48, option_tokens=8)
    tokenizer = ByteTokenizer()
    return DecisionObjective(backbone, tokenizer=tokenizer, specials=specials, layout=layout, **settings)


BUILT = {
    # A decision objective's segments its loss reads as the windows it packs (`bounds`), never by name.
    "decision": (deciding, {"label_smoothing": 0.1}),
    "decision segments": (deciding, {"segments": 2}),
    # Its model's reading of a row's context, its one setting beside the modules a key holds.
    "decision context": (deciding, {"context_encoder": "backbone"}),
    "lm": (lambda **settings: LMObjective(tiny(), 8, **settings), {"z_loss": 1e-4}),
    "dpo": (lambda **settings: DPOObjective(tiny(), 8, **settings), {"beta": 0.5}),
    "dpo pairs": (lambda **settings: DPOObjective(tiny(), 8, **settings), {"pairs": 2}),
    "dpo segments": (lambda **settings: DPOObjective(tiny(), 8, **settings), {"segments": 1}),
    "grpo": (lambda **settings: GRPOObjective(tiny(), 8, **settings), {"beta": 0.5}),
    "masked": (lambda **settings: MaskedDiffusionObjective(tiny(causal=False), MDLM(mask_id=7)(), 8,
                                                           **settings), {"steps": 3}),
    "masked chunks": (lambda **settings: MaskedDiffusionObjective(tiny(causal=False), MDLM(mask_id=7)(), 8,
                                                                  **settings), {"head_chunks": 2}),
}


RUN_KINDS = ("lm", "decision", "jepa", "diffusion")
"""The run kinds whose objective a cell builds as its config does (`RunConfig.prepare`), what a run holds
beyond the bare objective (its tokenizer's processor, its preview, its pretrained source) among it."""


@pytest.fixture(scope="module")
@attending("xla")
def built_objectives(tmp_path_factory):
    """Per name, a builder of an objective and the first batch it trains on: every registered objective as
    its recipe builds it bare (`objective_cases.cases`), each run kind's as its config builds it (`run
    <kind>`, `RunConfig.prepare` over the first batch of the run's own data, a pretrained source's and a
    preview's settings among what it holds), as a run builds it, and the objectives no recipe registers (an
    indexer's LM, the world model's two), by their key alone."""
    import run_kinds
    from objective_data import first

    def run(kind: str):
        # A directory of each build's own, as each run's data writes its own cache.
        configured = run_kinds.KINDS[kind](tmp_path_factory.mktemp(kind), drawn=False)
        bounded = dataclasses.replace(configured, trainer=dataclasses.replace(configured.trainer,
                                                                              steps=1))
        objective = bounded.prepare().objective
        return objective, first(configured.data, objective)

    def indexed():
        # An LM whose sparse attention's indexer it trains beside the decoder.
        from test_indexer_training import SEQ, deepseek_stack

        from dew.objectives.lm.objective import IndexerTraining

        return LMObjective(deepseek_stack(4), SEQ, indexer=IndexerTraining("sparse", weight=0.5)), None

    def world(objective: str):
        # The world model's two objectives over a tiny tokenizer and its drawn tree.
        from test_world_model import _tiny_models

        from dew.objectives.world_model import TokenizerObjective, WorldModelObjective

        tokenizer, tokens, dynamics = _tiny_models()
        built = (TokenizerObjective(tokenizer) if objective == "tokenizer"
                 else WorldModelObjective(dynamics, tokenizer, tokens))
        return built, None

    # Built for its key alone (`None`, no batch): the cells that trace or fit an objective read the ones a
    # recipe or a config trains on.
    keyed = {"lm indexer": indexed, "world model": functools.partial(world, "dynamics"),
             "world tokenizer": functools.partial(world, "tokenizer")}
    windows = corpus_windows(tmp_path_factory.mktemp("corpus"))
    return {**cases(windows), **{f"run {kind}": functools.partial(run, kind) for kind in RUN_KINDS}, **keyed}


@dataclasses.dataclass(frozen=True)
class Other:
    """A value no objective's setting holds."""

    name: str


KEYLESS: frozenset[str] = frozenset()
"""The registered objectives that state no key, so a refit of theirs traces its step again: none, each
diffusion objective's process, grid, inputs' encoders, teacher tree and constant average stating theirs (row
6297)."""


def rolled_out(name: str, batch, objective):
    """A case's batch as its step trains on it: a PPO pack with the columns its rollout adds (`PPORollout`),
    the critic's baseline and its targets; a flow-GRPO batch with a walk's transitions over its latents
    (`FlowRollout`'s layout, `transition_rows`); every other case's as it is."""
    if name == "ppo":
        mask = np.asarray(batch["response_mask"], np.float32)
        return {**batch, "old_values": np.zeros_like(mask), "returns": mask}
    if name != "flow_grpo":
        return batch
    from dew.objectives.rl.flow import transition_rows

    rows = len(next(iter(batch.values())))
    states = np.zeros((rows, 3, *objective.latent_shape), np.float32)
    times = np.asarray([1.0, 0.5, 0.25], np.float32)
    densities, stochastic = np.zeros((rows, 2), np.float32), np.ones((rows, 2), bool)
    return {**batch, **transition_rows(states, times, densities, stochastic, np.zeros((rows,), np.float32))}


def unvalued(objective) -> list[str]:
    """The attributes of an objective that state no value, the ones of an objective it holds by its name."""
    left = type(objective)._untraced()
    found = []
    for held, value in sorted(vars(objective).items()):
        if held in left or held in HELD:
            continue
        if isinstance(value, Objective):
            found += [f"{held}.{inner}" for inner in unvalued(value)]
        elif frozen_value(value) is UNKEYED:
            found.append(held)
    return found


FITTED = sorted({*cases(None), *(f"run {kind}" for kind in RUN_KINDS)} - KEYLESS)
"""The objectives a fit of a step reads a batch for: every registered one as its recipe builds it and each
run kind's as its config does (`built_objectives`), its own case each, so one that a fit keys apart is
named by its case, and the cases share CI's groups."""


@attending("xla")
@pytest.mark.parametrize("name", FITTED)
def test_every_keyed_objectives_key_is_the_same_after_a_fit_as_built_anew(built_objectives, name):
    """Every objective a recipe or a run's config builds (`built_objectives`) that states a key states the
    same one after a fit of a step over the first batch its recipe trains on, its heads (its own, a policy's
    actor's) put back at the rung they were built at (`restore_head`, as a fit's ladder puts them back), as an
    objective built anew states: nothing a fit writes on it (its draw's memos, the programs it made, what its
    first step records) keys it apart from its equal's, so a refit in the same process reads its equal's step.
    A head the ladder moved keys apart, its programs another's."""
    import optax

    from dew.data.dataset import Loader
    from dew.objectives.lm.head import HeadedObjective
    from dew.training import MeshSpec, Trainer

    # One device: a recipe's first batch holds a couple of rows.
    mesh = MeshSpec().build(jax.devices()[:1])
    build = built_objectives[name]
    objective, batch = build()
    assert batch is not None, f"{name} builds no batch to fit a step over"
    batch = rolled_out(name, batch, objective)
    rows = len(next(iter(batch.values())))
    loader = Loader(train=lambda partition: iter([batch] * 2), val=None, records=None, batch=rows)
    held = {key: frozen_value(value) for key, value in vars(objective).items()}
    # Its heads, its own and those of the objectives it holds (a policy's actor), as built.
    heads = [(each, each.head_tile, each.head_fused) for each in (objective, *vars(objective).values())
             if isinstance(each, HeadedObjective)]
    Trainer(objective, optax.sgd(0.0), key=jax.random.key(0), mesh=mesh).fit(loader, steps=1, log_every=1)
    for each, tile, fused in heads:
        each.restore_head(tile, fused=fused)
    fitted, anew = stated_trace(objective), stated_trace(build()[0])
    written = sorted(key for key, value in vars(objective).items()
                     if key not in held or held[key] != frozen_value(value))
    assert fitted is not None and fitted == anew, f"{name} fitted apart by {written}"


@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize("kind", ["decision", "lettered", "shared"])
def test_a_decision_runs_refit_reads_the_step_its_first_fit_traced(tmp_path, kind):
    """A decision run fitted again in the same process, its trainer and objective built anew from its
    config, traces no step: it reads the one its first fit traced (`Objective.trace_key`, row 6253),
    over a question layout, a letter readout, and a request's questions over one copy of its state
    (`shared_for`)."""
    import run_kinds

    from dew.telemetry.compiles import Compiles

    run = getattr(run_kinds, kind)(tmp_path, drawn=False)
    traced = []
    for name in ("first", "again"):
        with Compiles("step") as compiles:
            run_kinds.trained(run, tmp_path, name)
        traced.append(sum(program.kind == "traced" for program in compiles.programs))
    assert traced[0] > 0 and traced[1] == 0, traced


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("built", [False, True], ids=["spec", "built"])
def test_a_refit_on_a_sequence_split_mesh_reads_the_step_its_first_fit_traced(built):
    """A trainer whose mesh splits the sequence fits again in the same process without tracing its step or
    its plan's candidates again, which its first fit traced: its key holds the links' measured figures
    (`dew.nn.sharding.trace_context`) and not the links its last compile decided, and each fit plans from
    the split the trainer was given, both of which keyed every refit on a tensor- or sequence-split mesh
    apart from the fit before it (row 6022: of the first fit's 9 programs JAX traced, the refit traced 6
    again, 4 now, its batches' placement and its evaluation alone); the kept step's spreads are its
    trace's (`Candidate.spread`). A mesh given built keys it by its value as its spec does (a JAX mesh is a
    context decorator, a callable, which the key refused, so every fit traced its step again)."""
    from dew.data.dataset import Loader
    from dew.optim import OptimConfig
    from dew.telemetry.compiles import Compiles
    from dew.training import MeshSpec, Trainer

    rows = {"text": np.random.default_rng(0).integers(0, 8, size=(8, 17)).astype(np.int32)}
    # The optimizer stated as a config, which keys the step.
    optimizer = OptimConfig(optimizer=Adam(), lr=1e-2)
    spec = MeshSpec(fsdp=2, sequence=2)
    trainer = Trainer(LMObjective(tiny(max_seq_len=16), 16), optimizer, key=jax.random.key(0),
                      mesh=spec.build(jax.devices()[:4]) if built else spec)
    fitted = []
    for _ in range(2):
        data = Loader(train=lambda partition: iter([rows] * 4), val=None, records=None, batch=8)
        with Compiles(None) as heard:
            trainer.fit(data, steps=2)
        fitted.append((dict(trainer.links), sum(program.kind == "traced" for program in heard.programs)))
    (first, tracing), (again, retracing) = fitted
    assert retracing <= tracing // 2, (tracing, retracing)
    assert {axis: link.spread for axis, link in again.items()} == {
        axis: link.spread for axis, link in first.items()}


@pytest.mark.mesh(devices=8)
def test_a_refit_lowers_again_the_steps_its_first_fit_let_go_tracing_none(tmp_path):
    """A fit's steps let go of their lowerings once its plan settles (`forget_unplanned`: a losing rung's
    executables freed) keep their traces, which close over no array, so a refit in the same process lowers
    them again and traces no step (`_candidates._LOWERABLE`), its run as the first fit's."""
    import run_kinds

    from dew.telemetry.compiles import Compiles
    from dew.training import _candidates

    run = run_kinds.lm(tmp_path, drawn=False)
    first = run_kinds.trained(run, tmp_path, "first")[0]
    # Every step the first fit kept let go of its lowering, as a search lets go of its losing rungs'.
    _candidates.forget_unplanned([held.candidate.lowered for held in list(_candidates._CANDIDATES.values())])
    with Compiles("step") as compiles:
        again = run_kinds.trained(run, tmp_path, "again")[0]
    # A compile of the step lowered from its kept trace, and no trace of it.
    kinds = [program.kind for program in compiles.programs]
    assert "traced" not in kinds and "compiled" in kinds, kinds
    jax.tree.map(np.testing.assert_array_equal, again.variables, first.variables)


def test_a_trace_kept_past_its_steps_release_holds_none_of_its_executables():
    """A step's trace kept once its lowering is let go (`_candidates._detached`, a refit's to lower again)
    holds none of the executables compiled from that lowering, its function gone, and lowers to a program
    computing what the step computed: JAX keeps a lowering, and every executable compiled from it, while the
    jaxpr it lowered lives (row 12131: the executables a kept lowering held filled a GPU outside XLA's
    pool)."""
    import gc

    import jax.numpy as jnp
    from jax.extend.backend import get_backend

    from dew.training import _candidates

    def held() -> int:
        gc.collect()
        return sum("kept_step" in executable.hlo_modules()[0].name
                   for executable in get_backend().live_executables())

    def traced(x):
        def kept_step(x):
            return jnp.sin(x) * 2.0 + 1.0

        return jax.jit(kept_step).trace(x)

    x = jnp.linspace(-3.0, 3.0, 8)
    step = traced(x)
    lowered = step.lower()
    # Compiled with options of its own, as Dew compiles a step (`compiling.targeted`).
    compiled = lowered.compile({"xla_cpu_enable_fast_math": False})
    stepped = np.asarray(compiled(x))
    kept = _candidates._detached(step)
    del step, lowered, compiled
    # The executables held counted before the kept trace compiles one of its own.
    assert (held(), np.array_equal(np.asarray(kept.lower().compile()(x)), stepped)) == (0, True)


def test_a_fit_lets_go_its_objective_and_the_executables_its_programs_compiled():
    """A fit's objective goes with its trainer, and with it every executable its own programs compiled
    (`Objective.program`, a cache of the objective's own): its draw (`Objective.initializer`) reaches its
    start's program inside a JIT's argument tree, whose structure keys caches outliving the fit (JAX's own;
    a kept start's programs, `dew.training.distributed.StartBuild.programs`), so the draw holds the
    objective weakly, where its bound method kept a released objective's evaluation and loss reduction
    executables alive."""
    import collections
    import gc
    import weakref

    import optax
    from jax.extend.backend import get_backend

    from dew.data.dataset import Loader
    from dew.training import Trainer

    def live() -> collections.Counter:
        gc.collect()
        return collections.Counter(executable.hlo_modules()[0].name
                                   for executable in get_backend().live_executables())

    rows = {"text": np.random.default_rng(0).integers(0, 8, size=(8, 17)).astype(np.int32)}
    data = Loader(train=lambda partition: iter([rows] * 4), val=lambda partition: iter([rows]), records=None,
                  batch=8)
    before = live()
    objective = LMObjective(tiny(max_seq_len=16), 16)
    Trainer(objective, optax.sgd(1e-2), key=jax.random.key(0)).fit(data, steps=2, log_every=1, eval_every=1)
    # The executables of the objective's own programs, by their modules' names.
    names = {f"jit_{program.function.__name__}" for _, program in objective._program_cache[1].values()}
    compiled = live()
    assert names and all(compiled[name] > before[name] for name in names), (names, compiled)
    gone = weakref.ref(objective)
    del objective
    after = live()
    assert (gone(), {name: after[name] - before[name] for name in names}) == (None, dict.fromkeys(names, 0))


def test_an_initializer_kept_alone_keeps_its_objective_and_draws_what_the_objective_draws():
    """An objective's initializer is a value its caller may keep alone, a factory's returned one, placed or
    mapped as the public pytree it is (rebuilt from its structure and children): it keeps its objective alive
    past the objective's other references, so it draws, and a trainer's start drawn from it is, what an equal
    objective's own draws (row 17117), while its structure holds the objective weakly (a fit's release, the
    test above). An objective caching its own initializer in its programs is a cycle the collector frees."""
    import gc
    import weakref

    import optax

    from dew.training import Trainer

    def made():
        objective = LMObjective(tiny(max_seq_len=16), 16)
        return jax.tree.map(lambda leaf: leaf, objective.initializer), weakref.ref(objective)

    initializer, kept = made()
    gc.collect()
    assert kept() is not None
    key = jax.random.key(0)
    equal = LMObjective(tiny(max_seq_len=16), 16)
    jax.tree.map(np.testing.assert_array_equal, initializer(key), equal.initializer(key))
    trainer = Trainer(equal, optax.sgd(0.0), key=key)
    jax.tree.map(np.testing.assert_array_equal, trainer.initial_state(initializer=initializer).variables,
                 trainer.initial_state().variables)
    del initializer
    gc.collect()
    assert kept() is None
    caching = LMObjective(tiny(max_seq_len=16), 16)
    caching.program("init", caching.initializer)
    cached = weakref.ref(caching)
    del caching
    gc.collect()
    assert cached() is None


@pytest.mark.parametrize("branch", ["none", "taken", "another_platforms"])
def test_a_program_calls_the_host_wherever_a_branch_of_it_does(branch):
    """A program calls the host (`dew.nn.programs.calls_the_host`, which keeps a step's trace from being
    kept past its lowering: `_candidates._bufferless`) where it calls a host callback (a
    `jax.pure_callback` over an array its function holds) here, and where only a branch another platform
    takes does (`jax.lax.platform_dependent`, which this platform's lowering holds none of); one calling
    none does not."""
    import jax.numpy as jnp

    from dew.nn.programs import calls_the_host

    held = np.full(3, 0.5, np.float32)

    def called(update):
        return jax.pure_callback(lambda: held[:1], jax.ShapeDtypeStruct((1,), jnp.float32))[0] * update

    def scaled(update):
        if branch == "none":
            return 0.5 * update
        if branch == "taken":
            return called(update)
        return jax.lax.platform_dependent(update, cpu=lambda update: 0.5 * update, default=called)

    assert calls_the_host(jax.make_jaxpr(scaled)(jnp.ones(3)).jaxpr) == (branch != "none")


@pytest.mark.mesh(devices=4)
def test_a_refit_by_an_optimizer_given_built_reads_its_step_and_keeps_none_of_it_alive():
    """A step keyed by an Optax transformation given built (a tuple, its key holding its `init` and `update`
    weakly: `Held`) keeps its trace once its lowering is let go, so a refit in the same process by the same
    transformation lowers it again and traces no step (row 16049: held strongly, every refit traced its
    ladder again). Its key keeps nothing alive past the transformation: once it and its trainers go, what its
    `init` owns, which the step's trace never names, goes too (`dew.objectives.drawn.owning`, row 16003). A
    subclass's two transformations over the same functions, each holding a rate its `update` reads, step
    apart, the second by its own rate: a key holds by its functions Optax's own types alone (`PARTED`)."""
    import gc
    import weakref

    import optax

    from dew.data.dataset import Loader
    from dew.telemetry.compiles import Compiles
    from dew.training import Trainer, _candidates

    class Owned:
        """What the transformation's `init` owns, which no trace names."""

    owned = Owned()
    rows = {"text": np.random.default_rng(0).integers(0, 8, size=(8, 17)).astype(np.int32)}

    def init(params, owned=owned):
        return optax.EmptyState()

    def scaled(rate: float):
        def update(updates, state, params=None):
            return jax.tree.map(lambda update: -rate * update, updates), state
        return update

    def stepped(optimizer):
        # One step, and how many steps its fit traced; every step kept then lets go of its lowering, as a
        # search lets go of its losing rungs'.
        trainer = Trainer(LMObjective(tiny(max_seq_len=16), 16), optimizer, key=jax.random.key(0))
        data = Loader(train=lambda partition: iter([rows] * 4), val=None, records=None, batch=8)
        with Compiles("step") as compiles:
            state = trainer.fit(data, steps=1)
        kept = [held.candidate.lowered for held in list(_candidates._CANDIDATES.values())]
        _candidates.forget_unplanned(kept)
        return state, sum(program.kind == "traced" for program in compiles.programs)

    class Rated(optax.GradientTransformation):
        """A transformation holding a rate beside its fields, which its `update` reads."""

        rate: float

        @property
        def update(self):
            return scaled(self.rate)

    optimizer = optax.GradientTransformation(init, scaled(1e-2))
    (first, traced_first), (refit, traced_refit) = stepped(optimizer), stepped(optimizer)
    assert traced_first > 0 and traced_refit == 0, (traced_first, traced_refit)
    jax.tree.map(np.testing.assert_array_equal, refit.variables, first.variables)
    slow, fast = Rated(init, scaled(0.0)), Rated(init, scaled(0.0))
    slow.rate, fast.rate = 1e-2, 1e-1
    stepped(slow)
    jax.tree.map(np.testing.assert_array_equal, stepped(fast)[0].variables,
                 stepped(optax.GradientTransformation(init, scaled(1e-1)))[0].variables)
    gone = weakref.ref(owned)
    del optimizer, init, owned, first, refit, slow, fast
    gc.collect()
    assert gone() is None


@pytest.mark.mesh(devices=4)
def test_a_fresh_state_drawn_for_an_optimizer_it_holds_keeps_none_of_it():
    """A trainer's fresh state, drawn once for its step key (`drawn_once`), whose key holds an Optax
    transformation given built (a tuple), here of the trainer's own methods, is kept in the trainer's own
    draws (`OwnedDraws`, row 16003): once the trainer goes it is freed, where a weak map of its owners' draws
    kept it alive through its own key, and nothing the transformation's functions own outlives it, neither an
    object no trace names nor the device array its `init` starts its state from, which the draw's trace
    captures, where a draw kept for every trainer of its key held them while kept."""
    import gc
    import weakref

    import optax

    from dew.training import Trainer

    class Owned:
        """What the transformation's `init` owns, which no trace names."""

    class Bound(Trainer):
        """A trainer whose transformation's functions are its own methods, its `init` owning an object and
        starting its state from a device array of a shape no other array of the process takes."""

        def __init__(self):
            super().__init__(LMObjective(tiny(max_seq_len=16), 16),
                             optax.GradientTransformation(self.started, self.updated), key=jax.random.key(0))
            self.owned, self.captured = Owned(), jax.numpy.full((3, 7, 5), 0.5, np.float32)

        def started(self, params):
            return {"captured": self.captured}

        def updated(self, updates, state, params=None):
            return updates, state

    trainer = Bound()
    trainer.initial_state()
    gone = [weakref.ref(trainer), weakref.ref(trainer.owned)]
    del trainer
    gc.collect()
    assert [ref() for ref in gone] == [None, None]
    assert not [array for array in jax.live_arrays() if array.shape == (3, 7, 5)]


def _owned_key(index: int):
    """A draw's key owning what it holds (`owning`): a tuple of a value no weak reference takes, which its key
    holds strongly, and an index."""
    from dew.objectives.drawn import Held

    return (Held(_OWNED_TUPLE), index)


_OWNED_TUPLE = ((np.zeros(1, np.float32),),)


def _drawn(held, key):
    return jax.random.normal(key, (2,)) + held


def test_an_owner_reading_others_draws_keeps_its_bound():
    """An owner reading the draws other owners of their keys keep (`OwnedDraws`) holds no more than
    `KEPT_DRAWS` of them, each taken through the bounded keeping its own draws are (row 16003): its least
    recently read dropped past the bound."""
    import jax.numpy as jnp

    from dew.objectives.drawn import KEPT_DRAWS, WHOLE, OwnedDraws, traced_draw

    others, reader = [OwnedDraws() for _ in range(KEPT_DRAWS + 2)], OwnedDraws()
    for index, other in enumerate(others):
        traced_draw(_drawn, jnp.zeros(2), jax.random.key(0), WHOLE, _owned_key(index), other)
    for index in range(len(others)):
        traced_draw(_drawn, jnp.zeros(2), jax.random.key(0), WHOLE, _owned_key(index), reader)
    assert len(reader.draws) == KEPT_DRAWS


def test_owners_drawing_on_many_threads_at_once_each_keep_their_own_draw():
    """Owners registering and reading others' draws on many threads at once (`traced_draw`'s `owner`, row
    16003) each keep their own draw, none refused for another's registering while it reads: a thread
    switching every microsecond, so a registration lands within another's read where nothing holds them
    apart. Each traces its draw over the one value and key made before the threads start, so the threads
    race over the owners' registrations and their traces alone, never over JAX's eager dispatch, which
    sixteen threads switching every microsecond crashed inside its seeding (SIGSEGV in `random_seed`)."""
    import sys
    from concurrent.futures import ThreadPoolExecutor

    import jax.numpy as jnp

    from dew.objectives.drawn import WHOLE, OwnedDraws, traced_draw

    owners = [OwnedDraws() for _ in range(128)]
    held, key = jnp.zeros(2), jax.random.key(0)
    switching = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        with ThreadPoolExecutor(16) as pool:
            list(pool.map(lambda index: traced_draw(_drawn, held, key, WHOLE, _owned_key(1000 + index),
                                                    owners[index]), range(128)))
    finally:
        sys.setswitchinterval(switching)
    assert [len(owner.draws) for owner in owners] == [1] * 128


def walk_programs(jaxpr) -> list:
    """Every forked walk's program (`recurrence_chunk._walk_once`'s nested `recurrence_walk`) a traced
    program calls, at any depth, as its calls hold them."""
    found = []
    for eqn in jaxpr.eqns:
        inner = [value for value in eqn.params.values() if isinstance(value, jax.extend.core.ClosedJaxpr)]
        if eqn.params.get("name") == "recurrence_walk":
            found.extend(inner)
        for program in inner:
            found.extend(walk_programs(program.jaxpr))
    return found
