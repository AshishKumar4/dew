"""dew.nn.kernels.tuning's picks in Dew's own JSON: every launch a step traces, its op, its arguments and
its timings, written and read back equal, through tokamax's public API alone."""

import dataclasses
import functools
import gc
import itertools
import json
import weakref
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tokamax
from jax._src import mesh as mesh_lib
from reference_error import assert_computes_the_oracle
from tuned import recorded

from dew import _cache
from dew.nn.kernels import generation, norm_swiglu, tuning
from dew.nn.kernels.templates import attention, report
from dew.nn.numerics import Numerics
from dew.telemetry import compiles


def stored(launches: list) -> list:
    """`launches` written as JSON as the picks store writes each (`tuning._launch_json`), and read
    back."""
    return [tuning._launch(json.loads(json.dumps(tuning._launch_json(ba)))) for ba in launches]


def test_a_steps_launches_and_their_timings_round_trip_through_dews_json():
    """Each launch of a norm seam and SwiGLU step, written as JSON as the picks store writes it
    (`_launch_json`, `dumps_picks`) and read back (`_launch`, `_read`), is the same op at the same key,
    with its configs' times; tokamax's own BoundArguments key them, so a read launch looks its pick up
    as a traced one does."""
    from test_tuning import operands, step

    keyed = recorded(step(), *operands(15))
    assert keyed
    again = stored(keyed)
    assert [(ba.op, ba.autotuning_cache_key) for ba in again] == [
        (tuning._identity(ba.op), ba.autotuning_cache_key) for ba in keyed]
    timing = tokamax.BenchmarkData(compile_time_ms=1.0, lower_time_ms=2.0, evaluation_times_ms=(3.0, 4.0),
                                   metadata={})
    picks = [(ba, tuning.Timings({ba.heuristics_config: timing})) for ba in keyed]
    kind = jax.devices()[0].device_kind
    entries = json.loads(tuning.dumps_picks(kind, picks))["data"]
    read = tuning._keyed([(tuning._launch(entry), tuning._timings(entry["timings"])) for entry in entries])
    assert set(read) == {(tuning._identity(ba.op), ba.autotuning_cache_key) for ba in keyed}
    for (op, _), (ba, timings) in read.items():
        [config] = timings
        assert config == ba.heuristics_config and timings.fastest_config == config
        assert timings[config] == timing
        assert isinstance(op, (norm_swiglu.RmsForward, norm_swiglu.RmsBackward, norm_swiglu.SwigluForward,
                               norm_swiglu.SwigluBackward))


def _norm_launch_and_two_configs():
    """A norm launch of `test_tuning`'s step, its derived config and another of its space."""
    from test_tuning import operands, step

    ba = next(ba for ba in recorded(step(), *operands(15)) if len(ba.autotuning_configs) > 1)
    other = next(config for config in ba.autotuning_configs if config != ba.heuristics_config)
    return ba, ba.heuristics_config, other


def _timed(ms):
    return tokamax.BenchmarkData(compile_time_ms=0.0, lower_time_ms=0.0, evaluation_times_ms=(ms,),
                                 metadata={})


def _merged_pick(kind: str, ba, timings: tuning.Timings) -> None:
    """`ba` measured at `timings` merged into the store of GPUs of `kind`, its entry as `tune` makes it."""
    tuning._store(kind, {tuning._launch_key(ba): (tuning._described(ba), timings)})


def test_a_pick_measured_under_another_jax_is_not_read(tmp_path, monkeypatch):
    """Picks persist per device, shape and JAX version: Pallas lowers a kernel in jax itself,
    which a release moves without jaxlib, so a launch measured under another jax is read by none here,
    kept in its own jax's store for its own checkout, and measured anew here into this jax's, which holds
    no copy of the other's (row 3837: one store for every jax kept each fork's copy, parsed by every read)."""
    # The store's own path (its jax's file), moved under `tmp_path`, not the suite's cache.
    cache, picks_path = _cache, _cache.kernel_picks_path
    monkeypatch.setattr(cache, "kernel_picks_path", lambda kind: str(
        tmp_path / Path(picks_path(kind)).relative_to(cache.default_compilation_cache_dir())))
    ba, derived, other = _norm_launch_and_two_configs()
    with monkeypatch.context() as patched:
        patched.setattr(jax, "__version__", "0.0.0.other")
        _merged_pick("gpu", ba, tuning.Timings({derived: _timed(2.0), other: _timed(1.0)}))
        theirs = _cache.kernel_picks_path("gpu")
    assert tuning._read(_cache.kernel_picks_path("gpu")) == ({}, [])
    _merged_pick("gpu", ba, tuning.Timings({derived: _timed(2.0), other: _timed(1.0)}))
    read, foreign = tuning._read(_cache.kernel_picks_path("gpu"))
    assert len(read) == 1 and foreign == []
    with monkeypatch.context() as patched:
        patched.setattr(jax, "__version__", "0.0.0.other")
        assert len(tuning._read(theirs)[0]) == 1


def _held_picks(monkeypatch, tmp_path, ba, picks: dict) -> None:
    """`picks`, each GPU model's timings, the ones tokamax's cache holds for `ba` (`get_autotuning_cache`)
    for this test alone, every other model none, and no store read (each at `tmp_path`, empty)."""
    monkeypatch.setattr(_cache, "kernel_picks_path", lambda kind: str(tmp_path / f"{kind}.json"))
    for kind in {jax.devices("cpu")[0].device_kind, *picks}:
        cache = ba.op.get_autotuning_cache(kind)
        if kind in picks:
            monkeypatch.setitem(cache, ba.autotuning_cache_key, picks[kind])
        else:
            monkeypatch.delitem(cache, ba.autotuning_cache_key, raising=False)


def _abstractly(mesh: jax.sharding.AbstractMesh) -> tuning.Placement:
    """A launch's placement traced under the abstract `mesh` alone (`tuning.Placement`), no concrete one."""
    return tuning.Placement(mesh, mesh_lib.empty_concrete_mesh)


def test_a_pick_is_read_for_the_gpu_its_launch_traced_for(tmp_path, monkeypatch):
    """A launch's pick read once its trace has ended, under the mesh it traced in (`tuning._placed_in`,
    `Observed.placed`), as tokamax reads it: the A100's pick under an abstract A100's mesh, where this
    process's default device (its CPU, whatever GPU the host holds) holds none."""
    ba, derived, other = _norm_launch_and_two_configs()
    a100 = generation.gpu_target("sm80").device_kind
    _held_picks(monkeypatch, tmp_path, ba, {a100: tuning.Timings({derived: _timed(2.0), other: _timed(1.0)})})
    placed = _abstractly(generation.gpu_mesh(
        jax.make_mesh((1,), ("data",), axis_types=(jax.sharding.AxisType.Explicit,)), "sm80"))
    with jax.default_device(jax.devices("cpu")[0]):
        with tuning._placed_in(placed):
            assert tuning._pick(ba.op, ba).fastest_config == other
        assert tuning._pick(ba.op, ba) is None


def test_a_launch_traced_under_no_mesh_reads_the_default_devices_pick_under_any_callers(tmp_path,
                                                                                       monkeypatch):
    """A launch traced under no mesh (its recorded mesh empty) has its pick read for the default device
    (`tuning._placed_in`), though its caller holds an A100's mesh: the default device's pick (this
    process's CPU, apart from the A100's whatever GPU the host holds), not the A100's."""
    ba, derived, other = _norm_launch_and_two_configs()
    host = jax.devices("cpu")[0]
    _held_picks(monkeypatch, tmp_path, ba, {
        generation.gpu_target("sm80").device_kind: tuning.Timings({derived: _timed(2.0), other: _timed(1.0)}),
        host.device_kind: tuning.Timings({derived: _timed(1.0), other: _timed(2.0)})})
    a100 = generation.gpu_mesh(jax.make_mesh((1,), ("data",), axis_types=(jax.sharding.AxisType.Explicit,)),
                               "sm80")
    empty = _abstractly(jax.sharding.AbstractMesh((), ()))
    with jax.default_device(host), jax.sharding.use_abstract_mesh(a100), tuning._placed_in(empty):
        assert tuning._mesh_kind(tuning.Placement.current()) == host.device_kind
        assert tuning._pick(ba.op, ba).fastest_config == derived


def test_a_launch_of_numpy_descriptors_keys_and_round_trips_as_jaxs():
    """The gated delta rule unpacked passes its chunk and span descriptors as NumPy arrays; each launch,
    recorded as the tuner records it while the rule traces (`tuning.seen`), keys them as shapes and
    dtypes (`KernelOp.keyed`), as it does JAX's arrays, so its launches round-trip through Dew's JSON
    as every other's."""
    import jax.numpy as jnp

    from dew.nn.kernels import fla_gdn

    q = jax.ShapeDtypeStruct((1, 64, 1, 64), jnp.bfloat16)
    v = jax.ShapeDtypeStruct((1, 64, 2, 64), jnp.bfloat16)
    g = jax.ShapeDtypeStruct((1, 64, 2), jnp.float32)
    beta = jax.ShapeDtypeStruct((1, 64, 2), jnp.bfloat16)
    h0 = jax.ShapeDtypeStruct((1, 2, 64, 64), jnp.float32)
    with tuning.seen() as found:
        jax.make_jaxpr(lambda *args: fla_gdn.chunk_gated_delta_rule(*args, None, 0.125, 64,
                                                                    interpret=True))(q, q, v, g, beta, h0)
    # The rule's launches as `KernelOp.keyed` gives them from the NumPy descriptors (`fla_gdn.sequences`),
    # which JSON has no form for unless they key as shapes.
    keyed = [observed.keyed for observed in found]
    assert keyed
    again = stored(keyed)
    assert [(ba.op, ba.autotuning_cache_key) for ba in again] == [
        (tuning._identity(ba.op), ba.autotuning_cache_key) for ba in keyed]


@dataclasses.dataclass(frozen=True)
class _Hooks:
    """A gemm-like launch's hooks: a function, and axes that decide its side operands."""

    epilogue: object
    axes: tuple[int, ...]


TILE = jax.ShapeDtypeStruct((8, 16), jnp.float32)


@dataclasses.dataclass(frozen=True)
class _HookedKernel(tuning.KernelOp):
    """A launch whose op holds a traced function, and whose argument `hooks` holds another, each traced
    at its tile for its picks' key."""

    HOOKS = ("prologue", "hooks")
    name = "hooked"
    config_cls = int
    prologue: object = None

    def _fwd(self, x, hooks, *, config, return_residuals=False):
        return x, None

    def _get_heuristics_config(self, ba):
        return 1

    def _get_autotuning_configs(self, ba):
        return {1, 2}

    def traced(self, name, value):
        if value is None or isinstance(value, str):
            return value
        if name == "prologue":
            return tuning.program(value, TILE)
        return dataclasses.replace(value, epilogue=self.traced("prologue", value.epilogue))


def test_a_hooked_launch_keys_by_what_its_hooks_compute_and_round_trips():
    """A template's traced functions, closures among them, key its picks by what they compute (their
    traced programs): two closures over equal values key alike and store and read back as the same
    launch; a closure over another value, another computation of one layout (a sum against a product,
    as two fused epilogues differ), hooks whose other fields differ (axes), and a launch without the
    function key apart."""
    def closure(scale):
        return lambda tile: tile * scale

    def keyed(prologue, epilogue, axes):
        op = _HookedKernel(prologue=prologue)
        return op.keyed(op.bind(TILE, _Hooks(epilogue, axes)))

    def key(launch):
        return tuning._identity(launch.op), launch.autotuning_cache_key

    first, again_alike = keyed(closure(2.0), closure(3.0), (0,)), keyed(closure(2.0), closure(3.0), (0,))
    assert key(first) == key(again_alike)
    [again] = stored([first])
    assert (again.op, again.autotuning_cache_key) == key(first)
    added = functools.partial(lambda combine, tile: combine(tile, tile), jnp.add)
    multiplied = functools.partial(lambda combine, tile: combine(tile, tile), jnp.multiply)
    assert key(keyed(closure(2.0), added, (0,))) != key(keyed(closure(2.0), multiplied, (0,)))
    for other in (keyed(closure(5.0), closure(3.0), (0,)), keyed(closure(2.0), closure(7.0), (0,)),
                  keyed(closure(2.0), closure(3.0), (1,)), keyed(None, closure(3.0), (0,))):
        assert key(other) != key(first)


def _times(scale, tile):
    """A module-level hook body: the tile times `scale`."""
    return tile * scale


@dataclasses.dataclass(frozen=True)
class _Times:
    """A module-level hook class: the tile times its scale, or plus it."""

    scale: object
    added: bool = False

    def __call__(self, tile):
        return tile + self.scale if self.added else tile * self.scale


def _hooks() -> list:
    """Hooks of every kind a launch holds: module-level functions, dataclasses of one and partials of them
    over numbers, arrays, lists and tuples and in either keyword order, closures over each, callable objects
    equal whatever they compute, hooks whose state is no field, and partials over random keys."""
    row = np.arange(16, dtype=np.float32)
    scales = (2.0, 3.0, 2, row, row[::-1].copy(), [2.0], (2.0,))

    def closure(scale):
        return lambda tile: tile * (scale[0] if isinstance(scale, (list, tuple)) else scale)

    def branching(scale):
        return lambda tile: tile * (2 if isinstance(scale, list) else 3)

    def first_keyword(tile, **settings):
        return tile * next(iter(settings.values()))

    def keyed(tile, key):
        return tile + jax.random.key_data(key)[0].astype(tile.dtype)

    return [_scaled_hook, *(_Times(scale) for scale in scales if not isinstance(scale, (list, tuple))),
            _Times(2.0, added=True), *(functools.partial(_times, scale) for scale in scales[:5]),
            *(closure(scale) for scale in scales), branching([1]), branching((1,)),
            functools.partial(jnp.add, 1.0), functools.partial(jnp.multiply, 2.0),
            functools.partial(first_keyword, a=2.0, b=3.0), functools.partial(first_keyword, b=3.0, a=2.0),
            _Initialized(2.0), _Initialized(3.0), _Equal(2.0), _Equal(3.0),
            functools.partial(keyed, key=jax.random.key(0)), functools.partial(keyed, key=jax.random.key(1))]


def test_two_hooks_share_an_identity_only_where_they_lower_to_one_program():
    """The identity's invariant (`tuning.KernelOp.identified`): two hooks of one launch's identity lower to
    one program, the same equations and constants, over every pair of hooks of every kind (`_hooks`); and
    where two do at the tile their identity is read and differ at the tile their kernel calls them (rows
    14179, 16065), the kernel calling the second takes a name of its own (`report.call_renames`), never
    certified or refused as the first's, and one calling the first more often takes the first's."""
    op = _HookedKernel()
    tile = jnp.ones((8, 16), jnp.float32)
    hooks = _hooks()
    keys = [op.identified("prologue", hook) for hook in hooks]

    def lowered(hook):
        closed = jax.make_jaxpr(lambda value: hook(value))(tile)
        return str(closed.jaxpr), [np.asarray(constant).tobytes() for constant in closed.consts]

    for (first, one), (second, other) in itertools.combinations(zip(keys, hooks, strict=True), 2):
        if first == second:
            assert lowered(one) == lowered(other), f"{one} and {other} share {first}"
            assert_computes_the_oracle(one(tile), other(tile), f"{one} and {other}", roundings=0)

    # Row 14179: two hooks alike at the square their identity is read at, apart at the rectangle the
    # kernel calls them at, share the identity; the kernel calling them through the tuner (`tuning.called`)
    # is named by what each ran there.
    def doubled(value):
        return value * 2.0

    def squares_doubled(value):
        return value * (2.0 if value.shape[0] == value.shape[1] else 3.0)

    square = jax.ShapeDtypeStruct((16, 16), jnp.float32)
    assert tuning.program(doubled, square) == tuning.program(squares_doubled, square)
    arguments = op.bind(TILE, _Hooks(None, ()))

    def kernel_named(hook, calls=1):
        with generation.assumed("sm90"), report.launching(op, arguments, 1):
            own = report.kernel_of(report.named("hooked_kernel"))[1]
            jax.make_jaxpr(lambda value: [tuning.called(hook, value) for _ in range(calls)])(
                jnp.ones((2, 16), jnp.float32))
            return report.call_renames()[own]

    assert kernel_named(doubled) == kernel_named(doubled, calls=2) != kernel_named(squares_doubled)


def _traced(block: compiles.Compiles) -> int:
    """The programs JAX traced while `block` was open (its trace events): what an identity's analysis cost."""
    return sum(program.kind == "traced" for program in block.programs)


def test_a_hook_is_traced_once_while_it_lives_under_one_configuration():
    """A launch's identity traces a hook once for its object while it lives (a model's layers share it), at
    the op's layouts and the trace's configuration: asked again, it traces no program (JAX's trace events);
    another object of one code, apart; a bundle rebuilt around the same callable (a bind's), traced once for
    it; arbitrary callable dataclasses, once an object; under another random bits' construction, apart where
    its program differs; let go, the hook is released, its identity holding no reference to it. The whole
    identity, its kernels' names (`report.launching`), reads it alike."""
    def scaling(scale):
        def hook(tile):
            return tile * scale
        return hook

    op, shared = _HookedKernel(), scaling(2.0)
    first, bundle = op.identified("prologue", shared), op.identified("hooks", _Hooks(shared, (0,)))
    with compiles.Compiles(None) as again:
        assert op.identified("prologue", shared) == first
        assert op.identified("hooks", _Hooks(shared, (0,))) == bundle
    assert _traced(again) == 0
    assert op.identified("prologue", scaling(3.0)) != first
    for hook in (_Times(2.0), _Initialized(2.0)):
        key = op.identified("prologue", hook)
        with compiles.Compiles(None) as again:
            assert op.identified("prologue", hook) == key
        assert _traced(again) == 0
    assert op.identified("prologue", _Times(2.0)) == op.identified("prologue", _Times(2.0))
    assert op.identified("prologue", _Times(2.0, added=True)) != op.identified("prologue", _Times(2.0))
    assert op.identified("prologue", _Initialized(2.0)) == op.identified("prologue", _Initialized(2.0))
    let_go = scaling(5.0)
    op.identified("prologue", let_go)
    released = weakref.ref(let_go)
    del let_go
    gc.collect()
    assert released() is None
    hooked = _HookedKernel(prologue=shared)
    target = generation.gpu_target()
    whole = report._identity(hooked, hooked.bind(TILE, _Hooks(shared, (0,))), target)
    assert whole == report._identity(hooked, hooked.bind(TILE, _Hooks(shared, (0,))), target)
    assert whole != report._identity(hooked, hooked.bind(TILE, _Hooks(scaling(4.0), (0,))), target)
    # A tuning run reads the same identities, traced no more: the op its picks name it by, its launch's
    # pick key and stored entry, each hook argument among them (row 14185: each retraced every reached
    # launch's hooks).
    launch = hooked.keyed(hooked.bind(TILE, _Hooks(shared, (0,))))
    with compiles.Compiles(None) as again:
        read = (tuning._identity(hooked), launch.autotuning_cache_key, tuning._launch_json(launch))
    assert _traced(again) == 0 and read[0] == tuning._identity(hooked)

    def drawing(tile):
        return tile + jax.random.bits(jax.random.key(0), tile.shape).astype(tile.dtype)

    with jax.threefry_partitionable(new_val=True):
        partitionable = op.identified("prologue", drawing)
    with jax.threefry_partitionable(new_val=False):
        assert op.identified("prologue", drawing) != partitionable


@pytest.mark.parametrize("biased", (False, True))
def test_rebuilt_softcap_and_bias_hooks_share_their_analysis(biased):
    from dew.nn.kernels.templates.attention_mosaic import MosaicForward

    def cap():
        hook = attention.Capped(2.0)
        return attention.Biased(hook) if biased else hook

    @dataclasses.dataclass(frozen=True)
    class Scored(MosaicForward):
        score_kinds: tuple[attention.Kind, ...] = (attention.Kind.KEY,) if biased else ()
        score_dtypes: tuple[str, ...] = ("float32",) if biased else ()

    op = Scored()
    first = op.identified("score_mod", cap())
    with compiles.Compiles(None) as again:
        keys = [op.identified("score_mod", cap()) for _ in range(2)]
    assert keys == [first, first] and _traced(again) == 0
    changed = attention.Capped(3.0)
    changed = attention.Biased(changed) if biased else changed
    assert op.identified("score_mod", changed) != first


@pytest.mark.parametrize("forms", (("fast", "accurate"), ("accurate", "fast")))
def test_a_retained_score_hook_keys_each_run_precisions_program(forms):
    from dew.nn.kernels.templates.attention_mosaic import MosaicForward, Tiles

    def contextual(scores, queries, keys):
        del queries, keys
        return scores * (2.0 if generation.numerics().forms == "accurate" else 3.0)

    op = MosaicForward(score_mod=contextual)
    q = jax.ShapeDtypeStruct((1, 16, 1, 16), jnp.bfloat16)
    starts = jax.ShapeDtypeStruct((1, 16), jnp.int32)
    bound = op.bind(q, q, q, starts, starts, None, None, (), (), None,
                    residuals=attention.Kept.NONE, interpret=True)
    identities, programs, names = [], [], []
    for form in forms:
        with generation.run_precision(Numerics(forms=form)):
            direct = op.traced("score_mod", contextual)
            held = op.identified("score_mod", contextual)
            assert held == direct
            programs.append(held)
            identities.append(report._identity(op, bound, generation.gpu_target()))
            with report.launching(op, bound, Tiles(16, 16, 2, 1, family="wgmma")):
                names.append(report.named("attention"))
            value = contextual(jnp.ones((1, 1)), None, None)
            expected = np.full((1, 1), 2.0 if form == "accurate" else 3.0)
            assert_computes_the_oracle(value, expected, form, roundings=0)
    assert programs[0] != programs[1]
    assert identities[0] != identities[1]
    assert names[0] != names[1]


@dataclasses.dataclass(frozen=True, eq=False)
class _Initialized:
    """A hook class whose scale is no field of it (`InitVar`): no description of its fields says what its
    call reads."""

    scale: dataclasses.InitVar[float]

    def __post_init__(self, scale):
        object.__setattr__(self, "_scale", scale)

    def __call__(self, tile):
        return tile * self._scale


class _Equal:
    """A callable object equal to every other of its class and hashing alike, whatever its scale."""

    def __init__(self, scale):
        self.scale = scale

    def __eq__(self, other):
        return isinstance(other, _Equal)

    def __hash__(self):
        return 0

    def __call__(self, tile):
        return tile * self.scale


@dataclasses.dataclass(frozen=True, eq=False)
class _CyclicScale:
    scale: float
    context: list

    def __call__(self, tile):
        return tile * self.scale


@dataclasses.dataclass(frozen=True, eq=False)
class _CyclicBundle:
    epilogue: object
    context: list


@pytest.mark.parametrize("bundled", (False, True))
def test_a_cyclic_hook_graph_names_its_finite_program(bundled):
    context = []
    hook = _CyclicScale(2.0, context)
    graph = _CyclicBundle(hook, context) if bundled else hook
    context.append(graph)
    op = _HookedKernel()
    direct = tuning.program(lambda tile: hook(tile), TILE)
    held = op.identified("hooks" if bundled else "prologue", graph)
    assert (held.epilogue if bundled else held) == direct
    assert_computes_the_oracle(hook(jnp.ones(TILE.shape, TILE.dtype)),
                              np.full(TILE.shape, 2.0), "cyclic hook", roundings=0)
    launch = _HookedKernel(prologue=None if bundled else hook)
    bound = launch.bind(TILE, graph if bundled else _Hooks(None, ()))
    with report.launching(launch, bound, 1):
        assert report.named("hooked") is not None


def _scaled_hook(tile):
    """A module-level hook, as a template's prologue is."""
    return tile * 2


@dataclasses.dataclass(frozen=True)
class _Grown:
    """A config a checkout grew a field of since a pick of it was stored: `swapped`, with a default."""
    block: int
    swapped: bool = False


@dataclasses.dataclass(frozen=True)
class _Required:
    """A config a checkout grew a field of with no default."""
    block: int
    stages: int


def test_a_stored_config_reads_a_field_its_checkout_added_with_a_default_as_that_default():
    """A pick stored before its config grew a field with a default (an orientation the launch did not have
    when the pick was measured) reads back with that default; a field added with no default, or a stored
    field the checkout no longer has, leaves the pick unreadable."""
    name = f"{__name__}:{_Grown.__qualname__}"
    assert tuning.decoded({"dataclass": name, "fields": {"block": 64}}) == _Grown(64)
    with pytest.raises(tuning.Unreadable):
        tuning.decoded({"dataclass": f"{__name__}:{_Required.__qualname__}", "fields": {"block": 64}})
    with pytest.raises(tuning.Unreadable):
        tuning.decoded({"dataclass": name, "fields": {"block": 64, "gone": 1}})


def test_a_programs_key_holds_what_its_equations_evaluate_under():
    """A key's bits drawn under Threefry's partitionable construction and under its default are different
    streams of one equation (its context, `JaxprEqnContext`): `tuning.program` keys them apart."""
    key = jax.ShapeDtypeStruct((), jax.random.key(0).dtype)

    def bits(seed):
        return jax.random.bits(seed, shape=(4,))

    with jax.threefry_partitionable(new_val=True):
        partitionable = tuning.program(bits, key)
    with jax.threefry_partitionable(new_val=False):
        default = tuning.program(bits, key)
    assert partitionable != default


