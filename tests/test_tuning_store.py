"""dew.nn.kernels.tuning's picks in Dew's own JSON: every launch a step traces, its op, its arguments and
its timings, written and read back equal, through tokamax's public API alone."""

import dataclasses
import functools
import gc
import itertools
import json
import os
import weakref
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tokamax
from jax._src import mesh as mesh_lib
from process_support import assert_exits_cleanly
from reference_error import assert_computes_the_oracle
from tuned import recorded

from dew import _cache
from dew.nn.kernels import generation, launches, norm_swiglu, pick_store, tuning, tuning_run
from dew.nn.kernels.templates import attention, launch_names, refusals
from dew.nn.numerics import Numerics
from dew.telemetry import compiles


def stored(launches: list) -> list:
    """`launches` written as JSON as the picks store writes each (`pick_store._launch_json`), and read
    back."""
    return [pick_store._launch(json.loads(json.dumps(pick_store._launch_json(ba)))) for ba in launches]


def _step_launches():
    from test_tuning import _shapes, step

    return recorded(step(), *_shapes(15))


def test_a_platform_whose_processes_never_fork_imports_the_kernels():
    """A process whose `os` registers nothing at fork (Windows') imports the kernels' tuning, which a CPU
    norm imports before it dispatches: its choices' writer is made afresh in a forked child only where a
    process forks."""
    assert_exits_cleanly("import os\nimport jax\ndel os.register_at_fork\n"
                         "import dew.nn.kernels.norm_swiglu\n")


def test_a_steps_launches_and_their_timings_round_trip_through_dews_json(tmp_path, monkeypatch):
    keyed = _step_launches()
    assert keyed
    expected = [(tuning._identity(ba.op), ba.autotuning_cache_key) for ba in keyed]
    assert [(ba.op, ba.autotuning_cache_key) for ba in stored(keyed)] == expected
    timing = tokamax.BenchmarkData(compile_time_ms=1.0, lower_time_ms=2.0, evaluation_times_ms=(3.0, 4.0),
                                   metadata={"kernels": ["norm", "activation"]}, peak_memory_mb=5.0)
    picks = [(ba, tuning.Timings({ba.heuristics_config: timing})) for ba in keyed]
    path = tmp_path / "picks"
    # A superseded derivation can no longer be compared, but its measured configs are still usable.
    kind = jax.devices()[0].device_kind
    store = json.loads(pick_store.dumps_picks(kind, picks))
    store["data"][0]["derived"] = {"dataclass": f"{__name__}:_Removed", "fields": {}}
    path.write_text(json.dumps(store))
    monkeypatch.setattr(_cache, "kernel_picks_path", lambda kind: str(path))
    assert not tuning_run.gaps(kind)
    read, foreign = pick_store._read(str(path))
    assert not foreign and set(read) == set(expected)
    for (op, _), (ba, _, timings) in read.items():
        [config] = timings
        assert config == ba.heuristics_config and timings.fastest_config == config
        assert timings[config] == timing
        assert isinstance(op, (norm_swiglu.RmsForward, norm_swiglu.RmsBackward, norm_swiglu.SwigluForward,
                               norm_swiglu.SwigluBackward))


def _timed(ms):
    return tokamax.BenchmarkData(compile_time_ms=0.0, lower_time_ms=0.0, evaluation_times_ms=(ms,),
                                 metadata={})


def _choice():
    ba = next(ba for ba in _step_launches() if len(ba.autotuning_configs) > 1)
    derived = ba.heuristics_config
    other = next(config for config in ba.autotuning_configs if config != derived)
    return ba, derived, other, tuning.Timings({derived: _timed(2.0), other: _timed(1.0)})


def test_a_pick_measured_under_another_jax_is_not_read(tmp_path, monkeypatch):
    """Each JAX version merges only its own measurements, preserving unreadable entries, and a writer keeps a
    store it cannot read whole rather than replacing it."""
    picks_path = _cache.kernel_picks_path
    monkeypatch.setattr(_cache, "kernel_picks_path", lambda kind: str(
        tmp_path / Path(picks_path(kind)).relative_to(_cache.default_compilation_cache_dir())))
    ba, derived, other, times = _choice()

    def store(timings):
        pick_store._store("gpu", {tuning._launch_key(ba): (pick_store._described(ba), timings)})
        return _cache.kernel_picks_path("gpu")

    with monkeypatch.context() as patched:
        patched.setattr(jax, "__version__", "0.0.0.other")
        theirs = store(times)
    assert pick_store._read(_cache.kernel_picks_path("gpu")) == ({}, [])
    path = Path(store(times))
    assert len(pick_store._read(theirs)[0]) == 1
    # A config with a field this checkout rebuilds as a list cannot key a timing.
    data = json.loads(path.read_text())
    foreign = json.loads(path.read_text())["data"][0]
    foreign["timings"][0][0] = {"tuple": [{"dataclass": f"{__name__}:_Grown", "fields": {"block": 64}}]}
    data["data"].insert(0, foreign)
    path.write_text(json.dumps(data))
    store(tuning.Timings({derived: ValueError(), other: _timed(0.5)}))
    read, kept = pick_store._read(str(path))
    assert len(read) == 1 and kept == [foreign]
    [gap] = tuning_run.gaps("gpu")
    assert (gap.derived, gap.picked, gap.derived_ms, gap.picked_ms) == (derived, other, 2.0, 0.5)
    # A store no checkout reads (another envelope) is read as none, and kept whole by a writer, which stores
    # nothing in its place.
    unreadable = json.dumps({"device_kind": "gpu", "rows": data["data"]})
    path.write_text(unreadable)
    assert pick_store._read(str(path)) == ({}, [])
    with pytest.raises(pick_store.Unmerged):
        store(times)
    assert path.read_text() == unreadable


def _placements(tmp_path, monkeypatch, *, host_pick=False):
    """Give the same launch different picks on the host and the abstract GPU."""
    ba, derived, other, times = _choice()
    host = jax.devices("cpu")[0]
    mesh = generation.gpu_mesh(jax.make_mesh((1,), ("data",), axis_types=(jax.sharding.AxisType.Explicit,)),
                               "sm80")
    monkeypatch.setattr(_cache, "kernel_picks_path", lambda kind: str(tmp_path / f"{kind}.json"))
    gpu = ba.op.get_autotuning_cache(generation.gpu_target("sm80").device_kind)
    monkeypatch.setitem(gpu, ba.autotuning_cache_key, times)
    cache = ba.op.get_autotuning_cache(host.device_kind)
    if host_pick:
        times = tuning.Timings({derived: _timed(1), other: _timed(2)})
        monkeypatch.setitem(cache, ba.autotuning_cache_key, times)
    else:
        monkeypatch.delitem(cache, ba.autotuning_cache_key, raising=False)
    return ba, host, mesh, derived, other


def test_a_pick_is_read_for_the_gpu_its_launch_traced_for(tmp_path, monkeypatch):
    ba, host, mesh, _, other = _placements(tmp_path, monkeypatch)
    with jax.default_device(host):
        with tuning_run._placed_in(tuning.Placement(mesh, mesh_lib.empty_concrete_mesh)):
            assert tuning._pick(ba.op, ba).fastest_config == other
        assert tuning._pick(ba.op, ba) is None


def test_a_launch_traced_under_no_mesh_reads_the_default_devices_pick_under_any_callers(tmp_path,
                                                                                       monkeypatch):
    ba, host, mesh, derived, _ = _placements(tmp_path, monkeypatch, host_pick=True)
    empty = tuning.Placement(jax.sharding.AbstractMesh((), ()), mesh_lib.empty_concrete_mesh)
    with jax.default_device(host), jax.sharding.use_abstract_mesh(mesh), tuning_run._placed_in(empty):
        assert tuning_run._mesh_kind(tuning.Placement.current()) == host.device_kind
        assert tuning._pick(ba.op, ba).fastest_config == derived


def test_a_launch_of_numpy_descriptors_keys_and_round_trips_by_their_values():
    """The gated delta rule unpacked passes its chunk and span descriptors as NumPy arrays, host constants
    its launches read as they trace; each launch, recorded as the tuner records it while the rule traces
    (`tuning.seen`), keys them by their shapes, dtypes and values (`KernelOp.keyed`, `tuning.Stated`), and
    its launches round-trip through Dew's JSON (`host`) as every other's."""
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
    # held as themselves.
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
    """Compare colliding identities on every pair of hooks, then lower hooks that agree only on
    their identity tile. Both the emitted names and the call's own trace must distinguish them."""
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

    from kernel_compile import triton_kernel

    from dew.nn import programs

    def doubled(value):
        return value * 2.0

    def squares_doubled(value):
        return value * (2.0 if value.shape[0] == value.shape[1] else 3.0)

    square = jax.ShapeDtypeStruct((16, 16), jnp.float32)
    assert tuning.program(doubled, square) == tuning.program(squares_doubled, square)
    # Hold the pre-trace key fixed. Only the rectangular kernel body distinguishes these calls.
    arguments = op.bind(TILE, _Hooks(doubled, ()))

    def kernel_names(hook, calls):
        with generation.assumed("sm90"), launch_names.launching(op, arguments, 1):
            provisional = launch_names.named("hooked_kernel")
            kernel = triton_kernel(hook, TILE, provisional)
            traced = jax.make_jaxpr(lambda x: tuple(kernel(x) for _ in range(calls)))(TILE)
            named = launch_names.kernels_renamed(traced.jaxpr)
            return provisional, [eqn.params["name"] for eqn in programs.equations(named)
                                 if eqn.primitive in programs.NATIVE_KERNELS]

    before, [first] = kernel_names(doubled, 1)
    assert kernel_names(doubled, 2) == (before, [first, first])
    same, [second] = kernel_names(squares_doubled, 1)
    assert before == same and first != second



def _traced(block: compiles.Compiles) -> int:
    """The programs JAX traced while `block` was open (its trace events): what an identity's analysis cost."""
    return sum(program.kind == "traced" for program in block.programs)


def test_a_hook_is_traced_once_while_it_lives_under_one_configuration():
    """A launch's identity traces a hook once for its object while it lives (a model's layers share it), at
    the op's layouts and the trace's configuration: asked again, it traces no program (JAX's trace events);
    another object of one code, apart; a bundle rebuilt around the same callable (a bind's), traced once for
    it; arbitrary callable dataclasses, once an object; under another random bits' construction, apart where
    its program differs; let go, the hook is released, its identity holding no reference to it. The whole
    identity, its kernels' names (`launch_names.launching`), reads it alike."""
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
    whole = refusals._identity(hooked, hooked.bind(TILE, _Hooks(shared, (0,))), target)
    assert whole == refusals._identity(hooked, hooked.bind(TILE, _Hooks(shared, (0,))), target)
    assert whole != refusals._identity(hooked, hooked.bind(TILE, _Hooks(scaling(4.0), (0,))), target)
    # A tuning run reads the same identities, traced no more: the op its picks name it by, its launch's
    # pick key and stored entry, each hook argument among them (row 14185: each retraced every reached
    # launch's hooks).
    launch = hooked.keyed(hooked.bind(TILE, _Hooks(shared, (0,))))
    with compiles.Compiles(None) as again:
        read = (tuning._identity(hooked), launch.autotuning_cache_key, pick_store._launch_json(launch))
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
            identities.append(refusals._identity(op, bound, generation.gpu_target()))
            with launch_names.launching(op, bound, Tiles(16, 16, 2, 1, family="wgmma")):
                names.append(launch_names.named("attention"))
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
    with launch_names.launching(launch, bound, 1):
        assert launch_names.named("hooked") is not None


def test_a_kernel_a_pricing_trace_named_keeps_its_identity_where_its_launch_names_it_on_a_mesh():
    """A derivation's pricing trace (`launches.priced_trace`, meshless) names a launch's kernel at the config
    a certification then names it at on its launch's mesh (`Mesh([device], ('launch',))`): the run's naming
    replaces the price's (`kernel_names.state`), the kernel keyed for every process
    (`launch_names.kernel_identity`). Named from the two contexts, it was kept by none: the 4B gated delta
    net's training launch, priced at its derived tiles, lowered each of its kernels unkeyed at every rung."""
    launch = _HookedKernel()
    bound = launch.bind(TILE, _Hooks(None, ()))
    priced = []

    def pricing(tile):
        priced.append(launch_names.named("priced_kernel"))
        return tile

    with launch_names.launching(launch, bound, 1):
        launches.priced_trace(pricing, TILE)
    with (jax.set_mesh(jax.sharding.Mesh(jax.devices()[:1], ("launch",))),
          launch_names.launching(launch, bound, 1)):
        run = launch_names.named("priced_kernel")
    assert priced != [run] and launch_names.kernel_identity(run) is not None
    assert launch_names.kernel_identity(priced[0]) is not None


def test_a_pricing_trace_reads_the_compile_only_gpu_its_caller_is_placed_on():
    """A pricing trace (`launches.priced_trace`) of a program placed on a compile-only H100's mesh, no GPU
    assumed, reads that H100 as its target though it holds no mesh. Read off the host's default device, a CPU
    has no launch of the template's to price, so a step compiled ahead raised as its picks were read."""
    mesh = jax.sharding.Mesh(np.array(generation.compile_only_gpus("sm90", 1)), ("data",))
    read = []

    def pricing(tile):
        read.append((generation.gpu_target(), jax.sharding.get_abstract_mesh().empty))
        return tile

    with jax.set_mesh(mesh):
        placed = generation.gpu_target()
        launches.priced_trace(pricing, TILE)
    assert placed.generation == "sm90" and read == [(placed, True)]


def test_a_kernel_named_where_launches_read_stored_picks_is_named_as_elsewhere_and_keyed():
    """A launch's kernel named where launches read stored picks (`tuning.reading`: a tuned server's calls)
    is named as outside such a run, its pick's config being part of its name already, and keyed for every
    process (`launch_names.kernel_identity`), and an unportable trace (`options.kernel_context() is None`)
    takes a distinct unstated name so it neither inherits a portable entry nor poisons it, for both plain and
    hooked (`called_name`) launches (19511)."""
    import contextvars
    import types

    from kernel_compile import triton_kernel

    from dew.nn import programs
    from dew.nn.kernels.templates import kept_lowerings, kernel_names

    launch = _HookedKernel()
    bound = launch.bind(TILE, _Hooks(None, ()))
    with launch_names.launching(launch, bound, 1):
        outside = launch_names.named("read_kernel")
    with tuning.reading(), launch_names.launching(launch, bound, 1):
        inside = launch_names.named("read_kernel")
    assert inside == outside and launch_names.kernel_identity(inside) is not None

    opaque = contextvars.ContextVar("opaque_unportable_state", default=None)
    tok = opaque.set(object())
    try:
        with launch_names.launching(launch, bound, 1):
            unportable_first = launch_names.named("unportable_first_kernel")
            unportable_after = launch_names.named("read_kernel")
    finally:
        opaque.reset(tok)
    assert unportable_after != outside and launch_names.kernel_identity(outside) is not None
    assert launch_names.kernel_identity(unportable_after) is None
    with refusals._GUARD:
        assert not kernel_names.launched(unportable_first)
        assert not kernel_names.launched(unportable_after)
    body = jax.make_jaxpr(lambda x: x + 1)(jax.ShapeDtypeStruct((4,), jnp.float32)).jaxpr
    provider = kept_lowerings.PallasLowerings(None, launch_names.kernel_identity)
    for name in (unportable_first, unportable_after):
        assert provider.identity_of(types.SimpleNamespace(name=name, jaxpr=body)) == (
            kept_lowerings.body_identity(types.SimpleNamespace(name=name, jaxpr=body)))
    with launch_names.launching(launch, bound, 1):
        portable_second = launch_names.named("unportable_first_kernel")
    assert portable_second != unportable_first and launch_names.kernel_identity(portable_second) is not None

    hooked_bound = launch.bind(TILE, _Hooks(_scaled_hook, ()))

    def renamed_hooked() -> tuple[str, str]:
        with generation.assumed("sm90"), launch_names.launching(launch, hooked_bound, 1):
            prov = launch_names.named("hooked_unstated_kernel")
            traced = jax.make_jaxpr(triton_kernel(_scaled_hook, TILE, prov))(TILE)
            renamed = launch_names.kernels_renamed(traced.jaxpr)
            (final,) = [eqn.params["name"] for eqn in programs.equations(renamed)
                        if eqn.primitive in programs.NATIVE_KERNELS]
            return prov, final

    with jax.default_matmul_precision("default"):
        prov_p, final_p = renamed_hooked()
    with jax.default_matmul_precision("default"), _cache.ALGEBRA(_cache.Passes(checked=True)):
        prov_checked, final_checked = renamed_hooked()
    assert (prov_checked, final_checked) == (prov_p, final_p)
    with jax.default_matmul_precision("highest"):
        prov_hi, final_hi = renamed_hooked()
    tok = opaque.set(object())
    try:
        prov_u, final_u = renamed_hooked()
    finally:
        opaque.reset(tok)
    assert len({prov_p, prov_hi, prov_u}) == 3 and len({final_p, final_hi, final_u}) == 3
    assert launch_names.kernel_identity(final_p) is not None
    assert launch_names.kernel_identity(final_hi) is not None
    assert launch_names.kernel_identity(final_p) != launch_names.kernel_identity(final_hi)
    assert launch_names.kernel_identity(final_u) is None
    with refusals._GUARD:
        assert not kernel_names.launched(final_u)


def _scaled_hook(tile):
    """A module-level hook, as a template's prologue is."""
    return tile * 2


@dataclasses.dataclass(frozen=True)
class _Grown:
    """A config a checkout grew a field of since a pick of it was stored: `swapped`, with a default."""
    block: int
    swapped: bool = False
    layouts: list = dataclasses.field(default_factory=list)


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


def test_a_moved_nvjitlink_of_the_same_bytes_keys_verdicts_alike_and_one_rewritten_afresh(tmp_path,
                                                                                            monkeypatch):
    """The nvJitLink libraries a Triton launch's verdict is keyed by (`assemblers.nvjitlink_libraries`), each
    by the name it is found by and its contents: the same bytes found in another directory and written at
    another time (a container restarted over a shared cache, its environment reinstalled or moved) key
    alike, so a restart reads every verdict it stored; the library rewritten in place keys afresh (row
    12166)."""
    from dew.nn.kernels.templates import assemblers

    first, moved = tmp_path / "first", tmp_path / "moved"
    for directory in (first, moved):
        directory.mkdir()
        (directory / "libnvJitLink.so.12").write_bytes(b"nvJitLink 12.8")
    os.utime(moved / "libnvJitLink.so.12", ns=(10**18, 10**18))

    def inventory(directory: Path) -> list[str] | None:
        monkeypatch.setenv("LD_LIBRARY_PATH", str(directory))
        return assemblers.nvjitlink_libraries()

    held = inventory(first)
    assert held is not None and any(entry.startswith("libnvJitLink.so.12:") for entry in held), held
    assert inventory(moved) == held
    (moved / "libnvJitLink.so.12").write_bytes(b"nvJitLink 12.9")
    assert inventory(moved) != held

    import importlib
    import importlib.util
    import platform
    import subprocess
    import sys

    import compile_records

    from dew import _builds
    from dew.nn.kernels import verdict_store

    monkeypatch.delenv("XLA_RENDEZVOUS_STALL_FD", raising=False)
    base_env = verdict_store._keyed_environment()
    monkeypatch.setenv("XLA_RENDEZVOUS_STALL_FD", "9")
    assert verdict_store._keyed_environment() == base_env

    rime_ver, rime_digest = _builds.rime_compiler_identity()
    assert rime_ver is not None
    assert rime_ver in _cache.plugin_builds()
    assert rime_ver in compile_records.builds()
    if importlib.util.find_spec("jax._src.lib.rime_xla") is not None:
        rime_xla = importlib.import_module("jax._src.lib.rime_xla")
        pinned = vars(rime_xla)["rime_xla_digest"]()
        expected = None if pinned == "none" else pinned
        assert rime_digest == expected
        if sys.platform == "linux" and platform.machine() == "x86_64":
            assert rime_digest is not None
            assert rime_digest[:16] in _cache.plugin_builds()
            assert rime_digest in compile_records.builds()
            missing = tmp_path / "missing_librime_xla.so"
            env = {k: v for k, v in os.environ.items() if k != "_JAX_RIME_XLA_LOADED_PATH"}
            env["RIME_XLA_LIB_PATH"] = str(missing)
            probe = subprocess.run(
                [sys.executable, "-c",
                 "import sys; from dew._builds import rime_compiler_identity\n"
                 "try:\n"
                 "    rime_compiler_identity()\n"
                 "except RuntimeError:\n"
                 "    sys.exit(42)\n"],
                capture_output=True, text=True, env=env, timeout=60,
            )
            assert probe.returncode == 42, probe.stderr
