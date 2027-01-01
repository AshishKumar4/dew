"""dew.nn.kernels.tuning's picks in Dew's own JSON: every launch a step traces, its op, its arguments and
its timings, written and read back equal."""

import dataclasses
import functools
import gc
import itertools
import json
import weakref

import jax
import jax.numpy as jnp
import numpy as np
from reference_error import assert_computes_the_oracle

from dew.nn.kernels import generation, launch_names, pick_store, refusals, tuning
from dew.telemetry import compiles


def stored(launches: list) -> list:
    """`launches` written as JSON as the picks store writes each (`pick_store._launch_json`), and read
    back."""
    return [pick_store._launch(json.loads(json.dumps(pick_store._launch_json(ba)))) for ba in launches]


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

    def _fwd(self, x, hooks, *, config):
        return x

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
    assert isinstance(first.op, _HookedKernel)
    assert isinstance(first.op.prologue, str) and first.op.prologue.startswith("traced:v2:")
    [again] = stored([first])
    assert (again.op, again.autotuning_cache_key) == key(first)
    # Warm-store coexistence: a pre-existing legacy `traced:` entry stays intact while `traced:v2:` loads.
    legacy = json.loads(json.dumps(pick_store._entry(pick_store._described(first), tuning.Timings())))
    legacy["op"]["fields"]["prologue"] = "traced:0000000000000000"
    current = pick_store._entry(pick_store._described(first), tuning.Timings())
    raw = json.dumps({"device_kind": "test", "data": [legacy, current]}).encode()
    ours, foreign = pick_store._partitioned("test.json", raw)
    assert not foreign and len(ours) == 2 and pick_store._stored_key(first) in ours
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


def _scaled_hook(tile):
    """A module-level hook, as a template's prologue is."""
    return tile * 2
