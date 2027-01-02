"""A launch's identity (`dew.nn.kernels.tuning`): keyed by what its hooks compute, each traced once while it
lives, and its kernels named by it."""

import dataclasses
import functools
import itertools

import jax
import jax.numpy as jnp
import numpy as np
from reference_error import assert_computes_the_oracle

from dew.nn.kernels import generation, launch_names, tuning


@dataclasses.dataclass(frozen=True)
class _Hooks:
    """A gemm-like launch's hooks: a function, and axes that decide its side operands."""

    epilogue: object
    axes: tuple[int, ...]


TILE = jax.ShapeDtypeStruct((8, 16), jnp.float32)


@dataclasses.dataclass(frozen=True)
class _HookedKernel(tuning.KernelOp):
    """A launch whose op holds a traced function, and whose argument `hooks` holds another, each traced
    at its tile for its key."""

    HOOKS = ("prologue", "hooks")
    name = "hooked"
    config_cls = int
    prologue: object = None

    def _fwd(self, x, hooks, *, config):
        return x

    def _get_heuristics_config(self, ba):
        return 1

    def traced(self, name, value):
        if value is None or isinstance(value, str):
            return value
        if name == "prologue":
            return tuning.program(value, TILE)
        return dataclasses.replace(value, epilogue=self.traced("prologue", value.epilogue))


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
