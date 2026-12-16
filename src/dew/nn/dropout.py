"""Dropout whose mask is the same draw in every precision.

`jax.random.bernoulli` draws its uniform at its probability's dtype, so a Python keep probability is a
float32 uniform in a float32 run and a float64 uniform, from other random bits, under
`jax.enable_x64`: a float64 run of a model would drop other units than the float32 run it widens, and
score another forward. Dew's dropout draws its mask at float32 in every mode (`kept`), as its
objectives draw their condition dropout (`dew.objectives.diffusion`).

The dropout a running adapted model's branches draw (`adapter_dropout`) is held here too, so a model's own
modules read it (a looped decoder keeping its scan where masks are drawn) without importing the adapters, and
so is how many keys a module's call drew (`draws`), which a run applying its layers apart draws lazily by
(`drawn_keys`)."""

import contextlib
import contextvars
from collections.abc import Iterator

import flax.linen as nn
import jax
import jax.numpy as jnp
from jax import lax

from dew import _cache
from dew._records import scoped

_ADAPTER: contextvars.ContextVar[float] = _cache.outside_pricing(
    contextvars.ContextVar("dew_adapter_dropout", default=0.0))
"""The running adapted model's branches' dropout (`adapter_dropout`), set on every adapted call: held in the
trace's key, which a loop's form reads (`looping._Passes.form`), and read by no kernel's price
(`_cache.outside_pricing`), so an adapted model's kernels price and lower as the plain model's do."""


def adapter_dropout() -> float:
    """The dropout the running adapted model's branches draw on their targets' inputs in a training forward
    (`dew.lora.LoRA.dropout`), read by a module of it at any depth; none outside an adapted model's call."""
    return _ADAPTER.get()


def adapter_dropping(rate: float) -> contextlib.AbstractContextManager[None]:
    """`rate` as the running adapted model's branches' dropout (`adapter_dropout`), entered by its `apply`
    and `init` around the call, which any module of the model reads at any depth (a decoder inside an
    adapted wrapper among them)."""
    return scoped(_ADAPTER, rate)


def draws(module: nn.Module) -> int:
    """How many keys `module` and every module below it have drawn from the call's streams but `params`
    (an initialization's, which draws parameters) so far (`make_rng`): Flax counts each scope's draws by
    stream in a tree beside its children's, which a lifted transform shares with the scopes it lifts
    (`flax.core.lift.pack`), so a pass that draws adds to it."""
    def counted(counters) -> int:
        return sum(counted(held) if isinstance(held, dict) else 0 if stream == 'params' else held
                   for stream, held in counters.items())
    return 0 if module.scope is None else counted(module.scope.rng_counters)


class Drawn:
    """Whether the layers a run applies apart drew from the keys it split for them (`drawn_keys`): each
    application through it (`applied`) notes, as it traces, whether its call drew from any stream but
    `params`."""

    def __init__(self):
        self.drew = False

    def applied(self, module: nn.Module, variables, *args, **kwargs):
        """`module.apply(variables, *args, **kwargs)`, noting whether its call drew (`draws`)."""
        def call(bound: nn.Module, *args, **kwargs):
            out = bound(*args, **kwargs)
            self.drew = self.drew or draws(bound) > 0
            return out

        return module.apply(variables, *args, method=call, **kwargs)


@contextlib.contextmanager
def drawn_keys(module: nn.Module, count: int) -> Iterator[tuple[jax.Array | None, Drawn]]:
    """`count` keys of `module`'s dropout stream, split from one draw of it (None where the call has none),
    beside the `Drawn` its layers apply through; where they drew from none of them, the stream's draw is
    returned as the block closes (its `make_rng` undone), so a run whose layers draw nothing (a dropout of
    0, a call that drops nothing) leaves the stream's count as it found it, which a loop reads to tell a
    pass drawing nothing (`looping._Passes.opened`): its window then runs its passes as one program."""
    drawn = Drawn()
    if not module.has_rng("dropout"):
        yield None, drawn
        return
    keys = jax.random.split(module.make_rng("dropout"), count)
    yield keys, drawn
    if not drawn.drew:
        module.scope.rng_counters["dropout"] -= 1


def kept(rng: jax.Array, keep: float, shape) -> jax.Array:
    """Which units a dropout keeping `keep` of them keeps, drawn from `rng`: a float32 uniform below a
    float32 `keep`, the mask a float32 run draws, in every mode."""
    return jax.random.bernoulli(rng, jnp.float32(keep), shape)


class Dropout(nn.Dropout):
    """`flax.linen.Dropout`, its mask drawn by `kept`: a float32 run's mask is flax's own, bit for bit,
    and a float64 run drops exactly the same units."""

    @nn.compact
    def __call__(self, inputs, deterministic: bool | None = None, rng: jax.Array | None = None):
        deterministic = nn.merge_param('deterministic', self.deterministic, deterministic)
        if self.rate == 0.0 or deterministic:
            return inputs
        # A rate of one drops everything, without dividing by a keep of zero, as flax does.
        if self.rate == 1.0:
            return jnp.zeros_like(inputs)
        keep = 1.0 - self.rate
        if rng is None:
            rng = self.make_rng(self.rng_collection)
        shape = list(inputs.shape)
        for dim in self.broadcast_dims:
            shape[dim] = 1
        mask = jnp.broadcast_to(kept(rng, keep, shape), inputs.shape)
        return lax.select(mask, inputs / keep, jnp.zeros_like(inputs))
