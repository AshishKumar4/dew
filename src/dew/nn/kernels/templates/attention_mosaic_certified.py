"""The Mosaic mainloop's certify forms (`certified`, `backward_certified`): the forward's and the backward's
launches at the tiles their call derives, giving the states and rows a certificate reads beside their results.
Off in production; tests/attention_witness.py holds each to its enclosure."""

import dataclasses

import jax

from dew.nn.kernels import generation
from dew.nn.kernels.templates import report
from dew.nn.kernels.templates.attention import (
    NATURAL,
    BackwardRows,
    Gradients,
    Hooks,
    Kept,
    KeySpans,
    Split,
    gradients,
    key_prologue_taken,
    prologued,
    prologues_taken,
)
from dew.nn.kernels.templates.attention_mosaic import _backward_call, _forward_call
from dew.nn.kernels.templates.attention_mosaic_forward import certified_walk
from dew.nn.kernels.templates.attention_mosaic_program import BackwardTiles, bundle_of
from dew.nn.kernels.templates.hooks import NO_HOOK


def certified(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks | None = None,
              *, scale: float | None = None, natural: bool = NATURAL, interpret: bool = False):
    """The forward's certify form at the tiles its call derives (`MosaicForward.derived`), its walk the plain
    one (no P·V a step late): those tiles, and `certified_walk`'s output and its state after each of their key
    tiles. Off in production; tests/attention_witness.py holds each state to one step's enclosure of the one
    before. A call no config holds raises the reason the forward declines it (`MosaicForward.declined`: an
    unqualified family's, or the device's block and registers). Its query and key as `forward` takes them,
    under their prologues where the launch does not take them (`key_prologue_taken`, `_forward_call`)."""
    key, hooks = key_prologue_taken(key, Hooks() if hooks is None else hooks)
    op, args = _forward_call(query, key, value, spans, hooks, scale=scale, natural=natural)
    ba = op.bind(*args, residuals=Kept.NONE, interpret=interpret)
    target = generation.gpu_target()
    config = op.derived(ba, target)
    if config is None:
        raise ValueError(f"the Mosaic forward declines the call: {op.declined(ba, target)}")
    family = bundle_of(config, query.dtype, target=target)
    if family.places_on_role:
        # Its walk a register family's (each key tile's state stored, `certified_walk`); one whose products a
        # role issues keeps its sums in that role's memory between the products it is given.
        raise ValueError(f"the Mosaic forward's certify form stores each key tile's state from registers; "
                         f"the call derives {family.name}, whose sums its issuer keeps in tensor memory")
    arguments = ba.arguments
    registered = op.registered(arguments["query"], arguments["value"], arguments["score_params"], Kept.NONE,
                               drop=arguments.get("drop"), start=arguments.get("start"))
    if hooks.query.fn is not None and op.query_mod is None:
        # A query prologue the launch does not take where it loads the query (`_forward_call`), taken here.
        query = prologued(query, hooks.query.fn, hooks.query.sides)
        hooks = dataclasses.replace(hooks, query=NO_HOOK)
    return config, certified_walk(query, key, value, spans, hooks, scale=op.scale, natural=op.natural,
                                  tiles=config, interpret=interpret, registered=registered,
                                  tmem_columns=target.tmem_columns)



def backward_certified(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans,
                       hooks: Hooks | None, dout: jax.Array, *,
                       residuals: tuple[jax.Array, jax.Array, jax.Array, Split], scale: float | None = None,
                       natural: bool = NATURAL, accurate: bool = True, interpret: bool = False
                       ) -> tuple[Gradients, BackwardRows, BackwardTiles]:
    """The backward's certify form in the form `accurate` names, `backward`'s launches at the tiles its call
    derives (`MosaicBackward.derived`): their gradients, the rows of D they took (`BackwardRows`), a fused
    launch's its forward's own (its denominator, D as `split_delta` took it, nothing lost), two launches'
    the dQ launch's (its own denominator and D refined, `gradient.dq_finish`), and those tiles, which say
    whether one launch ran or two (`BackwardTiles.fused`). Off in production;
    tests/attention_witness.py holds each gradient to its enclosure from them. A call no config holds raises
    the reason the backward declines it (`MosaicBackward.declined`)."""
    query, key, hooks = prologues_taken(query, key, hooks)
    op, args = _backward_call(query, key, value, spans, hooks, dout, residuals, scale=scale, natural=natural,
                              accurate=accurate, certify=True)
    ba = op.bind(*args, interpret=interpret)
    target = generation.gpu_target()
    config = op.derived(ba, target)
    if config is None:
        raise ValueError(f"the Mosaic backward declines the call: {op.declined(ba, target)}")
    kwargs = {name: value for name, value in ba.kwargs.items() if name != "return_residuals"}
    # Its kernels named and refused as its own launch's (`report.launching`), as a call's are.
    with report.launching(op, ba, config):
        def finish(launch, *args, **params) -> tuple[Gradients, BackwardRows]:
            return gradients(launch, *args, rounded=op.rounded, certify=True, **params)
        found, rows = op._gradient_call(finish, *ba.args, config=config, certify=True, **kwargs)
        return found, rows, config
