"""The in-context memory mixer kind (`dew.nn.memory`), configured as the memory itself."""

from __future__ import annotations

import dataclasses
import functools

from dew.nn.memory import InContextMemory
from dew.nn.mixer_base import MixerBase, MixerContext
from dew.registry import rebuilt


@dataclasses.dataclass(frozen=True)
class InContextMemoryMixer(MixerBase):
    """A layer kind whose mixer is `memory`, an in-context memory (`InContextMemory`) as a record holds
    it: its network, objective, target, gates, chunk and views, every field it computes by. The
    layer's dtype and matmul precision are the decoder's."""

    keeps_cache = True

    memory: InContextMemory

    def mixed_refusal(self, ctx: MixerContext) -> str | None:
        """Why the memory's admission prefills in a forward of its own (ledger 5321): its state is each row's
        own, as the mixed call's rows apart continue it (`dew.nn.kv_cache.AdmittedRows`), but its cached
        paths read and write the cache themselves (`InContextMemory._cached`, `_decoded`,
        `_recurrent_decoded`), not a state handed to each side, and a fresh piece's rounding key is its
        request's (`ROUNDING_KEYS`, which a prefill writes), which the mixed call does not carry."""
        return ("an in-context memory's cached paths read its cache themselves, not a state handed to the "
                "mixed call's rows apart, and a fresh piece's rounding key is its request's, which the mixed "
                "call does not carry")

    reads_forks = True
    """A call's forks, on either path of the memory (`InContextMemory.__call__`): on its shared recurrence
    (`InContextMemory.recurrent`) each document continues the state its parent's tokens leave, through
    the forks' table (`dew.nn.linear.forked_scan`, as lightning's), and the share of W_0 they kept; off it
    each document's chain is unfolded into a row of its own (`InContextMemory._unfolded`)."""

    def fork_sharing_refusal(self, linear: bool) -> str | None:
        """Why packing rows over their shared prefixes costs the layer more than laying them whole
        (`MixerBase.fork_sharing_refusal`), None on its shared recurrence where the model's wrappers keep
        its products `linear`: off it (its configuration's general path, or heads a quantization or an
        adapter's dropout makes nonlinear, wherever its sites reach them, which only the bound model's
        scopes tell) the memory unfolds each document's chain into a row of its own, `D` times its work on
        a packed row of `D` documents, more than the rows laid whole cost it."""
        if self.memory.recurrent and linear:
            return None
        return ("an in-context memory off its shared recurrence (its general path, or under a wrapper whose "
                "products are not linear) computes a call over forks by unfolding each document's chain into "
                "a row of its own: D times its work on a packed row of D documents, more than the rows laid "
                "whole")

    def marks(self) -> tuple[str, ...]:
        """The residuals of every path the memory's configuration can take (`InContextMemory.residuals`):
        the kind cannot see the wrappers a model computes under, which decide whether a linear memory
        runs the recurrence or its general path, so it names both paths' residuals."""
        return self.memory.residuals

    def build(self, ctx: MixerContext):
        if not ctx.causal:
            raise ValueError("memory requires causal=True; its in-context steps read a token's prefix alone")
        return functools.partial(type(self.memory), **{**rebuilt(dict, self.memory), "dtype": ctx.dtype,
                                                       "precision": ctx.precision})
