"""What a request asks of a server beside its tokens, checked as it is submitted and before anything of it is
placed: its count of a looped model's passes, and its cross-attention's context."""

from __future__ import annotations

import flax.linen as nn
import numpy as np
from jax.typing import ArrayLike, DTypeLike

from dew.nn.cross_attention import CrossBlocks
from dew.nn.inputs import CONTEXT, CONTEXT_LENGTHS, CrossContext
from dew.nn.protocols import Looped
from dew.sampling.strategies import Speculative
from dew.sampling.text import passes_floor


def own_passes(passes: int | None, model: nn.Module, plan: Speculative | None) -> int | None:
    """A request's count of a looped `model`'s passes (`submit`'s `loop_passes`), None where it runs every
    pass, the loop's own count among them, which every model and cache runs; refused for a model that loops
    none of its layers, a count outside one to the loop's, and a fewer one its decode runs none of
    (`dew.sampling.text.passes_floor`); over a pool of pages too, whose slots of a row's tokens keep its last
    pass's entries where the loop's passes share a cache (`kv_retention.kept_rows`, row 17480)."""
    if passes is None:
        return None
    loop = model.loop if isinstance(model, Looped) else None
    if loop is None:
        raise ValueError(f"loop_passes={passes} runs no count of passes here: the model loops none of "
                         "its layers")
    if type(passes) is not int or not 1 <= passes <= loop.steps:
        raise ValueError(f"loop_passes runs from 1 to the loop's {loop.steps} passes, got {passes!r}")
    if passes == loop.steps:
        return None
    floor, refusal = passes_floor(model, plan)
    if passes < floor:
        raise ValueError(f"loop_passes={passes} runs no count of passes here: {refusal}")
    return passes


def request_context(embeddings: ArrayLike, lengths: ArrayLike | None, cross: CrossBlocks, features: int,
                    dtype: DTypeLike) -> np.ndarray:
    """A request's context as its real tokens on the host, `[length, features]`, in the `dtype` the model
    reads a context in (`CrossAttending.context_dtype`), refused where it is not one row of the model's width,
    counts tokens it does not hold, or holds more than the cross-attention layers cache
    (`CrossBlocks.context_length`)."""
    # Checked where it is, on the host: admission places the batch (`_admit`), never the request.
    given, counts, _ = CrossContext.checked({CONTEXT: embeddings, **(
        {} if lengths is None else {CONTEXT_LENGTHS: lengths})}, np)
    tokens = np.asarray(given, dtype)
    # The count as given, before the cache's int32 holds it, where a wider one would wrap.
    counted = np.asarray(counts)
    if tokens.shape[0] != 1 or tokens.shape[-1] != features:
        raise ValueError(f"a request's context is one row of {features}-wide tokens, got {tokens.shape}")
    length = int(counted.reshape(-1)[0])
    if not 0 <= length <= tokens.shape[1]:
        raise ValueError(f"a request's context counts {length} real tokens of its {tokens.shape[1]}")
    if length > cross.context_length:
        raise ValueError(f"the cross-attention layers keep at most {cross.context_length} context "
                         f"tokens a row, got {length}")
    return tokens[0, :length]
