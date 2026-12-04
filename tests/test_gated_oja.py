"""Oja's rule with a gate a value dimension (`gated_oja.chunk_gated_oja_rule`, fla's gated_oja_rule)
on the derived chunk forms of its transposed memory, read along its values: its output, final memory and
gradients on par with the rule a token at a time from float64 (check 1)."""


import functools

import jax
import numpy as np
from test_recurrence_chunk import DOCUMENTS as FORKED_DOCUMENTS, GIVEN, hosted, sigmoid, unit

from dew.nn.kernels.gated_oja import chunk_gated_oja_rule
from dew.nn.kernels.recurrence_chunk import Chunk

ROWS, LENGTH, KEY_HEADS, VALUE_HEADS, KEY_WIDTH, VALUE_WIDTH = 2, 70, 1, 2, 16, 8
"""The values narrower than the keys: the transposed memory's read along its values is the keys' width."""


CHUNK = 16


DOCUMENTS = ((0, 23, 40), (9, 48))
"""Each row's packed documents' first tokens: the first row's memory zeroed at token 0, the second's entering
its first document, 48 a chunk's first token."""


SEEDS = {False: 16, True: 32}
"""Each site's declared seeds (one sequence, packed), sized by `seeds_for` on armada."""


CHUNKED = functools.partial(chunk_gated_oja_rule, chunk_size=CHUNK)
"""The chunked rule at the test's chunk."""


def draw(seed: int):
    """The rule's fp32 operands from `seed` (`hosted`), as fla's test draws them, and a cotangent of its
    output and final memory: fresh queries and keys, values of unit length, a head's write gate a sigmoid's, a
    log decay a value dimension a log sigmoid's, a memory entering."""
    normal = np.random.default_rng([seed, 1]).standard_normal
    query, key = (normal((ROWS, LENGTH, KEY_HEADS, KEY_WIDTH)) for _ in range(2))
    value = unit(normal((ROWS, LENGTH, VALUE_HEADS, VALUE_WIDTH)))
    gv = -np.logaddexp(0.0, -normal((ROWS, LENGTH, VALUE_HEADS, VALUE_WIDTH)))
    beta = sigmoid(normal((ROWS, LENGTH, VALUE_HEADS)))
    state = 0.3 * normal((ROWS, VALUE_HEADS, KEY_WIDTH, VALUE_WIDTH))
    cotangent = (normal((ROWS, LENGTH, VALUE_HEADS, VALUE_WIDTH)),
                 normal((ROWS, VALUE_HEADS, KEY_WIDTH, VALUE_WIDTH)))
    return *(hosted(t) for t in (query, key, value, gv, beta, state)), jax.tree.map(hosted, cotangent)


def forked_draw(seed: int):
    """`draw`'s operands a forked call's (`assert_forked_on_par`): a table of `GIVEN` memories a row and an
    entry write a document of two terms (`Chunk.entry_key`), the keys' heads and widths the values' own."""
    query, key, value, gv, beta, _, cotangent = draw(seed)
    normal = np.random.default_rng([seed, 2]).standard_normal
    documents = len(FORKED_DOCUMENTS[0])
    given = 0.3 * normal((ROWS, GIVEN, VALUE_HEADS, KEY_WIDTH, VALUE_WIDTH))
    operands = Chunk(query, key, value, log_decay=gv, beta=beta, state=hosted(given),
                     entry_key=hosted(0.3 * normal((ROWS, documents, 2, KEY_HEADS, KEY_WIDTH))),
                     entry_value=hosted(0.3 * normal((ROWS, documents, 2, VALUE_HEADS, VALUE_WIDTH))),
                     entry_weight=hosted(np.random.default_rng([seed, 3]).uniform(0, 1, (ROWS, documents,
                                                                                         VALUE_HEADS))))
    return operands, cotangent
