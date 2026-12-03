"""No token id reaches a model's embedding table without a row of it silently: an id outside the table read
no row, and its gather filled NaN, so a run trained, or a task served, NaN with finite logits beside it. The
ids a run's rows or a request hold are checked where the host holds them, every training batch before it is
placed and every request as it is prepared (`InputSpec.bounded`, the token field declaring the table it
indexes); a run that holds none is never refused, whatever ids its tokenizer could emit."""


import numpy as np
import pytest

from dew.inputs import Field, OutsideTable
from dew.registry import models

ROWS = 200
"""A model's table short of it: ids 200 to 255 have no row."""
SEQ_LEN = 16


def short(**fields):
    return models.build("causal_transformer", vocab_size=ROWS, emb_features=32, num_layers=1, num_heads=2,
                        mlp_features=64, max_seq_len=64, **fields)


def outside(raised: pytest.ExceptionInfo[OutsideTable]) -> tuple[int, int]:
    """The id a refusal names and the rows of the table it names."""
    return raised.value.token, raised.value.rows


def media_rows(ids, images):
    """Token rows `ids` whose slots `images` marks (>= 0) read an image of their own."""
    import jax.numpy as jnp

    from dew.nn.inputs import ModelInputs

    ids, images = jnp.asarray(ids, jnp.int32), jnp.asarray(images, jnp.int32)
    count = ids.shape[0]
    pixels = jnp.linspace(-.5, .5, count * 3 * 8 * 8, dtype=jnp.float32).reshape(count, 1, 3, 8, 8)
    return ModelInputs(ids, {"image_indices": images}, {"pixel_values": pixels})


def _refused_in_a_process(token: int) -> None:
    """A token bound checked in a process of its own, as a data worker's would be."""
    from dew.nn.blocks import TokenTable

    Field("text", (SEQ_LEN + 1,), table=TokenTable(ROWS, frozenset(), media=False)).bounded(
        np.full(SEQ_LEN + 1, token, np.int32))


def test_a_token_refusal_crosses_a_process_as_itself():
    """A token refusal raised in another process reaches the one that waits on it as the refusal it was
    (`OutsideTable`), with the id, the table's rows and the message it named, not as an error that hides it:
    an exception crosses a process as its arguments, which the refusal keeps."""
    import concurrent.futures
    import multiprocessing

    pool = concurrent.futures.ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"))
    with pool, pytest.raises(OutsideTable) as raised:
        pool.submit(_refused_in_a_process, ROWS + 5).result()
    assert outside(raised) == (ROWS + 5, ROWS)
    with pytest.raises(OutsideTable) as here:
        _refused_in_a_process(ROWS + 5)
    assert str(raised.value) == str(here.value)
