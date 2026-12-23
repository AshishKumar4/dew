"""Phi-3's fused GQA and LongRoPE against transformers 5.17.0."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
from model_support import attending
from reference_error import assert_rows_near

from dew.interop import Pretrained

ROOT = Path(__file__).parent / 'fixtures' / 'hf'
DIRECTORY = ROOT / 'phi3-tiny'


@attending("reference")
def test_phi3_dense_server_and_generate_share_the_per_row_crossing_rebuild():
    from dew.inference import TextGeneration
    from dew.inference.serving import Server
    from dew.sampling import Sampling

    loaded = Pretrained.load(DIRECTORY, dtype='float32', max_seq_len=64)
    task = TextGeneration(loaded.model, loaded.variables,
                          sampling=Sampling(temperature=0, eos_token_ids=None))
    ids = np.load(DIRECTORY / 'input_ids.npy').astype(np.int32)
    # Two prompts that cross LongRoPE's switch (at 8) as they decode, and one past it as it is admitted.
    prompts = (ids[0, :4], ids[1, :2], ids[0, :10])
    server = Server.from_task(task, slots=2, capacity=64, admission=2)
    # The model's own refusal, its LongRoPE crossing's, not one of the placement's or another reader's.
    assert loaded.model.cache_rebuild_position is not None
    assert server.mixed_refusal == loaded.model.mixed_admission_refusal()
    tickets = [server.submit(prompt, 8, key=index) for index, prompt in enumerate(prompts)]
    server.run()
    for index, (ticket, prompt) in enumerate(zip(tickets, prompts, strict=True)):
        served = ticket.result().host()
        alone = task(prompt[None], 8, key=index).host()
        np.testing.assert_array_equal(served.tokens, alone.tokens)
        np.testing.assert_array_equal(served.lengths, alone.lengths)


@attending("reference")
@pytest.mark.parametrize("switch, length", [(8, 70), (70, 60)],
                         ids=["a prompt past 64 tokens", "a switch past 64 tokens"])
def test_phi3_dense_server_rebuilds_a_row_from_every_token_it_holds(switch, length):
    """A dense server of 128 slots a row whose model switches its LongRoPE factors at `switch` tokens: a
    prompt longer than the narrowest admission is seated, and a row that crosses the switch as it draws
    rebuilds its cache from every token before it, each request drawing what it draws alone. A free slot kept
    a history as wide as a short prompt's admission: a longer one failed there, and a crossing past it read
    the first of the row's tokens alone."""
    from dew.inference import TextGeneration
    from dew.inference.serving import Server
    from dew.sampling import Sampling

    loaded = Pretrained.load(DIRECTORY, dtype='float32', max_seq_len=128)
    model = loaded.model.clone(rope_scaling=dataclasses.replace(
        loaded.model.rope_scaling, original_max_position_embeddings=switch))
    assert model.cache_rebuild_position == switch
    task = TextGeneration(model, loaded.variables, sampling=Sampling(temperature=0, eos_token_ids=None))
    prompts = [(3 + 7 * np.arange(tokens) + shift) % 64 for shift, tokens in ((0, length), (5, 4))]
    server = Server.from_task(task, slots=2, capacity=128, admission=2)
    tickets = [server.submit(prompt.astype(np.int32), 16, key=index) for index, prompt in enumerate(prompts)]
    server.run()
    for index, (ticket, prompt) in enumerate(zip(tickets, prompts, strict=True)):
        served, alone = ticket.result().host(), task(prompt[None].astype(np.int32), 16, key=index).host()
        np.testing.assert_array_equal(served.tokens, alone.tokens)
        np.testing.assert_array_equal(served.lengths, alone.lengths)
        # So small a model may draw one token whatever it read: what it says of each tells.
        assert_rows_near(served.raw_log_probs, alone.raw_log_probs, f"request {index}, a switch at {switch}",
                         scaled=1e-4)
