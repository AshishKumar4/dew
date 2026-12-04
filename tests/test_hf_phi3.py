"""Phi-3's fused GQA and LongRoPE against transformers 5.17.0."""

from pathlib import Path

import numpy as np
from model_support import attending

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
