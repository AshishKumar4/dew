"""Phi-3's fused GQA and LongRoPE against transformers 5.17.0."""

import json
from pathlib import Path

import numpy as np
import pytest
from model_support import attending

from dew.interop import Pretrained
from dew.interop.sources import load_shards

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
def test_a_fused_projection_and_its_part_stored_apart_must_agree(tmp_path):
    """Phi-3 fuses gate and up as gate_up_proj, so a checkpoint that also
    stores the gate under its own name holds that part twice. An equal copy
    loads as the fused tensor alone does; an unequal one is refused rather
    than one of the two silently winning."""
    from dew.interop.safetensors_io import save_hf_layout

    tensors = load_shards(DIRECTORY)
    config = json.loads((DIRECTORY / 'config.json').read_text())
    fused = tensors['model.layers.0.mlp.gate_up_proj.weight']
    gate = fused[: fused.shape[0] // 2]
    ids = np.load(DIRECTORY / 'input_ids.npy')
    alone = Pretrained.load(DIRECTORY, dtype='float32')

    part = 'model.layers.0.mlp.gate_proj.weight'
    save_hf_layout({**tensors, part: gate.copy()}, config, tmp_path / 'equal')
    twice = Pretrained.load(tmp_path / 'equal', dtype='float32')
    np.testing.assert_array_equal(twice.model.apply(twice.variables, ids),
                                  alone.model.apply(alone.variables, ids))

    save_hf_layout({**tensors, part: gate + 1}, config, tmp_path / 'unequal')
    with pytest.raises(ValueError):
        Pretrained.load(tmp_path / 'unequal', dtype='float32')
