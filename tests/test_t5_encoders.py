"""The vendored T5 encoder tower against transformers' own.

The claim is parity: the same weights and the same token ids through the
reference T5EncoderModel and through dew are on par from float64 (check 1).
tools/t5_reference.py writes the tiny checkpoints and records transformers'
encoders on them over check 1's seeds (`seeds`), so the comparison runs in CI
without torch or a download; t5-small, live, runs where the network does.
The two rearrangements against the reference: the query carries
sqrt(head_dim) to cancel the kernel's 1/sqrt(head_dim), and the gate is
`jax.nn.gelu(approximate=True)`, transformers' tanh `gelu_new`, not the erf
one.
"""


import numpy as np


def reference(directory):
    return np.load(directory / "reference.npz")


def t5_draw(seed: int, vocabulary: int) -> dict[str, np.ndarray]:
    """A recording's draw at `seed` (tools/t5_reference.py), which its test draws again: two rows of 24
    token ids, each a drawn length of ids ended by the end token and padded after it."""
    rng = np.random.default_rng(seed)
    lengths = rng.integers(1, 25, 2)
    ids = np.zeros((2, 24), np.int32)
    for row, length in enumerate(lengths):
        ids[row, :length - 1] = rng.integers(3, vocabulary, length - 1)
        ids[row, length - 1] = 1
    return {"input_ids": ids, "attention_mask": (np.arange(24) < lengths[:, None]).astype(np.int32)}


"""t5-small's live site's declared draws (`seeds_for`, on its own reference)."""
