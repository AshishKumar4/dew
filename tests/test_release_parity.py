"""Each released decision model answers as its own engine answered the requests recorded of it (row 4485):
a declaration a release, judged by one harness (`release_parity.assert_answers_as_its_engine`, check 1)."""

import json
import shutil
from pathlib import Path

import pytest
from release_parity import ReleaseParity, assert_answers_as_its_engine

from dew.nn.kernels import generation

SLOT = Path(__file__).parent / "fixtures" / "slot_readout" / "tiny"


def slot_release(mode: str, attention: str):
    """The slot release of the tiny reference, its readout `mode` read with `attention`."""

    def written(scratch: Path) -> Path:
        source = scratch / "slot"
        shutil.copytree(SLOT, source)
        (source / "readout.json").write_text(json.dumps({
            "readout": mode, "head_dim": 8, "n_slots": 16,
            "attention": "noncausal" if attention == "block" else "causal"}))
        return source

    return written


JOINT = Path(__file__).parent / "fixtures" / "joint_checkpoint" / "tiny"
JOINT_BACKBONE = Path(__file__).parent / "fixtures" / "hf" / "qwen38-dense-tiny"


def joint_release(scratch: Path) -> Path:
    """The tiny joint release: its backbone's files beside its head's, as the release publishes them."""
    release = scratch / "joint"
    release.mkdir()
    head = (JOINT / "joint_head_config.json", JOINT / "joint_head.safetensors")
    for source in [*JOINT_BACKBONE.iterdir(), *head]:
        (release / source.name).symlink_to(source.resolve())
    return release


RELEASES = [
    *(ReleaseParity(f"slot {attention} {mode}", slot_release(mode, attention), SLOT / "reference.npz",
                    f"{attention}_{mode}", SLOT / "requests.json",
                    {"slot": ("slots",), "q.weight": ("q",), "k.weight": ("k",)} if mode == "head" else {},
                    blocks=attention == "block")
      for mode in ("slot_lm", "head") for attention in ("causal", "block")),
    *(ReleaseParity(f"joint {site}", joint_release, JOINT / "parity.npz", site, JOINT / "requests.json",
                    every_slot=True, kernels={"attention": "xla"})
      for site in ("joint", "joint_head", "joint_images")),
    # Where Dew's Gated DeltaNet runs its port, fla's algorithm, the release is held to the same release on
    # fla's own rule on CUDA (sm80 and up, the port's native floor), over the requests parity.npz's joint
    # site laid out: a GPU tier's case (`gpu`), which a GPU batch selects by its mark.
    pytest.param(ReleaseParity("joint fla", joint_release, JOINT / "parity_fla.npz", "joint",
                               JOINT / "requests.json", every_slot=True,
                               kernels={"attention": "xla", "gated_delta_rule": "fla"},
                               inputs=JOINT / "parity.npz", cuda=(8, 0)),
                 marks=pytest.mark.gpu(reason="fla's rule natively on CUDA, sm80 and up"), id="joint fla"),
]
"""Every release declared, at every site its engine's recording holds."""


@pytest.mark.parametrize("parity", RELEASES, ids=lambda parity: parity.name)
def test_each_release_answers_as_its_own_engine(parity, tmp_path):
    """A release loaded through Dew's public loader lays the recorded requests out as its engine did,
    exactly, and answers them, and the gradients the engine took, as it did (check 1)."""
    if parity.cuda is not None and not generation.cuda_at_least(*parity.cuda):
        pytest.skip(f"its kernels run natively on CUDA from sm{parity.cuda[0]}{parity.cuda[1]}")
    with generation.chosen(**parity.kernels):
        assert_answers_as_its_engine(parity, tmp_path)
