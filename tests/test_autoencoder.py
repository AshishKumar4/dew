"""The AutoEncoder contract, over a tiny randomly initialized AutoencoderKL.

Nothing here asserts reconstruction quality: what matters is the contract the
samplers and input config depend on (the advertised latent geometry, video
flattening, and the latent normalization seam). The last tests hold that
contract to Diffusers' own VAE, posterior and SD3 pipeline normalization over drawn clips, Diffusers run
in the test.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

_PINNED_LOCATION = """
import json, sys
from dew.interop.autoencoders.vae import located_vae
directory, config, weights = located_vae(sys.argv[1], sys.argv[2])
print(json.dumps({"directory": str(directory), "weights": weights}))
"""


def test_a_pinned_vae_loads_its_own_revisions_weights_not_the_flax_branchs(tmp_path):
    """A standalone VAE loaded at a pinned commit whose weights are torch's alone takes them, from that
    commit, though the repo's `flax` branch holds a flax VAE beside it; the `flax` layout name still finds
    the flax branch's. A repo that keeps its torch weights in shards is read by their index."""
    from interop_support import hub_cache

    from dew.interop.autoencoders.vae import FLAX_WEIGHTS, TORCH_WEIGHTS

    config = json.dumps({"_class_name": "AutoencoderKL", "latent_channels": 4})
    pinned, flax = tmp_path / "pinned", tmp_path / "flax" / "vae"
    pinned.mkdir()
    flax.mkdir(parents=True)
    for directory, weights in ((pinned, TORCH_WEIGHTS), (flax, FLAX_WEIGHTS)):
        (directory / "config.json").write_text(config)
        (directory / weights).write_bytes(b"weights")
    sharded = tmp_path / "sharded"
    sharded.mkdir()
    (sharded / "config.json").write_text(config)
    shards = [TORCH_WEIGHTS.replace(".safetensors", f"-0000{part}-of-00002.safetensors") for part in (1, 2)]
    for shard in shards:
        (sharded / shard).write_bytes(b"weights")
    (sharded / f"{TORCH_WEIGHTS}.index.json").write_text(json.dumps(
        {"weight_map": {"encoder.weight": shards[0], "decoder.weight": shards[1]}}))
    commit = hub_cache(tmp_path / "hub", "dew/tiny-vae", pinned, "1" * 40)
    split = hub_cache(tmp_path / "hub", "dew/split-vae", sharded, "3" * 40)
    hub_cache(tmp_path / "hub", "dew/tiny-vae", flax.parent, "2" * 40, branch="flax")
    env = {**os.environ, "HF_HUB_CACHE": str(tmp_path / "hub"), "HF_HUB_OFFLINE": "1",
           "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}

    def located(revision: str, repo: str = "tiny-vae") -> dict:
        done = subprocess.run([sys.executable, "-c", _PINNED_LOCATION, f"dew/{repo}", revision], env=env,
                              check=False, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[-3000:]
        return json.loads(done.stdout.strip().splitlines()[-1])

    snapshots = tmp_path / "hub" / "models--dew--tiny-vae" / "snapshots"
    assert located(commit) == {"directory": str(snapshots / commit), "weights": TORCH_WEIGHTS}
    assert located("flax") == {"directory": str(snapshots / ("2" * 40) / "vae"), "weights": FLAX_WEIGHTS}
    found = tmp_path / "hub" / "models--dew--split-vae" / "snapshots" / split
    assert located("main", "split-vae") == {"directory": str(found), "weights": TORCH_WEIGHTS}
