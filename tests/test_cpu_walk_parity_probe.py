"""Compare the actual sampler's output bits with and without the CPU fusion cap."""

import os
import subprocess
import sys
from time import perf_counter

import numpy as np

CAP_OFF = "--xla_backend_extra_options=xla_cpu_max_fusion_operands=0"


def test_output_bits(tmp_path):
    env = dict(os.environ, DEW_TEST_NO_CACHE="1", JAX_ENABLE_COMPILATION_CACHE="false", JAX_PLATFORMS="cpu")
    env.pop("DEW_XLA_CACHE_URL", None)
    for variant, extra in (("default", ""), ("uncapped", CAP_OFF)):
        child_env = dict(env, XLA_FLAGS=f"{env.get('XLA_FLAGS', '')} {extra}".strip())
        subprocess.run([sys.executable, __file__, str(tmp_path / f"{variant}.npy")], env=child_env, check=True)
    default = np.load(tmp_path / "default.npy")
    uncapped = np.load(tmp_path / "uncapped.npy")
    assert default.shape == uncapped.shape and default.dtype == uncapped.dtype == np.float32
    assert np.isfinite(default).all() and np.isfinite(uncapped).all()
    bits_changed = default.view(np.uint32) != uncapped.view(np.uint32)
    print(f"WALK_PARITY changed_bits={np.count_nonzero(bits_changed)}/{default.size} "
          f"gradient_changes={np.count_nonzero(bits_changed[:, -1])} max_abs={np.max(abs(default - uncapped))}")


def measure(path):
    import dew  # Apply its XLA policy before JAX opens the CPU backend.
    import jax
    from test_samplers import SCHEDULER_SEEDS, diffusers_walked, recording, scheduler_draw

    jax.config.update("jax_enable_x64", True)
    name = "dpm_singlestep.pp_2"
    stored = recording(SCHEDULER_SEEDS / "dpm_singlestep.npz")
    walked = diffusers_walked(name, stored[f"{name}.grid"])
    rows = []
    start = perf_counter()
    for seed in range(32):
        result = walked(scheduler_draw(seed, stored[f"{name}.scale"]))
        rows.append(np.stack([np.asarray(result[key]) for key in sorted(result)]))
        if seed == 0:
            print(f"WALK_PARITY first_draw_s={perf_counter() - start:.3f}", flush=True)
    np.save(path, np.stack(rows))


if __name__ == "__main__":
    measure(sys.argv[1])
