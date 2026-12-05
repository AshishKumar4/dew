"""Measure this GPU's kernel picks (`dew.nn.kernels.tuning`) for a language
model's training step at its real shapes.

The step is lowered from abstract state (`TrainerAdvanced(lower_for=...)` on this
GPU's generation), so a model this GPU cannot hold still lowers, and each
Pallas launch the step holds is measured here and stored beside the
compilation cache (`dew._cache.kernel_picks_path`), where every later tuning run
(`tune_kernels`) on a GPU of this model and jax reads it. Each stored launch whose derived config
lost is printed last as a gap in the derivation (`tuning.gaps`), a row for its
family's maintainers. FSDP splits the parameters, not the rows a norm
or an expert matmul reads, so one device at a pool's per-device batch holds
the launches each of the pool's devices runs. It prints the step's kernel
report first (`dew.training._lowering.KernelReport`: each dispatch's route
and each kernel's launches, configs and FLOPs). Run it on a GPU it has to
itself (`gpu-run`, never `-n 0.5`, where nothing is measured):

    gpu-run python tools/kernel_picks.py --config Qwen/Qwen3-30B-A3B --batch 2 --seq 4096
    gpu-run python tools/kernel_picks.py --config path/to/checkpoint --batch 2 --seq 2048
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import optax
import tokamax
from benchmark_cases import checkpoint_fields

from dew import _cache
from dew.interop import sources
from dew.nn.backbones import CausalTransformer
from dew.nn.kernels import generation, tuning
from dew.objectives.lm import LMObjective
from dew.training import Trainer, TrainerAdvanced
from dew.training._lowering import Lowered


def model_of(arguments) -> CausalTransformer:
    """The decoder a checkpoint's config.json translates to (`checkpoint_fields`: a local directory's, or a
    Hub repo's at `--revision`), in `--dtype`."""
    fields = checkpoint_fields(sources.SourceReference(arguments.config, arguments.revision))
    return CausalTransformer(**{**fields, "dtype": jnp.dtype(arguments.dtype)})


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure this GPU's kernel picks for a decoder's step.")
    parser.add_argument("--config", required=True,
                        help="a decoder checkpoint's directory or Hub repo; its config.json and, for a "
                             "quantized wrapper, its tensors' headers are read")
    parser.add_argument("--revision", help="the Hub repo's commit")
    parser.add_argument("--batch", type=int, required=True, help="sequences a device holds")
    parser.add_argument("--seq", type=int, required=True)
    parser.add_argument("--dtype", default="bfloat16")
    arguments = parser.parse_args()
    if not _cache.measures_picks():
        raise SystemExit("this process shares its GPU, where no pick is measured: "
                         "run it under gpu-run without -n")
    model = model_of(arguments)
    # Lowered for this GPU's own SKU (`gpu_target()`: a GH200's, not its generation's canonical H100), so
    # its launches are this GPU model's, measured here and stored under its kind; traced on its abstract
    # devices, never run on them.
    trainer = Trainer(LMObjective(model, arguments.seq), optax.adamw(1e-4), key=jax.random.key(0),
                      advanced=TrainerAdvanced(lower_for=generation.gpu_target()))
    state = jax.eval_shape(trainer.initial_state, trainer.objective.initializer, trainer.key)
    batch = {"text": jax.ShapeDtypeStruct((arguments.batch, arguments.seq + 1), jnp.int32)}

    reports = []

    def step() -> jax.stages.Lowered:
        """The first step, which `compile` under `lower_for` lowers and raises, its kernel report kept."""
        try:
            trainer.compile(state, batch)
        except Lowered as lowered:
            reports.append(lowered.kernels)
            return lowered.lowered
        raise AssertionError("a trainer under lower_for raises its lowered step")

    tuned = tuning.tuned(step, measure=True)
    print(json.dumps({"kernels": reports[-1].record()}))
    # The step's distinct launches a run may make, as its last lowering traced them and the pool decided each
    # once (`tuning.tuned`'s reach): the step lowered no third time to count them.
    if tuned.reached is None:
        raise SystemExit("this process's device runs no kernel the tuner times")
    launches = tuned.reached.launches
    path = _cache.kernel_picks_path(jax.devices()[0].device_kind)
    # A store exists once a launch has been measured on this GPU model: a step with no Pallas launch
    # there (the dense 1.1B on an RTX PRO 6000 Blackwell) leaves none, and a cache that keeps no records none.
    stored = [] if path is None or not Path(path).is_file() else list(tuning._read(path)[0].values())
    for ba, timings in stored:
        fastest = timings.prune()
        print(json.dumps({"kernel": type(ba.op).__name__, "key": str(dict(ba.autotuning_cache_key)),
                          "config": str(fastest.fastest_config),
                          "ms": min(data.median_evaluation_time_ms for data in fastest.values()
                                    if isinstance(data, tokamax.BenchmarkData))}))
    # The step's launches beside the store's: a launch none of whose configs ran is in the first count
    # alone, and takes its heuristic config in every run.
    print(json.dumps({"store": str(path), "launches": len(stored), "step_launches": len(launches)}))
    for gap in tuning.gaps(jax.devices()[0].device_kind):
        print(json.dumps({"gap": gap.kernel, "key": gap.key, "derived": str(gap.derived),
                          "picked": str(gap.picked), "derived_ms": gap.derived_ms, "picked_ms": gap.picked_ms,
                          "gain": gap.gain}))


if __name__ == "__main__":
    main()
