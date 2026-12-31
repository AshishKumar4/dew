#!/usr/bin/env python3
"""One diffusion reference run, flaxdiff's or Dew's, on fixed images and
fixed noise.

Both sides train the same DiT (the SimpleDiT both packages define, whose
parameter trees are the same leaf for leaf) on the EDM convention: log-normal
sigmas at P_mean -0.4 / P_std 1, Karras preconditioning, the EDM lambda
weight, the l2 loss. What would differ between two runs of the same model
is the randomness, so none is drawn inside either step: each step's noise
level draw `t` (the standard normal both EDM schedulers map through
sigma = exp(P_mean + P_std t)) and its Gaussian noise come from
`np.random.default_rng([seed, step])` and ride in the batch. Each side's
loss is its own objective's `loss` with the two draws read from the batch
instead of the step key; everything between them is the package's code.

The shared initial weights are flaxdiff's init at key 0, written by the
flaxdiff run as an npz (`--init`) and read by Dew's as its `pretrained` tree.
Each side's own trainer builds the step: flaxdiff's
`GeneralDiffusionTrainer._define_train_step` over its data/fsdp mesh, Dew's
`Trainer.compile` over `MeshSpec`. The optimizer is optax AdamW on the cosine
schedule with global-norm clipping on both. Dew's gradient norm is its
trainer's commit telemetry (`Committed.norm`); flaxdiff's, which reports
none, a transformation chained in front of its solver keeps (`recorded_norm`).
The EMA runs on both, as both trainers keep one.

    python tools/reference_runs/diffusion.py --framework flaxdiff \\
        --flaxdiff-path <dir holding flaxdiff/> --data flowers.npz --init init.npz \\
        --dtype bfloat16 --batch 64 --work work.json --out flaxdiff-bf16.json
    python tools/reference_runs/diffusion.py --framework dew --data flowers.npz \\
        --init init.npz --dtype bfloat16 --batch 64 --work work.json --out dew-bf16.json
"""

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from common import (
    TracedWindow,
    WorkloadWork,
    attach_xplane_profile,
    device_memory,
    host,
    mfu,
    peak_flops,
    sha256,
    source_version,
    stated_peak_gib,
    steps_for,
    throughput,
    window_rows,
    write_record,
)
from flax.traverse_util import flatten_dict, unflatten_dict
from reference_source import dew_revision

COHORT = "flaxdiff-trainer"
"""The reference releases this tool runs against (tools/reference_releases.py), and the environment
tools/check_tool_types.py checks it in."""

# The DiT both packages define, at 64x64 pixels: 256 patches of 4x4.
MODEL = {"output_channels": 3, "patch_size": 4, "emb_features": 384, "num_layers": 8,
         "num_heads": 6, "mlp_ratio": 4, "norm_epsilon": 1e-5, "force_fp32_for_softmax": True}


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--framework", choices=("flaxdiff", "dew"), required=True)
    parser.add_argument("--flaxdiff-path", default=None)
    parser.add_argument("--data", required=True)
    parser.add_argument("--init", required=True, help="the shared initial weights (npz)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--work", required=True, help="write native work on Dew; read it on flaxdiff")
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), required=True)
    parser.add_argument("--attention", default=None,
                        help="attention kernel; unset is cudnn at bf16 and xla at fp32")
    parser.add_argument("--mesh", choices=("data", "fsdp"), default="data")
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr-peak", type=float, default=2e-4)
    parser.add_argument("--lr-init", type=float, default=2e-5)
    parser.add_argument("--lr-end", type=float, default=2e-5)
    parser.add_argument("--warmup", type=int, default=16)
    parser.add_argument("--b1", type=float, default=0.9)
    parser.add_argument("--b2", type=float, default=0.999)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--ema", type=float, default=0.999)
    parser.add_argument("--timing-warmup", type=int, default=10)
    parser.add_argument("--profile-steps", type=int, default=5)
    args = parser.parse_args()
    if args.framework == "flaxdiff" and args.flaxdiff_path is None:
        parser.error("--framework flaxdiff needs --flaxdiff-path, the directory holding flaxdiff/")
    return args


def draws(seed: int, steps: int, batch: int, shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Every step's noise-level draws and Gaussian noise, one generator a step."""
    levels = np.empty((steps, batch), np.float32)
    noise = np.empty((steps, batch, *shape), np.float32)
    for step in range(steps):
        generator = np.random.default_rng([seed, step])
        levels[step] = generator.standard_normal(batch, dtype=np.float32)
        noise[step] = generator.standard_normal((batch, *shape), dtype=np.float32)
    return levels, noise


DRAWS = (("times", "t"), ("noise", "noise"))
"""Each of the step's draws (`Step.sample`'s name) and the batch's field holding it."""


def replayed(step, batch: dict) -> tuple[Any, dict]:
    """`step` replaying the batch's draws (`DRAWS`) through its tape, each row at its example's place
    among the update's (`Step.places`), and the batch without them: Dew's own loss then reads the draws
    the batch holds, on any split of the update into microbatches."""
    places, count = step.places(batch["t"].shape[0])
    tape = {name: jnp.zeros((count, *batch[field].shape[1:]), batch[field].dtype).at[places].set(batch[field])
            for name, field in DRAWS}
    drawn = {field for _, field in DRAWS}
    return step.replace(tape=tape), {name: value for name, value in batch.items() if name not in drawn}


def load_tree(path: str | Path) -> dict:
    """The npz of `/`-joined leaf paths `save_tree` writes, as its nested dict."""
    with np.load(path) as arrays:
        return unflatten_dict({name: np.asarray(arrays[name]) for name in arrays.files}, sep="/")


def save_tree(path: str | Path, tree) -> None:
    arrays: dict[str, Any] = {name: np.asarray(leaf) for name, leaf in flatten_dict(tree, sep="/").items()}
    np.savez(path, allow_pickle=False, **arrays)


class NormState(NamedTuple):
    norm: jax.Array


def recorded_norm() -> optax.GradientTransformation:
    """Pass the gradient through and keep its global norm in the state: flaxdiff's step reports no
    gradient norm, so its run reads it here."""

    def init(params):
        del params
        return NormState(jnp.zeros((), jnp.float32))

    def update(updates, state, params=None):
        del state, params
        return updates, NormState(optax.tree.norm(updates).astype(jnp.float32))

    return optax.GradientTransformation(init, update)


def solver(args, total: int) -> tuple[optax.GradientTransformation, optax.Schedule]:
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=args.lr_init, peak_value=args.lr_peak, warmup_steps=args.warmup,
        decay_steps=total, end_value=args.lr_end)
    return optax.chain(optax.clip_by_global_norm(args.clip),
                       optax.adamw(schedule, b1=args.b1, b2=args.b2, eps=args.eps,
                                   weight_decay=args.weight_decay)), schedule


def flaxdiff_side(args, images, total, attention):
    """flaxdiff's trainer over its own mesh, with the draws read from the batch."""
    work = WorkloadWork.read(args.work)
    sys.path.insert(0, args.flaxdiff_path)
    from flaxdiff.inputs import DiffusionInputConfig
    from flaxdiff.models.simple_dit import SimpleDiT
    from flaxdiff.predictors import get_diffusion_preset
    from flaxdiff.schedulers import get_coeff_shapes_tuple
    from flaxdiff.trainer import DiffusionObjective, GeneralDiffusionTrainer

    class FixedDraws(DiffusionObjective):
        """flaxdiff's `DiffusionObjective.loss`, the two draws read from the batch."""

        def loss(self, params, ema_params, batch, rng, step):
            data = (jnp.asarray(batch["image"], dtype=jnp.float32) - 127.5) / 127.5
            noise_level, noise = batch["t"], batch["noise"]
            rates = self.noise_schedule.get_rates(noise_level, get_coeff_shapes_tuple(data))
            noisy_data, c_in, expected_output = self.model_output_transform.forward_diffusion(
                data, noise, rates)
            inputs = self.noise_schedule.transform_inputs(noisy_data * c_in, noise_level)
            preds = self.model.apply(params, *inputs, train=True, rngs={"dropout": rng})
            preds = self.model_output_transform.pred_transform(noisy_data, preds, rates)
            sample_losses = self.loss_fn(preds, expected_output)
            weights = self.noise_schedule.get_weights(noise_level, get_coeff_shapes_tuple(sample_losses))
            return jnp.mean(sample_losses * weights), {}

    dtype = jnp.bfloat16 if args.dtype == "bfloat16" else None
    model = SimpleDiT(**MODEL, dtype=dtype)
    train_schedule, _, transform = get_diffusion_preset("edm")
    input_config = DiffusionInputConfig(sample_data_key="image", sample_data_shape=images.shape[1:],
                                        conditions=[])
    objective = FixedDraws(model=model, noise_schedule=train_schedule, model_output_transform=transform,
                           input_config=input_config, input_shapes=input_config.get_input_shapes(),
                           unconditional_prob=0.0, ema_decay=args.ema)
    optimizer, schedule = solver(args, total)
    optimizer = optax.chain(recorded_norm(), optimizer)
    trainer = GeneralDiffusionTrainer(
        model, optimizer, input_config, jax.random.PRNGKey(0), noise_schedule=train_schedule,
        objective=objective, unconditional_prob=0.0, model_output_transform=transform,
        ema_decay=args.ema, checkpoint_base_path=str(Path(args.out).with_suffix("").parent / "ckpt"),
        distributed_training=True, fsdp_size=jax.device_count() if args.mesh == "fsdp" else 1)
    state = trainer.state
    init = Path(args.init)
    if not init.exists():
        save_tree(init, jax.device_get(state.params))
    initial = load_tree(init)
    params = jax.device_put(initial, trainer.state_sharding.params)
    state = state.replace(
        params=params, ema_params=jax.device_put(initial, trainer.state_sharding.ema_params),
        opt_state=jax.jit(optimizer.init, out_shardings=trainer.state_sharding.opt_state)(params))
    step_fn = trainer._define_train_step(args.batch)
    rng_state = trainer.rngstate

    def run(state, batch):
        nonlocal rng_state
        state, loss, _, rng_state, _ = step_fn(state, rng_state, batch)
        return state, loss, jnp.copy(state.opt_state[0].norm)

    def place(batch):
        from flaxdiff.utils import shard_batch
        return shard_batch(trainer.batch_sharding, batch)

    return state, run, place, schedule, dict(trainer.mesh.shape), None, work


def fixed_draws(counted, initial: dict, ema: float | None):
    """The objective Dew's side trains: `counted`'s model, process and inputs over the `initial` tree, its
    loss Dew's own (`DiffusionObjective.loss`), its two draws the batch's (`replayed`)."""
    from dew.objectives.diffusion import DiffusionObjective

    class FixedDraws(DiffusionObjective):
        """Dew's `DiffusionObjective.loss`, its two draws the batch's (`replayed`)."""

        def model_flops(self, model, batch):
            """Fixed randomness changes no forward geometry from the counted objective."""
            return counted.model_flops(model, batch)

        def loss(self, variables, batch, step):
            taped, images = replayed(step, batch)
            return super().loss(variables, images, taped)

    return FixedDraws(counted.model, counted.process, counted.inputs, ema_decay=ema, guidance=None,
                      variables=initial)


def counting_objective(shape: tuple[int, ...], dtype: str):
    """The denoiser and image geometry shared by training and host-only counting."""
    from dew.diffusion.presets import EDM
    from dew.inputs import Field, InputSpec
    from dew.objectives.diffusion import DiffusionObjective
    from dew.registry import models

    model = models.build("simple_dit", {**MODEL, "dtype": dtype})
    return DiffusionObjective(model, EDM(P_mean=-0.4, P_std=1.0), InputSpec(sample=Field("image", shape)),
                              guidance=None)


def dew_side(args, images, total, attention):
    """Dew's trainer over `MeshSpec`, with the draws read from the batch."""
    from work import measure

    from dew.distributed.batches import batch_shardings
    from dew.training import MeshSpec, Trainer

    counted = counting_objective(images.shape[1:], args.dtype)
    model = counted.model
    work = measure(counted, {"image": images[:args.batch]})
    work.write(args.work)
    # The npz holds flaxdiff's whole variables dict, {"params": ...}. flaxdiff
    # keeps its Fourier table out of that dict, and its main branch draws it
    # from numpy's RandomState(42) (commit 63f2427), as Dew's init does, so
    # Dew's own init supplies it. FlaxDiff 0.2 drew it from jax.random instead
    # (see FourierEmbedding).
    constants = jax.tree.map(np.asarray, model.init(
        jax.random.key(0), jnp.zeros((1, *images.shape[1:])), jnp.zeros((1,)))["constants"])
    initial = {**load_tree(args.init), "constants": constants, "encoders": {}}
    objective = fixed_draws(counted, initial, args.ema)
    optimizer, schedule = solver(args, total)
    devices = jax.device_count()
    mesh = MeshSpec(fsdp=devices) if args.mesh == "fsdp" else MeshSpec()
    trainer = Trainer(objective, optimizer, key=jax.random.key(0), mesh=mesh, checkpoints=None,
                      tracker=None)
    state, _, _ = trainer.place()
    layout = {}
    compiled = {}

    def place(batch):
        if not layout:
            layout["value"] = batch_shardings(trainer.device_mesh, batch)
        return jax.device_put(batch, layout["value"])

    def run(state, batch):
        if not compiled:
            compiled["step"] = trainer.compile(state, batch)
        state, loss, _, _, _, committed = compiled["step"](state, batch)
        # Its own update's gradient norm, which a step Dew makes states (`Committed.norm`: a custom step's
        # states none).
        if committed is None or committed.norm is None:
            raise RuntimeError("the trainer's step reported no update it committed, or no norm of it")
        # The norm of the update it committed, none (NaN) where it committed none.
        return state, loss, committed.norm / committed.count

    return state, run, place, schedule, dict(trainer.device_mesh.shape), trainer, work


def main() -> None:
    from dew.nn.kernels import generation

    args = arguments()
    # Read before the run, so a source that cannot be traced fails at once.
    built_from = {"jax": jax.__version__, "optax": optax.__version__, "flax": __import__("flax").__version__,
                  "dew": dew_revision(),
                  "flaxdiff": source_version(args.flaxdiff_path) if args.flaxdiff_path else None}
    if args.dtype == "float32":
        jax.config.update("jax_default_matmul_precision", "highest")
    attention = args.attention or ("cudnn" if args.dtype == "bfloat16" else "xla")
    with generation.chosen(attention=attention):
        data = np.load(args.data)
        images, order = data["images"], data["order"]
        schedule_steps = steps_for(order, args.batch)
        total = schedule_steps if args.steps is None else min(schedule_steps, args.steps)
        levels, noise = draws(args.seed, total, args.batch, images.shape[1:])

        side = flaxdiff_side if args.framework == "flaxdiff" else dew_side
        state, run, place, schedule, mesh_shape, trainer, work = side(args, images, schedule_steps, attention)

        def batch(step: int):
            return place({"image": images[window_rows(order, step, args.batch)],
                          "t": levels[step], "noise": noise[step]})

        losses, norms = [], []
        trace_dir = Path(args.out).with_suffix("").resolve()
        window = TracedWindow(total, args.timing_warmup, args.profile_steps, trace_dir)
        loss = first_step_seconds = None
        compile_start = time.perf_counter()
        for step in range(total):
            window.before(step, loss)
            state, loss, norm = run(state, batch(step))
            if step == 0:
                jax.block_until_ready(loss)
                first_step_seconds = time.perf_counter() - compile_start
            losses.append(loss)
            norms.append(norm)
        window_seconds = window.close(loss)

        device_kind = jax.devices()[0].device_kind
        devices = jax.device_count()
        timed = throughput(window_seconds, window.timed_steps, args.batch)
        timed["images_per_s"] = timed.pop("tokens_per_s")
        flops_image = work.training_flops_per_step / work.examples_per_step
        peak_rate = peak_flops(device_kind)
        record = {
            "framework": args.framework,
            "precision": args.dtype,
            "parallel": f"{args.mesh}={devices}",
            "world": devices,
            "config": {**vars(args), "attention": attention, "model": MODEL, "total_steps": total,
                       "schedule_steps": schedule_steps, "data_sha256": sha256(args.data),
                       "init_sha256": sha256(args.init), "mesh": mesh_shape,
                       "convention": "EDM (P_mean -0.4, P_std 1, sigma_data 0.5), l2 loss, EDM weight",
                       "optimizer": "optax.chain(clip_by_global_norm, adamw), the gradient norm Dew's commit "
                                    "telemetry or, for flaxdiff, recorded_norm chained before it"},
            "versions": built_from,
            "device": device_kind,
            "host": host(),
            "loss": np.asarray(jax.device_get(losses), np.float64).tolist(),
            "grad_norm": np.asarray(jax.device_get(norms), np.float64).tolist(),
            "lr": [float(np.asarray(schedule(step))) for step in range(total)],
            "throughput": timed,
            "first_step_seconds": first_step_seconds,
            "flops_per_image": flops_image,
            "work": dataclasses.asdict(work),
            "hlo_flops_per_step": (None if trainer is None or trainer.step_flops is None
                                   else trainer.step_flops.hardware),
            "mfu": mfu(work.training_flops_per_step, window.timed_steps, window_seconds, peak_rate, devices),
            "memory": device_memory(),
        }
        if args.profile_steps:
            write_record(args.out, record)
            attach_xplane_profile(record, trace_dir, args.profile_steps)
        write_record(args.out, record)
        print(json.dumps({"first_loss": record["loss"][0], "last_loss": record["loss"][-1],
                          "images_per_s": timed["images_per_s"],
                          "peak_gib": stated_peak_gib(record["memory"]["peak_allocated_bytes"])}, indent=1))


if __name__ == "__main__":
    main()
