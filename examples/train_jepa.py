"""Train an I-JEPA encoder on Oxford Flowers, probe it, save the encoder.

python examples/train_jepa.py --data-path /data/oxford_flowers102/2.1.1 --epochs 300
python examples/train_jepa.py --data-path /data/oxford_flowers102/2.1.1 \
    --steps 20 --image-size 32 --patch-size 4
"""
from dataclasses import dataclass, field
from pathlib import Path

import jax
import jax.numpy as jnp
import tyro

from dew.data import TFDS, Dataset, presets
from dew.data.compile import compile
from dew.inputs import Field
from dew.interop import save_params
from dew.objectives.jepa import (
    JepaEncoder,
    JepaObjective,
    JepaPredictor,
    KnnProbe,
    LinearProbe,
    MultiBlockMask,
)
from dew.optim import OptimConfig
from dew.training import Checkpoints, Trainer, prepare_process


@dataclass
class Config:
    data_path: Path | None = None
    classes: int = 102
    image_size: int = 224
    patch_size: int = 16
    batch_size: int = 64
    epochs: int = 300
    steps: int | None = None
    """Run length in steps; unset trains for `epochs` passes over the data."""
    learning_rate: float = 1e-3
    model: dict = field(default_factory=lambda: {
        "emb_features": 384, "num_layers": 12, "num_heads": 6})
    out: Path = Path("runs/ijepa-flowers")


def flowers(config: Config) -> tuple[Dataset, Dataset]:
    """Every Flowers image, less four batches held out for the probes."""
    source = TFDS("oxford_flowers102", split="all",
                  path=None if config.data_path is None else str(config.data_path.expanduser()))
    train, validation = source.holdout(records=4 * config.batch_size)
    # rejects=False: every record decodes or the run stops, so an epoch's length is known up front.
    sized = {"batch": config.batch_size, "rejects": False}
    return (train.shuffle(seed=0).repeat().pipe(presets.images, config.image_size, augment=True, **sized),
            validation.pipe(presets.images, config.image_size, **sized))


def main(config: Config, data=None):
    if data is None:
        # Compiled here, so the run's length in epochs is known before the objective that ramps over it.
        train, validation = flowers(config)
        data = compile(train, validation=validation, read="memory", provision=config.data_path is None)
    steps = config.steps or data.epoch_steps(config.epochs)
    side = config.image_size // config.patch_size
    grid = (side, side)
    encoder = JepaEncoder(**config.model, patch_size=config.patch_size, dtype=jnp.bfloat16)
    predictor = JepaPredictor(
        grid=grid, emb_features=config.model["emb_features"],
        num_heads=config.model["num_heads"], predictor_features=config.model["emb_features"] // 2,
        num_layers=max(1, config.model["num_layers"] // 2), dtype=jnp.bfloat16)
    objective = JepaObjective(encoder, predictor, mask=MultiBlockMask.for_grid(grid),
                              sample=Field("image", (config.image_size, config.image_size, 3)),
                              momentum_steps=steps)

    trainer = Trainer(objective, OptimConfig(lr=config.learning_rate), key=jax.random.key(0),
                      checkpoints=Checkpoints(str(config.out / "checkpoints")))
    state = trainer.fit(data, steps=steps, log_every=50, eval_every=steps,
                        metrics=(LinearProbe(config.classes), KnnProbe(config.classes)))

    config.out.mkdir(parents=True, exist_ok=True)
    save_params(state.averaged["params"]["context_encoder"], config.out / "encoder.safetensors")
    return state


if __name__ == "__main__":
    # Before the first JAX computation, so the run holds 95% of each GPU (`dew.training.prepare_process`).
    prepare_process()
    main(tyro.cli(Config))
