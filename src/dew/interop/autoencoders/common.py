"""How every published autoencoder loads (`PublishedAutoencoder`): its release's directory and config,
resolved once, its class checked before any weight is read (`check_class`, `published_source`)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from jax.typing import DTypeLike

from dew.batch import Variables
from dew.interop.components import bind_component
from dew.interop.config_records import NativeFields
from dew.interop.unread import Stored
from dew.nn.autoencoders.api import AutoEncoder

if TYPE_CHECKING:
    from dew.interop.streaming import WeightLayout


def check_class(config: Mapping[str, object], names: tuple[str, ...], where, *,
                nameless: bool = False) -> None:
    """Refuse a published autoencoder's `config` whose `_class_name` is none of `names`, naming the class it
    holds (a Wan VAE's given to the KL loader); one that names none is taken as `names`' own where
    `nameless` (an older AutoencoderKL's config)."""
    named = config.get("_class_name")
    if named not in names and not (named is None and nameless):
        raise ValueError(f"{where} holds a {named}, not an {names[0]}")


def published_source(name_or_dir, revision, subfolder: str, names: tuple[str, ...], *, weights: bool,
                     nameless: bool = False, read: Mapping[str, object] | None = None):
    """A published autoencoder's directory and config, resolved once: its release's metadata at the commit
    `revision` resolves to (`dew.interop.sources.snapshot`), its config read there, or `read` where the
    caller read it there already (`load_autoencoder`'s dispatch), checked first (`check_class`), and its
    weights fetched only after, at that commit, so a foreign checkpoint is refused by name before any of
    its weights is read and the weights read are the checked config's."""
    import json
    import os

    from dew.interop.sources import snapshot

    release = snapshot(str(name_or_dir), revision, weights=False)
    directory = release / subfolder
    config: dict = dict(read) if read is not None else json.loads((directory / "config.json").read_text())
    check_class(config, names, directory, nameless=nameless)
    if weights and not os.path.isdir(name_or_dir):
        # A Hub release's snapshot is named by the commit it holds.
        fetched = snapshot(str(name_or_dir), release.name, weights=(subfolder,) if subfolder else True)
        directory = fetched / subfolder
    return directory, config


def _image(model) -> tuple[int, ...]:
    """One latent's image, the smallest the model encodes."""
    return 1, model.downscale_factor, model.downscale_factor, model.image_channels


@dataclass(frozen=True)
class PublishedAutoencoder[Model: nn.Module]:
    """One built-in autoencoder as a release stores it, called to build it from one
    (`pretrained.REGISTRATIONS`)."""

    published: tuple[str, ...]
    """The `_class_name`s its config states."""
    fields: Callable[[Mapping[str, object]], NativeFields[Model]]
    """The model's fields as its config states them, refusing what it does not compute."""
    path: Callable[[str, int], tuple[str, ...] | None]
    """Each tensor's parameter path, by its name and rank; None for one that is no parameter."""
    wrap: Callable[[Model, Variables, dict], AutoEncoder]
    """The autoencoder over the model's bound parameters, normalizing its latents as its config states, whose
    `metadata_tensors` stand beside its own keys."""
    wrapper: type[AutoEncoder]
    """The class `wrap` builds."""
    sample: Callable[[Model], tuple[int, ...]] = _image
    """The shape the model's parameters are drawn at to check a release's against."""
    subfolder: str = "vae"
    """Where a pipeline or a repo of its own keeps it."""
    nameless: bool = False
    """Whether a config that names no class is this one's (an older AutoencoderKL's)."""
    metadata_tensors: tuple[str, ...] = ()
    """The small stored tensors a load reads as metadata even without the weights (FLUX.2's latent
    statistics)."""
    stored_metadata: Callable[[AutoEncoder], Mapping[str, np.ndarray]] | None = None
    """`metadata_tensors` given back from the built autoencoder, by name, for an export to write as stored."""

    def __call__(self, name_or_dir: str | Path, compute: DTypeLike | None = jnp.float32, *,
                 revision: str | None = None, subfolder: str | None = None, param_dtype: str = "float32",
                 params: Variables | None = None, lazy: bool = False,
                 shapes: Mapping[str, tuple[int, ...]] | None = None,
                 tensors: Mapping[str, Stored] | None = None, read: Mapping[str, object] | None = None
                 ) -> tuple[AutoEncoder, Variables, tuple[WeightLayout, ...], dict]:
        """Build the autoencoder, its parameters, their source layouts and its config from `subfolder` of a
        directory or Hub repo; only that component downloads, and every tensor the model declares must be
        published, in the shape it declares. Supplied `params` are bound without a weight read, their layouts
        from the stored tensors' `shapes` where given, and `lazy` leaves read ones `SourceLeaf`s for a
        placement to read (`dew.interop.weights.record_layouts`). The config a caller `read` at `revision`
        already is not read again (`published_source`)."""
        directory, config = published_source(
            name_or_dir, revision, self.subfolder if subfolder is None else subfolder, self.published,
            weights=tensors is None and (params is None or bool(self.metadata_tensors)),
            nameless=self.nameless, read=read)
        return self.bound(directory, config, compute, param_dtype=param_dtype, params=params, lazy=lazy,
                          shapes=shapes, tensors=tensors)

    def bound(self, directory: Path, config: dict, compute: DTypeLike | None, *, param_dtype: str = "float32",
              params: Variables | None = None, lazy: bool = False,
              shapes: Mapping[str, tuple[int, ...]] | None = None,
              tensors: Mapping[str, Stored] | None = None
              ) -> tuple[AutoEncoder, Variables, tuple[WeightLayout, ...], dict]:
        """`__call__` from the release's resolved `directory` and `config`."""
        from dew.interop.safetensors_io import read_weights

        if self.metadata_tensors and tensors is None:
            tensors = read_weights(directory)
        metadata = {} if tensors is None else {name: tensors[name] for name in self.metadata_tensors}
        model = self.fields(config).value.clone(dtype=compute)
        return bind_component(
            directory, "vae", config, model, self.path,
            lambda params: self.wrap(model, params, {**config, **metadata}),
            prefix=("autoencoder",), params=params, param_dtype=param_dtype, lazy=lazy, shapes=shapes,
            inputs=(jax.ShapeDtypeStruct(self.sample(model), jnp.float32),), tensors=tensors)
