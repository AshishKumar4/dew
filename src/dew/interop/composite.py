"""Metadata describing a native backbone with a separately stored readout.

Source kinds describe files and constructor records. Snapshot resolution, tensor
loading and component assembly belong to `Pretrained.load`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from flax import linen as nn

from dew._records import JSON
from dew.interop.decoder_parts import Packed
from dew.interop.weights import TensorPath

if TYPE_CHECKING:
    from dew.batch import Variables
    from dew.interop.pretrained import Pretrained
    from dew.interop.sources import SourceReference


@dataclass(frozen=True)
class NativeComponent:
    """A native component's config, weight folder and optional stored tensor-name prefix, whether a
    media wrapper's language model alone is taken of it (`text_only`, as `Pretrained.load` takes one), and
    the prediction depths it keeps where it states them (`Pretrained.load(prediction_depths=)`: a readout
    release's none, in its family's own terms), else the load's."""

    config: Mapping[str, object]
    config_folder: str = ""
    weights_folder: str = ""
    tensor_prefix: str = ""
    text_only: bool = False
    prediction_depths: int | None = None

    def kept(self, asked: int | None) -> int | None:
        """The prediction depths a load of it keeps: its own where it states them, else `asked`."""
        return asked if self.prediction_depths is None else self.prediction_depths

    def own_tensors[T](self, shared: Mapping[str, T]) -> Mapping[str, T]:
        """This component's tensors of the shard set it shares with a readout: those under its tensor
        prefix, named without it."""
        if not self.tensor_prefix:
            return shared
        cut = len(self.tensor_prefix)
        return {name[cut:]: tensor for name, tensor in shared.items() if name.startswith(self.tensor_prefix)}

    def other_tensors[T](self, shared: Mapping[str, T]) -> Mapping[str, T]:
        """The shared shard set's tensors outside this component's prefix, a readout's stored beside it;
        none where the component holds the whole set (no prefix)."""
        if not self.tensor_prefix:
            return {}
        return {name: tensor for name, tensor in shared.items() if not name.startswith(self.tensor_prefix)}


@dataclass(frozen=True)
class HeadComponent:
    """A readout's constructor and weight codec. `weight_file` None reads the backbone's shared
    shard set outside its tensor prefix. `reshape` gives flat stored maps their native head axes."""

    record: JSON
    path: TensorPath
    packed: tuple[Packed, ...] = ()
    weight_file: str | None = None
    reshape: Callable[[nn.Module, dict], dict] | None = None
    initialize: Callable[[nn.Module, Pretrained], Variables] | None = None

    def build(self, backbone: Pretrained | None, dtype: str, *,
              shapes: Mapping[str, tuple[int, ...]] | None) -> nn.Module:
        """Build the readout against the backbone's output contract."""
        raise NotImplementedError

    def axes(self, head: nn.Module, backbone: Pretrained) -> dict[tuple[str, ...], tuple[str | None, ...]]:
        """The axes `head` draws each of its parameters in over `backbone`: the table a loaded readout is
        placed by, which the readout's own model states."""
        raise NotImplementedError


@dataclass(frozen=True)
class CompositeSource:
    """A backbone and readout with the native model and bundle types that own their composition.
    `fields` are task metadata passed to the bundle; they contain no loader or placement policy."""

    backbone: NativeComponent | None
    head: HeadComponent
    kind: type[Pretrained]
    """The class of the bundle over its backbone, which `bundle` builds; a readout alone is a `Pretrained`."""
    bundle: Callable[..., Pretrained]
    tokenizer_folder: str
    fields: Mapping[str, object] = field(default_factory=dict)
    refused: Mapping[str, str] = field(default_factory=dict)
    """Files a release may carry beside what its bundle reads, by name, each what it holds: a source whose
    inventory lists any, fetched here or not, is refused (`pretrained._composite_description`), Dew
    reading none of it."""

    def admitted(self, source: SourceReference, root: Path) -> CompositeSource:
        """This description, refused where `source` at the snapshot `root` lists a file it reads none of
        (`refused`), whether a metadata snapshot fetched it or not (`SourceReference.lists`)."""
        for name, held in self.refused.items():
            if source.lists(root, name):
                raise ValueError(f"{source.spelled()} carries {held} ({name}), which Dew reads none of")
        return self


class SourceKind:
    """A source's metadata codec, registered by import path in `registry.source_kinds`."""

    @staticmethod
    def describe(directory: Path, overrides: Mapping[str, object] | None = None) -> CompositeSource | None:
        """The composite `directory` holds, or None for another kind of source. `overrides` is the
        load's `modeling_overrides` over the release's own (`routes.with_overrides`): what the
        description derives from its native component's configuration, a row layout from its
        attention, is derived from the configuration the native loader builds under them."""
        raise NotImplementedError
