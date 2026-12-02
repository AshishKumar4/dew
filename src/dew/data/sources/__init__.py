"""Storage capabilities and the source boundary every chain reads through.

Each name below is imported from its own module when first read (`dew._exports`), so importing the package
(a chain's base types, `dew.data.sources.base`, among the modules that do) reads none of the stores: Arrow,
the cloud stores' filesystems and the Hub's client load where a run first reads one (row 5556: the package's
imports were a second or more of `import dew.config`)."""

from typing import TYPE_CHECKING

from dew._exports import lookup as _lookup

if TYPE_CHECKING:  # written from _EXPORTS (tools/gen_exports.py)
    from dew.data.sources.base import Read, Shard, ShardManifest, Source
    from dew.data.sources.files import Files
    from dew.data.sources.grain import from_grain
    from dew.data.sources.hf import from_hf
    from dew.data.sources.hub import Hub
    from dew.data.sources.iterator import from_iter
    from dew.data.sources.memory import Memory
    from dew.data.sources.named import source
    from dew.data.sources.pytorch import from_torch
    from dew.data.sources.tfds import TFDS
    from dew.data.sources.tokens import TokenFiles

_EXPORTS = {
    "Read": "dew.data.sources.base",
    "Shard": "dew.data.sources.base",
    "ShardManifest": "dew.data.sources.base",
    "Source": "dew.data.sources.base",
    "Files": "dew.data.sources.files",
    "from_grain": "dew.data.sources.grain",
    "from_hf": "dew.data.sources.hf",
    "Hub": "dew.data.sources.hub",
    "from_iter": "dew.data.sources.iterator",
    "Memory": "dew.data.sources.memory",
    "source": "dew.data.sources.named",
    "from_torch": "dew.data.sources.pytorch",
    "TFDS": "dew.data.sources.tfds",
    "TokenFiles": "dew.data.sources.tokens",
}

__getattr__, __dir__ = _lookup(__name__, _EXPORTS)

__all__ = [
    "TFDS",
    "Files",
    "Hub",
    "Memory",
    "Read",
    "Shard",
    "ShardManifest",
    "Source",
    "TokenFiles",
    "from_grain",
    "from_hf",
    "from_iter",
    "from_torch",
    "source",
]
