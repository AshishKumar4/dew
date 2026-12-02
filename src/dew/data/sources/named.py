"""The store a value names (`source`): a `Source` as it is, a URL as its store, records in memory as
`Memory`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from os import PathLike, fspath
from typing import TYPE_CHECKING

from .base import Source
from .files import Files, Format
from .hub import Hub
from .memory import DataFrame, Memory
from .provisioning import provisioner
from .tfds import TFDS
from .tokens import _SPLIT as _ONE_SPLIT, TokenFiles

if TYPE_CHECKING:
    from huggingface_hub import HfUri


def source(
    value: object, *, format: Format | None = None, split: str | None = None, provision: bool = False
) -> Source:
    """The store `value` names: a `Source` as it is; a `tfds://name[:version]` or `hf://owner/repo[@revision]`
    URL as its TFDS or Hub dataset, `split` its split ("train" by default); any other URL as its files
    (`Files`, `format` naming their record format where the URL's suffix does not), or as a committed
    token export (`TokenFiles`) where its manifest says it is one; and records in memory (a sequence
    of rows, a mapping of columns or a data frame) as `Memory`. Files and records read what they
    hold, whatever split is named: a split is a Hub or TFDS URL's. With `provision`, the store builds
    the indexes its reads need first."""
    if isinstance(value, Source):
        resolved = value
    elif isinstance(value, (str, PathLike)):
        url = fspath(value)
        if url.startswith("tfds://"):
            name, _, version = url[7:].partition(":")
            resolved = TFDS(name=name, version=version or None, split=split or "train")
        elif url.startswith("hf://") and format is None and (repository := _repository(url)) is not None:
            # A repository's own URL; a path in it (a file, a glob, a committed export's directory),
            # or any URL given a format, is read as files.
            resolved = Hub(repo=repository.id, revision=repository.revision, split=split or "train")
        else:
            files = Files(url, format=format)
            committed = files.committed
            metadata = None if committed is None else committed.get("metadata")
            # A committed token export reads as its token store, unless a format names its files.
            tokens = format is None and isinstance(metadata, Mapping) and metadata.get("token_store") is True
            resolved = TokenFiles(url) if tokens else files
    elif isinstance(value, (DataFrame, Mapping, Sequence)):
        resolved = Memory(value)
    else:
        raise TypeError(f"a source is a filesystem URL, named store, or records; got {type(value).__name__}")
    if split not in (None, _ONE_SPLIT) and isinstance(resolved, TokenFiles):
        raise ValueError(f"{resolved.describe()} is a token export, which holds one split; split={split!r} "
                         "is an export of its own, its TokenFiles(url)")
    # The store beneath it that prepares an indexed read it cannot take yet, a concatenation's each.
    if provision and (preparer := provisioner(resolved, "indexed")) is not None:
        preparer.provision()
    return resolved


def _repository(url: str) -> HfUri | None:
    """The dataset repository an hf:// URL names itself, `owner/name[@revision]`, or None where it
    names a path in one: a file, a glob or a directory, such as a committed export's
    (`dew.data.sinks`), which its manifest names the record format of, whatever its suffix spells.
    The URL is parsed as `HfFileSystem` reads it (`parse_hf_uri`): its revision runs from the `@`
    to the path after it, a reference of the Hub's own whole (`refs/convert/parquet`,
    `refs/pr/3`), and a `/` in a branch's name is spelled `%2F`."""
    from huggingface_hub import parse_hf_uri

    parsed = parse_hf_uri("hf://datasets/" + url.removeprefix("hf://").removeprefix("datasets/"))
    return None if parsed.path_in_repo else parsed
