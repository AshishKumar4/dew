"""Where a source's files come from: a local directory, or a Hub commit.

`snapshot` resolves a repo at one commit and downloads only what a load
reads: the metadata (`METADATA_PATTERNS`), then the exact weight files the
listing and its indexes name (`safetensors_io.weight_files`), or the
components a pipeline asks for. `load_shards` reads a directory's weights in
their stored dtype. A commit with only transformers' PyTorch pickles loads
SFconvertbot's safetensors conversion of it where one is open, or converts
the pickles once (`dew.interop.pickles`); a source with neither is refused,
naming what it ships instead (`missing_weights`).
"""

from __future__ import annotations

import functools
import io
import json
import logging
import os
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import IO, TYPE_CHECKING

import jax
import numpy as np

from dew import _records
from dew._cache import hub_answer, hub_commit, hub_storage, recorded_hub_answer
from dew._files import inside
from dew.interop import pickles
from dew.interop.codecs import CT_PARTS
from dew.interop.safetensors_io import (
    LazyTensors,
    header_specs,
    own,
    read_file,
    read_weights,
    stored_spec,
    weight_files,
)
from dew.interop.unread import Ranged, Stored, Unread, unread

if TYPE_CHECKING:
    from transformers import PreTrainedModel
    from transformers.core_model_loading import WeightConverter

    from dew.interop.decoder_parts import SourceCode


def load_shards(directory: Path) -> dict[str, np.ndarray]:
    """Read a checkpoint directory's weights, mapped in their stored dtype:
    the shards its index names, or its one model.safetensors. A directory
    with transformers' PyTorch pickles instead reads their safetensors
    conversion (`pickles.converted`)."""
    files = {path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file()}

    def read(name: str) -> _records.JSON:
        return json.loads((directory / name).read_text())

    if selected := weight_files(files, "", read):
        return read_weights(directory, selected)
    pickled = weight_files(files, "", read, stems=pickles.STEMS, suffix=pickles.SUFFIX)
    if not pickled:
        raise FileNotFoundError(missing_weights(str(directory), files))
    return read_weights(pickles.converted(directory, pickled))


_PICKLES = (".bin", ".pt", ".pth")

_log = logging.getLogger(__name__)


def names_commit(revision: str | None) -> bool:
    """Whether `revision` names a Hub commit, which no push moves, rather than a branch or a tag, which a
    later read may resolve to another commit."""
    from huggingface_hub.file_download import REGEX_COMMIT_HASH

    return revision is not None and REGEX_COMMIT_HASH.fullmatch(revision) is not None


@dataclass(frozen=True)
class SourceReference:
    """A local directory or Hub repository, its pinned revision and selected component folder.
    Saved processor settings keep this record, not a string that has to be parsed again."""

    name: str
    revision: str | None = None
    subfolder: str | None = None
    remote_code: bool = False
    """Whether its load ran the source's own code (`Pretrained.load(trust_remote_code=True)`), which a
    processor reloaded from this record runs again only where the process trusts the source
    (`pretrained.load_processor`, `dew.registry.trusts_source`)."""

    def __post_init__(self):
        if self.subfolder and not inside(self.subfolder):
            raise ValueError("subfolder must stay inside the resolved source")

    @classmethod
    def parse(cls, source: str) -> SourceReference:
        """Read a user-provided repo@revision spelling once, at the input boundary."""
        if os.path.isdir(source) or "@" not in source:
            return cls(source)
        name, revision = source.rsplit("@", 1)
        if not name or not revision:
            raise ValueError(f"{source!r} is not a repo@revision reference")
        return cls(name, revision)

    def metadata(self) -> Path:
        return snapshot(self.name, self.revision, weights=False) / (self.subfolder or "")

    def pinned(self) -> SourceReference:
        """This source at the commit its revision resolves to now, as a run records it (`hub_commit`). A
        directory, local or on storage a URI names (a saved Dew run's on a bucket), or a source named at
        a commit, is as it is: no Hub repository's id holds a scheme."""
        from dew._files import is_uri

        if os.path.isdir(self.name) or is_uri(self.name) or names_commit(self.revision):
            return self
        return replace(self, revision=hub_commit(self.name, self.revision).value)

    def cached(self) -> Path:
        """The cache's snapshot folder of this source's commit (`pinned` first), where its files land as
        they are fetched (`file`), with none fetched here."""
        if os.path.isdir(self.name):
            return Path(self.name)
        return hub_storage(self.name) / "snapshots" / str(self.pinned().revision)

    def spelled(self) -> str:
        """The `repo@revision` spelling `parse` reads back, or the name alone."""
        return self.name if self.revision is None else f"{self.name}@{self.revision}"

    def directory(self, root: Path) -> Path:
        return root / (self.subfolder or "")

    def component(self, folder: str) -> SourceReference:
        """The same snapshot, selecting a component below this source's folder."""
        selected = (Path(self.subfolder or "") / folder).as_posix()
        return replace(self, subfolder=None if selected == "." else selected)

    def file(self, root: Path, filename: str) -> Path:
        """Resolve a component file against the pinned snapshot root, not its folder name."""
        return repo_file(self.name, root, (Path(self.subfolder or "") / filename).as_posix())

    def held_file(self, root: Path, filename: str) -> Path | None:
        """A component file this host holds, or None for one a Hub commit lists that its cache lacks, which
        `streamed` reads by ranges. A file the source has none of, or an offline host lacks, is refused as
        `file` refuses it."""
        from huggingface_hub import constants

        selected = (Path(self.subfolder or "") / filename).as_posix()
        remote = not (os.path.isdir(self.name) or constants.HF_HUB_OFFLINE
                      or os.path.lexists(root / selected)) and self.lists(root, filename)
        return None if remote else self.file(root, filename)

    def lists(self, root: Path, filename: str) -> bool:
        """Whether the pinned source at the snapshot `root` holds a component file, fetched here or not: a
        directory's own, a Hub commit's as it lists them (`repo_files`), a metadata snapshot holding none
        of its weights."""
        selected = (Path(self.subfolder or "") / filename).as_posix()
        return os.path.lexists(root / selected) or (
            not os.path.isdir(self.name) and selected in repo_files(self.name, root))

    @contextmanager
    def streamed(self, root: Path, filename: str) -> Iterator[IO[bytes]]:
        """A Hub file at the snapshot's commit as a seekable stream, its bytes fetched by ranges as they are
        read, a MiB or more at a time: a GGUF header's strings, hundreds of thousands, are read one by one."""
        from huggingface_hub import HfFileSystem

        selected = (Path(self.subfolder or "") / filename).as_posix()
        with (HfFileSystem().open(f"{self.name}@{root.name}/{selected}", "rb", cache_type="none") as file,
              io.BufferedReader(file, 1 << 20) as stream):
            yield stream

    def optional_file(self, root: Path, filename: str) -> Path | None:
        """A file, or proven absence at the pinned source. A file the pinned snapshot already holds
        needs no Hub lookup; an offline lookup for one it lacks raises rather than treating an
        uncached file as absent and initializing replacement parameters."""
        selected = (Path(self.subfolder or "") / filename).as_posix()
        path = root / selected
        if os.path.lexists(path) or os.path.isdir(self.name):
            return path if os.path.lexists(path) else None
        from huggingface_hub import file_exists

        return self.file(root, filename) if file_exists(self.name, selected, revision=root.name) else None

    def stored_file(
        self, root: Path, filename: str, *, optional: bool = False
    ) -> Mapping[str, Stored] | None:
        """One tensor file's shapes and dtypes alone (`Unread`), without downloading or mapping its
        payload, or converted where it is a PyTorch pickle."""
        selected = (Path(self.subfolder or "") / filename).as_posix()
        if Path(selected).suffix == ".safetensors":
            local_path = root / selected
            if os.path.lexists(local_path) or os.path.isdir(self.name):
                if not os.path.lexists(local_path):
                    if optional:
                        return None
                    return tensor_file(self.file(root, filename))
                return unread(header_specs(local_path))
            from huggingface_hub import constants, file_exists

            specs = hub_specs(self.name, root.name, selected) if constants.HF_HUB_OFFLINE else None
            if specs is None and optional and not file_exists(self.name, selected, revision=root.name):
                return None
            if specs is None and (specs := hub_specs(self.name, root.name, selected)) is None:
                raise FileNotFoundError(
                    f"{self.name} at {root.name}: {selected}'s header was never read online"
                )
            return unread(specs)
        path = self.optional_file(root, filename) if optional else self.file(root, filename)
        return None if path is None else tensor_file(path)
    def weights(self, root: Path, components: tuple[str, ...] = ("",)) -> Path:
        """The pinned root with exactly the requested component weights present."""
        requested = tuple((Path(self.subfolder or "") / part).as_posix() for part in components)
        requested = tuple("" if part == "." else part for part in requested)
        return snapshot(self.name, self.revision or root.name,
                        weights=True if requested == ("",) else requested)


def with_sidecars(tensors: Mapping[str, Stored], sidecars: Mapping[str, str], source: SourceReference,
                  root: Path, *, weights: bool) -> Mapping[str, Stored]:
    """`tensors` with those of each file of `sidecars` (a file beside the weights to the prefix its tensors
    are read under, `DecoderFamily.sidecars`) that `source` holds, read whole or, without its weights, by
    its header alone."""
    held = None
    for filename, prefix in sidecars.items():
        stored = ((None if (path := source.optional_file(root, filename)) is None else tensor_file(path))
                  if weights else source.stored_file(root, filename, optional=True))
        if stored is not None:
            held = dict(tensors) if held is None else held
            held.update({prefix + name: tensor for name, tensor in stored.items()})
    return tensors if held is None else held


def missing_weights(source: str, files: Collection[str]) -> str:
    """Say what a source without safetensors weights or transformers'
    PyTorch pickles ships instead, and what loads."""
    gguf = sorted(name for name in files if name.endswith(".gguf"))
    pickled = sorted(name for name in files if "/" not in name and name.endswith(_PICKLES))
    if pickled:
        return (f"{source} ships PyTorch pickles ({', '.join(pickled[:3])}) but no pytorch_model.bin or "
                "pytorch_model.bin.index.json, the names Dew converts; save the state dict under one of "
                f"those, or convert the repo to safetensors at {pickles.CONVERT_SPACE}")
    if gguf:
        return (f"{source} ships GGUF files ({', '.join(gguf)}); load one with "
                f"Pretrained.load(..., gguf_file={gguf[0]!r})")
    return f"{source} has no model.safetensors or model.safetensors.index.json"


def tensor_file(path: Path) -> dict[str, np.ndarray]:
    """One explicitly selected tensor file, using the canonical safetensors reader or safe
    pickle conversion. No caller needs a separate torch.load path for a named readout file."""
    if path.suffix == ".safetensors":
        return read_file(path)[0]
    if path.suffix in _PICKLES:
        return read_weights(pickles.converted(path.parent, (path.name,)))
    raise ValueError(f"{path} is not a supported tensor file")


_CONVERSION_TITLE = "Adding `safetensors` variant of this model"


def _conversion_revision(name: str, commit: str) -> str | None:
    """Return SFconvertbot's open safetensors pull request on `commit`, or None.

    transformers' rule (safetensors_conversion.py, `previous_pr` and
    `get_conversion_pr_reference`): an open pull request by SFconvertbot
    under this title whose parent is the commit being loaded. Only looked
    up; nothing is converted or opened.
    """
    from huggingface_hub import HfApi

    api = HfApi()
    for discussion in api.get_repo_discussions(name, author="SFconvertbot",
                                               discussion_type="pull_request",
                                               discussion_status="open"):
        if discussion.title != _CONVERSION_TITLE or discussion.git_reference is None:
            continue
        commits = api.list_repo_commits(name, revision=discussion.git_reference)
        if len(commits) > 1 and commits[1].commit_id == commit:
            return discussion.git_reference
    return None


METADATA_PATTERNS = ["*.json", "*.txt", "*.model", "*.tiktoken", "*.jinja"]
"""Configs, indexes, tokenizer and chat-template files: everything a load reads but weights."""


def remote_code(name_or_dir: str | Path, directory: Path) -> Path:
    """The directory holding a source's own Python modules, its remote code: a local directory as it
    is, or the snapshot with the repo's `*.py` files fetched at its commit."""
    if not os.path.isdir(name_or_dir):
        from huggingface_hub import constants, snapshot_download

        snapshot_download(str(name_or_dir), revision=directory.name, allow_patterns=["*.py"],
                          local_files_only=constants.HF_HUB_OFFLINE)
    return directory


def code_modules(code: SourceCode) -> dict[str, Path]:
    """A source's own modules (`SourceCode`), by their path in the source: those its config's `auto_map`
    names, and every module they import relatively, as transformers resolves a remote module's imports
    (`dynamic_module_utils.get_relative_imports`), fetched through the hub's cache at the code's commit,
    which a cached commit's file is read from without the network, or a directory's own (one it does
    not hold it does not bring, as it would not open with it either). An entry naming another repo's
    code (`repo--module.Class`) brings none: its loader fetches it there. What `Pretrained.save` writes
    beside the weights, so the save opens through the source's own transformers loader as the source
    does."""
    from transformers.dynamic_module_utils import get_relative_imports

    local = os.path.isdir(code.source)

    def located(file: str) -> Path:
        # A module named by a config or an import is a path inside the source, as a subfolder is.
        if not inside(file, directory=False):
            raise ValueError(f"{file!r} is no module inside the source: its code may not name a path "
                             "outside it")
        if local:
            return Path(code.source) / file
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(str(code.source), f"{code.folder}/{file}" if code.folder else file,
                                    revision=code.revision))

    references = [reference for value in code.auto_map.values()
                  for reference in (value if isinstance(value, list) else [value])
                  if isinstance(reference, str) and "--" not in reference]
    pending = [reference.rpartition(".")[0].replace(".", "/") + ".py" for reference in references]
    modules: dict[str, Path] = {}
    while pending:
        file = pending.pop()
        if file in modules or (local and not located(file).is_file()):
            continue
        modules[file] = located(file)
        folder = file.rpartition("/")[0]
        pending.extend(f"{folder}/{module}.py" if folder else f"{module}.py"
                       for module in get_relative_imports(modules[file]))
    return modules


def repo_file(name_or_dir: str | Path, directory: Path, filename: str) -> Path:
    """The local path of `filename` in a directory, or `filename` downloaded
    from the repo at the snapshot's commit.

    `directory` is the snapshot the metadata fetch resolved, named by its
    commit, so the file comes from that commit even if the branch moves. A
    missing file is refused, naming the files of its kind that are there.
    """
    suffix = Path(filename).suffix
    if os.path.isdir(name_or_dir):
        path = directory / filename
        if not path.is_file():
            present = sorted(
                entry.relative_to(directory).as_posix() for entry in directory.rglob(f"*{suffix}")
            )
            raise FileNotFoundError(f"{path} does not exist; the {suffix} files in {directory} are {present}")
        return path
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    try:
        return Path(hf_hub_download(str(name_or_dir), filename, revision=directory.name))
    except EntryNotFoundError as error:
        present = sorted(name for name in repo_files(str(name_or_dir), directory) if name.endswith(suffix))
        raise FileNotFoundError(f"{name_or_dir} at {directory.name} has no {filename!r}; "
                                f"its {suffix} files are {present}") from error


def pinned_source(source: str) -> str:
    """`source` as a run records it, `repo@commit` (`SourceReference.pinned`); a local path, or one on
    storage a URI names, as it is."""
    from dew._files import is_uri

    if os.path.exists(source) or is_uri(source):
        return source
    return SourceReference.parse(source).pinned().spelled()


def repo_files(name: str, directory: Path) -> set[str]:
    """Every file of the snapshot's commit, by repo-relative name: as the Hub lists it
    (`_hub_files`), recorded so an offline load reads the same listing (`hub_answer`);
    offline where it was never listed online, the files the cached snapshot holds, all
    such a load can read anyway.
    """
    from huggingface_hub.errors import OfflineModeIsEnabled

    try:
        return set(hub_answer(("repo files", name, directory.name),
                              functools.partial(_hub_files, name, directory.name)).value)
    except OfflineModeIsEnabled:
        return {path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file()}


def snapshot(name_or_dir: str, revision: str | None, *,
              weights: bool | tuple[str, ...] = True) -> Path:
    """Resolve a snapshot with the root's (True), no (False) or the named
    components' weights.

    A local directory is returned as it is. From the Hub the metadata comes
    first, then `weight_files` picks, from the commit's listing and the
    indexes just fetched, the exact files that hold the weights, and only
    those download, at the commit the first fetch resolved. Other formats of
    the same weights beside them (Mistral's consolidated.safetensors,
    diffusers' fp16 variants and root single-file checkpoints) stay on the
    Hub. A commit with only transformers' PyTorch pickles resolves to
    SFconvertbot's safetensors pull request on it where one is open, and
    otherwise downloads the pickles, which `load_shards` converts.
    """
    if os.path.isdir(name_or_dir):
        return Path(name_or_dir)
    from huggingface_hub import constants, snapshot_download
    from huggingface_hub.errors import IncompleteSnapshotError, LocalEntryNotFoundError

    try:
        # A pinned commit can skip the Hub's metadata request and otherwise walk the remote
        # file tree even in offline mode. Ask for the local snapshot explicitly.
        directory = Path(snapshot_download(name_or_dir, revision=revision, allow_patterns=METADATA_PATTERNS,
                                           local_files_only=constants.HF_HUB_OFFLINE))
    except LocalEntryNotFoundError as missing:
        # Offline, a commit none of whose files is metadata (a repo of one DDUF archive) has no snapshot
        # folder in the Hub cache, which huggingface_hub makes only around a file it fetches: its folder
        # is the one of the commit the revision named online (`hub_commit`), as the online call returned
        # it. A folder the cache holds, or one it knows lacks a file (`IncompleteSnapshotError`), is
        # huggingface_hub's to answer for.
        if not constants.HF_HUB_OFFLINE or isinstance(missing, IncompleteSnapshotError):
            raise
        directory = hub_storage(name_or_dir) / "snapshots" / hub_commit(name_or_dir, revision).value
        if directory.exists():
            raise
    if weights is False:
        return directory
    files = repo_files(name_or_dir, directory)

    def read(name: str) -> _records.JSON:
        return json.loads((directory / name).read_text())

    selected = []
    for folder in (("",) if weights is True else weights):
        names = weight_files(files, folder, read)
        if not names and weights is not True:
            # A selected component stays at this metadata commit; pickle conversion is local on read.
            names = weight_files(files, folder, read, stems=pickles.STEMS, suffix=pickles.SUFFIX)
        selected.extend(names)
    if weights is True and not selected:
        from huggingface_hub.errors import HfHubHTTPError, OfflineModeIsEnabled

        selected = list(weight_files(files, "", read, stems=pickles.STEMS, suffix=pickles.SUFFIX))
        if not selected:
            raise FileNotFoundError(missing_weights(f"{name_or_dir} at {directory.name}", files))
        # The conversion a lookup found is recorded (`hub_answer`), so the same
        # load offline reads the conversion it cached rather than pickles it
        # never fetched; a lookup the Hub refuses, or offline one never made,
        # finds none.
        try:
            conversion = hub_answer(("conversion", name_or_dir, directory.name),
                                    lambda: _conversion_revision(name_or_dir, directory.name)).value
        except (HfHubHTTPError, OfflineModeIsEnabled):
            conversion = None
        if conversion is not None:
            _log.warning("%s at %s ships PyTorch pickles; loading SFconvertbot's safetensors conversion of "
                         "that commit at revision %s", name_or_dir, directory.name, conversion)
            return snapshot(name_or_dir, conversion)
    if selected:
        snapshot_download(name_or_dir, revision=directory.name, allow_patterns=selected,
                          local_files_only=constants.HF_HUB_OFFLINE)
    return directory


def _hub_files(name: str, revision: str) -> list[str]:
    """Every file of a Hub repo's commit, by repo-relative name, listed over HTTP."""
    from huggingface_hub import HfApi

    return sorted(HfApi().list_repo_files(name, revision=revision))


def hub_specs(name: str, revision: str, file: str) -> dict[str, jax.ShapeDtypeStruct] | None:
    """The arrays a Hub file's tensors read as, from its header (`_hub_header`), recorded so an offline load
    reads the same answer (`hub_answer`); None offline where it was never read online."""
    from huggingface_hub import constants

    question = ("safetensors header", name, revision, file)
    if constants.HF_HUB_OFFLINE and recorded_hub_answer(question) is None:
        return None
    header = hub_answer(question, functools.partial(_hub_header, name, revision, file)).value
    return {tensor: stored_spec(tensor, shape, tag, file) for tensor, (shape, tag) in header.items()}


def _hub_header(name: str, revision: str, file: str) -> dict[str, tuple[list[int], str]]:
    """Each tensor of a Hub file's safetensors header, its shape and dtype tag, read over HTTP by the
    header's exact range (`safetensors_header`) through a stream with no read-ahead: no byte of a tensor
    fetched, where `HfApi.parse_safetensors_file_metadata` asks the file's first 100,001 bytes."""
    from huggingface_hub import HfFileSystem

    with HfFileSystem().open(f"{name}@{revision}/{file}", "rb", cache_type="none") as stream:
        return header_tags(stream)


SIDECAR_BYTES = 65536
"""The largest stored tensor `hub_tensor` records as the Hub answered it: a metadata sidecar (a compressed
weight's shape, an autoencoder's latent statistics), which an offline load reads back; a larger one is read
from the Hub each time."""


def hub_tensor(path: str, tensor_name: str, filename: str, question: tuple[str, ...], *,
               offset: int = 0) -> np.ndarray:
    """One stored tensor of the safetensors at `offset` of the Hub file `path` (`repo@revision/file`), read
    by its byte range through a stream with no read-ahead (`stored_tensor`), no byte of another tensor
    fetched, as it reads (`stored_array`; `filename` names it in a refusal): recorded under `question` where
    it is no larger than `SIDECAR_BYTES`, so an offline load reads it back, and refused offline where it
    was never read online. Every load without its weights reads a stored tensor from the Hub through it: a
    file's (`StoredWeights.sidecar`) and a DDUF archive's (`dew.interop.dduf`)."""
    from huggingface_hub import HfFileSystem, constants

    if constants.HF_HUB_OFFLINE:
        recorded = recorded_hub_answer(question)
        if recorded is None:
            raise FileNotFoundError(f"{path}: its {tensor_name} was never read online; load it online once, "
                                    "or with its weights")
        shape, tag, raw = recorded.value
        held = bytes.fromhex(raw)
    else:
        with HfFileSystem().open(path, "rb", cache_type="none") as stream:
            shape, tag, held = stored_tensor(stream, tensor_name, offset=offset)
        if len(held) <= SIDECAR_BYTES:
            hub_answer(question, lambda: (shape, tag, held.hex()))
    return stored_array(tensor_name, shape, tag, held, filename)



def safetensors_header(stream: IO[bytes], *, offset: int = 0) -> tuple[Mapping[str, object], int]:
    """The header of the safetensors file a seekable `stream` holds at `offset`, and the offset its
    tensors' data starts at: its first 8 bytes and the header they size read, nothing past them."""
    stream.seek(offset)
    header_len = int.from_bytes(stream.read(8), "little")
    return _records.record(json.loads(stream.read(header_len)), "safetensors header"), offset + 8 + header_len


def header_tags(stream: IO[bytes], *, offset: int = 0) -> dict[str, tuple[list[int], str]]:
    """Each tensor's stored shape and dtype tag in the header of the safetensors file `stream` holds at
    `offset` (`safetensors_header`)."""
    header, _ = safetensors_header(stream, offset=offset)
    entries = {name: _records.record(entry, name) for name, entry in header.items() if name != "__metadata__"}
    return {name: (list(_records.integers(entry["shape"], "shape")), _records.text(entry["dtype"], "dtype"))
            for name, entry in entries.items()}


def stored_tensor(stream: IO[bytes], tensor_name: str, *, offset: int = 0) -> tuple[list[int], str, bytes]:
    """One tensor of the safetensors file a seekable `stream` holds at `offset`, as stored: its header's
    shape and dtype tag, and its bytes alone, read by their range."""
    header, start = safetensors_header(stream, offset=offset)
    entry = _records.record(header[tensor_name], tensor_name)
    bounds = _records.integers(entry["data_offsets"], "data_offsets")
    stream.seek(start + bounds[0])
    raw = stream.read(bounds[1] - bounds[0])
    return list(_records.integers(entry["shape"], "shape")), _records.text(entry["dtype"], "dtype"), raw


def stored_array(tensor_name: str, shape: Sequence[int], tag: str, raw: bytes, filename: str) -> np.ndarray:
    """A stored tensor's bytes (`stored_tensor`) as the array it reads as (`stored_spec`)."""
    spec = stored_spec(tensor_name, shape, tag, filename)
    return np.frombuffer(raw, dtype=spec.dtype).reshape(spec.shape).copy()


def read_safetensors_slice(
    stream: IO[bytes], tensor_name: str, filename: str, *, offset: int = 0
) -> np.ndarray:
    """Read one small metadata tensor by byte slice from a seekable safetensors `stream` at `offset`."""
    return stored_array(tensor_name, *stored_tensor(stream, tensor_name, offset=offset), filename)

def stored_tensors(source: SourceReference, root: Path, *,
                   powers: bool = False) -> LazyTensors[Stored] | None:
    """`source`'s weight tensors at the snapshot `root` (`snapshot(weights=False)`) as their shapes and
    dtypes alone, read from their safetensors headers (`StoredWeights.specs`, a Hub source's over HTTP
    and cached), what a load without its weights translates: each tensor an `Unread` array, its shape
    and dtype, no value fetched or read, save a compressed weight's 2-element shape sidecar
    (`codecs.CT_PARTS`'s) read by byte slice alone (`StoredWeights.sidecar`). With `powers`, the codec can
    read the planes that decide product admission by range. None for PyTorch pickles alone."""
    stored = StoredWeights(source.name, root, source.subfolder or "")
    if not stored.files(""):
        return None
    held = stored.specs("")
    if held is None:
        raise FileNotFoundError(f"{source.name} at {root.name}: its weights' headers were never read "
                                "online, and offline they are read from the files alone; load it online "
                                "once, or with its weights")
    def header(name: str) -> Stored:
        file, spec = held[name]
        if name.endswith(CT_PARTS["shape"]) and spec.shape == (2,):
            return stored.sidecar(file, name)
        if powers:
            return Ranged(spec.shape, spec.dtype, lambda: stored.sidecar(file, name))
        return Unread(spec.shape, spec.dtype)

    return LazyTensors({name: spec for name, (_, spec) in held.items()}, header)

@dataclass(frozen=True)
class StoredWeights:
    """A source's weight files, read by their headers and fetched by name: what a
    pipeline rebound from saved variables writes its export by, downloading no
    weight it does not write. `directory` is the snapshot the metadata fetch
    resolved (`snapshot(weights=False)`), named by its commit."""

    name_or_dir: str
    directory: Path
    subfolder: str = ""
    entries: Mapping[str, Mapping[str, jax.ShapeDtypeStruct]] | None = None
    tensor_reader: Callable[[str, str], np.ndarray] | None = None

    def files(self, folder: str) -> tuple[str, ...]:
        """The repo-relative files that hold `folder`'s weights (`weight_files`): a directory's
        own, an archive's (`entries`), or the commit's, as the Hub lists them (`_hub_files`),
        recorded so an offline run reads the same listing (`repo_files`)."""
        if self.entries is not None:
            listing = set(self.entries) | {
                path.relative_to(self.directory).as_posix()
                for path in self.directory.rglob("*")
                if path.is_file()
            }
        elif os.path.isdir(self.name_or_dir):
            listing = {path.relative_to(self.directory).as_posix() for path in self.directory.rglob("*")
                       if path.is_file()}
        else:
            listing = repo_files(self.name_or_dir, self.directory)
        selected = (Path(self.subfolder) / folder).as_posix()
        return weight_files(listing, "" if selected == "." else selected,
                            lambda name: json.loads((self.directory / name).read_text()))

    def specs(self, folder: str) -> dict[str, tuple[str, jax.ShapeDtypeStruct]] | None:
        """Each of `folder`'s tensors, by its stored name: the file that holds it and
        the array it reads as, from the file's header. A file the snapshot holds is
        read there; a Hub source's other headers are read over HTTP
        (`HfApi.parse_safetensors_file_metadata`), its weights left on the Hub, and
        recorded so an offline run reads the same answer (`hub_answer`). None where a
        header cannot be read: a directory's file that is not there, or offline a Hub
        header never read online. Binding variables needs no header (a run rebuilds its
        objective over a pipeline's metadata alone), so only the export, which writes by
        them, refuses (`dew.interop.diffusion.save_source`)."""
        held: dict[str, tuple[str, jax.ShapeDtypeStruct]] = {}
        owner: dict[str, str] = {}
        for file in self.files(folder):
            if self.entries is not None and file in self.entries:
                specs = dict(self.entries[file])
            elif (self.directory / file).is_file():
                specs = header_specs(self.directory / file)
            elif os.path.isdir(self.name_or_dir) or (
                    specs := hub_specs(self.name_or_dir, self.directory.name, file)) is None:
                return None
            own(owner, specs, file, self.directory / folder)
            held.update({name: (file, spec) for name, spec in specs.items()})
        return held

    def tensors(self, held: dict[str, tuple[str, jax.ShapeDtypeStruct]]) -> LazyTensors:
        """The tensors `held` names (`specs`), each read from its file when it is read,
        a Hub source's file downloaded then."""

        @functools.cache
        def read(file: str) -> dict[str, np.ndarray]:
            return read_file(repo_file(self.name_or_dir, self.directory, file))[0]

        def load_tensor(name: str) -> np.ndarray:
            file = held[name][0]
            if self.tensor_reader is not None and self.entries is not None and file in self.entries:
                return self.tensor_reader(file, name)
            return read(file)[name]

        return LazyTensors({name: spec for name, (_, spec) in held.items()}, load_tensor)

    def sidecar(self, file: str, name: str) -> np.ndarray:
        """Read one small metadata tensor by byte slice without mapping or downloading the shard's weights."""
        if self.tensor_reader is not None and self.entries is not None and file in self.entries:
            return self.tensor_reader(file, name)
        local_path = self.directory / file
        if local_path.is_file():
            with open(local_path, "rb") as stream:
                return read_safetensors_slice(stream, name, os.fspath(local_path))
        return hub_tensor(f"{self.name_or_dir}@{self.directory.name}/{file}", name, file,
                          ("safetensors sidecar", self.name_or_dir, self.directory.name, file, name))

@dataclass(frozen=True)
class LoadName:
    """A stored tensor's name as its model's transformers load names it (`load_names`): `name`; the name
    its renamings alone give (`renamed`, an expert's own before the converter merges it); and its
    `converter`, the `WeightConverter` that merges it into another tensor, which `pattern` of the
    converter's sources matched, or None where it is renamed alone."""
    name: str
    renamed: str
    converter: WeightConverter | None
    pattern: str | None


def load_names(model: PreTrainedModel, inventory: Collection[str] | None = None
               ) -> Callable[[str], LoadName] | None:
    """The name `model`'s transformers load gives each stored key (`convert_and_load_state_dict_in_model`,
    by the conversion mapping it keeps for the model, `get_model_conversion_mapping`): every renaming,
    then at most one converter, the base model's prefix added or dropped as the model holds the name,
    and the stored name itself where only it is held. Where a renaming renames a key by whether another
    is stored (`GroupWeightRename`), the whole pipeline runs once over the checkpoint's `inventory` in
    the order transformers' load iterates it (`dot_natural_key`), each key's name the one that pass
    gives it, as that load names it; None where it holds one and no inventory is given, which no read
    of one name tells."""
    from transformers.conversion_mapping import get_model_conversion_mapping
    from transformers.core_model_loading import (
        GroupWeightRename,
        WeightConverter,
        WeightRenaming,
        dot_natural_key,
        rename_source_key,
    )

    transforms = get_model_conversion_mapping(model)
    grouped = any(isinstance(transform, GroupWeightRename) for transform in transforms)
    if grouped and inventory is None:
        return None
    renamings = [transform for transform in transforms if isinstance(transform, WeightRenaming)]
    converters = [transform for transform in transforms if isinstance(transform, WeightConverter)]
    held, prefix = model.state_dict(), model.base_model_prefix

    def loaded(stored: str) -> LoadName:
        name, pattern = rename_source_key(stored, renamings, converters, prefix, held)
        if name not in held and stored in held:
            name, pattern = rename_source_key(stored, [], [], prefix, held)
        converter = None if pattern is None else next(
            converter for converter in converters if pattern in converter.source_patterns)
        return LoadName(name, rename_source_key(stored, renamings, [])[0], converter, pattern)

    if not grouped:
        return loaded
    # One pass in the load's own order: a group renames its later keys once it has seen its first
    # pattern's (`GroupWeightRename.rename_source_key`), each key as renamed by the renamings before it.
    named = {stored: loaded(stored) for stored in sorted(inventory or (), key=dot_natural_key)}
    return lambda stored: named[stored] if stored in named else loaded(stored)
