"""Tokenizers for language-model data, utf-8 bytes or any HF tokenizer, and
the text record steps: tokenizing, chunking, dropping, normalizing and
filtering text, and curating it through DataTrove's filters (`Language`,
`Quality`, `Classifier`, `Decontaminated`) and its MinHash deduplication
(`NearDuplicates`, which `Dataset.snapshot` applies; the `curation` extra).

`import dew.data` stays cheap. Nothing here imports `transformers` at module
scope, and ByteTokenizer needs nothing but numpy. HFTokenizer loads its
tokenizer on first use, so a host without the hub cache still imports
`dew.data.text` (and everything that re-exports it) fine.
"""

from __future__ import annotations

import abc
import dataclasses
import functools
import hashlib
import itertools
import json
import re
import tempfile
import threading
import unicodedata
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, NamedTuple, Protocol, runtime_checkable

import grain.python as grain
import numpy as np
from etils import epath

from dew._files import inside, is_uri, staged
from dew.data.pipeline import TOKEN_FIELDS, Rejected
from dew.data.tokens import chunk_counts

if TYPE_CHECKING:
    from datatrove.pipeline.filters.base_filter import BaseFilter
    from jax.typing import ArrayLike
    from tokenizers import AddedToken, Tokenizer as Backend
    from tokenizers.normalizers import Normalizer
    from transformers import PreTrainedConfig, PreTrainedTokenizerBase

    from dew.batch import Batch
    from dew.data.pipeline import Dataset
    from dew.data.sources.base import Read


_load_lock = threading.Lock()
_loaded: dict[tuple[str, str | None, bool, str | None, str | None, bool], PreTrainedTokenizerBase] = {}

RENAMED_TOKENIZERS: Mapping[str, str] = {
    # Dream-org/Dream-v0-Base-7B's tokenization_dream.py at 6572adb5 is transformers 4.46's
    # tokenization_qwen2.py with the class renamed, line for line; under 5.16.1 the two encode the
    # same ids, special tokens and the mask included.
    "DreamTokenizer": "Qwen2Tokenizer",
}
"""Tokenizer classes a release ships as remote code that are a transformers
class under another name: `load_tokenizer` loads such a release with that
class, and runs none of the release's code."""


_TOKENIZER_FILES = ["*.json", "*.jinja", "*.model", "*.txt", "*.tiktoken"]
"""The files a tokenizer's loader can read: its vocabulary, merges and templates."""


@dataclasses.dataclass(frozen=True)
class PinnedTokenizer:
    """A Hugging Face tokenizer resolved once to immutable files
    (`pin_tokenizer`): the snapshot its identity hashes and the directory it
    reads its vocabulary and templates from, which are one revision by
    construction."""

    snapshot: Mapping[str, object]
    directory: str

    @property
    def files(self) -> Mapping[str, str]:
        """Each file's hash, by its path in the directory: what the tokenizer is, wherever it stands, so two
        copies at different paths or under different names are one tokenizer, and a vocabulary changed in
        any file is another."""
        files = self.snapshot["files"]
        if not isinstance(files, Mapping):
            raise TypeError(f"a pinned tokenizer's files are a mapping, not {files!r}")
        return {str(path): str(digest) for path, digest in files.items()}

    def transformers(self, *, cls: str | None = None, trust_remote_code: bool = False
                     ) -> PreTrainedTokenizerBase:
        """Load these exact files, sharing one reader per digest, class and code grant."""
        return load_tokenizer(self.directory, contents=files_digest(self.files), cls=cls,
                              local_files_only=True, trust_remote_code=trust_remote_code)


def files_digest(files: Mapping[str, str]) -> str:
    """One digest of a tokenizer's files by their hashes (`PinnedTokenizer.files`): what names the files
    wherever Dew keeps a copy, in a run (`held_place`) or in this host's cache (`cached_tokenizer`), and
    the load every reader of them shares (`PinnedTokenizer.transformers`)."""
    return hashlib.sha256(json.dumps(dict(files), sort_keys=True).encode()).hexdigest()[:24]


def pin_tokenizer(name: str, *, local_files_only: bool = False, code: bool = False,
                  subfolder: str | None = None) -> PinnedTokenizer:
    """Resolve `name` once (`pin_files`), with every file its loader can read hashed."""
    if name == "byte":
        raise ValueError("'byte' names Dew's byte vocabulary (ByteTokenizer), which has no tokenizer files")
    patterns = [*_TOKENIZER_FILES, "*.py"] if code else _TOKENIZER_FILES
    return PinnedTokenizer(*pin_files(name, patterns, local_files_only=local_files_only, subfolder=subfolder))


HUB_SNAPSHOT = re.compile(
    r"(?:^|[/\\])models--(?P<repo>[^/\\]+)[/\\]snapshots[/\\](?P<commit>[0-9a-f]{40})[/\\]?$")
"""A Hugging Face hub cache's snapshot directory, `.../models--<org>--<name>/snapshots/<commit>`: where a
loaded checkpoint's tokenizer names itself (`name_or_path`) on the host that read it."""


def snapshot_here(name: str) -> str:
    """A tokenizer an earlier run recorded by the hub cache's snapshot directory of the host that read it
    (`HUB_SNAPSHOT`), named as the pinned resolver finds it on any host: its repo at its commit
    (`repo@commit`, `pin_files`), which this host's hub cache holds or the hub hands down; any other name,
    or a directory this host holds, as it is. A run Dew saves now holds its tokenizer's files in itself
    (`dew.inference.tasks.hold_sources`); this reads the runs saved before
    (`dew.inference.tasks.earlier_shapes`)."""
    found = HUB_SNAPSHOT.search(name)
    if found is None or Path(name).is_dir():
        return name
    return f"{found['repo'].replace('--', '/', 1)}@{found['commit']}"


def _location(name: str) -> tuple[str, str | None]:
    """A literal directory takes precedence over the repository@revision spelling."""
    repo, separator, revision = name.rpartition("@")
    return (repo, revision) if separator and not Path(name).is_dir() else (name, None)


def pin_files(name: str, patterns: Sequence[str], *, local_files_only: bool = False,
              subfolder: str | None = None) -> tuple[Mapping[str, object], str]:
    """Resolve `name` once: a local directory, or a hub repo (optionally `repo@revision`) downloaded at
    the commit its revision names, with every file of `patterns` hashed: the snapshot an identity holds
    (its repo, the commit and each file's hash) and the directory to read those files from, one commit by
    construction. The Hub cache keeps a commit's files in a directory named for the commit, which is the
    revision recorded; offline (`HF_HUB_OFFLINE`), or with `local_files_only`, the name resolves to the
    commit the local cache holds."""
    if subfolder and not inside(subfolder):
        raise ValueError("tokenizer subfolder must stay inside the resolved source")
    directory = Path(name)
    repo = resolved = None
    if not directory.is_dir():
        from huggingface_hub import constants, snapshot_download

        repo, revision = _location(name)
        directory = Path(snapshot_download(repo, revision=revision, allow_patterns=list(patterns),
                                           local_files_only=local_files_only or constants.HF_HUB_OFFLINE))
        resolved = directory.name
    if subfolder:
        directory /= subfolder
    files = {str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
             for pattern in patterns
             for path in directory.rglob(pattern) if path.is_file()}
    return {"name": repo, "revision": resolved, "files": files}, str(directory)


def load_tokenizer(name: str, *, revision: str | None = None, local_files_only: bool = False,
                   contents: str | None = None, cls: str | None = None,
                   trust_remote_code: bool = False) -> PreTrainedTokenizerBase:
    """The HF tokenizer of a hub repo or local directory, loaded once per process, or once per
    `contents`, the digest of a directory's files where a caller pinned them (`PinnedTokenizer`).

    Readers share a tokenizer only under the same trust decision. A named `cls` or a known
    rename (`RENAMED_TOKENIZERS`) uses the library class directly.
    """
    repo, pinned = _location(name)
    if pinned is not None:
        if revision is not None and revision != pinned:
            raise ValueError(f"tokenizer {name} and revision={revision!r} disagree")
        name, revision = repo, pinned
    key = (name, revision, local_files_only, contents, cls, trust_remote_code)
    held = _loaded.get(key)
    if held is not None:
        return held
    # Readers that miss together wait here and find the first one's load.
    # The lock also serializes the first transformers import, whose lazy
    # module two threads can otherwise catch half built.
    with _load_lock:
        held = _loaded.get(key)
        if held is None:
            import transformers
            from transformers import AutoTokenizer, PreTrainedTokenizerBase
            from transformers.models.auto.tokenization_auto import get_tokenizer_config

            stated = get_tokenizer_config(name, revision=revision, local_files_only=local_files_only)
            renamed = cls if cls is not None else RENAMED_TOKENIZERS.get(str(stated.get("tokenizer_class")))
            loaded = (AutoTokenizer.from_pretrained(
                name, revision=revision, local_files_only=local_files_only,
                trust_remote_code=trust_remote_code,
                config=_dispatch_config(name, revision, local_files_only)) if renamed is None
                else getattr(transformers, renamed).from_pretrained(name, revision=revision,
                                                                    local_files_only=local_files_only))
            # from_pretrained's annotation names classes transformers binds
            # to None without their backend, so its result is untyped until here.
            if not isinstance(loaded, PreTrainedTokenizerBase):
                raise TypeError(f"{name!r} loads as {type(loaded).__name__}, not a transformers tokenizer")
            held = _loaded[key] = loaded
    return held


def _dispatch_config(name: str, revision: str | None, local_files_only: bool) -> PreTrainedConfig | None:
    """The model config AutoTokenizer dispatches by (its `config`) where transformers registers no class
    for the model's type; None where it does or the repo holds no config, for AutoTokenizer to load its own.

    AutoTokenizer loads a model config on every load, and for a type AutoConfig registers no class for it
    falls back to an untyped PreTrainedConfig of every field the file holds
    (tokenization_auto.py:783-789, transformers 5.16.1 and 5.17.0), whose `validate_layer_type`
    (configuration_utils.py:526) refuses layer kinds outside transformers' own list: Dory's 'mlp', which
    no tokenizer reads. This is that config, every field as `PreTrainedConfig.get_config_dict` resolves the
    file and the name as AutoConfig records it, of a class whose layer kinds are the model's own
    (`_unregistered`); ledger 5778 holds it until that fallback validates no model's layers."""
    from transformers import PreTrainedConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    stated, unread = PreTrainedConfig.get_config_dict(
        name, revision=revision, local_files_only=local_files_only, name_or_path=name)
    if not stated or stated.get("model_type") in CONFIG_MAPPING:
        return None
    return _unregistered().from_dict(stated, **unread)


@functools.cache
def _unregistered() -> type[PreTrainedConfig]:
    """The config class of a model type transformers registers none for, its layer kinds its own to
    name: the override transformers' configs of other layer kinds make (its ResNet's, its Nemotron-H's)."""
    from transformers import PreTrainedConfig

    class Unregistered(PreTrainedConfig):
        def validate_layer_type(self) -> None:
            """The layer kinds are the model's own, which its own code validates."""

    return Unregistered


@runtime_checkable
class TokenArray(Protocol):
    """Holds ids as an array rather than as a list.

    numpy's and jax's arrays both hand their ids over through `tolist`, and a
    decode takes either beside a plain sequence, because a sampler returns a
    row of a device array while a caller writes a list. A row has a length;
    the scalars `ArrayLike` also covers are one id and have none.
    """

    def __len__(self) -> int: ...

    def tolist(self) -> list[int]: ...


class Tokenizer(Protocol):
    """What a text vocabulary offers, as `ByteTokenizer` and `HFTokenizer` do:
    text to ids, with or without the vocabulary's special tokens, ids back
    to text, and the id a sequence starts with, or None."""

    @property
    def bos_id(self) -> int | None: ...

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]: ...

    def decode(self, ids: ArrayLike | Sequence[int]) -> str: ...


@runtime_checkable
class Offsets(Protocol):
    """A vocabulary that says which characters each token of a text covers (`offsets`): a layout that
    encodes its prompt whole locates its spans by them (`dew.decision.renderer`)."""

    def offsets(self, text: str) -> tuple[list[int], list[int], list[int]]:
        """`text`'s ids without special tokens, and each token's first character and the character
        after its last."""
        ...


def _token_row(ids: ArrayLike | Sequence[int]) -> list[int]:
    values = ids.tolist() if isinstance(ids, TokenArray) else ids
    if not isinstance(values, Sequence):
        raise TypeError("decode takes a row of token ids, not one id")
    return [int(token) for token in values]


def taken_back(encoder: Tokenizer) -> int | None:
    """The most tokens `encoder`'s encoding of a text loses as the text is cut longer, where it is proved,
    a cut of a text that overflows by more overflowing however much longer it is cut
    (`dew.decision.layout.SegmentLayout._cut`): none for the byte vocabulary's own encoding
    (`ByteTokenizer`, its encode and offsets not overridden), each character's bytes its own tokens; what a
    vocabulary's own class declares of itself (its `taken_back`, an int), none inherited and none an
    instance holds; None, no bound, for any other: a ranked BPE's merges cascade, one character turning
    every later pair's parity, so no bound of its tokens' lengths holds."""
    if (isinstance(encoder, ByteTokenizer) and type(encoder).encode is ByteTokenizer.encode
            and type(encoder).offsets is ByteTokenizer.offsets):
        return 0
    declared = vars(type(encoder)).get("taken_back")
    return declared if isinstance(declared, int) and not isinstance(declared, bool) else None


def least_tokens(encoder: Tokenizer) -> Callable[[str], Callable[[int, int], int]] | None:
    """Where it is proved, for a text, the fewest tokens any encoding by `encoder` of a text holding
    `text[start:end]` spends wholly inside it, whatever stands beside it (`least_tokens(encoder)(text)(start,
    end)`; `dew.decision.layout.SegmentLayout._cut` stops its walk where they overflow): no token holds a
    pair of units its vocabulary holds in no token side by side, so every encoding splits there and each
    stretch between two such splits inside the slice holds a token of its own; the slice's two ends, whose
    tokens may run on into what stands beside it, are not counted. Proved where every token written is one
    of the vocabulary's spellings over the text as its normalizer leaves it (`_pairs_held`): a byte-level
    vocabulary's over its bytes, under no normalizer each pair of the text's own bytes, under NFC (Qwen's)
    only a pair of ASCII characters whose next character is ASCII too, inside the slice, which NFC leaves as
    they stand (`_ascii_stays`), counted as written; a vocabulary of characters falling back to bytes
    (Gemma's) over its characters as its normalizer rewrites each, one for one; its `encode` and `offsets`
    not overridden. None for any other vocabulary, whose walk asks every longer cut."""
    if not (isinstance(encoder, HFTokenizer) and type(encoder).encode is HFTokenizer.encode
            and type(encoder).offsets is HFTokenizer.offsets):
        return None
    proved = _pairs_held(encoder.tokenizer)
    if proved is None:
        return None
    pairs = proved.pairs
    if (written := proved.written) is not None:
        def characters(text: str) -> Callable[[int, int], int]:
            # Each character as the normalizer writes it, and how many splits stand at or before each.
            rewritten = text.translate(written)
            splits = [0, *itertools.accumulate(rewritten[before - 1:before + 1] not in pairs
                                               for before in range(1, len(rewritten)))]
            return lambda start, end: _fewest(splits, start, end - 1)

        return characters
    if (ascii_held := proved.ascii_held) is not None:
        def under_nfc(text: str) -> Callable[[int, int], int]:
            # A split between two ASCII characters before a third, how many stand at or before each.
            splits = [0, *itertools.accumulate(
                text[before - 1:before + 2].isascii() and text[before - 1:before + 1] not in ascii_held
                for before in range(1, len(text) - 1))]
            return lambda start, end: _fewest(splits, start, end - 2)

        return under_nfc
    from tokenizers import pre_tokenizers

    as_bytes = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)

    def of(text: str) -> Callable[[int, int], int]:
        mapped = "".join(piece for piece, _ in as_bytes.pre_tokenize_str(text))
        # Each character boundary's byte, and how many splits stand at or before each byte.
        at = [0, *itertools.accumulate(len(character.encode()) for character in text)]
        splits = [0, *itertools.accumulate(mapped[byte - 1:byte + 1] not in pairs
                                           for byte in range(1, len(mapped)))]
        return lambda start, end: _fewest(splits, at[start], at[end] - 1)

    return of


def _fewest(splits: Sequence[int], first: int, last: int) -> int:
    """The stretches between the splits counted after `first` and through `last`, but one (`least_tokens`)."""
    return max(0, splits[last] - splits[first] - 1) if last > first else 0


@functools.cache
def _ascii_stays() -> bool:
    """Whether NFC leaves every ASCII character as it stands wherever an ASCII character follows it, by the
    one Unicode database Python reads (`unicodedata`): none decomposes or is a non-starter, and none is the
    second of the two characters any composite composes from (a canonical decomposition of two, or a Hangul
    syllable's last jamo), so none is drawn into what stands before it, and an ASCII character after it
    composes with nothing. The standard's stability policy keeps a decomposition, once stated, as it is."""
    if any(unicodedata.decomposition(chr(code)) or unicodedata.combining(chr(code)) for code in range(128)):
        return False
    for code in range(0x110000):
        stated = unicodedata.decomposition(character := chr(code))
        if stated and not stated.startswith("<"):
            parts = stated.split()
            if len(parts) == 2 and int(parts[1], 16) < 128:
                return False
        elif not stated:
            whole = unicodedata.normalize("NFD", character)
            if len(whole) > 1 and ord(whole[-1]) < 128:
                return False
    return True


class _Proved(NamedTuple):
    """What `_pairs_held` proves of the units a vocabulary's tokens spell (`least_tokens`): each pair of
    units some spelling or added token holds side by side (`pairs`), its units a byte-level pipeline's bytes
    as ByteLevel writes them, or a character pipeline's characters as its normalizer writes them; a
    character pipeline's normalizer as each character it rewrites and the one it writes in its place
    (`written`, None for a byte-level pipeline); and under NFC, which only a byte-level pipeline takes, the
    pairs of ASCII characters, as written, whose bytes some spelling holds (`ascii_held`)."""

    pairs: frozenset[str]
    ascii_held: frozenset[str] | None = None
    written: Mapping[int, str] | None = None


_HELD: weakref.WeakKeyDictionary[PreTrainedTokenizerBase, tuple[object, _Proved | None]] = (
    weakref.WeakKeyDictionary())
_HELD_LOCK = threading.Lock()


def _pairs_held(tokenizer: PreTrainedTokenizerBase) -> _Proved | None:
    """Each pair of units some spelling of `tokenizer`'s vocabulary or an added token holds side by side,
    where every token it writes is proved one of those spellings over the text as its normalizer leaves it
    (`_Proved`); None where it is not. Proved for transformers' own encoding path, as 5.17 states it:
    `PreTrainedTokenizerFast`, GPT-2's class, Gemma's (`GemmaTokenizer`) and Qwen's two (`Qwen2Tokenizer`,
    `Qwen3_5Tokenizer`), each building its backend and no encoding of its own, which pass the raw text to
    their backend untruncated; a class of its own may rewrite it. A BPE without dropout or affixes holding
    each spelling under an id of its own (ids two spellings share merge as either), added tokens that strip
    or widen nothing, and a byte-level pipeline (`_byte_pairs`) or, its BPE falling back to bytes, a
    character pipeline (`_character_pairs`). Kept by tokenizer beside what it was read of, its settings, its
    vocabulary's spellings and its added tokens, and read again where any of them changed in place (a
    model or a component replaced, tokens added); merges, which choose among the spellings, it does not
    read."""
    from tokenizers import models
    from transformers import (
        GemmaTokenizer,
        GPT2Tokenizer,
        PreTrainedTokenizerFast,
        Qwen2Tokenizer,
        Qwen3_5Tokenizer,
    )

    if not isinstance(tokenizer, PreTrainedTokenizerFast) or type(tokenizer) not in (
            PreTrainedTokenizerFast, GPT2Tokenizer, GemmaTokenizer, Qwen2Tokenizer, Qwen3_5Tokenizer):
        return None
    backend = tokenizer.backend_tokenizer
    model = backend.model
    if not isinstance(model, models.BPE):
        return None
    stated = ((model.dropout, model.byte_fallback, model.continuing_subword_prefix, model.end_of_word_suffix,
               model.unk_token),
              tuple(None if part is None else part.__getstate__()
                    for part in (backend.normalizer, backend.pre_tokenizer, backend.post_processor)),
              backend.get_vocab(with_added_tokens=False),
              tuple(sorted((at, token.content, token.lstrip, token.rstrip, token.single_word,
                            token.normalized, token.special)
                           for at, token in backend.get_added_tokens_decoder().items())))
    with _HELD_LOCK:
        known = _HELD.get(tokenizer)
    if known is not None and known[0] == stated:
        return known[1]
    proved = _pairs_of(backend, stated[2])
    with _HELD_LOCK:
        _HELD[tokenizer] = (stated, proved)
    return proved


def _pairs_of(backend: Backend, vocabulary: Mapping[str, int]) -> _Proved | None:
    """`_pairs_held`'s proof of the backend `tokenizers.Tokenizer` and its vocabulary's spellings alone: a
    BPE's without dropout or affixes, each spelling its own id, its added tokens stripping and widening
    nothing; a byte-level pipeline's (`_byte_pairs`), or one falling back to bytes (`_character_pairs`)."""
    from tokenizers import models

    model = backend.model
    added = list(backend.get_added_tokens_decoder().values())
    if (not isinstance(model, models.BPE) or model.dropout is not None or model.continuing_subword_prefix
            or model.end_of_word_suffix or len(set(vocabulary.values())) != len(vocabulary)
            or any(token.lstrip or token.rstrip or token.single_word for token in added)):
        return None
    pre = None if backend.pre_tokenizer is None else json.loads(backend.pre_tokenizer.__getstate__())
    steps = [] if pre is None else pre.get("pretokenizers", []) if pre.get("type") == "Sequence" else [pre]
    post = None if backend.post_processor is None else json.loads(backend.post_processor.__getstate__())
    proving = _character_pairs if model.byte_fallback else _byte_pairs
    return proving(backend.normalizer, steps, post, vocabulary, added)


def _splitting(steps: Sequence[Mapping[str, object]]) -> bool:
    """Whether pre-tokenizer `steps` only split, keeping every character: a split only adds the splits
    every encoding makes."""
    return all(step.get("type") == "Split" and step.get("behavior") != "Removed" for step in steps)


def _spelled_pairs(texts: Sequence[str]) -> frozenset[str]:
    """Each pair of units side by side in some text of `texts`."""
    return frozenset(text[at:at + 2] for text in texts for at in range(len(text) - 1))


def _byte_pairs(normalizer: Normalizer | None, steps: Sequence[Mapping[str, object]], post: Mapping | None,
                vocabulary: Mapping[str, int], added: Sequence[AddedToken]) -> _Proved | None:
    """A byte-level pipeline's proof (`_pairs_of`): no normalizer or NFC, splits that keep every character
    and then the bytes (ByteLevel adding no space), a BPE holding every byte, and a ByteLevel post-processor
    or none; under NFC no added token read as it normalizes."""
    from tokenizers import pre_tokenizers

    normalized = normalizer is not None and json.loads(normalizer.__getstate__()) == {"type": "NFC"}
    last = steps[-1] if steps else {}
    # An added token NFC matches as it normalizes, not as it is spelled: none is read under it.
    if (not (normalizer is None or (normalized and _ascii_stays())) or not _splitting(steps[:-1])
            or last.get("type") != "ByteLevel" or last.get("add_prefix_space") is not False
            or not (post is None or post.get("type") == "ByteLevel")
            or not set(pre_tokenizers.ByteLevel.alphabet()) <= vocabulary.keys()
            or any(normalized and token.normalized for token in added)):
        return None
    as_bytes = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)

    def mapped(text: str) -> str:
        return "".join(piece for piece, _ in as_bytes.pre_tokenize_str(text))

    pairs = _spelled_pairs([*vocabulary, *(mapped(token.content) for token in added)])
    # Under NFC, the pairs of ASCII characters as they are written, read once.
    written = (chr(first) + chr(second) for first, second in itertools.product(range(128), repeat=2))
    ascii_held = frozenset(pair for pair in written if mapped(pair) in pairs) if normalized else None
    return _Proved(pairs, ascii_held)


_BYTE_SPELLINGS = frozenset(f"<0x{byte:02X}>" for byte in range(256))
"""How a BPE falling back to bytes spells each byte of a character its vocabulary lacks (tokenizers' own,
`<{:#04X}>`)."""


def _character_pairs(normalizer: Normalizer | None, steps: Sequence[Mapping[str, object]],
                     post: Mapping | None, vocabulary: Mapping[str, int], added: Sequence[AddedToken]
                     ) -> _Proved | None:
    """A character pipeline's proof (`_pairs_of`), its BPE falling back to bytes (Gemma's): a normalizer
    replacing one character by one or none (`_rewritten`), splits that keep every character or none, a
    template's post-processor or none, which only adds tokens beside the text's, and every byte spelled in
    the vocabulary, so a character it lacks is its bytes' tokens and never the unknown token. No spelling but
    a byte's starts or ends as one does, so no merge joins a byte's token to another's: every token is a
    spelling over the characters, a byte of one, or an added token."""
    written = _rewritten(normalizer)
    if (written is None or not _splitting(steps)
            or not (post is None or post.get("type") == "TemplateProcessing")
            or not vocabulary.keys() >= _BYTE_SPELLINGS
            or any(spelling not in _BYTE_SPELLINGS
                   and (spelling[:6] in _BYTE_SPELLINGS or spelling[-6:] in _BYTE_SPELLINGS)
                   for spelling in vocabulary)):
        return None
    # An added token read as written or as it normalizes spans the same characters, rewritten one for one.
    return _Proved(_spelled_pairs([*vocabulary, *(token.content.translate(written) for token in added)]),
                   written=written)


def _rewritten(normalizer: Normalizer | None) -> dict[int, str] | None:
    """Each character `normalizer` rewrites and the one it writes in its place, where it only ever replaces
    a character by one (a `Replace` of a string of one, alone or in a sequence, each step rewriting what the
    last wrote); none for no normalizer; None for any other, which may join, split or drop characters."""
    if normalizer is None:
        return {}
    stated = json.loads(normalizer.__getstate__())
    table: dict[int, str] = {}
    for step in stated.get("normalizers", []) if stated.get("type") == "Sequence" else [stated]:
        pattern, content = step.get("pattern"), step.get("content")
        found = pattern.get("String") if isinstance(pattern, dict) else None
        if (step.get("type") != "Replace" or not isinstance(found, str) or len(found) != 1
                or not isinstance(content, str) or len(content) != 1):
            return None
        table = {code: content if value == found else value for code, value in table.items()}
        table.setdefault(ord(found), content)
    return table


class ByteTokenizer:
    """Encodes text as one id per utf-8 byte, over a vocabulary of 256.

    It needs no training and no download, so it is the default for small
    corpora and for tests. Its eos id is 255, a byte that never occurs in
    utf-8 text, and it has no bos id. Decoding inverts encoding for any
    unicode text. Ids that are not valid utf-8, which a model can generate,
    decode with replacement characters.
    """

    name = "byte"
    """The name a run records for this vocabulary, which `tokenizer_for` resolves back to it."""


    def __init__(self):
        self.vocab_size = 256
        self.eos_id = 255
        self.bos_id = None

    def dependencies(self) -> Mapping[str, object]:
        return {"name": "byte", "encoding": "utf-8", "eos": self.eos_id}

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        """Return the text's utf-8 bytes as ids.

        `add_special_tokens` has no effect, because this vocabulary has no
        special tokens to insert.
        """
        return list(text.encode("utf-8"))

    def decode(self, ids: ArrayLike | Sequence[int]) -> str:
        return bytes(_token_row(ids)).decode("utf-8", errors="replace")

    def offsets(self, text: str) -> tuple[list[int], list[int], list[int]]:
        """`text`'s bytes, each covering its character."""
        ids, starts, ends = [], [], []
        for index, character in enumerate(text):
            encoded = character.encode("utf-8")
            ids.extend(encoded)
            starts.extend([index] * len(encoded))
            ends.extend([index + 1] * len(encoded))
        return ids, starts, ends

    def document(self, text: str, *, eos: bool) -> list[int]:
        """`text` as one document's ids, its utf-8 bytes, ended by the EOS with `eos` where it holds
        any."""
        ids = self.encode(text)
        return [*ids, self.eos_id] if eos and ids else ids

    def __repr__(self):
        return self.__class__.__name__ + "()"


class HFTokenizer:
    """Resolve one HF revision on first use. Workers encode from that same snapshot. A trusted
    custom tokenizer pins its Python sources alongside the vocabulary and templates. A fresh
    reader of a saved run must independently trust the source or the run.
    """

    def __init__(self, name: str, *, local_files_only: bool = False, files: Mapping[str, str] | None = None,
                 held: str | None = None, trust_remote_code: bool = False, subfolder: str | None = None,
                 resolved: str | None = None):
        self.name = name
        self.local_files_only = local_files_only
        self.trust_remote_code = trust_remote_code
        self.subfolder = subfolder
        self.resolved = resolved
        # The file hashes a record holds of the tokenizer it names, which its files must hash to here, each
        # path confined to the tokenizer's directory before any file is read or written by it.
        self.files = None if files is None else confined_files(files)
        # The run that holds a copy of it by those hashes (`held_place`), read in place of its name.
        self.held = held

    @functools.cached_property
    def pinned(self) -> PinnedTokenizer:
        """The name resolved once to immutable files (`pin_tokenizer`), refused where they are not the
        files a record holds (`files`): a tokenizer is what its files are, wherever they stand."""
        copied = self.resolved
        if self.files is not None:
            required = _location(self.name) if self.trust_remote_code else None
            copied = held_copy(self.held, self.files, executable_for=required)
        pinned = pin_tokenizer(copied or self.name, local_files_only=self.local_files_only,
                               code=self.trust_remote_code, subfolder=None if copied else self.subfolder)
        if self.files is not None and pinned.files != self.files:
            differing = sorted(path for path in {*pinned.files, *self.files}
                               if pinned.files.get(path) != self.files.get(path))
            raise ValueError(f"the tokenizer at {self.name} ({pinned.directory}) is not the one the run "
                             f"recorded: its files differ in {differing}")
        return pinned

    def dependencies(self) -> Mapping[str, object]:
        return self.pinned.snapshot

    @property
    def tokenizer(self) -> PreTrainedTokenizerBase:
        return self.pinned.transformers(trust_remote_code=self.trust_remote_code)

    @property
    def vocab_size(self) -> int:
        # len() counts every vocabulary entry, including added tokens;
        # some fast tokenizers report a smaller .vocab_size than they emit.
        return len(self.tokenizer)

    @property
    def eos_id(self) -> int | None:
        """The eos token's id, or None for a tokenizer that declares none.

        Raises `TypeError` when the tokenizer reports something other than
        one id.
        """
        eos = self.tokenizer.eos_token_id
        if eos is None or isinstance(eos, int):
            return eos
        raise TypeError(f"tokenizer {self.name!r} reports eos_token_id {eos!r}, not one id")

    @property
    def bos_id(self) -> int | None:
        """The id the tokenizer starts a sequence with, or None where it has none.

        Raises `TypeError` when the tokenizer reports something other than
        one id.
        """
        bos = self.tokenizer.bos_token_id
        if bos is None or isinstance(bos, int):
            return bos
        raise TypeError(f"{self.name} names a bos_token_id that is not one id: {bos!r}")

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=add_special_tokens)

    def offsets(self, text: str) -> tuple[list[int], list[int], list[int]]:
        """`text`'s ids and each token's character span, by the fast tokenizer's offsets; a slow
        tokenizer keeps none and is refused (TypeError)."""
        if not self.tokenizer.is_fast:
            raise TypeError(f"{self.name} is a slow tokenizer, which keeps no character offsets")
        encoded = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        spans = encoded["offset_mapping"]
        return list(encoded["input_ids"]), [start for start, _ in spans], [end for _, end in spans]

    def decode(self, ids: ArrayLike | Sequence[int]) -> str:
        # batch_decode of one row is decode's text, typed as one str.
        return self.tokenizer.batch_decode([_token_row(ids)])[0]

    def document(self, text: str, *, eos: bool) -> list[int]:
        """`text` as one document's ids, by the tokenizer's own special tokens (its BOS where it adds
        one), ended by its EOS exactly once with `eos` where it holds any, and by none without,
        whether or not the tokenizer's post-processor appends its own, as T5's and an EOS-inserting
        Llama's do. Raises ValueError for `eos` on a tokenizer without one."""
        ending = self.eos_id
        if eos and ending is None:
            raise ValueError(f"tokenizer {self.name} has no EOS id")
        encoded = self.tokenizer(text, return_special_tokens_mask=True)
        ids, inserted = list(encoded["input_ids"]), list(encoded["special_tokens_mask"])
        # The EOS the encoding inserted, not one the text spells, is the tokenizer's own end.
        if ids[-1:] == [ending] and inserted[-1:] == [1]:
            ids = ids[:-1]
        return [*ids, ending] if eos and ending is not None and ids else ids

    def save_pretrained(self, directory) -> None:
        """Write this tokenizer's own files into an export directory.

        The tokenizer writes tokenizer.json, tokenizer_config.json and its vocabulary itself, as it holds
        them (a run's processor may have set its special tokens and template), so the export copies no files
        by hand and the result loads in anything that reads the HF layout. Its files' hashes are not its
        run's: Dew compares tokenizers through one canonical form where the hashes differ
        (`same_tokenizer`)."""
        self.tokenizer.save_pretrained(str(directory))

    def __repr__(self):
        return f"{self.__class__.__name__}(name={self.name!r})"


@runtime_checkable
class SavedTokenizer(Protocol):
    """A tokenizer object Dew names by the files it saves (`tokenizer_name`), such as a transformers
    tokenizer: a preset or a step given one reads it by that name."""

    def save_pretrained(self, save_directory: str, /) -> tuple[str, ...]: ...


def tokenizer_name(tokenizer: str | SavedTokenizer) -> str:
    """A tokenizer as the name Dew's steps carry: a name as it is, and a
    transformers tokenizer object saved once to a directory named for its
    files' hash, which every worker reads and every run hashes alike."""
    if isinstance(tokenizer, str):
        return tokenizer
    with tempfile.TemporaryDirectory() as saved:
        tokenizer.save_pretrained(saved)
        # Every file it saved, by its hash, under the name the steps that read it have always carried in
        # their identities: one digest of each file's path and bytes in order.
        paths = sorted(path for path in Path(saved).rglob("*") if path.is_file())
        files = {str(path.relative_to(saved)): hashlib.sha256(path.read_bytes()).hexdigest()
                 for path in paths}
        named = hashlib.sha256()
        for path in paths:
            named.update(str(path.relative_to(saved)).encode() + b"\0" + path.read_bytes())
        return cached_tokenizer(epath.Path(saved), files, named=named.hexdigest())


def tokenize(tokenizer: str | SavedTokenizer = "byte", *, field: str = "text",
             eos: bool | None = None) -> Tokenize:
    """A record step that encodes the text in `field` to token ids under
    "text", each document ended by the tokenizer's EOS with `eos`, or where
    the tokenizer has one with None.
    `tokenizer` is "byte" (Dew's utf-8 vocabulary), a Hub repo or directory,
    or a transformers tokenizer object."""
    return Tokenize(tokenizer_name(tokenizer), field, eos)


@dataclasses.dataclass(frozen=True)
class Tokenize(grain.MapTransform):
    """The text in `field` as token ids under "text", the default `text` reading the record's conventional
    field (`dew.data.facts.conventional`: text, txt or caption), each document ended by
    the tokenizer's EOS with `eos`, or where the tokenizer has one with None."""

    tokenizer: str = "byte"
    field: str = "text"
    eos: bool | None = False

    def declared(self, facts: Mapping[str, object]) -> Mapping[str, object]:
        """Token ids of each document's length under "text", by `tokenizer`, `vocab_size` of them."""
        from dew._records import record
        from dew.data.facts import TEXT_FIELDS, conventional, unshaped

        fields = record(facts.get("fields", {}), "fields")
        return {**unshaped(facts, conventional(fields, self.field, TEXT_FIELDS), "text"),
                "tokenizer": self.tokenizer,
                "vocab_size": self.vocabulary.vocab_size,
                "eos_id": self.vocabulary.eos_id if self.ends else None}

    @functools.cached_property
    def ends(self) -> bool:
        """Whether each document is closed by the vocabulary's EOS: as `eos` states, or where it states
        nothing, whenever the vocabulary has one."""
        return bool(self.eos) if self.eos is not None else self.vocabulary.eos_id is not None

    @functools.cached_property
    def vocabulary(self) -> ByteTokenizer | HFTokenizer:
        """The tokenizer `tokenizer` names, which resolves its name once
        (`HFTokenizer.pinned`): the step's identity and its encoding both read
        that one resolution, in this process and in any worker it is sent to."""
        return tokenizer_for(self.tokenizer)

    def dependencies(self) -> Mapping[str, object]:
        return {"tokenizer": self.vocabulary.dependencies()}

    @property
    def costly(self) -> bool:
        """Whether encoding costs more than reading the ids back from a cache
        (`dew.data.pipeline.Costly`): a learned tokenizer's does, Dew's bytes' do not, as
        measured (docs/design/data.md, section 8)."""
        return self.tokenizer != "byte"

    def map(self, element: Batch) -> Batch:
        from dew.data.facts import TEXT_FIELDS, conventional

        field = conventional(element, self.field, TEXT_FIELDS)
        value = element[field]
        if not isinstance(value, str):
            raise ValueError(f"Tokenize field {field!r} must contain text")
        ids = self.vocabulary.document(value, eos=self.ends)
        kept = {key: held for key, held in element.items() if key != field}
        return {**kept, "text": np.asarray(ids, np.int32), "_dew_length": len(ids)}


@dataclasses.dataclass(frozen=True)
class Chunks:
    """A document's token `fields` cut into pieces of at most `length`, each
    starting `length - overlap` after the last (`flat_map`), before `pack`,
    which refuses a document longer than its window. With `overlap=1` every
    token's next-token target stays in one piece: pack to `length` with
    `seq_len=length`."""

    length: int
    _: dataclasses.KW_ONLY
    fields: tuple[str, ...] = TOKEN_FIELDS
    overlap: int = 0

    def declared(self, facts: Mapping[str, object]) -> Mapping[str, object]:
        """Pieces of the documents, each of `fields` up to `length` long."""
        from dew.data.facts import unshaped

        return unshaped(facts, *self.fields)

    def __post_init__(self) -> None:
        if not 0 <= self.overlap < self.length:
            raise ValueError(f"chunks of {self.length} overlap by 0 to {self.length - 1}, not {self.overlap}")

    def flat_map(self, element: Batch) -> Sequence[Batch]:
        count = len(element[self.fields[0]])
        stride = self.length - self.overlap
        starts = range(0, int(chunk_counts(count, self.length, self.overlap)) * stride, stride)
        return tuple(
            {
                key: value[start : start + self.length] if key in self.fields else value
                for key, value in element.items()
            }
            | {"_dew_length": min(self.length, count - start)}
            for start in starts
        )


@dataclasses.dataclass(frozen=True)
class Dropped(grain.RandomMapTransform):
    """The text in `field` emptied with probability `p`, as classifier-free
    guidance trains its unconditioned branch."""

    field: str = "caption"
    p: float = 0.1

    def __post_init__(self) -> None:
        if not 0 <= self.p <= 1:
            raise ValueError(f"a drop probability is in [0, 1], not {self.p}")

    def random_map(self, element: Batch, rng: np.random.Generator) -> Batch:
        return {**element, self.field: ""} if rng.random() < self.p else element


@dataclasses.dataclass(frozen=True)
class Normalized(grain.MapTransform):
    """The text in `field` in Unicode normal form `form` (`unicodedata.normalize`), so text written
    with composed, decomposed or compatibility characters (a ligature, a full-width digit) reads and
    tokenizes alike; other fields pass through."""

    form: Literal["NFC", "NFKC", "NFD", "NFKD"] = "NFKC"
    _: dataclasses.KW_ONLY
    field: str = "text"

    def map(self, element: Batch) -> Batch:
        text = element[self.field]
        text = text.decode("utf-8") if isinstance(text, bytes) else str(text)
        return {**element, self.field: unicodedata.normalize(self.form, text)}


class Curated(abc.ABC):
    """A record step over one of DataTrove's document filters: the record where the filter keeps the
    text in `field`, else `Rejected` with the reason the filter names, or the step's own. The filter
    is built once a process (`curator`), never pickled with the step, and the step's identity
    records DataTrove's release, which pins the filter's rules and the models it names."""

    field: str
    reason: ClassVar[str]
    rejects: ClassVar[bool] = True

    @abc.abstractmethod
    def curator(self) -> BaseFilter:
        """The DataTrove filter the step runs."""

    def __call__(self, element: Batch) -> Batch | Rejected:
        from datatrove.data import Document

        held = element[self.field]
        text = held.decode("utf-8") if isinstance(held, bytes) else str(held)
        document = Document(text=text, id="")
        # DataTrove's filters and the spaCy pipeline they share build and mutate state as they read
        # (an index filled in place, a tokenizer's length bound), so a process's readers take turns.
        with _CURATING:
            kept = _curator(self, self.reads()).filter(document)
        # DataTrove's filters keep with True and drop with False or with False and their reason. One that
        # keeps may rewrite the text it keeps, as C4's drops the lines it disallows, and the record
        # keeps what it wrote.
        if kept is not True:
            return Rejected(kept[1] if isinstance(kept, tuple) else self.reason)
        if document.text == text:
            return element
        rewritten = document.text.encode("utf-8") if isinstance(held, bytes) else document.text
        return {**element, self.field: rewritten}

    def reads(self) -> str:
        """What the filter reads beyond the step's own fields, by its content (a model's SHA-256),
        which the process's filter is keyed by beside the step (`_curator`); none by default."""
        return ""

    def dependencies(self) -> Mapping[str, object]:
        from importlib.metadata import version

        return {"datatrove": version("datatrove")}


_CURATING = threading.Lock()
"""Held while a DataTrove filter is built or reads a record: their state is shared and not
thread-safe."""


@functools.cache
def _curator(step: Curated, reads: str) -> BaseFilter:
    """`step`'s DataTrove filter, one a process for each content it `reads`."""
    return step.curator()


@dataclasses.dataclass(frozen=True)
class Language(Curated):
    """The text in `field` kept where DataTrove's language identification scores it above
    `min_score` in one of `languages` (DataTrove's codes; any language when none is named), over
    fastText's lid.176 (`backend="ft176"`) or GlotLID (`"glotlid"`), which DataTrove downloads on
    first use into its asset cache."""

    languages: tuple[str, ...] = ()
    min_score: float = 0.65
    backend: Literal["ft176", "glotlid"] = "ft176"
    field: str = "text"
    reason = "language"

    def curator(self) -> BaseFilter:
        from datatrove.pipeline.filters import LanguageFilter

        return LanguageFilter(languages=list(self.languages) or None, language_threshold=self.min_score,
                              backend=self.backend)


QUALITY_RULES = ("gopher", "c4", "fineweb")
"""The heuristic quality rules `Quality` runs: Gopher's (Rae et al. 2021), C4's (Raffel et al.
2020) and FineWeb's (Penedo et al. 2024), as DataTrove implements them."""


@dataclasses.dataclass(frozen=True)
class Quality(Curated):
    """The text in `field` kept where DataTrove's `rule` passes it: Gopher's, C4's or FineWeb's
    quality filter at DataTrove's own thresholds, any of which `settings` replaces as
    `(parameter, value)` pairs of the filter's constructor. A rejected record is counted under the
    rule's reason (`gopher_short_doc`, `too_few_sentences`, `line_punct_ratio`, ...)."""

    rule: Literal["gopher", "c4", "fineweb"]
    settings: tuple[tuple[str, float | int | bool | str | tuple[str, ...] | None], ...] = ()
    """The filter's constructor arguments, a sequence (Gopher's `stop_words`) as a tuple."""
    field: str = "text"
    reason = "quality"

    def curator(self) -> BaseFilter:
        from datatrove.pipeline.filters import C4QualityFilter, FineWebQualityFilter, GopherQualityFilter

        rules = dict(zip(QUALITY_RULES, (GopherQualityFilter, C4QualityFilter, FineWebQualityFilter),
                         strict=True))
        arguments: dict[str, Any] = dict(self.settings)
        return rules[self.rule](**arguments)


@dataclasses.dataclass(frozen=True)
class Classifier(Curated):
    """The text in `field` kept by a fastText classifier, DataTrove's fastText filter over the model at
    `model` (a path or a URL, which DataTrove downloads on first use): where one of `keep`'s
    `(label, score)` pairs scores at least its score, or where none of `remove`'s does. The model is
    read once a step, to a copy named by its SHA-256 (`pinned`), which the filter loads and the
    step's identity records, so a model replaced at its path later reaches neither."""

    model: str
    keep: tuple[tuple[str, float], ...] = ()
    remove: tuple[tuple[str, float], ...] = ()
    field: str = "text"
    reason = "classifier"

    @functools.cached_property
    def pinned(self) -> Path:
        """The model's bytes as this step first read them, under the system's temporary directory by
        their SHA-256: a local file's own, a URL's as DataTrove downloads it once into its asset cache,
        which holds a local path's first bytes too."""
        from datatrove.io import cached_asset_path_or_download

        from dew._files import write_atomically

        source = Path(self.model)
        if not source.is_file():
            source = Path(cached_asset_path_or_download(self.model, namespace="filters",
                                                        subfolder="fasttext"))
        content = source.read_bytes()
        pinned = (Path(tempfile.gettempdir()) / "dew-classifiers"
                  / f"{hashlib.sha256(content).hexdigest()}{source.suffix}")
        if not pinned.exists():
            pinned.parent.mkdir(parents=True, exist_ok=True)
            write_atomically(pinned, content)
        return pinned

    def reads(self) -> str:
        return self.pinned.stem

    def curator(self) -> BaseFilter:
        from datatrove.pipeline.filters import FastTextClassifierFilter

        return FastTextClassifierFilter(str(self.pinned), keep_labels=list(self.keep) or None,
                                        remove_labels=list(self.remove) or None)

    def dependencies(self) -> Mapping[str, object]:
        return {**super().dependencies(), "model": self.reads()}


@dataclasses.dataclass(frozen=True)
class Decontaminated(Curated):
    """The text in `field` kept unless it shares an `n`-gram with one of the evaluation texts
    `against`, by DataTrove's n-gram decontamination: both normalized, split into words and hashed
    as its filter reads documents, and a record with a shared n-gram `Rejected("contaminated")`.
    The evaluation texts are indexed once, with no evaluation harness, under the system's
    temporary directory by what they hold."""

    against: tuple[str, ...]
    n: int = 12
    field: str = "text"
    reason = "contaminated"

    def curator(self) -> BaseFilter:
        from datatrove.pipeline.decont import NGramsDecontConfig, NGramsDecontFilter
        from datatrove.utils.hashes.xxhash import xxhash32, xxhash64
        from datatrove.utils.text import ngrams, simplify_text

        from dew._files import write_atomically

        config = NGramsDecontConfig(n_grams=self.n)
        held = hashlib.sha256(json.dumps([self.n, self.against]).encode()).hexdigest()
        folder = Path(tempfile.gettempdir()) / "dew-decontamination" / held
        decontaminate = NGramsDecontFilter(str(folder), config=config)
        # The index the filter reads, each n-gram split, joined and hashed as its own filter reads a document.
        words = [decontaminate.tokenizer.word_tokenize(simplify_text(text, config.norm_config))
                 for text in self.against]
        # Each hashed by the function the filter hashes a document's n-grams with: its config's xxhash at
        # its precision (`create_hash_func`), a function of their text.
        hashed = xxhash64 if config.hash_config.precision == 64 else xxhash32
        hashes = {hashed(" ".join(gram)) for row in words for gram in ngrams(row, self.n)}
        folder.mkdir(parents=True, exist_ok=True)
        write_atomically(folder / "against.index.hashes",
                         np.array(sorted(hashes), dtype=config.hash_config.np_descr).tobytes())
        return decontaminate


@dataclasses.dataclass(frozen=True)
class NearDuplicates:
    """MinHash's near-duplicate rule, as DataTrove applies it (Broder 1997; FineWeb's defaults): a
    record's text in `field` is shingled into `n`-word n-grams, `buckets` bands of `hashes` minhashes
    each sign it, and two records whose signatures agree in a whole band are near-duplicates, which
    for Jaccard similarity s happens with probability 1 - (1 - s^hashes)^buckets: about 0.72 at
    half odds by default."""

    n: int = 5
    buckets: int = 14
    hashes: int = 8
    field: str = "text"


def near_duplicates_removed(records: Callable[[], Iterator[Batch]],
                            near: NearDuplicates) -> tuple[Iterator[Batch], int]:
    """The records each pass of `records` opens, one sealed snapshot's in one order, with each group
    of near-duplicates (`near`) kept as one record by DataTrove's four MinHash stages: signatures
    over a pass, band matches bucket by bucket, their clusters, and the filter that drops every
    record a cluster removes over a second pass. Returns the records kept, lazily, and how many the
    clusters remove."""
    from datatrove.data import Document
    from datatrove.pipeline.dedup.minhash import (
        MinhashConfig,
        MinhashDedupBuckets,
        MinhashDedupCluster,
        MinhashDedupFilter,
        MinhashDedupSignature,
    )

    from dew.data.dataset import closed

    def documents() -> Iterator[Document]:
        opened = records()
        try:
            for index, record in enumerate(opened):
                text = record[near.field]
                text = text.decode("utf-8") if isinstance(text, bytes) else str(text)
                yield Document(text=text, id=str(index), metadata={"record": record})
        finally:
            closed(opened)

    config = MinhashConfig(n_grams=near.n, num_buckets=near.buckets, hashes_per_bucket=near.hashes)
    work = tempfile.TemporaryDirectory(prefix="dew-minhash-")
    # The signatures shingle each text through DataTrove's word tokenizer, which the curation steps share
    # and which sets its length bound per input, so they take their turn with them (`_CURATING`).
    with _CURATING:
        MinhashDedupSignature(f"{work.name}/signatures", config=config).run(documents(), rank=0, world_size=1)
    banded = MinhashDedupBuckets(f"{work.name}/signatures", f"{work.name}/bands", config=config)
    for bucket in range(near.buckets):
        banded.run(None, rank=bucket, world_size=near.buckets)
    clusters = MinhashDedupCluster(f"{work.name}/bands", f"{work.name}/clusters", config=config)
    clusters.run(None, 0, 1)
    removed = int(clusters.stats["to_remove"].total)

    def kept() -> Iterator[Batch]:
        with work:
            survivors = MinhashDedupFilter(f"{work.name}/clusters").run(documents(), rank=0, world_size=1)
            yield from (document.metadata["record"] for document in survivors)

    return kept(), removed


def export_tokens(dataset: Dataset, url: str, tokenizer: str, *, field: str = "text", eos: bool = True,
                  rows_per_shard: int = 100_000, read: Read | None = None,
                  provision: bool = False) -> Mapping[str, object]:
    """`dataset`'s documents in `field` tokenized by `tokenizer` and written to `url` as a committed
    token store (ArrayRecord shards, each record a document's ids under "text", its manifest naming
    the tokenizer, its resolved identity, vocabulary and EOS), which `dew.data.sources.TokenFiles(url)`
    reads back and `presets.lm(ds, None, ...)` packs. Each document is ended by the tokenizer's EOS with
    `eos`. Returns the store's manifest."""
    from dew.data.compile import iterate
    from dew.data.sinks import export

    # One step, so the manifest describes the resolution of the tokenizer that encoded the rows
    # (`Tokenize.vocabulary`, ledger 3014).
    step = Tokenize(tokenizer, field, eos)
    documents = dataset.map(step)
    vocabulary = step.vocabulary
    # The tokenizer's identity as it resolved for this export (`tokenizer_revision`), which stores read
    # together state alike (`tokenizer_contract`): a name alone is two tokenizers once its files change.
    metadata = {"token_store": True, "tokenizer": tokenizer, "vocab_size": vocabulary.vocab_size,
                "dtype": "int32", "eos_id": vocabulary.eos_id if eos else None,
                "tokenizer_revision": tokenizer_revision(vocabulary)}
    return export(iterate(documents, read=read, provision=provision), url,
                  format="array_record", rows_per_shard=rows_per_shard, metadata=metadata,
                  length_field="text")


def train_tokenizer(dataset: Dataset, base: str, path: str, *, vocab_size: int, field: str = "text",
                    records: int | None = None) -> str:
    """A tokenizer of `vocab_size` tokens trained on the text in `field` of `dataset`'s records, the
    first `records` where given, by the algorithm, normalization and special tokens of `base` (a Hub
    repo or directory: a BPE tokenizer's learns merges, a unigram's pieces), saved at `path`, which it
    returns for `tokenize(path)` and the `lm` and `sft` presets to read. A `vocab_size` smaller than
    the base's alphabet and special tokens, which its algorithm always keeps, is refused, and so is a
    base without a fast tokenizer, which has no algorithm to train."""
    if vocab_size < 1:
        raise ValueError("a trained tokenizer needs a positive vocab_size")
    rows = iter(dataset if records is None else dataset.take(records))

    def texts() -> Iterator[str]:
        for row in rows:
            text = row[field]
            if not isinstance(text, str):
                raise ValueError(f"train_tokenizer reads text from {field!r}, which holds "
                                 f"{type(text).__name__}")
            yield text

    from transformers import PreTrainedTokenizerFast

    learning = load_tokenizer(base)
    if not isinstance(learning, PreTrainedTokenizerFast):
        raise ValueError(f"{base} loads as {type(learning).__name__}; training learns a fast (tokenizers) "
                         "tokenizer's algorithm, so give a base that has one")
    trained = learning.train_new_from_iterator(texts(), vocab_size)
    if len(trained) > vocab_size:
        raise ValueError(f"{base}'s algorithm keeps {len(trained)} tokens of its alphabet and special tokens "
                         f"and those it learned, more than vocab_size={vocab_size}: give at least that many")
    trained.save_pretrained(path)
    return path


HELD_TOKENIZERS = "tokenizer"
"""Where a run keeps the sources its records name the files of, its tokenizer and its media processor's, in
the run's own directory, each under its files' digest (`held_place`)."""

HELD_FILES = "files.json"
"""The file a held tokenizer's directory names its files and their hashes in, written last: a directory that
holds it holds them whole (`dew.inference.tasks.hold_sources`)."""


def held_copy(run: str | None, files: Mapping[str, str] | None, *,
              executable_for: tuple[str, str | None] | None = None) -> str | None:
    """Choose between a held copy and the original source (None). When loading code, authorize
    the run or the source independently. A run's claimed hashes never grant its files trust."""
    from dew.registry import trusts_source

    if run is not None and files is not None and (executable_for is None or trusts_source(run)):
        place = held_place(run, files)
        if (place / HELD_FILES).exists():
            _unlinked(place, files)
            return cached_tokenizer(place, files)
    if executable_for is not None:
        source, revision = executable_for
        if revision is not None and Path(source).is_dir():
            raise ValueError(f"the Hub source {source}@{revision} is distinct from the directory {source}")
        if not trusts_source(source):
            raise ValueError(f"the processor requires code from {source!r}; trust that source to load it")
    return None


def held_place(run: str, files: Mapping[str, str]) -> epath.Path:
    """Where the run in `run` holds the tokenizer whose files hash to `files`: `run/tokenizer/<their
    digest>` (`files_digest`), the place its record names by what the tokenizer is, never by a path a
    record states."""
    return epath.Path(run) / HELD_TOKENIZERS / files_digest(files)


def held_files(run: str, files: Mapping[str, str]) -> tuple[epath.Path, ...]:
    """The files of the copy the run in `run` holds of the source whose files hash to `files` (`held_place`),
    its `HELD_FILES` last, as a release of the run carries them; none where it holds no copy. A path out of
    its directory, or a file a link takes out of it, is refused (`confined_files`, `_unlinked`), as
    `held_copy` refuses it: a run is outside input."""
    place = held_place(run, files)
    if not (place / HELD_FILES).exists():
        return ()
    confined = confined_files(files)
    _unlinked(place, confined)
    return (*(place / path for path in confined), place / HELD_FILES)


def cached_tokenizer(source: epath.Path, files: Mapping[str, str], *, named: str | None = None) -> str:
    """The tokenizer whose `files` stand in `source` (a run's held copy, a local directory or a bucket's,
    or a tokenizer object's saved files) as a directory of this host's cache (`dew._builds.dew_cache_dir`)
    under their digest (`files_digest`), or `named`, a tokenizer object's (`tokenizer_name`), written once,
    whole (`dew._files.staged`), each file checked (`copy_checked`): the one writer of Dew's cache of
    tokenizers."""
    from dew._builds import dew_cache_dir

    local = Path(dew_cache_dir()) / "tokenizers" / (named or files_digest(files))
    if not local.is_dir():
        # Another process caching the same files writes the same bytes; whichever publishes second finds
        # the directory there.
        with staged(local) as building:
            copy_checked(source, epath.Path(building), files)
    return str(local)


def canonical_files(tokenizer: HFTokenizer) -> dict[str, str]:
    """The hashes of `tokenizer`'s files as this host's transformers writes them (`save_pretrained` of the
    tokenizer it loads), each path in its directory: one canonical form, which two copies of one tokenizer
    share whatever bytes each holds, a copy transformers wrote again among them."""
    with tempfile.TemporaryDirectory(prefix="dew-canonical-") as written:
        tokenizer.tokenizer.save_pretrained(written)
        return {str(path.relative_to(written)): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted(Path(written).rglob("*")) if path.is_file()}


def tokenizer_revision(vocabulary: ByteTokenizer | HFTokenizer) -> Mapping[str, object]:
    """The identity a store records of the tokenizer its rows were encoded with (its `tokenizer_revision`):
    its resolution (`dependencies`: a hub name's commit and each file's hash, a directory's files' hashes)
    and, a Hugging Face tokenizer's, its files' canonical form's hashes (`canonical`, `canonical_files`),
    by which `same_tokenizer` knows copies of one tokenizer whose bytes differ."""
    match vocabulary:
        case HFTokenizer():
            return {**vocabulary.dependencies(), "canonical": canonical_files(vocabulary)}
        case _:
            return vocabulary.dependencies()


def same_tokenizer(one: Mapping[str, object], other: Mapping[str, object]) -> bool:
    """Whether two Hugging Face tokenizers' identities (`tokenizer_revision`, each stating its files'
    hashes) name one tokenizer, Dew's one rule of it, for runs and stores alike: their files' hashes alike,
    else their canonical forms alike where both state one. An export always writes a run's tokenizer
    through transformers (`HFTokenizer.save_pretrained`), which writes its tokenizer.json anew, so every
    release's hashes differ from its run's though it is one tokenizer; transformers writes both alike
    again. A store recorded before stores stated a canonical form compares by its hashes alone."""
    canonical = one.get("canonical")
    return one["files"] == other["files"] or (canonical is not None and canonical == other.get("canonical"))


def confined_files(files: Mapping[str, str]) -> dict[str, str]:
    """A record's tokenizer files (each path to its hash) whose paths all stand within the tokenizer's
    directory, a file's (`dew._files.inside`), not a directory's. Any other is refused (ValueError)
    before a file is read or written by it: a saved run's record is outside input, and a path out of the
    directory would copy into, or out of, an unrelated place (`copy_checked`)."""
    for path in files:
        if not inside(path, directory=False):
            raise ValueError(f"a recorded tokenizer file must be a path within its directory, not {path!r}")
    return dict(files)


def _unlinked(held: epath.Path, files: Mapping[str, str]) -> None:
    """Refuse (ValueError) a run's held copy of a source (`held_place`) a file of which a link takes out of
    its directory; a bucket's holds no links."""
    if is_uri(str(held)):
        return
    root = Path(held).resolve()
    for path in files:
        if not Path(held / path).resolve().is_relative_to(root):
            raise ValueError(f"the copy the run holds at {held} links {path} out of its directory")


def copy_checked(source: epath.Path, target: epath.Path, files: Mapping[str, str]) -> None:
    """Each of a source's `files` (a tokenizer's, a media processor's) copied from the directory `source` into
    `target`, each read and checked against its hash before it is written: a path out of the directory
    (`confined_files`), a file missing, or one whose bytes differ, is refused, naming it. The one copier of
    a source's files, into a run (`dew.inference.tasks.hold_sources`) and into this host's cache
    (`cached_tokenizer`)."""
    for path, digest in confined_files(files).items():
        contents = (source / path).read_bytes()
        if hashlib.sha256(contents).hexdigest() != digest:
            raise ValueError(f"the source at {source} differs from its record in {path}")
        (target / path).parent.mkdir(parents=True, exist_ok=True)
        (target / path).write_bytes(contents)


def tokenizer_for(name: str, *, local_files_only: bool = False, files: Mapping[str, str] | None = None,
                  held: str | None = None, subfolder: str | None = None) -> ByteTokenizer | HFTokenizer:
    """Builds the tokenizer `name` asks for.

    `byte` is dew's own utf-8 vocabulary; any other name is the HF tokenizer
    of that repo or local directory. Resolving names here alone keeps a
    training run and an export of what it trained reading one name one way.
    An export passes `local_files_only`, since writing a checkpoint out is no
    reason to reach the hub. A record's `files`, the file hashes it holds, are what the files found must
    hash to (`HFTokenizer.files`), read from the copy the run in `held` holds where it holds one
    (`HFTokenizer.held`).
    """
    if name == "byte":
        return ByteTokenizer()
    code = files is not None and any(path.endswith(".py") for path in files)
    return HFTokenizer(name, local_files_only=local_files_only, files=files, held=held,
                       trust_remote_code=code, subfolder=subfolder)
