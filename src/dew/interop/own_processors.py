"""What the processors Dew runs itself share (`dew.interop.processors.OWN_PROCESSORS`): a call's text rows
and raw images read, its rows padded into fields, and what the source's tokenizer does alone."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Unpack

import numpy as np

from dew import _records
from dew._records import JSON
from dew.interop.processors import (
    HostMedia,
    MediaInput,
    ProcessorCall,
    as_host_media,
    chat_images,
    hosts,
    is_image_collection,
)
from dew.nn.inputs import pad_token_rows

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

URL_BYTES = 64 * 2**20
"""The most bytes an image a URL names is read to (`opened`), as Dew's url fetch reads one (`Fetch`)."""
URL_SECONDS = 60.0
"""The time an image a URL names is read within, from connecting to its last byte (`bounded_read`)."""


def inline_bytes(image: str) -> bytes:
    """The bytes an image string carries inline: base64, bare or a `data:` URL's payload, which a comma ends
    the header of. A ValueError for a URL of no payload, or a character base64 has none of."""
    import base64

    header, comma, payload = image.partition(",") if image.startswith("data:") else ("", ",", image)
    if not comma:
        raise ValueError(f"a data URL holds its bytes past a comma, and {header[:64]!r} holds none")
    return base64.b64decode(payload, validate=True)


def opened(image: str | Path | bytes | bytearray, *, url_bytes: int = URL_BYTES):
    """An encoded image as PIL opens it, in its own mode, from each form transformers' `load_image` reads:
    a URL's bytes fetched within a deadline and a size (`URL_SECONDS`, `URL_BYTES`, `bounded_read`), a
    file's path, a base64 string or data URI
    (`data:image/...;base64,...`) decoded, and bytes as given."""
    import io
    import os

    from PIL import Image

    if isinstance(image, str) and image.startswith(("http://", "https://")):
        from dew.data.sources.urls import bounded_read

        status, payload = bounded_read(image, url_bytes + 1, URL_SECONDS, web_only=True)
        if not 200 <= status < 300:
            raise ValueError(f"the image at {image} answered HTTP {status}")
        if len(payload) > url_bytes:
            raise ValueError(f"the image at {image} is past {url_bytes} bytes")
        image = payload
    elif isinstance(image, str) and (image.startswith("data:image/") or not os.path.isfile(image)):
        # Inline before any path probe (a long data URI is no path, `os.path.isfile` False where
        # `Path.is_file` raises), decoded as transformers' `base64.decodebytes` decodes one: line-wrapped
        # base64 too, any other character refused.
        try:
            image = inline_bytes("".join(image.split()))
        except ValueError as error:
            raise ValueError(f"an image string is a URL, a file's path, base64 or a data URI: {image[:64]!r}"
                             ) from error
    return Image.open(io.BytesIO(image) if isinstance(image, bytes | bytearray) else Path(image))


class OwnProcessor(ABC):
    """A processor of text and raw images Dew runs from a source's tokenizer and config (a
    `HostProcessor`). A subclass's call makes a source's fields of what `asked` reads."""

    source: ClassVar[str]
    """The source's name, as a refusal says it."""
    others: ClassVar[str] = ""
    """What a refusal adds of media this processor does not read, where the model takes them processed."""

    def __init__(self, tokenizer: PreTrainedTokenizerBase) -> None:
        self.tokenizer = tokenizer

    @abstractmethod
    def __call__(self, *, images: HostMedia | None = None,
                 **kwargs: Unpack[ProcessorCall]) -> dict[str, np.ndarray]: ...

    def token(self, token_id: int, name: str) -> str:
        """The tokenizer's text of `token_id`, which the config states as `name`."""
        held = self.tokenizer.convert_ids_to_tokens(token_id)
        if not isinstance(held, str):
            raise TypeError(f"the tokenizer reads {name} {token_id} as {held!r}, not one token")
        return held

    def asked(self, images: HostMedia | None, kwargs: ProcessorCall) -> tuple[list[str], list[MediaInput]]:
        """A call's text rows and its images, one encoded as a path, a URL, base64 or bytes opened
        (`opened`); a call for another medium, or for tensors but NumPy's, is refused."""
        text = kwargs.get("text")
        if text is None or {"audio", "videos", "video_metadata"} & kwargs.keys() \
                or kwargs.get("return_tensors", "np") != "np":
            raise ValueError(f"{self.source}'s processor here reads text and raw images into NumPy fields"
                             + self.others)
        given = [] if images is None else images if is_image_collection(images) else [images]
        return [text] if isinstance(text, str) else list(text), [
            opened(image) if isinstance(image, str | Path | bytes | bytearray) else image for image in given]

    def fields(self, rows: Sequence[Sequence[int]], patches: Sequence[np.ndarray],
               grids: Sequence[tuple[int, int, int]]) -> dict[str, np.ndarray]:
        """The model's fields of token `rows`, padded as the tokenizer pads, and of the images' `patches`
        and `grids`, none where no image is given."""
        pad, side = self.tokenizer.pad_token_id, "left" if self.tokenizer.padding_side == "left" else "right"
        pad_id = 0 if pad is None else _records.integer(pad, "pad_token_id")
        padded, valid = pad_token_rows(rows, pad_id=pad_id, padding_side=side)
        fields = {"input_ids": padded, **valid}
        if patches:
            fields.update(pixel_values=np.concatenate(patches), image_grid_thw=np.asarray(grids, np.int64))
        return fields

    def apply_chat_template(self, conversation: Sequence[Mapping[str, object]],
                            **kwargs: JSON) -> str | Sequence[int] | Mapping[str, object]:
        """The tokenizer's template over `conversation`; asked for its tokens as named fields (`tokenize`,
        `return_dict`), the template's text and its image parts' images (`chat_images`) through this
        processor's own call, as a release's processor reads a chat."""
        if not hosts(self.tokenizer):
            raise TypeError(f"{self.source}'s tokenizer lacks a host processor operation")
        if not (kwargs.get("tokenize") and kwargs.get("return_dict")):
            return self.tokenizer.apply_chat_template(conversation, **kwargs)
        options = {key: value for key, value in kwargs.items()
                   if key not in ("tokenize", "return_dict", "return_tensors")}
        text = self.tokenizer.apply_chat_template(conversation, tokenize=False, **options)
        if not isinstance(text, str):
            raise TypeError(f"{self.source}'s chat template must render text")
        return self(text=text, images=as_host_media(chat_images(conversation, type(self).__name__)),
                    return_tensors=_records.text(kwargs.get("return_tensors", "np"), "return_tensors"))

    def batch_decode(self, sequences: list[list[int]], *, skip_special_tokens: bool) -> list[str]:
        return self.tokenizer.batch_decode(sequences, skip_special_tokens=skip_special_tokens)

    def save_pretrained(self, save_directory: str) -> None:
        # A release's own processor files, where it ships any, are its source's; the tokenizer's go here.
        self.tokenizer.save_pretrained(save_directory)
