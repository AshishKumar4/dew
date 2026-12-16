"""Dataset functions that prepare one kind of record for a model, from the public steps, ending in `batch`.

Each is applied with `pipe`, the same preset for training and validation:
`flowers.pipe(presets.images, 64, batch=16, augment=True)`. Augmentation is
off unless asked for. Fields a preset does not read pass through, stacked,
except where it packs several records into one row.

- `images(ds, size, batch=)` reads `image`, bytes or uint8 [H, W, 3], and
  writes `image`, uint8 [B, size, size, 3];
- `lm(ds, tokenizer, seq_len=, batch=)` reads `text`, a string, and writes
  `text`, int32 [B, seq_len + 1], and its windows' documents as
  `text_coordinates` (`dew.layout.Coordinates`);
- `sft(ds, tokenizer, seq_len=, batch=)` reads `messages`, chat turns, and
  writes the `lm` fields and `text_roles`;
- `clips(ds, seconds, frames=, fps=, size=, batch=)` reads `mp4`, media
  bytes or a path, and writes `video`, uint8 [B, frames, size, size, 3], and
  with `sample_rate=`, `audio`, float32 [B, samples], and `audio_valid`, bool
  [B, samples].
"""

from __future__ import annotations

import dataclasses
from typing import Literal

from dew.data import (
    audio as audio_steps,
    chat,
    images as image_steps,
    text as text_steps,
    video as video_steps,
)
from dew.data.pipeline import (
    PACK_BINS,
    PACK_POLICY,
    Cached,
    Configured,
    Dataset,
    DeviceStep,
    HostStep,
    Limit,
    Pack,
    Pipeline,
    Prefetch,
    RandomStep,
    Repeat,
    Shuffle,
    Slice,
    Windows,
    WorkBalance,
    Workers,
    document_ids,
)
from dew.data.prompts import PROMPT_LONG, PROMPT_PAD
from dew.data.text import SavedTokenizer


def images(dataset: Dataset, size: int, *, batch: int | None,
           augment: bool | image_steps.DeviceAugment | RandomStep | tuple[RandomStep, ...] = False,
           crop_scale: tuple[float, float] = (1.0, 1.0), field: str = "image",
           staging_size: int | None = None, draft: bool = False, rejects: bool = True,
           caption: image_steps.Caption | None = None, cache: str | Cached | None = None,
           records: int | None = None, host: tuple[HostStep, ...] = ()) -> Pipeline:
    """Images in `field` decoded and resized to `size` squares, in batches of `batch`.

    - `augment=True` crops each image of a batch to `crop_scale` of its area, flips and
      colour-jitters it on the accelerator, by a key its record draws (`images.AugmentationKey`),
      so a resumed run augments as the uninterrupted one would; an `images.DeviceAugment(size,
      ...)` value sets those three itself. A random step, or a tuple of them, runs on the host
      right after the resize and the caption instead.
    - `staging_size` resizes to that size instead, for an augmentation that crops to `size`:
      `augment=True` and a `DeviceAugment` do, and host steps return `size` squares, as
      `images.RandomCrop(size)` and `images.RandomResizedCrop(size)` do. With no augmentation it
      is not used. `draft` decodes a JPEG at a reduced scale no smaller than that
      size (`images.DecodeImage(at_least=)`).
    - With `rejects=False`, an image that does not decode stops the run instead of being dropped
      and counted.
    - `caption` (`images.caption(...)`) writes each record's caption after the resize; its class
      names, where it names none, are the source's (`class_names.label` in its metadata), and with
      `templates=` it draws one per record.
    - `cache` (a URL, `Cache` or published `Generation`) holds the decoded and resized images and a
      fixed caption, each input's own whatever order reads it: a shuffle or repeat written
      before the preset reads the cache as it reads the inputs. Drawn captions and augmentation
      run after it.
    - `records` keeps that many prepared records before the batch; `host` steps then read each
      batch on the host, before any step on the accelerator. `batch=None` leaves the records
      unbatched, for corpora mixed or phased and batched after, which no host step or
      accelerator augmentation can then read."""

    device: image_steps.DeviceAugment | None = None
    on_host: tuple[RandomStep, ...] = ()
    if augment is True:
        device = image_steps.DeviceAugment(size, crop_scale=crop_scale, flip=True, jitter=True)
    elif isinstance(augment, image_steps.DeviceAugment):
        device = augment
    elif isinstance(augment, tuple):
        on_host = augment
    elif augment is not False:
        on_host = (augment,)
    staging = size if staging_size is None or (device is None and not on_host) else staging_size
    if size < 1 or staging < size:
        raise ValueError(f"images need a positive size and a staging_size at least that size, not {size} "
                         f"and {staging_size}")
    if device is not None and device.size != size:
        raise ValueError(f"the augmentation crops to {device.size} pixels and the images are {size}; give "
                         "DeviceAugment the preset's size")
    prepared = _decoded_images(dataset, staging, field=field, at_least=staging if draft else None,
                               rejects=rejects)
    drawn = isinstance(caption, image_steps.RandomCaption)
    captioned = None if caption is None else Configured(image_steps.ConfigureCaption(caption), needs=(),
                                                        random=drawn, one_to_one=True)
    if captioned is not None and not drawn:
        prepared = prepared.map(captioned)
    prepared = _cached(prepared, cache)
    if captioned is not None and drawn:
        prepared = prepared.map(captioned)
    if device is not None:
        prepared = prepared.random_map(image_steps.AugmentationKey())
    for step in on_host:
        prepared = prepared.random_map(step)
    return _finished(prepared, batch=batch, records=records, host=host,
                     device=() if device is None else (device,))


def _cached(prepared: Dataset, cache: str | Cached | None) -> Dataset:
    """`prepared` through `cache` where one is given (`Dataset.cache`), which holds what its fixed
    steps make of each input."""
    return prepared if cache is None else prepared.cache(cache)


def _finished(prepared: Dataset, *, batch: int | None, records: int | None, host: tuple[HostStep, ...],
              device: tuple[DeviceStep, ...] = (), balance: WorkBalance | None = None) -> Pipeline:
    """`prepared` cut to `records` where given, in batches of `batch` (each step's rows dealt among its
    microbatches by their work where `balance` says how), read by the `host` steps and
    then the `device` steps, in that order (a device step runs in the compiled step, after every
    host step). Every preset ends through it. `batch=None` leaves the rows unbatched, for a mix or
    phases of laid-out corpora batched after (`mix(...).batch(n)`), which host steps can't read."""
    kept = prepared if records is None else prepared.take(records)
    if batch is None:
        if host or device or balance is not None:
            raise ValueError("host and device steps read batches, and a balance deals a batch's rows; give "
                             "batch=, or map and balance them at the batch after")
        return kept._chain()
    batched = kept.batch(batch, balance=balance)
    return batched.map(*host, *device) if host or device else batched


def lm(dataset: Dataset, tokenizer: str | SavedTokenizer | None, *, seq_len: int, batch: int | None,
       field: str = "text", eos: bool | None = None,
       pack: Literal["first-fit", "best-fit", "concat"] | None = PACK_POLICY, bins: int = PACK_BINS,
       segments: int | None = None, stride: int | None = None, cache: str | Cached | None = None,
       records: int | None = None, host: tuple[HostStep, ...] = (), numbered: bool = False,
       balance: WorkBalance | None = None) -> Pipeline:
    """Documents in `field` tokenized, ended by the tokenizer's EOS where it has one (`eos=True`
    always, `False` never), cut into pieces that keep every next-token target, and packed into
    rows of `seq_len + 1` tokens (the last a target) by `pack`, first-fit with `bins` open rows,
    best-fit, or concatenated, `segments` documents at most a row (`segments=1`: one a row, the rest
    padding, a padded run's rows), each row naming its documents where `numbered` (`Pack.numbered`, as a
    refinement term reads them), in batches of `batch` rows, each step's rows dealt among its microbatches by
    their attention work where `balance` says how (`WorkBalance`) (`records` and `host` as `images` takes
    them). `pack=None` joins the documents into one stream of tokens instead and cuts it into
    windows `stride` apart (`windows`), which carry no document coordinates. With
    `tokenizer=None` the documents are token ids already, under "text", such as a token store's,
    whose windows a store reads by index (`TokenFiles(url).pipe(presets.lm, None, seq_len=512,
    batch=8, pack=None)`); a store packed must state where its documents end. `cache` holds the
    tokenized documents, as `images` holds its images: packed first-fit or best-fit, cut into the
    pieces a row holds, so the cache is `seq_len`'s alone; concatenated or cut into windows, whole.
    A generation published from the preset's own unbatched first-fit rows (`publish`) reads its
    packing plan in place of the pack, the rows ordered after the preset. `batch=None` leaves the
    rows unbatched, for corpora each laid out alone and then mixed or phased (`phases`), batched
    after."""

    if pack is not None and stride is not None:
        raise ValueError("stride places fixed windows, pack=None; a pack lays documents out whole")
    if (segments is not None or numbered) and pack is None:
        raise ValueError("segments and numbered say what a pack lays in a row; pack=None lays no document "
                         "whole")
    documents = dataset if tokenizer is None else dataset.map(text_steps.tokenize(tokenizer, field=field,
                                                                                  eos=eos))
    if pack is None:
        windows = _cached(documents, cache).windows(seq_len, stride=stride)
    else:
        laid = Pack(seq_len + 1, bins=bins, policy=pack, segments=segments, numbered=numbered)
        windows = _next_token_windows(documents, laid, cache=cache)
    return _finished(windows, batch=batch, records=records, host=host, balance=balance)


def token_windows(dataset: Dataset, *, seq_len: int, batch: int | None, stride: int | None = None,
                  records: int | None = None, host: tuple[HostStep, ...] = ()) -> Pipeline:
    """A token store's stream of tokens (`TokenFiles`) cut into windows of `seq_len` inputs and their
    targets, `stride` apart (`seq_len` where None), read by index: each window a record of the
    store's, whose rows and valid targets it states, in batches of `batch` (`batch=None`, `records`
    and `host` as `images` takes them). A shuffle, repeat or take written before it orders and
    selects the windows. A store holds one split: validation tokens are a store of their own, its
    `TokenFiles(url)` through the preset as well."""
    from dew.data.sources.tokens import TokenFiles

    chain = dataset._chain()
    store = chain.source
    if not isinstance(store, TokenFiles):
        raise ValueError(f"token_windows reads a token store's stream (TokenFiles), not "
                         f"{type(store).__name__}")
    # Views order and select the windows; prefetch and workers say how they're read.
    views = (Shuffle, Repeat, Slice, Limit, Prefetch, Workers)
    stages = [type(stage).__name__ for stage in chain.stages if not isinstance(stage, views)]
    if stages:
        raise ValueError(f"token_windows orders the windows of {store.describe()}, which {stages} would "
                         "change first; pipe the store itself, a shuffle, repeat or take of it at most")
    # Windows written first on the store read its stream by index; the views then order them.
    windows = dataclasses.replace(chain, stages=(Windows(seq_len, stride=stride), *chain.stages))
    return _finished(windows, batch=batch, records=records, host=host)


def sft(dataset: Dataset, tokenizer: str | SavedTokenizer, *, seq_len: int, batch: int | None,
        messages: str = "messages", long: Literal["chunk", "truncate", "drop"] = "chunk",
        pack: Literal["first-fit", "best-fit", "concat"] = PACK_POLICY, bins: int = PACK_BINS,
        segments: int | None = None, cache: str | Cached | None = None, records: int | None = None,
        host: tuple[HostStep, ...] = (), numbered: bool = False,
        balance: WorkBalance | None = None) -> Pipeline:
    """Conversations in `messages` rendered through the tokenizer's chat
    template, each token's speaker kept beside it for an assistant-only loss,
    and packed into rows of `seq_len + 1` tokens by `pack`, as `lm` packs (`segments` conversations at
    most a row, each row naming its conversations where `numbered`, as `lm` takes them), in batches of
    `batch` rows (`batch=None`, `records` and `host` as
    `images` takes them). A conversation longer than a row is cut into pieces that keep
    every turn (`long="chunk"`), cut at its end (`"truncate"`), or dropped
    and counted (`"drop"`). `cache` holds the rendered conversations so cut or fitted, as `lm` holds
    its documents, so the cache is that `seq_len`'s and `long`'s alone."""

    rendered = dataset.map(chat.template(tokenizer, messages=messages))
    packing = Pack(seq_len + 1, _CHAT_FIELDS, bins=bins, policy=pack, segments=segments, numbered=numbered)
    windows = _conversation_windows(rendered, packing, long=long, cache=cache)
    return _finished(windows, batch=batch, records=records, host=host, balance=balance)


_CHAT_FIELDS = ("text", chat.ROLES_KEY)
"""The per-token fields a rendered conversation packs: its ids and each one's speaker."""


def _next_token_windows(documents: Dataset, pack: Pack, *, cache: str | Cached | None = None) -> Pipeline:
    """Token documents packed by `pack` with every cut through one overlapping by one token, so each
    token's next-token target stays in one piece: a fitting pack's documents are cut into pieces of
    its length first, and a concatenating pack overlaps the cuts it makes itself (`Pack.overlap`).
    `cache` holds the documents so cut, before the pack, where a published generation's packing
    plan takes the pack's place. `lm` and `sft`'s conversations cut into pieces prepare text
    through it."""
    if pack.policy == "concat":
        return _cached(_numbered(documents, pack), cache)._then(dataclasses.replace(pack, overlap=1))
    pieces = documents.flat_map(text_steps.Chunks(pack.seq_len, fields=pack.fields, overlap=1))
    return _cached(_numbered(pieces, pack), cache)._then(pack)


def _numbered(documents: Dataset, pack: Pack) -> Dataset:
    """`documents` each stamped with its source position as its id where `pack` numbers them
    (`Pack.numbered`, `document_ids`): a piece cut of a document shares the document's, however cached or
    shuffled. The stamp is the cached prefix's last step, so a generation published from the chain holds
    the ids, and its pack follows the cache directly, a published plan standing in for it, as any read of
    the chain through the generation reads it."""
    if not pack.numbered:
        return documents
    return documents.map_with_index(document_ids, identity="dew.document_ids@1")


def _conversation_windows(rendered: Dataset, pack: Pack, *, long: Literal["truncate", "drop", "chunk"],
                          cache: str | Cached | None = None) -> Pipeline:
    """Rendered conversations (`chat.template`) packed by `pack` with their speakers: one longer
    than a window cut at its end, dropped and counted, or cut into pieces (`_next_token_windows`),
    as `long` says (`sft`)."""
    if long == "chunk":
        return _next_token_windows(rendered, pack, cache=cache)
    fitted = chat.fit_length(pack.seq_len, long=long)
    # A concatenating pack cuts conversations where its rows end, so its cuts overlap by one token too.
    pack = dataclasses.replace(pack, overlap=1) if pack.policy == "concat" else pack
    fitting = rendered.filter_map(fitted) if long == "drop" else rendered.map(fitted)
    return _cached(_numbered(fitting, pack), cache)._then(pack)


def prompts(dataset: Dataset, tokenizer: str | SavedTokenizer, *, max_prompt_len: int, batch: int | None,
            pad_id: int = PROMPT_PAD, long: Literal["drop", "truncate"] = PROMPT_LONG,
            thinking: bool | None = None,
            reward_bytes: int | None = None, cache: str | Cached | None = None, records: int | None = None,
            host: tuple[HostStep, ...] = ()) -> Pipeline:
    """Prompt rows (verl's columns: "prompt", "data_source", "ground_truth", ...) rendered to
    `max_prompt_len` left-padded ids, keeping a longer prompt's tail, or dropping it (`long="drop"`),
    with their reward columns padded to `reward_bytes`, in batches of `batch` (`batch=None`,
    `records` and `host` as `images` takes them). Without `reward_bytes`, a memory read measures
    it over each store, the widest reward string it holds, so every row fits whole; another read
    needs it given, or stated by the store's metadata. `cache` holds the rendered prompts, as
    `images` holds its images."""
    rendered = _rendered_prompts(dataset, tokenizer, max_prompt_len, pad_id=pad_id, long=long,
                                 thinking=thinking, reward_bytes=reward_bytes)
    return _finished(_cached(rendered, cache), batch=batch, records=records, host=host)


def _rendered_prompts(dataset: Dataset, tokenizer: str | SavedTokenizer, max_prompt_len: int, *,
                      pad_id: int, long: Literal["drop", "truncate"], thinking: bool | None,
                      reward_bytes: int | None) -> Pipeline:
    """Prompt rows rendered with their reward columns `reward_bytes` wide, or as wide as measured over
    each store (`prompts`)."""
    from dew.data.prompts import RewardWidth
    from dew.data.steps.chat import ConfigurePrompt
    from dew.data.text import tokenizer_name

    configure = ConfigurePrompt(tokenizer_name(tokenizer), max_prompt_len, pad_id, long, thinking)
    if reward_bytes is not None:
        return dataset.filter_map(configure({"reward_bytes": reward_bytes}))
    return dataset.map(Configured(configure, needs=("reward_bytes",), measures=RewardWidth()))


def preferences(dataset: Dataset, *, seq_len: int, batch: int | None, share: bool = True,
                segments: int | None = None, pairs: int = 1, pad_id: int = 0, bins: int = PACK_BINS,
                cache: str | Cached | None = None, records: int | None = None,
                host: tuple[HostStep, ...] = ()) -> Pipeline:
    """Preference pairs of token ids, chosen and rejected, each half at most `seq_len` tokens with its
    completion's mask, each pair one document, with `share` its halves' shared prompt once
    (`preferences.PreferencePair`), packed first-fit with `bins` open windows, `pairs` at most a window,
    into windows of `2 * pairs * seq_len - 2` inputs and a tail of each half's final id
    (`preferences.PreferenceWindows`, `window_shape`), a final a target no input reads, so a pair of two
    full halves reads as a pair a row does, in batches of `batch` windows (`batch=None`, `records`,
    `host` and `cache` as `images` takes them). A run whose model draws dropout in training lays its
    halves whole (`share=False`, `TokenScorer.shares_prefixes`). `segments=1`, for a model that reads one
    document a row, lays each pair a record, its halves each in a window of `seq_len` on an axis of the
    pair's (`preferences.PreferencePair`, main's pair a row), so whatever deals a batch's rows deals whole
    pairs, in batches of
    `batch` pairs. Every window's padding is `pad_id`, the id the model reads where its pairs leave slots
    empty. No tokenizer: a pair of raw text is tokenized by a step before it."""
    from dew.data.preferences import (
        PreferencePair,
        PreferenceWindows,
        pack_of,
        window_documents,
        window_shape,
    )

    if segments == 1:
        laid = _cached(dataset.map(PreferencePair(seq_len, pad_id=pad_id)), cache)
        return _finished(laid, batch=batch, records=records, host=host)
    laid = _cached(dataset.map(PreferencePair(seq_len, packed=True, share=share)), cache)
    inputs, finals = window_shape(seq_len, pairs=pairs)
    packed = laid._then(pack_of(inputs, finals, bins=bins))
    return _finished(packed.map(PreferenceWindows(inputs, finals, window_documents(pairs=pairs), share,
                                                  pad_id)),
                     batch=batch, records=records, host=host)


def canvas(dataset: Dataset, tokenizer: str | SavedTokenizer, *, prompt_length: int,
           canvas_size: int, batch: int | None, canvases: int = 1, pad_id: int = 0,
           messages: str = "messages", cache: str | Cached | None = None, records: int | None = None,
           host: tuple[HostStep, ...] = ()) -> Pipeline:
    """Conversations in `messages` rendered through the tokenizer's chat template, then each
    assistant turn one row of a block-diffusion objective (`ResponseCanvases`): what comes before
    it in `prompt_length` tokens, padded with `pad_id`, and its response in `canvases` canvases of
    `canvas_size`, the tokenizer's EOS filling the rest of its last canvas and `pad_id` the canvases
    after it; a longer prompt or response keeps its first tokens. Never packed, in batches of
    `batch` (`batch=None`, `records`, `host` and `cache` as `images` takes them). A tokenizer with
    no EOS cannot fill a canvas, and is refused."""
    from dew.data.steps.chat import ResponseCanvases

    renderer = chat.template(tokenizer, messages=messages)
    eos = renderer.vocabulary.eos_id
    if eos is None:
        raise ValueError(f"tokenizer {renderer.tokenizer!r} declares no eos token to end a response's canvas")
    layout = ResponseCanvases(prompt_length, canvas_size, canvases, eos, pad_id)
    return _finished(_cached(dataset.map(renderer).flat_map(layout), cache), batch=batch, records=records,
                     host=host)


def clips(dataset: Dataset, seconds: float, *, frames: int, fps: float, size: int, batch: int | None,
          sample_rate: int | None = None, margin: float = 0.0, context: float = 0.0,
          missing: Literal["silence", "reject"] = "silence", rejects: bool = True, records: int | None = None,
          host: tuple[HostStep, ...] = ()) -> Pipeline:
    """Windows of `seconds` drawn from the media in `mp4`, each record's own
    on every read and resume (`video.PickClip`), as `frames` frames at `fps`
    fitted into `size` squares, in batches of `batch`. With `sample_rate`,
    the window's sound beside them, mono at that rate, filled with silence
    marked invalid where the media has none (`audio.DecodeAudio`), or with
    `missing="reject"` dropped. Media shorter than the window, or that does not decode, is
    counted and dropped, or with `rejects=False` stops the run. A window is drawn `margin`
    seconds clear of the media's ends, and its sound is `context` seconds wider on each side. The
    media and its window are read here and leave the record. `batch=None`, `records` and `host` as
    `images` takes them."""

    windows = _clips(dataset, seconds, frames=frames, fps=fps, size=size, margin=margin,
                     sample_rate=sample_rate, context=context, missing=missing, rejects=rejects)
    return _finished(windows, batch=batch, records=records, host=host)


def video(dataset: Dataset, seconds: float, *, frames: int, fps: float, size: int, batch: int | None,
          caption: str = "", extensions: tuple[str, ...] = (".mp4", ".avi", ".mov", ".webm"),
          sample_rate: int | None = None, margin: float = 0.0, context: float = 0.0,
          missing: Literal["silence", "reject"] = "silence", rejects: bool = True, records: int | None = None,
          host: tuple[HostStep, ...] = ()) -> Pipeline:
    """A listing of media files (`Files(url, format="files")`, cut to those whose name ends in one
    of `extensions`), or rows with a `path` or `video_path`, each read as `clips` reads its media,
    with its caption, `caption` where it states none. The other settings are `clips`'."""
    from dew.data.sources.files import Files

    chain = dataset._chain()
    if isinstance(chain.source, Files) and chain.source.kind == "files":
        chain = dataclasses.replace(chain, source=video_steps.media(chain.source, extensions))
    listed = chain.map(video_steps.Row(caption))
    return clips(listed, seconds, frames=frames, fps=fps, size=size, batch=batch, sample_rate=sample_rate,
                 margin=margin, context=context, missing=missing, rejects=rejects, records=records, host=host)


def _decoded_images(rows: Dataset, size: int, *, field: str = "image", at_least: int | None = None,
                    rejects: bool = True) -> Pipeline:
    """The images in `field` decoded, reduced no further than `at_least` pixels where given, and
    resized to `size` squares. With `rejects` an image that does not decode is dropped and counted,
    else it stops the run (`images`)."""
    decode = image_steps.DecodeImage(field, at_least=at_least, rejects=rejects)
    return (rows.filter_map(decode) if rejects else rows.map(decode)).map(image_steps.Resize(size))


def _clips(media: Dataset, seconds: float, *, frames: int, fps: float, size: int, margin: float = 0.0,
           sample_rate: int | None = None, context: float = 0.0, missing: Literal["reject", "silence"],
           rejects: bool = True) -> Pipeline:
    """Windows of `seconds` drawn `margin` clear of the media's ends in `mp4`, each record's own on
    every read and resume, as `frames` frames at `fps` in `size` squares, and with `sample_rate`
    the window's sound `context` seconds wider (`missing` says what media without sound gives).
    The media and its window leave the record. With `rejects` media too short or that does not
    decode is dropped and counted, else it stops the run (`clips`)."""
    pick = video_steps.PickClip(seconds, margin=margin, rejects=rejects)
    decoders: list[video_steps.DecodeVideo | audio_steps.DecodeAudio] = [
        video_steps.DecodeVideo(frames, fps=fps, size=size, rejects=rejects)]
    if sample_rate is not None:
        decoders.append(audio_steps.DecodeAudio(sample_rate, context=context, missing=missing,
                                                rejects=rejects))
    picked = media.random_filter_map(pick) if rejects else media.random_map(pick)
    decoded = picked.filter_map(*decoders) if rejects else picked.map(*decoders)
    return decoded.remove_columns("mp4", "clip")
