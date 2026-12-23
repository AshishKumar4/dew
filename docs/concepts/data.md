# Training data

A `Dataset` is one chain: a source, the steps that read its records, and a preset that ends in batches. `Trainer.fit` compiles it into a `Loader`, and a custom loader uses `compile` directly. Both use Grain for ordering, batching, workers and iterator state. [The data design](../design/data.md) is the full account.

For a named text corpus, a source and the `lm` preset download and prepare what the read needs:

```python
from dew.data import Hub, presets

train, val = Hub("winglian/tiny-shakespeare").holdout(0.01)
data = train.shuffle(seed=0).repeat().pipe(presets.lm, "byte", seq_len=64, batch=8)
held = val.pipe(presets.lm, "byte", seq_len=64, batch=8)
```

`presets.lm` tokenizes each document, ends it with the tokenizer's EOS where it has one, and packs whole documents into rows of `seq_len + 1` tokens. `holdout(0.01)` holds out 1% of document identities before tokenization; the remaining documents train, and every held-out document belongs only to validation. Both parts take the same preset, and only the training part shuffles and repeats. A Hub source pins a revision with `Hub(repo, revision=...)` and a TFDS one a version with `TFDS(name, version=...)`; other stores are read with `Files()`.

## A small in-memory dataset

This example needs NumPy and an installed Dew checkout. It downloads nothing.

```python
import numpy as np

from dew.data import Memory
from dew.data.compile import compile
from dew.data.dataset import DataPartition

x = np.arange(32, dtype=np.float32).reshape(16, 2)
y = x.sum(axis=1, keepdims=True)
train = Memory({"features": x, "target": y}).shuffle(seed=0).repeat().batch(8)
held = Memory({"features": x[:8], "target": y[:8]}).batch(8)
data = compile(train, validation=held)
stream = data.train(DataPartition())
try:
    first = next(stream)
    print({name: value.shape for name, value in first.items()})
finally:
    stream.close()
```

A source can hold column arrays or a sequence of record dictionaries. `shuffle(seed=0)` draws a new order for every epoch of the `repeat`. Validation reads its own records once in order; a real validation split should be disjoint from training. Its final batch repeats rows to fill the shape and marks those repeats with `valid_rows=False`. Objectives and metrics leave them out.

`Loader.train(partition)` and `Loader.val(partition)` each open a fresh iterator. Close the iterator after use, never the shared dataset. `Trainer.fit` closes the iterators it opens after success or failure.

## Presets and fields

A preset is a plain function from a dataset and its settings to a dataset, applied with `pipe`, the same preset for training and validation. Each ends in `batch`, so its result goes straight to `fit`, and `show()` lists the steps it expanded to. Presets live in `dew.data.presets`.

| Preset, or chain | Fields after batching |
|---|---|
| A source and `batch(n)` | The source's fields, with numeric values in JAX's configured widths |
| `lm` | `text`, int32 `[B, seq_len + 1]`; packing adds `text_coordinates` |
| `lm` with a prefix run (`LMObjective(prefix=...)`) | `text_block_groups`, int32 `[B, seq_len + 1]`: the blocks a prefix run reads whole, -1 outside any |
| `sft` | Packed `text`, `text_coordinates` and aligned `text_roles` |
| `canvas` | One row per assistant turn: `text`, int32 `[B, prompt_length + canvases * canvas_size]`, and `canvas_mask` |
| `prompts` | Left-padded prompt IDs, prompt lengths and fixed-width reward metadata |
| `preferences` | Windows of packed pairs: `input_ids`, `completion_mask` and each token's pair and half, `[B, 2 * seq_len]`, each half's final id in a tail |
| `images` | RGB uint8 `image`, `[B, size, size, 3]`, and the source's other fields, such as `label` |
| `clips` | Uint8 `video`, `[B, frames, size, size, 3]`, and audio features |
| `Decisions` | The objective's encoded question rows |

A preset holds its transform choices. How the chain is read and run belongs to the chain: `read(...)`, `workers(n)`, `threads(n)` and `prefetch(n)`.

## Sources and read modes

All stored locations are URLs. Plain paths and `file://` select local files; schemes such as `gs://`, `s3://`, `hf://` and named storage profiles select their filesystem. Filesystem options belong to the source or store, not to a second loader implementation.

| Source | Memory | Indexed | Streamed |
|---|---|---|---|
| `Memory` records or columns | Materialize records | Direct random access | A physical shard manifest |
| JSONL or text `Files` | Read the source | Producer offset index, or explicit provisioning | Newline-aligned byte ranges |
| CSV `Files` (fields within `csv.field_size_limit`) | Read the source | Parse-aware offset index | Whole files |
| Parquet or Arrow `Files` | Read the selected records | Footer row groups | Physical row groups |
| Produced ArrayRecord tokens | Materialize records | Producer length index | Physical shards |
| `Hub` | Prepared Arrow | Prepared Arrow | Hub Parquet shards |
| `TFDS` | Prepared ArrayRecords | Prepared ArrayRecords | Prepared shard ranges |
| PyTorch datasets (`from_torch`) | Map-style samples | Map-style samples | Refused |

`read="memory"` explicitly runs deterministic transforms, filtering, expansion and packing over the whole source before training. It keeps a dense record order and the global position contract. Use it for small data.

`read="indexed"` requires an index that already exists. `read="streamed"` reads physical shards without a whole-store pass. The chosen mode applies to every source, including validation and all mixture leaves. Unsupported modes are refused before a reader opens.

A chain that states no read (`read(...)`) lets its sources choose: memory for records held in memory, indexed for a store that reads by index, streamed otherwise, and a mixture the least eager of its corpora's choices.

`Trainer.fit` provisions what its read needs, as Hugging Face `datasets` downloads on `load_dataset`: it prepares TFDS, a Hub Arrow cache or an offset index, logging the artifacts it prepares. Preparing can download data and take a long time. `compile`'s default, `provision=False`, instead raises an error naming the missing artifact.

A `Hub` source keeps, with the Hub offline (`HF_HUB_OFFLINE=1`), what an online read pinned: every answer it takes from the Hub (the commit a revision names, the commit's files, its Parquet conversion, each file's size and content hash) is recorded under Dew's cache (`$XDG_CACHE_HOME/dew/hub`, or `DEW_HUB_ANSWERS`), and offline the source reads those answers. A split prepared as Arrow online then reads offline from the cache `datasets` prepared at that commit, and a streamed split's shards keep the identity a compiled cache is keyed by. Shard bytes are not recorded: a streamed read that compiles no cache still needs the Hub. Offline nothing can be provisioned, and a source never read online raises the Hub's offline error. Streamed Hub shards are identified by their size and content hash, so caches compiled before Dew recorded them compile once more.

For example, a prepared image source is:

```python
from dew.data import TFDS, images, presets

train, val = TFDS("oxford_flowers102", path="data/oxford_flowers102/2.1.1").holdout(split="validation")
caption = images.caption("a photo of a {label}")
data = train.shuffle(seed=0).repeat().pipe(presets.images, 128, batch=32, augment=True, caption=caption)
held = val.pipe(presets.images, 128, batch=32, caption=caption)
```

A named Hub source takes `repo`, `config`, `revision`, `split` and `cache_dir`. A direct Parquet URL uses `Files`. For a large corpus, prepare the source separately or use its streamed Parquet files.

## Validation and branches

`holdout(records=N)` reserves the first N source records, which it reads by index: a memory or indexed read. `holdout(f)` splits by immutable record identity as each record is read, so it also streams, and its validation pass reads every record to find its own. `holdout(split="validation")` opens the source's named split. A second dataset of your own is also valid validation.

Steps written before `holdout` are shared by both parts. Random crop, flip and jitter belong to training (`augment=True` on its preset); evaluation resizes the full image. A custom chain spells out the branches:

```python
import numpy as np
from dew.data import Memory
from dew.data.compile import compile

records = [{"x": np.float32(index)} for index in range(24)]
train = Memory(records[8:]).shuffle(7).repeat().batch(4)
held = Memory(records[:8]).batch(4)
data = compile(train, validation=held, seed=7)
```

`holdout` keeps the steps written before it on both parts, so write shared deterministic preparation before the split and add `shuffle`, `repeat` and augmentation only to the training part: validation is then finite and unaugmented. `records=N` on a preset caps the accepted records a part reads, before the share cut. A training rejection is dropped before mixtures are weighted; attempted, accepted, truncated and rejected records are counted per corpus.

`map(step)` after `batch` runs in the training process after batching and workers. It forwards position and ownership. Steps on only one branch affect that branch; `compile(..., host=(step,))` applies a common host step to both branches.

For conditional image training, `Trainer.fit` compiles the chain with the objective's own stages (`objective.data()`), and a diffusion objective's encode the captions for its conditions and keep them beside as host text (`EncodeCaptions(keep=CAPTIONS)`), where metrics and rewards read them with their own tokenizer (`CLIPScore` with CLIP's): the prefetcher places only the fields a device holds.

## Text, chat and packing

`presets.lm` tokenizes raw text, or reads a produced token store's ids with `tokenizer=None`. `pack="first-fit"`, the default, places documents in padded windows of `seq_len + 1` IDs, a document longer than a window cut into window-long pieces first; `"concat"` concatenates and splits them, and `pack=None` cuts one stream of tokens into fixed windows with one overlap token. A packed batch carries `text_coordinates`, a `dew.layout.Coordinates` pytree built on the host. Its `.segments` array stops attention and target scoring at document boundaries, and its `.positions` array restarts within each document. Its static `.max_segments` is the most documents a window of the run holds: as many as the packing plan or the memory read placed in one, or a streamed pack's `segments`, or else its window length; a flash kernel's work follows it (performance.md). Record-level transforms before batching still read `text_segment_ids` and `text_positions`.

`presets.sft` renders conversations with the tokenizer's chat template. By default it keeps an over-length conversation as chunks, every turn kept; `long="truncate"` keeps its first window, and `long="drop"` rejects it, counted under its reason. It emits role IDs for every token. The objective chooses the loss role, for example `LMObjective(..., loss_role=Role.ASSISTANT)`.

`presets.canvas` renders the same way for `BlockDiffusionObjective`, which splits every row at its prompt length, so nothing is packed: each assistant turn is one row, the conversation before it padded to `prompt_length` and the turn on whole canvases, EOS closing the last one. A longer prompt or turn keeps its head, as Google's reference cuts both.

`presets.prompts` keeps an over-length prompt's tail by default, its last `max_prompt_len` ids. `long="drop"` rejects it instead, counted as a rejection under its reason (`over_length`). `presets.preferences` refuses an over-length completion rather than cutting away its supervision.

To produce token records, export a deterministic prefix. This example downloads nothing:

```python
import tempfile

from dew.data import Memory, presets, text
from dew.data.compile import compile
from dew.data.dataset import DataPartition
from dew.data.sources import TokenFiles

documents = Memory([{"text": "one document " * 40}, {"text": "another document " * 40}])
token_store = tempfile.mkdtemp(prefix="dew-tokens-")
text.export_tokens(documents, token_store, "byte")
data = compile(TokenFiles(token_store).pipe(presets.lm, None, seq_len=32, batch=4))
stream = data.train(DataPartition())
try:
    packed = next(stream)
    print(packed["text_coordinates"].segments[0])
    print(packed["text_coordinates"].positions[0])
finally:
    stream.close()
```

Use a fresh output directory: exports commit immutable shards and a manifest, and refuse an existing publication. Export validation to a second URL and read it as a second `TokenFiles` source. A store's tokenizer, dtype and document boundaries come from its producer metadata.

`presets.lm` ends each document with the tokenizer's EOS where it has one (`eos=True` always, `eos=False` never). Nothing is held out unless the chain says so: `holdout(tokens=0.01, fields=("text",))` holds out the first hundredth of a finite order's tokens, and a token store keeps its producer's own validation split, read as a second source. Streamed runs need producer-published token splits. Records held out by slice, `holdout(records=256)`, are read by index; a streamed read holds out by identity, `holdout(f)`, whose validation pass streams the whole source: over the 7,169 records of Oxford Flowers on the Hub, a 1% pass took 11.2 s, and reading a 256-record slice by index took 0.3 s.

## Mixtures, objectives and order

`mix(datasets, weights=..., by="records" | "tokens", seed=...)` mixes accepted records before sharding and ends at its first exhausted member, as Grain's mix does; a member that repeats never ends. With `by="tokens"`, token stores' shares count valid targets, not padding. By records, the mix reads its members in Grain's proportional schedule, which repeats every window of its proportions in the members' order; `seed=` permutes each window's choices by an order the seed draws, so every window still holds each member at its exact share and a phase or resume reads on where the mix left it. Each member's own shuffle draws from its seed and the member's name in the mix, so members of one length shuffled by one seed read in orders of their own, and a member keeps its order whichever others the mix holds. A mix by tokens reads the member furthest below its share next, which no seed orders, so it refuses one. `phases(Phase(first, until=Steps(n)), ..., Phase(last))` reads datasets one after another, each until the training step it names and the last until the run ends; each phase is a whole chain of the same batch. `phases(Phase(first, until=Tokens(t)), ..., Phase(last))` reads them on the run's committed-token clock instead: each phase ends at the step whose commit brings the run's committed tokens, the count `fit(tokens=)` reads, to the phase's end, counted from the run's start. Each phase lays its rows out as it reads, so a context-extension run packs its later phase into longer rows than its first, which a language model trains at that length up to its `max_seq_len`.

### A pinned text, code and chat mixture

[recipes/lm/mixture.py](https://github.com/AshishKumar4/dew/blob/main/recipes/lm/mixture.py) mixes three public sources, each pinned to a Hub commit and streamed from its own Parquet shards: English Wikipedia's 2023-11-01 dump, The Stack v1's filtered Python functions and UltraChat 200k's SFT conversations. Text and code are tokenized, a conversation is rendered through the tokenizer's chat template (SmolLM2's, pinned), and the three are mixed at 70/20/10 by valid target tokens, then cut to the row's length and packed (the recipe pins each to a commit):

```python
from transformers import AutoTokenizer

from dew.data import Hub, chat, mix, text

tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M-Instruct")
web = Hub("wikimedia/wikipedia", name="20231101.en", columns=("text",))
code = Hub("bigcode/python-stack-v1-functions-filtered", columns=("content",))
conversations = Hub("HuggingFaceH4/ultrachat_200k", split="train_sft", columns=("messages",))
data = mix([web.read("streamed").map(text.tokenize(tok, eos=True)),
            code.read("streamed").map(text.tokenize(tok, field="content", eos=True)),
            conversations.read("streamed").map(chat.template(tok)).select_columns("text")],
           [0.7, 0.2, 0.1], by="tokens")
batches = (data.flat_map(text.Chunks(2049, overlap=1)).pack(seq_len=2049)
           .shuffle(seed=0, window=10_000).batch(64))
```

`python recipes/lm/mixture.py --show 2000` reads the first 2,000 mixed documents and prints each source's share of their valid targets, the count the mix weighs.

## Token-budget batches

`batch(tokens=24576)` takes as many rows as a token budget holds rather than a row count. Every row holds the same number of tokens, which the stage that lays the rows out states (`pack` and `windows`, each its inputs a row) or a record step declaring `TokenGeometry` (`FixedTokens` for rows a chain does not lay out itself, `PackedRows` for packed decision windows); the compiler does not guess from field names, and a budget that is not whole rows is refused.

A run configuration takes the micro-batch from the chain's `batch(tokens=24576)` and the update from `--trainer.update-tokens 98304`. Both budgets are positive, and update_tokens must divide into whole micro-batches. The run records the accumulation it derives (four here), and refuses a conflicting one you set. Row-batch ramps cannot be combined with token budgets.

A first-fit or best-fit `pack(seq_len)` places each document whole and refuses one longer than its window: `flat_map(text.Chunks(seq_len))` just before it cuts documents into window-long pieces, which a store's plan of document lengths cuts alike. `pack(seq_len, segments=..., along=...)` packs rows of several axes, first-fit as Grain's packer places and lays them (Dew's own packer, on the placement its plans of lengths follow): `along` names fields packed on axes of their own, each to its own length, and `segments` bounds the rows a window holds. Its options (`bins`, `segments`, `policy`, `along`) are the ones a memory, indexed and streamed read lay out alike; `shuffle` after `pack` orders the windows. Decision rows pack this way, their questions along a second axis. Packed causal LM geometry keeps its shifted final ID; denoising objectives declare their own sequence geometry.

## Decision layouts and explicit order

`Decisions` reads examples or a produced mixture manifest. `DecisionObjective.data()` supplies fit, layout and packing steps. The source owns rows and validation; the objective owns layout and model-specific budgets. See [decision models](../guides/decision-models.md).

A chain's stages run where written. Use `map`, `random_map`, `filter`, `filter_map`, `random_filter_map`, `flat_map`, `shuffle`, `repeat`, `slice`, `mix`, `windows`, `pack`, `batch`, `workers` and `prefetch` to choose that order; a `map` after `batch` is a host step on the training batch. A global shuffle requires an indexed read; `shuffle(streamed=n)` shuffles globally where the read is indexed and within `n` records where it streams.

## Cache and storage publication

With no `cache=`, a memory or indexed read caches the records its leading maps make where one of them costs more to run than to read back, a learned tokenizer's encoding (`dew.data.pipeline.Costly`), up to a step that reads a file its record names by path (`External`), in a local directory of bounded size, and a later run reads them back; `Loading(cache=False)` or `DEW_DATA_CACHE=off` turns it off. `pipeline.cache(Cache(url, ...))` is a bounded write-through artifact stage. It identifies the source snapshot, transform code, dependencies and tokenizer. A filling run keeps its own plan even if another process publishes a complete generation.

`publish(prefix, Cache(url), read=...)` drains a deterministic prefix, certifies source coverage and publishes one generation transactionally. A future run names `Generation(url)` explicitly to read it. Random steps belong after the cache; a plain function before it needs a stable identity. Cache writes require a clean checkout.

`export(pipeline, url, format="parquet" | "array_record")` writes committed shards. Reads follow fsspec URLs. Transactional publication supports local files, memory, S3 and the S3-compatible endpoints that honour its conditional PUTs, GCS, Hub repositories, and any fsspec filesystem that supplies its own conditional writes through a `put_conditional` method (`dew.data.storage.Store`). It refuses other write protocols rather than putting a partial publication. Producer manifests and indexes are the indexed reader's authority. Transport caches use URL chaining such as `dewcache::s3://bucket/path` and are separate from transformed artifacts.

A storage profile names a filesystem and its options once. Profiles live in `storage.toml` in Dew's configuration directory (`$DEW_CONFIG_DIR`, else `$XDG_CONFIG_HOME/dew`, else `~/.config/dew`), or the file `DEW_STORAGE_CONFIG` names, as one table per profile with the `base` protocol it extends. A value written `env:NAME` or `file:PATH` is read from that environment variable or file when the filesystem opens. Cloudflare R2, for example, is an S3 endpoint:

```toml
[r2]
base = "s3"
endpoint_url = "https://ACCOUNT_ID.r2.cloudflarestorage.com"
key = "env:R2_ACCESS_KEY_ID"
secret = "env:R2_SECRET_ACCESS_KEY"
```

With it, `r2://bucket/path` reads and publishes through s3fs with those options.

## Loading and image augmentation

`workers(n)`, `threads(n)` and `prefetch(n)`, or `loading(Loading(...))` for every setting at once, change concurrency, never per-record draws, nor data order but in a stream read per share, whose rows are its worker count's. A training read whose chain names none sizes its workers and read buffer itself (`Loading(workers="auto")`) from the CPUs the process may run on, the memory it may take and the Python its batches take, but a stream read per share, which reads in the training process: give it `.workers(n)` or read it `.elastic()`. Any other read whose chain names none reads in the training process (`workers=0`). A script that starts worker processes needs an `if __name__ == "__main__":` guard.

`augment=True` on `presets.images` runs the crop, flip and colour jitter on a batch with JAX; `images.DeviceAugment(size, crop_scale=, flip=, jitter=)` sets them itself, and a random host step or a tuple of them, such as `images.RandomCrop(size)` or `images.Albumentations(aug)`, runs on the host instead. Without `augment`, the preset resizes deterministically. `staging_size` is the decoded square before cropping, and `crop_scale` is the area fraction kept.

Each record's key comes from Grain's data seed and position. Changing reader threads or batch placement changes no augmentation draw. A backend change changes the transform and cannot be substituted silently on resume. Validation keeps the host's deterministic resize.

Augmenting on the device frees host CPU for decoding. In a small, input-bound training run on one RTX 4080, moving it there raised throughput from 575 to 874 images per second.

Each of the three steps helped a small residual network (2.8M parameters) trained on Oxford Flowers' 1,020 training images at 64 pixels for 3,000 steps. The score is top-1 accuracy on the 6,149 test images, over three seeds ([the study](https://github.com/AshishKumar4/dew/blob/0bbb9fdd54430500517321ff787cb5cba6ae8423/tools/benchmark_augmentation.py)):

| `images.DeviceAugment` | Test top-1, mean ± standard deviation |
|---|---:|
| none | 38.5% ± 1.3 |
| `flip=True` | 40.1% ± 0.8 |
| `flip=True, crop_scale=(0.35, 1.0)`, staged at 80 px | 43.7% ± 1.1 |
| the same with `jitter=True` | 45.3% ± 0.4 |

## Position and multiple processes

The checkpoint stores the compiled plan with the iterator position: source snapshots, step identities, ordering, derived order and packing facts, cache generations and topology constraints. A resume rebuilds that plan and refuses changed data, tokenizer, order or transforms. The plan also records the version of how Dew reads a plan into rows (`dew.data.plan.PLAN_VERSION`), and a position saved under another version is refused before any reader opens. A change only to the code that ran the steps (Dew's revision, the installed packages, the interpreter, the platform or the bytes of a step's module or of the factory that configured it) is a warning on a global resume and a refusal on a per-share one. A step states a change to what it computes in its configuration or its declared `identity`.

| Lowering | Position | Resume topology |
|---|---|---|
| Indexed, count-preserving or memory-materialized | Global consumed-record count | Any process count dividing the global row batch |
| Streamed, online rejecting, expanding or packing | Grain iterator state per share | The recorded share and worker topology |

Volatile fetches cannot claim exact resume until their bytes are persisted. They use the first-reader rule when readers replicate a share.

`Dataset.batch` is global. `DataPartition(index, count)` names a disjoint share; `DataPartition.of(mesh)` derives it from placement. Canonical validation takes accepted rows before the share cut. A record-level random transform's draw is keyed by the record's place in the run's order: the same in every read mode for one order, and by its place in its share in a read cut per share (one that drops records, or a streamed one). Model noise keyed by batch row can change when process placement changes.

[Checkpoints](../guides/checkpoints.md) and [distributed training](distributed.md) cover the trainer's restore and placement contracts.
