# Data in Dew: one chain, plain functions, Grain underneath

Design record, 2026-10-12. This is the binding design for Dew's data API. The code blocks show the target API; implementation and qualification work lives in the [roadmap](../roadmap.md). This record supersedes the earlier pipeline and data-surface proposals. The execution and storage contracts retained from those proposals are in [section 10](#10-execution-and-storage-contracts).

## 0. The idea in one paragraph

A dataset is one value you chain. A source (`Files`, `Hub`, `TFDS`, `Memory`) is already a dataset. Per-record work is a plain Python function (or a Grain transform) passed to a verb, and the verb's name says how many records come out. Work that needs state across records (packing, batching, shuffling, mixing, splitting, caching) is a verb, never a function. The chain lowers to Grain, so you get Grain's workers, ordering and checkpointable state, and Dew adds the parts Grain leaves to you: mixtures with exact resume, packing with document boundaries, held-out splits, URL storage, online fetching, and sharding derived from the training mesh.

```python
from dew.data import Hub, text

ds = Hub("roneneldan/TinyStories").map(text.tokenize("gpt2", eos=True)).pack(seq_len=512)
train, val = ds.holdout(0.01)
trainer.fit(train.shuffle(seed=0).batch(64), validation=val.batch(64), epochs=1)
```

```mermaid
flowchart LR
  S["Source<br/>Files · Hub · TFDS · Memory<br/>from_hf · from_torch · from_grain · from_iter"]
  R["Per-record functions<br/>map · random_map · filter<br/>filter_map · random_filter_map · flat_map"]
  X["Cross-record verbs<br/>pack · shuffle · mix · concat<br/>interleave · phases · holdout · cache"]
  B["batch(n)<br/>the global training batch"]
  T["Trainer<br/>host share from the mesh<br/>device prefetch"]
  S --> R --> X --> B --> T
  R -.-> X
  X -.-> R
```

Stages run in the order you write them. Dew never reorders them.

## 1. Primitives

Three types, six function shapes.

| Type | What it is |
|---|---|
| `Record` | One example: a nested pytree of `np.ndarray`, `str`, `bytes`, numbers, `dict` and `list` (chat messages, tool calls, image payloads, decision objects). At `batch`, numeric and string fields stack as arrays; opaque object fields stay lists. |
| `Rejected(reason)` | What a `filter_map` stage returns to drop a record. Counted by reason. |
| `Dataset` | The one chain type. Immutable and lazy. Every verb returns a `Dataset`; every source is one. |

| Shape | Signature | Verb | Records out per record in |
|---|---|---|---|
| `RecordFn` | `(r) -> r` or a `grain.MapTransform` | `map` | exactly 1 |
| `RandomFn` | `(r, rng) -> r` or a `grain.RandomMapTransform` | `random_map` | exactly 1 |
| `IndexedFn` | `(index, r) -> r`, `index` the record's position in its source (after a mix or concatenation, its member's position under that member's key); `-> r \| Rejected` where it declares `rejects = True` | `map_with_index` | exactly 1; 0 or 1 where it declares `rejects` |
| `Predicate` | `(r) -> bool` | `filter` (a rejected record counts under the predicate's `reason`) | 0 or 1 |
| `TryFn` | `(r) -> r \| Rejected` | `filter_map` | 0 or 1, with a reason |
| `RandomTryFn` | `(r, rng) -> r \| Rejected` or a `grain.RandomMapTransform` | `random_filter_map` | 0 or 1, with a reason |
| `ExpandFn` | `(r) -> Iterable[r]` (finite) | `flat_map` | any |
| `DatasetFn` | `(Dataset, *settings) -> Dataset` | `pipe(fn, *settings)` | any |

A random step's draw is keyed by the record's place in the run's order, its epoch included: the same in every read mode and reader for one order, and on resume. A different shuffle draws differently, and a read cut per share (one that drops records, or a streamed one) keys a draw by the record's place in its share.

```mermaid
flowchart TD
  F{"Does the step look at<br/>more than one record?"}
  F -- yes --> V["It is a verb:<br/>pack · batch · shuffle · mix · holdout · cache"]
  F -- no --> D{"Can it drop<br/>the record?"}
  D -- no --> Rn{"Random?"}
  Rn -- no --> M["map"]
  Rn -- yes --> RM["random_map"]
  D -- "yes, a yes/no test" --> FI["filter"]
  D -- "yes, while transforming" --> Rt{"Random?"}
  Rt -- no --> FM["filter_map"]
  Rt -- yes --> RFM["random_filter_map"]
  D -- "it makes several" --> FLM["flat_map"]
```

Library stages are values of these shapes. `images.Resize(256)` is a `RecordFn` (and `images.Fit(256)`, which fits an image whole into its square on white, as a web image is shown), `images.Flip(p=0.5)` a `RandomFn`, `images.MinSide(256)` a `Predicate`, `images.fetch()` a `TryFn`. Each is a small frozen value with `__call__`: picklable for worker processes, printable in `show()`, and identified for caching by its configuration and the versions it depends on. Your own function works the same way. A `map` stage that returns `Rejected` raises, naming the stage. Every library step passes through the fields it does not read (`text.tokenize` included); `pack` keeps only the fields it packs, as its `fields=` says. A step reads its field by the record's convention (`jpg`/`png`/`image`, `txt`/`text`/`caption`, `url`, `mp4`) and names it where the convention does not fit: `images.DecodeImage(field="jpg", to="image")`, `images.Resize(field=)`, `images.Processor(field=, to=)`, `images.fetch(url=, to=)`. `text.Normalized(form=, field=)` puts text in one Unicode normal form before it tokenizes. A record step that raises raises its own error, noting the step and, where the read carries it, the record's source position.

## 2. Sources

| Source | Reads | Built on |
|---|---|---|
| `Files(url, format=None, where=, columns=)` | Local, `gs://`, `s3://`, `hf://`, R2 (an S3-compatible storage profile), http. Parquet, ArrayRecord, JSON lines and JSON (`.jsonl`, `.json`: an array's items or each line's object, as `datasets` reads them; gzip, bz2, xz and zstd forms too), CSV, Arrow, WebDataset tar. `where=` prunes Parquet row groups before decode. | fsspec, pyarrow, Grain's ArrayRecord and Parquet readers |
| `Hub(repo, name=, split=, columns=, revision=)` | Hugging Face Hub datasets, streamed from the split's own Parquet or JSON files, in the module `datasets` infers from them, else its Parquet conversion, or prepared. `split=` is HF's own named split. | HF datasets, Hub Parquet shards |
| `TFDS(name, split=)` | TensorFlow Datasets | TFDS ArrayRecord |
| `Memory(records or columns)` | Arrays, lists of dicts, DataFrames | numpy, pyarrow |
| `from_hf(dataset, identity=)` | An existing `datasets.Dataset`, its `.map()`s already applied. An `IterableDataset` takes its `identity`, its content version, since it has no content fingerprint; a shuffled one is refused, because HF drops its shuffle buffer on resume. | HF datasets |
| `from_torch(dataset, identity=None)` | A map-style `torch.utils.data.Dataset` | PyTorch |
| `from_grain(dataset, identity=None)` | A Grain `MapDataset` or `IterDataset` | Grain |
| `from_iter(factory, identity=None, state=, load_state=)` | Any resumable iterator: WebDataset, torchdata, Mosaic Streaming, Ray | the library's own state |
| `from_iter(factory, replay=True)` | An iterator that reads the same records each time `factory()` opens it | replay to the count read, guarded by the last batch's digest |

A torch, Grain or iterator source holds no content version of its own. Given `identity=`, its content version, its plan names it, an exact resume finds the same records, and a cache keys it. Given none, it trains as well, but nothing says a later run reads the same records: a relaxed resume (the default, below) reads on from its position, an exact one refuses it, and a cache of it is refused.

When you hand Grain batches directly to a validation pass, a saved position keeps the widest batch seen so far. A shorter batch after restore has the same padded shape and real-row mask as in the uninterrupted pass. Older provider-only positions still restore their rows; they did not record a width. A training position remains the provider’s own.

Preparing a Hub dataset happens on first use, with one log line naming what is prepared and its size. `.read("memory" | "indexed" | "streamed")` overrides how it is read.

## 3. Verbs

| Group | Verbs |
|---|---|
| Per record | `map`, `random_map`, `map_with_index`, `filter`, `filter_map`, `random_filter_map`, `flat_map`; `map` and `flat_map` also take `batched=True, batch_size=k` |
| Reuse | `pipe(fn, *args, **kwargs)` for [presets](#5-presets) and your own `Dataset -> Dataset` functions; `grain(fn)` for any Grain operation Dew doesn't name; the plan can't see inside `fn`, so the chain after it reads per share and resumes through Grain's own state |
| Columns | `rename_columns({"old": "new"})`, `select_columns(*names)`, `remove_columns(*names)` (Hugging Face's names) |
| Other | `take(n)`, `named(name)` |
| Sequence | `pack(seq_len, fields=, bins=, segments=, policy=, along=)`, the options every read lays out alike; `text.Chunks(length, overlap=)` cuts long documents first; `windows(seq_len, stride=)` cuts one stream of tokens across documents at a stride, for perplexity over overlapping windows; `shuffle` after `pack` orders the windows |
| Order | `shuffle(seed=, window=, block_shards=, streamed=)`, whole, within a window of records, by blocks of physical shards, or whole where the read is indexed and within `streamed` records where it streams; `repeat(epochs=)` |
| Combine | `mix(datasets, weights=, by="records" \| "tokens", seed=)`, which ends at its first exhausted member, as Grain's does (repeat a member to read on), at the same position whichever way one order of it is read: an unseeded mix at its members' share-spans, so it requires its members' lengths, as the length rule (§10) provides them (producer metadata or a provisioned index, which `fit` provisions once where it can and otherwise refuses naming the artifact), and a seeded one before any member is read past its records, needing none; and where a member's length is unknown (a member whose steps drop or make records) or a read is cut per share, at that member's first failed pull, and with `seed=` (by records) reads each window of its proportions in an order the seed draws, every window at its exact shares; `concat(datasets)`, each dataset read to its end as its own steps make it, then the next (a member ends, so one that repeats without end is bounded with `take`; a member is batched by the join, not on its own; a cache belongs on each member; where the read is cut per share, by a stream or a step that may drop or make rows, the join is read as a stream, so a shuffle of the whole join is written on each member or within a `window=`), the join one corpus: a training read repeats the join where it repeats a store's rows, a place in it is a place in the join, which a later phase reads on, and stores alone are joined as one store; `interleave(cycle_length=)` over a store's shards; `schedule([(dataset, tokens), ...])` |
| Split | `holdout(0.01)`, `holdout(val=, test=)`, `holdout(records=)`, `holdout(split="validation" | ("validation", "test"))`, each with `key=`; `holdout(tokens=0.01, fields=("text",))`, the first hundredth of a finite order's tokens, its per-token fields cut together |
| Batch | `batch(n)`, the global training batch; a `map` after it receives the whole batch |
| Persist | `cache(url)` (write-through accelerator), `snapshot(url)` (a terminal job that seals an immutable generation, read back with `Files(url)`) |
| Execution | `workers(n)`, `threads(n)`, `prefetch(n)`, `read(mode)`, `loading(Loading(...))` for every read setting at once |
| Look | `take(n).show()`, `stats(records=n)`, `for record in ds` (one pass, with training's draws) |

Both diagnostics open a fresh reader, never the training stream. `stats` returns counters from at most `n` accepted records and runs before `batch`: the rows delivered and the drops by reason of each corpus, the rows it read a second once its reader was open (loading settings default to none, while workers or prefetching the chain writes run as written), and for token rows the tokens they hold and the share of their places that pad a row. `show` prints the chain, each verb and step a preset or function expanded to, then the first records; it also takes batches. Both handle random and repeated chains. A compiled loader's `explain()` prints how its training read was lowered and sized ([section 6](#6-workers-and-parallelism)). Training logs its own live counters, wait time and throughput.

Batched preprocessing uses Hugging Face's form: `map(fn, batched=True, batch_size=k)` hands `fn` a dict of columns (`{"text": [...k strings]}`). One difference from Hugging Face: there, a batched `map` may return any number of rows; in Dew it must return the same number, and `flat_map(fn, batched=True)` is the one that may change it. The verb keeps saying how many records come out, which is what lets Dew keep exact global resume. A Hugging Face function that changes the row count goes through `flat_map(..., batched=True)` unchanged. The chain stays a stream of records, so `pack`, `mix` and `batch` still follow. After `batch(n)`, a `map` receives the training batch, as in Grain and tf.data.

## 4. Examples

### A first run, then a look before training

```python
from dew.data import Hub, text

ds = Hub("roneneldan/TinyStories").map(text.tokenize("gpt2", eos=True)).pack(seq_len=512)
ds.take(3).show()          # three records: fields, shapes, decoded text
ds.stats(records=10_000)   # records/s, tokens, drops by reason, padding share
```

### Your own preparation, any library

```python
import ftfy
from dew.data import Files, text

def english(r):    return r["lang"] == "en" and len(r["text"]) > 200
def clean(r):      return r | {"text": ftfy.fix_text(r["text"])}
def split_qa(r):   return [{"text": q + a} for q, a in zip(r["qs"], r["as"])]

ds = (Files("s3://corpus/forum/*.jsonl")
        .filter(english).map(clean).flat_map(split_qa)
        .map(text.tokenize(tok)).pack(seq_len=4096))
```

### Batched tokenization, HF style

```python
def tokenize(batch):                           # columns in, columns out, as in HF datasets
    return {"tokens": tok(batch["text"])["input_ids"]}

ds = Hub("HuggingFaceFW/fineweb-edu").map(tokenize, batched=True, batch_size=1024).pack(seq_len=4096)
```

### Images with albumentations or torchvision

```python
import albumentations as A
from dew.data import Files, images, text

aug = A.Compose([A.RandomResizedCrop((256, 256), scale=(0.6, 1)), A.HorizontalFlip()])
ds = (Files("gs://bucket/laion/*.array_record")
        .filter_map(images.DecodeImage())               # reads "jpg", writes "image"; bad bytes are counted
        .filter(images.MinSide(256))
        .random_map(images.Albumentations(aug))    # seeded per record: reproducible and resumable
        .random_map(text.Dropped("caption", p=0.1)))  # caption dropout for guidance
```

### Augmenting on the GPU

```python
ds = (Files("gs://bucket/laion/*.array_record")
        .filter_map(images.DecodeImage())
        .map(images.Resize(256))
        .random_map(images.AugmentationKey())                      # each record draws its own key
        .batch(512)
        .map(images.DeviceAugment(256, crop_scale=(0.6, 1), jitter=True)))   # crop, flip, colour on the GPU
```

The host only decodes and resizes. A device step like `DeviceAugment` runs inside the compiled training step, on each device's shard of the batch: every accelerator crops, flips and colour-jitters its own rows, each image by the key its record drew, so the result is the same on every worker count and after a resume. On an 8-vCPU host this reads about 2.4× the images per second that host-side augmentation reads (512×384 JPEGs to 256 crops).

Each phase of a run may end in device steps of its own, and the step of each batch runs those of the phase its batch was read in:

```python
keyed = (Files("gs://bucket/laion/*.array_record")
           .filter_map(images.DecodeImage())
           .map(images.Resize(256))
           .random_map(images.AugmentationKey()))
data = phases(
    Phase(keyed.batch(512).map(images.DeviceAugment(128)), until=Steps(20_000)),
    Phase(keyed.batch(512).map(images.DeviceAugment(224))),
)
```

The trainer reads the phase off the batch itself, before its host fields are set apart, so a batch the prefetch worker reads ahead of a boundary runs, and is placed for, its own phase's steps, never the phase the loop still steps. A phase's steps are told apart by their objects: phases that run the same objects, such as steps written once after the phases (`phases(...).batch(n).map(step)`), share one compiled step, and two equal steps built apart compile two. One compiled step serves each set of device steps, pass count (`phase_passes`) and batch shape; a phase whose steps, count and shapes match an earlier one's reuses its step. Inside that step everything reads the phase's steps: the inputs' shapes the objective declares (`named_inputs`, from the first batch's phase) and checks at each new step, the window and the plan the step is laid out in, the streamed layout's price, and the forward of a step whose variables the host holds. The leaves the step reads are the ones its batch's placement transfers, so a phase whose steps read other fields gets them whole until its own step has compiled. Their outputs may differ in shape between phases where the objective declares no fixed input, each phase compiling its own step; a declared input refuses a phase whose steps make another shape at its boundary, before it compiles. What they read is the batch as its phase's reader hands it, held to the fields that phase's own chain fixes (the producer's contract), so phases may read other fields, and every phase on the step clock begins where an update does: an update pools one phase's microbatches, so a phase that would begin inside one is refused at the read's first batch. A position records this rule; one an earlier Dew saved, which records none, resumes as that Dew staged its run, a stage beginning only at a phase of other batch or device steps in one global order, and only such a phase refused inside an update, so the run goes on as it trained. Phases on the step clock read in one order run their own steps on one process or a pool, with the state on the devices or its variables on the host (`Layout(host=("variables",))`), and a run stopped on either side of a boundary resumes into the steps its batch's phase runs. Where phases differ in pass count or device steps, a run plans each later phase's step on a thread of its own as its first step runs, over its first batch laid out at that phase's rows, pass count and device steps: no later phase's reader, source or step runs before the run enters that phase, so a phase whose read waits (an iterator's stream, a host step that blocks) holds neither the run's start nor its end. Each boundary takes the step planned for its own batch's shapes and program, and a phase whose reader delivers other fields than the first's compiles its own there, as do the steps of phases that differ only in their rows. `compile_ahead`, which its caller asks for, compiles each later phase's step over the first batch that phase's own reader delivers, running that reader as it runs the first phase's. A validation split runs no device steps.

### Several sources, one downloaded on the fly

```python
from dew.data import Files, Hub, from_hf, mix, images

laion = Files("gs://data/laion12m/*.array_record").named("laion")
cc12m = Hub("pixparse/cc12m-wds", columns=["url", "caption"]).filter_map(images.fetch(timeout=10)).named("cc12m")
coco  = from_hf(load_dataset("detection-datasets/coco", split="train")).map(to_caption).named("coco")

def prepare(ds):
    return ds.filter_map(images.DecodeImage()).filter(images.MinSide(256)).map(images.Resize(256))

train = (mix([laion, cc12m, coco], weights=[0.6, 0.3, 0.1])
           .pipe(prepare)
           .shuffle(seed=0, window=50_000)
           .batch(512))
```

```mermaid
flowchart LR
  L["laion<br/>Files"] --> M
  C["cc12m<br/>Hub + images.fetch"] --> M
  O["coco<br/>from_hf"] --> M
  M["mix<br/>0.6 · 0.3 · 0.1<br/>each member keyed by name"] --> P["pipe(prepare)<br/>DecodeImage · MinSide · Resize"]
  P --> Sh["shuffle"] --> B["batch(512)"]
```

### Train, validation and test with the same preparation

```python
train, val, test = Hub("HuggingFaceFW/fineweb-edu").holdout(val=5e-4, test=5e-4, key="id")
prep = lambda ds: ds.map(text.tokenize(tok, eos=True)).pack(seq_len=8192)

trainer.fit(prep(train).shuffle(seed=0, window=200_000).batch(1024),
            validation={"fineweb": prep(val).batch(256),
                        "c4": prep(Hub("allenai/c4", name="en", split="validation")).batch(256)},
            tokens=1e12)
```

`holdout` hashes the record's identity (`key=`, or the whole source record) before any stage, so a document lands in the same split on every run, machine and resume, and never in two.

### A staged frontier pretraining run

`phases` switch at the training steps (`Steps`) or the run's committed tokens (`Tokens`) each phase ends at.

Each member is tokenized and packed before the mix weighs it by its tokens (the order rule, and packing
per source).

```python
def packed(corpus):
    return corpus.map(text.tokenize(tok)).pack(seq_len=8192)

pretrain = mix([packed(source) for source in sources], weights=[.75, .12, .05, .05, .03], by="tokens")
anneal   = mix([packed(source) for source in high_quality], weights=[.40, .25, .15, .15, .05], by="tokens")
longdocs = packed(long_docs)

data = phases(
    Phase(pretrain.shuffle(seed=0, window=10**6).batch(1024), until=Tokens(13e12)),
    Phase(anneal.shuffle(seed=1, window=10**6).batch(1024),   until=Tokens(13.5e12)),
    Phase(longdocs.batch(1024),                               until=Tokens(13.6e12)),
)
trainer.fit(data, validation=val)
```

```mermaid
gantt
  dateFormat X
  axisFormat %s
  section Committed tokens (T)
  pretrain mix, 8k      :0, 13000
  anneal mix, 8k        :13000, 13500
  long documents, 8k    :13500, 13600
```

Each stage runs for its committed valid target tokens, the same clock as `fit(tokens=)`, and ends at the step whose commit reaches them, on every process alike: the trainer reads the committed tokens before each step while a stage's end lies ahead, and at the end opens the stream again where that step left it, so what the prefetch worker read past the end is dropped untrained. The saved position holds where each finished stage ended, and a resume reads the stages after it from there. A corpus shared between stages continues from where the earlier stage left it. A stage that one step's commit passes reads nothing, and the last stage runs on (`None`) or ends the data at its own tokens, the run's token budget then (the first reached, beside `fit(tokens=)`). Every stage reads rows the objective reads, one sequence length for a language model's. While a stage's end lies ahead the trainer waits for each step's count before the next, as a token budget does.

Under a batch ramp (`batch_ramp`), a phase on the step clock still ends after its steps: `until=Steps(2)` ends after the run's first two training steps, whatever records the ramp read in them (two then four, not two full batches). The ramp reads on across the change at its own progress, the records the run has read, never starting again in the next phase, and every phase reads the ramp's final batch. A phase's last step ends inside the batch its order read, which is cut there: no step reads two phases' records, and the rest of that batch is none of the run's. The saved position is the records the run read, as for any ramp, with each finished phase's end; a resume continues each phase's reader there (from the start of the batch its step ended inside, the records before it skipped) and the ramp at its stage. A relaxed restart places the phase and the ramp where the run's steps do, the phase it stands in read again from its start, as without a ramp. Phases on the committed-token clock end at the step whose commit reaches their tokens, which a ramp does not change, and are refused one, as a token budget is; phases of other batches stage the run themselves and are refused one too.

Phases on the step clock whose order each share cuts for itself (a decision run's rows batched by their token budget after steps that drop rows) read each phase on its own stream, and a corpus they share continues the same way: each draw the run trained of it is trained once, none lost, whatever its phases do after their mixes. A phase reads a corpus it shares alone or as a member of its mix, through the same steps before the mix as the other phases that read it: one it reads alone it reads as the one member of a mix of its own, its steps before its batch the member's. Each draw of such a member carries its pull and the member's position after it, and each batch says the draws it trains. At the boundary, the next phase starts the member at the position after the last pull trained before the first one that was not, and skips the later pulls the run already trained, so the pulls a packer, a shuffle or the prefetch still held untrained are read again, by the next phase's own steps, and no trained one twice. A draw is a row as the member hands it to the mix, so the rows a step before the mix makes of one record continue one by one. A record whose first rows a step after the mix made and trained, and whose last row it did not, is read again whole, its rows made by the next phase's steps, as the examples clock counts a record where its last row is delivered. Phases in one global order continue a shared corpus past the records the earlier phase read, a count over that one order. A position saved while such phases read a phase in one global order still holds the draws a per-share phase left for a later one, each share's own, so it resumes on the shares that wrote it, and a resume on another process count is refused as a per-share position's is; draws a global or elastic phase left resume on any.

Such phases may end on the committed-token clock too (`until=Tokens(n)`), with no count of records across the shares: a phase ends at the step whose commit reaches its tokens, on every process at that step, as the committed tokens are the pool's, whatever draws each share's own stream holds. The trainer ends it from the position the batch of that step left, not the reader that read ahead, so the draws a share read past the end are read again by the next phase and the ones it trained are not. A commit that reaches several phases' tokens at once ends each of them at that step: a phase between them reads nothing and hands its shared corpora on as it found them. An update commits at its last step and a step that commits nothing (a rejected one) moves no phase. The saved position holds the steps each finished phase ended at and the tokens it ended by, and of a phase the run has read nothing of yet, saved at the step that opened it, nothing but where its shared corpora continue: a resume opens it as the run writes it, so it may change, where the phases before it may not. A resume refuses phases whose finished ones end at other tokens, ends at once the phases its checkpoint's commits already reached, and reads its first batch, which its start checks and declares its input from, in the phase it trains next.

### Offline preparation, published once

The language, quality, classifier and decontamination steps run DataTrove's filters, with the `curation` extra: `text.Language`, `text.Quality` (Gopher's, C4's or FineWeb's rules), `text.Classifier` (a fastText model) and `text.Decontaminated` (n-grams shared with evaluation texts). Each drops a record with the reason its filter names, and each is keyed in the plan by its rules and its model. A snapshot that deduplicates (`text.NearDuplicates`, FineWeb's MinHash rule by default) runs DataTrove's four MinHash stages over the one pass it seals, and its manifest records the rule and the records removed.

```python
cleaned = (Files("s3://raw/dclm/**/*.jsonl")
   .filter_map(text.Language(("en",), min_score=0.65), text.Quality("fineweb"),
               text.Decontaminated(against=EVAL_TEXTS)))
cleaned.snapshot("s3://text/v3/web/", deduplicate=text.NearDuplicates())   # a sealed generation

web = (Files("s3://text/v3/web/")                  # tokenized as training reads it back
   .map(text.tokenize(tok, eos=True)))
```

### Aligned video and audio

```python
clips = (Files("gs://av/catalog.parquet")
           .filter_map(video.fetch())
           .random_filter_map(video.PickClip(seconds=2.0))  # writes one start/stop descriptor
           .filter_map(video.DecodeVideo(frames=32, fps=16, size=256, min_size=128))  # reads the descriptor; drops clips under 128 px
           .filter_map(audio.DecodeAudio(sample_rate=16_000, missing="silence")))  # reads the same descriptor
```

Both decoders read one clip descriptor, so the frames and the waveform cover the same time window. With `missing="silence"`, a clip without sound gets a zero waveform and `audio_valid` false; the default, `"reject"`, drops it. Audio features come from the model's audio conditioner, not from a data step.

### Grain, Hugging Face, PyTorch and iterators, unchanged

```python
ds = from_grain(grain.MapDataset.source(my_source)).map(my_grain_transform)
ds = from_hf(load_dataset("...").map(my_hf_fn, batched=True))
ds = from_torch(my_torch_dataset).map(to_record)
ds = from_iter(lambda: wds.WebDataset(urls), state=..., load_state=...)
ds = ds.grain(lambda d: grain.experimental.ZipIterDataset([d, other]))   # any Grain op
```

## 5. Presets

A preset is a ready chain for one common job, built only from the steps on this page. It is a plain `DatasetFn`: a function that takes a dataset, then its settings, and returns a dataset. `pipe` passes the settings through, so the built-in presets and your own have one shape. Each built-in ends in `batch`, so its result goes straight to `fit`. `show()` lists the steps a preset expanded to.

```python
from dew.data import TFDS, presets

train, val = TFDS("oxford_flowers102", path=data_path).holdout(split="validation")
trainer.fit(train.pipe(presets.images, 64, batch=16, augment=True),
            validation=val.pipe(presets.images, 64, batch=16),
            steps=1000)
```

Training and validation use the same preset, so both are prepared the same way. Augmentation is off unless you ask for it, so a validation split never gets it by accident. There are no train or eval variants. Presets live in `dew.data.presets`; `images`, `text`, `chat`, `video` and `audio` hold only steps.

The public image decoder also reads prepared ArrayRecord byte maps: `shape` holds two int32 dimensions, `image` holds RGB uint8 pixels, and `label` and UTF-8 `caption` are optional. It reads encoded `jpg`/`txt` byte maps through the same step. By default, `filter_map(images.DecodeImage())` counts and drops bad images; `.map(images.DecodeImage(rejects=False))` fails on bad bytes and keeps every source position.

`images.caption(template, classes=names)` formats a class label; `images.caption(columns=("description", "text"))` picks the first present column. To draw one of several templates per record, use `.random_map(images.caption(templates=("a {label}", "a photo of {}"), classes=names))`.

| Preset | Reads per record | Writes per batch |
|---|---|---|
| `images(ds, size, *, batch, augment=False, crop_scale=(1, 1), field="image", staging_size=None, draft=False, rejects=True, caption=None, cache=None, records=None, host=())` | `field`: encoded bytes or uint8 `[H, W, 3]` | `image` uint8 `[B, size, size, 3]`; with `caption`, `caption` |
| `lm(ds, tokenizer, *, seq_len, batch, field="text", eos=None, pack="first-fit", bins=32, segments=None, stride=None, cache=None, records=None, host=())` | `field`: a string; with `tokenizer=None`, token ids under `text`, such as a token store's documents | `text` int32 `[B, seq_len + 1]`; packed, `text_coordinates`, the windows' documents (`dew.layout.Coordinates`), at most `segments` a row (`segments=1`: one document, or one piece of one, a row, padded) |
| `token_windows(ds, *, seq_len, batch, stride=None, records=None, host=())` | a token store (`TokenFiles`), shuffled, repeated or taken at most | `text` int32 `[B, seq_len + 1]`, windows `stride` apart in the store's stream |
| `sft(ds, tokenizer, *, seq_len, batch, messages="messages", long="chunk", pack="first-fit", bins=32, segments=None, cache=None, records=None, host=())` | `messages`: chat turns | the `lm` fields and `text_roles` int8 `[B, seq_len + 1]` ([post-training batches](#post-training-batches)) |
| `clips(ds, seconds, *, frames, fps, size, batch, sample_rate=None, margin=0, context=0, missing="silence", rejects=True, records=None, host=())` | `mp4`: bytes | `video` uint8 `[B, frames, size, size, 3]`; with `sample_rate`, `audio` float32 `[B, samples]` and `audio_valid` bool `[B, samples]` |
| `video(ds, seconds, *, frames, fps, size, batch, caption="", extensions=(".mp4", ".avi", ".mov", ".webm"), ...)` | a listing of media files (`Files(url, format="files")`, cut to `extensions`), or rows with `path` or `video_path` | the `clips` fields, with each row's caption, `caption` where it states none; its other settings are `clips`' |
| `prompts(ds, tokenizer, *, max_prompt_len, batch, pad_id=0, long="truncate", thinking=None, reward_bytes=None, cache=None, records=None, host=())` | `prompt`: a string or chat turns; `data_source`, `ground_truth`, `extra_info` for the reward | `prompt` int32 `[B, max_prompt_len]` left-padded, `prompt_length` int32 `[B]`, and the three reward fields as int32 UTF-8 bytes `[B, reward_bytes]` ([post-training batches](#post-training-batches)) |
| `preferences(ds, *, seq_len, batch, share=True, segments=None, pairs=1, pad_id=0, bins=PACK_BINS, cache=None, records=None, host=())` | `chosen`, `rejected`: token ids, with `chosen_mask`, `rejected_mask` | each pair one document, its halves at most `seq_len` tokens each, packed first-fit `pairs` at most a window into `2 * pairs * seq_len - 2` inputs and a tail of each half's final id (`preferences.PreferencePair`, `PreferenceWindows`; [post-training batches](#post-training-batches)) |
| `canvas(ds, tokenizer, *, prompt_length, canvas_size, batch, canvases=1, pad_id=0, messages="messages", cache=None, records=None, host=())` | `messages`: chat turns | each assistant turn one block-diffusion row: its prompt in `prompt_length` tokens, its response in `canvases` canvases of `canvas_size`, EOS filling its last canvas and `pad_id` the rest; longer ones keep their first tokens |

- A `lm` or `sft` row holds `seq_len` inputs and their next-token targets.
- `images` and `clips` pass every other field through, stacked per batch: `label` becomes `[B]`, `caption` a list of `B` strings.
- `lm` packs first-fit (`bins` rows open at once), best-fit or by concatenation (`pack=`), every cut through a document overlapping by one token so each next-token target stays whole; `pack=None` joins the documents into one stream of tokens and cuts it into windows `stride` apart instead, which carry no document coordinates; a token store's windows read its stream by index. `eos=None` ends a document with the tokenizer's EOS where it has one. A token store's documents are the records its producer wrote, each where its length index ends it, an EOS its tokens spell within one or not, as the documents it exported were; an empty record is no document.
- A token export (`text.export_tokens`, `dew data export --tokenizer`) commits the identity its tokenizer resolved to beside its name (`tokenizer_revision`: a Hub name's commit and each file's digest, a directory's files' digests), so stores read together, a mix's or a concatenation's, join where their tokenizers' files hash alike, whatever each names it, and are refused where the files differ; a store written before it stated one is read by its name, size and EOS
- `text.train_tokenizer(ds, base, path, vocab_size=)` trains a tokenizer on a chain's text by `base`'s algorithm and saves it at `path`, which `lm`, `sft` and `text.tokenize` then read.
- `sft` cuts a conversation longer than a row into pieces that keep every turn (`long="chunk"`), cuts it at its end (`"truncate"`) or drops and counts it (`"drop"`).
- `prompts` keeps a longer prompt's last `max_prompt_len` tokens (`long="truncate"`) or drops and counts it (`"drop"`). Its reward fields are `reward_bytes` wide; left unset, a memory read measures the widest reward string each store holds, over the whole store below any holdout so every part pads alike, and a mixture reads at its widest store's. Another read needs it given, or stated by the store's metadata.
- `lm` and `sft` pack several documents into one row, so a per-document field has no row to land in. They keep only the fields they write. To pack a per-token field of your own along, write the chain with `pack(fields=)`.
- `augment=True` crops to `crop_scale` of the area, flips and colour-jitters on the accelerator, as in [Augmenting on the GPU](#augmenting-on-the-gpu); an `images.DeviceAugment(size, crop_scale=, flip=, jitter=)` value sets those itself. `augment=` also takes your own random step or a tuple of them, such as `images.Albumentations(aug)` or `images.RandomCrop(size, scale=)`, which run on the host right after the resize.
- `staging_size=` resizes to a larger square first, for an augmentation that crops to `size`; `draft=True` decodes a JPEG at a reduced scale no smaller than it. A TFDS store decodes its images itself unless it is given `decoders={field: tfds.decode.SkipDecoding()}`; with that, the preset decodes the bytes, drafting and counting what does not decode as it does for every other store. `rejects=False` stops the run on an image that does not decode instead of counting and dropping it.
- `caption=images.caption(...)` writes each record's caption after the resize, with the source's class names (`class_names.label` in its metadata) where it names none; with `templates=` it draws one per record.
- `records=n` keeps `n` prepared records before the batch, as a validation split's `take(n)`; `host=` steps read each batch on the host, before any step on the accelerator. Every preset takes both. `batch=None` leaves the rows unbatched, for corpora laid out each alone and then mixed or phased, batched after (`phases(...).batch(n)`); host steps and an accelerator augmentation read batches, so they need `batch=`.
- `clips` draws a window `margin` seconds clear of the media's ends and its sound `context` seconds wider on each side; `missing="reject"` drops media without sound instead of filling silence, and `rejects=False` stops the run on media that is too short or does not decode.
- `canvas` never packs: the objective splits each row at `prompt_length`. A tokenizer with no EOS cannot end a response, and is refused.
- `cache=url` (or a `Cache`, or a published `Generation`) caches the preset's fixed steps: decode, resize and a fixed caption, tokenize, or render, and for a packing `lm` and for `sft` the cut into the pieces a row holds, so their cache is one `seq_len`'s (and for `sft` one `long`'s). Augmentation, a drawn caption, packing and batching run after the cache. A generation `publish`ed from a first-fit `lm`'s, a best-fit `lm`'s packs of whole documents or a chunking `sft`'s own unbatched rows (`batch=None`) stands in for its pack with its packing plan, and a chunk step written after a best-fit generation runs as written, its plan placing documents whole; it holds the pieces its steps kept, not one row for each input, so a chain reading it orders the rows after the preset (`.shuffle(seed).repeat().batch(n)`), where a `Cache` also reads a shuffle written before the preset. The cache holds each input's outputs whatever order reads it, so a `shuffle`, `repeat` or `take` written before the preset reads the cache as it reads the inputs, in indexed and memory reads; a streamed read fills its cache shard by shard and refuses a view before it. A step that drops or expands records before such a view is refused, and is tracked in the roadmap. A memory read runs the steps written before the first view over the whole source first, as it does without a cache, and the cache holds the steps after it.

### Post-training batches

The chat, preference and prompt presets write these batches, which the SFT, preference and RL objectives read ([post-training](post-training.md#1-data) says what each objective does with them). `RenderChat` renders the messages and optional tool schemas with the tokenizer's chat template, and writes the role of each id beside it: 0 padding, 1 system, 2 user, 3 assistant, 4 tool and 5 developer. Packing carries ids and roles through one document-coordinate plan, and a chunking or truncation step cuts every aligned field together.

| Key | Shape | Dtype | Content |
|---|---|---|---|
| `text` | `[B, S+1]` | int32 | Packed conversation ids |
| `text_coordinates` | `Coordinates`, `[B, S+1]` leaves | int32/bool | Document membership, padding and positions |
| `text_roles` | `[B, S+1]` | int8 | Role per id, 0 on padding |

A preference pair holds `chosen` and `rejected` token-id lists, with `chosen_mask` and `rejected_mask` marking the completion tokens; a missing mask marks the whole sequence as completion. Each pair is one document: with `share`, its halves' shared prompt once and each half's rest continuing it (`dew.layout.Forks`), else its halves whole. A document's final id is a target and never an input: each half's last id stands in the window's tail (`Coordinates.finals`), scored from its half's last input, so a pair of two full halves of `S + 1` ids reads `2S`, as a pair a row of its halves does. The preset packs pairs first-fit, `pairs` at most a window (one by default), into windows of `2 * pairs * seq_len - 2` inputs and `2 * pairs` finals, each half's final moved to the tail after the pairs pack; `preferences.windows`, for pairs a caller holds, sizes the inputs to `pairs` of its longest pair's ids, its prompt once and its halves' rests, less two finals. With `segments=1`, for a model that reads one document a row, a row is a pair, its halves two rows of `W = seq_len` ids padded with `pad_id` on an axis of the pair's (`preferences.PreferencePair`: `input_ids`, `completion_mask` and `real_mask` `[B, 2, W]`, the loss reading each window's pair, half and places off its axes), so whatever deals a batch's rows to shares, shards or microbatches deals whole pairs. Every window's padding is `pad_id`. Choosing `seq_len=S+1` prepares the windows `DPOObjective(..., seq_len=S)` reads. The DPO loss reads both as windows, a pair a row's two in turn, and numbers each pair across the windows a step reads from `pair_ids`.

| Key | Shape | Dtype | Content |
|---|---|---|---|
| `input_ids` | `[B, W]` | int32 | Each window's pairs' inputs end to end, then its tail of the halves' final ids, 0 on padding |
| `completion_mask` | `[B, W]` | int32 | 1 on completion tokens |
| `real_mask` | `[B, W]` | int32 | 1 on the pairs' tokens, 0 on padding |
| `pair_ids` | `[B, W]` | int32 | Each token's pair in its window, from 1, 0 on padding |
| `halves` | `[B, W]` | int32 | 1 the chosen half, 2 the rejected, 0 a shared prompt and padding |
| `pair_positions` | `[B, W]` | int32 | Each token's place in its own half |
| `fork_documents` | `[B, W]` | int32 | Each token's document in its window, from 1, where a window holds several |
| `fork_parents` | `[B, D]` | int32 | The document each of a window's continues, 0 for none, where halves share their prompt |

`RenderPrompt` accepts a message conversation, a string or an id sequence, and encodes each row to a left-padded window of ids and its length. The reward columns become fixed-width UTF-8 byte arrays, so every leaf survives the device transfer; a missing reward field becomes an empty string.

| Key | Shape | Dtype | Content |
|---|---|---|---|
| `prompt` | `[B, max_prompt_len]` | int32 | Prompt ids, left-padded |
| `prompt_length` | `[B]` | int32 | Real ids in each prompt |
| `data_source`, `ground_truth`, `extra_info` | `[B, reward_bytes]` | int32 | The reward's fields as UTF-8 bytes |

### Where the rest of the chain goes

| You want | Where it goes |
|---|---|
| `shuffle`, `mix`, `interleave`, `filter`, `take`, your own `map`s | Before the preset. They act on records. |
| Augmentation | `augment=` on the training split's preset |
| `workers`, `threads`, `prefetch` | After the preset. They set how the chain up to that point runs, so the preset's decode, resize, pack and batch run in the workers; where its steps can drop records, the workers run up to its pack or batch (section 6). |
| A function on whole batches | After the preset. A host `map` after `batch` runs last, in the training process; a device step such as the GPU augmentation runs inside the compiled step. |
| `snapshot` | A separate job before training, read back with `Files(url)` |

```python
data = (train.shuffle(seed=0)
             .pipe(presets.images, 256, batch=64, augment=True, cache="gs://cache/photos")
             .workers(16)
             .prefetch(4))
```

### One preparation, then the splits

`holdout` assigns each record by its source identity, wherever it sits in the chain. Write the shared steps once, then split; each part keeps them.

```python
from dew.data import Hub, images, presets

photos = (Hub("user/photos", columns=["jpg", "caption", "id"])
            .filter_map(images.DecodeImage())                     # shared by every split
            .filter(images.MinSide(256))
            .map(images.caption("a photo of {caption}")))
train, val, test = photos.holdout(val=0.01, test=0.01, key="id")

trainer.fit(train.pipe(presets.images, 256, batch=64, augment=True),
            validation=val.pipe(presets.images, 256, batch=64))
```

A dataset with named splits works the same way: `train, val, test = flowers.holdout(split=("validation", "test"))` returns the source's own split (`train` by default), then each named split in order.

### Your own preset

A preset of your own is a plain function, and it can build on a built-in one:

```python
def flowers(ds, size, *, batch, augment=False):
    return (ds.map(images.caption("a photo of a {label}", classes=FLOWER_NAMES))
              .pipe(presets.images, size, batch=batch, augment=augment))

train.pipe(flowers, 64, batch=16, augment=True)
```

## 6. Workers and parallelism

```python
ds = (Files("gs://data/laion/*.array_record").loading(Loading(threads=32, read_buffer=32))  # read parallelism
        .filter_map(images.fetch(threads=64))                # an IO stage's own thread pool
        .filter_map(images.DecodeImage())
        .random_map(images.Albumentations(aug))
        .workers(16)                                          # everything above runs in 16 processes per host
        .map(to_model_fields)                                 # cheap reshaping in the main process
        .prefetch(4)
        .batch(512))
trainer.fit(ds, device_prefetch=2)                            # batches already placed on the GPUs
```

`.workers(n)` splits the chain where you put it: heavy decoding and augmentation go before it, cheap work after. A chain whose steps can drop records (a filter, a rejecting step, an expansion, a cache read as each input's outputs, a Grain step of your own) is split earlier: the workers run its steps and repeats up to the first that lays out, mixes or batches records, or shuffles, slices or takes them after a drop, and hand on a marker for each record they drop, which the training process drops and counts before running the rest. A worker whose share of the inputs is all dropped then still hands rows on, so it never holds up the others, as Grain advises for a pipeline that filters in its workers. A mixture's corpora share the workers in proportion to how often the mixture draws from each (phases and a concatenation, read in turn, equally), every drawn corpus at least one where there are enough, worked out once for the mixture; a corpus streamed from shards its store cannot cut finer (whole compressed files) takes no more workers than it has shards for, the rest going to the corpora with room; or a corpus reads in the workers it writes itself. They share the read's threads and read-ahead the same way, so a mixture of hundreds of sources holds the threads and buffers one read does, a corpus whose share is no thread reading on the thread that draws from it; and a mixture opens and reads a corpus only when it draws from it, so a source it has not reached opens no file and holds no buffer. The ArrayRecord files a process's sources hold open are bounded together, at Loading's default read threads, the least recent closed as another opens. A Grain step of your own runs in the workers over indexed rows, where what it drops reads as a marker; over a stream the workers hand on before it, and one that turns indexed rows into a stream runs in the workers with what it drops unmarked, so if it drops every one of a worker's inputs that worker holds the others up. Settings are per host. A training read whose chain names no loading reads with automatic workers (`Loading(workers="auto")`, `Loading.resolved`): it measures the Python a batch takes over its first batches, read in turn, and starts workers where that Python over the batches the run reads pays for their starts, as many as cost the run least, at most as many as the host's CPUs and memory hold, else it reads in the process. The batches are the run's steps, its `examples` bound's, its epochs over its records or its source examples a pass holds, or its token budget over the most tokens a batch holds, a phased run's each phase's share of its length; a run whose length nothing states reads in the process. A validation pass is sized for its own batches the same way, as each pass starts its workers again, so a short pass reads in the process; any other read (`iterate`, a publish) reads in the process, the workers its chain names left out, so its records come in the order it hands them on (row 5735). A per-share read in workers reads its inputs in their order, so its batches and its saved position are a read in none's and it resumes on any worker count; a stream read per share, or a read that drops a cache's records, keeps its worker count in its topology. A stream read per share takes no automatic workers: its rows are its worker count's, which a count sized from a host's timing would make another host's or another start's, so it reads in the process, and the run's log says once where that holds up the step; state its workers (`.workers(n)`), or read it `.elastic()`, whose rows no worker count changes. A chain that names a worker count reads with it. A host `map` after `batch` always runs last, in the training process. A device step runs inside the compiled step, so the reader only ever yields numpy.

A chain that names no loading reads with automatic loading (`Loading.resolved`). It times the first batches the training read makes, read in turn, and sizes from them: its workers by the Python a batch takes over the run's length, at most the CPUs and half the memory the process may still take hold, and each worker's ready batches (`worker_buffer`) by how many mean batches its slowest sampled batch takes, within that memory. The step's own time is unknown when the read opens, and Grain fixes its buffers as its workers start, so the read is sized for the fastest step it could feed. A fit whose read can reopen exactly where it stands (every plan it reads one an exact resume reads, none volatile) opens it in one worker, times its steps past their compiles, and reopens the read at its position in as many workers as keep up with that step (`Loading.kept_up`, `DataPartition.step`), as a resume restores it; it says so and reports `ReadTimed`. A read that cannot reopen, a relaxed read of records with no content identity among them, opens in the workers automatic loading sized. `Loader.explain()` prints what the compile chose: the read and who chose it, the workers and buffers and what was measured to size them, the plan's order, steps, derived facts and caches, and a memory read where every source can take one and the chain lowers there, beside the bytes its batched rows hold (its sources' own bytes are not measured). That read is only named: a saved position resumes only under its own read, so the read never changes by itself.

## 7. Training on a mesh

```python
mesh = jax.make_mesh((32, 8), ("fsdp", "tensor"))     # or MeshSpec(fsdp=32, tensor=8)
trainer = Trainer(objective, optimizer=adamw(3e-4), mesh=mesh)
trainer.fit(data, validation=val)                     # the same chain as on one GPU
```

```mermaid
flowchart TB
  G["batch(1024): the global batch"] --> H1["host 0 share"]
  G --> H2["host 1 share"]
  G --> Hn["host 31 share"]
  H1 --> D1["8 GPUs: tensor group,<br/>same rows"]
  H2 --> D2["8 GPUs: tensor group,<br/>same rows"]
  Hn --> Dn["8 GPUs: tensor group,<br/>same rows"]
```

`batch(n)` is the global batch. Each host reads only its share, derived from the mesh's data-parallel axes (the `activation_batch` rule); devices in one tensor, sequence or stage group read the same rows. The memory planner picks micro-batches, so the same `batch(1024)` works on 8 GPUs or 256. The checkpoint stores the data position. The lowering determines whether that position can move to another host count, as described in section 10.

## 8. Exactness, caching and snapshots

```mermaid
flowchart TD
  Q{"Does every stage so far<br/>keep the record count?"}
  Q -- "yes: map, random_map" --> G["Global indexed order<br/>exact resume, any topology"]
  Q -- "no: filter, filter_map,<br/>flat_map, pack" --> S["Per-share stream<br/>exact resume on the same topology"]
  S --> V{"Volatile inputs?<br/>URLs, network fetch"}
  V -- no --> E["exact"]
  V -- yes --> N["snapshot(url) first,<br/>then exact from the sealed generation"]
```

- `cache(url)` is a bounded write-through accelerator. It speeds up repeated reads and never freezes inputs or failures.
- With no `cache=`, a read caches its chain's leading deterministic maps on its own when one of them costs more to run than its records cost to read back and makes them from the record alone (a step that is `Costly`: a learned tokenizer's encoding), in `$DEW_DATA_CACHE`, else `data` in Dew's cache directory, under the same bound and eviction, in a root the process may write; maps that reject records are among them, a read by index reading back each input's outputs. A stream's fill takes only the room its root has free, evicting no generation, and stops there, since its corpus may be larger than the root. A stream reads it as it reads the steps it stands for, each shard's position saved as its reader saves it, so a position saved with it resumes without it and the reverse; a shard resumed mid-way computes its rest and keeps none of it, and a stream whose steps read their records' places caches nothing on its own. Its maps stop before a step that reads storage a record names by path (`External`: an image, video or audio decode of a path), which the record's content does not key, so a file replaced at the same path reads anew. A run reads the same records and keeps the same plan with it or without it, and where its local storage fails, or a record holds a value the codec cannot write, it reads on uncached; once a pass has read every record, the next run of the same maps over the same records reads them back. [`tools/benchmark_data.py caching`](https://github.com/AshishKumar4/dew/blob/0bbb9fdd54430500517321ff787cb5cba6ae8423/tools/benchmark_data.py) measured one finite pass read to its end computed, filling a cache and read back from the generation the fill published, each pass a fresh compile and every arm required to read each record once, the records the computed pass read: on an 8-core host 2000 documents of 700 words through a learned 4,000-token BPE took 1.3-1.6 s computed against 0.76-0.81 s read back by index and 3.0 s against 0.48-0.62 s in a memory read, the filling pass 1.6-2.3 times the computed one; 2000 PNGs decoded and resized 1.7 s against 1.7 s, so a decode is not `Costly`, besides an image a record names by path being read from storage its content does not key; a field selection of 16 records 0.03-0.04 s against 0.07 s. A step with no identity, a volatile step, a store that names no content and a dirty checkout cache nothing; a stream reads an automatic cache as it reads the steps it stands for, so a position saved with it resumes without it and the reverse. `Loading(cache=False)` turns it off for a run and `DEW_DATA_CACHE=off` for the process.
- `snapshot(url)` seals an immutable generation, including fetch outcomes, dedup results and a random step's draws (drawn once under `snapshot(url, seed=...)`, the seed in its manifest). A run that pins it resumes exactly. A write-through `cache(url)` prefix still holds no random step.
- A pool reads fetched records in one of two orders (`tests/test_multiprocess.py`). Fetched after the shuffle, each process fetches its own share, pass after pass, and the pool resumes on its own topology. Read from memory, every process fetches the whole catalog when the chain compiles and shuffles what it kept into one global order, which trains as the same records held locally do and whose count resumes on any number of processes, each fetching the catalog again as it compiles. Either replays exactly only while the server answers as it did: a pool whose processes kept other records is refused before it trains, while bytes that changed under the same records are read as they come. A sealed `snapshot(url)` replays without the server.
- Random stages draw from per-record keys, so augmentation is the same on every thread count and after a resume. Libraries with global RNG state (torchvision, albumentations) run through adapters that make seed and call one transaction.

## 9. Performance

Adjacent record steps (`map`, `filter`, `filter_map`, `random_map`, `flat_map`, `map_with_index`) lower as one Grain operator, as tf.data fuses maps and filters: one call per record for the run, so a step written after a filter runs where the steps before it do, on the read's threads or in its workers, and a run's one random step draws what it draws lowered alone. Dew passes `where=` predicates to the Arrow reader and runs `batched=True` maps over columns. The target is to beat plain Grain on every workload; each gate is published with its measurement. Measurements recorded with this design: planned text packing is 0.929× plain Grain on an A100, images 0.91 to 1.04×, and online CC3M fetch 45.5 images/s against 42.7 for the old loader. On four armada CPUs (2026-10-26, medians of five rounds against the unfused lowering in the same container), five record steps around a filter read 1.11× as many rows a second fused; a decision corpus of one JSON-lines file, streamed, read 1.8× and 2.6× the rows of no workers in two and four workers, where a read by more workers than its one shard was refused; and automatic loading read images as fast in four workers, one for each CPU, as in the eight the machine's core count gave Grain's pick.

## 10. Execution and storage contracts

These contracts govern the executor behind the `Dataset` surface. The chain is the one data API: a run reads the chain it is given, and run.json records it (`dew.data.records`). What the removed run-layer recipes chose for a run, a chain states:

- Order: `shuffle(seed)` and `repeat()` before the preset, or for packed rows after it (`presets.lm(..., batch=None)`, then `.shuffle(seed).repeat().batch(n)`); a streamed read shuffles in a window, `shuffle(seed, window=n)`.
- Holdouts: none unless written: `holdout(records=n)`, a hash fraction `holdout(f)`, `holdout(tokens=f)` or a store's own `holdout(split=name)`. A recipe's index fraction is `holdout(records=int(rows * f))` over the store's stated rows. A validation chain states its own settings: a token store's validation windows a window apart, `records=n` for a count.
- Defaults that differ from the recipes': `lm` packs first-fit with 32 open rows (`pack=None` reads plain windows); `images` neither augments nor stops on an image that does not decode (`augment=`, `rejects=False`) and decodes JPEGs whole (`draft=True`); `clips` fills missing sound with silence and drops what does not decode (`missing="reject"`, `rejects=False`); `host=(images.EncodeCaptions(),)` drops the caption strings a model does not read, and `EncodeCaptions(keep=CAPTIONS)`, a diffusion objective's own, keeps them beside as host text under the field `CAPTIONS` (`dew.data.images`, "captions") names, for a metric or reward to read.
- Caches: a preset's cache is keyed by its layout; for one shared across `seq_len`, cache the tokenized or rendered documents and pipe the cached chain (`ds.map(text.tokenize(tok)).cache(url).pipe(presets.lm, None, seq_len=...)`).
- Stores: a Hub or TFDS dataset is `Hub(...)`/`TFDS(...)` or an `hf://`/`tfds://` URL (`dew.data.sources.source`); a TFDS image store is given `decoders={field: tfds.decode.SkipDecoding()}` for the preset to decode and draft its images. A decoder made by `tfds.decode.make_decoder` is part of the store's identity by its function, output dtype and bound arguments; its function declares its identity (an `identity = "name@version"` attribute), as a cached step's function does, or the store keys no cache and its plan is no exact one. A token store is a committed export (`dew data export --tokenizer`, `text.export_tokens`), one split each; a `train.bin`/`meta.json` directory's ids are written once as one, its documents under `text` (`dew.data.sinks.export(rows, url, format="array_record", length_field="text", metadata={"token_store": True, "tokenizer": ..., "vocab_size": ..., "dtype": "int32", "eos_id": ...})`).

Dropped with the recipes, deliberately: the random record holdout, the default holdouts (the first 256 records, or a hundredth of the tokens) and `load()`'s named sources.

### Lowering and positions

The chain is analyzed once before readers open. Its plan chooses the lowering and records the facts that determine record order. The compiler resolves each configured factory once, refusing a missing key by name; the resolved step and the values it read enter the saved plan and cache key. `random=True` declares a random factory before it is resolved, so ordering and cache checks do not depend on opening data. Run-scoped metadata merges slot maxima across the training chain and every validation chain `fit` reads (`run_widths`), so every split reads in training's shapes.

| Lowering | Order and saved position | Resume |
|---|---|---|
| Global | Indexed or memory reads whose order is known globally; one global record count, each completed phase's order and end (and committed tokens on the token clock), and the current order's origin: how many of the count its own reader had not read when it opened, 0 but where a resume started the data again partway through a phase | The same global order can be divided among a different number of readers. |
| Per share | Streams and online count-changing stages; Grain's iterator state for each share | Share and interleave topology stay as recorded. An indexed per-share read's workers read its inputs in their order, so its position names no worker count and resumes on any; a stream's keeps the worker count it recorded. |
| Provisioned | A filtered or packed read whose rows, and a terminal pack's plan, are published once as a generation (`dew data publish`) and read back by index (`.cache(generation)`); a source whose index is provisioned (`dew data provision`) read by index, where every later step keeps a global order (no filter, flat map, windows, online packing or workers before the batch): it lowers to the global order | A new run resumes on any number of readers, as the global order does; a checkpoint a per-share read saved still resumes only on its own topology, and its refusal names this preparation. An unprepared per-share read resumes on other readers when it is read elastically (`.elastic()`, below). |
| Elastic | A per-share read written `.elastic()`: every reader reads the order one reader reads through its last step that is not a map of each record alone (a filter, an expansion, a pack, a draw, an index), and keeps every count-th row of each batch, its share, as HF's `split_dataset_by_node` reads a stream; the maps after that step run on its own rows alone, on its read threads | Its rows are one reader's and its position (`dew_replicated_position`) is the same on every reader, so a run resumes on any reader count that splits its batch. Each reader runs the steps before those maps over every record, so they cost each reader what they cost one. Its loading workers read its inputs a batch's count at a time, group k in worker k mod W, which Grain's interleave hands back in order: by index, or each worker reading the whole stream and keeping its groups, the stream's own position after the last group handed on its position. So neither the worker nor the reader count is part of its position. |

A run launched as several processes reads different rows from one process where its read is per share (a token-budgeted or filtered read, the decision preset's among them): each process reads its own share's stream, so the rows each step trains on depend on the process count. One process driving several GPUs reads the same rows as one GPU. `.elastic()` keeps the rows at any process count, at about 125 ms of host work a step on each process for the decision preset's read at 16 windows of 2048 tokens a step (one reader's whole step on every reader, measured on an 8-CPU host at 1, 2 and 8 processes), against the per-share read's cost divided by its processes; the per-share read stays the default.

A streamed file source exposes physical shards with immutable identities. The manifest is the sliceable root; readers and Grain workers take disjoint slices and read their shards one after another, or `cycle_length` of them at once where the chain writes `.interleave()` (16 where it names none). JSONL ranges start at line boundaries, and a JSONL or text store of fewer shards than its readers × workers is cut into that many, each the lines that start in an even cut of a file, as Hadoop splits a text file, so a corpus of one small file reads through every worker. CSV shards are whole files because a quoted field may contain a newline; indexed CSV uses a parser-built index. Parquet uses footer and row-group metadata. A stream's shards are the store's files, each read row group by row group as its reader reaches them, its footer read as it opens, so no footer is read before the first record but the first file's (FineWeb-Edu's default configuration's 2410 files waited 196 s for every footer where its shards were the row groups); its files are cut into their row groups only where readers and workers outnumber them, and their rows are counted off their footers only where a read needs them (a bound in examples, a read placed by index, an epoch's count), a read's threads at once. A raw Parquet store states no count of its rows, which only reading every footer finds. A reader holds the footers of the few files it reads. A pinned Hub revision names the bytes actually read; resolving a converted branch records that branch's revision.

Indexes, accepted counts, lengths and packing plans come from producer metadata or an explicit preparation job. Memory mode may compute them from its resident records. Training startup may scan a source when `fit` provisions its missing index, which it does where the source can build one, and otherwise reports the read mode it cannot have; a compile with provisioning off suggests `dew data provision` or `provision=True`. A read nothing can prepare is refused as such before any read; one a preparation provides is refused naming the artifact, the bytes preparing it reads where its store states them, and the command to provision it. Length grouping reads lightweight length metadata; global packing at scale reads a published sharded plan. Heavy transforms run once per consumed record.

The saved plan includes its format version, lowering, source snapshots, stage identities, order, mixture weights and accounting rule, packing policy, derived-order fingerprints, cache generations, volatility and relevant topology. It holds what decides the rows and nothing of the checkout or the machine: a step outside Dew that declares no identity is held by its code's bytes, with those of the modules of yours it imports, in its module or in its body (`from .helpers import scaled`), the packages around them and what they import in turn, all read from their files without running one, and with what a loaded one holds beyond what its file says (a value the program set on it), all compared by an exact resume, with what that code reads of a class's annotations (`typing.get_type_hints(RowSchema)`) as the read answers; a step whose code imports a module by a name it computes, reads the annotations of a value it does not name (`type(row)`), or takes an attribute by a computed name from one that is neither its row nor its own instance (`getattr(SCHEMAS[kind], field)`), resumes exactly only if it declares an identity; Dew's revision, its lock, the interpreter and the platform are recorded by the checkpoint step beside the position, and a resume warns where they changed. Two runs of one command on one checkout save the same position bytes. The configuration distinguishes mapping key types, lists and tuples. NumPy masked arrays retain their masks and fill values. Each step's configuration is described once, in the plan's manifest, and its order holds each of its stages by the place of the step that describes it. The plan's format is version 20, and a run saved under another is refused, naming both ways on: the Dew that wrote it resumes it, or a new run goes on from its weights and reads its data afresh; a relaxed resume starts its data again. A run records the version its positions are saved under (`RunConfig.data_plan_version`), this Dew's; the data layer reads by it alone. What decides which rows come next is recorded as rules (below), so a change to one is a new value of that rule, not a new version. Resume checks the plan before opening readers. A global record count can survive an environment change only if its semantic plan and derived order are unchanged; the change is recorded. Per-share replay also needs the same environment.

A dtype in a step configuration is identified by its scalar type: `jax.numpy.bfloat16` and `numpy.dtype("bfloat16")` describe the same transform. A checkpoint or published generation written with either spelling can be read with the other; changing the dtype changes the transform.

#### The rules

A plan records, by name, the rules its read takes its next rows by, only those it uses. Each
rule's value is an identifier stated once, beside the code that implements it, and read by both the plan's
writer and a resume's comparison; a behaviour change of a rule is a new value there. A resume whose saved
value of a rule differs from this Dew's is refused, the refusal naming the rule and both values.

| Rule | Value | Owner | What it decides |
|---|---|---|---|
| `identity` | `typed-fields` | `dew.data.plan.IDENTITY` | The class and deciding fields identify a step, including the types of its mapping keys and sequences, its callable bindings and array contents. |
| `shuffle` | `corpus-key` | `dew.data.lowering._Build.SHUFFLE` | A shuffle's seed, keyed by its corpus's own key in the mix that reads it, or a named chain's. |
| `mix` | `declared-order` | `dew.data.mixing.MIX` | A weighted mix's schedule: Grain's whole proportions, members in declared order, each window permuted by its seed. |
| `dealing` | `input-order-groups` | `dew.data.elastic_order.DEALING` | How loading workers that read inputs in their order are dealt them: consecutive groups in turn. |
| `grain` | Grain's version | `dew.data.readers.GRAIN` | The Grain whose iterator states a per-share position holds. Another Grain's position is restored at once through the iterators that own its state, and refused, naming both versions, where they cannot read it. |
| `phases` | `stamped` | `dew.data.dataset.StepPhases.CONTINUES` | How a phase on its own stream continues a corpus an earlier phase shared: from the draws the run trained. Recorded in a read of phases' position. |
| `batched` | `counted` | `dew.data.pipeline.BatchedGroups.REFUSALS` | How a batched step's group it makes no rows of is treated: refused as an empty expansion and counted where the step stands, its examples carried to the next row. Recorded in the plan of a read through a batched step. |
| `expanded_draws` | `row-place` | `dew.data.handoff.EXPANDED_DRAWS` | How a random step after an expansion draws in a read in its inputs' order: by the row's place among the rows handed on, as every read keys a draw (Grain's `random_map`), whatever its count of workers. Recorded in the plan of such a read. |
| `best_fit` | `declared-fields` | `dew.data.pipeline.Pack.RANKING` | A best-fit pack with independent axes scores only the declared fields. Recorded when counting examples or numbering documents adds private fields that older readers included in the score. |
| `phases` | `drawn` | `dew.data.lowering._Build.DRAWN` | How a phase of one global order continues a corpus an earlier phase read out of order: past the places its order's twin of draws says the run trained. Recorded in the plan of a phase that draws past any. |
| `balance` | `contiguous-shard-strata` | `dew.data.pipeline.WorkBalance.DEALING` | How a balanced batch deals a window's rows: each step takes one contiguous block of `batch` like-ranked rows cut into contiguous strata across the read's row shards, eliminating max-vs-mean barrier skew across synchronous microbatches. A position that names another dealing, or none, is refused. Under a batch ramp its windows fall where the ramp's steps do (`dew.data.balance.Dealing`: each stage's steps from its first record, a phase's or restart's from where the run opens its order), so every step the run takes is one the balance dealt and a position saved at any step resumes over any shares or row shards; the plan names those steps (`derived.balance_steps`), and a position dealt otherwise is refused. The stages written after a balanced batch run on the batches the balance deals, in their written order (`dew.data.balance.dealt_after`, one plan for the indexed and the elastic read). Unramped, that is every one of them: a random step draws for each dealt batch at its place in the dealt order, and a shuffle, slice, take or repeat moves the dealt batches where it is written. Under a batch ramp, whose steps the balance deals out of the read's batches, the stages that move batches move the read's whole batches first, a short one filled (`derived.balance_order`, `batches-delivered`), and the balance then deals the ramp's steps out of them; the random steps run after, in their written order, on the batches it deals, each drawing for a batch at its place in that order, 0, 1, 2 and on, whatever rows the moves brought into it. A batch function's output has no inverse that gives back its rows, so no random step runs before the balance deals them; a host batch step (a map after the batch) runs last in either read, on the batches it hands over. |
| `balance_work` | `laid-documents` | `dew.data.pipeline.WorkBalance.LAID` | How a balanced batch reads the work of windows a step lays out itself (`dew.data.pipeline.LaysOutWindows`, a decision's rows): by the documents the step laid them out in (`LAID_DOCUMENTS`), a grouped window's rows each a document, where an earlier Dew read such a window as one document. Recorded in the plan of a balanced read over such windows whose balance names no field. A position that names none was dealt by the earlier work: a read restored to it deals the rest of its order by that work, a later phase follows what it trained by it, and the positions it saves name none either (`dew.data.plan.SINCE`). A new read deals by the documents. |
| `balance_fields` | `stated-fields` | `dew.data.pipeline.WorkBalance.CARRIED` | How a balanced batch naming no field names the token field it reads its rows' work along, and the columns of its layout it reads: by the name the rows reach the batch holding it, or its layout, under, past every column step (`rename_columns`, `remove_columns`, `select_columns`), each column projected as the step projects a record, so a column a rename writes over is no field's, and by those of the field's own layout columns that reach the batch (`dew.data.balance.RowWork.layout`: none where none does, the field read by its size; a join's, those its chains all hold alike), and past every step that states its facts the fields it holds as the rows' facts state them, one it leaves of no fixed shape among them, where an earlier Dew read a pack's field by the name it was packed under, its layout by whatever columns the batch held under that name. Recorded in the plan of such a balanced read wherever it reads otherwise than a position naming none would. A position that names none was dealt as the Dew that saved it read it: a read restored to it deals the rest of its order so, and the positions it saves name none either (`dew.data.plan.SINCE`). A position naming an earlier value is read on as the Dew that recorded it read it, and the positions it saves name that value (`dew.data.plan.EARLIER`): `arriving-names`, the first, which projected each column alone and took a pack's windows to hold segment ids and positions of each of its fields (`WorkBalance.ARRIVING`), `projected-names`, the next, which read the field's layout by its name (`WorkBalance.PROJECTED`), and `projected-layouts`, which gave a step that states its facts each field with None for its shape and read one the step left of no fixed shape as gone (`WorkBalance.LAYOUTS`). |
| `completion` | `boundary-held` | `dew.data.completion.HOLDING` | How a shuffle or a balanced batch holds the counts of the examples a run counts (`dew.data.completion.held`): past a layout cutting an example across windows or a step that makes several rows of one, each count waits for its example's every unit (a row before the batch, a batch after it), an indexed order's held in place so it stays indexed. A reader names it in the positions it saves where its own lowering holds counts otherwise than a Dew before it did (`dew.data.lowering._Build.holding`: in place, a batch at a time, past a split, by another reach), and compares it as it restores a position, on the read it makes there (`dew.data.plan.lowered_alike`); a read that holds as before names none, so its earlier positions resume. |
| `windows` | `pass-remainder` | `dew.data.plan.WINDOWS` | How a window shuffle a read draws by index over an order that ends windows each pass: in windows of its own, the last holding the pass's remainder, so each pass draws each row once (Grain's drew a short last window as a whole one, wrapping past the order's end into its first rows). A length the window divides, and an order that never ends, draw as before, and name nothing. A reader names it in the positions it saves where its own lowering drew such a shuffle of a length the window does not divide (`dew.data.lowering._Build.reordered`), and compares it as it restores a position it read into, on the read it makes there, before the reader changes: a position it refuses leaves it reading on as it stood (`dew.data.plan.lowered_alike`). |
| `passes` | `after-shuffle` | `dew.data.plan.PASSES` | How a training read cut per share repeats an order its chain repeats nowhere where it begins with a whole shuffle (maps and a cache before it keeping each row in its place): past that shuffle, so each pass draws each of the share's rows once in an order of its own, as `shuffle(seed).repeat()` reads them (a Dew before it repeated the share under the shuffle, whose draws over the endless repeat took the rows with replacement). A read that begins with no such shuffle repeats at its root as before, and names nothing. A reader names it in the positions it saves where its lowering repeats so (`dew.data.lowering._Build.passing`), and compares it as it restores a position (`dew.data.plan.lowered_alike`). A position that names none was read by the earlier repeat: a read restored to it repeats at its root, and the positions it saves name none either (`dew.data.plan.SINCE`). |
| `stream_passes` | `own-epoch` | `dew.data.plan.STREAM_PASSES` | How a repeat of a stream reads the indexed rows under it (a repeat a chain states past a step that streams, or the one a training read adds before its batch past a pack or an expansion, whose passes stay finite): each pass reads its own pass of those rows (`dew.data.passes.IndexedStream`), as a repeat of them reads them, so a whole shuffle and a random step draw anew each pass, while every other step restarts each pass as it started the first, a pack ending each pass with what it holds. Each pass's place among the rows' passes is in the position (`dew.pass`, which `dew.data.mixing.rewound` moves on as the repeat rewinds). Rows that never end, as a training read repeats a mix's member, have no later pass (`dew.endless` in its place): a cut mix repeated reads each member on where the last pass left it, and a cut of such rows (`dew.cut`) restarts its count each pass over them read on. A Dew before it replayed the first pass's draws in every pass, Grain's repeat of a stream restoring the pass's start; a read restored to a position naming no rule reads on so to its end, and saves positions naming none. A reader names it wherever its lowering repeats a stream (`dew.data.lowering._Build.repeated`), and compares it as it restores a position (`dew.data.plan.lowered_alike`). |
| `stream_draws` | `pass-counted` | `dew.data.plan.STREAM_DRAWS` | How a random step draws over a stream a repeat reads each pass of as its own: on from the rows it drew for in every pass before (`dew.data.passes.Drawn`, its count in the position beside Grain's, which `dew.data.mixing.rewound` carries past the pass and a lazy reader's part carries as it opens again), so each pass draws anew, as a read of indexed rows and the read's own repeat draw. A Dew before it drew each pass's rows as its first pass drew them; a position it saved names none, and a read restored to one reads on so to its end. Recorded wherever a random step draws over a stream. |
| `native_draws` | `pass-counted` | `dew.data.plan.NATIVE_DRAWS` | How a random step a program's own Grain step makes (`Pipeline.grain`) draws over a stream a repeat reads each pass of as its own: on from the rows it drew for in every pass before, wherever among that step's datasets it draws (`dew.data.passes.Drawn` marks the step's stream, and `dew.data.mixing.rewound` and a lazy reader's reopened part carry every random map's count within it), as `stream_draws` has Dew's own random steps draw. An elastic order that opens its stream afresh each pass (`dew.data.elastic_order._StreamOrder`) carries every random step's count to it too. A Dew before it drew each pass's rows as its first pass drew them; a position it saved names none, and a read restored to one reads on so to its end. Recorded wherever a program's Grain step makes a stream, and wherever an elastic order reads one. |
| `native_passes` | `own-pass` | `dew.data.plan.NATIVE_PASSES` | How a program's own Grain step reads each pass a repeat reads as its own: its input, opened afresh within it (a program's lazy iterator, whose position holds it unopened at a pass's start), draws on from the counts the rewind handed it (`dew.data.passes.Drawn`), and each of Grain's conversions of indexed rows within it (`to_iter_dataset`) reads them a pass at a time, as Dew's own read of indexed rows does (`dew.data.passes.passing`), so a random map over them draws each pass anew. A random map a program's lazy iterator holds above the step's input, which nothing of Dew's opens again, replays each pass, said once. A Dew before it opened each afresh and read each conversion from its first row; a position it saved names none, and a read restored to one reads on so to its end. Recorded wherever a program's Grain step makes a stream. |

A streamed source's shards, the ids it reads in turn, are recorded as a fact of the plan (`{source}/shards`,
`ShardManifest.digest`), compared as every derived fact is. A phase of one global order continues each corpus
from the first place the run did not train of it, a slice of its recorded order; where it reads on in order,
that place is the count of records the earlier phases' mixes drew of it, and it needs no rule. Where an
earlier phase moved its rows after its mix (a shuffle there, or a slice, take or repeat), its first records
are no prefix of each corpus's draws: the earlier phase's order is traced once more over each corpus's places
(the same mix, shuffles and slices, over the place each record is drawn at, where the corpus's chain first
repeats), and the later phase starts past the first place it did not train and draws past those after it
that it did. Each record is then trained once across the boundary, none lost. The trace costs one lookup a
record the earlier phase read, once as the later phase is compiled or, on the token clock, opened.

#### Resuming data: relaxed or exact

A run chooses how its resume treats its data (`TrainerConfig.data_resume`; on the command line
`--trainer.data-resume exact`). Either way its
parameters, optimizer state, step, schedule and random state resume as they were saved; the choice is the
data's alone.

- `relaxed`, the default: the data goes on at its saved position where its plan still makes the same rows
  (a source or step with no identity is taken as unchanged). Where the plan differs (a rule, a fact, the
  order, the sources or steps, the topology, or a version this Dew does not read), the stream starts again
  from the beginning of its order, and the run says so: a warning names each part that differs, and the
  run's records hold it (`DataRestarted`). It guarantees the model's state, not which rows come next. Data
  read in stages starts again at the stage the run's progress stands in, opened at that stage's own start,
  every boundary still where the run's progress places it: phases on the step clock at the run's step,
  phases of one global order and a batch ramp at the records the run read, a token schedule's at the
  committed tokens (a global position's `origin` holds how far into its phase the stage's reader opened).
  A run bounded in examples ends at the step its own count reaches the bound, that step's rows trained whole,
  so it may count past the bound by part of its last batch.
- `exact`: any difference refuses the resume, naming it, and a source or step with no identity is refused
  too, since nothing checks it. It guarantees the rows that come next are the ones the saved run would have
  read.

`compile(..., resume=)` takes the same two values for a loader compiled by hand: `relaxed` reads on from a
source with no identity, and a differing plan raises `PlanChanged`, naming what differs, which a run's
relaxed resume catches.

A callable without a stable identity makes exact replay unavailable. A declared identity is required at a persistent cache boundary. A newly completed cache never changes a stopped run's saved lowering or order. Reading its generation is a new run's choice.

### Rejection and accounting

Rejecting stages drop records before mixing and count them by source and reason. Mixture shares count accepted records or committed valid target tokens, as requested. Packing happens per source before token-weighted mixing. With a stated target total, an indexed draw uses `weight / mean targets per row`. A per-share read uses that schedule only when every member states it has no zero-target rows: those reads discard zero-target rows before drawing. Otherwise a checkpointed deficit scheduler selects the source furthest below its requested share; ties go to the lower source index. The deficit rule needs no estimate and no warm-up: the shares hold exactly at every window boundary, to within one window's tokens. It is deterministic, since the counts come from the data, and its state is the per-source delivered counts, saved in the iterator's state beside the sources'. Zero-target windows are rejected before a deficit draw so they cannot stall that scheduler. A short validation split with no complete window ends an otherwise populated mixture without pricing it; training refuses an empty member. Each member draws its randomness under its `named()` key; an unnamed member goes by its place among the unnamed members, and two members of one name by their order. A per-share mixture whose later stages keep each member's state (no shuffle window or packer above the mix) resumes across an edit of its member list, each named member at its own position; a global order, or a chain that buffers mixed records, resumes only an unchanged list. Per-member attempted, accepted and rejected-by-reason counts log under that name; a corpus or member whose rows a counter weighs in tokens (a mixture measured in tokens, a layout's windows) logs the valid target tokens weighed (`data/weighed_tokens/<label>`), a later step's refusals of them counted under `data/rejected`. A position saved before these counts counts them from its resume.

An epoch is one pass over the source's records: a record a step rejects (an image that does not decode) is read by the pass, its consumption carried by the next row kept and its rejection counted under `data/rejected/`, so an epoch budget needs the source's record count, not an accepted count. A mixture's member is counted as its rows leave it, so a member that rejects knows no pass ahead and its epochs are refused; a run bounded in examples counts the rows it kept. A run bounded in steps or tokens whose cadence reads its passes (`compile`'s `count_passes`) counts them where its epochs would: its read marks each source example it consumes where a pass is counted and bounds nothing (`dew.data.bounds._counted`), so its order, its repeats, its batch and its rows are those of the read counting none. The mark is a step of its plan and of its reader's saved state, so a position saved by the same chain counting otherwise is a plan that changed: a relaxed resume reads its data from its start, an exact one refuses. A read whose count would drop or hold back what it marks (a native step after the mark, a shuffle after a layout after it) or cannot be placed (phases, a corpus that packs inside a mix) counts no pass and reads as before.

A run bounded in examples (or epochs of a read with no record count) counts each source example once every window holding a piece of it is delivered. A concatenating pack, or windows over a stream, cut an example across windows. Each window's tokens count at the last window holding them, and each share lays out only its own examples. A memory read holds the bound before such a layout when a shuffle draws its windows. A shuffle after the layout can draw the window holding an example's count first, so the count waits until every window that can hold a piece of the example has been drawn (`dew.data.completion`). A stream holds no more of them than its shuffle window. A memory read reads its share's windows twice and releases each count where its shuffle draws the last of them.

A mixture bounded in examples tags each row with the member it was drawn from. The examples a row completes carry their member wherever counts go: through objective steps, batched steps, a layout (each token says by id which document it is of, and the layout keeps each document's examples by member until the window holding its last token takes them) and the completion of shuffled windows. Each member counts its examples where their rows are delivered, and what a step after the mix refuses of its rows under its own name.

Long text is chunked before packing. A long conversation is chunked by default, every turn kept; truncating or filtering it is an explicit preparation choice, and every per-position field is cut with the ids it describes. An over-length RL prompt keeps its tail by default; filtering it is an explicit choice, counted as a rejection under its reason. `SegmentLayout.joint_row` cuts a decision row's state to `max_state_tokens`, when set, and to the room the framing, media and schema leave; it keeps the schema whole and drops a row that still passes `max_len`. `SegmentLayout.marker_row` and `SegmentLayout.state_first_row` also cut question instructions and option text. Each source reports `data/truncated/<source>`, the share of records a preparation stage marked cut; `data/rejected/<source>/<reason>`; and `data/chunks_per_record/<source>` for chunked text. A read warns when a source's rejected share passes `warn_over=` (1% by default).

Validation reads a finite canonical order through the same executor. `take(n)` counts accepted rows before a topology-dependent share cut, so changing the reader count does not change the held-out set. Training-only augmentation and host steps stay on the training chain. Shared steps are written once before the split.

### Cache identity and publication

The artifact key is a canonical dependency manifest: resolved source snapshots and immutable file versions, stages in order, the Dew revision and lock, Python and platform, external stage identities, processor and template revisions, and codec/schema version. A step whose module is not in Dew contributes its qualified name, the sha256 of its module's source file, and a declared `identity="name@version"`; without one the cache refuses it, since the Dew revision does not cover that code. A memory source contributes the sha256 of its records serialized in order. A torch dataset's content cannot be hashed without reading it, so caching one needs `identity=`. A tokenizer and template contribute the resolved repo revision and the sha256 of every file read. A diagnostic recomputation is not proof that a cache is current.

Indexed rows are identified by source index; streamed rows by physical shard and row; expansion outputs by input identity and output number. These identities do not depend on worker ownership or shuffle. A source without immutable identities keeps fills separate by execution plan.

Writers publish immutable shards and segments. Each input has a completion record with its fan-out and output digest, including rejected or empty outputs. A sealed writer certifies its segment sequence. A generation is published only after coverage of every source input, its outputs and referenced shard checksums has been established. The immutable index and packing plan are written first; one conditional manifest update commits them. Readers follow that manifest to a single generation. Missing or corrupt committed objects fail at the read boundary.

An accepted-index manifest certifies only the stages in its prefix. A later rejecting or expanding stage still needs its own lowering. Volatility is declared (`volatile=True`), never inferred from what a step does. The saved plan reads it on whatever step a stage runs: a map's, a predicate's, an expansion's or a random step's. Network fetches remain volatile during training; a cache never freezes a failed fetch. A sealed snapshot records the outcomes and bytes needed for exact replay.

The spool, downloaded-file mirror and retained local generations have separate byte budgets. Active readers pin the files they use. The spool holds transformed shards not yet uploaded, pinned until verified. The mirror holds disposable downloaded shards: least recently used first, with pins for the shards an active reader holds, single-flight downloads and bounded look-ahead. Retained local generations are evicted least recently used among those no running process has open; remote generations are untouched. While a full spool stops admission, the artifact stays filling; some of the paths that stop it log a warning. Uploads retry with backoff through `Store.put_immutable`; `close` cancels queued uploads and abandons unfinished ones, and an upload already in flight may finish after it. The trainer reports data wait (`train/data_wait_ms`). The cache keeps admission, spool, upload and mirror counters. Each fill logs its report as it ends, in the process that filled it, a loading worker's too: whether it still admitted records, its spool, the bytes it uploaded and their rate, and the uploads it abandoned; a run's data metrics add what its process's mirrors did: hits, misses, downloaded bytes and waits (`data/mirror/...`). A full spool stops admitting cache writes by default and training continues; blocking is an explicit choice. Upload work belongs to the reader's resource lifecycle and closes with it.

### Storage and native integrations

Sources, cache roots, manifests and sinks take fsspec URLs. A file a producer declared (an export's manifest, a source's `file_info`, a cache generation's) is read as declared (`dew.data.declared`): Parquet and Arrow files on S3 or GCS through Arrow's own clients, each read of a fragment between two reads of the file's version, an ETag or a generation, and refused where it moved: of a file of many row groups they read a column 5.6x (S3, Overture's places, 730 MB in 256 row groups) and 5.3x (GCS, 311 MB in 256 row groups) faster than Dew's reads held to the version, while of one row group (GCS, a 386 MB NYC taxi part) they take 1.3x as long ([`tools/benchmark_data.py declared`](https://github.com/AshishKumar4/dew/blob/0bbb9fdd54430500517321ff787cb5cba6ae8423/tools/benchmark_data.py), row 2991); any other remote file held to a version through Dew's ranged reads of it; a local file through Arrow's reader of the descriptor checked against its digest; an ArrayRecord shard, whose reader opens paths, from a checked copy, a local file's own and Dew's mirror's otherwise; a Hub repository's files at a commit. A declared GCS ArrayRecord shard is read from the mirror's checked copy, not by ArrayRecord's own GCS reader between two reads of its generation: of a 300 MB shard of 100 KB records, cold, the mirror takes 9 s to download and read any number of shuffled records, and the native reader 0.17 s a record, 3.9 s for 16 and 178 s for 1024 ([`tools/benchmark_data.py declared-shard`](https://github.com/AshishKumar4/dew/blob/0bbb9fdd54430500517321ff787cb5cba6ae8423/tools/benchmark_data.py), row 2991), so a copy pays for itself past about 55 records read while the mirror holds it. A global shuffle over more shards than the mirror's byte budget holds can evict a copy before that; that case is unmeasured. An undeclared file is read by the native ArrayRecord and Arrow readers where they support its scheme, and through fsspec otherwise. Connection setup is resolved at first use. Dew reads storage profiles from `storage.toml` in its configuration directory (`dew._cache.dew_config_dir`), or `$DEW_STORAGE_CONFIG`, on the first `Store.resolve` and registers each named protocol once; a malformed file fails that resolution. Profile URLs work with native fsspec after that. A profile whose environment variable is unset is refused when a URL first uses it, naming the variable. Records also hold the non-secret options (endpoint, region) and never the key. Importing a module does not read storage configuration.

Transport caches use fsspec URL chaining, such as `filecache::s3://example/data/` or `blockcache::hf://datasets/example/data/`. Dew's `dewcache::` adds byte-bounded eviction, reader pins and single-flight downloads. This disposable file cache is separate from transformed artifacts and their dependency manifests.

One publisher commits cache shards and exported datasets. ArrayRecord closes a local shard before uploading it; Parquet uses `pyarrow.dataset.write_dataset`; any other format is a native writer of the caller's, `export(rows, url, format=writer)` (`dew.data.sinks.Writer`), handed the rows as one Arrow stream (`pyarrow.RecordBatchReader`, which Arrow's, Delta's, Lance's and DuckDB's writers take and a Spark session reads as a table) and writing files of a format `Files` reads; Hub writes use a commit with a parent revision. Each sink publishes its manifest after the immutable shards, listing the files its writer wrote without the hidden ones (`_` or `.` first, as Hadoop's checksums are), so a writer that stops leaves nothing committed. Spark and Ray exchange large datasets through Parquet. A `_SUCCESS` marker is written too, so Spark and Hadoop readers see a committed directory. Spark's normal output is a Parquet directory with `_SUCCESS` and `key=value/` partitions; `Files(..., spark=True)` reads it as a `pyarrow.dataset` source with `partitioning="hive"` and refuses a directory without `_SUCCESS` as uncommitted. Delta uses its table log and records the table version; WebDataset reads tar members grouped by key. Resumable library iterators use `from_iter` and the library's own state.

Publication is qualified across interrupted shards, segments and manifest updates, concurrent finalizers, conflicting duplicates, full spools and external upload failures. [Testing](testing.md) owns the shared behavioral requirements. Performance comparisons use the same workload against plain Grain and report accepted throughput, first-batch latency, host memory, transform calls, remote read amplification and device-timeline idle time. Warm-up, compilation and replay are reported separately from steady execution.

On multi-socket hosts, placement is measured with each GPU's data workers and their memory local to its NUMA node. Keep that placement only where the end-to-end workload improves. The execution contract places IO-bound stages on thread pools and CPU-bound stages on process pools, as each stage declares it, never inferred from what its step does: `map`, `filter_map` and `flat_map` take `pool="threads"` or `pool="processes"` for a record step (a fetch's `threads=` is a thread pool of its own size). Adjacent record stages declaring one pool run as one on one pool, each record of a read's stream crossing to it once (a fetch runs alone on its own threads; a memory read's preparation runs each stage on its pool), their records delivered in the order they were read, at most the pool's size in flight, the bounded queue that holds the read back while the pool is busy; a saved position stands before the oldest record not delivered, so a resume reads those again. Its records come as a stream, so a read through it is cut per share, an indexed read's too, and an elastic read runs it where its order is read. A process the pool started is handed the step once, as it starts, and each record alone after; as its reader closes, a process or a thread whose step still runs finishes that record and is waited for, and a process ends with its reading process if that ends first. A process that dies fails the read, never leaving it waiting. A thread pool holds the standard library's default over the process's CPUs (the CPUs and 4, at most 32), a process pool a process a CPU, the CPUs this process may run on bounded by its affinity and cgroup (`Host`); processes start afresh (`spawn`, as a process JAX runs in forks unsafely), so a process stage's step must pickle into a process started afresh, and one that does not, or that names a function or class of a `__main__` no such process can import (a notebook's cell, `python -c`), is refused as the stage is declared, as is a pool for a step the reading process keeps counts of (a cut into chunks) or one a `Configured` stage resolves. A daemonic loading worker, which may start no process, runs a process stage where it reads. This holds in a publication's pass (`iterate`, export, a cache's build), a memory read's preparation and a training read alike; a process pool before a cache is refused, as a cache fills in its reading process, writing each input as its steps make it (threads before a cache fill it on them, several inputs at once, each written in its order), and composes the existing chain and publication path; the declared pool is no part of what the stage computes, so the plan's identity is the same. The [roadmap](../roadmap.md#data) tracks the locality qualification and mixed-stage executor work.
