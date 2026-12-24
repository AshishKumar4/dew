# Decision models

A decision model answers typed questions about a state in one forward pass. It generates no text: each question names its options, the model scores every option at once, and the answer is a probability distribution over exactly those options. `dew.decision` covers the three question types of TypeSafe's Jev API, and it loads [Laya](https://huggingface.co/convaiinnovations/laya), an open decision model built on ModernBERT-large, as a native Dew model.

| Question | Options | Answer |
|---|---|---|
| `Noul(instructions)` | false, true | `noul`, the probability of yes |
| `Choice(instructions, criteria)` | 1 to 255 named options, each with an optional description | `choice`, the most likely option |
| `Score(instructions, criteria)` | one or more ordered levels, lowest first (or an object keyed by numeric level) | `score`, the expected level, from 0 |

How many options a model can answer is its layout's: as many as its labels or readout letter (a release's codes), or as many as its rows' room holds where it letters none. Jev's own endpoint takes a choice of 1 to 255 options and a score of 1 to 10 levels as a list, and `systemone(..., strict=True)` holds those bounds.

## Answer questions

```python
from dew.decision import Choice, Decide, Noul, Score

decide = Decide.from_pretrained("convaiinnovations/laya")
answers = decide("Hi, we were billed twice for March and I want it reversed today.", {
    "department": Choice("Which department should handle this?",
                         criteria={"billing": "invoices, refunds", "technical": "bugs, outages"}),
    "urgency": Score("How urgent is this?", criteria=["not urgent", "soon", "blocking"]),
    "churn_risk": Noul("Does the user threaten to leave?"),
})
answers["department"].choice        # "billing"
answers["urgency"].score            # the expected level, between 0 and 2
answers["churn_risk"].noul          # P(yes)
answers["department"].probabilities # one probability per option, in the question's order
```

Each question and the state form one row. Laya's layout puts the question first, then a marker token before each option, then the state, and the model reads each option's score at its marker. To answer many requests together, call `decide([(state, questions), ...])`: their question rows are packed, shortest first, into passes under a token budget, the passes and compiled programs a scoring server runs, so a call and a server share one path. A choice with more options than one row holds comfortably, such as a 77-way intent question, can be decided in rounds with `decide.tournament(state, questions)`: the options are split into groups of 16, and each group's winner goes to a final.

`systemone` takes and returns Jev's wire format, so a client written for Jev talks to a `Decide` task unchanged:

```python
decide.systemone({
    "state": "I was charged twice for March, fix it today.",
    "questions": {
        "team": {"type": "choice", "instructions": "Which team handles this?",
                 "criteria": {"billing": "payments", "technical": "outages"}},
        "urgent": {"type": "noul", "instructions": "Is this urgent?"},
    },
})
# {"model": ..., "answers": {"team": {"type": "choice", "choice": "billing",
#   "probabilities": {"billing": 0.97, "technical": 0.03}, "confidence": 0.94},
#   "urgent": {"type": "noul", "noul": 0.91}}, "usage": {"input_tokens": ..., "output_tokens": 0}}
```

Every number in a response is rounded to four places. Three options change what a response holds:

- `strict=True` answers exactly as Jev's endpoint does, with only its fields.
- `details=True` adds what Laya's server adds: the confidence of a noul, whether a gated answer abstained, and how much of the state fit in the rows.
- A looped backbone with an exit threshold (`with_passes(..., exit_threshold=t)`), whose labels are read at an answer cue, adds each answer's `exit_pass`.

A request can carry two more fields, which `strict=True` drops:

- `context` is any JSON that a task with context layers reads beside the state. One longer than the task's `context_length` keeps its first tokens, and the response reports both counts as `usage.context_tokens` and `usage.context_kept`. With `whole=True` it is refused instead.
- `images` is a list of PIL images or encoded images, bare or as `data:` URLs, for a backbone that reads images. `decide(state, questions, images=[...])` takes them too.

A looped backbone, which runs its layers several times, can stop early on easy rows. `decide.scoring(confidence_exit=ConfidenceExit(threshold=0.9, after=1))` reads each row's answers after the first pass. A row whose answers all have a top probability of at least 0.9 stops there, and the others run every pass. The answers match those of a request run at one pass, or at all of them. A row within a few parts in 10,000 of the threshold runs every pass, because rounding could put it on either side.

Each answer reports the pass it was read at (`exit_pass`). Rows packed into one window stop separately, and the window leaves the batch once all its rows have stopped. The server's metrics count the windows each later pass ran, under `served/passes/<shape>/loop_width/<windows>`. A loop of your own can use the same rule through `Loop.drive`.

`systemone` also takes a list of request bodies and returns their responses in order. Each response is the one its body would get alone, and a body Jev would refuse gets its `ValueError` in its place while the others are answered. The rows are scored together: a pass packs whole rows into a few windows of fixed length, and each row attends only to its own tokens.

The task's `Budget` sets how much one pass holds and which window shapes the task compiles, one program for each shape. By default it uses two window lengths, the layout's and a quarter of it (`lengths=2`), each at two window counts (`counts=("eighth", "most")`), so four programs. Each can take minutes to compile for a large backbone, so you may want fewer:

- `Budget(lengths=1, counts=("most",))` compiles one program.
- `counts=(1, "most")` gives a lone request a small pass of its own.

A call compiles only the shapes it needs, when it first needs them. A server from `ScoringServer.from_task` answers its first request as soon as that request's programs are ready, and compiles the rest in the background; `ahead=True` compiles all of them first. If you know the requests in advance, submit them and call `server.compile_waiting()` before `server.run()`, which compiles exactly the shapes they need. A pass with images still compiles when it first runs, and rows with images share a pass only when their lengths and images match.

One long window often wastes less padding than several short ones. That holds with Dew's attention templates and FlashAttention, which skip the space between rows. XLA's attention computes the whole window, so a long one costs its full square there.

Dew ships no HTTP server of its own, but `systemone` is all one needs. `examples/serve_decisions.py` serves it with Starlette, at Jev's `POST /v1/systemone`, with Jev's 422 for a request it refuses and an optional bearer key. It answers concurrent requests together through Dew's serving engine (`dew.inference.Engine`), whose scoring kind (`dew.inference.ScoringServer`) runs one forward pass a turn over the rows waiting, at most `--batch-rows` rows and `--batch-tokens` padded tokens a pass; a request whose rows outrun one pass carries the rest to the next turn, so a long backlog never holds the engine's other kinds back:

```bash
uv pip install "dewml[serve] @ git+https://github.com/AshishKumar4/dew" \
    --extra-index-url https://pypi.dewml.dev/simple
python examples/serve_decisions.py --model convaiinnovations/laya --port 8000
```

A server whose requests come one at a time wants each pass as small as its request, and compiled before the request comes. `--batch-lengths` counts the window lengths a pass may take, the layout's and its quarters, so a short request runs a short window. `--batch-counts` names the window counts each length compiles. `--batch-options` is the most options a question offers, which every pass pads to. `--ahead` compiles every pass before the server listens:

```bash
python examples/serve_decisions.py --run runs/tickets --dtype bfloat16 \
    --batch-rows 1 --batch-options 235 --batch-lengths 6 --batch-counts most --ahead --shared-state
```

A causal backbone whose head reads each question at its own tokens can read a request's state once for all its questions (`SegmentLayout.shared_state`, `--shared-state`). Rows in blocks can too, where the question starts a block of its own. A pass also lays the rows of different requests over one state together, each question reading that state and itself alone.

`decide.scoring(kept_parts=n)`, or `--kept-parts n`, keeps the decode caches after the last `n` states on the device, so the next request over one of them runs only its questions. A looped backbone keeps each pass's cache. This suits requests that ask about one state again, one after another. A pass then answers one state's requests, so a server of many states at once does better without it. Each kept state takes one row of the decode cache, as wide as the layout's window. It cannot be combined with a confidence exit or with `depths`. A looped model answers at `--passes` passes, or stops each row where its answers are sure (`--confidence-exit 0.9 --exit-after 1`). `--quantization mxfp8` packs a mixture of experts' banks as MXFP8 once, before serving.

llama.cpp (release b11445) serves decision models natively at the same `POST /v1/systemone`, with images as `data:` URLs: its converter reads Laya's checkpoint layout (ModernBERT with Laya's head) and the joint-head one (a Qwen 3.5 backbone with `joint_head.safetensors`). `decide.save_pretrained(directory)` writes a ModernBERT task in Laya's layout, temperatures included, which `Decide.from_pretrained` reads back and llama.cpp converts:

```bash
python convert_hf_to_gguf.py directory --outfile laya.gguf
llama-server -m laya.gguf -ub 4096
```

Laya's release written this way converts to the same GGUF tensors as the release itself, and on Dew's test requests llama.cpp gives the same choices, with every probability within 0.0014 of Dew's. The temperatures are written as Laya's agent applies them, held within [0.5, 5]. The layout has no place for a calibration's binning map or abstention thresholds, so a task that carries them is refused.

vLLM (v0.31.0) cannot serve decision models, because its pooling heads read one vector per row.

## Confidence and calibration

A confidence is a statistic of the answer's distribution, and the task decides which one:

- `JevConfidence` (the default) is Jev's: for a choice of n options, how far the top probability sits above an even split, (p_max - 1/n) / (1 - 1/n); for a score, one minus the spread of probability around the most likely level, measured against an even spread.
- `EntropyConfidence` is Laya's, one minus the entropy over log n.
- `TopProbability` is the answer's own probability, the quantity calibration fits.

`replace(decide, confidence=EntropyConfidence())` switches it. A model's raw probabilities are rarely well calibrated. `decide.calibrated(held_out)` fits a temperature per question type and per option-count bucket on labelled examples, as Laya does. It can also add histogram binning, and abstention thresholds that keep the error of the accepted answers at a target. `decide.gated(0.8)` abstains below a fixed top probability. `decide.score(examples)` reports accuracy, expected calibration error, the area under the risk-coverage curve and the log loss.

## Fine-tune

`DecisionObjective` trains a decision head over any backbone that has hidden states. The backbone can be Laya's own checkpoint (head and layout included), a pretrained language model, adapted with LoRA or partly frozen, or a model built from scratch:

```python
from dew import Trainer
from dew.optim import OptimConfig
from dew.data import Hub
from dew.data.compile import held
from dew.decision import ECE, Accuracy, Brier, DecisionObjective, LogLoss, decisions
from dew.interop import Pretrained
from dew.lora import LoRA

qwen = Pretrained.load("Qwen/Qwen3-0.6B").adapt(LoRA(rank=16, modules=("q_proj", "v_proj")), key=0)
# A tenth of the rows, by the hash of each one's content, the same in every run.
train, val = Hub("mteb/banking77").holdout(0.1)

def asked(rows):
    return rows.pipe(decisions, label="label_text", question="intent",
                     instructions="Which banking request is this?").read("memory")

objective = DecisionObjective(qwen, loss=LogLoss() + 0.5 * Brier())
state = Trainer(objective, OptimConfig(lr=1e-4), key=0).fit(
    asked(train).shuffle(0).repeat().batch(32), steps=2_000, eval_every=500,
    validation={"val": asked(val).batch(32)}, metrics=[Accuracy(), ECE()])

decide = objective.pipeline(state).calibrated(held(asked(val).batch(32), objective=objective.data()))
```

Examples need not come from a table: `objective.dataset` takes any labelled examples, `Example`s or mappings with a `state`, `questions` (as `Question`s or in Jev's wire form) and `answers`, an answer naming its option by key or index.

Any model that returns its final states can be the backbone (`dew.nn.protocols.HiddenStates`): a `CausalTransformer`, causal or bidirectional as ModernBERT is, the text part of a multimodal model such as Qwen 3.5, or DiffusionGemma. The backbone and the head train over one set of variables, so with LoRA the adapter and the head train while the base weights stay fixed.

A causal model cannot look ahead, so the order of a row matters:

- A bidirectional backbone uses Laya's layout.
- A causal one uses `SegmentLayout.state_first_row`: the state, then the question, with each marker after its option. Every marker has then read all of them.
- `order=` picks another order, and a run sets it with `--order`: `question_first`, `state_first`, or `re_read`, which repeats the state after the question.

A backbone loaded with `--source.attention block_bidirectional` reads each block of a row both ways. `--split whole` makes the row one block, and `--split part` splits a question-first row at its state.

You choose the head as well. Laya's `DecisionHead` scores one question in each row. `JointSchemaHead`, with its layout `SegmentLayout.joint_row`, reads every question of a request in one row and decides them together, so one answer can inform another. To train one over a fresh backbone, use `DecisionRunConfig(pretrained=backbone, head=JointShape())`, where `backbone` names a Hugging Face model. A Laya checkpoint trains with its own head instead.

The joint head uses the backbone's vocabulary rows, which `CausalTransformer`, `MultimodalTransformer`, DiffusionGemma and models loaded through torchax provide. A backbone of your own provides them with `vocabulary_rows()` (`dew.nn.protocols.VocabularyRows`), and the head refuses one that does not.

`Decide.from_pretrained` also loads a released joint-head checkpoint: a Qwen 3.5 backbone with `joint_head_config.json` and `joint_head.safetensors` beside it. It answers as the release's own model does, with images too. Such a release reports the top probability of an answer as its confidence, while `systemone` reports Jev's; `replace(decide, confidence=TopProbability())` switches to the top probability.

A release fine-tunes with its own head and layout. Training packs rows into windows of the layout's `max_len`, which is 16384 tokens for a release, so set one that fits your data:

A head can also read the language model's own answer. With `labels=Labels()`, a question layout writes each option on a lettered line, such as `A. billing`, and ends with `Answer:`. `LabelReadout` then scores each option by the backbone's logit for its letter, so before any training the decision is the one the language model would make. `untied=True` gives each letter a trainable row of its own, copied from the backbone's. `SlotReadout` is the head of a published slot release.

A decision run over a fresh backbone picks its head on the command line: `head:joint-shape` for the joint head, `head:letters` for the letter readout (`dew.decision.config.Letters`), and Laya's head without either. `--source.attention full_attention block_bidirectional` lets the backbone read each block of a row in both directions, as a slot release does. Joint rows have no blocks, so they refuse it.

```python
objective = DecisionObjective(Decide.from_pretrained(release, param_dtype="float32"),
                              layout=SegmentLayout.joint_row(max_len=2048))
```

A task loads its weights in the dtype its release stores them, a bfloat16 release's in bfloat16, as it serves them; a run trains the weights it is given as they are, so a run from a release loads them as float32 masters (`param_dtype="float32"`).

Training and validation pack several rows into each window of the layout's `max_len` tokens, and the model reads each row apart from the others. A step then pays for the rows' real tokens instead of padding, and every batch has one shape, so a run compiles one step. A row gets the same answers in a window as it does alone.

A window holds at most `segments` rows, 16 by default. If your rows are shorter than `max_len / 16` tokens, a larger `segments` fills the windows better, at some extra cost in the attention kernel. The loss is the mean over a batch's scored questions, so each question counts the same however long its row is.

The loss rewards honest probabilities: its expected value is lowest when the forecast is the true distribution. Choose from `LogLoss`, `Brier`, `Spherical` and `RankedProbability`, which is for score questions, whose levels have an order. You can add and scale them, and `label_smoothing` spreads part of the target over every option. The same rules score validation, with `Accuracy`, `ECE` and `AURC`.

Training shuffles a choice's options each time it reads a row, so the model cannot learn their positions. `none_of_the_above=p` adds a "none of the above" option to a share `p` of the rows, and half of those lose their right answer to it. It applies to choices with at least `none_of_the_above_options` options, three by default, so a yes-or-no question keeps its two. A row that the extra option would make too long is left as it was and counted in the run's data counters (`data/declined/<label>/<reason>`).

Other backbones are one line each:

```python
DecisionObjective(Decide.from_pretrained("convaiinnovations/laya", param_dtype="float32"))  # Laya, fully fine-tuned
DecisionObjective(CausalTransformer(vocab_size=50368, num_layers=12, causal=False),
                  tokenizer=HFTokenizer("answerdotai/ModernBERT-base"))       # from scratch
DecisionObjective(Pretrained.load("Qwen/Qwen3-8B").adapt(LoRA(rank=256, modules=("q_proj", "v_proj")), key=0))
```

A looped backbone trains every pass count at once. `pass_weights={"first": 0.1}` weighs the first pass's answers at 0.1 and the last pass's at 0.9, a vector weighs each pass by its own share, and a pass of weight zero runs no exit, so its coda costs the step nothing. A loop whose layers read a time-indexed field (`ResidualReads(..., TimeReads(5, shortcut=True))`) also learns a full jump beside each iterative step, and `refinement=RefinementLoss(0.5, target="endpoints")` regresses the field toward whichever of the first and the last pass's states scores the lower loss on each document, which holds when each microbatch draws its own pass count:

```python
from dew.nn.backbones import Loop, ResidualReads, TimeReads
from dew.objectives import RefinementLoss
from dew.optim import Muon
from dew.training import SampledPasses, TrainerAdvanced

base = Pretrained.load("Qwen/Qwen3.5-4B", text_only=True)
looped = base.with_model(base.model.with_loop(Loop(8, layers=(12, 24), step_norm=False, sampler="spread",
                                                   rule=ResidualReads(6, TimeReads(5, shortcut=True)))),
                         key=0)
objective = DecisionObjective(looped, pass_weights={"first": 0.1},
                              refinement=RefinementLoss(0.5, target="endpoints"))
trainer = Trainer(objective, Muon(), lr=2e-4, split=1, remat="selective",
                  advanced=TrainerAdvanced(sampled_passes=SampledPasses(4.0, 0.5, 8)))
```

The planner reads each step whole where it fits, and otherwise splits the batch before it recomputes anything; `split=1, remat="selective"` keeps the batch whole and recomputes the least short of whole layers that fits instead, which a looped 4B step on 8 GPUs fits at.

A run saves like any other: `Decide.from_run(run)` and `dew.pipeline(run)` rebuild the task from its record, and `decide.save(run)` writes the fitted calibration into it. Runs of one task trained apart from one start (the same held head, or a fresh head drawn from the same trainer key, over the same backbone and layout) average: `Decide.averaged([run_a, run_b], calibrate_on=held_out)` returns the task over the fp32 mean of their weights (`dew.checkpoints.averaged`, which averages any runs of one model), its temperatures refit on the held-out answers, since a calibration belongs to one set of weights. Its `weights` record every run it averaged, so no one run's directory holds it: `averaged.save("runs/averaged")` writes it to a directory of its own as a run, which `Decide.from_run` and `dew.pipeline` load and serve as any run, whatever its layout.

## From a table, on the command line

`recipes/decision/train.py` fine-tunes on BANKING77 by default:

```bash
python recipes/decision/train.py --trainer.epochs 3
```

It starts from Laya's checkpoint, or from `--pretrained Qwen/Qwen3-0.6B --lora.rank 16 --lora.modules q_proj v_proj`. A table of your own is a run file that names its chains, which `dew train` reads. `decisions` reads CSV, JSON, JSONL and parquet files and Hub datasets: each row's `text` is the state, and its `label` the answer to one choice question.

```python
# tickets.py
from dew.config import TrainerConfig
from dew.data import Files
from dew.decision import decisions
from dew.decision.config import DecisionRunConfig

train, held = Files("tickets.csv").holdout(0.1)
run = DecisionRunConfig(data=train.pipe(decisions,
                                        question="team").read("memory").shuffle().repeat().batch(32),
                        validation=held.pipe(decisions, question="team").read("memory").batch(32),
                        trainer=TrainerConfig(epochs=4))
```

```bash
dew train tickets.py
```

A tenth of the rows, by the hash of each, are held out. Validation scores them, and after training they are used to fit the temperatures saved into the run. A memory read takes the options from the whole table's labels; another read needs them given (`options=`) or a store's class names.

## How this relates to Laya

Laya's encoder loads through Dew's ModernBERT family and its head maps onto `DecisionHead`. For the same requests, Dew lays out the same tokens as Laya's own code, and its option logits are within the 2x reference-error rule of Laya's. Laya's inference options are available here as values: per-bucket temperatures, binning, abstention, the parallel option layout and tournaments. Two parts are not. Laya's action head is left out, because its own model card reports that it carries no signal; gate on confidence instead. Laya's router, which picks its English or multilingual checkpoint per request, is shown in `examples/route_decisions.py` and is not built in.
